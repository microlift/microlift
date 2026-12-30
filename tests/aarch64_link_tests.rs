//! A64 calls across independently compiled regions.
use microlift::arch::aarch64::{Aarch64, context::Aarch64RegisterContext as Context};
use microlift::core::callret::CallRetConfig;
use microlift::core::exit::{ExitReason, TransferKind};
use microlift::core::hostframe::HostFrameConfig;
use microlift::core::link::BlockLinkConfig;
use microlift::core::pin::{PinnedAbi, PinnedReg};
use microlift::core::split::SplitConfig;
use microlift::core::{LifterConfig, lift_to_code};
use microlift::runtime::{CodeCache, Step, ThreadRuntime, Translation};
use microlift::testkit::EXIT_TRAMPOLINE;
use std::sync::{Arc, RwLock};

const CALLER: u64 = 0x1000;
const CALLEE: u64 = 0x2000;
const BL: u32 = 0x9400_0400;
const B: u32 = 0x1400_0400;
const BRK: u32 = 0xd420_0000;
const BLR_LR: u32 = 0xd63f_03c0;
const RET: u32 = 0xd65f_03c0;
const RET_X9: u32 = 0xd65f_0120;
const ADD_ONE: u32 = 0x9100_0400;

fn config(pinned: bool) -> LifterConfig {
    let mut link = BlockLinkConfig::new(4096).with_ways(4);
    if pinned {
        let abi = PinnedAbi::new()
            .with_all([0, 9, 30, 31].map(PinnedReg::gpr))
            .with(PinnedReg::vector(1));
        link = link.pinned(abi);
    }
    LifterConfig {
        block_link: Some(link),
        use_vector_xmm: true,
        strict_resume: true,
        exit_trampoline_address: Some(EXIT_TRAMPOLINE),
        eliminate_dead_flags: true,
        ..Default::default()
    }
}

fn guest(config: &LifterConfig, caller: &[u32], callee: &[u32]) -> ThreadRuntime<Context> {
    let cache = Arc::new(RwLock::new(CodeCache::new()));
    let mut runtime =
        ThreadRuntime::with_context(Context::new(), config.block_link.unwrap(), cache.clone());
    if let Some(ring) = config.call_return_stack {
        runtime = runtime.with_call_return(ring);
    }
    if let Some(stack) = config.side_stack {
        runtime = runtime.with_side_stack(stack);
    }
    for (at, words) in [(CALLER, caller), (CALLEE, callee)] {
        if words.is_empty() {
            continue;
        }
        let bytes: Vec<_> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
        let code = lift_to_code::<Aarch64>(&bytes, at, config.clone()).unwrap();
        let translation = if config
            .block_link
            .and_then(|l| l.pinned_abi())
            .is_some_and(|abi| abi.lazy_vectors())
        {
            use microlift::backend::CraneliftBackend;
            use microlift::cranelift_codegen::settings::{self, Configurable};
            use microlift::runtime::jit::{JitCompiler, JitRegion};
            let mut flags = settings::builder();
            flags.set("is_pic", "true").unwrap();
            let isa = CraneliftBackend::native_isa(settings::Flags::new(flags), &[]).unwrap();
            let region = JitCompiler::new(isa).unwrap().compile(code).unwrap();
            Translation::from_owned(
                region.region,
                at,
                region.resume_points,
                region.covered,
                region.data_dependencies,
                region.link_sites,
                JitRegion::owner(),
            )
        } else if config.side_stack.is_some()
            || config.fp_environment.is_native()
            || cfg!(target_arch = "x86_64")
        {
            use microlift::backend::CraneliftBackend;
            use microlift::cranelift_codegen::settings::{self, Configurable};
            let mut flags = settings::builder();
            config.fp_environment.configure(&mut flags);
            if cfg!(target_arch = "x86_64") {
                // Cranelift uses the frame pointer to tear down x86 tail calls.
                flags.set("preserve_frame_pointers", "true").unwrap();
            }
            if config.side_stack.is_some() {
                flags.set("enable_pinned_reg", "true").unwrap();
            }
            let backend = CraneliftBackend::with_flags(settings::Flags::new(flags), &[]).unwrap();
            Translation::compile_with(code, at, backend).unwrap()
        } else {
            Translation::compile(code, at).unwrap()
        };
        let translation = cache.write().unwrap().insert(translation);
        runtime.publish(&translation);
    }
    runtime.ctx.pc = CALLER;
    runtime.ctx.x[9] = EXIT_TRAMPOLINE;
    runtime.ctx.x[30] = CALLEE;
    runtime
}

fn round_trip(config: &LifterConfig, call: u32) -> Context {
    let mut runtime = guest(config, &[call, ADD_ONE, RET_X9], &[ADD_ONE, RET]);
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    let ctx = runtime.ctx;
    assert_eq!(
        (ctx.pc, ctx.x[0], ctx.x[30]),
        (EXIT_TRAMPOLINE, 2, CALLER + 4)
    );
    ctx
}

#[test]
fn bl_and_blr_lr_return_through_table_probes() {
    for pinned in [false, true] {
        for call in [BL, BLR_LR] {
            round_trip(&config(pinned), call);
        }
    }
}

#[test]
fn a_missed_blr_lr_preserves_the_original_target_and_publishes_the_resume_pc() {
    let mut runtime = guest(&config(true), &[BLR_LR, RET_X9], &[]);
    assert_eq!(
        unsafe { runtime.step() },
        Step::Exit(ExitReason::IndirectCall)
    );
    let ctx = runtime.ctx;
    assert_eq!(
        (ctx.imported_function_va, ctx.pc, ctx.x[30]),
        (CALLEE, CALLER + 4, CALLER + 4)
    );
}

#[test]
fn return_misses_distinguish_an_external_pc_from_the_exit_trampoline() {
    let mut runtime = guest(&config(false), &[RET], &[]);
    assert_eq!(
        unsafe { runtime.step() },
        Step::Exit(ExitReason::UnknownJump)
    );
    assert_eq!(
        (runtime.ctx.pc, runtime.ctx.exit_code),
        (CALLEE, TransferKind::Return as u32)
    );
}

#[test]
fn direct_entries_and_return_cells_resume_after_bl() {
    let config = LifterConfig {
        link_cells: true,
        call_return_stack: Some(CallRetConfig::new(8)),
        direct_entries: Some(SplitConfig { max_shared: 16 }),
        ..config(true)
    };
    assert_eq!(round_trip(&config, BL).callret_off, 0);
}

#[test]
fn nested_host_frames_restore_the_callers_image_base() {
    let config = LifterConfig {
        link_cells: true,
        host_call_frames: Some(HostFrameConfig::new(4)),
        ..config(true)
    };
    let ctx = round_trip(&config, BL);
    assert_eq!((ctx.host_frame_depth, ctx.image_base), (0, CALLER));
}

#[cfg(target_arch = "aarch64")]
#[test]
fn side_stack_matches_the_link_register() {
    use microlift::core::sidestack::SideStackConfig;
    let config = LifterConfig {
        link_cells: true,
        side_stack: Some(SideStackConfig::new(8).counting_returns(true)),
        ..config(true)
    };
    for call in [BL, BLR_LR] {
        assert_eq!(round_trip(&config, call).matched_returns, 1);
    }
}

#[test]
fn a_callback_sees_pinned_sp_and_vectors_and_its_changes_cross_a_link() {
    unsafe extern "C" fn syscall(ctx: *mut Context) {
        let ctx = unsafe { &mut *ctx };
        ctx.x[0] = ctx.sp + ctx.v[1][1];
        ctx.v[1] = [3, 4 << 32];
        ctx.sp = 40;
    }
    // dup v1.4s,w0; svc #0; bl; ret x9
    // add v1.4s,v1.4s,v1.4s; mov w2,v1.s[3]; ret
    let mut runtime = guest(
        &config(true),
        &[0x4e04_0c01, 0xd400_0001, BL - 2, RET_X9],
        &[0x4ea1_8421, 0x0e1c_3c22, RET],
    );
    runtime.ctx.callbacks.handle_syscall = syscall;
    runtime.ctx.x[0] = 1;
    runtime.ctx.sp = 32;
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    let ctx = runtime.ctx;
    assert_eq!((ctx.x[0], ctx.x[2], ctx.sp), (0x1_0000_0021, 8, 40));
    assert_eq!(ctx.v[1], [6, 8 << 32]);
}

#[test]
fn aapcs64_fast_calls_use_independent_integer_and_fp_registers() {
    use microlift::core::abi::CallAbi;
    use microlift::function_traits::{DynamicSymbol, trampoline_func};
    unsafe extern "C" fn combine(a: u64, b: f64, c: u64) -> f64 {
        (a + c) as f64 + b
    }
    let mut config = config(true);
    config.register_fast_import(
        CALLEE,
        DynamicSymbol::new("combine", trampoline_func!(combine, _, _, _)),
        CallAbi::aapcs64(),
    );
    let mut runtime = guest(&config, &[BL, RET_X9], &[]);
    runtime.ctx.x[0] = 2;
    runtime.ctx.x[1] = 5;
    runtime.ctx.v[0] = [0.25f64.to_bits(), u64::MAX];
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    assert_eq!(runtime.ctx.v[0], [7.25f64.to_bits(), 0]);
    assert_eq!(runtime.ctx.x[30], CALLER + 4);
}

#[test]
fn apple_aapcs64_packs_and_aligns_spills_after_x7() {
    use microlift::core::abi::CallAbi;
    use microlift::function_traits::{DynamicSymbol, FunctionArgumentType as T};

    extern "C" fn combine(
        _: u64,
        _: u64,
        _: u64,
        _: u64,
        _: u64,
        _: u64,
        _: u64,
        last: u64,
        a: i8,
        b: u8,
        c: i16,
        d: u8,
        e: u64,
    ) -> u64 {
        last + (a as i64 + b as i64 + c as i64 + d as i64) as u64 + e
    }
    let mut arg_types = vec![T::UnsignedDoubleword; 9];
    arg_types.extend([
        T::SignedByte,
        T::UnsignedByte,
        T::SignedHalfword,
        T::UnsignedByte,
        T::UnsignedDoubleword,
    ]);
    let symbol = DynamicSymbol {
        name: "combine",
        value: combine as *mut _,
        arg_types,
        is_ellipsis_function: false,
        has_execution_side_effects: false,
    };
    let mut config = config(true);
    config.register_fast_import(CALLEE, symbol, CallAbi::apple_aapcs64());
    let mut runtime = guest(&config, &[BL, RET_X9], &[]);
    let stack = [0xaaaa_aa11_fffe_07ffu64, 10, 0, 0, 0];
    runtime.ctx.sp = stack.as_ptr() as u64;
    runtime.ctx.x[7] = 11;
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    assert_eq!(runtime.ctx.x[0], 42);
}

#[test]
fn apple_aapcs64_extends_signed_byte_results_to_w0() {
    use microlift::core::abi::CallAbi;
    use microlift::function_traits::{DynamicSymbol, trampoline_func};

    unsafe extern "C" fn negative() -> i8 {
        -2
    }
    for (abi, expected) in [
        (CallAbi::apple_aapcs64(), 0xffff_fffe),
        (CallAbi::aapcs64(), 0xfe),
    ] {
        let mut config = config(false);
        config.register_fast_import(
            CALLEE,
            DynamicSymbol::new("negative", trampoline_func!(negative)),
            abi,
        );
        let mut runtime = guest(&config, &[BL, RET_X9], &[]);
        assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
        assert_eq!(runtime.ctx.x[0], expected);
    }
}

#[test]
fn slow_import_publishes_lr_and_resumes_at_the_next_instruction() {
    let mut config = config(true);
    config.register_slow_import(CALLEE);
    let mut runtime = guest(&config, &[BL, ADD_ONE, RET_X9], &[]);
    assert_eq!(
        unsafe { runtime.step() },
        Step::Exit(ExitReason::ImportedFunctionCall)
    );
    assert_eq!(
        (
            runtime.ctx.pc,
            runtime.ctx.x[30],
            runtime.ctx.imported_function_va
        ),
        (CALLER + 4, CALLER + 4, CALLEE)
    );
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    assert_eq!(runtime.ctx.x[0], 1);
}

#[test]
fn a_bridge_can_read_lr_and_replace_pinned_state() {
    use microlift::core::bridge::BridgeImport;
    unsafe extern "C" fn bridge(ctx: *mut Context, callee: u64) -> u32 {
        let ctx = unsafe { &mut *ctx };
        ctx.x[0] = callee + ctx.x[30];
        ctx.v[1] = [3, 7];
        0
    }
    let mut config = config(true);
    config.register_bridge_import(
        CALLEE,
        BridgeImport::direct("a64_bridge", bridge as *const u8),
    );
    let mut runtime = guest(&config, &[BL, ADD_ONE, RET_X9], &[]);
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    assert_eq!(runtime.ctx.x[0], CALLEE + CALLER + 5);
    assert_eq!(runtime.ctx.v[1], [3, 7]);
}

#[test]
fn a_tail_branch_to_a_fast_import_returns_to_lr() {
    use microlift::core::abi::CallAbi;
    use microlift::function_traits::{DynamicSymbol, trampoline_func};
    unsafe extern "C" fn double(a: u64) -> u64 {
        a * 2
    }
    for pinned in [false, true] {
        let mut config = config(pinned);
        config.register_fast_import(
            CALLEE,
            DynamicSymbol::new("double", trampoline_func!(double, _)),
            CallAbi::apple_aapcs64(),
        );
        let mut runtime = guest(&config, &[B, BRK], &[]);
        runtime.ctx.x[0] = 21;
        runtime.ctx.x[30] = EXIT_TRAMPOLINE;
        assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
        assert_eq!((runtime.ctx.x[0], runtime.ctx.pc), (42, EXIT_TRAMPOLINE));
    }
}

#[test]
fn a_tail_branch_to_a_bridge_returns_to_the_lr_it_was_given() {
    use microlift::core::bridge::BridgeImport;
    unsafe extern "C" fn bridge(ctx: *mut Context, callee: u64) -> u32 {
        let ctx = unsafe { &mut *ctx };
        ctx.x[0] = callee ^ ctx.pc;
        ctx.x[30] = 0;
        // Exit once, as a bridge that needs the host does.
        (ctx.x[1] == 1) as u32
    }
    for exits in [0, 1] {
        let mut config = config(true);
        config.register_bridge_import(
            CALLEE,
            BridgeImport::direct("a64_tail_bridge", bridge as *const u8),
        );
        let mut runtime = guest(&config, &[B, BRK], &[]);
        runtime.ctx.x[1] = exits;
        runtime.ctx.x[30] = EXIT_TRAMPOLINE;
        let reason = match exits {
            0 => ExitReason::Return,
            _ => ExitReason::ImportedFunctionCall,
        };
        assert_eq!(unsafe { runtime.step() }, Step::Exit(reason));
        assert_eq!(runtime.ctx.pc, EXIT_TRAMPOLINE);
        assert_eq!(runtime.ctx.x[0], CALLEE ^ EXIT_TRAMPOLINE);
    }
}

#[test]
fn a_tail_branch_to_a_slow_import_exits_at_it() {
    let mut config = config(true);
    config.register_slow_import(CALLEE);
    let mut runtime = guest(&config, &[B, BRK], &[]);
    runtime.ctx.x[30] = 0x9000;
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::UnknownJump));
    assert_eq!((runtime.ctx.pc, runtime.ctx.x[30]), (CALLEE, 0x9000));
}

#[test]
fn lazy_arithmetic_flags_cross_a_link_and_are_decoded_on_host_return() {
    use microlift::arch::aarch64::pin::LAZY_FLAGS;
    let mut config = config(true);
    let link = config.block_link.unwrap();
    config.block_link = Some(
        link.pinned(
            PinnedAbi::new()
                .with_all(LAZY_FLAGS)
                .with(PinnedReg::gpr(0)),
        ),
    );
    // subs w2,w0,w1 / adds x2,x0,x1 / sbcs x2,x0,x1; b CALLEE; mrs x3,nzcv; ret x9
    for (word, lhs, rhs, expected) in [
        (0x6b01_0002, 0x8000_0000, 1, 0b0011),
        (0xab01_0002, u64::MAX, 1, 0b0110),
        (0xfa01_0002, 0, u64::MAX, 0b0100),
    ] {
        let mut runtime = guest(&config, &[word, 0x1400_03ff], &[0xd53b_4203, RET_X9]);
        runtime.ctx.x[0] = lhs;
        runtime.ctx.x[1] = rhs;
        assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
        let ctx = runtime.ctx;
        assert_eq!(ctx.x[3], u64::from(expected as u8) << 28);
        assert_eq!(ctx.n << 3 | ctx.z << 2 | ctx.c << 1 | ctx.vf, expected);
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn lazy_vector_links_commit_the_low_bank_before_a_scalar_successor_reads_one_lane() {
    let mut config = config(false);
    let abi = PinnedAbi::new()
        .with_all((0..16).map(PinnedReg::vector))
        .with_lazy_vectors();
    config.block_link = Some(config.block_link.unwrap().pinned(abi));
    // add v0.2d,v1.2d,v2.2d; b CALLEE; umov x5,v0.d[1]; ret x9
    let mut runtime = guest(&config, &[0x4ee2_8420, 0x1400_03ff], &[0x4e18_3c05, RET_X9]);
    runtime.ctx.v[1] = [11, 22];
    runtime.ctx.v[2] = [33, 44];
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    assert_eq!(runtime.ctx.x[5], 66);
    assert_eq!(runtime.ctx.v[0], [44, 66]);
}

#[test]
#[cfg(target_arch = "aarch64")]
fn fpcr_rounding_and_fpsr_sticky_flags_survive_a_pinned_link() {
    use microlift::core::fpenv::{FpEnvironment, fpcr, fpsr};
    let mut config = config(true);
    config.fp_environment = FpEnvironment::Native { afp: false };
    // msr fpcr,x0; b CALLEE; fadd d0,d1,d2; mrs x3,fpsr; mrs x4,fpcr; ret x9
    let mut runtime = guest(
        &config,
        &[0xd51b_4400, 0x1400_03ff],
        &[0x1e62_2820, 0xd53b_4423, 0xd53b_4404, RET_X9],
    );
    runtime.ctx.x[0] = 1 << fpcr::RP;
    runtime.ctx.fpsr = 1 << fpsr::DZC;
    runtime.ctx.v[1] = [1f64.to_bits(), 0];
    runtime.ctx.v[2] = [(f64::EPSILON * 0.5).to_bits(), 0];
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    assert_eq!(runtime.ctx.v[0], [1f64.to_bits() + 1, 0]);
    assert_eq!(runtime.ctx.x[3], (1 << fpsr::DZC) | (1 << fpsr::IXC));
    assert_eq!(runtime.ctx.x[4], 1 << fpcr::RP);
    assert_eq!(runtime.ctx.fpsr as u64, runtime.ctx.x[3]);
}

#[test]
fn zero_lr_misses_empty_link_rows_and_return_frames() {
    for pinned in [false, true] {
        let config = LifterConfig {
            link_cells: true,
            call_return_stack: Some(CallRetConfig::new(8)),
            ..config(pinned)
        };
        let mut runtime = guest(&config, &[RET], &[]);
        runtime.ctx.x[30] = 0;
        assert_eq!(
            unsafe { runtime.step() },
            Step::Exit(ExitReason::UnknownJump)
        );
        assert_eq!((runtime.ctx.pc, runtime.ctx.callret_off), (0, 0));
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn an_invalid_lr_cannot_return_through_an_empty_side_stack_pair() {
    use microlift::core::sidestack::{SideStackConfig, SideStackEntry};
    let config = LifterConfig {
        link_cells: true,
        side_stack: Some(SideStackConfig::new(8).counting_returns(true)),
        ..config(true)
    };
    let mut runtime = guest(&config, &[RET], &[]);
    runtime.ctx.x[30] = SideStackEntry::EMPTY.guest_pc;
    assert_eq!(
        unsafe { runtime.step() },
        Step::Exit(ExitReason::UnknownJump)
    );
    assert_eq!(runtime.ctx.missed_returns, 1);
}

#[test]
fn a_partial_flag_write_invalidates_the_fused_compare() {
    let config = LifterConfig {
        specialization: microlift::core::specialize::Specialization::host(),
        ..config(true)
    };
    // cmp x0,x1; cset x4,lt; cfinv; cset x5,cs; ret x9
    let mut runtime = guest(
        &config,
        &[0xeb01_001f, 0x9a9f_a7e4, 0xd500_401f, 0x9a9f_37e5, RET_X9],
        &[],
    );
    runtime.ctx.x[0] = i64::MIN as u64;
    runtime.ctx.x[1] = 1;
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    assert_eq!((runtime.ctx.x[4], runtime.ctx.x[5]), (1, 0));
    assert_eq!((runtime.ctx.c, runtime.ctx.vf), (0, 1));
}

#[cfg(target_arch = "aarch64")]
#[test]
fn native_vector_multiply_add_rounds_only_once() {
    use microlift::core::fpenv::FpEnvironment;
    let mut config = config(true);
    config.fp_environment = FpEnvironment::Native { afp: false };
    // fmla v0.2d,v1.2d,v2.2d; ret x9
    let mut runtime = guest(&config, &[0x4e62_cc20, RET_X9], &[]);
    runtime.ctx.v[0] = [(-1f64).to_bits(), 2f64.to_bits()];
    runtime.ctx.v[1] = [(1.0 + f64::EPSILON).to_bits(), 3f64.to_bits()];
    runtime.ctx.v[2] = [(1.0 - f64::EPSILON).to_bits(), 4f64.to_bits()];
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    assert_eq!(
        runtime.ctx.v[0],
        [(-f64::EPSILON * f64::EPSILON).to_bits(), 14f64.to_bits()]
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn indexed_native_multiply_uses_the_selected_lane_for_every_product() {
    use microlift::core::fpenv::FpEnvironment;
    let mut config = config(true);
    config.fp_environment = FpEnvironment::Native { afp: false };
    // fmul v0.2d,v1.2d,v2.d[1]; ret x9
    let mut runtime = guest(&config, &[0x4fc2_9820, RET_X9], &[]);
    runtime.ctx.v[1] = [2f64.to_bits(), 3f64.to_bits()];
    runtime.ctx.v[2] = [f64::NAN.to_bits(), 4f64.to_bits()];
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    assert_eq!(runtime.ctx.v[0], [8f64.to_bits(), 12f64.to_bits()]);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn saturation_crosses_a_pinned_link_and_merges_with_native_fp_exceptions() {
    use microlift::core::fpenv::{FpEnvironment, fpsr};
    let mut config = config(true);
    config.fp_environment = FpEnvironment::Native { afp: false };
    // sqadd v0.16b,v1.16b,v2.16b; b CALLEE; fdiv d0,d3,d4; mrs x3,fpsr; ret x9
    let mut runtime = guest(
        &config,
        &[0x4e22_0c20, 0x1400_03ff],
        &[0x1e64_1860, 0xd53b_4423, RET_X9],
    );
    runtime.ctx.v[1][1] = 127;
    runtime.ctx.v[2][1] = 1;
    runtime.ctx.v[3][0] = 1f64.to_bits();
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    const QC: u64 = 1 << 27;
    assert_eq!(runtime.ctx.x[3], QC | (1 << fpsr::DZC));
    assert_eq!(runtime.ctx.fpsr as u64, runtime.ctx.x[3]);
}

#[test]
fn concurrent_exclusive_increments_count_only_successful_stores() {
    use microlift::runtime::enter;
    use std::sync::atomic::AtomicU64;

    // ldaxr x1,[x0]; add x1,x1,#1; stlxr w2,x1,[x0]; ret x9
    let bytes = [0xc85f_fc01, 0x9100_0421, 0xc802_fc01, RET_X9]
        .map(u32::to_le_bytes)
        .concat();
    let code = lift_to_code::<Aarch64>(&bytes, CALLER, Default::default()).unwrap();
    let translation = Translation::compile(code, CALLER).unwrap();
    let memory = AtomicU64::new(0);
    let increment = || {
        let mut ctx = Context::new();
        ctx.x[0] = memory.as_ptr() as u64;
        ctx.x[9] = EXIT_TRAMPOLINE;
        let mut successes = 0;
        for _ in 0..1024 {
            ctx.pc = CALLER;
            unsafe { enter(&translation, &mut ctx) };
            assert_eq!(ctx.pc, EXIT_TRAMPOLINE);
            assert!(ctx.x[2] <= 1);
            successes += 1 - ctx.x[2];
        }
        successes
    };
    let successes = std::thread::scope(|scope| {
        let other = scope.spawn(increment);
        increment() + other.join().unwrap()
    });
    assert!(successes > 0);
    assert_eq!(memory.into_inner(), successes);
}

#[test]
fn an_exclusive_reservation_survives_a_pinned_branch_to_another_region() {
    // ldxr x1,[x0]; b callee
    // add x1,x1,#1; stxr w2,x1,[x0]; ret x9
    let mut runtime = guest(
        &config(true),
        &[0xc85f_7c01, 0x1400_03ff],
        &[0x9100_0421, 0xc802_7c01, RET_X9],
    );
    let mut memory = 41u64;
    runtime.ctx.x[0] = &raw mut memory as u64;
    runtime.ctx.x[2] = u64::MAX;
    assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
    assert_eq!((runtime.ctx.x[2], memory), (0, 42));
}

#[cfg(all(
    any(target_arch = "aarch64", target_arch = "x86_64"),
    not(target_os = "windows")
))]
mod aggregates {
    use super::*;
    use microlift::core::FastImport;
    use microlift::core::abi::CallAbi;
    use microlift::core::aggregate::{Aggregate, AggregateSignature, Shape, Shape::Scalar};
    use microlift::function_traits::FunctionArgumentType::{
        self as T, DoublePrecisionFp as D, SinglePrecisionFp as F, UnsignedDoubleword as U,
    };
    use microlift::runtime::enter;

    fn structure(fields: &[T]) -> Shape {
        Shape::Struct(Aggregate::from_fields(fields))
    }

    fn import(address: *const (), shapes: &[Shape]) -> FastImport {
        FastImport::aggregate_with_abi(
            "test",
            "native",
            address as usize,
            AggregateSignature::new(shapes).unwrap().into(),
            CallAbi::aapcs64(),
        )
    }

    fn run(import: FastImport, mut ctx: Context, packed: bool) -> Context {
        let mut config = LifterConfig {
            use_vector_xmm: packed,
            ..Default::default()
        };
        config.register_fast(CALLEE, import);
        let bytes = [BL, RET_X9].map(u32::to_le_bytes).concat();
        let code = lift_to_code::<Aarch64>(&bytes, CALLER, config).unwrap();
        let translation = Translation::compile(code, CALLER).unwrap();
        ctx.pc = CALLER;
        ctx.x[9] = EXIT_TRAMPOLINE;
        unsafe { enter(&translation, &mut ctx) };
        assert_eq!(ctx.exit_reason, ExitReason::Return as u32);
        assert_eq!((ctx.pc, ctx.x[30]), (EXIT_TRAMPOLINE, CALLER + 4));
        ctx
    }

    #[test]
    fn a_float_triple_uses_three_v_registers_without_changing_nan_bits() {
        #[repr(C)]
        struct Triple(f32, f32, f32);
        extern "C" fn rotate(t: Triple) -> Triple {
            Triple(t.1, t.2, t.0)
        }
        let ty = structure(&[F; 3]);
        let call = import(rotate as *const (), &[ty.clone(), ty]);
        for packed in [false, true] {
            let mut ctx = Context::new();
            ctx.v[0] = [0xdead_beef_7fc1_2345, u64::MAX];
            ctx.v[1] = [0x8000_0000, u64::MAX];
            ctx.v[2] = [0x3f80_0000, u64::MAX];
            let out = run(call.clone(), ctx, packed);
            assert_eq!(
                out.v[..3],
                [[0x8000_0000, 0], [0x3f80_0000, 0], [0x7fc1_2345, 0]]
            );
        }
    }

    #[test]
    fn a_mixed_pair_uses_two_consecutive_gprs_and_leaves_v0_for_a_scalar() {
        #[repr(C)]
        struct Pair(f64, u64);
        extern "C" fn adjust(i: u64, p: Pair, d: f64) -> Pair {
            Pair(p.0 + d, p.1 + i)
        }
        let ty = structure(&[D, U]);
        let call = import(adjust as *const (), &[ty.clone(), Scalar(U), ty, Scalar(D)]);
        let mut ctx = Context::new();
        ctx.x[..3].copy_from_slice(&[5, 2f64.to_bits(), 7]);
        ctx.v[0][0] = 0.5f64.to_bits();
        let out = run(call, ctx, false);
        assert_eq!(out.x[..2], [2.5f64.to_bits(), 12]);
    }

    #[test]
    fn a_large_hfa_returns_in_v0_through_v3_without_using_x8() {
        #[repr(C)]
        struct Rect([f64; 4]);
        extern "C" fn shift(n: u64, rect: Rect, delta: f64) -> Rect {
            Rect([
                rect.0[0] + n as f64,
                rect.0[1],
                rect.0[2],
                rect.0[3] - delta,
            ])
        }
        let ty = structure(&[D; 4]);
        let call = import(shift as *const (), &[ty.clone(), Scalar(U), ty, Scalar(D)]);
        let mut ctx = Context::new();
        ctx.x[0] = 7;
        for (v, n) in ctx.v.iter_mut().zip([1f64, 2., 3., 4., 0.5]) {
            v[0] = n.to_bits();
        }
        let out = run(call, ctx, true);
        assert_eq!(out.v[..4], [8f64, 2., 3., 3.5].map(|n| [n.to_bits(), 0]));
    }

    #[test]
    fn x8_selects_the_result_buffer_and_an_indirect_argument_is_copied() {
        #[repr(C)]
        struct Large([u64; 3]);
        extern "C" fn change(mut arg: Large, n: u64) -> Large {
            unsafe { std::ptr::write_volatile(&mut arg.0[1], n) };
            arg
        }
        let ty = structure(&[U; 3]);
        let call = import(change as *const (), &[ty.clone(), ty, Scalar(U)]);
        let mut ctx = Context::new();
        let mut src = [11u64, 22, 33];
        let mut result = [0u64; 3];
        ctx.x[0] = src.as_mut_ptr() as u64;
        ctx.x[1] = 42;
        ctx.x[8] = result.as_mut_ptr() as u64;
        let out = run(call, ctx, false);
        assert_eq!(result, [11, 42, 33]);
        assert_eq!(src, [11, 22, 33]);
        assert_eq!(out.x[0], ctx.x[0]);
    }

    #[test]
    fn a_spilled_pair_and_a_trailing_scalar_are_read_relative_to_sp() {
        #[repr(C)]
        struct Pair(u64, u64);
        extern "C" fn sum(
            a: u64,
            b: u64,
            c: u64,
            d: u64,
            e: u64,
            f: u64,
            g: u64,
            h: u64,
            p: Pair,
            i: u64,
        ) -> u64 {
            a + b + c + d + e + f + g + h + p.0 + p.1 + i
        }
        let mut shapes = vec![Scalar(U); 9];
        shapes.extend([structure(&[U; 2]), Scalar(U)]);
        let call = import(sum as *const (), &shapes);
        let mut stack = [9u64, 10, 11];
        let mut ctx = Context::new();
        ctx.sp = stack.as_mut_ptr() as u64;
        ctx.x[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let out = run(call, ctx, false);
        assert_eq!((out.x[0], out.sp), (66, ctx.sp));
    }

    #[cfg(any(target_arch = "x86_64", target_vendor = "apple"))]
    #[test]
    fn apple_aapcs64_packs_a_spilled_float_triple_between_scalars() {
        #[repr(C)]
        struct Triple(f32, f32, f32);
        extern "C" fn sum(
            _: f32,
            _: f32,
            _: f32,
            _: f32,
            _: f32,
            _: f32,
            _: f32,
            _: f32,
            first: f32,
            t: Triple,
            last: f32,
        ) -> f32 {
            first + t.0 + t.1 + t.2 + last
        }
        let mut shapes = vec![Scalar(F); 10];
        shapes.extend([structure(&[F; 3]), Scalar(F)]);
        let mut call = import(sum as *const (), &shapes);
        call.abi = CallAbi::apple_aapcs64();
        let stack = [1.0f32, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 0.0];
        let mut ctx = Context::new();
        ctx.sp = stack.as_ptr() as u64;
        let out = run(call, ctx, true);
        assert_eq!(out.v[0][0], 15.0f32.to_bits() as u64);
    }

    #[repr(C, align(16))]
    struct AlignedPair(u64, u64);

    fn aligned_pair() -> Shape {
        let mut pair = Aggregate::from_fields(&[U, U]);
        pair.align = align_of::<AlignedPair>();
        Shape::Struct(pair)
    }

    #[test]
    fn apple_aapcs64_starts_an_aligned_pair_in_x1_and_returns_it_in_x0_x1() {
        extern "C" fn add(n: u64, pair: AlignedPair) -> AlignedPair {
            AlignedPair(pair.0 + n, pair.1 + n)
        }
        let mut call = import(
            add as *const (),
            &[aligned_pair(), Scalar(U), aligned_pair()],
        );
        call.abi = CallAbi::apple_aapcs64();
        let mut ctx = Context::new();
        ctx.x[..4].copy_from_slice(&[5, 11, 21, 31]);
        let out = run(call, ctx, false);
        assert_eq!(&out.x[..2], &[16, 26]);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn apple_aapcs64_aligns_a_spilled_pair_after_a_byte() {
        extern "C" fn sum(
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            first: u8,
            pair: AlignedPair,
            last: u8,
        ) -> u64 {
            first as u64 + pair.0 + pair.1 + last as u64
        }
        let mut shapes = vec![Scalar(U); 9];
        shapes.extend([
            Scalar(T::UnsignedByte),
            aligned_pair(),
            Scalar(T::UnsignedByte),
        ]);
        let mut call = import(sum as *const (), &shapes);
        call.abi = CallAbi::apple_aapcs64();
        let stack = [3u64, 99, 11, 21, 7, 0];
        let mut ctx = Context::new();
        ctx.sp = stack.as_ptr() as u64;
        let out = run(call, ctx, true);
        assert_eq!(out.x[0], 42);
    }

    #[cfg(all(target_arch = "aarch64", not(target_os = "windows")))]
    #[test]
    fn apple_aapcs64_forwards_promoted_stack_arguments_to_snprintf() {
        use microlift::function_traits::DynamicSymbol;
        let symbol = DynamicSymbol {
            name: "snprintf",
            value: libc::snprintf as *mut _,
            arg_types: vec![
                T::SignedWord,
                T::Pointer,
                U,
                T::Pointer,
                T::VariadicList,
                T::SignedByte,
                F,
                U,
            ],
            is_ellipsis_function: true,
            has_execution_side_effects: false,
        };
        let call = FastImport::new("test", symbol, CallAbi::apple_aapcs64());
        let mut buf = [0u8; 32];
        let stack = [0xaaaa_aaaa_ffff_fff9u64, 1.25f64.to_bits(), 42];
        let mut ctx = Context::new();
        ctx.x[0] = buf.as_mut_ptr() as u64;
        ctx.x[1] = buf.len() as u64;
        ctx.x[2] = c"%d %.2f %llu".as_ptr() as u64;
        ctx.sp = stack.as_ptr() as u64;
        let out = run(call, ctx, true);
        assert_eq!(&buf[..11], b"-7 1.25 42\0");
        assert_eq!(out.x[0], 10);
    }

    #[test]
    fn apple_aapcs64_unknown_variadic_tail_stays_slow() {
        use microlift::function_traits::{DynamicSymbol, trampoline_func};
        let mut cfg = config(false);
        cfg.register_fast_import(
            CALLEE,
            DynamicSymbol::new("printf", trampoline_func!(libc::printf, _, ...)),
            CallAbi::apple_aapcs64(),
        );
        let mut runtime = guest(&cfg, &[BL, RET_X9], &[]);
        assert_eq!(
            unsafe { runtime.step() },
            Step::Exit(ExitReason::ImportedFunctionCall)
        );
    }

    #[test]
    fn apple_aapcs64_rounds_up_the_fixed_stack_area_before_the_promoted_tail() {
        use microlift::core::abi::ArgLocation::Stack;
        let mut types = vec![U; 9];
        types.extend([T::UnsignedByte, T::VariadicList, T::UnsignedHalfword, F]);
        let placed = CallAbi::apple_aapcs64().place_args(&types).unwrap();
        assert_eq!(
            &placed[8..],
            &[
                (T::UnsignedByte, Stack(0)),
                (T::SignedWord, Stack(8)),
                (D, Stack(16))
            ]
        );
        types.push(T::VariadicList);
        assert!(CallAbi::apple_aapcs64().place_args(&types).is_none());
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn apple_aapcs64_spills_the_whole_aligned_pair_when_only_x7_is_free() {
        extern "C" fn sum(
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            pair: AlignedPair,
            tail: u64,
        ) -> u64 {
            pair.0 + pair.1 + tail
        }
        let mut shapes = vec![Scalar(U); 8];
        shapes.extend([aligned_pair(), Scalar(U)]);
        let mut call = import(sum as *const (), &shapes);
        call.abi = CallAbi::apple_aapcs64();
        let stack = [11u64, 21, 10, 0];
        let mut ctx = Context::new();
        ctx.x[7] = 99;
        ctx.sp = stack.as_ptr() as u64;
        let out = run(call, ctx, true);
        assert_eq!(out.x[0], 42);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn apple_aapcs64_aligns_an_anonymous_pair_between_stack_words() {
        // Consume X0-X7 so the native probe observes the anonymous stack area directly.
        extern "C" fn probe(
            fixed: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            _: u64,
            first: u64,
            pair: AlignedPair,
            last: u64,
        ) -> u64 {
            fixed + first + pair.0 + pair.1 + last
        }
        let shapes = [
            Scalar(U),
            Scalar(U),
            Scalar(T::VariadicList),
            Scalar(U),
            aligned_pair(),
            Scalar(U),
        ];
        let mut call = import(probe as *const (), &shapes);
        call.abi = CallAbi::apple_aapcs64();
        let stack = [3u64, 99, 11, 21, 5, 0];
        let mut ctx = Context::new();
        ctx.x[0] = 2;
        ctx.sp = stack.as_ptr() as u64;
        let out = run(call, ctx, false);
        assert_eq!(out.x[0], 42);
    }

    #[test]
    fn a_pinned_hfa_result_is_available_to_the_caller() {
        #[repr(C)]
        struct Pair(f64, f64);
        extern "C" fn swap(p: Pair) -> Pair {
            Pair(p.1, p.0)
        }
        let ty = structure(&[D; 2]);
        let mut config = config(true);
        config.register_fast(CALLEE, import(swap as *const (), &[ty.clone(), ty]));
        let mut runtime = guest(&config, &[BL, RET_X9], &[]);
        runtime.ctx.v[0][0] = 3f64.to_bits();
        runtime.ctx.v[1][0] = 5f64.to_bits();
        assert_eq!(unsafe { runtime.step() }, Step::Exit(ExitReason::Return));
        assert_eq!(
            runtime.ctx.v[..2],
            [[5f64.to_bits(), 0], [3f64.to_bits(), 0]]
        );
    }

    #[test]
    fn a_two_word_import_lowers_on_every_target() {
        let pair = structure(&[U; 2]);
        check_lowering(import(std::ptr::null(), &[pair.clone(), pair]));
    }

    #[test]
    fn apple_aapcs64_narrow_stack_arguments_lower_on_every_target() {
        let mut shapes = vec![Scalar(T::SignedHalfword)];
        shapes.extend(vec![Scalar(U); 8]);
        shapes.extend([
            Scalar(T::UnsignedByte),
            Scalar(T::SignedHalfword),
            structure(&[D; 2]),
        ]);
        let mut call = import(std::ptr::null(), &shapes);
        call.abi = CallAbi::apple_aapcs64();
        check_lowering(call);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn apple_aapcs64_anonymous_aligned_pairs_lower_on_every_target() {
        let shapes = [
            Scalar(U),
            Scalar(U),
            Scalar(T::VariadicList),
            Scalar(D),
            aligned_pair(),
        ];
        let mut call = import(std::ptr::null(), &shapes);
        call.abi = CallAbi::apple_aapcs64();
        check_lowering(call);
    }

    fn check_lowering(call: FastImport) {
        use microlift::backend::ArtifactBackend;
        use microlift::cranelift_codegen::isa::CallConv;
        let bytes = [BL, RET_X9].map(u32::to_le_bytes).concat();
        let mut config = LifterConfig::default();
        config.register_fast(CALLEE, call);
        for triple in [
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-gnu",
            "riscv64-unknown-linux-gnu",
        ] {
            let mut code = lift_to_code::<Aarch64>(&bytes, CALLER, config.clone()).unwrap();
            let cc = CallConv::triple_default(&triple.parse().unwrap());
            code.func.signature.call_conv = cc;
            assert_eq!(code.imports.len(), 1);
            code.imports[0].signature.call_conv = cc;
            for sig in code.func.dfg.signatures.values_mut() {
                sig.call_conv = cc;
            }
            // The AArch64 host plan uses i128 for an indivisible aligned pair.
            let flags = (triple.starts_with("x86_64")
                && code.imports[0]
                    .signature
                    .params
                    .iter()
                    .any(|p| p.value_type.bits() == 128))
            .then(|| {
                use microlift::cranelift_codegen::settings::{self, Configurable};
                let mut flags = settings::builder();
                flags.enable("enable_llvm_abi_extensions").unwrap();
                settings::Flags::new(flags)
            });
            ArtifactBackend::compile_lifted_to_object(code, Some(triple), flags, &[]).unwrap();
        }
    }

    #[test]
    fn a_sysv_aggregate_import_stays_slow_for_an_aarch64_guest() {
        let mut config = config(false);
        config.register_fast(
            CALLEE,
            FastImport::aggregate(
                "test",
                "sysv",
                0,
                AggregateSignature::new(&[structure(&[U; 2])])
                    .unwrap()
                    .into(),
            ),
        );
        let mut runtime = guest(&config, &[BL, RET_X9], &[]);
        assert_eq!(
            unsafe { runtime.step() },
            Step::Exit(ExitReason::ImportedFunctionCall)
        );
        assert_eq!(runtime.ctx.pc, CALLER + 4);
    }
}
