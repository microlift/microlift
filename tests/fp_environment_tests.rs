//! `MXCSR` on the host's own control and status registers ([`microlift::core::fpenv`]): what guest arithmetic
//! does under it, and where the switch to and from the host's own environment happens.
#![cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]

use microlift::arch::x86_64::{X86_64, pin};
use microlift::context::{MXCSR_RESET, mxcsr};
use microlift::core::abi::CallAbi;
use microlift::core::bridge::{BridgeEffects, BridgeImport, RegMask};
use microlift::core::fpenv::{fpcr, fpsr};
use microlift::core::link::{BlockLinkConfig, BlockLinkEntry};
use microlift::core::optimize::{Optimization, Optimizations};
use microlift::core::pin::PinnedAbi;
use microlift::core::{GuestArch, LifterConfig, lift_to_code};
use microlift::cranelift_codegen::ir::{Function, Opcode};
use microlift::function_traits::{DynamicSymbol, trampoline_func};
use microlift::testkit::prelude::*;
use microlift::testkit::{DEFAULT_LIFT_BASE, EXIT_TRAMPOLINE};
use std::arch::asm;
use std::sync::atomic::{AtomicU64, Ordering};

const IE: u32 = 1 << mxcsr::IE;
const DE: u32 = 1 << mxcsr::DE;
const ZE: u32 = 1 << mxcsr::ZE;
const OE: u32 = 1 << mxcsr::OE;
const UE: u32 = 1 << mxcsr::UE;
const PE: u32 = 1 << mxcsr::PE;
const DAZ: u32 = 1 << mxcsr::DAZ;
const FTZ: u32 = 1 << mxcsr::FTZ;
const DOWN: u32 = 1 << mxcsr::RC_DOWN;
const UP: u32 = 1 << mxcsr::RC_UP;
const FLAGS: u32 = IE | DE | ZE | OE | UE | PE;

const DENORMAL: u32 = 1;
const QUIET_NAN: u32 = 0x7FC0_0001;
const SIGNALING_NAN: u32 = 0x7F80_0003;

use host::{
    GUEST_MODES, HOST_CONTROL, HOST_STATUS, NATIVE, environments, host_control, host_status,
    set_host_control, set_host_status,
};

/// The host's own registers, and an environment in them no default would be mistaken for.
#[cfg(target_arch = "aarch64")]
mod host {
    use super::*;

    pub const BASELINE: FpEnvironment = FpEnvironment::Native { afp: false };
    pub const ALTERNATE: FpEnvironment = FpEnvironment::Native { afp: true };
    /// Any processor of this architecture has it.
    pub const NATIVE: FpEnvironment = BASELINE;

    pub const DEFAULT_CONTROL: u64 = 0;
    pub const HOST_CONTROL: u64 = 1 << fpcr::RM;
    pub const HOST_STATUS: u64 = 1 << fpsr::DZC;
    /// Status bits no exception of [`DIVIDE_CALL_DIVIDE`] raises.
    pub const OVERFLOW: u64 = 1 << fpsr::OFC;
    /// `MXCSR.RC` up and `FTZ`.
    pub const GUEST_MODES: u64 = 1 << fpcr::RP | 1 << fpcr::FZ;

    /// The native environments this processor has.
    pub fn environments() -> Vec<FpEnvironment> {
        match FpEnvironment::host() {
            ALTERNATE => vec![BASELINE, ALTERNATE],
            _ => vec![BASELINE],
        }
    }

    pub fn host_control() -> u64 {
        let control;
        unsafe { asm!("mrs {}, fpcr", out(reg) control) };
        control
    }

    pub fn set_host_control(control: u64) {
        unsafe { asm!("msr fpcr, {}", in(reg) control) };
    }

    pub fn host_status() -> u64 {
        let status;
        unsafe { asm!("mrs {}, fpsr", out(reg) status) };
        status
    }

    pub fn set_host_status(status: u64) {
        unsafe { asm!("msr fpsr, {}", in(reg) status) };
    }
}

#[cfg(target_arch = "x86_64")]
mod host {
    use super::*;

    pub const NATIVE: FpEnvironment = FpEnvironment::NativeMxcsr;

    pub const DEFAULT_CONTROL: u64 = MXCSR_RESET as u64;
    pub const HOST_CONTROL: u64 = (MXCSR_RESET | DOWN) as u64;
    pub const HOST_STATUS: u64 = ZE as u64;
    pub const OVERFLOW: u64 = OE as u64;
    pub const GUEST_MODES: u64 = (MXCSR_RESET | UP | FTZ) as u64;

    pub fn environments() -> Vec<FpEnvironment> {
        assert_eq!(FpEnvironment::host(), NATIVE);
        vec![NATIVE]
    }

    fn mxcsr() -> u32 {
        let mut value = 0u32;
        unsafe { asm!("stmxcsr [{}]", in(reg) &raw mut value) };
        value
    }

    fn set_mxcsr(value: u32) {
        unsafe { asm!("ldmxcsr [{}]", in(reg) &raw const value) };
    }

    pub fn host_control() -> u64 {
        u64::from(mxcsr() & !FLAGS)
    }

    pub fn set_host_control(control: u64) {
        set_mxcsr(mxcsr() & FLAGS | control as u32);
    }

    pub fn host_status() -> u64 {
        u64::from(mxcsr() & FLAGS)
    }

    pub fn set_host_status(status: u64) {
        set_mxcsr(mxcsr() & !FLAGS | status as u32);
    }
}

/// Run `op` then `ret` on two singles, giving `xmm0`'s low single and `MXCSR`.
fn single(environment: FpEnvironment, op: &[u8], a: u32, b: u32, control: u32) -> (u32, u32) {
    let mut bytes = op.to_vec();
    bytes.push(0xC3);
    let out = LiftTest::new(&bytes)
        .opt(Opt::Speed)
        .vector_xmm(true)
        .eliminate_dead_flags()
        .fp_environment(environment)
        .reg(|c| {
            c.xmm[0][0] = u64::from(a);
            c.xmm[1][0] = u64::from(b);
            c.mxcsr = control;
        })
        .no_unicorn()
        .run();
    assert_eq!(out.ctx.mxcsr & !FLAGS, control & !FLAGS);
    (out.ctx.xmm[0][0] as u32, out.ctx.mxcsr & FLAGS)
}

const ADDSS: &[u8] = &[0xF3, 0x0F, 0x58, 0xC1];
const MULSS: &[u8] = &[0xF3, 0x0F, 0x59, 0xC1];
const DIVSS: &[u8] = &[0xF3, 0x0F, 0x5E, 0xC1];
const MINSS: &[u8] = &[0xF3, 0x0F, 0x5D, 0xC1];
const UCOMISS: &[u8] = &[0x0F, 0x2E, 0xC1];
const COMISS: &[u8] = &[0x0F, 0x2F, 0xC1];
const RSQRTSS: &[u8] = &[0xF3, 0x0F, 0x52, 0xC1];

#[test]
fn arithmetic_rounds_as_mxcsr_says() {
    let (one, three) = (1f32.to_bits(), 3f32.to_bits());
    let (below, above) = (0x3EAA_AAAA, 0x3EAA_AAAB);
    for environment in environments() {
        for (rounding, third, minus_third) in [
            (0, above, above),
            (DOWN, below, above),
            (UP, above, below),
            (DOWN | UP, below, below),
        ] {
            let control = MXCSR_RESET | rounding;
            let sign = 1 << 31;
            assert_eq!(single(environment, DIVSS, one, three, control), (third, PE));
            let (result, _) = single(environment, DIVSS, one | sign, three, control);
            assert_eq!(result, minus_third | sign, "{environment:?} {rounding:#x}");
        }
    }
}

#[test]
fn each_exception_raises_its_flag() {
    let bits = f32::to_bits;
    for environment in environments() {
        let raised = |op, a, b| single(environment, op, a, b, MXCSR_RESET).1;
        assert_eq!(raised(ADDSS, bits(1.0), bits(2.0)), 0);
        assert_eq!(raised(DIVSS, bits(0.0), bits(0.0)), IE);
        assert_eq!(raised(DIVSS, bits(1.0), bits(0.0)), ZE);
        assert_eq!(raised(MULSS, bits(f32::MAX), bits(2.0)), OE | PE);
        assert_eq!(raised(MULSS, bits(1e-30), bits(1e-30)), UE | PE);
    }
    for environment in exact_environments() {
        let denormal = single(environment, ADDSS, DENORMAL, 0, MXCSR_RESET);
        assert_eq!(denormal, (DENORMAL, DE));
    }
}

#[test]
fn exception_flags_are_sticky() {
    for environment in environments() {
        let (_, flags) = single(environment, DIVSS, 1f32.to_bits(), 0, MXCSR_RESET | IE);
        assert_eq!(flags, IE | ZE);
    }
}

/// Those that have x86's denormal handling.
fn exact_environments() -> impl Iterator<Item = FpEnvironment> {
    environments()
        .into_iter()
        .filter(|environment| environment.has_x86_arithmetic())
}

#[test]
fn denormals_are_flushed_when_asked() {
    let one = 1f32.to_bits();
    let tiny = 1e-30f32.to_bits();
    for environment in environments() {
        let both = MXCSR_RESET | FTZ | DAZ;
        assert_eq!(single(environment, ADDSS, DENORMAL, 0, both), (0, 0));
        assert_eq!(single(environment, MULSS, tiny, tiny, both), (0, UE | PE));
        // The minimum is an operand, unchanged but for the flush.
        assert_eq!(single(environment, MINSS, one, DENORMAL, both), (0, 0));
    }
    for environment in exact_environments() {
        // Each mode by itself leaves the other's denormals alone.
        let small = f32::MIN_POSITIVE.to_bits();
        let half = 0.5f32.to_bits();
        let (result, _) = single(environment, MULSS, small, half, MXCSR_RESET | DAZ);
        assert_eq!(result, small >> 1);
        let (result, _) = single(environment, DIVSS, DENORMAL, DENORMAL, MXCSR_RESET | FTZ);
        assert_eq!(result, one);
    }
}

#[test]
fn only_an_ordered_compare_signals_a_quiet_nan() {
    let one = 1f32.to_bits();
    for environment in environments() {
        let raised = |op, a, b| single(environment, op, a, b, MXCSR_RESET).1;
        assert_eq!(raised(UCOMISS, QUIET_NAN, one), 0);
        assert_eq!(raised(UCOMISS, SIGNALING_NAN, one), IE);
        assert_eq!(raised(COMISS, QUIET_NAN, one), IE);
        assert_eq!(raised(MINSS, QUIET_NAN, one), IE);
    }
}

#[test]
fn a_reciprocal_estimate_raises_nothing() {
    for environment in environments() {
        for operand in [0f32, 3.0, -1.0] {
            let raised = single(environment, RSQRTSS, 0, operand.to_bits(), MXCSR_RESET).1;
            assert_eq!(raised, 0, "{environment:?} {operand}");
        }
    }
}

/// The exception is observable though the result, and the flags it feeds, are not.
#[test]
fn an_unused_result_still_raises_its_exception() {
    // divss xmm0, xmm1 ; ucomiss xmm0, xmm1 ; movaps xmm0, xmm1 ; test eax, eax
    let op = [DIVSS, UCOMISS, &[0x0F, 0x28, 0xC1], &[0x85, 0xC0]].concat();
    for environment in environments() {
        let (_, flags) = single(environment, &op, 1f32.to_bits(), 0, MXCSR_RESET);
        assert_eq!(flags, ZE);
    }
}

#[test]
fn an_out_of_range_conversion_is_only_invalid() {
    let isa = microlift::cranelift_native::builder()
        .unwrap()
        .finish(Opt::Speed.flags())
        .unwrap();
    for environment in environments() {
        // cvtsd2si eax, xmm0 ; ret
        let run = |value: f64| {
            LiftTest::new(&[0xF2, 0x0F, 0x2D, 0xC0, 0xC3])
                .vector_xmm(true)
                .specialize(Specialization::for_isa(&*isa))
                .fp_environment(environment)
                .reg(|c| c.xmm[0][0] = value.to_bits())
                .no_unicorn()
                .run()
                .ctx
        };
        assert_eq!(run(2.5).rax, 2);
        assert_eq!(run(2.5).mxcsr & FLAGS, PE);
        assert_eq!(run(f64::from(i32::MIN)).mxcsr & FLAGS, 0);
        let exact = environment == FpEnvironment::NativeMxcsr
            || Specialization::for_isa(&*isa).allows(Spec::FpToInt);
        if exact {
            let out = run(2_147_483_648.5);
            assert_eq!(out.rax, 0x8000_0000);
            assert_eq!(out.mxcsr & FLAGS, IE);
        }
    }
}

/// `ADDSUBPS` computes on each lane once, so a lane only the other operation makes invalid is not.
#[test]
fn addsub_raises_nothing_for_a_result_it_discards() {
    let infinity = u64::from(f32::INFINITY.to_bits());
    for environment in environments() {
        // addsubps xmm0, xmm1 ; ret: inf - -inf in the even lanes, inf + inf in the odd
        let out = LiftTest::new(&[0xF2, 0x0F, 0xD0, 0xC1, 0xC3])
            .vector_xmm(true)
            .fp_environment(environment)
            .reg(|c| {
                c.xmm[0] = [infinity << 32 | infinity; 2];
                c.xmm[1] = [infinity << 32 | infinity | 1 << 31; 2];
            })
            .no_unicorn()
            .run();
        assert_eq!(out.ctx.xmm[0], [infinity << 32 | infinity; 2]);
        assert_eq!(out.ctx.mxcsr & FLAGS, 0);
    }
}

/// x87 has an environment of its own.
#[test]
fn x87_neither_reads_nor_writes_mxcsr() {
    for environment in environments() {
        let mut memory = [1e-40f32.to_bits(), 0, 0, 0];
        // fld dword [rdi] ; fst dword [rdi+4] ; fstp qword [rdi+8] ; ret
        let out = LiftTest::new(&[0xD9, 0x07, 0xD9, 0x57, 0x04, 0xDD, 0x5F, 0x08, 0xC3])
            .fp_environment(environment)
            .reg(|c| {
                c.rdi = memory.as_mut_ptr() as u64;
                c.mxcsr = MXCSR_RESET | FTZ | DAZ | UP;
            })
            .no_unicorn()
            .run();
        assert_eq!(memory[1], memory[0]);
        let double = u64::from(memory[3]) << 32 | u64::from(memory[2]);
        assert_eq!(f64::from_bits(double), f64::from(1e-40f32));
        assert_eq!(out.ctx.mxcsr & FLAGS, 0);
    }
}

#[test]
fn guest_code_reads_and_replaces_its_flags_and_modes() {
    for environment in environments() {
        let mut memory = [0u32, MXCSR_RESET | UP, 0];
        // divss xmm0, xmm1 ; stmxcsr [rdi] ; ldmxcsr [rdi+4] ; divss xmm2, xmm3 ; stmxcsr [rdi+8] ; ret
        let bytes = [
            0xF3, 0x0F, 0x5E, 0xC1, 0x0F, 0xAE, 0x1F, 0x0F, 0xAE, 0x57, 0x04, 0xF3, 0x0F, 0x5E,
            0xD3, 0x0F, 0xAE, 0x5F, 0x08, 0xC3,
        ];
        let out = LiftTest::new(&bytes)
            .fp_environment(environment)
            .reg(|c| {
                c.rdi = memory.as_mut_ptr() as u64;
                c.xmm[0][0] = 1f32.to_bits().into();
                c.xmm[1][0] = 0;
                c.xmm[2][0] = (-1f32).to_bits().into();
                c.xmm[3][0] = 3f32.to_bits().into();
            })
            .no_unicorn()
            .run();
        assert_eq!(memory[0], MXCSR_RESET | ZE);
        assert_eq!(memory[2], MXCSR_RESET | UP | PE, "loading replaced ZE");
        assert_eq!(out.ctx.xmm[2][0] as u32, 0xBEAA_AAAA, "rounded up");
        assert_eq!(out.ctx.mxcsr, memory[2]);
    }
}

/// `CALL 0x2000 ; RET` at [`DEFAULT_LIFT_BASE`].
const CALL_IMPORT_RET: [u8; 6] = [0xE8, 0xFB, 0x0F, 0x00, 0x00, 0xC3];
const IMPORT_VA: u64 = 0x2000;

/// What the host has once `run` returns from guest code whose modes are [`GUEST_MODES`].
fn host_after(run: impl FnOnce()) -> (u64, u64) {
    set_host_control(HOST_CONTROL);
    set_host_status(HOST_STATUS);
    run();
    let after = (host_control(), host_status());
    set_host_control(host::DEFAULT_CONTROL);
    set_host_status(0);
    after
}

unsafe extern "C" fn read_control() -> u64 {
    host_control()
}

/// The control register a fast import sees, and the host's environment after the exit.
fn around_a_fast_import(
    environment: FpEnvironment,
    optimizations: Optimizations,
) -> (u64, (u64, u64)) {
    let symbol = DynamicSymbol::new("read_control", trampoline_func!(read_control));
    let mut harness = LiftTest::new(&CALL_IMPORT_RET)
        .fp_environment(environment)
        .optimizations(optimizations)
        .with_config(|c| c.register_fast_import(IMPORT_VA, symbol, CallAbi::sysv_amd64()))
        .reg(|c| c.mxcsr = MXCSR_RESET | UP | FTZ)
        .no_unicorn()
        .compile()
        .unwrap();
    let after = host_after(|| {
        harness.enter();
    });
    (harness.ctx.rax, after)
}

#[test]
fn host_code_runs_in_the_hosts_environment() {
    for environment in environments() {
        let (seen, after) = around_a_fast_import(environment, Optimizations::none());
        assert_eq!(seen, HOST_CONTROL);
        assert_eq!(after, (HOST_CONTROL, HOST_STATUS));
    }
}

#[test]
fn each_skipped_reset_leaves_only_its_own_modes_behind() {
    let skip = |optimizations: &[Optimization]| Optimizations::none().only(optimizations);
    let mxcsr = Optimization::UnsafeSkipMxcsrReset;
    let afp = Optimization::UnsafeSkipAfpReset;
    for environment in environments() {
        let alternate = if environment.uses_afp() {
            fpcr::ALTERNATE
        } else {
            0
        };
        for (optimizations, expected) in [
            (skip(&[mxcsr]), GUEST_MODES),
            (skip(&[afp]), HOST_CONTROL | alternate),
            (skip(&[mxcsr, afp]), GUEST_MODES | alternate),
        ] {
            let (seen, (control, _)) = around_a_fast_import(environment, optimizations);
            assert_eq!(seen, expected, "{environment:?} {optimizations:?}");
            assert_eq!(control, expected, "{environment:?} {optimizations:?}");
        }
    }
}

static BRIDGE_SAW: AtomicU64 = AtomicU64::new(0);

unsafe extern "C" fn change_mxcsr(ctx: *mut RegisterContext, _va: u64) -> u32 {
    let ctx = unsafe { &mut *ctx };
    BRIDGE_SAW.store(u64::from(ctx.mxcsr), Ordering::SeqCst);
    assert_eq!(host_control(), host::DEFAULT_CONTROL);
    // The host's own exceptions are not the guest's.
    set_host_status(host::OVERFLOW);
    ctx.mxcsr = MXCSR_RESET | DOWN;
    0
}

/// divss xmm0, xmm1 ; call 0x2000 ; divss xmm2, xmm3 ; ret
const DIVIDE_CALL_DIVIDE: [u8; 14] = [
    0xF3, 0x0F, 0x5E, 0xC1, 0xE8, 0xF7, 0x0F, 0x00, 0x00, 0xF3, 0x0F, 0x5E, 0xD3, 0xC3,
];

#[test]
fn a_bridge_reads_and_changes_mxcsr() {
    for environment in environments() {
        let bridge = BridgeImport::direct("change_mxcsr", change_mxcsr as *const u8);
        let out = LiftTest::new(&DIVIDE_CALL_DIVIDE)
            .fp_environment(environment)
            .with_config(|c| c.register_bridge_import(IMPORT_VA, bridge))
            .reg(|c| {
                c.xmm[0][0] = 1f32.to_bits().into();
                c.xmm[2][0] = 1f32.to_bits().into();
                c.xmm[3][0] = 3f32.to_bits().into();
            })
            .no_unicorn()
            .run();
        let saw = BRIDGE_SAW.load(Ordering::SeqCst);
        assert_eq!(saw, u64::from(MXCSR_RESET | ZE));
        assert_eq!(out.ctx.xmm[2][0] as u32, 0x3EAA_AAAA, "rounded down");
        assert_eq!(out.ctx.mxcsr, MXCSR_RESET | DOWN | PE);
    }
}

fn count(func: &Function, opcode: Opcode) -> usize {
    func.layout
        .blocks()
        .flat_map(|block| func.layout.block_insts(block))
        .filter(|&inst| func.dfg.insts[inst].opcode() == opcode)
        .count()
}

/// A bridge that declares it leaves the environment alone costs no flag traffic.
#[test]
fn a_masked_bridge_shares_the_status_flags() {
    let swaps = |mask: RegMask| {
        let bridge = BridgeImport::direct("masked", change_mxcsr as *const u8)
            .with_effects(BridgeEffects::new(mask, mask));
        let mut config = LifterConfig {
            fp_environment: NATIVE,
            ..LifterConfig::default()
        };
        config.register_bridge_import(IMPORT_VA, bridge);
        let code = lift_to_code::<X86_64>(&DIVIDE_CALL_DIVIDE, 0x1000, config).unwrap();
        count(&code.func, Opcode::SwapFpStatus)
    };
    let full = swaps(RegMask::ALL);
    let masked = swaps(RegMask::ALL.without_fp_environment());
    assert_eq!(full - masked, 2);
}

/// Compile an empty region lifted for `environment` on this host with other settings.
fn compile_with(
    environment: FpEnvironment,
    flags: microlift::cranelift_codegen::settings::Flags,
    settings: &[(&str, &str)],
) -> microlift::Result<()> {
    let config = LifterConfig {
        fp_environment: environment,
        ..LifterConfig::default()
    };
    let code = lift_to_code::<X86_64>(&[0xC3], 0x1000, config)?;
    microlift::backend::CraneliftBackend::with_flags(flags, settings)?.compile_lifted(code)?;
    Ok(())
}

#[test]
fn the_isa_must_match_the_environment() {
    let flags = |environment| Opt::Speed.flags_for(environment);
    let emulated = FpEnvironment::Emulated;
    let foreign = match NATIVE {
        FpEnvironment::NativeMxcsr => FpEnvironment::Native { afp: false },
        _ => FpEnvironment::NativeMxcsr,
    };
    assert!(compile_with(NATIVE, flags(NATIVE), NATIVE.isa_settings()).is_ok());
    assert!(compile_with(emulated, flags(emulated), &[]).is_ok());
    assert!(compile_with(NATIVE, flags(emulated), &[]).is_err());
    assert!(compile_with(foreign, flags(foreign), &[]).is_err());
}

#[test]
#[cfg(target_arch = "aarch64")]
fn the_isa_must_match_the_alternate_behaviors() {
    use host::{ALTERNATE, BASELINE};
    let compile = compile_with;
    let emulated = FpEnvironment::Emulated;
    let flags = |environment| Opt::Speed.flags_for(environment);
    assert!(compile(BASELINE, flags(BASELINE), ALTERNATE.isa_settings()).is_err());
    assert!(compile(ALTERNATE, flags(BASELINE), &[]).is_err());
    assert!(compile(emulated, flags(emulated), ALTERNATE.isa_settings()).is_err());
}

/// Enough rows that [`DEFAULT_LIFT_BASE`] and [`SECOND`] do not share one.
const ROWS: u32 = 4096;
const SECOND: u64 = 0x2000;

fn pinned_link() -> BlockLinkConfig {
    let abi = PinnedAbi::new().with(pin::RSP).with(pin::RAX);
    BlockLinkConfig::new(ROWS).pinned(abi)
}

#[test]
fn only_the_entry_thunk_switches_environments() {
    let config = LifterConfig {
        fp_environment: NATIVE,
        block_link: Some(pinned_link()),
        ..LifterConfig::default()
    };
    let code = lift_to_code::<X86_64>(&[DIVSS, &[0xC3]].concat(), 0x1000, config).unwrap();
    let thunk = code.entry_thunk.unwrap();
    for opcode in [Opcode::SwapFpControl, Opcode::SwapFpStatus] {
        assert_eq!(count(&code.func, opcode), 0);
        assert_eq!(count(&thunk, opcode), 2);
    }
}

#[test]
#[cfg_attr(
    target_arch = "x86_64",
    ignore = "a tail call needs frame pointers there, which the testkit does not ask for"
)]
fn a_link_carries_the_environment_to_the_next_region() {
    for environment in environments() {
        let region = |bytes: &[u8], at| {
            LiftTest::new(bytes)
                .at(at)
                .image_base(at)
                .fp_environment(environment)
                .with_config(|c| c.block_link = Some(pinned_link()))
                .no_unicorn()
                .compile()
                .unwrap()
        };
        let mut memory = MXCSR_RESET | UP;
        // divss xmm0, xmm1 ; ldmxcsr [rdi] ; ret, then divss xmm2, xmm3 ; ret
        let first = [DIVSS, &[0x0F, 0xAE, 0x17, 0xC3]].concat();
        let mut first = region(&first, DEFAULT_LIFT_BASE);
        let second = region(&[0xF3, 0x0F, 0x5E, 0xD3, 0xC3], SECOND);
        let mut table = vec![BlockLinkEntry::default(); ROWS as usize];
        table[pinned_link().slot(SECOND)] = BlockLinkEntry {
            guest_pc: SECOND,
            code: second.link_target as u64,
            image_base: SECOND,
            reserved: 0,
        };
        let ctx = &mut first.ctx;
        ctx.link_table = table.as_mut_ptr();
        ctx.rdi = &raw mut memory as u64;
        ctx.xmm[0][0] = 1f32.to_bits().into();
        ctx.xmm[2][0] = 1f32.to_bits().into();
        ctx.xmm[3][0] = 3f32.to_bits().into();
        ctx.rsp -= 8;
        // SAFETY: both words are in the stack the harness owns.
        unsafe { (ctx.rsp as *mut [u64; 2]).write([SECOND, EXIT_TRAMPOLINE]) };

        let after = host_after(|| {
            assert_eq!(first.enter(), ExitReason::Return);
        });
        assert_eq!(first.ctx.xmm[2][0] as u32, 0x3EAA_AAAB, "rounded up");
        assert_eq!(first.ctx.mxcsr, MXCSR_RESET | UP | PE);
        assert_eq!(after, (HOST_CONTROL, HOST_STATUS));
    }
}

/// What a host needs to take over from guest code it interrupted.
#[test]
fn the_register_mapping_is_available_to_the_host() {
    let guest = MXCSR_RESET | UP | FTZ;
    let raised = 1 << fpsr::IOC | 1 << fpsr::UFC | 1 << fpsr::IDC;
    let modes = 1 << fpcr::RP | 1 << fpcr::FZ;
    let baseline = RegisterContext::fp_environment(false);
    assert_eq!(baseline.host_control(guest), modes);
    assert_eq!(baseline.guest_flags(raised), IE | UE | PE);
    let alternate = RegisterContext::fp_environment(true);
    assert_eq!(alternate.host_control(guest), modes | fpcr::ALTERNATE);
    assert_eq!(alternate.guest_flags(raised), IE | UE | DE);

    let x86_64 = X86_64::fp_environment(FpEnvironment::NativeMxcsr).unwrap();
    assert_eq!(x86_64.host_control(guest | IE), guest.into());
    // A host must not trap on what the guest unmasks.
    assert_eq!(x86_64.host_control(UP), (MXCSR_RESET | UP).into());
    assert_eq!(x86_64.guest_flags((guest | IE | DE).into()), IE | DE);
}

/// An AArch64 guest's NaN rules are not x86's.
#[test]
fn an_aarch64_guest_refuses_an_x86_environment() {
    use microlift::arch::aarch64::Aarch64;
    assert!(Aarch64::fp_environment(FpEnvironment::NativeMxcsr).is_none());
    assert!(Aarch64::fp_environment(FpEnvironment::Native { afp: true }).is_none());
    assert!(Aarch64::fp_environment(FpEnvironment::Native { afp: false }).is_some());
}

/// Lifted code against the processor running the same instruction.
#[cfg(target_arch = "x86_64")]
mod against_the_processor {
    use super::*;

    const OPERANDS: [[u32; 4]; 7] = [
        [0x3F80_0000, 0x4040_0000, 0xBFC0_0000, 0x0000_0000],
        [0x0000_0001, 0x8000_0001, 0x007F_FFFF, 0x0080_0000],
        [0x7F80_0000, 0xFF80_0000, 0x7F7F_FFFF, 0xFF7F_FFFF],
        [QUIET_NAN, SIGNALING_NAN, 0xFFC0_0005, 0xFF80_0007],
        [0x4F00_0000, 0xCF00_0000, 0x4EFF_FFFF, 0x5F00_0000],
        [0x8000_0000, 0x3F00_0000, 0x4020_0000, 0x3400_0000],
        [0x2000_0001, 0x1FFF_FFFF, 0x0100_0000, 0x7E80_0001],
    ];

    #[derive(Debug, PartialEq)]
    struct State {
        xmm0: [u64; 2],
        rax: u64,
        mxcsr: u32,
    }

    struct Case {
        name: &'static str,
        bytes: &'static [u8],
        run: fn([u64; 2], [u64; 2], u64, u32) -> State,
    }

    macro_rules! cases {
        ($($text:literal => $bytes:expr,)*) => {
            &[$(Case {
                name: $text,
                bytes: &$bytes,
                run: |a, b, rax, control| {
                    let mut xmm0 = a;
                    let mut result = rax;
                    let mut saved = 0u32;
                    let mut mxcsr = control;
                    // SAFETY: the instruction touches only these registers and `MXCSR`, which is
                    // put back.
                    unsafe {
                        asm!(
                            "movups xmm0, [{a}]",
                            "movups xmm1, [{b}]",
                            "stmxcsr [{saved}]",
                            "ldmxcsr [{mxcsr}]",
                            $text,
                            "stmxcsr [{mxcsr}]",
                            "ldmxcsr [{saved}]",
                            "movups [{a}], xmm0",
                            a = in(reg) &raw mut xmm0,
                            b = in(reg) &raw const b,
                            saved = in(reg) &raw mut saved,
                            mxcsr = in(reg) &raw mut mxcsr,
                            inout("rax") result,
                            out("xmm0") _,
                            out("xmm1") _,
                        );
                    }
                    State { xmm0, rax: result, mxcsr }
                },
            }),*]
        };
    }

    const CASES: &[Case] = cases! {
        "addss xmm0, xmm1" => [0xF3, 0x0F, 0x58, 0xC1],
        "addsd xmm0, xmm1" => [0xF2, 0x0F, 0x58, 0xC1],
        "addps xmm0, xmm1" => [0x0F, 0x58, 0xC1],
        "addpd xmm0, xmm1" => [0x66, 0x0F, 0x58, 0xC1],
        "subss xmm0, xmm1" => [0xF3, 0x0F, 0x5C, 0xC1],
        "subps xmm0, xmm1" => [0x0F, 0x5C, 0xC1],
        "mulss xmm0, xmm1" => [0xF3, 0x0F, 0x59, 0xC1],
        "mulsd xmm0, xmm1" => [0xF2, 0x0F, 0x59, 0xC1],
        "mulps xmm0, xmm1" => [0x0F, 0x59, 0xC1],
        "divss xmm0, xmm1" => [0xF3, 0x0F, 0x5E, 0xC1],
        "divsd xmm0, xmm1" => [0xF2, 0x0F, 0x5E, 0xC1],
        "divps xmm0, xmm1" => [0x0F, 0x5E, 0xC1],
        "sqrtss xmm0, xmm1" => [0xF3, 0x0F, 0x51, 0xC1],
        "sqrtsd xmm0, xmm1" => [0xF2, 0x0F, 0x51, 0xC1],
        "sqrtps xmm0, xmm1" => [0x0F, 0x51, 0xC1],
        "minss xmm0, xmm1" => [0xF3, 0x0F, 0x5D, 0xC1],
        "minsd xmm0, xmm1" => [0xF2, 0x0F, 0x5D, 0xC1],
        "minps xmm0, xmm1" => [0x0F, 0x5D, 0xC1],
        "maxss xmm0, xmm1" => [0xF3, 0x0F, 0x5F, 0xC1],
        "maxps xmm0, xmm1" => [0x0F, 0x5F, 0xC1],
        "cvtss2sd xmm0, xmm1" => [0xF3, 0x0F, 0x5A, 0xC1],
        "cvtsd2ss xmm0, xmm1" => [0xF2, 0x0F, 0x5A, 0xC1],
        "cvtps2pd xmm0, xmm1" => [0x0F, 0x5A, 0xC1],
        "cvtpd2ps xmm0, xmm1" => [0x66, 0x0F, 0x5A, 0xC1],
        "cvtdq2ps xmm0, xmm1" => [0x0F, 0x5B, 0xC1],
        "cvtps2dq xmm0, xmm1" => [0x66, 0x0F, 0x5B, 0xC1],
        "cvttps2dq xmm0, xmm1" => [0xF3, 0x0F, 0x5B, 0xC1],
        "cvtpd2dq xmm0, xmm1" => [0xF2, 0x0F, 0xE6, 0xC1],
        "cvttpd2dq xmm0, xmm1" => [0x66, 0x0F, 0xE6, 0xC1],
        "cvtss2si eax, xmm1" => [0xF3, 0x0F, 0x2D, 0xC1],
        "cvttss2si eax, xmm1" => [0xF3, 0x0F, 0x2C, 0xC1],
        "cvtsd2si rax, xmm1" => [0xF2, 0x48, 0x0F, 0x2D, 0xC1],
        "cvtsi2ss xmm0, eax" => [0xF3, 0x0F, 0x2A, 0xC0],
        "roundss xmm0, xmm1, 0" => [0x66, 0x0F, 0x3A, 0x0A, 0xC1, 0x00],
        "roundss xmm0, xmm1, 9" => [0x66, 0x0F, 0x3A, 0x0A, 0xC1, 0x09],
        "roundps xmm0, xmm1, 2" => [0x66, 0x0F, 0x3A, 0x08, 0xC1, 0x02],
        "roundps xmm0, xmm1, 4" => [0x66, 0x0F, 0x3A, 0x08, 0xC1, 0x04],
        "roundsd xmm0, xmm1, 12" => [0x66, 0x0F, 0x3A, 0x0B, 0xC1, 0x0C],
        "cmpps xmm0, xmm1, 0" => [0x0F, 0xC2, 0xC1, 0x00],
        "cmpps xmm0, xmm1, 1" => [0x0F, 0xC2, 0xC1, 0x01],
        "cmpss xmm0, xmm1, 2" => [0xF3, 0x0F, 0xC2, 0xC1, 0x02],
        "cmpps xmm0, xmm1, 3" => [0x0F, 0xC2, 0xC1, 0x03],
        "cmpss xmm0, xmm1, 4" => [0xF3, 0x0F, 0xC2, 0xC1, 0x04],
        "cmpps xmm0, xmm1, 5" => [0x0F, 0xC2, 0xC1, 0x05],
        "cmppd xmm0, xmm1, 6" => [0x66, 0x0F, 0xC2, 0xC1, 0x06],
        "ucomiss xmm0, xmm1; seta al" => [0x0F, 0x2E, 0xC1, 0x0F, 0x97, 0xC0],
        "comisd xmm0, xmm1; setb al" => [0x66, 0x0F, 0x2F, 0xC1, 0x0F, 0x92, 0xC0],
        "addsubps xmm0, xmm1" => [0xF2, 0x0F, 0xD0, 0xC1],
        "haddps xmm0, xmm1" => [0xF2, 0x0F, 0x7C, 0xC1],
    };

    fn vector(lanes: [u32; 4]) -> [u64; 2] {
        let pair = |low: u32, high: u32| u64::from(high) << 32 | u64::from(low);
        [pair(lanes[0], lanes[1]), pair(lanes[2], lanes[3])]
    }

    fn rotated(lanes: [u32; 4], by: usize) -> [u64; 2] {
        let mut lanes = lanes;
        lanes.rotate_left(by);
        vector(lanes)
    }

    /// The SDM ranks a NaN before a denormal, so `CMPUNORD` of the two raises no `DE`; Rosetta 2
    /// raises it.
    fn orders_a_denormal_and_a_nan(a: [u64; 2], b: [u64; 2]) -> bool {
        let singles = |v: [u64; 2]| v.map(|half| [half as u32, (half >> 32) as u32]);
        let pairs = singles(a)
            .into_iter()
            .flatten()
            .zip(singles(b).into_iter().flatten());
        pairs.into_iter().any(|(a, b)| {
            let (a, b) = (f32::from_bits(a), f32::from_bits(b));
            a.is_subnormal() && b.is_nan() || a.is_nan() && b.is_subnormal()
        })
    }

    fn check(vector_xmm: bool) {
        let controls: Vec<u32> = [0, DOWN, UP, DOWN | UP]
            .into_iter()
            .flat_map(|rounding| {
                [0, FTZ, DAZ, FTZ | DAZ].map(|flush| MXCSR_RESET | rounding | flush)
            })
            .collect();
        let doubles = [
            [1f64, 3.0],
            [f64::NAN, -0.0],
            [2_147_483_648.5, -2_147_483_648.5],
            [f64::MIN_POSITIVE / 2.0, f64::MAX],
            [2.5, f64::NEG_INFINITY],
        ]
        .map(|lanes| lanes.map(f64::to_bits));
        let singles = OPERANDS
            .into_iter()
            .flat_map(|lanes| (0..4).map(move |by| rotated(lanes, by)));
        let operands: Vec<[u64; 2]> = singles.chain(doubles).collect();

        for &Case { name, bytes, run } in CASES {
            let program = [bytes, &[0xC3]].concat();
            let mut lifted = LiftTest::new(&program)
                .opt(Opt::Speed)
                .vector_xmm(vector_xmm)
                .fp_environment(NATIVE)
                .no_unicorn()
                .compile()
                .unwrap();
            let start = lifted.ctx;
            for (i, &a) in operands.iter().enumerate() {
                for (j, &b) in operands.iter().enumerate() {
                    let control = controls[(i + j) % controls.len()];
                    let rax = a[0] ^ b[1];
                    lifted.ctx = start;
                    lifted.ctx.rax = rax;
                    lifted.ctx.xmm[0] = a;
                    lifted.ctx.xmm[1] = b;
                    lifted.ctx.mxcsr = control;
                    // SAFETY: the word is in the stack the harness owns.
                    unsafe { (lifted.ctx.rsp as *mut u64).write(EXIT_TRAMPOLINE) };
                    assert_eq!(lifted.enter(), ExitReason::Return);
                    let actual = State {
                        xmm0: lifted.ctx.xmm[0],
                        rax: lifted.ctx.rax,
                        mxcsr: lifted.ctx.mxcsr,
                    };
                    let mut expected = run(a, b, rax, control);
                    if name.ends_with(", 3") && orders_a_denormal_and_a_nan(a, b) {
                        expected.mxcsr = expected.mxcsr & !DE | actual.mxcsr & DE;
                    }
                    assert_eq!(
                        actual, expected,
                        "{name} {a:x?} {b:x?} mxcsr {control:#x}, vectors {vector_xmm}"
                    );
                }
            }
        }
    }

    #[test]
    fn whole_register_lowerings_agree() {
        check(true);
    }

    #[test]
    fn lane_by_lane_lowerings_agree() {
        check(false);
    }
}
