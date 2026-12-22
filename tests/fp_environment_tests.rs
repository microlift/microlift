//! `MXCSR` on the host's `FPCR`/`FPSR` ([`microlift::core::fpenv`]): what guest arithmetic does under it, and
//! where the switch to and from the host's own environment happens.
#![cfg(target_arch = "aarch64")]

use microlift::arch::x86_64::{X86_64, pin};
use microlift::context::{MXCSR_RESET, mxcsr};
use microlift::core::abi::CallAbi;
use microlift::core::bridge::{BridgeEffects, BridgeImport, RegMask};
use microlift::core::fpenv::{fpcr, fpsr};
use microlift::core::link::{BlockLinkConfig, BlockLinkEntry};
use microlift::core::optimize::{Optimization, Optimizations};
use microlift::core::pin::PinnedAbi;
use microlift::core::{LifterConfig, lift_to_code};
use microlift::cranelift_codegen::ir::{Function, Opcode};
use microlift::function_traits::{DynamicSymbol, trampoline_func};
use microlift::testkit::prelude::*;
use microlift::testkit::{DEFAULT_LIFT_BASE, EXIT_TRAMPOLINE};
use std::arch::asm;
use std::sync::atomic::{AtomicU64, Ordering};

const BASELINE: FpEnvironment = FpEnvironment::Native { afp: false };
const ALTERNATE: FpEnvironment = FpEnvironment::Native { afp: true };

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

/// The native environments this processor has.
fn environments() -> Vec<FpEnvironment> {
    match FpEnvironment::host() {
        ALTERNATE => vec![BASELINE, ALTERNATE],
        _ => vec![BASELINE],
    }
}

fn host_control() -> u64 {
    let control;
    unsafe { asm!("mrs {}, fpcr", out(reg) control) };
    control
}

fn set_host_control(control: u64) {
    unsafe { asm!("msr fpcr, {}", in(reg) control) };
}

fn host_status() -> u64 {
    let status;
    unsafe { asm!("mrs {}, fpsr", out(reg) status) };
    status
}

fn set_host_status(status: u64) {
    unsafe { asm!("msr fpsr, {}", in(reg) status) };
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
    if environments().contains(&ALTERNATE) {
        let denormal = single(ALTERNATE, ADDSS, DENORMAL, 0, MXCSR_RESET);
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
    if environments().contains(&ALTERNATE) {
        // Each mode by itself leaves the other's denormals alone.
        let small = f32::MIN_POSITIVE.to_bits();
        let half = 0.5f32.to_bits();
        let (result, _) = single(ALTERNATE, MULSS, small, half, MXCSR_RESET | DAZ);
        assert_eq!(result, small >> 1);
        let (result, _) = single(ALTERNATE, DIVSS, DENORMAL, DENORMAL, MXCSR_RESET | FTZ);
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
        if Specialization::for_isa(&*isa).allows(Spec::FpToInt) {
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

/// An environment no default would be mistaken for.
const HOST_CONTROL: u64 = 1 << fpcr::RM;
const HOST_STATUS: u64 = 1 << fpsr::DZC;
const GUEST_MODES: u64 = 1 << fpcr::RP | 1 << fpcr::FZ;

/// What the host has once `run` returns from guest code whose modes are [`GUEST_MODES`].
fn host_after(run: impl FnOnce()) -> (u64, u64) {
    set_host_control(HOST_CONTROL);
    set_host_status(HOST_STATUS);
    run();
    let after = (host_control(), host_status());
    set_host_control(0);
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
    assert_eq!(host_control(), 0);
    // The host's own exceptions are not the guest's.
    set_host_status(1 << fpsr::OFC);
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
            fp_environment: BASELINE,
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

#[test]
fn the_isa_must_match_the_environment() {
    let compile = |environment: FpEnvironment, flags, settings| {
        let config = LifterConfig {
            fp_environment: environment,
            ..LifterConfig::default()
        };
        let code = lift_to_code::<X86_64>(&[0xC3], 0x1000, config).unwrap();
        microlift::backend::CraneliftBackend::with_flags(flags, settings)
            .unwrap()
            .compile_lifted(code)
            .map(|_| ())
    };
    let emulated = FpEnvironment::Emulated;
    let flags = |environment| Opt::Speed.flags_for(environment);
    assert!(compile(BASELINE, flags(BASELINE), BASELINE.isa_settings()).is_ok());
    assert!(compile(BASELINE, flags(emulated), &[]).is_err());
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
        fp_environment: BASELINE,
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
    let baseline = RegisterContext::fp_environment(false);
    assert_eq!(baseline.host_control(guest), GUEST_MODES);
    assert_eq!(baseline.guest_flags(raised), IE | UE | PE);
    let alternate = RegisterContext::fp_environment(true);
    assert_eq!(alternate.host_control(guest), GUEST_MODES | fpcr::ALTERNATE);
    assert_eq!(alternate.guest_flags(raised), IE | UE | DE);
}
