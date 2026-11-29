//! `MXCSR` and x87 environment instructions (STMXCSR, LDMXCSR, FNSTENV, FLDENV, FNCLEX, FNINIT, FWAIT).
//! Written against compiler sequences (`fesetround`, `feholdexcept`) rather than isolated opcodes.

use microlift::context::{MXCSR_RESET, X87_CW_RESET};
use microlift::testkit::prelude::*;

fn run_test(bytes: &[u8], ctx: RegisterContext) -> RegisterContext {
    LiftTest::new(bytes).ctx(ctx).run().ctx
}

/// 64-byte host buffer addressed via `RSI` (guest VA == host VA).
fn scratch() -> (Box<[u8; 64]>, u64) {
    let buf = Box::new([0u8; 64]);
    let va = buf.as_ptr() as u64;
    (buf, va)
}

fn rd32(buf: &[u8; 64], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn rd16(buf: &[u8; 64], off: usize) -> u16 {
    u16::from_le_bytes(buf[off..off + 2].try_into().unwrap())
}

// ---------------------------------------------------------------- STMXCSR --

// Run a source-only or binary register instruction and expose its guest MXCSR.
fn numeric_result(prefix: &[u8], a: [u64; 2], b: [u64; 2], mxcsr: u32, vector: bool) -> RegisterContext {
    let mut bytes = prefix.to_vec();
    bytes.push(0xc3);
    let mut ctx = RegisterContext::default();
    ctx.xmm.0[0] = a;
    ctx.xmm.0[1] = b;
    ctx.mxcsr = mxcsr;
    sse_result(&bytes, ctx, vector)
}

/// Reset `MXCSR` is 0x1F80, not zero.
#[test]
fn test_stmxcsr_stores_reset_value() {
    let (buf, va) = scratch();
    // stmxcsr [rsi] ; ret
    let bytes = [0x0F, 0xAE, 0x1E, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    run_test(&bytes, ctx);
    assert_eq!(rd32(&buf, 0), MXCSR_RESET);
}

/// Writes exactly four bytes.
#[test]
fn test_stmxcsr_writes_four_bytes_only() {
    let (buf, va) = scratch();
    let bytes = [0x0F, 0xAE, 0x1E, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    ctx.mxcsr = 0xFFFF;
    run_test(&bytes, ctx);
    assert_eq!(rd32(&buf, 0), 0xFFFF);
    assert!(
        buf[4..].iter().all(|&b| b == 0),
        "stmxcsr must not touch memory past the m32 operand"
    );
}

/// The context field is authoritative.
#[test]
fn test_stmxcsr_reflects_context_field() {
    let (buf, va) = scratch();
    // stmxcsr [rsi+4] ; ret
    let bytes = [0x0F, 0xAE, 0x5E, 0x04, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    ctx.mxcsr = 0x0000_9FA5;
    run_test(&bytes, ctx);
    assert_eq!(rd32(&buf, 4), 0x0000_9FA5);
    assert_eq!(rd32(&buf, 0), 0, "displacement must be honoured");
}

// ---------------------------------------------------------------- LDMXCSR --

/// Every defined bit round-trips.
#[test]
fn test_ldmxcsr_loads_all_defined_bits() {
    for value in [0x0000u32, 0x1F80, 0xFFFF, 0x6000, 0x8040, 0x003F] {
        let (mut buf, va) = scratch();
        buf[0..4].copy_from_slice(&value.to_le_bytes());
        // ldmxcsr [rsi] ; ret
        let bytes = [0x0F, 0xAE, 0x16, 0xC3];
        let mut ctx = RegisterContext::default();
        ctx.rsi = va;
        let ctx = run_test(&bytes, ctx);
        assert_eq!(ctx.mxcsr, value, "ldmxcsr {value:#x}");
    }
}

/// Reserved bits 31:16 are dropped (no #GP modelled).
#[test]
fn test_ldmxcsr_drops_reserved_bits() {
    let (mut buf, va) = scratch();
    buf[0..4].copy_from_slice(&0xDEAD_1F80u32.to_le_bytes());
    let bytes = [0x0F, 0xAE, 0x16, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(ctx.mxcsr, 0x1F80);
}

/// LDMXCSR then STMXCSR is the identity on defined bits.
#[test]
fn test_ldmxcsr_stmxcsr_roundtrip() {
    let (mut buf, va) = scratch();
    buf[0..4].copy_from_slice(&0x0000_BFC1u32.to_le_bytes());
    // ldmxcsr [rsi] ; stmxcsr [rsi+4] ; ret
    let bytes = [0x0F, 0xAE, 0x16, 0x0F, 0xAE, 0x5E, 0x04, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    let out = run_test(&bytes, ctx);
    assert_eq!(out.mxcsr, 0xBFC1);
    assert_eq!(rd32(&buf, 4), 0xBFC1);
}

/// The AVX encodings (`C5 F8 AE /2`, `/3`) are the same instruction.
#[test]
fn test_vldmxcsr_vstmxcsr() {
    let (mut buf, va) = scratch();
    buf[0..4].copy_from_slice(&0x0000_5F80u32.to_le_bytes());
    // vldmxcsr [rsi] ; vstmxcsr [rsi+4] ; ret
    let bytes = [0xC5, 0xF8, 0xAE, 0x16, 0xC5, 0xF8, 0xAE, 0x5E, 0x04, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    let out = run_test(&bytes, ctx);
    assert_eq!(out.mxcsr, 0x5F80);
    assert_eq!(rd32(&buf, 4), 0x5F80);
}

/// The `fesetround(FE_DOWNWARD)` shape: read, rewrite RC, write back.
#[test]
fn test_fesetround_sequence() {
    let (buf, va) = scratch();
    #[rustfmt::skip]
    let bytes = [
        0x0F, 0xAE, 0x1E,                   // stmxcsr [rsi]
        0x8B, 0x06,                         // mov eax, [rsi]
        0x25, 0xFF, 0x9F, 0xFF, 0xFF,       // and eax, ~0x6000  (clear RC)
        0x0D, 0x00, 0x20, 0x00, 0x00,       // or  eax, 0x2000   (RC = down)
        0x89, 0x06,                         // mov [rsi], eax
        0x0F, 0xAE, 0x16,                   // ldmxcsr [rsi]
        0xC3,
    ];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    let out = run_test(&bytes, ctx);
    assert_eq!(out.mxcsr, 0x3F80, "RC=01 (toward -inf) on top of the reset");
    assert_eq!(rd32(&buf, 0), 0x3F80);
}

// ----------------------------------------------------------------- FNSTENV --

/// 32-bit layout: control +0, status +4, tag +8, rest zero.
#[test]
fn test_fnstenv_28byte_layout() {
    let (buf, va) = scratch();
    // fnstenv [rsi] ; ret
    let bytes = [0xD9, 0x36, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    ctx.fpu_cw = 0x0300; // extended precision, all exceptions *unmasked*
    ctx.fpu_sw = 0x4100; // C3 | C0
    ctx.fpu_top = 3;
    ctx.fpu_tag = 0; // every register empty
    run_test(&bytes, ctx);

    assert_eq!(rd16(&buf, 0), 0x0300, "FCW at +0 (pre-masking value)");
    assert_eq!(
        rd16(&buf, 4),
        0x4100 | (3 << 11),
        "FSW at +4, with the live TOP merged in"
    );
    assert_eq!(rd16(&buf, 8), 0xFFFF, "FTW at +8: all eight regs empty");
    // Reserved halves and the (unmodelled) pointer fields.
    for off in [2, 6, 10, 12, 16, 20, 24] {
        assert_eq!(rd16(&buf, off), 0, "environment offset {off} must be zero");
    }
    assert!(
        buf[28..].iter().all(|&b| b == 0),
        "fnstenv must write exactly 28 bytes"
    );
}

/// 16-bit layout packs the three words at +0, +2, +4.
#[test]
fn test_fnstenv_14byte_layout() {
    let (buf, va) = scratch();
    // o16 fnstenv [rsi] ; ret
    let bytes = [0x66, 0xD9, 0x36, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    ctx.fpu_cw = 0x027F;
    ctx.fpu_sw = 0x0400; // C2
    ctx.fpu_top = 5;
    run_test(&bytes, ctx);

    assert_eq!(rd16(&buf, 0), 0x027F);
    assert_eq!(rd16(&buf, 2), 0x0400 | (5 << 11));
    assert_eq!(rd16(&buf, 4), 0xFFFF);
    assert!(
        buf[14..].iter().all(|&b| b == 0),
        "the 16-bit form must write exactly 14 bytes"
    );
}

/// FNSTENV masks all exceptions after saving (`feholdexcept` relies on it).
#[test]
fn test_fnstenv_masks_exceptions_after_saving() {
    let (buf, va) = scratch();
    let bytes = [0xD9, 0x36, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    ctx.fpu_cw = 0x0300; // no mask bits set
    let out = run_test(&bytes, ctx);
    assert_eq!(rd16(&buf, 0), 0x0300, "the *saved* CW is the old one");
    assert_eq!(
        out.fpu_cw, 0x033F,
        "and the live CW comes back fully masked"
    );
}

/// Tag word is recomputed from contents: 00 valid, 01 zero, 10 special, 11 empty.
#[test]
fn test_fnstenv_tag_word_encoding() {
    let (buf, va) = scratch();
    let bytes = [0xD9, 0x36, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    // phys 0 valid, 1 zero, 2-4 special (QNaN, denormal, unnormal), 5-7 empty
    ctx.fpr[0] = [0x8000_0000_0000_0000, 0x3FFF];
    ctx.fpr[1] = [0, 0];
    ctx.fpr[2] = [0xC000_0000_0000_0000, 0x7FFF];
    ctx.fpr[3] = [0x0000_0000_0000_0001, 0x0000];
    ctx.fpr[4] = [0x4000_0000_0000_0000, 0x4000]; // integer bit clear
    ctx.fpu_tag = 0b0001_1111;
    run_test(&bytes, ctx);

    // reg7..reg0 = 11 11 11 10 10 10 01 00
    let expected: u16 = 0xFEA4;
    assert_eq!(rd16(&buf, 8), expected, "got {:#06x}", rd16(&buf, 8));
}

/// Negative zero is still tagged 01.
#[test]
fn test_fnstenv_negative_zero_tagged_zero() {
    let (buf, va) = scratch();
    let bytes = [0xD9, 0x36, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    ctx.fpr[0] = [0, 0x8000]; // -0.0
    ctx.fpu_tag = 0b0000_0001;
    run_test(&bytes, ctx);
    assert_eq!(rd16(&buf, 8) & 0b11, 0b01);
}

/// FLD of a real value is tagged valid.
#[test]
fn test_fnstenv_after_fld1() {
    let (buf, va) = scratch();
    // fld1 ; fnstenv [rsi] ; ret
    let bytes = [0xD9, 0xE8, 0xD9, 0x36, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    let out = run_test(&bytes, ctx);
    // fld1 pushed: TOP = 7, physical register 7 holds 1.0.
    assert_eq!(out.fpu_top, 7);
    assert_eq!(rd16(&buf, 4) >> 11 & 7, 7, "saved FSW carries TOP = 7");
    assert_eq!(
        rd16(&buf, 8) >> 14,
        0b00,
        "physical register 7 must be tagged valid"
    );
    assert_eq!(rd16(&buf, 8) & 0x3FFF, 0x3FFF, "the rest stay empty");
}

// ------------------------------------------------------------------ FLDENV --

/// Restores control, status, TOP (status bits 13-11) and tag word.
#[test]
fn test_fldenv_restores_environment() {
    let (mut buf, va) = scratch();
    buf[0..2].copy_from_slice(&0x0272u16.to_le_bytes()); // FCW
    buf[4..6].copy_from_slice(&(0x4500u16 | (6 << 11)).to_le_bytes()); // FSW, TOP = 6
    buf[8..10].copy_from_slice(&0xFF34u16.to_le_bytes()); // FTW
    // fldenv [rsi] ; ret
    let bytes = [0xD9, 0x26, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    let out = run_test(&bytes, ctx);

    assert_eq!(out.fpu_cw, 0x0272);
    assert_eq!(out.fpu_top, 6, "TOP comes from FSW bits 13-11");
    assert_eq!(out.fpu_sw & !0x3800, 0x4500, "condition codes restored");
    // FTW 0xFF34: regs 0..3 = 00/01/11/00, rest empty; abridged mask 0b0000_1011.
    assert_eq!(out.fpu_tag, 0b0000_1011);
}

/// The 14-byte form reads the packed layout.
#[test]
fn test_fldenv_14byte() {
    let (mut buf, va) = scratch();
    buf[0..2].copy_from_slice(&0x137Fu16.to_le_bytes());
    buf[2..4].copy_from_slice(&(0x0200u16 | (2 << 11)).to_le_bytes());
    buf[4..6].copy_from_slice(&0x0FFFu16.to_le_bytes()); // regs 0..5 empty (11)
    // o16 fldenv [rsi] ; ret
    let bytes = [0x66, 0xD9, 0x26, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    let out = run_test(&bytes, ctx);
    assert_eq!(out.fpu_cw, 0x137F);
    assert_eq!(out.fpu_top, 2);
    assert_eq!(out.fpu_tag, 0b1100_0000, "only regs 6 and 7 are non-empty");
}

/// Data registers are untouched (that is FRSTOR).
#[test]
fn test_fldenv_preserves_data_registers() {
    let (mut buf, va) = scratch();
    buf[0..2].copy_from_slice(&X87_CW_RESET.to_le_bytes());
    buf[8..10].copy_from_slice(&0xFFFFu16.to_le_bytes()); // all empty
    let bytes = [0xD9, 0x26, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    ctx.fpr[2] = [0xDEAD_BEEF_CAFE_F00D, 0x4001];
    let out = run_test(&bytes, ctx);
    assert_eq!(out.fpr[2], [0xDEAD_BEEF_CAFE_F00D, 0x4001]);
    assert_eq!(out.fpu_tag, 0, "but the tag word says they are empty");
}

/// `feholdexcept`/`fesetenv` pair: restored state equals saved.
#[test]
fn test_fnstenv_fldenv_roundtrip() {
    let (buf, va) = scratch();
    // fnstenv [rsi] ; fninit ; fldenv [rsi] ; ret
    let bytes = [0xD9, 0x36, 0xDB, 0xE3, 0xD9, 0x26, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    ctx.fpu_cw = 0x0300;
    ctx.fpu_sw = 0x4200;
    ctx.fpu_top = 4;
    ctx.fpr[4] = [0x8000_0000_0000_0000, 0x3FFF]; // ST(0) = 1.0
    ctx.fpr[5] = [0, 0]; // ST(1) = +0.0
    ctx.fpu_tag = 0b0011_0000;
    let out = run_test(&bytes, ctx);

    assert_eq!(out.fpu_cw, 0x0340, "FLDENV forces reserved bit 6 high");
    assert_eq!(out.fpu_top, 4);
    assert_eq!(out.fpu_sw & !0x3800, 0x4200);
    assert_eq!(out.fpu_tag, 0b0011_0000, "live registers restored");
    // phys 4 = 1.0 (00), phys 5 = +0.0 (01), rest empty (11)
    let expected: u16 = 0xF4FF;
    assert_eq!(rd16(&buf, 8), expected);
}

// ------------------------------------------------------------ FNCLEX/FNINIT --

/// Clears exception flags and busy, keeps condition codes and TOP.
#[test]
fn test_fnclex_clears_exception_flags_only() {
    // fnclex ; ret
    let bytes = [0xDB, 0xE2, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.fpu_sw = 0xC5BF; // B | C3 | C2 | C1 | C0 | every exception flag
    ctx.fpu_top = 5;
    ctx.fpu_cw = 0x0300;
    let out = run_test(&bytes, ctx);
    assert_eq!(out.fpu_sw, 0x4500, "only C3/C2/C0 survive (bits 14/10/8)");
    assert_eq!(out.fpu_top, 5, "TOP is untouched");
    assert_eq!(out.fpu_cw, 0x0300, "the control word is untouched");
}

/// Resets control, status and TOP and tags all empty; data untouched.
#[test]
fn test_fninit_resets_control_state() {
    // fninit ; ret
    let bytes = [0xDB, 0xE3, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.fpu_cw = 0x0000;
    ctx.fpu_sw = 0xFFFF;
    ctx.fpu_top = 6;
    ctx.fpu_tag = 0xFF;
    ctx.fpr[1] = [0x1234_5678_9ABC_DEF0, 0x4000];
    let out = run_test(&bytes, ctx);
    assert_eq!(out.fpu_cw, X87_CW_RESET);
    assert_eq!(out.fpu_sw, 0);
    assert_eq!(out.fpu_top, 0);
    assert_eq!(out.fpu_tag, 0);
    assert_eq!(out.fpr[1], [0x1234_5678_9ABC_DEF0, 0x4000]);
}

/// `9B` prefix lifts as WAIT (a no-op) plus the FN form.
#[test]
fn test_wait_prefixed_forms() {
    let (buf, va) = scratch();
    // fwait ; fstenv [rsi] (= 9B D9 36) ; fclex (= 9B DB E2) ; ret
    let bytes = [0x9B, 0x9B, 0xD9, 0x36, 0x9B, 0xDB, 0xE2, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    ctx.fpu_cw = 0x0300;
    ctx.fpu_sw = 0x00BF; // exception flags set
    let out = run_test(&bytes, ctx);
    assert_eq!(rd16(&buf, 0), 0x0300, "fstenv saved the environment");
    assert_eq!(out.fpu_cw, 0x033F, "fstenv masked the exceptions");
    assert_eq!(out.fpu_sw, 0, "fclex cleared the exception flags");
}

/// GCC/glibc `feholdexcept()` prologue: mask x87 env, then MXCSR.
#[test]
fn test_feholdexcept_shape() {
    let (buf, va) = scratch();
    #[rustfmt::skip]
    let bytes = [
        0xD9, 0x36,                         // fnstenv [rsi]        (x87 env -> +0)
        0xDB, 0xE2,                         // fnclex
        0x0F, 0xAE, 0x5E, 0x1C,             // stmxcsr [rsi+28]
        0x8B, 0x46, 0x1C,                   // mov eax, [rsi+28]
        0x0D, 0x80, 0x1F, 0x00, 0x00,       // or eax, 0x1F80       (mask all, clear nothing)
        0x25, 0xC0, 0xFF, 0xFF, 0xFF,       // and eax, ~0x3F       (clear the sticky flags)
        0x89, 0x46, 0x20,                   // mov [rsi+32], eax
        0x0F, 0xAE, 0x56, 0x20,             // ldmxcsr [rsi+32]
        0xC3,
    ];
    let mut ctx = RegisterContext::default();
    ctx.rsi = va;
    ctx.fpu_cw = 0x0300;
    ctx.mxcsr = 0x0000_0021; // PE | IE raised, everything unmasked
    let out = run_test(&bytes, ctx);

    assert_eq!(rd16(&buf, 0), 0x0300, "the old x87 CW is saved");
    assert_eq!(out.fpu_cw, 0x033F, "and the live one is masked");
    assert_eq!(rd32(&buf, 28), 0x0000_0021, "the old MXCSR is saved");
    assert_eq!(out.mxcsr, 0x1F80, "and the live one is masked and cleared");
}

// ------------------------------------------------------ Unicorn differential --

/// `MXCSR` is moved through EAX since `CpuState` lacks it.
#[cfg(feature = "unicorn-oracle")]
mod unicorn {
    use microlift::testkit::oracle::unicorn::differential_unicorn;
    use microlift::testkit::oracle::*;

    const CODE_VA: u64 = 0x1000;
    const BUDGET: u64 = 10_000;

    fn agree(code: &[u8], init: &CpuState) {
        let diff = differential_unicorn(code, CODE_VA, init, &[], BUDGET, DiffOptions::default())
            .expect("both engines should reach a clean halt");
        assert!(diff.is_empty(), "microlift vs unicorn diverged: {diff:?}");
    }

    /// Same reset `MXCSR` on both engines.
    #[test]
    fn stmxcsr_initial_value_agrees() {
        // Red zone below the harness stack is shared scratch.
        #[rustfmt::skip]
        let code = [
            0x0F, 0xAE, 0x5C, 0x24, 0xF8,   // stmxcsr [rsp-8]
            0x8B, 0x44, 0x24, 0xF8,         // mov eax, [rsp-8]
            0xC3,
        ];
        agree(&code, &CpuState::zeroed());
    }

    /// Rounding-mode change round-trips identically.
    #[test]
    fn ldmxcsr_roundtrip_agrees() {
        #[rustfmt::skip]
        let code = [
            0x0F, 0xAE, 0x5C, 0x24, 0xF8,   // stmxcsr [rsp-8]
            0x8B, 0x44, 0x24, 0xF8,         // mov eax, [rsp-8]
            0x25, 0xFF, 0x9F, 0xFF, 0xFF,   // and eax, ~0x6000
            0x0D, 0x00, 0x40, 0x00, 0x00,   // or eax, 0x4000  (RC = toward +inf)
            0x89, 0x44, 0x24, 0xF8,         // mov [rsp-8], eax
            0x0F, 0xAE, 0x54, 0x24, 0xF8,   // ldmxcsr [rsp-8]
            0x0F, 0xAE, 0x5C, 0x24, 0xF4,   // stmxcsr [rsp-12]
            0x8B, 0x44, 0x24, 0xF4,         // mov eax, [rsp-12]
            0xC3,
        ];
        agree(&code, &CpuState::zeroed());
    }

    /// FNSTENV output must match Unicorn's, except pointer fields (Unicorn fills FIP/FDP).
    #[test]
    fn fnstenv_environment_agrees() {
        #[rustfmt::skip]
        let code = [
            0xD9, 0xE8,                         // fld1        (ST0 = 1.0, valid)
            0xD9, 0xEE,                         // fldz        (ST0 = +0.0, zero)
            0xD9, 0x74, 0x24, 0xC0,             // fnstenv [rsp-64]
            0x8B, 0x44, 0x24, 0xC0,             // mov eax, [rsp-64]         (FCW)
            0x0F, 0xB7, 0x54, 0x24, 0xC4,       // movzx edx, word [rsp-60]  (FSW)
            0x0F, 0xB7, 0x4C, 0x24, 0xC8,       // movzx ecx, word [rsp-56]  (FTW)
            0xDB, 0xE2,                         // fnclex
            0xDB, 0xE3,                         // fninit
            0xD9, 0x74, 0x24, 0xE0,             // fnstenv [rsp-32]
            0x0F, 0xB7, 0x5C, 0x24, 0xE0,       // movzx ebx, word [rsp-32]  (reset FCW)
            0xC3,
        ];
        agree(&code, &CpuState::zeroed());
    }
}

#[test]
fn roundpd_reads_live_mxcsr_only_when_requested() {
    // LDMXCSR [rsi], ROUNDPD xmm0,xmm1,4, ROUNDPD xmm2,xmm1,2.
    let code = [
        0x0f, 0xae, 0x16, 0x66, 0x0f, 0x3a, 0x09, 0xc1, 4, 0x66, 0x0f, 0x3a, 0x09, 0xd1, 2, 0xc3,
    ];
    for vector in [false, true] {
        for (rc, expected) in [
            (0, [2.0f64, -2.0]),
            (1, [1.0, -2.0]),
            (2, [2.0, -1.0]),
            (3, [1.0, -1.0]),
        ] {
            let csr = 0x1f80u32 | rc << 13;
            let out = LiftTest::new(&code)
                .with_config(|c| c.use_vector_xmm = vector)
                .reg(|c| {
                    c.rsi = &csr as *const u32 as u64;
                    c.xmm.0[1] = [1.5f64.to_bits(), (-1.5f64).to_bits()];
                })
                .run();
            assert_eq!(out.ctx.xmm.0[0], expected.map(f64::to_bits));
            assert_eq!(out.ctx.xmm.0[2], [2.0f64.to_bits(), (-1.0f64).to_bits()]);
        }
    }
}

#[test]
fn cvt_to_integers_obeys_mxcsr_and_cvtt_still_truncates() {
    // CVTPS2DQ xmm0,xmm1; CVTTPS2DQ xmm2,xmm1; CVTSS2SI eax,xmm1.
    let code = [
        0x66, 0x0f, 0x5b, 0xc1, 0xf3, 0x0f, 0x5b, 0xd1, 0xf3, 0x0f, 0x2d, 0xc1, 0xc3,
    ];
    for vector in [false, true] {
        let out = LiftTest::new(&code)
            .with_config(|c| c.use_vector_xmm = vector)
            .reg(|c| {
                c.mxcsr = 0x1f80 | (1 << 13);
                c.xmm.0[1] = [
                    u64::from((-1.25f32).to_bits()) | u64::from(1.75f32.to_bits()) << 32,
                    0,
                ];
            })
            .run();
        assert_eq!(out.ctx.xmm.0[0], [0x0000_0001_ffff_fffe, 0]);
        assert_eq!(out.ctx.xmm.0[2], [0x0000_0001_ffff_ffff, 0]);
        assert_eq!(out.ctx.rax, 0xffff_fffe);
    }
}

#[test]
fn approximate_reciprocals_flush_denormals_with_mxcsr_at_reset() {
    let lo = 0x807f_ffff_007f_ffff; // negative and positive subnormals
    let hi = 0xff7f_ffff_7f7f_ffff; // large normal inputs, reciprocal is tiny
    for vector in [false, true] {
        // RCPPS xmm0,xmm1; RSQRTPS xmm2,xmm1; RCPSS xmm3,xmm1.
        let out = LiftTest::new(&[
            0x0f, 0x53, 0xc1, 0x0f, 0x52, 0xd1, 0xf3, 0x0f, 0x53, 0xd9, 0xc3,
        ])
        .with_config(|c| c.use_vector_xmm = vector)
        .reg(|c| c.xmm.0[1] = [lo, hi])
        .run();
        assert_eq!(
            out.ctx.xmm.0[0],
            [0xff80_0000_7f80_0000, 0x8000_0000_0000_0000]
        );
        assert_eq!(out.ctx.xmm.0[2][0], 0xff80_0000_7f80_0000);
        assert_eq!(out.ctx.xmm.0[3][0] as u32, 0x7f80_0000);
    }
}

#[test]
fn narrowing_doubles_obeys_guest_rounding_at_ties_and_range_limits() {
    let midpoint = 1.0 + 2.0f64.powi(-24);
    let tiny = 2.0f64.powi(-150);
    for (x, lower, upper, nearest) in [
        (midpoint, 0x3f80_0000u32, 0x3f80_0001u32, 0x3f80_0000u32),
        (tiny, 0, 1, 0),
        (f64::MAX, f32::MAX.to_bits(), f32::INFINITY.to_bits(), f32::INFINITY.to_bits()),
    ] {
        for (rc, (positive, negative)) in [(nearest, nearest), (lower, upper), (upper, lower), (lower, lower)].into_iter().enumerate() {
            for vector in [false, true] {
                let mut ctx = RegisterContext::default();
                ctx.mxcsr |= (rc as u32) << 13;
                ctx.xmm.0[1] = [x.to_bits(), (-x).to_bits()];
                ctx.xmm.0[2] = [u64::MAX; 2];
                let out = LiftTest::new(&[0x66, 0x0f, 0x5a, 0xc1, 0xf2, 0x0f, 0x5a, 0xd1, 0xc3])
                    .with_config(|c| c.use_vector_xmm = vector).ctx(ctx).run().ctx;
                assert_eq!(out.xmm.0[0], [u64::from(negative | 1 << 31) << 32 | u64::from(positive), 0]);
                assert_eq!(out.xmm.0[2], [0xffff_ffff_0000_0000 | u64::from(positive), u64::MAX]);
            }
        }
    }
}

#[test]
fn signed_integer_to_float_uses_guest_rounding_in_scalar_and_packed_forms() {
    for (rc, pos, neg, top) in [
        (0, 16_777_216f32, -16_777_216f32, (1u64 << 63) as f64),
        (1, 16_777_216f32, -16_777_218f32, f64::from_bits(0x43df_ffff_ffff_ffff)),
        (2, 16_777_218f32, -16_777_216f32, (1u64 << 63) as f64),
        (3, 16_777_216f32, -16_777_216f32, f64::from_bits(0x43df_ffff_ffff_ffff)),
    ] {
        for vector in [false, true] {
            let mut ctx = RegisterContext::default();
            ctx.mxcsr |= rc << 13;
            ctx.rax = 16_777_217;
            ctx.rdx = i64::MAX as u64;
            ctx.xmm.0[1] = [0xfeff_ffff_0100_0001; 2];
            let code = [0x0f, 0x5b, 0xc1, 0xf3, 0x0f, 0x2a, 0xd0, 0xf2, 0x48, 0x0f, 0x2a, 0xda, 0xc3];
            let out = LiftTest::new(&code).with_config(|c| c.use_vector_xmm = vector).ctx(ctx).run().ctx;
            assert_eq!(out.xmm.0[0], [u64::from(neg.to_bits()) << 32 | u64::from(pos.to_bits()); 2]);
            assert_eq!(out.xmm.0[2][0], u64::from(pos.to_bits()));
            assert_eq!(out.xmm.0[3][0], top.to_bits());
        }
    }
}

#[test]
fn rounding_with_daz_flushes_signed_subnormal_lanes_before_rounding() {
    let code = [
        0x66, 0x0f, 0x3a, 0x09, 0xc1, 1, // roundpd xmm0,xmm1,down
        0x66, 0x0f, 0x3a, 0x0a, 0xd3, 2, // roundss xmm2,xmm3,up
        0xc3,
    ];
    for vector in [false, true] {
        for daz in [false, true] {
            let mut ctx = RegisterContext::default();
            ctx.mxcsr |= u32::from(daz) << 6;
            ctx.xmm.0[1] = [(1 << 63) | 1, 1];
            ctx.xmm.0[3] = [1, 0];
            let out = LiftTest::new(&code).with_config(|c| c.use_vector_xmm = vector).ctx(ctx).run().ctx;
            assert_eq!(out.xmm.0[0], [if daz { (-0.0f64).to_bits() } else { (-1.0f64).to_bits() }, 0]);
            assert_eq!(out.xmm.0[2][0], if daz { 0 } else { u64::from(1.0f32.to_bits()) });
        }
    }
}

fn sse_result(code: &[u8], ctx: RegisterContext, vector: bool) -> RegisterContext {
    LiftTest::new(code).with_config(|c| c.use_vector_xmm = vector).ctx(ctx).run().ctx
}

#[test]
fn daz_applies_before_directed_float_to_integer_conversion() {
    for v in [false, true] {
        for daz in [0, 1] {
            let mut ctx = RegisterContext::default();
            ctx.mxcsr |= 2 << 13 | daz << 6;
            ctx.xmm.0[1] = [1, 1];
            ctx.xmm.0[3] = [1, 0];
            let out = sse_result(
                &[0x66, 0x0f, 0x5b, 0xc1, 0xf2, 0x0f, 0x2d, 0xc3, 0xc3],
                ctx,
                v,
            );
            let want = u64::from(daz == 0);
            assert_eq!(out.xmm.0[0], [want, want]);
            assert_eq!(out.rax, want);
        }
    }
}

#[test]
fn width_conversions_consume_signed_zero_for_daz_inputs() {
    for v in [false, true] {
        let mut ctx = RegisterContext::default();
        ctx.mxcsr |= 1 << 6 | 2 << 13;
        ctx.xmm.0[1] = [0x8000000100000001, 0];
        ctx.xmm.0[3] = [1, 1 << 63 | 1];
        let out = sse_result(&[0x0f, 0x5a, 0xc1, 0x66, 0x0f, 0x5a, 0xd3, 0xc3], ctx, v);
        assert_eq!(out.xmm.0[0], [0, 1 << 63]);
        assert_eq!(out.xmm.0[2], [1 << 63, 0]);
    }
}

#[test]
fn flush_to_zero_discards_exact_subnormal_narrowing_results() {
    for v in [false, true] {
        for ftz in [false, true] {
            let mut ctx = RegisterContext::default();
            ctx.mxcsr |= u32::from(ftz) << 15;
            ctx.xmm.0[1] = [
                (2.0f64.powi(-149)).to_bits(),
                (-2.0f64.powi(-148)).to_bits(),
            ];
            let out = sse_result(&[0x66, 0x0f, 0x5a, 0xc1, 0xc3], ctx, v);
            assert_eq!(
                out.xmm.0[0],
                [if ftz { 1 << 63 } else { 0x8000000200000001 }, 0]
            );
            assert_eq!(out.mxcsr & 63, if ftz { 0x30 } else { 0 });
        }
    }
}

#[test]
fn signed_to_float_marks_precision_without_clearing_previous_exceptions() {
    for v in [false, true] {
        for n in [16777216u32, 16777217] {
            let mut ctx = RegisterContext::default();
            ctx.mxcsr |= 1 << 2;
            ctx.xmm.0[1] = [u64::from(n) << 32, 1];
            let out = sse_result(&[0x0f, 0x5b, 0xc1, 0xc3], ctx, v);
            assert_eq!(out.mxcsr & 63, 4 | if n % 2 != 0 { 0x20 } else { 0 });
        }
    }
}

#[test]
fn float_to_integer_accumulates_invalid_and_precision_from_individual_lanes() {
    for v in [false, true] {
        for (a, b, status) in [
            (2147483648.0f64, 1.5, 0x21),
            (-2147483648.0, 2.0, 0),
            (-2147483649.0, 2.0, 1),
            (f64::NAN, 0.25, 0x21),
        ] {
            let mut ctx = RegisterContext::default();
            ctx.xmm.0[1] = [a.to_bits(), f64::to_bits(b)];
            let out = sse_result(&[0x66, 0x0f, 0xe6, 0xc1, 0xc3], ctx, v); // cvttpd2dq
            assert_eq!(out.mxcsr & 63, status);
        }
        let mut ctx = RegisterContext::default();
        ctx.xmm.0[1] = [0x3fc000007fc00001, 0];
        let out = sse_result(&[0xf3, 0x0f, 0x5b, 0xc1, 0xc3], ctx, v);
        assert_eq!(out.mxcsr & 63, 0x21);
    }
}

#[test]
fn narrowing_reports_inexact_underflow_and_overflow_across_rounding_boundaries() {
    let min = f64::from(f32::MIN_POSITIVE);
    for (x, rc, ftz, want, status) in [
        (1.0 + 2f64.powi(-26), 0, false, 1f32.to_bits(), 0x20),
        (min - 2f64.powi(-151), 0, true, 1 << 23, 0x20),
        (min - 3.0 * 2f64.powi(-152), 0, false, 1 << 23, 0x30),
        (min - 3.0 * 2f64.powi(-152), 0, true, 0, 0x30),
        (-min + 2f64.powi(-150), 1, true, 1 << 31, 0x30),
        (min - 2f64.powi(-151), 2, true, 1 << 23, 0x20),
        (min - 2f64.powi(-151), 3, true, 0, 0x30),
        (2f64.powi(-151), 0, false, 0, 0x30),
        (2f64.powi(128), 3, false, f32::MAX.to_bits(), 0x28),
        (
            f64::from(f32::MAX) + 2f64.powi(102),
            2,
            false,
            f32::INFINITY.to_bits(),
            0x28,
        ),
        (
            f64::from(f32::MAX) + 2f64.powi(102),
            3,
            false,
            f32::MAX.to_bits(),
            0x20,
        ),
        (f64::INFINITY, 0, false, f32::INFINITY.to_bits(), 0),
        (-0.0, 0, true, 1 << 31, 0),
    ] {
        let mut ctx = RegisterContext::default();
        ctx.mxcsr |= rc << 13 | u32::from(ftz) << 15;
        ctx.xmm.0[1][0] = x.to_bits();
        let out = sse_result(&[0xf2, 0x0f, 0x5a, 0xc1, 0xc3], ctx, false);
        assert_eq!(
            (out.xmm.0[0][0], out.mxcsr & 63),
            (u64::from(want), status),
            "x={x:e}, rc={rc}, ftz={ftz}"
        );
    }
}

#[test]
fn scalar_comparisons_distinguish_quiet_and_signaling_nans_and_daz() {
    for (bits, daz, ordered_status, quiet_status, flags) in [
        (1u64, false, 2, 2, (0, false, 1)),
        (1, true, 0, 0, (1, false, 0)),
        (0x7ff0000000000001, false, 1, 1, (1, true, 1)),
        (0x7ff8000000000001, false, 1, 0, (1, true, 1)),
    ] {
        for (opc, status) in [(0x2e, quiet_status), (0x2f, ordered_status)] {
            let mut ctx = RegisterContext::default();
            ctx.mxcsr |= u32::from(daz) << 6;
            ctx.xmm.0[1][0] = bits;
            let out = sse_result(&[0x66, 0x0f, opc, 0xc1, 0xc3], ctx, false);
            assert_eq!((out.zf, out.pf(), out.cf), flags);
            assert_eq!(out.mxcsr & 63, status);
        }
    }
}

#[test]
fn daz_converts_denormals_before_building_float_comparison_masks() {
    let code = [
        0x66, 0x0f, 0xc2, 0xc1, 0, // cmpeqpd xmm0, xmm1
        0xf3, 0x0f, 0xc2, 0xd3, 1, // cmpltss xmm2, xmm3
        0xc3,
    ];
    for v in [false, true] {
        for daz in [false, true] {
            let mut ctx = RegisterContext::default();
            ctx.mxcsr |= u32::from(daz) << 6;
            ctx.xmm.0[1] = [1, (1 << 63) | 1];
            ctx.xmm.0[2] = [0x2112233480000001, 777];
            let out = sse_result(&code, ctx, v);
            assert_eq!(out.xmm.0[0], [if daz { u64::MAX } else { 0 }; 2]);
            assert_eq!(
                out.xmm.0[2],
                [
                    0x2112233400000000 | if daz { 0 } else { u64::from(u32::MAX) },
                    777
                ]
            );
        }
    }
}

#[test]
fn daz_minmax_returns_the_source_signed_zero_after_a_tie() {
    for v in [false, true] {
        for daz in [false, true] {
            let mut ctx = RegisterContext::default();
            ctx.mxcsr |= u32::from(daz) << 6;
            ctx.xmm.0[1] = [1, (1u64 << 63) | 1];
            ctx.xmm.0[2][0] = 0xabcdef0180000000;
            ctx.xmm.0[3][0] = 1;
            // minpd xmm0,xmm1; maxss xmm2,xmm3
            let out = sse_result(
                &[0x66, 0x0f, 0x5d, 0xc1, 0xf3, 0x0f, 0x5f, 0xd3, 0xc3],
                ctx,
                v,
            );
            assert_eq!(out.xmm.0[0], [0, (1u64 << 63) | u64::from(!daz)]);
            assert_eq!(out.xmm.0[2][0], 0xabcdef0100000000 | u64::from(!daz));
        }
    }
}

#[test]
fn square_root_of_a_negative_daz_input_is_negative_zero() {
    let code = [
        0x66, 0x0f, 0x51, 0xc1, // sqrtpd xmm0,xmm1
        0xf3, 0x0f, 0x51, 0xd3, // sqrtss xmm2,xmm3
        0xc3,
    ];
    for v in [false, true] {
        for daz in [false, true] {
            let mut ctx = RegisterContext::default();
            ctx.mxcsr |= u32::from(daz) << 6;
            ctx.xmm.0[1] = [1, (1u64 << 63) | 1];
            ctx.xmm.0[2] = [0x1234567800000000, 42];
            ctx.xmm.0[3][0] = 0x80000001;
            let out = sse_result(&code, ctx, v);
            let positive = if daz {
                0
            } else {
                f64::from_bits(1).sqrt().to_bits()
            };
            assert_eq!(
                out.xmm.0[0],
                [positive, if daz { 1 << 63 } else { 0xfff8000000000000 }]
            );
            assert_eq!(
                out.xmm.0[2],
                [
                    0x1234567800000000 | if daz { 0x80000000 } else { 0xffc00000 },
                    42
                ]
            );
        }
    }
}

#[test]
fn directed_sqrt_compares_the_exact_square_on_both_sides_of_nearest() {
    for v in [false, true] {
        for rc in 0..4 {
            let mx = 0x1f80 | rc << 13;
            let out = numeric_result(
                &[0x66, 0x0f, 0x51, 0xc1],
                [0; 2],
                [2.0f64.to_bits(), 1],
                mx,
                v,
            );
            let r = 2.0f64.sqrt().to_bits();
            assert_eq!(
                out.xmm.0[0],
                [
                    r - u64::from(rc == 1 || rc == 3),
                    f64::from_bits(1).sqrt().to_bits()
                ]
            );
            let out = numeric_result(
                &[0xf3, 0x0f, 0x51, 0xc1],
                [0, 42],
                [2.0f32.to_bits() as u64, 0],
                mx,
                v,
            );
            assert_eq!(
                out.xmm.0[0],
                [u64::from(2.0f32.sqrt().to_bits()) + u64::from(rc == 2), 42]
            );
        }
    }
}

#[test]
fn sqrt_signals_invalid_for_negative_inputs_and_signaling_nans() {
    for v in [false, true] {
        for (x, flag) in [
            (0xbff0000000000000, 1),
            (0x7ff0000000000042, 1),
            (0x7ff8000000000042, 0),
            (1u64 << 63, 0),
        ] {
            let out = numeric_result(&[0xf2, 0x0f, 0x51, 0xc1], [0; 2], [x, 0], 0x1f80, v);
            assert_eq!(out.mxcsr & 0x3f, flag);
        }
    }
}

#[test]
fn sqrt_denormal_exception_follows_input_sign_and_daz() {
    for v in [false, true] {
        for (x, csr, expect) in [
            (1, 0x1f80, 2),
            ((1u64 << 63) | 1, 0x1f80, 1),
            ((1u64 << 63) | 1, 0x1fc0, 0),
        ] {
            let out = numeric_result(&[0x66, 0x0f, 0x51, 0xc1], [0; 2], [x, 0], csr, v);
            assert_eq!(out.mxcsr & 3, expect);
        }
    }
}

#[test]
fn sqrt_precision_is_sticky_only_for_inexact_roots() {
    for v in [false, true] {
        for (x, expect) in [(2.0f64, 32), (4.0, 0), (f64::INFINITY, 0), (f64::NAN, 0)] {
            let out = numeric_result(
                &[0x66, 0x0f, 0x51, 0xc1],
                [0; 2],
                [x.to_bits(), 0],
                0x1f84,
                v,
            );
            assert_eq!(out.mxcsr & 63, expect | 4);
        }
    }
}

#[test]
fn width_conversions_raise_invalid_only_for_signaling_nan_operands() {
    for v in [false, true] {
        for (code, sn, qn) in [
            (&[0xf3, 0x0f, 0x5a, 0xc1][..], 0x7f800001u64, 0x7fc00001),
            (
                &[0xf2, 0x0f, 0x5a, 0xc1][..],
                0x7ff0000000000001,
                0x7ff8000000000001,
            ),
        ] {
            for (x, expected) in [(sn, 1), (qn, 0)] {
                assert_eq!(
                    numeric_result(code, [0; 2], [x, 0], 0x1f80, v).mxcsr & 1,
                    expected
                );
            }
        }
    }
}

#[test]
fn width_conversions_report_denormal_sources_with_daz_disabled() {
    for v in [false, true] {
        for prefix in [0xf2, 0xf3] {
            for (csr, expect) in [(0x1f80, 2), (0x1fc0, 0)] {
                let out = numeric_result(&[prefix, 0x0f, 0x5a, 0xc1], [0; 2], [1, 0], csr, v);
                assert_eq!(out.mxcsr & 2, expect);
            }
        }
    }
}

#[test]
fn round_instructions_respect_the_precision_exception_suppress_bit() {
    for v in [false, true] {
        for (imm, expect) in [(0, 32), (8, 0), (4, 32), (12, 0)] {
            let out = numeric_result(
                &[0x66, 0x0f, 0x3a, 0x09, 0xc1, imm],
                [0; 2],
                [1.25f64.to_bits(), 4.0f64.to_bits()],
                0x1f80,
                v,
            );
            assert_eq!(out.mxcsr & 63, expect);
        }
    }
}

#[test]
fn round_suppression_does_not_mask_invalid_signaling_nans() {
    for v in [false, true] {
        for (x, expect) in [(0x7ff0000000000012, 1), (0x7ff8000000000012, 0)] {
            let out = numeric_result(
                &[0x66, 0x0f, 0x3a, 0x09, 0xc1, 8],
                [0; 2],
                [x, 0],
                0x1f80,
                v,
            );
            assert_eq!(out.mxcsr & 63, expect);
        }
    }
}

#[test]
fn cmp_masks_use_the_immediate_to_distinguish_quiet_and_signaling_predicates() {
    for v in [false, true] {
        for imm in 0..8 {
            for (value, snan) in [(0x7ff8000000000001, false), (0x7ff0000000000001, true)] {
                let out = numeric_result(
                    &[0x66, 0x0f, 0xc2, 0xc1, imm],
                    [0; 2],
                    [value, 0],
                    0x1f80,
                    v,
                );
                assert_eq!(
                    out.mxcsr & 1,
                    u32::from(snan || matches!(imm, 1 | 2 | 5 | 6))
                );
            }
        }
    }
}

#[test]
fn cmp_masks_report_only_ordered_denormal_operands() {
    for v in [false, true] {
        for (a, csr, expected) in [
            (0, 0x1f80, 2),
            (0, 0x1fc0, 0),
            (0x7ff8000000000000, 0x1f80, 0),
        ] {
            let out = numeric_result(&[0x66, 0x0f, 0xc2, 0xc1, 0], [a, 0], [1, 0], csr, v);
            assert_eq!(out.mxcsr & 63, expected);
        }
    }
}

#[test]
fn minmax_flags_nan_and_denormal_operands_per_lane() {
    for v in [false, true] {
        for op in [0x5d, 0x5f] {
            let out = numeric_result(
                &[0x66, 0x0f, op, 0xc1],
                [0x7ff8000000000000, 0],
                [1, 1],
                0x1f80,
                v,
            );
            assert_eq!(out.mxcsr & 63, 3);
        }
    }
}

#[test]
fn arithmetic_flushes_daz_inputs_in_horizontal_and_elementwise_operations() {
    for v in [false, true] {
        let out = numeric_result(
            &[0x66, 0x0f, 0x59, 0xc1],
            [1, 1],
            [2.0f64.to_bits(); 2],
            0x1fc0,
            v,
        );
        assert_eq!(out.xmm.0[0], [0; 2]);
        let out = numeric_result(&[0x66, 0x0f, 0x7c, 0xc1], [1, 1], [1, 1], 0x1fc0, v);
        assert_eq!(out.xmm.0[0], [0; 2]);
    }
}

#[test]
fn arithmetic_invalid_accounts_for_live_lanes_and_signaling_nans() {
    for v in [false, true] {
        let inf = f64::INFINITY.to_bits();
        let out = numeric_result(
            &[0x66, 0x0f, 0xd0, 0xc1],
            [inf, inf],
            [(-f64::INFINITY).to_bits(), inf],
            0x1f80,
            v,
        );
        assert_eq!(out.mxcsr & 1, 0);
        for (a, b, expect) in [
            (0, inf, 1),
            (0, 0x7ff0000000000001, 1),
            (0, 0x7ff8000000000001, 0),
        ] {
            let out = numeric_result(&[0xf2, 0x0f, 0x59, 0xc1], [a, 0], [b, 0], 0x1f80, v);
            assert_eq!(out.mxcsr & 1, expect);
        }
    }
}

#[test]
fn divide_by_zero_excludes_infinite_numerators_and_invalid_divisions() {
    for v in [false, true] {
        for (num, expected) in [
            (0, 1),
            (f64::INFINITY.to_bits(), 0),
            (1.0f64.to_bits(), 4),
            (0x7ff8000000000001, 0),
        ] {
            let out = numeric_result(
                &[0xf2, 0x0f, 0x5e, 0xc1],
                [num, 0],
                [1u64 << 63, 0],
                0x1f80,
                v,
            );
            assert_eq!(out.mxcsr & 7, expected);
        }
    }
}

#[test]
fn arithmetic_denormal_exception_obeys_nan_and_zero_division_precedence() {
    for v in [false, true] {
        for (b, expected) in [(1.0f64.to_bits(), 2), (0, 4), (0x7ff8000000000001, 0)] {
            let out = numeric_result(&[0xf2, 0x0f, 0x5e, 0xc1], [1, 0], [b, 0], 0x1f80, v);
            assert_eq!(out.mxcsr & 7, expected);
        }
    }
}

#[test]
fn masked_ftz_discards_even_exact_subnormal_arithmetic_results() {
    for v in [false, true] {
        for (csr, res, status) in [(0x1f80, 0x0008000000000000, 0), (0x9f80, 0, 0x30)] {
            let out = numeric_result(
                &[0x66, 0x0f, 0x59, 0xc1],
                [f64::MIN_POSITIVE.to_bits(), (-f64::MIN_POSITIVE).to_bits()],
                [0.5f64.to_bits(); 2],
                csr,
                v,
            );
            assert_eq!(out.xmm.0[0], [res, res | 1 << 63]);
            assert_eq!(out.mxcsr & 63, status);
        }
    }
}

#[test]
fn downward_exact_cancellation_has_a_negative_zero_result() {
    for v in [false, true] {
        let out = numeric_result(
            &[0x66, 0x0f, 0x5c, 0xc1],
            [2f64.to_bits(), 0],
            [2f64.to_bits(), 1 << 63],
            0x3f80,
            v,
        );
        assert_eq!(out.xmm.0[0], [1 << 63, 0]);
    }
}

#[test]
fn directed_sums_retain_the_sign_of_a_lost_addend() {
    for v in [false, true] {
        let one = 1f64.to_bits();
        for (csr, expected) in [
            (0x1f80, [one, one]),
            (0x5f80, [one + 1, one]),
            (0x3f80, [one, one - 1]),
        ] {
            let out = numeric_result(
                &[0x66, 0x0f, 0x58, 0xc1],
                [one; 2],
                [1, (1 << 63) | 1],
                csr,
                v,
            );
            assert_eq!(out.xmm.0[0], expected);
        }
    }
}

#[test]
fn inexact_additions_set_precision_without_marking_exact_subtractions() {
    for v in [false, true] {
        for (b, pe) in [(0.5f64.to_bits(), 0), (1, 0x20)] {
            let out = numeric_result(
                &[0xf2, 0x0f, 0x5c, 0xc1],
                [2f64.to_bits(), 0],
                [b, 0],
                0x1f80,
                v,
            );
            assert_eq!(out.mxcsr & 0x20, pe);
        }
    }
}

#[test]
fn sum_overflow_observes_the_rounded_unbounded_exponent() {
    for v in [false, true] {
        for (term, csr, flags) in [
            (f64::MAX, 0x7f80, 0x28),
            (2f64.powi(969), 0x7f80, 0x20),
            (2f64.powi(969), 0x5f80, 0x28),
        ] {
            let out = numeric_result(
                &[0xf2, 0x0f, 0x58, 0xc1],
                [f64::MAX.to_bits(), 0],
                [term.to_bits(), 0],
                csr,
                v,
            );
            assert_eq!(out.mxcsr & 0x28, flags);
        }
    }
}

#[test]
fn directed_products_compare_full_precision_significands() {
    for v in [false, true] {
        let one = 1f64.to_bits();
        let out = numeric_result(
            &[0x66, 0x0f, 0x59, 0xc1],
            [one + 1, (one + 1) | (1 << 63)],
            [one + 1; 2],
            0x5f80,
            v,
        );
        assert_eq!(out.xmm.0[0], [one + 3, (one + 2) | (1 << 63)]);
    }
}

#[test]
fn directed_quotients_use_an_exact_remainder() {
    for v in [false, true] {
        let third = (1f64 / 3.).to_bits();
        let out = numeric_result(
            &[0x66, 0x0f, 0x5e, 0xc1],
            [1f64.to_bits(), (-1f64).to_bits()],
            [3f64.to_bits(); 2],
            0x5f80,
            v,
        );
        assert_eq!(out.xmm.0[0], [third + 1, third | (1 << 63)]);
    }
}

#[test]
fn products_and_quotients_set_precision_only_for_inexact_results() {
    for v in [false, true] {
        for (op, a, b, pe) in [
            (0x59, 0x3f800001, 0x3f800001, 32),
            (0x5e, 0x3f800000, 0x40400000, 32),
            (0x5e, 0x3f800000, 0x40000000, 0),
        ] {
            let out = numeric_result(&[0xf3, 0x0f, op, 0xc1], [a, 0], [b, 0], 0x1f80, v);
            assert_eq!(out.mxcsr & 32, pe);
        }
    }
}

#[test]
fn tiny_inexact_products_raise_underflow_even_if_the_result_rounds_to_zero() {
    for v in [false, true] {
        for (csr, low) in [(0x1f80, 0), (0x5f80, 1), (0xdf80, 0)] {
            let out = numeric_result(
                &[0xf2, 0x0f, 0x59, 0xc1],
                [1, 0],
                [0.5f64.to_bits(), 0],
                csr,
                v,
            );
            assert_eq!(out.mxcsr & 0x3f, 0x32);
            assert_eq!(out.xmm.0[0][0], low);
        }
    }
}

#[test]
fn saturated_products_and_quotients_retain_the_overflow_flag() {
    for v in [false, true] {
        for (op, b) in [(0x59, 2f64), (0x5e, 0.5)] {
            let out = numeric_result(
                &[0xf2, 0x0f, op, 0xc1],
                [f64::MAX.to_bits(), 0],
                [b.to_bits(), 0],
                0x7f80,
                v,
            );
            assert_eq!(out.mxcsr & 63, 0x28);
            assert_eq!(out.xmm.0[0][0], f64::MAX.to_bits());
        }
    }
}
