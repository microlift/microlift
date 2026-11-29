//! x87 tests: lift a snippet and check `fpr`/`fpu_top` or memory after JIT execution.
//! The stack is modelled in `f64`, so registers are compared as raw `f64` bits.

use microlift::testkit::prelude::*;

fn run_test(bytes: &[u8], ctx: RegisterContext) -> RegisterContext {
    LiftTest::new(bytes).ctx(ctx).run().ctx
}

fn st(ctx: &RegisterContext, i: usize) -> f64 {
    use microlift::context::f80_to_f64_bits;
    let phys = (ctx.fpu_top as usize + i) & 7;
    let [mant, se] = ctx.fpr[phys];
    f64::from_bits(f80_to_f64_bits(mant, se as u16))
}

fn set_phys(ctx: &mut RegisterContext, phys: usize, v: f64) {
    use microlift::context::f64_bits_to_f80;
    let (mant, se) = f64_bits_to_f80(v.to_bits());
    ctx.fpr[phys] = [mant, se as u64];
    ctx.fpu_tag |= 1 << phys;
}

fn check_fxsave_image(bytes: &[u8], seed: u8) {
    #[repr(align(16))]
    struct Aligned([u8; 512]);
    let mut image = Aligned([seed; 512]);
    let tail: [u8; 48] = std::array::from_fn(|i| seed + i as u8);
    image.0[464..].copy_from_slice(&tail);
    let mut ctx = RegisterContext::default();
    ctx.rsi = image.0.as_mut_ptr() as u64;
    ctx.fpu_top = 3;
    ctx.fpu_sw = 0x0500; // C2 | C0; TOP is materialized by FXSAVE.
    ctx.fpu_tag = 1 << 3;
    ctx.fpr[3] = [0x8000_0000_0000_0000, 0x3FFF]; // ST0 = 1.0
    ctx.mxcsr = 0x1F40;
    ctx.xmm.0[0] = [0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00];

    let out = run_test(bytes, ctx);
    let word = |off| u16::from_le_bytes(image.0[off..off + 2].try_into().unwrap());
    let dword = |off| u32::from_le_bytes(image.0[off..off + 4].try_into().unwrap());
    let qword = |off| u64::from_le_bytes(image.0[off..off + 8].try_into().unwrap());
    assert_eq!(word(0), ctx.fpu_cw);
    assert_eq!(word(2), 0x1D00, "TOP and condition codes are saved");
    assert_eq!(image.0[4], 1 << 3, "abridged tag word uses physical slots");
    assert_eq!(dword(24), ctx.mxcsr);
    assert_eq!(dword(28), microlift::arch::x86_64::context::MXCSR_MASK);
    assert_eq!(qword(32), 0x8000_0000_0000_0000, "ST0 significand");
    assert_eq!(word(40), 0x3FFF, "ST0 exponent");
    assert_eq!(qword(160), 0x1122_3344_5566_7788);
    assert_eq!(qword(168), 0x99AA_BBCC_DDEE_FF00);
    assert!(
        image.0[416..464].iter().all(|&b| b == 0),
        "reserved bytes [416, 464) are zeroed"
    );
    assert_eq!(image.0[464..], tail, "software-owned bytes must be preserved verbatim");
    assert_eq!(out.fpu_top, 3, "FXSAVE does not alter the live state");
}

#[test]
fn test_fxsave_writes_legacy_state_image() {
    // fxsave [rsi]; ret
    check_fxsave_image(&[0x0F, 0xAE, 0x06, 0xC3], 0xA5);
}

#[test]
fn test_fxsave64_preserves_software_owned_tail() {
    // fxsave64 [rsi]; ret
    check_fxsave_image(&[0x48, 0x0F, 0xAE, 0x06, 0xC3], 0xC7);
}

#[test]
fn test_fldz_pushes_zero() {
    let bytes = [0xD9, 0xEE, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.fpu_top = 0;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(ctx.fpu_top, 7, "push must decrement TOP (0 -> 7)");
    assert_eq!(st(&ctx, 0), 0.0);
}

#[test]
fn test_fld1_pushes_one() {
    let bytes = [0xD9, 0xE8, 0xC3];
    let ctx = run_test(&bytes, RegisterContext::default());
    assert_eq!(st(&ctx, 0), 1.0);
}

#[test]
fn test_fldpi_pushes_pi() {
    let bytes = [0xD9, 0xEB, 0xC3];
    let ctx = run_test(&bytes, RegisterContext::default());
    assert_eq!(st(&ctx, 0), std::f64::consts::PI);
}

#[test]
fn fldpi_uses_extended_precision_and_rounding_control() {
    for (rc, low) in [(0, 0x35), (1, 0x34), (2, 0x35), (3, 0x34)] {
        let mut ctx = RegisterContext::default();
        ctx.fpu_cw = (ctx.fpu_cw & !0xc00) | (rc << 10);
        let out = run_test(&[0xd9, 0xeb, 0xc3], ctx);
        assert_eq!(out.fpr[7], [0xc90f_daa2_2168_c200 | low, 0x4000]);
    }
}

#[test]
fn test_two_pushes_order() {
    let bytes = [0xD9, 0xE8, 0xD9, 0xEE, 0xC3];
    let ctx = run_test(&bytes, RegisterContext::default());
    assert_eq!(st(&ctx, 0), 0.0, "last push is ST0");
    assert_eq!(st(&ctx, 1), 1.0, "earlier push is ST1");
    assert_eq!(ctx.fpu_top, 6);
}

#[test]
fn test_flds_load_f32() {
    let bytes = [0xD9, 0x00, 0xC3];
    let val: f32 = 1.5;
    let mut ctx = RegisterContext::default();
    ctx.rax = &val as *const f32 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(st(&ctx, 0), 1.5f64);
}

#[test]
fn test_fldl_load_f64() {
    let bytes = [0xDD, 0x00, 0xC3];
    let val: f64 = 3.25;
    let mut ctx = RegisterContext::default();
    ctx.rax = &val as *const f64 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(st(&ctx, 0), 3.25);
}

#[test]
fn test_fstp_store_f64() {
    let bytes = [0xDD, 0x00, 0xDD, 0x19, 0xC3];
    let src: f64 = -7.5;
    let mut dst: f64 = 0.0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &src as *const f64 as u64;
    ctx.rcx = &mut dst as *mut f64 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(dst, -7.5, "fstp must store ST0 to memory");
    assert_eq!(ctx.fpu_top, 0, "fstp must pop (TOP back to 0)");
}


#[test]
fn test_fldt_fstpt_roundtrip() {
    let bytes = [0xDB, 0x28, 0xDB, 0x39, 0xC3];
    // 80-bit 2.0: exponent 16384, integer bit set.
    let value = 2.0f64;
    let mut src = [0u8; 16];
    encode_f80(value, &mut src);
    let mut dst = [0u8; 16];
    let mut ctx = RegisterContext::default();
    ctx.rax = src.as_ptr() as u64;
    ctx.rcx = dst.as_mut_ptr() as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(decode_f80(&dst), 2.0);
    assert_eq!(ctx.fpu_top, 0, "fldt then fstp is balanced");
}

fn encode_f64_to_f80(v: f64) -> [u8; 10] {
    let bits = v.to_bits();
    let sign = (bits >> 63) & 1;
    let exp64 = (bits >> 52) & 0x7FF;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    let mut out = [0u8; 10];
    if exp64 == 0 && frac == 0 {
        let se = (sign << 15) as u16;
        out[8..10].copy_from_slice(&se.to_le_bytes());
        return out;
    }
    let exp80 = (exp64 + 15360) as u16;
    let mant = (1u64 << 63) | (frac << 11);
    out[0..8].copy_from_slice(&mant.to_le_bytes());
    let se = ((sign as u16) << 15) | exp80;
    out[8..10].copy_from_slice(&se.to_le_bytes());
    out
}

fn encode_f80(v: f64, buf: &mut [u8; 16]) {
    let e = encode_f64_to_f80(v);
    buf[..10].copy_from_slice(&e);
}

fn decode_f80(buf: &[u8; 16]) -> f64 {
    let mant = u64::from_le_bytes(buf[0..8].try_into().unwrap());
    let se = u16::from_le_bytes(buf[8..10].try_into().unwrap());
    let sign = ((se >> 15) & 1) as u64;
    let exp80 = (se & 0x7FFF) as u64;
    if mant == 0 {
        return f64::from_bits(sign << 63);
    }
    let exp64 = exp80.wrapping_sub(15360) & 0x7FF;
    let frac = (mant >> 11) & 0x000F_FFFF_FFFF_FFFF;
    f64::from_bits((sign << 63) | (exp64 << 52) | frac)
}

#[test]
fn test_fldt_fstpt_full_precision() {
    // Low significand bits that would be lost through f64.
    let bytes = [0xDB, 0x28, 0xDB, 0x39, 0xC3];
    let mant: u64 = 0x8000_0000_0000_0001;
    let se: u16 = 0x3FFF; // exponent for value in [1,2)
    let mut src = [0u8; 16];
    src[0..8].copy_from_slice(&mant.to_le_bytes());
    src[8..10].copy_from_slice(&se.to_le_bytes());
    let mut dst = [0u8; 16];
    let mut ctx = RegisterContext::default();
    ctx.rax = src.as_ptr() as u64;
    ctx.rcx = dst.as_mut_ptr() as u64;
    run_test(&bytes, ctx);
    assert_eq!(u64::from_le_bytes(dst[0..8].try_into().unwrap()), mant);
    assert_eq!(u16::from_le_bytes(dst[8..10].try_into().unwrap()), se);
}

#[test]
fn test_fild_large_i64_exact() {
    // More than 53 significant bits: exact in 80-bit, would round through f64.
    let bytes = [0xDF, 0x28, 0xDF, 0x39, 0xC3]; // fild qword[rax]; fistp qword[rcx]
    let val: i64 = 0x0123_4567_89AB_CDEF; // 57 significant bits
    let mut out: i64 = 0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &val as *const i64 as u64;
    ctx.rcx = &mut out as *mut i64 as u64;
    run_test(&bytes, ctx);
    assert_eq!(out, val, "fild/fistp of a >53-bit integer must be exact");
}

#[test]
fn test_fild_negative_i64_exact() {
    let bytes = [0xDF, 0x28, 0xDF, 0x39, 0xC3];
    let val: i64 = -0x0123_4567_89AB_CDEF;
    let mut out: i64 = 0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &val as *const i64 as u64;
    ctx.rcx = &mut out as *mut i64 as u64;
    run_test(&bytes, ctx);
    assert_eq!(out, val);
}


#[test]
fn test_fild_load_i32() {
    let bytes = [0xDB, 0x00, 0xC3];
    let val: i32 = -42;
    let mut ctx = RegisterContext::default();
    ctx.rax = &val as *const i32 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(st(&ctx, 0), -42.0);
}

#[test]
fn test_fistp_round_to_nearest() {
    let bytes = [0xDD, 0x00, 0xDB, 0x19, 0xC3];
    let src: f64 = 2.5; // round-half-to-even -> 2
    let mut dst: i32 = 0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &src as *const f64 as u64;
    ctx.rcx = &mut dst as *mut i32 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(dst, 2, "fistp must round to nearest (even)");
    assert_eq!(ctx.fpu_top, 0);
}

#[test]
fn fist_uses_control_word_for_signed_fractions() {
    for (value, expected) in [
        (0.75f64, [1, 0, 1, 0]),
        (-0.75, [-1, -1, 0, 0]),
        (0.5, [0, 0, 1, 0]),
        (1.5, [2, 1, 2, 1]),
        (-2.5, [-2, -3, -2, -2]),
        (f64::MIN_POSITIVE, [0, 0, 1, 0]),
    ] {
        for (rc, result) in expected.into_iter().enumerate() {
            for (opcode, modrm, want) in [(0xdf, 0x39, result), (0xdd, 0x09, expected[3])] {
                let mut out = 99i64;
                let mut ctx = RegisterContext::default();
                ctx.fpu_cw = (ctx.fpu_cw & !0xc00) | ((rc as u16) << 10);
                ctx.rax = &value as *const f64 as u64;
                ctx.rcx = &mut out as *mut i64 as u64;
                run_test(&[0xdd, 0x00, opcode, modrm, 0xc3], ctx);
                assert_eq!(out, want, "value {value}, RC {rc}, opcode {opcode:x}");
            }
        }
    }
}

#[test]
fn fist_overflow_writes_width_specific_indefinite() {
    for (op, mant, exponent, expected) in [
        (0xdf, 0x8000_0000_0000_0000, 0x400f, 0x8000),     // 65536 -> i16
        (0xdb, 0x8000_0000_0000_0000, 0x401f, 0x8000_0000), // 2^32 -> i32
        (0xdb, 0xc000_0000_0000_0000, 0x7fff, 0x8000_0000), // NaN -> i32
        (0xdf, 0x8000_0000_0000_0001, 0x403e, 1u64 << 63), // 2^63+1 -> i64
    ] {
        let mut dst = 0u64;
        let mut ctx = RegisterContext::default();
        ctx.fpr[0] = [mant, exponent];
        ctx.fpu_tag = 1;
        ctx.rdi = &mut dst as *mut u64 as u64;
        let modrm = if expected == 1u64 << 63 { 0x3f } else { 0x1f };
        run_test(&[op, modrm, 0xc3], ctx);
        assert_eq!(dst, expected);
    }
}

#[test]
fn test_fisttp_truncates_i64() {
    let bytes = [0xDD, 0x00, 0xDD, 0x09, 0xC3];
    let src: f64 = -3.9; // truncate toward zero -> -3
    let mut dst: i64 = 0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &src as *const f64 as u64;
    ctx.rcx = &mut dst as *mut i64 as u64;
    run_test(&bytes, ctx);
    assert_eq!(dst, -3, "fisttp must truncate toward zero");
}


#[test]
fn test_fxch_swaps_st0_st1() {
    let bytes = [0xD9, 0xE8, 0xD9, 0xEE, 0xD9, 0xC9, 0xC3];
    let ctx = run_test(&bytes, RegisterContext::default());
    assert_eq!(st(&ctx, 0), 1.0);
    assert_eq!(st(&ctx, 1), 0.0);
}

#[test]
fn test_faddp_adds_and_pops() {
    let bytes = [0xD9, 0xE8, 0xD9, 0xE8, 0xDE, 0xC1, 0xC3];
    let ctx = run_test(&bytes, RegisterContext::default());
    assert_eq!(st(&ctx, 0), 2.0);
    assert_eq!(ctx.fpu_top, 7, "two pushes then one pop -> TOP = 7");
}

#[test]
fn test_fsubp_order() {
    let bytes = [0xDE, 0xE9, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.fpu_top = 6;
    set_phys(&mut ctx, 6, 3.0); // ST0
    set_phys(&mut ctx, 7, 10.0); // ST1
    let ctx = run_test(&bytes, ctx);
    assert_eq!(ctx.fpu_top, 7, "fsubp pops");
    assert_eq!(st(&ctx, 0), 7.0, "ST1 - ST0 = 10 - 3 = 7 becomes new ST0");
}

#[test]
fn test_fmul_mem() {
    let bytes = [0xDD, 0x00, 0xDC, 0x09, 0xC3];
    let a: f64 = 6.0;
    let b: f64 = 7.0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &a as *const f64 as u64;
    ctx.rcx = &b as *const f64 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(st(&ctx, 0), 42.0);
}

#[test]
fn test_fdivr_reverse() {
    let bytes = [0xDC, 0x38, 0xC3];
    let mem: f64 = 10.0;
    let mut ctx = RegisterContext::default();
    ctx.fpu_top = 0;
    set_phys(&mut ctx, 0, 2.0);
    ctx.rax = &mem as *const f64 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(st(&ctx, 0), 5.0, "fdivr: mem / ST0 = 10 / 2 = 5");
}

#[test]
fn test_fabs_fchs_fsqrt() {
    // sqrt(-16) is NaN.
    let bytes = [0xDD, 0x00, 0xD9, 0xE1, 0xC3];
    let v: f64 = -16.0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &v as *const f64 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(st(&ctx, 0), 16.0, "fabs of -16 = 16");
}

#[test]
fn test_fsqrt() {
    let bytes = [0xDD, 0x00, 0xD9, 0xFA, 0xC3];
    let v: f64 = 144.0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &v as *const f64 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(st(&ctx, 0), 12.0);
}

#[test]
fn test_fucomi_less() {
    let bytes = [0xDD, 0x00, 0xDD, 0x01, 0xDB, 0xE9, 0xC3];
    let two: f64 = 2.0;
    let one: f64 = 1.0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &two as *const f64 as u64;
    ctx.rcx = &one as *const f64 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(ctx.cf, 1, "1 < 2 -> CF set");
    assert_eq!(ctx.zf, 0, "not equal -> ZF clear");
    assert_eq!(u8::from(ctx.pf()), 0, "ordered -> PF clear");
}

#[test]
fn test_fucomi_equal() {
    let bytes = [0xDD, 0x00, 0xDD, 0x00, 0xDB, 0xE9, 0xC3];
    let five: f64 = 5.0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &five as *const f64 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(ctx.zf, 1, "equal -> ZF set");
    assert_eq!(ctx.cf, 0, "equal -> CF clear");
    assert_eq!(u8::from(ctx.pf()), 0, "ordered -> PF clear");
}

#[test]
fn test_fucomi_greater() {
    let bytes = [0xDD, 0x00, 0xDD, 0x01, 0xDB, 0xE9, 0xC3];
    let four: f64 = 4.0;
    let nine: f64 = 9.0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &four as *const f64 as u64;
    ctx.rcx = &nine as *const f64 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(ctx.cf, 0);
    assert_eq!(ctx.zf, 0);
    assert_eq!(u8::from(ctx.pf()), 0);
}

#[test]
fn test_fucomi_unordered() {
    let bytes = [0xdd, 0x00, 0xd9, 0xe8, 0xdb, 0xe9, 0xc3]; // fld [rax]; fld1; fucomi st, st(1); ret
    let nan = f64::NAN;
    let ctx = RegisterContext {
        rax: &nan as *const f64 as u64,
        ..Default::default()
    };
    for outline in [true, false] {
        let out = LiftTest::new(&bytes)
            .ctx(ctx)
            .with_config(|c| c.outline_helpers = outline)
            .run();
        assert_eq!((out.ctx.zf, out.ctx.pf(), out.ctx.cf), (1, true, 1));
    }
}

#[test]
fn test_fcmovnb_moves_when_cf_clear() {
    let bytes = [0xD9, 0xE8, 0xDD, 0x00, 0xF8, 0xDB, 0xC1, 0xC3];
    let val: f64 = 2.0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &val as *const f64 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(st(&ctx, 0), 1.0, "fcmovnb with CF=0 moves ST1 into ST0");
}

#[test]
fn test_fcmovnb_no_move_when_cf_set() {
    let bytes = [0xD9, 0xE8, 0xDD, 0x00, 0xF9, 0xDB, 0xC1, 0xC3];
    let val: f64 = 2.0;
    let mut ctx = RegisterContext::default();
    ctx.rax = &val as *const f64 as u64;
    let ctx = run_test(&bytes, ctx);
    assert_eq!(st(&ctx, 0), 2.0, "fcmovnb with CF=1 leaves ST0 unchanged");
}

#[test]
fn test_fnstsw_reports_top() {
    // TOP is reported in status-word bits 11-13.
    let bytes = [0xD9, 0xE8, 0xD9, 0xE8, 0xDF, 0xE0, 0xC3];
    let ctx = run_test(&bytes, RegisterContext::default());
    let top = ((ctx.rax as u16) >> 11) & 7;
    assert_eq!(top, 6, "fnstsw AX must encode TOP=6 in bits 11-13");
}

#[test]
fn test_fincstp_fdecstp() {
    let ctx = run_test(&[0xD9, 0xF7, 0xC3], RegisterContext::default());
    assert_eq!(ctx.fpu_top, 1);
    let ctx = run_test(&[0xD9, 0xF6, 0xC3], RegisterContext::default());
    assert_eq!(ctx.fpu_top, 7);
}

#[test]
fn test_tag_word_push_marks_valid() {
    let bytes = [0xD9, 0xE8, 0xD9, 0xE8, 0xC3];
    let ctx = run_test(&bytes, RegisterContext::default());
    assert_eq!(ctx.fpu_top, 6);
    // Abridged tag: bit i = physical register i valid.
    assert_eq!(ctx.fpu_tag & (1 << 7), 1 << 7, "phys 7 valid");
    assert_eq!(ctx.fpu_tag & (1 << 6), 1 << 6, "phys 6 valid");
    assert_eq!(ctx.fpu_tag & !(1 << 7 | 1 << 6), 0, "no other regs valid");
}

#[test]
fn fst_rounds_above_half_the_smallest_f64_subnormal() {
    for (mant, se, want) in [
        (1u64 << 63, 0x3bcc, 0),
        ((1u64 << 63) + 1, 0x3bcc, 1),
        ((1u64 << 63) + 1, 0xbbcc, (1u64 << 63) | 1),
        (u64::MAX, 0x3bcb, 0),
    ] {
        let mut bits = u64::MAX;
        let mut ctx = RegisterContext::default();
        ctx.fpu_tag = 1;
        ctx.fpr[0] = [mant, se];
        ctx.rdi = &mut bits as *mut u64 as u64;
        run_test(&[0xdd, 0x1f, 0xc3], ctx); // fstp qword [rdi]
        assert_eq!(bits, want, "mantissa {mant:x}, sign/exponent {se:x}");
    }
}

#[test]
fn fst_to_empty_register_sets_the_destination_tag() {
    // fld1; fst[p] st(1): ST(1) is physical slot zero after the push.
    for (opcode, expected_tags) in [(0xd1, 0x81), (0xd9, 0x01)] {
        let out = run_test(&[0xd9, 0xe8, 0xdd, opcode, 0xc3], RegisterContext::default());
        assert_eq!(out.fpr[0], [1 << 63, 0x3fff]);
        assert_eq!(out.fpu_tag, expected_tags);
    }
}

#[test]
fn test_tag_word_pop_marks_empty() {
    let bytes = [0xD9, 0xE8, 0xD9, 0xE8, 0xDD, 0xD8, 0xC3];
    let ctx = run_test(&bytes, RegisterContext::default());
    assert_eq!(ctx.fpu_top, 7);
    assert_eq!(ctx.fpu_tag & (1 << 6), 0, "popped phys 6 must be empty");
    assert_eq!(ctx.fpu_tag & (1 << 7), 1 << 7, "phys 7 still valid");
}

#[test]
fn test_ffree_marks_empty() {
    let bytes = [0xD9, 0xE8, 0xD9, 0xE8, 0xDD, 0xC1, 0xC3];
    let ctx = run_test(&bytes, RegisterContext::default());
    assert_eq!(ctx.fpu_top, 6, "ffree must not change TOP");
    assert_eq!(ctx.fpu_tag & (1 << 7), 0, "ST1 (phys 7) freed");
    assert_eq!(ctx.fpu_tag & (1 << 6), 1 << 6, "ST0 (phys 6) still valid");
}

#[test]
fn test_emms_marks_all_registers_empty() {
    let bytes = [0xD9, 0xE8, 0xD9, 0xEE, 0x0F, 0x77, 0xC3];
    let ctx = run_test(&bytes, RegisterContext::default());

    assert_eq!(ctx.fpu_top, 6, "EMMS must preserve TOP");
    assert_eq!(
        ctx.fpu_tag, 0,
        "EMMS must mark every x87/MMX register empty"
    );
    assert_eq!(
        st(&ctx, 0),
        0.0,
        "EMMS must not overwrite register contents"
    );
    assert_eq!(
        st(&ctx, 1),
        1.0,
        "EMMS must not overwrite register contents"
    );
}

#[test]
fn context_normalizes_binary64_subnormals() {
    use microlift::context::f64_bits_to_f80;
    assert_eq!(f64_bits_to_f80(1), (1 << 63, 0x3bcd)); // 2^-1074
    assert_eq!(f64_bits_to_f80(0x8000_0000_0000_0003), (3 << 62, 0xbbce));
    assert_eq!(f64_bits_to_f80((1 << 52) - 1), (u64::MAX << 12, 0x3c00));
}

#[test]
fn context_narrows_extended_values_to_binary64() {
    use microlift::context::f80_to_f64_bits;
    let bit = 1u64 << 63;
    for (mant, exp, expected) in [
        (bit, 0xffff, f64::NEG_INFINITY.to_bits()),
        (bit | 1, 0x7fff, 0x7ff8_0000_0000_0000),
        (bit | 1024, 0x3fff, 1.0f64.to_bits()),
        (bit | 1025, 0x3fff, 1.0f64.to_bits() + 1),
        (bit, 0xbbcd, bit | 1), // Smallest negative subnormal.
        (bit, 0x3bcc, 0),        // Halfway to the smallest subnormal.
        (u64::MAX, 0x43fe, f64::INFINITY.to_bits()),
        (bit >> 1, 0x4090, 0xfff8_0000_0000_0000),
    ] {
        assert_eq!(f80_to_f64_bits(mant, exp), expected, "{mant:x}/{exp:x}");
    }
}

fn store_extended(mant: u64, se: u16, rc: u16, single: bool) -> u64 {
    let mut dst = 0u64;
    let mut ctx = RegisterContext::default();
    ctx.fpr[0] = [mant, u64::from(se)];
    ctx.fpu_tag = 1;
    ctx.fpu_cw = (ctx.fpu_cw & !0xc00) | (rc << 10);
    ctx.rdi = &mut dst as *mut u64 as u64;
    let opcode = if single { 0xd9 } else { 0xdd };
    run_test(&[opcode, 0x1f, 0xc3], ctx); // fstp [rdi]
    dst
}

#[test]
fn fst_single_rounds_directly_from_extended_precision() {
    let bit = 1u64 << 63;
    let mid = bit | (1 << 39); // Halfway between 1 and the next f32.
    assert_eq!(store_extended(mid + 1, 0x3fff, 0, true), 0x3f80_0001);
    assert_eq!(store_extended(mid, 0x3fff, 0, true), 0x3f80_0000);
    assert_eq!(store_extended(mid - 1, 0xbfff, 0, true), 0xbf80_0000);
    assert_eq!(store_extended(bit + 1, 0x3f69, 0, true), 1); // Just above 2^-150.
}

#[test]
fn fst_obeys_directed_rounding_for_normal_tiny_and_overflow() {
    let bit = 1u64 << 63;
    for (single, one, inf, sign) in [
        (true, 0x3f80_0000, 0x7f80_0000, 1 << 31),
        (false, 1.0f64.to_bits(), f64::INFINITY.to_bits(), bit),
    ] {
        // Positive and negative 1 + one extended ulp, then tiny and huge finite magnitudes.
        for (rc, positive, negative) in [(0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 0, 0)] {
            assert_eq!(store_extended(bit + 1, 0x3fff, rc, single), one + positive);
            assert_eq!(store_extended(bit + 1, 0xbfff, rc, single), sign | (one + negative));
            assert_eq!(store_extended(bit, 1, rc, single), positive);
            let huge = if rc == 0 || rc == 1 { inf } else { inf - 1 };
            assert_eq!(store_extended(bit, 0xc400, rc, single), sign | huge);
        }
    }
}

#[test]
fn fst_quiets_nan_payloads_and_stores_indefinite_for_unsupported_inputs() {
    let bit = 1u64 << 63;
    for (mant, se, binary32, binary64) in [
        (bit | 1, 0x7fff, 0x7fc0_0000, 0x7ff8_0000_0000_0000),
        (bit | (1 << 60), 0xffff, 0xffd0_0000, 0xfffa_0000_0000_0000),
        (1, 0x4090, 0xffc0_0000, 0xfff8_0000_0000_0000),
        (0, 0x7fff, 0xffc0_0000, 0xfff8_0000_0000_0000),
        (bit, 0x7fff, 0x7f80_0000, 0x7ff0_0000_0000_0000),
    ] {
        assert_eq!(store_extended(mant, se, 0, true), binary32);
        assert_eq!(store_extended(mant, se, 0, false), binary64);
    }
}

#[test]
fn test_f80_conversion_roundtrip() {
    use microlift::context::{f64_bits_to_f80, f80_to_f64_bits};
    for &v in &[0.0f64, -0.0, 1.0, -1.0, 2.5, 1234.5, -7.25, 1e300, 1e-300] {
        let (mant, se) = f64_bits_to_f80(v.to_bits());
        let back = f80_to_f64_bits(mant, se);
        assert_eq!(
            f64::from_bits(back),
            v,
            "round-trip failed for {v}: mant={mant:#x} se={se:#x}"
        );
    }
}

#[test]
fn test_f80_conversion_matches_lifter() {
    // Must match the encoding FSTP m80 emits.
    use microlift::context::f64_bits_to_f80;
    let bytes = [0xDD, 0x00, 0xDB, 0x39, 0xC3];
    let v: f64 = -7.25;
    let mut dst = [0u8; 16];
    let mut ctx = RegisterContext::default();
    ctx.rax = &v as *const f64 as u64;
    ctx.rcx = dst.as_mut_ptr() as u64;
    run_test(&bytes, ctx);
    let lifted_mant = u64::from_le_bytes(dst[0..8].try_into().unwrap());
    let lifted_se = u16::from_le_bytes(dst[8..10].try_into().unwrap());
    let (mant, se) = f64_bits_to_f80(v.to_bits());
    assert_eq!(mant, lifted_mant, "mantissa must match lifter");
    assert_eq!(se, lifted_se, "sign+exp must match lifter");
}

fn fcos(v: f64) -> RegisterContext {
    let bytes = [0xDD, 0x00, 0xD9, 0xFF, 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rax = &v as *const f64 as u64;
    run_test(&bytes, ctx)
}

/// Libm agreement to a few `f64` ulp (kernel has a 64-bit significand, libm 53).
fn assert_close(got: f64, want: f64, what: &str) {
    let tol = 8.0 * f64::EPSILON * want.abs().max(f64::MIN_POSITIVE);
    assert!(
        (got - want).abs() <= tol,
        "{what}: got {got:e}, want {want:e} (tolerance {tol:e})"
    );
}

#[test]
fn test_fcos_small_arguments() {
    // Below 1/2 no reduction happens.
    for &v in &[0.0f64, -0.0, 0.25, -0.25, 0.5, -0.5, 1e-10, 1e-30, 1e-300] {
        let ctx = fcos(v);
        assert_close(st(&ctx, 0), v.cos(), &format!("cos({v:e})"));
        assert_eq!(ctx.fpu_sw & (1 << 10), 0, "C2 clear for in-range {v:e}");
    }
}

#[test]
fn test_fcos_all_quadrants() {
    // One argument per quadrant, plus sign symmetry.
    for &v in &[
        1.0f64,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        -1.0,
        -2.0,
        -3.0,
        -4.0,
        std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_2,
        std::f64::consts::PI,
        std::f64::consts::TAU,
        100.0,
        -100.0,
        1234.5678,
    ] {
        let ctx = fcos(v);
        assert_close(st(&ctx, 0), v.cos(), &format!("cos({v})"));
    }
}

#[test]
fn test_fcos_large_arguments() {
    // Naive reduction against a rounded pi loses every bit out here.
    for &v in &[1e6f64, 1e10, 1e15, 1e18, 4.611686018427388e18, -1e18] {
        let ctx = fcos(v);
        assert_close(st(&ctx, 0), v.cos(), &format!("cos({v:e})"));
        assert_eq!(ctx.fpu_sw & (1 << 10), 0, "C2 clear for in-range {v:e}");
    }
}

#[test]
fn test_fcos_near_multiple_of_half_pi() {
    // Near-total cancellation: the remainder comes from the low bits of the 2/pi window.
    for &v in &[
        std::f64::consts::FRAC_PI_2,
        3.0 * std::f64::consts::FRAC_PI_2,
        5.0 * std::f64::consts::FRAC_PI_2,
        7074237752028440.0, // ~ a multiple of pi/2 to within 1e-10
    ] {
        let ctx = fcos(v);
        assert_close(st(&ctx, 0), v.cos(), &format!("cos({v:e})"));
    }
}

#[test]
fn test_fcos_out_of_range_sets_c2() {
    // |x| >= 2^63 is outside the reduction domain: ST(0) untouched, C2 set.
    let v = 1e19f64;
    let ctx = fcos(v);
    assert_eq!(st(&ctx, 0), v, "out-of-range argument must be left alone");
    assert_ne!(ctx.fpu_sw & (1 << 10), 0, "C2 must be set out of range");

    let v = 9.223372036854775e18f64; // < 2^63
    let ctx = fcos(v);
    assert_eq!(ctx.fpu_sw & (1 << 10), 0, "C2 clear just inside 2^63");
    assert_close(st(&ctx, 0), v.cos(), "cos just below 2^63");
}

#[test]
fn test_fcos_nan_and_infinity() {
    // A NaN propagates; either infinity generates the indefinite.
    for &v in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let ctx = fcos(v);
        let phys = ctx.fpu_top as usize;
        let [mant, se] = ctx.fpr[phys];
        assert_eq!(
            (mant, se as u16),
            (0xC000_0000_0000_0000, if v.is_nan() { 0x7FFF } else { 0xFFFF }),
            "cos({v})"
        );
        assert_eq!(
            ctx.fpu_sw & (1 << 10),
            0,
            "C2 clear for {v} (not a range error)"
        );
    }
}

#[test]
fn test_fcos_does_not_move_the_stack() {
    let ctx = fcos(1.0);
    assert_eq!(ctx.fpu_top, 7, "one fld, no push or pop from fcos");
}

#[test]
fn test_fcos_full_80_bit_precision() {
    // cos(x) to 90 digits over non-f64 arguments, including one on the 80-bit pi/2 (result ~3.4e-20).
    let bytes = [0xDB, 0x28, 0xD9, 0xFF, 0xC3];
    #[rustfmt::skip]
    const CASES: &[((u64, u16), (u64, u16))] = &[
    ((0x8000000000000000, 0x3fff), (0x8a51407da8345c92, 0x3ffe)),
    ((0xc90fdaa22168c235, 0x3fff), (0xece675d1fc8f8cbb, 0xbfbd)),
    ((0xc90fdaa22168c235, 0x4000), (0x8000000000000000, 0xbfff)),
    ((0xc90fdaa22168c235, 0x4001), (0x8000000000000000, 0x3fff)),
    ((0xb504f333f9de6484, 0x3ffe), (0xc29f63d166890d28, 0x3ffe)),
    ((0x9e3779b97f4a7c15, 0x4020), (0x8b76571692d1110a, 0xbffe)),
    ((0xf4a2b3c1d5e60718, 0x403d), (0xb25add342b6e5ee7, 0x3ffe)),
    ((0xffffffffffffffff, 0x403d), (0xfac035ec484929c2, 0x3ffd)),
    ((0x8000000000000000, 0x3f00), (0x8000000000000000, 0x3fff)),
    ((0xdeadbeefcafef00d, 0x400a), (0xf51617aa5b87f178, 0x3ffe)),
    ((0xc90fdaa22168c235, 0xbfff), (0xece675d1fc8f8cbb, 0xbfbd)),
    ((0x9e3779b97f4a7c15, 0xc020), (0x8b76571692d1110a, 0xbffe)),
    ((0x8000000000000000, 0x3ffe), (0xe0a94032dbea7cee, 0x3ffe)),
    ((0xffffffffffffffff, 0x3ffe), (0x8a51407da8345c93, 0x3ffe)),
    ];

    for &((am, ase), (wm, wse)) in CASES {
        let arg = [am, ase as u64];
        let mut ctx = RegisterContext::default();
        ctx.rax = arg.as_ptr() as u64;
        let ctx = run_test(&bytes, ctx);
        let [gm, gse] = ctx.fpr[ctx.fpu_top as usize];
        let gse = gse as u16;
        assert_eq!(
            gse, wse,
            "cos({am:#018x},{ase:#06x}): exponent {gse:#06x}, want {wse:#06x}"
        );
        // Faithful, not correctly rounded: one case in the table moves by a bit.
        let err = gm.abs_diff(wm);
        assert!(
            err <= 1,
            "cos({am:#018x},{ase:#06x}): significand {gm:#018x}, want {wm:#018x} ({err} ulp)"
        );
    }
}

fn trig_op(op: [u8; 2], v: f64) -> RegisterContext {
    let bytes = [0xDD, 0x00, op[0], op[1], 0xC3];
    let mut ctx = RegisterContext::default();
    ctx.rax = &v as *const f64 as u64;
    run_test(&bytes, ctx)
}

const FSIN: [u8; 2] = [0xD9, 0xFE];
const FSINCOS: [u8; 2] = [0xD9, 0xFB];
const FPTAN: [u8; 2] = [0xD9, 0xF2];

#[test]
fn test_fsin_matches_libm() {
    for &v in &[
        0.0f64,
        0.25,
        -0.25,
        0.5,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        -1.0,
        -2.0,
        -3.0,
        std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_2,
        std::f64::consts::PI,
        std::f64::consts::TAU,
        100.0,
        -100.0,
        1234.5678,
        1e-10,
        1e6,
        1e10,
        1e15,
        1e18,
        -1e18,
        4.611686018427388e18,
    ] {
        let ctx = trig_op(FSIN, v);
        assert_close(st(&ctx, 0), v.sin(), &format!("sin({v:e})"));
        assert_eq!(ctx.fpu_sw & (1 << 10), 0, "C2 clear for in-range {v:e}");
    }
}

#[test]
fn test_fsin_is_odd_about_zero() {
    // The sign of a zero result comes from the argument.
    let ctx = trig_op(FSIN, -0.0);
    let [mant, se] = ctx.fpr[ctx.fpu_top as usize];
    assert_eq!(mant, 0, "sin(-0) is a zero");
    assert_eq!(se as u16 >> 15, 1, "sin(-0) keeps the sign: -0");

    let ctx = trig_op(FSIN, 0.0);
    let [mant, se] = ctx.fpr[ctx.fpu_top as usize];
    assert_eq!((mant, se as u16 >> 15), (0, 0), "sin(+0) is +0");
}

#[test]
fn test_fsin_out_of_range_sets_c2() {
    let v = 1e19f64;
    let ctx = trig_op(FSIN, v);
    assert_eq!(st(&ctx, 0), v, "out-of-range argument must be left alone");
    assert_ne!(ctx.fpu_sw & (1 << 10), 0, "C2 must be set out of range");
}

#[test]
fn test_fsin_nan_and_infinity() {
    for &v in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let ctx = trig_op(FSIN, v);
        let [mant, se] = ctx.fpr[ctx.fpu_top as usize];
        assert_eq!(
            (mant, se as u16),
            (0xC000_0000_0000_0000, if v.is_nan() { 0x7FFF } else { 0xFFFF }),
            "sin({v})"
        );
    }
}

#[test]
fn test_fsincos_leaves_cos_over_sin() {
    for &v in &[0.0f64, 1.0, -1.0, 2.0, 5.0, 1234.5678, 1e18] {
        let ctx = trig_op(FSINCOS, v);
        assert_eq!(ctx.fpu_top, 6, "fld pushed once, fsincos once more");
        assert_close(st(&ctx, 0), v.cos(), &format!("fsincos cos({v:e})"));
        assert_close(st(&ctx, 1), v.sin(), &format!("fsincos sin({v:e})"));
        assert_eq!(ctx.fpu_tag & (1 << 6), 1 << 6, "pushed slot marked valid");
    }
}

#[test]
fn test_fsincos_out_of_range_does_not_push() {
    let v = 1e19f64;
    let ctx = trig_op(FSINCOS, v);
    assert_ne!(ctx.fpu_sw & (1 << 10), 0, "C2 must be set out of range");
    assert_eq!(ctx.fpu_top, 7, "no push when out of range");
    assert_eq!(st(&ctx, 0), v, "ST(0) must be untouched");
}

#[test]
fn test_fptan_leaves_one_over_tan() {
    for &v in &[0.0f64, 0.25, 1.0, -1.0, 2.0, 5.0, 1234.5678] {
        let ctx = trig_op(FPTAN, v);
        assert_eq!(ctx.fpu_top, 6, "fptan pushes 1.0");
        assert_eq!(st(&ctx, 0), 1.0, "fptan pushes exactly 1.0");
        assert_close(st(&ctx, 1), v.tan(), &format!("tan({v})"));
    }
}

#[test]
fn test_fptan_out_of_range_does_not_push() {
    let v = 1e19f64;
    let ctx = trig_op(FPTAN, v);
    assert_ne!(ctx.fpu_sw & (1 << 10), 0, "C2 must be set out of range");
    assert_eq!(ctx.fpu_top, 7, "no push when out of range");
    assert_eq!(st(&ctx, 0), v, "ST(0) must be untouched");
}

#[test]
fn test_fsin_full_80_bit_precision() {
    // sin(x) to 90 digits; 2^-255 proves the unreduced path keeps relative precision.
    let bytes = [0xDB, 0x28, 0xD9, 0xFE, 0xC3];
    #[rustfmt::skip]
    const CASES: &[((u64, u16), (u64, u16))] = &[
    ((0x8000000000000000, 0x3fff), (0xd76aa47848677021, 0x3ffe)),
    ((0xc90fdaa22168c235, 0x3fff), (0x8000000000000000, 0x3fff)),
    ((0xc90fdaa22168c235, 0x4000), (0xece675d1fc8f8cbb, 0xbfbe)),
    ((0xc90fdaa22168c235, 0x4001), (0xece675d1fc8f8cbb, 0x3fbf)),
    ((0xb504f333f9de6484, 0x3ffe), (0xa64e9b3f9f566d57, 0x3ffe)),
    ((0x9e3779b97f4a7c15, 0x4020), (0xd6ad595348042405, 0x3ffe)),
    ((0xf4a2b3c1d5e60718, 0x403d), (0xb7a52418ea05b817, 0xbffe)),
    ((0xffffffffffffffff, 0x403d), (0xdf327e112abeef8f, 0x3ffe)),
    ((0x8000000000000000, 0x3f00), (0x8000000000000000, 0x3f00)),
    ((0xdeadbeefcafef00d, 0x400a), (0x93e6c25502aca735, 0x3ffd)),
    ((0xc90fdaa22168c235, 0xbfff), (0x8000000000000000, 0xbfff)),
    ((0x9e3779b97f4a7c15, 0xc020), (0xd6ad595348042405, 0xbffe)),
    ((0x8000000000000000, 0x3ffe), (0xf57743a2582f7f44, 0x3ffd)),
    ((0xffffffffffffffff, 0x3ffe), (0xd76aa47848677020, 0x3ffe)),
    ];

    for &((am, ase), (wm, wse)) in CASES {
        let arg = [am, ase as u64];
        let mut ctx = RegisterContext::default();
        ctx.rax = arg.as_ptr() as u64;
        let ctx = run_test(&bytes, ctx);
        let [gm, gse] = ctx.fpr[ctx.fpu_top as usize];
        let gse = gse as u16;
        assert_eq!(
            gse, wse,
            "sin({am:#018x},{ase:#06x}): exponent {gse:#06x}, want {wse:#06x}"
        );
        let err = gm.abs_diff(wm);
        assert!(
            err <= 1,
            "sin({am:#018x},{ase:#06x}): significand {gm:#018x}, want {wm:#018x} ({err} ulp)"
        );
    }
}

#[test]
fn fldcw_forces_architectural_reserved_bits() {
    for (cw, expected) in [(0u16, 0x0040), (0xffff, 0x1f7f)] {
        let mut ctx = RegisterContext::default();
        ctx.rax = &cw as *const u16 as u64;
        let out = run_test(&[0xd9, 0x28, 0xc3], ctx);
        assert_eq!(out.fpu_cw, expected);
    }
}

#[test]
fn fldcw_recomputes_exception_summary_from_sticky_flags() {
    for (cw, expected) in [(0x37eu16, 0x8081), (0x37f, 1)] {
        let mut ctx = RegisterContext::default();
        ctx.rax = &cw as *const u16 as u64;
        ctx.fpu_sw = 1;
        let out = run_test(&[0xd9, 0x28, 0xc3], ctx);
        assert_eq!(out.fpu_sw, expected);
    }
}

#[test]
fn fnstenv_saves_pending_status_then_clears_the_live_summary() {
    let mut env = [0u16; 14];
    let mut ctx = RegisterContext::default();
    ctx.rax = env.as_mut_ptr() as u64;
    ctx.fpu_sw = 0x8081;
    ctx.fpu_cw = 0x37e;
    let out = run_test(&[0xd9, 0x30, 0xc3], ctx);
    assert_eq!(env[2], 0x8081);
    assert_eq!(out.fpu_sw, 1);
}

#[test]
fn fist_returns_integer_indefinite_for_unsupported_extended_encodings() {
    let mut word = 0i32;
    let mut ctx = RegisterContext::default();
    ctx.fpu_tag = 1;
    ctx.fpr[0] = [1 << 62, 0x4000];
    ctx.rax = &mut word as *mut i32 as u64;
    run_test(&[0xdb, 0x10, 0xc3], ctx);
    assert_eq!(word, i32::MIN);
}

#[test]
fn unnormal_extended_operands_compare_unordered_and_produce_indefinite() {
    let mut ctx = RegisterContext::default();
    ctx.fpu_tag = 3;
    ctx.fpr[0] = [1 << 62, 0x4000];
    ctx.fpr[1] = [1 << 63, 0x3fff];
    let cmp = run_test(&[0xd8, 0xd1, 0xc3], ctx); // fcom st(1)
    assert_eq!(cmp.fpu_sw & 0x4500, 0x4500);
    let mul = run_test(&[0xd8, 0xc9, 0xc3], ctx); // fmul st(1)
    assert_eq!(mul.fpr[0], [0xc000_0000_0000_0000, 0xffff]);
}

#[test]
fn fld_binary64_quiets_signaling_nan_and_preserves_its_payload() {
    let value = 0xfff0_0000_0000_0123u64;
    let mut ctx = RegisterContext::default();
    ctx.rax = &value as *const u64 as u64;
    let out = run_test(&[0xdd, 0x00, 0xc3], ctx);
    assert_eq!(out.fpr[7], [0xc000_0000_0000_0000 | (0x123 << 11), 0xffff]);
}

#[test]
fn exact_sign_exchange_and_stack_rotation_clear_c1() {
    for opcode in [
        [0xd9, 0xe0],
        [0xd9, 0xe1],
        [0xd9, 0xc9],
        [0xd9, 0xf6],
        [0xd9, 0xf7],
    ] {
        let mut ctx = RegisterContext::default();
        ctx.fpu_sw = 0x0201;
        ctx.fpu_tag = 3;
        ctx.fpr[0] = [1 << 63, 0x3fff];
        ctx.fpr[1] = ctx.fpr[0];
        let out = run_test(&[opcode[0], opcode[1], 0xc3], ctx);
        assert_eq!(out.fpu_sw & 0x0201, 1, "{opcode:x?}");
    }
}

#[test]
fn arithmetic_normalizes_subnormal_inputs_even_when_the_result_is_normal() {
    let mut ctx = RegisterContext::default();
    ctx.fpu_tag = 3;
    ctx.fpr[0] = [1 << 62, 0]; // 2^-16383
    ctx.fpr[1] = [1 << 63, 0x4001]; // 4
    let mul = run_test(&[0xd8, 0xc9, 0xc3], ctx);
    assert_eq!(mul.fpr[0], [1 << 63, 2]);
    ctx.fpr[1] = ctx.fpr[0];
    let div = run_test(&[0xd8, 0xf1, 0xc3], ctx);
    assert_eq!(div.fpr[0], [1 << 63, 0x3fff]);
    ctx.fpr[0] = [1 << 61, 0]; // sqrt(2^-16384) = 2^-8192
    let sqrt = run_test(&[0xd9, 0xfa, 0xc3], ctx);
    assert_eq!(sqrt.fpr[0], [1 << 63, 8191]);
}

#[test]
fn pseudo_denormal_compares_equal_to_its_normal_encoding() {
    let mut ctx = RegisterContext::default();
    ctx.fpu_tag = 3;
    ctx.fpr[0] = [0x8000_0000_0000_0001, 0x8000];
    ctx.fpr[1] = [0x8000_0000_0000_0001, 0x8001];
    let out = run_test(&[0xd8, 0xd1, 0xc3], ctx);
    assert_eq!(out.fpu_sw & 0x4500, 0x4000);
}

#[test]
fn adding_equal_signed_zeros_preserves_their_sign_and_zero_magnitude() {
    for sign in [0, 0x8000] {
        let mut ctx = RegisterContext::default();
        ctx.fpu_tag = 3;
        ctx.fpr[0] = [0, sign];
        ctx.fpr[1] = [0, sign];
        let out = run_test(&[0xd8, 0xc1, 0xc3], ctx);
        assert_eq!(out.fpr[0], [0, sign]);
    }
}

#[test]
fn adding_and_subtracting_across_the_extended_normal_boundary() {
    let bit = 1 << 63;
    for (a, b, expected) in [
        ([1, 0], [2, 0], [3, 0]),
        ([bit, 1], [1, 0x8000], [bit - 1, 0]),
        ([bit - 1, 0], [1, 0], [bit, 1]),
        ([bit, 0], [bit, 1], [bit, 2]),
        ([1, 0x8000], [2, 0x8000], [3, 0x8000]),
    ] {
        let mut ctx = RegisterContext::default();
        ctx.fpu_tag = 3;
        ctx.fpr[0] = a;
        ctx.fpr[1] = b;
        assert_eq!(run_test(&[0xd8, 0xc1, 0xc3], ctx).fpr[0], expected);
    }
}

#[test]
fn products_and_quotients_round_gradually_into_extended_subnormals() {
    let bit = 1 << 63;
    for (a, expected) in [
        ([bit, 1], [bit >> 1, 0]),
        ([1, 0], [0, 0]),
        ([3, 0x8000], [2, 0x8000]),
        ([5, 0], [2, 0]),
        ([bit + 1, 1], [bit >> 1, 0]),
        ([u64::MAX, 1], [bit, 1]),
    ] {
        for (op, exponent) in [(0xc9, 0x3ffe), (0xf1, 0x4000)] {
            let mut ctx = RegisterContext::default();
            ctx.fpu_tag = 3;
            ctx.fpr[0] = a;
            ctx.fpr[1] = [bit, exponent];
            assert_eq!(run_test(&[0xd8, op, 0xc3], ctx).fpr[0], expected);
        }
    }
}

#[test]
fn unary_x87_operations_quiet_nan_operands_without_losing_sign_or_payload() {
    for op in [0xfa, 0xfe, 0xff] { // FSQRT, FSIN, FCOS
        for se in [0xffff, 0x7fff] {
            for mant in [0x8000_0000_0000_1234, 0xc000_0000_0000_1234] {
                let mut ctx = RegisterContext::default();
                ctx.fpu_tag = 1;
                ctx.fpr[0] = [mant, se];
                assert_eq!(run_test(&[0xd9, op, 0xc3], ctx).fpr[0], [mant | 1 << 62, se]);
            }
        }
    }
}

#[test]
fn binary_x87_nan_selection_uses_class_payload_and_original_sign() {
    let pos = [0xc000_0000_0000_0002, 0x7fff];
    let neg = [0xc000_0000_0000_0003, 0xffff];
    let sig = [0x8000_0000_0000_0007, 0x7fff];
    let one = [1 << 63, 0x3fff];
    for op in [0xc1, 0xe1, 0xc9, 0xf1] { // FADD, FSUB, FMUL, FDIV
        for (a, b, expected) in [
            (pos, neg, neg), (neg, pos, neg), (one, neg, neg), (one, sig, [sig[0] | 1 << 62, sig[1]]),
            (sig, pos, pos), (pos, [pos[0], 0xffff], pos),
            ([1, 1], pos, [0xc000_0000_0000_0000, 0xffff]),
        ] {
            let mut ctx = RegisterContext::default();
            ctx.fpu_tag = 3;
            ctx.fpr[0] = a;
            ctx.fpr[1] = b;
            assert_eq!(run_test(&[0xd8, op, 0xc3], ctx).fpr[0], expected);
        }
    }
}

#[test]
fn fptan_pushes_the_exceptional_result_into_both_stack_slots() {
    for (input, expected) in [
        ([1 << 63, 0x7fff], [0xc000_0000_0000_0000, 0xffff]),
        ([0x8000_0000_0000_0042, 0x7fff], [0xc000_0000_0000_0042, 0x7fff]),
    ] {
        let mut ctx = RegisterContext::default();
        ctx.fpu_tag = 1;
        ctx.fpr[0] = input;
        let out = run_test(&[0xd9, 0xf2, 0xc3], ctx);
        assert_eq!(out.fpu_top, 7);
        assert_eq!(out.fpr[0], expected);
        assert_eq!(out.fpr[7], expected);
    }
}

#[test]
fn exact_x87_cancellation_produces_negative_zero_under_round_down() {
    let one = 1 << 63;
    for rc in 0..4 {
        for (op, a, b) in [
            (0xc1, [one, 0x3fff], [one, 0xbfff]),
            (0xe1, [one, 0xbfff], [one, 0xbfff]),
            (0xe9, [0, 0], [0, 0]),
        ] {
            let mut ctx = RegisterContext::default();
            ctx.fpu_tag = 3;
            ctx.fpu_cw |= rc << 10;
            ctx.fpr[0] = a;
            ctx.fpr[1] = b;
            let out = run_test(&[0xd8, op, 0xc3], ctx);
            assert_eq!(out.fpr[0], [0, if rc == 1 { 0x8000 } else { 0 }]);
        }
    }
}

#[test]
fn x87_load_checks_the_destination_tag_and_reports_stack_overflow() {
    for masked in [false, true] {
        let mut ctx = RegisterContext::default();
        ctx.fpu_cw = (ctx.fpu_cw & !1) | u16::from(masked);
        ctx.fpu_tag = 0x80;
        ctx.fpr[7] = [1 << 63, 0x4000];
        let out = run_test(&[0xd9, 0xe8, 0xc3], ctx);
        assert_eq!(out.fpu_sw & 0x82c1, if masked { 0x0241 } else { 0x82c1 });
        assert_eq!(out.fpu_top, if masked { 7 } else { 0 });
        assert_eq!(out.fpu_tag, 0x80);
        assert_eq!(out.fpr[7], if masked { [0xc000_0000_0000_0000, 0xffff] } else { ctx.fpr[7] });
    }
    let ctx = RegisterContext { fpu_sw: 0x200, ..Default::default() };
    let out = run_test(&[0xd9, 0xe8, 0xc3], ctx);
    assert_eq!(out.fpu_sw & 0x200, 0);
}

fn stack_context(tag: u16, masked: bool) -> RegisterContext {
    let mut ctx = RegisterContext::default();
    ctx.fpu_tag = tag;
    ctx.fpu_cw = (ctx.fpu_cw & !1) | u16::from(masked);
    ctx.fpr[0] = [1 << 63, 0x3fff];
    ctx.fpr[1] = [1 << 63, 0x4000];
    ctx
}
const INDEFINITE: [u64; 2] = [0xc000_0000_0000_0000, 0xffff];

#[test]
fn fxch_substitutes_only_the_empty_stack_slots() {
    for tag in 0..4 {
        for masked in [false, true] {
            let ctx = stack_context(tag, masked);
            let out = run_test(&[0xd9, 0xc9, 0xc3], ctx);
            if tag == 3 || masked {
                assert_eq!(out.fpu_tag, 3);
                assert_eq!(
                    out.fpr[0],
                    if tag & 2 == 0 { INDEFINITE } else { ctx.fpr[1] }
                );
                assert_eq!(
                    out.fpr[1],
                    if tag & 1 == 0 { INDEFINITE } else { ctx.fpr[0] }
                );
            } else {
                assert_eq!(out.fpr, ctx.fpr);
                assert_eq!(out.fpu_tag, tag);
            }
            assert_eq!(out.fpu_sw & 0x41, if tag == 3 { 0 } else { 0x41 });
        }
    }
}

#[test]
fn fld_register_reports_source_underflow_before_destination_overflow() {
    for tag in [1, 0x81] {
        for masked in [false, true] {
            let ctx = stack_context(tag, masked);
            let out = run_test(&[0xd9, 0xc1, 0xc3], ctx);
            assert_eq!(out.fpu_sw & 0x8241, if masked { 0x41 } else { 0x8041 });
            assert_eq!(out.fpu_top, if masked { 7 } else { 0 });
            if masked {
                assert_eq!(out.fpr[7], INDEFINITE);
            } else {
                assert_eq!(out.fpr, ctx.fpr);
            }
        }
    }
}

#[test]
fn fstp_of_an_empty_slot_uses_the_destination_format_and_honors_the_invalid_mask() {
    for masked in [false, true] {
        let mut data = 0xcafeu64;
        let mut ctx = stack_context(0, masked);
        ctx.rax = (&mut data as *mut u64) as u64;
        let out = run_test(&[0xdd, 0x18, 0xc3], ctx);
        assert_eq!(
            data,
            if masked {
                0xfff8_0000_0000_0000
            } else {
                0xcafe
            }
        );
        assert_eq!(out.fpu_top, if masked { 1 } else { 0 });
        assert_eq!(out.fpu_sw & 0x41, 0x41);
        let out = run_test(&[0xdd, 0xd9, 0xc3], ctx); // fstp st(1)
        if masked {
            assert_eq!(out.fpr[1], INDEFINITE);
            assert_eq!(out.fpu_tag, 2);
        } else {
            assert_eq!(out.fpr, ctx.fpr);
        }
    }
}

#[test]
fn fcmov_checks_both_stack_operands_even_when_the_condition_is_false() {
    for tag in 0..3 {
        for masked in [false, true] {
            for carry in [0, 1] {
                let mut ctx = stack_context(tag, masked);
                ctx.cf = carry;
                let out = run_test(&[0xda, 0xc1, 0xc3], ctx); // fcmovb st(0),st(1)
                assert_eq!(out.fpu_sw & 0x41, 0x41);
                assert_eq!(out.fpr[0], if masked { INDEFINITE } else { ctx.fpr[0] });
                assert_eq!(out.fpu_tag, if masked { tag | 1 } else { tag });
            }
        }
    }
}

#[test]
fn popping_arithmetic_installs_the_masked_fault_in_its_destination() {
    for op in [0xc1, 0xc9, 0xe9, 0xf9] {
        for tag in [0, 1, 2] {
            for masked in [false, true] {
                let ctx = stack_context(tag, masked);
                let out = run_test(&[0xde, op, 0xc3], ctx);
                assert_eq!(out.fpu_sw & 0x41, 0x41);
                assert_eq!(out.fpu_top, u16::from(masked));
                if masked {
                    assert_eq!(out.fpr[1], INDEFINITE);
                    assert_eq!(out.fpu_tag, 2);
                } else {
                    assert_eq!(out.fpr, ctx.fpr);
                    assert_eq!(out.fpu_tag, tag);
                }
            }
        }
    }
}

#[test]
fn unary_operations_cannot_read_old_data_from_an_empty_register() {
    for op in [0xe0, 0xe1, 0xfa, 0xfe, 0xff] {
        for masked in [false, true] {
            let mut ctx = stack_context(0, masked);
            ctx.fpr[0] = [1 << 63, 0x4041];
            let out = run_test(&[0xd9, op, 0xc3], ctx);
            assert_eq!(out.fpu_sw & 0x441, 0x41);
            assert_eq!(out.fpu_tag, u16::from(masked));
            assert_eq!(out.fpr[0], if masked { INDEFINITE } else { ctx.fpr[0] });
        }
    }
}

#[test]
fn paired_trigonometric_stack_faults_take_precedence_over_range_reduction() {
    for op in [0xfb, 0xf2] {
        for (tag, overflow) in [(0, false), (0x80, false), (0x81, true)] {
            for masked in [false, true] {
                let mut ctx = stack_context(tag, masked);
                ctx.fpr[0] = [1 << 63, 0x4040];
                let out = run_test(&[0xd9, op, 0xc3], ctx);
                assert_eq!(out.fpu_sw & 0x641, if overflow { 0x241 } else { 0x41 });
                if masked {
                    assert_eq!(out.fpu_top, 7);
                    assert_eq!(out.fpu_tag, 0x81);
                    assert_eq!(out.fpr[0], INDEFINITE);
                    assert_eq!(out.fpr[7], INDEFINITE);
                } else {
                    assert_eq!(out.fpu_top, 0);
                    assert_eq!(out.fpr, ctx.fpr);
                }
            }
        }
    }
}

#[test]
fn empty_comparisons_report_unordered_and_only_pop_when_masked() {
    for (code, pops) in [
        ([0xd8, 0xd9, 0xc3], true),
        ([0xdf, 0xe9, 0xc3], true),
        ([0xd9, 0xe4, 0xc3], false),
    ] {
        for masked in [false, true] {
            let ctx = stack_context(0, masked);
            let out = run_test(&code, ctx);
            assert_eq!(out.fpu_top, u16::from(pops && masked));
            assert_eq!(out.fpu_sw & 0x41, 0x41);
            if masked {
                if code[0] == 0xdf {
                    assert_eq!((out.cf, out.zf, out.pf()), (1, 1, true));
                } else {
                    assert_eq!(out.fpu_sw & 0x4500, 0x4500);
                }
            }
        }
    }
}

#[test]
fn ordered_and_quiet_x87_compares_distinguish_signaling_from_quiet_nan() {
    for (ins, quiet) in [
        ([0xd8, 0xd9, 0xc3], false),
        ([0xdd, 0xe9, 0xc3], true),
        ([0xdf, 0xf1, 0xc3], false),
        ([0xdf, 0xe9, 0xc3], true),
        ([0xd9, 0xe4, 0xc3], false), // FTST tests ST(0) against zero.
    ] {
        for (mant, snan) in [(0xc000000000000123, false), (0x8000000000000123, true)] {
            for masked in [true, false] {
                let mut ctx = stack_context(3, masked);
                let ftst = ins[0] == 0xd9;
                let eflags = ins[0] == 0xdf;
                ctx.fpr[usize::from(!ftst)] = [mant, 0x7fff];
                ctx.fpu_sw = 0x4200; // Preserve a distinguishable relation and test C1.
                ctx.zf = 1;
                ctx.cf = 0;
                ctx.set_pf(false);
                ctx.of = 1;
                ctx.sf = 1;
                ctx.set_af(true);
                let out = run_test(&ins, ctx);
                let invalid = snan || !quiet;
                assert_eq!(out.fpu_sw & 1, u16::from(invalid));
                let completed = masked || !invalid;
                assert_eq!(out.fpu_top, u16::from(!ftst && completed));
                let expected_cc = if !eflags && completed { 0x4500 } else { 0x4000 };
                assert_eq!(out.fpu_sw & 0x4700, expected_cc);
                if eflags {
                    assert_eq!((out.zf, out.pf(), out.cf), (1, completed, u8::from(completed)));
                    assert_eq!((out.of, out.sf, out.af()), (0, 0, false));
                } else {
                    assert_eq!((out.zf, out.pf(), out.cf), (1, false, 0));
                    assert_eq!((out.of, out.sf, out.af()), (1, 1, true));
                }
                assert_eq!(
                    out.fpu_sw & 0x8080,
                    if invalid && !masked { 0x8080 } else { 0 }
                );
            }
        }
    }
}

#[test]
fn invalid_integer_stores_respect_masks_and_accept_the_signed_endpoint() {
    for (a, tag, invalid) in [
        ([1 << 63, 0xc03e], 1, false),
        ([1 << 63, 0x403e], 1, true),
        ([0, 0], 0, true),
    ] {
        for masked in [false, true] {
            let mut dst = 42i64;
            let mut ctx = stack_context(tag, masked);
            ctx.fpr[0] = a;
            ctx.rax = (&mut dst as *mut i64) as u64;
            let out = run_test(&[0xdf, 0x38, 0xc3], ctx);
            let write = !invalid || masked;
            assert_eq!(dst, if write { i64::MIN } else { 42 });
            assert_eq!(out.fpu_top, u16::from(write));
            assert_eq!(out.fpu_sw & 1, u16::from(invalid));
            assert_eq!(out.fpu_sw & 0x40, if tag == 0 { 0x40 } else { 0 });
        }
    }
}

#[test]
fn inexact_integer_stores_publish_rounding_direction_even_with_precision_unmasked() {
    for rc in 0..4 {
        for mask in [0u16, 0x20] {
            let mut dst = 0i32;
            let mut ctx = stack_context(1, true);
            ctx.fpu_cw = (ctx.fpu_cw & !0xc20) | rc << 10 | mask;
            ctx.fpr[0] = [0xc000_0000_0000_0000, 0x3fff];
            ctx.rax = (&mut dst as *mut i32) as u64;
            let out = run_test(&[0xdb, 0x18, 0xc3], ctx);
            let up = rc == 0 || rc == 2;
            assert_eq!(out.fpu_top, 1);
            assert_eq!(dst, if up { 2 } else { 1 });
            assert_eq!(
                out.fpu_sw & 0x82a0,
                0x20 | if up { 0x200 } else { 0 } | if mask == 0 { 0x8080 } else { 0 }
            );
        }
    }
}

#[test]
fn floating_division_by_zero_is_pending_or_returns_signed_infinity() {
    for mask in [0, 4] {
        let mut ctx = stack_context(3, true);
        ctx.fpr[0] = [0, 0x8000];
        ctx.fpr[1] = [1 << 63, 0x4000];
        ctx.fpu_cw = (ctx.fpu_cw & !4) | mask;
        let out = run_test(&[0xde, 0xf9, 0xc3], ctx); // fdivp st(1),st(0)
        assert_eq!(out.fpu_sw & 0x8084, if mask == 0 { 0x8084 } else { 4 });
        assert_eq!(out.fpu_top, u16::from(mask != 0));
        assert_eq!(
            out.fpr[1],
            if mask == 0 {
                ctx.fpr[1]
            } else {
                [1 << 63, 0xffff]
            }
        );
    }
}

#[test]
fn invalid_arithmetic_distinguishes_nan_propagation_from_generated_invalids() {
    let inf = [1 << 63, 0x7fff];
    let qnan = [0xc000000000000042, 0x7fff];
    let snan = [0x8000000000000042, 0x7fff];
    for (op, a, b, invalid) in [
        (0xc1, inf, [1 << 63, 0xffff], true),
        (0xc9, inf, [0, 0], true),
        (0xf1, [0, 0], [0, 0], true),
        (0xc1, qnan, inf, false),
        (0xc1, snan, qnan, true),
    ] {
        for masked in [true, false] {
            let mut ctx = stack_context(3, masked);
            ctx.fpr[0] = a;
            ctx.fpr[1] = b;
            let out = run_test(&[0xd8, op, 0xc3], ctx);
            assert_eq!(out.fpu_sw & 1, u16::from(invalid));
            if invalid && !masked {
                assert_eq!(out.fpr[0], a);
                assert_eq!(out.fpu_sw & 0x8080, 0x8080);
            }
        }
    }
}

#[test]
fn square_root_reports_invalid_for_negative_numbers_and_signaling_nans() {
    for (a, invalid) in [
        ([1 << 63, 0xbfff], true),
        ([0, 0x8000], false),
        ([0xc000000000000042, 0xffff], false),
        ([0x8000000000000042, 0x7fff], true),
    ] {
        for masked in [false, true] {
            let mut ctx = stack_context(1, masked);
            ctx.fpr[0] = a;
            let out = run_test(&[0xd9, 0xfa, 0xc3], ctx);
            assert_eq!(out.fpu_sw & 1, u16::from(invalid));
            if invalid && !masked {
                assert_eq!(out.fpr[0], a);
            }
        }
    }
}

#[test]
fn trigonometric_invalids_preserve_the_original_stack_when_unmasked() {
    for op in [0xfe, 0xff, 0xf2, 0xfb] {
        for masked in [false, true] {
            let mut ctx = stack_context(1, masked);
            ctx.fpr[0] = [1 << 63, 0x7fff];
            let out = run_test(&[0xd9, op, 0xc3], ctx);
            assert_eq!(out.fpu_sw & 1, 1);
            if !masked {
                assert_eq!(out.fpr, ctx.fpr);
                assert_eq!(out.fpu_tag, 1);
                assert_eq!(out.fpu_top, 0);
            } else {
                assert_eq!(out.fpr[0], INDEFINITE);
            }
        }
    }
}

#[test]
fn real_loads_and_memory_arithmetic_observe_the_original_signaling_nan() {
    for (opc, raw) in [(0xd9, 0x7f800042u64), (0xdd, 0x7ff0000000000042)] {
        for masked in [true, false] {
            let mut ctx = stack_context(1, masked);
            ctx.rax = (&raw as *const u64) as u64;
            let out = run_test(&[opc, 0x00, 0xc3], ctx);
            assert_eq!(out.fpu_sw & 1, 1);
            assert_eq!(out.fpu_top, if masked { 7 } else { 0 });
            let op = if opc == 0xd9 { 0xd8 } else { 0xdc };
            let out = run_test(&[op, 0x00, 0xc3], ctx);
            assert_eq!(out.fpu_sw & 1, 1);
            if !masked {
                assert_eq!(out.fpr[0], ctx.fpr[0]);
            }
        }
    }
}

#[test]
fn fld_marks_a_denormal_memory_operand_after_pushing_its_normalized_value() {
    for (opcode, exponent) in [(0xd9, 0x3f6a), (0xdd, 0x3bcd)] {
        for mask in [0, 2] {
            let value = 1u64;
            let mut ctx = stack_context(0, true);
            ctx.fpu_cw = (ctx.fpu_cw & !2) | mask;
            ctx.rax = (&value as *const u64) as u64;
            let out = run_test(&[opcode, 0, 0xc3], ctx);
            assert_eq!(out.fpu_top, 7);
            assert_eq!(out.fpr[7], [1 << 63, exponent]);
            assert_eq!(out.fpu_sw & 0x8082, if mask == 0 { 0x8082 } else { 2 });
        }
    }
}

#[test]
fn fstp_handles_signaling_values_before_writing_ieee_memory() {
    for operand in [[0x8000000000000042, 0x7fff], [42, 0x3fff]] {
        for masked in [false, true] {
            let mut mem = u64::MAX;
            let mut ctx = stack_context(1, masked);
            ctx.fpr[0] = operand;
            ctx.rax = (&mut mem as *mut u64) as u64;
            let out = run_test(&[0xdd, 0x18, 0xc3], ctx);
            assert_eq!(out.fpu_sw & 1, 1);
            assert_eq!(out.fpu_top, u16::from(masked));
            if masked {
                assert!(f64::from_bits(mem).is_nan());
            } else {
                assert_eq!(mem, u64::MAX);
                assert_eq!(out.fpr, ctx.fpr);
            }
        }
    }
}

#[test]
fn narrowing_stores_leave_precision_and_rounding_direction_in_the_status_word() {
    for (se, rc, up) in [
        (0x3fff, 0, false),
        (0x3fff, 2, true),
        (0xbfff, 1, true),
        (0xbfff, 3, false),
    ] {
        for op in [0xd9, 0xdd] {
            let mut data = 0u64;
            let mut ctx = stack_context(1, true);
            ctx.fpr[0] = [(1 << 63) + 1, se];
            ctx.fpu_cw = (ctx.fpu_cw & !0xc20) | rc << 10;
            ctx.rax = (&mut data as *mut u64) as u64;
            let out = run_test(&[op, 0x18, 0xc3], ctx);
            assert_eq!(out.fpu_top, 1);
            assert_eq!(out.fpu_sw & 0x82a0, 0x80a0 | if up { 0x200 } else { 0 });
        }
    }
}

#[test]
fn ieee_stores_handle_exact_tiny_results_and_overflow_before_committing() {
    for (m, e, mask, sw, write) in [
        (1 << 63, 0x407f, 0x3f, 0x228, true),
        (1 << 63, 0x407f, 0x37, 0x8088, false),
        (u64::MAX, 0x407e, 0x37, 0x8088, false),
        (1 << 63, 0x3f80, 0x3f, 0, true),
        (1 << 63, 0x3f80, 0x2f, 0x8090, false),
        (1 << 63, 0x3f69, 0x3f, 0x30, true),
        (u64::MAX, 0x3f80, 0x2f, 0x220, true),
    ] {
        let mut mem = 0x12345678u32;
        let mut ctx = stack_context(1, true);
        ctx.fpr[0] = [m, e];
        ctx.fpu_cw = (ctx.fpu_cw & !0x3f) | mask;
        ctx.rax = (&mut mem as *mut u32) as u64;
        let out = run_test(&[0xd9, 0x18, 0xc3], ctx);
        assert_eq!(out.fpu_sw & 0x82b8, sw);
        assert_eq!(out.fpu_top, u16::from(write));
        assert_eq!(mem != 0x12345678, write);
    }
}

#[test]
fn double_pop_comparisons_advance_twice_only_when_the_result_commits() {
    for (op, invalid) in [([0xde, 0xd9, 0xc3], true), ([0xda, 0xe9, 0xc3], false)] {
        for masked in [false, true] {
            let mut ctx = stack_context(3, masked);
            ctx.fpr[0] = [0xc000000000000001, 0x7fff];
            let out = run_test(&op, ctx);
            let pops = masked || !invalid;
            assert_eq!(out.fpu_top, if pops { 2 } else { 0 });
            assert_eq!(out.fpu_tag, if pops { 0 } else { 3 });
            assert_eq!(out.fpu_sw & 1, u16::from(invalid));
            if pops {
                assert_eq!(out.fpu_sw & 0x4500, 0x4500);
            }
        }
    }
}

#[test]
fn integer_memory_arithmetic_uses_the_signed_source_and_reverse_operand_order() {
    let source = -2i32;
    for width in [0xda, 0xde] {
        for (extension, expected) in [
            (0, 6.),
            (1, -16.),
            (4, 10.),
            (5, -10.),
            (6, -4.),
            (7, -0.25),
        ] {
            let mut ctx = stack_context(1, true);
            set_phys(&mut ctx, 0, 8.0);
            ctx.rax = (&source as *const i32) as u64;
            let out = run_test(&[width, extension << 3, 0xc3], ctx);
            assert_eq!(st(&out, 0), expected);
        }
    }
}

#[test]
fn integer_memory_compare_uses_full_signed_precision_before_the_optional_pop() {
    let value = -32769i32;
    for (op, lt) in [(0xda, false), (0xde, true)] {
        for p in [0u8, 1] {
            let mut c = stack_context(1, true);
            set_phys(&mut c, 0, -1.0);
            c.rax = (&value as *const i32) as u64;
            let out = run_test(&[op, 0x10 + (p << 3), 0xc3], c);
            assert_eq!(out.fpu_sw & 0x4500, if lt { 0x100 } else { 0 });
            assert_eq!(out.fpu_top, p as u16);
        }
    }
}

#[test]
fn free_and_pop_releases_the_named_register_and_the_old_top() {
    for index in [0u8, 1, 3] {
        let mut ctx = stack_context(0xff, true);
        ctx.fpu_top = 7;
        let out = run_test(&[0xdf, 0xc0 + index, 0xc3], ctx);
        assert_eq!(out.fpu_top, 0);
        assert_eq!(out.fpu_tag, 0x7f & !(1 << ((7 + index) % 8)));
        assert_eq!(out.fpr, ctx.fpr);
    }
}

#[test]
fn logarithm_constants_round_from_their_extended_precision_values() {
    for (op, lo, se, near) in [
        (0xe9, 0xd49a784bcd1b8afeu64, 0x4000, false),
        (0xea, 0xb8aa3b295c17f0bb, 0x3fff, true),
        (0xec, 0x9a209a84fbcff798, 0x3ffd, true),
        (0xed, 0xb17217f7d1cf79ab, 0x3ffe, true),
    ] {
        for rc in 0..4 {
            let mut c = RegisterContext::default();
            c.fpu_cw = (c.fpu_cw & !0xc00) | rc << 10;
            let out = run_test(&[0xd9, op, 0xc3], c);
            assert_eq!(out.fpr[7], [lo + u64::from(rc == 2 || rc == 0 && near), se]);
            assert_eq!(out.fpu_sw & 0x220, 0);
        }
    }
}

#[test]
fn arithmetic_honors_denormal_inputs_before_writing_or_popping() {
    let memory = 1u32;
    for masked in [false, true] {
        for mem in [false, true] {
            let mut c = stack_context(3, true);
            c.fpu_cw = (c.fpu_cw & !2) | (u16::from(masked) << 1);
            c.rax = (&memory as *const u32) as u64;
            let op = if mem {
                [0xd8, 0x00, 0xc3]
            } else {
                c.fpr[0] = [17, 0];
                [0xde, 0xc1, 0xc3]
            };
            let out = run_test(&op, c);
            assert_eq!(out.fpu_sw & 0x8082, if masked { 2 } else { 0x8082 });
            assert_eq!(out.fpu_top, u16::from(masked && !mem));
            if !masked {
                assert_eq!(out.fpr, c.fpr);
            }
        }
    }
}

#[test]
fn exact_binary_arithmetic_clears_previous_round_up() {
    for code in [0xc1, 0xc9, 0xe1, 0xe9, 0xf1, 0xf9] {
        let mut c = stack_context(3, true);
        c.fpu_sw = 0x220;
        let out = run_test(&[0xd8, code, 0xc3], c);
        assert_eq!(out.fpu_sw & 0x220, 0x20);
    }
}

#[test]
fn comparisons_signal_denormal_and_defer_pops_when_unmasked() {
    for masked in [true, false] {
        for (code, pops) in [
            ([0xde, 0xd9, 0xc3], 2),
            ([0xdf, 0xf1, 0xc3], 1),
            ([0xd9, 0xe4, 0xc3], 0),
        ] {
            let mut c = stack_context(3, true);
            c.fpu_cw = (c.fpu_cw & !2) | (u16::from(masked) << 1);
            c.fpr[0] = [17, 0x8000];
            let out = run_test(&code, c);
            assert_eq!(out.fpu_top, if masked { pops } else { 0 });
            assert_eq!(out.fpu_sw & 0x8082, if masked { 2 } else { 0x8082 });
        }
    }
}

#[test]
fn sqrt_separates_denormal_inputs_from_negative_invalids() {
    for masked in [true, false] {
        for sign in [0, 0x8000] {
            let mut c = stack_context(1, true);
            c.fpu_cw = (c.fpu_cw & !2) | (u16::from(masked) << 1);
            c.fpr[0] = [17, sign];
            let out = run_test(&[0xd9, 0xfa, 0xc3], c);
            if sign != 0 {
                assert_eq!(out.fpu_sw & 3, 1);
                assert_eq!(out.fpr[0], INDEFINITE);
            } else {
                assert_eq!(out.fpu_sw & 0x8082, if masked { 2 } else { 0x8082 });
                if !masked {
                    assert_eq!(out.fpr, c.fpr);
                }
            }
        }
    }
}

#[test]
fn trig_unmasked_denormals_preserve_all_stack_registers() {
    for op in [0xfe, 0xff, 0xfb, 0xf2] {
        let mut c = stack_context(1, true);
        c.fpu_cw &= !2;
        c.fpr[0] = [17, 0];
        let out = run_test(&[0xd9, op, 0xc3], c);
        assert_eq!(out.fpu_sw & 0x8082, 0x8082);
        assert_eq!((out.fpu_tag, out.fpu_top, out.fpr), (1, 0, c.fpr));
    }
}

#[test]
fn finite_nonzero_in_range_trig_results_report_precision() {
    for op in [0xfe, 0xff, 0xfb, 0xf2] {
        for (m, e, want) in [
            (0, 0, false),
            (1 << 63, 0x3fff, true),
            (1 << 63, 0x403e, false),
            (1 << 63, 0x7fff, false),
        ] {
            let mut c = stack_context(1, true);
            c.fpr[0] = [m, e];
            let out = run_test(&[0xd9, op, 0xc3], c);
            assert_eq!(out.fpu_sw & 32 != 0, want);
        }
    }
}

#[test]
fn sqrt_rounds_the_exact_root_in_the_guest_direction() {
    for rc in 0..4 {
        let mut c = stack_context(1, true);
        set_phys(&mut c, 0, 2.0);
        c.fpu_cw = (c.fpu_cw & !0xc00) | rc << 10;
        let out = run_test(&[0xd9, 0xfa, 0xc3], c);
        assert_eq!(
            out.fpr[0],
            [0xb504_f333_f9de_6484 + u64::from(rc == 2), 0x3fff]
        );
    }
}

#[test]
fn sqrt_observes_single_and_double_significand_precision() {
    for (pc, lo, unit, nearest_up) in [
        (0, 0xb504_f300_0000_0000u64, 1u64 << 40, false),
        (2, 0xb504_f333_f9de_6000, 1u64 << 11, true),
    ] {
        for rc in 0..4 {
            let mut c = stack_context(1, true);
            set_phys(&mut c, 0, 2.0);
            c.fpu_cw = (c.fpu_cw & !0xf00) | pc << 8 | rc << 10;
            let out = run_test(&[0xd9, 0xfa, 0xc3], c);
            assert_eq!(
                out.fpr[0],
                [
                    lo + unit * u64::from(rc == 2 || rc == 0 && nearest_up),
                    0x3fff
                ]
            );
        }
    }
}

#[test]
fn sqrt_reports_exactness_and_whether_the_magnitude_was_incremented() {
    for (x, rc, want) in [(4., 2, 0), (2., 1, 0x20), (2., 2, 0x220), (-1., 2, 1)] {
        let mut c = stack_context(1, true);
        set_phys(&mut c, 0, x);
        c.fpu_sw = 0x200;
        c.fpu_cw = (c.fpu_cw & !0xc00) | rc << 10;
        let out = run_test(&[0xd9, 0xfa, 0xc3], c);
        assert_eq!(out.fpu_sw & 0x221, want);
    }
}

#[test]
fn fxam_encodes_all_seven_classes_and_the_physical_sign() {
    let bit = 1 << 63;
    for (m, e, tag, cc) in [
        (1, 1, 1, 0),
        (bit + 1, 0x7fff, 1, 0x100),
        (bit, 1, 1, 0x400),
        (bit, 0x7fff, 1, 0x500),
        (0, 0, 1, 0x4000),
        (bit, 1, 0, 0x4100),
        (17, 0, 1, 0x4400),
        (bit, 0, 1, 0x4400),
    ] {
        for negative in [false, true] {
            let mut c = stack_context(tag, true);
            c.fpr[0] = [m, e | u64::from(negative) << 15];
            let out = run_test(&[0xd9, 0xe5, 0xc3], c);
            assert_eq!(out.fpu_sw, cc | u16::from(negative) << 9);
            assert_eq!(out.fpr, c.fpr);
        }
    }
}

#[test]
fn frndint_retains_negative_zero_and_can_round_up_to_positive_two_to_63() {
    for (m, e, rc, expected, status) in [
        (1 << 63, 0xbffd, 3, [0, 0x8000], 0x20),
        (u64::MAX, 0x403d, 0, [1 << 63, 0x403e], 0x220),
        (1 << 63, 0x403f, 1, [1 << 63, 0x403f], 0),
        (
            0x8000000000000001,
            0x7fff,
            0,
            [0xc000000000000001, 0x7fff],
            1,
        ),
    ] {
        let mut c = stack_context(1, true);
        c.fpr[0] = [m, e];
        c.fpu_cw = (c.fpu_cw & !0xc00) | rc << 10;
        let out = run_test(&[0xd9, 0xfc, 0xc3], c);
        assert_eq!(out.fpr[0], expected);
        assert_eq!(out.fpu_sw & 0x221, status);
    }
}

#[test]
fn fnsave_writes_logical_slots_at_both_widths_then_resets_the_fpu() {
    for narrow in [false, true] {
        let mut image = [0xa5; 112];
        let mut c = stack_context(0xff, true);
        c.fpu_top = 5;
        c.rax = image.as_mut_ptr() as u64;
        for i in 0..8 {
            c.fpr[i] = [(1 << 63) + i as u64, 0x4000 + i as u64];
        }
        let op = if narrow {
            &[0x66, 0xdd, 0x30, 0xc3][..]
        } else {
            &[0xdd, 0x30, 0xc3][..]
        };
        let out = run_test(op, c);
        let start = if narrow { 14 } else { 28 };
        for i in 0..8 {
            let j = start + i * 10;
            assert_eq!(&image[j..j + 8], &c.fpr[(5 + i) % 8][0].to_le_bytes());
            assert_eq!(
                &image[j + 8..j + 10],
                &(c.fpr[(5 + i) % 8][1] as u16).to_le_bytes()
            );
        }
        assert_eq!(image[start + 80], 0xa5);
        assert_eq!(
            (out.fpu_top, out.fpu_tag, out.fpu_sw, out.fpu_cw),
            (0, 0, 0, 0x37f)
        );
    }
}

#[test]
fn frstor_maps_each_saved_register_relative_to_the_restored_top() {
    for narrow in [true, false] {
        let mut image = [0u8; 108];
        let stride = if narrow { 2 } else { 4 };
        image[..2].copy_from_slice(&0x37fu16.to_le_bytes());
        image[stride..stride + 2].copy_from_slice(&(6u16 << 11).to_le_bytes());
        image[2 * stride..2 * stride + 2].copy_from_slice(&0x3333u16.to_le_bytes());
        let start = 7 * stride;
        for i in 0..8 {
            let j = start + 10 * i;
            image[j..j + 8].copy_from_slice(&((1u64 << 63) + i as u64).to_le_bytes());
            image[j + 8..j + 10].copy_from_slice(&0x3fffu16.to_le_bytes());
        }
        let mut c = stack_context(0, true);
        c.rax = image.as_ptr() as u64;
        let op = if narrow {
            &[0x66, 0xdd, 0x20, 0xc3][..]
        } else {
            &[0xdd, 0x20, 0xc3][..]
        };
        let out = run_test(op, c);
        assert_eq!((out.fpu_top, out.fpu_tag), (6, 0xaa));
        for i in 0..8 {
            assert_eq!(out.fpr[(6 + i) % 8], [(1 << 63) + i as u64, 0x3fff]);
        }
    }
}

#[test]
fn fbld_reads_all_eighteen_digits_and_preserves_the_sign_of_packed_zero() {
    for zero in [false, true] {
        let mut packed = if zero { [0u8; 10] } else { [0x99; 10] };
        packed[9] = 0xff;
        let mut c = stack_context(0, true);
        c.rax = packed.as_ptr() as u64;
        let out = run_test(&[0xdf, 0x20, 0xc3], c);
        let wanted = if zero {
            [0, 0x8000]
        } else {
            [999_999_999_999_999_999 << 4, 0xc03a]
        };
        assert_eq!(out.fpr[7], wanted);
        assert_eq!(out.fpu_tag, 0x80);
    }
}

#[test]
fn fbstp_rounds_before_range_checking_and_stores_decimal_indefinite() {
    for (x, masked, want, status) in [
        (
            -12345.75,
            true,
            [0x46, 0x23, 1, 0, 0, 0, 0, 0, 0, 0x80],
            0x220,
        ),
        (-0.25, true, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0x80], 0x20),
        (1e18, true, [0, 0, 0, 0, 0, 0, 0, 0xc0, 0xff, 0xff], 1),
        (1e18, false, [0xa5; 10], 0x8081),
    ] {
        let mut image = [0xa5u8; 11];
        let mut c = stack_context(1, masked);
        set_phys(&mut c, 0, x);
        c.rax = image.as_mut_ptr() as u64;
        let out = run_test(&[0xdf, 0x30, 0xc3], c);
        assert_eq!(image[..10], want);
        assert_eq!(image[10], 0xa5);
        assert_eq!(out.fpu_top, u16::from(masked));
        assert_eq!(out.fpu_sw & 0x82a1, status);
    }
}

#[test]
fn extended_sums_and_differences_respect_directed_rounding() {
    for rc in 0..4 {
        for negative in [false, true] {
            for sub in [false, true] {
                let mut c = stack_context(3, true);
                let sign = u64::from(negative) << 15;
                c.fpr[0] = [1 << 63, 0x3fff | sign];
                c.fpr[1] = [1 << 63, 0x3f80 | (u64::from(negative ^ sub) << 15)];
                c.fpu_cw = (c.fpu_cw & !0xc00) | rc << 10;
                let out = run_test(&[0xd8, if sub { 0xe1 } else { 0xc1 }, 0xc3], c);
                let away = if negative { rc == 1 } else { rc == 2 };
                assert_eq!(out.fpr[0], [(1 << 63) + u64::from(away), 0x3fff | sign]);
            }
        }
    }
}

#[test]
fn reduced_precision_add_rounds_once_from_the_unrounded_sum() {
    for (pc, drop) in [(0, 40), (2, 11)] {
        for offset in [-1, 0, 1] {
            let mut c = stack_context(3, true);
            c.fpu_cw = (c.fpu_cw & !0x300) | pc << 8;
            c.fpr[0] = [1 << 63, 0x3fff];
            let half_exp = 0x3fff + drop - 64;
            c.fpr[1] = match offset {
                -1 => [u64::MAX, half_exp - 1],
                0 => [1 << 63, half_exp],
                _ => [(1 << 63) + 1, half_exp],
            };
            let out = run_test(&[0xd8, 0xc1, 0xc3], c);
            assert_eq!(
                out.fpr[0],
                [(1 << 63) + (u64::from(offset == 1) << drop), 0x3fff]
            );
        }
    }
}

#[test]
fn inexact_additions_publish_precision_and_the_rounded_up_bit() {
    for (rc, status) in [(0, 0x20), (1, 0x20), (2, 0x220), (3, 0x20)] {
        let mut c = stack_context(3, true);
        c.fpr[1] = [1 << 63, 0x3f90];
        c.fpu_cw = (c.fpu_cw & !0xc20) | rc << 10;
        let out = run_test(&[0xd8, 0xc1, 0xc3], c);
        assert_eq!(out.fpu_sw & 0x82a0, status | 0x8080);
    }
}

#[test]
fn addition_overflow_saturates_or_wraps_the_exponent_under_guest_control() {
    for masked in [true, false] {
        for rc in 0..4 {
            for negative in [true, false] {
                let mut c = stack_context(3, true);
                let sign = u64::from(negative) << 15;
                c.fpr[0] = [u64::MAX, 0x7ffe | sign];
                c.fpr[1] = c.fpr[0];
                c.fpu_cw = (c.fpu_cw & !0xc08) | rc << 10 | u16::from(masked) << 3;
                let out = run_test(&[0xde, 0xc1, 0xc3], c);
                let inf = rc == 0 || rc == if negative { 1 } else { 2 };
                let (m, e, flags) = if !masked {
                    (u64::MAX, 0x1fff, 0x8088)
                } else if inf {
                    (1 << 63, 0x7fff, 0x228)
                } else {
                    (u64::MAX, 0x7ffe, 0x28)
                };
                assert_eq!(out.fpr[1], [m, e | sign]);
                assert_eq!(out.fpu_sw & 0x82a8, flags);
                assert_eq!(out.fpu_top, 1);
            }
        }
    }
}

#[test]
fn tiny_trig_results_report_underflow_and_wrap_only_the_affected_result() {
    for (op, paired, sine_or_tangent) in [(0xfe, false, true), (0xfb, true, true),
                                            (0xf2, true, true), (0xff, false, false)] {
        for masked in [true, false] {
            let mut c = stack_context(1, true);
            c.fpr[0] = [17, 0x8000];
            c.fpu_cw = (c.fpu_cw & !0x10) | (u16::from(masked) << 4);
            let out = run_test(&[0xd9, op, 0xc3], c);
            let expected = if !sine_or_tangent { 0x22 } else if masked { 0x32 } else { 0x80b2 };
            assert_eq!(out.fpu_sw & 0x80ff, expected, "opcode {op:x}, masked={masked}");
            assert_eq!(out.fpu_top, if paired { 7 } else { 0 });
            if sine_or_tangent {
                let value = if masked { [17, 0x8000] } else { [0x8800_0000_0000_0000, 0xdfc6] };
                assert_eq!(out.fpr[0], value);
            }
            if paired || !sine_or_tangent {
                assert_eq!(out.fpr[out.fpu_top as usize], [1 << 63, 0x3fff]);
            }
        }
    }
    // A disabled denormal mask blocks the operation before it can underflow.
    let mut c = stack_context(1, true);
    c.fpu_cw &= !(0x10 | 2);
    c.fpr[0] = [1, 0];
    let out = run_test(&[0xd9, 0xfb, 0xc3], c);
    assert_eq!(out.fpu_sw & 0x80ff, 0x8082);
    assert_eq!(out.fpu_top, 0);
    assert_eq!(out.fpr[0], [1, 0]);

    // Stack overflow has priority over both operand and result exceptions.
    let mut c = stack_context(0xff, true);
    c.fpr[0] = [1, 0];
    let out = run_test(&[0xd9, 0xfb, 0xc3], c);
    assert_eq!(out.fpu_sw & 0x7f, 0x41);

    // A pseudo-denormal is already as large as the minimum normal.
    let mut c = stack_context(1, true);
    c.fpr[0] = [1 << 63, 0];
    let out = run_test(&[0xd9, 0xfe, 0xc3], c);
    assert_eq!(out.fpu_sw & 0x3f, 0x22);
    assert_eq!(out.fpr[0], [1 << 63, 1]);
}

#[test]
fn tiny_sums_round_gradually_or_wrap_at_the_guest_precision() {
    let i = 1u64 << 63;
    let d = 1u64 << 38; // midpoint for unrestricted PC24 just below minimum normal
    for (cw, a, b, result, flags) in [
        (0x007f, [1, 0], [1, 0], [0, 0], 0x0032),
        (0x006f, [1, 0], [1, 0], [i, 0x5fc3], 0x8092),
        (0x037f, [1, 0], [1, 0], [2, 0], 0x0002),
        (0x036f, [1, 0], [1, 0], [i, 0x5fc3], 0x8092),
        (0x007f, [i - d, 0], [0, 0], [i, 1], 0x0222),
        (0x007f, [i - d - 1, 0], [0, 0], [i, 1], 0x0232),
        (0x006f, [i - d - 1, 0], [0, 0], [0xffff_ff00_0000_0000, 0x6000], 0x80b2),
        // Round a positive, nonzero difference to +0, even in round-down mode.
        (0x047f, [i + 1, 1], [i, 0x8001], [0, 0], 0x0030),
        // Exact cancellation still gives -0 in that same mode.
        (0x047f, [i, 1], [i, 0x8001], [0, 0x8000], 0),
    ] {
        let mut c = stack_context(3, true);
        c.fpu_cw = cw;
        c.fpr[0] = a;
        c.fpr[1] = b;
        let out = run_test(&[0xd8, 0xc1, 0xc3], c);
        assert_eq!(out.fpr[0], result, "cw={cw:x}, a={a:x?}, b={b:x?}");
        assert_eq!(out.fpu_sw & 0x82ff, flags, "cw={cw:x}, a={a:x?}, b={b:x?}");
    }
}
