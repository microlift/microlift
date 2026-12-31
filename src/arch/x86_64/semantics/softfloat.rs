//! Software x87 80-bit floating point as pure Cranelift IR.
//!
//! Free `emit_*` builders over raw `(mant: i64, se: i32)` pairs (explicit integer bit at 63; `se` = sign at bit 15, biased exponent below).
//! Free so one body serves inline emission and outlined helpers ([`F80Kernel`]), the default.
//! Basic arithmetic honors the x87 control word. Transcendentals use
//! fixed-point approximations and are not guaranteed correctly rounded.

mod arithmetic;
mod atan;
pub(crate) mod round;
use crate::arch::x86_64::context::X87_CW_RESET;
use arithmetic::Quotient;
pub(crate) use arithmetic::{denormal, signaling, unsupported};

use cranelift::prelude::*;
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::FunctionBuilder;

const EXP_MAX: i64 = 0x7FFF;
const SIGN_BIT: i64 = 1 << 15;
const BIAS: i64 = 16383;
pub(super) const INT_BIT: i64 = 0x8000_0000_0000_0000u64 as i64;
pub(super) const QUIET_BIT: i64 = 1 << 62;
const FRAC_MASK: i64 = 0x7FFF_FFFF_FFFF_FFFF;
/// x87 QNaN floating-point indefinite: sign 1, exp all-ones, mantissa `1.1000`.
const QNAN_MANT: i64 = 0xC000_0000_0000_0000u64 as i64;
const QNAN_SE: i64 = 0xFFFF;

fn sign_of(b: &mut FunctionBuilder, se: Value) -> Value {
    let s = b.ins().ushr_imm_u(se, 15);
    b.ins().band_imm_u(s, 1)
}

fn exp_of(b: &mut FunctionBuilder, se: Value) -> Value {
    b.ins().band_imm_u(se, EXP_MAX)
}

fn frac_of(b: &mut FunctionBuilder, mant: Value) -> Value {
    b.ins().band_imm_u(mant, FRAC_MASK)
}

fn is_exp_max(b: &mut FunctionBuilder, se: Value) -> Value {
    let e = exp_of(b, se);
    b.ins().icmp_imm_s(IntCC::Equal, e, EXP_MAX)
}

pub(super) fn is_nan(b: &mut FunctionBuilder, mant: Value, se: Value) -> Value {
    let em = is_exp_max(b, se);
    let f = frac_of(b, mant);
    let fnz = b.ins().icmp_imm_s(IntCC::NotEqual, f, 0);
    b.ins().band(em, fnz)
}

pub(super) fn is_inf(b: &mut FunctionBuilder, mant: Value, se: Value) -> Value {
    let em = is_exp_max(b, se);
    let f = frac_of(b, mant);
    let fz = b.ins().icmp_imm_s(IntCC::Equal, f, 0);
    b.ins().band(em, fz)
}

fn is_zero(b: &mut FunctionBuilder, mant: Value, se: Value) -> Value {
    let e = exp_of(b, se);
    let ez = b.ins().icmp_imm_s(IntCC::Equal, e, 0);
    let mz = b.ins().icmp_imm_s(IntCC::Equal, mant, 0);
    b.ins().band(ez, mz)
}

fn compose_se(b: &mut FunctionBuilder, sign: Value, exp: Value) -> Value {
    let s = b.ins().ishl_imm_u(sign, 15);
    b.ins().bor(s, exp)
}

pub(super) fn qnan(b: &mut FunctionBuilder) -> (Value, Value) {
    let m = b.ins().iconst(types::I64, QNAN_MANT);
    let se = b.ins().iconst(types::I32, QNAN_SE);
    (m, se)
}

fn inf(b: &mut FunctionBuilder, sign: Value) -> (Value, Value) {
    let m = b.ins().iconst(types::I64, INT_BIT);
    let e = b.ins().iconst(types::I32, EXP_MAX);
    let se = compose_se(b, sign, e);
    (m, se)
}

fn signed_zero(b: &mut FunctionBuilder, sign: Value) -> (Value, Value) {
    let m = b.ins().iconst(types::I64, 0);
    let e = b.ins().iconst(types::I32, 0);
    let se = compose_se(b, sign, e);
    (m, se)
}

/// Round `sig` up by `inc` (0/1); on overflow to `2^64` reset to the integer bit and report a `+1` exponent step.
/// Returns `(sig_rounded, exp_carry_i32)`.
fn round_significand(b: &mut FunctionBuilder, sig: Value, inc: Value) -> (Value, Value) {
    let sig_r = b.ins().iadd(sig, inc);
    let carry = b.ins().icmp_imm_s(IntCC::Equal, sig_r, 0);
    let msb = b.ins().iconst(types::I64, INT_BIT);
    let sig_final = b.ins().select(carry, msb, sig_r);
    let exp_carry = b.ins().uextend(types::I32, carry);
    (sig_final, exp_carry)
}

/// Count leading zeros of a 128-bit value, returned as an `I64`.
fn clz128(b: &mut FunctionBuilder, x: Value) -> Value {
    let hi = {
        let h = b.ins().ushr_imm_u(x, 64);
        b.ins().ireduce(types::I64, h)
    };
    let lo = b.ins().ireduce(types::I64, x);
    let hi_nz = b.ins().icmp_imm_s(IntCC::NotEqual, hi, 0);
    let clz_hi = b.ins().clz(hi);
    let clz_lo = {
        let c = b.ins().clz(lo);
        b.ins().iadd_imm_s(c, 64)
    };
    b.ins().select(hi_nz, clz_hi, clz_lo)
}

/// Extended precision, round to nearest even, without status output.
pub fn emit_f80_add(
    b: &mut FunctionBuilder,
    am: Value,
    ase: Value,
    bm: Value,
    bse: Value,
) -> (Value, Value) {
    let cw = b.ins().iconst(types::I32, X87_CW_RESET as i64);
    let (m, se, _) = arithmetic::binary(b, F80Kernel::Add, &[am, ase, bm, bse, cw]);
    (m, se)
}

/// Extended precision, round to nearest even, without status output.
pub fn emit_f80_sub(
    b: &mut FunctionBuilder,
    am: Value,
    ase: Value,
    bm: Value,
    bse: Value,
) -> (Value, Value) {
    let cw = b.ins().iconst(types::I32, X87_CW_RESET as i64);
    let (m, se, _) = arithmetic::binary(b, F80Kernel::Sub, &[am, ase, bm, bse, cw]);
    (m, se)
}

/// Extended precision, round to nearest even, without status output.
pub fn emit_f80_mul(
    b: &mut FunctionBuilder,
    am: Value,
    ase: Value,
    bm: Value,
    bse: Value,
) -> (Value, Value) {
    let cw = b.ins().iconst(types::I32, X87_CW_RESET as i64);
    let (m, se, _) = arithmetic::binary(b, F80Kernel::Mul, &[am, ase, bm, bse, cw]);
    (m, se)
}

/// Extended precision, round to nearest even, without status output.
pub fn emit_f80_div(
    b: &mut FunctionBuilder,
    am: Value,
    ase: Value,
    bm: Value,
    bse: Value,
) -> (Value, Value) {
    let cw = b.ins().iconst(types::I32, X87_CW_RESET as i64);
    let (m, se, _) = arithmetic::binary(b, F80Kernel::Div, &[am, ase, bm, bse, cw]);
    (m, se)
}

pub fn emit_f80_sqrt(b: &mut FunctionBuilder, am: Value, ase: Value) -> (Value, Value) {
    let cw = b.ins().iconst(types::I32, X87_CW_RESET as i64);
    let (m, se, _) = arithmetic::sqrt(b, am, ase, cw);
    (m, se)
}

/// Ordered compare of two raw 80-bit values, returning `(unordered, equal, less_than)` as I8;
/// when unordered the other two are unspecified (callers OR `unordered` into the flags).
pub fn emit_f80_cmp(
    b: &mut FunctionBuilder,
    am: Value,
    ase: Value,
    bm: Value,
    bse: Value,
) -> (Value, Value, Value) {
    let a_nan = is_nan(b, am, ase);
    let b_nan = is_nan(b, bm, bse);
    let unord = b.ins().bor(a_nan, b_nan);
    let bad_a = unsupported(b, am, ase);
    let bad_b = unsupported(b, bm, bse);
    let invalid = b.ins().bor(bad_a, bad_b);
    let unord = b.ins().bor(unord, invalid);

    let a_zero = is_zero(b, am, ase);
    let b_zero = is_zero(b, bm, bse);
    let sa = sign_of(b, ase);
    let sb = sign_of(b, bse);
    // Treat both signed zeros as +0 so -0 == +0.
    let zero_i32 = b.ins().iconst(types::I32, 0);
    let sa_eff = b.ins().select(a_zero, zero_i32, sa);
    let sb_eff = b.ins().select(b_zero, zero_i32, sb);

    // Exponent zero has the same scale as one. The integer bit then
    // distinguishes ordinary subnormals from pseudo-denormals.
    let exp_a = exp_of(b, ase);
    let exp_b = exp_of(b, bse);
    let one = b.ins().iconst(types::I32, 1);
    let exp_a = b.ins().umax(exp_a, one);
    let exp_b = b.ins().umax(exp_b, one);
    let mag = |b: &mut FunctionBuilder, exp: Value, mant: Value| -> Value {
        let e128 = b.ins().uextend(types::I128, exp);
        let e_hi = b.ins().ishl_imm_u(e128, 64);
        let m128 = b.ins().uextend(types::I128, mant);
        b.ins().bor(e_hi, m128)
    };
    let mag_a = mag(b, exp_a, am);
    let mag_b = mag(b, exp_b, bm);

    let signs_diff = b.ins().icmp(IntCC::NotEqual, sa_eff, sb_eff);
    let mag_lt = b.ins().icmp(IntCC::UnsignedLessThan, mag_a, mag_b);
    let mag_gt = b.ins().icmp(IntCC::UnsignedGreaterThan, mag_a, mag_b);
    let mag_eq = b.ins().icmp(IntCC::Equal, mag_a, mag_b);

    let a_is_neg = b.ins().icmp_imm_s(IntCC::Equal, sa_eff, 1);
    // Same sign: positive -> lt by magnitude; negative -> lt by reversed magnitude.
    let same_sign_lt = b.ins().select(a_is_neg, mag_gt, mag_lt);
    // Different signs: a < b iff a is the negative one.
    let lt = b.ins().select(signs_diff, a_is_neg, same_sign_lt);
    let not_signs_diff = b.ins().bxor_imm_u(signs_diff, 1);
    let eq = b.ins().band(not_signs_diff, mag_eq);

    (unord, eq, lt)
}

/// `floor((2/pi) * 2^256)`, least-significant limb first.
/// Payne-Hanek needs `2/pi` far past 80 bits; 256 covers `|x| < 2^63` (worst-case cancellation ~2^-70).
const TWO_OVER_PI_Q256: [u64; 4] = [
    0xFE51_63AB_DEBB_C561,
    0xDB62_9599_3C43_9041,
    0xFC27_57D1_F534_DDC0,
    0xA2F9_836E_4E44_1529,
];

/// `floor((pi/2) * 2^127)`, as `(high, low)` 64-bit halves.
const PI_OVER_2_Q127: (u64, u64) = (0xC90F_DAA2_2168_C234, 0xC4C6_628B_80DC_1CD1);

/// Taylor coefficients of `cos` in `u = r^2`: `(-1)^k / (2k)!`, Q126 `(high, low)`; twelve terms give error below 2^-87 over `|r| <= pi/4`.
const COS_COEFFS_Q126: [(u64, u64); TRIG_POLY_TERMS] = [
    (0x4000_0000_0000_0000, 0x0000_0000_0000_0000),
    (0xE000_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x02AA_AAAA_AAAA_AAAA, 0xAAAA_AAAA_AAAA_AAAB),
    (0xFFE9_3E93_E93E_93E9, 0x3E93_E93E_93E9_3E94),
    (0x0000_6806_8068_0680, 0x6806_8068_0680_6807),
    (0xFFFF_FED8_1B04_8876, 0x0A38_D10F_E92C_159A),
    (0x0000_0002_3DDB_1DFF, 0x1B12_F6A8_9B53_0F5A),
    (0xFFFF_FFFF_FCD8_D16A, 0xE7F0_6C5B_E8A4_1D74),
    (0x0000_0000_0003_5CFE, 0x7CE6_7703_E23B_0CAD),
    (0xFFFF_FFFF_FFFF_FD2F, 0xB0F3_88D0_4D10_89FF),
    (0x0000_0000_0000_0001, 0xE542_BA40_2022_507B),
    (0xFFFF_FFFF_FFFF_FFFF, 0xFEF3_1C69_2480_7AD7),
];

/// Taylor coefficients of `sin(r)/r` in `u = r^2`: `(-1)^k / (2k+1)!`, Q126.
const SIN_COEFFS_Q126: [(u64, u64); TRIG_POLY_TERMS] = [
    (0x4000_0000_0000_0000, 0x0000_0000_0000_0000),
    (0xF555_5555_5555_5555, 0x5555_5555_5555_5555),
    (0x0088_8888_8888_8888, 0x8888_8888_8888_8889),
    (0xFFFC_BFCB_FCBF_CBFC, 0xBFCB_FCBF_CBFC_BFCC),
    (0x0000_0B8E_F1D2_AB63, 0x99C7_D560_E447_2801),
    (0xFFFF_FFE5_19BA_980A, 0xBB1C_7018_B81B_47C8),
    (0x0000_0000_2C24_8C27, 0x50DA_12F9_4706_63A4),
    (0xFFFF_FFFF_FFCA_3018, 0x3198_8FC1_DC4F_352A),
    (0x0000_0000_0000_32A5, 0x8EE0_615A_94D6_4C0A),
    (0xFFFF_FFFF_FFFF_FFDA, 0x16C9_72FD_7D51_B66C),
    (0x0000_0000_0000_0000, 0x171B_8EF6_DCF5_718C),
    (0xFFFF_FFFF_FFFF_FFFF, 0xFFF4_4F25_F674_E3F3),
];

const TRIG_POLY_TERMS: usize = 12;

/// Biased exponent of `0.5`: at or above it an argument may exceed `pi/4` and needs reducing.
const REDUCE_MIN_EXP: i64 = 16382;

/// Materialise a 128-bit constant from 64-bit halves (`iconst` tops out at `I64`).
fn const_i128(b: &mut FunctionBuilder, hi: u64, lo: u64) -> Value {
    let h = b.ins().iconst(types::I64, hi as i64);
    let l = b.ins().iconst(types::I64, lo as i64);
    join128(b, h, l)
}

fn join128(b: &mut FunctionBuilder, hi: Value, lo: Value) -> Value {
    let h = b.ins().uextend(types::I128, hi);
    let h = b.ins().ishl_imm_u(h, 64);
    let l = b.ins().uextend(types::I128, lo);
    b.ins().bor(h, l)
}

fn lo64(b: &mut FunctionBuilder, v: Value) -> Value {
    b.ins().ireduce(types::I64, v)
}

fn hi64(b: &mut FunctionBuilder, v: Value) -> Value {
    let s = b.ins().ushr_imm_u(v, 64);
    b.ins().ireduce(types::I64, s)
}

fn zero128(b: &mut FunctionBuilder) -> Value {
    let z = b.ins().iconst(types::I64, 0);
    b.ins().uextend(types::I128, z)
}

/// Widen an `I32`/`I64` shift amount to `I128`.
fn shift_amt(b: &mut FunctionBuilder, v: Value) -> Value {
    b.ins().uextend(types::I128, v)
}

/// High 128 bits of the unsigned 256-bit product `x * y`; schoolbook over four 64-bit limbs (no `umulhi.i128`).
fn umulhi128(b: &mut FunctionBuilder, x: Value, y: Value) -> Value {
    let x0 = lo64(b, x);
    let x1 = hi64(b, x);
    let y0 = lo64(b, y);
    let y1 = hi64(b, y);
    let mul = |b: &mut FunctionBuilder, a: Value, c: Value| {
        let a = b.ins().uextend(types::I128, a);
        let c = b.ins().uextend(types::I128, c);
        b.ins().imul(a, c)
    };
    let p00 = mul(b, x0, y0);
    let p01 = mul(b, x0, y1);
    let p10 = mul(b, x1, y0);
    let p11 = mul(b, x1, y1);

    let mask = const_i128(b, 0, u64::MAX);
    let mid = {
        let c00 = b.ins().ushr_imm_u(p00, 64);
        let l01 = b.ins().band(p01, mask);
        let l10 = b.ins().band(p10, mask);
        let s = b.ins().iadd(c00, l01);
        b.ins().iadd(s, l10)
    };
    let h01 = b.ins().ushr_imm_u(p01, 64);
    let h10 = b.ins().ushr_imm_u(p10, 64);
    let hmid = b.ins().ushr_imm_u(mid, 64);
    let s = b.ins().iadd(p11, h01);
    let s = b.ins().iadd(s, h10);
    b.ins().iadd(s, hmid)
}

/// High 128 bits of `a * y` with `a` signed and `y` unsigned: the unsigned product plus a correction.
fn mulhi_su(b: &mut FunctionBuilder, a: Value, y: Value) -> Value {
    let hi = umulhi128(b, a, y);
    let z = zero128(b);
    let neg = b.ins().icmp(IntCC::SignedLessThan, a, z);
    let corr = b.ins().select(neg, y, z);
    b.ins().isub(hi, corr)
}

/// Reduce `|x|` (raw significand and biased exponent) modulo `pi/2`, returning `(n, r_sig, r_exp, r_sign)`:
/// the nearest quadrant `n = round(|x| / (pi/2))` and the remainder `|r| <= pi/4` as normalised significand, exponent and sign.
/// The caller must have established that `x` is finite and `|x| < 2^63`, which the 256-bit `2/pi` window needs.
fn emit_trig_reduce(b: &mut FunctionBuilder, m: Value, e: Value) -> (Value, Value, Value, Value) {
    let i128 = types::I128;
    let i32t = types::I32;

    // `|x| < 1/2` is its own remainder in quadrant 0; both paths are computed and selected, with shifts clamped.
    let need = b
        .ins()
        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, e, REDUCE_MIN_EXP);

    // `x = m * 2^E` with `E = e - 16446`; the reduction path has `E` in
    // [-64, -1], so `t = -E` lies in [1, 64].
    let t = {
        let base = b.ins().iconst(i32t, 16446);
        let t = b.ins().isub(base, e);
        let one = b.ins().iconst(i32t, 1);
        let too_small = b.ins().icmp_imm_s(IntCC::SignedLessThan, t, 1);
        let t = b.ins().select(too_small, one, t);
        let c64 = b.ins().iconst(i32t, 64);
        let too_big = b.ins().icmp_imm_s(IntCC::SignedGreaterThan, t, 64);
        b.ins().select(too_big, c64, t)
    };

    // D = floor((2/pi) * 2^(256+E)) = TWO_OVER_PI_Q256 >> t, as four limbs.
    let a_lo = const_i128(b, TWO_OVER_PI_Q256[1], TWO_OVER_PI_Q256[0]);
    let a_hi = const_i128(b, TWO_OVER_PI_Q256[3], TWO_OVER_PI_Q256[2]);
    let t128 = shift_amt(b, t);
    let inv_t = {
        let c128 = b.ins().iconst(i32t, 128);
        let d = b.ins().isub(c128, t);
        shift_amt(b, d)
    };
    let d_lo = {
        let down = b.ins().ushr(a_lo, t128);
        let up = b.ins().ishl(a_hi, inv_t);
        b.ins().bor(down, up)
    };
    let d_hi = b.ins().ushr(a_hi, t128);
    let d_limbs = [lo64(b, d_lo), hi64(b, d_lo), lo64(b, d_hi), hi64(b, d_hi)];

    // U = m * D: a 320-bit product whose limbs 0..3 are the fractional part of
    // `|x| / (pi/2)` (in units of 2^-256) and whose limb 4 is its integer part.
    let m128 = b.ins().uextend(i128, m);
    let mut carry = b.ins().iconst(types::I64, 0);
    let mut frac = [carry; 4];
    for (i, &d) in d_limbs.iter().enumerate() {
        let d128 = b.ins().uextend(i128, d);
        let p = b.ins().imul(m128, d128);
        let c128 = b.ins().uextend(i128, carry);
        let p = b.ins().iadd(p, c128);
        frac[i] = lo64(b, p);
        carry = hi64(b, p);
    }
    let int_part = carry;

    let frac_lo = join128(b, frac[1], frac[0]);
    let frac_hi = join128(b, frac[3], frac[2]);

    // Round the quotient to nearest: a fraction >= 1/2 goes to the next quadrant with a negative remainder.
    let half = {
        let s = b.ins().ushr_imm_u(frac_hi, 127);
        b.ins().ireduce(types::I64, s)
    };
    let half_b = b.ins().icmp_imm_s(IntCC::NotEqual, half, 0);
    let n = b.ins().iadd(int_part, half);

    // |frac - n| as a 256-bit fraction: either `frac` or its two's complement.
    let z = zero128(b);
    let neg_lo = b.ins().isub(z, frac_lo);
    let neg_hi = {
        let borrow = {
            let nz = b.ins().icmp(IntCC::NotEqual, frac_lo, z);
            b.ins().uextend(i128, nz)
        };
        let h = b.ins().isub(z, frac_hi);
        b.ins().isub(h, borrow)
    };
    let mag_lo = b.ins().select(half_b, neg_lo, frac_lo);
    let mag_hi = b.ins().select(half_b, neg_hi, frac_hi);

    // Normalise the magnitude to its top 128 bits, `M`, with `c` leading zeros
    // over the full 256: `|frac - n| = (M / 2^128) * 2^-c`.
    let hi_nz = b.ins().icmp(IntCC::NotEqual, mag_hi, z);
    let c = {
        let ch = clz128(b, mag_hi);
        let cl = {
            let c = clz128(b, mag_lo);
            b.ins().iadd_imm_s(c, 128)
        };
        b.ins().select(hi_nz, ch, cl)
    };
    let c32 = b.ins().ireduce(i32t, c);
    let c128 = shift_amt(b, c);
    let m_from_hi = {
        let up = b.ins().ishl(mag_hi, c128);
        let rest = {
            let c128v = b.ins().iconst(i32t, 128);
            let d = b.ins().isub(c128v, c32);
            let d = shift_amt(b, d);
            let r = b.ins().ushr(mag_lo, d);
            // `c == 0` would be a 128-bit shift, masked to zero by Cranelift; nothing to carry then.
            let c_zero = b.ins().icmp_imm_s(IntCC::Equal, c, 0);
            b.ins().select(c_zero, z, r)
        };
        b.ins().bor(up, rest)
    };
    let m_from_lo = {
        let d = b.ins().iadd_imm_s(c32, -128);
        let d = shift_amt(b, d);
        b.ins().ishl(mag_lo, d)
    };
    let mnorm = b.ins().select(hi_nz, m_from_hi, m_from_lo);

    // |r| = (M / 2^128) * 2^-c * (pi/2); the product lands in [0.785, 1.571)
    // as a Q127 value.
    let pi2 = const_i128(b, PI_OVER_2_Q127.0, PI_OVER_2_Q127.1);
    let w = umulhi128(b, mnorm, pi2);
    let top_set = {
        let s = b.ins().ushr_imm_u(w, 127);
        let s = b.ins().ireduce(types::I64, s);
        b.ins().icmp_imm_s(IntCC::NotEqual, s, 0)
    };
    let k = {
        let k64 = b.ins().iconst(i32t, 64);
        let k63 = b.ins().iconst(i32t, 63);
        b.ins().select(top_set, k64, k63)
    };
    let sig = {
        let sh = shift_amt(b, k);
        let s = b.ins().ushr(w, sh);
        b.ins().ireduce(types::I64, s)
    };
    let round_bit = {
        let km1 = b.ins().iadd_imm_s(k, -1);
        let sh = shift_amt(b, km1);
        let s = b.ins().ushr(w, sh);
        let s = b.ins().ireduce(types::I64, s);
        b.ins().band_imm_u(s, 1)
    };
    let (sig_r, exp_carry) = round_significand(b, sig, round_bit);
    // `|r| = sig * 2^(k - 127 - c)`, i.e. biased exponent 16383 + k - 64 - c.
    let r_exp = {
        let x = b.ins().iadd_imm_s(k, 16383 - 64);
        let x = b.ins().isub(x, c32);
        b.ins().iadd(x, exp_carry)
    };

    // An argument that is an exact multiple of pi/2 reduces to zero, which has
    // no leading bit to normalise against.
    let mag_zero = {
        let l = b.ins().icmp(IntCC::Equal, mag_lo, z);
        let h = b.ins().icmp(IntCC::Equal, mag_hi, z);
        b.ins().band(l, h)
    };
    let zero64 = b.ins().iconst(types::I64, 0);
    let zero32 = b.ins().iconst(i32t, 0);
    let sig_r = b.ins().select(mag_zero, zero64, sig_r);
    let r_exp = b.ins().select(mag_zero, zero32, r_exp);

    let n = b.ins().select(need, n, zero64);
    let r_sig = b.ins().select(need, sig_r, m);
    let r_exp = b.ins().select(need, r_exp, e);
    let r_sign = {
        let no = b.ins().iconst(types::I8, 0);
        b.ins().select(need, half_b, no)
    };
    (n, r_sig, r_exp, r_sign)
}

/// [`emit_f80_trig`]'s `phase` for `cos`: the quadrant is used as reduced.
pub const TRIG_PHASE_COS: i64 = 0;
/// [`emit_f80_trig`]'s `phase` for `sin`: `cos(x - pi/2)` plus the argument's sign.
pub const TRIG_PHASE_SIN: i64 = 1;

/// Emit `cos(a)` or `sin(a)` for a raw 80-bit value, selected by an `I32` `phase` ([`TRIG_PHASE_COS`]/[`TRIG_PHASE_SIN`]).
///
/// `phase` is a runtime value so one outlined helper serves `FSIN`, `FCOS`, `FSINCOS` and `FPTAN`.
/// The caller owns the x87 out-of-range protocol; this assumes `|a| < 2^63` and returns the indefinite for infinity.
///
/// Payne-Hanek reduction gives the quadrant and `|r| <= pi/4`; a twelve-term Horner evaluation in `u = r^2` in 128-bit
/// fixed point gives `cos(r)` or `sin(r)/r`, sharing one evaluation. `sin` multiplies by the *normalised* `r`,
/// preserving relative accuracy near multiples of `pi/2`.
///
/// Accuracy: faithful to the 64-bit significand (tests bound the error at 1 ulp). Real x87 hardware reduces against
/// a 66-bit `pi` and is less accurate for large arguments, so bit-exact agreement is not attempted.
pub fn emit_f80_trig(
    b: &mut FunctionBuilder,
    am: Value,
    ase: Value,
    phase: Value,
) -> (Value, Value) {
    let cw = b.ins().iconst(types::I32, X87_CW_RESET as i64);
    let (m, se, _) = trig(b, am, ase, phase, cw);
    (m, se)
}

fn trig(
    b: &mut FunctionBuilder,
    am: Value,
    ase: Value,
    phase: Value,
    cw: Value,
) -> (Value, Value, Value) {
    let i128 = types::I128;
    let i32t = types::I32;

    let e = exp_of(b, ase);
    let a_nan = is_nan(b, am, ase);
    let a_inf = is_inf(b, am, ase);
    let a_sign = sign_of(b, ase);

    // Reduce against the same |x|: cos is even; sin's oddness is re-applied at the end.
    let (n, r_sig, r_exp, r_sign) = emit_trig_reduce(b, am, e);

    // cos(n*pi/2 + r) is cos(r), -sin(r), -cos(r), sin(r) for n mod 4 = 0..3; sin is one quadrant back.
    // `n - phase >= -1`, so `n + 1` stays non-negative.
    let nq = {
        let p = b.ins().uextend(types::I64, phase);
        b.ins().isub(n, p)
    };
    let use_sin = {
        let o = b.ins().band_imm_u(nq, 1);
        b.ins().icmp_imm_s(IntCC::NotEqual, o, 0)
    };
    let base_sign = {
        let p = b.ins().iadd_imm_s(nq, 1);
        let s = b.ins().ushr_imm_u(p, 1);
        let s = b.ins().band_imm_u(s, 1);
        b.ins().ireduce(i32t, s)
    };

    // u = r^2 as Q127: right shift by `32765 - 2*r_exp` (>= 1 for |r| < 1; saturates to zero for tiny arguments).
    let rsq = {
        let rs = b.ins().uextend(i128, r_sig);
        b.ins().imul(rs, rs)
    };
    let u = {
        let base = b.ins().iconst(i32t, 32765);
        let twice = b.ins().imul_imm_s(r_exp, 2);
        let sh = b.ins().isub(base, twice);
        let vanishes = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, sh, 128);
        let sh = shift_amt(b, sh);
        let u = b.ins().ushr(rsq, sh);
        let z = zero128(b);
        b.ins().select(vanishes, z, u)
    };

    // Horner over both series: selecting the coefficient per term costs twelve `select`s instead of a second evaluation.
    let coeff = |b: &mut FunctionBuilder, k: usize, use_sin: Value| {
        let c = const_i128(b, COS_COEFFS_Q126[k].0, COS_COEFFS_Q126[k].1);
        let s = const_i128(b, SIN_COEFFS_Q126[k].0, SIN_COEFFS_Q126[k].1);
        b.ins().select(use_sin, s, c)
    };
    let mut p = coeff(b, TRIG_POLY_TERMS - 1, use_sin);
    for k in (0..TRIG_POLY_TERMS - 1).rev() {
        // Q126 * Q127 keeps Q125 in the high half; one shift restores Q126.
        let t = mulhi_su(b, p, u);
        let t = b.ins().ishl_imm_u(t, 1);
        let c = coeff(b, k, use_sin);
        p = b.ins().iadd(t, c);
    }

    // Both series approach one from below. Preserve that direction
    // when a tiny nonzero r makes the correction vanish in Q126.
    let one = const_i128(b, 1 << 62, 0);
    let vanished = b.ins().icmp(IntCC::Equal, p, one);
    let nonzero = b.ins().icmp_imm_s(IntCC::NotEqual, r_sig, 0);
    let tiny = b.ins().band(vanished, nonzero);
    let sticky = b.ins().uextend(i128, tiny);
    let p = b.ins().isub(p, sticky);

    // Keep the polynomial wide through the final multiply. The high half
    // of Q126 times Q127 is Q125, so bit 127 has weight four.
    let (sig, exponent) = normalize_f80(b, r_sig, r_exp);
    let zero = b.ins().iconst(types::I64, 0);
    let factor = join128(b, sig, zero);
    let sin = umulhi128(b, p, factor);
    let sin_exp = b.ins().iadd_imm_s(exponent, BIAS + 2);
    let cos_exp = b.ins().iconst(i32t, BIAS + 1);
    let product = b.ins().select(use_sin, sin, p);
    let exp = b.ins().select(use_sin, sin_exp, cos_exp);

    let sign = {
        let zero32 = b.ins().iconst(i32t, 0);
        let rs = b.ins().uextend(i32t, r_sign);
        let s = b.ins().select(use_sin, rs, zero32);
        let sign = b.ins().bxor(base_sign, s);
        // sin is odd and carries the argument's sign (which also gives `sin(-0) == -0`); cos does not.
        let is_sin_fn = b.ins().icmp_imm_s(IntCC::NotEqual, phase, 0);
        let arg = b.ins().select(is_sin_fn, a_sign, zero32);
        b.ins().bxor(sign, arg)
    };
    let (vm, se, flags) = finish_f80(b, sign, product, exp, cw);
    let exact_zero = b.ins().band_not(use_sin, nonzero);
    let zero_se = b.ins().ishl_imm_u(sign, 15);
    let se = b.ins().select(exact_zero, zero_se, se);
    let vm = b.ins().select(exact_zero, zero, vm);
    let in_range = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, e, BIAS + 63);
    let bad = unsupported(b, am, ase);
    let valid = b.ins().band_not(in_range, bad);
    let no_flags = b.ins().iconst(i32t, 0);
    let flags = b.ins().select(valid, flags, no_flags);

    let (qm, qse) = qnan(b);
    let invalid = b.ins().bor(bad, a_inf);
    let quiet = b.ins().bor_imm_u(am, QUIET_BIT);
    let m = b.ins().select(a_nan, quiet, vm);
    let se = b.ins().select(a_nan, ase, se);
    let m = b.ins().select(invalid, qm, m);
    let se = b.ins().select(invalid, qse, se);
    (m, se, flags)
}

/// Below 2^-33, nearest sine and cosine are x and 1. The quotient
/// loses the positive magnitude correction |x|^3/3, smaller than half
/// an ulp but visible when rounding away from zero.
pub(super) fn adjust_tiny_tangent(
    b: &mut FunctionBuilder,
    input_se: Value,
    cw: Value,
    mant: Value,
    se: Value,
    flags: Value,
) -> (Value, Value, Value) {
    let exp = exp_of(b, input_se);
    let tiny = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, exp, BIAS - 33);
    let result_exp = exp_of(b, se);
    let finite = b.ins().icmp_imm_s(IntCC::NotEqual, result_exp, EXP_MAX);
    let nonzero = b.ins().icmp_imm_s(IntCC::NotEqual, mant, 0);
    let valid = b.ins().band(finite, nonzero);
    let tiny = b.ins().band(tiny, valid);
    let rc = round::mode(b, cw);
    let sign = sign_of(b, se);
    let away = round::away_from_zero(b, rc, sign);
    let inc = b.ins().band(tiny, away);
    let one = b.ins().iconst(types::I64, 1);
    let (next, carry) = round_significand(b, mant, one);
    let next_exp = b.ins().iadd(result_exp, carry);
    // Crossing from the largest subnormal sets the explicit integer bit.
    let normal = b.ins().ushr_imm_u(next, 63);
    let minimum = b.ins().ireduce(types::I32, normal);
    let next_exp = b.ins().umax(next_exp, minimum);
    let next_se = compose_se(b, sign, next_exp);
    let m = b.ins().select(inc, next, mant);
    let se = b.ins().select(inc, next_se, se);
    let c1 = round::flag(b, inc, round::C1);
    (m, se, b.ins().bor(flags, c1))
}

/// `floor(ln(2) * 2^128)`, rounded to nearest, as `(high, low)` halves.
const LN2_Q128: (u64, u64) = (0xB172_17F7_D1CF_79AB, 0xC9E3_B398_03F2_F6AF);

/// `2 / ln(2)` in Q126: turns `atanh` into `log2` (`log2(m) = (2/ln 2) * atanh((m-1)/(m+1))`).
const TWO_OVER_LN2_Q126: (u64, u64) = (0xB8AA_3B29_5C17_F0BB, 0xBE87_FED0_691D_3E89);

/// `floor(sqrt(2) * 2^63)`: a significand above it is halved, keeping `m` in `[sqrt(1/2), sqrt(2)]`.
const SQRT2_SIG: u64 = 0xB504_F333_F9DE_6484;

/// `atanh(s)/s` in `v = s^2`: `1 / (2k+1)`, Q126. Twenty terms leave error below 2^-100 for `|s| <= 3 - 2*sqrt(2)`.
const ATANH_COEFFS_Q126: [(u64, u64); 20] = [
    (0x4000_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x1555_5555_5555_5555, 0x5555_5555_5555_5555),
    (0x0CCC_CCCC_CCCC_CCCC, 0xCCCC_CCCC_CCCC_CCCD),
    (0x0924_9249_2492_4924, 0x9249_2492_4924_9249),
    (0x071C_71C7_1C71_C71C, 0x71C7_1C71_C71C_71C7),
    (0x05D1_745D_1745_D174, 0x5D17_45D1_745D_1746),
    (0x04EC_4EC4_EC4E_C4EC, 0x4EC4_EC4E_C4EC_4EC5),
    (0x0444_4444_4444_4444, 0x4444_4444_4444_4444),
    (0x03C3_C3C3_C3C3_C3C3, 0xC3C3_C3C3_C3C3_C3C4),
    (0x035E_50D7_9435_E50D, 0x7943_5E50_D794_35E5),
    (0x030C_30C3_0C30_C30C, 0x30C3_0C30_C30C_30C3),
    (0x02C8_590B_2164_2C85, 0x90B2_1642_C859_0B21),
    (0x028F_5C28_F5C2_8F5C, 0x28F5_C28F_5C28_F5C3),
    (0x025E_D097_B425_ED09, 0x7B42_5ED0_97B4_25ED),
    (0x0234_F72C_234F_72C2, 0x34F7_2C23_4F72_C235),
    (0x0210_8421_0842_1084, 0x2108_4210_8421_0842),
    (0x01F0_7C1F_07C1_F07C, 0x1F07_C1F0_7C1F_07C2),
    (0x01D4_1D41_D41D_41D4, 0x1D41_D41D_41D4_1D42),
    (0x01BA_CF91_4C1B_ACF9, 0x14C1_BACF_914C_1BAD),
    (0x01A4_1A41_A41A_41A4, 0x1A41_A41A_41A4_1A42),
];

/// `expm1(t)/t`: `1 / (k+1)!`, Q126. Twenty-seven terms leave error below 2^-100 for `|t| <= ln 2`.
const EXPM1_COEFFS_Q126: [(u64, u64); 27] = [
    (0x4000_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x2000_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x0AAA_AAAA_AAAA_AAAA, 0xAAAA_AAAA_AAAA_AAAB),
    (0x02AA_AAAA_AAAA_AAAA, 0xAAAA_AAAA_AAAA_AAAB),
    (0x0088_8888_8888_8888, 0x8888_8888_8888_8889),
    (0x0016_C16C_16C1_6C16, 0xC16C_16C1_6C16_C16C),
    (0x0003_4034_0340_3403, 0x4034_0340_3403_4034),
    (0x0000_6806_8068_0680, 0x6806_8068_0680_6807),
    (0x0000_0B8E_F1D2_AB63, 0x99C7_D560_E447_2801),
    (0x0000_0127_E4FB_7789, 0xF5C7_2EF0_16D3_EA66),
    (0x0000_001A_E645_67F5, 0x44E3_8FE7_47E4_B838),
    (0x0000_0002_3DDB_1DFF, 0x1B12_F6A8_9B53_0F5A),
    (0x0000_0000_2C24_8C27, 0x50DA_12F9_4706_63A4),
    (0x0000_0000_0327_2E95, 0x180F_93A4_175B_E28C),
    (0x0000_0000_0035_CFE7, 0xCE67_703E_23B0_CAD6),
    (0x0000_0000_0003_5CFE, 0x7CE6_7703_E23B_0CAD),
    (0x0000_0000_0000_32A5, 0x8EE0_615A_94D6_4C0A),
    (0x0000_0000_0000_02D0, 0x4F0C_772F_B2EF_7601),
    (0x0000_0000_0000_0025, 0xE936_8D02_82AE_4994),
    (0x0000_0000_0000_0001, 0xE542_BA40_2022_507B),
    (0x0000_0000_0000_0000, 0x171B_8EF6_DCF5_718C),
    (0x0000_0000_0000_0000, 0x010C_E396_DB7F_8529),
    (0x0000_0000_0000_0000, 0x000B_B0DA_098B_1C0D),
    (0x0000_0000_0000_0000, 0x0000_7CB3_C065_CBD6),
    (0x0000_0000_0000_0000, 0x0000_04FC_F337_4598),
    (0x0000_0000_0000_0000, 0x0000_0031_1D0B_F8D5),
    (0x0000_0000_0000_0000, 0x0000_0001_D1AB_1C2E),
];

/// Fixed-point position of `log2(x)` when `x` has a nonzero binary exponent: 15 integer bits cover every exponent.
const LOG2_INT_FRAC_BITS: i64 = 110;

/// Normalise a raw significand and biased exponent (denormals and unnormals included) to an integer bit at 63,
/// returning `(significand, unbiased exponent)`. The significand must be nonzero.
fn normalize_f80(b: &mut FunctionBuilder, m: Value, e: Value) -> (Value, Value) {
    let lz = b.ins().clz(m);
    let sig = b.ins().ishl(m, lz);
    // A denormal's exponent field is 0 but its scale is that of 1.
    let is_denormal = b.ins().icmp_imm_s(IntCC::Equal, e, 0);
    let one = b.ins().iconst(types::I32, 1);
    let e = b.ins().select(is_denormal, one, e);
    let lz = b.ins().ireduce(types::I32, lz);
    let e = b.ins().isub(e, lz);
    (sig, b.ins().iadd_imm_s(e, -BIAS))
}

/// `x >> amount` for an `I128`, zero once `amount >= 128` (Cranelift masks the shift amount).
fn ushr128_saturating(b: &mut FunctionBuilder, x: Value, amount: Value) -> Value {
    let vanishes = b
        .ins()
        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, amount, 128);
    let sh = shift_amt(b, amount);
    let shifted = b.ins().ushr(x, sh);
    let z = zero128(b);
    b.ins().select(vanishes, z, shifted)
}

/// `floor(n * 2^128 / d)` for `n < d < 2^127`, by restoring division; the fraction a 128-bit quotient can hold.
fn ufrac128(b: &mut FunctionBuilder, n: Value, d: Value) -> Value {
    let i128 = types::I128;
    let loop_b = b.create_block();
    b.append_block_param(loop_b, types::I64);
    b.append_block_param(loop_b, i128);
    b.append_block_param(loop_b, i128);
    let exit = b.create_block();
    b.append_block_param(exit, i128);

    let k0 = b.ins().iconst(types::I64, 0);
    let q0 = zero128(b);
    b.ins().jump(loop_b, &[k0.into(), q0.into(), n.into()]);

    b.switch_to_block(loop_b);
    let k = b.block_params(loop_b)[0];
    let q = b.block_params(loop_b)[1];
    let r = b.block_params(loop_b)[2];
    let r = b.ins().ishl_imm_u(r, 1);
    let ge = b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, r, d);
    let r_sub = b.ins().isub(r, d);
    let r = b.ins().select(ge, r_sub, r);
    let q = b.ins().ishl_imm_u(q, 1);
    let bit = b.ins().uextend(i128, ge);
    let q = b.ins().bor(q, bit);
    let k = b.ins().iadd_imm_s(k, 1);
    let more = b.ins().icmp_imm_s(IntCC::NotEqual, k, 128);
    b.ins().brif(
        more,
        loop_b,
        &[k.into(), q.into(), r.into()],
        exit,
        &[q.into()],
    );

    b.switch_to_block(exit);
    b.seal_block(loop_b);
    b.seal_block(exit);
    b.block_params(exit)[0]
}

/// Round a fixed-point product once, including results in the subnormal
/// range. The supplied biased exponent assumes bit 127 is set.
fn finish_f80(
    b: &mut FunctionBuilder,
    sign: Value,
    product: Value,
    exp: Value,
    cw: Value,
) -> (Value, Value, Value) {
    let lz = clz128(b, product);
    let shift = shift_amt(b, lz);
    let normalized = b.ins().ishl(product, shift);
    let lz = b.ins().ireduce(types::I32, lz);
    let wide = round::Wide {
        sign,
        exp: b.ins().isub(exp, lz),
        mant: hi64(b, normalized),
        tail: lo64(b, normalized),
    };
    // Transcendentals always use the full significand, regardless of PC.
    let cw = b.ins().bor_imm_u(cw, round::PC_MASK);
    let flags = b.ins().iconst(types::I32, 0);
    let exit = arithmetic::result_block(b);
    wide.pack(b, cw, exit, flags);
    arithmetic::finish(b, exit)
}

/// `num / den` as `(fraction, k)`, meaning `fraction * 2^(-128 - k)` with the fraction in `[1/2, 1)`.
/// Keeping the quotient normalised preserves the relative accuracy of a small one. `den` is in `[1, 2^127)`,
/// and a zero `num` gives a zero fraction.
fn normalized_ratio(b: &mut FunctionBuilder, num: Value, den: Value) -> (Value, Value) {
    let num_zero = {
        let z = zero128(b);
        b.ins().icmp(IntCC::Equal, num, z)
    };
    let k = {
        let ln = clz128(b, num);
        let ld = clz128(b, den);
        let k = b.ins().isub(ln, ld);
        let k0 = b.ins().iconst(types::I64, 0);
        b.ins().select(num_zero, k0, k)
    };
    let shifted = {
        let sh = shift_amt(b, k);
        b.ins().ishl(num, sh)
    };
    let overshoot = b
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, shifted, den);
    let num_n = {
        let halved = b.ins().ushr_imm_u(shifted, 1);
        b.ins().select(overshoot, halved, shifted)
    };
    let k = {
        let back = b.ins().uextend(types::I64, overshoot);
        b.ins().isub(k, back)
    };
    (ufrac128(b, num_n, den), k)
}

/// `1.0` in Q125, the format of a logarithm's reduced argument.
const ONE_Q125_HI: u64 = 1 << 61;

/// Reduce `sig * 2^(e - 127)`, with bit 127 of `sig` set, to `m * 2^e` with `m` in `[sqrt(1/2), sqrt(2)]`.
/// Returns `(m, e)` with `m` in Q125.
fn emit_log2_reduce(b: &mut FunctionBuilder, sig: Value, e: Value) -> (Value, Value) {
    let top = hi64(b, sig);
    let halve = b
        .ins()
        .icmp_imm_u(IntCC::UnsignedGreaterThan, top, SQRT2_SIG as i64);
    let step = b.ins().uextend(types::I32, halve);
    let e = b.ins().iadd(e, step);
    let kept = b.ins().ushr_imm_u(sig, 2);
    let halved = b.ins().ushr_imm_u(sig, 3);
    (b.ins().select(halve, halved, kept), e)
}

/// `|m - 1|` in Q125, and whether `m < 1`.
fn distance_from_one(b: &mut FunctionBuilder, m: Value) -> (Value, Value) {
    let one = const_i128(b, ONE_Q125_HI, 0);
    let below = b.ins().icmp(IntCC::UnsignedLessThan, m, one);
    let down = b.ins().isub(one, m);
    let up = b.ins().isub(m, one);
    (b.ins().select(below, down, up), below)
}

/// `|log2(x)|` as `magnitude * 2^scale`. The magnitude is zero only for `x == 1`.
struct Log2 {
    magnitude: Value,
    scale: Value,
    negative: Value,
}

/// `log2(x)` for a finite `x > 0`.
fn emit_log2_fixed(b: &mut FunctionBuilder, xm: Value, xe: Value) -> Log2 {
    let (sig, e) = normalize_f80(b, xm, xe);
    let zero = b.ins().iconst(types::I64, 0);
    let wide = join128(b, sig, zero);
    let (m, e) = emit_log2_reduce(b, wide, e);
    let (num, below_one) = distance_from_one(b, m);
    emit_log2_sum(b, m, num, zero, below_one, e)
}

/// `log2(1 + x)` for a finite `x > -1`. Near zero, `x` itself is the distance
/// from one, so its bits never pass through the sum.
fn emit_log2p1_fixed(b: &mut FunctionBuilder, xm: Value, xe: Value, x_neg: Value) -> Log2 {
    let (sig, xe) = normalize_f80(b, xm, xe);
    let sig = b.ins().uextend(types::I128, sig);
    let x_q125 = b.ins().ishl_imm_u(sig, 125 - 63);

    // 1 + x, scaled down by the exponent of an x above one.
    let zero = b.ins().iconst(types::I32, 0);
    let scale = b.ins().smax(xe, zero);
    let sum = {
        let one = const_i128(b, ONE_Q125_HI, 0);
        let one = ushr128_saturating(b, one, scale);
        let down = b.ins().isub(scale, xe);
        let x = ushr128_saturating(b, x_q125, down);
        let less = b.ins().isub(one, x);
        let more = b.ins().iadd(one, x);
        b.ins().select(x_neg, less, more)
    };
    let lz = clz128(b, sum);
    let shift = shift_amt(b, lz);
    let sum = b.ins().ishl(sum, shift);
    let lz = b.ins().ireduce(types::I32, lz);
    let e = b.ins().iadd_imm_s(scale, 127 - 125);
    let e = b.ins().isub(e, lz);
    let (m, e) = emit_log2_reduce(b, sum, e);

    let (num, below_one) = distance_from_one(b, m);
    let near = b.ins().icmp_imm_s(IntCC::Equal, e, 0);
    let num = b.ins().select(near, x_q125, num);
    let below_one = b.ins().select(near, x_neg, below_one);
    let num_scale = b.ins().ineg(xe);
    let num_scale = b.ins().select(near, num_scale, zero);
    let num_scale = b.ins().sextend(types::I64, num_scale);
    emit_log2_sum(b, m, num, num_scale, below_one, e)
}

/// `e + log2(m)` for `m` in `[sqrt(1/2), sqrt(2)]` and `|m - 1| = num * 2^-num_scale`, both in Q125.
///
/// `log2(m) = (2/ln 2) * atanh(s)` with `s = (m-1)/(m+1)`, `|s| <= 3 - 2*sqrt(2)`; `s` is kept normalised so an
/// argument near 1 loses no relative accuracy.
fn emit_log2_sum(
    b: &mut FunctionBuilder,
    m: Value,
    num: Value,
    num_scale: Value,
    below_one: Value,
    e: Value,
) -> Log2 {
    let i128 = types::I128;
    let i32t = types::I32;
    let one = const_i128(b, ONE_Q125_HI, 0);
    let den = b.ins().iadd(m, one);
    // s = sn * 2^-k; `|s| < 1/4` makes k >= 1.
    let (sn, k) = normalized_ratio(b, num, den);
    let k = b.ins().iadd(k, num_scale);

    // v = s^2 as Q128.
    let v = {
        let sq = umulhi128(b, sn, sn);
        let twice_k = b.ins().imul_imm_s(k, 2);
        ushr128_saturating(b, sq, twice_k)
    };
    let mut p = const_i128(b, ATANH_COEFFS_Q126[19].0, ATANH_COEFFS_Q126[19].1);
    for &(hi, lo) in ATANH_COEFFS_Q126[..19].iter().rev() {
        let t = umulhi128(b, p, v);
        let c = const_i128(b, hi, lo);
        p = b.ins().iadd(t, c);
    }
    // |log2(m)| * 2^k as Q124: Q128 * Q126 -> Q126, then * Q126 -> Q124.
    let lm = {
        let atanh = umulhi128(b, sn, p);
        let k_const = const_i128(b, TWO_OVER_LN2_Q126.0, TWO_OVER_LN2_Q126.1);
        umulhi128(b, atanh, k_const)
    };

    let e_zero = b.ins().icmp_imm_s(IntCC::Equal, e, 0);
    // e == 0: the value is lm * 2^(-124 - k).
    let near_scale = {
        let k32 = b.ins().ireduce(i32t, k);
        let base = b.ins().iconst(i32t, -124);
        b.ins().isub(base, k32)
    };
    // e != 0: |log2 x| >= 1/2, so a fixed point with 15 integer bits keeps full precision.
    let (far_mag, far_neg) = {
        let ew = b.ins().sextend(types::I64, e);
        let ew = b.ins().sextend(i128, ew);
        let int_part = b.ins().ishl_imm_u(ew, LOG2_INT_FRAC_BITS);
        let align = b.ins().iadd_imm_s(k, 124 - LOG2_INT_FRAC_BITS);
        let frac = ushr128_saturating(b, lm, align);
        let minus = b.ins().isub(int_part, frac);
        let plus = b.ins().iadd(int_part, frac);
        let fixed = b.ins().select(below_one, minus, plus);
        let z = zero128(b);
        let neg = b.ins().icmp(IntCC::SignedLessThan, fixed, z);
        let negated = b.ins().ineg(fixed);
        (b.ins().select(neg, negated, fixed), neg)
    };
    let far_scale = b.ins().iconst(i32t, -LOG2_INT_FRAC_BITS);

    Log2 {
        magnitude: b.ins().select(e_zero, lm, far_mag),
        scale: b.ins().select(e_zero, near_scale, far_scale),
        negative: b.ins().select(e_zero, below_one, far_neg),
    }
}

/// Emit `y * log2(x)` (`FYL2X`, with `x` in `ST(0)` and `y` in `ST(1)`) for raw 80-bit values.
///
/// `log2(x)` is formed in 128-bit fixed point by [`emit_log2_fixed`] and multiplied by `y` with one rounding.
/// Accuracy: faithful to the 64-bit significand, not correctly rounded.
/// Invalid operations (`x < 0`, `0 * inf`, `inf * 0`) give the QNaN indefinite. NaNs propagate.
pub fn emit_f80_yl2x(
    b: &mut FunctionBuilder,
    xm: Value,
    xse: Value,
    ym: Value,
    yse: Value,
) -> (Value, Value) {
    let cw = b.ins().iconst(types::I32, X87_CW_RESET as i64);
    let (m, se, _) = yl2x(b, xm, xse, ym, yse, cw);
    (m, se)
}

fn yl2x(
    b: &mut FunctionBuilder,
    xm: Value,
    xse: Value,
    ym: Value,
    yse: Value,
    cw: Value,
) -> (Value, Value, Value) {
    let xe = exp_of(b, xse);
    let zero = is_zero(b, xm, xse);
    let not_zero = b.ins().bxor_imm_u(zero, 1);
    let one = {
        let m1 = b.ins().icmp_imm_u(IntCC::Equal, xm, INT_BIT);
        let e1 = b.ins().icmp_imm_s(IntCC::Equal, xse, BIAS);
        b.ins().band(m1, e1)
    };
    let below_one = {
        let e_low = b.ins().icmp_imm_s(IntCC::SignedLessThan, xse, BIAS);
        b.ins().band(e_low, not_zero)
    };
    let negative = {
        let sign = sign_of(b, xse);
        let neg = b.ins().icmp_imm_s(IntCC::NotEqual, sign, 0);
        b.ins().band(neg, not_zero)
    };
    let argument = LogArgument {
        zero,
        one,
        below_one,
        negative,
    };
    let log = emit_log2_fixed(b, xm, xe);
    y_times_log2(b, (xm, xse), (ym, yse), argument, log, cw)
}

/// Emit `y * log2(x + 1)` (`FYL2XP1`, with `x` in `ST(0)` and `y` in `ST(1)`) for raw 80-bit values.
///
/// Faithful for tiny `x`, where forming `x + 1` would lose it. The x87 result is undefined unless
/// `|x| <= 1 - sqrt(1/2)`; elsewhere this is [`emit_f80_yl2x`] of the exact `x + 1`.
pub fn emit_f80_yl2xp1(
    b: &mut FunctionBuilder,
    xm: Value,
    xse: Value,
    ym: Value,
    yse: Value,
) -> (Value, Value) {
    let cw = b.ins().iconst(types::I32, X87_CW_RESET as i64);
    let (m, se, _) = yl2xp1(b, xm, xse, ym, yse, cw);
    (m, se)
}

fn yl2xp1(
    b: &mut FunctionBuilder,
    xm: Value,
    xse: Value,
    ym: Value,
    yse: Value,
    cw: Value,
) -> (Value, Value, Value) {
    let xe = exp_of(b, xse);
    let sign = sign_of(b, xse);
    let below_one = b.ins().icmp_imm_s(IntCC::NotEqual, sign, 0);
    let minus_one = {
        let m1 = b.ins().icmp_imm_u(IntCC::Equal, xm, INT_BIT);
        let e1 = b.ins().icmp_imm_s(IntCC::Equal, xse, BIAS | SIGN_BIT);
        b.ins().band(m1, e1)
    };
    let negative = {
        let large = b
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, xe, BIAS);
        let below = b.ins().band(below_one, large);
        b.ins().band_not(below, minus_one)
    };
    let argument = LogArgument {
        zero: minus_one,
        one: is_zero(b, xm, xse),
        below_one,
        negative,
    };
    let log = emit_log2p1_fixed(b, xm, xe, below_one);
    y_times_log2(b, (xm, xse), (ym, yse), argument, log, cw)
}

/// Where the argument of a logarithm falls among the special cases of the x87 tables.
struct LogArgument {
    zero: Value,
    one: Value,
    /// Meaningful for a nonnegative argument. Negative zero in `FYL2XP1` counts, for the sign of its result.
    below_one: Value,
    negative: Value,
}

/// `y * log`, and the special cases `FYL2X` and `FYL2XP1` share. `x` is the raw operand behind `argument`.
fn y_times_log2(
    b: &mut FunctionBuilder,
    (xm, xse): (Value, Value),
    (ym, yse): (Value, Value),
    argument: LogArgument,
    log: Log2,
    cw: Value,
) -> (Value, Value, Value) {
    let i32t = types::I32;
    let LogArgument {
        zero: x_zero,
        one: x_one,
        below_one: x_below_one,
        negative: x_neg,
    } = argument;
    let Log2 {
        magnitude: mag,
        scale,
        negative: l_neg,
    } = log;
    let ye = exp_of(b, yse);
    let y_sign = sign_of(b, yse);
    let x_nan = is_nan(b, xm, xse);
    let x_inf = is_inf(b, xm, xse);
    let y_inf = is_inf(b, ym, yse);
    let y_zero = is_zero(b, ym, yse);

    let l_lz = clz128(b, mag);
    let l_norm = {
        let sh = shift_amt(b, l_lz);
        b.ins().ishl(mag, sh)
    };
    // Unbiased exponent of log2(x) with its significand normalised to [1, 2).
    let l_exp = {
        let lz = b.ins().ireduce(i32t, l_lz);
        let e = b.ins().iadd_imm_s(scale, 127);
        b.ins().isub(e, lz)
    };
    let (y_sig, y_exp) = normalize_f80(b, ym, ye);
    // Significand product in [1, 4) is r / 2^126.
    let r = {
        let wide = b.ins().uextend(types::I128, y_sig);
        let wide = b.ins().ishl_imm_u(wide, 64);
        umulhi128(b, l_norm, wide)
    };
    let exp = b.ins().iadd(l_exp, y_exp);
    let exp = b.ins().iadd_imm_s(exp, BIAS + 1);
    let l_neg = b.ins().uextend(i32t, l_neg);
    let sign = b.ins().bxor(l_neg, y_sign);
    let (mut m, mut se, flags) = finish_f80(b, sign, r, exp, cw);

    let mut pick = |b: &mut FunctionBuilder, cond: Value, (vm, vse): (Value, Value)| {
        m = b.ins().select(cond, vm, m);
        se = b.ins().select(cond, vse, se);
    };
    // An argument below one flips the sign of y's zero or infinity.
    let flipped = {
        let f = b.ins().uextend(i32t, x_below_one);
        b.ins().bxor(y_sign, f)
    };
    let not_y_sign = b.ins().bxor_imm_u(y_sign, 1);
    let x_finite_pos = {
        let special = b.ins().bor(x_inf, x_nan);
        let special = b.ins().bor(special, x_zero);
        let special = b.ins().bor(special, x_neg);
        b.ins().bxor_imm_u(special, 1)
    };

    let vanishes = b.ins().bor(x_one, y_zero);
    let vanishes = b.ins().band(x_finite_pos, vanishes);
    let v = signed_zero(b, flipped);
    pick(b, vanishes, v);
    let finite_y_inf = b.ins().band(x_finite_pos, y_inf);
    let v = inf(b, flipped);
    pick(b, finite_y_inf, v);
    let x_pos_inf = b.ins().band_not(x_inf, x_neg);
    let v = inf(b, y_sign);
    pick(b, x_pos_inf, v);
    let v = inf(b, not_y_sign);
    pick(b, x_zero, v);

    let invalid = {
        let one_inf = b.ins().band(x_one, y_inf);
        let inf_zero = b.ins().band(x_pos_inf, y_zero);
        let zero_zero = b.ins().band(x_zero, y_zero);
        let any = b.ins().bor(one_inf, inf_zero);
        let any = b.ins().bor(any, zero_zero);
        b.ins().bor(any, x_neg)
    };
    let v = qnan(b);
    pick(b, invalid, v);
    let (nan, payload, sign_exp) = arithmetic::propagate_nan(b, xm, xse, ym, yse);
    pick(b, nan, (payload, sign_exp));
    let bad_x = unsupported(b, xm, xse);
    let bad_y = unsupported(b, ym, yse);
    let bad = b.ins().bor(bad_x, bad_y);
    pick(b, bad, v);
    // Discard flags of the fixed-point expression for special results.
    let ordinary = b.ins().band_not(x_finite_pos, x_one);
    let ordinary = b.ins().band_not(ordinary, y_zero);
    let ordinary = b.ins().band_not(ordinary, y_inf);
    let dx = denormal(b, xm, xse);
    let dy = denormal(b, ym, yse);
    let sub = b.ins().bor(dx, dy);
    let de = round::flag(b, sub, round::DENORMAL);
    let flags = b.ins().bor(flags, de);
    let none = b.ins().iconst(types::I32, 0);
    let flags = b.ins().select(ordinary, flags, none);
    let pole = b.ins().band_not(x_zero, y_inf);
    let ze = b.ins().iconst(types::I32, round::DIV_ZERO);
    let flags = b.ins().select(pole, ze, flags);
    let ie = b.ins().iconst(types::I32, round::INVALID);
    let flags = b.ins().select(invalid, ie, flags);
    let sx = signaling(b, xm, xse);
    let sy = signaling(b, ym, yse);
    let snan = b.ins().bor(sx, sy);
    let nan_flags = round::flag(b, snan, round::INVALID);
    let flags = b.ins().select(nan, nan_flags, flags);
    let flags = b.ins().select(bad, ie, flags);
    (m, se, flags)
}

/// Emit `2^x - 1` (`F2XM1`) for a raw 80-bit value.
///
/// With `t = x * ln 2` in 128-bit fixed point, `2^x - 1 = t * (expm1(t)/t)`, the series positive and in
/// `[0.72, 1.45]`, so small `x` keep their relative accuracy. Accuracy: faithful, not correctly rounded.
/// The result is undefined outside `[-1, 1]` on x87; this gives the QNaN indefinite there.
/// `-inf` gives `-1` and `+inf` gives `+inf`.
pub fn emit_f80_2xm1(b: &mut FunctionBuilder, am: Value, ase: Value) -> (Value, Value) {
    let cw = b.ins().iconst(types::I32, X87_CW_RESET as i64);
    let (m, se, _) = exp2m1(b, am, ase, cw);
    (m, se)
}

fn exp2m1(b: &mut FunctionBuilder, am: Value, ase: Value, cw: Value) -> (Value, Value, Value) {
    let i128 = types::I128;
    let i32t = types::I32;
    let e = exp_of(b, ase);
    let sign = sign_of(b, ase);
    let a_nan = is_nan(b, am, ase);
    let a_inf = is_inf(b, am, ase);
    let a_zero = is_zero(b, am, ase);

    let (sig, x_exp) = normalize_f80(b, am, e);
    // `|x| <= 1`, and so `x_exp <= 0` on the path that is kept.
    let in_range = {
        let below = b.ins().icmp_imm_s(IntCC::SignedLessThan, e, BIAS);
        let at_bias = b.ins().icmp_imm_s(IntCC::Equal, e, BIAS);
        let exact_one = b.ins().icmp_imm_u(IntCC::Equal, am, INT_BIT);
        let one = b.ins().band(at_bias, exact_one);
        b.ins().bor(below, one)
    };

    // t = T / 2^127 * 2^x_exp with T in [ln 2, 2 ln 2) * 2^127.
    let t_sig = {
        let wide = b.ins().uextend(i128, sig);
        let wide = b.ins().ishl_imm_u(wide, 64);
        let ln2 = const_i128(b, LN2_Q128.0, LN2_Q128.1);
        umulhi128(b, wide, ln2)
    };
    let t_fixed = {
        let right = b.ins().ineg(x_exp);
        let right = b.ins().sextend(types::I64, right);
        let magnitude = ushr128_saturating(b, t_sig, right);
        let negated = b.ins().ineg(magnitude);
        let negative = b.ins().icmp_imm_s(IntCC::NotEqual, sign, 0);
        b.ins().select(negative, negated, magnitude)
    };
    let last = EXPM1_COEFFS_Q126.len() - 1;
    let mut p = const_i128(b, EXPM1_COEFFS_Q126[last].0, EXPM1_COEFFS_Q126[last].1);
    for &(hi, lo) in EXPM1_COEFFS_Q126[..last].iter().rev() {
        // Q127 * Q126 keeps Q125 in the high half; one shift restores Q126.
        let t = mulhi_su(b, t_fixed, p);
        let t = b.ins().ishl_imm_u(t, 1);
        let c = const_i128(b, hi, lo);
        p = b.ins().iadd(t, c);
    }
    let s_lz = clz128(b, p);
    let s_norm = {
        let sh = shift_amt(b, s_lz);
        b.ins().ishl(p, sh)
    };
    let r = umulhi128(b, t_sig, s_norm);
    let s_lz = b.ins().ireduce(i32t, s_lz);
    let exp = b.ins().iadd_imm_s(x_exp, BIAS + 2);
    let exp = b.ins().isub(exp, s_lz);
    let (mut m, mut se, flags) = finish_f80(b, sign, r, exp, cw);

    let mut pick = |b: &mut FunctionBuilder, cond: Value, (vm, vse): (Value, Value)| {
        m = b.ins().select(cond, vm, m);
        se = b.ins().select(cond, vse, se);
    };
    let out_of_range = b.ins().bxor_imm_u(in_range, 1);
    let v = qnan(b);
    pick(b, out_of_range, v);
    let v = signed_zero(b, sign);
    pick(b, a_zero, v);
    let minus_one = {
        let m1 = b.ins().iconst(types::I64, INT_BIT);
        let e1 = b.ins().iconst(i32t, BIAS);
        let s1 = b.ins().iconst(i32t, 1);
        (m1, compose_se(b, s1, e1))
    };
    let neg = b.ins().icmp_imm_s(IntCC::NotEqual, sign, 0);
    let neg_inf = b.ins().band(a_inf, neg);
    pick(b, neg_inf, minus_one);
    let pos_inf = b.ins().band_not(a_inf, neg);
    let v = inf(b, sign);
    pick(b, pos_inf, v);
    let quiet = b.ins().bor_imm_u(am, QUIET_BIT);
    pick(b, a_nan, (quiet, ase));
    let bad = unsupported(b, am, ase);
    let v = qnan(b);
    pick(b, bad, v);
    // Both endpoints are exact even under directed rounding.
    let endpoint = b.ins().icmp_imm_s(IntCC::Equal, e, BIAS);
    let endpoint = b.ins().band(endpoint, in_range);
    let end_exp = b.ins().iconst(i32t, BIAS);
    let end_exp = b.ins().isub(end_exp, sign);
    let end_se = compose_se(b, sign, end_exp);
    pick(b, endpoint, (am, end_se));
    let sub = denormal(b, am, ase);
    let de = round::flag(b, sub, round::DENORMAL);
    let flags = b.ins().bor(flags, de);
    let nonzero = b.ins().band_not(in_range, a_zero);
    let ordinary = b.ins().band_not(nonzero, endpoint);
    let none = b.ins().iconst(i32t, 0);
    let flags = b.ins().select(ordinary, flags, none);
    let snan = signaling(b, am, ase);
    let invalid = b.ins().bor(bad, snan);
    let ie = b.ins().iconst(i32t, round::INVALID);
    let flags = b.ins().select(invalid, ie, flags);
    (m, se, flags)
}

/// One 80-bit softfloat kernel, emitted **once** into a shared helper and `call`ed from every x87 site.
/// Inline and outlined emission share [`F80Kernel::emit`].
/// `Sub` is its own kernel (the flip is one `bxor`, not worth a second call); `FSUBR`/`FDIVR` swap arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum F80Kernel {
    Add,
    Sub,
    Mul,
    Div,
    Sqrt,
    /// Sine or cosine selected by a third `phase` argument, on `|x| < 2^63` (see [`emit_f80_trig`]).
    Trig,
    /// Ordered compare, returning the `(unordered, equal, less_than)` triple.
    Cmp,
    /// `y * log2(x)`, `x` first (see [`emit_f80_yl2x`]).
    Yl2x,
    /// `2^x - 1` (see [`emit_f80_2xm1`]).
    Exp2m1,
    /// `y * log2(x + 1)`, `x` first (see [`emit_f80_yl2xp1`]).
    Yl2xp1,
    /// The angle of the point `(x, y)`, `x` first (see [`emit_f80_atan2`]).
    Atan2,
    /// The truncating partial remainder of `FPREM`, dividend first. Its status carries every condition code.
    Prem,
    /// The rounding partial remainder of `FPREM1`, otherwise as [`Prem`](Self::Prem).
    Prem1,
    /// `x * 2^trunc(y)`, `x` first.
    Scale,
}

pub const F80_KERNELS: [F80Kernel; 14] = [
    F80Kernel::Add,
    F80Kernel::Sub,
    F80Kernel::Mul,
    F80Kernel::Div,
    F80Kernel::Sqrt,
    F80Kernel::Trig,
    F80Kernel::Cmp,
    F80Kernel::Yl2x,
    F80Kernel::Exp2m1,
    F80Kernel::Yl2xp1,
    F80Kernel::Atan2,
    F80Kernel::Prem,
    F80Kernel::Prem1,
    F80Kernel::Scale,
];

/// Emit the angle of the point `(x, y)` (`FPATAN`, with `x` in `ST(0)` and `y` in `ST(1)`) for raw 80-bit values,
/// in `[-pi, pi]` with the sign of `y`. Accuracy: faithful, not correctly rounded.
pub fn emit_f80_atan2(
    b: &mut FunctionBuilder,
    xm: Value,
    xse: Value,
    ym: Value,
    yse: Value,
) -> (Value, Value) {
    let cw = b.ins().iconst(types::I32, X87_CW_RESET as i64);
    let (m, se, _) = atan::atan2(b, &[xm, xse, ym, yse, cw]);
    (m, se)
}

impl F80Kernel {
    /// Helper symbol; stable and namespaced so AOT regions linked together share one copy.
    pub fn symbol(self) -> &'static str {
        match self {
            F80Kernel::Add => "__microlift_f80_add_cw",
            F80Kernel::Sub => "__microlift_f80_sub_cw",
            F80Kernel::Mul => "__microlift_f80_mul_cw",
            F80Kernel::Div => "__microlift_f80_div_cw",
            F80Kernel::Sqrt => "__microlift_f80_sqrt_cw",
            F80Kernel::Trig => "__microlift_f80_trig_cw",
            F80Kernel::Cmp => "__microlift_f80_cmp",
            F80Kernel::Yl2x => "__microlift_f80_yl2x_cw",
            F80Kernel::Exp2m1 => "__microlift_f80_2xm1_cw",
            F80Kernel::Yl2xp1 => "__microlift_f80_yl2xp1_cw",
            F80Kernel::Atan2 => "__microlift_f80_atan2_cw",
            F80Kernel::Prem => "__microlift_f80_prem_cw",
            F80Kernel::Prem1 => "__microlift_f80_prem1_cw",
            F80Kernel::Scale => "__microlift_f80_scale_cw",
        }
    }

    /// Number of 80-bit operands (one `(mant, se)` pair each).
    fn operand_count(self) -> usize {
        match self {
            F80Kernel::Sqrt | F80Kernel::Trig | F80Kernel::Exp2m1 => 1,
            _ => 2,
        }
    }

    /// Controlled kernels take an extra I32 control word. Their second
    /// return register holds SE below the status bits to fit two-register ABIs.
    pub fn signature(self, call_conv: CallConv) -> Signature {
        let mut sig = Signature::new(call_conv);
        for _ in 0..self.operand_count() {
            sig.params.push(AbiParam::new(types::I64));
            sig.params.push(AbiParam::new(types::I32));
        }
        if self == F80Kernel::Trig {
            sig.params.push(AbiParam::new(types::I32)); // phase
        }
        if self != F80Kernel::Cmp {
            sig.params.push(AbiParam::new(types::I32));
        }
        match self {
            F80Kernel::Cmp => {
                for _ in 0..3 {
                    sig.returns.push(AbiParam::new(types::I8));
                }
            }
            _ => {
                sig.returns.push(AbiParam::new(types::I64));
                sig.returns.push(AbiParam::new(types::I32));
            }
        }
        sig
    }

    /// Emit the kernel's body into `b` (already given [`signature`](Self::signature));
    /// the `emit_f80_*` builders leave the builder in the block holding the result.
    pub fn build_body(self, b: &mut FunctionBuilder) {
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let args = b.block_params(entry).to_vec();
        let results = self.emit(b, &args);
        b.ins().return_(&results);
    }

    pub(crate) fn emit(self, b: &mut FunctionBuilder, p: &[Value]) -> Vec<Value> {
        let (m, se, flags) = match self {
            Self::Cmp => {
                let (unord, eq, lt) = emit_f80_cmp(b, p[0], p[1], p[2], p[3]);
                return vec![unord, eq, lt];
            }
            Self::Trig => trig(b, p[0], p[1], p[2], p[3]),
            Self::Sqrt => arithmetic::sqrt(b, p[0], p[1], p[2]),
            Self::Exp2m1 => exp2m1(b, p[0], p[1], p[2]),
            Self::Yl2x => yl2x(b, p[0], p[1], p[2], p[3], p[4]),
            Self::Yl2xp1 => yl2xp1(b, p[0], p[1], p[2], p[3], p[4]),
            Self::Atan2 => atan::atan2(b, p),
            Self::Prem => arithmetic::prem(b, p, Quotient::Truncated),
            Self::Prem1 => arithmetic::prem(b, p, Quotient::NearestEven),
            Self::Scale => arithmetic::scale(b, p),
            _ => arithmetic::binary(b, self, p),
        };
        let flags = b.ins().ishl_imm_u(flags, 16);
        vec![m, b.ins().bor(se, flags)]
    }
}
