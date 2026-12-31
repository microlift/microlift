//! `FPATAN`: the angle of a point, in 128-bit fixed point.
//!
//! The ratio `t` of the smaller operand to the larger is in `[0, 1]`. With `c = i/8` the closest eighth to `t`,
//! `atan(t) = atan(c) + atan(z)` for `z = (t - c) / (1 + c*t)`. Then `|z|` barely exceeds 1/16 and a short series
//! suffices. Numerator and denominator of `z` are exact, so one division keeps its full relative accuracy.
use super::arithmetic::{Operand, denormal_flag, finish, result_block, return_if, return_if_nan};
use super::*;

/// `atan(i/8)` for `i` in `1..=8`, Q126.
const ATAN_EIGHTHS_Q126: [(u64, u64); 8] = [
    (0x07F5_6EA6_AB0B_DB71, 0x9644_BCC4_F9F4_4478),
    (0x0FAD_BAFC_9640_6EB1, 0x56DC_79EF_5F7A_217E),
    (0x16F6_1941_E4DE_F08E, 0x7154_6424_5B9F_C890),
    (0x1DAC_6705_61BB_4F68, 0xADFC_88BD_9787_51A0),
    (0x23C0_1757_BDFD_67E6, 0xD720_D785_9971_0DD2),
    (0x292F_1F46_4D3D_C249, 0x066A_1FCA_915F_6B28),
    (0x2E01_4F8A_F08C_679C, 0xF2CB_6954_8429_110F),
    (0x3243_F6A8_885A_308D, 0x3131_98A2_E037_0734),
];

/// Terms of the series for `atan(z)/z`. Twelve leave error below 2^-100 for `|z|` near 1/16.
const ATAN_TERMS: usize = 12;

/// Fraction bits of the larger operand's significand once aligned. An eighth of it stays an integer,
/// and the denominator, at most twice the operand, stays below the 2^127 division limit.
const ALIGN: i64 = 58;

/// `|atan(t) - atan(i/8)|` as `magnitude * 2^(-126 - scale)`.
struct Offset {
    eighths: Value,
    magnitude: Value,
    scale: Value,
    negative: Value,
}

/// `t = (small / large) * 2^-diff <= 1`, with both significands normalised and `diff` nonnegative.
fn atan_offset(b: &mut FunctionBuilder, small: Value, large: Value, diff: Value) -> Offset {
    let i128 = types::I128;
    // The choice of i needs few bits, so estimate round(8t) in 64-bit arithmetic.
    let eighths = {
        const GUARD: i64 = 8;
        let widest = b.ins().iconst(types::I32, 63);
        let shift = b.ins().umin(diff, widest);
        let num = b.ins().ushr(small, shift);
        let num = b.ins().ushr_imm_u(num, GUARD);
        let num = b.ins().ishl_imm_u(num, 3);
        let half = b.ins().ushr_imm_u(large, GUARD + 1);
        let num = b.ins().iadd(num, half);
        let den = b.ins().ushr_imm_u(large, GUARD);
        b.ins().udiv(num, den)
    };
    let direct = b.ins().icmp_imm_s(IntCC::Equal, eighths, 0);

    // A nonzero i means diff <= 4, so aligning the smaller operand drops no bits.
    let i = b.ins().uextend(i128, eighths);
    let unshifted = b.ins().uextend(i128, small);
    let unshifted = b.ins().ishl_imm_u(unshifted, ALIGN);
    let n = ushr128_saturating(b, unshifted, diff);
    let d = b.ins().uextend(i128, large);
    let d = b.ins().ishl_imm_u(d, ALIGN);
    let n_eighth = b.ins().ushr_imm_u(n, 3);
    let d_eighth = b.ins().ushr_imm_u(d, 3);
    let c = b.ins().imul(i, d_eighth);
    let negative = b.ins().icmp(IntCC::UnsignedLessThan, n, c);
    let up = b.ins().isub(n, c);
    let down = b.ins().isub(c, n);
    let num = b.ins().select(negative, down, up);
    let product = b.ins().imul(i, n_eighth);
    let den = b.ins().iadd(d, product);

    // With i = 0, z is t itself. Leave its exponent out of the division.
    let num = b.ins().select(direct, unshifted, num);
    let (z, k) = normalized_ratio(b, num, den);
    let zero = b.ins().iconst(types::I64, 0);
    let diff = b.ins().uextend(types::I64, diff);
    let extra = b.ins().select(direct, diff, zero);
    let scale = b.ins().iadd(k, extra);

    let square = umulhi128(b, z, z);
    let twice = b.ins().ishl_imm_u(scale, 1);
    let v = ushr128_saturating(b, square, twice);
    // atan has the coefficients of atanh with alternating signs.
    let (hi, lo) = ATANH_COEFFS_Q126[ATAN_TERMS - 1];
    let mut p = const_i128(b, hi, lo);
    for &(hi, lo) in ATANH_COEFFS_Q126[..ATAN_TERMS - 1].iter().rev() {
        let t = umulhi128(b, p, v);
        let c = const_i128(b, hi, lo);
        p = b.ins().isub(c, t);
    }
    // The series is below one. Keep it there when a tiny z rounds it up, so
    // directed rounding and the precision flag see an inexact result.
    let one = const_i128(b, ATANH_COEFFS_Q126[0].0, ATANH_COEFFS_Q126[0].1);
    let vanished = b.ins().icmp(IntCC::Equal, p, one);
    let vanished = b.ins().uextend(i128, vanished);
    let p = b.ins().isub(p, vanished);
    Offset {
        eighths,
        magnitude: umulhi128(b, z, p),
        scale,
        negative,
    }
}

fn atan_eighths(b: &mut FunctionBuilder, eighths: Value) -> Value {
    let mut value = zero128(b);
    for (i, &(hi, lo)) in (1..).zip(&ATAN_EIGHTHS_Q126) {
        let entry = const_i128(b, hi, lo);
        let hit = b.ins().icmp_imm_s(IntCC::Equal, eighths, i);
        value = b.ins().select(hit, entry, value);
    }
    value
}

/// See [`emit_f80_atan2`].
pub(super) fn atan2(b: &mut FunctionBuilder, args: &[Value]) -> (Value, Value, Value) {
    let [xm, xse, ym, yse, cw] = *args else {
        unreachable!()
    };
    let x = Operand::new(b, xm, xse);
    let y = Operand::new(b, ym, yse);
    let exit = result_block(b);
    return_if_nan(b, x, y, exit);
    let de = denormal_flag(b, x, y);

    // Normalised, zero sorts below and infinity above every other magnitude.
    let (xs, xe) = normalize_f80(b, x.m, x.e);
    let (ys, ye) = normalize_f80(b, y.m, y.e);
    let steep = {
        let exp = b.ins().icmp(IntCC::SignedGreaterThan, ye, xe);
        let same = b.ins().icmp(IntCC::Equal, ye, xe);
        let sig = b.ins().icmp(IntCC::UnsignedGreaterThan, ys, xs);
        let tie = b.ins().band(same, sig);
        b.ins().bor(exp, tie)
    };
    let left = b.ins().icmp_imm_s(IntCC::NotEqual, x.sign, 0);
    let on_axis = {
        let xi = is_inf(b, x.m, x.se);
        let yi = is_inf(b, y.m, y.se);
        let xz = is_zero(b, x.m, x.se);
        let yz = is_zero(b, y.m, y.se);
        let one_inf = b.ins().bxor(xi, yi);
        let any_zero = b.ins().bor(xz, yz);
        b.ins().bor(one_inf, any_zero)
    };
    // Along +x the angle is the ratio's arctangent, and may be tiny.
    let turned = b.ins().bor(steep, left);
    let exact = b.ins().band_not(on_axis, turned);
    let zero = signed_zero(b, y.sign);
    return_if(b, exit, exact, zero, de);

    let small = b.ins().select(steep, xs, ys);
    let large = b.ins().select(steep, ys, xs);
    // Two zeros still reach the division, though its result goes unused.
    let large = b.ins().bor_imm_u(large, INT_BIT);
    let diff = b.ins().isub(xe, ye);
    let diff = b.ins().iabs(diff);
    let offset = atan_offset(b, small, large, diff);

    // The other angles are at least atan(1/16), where a common Q126 is accurate.
    let acute = {
        let base = atan_eighths(b, offset.eighths);
        let distance = ushr128_saturating(b, offset.magnitude, offset.scale);
        let less = b.ins().isub(base, distance);
        let more = b.ins().iadd(base, distance);
        let angle = b.ins().select(offset.negative, less, more);
        let none = zero128(b);
        b.ins().select(on_axis, none, angle)
    };
    let angle = {
        // pi in Q126 has the digits of pi/2 in Q127.
        let pi = const_i128(b, PI_OVER_2_Q127.0, PI_OVER_2_Q127.1);
        let half_pi = b.ins().ushr_imm_u(pi, 1);
        let before = b.ins().isub(half_pi, acute);
        let past = b.ins().iadd(half_pi, acute);
        let steep_angle = b.ins().select(left, past, before);
        let obtuse = b.ins().isub(pi, acute);
        let shallow_angle = b.ins().select(left, obtuse, acute);
        b.ins().select(steep, steep_angle, shallow_angle)
    };
    let near_axis = b.ins().icmp_imm_s(IntCC::Equal, offset.eighths, 0);
    let near_axis = b.ins().band_not(near_axis, turned);
    let product = b.ins().select(near_axis, offset.magnitude, angle);
    // Bit 127 of a Q126 value has weight two.
    let fixed_exp = b.ins().iconst(types::I32, BIAS + 1);
    let scale = b.ins().ireduce(types::I32, offset.scale);
    let scaled_exp = b.ins().isub(fixed_exp, scale);
    let exp = b.ins().select(near_axis, scaled_exp, fixed_exp);

    let (m, se, flags) = finish_f80(b, y.sign, product, exp, cw);
    let flags = b.ins().bor(flags, de);
    b.ins().jump(exit, &[m.into(), se.into(), flags.into()]);
    finish(b, exit)
}
