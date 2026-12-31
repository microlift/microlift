//! One rounding decision for precision control, gradual underflow and stores.
//! All values are integers. Host FP modes and exception flags are immaterial.
use super::*;

pub(crate) const INVALID: i64 = 1;
pub(crate) const DENORMAL: i64 = 1 << 1;
pub(crate) const DIV_ZERO: i64 = 1 << 2;
pub(crate) const OVERFLOW: i64 = 1 << 3;
pub(crate) const UNDERFLOW: i64 = 1 << 4;
pub(crate) const INEXACT: i64 = 1 << 5;
pub(crate) const C0: i64 = 1 << 8;
pub(crate) const C1: i64 = 1 << 9;
pub(crate) const C2: i64 = 1 << 10;
pub(crate) const C3: i64 = 1 << 14;

pub(crate) const NEAREST: i64 = 0;
pub(crate) const DOWN: i64 = 1;
pub(crate) const UP: i64 = 2;
pub(crate) const TRUNCATE: i64 = 3;
const RC_SHIFT: i64 = 10;
pub(crate) const PC_MASK: i64 = 3 << 8;
const PC_DOUBLE: i64 = 2 << 8;

pub(crate) fn mode(b: &mut FunctionBuilder, cw: Value) -> Value {
    let rc = b.ins().ushr_imm_u(cw, RC_SHIFT);
    b.ins().band_imm_u(rc, 3)
}

pub(crate) fn flag(b: &mut FunctionBuilder, test: Value, mask: i64) -> Value {
    let bit = b.ins().uextend(types::I32, test);
    b.ins().imul_imm_s(bit, mask)
}

/// RC=up for positives and RC=down for negatives both increase magnitude.
pub(super) fn away_from_zero(b: &mut FunctionBuilder, rc: Value, sign: Value) -> Value {
    let direction = b.ins().iadd(sign, rc);
    b.ins().icmp_imm_s(IntCC::Equal, direction, UP)
}

/// True if overflow rounds to infinity, including nearest.
pub(crate) fn to_infinity(b: &mut FunctionBuilder, rc: Value, sign: Value) -> Value {
    let directed = away_from_zero(b, rc, sign);
    let nearest = b.ins().icmp_imm_s(IntCC::Equal, rc, NEAREST);
    b.ins().bor(nearest, directed)
}

pub(crate) struct Rounded {
    pub value: Value,
    pub flags: Value,
}

/// Round (mant + tail / 2^64) / 2^shift to an unsigned magnitude. The tail
/// needs only its top bit and a sticky bit. Shift is a nonnegative I32.
pub(crate) fn shift_round(
    b: &mut FunctionBuilder,
    mant: Value,
    tail: Value,
    shift: Value,
    sign: Value,
    rc: Value,
) -> Rounded {
    let zero = b.ins().iconst(types::I64, 0);
    let all = b
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, shift, 64);
    let huge = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThan, shift, 64);
    let unshifted = b.ins().icmp_imm_s(IntCC::Equal, shift, 0);
    let keep = b.ins().ushr(mant, shift);
    let keep = b.ins().select(all, zero, keep);
    let neg_shift = b.ins().ineg(shift);
    let discarded = b.ins().ishl(mant, neg_shift);
    let tiny = b.ins().icmp_imm_s(IntCC::NotEqual, mant, 0);
    let tiny = b.ins().uextend(types::I64, tiny);
    let discarded = b.ins().select(huge, tiny, discarded);
    let sticky = b.ins().icmp_imm_s(IntCC::NotEqual, tail, 0);
    let sticky = b.ins().uextend(types::I64, sticky);
    let discarded = b.ins().bor(discarded, sticky);
    let discarded = b.ins().select(unshifted, tail, discarded);

    let any = b.ins().icmp_imm_s(IntCC::NotEqual, discarded, 0);
    let odd = b.ins().band_imm_u(keep, 1);
    let biased = b.ins().bor(discarded, odd);
    let nearest_inc = b
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThan, biased, INT_BIT);
    let nearest = b.ins().icmp_imm_s(IntCC::Equal, rc, NEAREST);
    let away = away_from_zero(b, rc, sign);
    let directed = b.ins().band(away, any);
    let inc = b.ins().select(nearest, nearest_inc, directed);
    let precision = flag(b, any, INEXACT);
    let rounded = flag(b, inc, C1);
    let flags = b.ins().bor(precision, rounded);
    let inc = b.ins().uextend(types::I64, inc);
    Rounded {
        value: b.ins().iadd(keep, inc),
        flags,
    }
}

/// Whether a result whose biased exponent `exp` makes it `subnormal` is still below the smallest
/// normal once rounded as if the exponent had no limit, which `carried` to a power of two or not.
/// That is what x86 calls tiny.
pub(crate) fn tiny_after_rounding(
    b: &mut FunctionBuilder,
    subnormal: Value,
    exp: Value,
    carried: Value,
) -> Value {
    let just_below = b.ins().icmp_imm_s(IntCC::Equal, exp, 0);
    let reaches_normal = b.ins().band(just_below, carried);
    b.ins().band_not(subnormal, reaches_normal)
}

pub(super) struct Wide {
    pub sign: Value,
    /// Biased, possibly outside the representable range.
    pub exp: Value,
    pub mant: Value,
    pub tail: Value,
}

impl Wide {
    /// The default precision has no second shift. Keep its critical path
    /// short even when the caller can change the control word at runtime.
    pub fn pack(self, b: &mut FunctionBuilder, cw: Value, exit: Block, input_flags: Value) {
        let Self {
            sign,
            exp,
            mant,
            tail,
        } = self;
        let slow = b.create_block();
        let usual = b.create_block();
        let control = b.ins().band_imm_u(cw, PC_MASK | (3 << RC_SHIFT));
        let extended = b.ins().icmp_imm_s(IntCC::Equal, control, PC_MASK);
        let index = b.ins().iadd_imm_s(exp, -1);
        let normal = b
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, index, EXP_MAX - 2);
        let fast = b.ins().band(extended, normal);
        b.ins().brif(fast, usual, &[], slow, &[]);
        b.switch_to_block(usual);
        b.seal_block(usual);
        let odd = b.ins().band_imm_u(mant, 1);
        let biased = b.ins().bor(tail, odd);
        let inc = b
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThan, biased, INT_BIT);
        let inc64 = b.ins().uextend(types::I64, inc);
        let (sig, carry) = round_significand(b, mant, inc64);
        let exp_out = b.ins().iadd(exp, carry);
        let se = compose_se(b, sign, exp_out);
        let any = b.ins().icmp_imm_s(IntCC::NotEqual, tail, 0);
        let precision = flag(b, any, INEXACT);
        let rounded = flag(b, inc, C1);
        let flags = b.ins().bor(precision, rounded);
        let flags = b.ins().bor(flags, input_flags);
        b.ins().jump(exit, &[sig.into(), se.into(), flags.into()]);

        b.switch_to_block(slow);
        b.seal_block(slow);
        let rc = mode(b, cw);
        let pc = b.ins().band_imm_u(cw, PC_MASK);
        let single = b.ins().icmp_imm_s(IntCC::Equal, pc, 0);
        let double = b.ins().icmp_imm_s(IntCC::Equal, pc, PC_DOUBLE);
        let single = flag(b, single, 64 - 24);
        let double = flag(b, double, 64 - 53);
        let drop = b.ins().bor(single, double);
        let one = b.ins().iconst(types::I32, 1);
        let scale = b.ins().smax(exp, one);
        let sub_shift = b.ins().isub(scale, exp);
        let shift = b.ins().iadd(drop, sub_shift);
        let rounded = shift_round(b, mant, tail, shift, sign, rc);
        let sig = b.ins().ishl(rounded.value, drop);
        let wrapped = b.ins().icmp_imm_s(IntCC::Equal, sig, 0);
        let below = b.ins().icmp_imm_s(IntCC::SignedLessThan, exp, 1);
        let carry = b.ins().band_not(wrapped, below);
        let msb = b.ins().iconst(types::I64, INT_BIT);
        let sig = b.ins().select(carry, msb, sig);
        let carry = b.ins().uextend(types::I32, carry);
        let scale = b.ins().iadd(scale, carry);
        let subnormal = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, sig, 0);
        let adjust = b.ins().uextend(types::I32, subnormal);
        let scale = b.ins().isub(scale, adjust);
        let overflow = b
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, scale, EXP_MAX);
        let infinity = to_infinity(b, rc, sign);
        let ones = b.ins().iconst(types::I64, -1);
        let largest = b.ins().ishl(ones, drop);
        let limit = b.ins().select(infinity, msb, largest);
        let sig = b.ins().select(overflow, limit, sig);
        let high = b.ins().uextend(types::I32, infinity);
        let high = b.ins().iadd_imm_s(high, EXP_MAX - 1);
        let scale = b.ins().select(overflow, high, scale);
        let se = compose_se(b, sign, scale);
        let ov_flags = flag(b, infinity, C1);
        let ov_flags = b.ins().bor_imm_u(ov_flags, OVERFLOW | INEXACT);
        let inexact = b.ins().icmp_imm_s(IntCC::NotEqual, rounded.flags, 0);
        let unbounded = shift_round(b, mant, tail, drop, sign, rc);
        let unbounded = b.ins().ishl(unbounded.value, drop);
        let carried = b.ins().icmp_imm_s(IntCC::Equal, unbounded, 0);
        let tiny = tiny_after_rounding(b, below, exp, carried);
        let underflow = b.ins().band(tiny, inexact);
        let uf_flags = flag(b, underflow, UNDERFLOW);
        let flags = b.ins().bor(rounded.flags, uf_flags);
        let flags = b.ins().select(overflow, ov_flags, flags);
        let flags = b.ins().bor(flags, input_flags);
        b.ins().jump(exit, &[sig.into(), se.into(), flags.into()]);
    }
}
