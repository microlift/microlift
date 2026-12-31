//! Basic operations on raw ext80 operands. Only finite, normalized operands
//! enter the arithmetic core. Rounding happens once, at the destination.
use super::round::*;
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Operand {
    pub m: Value,
    pub se: Value,
    pub e: Value,
    pub sign: Value,
}

impl Operand {
    pub fn new(b: &mut FunctionBuilder, m: Value, se: Value) -> Self {
        Self {
            m,
            se,
            e: exp_of(b, se),
            sign: sign_of(b, se),
        }
    }

    fn normal(self, b: &mut FunctionBuilder) -> Value {
        let biased = b.ins().iadd_imm_s(self.e, -1);
        let normal = b
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, biased, EXP_MAX - 1);
        let explicit = b.ins().icmp_imm_s(IntCC::SignedLessThan, self.m, 0);
        b.ins().band(normal, explicit)
    }

    fn normalize(self, b: &mut FunctionBuilder) -> (Value, Value) {
        let (m, exp) = normalize_f80(b, self.m, self.e);
        (m, b.ins().iadd_imm_s(exp, BIAS))
    }
}

pub(crate) fn unsupported(b: &mut FunctionBuilder, m: Value, se: Value) -> Value {
    let e = exp_of(b, se);
    let nonzero = b.ins().icmp_imm_s(IntCC::NotEqual, e, 0);
    let missing = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, m, 0);
    b.ins().band(nonzero, missing)
}

pub(crate) fn signaling(b: &mut FunctionBuilder, m: Value, se: Value) -> Value {
    let nan = is_nan(b, m, se);
    let quiet = b.ins().band_imm_u(m, QUIET_BIT);
    let signaling = b.ins().icmp_imm_s(IntCC::Equal, quiet, 0);
    b.ins().band(nan, signaling)
}

pub(crate) fn denormal(b: &mut FunctionBuilder, m: Value, se: Value) -> Value {
    let e = exp_of(b, se);
    let sub = b.ins().icmp_imm_s(IntCC::Equal, e, 0);
    let nz = b.ins().icmp_imm_s(IntCC::NotEqual, m, 0);
    b.ins().band(sub, nz)
}

pub(super) fn result_block(b: &mut FunctionBuilder) -> Block {
    let exit = b.create_block();
    for ty in [types::I64, types::I32, types::I32] {
        b.append_block_param(exit, ty);
    }
    exit
}

fn enter(b: &mut FunctionBuilder, block: Block) {
    b.switch_to_block(block);
    b.seal_block(block);
}

pub(super) fn finish(b: &mut FunctionBuilder, exit: Block) -> (Value, Value, Value) {
    enter(b, exit);
    let p = b.block_params(exit);
    (p[0], p[1], p[2])
}

pub(super) fn return_if(
    b: &mut FunctionBuilder,
    exit: Block,
    cond: Value,
    (m, se): (Value, Value),
    flags: Value,
) {
    let next = b.create_block();
    b.ins()
        .brif(cond, exit, &[m.into(), se.into(), flags.into()], next, &[]);
    enter(b, next);
}

pub(super) fn propagate_nan(
    b: &mut FunctionBuilder,
    xm: Value,
    xse: Value,
    ym: Value,
    yse: Value,
) -> (Value, Value, Value) {
    // Compare the unquieted significands. A quiet NaN wins over a
    // signaling one, then larger payload, then positive sign.
    let xn = is_nan(b, xm, xse);
    let yn = is_nan(b, ym, yse);
    let any = b.ins().bor(xn, yn);
    let larger = b.ins().icmp(IntCC::UnsignedGreaterThan, xm, ym);
    let same = b.ins().icmp(IntCC::Equal, xm, ym);
    let positive = b.ins().icmp_imm_s(IntCC::Equal, xse, EXP_MAX);
    let tie = b.ins().band(same, positive);
    let prefer = b.ins().bor(larger, tie);
    let both = b.ins().band(xn, prefer);
    let only = b.ins().band_not(xn, yn);
    let take_x = b.ins().bor(only, both);
    let payload = b.ins().select(take_x, xm, ym);
    let payload = b.ins().bor_imm_u(payload, QUIET_BIT);
    let se = b.ins().select(take_x, xse, yse);
    (any, payload, se)
}

/// Leave with the masked response to an unsupported encoding or a NaN.
pub(super) fn return_if_nan(b: &mut FunctionBuilder, x: Operand, y: Operand, exit: Block) {
    let invalid_x = unsupported(b, x.m, x.se);
    let invalid_y = unsupported(b, y.m, y.se);
    let invalid = b.ins().bor(invalid_x, invalid_y);
    let indefinite = qnan(b);
    let ie = b.ins().iconst(types::I32, INVALID);
    return_if(b, exit, invalid, indefinite, ie);

    let (any, payload, se) = propagate_nan(b, x.m, x.se, y.m, y.se);
    let xs = signaling(b, x.m, x.se);
    let ys = signaling(b, y.m, y.se);
    let snan = b.ins().bor(xs, ys);
    let flags = flag(b, snan, INVALID);
    return_if(b, exit, any, (payload, se), flags);
}

pub(super) fn denormal_flag(b: &mut FunctionBuilder, x: Operand, y: Operand) -> Value {
    let xd = denormal(b, x.m, x.se);
    let yd = denormal(b, y.m, y.se);
    let sub = b.ins().bor(xd, yd);
    flag(b, sub, DENORMAL)
}

fn exceptions(
    b: &mut FunctionBuilder,
    op: F80Kernel,
    x: Operand,
    y: Operand,
    exit: Block,
) -> Value {
    return_if_nan(b, x, y, exit);
    let indefinite = qnan(b);
    let ie = b.ins().iconst(types::I32, INVALID);
    let xi = is_inf(b, x.m, x.se);
    let yi = is_inf(b, y.m, y.se);
    let xz = is_zero(b, x.m, x.se);
    let yz = is_zero(b, y.m, y.se);
    let de = denormal_flag(b, x, y);
    let sign = b.ins().bxor(x.sign, y.sign);
    match op {
        F80Kernel::Add | F80Kernel::Sub => {
            let both_inf = b.ins().band(xi, yi);
            let opposite = b.ins().icmp_imm_s(IntCC::NotEqual, sign, 0);
            let invalid = b.ins().band(both_inf, opposite);
            return_if(b, exit, invalid, indefinite, ie);
            let any_inf = b.ins().bor(xi, yi);
            let sign = b.ins().select(xi, x.sign, y.sign);
            let infinity = inf(b, sign);
            return_if(b, exit, any_inf, infinity, de);
            // Zeros still participate in precision rounding and cancellation.
        }
        F80Kernel::Mul => {
            let infinity = b.ins().bor(xi, yi);
            let zero = b.ins().bor(xz, yz);
            let invalid = b.ins().band(infinity, zero);
            return_if(b, exit, invalid, indefinite, ie);
            let value = inf(b, sign);
            return_if(b, exit, infinity, value, de);
            let value = signed_zero(b, sign);
            return_if(b, exit, zero, value, de);
        }
        F80Kernel::Div => {
            let both_inf = b.ins().band(xi, yi);
            let both_zero = b.ins().band(xz, yz);
            let invalid = b.ins().bor(both_inf, both_zero);
            return_if(b, exit, invalid, indefinite, ie);
            let infinity = inf(b, sign);
            return_if(b, exit, xi, infinity, de);
            let ze = b.ins().iconst(types::I32, DIV_ZERO);
            return_if(b, exit, yz, infinity, ze);
            let zero = b.ins().bor(xz, yi);
            let value = signed_zero(b, sign);
            return_if(b, exit, zero, value, de);
        }
        _ => unreachable!(),
    }
    de
}

pub(super) fn binary(
    b: &mut FunctionBuilder,
    op: F80Kernel,
    args: &[Value],
) -> (Value, Value, Value) {
    let [am, ase, bm, bse, cw] = *args else {
        unreachable!()
    };
    let x = Operand::new(b, am, ase);
    let mut y = Operand::new(b, bm, bse);
    if op == F80Kernel::Sub {
        // Keep the original sign field for NaN propagation.
        y.sign = b.ins().bxor_imm_u(y.sign, 1);
    }
    let exit = result_block(b);
    let finite = b.create_block();
    for ty in [types::I64, types::I32, types::I64, types::I32, types::I32] {
        b.append_block_param(finite, ty);
    }
    let other = b.create_block();
    b.set_cold_block(other);
    let xn = x.normal(b);
    let yn = y.normal(b);
    let normal = b.ins().band(xn, yn);
    let none = b.ins().iconst(types::I32, 0);
    b.ins().brif(
        normal,
        finite,
        &[am.into(), x.e.into(), bm.into(), y.e.into(), none.into()],
        other,
        &[],
    );
    enter(b, other);
    let flags = exceptions(b, op, x, y, exit);
    let (am, ae) = x.normalize(b);
    let (bm, be) = y.normalize(b);
    b.ins().jump(
        finite,
        &[am.into(), ae.into(), bm.into(), be.into(), flags.into()],
    );

    enter(b, finite);
    let p = b.block_params(finite);
    let x = Operand {
        m: p[0],
        e: p[1],
        ..x
    };
    let y = Operand {
        m: p[2],
        e: p[3],
        ..y
    };
    let flags = p[4];
    let value = match op {
        F80Kernel::Add | F80Kernel::Sub => add(b, x, y, cw, exit, flags),
        F80Kernel::Mul => multiply(b, x, y),
        F80Kernel::Div => divide(b, x, y),
        _ => unreachable!(),
    };
    value.pack(b, cw, exit, flags);
    finish(b, exit)
}

fn add(
    b: &mut FunctionBuilder,
    x: Operand,
    y: Operand,
    cw: Value,
    exit: Block,
    flags: Value,
) -> Wide {
    let swap = b.ins().icmp(IntCC::SignedLessThan, x.e, y.e);
    let big = b.ins().select(swap, y.m, x.m);
    let small = b.ins().select(swap, x.m, y.m);
    let sign = b.ins().select(swap, y.sign, x.sign);
    let exp = b.ins().smax(x.e, y.e);
    let diff = b.ins().isub(x.e, y.e);
    let distance = b.ins().iabs(diff);
    // Subtracting from a power of two can expose one more bit. Keep
    // distances through 65, jamming the two bits lost at that boundary.
    // Beyond it a normalized nonzero operand only contributes sticky.
    let big = b.ins().uextend(types::I128, big);
    let big = b.ins().ishl_imm_u(big, 63);
    let wide = b.ins().uextend(types::I128, small);
    let wide = b.ins().ishl_imm_u(wide, 63);
    let cap = b.ins().iconst(types::I32, 66);
    let distance = b.ins().umin(distance, cap);
    let shift = shift_amt(b, distance);
    let aligned = b.ins().ushr(wide, shift);
    let far = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThan, distance, 63);
    let low = b.ins().band_imm_u(small, 3);
    let lost = b.ins().icmp_imm_s(IntCC::NotEqual, low, 0);
    let sticky = b.ins().band(far, lost);
    let sticky = b.ins().uextend(types::I128, sticky);
    let aligned = b.ins().bor(aligned, sticky);
    let subtract = b.ins().icmp(IntCC::NotEqual, x.sign, y.sign);
    let negative = b.ins().icmp(IntCC::UnsignedLessThan, big, aligned);
    let sum = b.ins().iadd(big, aligned);
    let diff = b.ins().isub(big, aligned);
    let reversed = b.ins().ineg(diff);
    let mag = b.ins().select(negative, reversed, diff);
    let mag = b.ins().select(subtract, mag, sum);
    let flip = b.ins().band(negative, subtract);
    let flip = b.ins().uextend(types::I32, flip);
    let sign = b.ins().bxor(sign, flip);
    let zero = zero128(b);
    let cancelled = b.ins().icmp(IntCC::Equal, mag, zero);
    let nonzero = b.create_block();
    let exact_zero = b.create_block();
    b.ins().brif(cancelled, exact_zero, &[], nonzero, &[]);
    enter(b, exact_zero);
    let rc = mode(b, cw);
    let down = b.ins().icmp_imm_s(IntCC::Equal, rc, DOWN);
    let down = b.ins().uextend(types::I32, down);
    let zs = b.ins().select(subtract, down, sign);
    let (zm, zse) = signed_zero(b, zs);
    b.ins().jump(exit, &[zm.into(), zse.into(), flags.into()]);
    enter(b, nonzero);
    let lz = clz128(b, mag);
    let shift = shift_amt(b, lz);
    let normalized = b.ins().ishl(mag, shift);
    let lz = b.ins().ireduce(types::I32, lz);
    let exp = b.ins().isub(exp, lz);
    let exp = b.ins().iadd_imm_s(exp, 1);
    Wide {
        sign,
        exp,
        mant: hi64(b, normalized),
        tail: lo64(b, normalized),
    }
}

fn multiply(b: &mut FunctionBuilder, x: Operand, y: Operand) -> Wide {
    let sign = b.ins().bxor(x.sign, y.sign);
    let exp = b.ins().iadd(x.e, y.e);
    let exp = b.ins().iadd_imm_s(exp, -BIAS);
    let hi = b.ins().umulhi(x.m, y.m);
    let lo = b.ins().imul(x.m, y.m);
    let full = b.ins().icmp_imm_s(IntCC::SignedLessThan, hi, 0);
    let inc = b.ins().uextend(types::I32, full);
    let exp = b.ins().iadd(exp, inc);
    let carry = b.ins().ushr_imm_u(lo, 63);
    let doubled = b.ins().ishl_imm_u(hi, 1);
    let doubled = b.ins().bor(doubled, carry);
    let mant = b.ins().select(full, hi, doubled);
    let twice_lo = b.ins().ishl_imm_u(lo, 1);
    let tail = b.ins().select(full, lo, twice_lo);
    Wide {
        sign,
        exp,
        mant,
        tail,
    }
}

/// One radix-2^32 digit of n/d. With d normalized, ignoring its low
/// half overestimates the digit by at most two. Correct in full width.
fn quotient_digit(b: &mut FunctionBuilder, n: Value, d: Value, high: Value) -> (Value, Value) {
    let top = b.ins().ushr_imm_u(n, 32);
    let top = lo64(b, top);
    let mut q = b.ins().udiv(top, high);
    let p_hi = b.ins().umulhi(q, d);
    let p_lo = b.ins().imul(q, d);
    let product = join128(b, p_hi, p_lo);
    let mut rem = b.ins().isub(n, product);
    let zero = zero128(b);
    let divisor = b.ins().uextend(types::I128, d);
    for _ in 0..2 {
        let over = b.ins().icmp(IntCC::SignedLessThan, rem, zero);
        let dec = b.ins().uextend(types::I64, over);
        q = b.ins().isub(q, dec);
        let restore = b.ins().select(over, divisor, zero);
        rem = b.ins().iadd(rem, restore);
    }
    (q, rem)
}

fn divide(b: &mut FunctionBuilder, x: Operand, y: Operand) -> Wide {
    let sign = b.ins().bxor(x.sign, y.sign);
    let exp = b.ins().isub(x.e, y.e);
    let exp = b.ins().iadd_imm_s(exp, BIAS);
    let small = b.ins().icmp(IntCC::UnsignedLessThan, x.m, y.m);
    let dec = b.ins().uextend(types::I32, small);
    let exp = b.ins().isub(exp, dec);
    let x = b.ins().uextend(types::I128, x.m);
    let n1 = b.ins().ishl_imm_u(x, 64);
    let n2 = b.ins().ishl_imm_u(x, 63);
    let n = b.ins().select(small, n1, n2);
    let d = y.m;
    let high = b.ins().ushr_imm_u(d, 32);
    let top = b.ins().ushr_imm_u(n, 32);
    let (hi, r) = quotient_digit(b, top, d, high);
    let next = b.ins().ishl_imm_u(r, 32); // low digit of n is zero
    let (lo, r) = quotient_digit(b, next, d, high);
    let hi = b.ins().ishl_imm_u(hi, 32);
    let mant = b.ins().bor(hi, lo);
    let twice = b.ins().ishl_imm_u(r, 1);
    let divisor = b.ins().uextend(types::I128, d);
    let guard = b
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, twice, divisor);
    let zero = zero128(b);
    let any = b.ins().icmp(IntCC::NotEqual, r, zero);
    let tie = b.ins().icmp(IntCC::Equal, twice, divisor);
    let sticky = b.ins().band_not(any, tie);
    Wide {
        sign,
        exp,
        mant,
        tail: extra(b, guard, sticky),
    }
}

/// Largest exponent difference a remainder step reduces completely.
const PREM_COMPLETE: i64 = 64;
/// A partial step retires 32 to 63 quotient bits. The manual leaves the
/// count open. Its low five bits come from the exponent difference.
const PREM_PARTIAL_MIN: i64 = 32;

/// How a remainder rounds its quotient to an integer.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Quotient {
    /// FPREM.
    Truncated,
    /// FPREM1, the IEEE remainder.
    NearestEven,
}

/// x - y * quotient, which is always exact. Quotient bits 2, 1 and 0
/// go to C0, C3 and C1. C2 reports a partial remainder.
pub(super) fn prem(
    b: &mut FunctionBuilder,
    args: &[Value],
    rounding: Quotient,
) -> (Value, Value, Value) {
    let [xm, xse, ym, yse, cw] = *args else {
        unreachable!()
    };
    let x = Operand::new(b, xm, xse);
    let y = Operand::new(b, ym, yse);
    let exit = result_block(b);
    return_if_nan(b, x, y, exit);
    let xi = is_inf(b, x.m, x.se);
    let yz = is_zero(b, y.m, y.se);
    let invalid = b.ins().bor(xi, yz);
    let indefinite = qnan(b);
    let ie = b.ins().iconst(types::I32, INVALID);
    return_if(b, exit, invalid, indefinite, ie);
    let de = denormal_flag(b, x, y);
    let xz = is_zero(b, x.m, x.se);
    return_if(b, exit, xz, (x.m, x.se), de);

    // An infinite divisor has the largest exponent and leaves x alone.
    let (m, xe) = x.normalize(b);
    let (d, ye) = y.normalize(b);
    let diff = b.ins().isub(xe, ye);
    let smaller = b.ins().icmp_imm_s(IntCC::SignedLessThan, diff, 0);
    let partial = b
        .ins()
        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, diff, PREM_COMPLETE);
    let none = b.ins().iconst(types::I32, 0);
    let complete = b.ins().smax(diff, none);
    let some = b.ins().band_imm_u(diff, PREM_PARTIAL_MIN - 1);
    let some = b.ins().bor_imm_u(some, PREM_PARTIAL_MIN);
    let bits = b.ins().select(partial, some, complete);

    // Two radix-2^32 digits cover a quotient below 2^64.
    let n = b.ins().uextend(types::I128, m);
    let shift = shift_amt(b, bits);
    let n = b.ins().ishl(n, shift);
    let high = b.ins().ushr_imm_u(d, 32);
    let top = b.ins().ushr_imm_u(n, 32);
    let (_, r) = quotient_digit(b, top, d, high);
    let next = b.ins().ishl_imm_u(r, 32);
    let low = lo64(b, n);
    let low = b.ins().band_imm_u(low, u32::MAX as i64);
    let low = b.ins().uextend(types::I128, low);
    let next = b.ins().bor(next, low);
    let (q, r) = quotient_digit(b, next, d, high);
    let r = lo64(b, r);
    let r = b.ins().select(smaller, m, r);
    let q = b.ins().ireduce(types::I32, q);
    let q = b.ins().select(smaller, none, q);
    let (r, q, sign) = match rounding {
        Quotient::Truncated => (r, q, x.sign),
        Quotient::NearestEven => {
            // A partial step truncates, and no multiple of infinity is near.
            let infinite = is_inf(b, y.m, y.se);
            let truncate = b.ins().bor(partial, infinite);
            let (nearest, up) = nearest_multiple(b, r, d, q, diff);
            let up = b.ins().band_not(up, truncate);
            let r = b.ins().select(up, nearest, r);
            let up = b.ins().uextend(types::I32, up);
            (r, b.ins().iadd(q, up), b.ins().bxor(x.sign, up))
        }
    };

    let mut cc = none;
    for (bit, code) in [(2, C0), (1, C3), (0, C1)] {
        let set = b.ins().band_imm_u(q, 1 << bit);
        let set = b.ins().icmp_imm_s(IntCC::NotEqual, set, 0);
        let set = flag(b, set, code);
        cc = b.ins().bor(cc, set);
    }
    let c2 = b.ins().iconst(types::I32, C2);
    let cc = b.ins().select(partial, c2, cc);
    let flags = b.ins().bor(cc, de);

    let exact = b.ins().icmp_imm_s(IntCC::Equal, r, 0);
    let zero = signed_zero(b, x.sign);
    return_if(b, exit, exact, zero, flags);
    let lz = b.ins().clz(r);
    let mant = b.ins().ishl(r, lz);
    let lz = b.ins().ireduce(types::I32, lz);
    let exp = b.ins().isub(xe, bits);
    let exp = b.ins().isub(exp, lz);
    let tail = b.ins().iconst(types::I64, 0);
    // Precision control does not apply to the remainder.
    let cw = b.ins().bor_imm_u(cw, PC_MASK);
    Wide {
        sign,
        exp,
        mant,
        tail,
    }
    .pack(b, cw, exit, flags);
    finish(b, exit)
}

/// Distance from the truncated remainder r to the next multiple of d, and
/// whether that multiple is nearer, or as near and even. With the dividend
/// one exponent below the divisor, r is in units of half those of d.
fn nearest_multiple(
    b: &mut FunctionBuilder,
    r: Value,
    d: Value,
    q: Value,
    diff: Value,
) -> (Value, Value) {
    let aligned = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, diff, 0);
    let rest = b.ins().isub(d, r);
    let closer = b.ins().icmp(IntCC::UnsignedGreaterThan, r, rest);
    let tie = b.ins().icmp(IntCC::Equal, r, rest);
    let odd = b.ins().band_imm_u(q, 1);
    let odd = b.ins().icmp_imm_s(IntCC::NotEqual, odd, 0);
    let to_even = b.ins().band(tie, odd);
    let closer = b.ins().bor(closer, to_even);

    // Both are normalized, so twice d less r fits whenever r exceeds d.
    let half = b.ins().icmp_imm_s(IntCC::Equal, diff, -1);
    let above = b.ins().icmp(IntCC::UnsignedGreaterThan, r, d);
    let above = b.ins().band(half, above);
    let doubled_rest = b.ins().iadd(rest, d);
    (
        b.ins().select(aligned, rest, doubled_rest),
        b.ins().select(aligned, closer, above),
    )
}

/// Scale counts at and beyond this magnitude overflow or underflow every
/// operand, so larger ones need not be told apart.
const SCALE_LIMIT_LOG2: i64 = 16;

/// x * 2^trunc(y). Only leaving the exponent range can round.
pub(super) fn scale(b: &mut FunctionBuilder, args: &[Value]) -> (Value, Value, Value) {
    let [xm, xse, ym, yse, cw] = *args else {
        unreachable!()
    };
    let x = Operand::new(b, xm, xse);
    let y = Operand::new(b, ym, yse);
    let exit = result_block(b);
    return_if_nan(b, x, y, exit);
    let xi = is_inf(b, x.m, x.se);
    let xz = is_zero(b, x.m, x.se);
    let yi = is_inf(b, y.m, y.se);
    let shrink = b.ins().icmp_imm_s(IntCC::NotEqual, y.sign, 0);
    // Zero times infinity, in either order.
    let opposed = b.ins().select(shrink, xi, xz);
    let invalid = b.ins().band(yi, opposed);
    let indefinite = qnan(b);
    let ie = b.ins().iconst(types::I32, INVALID);
    return_if(b, exit, invalid, indefinite, ie);
    let de = denormal_flag(b, x, y);
    let unscaled = b.ins().bor(xi, xz);
    return_if(b, exit, unscaled, (x.m, x.se), de);
    let zero = signed_zero(b, x.sign);
    let infinity = inf(b, x.sign);
    let limit = (
        b.ins().select(shrink, zero.0, infinity.0),
        b.ins().select(shrink, zero.1, infinity.1),
    );
    return_if(b, exit, yi, limit, de);

    let none = b.ins().iconst(types::I64, 0);
    let magnitude = b.ins().iadd_imm_s(y.e, -BIAS);
    let cap = b.ins().iconst(types::I32, SCALE_LIMIT_LOG2);
    let integer = b.ins().smin(magnitude, cap);
    let top = b.ins().iconst(types::I32, 63);
    let shift = b.ins().isub(top, integer);
    let count = b.ins().ushr(y.m, shift);
    let fraction = b.ins().icmp_imm_s(IntCC::SignedLessThan, magnitude, 0);
    let count = b.ins().select(fraction, none, count);
    let count = b.ins().ireduce(types::I32, count);
    let minus = b.ins().ineg(count);
    let count = b.ins().select(shrink, minus, count);

    let (mant, e) = x.normalize(b);
    let exp = b.ins().iadd(e, count);
    // Precision control does not apply.
    let cw = b.ins().bor_imm_u(cw, PC_MASK);
    Wide {
        sign: x.sign,
        exp,
        mant,
        tail: none,
    }
    .pack(b, cw, exit, de);
    finish(b, exit)
}

fn extra(b: &mut FunctionBuilder, guard: Value, sticky: Value) -> Value {
    let guard = b.ins().uextend(types::I64, guard);
    let guard = b.ins().ishl_imm_u(guard, 63);
    let sticky = b.ins().uextend(types::I64, sticky);
    b.ins().bor(guard, sticky)
}

/// For 2^126 <= n < 2^128, five Newton steps on the high half reduce
/// relative error from at most 1 to below 2^-49. Integer truncation leaves
/// floor(sqrt(high)) or its successor. Take an upper bound one unit above
/// the floor, then refine against all 128 bits and correct the last units.
fn root(b: &mut FunctionBuilder, n: Value) -> (Value, Value) {
    let high = hi64(b, n);
    let mut a = b.ins().iconst(types::I64, 1 << 32);
    for _ in 0..5 {
        let q = b.ins().udiv(high, a);
        let sum = b.ins().iadd(a, q);
        a = b.ins().ushr_imm_u(sum, 1);
    }
    let square = b.ins().imul(a, a);
    let below = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, square, high);
    let fits = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, a, 1_i64 << 32);
    let below = b.ins().band(below, fits);
    let inc = b.ins().uextend(types::I64, below);
    let upper = b.ins().iadd(a, inc);
    // The subtraction is modulo 2^128, including upper == 2^32.
    let sq = b.ins().imul(upper, upper);
    let sq = b.ins().uextend(types::I128, sq);
    let sq = b.ins().ishl_imm_u(sq, 64);
    let excess = b.ins().isub(sq, n);
    let top = b.ins().ushr_imm_u(excess, 33);
    let top = lo64(b, top);
    let correction = b.ins().udiv(top, upper);
    let guess = b.ins().ishl_imm_u(upper, 32);
    let mut q = b.ins().isub(guess, correction);
    let hi = b.ins().umulhi(q, q);
    let lo = b.ins().imul(q, q);
    let square = join128(b, hi, lo);
    let mut rem = b.ins().isub(n, square);
    // Newton error is (guess - sqrt(n))^2 / (2 * guess) < 1.
    // Truncating the correction adds less than one more unit.
    let zero = zero128(b);
    for _ in 0..2 {
        let over = b.ins().icmp(IntCC::SignedLessThan, rem, zero);
        let dec = b.ins().uextend(types::I64, over);
        q = b.ins().isub(q, dec);
        let q128 = b.ins().uextend(types::I128, q);
        let delta = b.ins().ishl_imm_u(q128, 1);
        let delta = b.ins().iadd_imm_s(delta, 1);
        let restore = b.ins().select(over, delta, zero);
        rem = b.ins().iadd(rem, restore);
    }
    (q, rem)
}

pub(super) fn sqrt(
    b: &mut FunctionBuilder,
    m: Value,
    se: Value,
    cw: Value,
) -> (Value, Value, Value) {
    let exit = result_block(b);
    let x = Operand::new(b, m, se);
    let invalid = unsupported(b, m, se);
    let ie = b.ins().iconst(types::I32, INVALID);
    let indefinite = qnan(b);
    return_if(b, exit, invalid, indefinite, ie);
    let nan = is_nan(b, m, se);
    let quiet = b.ins().bor_imm_u(m, QUIET_BIT);
    let snan = signaling(b, m, se);
    let flags = flag(b, snan, INVALID);
    return_if(b, exit, nan, (quiet, se), flags);
    let zero = is_zero(b, m, se);
    let none = b.ins().iconst(types::I32, 0);
    return_if(b, exit, zero, (m, se), none);
    let neg = b.ins().icmp_imm_s(IntCC::NotEqual, x.sign, 0);
    return_if(b, exit, neg, indefinite, ie);
    let infinity = is_inf(b, m, se);
    return_if(b, exit, infinity, (m, se), none);

    let sub = denormal(b, m, se);
    let flags = flag(b, sub, DENORMAL);
    let (m, e) = normalize_f80(b, m, x.e);
    let odd = b.ins().band_imm_u(e, 1);
    let odd = b.ins().icmp_imm_s(IntCC::NotEqual, odd, 0);
    let m = b.ins().uextend(types::I128, m);
    let n1 = b.ins().ishl_imm_u(m, 64);
    let n2 = b.ins().ishl_imm_u(m, 63);
    let n = b.ins().select(odd, n1, n2);
    let (mant, rem) = root(b, n);
    let q = b.ins().uextend(types::I128, mant);
    let guard = b.ins().icmp(IntCC::UnsignedGreaterThan, rem, q);
    let zero = zero128(b);
    let sticky = b.ins().icmp(IntCC::NotEqual, rem, zero);
    let tail = extra(b, guard, sticky);
    let e = b.ins().sshr_imm_u(e, 1);
    let exp = b.ins().iadd_imm_s(e, BIAS);
    Wide {
        sign: x.sign,
        exp,
        mant,
        tail,
    }
    .pack(b, cw, exit, flags);
    finish(b, exit)
}
