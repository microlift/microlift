//! A64 reciprocal estimates use a fixed-point lookup, even for double precision.

use super::*;
use crate::arch::aarch64::context::DEFAULT_NAN;
use crate::core::fpenv::fpsr;

const PRECISION: i64 = 8;
const UNIT: i64 = 1 << PRECISION;
// Fixed-point numerators in Arm's RecipEstimate and RecipSqrtEstimate.
const RECIP_NUMERATOR: u32 = 1 << 19;
const RSQRT_NUMERATOR: u32 = 1 << 28;

// Index by the top nine bits of a fixed-point input in [0, 1). The leading
// one of the result is implicit. Unsigned inputs below the domain saturate.
fn estimate_table(root: bool) -> Vec<u8> {
    (0..2 * UNIT as u32)
        .map(|index| {
            let estimate = if root {
                // RecipSqrtEstimate uses twice the bin width above 1/2.
                let midpoint = if index < UNIT as u32 {
                    2 * index + 1
                } else {
                    2 * (index | 1)
                };
                // Largest b with midpoint * b^2 < 2^28, rounded from 10 bits.
                ((RSQRT_NUMERATOR - 1) / midpoint).isqrt().div_ceil(2)
            } else {
                (RECIP_NUMERATOR / (2 * index + 1)).div_ceil(2)
            };
            estimate as u8
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Format {
    ty: Type,
    fp: Type,
    fraction: i64,
    bias: i64,
}

impl Format {
    fn new(ty: Type) -> crate::Result<Self> {
        let fp = float_type(ty)?;
        let (fraction, bias) = if ty == types::I32 {
            (23, 127)
        } else {
            (52, 1023)
        };
        Ok(Self {
            ty,
            fp,
            fraction,
            bias,
        })
    }

    fn infinity(self) -> i64 {
        (2 * self.bias + 1) << self.fraction
    }

    fn sign(self) -> i64 {
        1 << (self.ty.bits() - 1)
    }
}

impl Lifter64<'_> {
    pub(in super::super) fn reciprocal_op(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
        b: Operand,
    ) -> crate::Result<()> {
        let Shape { reg, ty, lanes } = dst;
        let fmt = Format::new(ty)?;
        let mut values = Vec::with_capacity(lanes.into());
        let mut status = None;
        let control = if self.fp_environment().is_native() && !matches!(op, URECPE | URSQRTE) {
            let ctx = self.builder.use_var(self.state.context_ptr);
            self.ctx_load(types::I32, ctx, FP_ENVIRONMENT.guest_control_offset)
        } else {
            self.builder.ins().iconst(types::I32, 0)
        };
        let flush = self.builder.ins().band_imm_u(control, 1 << fpcr::FZ);
        let flush = self.builder.ins().icmp_imm_u(IntCC::NotEqual, flush, 0);
        for i in 0..lanes {
            let x = self.element(a, ty, i)?;
            let value = match op {
                URECPE | URSQRTE => self.unsigned_estimate(x, op == URSQRTE),
                FRECPE | FRSQRTE | FRECPX => {
                    let (value, flags) = self.float_estimate(op, fmt, x, control, flush);
                    if self.fp_environment().is_native() {
                        status = Some(match status {
                            None => flags,
                            Some(old) => self.builder.ins().bor(old, flags),
                        });
                    }
                    value
                }
                FRECPS | FRSQRTS | FMULX => {
                    let y = self.element(b, ty, i)?;
                    self.reciprocal_product(op, fmt, x, y, flush)
                }
                _ => return Err(unsupported(op)),
            };
            values.push(value);
        }
        if let Some(flags) = status {
            let ctx = self.builder.use_var(self.state.context_ptr);
            let offset = FP_ENVIRONMENT.guest_status_offset;
            let old = self.ctx_load(types::I32, ctx, offset);
            let flags = self.builder.ins().bor(old, flags);
            self.ctx_store(flags, ctx, offset);
        }
        self.put_lanes(reg, ty, &values);
        Ok(())
    }

    fn estimate_fraction(&mut self, index: Value, root: bool, ty: Type) -> Value {
        let symbol = if root {
            "__microlift_a64_rsqrte"
        } else {
            "__microlift_a64_recpe"
        };
        let base = self.data_constant(symbol, 1, || estimate_table(root));
        let index = self.extend_lane(index, types::I64, false);
        let ptr = self.builder.ins().iadd(base, index);
        self.builder.ins().uload8(ty, self.const_data_flags, ptr, 0)
    }

    fn unsigned_estimate(&mut self, x: Value, root: bool) -> Value {
        let shift = 32 - PRECISION - 1;
        let index = self.builder.ins().ushr_imm_u(x, shift);
        let frac = self.estimate_fraction(index, root, types::I32);
        let sig = self.builder.ins().bor_imm_u(frac, UNIT);
        let bits = self.builder.ins().ishl_imm_u(sig, shift);
        let min = if root { UNIT / 2 } else { UNIT };
        let small = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedLessThan, index, min);
        let saturated = self.builder.ins().iconst(types::I32, -1);
        self.builder.ins().select(small, saturated, bits)
    }

    /// Normalize subnormals before choosing a bin. Only FRECPE can have a
    /// subnormal result, with either one or two leading fraction bits shifted out.
    fn scaled_estimate(&mut self, fmt: Format, abs: Value, exp: Value, root: bool) -> Value {
        let Format {
            ty, fraction, bias, ..
        } = fmt;
        let zero = self.builder.ins().iconst(ty, 0);
        let one = self.builder.ins().iconst(ty, 1);
        let exp_width = i64::from(ty.bits()) - fraction - 1;
        let leading = self.builder.ins().clz(abs);
        let shift = self.builder.ins().iadd_imm_u(leading, -exp_width);
        let shift = self.builder.ins().smax(shift, zero);
        let normalized = self.builder.ins().ishl(abs, shift);
        let exp = self.builder.ins().umax(exp, one);
        let exp = self.builder.ins().isub(exp, shift);
        let top = self
            .builder
            .ins()
            .ushr_imm_u(normalized, fraction - PRECISION);
        let top = self.builder.ins().band_imm_u(top, UNIT - 1);
        let mut index = self.builder.ins().bor_imm_u(top, UNIT);
        if root {
            let parity = self.builder.ins().band_imm_u(exp, 1);
            index = self.builder.ins().ushr(index, parity);
        }
        let frac = self.estimate_fraction(index, root, ty);
        let offset = if root { 3 * bias - 1 } else { 2 * bias - 1 };
        let offset = self.builder.ins().iconst(ty, offset);
        let mut out_exp = self.builder.ins().isub(offset, exp);
        if root {
            out_exp = self.builder.ins().ushr_imm_u(out_exp, 1);
        }
        let mantissa = self.builder.ins().ishl_imm_u(frac, fraction - PRECISION);
        let exponent = self.builder.ins().ishl_imm_u(out_exp, fraction);
        let normal = self.builder.ins().bor(exponent, mantissa);
        if root {
            return normal;
        }
        let sig = self.builder.ins().bor_imm_u(mantissa, 1 << fraction);
        let shift = self.builder.ins().isub(one, out_exp);
        let denormal = self.builder.ins().ushr(sig, shift);
        let tiny = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::SignedLessThanOrEqual, out_exp, 0);
        self.builder.ins().select(tiny, denormal, normal)
    }

    fn exception_bits(&mut self, condition: Value, mask: i64) -> Value {
        let bits = self.builder.ins().bmask(types::I32, condition);
        self.builder.ins().band_imm_u(bits, mask)
    }

    /// On overflow, rounding toward zero gives the largest finite magnitude.
    fn reciprocal_overflow(&mut self, fmt: Format, x: Value, control: Value) -> Value {
        let ty = fmt.ty;
        let infinity = fmt.infinity();
        let mode = self.builder.ins().ushr_imm_u(control, i64::from(fpcr::RP));
        let mode = self.builder.ins().band_imm_u(mode, 3);
        let nearest = self.builder.ins().icmp_imm_u(IntCC::Equal, mode, 0);
        let negative = self.builder.ins().icmp_imm_u(IntCC::SignedLessThan, x, 0);
        let negative = self.builder.ins().uextend(types::I32, negative);
        let away = self.builder.ins().iadd_imm_u(negative, 1);
        let away = self.builder.ins().icmp(IntCC::Equal, mode, away);
        let to_inf = self.builder.ins().bor(nearest, away);
        let max = self.builder.ins().iconst(ty, infinity - 1);
        let increment = self.builder.ins().uextend(ty, to_inf);
        self.builder.ins().iadd(max, increment)
    }

    fn float_estimate(
        &mut self,
        op: Opcode,
        fmt: Format,
        x: Value,
        control: Value,
        flush: Value,
    ) -> (Value, Value) {
        let Format {
            ty, fraction, bias, ..
        } = fmt;
        let infinity = fmt.infinity();
        let quiet = 1 << (fraction - 1);
        let sign = self.builder.ins().band_imm_u(x, fmt.sign());
        let abs = self.builder.ins().band_imm_u(x, !fmt.sign());
        let exp = self.builder.ins().ushr_imm_u(abs, fraction);
        let nan = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, abs, infinity);
        let signaling =
            self.builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedLessThan, abs, infinity | quiet);
        let signaling = self.builder.ins().band(nan, signaling);
        let mut flags = self.exception_bits(signaling, 1 << fpsr::IOC);
        let default = self.builder.ins().iconst(ty, infinity | quiet);
        let payload = self.builder.ins().bor_imm_u(x, quiet);
        let dn = self.builder.ins().band_imm_u(control, 1 << DEFAULT_NAN);
        let nan_value = self.builder.ins().select(dn, default, payload);
        let zero = self.builder.ins().icmp_imm_u(IntCC::Equal, abs, 0);
        let zero_exp = self.builder.ins().icmp_imm_u(IntCC::Equal, exp, 0);
        let flushed = self.builder.ins().band(flush, zero_exp);
        let input_denormal = self.builder.ins().band_not(flushed, zero);
        let idc = self.exception_bits(input_denormal, 1 << fpsr::IDC);
        flags = self.builder.ins().bor(flags, idc);
        if op == FRECPX {
            let exp = self.builder.ins().band_imm_u(abs, infinity);
            let inverted = self.builder.ins().bxor_imm_u(exp, infinity);
            let max = self.builder.ins().iconst(ty, infinity - (1 << fraction));
            let result = self.builder.ins().select(zero_exp, max, inverted);
            let result = self.builder.ins().bor(result, sign);
            return (self.builder.ins().select(nan, nan_value, result), flags);
        }

        let zero = self.builder.ins().bor(zero, flushed);
        let dzc = self.exception_bits(zero, 1 << fpsr::DZC);
        flags = self.builder.ins().bor(flags, dzc);
        let inf = self.builder.ins().icmp_imm_u(IntCC::Equal, abs, infinity);
        let mut value = self.scaled_estimate(fmt, abs, exp, op == FRSQRTE);
        value = self.builder.ins().select(inf, sign, value);
        if op == FRSQRTE {
            let negative = self.builder.ins().icmp_imm_u(IntCC::SignedLessThan, x, 0);
            let special = self.builder.ins().bor(nan, zero);
            let invalid = self.builder.ins().band_not(negative, special);
            let ioc = self.exception_bits(invalid, 1 << fpsr::IOC);
            flags = self.builder.ins().bor(flags, ioc);
            value = self.builder.ins().select(invalid, default, value);
        } else {
            let tiny =
                self.builder
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedLessThan, abs, 1 << (fraction - 2));
            let overflow = self.builder.ins().band_not(tiny, zero);
            let ofc = self.exception_bits(overflow, (1 << fpsr::OFC) | (1 << fpsr::IXC));
            flags = self.builder.ins().bor(flags, ofc);
            let saturated = self.reciprocal_overflow(fmt, x, control);
            value = self.builder.ins().select(overflow, saturated, value);

            let large =
                self.builder
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, exp, 2 * bias - 1);
            let finite = self
                .builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedLessThan, abs, infinity);
            let underflow = self.builder.ins().band(large, finite);
            let underflow = self.builder.ins().band(underflow, flush);
            let ufc = self.exception_bits(underflow, 1 << fpsr::UFC);
            flags = self.builder.ins().bor(flags, ufc);
            value = self.builder.ins().select(underflow, sign, value);
            value = self.builder.ins().bor(value, sign);
        }
        let signed_inf = self.builder.ins().bor_imm_u(sign, infinity);
        value = self.builder.ins().select(zero, signed_inf, value);
        (self.builder.ins().select(nan, nan_value, value), flags)
    }

    /// Replace only the infinity in a zero-times-infinity pair. Leaving
    /// the other operand intact lets hardware report a flushed input.
    fn mask_infinity(&mut self, fmt: Format, x: Value, y: Value, flush: Value) -> (Value, Value) {
        let abs = self.builder.ins().band_imm_u(x, !fmt.sign());
        let inf = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::Equal, abs, fmt.infinity());
        let other = self.builder.ins().band_imm_u(y, !fmt.sign());
        let zero = self.builder.ins().icmp_imm_u(IntCC::Equal, other, 0);
        let sub = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedLessThan, other, 1 << fmt.fraction);
        let flushed = self.builder.ins().band(flush, sub);
        let zero = self.builder.ins().bor(zero, flushed);
        let mask = self.builder.ins().band(inf, zero);
        let one = self.builder.ins().iconst(fmt.ty, fmt.bias << fmt.fraction);
        (self.builder.ins().select(mask, one, x), mask)
    }

    fn reciprocal_product(
        &mut self,
        op: Opcode,
        fmt: Format,
        x: Value,
        y: Value,
        flush: Value,
    ) -> Value {
        let ty = fmt.ty;
        let fp = fmt.fp;
        let (a, mask_a) = self.mask_infinity(fmt, x, y, flush);
        let (b, mask_b) = self.mask_infinity(fmt, y, x, flush);
        let rhs = self.v_cast(b, fp);
        if op == FMULX {
            let lhs = self.v_cast(a, fp);
            let product = self.builder.ins().fmul(lhs, rhs);
            let product = self.fix_nan(product, &[lhs, rhs], ty);
            let product = self.v_cast(product, ty);
            let special = self.builder.ins().bor(mask_a, mask_b);
            let signs = self.builder.ins().bxor(x, y);
            let sign = self.builder.ins().band_imm_u(signs, fmt.sign());
            let two = self
                .builder
                .ins()
                .bor_imm_u(sign, (fmt.bias + 1) << fmt.fraction);
            return self.builder.ins().select(special, two, product);
        }

        let neg = self.builder.ins().bxor_imm_u(a, fmt.sign());
        let lhs = self.v_cast(neg, fp);
        let value = if op == FRECPS {
            let two = self.float_constant(fp, 2.0);
            self.builder.ins().fma(lhs, rhs, two)
        } else {
            // (3 - x*y)/2 rounds once. For finite |x| >= 1, halve x
            // exactly before the FMA to avoid intermediate overflow. Below
            // one, the FMA cannot overflow and its result halves exactly.
            let abs = self.builder.ins().band_imm_u(a, !fmt.sign());
            let large = self.builder.ins().icmp_imm_u(
                IntCC::UnsignedGreaterThanOrEqual,
                abs,
                fmt.bias << fmt.fraction,
            );
            let finite =
                self.builder
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedLessThan, abs, fmt.infinity());
            let pre = self.builder.ins().band(large, finite);
            let half = self.builder.ins().iadd_imm_u(neg, -(1 << fmt.fraction));
            let factor = self.builder.ins().select(pre, half, neg);
            let factor = self.v_cast(factor, fp);
            let three = self.float_constant(fp, 3.0);
            let half_three = self.float_constant(fp, 1.5);
            let addend = self.builder.ins().select(pre, half_three, three);
            let result = self.builder.ins().fma(factor, rhs, addend);
            let one = self.float_constant(fp, 1.0);
            let half = self.float_constant(fp, 0.5);
            let scale = self.builder.ins().select(pre, one, half);
            self.builder.ins().fmul(result, scale)
        };
        self.fix_nan(value, &[lhs, rhs], ty)
    }
}
