//! Integer-only conversions between ext80, binary32/64 and signed integers.
use super::{F80_INT_BIT, round, softfloat};
use crate::lifter::Lifter;
use cranelift::prelude::*;
use iced_x86::Instruction;

/// An IEEE interchange format, for conversions to and from the x87's own.
#[derive(Copy, Clone)]
pub(super) struct FloatFormat {
    fraction_bits: i64,
    /// The all-ones exponent field of infinities and NaNs.
    special_exponent: i64,
}

impl FloatFormat {
    pub(super) const SINGLE: Self = Self {
        fraction_bits: 23,
        special_exponent: 0xFF,
    };
    pub(super) const DOUBLE: Self = Self {
        fraction_bits: 52,
        special_exponent: 0x7FF,
    };
    const X87_BIAS: i64 = 16383;
    /// Fraction bits of an x87 significand, whose integer bit is explicit.
    const X87_FRACTION_BITS: i64 = 63;

    /// The x87 exponent field of a normal number less this format's.
    const fn rebias(self) -> i64 {
        Self::X87_BIAS - self.special_exponent / 2
    }

    /// Low significand bits an x87 value has over this format.
    const fn dropped_bits(self) -> i64 {
        Self::X87_FRACTION_BITS - self.fraction_bits
    }

    const fn fraction_mask(self) -> i64 {
        (1 << self.fraction_bits) - 1
    }

    const fn sign_shift(self) -> i64 {
        self.fraction_bits + self.special_exponent.count_ones() as i64
    }
}

impl<'a> Lifter<'a> {
    /// Narrow directly to the destination precision, including subnormals.
    /// Return status separately so a faulting store cannot publish it.
    pub(super) fn f80_to_float(
        &mut self,
        mant: Value,
        se: Value,
        format: FloatFormat,
    ) -> round::Rounded {
        let cw = self.fpu_control();
        let b = &mut self.builder;
        let rc = round::mode(b, cw);
        let sign = b.ins().ushr_imm_u(se, 15);
        let sign64 = b.ins().uextend(types::I64, sign);
        let sign_bit = b.ins().ishl_imm_u(sign64, format.sign_shift());
        let exp = b.ins().band_imm_u(se, 0x7fff);
        let e = b.ins().iadd_imm_s(exp, -format.rebias());
        let one = b.ins().iconst(types::I32, 1);
        let scale = b.ins().smax(e, one);
        let extra = b.ins().isub(scale, e);
        let shift = b.ins().iadd_imm_s(extra, format.dropped_bits());
        let zero = b.ins().iconst(types::I64, 0);
        let r = round::shift_round(b, mant, zero, shift, sign, rc);
        let base = b.ins().iadd_imm_s(scale, -1);
        let base = b.ins().uextend(types::I64, base);
        let field = b.ins().ishl_imm_u(base, format.fraction_bits);
        let magnitude = b.ins().iadd(field, r.value);
        let inf = format.special_exponent << format.fraction_bits;
        let overflow = b
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, magnitude, inf);
        // A large ext80 exponent can wrap when packed into a binary64.
        let outside =
            b.ins()
                .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, e, format.special_exponent);
        let overflow = b.ins().bor(overflow, outside);
        let to_inf = round::to_infinity(b, rc, sign);
        let inc = b.ins().uextend(types::I64, to_inf);
        let limit = b.ins().iadd_imm_s(inc, inf - 1);
        let magnitude = b.ins().select(overflow, limit, magnitude);
        let ov = round::flag(b, to_inf, round::C1);
        let ov = b.ins().bor_imm_u(ov, round::OVERFLOW | round::INEXACT);
        let subnormal = b.ins().icmp_imm_s(IntCC::NotEqual, extra, 0);
        let drop = b.ins().iconst(types::I32, format.dropped_bits());
        let unbounded = round::shift_round(b, mant, zero, drop, sign, rc);
        let carried = b.ins().ushr_imm_u(unbounded.value, format.fraction_bits + 1);
        let carried = b.ins().icmp_imm_s(IntCC::NotEqual, carried, 0);
        let tiny = round::tiny_after_rounding(b, subnormal, e, carried);
        let inexact = b.ins().icmp_imm_s(IntCC::NotEqual, r.flags, 0);
        let underflow = b.ins().band(tiny, inexact);
        let uf = round::flag(b, underflow, round::UNDERFLOW);
        let flags = b.ins().bor(uf, r.flags);
        let flags = b.ins().select(overflow, ov, flags);

        let special = b.ins().icmp_imm_s(IntCC::Equal, exp, 0x7fff);
        let nan = b.ins().icmp_imm_s(IntCC::NotEqual, mant, F80_INT_BIT);
        let quiet = 1 << (format.fraction_bits - 1);
        let frac = b.ins().ushr_imm_u(mant, format.dropped_bits());
        let frac = b.ins().band_imm_u(frac, format.fraction_mask());
        let payload = b.ins().bor_imm_u(frac, quiet);
        let payload = b.ins().select(nan, payload, zero);
        let special_bits = b.ins().bor_imm_u(payload, inf);
        let magnitude = b.ins().select(special, special_bits, magnitude);
        let bits = b.ins().bor(sign_bit, magnitude);
        let unsupported = softfloat::unsupported(b, mant, se);
        let indefinite = b
            .ins()
            .iconst(types::I64, (1_i64 << format.sign_shift()) | inf | quiet);
        let value = b.ins().select(unsupported, indefinite, bits);
        let invalid = softfloat::signaling(b, mant, se);
        let invalid = b.ins().bor(invalid, unsupported);
        let ie = round::flag(b, invalid, round::INVALID);
        let special = b.ins().bor(special, unsupported);
        let flags = b.ins().select(special, ie, flags);
        round::Rounded { value, flags }
    }

    /// Only a standalone FLD quiets NaNs here. Arithmetic must choose
    /// between the original payloads before quieting its result.
    pub(super) fn float_to_f80(
        &mut self,
        bits: Value,
        format: FloatFormat,
        load: bool,
    ) -> (Value, Value) {
        let sign = self.builder.ins().ushr_imm_u(bits, format.sign_shift());
        let sign = self.builder.ins().band_imm_u(sign, 1);
        let exp64 = self.builder.ins().ushr_imm_u(bits, format.fraction_bits);
        let exp64 = self
            .builder
            .ins()
            .band_imm_u(exp64, format.special_exponent);
        let frac = self.builder.ins().band_imm_u(bits, format.fraction_mask());

        let frac_sh = self.builder.ins().ishl_imm_u(frac, format.dropped_bits());
        let int_bit = self.builder.ins().iconst(types::I64, F80_INT_BIT);
        let mant_normal = self.builder.ins().bor(int_bit, frac_sh);

        let is_exp_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, exp64, 0);
        let is_frac_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, frac, 0);
        let is_zero = self.builder.ins().band(is_exp_zero, is_frac_zero);
        let is_subnormal = self.builder.ins().band_not(is_exp_zero, is_frac_zero);
        let is_special =
            self.builder
                .ins()
                .icmp_imm_s(IntCC::Equal, exp64, format.special_exponent);
        let de = round::flag(&mut self.builder, is_subnormal, round::DENORMAL);
        let mant_normal = if load {
            let is_nan = self.builder.ins().band_not(is_special, is_frac_zero);
            let quiet_mask = 1 << (format.fraction_bits - 1);
            let quiet_bit = self.builder.ins().band_imm_u(frac, quiet_mask);
            let signaling = self.builder.ins().icmp_imm_s(IntCC::Equal, quiet_bit, 0);
            let signaling = self.builder.ins().band(signaling, is_nan);
            let ie = round::flag(&mut self.builder, signaling, round::INVALID);
            let flags = self.builder.ins().bor(ie, de);
            self.fpu_record(flags);
            let quiet = self
                .builder
                .ins()
                .bor_imm_u(mant_normal, softfloat::QUIET_BIT);
            self.builder.ins().select(is_nan, quiet, mant_normal)
        } else {
            self.fpu_record(de);
            mant_normal
        };

        // Subnormal: normalise the fraction's top bit to bit 63, which `clz` counts from.
        let clz = self.builder.ins().clz(frac);
        let mant_sub = self.builder.ins().ishl(frac, clz);
        let exp80_sub = {
            let base = self
                .builder
                .ins()
                .iconst(types::I64, format.rebias() + format.dropped_bits() + 1);
            self.builder.ins().isub(base, clz)
        };

        let exp80_normal = self.builder.ins().iadd_imm_s(exp64, format.rebias());
        let special_exp = self.builder.ins().iconst(types::I64, 0x7FFF);
        let zero_val = self.builder.ins().iconst(types::I64, 0);
        let exp80 = self
            .builder
            .ins()
            .select(is_special, special_exp, exp80_normal);
        let exp80 = self.builder.ins().select(is_subnormal, exp80_sub, exp80);
        let exp80 = self.builder.ins().select(is_zero, zero_val, exp80);
        let mant = self
            .builder
            .ins()
            .select(is_subnormal, mant_sub, mant_normal);
        let mant = self.builder.ins().select(is_zero, zero_val, mant);

        let sign15 = self.builder.ins().ishl_imm_u(sign, 15);
        let se = self.builder.ins().bor(sign15, exp80);
        let se = self.builder.ins().ireduce(types::I32, se);
        (mant, se)
    }

    /// Convert a signed 64-bit integer to a raw 80-bit value; exact.
    pub(super) fn i64_to_f80(&mut self, v: Value) -> (Value, Value) {
        let is_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, v, 0);
        let neg = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, v, 0);
        // `i64::MIN` wraps to 2^63, the correct magnitude.
        let negated = self.builder.ins().ineg(v);
        let mag = self.builder.ins().select(neg, negated, v);

        let lz = self.builder.ins().clz(mag);
        let mant_norm = self.builder.ins().ishl(mag, lz);
        // Unbiased exponent of the integer bit = 63 - lz; biased += 16383.
        let bias = self.builder.ins().iconst(types::I64, 16383 + 63);
        let exp = self.builder.ins().isub(bias, lz);

        let sign_i64 = self.builder.ins().uextend(types::I64, neg);
        let sign15 = self.builder.ins().ishl_imm_u(sign_i64, 15);
        let se = self.builder.ins().bor(sign15, exp);
        let se = self.builder.ins().ireduce(types::I32, se);

        let zero = self.builder.ins().iconst(types::I64, 0);
        let mant = self.builder.ins().select(is_zero, zero, mant_norm);
        let se = {
            let se_zero = self.builder.ins().iconst(types::I32, 0);
            self.builder.ins().select(is_zero, se_zero, se)
        };
        (mant, se)
    }

    pub(super) fn fpu_round_magnitude(
        &mut self,
        mant: Value,
        se: Value,
        truncate: bool,
    ) -> round::Rounded {
        let rc = if truncate {
            self.builder.ins().iconst(types::I32, round::TRUNCATE)
        } else {
            let cw = self.fpu_control();
            round::mode(&mut self.builder, cw)
        };
        let b = &mut self.builder;
        let sign = b.ins().ushr_imm_u(se, 15);
        let exp = b.ins().band_imm_u(se, 0x7fff);
        let unit = b.ins().iconst(
            types::I32,
            FloatFormat::X87_BIAS + FloatFormat::X87_FRACTION_BITS,
        );
        let shift = b.ins().isub(unit, exp);
        let zero = b.ins().iconst(types::I32, 0);
        let shift = b.ins().smax(shift, zero);
        let tail = b.ins().iconst(types::I64, 0);
        round::shift_round(b, mant, tail, shift, sign, rc)
    }

    /// Test the rounded magnitude against the signed destination range.
    /// The indefinite is the minimum at that width, even for narrow stores.
    pub(super) fn f80_to_int(
        &mut self,
        mant: Value,
        se: Value,
        truncate: bool,
        width: u32,
    ) -> round::Rounded {
        let r = self.fpu_round_magnitude(mant, se, truncate);
        let b = &mut self.builder;
        let sign = b.ins().ushr_imm_u(se, 15);
        let neg = b.ins().icmp_imm_s(IntCC::NotEqual, sign, 0);
        let minus = b.ins().ineg(r.value);
        let signed = b.ins().select(neg, minus, r.value);
        let min = 1_i64 << (width - 1);
        let sign = b.ins().uextend(types::I64, sign);
        let limit = b.ins().iadd_imm_s(sign, min.wrapping_sub(1));
        let too_large = b.ins().icmp(IntCC::UnsignedGreaterThan, r.value, limit);
        let exp = b.ins().band_imm_u(se, 0x7fff);
        let overflow =
            b.ins()
                .icmp_imm_s(IntCC::UnsignedGreaterThan, exp, FloatFormat::X87_BIAS + 63);
        let invalid = softfloat::unsupported(b, mant, se);
        let invalid = b.ins().bor(invalid, overflow);
        let invalid = b.ins().bor(invalid, too_large);
        let indefinite = b.ins().iconst(types::I64, min);
        let value = b.ins().select(invalid, indefinite, signed);
        let ie = b.ins().iconst(types::I32, round::INVALID);
        let flags = b.ins().select(invalid, ie, r.flags);
        round::Rounded { value, flags }
    }

    /// FXTRACT - replace `ST(0)` with its unbiased exponent, then push its significand, scaled to `[1, 2)`.
    pub(in crate::arch::x86_64::semantics) fn handle_fxtract(
        &mut self,
        _: &Instruction,
    ) -> crate::Result<()> {
        let (m, se) = self.fpu_read_st(0);
        let b = &mut self.builder;
        let sign = b.ins().band_imm_u(se, 0x8000);
        let field = b.ins().band_imm_u(se, 0x7fff);
        // Exponent zero has the scale of one, with leading zeros below it.
        let one = b.ins().iconst(types::I32, 1);
        let scale = b.ins().umax(field, one);
        let leading = b.ins().clz(m);
        let fraction = b.ins().ishl(m, leading);
        let fraction_se = b.ins().bor_imm_u(sign, FloatFormat::X87_BIAS);
        let leading = b.ins().ireduce(types::I32, leading);
        let exponent = b.ins().isub(scale, leading);
        let exponent = b.ins().iadd_imm_s(exponent, -FloatFormat::X87_BIAS);
        let exponent = b.ins().sextend(types::I64, exponent);
        let (exp_m, exp_se) = self.i64_to_f80(exponent);

        // Zero has the exponent -inf and infinity +inf. Both are their own
        // significand. A NaN fills both registers.
        let b = &mut self.builder;
        let special = b.ins().icmp_imm_s(IntCC::Equal, field, 0x7fff);
        let zero = b.ins().icmp_imm_s(IntCC::Equal, m, 0);
        let nan = softfloat::is_nan(b, m, se);
        let quiet = b.ins().bor_imm_u(m, softfloat::QUIET_BIT);
        let own = b.ins().select(nan, quiet, m);
        let itself = b.ins().bor(special, zero);
        let fraction = b.ins().select(itself, own, fraction);
        let fraction_se = b.ins().select(itself, se, fraction_se);
        let infinity = b.ins().iconst(types::I64, F80_INT_BIT);
        let limit = b.ins().select(nan, quiet, infinity);
        let plus = b.ins().iconst(types::I32, 0x7fff);
        let minus = b.ins().iconst(types::I32, 0xffff);
        let limit_se = b.ins().select(zero, minus, plus);
        let limit_se = b.ins().select(nan, se, limit_se);
        let exp_m = b.ins().select(itself, limit, exp_m);
        let exp_se = b.ins().select(itself, limit_se, exp_se);

        let snan = softfloat::signaling(b, m, se);
        let sub = softfloat::denormal(b, m, se);
        let ie = round::flag(b, snan, round::INVALID);
        let de = round::flag(b, sub, round::DENORMAL);
        let ze = round::flag(b, zero, round::DIV_ZERO);
        let flags = b.ins().bor(ie, de);
        let flags = b.ins().bor(flags, ze);
        let bad = softfloat::unsupported(b, m, se);
        let invalid = b.ins().iconst(types::I32, round::INVALID);
        let flags = b.ins().select(bad, invalid, flags);
        let exponent = self.fpu_indefinite_if(bad, (exp_m, exp_se));
        let fraction = self.fpu_indefinite_if(bad, (fraction, fraction_se));
        let out_of_range = self.builder.ins().iconst(types::I8, 0);
        self.fpu_replace_and_push(out_of_range, (m, se), exponent, fraction, flags);
        Ok(())
    }

    pub(in crate::arch::x86_64::semantics) fn handle_frndint(
        &mut self,
        _: &Instruction,
    ) -> crate::Result<()> {
        let (m, se) = self.fpu_read_st(0);
        let r = self.fpu_round_magnitude(m, se, false);
        let (rounded, rounded_se) = self.i64_to_f80(r.value);
        let b = &mut self.builder;
        let sign = b.ins().band_imm_u(se, 0x8000);
        let rounded_se = b.ins().band_imm_u(rounded_se, 0x7fff);
        let rounded_se = b.ins().bor(rounded_se, sign);
        let exp = b.ins().band_imm_u(se, 0x7fff);
        let integral = b.ins().icmp_imm_s(
            IntCC::UnsignedGreaterThanOrEqual,
            exp,
            FloatFormat::X87_BIAS + 63,
        );
        let snan = softfloat::signaling(b, m, se);
        let quiet = b.ins().bor_imm_u(m, softfloat::QUIET_BIT);
        let original = b.ins().select(snan, quiet, m);
        let result = b.ins().select(integral, original, rounded);
        let result_se = b.ins().select(integral, se, rounded_se);
        let bad = softfloat::unsupported(b, m, se);
        let (qm, qse) = softfloat::qnan(b);
        let result = b.ins().select(bad, qm, result);
        let result_se = b.ins().select(bad, qse, result_se);
        let invalid = b.ins().bor(bad, snan);
        let sub = softfloat::denormal(b, m, se);
        let de = round::flag(b, sub, round::DENORMAL);
        let flags = b.ins().bor(r.flags, de);
        let ie = b.ins().iconst(types::I32, round::INVALID);
        let flags = b.ins().select(invalid, ie, flags);
        self.fpu_record(flags);
        self.fpu_write_st_raw(0, result, result_se);
        Ok(())
    }
}
