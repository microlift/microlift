//! Packed BCD: eighteen digits, least significant first, then a sign byte.
use super::{round, softfloat};
use crate::lifter::Lifter;
use cranelift::prelude::*;
use iced_x86::Instruction;

/// The bytes above the low quadword: the top digit pair and the sign.
const HIGH_OFFSET: i32 = 8;
const LOW_PAIRS: i64 = 8;
const SIGN: i64 = 1 << 15;
const LARGEST: i64 = 999_999_999_999_999_999;
const LOW_DIGITS_SCALE: i64 = 10_000_000_000_000_000;
/// The packed BCD indefinite, as its high word and low quadword.
const INDEFINITE: (i64, i64) = (0xffff, 0xc000_0000_0000_0000_u64 as i64);

/// `(width, mask, radix)`: each step joins neighbouring fields of `width`
/// bits, the upper of which counts in units of `radix`.
const JOIN_STEPS: [(i64, i64, i64); 4] = [
    (4, 0x0f0f_0f0f_0f0f_0f0f, 10),
    (8, 0x00ff_00ff_00ff_00ff, 100),
    (16, 0x0000_ffff_0000_ffff, 10_000),
    (32, 0xffff_ffff, 100_000_000),
];

/// The value of sixteen packed digits.
fn join_digits(b: &mut FunctionBuilder, mut v: Value) -> Value {
    for (width, mask, radix) in JOIN_STEPS {
        let upper = b.ins().ushr_imm_u(v, width);
        let upper = b.ins().band_imm_u(upper, mask);
        let excess = b.ins().imul_imm_s(upper, (1 << width) - radix);
        v = b.ins().isub(v, excess);
    }
    v
}

/// Split off the lowest two digits, packed into a byte.
fn split_pair(b: &mut FunctionBuilder, v: Value) -> (Value, Value) {
    let hundred = b.ins().iconst(types::I64, 100);
    let ten = b.ins().iconst(types::I64, 10);
    let rest = b.ins().udiv(v, hundred);
    let whole = b.ins().imul(rest, hundred);
    let pair = b.ins().isub(v, whole);
    let tens = b.ins().udiv(pair, ten);
    let excess = b.ins().imul_imm_s(tens, 16 - 10);
    (rest, b.ins().iadd(pair, excess))
}

impl<'a> Lifter<'a> {
    /// FBLD - push a packed BCD integer, exactly. Zero keeps its sign.
    pub(in crate::arch::x86_64::semantics) fn handle_fbld(
        &mut self,
        instruction: &Instruction,
    ) -> crate::Result<()> {
        let ptr = self.get_mem_ptr(instruction, 0)?;
        let flags = self.guest_flags;
        let low = self.builder.ins().load(types::I64, flags, ptr, 0);
        let high = self.builder.ins().load(types::I16, flags, ptr, HIGH_OFFSET);
        let b = &mut self.builder;
        let high = b.ins().uextend(types::I64, high);
        let top = b.ins().band_imm_u(high, 0xff);
        let top = join_digits(b, top);
        let top = b.ins().imul_imm_s(top, LOW_DIGITS_SCALE);
        let low = join_digits(b, low);
        let magnitude = b.ins().iadd(top, low);
        let sign = b.ins().band_imm_u(high, SIGN);
        let sign = b.ins().ireduce(types::I32, sign);
        let (m, se) = self.i64_to_f80(magnitude);
        let se = self.builder.ins().bor(se, sign);
        self.fpu_push_raw(m, se);
        Ok(())
    }

    /// FBSTP - round `ST(0)` to an integer, store it as packed BCD and pop.
    pub(in crate::arch::x86_64::semantics) fn handle_fbstp(
        &mut self,
        instruction: &Instruction,
    ) -> crate::Result<()> {
        let ((m, se), empty) = self.fpu_source(0);
        let rounded = self.fpu_round_magnitude(m, se, false);
        let b = &mut self.builder;
        // Infinities, NaNs and larger exponents keep a significand past the limit.
        let too_large = b
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThan, rounded.value, LARGEST);
        let unsupported = softfloat::unsupported(b, m, se);
        let invalid = b.ins().bor(too_large, unsupported);

        let mut rest = rounded.value;
        let mut low = b.ins().iconst(types::I64, 0);
        for i in 0..LOW_PAIRS {
            let (next, pair) = split_pair(b, rest);
            let placed = b.ins().ishl_imm_u(pair, i * 8);
            low = b.ins().bor(low, placed);
            rest = next;
        }
        let (_, top) = split_pair(b, rest);
        let sign = b.ins().band_imm_u(se, SIGN);
        let sign = b.ins().uextend(types::I64, sign);
        let high = b.ins().bor(top, sign);

        let indefinite_high = b.ins().iconst(types::I64, INDEFINITE.0);
        let indefinite_low = b.ins().iconst(types::I64, INDEFINITE.1);
        let high = b.ins().select(invalid, indefinite_high, high);
        let low = b.ins().select(invalid, indefinite_low, low);
        let ie = b.ins().iconst(types::I32, round::INVALID);
        let status = b.ins().select(invalid, ie, rounded.flags);

        let ptr = self.get_mem_ptr(instruction, 0)?;
        let flags = self.guest_flags;
        self.builder.ins().store(flags, low, ptr, 0);
        self.builder.ins().istore16(flags, high, ptr, HIGH_OFFSET);
        self.fpu_record(status);
        self.fpu_record_empty(empty);
        self.fpu_pop();
        Ok(())
    }
}
