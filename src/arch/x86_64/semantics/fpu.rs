//! x87 FPU instruction semantics.
//!
//! The stack lives in the [`RegisterContext`] (computed pointers off a runtime `TOP`), not SSA, so no entry/exit sync is needed.
//! Registers are raw 80-bit `(mant: i64, se: i32)` pairs; arithmetic goes through the bit-exact
//! [`crate::arch::x86_64::semantics::softfloat`] kernels. Memory stores round from the raw significand.

use super::helpers::size_to_type;
use crate::MicroliftError;
use crate::arch::x86_64::context::{RegisterContext, X87_CW_RESET};
use crate::arch::x86_64::semantics::softfloat::{self, F80Kernel};
use crate::lifter::{Lifter, X86Flag};
use cranelift::prelude::*;
use iced_x86::{Instruction, MemorySize, OpKind};

/// Binary x87 arithmetic ops, so one handler covers `FADD`/`FSUB`/`FSUBR`/`FMUL`/`FDIV`/`FDIVR` and their popping forms.
#[derive(Clone, Copy)]
pub(super) enum FpuOp {
    Add,
    Sub,
    /// Reverse subtract: `dst = src - dst`.
    Subr,
    Mul,
    Div,
    /// Reverse divide: `dst = src / dst`.
    Divr,
}

/// A raw 80-bit x87 value in IR: `(mantissa: i64, sign_exp: i32)`.
type F80 = (Value, Value);

// Status-word condition-code bit positions.
const SW_C0: i64 = 1 << 8;
const SW_C1: i64 = 1 << 9;
const SW_C2: i64 = 1 << 10;
const SW_C3: i64 = 1 << 14;
const SW_CC_MASK: i64 = SW_C0 | SW_C1 | SW_C2 | SW_C3;

/// Significand with only the explicit integer bit set: the mantissa of `1.0` (biased exponent `0x3FFF`).
const F80_INT_BIT: i64 = 0x8000_0000_0000_0000u64 as i64;

impl<'a> Lifter<'a> {
    fn fpu_ctx_ptr(&mut self) -> Value {
        self.builder.use_var(self.state.context_ptr)
    }

    fn fpu_load_top(&mut self) -> Value {
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_top) as i32;
        let t = self.ctx_load(types::I16, ctx, off);
        self.builder.ins().uextend(types::I32, t)
    }

    /// Store a new top-of-stack pointer (only the low 3 bits matter).
    fn fpu_store_top(&mut self, top: Value) {
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_top) as i32;
        let t16 = self.builder.ins().ireduce(types::I16, top);
        self.ctx_store(t16, ctx, off);
    }

    fn fpu_clear_c1(&mut self) {
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, off);
        let cleared = self.builder.ins().band_imm_u(sw, !SW_C1);
        self.ctx_store(cleared, ctx, off);
    }

    fn fpu_st_ptr(&mut self, i: u32) -> Value {
        let phys = self.fpu_phys_index(i);
        self.fpu_phys_ptr(phys)
    }

    fn fpu_phys_index(&mut self, i: u32) -> Value {
        let top = self.fpu_load_top();
        let raw = self.builder.ins().iadd_imm_s(top, i as i64);
        self.builder.ins().band_imm_u(raw, 7)
    }

    /// Pointer to physical slot `phys` (`I32`, 0-7), for computed slots.
    fn fpu_phys_ptr(&mut self, phys: Value) -> Value {
        let byte_off = self.builder.ins().imul_imm_s(phys, 16);
        let byte_off = self.builder.ins().uextend(types::I64, byte_off);
        let ctx = self.fpu_ctx_ptr();
        let fpr_off = std::mem::offset_of!(RegisterContext, fpr) as i64;
        let base = self.builder.ins().iadd_imm_s(ctx, fpr_off);
        self.builder.ins().iadd(base, byte_off)
    }

    fn fpu_read_st_raw(&mut self, i: u32) -> (Value, Value) {
        let p = self.fpu_st_ptr(i);
        let x87 = self.x87_flags();
        let mant = self.builder.ins().load(types::I64, x87, p, 0);
        let se16 = self.builder.ins().load(types::I16, x87, p, 8);
        let se = self.builder.ins().uextend(types::I32, se16);
        (mant, se)
    }

    fn fpu_write_st_raw(&mut self, i: u32, mant: Value, se: Value) {
        let p = self.fpu_st_ptr(i);
        self.fpu_write_ptr_raw(p, mant, se);
    }

    fn fpu_write_phys_raw(&mut self, phys: Value, mant: Value, se: Value) {
        let p = self.fpu_phys_ptr(phys);
        self.fpu_write_ptr_raw(p, mant, se);
    }

    fn fpu_write_ptr_raw(&mut self, p: Value, mant: Value, se: Value) {
        let x87 = self.x87_flags();
        let se16 = self.builder.ins().ireduce(types::I16, se);
        self.builder.ins().store(x87, mant, p, 0);
        self.builder.ins().store(x87, se16, p, 8);
    }

    /// Push: decrement `TOP`, store into the new `ST(0)`, mark it valid in the tag word.
    fn fpu_push_raw(&mut self, mant: Value, se: Value) {
        let top = self.fpu_load_top();
        let dec = self.builder.ins().iadd_imm_s(top, -1);
        let new_top = self.builder.ins().band_imm_u(dec, 7);
        let tag = self.fpu_load_tag();
        let slot = self.builder.ins().ushr(tag, new_top);
        let full = self.builder.ins().band_imm_u(slot, 1);
        let full = self.builder.ins().icmp_imm_s(IntCC::NotEqual, full, 0);
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, off);
        let cw = self.ctx_load(types::I16, ctx, std::mem::offset_of!(RegisterContext, fpu_cw) as i32);
        let clear = self.builder.ins().band_imm_u(sw, !SW_C1);
        let fault = self.builder.ins().bor_imm_u(sw, SW_C1 | 0x41);
        let fault = self.fpu_pending_status(fault, cw);
        let sw = self.builder.ins().select(full, fault, clear);
        self.ctx_store(sw, ctx, off);

        let mask = self.builder.ins().band_imm_u(cw, 1);
        let unmasked = self.builder.ins().icmp_imm_s(IntCC::Equal, mask, 0);
        let skip = self.builder.ins().band(full, unmasked);
        let push = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.ins().brif(skip, done, &[], push, &[]);
        self.builder.switch_to_block(push);
        self.builder.seal_block(push);
        let indefinite = self.builder.ins().iconst(types::I64, 0xc000_0000_0000_0000u64 as i64);
        let special = self.builder.ins().iconst(types::I32, 0xffff);
        let mant = self.builder.ins().select(full, indefinite, mant);
        let se = self.builder.ins().select(full, special, se);
        self.fpu_store_top(new_top);
        self.fpu_write_phys_raw(new_top, mant, se);
        self.fpu_set_tag_phys(new_top, true);
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
        self.builder.seal_block(done);
    }

    fn fpu_empty(&mut self, index: u32) -> Value {
        let phys = self.fpu_phys_index(index);
        let tag = self.fpu_load_tag();
        let tag = self.builder.ins().ushr(tag, phys);
        let live = self.builder.ins().band_imm_u(tag, 1);
        self.builder.ins().icmp_imm_s(IntCC::Equal, live, 0)
    }

    /// ST(0) is implicit in arithmetic and comparisons; other stack operands
    /// come from the decoded instruction (or ST(1) in the implicit pair form).
    fn fpu_operands_empty(&mut self, inst: &Instruction) -> Value {
        let mut empty = self.fpu_empty(0);
        if inst.op_count() == 0 {
            let other = self.fpu_empty(1);
            return self.builder.ins().bor(empty, other);
        }
        for n in 0..inst.op_count() {
            let reg = inst.op_register(n);
            if inst.op_kind(n) == OpKind::Register && reg.is_st() && reg.number() != 0 {
                let other = self.fpu_empty(reg.number() as u32);
                empty = self.builder.ins().bor(empty, other);
            }
        }
        empty
    }

    fn fpu_denormal(&mut self, (mant, se): F80) -> Value {
        let exp = self.builder.ins().band_imm_u(se, 0x7fff);
        let tiny = self.builder.ins().icmp_imm_s(IntCC::Equal, exp, 0);
        let nonzero = self.builder.ins().icmp_imm_s(IntCC::NotEqual, mant, 0);
        self.builder.ins().band(tiny, nonzero)
    }

    fn fpu_register_operand(&mut self, index: u32) -> (F80, Value) {
        let value = self.fpu_read_st_raw(index);
        (value, self.fpu_denormal(value))
    }

    fn fpu_is_quiet_nan(&mut self, (mant, se): F80) -> Value {
        let exp = self.builder.ins().band_imm_u(se, 0x7fff);
        let special = self.builder.ins().icmp_imm_s(IntCC::Equal, exp, 0x7fff);
        let quiet = self.builder.ins().icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, mant, 0xc000_0000_0000_0000u64 as i64);
        self.builder.ins().band(special, quiet)
    }

    /// A signaling NaN or an unsupported explicit-integer-bit encoding.
    fn fpu_invalid_operand(&mut self, (mant, se): F80) -> Value {
        let exp = self.builder.ins().band_imm_u(se, 0x7fff);
        let nonzero = self.builder.ins().icmp_imm_s(IntCC::NotEqual, exp, 0);
        let missing_bit = self.builder.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, mant, 0);
        let unsupported = self.builder.ins().band(nonzero, missing_bit);
        let special = self.builder.ins().icmp_imm_s(IntCC::Equal, exp, 0x7fff);
        let signaling = self.builder.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, mant, i64::MIN);
        let quiet_bit = self.builder.ins().band_imm_u(mant, 1 << 62);
        let not_quiet = self.builder.ins().icmp_imm_s(IntCC::Equal, quiet_bit, 0);
        let signaling = self.builder.ins().band(signaling, not_quiet);
        let signaling = self.builder.ins().band(special, signaling);
        self.builder.ins().bor(unsupported, signaling)
    }

    fn fpu_indefinite_if(&mut self, fault: Value, (mant, se): F80) -> F80 {
        let indefinite = self.builder.ins().iconst(types::I64, 0xc000_0000_0000_0000u64 as i64);
        let special = self.builder.ins().iconst(types::I32, 0xffff);
        (self.builder.ins().select(fault, indefinite, mant),
         self.builder.ins().select(fault, special, se))
    }

    /// Record a sticky exception and return whether it blocks the normal result.
    fn fpu_exception(&mut self, raised: Value, flags: i64) -> Value {
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, off);
        let cw = self.ctx_load(types::I16, ctx, std::mem::offset_of!(RegisterContext, fpu_cw) as i32);
        let set = self.builder.ins().bor_imm_u(sw, flags);
        let set = if flags & 0x40 != 0 { self.builder.ins().band_imm_u(set, !SW_C1) } else { set };
        let set = self.fpu_pending_status(set, cw);
        let status = self.builder.ins().select(raised, set, sw);
        self.ctx_store(status, ctx, off);
        let mask = self.builder.ins().band_imm_u(cw, flags & 0x3f);
        let unmasked = self.builder.ins().icmp_imm_s(IntCC::Equal, mask, 0);
        self.builder.ins().band(raised, unmasked)
    }

    fn fpu_precision(&mut self, inexact: Value, increased: Value) {
        self.fpu_exception(inexact, 1 << 5);
        let rounded_up = self.builder.ins().band(inexact, increased);
        let ctx = self.fpu_ctx_ptr();
        let sw_off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, sw_off);
        let up = self.builder.ins().bor_imm_u(sw, SW_C1);
        let sw = self.builder.ins().select(rounded_up, up, sw);
        self.ctx_store(sw, ctx, sw_off);
    }

    fn fpu_result_precision(&mut self, packed: Value, empty: Value) {
        let inexact = self.builder.ins().band_imm_u(packed, 1 << 16);
        let inexact = self.builder.ins().icmp_imm_s(IntCC::NotEqual, inexact, 0);
        let inexact = self.builder.ins().band_not(inexact, empty);
        let up = self.builder.ins().band_imm_u(packed, 1 << 17);
        let up = self.builder.ins().icmp_imm_s(IntCC::NotEqual, up, 0);
        self.fpu_precision(inexact, up);
    }

    fn fpu_begin_result(&mut self, blocked: Value) -> Block {
        let done = self.builder.create_block();
        self.fpu_skip_result(blocked, done);
        done
    }

    fn fpu_skip_result(&mut self, blocked: Value, done: Block) {
        let write = self.builder.create_block();
        self.builder.ins().brif(blocked, done, &[], write, &[]);
        self.builder.switch_to_block(write);
        self.builder.seal_block(write);
    }

    fn fpu_end_result(&mut self, done: Block) {
        self.builder.ins().jump(done, &[]);
        self.builder.switch_to_block(done);
        self.builder.seal_block(done);
    }

    /// Pop: mark `ST(0)` empty in the tag word and increment `TOP`.
    fn fpu_pop(&mut self) {
        let top = self.fpu_load_top();
        self.fpu_set_tag_phys(top, false);
        let inc = self.builder.ins().iadd_imm_s(top, 1);
        let new_top = self.builder.ins().band_imm_u(inc, 7);
        self.fpu_store_top(new_top);
    }

    /// Load the abridged tag word as an `I32` (FXSAVE `ftw` encoding: bit `i` set = register `i` valid).
    fn fpu_load_tag(&mut self) -> Value {
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_tag) as i32;
        let t = self.ctx_load(types::I16, ctx, off);
        self.builder.ins().uextend(types::I32, t)
    }

    fn fpu_store_tag(&mut self, tag: Value) {
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_tag) as i32;
        let t16 = self.builder.ins().ireduce(types::I16, tag);
        self.ctx_store(t16, ctx, off);
    }

    fn fpu_set_tag_phys(&mut self, phys: Value, valid: bool) {
        let one = self.builder.ins().iconst(types::I32, 1);
        let bit = self.builder.ins().ishl(one, phys);
        let tag = self.fpu_load_tag();
        let new = if valid {
            self.builder.ins().bor(tag, bit)
        } else {
            self.builder.ins().band_not(tag, bit)
        };
        self.fpu_store_tag(new);
    }

    /// Resolve operand `op_index` to a stack index (`ST(n)` -> `n`).
    fn fpu_st_index(&self, instruction: &Instruction, op_index: u32) -> crate::Result<u32> {
        let reg = self.operand_register(instruction, op_index);
        if reg.is_st() {
            Ok(reg.number() as u32)
        } else {
            Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("fpu-op{}-not-st-{:?}", op_index, reg),
            })
        }
    }

    /// Return whether to round to nearest and whether directed rounding increases this magnitude.
    fn fpu_rounding(&mut self, negative: Value) -> (Value, Value) {
        let ctx = self.fpu_ctx_ptr();
        let cw = self.ctx_load(types::I16, ctx, std::mem::offset_of!(RegisterContext, fpu_cw) as i32);
        let rc = self.builder.ins().ushr_imm_u(cw, 10);
        let rc = self.builder.ins().band_imm_u(rc, 3);
        let nearest = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 0);
        let down = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 1);
        let up = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 2);
        (nearest, self.builder.ins().select(negative, down, up))
    }

    /// Round once to the memory operand's IEEE format and return its bits.
    fn f80_store_bits(&mut self, mant: Value, se: Value, ty: Type, done: Block) -> (Value, Value, Value) {
        let (fraction_bits, max_exp) = if ty == types::I32 { (23, 0xff) } else { (52, 0x7ff) };
        let sign_shift = i64::from(ty.bits() - 1);
        let drop_bits = 63 - fraction_bits;
        let sign_i32 = self.builder.ins().ushr_imm_u(se, 15);
        let sign_i32 = self.builder.ins().band_imm_u(sign_i32, 1);
        let sign = self.builder.ins().uextend(types::I64, sign_i32);
        let sign_bit = self.builder.ins().ishl_imm_u(sign, sign_shift);

        let exp80 = self.builder.ins().band_imm_u(se, 0x7FFF);
        let exp80_64 = self.builder.ins().uextend(types::I64, exp80);
        let e = self.builder.ins().iadd_imm_s(exp80_64, max_exp / 2 - 16383);

        let is_special = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::Equal, exp80_64, 0x7FFF);
        let is_zero_mant = self.builder.ins().icmp_imm_s(IntCC::Equal, mant, 0);
        let overflow = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, e, max_exp);
        let subnormal = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::SignedLessThanOrEqual, e, 0);

        // Subnormals discard an additional 1 - e bits at their fixed exponent.
        let normal_shift = self.builder.ins().iconst(types::I64, drop_bits);
        let sub_bias = self.builder.ins().iconst(types::I64, drop_bits + 1);
        let shift_sub = self.builder.ins().isub(sub_bias, e);
        let shift = self.builder.ins().select(subnormal, shift_sub, normal_shift);
        // Clamp the machine shift; the full-width rounding case is handled below.
        let too_small = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThan, shift, 63);
        let c63 = self.builder.ins().iconst(types::I64, 63);
        let sh = self.builder.ins().select(too_small, c63, shift);

        let keep = self.builder.ins().ushr(mant, sh);
        let one = self.builder.ins().iconst(types::I64, 1);
        let mask = {
            let m = self.builder.ins().ishl(one, sh);
            self.builder.ins().iadd_imm_s(m, -1)
        };
        let rem = self.builder.ins().band(mant, mask);
        let half = {
            let shm1 = self.builder.ins().iadd_imm_s(sh, -1);
            self.builder.ins().ishl(one, shm1)
        };
        let gt = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, rem, half);
        let eq = self.builder.ins().icmp(IntCC::Equal, rem, half);
        let odd = self.builder.ins().band(keep, one);
        let odd = self.builder.ins().icmp_imm_s(IntCC::NotEqual, odd, 0);
        let tie_up = self.builder.ins().band(eq, odd);
        let nearest_inc = self.builder.ins().bor(gt, tie_up);
        let zero64 = self.builder.ins().iconst(types::I64, 0);
        // At a shift of 64, exactly half ties to zero, and a larger mantissa rounds to one.
        let full_width = self.builder.ins().icmp_imm_s(IntCC::Equal, shift, 64);
        let above_half = self.builder.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, mant, i64::MIN);
        let round_min = self.builder.ins().band(full_width, above_half);
        let nearest_inc = self.builder.ins().select(too_small, round_min, nearest_inc);
        let kept = self.builder.ins().select(too_small, zero64, keep);
        let remainder = self.builder.ins().select(too_small, mant, rem);
        let inexact = self.builder.ins().icmp_imm_s(IntCC::NotEqual, remainder, 0);
        let is_neg = self.builder.ins().icmp_imm_s(IntCC::NotEqual, sign, 0);
        let (nearest, away) = self.fpu_rounding(is_neg);
        let directed_inc = self.builder.ins().band(away, inexact);
        let round_up = self.builder.ins().select(nearest, nearest_inc, directed_inc);
        let inc = self.builder.ins().uextend(types::I64, round_up);
        let keep_final = self.builder.ins().iadd(kept, inc);

        // Adding the rounded significand propagates a rounding carry into the exponent.
        let e_minus_1 = self.builder.ins().iadd_imm_s(e, -1);
        let base_exp = self.builder.ins().select(subnormal, zero64, e_minus_1);
        let exp_field = self.builder.ins().ishl_imm_u(base_exp, fraction_bits);
        let combined = self.builder.ins().iadd(exp_field, keep_final);

        let inf_bits = self.builder.ins().iconst(types::I64, max_exp << fraction_bits);
        let frac = self.builder.ins().ushr_imm_u(mant, drop_bits);
        let frac = self.builder.ins().band_imm_u(frac, (1 << fraction_bits) - 1);
        // Quiet a signaling NaN even when narrowing discards its entire payload.
        let nan = self.builder.ins().icmp_imm_u(IntCC::NotEqual, mant, i64::MIN);
        let quiet_bit = 1 << (fraction_bits - 1);
        let quiet_frac = self.builder.ins().bor_imm_u(frac, quiet_bit);
        let frac = self.builder.ins().select(nan, quiet_frac, frac);
        let special_bits = self.builder.ins().bor(inf_bits, frac);

        let to_inf = self.builder.ins().bor(nearest, away);
        let max_finite = self.builder.ins().iadd_imm_s(inf_bits, -1);
        let overflow_bits = self.builder.ins().select(to_inf, inf_bits, max_finite);
        let magnitude = self.builder.ins().select(overflow, overflow_bits, combined);
        let magnitude = self
            .builder
            .ins()
            .select(is_special, special_bits, magnitude);
        let magnitude = self.builder.ins().select(is_zero_mant, zero64, magnitude);

        let bits = self.builder.ins().bor(sign_bit, magnitude);
        // A nonzero exponent requires the explicit integer bit; masked invalid gives indefinite.
        let exp_nonzero = self.builder.ins().icmp_imm_s(IntCC::NotEqual, exp80, 0);
        let no_int_bit = self.builder.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, mant, 0);
        let unsupported = self.builder.ins().band(exp_nonzero, no_int_bit);
        let indefinite = (1i64 << sign_shift) | (max_exp << fraction_bits) | quiet_bit;
        let indefinite = self.builder.ins().iconst(types::I64, indefinite);
        let bits = self.builder.ins().select(unsupported, indefinite, bits);
        let nonfinite = self.builder.ins().bor(is_special, unsupported);
        let carried = self.builder.ins().icmp(IntCC::Equal, combined, inf_bits);
        let overflow = self.builder.ins().bor(overflow, carried);
        let overflow = self.builder.ins().band_not(overflow, nonfinite);
        let blocked = self.fpu_exception(overflow, 8);
        self.fpu_skip_result(blocked, done);

        // Determine tininess at the target precision with an unbounded exponent.
        let edge = self.builder.ins().icmp_imm_s(IntCC::Equal, e, 0);
        let near_carry = self.builder.ins().icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, mant, -(1i64 << (drop_bits - 1)));
        let directed_carry = self.builder.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, mant, -(1i64 << drop_bits));
        let directed_carry = self.builder.ins().band(away, directed_carry);
        let carry = self.builder.ins().select(nearest, near_carry, directed_carry);
        let normal_after_round = self.builder.ins().band(edge, carry);
        let tiny = self.builder.ins().band_not(subnormal, normal_after_round);
        let tiny = self.builder.ins().band_not(tiny, is_zero_mant);
        let tiny = self.builder.ins().band_not(tiny, nonfinite);
        let ctx = self.fpu_ctx_ptr();
        let cw = self.ctx_load(types::I16, ctx, std::mem::offset_of!(RegisterContext, fpu_cw) as i32);
        let mask = self.builder.ins().band_imm_u(cw, 16);
        let unmasked = self.builder.ins().icmp_imm_s(IntCC::Equal, mask, 0);
        let report_tiny = self.builder.ins().bor(unmasked, inexact);
        let underflow = self.builder.ins().band(tiny, report_tiny);
        let blocked = self.fpu_exception(underflow, 16);
        self.fpu_skip_result(blocked, done);

        let inexact = self.builder.ins().bor(inexact, overflow);
        let inexact = self.builder.ins().band_not(inexact, nonfinite);
        let increased = self.builder.ins().select(overflow, to_inf, round_up);
        (self.narrow_to(ty, bits), inexact, increased)
    }

    /// Convert an `f64` to a raw 80-bit value; exact.
    fn f64_to_f80(&mut self, val: Value) -> (Value, Value) {
        let bits = self
            .builder
            .ins()
            .bitcast(types::I64, MemFlagsData::new(), val);

        let sign = self.builder.ins().ushr_imm_u(bits, 63);
        let sign = self.builder.ins().band_imm_u(sign, 1);
        let exp64 = self.builder.ins().ushr_imm_u(bits, 52);
        let exp64 = self.builder.ins().band_imm_u(exp64, 0x7FF);
        let frac = self.builder.ins().band_imm_u(bits, 0x000F_FFFF_FFFF_FFFF);

        let frac_sh = self.builder.ins().ishl_imm_u(frac, 11);
        let int_bit = self.builder.ins().iconst(types::I64, (1u64 << 63) as i64);
        let mant_normal = self.builder.ins().bor(int_bit, frac_sh);

        let is_exp_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, exp64, 0);
        let is_frac_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, frac, 0);
        let is_zero = self.builder.ins().band(is_exp_zero, is_frac_zero);
        let is_subnormal = self.builder.ins().band_not(is_exp_zero, is_frac_zero);
        let is_special = self.builder.ins().icmp_imm_s(IntCC::Equal, exp64, 0x7FF);

        // Subnormal f64: normalise the fraction's top bit to bit 63; the integer-bit biased exponent is 15372 - clz.
        let clz = self.builder.ins().clz(frac);
        let mant_sub = self.builder.ins().ishl(frac, clz);
        let exp80_sub = {
            let base = self.builder.ins().iconst(types::I64, 15372);
            self.builder.ins().isub(base, clz)
        };

        let exp80_normal = self.builder.ins().iadd_imm_s(exp64, 15360);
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
        // FLD of binary32/64 quiets a signaling NaN; FLD m80 copies its raw bits.
        let nan = self.builder.ins().band_not(is_special, is_frac_zero);
        let quiet = self.builder.ins().bor_imm_u(mant, 1 << 62);
        let mant = self.builder.ins().select(nan, quiet, mant);

        let sign15 = self.builder.ins().ishl_imm_u(sign, 15);
        let se = self.builder.ins().bor(sign15, exp80);
        let se = self.builder.ins().ireduce(types::I32, se);
        (mant, se)
    }

    /// Convert a signed 64-bit integer to a raw 80-bit value; exact.
    fn i64_to_f80(&mut self, v: Value) -> (Value, Value) {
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

    /// Convert a raw 80-bit value to `i64`: `truncate` rounds toward zero (`FISTTP`), otherwise use the x87 rounding control.
    /// Out-of-range saturates to the integer indefinite (`0x8000_0000_0000_0000`).
    fn f80_to_i64(&mut self, mant: Value, se: Value, truncate: bool) -> (Value, Value, Value, Value) {
        let sign_sh = self.builder.ins().ushr_imm_u(se, 15);
        let sign = self.builder.ins().band_imm_u(sign_sh, 1);
        let exp80 = self.builder.ins().band_imm_u(se, 0x7FFF);
        let e = self.builder.ins().iadd_imm_s(exp80, -16383);
        let e = self.builder.ins().sextend(types::I64, e);

        // shift = 63 - e : right-shift applied to `mant` to drop the fraction.
        let c63 = self.builder.ins().iconst(types::I64, 63);
        let shift = self.builder.ins().isub(c63, e);

        let zero = self.builder.ins().iconst(types::I64, 0);
        let below_one = self.builder.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, shift, 64);
        let shifted = self.builder.ins().ushr(mant, shift);
        let trunc_mag = self.builder.ins().select(below_one, zero, shifted);
        let is_neg = self.builder.ins().icmp_imm_s(IntCC::NotEqual, sign, 0);

        let one = self.builder.ins().iconst(types::I64, 1);
        let unit = self.builder.ins().ishl(one, shift);
        let mask = self.builder.ins().iadd_imm_s(unit, -1);
        let rem = self.builder.ins().band(mant, mask);
        let rem = self.builder.ins().select(below_one, mant, rem);
        let fractional = self.builder.ins().icmp_imm_s(IntCC::NotEqual, rem, 0);
        let mag = if truncate {
            trunc_mag
        } else {
            let sh = self.builder.ins().iadd_imm_s(shift, -1);
            let half = self.builder.ins().ishl(one, sh);
            let gt = self.builder.ins().icmp(IntCC::UnsignedGreaterThan, rem, half);
            let eq = self.builder.ins().icmp(IntCC::Equal, rem, half);
            let odd = self.builder.ins().band_imm_u(trunc_mag, 1);
            let odd = self.builder.ins().icmp_imm_s(IntCC::NotEqual, odd, 0);
            let tie_up = self.builder.ins().band(eq, odd);
            let nearest = self.builder.ins().bor(gt, tie_up);
            let can_round = self.builder.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, shift, 64);
            let nearest = self.builder.ins().band(can_round, nearest);

            let (use_nearest, away) = self.fpu_rounding(is_neg);
            let directed = self.builder.ins().band(away, fractional);
            let round_up = self.builder.ins().select(use_nearest, nearest, directed);
            let inc = self.builder.ins().uextend(types::I64, round_up);
            self.builder.ins().iadd(trunc_mag, inc)
        };

        let neg_mag = self.builder.ins().ineg(mag);
        let signed = self.builder.ins().select(is_neg, neg_mag, mag);
        let too_large = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::SignedLessThan, shift, 0);
        // The negative endpoint is valid, even though its bits equal integer indefinite.
        let high_bit = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, mag, 0);
        let endpoint = self.builder.ins().icmp_imm_s(IntCC::Equal, mag, i64::MIN);
        let valid_min = self.builder.ins().band(is_neg, endpoint);
        let excess = self.builder.ins().band_not(high_bit, valid_min);
        let overflow = self.builder.ins().bor(too_large, excess);
        let nonzero_exp = self.builder.ins().icmp_imm_s(IntCC::NotEqual, exp80, 0);
        let no_integer_bit = self.builder.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, mant, 0);
        let invalid = self.builder.ins().band(nonzero_exp, no_integer_bit);
        let overflow = self.builder.ins().bor(overflow, invalid);
        let increased = self.builder.ins().icmp(IntCC::NotEqual, mag, trunc_mag);
        (signed, overflow, fractional, increased)
    }

    /// Load a floating-point memory operand (`m32`/`m64`/`m80`) as a raw 80-bit pair; exact.
    fn fpu_load_mem_f80(
        &mut self,
        instruction: &Instruction,
        op_index: u32,
    ) -> crate::Result<(F80, Value)> {
        if matches!(instruction.memory_size(), MemorySize::Int16 | MemorySize::Int32) {
            let integer = self.fpu_load_mem_int_f80(instruction, op_index)?;
            let normal = self.builder.ins().iconst(types::I8, 0);
            return Ok((integer, normal));
        }
        let ptr = self.get_mem_ptr(instruction, op_index)?;
        match instruction.memory_size() {
            MemorySize::Float32 | MemorySize::Float64 => {
                let single = instruction.memory_size() == MemorySize::Float32;
                let ty = if single { types::F32 } else { types::F64 };
                let int = if single { types::I32 } else { types::I64 };
                let x = self.builder.ins().load(ty, self.guest_flags, ptr, 0);
                let bits = self.builder.ins().bitcast(int, MemFlagsData::new(), x);
                let x = if single { self.builder.ins().fpromote(types::F64, x) } else { x };
                let (mant, se) = self.f64_to_f80(x);
                // Promotion may already have quieted an sNaN. Restore the source class until
                // the consuming instruction can apply its invalid-operation mask.
                let quiet_bit = if single { 1 << 22 } else { 1 << 51 };
                let quiet = self.builder.ins().band_imm_u(bits, quiet_bit);
                let signaling = self.builder.ins().icmp_imm_s(IntCC::Equal, quiet, 0);
                let special = self.fpu_is_quiet_nan((mant, se));
                let signaling = self.builder.ins().band(signaling, special);
                let raw = self.builder.ins().band_imm_u(mant, !(1i64 << 62));
                let fraction_bits = if single { 23 } else { 52 };
                let exp_mask = if single { 0x7f80_0000 } else { 0x7ff0_0000_0000_0000 };
                let exp = self.builder.ins().band_imm_u(bits, exp_mask);
                let zero_exp = self.builder.ins().icmp_imm_s(IntCC::Equal, exp, 0);
                let frac = self.builder.ins().band_imm_u(bits, (1i64 << fraction_bits) - 1);
                let nonzero = self.builder.ins().icmp_imm_s(IntCC::NotEqual, frac, 0);
                let denormal = self.builder.ins().band(zero_exp, nonzero);
                Ok(((self.builder.ins().select(signaling, raw, mant), se), denormal))
            }
            MemorySize::Float80 => {
                let mant = self
                    .builder
                    .ins()
                    .load(types::I64, self.guest_flags, ptr, 0);
                let se16 = self
                    .builder
                    .ins()
                    .load(types::I16, self.guest_flags, ptr, 8);
                let se = self.builder.ins().uextend(types::I32, se16);
                let no_exception = self.builder.ins().iconst(types::I8, 0);
                Ok(((mant, se), no_exception))
            }
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("fpu-load-mem-{:?}", other),
            }),
        }
    }

    /// Load an integer memory operand (`m16`/`m32`/`m64`) as a raw 80-bit value.
    fn fpu_load_mem_int_f80(
        &mut self,
        instruction: &Instruction,
        op_index: u32,
    ) -> crate::Result<(Value, Value)> {
        let ptr = self.get_mem_ptr(instruction, op_index)?;
        let int64 = match instruction.memory_size() {
            MemorySize::Int16 => {
                let v = self
                    .builder
                    .ins()
                    .load(types::I16, self.guest_flags, ptr, 0);
                self.builder.ins().sextend(types::I64, v)
            }
            MemorySize::Int32 => {
                let v = self
                    .builder
                    .ins()
                    .load(types::I32, self.guest_flags, ptr, 0);
                self.builder.ins().sextend(types::I64, v)
            }
            MemorySize::Int64 => self
                .builder
                .ins()
                .load(types::I64, self.guest_flags, ptr, 0),
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("fpu-load-int-{:?}", other),
                });
            }
        };
        Ok(self.i64_to_f80(int64))
    }

    /// FLD - push a floating-point value: `FLD m32/m64/m80` (`flds`/`fldl`/`fldt`) and `FLD ST(i)`; exact.
    pub(super) fn handle_fld(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let (mant, se) = match self.operand_kind(instruction, 0) {
            OpKind::Memory => {
                let (raw, denormal) = self.fpu_load_mem_f80(instruction, 0)?;
                if instruction.memory_size() != MemorySize::Float80 {
                    let invalid = self.fpu_invalid_operand(raw);
                    let space = self.fpu_empty(7);
                    let raised = self.builder.ins().band(invalid, space);
                    let blocked = self.fpu_exception(raised, 1);
                    let done = self.fpu_begin_result(blocked);
                    let quiet = self.builder.ins().bor_imm_u(raw.0, 1 << 62);
                    let mant = self.builder.ins().select(invalid, quiet, raw.0);
                    self.fpu_push_raw(mant, raw.1);
                    // FLD completes a denormal load even when its exception is unmasked.
                    let denormal = self.builder.ins().band(denormal, space);
                    self.fpu_exception(denormal, 2);
                    self.fpu_end_result(done);
                    return Ok(());
                }
                raw
            }
            OpKind::Register => {
                let i = self.fpu_st_index(instruction, 0)?;
                let empty = self.fpu_empty(i);
                let value = self.fpu_read_st_raw(i);
                // Check the source before the push. Underflow takes precedence over a full destination.
                let blocked = self.fpu_exception(empty, 0x41);
                let done = self.fpu_begin_result(blocked);
                let (mant, se) = self.fpu_indefinite_if(empty, value);
                self.fpu_push_raw(mant, se);
                self.fpu_end_result(done);
                let ctx = self.fpu_ctx_ptr();
                let off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
                let sw = self.ctx_load(types::I16, ctx, off);
                let clear = self.builder.ins().band_imm_u(sw, !SW_C1);
                let sw = self.builder.ins().select(empty, clear, sw);
                self.ctx_store(sw, ctx, off);
                return Ok(());
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("fld-{:?}", other),
                });
            }
        };
        self.fpu_push_raw(mant, se);
        Ok(())
    }

    pub(super) fn handle_fbld(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let ptr = self.get_mem_ptr(instruction, 0)?;
        let mut magnitude = self.builder.ins().iconst(types::I64, 0);
        for byte in (0..9).rev() {
            let pair = self.builder.ins().load(types::I8, self.guest_flags, ptr, byte);
            let pair = self.builder.ins().uextend(types::I64, pair);
            let tens = self.builder.ins().ushr_imm_u(pair, 4);
            let units = self.builder.ins().band_imm_u(pair, 15);
            let tens = self.builder.ins().imul_imm_s(tens, 10);
            let pair = self.builder.ins().iadd(tens, units);
            magnitude = self.builder.ins().imul_imm_s(magnitude, 100);
            magnitude = self.builder.ins().iadd(magnitude, pair);
        }
        let sign = self.builder.ins().load(types::I8, self.guest_flags, ptr, 9);
        let sign = self.builder.ins().band_imm_u(sign, 0x80);
        let sign = self.builder.ins().uextend(types::I32, sign);
        let sign = self.builder.ins().ishl_imm_u(sign, 8);
        let (mant, exp) = self.i64_to_f80(magnitude);
        let se = self.builder.ins().bor(exp, sign);
        self.fpu_push_raw(mant, se);
        Ok(())
    }

    pub(super) fn handle_fbstp(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let ptr = self.get_mem_ptr(instruction, 0)?;
        let (mant, se) = self.fpu_read_st_raw(0);
        let (integer, overflow, fractional, increased) = self.f80_to_i64(mant, se, false);
        let mut magnitude = self.builder.ins().iabs(integer);
        let too_large = self.builder.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, magnitude, 999_999_999_999_999_999);
        let invalid = self.builder.ins().bor(overflow, too_large);
        let empty = self.fpu_empty(0);
        self.fpu_clear_c1();
        let blocked_stack = self.fpu_exception(empty, 0x41);
        let invalid = self.builder.ins().bor(invalid, empty);
        let blocked_invalid = self.fpu_exception(invalid, 1);
        let blocked = self.builder.ins().bor(blocked_stack, blocked_invalid);
        let done = self.fpu_begin_result(blocked);
        let inexact = self.builder.ins().band_not(fractional, invalid);
        self.fpu_precision(inexact, increased);
        let ten = self.builder.ins().iconst(types::I64, 10);
        for byte in 0..9 {
            let low = self.builder.ins().urem(magnitude, ten);
            magnitude = self.builder.ins().udiv(magnitude, ten);
            let high = self.builder.ins().urem(magnitude, ten);
            magnitude = self.builder.ins().udiv(magnitude, ten);
            let high = self.builder.ins().ishl_imm_u(high, 4);
            let pair = self.builder.ins().bor(high, low);
            let pair = self.builder.ins().ireduce(types::I8, pair);
            // Packed BCD indefinite, little endian: 00 ... 00 C0 FF FF.
            let indefinite = self.builder.ins().iconst(types::I8, match byte { 7 => 0xc0, 8 => 0xff, _ => 0 });
            let value = self.builder.ins().select(invalid, indefinite, pair);
            self.builder.ins().store(self.guest_flags, value, ptr, byte);
        }
        let sign = self.builder.ins().ushr_imm_u(se, 8);
        let sign = self.builder.ins().ireduce(types::I8, sign);
        let sign = self.builder.ins().band_imm_u(sign, 0x80);
        let indefinite = self.builder.ins().iconst(types::I8, 0xff);
        let sign = self.builder.ins().select(invalid, indefinite, sign);
        self.builder.ins().store(self.guest_flags, sign, ptr, 9);
        self.fpu_pop();
        self.fpu_end_result(done);
        Ok(())
    }

    /// FILD - convert an integer in memory to 80-bit and push it (exact).
    pub(super) fn handle_fild(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let (mant, se) = self.fpu_load_mem_int_f80(instruction, 0)?;
        self.fpu_push_raw(mant, se);
        Ok(())
    }

    /// Push an implicit constant (`FLDZ`, `FLD1`), converted at lift time.
    pub(super) fn handle_fld_const(&mut self, value: f64) -> crate::Result<()> {
        let (mant_bits, se_bits) = crate::arch::x86_64::context::f64_bits_to_f80(value.to_bits());
        let mant = self.builder.ins().iconst(types::I64, mant_bits as i64);
        let se = self.builder.ins().iconst(types::I32, se_bits as i64);
        self.fpu_push_raw(mant, se);
        Ok(())
    }

    pub(super) fn handle_fld_irrational(&mut self, instruction: &Instruction) -> crate::Result<()> {
        use iced_x86::Mnemonic::*;
        // The x87 rounds each built-in positive constant directly to 64 significant bits.
        let (lower, exp, nearest_up) = match instruction.mnemonic() {
            Fldpi => (0xc90f_daa2_2168_c234u64, 0x4000, true),
            Fldl2t => (0xd49a_784b_cd1b_8afe, 0x4000, false),
            Fldl2e => (0xb8aa_3b29_5c17_f0bb, 0x3fff, true),
            Fldlg2 => (0x9a20_9a84_fbcf_f798, 0x3ffd, true),
            Fldln2 => (0xb172_17f7_d1cf_79ab, 0x3ffe, true),
            _ => unreachable!(),
        };
        let positive = self.builder.ins().iconst(types::I8, 0);
        let (nearest, up) = self.fpu_rounding(positive);
        let increment = if nearest_up { self.builder.ins().bor(nearest, up) } else { up };
        let inc = self.builder.ins().uextend(types::I64, increment);
        let mant = self.builder.ins().iadd_imm_s(inc, lower as i64);
        let se = self.builder.ins().iconst(types::I32, exp);
        self.fpu_push_raw(mant, se);
        Ok(())
    }

    /// FST / FSTP - store `ST(0)`: `FST(P) m32/m64`, `FSTP m80` (`fstpt`), `FST(P) ST(i)`; `pop` selects the popping form.
    pub(super) fn handle_fst(&mut self, instruction: &Instruction, pop: bool) -> crate::Result<()> {
        let (mant, se) = self.fpu_read_st_raw(0);
        let empty = self.fpu_empty(0);
        self.fpu_clear_c1();
        let blocked = self.fpu_exception(empty, 0x41);
        let done = self.fpu_begin_result(blocked);
        let (mant, se) = self.fpu_indefinite_if(empty, (mant, se));
        match self.operand_kind(instruction, 0) {
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, 0)?;
                match instruction.memory_size() {
                    MemorySize::Float32 | MemorySize::Float64 => {
                        let ty = size_to_type(instruction.memory_size().size());
                        let invalid = self.fpu_invalid_operand((mant, se));
                        let blocked = self.fpu_exception(invalid, 1);
                        self.fpu_skip_result(blocked, done);
                        let (bits, inexact, increased) = self.f80_store_bits(mant, se, ty, done);
                        self.fpu_precision(inexact, increased);
                        self.builder.ins().store(self.guest_flags, bits, ptr, 0);
                    }
                    MemorySize::Float80 => {
                        let se16 = self.builder.ins().ireduce(types::I16, se);
                        self.builder.ins().store(self.guest_flags, mant, ptr, 0);
                        self.builder.ins().store(self.guest_flags, se16, ptr, 8);
                    }
                    other => {
                        return Err(MicroliftError::UnsupportedInstruction {
                            mnemonic: format!("fst-mem-{:?}", other),
                        });
                    }
                }
            }
            OpKind::Register => {
                let i = self.fpu_st_index(instruction, 0)?;
                let phys = self.fpu_phys_index(i);
                self.fpu_write_phys_raw(phys, mant, se);
                self.fpu_set_tag_phys(phys, true);
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("fst-{:?}", other),
                });
            }
        }
        if pop {
            self.fpu_pop();
        }
        self.fpu_end_result(done);
        Ok(())
    }

    /// FIST / FISTP / FISTTP - store `ST(0)` as an integer; `pop` selects the popping form, `truncate` selects `FISTTP`.
    pub(super) fn handle_fist(
        &mut self,
        instruction: &Instruction,
        pop: bool,
        truncate: bool,
    ) -> crate::Result<()> {
        let (mant, se) = self.fpu_read_st_raw(0);
        let (int64, invalid, fractional, increased) = self.f80_to_i64(mant, se, truncate);

        let ptr = self.get_mem_ptr(instruction, 0)?;
        let ty = match instruction.memory_size() {
            MemorySize::Int16 => types::I16,
            MemorySize::Int32 => types::I32,
            MemorySize::Int64 => types::I64,
            other => return Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("fist-mem-{other:?}"),
            }),
        };
        let (value, invalid) = if ty == types::I64 {
            (int64, invalid)
        } else {
            let narrow = self.builder.ins().ireduce(ty, int64);
            let widened = self.builder.ins().sextend(types::I64, narrow);
            let outside = self.builder.ins().icmp(IntCC::NotEqual, widened, int64);
            (narrow, self.builder.ins().bor(invalid, outside))
        };
        let empty = self.fpu_empty(0);
        self.fpu_clear_c1();
        let blocked_stack = self.fpu_exception(empty, 0x41);
        let invalid = self.builder.ins().bor(invalid, empty);
        let blocked_invalid = self.fpu_exception(invalid, 1);
        let blocked = self.builder.ins().bor(blocked_stack, blocked_invalid);
        let inexact = self.builder.ins().band_not(fractional, invalid);
        self.fpu_precision(inexact, increased);
        let done = self.fpu_begin_result(blocked);
        let indefinite = self.builder.ins().iconst(ty, (-1i64) << (ty.bits() - 1));
        let result = self.builder.ins().select(invalid, indefinite, value);
        self.builder.ins().store(self.guest_flags, result, ptr, 0);
        if pop {
            self.fpu_pop();
        }
        self.fpu_end_result(done);
        Ok(())
    }

    /// FXCH - exchange `ST(0)` with `ST(i)` (default `ST(1)`); iced decodes two operands, so the partner is the *last* one.
    pub(super) fn handle_fxch(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let i = match instruction.op_count() {
            0 => 1,
            n => self.fpu_st_index(instruction, n - 1)?,
        };
        let (a_mant, a_se) = self.fpu_read_st_raw(0);
        let (b_mant, b_se) = self.fpu_read_st_raw(i);
        let a_empty = self.fpu_empty(0);
        let b_empty = self.fpu_empty(i);
        let fault = self.builder.ins().bor(a_empty, b_empty);
        self.fpu_clear_c1();
        let blocked = self.fpu_exception(fault, 0x41);
        let done = self.fpu_begin_result(blocked);
        let (a_mant, a_se) = self.fpu_indefinite_if(a_empty, (a_mant, a_se));
        let (b_mant, b_se) = self.fpu_indefinite_if(b_empty, (b_mant, b_se));
        self.fpu_write_st_raw(0, b_mant, b_se);
        self.fpu_write_st_raw(i, a_mant, a_se);
        let top = self.fpu_phys_index(0);
        let other = self.fpu_phys_index(i);
        self.fpu_set_tag_phys(top, true);
        self.fpu_set_tag_phys(other, true);
        self.fpu_end_result(done);
        Ok(())
    }

    /// Resolve `(dst_index, dst, src)` for a binary x87 arithmetic instruction across its register, memory and implicit (`FADDP`-style) forms.
    fn fpu_binop_operands_raw(
        &mut self,
        instruction: &Instruction,
    ) -> crate::Result<(u32, F80, (F80, Value))> {
        match instruction.op_count() {
            0 => {
                // Implicit popping form, e.g. `faddp` == `faddp st(1), st(0)`.
                let dst = self.fpu_read_st_raw(1);
                let src = self.fpu_register_operand(0);
                Ok((1, dst, src))
            }
            1 => {
                // Single operand: `fadd m32/m64` (dst = ST0) or `fadd st(i)`
                // (== `fadd st(0), st(i)`).
                match self.operand_kind(instruction, 0) {
                    OpKind::Memory => {
                        let dst = self.fpu_read_st_raw(0);
                        let src = self.fpu_load_mem_f80(instruction, 0)?;
                        Ok((0, dst, src))
                    }
                    OpKind::Register => {
                        let i = self.fpu_st_index(instruction, 0)?;
                        let dst = self.fpu_read_st_raw(0);
                        let src = self.fpu_register_operand(i);
                        Ok((0, dst, src))
                    }
                    other => Err(MicroliftError::UnsupportedInstruction {
                        mnemonic: format!("fpu-binop-{:?}", other),
                    }),
                }
            }
            _ => {
                let dst_idx = self.fpu_st_index(instruction, 0)?;
                let src_idx = self.fpu_st_index(instruction, 1)?;
                let dst = self.fpu_read_st_raw(dst_idx);
                let src = self.fpu_register_operand(src_idx);
                Ok((dst_idx, dst, src))
            }
        }
    }

    /// Emit one softfloat kernel over raw 80-bit operands as a call to the shared helper, or inline when outlining is off (see [`F80Kernel`]).
    fn f80_kernel(&mut self, kernel: F80Kernel, args: &[Value]) -> Vec<Value> {
        if !self.outline_helpers() {
            let b = &mut self.builder;
            let (m, se) = match kernel {
                F80Kernel::Add => softfloat::emit_f80_add(b, args[0], args[1], args[2], args[3]),
                F80Kernel::Sub => softfloat::emit_f80_sub(b, args[0], args[1], args[2], args[3]),
                F80Kernel::Mul => softfloat::emit_f80_mul(b, args[0], args[1], args[2], args[3]),
                F80Kernel::Div => softfloat::emit_f80_div(b, args[0], args[1], args[2], args[3]),
                F80Kernel::AddControlled | F80Kernel::SubControlled =>
                    softfloat::emit_f80_sum_cw(b, args[0], args[1], args[2], args[3], args[4], kernel == F80Kernel::SubControlled),
                F80Kernel::SqrtControlled => softfloat::emit_f80_sqrt_cw(b, args[0], args[1], args[2]),
                F80Kernel::Sqrt => softfloat::emit_f80_sqrt(b, args[0], args[1]),
                F80Kernel::Trig => softfloat::emit_f80_trig(b, args[0], args[1], args[2]),
                F80Kernel::Cmp => {
                    let (unord, eq, lt) =
                        softfloat::emit_f80_cmp(b, args[0], args[1], args[2], args[3]);
                    return vec![unord, eq, lt];
                }
            };
            return vec![m, se];
        }

        // The helper shares the lifted function's calling convention.
        let call_conv = self.builder.func.signature.call_conv;
        let func_ref = self.outlined_helper(kernel.symbol(), kernel.signature(call_conv), |b| {
            kernel.build_body(b)
        });
        let call = self.builder.ins().call(func_ref, args);
        if kernel == F80Kernel::Cmp {
            let code = self.builder.inst_results(call)[0];
            let unord = self.builder.ins().icmp_imm_s(IntCC::Equal, code, 3);
            let eq = self.builder.ins().icmp_imm_s(IntCC::Equal, code, 2);
            let lt = self.builder.ins().icmp_imm_s(IntCC::Equal, code, 1);
            return vec![unord, eq, lt];
        }
        self.builder.inst_results(call).to_vec()
    }

    /// [`f80_kernel`](Self::f80_kernel) for kernels returning one 80-bit value.
    fn f80_value_kernel(&mut self, kernel: F80Kernel, args: &[Value]) -> F80 {
        let r = self.f80_kernel(kernel, args);
        (r[0], r[1])
    }

    /// FADD/FSUB/FSUBR/FMUL/FDIV/FDIVR and their `...P` popping variants, via the 80-bit kernels.
    pub(super) fn handle_farith(
        &mut self,
        instruction: &Instruction,
        op: FpuOp,
        pop: bool,
    ) -> crate::Result<()> {
        let (dst_idx, (dm, dse), ((sm, sse), src_denormal)) = self.fpu_binop_operands_raw(instruction)?;
        let empty = self.fpu_operands_empty(instruction);
        // Reverse forms swap operands and share one helper.
        let (kernel, args) = match op {
            FpuOp::Add => (F80Kernel::AddControlled, [dm, dse, sm, sse]),
            FpuOp::Sub => (F80Kernel::SubControlled, [dm, dse, sm, sse]),
            FpuOp::Subr => (F80Kernel::SubControlled, [sm, sse, dm, dse]),
            FpuOp::Mul => (F80Kernel::Mul, [dm, dse, sm, sse]),
            FpuOp::Div => (F80Kernel::Div, [dm, dse, sm, sse]),
            FpuOp::Divr => (F80Kernel::Div, [sm, sse, dm, dse]),
        };
        let divzero = if kernel == F80Kernel::Div {
            let num_exp = self.builder.ins().band_imm_u(args[1], 0x7fff);
            let finite = self.builder.ins().icmp_imm_s(IntCC::NotEqual, num_exp, 0x7fff);
            let nz = self.builder.ins().icmp_imm_s(IntCC::NotEqual, args[0], 0);
            let numerator = self.builder.ins().band(finite, nz);
            let de = self.builder.ins().band_imm_u(args[3], 0x7fff);
            let ez = self.builder.ins().icmp_imm_s(IntCC::Equal, de, 0);
            let mz = self.builder.ins().icmp_imm_s(IntCC::Equal, args[2], 0);
            let zero = self.builder.ins().band(ez, mz);
            Some(self.builder.ins().band(numerator, zero))
        } else {
            None
        };
        let ctx = self.fpu_ctx_ptr();
        let cw = self.ctx_load(types::I16, ctx, std::mem::offset_of!(RegisterContext, fpu_cw) as i32);
        let (rm, packed) = if matches!(kernel, F80Kernel::AddControlled | F80Kernel::SubControlled) {
            let cw32 = self.builder.ins().uextend(types::I32, cw);
            self.f80_value_kernel(kernel, &[args[0], args[1], args[2], args[3], cw32])
        } else {
            self.f80_value_kernel(kernel, &args)
        };
        let rse = self.builder.ins().band_imm_u(packed, 0xffff);
        let lhs = (dm, dse);
        let rhs = (sm, sse);
        let q1 = self.fpu_is_quiet_nan(lhs);
        let q2 = self.fpu_is_quiet_nan(rhs);
        let propagated = self.builder.ins().bor(q1, q2);
        let bad1 = self.fpu_invalid_operand(lhs);
        let bad2 = self.fpu_invalid_operand(rhs);
        let operand_invalid = self.builder.ins().bor(bad1, bad2);
        let nan = self.fpu_is_quiet_nan((rm, rse));
        let generated = self.builder.ins().band_not(nan, propagated);
        let invalid = self.builder.ins().bor(generated, operand_invalid);
        // Invalid operations and division by zero take priority over a denormal input.
        let dst_denormal = self.fpu_denormal(lhs);
        let denormal = self.builder.ins().bor(dst_denormal, src_denormal);
        let denormal = self.builder.ins().band_not(denormal, propagated);
        let denormal = self.builder.ins().uextend(types::I16, denormal);
        let mut flags = self.builder.ins().ishl_imm_u(denormal, 1);
        if let Some(divzero) = divzero {
            let ze = self.builder.ins().iconst(types::I16, 4);
            flags = self.builder.ins().select(divzero, ze, flags);
        }
        let ie = self.builder.ins().iconst(types::I16, 1);
        let sf = self.builder.ins().iconst(types::I16, 0x41);
        let flags = self.builder.ins().select(invalid, ie, flags);
        let flags = self.builder.ins().select(empty, sf, flags);
        let off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, off);
        let sw = self.builder.ins().band_imm_u(sw, !SW_C1);
        let unmasked = self.builder.ins().band_not(flags, cw);
        let unmasked = self.builder.ins().band_imm_u(unmasked, 0x3f);
        let blocked = self.builder.ins().icmp_imm_s(IntCC::NotEqual, unmasked, 0);
        let sw = self.builder.ins().bor(sw, flags);
        let pending = self.builder.ins().bor_imm_u(sw, 0x8080);
        let sw = self.builder.ins().select(blocked, pending, sw);
        self.ctx_store(sw, ctx, off);
        let done = self.fpu_begin_result(blocked);
        if matches!(kernel, F80Kernel::AddControlled | F80Kernel::SubControlled) {
            let overflow = self.builder.ins().band_imm_u(packed, 1 << 18);
            let overflow = self.builder.ins().icmp_imm_s(IntCC::NotEqual, overflow, 0);
            let overflow = self.builder.ins().band_not(overflow, empty);
            self.fpu_exception(overflow, 8);
            let underflow = self.builder.ins().band_imm_u(packed, 1 << 19);
            let underflow = self.builder.ins().icmp_imm_s(IntCC::NotEqual, underflow, 0);
            let underflow = self.builder.ins().band_not(underflow, empty);
            self.fpu_exception(underflow, 16);
            self.fpu_result_precision(packed, empty);
        }
        let (rm, rse) = self.fpu_indefinite_if(empty, (rm, rse));
        self.fpu_write_st_raw(dst_idx, rm, rse);
        let phys = self.fpu_phys_index(dst_idx);
        self.fpu_set_tag_phys(phys, true);
        if pop {
            self.fpu_pop();
        }
        self.fpu_end_result(done);
        Ok(())
    }

    fn fpu_write_unary(&mut self, result: F80) {
        let empty = self.fpu_empty(0);
        let blocked = self.fpu_exception(empty, 0x41);
        let done = self.fpu_begin_result(blocked);
        let (mant, se) = self.fpu_indefinite_if(empty, result);
        let top = self.fpu_load_top();
        self.fpu_write_phys_raw(top, mant, se);
        self.fpu_set_tag_phys(top, true);
        self.fpu_end_result(done);
    }

    /// FABS - clear the sign bit of `ST(0)` (exact).
    pub(super) fn handle_fabs(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let (mant, se) = self.fpu_read_st_raw(0);
        let se = self.builder.ins().band_imm_u(se, 0x7FFF);
        self.fpu_write_unary((mant, se));
        self.fpu_clear_c1();
        Ok(())
    }

    /// FCHS - flip the sign bit of `ST(0)` (exact).
    pub(super) fn handle_fchs(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let (mant, se) = self.fpu_read_st_raw(0);
        let se = self.builder.ins().bxor_imm_u(se, 0x8000);
        self.fpu_write_unary((mant, se));
        self.fpu_clear_c1();
        Ok(())
    }

    pub(super) fn handle_frndint(&mut self, _: &Instruction) -> crate::Result<()> {
        let (mant, se) = self.fpu_read_st_raw(0);
        let empty = self.fpu_empty(0);
        self.fpu_clear_c1();
        let invalid = self.fpu_invalid_operand((mant, se));
        let invalid = self.builder.ins().band_not(invalid, empty);
        let denormal = self.fpu_denormal((mant, se));
        let denormal = self.builder.ins().band_not(denormal, empty);
        let blocked_ie = self.fpu_exception(invalid, 1);
        let blocked_de = self.fpu_exception(denormal, 2);
        let blocked = self.builder.ins().bor(blocked_ie, blocked_de);
        let done = self.fpu_begin_result(blocked);

        let (integer, _, fractional, increased) = self.f80_to_i64(mant, se, false);
        let (rounded, magnitude_se) = self.i64_to_f80(integer);
        let sign = self.builder.ins().band_imm_u(se, 0x8000);
        let exp = self.builder.ins().band_imm_u(se, 0x7fff);
        let exp_rounded = self.builder.ins().band_imm_u(magnitude_se, 0x7fff);
        let signed_se = self.builder.ins().bor(exp_rounded, sign);
        // Larger finite inputs are already integral. Retain infinities and quiet NaNs.
        let small = self.builder.ins().icmp_imm_s(IntCC::UnsignedLessThan, exp, 0x403e);
        let result_m = self.builder.ins().select(small, rounded, mant);
        let result_se = self.builder.ins().select(small, signed_se, se);
        let signaling_result = self.builder.ins().bor_imm_u(mant, 1 << 62);
        let unsupported = self.builder.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, mant, 0);
        let invalid_result = self.fpu_indefinite_if(unsupported, (signaling_result, se));
        let result_m = self.builder.ins().select(invalid, invalid_result.0, result_m);
        let result_se = self.builder.ins().select(invalid, invalid_result.1, result_se);
        let unavailable = self.builder.ins().bor(empty, invalid);
        let inexact = self.builder.ins().band(small, fractional);
        let inexact = self.builder.ins().band_not(inexact, unavailable);
        self.fpu_precision(inexact, increased);
        self.fpu_write_unary((result_m, result_se));
        self.fpu_end_result(done);
        Ok(())
    }

    /// FSQRT - square root of `ST(0)` (bit-exact 80-bit).
    pub(super) fn handle_fsqrt(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let (m, se) = self.fpu_read_st_raw(0);
        let ctx = self.fpu_ctx_ptr();
        let cw = self.ctx_load(types::I16, ctx, std::mem::offset_of!(RegisterContext, fpu_cw) as i32);
        let cw = self.builder.ins().uextend(types::I32, cw);
        self.fpu_clear_c1();
        let (rm, packed) = self.f80_value_kernel(F80Kernel::SqrtControlled, &[m, se, cw]);
        let rse = self.builder.ins().band_imm_u(packed, 0xffff);
        let nan = self.fpu_is_quiet_nan((rm, rse));
        let quiet = self.fpu_is_quiet_nan((m, se));
        let invalid = self.builder.ins().band_not(nan, quiet);
        let empty = self.fpu_empty(0);
        let invalid = self.builder.ins().band_not(invalid, empty);
        let blocked = self.fpu_exception(invalid, 1);
        let denormal = self.fpu_denormal((m, se));
        let unavailable = self.builder.ins().bor(empty, invalid);
        let denormal = self.builder.ins().band_not(denormal, unavailable);
        let blocked_de = self.fpu_exception(denormal, 2);
        let blocked = self.builder.ins().bor(blocked, blocked_de);
        let done = self.fpu_begin_result(blocked);
        self.fpu_result_precision(packed, empty);
        self.fpu_write_unary((rm, rse));
        self.fpu_end_result(done);
        Ok(())
    }
    // `FSIN`/`FCOS`/`FSINCOS`/`FPTAN` share one out-of-range protocol and kernel.

    /// The x87 trig range check: only `|ST(0)| < 2^63` is reduced. Outside that (finite arguments only; NaN/inf is invalid)
    /// the instruction does nothing and reports `C2`.
    fn fpu_trig_out_of_range(&mut self, mant: Value, se: Value) -> Value {
        let exp = self.builder.ins().band_imm_u(se, 0x7FFF);
        let finite = self.builder.ins().icmp_imm_s(IntCC::NotEqual, exp, 0x7FFF);
        // 2^63 has biased exponent 16383 + 63.
        let too_big =
            self.builder
                .ins()
                .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, exp, 16383 + 63);
        let integer_bit = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, mant, 0);
        let normal = self.builder.ins().band(finite, integer_bit);
        self.builder.ins().band(normal, too_big)
    }

    /// Report the trig range check: `C2` is the result; `C1`, `C0` and `C3` are cleared.
    fn fpu_trig_store_c2(&mut self, out_of_range: Value) {
        let c2 = self.builder.ins().uextend(types::I32, out_of_range);
        let cc = self.builder.ins().ishl_imm_u(c2, 10);
        self.fpu_store_cc(cc);
    }

    fn fpu_trig_result(&mut self, value: F80, pair: bool) -> (Block, Value) {
        let exp = self.builder.ins().band_imm_u(value.1, 0x7fff);
        let special = self.builder.ins().icmp_imm_s(IntCC::Equal, exp, 0x7fff);
        let quiet = self.fpu_is_quiet_nan(value);
        let invalid = self.builder.ins().band_not(special, quiet);
        let unsupported = self.fpu_invalid_operand(value);
        let invalid = self.builder.ins().bor(invalid, unsupported);
        let empty = self.fpu_empty(0);
        let mut available = self.builder.ins().bxor_imm_u(empty, 1);
        if pair {
            let free = self.fpu_empty(7);
            available = self.builder.ins().band(available, free);
        }
        let invalid = self.builder.ins().band(invalid, available);
        let denormal = self.fpu_denormal(value);
        let denormal = self.builder.ins().band(denormal, available);
        let blocked_de = self.fpu_exception(denormal, 2);
        let blocked = self.fpu_exception(invalid, 1);
        let blocked = self.builder.ins().bor(blocked, blocked_de);
        let done = self.fpu_begin_result(blocked);
        let range_error = self.fpu_trig_out_of_range(value.0, value.1);
        let unavailable = self.builder.ins().bor(special, unsupported);
        let unavailable = self.builder.ins().bor(unavailable, range_error);
        let nonzero = self.builder.ins().icmp_imm_s(IntCC::NotEqual, value.0, 0);
        let computed = self.builder.ins().band_not(available, unavailable);
        let inexact = self.builder.ins().band(nonzero, computed);
        self.fpu_exception(inexact, 1 << 5);
        (done, available)
    }

    /// For a true extended denormal, sin(x) and tan(x) round to x. An unmasked
    /// underflow delivers the normalized significand with the x87 exponent adjustment.
    fn fpu_trig_underflow(&mut self, (mant, se): F80, result: F80, available: Value) -> F80 {
        let exp = self.builder.ins().band_imm_u(se, 0x7fff);
        let tiny = self.builder.ins().icmp_imm_s(IntCC::Equal, exp, 0);
        let subnormal = self.builder.ins().icmp_imm_s(IntCC::SignedGreaterThan, mant, 0);
        let tiny = self.builder.ins().band(tiny, subnormal);
        let tiny = self.builder.ins().band(tiny, available);
        let unmasked = self.fpu_exception(tiny, 1 << 4);
        let shift = self.builder.ins().clz(mant);
        let normalized = self.builder.ins().ishl(mant, shift);
        let shift = self.builder.ins().ireduce(types::I32, shift);
        let bias = self.builder.ins().iconst(types::I32, 0x6001);
        let adjusted = self.builder.ins().isub(bias, shift);
        let sign = self.builder.ins().band_imm_u(se, 0x8000);
        let adjusted = self.builder.ins().bor(sign, adjusted);
        // With underflow masked the rounded result is the original denormal.
        let mant = self.builder.ins().select(tiny, mant, result.0);
        let se = self.builder.ins().select(tiny, se, result.1);
        (self.builder.ins().select(unmasked, normalized, mant),
         self.builder.ins().select(unmasked, adjusted, se))
    }

    /// One call into the shared sin/cos kernel; `phase` is [`softfloat::TRIG_PHASE_SIN`] or [`softfloat::TRIG_PHASE_COS`].
    fn f80_trig(&mut self, m: Value, se: Value, phase: i64) -> F80 {
        let phase = self.builder.ins().iconst(types::I32, phase);
        self.f80_value_kernel(F80Kernel::Trig, &[m, se, phase])
    }

    /// FCOS - `ST(0) = cos(ST(0))`.
    pub(super) fn handle_fcos(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let (m, se) = self.fpu_read_st_raw(0);
        let (done, _) = self.fpu_trig_result((m, se), false);
        let out_of_range = self.fpu_trig_out_of_range(m, se);
        let (rm, rse) = self.f80_trig(m, se, softfloat::TRIG_PHASE_COS);
        let nm = self.builder.ins().select(out_of_range, m, rm);
        let nse = self.builder.ins().select(out_of_range, se, rse);
        let empty = self.fpu_empty(0);
        self.fpu_write_unary((nm, nse));
        let range_error = self.builder.ins().band_not(out_of_range, empty);
        self.fpu_trig_store_c2(range_error);
        self.fpu_end_result(done);
        Ok(())
    }

    /// FSIN - `ST(0) = sin(ST(0))`.
    pub(super) fn handle_fsin(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let (m, se) = self.fpu_read_st_raw(0);
        let (done, available) = self.fpu_trig_result((m, se), false);
        let out_of_range = self.fpu_trig_out_of_range(m, se);
        let result = self.f80_trig(m, se, softfloat::TRIG_PHASE_SIN);
        let (rm, rse) = self.fpu_trig_underflow((m, se), result, available);
        let nm = self.builder.ins().select(out_of_range, m, rm);
        let nse = self.builder.ins().select(out_of_range, se, rse);
        let empty = self.fpu_empty(0);
        self.fpu_write_unary((nm, nse));
        let range_error = self.builder.ins().band_not(out_of_range, empty);
        self.fpu_trig_store_c2(range_error);
        self.fpu_end_result(done);
        Ok(())
    }

    /// FSINCOS - `ST(0) = sin(x)`, then push `cos(x)`, so the cosine ends up in
    /// `ST(0)` and the sine in `ST(1)`.
    pub(super) fn handle_fsincos(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let (m, se) = self.fpu_read_st_raw(0);
        let (done, available) = self.fpu_trig_result((m, se), true);
        let out_of_range = self.fpu_trig_out_of_range(m, se);
        let (sm, sse) = self.f80_trig(m, se, softfloat::TRIG_PHASE_SIN);
        let (cm, cse) = self.f80_trig(m, se, softfloat::TRIG_PHASE_COS);
        let sine = self.fpu_trig_underflow((m, se), (sm, sse), available);
        self.fpu_trig_push_pair(out_of_range, (m, se), sine, (cm, cse));
        self.fpu_end_result(done);
        Ok(())
    }

    /// FPTAN - `ST(0) = tan(x)`, then push `1.0` (the divisor of the implied
    /// ratio, which is what makes `FPTAN`/`FPATAN` compose).
    pub(super) fn handle_fptan(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let (m, se) = self.fpu_read_st_raw(0);
        let (done, available) = self.fpu_trig_result((m, se), true);
        let out_of_range = self.fpu_trig_out_of_range(m, se);
        let (sm, sse) = self.f80_trig(m, se, softfloat::TRIG_PHASE_SIN);
        let (cm, cse) = self.f80_trig(m, se, softfloat::TRIG_PHASE_COS);
        // tan = sin/cos via the exact divide kernel, so a tiny cosine near pi/2 blows up correctly.
        let (tm, tse) = self.f80_value_kernel(F80Kernel::Div, &[sm, sse, cm, cse]);
        let one_m = self.builder.ins().iconst(types::I64, F80_INT_BIT);
        let one_se = self.builder.ins().iconst(types::I32, 0x3FFF);
        // For an invalid operand both stack results receive the quiet NaN.
        let sin_exp = self.builder.ins().band_imm_u(sse, 0x7fff);
        let invalid = self.builder.ins().icmp_imm_s(IntCC::Equal, sin_exp, 0x7fff);
        let upper_m = self.builder.ins().select(invalid, sm, one_m);
        let upper_se = self.builder.ins().select(invalid, sse, one_se);
        let tangent = self.fpu_trig_underflow((m, se), (tm, tse), available);
        self.fpu_trig_push_pair(out_of_range, (m, se), tangent, (upper_m, upper_se));
        self.fpu_end_result(done);
        Ok(())
    }

    /// The stack half of `FSINCOS`/`FPTAN`: replace `ST(0)` with `lower` and push `upper`; out of range, `ST(0)` keeps `orig` and nothing is pushed.
    /// Branchless: out of range `TOP` stays put and both stores hit the original slot with the same value.
    fn fpu_trig_push_pair(&mut self, out_of_range: Value, orig: F80, lower: F80, upper: F80) {
        let top = self.fpu_load_top();
        let dec = self.builder.ins().iadd_imm_s(top, -1);
        let dec = self.builder.ins().band_imm_u(dec, 7);
        let empty = self.fpu_empty(0);
        let free = self.fpu_empty(7);
        let overflow = self.builder.ins().bor(empty, free);
        let overflow = self.builder.ins().icmp_imm_s(IntCC::Equal, overflow, 0);
        let fault = self.builder.ins().bor(empty, overflow);
        let out_of_range = self.builder.ins().band_not(out_of_range, fault);
        self.fpu_trig_store_c2(out_of_range);
        let blocked = self.fpu_exception(fault, 0x41);
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, off);
        let high = self.builder.ins().bor_imm_u(sw, SW_C1);
        let sw = self.builder.ins().select(overflow, high, sw);
        self.ctx_store(sw, ctx, off);
        let done = self.fpu_begin_result(blocked);
        let lower = self.fpu_indefinite_if(fault, lower);
        let upper = self.fpu_indefinite_if(fault, upper);
        let new_top = self.builder.ins().select(out_of_range, top, dec);

        let lo_m = self.builder.ins().select(out_of_range, orig.0, lower.0);
        let lo_se = self.builder.ins().select(out_of_range, orig.1, lower.1);
        let up_m = self.builder.ins().select(out_of_range, orig.0, upper.0);
        let up_se = self.builder.ins().select(out_of_range, orig.1, upper.1);

        // `top` is the argument's slot - ST(1) once the push lands.
        self.fpu_write_phys_raw(top, lo_m, lo_se);
        self.fpu_write_phys_raw(new_top, up_m, up_se);
        self.fpu_store_top(new_top);
        self.fpu_set_tag_phys(top, true);
        self.fpu_set_tag_phys(new_top, true);
        self.fpu_end_result(done);
    }

    /// The ordered/equal/unordered predicates for `a <=> b` over raw 80-bit pairs; exact.
    fn fpu_cmp_predicates(
        &mut self,
        a: (Value, Value),
        b: (Value, Value),
    ) -> (Value, Value, Value) {
        let r = self.f80_kernel(F80Kernel::Cmp, &[a.0, a.1, b.0, b.1]);
        (r[0], r[1], r[2])
    }

    fn fpu_compare_denormal(&mut self, a: F80, b_denormal: Value, unord: Value, empty: Value) -> Value {
        let a_denormal = self.fpu_denormal(a);
        let denormal = self.builder.ins().bor(a_denormal, b_denormal);
        let unavailable = self.builder.ins().bor(unord, empty);
        let denormal = self.builder.ins().band_not(denormal, unavailable);
        self.fpu_exception(denormal, 2)
    }

    fn fpu_compare_invalid(&mut self, inst: &Instruction, a: F80, b: F80, unordered: Value) -> Value {
        use iced_x86::Mnemonic::*;
        if matches!(inst.mnemonic(), Fucom | Fucomp | Fucompp | Fucomi | Fucomip) {
            let first = self.fpu_invalid_operand(a);
            let second = self.fpu_invalid_operand(b);
            self.builder.ins().bor(first, second)
        } else {
            unordered
        }
    }

    /// Resolve a compare's raw 80-bit source (and stack index): `FCOM`/`FUCOM` take `ST(i)` or memory; the `...I` forms two `ST` operands.
    fn fpu_cmp_src(&mut self, instruction: &Instruction) -> crate::Result<(F80, Value)> {
        if instruction.op_count() == 0 {
            // `fcom`/`fucom` with no operand compare against ST(1).
            return Ok(self.fpu_register_operand(1));
        }
        // The source is the last operand.
        let op_index = instruction.op_count() - 1;
        match self.operand_kind(instruction, op_index) {
            OpKind::Memory => self.fpu_load_mem_f80(instruction, op_index),
            OpKind::Register => {
                let i = self.fpu_st_index(instruction, op_index)?;
                Ok(self.fpu_register_operand(i))
            }
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("fpu-cmp-src-{:?}", other),
            }),
        }
    }

    /// FCOM/FCOMP/FUCOM/FUCOMP/FTST - compare `ST(0)` and set C0/C2/C3; `pop` selects the popping variant.
    pub(super) fn handle_fcom(
        &mut self,
        instruction: &Instruction,
        pops: u8,
    ) -> crate::Result<()> {
        let a = self.fpu_read_st_raw(0);
        let (b, b_denormal) = self.fpu_cmp_src(instruction)?;
        let empty = self.fpu_operands_empty(instruction);
        let blocked = self.fpu_exception(empty, 0x41);
        let (unord, eq, lt) = self.fpu_cmp_predicates(a, b);
        let invalid = self.fpu_compare_invalid(instruction, a, b, unord);
        let blocked_invalid = self.fpu_exception(invalid, 1);
        let blocked = self.builder.ins().bor(blocked, blocked_invalid);
        let blocked_denormal = self.fpu_compare_denormal(a, b_denormal, unord, empty);
        self.fpu_clear_c1();
        let done = self.fpu_begin_result(blocked);
        let unord = self.builder.ins().bor(unord, empty);

        // C3 = ZF-like (equal or unordered), C2 = unordered, C0 = CF-like
        // (less-than or unordered); C1 is cleared.
        let c3 = self.builder.ins().bor(eq, unord);
        let c0 = self.builder.ins().bor(lt, unord);
        let c3 = self.builder.ins().uextend(types::I32, c3);
        let c2 = self.builder.ins().uextend(types::I32, unord);
        let c0 = self.builder.ins().uextend(types::I32, c0);
        let c3 = self.builder.ins().ishl_imm_u(c3, 14);
        let c2 = self.builder.ins().ishl_imm_u(c2, 10);
        let c0 = self.builder.ins().ishl_imm_u(c0, 8);
        let cc = self.builder.ins().bor(c3, c2);
        let cc = self.builder.ins().bor(cc, c0);

        self.fpu_store_cc(cc);
        if pops != 0 { self.fpu_skip_result(blocked_denormal, done); }
        for _ in 0..pops {
            self.fpu_pop();
        }
        self.fpu_end_result(done);
        Ok(())
    }

    /// FCOMI/FCOMIP/FUCOMI/FUCOMIP - compare `ST(0)` with `ST(i)` and set ZF/PF/CF (OF/SF/AF cleared); `pop` selects the popping variant.
    pub(super) fn handle_fcomi(
        &mut self,
        instruction: &Instruction,
        pop: bool,
    ) -> crate::Result<()> {
        let a = self.fpu_read_st_raw(0);
        let (b, b_denormal) = self.fpu_cmp_src(instruction)?;
        let empty = self.fpu_operands_empty(instruction);
        let blocked = self.fpu_exception(empty, 0x41);
        let (unord, eq, lt) = self.fpu_cmp_predicates(a, b);
        let invalid = self.fpu_compare_invalid(instruction, a, b, unord);
        let blocked_invalid = self.fpu_exception(invalid, 1);
        let blocked = self.builder.ins().bor(blocked, blocked_invalid);
        let blocked_denormal = self.fpu_compare_denormal(a, b_denormal, unord, empty);
        self.fpu_clear_c1();
        let zero = self.builder.ins().iconst(types::I8, 0);
        self.set_flag(X86Flag::Overflow, zero)?;
        self.set_flag(X86Flag::Sign, zero)?;
        self.set_flag(X86Flag::Auxiliary, zero)?;
        let done = self.fpu_begin_result(blocked);
        let unord = self.builder.ins().bor(unord, empty);

        let zf = self.builder.ins().bor(eq, unord);
        let cf = self.builder.ins().bor(lt, unord);
        self.set_flag(X86Flag::Zero, zf)?;
        self.set_flag(X86Flag::Parity, unord)?;
        self.set_flag(X86Flag::Carry, cf)?;

        if pop {
            self.fpu_skip_result(blocked_denormal, done);
            self.fpu_pop();
        }
        self.fpu_end_result(done);
        Ok(())
    }

    /// Classify ST(0) without raising exceptions, including empty and unsupported encodings.
    pub(super) fn handle_fxam(&mut self, _: &Instruction) -> crate::Result<()> {
        let (mant, se) = self.fpu_read_st_raw(0);
        let exponent = self.builder.ins().band_imm_u(se, 0x7fff);
        let tiny = self.builder.ins().icmp_imm_s(IntCC::Equal, exponent, 0);
        let special = self.builder.ins().icmp_imm_s(IntCC::Equal, exponent, 0x7fff);
        let zero = self.builder.ins().icmp_imm_s(IntCC::Equal, mant, 0);
        let integer_bit = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, mant, 0);
        let infinity = self.builder.ins().icmp_imm_s(IntCC::Equal, mant, i64::MIN);
        let normal = self.builder.ins().iconst(types::I32, 0x400);
        let unsupported = self.builder.ins().iconst(types::I32, 0);
        let nan = self.builder.ins().iconst(types::I32, 0x100);
        let inf = self.builder.ins().iconst(types::I32, 0x500);
        let zeros = self.builder.ins().iconst(types::I32, 0x4000);
        let denormal = self.builder.ins().iconst(types::I32, 0x4400);
        let empty_class = self.builder.ins().iconst(types::I32, 0x4100);
        let special_class = self.builder.ins().select(infinity, inf, nan);
        let class = self.builder.ins().select(special, special_class, normal);
        let class = self.builder.ins().select(integer_bit, class, unsupported);
        let tiny_class = self.builder.ins().select(zero, zeros, denormal);
        let class = self.builder.ins().select(tiny, tiny_class, class);
        let empty = self.fpu_empty(0);
        let class = self.builder.ins().select(empty, empty_class, class);
        let sign = self.builder.ins().band_imm_u(se, 0x8000);
        let c1 = self.builder.ins().ushr_imm_u(sign, 6);
        let cc = self.builder.ins().bor(class, c1);
        self.fpu_store_cc(cc);
        Ok(())
    }

    /// FTST - compare `ST(0)` with `+0.0`, setting the status-word codes.
    pub(super) fn handle_ftst(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let a = self.fpu_read_st_raw(0);
        let zero_mant = self.builder.ins().iconst(types::I64, 0);
        let zero_se = self.builder.ins().iconst(types::I32, 0);
        let b_denormal = self.builder.ins().iconst(types::I8, 0);
        let empty = self.fpu_empty(0);
        let blocked = self.fpu_exception(empty, 0x41);
        let (unord, eq, lt) = self.fpu_cmp_predicates(a, (zero_mant, zero_se));
        let invalid = self.fpu_compare_invalid(instruction, a, (zero_mant, zero_se), unord);
        let blocked_invalid = self.fpu_exception(invalid, 1);
        let blocked = self.builder.ins().bor(blocked, blocked_invalid);
        self.fpu_compare_denormal(a, b_denormal, unord, empty);
        self.fpu_clear_c1();
        let done = self.fpu_begin_result(blocked);
        let unord = self.builder.ins().bor(unord, empty);
        let c3 = self.builder.ins().bor(eq, unord);
        let c0 = self.builder.ins().bor(lt, unord);
        let c3 = self.builder.ins().uextend(types::I32, c3);
        let c2 = self.builder.ins().uextend(types::I32, unord);
        let c0 = self.builder.ins().uextend(types::I32, c0);
        let c3 = self.builder.ins().ishl_imm_u(c3, 14);
        let c2 = self.builder.ins().ishl_imm_u(c2, 10);
        let c0 = self.builder.ins().ishl_imm_u(c0, 8);
        let cc = self.builder.ins().bor(c3, c2);
        let cc = self.builder.ins().bor(cc, c0);
        self.fpu_store_cc(cc);
        self.fpu_end_result(done);
        Ok(())
    }

    /// Merge condition-code bits `cc` (`I32`, in status-word positions) into the stored status word.
    fn fpu_store_cc(&mut self, cc: Value) {
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, off);
        let sw = self.builder.ins().uextend(types::I32, sw);
        let cleared = self.builder.ins().band_imm_u(sw, !SW_CC_MASK);
        let merged = self.builder.ins().bor(cleared, cc);
        let merged16 = self.builder.ins().ireduce(types::I16, merged);
        self.ctx_store(merged16, ctx, off);
    }

    /// FCMOVcc - copy `ST(i)` into `ST(0)` when `cond` (`I8`) is nonzero.
    fn handle_fcmov_cond(&mut self, instruction: &Instruction, cond: Value) -> crate::Result<()> {
        let op_index = instruction.op_count().saturating_sub(1);
        let i = self.fpu_st_index(instruction, op_index)?;
        let (cur_mant, cur_se) = self.fpu_read_st_raw(0);
        let (new_mant, new_se) = self.fpu_read_st_raw(i);
        let dst_empty = self.fpu_empty(0);
        let src_empty = self.fpu_empty(i);
        let empty = self.builder.ins().bor(dst_empty, src_empty);
        let blocked = self.fpu_exception(empty, 0x41);
        let done = self.fpu_begin_result(blocked);
        let sel_mant = self.builder.ins().select(cond, new_mant, cur_mant);
        let sel_se = self.builder.ins().select(cond, new_se, cur_se);
        let (mant, se) = self.fpu_indefinite_if(empty, (sel_mant, sel_se));
        self.fpu_write_st_raw(0, mant, se);
        let top = self.fpu_load_top();
        self.fpu_set_tag_phys(top, true);
        self.fpu_end_result(done);
        Ok(())
    }

    fn fpu_flag(&mut self, flag: X86Flag) -> Value {
        self.get_flag(flag)
    }

    /// FCMOVB - move if CF=1 (below).
    pub(super) fn handle_fcmovb(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let cf = self.fpu_flag(X86Flag::Carry);
        self.handle_fcmov_cond(instruction, cf)
    }

    /// FCMOVNB - move if CF=0 (not below).
    pub(super) fn handle_fcmovnb(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let cf = self.fpu_flag(X86Flag::Carry);
        let cond = self.builder.ins().icmp_imm_s(IntCC::Equal, cf, 0);
        self.handle_fcmov_cond(instruction, cond)
    }

    /// FCMOVE - move if ZF=1 (equal).
    pub(super) fn handle_fcmove(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let zf = self.fpu_flag(X86Flag::Zero);
        self.handle_fcmov_cond(instruction, zf)
    }

    /// FCMOVNE - move if ZF=0 (not equal).
    pub(super) fn handle_fcmovne(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let zf = self.fpu_flag(X86Flag::Zero);
        let cond = self.builder.ins().icmp_imm_s(IntCC::Equal, zf, 0);
        self.handle_fcmov_cond(instruction, cond)
    }

    /// FCMOVBE - move if CF=1 or ZF=1 (below or equal).
    pub(super) fn handle_fcmovbe(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let cf = self.fpu_flag(X86Flag::Carry);
        let zf = self.fpu_flag(X86Flag::Zero);
        let cond = self.builder.ins().bor(cf, zf);
        self.handle_fcmov_cond(instruction, cond)
    }

    /// FCMOVNBE - move if CF=0 and ZF=0 (above).
    pub(super) fn handle_fcmovnbe(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let cf = self.fpu_flag(X86Flag::Carry);
        let zf = self.fpu_flag(X86Flag::Zero);
        let cf_or_zf = self.builder.ins().bor(cf, zf);
        let cond = self.builder.ins().icmp_imm_s(IntCC::Equal, cf_or_zf, 0);
        self.handle_fcmov_cond(instruction, cond)
    }

    /// FCMOVU - move if PF=1 (unordered).
    pub(super) fn handle_fcmovu(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let pf = self.fpu_flag(X86Flag::Parity);
        self.handle_fcmov_cond(instruction, pf)
    }

    /// FCMOVNU - move if PF=0 (not unordered).
    pub(super) fn handle_fcmovnu(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let pf = self.fpu_flag(X86Flag::Parity);
        let cond = self.builder.ins().icmp_imm_s(IntCC::Equal, pf, 0);
        self.handle_fcmov_cond(instruction, cond)
    }

    /// FNSTSW - store the status word (with the live `TOP` field) to `AX` or a
    /// 16-bit memory operand.
    pub(super) fn handle_fnstsw(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let sw16 = self.fpu_status_word();

        match self.operand_kind(instruction, 0) {
            OpKind::Register => {
                let reg = self.operand_register(instruction, 0);
                self.set_reg_val(reg, sw16)?;
            }
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, 0)?;
                self.builder.ins().store(self.guest_flags, sw16, ptr, 0);
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("fnstsw-{:?}", other),
                });
            }
        }
        Ok(())
    }

    /// FNSTCW - store the control word to a 16-bit memory operand.
    pub(super) fn handle_fnstcw(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let ctx = self.fpu_ctx_ptr();
        let cw_off = std::mem::offset_of!(RegisterContext, fpu_cw) as i32;
        let cw = self.ctx_load(types::I16, ctx, cw_off);
        let ptr = self.get_mem_ptr(instruction, 0)?;
        self.builder.ins().store(self.guest_flags, cw, ptr, 0);
        Ok(())
    }

    fn fpu_pending_status(&mut self, sw: Value, cw: Value) -> Value {
        let unmasked = self.builder.ins().band_not(sw, cw);
        let exceptions = self.builder.ins().band_imm_u(unmasked, 0x3f);
        let pending = self.builder.ins().icmp_imm_s(IntCC::NotEqual, exceptions, 0);
        let clear = self.builder.ins().band_imm_u(sw, !0x8080);
        let set = self.builder.ins().bor_imm_u(clear, 0x8080);
        self.builder.ins().select(pending, set, clear)
    }

    fn fpu_decode_cw(&mut self, cw: Value) -> Value {
        let writable = self.builder.ins().band_imm_u(cw, 0x1f3f);
        self.builder.ins().bor_imm_u(writable, 0x40)
    }

    /// FLDCW - load the control word from a 16-bit memory operand.
    pub(super) fn handle_fldcw(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let ptr = self.get_mem_ptr(instruction, 0)?;
        let cw = self
            .builder
            .ins()
            .load(types::I16, self.guest_flags, ptr, 0);
        let ctx = self.fpu_ctx_ptr();
        let cw_off = std::mem::offset_of!(RegisterContext, fpu_cw) as i32;
        let cw = self.fpu_decode_cw(cw);
        self.ctx_store(cw, ctx, cw_off);
        let sw_off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, sw_off);
        let sw = self.fpu_pending_status(sw, cw);
        self.ctx_store(sw, ctx, sw_off);
        Ok(())
    }

    /// FINCSTP - increment `TOP` without touching the data registers.
    pub(super) fn handle_fincstp(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let top = self.fpu_load_top();
        let inc = self.builder.ins().iadd_imm_s(top, 1);
        let new_top = self.builder.ins().band_imm_u(inc, 7);
        self.fpu_store_top(new_top);
        self.fpu_clear_c1();
        Ok(())
    }

    /// FDECSTP - decrement `TOP` without touching the data registers.
    pub(super) fn handle_fdecstp(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let top = self.fpu_load_top();
        let dec = self.builder.ins().iadd_imm_s(top, -1);
        let new_top = self.builder.ins().band_imm_u(dec, 7);
        self.fpu_store_top(new_top);
        self.fpu_clear_c1();
        Ok(())
    }

    /// FFREE - mark `ST(i)` empty in the tag word without changing `TOP` or the data.
    pub(super) fn handle_ffree(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let i = self.fpu_st_index(instruction, 0)?;
        let top = self.fpu_load_top();
        let raw = self.builder.ins().iadd_imm_s(top, i as i64);
        let phys = self.builder.ins().band_imm_u(raw, 7);
        self.fpu_set_tag_phys(phys, false);
        if instruction.mnemonic() == iced_x86::Mnemonic::Ffreep {
            self.fpu_pop();
        }
        Ok(())
    }

    /// EMMS - mark every register empty in the tag word (MMX aliases the x87 stack); `TOP`, status and contents are unchanged.
    pub(super) fn handle_emms(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let empty = self.builder.ins().iconst(types::I32, 0);
        self.fpu_store_tag(empty);
        Ok(())
    }

    /// FNOP / FWAIT - no effect: no unmasked exception is ever raised, which is also why the `9B`-prefixed
    /// `FSTENV`/`FCLEX`/`FINIT` spellings work (iced decodes them as `WAIT` + the `FN` form).
    pub(super) fn handle_fpu_nop(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        Ok(())
    }

    /// The 16-bit status word as software sees it: the stored condition-code
    /// bits with the live `TOP` (bits 13-11) merged in.
    fn fpu_status_word(&mut self) -> Value {
        let ctx = self.fpu_ctx_ptr();
        let sw_off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, sw_off);
        let sw = self.builder.ins().uextend(types::I32, sw);
        let sw = self.builder.ins().band_imm_u(sw, !0x3800);
        let top = self.fpu_load_top();
        let top = self.builder.ins().band_imm_u(top, 7);
        let top_field = self.builder.ins().ishl_imm_u(top, 11);
        let sw = self.builder.ins().bor(sw, top_field);
        self.builder.ins().ireduce(types::I16, sw)
    }

    /// Expand the abridged tag word ([`RegisterContext::fpu_tag`]) into the architectural 16-bit form `FNSTENV`/`FNSAVE` write:
    /// two bits per register, `00` valid, `01` zero, `10` special, `11` empty.
    /// Non-empty classes are recomputed from the contents: exponent 0 with zero significand is zero; exponent `0x7FFF`,
    /// exponent 0 with nonzero significand, or a clear integer bit is special; anything else is valid.
    fn fpu_expand_tag_word(&mut self) -> Value {
        let abridged = self.fpu_load_tag();
        let ctx = self.fpu_ctx_ptr();
        let x87 = self.x87_flags();
        let fpr_off = std::mem::offset_of!(RegisterContext, fpr) as i32;

        let mut word = self.builder.ins().iconst(types::I32, 0);
        for i in 0..8i32 {
            let slot = fpr_off + i * 16;
            let mant = self.builder.ins().load(types::I64, x87, ctx, slot);
            let se = self.builder.ins().load(types::I16, x87, ctx, slot + 8);
            let se = self.builder.ins().uextend(types::I32, se);
            let exp = self.builder.ins().band_imm_u(se, 0x7FFF);

            let exp_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, exp, 0);
            let exp_nonzero = self.builder.ins().icmp_imm_s(IntCC::NotEqual, exp, 0);
            let exp_finite = self.builder.ins().icmp_imm_s(IntCC::NotEqual, exp, 0x7FFF);
            let mant_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, mant, 0);
            let integer_bit = self.builder.ins().ushr_imm_u(mant, 63);
            let integer_bit_set = self.builder.ins().icmp_imm_s(IntCC::Equal, integer_bit, 1);

            // zero: exponent 0 and significand 0.
            let is_zero = self.builder.ins().band(exp_zero, mant_zero);
            // valid: a finite normal with the integer bit set.
            let exp_normal = self.builder.ins().band(exp_finite, exp_nonzero);
            let is_valid = self.builder.ins().band(exp_normal, integer_bit_set);

            // 11 empty, else 01 zero, else 00 valid, else 10 special.
            let special = self.builder.ins().iconst(types::I32, 0b10);
            let valid = self.builder.ins().iconst(types::I32, 0b00);
            let zero = self.builder.ins().iconst(types::I32, 0b01);
            let empty = self.builder.ins().iconst(types::I32, 0b11);
            let tag = self.builder.ins().select(is_valid, valid, special);
            let tag = self.builder.ins().select(is_zero, zero, tag);

            let live = self.builder.ins().ushr_imm_u(abridged, i as i64);
            let live = self.builder.ins().band_imm_u(live, 1);
            let live = self.builder.ins().icmp_imm_s(IntCC::Equal, live, 1);
            let tag = self.builder.ins().select(live, tag, empty);

            let placed = self.builder.ins().ishl_imm_u(tag, (i * 2) as i64);
            word = self.builder.ins().bor(word, placed);
        }
        word
    }

    /// Collapse an architectural 16-bit tag word to the abridged form: live iff the two-bit field is not `11`.
    /// Lossy as `FXSAVE` is; the other classes are recoverable from the contents.
    fn fpu_collapse_tag_word(&mut self, full: Value) -> Value {
        let mut abridged = self.builder.ins().iconst(types::I32, 0);
        for i in 0..8i64 {
            let field = self.builder.ins().ushr_imm_u(full, i * 2);
            let field = self.builder.ins().band_imm_u(field, 3);
            let live = self.builder.ins().icmp_imm_s(IntCC::NotEqual, field, 0b11);
            let live = self.builder.ins().uextend(types::I32, live);
            let placed = self.builder.ins().ishl_imm_u(live, i);
            abridged = self.builder.ins().bor(abridged, placed);
        }
        abridged
    }

    /// The x87 environment operand width: `m14byte` (16-bit operand size) or `m28byte` (the 64-bit-mode default).
    fn fpu_env_is_32bit(instruction: &Instruction, who: &str) -> crate::Result<bool> {
        match instruction.memory_size() {
            MemorySize::FpuEnv28 | MemorySize::FpuState108 => Ok(true),
            MemorySize::FpuEnv14 | MemorySize::FpuState94 => Ok(false),
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("{}-{:?}", who, other),
            }),
        }
    }

    /// FNSTENV m14/m28byte - store the x87 environment (control, status and tag words, pointers), then mask every FP exception.
    /// The stored control word is the pre-masking copy (`feholdexcept` relies on this).
    /// `FIP`, `FCS`, the opcode, `FDP` and `FDS` are stored as zero: the last instruction's address is not tracked.
    pub(super) fn handle_fnstenv(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let wide = Self::fpu_env_is_32bit(instruction, "fnstenv")?;
        let ptr = self.get_mem_ptr(instruction, 0)?;

        self.fpu_store_environment(ptr, wide);
        let ctx = self.fpu_ctx_ptr();
        let cw_off = std::mem::offset_of!(RegisterContext, fpu_cw) as i32;
        let cw = self.ctx_load(types::I16, ctx, cw_off);

        // FNSTENV masks all six floating-point exceptions.
        let masked = self.builder.ins().bor_imm_u(cw, 0x3F);
        self.ctx_store(masked, ctx, cw_off);
        let sw_off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, sw_off);
        let sw = self.builder.ins().band_imm_u(sw, !0x8080);
        self.ctx_store(sw, ctx, sw_off);
        Ok(())
    }

    fn fpu_store_environment(&mut self, ptr: Value, wide: bool) {
        let ctx = self.fpu_ctx_ptr();
        let cw_off = std::mem::offset_of!(RegisterContext, fpu_cw) as i32;
        let cw = self.ctx_load(types::I16, ctx, cw_off);
        let sw = self.fpu_status_word();
        let tw = self.fpu_expand_tag_word();
        let tw = self.builder.ins().ireduce(types::I16, tw);

        let stride = if wide { 4 } else { 2 };
        // Zero the area first so reserved halves and unmodelled pointer fields are defined.
        let zero64 = self.builder.ins().iconst(types::I64, 0);
        let zero32 = self.builder.ins().iconst(types::I32, 0);
        let zero16 = self.builder.ins().iconst(types::I16, 0);
        if wide {
            for off in [0, 8, 16] {
                self.builder.ins().store(self.guest_flags, zero64, ptr, off);
            }
            self.builder.ins().store(self.guest_flags, zero32, ptr, 24);
        } else {
            self.builder.ins().store(self.guest_flags, zero64, ptr, 0);
            self.builder.ins().store(self.guest_flags, zero32, ptr, 8);
            self.builder.ins().store(self.guest_flags, zero16, ptr, 12);
        }
        self.builder.ins().store(self.guest_flags, cw, ptr, 0);
        self.builder.ins().store(self.guest_flags, sw, ptr, stride);
        self.builder
            .ins()
            .store(self.guest_flags, tw, ptr, stride * 2);
    }

    pub(super) fn handle_fnsave(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let wide = Self::fpu_env_is_32bit(instruction, "fnsave")?;
        let ptr = self.get_mem_ptr(instruction, 0)?;
        self.fpu_store_environment(ptr, wide);
        for i in 0..8 {
            let off = (if wide { 28 } else { 14 }) + 10 * i as i32;
            let (mant, se) = self.fpu_read_st_raw(i);
            let se = self.builder.ins().ireduce(types::I16, se);
            self.builder.ins().store(self.guest_flags, mant, ptr, off);
            self.builder.ins().store(self.guest_flags, se, ptr, off + 8);
        }
        self.handle_fninit(instruction)
    }

    /// FXSAVE m512byte - save the legacy x87 and SSE state image.
    /// Instruction and data pointers are not tracked by the register context, so those fields are zeroed.
    pub(super) fn handle_fxsave(&mut self, instruction: &Instruction) -> crate::Result<()> {
        match instruction.memory_size() {
            MemorySize::Fxsave_512Byte | MemorySize::Fxsave64_512Byte => {}
            other => return Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("fxsave-{:?}", other),
            }),
        }
        let ptr = self.get_mem_ptr(instruction, 0)?;
        let ctx = self.fpu_ctx_ptr();
        let cw = self.ctx_load(types::I16, ctx, std::mem::offset_of!(RegisterContext, fpu_cw) as i32);
        let sw = self.fpu_status_word();
        let tag = self.fpu_load_tag();
        self.builder.ins().store(self.guest_flags, cw, ptr, 0);
        self.builder.ins().store(self.guest_flags, sw, ptr, 2);
        self.builder.ins().store(self.guest_flags, tag, ptr, 4);
        // FOP and the instruction/data pointers/selectors are not represented in RegisterContext.
        let zero16 = self.builder.ins().iconst(types::I16, 0);
        let zero32 = self.builder.ins().iconst(types::I32, 0);
        let zero64 = self.builder.ins().iconst(types::I64, 0);
        self.builder.ins().store(self.guest_flags, zero16, ptr, 6);
        self.builder.ins().store(self.guest_flags, zero64, ptr, 8);
        self.builder.ins().store(self.guest_flags, zero64, ptr, 16);
        let mxcsr = self.ctx_load(types::I32, ctx, std::mem::offset_of!(RegisterContext, mxcsr) as i32);
        self.builder.ins().store(self.guest_flags, mxcsr, ptr, 24);
        let mxcsr_mask = self.builder.ins().iconst(types::I32, crate::arch::x86_64::context::MXCSR_MASK as i64);
        self.builder.ins().store(self.guest_flags, mxcsr_mask, ptr, 28);

        for i in 0..8 {
            let (mant, se) = self.fpu_read_st_raw(i);
            let off = 32 + i as i32 * 16;
            self.builder.ins().store(self.guest_flags, mant, ptr, off);
            let se = self.builder.ins().ireduce(types::I16, se);
            self.builder.ins().store(self.guest_flags, se, ptr, off + 8);
            self.builder.ins().store(self.guest_flags, zero32, ptr, off + 10);
            self.builder.ins().store(self.guest_flags, zero16, ptr, off + 14);
        }
        for i in 0u8..16 {
            let lo = self.get_xmm_lo(i);
            let hi = self.get_xmm_hi(i);
            let off = 160 + i as i32 * 16;
            self.builder.ins().store(self.guest_flags, lo, ptr, off);
            self.builder.ins().store(self.guest_flags, hi, ptr, off + 8);
        }
        // Bytes [416, 464) are reserved and zeroed. Bytes [464, 512) are software-owned
        // (Intel SDM: FXSAVE/FXSAVE64 do not modify them) and are preserved.
        for off in (416..464).step_by(8) {
            self.builder.ins().store(self.guest_flags, zero64, ptr, off);
        }
        Ok(())
    }

    /// FLDENV m14/m28byte - reload the environment saved by `FNSTENV`.
    /// The control word is verbatim, the tag word collapsed, `TOP` restored from status bits 13-11; pointer/opcode fields are ignored.
    /// Data registers are untouched (`FRSTOR` restores those).
    pub(super) fn handle_fldenv(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let wide = Self::fpu_env_is_32bit(instruction, "fldenv")?;
        let ptr = self.get_mem_ptr(instruction, 0)?;
        self.fpu_load_environment(ptr, wide);
        Ok(())
    }

    fn fpu_load_environment(&mut self, ptr: Value, wide: bool) {
        let stride = if wide { 4 } else { 2 };

        let cw = self
            .builder
            .ins()
            .load(types::I16, self.guest_flags, ptr, 0);
        let sw = self
            .builder
            .ins()
            .load(types::I16, self.guest_flags, ptr, stride);
        let tw = self
            .builder
            .ins()
            .load(types::I16, self.guest_flags, ptr, stride * 2);

        let ctx = self.fpu_ctx_ptr();
        let cw_off = std::mem::offset_of!(RegisterContext, fpu_cw) as i32;
        let sw_off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let cw = self.fpu_decode_cw(cw);
        self.ctx_store(cw, ctx, cw_off);
        let sw = self.fpu_pending_status(sw, cw);
        self.ctx_store(sw, ctx, sw_off);

        let sw32 = self.builder.ins().uextend(types::I32, sw);
        let top = self.builder.ins().ushr_imm_u(sw32, 11);
        let top = self.builder.ins().band_imm_u(top, 7);
        self.fpu_store_top(top);

        let tw32 = self.builder.ins().uextend(types::I32, tw);
        let abridged = self.fpu_collapse_tag_word(tw32);
        self.fpu_store_tag(abridged);
    }

    pub(super) fn handle_frstor(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let wide = Self::fpu_env_is_32bit(instruction, "frstor")?;
        let ptr = self.get_mem_ptr(instruction, 0)?;
        // Read the complete register image before committing the environment.
        let registers: [F80; 8] = std::array::from_fn(|i| {
            let off = (if wide { 28 } else { 14 }) + 10 * i as i32;
            let mant = self.builder.ins().load(types::I64, self.guest_flags, ptr, off);
            let se = self.builder.ins().load(types::I16, self.guest_flags, ptr, off + 8);
            (mant, self.builder.ins().uextend(types::I32, se))
        });
        self.fpu_load_environment(ptr, wide);
        for (i, (mant, se)) in registers.into_iter().enumerate() {
            self.fpu_write_st_raw(i as u32, mant, se);
        }
        Ok(())
    }

    /// FNCLEX - clear the exception flags (bits 7-0) and busy bit (15) of the status word; condition codes and `TOP` survive.
    pub(super) fn handle_fnclex(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let ctx = self.fpu_ctx_ptr();
        let sw_off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, sw_off);
        let cleared = self.builder.ins().band_imm_u(sw, !0x80FF);
        self.ctx_store(cleared, ctx, sw_off);
        Ok(())
    }

    /// FNINIT - reset the FPU: control word to [`X87_CW_RESET`], status word (and `TOP`) to zero, every register tagged empty; data is kept.
    pub(super) fn handle_fninit(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let ctx = self.fpu_ctx_ptr();
        let cw = self.builder.ins().iconst(types::I16, X87_CW_RESET as i64);
        let zero = self.builder.ins().iconst(types::I16, 0);
        let cw_off = std::mem::offset_of!(RegisterContext, fpu_cw) as i32;
        let sw_off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let top_off = std::mem::offset_of!(RegisterContext, fpu_top) as i32;
        let tag_off = std::mem::offset_of!(RegisterContext, fpu_tag) as i32;
        self.ctx_store(cw, ctx, cw_off);
        self.ctx_store(zero, ctx, sw_off);
        self.ctx_store(zero, ctx, top_off);
        self.ctx_store(zero, ctx, tag_off);
        Ok(())
    }
}
