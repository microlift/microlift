//! A64 pinned slots. Integer slots 0..30 are X registers, 31 is SP.

use super::{
    Lifter64,
    regs::{Aarch64RegState, FLAG_ORDER},
};
use crate::core::pin::PinnedReg;
use cranelift::prelude::*;

pub const SP: PinnedReg = PinnedReg::gpr(31);
pub const LR: PinnedReg = PinnedReg::gpr(30);

/// Pin together. Arithmetic carries the sign-aligned result and both addends.
/// Only the sign of the last addend matters, leaving bit zero as the explicit tag.
pub const LAZY_FLAGS: [PinnedReg; 3] = [PinnedReg::gpr(32), PinnedReg::gpr(33), PinnedReg::gpr(34)];
const EXPLICIT: i64 = 1;

fn pack(b: &mut FunctionBuilder, flags: [Value; 4]) -> Value {
    let mut bits = b.ins().iconst(types::I64, 0);
    for (i, flag) in flags.into_iter().enumerate() {
        let val = b.ins().uextend(types::I64, flag);
        let val = b.ins().ishl_imm_u(val, i as i64);
        bits = b.ins().bor(bits, val);
    }
    bits
}

fn decode(b: &mut FunctionBuilder, [result, a, tag]: [Value; 3]) -> [Value; 4] {
    let explicit = b.ins().band_imm_u(tag, EXPLICIT);
    let n = b.ins().icmp_imm_s(IntCC::SignedLessThan, result, 0);
    let z = b.ins().icmp_imm_s(IntCC::Equal, result, 0);
    // Carry out is the majority of the addend sign bits and the inverted result sign.
    let both = b.ins().band(a, tag);
    let either = b.ins().bor(a, tag);
    let propagated = b.ins().band_not(either, result);
    let carry = b.ins().bor(both, propagated);
    let c = b.ins().icmp_imm_s(IntCC::SignedLessThan, carry, 0);
    let first = b.ins().bxor(a, result);
    let second = b.ins().bxor(tag, result);
    let overflow = b.ins().band(first, second);
    let v = b.ins().icmp_imm_s(IntCC::SignedLessThan, overflow, 0);
    std::array::from_fn(|i| {
        let shifted = b.ins().ushr_imm_u(result, i as i64);
        let bit = b.ins().band_imm_u(shifted, 1);
        let bit = b.ins().ireduce(types::I8, bit);
        b.ins().select(explicit, bit, [n, z, c, v][i])
    })
}

pub(super) fn load(
    b: &mut FunctionBuilder,
    ctx: Value,
    flags: MemFlagsData,
    reg: PinnedReg,
) -> Value {
    if reg == LAZY_FLAGS[0] {
        let values = FLAG_ORDER.map(|flag| {
            b.ins().load(
                types::I8,
                flags,
                ctx,
                Aarch64RegState::get_flag_offset(flag),
            )
        });
        pack(b, values)
    } else {
        b.ins()
            .iconst(types::I64, if reg == LAZY_FLAGS[2] { EXPLICIT } else { 0 })
    }
}

pub(super) fn store(
    b: &mut FunctionBuilder,
    ctx: Value,
    flags: MemFlagsData,
    slots: &[(PinnedReg, Value)],
) {
    if slots.is_empty() {
        return;
    }
    let values = LAZY_FLAGS.map(|reg| slots.iter().find(|s| s.0 == reg).unwrap().1);
    for (flag, val) in FLAG_ORDER.into_iter().zip(decode(b, values)) {
        b.ins()
            .store(flags, val, ctx, Aarch64RegState::get_flag_offset(flag));
    }
}

impl Lifter64<'_> {
    pub(crate) fn decode_flags(&mut self) {
        if let Some(vars) = self.state.lazy_flags {
            let slots = vars.map(|v| self.builder.use_var(v));
            for (flag, val) in FLAG_ORDER.into_iter().zip(decode(&mut self.builder, slots)) {
                self.builder.def_var(self.state.flags[&flag], val);
                self.record_flag_value(val);
            }
            self.state.flags_dirty = false;
        }
    }

    pub(crate) fn settle_flags(&mut self) {
        if let Some(vars) = self.state.lazy_flags
            && self.state.flags_dirty
        {
            let values = FLAG_ORDER.map(|f| self.builder.use_var(self.state.flags[&f]));
            let bits = pack(&mut self.builder, values);
            let zero = self.builder.ins().iconst(types::I64, 0);
            let tag = self.builder.ins().iconst(types::I64, EXPLICIT);
            for (var, val) in vars.into_iter().zip([bits, zero, tag]) {
                self.builder.def_var(var, val);
            }
            self.state.flags_dirty = false;
        }
    }

    /// A subtraction is addition of the complemented operand and carry-in one.
    pub(crate) fn defer_add(&mut self, result: Value, lhs: Value, rhs: Value, subtract: bool) {
        let Some(vars) = self.state.lazy_flags else {
            return;
        };
        let rhs = if subtract {
            self.builder.ins().bnot(rhs)
        } else {
            rhs
        };
        let [result, lhs, rhs] = [result, lhs, rhs].map(|val| {
            if self.builder.func.dfg.value_type(val) == types::I32 {
                let wide = self.builder.ins().uextend(types::I64, val);
                self.builder.ins().ishl_imm_u(wide, 32)
            } else {
                val
            }
        });
        let sign = self.builder.ins().band_imm_u(rhs, i64::MIN);
        for (var, val) in vars.into_iter().zip([result, lhs, sign]) {
            self.builder.def_var(var, val);
        }
        self.state.flags_dirty = false;
    }
}
