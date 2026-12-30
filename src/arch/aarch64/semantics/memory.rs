//! Address generation and scalar transfers.
use super::{Lifter64, decode_reg, size_ty};
use crate::core::specialize::Spec;
use cranelift::prelude::*;
use yaxpeax_arm::armv8::a64::{Operand, ShiftStyle};

impl Lifter64<'_> {
    /// Resolves a memory operand to `(address, optional writeback)`; the writeback is the new base value to store after the access.
    pub(super) fn mem_address(
        &mut self,
        op: Operand,
    ) -> crate::Result<(Value, Option<(u16, Value)>)> {
        match op {
            Operand::RegPreIndex(base, imm, writeback) => {
                let base_val = self.read_addr_base(base);
                let addr = self.builder.ins().iadd_imm_s(base_val, imm as i64);
                let wb = if writeback { Some((base, addr)) } else { None };
                Ok((addr, wb))
            }
            Operand::RegPostIndexReg(base, index) => {
                let addr = self.read_addr_base(base);
                let delta = self.read_reg_val(index, false, types::I64);
                let next = self.builder.ins().iadd(addr, delta);
                Ok((addr, Some((base, next))))
            }
            Operand::RegPostIndex(base, imm) => {
                let base_val = self.read_addr_base(base);
                let new_base = self.builder.ins().iadd_imm_s(base_val, imm as i64);
                // Access uses the original base.
                Ok((base_val, Some((base, new_base))))
            }
            Operand::RegRegOffset(base, index, index_size, style, amount) => {
                let base_val = self.read_addr_base(base);
                let idx_val = self.read_reg_val(index, false, size_ty(index_size));
                let extended = match style {
                    ShiftStyle::UXTW => self.builder.ins().uextend(types::I64, idx_val),
                    ShiftStyle::SXTW => self.builder.ins().sextend(types::I64, idx_val),
                    ShiftStyle::LSL | ShiftStyle::SXTX => idx_val,
                    _ => return Err(Self::bad_operand("memory", op)),
                };
                let scaled = self.builder.ins().ishl_imm_u(extended, amount as i64);
                let addr = self.builder.ins().iadd(base_val, scaled);
                Ok((addr, None))
            }
            _ => Err(Self::bad_operand("memory", op)),
        }
    }

    /// Reads a memory base register; 31 is SP, never XZR.
    pub(super) fn read_addr_base(&mut self, num: u16) -> Value {
        self.read_reg_val(num, true, types::I64)
    }

    pub(super) fn apply_writeback(&mut self, wb: Option<(u16, Value)>) {
        if let Some((base, val)) = wb {
            self.write_reg_val(base, true, types::I64, val);
        }
    }

    pub(super) fn handle_ldr(
        &mut self,
        ip: u64,
        op0: Operand,
        op1: Operand,
        mem_ty: Option<Type>,
        signed: bool,
    ) -> crate::Result<()> {
        let (t, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("ldr", op0))?;
        let ty = size_ty(sz);
        let (addr, wb) = match op1 {
            Operand::PCOffset(offset) => (self.runtime_addr(ip.wrapping_add_signed(offset)), None),
            _ => self.mem_address(op1)?,
        };
        let mem_ty = mem_ty.unwrap_or(ty);
        let val = self.builder.ins().load(mem_ty, self.guest_flags, addr, 0);
        let val = if mem_ty == ty {
            val
        } else if signed {
            self.builder.ins().sextend(ty, val)
        } else {
            self.builder.ins().uextend(ty, val)
        };
        self.write_reg_val(t, false, ty, val);
        self.apply_writeback(wb);
        Ok(())
    }

    pub(super) fn handle_str(
        &mut self,
        op0: Operand,
        op1: Operand,
        mem_ty: Option<Type>,
    ) -> crate::Result<()> {
        let (t, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("str", op0))?;
        let ty = mem_ty.unwrap_or(size_ty(sz));
        let val = self.read_reg_val(t, false, ty);
        let (addr, wb) = self.mem_address(op1)?;
        self.builder.ins().store(self.guest_flags, val, addr, 0);
        self.apply_writeback(wb);
        Ok(())
    }

    fn moves_pairs(&self, element: Type) -> bool {
        element == types::I64 && self.config.specialization.allows(Spec::LoadStorePair)
    }

    /// `STP Rt, Rt2, [addr]`: store a pair to consecutive slots; writeback applied once after both.
    pub(super) fn handle_stp(
        &mut self,
        op0: Operand,
        op1: Operand,
        op2: Operand,
    ) -> crate::Result<()> {
        let (t1, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("stp", op0))?;
        let (t2, _, _) = decode_reg(op1).ok_or_else(|| Self::bad_operand("stp", op1))?;
        let ty = size_ty(sz);
        let elem = ty.bytes() as i32;
        let v1 = self.read_reg_val(t1, false, ty);
        let v2 = self.read_reg_val(t2, false, ty);
        let (addr, wb) = self.mem_address(op2)?;
        if self.moves_pairs(ty) {
            let pair = self.builder.ins().iconcat(v1, v2);
            self.builder.ins().store(self.guest_flags, pair, addr, 0);
        } else {
            self.builder.ins().store(self.guest_flags, v1, addr, 0);
            self.builder.ins().store(self.guest_flags, v2, addr, elem);
        }
        self.apply_writeback(wb);
        Ok(())
    }

    /// `LDP Rt, Rt2, [addr]`: load a pair from consecutive slots, original address; writeback applied once after. See [`Self::handle_stp`].
    pub(super) fn handle_ldp(
        &mut self,
        op0: Operand,
        op1: Operand,
        op2: Operand,
        signed_words: bool,
    ) -> crate::Result<()> {
        let (t1, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("ldp", op0))?;
        let (t2, _, _) = decode_reg(op1).ok_or_else(|| Self::bad_operand("ldp", op1))?;
        let ty = size_ty(sz);
        let mem_ty = if signed_words { types::I32 } else { ty };
        let (addr, wb) = self.mem_address(op2)?;
        let (v1, v2) = if self.moves_pairs(mem_ty) {
            let pair = self
                .builder
                .ins()
                .load(types::I128, self.guest_flags, addr, 0);
            self.builder.ins().isplit(pair)
        } else {
            let second = mem_ty.bytes() as i32;
            (
                self.builder.ins().load(mem_ty, self.guest_flags, addr, 0),
                self.builder
                    .ins()
                    .load(mem_ty, self.guest_flags, addr, second),
            )
        };
        let (v1, v2) = if signed_words {
            (
                self.builder.ins().sextend(ty, v1),
                self.builder.ins().sextend(ty, v2),
            )
        } else {
            (v1, v2)
        };
        self.write_reg_val(t1, false, ty, v1);
        self.write_reg_val(t2, false, ty, v2);
        self.apply_writeback(wb);
        Ok(())
    }
}
