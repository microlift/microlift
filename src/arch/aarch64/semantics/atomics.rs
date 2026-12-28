//! Cranelift's sequentially consistent atomics conservatively implement A64 ordering.

use super::{A64Instr, Lifter64, size_ty};
use crate::MicroliftError;
use crate::core::Atomic128Mode;
use cranelift::prelude::*;
use cranelift_codegen::ir::AtomicRmwOp as Rmw;
use yaxpeax_arm::armv8::a64::{Opcode::*, Operand};

impl Lifter64<'_> {
    pub(super) fn handle_atomic(&mut self, instr: &A64Instr) -> crate::Result<()> {
        let op = instr.inst.opcode;
        let unsupported = || MicroliftError::UnsupportedInstruction {
            mnemonic: format!("{op:?}"),
        };
        if matches!(op, DMB(_) | DSB(_)) {
            self.builder.ins().fence();
            return Ok(());
        }
        if let (
            CASP(_),
            [
                Operand::RegisterPair(size, rs),
                Operand::RegisterPair(_, rt),
                mem,
                _,
            ],
        ) = (op, instr.inst.operands)
        {
            let ty = size_ty(size);
            if ty == types::I64 && self.config.atomic128 == Atomic128Mode::Interpret {
                return self.interpret_unimplemented(instr);
            }
            let (addr, _) = self.mem_address(mem)?;
            let expected = [rs, rs + 1].map(|r| self.read_reg_val(r, false, ty));
            let replacement = [rt, rt + 1].map(|r| self.read_reg_val(r, false, ty));
            let ([lo, hi], _) = self.compare_exchange_pair(addr, expected, replacement);
            self.write_reg_val(rs, false, ty, lo);
            self.write_reg_val(rs + 1, false, ty, hi);
            return Ok(());
        }
        let [Operand::Register(size, rs), second, third, _] = instr.inst.operands else {
            return Err(unsupported());
        };
        let reg_ty = size_ty(size);
        let ty = match op {
            LDARB | LDAPRB | LDLARB | STLRB | STLLRB | CASB(_) | SWPB(_) | LDADDB(_)
            | LDCLRB(_) | LDEORB(_) | LDSETB(_) | LDSMINB(_) | LDSMAXB(_) | LDUMINB(_)
            | LDUMAXB(_) => types::I8,
            LDARH | LDAPRH | LDLARH | STLRH | STLLRH | CASH(_) | SWPH(_) | LDADDH(_)
            | LDCLRH(_) | LDEORH(_) | LDSETH(_) | LDSMINH(_) | LDSMAXH(_) | LDUMINH(_)
            | LDUMAXH(_) => types::I16,
            _ => reg_ty,
        };
        let flags = self.guest_flags;
        let (dest, val) = match op {
            LDAR | LDARB | LDARH | LDAPR | LDAPRB | LDAPRH | LDLAR | LDLARB | LDLARH => {
                let (addr, _) = self.mem_address(second)?;
                (rs, self.builder.ins().atomic_load(ty, flags, addr))
            }
            STLR | STLRB | STLRH | STLLR | STLLRB | STLLRH => {
                let (addr, _) = self.mem_address(second)?;
                let val = self.read_reg_val(rs, false, ty);
                self.builder.ins().atomic_store(flags, val, addr);
                return Ok(());
            }
            _ => {
                let Operand::Register(_, rt) = second else {
                    return Err(unsupported());
                };
                let (addr, _) = self.mem_address(third)?;
                let src = self.read_reg_val(rs, false, ty);
                if matches!(op, CAS(_) | CASB(_) | CASH(_)) {
                    let new = self.read_reg_val(rt, false, ty);
                    (rs, self.builder.ins().atomic_cas(flags, addr, src, new))
                } else {
                    let (kind, arg) = match op {
                        SWP(_) | SWPB(_) | SWPH(_) => (Rmw::Xchg, src),
                        LDADD(_) | LDADDB(_) | LDADDH(_) => (Rmw::Add, src),
                        LDCLR(_) | LDCLRB(_) | LDCLRH(_) => {
                            (Rmw::And, self.builder.ins().bnot(src))
                        }
                        LDEOR(_) | LDEORB(_) | LDEORH(_) => (Rmw::Xor, src),
                        LDSET(_) | LDSETB(_) | LDSETH(_) => (Rmw::Or, src),
                        LDSMIN(_) | LDSMINB(_) | LDSMINH(_) => (Rmw::Smin, src),
                        LDSMAX(_) | LDSMAXB(_) | LDSMAXH(_) => (Rmw::Smax, src),
                        LDUMIN(_) | LDUMINB(_) | LDUMINH(_) => (Rmw::Umin, src),
                        LDUMAX(_) | LDUMAXB(_) | LDUMAXH(_) => (Rmw::Umax, src),
                        _ => return Err(unsupported()),
                    };
                    (
                        rt,
                        self.builder.ins().atomic_rmw(ty, flags, kind, addr, arg),
                    )
                }
            }
        };
        let val = if ty == reg_ty {
            val
        } else {
            self.builder.ins().uextend(reg_ty, val)
        };
        self.write_reg_val(dest, false, reg_ty, val);
        Ok(())
    }
}
