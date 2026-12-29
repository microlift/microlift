//! Cranelift's sequentially consistent atomics conservatively implement A64 ordering.

use super::{A64Instr, Lifter64, size_ty};
use crate::MicroliftError;
use crate::arch::aarch64::context::{EXCLUSIVE_ADDRESS, EXCLUSIVE_SIZE, EXCLUSIVE_VALUE};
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
        if op == CLREX {
            self.clear_exclusive();
            return Ok(());
        }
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
            LDXRB | LDAXRB | STXRB | STLXRB | LDARB | LDAPRB | LDAPURB | LDAPURSB | LDLARB
            | STLRB | STLURB | STLLRB | CASB(_) | SWPB(_) | LDADDB(_) | LDCLRB(_) | LDEORB(_) | LDSETB(_) | LDSMINB(_)
            | LDSMAXB(_) | LDUMINB(_) | LDUMAXB(_) => types::I8,
            LDXRH | LDAXRH | STXRH | STLXRH | LDARH | LDAPRH | LDAPURH | LDAPURSH | LDLARH
            | STLRH | STLURH | STLLRH | CASH(_) | SWPH(_) | LDADDH(_) | LDCLRH(_) | LDEORH(_) | LDSETH(_) | LDSMINH(_)
            | LDSMAXH(_) | LDUMINH(_) | LDUMAXH(_) => types::I16,
            LDAPURSW => types::I32,
            // The first operand of STXR is always a W status register.
            STXR | STLXR => match second {
                Operand::Register(size, _) => size_ty(size),
                _ => return Err(unsupported()),
            },
            _ => reg_ty,
        };
        let flags = self.guest_flags;
        let (dest, val) = match op {
            LDXR | LDAXR | LDXRB | LDAXRB | LDXRH | LDAXRH => {
                let (addr, _) = self.mem_address(second)?;
                let val = self.builder.ins().atomic_load(ty, flags, addr);
                let word = if ty == types::I64 {
                    val
                } else {
                    self.builder.ins().uextend(types::I64, val)
                };
                let ctx = self.builder.use_var(self.state.context_ptr);
                let size = self.builder.ins().iconst(types::I64, i64::from(ty.bytes()));
                self.ctx_store(addr, ctx, EXCLUSIVE_ADDRESS);
                self.ctx_store(word, ctx, EXCLUSIVE_VALUE);
                self.ctx_store(size, ctx, EXCLUSIVE_SIZE);
                self.write_reg_val(rs, false, types::I64, word);
                return Ok(());
            }
            STXR | STLXR | STXRB | STLXRB | STXRH | STLXRH => {
                let Operand::Register(_, rt) = second else {
                    return Err(unsupported());
                };
                let (addr, _) = self.mem_address(third)?;
                let new = self.read_reg_val(rt, false, ty);
                let status = self.store_exclusive(addr, ty, new);
                self.write_reg_val(rs, false, types::I32, status);
                return Ok(());
            }
            LDAPURSB | LDAPURSH | LDAPURSW => {
                let (addr, _) = self.mem_address(second)?;
                let val = self.builder.ins().atomic_load(ty, flags, addr);
                let val = self.builder.ins().sextend(reg_ty, val);
                self.write_reg_val(rs, false, reg_ty, val);
                return Ok(());
            }
            LDAR | LDARB | LDARH | LDAPR | LDAPRB | LDAPRH | LDAPUR | LDAPURB | LDAPURH | LDLAR
            | LDLARB | LDLARH => {
                let (addr, _) = self.mem_address(second)?;
                (rs, self.builder.ins().atomic_load(ty, flags, addr))
            }
            STLR | STLRB | STLRH | STLUR | STLURB | STLURH | STLLR | STLLRB | STLLRH => {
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

    pub(super) fn clear_exclusive(&mut self) {
        let ctx = self.builder.use_var(self.state.context_ptr);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.ctx_store(zero, ctx, EXCLUSIVE_SIZE);
    }

    fn store_exclusive(&mut self, addr: Value, ty: Type, new: Value) -> Value {
        let ctx = self.builder.use_var(self.state.context_ptr);
        let reserved = self.ctx_load(types::I64, ctx, EXCLUSIVE_ADDRESS);
        let size = self.ctx_load(types::I64, ctx, EXCLUSIVE_SIZE);
        let same_addr = self.builder.ins().icmp(IntCC::Equal, reserved, addr);
        let same_size = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::Equal, size, i64::from(ty.bytes()));
        let matches = self.builder.ins().band(same_addr, same_size);

        // A failed local check must not touch guest memory.
        let attempt = self.builder.create_block();
        let done = self.builder.create_block();
        let status = self.builder.append_block_param(done, types::I32);
        let failure = self.builder.ins().iconst(types::I32, 1);
        self.builder
            .ins()
            .brif(matches, attempt, &[], done, &[failure.into()]);
        self.builder.switch_to_block(attempt);
        let saved = self.ctx_load(types::I64, ctx, EXCLUSIVE_VALUE);
        let expected = if ty == types::I64 {
            saved
        } else {
            self.builder.ins().ireduce(ty, saved)
        };
        // FIXME (ACCURACY): CAS cannot detect same-value or ABA writes by another PE.
        let old = self
            .builder
            .ins()
            .atomic_cas(self.guest_flags, addr, expected, new);
        let failed = self.builder.ins().icmp(IntCC::NotEqual, old, expected);
        let failed = self.builder.ins().uextend(types::I32, failed);
        self.builder.ins().jump(done, &[failed.into()]);
        self.builder.switch_to_block(done);
        self.clear_exclusive();
        status
    }
}
