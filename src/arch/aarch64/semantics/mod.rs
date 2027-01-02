//! A64 dispatch, integer arithmetic and condition codes.

mod aggregate;
mod atomics;
mod control;
mod imports;
mod memory;
mod pauth;
mod simd;

use crate::core::crypto::crc32::{Crc32Kernel, Polynomial};
use crate::MicroliftError;
use crate::arch::aarch64::decode::A64Instr;
use crate::arch::aarch64::regs::{FLAG_ORDER, FlagGuard, FlagOrigin, FlagSource, Nzcv, ZR};
use crate::arch::aarch64::sync::SP_SLOT;
use crate::arch::aarch64::context::{FP_ENVIRONMENT, TPIDRRO_OFFSET};
use crate::arch::aarch64::Lifter64;
use crate::core::AddressMode;
use crate::core::exit::{ExitReason, TransferKind};
use crate::core::regsync::RegSlot;
use cranelift::prelude::*;
use cranelift_codegen::ir::condcodes::CondCode;
use cranelift_codegen::ir::{InstructionData, Opcode as ClifOpcode};
use yaxpeax_arm::armv8::a64::{Opcode, Operand, ShiftStyle, SizeCode};

/// Decodes a register operand to `(reg_number, size, sp_form)`; `sp_form` means register 31 is SP, not XZR.
fn decode_reg(op: Operand) -> Option<(u16, SizeCode, bool)> {
    match op {
        Operand::Register(sz, n) => Some((n, sz, false)),
        Operand::RegisterOrSP(sz, n) => Some((n, sz, true)),
        _ => None,
    }
}

fn size_ty(sz: SizeCode) -> Type {
    match sz {
        SizeCode::X => types::I64,
        SizeCode::W => types::I32,
    }
}

/// The page `ADRP` computes with, whatever the translation granule.
const ADRP_PAGE: u64 = 4096;

const FPCR: u16 = 0x5a20;
const FPSR: u16 = 0x5a21;
const FPSR_QC: u32 = 1 << 27;
const TPIDR_EL0: u16 = 0x5e82;
const TPIDRRO_EL0: u16 = 0x5e83;

impl<'a> Lifter64<'a> {
    pub fn handle_instruction(&mut self, instr: &A64Instr) -> crate::Result<()> {
        if let Some(taken) = crate::arch::aarch64::decode::zero_register_branch(instr) {
            return if taken {
                self.handle_b(instr, TransferKind::ConditionalJump)
            } else {
                Ok(())
            };
        }
        let result = self.lift_decoded(instr);
        match result {
            Err(MicroliftError::UnsupportedInstruction { .. })
                if self.config.interpreter_fallback =>
            {
                self.interpret_unimplemented(instr)
            }
            other => other,
        }
    }

    fn lift_decoded(&mut self, instr: &A64Instr) -> crate::Result<()> {
        let [op0, op1, op2, op3] = instr.inst.operands;
        if crate::arch::aarch64::decode::vector_mask(instr) != 0 {
            return self.handle_simd(instr);
        }
        match instr.inst.opcode {
            Opcode::MOVZ => self.handle_movz(op0, op1),
            Opcode::MOVN => self.handle_movn(op0, op1),
            Opcode::MOVK => self.handle_movk(op0, op1),
            Opcode::ADC | Opcode::ADCS | Opcode::SBC | Opcode::SBCS => {
                self.handle_carry(op0, op1, op2, instr.inst.opcode)
            }
            Opcode::ADD => self.handle_addsub(op0, op1, op2, false, false),
            Opcode::ADDS => self.handle_addsub(op0, op1, op2, false, true),
            Opcode::SUB => self.handle_addsub(op0, op1, op2, true, false),
            Opcode::SUBS => self.handle_addsub(op0, op1, op2, true, true),
            Opcode::AND => self.handle_logical(op0, op1, op2, LogicOp::And),
            Opcode::ORR => self.handle_logical(op0, op1, op2, LogicOp::Or),
            Opcode::EOR => self.handle_logical(op0, op1, op2, LogicOp::Xor),
            // TST is ANDS to the zero register.
            Opcode::ANDS | Opcode::BICS => {
                self.handle_ands(op0, op1, op2, instr.inst.opcode == Opcode::BICS)
            }
            Opcode::ORN => self.handle_logical_neg(op0, op1, op2, LogicOp::Or),
            Opcode::EON => self.handle_logical_neg(op0, op1, op2, LogicOp::Xor),
            Opcode::BIC => self.handle_logical_neg(op0, op1, op2, LogicOp::And),
            Opcode::CCMP | Opcode::CCMN => {
                self.handle_cond_compare(op0, op1, op2, op3, instr.inst.opcode == Opcode::CCMP)
            }
            Opcode::CSEL => self.handle_csel(op0, op1, op2, op3),
            Opcode::CSINC => self.handle_cs_variant(op0, op1, op2, op3, CsVariant::Inc),
            Opcode::CSINV => self.handle_cs_variant(op0, op1, op2, op3, CsVariant::Inv),
            Opcode::CSNEG => self.handle_cs_variant(op0, op1, op2, op3, CsVariant::Neg),
            Opcode::SMULH | Opcode::UMULH => {
                let (rd, _, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("mulh", op0))?;
                let n = self.read_source(op1, types::I64)?;
                let m = self.read_source(op2, types::I64)?;
                let high = if instr.inst.opcode == Opcode::SMULH {
                    self.builder.ins().smulhi(n, m)
                } else {
                    self.builder.ins().umulhi(n, m)
                };
                self.write_reg_val(rd, false, types::I64, high);
                Ok(())
            }
            Opcode::MADD
            | Opcode::MSUB
            | Opcode::SMADDL
            | Opcode::SMSUBL
            | Opcode::UMADDL
            | Opcode::UMSUBL => self.handle_madd(op0, op1, op2, op3, instr.inst.opcode),
            Opcode::UDIV => self.handle_div(op0, op1, op2, false),
            Opcode::SDIV => self.handle_div(op0, op1, op2, true),
            Opcode::EXTR => self.handle_extr(op0, op1, op2, op3),
            Opcode::LSLV => self.handle_shift_var(op0, op1, op2, ShiftStyle::LSL),
            Opcode::LSRV => self.handle_shift_var(op0, op1, op2, ShiftStyle::LSR),
            Opcode::ASRV => self.handle_shift_var(op0, op1, op2, ShiftStyle::ASR),
            Opcode::RORV => self.handle_shift_var(op0, op1, op2, ShiftStyle::ROR),
            Opcode::CLS => self.handle_bit_unary(op0, op1, BitUnary::Cls),
            Opcode::SBFM | Opcode::UBFM | Opcode::BFM => {
                self.handle_bitfield(op0, op1, op2, op3, instr.inst.opcode)
            }
            Opcode::CLZ => self.handle_bit_unary(op0, op1, BitUnary::Clz),
            Opcode::RBIT => self.handle_bit_unary(op0, op1, BitUnary::Rbit),
            Opcode::REV16 => self.handle_bit_unary(op0, op1, BitUnary::Rev16),
            Opcode::REV32 => self.handle_bit_unary(op0, op1, BitUnary::Rev32),
            Opcode::REV => self.handle_bit_unary(op0, op1, BitUnary::Rev),
            Opcode::ADRP => self.handle_adrp(instr, op0),
            Opcode::ADR => self.handle_adr(instr, op0),
            Opcode::LDR | Opcode::LDTR | Opcode::LDUR => {
                self.handle_ldr(instr.ip, op0, op1, None, false)
            }
            Opcode::LDRB | Opcode::LDTRB | Opcode::LDURB => {
                self.handle_ldr(instr.ip, op0, op1, Some(types::I8), false)
            }
            Opcode::LDRH | Opcode::LDTRH | Opcode::LDURH => {
                self.handle_ldr(instr.ip, op0, op1, Some(types::I16), false)
            }
            Opcode::LDRSB | Opcode::LDTRSB | Opcode::LDURSB => {
                self.handle_ldr(instr.ip, op0, op1, Some(types::I8), true)
            }
            Opcode::LDRSH | Opcode::LDTRSH | Opcode::LDURSH => {
                self.handle_ldr(instr.ip, op0, op1, Some(types::I16), true)
            }
            Opcode::LDRSW | Opcode::LDTRSW | Opcode::LDURSW => {
                self.handle_ldr(instr.ip, op0, op1, Some(types::I32), true)
            }
            Opcode::STR | Opcode::STTR | Opcode::STUR => self.handle_str(op0, op1, None),
            Opcode::STRB | Opcode::STTRB | Opcode::STURB => {
                self.handle_str(op0, op1, Some(types::I8))
            }
            Opcode::STRH | Opcode::STTRH | Opcode::STURH => {
                self.handle_str(op0, op1, Some(types::I16))
            }
            Opcode::STP | Opcode::STNP => self.handle_stp(op0, op1, op2),
            Opcode::LDP | Opcode::LDNP => self.handle_ldp(op0, op1, op2, false),
            Opcode::LDPSW => self.handle_ldp(op0, op1, op2, true),
            Opcode::B => self.handle_b(instr, TransferKind::DirectJump),
            Opcode::Bcc(14 | 15) | Opcode::BCcc(14 | 15) => {
                self.handle_b(instr, TransferKind::ConditionalJump)
            }
            Opcode::Bcc(cond) | Opcode::BCcc(cond) => self.handle_bcc(instr, cond),
            Opcode::CBZ => self.handle_cb(instr, op0, true),
            Opcode::CBNZ => self.handle_cb(instr, op0, false),
            Opcode::TBZ => self.handle_tb(instr, op0, op1, true),
            Opcode::TBNZ => self.handle_tb(instr, op0, op1, false),
            Opcode::BR => {
                let target = self.read_source(op0, types::I64)?;
                self.emit_runtime_indirect_jump(target)
            }
            Opcode::BL => self.handle_bl(instr),
            Opcode::BLR => self.handle_blr(op0),
            Opcode::RET => self.handle_ret(op0),
            Opcode::BRK => {
                let Operand::Imm16(code) = op0 else {
                    return Err(Self::bad_operand("brk", op0));
                };
                let pc = self.runtime_addr(instr.ip);
                self.sync_to_context(Some(pc), ExitReason::Breakpoint)?;
                self.write_exit_code(u32::from(code));
                self.resumes_at(self.current_ip);
                self.emit_host_return();
                self.block_terminated = true;
                Ok(())
            }
            // The pinned decoder represents CFINV as an MSR immediate.
            Opcode::MSR if (op0, op1) == (Operand::PstateField(0), Operand::Imm16(0)) => {
                let carry = self.get_flag(Nzcv::C);
                let inverted = self.builder.ins().bxor_imm_u(carry, 1);
                self.set_flag(Nzcv::C, inverted);
                Ok(())
            }
            Opcode::MRS if matches!(op1, Operand::SystemReg(FPCR | FPSR)) => {
                let (rd, _, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("mrs", op0))?;
                let offset = if op1 == Operand::SystemReg(FPSR) {
                    self.publish_fp_status();
                    FP_ENVIRONMENT.guest_status_offset
                } else {
                    FP_ENVIRONMENT.guest_control_offset
                };
                let ctx = self.builder.use_var(self.state.context_ptr);
                let val = self.ctx_load(types::I32, ctx, offset);
                self.write_reg_val(rd, false, types::I32, val);
                Ok(())
            }
            Opcode::MSR if matches!(op0, Operand::SystemReg(FPCR | FPSR)) => {
                let val = self.read_source(op1, types::I32)?;
                let (offset, mask) = if op0 == Operand::SystemReg(FPCR) {
                    self.publish_fp_status();
                    (
                        FP_ENVIRONMENT.guest_control_offset,
                        FP_ENVIRONMENT.host_control(u32::MAX),
                    )
                } else {
                    (
                        FP_ENVIRONMENT.guest_status_offset,
                        u64::from(FP_ENVIRONMENT.guest_flags(u64::MAX) | FPSR_QC),
                    )
                };
                let val = self.builder.ins().band_imm_u(val, mask as i64);
                let ctx = self.builder.use_var(self.state.context_ptr);
                self.ctx_store(val, ctx, offset);
                self.reload_fp_environment();
                // Repeating a comparison now could see other modes or raise its flags again.
                self.state.flag_source = None;
                Ok(())
            }
            Opcode::MRS if op1 == Operand::SystemReg(0x5a10) => {
                let mut value = self.builder.ins().iconst(types::I64, 0);
                for (shift, flag) in (28..=31).rev().zip(FLAG_ORDER) {
                    let bit = self.get_flag(flag);
                    let bit = self.builder.ins().uextend(types::I64, bit);
                    let positioned = self.builder.ins().ishl_imm_u(bit, shift);
                    value = self.builder.ins().bor(value, positioned);
                }
                if let Operand::Register(SizeCode::X, rd) = op0 {
                    self.write_reg_val(rd, false, types::I64, value);
                }
                Ok(())
            }
            Opcode::MSR if op0 == Operand::SystemReg(0x5a10) => {
                let value = self.read_source(op1, types::I64)?;
                for (shift, flag) in (28..=31).rev().zip(FLAG_ORDER) {
                    let shifted = self.builder.ins().ushr_imm_u(value, shift);
                    let bit = self.builder.ins().band_imm_u(shifted, 1);
                    self.set_flag(flag, bit);
                }
                Ok(())
            }
            Opcode::MRS if op1 == Operand::SystemReg(TPIDR_EL0) => {
                let value = self.builder.use_var(self.state.tpidr_el0);
                if let Operand::Register(SizeCode::X, rd) = op0 {
                    self.write_reg_val(rd, false, types::I64, value);
                }
                Ok(())
            }
            Opcode::MSR if op0 == Operand::SystemReg(TPIDR_EL0) => {
                let value = self.read_source(op1, types::I64)?;
                self.builder.def_var(self.state.tpidr_el0, value);
                self.mark_written(crate::arch::aarch64::sync::TPIDR_SLOT);
                Ok(())
            }
            // Writable from EL1 only, so an MSR falls through and is refused.
            Opcode::MRS if op1 == Operand::SystemReg(TPIDRRO_EL0) => {
                let (rd, _, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("mrs", op0))?;
                let ctx = self.builder.use_var(self.state.context_ptr);
                let value = self.ctx_load(types::I64, ctx, TPIDRRO_OFFSET);
                self.write_reg_val(rd, false, types::I64, value);
                Ok(())
            }
            Opcode::RMIF => {
                let value = self.read_source(op0, types::I64)?;
                let Operand::Imm16(shift) = op1 else {
                    return Err(Self::bad_operand("rmif", op1));
                };
                let Operand::Imm16(mask) = op2 else {
                    return Err(Self::bad_operand("rmif", op2));
                };
                let rotated = self.builder.ins().rotr_imm_u(value, i64::from(shift));
                for (bit, flag) in (0..4).rev().zip(FLAG_ORDER) {
                    if mask & (1 << bit) != 0 {
                        let shifted = self.builder.ins().ushr_imm_u(rotated, bit);
                        let value = self.builder.ins().band_imm_u(shifted, 1);
                        self.set_flag(flag, value);
                    }
                }
                Ok(())
            }
            Opcode::SETF8 | Opcode::SETF16 => {
                let bits = if instr.inst.opcode == Opcode::SETF8 {
                    8
                } else {
                    16
                };
                let value = self.read_source(op0, types::I32)?;
                let low = self.builder.ins().ishl_imm_u(value, 32 - bits);
                self.set_nz(low, types::I32);
                let above = self.builder.ins().ushr_imm_u(value, bits);
                let above = self.builder.ins().band_imm_u(above, 1);
                let sign = self.get_flag(Nzcv::N);
                let above = self.builder.ins().ireduce(types::I8, above);
                let overflow = self.builder.ins().bxor(sign, above);
                self.set_flag(Nzcv::V, overflow);
                Ok(())
            }
            Opcode::SVC => self.handle_svc(op0),
            Opcode::HINT if (op0, op1) == (Operand::ControlReg(0), Operand::Immediate(1)) => {
                if self
                    .config
                    .specialization
                    .allows(crate::core::specialize::Spec::SpinLoopHint)
                {
                    self.builder.ins().spin_hint();
                }
                Ok(())
            }
            // Rewritten code reaches a lift by invalidation, never by a barrier.
            Opcode::HINT | Opcode::PRFM | Opcode::PRFUM | Opcode::ISB => Ok(()),
            Opcode::CRC32B
            | Opcode::CRC32H
            | Opcode::CRC32W
            | Opcode::CRC32X
            | Opcode::CRC32CB
            | Opcode::CRC32CH
            | Opcode::CRC32CW
            | Opcode::CRC32CX => self.handle_crc32(op0, op1, op2, instr.inst.opcode),
            _ => match self.handle_pauth(instr) {
                Err(MicroliftError::UnsupportedInstruction { .. }) => self.handle_atomic(instr),
                other => other,
            },
        }
    }

    /// Reads register `num`; 31 is XZR (0) unless `sp_form`.
    fn read_reg_val(&mut self, num: u16, sp_form: bool, ty: Type) -> Value {
        if num == ZR && !sp_form {
            return self.builder.ins().iconst(ty, 0);
        }
        let var = if num == ZR {
            self.state.sp
        } else {
            self.state.gprs[usize::from(num)]
        };
        let full = self.builder.use_var(var);
        if ty == types::I64 {
            full
        } else if let Some(narrow) = self.zero_extended_from(full, ty) {
            narrow
        } else {
            self.builder.ins().ireduce(ty, full)
        }
    }

    /// The operand of the zero extension from `ty` that defines `value`, as a W write leaves.
    fn zero_extended_from(&self, value: Value, ty: Type) -> Option<Value> {
        let dfg = &self.builder.func.dfg;
        let inst = dfg.value_def(dfg.resolve_aliases(value)).inst()?;
        match dfg.insts[inst] {
            InstructionData::Unary {
                opcode: ClifOpcode::Uextend,
                arg,
            } if dfg.value_type(arg) == ty => Some(arg),
            _ => None,
        }
    }

    /// Writes `val`; W-width writes zero-extend, XZR writes are discarded.
    fn write_reg_val(&mut self, num: u16, sp_form: bool, ty: Type, val: Value) {
        if num == ZR && !sp_form {
            return;
        }
        let full = if ty == types::I32 {
            self.builder.ins().uextend(types::I64, val)
        } else {
            val
        };
        if num == ZR {
            self.builder.def_var(self.state.sp, full);
            self.mark_written(SP_SLOT);
        } else {
            self.builder
                .def_var(self.state.gprs[usize::from(num)], full);
            self.mark_written(RegSlot::Gpr(num as u8));
        }
    }

    /// Reads a register, immediate, or shifted-register source at width `ty`.
    fn read_source(&mut self, op: Operand, ty: Type) -> crate::Result<Value> {
        match op {
            Operand::Register(_, n) => Ok(self.read_reg_val(n, false, ty)),
            Operand::RegisterOrSP(_, n) => Ok(self.read_reg_val(n, true, ty)),
            Operand::Immediate(v) => Ok(self.builder.ins().iconst(ty, v as i64)),
            Operand::Imm64(v) => Ok(self.builder.ins().iconst(ty, v as i64)),
            Operand::ImmShift(imm, shift) => Ok(self
                .builder
                .ins()
                .iconst(ty, ((imm as u64) << shift) as i64)),
            Operand::RegShift(style, amount, sz, n) => {
                // yaxpeax also spells UXTW as LSL, retaining W as the register size.
                let src_ty = match style {
                    ShiftStyle::UXTB | ShiftStyle::SXTB => types::I8,
                    ShiftStyle::UXTH | ShiftStyle::SXTH => types::I16,
                    _ => size_ty(sz),
                };
                let base = self.read_reg_val(n, false, src_ty);
                let base = if src_ty == ty {
                    base
                } else if matches!(
                    style,
                    ShiftStyle::SXTB | ShiftStyle::SXTH | ShiftStyle::SXTW
                ) {
                    self.builder.ins().sextend(ty, base)
                } else {
                    self.builder.ins().uextend(ty, base)
                };
                Ok(match style {
                    ShiftStyle::LSR => self.builder.ins().ushr_imm_u(base, amount as i64),
                    ShiftStyle::ASR => self.builder.ins().sshr_imm_u(base, amount as i64),
                    ShiftStyle::ROR => self.builder.ins().rotr_imm_u(base, amount as i64),
                    ShiftStyle::LSL
                    | ShiftStyle::UXTB
                    | ShiftStyle::UXTH
                    | ShiftStyle::UXTW
                    | ShiftStyle::UXTX
                    | ShiftStyle::SXTB
                    | ShiftStyle::SXTH
                    | ShiftStyle::SXTW
                    | ShiftStyle::SXTX => self.builder.ins().ishl_imm_u(base, amount as i64),
                })
            }
            _ => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("source-operand-{op:?}"),
            }),
        }
    }

    fn set_flag(&mut self, flag: Nzcv, val: Value) {
        let v8 = if self.builder.func.dfg.value_type(val) == types::I8 {
            val
        } else {
            self.builder.ins().ireduce(types::I8, val)
        };
        self.state.flag_source = None;
        self.state.flags_dirty = true;
        self.record_flag_value(v8);
        self.builder.def_var(self.state.flag(flag), v8);
        let idx = FLAG_ORDER
            .iter()
            .position(|&f| f == flag)
            .expect("a flag variable has a FLAG_ORDER index");
        self.mark_written(RegSlot::Flag(idx as u8));
    }

    fn get_flag(&mut self, flag: Nzcv) -> Value {
        self.builder.use_var(self.state.flag(flag))
    }

    /// Sets N and Z from `result`.
    fn set_nz(&mut self, result: Value, ty: Type) {
        let n = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::SignedLessThan, result, 0);
        self.set_flag(Nzcv::N, n);
        let z = self.builder.ins().icmp_imm_s(IntCC::Equal, result, 0);
        self.set_flag(Nzcv::Z, z);
        let _ = ty;
    }

    /// Sets NZCV for `a + b` (or `a - b` when `is_sub`) producing `result`.
    fn set_nzcv(&mut self, a: Value, b: Value, result: Value, ty: Type, is_sub: bool) {
        self.set_nz(result, ty);

        let shift = if ty == types::I64 { 63 } else { 31 };

        let c = if is_sub {
            self.builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, a, b)
        } else {
            self.builder.ins().icmp(IntCC::UnsignedLessThan, result, a)
        };
        self.set_flag(Nzcv::C, c);

        // OF: top bit of (a^b') & (a^result), b' = b for sub, ~b for add.
        let a_xor_r = self.builder.ins().bxor(a, result);
        let v_term = if is_sub {
            let a_xor_b = self.builder.ins().bxor(a, b);
            self.builder.ins().band(a_xor_b, a_xor_r)
        } else {
            let a_xor_b = self.builder.ins().bxor(a, b);
            let not_axb = self.builder.ins().bnot(a_xor_b);
            self.builder.ins().band(not_axb, a_xor_r)
        };
        let v_top = self.builder.ins().ushr_imm_u(v_term, shift);
        let v_bit = self.builder.ins().band_imm_u(v_top, 1);
        self.set_flag(Nzcv::V, v_bit);
    }

    fn handle_movz(&mut self, op0: Operand, op1: Operand) -> crate::Result<()> {
        let (d, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("movz", op0))?;
        let ty = size_ty(sz);
        let val = self.read_source(op1, ty)?;
        self.write_reg_val(d, false, ty, val);
        Ok(())
    }

    fn handle_movn(&mut self, op0: Operand, op1: Operand) -> crate::Result<()> {
        let (d, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("movn", op0))?;
        let ty = size_ty(sz);
        let imm = match op1 {
            Operand::ImmShift(imm, shift) => (imm as u64) << shift,
            Operand::Immediate(v) => v as u64,
            Operand::Imm64(v) => v,
            _ => return Err(Self::bad_operand("movn", op1)),
        };
        let val = self.builder.ins().iconst(ty, !imm as i64);
        self.write_reg_val(d, false, ty, val);
        Ok(())
    }

    fn handle_movk(&mut self, op0: Operand, op1: Operand) -> crate::Result<()> {
        let (d, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("movk", op0))?;
        let ty = size_ty(sz);
        let (imm, shift) = match op1 {
            Operand::ImmShift(imm, shift) => (imm as u64, shift),
            _ => return Err(Self::bad_operand("movk", op1)),
        };
        let old = self.read_reg_val(d, false, ty);
        let mask = !(0xFFFFu64 << shift);
        let cleared = self.builder.ins().band_imm_u(old, mask as i64);
        let insert = self.builder.ins().iconst(ty, (imm << shift) as i64);
        let new = self.builder.ins().bor(cleared, insert);
        self.write_reg_val(d, false, ty, new);
        Ok(())
    }

    fn handle_carry(
        &mut self,
        dst: Operand,
        lhs: Operand,
        rhs: Operand,
        opcode: Opcode,
    ) -> crate::Result<()> {
        let (rd, size, _) = decode_reg(dst).ok_or_else(|| Self::bad_operand("carry", dst))?;
        let ty = size_ty(size);
        let a = self.read_source(lhs, ty)?;
        let b = self.read_source(rhs, ty)?;
        let is_sub = matches!(opcode, Opcode::SBC | Opcode::SBCS);
        let wide = self.upper_half(a, b, is_sub);
        let b = if is_sub {
            self.builder.ins().bnot(b)
        } else {
            b
        };
        let carry = self.get_flag(Nzcv::C);
        let result = wide.unwrap_or_else(|| {
            let carry_wide = self.builder.ins().uextend(ty, carry);
            let partial = self.builder.ins().iadd(a, b);
            self.builder.ins().iadd(partial, carry_wide)
        });
        if matches!(opcode, Opcode::ADCS | Opcode::SBCS) {
            self.set_nzcv(a, b, result, ty, false);
            // Adding an all-ones operand with carry wraps back to a.
            let same = self.builder.ins().icmp(IntCC::Equal, result, a);
            let wrapped_equal = self.builder.ins().band(same, carry);
            let wrapped_less = self.get_flag(Nzcv::C);
            let out = self.builder.ins().bor(wrapped_less, wrapped_equal);
            self.set_flag(Nzcv::C, out);
            self.defer_add(result, a, b, false);
        }
        self.write_reg_val(rd, false, ty, result);
        Ok(())
    }

    /// The sum or difference of `a` and `b` with the carry of the `ADDS` or `SUBS` just before, as
    /// the upper half of the 128-bit operation the two make.
    fn upper_half(&mut self, a: Value, b: Value, is_sub: bool) -> Option<Value> {
        let source = self.state.flag_source?;
        let (lhs, rhs) = match source.origin {
            FlagOrigin::Add { lhs, rhs, .. } if !is_sub => (lhs, rhs),
            FlagOrigin::Subtract { lhs, rhs, .. } if is_sub => (lhs, rhs),
            _ => return None,
        };
        let dfg = &self.builder.func.dfg;
        if source.guard.is_some() || [a, lhs].iter().any(|&v| dfg.value_type(v) != types::I64) {
            return None;
        }
        let x = self.builder.ins().iconcat(lhs, a);
        let y = self.builder.ins().iconcat(rhs, b);
        let wide = if is_sub {
            self.builder.ins().isub(x, y)
        } else {
            self.builder.ins().iadd(x, y)
        };
        Some(self.builder.ins().isplit(wide).1)
    }

    fn handle_addsub(
        &mut self,
        op0: Operand,
        op1: Operand,
        op2: Operand,
        is_sub: bool,
        set_flags: bool,
    ) -> crate::Result<()> {
        let (d, sz, d_sp) = decode_reg(op0).ok_or_else(|| Self::bad_operand("add/sub", op0))?;
        let ty = size_ty(sz);
        let (n, _, n_sp) = decode_reg(op1).ok_or_else(|| Self::bad_operand("add/sub", op1))?;
        let a = self.read_reg_val(n, n_sp, ty);
        let b = self.read_source(op2, ty)?;

        let result = if is_sub {
            self.builder.ins().isub(a, b)
        } else {
            self.builder.ins().iadd(a, b)
        };
        if set_flags {
            self.set_nzcv(a, b, result, ty, is_sub);
            self.defer_add(result, a, b, is_sub);
            self.record_flag_origin(if is_sub {
                FlagOrigin::Subtract {
                    lhs: a,
                    rhs: b,
                    result,
                }
            } else {
                FlagOrigin::Add {
                    lhs: a,
                    rhs: b,
                    result,
                }
            });
        }
        // The destination may be XZR (CMP); the write is then discarded.
        self.write_reg_val(d, d_sp, ty, result);
        Ok(())
    }

    fn handle_logical(
        &mut self,
        op0: Operand,
        op1: Operand,
        op2: Operand,
        logic: LogicOp,
    ) -> crate::Result<()> {
        let (d, sz, d_sp) = decode_reg(op0).ok_or_else(|| Self::bad_operand("logical", op0))?;
        let ty = size_ty(sz);
        let (n, _, n_sp) = decode_reg(op1).ok_or_else(|| Self::bad_operand("logical", op1))?;
        let a = self.read_reg_val(n, n_sp, ty);
        let b = self.read_source(op2, ty)?;
        let result = match logic {
            LogicOp::And => self.builder.ins().band(a, b),
            LogicOp::Or => self.builder.ins().bor(a, b),
            LogicOp::Xor => self.builder.ins().bxor(a, b),
        };
        self.write_reg_val(d, d_sp, ty, result);
        Ok(())
    }

    /// Flag-setting logical AND and bit-clear (including TST).
    fn handle_ands(
        &mut self,
        op0: Operand,
        op1: Operand,
        op2: Operand,
        invert: bool,
    ) -> crate::Result<()> {
        let (d, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("ands", op0))?;
        let ty = size_ty(sz);
        let (n, _, n_sp) = decode_reg(op1).ok_or_else(|| Self::bad_operand("ands", op1))?;
        let a = self.read_reg_val(n, n_sp, ty);
        let b = self.read_source(op2, ty)?;
        let b = if invert {
            self.builder.ins().bnot(b)
        } else {
            b
        };
        let result = self.builder.ins().band(a, b);
        self.set_nz(result, ty);
        let zero = self.builder.ins().iconst(types::I8, 0);
        self.set_flag(Nzcv::C, zero);
        self.set_flag(Nzcv::V, zero);
        self.record_flag_origin(FlagOrigin::Logical { result });
        self.write_reg_val(d, false, ty, result);
        Ok(())
    }

    /// `CCMP`/`CCMN Rn, op2, #nzcv, cond`: the flags of the comparison if `cond` holds, else `nzcv`.
    fn handle_cond_compare(
        &mut self,
        lhs: Operand,
        rhs: Operand,
        nzcv: Operand,
        cc: Operand,
        subtract: bool,
    ) -> crate::Result<()> {
        let (_, size, _) = decode_reg(lhs).ok_or_else(|| Self::bad_operand("ccmp", lhs))?;
        let Operand::Immediate(literal) = nzcv else {
            return Err(Self::bad_operand("ccmp", nzcv));
        };
        let Operand::ConditionCode(cond) = cc else {
            return Err(Self::bad_operand("ccmp", cc));
        };
        let ty = size_ty(size);
        let a = self.read_source(lhs, ty)?;
        let b = self.read_source(rhs, ty)?;
        let guard = self.flag_guard(cond, literal);
        let result = if subtract {
            self.builder.ins().isub(a, b)
        } else {
            self.builder.ins().iadd(a, b)
        };
        self.set_nzcv(a, b, result, ty, subtract);
        let origin = if subtract {
            FlagOrigin::Subtract {
                lhs: a,
                rhs: b,
                result,
            }
        } else {
            FlagOrigin::Add {
                lhs: a,
                rhs: b,
                result,
            }
        };
        self.guard_flags(guard, origin);
        Ok(())
    }

    fn flag_guard(&mut self, cond: u8, nzcv: u32) -> FlagGuard {
        FlagGuard {
            holds: self.eval_condition(cond),
            fails: if cond >= COND_AL {
                self.builder.ins().iconst(types::I8, 0)
            } else {
                self.eval_condition(cond ^ 1)
            },
            nzcv: nzcv as u8,
        }
    }

    /// Keep the flags, just computed from `origin`, where `guard` holds.
    fn guard_flags(&mut self, guard: FlagGuard, origin: FlagOrigin) {
        self.select_flags(guard.holds, guard.nzcv);
        self.state.flag_source = Some(FlagSource {
            origin,
            guard: Some(guard),
        });
    }

    /// Call after the instruction's last flag write, which forgets the origin.
    fn record_flag_origin(&mut self, origin: FlagOrigin) {
        self.state.flag_source = Some(FlagSource {
            origin,
            guard: None,
        });
    }

    /// Keep the flags where `take`, and set them to the immediate `nzcv` elsewhere.
    fn select_flags(&mut self, take: Value, nzcv: u8) {
        for (bit, flag) in (0..4).rev().zip(FLAG_ORDER) {
            let calculated = self.get_flag(flag);
            let fallback = self
                .builder
                .ins()
                .iconst(types::I8, i64::from((nzcv >> bit) & 1));
            let selected = self.builder.ins().select(take, calculated, fallback);
            self.set_flag(flag, selected);
        }
    }

    fn handle_crc32(
        &mut self,
        dst: Operand,
        accumulator: Operand,
        data: Operand,
        op: Opcode,
    ) -> crate::Result<()> {
        let (rd, _, _) = decode_reg(dst).ok_or_else(|| Self::bad_operand("crc32", dst))?;
        let kernel = Crc32Kernel {
            polynomial: match op {
                Opcode::CRC32B | Opcode::CRC32H | Opcode::CRC32W | Opcode::CRC32X => {
                    Polynomial::Ieee
                }
                _ => Polynomial::Castagnoli,
            },
            bits: match op {
                Opcode::CRC32B | Opcode::CRC32CB => 8,
                Opcode::CRC32H | Opcode::CRC32CH => 16,
                Opcode::CRC32W | Opcode::CRC32CW => 32,
                _ => 64,
            },
        };
        let crc = self.read_source(accumulator, types::I32)?;
        let data = self.read_source(data, types::I64)?;
        let result = self.crc32_kernel(kernel, crc, data);
        self.write_reg_val(rd, false, types::I32, result);
        Ok(())
    }

    /// `CSEL Rd, Rn, Rm, cond`: `Rn` if `cond` holds, else `Rm`.
    fn handle_csel(
        &mut self,
        op0: Operand,
        op1: Operand,
        op2: Operand,
        op3: Operand,
    ) -> crate::Result<()> {
        let (d, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("csel", op0))?;
        let ty = size_ty(sz);
        let cond = match op3 {
            Operand::ConditionCode(c) => c,
            _ => return Err(Self::bad_operand("csel", op3)),
        };
        let a = self.read_source(op1, ty)?;
        let b = self.read_source(op2, ty)?;
        let cc = self.eval_condition(cond);
        let result = self.builder.ins().select(cc, a, b);
        self.write_reg_val(d, false, ty, result);
        Ok(())
    }

    /// `ORN`/`EON`/`BIC` (and `MVN`): logical op with the second operand inverted.
    fn handle_logical_neg(
        &mut self,
        op0: Operand,
        op1: Operand,
        op2: Operand,
        logic: LogicOp,
    ) -> crate::Result<()> {
        let (d, sz, d_sp) = decode_reg(op0).ok_or_else(|| Self::bad_operand("logical-neg", op0))?;
        let ty = size_ty(sz);
        let (n, _, n_sp) = decode_reg(op1).ok_or_else(|| Self::bad_operand("logical-neg", op1))?;
        let a = self.read_reg_val(n, n_sp, ty);
        let b = self.read_source(op2, ty)?;
        let b_inv = self.builder.ins().bnot(b);
        let result = match logic {
            LogicOp::And => self.builder.ins().band(a, b_inv),
            LogicOp::Or => self.builder.ins().bor(a, b_inv),
            LogicOp::Xor => self.builder.ins().bxor(a, b_inv),
        };
        self.write_reg_val(d, d_sp, ty, result);
        Ok(())
    }

    /// `CSINC`/`CSINV`/`CSNEG Rd, Rn, Rm, cond`: `Rn` if `cond`, else `Rm+1`, `~Rm`, `-Rm`.
    /// Also backs `CSET`/`CSETM`/`CINC`/`CINV`/`CNEG`.
    fn handle_cs_variant(
        &mut self,
        op0: Operand,
        op1: Operand,
        op2: Operand,
        op3: Operand,
        variant: CsVariant,
    ) -> crate::Result<()> {
        let (d, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("cs-variant", op0))?;
        let ty = size_ty(sz);
        let cond = match op3 {
            Operand::ConditionCode(c) => c,
            _ => return Err(Self::bad_operand("cs-variant", op3)),
        };
        let a = self.read_source(op1, ty)?;
        let b = self.read_source(op2, ty)?;
        let b_xform = match variant {
            CsVariant::Inc => self.builder.ins().iadd_imm_s(b, 1),
            CsVariant::Inv => self.builder.ins().bnot(b),
            CsVariant::Neg => self.builder.ins().ineg(b),
        };
        let cc = self.eval_condition(cond);
        let result = self.builder.ins().select(cc, a, b_xform);
        self.write_reg_val(d, false, ty, result);
        Ok(())
    }

    /// `MADD`/`MSUB Rd, Rn, Rm, Ra`: `Ra ± (Rn * Rm)`; `MUL` is `MADD` with `Ra = XZR`.
    fn handle_madd(
        &mut self,
        op0: Operand,
        op1: Operand,
        op2: Operand,
        op3: Operand,
        opcode: Opcode,
    ) -> crate::Result<()> {
        let (d, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("madd", op0))?;
        let ty = size_ty(sz);
        let mut multiplicand = |op| match opcode {
            Opcode::SMADDL | Opcode::SMSUBL => {
                let value = self.read_source(op, types::I32)?;
                Ok(self.builder.ins().sextend(types::I64, value))
            }
            Opcode::UMADDL | Opcode::UMSUBL => {
                let value = self.read_source(op, types::I32)?;
                Ok(self.builder.ins().uextend(types::I64, value))
            }
            _ => self.read_source(op, ty),
        };
        let n = multiplicand(op1)?;
        let m = multiplicand(op2)?;
        let a = self.read_source(op3, ty)?;
        let prod = self.builder.ins().imul(n, m);
        let result = if matches!(opcode, Opcode::MSUB | Opcode::SMSUBL | Opcode::UMSUBL) {
            self.builder.ins().isub(a, prod)
        } else {
            self.builder.ins().iadd(a, prod)
        };
        self.write_reg_val(d, false, ty, result);
        Ok(())
    }

    fn handle_extr(
        &mut self,
        dst: Operand,
        hi: Operand,
        lo: Operand,
        shift: Operand,
    ) -> crate::Result<()> {
        let (rd, size, _) = decode_reg(dst).ok_or_else(|| Self::bad_operand("extr", dst))?;
        let Operand::Immediate(amount) = shift else {
            return Err(Self::bad_operand("extr", shift));
        };
        let ty = size_ty(size);
        let low = self.read_source(lo, ty)?;
        let result = if amount == 0 {
            low
        } else {
            let high = self.read_source(hi, ty)?;
            let lower = self.builder.ins().ushr_imm_u(low, i64::from(amount));
            let upper = self
                .builder
                .ins()
                .ishl_imm_u(high, i64::from(ty.bits() - amount));
            self.builder.ins().bor(upper, lower)
        };
        self.write_reg_val(rd, false, ty, result);
        Ok(())
    }

    /// `UDIV`/`SDIV Rd, Rn, Rm`: A64 yields 0 on divide-by-zero and `INT_MIN` for
    /// `INT_MIN / -1`, where Cranelift traps.
    fn handle_div(
        &mut self,
        op0: Operand,
        op1: Operand,
        op2: Operand,
        signed: bool,
    ) -> crate::Result<()> {
        let (d, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("div", op0))?;
        let ty = size_ty(sz);
        let n = self.read_source(op1, ty)?;
        let m = self.read_source(op2, ty)?;

        let one = self.builder.ins().iconst(ty, 1);
        let result = if signed {
            // Only divisors of 0 and -1 can trap, and there the quotient is the product.
            let above = self.builder.ins().iadd(m, one);
            let special = self
                .builder
                .ins()
                .icmp(IntCC::UnsignedLessThanOrEqual, above, one);
            let safe_m = self.builder.ins().select(special, one, m);
            let quotient = self.builder.ins().sdiv(n, safe_m);
            let product = self.builder.ins().imul(n, m);
            self.builder.ins().select(special, product, quotient)
        } else {
            let div_by_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, m, 0);
            let safe_m = self.builder.ins().select(div_by_zero, one, m);
            let quotient = self.builder.ins().udiv(n, safe_m);
            let zero = self.builder.ins().iconst(ty, 0);
            self.builder.ins().select(div_by_zero, zero, quotient)
        };
        self.write_reg_val(d, false, ty, result);
        Ok(())
    }

    /// `LSLV`/`LSRV`/`ASRV`/`RORV Rd, Rn, Rm`: shift by `Rm`; the datasize masking matches Cranelift's.
    fn handle_shift_var(
        &mut self,
        op0: Operand,
        op1: Operand,
        op2: Operand,
        style: ShiftStyle,
    ) -> crate::Result<()> {
        let (d, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("shift", op0))?;
        let ty = size_ty(sz);
        let a = self.read_source(op1, ty)?;
        let amount = self.read_source(op2, ty)?;
        let result = match style {
            ShiftStyle::LSL => self.builder.ins().ishl(a, amount),
            ShiftStyle::LSR => self.builder.ins().ushr(a, amount),
            ShiftStyle::ASR => self.builder.ins().sshr(a, amount),
            ShiftStyle::ROR => self.builder.ins().rotr(a, amount),
            _ => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("shift-var-{style:?}"),
                });
            }
        };
        self.write_reg_val(d, false, ty, result);
        Ok(())
    }

    fn handle_bitfield(
        &mut self,
        dst: Operand,
        src: Operand,
        immr: Operand,
        imms: Operand,
        opcode: Opcode,
    ) -> crate::Result<()> {
        let (rd, size, _) = decode_reg(dst).ok_or_else(|| Self::bad_operand("bitfield", dst))?;
        let Operand::Immediate(r) = immr else {
            return Err(Self::bad_operand("bitfield", immr));
        };
        let Operand::Immediate(s) = imms else {
            return Err(Self::bad_operand("bitfield", imms));
        };
        let ty = size_ty(size);
        let bits = ty.bits();
        let (src_lsb, dst_lsb, count) = if s >= r {
            (r, 0, s - r + 1)
        } else {
            (0, bits - r, s + 1)
        };
        let source = self.read_source(src, ty)?;
        let mask = u64::MAX >> (64 - count);
        // A pair of opposite shifts is the form a host's own bitfield move is matched from.
        let top = i64::from(bits - count - src_lsb);
        let down = i64::from(bits - count - dst_lsb);
        let aligned = self.builder.ins().ishl_imm_u(source, top);
        let mut result = if opcode == Opcode::SBFM {
            self.builder.ins().sshr_imm_u(aligned, down)
        } else {
            self.builder.ins().ushr_imm_u(aligned, down)
        };
        if opcode == Opcode::BFM {
            let old = self.read_reg_val(rd, false, ty);
            let keep = self
                .builder
                .ins()
                .band_imm_u(old, !(mask << dst_lsb) as i64);
            result = self.builder.ins().bor(keep, result);
        }
        self.write_reg_val(rd, false, ty, result);
        Ok(())
    }

    /// `CLZ`/`RBIT`/`REV Rd, Rn`: count leading zeros, bit-reverse, byte-swap.
    fn handle_bit_unary(
        &mut self,
        op0: Operand,
        op1: Operand,
        kind: BitUnary,
    ) -> crate::Result<()> {
        let (d, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("bit-unary", op0))?;
        let ty = size_ty(sz);
        let a = self.read_source(op1, ty)?;
        let result = match kind {
            BitUnary::Cls => self.builder.ins().cls(a),
            BitUnary::Clz => self.builder.ins().clz(a),
            BitUnary::Rbit => self.builder.ins().bitrev(a),
            BitUnary::Rev16 => {
                let mask = if ty == types::I64 {
                    0x00ff_00ff_00ff_00ff
                } else {
                    0x00ff_00ff
                };
                let low = self.builder.ins().band_imm_u(a, mask);
                let low = self.builder.ins().ishl_imm_u(low, 8);
                let high = self.builder.ins().ushr_imm_u(a, 8);
                let high = self.builder.ins().band_imm_u(high, mask);
                self.builder.ins().bor(low, high)
            }
            BitUnary::Rev32 => {
                let swapped = self.builder.ins().bswap(a);
                self.builder.ins().rotr_imm_u(swapped, 32)
            }
            BitUnary::Rev => self.builder.ins().bswap(a),
        };
        self.write_reg_val(d, false, ty, result);
        Ok(())
    }

    /// `ADR Rd, label`: runtime `PC + imm` (ASLR-safe). See [`Self::handle_adrp`].
    fn handle_adr(&mut self, instr: &A64Instr, op0: Operand) -> crate::Result<()> {
        let (d, _, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("adr", op0))?;
        let off = self.branch_target_offset(instr)?;
        let runtime_pc = self.runtime_addr(instr.ip);
        let result = self.builder.ins().iadd_imm_s(runtime_pc, off);
        self.write_reg_val(d, false, types::I64, result);
        Ok(())
    }

    /// `ADRP Rd, label`: runtime address of the 4 KiB page `imm` pages from this instruction's page.
    /// Computed against the runtime PC so [`AddressMode::ImageBaseRelative`](crate::core::AddressMode) survives ASLR.
    fn handle_adrp(&mut self, instr: &A64Instr, op0: Operand) -> crate::Result<()> {
        let (d, _, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("adrp", op0))?;
        let off = self.branch_target_offset(instr)?;
        let in_page = ADRP_PAGE - 1;
        let result = if self.config.address_mode == AddressMode::Relocated {
            // The slide is whole pages.
            self.runtime_addr((instr.ip & !in_page).wrapping_add_signed(off))
        } else {
            let runtime_pc = self.runtime_addr(instr.ip);
            let page = self.builder.ins().band_imm_u(runtime_pc, !in_page as i64);
            self.builder.ins().iadd_imm_s(page, off)
        };
        self.write_reg_val(d, false, types::I64, result);
        Ok(())
    }

    /// `SVC`: calls the host syscall callback inline ([`crate::core::callback`]); resumes at `current_ip`.
    fn handle_svc(&mut self, op: Operand) -> crate::Result<()> {
        let Operand::Imm16(imm) = op else {
            return Err(Self::bad_operand("svc", op));
        };
        self.clear_exclusive();
        self.write_exit_code(u32::from(imm));
        self.emit_syscall_callback(None)
    }

    /// Hands an unlifted instruction to the host interpreter inline ([`crate::core::callback`]).
    fn interpret_unimplemented(&mut self, instr: &A64Instr) -> crate::Result<()> {
        let pc = self.runtime_addr(instr.ip);
        let resume = self.runtime_addr(self.current_ip);
        self.emit_interpreter_callback(Some(pc), Some(resume), 1)
    }

    fn branch_target(&self, instr: &A64Instr) -> crate::Result<u64> {
        for op in &instr.inst.operands {
            if let Operand::PCOffset(off) = op {
                return Ok(instr.ip.wrapping_add(*off as u64));
            }
        }
        Err(MicroliftError::UnsupportedInstruction {
            mnemonic: "branch-without-pcoffset".into(),
        })
    }

    /// Raw PC-relative offset operand, not added to the IP (`ADRP` applies it as a page delta).
    fn branch_target_offset(&self, instr: &A64Instr) -> crate::Result<i64> {
        for op in &instr.inst.operands {
            if let Operand::PCOffset(off) = op {
                return Ok(*off);
            }
        }
        Err(MicroliftError::UnsupportedInstruction {
            mnemonic: "adrp-without-pcoffset".into(),
        })
    }

    /// Evaluates an A64 condition code (0-15) to an I8 boolean.
    fn eval_condition(&mut self, cond: u8) -> Value {
        if let Some(source) = self.state.flag_source
            && let Some(value) = self.fused_condition(source, cond)
        {
            return value;
        }
        let n = self.get_flag(Nzcv::N);
        let z = self.get_flag(Nzcv::Z);
        let c = self.get_flag(Nzcv::C);
        let v = self.get_flag(Nzcv::V);
        // Codes pair up; the low bit inverts.
        let base = cond >> 1;
        let result = match base {
            0 => z, // EQ: Z==1
            1 => c, // CS: C==1
            2 => n, // MI: N==1
            3 => v, // VS: V==1
            4 => {
                // HI: C==1 && Z==0
                let z0 = self.builder.ins().icmp_imm_s(IntCC::Equal, z, 0);
                self.builder.ins().band(c, z0)
            }
            5 => {
                // GE: N==V
                self.builder.ins().icmp(IntCC::Equal, n, v)
            }
            6 => {
                // GT: Z==0 && N==V
                let z0 = self.builder.ins().icmp_imm_s(IntCC::Equal, z, 0);
                let nv = self.builder.ins().icmp(IntCC::Equal, n, v);
                self.builder.ins().band(z0, nv)
            }
            _ => {
                // AL / NV: always true.
                self.builder.ins().iconst(types::I8, 1)
            }
        };

        if cond & 1 == 1 && base != 7 {
            // Odd condition code: invert (NE, CC, PL, VC, LS, LT, LE).
            let one = self.builder.ins().iconst(types::I8, 1);
            self.builder.ins().bxor(result, one)
        } else {
            result
        }
    }

    /// `cond` as one comparison of what the flags came from, where there is one.
    fn fused_condition(&mut self, source: FlagSource, cond: u8) -> Option<Value> {
        if cond >= COND_AL {
            return None;
        }
        let test = self.origin_test(source.origin, cond)?;
        let Some(guard) = source.guard else {
            return Some(self.emit_test(test));
        };
        let otherwise = nzcv_satisfies(guard.nzcv, cond);
        // Comparing a stand-in that gives `otherwise` saves combining two conditions.
        if let FlagTest::Int(cc, lhs, rhs) = test
            && let Some(stand_in) = self.operand_giving(cc, rhs, otherwise)
        {
            let lhs = self.builder.ins().select(guard.holds, lhs, stand_in);
            return Some(self.builder.ins().icmp(cc, lhs, rhs));
        }
        let value = self.emit_test(test);
        Some(if otherwise {
            self.builder.ins().bor(guard.fails, value)
        } else {
            self.builder.ins().band(guard.holds, value)
        })
    }

    /// A value `x` for which `x cc rhs` is known to be `wanted`.
    fn operand_giving(&mut self, cc: IntCC, rhs: Value, wanted: bool) -> Option<Value> {
        let reflexive = matches!(
            cc,
            IntCC::Equal
                | IntCC::UnsignedGreaterThanOrEqual
                | IntCC::UnsignedLessThanOrEqual
                | IntCC::SignedGreaterThanOrEqual
                | IntCC::SignedLessThanOrEqual
        );
        if reflexive == wanted {
            return Some(rhs);
        }
        let ty = self.builder.func.dfg.value_type(rhs);
        let unused = 64 - ty.bits();
        let rhs = self.constant(rhs)? << unused >> unused;
        // Equality needs any other value, an order the end furthest from `rhs`.
        let end = match if wanted { cc } else { cc.complement() } {
            IntCC::NotEqual => rhs ^ 1,
            IntCC::UnsignedLessThan => 0,
            IntCC::UnsignedGreaterThan => -1,
            IntCC::SignedLessThan => i64::MIN >> unused,
            IntCC::SignedGreaterThan => i64::MAX >> unused,
            _ => return None,
        };
        (end != rhs).then(|| self.builder.ins().iconst(ty, end))
    }

    fn constant(&self, value: Value) -> Option<i64> {
        let dfg = &self.builder.func.dfg;
        let inst = dfg.value_def(dfg.resolve_aliases(value)).inst()?;
        match dfg.insts[inst] {
            InstructionData::UnaryImm {
                opcode: ClifOpcode::Iconst,
                imm,
            } => Some(imm.bits()),
            _ => None,
        }
    }

    fn emit_test(&mut self, test: FlagTest) -> Value {
        match test {
            FlagTest::Constant(holds) => self.builder.ins().iconst(types::I8, i64::from(holds)),
            FlagTest::Int(cc, lhs, rhs) => self.builder.ins().icmp(cc, lhs, rhs),
            FlagTest::Float(cc, lhs, rhs) => self.builder.ins().fcmp(cc, lhs, rhs),
        }
    }

    fn origin_test(&mut self, origin: FlagOrigin, cond: u8) -> Option<FlagTest> {
        let sign = match cond {
            COND_MI => Some(IntCC::SignedLessThan),
            COND_PL => Some(IntCC::SignedGreaterThanOrEqual),
            _ => None,
        };
        let (cc, result) = match (origin, cond) {
            (FlagOrigin::Compare { lhs, rhs }, _) => {
                return Some(FlagTest::Float(float_condition(cond)?, lhs, rhs));
            }
            (FlagOrigin::Subtract { lhs, rhs, .. }, _) if sign.is_none() => {
                return Some(FlagTest::Int(compare_condition(cond)?, lhs, rhs));
            }
            (FlagOrigin::Add { lhs, result, .. }, COND_CS) => {
                return Some(FlagTest::Int(IntCC::UnsignedLessThan, result, lhs));
            }
            (FlagOrigin::Add { lhs, result, .. }, COND_CC) => {
                return Some(FlagTest::Int(
                    IntCC::UnsignedGreaterThanOrEqual,
                    result,
                    lhs,
                ));
            }
            (FlagOrigin::Logical { .. }, COND_CS | COND_VS | COND_HI) => {
                return Some(FlagTest::Constant(false));
            }
            (FlagOrigin::Logical { .. }, COND_CC | COND_VC | COND_LS) => {
                return Some(FlagTest::Constant(true));
            }
            (FlagOrigin::Logical { result }, _) => (sign.or(compare_condition(cond))?, result),
            (FlagOrigin::Add { result, .. }, COND_EQ | COND_NE) => {
                (compare_condition(cond)?, result)
            }
            (FlagOrigin::Add { result, .. } | FlagOrigin::Subtract { result, .. }, _) => {
                (sign?, result)
            }
        };
        let ty = self.builder.func.dfg.value_type(result);
        let zero = self.builder.ins().iconst(ty, 0);
        Some(FlagTest::Int(cc, result, zero))
    }

    fn bad_operand(ctx: &str, op: Operand) -> MicroliftError {
        MicroliftError::UnsupportedInstruction {
            mnemonic: format!("{ctx}-operand-{op:?}"),
        }
    }
}

/// A condition as a test of the values the flags were computed from.
#[derive(Clone, Copy)]
enum FlagTest {
    Constant(bool),
    Int(IntCC, Value, Value),
    Float(FloatCC, Value, Value),
}

const COND_EQ: u8 = 0;
const COND_NE: u8 = 1;
const COND_CS: u8 = 2;
const COND_CC: u8 = 3;
const COND_MI: u8 = 4;
const COND_PL: u8 = 5;
const COND_VS: u8 = 6;
const COND_VC: u8 = 7;
const COND_HI: u8 = 8;
const COND_LS: u8 = 9;
const COND_GE: u8 = 10;
const COND_LT: u8 = 11;
const COND_GT: u8 = 12;
const COND_LE: u8 = 13;
/// This and the one above it always hold.
const COND_AL: u8 = 14;

/// `cond` of the flags of `a - b`, as a comparison of `a` with `b`.
fn compare_condition(cond: u8) -> Option<IntCC> {
    Some(match cond {
        COND_EQ => IntCC::Equal,
        COND_NE => IntCC::NotEqual,
        COND_CS => IntCC::UnsignedGreaterThanOrEqual,
        COND_CC => IntCC::UnsignedLessThan,
        COND_HI => IntCC::UnsignedGreaterThan,
        COND_LS => IntCC::UnsignedLessThanOrEqual,
        COND_GE => IntCC::SignedGreaterThanOrEqual,
        COND_LT => IntCC::SignedLessThan,
        COND_GT => IntCC::SignedGreaterThan,
        COND_LE => IntCC::SignedLessThanOrEqual,
        _ => return None,
    })
}

/// `cond` of the flags of a floating-point comparison. Unordered operands set C and V.
fn float_condition(cond: u8) -> Option<FloatCC> {
    Some(match cond {
        COND_EQ => FloatCC::Equal,
        COND_NE => FloatCC::NotEqual,
        COND_CS | COND_PL => FloatCC::UnorderedOrGreaterThanOrEqual,
        COND_CC | COND_MI => FloatCC::LessThan,
        COND_VS => FloatCC::Unordered,
        COND_VC => FloatCC::Ordered,
        COND_HI => FloatCC::UnorderedOrGreaterThan,
        COND_LS => FloatCC::LessThanOrEqual,
        COND_GE => FloatCC::GreaterThanOrEqual,
        COND_LT => FloatCC::UnorderedOrLessThan,
        COND_GT => FloatCC::GreaterThan,
        COND_LE => FloatCC::UnorderedOrLessThanOrEqual,
        _ => return None,
    })
}

/// Whether `cond` holds for flags given as the bits of an immediate, N highest.
fn nzcv_satisfies(nzcv: u8, cond: u8) -> bool {
    let [n, z, c, v] = [3, 2, 1, 0].map(|bit| nzcv >> bit & 1 != 0);
    let holds = match cond & !1 {
        COND_EQ => z,
        COND_CS => c,
        COND_MI => n,
        COND_VS => v,
        COND_HI => c && !z,
        COND_GE => n == v,
        COND_GT => !z && n == v,
        _ => return true,
    };
    holds != (cond & 1 != 0)
}

#[derive(Clone, Copy)]
enum LogicOp {
    And,
    Or,
    Xor,
}

/// Which transform `CSINC`/`CSINV`/`CSNEG` applies to their else-operand.
#[derive(Clone, Copy)]
enum CsVariant {
    /// `Rm + 1` (CSINC).
    Inc,
    /// `~Rm` (CSINV).
    Inv,
    /// `-Rm` (CSNEG).
    Neg,
}

/// Single-source bit-manipulation unary ops.
#[derive(Clone, Copy)]
enum BitUnary {
    /// Count redundant leading sign bits.
    Cls,
    /// Count leading zeros (CLZ).
    Clz,
    /// Reverse bit order (RBIT).
    Rbit,
    Rev16,
    Rev32,
    /// Reverse byte order (REV).
    Rev,
}
