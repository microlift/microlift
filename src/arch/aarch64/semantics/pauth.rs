//! Pointer authentication, with every key disabled as `SCTLR_ELx.En{IA,IB,DA,DB}` = 0 has it:
//! signing and authenticating leave the pointer alone, and the combined forms are the plain
//! branches, returns and loads.
use super::{A64Instr, Lifter64, decode_reg};
use crate::MicroliftError;
use cranelift::prelude::*;
use yaxpeax_arm::armv8::a64::{Opcode, Operand, SizeCode};

const LR: Operand = Operand::Register(SizeCode::X, 30);
/// Bit 55 picks the half of the address space, and so what a stripped pointer extends with.
const HALF_SELECT: i64 = 55;
/// Bits a pointer's address occupies below its authentication code.
const ADDRESS_BITS: i64 = 48;
/// The byte above bit 55, which a data pointer keeps as its tag.
const TAG: i64 = 0xff << 56;

impl Lifter64<'_> {
    pub(super) fn handle_pauth(&mut self, instr: &A64Instr) -> crate::Result<()> {
        let [op0, op1, ..] = instr.inst.operands;
        match instr.inst.opcode {
            Opcode::PACIA
            | Opcode::PACIB
            | Opcode::PACDA
            | Opcode::PACDB
            | Opcode::AUTIA
            | Opcode::AUTIB
            | Opcode::AUTDA
            | Opcode::AUTDB
            | Opcode::PACIZA
            | Opcode::PACIZB
            | Opcode::PACDZA
            | Opcode::PACDZB
            | Opcode::AUTIZA
            | Opcode::AUTIZB
            | Opcode::AUTDZA
            | Opcode::AUTDZB
            | Opcode::PACIASP
            | Opcode::PACIBSP
            | Opcode::PACIAZ
            | Opcode::PACIBZ
            | Opcode::PACIA1716
            | Opcode::PACIB1716
            | Opcode::AUTIASP
            | Opcode::AUTIBSP
            | Opcode::AUTIAZ
            | Opcode::AUTIBZ
            | Opcode::AUTIA1716
            | Opcode::AUTIB1716 => Ok(()),
            Opcode::RETAA | Opcode::RETAB => self.handle_ret(LR),
            Opcode::BRAA | Opcode::BRAB | Opcode::BRAAZ | Opcode::BRABZ => {
                let target = self.read_source(op0, types::I64)?;
                self.emit_runtime_indirect_jump(target)
            }
            Opcode::BLRAA | Opcode::BLRAB | Opcode::BLRAAZ | Opcode::BLRABZ => self.handle_blr(op0),
            Opcode::LDRAA | Opcode::LDRAB => self.handle_ldr(instr.ip, op0, op1, None, false),
            Opcode::XPACI => self.strip_pointer(op0, false),
            Opcode::XPACD => self.strip_pointer(op0, true),
            Opcode::XPACLRI => self.strip_pointer(LR, false),
            _ => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: instr.inst.to_string(),
            }),
        }
    }

    fn strip_pointer(&mut self, op: Operand, tagged: bool) -> crate::Result<()> {
        let (reg, _, _) = decode_reg(op).ok_or_else(|| Self::bad_operand("xpac", op))?;
        let pointer = self.read_reg_val(reg, false, types::I64);
        let ins = self.builder.ins();
        let half = ins.ishl_imm_u(pointer, 63 - HALF_SELECT);
        let half = self.builder.ins().sshr_imm_u(half, 63);
        let mut code = -1i64 << ADDRESS_BITS;
        if tagged {
            code &= !TAG;
        }
        let code = self.builder.ins().iconst(types::I64, code);
        let stripped = self.builder.ins().bitselect(code, half, pointer);
        self.write_reg_val(reg, false, types::I64, stripped);
        Ok(())
    }
}
