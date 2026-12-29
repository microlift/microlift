//! `PCLMULQDQ`: [`crate::core::crypto::clmul`]'s kernel, or the `x86_pclmulqdq` opcode under
//! [`Spec::CarrylessMultiply`].

use crate::core::specialize::Spec;
use crate::lifter::Lifter;
use cranelift::prelude::*;
use iced_x86::Instruction;

impl<'a> Lifter<'a> {
    /// `PCLMULQDQ xmm1, xmm2/m128, imm8`: imm bit 0 picks the `xmm1` quadword, bit 4 the source's.
    pub(super) fn handle_pclmulqdq(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst = self.xmm_operand_index(instruction, 0, "pclmulqdq")?;
        let imm = instruction.immediate8();
        if self.specialized(Spec::CarrylessMultiply) {
            let a = self.get_xmm_vec(dst);
            let a = self.vec_bitcast(a, types::I64X2);
            let x = self.read_xmm_src_vec(instruction, 1)?;
            let x = self.vec_bitcast(x, types::I64X2);
            let product = self.builder.ins().x86_pclmulqdq(a, x, imm);
            self.set_xmm_vec(dst, product);
            return Ok(());
        }
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        let a = if imm & 0x01 == 0 {
            self.get_xmm_lo(dst)
        } else {
            self.get_xmm_hi(dst)
        };
        let x = if imm & 0x10 == 0 { src_lo } else { src_hi };
        let (lo, hi) = self.clmul_kernel(a, x);
        self.set_xmm_lo(dst, lo);
        self.set_xmm_hi(dst, hi);
        Ok(())
    }
}
