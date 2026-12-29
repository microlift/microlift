//! AES-NI over the kernels of [`crate::core::crypto::aes`].

use crate::core::crypto::aes::AesKernel;
use crate::core::specialize::Spec;
use crate::lifter::Lifter;
use cranelift::prelude::*;
use iced_x86::Instruction;

impl<'a> Lifter<'a> {
    /// `AESENC`/`AESENCLAST`/`AESDEC`/`AESDECLAST xmm1, xmm2/m128`: state is the destination, round key the source.
    pub(super) fn handle_aes_round(
        &mut self,
        instruction: &Instruction,
        kernel: AesKernel,
    ) -> crate::Result<()> {
        let dst = self.xmm_operand_index(instruction, 0, kernel.symbol())?;
        if self.specialized(Spec::Aes) {
            let state = self.get_xmm_vec(dst);
            let key = self.read_xmm_src_vec(instruction, 1)?;
            let result = self.native_aes(kernel, state, Some(key));
            self.set_xmm_vec(dst, result);
            return Ok(());
        }
        let (key_lo, key_hi) = self.read_xmm_src(instruction, 1)?;
        let lo = self.get_xmm_lo(dst);
        let hi = self.get_xmm_hi(dst);
        let (res_lo, res_hi) = self.aes_kernel(kernel, &[lo, hi, key_lo, key_hi]);
        self.set_xmm_lo(dst, res_lo);
        self.set_xmm_hi(dst, res_hi);
        Ok(())
    }

    /// `AESIMC xmm1, xmm2/m128`.
    pub(super) fn handle_aesimc(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let kernel = AesKernel::InvMixColumns;
        let dst = self.xmm_operand_index(instruction, 0, kernel.symbol())?;
        if self.specialized(Spec::Aes) {
            let src = self.read_xmm_src_vec(instruction, 1)?;
            let result = self.native_aes(kernel, src, None);
            self.set_xmm_vec(dst, result);
            return Ok(());
        }
        let (lo, hi) = self.read_xmm_src(instruction, 1)?;
        let (res_lo, res_hi) = self.aes_kernel(kernel, &[lo, hi]);
        self.set_xmm_lo(dst, res_lo);
        self.set_xmm_hi(dst, res_hi);
        Ok(())
    }

    /// `AESKEYGENASSIST xmm1, xmm2/m128, imm8`.
    pub(super) fn handle_aeskeygenassist(
        &mut self,
        instruction: &Instruction,
    ) -> crate::Result<()> {
        let kernel = AesKernel::KeygenAssist;
        let dst = self.xmm_operand_index(instruction, 0, kernel.symbol())?;
        let (lo, hi) = self.read_xmm_src(instruction, 1)?;
        let rcon = instruction.immediate8() as i64;
        let rcon = self.builder.ins().iconst(types::I64, rcon);
        let (res_lo, res_hi) = self.aes_kernel(kernel, &[lo, hi, rcon]);
        self.set_xmm_lo(dst, res_lo);
        self.set_xmm_hi(dst, res_hi);
        Ok(())
    }
}
