//! SSE4.2 `CRC32`: [`crate::core::crypto::crc32`]'s CRC-32C kernels, or the `x86_crc32` opcode under
//! [`Spec::Crc32c`]. No flags are touched.

use super::helpers::size_to_type;
use crate::core::crypto::crc32::{Crc32Kernel, Polynomial};
use crate::core::specialize::Spec;
use crate::lifter::Lifter;
use cranelift::prelude::*;
use iced_x86::Instruction;

impl<'a> Lifter<'a> {
    /// `CRC32 r32/r64, r/m8/16/32/64`; the `r64` forms zero the upper half explicitly.
    pub(super) fn handle_crc32(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let src_size = self.operand_size(instruction, 1)?;
        let kernel = Crc32Kernel {
            polynomial: Polynomial::Castagnoli,
            bits: size_to_type(src_size).bits(),
        };

        let src = self.read_operand(instruction, 1, src_size)?;

        let dst_reg = self.operand_register(instruction, 0);
        let dst = self.get_reg_val(dst_reg)?;
        let crc = self.narrow_to(types::I32, dst);

        let result = if self.specialized(Spec::Crc32c) {
            let data = self.narrow_to(size_to_type(src_size), src);
            self.builder.ins().x86_crc32(crc, data)
        } else {
            let src64 = if self.builder.func.dfg.value_type(src) == types::I64 {
                src
            } else {
                self.builder.ins().uextend(types::I64, src)
            };
            self.crc32_kernel(kernel, crc, src64)
        };

        if dst_reg.size() == 8 {
            let wide = self.builder.ins().uextend(types::I64, result);
            self.set_reg_val(dst_reg, wide)
        } else {
            self.set_reg_val(dst_reg, result)
        }
    }
}
