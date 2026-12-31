//! Whole-state saves and restores that also move the data registers.
use super::F80;
use crate::MicroliftError;
use crate::lifter::Lifter;
use cranelift::prelude::*;
use iced_x86::{Instruction, MemorySize};

const REGISTERS: u32 = 8;
/// Significand, then sign and exponent.
const REGISTER_BYTES: i32 = 10;
const SIGN_EXPONENT_OFFSET: i32 = 8;

/// Bytes the environment takes at the start of an FNSAVE image.
const fn env_bytes(wide: bool) -> i32 {
    if wide { 28 } else { 14 }
}

/// Field offsets in an FXSAVE image.
mod fx {
    pub const CONTROL: i32 = 0;
    pub const STATUS: i32 = 2;
    pub const TAG: i32 = 4;
    pub const MXCSR: i32 = 24;
    pub const ST: i32 = 32;
    pub const XMM: i32 = 160;
    /// Both register files use 16-byte slots.
    pub const SLOT: i32 = 16;
    pub const XMM_COUNT: u8 = 16;
}

impl<'a> Lifter<'a> {
    fn load_guest(&mut self, ty: Type, ptr: Value, offset: i32) -> Value {
        self.builder.ins().load(ty, self.guest_flags, ptr, offset)
    }

    /// Load `ST(0)` to `ST(7)` from slots `stride` bytes apart.
    fn load_guest_stack(&mut self, ptr: Value, offset: i32, stride: i32) -> Vec<F80> {
        (0..REGISTERS as i32)
            .map(|i| {
                let slot = offset + i * stride;
                let m = self.load_guest(types::I64, ptr, slot);
                let se = self.load_guest(types::I16, ptr, slot + SIGN_EXPONENT_OFFSET);
                (m, self.builder.ins().uextend(types::I32, se))
            })
            .collect()
    }

    /// Write the registers relative to the live `TOP`, whatever their tags.
    fn fpu_restore_stack(&mut self, values: Vec<F80>) {
        for (i, (m, se)) in (0..REGISTERS).zip(values) {
            let phys = self.fpu_phys_index(i);
            self.fpu_write_phys_raw(phys, m, se);
        }
    }

    /// FNSAVE m94/m108byte - store the environment and `ST(0)` to `ST(7)`, then reset the FPU as `FNINIT` does.
    pub(in crate::arch::x86_64::semantics) fn handle_fnsave(
        &mut self,
        instruction: &Instruction,
    ) -> crate::Result<()> {
        let wide = Self::fpu_env_is_32bit(instruction, "fnsave")?;
        let ptr = self.get_mem_ptr(instruction, 0)?;
        self.fpu_store_env(ptr, wide);
        for i in 0..REGISTERS {
            let phys = self.fpu_phys_index(i);
            let (m, se) = self.fpu_read_phys(phys);
            let slot = env_bytes(wide) + i as i32 * REGISTER_BYTES;
            let flags = self.guest_flags;
            self.builder.ins().store(flags, m, ptr, slot);
            self.builder
                .ins()
                .istore16(flags, se, ptr, slot + SIGN_EXPONENT_OFFSET);
        }
        self.handle_fninit(instruction)
    }

    /// FRSTOR m94/m108byte - reload the state saved by `FNSAVE`.
    pub(in crate::arch::x86_64::semantics) fn handle_frstor(
        &mut self,
        instruction: &Instruction,
    ) -> crate::Result<()> {
        let wide = Self::fpu_env_is_32bit(instruction, "frstor")?;
        let ptr = self.get_mem_ptr(instruction, 0)?;
        // Read the end of the image before changing anything, in case it faults.
        let values = self.load_guest_stack(ptr, env_bytes(wide), REGISTER_BYTES);
        self.fpu_load_env(ptr, wide);
        self.fpu_restore_stack(values);
        Ok(())
    }

    /// FXRSTOR m512byte - reload the x87 and SSE state saved by `FXSAVE`.
    /// The opcode and pointer fields are ignored, and reserved `MXCSR` bits dropped (no `#GP` modelled).
    pub(in crate::arch::x86_64::semantics) fn handle_fxrstor(
        &mut self,
        instruction: &Instruction,
    ) -> crate::Result<()> {
        match instruction.memory_size() {
            MemorySize::Fxsave_512Byte | MemorySize::Fxsave64_512Byte => {}
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("fxrstor-{:?}", other),
                });
            }
        }
        let ptr = self.get_mem_ptr(instruction, 0)?;
        // Read the whole image before changing anything, in case it faults.
        let cw = self.load_guest(types::I16, ptr, fx::CONTROL);
        let sw = self.load_guest(types::I16, ptr, fx::STATUS);
        let tag = self.load_guest(types::I8, ptr, fx::TAG);
        let mxcsr = self.load_guest(types::I32, ptr, fx::MXCSR);
        let stack = self.load_guest_stack(ptr, fx::ST, fx::SLOT);
        let vectors: Vec<(Value, Value)> = (0..i32::from(fx::XMM_COUNT))
            .map(|i| {
                let slot = fx::XMM + i * fx::SLOT;
                (
                    self.load_guest(types::I64, ptr, slot),
                    self.load_guest(types::I64, ptr, slot + 8),
                )
            })
            .collect();

        self.fpu_restore_control(cw, sw);
        let tag = self.builder.ins().uextend(types::I32, tag);
        self.fpu_store_tag(tag);
        self.fpu_restore_stack(stack);
        self.set_mxcsr(mxcsr);
        for (i, (lo, hi)) in (0..fx::XMM_COUNT).zip(vectors) {
            self.set_xmm_lo(i, lo);
            self.set_xmm_hi(i, hi);
        }
        Ok(())
    }
}
