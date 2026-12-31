//! x87 FPU instruction semantics.
//!
//! Stack writes reach the context immediately for fault recovery and exits.
//! Within a block, a virtual stack forwards full 80-bit values across
//! pushes, pops and exchanges without reloading the physical registers.

mod bcd;
mod convert;
mod state;

use crate::MicroliftError;
use crate::arch::x86_64::context::{RegisterContext, X87_CW_RESET};
use crate::arch::x86_64::semantics::softfloat::{self, F80Kernel};
use crate::lifter::{Lifter, X86Flag};
use convert::FloatFormat;
use cranelift::prelude::*;
use iced_x86::{Instruction, MemorySize, Mnemonic, OpKind};
use softfloat::{INT_BIT as F80_INT_BIT, round};

/// Binary x87 arithmetic ops, so one handler covers `FADD`/`FSUB`/`FSUBR`/`FMUL`/`FDIV`/`FDIVR` and their popping forms.
#[derive(Clone, Copy)]
pub(super) enum FpuOp {
    Add,
    Sub,
    /// Reverse subtract: `dst = src - dst`.
    Subr,
    Mul,
    Div,
    /// Reverse divide: `dst = src / dst`.
    Divr,
}

/// A raw 80-bit x87 value in IR: `(mantissa: i64, sign_exp: i32)`.
type F80 = (Value, Value);

#[derive(Default, Clone, Copy)]
enum Slot {
    #[default]
    Unknown,
    Full(F80),
    Empty,
}

#[derive(Default)]
pub(crate) struct StackCache {
    block: Option<Block>,
    slots: [Slot; 8],
}

const STACK_FAULT: i64 = round::INVALID | (1 << 6);

// Status-word condition-code bit positions.
const SW_C0: i64 = round::C0;
const SW_C1: i64 = round::C1;
const SW_C2: i64 = round::C2;
const SW_C3: i64 = round::C3;
const SW_CC_MASK: i64 = SW_C0 | SW_C1 | SW_C2 | SW_C3;

impl<'a> Lifter<'a> {
    fn fpu_slots(&mut self) -> &mut [Slot; 8] {
        let block = self.builder.current_block();
        let cache = &mut self.state.x87;
        if cache.block != block {
            cache.block = block;
            cache.slots.fill(Slot::Unknown);
        }
        &mut cache.slots
    }

    fn fpu_ctx_ptr(&mut self) -> Value {
        self.builder.use_var(self.state.context_ptr)
    }

    fn fpu_load_top(&mut self) -> Value {
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_top) as i32;
        let t = self.ctx_load(types::I16, ctx, off);
        self.builder.ins().uextend(types::I32, t)
    }

    /// Store a new top-of-stack pointer (only the low 3 bits matter).
    fn fpu_store_top(&mut self, top: Value) {
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_top) as i32;
        let t16 = self.builder.ins().ireduce(types::I16, top);
        self.ctx_store(t16, ctx, off);
    }

    fn fpu_phys_index(&mut self, i: u32) -> Value {
        let top = self.fpu_load_top();
        let raw = self.builder.ins().iadd_imm_s(top, i as i64);
        self.builder.ins().band_imm_u(raw, 7)
    }

    /// Pointer to physical slot `phys` (`I32`, 0-7), for computed slots.
    fn fpu_phys_ptr(&mut self, phys: Value) -> Value {
        let byte_off = self.builder.ins().imul_imm_s(phys, 16);
        let byte_off = self.builder.ins().uextend(types::I64, byte_off);
        let ctx = self.fpu_ctx_ptr();
        let fpr_off = std::mem::offset_of!(RegisterContext, fpr) as i64;
        let base = self.builder.ins().iadd_imm_s(ctx, fpr_off);
        self.builder.ins().iadd(base, byte_off)
    }

    fn fpu_occupied(&mut self, phys: Value) -> Value {
        let tag = self.fpu_load_tag();
        let bits = self.builder.ins().ushr(tag, phys);
        let bit = self.builder.ins().band_imm_u(bits, 1);
        self.builder.ins().icmp_imm_s(IntCC::NotEqual, bit, 0)
    }

    fn fpu_indefinite_if(&mut self, fault: Value, (m, se): F80) -> F80 {
        let (qm, qse) = softfloat::qnan(&mut self.builder);
        (
            self.builder.ins().select(fault, qm, m),
            self.builder.ins().select(fault, qse, se),
        )
    }

    /// Return the empty predicate separately so stores can defer the
    /// stack fault until after the guest memory access succeeds.
    fn fpu_source(&mut self, i: u32) -> (F80, Option<Value>) {
        if let Slot::Full(value) = self.fpu_slots()[i as usize] {
            return (value, None);
        }
        let phys = self.fpu_phys_index(i);
        let value = self.fpu_read_phys(phys);
        let occupied = self.fpu_occupied(phys);
        let empty = self.builder.ins().bxor_imm_u(occupied, 1);
        (self.fpu_indefinite_if(empty, value), Some(empty))
    }

    fn fpu_record_empty(&mut self, empty: Option<Value>) {
        if let Some(empty) = empty {
            let flags = round::flag(&mut self.builder, empty, STACK_FAULT);
            self.fpu_merge_status(0, flags);
        }
    }

    fn fpu_read_st(&mut self, i: u32) -> F80 {
        let (value, empty) = self.fpu_source(i);
        self.fpu_record_empty(empty);
        value
    }

    fn fpu_read_phys(&mut self, phys: Value) -> F80 {
        let p = self.fpu_phys_ptr(phys);
        let x87 = self.x87_flags();
        let mant = self.builder.ins().load(types::I64, x87, p, 0);
        let se16 = self.builder.ins().load(types::I16, x87, p, 8);
        let se = self.builder.ins().uextend(types::I32, se16);
        (mant, se)
    }

    fn fpu_write_st_raw(&mut self, i: u32, mant: Value, se: Value) {
        let phys = self.fpu_phys_index(i);
        if !matches!(self.fpu_slots()[i as usize], Slot::Full(_)) {
            self.fpu_set_tag_phys(phys, true);
        }
        self.fpu_slots()[i as usize] = Slot::Full((mant, se));
        self.fpu_write_phys_raw(phys, mant, se);
    }

    fn fpu_write_phys_raw(&mut self, phys: Value, mant: Value, se: Value) {
        let p = self.fpu_phys_ptr(phys);
        self.fpu_write_ptr_raw(p, mant, se);
    }

    fn fpu_write_ptr_raw(&mut self, p: Value, mant: Value, se: Value) {
        let x87 = self.x87_flags();
        let se16 = self.builder.ins().ireduce(types::I16, se);
        self.builder.ins().store(x87, mant, p, 0);
        self.builder.ins().store(x87, se16, p, 8);
    }

    /// Push: decrement `TOP`, store into the new `ST(0)`, mark it valid in the tag word.
    fn fpu_push_raw(&mut self, mant: Value, se: Value) {
        let top = self.fpu_load_top();
        let dec = self.builder.ins().iadd_imm_s(top, -1);
        let new_top = self.builder.ins().band_imm_u(dec, 7);
        let (mant, se) = if matches!(self.fpu_slots()[7], Slot::Empty) {
            self.fpu_clear_c1();
            (mant, se)
        } else {
            let overflow = self.fpu_occupied(new_top);
            let flags = round::flag(&mut self.builder, overflow, STACK_FAULT | SW_C1);
            self.fpu_record(flags);
            self.fpu_indefinite_if(overflow, (mant, se))
        };
        self.fpu_slots().rotate_right(1);
        self.fpu_slots()[0] = Slot::Full((mant, se));
        self.fpu_store_top(new_top);
        self.fpu_write_phys_raw(new_top, mant, se);
        self.fpu_set_tag_phys(new_top, true);
    }

    /// Pop: mark `ST(0)` empty in the tag word and increment `TOP`.
    fn fpu_pop(&mut self) {
        self.fpu_slots()[0] = Slot::Empty;
        self.fpu_slots().rotate_left(1);
        let top = self.fpu_load_top();
        self.fpu_set_tag_phys(top, false);
        let inc = self.builder.ins().iadd_imm_s(top, 1);
        let new_top = self.builder.ins().band_imm_u(inc, 7);
        self.fpu_store_top(new_top);
    }

    /// Load the abridged tag word as an `I32` (FXSAVE `ftw` encoding: bit `i` set = register `i` valid).
    fn fpu_load_tag(&mut self) -> Value {
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_tag) as i32;
        let t = self.ctx_load(types::I16, ctx, off);
        self.builder.ins().uextend(types::I32, t)
    }

    fn fpu_store_tag(&mut self, tag: Value) {
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_tag) as i32;
        let t16 = self.builder.ins().ireduce(types::I16, tag);
        self.ctx_store(t16, ctx, off);
    }

    fn fpu_set_tag_phys(&mut self, phys: Value, valid: bool) {
        let one = self.builder.ins().iconst(types::I32, 1);
        let bit = self.builder.ins().ishl(one, phys);
        let tag = self.fpu_load_tag();
        let new = if valid {
            self.builder.ins().bor(tag, bit)
        } else {
            self.builder.ins().band_not(tag, bit)
        };
        self.fpu_store_tag(new);
    }

    /// Resolve operand `op_index` to a stack index (`ST(n)` -> `n`).
    fn fpu_st_index(&self, instruction: &Instruction, op_index: u32) -> crate::Result<u32> {
        let reg = self.operand_register(instruction, op_index);
        if reg.is_st() {
            Ok(reg.number() as u32)
        } else {
            Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("fpu-op{}-not-st-{:?}", op_index, reg),
            })
        }
    }

    /// Widen a memory operand to the register format.
    fn fpu_load_mem_f80(
        &mut self,
        instruction: &Instruction,
        op_index: u32,
    ) -> crate::Result<(Value, Value)> {
        if matches!(
            instruction.memory_size(),
            MemorySize::Int16 | MemorySize::Int32
        ) {
            return self.fpu_load_mem_int_f80(instruction, op_index);
        }
        let ptr = self.get_mem_ptr(instruction, op_index)?;
        match instruction.memory_size() {
            MemorySize::Float32 => {
                let bits = self.builder.ins().uload32(self.guest_flags, ptr, 0);
                Ok(self.float_to_f80(
                    bits,
                    FloatFormat::SINGLE,
                    instruction.mnemonic() == Mnemonic::Fld,
                ))
            }
            MemorySize::Float64 => {
                let bits = self
                    .builder
                    .ins()
                    .load(types::I64, self.guest_flags, ptr, 0);
                Ok(self.float_to_f80(
                    bits,
                    FloatFormat::DOUBLE,
                    instruction.mnemonic() == Mnemonic::Fld,
                ))
            }
            MemorySize::Float80 => {
                let mant = self
                    .builder
                    .ins()
                    .load(types::I64, self.guest_flags, ptr, 0);
                let se16 = self
                    .builder
                    .ins()
                    .load(types::I16, self.guest_flags, ptr, 8);
                let se = self.builder.ins().uextend(types::I32, se16);
                Ok((mant, se))
            }
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("fpu-load-mem-{:?}", other),
            }),
        }
    }

    /// Load an integer memory operand (`m16`/`m32`/`m64`) as a raw 80-bit value.
    fn fpu_load_mem_int_f80(
        &mut self,
        instruction: &Instruction,
        op_index: u32,
    ) -> crate::Result<(Value, Value)> {
        let ptr = self.get_mem_ptr(instruction, op_index)?;
        let int64 = match instruction.memory_size() {
            MemorySize::Int16 => {
                let v = self
                    .builder
                    .ins()
                    .load(types::I16, self.guest_flags, ptr, 0);
                self.builder.ins().sextend(types::I64, v)
            }
            MemorySize::Int32 => {
                let v = self
                    .builder
                    .ins()
                    .load(types::I32, self.guest_flags, ptr, 0);
                self.builder.ins().sextend(types::I64, v)
            }
            MemorySize::Int64 => self
                .builder
                .ins()
                .load(types::I64, self.guest_flags, ptr, 0),
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("fpu-load-int-{:?}", other),
                });
            }
        };
        Ok(self.i64_to_f80(int64))
    }

    /// FLD - push a floating-point value: `FLD m32/m64/m80` (`flds`/`fldl`/`fldt`) and `FLD ST(i)`; exact.
    pub(super) fn handle_fld(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let (mant, se) = match self.operand_kind(instruction, 0) {
            OpKind::Memory => self.fpu_load_mem_f80(instruction, 0)?,
            OpKind::Register => {
                let i = self.fpu_st_index(instruction, 0)?;
                self.fpu_read_st(i)
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("fld-{:?}", other),
                });
            }
        };
        self.fpu_push_raw(mant, se);
        Ok(())
    }

    /// FILD - convert an integer in memory to 80-bit and push it (exact).
    pub(super) fn handle_fild(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let (mant, se) = self.fpu_load_mem_int_f80(instruction, 0)?;
        self.fpu_push_raw(mant, se);
        Ok(())
    }

    /// The constants have two extra bits internally. Only RC affects them,
    /// and rounding them raises neither PE nor C1.
    pub(super) fn handle_fld_const(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let (floor, exp, nearest_up): (u64, i64, bool) = match instruction.mnemonic() {
            Mnemonic::Fldz => (0, 0, false),
            Mnemonic::Fld1 => (1 << 63, 0x3fff, false),
            Mnemonic::Fldpi => (0xc90f_daa2_2168_c234, 0x4000, true),
            Mnemonic::Fldl2t => (0xd49a_784b_cd1b_8afe, 0x4000, false),
            Mnemonic::Fldl2e => (0xb8aa_3b29_5c17_f0bb, 0x3fff, true),
            Mnemonic::Fldlg2 => (0x9a20_9a84_fbcf_f798, 0x3ffd, true),
            Mnemonic::Fldln2 => (0xb172_17f7_d1cf_79ab, 0x3ffe, true),
            _ => unreachable!(),
        };
        let mut mant = self.builder.ins().iconst(types::I64, floor as i64);
        if !matches!(instruction.mnemonic(), Mnemonic::Fldz | Mnemonic::Fld1) {
            let cw = self.fpu_control();
            let rc = round::mode(&mut self.builder, cw);
            let up = if nearest_up {
                let odd = self.builder.ins().band_imm_u(rc, 1);
                self.builder.ins().icmp_imm_s(IntCC::Equal, odd, 0)
            } else {
                self.builder.ins().icmp_imm_s(IntCC::Equal, rc, round::UP)
            };
            let inc = self.builder.ins().uextend(types::I64, up);
            mant = self.builder.ins().iadd(mant, inc);
        }
        let se = self.builder.ins().iconst(types::I32, exp);
        self.fpu_push_raw(mant, se);
        Ok(())
    }

    /// FST / FSTP - store `ST(0)`: `FST(P) m32/m64`, `FSTP m80` (`fstpt`), `FST(P) ST(i)`; `pop` selects the popping form.
    pub(super) fn handle_fst(&mut self, instruction: &Instruction, pop: bool) -> crate::Result<()> {
        let ((mant, se), empty) = self.fpu_source(0);
        match self.operand_kind(instruction, 0) {
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, 0)?;
                match instruction.memory_size() {
                    MemorySize::Float32 => {
                        let r = self.f80_to_float(mant, se, FloatFormat::SINGLE);
                        self.builder
                            .ins()
                            .istore32(self.guest_flags, r.value, ptr, 0);
                        self.fpu_record(r.flags);
                    }
                    MemorySize::Float64 => {
                        let r = self.f80_to_float(mant, se, FloatFormat::DOUBLE);
                        self.builder.ins().store(self.guest_flags, r.value, ptr, 0);
                        self.fpu_record(r.flags);
                    }
                    MemorySize::Float80 => {
                        let se16 = self.builder.ins().ireduce(types::I16, se);
                        self.builder.ins().store(self.guest_flags, mant, ptr, 0);
                        self.builder.ins().store(self.guest_flags, se16, ptr, 8);
                        self.fpu_clear_c1();
                    }
                    other => {
                        return Err(MicroliftError::UnsupportedInstruction {
                            mnemonic: format!("fst-mem-{:?}", other),
                        });
                    }
                }
            }
            OpKind::Register => {
                self.fpu_clear_c1();
                let i = self.fpu_st_index(instruction, 0)?;
                self.fpu_write_st_raw(i, mant, se);
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("fst-{:?}", other),
                });
            }
        }
        self.fpu_record_empty(empty);
        if pop {
            self.fpu_pop();
        }
        Ok(())
    }

    /// FIST / FISTP / FISTTP - store `ST(0)` as an integer; `pop` selects the popping form, `truncate` selects `FISTTP`.
    pub(super) fn handle_fist(
        &mut self,
        instruction: &Instruction,
        pop: bool,
        truncate: bool,
    ) -> crate::Result<()> {
        let ((mant, se), empty) = self.fpu_source(0);
        let width = match instruction.memory_size() {
            MemorySize::Int16 => 16,
            MemorySize::Int32 => 32,
            MemorySize::Int64 => 64,
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("fist-mem-{other:?}"),
                });
            }
        };
        let r = self.f80_to_int(mant, se, truncate, width);
        let ptr = self.get_mem_ptr(instruction, 0)?;
        match width {
            16 => self
                .builder
                .ins()
                .istore16(self.guest_flags, r.value, ptr, 0),
            32 => self
                .builder
                .ins()
                .istore32(self.guest_flags, r.value, ptr, 0),
            _ => self.builder.ins().store(self.guest_flags, r.value, ptr, 0),
        };
        self.fpu_record(r.flags);
        self.fpu_record_empty(empty);
        if pop {
            self.fpu_pop();
        }
        Ok(())
    }

    /// FXCH - exchange `ST(0)` with `ST(i)` (default `ST(1)`); iced decodes two operands, so the partner is the *last* one.
    pub(super) fn handle_fxch(&mut self, instruction: &Instruction) -> crate::Result<()> {
        self.fpu_clear_c1();
        let i = match instruction.op_count() {
            0 => 1,
            n => self.fpu_st_index(instruction, n - 1)?,
        };
        let (a_mant, a_se) = self.fpu_read_st(0);
        let (b_mant, b_se) = self.fpu_read_st(i);
        self.fpu_write_st_raw(0, b_mant, b_se);
        self.fpu_write_st_raw(i, a_mant, a_se);
        Ok(())
    }

    /// Resolve `(dst_index, dst, src)` for a binary x87 arithmetic instruction across its register, memory and implicit (`FADDP`-style) forms.
    fn fpu_binop_operands_raw(
        &mut self,
        instruction: &Instruction,
    ) -> crate::Result<(u32, F80, F80)> {
        match instruction.op_count() {
            0 => {
                // Implicit popping form, e.g. `faddp` == `faddp st(1), st(0)`.
                let dst = self.fpu_read_st(1);
                let src = self.fpu_read_st(0);
                Ok((1, dst, src))
            }
            1 => {
                // Single operand: `fadd m32/m64` (dst = ST0) or `fadd st(i)`
                // (== `fadd st(0), st(i)`).
                match self.operand_kind(instruction, 0) {
                    OpKind::Memory => {
                        let src = self.fpu_load_mem_f80(instruction, 0)?;
                        let dst = self.fpu_read_st(0);
                        Ok((0, dst, src))
                    }
                    OpKind::Register => {
                        let i = self.fpu_st_index(instruction, 0)?;
                        let dst = self.fpu_read_st(0);
                        let src = self.fpu_read_st(i);
                        Ok((0, dst, src))
                    }
                    other => Err(MicroliftError::UnsupportedInstruction {
                        mnemonic: format!("fpu-binop-{:?}", other),
                    }),
                }
            }
            _ => {
                let dst_idx = self.fpu_st_index(instruction, 0)?;
                let src_idx = self.fpu_st_index(instruction, 1)?;
                let dst = self.fpu_read_st(dst_idx);
                let src = self.fpu_read_st(src_idx);
                Ok((dst_idx, dst, src))
            }
        }
    }

    /// Emit one softfloat kernel over raw 80-bit operands as a call to the shared helper, or inline when outlining is off (see [`F80Kernel`]).
    fn f80_kernel(&mut self, kernel: F80Kernel, args: &[Value]) -> Vec<Value> {
        if !self.outline_helpers() {
            return kernel.emit(&mut self.builder, args);
        }

        let call_conv = self.builder.func.signature.call_conv;
        let func_ref = self.outlined_helper(kernel.symbol(), kernel.signature(call_conv), |b| {
            kernel.build_body(b)
        });
        let call = self.builder.ins().call(func_ref, args);
        self.builder.inst_results(call).to_vec()
    }

    fn fpu_control(&mut self) -> Value {
        let ctx = self.fpu_ctx_ptr();
        let cw = self.ctx_load(
            types::I16,
            ctx,
            std::mem::offset_of!(RegisterContext, fpu_cw) as i32,
        );
        self.builder.ins().uextend(types::I32, cw)
    }

    fn fpu_clear_c1(&mut self) {
        let zero = self.builder.ins().iconst(types::I32, 0);
        self.fpu_record(zero);
    }

    fn fpu_record(&mut self, flags: Value) {
        self.fpu_merge_status(SW_C1, flags);
    }

    fn f80_result(&mut self, kernel: F80Kernel, args: &[Value]) -> (F80, Value) {
        debug_assert_ne!(kernel, F80Kernel::Cmp);
        let r = self.f80_kernel(kernel, args);
        let flags = self.builder.ins().ushr_imm_u(r[1], 16);
        let se = self.builder.ins().band_imm_u(r[1], 0xffff);
        ((r[0], se), flags)
    }

    fn f80_value_kernel(&mut self, kernel: F80Kernel, args: &[Value]) -> F80 {
        let (result, flags) = self.f80_result(kernel, args);
        self.fpu_record(flags);
        result
    }

    /// FADD/FSUB/FSUBR/FMUL/FDIV/FDIVR and their `...P` popping variants, via the 80-bit kernels.
    pub(super) fn handle_farith(
        &mut self,
        instruction: &Instruction,
        op: FpuOp,
        pop: bool,
    ) -> crate::Result<()> {
        let (dst_idx, (dm, dse), (sm, sse)) = self.fpu_binop_operands_raw(instruction)?;
        let cw = self.fpu_control();
        let (kernel, args) = match op {
            FpuOp::Add => (F80Kernel::Add, [dm, dse, sm, sse, cw]),
            FpuOp::Sub => (F80Kernel::Sub, [dm, dse, sm, sse, cw]),
            FpuOp::Subr => (F80Kernel::Sub, [sm, sse, dm, dse, cw]),
            FpuOp::Mul => (F80Kernel::Mul, [dm, dse, sm, sse, cw]),
            FpuOp::Div => (F80Kernel::Div, [dm, dse, sm, sse, cw]),
            FpuOp::Divr => (F80Kernel::Div, [sm, sse, dm, dse, cw]),
        };
        let (rm, rse) = self.f80_value_kernel(kernel, &args);
        self.fpu_write_st_raw(dst_idx, rm, rse);
        if pop {
            self.fpu_pop();
        }
        Ok(())
    }

    pub(super) fn handle_fsign(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let ((mant, se), empty) = self.fpu_source(0);
        let changed = match instruction.mnemonic() {
            Mnemonic::Fabs => self.builder.ins().band_imm_u(se, 0x7fff),
            Mnemonic::Fchs => self.builder.ins().bxor_imm_u(se, 0x8000),
            _ => unreachable!(),
        };
        let se = if let Some(empty) = empty {
            let flags = round::flag(&mut self.builder, empty, STACK_FAULT);
            self.fpu_record(flags);
            self.builder.ins().select(empty, se, changed)
        } else {
            self.fpu_clear_c1();
            changed
        };
        self.fpu_write_st_raw(0, mant, se);
        Ok(())
    }

    /// FSQRT - square root of `ST(0)` (bit-exact 80-bit).
    pub(super) fn handle_fsqrt(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let (m, se) = self.fpu_read_st(0);
        let cw = self.fpu_control();
        let (rm, rse) = self.f80_value_kernel(F80Kernel::Sqrt, &[m, se, cw]);
        self.fpu_write_st_raw(0, rm, rse);
        Ok(())
    }

    /// FYL2X, FYL2XP1 and FPATAN - combine `ST(0)` and `ST(1)` into `ST(1)`, then pop.
    pub(super) fn handle_fbinary_transcendental(
        &mut self,
        instruction: &Instruction,
    ) -> crate::Result<()> {
        let kernel = match instruction.mnemonic() {
            Mnemonic::Fyl2x => F80Kernel::Yl2x,
            Mnemonic::Fyl2xp1 => F80Kernel::Yl2xp1,
            Mnemonic::Fpatan => F80Kernel::Atan2,
            _ => unreachable!(),
        };
        let cw = self.fpu_control();
        let (xm, xse) = self.fpu_read_st(0);
        let (ym, yse) = self.fpu_read_st(1);
        let (rm, rse) = self.f80_value_kernel(kernel, &[xm, xse, ym, yse, cw]);
        self.fpu_write_st_raw(1, rm, rse);
        self.fpu_pop();
        Ok(())
    }

    /// FPREM and FPREM1 - `ST(0) = ST(0) - ST(1) * n`, or a step towards it with C2 set.
    /// `n` is the quotient, truncated by FPREM and rounded to nearest even by FPREM1.
    pub(super) fn handle_fprem(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let kernel = match instruction.mnemonic() {
            Mnemonic::Fprem => F80Kernel::Prem,
            Mnemonic::Fprem1 => F80Kernel::Prem1,
            _ => unreachable!(),
        };
        let cw = self.fpu_control();
        let (xm, xse) = self.fpu_read_st(0);
        let (ym, yse) = self.fpu_read_st(1);
        let ((rm, rse), status) = self.f80_result(kernel, &[xm, xse, ym, yse, cw]);
        self.fpu_store_cc(status);
        self.fpu_write_st_raw(0, rm, rse);
        Ok(())
    }

    /// FSCALE - `ST(0) = ST(0) * 2^trunc(ST(1))`.
    pub(super) fn handle_fscale(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let cw = self.fpu_control();
        let (xm, xse) = self.fpu_read_st(0);
        let (ym, yse) = self.fpu_read_st(1);
        let (rm, rse) = self.f80_value_kernel(F80Kernel::Scale, &[xm, xse, ym, yse, cw]);
        self.fpu_write_st_raw(0, rm, rse);
        Ok(())
    }

    /// F2XM1 - `ST(0) = 2^ST(0) - 1`.
    pub(super) fn handle_f2xm1(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let (m, se) = self.fpu_read_st(0);
        let cw = self.fpu_control();
        let (rm, rse) = self.f80_value_kernel(F80Kernel::Exp2m1, &[m, se, cw]);
        self.fpu_write_st_raw(0, rm, rse);
        Ok(())
    }

    // `FSIN`/`FCOS`/`FSINCOS`/`FPTAN` share one out-of-range protocol and kernel.

    /// The finite range check leaves ST(0) untouched. Unsupported
    /// encodings and infinities instead produce the invalid result.
    fn fpu_trig_out_of_range(&mut self, m: Value, se: Value) -> Value {
        let b = &mut self.builder;
        let exp = b.ins().band_imm_u(se, 0x7fff);
        let finite = b.ins().icmp_imm_s(IntCC::NotEqual, exp, 0x7fff);
        let too_big = b
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, exp, 16383 + 63);
        let unsupported = softfloat::unsupported(b, m, se);
        let inf = softfloat::is_inf(b, m, se);
        let snan = softfloat::signaling(b, m, se);
        let invalid = b.ins().bor(inf, snan);
        let invalid = b.ins().bor(invalid, unsupported);
        let sub = softfloat::denormal(b, m, se);
        let ie = round::flag(b, invalid, round::INVALID);
        let de = round::flag(b, sub, round::DENORMAL);
        let flags = b.ins().bor(ie, de);
        let finite = b.ins().band_not(finite, unsupported);
        let out = b.ins().band(finite, too_big);
        self.fpu_record(flags);
        out
    }

    fn f80_trig(&mut self, m: Value, se: Value, phase: i64, cw: Value) -> (F80, Value) {
        let phase = self.builder.ins().iconst(types::I32, phase);
        self.f80_result(F80Kernel::Trig, &[m, se, phase, cw])
    }

    pub(super) fn handle_ftrig(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let (m, se) = self.fpu_read_st(0);
        let out_of_range = self.fpu_trig_out_of_range(m, se);
        let phase = match instruction.mnemonic() {
            Mnemonic::Fsin => softfloat::TRIG_PHASE_SIN,
            Mnemonic::Fcos => softfloat::TRIG_PHASE_COS,
            _ => unreachable!(),
        };
        let cw = self.fpu_control();
        let ((rm, rse), flags) = self.f80_trig(m, se, phase, cw);
        let nm = self.builder.ins().select(out_of_range, m, rm);
        let nse = self.builder.ins().select(out_of_range, se, rse);
        self.fpu_write_st_raw(0, nm, nse);
        let c2 = round::flag(&mut self.builder, out_of_range, SW_C2);
        let cc = self.builder.ins().bor(c2, flags);
        self.fpu_store_cc(cc);
        Ok(())
    }

    /// FSINCOS - `ST(0) = sin(x)`, then push `cos(x)`, so the cosine ends up in
    /// `ST(0)` and the sine in `ST(1)`.
    pub(super) fn handle_fsincos(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let (m, se) = self.fpu_read_st(0);
        let out_of_range = self.fpu_trig_out_of_range(m, se);
        let cw = self.fpu_control();
        let (sin, sf) = self.f80_trig(m, se, softfloat::TRIG_PHASE_SIN, cw);
        let (cos, cf) = self.f80_trig(m, se, softfloat::TRIG_PHASE_COS, cw);
        let sf = self.builder.ins().band_imm_u(sf, !SW_C1);
        let flags = self.builder.ins().bor(sf, cf);
        self.fpu_replace_and_push(out_of_range, (m, se), sin, cos, flags);
        Ok(())
    }

    /// FPTAN - `ST(0) = tan(x)`, then push `1.0` (the divisor of the implied
    /// ratio, which is what makes `FPTAN`/`FPATAN` compose).
    pub(super) fn handle_fptan(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let (m, se) = self.fpu_read_st(0);
        let out_of_range = self.fpu_trig_out_of_range(m, se);
        // Only the quotient uses the guest rounding direction.
        let nearest = self.builder.ins().iconst(types::I32, X87_CW_RESET as i64);
        let ((sm, sse), sf) = self.f80_trig(m, se, softfloat::TRIG_PHASE_SIN, nearest);
        let ((cm, cse), _) = self.f80_trig(m, se, softfloat::TRIG_PHASE_COS, nearest);
        let cw = self.fpu_control();
        let cw = self.builder.ins().bor_imm_u(cw, round::PC_MASK);
        let ((tm, tse), flags) = self.f80_result(F80Kernel::Div, &[sm, sse, cm, cse, cw]);
        let sf = self
            .builder
            .ins()
            .band_imm_u(sf, round::INEXACT | round::UNDERFLOW);
        let flags = self.builder.ins().bor(flags, sf);
        let (tm, tse, flags) =
            softfloat::adjust_tiny_tangent(&mut self.builder, se, cw, tm, tse, flags);
        let one_m = self.builder.ins().iconst(types::I64, F80_INT_BIT);
        let one_se = self.builder.ins().iconst(types::I32, 0x3FFF);
        let nan = softfloat::is_nan(&mut self.builder, tm, tse);
        let upper_m = self.builder.ins().select(nan, tm, one_m);
        let upper_se = self.builder.ins().select(nan, tse, one_se);
        self.fpu_replace_and_push(out_of_range, (m, se), (tm, tse), (upper_m, upper_se), flags);
        Ok(())
    }

    /// The stack half of `FSINCOS`/`FPTAN`/`FXTRACT`: replace `ST(0)` with `lower` and push `upper`; out of range, `ST(0)` keeps `orig` and nothing is pushed.
    /// Branchless: out of range `TOP` stays put and both stores hit the original slot with the same value.
    fn fpu_replace_and_push(
        &mut self,
        out_of_range: Value,
        orig: F80,
        lower: F80,
        upper: F80,
        result_flags: Value,
    ) {
        let top = self.fpu_load_top();
        let dec = self.builder.ins().iadd_imm_s(top, -1);
        let dec = self.builder.ins().band_imm_u(dec, 7);
        let new_top = self.builder.ins().select(out_of_range, top, dec);

        let occupied = self.fpu_occupied(dec);
        let overflow = self.builder.ins().band_not(occupied, out_of_range);
        let lower = self.fpu_indefinite_if(overflow, lower);
        let upper = self.fpu_indefinite_if(overflow, upper);
        let fault = self.builder.ins().iconst(types::I32, STACK_FAULT | SW_C1);
        let flags = self.builder.ins().select(overflow, fault, result_flags);
        let c2 = self.builder.ins().iconst(types::I32, SW_C2);
        let cc = self.builder.ins().select(out_of_range, c2, flags);
        self.fpu_store_cc(cc);

        let lo_m = self.builder.ins().select(out_of_range, orig.0, lower.0);
        let lo_se = self.builder.ins().select(out_of_range, orig.1, lower.1);
        let up_m = self.builder.ins().select(out_of_range, orig.0, upper.0);
        let up_se = self.builder.ins().select(out_of_range, orig.1, upper.1);

        self.state.x87 = Default::default();
        // `top` is the argument's slot - ST(1) once the push lands.
        self.fpu_write_phys_raw(top, lo_m, lo_se);
        self.fpu_write_phys_raw(new_top, up_m, up_se);
        self.fpu_store_top(new_top);
        self.fpu_set_tag_phys(top, true);
        self.fpu_set_tag_phys(new_top, true);
    }

    fn fpu_cmp_predicates(&mut self, a: F80, b: F80, mnemonic: Mnemonic) -> (Value, Value, Value) {
        let r = self.f80_kernel(F80Kernel::Cmp, &[a.0, a.1, b.0, b.1]);
        let ir = &mut self.builder;
        let invalid = if matches!(
            mnemonic,
            Mnemonic::Fucom
                | Mnemonic::Fucomp
                | Mnemonic::Fucompp
                | Mnemonic::Fucomi
                | Mnemonic::Fucomip
        ) {
            let raises = |ir: &mut cranelift_frontend::FunctionBuilder, (m, se): F80| {
                let bad = softfloat::unsupported(ir, m, se);
                let signaling = softfloat::signaling(ir, m, se);
                ir.ins().bor(bad, signaling)
            };
            let left = raises(ir, a);
            let right = raises(ir, b);
            ir.ins().bor(left, right)
        } else {
            r[0]
        };
        let left = softfloat::denormal(ir, a.0, a.1);
        let right = softfloat::denormal(ir, b.0, b.1);
        let sub = ir.ins().bor(left, right);
        let sub = ir.ins().band_not(sub, r[0]);
        let ie = round::flag(ir, invalid, round::INVALID);
        let de = round::flag(ir, sub, round::DENORMAL);
        let flags = ir.ins().bor(ie, de);
        self.fpu_record(flags);
        (r[0], r[1], r[2])
    }

    /// Resolve a compare's raw 80-bit source (and stack index): `FCOM`/`FUCOM` take `ST(i)` or memory; the `...I` forms two `ST` operands.
    fn fpu_cmp_src(&mut self, instruction: &Instruction) -> crate::Result<(Value, Value)> {
        if instruction.op_count() == 0 {
            // `fcom`/`fucom` with no operand compare against ST(1).
            return Ok(self.fpu_read_st(1));
        }
        // The source is the last operand.
        let op_index = instruction.op_count() - 1;
        match self.operand_kind(instruction, op_index) {
            OpKind::Memory => self.fpu_load_mem_f80(instruction, op_index),
            OpKind::Register => {
                let i = self.fpu_st_index(instruction, op_index)?;
                Ok(self.fpu_read_st(i))
            }
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("fpu-cmp-src-{:?}", other),
            }),
        }
    }

    pub(super) fn handle_fcom(
        &mut self,
        instruction: &Instruction,
        pops: usize,
    ) -> crate::Result<()> {
        let b = self.fpu_cmp_src(instruction)?;
        let a = self.fpu_read_st(0);
        let predicates = self.fpu_cmp_predicates(a, b, instruction.mnemonic());
        self.fpu_compare_cc(predicates);
        for _ in 0..pops {
            self.fpu_pop();
        }
        Ok(())
    }

    /// FCOMI/FCOMIP/FUCOMI/FUCOMIP - compare `ST(0)` with `ST(i)` and set ZF/PF/CF (OF/SF/AF cleared); `pop` selects the popping variant.
    pub(super) fn handle_fcomi(
        &mut self,
        instruction: &Instruction,
        pop: bool,
    ) -> crate::Result<()> {
        let b = self.fpu_cmp_src(instruction)?;
        let a = self.fpu_read_st(0);
        let (unord, eq, lt) = self.fpu_cmp_predicates(a, b, instruction.mnemonic());

        let zf = self.builder.ins().bor(eq, unord);
        let cf = self.builder.ins().bor(lt, unord);
        self.set_flag(X86Flag::Zero, zf)?;
        self.set_flag(X86Flag::Parity, unord)?;
        self.set_flag(X86Flag::Carry, cf)?;
        let zero = self.builder.ins().iconst(types::I8, 0);
        self.set_flag(X86Flag::Overflow, zero)?;
        self.set_flag(X86Flag::Sign, zero)?;
        self.set_flag(X86Flag::Auxiliary, zero)?;

        if pop {
            self.fpu_pop();
        }
        Ok(())
    }

    /// FTST - compare `ST(0)` with `+0.0`, setting the status-word codes.
    pub(super) fn handle_ftst(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let a = self.fpu_read_st(0);
        let zero_mant = self.builder.ins().iconst(types::I64, 0);
        let zero_se = self.builder.ins().iconst(types::I32, 0);
        let predicates = self.fpu_cmp_predicates(a, (zero_mant, zero_se), Mnemonic::Ftst);
        self.fpu_compare_cc(predicates);
        Ok(())
    }

    fn fpu_compare_cc(&mut self, (unord, eq, lt): (Value, Value, Value)) {
        let c3 = round::flag(&mut self.builder, eq, SW_C3);
        let c0 = round::flag(&mut self.builder, lt, SW_C0);
        let unordered = round::flag(&mut self.builder, unord, SW_C0 | SW_C2 | SW_C3);
        let cc = self.builder.ins().bor(c3, c0);
        let cc = self.builder.ins().bor(cc, unordered);
        self.fpu_store_cc(cc);
    }

    /// FXAM examines even an empty slot without generating a stack fault.
    pub(super) fn handle_fxam(&mut self, _: &Instruction) -> crate::Result<()> {
        let top = self.fpu_load_top();
        let (m, se) = self.fpu_read_phys(top);
        let occupied = self.fpu_occupied(top);
        let b = &mut self.builder;
        let exp = b.ins().band_imm_u(se, 0x7fff);
        let low = b.ins().icmp_imm_s(IntCC::Equal, exp, 0);
        let high = b.ins().icmp_imm_s(IntCC::Equal, exp, 0x7fff);
        let nz = b.ins().icmp_imm_s(IntCC::NotEqual, m, 0);
        let sub = round::flag(b, nz, SW_C2);
        let low_code = b.ins().bor_imm_u(sub, SW_C3);
        let inf = b.ins().icmp_imm_s(IntCC::Equal, m, F80_INT_BIT);
        let inf_bit = round::flag(b, inf, SW_C2);
        let high_code = b.ins().bor_imm_u(inf_bit, SW_C0);
        let normal = b.ins().iconst(types::I32, SW_C2);
        let code = b.ins().select(high, high_code, normal);
        let code = b.ins().select(low, low_code, code);
        let bad = softfloat::unsupported(b, m, se);
        let unsupported = b.ins().iconst(types::I32, 0);
        let code = b.ins().select(bad, unsupported, code);
        let empty = b.ins().iconst(types::I32, SW_C3 | SW_C0);
        let code = b.ins().select(occupied, code, empty);
        let neg = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThan, se, 0x7fff);
        let c1 = round::flag(b, neg, SW_C1);
        let cc = b.ins().bor(code, c1);
        self.fpu_store_cc(cc);
        Ok(())
    }

    /// Merge condition-code bits `cc` (`I32`, in status-word positions) into the stored status word.
    fn fpu_store_cc(&mut self, cc: Value) {
        self.fpu_merge_status(SW_CC_MASK, cc);
    }

    fn fpu_merge_status(&mut self, mask: i64, cc: Value) {
        let ctx = self.fpu_ctx_ptr();
        let off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, off);
        let sw = self.builder.ins().uextend(types::I32, sw);
        let cleared = self.builder.ins().band_imm_u(sw, !mask);
        let merged = self.builder.ins().bor(cleared, cc);
        let merged16 = self.builder.ins().ireduce(types::I16, merged);
        self.ctx_store(merged16, ctx, off);
    }

    /// FCMOVcc - copy `ST(i)` into `ST(0)` when `cond` (`I8`) is nonzero.
    fn handle_fcmov_cond(&mut self, instruction: &Instruction, cond: Value) -> crate::Result<()> {
        self.fpu_clear_c1();
        let op_index = instruction.op_count().saturating_sub(1);
        let i = self.fpu_st_index(instruction, op_index)?;
        let (cur_mant, cur_se) = self.fpu_read_st(0);
        let (new_mant, new_se) = self.fpu_read_st(i);
        let sel_mant = self.builder.ins().select(cond, new_mant, cur_mant);
        let sel_se = self.builder.ins().select(cond, new_se, cur_se);
        self.fpu_write_st_raw(0, sel_mant, sel_se);
        Ok(())
    }

    fn fpu_flag(&mut self, flag: X86Flag) -> Value {
        self.get_flag(flag)
    }

    /// FCMOVB - move if CF=1 (below).
    pub(super) fn handle_fcmovb(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let cf = self.fpu_flag(X86Flag::Carry);
        self.handle_fcmov_cond(instruction, cf)
    }

    /// FCMOVNB - move if CF=0 (not below).
    pub(super) fn handle_fcmovnb(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let cf = self.fpu_flag(X86Flag::Carry);
        let cond = self.builder.ins().icmp_imm_s(IntCC::Equal, cf, 0);
        self.handle_fcmov_cond(instruction, cond)
    }

    /// FCMOVE - move if ZF=1 (equal).
    pub(super) fn handle_fcmove(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let zf = self.fpu_flag(X86Flag::Zero);
        self.handle_fcmov_cond(instruction, zf)
    }

    /// FCMOVNE - move if ZF=0 (not equal).
    pub(super) fn handle_fcmovne(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let zf = self.fpu_flag(X86Flag::Zero);
        let cond = self.builder.ins().icmp_imm_s(IntCC::Equal, zf, 0);
        self.handle_fcmov_cond(instruction, cond)
    }

    /// FCMOVBE - move if CF=1 or ZF=1 (below or equal).
    pub(super) fn handle_fcmovbe(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let cf = self.fpu_flag(X86Flag::Carry);
        let zf = self.fpu_flag(X86Flag::Zero);
        let cond = self.builder.ins().bor(cf, zf);
        self.handle_fcmov_cond(instruction, cond)
    }

    /// FCMOVNBE - move if CF=0 and ZF=0 (above).
    pub(super) fn handle_fcmovnbe(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let cf = self.fpu_flag(X86Flag::Carry);
        let zf = self.fpu_flag(X86Flag::Zero);
        let cf_or_zf = self.builder.ins().bor(cf, zf);
        let cond = self.builder.ins().icmp_imm_s(IntCC::Equal, cf_or_zf, 0);
        self.handle_fcmov_cond(instruction, cond)
    }

    /// FCMOVU - move if PF=1 (unordered).
    pub(super) fn handle_fcmovu(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let pf = self.fpu_flag(X86Flag::Parity);
        self.handle_fcmov_cond(instruction, pf)
    }

    /// FCMOVNU - move if PF=0 (not unordered).
    pub(super) fn handle_fcmovnu(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let pf = self.fpu_flag(X86Flag::Parity);
        let cond = self.builder.ins().icmp_imm_s(IntCC::Equal, pf, 0);
        self.handle_fcmov_cond(instruction, cond)
    }

    /// FNSTSW - store the status word (with the live `TOP` field) to `AX` or a
    /// 16-bit memory operand.
    pub(super) fn handle_fnstsw(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let sw16 = self.fpu_status_word();

        match self.operand_kind(instruction, 0) {
            OpKind::Register => {
                let reg = self.operand_register(instruction, 0);
                self.set_reg_val(reg, sw16)?;
            }
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, 0)?;
                self.builder.ins().store(self.guest_flags, sw16, ptr, 0);
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("fnstsw-{:?}", other),
                });
            }
        }
        Ok(())
    }

    /// FNSTCW - store the control word to a 16-bit memory operand.
    pub(super) fn handle_fnstcw(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let ctx = self.fpu_ctx_ptr();
        let cw_off = std::mem::offset_of!(RegisterContext, fpu_cw) as i32;
        let cw = self.ctx_load(types::I16, ctx, cw_off);
        let ptr = self.get_mem_ptr(instruction, 0)?;
        self.builder.ins().store(self.guest_flags, cw, ptr, 0);
        Ok(())
    }

    /// FLDCW - load the control word from a 16-bit memory operand.
    pub(super) fn handle_fldcw(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let ptr = self.get_mem_ptr(instruction, 0)?;
        let cw = self
            .builder
            .ins()
            .load(types::I16, self.guest_flags, ptr, 0);
        let ctx = self.fpu_ctx_ptr();
        let cw_off = std::mem::offset_of!(RegisterContext, fpu_cw) as i32;
        self.ctx_store(cw, ctx, cw_off);
        Ok(())
    }

    /// FINCSTP - increment `TOP` without touching the data registers.
    pub(super) fn handle_fincstp(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        self.fpu_slots().rotate_left(1);
        self.fpu_clear_c1();
        let top = self.fpu_load_top();
        let inc = self.builder.ins().iadd_imm_s(top, 1);
        let new_top = self.builder.ins().band_imm_u(inc, 7);
        self.fpu_store_top(new_top);
        Ok(())
    }

    /// FDECSTP - decrement `TOP` without touching the data registers.
    pub(super) fn handle_fdecstp(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        self.fpu_slots().rotate_right(1);
        self.fpu_clear_c1();
        let top = self.fpu_load_top();
        let dec = self.builder.ins().iadd_imm_s(top, -1);
        let new_top = self.builder.ins().band_imm_u(dec, 7);
        self.fpu_store_top(new_top);
        Ok(())
    }

    /// FFREE - mark `ST(i)` empty in the tag word without changing `TOP` or the data.
    pub(super) fn handle_ffree(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let i = self.fpu_st_index(instruction, 0)?;
        let top = self.fpu_load_top();
        let raw = self.builder.ins().iadd_imm_s(top, i as i64);
        let phys = self.builder.ins().band_imm_u(raw, 7);
        self.fpu_slots()[i as usize] = Slot::Empty;
        self.fpu_set_tag_phys(phys, false);
        Ok(())
    }

    /// FFREEP - `FFREE ST(i)`, then pop.
    pub(super) fn handle_ffreep(&mut self, instruction: &Instruction) -> crate::Result<()> {
        self.handle_ffree(instruction)?;
        self.fpu_pop();
        Ok(())
    }

    /// FSTPNCE - `FSTP ST(i)` without the stack fault: an empty `ST(0)` is popped and `ST(i)` left alone.
    pub(super) fn handle_fstpnce(&mut self, instruction: &Instruction) -> crate::Result<()> {
        self.fpu_clear_c1();
        let i = self.fpu_st_index(instruction, 0)?;
        let source = self.fpu_phys_index(0);
        let target = self.fpu_phys_index(i);
        let occupied = self.fpu_occupied(source);
        let (m, se) = self.fpu_read_phys(source);
        let (old_m, old_se) = self.fpu_read_phys(target);
        let m = self.builder.ins().select(occupied, m, old_m);
        let se = self.builder.ins().select(occupied, se, old_se);
        self.fpu_write_phys_raw(target, m, se);
        let tag = self.fpu_load_tag();
        let bit = self.builder.ins().uextend(types::I32, occupied);
        let bit = self.builder.ins().ishl(bit, target);
        let tag = self.builder.ins().bor(tag, bit);
        self.fpu_store_tag(tag);
        self.fpu_slots()[i as usize] = Slot::Unknown;
        self.fpu_pop();
        Ok(())
    }

    /// EMMS - mark every register empty in the tag word (MMX aliases the x87 stack); `TOP`, status and contents are unchanged.
    pub(super) fn handle_emms(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        self.fpu_slots().fill(Slot::Empty);
        let empty = self.builder.ins().iconst(types::I32, 0);
        self.fpu_store_tag(empty);
        Ok(())
    }

    /// FNOP / FWAIT - no effect: no unmasked exception is ever raised, which is also why the `9B`-prefixed
    /// `FSTENV`/`FCLEX`/`FINIT` spellings work (iced decodes them as `WAIT` + the `FN` form).
    /// `FNENI`, `FNDISI` and `FNSETPM` only did anything on the 8087 and 80287.
    pub(super) fn handle_fpu_nop(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        Ok(())
    }

    /// The 16-bit status word as software sees it: the stored condition-code
    /// bits with the live `TOP` (bits 13-11) merged in.
    fn fpu_status_word(&mut self) -> Value {
        let ctx = self.fpu_ctx_ptr();
        let sw_off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, sw_off);
        let sw = self.builder.ins().uextend(types::I32, sw);
        let sw = self.builder.ins().band_imm_u(sw, !0x3800);
        let top = self.fpu_load_top();
        let top = self.builder.ins().band_imm_u(top, 7);
        let top_field = self.builder.ins().ishl_imm_u(top, 11);
        let sw = self.builder.ins().bor(sw, top_field);
        self.builder.ins().ireduce(types::I16, sw)
    }

    /// Expand the abridged tag word ([`RegisterContext::fpu_tag`]) into the architectural 16-bit form `FNSTENV`/`FNSAVE` write:
    /// two bits per register, `00` valid, `01` zero, `10` special, `11` empty.
    /// Non-empty classes are recomputed from the contents: exponent 0 with zero significand is zero; exponent `0x7FFF`,
    /// exponent 0 with nonzero significand, or a clear integer bit is special; anything else is valid.
    fn fpu_expand_tag_word(&mut self) -> Value {
        let abridged = self.fpu_load_tag();
        let ctx = self.fpu_ctx_ptr();
        let x87 = self.x87_flags();
        let fpr_off = std::mem::offset_of!(RegisterContext, fpr) as i32;

        let mut word = self.builder.ins().iconst(types::I32, 0);
        for i in 0..8i32 {
            let slot = fpr_off + i * 16;
            let mant = self.builder.ins().load(types::I64, x87, ctx, slot);
            let se = self.builder.ins().load(types::I16, x87, ctx, slot + 8);
            let se = self.builder.ins().uextend(types::I32, se);
            let exp = self.builder.ins().band_imm_u(se, 0x7FFF);

            let exp_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, exp, 0);
            let exp_nonzero = self.builder.ins().icmp_imm_s(IntCC::NotEqual, exp, 0);
            let exp_finite = self.builder.ins().icmp_imm_s(IntCC::NotEqual, exp, 0x7FFF);
            let mant_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, mant, 0);
            let integer_bit = self.builder.ins().ushr_imm_u(mant, 63);
            let integer_bit_set = self.builder.ins().icmp_imm_s(IntCC::Equal, integer_bit, 1);

            // zero: exponent 0 and significand 0.
            let is_zero = self.builder.ins().band(exp_zero, mant_zero);
            // valid: a finite normal with the integer bit set.
            let exp_normal = self.builder.ins().band(exp_finite, exp_nonzero);
            let is_valid = self.builder.ins().band(exp_normal, integer_bit_set);

            // 11 empty, else 01 zero, else 00 valid, else 10 special.
            let special = self.builder.ins().iconst(types::I32, 0b10);
            let valid = self.builder.ins().iconst(types::I32, 0b00);
            let zero = self.builder.ins().iconst(types::I32, 0b01);
            let empty = self.builder.ins().iconst(types::I32, 0b11);
            let tag = self.builder.ins().select(is_valid, valid, special);
            let tag = self.builder.ins().select(is_zero, zero, tag);

            let live = self.builder.ins().ushr_imm_u(abridged, i as i64);
            let live = self.builder.ins().band_imm_u(live, 1);
            let live = self.builder.ins().icmp_imm_s(IntCC::Equal, live, 1);
            let tag = self.builder.ins().select(live, tag, empty);

            let placed = self.builder.ins().ishl_imm_u(tag, (i * 2) as i64);
            word = self.builder.ins().bor(word, placed);
        }
        word
    }

    /// Collapse an architectural 16-bit tag word to the abridged form: live iff the two-bit field is not `11`.
    /// Lossy as `FXSAVE` is; the other classes are recoverable from the contents.
    fn fpu_collapse_tag_word(&mut self, full: Value) -> Value {
        let mut abridged = self.builder.ins().iconst(types::I32, 0);
        for i in 0..8i64 {
            let field = self.builder.ins().ushr_imm_u(full, i * 2);
            let field = self.builder.ins().band_imm_u(field, 3);
            let live = self.builder.ins().icmp_imm_s(IntCC::NotEqual, field, 0b11);
            let live = self.builder.ins().uextend(types::I32, live);
            let placed = self.builder.ins().ishl_imm_u(live, i);
            abridged = self.builder.ins().bor(abridged, placed);
        }
        abridged
    }

    /// The x87 environment operand width: `m14byte` (16-bit operand size) or `m28byte` (the 64-bit-mode default).
    fn fpu_env_is_32bit(instruction: &Instruction, who: &str) -> crate::Result<bool> {
        match instruction.memory_size() {
            MemorySize::FpuEnv28 | MemorySize::FpuState108 => Ok(true),
            MemorySize::FpuEnv14 | MemorySize::FpuState94 => Ok(false),
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("{}-{:?}", who, other),
            }),
        }
    }

    /// FNSTENV m14/m28byte - store the x87 environment (control, status and tag words, pointers), then mask every FP exception.
    /// The stored control word is the pre-masking copy (`feholdexcept` relies on this).
    pub(super) fn handle_fnstenv(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let wide = Self::fpu_env_is_32bit(instruction, "fnstenv")?;
        let ptr = self.get_mem_ptr(instruction, 0)?;
        self.fpu_store_env(ptr, wide);

        // FNSTENV masks all six floating-point exceptions.
        let ctx = self.fpu_ctx_ptr();
        let cw_off = std::mem::offset_of!(RegisterContext, fpu_cw) as i32;
        let cw = self.ctx_load(types::I16, ctx, cw_off);
        let masked = self.builder.ins().bor_imm_u(cw, 0x3F);
        self.ctx_store(masked, ctx, cw_off);
        Ok(())
    }

    /// Store the environment without changing it.
    /// `FIP`, `FCS`, the opcode, `FDP` and `FDS` are stored as zero: the last instruction's address is not tracked.
    fn fpu_store_env(&mut self, ptr: Value, wide: bool) {
        let ctx = self.fpu_ctx_ptr();
        let cw_off = std::mem::offset_of!(RegisterContext, fpu_cw) as i32;
        let cw = self.ctx_load(types::I16, ctx, cw_off);
        let sw = self.fpu_status_word();
        let tw = self.fpu_expand_tag_word();
        let tw = self.builder.ins().ireduce(types::I16, tw);

        let stride = if wide { 4 } else { 2 };
        // Zero the area first so reserved halves and unmodelled pointer fields are defined.
        let zero64 = self.builder.ins().iconst(types::I64, 0);
        let zero32 = self.builder.ins().iconst(types::I32, 0);
        let zero16 = self.builder.ins().iconst(types::I16, 0);
        if wide {
            for off in [0, 8, 16] {
                self.builder.ins().store(self.guest_flags, zero64, ptr, off);
            }
            self.builder.ins().store(self.guest_flags, zero32, ptr, 24);
        } else {
            self.builder.ins().store(self.guest_flags, zero64, ptr, 0);
            self.builder.ins().store(self.guest_flags, zero32, ptr, 8);
            self.builder.ins().store(self.guest_flags, zero16, ptr, 12);
        }
        self.builder.ins().store(self.guest_flags, cw, ptr, 0);
        self.builder.ins().store(self.guest_flags, sw, ptr, stride);
        self.builder
            .ins()
            .store(self.guest_flags, tw, ptr, stride * 2);
    }

    /// FXSAVE m512byte - save the legacy x87 and SSE state image.
    /// Instruction and data pointers are not tracked by the register context, so those fields are zeroed.
    pub(super) fn handle_fxsave(&mut self, instruction: &Instruction) -> crate::Result<()> {
        match instruction.memory_size() {
            MemorySize::Fxsave_512Byte | MemorySize::Fxsave64_512Byte => {}
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("fxsave-{:?}", other),
                });
            }
        }
        let ptr = self.get_mem_ptr(instruction, 0)?;
        let ctx = self.fpu_ctx_ptr();
        let cw = self.ctx_load(
            types::I16,
            ctx,
            std::mem::offset_of!(RegisterContext, fpu_cw) as i32,
        );
        let sw = self.fpu_status_word();
        let tag = self.fpu_load_tag();
        self.builder.ins().store(self.guest_flags, cw, ptr, 0);
        self.builder.ins().store(self.guest_flags, sw, ptr, 2);
        self.builder.ins().store(self.guest_flags, tag, ptr, 4);
        // FOP and the instruction/data pointers/selectors are not represented in RegisterContext.
        let zero16 = self.builder.ins().iconst(types::I16, 0);
        let zero32 = self.builder.ins().iconst(types::I32, 0);
        let zero64 = self.builder.ins().iconst(types::I64, 0);
        self.builder.ins().store(self.guest_flags, zero16, ptr, 6);
        self.builder.ins().store(self.guest_flags, zero64, ptr, 8);
        self.builder.ins().store(self.guest_flags, zero64, ptr, 16);
        self.publish_fp_status();
        let mxcsr = self.ctx_load(
            types::I32,
            ctx,
            std::mem::offset_of!(RegisterContext, mxcsr) as i32,
        );
        self.builder.ins().store(self.guest_flags, mxcsr, ptr, 24);
        self.builder.ins().store(self.guest_flags, zero32, ptr, 28);

        for i in 0..8 {
            let phys = self.fpu_phys_index(i);
            let (mant, se) = self.fpu_read_phys(phys);
            let off = 32 + i as i32 * 16;
            self.builder.ins().store(self.guest_flags, mant, ptr, off);
            let se = self.builder.ins().ireduce(types::I16, se);
            self.builder.ins().store(self.guest_flags, se, ptr, off + 8);
            self.builder
                .ins()
                .store(self.guest_flags, zero32, ptr, off + 10);
            self.builder
                .ins()
                .store(self.guest_flags, zero16, ptr, off + 14);
        }
        for i in 0u8..16 {
            let lo = self.get_xmm_lo(i);
            let hi = self.get_xmm_hi(i);
            let off = 160 + i as i32 * 16;
            self.builder.ins().store(self.guest_flags, lo, ptr, off);
            self.builder.ins().store(self.guest_flags, hi, ptr, off + 8);
        }
        // Bytes [416, 464) are reserved and zeroed. Bytes [464, 512) are software-owned
        // (Intel SDM: FXSAVE/FXSAVE64 do not modify them) and are preserved.
        for off in (416..464).step_by(8) {
            self.builder.ins().store(self.guest_flags, zero64, ptr, off);
        }
        Ok(())
    }

    /// FLDENV m14/m28byte - reload the environment saved by `FNSTENV`.
    /// The control word is verbatim, the tag word collapsed, `TOP` restored from status bits 13-11; pointer/opcode fields are ignored.
    /// Data registers are untouched (`FRSTOR` restores those).
    pub(super) fn handle_fldenv(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let wide = Self::fpu_env_is_32bit(instruction, "fldenv")?;
        let ptr = self.get_mem_ptr(instruction, 0)?;
        self.fpu_load_env(ptr, wide);
        Ok(())
    }

    fn fpu_load_env(&mut self, ptr: Value, wide: bool) {
        let stride = if wide { 4 } else { 2 };

        let cw = self
            .builder
            .ins()
            .load(types::I16, self.guest_flags, ptr, 0);
        let sw = self
            .builder
            .ins()
            .load(types::I16, self.guest_flags, ptr, stride);
        let tw = self
            .builder
            .ins()
            .load(types::I16, self.guest_flags, ptr, stride * 2);
        self.fpu_restore_control(cw, sw);
        let tw32 = self.builder.ins().uextend(types::I32, tw);
        let abridged = self.fpu_collapse_tag_word(tw32);
        self.fpu_store_tag(abridged);
    }

    /// Replace the control word, status word and `TOP`, forgetting the forwarded stack values.
    fn fpu_restore_control(&mut self, cw: Value, sw: Value) {
        self.state.x87 = Default::default();
        let ctx = self.fpu_ctx_ptr();
        let cw_off = std::mem::offset_of!(RegisterContext, fpu_cw) as i32;
        let sw_off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        self.ctx_store(cw, ctx, cw_off);
        self.ctx_store(sw, ctx, sw_off);

        let sw32 = self.builder.ins().uextend(types::I32, sw);
        let top = self.builder.ins().ushr_imm_u(sw32, 11);
        let top = self.builder.ins().band_imm_u(top, 7);
        self.fpu_store_top(top);
    }

    /// FNCLEX - clear the exception flags (bits 7-0) and busy bit (15) of the status word; condition codes and `TOP` survive.
    pub(super) fn handle_fnclex(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        let ctx = self.fpu_ctx_ptr();
        let sw_off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let sw = self.ctx_load(types::I16, ctx, sw_off);
        let cleared = self.builder.ins().band_imm_u(sw, !0x80FF);
        self.ctx_store(cleared, ctx, sw_off);
        Ok(())
    }

    /// FNINIT - reset the FPU: control word to [`X87_CW_RESET`], status word (and `TOP`) to zero, every register tagged empty; data is kept.
    pub(super) fn handle_fninit(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        self.fpu_slots().fill(Slot::Empty);
        let ctx = self.fpu_ctx_ptr();
        let cw = self.builder.ins().iconst(types::I16, X87_CW_RESET as i64);
        let zero = self.builder.ins().iconst(types::I16, 0);
        let cw_off = std::mem::offset_of!(RegisterContext, fpu_cw) as i32;
        let sw_off = std::mem::offset_of!(RegisterContext, fpu_sw) as i32;
        let top_off = std::mem::offset_of!(RegisterContext, fpu_top) as i32;
        let tag_off = std::mem::offset_of!(RegisterContext, fpu_tag) as i32;
        self.ctx_store(cw, ctx, cw_off);
        self.ctx_store(zero, ctx, sw_off);
        self.ctx_store(zero, ctx, top_off);
        self.ctx_store(zero, ctx, tag_off);
        Ok(())
    }
}
