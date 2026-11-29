//! SSE / SSE2 / XMM instruction semantics.
//!
//! XMM is two `I64` SSA variables (scalar, default, AOT-portable) or one native `I64X2`
//! ([`crate::lifter::LifterConfig::use_vector_xmm`]). The scalar expansion is the semantic authority;
//! vector mode takes fast paths from [`sse_vec`](super::sse_vec). Lane access: [`crate::lifter::Lifter::get_xmm_lo`]/`get_xmm_hi`.

use crate::MicroliftError;
use crate::arch::x86_64::context::{MXCSR_MASK, RegisterContext};
use crate::arch::x86_64::semantics::helpers::xmm_register_index;
use crate::arch::x86_64::semantics::sse_vec::{B, PackedFpOp};
use crate::core::GeneratedNan;
use crate::lifter::{Lifter, X86Flag};
use cranelift::codegen::ir::immediates::{Ieee32, Ieee64};
use cranelift::prelude::*;
use iced_x86::{Instruction, Mnemonic, OpKind};

/// x86's single-precision *floating indefinite*: the sign-set QNaN generated for invalid operations (aarch64's default NaN is positive).
pub(super) const F32_INDEFINITE: Ieee32 = Ieee32::with_bits(0xFFC0_0000);

/// The double-precision [`F32_INDEFINITE`].
pub(super) const F64_INDEFINITE: Ieee64 = Ieee64::with_bits(0xFFF8_0000_0000_0000);

/// Square root of one `F32` or `F64` with x86's NaN behaviour.
/// A negative operand generates the floating indefinite (see [`F32_INDEFINITE`]); only strict `x < 0` is patched
/// (`-0.0` stays `-0.0`, NaN operands propagate). [`GeneratedNan::HostDefault`] skips the patch. A free function so it can be a lane `op` closure.
pub(super) fn fp_sqrt_x86(nan: GeneratedNan, b: &mut FunctionBuilder, x: Value) -> Value {
    let r = b.ins().sqrt(x);
    if nan == GeneratedNan::HostDefault {
        return r;
    }
    let (zero, indefinite) = if b.func.dfg.value_type(x) == types::F32 {
        (b.ins().f32const(0.0f32), b.ins().f32const(F32_INDEFINITE))
    } else {
        (b.ins().f64const(0.0f64), b.ins().f64const(F64_INDEFINITE))
    };
    let negative = b.ins().fcmp(FloatCC::LessThan, x, zero);
    b.ins().select(negative, indefinite, r)
}

/// One guest operation, including the intermediate operations in reductions.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum FpOp { Add, Sub, Mul, Div }

/// Comparisons of an exact product or quotient with the nearest result and
/// with the unbounded-exponent overflow and tininess limits.
struct MulDivBounds {
    large: Value,
    small: Value,
    beyond: Value,
    near_tiny: Value,
    away_tiny: Value,
    toward_tiny: Value,
}

/// Replace each subnormal with a zero carrying its sign bit.
pub(super) fn flush_subnormal(b: &mut FunctionBuilder, value: Value) -> Value {
    let ty = b.func.dfg.value_type(value);
    let min = if ty.lane_type() == types::F32 {
        b.ins().f32const(f32::MIN_POSITIVE)
    } else {
        b.ins().f64const(f64::MIN_POSITIVE)
    };
    let min = if ty.is_vector() { b.ins().splat(ty, min) } else { min };
    let mag = b.ins().fabs(value);
    let tiny = b.ins().fcmp(FloatCC::LessThan, mag, min);
    // The sign bit is the only bit that differs between x and abs(x).
    let signed_zero = b.ins().bxor(value, mag);
    if ty.is_vector() {
        let mask = b.ins().bitcast(ty, MemFlagsData::new(), tiny);
        b.ins().bitselect(mask, signed_zero, value)
    } else {
        b.ins().select(tiny, signed_zero, value)
    }
}

/// Apply guest DAZ to a scalar or all lanes of a packed floating operand.
pub(super) fn fp_input(b: &mut FunctionBuilder, daz: Value, x: Value) -> Value {
    let flushed = flush_subnormal(b, x);
    b.ins().select(daz, flushed, x)
}

/// The rounding a `ROUND*` instruction's `imm8` selects.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum RoundMode {
    /// Ties to even - the IEEE default, and x86's reset MXCSR mode.
    Nearest,
    /// Toward negative infinity.
    Floor,
    /// Toward positive infinity.
    Ceil,
    /// Toward zero.
    Trunc,
    Mxcsr(Value),
}

/// Apply `mode` to one float value; a free function like [`fp_sqrt_x86`].
pub(super) fn apply_round(b: &mut FunctionBuilder, mode: RoundMode, x: Value) -> Value {
    match mode {
        RoundMode::Nearest => b.ins().nearest(x),
        RoundMode::Floor => b.ins().floor(x),
        RoundMode::Ceil => b.ins().ceil(x),
        RoundMode::Trunc => b.ins().trunc(x),
        RoundMode::Mxcsr(rc) => {
            let nearest = b.ins().nearest(x);
            let floor = b.ins().floor(x);
            let ceil = b.ins().ceil(x);
            let trunc = b.ins().trunc(x);
            let low = b.ins().band_imm_u(rc, 1);
            let odd = b.ins().icmp_imm_s(IntCC::NotEqual, low, 0);
            let upper = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, rc, 2);
            let lower_pair = b.ins().select(odd, floor, nearest);
            let upper_pair = b.ins().select(odd, trunc, ceil);
            b.ins().select(upper, upper_pair, lower_pair)
        }
    }
}

/// Lane width of a packed-integer SSE operation - the `b`/`w`/`d`/`q` suffix
/// of mnemonics like `PADDB` / `PADDW` / `PADDD` / `PADDQ`.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum PackedWidth {
    Byte,
    Word,
    Dword,
    Qword,
}

impl PackedWidth {
    pub(super) fn bits(self) -> u32 {
        match self {
            PackedWidth::Byte => 8,
            PackedWidth::Word => 16,
            PackedWidth::Dword => 32,
            PackedWidth::Qword => 64,
        }
    }

    pub(super) fn vector_type(self) -> Type {
        match self {
            PackedWidth::Byte => types::I8X16,
            PackedWidth::Word => types::I16X8,
            PackedWidth::Dword => types::I32X4,
            PackedWidth::Qword => types::I64X2,
        }
    }

    /// A 64-bit mask with the MSB of every lane set (`0x8080..` for bytes); the SWAR add/sub carry barrier.
    fn lane_sign_mask(self) -> i64 {
        let bits = self.bits();
        let mut mask = 0u64;
        let mut shift = 0;
        while shift < 64 {
            mask |= 1u64 << (shift + bits - 1);
            shift += bits;
        }
        mask as i64
    }

    fn lane_mask(self) -> i64 {
        match self.bits() {
            64 => -1,
            bits => ((1u64 << bits) - 1) as i64,
        }
    }
}

/// Which packed-integer shift a `PSRL*` / `PSLL*` / `PSRA*` form performs.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum PackedShiftOp {
    /// `PSRLW`/`PSRLD`/`PSRLQ` - per-lane logical (zero-filling) right shift.
    Srl,
    /// `PSLLW`/`PSLLD`/`PSLLQ` - per-lane left shift.
    Sll,
    /// `PSRAW`/`PSRAD` - per-lane arithmetic (sign-filling) right shift.
    Sra,
}

impl PackedShiftOp {
    /// True for the two zero-filling shifts, which produce all-zero lanes for
    /// an out-of-range count (`PSRA*` saturates to the sign instead).
    fn zeroes_on_overshift(self) -> bool {
        self != PackedShiftOp::Sra
    }

    fn mnemonic(self, width: PackedWidth) -> &'static str {
        match (self, width) {
            (PackedShiftOp::Srl, PackedWidth::Word) => "psrlw",
            (PackedShiftOp::Srl, PackedWidth::Dword) => "psrld",
            (PackedShiftOp::Srl, PackedWidth::Qword) => "psrlq",
            (PackedShiftOp::Sll, PackedWidth::Word) => "psllw",
            (PackedShiftOp::Sll, PackedWidth::Dword) => "pslld",
            (PackedShiftOp::Sll, PackedWidth::Qword) => "psllq",
            (PackedShiftOp::Sra, PackedWidth::Word) => "psraw",
            (PackedShiftOp::Sra, PackedWidth::Dword) => "psrad",
            (PackedShiftOp::Sra, PackedWidth::Qword) => "psraq",
            (_, PackedWidth::Byte) => "packed-byte-shift",
        }
    }
}

/// The shift count of a packed shift: a decoded `imm8`, or a value read from
/// the low 64 bits of an `xmm/m128` source operand.
#[derive(Copy, Clone)]
enum ShiftCount {
    Imm(u64),
    Dynamic(Value),
}

/// Broadcast the lane mask `m` (confined to the lowest lane) to every lane of
/// a 64-bit pack with `bits`-wide lanes.
fn replicate_lane_mask(m: u64, bits: u32) -> u64 {
    let mut out = m;
    let mut shift = bits;
    while shift < 64 {
        out |= out << shift;
        shift *= 2;
    }
    out
}

/// Which packed-integer add/sub variant to emit.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum PackedIntOp {
    /// `PADDB`/`PADDW`/`PADDD`/`PADDQ` - wrapping per-lane add.
    Add,
    /// `PSUBB`/`PSUBW`/`PSUBD`/`PSUBQ` - wrapping per-lane subtract.
    Sub,
    /// `PADDSB`/`PADDSW` - add, saturating to the signed lane range.
    AddSatSigned,
    /// `PADDUSB`/`PADDUSW` - add, saturating to the unsigned lane range.
    AddSatUnsigned,
    /// `PSUBSB`/`PSUBSW` - subtract, saturating to the signed lane range.
    SubSatSigned,
    /// `PSUBUSB`/`PSUBUSW` - subtract, saturating to the unsigned lane range.
    SubSatUnsigned,
}

/// A lane-wise packed-integer op whose lanes are independent and fit a widened `I64` (compares, min/max, average, multiply);
/// one scalar expansion ([`Lifter::lanewise_64`]) and, mostly, a single native vector op in vector mode.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) enum PackedLaneOp {
    /// `PCMPEQB`/`PCMPEQW`/`PCMPEQD`/`PCMPEQQ` - lanes equal -> all-ones mask.
    CmpEq,
    /// `PCMPGTB`/`PCMPGTW`/`PCMPGTD`/`PCMPGTQ` - signed greater-than -> all-ones.
    CmpGt,
    /// `PMINUB`/`PMINUW` - unsigned per-lane minimum.
    MinU,
    /// `PMINSB`/`PMINSW`/`PMINSD` - signed per-lane minimum.
    MinS,
    /// `PMAXUB`/`PMAXUW` - unsigned per-lane maximum.
    MaxU,
    /// `PMAXSB`/`PMAXSW`/`PMAXSD` - signed per-lane maximum.
    MaxS,
    /// `PAVGB`/`PAVGW` - unsigned rounded average, `(a + b + 1) >> 1`.
    Avg,
    /// `PMULLW` - low half of the per-lane product.
    MulLow,
    /// `PMULHW` - high half of the signed per-lane product.
    MulHighS,
    /// `PMULHUW` - high half of the unsigned per-lane product.
    MulHighU,
}

impl PackedLaneOp {
    /// True when lanes are *sign*-extended as they widen to `I64`.
    fn is_signed(self) -> bool {
        matches!(
            self,
            PackedLaneOp::CmpGt | PackedLaneOp::MinS | PackedLaneOp::MaxS | PackedLaneOp::MulHighS
        )
    }

    /// True when Cranelift has a single native vector instruction for this op.
    fn has_vector_form(self) -> bool {
        true
    }
}

impl PackedIntOp {
    /// True for the two ops that interpret lanes as signed and clamp to
    /// `[-2^(n-1), 2^(n-1)-1]`.
    fn is_signed(self) -> bool {
        matches!(self, PackedIntOp::AddSatSigned | PackedIntOp::SubSatSigned)
    }

    fn is_subtract(self) -> bool {
        matches!(
            self,
            PackedIntOp::Sub | PackedIntOp::SubSatSigned | PackedIntOp::SubSatUnsigned
        )
    }
}

impl<'a> Lifter<'a> {
    pub(super) fn mxcsr_round_mode(&mut self) -> RoundMode {
        RoundMode::Mxcsr(self.mxcsr_rc())
    }

    fn mxcsr_value(&mut self) -> Value {
        let ctx = self.builder.use_var(self.state.context_ptr);
        self.ctx_load(types::I32, ctx, std::mem::offset_of!(RegisterContext, mxcsr) as i32)
    }

    pub(super) fn mxcsr_daz(&mut self) -> Value {
        let mxcsr = self.mxcsr_value();
        let bit = self.builder.ins().band_imm_u(mxcsr, 1 << 6);
        self.builder.ins().icmp_imm_s(IntCC::NotEqual, bit, 0)
    }

    pub(super) fn fp_operand(&mut self, x: Value) -> Value {
        let daz = self.mxcsr_daz();
        fp_input(&mut self.builder, daz, x)
    }

    pub(super) fn mxcsr_raise(&mut self, event: Value, bits: u32) {
        let event = if self.builder.func.dfg.value_type(event).is_vector() {
            self.builder.ins().vany_true(event)
        } else { event };
        let ctx = self.builder.use_var(self.state.context_ptr);
        let off = std::mem::offset_of!(RegisterContext, mxcsr) as i32;
        let old = self.ctx_load(types::I32, ctx, off);
        let raised = self.builder.ins().bor_imm_u(old, i64::from(bits));
        let value = self.builder.ins().select(event, raised, old);
        self.ctx_store(value, ctx, off);
    }

    fn mxcsr_rc(&mut self) -> Value {
        let mxcsr = self.mxcsr_value();
        let bits = self.builder.ins().ushr_imm_u(mxcsr, 13);
        self.builder.ins().band_imm_u(bits, 3)
    }

    fn round_mode(&mut self, imm: u8) -> RoundMode {
        if imm & 4 != 0 {
            return self.mxcsr_round_mode();
        }
        match imm & 3 {
            0 => RoundMode::Nearest,
            1 => RoundMode::Floor,
            2 => RoundMode::Ceil,
            _ => RoundMode::Trunc,
        }
    }

    /// Load a 128-bit XMM source as a `(lo, hi)` pair: XMM register, GPR (zero-extended into lo, hi = 0) or memory (two 8-byte loads).
    pub(super) fn read_xmm_src(
        &mut self,
        instruction: &Instruction,
        op_index: u32,
    ) -> crate::Result<(Value, Value)> {
        match self.operand_kind(instruction, op_index) {
            OpKind::Register => {
                let reg = self.operand_register(instruction, op_index);
                if let Some(idx) = xmm_register_index(reg) {
                    Ok((self.get_xmm_lo(idx), self.get_xmm_hi(idx)))
                } else {
                    let lo = self.get_reg_val(reg)?;
                    let hi = self.builder.ins().iconst(types::I64, 0);
                    Ok((lo, hi))
                }
            }
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, op_index)?;
                let lo = self
                    .builder
                    .ins()
                    .load(types::I64, self.guest_flags, ptr, 0);
                let hi = self
                    .builder
                    .ins()
                    .load(types::I64, self.guest_flags, ptr, 8);
                Ok((lo, hi))
            }
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("xmm-src-op{}-{:?}", op_index, other),
            }),
        }
    }

    /// Write a `(lo, hi)` pair to an XMM destination: XMM register, GPR (lo only) or memory (two 8-byte stores).
    fn write_xmm_dst(
        &mut self,
        instruction: &Instruction,
        op_index: u32,
        lo: Value,
        hi: Value,
    ) -> crate::Result<()> {
        match self.operand_kind(instruction, op_index) {
            OpKind::Register => {
                let reg = self.operand_register(instruction, op_index);
                if let Some(idx) = xmm_register_index(reg) {
                    self.set_xmm_lo(idx, lo);
                    self.set_xmm_hi(idx, hi);
                    Ok(())
                } else {
                    self.set_reg_val(reg, lo)
                }
            }
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, op_index)?;
                self.builder.ins().store(self.guest_flags, lo, ptr, 0);
                self.builder.ins().store(self.guest_flags, hi, ptr, 8);
                Ok(())
            }
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("xmm-dst-op{}-{:?}", op_index, other),
            }),
        }
    }

    /// Load a 128-bit XMM source as a native `I64X2`: XMM register, GPR (zero-extended into lane 0) or one unaligned 128-bit load.
    pub(super) fn read_xmm_src_vec(
        &mut self,
        instruction: &Instruction,
        op_index: u32,
    ) -> crate::Result<Value> {
        match self.operand_kind(instruction, op_index) {
            OpKind::Register => {
                let reg = self.operand_register(instruction, op_index);
                if let Some(idx) = xmm_register_index(reg) {
                    Ok(self.get_xmm_vec(idx))
                } else {
                    let lo = self.get_reg_val(reg)?;
                    let v = self.builder.ins().scalar_to_vector(types::I64X2, lo);
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    Ok(self.builder.ins().insertlane(v, zero, 1))
                }
            }
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, op_index)?;
                Ok(self
                    .builder
                    .ins()
                    .load(types::I64X2, self.guest_flags, ptr, 0))
            }
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("xmm-src-vec-op{}-{:?}", op_index, other),
            }),
        }
    }

    /// Write an `I64X2` to an XMM destination: XMM register, GPR (lane 0) or one unaligned 128-bit store.
    fn write_xmm_dst_vec(
        &mut self,
        instruction: &Instruction,
        op_index: u32,
        val: Value,
    ) -> crate::Result<()> {
        match self.operand_kind(instruction, op_index) {
            OpKind::Register => {
                let reg = self.operand_register(instruction, op_index);
                if let Some(idx) = xmm_register_index(reg) {
                    self.set_xmm_vec(idx, val);
                    Ok(())
                } else {
                    let lo = self.builder.ins().extractlane(val, 0);
                    self.set_reg_val(reg, lo)
                }
            }
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, op_index)?;
                self.builder.ins().store(self.guest_flags, val, ptr, 0);
                Ok(())
            }
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("xmm-dst-vec-op{}-{:?}", op_index, other),
            }),
        }
    }

    /// ENDBR64 / ENDBR32 - CET end-branch marker, a NOP for lifting purposes.
    pub(super) fn handle_endbr64(&mut self, _instruction: &Instruction) -> crate::Result<()> {
        Ok(())
    }

    /// MOVAPS / MOVAPD / MOVUPS / MOVUPD / MOVDQA / MOVDQU - 128-bit XMM move.
    pub(super) fn handle_movaps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.config.use_vector_xmm {
            let v = self.read_xmm_src_vec(instruction, 1)?;
            return self.write_xmm_dst_vec(instruction, 0, v);
        }
        let (lo, hi) = self.read_xmm_src(instruction, 1)?;
        self.write_xmm_dst(instruction, 0, lo, hi)
    }

    /// MOVQ (SSE2 form) - move 64 bits to/from an XMM register; an XMM destination zeroes the high 64 bits.
    pub(super) fn handle_movq_sse(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let zero = self.builder.ins().iconst(types::I64, 0);

        match self.operand_kind(instruction, 0) {
            OpKind::Register => {
                let dst_reg = self.operand_register(instruction, 0);
                if let Some(dst_idx) = xmm_register_index(dst_reg) {
                    let lo = match self.operand_kind(instruction, 1) {
                        OpKind::Register => {
                            let src = self.operand_register(instruction, 1);
                            if let Some(src_idx) = xmm_register_index(src) {
                                self.get_xmm_lo(src_idx)
                            } else {
                                self.get_reg_val(src)?
                            }
                        }
                        OpKind::Memory => {
                            let ptr = self.get_mem_ptr(instruction, 1)?;
                            self.builder
                                .ins()
                                .load(types::I64, self.guest_flags, ptr, 0)
                        }
                        other => {
                            return Err(MicroliftError::UnsupportedInstruction {
                                mnemonic: format!("movq-src-{:?}", other),
                            });
                        }
                    };
                    self.set_xmm_lo(dst_idx, lo);
                    self.set_xmm_hi(dst_idx, zero);
                } else {
                    let src_xmm = self.operand_register(instruction, 1);
                    let src_idx = xmm_register_index(src_xmm).ok_or_else(|| {
                        MicroliftError::UnsupportedInstruction {
                            mnemonic: "movq-r64-non-xmm-src".into(),
                        }
                    })?;
                    let lo = self.get_xmm_lo(src_idx);
                    self.set_reg_val(dst_reg, lo)?;
                }
            }
            OpKind::Memory => {
                let src_xmm = self.operand_register(instruction, 1);
                let src_idx = xmm_register_index(src_xmm).ok_or_else(|| {
                    MicroliftError::UnsupportedInstruction {
                        mnemonic: "movq-mem-non-xmm-src".into(),
                    }
                })?;
                let lo = self.get_xmm_lo(src_idx);
                let ptr = self.get_mem_ptr(instruction, 0)?;
                self.builder.ins().store(self.guest_flags, lo, ptr, 0);
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("movq-dst-{:?}", other),
                });
            }
        }
        Ok(())
    }

    /// XORPS / XORPD - bitwise XOR of two 128-bit XMM values.
    pub(super) fn handle_xorps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_reg = self.operand_register(instruction, 0);
        let dst_idx =
            xmm_register_index(dst_reg).ok_or_else(|| MicroliftError::UnsupportedInstruction {
                mnemonic: format!("xorps-dst-not-xmm-{:?}", dst_reg),
            })?;
        if Self::names_one_register_twice(instruction) {
            self.zero_xmm(dst_idx);
            return Ok(());
        }
        if self.config.use_vector_xmm {
            let dst = self.get_xmm_vec(dst_idx);
            let src = self.read_xmm_src_vec(instruction, 1)?;
            let res = self.builder.ins().bxor(dst, src);
            self.set_xmm_vec(dst_idx, res);
            return Ok(());
        }
        let (dst_lo, dst_hi) = (self.get_xmm_lo(dst_idx), self.get_xmm_hi(dst_idx));
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        let res_lo = self.builder.ins().bxor(dst_lo, src_lo);
        let res_hi = self.builder.ins().bxor(dst_hi, src_hi);
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// Zero XMM `idx` without reading it.
    pub(super) fn zero_xmm(&mut self, idx: u8) {
        if self.config.use_vector_xmm {
            let zero = self.vec_zero();
            self.set_xmm_vec(idx, zero);
        } else {
            let zero = self.builder.ins().iconst(types::I64, 0);
            self.set_xmm_lo(idx, zero);
            self.set_xmm_hi(idx, zero);
        }
    }

    /// PXOR - same bit-level semantics as XORPS.
    pub(super) fn handle_pxor(&mut self, instruction: &Instruction) -> crate::Result<()> {
        self.handle_xorps(instruction)
    }

    /// ANDPS / ANDPD / PAND - bitwise AND of two 128-bit XMM values.
    pub(super) fn handle_andps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_reg = self.operand_register(instruction, 0);
        let dst_idx =
            xmm_register_index(dst_reg).ok_or_else(|| MicroliftError::UnsupportedInstruction {
                mnemonic: format!("andps-dst-not-xmm-{:?}", dst_reg),
            })?;
        if self.config.use_vector_xmm {
            let dst = self.get_xmm_vec(dst_idx);
            let src = self.read_xmm_src_vec(instruction, 1)?;
            let res = self.builder.ins().band(dst, src);
            self.set_xmm_vec(dst_idx, res);
            return Ok(());
        }
        let (dst_lo, dst_hi) = (self.get_xmm_lo(dst_idx), self.get_xmm_hi(dst_idx));
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        let res_lo = self.builder.ins().band(dst_lo, src_lo);
        let res_hi = self.builder.ins().band(dst_hi, src_hi);
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// ORPS / ORPD / POR - bitwise OR of two 128-bit XMM values.
    pub(super) fn handle_orps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_reg = self.operand_register(instruction, 0);
        let dst_idx =
            xmm_register_index(dst_reg).ok_or_else(|| MicroliftError::UnsupportedInstruction {
                mnemonic: format!("orps-dst-not-xmm-{:?}", dst_reg),
            })?;
        if self.config.use_vector_xmm {
            let dst = self.get_xmm_vec(dst_idx);
            let src = self.read_xmm_src_vec(instruction, 1)?;
            let res = self.builder.ins().bor(dst, src);
            self.set_xmm_vec(dst_idx, res);
            return Ok(());
        }
        let (dst_lo, dst_hi) = (self.get_xmm_lo(dst_idx), self.get_xmm_hi(dst_idx));
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        let res_lo = self.builder.ins().bor(dst_lo, src_lo);
        let res_hi = self.builder.ins().bor(dst_hi, src_hi);
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// ANDNPS / ANDNPD / PANDN - bitwise AND-NOT: `result = ~dst & src`.
    pub(super) fn handle_andnps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_reg = self.operand_register(instruction, 0);
        let dst_idx =
            xmm_register_index(dst_reg).ok_or_else(|| MicroliftError::UnsupportedInstruction {
                mnemonic: format!("andnps-dst-not-xmm-{:?}", dst_reg),
            })?;
        if self.config.use_vector_xmm {
            let dst = self.get_xmm_vec(dst_idx);
            let src = self.read_xmm_src_vec(instruction, 1)?;
            let res = self.builder.ins().band_not(src, dst);
            self.set_xmm_vec(dst_idx, res);
            return Ok(());
        }
        let (dst_lo, dst_hi) = (self.get_xmm_lo(dst_idx), self.get_xmm_hi(dst_idx));
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        // band_not(a, b) = a & !b - so band_not(src, dst) = src & !dst = ~dst & src
        let res_lo = self.builder.ins().band_not(src_lo, dst_lo);
        let res_hi = self.builder.ins().band_not(src_hi, dst_hi);
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// MOVSS - move scalar single-precision float (low 32 bits of XMM).
    ///
    /// - `MOVSS xmm1, xmm2`: replace bits[31:0] of dst with bits[31:0] of src;
    ///   upper 96 bits of dst are preserved.
    /// - `MOVSS xmm, m32`: load 32 bits into lo; upper 96 bits zeroed.
    /// - `MOVSS m32, xmm`: store bits[31:0] of src lo to memory.
    pub(super) fn handle_movss(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_scalar_move_vec(instruction, "movss", types::F32X4)? {
            return Ok(());
        }
        match self.operand_kind(instruction, 0) {
            OpKind::Register => {
                let dst_reg = self.operand_register(instruction, 0);
                let dst_idx = xmm_register_index(dst_reg).ok_or_else(|| {
                    MicroliftError::UnsupportedInstruction {
                        mnemonic: "movss-dst-not-xmm".into(),
                    }
                })?;

                match self.operand_kind(instruction, 1) {
                    OpKind::Register => {
                        let src_reg = self.operand_register(instruction, 1);
                        let src_idx = xmm_register_index(src_reg).ok_or_else(|| {
                            MicroliftError::UnsupportedInstruction {
                                mnemonic: "movss-src-not-xmm".into(),
                            }
                        })?;
                        let src_lo = self.get_xmm_lo(src_idx);
                        let dst_lo = self.get_xmm_lo(dst_idx);
                        let mask = self.builder.ins().iconst(types::I64, !0xFFFF_FFFFi64);
                        let cleared = self.builder.ins().band(dst_lo, mask);
                        let src32 = self.builder.ins().band_imm_u(src_lo, 0xFFFF_FFFF);
                        let merged_lo = self.builder.ins().bor(cleared, src32);
                        self.set_xmm_lo(dst_idx, merged_lo);
                    }
                    OpKind::Memory => {
                        let ptr = self.get_mem_ptr(instruction, 1)?;
                        let val32 = self
                            .builder
                            .ins()
                            .load(types::I32, self.guest_flags, ptr, 0);
                        let lo = self.builder.ins().uextend(types::I64, val32);
                        let hi = self.builder.ins().iconst(types::I64, 0);
                        self.set_xmm_lo(dst_idx, lo);
                        self.set_xmm_hi(dst_idx, hi);
                    }
                    other => {
                        return Err(MicroliftError::UnsupportedInstruction {
                            mnemonic: format!("movss-src-{:?}", other),
                        });
                    }
                }
            }
            OpKind::Memory => {
                let src_reg = self.operand_register(instruction, 1);
                let src_idx = xmm_register_index(src_reg).ok_or_else(|| {
                    MicroliftError::UnsupportedInstruction {
                        mnemonic: "movss-mem-src-not-xmm".into(),
                    }
                })?;
                let lo = self.get_xmm_lo(src_idx);
                let val32 = self.builder.ins().ireduce(types::I32, lo);
                let ptr = self.get_mem_ptr(instruction, 0)?;
                self.builder.ins().store(self.guest_flags, val32, ptr, 0);
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("movss-dst-{:?}", other),
                });
            }
        }
        Ok(())
    }

    /// MOVD - move a 32-bit value between a GPR/memory operand and an XMM
    /// register's low dword.
    ///
    /// - `MOVD xmm, r/m32`: low 32 bits = src, upper 96 zeroed.
    /// - `MOVD r/m32, xmm`: dst = xmm[31:0].
    ///
    /// The 64-bit `r/m64` forms decode as `MOVQ` and are handled separately.
    pub(super) fn handle_movd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        match self.operand_kind(instruction, 0) {
            OpKind::Register => {
                let dst_reg = self.operand_register(instruction, 0);
                if let Some(dst_idx) = xmm_register_index(dst_reg) {
                    let val32 = match self.operand_kind(instruction, 1) {
                        OpKind::Register => {
                            let src = self.operand_register(instruction, 1);
                            self.get_reg_val(src)?
                        }
                        OpKind::Memory => {
                            let ptr = self.get_mem_ptr(instruction, 1)?;
                            self.builder
                                .ins()
                                .load(types::I32, self.guest_flags, ptr, 0)
                        }
                        other => {
                            return Err(MicroliftError::UnsupportedInstruction {
                                mnemonic: format!("movd-src-{:?}", other),
                            });
                        }
                    };
                    let lo = self.builder.ins().uextend(types::I64, val32);
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    self.set_xmm_lo(dst_idx, lo);
                    self.set_xmm_hi(dst_idx, zero);
                } else {
                    let src_idx = self.xmm_operand_index(instruction, 1, "movd")?;
                    let lo = self.get_xmm_lo(src_idx);
                    let val32 = self.builder.ins().ireduce(types::I32, lo);
                    self.set_reg_val(dst_reg, val32)?;
                }
            }
            OpKind::Memory => {
                let src_idx = self.xmm_operand_index(instruction, 1, "movd")?;
                let lo = self.get_xmm_lo(src_idx);
                let val32 = self.builder.ins().ireduce(types::I32, lo);
                let ptr = self.get_mem_ptr(instruction, 0)?;
                self.builder.ins().store(self.guest_flags, val32, ptr, 0);
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("movd-dst-{:?}", other),
                });
            }
        }
        Ok(())
    }

    /// MOVHPS / MOVHPD - move 64 bits to/from the high quadword of an XMM.
    ///
    /// - `MOVHPS xmm, m64`: high 64 bits = `[mem]`; low 64 bits preserved.
    /// - `MOVHPS m64, xmm`: store the high 64 bits of `xmm` to memory.
    pub(super) fn handle_movhps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        match self.operand_kind(instruction, 0) {
            OpKind::Register => {
                let dst_idx = self.xmm_operand_index(instruction, 0, "movhps")?;
                if self.operand_kind(instruction, 1) != OpKind::Memory {
                    return Err(MicroliftError::UnsupportedInstruction {
                        mnemonic: "movhps-reg-src (use movlhps)".into(),
                    });
                }
                let ptr = self.get_mem_ptr(instruction, 1)?;
                let hi = self
                    .builder
                    .ins()
                    .load(types::I64, self.guest_flags, ptr, 0);
                self.set_xmm_hi(dst_idx, hi);
            }
            OpKind::Memory => {
                let src_idx = self.xmm_operand_index(instruction, 1, "movhps")?;
                let hi = self.get_xmm_hi(src_idx);
                let ptr = self.get_mem_ptr(instruction, 0)?;
                self.builder.ins().store(self.guest_flags, hi, ptr, 0);
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("movhps-dst-{:?}", other),
                });
            }
        }
        Ok(())
    }

    /// MOVLPS / MOVLPD - move 64 bits to/from the low quadword of an XMM.
    ///
    /// - `MOVLPS xmm, m64`: low 64 bits = `[mem]`, high 64 preserved.
    /// - `MOVLPS m64, xmm`: store the low 64 bits of `xmm`.
    /// A merging load, unlike `MOVSD xmm, m64`; the register forms decode as `MOVHLPS`/`MOVLHPS`.
    pub(super) fn handle_movlps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        match self.operand_kind(instruction, 0) {
            OpKind::Register => {
                let dst_idx = self.xmm_operand_index(instruction, 0, "movlps")?;
                if self.operand_kind(instruction, 1) != OpKind::Memory {
                    return Err(MicroliftError::UnsupportedInstruction {
                        mnemonic: "movlps-reg-src (use movhlps)".into(),
                    });
                }
                let ptr = self.get_mem_ptr(instruction, 1)?;
                let lo = self
                    .builder
                    .ins()
                    .load(types::I64, self.guest_flags, ptr, 0);
                self.set_xmm_lo(dst_idx, lo);
            }
            OpKind::Memory => {
                let src_idx = self.xmm_operand_index(instruction, 1, "movlps")?;
                let lo = self.get_xmm_lo(src_idx);
                let ptr = self.get_mem_ptr(instruction, 0)?;
                self.builder.ins().store(self.guest_flags, lo, ptr, 0);
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("movlps-dst-{:?}", other),
                });
            }
        }
        Ok(())
    }

    /// MOVHLPS - `xmm1[63:0] = xmm2[127:64]`; the high half of `xmm1` is
    /// preserved. Register-to-register only (`0F 12` with a register operand).
    pub(super) fn handle_movhlps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "movhlps")?;
        let src_idx = self.xmm_operand_index(instruction, 1, "movhlps")?;
        let src_hi = self.get_xmm_hi(src_idx);
        self.set_xmm_lo(dst_idx, src_hi);
        Ok(())
    }

    /// MOVLHPS - `xmm1[127:64] = xmm2[63:0]`; the low half of `xmm1` is
    /// preserved. Register-to-register only (`0F 16` with a register operand).
    pub(super) fn handle_movlhps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "movlhps")?;
        let src_idx = self.xmm_operand_index(instruction, 1, "movlhps")?;
        let src_lo = self.get_xmm_lo(src_idx);
        self.set_xmm_hi(dst_idx, src_lo);
        Ok(())
    }

    /// MOVDDUP - `xmm1 = broadcast(src[63:0])`: the source's low quadword is
    /// written to both halves of the destination.
    pub(super) fn handle_movddup(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "movddup")?;
        let lo = match self.operand_kind(instruction, 1) {
            OpKind::Register => {
                let src_idx = self.xmm_operand_index(instruction, 1, "movddup")?;
                self.get_xmm_lo(src_idx)
            }
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, 1)?;
                self.builder
                    .ins()
                    .load(types::I64, self.guest_flags, ptr, 0)
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("movddup-src-{:?}", other),
                });
            }
        };
        self.set_xmm_lo(dst_idx, lo);
        self.set_xmm_hi(dst_idx, lo);
        Ok(())
    }

    /// PSRLW/PSRLD/PSRLQ, PSLLW/PSLLD/PSLLQ, PSRAW/PSRAD - packed per-lane shift by a scalar count.
    /// - `<op> xmm, imm8`: every lane shifts by the immediate.
    /// - `<op> xmm, xmm/m128`: the count is the low 64 bits of the source, so a huge count is out of range, not truncated.
    /// An out-of-range count (>= lane width) is not modulo: zero-filling shifts give zero, `PSRA*` gives the sign.
    pub(super) fn handle_packed_shift(
        &mut self,
        instruction: &Instruction,
        op: PackedShiftOp,
        width: PackedWidth,
    ) -> crate::Result<()> {
        let who = op.mnemonic(width);
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;
        let count = self.read_packed_shift_count(instruction, who)?;

        if self.config.use_vector_xmm {
            let dst = self.get_xmm_vec(dst_idx);
            let r = self.packed_shift_vec(dst, count, op, width);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let res_lo = self.packed_shift_64(dst_lo, count, op, width);
        let res_hi = self.packed_shift_64(dst_hi, count, op, width);
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// Read operand 1 of a packed shift as a shift count.
    fn read_packed_shift_count(
        &mut self,
        instruction: &Instruction,
        who: &str,
    ) -> crate::Result<ShiftCount> {
        match self.operand_kind(instruction, 1) {
            OpKind::Immediate8 => Ok(ShiftCount::Imm(instruction.immediate8() as u64)),
            OpKind::Register => {
                let src_idx = self.xmm_operand_index(instruction, 1, who)?;
                Ok(ShiftCount::Dynamic(self.get_xmm_lo(src_idx)))
            }
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, 1)?;
                let v = self
                    .builder
                    .ins()
                    .load(types::I64, self.guest_flags, ptr, 0);
                Ok(ShiftCount::Dynamic(v))
            }
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("{}-src-{:?}", who, other),
            }),
        }
    }

    /// Packed shift in vector mode via Cranelift's lane-wise shift; out-of-range counts are explicit
    /// (`PSRA*` clamps the count, zero-filling shifts mask the result).
    fn packed_shift_vec(
        &mut self,
        dst: Value,
        count: ShiftCount,
        op: PackedShiftOp,
        width: PackedWidth,
    ) -> Value {
        let ty = width.vector_type();
        let bits = width.bits() as u64;
        let a = self.vec_bitcast(dst, ty);

        let r = match count {
            ShiftCount::Imm(c) => {
                if op.zeroes_on_overshift() && c >= bits {
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    return self.builder.ins().splat(types::I64X2, zero);
                }
                let c = c.min(bits - 1) as i64;
                match op {
                    PackedShiftOp::Srl => self.builder.ins().ushr_imm_u(a, c),
                    PackedShiftOp::Sll => self.builder.ins().ishl_imm_u(a, c),
                    PackedShiftOp::Sra => self.builder.ins().sshr_imm_u(a, c),
                }
            }
            ShiftCount::Dynamic(cv) => {
                let limit = self.builder.ins().iconst(types::I64, bits as i64 - 1);
                let clamped = self.builder.ins().umin(cv, limit);
                match op {
                    PackedShiftOp::Sra => self.builder.ins().sshr(a, clamped),
                    _ => {
                        let shifted = if op == PackedShiftOp::Sll {
                            self.builder.ins().ishl(a, clamped)
                        } else {
                            self.builder.ins().ushr(a, clamped)
                        };
                        // Zero every lane for an out-of-range count; a splat of a scalar select keeps the mask off the vector critical path.
                        let too_big =
                            self.builder
                                .ins()
                                .icmp(IntCC::UnsignedGreaterThan, cv, limit);
                        let lane_ty = ty.lane_type();
                        let ones = self.builder.ins().iconst(lane_ty, -1);
                        let zero = self.builder.ins().iconst(lane_ty, 0);
                        let keep = self.builder.ins().select(too_big, zero, ones);
                        let keep_vec = self.builder.ins().splat(ty, keep);
                        self.builder.ins().band(shifted, keep_vec)
                    }
                }
            }
        };
        self.vec_bitcast(r, types::I64X2)
    }

    /// Packed shift of one 64-bit half of an XMM register (scalar mode).
    fn packed_shift_64(
        &mut self,
        a: Value,
        count: ShiftCount,
        op: PackedShiftOp,
        width: PackedWidth,
    ) -> Value {
        let bits = width.bits() as u64;

        if op == PackedShiftOp::Sra {
            // `sra(x, c) == srl(x ^ S, c) - srl(S, c)` with `S` the lane sign bit; `swar_sub` avoids cross-lane borrow.
            // A count >= bits saturates to the sign, i.e. a shift by bits - 1.
            let clamped = self.clamp_shift_count(count, bits - 1);
            let sign_imm = width.lane_sign_mask();
            let sign = self.builder.ins().iconst(types::I64, sign_imm);
            let flipped = self.builder.ins().bxor(a, sign);
            let shifted = self.packed_logical_shift_64(flipped, clamped, false, width);
            let sign_shifted = self.packed_logical_shift_64(sign, clamped, false, width);
            return self.swar_sub(shifted, sign_shifted, width);
        }

        let left = op == PackedShiftOp::Sll;
        match count {
            ShiftCount::Imm(c) if c >= bits => self.builder.ins().iconst(types::I64, 0),
            ShiftCount::Imm(_) => self.packed_logical_shift_64(a, count, left, width),
            ShiftCount::Dynamic(cv) => {
                let shifted = self.packed_logical_shift_64(a, count, left, width);
                let zero = self.builder.ins().iconst(types::I64, 0);
                let too_big =
                    self.builder
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedGreaterThan, cv, bits as i64 - 1);
                self.builder.ins().select(too_big, zero, shifted)
            }
        }
    }

    /// Clamp a shift count to at most `max`, so the shift stays in range.
    fn clamp_shift_count(&mut self, count: ShiftCount, max: u64) -> ShiftCount {
        match count {
            ShiftCount::Imm(c) => ShiftCount::Imm(c.min(max)),
            ShiftCount::Dynamic(cv) => {
                let limit = self.builder.ins().iconst(types::I64, max as i64);
                ShiftCount::Dynamic(self.builder.ins().umin(cv, limit))
            }
        }
    }

    /// Lane-wise logical shift of one 64-bit pack by an in-range count (`< lane width`); the raw shift is masked with
    /// the shifted lane mask replicated per lane (`PSRLD` by 4: `0x0FFF_FFFF_0FFF_FFFF`).
    fn packed_logical_shift_64(
        &mut self,
        a: Value,
        count: ShiftCount,
        left: bool,
        width: PackedWidth,
    ) -> Value {
        let bits = width.bits();
        let lane = width.lane_mask() as u64;

        match count {
            ShiftCount::Imm(c) => {
                let c = c as i64;
                let lane_keep = if left { (lane << c) & lane } else { lane >> c };
                let mask = replicate_lane_mask(lane_keep, bits) as i64;
                let shifted = if left {
                    self.builder.ins().ishl_imm_u(a, c)
                } else {
                    self.builder.ins().ushr_imm_u(a, c)
                };
                self.builder.ins().band_imm_u(shifted, mask)
            }
            ShiftCount::Dynamic(cv) => {
                // Build the mask at runtime: shift the lowest lane's mask, then double it up.
                let lane_const = self.builder.ins().iconst(types::I64, lane as i64);
                let mut mask = if left {
                    let s = self.builder.ins().ishl(lane_const, cv);
                    self.builder.ins().band_imm_u(s, lane as i64)
                } else {
                    self.builder.ins().ushr(lane_const, cv)
                };
                let mut shift = bits;
                while shift < 64 {
                    let up = self.builder.ins().ishl_imm_u(mask, shift as i64);
                    mask = self.builder.ins().bor(mask, up);
                    shift *= 2;
                }
                let shifted = if left {
                    self.builder.ins().ishl(a, cv)
                } else {
                    self.builder.ins().ushr(a, cv)
                };
                self.builder.ins().band(shifted, mask)
            }
        }
    }

    /// PSHUFD - shuffle the four 32-bit dwords of `xmm2/m128` into `xmm1`
    /// according to `imm8` (2 bits per destination dword select a source dword).
    pub(super) fn handle_pshufd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "pshufd")?;
        let imm = instruction.immediate8();

        if self.vec_mode() {
            // Every dword comes from the source, so the second shuffle operand is unused.
            let src = self.read_xmm_src_vec(instruction, 1)?;
            let mask = Self::lane_shuffle_mask(32, |j| u32::from((imm >> (2 * j)) & 0b11));
            let r = self.vec_shuffle(src, src, mask);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        // The four source dwords, each isolated into the low 32 bits of an I64.
        let dwords = [
            self.builder.ins().band_imm_u(src_lo, 0xFFFF_FFFF),
            self.builder.ins().ushr_imm_u(src_lo, 32),
            self.builder.ins().band_imm_u(src_hi, 0xFFFF_FFFF),
            self.builder.ins().ushr_imm_u(src_hi, 32),
        ];

        let pick = |j: u32| dwords[((imm >> (2 * j)) & 0b11) as usize];
        let (r0, r1, r2, r3) = (pick(0), pick(1), pick(2), pick(3));

        let r1_hi = self.builder.ins().ishl_imm_u(r1, 32);
        let res_lo = self.builder.ins().bor(r0, r1_hi);
        let r3_hi = self.builder.ins().ishl_imm_u(r3, 32);
        let res_hi = self.builder.ins().bor(r2, r3_hi);

        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// Resolve operand `op_index` to an XMM register index, or error with a mnemonic tag.
    pub(super) fn xmm_operand_index(
        &self,
        instruction: &Instruction,
        op_index: u32,
        who: &str,
    ) -> crate::Result<u8> {
        let reg = self.operand_register(instruction, op_index);
        xmm_register_index(reg).ok_or_else(|| MicroliftError::UnsupportedInstruction {
            mnemonic: format!("{}-op{}-not-xmm-{:?}", who, op_index, reg),
        })
    }

    /// MOVSD (SSE2 form) - move scalar double-precision float (low 64 bits of XMM).
    ///
    /// - `MOVSD xmm1, xmm2`: replace lo of dst with lo of src;
    ///   hi (high 64 bits) of dst is preserved.
    /// - `MOVSD xmm, m64`: load 64 bits into lo; hi zeroed.
    /// - `MOVSD m64, xmm`: store lo of src to memory.
    pub(super) fn handle_movsd_sse(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_scalar_move_vec(instruction, "movsd-sse", types::F64X2)? {
            return Ok(());
        }
        match self.operand_kind(instruction, 0) {
            OpKind::Register => {
                let dst_reg = self.operand_register(instruction, 0);
                let dst_idx = xmm_register_index(dst_reg).ok_or_else(|| {
                    MicroliftError::UnsupportedInstruction {
                        mnemonic: "movsd-sse-dst-not-xmm".into(),
                    }
                })?;

                match self.operand_kind(instruction, 1) {
                    OpKind::Register => {
                        let src_reg = self.operand_register(instruction, 1);
                        let src_idx = xmm_register_index(src_reg).ok_or_else(|| {
                            MicroliftError::UnsupportedInstruction {
                                mnemonic: "movsd-sse-src-not-xmm".into(),
                            }
                        })?;
                        let src_lo = self.get_xmm_lo(src_idx);
                        self.set_xmm_lo(dst_idx, src_lo);
                    }
                    OpKind::Memory => {
                        let ptr = self.get_mem_ptr(instruction, 1)?;
                        let lo = self
                            .builder
                            .ins()
                            .load(types::I64, self.guest_flags, ptr, 0);
                        let hi = self.builder.ins().iconst(types::I64, 0);
                        self.set_xmm_lo(dst_idx, lo);
                        self.set_xmm_hi(dst_idx, hi);
                    }
                    other => {
                        return Err(MicroliftError::UnsupportedInstruction {
                            mnemonic: format!("movsd-sse-src-{:?}", other),
                        });
                    }
                }
            }
            OpKind::Memory => {
                let src_reg = self.operand_register(instruction, 1);
                let src_idx = xmm_register_index(src_reg).ok_or_else(|| {
                    MicroliftError::UnsupportedInstruction {
                        mnemonic: "movsd-sse-mem-src-not-xmm".into(),
                    }
                })?;
                let lo = self.get_xmm_lo(src_idx);
                let ptr = self.get_mem_ptr(instruction, 0)?;
                self.builder.ins().store(self.guest_flags, lo, ptr, 0);
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("movsd-sse-dst-{:?}", other),
                });
            }
        }
        Ok(())
    }

    /// Read the low 64 bits (a scalar `f64`'s bits) of a source; unlike [`Self::read_xmm_src`], memory loads only 8 bytes.
    fn read_scalar_f64_bits(
        &mut self,
        instruction: &Instruction,
        op_index: u32,
    ) -> crate::Result<Value> {
        match self.operand_kind(instruction, op_index) {
            OpKind::Register => {
                let reg = self.operand_register(instruction, op_index);
                if let Some(idx) = xmm_register_index(reg) {
                    Ok(self.get_xmm_lo(idx))
                } else {
                    self.get_reg_val(reg)
                }
            }
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, op_index)?;
                Ok(self
                    .builder
                    .ins()
                    .load(types::I64, self.guest_flags, ptr, 0))
            }
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("scalar-f64-src-op{}-{:?}", op_index, other),
            }),
        }
    }

    /// Read the low 32 bits (a scalar `f32`'s bits, `I32`) of a source; memory loads only 4 bytes and register sources must be XMM.
    fn read_scalar_f32_bits(
        &mut self,
        instruction: &Instruction,
        op_index: u32,
        who: &str,
    ) -> crate::Result<Value> {
        match self.operand_kind(instruction, op_index) {
            OpKind::Register => {
                let idx = self.xmm_operand_index(instruction, op_index, who)?;
                let lo = self.get_xmm_lo(idx);
                Ok(self.builder.ins().ireduce(types::I32, lo))
            }
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, op_index)?;
                Ok(self
                    .builder
                    .ins()
                    .load(types::I32, self.guest_flags, ptr, 0))
            }
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("scalar-f32-src-op{}-{:?}", op_index, other),
            }),
        }
    }

    /// Replace bits[31:0] of XMM `idx` with `bits32`, preserving bits[127:32] (the scalar-single merge).
    fn merge_xmm_dword0(&mut self, idx: u8, bits32: Value) {
        let bits = self.builder.ins().uextend(types::I64, bits32);
        let dst_lo = self.get_xmm_lo(idx);
        let mask = self.builder.ins().iconst(types::I64, !0xFFFF_FFFFi64);
        let cleared = self.builder.ins().band(dst_lo, mask);
        let merged = self.builder.ins().bor(cleared, bits);
        self.set_xmm_lo(idx, merged);
    }

    /// The `PUNPCK{L,H}{BW,WD,DQ,QDQ}` family and its FP aliases `UNPCK{L,H}P{S,D}`.
    /// Interleaves `width`-wide lanes from the low (`PUNPCKL*`) or high (`PUNPCKH*`) half of each operand: result lane `2i` is
    /// the destination's, `2i+1` the source's; `PUNPCKLDQ` yields `[dst.d0, src.d0, dst.d1, src.d1]`.
    pub(super) fn handle_punpck(
        &mut self,
        instruction: &Instruction,
        who: &str,
        width: PackedWidth,
        high: bool,
    ) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;
        let lane_bits = width.bits();

        if self.vec_mode() {
            // Result lane `2i` is destination lane `off + i`, `2i+1` the source's; source lanes are numbered past the first operand's.
            let lanes = 128 / lane_bits;
            let off = if high { lanes / 2 } else { 0 };
            let dst = self.get_xmm_vec(dst_idx);
            let src = self.read_xmm_src_vec(instruction, 1)?;
            let mask = Self::lane_shuffle_mask(lane_bits, |j| {
                let lane = off + j / 2;
                if j % 2 == 0 { lane } else { lanes + lane }
            });
            let r = self.vec_shuffle(dst, src, mask);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        let (a, b) = if high {
            (self.get_xmm_hi(dst_idx), src_hi)
        } else {
            (self.get_xmm_lo(dst_idx), src_lo)
        };

        if lane_bits == 64 {
            // A single lane from each operand: no interleaving to do.
            self.set_xmm_lo(dst_idx, a);
            self.set_xmm_hi(dst_idx, b);
            return Ok(());
        }

        let n = 64 / lane_bits;
        let mut acc = [
            self.builder.ins().iconst(types::I64, 0),
            self.builder.ins().iconst(types::I64, 0),
        ];
        for i in 0..n {
            let shift = (i * lane_bits) as i64;
            let x = self.extract_lane(a, shift, lane_bits, false);
            let y = self.extract_lane(b, shift, lane_bits, false);
            for (val, out) in [(x, 2 * i), (y, 2 * i + 1)] {
                let half = (out / n) as usize;
                let pos = ((out % n) * lane_bits) as i64;
                let placed = if pos == 0 {
                    val
                } else {
                    self.builder.ins().ishl_imm_u(val, pos)
                };
                acc[half] = self.builder.ins().bor(acc[half], placed);
            }
        }

        self.set_xmm_lo(dst_idx, acc[0]);
        self.set_xmm_hi(dst_idx, acc[1]);
        Ok(())
    }

    /// Choose per lane for vector masks and normally for scalar predicates.
    fn fp_choose(&mut self, mask: Value, yes: Value, no: Value) -> Value {
        let ty = self.builder.func.dfg.value_type(yes);
        if ty.is_vector() {
            let mask = self.vec_bitcast(mask, ty);
            self.builder.ins().bitselect(mask, yes, no)
        } else { self.builder.ins().select(mask, yes, no) }
    }

    fn fp_constant(&mut self, ty: Type, value: f64) -> Value {
        let scalar = if ty.lane_type() == types::F32 {
            self.builder.ins().f32const(value as f32)
        } else { self.builder.ins().f64const(value) };
        if ty.is_vector() { self.builder.ins().splat(ty, scalar) } else { scalar }
    }

    /// Select one adjacent floating-point magnitude for directed rounding.
    fn fp_round_magnitude(&mut self, r: Value, large: Value, small: Value, rc: Value) -> Value {
        let ty = self.builder.func.dfg.value_type(r);
        let it = ty.as_int();
        let bits = self.builder.ins().bitcast(it, MemFlagsData::new(), r);
        let zero = self.lane_iconst(it, 0);
        let neg = self.builder.ins().icmp(IntCC::SignedLessThan, bits, zero);
        let one = self.lane_iconst(it, 1);
        let inc = self.builder.ins().iadd(bits, one);
        let dec = self.builder.ins().isub(bits, one);
        let larger = self.fp_choose(small, inc, bits);
        let smaller = self.fp_choose(large, dec, bits);
        let floor = self.fp_choose(neg, larger, smaller);
        let ceil = self.fp_choose(neg, smaller, larger);
        let down = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 1);
        let up = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 2);
        let trunc = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 3);
        let bits = self.builder.ins().select(down, floor, bits);
        let bits = self.builder.ins().select(up, ceil, bits);
        let bits = self.builder.ins().select(trunc, smaller, bits);
        self.builder.ins().bitcast(ty, MemFlagsData::new(), bits)
    }

    fn fp_sum(&mut self, op: FpOp, a: Value, b: Value, r: Value) -> Value {
        let ty = self.builder.func.dfg.value_type(r);
        let term = if op == FpOp::Sub { self.builder.ins().fneg(b) } else { b };
        let zero = self.fp_constant(ty, 0.0);
        // FastTwoSum recovers even a one-subnormal addend lost next to a large value.
        let abs_a = self.builder.ins().fabs(a);
        let abs_b = self.builder.ins().fabs(term);
        let order = self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, abs_a, abs_b);
        let hi = self.fp_choose(order, a, term);
        let lo = self.fp_choose(order, term, a);
        let difference = self.builder.ins().fsub(hi, r);
        let residual = self.builder.ins().fadd(difference, lo);
        let below = self.builder.ins().fcmp(FloatCC::GreaterThan, residual, zero);
        let above = self.builder.ins().fcmp(FloatCC::LessThan, residual, zero);
        let inexact = self.builder.ins().bor(above, below);
        self.mxcsr_raise(inexact, 0x20);
        let negative = self.builder.ins().fcmp(FloatCC::LessThan, r, zero);
        let large = self.fp_choose(negative, below, above);
        let small = self.fp_choose(negative, above, below);
        let rc = self.mxcsr_rc();
        let nearest = r;
        let r = self.fp_round_magnitude(r, large, small, rc);
        let inf = self.fp_constant(ty, f64::INFINITY);
        let abs = self.builder.ins().fabs(r);
        let grew_to_inf = self.builder.ins().fcmp(FloatCC::Equal, abs, inf);
        let nearest_abs = self.builder.ins().fabs(nearest);
        let nearest_inf = self.builder.ins().fcmp(FloatCC::Equal, nearest_abs, inf);
        // With a saturated finite result, overflow begins at the next exponent.
        // Near this boundary both halving the larger addend and subtracting it
        // from the limit are exact (Sterbenz's lemma).
        let limit = self.fp_constant(ty, if ty.lane_type() == types::F32 { 2f64.powi(127) } else { 2f64.powi(1023) });
        let half = self.fp_constant(ty, 0.5);
        let hi = self.builder.ins().fabs(hi);
        let lo = self.builder.ins().fabs(lo);
        let hi = self.builder.ins().fmul(hi, half);
        let lo = self.builder.ins().fmul(lo, half);
        let gap = self.builder.ins().fsub(limit, hi);
        let beyond = self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, lo, gap);
        let beyond = self.builder.ins().band(nearest_inf, beyond);
        let overflow = self.builder.ins().bor(grew_to_inf, beyond);
        let overflow = self.builder.ins().band(overflow, inexact);
        self.mxcsr_raise(overflow, 8);
        let is_zero = self.builder.ins().fcmp(FloatCC::Equal, r, zero);
        let xor = self.builder.ins().bxor(a, term);
        let opposite = self.builder.ins().bitcast(ty.as_int(), MemFlagsData::new(), xor);
        let izero = self.lane_iconst(ty.as_int(), 0);
        let opposite = self.builder.ins().icmp(IntCC::SignedLessThan, opposite, izero);
        let cancel = self.builder.ins().band(is_zero, opposite);
        let minus_zero = self.fp_constant(ty, -0.0);
        let floor = self.fp_choose(cancel, minus_zero, r);
        let down = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 1);
        self.builder.ins().select(down, floor, r)
    }

    /// Decompose |x| as mantissa * 2^(exponent - bias - fraction bits).
    /// Normalize subnormals so comparisons need at most 106 significand bits.
    fn fp_double_parts(&mut self, x: Value) -> (Value, Value) {
        let p = 52;
        let abs = self.builder.ins().fabs(x);
        let bits = self.builder.ins().bitcast(types::I64, MemFlagsData::new(), abs);
        let raw_exp = self.builder.ins().ushr_imm_u(bits, p);
        let sub = self.builder.ins().icmp_imm_s(IntCC::Equal, raw_exp, 0);
        let frac = self.builder.ins().band_imm_u(bits, (1i64 << p) - 1);
        let normal = self.builder.ins().bor_imm_u(frac, 1i64 << p);
        let lead = self.builder.ins().clz(frac);
        let shift = self.builder.ins().iadd_imm_s(lead, p - 63);
        let normalized = self.builder.ins().ishl(frac, shift);
        let mant = self.builder.ins().select(sub, normalized, normal);
        let one = self.builder.ins().iconst(types::I64, 1);
        let sub_exp = self.builder.ins().isub(one, shift);
        let exp = self.builder.ins().select(sub, sub_exp, raw_exp);
        (mant, exp)
    }

    fn fp_muldiv(&mut self, op: FpOp, a: Value, b: Value, r: Value) -> Value {
        let ty = self.builder.func.dfg.value_type(r);
        if !ty.is_vector() { return self.fp_muldiv_lane(op, a, b, r); }
        let mut packed = r;
        for lane in 0..ty.lane_count() as u8 {
            let a = self.builder.ins().extractlane(a, lane);
            let b = self.builder.ins().extractlane(b, lane);
            let x = self.builder.ins().extractlane(r, lane);
            let x = self.fp_muldiv_lane(op, a, b, x);
            packed = self.builder.ins().insertlane(packed, x, lane);
        }
        packed
    }

    // Binary64 represents every product of two binary32 values exactly, including
    // thresholds times a divisor. Compare num / den without a rounded division.
    fn fp_muldiv_single_bounds(&mut self, op: FpOp, a: Value, b: Value, r: Value) -> MulDivBounds {
        let magnitude = |s: &mut Self, x| {
            let abs = s.builder.ins().fabs(x);
            s.builder.ins().fpromote(types::F64, abs)
        };
        let a = magnitude(self, a);
        let b = magnitude(self, b);
        let rounded = magnitude(self, r);
        let num = if op == FpOp::Mul { self.builder.ins().fmul(a, b) } else { a };
        let scaled = |s: &mut Self, x| if op == FpOp::Div { s.builder.ins().fmul(x, b) } else { x };
        let rounded = scaled(self, rounded);
        let large = self.builder.ins().fcmp(FloatCC::GreaterThan, rounded, num);
        let small = self.builder.ins().fcmp(FloatCC::LessThan, rounded, num);
        let compare = |s: &mut Self, cc, limit| {
            let limit = s.builder.ins().f64const(limit);
            let bound = scaled(s, limit);
            s.builder.ins().fcmp(cc, num, bound)
        };
        let normal = f64::from(f32::MIN_POSITIVE);
        let beyond = compare(self, FloatCC::GreaterThanOrEqual, 2f64.powi(128));
        let near = compare(self, FloatCC::LessThan, normal - 2f64.powi(-151));
        let away = compare(self, FloatCC::LessThanOrEqual, normal - 2f64.powi(-150));
        let toward = compare(self, FloatCC::LessThan, normal);
        MulDivBounds { large, small, beyond, near_tiny: near, away_tiny: away, toward_tiny: toward }
    }

    fn fp_muldiv_double_bounds(&mut self, op: FpOp, a: Value, b: Value, r: Value) -> MulDivBounds {
        let (p, bias) = (52, 1023);
        let (am, ae) = self.fp_double_parts(a);
        let (bm, be) = self.fp_double_parts(b);
        let (rm, re) = self.fp_double_parts(r);
        let extend = |s: &mut Self, x| s.builder.ins().uextend(types::I128, x);
        let am = extend(self, am);
        let bm = extend(self, bm);
        let rm = extend(self, rm);
        let one = self.builder.ins().iconst(types::I64, 1);
        let one = extend(self, one);
        // The normalized exact significand is the ratio num / den.
        let (num, den, exp) = if op == FpOp::Mul {
            let num = self.builder.ins().imul(am, bm);
            let top = self.builder.ins().ishl_imm_u(one, 2 * p + 1);
            let high = self.builder.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, num, top);
            let carry = self.builder.ins().uextend(types::I64, high);
            let shift = self.builder.ins().iadd_imm_s(carry, p);
            let den = self.builder.ins().ishl(one, shift);
            let exp = self.builder.ins().iadd(ae, be);
            let exp = self.builder.ins().iadd_imm_s(exp, -bias);
            let exp = self.builder.ins().iadd(exp, carry);
            (num, den, exp)
        } else {
            let low = self.builder.ins().icmp(IntCC::UnsignedLessThan, am, bm);
            let borrow = self.builder.ins().uextend(types::I64, low);
            let shift = self.builder.ins().iadd_imm_s(borrow, p);
            let num = self.builder.ins().ishl(am, shift);
            let exp = self.builder.ins().isub(ae, be);
            let exp = self.builder.ins().iadd_imm_s(exp, bias);
            let exp = self.builder.ins().isub(exp, borrow);
            (num, bm, exp)
        };
        let rounded = self.builder.ins().imul(rm, den);
        let equal_exp = self.builder.ins().icmp(IntCC::Equal, re, exp);
        let larger_mant = self.builder.ins().icmp(IntCC::UnsignedGreaterThan, rounded, num);
        let smaller_mant = self.builder.ins().icmp(IntCC::UnsignedLessThan, rounded, num);
        let larger_exp = self.builder.ins().icmp(IntCC::SignedGreaterThan, re, exp);
        let smaller_exp = self.builder.ins().icmp(IntCC::SignedLessThan, re, exp);
        let large = self.builder.ins().select(equal_exp, larger_mant, larger_exp);
        let small = self.builder.ins().select(equal_exp, smaller_mant, smaller_exp);
        let ft = self.builder.func.dfg.value_type(r);
        let zero = self.fp_constant(ft, 0.0);
        let inf = self.fp_constant(ft, f64::INFINITY);
        let abs = self.builder.ins().fabs(r);
        let zero_r = self.builder.ins().fcmp(FloatCC::Equal, abs, zero);
        let inf_r = self.builder.ins().fcmp(FloatCC::Equal, abs, inf);
        let large = self.builder.ins().bor(large, inf_r);
        let large = self.builder.ins().band_not(large, zero_r);
        let small = self.builder.ins().bor(small, zero_r);
        let small = self.builder.ins().band_not(small, inf_r);
        let finite_nonzero = |s: &mut Self, x| {
            let x = s.builder.ins().fabs(x);
            let nz = s.builder.ins().fcmp(FloatCC::GreaterThan, x, zero);
            let finite = s.builder.ins().fcmp(FloatCC::LessThan, x, inf);
            s.builder.ins().band(nz, finite)
        };
        let ordinary_a = finite_nonzero(self, a);
        let ordinary_b = finite_nonzero(self, b);
        let ordinary = self.builder.ins().band(ordinary_a, ordinary_b);
        let large = self.builder.ins().band(large, ordinary);
        let small = self.builder.ins().band(small, ordinary);
        let beyond = self.builder.ins().icmp_imm_s(IntCC::SignedGreaterThan, exp, 2 * bias);
        let ulps = self.builder.ins().ishl_imm_u(one, p + 1);
        let max = self.builder.ins().isub(ulps, one);
        let cut = self.builder.ins().imul(den, max);
        let away_tiny = self.builder.ins().icmp(IntCC::UnsignedLessThanOrEqual, num, cut);
        let near_cut = self.builder.ins().ishl_imm_u(cut, 1);
        let near_cut = self.builder.ins().iadd(near_cut, den);
        let twice = self.builder.ins().ishl_imm_u(num, 1);
        let near_tiny = self.builder.ins().icmp(IntCC::UnsignedLessThan, twice, near_cut);
        let edge = self.builder.ins().icmp_imm_s(IntCC::Equal, exp, 0);
        let below = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, exp, 0);
        let at_edge = |s: &mut Self, boundary| {
            let tiny = s.builder.ins().band(edge, boundary);
            s.builder.ins().bor(below, tiny)
        };
        let near = at_edge(self, near_tiny);
        let away = at_edge(self, away_tiny);
        let toward = self.builder.ins().icmp_imm_s(IntCC::SignedLessThanOrEqual, exp, 0);
        MulDivBounds { large, small, beyond, near_tiny: near, away_tiny: away, toward_tiny: toward }
    }

    fn fp_muldiv_lane(&mut self, op: FpOp, a: Value, b: Value, r: Value) -> Value {
        let ft = self.builder.func.dfg.value_type(r);
        let MulDivBounds { large, small, beyond, near_tiny, away_tiny, toward_tiny } = if ft == types::F32 {
            self.fp_muldiv_single_bounds(op, a, b, r)
        } else {
            self.fp_muldiv_double_bounds(op, a, b, r)
        };
        let inf = self.fp_constant(ft, f64::INFINITY);
        let inexact = self.builder.ins().bor(large, small);
        self.mxcsr_raise(inexact, 0x20);
        let rc = self.mxcsr_rc();
        let directed = self.fp_round_magnitude(r, large, small, rc);
        let abs_directed = self.builder.ins().fabs(directed);
        let rounded_inf = self.builder.ins().fcmp(FloatCC::Equal, abs_directed, inf);
        let overflow = self.builder.ins().bor(beyond, rounded_inf);
        let overflow = self.builder.ins().band(inexact, overflow);
        self.mxcsr_raise(overflow, 8);
        // At exponent zero the unbounded rounded significand may carry into
        // the smallest normal binade. Rounding away carries one ulp earlier.
        let neg = self.builder.ins().bitcast(ft.as_int(), MemFlagsData::new(), r);
        let neg = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, neg, 0);
        let down = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 1);
        let up = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 2);
        let away = self.builder.ins().select(neg, down, up);
        let nearest = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 0);
        let directed_tiny = self.builder.ins().select(away, away_tiny, toward_tiny);
        let tiny = self.builder.ins().select(nearest, near_tiny, directed_tiny);
        let underflow = self.builder.ins().band(inexact, tiny);
        self.mxcsr_raise(underflow, 0x10);
        let mxcsr = self.mxcsr_value();
        let mask = (1 << 15) | (1 << 11);
        let fm = self.builder.ins().band_imm_u(mxcsr, mask);
        let ftz = self.builder.ins().icmp_imm_s(IntCC::Equal, fm, mask);
        let flush = self.builder.ins().band(ftz, underflow);
        let mag = self.builder.ins().fabs(directed);
        let signed_zero = self.builder.ins().bxor(directed, mag);
        self.builder.ins().select(flush, signed_zero, directed)
    }

    /// Arithmetic on one lane or a whole vector, including SSE3 reductions.
    pub(super) fn fp_arithmetic(&mut self, op: FpOp, a: Value, b: Value) -> Value {
        let daz = self.mxcsr_daz();
        let a = fp_input(&mut self.builder, daz, a);
        let b = fp_input(&mut self.builder, daz, b);
        let ty = self.builder.func.dfg.value_type(a);
        let r = match op {
            FpOp::Add => self.builder.ins().fadd(a, b),
            FpOp::Sub => self.builder.ins().fsub(a, b),
            FpOp::Mul => self.builder.ins().fmul(a, b),
            FpOp::Div => self.builder.ins().fdiv(a, b),
        };
        let nan = self.builder.ins().fcmp(FloatCC::Unordered, r, r);
        let ordered = self.builder.ins().fcmp(FloatCC::Ordered, a, b);
        let invalid = self.builder.ins().band(nan, ordered);
        let (snan_a, denormal_a) = self.fp_classes(a);
        let (snan_b, denormal_b) = self.fp_classes(b);
        let signaling = self.builder.ins().bor(snan_a, snan_b);
        let exception = self.builder.ins().bor(signaling, invalid);
        self.mxcsr_raise(exception, 1);
        let denormal = self.builder.ins().bor(denormal_a, denormal_b);
        let denormal = self.builder.ins().band(denormal, ordered);
        let denormal = if op == FpOp::Div {
            let zero = self.fp_constant(ty, 0.0);
            let inf = self.fp_constant(ty, f64::INFINITY);
            let abs_a = self.builder.ins().fabs(a);
            let nonzero = self.builder.ins().fcmp(FloatCC::LessThan, zero, abs_a);
            let finite = self.builder.ins().fcmp(FloatCC::LessThan, abs_a, inf);
            let numerator = self.builder.ins().band(nonzero, finite);
            let zero_b = self.builder.ins().fcmp(FloatCC::Equal, b, zero);
            let divzero = self.builder.ins().band(numerator, zero_b);
            self.mxcsr_raise(divzero, 4);
            self.builder.ins().band_not(denormal, divzero)
        } else { denormal };
        self.mxcsr_raise(denormal, 2);
        let r = if matches!(op, FpOp::Add | FpOp::Sub) {
            self.fp_sum(op, a, b, r)
        } else { self.fp_muldiv(op, a, b, r) };
        let (_, subnormal) = self.fp_classes(r);
        let mxcsr = self.mxcsr_value();
        let mask = (1 << 15) | (1 << 11);
        let fm = self.builder.ins().band_imm_u(mxcsr, mask);
        let ftz = self.builder.ins().icmp_imm_s(IntCC::Equal, fm, mask);
        let r = {
            let zeros = self.lane_iconst(self.builder.func.dfg.value_type(subnormal), 0);
            let event = self.builder.ins().select(ftz, subnormal, zeros);
            self.mxcsr_raise(event, 0x30);
            let abs = self.builder.ins().fabs(r);
            let signed_zero = self.builder.ins().bxor(r, abs);
            self.fp_choose(event, signed_zero, r)
        };
        if self.generated_nan() == GeneratedNan::HostDefault { return r; }
        let indefinite = if ty.lane_type() == types::F32 {
            self.builder.ins().f32const(F32_INDEFINITE)
        } else {
            self.builder.ins().f64const(F64_INDEFINITE)
        };
        if ty.is_vector() {
            let indefinite = self.builder.ins().splat(ty, indefinite);
            let mask = self.vec_bitcast(invalid, ty);
            self.builder.ins().bitselect(mask, indefinite, r)
        } else {
            self.builder.ins().select(invalid, indefinite, r)
        }
    }

    /// Apply `op` to two `f64` raw `I64` bit patterns, returning the result's bits.
    fn f64_bits_arith(
        &mut self,
        a_bits: Value,
        b_bits: Value,
        op: &impl Fn(&mut Lifter<'a>, Value, Value) -> Value,
    ) -> Value {
        let a = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlagsData::new(), a_bits);
        let b = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlagsData::new(), b_bits);
        let r = op(self, a, b);
        self.builder
            .ins()
            .bitcast(types::I64, MemFlagsData::new(), r)
    }

    /// Apply `op` to the two packed `f32` lanes of a 64-bit half (lane 0 = bits[31:0]), returning the repacked half.
    fn f32_pair_arith(
        &mut self,
        a_bits: Value,
        b_bits: Value,
        op: &impl Fn(&mut Lifter<'a>, Value, Value) -> Value,
    ) -> Value {
        let a0 = self.builder.ins().ireduce(types::I32, a_bits);
        let b0 = self.builder.ins().ireduce(types::I32, b_bits);
        let a1_64 = self.builder.ins().ushr_imm_u(a_bits, 32);
        let b1_64 = self.builder.ins().ushr_imm_u(b_bits, 32);
        let a1 = self.builder.ins().ireduce(types::I32, a1_64);
        let b1 = self.builder.ins().ireduce(types::I32, b1_64);

        let r0 = self.f32_bits_arith(a0, b0, op);
        let r1 = self.f32_bits_arith(a1, b1, op);

        let r0_64 = self.builder.ins().uextend(types::I64, r0);
        let r1_64 = self.builder.ins().uextend(types::I64, r1);
        let r1_shifted = self.builder.ins().ishl_imm_u(r1_64, 32);
        self.builder.ins().bor(r0_64, r1_shifted)
    }

    /// Apply `op` to two `f32` raw `I32` bit patterns, returning the result's bits.
    fn f32_bits_arith(
        &mut self,
        a_bits: Value,
        b_bits: Value,
        op: &impl Fn(&mut Lifter<'a>, Value, Value) -> Value,
    ) -> Value {
        let a = self
            .builder
            .ins()
            .bitcast(types::F32, MemFlagsData::new(), a_bits);
        let b = self
            .builder
            .ins()
            .bitcast(types::F32, MemFlagsData::new(), b_bits);
        let r = op(self, a, b);
        self.builder
            .ins()
            .bitcast(types::I32, MemFlagsData::new(), r)
    }

    /// Shared scalar double arithmetic (`ADDSD` / `SUBSD` / `MULSD` / `DIVSD`): `op` on the low 64-bit lanes, high 64 bits of dst preserved.
    fn scalar_double_arith(
        &mut self,
        instruction: &Instruction,
        who: &str,
        op: impl Fn(&mut Lifter<'a>, Value, Value) -> Value,
    ) -> crate::Result<()> {
        if self.try_scalar_fp_vec(instruction, who, false, &op)? {
            return Ok(());
        }
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;
        let dst_lo = self.get_xmm_lo(dst_idx);
        let src_lo = self.read_scalar_f64_bits(instruction, 1)?;
        let res_lo = self.f64_bits_arith(dst_lo, src_lo, &op);

        self.set_xmm_lo(dst_idx, res_lo);
        Ok(())
    }

    /// Shared SSE3 horizontal double ops (`HADDPD`/`HSUBPD`): dst's two lanes combine into the low lane, src's into the high.
    /// Both operands are read before either result is written (`haddpd xmm0, xmm0`).
    fn horizontal_double_arith(
        &mut self,
        instruction: &Instruction,
        who: &str,
        op: impl Fn(&mut Lifter<'a>, Value, Value) -> Value,
    ) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;
        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let res_lo = self.f64_bits_arith(dst_lo, dst_hi, &op);
        let res_hi = self.f64_bits_arith(src_lo, src_hi, &op);

        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// Shared SSE3 horizontal single ops (`HADDPS`/`HSUBPS`): each 64-bit half gives one lane; dst's halves fill the low half, src's the high.
    fn horizontal_single_arith(
        &mut self,
        instruction: &Instruction,
        who: &str,
        op: impl Fn(&mut Lifter<'a>, Value, Value) -> Value,
    ) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;
        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let r0 = self.f32_pair_horizontal(dst_lo, &op);
        let r1 = self.f32_pair_horizontal(dst_hi, &op);
        let r2 = self.f32_pair_horizontal(src_lo, &op);
        let r3 = self.f32_pair_horizontal(src_hi, &op);

        let res_lo = self.join_dwords(r0, r1);
        let res_hi = self.join_dwords(r2, r3);

        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// Apply `op` to the two packed `f32` lanes of a 64-bit half, returning the single 32-bit result's bits.
    fn f32_pair_horizontal(
        &mut self,
        bits: Value,
        op: &impl Fn(&mut Lifter<'a>, Value, Value) -> Value,
    ) -> Value {
        let lane0 = self.builder.ins().ireduce(types::I32, bits);
        let lane1_64 = self.builder.ins().ushr_imm_u(bits, 32);
        let lane1 = self.builder.ins().ireduce(types::I32, lane1_64);
        self.f32_bits_arith(lane0, lane1, op)
    }

    /// Two 32-bit values as one 64-bit half, `lo` in bits [31:0].
    fn join_dwords(&mut self, lo: Value, hi: Value) -> Value {
        let lo64 = self.builder.ins().uextend(types::I64, lo);
        let hi64 = self.builder.ins().uextend(types::I64, hi);
        let hi_shifted = self.builder.ins().ishl_imm_u(hi64, 32);
        self.builder.ins().bor(lo64, hi_shifted)
    }

    /// DPPS - single-precision dot product broadcast into the destination lanes `imm8[3:0]` selects.
    /// `imm8[7:4]` masks the multiplies (a cleared lane contributes `+0.0`, so NaN/inf in it cannot reach the sum);
    /// `imm8[3:0]` masks the broadcast (a cleared lane is `+0.0`).
    /// The sum order is architectural, `(t0 + t1) + (t2 + t3)` each rounded to single, using guest arithmetic.
    pub(super) fn handle_dpps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "dpps")?;
        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        let imm = instruction.immediate8();

        let (d0, d1) = self.split_dwords(dst_lo);
        let (d2, d3) = self.split_dwords(dst_hi);
        let (s0, s1) = self.split_dwords(src_lo);
        let (s2, s3) = self.split_dwords(src_hi);
        let d = [d0, d1, d2, d3];
        let s = [s0, s1, s2, s3];

        let pos_zero = self.builder.ins().iconst(types::I32, 0);
        let mut terms = [pos_zero; 4];
        for (lane, term) in terms.iter_mut().enumerate() {
            if imm & (1 << (4 + lane)) != 0 {
                *term = self.f32_bits_arith(d[lane], s[lane], &|s, a, b| s.fp_arithmetic(FpOp::Mul, a, b));
            }
        }

        let left = self.f32_bits_arith(terms[0], terms[1], &|s, a, b| s.fp_arithmetic(FpOp::Add, a, b));
        let right = self.f32_bits_arith(terms[2], terms[3], &|s, a, b| s.fp_arithmetic(FpOp::Add, a, b));
        let sum = self.f32_bits_arith(left, right, &|s, a, b| s.fp_arithmetic(FpOp::Add, a, b));

        let pick = |lane: u8| {
            if imm & (1 << lane) != 0 {
                sum
            } else {
                pos_zero
            }
        };
        let res_lo = self.join_dwords(pick(0), pick(1));
        let res_hi = self.join_dwords(pick(2), pick(3));
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// DPPD - double-precision dot product, companion of [`handle_dpps`](Self::handle_dpps); `imm8[5:4]` masks the multiplies, `imm8[1:0]` the broadcast.
    pub(super) fn handle_dppd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "dppd")?;
        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        let imm = instruction.immediate8();

        let pos_zero = self.builder.ins().iconst(types::I64, 0);
        let mut terms = [pos_zero; 2];
        for (lane, term) in terms.iter_mut().enumerate() {
            if imm & (1 << (4 + lane)) != 0 {
                let (a, b) = if lane == 0 {
                    (dst_lo, src_lo)
                } else {
                    (dst_hi, src_hi)
                };
                *term = self.f64_bits_arith(a, b, &|s, a, b| s.fp_arithmetic(FpOp::Mul, a, b));
            }
        }
        let sum = self.f64_bits_arith(terms[0], terms[1], &|s, a, b| s.fp_arithmetic(FpOp::Add, a, b));

        let res_lo = if imm & 0b01 != 0 { sum } else { pos_zero };
        let res_hi = if imm & 0b10 != 0 { sum } else { pos_zero };
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// HADDPD - horizontal add of the two double-precision lanes of each operand.
    pub(super) fn handle_haddpd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_horizontal_fp_spec(instruction, "haddpd", false, false)? {
            return Ok(());
        }
        self.horizontal_double_arith(instruction, "haddpd", |s, a, b| s.fp_arithmetic(FpOp::Add, a, b))
    }

    /// HSUBPD - horizontal subtract: `dst[0] - dst[1]`, then `src[0] - src[1]`.
    pub(super) fn handle_hsubpd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_horizontal_fp_spec(instruction, "hsubpd", false, true)? {
            return Ok(());
        }
        self.horizontal_double_arith(instruction, "hsubpd", |s, a, b| s.fp_arithmetic(FpOp::Sub, a, b))
    }

    /// HADDPS - horizontal add of adjacent single-precision lane pairs.
    pub(super) fn handle_haddps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_horizontal_fp_spec(instruction, "haddps", true, false)? {
            return Ok(());
        }
        self.horizontal_single_arith(instruction, "haddps", |s, a, b| s.fp_arithmetic(FpOp::Add, a, b))
    }

    /// HSUBPS - horizontal subtract of adjacent single-precision lane pairs.
    pub(super) fn handle_hsubps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_horizontal_fp_spec(instruction, "hsubps", true, true)? {
            return Ok(());
        }
        self.horizontal_single_arith(instruction, "hsubps", |s, a, b| s.fp_arithmetic(FpOp::Sub, a, b))
    }

    /// ADDSUBPS - subtract in the even single lanes, add in the odd: `dst[2i] -= src[2i]`, `dst[2i+1] += src[2i+1]`.
    /// Not "negate even source lanes, then add": pre-negating would flip a NaN lane's sign.
    pub(super) fn handle_addsubps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_addsub_vec(instruction, "addsubps", true)? {
            return Ok(());
        }
        let dst_idx = self.xmm_operand_index(instruction, 0, "addsubps")?;
        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        // Both halves hold an even lane below an odd one, so one sub-then-add pair covers both.
        let half = |s: &mut Self, d: Value, x: Value| {
            let (d0, d1) = s.split_dwords(d);
            let (x0, x1) = s.split_dwords(x);
            let r0 = s.f32_bits_arith(d0, x0, &|s, a, b| s.fp_arithmetic(FpOp::Sub, a, b));
            let r1 = s.f32_bits_arith(d1, x1, &|s, a, b| s.fp_arithmetic(FpOp::Add, a, b));
            s.join_dwords(r0, r1)
        };
        let res_lo = half(self, dst_lo, src_lo);
        let res_hi = half(self, dst_hi, src_hi);

        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// ADDSUBPD - double companion of [`handle_addsubps`](Self::handle_addsubps): low lane subtracts, high lane adds.
    pub(super) fn handle_addsubpd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_addsub_vec(instruction, "addsubpd", false)? {
            return Ok(());
        }
        let dst_idx = self.xmm_operand_index(instruction, 0, "addsubpd")?;
        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let res_lo = self.f64_bits_arith(dst_lo, src_lo, &|s, a, b| s.fp_arithmetic(FpOp::Sub, a, b));
        let res_hi = self.f64_bits_arith(dst_hi, src_hi, &|s, a, b| s.fp_arithmetic(FpOp::Add, a, b));

        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// Shared packed double arithmetic (`ADDPD` / `SUBPD` / ...): `op` on both 64-bit lanes.
    fn packed_double_arith(
        &mut self,
        instruction: &Instruction,
        who: &str,
        op: impl Fn(&mut Lifter<'a>, Value, Value) -> Value,
    ) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;
        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let res_lo = self.f64_bits_arith(dst_lo, src_lo, &op);
        let res_hi = self.f64_bits_arith(dst_hi, src_hi, &op);

        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// Shared scalar single arithmetic (`ADDSS` / `SUBSS` / `MULSS` / `DIVSS`): `op` on the low 32-bit lanes, bits[127:32] of dst preserved.
    fn scalar_single_arith(
        &mut self,
        instruction: &Instruction,
        who: &str,
        op: impl Fn(&mut Lifter<'a>, Value, Value) -> Value,
    ) -> crate::Result<()> {
        if self.try_scalar_fp_vec(instruction, who, true, &op)? {
            return Ok(());
        }
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;
        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_bits = self.builder.ins().ireduce(types::I32, dst_lo);
        let src_bits = self.read_scalar_f32_bits(instruction, 1, who)?;

        let res = self.f32_bits_arith(dst_bits, src_bits, &op);
        self.merge_xmm_dword0(dst_idx, res);
        Ok(())
    }

    /// Shared packed single arithmetic (`MULPS` / `ADDPS` / ...): `op` on all four 32-bit lanes.
    fn packed_single_arith(
        &mut self,
        instruction: &Instruction,
        who: &str,
        op: impl Fn(&mut Lifter<'a>, Value, Value) -> Value,
    ) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;
        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let res_lo = self.f32_pair_arith(dst_lo, src_lo, &op);
        let res_hi = self.f32_pair_arith(dst_hi, src_hi, &op);

        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// ADDSD - scalar double-precision add of the low 64 bits; the high 64 bits
    /// of the destination are preserved.
    pub(super) fn handle_addsd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        self.scalar_double_arith(instruction, "addsd", |s, a, b| s.fp_arithmetic(FpOp::Add, a, b))
    }

    /// MULSD - scalar double-precision multiply of the low 64 bits; the high 64
    /// bits of the destination are preserved.
    pub(super) fn handle_mulsd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        self.scalar_double_arith(instruction, "mulsd", |s, a, b| s.fp_arithmetic(FpOp::Mul, a, b))
    }

    /// DIVSD - scalar double-precision divide of the low 64 bits (`dst / src`);
    /// the high 64 bits of the destination are preserved.
    pub(super) fn handle_divsd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        self.scalar_double_arith(instruction, "divsd", |s, a, b| s.fp_arithmetic(FpOp::Div, a, b))
    }

    /// ADDPD - packed double-precision add of both 64-bit lanes.
    pub(super) fn handle_addpd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_packed_fp_vec(instruction, "addpd", false, PackedFpOp::Add)? {
            return Ok(());
        }
        self.packed_double_arith(instruction, "addpd", |s, a, b| s.fp_arithmetic(FpOp::Add, a, b))
    }

    /// SUBPD - packed double-precision subtract of both 64-bit lanes.
    pub(super) fn handle_subpd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_packed_fp_vec(instruction, "subpd", false, PackedFpOp::Sub)? {
            return Ok(());
        }
        self.packed_double_arith(instruction, "subpd", |s, a, b| s.fp_arithmetic(FpOp::Sub, a, b))
    }

    /// ADDSS - scalar single-precision add of the low 32 bits; bits[127:32] of
    /// the destination are preserved.
    pub(super) fn handle_addss(&mut self, instruction: &Instruction) -> crate::Result<()> {
        self.scalar_single_arith(instruction, "addss", |s, a, b| s.fp_arithmetic(FpOp::Add, a, b))
    }

    /// SUBSS - scalar single-precision subtract of the low 32 bits (`dst - src`);
    /// bits[127:32] of the destination are preserved.
    pub(super) fn handle_subss(&mut self, instruction: &Instruction) -> crate::Result<()> {
        self.scalar_single_arith(instruction, "subss", |s, a, b| s.fp_arithmetic(FpOp::Sub, a, b))
    }

    /// MULSS - scalar single-precision multiply of the low 32 bits; bits[127:32]
    /// of the destination are preserved.
    pub(super) fn handle_mulss(&mut self, instruction: &Instruction) -> crate::Result<()> {
        self.scalar_single_arith(instruction, "mulss", |s, a, b| s.fp_arithmetic(FpOp::Mul, a, b))
    }

    /// DIVSS - scalar single-precision divide of the low 32 bits (`dst / src`);
    /// bits[127:32] of the destination are preserved.
    pub(super) fn handle_divss(&mut self, instruction: &Instruction) -> crate::Result<()> {
        self.scalar_single_arith(instruction, "divss", |s, a, b| s.fp_arithmetic(FpOp::Div, a, b))
    }

    /// MULPS - packed single-precision multiply of all four 32-bit lanes.
    pub(super) fn handle_mulps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_packed_fp_vec(instruction, "mulps", true, PackedFpOp::Mul)? {
            return Ok(());
        }
        self.packed_single_arith(instruction, "mulps", |s, a, b| s.fp_arithmetic(FpOp::Mul, a, b))
    }

    fn signed_to_float_bits(&mut self, src: Value, float: Type, rc: Value) -> Value {
        let ity = self.builder.func.dfg.value_type(src);
        let converted = self.builder.ins().fcvt_from_sint(float, src);
        let out_type = if float == types::F64 { types::I64 } else { types::I32 };
        let bits = self.builder.ins().bitcast(out_type, MemFlagsData::new(), converted);
        if ity == types::I32 && float == types::F64 {
            return bits;
        }
        // The rounded magnitude can be 2^63. Compare unsigned to preserve that endpoint.
        let mag = self.builder.ins().iabs(src);
        let mag = if ity == types::I32 { self.builder.ins().uextend(types::I64, mag) } else { mag };
        let rounded = self.builder.ins().fabs(converted);
        let rounded = self.builder.ins().fcvt_to_uint_sat(types::I64, rounded);
        let large = self.builder.ins().icmp(IntCC::UnsignedGreaterThan, rounded, mag);
        let small = self.builder.ins().icmp(IntCC::UnsignedLessThan, rounded, mag);
        let inexact = self.builder.ins().bor(large, small);
        self.mxcsr_raise(inexact, 1 << 5);
        let neg = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, src, 0);
        self.directed_float_bits(bits, rc, neg, large, small)
    }

    /// CVTSI2SS - convert a signed integer to a scalar single-precision float.
    ///
    /// - `CVTSI2SS xmm, r/m32`: `dst[31:0] = (f32)(i32)src`
    /// - `CVTSI2SS xmm, r/m64` (REX.W): `dst[31:0] = (f32)(i64)src`
    ///
    /// Bits [127:32] of the destination are preserved.
    pub(super) fn handle_cvtsi2ss(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "cvtsi2ss")?;
        let src = self.read_int32_or_64_src(instruction, 1, "cvtsi2ss")?;
        let rc = self.mxcsr_rc();
        let bits32 = self.signed_to_float_bits(src, types::F32, rc);
        self.merge_xmm_dword0(dst_idx, bits32);
        Ok(())
    }

    /// CVTSS2SI / CVTTSS2SI - convert a scalar single-precision float to a
    /// signed integer, rounding to nearest-even (`CVTSS2SI`) or truncating
    /// toward zero (`CVTTSS2SI`).
    ///
    /// - `CVT[T]SS2SI r32, xmm/m32`: `dst = (i32)round(src)`
    /// - `CVT[T]SS2SI r64, xmm/m32` (REX.W): `dst = (i64)round(src)`
    pub(super) fn handle_cvtss2si(
        &mut self,
        instruction: &Instruction,
        truncate: bool,
    ) -> crate::Result<()> {
        let who = if truncate { "cvttss2si" } else { "cvtss2si" };
        self.scalar_fp_to_si(instruction, types::F32, truncate, who)
    }

    /// Classify an operand before the comparison quiets any signaling NaN.
    fn fp_classes(&mut self, x: Value) -> (Value, Value) {
        let fty = self.builder.func.dfg.value_type(x);
        let ty = fty.as_int();
        let (exp, quiet, normal): (i64, i64, i64) = if fty.lane_type() == types::F32 {
            (0x7f80_0000, 1 << 22, 1 << 23)
        } else {
            (0x7ff0_0000_0000_0000, 1 << 51, 1 << 52)
        };
        let abs = self.builder.ins().fabs(x);
        let bits = self.builder.ins().bitcast(ty, MemFlagsData::new(), abs);
        let inf = self.lane_iconst(ty, exp);
        let quiet = self.lane_iconst(ty, exp | quiet);
        let smallest = self.fp_constant(fty, if normal == 1 << 23 { f32::MIN_POSITIVE as f64 } else { f64::MIN_POSITIVE });
        let zero = self.fp_constant(fty, 0.0);
        let nan = self.builder.ins().icmp(IntCC::SignedGreaterThan, bits, inf);
        let low = self.builder.ins().icmp(IntCC::SignedLessThan, bits, quiet);
        let signaling = self.builder.ins().band(nan, low);
        let nonzero = self.builder.ins().fcmp(FloatCC::GreaterThan, abs, zero);
        let tiny = self.builder.ins().fcmp(FloatCC::LessThan, abs, smallest);
        let denormal = self.builder.ins().band(nonzero, tiny);
        (signaling, denormal)
    }

    fn lane_iconst(&mut self, ty: Type, value: i64) -> Value {
        let scalar = self.builder.ins().iconst(ty.lane_type(), value);
        if ty.is_vector() { self.builder.ins().splat(ty, scalar) } else { scalar }
    }

    /// CMP predicates select signaling comparisons with LT, LE, NLT or NLE.
    pub(super) fn compare_exceptions(&mut self, a: Value, b: Value, signaling: bool) {
        let unordered = self.builder.ins().fcmp(FloatCC::Unordered, a, b);
        let (snan_a, denorm_a) = self.fp_classes(a);
        let (snan_b, denorm_b) = self.fp_classes(b);
        let invalid = if signaling { unordered } else { self.builder.ins().bor(snan_a, snan_b) };
        self.mxcsr_raise(invalid, 1);
        let denormal = self.builder.ins().bor(denorm_a, denorm_b);
        let denormal = self.builder.ins().band_not(denormal, unordered);
        self.mxcsr_raise(denormal, 2);
    }

    pub(super) fn signaling_predicate(cc: FloatCC) -> bool {
        matches!(cc, FloatCC::LessThan | FloatCC::LessThanOrEqual |
            FloatCC::UnorderedOrGreaterThanOrEqual | FloatCC::UnorderedOrGreaterThan)
    }

    fn sse_compare_flags(&mut self, op: Mnemonic, a: Value, b: Value) -> crate::Result<()> {
        let daz = self.mxcsr_daz();
        let a = fp_input(&mut self.builder, daz, a);
        let b = fp_input(&mut self.builder, daz, b);
        self.compare_exceptions(a, b, matches!(op, Mnemonic::Comiss | Mnemonic::Comisd));
        let unord = self.builder.ins().fcmp(FloatCC::Unordered, a, b);
        let eq = self.builder.ins().fcmp(FloatCC::Equal, a, b);
        let lt = self.builder.ins().fcmp(FloatCC::LessThan, a, b);

        let zf = self.builder.ins().bor(eq, unord);
        let cf = self.builder.ins().bor(lt, unord);
        self.set_flag(X86Flag::Zero, zf)?;
        self.set_flag(X86Flag::Parity, unord)?;
        self.set_flag(X86Flag::Carry, cf)?;
        let zero = self.builder.ins().iconst(types::I8, 0);
        self.set_flag(X86Flag::Overflow, zero)?;
        self.set_flag(X86Flag::Sign, zero)?;
        self.set_flag(X86Flag::Auxiliary, zero)?;
        Ok(())
    }

    /// UCOMISD / COMISD - compare the low scalar doubles and set ZF/PF/CF (OF/SF/AF cleared).
    pub(super) fn handle_ucomisd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "ucomisd")?;
        let a_bits = self.get_xmm_lo(dst_idx);
        let b_bits = self.read_scalar_f64_bits(instruction, 1)?;

        let a = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlagsData::new(), a_bits);
        let b = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlagsData::new(), b_bits);

        self.sse_compare_flags(instruction.mnemonic(), a, b)
    }


    /// Shared implementation of every packed-integer add/sub form: native `iadd`/`isub`/`*_sat` in vector mode; in scalar mode each
    /// 64-bit half uses a carry-blocking SWAR sequence (wrapping) or a per-lane expansion (saturating).
    /// `dst` is XMM operand 0; the source may be XMM or `m128`.
    fn packed_int_arith(
        &mut self,
        instruction: &Instruction,
        who: &str,
        op: PackedIntOp,
        width: PackedWidth,
    ) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;

        if self.config.use_vector_xmm {
            let dst = self.get_xmm_vec(dst_idx);
            let src = self.read_xmm_src_vec(instruction, 1)?;
            let ty = width.vector_type();
            let a = self.vec_bitcast(dst, ty);
            let b = self.vec_bitcast(src, ty);
            let r = match op {
                PackedIntOp::Add => self.builder.ins().iadd(a, b),
                PackedIntOp::Sub => self.builder.ins().isub(a, b),
                PackedIntOp::AddSatSigned => self.builder.ins().sadd_sat(a, b),
                PackedIntOp::AddSatUnsigned => self.builder.ins().uadd_sat(a, b),
                PackedIntOp::SubSatSigned => self.builder.ins().ssub_sat(a, b),
                PackedIntOp::SubSatUnsigned => self.builder.ins().usub_sat(a, b),
            };
            let r = self.vec_bitcast(r, types::I64X2);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        let res_lo = self.packed_int_arith_64(dst_lo, src_lo, op, width);
        let res_hi = self.packed_int_arith_64(dst_hi, src_hi, op, width);
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// Reinterpret a 128-bit vector as `ty` (no-op if already so); lane-count changes need an explicit byte order.
    pub(super) fn vec_bitcast(&mut self, v: Value, ty: Type) -> Value {
        if self.builder.func.dfg.value_type(v) == ty {
            return v;
        }
        let source = self.vec_source(v);
        if self.builder.func.dfg.value_type(source) == ty {
            return source;
        }
        let flags = MemFlagsData::new().with_endianness(codegen::ir::Endianness::Little);
        self.builder.ins().bitcast(ty, flags, v)
    }

    /// Apply one packed-integer op to a 64-bit half of an XMM register (scalar mode).
    fn packed_int_arith_64(
        &mut self,
        a: Value,
        b: Value,
        op: PackedIntOp,
        width: PackedWidth,
    ) -> Value {
        match op {
            PackedIntOp::Add => self.swar_add(a, b, width),
            PackedIntOp::Sub => self.swar_sub(a, b, width),
            _ => self.saturating_lanes(a, b, op, width),
        }
    }

    /// Lane-wise wrapping add of two 64-bit packs without cross-lane carry: add with high bits cleared, then high bit = `a ^ b`.
    fn swar_add(&mut self, a: Value, b: Value, width: PackedWidth) -> Value {
        if width == PackedWidth::Qword {
            return self.builder.ins().iadd(a, b);
        }
        let high = width.lane_sign_mask();
        let a_low = self.builder.ins().band_imm_u(a, !high);
        let b_low = self.builder.ins().band_imm_u(b, !high);
        let sum = self.builder.ins().iadd(a_low, b_low);
        let xor = self.builder.ins().bxor(a, b);
        let high_bits = self.builder.ins().band_imm_u(xor, high);
        self.builder.ins().bxor(sum, high_bits)
    }

    /// Lane-wise wrapping subtract without cross-lane borrow; mirror of [`Self::swar_add`]: high bits set in `a`, then corrected to `~(a ^ b)`.
    fn swar_sub(&mut self, a: Value, b: Value, width: PackedWidth) -> Value {
        if width == PackedWidth::Qword {
            return self.builder.ins().isub(a, b);
        }
        let high_imm = width.lane_sign_mask();
        let high = self.builder.ins().iconst(types::I64, high_imm);
        let a_high_set = self.builder.ins().bor(a, high);
        let b_low = self.builder.ins().band_imm_u(b, !high_imm);
        let diff = self.builder.ins().isub(a_high_set, b_low);
        let xor = self.builder.ins().bxor(a, b);
        // band_not(high, xor) = high & ~(a ^ b) = ((a ^ ~b) & high)
        let correction = self.builder.ins().band_not(high, xor);
        self.builder.ins().bxor(diff, correction)
    }

    /// Saturating lane-wise add/sub of two 64-bit lane packs, one lane at a time
    /// (scalar mode).
    ///
    /// Each lane is widened into a full `I64` - where the arithmetic cannot
    /// overflow, since x86 defines saturating packed add/sub only for 8- and
    /// 16-bit lanes - clamped to the lane's range, and shifted back into place.
    fn saturating_lanes(
        &mut self,
        a: Value,
        b: Value,
        op: PackedIntOp,
        width: PackedWidth,
    ) -> Value {
        let lane_bits = width.bits();
        debug_assert!(
            lane_bits <= 16,
            "saturating packed arithmetic is only defined for 8/16-bit lanes"
        );
        let lane_mask = width.lane_mask();
        let signed = op.is_signed();
        let (min, max) = if signed {
            (-(1i64 << (lane_bits - 1)), (1i64 << (lane_bits - 1)) - 1)
        } else {
            (0, lane_mask)
        };
        let min = self.builder.ins().iconst(types::I64, min);
        let max = self.builder.ins().iconst(types::I64, max);

        let mut acc = self.builder.ins().iconst(types::I64, 0);
        for lane in 0..(64 / lane_bits) {
            let shift = (lane * lane_bits) as i64;
            let x = self.extract_lane(a, shift, lane_bits, signed);
            let y = self.extract_lane(b, shift, lane_bits, signed);
            let raw = if op.is_subtract() {
                self.builder.ins().isub(x, y)
            } else {
                self.builder.ins().iadd(x, y)
            };
            // `raw` is small enough that signed clamping is correct for the
            // unsigned forms too (unsigned lanes widen to non-negative I64s).
            let low_clamped = self.builder.ins().smax(raw, min);
            let clamped = self.builder.ins().smin(low_clamped, max);
            let lane_val = self.builder.ins().band_imm_u(clamped, lane_mask);
            let placed = if shift == 0 {
                lane_val
            } else {
                self.builder.ins().ishl_imm_u(lane_val, shift)
            };
            acc = self.builder.ins().bor(acc, placed);
        }
        acc
    }

    /// Widen the `lane_bits`-wide lane at bit offset `shift` of `v` into a full
    /// `I64`, sign- or zero-extending as requested.
    pub(super) fn extract_lane(
        &mut self,
        v: Value,
        shift: i64,
        lane_bits: u32,
        signed: bool,
    ) -> Value {
        if signed {
            let left = 64 - shift - lane_bits as i64;
            let aligned = if left == 0 {
                v
            } else {
                self.builder.ins().ishl_imm_u(v, left)
            };
            self.builder
                .ins()
                .sshr_imm_u(aligned, 64 - lane_bits as i64)
        } else {
            let shifted = if shift == 0 {
                v
            } else {
                self.builder.ins().ushr_imm_u(v, shift)
            };
            let mask = match lane_bits {
                64 => return shifted,
                bits => ((1u64 << bits) - 1) as i64,
            };
            self.builder.ins().band_imm_u(shifted, mask)
        }
    }

    /// PADDB / PADDW / PADDD / PADDQ - wrapping packed integer add.
    pub(super) fn handle_padd(
        &mut self,
        instruction: &Instruction,
        width: PackedWidth,
    ) -> crate::Result<()> {
        self.packed_int_arith(instruction, "padd", PackedIntOp::Add, width)
    }

    /// PSUBB / PSUBW / PSUBD / PSUBQ - wrapping packed integer subtract.
    pub(super) fn handle_psub(
        &mut self,
        instruction: &Instruction,
        width: PackedWidth,
    ) -> crate::Result<()> {
        self.packed_int_arith(instruction, "psub", PackedIntOp::Sub, width)
    }

    /// PADDSB / PADDSW - packed signed-saturating add.
    pub(super) fn handle_padds(
        &mut self,
        instruction: &Instruction,
        width: PackedWidth,
    ) -> crate::Result<()> {
        self.packed_int_arith(instruction, "padds", PackedIntOp::AddSatSigned, width)
    }

    /// PADDUSB / PADDUSW - packed unsigned-saturating add.
    pub(super) fn handle_paddus(
        &mut self,
        instruction: &Instruction,
        width: PackedWidth,
    ) -> crate::Result<()> {
        self.packed_int_arith(instruction, "paddus", PackedIntOp::AddSatUnsigned, width)
    }

    /// PSUBSB / PSUBSW - packed signed-saturating subtract.
    pub(super) fn handle_psubs(
        &mut self,
        instruction: &Instruction,
        width: PackedWidth,
    ) -> crate::Result<()> {
        self.packed_int_arith(instruction, "psubs", PackedIntOp::SubSatSigned, width)
    }

    /// PSUBUSB / PSUBUSW - packed unsigned-saturating subtract.
    pub(super) fn handle_psubus(
        &mut self,
        instruction: &Instruction,
        width: PackedWidth,
    ) -> crate::Result<()> {
        self.packed_int_arith(instruction, "psubus", PackedIntOp::SubSatUnsigned, width)
    }


    /// Shared implementation of every [`PackedLaneOp`] form: a native vector op in vector mode, else (and for the high-multiply forms) [`Self::lanewise_64`].
    pub(super) fn handle_packed_lane_op(
        &mut self,
        instruction: &Instruction,
        who: &str,
        op: PackedLaneOp,
        width: PackedWidth,
    ) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;

        if self.config.use_vector_xmm && op.has_vector_form() {
            let ty = width.vector_type();
            let dst = self.get_xmm_vec(dst_idx);
            let src = self.read_xmm_src_vec(instruction, 1)?;

            // High-multiply forms are 16-bit-lane only and need their own expansion.
            if let PackedLaneOp::MulHighS | PackedLaneOp::MulHighU = op {
                let signed = op == PackedLaneOp::MulHighS;
                let r = self.vec_mulhi_word(dst, src, signed);
                self.set_xmm_vec(dst_idx, r);
                return Ok(());
            }

            let a = self.vec_bitcast(dst, ty);
            let b = self.vec_bitcast(src, ty);
            let r = match op {
                PackedLaneOp::CmpEq => self.builder.ins().icmp(IntCC::Equal, a, b),
                PackedLaneOp::CmpGt => self.builder.ins().icmp(IntCC::SignedGreaterThan, a, b),
                PackedLaneOp::MinU => self.builder.ins().umin(a, b),
                PackedLaneOp::MinS => self.builder.ins().smin(a, b),
                PackedLaneOp::MaxU => self.builder.ins().umax(a, b),
                PackedLaneOp::MaxS => self.builder.ins().smax(a, b),
                PackedLaneOp::Avg => self.builder.ins().avg_round(a, b),
                PackedLaneOp::MulLow => self.builder.ins().imul(a, b),
                PackedLaneOp::MulHighS | PackedLaneOp::MulHighU => unreachable!("handled above"),
            };
            let r = self.vec_bitcast(r, types::I64X2);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        let res_lo = self.lanewise_64(dst_lo, src_lo, op, width);
        let res_hi = self.lanewise_64(dst_hi, src_hi, op, width);
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// Apply a [`PackedLaneOp`] to every lane of one 64-bit half: widen to `I64`, operate, repack.
    fn lanewise_64(&mut self, a: Value, b: Value, op: PackedLaneOp, width: PackedWidth) -> Value {
        let lane_bits = width.bits();
        let lane_mask = width.lane_mask();
        let signed = op.is_signed();

        let mut acc = self.builder.ins().iconst(types::I64, 0);
        for lane in 0..(64 / lane_bits) {
            let shift = (lane * lane_bits) as i64;
            let x = self.extract_lane(a, shift, lane_bits, signed);
            let y = self.extract_lane(b, shift, lane_bits, signed);
            let r = self.lane_op_64(x, y, op, lane_bits);
            let lane_val = self.builder.ins().band_imm_u(r, lane_mask);
            let placed = if shift == 0 {
                lane_val
            } else {
                self.builder.ins().ishl_imm_u(lane_val, shift)
            };
            acc = self.builder.ins().bor(acc, placed);
        }
        acc
    }

    /// Apply a [`PackedLaneOp`] to one pair of widened lanes; only the low `lane_bits` matter (the caller masks).
    fn lane_op_64(&mut self, x: Value, y: Value, op: PackedLaneOp, lane_bits: u32) -> Value {
        match op {
            PackedLaneOp::CmpEq | PackedLaneOp::CmpGt => {
                let cc = if op == PackedLaneOp::CmpEq {
                    IntCC::Equal
                } else {
                    IntCC::SignedGreaterThan
                };
                let c = self.builder.ins().icmp(cc, x, y);
                let ones = self.builder.ins().iconst(types::I64, -1);
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.builder.ins().select(c, ones, zero)
            }
            // Unsigned forms zero-extend and signed ones sign-extend, so the matching op is right on the widened values.
            PackedLaneOp::MinU => self.builder.ins().umin(x, y),
            PackedLaneOp::MinS => self.builder.ins().smin(x, y),
            PackedLaneOp::MaxU => self.builder.ins().umax(x, y),
            PackedLaneOp::MaxS => self.builder.ins().smax(x, y),
            PackedLaneOp::Avg => {
                let sum = self.builder.ins().iadd(x, y);
                let rounded = self.builder.ins().iadd_imm_s(sum, 1);
                self.builder.ins().ushr_imm_u(rounded, 1)
            }
            PackedLaneOp::MulLow => self.builder.ins().imul(x, y),
            PackedLaneOp::MulHighS => {
                let p = self.builder.ins().imul(x, y);
                self.builder.ins().sshr_imm_u(p, lane_bits as i64)
            }
            PackedLaneOp::MulHighU => {
                let p = self.builder.ins().imul(x, y);
                self.builder.ins().ushr_imm_u(p, lane_bits as i64)
            }
        }
    }

    /// PMOVMSKB / MOVMSKPS / MOVMSKPD - gather the sign bit of every lane into the low bits of a GPR (16 / 4 / 2 bits), zeroing the rest.
    pub(super) fn handle_movmsk(
        &mut self,
        instruction: &Instruction,
        who: &str,
        width: PackedWidth,
    ) -> crate::Result<()> {
        let dst_reg = self.operand_register(instruction, 0);
        let src_idx = self.xmm_operand_index(instruction, 1, who)?;

        if self.vec_mode() {
            let src = self.get_xmm_vec(src_idx);
            let v = self.vec_bitcast(src, width.vector_type());
            let acc = self.builder.ins().vhigh_bits(types::I64, v);
            return self.write_movmsk_dst(dst_reg, acc);
        }

        let halves = [self.get_xmm_lo(src_idx), self.get_xmm_hi(src_idx)];

        let lane_bits = width.bits();
        let per_half = 64 / lane_bits;
        let mut acc = self.builder.ins().iconst(types::I64, 0);
        for (half, v) in halves.into_iter().enumerate() {
            for lane in 0..per_half {
                let sign_bit = (lane * lane_bits + lane_bits - 1) as i64;
                let out = half as u32 * per_half + lane;
                let shifted = self.builder.ins().ushr_imm_u(v, sign_bit);
                let bit = self.builder.ins().band_imm_u(shifted, 1);
                let placed = if out == 0 {
                    bit
                } else {
                    self.builder.ins().ishl_imm_u(bit, out as i64)
                };
                acc = self.builder.ins().bor(acc, placed);
            }
        }

        self.write_movmsk_dst(dst_reg, acc)
    }

    /// Write a gathered `MOVMSK` bitmask (`I64`) to its GPR destination at the destination's type.
    fn write_movmsk_dst(&mut self, dst_reg: iced_x86::Register, acc: Value) -> crate::Result<()> {
        if dst_reg.size() == 8 {
            self.set_reg_val(dst_reg, acc)
        } else {
            let acc32 = self.builder.ins().ireduce(types::I32, acc);
            self.set_reg_val(dst_reg, acc32)
        }
    }

    /// PSLLDQ / PSRLDQ - shift the whole register left/right by a *byte* count (`imm8` only), zero-filling; a count above 15 clears it.
    pub(super) fn handle_byte_shift_dq(
        &mut self,
        instruction: &Instruction,
        left: bool,
    ) -> crate::Result<()> {
        let who = if left { "pslldq" } else { "psrldq" };
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;

        if self.vec_mode() {
            let count = i32::from(instruction.immediate8());
            let dst = self.get_xmm_vec(dst_idx);
            let zero = self.vec_zero();
            // Result byte `i` is destination byte `i -/+ count`, or zero (byte 0 of the zero operand) outside the register.
            let mut mask = [B; 16];
            for (i, m) in mask.iter_mut().enumerate() {
                let from = if left {
                    i as i32 - count
                } else {
                    i as i32 + count
                };
                if (0..16).contains(&from) {
                    *m = from as u8;
                }
            }
            let r = self.vec_shuffle(dst, zero, mask);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let lo = self.get_xmm_lo(dst_idx);
        let hi = self.get_xmm_hi(dst_idx);
        let count = instruction.immediate8() as u32;

        let (res_lo, res_hi) = if count > 15 {
            let zero = self.builder.ins().iconst(types::I64, 0);
            (zero, zero)
        } else if count == 0 {
            (lo, hi)
        } else {
            let bits = (count * 8) as i64;
            match (left, bits < 64) {
                (true, true) => {
                    let hi_shifted = self.builder.ins().ishl_imm_u(hi, bits);
                    let carry = self.builder.ins().ushr_imm_u(lo, 64 - bits);
                    let new_hi = self.builder.ins().bor(hi_shifted, carry);
                    (self.builder.ins().ishl_imm_u(lo, bits), new_hi)
                }
                (true, false) => {
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    (zero, self.builder.ins().ishl_imm_u(lo, bits - 64))
                }
                (false, true) => {
                    let lo_shifted = self.builder.ins().ushr_imm_u(lo, bits);
                    let carry = self.builder.ins().ishl_imm_u(hi, 64 - bits);
                    let new_lo = self.builder.ins().bor(lo_shifted, carry);
                    (new_lo, self.builder.ins().ushr_imm_u(hi, bits))
                }
                (false, false) => {
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    (self.builder.ins().ushr_imm_u(hi, bits - 64), zero)
                }
            }
        };

        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }


    /// SUBSD - scalar double-precision subtract of the low 64 bits (`dst - src`);
    /// the high 64 bits of the destination are preserved.
    pub(super) fn handle_subsd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        self.scalar_double_arith(instruction, "subsd", |s, a, b| s.fp_arithmetic(FpOp::Sub, a, b))
    }

    /// MULPD - packed double-precision multiply of both 64-bit lanes.
    pub(super) fn handle_mulpd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_packed_fp_vec(instruction, "mulpd", false, PackedFpOp::Mul)? {
            return Ok(());
        }
        self.packed_double_arith(instruction, "mulpd", |s, a, b| s.fp_arithmetic(FpOp::Mul, a, b))
    }

    /// DIVPD - packed double-precision divide of both 64-bit lanes.
    pub(super) fn handle_divpd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_packed_fp_vec(instruction, "divpd", false, PackedFpOp::Div)? {
            return Ok(());
        }
        self.packed_double_arith(instruction, "divpd", |s, a, b| s.fp_arithmetic(FpOp::Div, a, b))
    }

    /// ADDPS - packed single-precision add of all four 32-bit lanes.
    pub(super) fn handle_addps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_packed_fp_vec(instruction, "addps", true, PackedFpOp::Add)? {
            return Ok(());
        }
        self.packed_single_arith(instruction, "addps", |s, a, b| s.fp_arithmetic(FpOp::Add, a, b))
    }

    /// SUBPS - packed single-precision subtract of all four 32-bit lanes.
    pub(super) fn handle_subps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_packed_fp_vec(instruction, "subps", true, PackedFpOp::Sub)? {
            return Ok(());
        }
        self.packed_single_arith(instruction, "subps", |s, a, b| s.fp_arithmetic(FpOp::Sub, a, b))
    }

    /// DIVPS - packed single-precision divide of all four 32-bit lanes.
    pub(super) fn handle_divps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_packed_fp_vec(instruction, "divps", true, PackedFpOp::Div)? {
            return Ok(());
        }
        self.packed_single_arith(instruction, "divps", |s, a, b| s.fp_arithmetic(FpOp::Div, a, b))
    }

    /// MINSS / MINSD / MINPS / MINPD, MAXSS / MAXSD / MAXPS / MAXPD.
    /// Not IEEE `minNum`/`maxNum` and not commutative: the result is the destination only when the strict compare holds, else the
    /// *source* (covers NaN operands and `min(+0.0, -0.0)`), so `select(dst < src, dst, src)` is exact; Cranelift's `fmin`/`fmax` cannot be used.
    fn fp_min_max(min: bool, daz: Value) -> impl Fn(&mut Lifter<'a>, Value, Value) -> Value {
        move |s, x, y| {
            let b = &mut s.builder;
            let x = fp_input(b, daz, x);
            let y = fp_input(b, daz, y);
            s.compare_exceptions(x, y, true);
            let b = &mut s.builder;
            let cc = if min {
                FloatCC::LessThan
            } else {
                FloatCC::GreaterThan
            };
            let c = b.ins().fcmp(cc, x, y);
            b.ins().select(c, x, y)
        }
    }

    /// MINSD / MAXSD - scalar double-precision minimum/maximum of the low 64
    /// bits; the high 64 bits of the destination are preserved.
    pub(super) fn handle_minmaxsd(
        &mut self,
        instruction: &Instruction,
        min: bool,
    ) -> crate::Result<()> {
        let who = if min { "minsd" } else { "maxsd" };
        let daz = self.mxcsr_daz();
        self.scalar_double_arith(instruction, who, Self::fp_min_max(min, daz))
    }

    /// MINPD / MAXPD - packed double-precision minimum/maximum of both lanes.
    pub(super) fn handle_minmaxpd(
        &mut self,
        instruction: &Instruction,
        min: bool,
    ) -> crate::Result<()> {
        let who = if min { "minpd" } else { "maxpd" };
        let op = if min {
            PackedFpOp::Min
        } else {
            PackedFpOp::Max
        };
        if self.try_packed_fp_vec(instruction, who, false, op)? {
            return Ok(());
        }
        let daz = self.mxcsr_daz();
        self.packed_double_arith(instruction, who, Self::fp_min_max(min, daz))
    }

    /// MINSS / MAXSS - scalar single-precision minimum/maximum of the low 32
    /// bits; bits[127:32] of the destination are preserved.
    pub(super) fn handle_minmaxss(
        &mut self,
        instruction: &Instruction,
        min: bool,
    ) -> crate::Result<()> {
        let who = if min { "minss" } else { "maxss" };
        let daz = self.mxcsr_daz();
        self.scalar_single_arith(instruction, who, Self::fp_min_max(min, daz))
    }

    /// MINPS / MAXPS - packed single-precision minimum/maximum of all four lanes.
    pub(super) fn handle_minmaxps(
        &mut self,
        instruction: &Instruction,
        min: bool,
    ) -> crate::Result<()> {
        let who = if min { "minps" } else { "maxps" };
        let op = if min {
            PackedFpOp::Min
        } else {
            PackedFpOp::Max
        };
        if self.try_packed_fp_vec(instruction, who, true, op)? {
            return Ok(());
        }
        let daz = self.mxcsr_daz();
        self.packed_single_arith(instruction, who, Self::fp_min_max(min, daz))
    }

    /// Compare the nearest root squared with the input exactly, including for
    /// subnormal inputs. Every nonzero binary64 square root is normal.
    pub(super) fn round_sqrt(&mut self, x: Value, nearest: Value) -> Value {
        let ty = self.builder.func.dfg.value_type(x);
        let int = if ty == types::F32 { types::I32 } else { types::I64 };
        let (signaling, denormal) = self.fp_classes(x);
        let zero = if ty == types::F32 { self.builder.ins().f32const(0.0) } else { self.builder.ins().f64const(0.0) };
        let negative = self.builder.ins().fcmp(FloatCC::LessThan, x, zero);
        let invalid = self.builder.ins().bor(negative, signaling);
        self.mxcsr_raise(invalid, 1);
        let denormal = self.builder.ins().band_not(denormal, invalid);
        self.mxcsr_raise(denormal, 2);
        let b = &mut self.builder;
        let rbits = b.ins().bitcast(int, MemFlagsData::new(), nearest);
        let (above, below) = if ty == types::F32 {
            let r = b.ins().fpromote(types::F64, nearest);
            let square = b.ins().fmul(r, r);
            let exact = b.ins().fpromote(types::F64, x);
            (b.ins().fcmp(FloatCC::GreaterThan, square, exact),
             b.ins().fcmp(FloatCC::LessThan, square, exact))
        } else {
            // Compare rm² to xm * 2^(xe - 2*re + bias + fraction_bits).
            // Both significands fit in 53 bits. Subnormals use biased exponent 1.
            let bits = b.ins().bitcast(int, MemFlagsData::new(), x);
            let xe = b.ins().ushr_imm_u(bits, 52);
            let sub = b.ins().icmp_imm_s(IntCC::Equal, xe, 0);
            let one = b.ins().iconst(int, 1);
            let xe = b.ins().select(sub, one, xe);
            let mask = (1_i64 << 52) - 1;
            let frac = b.ins().band_imm_u(bits, mask);
            let xm = b.ins().bor_imm_u(frac, 1 << 52);
            let xm = b.ins().select(sub, frac, xm);
            let re = b.ins().ushr_imm_u(rbits, 52);
            let twice = b.ins().iadd(re, re);
            let delta = b.ins().isub(xe, twice);
            let shift = b.ins().iadd_imm_s(delta, 1023 + 52);
            let rm = b.ins().band_imm_u(rbits, mask);
            let rm = b.ins().bor_imm_u(rm, 1 << 52);
            let rm = b.ins().uextend(types::I128, rm);
            let square = b.ins().imul(rm, rm);
            let xm = b.ins().uextend(types::I128, xm);
            let exact = b.ins().ishl(xm, shift);
            (b.ins().icmp(IntCC::UnsignedGreaterThan, square, exact),
             b.ins().icmp(IntCC::UnsignedLessThan, square, exact))
        };
        let pos = b.ins().fcmp(FloatCC::GreaterThan, x, zero);
        let inf = if ty == types::F32 { b.ins().f32const(f32::INFINITY) } else { b.ins().f64const(f64::INFINITY) };
        let finite = b.ins().fcmp(FloatCC::LessThan, x, inf);
        let real = b.ins().band(pos, finite);
        let above = b.ins().band(real, above);
        let below = b.ins().band(real, below);
        let inexact = self.builder.ins().bor(above, below);
        self.mxcsr_raise(inexact, 0x20);
        let positive = self.builder.ins().iconst(types::I8, 0);
        let rc = self.mxcsr_rc();
        let corrected = self.directed_float_bits(rbits, rc, positive, above, below);
        self.builder.ins().bitcast(ty, MemFlagsData::new(), corrected)
    }

    /// SQRTSD - scalar double-precision square root of the *source*; only the destination's low lane is written (bits[127:64] preserved).
    pub(super) fn handle_sqrtsd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "sqrtsd")?;
        let src_bits = self.read_scalar_f64_bits(instruction, 1)?;
        let x = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlagsData::new(), src_bits);
        let x = self.fp_operand(x);
        let nan = self.generated_nan();
        let nearest = fp_sqrt_x86(nan, &mut self.builder, x);
        let r = self.round_sqrt(x, nearest);
        let bits = self
            .builder
            .ins()
            .bitcast(types::I64, MemFlagsData::new(), r);
        self.set_xmm_lo(dst_idx, bits);
        Ok(())
    }

    /// SQRTSS - scalar single-precision square root; bits[127:32] of the
    /// destination are preserved.
    pub(super) fn handle_sqrtss(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "sqrtss")?;
        let src_bits = self.read_scalar_f32_bits(instruction, 1, "sqrtss")?;
        let x = self
            .builder
            .ins()
            .bitcast(types::F32, MemFlagsData::new(), src_bits);
        let x = self.fp_operand(x);
        let nan = self.generated_nan();
        let nearest = fp_sqrt_x86(nan, &mut self.builder, x);
        let r = self.round_sqrt(x, nearest);
        let bits = self
            .builder
            .ins()
            .bitcast(types::I32, MemFlagsData::new(), r);
        self.merge_xmm_dword0(dst_idx, bits);
        Ok(())
    }

    /// SQRTPD - packed double-precision square root of both 64-bit lanes of the
    /// source into the destination.
    pub(super) fn handle_sqrtpd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_packed_fp_vec(instruction, "sqrtpd", false, PackedFpOp::Sqrt)? {
            return Ok(());
        }
        let dst_idx = self.xmm_operand_index(instruction, 0, "sqrtpd")?;
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        // Unary op as a binary one ignoring its second argument.
        let nan = self.generated_nan();
        let daz = self.mxcsr_daz();
        let sqrt = move |s: &mut Lifter<'a>, x: Value, _y: Value| {
            let x = fp_input(&mut s.builder, daz, x);
            let nearest = fp_sqrt_x86(nan, &mut s.builder, x);
            s.round_sqrt(x, nearest)
        };
        let res_lo = self.f64_bits_arith(src_lo, src_lo, &sqrt);
        let res_hi = self.f64_bits_arith(src_hi, src_hi, &sqrt);
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// SQRTPS - packed single-precision square root of all four lanes of the
    /// source into the destination.
    pub(super) fn handle_sqrtps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        if self.try_packed_fp_vec(instruction, "sqrtps", true, PackedFpOp::Sqrt)? {
            return Ok(());
        }
        let dst_idx = self.xmm_operand_index(instruction, 0, "sqrtps")?;
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        let nan = self.generated_nan();
        let daz = self.mxcsr_daz();
        let sqrt = move |s: &mut Lifter<'a>, x: Value, _y: Value| {
            let x = fp_input(&mut s.builder, daz, x);
            let nearest = fp_sqrt_x86(nan, &mut s.builder, x);
            s.round_sqrt(x, nearest)
        };
        let res_lo = self.f32_pair_arith(src_lo, src_lo, &sqrt);
        let res_hi = self.f32_pair_arith(src_hi, src_hi, &sqrt);
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    pub(super) fn round_fp(&mut self, mode: RoundMode, daz: Value, x: Value, suppress: bool) -> Value {
        let x = fp_input(&mut self.builder, daz, x);
        let (signaling, _) = self.fp_classes(x);
        self.mxcsr_raise(signaling, 1);
        let rounded = apply_round(&mut self.builder, mode, x);
        if !suppress {
            let below = self.builder.ins().fcmp(FloatCC::LessThan, x, rounded);
            let above = self.builder.ins().fcmp(FloatCC::LessThan, rounded, x);
            let changed = self.builder.ins().bor(below, above);
            self.mxcsr_raise(changed, 1 << 5);
        }
        rounded
    }

    /// ROUNDSD / ROUNDSS / ROUNDPD / ROUNDPS - SSE4.1 rounding with an immediate mode or MXCSR.RC;
    /// scalar forms preserve upper bits like `SQRTSD`/`SQRTSS`.
    pub(super) fn handle_roundsd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "roundsd")?;
        let daz = self.mxcsr_daz();
        let suppress = instruction.immediate8() & 8 != 0;
        let mode = self.round_mode(instruction.immediate8());
        let src_bits = self.read_scalar_f64_bits(instruction, 1)?;
        let x = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlagsData::new(), src_bits);
        let r = self.round_fp(mode, daz, x, suppress);
        let bits = self
            .builder
            .ins()
            .bitcast(types::I64, MemFlagsData::new(), r);
        self.set_xmm_lo(dst_idx, bits);
        Ok(())
    }

    /// ROUNDSS - see [`Self::handle_roundsd`]; bits[127:32] are preserved.
    pub(super) fn handle_roundss(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "roundss")?;
        let daz = self.mxcsr_daz();
        let suppress = instruction.immediate8() & 8 != 0;
        let mode = self.round_mode(instruction.immediate8());
        let src_bits = self.read_scalar_f32_bits(instruction, 1, "roundss")?;
        let x = self
            .builder
            .ins()
            .bitcast(types::F32, MemFlagsData::new(), src_bits);
        let r = self.round_fp(mode, daz, x, suppress);
        let bits = self
            .builder
            .ins()
            .bitcast(types::I32, MemFlagsData::new(), r);
        self.merge_xmm_dword0(dst_idx, bits);
        Ok(())
    }

    /// ROUNDPD - both 64-bit lanes, see [`Self::handle_roundsd`].
    pub(super) fn handle_roundpd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let daz = self.mxcsr_daz();
        let suppress = instruction.immediate8() & 8 != 0;
        let mode = self.round_mode(instruction.immediate8());
        if self.try_packed_round_spec(instruction, "roundpd", false, mode, daz)? {
            return Ok(());
        }
        let dst_idx = self.xmm_operand_index(instruction, 0, "roundpd")?;
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        let round = |s: &mut Lifter<'a>, x: Value, _y: Value| s.round_fp(mode, daz, x, suppress);
        let res_lo = self.f64_bits_arith(src_lo, src_lo, &round);
        let res_hi = self.f64_bits_arith(src_hi, src_hi, &round);
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// ROUNDPS - all four 32-bit lanes, see [`Self::handle_roundsd`].
    pub(super) fn handle_roundps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let daz = self.mxcsr_daz();
        let suppress = instruction.immediate8() & 8 != 0;
        let mode = self.round_mode(instruction.immediate8());
        if self.try_packed_round_spec(instruction, "roundps", true, mode, daz)? {
            return Ok(());
        }
        let dst_idx = self.xmm_operand_index(instruction, 0, "roundps")?;
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;
        let round = |s: &mut Lifter<'a>, x: Value, _y: Value| s.round_fp(mode, daz, x, suppress);
        let res_lo = self.f32_pair_arith(src_lo, src_lo, &round);
        let res_hi = self.f32_pair_arith(src_hi, src_hi, &round);
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// UCOMISS / COMISS - the single-precision twin of [`Self::handle_ucomisd`]:
    /// compare the low scalar floats and set ZF/PF/CF, clearing OF/SF/AF.
    pub(super) fn handle_ucomiss(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "ucomiss")?;
        let a_lo = self.get_xmm_lo(dst_idx);
        let a_bits = self.builder.ins().ireduce(types::I32, a_lo);
        let b_bits = self.read_scalar_f32_bits(instruction, 1, "ucomiss")?;

        let a = self
            .builder
            .ins()
            .bitcast(types::F32, MemFlagsData::new(), a_bits);
        let b = self
            .builder
            .ins()
            .bitcast(types::F32, MemFlagsData::new(), b_bits);

        self.sse_compare_flags(instruction.mnemonic(), a, b)
    }

    /// Read an `r/m32` or `r/m64` integer source for `CVTSI2S*`.
    fn read_int32_or_64_src(
        &mut self,
        instruction: &Instruction,
        op_index: u32,
        who: &str,
    ) -> crate::Result<Value> {
        let src = match self.operand_kind(instruction, op_index) {
            OpKind::Register => {
                let reg = self.operand_register(instruction, op_index);
                self.get_reg_val(reg)?
            }
            OpKind::Memory => {
                let ty = match instruction.memory_size().size() {
                    4 => types::I32,
                    8 => types::I64,
                    other => {
                        return Err(MicroliftError::UnsupportedInstruction {
                            mnemonic: format!("{}-mem-size-{}", who, other),
                        });
                    }
                };
                let ptr = self.get_mem_ptr(instruction, op_index)?;
                self.builder.ins().load(ty, self.guest_flags, ptr, 0)
            }
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("{}-src-{:?}", who, other),
                });
            }
        };

        let src_ty = self.builder.func.dfg.value_type(src);
        if src_ty != types::I32 && src_ty != types::I64 {
            return Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("{}-src-width-{}", who, src_ty.bits()),
            });
        }
        Ok(src)
    }

    /// CVTSI2SD - convert a signed integer to a scalar double-precision float.
    ///
    /// - `CVTSI2SD xmm, r/m32`: `dst[63:0] = (f64)(i32)src`
    /// - `CVTSI2SD xmm, r/m64` (REX.W): `dst[63:0] = (f64)(i64)src`
    ///
    /// Bits [127:64] of the destination are preserved.
    pub(super) fn handle_cvtsi2sd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "cvtsi2sd")?;
        let src = self.read_int32_or_64_src(instruction, 1, "cvtsi2sd")?;
        let rc = self.mxcsr_rc();
        let bits = self.signed_to_float_bits(src, types::F64, rc);
        self.set_xmm_lo(dst_idx, bits);
        Ok(())
    }

    /// CVTSD2SI / CVTTSD2SI - convert a scalar double-precision float to a
    /// signed integer, rounding to nearest-even or truncating toward zero.
    ///
    /// The double-precision twin of [`Self::handle_cvtss2si`].
    pub(super) fn handle_cvtsd2si(
        &mut self,
        instruction: &Instruction,
        truncate: bool,
    ) -> crate::Result<()> {
        let who = if truncate { "cvttsd2si" } else { "cvtsd2si" };
        self.scalar_fp_to_si(instruction, types::F64, truncate, who)
    }

    /// CVTSS2SD - widen the source's low single to a double in `dst[63:0]`;
    /// bits[127:64] of the destination are preserved.
    pub(super) fn handle_cvtss2sd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "cvtss2sd")?;
        let src_bits = self.read_scalar_f32_bits(instruction, 1, "cvtss2sd")?;
        let bits = self.f32_bits_to_f64_bits(src_bits);
        self.set_xmm_lo(dst_idx, bits);
        Ok(())
    }

    /// CVTSD2SS - narrow the source's low double to a single in `dst[31:0]`;
    /// bits[127:32] of the destination are preserved.
    pub(super) fn handle_cvtsd2ss(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "cvtsd2ss")?;
        let src_bits = self.read_scalar_f64_bits(instruction, 1)?;
        let rc = self.mxcsr_rc();
        let bits = self.f64_bits_to_f32_bits(src_bits, rc);
        self.merge_xmm_dword0(dst_idx, bits);
        Ok(())
    }


    /// Split a 64-bit XMM half into its two dwords, as `I32` values.
    pub(super) fn split_dwords(&mut self, half: Value) -> (Value, Value) {
        let d0 = self.builder.ins().ireduce(types::I32, half);
        let upper = self.builder.ins().ushr_imm_u(half, 32);
        let d1 = self.builder.ins().ireduce(types::I32, upper);
        (d0, d1)
    }

    /// Pack two `I32` dwords into a 64-bit XMM half (`d0` becomes bits[31:0]).
    pub(super) fn pack_dwords(&mut self, d0: Value, d1: Value) -> Value {
        let d0 = self.builder.ins().uextend(types::I64, d0);
        let d1 = self.builder.ins().uextend(types::I64, d1);
        let d1 = self.builder.ins().ishl_imm_u(d1, 32);
        self.builder.ins().bor(d0, d1)
    }

    /// Convert one float (`F32`/`F64`) to a signed integer (`I32`/`I64`) with x86's out-of-range behaviour:
    /// NaN, infinity or out of range gives the *integer indefinite* (`INT_MIN`). `fcvt_to_sint_sat` already does so on the negative
    /// side, so only `UnorderedOrGreaterThanOrEqual` against `2^(width-1)` is patched.
    /// `truncate` selects `CVTT*`; plain `CVT*` rounds per MXCSR.RC.
    fn fp_to_sint_x86(&mut self, x: Value, ty: Type, truncate: bool) -> Value {
        let src_ty = self.builder.func.dfg.value_type(x);
        let x = self.fp_operand(x);
        let source = x;
        let x = if truncate {
            self.builder.ins().trunc(x)
        } else {
            let mode = self.mxcsr_round_mode();
            apply_round(&mut self.builder, mode, x)
        };

        let sat = self.builder.ins().fcvt_to_sint_sat(ty, x);
        let (limit_f, indefinite) = if ty == types::I32 {
            (2147483648.0f64, i32::MIN as u32 as i64)
        } else {
            (9223372036854775808.0f64, i64::MIN)
        };
        let limit = if src_ty == types::F32 {
            self.builder.ins().f32const(limit_f as f32)
        } else {
            self.builder.ins().f64const(limit_f)
        };

        let invalid = self
            .builder
            .ins()
            .fcmp(FloatCC::UnorderedOrGreaterThanOrEqual, x, limit);
        let min = self.builder.ins().fneg(limit);
        let below = self.builder.ins().fcmp(FloatCC::LessThan, x, min);
        let invalid = self.builder.ins().bor(invalid, below);
        let fractional = self.builder.ins().fcmp(FloatCC::NotEqual, source, x);
        let inexact = self.builder.ins().band_not(fractional, invalid);
        self.mxcsr_raise(invalid, 1);
        self.mxcsr_raise(inexact, 1 << 5);
        let indefinite = self.builder.ins().iconst(ty, indefinite);
        self.builder.ins().select(invalid, indefinite, sat)
    }

    /// Shared body of `CVT[T]SS2SI` / `CVT[T]SD2SI`: convert the source's low
    /// scalar float to the GPR destination's width.
    fn scalar_fp_to_si(
        &mut self,
        instruction: &Instruction,
        src_ty: Type,
        truncate: bool,
        who: &str,
    ) -> crate::Result<()> {
        let dst_reg = self.operand_register(instruction, 0);
        let ty = match dst_reg.size() {
            4 => types::I32,
            8 => types::I64,
            other => {
                return Err(MicroliftError::UnsupportedInstruction {
                    mnemonic: format!("{}-dst-size-{}", who, other),
                });
            }
        };

        let src_bits = if src_ty == types::F32 {
            self.read_scalar_f32_bits(instruction, 1, who)?
        } else {
            self.read_scalar_f64_bits(instruction, 1)?
        };
        let x = self
            .builder
            .ins()
            .bitcast(src_ty, MemFlagsData::new(), src_bits);

        let res = self.fp_to_sint_x86(x, ty, truncate);
        self.set_reg_val(dst_reg, res)
    }

    /// Correct a nearest conversion by one representable magnitude for directed rounding.
    /// The sign bit is unchanged, including when a tiny negative value rounds to zero.
    fn directed_float_bits(
        &mut self, bits: Value, rc: Value, negative: Value, too_large: Value, too_small: Value,
    ) -> Value {
        let down = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 1);
        let up = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 2);
        let trunc = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 3);
        let away = self.builder.ins().select(negative, down, up);
        let toward = self.builder.ins().select(negative, up, down);
        let toward = self.builder.ins().bor(toward, trunc);
        let increment = self.builder.ins().band(too_small, away);
        let decrement = self.builder.ins().band(too_large, toward);
        let ty = self.builder.func.dfg.value_type(bits);
        let increment = self.builder.ins().uextend(ty, increment);
        let decrement = self.builder.ins().uextend(ty, decrement);
        let larger = self.builder.ins().iadd(bits, increment);
        self.builder.ins().isub(larger, decrement)
    }

    /// Convert the `f64` in `bits` (`I64`) to an `f32`'s `I32` bit pattern.
    fn f64_bits_to_f32_bits(&mut self, bits: Value, rc: Value) -> Value {
        let x = self
            .builder
            .ins()
            .bitcast(types::F64, MemFlagsData::new(), bits);
        let x = self.fp_operand(x);
        let (signaling, denormal) = self.fp_classes(x);
        self.mxcsr_raise(signaling, 1);
        self.mxcsr_raise(denormal, 2);
        let r = self.builder.ins().fdemote(types::F32, x);
        let rounded = self.builder.ins().fpromote(types::F64, r);
        let rounded = self.builder.ins().fabs(rounded);
        let magnitude = self.builder.ins().fabs(x);
        let large = self.builder.ins().fcmp(FloatCC::GreaterThan, rounded, magnitude);
        let small = self.builder.ins().fcmp(FloatCC::LessThan, rounded, magnitude);
        let neg = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, bits, 0);
        let bits = self.builder.ins().bitcast(types::I32, MemFlagsData::new(), r);
        let bits = self.directed_float_bits(bits, rc, neg, large, small);
        let inexact = self.builder.ins().bor(large, small);
        self.mxcsr_raise(inexact, 1 << 5);

        // Test tininess after rounding to 24 bits with an unrestricted exponent.
        // Immediately below 2^-126, that format has a spacing of 2^-150.
        let min = f64::from(f32::MIN_POSITIVE);
        let nearest_edge = self.builder.ins().f64const(min - 2f64.powi(-151));
        let away_edge = self.builder.ins().f64const(min - 2f64.powi(-150));
        let min = self.builder.ins().f64const(min);
        let near_tiny = self.builder.ins().fcmp(FloatCC::LessThan, magnitude, nearest_edge);
        let away_tiny = self.builder.ins().fcmp(FloatCC::LessThanOrEqual, magnitude, away_edge);
        let toward_tiny = self.builder.ins().fcmp(FloatCC::LessThan, magnitude, min);
        let down = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 1);
        let up = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 2);
        let away = self.builder.ins().select(neg, down, up);
        let nearest = self.builder.ins().icmp_imm_s(IntCC::Equal, rc, 0);
        let tiny = self.builder.ins().select(away, away_tiny, toward_tiny);
        let tiny = self.builder.ins().select(nearest, near_tiny, tiny);
        let zero = self.builder.ins().f64const(0.0);
        let nonzero = self.builder.ins().fcmp(FloatCC::GreaterThan, magnitude, zero);
        let tiny = self.builder.ins().band(tiny, nonzero);
        let underflow = self.builder.ins().band(tiny, inexact);
        self.mxcsr_raise(underflow, 1 << 4);

        // A directed overflow can return the largest finite number.
        let limit = self.builder.ins().f64const(2f64.powi(128));
        let exceeds = self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, magnitude, limit);
        let abs = self.builder.ins().band_imm_u(bits, 0x7fff_ffff);
        let infinite = self.builder.ins().icmp_imm_u(IntCC::Equal, abs, 0x7f80_0000);
        let overflow = self.builder.ins().bor(exceeds, infinite);
        let overflow = self.builder.ins().band(inexact, overflow);
        self.mxcsr_raise(overflow, 1 << 3);
        let mxcsr = self.mxcsr_value();
        let flush_mask = (1 << 15) | (1 << 11);
        let mode = self.builder.ins().band_imm_u(mxcsr, flush_mask);
        let flush = self.builder.ins().icmp_imm_s(IntCC::Equal, mode, flush_mask);
        let flush = self.builder.ins().band(flush, tiny);
        self.mxcsr_raise(flush, 0x30); // Underflow and precision, even for an exact subnormal.
        let sign = self.builder.ins().band_imm_u(bits, 1 << 31);
        self.builder.ins().select(flush, sign, bits)
    }

    /// Convert the `f32` in `bits` (`I32`) to an `f64`'s `I64` bit pattern.
    fn f32_bits_to_f64_bits(&mut self, bits: Value) -> Value {
        let x = self
            .builder
            .ins()
            .bitcast(types::F32, MemFlagsData::new(), bits);
        let x = self.fp_operand(x);
        let (signaling, denormal) = self.fp_classes(x);
        self.mxcsr_raise(signaling, 1);
        self.mxcsr_raise(denormal, 2);
        let r = self.builder.ins().fpromote(types::F64, x);
        self.builder
            .ins()
            .bitcast(types::I64, MemFlagsData::new(), r)
    }

    /// Read the low 64 bits of the `xmm/m64` source of `CVTPS2PD`/`CVTDQ2PD`, which touch only 8 bytes of memory.
    fn read_low_qword_src(&mut self, instruction: &Instruction, who: &str) -> crate::Result<Value> {
        match self.operand_kind(instruction, 1) {
            OpKind::Register => {
                let idx = self.xmm_operand_index(instruction, 1, who)?;
                Ok(self.get_xmm_lo(idx))
            }
            OpKind::Memory => {
                let ptr = self.get_mem_ptr(instruction, 1)?;
                Ok(self
                    .builder
                    .ins()
                    .load(types::I64, self.guest_flags, ptr, 0))
            }
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("{}-src-{:?}", who, other),
            }),
        }
    }

    /// [`Self::read_low_qword_src`] as a 128-bit vector (quadword in lane 0, lane 1 zeroed); avoids a full `m128` load.
    fn read_low_qword_src_vec(
        &mut self,
        instruction: &Instruction,
        who: &str,
    ) -> crate::Result<Value> {
        match self.operand_kind(instruction, 1) {
            OpKind::Register => {
                let idx = self.xmm_operand_index(instruction, 1, who)?;
                Ok(self.get_xmm_vec(idx))
            }
            _ => {
                let q = self.read_low_qword_src(instruction, who)?;
                Ok(self.builder.ins().scalar_to_vector(types::I64X2, q))
            }
        }
    }

    /// CVTPD2PS - narrow two packed doubles to two singles in `dst[63:0]`; unlike scalar `CVTSD2SS`, bits[127:64] are **zeroed**.
    pub(super) fn handle_cvtpd2ps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "cvtpd2ps")?;

        let rc = self.mxcsr_rc();
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let d0 = self.f64_bits_to_f32_bits(src_lo, rc);
        let d1 = self.f64_bits_to_f32_bits(src_hi, rc);
        let res_lo = self.pack_dwords(d0, d1);
        let zero = self.builder.ins().iconst(types::I64, 0);

        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, zero);
        Ok(())
    }

    /// CVTPS2PD - widen the two singles in the source's low 64 bits (`xmm/m64`)
    /// to two doubles filling the whole destination.
    pub(super) fn handle_cvtps2pd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "cvtps2pd")?;

        if self.vec_mode() {
            let src = self.read_low_qword_src_vec(instruction, "cvtps2pd")?;
            let x = self.vec_bitcast(src, types::F32X4);
            let x = self.fp_operand(x);
            // Only the low two singles participate, even for a register source.
            for i in 0..2 {
                let lane = self.builder.ins().extractlane(x, i);
                let (signaling, denormal) = self.fp_classes(lane);
                self.mxcsr_raise(signaling, 1);
                self.mxcsr_raise(denormal, 2);
            }
            let f = self.builder.ins().fvpromote_low(x);
            let r = self.vec_bitcast(f, types::I64X2);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let src = self.read_low_qword_src(instruction, "cvtps2pd")?;
        let (s0, s1) = self.split_dwords(src);

        let res_lo = self.f32_bits_to_f64_bits(s0);
        let res_hi = self.f32_bits_to_f64_bits(s1);

        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// CVTDQ2PS - convert four packed signed dwords to four singles.
    pub(super) fn handle_cvtdq2ps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "cvtdq2ps")?;

        let rc = self.mxcsr_rc();
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let mut halves = [src_lo, src_hi];
        for half in &mut halves {
            let (a, b) = self.split_dwords(*half);
            let a = self.signed_to_float_bits(a, types::F32, rc);
            let b = self.signed_to_float_bits(b, types::F32, rc);
            *half = self.pack_dwords(a, b);
        }

        self.set_xmm_lo(dst_idx, halves[0]);
        self.set_xmm_hi(dst_idx, halves[1]);
        Ok(())
    }

    /// CVTPS2DQ / CVTTPS2DQ - convert four packed singles to four signed dwords,
    /// rounding to nearest-even or truncating toward zero.
    pub(super) fn handle_cvtps2dq(
        &mut self,
        instruction: &Instruction,
        truncate: bool,
    ) -> crate::Result<()> {
        let who = if truncate { "cvttps2dq" } else { "cvtps2dq" };
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;

        if self.vec_mode() {
            let src = self.read_xmm_src_vec(instruction, 1)?;
            let x = self.vec_bitcast(src, types::F32X4);
            let r = self.vec_fp_to_sint_x86(x, types::I32X4, truncate);
            let r = self.vec_bitcast(r, types::I64X2);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let mut halves = [src_lo, src_hi];
        for half in &mut halves {
            let (a, b) = self.split_dwords(*half);
            let a = self.f32_bits_to_sint32(a, truncate);
            let b = self.f32_bits_to_sint32(b, truncate);
            *half = self.pack_dwords(a, b);
        }

        self.set_xmm_lo(dst_idx, halves[0]);
        self.set_xmm_hi(dst_idx, halves[1]);
        Ok(())
    }

    /// Convert the `f32` bit pattern in `bits` (an `I32`) to a signed `I32`.
    fn f32_bits_to_sint32(&mut self, bits: Value, truncate: bool) -> Value {
        let x = self
            .builder
            .ins()
            .bitcast(types::F32, MemFlagsData::new(), bits);
        self.fp_to_sint_x86(x, types::I32, truncate)
    }

    /// CVTDQ2PD - convert the two signed dwords in the source's low 64 bits
    /// (`xmm/m64`) to two doubles filling the whole destination.
    pub(super) fn handle_cvtdq2pd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "cvtdq2pd")?;

        if self.vec_mode() {
            let src = self.read_low_qword_src_vec(instruction, "cvtdq2pd")?;
            let a = self.vec_bitcast(src, types::I32X4);
            // Widen the low two dwords first: `fcvt_from_sint` is lane-preserving.
            let w = self.builder.ins().swiden_low(a);
            let f = self.builder.ins().fcvt_from_sint(types::F64X2, w);
            let r = self.vec_bitcast(f, types::I64X2);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let src = self.read_low_qword_src(instruction, "cvtdq2pd")?;
        let (s0, s1) = self.split_dwords(src);

        let mut out = [s0, s1];
        for v in &mut out {
            let f = self.builder.ins().fcvt_from_sint(types::F64, *v);
            *v = self
                .builder
                .ins()
                .bitcast(types::I64, MemFlagsData::new(), f);
        }

        self.set_xmm_lo(dst_idx, out[0]);
        self.set_xmm_hi(dst_idx, out[1]);
        Ok(())
    }

    /// CVTPD2DQ / CVTTPD2DQ - convert two packed doubles to two signed dwords in `dst[63:0]` (nearest-even / truncating);
    /// bits[127:64] are zeroed, as in [`Self::handle_cvtpd2ps`].
    pub(super) fn handle_cvtpd2dq(
        &mut self,
        instruction: &Instruction,
        truncate: bool,
    ) -> crate::Result<()> {
        let who = if truncate { "cvttpd2dq" } else { "cvtpd2dq" };
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let mut out = [src_lo, src_hi];
        for v in &mut out {
            let x = self
                .builder
                .ins()
                .bitcast(types::F64, MemFlagsData::new(), *v);
            *v = self.fp_to_sint_x86(x, types::I32, truncate);
        }
        let res_lo = self.pack_dwords(out[0], out[1]);
        let zero = self.builder.ins().iconst(types::I64, 0);

        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, zero);
        Ok(())
    }

    /// The comparison predicate of a `CMP*` `imm8` as a Cranelift condition; the negated predicates are true for unordered operands.
    fn cmp_predicate(imm: u8) -> FloatCC {
        match imm & 0b111 {
            0 => FloatCC::Equal,                         // EQ  (ordered)
            1 => FloatCC::LessThan,                      // LT  (ordered)
            2 => FloatCC::LessThanOrEqual,               // LE  (ordered)
            3 => FloatCC::Unordered,                     // UNORD
            4 => FloatCC::NotEqual,                      // NEQ (unordered)
            5 => FloatCC::UnorderedOrGreaterThanOrEqual, // NLT
            6 => FloatCC::UnorderedOrGreaterThan,        // NLE
            _ => FloatCC::Ordered,                       // ORD
        }
    }

    /// The `CMP*` lane op: all-ones when the predicate holds, else zero; the mask is bitcast to a float to reuse the shared lane plumbing.
    fn fp_cmp_mask(cc: FloatCC, daz: Value) -> impl Fn(&mut Lifter<'a>, Value, Value) -> Value {
        move |s, x, y| {
            let b = &mut s.builder;
            let x = fp_input(b, daz, x);
            let y = fp_input(b, daz, y);
            s.compare_exceptions(x, y, Self::signaling_predicate(cc));
            let b = &mut s.builder;
            let fty = b.func.dfg.value_type(x);
            let ity = if fty == types::F32 {
                types::I32
            } else {
                types::I64
            };
            let c = b.ins().fcmp(cc, x, y);
            let ones = b.ins().iconst(ity, -1);
            let zeros = b.ins().iconst(ity, 0);
            let mask = b.ins().select(c, ones, zeros);
            b.ins().bitcast(fty, MemFlagsData::new(), mask)
        }
    }

    /// CMPPS - packed single-precision compare; each lane becomes all-ones or
    /// all-zeros according to the `imm8` predicate.
    pub(super) fn handle_cmpps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let cc = Self::cmp_predicate(instruction.immediate8());
        if self.try_packed_fp_vec(instruction, "cmpps", true, PackedFpOp::Cmp(cc))? {
            return Ok(());
        }
        let daz = self.mxcsr_daz();
        self.packed_single_arith(instruction, "cmpps", Self::fp_cmp_mask(cc, daz))
    }

    /// CMPPD - packed double-precision compare.
    pub(super) fn handle_cmppd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let cc = Self::cmp_predicate(instruction.immediate8());
        if self.try_packed_fp_vec(instruction, "cmppd", false, PackedFpOp::Cmp(cc))? {
            return Ok(());
        }
        let daz = self.mxcsr_daz();
        self.packed_double_arith(instruction, "cmppd", Self::fp_cmp_mask(cc, daz))
    }

    /// CMPSS - scalar single-precision compare; bits[127:32] of the destination
    /// are preserved.
    pub(super) fn handle_cmpss(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let cc = Self::cmp_predicate(instruction.immediate8());
        let daz = self.mxcsr_daz();
        self.scalar_single_arith(instruction, "cmpss", Self::fp_cmp_mask(cc, daz))
    }

    /// CMPSD (SSE2 form) - scalar double-precision compare; the high 64 bits of
    /// the destination are preserved.
    pub(super) fn handle_cmpsd_sse(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let cc = Self::cmp_predicate(instruction.immediate8());
        let daz = self.mxcsr_daz();
        self.scalar_double_arith(instruction, "cmpsd", Self::fp_cmp_mask(cc, daz))
    }

    /// SHUFPS - the destination's low two dwords are selected from the
    /// destination, its high two from the source, two `imm8` bits each.
    pub(super) fn handle_shufps(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "shufps")?;

        if self.vec_mode() {
            let imm = instruction.immediate8();
            let dst = self.get_xmm_vec(dst_idx);
            let src = self.read_xmm_src_vec(instruction, 1)?;
            // Low two dwords from the destination, high two from the source (lanes 4..7 in the cross-operand numbering).
            let mask = Self::lane_shuffle_mask(32, |j| {
                let sel = u32::from((imm >> (2 * j)) & 0b11);
                if j < 2 { sel } else { 4 + sel }
            });
            let r = self.vec_shuffle(dst, src, mask);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let (d0, d1) = self.split_dwords(dst_lo);
        let (d2, d3) = self.split_dwords(dst_hi);
        let (s0, s1) = self.split_dwords(src_lo);
        let (s2, s3) = self.split_dwords(src_hi);
        let d = [d0, d1, d2, d3];
        let s = [s0, s1, s2, s3];

        let imm = instruction.immediate8();
        let sel = |n: u8| ((imm >> (2 * n)) & 0b11) as usize;
        let (r0, r1, r2, r3) = (d[sel(0)], d[sel(1)], s[sel(2)], s[sel(3)]);

        let res_lo = self.pack_dwords(r0, r1);
        let res_hi = self.pack_dwords(r2, r3);
        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// SHUFPD - the destination's low quadword is selected from the destination
    /// by `imm8[0]`, its high quadword from the source by `imm8[1]`.
    pub(super) fn handle_shufpd(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let dst_idx = self.xmm_operand_index(instruction, 0, "shufpd")?;

        if self.vec_mode() {
            let imm = instruction.immediate8();
            let dst = self.get_xmm_vec(dst_idx);
            let src = self.read_xmm_src_vec(instruction, 1)?;
            // Low qword from the destination by imm[0], high from the source by imm[1] (lanes 2 and 3).
            let mask = Self::lane_shuffle_mask(64, |j| {
                if j == 0 {
                    u32::from(imm & 1)
                } else {
                    2 + u32::from((imm >> 1) & 1)
                }
            });
            let r = self.vec_shuffle(dst, src, mask);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let dst_lo = self.get_xmm_lo(dst_idx);
        let dst_hi = self.get_xmm_hi(dst_idx);
        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let imm = instruction.immediate8();
        let res_lo = if imm & 1 != 0 { dst_hi } else { dst_lo };
        let res_hi = if imm & 2 != 0 { src_hi } else { src_lo };

        self.set_xmm_lo(dst_idx, res_lo);
        self.set_xmm_hi(dst_idx, res_hi);
        Ok(())
    }

    /// PSHUFLW / PSHUFHW - shuffle the four words of one half of `xmm2/m128`
    /// into the same half of `xmm1` (two `imm8` bits per destination word); the
    /// other half is copied through unchanged.
    pub(super) fn handle_pshuflhw(
        &mut self,
        instruction: &Instruction,
        high: bool,
    ) -> crate::Result<()> {
        let who = if high { "pshufhw" } else { "pshuflw" };
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;

        if self.vec_mode() {
            let imm = instruction.immediate8();
            let src = self.read_xmm_src_vec(instruction, 1)?;
            // Only the shuffled half is permuted; the other is copied from operand `a`.
            let base = if high { 4 } else { 0 };
            let mask = Self::lane_shuffle_mask(16, |j| {
                if (j >= 4) == high {
                    base + u32::from((imm >> (2 * (j - base))) & 0b11)
                } else {
                    j
                }
            });
            let r = self.vec_shuffle(src, src, mask);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let shuffled = if high { src_hi } else { src_lo };
        let words: Vec<Value> = (0..4)
            .map(|i| self.extract_lane(shuffled, i * 16, 16, false))
            .collect();

        let imm = instruction.immediate8();
        let mut acc = self.builder.ins().iconst(types::I64, 0);
        for out in 0..4u8 {
            let w = words[((imm >> (2 * out)) & 0b11) as usize];
            let placed = if out == 0 {
                w
            } else {
                self.builder.ins().ishl_imm_u(w, i64::from(out) * 16)
            };
            acc = self.builder.ins().bor(acc, placed);
        }

        if high {
            self.set_xmm_lo(dst_idx, src_lo);
            self.set_xmm_hi(dst_idx, acc);
        } else {
            self.set_xmm_lo(dst_idx, acc);
            self.set_xmm_hi(dst_idx, src_hi);
        }
        Ok(())
    }

    /// The `RCP*`/`RSQRT*` lane op, applied to the *source* lane `y` (the destination lane `x` is ignored).
    /// Hardware's approximation has relative error up to `1.5 * 2^-12`; the exact quotient here is within that but not bit-identical.
    /// The square root goes through [`fp_sqrt_x86`]: a negative lane *generates* the sign-set indefinite.
    fn fp_reciprocal(
        nan: GeneratedNan,
        sqrt: bool,
    ) -> impl Fn(&mut Lifter<'a>, Value, Value) -> Value {
        move |s, _x, y| {
            let b = &mut s.builder;
            let y = flush_subnormal(b, y);
            let y = if sqrt { fp_sqrt_x86(nan, b, y) } else { y };
            let one = b.ins().f32const(1.0);
            let result = b.ins().fdiv(one, y);
            if sqrt { result } else { flush_subnormal(b, result) }
        }
    }

    /// RCPPS / RSQRTPS - packed approximate reciprocal (of the square root) of
    /// all four single-precision lanes of the source.
    pub(super) fn handle_rcpps(
        &mut self,
        instruction: &Instruction,
        sqrt: bool,
    ) -> crate::Result<()> {
        let who = if sqrt { "rsqrtps" } else { "rcpps" };
        if self.try_packed_fp_vec(instruction, who, true, PackedFpOp::Rcp { sqrt })? {
            return Ok(());
        }
        let nan = self.generated_nan();
        self.packed_single_arith(instruction, who, Self::fp_reciprocal(nan, sqrt))
    }

    /// RCPSS / RSQRTSS - scalar approximate reciprocal (of the square root);
    /// bits[127:32] of the destination are preserved.
    pub(super) fn handle_rcpss(
        &mut self,
        instruction: &Instruction,
        sqrt: bool,
    ) -> crate::Result<()> {
        let who = if sqrt { "rsqrtss" } else { "rcpss" };
        let nan = self.generated_nan();
        self.scalar_single_arith(instruction, who, Self::fp_reciprocal(nan, sqrt))
    }

    /// MOVSLDUP / MOVSHDUP - duplicate the source's even (`sldup`) or odd
    /// (`shdup`) dwords: `[d0,d0,d2,d2]` or `[d1,d1,d3,d3]`.
    pub(super) fn handle_movsldup(
        &mut self,
        instruction: &Instruction,
        odd: bool,
    ) -> crate::Result<()> {
        let who = if odd { "movshdup" } else { "movsldup" };
        let dst_idx = self.xmm_operand_index(instruction, 0, who)?;

        if self.vec_mode() {
            let src = self.read_xmm_src_vec(instruction, 1)?;
            let mask = Self::lane_shuffle_mask(32, |j| (j & !1) + u32::from(odd));
            let r = self.vec_shuffle(src, src, mask);
            self.set_xmm_vec(dst_idx, r);
            return Ok(());
        }

        let (src_lo, src_hi) = self.read_xmm_src(instruction, 1)?;

        let mut halves = [src_lo, src_hi];
        for half in &mut halves {
            let (even, oddv) = self.split_dwords(*half);
            let d = if odd { oddv } else { even };
            *half = self.pack_dwords(d, d);
        }

        self.set_xmm_lo(dst_idx, halves[0]);
        self.set_xmm_hi(dst_idx, halves[1]);
        Ok(())
    }

    /// STMXCSR m32 (and AVX alias `VSTMXCSR`) - store `MXCSR` to memory; the register form is `#UD`, so a non-memory operand is rejected.
    pub(super) fn handle_stmxcsr(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let ctx = self.builder.use_var(self.state.context_ptr);
        let off = std::mem::offset_of!(RegisterContext, mxcsr) as i32;
        let mxcsr = self.ctx_load(types::I32, ctx, off);
        let ptr = self.mxcsr_mem_ptr(instruction, "stmxcsr")?;
        self.builder.ins().store(self.guest_flags, mxcsr, ptr, 0);
        Ok(())
    }

    /// LDMXCSR m32 (and AVX alias `VLDMXCSR`) - load `MXCSR` from memory; reserved bits 31:16 are dropped (no `#GP` modelled).
    /// Defined bits are stored verbatim; see [`RegisterContext::mxcsr`] for which the lifted arithmetic honours.
    pub(super) fn handle_ldmxcsr(&mut self, instruction: &Instruction) -> crate::Result<()> {
        let ptr = self.mxcsr_mem_ptr(instruction, "ldmxcsr")?;
        let val = self
            .builder
            .ins()
            .load(types::I32, self.guest_flags, ptr, 0);
        let val = self.builder.ins().band_imm_u(val, MXCSR_MASK as i64);
        let ctx = self.builder.use_var(self.state.context_ptr);
        let off = std::mem::offset_of!(RegisterContext, mxcsr) as i32;
        self.ctx_store(val, ctx, off);
        Ok(())
    }

    /// The single `m32` operand shared by `LDMXCSR`/`STMXCSR`.
    fn mxcsr_mem_ptr(&mut self, instruction: &Instruction, who: &str) -> crate::Result<Value> {
        match self.operand_kind(instruction, 0) {
            OpKind::Memory => self.get_mem_ptr(instruction, 0),
            other => Err(MicroliftError::UnsupportedInstruction {
                mnemonic: format!("{}-{:?}", who, other),
            }),
        }
    }
}
