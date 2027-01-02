//! Advanced SIMD on whole registers, under [`Spec::PackedSimd`]. The lane-by-lane expansion stays
//! authoritative: an operation or shape not handled here falls back to it.
//!
//! The upper half of a source is ignored by the 64-bit forms. They run at full width here, and
//! only clear the upper half of what they write.

use super::integer::{is_signed_long, is_upper_long, shift_count};
use super::*;
use crate::core::shuffle::lane_shuffle_mask;
use crate::core::specialize::Spec;
use cranelift::codegen::ir::ConstantData;

const REGISTER_BITS: u32 = 128;
const HALF_BITS: u32 = 64;

pub(super) fn full(ty: Type) -> Type {
    ty.by(REGISTER_BITS / ty.bits()).unwrap()
}

impl Shape {
    pub(super) fn bits(self) -> u32 {
        u32::from(self.lanes) * self.ty.bits()
    }
}

impl Lifter64<'_> {
    pub(super) fn packs_simd(&self) -> bool {
        self.state.v_hi.is_none() && self.config.specialization.allows(Spec::PackedSimd)
    }

    /// Permute the lanes of `a` and `b`, which number on from those of `a`.
    pub(super) fn permute(
        &mut self,
        a: Value,
        b: Value,
        ty: Type,
        pick: impl FnMut(u32) -> u32,
    ) -> Value {
        let mask = lane_shuffle_mask(ty.bits(), pick);
        let [a, b] = if a == b {
            [self.v_cast(a, types::I8X16); 2]
        } else {
            [a, b].map(|v| self.v_cast(v, types::I8X16))
        };
        let mask = self
            .builder
            .func
            .dfg
            .immediates
            .push(ConstantData::from(&mask[..]));
        let v = self.builder.ins().shuffle(a, b, mask);
        self.v_cast(v, full(ty))
    }

    pub(super) fn zip(&mut self, a: Value, b: Value, ty: Type, upper: bool) -> Value {
        let lanes = REGISTER_BITS / ty.bits();
        let from = if upper { lanes / 2 } else { 0 };
        self.permute(a, b, ty, |i| from + i / 2 + (i % 2) * lanes)
    }

    /// The even or odd lanes of `a`, then those of `b`.
    pub(super) fn unzip(&mut self, a: Value, b: Value, ty: Type, odd: bool) -> Value {
        self.permute(a, b, ty, |i| 2 * i + u32::from(odd))
    }

    /// The low half of `a` below that of `b`, in lanes of `ty`.
    pub(super) fn low_halves(&mut self, a: Value, b: Value, ty: Type) -> Value {
        let v = self.zip(a, b, types::I64, false);
        self.v_cast(v, full(ty))
    }

    /// `v` with its lanes moved down by `count`.
    fn lanes_down(&mut self, v: Value, ty: Type, count: u32) -> Value {
        let lanes = REGISTER_BITS / ty.bits();
        self.permute(v, v, ty, |i| (i + count) % lanes)
    }

    pub(super) fn broadcast_lane(&mut self, reg: u16, ty: Type, index: u8) -> Value {
        let v = self.packed(reg, full(ty));
        self.permute(v, v, ty, |_| index.into())
    }

    pub(super) fn splat_int(&mut self, ty: Type, value: i64) -> Value {
        let value = self.builder.ins().iconst(ty, value);
        self.builder.ins().splat(full(ty), value)
    }

    /// A register whose lower half is `reg`'s, for a reader that ignores the upper half.
    fn lower_half(&mut self, reg: u16, ty: Type) -> Value {
        let packed = full(ty);
        if let Some(low) = self.scalar_in(reg)
            && let Some(InstructionData::BinaryImm8 {
                opcode: ClifOpcode::Extractlane,
                arg,
                imm: 0,
            }) = self.definition(low)
            && self.builder.func.dfg.value_type(low).bits() == HALF_BITS
            && self.builder.func.dfg.value_type(arg).bits() == REGISTER_BITS
        {
            return self.v_cast(arg, packed);
        }
        self.packed(reg, packed)
    }

    /// The register a narrowing left the even or odd lanes of in the lower half of `reg`.
    fn narrowed_from(&mut self, reg: u16, ty: Type, odd: bool) -> Option<Value> {
        let low = self.lower_half(reg, ty);
        let InstructionData::Shuffle {
            args: [a, b], imm, ..
        } = self.definition(low)?
        else {
            return None;
        };
        let mask = lane_shuffle_mask(ty.bits(), |i| 2 * i + u32::from(odd));
        let dfg = &self.builder.func.dfg;
        (a == b && dfg.immediates.get(imm)?.as_slice() == &mask[..]).then_some(a)
    }

    pub(super) fn clear_upper(&mut self, v: Value) -> Value {
        let v = self.v_cast(v, types::F64X2);
        let low = self.builder.ins().extractlane(v, 0);
        self.builder.ins().scalar_to_vector(types::F64X2, low)
    }

    /// Write the low `bits` of `v`, half or all of the register.
    pub(super) fn put_sized(&mut self, reg: u16, v: Value, bits: u32) {
        let v = if bits == HALF_BITS {
            self.clear_upper(v)
        } else {
            v
        };
        self.put_packed(reg, v);
    }

    /// Every lane of a source operand, the element of a by-element form in all of them.
    pub(super) fn source(&mut self, op: Operand, ty: Type) -> Option<Value> {
        match op {
            SIMDRegisterElements(Size::D, reg, size) | SIMDRegister(size, reg)
                if scalar(size) == ty =>
            {
                Some(self.lower_half(reg, ty))
            }
            SIMDRegisterElements(_, reg, size) if scalar(size) == ty => {
                Some(self.packed(reg, full(ty)))
            }
            SIMDRegisterElementsLane(_, reg, size, index)
                if scalar(size) == ty && u32::from(index) * ty.bits() < REGISTER_BITS =>
            {
                Some(self.broadcast_lane(reg, ty, index))
            }
            Immediate(0) => Some(self.splat_int(ty, 0)),
            ImmediateDouble(d) if matches!(ty, types::I32 | types::I64) => {
                let bits = match ty {
                    types::I32 => i64::from((d as f32).to_bits()),
                    _ => d.to_bits() as i64,
                };
                Some(self.splat_int(ty, bits))
            }
            _ => None,
        }
    }

    /// Lift an integer, permutation or sign operation on whole registers, or return false.
    pub(super) fn packed_integer(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
        b: Operand,
        c: Operand,
    ) -> crate::Result<bool> {
        if !self.packs_simd() {
            return Ok(false);
        }
        let bits = dst.bits();
        let result = if matches!(op, ADDV | SADDLV | UADDLV | SMAXV | SMINV | UMAXV | UMINV) {
            return self.packed_reduction(op, dst, a);
        } else if bits != REGISTER_BITS && bits != HALF_BITS {
            None
        } else {
            match op {
                EXT | ZIP1 | ZIP2 | UZP1 | UZP2 | TRN1 | TRN2 | REV16 | REV32 | REV64 => {
                    self.packed_permutation(op, dst, a, b, c)?
                }
                ADDP | SMAXP | SMINP | UMAXP | UMINP => self.packed_pairs(op, dst, a, b)?,
                SADDLP | UADDLP | SADALP | UADALP => self.packed_long_pairs(op, dst, a),
                SDOT | UDOT => self.packed_dot(op, dst, a, b),
                XTN | XTN2 | SHRN | SHRN2 | RSHRN | RSHRN2 | ADDHN | ADDHN2 | SUBHN | SUBHN2
                | RADDHN | RADDHN2 | RSUBHN | RSUBHN2 => self.packed_narrow(op, dst, a, b)?,
                SHL | SLI | SRI | USHR | SSHR | SRSHR | URSHR | SSRA | USRA | SRSRA | URSRA => {
                    self.packed_shift(op, dst, a, shift_count(b)?)
                }
                _ if dst.ty != types::I8 && is_long(op) => self.packed_long(op, dst, a, b)?,
                _ => self.packed_lanewise(op, dst, a, b)?,
            }
        };
        let Some(result) = result else {
            return Ok(false);
        };
        self.put_sized(dst.reg, result, bits);
        Ok(true)
    }

    fn packed_lanewise(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
        b: Operand,
    ) -> crate::Result<Option<Value>> {
        let ty = dst.ty;
        let Some(x) = self.source(a, ty) else {
            return Ok(None);
        };
        let unary = match op {
            ABS => Some(self.builder.ins().iabs(x)),
            NEG => Some(self.builder.ins().ineg(x)),
            NOT => Some(self.builder.ins().bnot(x)),
            CNT if ty == types::I8 => Some(self.builder.ins().popcnt(x)),
            FNEG | FABS if matches!(ty, types::I32 | types::I64) => {
                let x = self.v_cast(x, full(float_lane_type(ty)));
                Some(if op == FNEG {
                    self.builder.ins().fneg(x)
                } else {
                    self.builder.ins().fabs(x)
                })
            }
            _ => None,
        };
        if unary.is_some() {
            return Ok(unary);
        }
        let Some(y) = self.source(b, ty) else {
            return Ok(None);
        };
        Ok(Some(match op {
            ADD | SUB | AND | ORR | EOR | BIC | ORN | BSL | BIT | BIF | SMAX | SMIN | UMAX
            | UMIN | SABD | UABD | SABA | UABA => self.binary(op, dst, 0, x, y)?,
            MUL | MLA | MLS if ty != types::I64 => self.binary(op, dst, 0, x, y)?,
            CMEQ => self.builder.ins().icmp(IntCC::Equal, x, y),
            CMGT => self.builder.ins().icmp(IntCC::SignedGreaterThan, x, y),
            CMGE => self
                .builder
                .ins()
                .icmp(IntCC::SignedGreaterThanOrEqual, x, y),
            CMLT => self.builder.ins().icmp(IntCC::SignedLessThan, x, y),
            CMLE => self.builder.ins().icmp(IntCC::SignedLessThanOrEqual, x, y),
            CMHI => self.builder.ins().icmp(IntCC::UnsignedGreaterThan, x, y),
            CMHS => self
                .builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, x, y),
            CMTST => {
                let common = self.builder.ins().band(x, y);
                let zero = self.splat_int(ty, 0);
                self.builder.ins().icmp(IntCC::NotEqual, common, zero)
            }
            URHADD => self.builder.ins().avg_round(x, y),
            // Halve without widening: x + y = 2(x & y) + (x ^ y) = 2(x | y) - (x ^ y),
            // and x - y = (x ^ y) - 2(~x & y).
            SHADD | UHADD | SRHADD | SHSUB | UHSUB => {
                let differ = self.builder.ins().bxor(x, y);
                let half = if matches!(op, UHADD | UHSUB) {
                    self.builder.ins().ushr_imm_u(differ, 1)
                } else {
                    self.builder.ins().sshr_imm_u(differ, 1)
                };
                match op {
                    SRHADD => {
                        let either = self.builder.ins().bor(x, y);
                        self.builder.ins().isub(either, half)
                    }
                    SHSUB | UHSUB => {
                        let borrowed = self.builder.ins().band_not(y, x);
                        self.builder.ins().isub(half, borrowed)
                    }
                    _ => {
                        let both = self.builder.ins().band(x, y);
                        self.builder.ins().iadd(both, half)
                    }
                }
            }
            _ => return Ok(None),
        }))
    }

    fn packed_shift(&mut self, op: Opcode, dst: Shape, a: Operand, amount: i64) -> Option<Value> {
        let ty = dst.ty;
        let width = i64::from(ty.bits());
        let x = self.source(a, ty)?;
        if op == SHL {
            return Some(self.builder.ins().ishl_imm_u(x, amount));
        }
        if matches!(op, SLI | SRI) {
            let (shifted, kept) = if op == SLI {
                let kept = (1u64 << amount).wrapping_sub(1) as i64;
                (self.builder.ins().ishl_imm_u(x, amount), kept)
            } else if amount == width {
                return Some(self.packed(dst.reg, full(ty)));
            } else {
                let kept = -1i64 << (width - amount);
                (self.builder.ins().ushr_imm_u(x, amount), kept)
            };
            let kept = self.splat_int(ty, kept);
            let prev = self.packed(dst.reg, full(ty));
            let prev = self.builder.ins().band(prev, kept);
            return Some(self.builder.ins().bor(prev, shifted));
        }
        // A64 allows shifts by the entire lane width. CLIF masks the shift count.
        let mut result = if matches!(op, SSHR | SRSHR | SSRA | SRSRA) {
            self.builder.ins().sshr_imm_u(x, amount.min(width - 1))
        } else if amount == width {
            self.splat_int(ty, 0)
        } else {
            self.builder.ins().ushr_imm_u(x, amount)
        };
        if matches!(op, SRSHR | URSHR | SRSRA | URSRA) {
            let last = self.builder.ins().ushr_imm_u(x, amount - 1);
            let one = self.splat_int(ty, 1);
            let round = self.builder.ins().band(last, one);
            result = self.builder.ins().iadd(result, round);
        }
        if matches!(op, SSRA | USRA | SRSRA | URSRA) {
            let prev = self.packed(dst.reg, full(ty));
            result = self.builder.ins().iadd(prev, result);
        }
        Some(result)
    }

    fn packed_permutation(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
        b: Operand,
        c: Operand,
    ) -> crate::Result<Option<Value>> {
        let ty = dst.ty;
        let Some(x) = self.source(a, ty) else {
            return Ok(None);
        };
        let group = match op {
            REV16 => Some(16),
            REV32 => Some(32),
            REV64 => Some(64),
            _ => None,
        };
        if let Some(group) = group {
            let last = group / ty.bits() - 1;
            return Ok(Some(self.permute(x, x, ty, |i| i ^ last)));
        }
        let Some(y) = self.source(b, ty) else {
            return Ok(None);
        };
        let half = dst.bits() == HALF_BITS;
        let lanes = REGISTER_BITS / ty.bits();
        Ok(Some(match op {
            ZIP2 if half => {
                let zipped = self.zip(x, y, ty, false);
                self.lanes_down(zipped, types::I64, 1)
            }
            ZIP1 | ZIP2 => self.zip(x, y, ty, op == ZIP2),
            TRN1 | TRN2 => {
                let odd = u32::from(op == TRN2);
                self.permute(x, y, ty, |i| (i & !1) + odd + (i % 2) * lanes)
            }
            _ => {
                // The sources of a 64-bit form are the halves of one register.
                let (x, y) = if half {
                    let both = self.low_halves(x, y, ty);
                    (both, both)
                } else {
                    (x, y)
                };
                if op == EXT {
                    let from = shift_count(c)? as u32;
                    self.permute(x, y, ty, |i| i + from)
                } else {
                    self.unzip(x, y, ty, op == UZP2)
                }
            }
        }))
    }

    fn packed_pairs(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
        b: Operand,
    ) -> crate::Result<Option<Value>> {
        let ty = dst.ty;
        let Some(x) = self.source(a, ty) else {
            return Ok(None);
        };
        // The scalar form adds the two halves of its only source.
        let y = if b == Nothing {
            Some(x)
        } else {
            self.source(b, ty)
        };
        let Some(y) = y else {
            return Ok(None);
        };
        let (x, y) = if dst.bits() == HALF_BITS && b != Nothing {
            let both = self.low_halves(x, y, ty);
            (both, both)
        } else {
            (x, y)
        };
        if op == ADDP && ty != types::I64 {
            return Ok(Some(self.builder.ins().iadd_pairwise(x, y)));
        }
        let even = self.unzip(x, y, ty, false);
        let odd = self.unzip(x, y, ty, true);
        Ok(Some(self.binary(op, dst, 0, even, odd)?))
    }

    /// `[low, high]` halves of `x`, extended to twice the lane width.
    fn widen(&mut self, x: Value, signed: bool, upper: bool) -> Value {
        match (signed, upper) {
            (true, false) => self.builder.ins().swiden_low(x),
            (true, true) => self.builder.ins().swiden_high(x),
            (false, false) => self.builder.ins().uwiden_low(x),
            (false, true) => self.builder.ins().uwiden_high(x),
        }
    }

    /// Sums of adjacent pairs of `x`, in lanes twice as wide.
    fn long_pairs(&mut self, x: Value, narrow: Type, signed: bool) -> Value {
        if narrow != types::I32 {
            let low = self.widen(x, signed, false);
            let high = self.widen(x, signed, true);
            return self.builder.ins().iadd_pairwise(low, high);
        }
        let x = self.v_cast(x, types::I64X2);
        let shift = i64::from(narrow.bits());
        let even = self.builder.ins().ishl_imm_u(x, shift);
        let [even, odd] = [even, x].map(|v| {
            if signed {
                self.builder.ins().sshr_imm_u(v, shift)
            } else {
                self.builder.ins().ushr_imm_u(v, shift)
            }
        });
        self.builder.ins().iadd(even, odd)
    }

    fn packed_long_pairs(&mut self, op: Opcode, dst: Shape, a: Operand) -> Option<Value> {
        let narrow = dst.ty.half_width()?;
        let x = self.source(a, narrow)?;
        let sums = self.long_pairs(x, narrow, matches!(op, SADDLP | SADALP));
        Some(if matches!(op, SADALP | UADALP) {
            let prev = self.packed(dst.reg, full(dst.ty));
            self.builder.ins().iadd(prev, sums)
        } else {
            sums
        })
    }

    /// Reduce every lane into lane zero.
    fn packed_reduction(&mut self, op: Opcode, dst: Shape, a: Operand) -> crate::Result<bool> {
        let src = Shape::decode(a)?;
        let mut v = self.packed(src.reg, full(src.ty));
        let mut lanes = u32::from(src.lanes);
        if matches!(op, SADDLV | UADDLV) {
            v = self.long_pairs(v, src.ty, op == SADDLV);
            lanes /= 2;
        }
        while lanes > 1 {
            lanes /= 2;
            v = if matches!(op, SMAXV | SMINV | UMAXV | UMINV) || dst.ty == types::I64 {
                let other = self.lanes_down(v, dst.ty, lanes);
                self.binary(op, dst, 0, v, other)?
            } else {
                self.builder.ins().iadd_pairwise(v, v)
            };
        }
        let result = match dst.ty {
            types::I32 | types::I64 => {
                let v = self.v_cast(v, full(float_lane_type(dst.ty)));
                self.builder.ins().extractlane(v, 0)
            }
            _ => self.builder.ins().extractlane(v, 0),
        };
        self.put_lanes(dst.reg, dst.ty, &[result]);
        Ok(true)
    }

    /// Keep products in 16 bits, then sum in 32 bits so no intermediate saturates.
    /// The AArch64 backend recognizes this tree as SDOT on DotProd targets.
    pub(super) fn dot_product(&mut self, a: Value, b: Value, acc: Value, signed: bool) -> Value {
        let [lo, hi] = [false, true].map(|upper| {
            let x = self.widen(a, signed, upper);
            let y = self.widen(b, signed, upper);
            let product = self.builder.ins().imul(x, y);
            let low = self.widen(product, signed, false);
            let high = self.widen(product, signed, true);
            self.builder.ins().iadd_pairwise(low, high)
        });
        let sum = self.builder.ins().iadd_pairwise(lo, hi);
        self.builder.ins().iadd(sum, acc)
    }

    fn packed_dot(&mut self, op: Opcode, dst: Shape, a: Operand, b: Operand) -> Option<Value> {
        let x = self.source(a, types::I8)?;
        let y = match b {
            SIMDRegisterElementsMultipleLane(_, reg, Size::B, index, 4) if index < 4 => {
                let v = self.broadcast_lane(reg, types::I32, index);
                self.v_cast(v, types::I8X16)
            }
            _ => self.source(b, types::I8)?,
        };
        let acc = self.packed(dst.reg, types::I32X4);
        Some(self.dot_product(x, y, acc, op == SDOT))
    }

    fn packed_narrow(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
        b: Operand,
    ) -> crate::Result<Option<Value>> {
        let src = Shape::decode(a)?;
        let width = i64::from(dst.ty.bits());
        let mut wide = self.packed(src.reg, full(src.ty));
        let shift = match op {
            XTN | XTN2 => 0,
            SHRN | SHRN2 | RSHRN | RSHRN2 => shift_count(b)?,
            _ => {
                let Some(y) = self.source(b, src.ty) else {
                    return Ok(None);
                };
                wide = if matches!(op, ADDHN | ADDHN2 | RADDHN | RADDHN2) {
                    self.builder.ins().iadd(wide, y)
                } else {
                    self.builder.ins().isub(wide, y)
                };
                width
            }
        };
        if matches!(op, RSHRN | RSHRN2 | RADDHN | RADDHN2 | RSUBHN | RSUBHN2) {
            let half = self.splat_int(src.ty, 1i64 << (shift - 1));
            wide = self.builder.ins().iadd(wide, half);
        }
        // Taking the upper half of each lane needs no shift.
        let upper = shift == width;
        if shift != 0 && !upper {
            wide = self.builder.ins().ushr_imm_u(wide, shift);
        }
        if dst.lanes == src.lanes {
            return Ok(Some(self.unzip(wide, wide, dst.ty, upper)));
        }
        Ok(Some(
            if let Some(first) = self.narrowed_from(dst.reg, dst.ty, upper) {
                self.unzip(first, wide, dst.ty, upper)
            } else {
                let narrowed = self.unzip(wide, wide, dst.ty, upper);
                let prev = self.packed(dst.reg, types::I64X2);
                self.low_halves(prev, narrowed, dst.ty)
            },
        ))
    }

    fn packed_long(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
        b: Operand,
    ) -> crate::Result<Option<Value>> {
        let (signed, upper) = (is_signed_long(op), is_upper_long(op));
        let narrow = dst.ty.half_width().unwrap();
        let wide_first = matches!(
            op,
            SADDW | SADDW2 | UADDW | UADDW2 | SSUBW | SSUBW2 | USUBW | USUBW2
        );
        let Some(x) = self.source(a, if wide_first { dst.ty } else { narrow }) else {
            return Ok(None);
        };
        let x = if wide_first {
            x
        } else {
            self.widen(x, signed, upper)
        };
        if matches!(op, SSHLL | SSHLL2 | USHLL | USHLL2 | SHLL | SHLL2) {
            let count = shift_count(b)?;
            return Ok(Some(if count == 0 {
                x
            } else {
                self.builder.ins().ishl_imm_u(x, count)
            }));
        }
        let Some(y) = self.source(b, narrow) else {
            return Ok(None);
        };
        let y = self.widen(y, signed, upper);
        self.combine_long(op, dst, 0, x, y).map(Some)
    }

    /// Consecutive memory in whole registers, the last of which may be a half.
    fn load_parts(&mut self, bits: u32, addr: Value) -> Vec<Value> {
        let flags = self.guest_flags;
        (0..bits.div_ceil(REGISTER_BITS))
            .map(|i| {
                let offset = (i * types::I64X2.bytes()) as i32;
                if bits - i * REGISTER_BITS >= REGISTER_BITS {
                    self.builder.ins().load(types::I64X2, flags, addr, offset)
                } else {
                    let v = self.builder.ins().load(types::F64, flags, addr, offset);
                    let v = self.builder.ins().scalar_to_vector(types::F64X2, v);
                    self.v_cast(v, types::I64X2)
                }
            })
            .collect()
    }

    /// The inverse of [`Self::load_parts`].
    fn store_parts(&mut self, parts: &[Value], bits: u32, addr: Value) {
        let flags = self.guest_flags;
        for (i, &part) in (0u32..).zip(parts) {
            let offset = (i * types::I64X2.bytes()) as i32;
            if bits - i * REGISTER_BITS >= REGISTER_BITS {
                let part = self.v_cast(part, types::I64X2);
                self.builder.ins().store(flags, part, addr, offset);
            } else {
                let part = self.v_cast(part, types::F64X2);
                let low = self.builder.ins().extractlane(part, 0);
                self.builder.ins().store(flags, low, addr, offset);
            }
        }
    }

    // FIXME (ACCURACY): the structure transfers below access whole registers, so an element is
    // only as atomic as the host makes a part of an access that is not aligned to its own size.

    /// `LD2` and `LD4` of `bits`-wide registers.
    pub(super) fn load_interleaved(&mut self, regs: &[u16], ty: Type, bits: u32, addr: Value) {
        let mut parts = self.load_parts(bits * regs.len() as u32, addr);
        // Separate by the lowest bit of the register number, then by the next.
        let rounds = regs.len().ilog2();
        for round in 1..=rounds {
            // The last round of half registers has one source for every two results.
            let sources = if bits == HALF_BITS && round == rounds {
                1
            } else {
                2
            };
            let mut separated = [Vec::new(), Vec::new()];
            for group in parts.chunks(sources) {
                let (a, b) = (group[0], group[sources - 1]);
                separated[0].push(self.unzip(a, b, ty, false));
                separated[1].push(self.unzip(a, b, ty, true));
            }
            parts = separated.concat();
        }
        for (&reg, part) in regs.iter().zip(parts) {
            self.put_sized(reg, part, bits);
        }
    }

    /// `ST2` and `ST4` of `bits`-wide registers.
    pub(super) fn store_interleaved(&mut self, regs: &[u16], ty: Type, bits: u32, addr: Value) {
        let half = bits == HALF_BITS;
        let sources: Vec<_> = regs
            .iter()
            .map(|&reg| self.packed(reg, types::I64X2))
            .collect();
        let zip = |this: &mut Self, a, b| {
            let low = this.zip(a, b, ty, false);
            if half {
                vec![low]
            } else {
                vec![low, this.zip(a, b, ty, true)]
            }
        };
        let parts = if let &[a, b, c, d] = &sources[..] {
            let even = zip(self, a, c);
            let odd = zip(self, b, d);
            let mut parts = Vec::new();
            for (a, b) in even.into_iter().zip(odd) {
                parts.push(self.zip(a, b, ty, false));
                parts.push(self.zip(a, b, ty, true));
            }
            parts
        } else {
            zip(self, sources[0], sources[1])
        };
        self.store_parts(&parts, bits * regs.len() as u32, addr);
    }

    /// `LD3` of `bits`-wide registers.
    pub(super) fn load_triples(&mut self, regs: [u16; 3], ty: Type, bits: u32, addr: Value) {
        let parts = self.load_parts(bits * regs.len() as u32, addr);
        let lanes = REGISTER_BITS / ty.bits();
        let wanted = bits / ty.bits();
        for (n, reg) in (0..).zip(regs) {
            let at = |i: u32| 3 * i + n;
            // Gather from the first two parts, then replace what is in the third.
            let mut v = self.permute(parts[0], parts[1], ty, |i| at(i) % (2 * lanes));
            if let Some(&last) = parts.get(2) {
                v = self.permute(v, last, ty, |i| {
                    if at(i) < 2 * lanes { i } else { at(i) - lanes }
                });
            }
            debug_assert!(at(wanted - 1) < parts.len() as u32 * lanes);
            self.put_sized(reg, v, bits);
        }
    }

    /// `ST3` of `bits`-wide registers.
    pub(super) fn store_triples(&mut self, regs: [u16; 3], ty: Type, bits: u32, addr: Value) {
        let [a, b, c] = regs.map(|reg| self.packed(reg, types::I64X2));
        let lanes = REGISTER_BITS / ty.bits();
        let total = bits * regs.len() as u32;
        let parts: Vec<_> = (0..total.div_ceil(REGISTER_BITS))
            .map(|part| {
                let at = |i: u32| part * lanes + i;
                let pair = self.permute(a, b, ty, |i| at(i) / 3 % lanes + (at(i) % 3 % 2) * lanes);
                self.permute(pair, c, ty, |i| {
                    if at(i) % 3 == 2 {
                        lanes + at(i) / 3 % lanes
                    } else {
                        i
                    }
                })
            })
            .collect();
        self.store_parts(&parts, total, addr);
    }
}

/// The floating-point type as wide as an integer lane of 32 or 64 bits.
pub(super) fn float_lane_type(ty: Type) -> Type {
    if ty == types::I32 {
        types::F32
    } else {
        types::F64
    }
}

fn is_long(op: Opcode) -> bool {
    matches!(
        op,
        SSHLL
            | USHLL
            | SHLL
            | SADDL
            | UADDL
            | SSUBL
            | USUBL
            | SADDW
            | UADDW
            | SSUBW
            | USUBW
            | SMULL
            | UMULL
            | SMLAL
            | UMLAL
            | SMLSL
            | UMLSL
            | SABDL
            | UABDL
            | SABAL
            | UABAL
    ) || is_upper_long(op)
}
