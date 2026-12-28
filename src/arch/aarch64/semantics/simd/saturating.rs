//! Advanced SIMD saturation and bidirectional shifts. QC is sticky across instructions.

use super::super::{FP_ENVIRONMENT, FPSR_QC};
use super::integer::shift_count;
use super::*;

impl Lifter64<'_> {
    fn accumulate_qc(&mut self, saturated: Value) {
        // Keep QC in the context even in native mode. Host SIMD instructions can
        // set the hardware QC bit independently of the guest's saturation.
        let ctx = self.builder.use_var(self.state.context_ptr);
        let offset = FP_ENVIRONMENT.guest_status_offset;
        let old = self.ctx_load(types::I32, ctx, offset);
        let bit = self.builder.ins().uextend(types::I32, saturated);
        let mask = self
            .builder
            .ins()
            .ishl_imm_u(bit, FPSR_QC.trailing_zeros() as i64);
        let status = self.builder.ins().bor(old, mask);
        self.ctx_store(status, ctx, offset);
    }

    pub(super) fn simd_saturating(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
        b: Operand,
    ) -> crate::Result<()> {
        let Shape { reg, ty, lanes } = dst;
        if self.state.v_hi.is_none()
            && matches!(ty, types::I8 | types::I16)
            && u32::from(lanes) * ty.bits() == 128
            && matches!(op, SQADD | UQADD | SQSUB | UQSUB)
            && let (SIMDRegisterElements(_, rn, _), SIMDRegisterElements(_, rm, _)) = (a, b)
        {
            let packed = ty.by(lanes.into()).unwrap();
            let x = self.packed(rn, packed);
            let y = self.packed(rm, packed);
            let result = match op {
                SQADD => self.builder.ins().sadd_sat(x, y),
                UQADD => self.builder.ins().uadd_sat(x, y),
                SQSUB => self.builder.ins().ssub_sat(x, y),
                _ => self.builder.ins().usub_sat(x, y),
            };
            let wrapped = if matches!(op, SQADD | UQADD) {
                self.builder.ins().iadd(x, y)
            } else {
                self.builder.ins().isub(x, y)
            };
            let changed = self.builder.ins().bxor(result, wrapped);
            let saturated = self.builder.ins().vany_true(changed);
            self.accumulate_qc(saturated);
            self.put_packed(reg, result);
            return Ok(());
        }
        let mut values = Vec::with_capacity(lanes.into());
        let mut any = self.builder.ins().iconst(types::I8, 0);
        for i in 0..lanes {
            let (val, sat) = match op {
                SQADD | UQADD | SQSUB | UQSUB => {
                    let x = self.element(a, ty, i)?;
                    let y = self.element(b, ty, i)?;
                    self.sat_add_sub(op, ty, x, y)
                }
                SUQADD | USQADD => {
                    let x = self.lane(reg, ty, i);
                    let y = self.element(a, ty, i)?;
                    // Bias the signed operand into unsigned order. SUQADD then
                    // saturates above MAX, USQADD can also underflow below zero.
                    if op == SUQADD {
                        let bias = 1i64 << (ty.bits() - 1);
                        let x = self.builder.ins().bxor_imm_u(x, bias);
                        let (v, sat) = self.sat_add_sub(UQADD, ty, x, y);
                        (self.builder.ins().bxor_imm_u(v, bias), sat)
                    } else {
                        let (sum, carry) = self.builder.ins().uadd_overflow(x, y);
                        let negative = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, y, 0);
                        let sat = self.builder.ins().bxor(negative, carry);
                        let limit = self.extend_lane(carry, ty, false);
                        let limit = self.builder.ins().ineg(limit);
                        (self.builder.ins().select(sat, limit, sum), sat)
                    }
                }
                SQABS | SQNEG => {
                    let x = self.element(a, ty, i)?;
                    let v = if op == SQABS {
                        self.builder.ins().iabs(x)
                    } else {
                        self.builder.ins().ineg(x)
                    };
                    let min = 1i64 << (ty.bits() - 1);
                    let sat = self.builder.ins().icmp_imm_u(IntCC::Equal, x, min);
                    let max = self.builder.ins().iconst(ty, min.wrapping_sub(1));
                    (self.builder.ins().select(sat, max, v), sat)
                }
                SQDMULL | SQDMULL2 | SQDMLAL | SQDMLAL2 | SQDMLSL | SQDMLSL2 | SQDMULH
                | SQRDMULH | SQRDMLAH | SQRDMLSH => self.doubling_mul(op, dst, i, a, b)?,
                SSHL | USHL | SRSHL | URSHL | SQSHL | UQSHL | SQSHLU | SQRSHL | UQRSHL => {
                    let x = self.element(a, ty, i)?;
                    self.bidirectional_shift(op, ty, i, x, b)?
                }
                _ => return Err(unsupported(op)),
            };
            values.push(val);
            any = self.builder.ins().bor(any, sat);
        }
        if !matches!(op, SSHL | USHL | SRSHL | URSHL) {
            self.accumulate_qc(any);
        }
        self.put_lanes(reg, ty, &values);
        Ok(())
    }

    fn signed_limit(&mut self, ty: Type, x: Value) -> Value {
        let sign = self.builder.ins().sshr_imm_u(x, i64::from(ty.bits() - 1));
        self.builder
            .ins()
            .bxor_imm_u(sign, (1i64 << (ty.bits() - 1)).wrapping_sub(1))
    }

    fn sat_add_sub(&mut self, op: Opcode, ty: Type, x: Value, y: Value) -> (Value, Value) {
        let (v, sat) = match op {
            SQADD => self.builder.ins().sadd_overflow(x, y),
            SQSUB => self.builder.ins().ssub_overflow(x, y),
            UQADD => self.builder.ins().uadd_overflow(x, y),
            UQSUB => self.builder.ins().usub_overflow(x, y),
            _ => unreachable!(),
        };
        let bound = match op {
            UQADD => self.builder.ins().iconst(ty, -1),
            UQSUB => self.builder.ins().iconst(ty, 0),
            _ => self.signed_limit(ty, x),
        };
        (self.builder.ins().select(sat, bound, v), sat)
    }

    fn clamp_narrow(
        &mut self,
        x: Value,
        dst: Type,
        signed_src: bool,
        signed_dst: bool,
    ) -> (Value, Value) {
        let wide = self.builder.func.dfg.value_type(x);
        let bound = 1i64 << (dst.bits() - u32::from(signed_dst));
        let max = self.builder.ins().iconst(wide, bound - 1);
        let clamped = if signed_src {
            let min = self
                .builder
                .ins()
                .iconst(wide, if signed_dst { -bound } else { 0 });
            let v = self.builder.ins().smax(x, min);
            self.builder.ins().smin(v, max)
        } else {
            self.builder.ins().umin(x, max)
        };
        let sat = self.builder.ins().icmp(IntCC::NotEqual, x, clamped);
        (self.builder.ins().ireduce(dst, clamped), sat)
    }

    fn shift_before_narrow(
        &mut self,
        op: Opcode,
        x: Value,
        b: Operand,
        signed: bool,
    ) -> crate::Result<Value> {
        if b == Nothing {
            return Ok(x);
        }
        let shift = shift_count(b)?;
        let mut v = if signed {
            self.builder.ins().sshr_imm_u(x, shift)
        } else {
            self.builder.ins().ushr_imm_u(x, shift)
        };
        if matches!(
            op,
            SQRSHRN | SQRSHRN2 | UQRSHRN | UQRSHRN2 | SQRSHRUN | SQRSHRUN2
        ) {
            // Add the discarded bit after shifting so a maximal input cannot wrap.
            let last = self.builder.ins().ushr_imm_u(x, shift - 1);
            let ty = self.builder.func.dfg.value_type(x);
            let bit = if ty.is_vector() {
                let one = self.builder.ins().iconst(ty.lane_type(), 1);
                let ones = self.builder.ins().splat(ty, one);
                self.builder.ins().band(last, ones)
            } else {
                self.builder.ins().band_imm_u(last, 1)
            };
            v = self.builder.ins().iadd(v, bit);
        }
        Ok(v)
    }

    pub(super) fn sat_narrow(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
        b: Operand,
    ) -> crate::Result<()> {
        let src = Shape::decode(a)?;
        if src.ty.bits() != 2 * dst.ty.bits() {
            return Err(unsupported(op));
        }
        let high = dst.lanes == 2 * src.lanes;
        let signed_src = !matches!(op, UQXTN | UQXTN2 | UQSHRN | UQSHRN2 | UQRSHRN | UQRSHRN2);
        let signed_dst = matches!(op, SQXTN | SQXTN2 | SQSHRN | SQSHRN2 | SQRSHRN | SQRSHRN2);
        if self.state.v_hi.is_none() && src.lanes > 1 && src.ty != types::I64 {
            let ty = src.ty.by(src.lanes.into()).unwrap();
            let x = self.packed(src.reg, ty);
            let v = self.shift_before_narrow(op, x, b, signed_src)?;
            let zero = self.builder.ins().bxor(v, v);
            let narrowed = if signed_dst {
                self.builder.ins().snarrow(v, zero)
            } else {
                // CLIF unarrow treats its input as signed. Clamp unsigned inputs
                // first so their top bit cannot turn a large value into zero.
                let input = if signed_src {
                    v
                } else {
                    let max = self
                        .builder
                        .ins()
                        .iconst(src.ty, (1i64 << dst.ty.bits()) - 1);
                    let max = self.builder.ins().splat(ty, max);
                    self.builder.ins().umin(v, max)
                };
                self.builder.ins().unarrow(input, zero)
            };
            let restored = if signed_dst {
                self.builder.ins().swiden_low(narrowed)
            } else {
                self.builder.ins().uwiden_low(narrowed)
            };
            let changed = self.builder.ins().bxor(v, restored);
            let saturated = self.builder.ins().vany_true(changed);
            self.accumulate_qc(saturated);
            if high {
                let pair = self.v_cast(narrowed, types::I64X2);
                let upper = self.builder.ins().extractlane(pair, 0);
                self.insert_lane(dst.reg, types::I64, 1, upper);
            } else {
                self.put_packed(dst.reg, narrowed);
            }
            return Ok(());
        }
        let mut values = Vec::with_capacity(dst.lanes.into());
        if high {
            values.extend((0..src.lanes).map(|i| self.lane(dst.reg, dst.ty, i)));
        }
        let mut any = self.builder.ins().iconst(types::I8, 0);
        for i in 0..src.lanes {
            let x = self.lane(src.reg, src.ty, i);
            let v = self.shift_before_narrow(op, x, b, signed_src)?;
            let (lane, sat) = self.clamp_narrow(v, dst.ty, signed_src, signed_dst);
            any = self.builder.ins().bor(any, sat);
            values.push(lane);
        }
        self.accumulate_qc(any);
        self.put_lanes(dst.reg, dst.ty, &values);
        Ok(())
    }

    fn doubling_mul(
        &mut self,
        op: Opcode,
        dst: Shape,
        i: u8,
        a: Operand,
        b: Operand,
    ) -> crate::Result<(Value, Value)> {
        let src = Shape::decode(a)?;
        let wide = src.ty.double_width().ok_or_else(|| unsupported(op))?;
        let high = matches!(op, SQDMULL2 | SQDMLAL2 | SQDMLSL2);
        let index = if high { i + dst.lanes } else { i };
        let x = self.element(a, src.ty, index)?;
        let y = self.element(b, src.ty, index)?;
        let x = self.builder.ins().sextend(wide, x);
        let y = self.builder.ins().sextend(wide, y);
        let mut product = self.builder.ins().imul(x, y);
        if dst.ty == wide {
            // Long forms saturate the product before accumulating it.
            let (v, mul_sat) = self.sat_add_sub(SQADD, wide, product, product);
            if matches!(op, SQDMULL | SQDMULL2) {
                return Ok((v, mul_sat));
            }
            let acc = self.lane(dst.reg, wide, i);
            let add = if matches!(op, SQDMLAL | SQDMLAL2) {
                SQADD
            } else {
                SQSUB
            };
            let (sum, add_sat) = self.sat_add_sub(add, wide, acc, v);
            return Ok((sum, self.builder.ins().bor(mul_sat, add_sat)));
        }
        // High forms saturate only once. Shift the undoubled product by one
        // fewer bit, and negate before rounding for subtract (ties go up).
        let shift = i64::from(src.ty.bits() - 1);
        if op == SQRDMLSH {
            product = self.builder.ins().ineg(product);
        }
        if op != SQDMULH {
            product = self.builder.ins().iadd_imm_s(product, 1i64 << (shift - 1));
        }
        let mut v = self.builder.ins().sshr_imm_u(product, shift);
        if matches!(op, SQRDMLAH | SQRDMLSH) {
            let acc = self.lane(dst.reg, dst.ty, i);
            let acc = self.builder.ins().sextend(wide, acc);
            v = self.builder.ins().iadd(v, acc);
        }
        Ok(self.clamp_narrow(v, dst.ty, true, true))
    }

    fn bidirectional_shift(
        &mut self,
        op: Opcode,
        ty: Type,
        i: u8,
        x: Value,
        b: Operand,
    ) -> crate::Result<(Value, Value)> {
        let signed = matches!(op, SSHL | SRSHL | SQSHL | SQRSHL);
        let saturating = matches!(op, SQSHL | UQSHL | SQSHLU | SQRSHL | UQRSHL);
        let rounding = matches!(op, SRSHL | URSHL | SQRSHL | UQRSHL);
        let immediate = matches!(b, Immediate(_) | Imm16(_));
        let count = if immediate {
            self.builder.ins().iconst(types::I8, shift_count(b)?)
        } else {
            let y = self.element(b, ty, i)?;
            if ty == types::I8 {
                y
            } else {
                self.builder.ins().ireduce(types::I8, y)
            }
        };
        let zero = self.builder.ins().iconst(ty, 0);
        let bits = i64::from(ty.bits());
        // CLIF masks shift counts, A64 treats counts at least the width as
        // shifting out every bit. Only the signed low byte supplies the count.
        let mut left = self.builder.ins().ishl(x, count);
        if !immediate {
            let large =
                self.builder
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, count, bits);
            left = self.builder.ins().select(large, zero, left);
        }
        let mut sat = self.builder.ins().iconst(types::I8, 0);
        if saturating {
            let restored = if signed {
                self.builder.ins().sshr(left, count)
            } else {
                self.builder.ins().ushr(left, count)
            };
            sat = self.builder.ins().icmp(IntCC::NotEqual, restored, x);
            let mut bound = if signed {
                self.signed_limit(ty, x)
            } else {
                self.builder.ins().iconst(ty, -1)
            };
            if op == SQSHLU {
                let negative = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, x, 0);
                sat = self.builder.ins().bor(sat, negative);
                bound = self.builder.ins().select(negative, zero, bound);
            }
            left = self.builder.ins().select(sat, bound, left);
        }
        if immediate {
            return Ok((left, sat));
        }
        let negative = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::SignedLessThan, count, 0);
        let amount = self.builder.ins().ineg(count);
        let large = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThanOrEqual, amount, bits);
        let mut right = if signed {
            let sign = self.builder.ins().sshr_imm_u(x, bits - 1);
            let v = self.builder.ins().sshr(x, amount);
            self.builder.ins().select(large, sign, v)
        } else {
            let v = self.builder.ins().ushr(x, amount);
            self.builder.ins().select(large, zero, v)
        };
        if rounding {
            let last = self.builder.ins().iadd_imm_s(amount, -1);
            let discarded = self.builder.ins().ushr(x, last);
            let bit = self.builder.ins().band_imm_u(discarded, 1);
            let rounded = self.builder.ins().iadd(right, bit);
            let beyond = self
                .builder
                .ins()
                .icmp_imm_u(IntCC::UnsignedGreaterThan, amount, bits);
            right = self.builder.ins().select(beyond, zero, rounded);
        }
        let sat = self.builder.ins().band_not(sat, negative);
        Ok((self.builder.ins().select(negative, right, left), sat))
    }
}
