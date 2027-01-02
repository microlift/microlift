//! Floating-point vectors on whole registers, where NaNs need no lane-by-lane choice.
//!
//! On the host's floating-point environment an inactive lane may not raise anything, so the
//! 64-bit forms clear the upper halves of their sources first.

use super::super::packed::full;
use super::*;
use crate::core::specialize::SpecTarget;

impl Lifter64<'_> {
    fn float_source(&mut self, op: Operand, ty: Type, half: bool) -> Option<Value> {
        let v = self.source(op, ty)?;
        let v = if half && self.fp_environment().is_native() {
            self.clear_upper(v)
        } else {
            v
        };
        Some(self.v_cast(v, full(float_type(ty).ok()?)))
    }

    /// Lift a vector operation on whole registers, or return false.
    pub(super) fn packed_float(&mut self, instr: &A64Instr, dst: Shape) -> crate::Result<bool> {
        let op = instr.inst.opcode;
        let [out, a, b, _] = instr.inst.operands;
        if !self.packs_simd()
            || !(self.host_nans() || self.arm_nans())
            || dst.lanes == 1
            || !matches!(dst.ty, types::I32 | types::I64)
        {
            return Ok(false);
        }
        let result = if matches!(op, FCVTL | FCVTL2 | FCVTN | FCVTN2) {
            self.packed_resize(op, dst, a)?
        } else if folded(op).is_some() {
            self.packed_float_pairs(op, dst, a, b)?
        } else {
            self.packed_float_lanes(op, dst, [out, a, b])?
        };
        let Some(result) = result else {
            return Ok(false);
        };
        self.put_sized(dst.reg, result, dst.bits());
        Ok(true)
    }

    fn packed_float_lanes(
        &mut self,
        op: Opcode,
        dst: Shape,
        [out, a, b]: [Operand; 3],
    ) -> crate::Result<Option<Value>> {
        let ty = dst.ty;
        let packed = full(float_type(ty)?);
        let half = dst.bits() == full(ty).bits() / 2;
        // Zero divided by zero raises.
        if half && op == FDIV && self.fp_environment().is_native() {
            return Ok(None);
        }
        // AVX2 has no conversions between doubles and 64-bit integers.
        if ty == types::I64
            && self.config.specialization.target() == SpecTarget::X86_64
            && (direction(op).is_some_and(|_| !matches!(op, FRINTN | FRINTP | FRINTM | FRINTZ))
                || matches!(op, SCVTF | UCVTF))
        {
            return Ok(None);
        }
        let Some(x) = self.float_source(a, ty, half) else {
            return Ok(None);
        };
        let scale = match (op, b) {
            (SCVTF | UCVTF | FCVTZS | FCVTZU, b) if b != Nothing => {
                Some(2f64.powi(super::super::integer::shift_count(b)? as i32))
            }
            _ => None,
        };
        let result = match op {
            SCVTF | UCVTF => {
                let int = self.v_cast(x, full(ty));
                let v = if op == SCVTF {
                    self.builder.ins().fcvt_from_sint(packed, int)
                } else {
                    self.builder.ins().fcvt_from_uint(packed, int)
                };
                // Exact: no quotient is small enough to be denormal.
                self.scaled(v, scale.map(f64::recip))
            }
            FCVTNS | FCVTNU | FCVTPS | FCVTPU | FCVTMS | FCVTMU | FCVTZS | FCVTZU => {
                let (direction, signed) = direction(op).expect("a conversion to integer");
                // Overflows only where the conversion saturates anyway.
                let mut v = self.scaled(x, scale);
                // FIXME (ACCURACY): rounding first loses the inexact exception.
                if direction != Direction::Zero {
                    v = self.round(v, direction);
                }
                if signed {
                    self.builder.ins().fcvt_to_sint_sat(full(ty), v)
                } else {
                    self.builder.ins().fcvt_to_uint_sat(full(ty), v)
                }
            }
            FRINTN | FRINTP | FRINTM | FRINTZ => {
                let (direction, _) = direction(op).expect("a rounding instruction");
                self.round(x, direction)
            }
            FSQRT => {
                let v = self.builder.ins().sqrt(x);
                self.fix_nan(v, &[x], packed)
            }
            _ => {
                let Some(y) = self.float_source(b, ty, half) else {
                    return Ok(None);
                };
                match op {
                    FMLA | FMLS => {
                        let Some(z) = self.float_source(out, ty, half) else {
                            return Ok(None);
                        };
                        let x = if op == FMLS {
                            self.builder.ins().fneg(x)
                        } else {
                            x
                        };
                        self.fused(x, y, z, packed)
                    }
                    FCMEQ | FCMGE | FCMGT | FCMLE | FCMLT | FACGE | FACGT => {
                        self.packed_compare(op, x, y, dst)
                    }
                    FMAXNM | FMINNM => self.packed_number(op, x, y, ty)?,
                    FADD | FSUB | FMUL | FDIV | FABD | FMAX | FMIN => {
                        self.float_binary(op, x, y, packed)?
                    }
                    _ => return Ok(None),
                }
            }
        };
        Ok(Some(result))
    }

    fn scaled(&mut self, v: Value, factor: Option<f64>) -> Value {
        let Some(factor) = factor else {
            return v;
        };
        let ty = self.builder.func.dfg.value_type(v);
        let factor = self.float_constant(ty.lane_type(), factor);
        let factor = self.builder.ins().splat(ty, factor);
        self.builder.ins().fmul(v, factor)
    }

    fn packed_compare(&mut self, op: Opcode, x: Value, y: Value, dst: Shape) -> Value {
        let (x, y) = if matches!(op, FACGE | FACGT) {
            (self.builder.ins().fabs(x), self.builder.ins().fabs(y))
        } else {
            (x, y)
        };
        if self.fp_environment().is_native() {
            for i in 0..dst.lanes {
                let x = self.builder.ins().extractlane(x, i);
                let y = self.builder.ins().extractlane(y, i);
                self.raise_compare(op, x, y);
            }
        }
        self.builder.ins().fcmp(compare_code(op), x, y)
    }

    /// `FMAXNM` and `FMINNM`: a lone quiet NaN stands for a missing operand.
    fn packed_number(&mut self, op: Opcode, x: Value, y: Value, ty: Type) -> crate::Result<Value> {
        let packed = full(float_type(ty)?);
        if self.arm_nans() {
            return self.float_binary(op, x, y, packed);
        }
        let quiet_nan = self.splat_int(ty, quiet_nan(ty));
        let [x_bits, y_bits] = [x, y].map(|v| self.v_cast(v, full(ty)));
        let [x_missing, y_missing] = [x_bits, y_bits].map(|v| {
            let kept = self.builder.ins().band(v, quiet_nan);
            self.builder.ins().icmp(IntCC::Equal, kept, quiet_nan)
        });
        let only_x = self.builder.ins().band_not(x_missing, y_missing);
        let a = self.builder.ins().bitselect(only_x, y_bits, x_bits);
        let b = self.builder.ins().bitselect(y_missing, x_bits, y_bits);
        let [a, b] = [a, b].map(|v| self.v_cast(v, packed));
        Ok(if op == FMAXNM {
            self.builder.ins().fmax(a, b)
        } else {
            self.builder.ins().fmin(a, b)
        })
    }

    fn packed_float_pairs(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
        b: Operand,
    ) -> crate::Result<Option<Value>> {
        let ty = dst.ty;
        let (Some(x), Some(y)) = (self.source(a, ty), self.source(b, ty)) else {
            return Ok(None);
        };
        // Repeating the active lanes raises nothing new.
        let (x, y) = if dst.bits() == full(ty).bits() / 2 {
            let both = self.low_halves(x, y, ty);
            (both, both)
        } else {
            (x, y)
        };
        let packed = full(float_type(ty)?);
        let [even, odd] = [false, true].map(|odd| {
            let v = self.unzip(x, y, ty, odd);
            self.v_cast(v, packed)
        });
        let with = folded(op).ok_or_else(|| unsupported(op))?;
        Ok(Some(if matches!(with, FMAXNM | FMINNM) {
            self.packed_number(with, even, odd, ty)?
        } else {
            self.float_binary(with, even, odd, packed)?
        }))
    }

    fn packed_resize(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
    ) -> crate::Result<Option<Value>> {
        let src = Shape::decode(a)?;
        if float_type(src.ty).is_err() {
            return Ok(None);
        }
        let v = self.packed(src.reg, full(float_type(src.ty)?));
        Ok(Some(match op {
            FCVTL => self.builder.ins().fvpromote_low(v),
            FCVTL2 => {
                let upper = self.permute(v, v, types::I64, |_| 1);
                let upper = self.v_cast(upper, types::F32X4);
                self.builder.ins().fvpromote_low(upper)
            }
            _ => {
                let narrow = self.builder.ins().fvdemote(v);
                if op == FCVTN {
                    narrow
                } else {
                    let prev = self.packed(dst.reg, types::I64X2);
                    self.low_halves(prev, narrow, dst.ty)
                }
            }
        }))
    }
}
