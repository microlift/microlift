//! Scalar and packed single/double operations. Only evaluate active lanes.

mod packed;
mod reciprocal;

use super::*;
use crate::arch::aarch64::context::FP_ENVIRONMENT;
use crate::arch::aarch64::regs::{FlagOrigin, Nzcv};
use crate::core::fpenv::fpcr;
use crate::core::specialize::Spec;

/// How a value becomes integral.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    /// To nearest, ties to even.
    Nearest,
    Up,
    Down,
    Zero,
    /// To nearest, ties away from zero.
    Away,
    /// As the guest's `FPCR` says.
    Current,
}

/// The direction of a rounding instruction or conversion to integer, and whether the
/// result is signed.
fn direction(op: Opcode) -> Option<(Direction, bool)> {
    Some(match op {
        FRINTN | FCVTNS => (Direction::Nearest, true),
        FRINTP | FCVTPS => (Direction::Up, true),
        FRINTM | FCVTMS => (Direction::Down, true),
        FRINTZ | FCVTZS => (Direction::Zero, true),
        FRINTA | FCVTAS => (Direction::Away, true),
        FRINTI | FRINTX => (Direction::Current, true),
        FCVTNU => (Direction::Nearest, false),
        FCVTPU => (Direction::Up, false),
        FCVTMU => (Direction::Down, false),
        FCVTZU => (Direction::Zero, false),
        FCVTAU => (Direction::Away, false),
        _ => return None,
    })
}

/// The two-operand operation a pairwise or across-vector form repeats.
fn folded(op: Opcode) -> Option<Opcode> {
    Some(match op {
        FADDP => FADD,
        FMAXP | FMAXV => FMAX,
        FMINP | FMINV => FMIN,
        FMAXNMP | FMAXNMV => FMAXNM,
        // The second is the decoder's spelling of the vector form.
        FMINNMP | FMINMNP | FMINNMV => FMINNM,
        _ => return None,
    })
}

fn compare_code(op: Opcode) -> FloatCC {
    match op {
        FCMEQ => FloatCC::Equal,
        FCMGE | FACGE => FloatCC::GreaterThanOrEqual,
        FCMGT | FACGT => FloatCC::GreaterThan,
        FCMLE => FloatCC::LessThanOrEqual,
        _ => FloatCC::LessThan,
    }
}

/// The default NaN, whose set bits are those every quiet NaN has.
fn quiet_nan(bits: Type) -> i64 {
    match bits {
        types::I32 => i64::from(f32::NAN.to_bits()),
        _ => f64::NAN.to_bits() as i64,
    }
}

fn float_type(bits: Type) -> crate::Result<Type> {
    match bits {
        types::I32 => Ok(types::F32),
        types::I64 => Ok(types::F64),
        _ => Err(MicroliftError::UnsupportedInstruction {
            mnemonic: format!("fp{}", bits.bits()),
        }),
    }
}

impl Lifter64<'_> {
    fn float_element(&mut self, src: Operand, bits: Type, i: u8) -> crate::Result<Value> {
        let ty = float_type(bits)?;
        let value = self.moved_element(src, bits, i)?;
        Ok(self.v_cast(value, ty))
    }

    /// Whether the host's arithmetic returns the NaNs the guest's would.
    fn host_nans(&self) -> bool {
        self.fp_environment().is_native() || self.config.specialization.allows(Spec::HostNaN)
    }

    /// Whether the `arm_*` opcodes choose the guest's NaNs.
    fn arm_nans(&self) -> bool {
        !self.host_nans() && self.config.specialization.allows(Spec::ArmNaN)
    }

    fn float_constant(&mut self, ty: Type, value: f64) -> Value {
        match ty {
            types::F32 => self.builder.ins().f32const(value as f32),
            _ => self.builder.ins().f64const(value),
        }
    }

    /// `FCCMP`: the flags of the comparison if `cc` holds, else `nzcv`.
    pub(super) fn float_conditional_compare(&mut self, instr: &A64Instr) -> crate::Result<()> {
        let op = instr.inst.opcode;
        let [lhs, rhs, Immediate(nzcv), ConditionCode(cc)] = instr.inst.operands else {
            return Err(unsupported(op));
        };
        let guard = self.flag_guard(cc, nzcv);
        // FIXME (ACCURACY): accrues the comparison's exceptions when it is not made, too.
        let origin = self.float_compare(lhs, rhs, op == FCCMPE)?;
        self.guard_flags(guard, origin);
        Ok(())
    }

    pub(super) fn float_compare(
        &mut self,
        lhs: Operand,
        rhs: Operand,
        signaling: bool,
    ) -> crate::Result<FlagOrigin> {
        let bits = Shape::decode(lhs)?.ty;
        let x = self.float_element(lhs, bits, 0)?;
        let y = self.float_element(rhs, bits, 0)?;
        if self.fp_environment().is_native() {
            if signaling {
                self.builder.ins().fcmp_raise_signaling(x, y);
            } else {
                self.builder.ins().fcmp_raise(x, y);
            }
        }
        let n = self.builder.ins().fcmp(FloatCC::LessThan, x, y);
        let z = self.builder.ins().fcmp(FloatCC::Equal, x, y);
        let c = self.builder.ins().bxor_imm_u(n, 1);
        let v = self.builder.ins().fcmp(FloatCC::Unordered, x, y);
        self.set_flag(Nzcv::N, n);
        self.set_flag(Nzcv::Z, z);
        self.set_flag(Nzcv::C, c);
        self.set_flag(Nzcv::V, v);
        let origin = FlagOrigin::Compare { lhs: x, rhs: y };
        self.record_flag_origin(origin);
        Ok(origin)
    }

    /// A64 prioritizes signaling inputs, then quiet inputs, each in operand order.
    /// An invalid operation with no NaN input produces the positive default NaN.
    fn fix_nan(&mut self, result: Value, inputs: &[Value], bits: Type) -> Value {
        if self.host_nans() {
            return result;
        }
        if self.arm_nans() {
            let (x, y) = (inputs[0], inputs[inputs.len() - 1]);
            debug_assert!(inputs.len() <= 2);
            return self.builder.ins().arm_select_nan(result, x, y);
        }
        let raw = self.v_cast(result, bits);
        let (infinity, quiet) = if bits == types::I32 {
            (i64::from(f32::INFINITY.to_bits()), 1i64 << 22)
        } else {
            (f64::INFINITY.to_bits() as i64, 1i64 << 51)
        };
        let magnitude = infinity | (quiet - 1) | quiet;
        let mut nan = self.builder.ins().iconst(bits, infinity | quiet);
        for signaling in [false, true] {
            for &input in inputs.iter().rev() {
                let value = self.v_cast(input, bits);
                let abs = self.builder.ins().band_imm_u(value, magnitude);
                let mut take =
                    self.builder
                        .ins()
                        .icmp_imm_u(IntCC::UnsignedGreaterThan, abs, infinity);
                if signaling {
                    let snan = self.builder.ins().icmp_imm_u(
                        IntCC::UnsignedLessThan,
                        abs,
                        infinity | quiet,
                    );
                    take = self.builder.ins().band(take, snan);
                }
                let payload = self.builder.ins().bor_imm_u(value, quiet);
                nan = self.builder.ins().select(take, payload, nan);
            }
        }
        let abs = self.builder.ins().band_imm_u(raw, magnitude);
        let invalid = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, abs, infinity);
        self.builder.ins().select(invalid, nan, raw)
    }

    fn round(&mut self, x: Value, direction: Direction) -> Value {
        match direction {
            Direction::Nearest => self.builder.ins().nearest(x),
            Direction::Up => self.builder.ins().ceil(x),
            Direction::Down => self.builder.ins().floor(x),
            Direction::Zero => self.builder.ins().trunc(x),
            Direction::Away => {
                // Subtracting the integral part is exact, so the tie is decided exactly.
                let ty = self.builder.func.dfg.value_type(x);
                let whole = self.builder.ins().trunc(x);
                let rest = self.builder.ins().fsub(x, whole);
                let rest = self.builder.ins().fabs(rest);
                let half = self.float_constant(ty, 0.5);
                let step = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::GreaterThanOrEqual, rest, half);
                let one = self.float_constant(ty, 1.0);
                let one = self.builder.ins().fcopysign(one, x);
                let next = self.builder.ins().fadd(whole, one);
                self.builder.ins().select(step, next, whole)
            }
            Direction::Current => {
                let ctx = self.builder.use_var(self.state.context_ptr);
                let control = self.ctx_load(types::I32, ctx, FP_ENVIRONMENT.guest_control_offset);
                let mode = self.builder.ins().ushr_imm_u(control, i64::from(fpcr::RP));
                let mode = self.builder.ins().band_imm_u(mode, 0b11);
                let mut result = self.round(x, Direction::Nearest);
                // In the order of their encodings, from 1.
                for (i, other) in [Direction::Up, Direction::Down, Direction::Zero]
                    .into_iter()
                    .enumerate()
                {
                    let chosen = self
                        .builder
                        .ins()
                        .icmp_imm_u(IntCC::Equal, mode, i as i64 + 1);
                    let rounded = self.round(x, other);
                    result = self.builder.ins().select(chosen, rounded, result);
                }
                result
            }
        }
    }

    fn is_quiet_nan(&mut self, x: Value, bits: Type) -> Value {
        let quiet_nan = quiet_nan(bits);
        let raw = self.v_cast(x, bits);
        let kept = self.builder.ins().band_imm_u(raw, quiet_nan);
        self.builder.ins().icmp_imm_u(IntCC::Equal, kept, quiet_nan)
    }

    /// `x op y`, or its bits.
    fn float_binary(&mut self, op: Opcode, x: Value, y: Value, ty: Type) -> crate::Result<Value> {
        if self.arm_nans() {
            match op {
                FMAX => return Ok(self.builder.ins().arm_fmax(x, y)),
                FMIN => return Ok(self.builder.ins().arm_fmin(x, y)),
                FMAXNM => return Ok(self.builder.ins().arm_fmaxnm(x, y)),
                FMINNM => return Ok(self.builder.ins().arm_fminnm(x, y)),
                _ => {}
            }
        }
        let value = match op {
            FADD => self.builder.ins().fadd(x, y),
            FSUB | FABD => self.builder.ins().fsub(x, y),
            FMUL | FNMUL => self.builder.ins().fmul(x, y),
            FDIV => self.builder.ins().fdiv(x, y),
            FMAX => self.builder.ins().fmax(x, y),
            FMIN => self.builder.ins().fmin(x, y),
            FMAXNM | FMINNM => {
                // A lone quiet NaN stands for a missing operand.
                let x_missing = self.is_quiet_nan(x, ty);
                let y_missing = self.is_quiet_nan(y, ty);
                let only_x = self.builder.ins().band_not(x_missing, y_missing);
                let a = self.builder.ins().select(only_x, y, x);
                let b = self.builder.ins().select(y_missing, x, y);
                let value = if op == FMAXNM {
                    self.builder.ins().fmax(a, b)
                } else {
                    self.builder.ins().fmin(a, b)
                };
                return Ok(self.fix_nan(value, &[a, b], ty));
            }
            _ => return Err(unsupported(op)),
        };
        let result = self.fix_nan(value, &[x, y], ty);
        if !matches!(op, FNMUL | FABD) {
            return Ok(result);
        }
        let fp = self.builder.func.dfg.value_type(x);
        let result = self.v_cast(result, fp);
        Ok(if op == FNMUL {
            self.builder.ins().fneg(result)
        } else {
            self.builder.ins().fabs(result)
        })
    }

    /// `z + x * y` rounded once, or its bits.
    fn fused(&mut self, x: Value, y: Value, z: Value, ty: Type) -> Value {
        if self.arm_nans() {
            return self.builder.ins().arm_fma(x, y, z);
        }
        let value = self.builder.ins().fma(x, y, z);
        if self.host_nans() {
            return value;
        }
        let raw = self.fix_nan(value, &[z, x, y], ty);
        // Infinity times zero is invalid even where the addend is a quiet NaN.
        let product = self.builder.ins().fmul(x, y);
        let undefined = self
            .builder
            .ins()
            .fcmp(FloatCC::Unordered, product, product);
        let factors = self.builder.ins().fcmp(FloatCC::Ordered, x, y);
        let undefined = self.builder.ins().band(undefined, factors);
        let addend = self.is_quiet_nan(z, ty);
        let undefined = self.builder.ins().band(undefined, addend);
        let default = self.builder.ins().iconst(ty, quiet_nan(ty));
        self.builder.ins().select(undefined, default, raw)
    }

    /// Raise the exceptions of a comparison to a mask.
    fn raise_compare(&mut self, op: Opcode, x: Value, y: Value) {
        if op == FCMEQ {
            self.builder.ins().fcmp_raise(x, y);
        } else {
            self.builder.ins().fcmp_raise_signaling(x, y);
        }
    }

    /// All ones where the comparison holds.
    fn float_compare_mask(&mut self, op: Opcode, x: Value, y: Value, ty: Type) -> Value {
        let (x, y) = if matches!(op, FACGE | FACGT) {
            (self.builder.ins().fabs(x), self.builder.ins().fabs(y))
        } else {
            (x, y)
        };
        if self.fp_environment().is_native() {
            self.raise_compare(op, x, y);
        }
        let holds = self.builder.ins().fcmp(compare_code(op), x, y);
        self.builder.ins().bmask(ty, holds)
    }

    /// `FADDP` and the other pairwise forms, and the across-vector reductions.
    fn float_fold(&mut self, op: Opcode, dst: Shape, a: Operand, b: Operand) -> crate::Result<()> {
        let with = folded(op).ok_or_else(|| unsupported(op))?;
        let Shape { reg, ty, lanes } = dst;
        let mut values = Vec::new();
        for source in [a, b].into_iter().filter(|&op| op != Nothing) {
            for i in 0..Shape::decode(source)?.lanes {
                values.push(self.float_element(source, ty, i)?);
            }
        }
        while values.len() > lanes.into() {
            let mut halved = Vec::with_capacity(values.len() / 2);
            for pair in values.chunks_exact(2) {
                let [x, y] = [pair[0], pair[1]].map(|bits| (bits, float_type(ty)));
                let x = self.v_cast(x.0, x.1?);
                let y = self.v_cast(y.0, y.1?);
                halved.push(self.float_binary(with, x, y, ty)?);
            }
            values = halved;
        }
        self.put_lanes(reg, ty, &values);
        Ok(())
    }

    /// `FCVTL` and `FCVTN`, whose `2` forms use the upper half of the narrow register.
    fn float_resize(&mut self, op: Opcode, dst: Shape, a: Operand) -> crate::Result<()> {
        let upper = matches!(op, FCVTL2 | FCVTN2);
        let from = Shape::decode(a)?.ty;
        let fp = float_type(dst.ty)?;
        let mut values = Vec::new();
        if matches!(op, FCVTL | FCVTL2) {
            for i in 0..dst.lanes {
                let x = self.float_element(a, from, if upper { i + dst.lanes } else { i })?;
                let wide = self.builder.ins().fpromote(fp, x);
                values.push(wide);
            }
        } else {
            let lanes = Shape::decode(a)?.lanes;
            if upper {
                for i in 0..lanes {
                    values.push(self.float_lane(dst.reg, fp, i));
                }
            }
            for i in 0..lanes {
                let x = self.float_element(a, from, i)?;
                let narrow = self.builder.ins().fdemote(fp, x);
                values.push(narrow);
            }
        }
        self.put_lanes(dst.reg, dst.ty, &values);
        Ok(())
    }

    // FIXME (ACCURACY): Emulated arithmetic assumes default FPCR and does not accrue FPSR.
    pub(super) fn float_op(&mut self, instr: &A64Instr) -> crate::Result<()> {
        let op = instr.inst.opcode;
        let [dst, a, b, c] = instr.inst.operands;
        let shape = match dst {
            Register(size, reg) => Shape {
                reg,
                ty: size_ty(size),
                lanes: 1,
            },
            _ => Shape::decode(dst)?,
        };
        if self.packed_float(instr, shape)? {
            return Ok(());
        }
        if matches!(op, FCVTL | FCVTL2 | FCVTN | FCVTN2) {
            return self.float_resize(op, shape, a);
        }
        if folded(op).is_some() {
            return self.float_fold(op, shape, a, b);
        }
        let Shape { reg, ty, lanes } = shape;
        let fp = float_type(ty)?;
        // The fraction bits of a conversion to or from fixed point.
        let scale = match (op, b) {
            (SCVTF | UCVTF | FCVTZS | FCVTZU, b) if b != Nothing => {
                Some(2f64.powi(super::integer::shift_count(b)? as i32))
            }
            _ => None,
        };
        // Only full-width operations can run packed without raising extra exceptions.
        if self.fp_environment().is_native()
            && self.state.v_hi.is_none()
            && let SIMDRegisterElements(Size::Q, rn, _) = a
            && matches!(op, FADD | FSUB | FMUL | FDIV | FMLA | FMLS)
        {
            let packed = fp.by(lanes.into()).unwrap();
            let x = self.packed(rn, packed);
            let y = match b {
                SIMDRegisterElements(Size::Q, rm, _) => self.packed(rm, packed),
                SIMDRegisterElementsLane(..) => {
                    let lane = self.float_element(b, ty, 0)?;
                    self.builder.ins().splat(packed, lane)
                }
                _ => return Err(unsupported(op)),
            };
            let val = match op {
                FADD => self.builder.ins().fadd(x, y),
                FSUB => self.builder.ins().fsub(x, y),
                FMUL => self.builder.ins().fmul(x, y),
                FDIV => self.builder.ins().fdiv(x, y),
                _ => {
                    let x = if op == FMLS {
                        self.builder.ins().fneg(x)
                    } else {
                        x
                    };
                    let acc = self.packed(reg, packed);
                    self.builder.ins().fma(x, y, acc)
                }
            };
            self.put_packed(reg, val);
            return Ok(());
        }
        let mut values = Vec::with_capacity(lanes.into());
        for i in 0..lanes {
            let value = match op {
                SCVTF | UCVTF => {
                    let int = match a {
                        Register(size, _) => size_ty(size),
                        _ => ty,
                    };
                    let src = self.element(a, int, i)?;
                    let val = if op == SCVTF {
                        self.builder.ins().fcvt_from_sint(fp, src)
                    } else {
                        self.builder.ins().fcvt_from_uint(fp, src)
                    };
                    match scale {
                        // Exact: no quotient is small enough to be denormal.
                        Some(scale) => {
                            let factor = self.float_constant(fp, scale.recip());
                            self.builder.ins().fmul(val, factor)
                        }
                        None => val,
                    }
                }
                FCVTNS | FCVTNU | FCVTPS | FCVTPU | FCVTMS | FCVTMU | FCVTZS | FCVTZU | FCVTAS
                | FCVTAU => {
                    let (direction, signed) = direction(op).expect("a conversion to integer");
                    let from = Shape::decode(a)?.ty;
                    let mut src = self.float_element(a, from, i)?;
                    if let Some(scale) = scale {
                        // Overflows only where the conversion saturates anyway.
                        let factor = self.float_constant(float_type(from)?, scale);
                        src = self.builder.ins().fmul(src, factor);
                    }
                    // FIXME (ACCURACY): rounding first loses the inexact exception.
                    if direction != Direction::Zero {
                        src = self.round(src, direction);
                    }
                    if signed {
                        self.builder.ins().fcvt_to_sint_sat(ty, src)
                    } else {
                        self.builder.ins().fcvt_to_uint_sat(ty, src)
                    }
                }
                // FIXME (ACCURACY): FRINTX accrues no inexact exception.
                FRINTN | FRINTP | FRINTM | FRINTZ | FRINTA | FRINTI | FRINTX => {
                    let (direction, _) = direction(op).expect("a rounding instruction");
                    let x = self.float_element(a, ty, i)?;
                    let val = self.round(x, direction);
                    self.fix_nan(val, &[x], ty)
                }
                FCMEQ | FCMGE | FCMGT | FCMLE | FCMLT | FACGE | FACGT => {
                    let x = self.float_element(a, ty, i)?;
                    let y = self.float_element(b, ty, i)?;
                    self.float_compare_mask(op, x, y, ty)
                }
                FCVT => {
                    let src = self.float_element(a, Shape::decode(a)?.ty, i)?;
                    if ty == types::I32 {
                        self.builder.ins().fdemote(fp, src)
                    } else {
                        self.builder.ins().fpromote(fp, src)
                    }
                }
                FSQRT => {
                    let x = self.float_element(a, ty, i)?;
                    let val = self.builder.ins().sqrt(x);
                    self.fix_nan(val, &[x], ty)
                }
                FADD | FSUB | FMUL | FNMUL | FDIV | FABD | FMAX | FMIN | FMAXNM | FMINNM => {
                    let x = self.float_element(a, ty, i)?;
                    let y = self.float_element(b, ty, i)?;
                    self.float_binary(op, x, y, ty)?
                }
                FMADD | FMSUB | FNMADD | FNMSUB | FMLA | FMLS => {
                    let mut x = self.float_element(a, ty, i)?;
                    let y = self.float_element(b, ty, i)?;
                    let acc = if matches!(op, FMLA | FMLS) { dst } else { c };
                    let mut z = self.float_element(acc, ty, i)?;
                    if matches!(op, FMSUB | FNMADD | FMLS) {
                        x = self.builder.ins().fneg(x);
                    }
                    if matches!(op, FNMADD | FNMSUB) {
                        z = self.builder.ins().fneg(z);
                    }
                    self.fused(x, y, z, ty)
                }
                _ => return Err(unsupported(op)),
            };
            values.push(value);
        }
        if matches!(dst, Register(..)) {
            self.write_reg_val(reg, false, ty, values[0]);
        } else {
            self.put_lanes(reg, ty, &values);
        }
        Ok(())
    }
}
