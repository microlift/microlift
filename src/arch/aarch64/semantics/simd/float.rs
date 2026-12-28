//! Scalar and packed single/double operations. Only evaluate active lanes.

use super::*;
use crate::arch::aarch64::regs::Nzcv;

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
        let value = self.element(src, bits, i)?;
        Ok(self.v_cast(value, ty))
    }

    pub(super) fn float_compare(
        &mut self,
        lhs: Operand,
        rhs: Operand,
        signaling: bool,
    ) -> crate::Result<()> {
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
        Ok(())
    }

    /// A64 prioritizes signaling inputs, then quiet inputs, each in operand order.
    /// An invalid operation with no NaN input produces the positive default NaN.
    fn fix_nan(&mut self, result: Value, inputs: &[Value], bits: Type) -> Value {
        let raw = self.v_cast(result, bits);
        if self.fp_environment().is_native() {
            return raw;
        }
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

    // FIXME (ACCURACY): Emulated arithmetic assumes default FPCR and does not accrue FPSR.
    pub(super) fn float_op(&mut self, instr: &A64Instr) -> crate::Result<()> {
        let op = instr.inst.opcode;
        let [dst, a, b, c] = instr.inst.operands;
        if matches!(op, SCVTF | UCVTF | FCVTZS | FCVTZU) && b != Nothing {
            return Err(unsupported(op)); // Fixed-point scale.
        }
        let shape = match dst {
            Register(size, reg) => Shape {
                reg,
                ty: size_ty(size),
                lanes: 1,
            },
            _ => Shape::decode(dst)?,
        };
        let Shape { reg, ty, lanes } = shape;
        let fp = float_type(ty)?;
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
                    self.v_cast(val, ty)
                }
                FCVTZS | FCVTZU => {
                    let src = self.float_element(a, Shape::decode(a)?.ty, i)?;
                    if op == FCVTZS {
                        self.builder.ins().fcvt_to_sint_sat(ty, src)
                    } else {
                        self.builder.ins().fcvt_to_uint_sat(ty, src)
                    }
                }
                FCVT => {
                    let src = self.float_element(a, Shape::decode(a)?.ty, i)?;
                    let val = if ty == types::I32 {
                        self.builder.ins().fdemote(fp, src)
                    } else {
                        self.builder.ins().fpromote(fp, src)
                    };
                    self.v_cast(val, ty)
                }
                FSQRT => {
                    let x = self.float_element(a, ty, i)?;
                    let val = self.builder.ins().sqrt(x);
                    self.fix_nan(val, &[x], ty)
                }
                FADD | FSUB | FMUL | FNMUL | FDIV => {
                    let x = self.float_element(a, ty, i)?;
                    let y = self.float_element(b, ty, i)?;
                    let val = match op {
                        FADD => self.builder.ins().fadd(x, y),
                        FSUB => self.builder.ins().fsub(x, y),
                        FDIV => self.builder.ins().fdiv(x, y),
                        _ => self.builder.ins().fmul(x, y),
                    };
                    let raw = self.fix_nan(val, &[x, y], ty);
                    if op == FNMUL {
                        self.builder.ins().bxor_imm_u(raw, 1i64 << (ty.bits() - 1))
                    } else {
                        raw
                    }
                }
                FMADD | FMSUB | FNMADD | FNMSUB | FMLA | FMLS
                    if self.fp_environment().is_native() =>
                {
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
                    let val = self.builder.ins().fma(x, y, z);
                    self.v_cast(val, ty)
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
