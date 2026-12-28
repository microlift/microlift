//! Packed operations where available, with scalar expansion for portable targets.

use super::*;

pub(super) fn shift_count(op: Operand) -> crate::Result<i64> {
    match op {
        Immediate(n) => Ok(n.into()),
        Imm16(n) => Ok(n.into()),
        Imm64(n) => Ok(n as i64),
        _ => Err(Lifter64::bad_operand("shift", op)),
    }
}

impl Lifter64<'_> {
    /// Keep products in 16 bits, then sum in 32 bits so no intermediate saturates.
    /// The AArch64 backend recognizes this tree as SDOT on DotProd targets.
    fn packed_dot(&mut self, reg: u16, rn: u16, rm: u16, signed: bool) {
        let a = self.packed(rn, types::I8X16);
        let b = self.packed(rm, types::I8X16);
        let acc = self.packed(reg, types::I32X4);
        let widen = |this: &mut Self, x| {
            if signed {
                [
                    this.builder.ins().swiden_low(x),
                    this.builder.ins().swiden_high(x),
                ]
            } else {
                [
                    this.builder.ins().uwiden_low(x),
                    this.builder.ins().uwiden_high(x),
                ]
            }
        };
        let [a0, a1] = widen(self, a);
        let [b0, b1] = widen(self, b);
        let [lo, hi] = [(a0, b0), (a1, b1)].map(|(x, y)| {
            let product = self.builder.ins().imul(x, y);
            let [low, high] = widen(self, product);
            self.builder.ins().iadd_pairwise(low, high)
        });
        let sum = self.builder.ins().iadd_pairwise(lo, hi);
        let result = self.builder.ins().iadd(sum, acc);
        self.put_packed(reg, result);
    }

    pub(super) fn simd_integer(
        &mut self,
        op: Opcode,
        dst: Shape,
        a: Operand,
        b: Operand,
        c: Operand,
    ) -> crate::Result<()> {
        let Shape { reg, ty, lanes } = dst;
        if self.state.v_hi.is_none()
            && matches!(op, SDOT | UDOT)
            && self
                .config
                .specialization
                .allows(crate::core::specialize::Spec::PairwiseMultiplyAdd)
            && let (
                SIMDRegisterElements(Size::Q, rn, Size::B),
                SIMDRegisterElements(Size::Q, rm, Size::B),
            ) = (a, b)
        {
            self.packed_dot(reg, rn, rm, op == SDOT);
            return Ok(());
        }
        if self.state.v_hi.is_none()
            && u32::from(lanes) * ty.bits() == 128
            && let (SIMDRegisterElements(_, rn, _), SIMDRegisterElements(_, rm, _)) = (a, b)
            && matches!(
                op,
                ADD | SUB | AND | ORR | EOR | BIC | ORN | BSL | BIT | BIF | MUL | MLA | MLS
            )
        {
            let packed = ty.by(lanes.into()).unwrap();
            let lhs = self.packed(rn, packed);
            let rhs = self.packed(rm, packed);
            let val = self.binary(op, dst, 0, lhs, rhs)?;
            self.put_packed(reg, val);
            return Ok(());
        }
        let mut values = Vec::with_capacity(lanes.into());
        for i in 0..lanes {
            let val = match op {
                EXT | ZIP1 | ZIP2 | UZP1 | UZP2 | TRN1 | TRN2 | REV16 | REV32 | REV64 => {
                    let second = u8::from(matches!(op, ZIP2 | UZP2 | TRN2));
                    let (src, index) = match op {
                        EXT => {
                            let pos = i + shift_count(c)? as u8;
                            (if pos < lanes { a } else { b }, pos % lanes)
                        }
                        ZIP1 | ZIP2 => (if i % 2 == 0 { a } else { b }, i / 2 + second * lanes / 2),
                        UZP1 | UZP2 => {
                            (if i < lanes / 2 { a } else { b }, (2 * i) % lanes + second)
                        }
                        TRN1 | TRN2 => (if i % 2 == 0 { a } else { b }, (i & !1) + second),
                        _ => {
                            let group = match op {
                                REV16 => 16,
                                REV32 => 32,
                                _ => 64,
                            };
                            (a, i ^ ((group / ty.bits()) as u8 - 1))
                        }
                    };
                    self.element(src, ty, index)?
                }
                ADDP | SMAXP | SMINP | UMAXP | UMINP => {
                    let src = if i * 2 < lanes { a } else { b };
                    let index = (2 * i) % lanes;
                    let lhs = self.element(src, ty, index)?;
                    let rhs = self.element(src, ty, index + 1)?;
                    self.binary(op, dst, i, lhs, rhs)?
                }
                ADDV | SMAXV | SMINV | UMAXV | UMINV | SADDLV | UADDLV => {
                    let src = Shape::decode(a)?;
                    let mut sum = self.lane(src.reg, src.ty, 0);
                    sum = self.extend_lane(sum, ty, op == SADDLV);
                    for j in 1..src.lanes {
                        let val = self.lane(src.reg, src.ty, j);
                        let val = self.extend_lane(val, ty, op == SADDLV);
                        sum = self.binary(op, dst, i, sum, val)?;
                    }
                    sum
                }
                SADDLP | UADDLP | SADALP | UADALP => {
                    let signed = matches!(op, SADDLP | SADALP);
                    let src = Shape::decode(a)?;
                    let lhs = self.lane(src.reg, src.ty, 2 * i);
                    let rhs = self.lane(src.reg, src.ty, 2 * i + 1);
                    let lhs = self.extend_lane(lhs, ty, signed);
                    let rhs = self.extend_lane(rhs, ty, signed);
                    let sum = self.builder.ins().iadd(lhs, rhs);
                    if matches!(op, SADALP | UADALP) {
                        let prev = self.lane(reg, ty, i);
                        self.builder.ins().iadd(prev, sum)
                    } else {
                        sum
                    }
                }
                SDOT | UDOT => {
                    let mut sum = self.lane(reg, ty, i);
                    for j in 0..4 {
                        let x = self.element(a, types::I8, 4 * i + j)?;
                        let y = match b {
                            SIMDRegisterElementsMultipleLane(_, r, Size::B, k, 4) if k < 4 => {
                                self.lane(r, types::I8, 4 * k + j)
                            }
                            _ => self.element(b, types::I8, 4 * i + j)?,
                        };
                        let x = self.extend_lane(x, ty, op == SDOT);
                        let y = self.extend_lane(y, ty, op == SDOT);
                        let product = self.builder.ins().imul(x, y);
                        sum = self.builder.ins().iadd(sum, product);
                    }
                    sum
                }
                XTN | XTN2 | SHRN | SHRN2 | RSHRN | RSHRN2 | ADDHN | ADDHN2 | SUBHN | SUBHN2
                | RADDHN | RADDHN2 | RSUBHN | RSUBHN2 => self.narrow_lane(op, dst, i, a, b)?,
                SSHLL | SSHLL2 | USHLL | USHLL2 | SHLL | SHLL2 | SADDL | SADDL2 | UADDL
                | UADDL2 | SSUBL | SSUBL2 | USUBL | USUBL2 | SADDW | SADDW2 | UADDW | UADDW2
                | SSUBW | SSUBW2 | USUBW | USUBW2 | SMULL | SMULL2 | UMULL | UMULL2 | SMLAL
                | SMLAL2 | UMLAL | UMLAL2 | SMLSL | SMLSL2 | UMLSL | UMLSL2 | SABDL | SABDL2
                | UABDL | UABDL2 | SABAL | SABAL2 | UABAL | UABAL2 => {
                    self.long_lane(op, dst, i, a, b)?
                }
                _ => {
                    let x = self.element(a, ty, i)?;
                    match op {
                        ABS => self.builder.ins().iabs(x),
                        NEG => self.builder.ins().ineg(x),
                        NOT => self.builder.ins().bnot(x),
                        RBIT => self.builder.ins().bitrev(x),
                        CNT => self.builder.ins().popcnt(x),
                        CLZ => self.builder.ins().clz(x),
                        CLS => self.builder.ins().cls(x),
                        FNEG => self.builder.ins().bxor_imm_u(x, 1i64 << (ty.bits() - 1)),
                        FABS => self.builder.ins().band_imm_u(x, !(1i64 << (ty.bits() - 1))),
                        SHL | SLI | SRI | USHR | SSHR | SRSHR | URSHR | SSRA | USRA | SRSRA
                        | URSRA => self.shift_lane(op, dst, i, x, shift_count(b)?),
                        _ => {
                            let y = self.element(b, ty, i)?;
                            self.binary(op, dst, i, x, y)?
                        }
                    }
                }
            };
            values.push(val);
        }
        self.put_lanes(reg, ty, &values);
        Ok(())
    }

    fn binary(
        &mut self,
        op: Opcode,
        dst: Shape,
        i: u8,
        x: Value,
        y: Value,
    ) -> crate::Result<Value> {
        let ty = self.builder.func.dfg.value_type(x);
        let prev = |this: &mut Self| {
            if ty.is_vector() {
                this.packed(dst.reg, ty)
            } else {
                this.lane(dst.reg, ty, i)
            }
        };
        Ok(match op {
            ADD | ADDP | ADDV | SADDLV | UADDLV => self.builder.ins().iadd(x, y),
            SUB => self.builder.ins().isub(x, y),
            AND => self.builder.ins().band(x, y),
            ORR => self.builder.ins().bor(x, y),
            EOR => self.builder.ins().bxor(x, y),
            ORN => self.builder.ins().bor_not(x, y),
            BIC => self.builder.ins().band_not(x, y),
            BSL | BIT | BIF => {
                let d = prev(self);
                let (mask, yes, no) = match op {
                    BSL => (d, x, y),
                    BIT => (y, x, d),
                    _ => (y, d, x),
                };
                let a = self.builder.ins().band(yes, mask);
                let b = self.builder.ins().band_not(no, mask);
                self.builder.ins().bor(a, b)
            }
            MUL => self.builder.ins().imul(x, y),
            MLA | MLS => {
                let d = prev(self);
                let product = self.builder.ins().imul(x, y);
                if op == MLA {
                    self.builder.ins().iadd(d, product)
                } else {
                    self.builder.ins().isub(d, product)
                }
            }
            SMAX | SMAXP | SMAXV => self.builder.ins().smax(x, y),
            SMIN | SMINP | SMINV => self.builder.ins().smin(x, y),
            UMAX | UMAXP | UMAXV => self.builder.ins().umax(x, y),
            UMIN | UMINP | UMINV => self.builder.ins().umin(x, y),
            SABD | UABD | SABA | UABA => {
                let (hi, lo) = if matches!(op, SABD | SABA) {
                    (self.builder.ins().smax(x, y), self.builder.ins().smin(x, y))
                } else {
                    (self.builder.ins().umax(x, y), self.builder.ins().umin(x, y))
                };
                let diff = self.builder.ins().isub(hi, lo);
                if matches!(op, SABA | UABA) {
                    let d = prev(self);
                    self.builder.ins().iadd(d, diff)
                } else {
                    diff
                }
            }
            SHADD | UHADD | SRHADD | URHADD | SHSUB | UHSUB => {
                let signed = matches!(op, SHADD | SRHADD | SHSUB);
                let wide = ty.double_width().unwrap();
                let a = self.extend_lane(x, wide, signed);
                let b = self.extend_lane(y, wide, signed);
                let mut result = if matches!(op, SHSUB | UHSUB) {
                    self.builder.ins().isub(a, b)
                } else {
                    self.builder.ins().iadd(a, b)
                };
                if matches!(op, SRHADD | URHADD) {
                    result = self.builder.ins().iadd_imm_s(result, 1);
                }
                let half = self.builder.ins().ushr_imm_u(result, 1);
                self.builder.ins().ireduce(ty, half)
            }
            CMEQ | CMGT | CMGE | CMLT | CMLE | CMHI | CMHS | CMTST => {
                let cond = match op {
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
                    _ => {
                        let common = self.builder.ins().band(x, y);
                        self.builder.ins().icmp_imm_u(IntCC::NotEqual, common, 0)
                    }
                };
                let bit = self.extend_lane(cond, ty, false);
                self.builder.ins().ineg(bit)
            }
            _ => return Err(unsupported(op)),
        })
    }

    fn shift_lane(&mut self, op: Opcode, dst: Shape, i: u8, x: Value, amount: i64) -> Value {
        let bits = i64::from(dst.ty.bits());
        if matches!(op, SHL | SLI) {
            let shifted = self.builder.ins().ishl_imm_u(x, amount);
            if op == SHL {
                return shifted;
            }
            let prev = self.lane(dst.reg, dst.ty, i);
            let low = self
                .builder
                .ins()
                .band_imm_u(prev, (1u64 << amount).wrapping_sub(1) as i64);
            return self.builder.ins().bor(shifted, low);
        }
        let signed = matches!(op, SSHR | SRSHR | SSRA | SRSRA);
        // A64 allows shifts by the entire lane width. CLIF masks the shift count.
        let mut result = if signed {
            self.builder.ins().sshr_imm_u(x, amount.min(bits - 1))
        } else if amount == bits {
            self.builder.ins().iconst(dst.ty, 0)
        } else {
            self.builder.ins().ushr_imm_u(x, amount)
        };
        if matches!(op, SRSHR | URSHR | SRSRA | URSRA) {
            let last = self.builder.ins().ushr_imm_u(x, amount - 1);
            let round = self.builder.ins().band_imm_u(last, 1);
            result = self.builder.ins().iadd(result, round);
        }
        if matches!(op, SSRA | USRA | SRSRA | URSRA) {
            let prev = self.lane(dst.reg, dst.ty, i);
            result = self.builder.ins().iadd(prev, result);
        } else if op == SRI {
            let prev = self.lane(dst.reg, dst.ty, i);
            let high = self
                .builder
                .ins()
                .band_imm_u(prev, -1i64 << (bits - amount));
            result = self.builder.ins().bor(high, result);
        }
        result
    }

    fn narrow_lane(
        &mut self,
        op: Opcode,
        dst: Shape,
        i: u8,
        a: Operand,
        b: Operand,
    ) -> crate::Result<Value> {
        let src = Shape::decode(a)?;
        let high = dst.lanes == 2 * src.lanes;
        if high && i < src.lanes {
            return Ok(self.lane(dst.reg, dst.ty, i));
        }
        let index = i % src.lanes;
        let mut x = self.lane(src.reg, src.ty, index);
        let shift = match op {
            XTN | XTN2 => 0,
            SHRN | SHRN2 | RSHRN | RSHRN2 => shift_count(b)?,
            _ => {
                let y = self.element(b, src.ty, index)?;
                x = if matches!(op, ADDHN | ADDHN2 | RADDHN | RADDHN2) {
                    self.builder.ins().iadd(x, y)
                } else {
                    self.builder.ins().isub(x, y)
                };
                i64::from(dst.ty.bits())
            }
        };
        if matches!(op, RSHRN | RSHRN2 | RADDHN | RADDHN2 | RSUBHN | RSUBHN2) {
            x = self.builder.ins().iadd_imm_s(x, 1i64 << (shift - 1));
        }
        let shifted = self.builder.ins().ushr_imm_u(x, shift);
        Ok(self.builder.ins().ireduce(dst.ty, shifted))
    }

    fn long_lane(
        &mut self,
        op: Opcode,
        dst: Shape,
        i: u8,
        a: Operand,
        b: Operand,
    ) -> crate::Result<Value> {
        let high = matches!(
            op,
            SSHLL2
                | USHLL2
                | SHLL2
                | SADDL2
                | UADDL2
                | SSUBL2
                | USUBL2
                | SADDW2
                | UADDW2
                | SSUBW2
                | USUBW2
                | SMULL2
                | UMULL2
                | SMLAL2
                | UMLAL2
                | SMLSL2
                | UMLSL2
                | SABDL2
                | UABDL2
                | SABAL2
                | UABAL2
        );
        let signed = matches!(
            op,
            SSHLL
                | SSHLL2
                | SADDL
                | SADDL2
                | SSUBL
                | SSUBL2
                | SADDW
                | SADDW2
                | SSUBW
                | SSUBW2
                | SMULL
                | SMULL2
                | SMLAL
                | SMLAL2
                | SMLSL
                | SMLSL2
                | SABDL
                | SABDL2
                | SABAL
                | SABAL2
        );
        let ty = dst.ty;
        let narrow = ty.half_width().unwrap();
        let index = if high { i + dst.lanes } else { i };
        let x = if matches!(
            op,
            SADDW | SADDW2 | UADDW | UADDW2 | SSUBW | SSUBW2 | USUBW | USUBW2
        ) {
            self.element(a, ty, i)?
        } else {
            let x = self.element(a, narrow, index)?;
            self.extend_lane(x, ty, signed)
        };
        if matches!(op, SSHLL | SSHLL2 | USHLL | USHLL2 | SHLL | SHLL2) {
            return Ok(self.builder.ins().ishl_imm_u(x, shift_count(b)?));
        }
        let y = self.element(b, narrow, index)?;
        let y = self.extend_lane(y, ty, signed);
        let value = match op {
            SADDL | SADDL2 | UADDL | UADDL2 | SADDW | SADDW2 | UADDW | UADDW2 => {
                self.builder.ins().iadd(x, y)
            }
            SSUBL | SSUBL2 | USUBL | USUBL2 | SSUBW | SSUBW2 | USUBW | USUBW2 => {
                self.builder.ins().isub(x, y)
            }
            SABDL | SABDL2 | UABDL | UABDL2 | SABAL | SABAL2 | UABAL | UABAL2 => {
                let diff = self.builder.ins().isub(x, y);
                self.builder.ins().iabs(diff)
            }
            _ => self.builder.ins().imul(x, y),
        };
        Ok(match op {
            SABAL | SABAL2 | UABAL | UABAL2 | SMLAL | SMLAL2 | UMLAL | UMLAL2 => {
                let prev = self.lane(dst.reg, ty, i);
                self.builder.ins().iadd(prev, value)
            }
            SMLSL | SMLSL2 | UMLSL | UMLSL2 => {
                let prev = self.lane(dst.reg, ty, i);
                self.builder.ins().isub(prev, value)
            }
            _ => value,
        })
    }
}
