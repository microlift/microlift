//! Advanced SIMD and scalar FP share V0..V31. Lane zero holds the least significant bits.

mod crypto;
mod float;
mod integer;
mod packed;
mod saturating;
mod table;
mod transfer;

use super::{A64Instr, Lifter64, size_ty};
use crate::MicroliftError;
use crate::core::regsync::RegSlot;
use cranelift::prelude::*;
use cranelift_codegen::ir::{InstructionData, Opcode as ClifOpcode};
use std::cmp::Ordering;
use yaxpeax_arm::armv8::a64::{Opcode, Opcode::*, Operand, Operand::*, SIMDSizeCode as Size};

fn scalar(size: Size) -> Type {
    match size {
        Size::B => types::I8,
        Size::H => types::I16,
        Size::S => types::I32,
        Size::D => types::I64,
        Size::Q => types::I128,
    }
}

fn unsupported(op: Opcode) -> MicroliftError {
    MicroliftError::UnsupportedInstruction {
        mnemonic: format!("{op:?}"),
    }
}

#[derive(Clone, Copy)]
struct Shape {
    reg: u16,
    ty: Type,
    lanes: u8,
}

impl Shape {
    fn decode(op: Operand) -> crate::Result<Self> {
        let (reg, ty, lanes) = match op {
            SIMDRegister(size, reg) if size != Size::Q => (reg, scalar(size), 1),
            SIMDRegisterElements(width, reg, size) if size != Size::Q => {
                let ty = scalar(size);
                (reg, ty, (scalar(width).bits() / ty.bits()) as u8)
            }
            _ => return Err(Lifter64::bad_operand("simd", op)),
        };
        Ok(Self { reg, ty, lanes })
    }
}

impl Lifter64<'_> {
    fn v_cast(&mut self, v: Value, ty: Type) -> Value {
        if self.builder.func.dfg.value_type(v) == ty {
            return v;
        }
        let flags = MemFlagsData::new().with_endianness(cranelift_codegen::ir::Endianness::Little);
        self.builder.ins().bitcast(ty, flags, v)
    }

    fn packed(&mut self, reg: u16, ty: Type) -> Value {
        let v = self.builder.use_var(self.state.v[reg as usize]);
        self.v_cast(v, ty)
    }

    fn put_packed(&mut self, reg: u16, value: Value) {
        let v = self.v_cast(value, types::I64X2);
        self.builder.def_var(self.state.v[reg as usize], v);
        self.mark_written(RegSlot::Vec(reg as u8));
    }

    /// The instruction that computed `v`, looking through casts between vectors.
    fn definition(&self, mut v: Value) -> Option<InstructionData> {
        let dfg = &self.builder.func.dfg;
        loop {
            let inst = dfg.value_def(dfg.resolve_aliases(v)).inst()?;
            match dfg.insts[inst] {
                InstructionData::LoadNoOffset {
                    opcode: ClifOpcode::Bitcast,
                    arg,
                    ..
                } if dfg.value_type(arg).is_vector() => v = arg,
                data => return Some(data),
            }
        }
    }

    /// The scalar `reg` was last set to, if every bit above it is known to be zero.
    fn scalar_in(&mut self, reg: u16) -> Option<Value> {
        let v = self.builder.use_var(self.state.v[reg as usize]);
        match self.definition(v)? {
            InstructionData::Unary {
                opcode: ClifOpcode::ScalarToVector,
                arg,
            } => Some(arg),
            _ => None,
        }
    }

    /// A 32 or 64-bit lane as a floating-point value, which leaves it in a vector register.
    fn float_lane(&mut self, reg: u16, ty: Type, index: u8) -> Value {
        if self.state.v_hi.is_some() {
            let v = self.lane(reg, ty.as_int(), index);
            return self.v_cast(v, ty);
        }
        if index == 0
            && let Some(v) = self.scalar_in(reg)
            && self.builder.func.dfg.value_type(v).bits() == ty.bits()
        {
            return self.v_cast(v, ty);
        }
        let v = self.packed(reg, ty.by(128 / ty.bits()).unwrap());
        self.builder.ins().extractlane(v, index)
    }

    pub(super) fn lane(&mut self, reg: u16, ty: Type, index: u8) -> Value {
        let bits = ty.bits();
        let pos = bits * u32::from(index);
        debug_assert!(pos < 128);
        if self.state.v_hi.is_none()
            && let Some(v) = self.scalar_in(reg)
        {
            let known = self.builder.func.dfg.value_type(v);
            if pos >= known.bits() {
                return self.builder.ins().iconst(ty, 0);
            }
            if pos == 0 {
                let v = self.v_cast(v, known.as_int());
                return match bits.cmp(&known.bits()) {
                    Ordering::Less => self.builder.ins().ireduce(ty, v),
                    Ordering::Equal => v,
                    Ordering::Greater => self.builder.ins().uextend(ty, v),
                };
            }
        }
        let Some(hi) = &self.state.v_hi else {
            let v = self.packed(reg, ty.by(128 / bits).unwrap());
            return self.builder.ins().extractlane(v, index);
        };
        let var = if pos >= 64 {
            hi[reg as usize]
        } else {
            self.state.v[reg as usize]
        };
        let mut v = self.builder.use_var(var);
        if pos % 64 != 0 {
            v = self.builder.ins().ushr_imm_u(v, i64::from(pos % 64));
        }
        if ty == types::I64 {
            v
        } else {
            self.builder.ins().ireduce(ty, v)
        }
    }

    /// Commit after reading all operands. Scalar and D writes clear every higher bit.
    /// The lanes may be floating-point values as wide as `ty`.
    pub(super) fn put_lanes(&mut self, reg: u16, ty: Type, lanes: &[Value]) {
        let bits = ty.bits();
        debug_assert!(!lanes.is_empty() && lanes.len() as u32 * bits <= 128);
        if self.state.v_hi.is_none() {
            let ty = self.builder.func.dfg.value_type(lanes[0]);
            let packed = ty.by(128 / bits).unwrap();
            let mut v = self.builder.ins().scalar_to_vector(packed, lanes[0]);
            for (i, &lane) in lanes.iter().enumerate().skip(1) {
                let lane = self.v_cast(lane, ty);
                v = self.builder.ins().insertlane(v, lane, i as u8);
            }
            self.put_packed(reg, v);
            return;
        }
        let per_half = (64 / bits) as usize;
        for half in 0..2 {
            let mut v = self.builder.ins().iconst(types::I64, 0);
            for (i, &lane) in lanes
                .iter()
                .skip(half * per_half)
                .take(per_half)
                .enumerate()
            {
                let lane = self.v_cast(lane, ty);
                let wide = if ty == types::I64 {
                    lane
                } else {
                    self.builder.ins().uextend(types::I64, lane)
                };
                let part = self
                    .builder
                    .ins()
                    .ishl_imm_u(wide, i as i64 * i64::from(bits));
                v = self.builder.ins().bor(v, part);
            }
            let (var, slot) = if half == 0 {
                (self.state.v[reg as usize], RegSlot::Vec(reg as u8))
            } else {
                (
                    self.state.v_hi.as_ref().unwrap()[reg as usize],
                    RegSlot::VecHi(reg as u8),
                )
            };
            self.builder.def_var(var, v);
            self.mark_written(slot);
        }
    }

    fn insert_lane(&mut self, reg: u16, ty: Type, index: u8, val: Value) {
        if self.state.v_hi.is_none() {
            let ty = self.builder.func.dfg.value_type(val);
            let v = self.packed(reg, ty.by(128 / ty.bits()).unwrap());
            let result = self.builder.ins().insertlane(v, val, index);
            self.put_packed(reg, result);
        } else {
            let lanes: Vec<_> = (0..(128 / ty.bits()) as u8)
                .map(|i| {
                    if i == index {
                        val
                    } else {
                        self.lane(reg, ty, i)
                    }
                })
                .collect();
            self.put_lanes(reg, ty, &lanes);
        }
    }

    fn extend_lane(&mut self, val: Value, ty: Type, signed: bool) -> Value {
        if self.builder.func.dfg.value_type(val) == ty {
            val
        } else if signed {
            self.builder.ins().sextend(ty, val)
        } else {
            self.builder.ins().uextend(ty, val)
        }
    }

    fn element(&mut self, op: Operand, ty: Type, i: u8) -> crate::Result<Value> {
        Ok(match op {
            SIMDRegisterElementsLane(_, reg, size, index)
                if scalar(size) == ty && u32::from(index) * ty.bits() < 128 =>
            {
                self.lane(reg, ty, index)
            }
            SIMDRegisterElements(_, reg, size) | SIMDRegister(size, reg)
                if scalar(size) == ty && u32::from(i) * ty.bits() < 128 =>
            {
                self.lane(reg, ty, i)
            }
            Register(_, reg) => self.read_reg_val(reg, false, ty),
            ImmShiftMSL(n, shift) => {
                let val = (i64::from(n) << shift) | ((1i64 << shift) - 1);
                self.builder.ins().iconst(ty, val)
            }
            ImmediateDouble(d) => {
                let bits = match ty {
                    types::I64 => d.to_bits() as i64,
                    types::I32 => i64::from((d as f32).to_bits()),
                    types::I16 => {
                        // VFPExpandImm constants are normal and exactly representable in FP16.
                        let sign = (d.to_bits() >> 63) << 15;
                        let exponent = ((d.to_bits() >> 52) & 0x7ff) - (1023 - 15);
                        (sign | (exponent << 10) | ((d.to_bits() >> 42) & 0x3ff)) as i64
                    }
                    _ => return Err(Self::bad_operand("fp-imm", op)),
                };
                self.builder.ins().iconst(ty, bits)
            }
            Immediate(_) | Imm64(_) | ImmShift(..) => self.read_source(op, ty)?,
            _ => return Err(Self::bad_operand("simd-source", op)),
        })
    }

    /// Like [`Self::element`], but a 32 or 64-bit lane or immediate is a floating-point value.
    fn moved_element(&mut self, op: Operand, ty: Type, i: u8) -> crate::Result<Value> {
        let fp = match ty {
            types::I32 => types::F32,
            types::I64 => types::F64,
            _ => return self.element(op, ty, i),
        };
        match op {
            SIMDRegisterElementsLane(_, reg, size, index)
                if scalar(size) == ty && u32::from(index) * ty.bits() < 128 =>
            {
                Ok(self.float_lane(reg, fp, index))
            }
            SIMDRegisterElements(_, reg, size) | SIMDRegister(size, reg)
                if scalar(size) == ty && u32::from(i) * ty.bits() < 128 =>
            {
                Ok(self.float_lane(reg, fp, i))
            }
            ImmediateDouble(d) if fp == types::F32 => Ok(self.builder.ins().f32const(d as f32)),
            ImmediateDouble(d) => Ok(self.builder.ins().f64const(d)),
            _ => self.element(op, ty, i),
        }
    }

    /// `MOVI`, `MVNI`, `DUP`, vector `FMOV`, and `ORR` and `BIC` of an immediate.
    fn simd_move(&mut self, op: Opcode, dst: Operand, a: Operand) -> crate::Result<()> {
        let Shape { reg, ty, lanes } = Shape::decode(dst)?;
        if lanes == 1 && matches!(op, FMOV | DUP) {
            let val = self.moved_element(a, ty, 0)?;
            self.put_lanes(reg, ty, &[val]);
            return Ok(());
        }
        let bits = u32::from(lanes) * ty.bits();
        if let SIMDRegisterElementsLane(_, rn, size, index) = a
            && self.packs_simd()
            && scalar(size) == ty
            && u32::from(index) * ty.bits() < 128
        {
            let v = self.broadcast_lane(rn, ty, index);
            self.put_sized(reg, v, bits);
            return Ok(());
        }
        let mut val = self.element(a, ty, 0)?;
        if matches!(op, MVNI | BIC) {
            val = self.builder.ins().bnot(val);
        }
        if self.state.v_hi.is_none() && (bits == 128 || self.packs_simd()) {
            let packed = ty.by(128 / ty.bits()).unwrap();
            let mut v = self.builder.ins().splat(packed, val);
            if matches!(op, ORR | BIC) {
                let prev = self.packed(reg, packed);
                v = if op == ORR {
                    self.builder.ins().bor(prev, v)
                } else {
                    self.builder.ins().band(prev, v)
                };
            } else if self.constant(val) == Some(0) {
                self.put_packed(reg, v);
                return Ok(());
            }
            self.put_sized(reg, v, bits);
            return Ok(());
        }
        let mut values = vec![val; lanes as usize];
        if matches!(op, ORR | BIC) {
            for (i, lane) in values.iter_mut().enumerate() {
                let prev = self.lane(reg, ty, i as u8);
                *lane = if op == ORR {
                    self.builder.ins().bor(prev, val)
                } else {
                    self.builder.ins().band(prev, val)
                };
            }
        }
        self.put_lanes(reg, ty, &values);
        Ok(())
    }

    pub(super) fn handle_simd(&mut self, instr: &A64Instr) -> crate::Result<()> {
        let op = instr.inst.opcode;
        let [dst, a, b, c] = instr.inst.operands;
        match (op, dst, a) {
            (LDR | STR | LDUR | STUR | LDP | STP | LDNP | STNP, ..) => self.simd_transfer(instr),
            (LD1 | LD2 | LD3 | LD4 | ST1 | ST2 | ST3 | ST4 | LD1R | LD2R | LD3R | LD4R, ..) => {
                self.struct_transfer(op, dst, a)
            }
            (
                FMOV | SMOV | UMOV,
                Register(width, rd),
                SIMDRegister(size, _) | SIMDRegisterElementsLane(_, _, size, _),
            ) => {
                let ty = size_ty(width);
                let val = self.element(a, scalar(size), 0)?;
                if scalar(size).bits() > ty.bits() {
                    return Err(unsupported(op));
                }
                let val = self.extend_lane(val, ty, op == SMOV);
                self.write_reg_val(rd, false, ty, val);
                Ok(())
            }
            (INS | FMOV, SIMDRegisterElementsLane(_, rd, size, index), _) => {
                let ty = scalar(size);
                if u32::from(index) * ty.bits() >= 128 {
                    return Err(unsupported(op));
                }
                let val = self.moved_element(a, ty, 0)?;
                self.insert_lane(rd, ty, index, val);
                Ok(())
            }
            (FMOV | MOVI | MVNI | DUP, ..) | (ORR | BIC, _, ImmShift(..)) => {
                self.simd_move(op, dst, a)
            }
            (FRECPE | FRECPX | FRSQRTE | URECPE | URSQRTE | FRECPS | FRSQRTS | FMULX, ..) => {
                self.reciprocal_op(op, Shape::decode(dst)?, a, b)
            }
            (FCMP | FCMPE, ..) => self.float_compare(dst, a, op == FCMPE).map(drop),
            (FCCMP | FCCMPE, ..) => self.float_conditional_compare(instr),
            (
                FADD | FSUB | FMUL | FDIV | FSQRT | FNMUL | FMADD | FMSUB | FNMADD | FNMSUB | FMLA
                | FMLS | FABD | FMAX | FMIN | FMAXNM | FMINNM | FADDP | FMAXP | FMINP | FMAXNMP
                | FMINNMP | FMINMNP | FMAXV | FMINV | FMAXNMV | FMINNMV | FCMEQ | FCMGE | FCMGT
                | FCMLE | FCMLT | FACGE | FACGT | FRINTN | FRINTP | FRINTM | FRINTZ | FRINTA
                | FRINTI | FRINTX | SCVTF | UCVTF | FCVTNS | FCVTNU | FCVTPS | FCVTPU | FCVTMS
                | FCVTMU | FCVTZS | FCVTZU | FCVTAS | FCVTAU | FCVT | FCVTL | FCVTL2 | FCVTN
                | FCVTN2,
                ..,
            ) => self.float_op(instr),
            (
                AESE | AESD | AESMC | AESIMC | SHA1C | SHA1P | SHA1M | SHA1H | SHA1SU0 | SHA1SU1
                | SHA256H | SHA256H2 | SHA256SU0 | SHA256SU1 | SHA512H | SHA512H2 | SHA512SU0
                | SHA512SU1 | EOR3 | BCAX | RAX1 | XAR,
                ..,
            )
            | (PMULL | PMULL2, SIMDRegisterElements(_, _, Size::Q), _) => self.simd_crypto(instr),
            (FCSEL, ..) => {
                let Shape { reg, ty, .. } = Shape::decode(dst)?;
                let ConditionCode(cc) = c else {
                    return Err(unsupported(op));
                };
                let lhs = self.moved_element(a, ty, 0)?;
                let rhs = self.moved_element(b, ty, 0)?;
                let take = self.eval_condition(cc);
                let result = self.builder.ins().select(take, lhs, rhs);
                self.put_lanes(reg, ty, &[result]);
                Ok(())
            }
            (TBL | TBX, ..) => self.table_lookup(op, Shape::decode(dst)?, a, b),
            (
                SQXTN | SQXTN2 | UQXTN | UQXTN2 | SQXTUN | SQXTUN2 | SQSHRN | SQSHRN2 | UQSHRN
                | UQSHRN2 | SQSHRUN | SQSHRUN2 | SQRSHRN | SQRSHRN2 | UQRSHRN | UQRSHRN2 | SQRSHRUN
                | SQRSHRUN2,
                ..,
            ) => self.sat_narrow(op, Shape::decode(dst)?, a, b),
            (
                SQADD | UQADD | SQSUB | UQSUB | SUQADD | USQADD | SQABS | SQNEG | SQDMULL
                | SQDMULL2 | SQDMLAL | SQDMLAL2 | SQDMLSL | SQDMLSL2 | SQDMULH | SQRDMULH
                | SQRDMLAH | SQRDMLSH | SSHL | USHL | SRSHL | URSHL | SQSHL | UQSHL | SQSHLU
                | SQRSHL | UQRSHL,
                ..,
            ) => self.simd_saturating(op, Shape::decode(dst)?, a, b),
            _ => self.simd_integer(op, Shape::decode(dst)?, a, b, c),
        }
    }
}
