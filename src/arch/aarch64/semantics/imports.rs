//! AAPCS64 imports. BL has already written LR and leaves SP unchanged.

use super::Lifter64;
use crate::arch::aarch64::Aarch64;
use crate::core::abi::{ArgLocation, CallAbi, GuestReg, StackArgs};
use crate::core::bridge::ImportKind;
use crate::core::exit::ExitReason;
use crate::core::{FastCall, GuestArch, fat_to_cl_type};
use crate::function_traits::FunctionArgumentType as T;
use cranelift::prelude::*;
use cranelift_codegen::ir::{FuncRef, Inst};

impl CallAbi {
    /// Base AAPCS64 with eight-byte stack slots.
    pub fn aapcs64() -> Self {
        Self {
            name: "aapcs64",
            int_arg_regs: (0..8).map(GuestReg).collect(),
            fp_arg_regs: (0..8).collect(),
            unified_arg_slots: false,
            stack_args: Some(StackArgs {
                reserved_bytes: 0,
                slot_bytes: 8,
            }),
            extend_narrow_returns: false,
            int_ret_reg: GuestReg(0),
            fp_ret_reg: 0,
            host_call_conv: None,
        }
    }

    /// Apple packs fixed stack arguments and passes anonymous values in stack words.
    pub fn apple_aapcs64() -> Self {
        Self {
            name: "apple_aapcs64",
            stack_args: Some(StackArgs::NATURAL),
            extend_narrow_returns: true,
            ..Self::aapcs64()
        }
    }

    pub(crate) fn anonymous_stack_slot(&self) -> Option<u32> {
        (*self == Self::apple_aapcs64()).then_some(crate::core::aggregate::EIGHTBYTE as u32)
    }
}

impl Lifter64<'_> {
    pub(super) fn call_import(&mut self, va: u64, import: ImportKind) -> crate::Result<()> {
        if let ImportKind::Fast(import) = &import
            && import.abi.int_arg_regs.iter().all(|r| r.0 < 31)
            && import.abi.int_ret_reg.0 < 31
            && import.abi.fp_arg_regs.iter().all(|&r| r < 32)
            && import.abi.fp_ret_reg < 32
            && let Some(call) = self.fast_call_for(va)
        {
            if let Some(plan) = &call.aggregate {
                self.aggregate_import(call.target, plan, &call.abi);
            } else {
                self.fast_import(call);
            }
            return Ok(());
        }
        self.returns_from_outside_to(self.current_ip);
        let target = self.runtime_addr(va);
        if let ImportKind::Bridge(bridge) = import {
            return self.emit_bridge_call(&bridge, target, None, ExitReason::ImportedFunctionCall);
        }
        let ctx = self.builder.use_var(self.state.context_ptr);
        self.ctx_store(target, ctx, Aarch64::imported_function_va_offset());
        self.sync_to_context(None, ExitReason::ImportedFunctionCall)?;
        self.emit_host_return();
        self.block_terminated = true;
        Ok(())
    }

    fn fast_import(&mut self, call: FastCall) {
        let args = call
            .abi
            .place_args(&call.arg_types)
            .expect("validated fast call");
        let values: Vec<_> = args
            .into_iter()
            .map(|(kind, loc)| self.import_arg(kind, loc))
            .collect();
        let inst = self.call_native(call.target, &values);
        if let Some(&val) = self.builder.inst_results(inst).first() {
            let reg = if self.builder.func.dfg.value_type(val).is_float() {
                call.abi.fp_ret_reg.into()
            } else {
                call.abi.int_ret_reg.0 as u16
            };
            self.scalar_result(reg, val, call.arg_types[0], &call.abi);
        }
    }

    pub(super) fn import_arg(&mut self, kind: T, location: ArgLocation) -> Value {
        let ty = fat_to_cl_type(kind).expect("scalar argument");
        match location {
            ArgLocation::IntReg(reg) => self.read_reg_val(reg.0 as u16, false, ty),
            ArgLocation::FpReg(reg) => {
                let bits = self.lane(reg.into(), ty.as_int(), 0);
                self.builder.ins().bitcast(ty, MemFlagsData::new(), bits)
            }
            ArgLocation::Stack(offset) => {
                let sp = self.builder.use_var(self.state.sp);
                let ptr = self.builder.ins().iadd_imm_s(sp, i64::from(offset));
                self.builder.ins().load(ty, self.guest_flags, ptr, 0)
            }
        }
    }

    pub(super) fn call_native(&mut self, target: FuncRef, values: &[Value]) -> Inst {
        self.publish_side_stack();
        let host = self.begin_host_call();
        let inst = self.builder.ins().call(target, values);
        self.end_host_call(host);
        inst
    }

    pub(super) fn scalar_result(&mut self, reg: u16, val: Value, ty: T, abi: &CallAbi) {
        // Apple callers consume narrow signed results as an extended W register.
        let val = if abi.extend_narrow_returns && matches!(ty, T::SignedByte | T::SignedHalfword) {
            self.builder.ins().sextend(types::I32, val)
        } else {
            val
        };
        self.import_result(reg, val);
    }

    pub(super) fn import_result(&mut self, reg: u16, val: Value) {
        let ty = self.builder.func.dfg.value_type(val);
        if ty.is_float() {
            let bits = self
                .builder
                .ins()
                .bitcast(ty.as_int(), MemFlagsData::new(), val);
            self.put_lanes(reg, ty.as_int(), &[bits]);
        } else {
            let val = if ty == types::I64 {
                val
            } else {
                self.builder.ins().uextend(types::I64, val)
            };
            self.write_reg_val(reg, false, types::I64, val);
        }
    }
}
