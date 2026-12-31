//! aarch64 guest frontend: registers, context, yaxpeax-arm decode, sync and semantics,
//! wired together through the [`GuestArch`] impl for [`Aarch64`].

pub mod context;
pub mod decode;
pub mod pin;
pub mod regs;
pub mod semantics;
pub mod sync;

use crate::core::exit::{ExitReason, TransferKind};
use crate::core::pin::{PinnedReg, RegClass};
use crate::core::{GuestArch, LiftEngine, LifterConfig};
use cranelift::prelude::*;
use cranelift_frontend::{FunctionBuilder, Variable};

use context::Aarch64RegisterContext;
use decode::A64Instr;
use regs::{Aarch64RegState, FLAG_NAMES, FLAG_ORDER, GPR_NAMES, GPR_ORDER};

pub struct Aarch64;

pub type Lifter64<'a> = LiftEngine<'a, Aarch64>;

impl GuestArch for Aarch64 {
    /// A complete A64 instruction occupies four bytes.
    const MAX_INSTRUCTION_LEN: u64 = 4;

    /// `BL` only writes X30.
    const CALLS_USE_STACK: bool = false;

    type Instr = A64Instr;
    type RegState = Aarch64RegState;

    fn supports_aggregate_abi(
        abi: &crate::core::abi::CallAbi,
        plan: &crate::core::aggregate::AggregateSignature,
    ) -> bool {
        use crate::core::abi::CallAbi;
        *abi == CallAbi::apple_aapcs64() || (!plan.requires_apple() && *abi == CallAbi::aapcs64())
    }

    fn image_base_offset() -> i32 {
        std::mem::offset_of!(Aarch64RegisterContext, control.image_base) as i32
    }

    fn pc_offset() -> i32 {
        std::mem::offset_of!(Aarch64RegisterContext, pc) as i32
    }

    fn exit_reason_offset() -> i32 {
        std::mem::offset_of!(Aarch64RegisterContext, control.exit_reason) as i32
    }

    fn exit_code_offset() -> i32 {
        std::mem::offset_of!(Aarch64RegisterContext, control.exit_code) as i32
    }

    fn imported_function_va_offset() -> i32 {
        std::mem::offset_of!(Aarch64RegisterContext, control.imported_function_va) as i32
    }

    fn fp_environment(
        environment: crate::core::fpenv::FpEnvironment,
    ) -> Option<crate::core::fpenv::GuestFpEnvironment> {
        // FEAT_AFP and an x86-64 host both change which NaN is propagated, among others.
        (environment == crate::core::fpenv::FpEnvironment::Native { afp: false })
            .then_some(context::FP_ENVIRONMENT)
    }

    fn block_link_offsets() -> Option<crate::core::link::BlockLinkOffsets> {
        Some(crate::core::link::BlockLinkOffsets {
            table: std::mem::offset_of!(Aarch64RegisterContext, link_table) as i32,
            hit: std::mem::offset_of!(Aarch64RegisterContext, link_hit) as i32,
        })
    }

    fn host_frame_offsets() -> Option<crate::core::hostframe::HostFrameOffsets> {
        Some(crate::core::hostframe::HostFrameOffsets {
            depth: std::mem::offset_of!(Aarch64RegisterContext, host_frame_depth) as i32,
        })
    }

    fn side_stack_offsets() -> Option<crate::core::sidestack::SideStackOffsets> {
        Some(crate::core::sidestack::SideStackOffsets {
            top: std::mem::offset_of!(Aarch64RegisterContext, side_stack) as i32,
            matched: std::mem::offset_of!(Aarch64RegisterContext, matched_returns) as i32,
            missed: std::mem::offset_of!(Aarch64RegisterContext, missed_returns) as i32,
        })
    }

    fn call_return_offsets() -> Option<crate::core::callret::CallRetOffsets> {
        Some(crate::core::callret::CallRetOffsets {
            base: std::mem::offset_of!(Aarch64RegisterContext, callret_base) as i32,
            offset: std::mem::offset_of!(Aarch64RegisterContext, callret_off) as i32,
        })
    }

    fn pinned_slot_type(reg: PinnedReg, config: &LifterConfig) -> Option<Type> {
        match reg.class {
            RegClass::Gpr => {
                (reg.index <= regs::ZR || pin::LAZY_FLAGS.contains(&reg)).then_some(types::I64)
            }
            RegClass::Vector => {
                (config.use_vector_xmm && reg.index < regs::V_COUNT as u16).then_some(types::I64X2)
            }
        }
    }

    fn pinned_slot_var(state: &Self::RegState, reg: PinnedReg) -> Option<Variable> {
        if let Some(i) = pin::LAZY_FLAGS.iter().position(|&r| r == reg) {
            return Some(state.lazy_flags?[i]);
        }
        match reg.class {
            RegClass::Gpr if reg.index == regs::ZR => Some(state.sp),
            RegClass::Gpr => state.gprs.get(usize::from(reg.index)).copied(),
            RegClass::Vector => state.v.get(reg.index as usize).copied(),
        }
    }

    fn pinned_slot_offset(reg: PinnedReg) -> Option<i32> {
        match reg.class {
            RegClass::Gpr if reg.index == regs::ZR => Some(Aarch64RegState::get_sp_offset()),
            RegClass::Gpr => {
                (reg.index < regs::ZR).then(|| Aarch64RegState::get_gpr_offset(reg.index))
            }
            RegClass::Vector => {
                (reg.index < regs::V_COUNT as u16).then(|| Aarch64RegState::v_offset(reg.index))
            }
        }
    }

    fn pinned_abi_supported(abi: &crate::core::pin::PinnedAbi) -> bool {
        let count = pin::LAZY_FLAGS.iter().filter(|&&r| abi.contains(r)).count();
        count == 0 || count == pin::LAZY_FLAGS.len()
    }

    fn load_unplaced_pinned(
        builder: &mut FunctionBuilder,
        ctx: Value,
        flags: MemFlagsData,
        reg: PinnedReg,
    ) -> Value {
        pin::load(builder, ctx, flags, reg)
    }

    fn store_unplaced_pinned(
        builder: &mut FunctionBuilder,
        ctx: Value,
        flags: MemFlagsData,
        slots: &[(PinnedReg, Value)],
    ) {
        pin::store(builder, ctx, flags, slots)
    }

    fn settle_pinned(lifter: &mut Lifter64<'_>) {
        lifter.settle_flags();
    }

    fn publish_unplaced_pinned(lifter: &mut Lifter64<'_>) -> crate::Result<()> {
        if lifter.state.lazy_flags.is_some() {
            <Self as crate::core::bridge_emit::BridgeState>::publish(
                lifter,
                crate::core::bridge::RegMask::NONE.with_flags(),
            )?;
        }
        Ok(())
    }

    fn reload_unplaced_pinned(lifter: &mut Lifter64<'_>) -> crate::Result<()> {
        if lifter.state.lazy_flags.is_some() {
            <Self as crate::core::bridge_emit::BridgeState>::reload(
                lifter,
                crate::core::bridge::RegMask::NONE.with_flags(),
            )?;
            lifter.settle_flags();
        }
        Ok(())
    }

    fn vector_operands(i: &A64Instr) -> u16 {
        decode::vector_mask(i) as u16
    }

    fn block_started(lifter: &mut Lifter64<'_>) {
        lifter.state.flag_source = None;
        lifter.state.flags_dirty = false;
    }

    fn may_fault(i: &A64Instr) -> bool {
        use yaxpeax_arm::armv8::a64::{Opcode, Operand::*};
        matches!(i.inst.opcode, Opcode::LDR | Opcode::LDRSW)
            || i.inst.operands.iter().any(|op| {
                matches!(
                    op,
                    RegPreIndex(..) | RegPostIndex(..) | RegRegOffset(..) | RegPostIndexReg(..)
                )
            })
    }

    fn fault_state(lifter: &mut Lifter64<'_>) -> Vec<(crate::core::fault::Field, Value)> {
        lifter.fault_state()
    }

    fn flag_vars(state: &Self::RegState) -> Vec<Variable> {
        let encoded = state.lazy_flags.into_iter().flatten();
        state.flags.into_iter().chain(encoded).collect()
    }

    fn context_ptr_var(state: &Self::RegState) -> Variable {
        state.context_ptr
    }

    fn image_base_var(state: &Self::RegState) -> Variable {
        state.image_base
    }

    fn new_state(builder: &mut FunctionBuilder, config: &LifterConfig) -> Self::RegState {
        Aarch64RegState::from_config(builder, config)
    }

    fn decode_region(bytes: &[u8], ip: u64) -> Vec<Self::Instr> {
        decode::decode_region(bytes, ip)
    }

    fn decode_one(bytes: &[u8], ip: u64) -> Option<Self::Instr> {
        decode::decode_one(bytes, ip)
    }

    fn instr_ip(i: &Self::Instr) -> u64 {
        decode::instr_ip(i)
    }

    fn instr_next_ip(i: &Self::Instr) -> u64 {
        decode::instr_next_ip(i)
    }

    fn is_invalid(i: &Self::Instr) -> bool {
        decode::is_invalid(i)
    }

    fn control_flow(i: &Self::Instr) -> crate::arch::ControlFlow {
        decode::control_flow(i)
    }

    /// One alias region per constant-offset field ([`crate::core::alias`]).
    fn context_fields(config: &LifterConfig) -> Vec<(i32, &'static str)> {
        let mut fields: Vec<(i32, &'static str)> = Vec::with_capacity(128);
        for (&reg, &name) in GPR_ORDER.iter().zip(GPR_NAMES.iter()) {
            fields.push((Aarch64RegState::get_gpr_offset(reg), name));
        }
        fields.push((Aarch64RegState::get_sp_offset(), "sp"));
        for (&flag, &name) in FLAG_ORDER.iter().zip(FLAG_NAMES.iter()) {
            fields.push((Aarch64RegState::get_flag_offset(flag), name));
        }
        fields.push((Aarch64RegState::get_tpidr_offset(), "tpidr_el0"));
        fields.push((context::TPIDRRO_OFFSET, "tpidrro_el0"));
        for (reg, &name) in regs::V_NAMES.iter().enumerate() {
            let offset = Aarch64RegState::v_offset(reg as u16);
            fields.push((offset, name));
            if !config.use_vector_xmm {
                fields.push((offset + 8, name));
            }
        }
        fields.push((Self::pc_offset(), "pc"));
        fields.push((Self::image_base_offset(), "image_base"));
        fields.push((Self::exit_reason_offset(), "exit_reason"));
        fields.push((Self::exit_code_offset(), "exit_code"));
        fields.push((Self::imported_function_va_offset(), "imported_function_va"));
        let link = Self::block_link_offsets().unwrap();
        let ring = Self::call_return_offsets().unwrap();
        let stack = Self::side_stack_offsets().unwrap();
        fields.extend([
            (context::FP_ENVIRONMENT.guest_control_offset, "fpcr"),
            (context::FP_ENVIRONMENT.guest_status_offset, "fpsr"),
            (
                context::FP_ENVIRONMENT.host_control_offset,
                "host_fp_control",
            ),
            (context::EXCLUSIVE_ADDRESS, "exclusive_address"),
            (context::EXCLUSIVE_VALUE, "exclusive_value"),
            (context::EXCLUSIVE_SIZE, "exclusive_size"),
            (link.table, "link_table"),
            (link.hit, "link_hit"),
            (ring.base, "callret_base"),
            (ring.offset, "callret_off"),
            (
                Self::host_frame_offsets().unwrap().depth,
                "host_frame_depth",
            ),
            (stack.top, "side_stack"),
            (stack.matched, "matched_returns"),
            (stack.missed, "missed_returns"),
        ]);
        let callbacks = Self::callback_offsets();
        fields.push((callbacks.syscall, "callbacks.handle_syscall"));
        fields.push((
            callbacks.interpreter_fallback,
            "callbacks.interpreter_fallback",
        ));
        fields
    }

    fn callback_offsets() -> crate::core::callback::CallbackOffsets {
        crate::core::callback::CallbackOffsets {
            syscall: std::mem::offset_of!(Aarch64RegisterContext, callbacks.handle_syscall) as i32,
            interpreter_fallback: std::mem::offset_of!(
                Aarch64RegisterContext,
                callbacks.interpreter_fallback
            ) as i32,
        }
    }

    fn emit_return_exit(lifter: &mut LiftEngine<'_, Self>, target: Value) -> crate::Result<()> {
        if lifter.block_link_active() || lifter.config.exit_trampoline_address.is_some() {
            return lifter.emit_return_exit(target);
        }
        lifter.sync_to_context(Some(target), ExitReason::Return)?;
        lifter.write_exit_code(TransferKind::Return as u32);
        lifter.emit_host_return();
        Ok(())
    }

    fn lift_instruction(lifter: &mut LiftEngine<'_, Self>, i: &Self::Instr) -> crate::Result<()> {
        lifter.handle_instruction(i)
    }

    fn load_state_from_context(lifter: &mut LiftEngine<'_, Self>) -> crate::Result<()> {
        lifter.load_state_from_context()
    }

    fn sync_registers(lifter: &mut LiftEngine<'_, Self>) -> crate::Result<()> {
        lifter.sync_registers()
    }

    fn sync_to_context(
        lifter: &mut LiftEngine<'_, Self>,
        pc: Option<Value>,
        reason: ExitReason,
    ) -> crate::Result<()> {
        lifter.sync_to_context(pc, reason)
    }
}
