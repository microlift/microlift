//! Emission for runtime-supplied bridges (see [`crate::core::bridge`]).
//!
//! `extern "C" fn(ctx: *mut RegisterContext, extra: u64) -> u32`; `extra` is the callee VA.
//! 0 falls through inline, non-zero exits to the host;
//! [`RESUME_LINKED`](crate::core::bridge::RESUME_LINKED) additionally makes the exit linkable,
//! and [`RESUME_CALLED`](crate::core::bridge::RESUME_CALLED) makes it a call.

use crate::core::LiftEngine;
use crate::core::bridge::{
    BridgeImport, BridgeTarget, RESUME_CALLED, RESUME_LINKED, RegMask, bridge_signature,
};
use crate::core::exit::{ExitReason, TransferKind};
use crate::core::{GuestArch, LinkableExit};
use cranelift::prelude::*;

pub(crate) trait BridgeState: GuestArch {
    const SP_INDEX: u8;
    fn publish(lifter: &mut LiftEngine<'_, Self>, mask: RegMask) -> crate::Result<()>;
    fn reload(lifter: &mut LiftEngine<'_, Self>, mask: RegMask) -> crate::Result<()>;
}

impl<A: GuestArch> LiftEngine<'_, A> {
    /// Emit the bridge call and its two-way branch, leaving the builder in the unterminated *handled* continuation.
    /// - `callee` is stored to `imported_function_va` and passed as `extra`.
    /// - `pc` is the PC published before the call; `None` means the next instruction.
    /// - `reason` seeds `exit_reason` for a bridge that exits without writing one.
    pub(crate) fn emit_bridge_call(
        &mut self,
        bridge: &BridgeImport,
        callee: Value,
        pc: Option<Value>,
        reason: ExitReason,
    ) -> crate::Result<()>
    where
        A: BridgeState,
    {
        let effects = bridge.effects;
        // SP is always published; PC goes with it via `flush_rip_and_reason`.
        let reads = effects.reads.union(RegMask::gpr(A::SP_INDEX));

        let ctx_ptr = self.builder.use_var(A::context_ptr_var(&self.state));
        let va_offset = A::imported_function_va_offset();
        self.ctx_store(callee, ctx_ptr, va_offset);

        // The masked sync already published any flags the bridge reads.
        A::publish(self, reads)?;
        if reads == RegMask::ALL {
            self.publish_side_stack();
        } else {
            self.publish_pinned_registers_outside(reads)?;
        }
        self.flush_rip_and_reason(pc, reason)?;

        // Back in the guest's environment before the branch: either arm may stay in guest code.
        let call = if effects.reads.union(effects.writes).fp_environment {
            self.suspend_fp_environment();
            let call = self.emit_bridge_invoke(bridge, &[ctx_ptr, callee])?;
            self.resume_fp_environment();
            call
        } else {
            let host = self.begin_host_call();
            let call = self.emit_bridge_invoke(bridge, &[ctx_ptr, callee])?;
            self.end_host_call(host);
            call
        };
        let handled = self.builder.inst_results(call)[0];

        let exit_block = self.builder.create_block();
        let continue_block = self.builder.create_block();
        self.builder
            .ins()
            .brif(handled, exit_block, &[], continue_block, &[]);

        // Undeclared registers are live in SSA and authoritative; declared clobbers are already in the context.
        self.builder.switch_to_block(exit_block);
        self.builder.seal_block(exit_block);
        A::publish(self, effects.exit_writes.complement())?;
        self.reload_pinned()?;
        if self.uses_side_stack() {
            self.emit_bridge_called(handled, pc.is_none());
        }
        self.emit_bridge_exit(handled)?;

        self.builder.switch_to_block(continue_block);
        self.builder.seal_block(continue_block);
        A::reload(self, effects.writes)?;
        self.block_terminated = false;
        Ok(())
    }

    /// Terminate the exiting path, linking when it asked to.
    /// The PC is reloaded from the context: a `RESUME_LINKED` bridge moves it.
    fn emit_bridge_exit(&mut self, handled: Value) -> crate::Result<()> {
        if self.block_link_active() {
            let link_block = self.builder.create_block();
            let plain_block = self.builder.create_block();
            let linked = self
                .builder
                .ins()
                .icmp_imm_u(IntCC::Equal, handled, RESUME_LINKED as i64);
            self.builder
                .ins()
                .brif(linked, link_block, &[], plain_block, &[]);

            self.builder.switch_to_block(link_block);
            self.builder.seal_block(link_block);
            let ctx_ptr = self.builder.use_var(A::context_ptr_var(&self.state));
            let pc = self.ctx_load(types::I64, ctx_ptr, A::pc_offset());
            self.emit_recorded_exit(pc);

            self.builder.switch_to_block(plain_block);
            self.builder.seal_block(plain_block);
        }
        self.emit_host_return();
        Ok(())
    }

    /// Take the link a [`RESUME_CALLED`] bridge found, leaving the builder where it returned
    /// anything else. A bridge reached by a tail `JMP` only stands in for one, whose callee
    /// returns through the original call's pair: `is_call` is false.
    fn emit_bridge_called(&mut self, handled: Value, is_call: bool) {
        let called = self.builder.create_block();
        let other = self.builder.create_block();
        let is_called =
            self.builder
                .ins()
                .icmp_imm_u(IntCC::Equal, handled, i64::from(RESUME_CALLED));
        self.builder.ins().brif(is_called, called, &[], other, &[]);

        self.builder.switch_to_block(called);
        self.builder.seal_block(called);
        let ctx_ptr = self.builder.use_var(A::context_ptr_var(&self.state));
        let target = self.ctx_load(types::I64, ctx_ptr, A::pc_offset());
        let return_pc = self.runtime_current_ip();
        let call = self
            .linked_call(self.current_ip, return_pc)
            .filter(|_| is_call);
        self.emit_found_link(&LinkableExit {
            call,
            ..LinkableExit::transfer(target, TransferKind::IndirectCall)
        });
        self.emit_host_return();

        self.builder.switch_to_block(other);
        self.builder.seal_block(other);
    }

    /// Call the bridge by name, or through the named slot.
    fn emit_bridge_invoke(
        &mut self,
        bridge: &BridgeImport,
        args: &[Value],
    ) -> crate::Result<cranelift_codegen::ir::Inst> {
        Ok(match bridge.target {
            BridgeTarget::Direct(ptr) => {
                let callee = self
                    .host_function(bridge.symbol(), ptr as usize, bridge_signature())
                    .ok_or_else(|| {
                        crate::MicroliftError::CraneliftError(format!(
                            "two bridges are named `{}`; a bridge's name is its identity",
                            bridge.name
                        ))
                    })?;
                self.builder.ins().call(callee, args)
            }
            BridgeTarget::Slot(slot) => {
                let slot_addr = self
                    .data_address(bridge.slot_target(), slot as u64, 0)
                    .ok_or_else(|| {
                        crate::MicroliftError::CraneliftError(format!(
                            "two bridge slots are named `{}`; a bridge's name is its identity",
                            bridge.name
                        ))
                    })?;
                // Not readonly: the slot is live-updatable (see `BridgeTarget::Slot`); own alias region.
                let flags = self.host_slot_flags;
                let bridge_ptr = self.builder.ins().load(types::I64, flags, slot_addr, 0);
                let sig = self.bridge_sig();
                self.builder.ins().call_indirect(sig, bridge_ptr, args)
            }
        })
    }
}
