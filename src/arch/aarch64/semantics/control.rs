//! Branches, calls and return prediction.
use super::{A64Instr, Lifter64, decode_reg, size_ty};
use crate::arch::aarch64::Aarch64;
use crate::core::exit::{ExitReason, TransferKind};
use crate::core::{GuestArch, LinkableExit, RegionDispatch};
use cranelift::prelude::*;
use yaxpeax_arm::armv8::a64::Operand;

impl Lifter64<'_> {
    pub(super) fn handle_b(&mut self, instr: &A64Instr, kind: TransferKind) -> crate::Result<()> {
        let target = self.branch_target(instr)?;
        if !self.config.analysis_mode
            && let Some(import) = self.lookup_import(target)
            && self.tail_call_import(target, import)?
        {
            return Ok(());
        }
        let block = self.get_block_with_kind(target, kind);
        self.builder.ins().jump(block, &[]);
        self.block_terminated = true;
        Ok(())
    }

    pub(super) fn handle_bcc(&mut self, instr: &A64Instr, cond: u8) -> crate::Result<()> {
        let target = self.branch_target(instr)?;
        let taken = self.get_block_with_kind(target, TransferKind::ConditionalJump);
        let next = self.get_block(self.current_ip);
        let cc = self.eval_condition(cond);
        self.builder.ins().brif(cc, taken, &[], next, &[]);
        self.block_terminated = true;
        Ok(())
    }

    /// `CBZ`/`CBNZ Rt, label`: branch if `Rt` is zero (`branch_if_zero`) or non-zero, at operand width.
    pub(super) fn handle_cb(
        &mut self,
        instr: &A64Instr,
        op0: Operand,
        branch_if_zero: bool,
    ) -> crate::Result<()> {
        let (t, sz, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("cbz", op0))?;
        let ty = size_ty(sz);
        let val = self.read_reg_val(t, false, ty);
        let is_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, val, 0);

        let target = self.branch_target(instr)?;
        let taken = self.get_block_with_kind(target, TransferKind::ConditionalJump);
        let next = self.get_block(self.current_ip);
        if branch_if_zero {
            self.builder.ins().brif(is_zero, taken, &[], next, &[]);
        } else {
            self.builder.ins().brif(is_zero, next, &[], taken, &[]);
        }
        self.block_terminated = true;
        Ok(())
    }

    /// `TBZ`/`TBNZ Rt, #bit, label`: branch on the selected bit of `Rt` (read at 64 bits).
    pub(super) fn handle_tb(
        &mut self,
        instr: &A64Instr,
        op0: Operand,
        op1: Operand,
        branch_if_zero: bool,
    ) -> crate::Result<()> {
        let (t, _, _) = decode_reg(op0).ok_or_else(|| Self::bad_operand("tbz", op0))?;
        let bit = match op1 {
            Operand::Imm16(b) => b as i64,
            Operand::Immediate(b) => b as i64,
            _ => return Err(Self::bad_operand("tbz", op1)),
        };
        let val = self.read_reg_val(t, false, types::I64);
        let masked = self.builder.ins().band_imm_u(val, 1i64 << bit);
        let is_zero = self.builder.ins().icmp_imm_s(IntCC::Equal, masked, 0);

        let target = self.branch_target(instr)?;
        let taken = self.get_block_with_kind(target, TransferKind::ConditionalJump);
        let next = self.get_block(self.current_ip);
        if branch_if_zero {
            self.builder.ins().brif(is_zero, taken, &[], next, &[]);
        } else {
            self.builder.ins().brif(is_zero, next, &[], taken, &[]);
        }
        self.block_terminated = true;
        Ok(())
    }

    /// Direct guest call. X30 holds the rebased address after BL.
    pub(super) fn handle_bl(&mut self, instr: &A64Instr) -> crate::Result<()> {
        if self.config.analysis_mode {
            let target = self.branch_target(instr)?;
            let fref = self.analysis_call_funcref(target);
            self.builder.ins().call(fref, &[]);
            self.block_terminated = false;
            return Ok(());
        }
        let target = self.branch_target(instr)?;
        let ret = self.runtime_current_ip();
        self.write_reg_val(30, false, types::I64, ret);
        if let Some(import) = self.lookup_import(target) {
            return self.call_import(target, import);
        }
        let reads_pc = target == self.current_ip;
        if self.in_region(target) && (!self.uses_side_stack() || reads_pc) {
            self.returns_internally_to(self.current_ip);
            return self.handle_b(instr, TransferKind::DirectCall);
        }
        self.returns_from_outside_to(self.current_ip);
        let callee = self.runtime_addr(target);
        self.emit_callret_push(self.current_ip, ret);
        self.sync_registers()?;
        self.emit_host_frame_call(target, callee, self.current_ip)?;
        let exit = LinkableExit {
            call: self.linked_call(self.current_ip, ret).filter(|_| !reads_pc),
            ..LinkableExit::transfer(callee, TransferKind::DirectCall)
        };
        self.emit_static_exit(target, &exit, crate::core::link::LinkSiteKind::StaticEdge);
        self.block_terminated = true;
        Ok(())
    }

    /// `BLR Rn`: sets X30 to the return address and exits with [`ExitReason::IndirectCall`].
    pub(super) fn handle_blr(&mut self, op0: Operand) -> crate::Result<()> {
        if self.config.analysis_mode {
            // No statically-known callee to record.
            let target_reg = match op0 {
                Operand::Register(_, n) => n,
                _ => return Err(Self::bad_operand("blr", op0)),
            };
            let target = self.read_reg_val(target_reg, false, types::I64);
            let sig = self.analysis_call_sig();
            self.builder.ins().call_indirect(sig, target, &[]);
            self.block_terminated = false;
            return Ok(());
        }
        let target_reg = match op0 {
            Operand::Register(_, n) => n,
            _ => return Err(Self::bad_operand("blr", op0)),
        };
        let target = self.read_reg_val(target_reg, false, types::I64);

        // `current_ip` already points at the return address.
        let ret_addr = self.runtime_current_ip();
        self.write_reg_val(30, false, types::I64, ret_addr);

        let resume = self.current_ip;
        self.returns_from_outside_to(resume);
        if let Some(bridge) = self.config.indirect_call_bridge.clone() {
            return self.emit_bridge_call(&bridge, target, None, ExitReason::IndirectCall);
        }
        let linked = LinkableExit {
            call: self.linked_call(resume, ret_addr),
            ..LinkableExit::transfer(target, TransferKind::IndirectCall)
        };
        self.emit_dynamic_link(&linked, |lifter| {
            lifter.emit_callret_push(resume, ret_addr);
            lifter.sync_registers()
        })?;

        let ctx_ptr = self.builder.use_var(self.state.context_ptr);
        let va_offset = <Aarch64 as GuestArch>::imported_function_va_offset();
        self.ctx_store(target, ctx_ptr, va_offset);

        self.sync_to_context(None, ExitReason::IndirectCall)?;
        self.emit_host_return();
        self.block_terminated = true;
        Ok(())
    }

    pub(super) fn handle_ret(&mut self, op0: Operand) -> crate::Result<()> {
        if self.config.analysis_mode {
            // Inspection IR: a return terminates the function.
            self.emit_host_return();
            self.block_terminated = true;
            return Ok(());
        }

        // The target is X30 or an explicit register.
        let target_reg = match op0 {
            Operand::Register(_, n) => n,
            _ => 30,
        };
        let target = self.read_reg_val(target_reg, false, types::I64);
        self.emit_region_dispatch(RegionDispatch::Return, target);
        Ok(())
    }
}
