//! Context traffic and fault snapshots share the same field order and widths.

use crate::arch::aarch64::Lifter64;
use crate::arch::aarch64::regs::{Aarch64RegState as State, FLAG_ORDER, GPR_ORDER, ZR};
use crate::core::exit::ExitReason;
use crate::core::fault::Field;
use crate::core::pin::PinnedReg;
use crate::core::regsync::RegSlot;
use cranelift::prelude::*;

pub const SP_SLOT: RegSlot = RegSlot::Extra(0);
pub const TPIDR_SLOT: RegSlot = RegSlot::Extra(1);

impl Lifter64<'_> {
    fn registers(
        &mut self,
        include_pinned: bool,
        mut visit: impl FnMut(&mut Self, RegSlot, Variable, Type, i32),
    ) {
        for reg in GPR_ORDER {
            if include_pinned || !self.is_pinned(PinnedReg::gpr(reg)) {
                visit(
                    self,
                    RegSlot::Gpr(reg as u8),
                    self.state.gprs[usize::from(reg)],
                    types::I64,
                    State::get_gpr_offset(reg),
                );
            }
        }
        if include_pinned || !self.is_pinned(PinnedReg::gpr(ZR)) {
            visit(
                self,
                SP_SLOT,
                self.state.sp,
                types::I64,
                State::get_sp_offset(),
            );
        }
        if include_pinned || self.state.lazy_flags.is_none() {
            for (i, flag) in FLAG_ORDER.into_iter().enumerate() {
                visit(
                    self,
                    RegSlot::Flag(i as u8),
                    self.state.flag(flag),
                    types::I8,
                    State::get_flag_offset(flag),
                );
            }
        }
        visit(
            self,
            TPIDR_SLOT,
            self.state.tpidr_el0,
            types::I64,
            State::get_tpidr_offset(),
        );
        for (i, var) in self.state.v.into_iter().enumerate() {
            if !include_pinned && self.is_pinned(PinnedReg::vector(i as u16)) {
                continue;
            }
            let offset = State::v_offset(i as u16);
            let slot = RegSlot::Vec(i as u8);
            if let Some(hi) = &self.state.v_hi {
                let high = hi[i];
                visit(self, slot, var, types::I64, offset);
                visit(self, RegSlot::VecHi(i as u8), high, types::I64, offset + 8);
            } else {
                visit(self, slot, var, types::I64X2, offset);
            }
        }
    }

    pub(crate) fn fault_state(&mut self) -> Vec<(Field, Value)> {
        let mut fields = Vec::new();
        self.registers(true, |lifter, _, var, ty, offset| {
            let field = Field {
                offset: offset as u32,
                bytes: ty.bytes() as u8,
            };
            fields.push((field, lifter.builder.use_var(var)));
        });
        fields
    }

    pub fn sync_registers(&mut self) -> crate::Result<()> {
        if !self.config.analysis_mode {
            let ctx = self.builder.use_var(self.state.context_ptr);
            self.registers(false, |lifter, slot, var, _, offset| {
                let val = lifter.builder.use_var(var);
                lifter.ctx_store_reg(slot, val, ctx, offset);
            });
        }
        Ok(())
    }

    pub fn sync_to_context(&mut self, pc: Option<Value>, reason: ExitReason) -> crate::Result<()> {
        if self.config.analysis_mode {
            return Ok(());
        }
        self.sync_registers()?;
        self.flush_rip_and_reason(pc, reason)
    }

    pub fn load_state_from_context(&mut self) -> crate::Result<()> {
        self.state.flag_source = None;
        self.decode_flags();
        let ctx = self.builder.use_var(self.state.context_ptr);
        self.registers(false, |lifter, _, var, ty, offset| {
            let val = lifter.ctx_load_reg(ty, ctx, offset);
            lifter.builder.def_var(var, val);
        });
        let base = self.image_base_at_entry(ctx);
        self.builder.def_var(self.state.image_base, base);
        Ok(())
    }
}

use crate::arch::aarch64::Aarch64;
use crate::core::bridge::RegMask;
use crate::core::bridge_emit::BridgeState;

fn selected(mask: RegMask, slot: RegSlot) -> bool {
    match slot {
        RegSlot::Gpr(i) => mask.has_gpr(i),
        RegSlot::Vec(i) | RegSlot::VecHi(i) => mask.has_vec(i),
        RegSlot::Flag(_) => mask.flags,
        SP_SLOT => mask.has_gpr(ZR as u8),
        RegSlot::Extra(_) => mask.segment_bases,
    }
}

impl BridgeState for Aarch64 {
    const SP_INDEX: u8 = ZR as u8;

    fn publish(lifter: &mut Lifter64<'_>, mask: RegMask) -> crate::Result<()> {
        let ctx = lifter.builder.use_var(lifter.state.context_ptr);
        lifter.registers(true, |lifter, slot, var, _, offset| {
            if selected(mask, slot) {
                let val = lifter.builder.use_var(var);
                lifter.ctx_store(val, ctx, offset);
            }
        });
        Ok(())
    }

    fn reload(lifter: &mut Lifter64<'_>, mask: RegMask) -> crate::Result<()> {
        let ctx = lifter.builder.use_var(lifter.state.context_ptr);
        if mask.flags {
            lifter.state.flag_source = None;
            lifter.state.flags_dirty = true;
        }
        lifter.registers(true, |lifter, slot, var, ty, offset| {
            if selected(mask, slot) {
                let val = lifter.ctx_load(ty, ctx, offset);
                lifter.builder.def_var(var, val);
                lifter.mark_written(slot);
            }
        });
        Ok(())
    }
}
