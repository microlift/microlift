use crate::arch::x86_64::{Lifter, X86_64};
use crate::core::bridge::RegMask;
use crate::core::bridge_emit::BridgeState;

impl BridgeState for X86_64 {
    const SP_INDEX: u8 = RSP_GPR_INDEX;

    fn publish(lifter: &mut Lifter<'_>, mask: RegMask) -> crate::Result<()> {
        lifter.sync_regs_masked(mask)
    }

    fn reload(lifter: &mut Lifter<'_>, mask: RegMask) -> crate::Result<()> {
        lifter.load_regs_masked(mask)
    }
}

/// `RSP`'s index in [`crate::arch::x86_64::regs::GPR_ORDER`].
const RSP_GPR_INDEX: u8 = 4;

#[cfg(test)]
mod tests {
    use crate::arch::x86_64::regs::{GPR_ORDER, gpr_index};
    use iced_x86::Register;

    #[test]
    fn rsp_index_matches_gpr_order() {
        assert_eq!(GPR_ORDER[super::RSP_GPR_INDEX as usize], Register::RSP);
        assert_eq!(gpr_index(Register::RSP), Some(super::RSP_GPR_INDEX));
        assert_eq!(gpr_index(Register::ESP), Some(super::RSP_GPR_INDEX));
        assert_eq!(gpr_index(Register::AH), gpr_index(Register::RAX));
        assert_eq!(gpr_index(Register::XMM0), None);
    }
}
