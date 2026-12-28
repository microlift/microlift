//! Guest calling-convention descriptors for fast-import calls.
//!
//! [`CallAbi`] says where the guest put arguments (guest ABI); `host_call_conv`
//! is the native callee's convention. Presets: [`crate::arch::x86_64::abi`].

use crate::function_traits::FunctionArgumentType;
use cranelift_codegen::isa::CallConv;

/// A guest GPR in the frontend's numbering (x86-64: `iced_x86::Register as u32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GuestReg(pub u32);

/// How an ABI passes arguments that do not fit in registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackArgs {
    /// Bytes reserved below the first stack argument (SysV 0, Win64 shadow space 32).
    pub reserved_bytes: u32,
    /// Bytes per fixed slot, or zero for [`StackArgs::NATURAL`].
    pub slot_bytes: u32,
}

impl StackArgs {
    /// Each scalar occupies its own width, aligned to that width.
    pub const NATURAL: Self = Self {
        reserved_bytes: 0,
        slot_bytes: 0,
    };

    pub(crate) fn place(self, next: &mut Option<u32>, width: u32, count: u32) -> Option<u32> {
        let start = (*next)?;
        let (offset, size) = match self.slot_bytes {
            0 => (
                start.checked_next_multiple_of(width)?,
                width.checked_mul(count)?,
            ),
            slot if slot >= width => (
                start,
                width.checked_mul(count)?.checked_next_multiple_of(slot)?,
            ),
            _ => return None,
        };
        // A final slot can fit even when the next offset is unrepresentable.
        *next = offset.checked_add(size);
        Some(offset)
    }
}

/// Where one argument lives at the moment the guest executes its `CALL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgLocation {
    IntReg(GuestReg),
    /// Vector register index (XMM0 = 0).
    FpReg(u8),
    /// `guest_sp + offset`, taken before the call pushes a return address.
    Stack(u32),
}

/// A guest argument-passing convention (presets: [`CallAbi::sysv_amd64`], [`CallAbi::win64`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallAbi {
    /// Diagnostics only.
    pub name: &'static str,
    /// Integer/pointer argument registers, in order.
    pub int_arg_regs: Vec<GuestReg>,
    /// FP argument registers (vector indices), in order.
    pub fp_arg_regs: Vec<u8>,
    /// Win64-style: the Nth argument uses the Nth register of its class. `false`: SysV, classes counted separately.
    pub unified_arg_slots: bool,
    /// `None`: an argument that runs out of registers demotes the import to slow.
    pub stack_args: Option<StackArgs>,
    /// Extend sub-word integer results to 32 bits according to signedness.
    pub extend_narrow_returns: bool,
    pub int_ret_reg: GuestReg,
    pub fp_ret_reg: u8,
    /// Host callee's convention; `None` uses [`crate::os::get_host_calling_conv`].
    pub host_call_conv: Option<CallConv>,
}

impl CallAbi {
    /// Place arguments after the return type in `arg_types[0]`.
    /// Apple AAPCS64 applies C promotions to a typed tail following `VariadicList`.
    /// Other conventions stop at the marker.
    ///
    /// Returns `None` for an unknown Apple tail or an unplaceable argument.
    pub fn place_args(
        &self,
        arg_types: &[FunctionArgumentType],
    ) -> Option<Vec<(FunctionArgumentType, ArgLocation)>> {
        let mut placed = Vec::new();
        let mut int_idx = 0usize;
        let mut fp_idx = 0usize;
        let mut stack_off = self.stack_args.map(|s| s.reserved_bytes);

        let mut params = arg_types.iter().skip(1).copied();
        while let Some(ty) = params.next() {
            if ty == FunctionArgumentType::VariadicList {
                let Some(slot) = self.anonymous_stack_slot() else {
                    break;
                };
                if params.len() == 0 {
                    return None;
                }
                let mut offset = stack_off?.checked_next_multiple_of(slot)?;
                for ty in params {
                    placed.push((super::aggregate::promoted(ty)?, ArgLocation::Stack(offset)));
                    offset = offset.checked_add(slot)?;
                }
                break;
            }
            if ty == FunctionArgumentType::None {
                break;
            }
            let is_fp = matches!(
                ty,
                FunctionArgumentType::SinglePrecisionFp | FunctionArgumentType::DoublePrecisionFp
            );
            let reg_idx = if self.unified_arg_slots {
                placed.len()
            } else if is_fp {
                fp_idx
            } else {
                int_idx
            };
            let in_reg = if is_fp {
                self.fp_arg_regs
                    .get(reg_idx)
                    .copied()
                    .map(ArgLocation::FpReg)
            } else {
                self.int_arg_regs
                    .get(reg_idx)
                    .copied()
                    .map(ArgLocation::IntReg)
            };

            let loc = match in_reg {
                Some(loc) => {
                    if is_fp {
                        fp_idx += 1;
                    } else {
                        int_idx += 1;
                    }
                    loc
                }
                None => {
                    let width = super::fat_to_cl_type(ty)?.bytes();
                    ArgLocation::Stack(self.stack_args?.place(&mut stack_off, width, 1)?)
                }
            };
            placed.push((ty, loc));
        }
        Some(placed)
    }

    /// Where the callee leaves the return value; `None` for void.
    pub fn return_location(&self, ret_ty: FunctionArgumentType) -> Option<ArgLocation> {
        match ret_ty {
            FunctionArgumentType::None | FunctionArgumentType::VariadicList => None,
            FunctionArgumentType::SinglePrecisionFp | FunctionArgumentType::DoublePrecisionFp => {
                Some(ArgLocation::FpReg(self.fp_ret_reg))
            }
            _ => Some(ArgLocation::IntReg(self.int_ret_reg)),
        }
    }

    /// Whether every argument can be marshaled inline (else the import is demoted to slow).
    pub fn can_fast_call(&self, arg_types: &[FunctionArgumentType]) -> bool {
        self.place_args(arg_types).is_some()
    }

    pub(crate) fn cache_layout(&self) -> Self {
        let mut layout = self.clone();
        // Keep existing preset keys while ignoring caller-chosen diagnostic labels.
        for preset in [Self::sysv_amd64(), Self::win64()] {
            layout.name = preset.name;
            if layout == preset {
                return layout;
            }
        }
        layout.name = "";
        layout
    }

    pub fn with_stack_args(mut self, stack_args: StackArgs) -> Self {
        self.stack_args = Some(stack_args);
        self
    }

    pub fn with_host_call_conv(mut self, call_conv: CallConv) -> Self {
        self.host_call_conv = Some(call_conv);
        self
    }
}

#[cfg(test)]
#[test]
fn additional_small_stack_slots_cannot_overlap_wide_arguments() {
    use FunctionArgumentType::{None, UnsignedDoubleword};
    let mut abi = CallAbi::sysv_amd64().with_stack_args(StackArgs {
        reserved_bytes: 0,
        slot_bytes: 4,
    });
    abi.int_arg_regs.clear();
    assert!(!abi.can_fast_call(&[None, UnsignedDoubleword, UnsignedDoubleword]));
}
