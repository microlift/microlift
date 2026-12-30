//! aarch64 guest register context: the flat `#[repr(C)]` struct passed to lifted code.
//!
//! Embeds [`ControlHeader`] (reached via `Deref`), like the x86-64 context.

use crate::core::exit::ControlHeader;

/// Host routines lifted code calls inline; twin of
/// [`X86_64Callbacks`](crate::arch::x86_64::context::X86_64Callbacks). Contract: [`crate::core::callback`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Aarch64Callbacks {
    /// Services one `SVC`; `pc` is the return address and `exit_code` carries its immediate.
    pub handle_syscall: unsafe extern "C" fn(ctx: *mut Aarch64RegisterContext),
    /// Interprets `num_instructions` unlifted instructions from `pc`.
    pub interpreter_fallback:
        unsafe extern "C" fn(ctx: *mut Aarch64RegisterContext, num_instructions: u64),
}

/// Aborts: running on past an unserviced syscall would corrupt the guest.
unsafe extern "C" fn default_syscall_handler(_ctx: *mut Aarch64RegisterContext) {
    panic!("no syscall callback registered");
}

/// Aborts, like [`default_syscall_handler`].
unsafe extern "C" fn default_interpreter_fallback(
    _ctx: *mut Aarch64RegisterContext,
    _num_instructions: u64,
) {
    panic!("no interpreter-fallback callback registered");
}

impl Default for Aarch64Callbacks {
    fn default() -> Self {
        Self {
            handle_syscall: default_syscall_handler,
            interpreter_fallback: default_interpreter_fallback,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Aarch64RegisterContext {
    /// X0-X30; X31 (XZR) is not stored. X30 is LR.
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub callbacks: Aarch64Callbacks,
    /// Placeholder, unused.
    pub resume_function: Option<unsafe extern "C" fn(ctx: *mut Aarch64RegisterContext)>,
    /// NZCV, one byte (0 or 1) each.
    pub n: u8,
    pub z: u8,
    pub c: u8,
    pub vf: u8,
    pub control: ControlHeader,
    pub v: [[u64; 2]; 32],
    pub tpidr_el0: u64,
    /// Borrowed from the entering thread for the lifetime of the chain.
    pub link_table: *mut crate::core::link::BlockLinkEntry,
    pub link_hit: u64,
    pub callret_base: *mut crate::core::callret::CallRetEntry,
    pub callret_off: u64,
    pub host_frame_depth: u32,
    /// Initialize with ThreadLinks::resume_side_stack before side-stack dispatch.
    pub side_stack: u64,
    pub matched_returns: u64,
    pub missed_returns: u64,
    pub fpcr: u32,
    pub fpsr: u32,
    pub host_fp_control: u64,
    pub exclusive_address: u64,
    pub exclusive_value: u64,
    /// Reserved byte count. Set to zero to clear the local monitor.
    pub exclusive_size: u64,
    /// Read-only to the guest; Darwin keeps a thread's data here.
    pub tpidrro_el0: u64,
}

impl Default for Aarch64RegisterContext {
    fn default() -> Self {
        Self {
            x: [0; 31],
            sp: 0,
            pc: 0,
            callbacks: Aarch64Callbacks::default(),
            resume_function: None,
            n: 0,
            z: 0,
            c: 0,
            vf: 0,
            control: ControlHeader::ZERO,
            v: [[0; 2]; 32],
            tpidr_el0: 0,
            link_table: std::ptr::null_mut(),
            link_hit: 0,
            callret_base: std::ptr::null_mut(),
            callret_off: 0,
            host_frame_depth: 0,
            side_stack: 0,
            matched_returns: 0,
            missed_returns: 0,
            fpcr: 0,
            fpsr: 0,
            host_fp_control: 0,
            exclusive_address: 0,
            exclusive_value: 0,
            exclusive_size: 0,
            tpidrro_el0: 0,
        }
    }
}

impl Aarch64RegisterContext {
    pub fn new() -> Self {
        Self::default()
    }
}

impl std::ops::Deref for Aarch64RegisterContext {
    type Target = ControlHeader;

    #[inline]
    fn deref(&self) -> &ControlHeader {
        &self.control
    }
}

impl std::ops::DerefMut for Aarch64RegisterContext {
    #[inline]
    fn deref_mut(&mut self) -> &mut ControlHeader {
        &mut self.control
    }
}

use crate::core::fpenv::{BitMap, GuestFpEnvironment, fpcr, fpsr};

pub(super) const DEFAULT_NAN: u32 = 25;
const ALT_HALF: u32 = 26;
const FLUSH_HALF: u32 = 19;

pub(super) const TPIDRRO_OFFSET: i32 =
    std::mem::offset_of!(Aarch64RegisterContext, tpidrro_el0) as i32;
pub(super) const EXCLUSIVE_ADDRESS: i32 =
    std::mem::offset_of!(Aarch64RegisterContext, exclusive_address) as i32;
pub(super) const EXCLUSIVE_VALUE: i32 =
    std::mem::offset_of!(Aarch64RegisterContext, exclusive_value) as i32;
pub(super) const EXCLUSIVE_SIZE: i32 =
    std::mem::offset_of!(Aarch64RegisterContext, exclusive_size) as i32;

pub const FP_ENVIRONMENT: GuestFpEnvironment = GuestFpEnvironment {
    guest_control_offset: std::mem::offset_of!(Aarch64RegisterContext, fpcr) as i32,
    guest_status_offset: std::mem::offset_of!(Aarch64RegisterContext, fpsr) as i32,
    host_control_offset: std::mem::offset_of!(Aarch64RegisterContext, host_fp_control) as i32,
    control: BitMap(&[
        (fpcr::RP, fpcr::RP),
        (fpcr::RM, fpcr::RM),
        (fpcr::FZ, fpcr::FZ),
        (DEFAULT_NAN, DEFAULT_NAN),
        (ALT_HALF, ALT_HALF),
        (FLUSH_HALF, FLUSH_HALF),
    ]),
    status: BitMap(&[
        (fpsr::IOC, fpsr::IOC),
        (fpsr::DZC, fpsr::DZC),
        (fpsr::OFC, fpsr::OFC),
        (fpsr::UFC, fpsr::UFC),
        (fpsr::IXC, fpsr::IXC),
        (fpsr::IDC, fpsr::IDC),
    ]),
    always: 0,
    alternate: 0,
};
