//! x86-64 guest register context: the flat `#[repr(C)]` struct passed to lifted code.
//!
//! Embeds [`ControlHeader`] (reached via `Deref`/`DerefMut`), shared by every guest.

/// `MXCSR` after processor reset: exceptions masked, round-nearest, FZ/DAZ off.
/// The [`Default`] for [`RegisterContext::mxcsr`]; zero would unmask every SSE exception.
pub const MXCSR_RESET: u32 = 0x0000_1F80;

/// Defined `MXCSR` bits; writing reserved bits 31:16 raises `#GP(0)`, see
/// [`crate::arch::x86_64::Lifter::handle_ldmxcsr`].
pub const MXCSR_MASK: u32 = 0x0000_FFFF;

/// Lowest bit of `MXCSR.RC`, the two-bit rounding control: 0 nearest-even, 1 down, 2 up, 3 toward zero.
pub const MXCSR_RC_SHIFT: u32 = 13;
/// `MXCSR.RC` once shifted down by [`MXCSR_RC_SHIFT`].
pub const MXCSR_RC_BITS: u32 = 0b11;

/// x87 control word after `FNINIT`/reset: exceptions masked, 64-bit precision, round-nearest.
pub const X87_CW_RESET: u16 = 0x037F;

/// `CS` in 64-bit user mode on Darwin (`USER64_CS`).
pub const CS_USER64_DARWIN: u16 = 0x2B;
/// `SS` in 64-bit user mode on Darwin (`USER_DS`).
pub const SS_USER64_DARWIN: u16 = 0x23;
/// `CS` in 64-bit user mode on Linux (`__USER_CS`, RPL 3).
pub const CS_USER64_LINUX: u16 = 0x33;
/// `SS` in 64-bit user mode on Linux (`__USER_DS`, RPL 3).
pub const SS_USER64_LINUX: u16 = 0x2B;

use crate::core::align::Align16;
use crate::core::exit::ControlHeader;
use crate::core::fpenv::{BitMap, GuestFpEnvironment, fpcr, fpsr};

/// `MXCSR` bit positions, besides [`MXCSR_RC_SHIFT`].
pub mod mxcsr {
    /// Invalid operation. The exception flags are sticky.
    pub const IE: u32 = 0;
    /// Denormal operand.
    pub const DE: u32 = 1;
    /// Division by zero.
    pub const ZE: u32 = 2;
    /// Overflow.
    pub const OE: u32 = 3;
    /// Underflow.
    pub const UE: u32 = 4;
    /// Precision (inexact).
    pub const PE: u32 = 5;
    /// Denormals are zeros: flush denormal inputs.
    pub const DAZ: u32 = 6;
    /// `MXCSR.RC`'s "down" bit.
    pub const RC_DOWN: u32 = super::MXCSR_RC_SHIFT;
    /// `MXCSR.RC`'s "up" bit.
    pub const RC_UP: u32 = super::MXCSR_RC_SHIFT + 1;
    /// Flush to zero: flush denormal results.
    pub const FTZ: u32 = 15;
}

/// `MXCSR` on AArch64 with FEAT_AFP: exact.
const MXCSR_ALTERNATE: GuestFpEnvironment = GuestFpEnvironment {
    control: BitMap(&[
        (mxcsr::DAZ, fpcr::FIZ),
        (mxcsr::RC_DOWN, fpcr::RM),
        (mxcsr::RC_UP, fpcr::RP),
        (mxcsr::FTZ, fpcr::FZ),
    ]),
    status: BitMap(&[
        (fpsr::IOC, mxcsr::IE),
        (fpsr::IDC, mxcsr::DE),
        (fpsr::DZC, mxcsr::ZE),
        (fpsr::OFC, mxcsr::OE),
        (fpsr::UFC, mxcsr::UE),
        (fpsr::IXC, mxcsr::PE),
    ]),
    always: fpcr::ALTERNATE,
    alternate: fpcr::ALTERNATE,
    ..MXCSR_BASELINE
};

/// `MXCSR` on any AArch64.
///
/// FIXME (ACCURACY): the baseline has one flush mode for inputs and results, so either of
/// `FTZ` and `DAZ` acts as both; it reports a denormal input only when it flushes it, so `DE`
/// is never raised; and it finds a result tiny before rounding it, so `UE` is raised for one
/// that rounds up to the smallest normal number.
const MXCSR_BASELINE: GuestFpEnvironment = GuestFpEnvironment {
    guest_control_offset: std::mem::offset_of!(RegisterContext, mxcsr) as i32,
    guest_status_offset: std::mem::offset_of!(RegisterContext, mxcsr) as i32,
    host_control_offset: std::mem::offset_of!(RegisterContext, host_fp_control) as i32,
    control: BitMap(&[
        (mxcsr::DAZ, fpcr::FZ),
        (mxcsr::RC_DOWN, fpcr::RM),
        (mxcsr::RC_UP, fpcr::RP),
        (mxcsr::FTZ, fpcr::FZ),
    ]),
    status: BitMap(&[
        (fpsr::IOC, mxcsr::IE),
        (fpsr::DZC, mxcsr::ZE),
        (fpsr::OFC, mxcsr::OE),
        (fpsr::UFC, mxcsr::UE),
        // A flushed result is inexact on x86, but raises only `UFC`.
        (fpsr::UFC, mxcsr::PE),
        (fpsr::IXC, mxcsr::PE),
    ]),
    always: 0,
    alternate: 0,
};

/// `MXCSR` on an x86-64 host's own: exact, but that every exception is masked.
pub const MXCSR_ON_X86_64: GuestFpEnvironment = GuestFpEnvironment {
    control: BitMap(&[
        (mxcsr::DAZ, mxcsr::DAZ),
        (mxcsr::RC_DOWN, mxcsr::RC_DOWN),
        (mxcsr::RC_UP, mxcsr::RC_UP),
        (mxcsr::FTZ, mxcsr::FTZ),
    ]),
    status: BitMap(&[
        (mxcsr::IE, mxcsr::IE),
        (mxcsr::DE, mxcsr::DE),
        (mxcsr::ZE, mxcsr::ZE),
        (mxcsr::OE, mxcsr::OE),
        (mxcsr::UE, mxcsr::UE),
        (mxcsr::PE, mxcsr::PE),
    ]),
    // The masks are all `MXCSR` holds at reset.
    always: MXCSR_RESET as u64,
    ..MXCSR_BASELINE
};

/// Host routines lifted code calls inline; contract: [`crate::core::callback`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct X86_64Callbacks {
    /// Services one `SYSCALL`; `rip` is the return address.
    pub handle_syscall: unsafe extern "C" fn(ctx: *mut RegisterContext),
    /// Interprets `num_instructions` unlifted instructions from `rip`.
    pub interpreter_fallback:
        unsafe extern "C" fn(ctx: *mut RegisterContext, num_instructions: u64),
}

/// Aborts: running on past an unserviced syscall would corrupt the guest.
unsafe extern "C" fn default_syscall_handler(_ctx: *mut RegisterContext) {
    panic!("no syscall callback registered");
}

/// Aborts, like [`default_syscall_handler`].
unsafe extern "C" fn default_interpreter_fallback(
    _ctx: *mut RegisterContext,
    _num_instructions: u64,
) {
    panic!("no interpreter-fallback callback registered");
}

impl Default for X86_64Callbacks {
    fn default() -> Self {
        Self {
            handle_syscall: default_syscall_handler,
            interpreter_fallback: default_interpreter_fallback,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RegisterContext {
    pub rax: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rbx: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub callbacks: X86_64Callbacks,
    /// The host's block-link table for this thread, or null. Written only by the host; see [`crate::core::link`].
    pub link_table: *mut crate::core::link::BlockLinkEntry,
    pub cf: u8,
    /// **A byte whose parity is PF**, not PF itself; hosts must use [`Self::pf`] / [`Self::set_pf`].
    pub pf_src: u8,
    /// **A byte whose bit 4 is AF** (`lhs ^ rhs ^ res`), not AF itself. See [`Self::af`], [`Self::pf_src`].
    pub af_src: u8,
    pub zf: u8,
    pub sf: u8,
    pub of: u8,
    pub df: u8,
    pub control: ControlHeader,
    /// XMM0-XMM15 as [lo_64, hi_64]; 16-byte aligned for single-access moves.
    pub xmm: Align16<[[u64; 2]; 16]>,
    pub fs_base: u64,
    pub gs_base: u64,

    /// x87 registers as `[mantissa, sign_exp]` in FXSAVE `_st[i]` layout (explicit integer bit at 63).
    /// `ST(i)` is slot `(fpu_top + i) & 7`.
    pub fpr: [[u64; 2]; 8],
    /// Top-of-stack pointer (0-7).
    pub fpu_top: u16,
    /// Condition codes C0-C3 at bits 8, 9, 10, 14; `TOP` is materialised from `fpu_top` on `FNSTSW`.
    pub fpu_sw: u16,
    pub fpu_cw: u16,
    /// Abridged (`FXSAVE`) tag word: bit `i` set when physical register `i` is valid.
    /// The full 2-bit tag word of `FNSTENV`/`FLDENV` is derived from it.
    pub fpu_tag: u16,

    /// Honoured in full under a native [`FpEnvironment`](crate::core::fpenv::FpEnvironment), which keeps the
    /// exception flags in the host's status register until guest code exits. Unmasked exceptions never trap.
    ///
    /// Otherwise only `RC` is a control input: it rounds float-to-integer, integer-to-float and `ROUND*` imm-bit-2
    /// conversions. FIXME (ACCURACY): arithmetic and `CVTSD2SS`/`CVTPD2PS` always round to nearest; `FZ`, `DAZ`
    /// and the exception bits do nothing.
    pub mxcsr: u32,

    pub cs: u16,
    pub ss: u16,
    pub ds: u16,
    pub es: u16,
    /// `FS` selector; independent of [`fs_base`](Self::fs_base).
    pub fs: u16,
    pub gs: u16,

    /// Next link row for the exited region ([`BlockLinkEntry`](crate::core::link::BlockLinkEntry)
    /// address in [`link_table`](Self::link_table)), or zero for "service this exit yourself".
    pub link_hit: u64,
    /// Base of the call-return ring ([`CallRetEntry`](crate::core::callret::CallRetEntry)), or null (prediction off).
    /// Must be [`CallRetConfig::bytes`] long, 8-byte aligned and zeroed.
    ///
    /// [`CallRetConfig::bytes`]: crate::core::callret::CallRetConfig::bytes
    pub callret_base: *mut crate::core::callret::CallRetEntry,
    /// Byte offset of the top ring frame; any value is valid, so push/pop need no bounds check.
    pub callret_off: u64,
    /// Live guest calls as host frames ([`crate::core::hostframe`]); maintained by lifted code, host zeroes it once.
    pub host_frame_depth: u32,
    /// Padding so the struct size is independent of what follows `host_frame_depth`.
    pub _pad_host_frame: u32,
    /// Address of the side stack's top pair ([`crate::core::sidestack`]). Must be inside a
    /// stack aligned to its size before entering a region that uses one: there is no null check.
    pub side_stack: u64,
    /// `RET`s that matched their pair, and that did not; see
    /// [`SideStackOffsets`](crate::core::sidestack::SideStackOffsets).
    pub matched_returns: u64,
    pub missed_returns: u64,
    /// The host's floating-point control register while guest code runs under a native
    /// [`FpEnvironment`](crate::core::fpenv::FpEnvironment). Maintained by lifted code.
    pub host_fp_control: u64,
}

impl Default for RegisterContext {
    /// Processor post-reset state: zero except `mxcsr` and `fpu_cw` ([`MXCSR_RESET`], [`X87_CW_RESET`]).
    /// `cs`/`ss` default to Darwin's values; Linux/Windows hosts should overwrite them
    /// ([`CS_USER64_LINUX`], [`SS_USER64_LINUX`]).
    fn default() -> Self {
        Self {
            rax: 0,
            rcx: 0,
            rdx: 0,
            rbx: 0,
            rsp: 0,
            rbp: 0,
            rsi: 0,
            rdi: 0,
            r8: 0,
            r9: 0,
            r10: 0,
            r11: 0,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
            rip: 0,
            callbacks: X86_64Callbacks::default(),
            link_table: std::ptr::null_mut(),
            cf: 0,
            // Odd parity: the flag is 0, and RFLAGS after reset has PF clear.
            pf_src: 1,
            af_src: 0,
            zf: 0,
            sf: 0,
            of: 0,
            df: 0,
            control: ControlHeader::ZERO,
            xmm: Align16([[0; 2]; 16]),
            fs_base: 0,
            gs_base: 0,
            fpr: [[0; 2]; 8],
            fpu_top: 0,
            fpu_sw: 0,
            fpu_cw: X87_CW_RESET,
            fpu_tag: 0,
            mxcsr: MXCSR_RESET,
            cs: CS_USER64_DARWIN,
            ss: SS_USER64_DARWIN,
            ds: 0,
            es: 0,
            fs: 0,
            gs: 0,
            link_hit: 0,
            callret_base: std::ptr::null_mut(),
            callret_off: 0,
            host_frame_depth: 0,
            _pad_host_frame: 0,
            side_stack: 0,
            matched_returns: 0,
            missed_returns: 0,
            host_fp_control: 0,
        }
    }
}

impl RegisterContext {
    pub fn pf(&self) -> bool {
        self.pf_src.count_ones().is_multiple_of(2)
    }

    pub fn set_pf(&mut self, pf: bool) {
        self.pf_src = u8::from(!pf);
    }

    pub fn af(&self) -> bool {
        self.af_src & 0x10 != 0
    }

    pub fn set_af(&mut self, af: bool) {
        self.af_src = u8::from(af) << 4;
    }

    pub fn new() -> Self {
        Self::default()
    }

    /// How [`Self::mxcsr`] maps onto an AArch64 host's registers under a native environment; for
    /// an x86-64 host, [`MXCSR_ON_X86_64`].
    pub const fn fp_environment(afp: bool) -> GuestFpEnvironment {
        if afp { MXCSR_ALTERNATE } else { MXCSR_BASELINE }
    }
}

/// Reads control fields as if declared inline (`ctx.exit_reason`).
impl std::ops::Deref for RegisterContext {
    type Target = ControlHeader;

    #[inline]
    fn deref(&self) -> &ControlHeader {
        &self.control
    }
}

impl std::ops::DerefMut for RegisterContext {
    #[inline]
    fn deref_mut(&mut self) -> &mut ControlHeader {
        &mut self.control
    }
}

const EXT_INT: u64 = 1 << 63;
const EXT_BIAS_DELTA: i32 = 16383 - 1023;
const EXTRA_BITS: u32 = 63 - 52;
const DOUBLE_QUIET: u64 = 1 << 51;
const DOUBLE_INF: u64 = f64::INFINITY.to_bits();

/// Convert an x87 register to binary64 with the reset rounding mode.
/// Like FST, quiet signaling NaNs and map unsupported values to indefinite.
#[inline]
pub fn f80_to_f64_bits(mantissa: u64, sign_exp: u16) -> u64 {
    let sign = u64::from(sign_exp >> 15) << 63;
    let exp = i32::from(sign_exp & 0x7fff);
    if exp != 0 && mantissa & EXT_INT == 0 {
        return EXT_INT | DOUBLE_INF | DOUBLE_QUIET;
    }
    if exp == 0x7fff {
        let payload = if mantissa == EXT_INT {
            0
        } else {
            ((mantissa & !EXT_INT) >> EXTRA_BITS) | DOUBLE_QUIET
        };
        return sign | DOUBLE_INF | payload;
    }
    let biased = exp - EXT_BIAS_DELTA;
    if biased >= 0x7ff {
        return sign | DOUBLE_INF;
    }
    let shift = EXTRA_BITS + (1 - biased).max(0) as u32;
    if shift > 64 {
        return sign;
    }
    let sig = mantissa.checked_shr(shift).unwrap_or(0);
    let discarded = mantissa << (64 - shift);
    let inc = u64::from((discarded | (sig & 1)) > EXT_INT);
    let base = (biased - 1).max(0) as u64;
    sign | ((base << 52) + sig + inc)
}

/// Convert binary64 bits to the x87 register encoding used by FLD.
#[inline]
pub fn f64_bits_to_f80(bits: u64) -> (u64, u16) {
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits & DOUBLE_INF) >> 52) as i32;
    let frac = bits & ((1 << 52) - 1);
    match exp {
        0 if frac == 0 => (0, sign),
        0 => {
            let shift = frac.leading_zeros();
            let exp = EXT_BIAS_DELTA + 1 + EXTRA_BITS as i32 - shift as i32;
            (frac << shift, sign | exp as u16)
        }
        0x7ff => {
            let quiet = if frac == 0 { 0 } else { DOUBLE_QUIET };
            (EXT_INT | ((frac | quiet) << EXTRA_BITS), sign | 0x7fff)
        }
        _ => (
            EXT_INT | (frac << EXTRA_BITS),
            sign | (exp + EXT_BIAS_DELTA) as u16,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `xmm`'s alignment saves 22 instructions per region entry; this checks the padding before it still adds up.
    #[test]
    fn the_vector_save_area_stays_sixteen_byte_aligned() {
        assert_eq!(std::mem::offset_of!(RegisterContext, xmm) % 16, 0);
    }

    /// Link and call-return fields are pointer-aligned, as the probe's notrap aligned accesses assume.
    #[test]
    fn the_link_fields_are_aligned_for_the_probe() {
        assert_eq!(std::mem::offset_of!(RegisterContext, link_table) % 8, 0);
        assert_eq!(std::mem::offset_of!(RegisterContext, link_hit) % 8, 0);
        assert_eq!(std::mem::offset_of!(RegisterContext, callret_base) % 8, 0);
        assert_eq!(std::mem::offset_of!(RegisterContext, callret_off) % 8, 0);
    }

    /// Offsets at or below `xmm` may be hardcoded by hosts: append fields, never insert.
    #[test]
    fn appending_a_field_does_not_move_the_ones_below_it() {
        assert_eq!(std::mem::offset_of!(RegisterContext, link_table), 152);
        assert_eq!(std::mem::offset_of!(RegisterContext, xmm), 192);
        assert_eq!(std::mem::offset_of!(RegisterContext, link_hit), 616);
    }

    /// A fresh context links nothing: null table makes the probe a return, zero `link_hit` is inert.
    #[test]
    fn a_default_context_is_unlinked() {
        let ctx = RegisterContext::new();
        assert!(ctx.link_table.is_null());
        assert_eq!(ctx.link_hit, 0);
        assert!(ctx.callret_base.is_null());
        assert_eq!(ctx.host_frame_depth, 0);
    }
}
