//! The guest's floating-point environment, run on the host's own.
//!
//! Under a native [`FpEnvironment`] the guest's rounding mode, flush modes and sticky
//! exception flags live in the host's registers while guest code runs, so guest arithmetic
//! needs no fix-up for them. Those are AArch64's `FPCR` and `FPSR`, or the control and the
//! flag bits of x86-64's `MXCSR`, called `FPCR` and `FPSR` here too. They are switched only
//! where guest code starts or stops running:
//!
//! ```text
//!   entry:         host = FPCR;  FPCR = guest control;  status = FPSR;  FPSR = 0
//!   guest writes:  FPCR = guest control;  FPSR = 0
//!   inline host    FPCR = host;  <call>;  FPCR = guest control
//!   call:
//!   exit:          guest flags |= FPSR;  FPSR = status;  FPCR = host
//! ```
//!
//! A link between regions switches nothing: the environment is already the guest's. No
//! register is written with the value it holds, so a guest on the host's own modes pays
//! only for the reads.
//!
//! The context's guest control register stays authoritative for the modes. Its sticky flags
//! are behind `FPSR` while guest code runs, and are brought up to date wherever a host can
//! see them: exits, callbacks, and bridges whose [effects](crate::core::bridge::BridgeEffects)
//! name the environment. A host that takes control asynchronously (a signal) must do it
//! itself; see [`GuestFpEnvironment`].
//!
//! Exceptions are only recorded: an unmasked one does not trap.

use cranelift::prelude::*;
use cranelift_codegen::isa::TargetIsa;
use target_lexicon::Architecture;

use super::optimize::{Optimization, Optimizations};
use super::{GuestArch, LiftEngine, LifterConfig};

/// Who provides the guest's floating-point environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FpEnvironment {
    /// The lifted code, as far as it goes: guest code runs in the host's environment, only
    /// conversions follow the guest's rounding mode, and no exception flag is recorded.
    #[default]
    Emulated,
    /// AArch64's `FPCR` and `FPSR`. The ISA must be [configured](Self::configure) for it.
    Native {
        /// Run with FEAT_AFP's alternate behaviors (`FPCR.AH` and `FPCR.NEP`), under which the
        /// host's NaNs, minimum and maximum, denormal handling and scalar merges are x86's.
        ///
        /// Costs a control-register write on each entry, exit and inline host call; see
        /// [`Optimization::UnsafeSkipAfpReset`].
        afp: bool,
    },
    /// An x86-64 host's `MXCSR`. The ISA must be [configured](Self::configure) for it.
    NativeMxcsr,
}

impl FpEnvironment {
    /// The most `isa`'s processor supports. Not every guest can run in every environment; see
    /// [`GuestArch::fp_environment`].
    pub fn for_isa(isa: &dyn TargetIsa) -> Self {
        if !isa.has_fp_environment_lowering() {
            return Self::Emulated;
        }
        match isa.triple().architecture {
            Architecture::Aarch64(_) => Self::Native {
                afp: isa_flag(isa, HAS_AFP),
            },
            Architecture::X86_64 | Architecture::X86_64h => Self::NativeMxcsr,
            _ => Self::Emulated,
        }
    }

    /// [`Self::for_isa`] of the processor this runs on.
    pub fn host() -> Self {
        let flags = settings::Flags::new(settings::builder());
        cranelift_native::builder()
            .ok()
            .and_then(|builder| builder.finish(flags).ok())
            .map_or(Self::Emulated, |isa| Self::for_isa(&*isa))
    }

    /// Set the shared settings code lifted for this environment must be compiled with.
    pub fn configure(self, flags: &mut settings::Builder) {
        let preserve = if self.is_native() { "true" } else { "false" };
        flags
            .set("preserve_fp_environment", preserve)
            .expect("a boolean setting");
    }

    /// The ISA settings code lifted for this environment must be compiled with.
    pub fn isa_settings(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::Native { afp: true } => &[(HAS_AFP, "true"), (USE_AFP, "true")],
            Self::NativeMxcsr => &[("has_sse41", "true")],
            Self::Emulated | Self::Native { afp: false } => &[],
        }
    }

    pub fn is_native(self) -> bool {
        self != Self::Emulated
    }

    pub fn uses_afp(self) -> bool {
        self == Self::Native { afp: true }
    }

    /// Whether host arithmetic has x86's NaNs, minimum and maximum, and denormal handling.
    pub fn has_x86_arithmetic(self) -> bool {
        self.uses_afp() || self == Self::NativeMxcsr
    }

    /// Refuses an ISA that would compile code lifted for this environment to something else.
    pub(crate) fn check_isa(self, isa: &dyn TargetIsa) -> crate::Result<()> {
        let refuse = |why: &str| Err(crate::MicroliftError::CraneliftError(why.into()));
        if self.is_native() {
            let supported = Self::for_isa(isa);
            if !supported.is_native()
                || (self == Self::NativeMxcsr) != (supported == Self::NativeMxcsr)
            {
                return refuse(
                    "the ISA does not have the lift's native floating-point environment; \
                     see FpEnvironment::for_isa",
                );
            }
            if !isa.flags().preserve_fp_environment() {
                return refuse(
                    "a native floating-point environment needs an ISA with \
                     preserve_fp_environment; see FpEnvironment::configure",
                );
            }
        }
        if self.uses_afp() != isa_flag(isa, USE_AFP) {
            return refuse(
                "the ISA's use_afp does not match the lift's floating-point environment; \
                 see FpEnvironment::isa_settings",
            );
        }
        Ok(())
    }
}

/// The ISA setting a processor with FEAT_AFP has.
const HAS_AFP: &str = "has_afp";
/// The ISA setting for code that runs with FEAT_AFP's alternate behaviors.
const USE_AFP: &str = "use_afp";

fn isa_flag(isa: &dyn TargetIsa, name: &str) -> bool {
    isa.isa_flags()
        .iter()
        .any(|flag| flag.name == name && flag.as_bool() == Some(true))
}

/// AArch64's `FPCR`.
pub mod fpcr {
    /// Flush denormal inputs to zero. FEAT_AFP.
    pub const FIZ: u32 = 0;
    /// Alternate handling of NaNs, denormals and flags. FEAT_AFP.
    pub const AH: u32 = 1;
    /// Scalar operations keep the upper elements of their first source. FEAT_AFP.
    pub const NEP: u32 = 2;
    /// Round up; with [`RM`], toward zero.
    pub const RP: u32 = 22;
    /// Round down; with [`RP`], toward zero.
    pub const RM: u32 = 23;
    /// Flush denormal results to zero, and inputs too unless [`AH`] is set.
    pub const FZ: u32 = 24;

    /// What [`FpEnvironment::Native`](super::FpEnvironment::Native) with `afp` always sets.
    pub const ALTERNATE: u64 = 1 << AH | 1 << NEP;
}

/// AArch64's `FPSR`: the cumulative exception flags.
pub mod fpsr {
    pub const IOC: u32 = 0;
    pub const DZC: u32 = 1;
    pub const OFC: u32 = 2;
    pub const UFC: u32 = 3;
    pub const IXC: u32 = 4;
    pub const IDC: u32 = 7;
}

/// Where each bit of one register goes in another, as `(from, to)`; a bit may go to several.
#[derive(Debug, Clone, Copy)]
pub struct BitMap(pub &'static [(u32, u32)]);

impl BitMap {
    pub const fn apply(self, value: u64) -> u64 {
        let mut result = 0;
        let mut i = 0;
        while i < self.0.len() {
            let (from, to) = self.0[i];
            result |= (value >> from & 1) << to;
            i += 1;
        }
        result
    }

    /// [`Self::apply`] on an `I64`, moving bits that travel the same distance together.
    fn emit(self, b: &mut FunctionBuilder, value: Value) -> Value {
        let mut moves: Vec<(i64, u64)> = Vec::new();
        for &(from, to) in self.0 {
            let distance = i64::from(to) - i64::from(from);
            match moves.iter_mut().find(|(d, _)| *d == distance) {
                Some((_, mask)) => *mask |= 1 << from,
                None => moves.push((distance, 1 << from)),
            }
        }
        let moved = moves.into_iter().map(|(distance, mask)| {
            let bits = b.ins().band_imm_u(value, mask as i64);
            match distance {
                0 => bits,
                1.. => b.ins().ishl_imm_u(bits, distance),
                _ => b.ins().ushr_imm_u(bits, -distance),
            }
        });
        let moved: Vec<Value> = moved.collect();
        moved
            .into_iter()
            .reduce(|a, c| b.ins().bor(a, c))
            .expect("an environment maps some bit")
    }
}

/// How a guest's floating-point control and status register maps onto the host's
/// ([`GuestArch::fp_environment`]).
///
/// A host that interrupts guest code, rather than being returned to or called, finds the
/// guest's environment still in `FPCR` and `FPSR`. To leave it there it must merge
/// [`guest_flags`](Self::guest_flags) of the interrupted `FPSR` into the guest's register, and
/// restore the `FPCR` that [`host_control_offset`](Self::host_control_offset) holds.
#[derive(Debug, Clone, Copy)]
pub struct GuestFpEnvironment {
    /// Context offset of the guest's `u32` control register.
    pub guest_control_offset: i32,
    /// May coincide with the control register when the guest combines both.
    pub guest_status_offset: i32,
    /// Context offset of a `u64` holding the host's `FPCR` while guest code runs.
    pub host_control_offset: i32,
    /// Guest control bits to `FPCR`.
    pub control: BitMap,
    /// `FPSR` bits to guest flags.
    pub status: BitMap,
    /// The `FPCR` bits every guest control value has.
    pub always: u64,
    /// Those of `always` that [`Optimization::UnsafeSkipAfpReset`] leaves on for host code.
    pub alternate: u64,
}

impl GuestFpEnvironment {
    /// The `FPCR` that guest code with control register `guest` runs with.
    pub const fn host_control(&self, guest: u32) -> u64 {
        self.control.apply(guest as u64) | self.always
    }

    /// The guest's exception flags for `fpsr`.
    pub const fn guest_flags(&self, fpsr: u64) -> u32 {
        self.status.apply(fpsr) as u32
    }
}

/// [`LifterConfig::fp_environment`], if native; an error if the guest cannot be run so.
pub(super) fn active<A: GuestArch>(
    config: &LifterConfig,
) -> crate::Result<Option<GuestFpEnvironment>> {
    if !config.fp_environment.is_native() || config.analysis_mode {
        return Ok(None);
    }
    match A::fp_environment(config.fp_environment) {
        Some(environment) => Ok(Some(environment)),
        None => Err(crate::MicroliftError::CraneliftError(format!(
            "this guest cannot run in {:?}",
            config.fp_environment
        ))),
    }
}

/// What an exit must put back; made by [`FpSwitch::enter`].
#[derive(Clone, Copy)]
pub(super) struct Entered {
    /// The host control an enclosing entry on the same context saved.
    enclosing: Value,
    /// The host's `FPSR`; `None` if it is not reset.
    status: Option<Value>,
}

/// Emits the switches between the guest's environment and the host's.
#[derive(Clone, Copy)]
pub(super) struct FpSwitch {
    environment: GuestFpEnvironment,
    guest_control_flags: MemFlagsData,
    guest_status_flags: MemFlagsData,
    host_control_flags: MemFlagsData,
    /// Reset the rounding and flush modes, and the status flags, for host code.
    reset_modes: bool,
    /// Reset [`fpcr::ALTERNATE`] for host code.
    reset_alternate: bool,
}

impl FpSwitch {
    /// `flags` gives the memory flags of the context field at an offset.
    pub(super) fn new(
        environment: GuestFpEnvironment,
        optimizations: Optimizations,
        flags: impl Fn(i32) -> MemFlagsData,
    ) -> Self {
        Self {
            environment,
            guest_control_flags: flags(environment.guest_control_offset),
            guest_status_flags: flags(environment.guest_status_offset),
            host_control_flags: flags(environment.host_control_offset),
            reset_modes: !optimizations.allows(Optimization::UnsafeSkipMxcsrReset),
            reset_alternate: !optimizations.allows(Optimization::UnsafeSkipAfpReset),
        }
    }

    fn load_guest(&self, b: &mut FunctionBuilder, ctx_ptr: Value) -> Value {
        let offset = self.environment.guest_control_offset;
        b.ins()
            .load(types::I32, self.guest_control_flags, ctx_ptr, offset)
    }

    fn load_host_control(&self, b: &mut FunctionBuilder, ctx_ptr: Value) -> Value {
        let offset = self.environment.host_control_offset;
        b.ins()
            .load(types::I64, self.host_control_flags, ctx_ptr, offset)
    }

    fn store_host_control(&self, b: &mut FunctionBuilder, ctx_ptr: Value, control: Value) {
        let offset = self.environment.host_control_offset;
        b.ins()
            .store(self.host_control_flags, control, ctx_ptr, offset);
    }

    fn clear_status(&self, b: &mut FunctionBuilder) -> Value {
        let zero = b.ins().iconst(types::I64, 0);
        b.ins().swap_fp_status(zero)
    }

    /// Switch to the guest's modes, returning the host's.
    fn set_guest_modes(&self, b: &mut FunctionBuilder, ctx_ptr: Value) -> Value {
        let guest = self.load_guest(b, ctx_ptr);
        let guest = b.ins().uextend(types::I64, guest);
        let mut control = self.environment.control.emit(b, guest);
        if self.environment.always != 0 {
            control = b.ins().bor_imm_u(control, self.environment.always as i64);
        }
        b.ins().swap_fp_control(control)
    }

    /// Switch to what host code runs with, returning the guest's modes; `None` if host code
    /// runs with exactly those.
    fn set_host_modes(&self, b: &mut FunctionBuilder, ctx_ptr: Value) -> Option<Value> {
        // Without FEAT_AFP the guest has no bits of its own there to reset or to keep.
        let alternate = self.environment.alternate as i64;
        let control = match (self.reset_modes, self.reset_alternate) {
            (true, true) => self.load_host_control(b, ctx_ptr),
            (true, false) => {
                let host = self.load_host_control(b, ctx_ptr);
                b.ins().bor_imm_s(host, alternate)
            }
            (false, true) if alternate != 0 => {
                let host = self.load_host_control(b, ctx_ptr);
                let host = b.ins().band_imm_s(host, alternate);
                let guest = b.ins().get_fp_control();
                let guest = b.ins().band_imm_s(guest, !alternate);
                b.ins().bor(guest, host)
            }
            (false, _) => return None,
        };
        Some(b.ins().swap_fp_control(control))
    }

    fn merge_flags(&self, b: &mut FunctionBuilder, ctx_ptr: Value, status: Value) {
        let raised = self.environment.status.emit(b, status);
        let raised = b.ins().ireduce(types::I32, raised);
        let offset = self.environment.guest_status_offset;
        let guest = b
            .ins()
            .load(types::I32, self.guest_status_flags, ctx_ptr, offset);
        let merged = b.ins().bor(guest, raised);
        b.ins()
            .store(self.guest_status_flags, merged, ctx_ptr, offset);
    }

    /// Guest code starts running.
    pub(super) fn enter(&self, b: &mut FunctionBuilder, ctx_ptr: Value) -> Entered {
        let host = self.set_guest_modes(b, ctx_ptr);
        let enclosing = self.load_host_control(b, ctx_ptr);
        self.store_host_control(b, ctx_ptr, host);
        Entered {
            enclosing,
            status: self.reset_modes.then(|| self.clear_status(b)),
        }
    }

    /// Guest code stops running: the other half of [`Self::enter`].
    pub(super) fn leave(&self, b: &mut FunctionBuilder, ctx_ptr: Value, entered: Entered) {
        let raised = match entered.status {
            Some(status) => b.ins().swap_fp_status(status),
            None => self.clear_status(b),
        };
        self.merge_flags(b, ctx_ptr, raised);
        self.set_host_modes(b, ctx_ptr);
        self.store_host_control(b, ctx_ptr, entered.enclosing);
    }

    /// Before an inline call to host code that may use the guest's environment.
    fn suspend(&self, b: &mut FunctionBuilder, ctx_ptr: Value) {
        let raised = self.clear_status(b);
        self.merge_flags(b, ctx_ptr, raised);
        self.set_host_modes(b, ctx_ptr);
    }

    /// The other half of [`Self::suspend`].
    fn resume(&self, b: &mut FunctionBuilder, ctx_ptr: Value) {
        self.set_guest_modes(b, ctx_ptr);
        if self.reset_modes {
            self.clear_status(b);
        }
    }
}

/// An inline host call in progress ([`LiftEngine::begin_host_call`]).
#[must_use]
pub(crate) struct HostCall {
    guest_modes: Option<Value>,
}

impl<A: GuestArch> LiftEngine<'_, A> {
    /// The environment guest arithmetic runs in.
    pub fn fp_environment(&self) -> FpEnvironment {
        match self.fp_switch {
            Some(_) => self.config.fp_environment,
            None => FpEnvironment::Emulated,
        }
    }

    fn fp_switch(&self) -> Option<(FpSwitch, Variable)> {
        Some((self.fp_switch?, A::context_ptr_var(&self.state)))
    }

    /// Enter the guest's environment, in a function the host calls directly.
    pub(super) fn enter_fp_environment(&mut self) {
        // The entry thunk does it for a pinned region.
        if self.pinned() {
            return;
        }
        if let Some((switch, ctx_ptr)) = self.fp_switch() {
            let ctx_ptr = self.builder.use_var(ctx_ptr);
            self.fp_entered = Some(switch.enter(&mut self.builder, ctx_ptr));
        }
    }

    /// Before a return to whatever [`Self::enter_fp_environment`] was entered from.
    pub(super) fn leave_fp_environment(&mut self) {
        if let (Some(entered), Some((switch, ctx_ptr))) = (self.fp_entered, self.fp_switch()) {
            let ctx_ptr = self.builder.use_var(ctx_ptr);
            switch.leave(&mut self.builder, ctx_ptr, entered);
        }
    }

    /// Before an inline call to host code that may read or write the guest's control and
    /// status register in the context. Pair with [`Self::resume_fp_environment`].
    pub fn suspend_fp_environment(&mut self) {
        if let Some((switch, ctx_ptr)) = self.fp_switch() {
            let ctx_ptr = self.builder.use_var(ctx_ptr);
            switch.suspend(&mut self.builder, ctx_ptr);
        }
    }

    pub fn resume_fp_environment(&mut self) {
        if let Some((switch, ctx_ptr)) = self.fp_switch() {
            let ctx_ptr = self.builder.use_var(ctx_ptr);
            switch.resume(&mut self.builder, ctx_ptr);
        }
    }

    /// Before an inline call to host code that touches no guest floating-point state. The
    /// status flags stay shared: what a host math function raises, the guest's would have.
    pub(crate) fn begin_host_call(&mut self) -> HostCall {
        let guest_modes = self.fp_switch().and_then(|(switch, ctx_ptr)| {
            let ctx_ptr = self.builder.use_var(ctx_ptr);
            switch.set_host_modes(&mut self.builder, ctx_ptr)
        });
        HostCall { guest_modes }
    }

    pub(crate) fn end_host_call(&mut self, call: HostCall) {
        if let Some(guest_modes) = call.guest_modes {
            self.builder.ins().swap_fp_control(guest_modes);
        }
    }

    /// Bring the context's sticky flags up to date, for guest code about to read them.
    pub fn publish_fp_status(&mut self) {
        if let Some((switch, ctx_ptr)) = self.fp_switch() {
            let ctx_ptr = self.builder.use_var(ctx_ptr);
            let raised = self.builder.ins().get_fp_status();
            switch.merge_flags(&mut self.builder, ctx_ptr, raised);
        }
    }

    /// Guest code replaced its control and status register in the context.
    pub fn reload_fp_environment(&mut self) {
        if let Some((switch, ctx_ptr)) = self.fp_switch() {
            let ctx_ptr = self.builder.use_var(ctx_ptr);
            switch.clear_status(&mut self.builder);
            switch.set_guest_modes(&mut self.builder, ctx_ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bit_map_moves_each_bit_to_every_place_it_names() {
        let map = BitMap(&[(0, 4), (1, 5), (3, 0), (3, 7)]);
        assert_eq!(map.apply(0b0000), 0);
        assert_eq!(map.apply(0b0011), 0b0011_0000);
        assert_eq!(map.apply(0b1000), 0b1000_0001);
        assert_eq!(map.apply(!0), 0b1011_0001);
    }
}
