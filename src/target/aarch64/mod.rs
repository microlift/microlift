//! Settings for AArch64 code.

pub(crate) mod tso;

use crate::core::specialize::Specialization;
use target_lexicon::{Endianness, OperatingSystem, Triple};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Aarch64Config {
    pub specialization: Specialization,
    pub tso: TsoConfig,
}

/// How AArch64 code keeps [`total_store_order`](crate::core::LifterConfig::total_store_order);
/// inert without it. The default uses barriers alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TsoConfig {
    /// Use load-acquire and store-release where they cost less than barriers, and give a
    /// load the value an earlier store in its block left. Little-endian targets only.
    pub ordered_accesses: bool,
    /// The host orders its own loads (`DMB ISHLD`) before every entry to a region.
    ///
    /// Pinned regions then assume no load is pending and leave none, so a link between two
    /// needs no barrier. **A host that claims this without the barrier breaks the guest's
    /// memory order.**
    pub host_orders_loads: bool,
    /// An aligned `STP` of X registers is single-copy atomic (FEAT_LSE2). Loops that copy
    /// 16-byte vectors then store them whole, as x86 CPUs with AVX do.
    pub atomic_pairs: bool,
}

impl TsoConfig {
    /// Everything `triple` is known to support. Leaves out what the host has to promise.
    pub fn for_triple(triple: &Triple) -> Self {
        Self {
            ordered_accesses: triple.endianness() == Ok(Endianness::Little),
            host_orders_loads: false,
            // Every Mac with an AArch64 CPU has FEAT_LSE2.
            atomic_pairs: matches!(
                triple.operating_system,
                OperatingSystem::Darwin(_) | OperatingSystem::MacOSX(_)
            ),
        }
    }
}
