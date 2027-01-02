//! Settings that mean something on one host architecture only.
//!
//! [`LifterConfig`](crate::core::LifterConfig) holds what every target shares, and one
//! [`TargetConfig`] for the architecture the code will be compiled for.

pub mod aarch64;

use crate::core::specialize::{Spec, SpecTarget, Specialization};
use crate::core::tso::insert_fences;
use aarch64::{Aarch64Config, TsoConfig};
use cranelift_codegen::entity::EntitySet;
use cranelift_codegen::ir::{AliasRegion, Function, Inst};
use cranelift_codegen::isa::TargetIsa;
use target_lexicon::Triple;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct X86_64Config {
    pub specialization: Specialization,
}

/// The architecture code is compiled for, with the settings only it has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum TargetConfig {
    /// Portable code.
    #[default]
    Generic,
    X86_64(X86_64Config),
    Aarch64(Aarch64Config),
}

impl TargetConfig {
    /// Everything `isa`, as configured, can compile.
    pub fn for_isa(isa: &dyn TargetIsa) -> Self {
        Self::new(Specialization::for_isa(isa), isa.triple())
    }

    /// As [`for_isa`](Self::for_isa), without what depends on ISA flags.
    pub fn for_triple(triple: &Triple) -> Self {
        Self::new(Specialization::for_triple(triple), triple)
    }

    pub fn host() -> Self {
        Self::for_triple(&Triple::host())
    }

    fn new(specialization: Specialization, triple: &Triple) -> Self {
        match specialization.into() {
            Self::Aarch64(config) => Self::Aarch64(Aarch64Config {
                tso: TsoConfig::for_triple(triple),
                ..config
            }),
            other => other,
        }
    }

    pub fn family(&self) -> SpecTarget {
        match self {
            Self::Generic => SpecTarget::Generic,
            Self::X86_64(_) => SpecTarget::X86_64,
            Self::Aarch64(_) => SpecTarget::Aarch64,
        }
    }

    /// The target-specific lowerings, which never change results. One made for another
    /// target is inert.
    pub fn specialization(&self) -> Specialization {
        let specialization = match self {
            Self::Generic => Specialization::generic(),
            Self::X86_64(config) => config.specialization,
            Self::Aarch64(config) => config.specialization,
        };
        match specialization.target() == self.family() {
            true => specialization,
            false => Specialization::generic(),
        }
    }

    pub fn allows(&self, spec: Spec) -> bool {
        self.specialization().allows(spec)
    }

    /// Keep x86 total store order between the accesses of `func` to `guest`.
    ///
    /// `pinned` says that only an entry thunk and other regions enter `func`.
    /// `string_stores` are the stores of repeated string instructions.
    pub(crate) fn order_guest_memory(
        &self,
        func: &mut Function,
        guest: Option<AliasRegion>,
        pinned: bool,
        string_stores: &EntitySet<Inst>,
    ) {
        match (self, guest) {
            (Self::Aarch64(config), Some(guest)) => {
                aarch64::tso::order_guest_memory(func, guest, config.tso, pinned, string_stores)
            }
            _ => insert_fences(func, guest),
        }
    }
}

/// The target `specialization` is for, with its other settings at their defaults.
impl From<Specialization> for TargetConfig {
    fn from(specialization: Specialization) -> Self {
        match specialization.target() {
            SpecTarget::Generic => Self::Generic,
            SpecTarget::X86_64 => Self::X86_64(X86_64Config { specialization }),
            SpecTarget::Aarch64 => Self::Aarch64(Aarch64Config {
                specialization,
                ..Default::default()
            }),
        }
    }
}
