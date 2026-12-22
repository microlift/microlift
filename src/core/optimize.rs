use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Optimization {
    /// Skip the fixup giving a *generated* NaN the guest's bit pattern.
    ///
    /// Safe only if the guest never inspects sign or payload bits of a generated NaN.
    UnsafeImpreciseNaN,
    /// Skip the #DE guards `DIV`/`IDIV` emit.
    ///
    /// Safe only for a guest that never divides invalidly: an overflowing quotient is truncated,
    /// and a zero divisor traps on the host; no `DivideError` exit.
    UnsafeImpreciseDivisionExceptions,
    /// Leave the guest's rounding mode, flush modes and exception flags in the host's
    /// registers when guest code exits or calls the host, under
    /// [`FpEnvironment::Native`](crate::core::fpenv::FpEnvironment::Native).
    ///
    /// Host arithmetic then rounds and flushes as the guest asked, and what it raises
    /// reaches the guest: right for a guest that expects this of a host `libm`, wrong for
    /// host code that assumes the default environment.
    UnsafeSkipMxcsrReset,
    /// Leave FEAT_AFP's alternate behaviors on when guest code exits or calls the host,
    /// under [`FpEnvironment::Native`](crate::core::fpenv::FpEnvironment::Native) with `afp`.
    ///
    /// Host arithmetic then has x86's NaNs, minimum and maximum, and its scalar operations
    /// keep the upper elements of a vector register instead of zeroing them, which host code
    /// may rely on. Without it each exit and inline host call writes `FPCR` twice.
    UnsafeSkipAfpReset,
}

impl Optimization {
    pub const ALL: &'static [Optimization] = &[
        Optimization::UnsafeImpreciseNaN,
        Optimization::UnsafeImpreciseDivisionExceptions,
        Optimization::UnsafeSkipMxcsrReset,
        Optimization::UnsafeSkipAfpReset,
    ];

    fn bit(self) -> u32 {
        1 << (Optimization::ALL
            .iter()
            .position(|&o| o == self)
            .expect("in ALL") as u32)
    }

    pub fn name(self) -> &'static str {
        match self {
            Optimization::UnsafeImpreciseNaN => "unsafe-imprecise-nan",
            Optimization::UnsafeImpreciseDivisionExceptions => {
                "unsafe-imprecise-division-exceptions"
            }
            Optimization::UnsafeSkipMxcsrReset => "unsafe-skip-mxcsr-reset",
            Optimization::UnsafeSkipAfpReset => "unsafe-skip-afp-reset",
        }
    }
}

/// A set of enabled [`Optimization`]s; defaults to none.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Optimizations {
    enabled: u32,
}

impl Optimizations {
    pub const fn none() -> Self {
        Optimizations { enabled: 0 }
    }

    pub fn all() -> Self {
        Self::none().only(Optimization::ALL)
    }

    pub fn with(mut self, opt: Optimization) -> Self {
        self.enabled |= opt.bit();
        self
    }

    pub fn without(mut self, opt: Optimization) -> Self {
        self.enabled &= !opt.bit();
        self
    }

    pub fn only(mut self, opts: &[Optimization]) -> Self {
        self.enabled = opts.iter().fold(0, |acc, o| acc | o.bit());
        self
    }

    pub fn allows(self, opt: Optimization) -> bool {
        self.enabled & opt.bit() != 0
    }

    pub fn active(self) -> impl Iterator<Item = Optimization> {
        Optimization::ALL
            .iter()
            .copied()
            .filter(move |&o| self.allows(o))
    }
}

impl fmt::Debug for Optimizations {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Optimizations(")?;
        let mut first = true;
        for opt in self.active() {
            if !first {
                write!(f, " ")?;
            }
            write!(f, "+{}", opt.name())?;
            first = false;
        }
        write!(f, ")")
    }
}
