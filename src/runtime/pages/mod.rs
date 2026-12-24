//! The host's page mappings, as the code arena and the image loader need them.

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub(super) use unix::*;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub(super) use windows::*;

/// Memory that holds code: `exec` is where it runs and `write` where it is written.
/// They are the same address where the platform toggles protection instead.
#[derive(Clone, Copy)]
pub(super) struct CodeMapping {
    pub exec: *mut u8,
    pub write: *mut u8,
}
