use std::os::fd::AsRawFd;

use super::CodeMapping;
use crate::image::file::View;

pub fn page_size() -> usize {
    // SAFETY: no preconditions.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

/// `mmap`, with the failure value turned into an error.
///
/// # Safety
/// With `MAP_FIXED` in `flags`, the caller must own `at..at + len`.
unsafe fn mmap(
    at: *mut u8,
    len: usize,
    prot: libc::c_int,
    flags: libc::c_int,
    fd: libc::c_int,
    offset: u64,
) -> std::io::Result<*mut u8> {
    // SAFETY: the caller's promise; without `MAP_FIXED` nothing existing is touched.
    let ptr = unsafe { libc::mmap(at.cast(), len, prot, flags, fd, offset as libc::off_t) };
    match ptr == libc::MAP_FAILED {
        true => Err(std::io::Error::last_os_error()),
        false => Ok(ptr.cast()),
    }
}

fn map_new(len: usize, prot: libc::c_int, flags: libc::c_int) -> std::io::Result<*mut u8> {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANON | flags;
    // SAFETY: a fresh anonymous mapping, placed by the kernel.
    unsafe { mmap(std::ptr::null_mut(), len, prot, flags, -1, 0) }
}

/// `len` zeroed, writable bytes.
pub fn map_data(len: usize) -> std::io::Result<*mut u8> {
    map_new(len, libc::PROT_READ | libc::PROT_WRITE, 0)
}

#[cfg(target_os = "macos")]
pub fn map_code(len: usize) -> std::io::Result<CodeMapping> {
    map_writable_code(len, libc::MAP_JIT)
}

/// Maps a shared memory object twice: executable, and writable elsewhere.
#[cfg(not(target_os = "macos"))]
pub fn map_code(len: usize) -> std::io::Result<CodeMapping> {
    let Some(fd) = memory_object() else {
        return map_writable_code(len, 0);
    };
    // SAFETY: a fresh shared mapping of the object.
    let map = |prot| unsafe { mmap(std::ptr::null_mut(), len, prot, libc::MAP_SHARED, fd, 0) };
    // SAFETY: `fd` is the object just created and owned here.
    let sized = unsafe { libc::ftruncate(fd, len as libc::off_t) } == 0;
    let mapped = match sized {
        false => Err(std::io::Error::last_os_error()),
        true => map(libc::PROT_READ | libc::PROT_EXEC).and_then(|exec| {
            let write = map(libc::PROT_READ | libc::PROT_WRITE)?;
            Ok(CodeMapping { exec, write })
        }),
    };
    // SAFETY: the mappings keep the object alive; the descriptor is no longer needed.
    unsafe { libc::close(fd) };
    mapped.or_else(|_| map_writable_code(len, 0))
}

#[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd"))]
fn memory_object() -> Option<libc::c_int> {
    // SAFETY: a NUL-terminated name and valid flags.
    let fd = unsafe { libc::memfd_create(c"microlift-code".as_ptr(), libc::MFD_CLOEXEC) };
    (fd >= 0).then_some(fd)
}

#[cfg(not(any(
    target_os = "macos",
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd"
)))]
fn memory_object() -> Option<libc::c_int> {
    None
}

/// One mapping, writable and executable at once.
fn map_writable_code(len: usize, flags: libc::c_int) -> std::io::Result<CodeMapping> {
    let prot = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
    let ptr = map_new(len, prot, flags)?;
    Ok(CodeMapping {
        exec: ptr,
        write: ptr,
    })
}

/// Maps the first `len` bytes of `file` for reading.
pub fn map_file(file: &std::fs::File, len: usize) -> std::io::Result<*mut u8> {
    let fd = file.as_raw_fd();
    // SAFETY: a fresh read-only mapping.
    unsafe {
        mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            fd,
            0,
        )
    }
}

/// # Safety
/// `at` and `len` must be a [`map_file`] mapping nothing refers to any more.
pub unsafe fn unmap_file(at: *mut u8, len: usize) {
    // SAFETY: the caller's promise.
    unsafe { libc::munmap(at.cast(), len) };
}

/// Reserves `len` inaccessible bytes for [`commit`] to fill in.
pub fn reserve(len: usize) -> std::io::Result<*mut u8> {
    map_new(len, libc::PROT_NONE, 0)
}

/// # Safety
/// `at` and `len` must be a whole [`reserve`] nothing refers to any more.
pub unsafe fn release(at: *mut u8, len: usize) {
    // SAFETY: the caller's promise.
    unsafe { libc::munmap(at.cast(), len) };
}

/// Makes `at..at + len` zeroed, writable memory.
///
/// # Safety
/// The range must lie inside a [`reserve`] the caller owns, on page boundaries.
pub unsafe fn commit(at: *mut u8, len: usize) -> std::io::Result<()> {
    let prot = libc::PROT_READ | libc::PROT_WRITE;
    let flags = libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED;
    // SAFETY: the caller's promise.
    unsafe { mmap(at, len, prot, flags, -1, 0) }.map(|_| ())
}

/// Makes a [`commit`]ted range executable and no longer writable.
///
/// # Safety
/// As for [`commit`], and nothing may write the range afterwards.
pub unsafe fn protect_exec(at: *mut u8, len: usize) -> std::io::Result<()> {
    // SAFETY: the caller's promise.
    match unsafe { libc::mprotect(at.cast(), len, libc::PROT_READ | libc::PROT_EXEC) } {
        0 => Ok(()),
        _ => Err(std::io::Error::last_os_error()),
    }
}

/// Maps an image's code from its file at `at`, inside a [`reserve`]; `false` where the
/// host will not run it so.
pub fn map_image_code(file: &std::fs::File, view: &View<'_>, at: *mut u8) -> bool {
    let fd = file.as_raw_fd();
    let header = view.header();
    #[cfg(target_os = "macos")]
    if !attach_signature(fd, view) {
        return false;
    }
    let prot = libc::PROT_READ | libc::PROT_EXEC;
    let flags = libc::MAP_PRIVATE | libc::MAP_FIXED;
    let len = header.text_len as usize;
    // SAFETY: `at` begins the code's part of the loader's reservation.
    unsafe { mmap(at, len, prot, flags, fd, header.text_offset) }.is_ok()
}

/// Gives the kernel the file's signature over its code, without which Darwin will
/// not map it executable.
#[cfg(target_os = "macos")]
fn attach_signature(fd: libc::c_int, view: &View<'_>) -> bool {
    const F_ADDSIGS: libc::c_int = 59;
    #[repr(C)]
    struct FSignatures {
        file_start: libc::off_t,
        blob_start: *mut libc::c_void,
        blob_size: libc::size_t,
        fsignatures_size: libc::size_t,
        cdhash: [u8; 20],
        hash_type: libc::c_int,
    }
    let signature = view.signature();
    if signature.is_empty() {
        return false;
    }
    let mut request = FSignatures {
        file_start: view.header().text_offset as libc::off_t,
        blob_start: signature.as_ptr().cast_mut().cast(),
        blob_size: signature.len(),
        fsignatures_size: 0,
        cdhash: [0; 20],
        hash_type: 0,
    };
    // SAFETY: `request` names a blob that stays mapped for the call.
    unsafe { libc::fcntl(fd, F_ADDSIGS, &mut request) == 0 }
}

/// A Cranelift runtime routine, by the name the host's C library exports it under.
pub fn c_library_symbol(name: &std::ffi::CStr) -> Option<usize> {
    // SAFETY: a lookup in the default namespace with a NUL-terminated name.
    let address = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
    (!address.is_null()).then_some(address as usize)
}
