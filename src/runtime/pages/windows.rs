use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::ptr::null;

use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_EXECUTE, FILE_MAP_READ, FILE_MAP_WRITE, MEM_COMMIT, MEM_RELEASE,
    MEM_RESERVE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE,
    UnmapViewOfFile, VirtualAlloc, VirtualFree, VirtualProtect,
};
use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

use super::CodeMapping;
use crate::image::file::View;

pub fn page_size() -> usize {
    let mut info = SYSTEM_INFO::default();
    // SAFETY: a writable structure.
    unsafe { GetSystemInfo(&mut info) };
    info.dwPageSize as usize
}

fn checked(ptr: *mut core::ffi::c_void) -> std::io::Result<*mut u8> {
    match ptr.is_null() {
        true => Err(std::io::Error::last_os_error()),
        false => Ok(ptr.cast()),
    }
}

/// `len` zeroed, writable bytes.
pub fn map_data(len: usize) -> std::io::Result<*mut u8> {
    // SAFETY: a fresh allocation, placed by the kernel.
    checked(unsafe { VirtualAlloc(null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) })
}

/// A section of `len` bytes, of `file` or of the page file.
fn section(
    file: Option<&std::fs::File>,
    len: u64,
    protection: PAGE_PROTECTION_FLAGS,
) -> std::io::Result<OwnedHandle> {
    let file = file.map_or(INVALID_HANDLE_VALUE, |file| file.as_raw_handle());
    // SAFETY: a file handle that outlives the call, and no name or attributes.
    let handle = unsafe {
        CreateFileMappingW(
            file,
            null(),
            protection,
            (len >> 32) as u32,
            len as u32,
            null(),
        )
    };
    match handle.is_null() {
        true => Err(std::io::Error::last_os_error()),
        // SAFETY: a new handle nothing else owns.
        false => Ok(unsafe { OwnedHandle::from_raw_handle(handle) }),
    }
}

/// Maps a section twice: executable, and writable elsewhere.
pub fn map_code(len: usize) -> std::io::Result<CodeMapping> {
    let section = section(None, len as u64, PAGE_EXECUTE_READWRITE)?;
    let map = |access| {
        // SAFETY: a view of the section just made, which the view keeps alive.
        checked(unsafe { MapViewOfFile(section.as_raw_handle(), access, 0, 0, len) }.Value)
    };
    let exec = map(FILE_MAP_READ | FILE_MAP_EXECUTE)?;
    let write = map(FILE_MAP_READ | FILE_MAP_WRITE)?;
    Ok(CodeMapping { exec, write })
}

/// Maps the first `len` bytes of `file` for reading.
pub fn map_file(file: &std::fs::File, len: usize) -> std::io::Result<*mut u8> {
    let section = section(Some(file), 0, PAGE_READONLY)?;
    // SAFETY: as in `map_code`.
    checked(unsafe { MapViewOfFile(section.as_raw_handle(), FILE_MAP_READ, 0, 0, len) }.Value)
}

/// # Safety
/// `at` must be a [`map_file`] mapping nothing refers to any more.
pub unsafe fn unmap_file(at: *mut u8, _len: usize) {
    let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: at.cast() };
    // SAFETY: the caller's promise.
    unsafe { UnmapViewOfFile(view) };
}

/// Reserves `len` inaccessible bytes for [`commit`] to fill in.
pub fn reserve(len: usize) -> std::io::Result<*mut u8> {
    // SAFETY: a fresh reservation, placed by the kernel.
    checked(unsafe { VirtualAlloc(null(), len, MEM_RESERVE, PAGE_NOACCESS) })
}

/// # Safety
/// `at` must be a whole [`reserve`] nothing refers to any more.
pub unsafe fn release(at: *mut u8, _len: usize) {
    // SAFETY: the caller's promise.
    unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
}

/// Makes `at..at + len` zeroed, writable memory.
///
/// # Safety
/// The range must lie inside a [`reserve`] the caller owns, on page boundaries, and not
/// have been committed before.
pub unsafe fn commit(at: *mut u8, len: usize) -> std::io::Result<()> {
    // SAFETY: the caller's promise.
    checked(unsafe { VirtualAlloc(at.cast(), len, MEM_COMMIT, PAGE_READWRITE) }).map(|_| ())
}

/// Makes a [`commit`]ted range executable and no longer writable.
///
/// # Safety
/// As for [`commit`], and nothing may write the range afterwards.
pub unsafe fn protect_exec(at: *mut u8, len: usize) -> std::io::Result<()> {
    let mut previous = 0;
    // SAFETY: the caller's promise.
    match unsafe { VirtualProtect(at.cast(), len, PAGE_EXECUTE_READ, &mut previous) } {
        0 => Err(std::io::Error::last_os_error()),
        _ => Ok(()),
    }
}

/// A view cannot replace part of a reservation, so an image's code is always copied.
pub fn map_image_code(_file: &std::fs::File, _view: &View<'_>, _at: *mut u8) -> bool {
    false
}

/// A Cranelift runtime routine, by the name the host's C library exports it under.
pub fn c_library_symbol(name: &std::ffi::CStr) -> Option<usize> {
    // SAFETY: NUL-terminated names; the C runtime is never unloaded.
    unsafe {
        let library = LoadLibraryA(c"ucrtbase.dll".as_ptr().cast());
        GetProcAddress(library, name.as_ptr().cast()).map(|f| f as usize)
    }
}
