//! Executable memory shared by every region the JIT compiles.
//!
//! A JIT module per region gave each one pages of its own: on a 16 KiB page host, a
//! region of a few hundred bytes of code held 32 KiB or more, and a large program
//! lifts hundreds of thousands. Here regions are packed one after another into large
//! chunks, so the code costs its own size.
//!
//! Code is appended to pages other threads are executing, so a chunk can never be
//! made writable as a whole. On Darwin a `MAP_JIT` chunk is writable only on the
//! thread that opens a write window (`pthread_jit_write_protect_np`); elsewhere the
//! chunk is mapped twice, once executable and once writable. Nothing is ever freed:
//! a translation may run for as long as the process does.
//!
//! The double mapping is shared memory, which a `fork` does not copy. A host whose
//! guests fork must hold the arena across it; see [`CodeArena::hold_for_fork`].

use std::sync::{Mutex, MutexGuard};

use super::pages;

/// Address space reserved per chunk; pages cost nothing until they are written.
const CHUNK: usize = 64 << 20;

/// One reservation being filled.
struct Chunk {
    /// Where the code runs.
    exec: *mut u8,
    /// Where it is written: `exec` itself where the platform toggles protection.
    write: *mut u8,
    len: usize,
    used: usize,
}

impl Chunk {
    /// Whether a forked child writes to the same memory as its parent.
    fn is_shared_across_fork(&self) -> bool {
        // Only shared memory can be mapped twice.
        self.exec != self.write
    }
}

// SAFETY: the pointers name mappings that are never unmapped; allocation is serialised
// by the arena's lock and each range is written by the one thread it was handed to.
unsafe impl Send for Chunk {}

/// A bump allocator over chunks, one for code and one for data lifted code writes.
pub struct CodeArena {
    code: Mutex<Option<Chunk>>,
    data: Mutex<Option<Chunk>>,
}

/// A [`CodeArena`]'s locks, held across a `fork`; made by [`CodeArena::hold_for_fork`].
#[must_use]
pub struct ForkHold<'a> {
    code: MutexGuard<'a, Option<Chunk>>,
    data: MutexGuard<'a, Option<Chunk>>,
}

impl ForkHold<'_> {
    /// Lets the arena go, in the parent and in the child alike.
    ///
    /// The child leaves the rest of a shared code chunk to its parent, or each would
    /// write its new code over the other's. Code already there is never rewritten, so
    /// both keep running it.
    pub fn release(self, in_child: bool) {
        let ForkHold { mut code, data } = self;
        if in_child && code.as_ref().is_some_and(Chunk::is_shared_across_fork) {
            *code = None;
        }
        drop((code, data));
    }
}

/// Executable bytes handed out by [`CodeArena::code`], writable through
/// [`CodeArena::write`].
#[derive(Clone, Copy, Debug)]
pub struct CodeSpan {
    pub exec: *mut u8,
    write: *mut u8,
    pub len: usize,
}

impl CodeArena {
    pub const fn new() -> Self {
        Self {
            code: Mutex::new(None),
            data: Mutex::new(None),
        }
    }

    /// The process's arena.
    pub fn global() -> &'static CodeArena {
        static ARENA: CodeArena = CodeArena::new();
        &ARENA
    }

    /// `len` executable bytes aligned to `align`, not yet written.
    pub fn code(&self, len: usize, align: usize) -> std::io::Result<CodeSpan> {
        let (exec, write) = bump(&self.code, len, align, map_code)?;
        Ok(CodeSpan { exec, write, len })
    }

    /// `len` zeroed, writable bytes aligned to `align`.
    pub fn data(&self, len: usize, align: usize) -> std::io::Result<*mut u8> {
        Ok(bump(&self.data, len, align, map_data)?.0)
    }

    /// Takes the arena's locks, for the thread about to `fork`, until both sides
    /// [`release`](ForkHold::release) them.
    ///
    /// Another thread's lock would otherwise stay held in the child for ever. Take it
    /// after any lock held while compiling. A span handed out but not yet written must
    /// not be published in the child.
    pub fn hold_for_fork(&self) -> ForkHold<'_> {
        ForkHold {
            code: self.code.lock().unwrap_or_else(|e| e.into_inner()),
            data: self.data.lock().unwrap_or_else(|e| e.into_inner()),
        }
    }

    /// Writes `span` with `fill`, then makes what was written visible to instruction
    /// fetch on every thread.
    pub fn write<R>(&self, span: CodeSpan, fill: impl FnOnce(&mut [u8]) -> R) -> R {
        let result = {
            let _window = WriteWindow::open();
            // SAFETY: `span` came from this arena, which handed its bytes to one caller.
            let bytes = unsafe { std::slice::from_raw_parts_mut(span.write, span.len) };
            fill(bytes)
        };
        // SAFETY: the range just written, which is mapped executable.
        unsafe {
            wasmtime_internal_jit_icache_coherence::clear_cache(span.exec as *const _, span.len)
                .expect("clearing the instruction cache");
        }
        wasmtime_internal_jit_icache_coherence::pipeline_flush_mt().expect("flushing the pipeline");
        result
    }
}

impl Default for CodeArena {
    fn default() -> Self {
        Self::new()
    }
}

fn bump(
    chunk: &Mutex<Option<Chunk>>,
    len: usize,
    align: usize,
    map: fn(usize) -> std::io::Result<Chunk>,
) -> std::io::Result<(*mut u8, *mut u8)> {
    let mut chunk = chunk.lock().unwrap_or_else(|e| e.into_inner());
    let invalid = || std::io::Error::from(std::io::ErrorKind::InvalidInput);
    if align == 0 {
        return Err(invalid());
    }
    let offset = |c: &Chunk| {
        let base = c.exec as usize;
        base.checked_add(c.used)?.checked_next_multiple_of(align)?.checked_sub(base)
    };
    if !chunk.as_ref().is_some_and(|c| {
        offset(c).and_then(|at| at.checked_add(len)).is_some_and(|end| end <= c.len)
    }) {
        // Allow for leading padding when the mapping itself need not have the requested alignment.
        let page = pages::page_size();
        let padding = if page.is_multiple_of(align) { 0 } else { align - 1 };
        let size = len.checked_add(padding).and_then(|n| n.checked_next_multiple_of(page));
        *chunk = Some(map(CHUNK.max(size.ok_or_else(invalid)?))?);
    }
    let chunk = chunk.as_mut().expect("just mapped");
    let at = offset(chunk).ok_or_else(invalid)?;
    chunk.used = at + len;
    // SAFETY: `at + len` is within the chunk, checked above.
    Ok(unsafe { (chunk.exec.add(at), chunk.write.add(at)) })
}

fn map_data(len: usize) -> std::io::Result<Chunk> {
    let ptr = pages::map_data(len)?;
    Ok(Chunk {
        exec: ptr,
        write: ptr,
        len,
        used: 0,
    })
}

fn map_code(len: usize) -> std::io::Result<Chunk> {
    let pages::CodeMapping { exec, write } = pages::map_code(len)?;
    Ok(Chunk {
        exec,
        write,
        len,
        used: 0,
    })
}

/// Makes `MAP_JIT` memory writable, and not executable, on this thread until dropped.
struct WriteWindow;

impl WriteWindow {
    fn open() -> Self {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        // SAFETY: affects only this thread's view of `MAP_JIT` memory, restored on drop.
        unsafe {
            pthread_jit_write_protect_np(0)
        };
        WriteWindow
    }
}

impl Drop for WriteWindow {
    fn drop(&mut self) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        // SAFETY: as in `open`.
        unsafe {
            pthread_jit_write_protect_np(1)
        };
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_placements_use_the_mapped_address() {
        let mut storage = [0u8; 64];
        let base = storage.as_mut_ptr();
        let skip = if (base as usize).is_multiple_of(16) { 1 } else { 0 };
        let ptr = base.wrapping_add(skip);
        let chunk = Mutex::new(Some(Chunk { exec: ptr, write: ptr, len: 63, used: 0 }));
        let (placed, _) = bump(&chunk, 8, 16, |_| unreachable!()).unwrap();
        assert!((placed as usize).is_multiple_of(16));
        assert!((placed as usize) >= ptr as usize);
    }

    #[test]
    fn code_written_through_the_arena_runs() {
        let arena = CodeArena::new();
        #[cfg(target_arch = "aarch64")]
        let code: &[u8] = &[0x40, 0x05, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6]; // mov w0, #42; ret
        #[cfg(target_arch = "x86_64")]
        let code: &[u8] = &[0xb8, 42, 0, 0, 0, 0xc3]; // mov eax, 42; ret
        #[cfg(target_arch = "riscv64")]
        let code: &[u8] = &[0x13, 0x05, 0xa0, 0x02, 0x67, 0x80, 0x00, 0x00]; // li a0, 42; ret
        for _ in 0..3 {
            let span = arena.code(code.len(), 16).unwrap();
            arena.write(span, |bytes| bytes.copy_from_slice(code));
            // SAFETY: the bytes just written are a complete function of this type.
            let f: extern "C" fn() -> u32 = unsafe { std::mem::transmute(span.exec) };
            assert_eq!(f(), 42);
        }
    }

    #[cfg(unix)]
    #[test]
    fn code_a_forked_child_writes_stays_out_of_its_parent() {
        const LEN: usize = 64;
        const PARENTS: u8 = 0x11;
        const CHILDS: u8 = 0xcc;
        let arena = CodeArena::new();
        let inherited = arena.code(LEN, LEN).unwrap();
        arena.write(inherited, |bytes| bytes.fill(PARENTS));
        // SAFETY: the span is readable, and nothing writes it while it is read.
        let holds = |span: CodeSpan, byte| unsafe {
            std::slice::from_raw_parts(span.exec, LEN).iter().all(|&b| b == byte)
        };

        let held = arena.hold_for_fork();
        // SAFETY: the child uses only this arena, whose locks this thread holds.
        let child = unsafe { libc::fork() };
        held.release(child == 0);
        if child == 0 {
            let wrote = arena.code(LEN, LEN).is_ok_and(|span| {
                arena.write(span, |bytes| bytes.fill(CHILDS));
                holds(span, CHILDS) && holds(inherited, PARENTS)
            });
            // SAFETY: ends the child without the test harness's exit handlers.
            unsafe { libc::_exit(i32::from(!wrote)) };
        }
        assert!(child > 0);
        let mut status = 0;
        // SAFETY: waits for the child just forked.
        assert_eq!(unsafe { libc::waitpid(child, &mut status, 0) }, child);
        assert_eq!(status, 0);
        let next = arena.code(LEN, LEN).unwrap();
        assert_eq!(next.exec as usize, inherited.exec as usize + LEN);
        assert!(holds(next, 0));
    }

    #[test]
    fn allocations_are_packed_and_aligned() {
        let arena = CodeArena::new();
        let a = arena.code(10, 16).unwrap().exec as usize;
        let b = arena.code(10, 16).unwrap().exec as usize;
        assert_eq!(b - a, 16);
        let d = arena.data(64, 32).unwrap() as usize;
        assert_eq!(d % 32, 0);
    }
}
