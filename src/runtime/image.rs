//! Loading an image file: map its code where it can run as it is, and publish its
//! regions one at a time, as they are first needed.
//!
//! Darwin maps a file's pages executable once a code signature covers them, so there
//! the code is mapped straight from the file: clean pages, shared with every process
//! running the same file and never copied. Elsewhere it is mapped too, unless the
//! file system forbids it, in which case it is copied once into anonymous memory.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::backend::CompiledRegion;
use crate::core::SLIDE_ALIGNMENT;
use crate::core::link::{BlockLinkEntry, LinkSite};
use crate::core::srcloc::{GuestCodeMap, GuestCodeRange};
use crate::core::symbol::{HostSymbol, ImportDecision};
use crate::image::file::{GOT_SPAN, Header, PAGE, REGION_SLOTS, SharedEntry, View};
use crate::runtime::{CodeOwner, Translation, pages};

/// What an image's symbols mean in this process.
pub trait SymbolResolver {
    /// The address of `symbol`, or `None` if nothing here provides it.
    fn resolve(&self, symbol: &HostSymbol) -> Option<usize>;
    /// Run-time minus lift-time address of the image's guest code.
    fn guest_slide(&self) -> u64;
}

/// A region published from an image, in run-time addresses.
pub struct LoadedRegion {
    pub translation: Translation,
    /// Host offsets relative to [`Translation::link_target`].
    pub map: GuestCodeMap,
    pub import_decisions: Vec<(u64, ImportDecision)>,
    pub lift_base: u64,
    /// Bytes of code.
    pub code_len: u32,
}

/// The memory an image is mapped into; every translation from it holds this.
struct Mapping {
    file: *mut u8,
    file_len: usize,
    reservation: *mut u8,
    reservation_len: usize,
}

// SAFETY: the mappings are only read, except GOT entries, which are written before the
// code that loads them is published.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl CodeOwner for Mapping {}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the last translation that could run this code is being dropped.
        unsafe {
            pages::unmap_file(self.file, self.file_len);
            if !self.reservation.is_null() {
                pages::release(self.reservation, self.reservation_len);
            }
        }
    }
}

/// An image file mapped for execution.
pub struct MappedImage {
    mapping: Arc<Mapping>,
    header: Header,
    sites: Vec<(u64, ImportDecision)>,
    text: *mut u8,
    bss: *mut u8,
    /// Shared GOT entries that resolved; a region loading any other is refused.
    resolved: Vec<bool>,
    slide: u64,
    /// Kept to map the code once asked to.
    file: std::fs::File,
    /// Whether the code is mapped, and if so whether in place.
    code: Mutex<Option<bool>>,
    ready: AtomicBool,
}

// SAFETY: see `Mapping`; the raw pointers name its memory.
unsafe impl Send for MappedImage {}
unsafe impl Sync for MappedImage {}

fn os_error(what: &str) -> impl Fn(std::io::Error) -> crate::MicroliftError {
    move |e| crate::MicroliftError::CraneliftError(format!("{what}: {e}"))
}

/// Zeroed, writable memory at `at`, which lies inside a reservation this module owns.
fn commit(at: *mut u8, len: usize) -> crate::Result<()> {
    // SAFETY: every caller passes a page-aligned part of its own reservation.
    unsafe { pages::commit(at, len) }.map_err(os_error("mapping an image"))
}

fn page_round(len: u64) -> usize {
    len.next_multiple_of(PAGE) as usize
}

impl MappedImage {
    /// Maps `file` for reading and reserves the space its code, GOT and cells go in.
    /// Its GOT is empty until [`bind`](Self::bind), and its code unmapped until
    /// [`map_code`](Self::map_code).
    pub fn open(file: &std::fs::File) -> crate::Result<Self> {
        let file_len = file
            .metadata()
            .map_err(|e| crate::MicroliftError::CraneliftError(e.to_string()))?
            .len() as usize;
        let bytes =
            pages::map_file(file, file_len.max(1)).map_err(os_error("mapping an image"))?;
        // Owned from here, so an error below unmaps what was mapped.
        let mut mapping = Mapping {
            file: bytes,
            file_len: file_len.max(1),
            reservation: std::ptr::null_mut(),
            reservation_len: 0,
        };
        // SAFETY: the mapping above is `file_len` bytes and lives as long as `mapping`.
        let view = View::parse(unsafe { std::slice::from_raw_parts(bytes, file_len) })?;
        let header = *view.header();
        let text_len = page_round(header.text_len);
        let bss_len = page_round(header.bss_len);
        let reservation_len = GOT_SPAN as usize + text_len + bss_len;
        mapping.reservation =
            pages::reserve(reservation_len).map_err(os_error("reserving an image"))?;
        mapping.reservation_len = reservation_len;
        let base = mapping.reservation;
        // SAFETY: every offset below is within the reservation just made.
        let text = unsafe { base.add(GOT_SPAN as usize) };
        let shared_len = page_round(header.shared_count * 8);
        let own_len = page_round(header.region_count * REGION_SLOTS);
        if shared_len > 0 {
            commit(base, shared_len)?;
        }
        if own_len > 0 {
            // SAFETY: within the reservation, below the code.
            let own = unsafe { text.sub(own_len) };
            commit(own, own_len)?;
        }
        // SAFETY: within the reservation, after the code.
        let bss = unsafe { text.add(text_len) };
        if bss_len > 0 {
            commit(bss, bss_len)?;
        }
        let sites = view.sites()?;
        Ok(MappedImage {
            mapping: Arc::new(mapping),
            header,
            sites,
            text,
            bss,
            resolved: Vec::new(),
            slide: 0,
            file: file
                .try_clone()
                .map_err(|e| crate::MicroliftError::CraneliftError(e.to_string()))?,
            code: Mutex::new(None),
            ready: AtomicBool::new(header.text_len == 0),
        })
    }

    /// Maps the code, executable, where the GOT expects it; returns whether it runs
    /// from the file's own pages rather than a copy. Until this is done no region can
    /// be published.
    ///
    /// Not part of [`open`](Self::open) because it can be slow: the first time a
    /// file's pages are made executable, Darwin validates the whole file, about a
    /// second for every 200 MiB. The validation stays with the file, so a process that
    /// maps it later, or a mapping made after it, costs nothing.
    pub fn map_code(&self) -> crate::Result<bool> {
        let mut code = self.code.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(in_place) = *code {
            return Ok(in_place);
        }
        let text_len = page_round(self.header.text_len);
        let view = self.view();
        let in_place = text_len > 0 && pages::map_image_code(&self.file, &view, self.text);
        if !in_place && text_len > 0 {
            commit(self.text, text_len)?;
            // SAFETY: the anonymous pages just mapped hold `text_len` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(view.text().as_ptr(), self.text, view.text().len())
            };
            // SAFETY: as above; nothing writes it again.
            unsafe { pages::protect_exec(self.text, text_len) }
                .map_err(os_error("protecting an image's code"))?;
            // SAFETY: the range just written.
            unsafe {
                wasmtime_internal_jit_icache_coherence::clear_cache(
                    self.text as *const _,
                    text_len,
                )
                .expect("clearing the instruction cache");
            }
        }
        *code = Some(in_place);
        self.ready.store(true, Ordering::Release);
        Ok(in_place)
    }

    /// Whether [`map_code`](Self::map_code) has been done.
    pub fn code_mapped(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    fn view(&self) -> View<'_> {
        // SAFETY: the file mapping lives as long as `self.mapping`.
        let bytes = unsafe { std::slice::from_raw_parts(self.mapping.file, self.mapping.file_len) };
        View::with_header(bytes, self.header)
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    /// What the embedder stored beside the code.
    pub fn user(&self) -> &[u8] {
        let range = self.header.user;
        // SAFETY: `View::parse` checked the section lies inside the file mapping.
        unsafe {
            std::slice::from_raw_parts(
                self.mapping.file.add(range.offset as usize),
                range.len as usize,
            )
        }
    }

    /// Whether the code runs from the file's own pages rather than a copy; `false`
    /// until it is mapped.
    pub fn in_place(&self) -> bool {
        self.code
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .unwrap_or(false)
    }

    /// Every import site a region consulted, unslid.
    pub fn sites(&self) -> &[(u64, ImportDecision)] {
        &self.sites
    }

    pub fn region_count(&self) -> u32 {
        self.header.region_count as u32
    }

    /// Fills the shared GOT entries. A symbol `resolver` does not know only refuses
    /// the regions that load it.
    pub fn bind(&mut self, resolver: &dyn SymbolResolver) -> crate::Result<()> {
        self.slide = resolver.guest_slide();
        if !self.slide.is_multiple_of(SLIDE_ALIGNMENT) {
            return Err(crate::MicroliftError::CraneliftError(format!(
                "the guest slide {:#x} is not whole pages",
                self.slide
            )));
        }
        let shared = self.view().shared()?;
        let got = self.mapping.reservation.cast::<u64>();
        self.resolved = Vec::with_capacity(shared.len());
        for (slot, entry) in shared.iter().enumerate() {
            let value = match entry {
                SharedEntry::GuestAddress(va) => Some(self.slide.wrapping_add(*va)),
                SharedEntry::Text(offset) => Some(self.text as u64 + offset),
                SharedEntry::Host(symbol) => resolver.resolve(symbol).map(|a| a as u64),
            };
            self.resolved.push(value.is_some());
            // SAFETY: slot `slot` lies in the shared entries mapped by `open`.
            unsafe { got.add(slot).write(value.unwrap_or(0)) };
        }
        Ok(())
    }

    /// The first region that can be entered at `pc`, a run-time address.
    pub fn lookup(&self, pc: u64) -> Option<u32> {
        self.view().lookup(pc.wrapping_sub(self.slide))
    }

    /// Region `index`, in run-time addresses, with its own GOT entries filled, or
    /// `Ok(None)` if it loads a shared entry this process could not resolve.
    pub fn region(&self, index: u32) -> crate::Result<Option<LoadedRegion>> {
        if !self.code_mapped() {
            return Err(crate::MicroliftError::CraneliftError(
                "an image's region was asked for before its code was mapped".into(),
            ));
        }
        let view = self.view();
        let record = view.record(index)?;
        let (meta, shared) = view.meta(&record, &self.sites)?;
        if shared
            .iter()
            .any(|&slot| !self.resolved.get(slot as usize).copied().unwrap_or(false))
        {
            return Ok(None);
        }
        // SAFETY: `View::record` checked the code and cells lie inside the image.
        let (code, cells) = unsafe {
            let code = self.text.add(record.code as usize);
            let cells = record.cells.map_or(std::ptr::null_mut(), |at| {
                self.bss.add(at as usize).cast::<BlockLinkEntry>()
            });
            (code, cells)
        };
        let own = self.text as u64 - REGION_SLOTS * (u64::from(index) + 1);
        // SAFETY: the region's own entries, mapped by `open`; the code loading them is
        // not published until after this returns.
        unsafe {
            (own as *mut u64).write(cells as u64);
            ((own + 8) as *mut u64).write(code as u64 + u64::from(record.link_target));
        }

        let slide = self.slide;
        let slid = |va: u64| va.wrapping_add(slide);
        let map = GuestCodeMap::from_ranges(
            meta.map
                .ranges()
                .iter()
                .map(|r| GuestCodeRange {
                    guest_va: slid(r.guest_va),
                    ..*r
                })
                .collect(),
        )
        .with_faults(meta.map.faults().slid(slide));
        // SAFETY: `View::record` and `View::meta` checked the offsets are inside the region's code.
        let region = unsafe {
            CompiledRegion {
                entry: code.add(record.entry as usize),
                link_target: code.add(record.link_target as usize),
                link_cells: cells,
                direct_entries: meta
                    .direct_entries
                    .iter()
                    .map(|&at| code.add(at as usize).cast_const())
                    .collect(),
                parts: Vec::new(),
            }
        };
        let owner: Arc<dyn CodeOwner> = Arc::clone(&self.mapping) as Arc<dyn CodeOwner>;
        let translation = Translation::from_owned(
            region,
            slid(meta.lift_base),
            meta.resume_points.iter().map(|&pc| slid(pc)).collect(),
            meta.covered,
            meta.data_dependencies,
            meta.link_sites
                .iter()
                .map(|site| LinkSite {
                    target: slid(site.target),
                    kind: site.kind,
                })
                .collect(),
            owner,
        );
        Ok(Some(LoadedRegion {
            translation,
            map,
            import_decisions: meta
                .import_decisions
                .into_iter()
                .map(|(va, decision)| (slid(va), decision))
                .collect(),
            lift_base: slid(meta.lift_base),
            code_len: record.code_len,
        }))
    }
}
