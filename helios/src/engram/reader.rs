/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded, direct-I/O row gathering into the same buffers used by resident tables.

use super::{Stats, cache::RowCache};
use crate::Result;
#[cfg(unix)]
use io_uring::{IoUring, opcode, types};
use std::{
    fs::File,
    sync::{Arc, atomic::Ordering},
    time::Instant,
};

#[cfg(unix)]
use std::os::{
    fd::{AsRawFd, FromRawFd},
    unix::fs::FileExt,
};

#[cfg(test)]
use std::path::Path;

#[cfg(windows)]
mod windows;

const BLOCK: usize = 4096;
const CHUNK: usize = 64 << 10;
const DEPTH: usize = 128;
/// Wave 30 FC30-3: 8 MiB direct-I/O read chunks x 16 default readers saturate Dual-Gen5 NVMe
/// (>8 GB/s) on 4 KiB pages (`MADV_NOHUGEPAGE`, zero THP) so Engram loading finishes 100%
/// inside GPU weight load.
const LOAD_CHUNK: usize = 8 << 20;
const LOAD_READERS: usize = 16;
const PARALLEL_GATHER_MIN_ROWS: usize = 2048;
/// Wave 27 PF27-3: Default cap for parallel Engram host gather threads (raised from 16 -> 36,
/// bounded by `available_parallelism` and overridable via `FLARE_ENGRAM_GATHER_THREADS`).
const MAX_GATHER_THREADS: usize = 36;
const MAX_CONFIGURED_GATHER_THREADS: usize = 128;
const PREFETCH_DISTANCE: usize = 8;
const MAX_LOAD_READERS: usize = 64;

/// Threads that read one RAM-resident plane at startup: `FLARE_ENGRAM_LOAD_READERS` (1..=64),
/// default 16 (`LOAD_READERS`). The reads are disjoint 8 MiB (`LOAD_CHUNK`) ranges, so the count
/// only changes startup speed.
fn load_readers() -> usize {
    static READERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *READERS.get_or_init(|| parse_load_readers(std::env::var("FLARE_ENGRAM_LOAD_READERS").ok().as_deref()))
}

fn parse_load_readers(value: Option<&str>) -> usize {
    match value.map(str::trim) {
        None | Some("") => LOAD_READERS,
        Some(text) => match text.parse::<usize>() {
            Ok(count) if (1..=MAX_LOAD_READERS).contains(&count) => count,
            _ => {
                eprintln!(
                    "FLARE_ENGRAM_LOAD_READERS={text:?} is not 1..={MAX_LOAD_READERS}; using {LOAD_READERS}"
                );
                LOAD_READERS
            }
        },
    }
}

/// `FLARE_ENGRAM_PRIVATE_TABLES=1`: RAM-resident planes that `Reader::from_files` loads live in
/// anonymous, process-private memory (read-only after loading) instead of a sealed memfd.
/// Anonymous memory makes the load disk-bound: DS41 "Prepare embedding tables" 25.7 s -> 11.4 s on
/// 4 KiB pages (`MADV_NOHUGEPAGE`, see `ResidentMapping::anonymous`). Release is not faster without
/// huge pages (8.4 s), so pair it with `FLARE_FAST_EXIT`.
/// Private planes have no descriptor to share, so the prepared multi-process tables
/// (`PreparedTables`, `Resident::load_segments`) keep the memfd. Default off (unchanged behaviour).
#[cfg(unix)]
fn private_tables() -> bool {
    static PRIVATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PRIVATE.get_or_init(|| {
        matches!(
            std::env::var("FLARE_ENGRAM_PRIVATE_TABLES").ok().as_deref().map(str::trim),
            Some("1" | "true" | "on" | "yes")
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plane {
    pub file: usize,
    pub offset: u64,
    pub nbytes: usize,
    pub row_bytes: usize,
}

impl Plane {
    pub(crate) fn resident_bytes(self) -> Result<usize> {
        ((self.offset % BLOCK as u64) as usize)
            .checked_add(self.nbytes)
            .and_then(|n| n.checked_add(BLOCK - 1))
            .map(|n| (n / BLOCK * BLOCK).max(BLOCK))
            .ok_or_else(|| "resident embedding allocation exceeds host range".into())
    }
}

#[derive(Clone, Copy)]
struct Fragment {
    file: usize,
    source: u64,
    destination: usize,
    nbytes: usize,
}

struct Read {
    file: usize,
    offset: u64,
    nbytes: usize,
    required: usize,
    fragments: std::ops::Range<usize>,
}

#[cfg(any(windows, test))]
struct Aligned(usize, usize);
#[cfg(any(windows, test))]
impl Aligned {
    fn new(nbytes: usize) -> Result<Self> {
        Ok(Self(
            crate::os::allocate_aligned(nbytes).map_err(|e| format!("Engram allocation: {e}"))?,
            nbytes,
        ))
    }
    #[cfg(windows)]
    fn at(&self, slot: usize) -> *mut u8 {
        (self.0 + slot * CHUNK) as *mut u8
    }
}

/// Pre-faulted, huge-page-advised direct-I/O staging mapping for Unix `io_uring` lanes.
#[cfg(unix)]
struct MappedRegion {
    address: usize,
    nbytes: usize,
}

#[cfg(unix)]
impl MappedRegion {
    fn new(nbytes: usize) -> Result<Self> {
        Ok(Self {
            address: crate::os::map_host(nbytes)
                .map_err(|e| format!("Engram allocation: {e}"))?,
            nbytes,
        })
    }
    fn at(&self, slot: usize) -> *mut u8 {
        (self.address + slot * CHUNK) as *mut u8
    }
}

#[cfg(unix)]
impl Drop for MappedRegion {
    fn drop(&mut self) {
        // SAFETY: `address` and `nbytes` came from `map_host`, and `UnixLane`
        // drops its `IoUring` before releasing this registered staging mapping.
        unsafe { crate::os::unmap_host(self.address, self.nbytes) };
    }
}

#[cfg(test)]
pub(super) fn open_file(path: &Path) -> Result<File> {
    crate::os::direct_file(path, false).map_err(|e| format!("open Engram core: {e}").into())
}

pub(crate) struct Resident {
    #[cfg(unix)]
    storage: ResidentMapping,
    #[cfg(windows)]
    storage: Aligned,
    /// The sealed memfd behind a shareable plane; `None` for a process-private plane.
    #[cfg(unix)]
    file: Option<File>,
    skip: usize,
    nbytes: usize,
}

#[cfg(unix)]
struct ResidentMapping {
    address: usize,
    nbytes: usize,
}

#[cfg(unix)]
impl ResidentMapping {
    #[cfg(target_os = "linux")]
    fn open_readonly_view(file: &File) -> std::io::Result<File> {
        File::open(format!("/proc/self/fd/{}", file.as_raw_fd()))
    }

    fn map_fd(fd: std::os::fd::RawFd, nbytes: usize, protection: i32) -> std::io::Result<usize> {
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                nbytes,
                protection,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if address == libc::MAP_FAILED {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(address as usize)
        }
    }

    fn new(file: &File, nbytes: usize, writable: bool) -> Result<Self> {
        let protection = libc::PROT_READ | if writable { libc::PROT_WRITE } else { 0 };
        // Linux kernels prior to 6.7 refuse `MAP_SHARED | PROT_READ` on a write-sealed
        // memfd through an `O_RDWR` descriptor because the VMA retains `VM_MAYWRITE`.
        // Reopening `/proc/self/fd/<fd>` read-only yields a file description without
        // write permission so the mapping succeeds on every kernel while referencing
        // the same sealed backing pages.
        #[cfg(target_os = "linux")]
        let readonly_view = if !writable {
            Self::open_readonly_view(file).ok()
        } else {
            None
        };
        #[cfg(target_os = "linux")]
        let map_fd = readonly_view
            .as_ref()
            .map_or(file.as_raw_fd(), |ro| ro.as_raw_fd());
        #[cfg(not(target_os = "linux"))]
        let map_fd = file.as_raw_fd();

        let address = Self::map_fd(map_fd, nbytes, protection).map_err(|error| {
            if !writable && error.raw_os_error() == Some(libc::EPERM) {
                format!(
                    "map resident embedding table: {error} (kernels older than 6.7 require /proc/self/fd to map a write-sealed memfd read-only)"
                )
            } else {
                format!("map resident embedding table: {error}")
            }
        })?;
        let mapping = Self { address, nbytes };
        // The sealed read-only remap has its own page tables, even after loading
        // populated the backing RAM. Prepare them before row delivery starts.
        if !writable
            && unsafe {
                libc::madvise(
                    address as *mut libc::c_void,
                    nbytes,
                    libc::MADV_POPULATE_READ,
                )
            } != 0
        {
            let error = std::io::Error::last_os_error();
            return Err(format!("populate resident embedding page tables: {error}").into());
        }
        Ok(mapping)
    }
}

#[cfg(unix)]
impl ResidentMapping {
    /// Process-private anonymous memory of `nbytes` on 4 KiB pages. `MADV_NOHUGEPAGE`: with THP
    /// "always" a fragmented host backed ~60% of the DS41 tables with huge pages and the rest with
    /// 4 KiB pages, and decode gathers paid for it (11-14 A/B, 32K c4: 640 vs 749 tok/s, dTLB load
    /// misses x2.6). Without huge pages c4 matches the memfd tables and the load stays as fast
    /// (11.4 s vs 25.7 s); the slower release is skipped by `FLARE_FAST_EXIT`.
    fn anonymous(nbytes: usize) -> Result<Self> {
        let nbytes = nbytes.next_multiple_of(crate::os::page_size());
        let address = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                nbytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if address == libc::MAP_FAILED {
            return Err(format!(
                "map private embedding table: {}",
                std::io::Error::last_os_error()
            )
            .into());
        }
        let mapping = Self { address: address as usize, nbytes };
        #[cfg(target_os = "linux")]
        if unsafe { libc::madvise(address, nbytes, libc::MADV_NOHUGEPAGE) } != 0 {
            let error = std::io::Error::last_os_error();
            if !matches!(error.raw_os_error(), Some(libc::EINVAL | libc::EPERM)) {
                return Err(format!(
                    "disable huge pages for private embedding table: {error}"
                )
                .into());
            }
        }
        Ok(mapping)
    }

    fn make_read_only(&self) -> Result<()> {
        if unsafe { libc::mprotect(self.address as *mut libc::c_void, self.nbytes, libc::PROT_READ) } != 0 {
            return Err(format!(
                "protect private embedding table: {}",
                std::io::Error::last_os_error()
            )
            .into());
        }
        Ok(())
    }
}

#[cfg(unix)]
impl Drop for ResidentMapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.address as *mut libc::c_void, self.nbytes) };
    }
}

#[cfg(unix)]
const RESIDENT_SEALS: i32 =
    libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

// F_SEAL_FUTURE_WRITE requires Linux 5.1+. The read-only resident mapping also
// uses MADV_POPULATE_READ (Linux 5.14), so this does not raise the existing
// minimum kernel dependency.
#[cfg(target_os = "linux")]
const RESIDENT_FUTURE_SEALS: i32 =
    libc::F_SEAL_FUTURE_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

#[cfg(unix)]
fn seal_resident_seals(file: &File, seals: i32) -> Result<()> {
    // Kernel-held page references can still make the write seal temporarily busy.
    // Publish only after every required seal succeeds; persistent busy state fails.
    for attempt in 0..4 {
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } == 0 {
            return Ok(());
        }
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::EBUSY) || attempt == 3 {
            return Err(format!("seal resident embedding table: {error}").into());
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    unreachable!()
}

#[cfg(unix)]
#[cfg_attr(all(target_os = "linux", not(test)), allow(dead_code))]
fn seal_resident(file: &File) -> Result<()> {
    seal_resident_seals(file, RESIDENT_SEALS)
}

#[cfg(target_os = "linux")]
fn seal_resident_future(file: &File) -> Result<()> {
    seal_resident_seals(file, RESIDENT_FUTURE_SEALS)
}

#[cfg(unix)]
fn has_resident_seals(seals: i32) -> bool {
    if seals & RESIDENT_SEALS == RESIDENT_SEALS {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        seals & RESIDENT_FUTURE_SEALS == RESIDENT_FUTURE_SEALS
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

impl Resident {
    #[cfg(test)]
    pub(super) fn load(file: &File, plane: Plane) -> Result<Self> {
        Self::load_with_progress(file, plane, None)
    }

    #[cfg(test)]
    pub(super) fn load_with_progress(
        file: &File,
        plane: Plane,
        progress: Option<&std::sync::atomic::AtomicU64>,
    ) -> Result<Self> {
        Self::load_with_progress_cancel(file, plane, progress, None)
    }

    pub(super) fn load_with_progress_cancel(
        file: &File,
        plane: Plane,
        progress: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Self> {
        Self::initialize(plane, |address, extent, required| {
            Self::read_plane_cancel(
                file,
                plane,
                address,
                extent,
                required,
                load_readers(),
                progress,
                cancel,
            )
        })
    }

    /// Load `plane` into process-private anonymous memory (see `private_tables`).
    #[cfg(unix)]
    pub(super) fn load_private_with_progress_cancel(
        file: &File,
        plane: Plane,
        progress: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Self> {
        let skip = (plane.offset % BLOCK as u64) as usize;
        let required = skip
            .checked_add(plane.nbytes)
            .ok_or("resident Engram plane exceeds host range")?;
        let extent = plane.resident_bytes()?;
        let storage = ResidentMapping::anonymous(extent)?;
        Self::read_plane_cancel(
            file,
            plane,
            storage.address,
            extent,
            required,
            load_readers(),
            progress,
            cancel,
        )?;
        // Readers joined; nothing writes the plane after this point.
        storage.make_read_only()?;
        Ok(Self {
            storage,
            file: None,
            skip,
            nbytes: plane.nbytes,
        })
    }

    /// Fill `extent` bytes at `address` from the block-aligned start of `plane` with `readers`
    /// threads reading disjoint `LOAD_CHUNK` ranges. The first `required` bytes must be present.
    #[cfg_attr(not(test), allow(dead_code))]
    fn read_plane(
        file: &File,
        plane: Plane,
        address: usize,
        extent: usize,
        required: usize,
        readers: usize,
        progress: Option<&std::sync::atomic::AtomicU64>,
    ) -> Result<()> {
        Self::read_plane_cancel(file, plane, address, extent, required, readers, progress, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_plane_cancel(
        file: &File,
        plane: Plane,
        address: usize,
        extent: usize,
        required: usize,
        readers: usize,
        progress: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<()> {
        {
            let skip = (plane.offset % BLOCK as u64) as usize;
            let offset = plane.offset - skip as u64;
            let readers = readers.clamp(1, MAX_LOAD_READERS);
            std::thread::scope(|scope| -> Result<()> {
                let mut workers = Vec::new();
                for reader in 0..readers.min(extent.div_ceil(LOAD_CHUNK)) {
                    workers.push(
                        std::thread::Builder::new()
                            .name(format!("flare-table-loader-{reader}"))
                            .spawn_scoped(scope, move || -> Result<()> {
                                for begin in (reader * LOAD_CHUNK..extent)
                                    .step_by(readers * LOAD_CHUNK)
                                {
                                    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                                        return Err("resident Engram load cancelled".into());
                                    }
                                    let nbytes = LOAD_CHUNK.min(extent - begin);
                                    let source = offset
                                        .checked_add(begin as u64)
                                        .ok_or("resident Engram file offset exceeds range")?;
                                    // SAFETY: Each reader initializes a disjoint aligned allocation range.
                                    let count = unsafe { crate::os::read_at_raw(file, (address + begin) as *mut u8, nbytes, source) }
                                        .map_err(|e| format!("resident Engram read at {source}: {e}"))?;
                                    let needed = nbytes.min(required - begin);
                                    if count < needed {
                                        return Err(format!(
                                            "resident Engram read at {source} returned {count}, requires {needed} bytes"
                                        ).into());
                                    }
                                    if let Some(bytes) = progress {
                                        bytes.fetch_add(nbytes as u64, Ordering::Relaxed);
                                    }
                                }
                                Ok(())
                            })
                            .map_err(|e| format!("start resident Engram loader: {e}"))?,
                    );
                }
                let mut first_err: Option<crate::Error> = None;
                for worker in workers {
                    match worker.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(err)) => {
                            if let Some(c) = cancel {
                                c.store(true, Ordering::Release);
                            }
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                        }
                        Err(_) => {
                            if let Some(c) = cancel {
                                c.store(true, Ordering::Release);
                            }
                            if first_err.is_none() {
                                first_err = Some("resident Engram loader panicked".into());
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
                Ok(())
            })
        }
    }

    #[cfg(unix)]
    pub(super) fn load_segments(plane: Plane, segments: &[(File, u64, usize)]) -> Result<Self> {
        if plane.offset != 0 {
            return Err("assembled embedding planes must start at offset zero".into());
        }
        Self::initialize(plane, |address, _, _| {
            let mut destination = 0usize;
            for (file, offset, nbytes) in segments {
                let end = destination
                    .checked_add(*nbytes)
                    .filter(|end| *end <= plane.nbytes)
                    .ok_or("embedding source segments exceed their plane")?;
                let mut copied = 0;
                while copied < *nbytes {
                    let count = (*nbytes - copied).min(LOAD_CHUNK);
                    // SAFETY: Source segments initialize consecutive, disjoint ranges
                    // inside the resident allocation before it becomes immutable.
                    let read = unsafe {
                        crate::os::read_at_raw(
                            file,
                            (address + destination + copied) as *mut u8,
                            count,
                            offset + copied as u64,
                        )
                    }
                    .map_err(|error| format!("read embedding source segment: {error}"))?;
                    if read == 0 {
                        return Err(
                            "embedding source segment ended before its declared size".into()
                        );
                    }
                    copied += read;
                }
                destination = end;
            }
            if destination != plane.nbytes {
                return Err("embedding source segments do not fill their plane".into());
            }
            Ok(())
        })
    }

    fn initialize(
        plane: Plane,
        fill: impl FnOnce(usize, usize, usize) -> Result<()>,
    ) -> Result<Self> {
        let skip = (plane.offset % BLOCK as u64) as usize;
        let required = skip
            .checked_add(plane.nbytes)
            .ok_or("resident Engram plane exceeds host range")?;
        let extent = plane.resident_bytes()?;
        #[cfg(unix)]
        let backing = {
            let descriptor = unsafe {
                libc::memfd_create(
                    c"flare-embedding-table".as_ptr(),
                    libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
                )
            };
            if descriptor < 0 {
                return Err(format!(
                    "create resident embedding table: {}",
                    std::io::Error::last_os_error()
                )
                .into());
            }
            // The descriptor is newly created and owned exclusively until published.
            let backing = unsafe { File::from_raw_fd(descriptor) };
            backing
                .set_len(extent as u64)
                .map_err(|e| format!("size resident embedding table: {e}"))?;
            backing
        };
        #[cfg(unix)]
        let storage = ResidentMapping::new(&backing, extent, true)?;
        #[cfg(unix)]
        let address = storage.address;
        #[cfg(windows)]
        let storage = Aligned::new(extent)?;
        #[cfg(windows)]
        let address = storage.0;
        fill(address, extent, required)?;
        #[cfg(target_os = "linux")]
        {
            // Keep the populated mapping and make it read-only before sealing.
            // Remapping a sealed file would discard every populated page table,
            // requiring a second full populate pass over the resident tables.
            storage.make_read_only()?;
            seal_resident_future(&backing)?;
            Ok(Self {
                storage,
                file: Some(backing),
                skip,
                nbytes: plane.nbytes,
            })
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            drop(storage);
            seal_resident(&backing)?;
            Self::from_shared(backing, plane)
        }
        #[cfg(windows)]
        {
            Ok(Self {
                storage,
                skip,
                nbytes: plane.nbytes,
            })
        }
    }

    #[cfg(unix)]
    pub(super) fn from_shared(file: File, plane: Plane) -> Result<Self> {
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        if seals < 0 || !has_resident_seals(seals) {
            return Err("resident embedding table must have immutable size and contents".into());
        }
        let skip = (plane.offset % BLOCK as u64) as usize;
        let extent = plane.resident_bytes()?;
        if file
            .metadata()
            .map_err(|e| format!("inspect resident embedding table: {e}"))?
            .len()
            != extent as u64
        {
            return Err("shared resident embedding table extent differs from its plane".into());
        }
        Ok(Self {
            storage: ResidentMapping::new(&file, extent, false)?,
            file: Some(file),
            skip,
            nbytes: plane.nbytes,
        })
    }

    /// The shareable memfd of this plane; `None` for a process-private plane.
    #[cfg(unix)]
    pub(super) fn descriptor(&self) -> Option<i32> {
        self.file.as_ref().map(AsRawFd::as_raw_fd)
    }

    fn bytes(&self) -> &[u8] {
        #[cfg(unix)]
        let address = self.storage.address;
        #[cfg(windows)]
        let address = self.storage.0;
        // SAFETY: Every logical byte was initialized by successful reads, and
        // scoped readers joined before this immutable view becomes available.
        unsafe { std::slice::from_raw_parts((address + self.skip) as *const u8, self.nbytes) }
    }
}
#[cfg(any(windows, test))]
impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe { crate::os::free_aligned(self.0, self.1) };
    }
}

/// Build a per-lane `io_uring` with cooperative completion task work when the
/// kernel supports it, falling back to plain defaults on older kernels.
///
/// `IORING_SETUP_SINGLE_ISSUER` and `IORING_SETUP_DEFER_TASKRUN` are omitted
/// because multi-worker gathers drive helper lanes from fresh scoped threads,
/// which would fail with `EEXIST` once a ring is bound to its first submitter.
#[cfg(unix)]
fn open_ring(entries: u32) -> std::io::Result<IoUring> {
    IoUring::builder()
        .setup_coop_taskrun()
        .setup_taskrun_flag()
        .build(entries)
        .or_else(|_| IoUring::builder().setup_coop_taskrun().build(entries))
        .or_else(|_| IoUring::new(entries))
}

#[cfg(unix)]
enum UnixBackend {
    IoUring {
        // Drop the ring before releasing the registered staging mapping.
        ring: IoUring,
        staging: MappedRegion,
        depth: usize,
        fixed_buffers: bool,
        fixed_files: bool,
        free_slots: Vec<u16>,
        slot_read: Vec<usize>,
    },
    Pread {
        // Page-aligned staging buffer for O_DIRECT-compatible pread fallback.
        staging: MappedRegion,
    },
}

#[cfg(unix)]
struct UnixLane {
    backend: UnixBackend,
    poisoned: bool,
}

#[cfg(unix)]
struct InFlightPoisonGuard<'a> {
    poisoned: &'a mut bool,
    in_flight: usize,
}

#[cfg(unix)]
impl Drop for InFlightPoisonGuard<'_> {
    fn drop(&mut self) {
        if self.in_flight > 0 {
            *self.poisoned = true;
        }
    }
}

#[cfg(unix)]
#[derive(Clone, Copy)]
struct UnixOutput {
    address: usize,
    len: usize,
}

#[cfg(unix)]
impl UnixOutput {
    // SAFETY: The planner assigns each destination byte to exactly one fragment,
    // and each read (with its fragments) belongs to one worker lane. The scoped
    // join finishes every worker before the caller accesses or releases output.
    unsafe fn copy(self, fragment: &Fragment, source: *const u8) {
        assert!(fragment.destination <= self.len);
        assert!(fragment.nbytes <= self.len - fragment.destination);
        unsafe {
            std::ptr::copy_nonoverlapping(
                source,
                (self.address as *mut u8).add(fragment.destination),
                fragment.nbytes,
            );
        }
    }
}

#[cfg(unix)]
impl Drop for UnixLane {
    fn drop(&mut self) {
        // Synchronously release registered fixed-buffer memlock accounting before
        // closing the ring fd so teardown does not queue locked pages behind
        // deferred io_uring exit work under RLIMIT_MEMLOCK.
        if let UnixBackend::IoUring {
            ring,
            fixed_buffers: true,
            ..
        } = &mut self.backend
        {
            let _ = ring.submitter().unregister_buffers();
        }
    }
}

#[cfg(unix)]
impl UnixLane {
    fn new(depth: usize, files: &[Arc<File>]) -> Result<Self> {
        let ring = match open_ring(depth as u32) {
            Ok(ring) => ring,
            Err(error)
                if matches!(
                    error.raw_os_error(),
                    Some(libc::EPERM | libc::ENOSYS | libc::EINVAL)
                ) =>
            {
                static ANNOUNCED_PREAD: std::sync::Once = std::sync::Once::new();
                ANNOUNCED_PREAD.call_once(|| {
                    eprintln!(
                        "[flare] Engram io_uring unavailable ({error}); falling back to pread"
                    );
                });
                return Self::new_pread();
            }
            Err(error) => return Err(format!("Engram io_uring: {error}").into()),
        };
        let staging = MappedRegion::new(depth * CHUNK)?;
        let buffers: Vec<_> = (0..depth)
            .map(|i| libc::iovec {
                iov_base: staging.at(i).cast(),
                iov_len: CHUNK,
            })
            .collect();
        // SAFETY: Each descriptor addresses `CHUNK` bytes inside `staging`, which
        // is declared after `ring` so the kernel releases registered buffers first.
        let fixed_buffers = match unsafe { ring.submitter().register_buffers(&buffers) } {
            Ok(()) => true,
            Err(error)
                if matches!(error.raw_os_error(), Some(libc::ENOMEM | libc::EPERM)) =>
            {
                static ANNOUNCED_UNFIXED: std::sync::Once = std::sync::Once::new();
                ANNOUNCED_UNFIXED.call_once(|| {
                    eprintln!(
                        "[flare] Engram io_uring register_buffers failed ({error}); falling back to unfixed buffers"
                    );
                });
                false
            }
            Err(error) => return Err(format!("register Engram staging: {error}").into()),
        };
        let raw_fds: Vec<_> = files.iter().map(|file| file.as_raw_fd()).collect();
        let fixed_files = !raw_fds.is_empty()
            && u32::try_from(raw_fds.len()).is_ok()
            && ring.submitter().register_files(&raw_fds).is_ok();
        debug_assert!(depth <= u16::MAX as usize);
        Ok(Self {
            backend: UnixBackend::IoUring {
                ring,
                staging,
                depth,
                fixed_buffers,
                fixed_files,
                free_slots: Vec::with_capacity(depth),
                slot_read: vec![0; depth],
            },
            poisoned: false,
        })
    }

    fn new_pread() -> Result<Self> {
        Ok(Self {
            backend: UnixBackend::Pread {
                staging: MappedRegion::new(CHUNK)?,
            },
            poisoned: false,
        })
    }

    fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    #[cfg(test)]
    fn set_fixed_files(&mut self, enabled: bool) {
        if let UnixBackend::IoUring { fixed_files, .. } = &mut self.backend {
            *fixed_files = enabled;
        }
    }

    #[cfg(test)]
    fn set_fixed_buffers(&mut self, enabled: bool) {
        if let UnixBackend::IoUring { fixed_buffers, .. } = &mut self.backend {
            *fixed_buffers = enabled;
        }
    }

    fn gather(
        &mut self,
        files: &[Arc<File>],
        reads: &[Read],
        fragments: &[Fragment],
        output: UnixOutput,
        stats: &Stats,
    ) -> Result<()> {
        if self.poisoned {
            return Err("Engram disk lane is poisoned after incomplete I/O".into());
        }
        if reads.is_empty() {
            return Ok(());
        }
        let mut timing = DiskTimings {
            stats,
            plan: 0,
            submit: 0,
            wait: 0,
            complete: 0,
        };
        match &mut self.backend {
            UnixBackend::Pread { staging } => {
                let mut queued_reads = 0u64;
                let mut queued_bytes = 0u64;
                for read in reads {
                    let wait_start = Instant::now();
                    // SAFETY: `staging` holds `CHUNK` page-aligned bytes exclusively owned by this lane.
                    let buf = unsafe { std::slice::from_raw_parts_mut(staging.at(0), read.nbytes) };
                    let mut total = 0usize;
                    while total < read.required {
                        match files[read.file].read_at(&mut buf[total..], read.offset + total as u64) {
                            Ok(0) => break,
                            Ok(n) => {
                                total += n;
                                if total < read.required && total % BLOCK != 0 {
                                    break;
                                }
                            }
                            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {
                                continue;
                            }
                            Err(error) => {
                                timing.wait += wait_start.elapsed().as_nanos() as u64;
                                stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
                                stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
                                return Err(format!("Engram pread at {}: {error}", read.offset).into());
                            }
                        }
                    }
                    queued_reads += 1;
                    queued_bytes += read.nbytes as u64;
                    let after_wait = Instant::now();
                    timing.wait += after_wait.duration_since(wait_start).as_nanos() as u64;
                    if total < read.required {
                        stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
                        stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
                        return Err(format!(
                            "Engram read at {} returned {total}, requires {} bytes",
                            read.offset, read.required
                        )
                        .into());
                    }
                    for fragment in &fragments[read.fragments.clone()] {
                        // SAFETY: This lane exclusively owns each fragment; `staging` holds the completed read.
                        unsafe {
                            output.copy(
                                fragment,
                                staging.at(0).add((fragment.source - read.offset) as usize),
                            );
                        }
                    }
                    timing.complete += after_wait.elapsed().as_nanos() as u64;
                }
                stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
                stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
                Ok(())
            }
            UnixBackend::IoUring {
                ring,
                staging,
                depth,
                fixed_buffers,
                fixed_files,
                free_slots,
                slot_read,
            } => {
                // Refill freed slots across the full gather so the submission queue stays
                // saturated without draining to zero at chunk boundaries.
                free_slots.clear();
                free_slots.extend((0..*depth as u16).rev());
                let wait_target = (*depth / 4).clamp(1, 16);
                let mut next_read = 0usize;
                let mut guard = InFlightPoisonGuard {
                    poisoned: &mut self.poisoned,
                    in_flight: 0,
                };
                let mut queued_reads = 0u64;
                let mut queued_bytes = 0u64;
                let mut failure: Option<String> = None;

                while (failure.is_none() && next_read < reads.len()) || guard.in_flight > 0 {
                    let mut now = Instant::now();
                    if failure.is_none() && next_read < reads.len() && !free_slots.is_empty() {
                        {
                            let mut sq = ring.submission();
                            while next_read < reads.len() && !sq.is_full() {
                                let Some(slot) = free_slots.pop() else {
                                    break;
                                };
                                let read = &reads[next_read];
                                let entry = match (*fixed_buffers, *fixed_files) {
                                    (true, true) => opcode::ReadFixed::new(
                                        types::Fixed(read.file as u32),
                                        staging.at(slot as usize),
                                        read.nbytes as u32,
                                        slot,
                                    )
                                    .offset(read.offset)
                                    .build()
                                    .user_data(slot as u64),
                                    (true, false) => opcode::ReadFixed::new(
                                        types::Fd(files[read.file].as_raw_fd()),
                                        staging.at(slot as usize),
                                        read.nbytes as u32,
                                        slot,
                                    )
                                    .offset(read.offset)
                                    .build()
                                    .user_data(slot as u64),
                                    (false, true) => opcode::Read::new(
                                        types::Fixed(read.file as u32),
                                        staging.at(slot as usize),
                                        read.nbytes as u32,
                                    )
                                    .offset(read.offset)
                                    .build()
                                    .user_data(slot as u64),
                                    (false, false) => opcode::Read::new(
                                        types::Fd(files[read.file].as_raw_fd()),
                                        staging.at(slot as usize),
                                        read.nbytes as u32,
                                    )
                                    .offset(read.offset)
                                    .build()
                                    .user_data(slot as u64),
                                };
                                // SAFETY: `slot` came from `free_slots`, so no in-flight read
                                // references its staging buffer, and `sq` was checked non-full.
                                if unsafe { sq.push(&entry) }.is_err() {
                                    free_slots.push(slot);
                                    failure = Some("Engram submission queue full".to_string());
                                    break;
                                }
                                slot_read[slot as usize] = next_read;
                                next_read += 1;
                                guard.in_flight += 1;
                                queued_reads += 1;
                                queued_bytes += read.nbytes as u64;
                            }
                        }
                        let after_submit = Instant::now();
                        timing.submit += after_submit.duration_since(now).as_nanos() as u64;
                        now = after_submit;
                    }
                    if guard.in_flight == 0 {
                        break;
                    }
                    let remaining = reads.len() - next_read;
                    let want = if failure.is_some() || remaining == 0 {
                        1
                    } else {
                        guard.in_flight.min(wait_target).min(remaining)
                    };
                    let result = ring.submit_and_wait(want);
                    let after_wait = Instant::now();
                    timing.wait += after_wait.duration_since(now).as_nanos() as u64;
                    match result {
                        Ok(_) => {}
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(error) => {
                            failure = Some(format!("submit Engram reads: {error}"));
                            break;
                        }
                    }
                    for entry in ring.completion() {
                        guard.in_flight -= 1;
                        let slot = entry.user_data() as usize;
                        let read = &reads[slot_read[slot]];
                        let count = entry.result();
                        if count < 0 || (count as usize) < read.required {
                            failure.get_or_insert_with(|| {
                                format!(
                                    "Engram read at {} returned {count}, requires {} bytes",
                                    read.offset, read.required
                                )
                            });
                        } else if failure.is_none() {
                            for fragment in &fragments[read.fragments.clone()] {
                                // SAFETY: This lane exclusively owns each fragment; the
                                // staging slot stays untouched until returned to `free_slots`.
                                unsafe {
                                    output.copy(
                                        fragment,
                                        staging
                                            .at(slot)
                                            .add((fragment.source - read.offset) as usize),
                                    );
                                }
                            }
                        }
                        free_slots.push(slot as u16);
                    }
                    timing.complete += after_wait.elapsed().as_nanos() as u64;
                }
                drop(guard);
                stats.disk_reads.fetch_add(queued_reads, Ordering::Relaxed);
                stats.disk_bytes.fetch_add(queued_bytes, Ordering::Relaxed);
                if let Some(error) = failure {
                    return Err(error.into());
                }
                Ok(())
            }
        }
    }
}

pub(crate) struct DiskReader {
    // Destroying each lane drops its io_uring before its registered staging buffer.
    #[cfg(unix)]
    lanes: Vec<UnixLane>,
    #[cfg(windows)]
    windows: windows::Readers,
    #[cfg(unix)]
    files: Vec<Arc<File>>,
    fragments: Vec<Fragment>,
    reads: Vec<Read>,
    resident_scales: Option<Resident>,
    stats: Arc<Stats>,
}

// Accumulate locally so timing does not add atomic operations to each completion.
// Drop also records completed phases when a gather exits with an I/O error.
struct DiskTimings<'a> {
    stats: &'a Stats,
    plan: u64,
    submit: u64,
    wait: u64,
    complete: u64,
}

impl Drop for DiskTimings<'_> {
    fn drop(&mut self) {
        for (counter, value) in [
            (&self.stats.disk_plan_ns, self.plan),
            (&self.stats.disk_submit_ns, self.submit),
            (&self.stats.disk_wait_ns, self.wait),
            (&self.stats.disk_complete_ns, self.complete),
        ] {
            counter.fetch_add(value, Ordering::Relaxed);
        }
    }
}

impl DiskReader {
    #[cfg(test)]
    fn from_files(files: &[Arc<File>], stats: Arc<Stats>, workers: usize) -> Result<Self> {
        Self::from_files_with_depth(files, stats, workers, DEPTH)
    }

    fn from_files_with_depth(
        files: &[Arc<File>],
        stats: Arc<Stats>,
        workers: usize,
        #[cfg_attr(windows, allow(unused_variables))] total_depth: usize,
    ) -> Result<Self> {
        if !matches!(workers, 1 | 2 | 4 | 8) {
            return Err("embedding table workers must be 1, 2, 4, or 8".into());
        }
        #[cfg(unix)]
        let lanes = {
            let depth = (total_depth / workers).max(1);
            let mut lanes = Vec::with_capacity(workers);
            for _ in 0..workers {
                lanes.push(UnixLane::new(depth, files)?);
            }
            lanes
        };
        #[cfg(windows)]
        let windows = windows::Readers::new(files, workers)?;
        Ok(Self {
            #[cfg(windows)]
            windows,
            #[cfg(unix)]
            lanes,
            #[cfg(unix)]
            files: files.to_vec(),
            fragments: Vec::new(),
            reads: Vec::new(),
            resident_scales: None,
            stats,
        })
    }

    pub(super) fn is_poisoned(&self) -> bool {
        #[cfg(unix)]
        {
            self.lanes.iter().any(UnixLane::is_poisoned)
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    pub fn gather(&mut self, planes: &[Plane; 2], ids: &[i64], output: &mut [u8]) -> Result<()> {
        let mut timing = DiskTimings {
            stats: &self.stats,
            plan: 0,
            submit: 0,
            wait: 0,
            complete: 0,
        };
        let begin = Instant::now();
        self.fragments.clear();
        let mut base = 0;
        for (ordinal, plane) in planes.iter().enumerate() {
            if ordinal == 1 {
                if let Some(scales) = &self.resident_scales {
                    // Scale rows are a few bytes each; the whole plane copies faster than a thread starts.
                    gather_resident(scales, plane.row_bytes, ids, &mut output[base..], 1);
                    base += ids.len() * plane.row_bytes;
                    continue;
                }
            }
            for (row, id) in ids.iter().copied().enumerate() {
                let destination = base + row * plane.row_bytes;
                if id < 0 {
                    output[destination..destination + plane.row_bytes].fill(0);
                    continue;
                }
                let source = plane.offset + id as u64 * plane.row_bytes as u64;
                let mut copied = 0;
                while copied < plane.row_bytes {
                    let address = source + copied as u64;
                    let nbytes = (plane.row_bytes - copied).min(BLOCK - address as usize % BLOCK);
                    self.fragments.push(Fragment {
                        file: plane.file,
                        source: address,
                        destination: destination + copied,
                        nbytes,
                    });
                    copied += nbytes;
                }
            }
            base += ids.len() * plane.row_bytes;
        }
        self.fragments.sort_unstable_by_key(|f| (f.file, f.source));
        self.reads.clear();
        for (i, fragment) in self.fragments.iter().enumerate() {
            let block = fragment.source / BLOCK as u64 * BLOCK as u64;
            if let Some(read) = self.reads.last_mut().filter(|r| {
                r.file == fragment.file
                    && block <= r.offset + r.nbytes as u64
                    && block + BLOCK as u64 <= r.offset + CHUNK as u64
            }) {
                read.nbytes = (block - read.offset) as usize + BLOCK;
                read.required = read
                    .required
                    .max((fragment.source - read.offset) as usize + fragment.nbytes);
                read.fragments.end = i + 1;
            } else {
                self.reads.push(Read {
                    file: fragment.file,
                    offset: block,
                    nbytes: BLOCK,
                    required: (fragment.source - block) as usize + fragment.nbytes,
                    fragments: i..i + 1,
                });
            }
        }
        timing.plan = begin.elapsed().as_nanos() as u64;
        #[cfg(unix)]
        {
            let output = UnixOutput {
                address: output.as_mut_ptr() as usize,
                len: output.len(),
            };
            let lane_depth = DEPTH / self.lanes.len();
            if self.lanes.len() == 1 || self.reads.len() <= lane_depth {
                self.lanes[0].gather(&self.files, &self.reads, &self.fragments, output, &self.stats)?;
            } else {
                let active_lanes = self
                    .reads
                    .len()
                    .div_ceil(lane_depth)
                    .min(self.lanes.len());
                let chunk = self.reads.len().div_ceil(active_lanes);
                let files = &self.files;
                let fragments = &self.fragments;
                let stats = &self.stats;
                std::thread::scope(|scope| {
                    let (local, helpers) = self.lanes[..active_lanes].split_first_mut().unwrap();
                    let mut jobs = self.reads.chunks(chunk);
                    let first = jobs.next().unwrap();
                    let mut joins = Vec::with_capacity(helpers.len());
                    for (index, (lane, reads)) in helpers.iter_mut().zip(jobs).enumerate() {
                        joins.push(
                            std::thread::Builder::new()
                                .name(format!("flare-table-io-{}", index + 1))
                                .spawn_scoped(scope, move || {
                                    crate::os::unpin_current_thread();
                                    lane.gather(files, reads, fragments, output, stats)
                                })
                                .map_err(|e| format!("start embedding read worker: {e}"))?,
                        );
                    }
                    let mut result = local.gather(files, first, fragments, output, stats);
                    for worker in joins {
                        let next = worker
                            .join()
                            .unwrap_or_else(|_| Err("embedding read worker panicked".into()));
                        if result.is_ok() {
                            result = next;
                        }
                    }
                    result
                })?;
            }
        }
        #[cfg(windows)]
        self.windows
            .gather(&self.reads, &self.fragments, output, &self.stats)?;

        Ok(())
    }
}

#[inline]
fn prefetch_read(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

fn gather_thread_count(work_items: usize) -> usize {
    if work_items < PARALLEL_GATHER_MIN_ROWS {
        return 1;
    }
    default_gather_threads().min(work_items.div_ceil(PARALLEL_GATHER_MIN_ROWS / 2))
}

/// Per-lane destination slices for coalesced multi-rank Engram gathers (Wave 32.3 4A).
pub(super) struct LaneOutput<'a> {
    pub(super) weights: &'a mut [u8],
    pub(super) scales: &'a mut [u8],
}

#[inline]
fn locate_lane_row(offsets: &[usize], flat_row: usize) -> (usize, usize) {
    for lane in 0..offsets.len() - 1 {
        if flat_row < offsets[lane + 1] {
            return (lane, flat_row - offsets[lane]);
        }
    }
    unreachable!("flat_row out of lane offset bounds")
}

struct CachedReader {
    disk: DiskReader,
    cache: RowCache,
    requests: Vec<(i64, usize)>,
    miss_ids: Vec<i64>,
    miss_groups: Vec<(usize, usize)>,
    hit_groups: Vec<(usize, usize, usize)>,
    miss_output: Vec<u8>,
    pending_commit: Option<[usize; 2]>,
    max_rows: usize,
}

fn copy_cached_hits_slice(
    hits: &[(usize, usize, usize)],
    requests: &[(i64, usize)],
    output_base: usize,
    scale_base: usize,
    weights: usize,
    scales: usize,
) {
    for (index, &(source, begin, end)) in hits.iter().enumerate() {
        if let Some(&(next_source, _, _)) = hits.get(index + PREFETCH_DISTANCE) {
            prefetch_read(next_source as *const u8);
        }
        // SAFETY: `source` addresses one immutable cached row of `weights + scales`
        // bytes while no thread mutates `RowCache`.
        let row = unsafe { std::slice::from_raw_parts(source as *const u8, weights + scales) };
        for &(_, target) in &requests[begin..end] {
            // SAFETY: Request groups partition `requests` by unique row ID, so each
            // `target` output row is written by at most one thread.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    row.as_ptr(),
                    (output_base + target * weights) as *mut u8,
                    weights,
                );
                std::ptr::copy_nonoverlapping(
                    row.as_ptr().add(weights),
                    (output_base + scale_base + target * scales) as *mut u8,
                    scales,
                );
            }
        }
    }
}

fn copy_cached_hits(
    hits: &[(usize, usize, usize)],
    requests: &[(i64, usize)],
    output: &mut [u8],
    weights: usize,
    scales: usize,
    total_rows: usize,
) {
    let scale_base = total_rows * weights;
    let output_base = output.as_mut_ptr() as usize;
    let threads = gather_thread_count(hits.len());
    if threads <= 1 {
        copy_cached_hits_slice(hits, requests, output_base, scale_base, weights, scales);
        return;
    }
    let chunk = hits.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let mut parts = hits.chunks(chunk);
        let first = parts.next().unwrap_or(&[]);
        for part in parts {
            scope.spawn(move || {
                crate::os::unpin_current_thread();
                copy_cached_hits_slice(part, requests, output_base, scale_base, weights, scales);
            });
        }
        copy_cached_hits_slice(first, requests, output_base, scale_base, weights, scales);
    });
}

impl CachedReader {
    fn new(disk: DiskReader, planes: &[Plane; 2], budget: usize, max_rows: usize) -> Result<Self> {
        if max_rows == 0 {
            return Err("embedding row cache requires a nonzero gather capacity".into());
        }
        let row_bytes = planes.iter().map(|plane| plane.row_bytes).sum::<usize>();
        let workspace = max_rows
            .checked_mul(
                size_of::<(i64, usize)>()
                    + size_of::<i64>()
                    + size_of::<(usize, usize)>()
                    + size_of::<(usize, usize, usize)>()
                    + row_bytes,
            )
            .and_then(|n| n.checked_add(size_of::<Self>()))
            .ok_or("embedding row cache workspace size overflow")?;
        let payload_budget = budget
            .checked_sub(workspace)
            .ok_or("embedding row cache budget cannot hold its bounded miss workspace")?;
        fn allocated<T: Copy>(len: usize, value: T) -> Result<Vec<T>> {
            let mut data = Vec::new();
            data.try_reserve_exact(len)
                .map_err(|e| format!("embedding row cache workspace: {e}"))?;
            data.resize(len, value);
            // Touch the entire workspace before KV sizing, including vectors
            // whose length is cleared after allocation.
            for index in (0..len).step_by((4096 / size_of::<T>()).max(1)) {
                unsafe { data.as_mut_ptr().add(index).write_volatile(data[index]) };
            }
            Ok(data)
        }
        let mut requests = allocated(max_rows, (0i64, 0usize))?;
        let mut miss_ids = allocated(max_rows, 0i64)?;
        let mut miss_groups = allocated(max_rows, (0usize, 0usize))?;
        let mut hit_groups = allocated(max_rows, (0usize, 0usize, 0usize))?;
        requests.clear();
        miss_ids.clear();
        miss_groups.clear();
        hit_groups.clear();
        let miss_output = allocated(max_rows * row_bytes, 0u8)?;
        let cache = RowCache::new(
            payload_budget,
            planes[0].nbytes / planes[0].row_bytes,
            row_bytes,
        )?;
        let bytes = cache.bytes() + workspace;
        disk.stats
            .capacity_rows
            .fetch_add(cache.capacity() as u64, Ordering::Relaxed);
        disk.stats
            .cache_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(Self {
            disk,
            cache,
            requests,
            miss_ids,
            miss_groups,
            hit_groups,
            miss_output,
            pending_commit: None,
            max_rows,
        })
    }

    fn clear_pending_commit(&mut self) {
        self.pending_commit = None;
        self.miss_ids.clear();
    }

    /// Populate `output` from cached hits and direct-I/O misses without inserting
    /// misses into the row cache yet. Returns `true` when [`Self::commit_misses`]
    /// must insert the fetched misses after the caller signals the consumer.
    fn gather_into_output(
        &mut self,
        planes: &[Plane; 2],
        ids: &[i64],
        output: &mut [u8],
    ) -> Result<bool> {
        self.clear_pending_commit();
        if ids.len() > self.max_rows {
            return Err("embedding gather exceeds the row cache workspace capacity".into());
        }
        let [weights, scales] = planes.map(|plane| plane.row_bytes);
        let scale_base = ids.len() * weights;
        self.requests.clear();
        self.miss_groups.clear();
        self.hit_groups.clear();
        for (row, &id) in ids.iter().enumerate() {
            if id < 0 {
                output[row * weights..(row + 1) * weights].fill(0);
                output[scale_base + row * scales..scale_base + (row + 1) * scales].fill(0);
            } else {
                self.requests.push((id, row));
            }
        }
        self.requests.sort_unstable_by_key(|&(id, _)| id);
        let mut begin = 0;
        let mut hits = 0;
        while begin < self.requests.len() {
            let id = self.requests[begin].0;
            let end = begin + self.requests[begin..].partition_point(|&(next, _)| next == id);
            if let Some(payload) = self.cache.get(id) {
                hits += 1;
                self.hit_groups
                    .push((payload.as_ptr() as usize, begin, end));
            } else {
                self.miss_ids.push(id);
                self.miss_groups.push((begin, end));
            }
            begin = end;
        }
        copy_cached_hits(
            &self.hit_groups,
            &self.requests,
            output,
            weights,
            scales,
            ids.len(),
        );
        self.disk.stats.hits.fetch_add(hits, Ordering::Relaxed);
        self.disk
            .stats
            .misses
            .fetch_add(self.miss_ids.len() as u64, Ordering::Relaxed);
        if self.miss_ids.is_empty() {
            return Ok(false);
        }
        let count = self.miss_ids.len();
        if let Err(error) = self.disk.gather(
            planes,
            &self.miss_ids,
            &mut self.miss_output[..count * (weights + scales)],
        ) {
            self.clear_pending_commit();
            return Err(error);
        }
        for (index, &(begin, end)) in self.miss_groups.iter().enumerate() {
            let w = &self.miss_output[index * weights..(index + 1) * weights];
            let s = &self.miss_output
                [count * weights + index * scales..count * weights + (index + 1) * scales];
            for &(_, row) in &self.requests[begin..end] {
                output[row * weights..(row + 1) * weights].copy_from_slice(w);
                output[scale_base + row * scales..scale_base + (row + 1) * scales]
                    .copy_from_slice(s);
            }
        }
        self.pending_commit = Some([weights, scales]);
        Ok(true)
    }

    /// Coalesced multi-lane gather (Wave 32.3 4A): merge all collected TP ranks' unique cache
    /// misses into ONE single `DiskReader::gather` (`io_uring` submission), scatter cache hits
    /// and misses directly into each lane's `(weights, scales)` output slices, and defer
    /// [`Self::commit_misses`] until after the caller signals all collected ranks simultaneously.
    fn gather_batch_into_lanes(
        &mut self,
        planes: &[Plane; 2],
        lane_ids: &[&[i64]],
        lane_outputs: &mut [LaneOutput<'_>],
    ) -> Result<bool> {
        self.clear_pending_commit();
        if lane_ids.len() != lane_outputs.len() || lane_ids.is_empty() || lane_ids.len() > 16 {
            return Err("invalid coalesced Engram batch lane count".into());
        }
        let [weights, scales] = planes.map(|plane| plane.row_bytes);
        let mut offsets = [0usize; 17];
        let mut total_rows = 0usize;
        for (lane, (ids, out)) in lane_ids.iter().zip(lane_outputs.iter()).enumerate() {
            let expected_w = ids
                .len()
                .checked_mul(weights)
                .ok_or("Engram host delivery size overflow")?;
            let expected_s = ids
                .len()
                .checked_mul(scales)
                .ok_or("Engram host delivery size overflow")?;
            if out.weights.len() != expected_w || out.scales.len() != expected_s {
                return Err("Engram staging size differs from row count".into());
            }
            total_rows = total_rows
                .checked_add(ids.len())
                .ok_or("Engram coalesced batch row count overflow")?;
            offsets[lane + 1] = total_rows;
        }
        if total_rows > self.max_rows {
            return Err("embedding gather exceeds the row cache workspace capacity".into());
        }
        let lane_offsets = &offsets[..=lane_ids.len()];
        self.requests.clear();
        self.miss_groups.clear();
        self.hit_groups.clear();
        for (lane, (ids, out)) in lane_ids.iter().zip(lane_outputs.iter_mut()).enumerate() {
            let base = lane_offsets[lane];
            for (row, &id) in ids.iter().enumerate() {
                if id < 0 {
                    out.weights[row * weights..(row + 1) * weights].fill(0);
                    out.scales[row * scales..(row + 1) * scales].fill(0);
                } else {
                    self.requests.push((id, base + row));
                }
            }
        }
        self.requests.sort_unstable_by_key(|&(id, _)| id);
        let mut begin = 0;
        let mut hits = 0u64;
        while begin < self.requests.len() {
            let id = self.requests[begin].0;
            let end = begin + self.requests[begin..].partition_point(|&(next, _)| next == id);
            if let Some(payload) = self.cache.get(id) {
                hits += 1;
                self.hit_groups
                    .push((payload.as_ptr() as usize, begin, end));
            } else {
                self.miss_ids.push(id);
                self.miss_groups.push((begin, end));
            }
            begin = end;
        }
        for (index, &(source, begin, end)) in self.hit_groups.iter().enumerate() {
            if let Some(&(next_source, _, _)) = self.hit_groups.get(index + PREFETCH_DISTANCE) {
                prefetch_read(next_source as *const u8);
            }
            // SAFETY: `source` addresses one immutable cached row of `weights + scales` bytes
            // while no thread mutates `RowCache`.
            let row_bytes = unsafe { std::slice::from_raw_parts(source as *const u8, weights + scales) };
            let w = &row_bytes[..weights];
            let s = &row_bytes[weights..];
            for &(_, flat_row) in &self.requests[begin..end] {
                let (lane, row) = locate_lane_row(lane_offsets, flat_row);
                lane_outputs[lane].weights[row * weights..(row + 1) * weights].copy_from_slice(w);
                lane_outputs[lane].scales[row * scales..(row + 1) * scales].copy_from_slice(s);
            }
        }
        self.disk.stats.hits.fetch_add(hits, Ordering::Relaxed);
        self.disk
            .stats
            .misses
            .fetch_add(self.miss_ids.len() as u64, Ordering::Relaxed);
        if self.miss_ids.is_empty() {
            return Ok(false);
        }
        let count = self.miss_ids.len();
        if let Err(error) = self.disk.gather(
            planes,
            &self.miss_ids,
            &mut self.miss_output[..count * (weights + scales)],
        ) {
            self.clear_pending_commit();
            return Err(error);
        }
        for (index, &(begin, end)) in self.miss_groups.iter().enumerate() {
            let w = &self.miss_output[index * weights..(index + 1) * weights];
            let s = &self.miss_output
                [count * weights + index * scales..count * weights + (index + 1) * scales];
            for &(_, flat_row) in &self.requests[begin..end] {
                let (lane, row) = locate_lane_row(lane_offsets, flat_row);
                lane_outputs[lane].weights[row * weights..(row + 1) * weights].copy_from_slice(w);
                lane_outputs[lane].scales[row * scales..(row + 1) * scales].copy_from_slice(s);
            }
        }
        self.pending_commit = Some([weights, scales]);
        Ok(true)
    }

    /// Insert misses fetched by the preceding successful [`Self::gather_into_output`]
    /// into the row cache after the staging frame has been signaled.
    fn commit_misses(&mut self) {
        let Some([weights, scales]) = self.pending_commit.take() else {
            self.miss_ids.clear();
            return;
        };
        let count = self.miss_ids.len();
        if count == 0 {
            return;
        }
        let mut added = 0u64;
        let mut evicted = 0u64;
        for (index, &id) in self.miss_ids.iter().enumerate() {
            let w = &self.miss_output[index * weights..(index + 1) * weights];
            let s = &self.miss_output
                [count * weights + index * scales..count * weights + (index + 1) * scales];
            // Only complete successful disk gathers enter the immutable cache.
            let inserted = self.cache.insert(id, w, s);
            added += u64::from(inserted.added);
            evicted += u64::from(inserted.evicted);
        }
        self.miss_ids.clear();
        self.disk
            .stats
            .resident_rows
            .fetch_add(added, Ordering::Relaxed);
        self.disk
            .stats
            .evictions
            .fetch_add(evicted, Ordering::Relaxed);
    }

    fn is_poisoned(&self) -> bool {
        self.disk.is_poisoned()
    }

    fn warm(&mut self, planes: &[Plane; 2], ids: &[i64]) -> Result<usize> {
        self.clear_pending_commit();
        let [weights, scales] = planes.map(|plane| plane.row_bytes);
        let limit = planes[0].nbytes / weights;
        let mut total_admitted = 0usize;
        for chunk in ids.chunks(self.max_rows) {
            self.miss_ids.clear();
            for &id in chunk {
                if id >= 0 && (id as usize) < limit {
                    self.miss_ids.push(id);
                }
            }
            if self.miss_ids.is_empty() {
                continue;
            }
            self.miss_ids.sort_unstable();
            self.miss_ids.dedup();
            let mut misses = 0usize;
            for index in 0..self.miss_ids.len() {
                let id = self.miss_ids[index];
                if !self.cache.pin_if_present(id) {
                    self.miss_ids[misses] = id;
                    misses += 1;
                }
            }
            self.miss_ids.truncate(misses);
            if self.miss_ids.is_empty() {
                continue;
            }
            let count = self.miss_ids.len();
            if let Err(error) = self.disk.gather(
                planes,
                &self.miss_ids,
                &mut self.miss_output[..count * (weights + scales)],
            ) {
                self.miss_ids.clear();
                return Err(error);
            }
            let mut admitted = 0usize;
            let mut added = 0u64;
            let mut evicted = 0u64;
            for (index, &id) in self.miss_ids.iter().enumerate() {
                let w = &self.miss_output[index * weights..(index + 1) * weights];
                let s = &self.miss_output
                    [count * weights + index * scales..count * weights + (index + 1) * scales];
                let inserted = self.cache.insert_advisory(id, w, s);
                admitted += usize::from(inserted.admitted);
                added += u64::from(inserted.added);
                evicted += u64::from(inserted.evicted);
            }
            self.miss_ids.clear();
            self.disk
                .stats
                .resident_rows
                .fetch_add(added, Ordering::Relaxed);
            self.disk
                .stats
                .evictions
                .fetch_add(evicted, Ordering::Relaxed);
            self.disk
                .stats
                .prefetch_rows_loaded
                .fetch_add(admitted as u64, Ordering::Relaxed);
            total_admitted += admitted;
        }
        Ok(total_admitted)
    }
}

impl CachedReader {
    /// TP3 fork (perf/engram-readahead, after c2606aae): warm the row cache with predicted ids,
    /// without a staging frame. Advisory: ids that are negative, outside the table, already
    /// resident (those are pinned for their coming use instead) or repeated are skipped, and a
    /// failed read is returned for the caller to count; the real gather still reads the rows.
    /// Disk read counters include these reads; gather counters, hits and misses do not.
    fn prefetch(&mut self, planes: &[Plane; 2], ids: &[i64]) -> Result<usize> {
        self.clear_pending_commit();
        let [weights, scales] = planes.map(|plane| plane.row_bytes);
        let rows = planes[0].nbytes / planes[0].row_bytes;
        self.miss_ids.clear();
        self.miss_ids.extend(ids.iter().copied().filter(|&id| id >= 0 && (id as usize) < rows));
        self.miss_ids.sort_unstable();
        self.miss_ids.dedup();
        self.miss_ids.retain(|&id| !self.cache.pin(id));
        let stats = &self.disk.stats;
        if self.miss_ids.len() > self.max_rows {
            stats.read_ahead_dropped.fetch_add((self.miss_ids.len() - self.max_rows) as u64, Ordering::Relaxed);
            self.miss_ids.truncate(self.max_rows);
        }
        let count = self.miss_ids.len();
        if count == 0 {
            return Ok(0);
        }
        if let Err(error) = self.disk.gather(planes, &self.miss_ids, &mut self.miss_output[..count * (weights + scales)]) {
            self.miss_ids.clear();
            return Err(error);
        }
        let mut admitted = 0usize;
        for index in 0..count {
            let id = self.miss_ids[index];
            let w = &self.miss_output[index * weights..(index + 1) * weights];
            let s = &self.miss_output[count * weights + index * scales..count * weights + (index + 1) * scales];
            let inserted = self.cache.insert_ahead(id, w, s);
            admitted += usize::from(inserted.admitted);
            self.disk.stats.resident_rows.fetch_add(u64::from(inserted.added), Ordering::Relaxed);
            self.disk.stats.evictions.fetch_add(u64::from(inserted.evicted), Ordering::Relaxed);
        }
        self.miss_ids.clear();
        self.disk.stats.read_ahead_loaded.fetch_add(admitted as u64, Ordering::Relaxed);
        Ok(admitted)
    }
}

enum Data {
    Disk(DiskReader),
    Ram([Arc<Resident>; 2]),
    Cached(Box<CachedReader>),
}

/// Bytes one gather thread copies at minimum; smaller planes (the 64 KiB scale plane, decode-sized
/// weight gathers) stay on the calling thread rather than paying thread start-up per call.
const GATHER_BYTES_PER_THREAD: usize = 128 << 10;

/// Default cap on CPU threads one RAM-resident gather fans out across.
/// A RAM-resident plane for one process's readers: process-private when `private` (Unix only).
#[cfg(test)]
fn load_resident(file: &File, plane: Plane, private: bool) -> Result<Resident> {
    load_resident_with_progress(file, plane, private, None)
}

#[cfg(test)]
fn load_resident_with_progress(
    file: &File,
    plane: Plane,
    private: bool,
    progress: Option<&std::sync::atomic::AtomicU64>,
) -> Result<Resident> {
    load_resident_with_progress_cancel(file, plane, private, progress, None)
}

fn load_resident_with_progress_cancel(
    file: &File,
    plane: Plane,
    private: bool,
    progress: Option<&std::sync::atomic::AtomicU64>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<Resident> {
    #[cfg(unix)]
    if private {
        return Resident::load_private_with_progress_cancel(file, plane, progress, cancel);
    }
    let _ = private;
    Resident::load_with_progress_cancel(file, plane, progress, cancel)
}

/// Parse `FLARE_ENGRAM_GATHER_THREADS` (`1..=128`, clamped to `available_cpus.max(1)`).
/// Unset/empty defaults to `available_cpus.clamp(1, MAX_GATHER_THREADS)` (36 on 48-thread hosts).
fn parse_gather_threads(value: Option<&str>, available_cpus: usize) -> usize {
    let available = available_cpus.max(1);
    let default_threads = available.min(MAX_GATHER_THREADS);
    match value.map(str::trim) {
        None | Some("") => default_threads,
        Some(text) => match text.parse::<usize>() {
            Ok(count) if (1..=MAX_CONFIGURED_GATHER_THREADS).contains(&count) => {
                count.min(available)
            }
            _ => {
                eprintln!(
                    "FLARE_ENGRAM_GATHER_THREADS={text:?} is not 1..={MAX_CONFIGURED_GATHER_THREADS}; using {default_threads}"
                );
                default_threads
            }
        },
    }
}

pub fn default_gather_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        let available = std::thread::available_parallelism().map_or(1, |n| n.get());
        parse_gather_threads(
            std::env::var("FLARE_ENGRAM_GATHER_THREADS").ok().as_deref(),
            available,
        )
    })
}

/// Threads a gather of `bytes` may use, capped by the configured `max_threads`.
fn gather_threads(bytes: usize, max_threads: usize) -> usize {
    (bytes / GATHER_BYTES_PER_THREAD).clamp(1, max_threads.max(1))
}

/// Chronological urgency key for CPU gather dispatch across Engram layers and TP ranks.
/// Lower `(sequence, layer)` always preempts higher `(sequence, layer)`:
/// - Within one execution step (`sequence`), earlier layers (e.g. L1) strictly preempt
///   later layers (e.g. L14, needed ~200 ms later) so L14 never steals `GatherPool` ahead
///   of L1 and stalls GPU execution.
/// - Across 2-frame pipelined steps (`sequence = S` vs `S + 1`), step `S`'s L14 preempts
///   step `S + 1`'s L1 because step `S` is currently executing on the GPU stream, which
///   also prevents starvation across steps.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
struct GatherPriority {
    sequence: u64,
    layer: u32,
}

/// Row slice size used by lower-priority (`preemptible = true`, i.e. `layer > min_layer`)
/// gathers to check whether a higher-priority (L1) waiter arrived and yield cleanly between
/// slices. Keeps worst-case L14->L1 preemption delay under ~1 ms while L1 (`preemptible = false`)
/// runs in a single unsliced dispatch with zero extra wake overhead.
const PREEMPT_SLICE_ROWS: usize = 24_576;

struct PriorityDispatchState {
    held: bool,
    next_ticket: u64,
    waiters: Vec<(GatherPriority, u64)>,
}

struct PriorityDispatchLock {
    state: std::sync::Mutex<PriorityDispatchState>,
    wake: std::sync::Condvar,
    waiter_count: std::sync::atomic::AtomicUsize,
}

struct PriorityDispatchGuard<'a> {
    lock: &'a PriorityDispatchLock,
}

impl Drop for PriorityDispatchGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.lock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.held = false;
        if !state.waiters.is_empty() {
            self.lock.wake.notify_all();
        }
    }
}

impl PriorityDispatchLock {
    fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(PriorityDispatchState {
                held: false,
                next_ticket: 0,
                waiters: Vec::with_capacity(8),
            }),
            wake: std::sync::Condvar::new(),
            waiter_count: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn acquire(&self, priority: GatherPriority) -> PriorityDispatchGuard<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.held && state.waiters.is_empty() {
            state.held = true;
            return PriorityDispatchGuard { lock: self };
        }
        let ticket = state.next_ticket;
        state.next_ticket = state.next_ticket.wrapping_add(1);
        let me = (priority, ticket);
        state.waiters.push(me);
        self.waiter_count
            .store(state.waiters.len(), Ordering::Release);
        while state.held || state.waiters.iter().copied().min() != Some(me) {
            state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(pos) = state.waiters.iter().position(|&entry| entry == me) {
            state.waiters.swap_remove(pos);
        }
        self.waiter_count
            .store(state.waiters.len(), Ordering::Release);
        state.held = true;
        PriorityDispatchGuard { lock: self }
    }

    #[inline]
    fn has_higher_priority_waiter(&self, priority: GatherPriority) -> bool {
        if self.waiter_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.waiters.iter().any(|&(waiter, _)| waiter < priority)
    }
}

struct GatherJob {
    data: *const u8,
    data_len: usize,
    scales: *const u8,
    scales_len: usize,
    ids: *const i64,
    ids_len: usize,
    output: *mut u8,
    out_scales: *mut u8,
    row_bytes: usize,
    scale_row_bytes: usize,
    threads: usize,
    generation: u64,
    shutdown: bool,
}
// SAFETY: Pointers inside GatherJob reference caller-owned slices whose lifetime strictly outlives
// the dispatch barrier (`remaining == 0`) before `GatherPool::run` returns.
unsafe impl Send for GatherJob {}
unsafe impl Sync for GatherJob {}

struct GatherShared {
    job: std::sync::Mutex<GatherJob>,
    wake: std::sync::Condvar,
    remaining: std::sync::atomic::AtomicUsize,
    panicked: std::sync::atomic::AtomicBool,
}

struct GatherPool {
    dispatch_lock: PriorityDispatchLock,
    shared: Arc<GatherShared>,
    workers: usize,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for GatherPool {
    fn drop(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        {
            let mut job = self.shared.job.lock().unwrap_or_else(|e| e.into_inner());
            job.shutdown = true;
            job.generation = job.generation.wrapping_add(1);
            self.shared.wake.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl GatherPool {
    fn global() -> &'static Self {
        static POOL: std::sync::OnceLock<GatherPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| Self::new_with_workers(default_gather_threads().saturating_sub(1)))
    }

    fn new_with_workers(workers: usize) -> Self {
        let shared = Arc::new(GatherShared {
            job: std::sync::Mutex::new(GatherJob {
                data: std::ptr::null(),
                data_len: 0,
                scales: std::ptr::null(),
                scales_len: 0,
                ids: std::ptr::null(),
                ids_len: 0,
                output: std::ptr::null_mut(),
                out_scales: std::ptr::null_mut(),
                row_bytes: 0,
                scale_row_bytes: 0,
                threads: 0,
                generation: 0,
                shutdown: false,
            }),
            wake: std::sync::Condvar::new(),
            remaining: std::sync::atomic::AtomicUsize::new(0),
            panicked: std::sync::atomic::AtomicBool::new(false),
        });
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let worker_id = handles.len();
            let s = shared.clone();
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("flare-gather-{}", worker_id + 1))
                .spawn(move || {
                    crate::os::unpin_current_thread();
                    let mut seen = 0u64;
                    loop {
                        let (
                            data,
                            data_len,
                            scales,
                            scales_len,
                            ids,
                            ids_len,
                            output,
                            out_scales,
                            row_bytes,
                            scale_row_bytes,
                            threads,
                        ) = {
                            let mut guard = s.job.lock().unwrap_or_else(|e| e.into_inner());
                            while guard.generation == seen && !guard.shutdown {
                                guard = s.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            if guard.shutdown {
                                break;
                            }
                            seen = guard.generation;
                            (
                                guard.data,
                                guard.data_len,
                                guard.scales,
                                guard.scales_len,
                                guard.ids,
                                guard.ids_len,
                                guard.output,
                                guard.out_scales,
                                guard.row_bytes,
                                guard.scale_row_bytes,
                                guard.threads,
                            )
                        };
                        let chunk_idx = worker_id + 1;
                        if chunk_idx < threads {
                            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                let rows_per = ids_len.div_ceil(threads);
                                let start = chunk_idx * rows_per;
                                if start < ids_len {
                                    let end = (start + rows_per).min(ids_len);
                                    unsafe {
                                        let data_slice = std::slice::from_raw_parts(data, data_len);
                                        let ids_slice =
                                            std::slice::from_raw_parts(ids.add(start), end - start);
                                        let out_slice = std::slice::from_raw_parts_mut(
                                            output.add(start * row_bytes),
                                            (end - start) * row_bytes,
                                        );
                                        if !scales.is_null() {
                                            let scales_slice =
                                                std::slice::from_raw_parts(scales, scales_len);
                                            let out_scales_slice = std::slice::from_raw_parts_mut(
                                                out_scales.add(start * scale_row_bytes),
                                                (end - start) * scale_row_bytes,
                                            );
                                            copy_rows_fused(
                                                data_slice,
                                                row_bytes,
                                                scales_slice,
                                                scale_row_bytes,
                                                ids_slice,
                                                out_slice,
                                                out_scales_slice,
                                            );
                                        } else {
                                            copy_rows(data_slice, row_bytes, ids_slice, out_slice);
                                        }
                                    }
                                }
                            }));
                            if res.is_err() {
                                s.panicked.store(true, Ordering::Release);
                            }
                            s.remaining.fetch_sub(1, Ordering::Release);
                        }
                    }
                })
            {
                handles.push(handle);
            }
        }
        let spawned = handles.len();
        GatherPool {
            dispatch_lock: PriorityDispatchLock::new(),
            shared,
            workers: spawned,
            handles,
        }
    }

    fn dispatch_slice(
        &self,
        data: &[u8],
        row_bytes: usize,
        ids: &[i64],
        output: &mut [u8],
        threads: usize,
    ) {
        if ids.is_empty() {
            return;
        }
        let rows_per = ids.len().div_ceil(threads);
        let active_chunks = ids.len().div_ceil(rows_per);
        if active_chunks <= 1 {
            copy_rows(data, row_bytes, ids, output);
            return;
        }
        let worker_chunks = active_chunks - 1;
        self.shared.panicked.store(false, Ordering::Release);
        self.shared.remaining.store(worker_chunks, Ordering::Release);
        {
            let mut job = self.shared.job.lock().unwrap_or_else(|e| e.into_inner());
            job.data = data.as_ptr();
            job.data_len = data.len();
            job.scales = std::ptr::null();
            job.scales_len = 0;
            job.ids = ids.as_ptr();
            job.ids_len = ids.len();
            job.output = output.as_mut_ptr();
            job.out_scales = std::ptr::null_mut();
            job.row_bytes = row_bytes;
            job.scale_row_bytes = 0;
            job.threads = active_chunks;
            job.generation = job.generation.wrapping_add(1);
            self.shared.wake.notify_all();
        }
        // Calling thread executes chunk 0 immediately while persistent workers execute chunks 1..active_chunks.
        let end0 = rows_per.min(ids.len());
        let local_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            copy_rows(data, row_bytes, &ids[..end0], &mut output[..end0 * row_bytes]);
        }));
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        if let Err(payload) = local_res {
            std::panic::resume_unwind(payload);
        }
        if self.shared.panicked.load(Ordering::Acquire) {
            panic!("engram gather worker panicked");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_fused_slice(
        &self,
        weights: &[u8],
        weight_row_bytes: usize,
        scales: &[u8],
        scale_row_bytes: usize,
        ids: &[i64],
        out_weights: &mut [u8],
        out_scales: &mut [u8],
        threads: usize,
    ) {
        if ids.is_empty() {
            return;
        }
        let rows_per = ids.len().div_ceil(threads);
        let active_chunks = ids.len().div_ceil(rows_per);
        if active_chunks <= 1 {
            copy_rows_fused(
                weights,
                weight_row_bytes,
                scales,
                scale_row_bytes,
                ids,
                out_weights,
                out_scales,
            );
            return;
        }
        let worker_chunks = active_chunks - 1;
        self.shared.panicked.store(false, Ordering::Release);
        self.shared.remaining.store(worker_chunks, Ordering::Release);
        {
            let mut job = self.shared.job.lock().unwrap_or_else(|e| e.into_inner());
            job.data = weights.as_ptr();
            job.data_len = weights.len();
            job.scales = scales.as_ptr();
            job.scales_len = scales.len();
            job.ids = ids.as_ptr();
            job.ids_len = ids.len();
            job.output = out_weights.as_mut_ptr();
            job.out_scales = out_scales.as_mut_ptr();
            job.row_bytes = weight_row_bytes;
            job.scale_row_bytes = scale_row_bytes;
            job.threads = active_chunks;
            job.generation = job.generation.wrapping_add(1);
            self.shared.wake.notify_all();
        }
        let end0 = rows_per.min(ids.len());
        let local_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            copy_rows_fused(
                weights,
                weight_row_bytes,
                scales,
                scale_row_bytes,
                &ids[..end0],
                &mut out_weights[..end0 * weight_row_bytes],
                &mut out_scales[..end0 * scale_row_bytes],
            );
        }));
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        if let Err(payload) = local_res {
            std::panic::resume_unwind(payload);
        }
        if self.shared.panicked.load(Ordering::Acquire) {
            panic!("engram gather worker panicked");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        data: &[u8],
        row_bytes: usize,
        ids: &[i64],
        output: &mut [u8],
        threads: usize,
        priority: GatherPriority,
        preemptible: bool,
    ) {
        if ids.is_empty() {
            return;
        }
        let threads = threads.min(self.workers + 1);
        if threads <= 1 || ids.len() <= 1 {
            copy_rows(data, row_bytes, ids, output);
            return;
        }
        let slice_rows = if preemptible && ids.len() > PREEMPT_SLICE_ROWS {
            PREEMPT_SLICE_ROWS
        } else {
            ids.len()
        };
        let mut dispatch = self.dispatch_lock.acquire(priority);
        let mut offset = 0usize;
        while offset < ids.len() {
            if offset > 0 && self.dispatch_lock.has_higher_priority_waiter(priority) {
                drop(dispatch);
                dispatch = self.dispatch_lock.acquire(priority);
            }
            let end = (offset + slice_rows).min(ids.len());
            self.dispatch_slice(
                data,
                row_bytes,
                &ids[offset..end],
                &mut output[offset * row_bytes..end * row_bytes],
                threads,
            );
            offset = end;
        }
        drop(dispatch);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_fused(
        &self,
        weights: &[u8],
        weight_row_bytes: usize,
        scales: &[u8],
        scale_row_bytes: usize,
        ids: &[i64],
        out_weights: &mut [u8],
        out_scales: &mut [u8],
        threads: usize,
        priority: GatherPriority,
        preemptible: bool,
    ) {
        if ids.is_empty() {
            return;
        }
        let threads = threads.min(self.workers + 1);
        if threads <= 1 || ids.len() <= 1 {
            copy_rows_fused(
                weights,
                weight_row_bytes,
                scales,
                scale_row_bytes,
                ids,
                out_weights,
                out_scales,
            );
            return;
        }
        let slice_rows = if preemptible && ids.len() > PREEMPT_SLICE_ROWS {
            PREEMPT_SLICE_ROWS
        } else {
            ids.len()
        };
        let mut dispatch = self.dispatch_lock.acquire(priority);
        let mut offset = 0usize;
        while offset < ids.len() {
            if offset > 0 && self.dispatch_lock.has_higher_priority_waiter(priority) {
                drop(dispatch);
                dispatch = self.dispatch_lock.acquire(priority);
            }
            let end = (offset + slice_rows).min(ids.len());
            self.dispatch_fused_slice(
                weights,
                weight_row_bytes,
                scales,
                scale_row_bytes,
                &ids[offset..end],
                &mut out_weights[offset * weight_row_bytes..end * weight_row_bytes],
                &mut out_scales[offset * scale_row_bytes..end * scale_row_bytes],
                threads,
            );
            offset = end;
        }
        drop(dispatch);
    }
}

#[inline(always)]
unsafe fn prefetch_row(base: *const u8, row_bytes: usize, id: i64) {
    if id >= 0 {
        let ptr = unsafe { base.add(id as usize * row_bytes) };
        if row_bytes == 256 {
            prefetch_read(ptr);
            prefetch_read(unsafe { ptr.add(64) });
            prefetch_read(unsafe { ptr.add(128) });
            prefetch_read(unsafe { ptr.add(192) });
        } else {
            let mut offset = 0;
            while offset < row_bytes {
                prefetch_read(unsafe { ptr.add(offset) });
                offset += 64;
            }
        }
    }
}

fn gather_resident(data: &Resident, row_bytes: usize, ids: &[i64], output: &mut [u8], max_threads: usize) {
    let data = data.bytes();
    let output = &mut output[..ids.len() * row_bytes];
    // Prefill gathers thousands of random rows; split large gathers across persistent CPU workers.
    let threads = gather_threads(output.len(), max_threads);
    if threads > 1 {
        GatherPool::global().run(
            data,
            row_bytes,
            ids,
            output,
            threads,
            GatherPriority::default(),
            false,
        );
        return;
    }
    copy_rows(data, row_bytes, ids, output);
}

#[allow(clippy::too_many_arguments)]
fn gather_resident_pair_slices(
    weights: &Resident,
    weight_row_bytes: usize,
    scales: &Resident,
    scale_row_bytes: usize,
    ids: &[i64],
    out_weights: &mut [u8],
    out_scales: &mut [u8],
    max_threads: usize,
    priority: GatherPriority,
    preemptible: bool,
) {
    let threads = gather_threads(out_weights.len() + out_scales.len(), max_threads);
    if threads > 1 {
        GatherPool::global().run_fused(
            weights.bytes(),
            weight_row_bytes,
            scales.bytes(),
            scale_row_bytes,
            ids,
            out_weights,
            out_scales,
            threads,
            priority,
            preemptible,
        );
        return;
    }
    copy_rows_fused(
        weights.bytes(),
        weight_row_bytes,
        scales.bytes(),
        scale_row_bytes,
        ids,
        out_weights,
        out_scales,
    );
}

#[allow(clippy::too_many_arguments)]
fn gather_resident_pair(
    weights: &Resident,
    weight_row_bytes: usize,
    scales: &Resident,
    scale_row_bytes: usize,
    ids: &[i64],
    output: &mut [u8],
    max_threads: usize,
    priority: GatherPriority,
    preemptible: bool,
) {
    let weight_bytes = ids.len() * weight_row_bytes;
    let scale_bytes = ids.len() * scale_row_bytes;
    let (out_weights, rest) = output.split_at_mut(weight_bytes);
    let out_scales = &mut rest[..scale_bytes];
    gather_resident_pair_slices(
        weights,
        weight_row_bytes,
        scales,
        scale_row_bytes,
        ids,
        out_weights,
        out_scales,
        max_threads,
        priority,
        preemptible,
    );
}

pub(super) fn validate_row_ids(planes: &[Plane; 2], ids: &[i64]) -> Result<()> {
    for plane in planes {
        if ids
            .iter()
            .any(|id| *id < -1 || (*id >= 0 && *id as usize >= plane.nbytes / plane.row_bytes))
        {
            return Err("Engram row exceeds its table".into());
        }
    }
    Ok(())
}

fn copy_rows(data: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
    let base = data.as_ptr();
    let prefetch_init = ids.len().min(PREFETCH_DISTANCE);
    for &id in &ids[..prefetch_init] {
        // SAFETY: Every nonnegative ID in `ids` was validated against the plane extent.
        unsafe { prefetch_row(base, row_bytes, id) };
    }
    for (row, &id) in ids.iter().enumerate() {
        if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE) {
            // SAFETY: Every nonnegative ID in `ids` was validated against the plane extent.
            unsafe { prefetch_row(base, row_bytes, next_id) };
        }
        let target = &mut output[row * row_bytes..(row + 1) * row_bytes];
        if id < 0 {
            target.fill(0);
        } else {
            let start = id as usize * row_bytes;
            target.copy_from_slice(&data[start..start + row_bytes]);
        }
    }
}

fn copy_rows_fused(
    weights: &[u8],
    weight_row_bytes: usize,
    scales: &[u8],
    scale_row_bytes: usize,
    ids: &[i64],
    out_weights: &mut [u8],
    out_scales: &mut [u8],
) {
    let w_base = weights.as_ptr();
    let s_base = scales.as_ptr();
    // Lead-in prefetches overlap DRAM fetches for all cachelines of each weight row
    // (+0, +64, +128, +192 for 256-byte rows) plus its scale row even on small decode batches.
    let prefetch_init = ids.len().min(PREFETCH_DISTANCE);
    for &id in &ids[..prefetch_init] {
        // SAFETY: Every nonnegative ID in `ids` was validated against both plane extents.
        unsafe {
            prefetch_row(w_base, weight_row_bytes, id);
            prefetch_row(s_base, scale_row_bytes, id);
        }
    }
    for (row, &id) in ids.iter().enumerate() {
        if let Some(&next_id) = ids.get(row + PREFETCH_DISTANCE) {
            // SAFETY: Every nonnegative ID in `ids` was validated against both plane extents.
            unsafe {
                prefetch_row(w_base, weight_row_bytes, next_id);
                prefetch_row(s_base, scale_row_bytes, next_id);
            }
        }
        let w_target = &mut out_weights[row * weight_row_bytes..(row + 1) * weight_row_bytes];
        let s_target = &mut out_scales[row * scale_row_bytes..(row + 1) * scale_row_bytes];
        if id < 0 {
            w_target.fill(0);
            s_target.fill(0);
        } else {
            let idx = id as usize;
            let w_start = idx * weight_row_bytes;
            let s_start = idx * scale_row_bytes;
            w_target.copy_from_slice(&weights[w_start..w_start + weight_row_bytes]);
            s_target.copy_from_slice(&scales[s_start..s_start + scale_row_bytes]);
        }
    }
}

#[cfg(test)]
fn gather_resident_slice(data: &[u8], row_bytes: usize, ids: &[i64], output: &mut [u8]) {
    copy_rows(data, row_bytes, ids, output);
}
pub(crate) struct Reader {
    data: Data,
    stats: Arc<Stats>,
    /// Upper bound on threads one RAM-resident gather fans out across.
    gather_threads: usize,
    /// Model layer index used to prioritize earlier Engram layers (e.g. L1 before L14)
    /// when multiple rank/layer threads contend on `GatherPool`.
    priority_layer: u32,
    /// Whether large RAM gathers yield between `PREEMPT_SLICE_ROWS` slices if a higher-priority
    /// (earlier-layer) waiter arrives while this gather holds `GatherPool`.
    preemptible: bool,
}
impl Reader {
    #[cfg(test)]
    pub(super) fn open(
        path: &Path,
        planes: &[Plane; 2],
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
    ) -> Result<Self> {
        // Cap 4 so resident gathers of a few MiB exercise the chunked parallel path.
        Self::from_files(
            &[Arc::new(open_file(path)?)],
            planes,
            resident,
            cache_bytes,
            max_rows,
            stats,
            1,
            false,
        )
        .map(|reader| reader.with_gather_threads(4))
    }
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn from_files(
        files: &[Arc<File>],
        planes: &[Plane; 2],
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
    ) -> Result<Self> {
        Self::from_files_with_progress(
            files,
            planes,
            resident,
            cache_bytes,
            max_rows,
            stats,
            workers,
            resident_scales,
            None,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_files_with_progress(
        files: &[Arc<File>],
        planes: &[Plane; 2],
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        progress: Option<&std::sync::atomic::AtomicU64>,
    ) -> Result<Self> {
        Self::from_files_with_progress_cancel(
            files,
            planes,
            resident,
            cache_bytes,
            max_rows,
            stats,
            workers,
            resident_scales,
            progress,
            None,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_files_with_depth(
        files: &[Arc<File>],
        planes: &[Plane; 2],
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        total_depth: usize,
    ) -> Result<Self> {
        Self::from_files_impl(
            files,
            planes,
            resident,
            cache_bytes,
            max_rows,
            stats,
            workers,
            resident_scales,
            None,
            None,
            total_depth,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_files_with_progress_cancel(
        files: &[Arc<File>],
        planes: &[Plane; 2],
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        progress: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Self> {
        Self::from_files_impl(
            files,
            planes,
            resident,
            cache_bytes,
            max_rows,
            stats,
            workers,
            resident_scales,
            progress,
            cancel,
            DEPTH,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_files_impl(
        files: &[Arc<File>],
        planes: &[Plane; 2],
        resident: bool,
        cache_bytes: usize,
        max_rows: usize,
        stats: Arc<Stats>,
        workers: usize,
        resident_scales: bool,
        progress: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        total_depth: usize,
    ) -> Result<Self> {
        if resident && cache_bytes != 0 {
            return Err("embedding row cache requires disk table storage".into());
        }
        if planes.iter().any(|plane| plane.file >= files.len()) {
            return Err("embedding plane references an unknown file".into());
        }
        let data = if resident {
            #[cfg(unix)]
            let private = private_tables();
            #[cfg(not(unix))]
            let private = false;
            // Wave 30 FC30-3: Load weights and scales planes concurrently on 4 KiB pages
            // (`MADV_NOHUGEPAGE`, zero THP) so both planes overlap cleanly on Gen5 NVMe.
            let (weights, scales) = std::thread::scope(|scope| -> Result<(Resident, Resident)> {
                let f0 = &files[planes[0].file];
                let f1 = &files[planes[1].file];
                let p0 = planes[0];
                let p1 = planes[1];
                let scale_handle = std::thread::Builder::new()
                    .name("flare-table-scales".into())
                    .spawn_scoped(scope, move || {
                        load_resident_with_progress_cancel(f1, p1, private, progress, cancel)
                    })
                    .map_err(|e| format!("start resident Engram scales loader: {e}"))?;
                let weights = load_resident_with_progress_cancel(f0, p0, private, progress, cancel);
                let scales = scale_handle
                    .join()
                    .map_err(|_| "resident Engram scales loader panicked")?;
                Ok((weights?, scales?))
            })?;
            Data::Ram([Arc::new(weights), Arc::new(scales)])
        } else {
            let mut disk =
                DiskReader::from_files_with_depth(files, stats.clone(), workers, total_depth)?;
            if resident_scales {
                disk.resident_scales = Some(Resident::load_with_progress_cancel(
                    &files[planes[1].file],
                    planes[1],
                    progress,
                    cancel,
                )?);
                stats.resident_scale_bytes.fetch_add(planes[1].resident_bytes()? as u64, Ordering::Relaxed);
            }
            if cache_bytes != 0 {
                Data::Cached(Box::new(CachedReader::new(
                    disk,
                    planes,
                    cache_bytes,
                    max_rows,
                )?))
            } else {
                Data::Disk(disk)
            }
        };
        Ok(Self {
            data,
            stats,
            gather_threads: 1,
            priority_layer: 0,
            preemptible: false,
        })
    }
    /// Allow RAM-resident gathers to fan out across up to `threads` CPU threads.
    pub fn with_gather_threads(mut self, threads: usize) -> Self {
        self.gather_threads = threads.max(1);
        self
    }
    /// Configure `GatherPool` dispatch priority (lower `layer` runs first within a step)
    /// and whether large gathers may yield between slices to a higher-priority waiter.
    pub fn with_priority_layer(mut self, layer: u32, preemptible: bool) -> Self {
        self.priority_layer = layer;
        self.preemptible = preemptible;
        self
    }
    /// Configured CPU gather fan-out cap for this reader.
    pub(super) fn gather_threads(&self) -> usize {
        self.gather_threads
    }
    /// Shared immutable RAM planes when this reader is RAM-resident.
    pub(super) fn ram_planes(&self) -> Option<&[Arc<Resident>; 2]> {
        match &self.data {
            Data::Ram(planes) => Some(planes),
            Data::Disk(_) | Data::Cached(_) => None,
        }
    }
    /// A reader over already-loaded resident planes (prepared tables or per-rank
    /// compact views of a shared RAM table); prefill-sized gathers fan out with
    /// the same default cap the package loader configures.
    pub(super) fn resident(data: [Arc<Resident>; 2], stats: Arc<Stats>) -> Self {
        Self {
            data: Data::Ram(data),
            stats,
            gather_threads: default_gather_threads(),
            priority_layer: 0,
            preemptible: false,
        }
    }
    /// Whether any underlying disk lane is poisoned after incomplete in-flight I/O.
    pub(super) fn is_poisoned(&self) -> bool {
        match &self.data {
            Data::Disk(reader) => reader.is_poisoned(),
            Data::Cached(reader) => reader.is_poisoned(),
            Data::Ram(_) => false,
        }
    }
    /// Maximum rows one cached warm micro-batch can process without exceeding the miss workspace.
    pub(super) fn max_warm_rows(&self) -> usize {
        match &self.data {
            Data::Cached(reader) => reader.max_rows,
            Data::Disk(_) | Data::Ram(_) => usize::MAX,
        }
    }
    /// Maximum total rows across all lanes in one coalesced multi-rank gather batch.
    pub(super) fn max_batch_rows(&self) -> usize {
        self.max_warm_rows()
    }
    /// Whether rows read ahead can be kept: a disk table with a row cache.
    pub fn caches_rows(&self) -> bool {
        matches!(self.data, Data::Cached(_))
    }
    /// Warm the row cache with predicted ids (see [`CachedReader::prefetch`]); no work for
    /// RAM-resident or uncached tables.
    pub fn prefetch(&mut self, planes: &[Plane; 2], ids: &[i64]) -> Result<usize> {
        match &mut self.data {
            Data::Cached(reader) => reader.prefetch(planes, ids),
            Data::Disk(_) | Data::Ram(_) => Ok(0),
        }
    }
    #[cfg(test)]
    pub fn gather(&mut self, planes: &[Plane; 2], ids: &[i64], output: &mut [u8]) -> Result<()> {
        if self.gather_into_output(planes, ids, output)? {
            self.commit_misses();
        }
        Ok(())
    }

    /// Gather rows into `output` without inserting row-cache misses yet.
    /// Records pre-signal staging duration in `flare_engram_gather_nanoseconds_total`;
    /// call [`Self::commit_misses`] after signaling the consumer when this returns `Ok(true)`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn gather_into_output(
        &mut self,
        planes: &[Plane; 2],
        ids: &[i64],
        output: &mut [u8],
    ) -> Result<bool> {
        self.gather_into_output_with_sequence(planes, ids, output, 0)
    }

    /// Gather rows for execution step `sequence`, prioritizing lower `(sequence, layer)`
    /// requests when multiple TP ranks / layers contend on `GatherPool` (RAM mode) while
    /// preserving identical behavior for disk and row-cached readers (`ENGRAM_RAM=0`).
    pub fn gather_into_output_with_sequence(
        &mut self,
        planes: &[Plane; 2],
        ids: &[i64],
        output: &mut [u8],
        sequence: u64,
    ) -> Result<bool> {
        self.clear_pending_commit();
        if output.len() != ids.len() * planes.iter().map(|p| p.row_bytes).sum::<usize>() {
            return Err("Engram staging size differs from row count".into());
        }
        for plane in planes {
            if ids
                .iter()
                .any(|id| *id < -1 || (*id >= 0 && *id as usize >= plane.nbytes / plane.row_bytes))
            {
                return Err("Engram row exceeds its table".into());
            }
        }
        let begin = Instant::now();
        let priority = GatherPriority {
            sequence,
            layer: self.priority_layer,
        };
        let result = match &mut self.data {
            Data::Disk(reader) => reader.gather(planes, ids, output).map(|()| false),
            Data::Cached(reader) => reader.gather_into_output(planes, ids, output),
            Data::Ram(data) => {
                gather_resident_pair(
                    &data[0],
                    planes[0].row_bytes,
                    &data[1],
                    planes[1].row_bytes,
                    ids,
                    output,
                    self.gather_threads,
                    priority,
                    self.preemptible,
                );
                Ok(false)
            }
        };
        self.stats.gathers.fetch_add(1, Ordering::Relaxed);
        self.stats.gather_ns.fetch_add(
            begin.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        result
    }

    /// Gather RAM-resident rows directly into separate `(out_weights, out_scales)` destinations
    /// (Wave 30.10 S6.1 zero-double-copy `MAPPED_HOST` fast path).
    pub(super) fn gather_resident_split_with_sequence(
        &mut self,
        planes: &[Plane; 2],
        ids: &[i64],
        out_weights: &mut [u8],
        out_scales: &mut [u8],
        sequence: u64,
    ) -> Result<bool> {
        self.clear_pending_commit();
        let Data::Ram(data) = &self.data else {
            return Err("direct split Engram gather requires RAM-resident tables".into());
        };
        let expected_w = ids
            .len()
            .checked_mul(planes[0].row_bytes)
            .ok_or("Engram host delivery size overflow")?;
        let expected_s = ids
            .len()
            .checked_mul(planes[1].row_bytes)
            .ok_or("Engram host delivery size overflow")?;
        if out_weights.len() != expected_w || out_scales.len() != expected_s {
            return Err("Engram staging size differs from row count".into());
        }
        validate_row_ids(planes, ids)?;
        let begin = Instant::now();
        let priority = GatherPriority {
            sequence,
            layer: self.priority_layer,
        };
        gather_resident_pair_slices(
            &data[0],
            planes[0].row_bytes,
            &data[1],
            planes[1].row_bytes,
            ids,
            out_weights,
            out_scales,
            self.gather_threads,
            priority,
            self.preemptible,
        );
        self.stats.gathers.fetch_add(1, Ordering::Relaxed);
        self.stats.gather_ns.fetch_add(
            begin.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        Ok(false)
    }

    /// Coalesced multi-lane gather (Wave 32.3 4A): merge all collected TP ranks' unique disk
    /// misses into ONE single `DiskReader::gather` (`io_uring` submission) and scatter directly
    /// into each rank's `(weights, scales)` output slices.
    pub(super) fn gather_batch_into_lanes(
        &mut self,
        planes: &[Plane; 2],
        lane_ids: &[&[i64]],
        lane_outputs: &mut [LaneOutput<'_>],
        sequence: u64,
    ) -> Result<bool> {
        self.clear_pending_commit();
        if lane_ids.len() != lane_outputs.len() || lane_ids.is_empty() || lane_ids.len() > 16 {
            return Err("invalid coalesced Engram batch lane count".into());
        }
        for ids in lane_ids {
            validate_row_ids(planes, ids)?;
        }
        let begin = Instant::now();
        let priority = GatherPriority {
            sequence,
            layer: self.priority_layer,
        };
        let result = match &mut self.data {
            Data::Cached(reader) => reader.gather_batch_into_lanes(planes, lane_ids, lane_outputs),
            Data::Disk(disk) => {
                let [weights, scales] = planes.map(|plane| plane.row_bytes);
                let mut offsets = [0usize; 17];
                let mut total_rows = 0usize;
                for (lane, (ids, out)) in lane_ids.iter().zip(lane_outputs.iter()).enumerate() {
                    let expected_w = ids
                        .len()
                        .checked_mul(weights)
                        .ok_or("Engram host delivery size overflow")?;
                    let expected_s = ids
                        .len()
                        .checked_mul(scales)
                        .ok_or("Engram host delivery size overflow")?;
                    if out.weights.len() != expected_w || out.scales.len() != expected_s {
                        return Err("Engram staging size differs from row count".into());
                    }
                    total_rows = total_rows
                        .checked_add(ids.len())
                        .ok_or("Engram coalesced batch row count overflow")?;
                    offsets[lane + 1] = total_rows;
                }
                let lane_offsets = &offsets[..=lane_ids.len()];
                let mut reqs: Vec<(i64, usize)> = Vec::with_capacity(total_rows);
                for (lane, (ids, out)) in lane_ids.iter().zip(lane_outputs.iter_mut()).enumerate() {
                    let base = lane_offsets[lane];
                    for (row, &id) in ids.iter().enumerate() {
                        if id < 0 {
                            out.weights[row * weights..(row + 1) * weights].fill(0);
                            out.scales[row * scales..(row + 1) * scales].fill(0);
                        } else {
                            reqs.push((id, base + row));
                        }
                    }
                }
                if !reqs.is_empty() {
                    reqs.sort_unstable_by_key(|&(id, _)| id);
                    let mut unique_ids = Vec::with_capacity(reqs.len());
                    let mut groups = Vec::with_capacity(reqs.len());
                    let mut start = 0;
                    while start < reqs.len() {
                        let id = reqs[start].0;
                        let end = start + reqs[start..].partition_point(|&(next, _)| next == id);
                        unique_ids.push(id);
                        groups.push((start, end));
                        start = end;
                    }
                    let count = unique_ids.len();
                    let mut scratch = vec![0u8; count * (weights + scales)];
                    disk.gather(planes, &unique_ids, &mut scratch)?;
                    for (index, &(g_start, g_end)) in groups.iter().enumerate() {
                        let w = &scratch[index * weights..(index + 1) * weights];
                        let s = &scratch[count * weights + index * scales
                            ..count * weights + (index + 1) * scales];
                        for &(_, flat_row) in &reqs[g_start..g_end] {
                            let (lane, row) = locate_lane_row(lane_offsets, flat_row);
                            lane_outputs[lane].weights[row * weights..(row + 1) * weights]
                                .copy_from_slice(w);
                            lane_outputs[lane].scales[row * scales..(row + 1) * scales]
                                .copy_from_slice(s);
                        }
                    }
                }
                Ok(false)
            }
            Data::Ram(data) => {
                let [weights, scales] = planes.map(|plane| plane.row_bytes);
                for (ids, out) in lane_ids.iter().zip(lane_outputs.iter_mut()) {
                    if out.weights.len() != ids.len() * weights
                        || out.scales.len() != ids.len() * scales
                    {
                        return Err("Engram staging size differs from row count".into());
                    }
                    gather_resident_pair_slices(
                        &data[0],
                        weights,
                        &data[1],
                        scales,
                        ids,
                        out.weights,
                        out.scales,
                        self.gather_threads,
                        priority,
                        self.preemptible,
                    );
                }
                Ok(false)
            }
        };
        self.stats
            .gathers
            .fetch_add(lane_ids.len() as u64, Ordering::Relaxed);
        self.stats.gather_ns.fetch_add(
            begin.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            Ordering::Relaxed,
        );
        result
    }

    /// Fetch missing advisory row IDs into the host row cache without staging GPU output.
    pub fn warm(&mut self, planes: &[Plane; 2], ids: &[i64]) -> Result<usize> {
        let Data::Cached(reader) = &mut self.data else {
            return Ok(0);
        };
        match reader.warm(planes, ids) {
            Ok(loaded) => Ok(loaded),
            Err(error) => {
                self.stats.prefetch_errors.fetch_add(1, Ordering::Relaxed);
                Err(error)
            }
        }
    }

    pub fn clear_pending_commit(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.clear_pending_commit();
        }
    }

    /// Insert misses fetched by the preceding successful [`Self::gather_into_output`]
    /// into the host row cache without adding to `flare_engram_gather_nanoseconds_total`.
    pub fn commit_misses(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.commit_misses();
        }
    }

    #[cfg(test)]
    pub(super) fn truncate_cache_payload_for_test(&mut self) {
        if let Data::Cached(reader) = &mut self.data {
            reader.cache.truncate_payload_for_test();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;

    #[test]
    fn gather_fan_out_follows_bytes_and_the_configured_cap() {
        // The 64 KiB scale plane and decode-sized weight gathers stay on the calling thread.
        assert_eq!(gather_threads(64 << 10, 16), 1);
        assert_eq!(gather_threads(8 * 256, 16), 1);
        // A 2 MiB prefill gather fans out, bounded by the configured thread count.
        assert_eq!(gather_threads(2 << 20, 16), 16);
        assert_eq!(gather_threads(2 << 20, 4), 4);
        assert_eq!(gather_threads(1 << 20, 16), 8);
        // A zero cap never divides by zero or disables the copy.
        assert_eq!(gather_threads(2 << 20, 0), 1);
        // 18K-token prefill L1 Engram gather (~9 MiB) scales to 36 threads on 48-thread CPUs.
        assert_eq!(gather_threads(9 << 20, 36), 36);
    }

    #[test]
    fn parse_gather_threads_defaults_to_36_and_honors_env_override_bounded_by_cpus() {
        assert_eq!(parse_gather_threads(None, 48), 36);
        assert_eq!(parse_gather_threads(Some(""), 48), 36);
        assert_eq!(parse_gather_threads(None, 16), 16);
        assert_eq!(parse_gather_threads(None, 0), 1);
        assert_eq!(parse_gather_threads(Some("24"), 48), 24);
        assert_eq!(parse_gather_threads(Some("42"), 48), 42);
        // Clamped by available_parallelism even when override is larger.
        assert_eq!(parse_gather_threads(Some("42"), 32), 32);
        // Invalid or out-of-range values fall back to default.
        assert_eq!(parse_gather_threads(Some("0"), 48), 36);
        assert_eq!(parse_gather_threads(Some("999"), 48), 36);
        assert_eq!(parse_gather_threads(Some("bad"), 48), 36);
    }

    #[test]
    fn fused_copy_rows_is_bit_exact_across_decode_and_prefill_shapes() {
        let rows = 512usize;
        for (w_row, s_row) in [(256usize, 8usize), (128, 8), (80, 10), (256, 16)] {
            let weights: Vec<u8> = (0..rows * w_row)
                .map(|i| (i.wrapping_mul(37).wrapping_add(i >> 7)) as u8)
                .collect();
            let scales: Vec<u8> = (0..rows * s_row)
                .map(|i| (i.wrapping_mul(73).wrapping_add(11)) as u8)
                .collect();
            for count in [0usize, 1, 4, 8, 15, 16, 64, 600] {
                let ids: Vec<i64> = (0..count)
                    .map(|i| {
                        if i % 7 == 0 {
                            -1
                        } else if i % 11 == 0 {
                            0
                        } else if i % 13 == 0 {
                            (rows - 1) as i64
                        } else {
                            ((i * 197 + 13) % rows) as i64
                        }
                    })
                    .collect();
                let mut exp_w = vec![0x5Au8; count * w_row];
                let mut exp_s = vec![0xA5u8; count * s_row];
                gather_resident_slice(&weights, w_row, &ids, &mut exp_w);
                gather_resident_slice(&scales, s_row, &ids, &mut exp_s);

                let mut act_w = vec![0xCCu8; count * w_row];
                let mut act_s = vec![0x33u8; count * s_row];
                copy_rows_fused(&weights, w_row, &scales, s_row, &ids, &mut act_w, &mut act_s);
                assert_eq!(act_w, exp_w, "weight mismatch for ({w_row}, {s_row}) count={count}");
                assert_eq!(act_s, exp_s, "scale mismatch for ({w_row}, {s_row}) count={count}");
            }
        }
    }

    #[test]
    fn resident_scales_preserve_bytes_and_cache_hits_without_reading_the_scale_file() {
        for (weight_row_bytes, scale_row_bytes) in [(256, 8), (80, 10), (128, 8), (128, 16)] {
            check_resident_scale_rows(weight_row_bytes, scale_row_bytes);
        }
    }

    fn check_resident_scale_rows(weight_row_bytes: usize, scale_row_bytes: usize) {
        let root = std::env::temp_dir().join(format!("helios-engram-scales-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let rows = 4097;
        let planes = [
            Plane { file: 0, offset: 4093, nbytes: rows * weight_row_bytes, row_bytes: weight_row_bytes },
            Plane { file: 1, offset: 4093, nbytes: rows * scale_row_bytes, row_bytes: scale_row_bytes },
        ];
        let row_bytes = weight_row_bytes + scale_row_bytes;
        let data: Vec<Vec<u8>> = planes.iter().map(|plane| {
            (0..plane.offset as usize + plane.nbytes).map(|i| (i * 19 + i / 257) as u8).collect()
        }).collect();
        for cache in [0, 65536] {
            let mut files = Vec::new();
            for (i, bytes) in data.iter().enumerate() {
                let path = root.join(i.to_string());
                std::fs::write(&path, bytes).unwrap();
                files.push(Arc::new(open_file(&path).unwrap()));
            }
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(&files, &planes, false, cache, 8, stats.clone(), 1, true).unwrap();
            assert_eq!(stats.resident_scale_bytes.load(Ordering::Relaxed), planes[1].resident_bytes().unwrap() as u64);
            OpenOptions::new().write(true).open(root.join("1")).unwrap().set_len(0).unwrap();
            for ids in [vec![0, 4096, -1, 0], vec![4096, 0, -1, 0], vec![17, -1, 19]] {
                let mut expected = Vec::new();
                for (plane, bytes) in planes.iter().zip(&data) {
                    for &id in &ids {
                        if id < 0 {
                            expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                        } else {
                            let start = plane.offset as usize + id as usize * plane.row_bytes;
                            expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                        }
                    }
                }
                let mut output = vec![0xa5; expected.len()];
                reader.gather(&planes, &ids, &mut output).unwrap();
                assert_eq!(output, expected);
            }
            assert!(stats.disk_reads.load(Ordering::Relaxed) > 0);
            if cache > 0 {
                assert_eq!(stats.hits.load(Ordering::Relaxed), 2);
                assert_eq!(stats.misses.load(Ordering::Relaxed), 4);
                let reads = stats.disk_reads.load(Ordering::Relaxed);
                reader.gather(&planes, &[17, 19], &mut vec![0; row_bytes * 2]).unwrap();
                assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads);
            }
            assert!(reader.gather(&planes, &[rows as i64], &mut vec![0; row_bytes]).is_err());
            assert!(reader.gather(&planes, &[-2], &mut vec![0; row_bytes]).is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(target_os = "linux")]
    fn unsealed_resident_file() -> File {
        let descriptor = unsafe {
            libc::memfd_create(
                c"helios-resident-seal-test".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        assert!(descriptor >= 0);
        let file = unsafe { File::from_raw_fd(descriptor) };
        file.set_len(BLOCK as u64).unwrap();
        file
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn resident_sealing_waits_for_unmapped_pages_held_by_io() {
        use std::io::Read;
        use std::sync::mpsc::{self, RecvTimeoutError};
        use std::time::Duration;

        let file = unsealed_resident_file();
        let mapping = ResidentMapping::new(&file, BLOCK, true).unwrap();
        unsafe { std::ptr::write_bytes(mapping.address as *mut u8, 0x39, BLOCK) };
        let mut descriptors = [-1; 2];
        assert_eq!(
            unsafe { libc::pipe2(descriptors.as_mut_ptr(), libc::O_CLOEXEC) },
            0
        );
        let mut reader = unsafe { File::from_raw_fd(descriptors[0]) };
        let writer = unsafe { File::from_raw_fd(descriptors[1]) };
        let vector = libc::iovec {
            iov_base: mapping.address as *mut libc::c_void,
            iov_len: BLOCK,
        };
        assert_eq!(
            unsafe { libc::vmsplice(writer.as_raw_fd(), &vector, 1, 0) },
            BLOCK as isize
        );
        drop(mapping);
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, RESIDENT_SEALS) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EBUSY)
        );

        std::thread::scope(|scope| {
            let (send, receive) = mpsc::channel();
            let file = &file;
            scope.spawn(move || send.send(seal_resident(file)).unwrap());
            // The I/O reference remains live beyond the kernel's initial pin wait.
            assert!(matches!(
                receive.recv_timeout(Duration::from_millis(250)),
                Err(RecvTimeoutError::Timeout)
            ));
            let mut bytes = [0; BLOCK];
            reader.read_exact(&mut bytes).unwrap();
            assert_eq!(bytes, [0x39; BLOCK]);
            receive.recv_timeout(Duration::from_secs(2)).unwrap().unwrap();
        });
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) } & RESIDENT_SEALS,
            RESIDENT_SEALS
        );
        assert!(file.set_len(1).is_err());
        let value = 0u8;
        assert_eq!(
            unsafe { libc::pwrite(file.as_raw_fd(), (&value as *const u8).cast(), 1, 0) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EPERM)
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn resident_sealing_rejects_a_retained_writable_mapping() {
        let file = unsealed_resident_file();
        let initial_seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        let mapping = ResidentMapping::new(&file, BLOCK, true).unwrap();
        assert!(seal_resident(&file).is_err());
        assert_eq!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) },
            initial_seals
        );
        drop(mapping);
        seal_resident(&file).unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn resident_future_write_seal_retains_readonly_mapping_and_is_accepted_by_from_shared() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-future-seal-{}.bin",
            std::process::id()
        ));
        let payload: Vec<u8> = (0..(BLOCK * 2)).map(|i| (i * 17 + 3) as u8).collect();
        std::fs::write(&path, &payload).unwrap();
        let file = open_file(&path).unwrap();
        let plane = Plane {
            file: 0,
            offset: 0,
            nbytes: payload.len(),
            row_bytes: 64,
        };
        let loaded_bytes = std::sync::atomic::AtomicU64::new(0);
        let resident = Resident::load_with_progress(&file, plane, Some(&loaded_bytes)).unwrap();
        assert_eq!(loaded_bytes.load(Ordering::Relaxed) as usize, plane.resident_bytes().unwrap());
        assert_eq!(resident.bytes(), payload.as_slice());

        let raw_fd = resident.descriptor().expect("memfd descriptor");
        let seals = unsafe { libc::fcntl(raw_fd, libc::F_GET_SEALS) };
        assert!(has_resident_seals(seals));
        assert_eq!(seals & RESIDENT_FUTURE_SEALS, RESIDENT_FUTURE_SEALS);

        // `pwrite` is blocked by F_SEAL_FUTURE_WRITE.
        let value = 0u8;
        assert_eq!(
            unsafe { libc::pwrite(raw_fd, (&value as *const u8).cast(), 1, 0) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EPERM)
        );

        // Another rank sharing the same memfd can reopen it via `from_shared`.
        let dup_fd = unsafe { libc::fcntl(raw_fd, libc::F_DUPFD_CLOEXEC, 0) };
        assert!(dup_fd >= 0);
        let shared = Resident::from_shared(unsafe { File::from_raw_fd(dup_fd) }, plane).unwrap();
        assert_eq!(shared.bytes(), payload.as_slice());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    #[cfg(unix)]
    fn shared_resident_rows_are_readable_without_first_access_page_faults() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-populated-{}.bin",
            std::process::id()
        ));
        let rows = 65536;
        let second = rows * 256;
        let bytes: Vec<_> = (0..second + rows * 8)
            .map(|i| (i * 19 + i / 7) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: 0,
                nbytes: second,
                row_bytes: 256,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 8,
                row_bytes: 8,
            },
        ];
        let file = open_file(&path).unwrap();
        let original = planes.map(|plane| Arc::new(Resident::load(&file, plane).unwrap()));
        let shared = std::array::from_fn(|i| {
            Arc::new(
                Resident::from_shared(original[i].file.as_ref().unwrap().try_clone().unwrap(), planes[i]).unwrap(),
            )
        });
        std::fs::remove_file(path).unwrap();
        let ids: Vec<_> = (0..128).map(|i| ((i * 509 + 17) % rows) as i64).collect();
        let mut output = vec![0; ids.len() * 264];
        let mut expected = Vec::with_capacity(output.len());
        for plane in &planes {
            for &id in &ids {
                let first = plane.offset as usize + id as usize * plane.row_bytes;
                expected.extend_from_slice(&bytes[first..first + plane.row_bytes]);
            }
        }
        for data in [original, shared] {
            let mut reader = Reader::resident(data, Arc::default());
            // Prime the copy code and output storage without touching the selected table pages.
            reader.gather(&planes, &[0], &mut output[..264]).unwrap();
            output.fill(0xA5);
            let mut before = unsafe { std::mem::zeroed::<libc::rusage>() };
            let mut after = unsafe { std::mem::zeroed::<libc::rusage>() };
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut before) },
                0
            );
            reader.gather(&planes, &ids, &mut output).unwrap();
            assert_eq!(
                unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut after) },
                0
            );
            assert_eq!(
                after.ru_minflt, before.ru_minflt,
                "row gathering faulted resident pages"
            );
            assert_eq!(after.ru_majflt, before.ru_majflt);
            assert_eq!(output, expected);
        }
    }

    #[test]
    #[cfg(unix)]
    fn shared_resident_plane_outlives_source_and_loader_and_rejects_mutation() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-shared-{}.bin", std::process::id()));
        let bytes: Vec<_> = (0..12345).map(|i| (i * 19 + i / 7) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let plane = Plane {
            file: 0,
            offset: 97,
            nbytes: 8192,
            row_bytes: 128,
        };
        let original = Resident::load(&open_file(&path).unwrap(), plane).unwrap();
        let peer = Resident::from_shared(original.file.as_ref().unwrap().try_clone().unwrap(), plane).unwrap();
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            original.file.as_ref().unwrap().metadata().unwrap().ino(),
            peer.file.as_ref().unwrap().metadata().unwrap().ino()
        );
        assert!(original.file.as_ref().unwrap().set_len(1).is_err());
        let value = 255u8;
        assert_eq!(
            unsafe { libc::pwrite(original.descriptor().unwrap(), (&value as *const u8).cast(), 1, 97) },
            -1
        );
        let wrong = Plane {
            nbytes: plane.nbytes + BLOCK,
            ..plane
        };
        assert!(Resident::from_shared(original.file.as_ref().unwrap().try_clone().unwrap(), wrong).is_err());
        std::fs::remove_file(path).unwrap();
        drop(original);
        assert_eq!(peer.bytes(), &bytes[97..97 + 8192]);
    }

    #[test]
    fn resident_load_covers_parallel_chunks_and_rejects_truncated_planes() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-bulk-{}.bin", std::process::id()));
        let rows = LOAD_CHUNK * 5 / 80 + 1;
        let first = 123;
        let second = first + rows * 80 + 37;
        let bytes: Vec<_> = (0..second + rows * 10)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 80,
                row_bytes: 80,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 10,
                row_bytes: 10,
            },
        ];
        let file = open_file(&path).unwrap();
        for plane in planes {
            let data = Resident::load(&file, plane).unwrap();
            let begin = plane.offset as usize;
            assert_eq!(data.bytes(), &bytes[begin..begin + plane.nbytes]);
        }
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len((first + LOAD_CHUNK + 17) as u64)
            .unwrap();
        assert!(
            Resident::load(&file, planes[0])
                .err()
                .unwrap()
                .to_string()
                .contains("requires")
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn private_planes_match_shared_planes_and_are_read_only() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-private-{}.bin", std::process::id()));
        let rows = LOAD_CHUNK * 3 / 96 + 5;
        let first = 4096 + 77;
        let second = first + rows * 96 + 13;
        let bytes: Vec<_> = (0..second + rows * 12)
            .map(|i| (i * 31 + i / 101) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane { file: 0, offset: first as u64, nbytes: rows * 96, row_bytes: 96 },
            Plane { file: 0, offset: second as u64, nbytes: rows * 12, row_bytes: 12 },
        ];
        let file = open_file(&path).unwrap();
        let shared = planes.map(|plane| Arc::new(load_resident(&file, plane, false).unwrap()));
        let private = planes.map(|plane| Arc::new(load_resident(&file, plane, true).unwrap()));
        for (plane, (shared, private)) in planes.iter().zip(shared.iter().zip(&private)) {
            let begin = plane.offset as usize;
            assert_eq!(private.bytes(), &bytes[begin..begin + plane.nbytes]);
            assert_eq!(private.bytes(), shared.bytes());
            assert!(shared.descriptor().is_some());
            assert!(private.descriptor().is_none());
            // Read-only private mapping without huge pages (VmFlags `nh`).
            let start = private.storage.address;
            let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
            let mut lines = smaps.lines().skip_while(|line| {
                let range = line.split_whitespace().next().unwrap_or("");
                let Some((low, high)) = range.split_once('-') else { return true };
                match (usize::from_str_radix(low, 16), usize::from_str_radix(high, 16)) {
                    (Ok(low), Ok(high)) => !(low <= start && start < high),
                    _ => true,
                }
            });
            let header = lines.next().expect("private plane mapping");
            assert_eq!(header.split_whitespace().nth(1).unwrap(), "r--p", "{header}");
            let flags = lines.find(|line| line.starts_with("VmFlags:")).unwrap();
            assert!(flags.split_whitespace().any(|flag| flag == "nh"), "{flags}");
        }
        // Gathers over private planes return the same rows as over shared planes.
        let ids: Vec<_> = (0..300).map(|i| ((i * 7919 + 3) % rows) as i64).chain([-1]).collect();
        let row = 96 + 12;
        let mut expected = vec![0; ids.len() * row];
        let mut actual = vec![0xA5; ids.len() * row];
        Reader::resident(shared, Arc::default()).gather(&planes, &ids, &mut expected).unwrap();
        Reader::resident(private, Arc::default()).gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        // A truncated source fails the private load as it fails the shared one.
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len((first + LOAD_CHUNK + 17) as u64)
            .unwrap();
        assert!(
            load_resident(&file, planes[0], true)
                .err()
                .unwrap()
                .to_string()
                .contains("requires")
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn load_reader_count_parses_and_falls_back() {
        assert_eq!(parse_load_readers(None), LOAD_READERS);
        assert_eq!(parse_load_readers(Some("")), LOAD_READERS);
        assert_eq!(parse_load_readers(Some(" 16 ")), 16);
        assert_eq!(parse_load_readers(Some("64")), 64);
        for bad in ["0", "65", "-1", "eight"] {
            assert_eq!(parse_load_readers(Some(bad)), LOAD_READERS, "{bad}");
        }
    }

    #[test]
    fn plane_reads_are_identical_for_any_reader_count() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-readers-{}.bin", std::process::id()));
        let bytes: Vec<_> = (0..LOAD_CHUNK * 9 + 4321).map(|i| (i * 7 + i / 4099) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let plane = Plane { file: 0, offset: 513, nbytes: LOAD_CHUNK * 9, row_bytes: 64 };
        let file = open_file(&path).unwrap();
        let extent = plane.resident_bytes().unwrap();
        let required = 513 + plane.nbytes;
        for readers in [1, 3, 4, 16, 64] {
            let buffer = Aligned::new(extent).unwrap();
            Resident::read_plane(&file, plane, buffer.0, extent, required, readers, None).unwrap();
            let view = unsafe { std::slice::from_raw_parts((buffer.0 + 513) as *const u8, plane.nbytes) };
            assert_eq!(view, &bytes[513..513 + plane.nbytes], "{readers} readers");
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn warm_rows_avoid_disk_and_failed_misses_never_enter_the_cache() {
        let path =
            std::env::temp_dir().join(format!("helios-engram-cache-{}.bin", std::process::id()));
        let rows = 128;
        let first = 4093;
        let second = first + rows * 80 + 7;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 80,
                row_bytes: 80,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 10,
                row_bytes: 10,
            },
        ];
        let stats = Arc::new(Stats::default());
        let mut reader = Reader::open(&path, &planes, false, 65536, 32, stats.clone()).unwrap();
        assert!(stats.cache_bytes.load(Ordering::Relaxed) <= 65536);
        fn check(reader: &mut Reader, planes: &[Plane; 2], bytes: &[u8], ids: &[i64]) {
            let mut expected = Vec::new();
            for plane in planes {
                for &id in ids {
                    if id < 0 {
                        expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                    } else {
                        let start = plane.offset as usize + id as usize * plane.row_bytes;
                        expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                    }
                }
            }
            let mut output = vec![0xa5; ids.len() * 90];
            reader.gather(planes, ids, &mut output).unwrap();
            assert_eq!(output, expected);
        }
        check(&mut reader, &planes, &bytes, &[2, 9, 2, -1, 17]);
        assert_eq!(stats.misses.load(Ordering::Relaxed), 3);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 3);
        let reads = stats.disk_reads.load(Ordering::Relaxed);
        assert!(reads > 0);
        check(&mut reader, &planes, &bytes, &[17, 9, -1, 2, 17]);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 3);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads);
        assert!(reader.gather(&planes, &[128], &mut [0; 90]).is_err());
        assert!(reader.gather(&planes, &[-2], &mut [0; 90]).is_err());
        assert!(reader.gather(&planes, &[2; 33], &mut [0; 33 * 90]).is_err());
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        check(&mut reader, &planes, &bytes, &[9, 2]);
        assert!(reader.gather(&planes, &[20], &mut [0; 90]).is_err());
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 3);
        std::fs::write(&path, &bytes).unwrap();
        check(&mut reader, &planes, &bytes, &[20]);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 4);
        std::fs::remove_file(path).unwrap();
    }

    /// TP3 fork (perf/engram-readahead).
    #[test]
    fn read_ahead_warms_the_cache_so_the_gather_reads_no_disk_and_other_readers_do_nothing() {
        let path = std::env::temp_dir().join(format!("helios-engram-ahead-{}.bin", std::process::id()));
        let rows = 256;
        let second = rows * 80 + 3;
        let bytes: Vec<u8> = (0..second + rows * 10).map(|i| (i * 7 + i / 131) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane { file: 0, offset: 0, nbytes: rows * 80, row_bytes: 80 },
            Plane { file: 0, offset: second as u64, nbytes: rows * 10, row_bytes: 10 },
        ];
        let expected = |ids: &[i64]| {
            let mut out = Vec::new();
            for plane in &planes {
                for &id in ids {
                    let start = plane.offset as usize + id as usize * plane.row_bytes;
                    out.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
            out
        };
        // RAM-resident and uncached disk readers cannot keep rows: no work, no disk reads.
        for resident in [true, false] {
            let stats = Arc::new(Stats::default());
            let mut other = Reader::open(&path, &planes, resident, 0, 64, stats.clone()).unwrap();
            assert!(!other.caches_rows());
            assert_eq!(other.prefetch(&planes, &[1, 2, 3]).unwrap(), 0);
            assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 0);
        }
        let stats = Arc::new(Stats::default());
        let mut reader = Reader::open(&path, &planes, false, 1 << 20, 64, stats.clone()).unwrap();
        assert!(reader.caches_rows());
        // Duplicates, negatives and rows outside the table are skipped without an error.
        let loaded = reader.prefetch(&planes, &[40, 7, 40, -1, 9999, 200, 7]).unwrap();
        assert_eq!(loaded, 3);
        assert_eq!(stats.read_ahead_loaded.load(Ordering::Relaxed), 3);
        let reads = stats.disk_reads.load(Ordering::Relaxed);
        assert!(reads > 0);
        // Read-ahead is not a use: no hits or misses counted, no gather recorded.
        assert_eq!(stats.hits.load(Ordering::Relaxed) + stats.misses.load(Ordering::Relaxed), 0);
        assert_eq!(stats.gathers.load(Ordering::Relaxed), 0);
        let ids = [200, 7, 40, 7];
        let mut output = vec![0; ids.len() * 90];
        reader.gather(&planes, &ids, &mut output).unwrap();
        assert_eq!(output, expected(&ids));
        assert_eq!(stats.misses.load(Ordering::Relaxed), 0);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 3);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads, "the gather went to disk");
        // Resident rows are pinned rather than read again.
        assert_eq!(reader.prefetch(&planes, &[7, 40]).unwrap(), 0);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn disk_and_ram_gather_identical_rows_across_unaligned_planes() {
        let path = std::env::temp_dir().join(format!("helios-engram-{}.bin", std::process::id()));
        let rows = 4097;
        let first = 4093;
        let second = first + rows * 256 + 7;
        let bytes: Vec<_> = (0..second + rows * 8)
            .map(|i| (i * 13 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 256,
                row_bytes: 256,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 8,
                row_bytes: 8,
            },
        ];
        let ids: Vec<_> = (0..8192)
            .map(|i| {
                if i % 19 == 0 {
                    -1
                } else {
                    (i * 101 % rows) as i64
                }
            })
            .collect();
        let mut expected = Vec::new();
        for plane in &planes {
            for id in &ids {
                if *id == -1 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let offset = plane.offset as usize + *id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[offset..offset + plane.row_bytes]);
                }
            }
        }
        for (resident, cache_bytes) in [(false, 0), (true, 0), (false, 3 << 20)] {
            let mut reader = Reader::open(
                &path,
                &planes,
                resident,
                cache_bytes,
                ids.len(),
                Arc::default(),
            )
            .unwrap();
            for _ in 0..3 {
                let mut actual = vec![0xA5; expected.len()];
                reader.gather(&planes, &ids, &mut actual).unwrap();
                assert_eq!(actual, expected);
            }
            assert!(
                reader
                    .gather(&planes, &[rows as i64], &mut [0; 264])
                    .is_err()
            );
        }
        let mut reader = Reader::open(&path, &planes, false, 0, ids.len(), Arc::default()).unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        assert!(reader.gather(&planes, &[100], &mut [0; 264]).is_err());
        std::fs::remove_file(&path).unwrap();
    }
    #[test]
    fn equal_offsets_in_separate_files_never_coalesce() {
        let root = std::env::temp_dir().join(format!("helios-engram-files-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: 4093,
                nbytes: 80 * 128,
                row_bytes: 80,
            },
            Plane {
                file: 1,
                offset: 4093,
                nbytes: 10 * 128,
                row_bytes: 10,
            },
        ];
        let mut files = Vec::new();
        for (i, plane) in planes.iter().enumerate() {
            let path = root.join(i.to_string());
            std::fs::write(
                &path,
                vec![i as u8 + 1; plane.offset as usize + plane.nbytes],
            )
            .unwrap();
            files.push(Arc::new(open_file(&path).unwrap()));
        }
        for (resident, cache) in [(false, 0), (false, 65536), (true, 0)] {
            let mut reader =
                Reader::from_files(&files, &planes, resident, cache, 16, Arc::default(), 1, false).unwrap();
            for _ in 0..3 {
                let mut output = vec![0xa5; 4 * 90];
                reader
                    .gather(&planes, &[17, 2, -1, 17], &mut output)
                    .unwrap();
                assert_eq!(&output[..80], &[1; 80]);
                assert_eq!(&output[160..240], &[0; 80]);
                assert_eq!(&output[320..340], &[2; 20]);
                assert_eq!(&output[340..350], &[0; 10]);
                assert_eq!(&output[350..360], &[2; 10]);
            }
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn parallel_resident_gather_matches_sequential_with_padding_rows() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-parallel-ram-{}.bin",
            std::process::id()
        ));
        let rows = 8192;
        let first = 123;
        let second = first + rows * 256 + 17;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 31 + i / 127) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 256,
                row_bytes: 256,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 8,
                row_bytes: 8,
            },
        ];
        let ids: Vec<i64> = (0..PARALLEL_GATHER_MIN_ROWS * 3 + 77)
            .map(|i| {
                if i % 23 == 0 {
                    -1
                } else {
                    ((i * 197 + 13) % rows) as i64
                }
            })
            .collect();
        let mut expected = vec![0u8; ids.len() * 264];
        let file = open_file(&path).unwrap();
        let resident = planes.map(|plane| Arc::new(Resident::load(&file, plane).unwrap()));
        gather_resident_slice(
            resident[0].bytes(),
            256,
            &ids,
            &mut expected[..ids.len() * 256],
        );
        gather_resident_slice(
            resident[1].bytes(),
            8,
            &ids,
            &mut expected[ids.len() * 256..],
        );
        let mut reader = Reader::open(&path, &planes, true, 0, ids.len(), Arc::default()).unwrap();
        let mut actual = vec![0xA5u8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn parallel_cached_hit_gather_matches_disk_across_padding_and_duplicates() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-parallel-cache-{}.bin",
            std::process::id()
        ));
        let rows = 4096;
        let first = 4093;
        let second = first + rows * 256 + 11;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 17 + i / 131) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 256,
                row_bytes: 256,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 8,
                row_bytes: 8,
            },
        ];
        // Exceed PARALLEL_GATHER_MIN_ROWS unique cached hits with duplicates and -1 padding.
        let ids: Vec<i64> = (0..PARALLEL_GATHER_MIN_ROWS * 2 + 113)
            .map(|i| {
                if i % 29 == 0 {
                    -1
                } else {
                    ((i * 37) % 3072) as i64
                }
            })
            .collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in &planes {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let stats = Arc::new(Stats::default());
        let mut reader =
            Reader::open(&path, &planes, false, 64 << 20, ids.len(), stats.clone()).unwrap();
        // Warm cache on first pass so the follow-up gather exercises parallel copy_cached_hits.
        let mut warm = vec![0u8; expected.len()];
        reader.gather(&planes, &ids, &mut warm).unwrap();
        assert_eq!(warm, expected);
        let hits_before = stats.hits.load(Ordering::Relaxed);
        let mut actual = vec![0x5Au8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert!(
            stats.hits.load(Ordering::Relaxed) - hits_before >= PARALLEL_GATHER_MIN_ROWS as u64
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn parallel_unix_disk_workers_preserve_rows_and_propagate_truncation() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-unix-workers-{}.bin",
            std::process::id()
        ));
        // Space rows more than CHUNK (64 KiB) apart so reads cannot coalesce below DEPTH (128).
        let rows = 48000;
        let first = 4093;
        let second = first + rows * 256 + 7;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 19 + i / 257) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 256,
                row_bytes: 256,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 8,
                row_bytes: 8,
            },
        ];
        // Stride 300 rows = 76.8 KiB (> 64 KiB CHUNK), producing 150+ distinct disk reads (> DEPTH).
        let ids: Vec<i64> = (0..160)
            .flat_map(|i| {
                let row = (i * 300) as i64;
                if i % 13 == 0 {
                    vec![-1, row, row]
                } else {
                    vec![row]
                }
            })
            .collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in &planes {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let files = [Arc::new(open_file(&path).unwrap())];
        for workers in [1, 2, 4, 8] {
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(
                &files,
                &planes,
                false,
                0,
                ids.len(),
                stats.clone(),
                workers,
                false,
            )
            .unwrap();
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected, "worker count {workers} corrupted rows");
            assert!(stats.disk_reads.load(Ordering::Relaxed) > DEPTH as u64);
        }
        assert!(Reader::from_files(&files, &planes, false, 0, ids.len(), Arc::default(), 3, false).is_err());
        let mut reader =
            Reader::from_files(&files, &planes, false, 0, ids.len(), Arc::default(), 4, false)
                .unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        assert!(reader.gather(&planes, &ids, &mut vec![0u8; expected.len()]).is_err());
        // Restoring the file after mid-window truncation confirms the lane drained
        // every in-flight completion and recycled all slots cleanly.
        std::fs::write(&path, &bytes).unwrap();
        let mut recovered = vec![0xA5u8; expected.len()];
        reader.gather(&planes, &ids, &mut recovered).unwrap();
        assert_eq!(recovered, expected);
        reader.gather(&planes, &[], &mut []).unwrap();
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn unix_disk_multi_file_fixed_and_fd_fallback_recover_after_truncation() {
        let root = std::env::temp_dir().join(format!(
            "helios-engram-unix-multifile-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let rows = 4096;
        let width = 4109;
        let offset = 4093;
        let planes = std::array::from_fn(|file| Plane {
            file,
            offset: offset as u64,
            nbytes: rows * width,
            row_bytes: width,
        });
        let paths: Vec<_> = (0..2).map(|file| root.join(format!("{file}.bin"))).collect();
        let bytes: Vec<Vec<u8>> = (0..2)
            .map(|file| {
                (0..offset + rows * width)
                    .map(|i| ((i * 19 + i / 37 + file * 83) % 251) as u8)
                    .collect()
            })
            .collect();
        for (path, data) in paths.iter().zip(&bytes) {
            std::fs::write(path, data).unwrap();
        }
        // Stride 20 rows (~82 KiB > 64 KiB CHUNK) across 2 files yields > DEPTH distinct reads.
        let ids: Vec<i64> = (0..180)
            .map(|i| match i % 23 {
                0 => -1,
                1 => 20,
                _ => ((i * 20) % rows) as i64,
            })
            .collect();
        let check = |reader: &mut DiskReader, subset: &[i64]| {
            let mut expected = Vec::with_capacity(subset.len() * width * 2);
            for plane in planes {
                for &id in subset {
                    if id < 0 {
                        expected.extend(std::iter::repeat_n(0, width));
                    } else {
                        let start = offset + id as usize * width;
                        expected.extend_from_slice(&bytes[plane.file][start..start + width]);
                    }
                }
            }
            let mut guarded = vec![0xA5u8; expected.len() + 64];
            reader
                .gather(&planes, subset, &mut guarded[32..32 + expected.len()])
                .unwrap();
            assert_eq!(&guarded[32..32 + expected.len()], expected);
            assert!(
                guarded[..32]
                    .iter()
                    .chain(&guarded[32 + expected.len()..])
                    .all(|&b| b == 0xA5)
            );
        };
        let files: Vec<_> = paths
            .iter()
            .map(|path| Arc::new(open_file(path).unwrap()))
            .collect();
        let mut baseline_reads = None;
        for workers in [1, 2, 4, 8] {
            for force_raw_fd in [false, true] {
                let stats = Arc::new(Stats::default());
                let mut reader = DiskReader::from_files(&files, stats.clone(), workers).unwrap();
                if force_raw_fd {
                    for lane in &mut reader.lanes {
                        lane.set_fixed_files(false);
                    }
                }
                for count in [0, 1, 17, ids.len()] {
                    check(&mut reader, &ids[..count]);
                }
                let reads = stats.disk_reads.load(Ordering::Relaxed);
                assert!(reads > DEPTH as u64);
                if let Some(expected) = baseline_reads {
                    assert_eq!(reads, expected);
                } else {
                    baseline_reads = Some(reads);
                }
                OpenOptions::new()
                    .write(true)
                    .open(&paths[1])
                    .unwrap()
                    .set_len(0)
                    .unwrap();
                assert!(
                    reader
                        .gather(&planes, &ids, &mut vec![0u8; ids.len() * width * 2])
                        .is_err()
                );
                std::fs::write(&paths[1], &bytes[1]).unwrap();
                check(&mut reader, &ids);
                check(&mut reader, &[rows as i64 - 1, -1, 0]);
            }
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn advisory_warm_populates_row_cache_and_swallows_disk_errors_without_poisoning() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-warm-{}.bin",
            std::process::id()
        ));
        let rows = 128;
        let first = 4093;
        let second = first + rows * 80 + 7;
        let bytes: Vec<u8> = (0..second + rows * 10)
            .map(|i| (i * 23 + i / 97) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 80,
                row_bytes: 80,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 10,
                row_bytes: 10,
            },
        ];
        let stats = Arc::new(Stats::default());
        let mut reader = Reader::open(&path, &planes, false, 65536, 32, stats.clone()).unwrap();
        // Warm deduplicates, ignores out-of-range/negative sentinels, and loads misses into cache.
        let loaded = reader.warm(&planes, &[-1, 5, 19, 5, 999, 42]).unwrap();
        assert_eq!(loaded, 3);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 3);
        let reads_after_warm = stats.disk_reads.load(Ordering::Relaxed);
        assert!(reads_after_warm > 0);
        // Subsequent real gather hits 100% in RowCache with zero additional disk reads.
        let ids = [42, -1, 5, 19, 5];
        let mut expected = Vec::new();
        for plane in &planes {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let mut actual = vec![0x5Au8; expected.len()];
        reader.gather(&planes, &ids, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_warm);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 3);
        // A truncated file fails warm and bumps prefetch_errors without dropping warmed rows.
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        assert!(reader.warm(&planes, &[77]).is_err());
        assert_eq!(stats.prefetch_errors.load(Ordering::Relaxed), 1);
        let mut still_warm = vec![0u8; expected.len()];
        reader.gather(&planes, &ids, &mut still_warm).unwrap();
        assert_eq!(still_warm, expected);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn advisory_warm_chunks_past_max_rows_and_does_not_overcount_refused_admissions() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-warm-limits-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let weight_bytes = 64;
        let scale_bytes = 8;
        let first = 4096;
        let second = first + rows * weight_bytes;
        let bytes: Vec<u8> = (0..second + rows * scale_bytes)
            .map(|i| ((i * 13 + 7) % 251) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * weight_bytes,
                row_bytes: weight_bytes,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * scale_bytes,
                row_bytes: scale_bytes,
            },
        ];

        // Part 1: max_rows = 4, warm 10 distinct IDs — none are silently dropped.
        let stats = Arc::new(Stats::default());
        let mut reader = Reader::open(&path, &planes, false, 65536, 4, stats.clone()).unwrap();
        assert_eq!(reader.max_warm_rows(), 4);
        let many: Vec<i64> = (0..10).collect();
        let loaded = reader.warm(&planes, &many).unwrap();
        assert_eq!(loaded, 10);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 10);
        let reads_before = stats.disk_reads.load(Ordering::Relaxed);
        // Gather in 4-row batches should hit 100% in RowCache with zero extra disk reads.
        for chunk in many.chunks(4) {
            let mut out = vec![0u8; chunk.len() * (weight_bytes + scale_bytes)];
            reader.gather(&planes, chunk, &mut out).unwrap();
        }
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_before);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 10);

        // Part 2: Tiny 1-set (4-way) cache: once all 4 ways are pinned by advisory warm,
        // warming a 5th row is refused and must not inflate prefetch_rows_loaded.
        let row_bytes = weight_bytes + scale_bytes;
        let workspace = 4
            * (size_of::<(i64, usize)>()
                + size_of::<i64>()
                + size_of::<(usize, usize)>()
                + size_of::<(usize, usize, usize)>()
                + row_bytes)
            + size_of::<CachedReader>();
        let tiny_budget = workspace + 400;
        let tiny_stats = Arc::new(Stats::default());
        let mut tiny = Reader::open(&path, &planes, false, tiny_budget, 4, tiny_stats.clone()).unwrap();
        assert_eq!(tiny_stats.capacity_rows.load(Ordering::Relaxed), 4);
        assert_eq!(tiny.warm(&planes, &[0, 1, 2, 3]).unwrap(), 4);
        assert_eq!(tiny_stats.prefetch_rows_loaded.load(Ordering::Relaxed), 4);
        assert_eq!(tiny.warm(&planes, &[4]).unwrap(), 0);
        assert_eq!(tiny_stats.prefetch_rows_loaded.load(Ordering::Relaxed), 4);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn unix_unfixed_buffers_pread_fallback_and_lane_poisoning() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-unix-fallback-{}.bin",
            std::process::id()
        ));
        let rows = 512;
        let width = 256;
        let scale = 8;
        let first = 4093;
        let second = first + rows * width + 7;
        let bytes: Vec<u8> = (0..second + rows * scale)
            .map(|i| ((i * 29 + i / 41) % 251) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * width,
                row_bytes: width,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * scale,
                row_bytes: scale,
            },
        ];
        let ids: Vec<i64> = vec![-1, 0, 17, 17, 255, 511, -1, 63];
        let mut expected = Vec::new();
        for plane in &planes {
            for &id in &ids {
                if id < 0 {
                    expected.extend(std::iter::repeat_n(0, plane.row_bytes));
                } else {
                    let start = plane.offset as usize + id as usize * plane.row_bytes;
                    expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
                }
            }
        }
        let files = [Arc::new(open_file(&path).unwrap())];

        // Test unfixed buffers with both fixed_files=true and fixed_files=false.
        for fixed_files in [true, false] {
            let stats = Arc::new(Stats::default());
            let mut disk = DiskReader::from_files(&files, stats, 1).unwrap();
            disk.lanes[0].set_fixed_buffers(false);
            disk.lanes[0].set_fixed_files(fixed_files);
            let mut out = vec![0xAAu8; expected.len()];
            disk.gather(&planes, &ids, &mut out).unwrap();
            assert_eq!(out, expected);
            assert!(!disk.is_poisoned());
        }

        // Test pread fallback backend directly (as used when io_uring returns EPERM/ENOSYS/EINVAL).
        let stats = Arc::new(Stats::default());
        let mut pread_disk = DiskReader {
            lanes: vec![UnixLane::new_pread().unwrap()],
            files: files.to_vec(),
            fragments: Vec::new(),
            reads: Vec::new(),
            resident_scales: None,
            stats: stats.clone(),
        };
        let mut out = vec![0x55u8; expected.len()];
        pread_disk.gather(&planes, &ids, &mut out).unwrap();
        assert_eq!(out, expected);
        assert!(stats.disk_reads.load(Ordering::Relaxed) > 0);
        assert!(!pread_disk.is_poisoned());

        // Truncated file fails cleanly on pread backend without poisoning, then recovers.
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        assert!(pread_disk.gather(&planes, &ids, &mut vec![0u8; expected.len()]).is_err());
        assert!(!pread_disk.is_poisoned());
        std::fs::write(&path, &bytes).unwrap();
        let mut recovered = vec![0u8; expected.len()];
        pread_disk.gather(&planes, &ids, &mut recovered).unwrap();
        assert_eq!(recovered, expected);

        // InFlightPoisonGuard marks the lane poisoned if dropped with in_flight > 0, and
        // a poisoned lane refuses all future gathers immediately.
        let mut disk = DiskReader::from_files(&files, Arc::default(), 1).unwrap();
        assert!(!disk.is_poisoned());
        {
            let mut guard = InFlightPoisonGuard {
                poisoned: &mut disk.lanes[0].poisoned,
                in_flight: 1,
            };
            let _ = &mut guard.in_flight;
        }
        assert!(disk.is_poisoned());
        let err = disk
            .gather(&planes, &ids, &mut vec![0u8; expected.len()])
            .unwrap_err();
        assert!(err.to_string().contains("poisoned"), "{err}");

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn unix_disk_reader_fans_out_when_reads_exceed_single_lane_depth_below_total_depth() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-qd-fanout-{}.bin",
            std::process::id()
        ));
        let rows = 28000;
        let first = 4096;
        let second = first + rows * 256;
        let bytes: Vec<u8> = (0..second + rows * 8)
            .map(|i| (i * 17 + i / 251) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: first as u64,
                nbytes: rows * 256,
                row_bytes: 256,
            },
            Plane {
                file: 0,
                offset: second as u64,
                nbytes: rows * 8,
                row_bytes: 8,
            },
        ];
        // Stride 300 rows = 76.8 KiB (> 64 KiB CHUNK). With resident scales, 80 IDs
        // produce 80 reads: above lane_depth = 32 (workers = 4) and 16 (workers = 8),
        // yet <= DEPTH (128).
        let ids: Vec<i64> = (0..80).map(|i| (i * 300) as i64).collect();
        let mut expected = Vec::with_capacity(ids.len() * 264);
        for plane in &planes {
            for &id in &ids {
                let start = plane.offset as usize + id as usize * plane.row_bytes;
                expected.extend_from_slice(&bytes[start..start + plane.row_bytes]);
            }
        }
        let files = [Arc::new(open_file(&path).unwrap())];
        for workers in [2, 4, 8] {
            let stats = Arc::new(Stats::default());
            let mut reader = Reader::from_files(
                &files,
                &planes,
                false,
                0,
                ids.len(),
                stats.clone(),
                workers,
                true,
            )
            .unwrap();
            let mut actual = vec![0xA5u8; expected.len()];
            reader.gather(&planes, &ids, &mut actual).unwrap();
            assert_eq!(actual, expected, "worker count {workers} corrupted rows");
            assert_eq!(stats.disk_reads.load(Ordering::Relaxed), 80);
            // Helper lanes must have executed reads (their slot_read table was populated).
            if let Data::Disk(disk) = &reader.data {
                if matches!(disk.lanes[0].backend, UnixBackend::IoUring { .. }) {
                    let used_lanes = disk
                        .lanes
                        .iter()
                        .filter(|lane| match &lane.backend {
                            UnixBackend::IoUring { slot_read, .. } => {
                                slot_read.iter().any(|&idx| idx > 0)
                            }
                            UnixBackend::Pread { .. } => false,
                        })
                        .count();
                    let lane_depth = DEPTH / workers;
                    let expected_lanes = 80usize.div_ceil(lane_depth).min(workers);
                    assert_eq!(
                        used_lanes, expected_lanes,
                        "workers={workers} should fan out across {expected_lanes} lanes for 80 reads"
                    );
                }
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn sealed_resident_readonly_mapping_drops_write_capability_via_proc_reopen() {
        let file = unsealed_resident_file();
        {
            let writable = ResidentMapping::new(&file, BLOCK, true).unwrap();
            unsafe { std::ptr::write_bytes(writable.address as *mut u8, 0x5C, BLOCK) };
        }
        seal_resident(&file).unwrap();

        let ro = ResidentMapping::open_readonly_view(&file).unwrap();
        let flags = unsafe { libc::fcntl(ro.as_raw_fd(), libc::F_GETFL) };
        assert_eq!(flags & libc::O_ACCMODE, libc::O_RDONLY);

        let mapping = ResidentMapping::new(&file, BLOCK, false).unwrap();
        let slice = unsafe { std::slice::from_raw_parts(mapping.address as *const u8, BLOCK) };
        assert_eq!(slice, &[0x5C; BLOCK]);
        // Without VM_MAYWRITE, upgrading the mapping to PROT_WRITE fails with EACCES.
        let rc = unsafe {
            libc::mprotect(
                mapping.address as *mut libc::c_void,
                BLOCK,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        assert_eq!(rc, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EACCES)
        );
    }

    #[test]
    fn priority_dispatch_lock_preempts_queued_l14_for_l1_and_orders_sequences_fifo() {
        use std::sync::Mutex;
        use std::time::{Duration, Instant};

        let lock = Arc::new(PriorityDispatchLock::new());
        let order = Arc::new(Mutex::new(Vec::<(u64, u32, usize)>::new()));
        let holder = lock.acquire(GatherPriority { sequence: 1, layer: 1 });

        let wait_until_waiters = |expected: usize| {
            let deadline = Instant::now() + Duration::from_secs(5);
            while lock.waiter_count.load(Ordering::Acquire) < expected {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for {expected} priority dispatch waiters"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
        };

        let mut threads = Vec::new();
        // Queue 3 L14 waiters FIRST (simulating L14 stealing a plain Mutex ahead of L1-r2).
        for rank in 0..3 {
            let l = Arc::clone(&lock);
            let o = Arc::clone(&order);
            let expected = rank + 1;
            threads.push(std::thread::spawn(move || {
                let _g = l.acquire(GatherPriority { sequence: 1, layer: 14 });
                o.lock().unwrap().push((1, 14, rank));
            }));
            wait_until_waiters(expected);
        }
        // Queue a next-step L1 waiter (seq=2, layer=1): must NOT preempt current-step L14 (seq=1, layer=14).
        {
            let l = Arc::clone(&lock);
            let o = Arc::clone(&order);
            threads.push(std::thread::spawn(move || {
                let _g = l.acquire(GatherPriority { sequence: 2, layer: 1 });
                o.lock().unwrap().push((2, 1, 0));
            }));
            wait_until_waiters(4);
        }
        assert!(
            !lock.has_higher_priority_waiter(GatherPriority { sequence: 1, layer: 14 }),
            "seq=2 L1 must not appear higher priority than seq=1 L14"
        );
        // Now queue 3 L1 waiters for current step (seq=1, layer=1) AFTER all L14 waiters.
        for rank in 0..3 {
            let l = Arc::clone(&lock);
            let o = Arc::clone(&order);
            let expected = 5 + rank;
            threads.push(std::thread::spawn(move || {
                let _g = l.acquire(GatherPriority { sequence: 1, layer: 1 });
                o.lock().unwrap().push((1, 1, rank));
            }));
            wait_until_waiters(expected);
        }
        assert!(
            lock.has_higher_priority_waiter(GatherPriority { sequence: 1, layer: 14 }),
            "queued seq=1 L1 waiters must preempt seq=1 L14"
        );
        assert!(
            !lock.has_higher_priority_waiter(GatherPriority { sequence: 1, layer: 1 }),
            "no waiter has strictly higher priority than seq=1 L1"
        );

        drop(holder);
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(lock.waiter_count.load(Ordering::Acquire), 0);
        assert_eq!(
            *order.lock().unwrap(),
            vec![
                (1, 1, 0),
                (1, 1, 1),
                (1, 1, 2),
                (1, 14, 0),
                (1, 14, 1),
                (1, 14, 2),
                (2, 1, 0),
            ]
        );

        // Panic safety: unwinding while holding the guard must release the lock without deadlock.
        let lock_panic = Arc::clone(&lock);
        let panicked = std::thread::spawn(move || {
            let _g = lock_panic.acquire(GatherPriority { sequence: 3, layer: 1 });
            panic!("simulated gather panic");
        })
        .join();
        assert!(panicked.is_err());
        let _recovered = lock.acquire(GatherPriority { sequence: 3, layer: 14 });
    }

    #[test]
    fn gather_pool_l1_preempts_l14_and_preserves_bit_exact_fused_outputs() {
        use std::sync::Mutex;
        use std::time::{Duration, Instant};

        let pool = Arc::new(GatherPool::new_with_workers(3));
        let rows = 512usize;
        let w_row = 128usize;
        let s_row = 8usize;
        let weights: Arc<Vec<u8>> = Arc::new(
            (0..rows * w_row)
                .map(|i| (i.wrapping_mul(41).wrapping_add(i >> 6)) as u8)
                .collect(),
        );
        let scales: Arc<Vec<u8>> = Arc::new(
            (0..rows * s_row)
                .map(|i| (i.wrapping_mul(83).wrapping_add(19)) as u8)
                .collect(),
        );
        // > PREEMPT_SLICE_ROWS so L14 exercises multi-slice preemptible dispatch too.
        let gather_len = PREEMPT_SLICE_ROWS + 4096;
        let ids: Arc<Vec<i64>> = Arc::new(
            (0..gather_len)
                .map(|i| if i % 17 == 0 { -1 } else { ((i * 131 + 7) % rows) as i64 })
                .collect(),
        );
        let mut expected_w = vec![0u8; gather_len * w_row];
        let mut expected_s = vec![0u8; gather_len * s_row];
        copy_rows_fused(&weights, w_row, &scales, s_row, &ids, &mut expected_w, &mut expected_s);

        let finish_order = Arc::new(Mutex::new(Vec::<u32>::new()));
        let gate = pool
            .dispatch_lock
            .acquire(GatherPriority { sequence: 7, layer: 0 });
        let wait_until = |n: usize| {
            let deadline = Instant::now() + Duration::from_secs(5);
            while pool.dispatch_lock.waiter_count.load(Ordering::Acquire) < n {
                assert!(Instant::now() < deadline, "timed out waiting for {n} pool waiters");
                std::thread::sleep(Duration::from_millis(1));
            }
        };

        let mut handles = Vec::new();
        // Queue 3 L14 rank threads first, then 3 L1 rank threads.
        for (idx, layer) in [14u32, 14, 14, 1, 1, 1].into_iter().enumerate() {
            let p = Arc::clone(&pool);
            let w = Arc::clone(&weights);
            let s = Arc::clone(&scales);
            let ids_c = Arc::clone(&ids);
            let order_c = Arc::clone(&finish_order);
            let exp_w = expected_w.clone();
            let exp_s = expected_s.clone();
            handles.push(std::thread::spawn(move || {
                let mut out_w = vec![0xEEu8; ids_c.len() * w_row];
                let mut out_s = vec![0xDDu8; ids_c.len() * s_row];
                p.run_fused(
                    &w,
                    w_row,
                    &s,
                    s_row,
                    &ids_c,
                    &mut out_w,
                    &mut out_s,
                    4,
                    GatherPriority { sequence: 7, layer },
                    layer > 1,
                );
                order_c.lock().unwrap().push(layer);
                assert_eq!(out_w, exp_w, "weight mismatch on layer {layer}");
                assert_eq!(out_s, exp_s, "scale mismatch on layer {layer}");
            }));
            wait_until(idx + 1);
        }
        drop(gate);
        for h in handles {
            h.join().unwrap();
        }
        let finished = finish_order.lock().unwrap().clone();
        assert_eq!(
            finished,
            vec![1, 1, 1, 14, 14, 14],
            "all 3 L1 gathers must complete before queued L14 gathers"
        );
    }

    #[test]
    fn reader_with_priority_layer_matches_across_ram_disk_and_cached_modes() {
        let root = std::env::temp_dir().join(format!(
            "helios-engram-priority-modes-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("table.bin");
        let rows = 512usize;
        let w_row = 128usize;
        let s_row = 8usize;
        let w_bytes = rows * w_row;
        let s_bytes = rows * s_row;
        let mut payload = vec![0u8; w_bytes + s_bytes];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = (i.wrapping_mul(29).wrapping_add(i >> 5)) as u8;
        }
        std::fs::write(&path, &payload).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: 0,
                nbytes: w_bytes,
                row_bytes: w_row,
            },
            Plane {
                file: 0,
                offset: w_bytes as u64,
                nbytes: s_bytes,
                row_bytes: s_row,
            },
        ];
        let ids: Vec<i64> = (0..2048)
            .map(|i| if i % 13 == 0 { -1 } else { ((i * 73 + 5) % rows) as i64 })
            .collect();
        let mut expected = vec![0u8; ids.len() * (w_row + s_row)];
        {
            let (ew, es) = expected.split_at_mut(ids.len() * w_row);
            copy_rows_fused(
                &payload[..w_bytes],
                w_row,
                &payload[w_bytes..],
                s_row,
                &ids,
                ew,
                es,
            );
        }

        let files = [Arc::new(open_file(&path).unwrap())];
        for (resident, cache_bytes, layer, preemptible) in [
            (true, 0usize, 1u32, false),
            (true, 0, 14, true),
            (false, 0, 1, false),
            (false, 0, 14, true),
            (false, 1 << 20, 1, false),
            (false, 1 << 20, 14, true),
        ] {
            let mut reader = Reader::from_files(
                &files,
                &planes,
                resident,
                cache_bytes,
                ids.len(),
                Arc::default(),
                1,
                false,
            )
            .unwrap()
            .with_gather_threads(4)
            .with_priority_layer(layer, preemptible);
            let mut actual = vec![0xAAu8; expected.len()];
            if reader
                .gather_into_output_with_sequence(&planes, &ids, &mut actual, 42)
                .unwrap()
            {
                reader.commit_misses();
            }
            assert_eq!(
                actual, expected,
                "mismatch for resident={resident} cache={cache_bytes} layer={layer}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}
