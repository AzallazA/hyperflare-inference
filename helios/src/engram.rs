/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host- or graph-produced n-gram requests and asynchronous compact-row delivery.

mod cache;
#[cfg(unix)]
mod prepared;
mod read_ahead;
mod reader;
mod row_ids;
use crate::{
    Error, Result,
    cuda::{Event, PinnedHost, Stream},
    execution::{ExecutionManifest, GraphKind, Upload},
};
#[cfg(unix)]
pub use prepared::{PlaneSource, PreparedTables, SourceSegment, TableSource};
pub(crate) use reader::Plane;
#[cfg(feature = "runtime-core")]
pub(crate) use read_ahead::read_ahead_requested;
pub(crate) use row_ids::RowHash;
use read_ahead::Advisory;
#[cfg(feature = "server")]
use std::fmt::Write;
use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle, Thread},
    time::{Duration, Instant},
};

#[derive(Default)]
pub(crate) struct Stats {
    gathers: AtomicU64,
    gather_ns: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    resident_rows: AtomicU64,
    capacity_rows: AtomicU64,
    cache_bytes: AtomicU64,
    resident_scale_bytes: AtomicU64,
    disk_reads: AtomicU64,
    disk_bytes: AtomicU64,
    disk_plan_ns: AtomicU64,
    disk_submit_ns: AtomicU64,
    disk_wait_ns: AtomicU64,
    disk_complete_ns: AtomicU64,
    /// TP3 fork (perf/engram-readahead): set when any table of this set reads ahead; the
    /// counters below are rendered only then, so /metrics is unchanged with read-ahead off.
    read_ahead: AtomicBool,
    read_ahead_queued: AtomicU64,
    read_ahead_loaded: AtomicU64,
    read_ahead_dropped: AtomicU64,
    read_ahead_errors: AtomicU64,
    read_ahead_skipped: AtomicU64,
    prefetch_rows_loaded: AtomicU64,
    prefetch_errors: AtomicU64,
}

impl Stats {
    #[cfg(all(test, feature = "server"))]
    pub(crate) fn record_for_test(
        &self,
        gathers: u64,
        cache_bytes: u64,
        prefetch_rows_loaded: u64,
        prefetch_errors: u64,
    ) {
        self.gathers.store(gathers, Ordering::Relaxed);
        self.cache_bytes.store(cache_bytes, Ordering::Relaxed);
        self.prefetch_rows_loaded
            .store(prefetch_rows_loaded, Ordering::Relaxed);
        self.prefetch_errors
            .store(prefetch_errors, Ordering::Relaxed);
    }

    #[cfg(all(test, feature = "server"))]
    pub(crate) fn render(&self, text: &mut String) {
        Self::render_iter(std::iter::once(self), text);
    }

    #[cfg(feature = "server")]
    pub(crate) fn render_all(stores: &[Arc<Self>], text: &mut String) {
        if stores.is_empty() {
            return;
        }
        Self::render_iter(stores.iter().map(Arc::as_ref), text);
    }

    #[cfg(feature = "server")]
    fn render_iter<'a>(stores: impl Iterator<Item = &'a Self> + Clone, text: &mut String) {
        type Field = fn(&Stats) -> &AtomicU64;
        for (name, kind, help, field) in [
            (
                "gathers_total",
                "counter",
                "Embedding row gathers, excluding the wait for GPU-produced IDs.",
                (|s: &Self| &s.gathers) as Field,
            ),
            (
                "gather_nanoseconds_total",
                "counter",
                "Wall time staging embedding row gathers before signaling readiness, excluding deferred row-cache insertion.",
                (|s: &Self| &s.gather_ns) as Field,
            ),
            (
                "row_cache_hits_total",
                "counter",
                "Cached row hits; duplicate IDs within one gather count once.",
                (|s: &Self| &s.hits) as Field,
            ),
            (
                "row_cache_misses_total",
                "counter",
                "Cached row misses; duplicate IDs within one gather count once.",
                (|s: &Self| &s.misses) as Field,
            ),
            (
                "row_cache_evictions_total",
                "counter",
                "Resident rows replaced by other row IDs.",
                (|s: &Self| &s.evictions) as Field,
            ),
            (
                "row_cache_resident_rows",
                "gauge",
                "Rows held in the embedding row cache.",
                (|s: &Self| &s.resident_rows) as Field,
            ),
            (
                "row_cache_capacity_rows",
                "gauge",
                "Maximum rows held in the embedding row cache.",
                (|s: &Self| &s.capacity_rows) as Field,
            ),
            (
                "row_cache_bytes",
                "gauge",
                "Allocated embedding row payload, usage counters, index and bounded miss workspace bytes.",
                (|s: &Self| &s.cache_bytes) as Field,
            ),
            (
                "resident_scale_bytes",
                "gauge",
                "Resident scale-plane allocation bytes for disk-backed embedding tables, separate from the row cache.",
                (|s: &Self| &s.resident_scale_bytes) as Field,
            ),
            (
                "disk_reads_total",
                "counter",
                "Direct-I/O embedding read requests queued.",
                (|s: &Self| &s.disk_reads) as Field,
            ),
            (
                "disk_bytes_total",
                "counter",
                "Bytes requested by direct-I/O embedding reads.",
                (|s: &Self| &s.disk_bytes) as Field,
            ),
            (
                "disk_plan_nanoseconds_total",
                "counter",
                "Wall time building, sorting and coalescing disk row reads.",
                (|s: &Self| &s.disk_plan_ns) as Field,
            ),
            (
                "disk_submit_nanoseconds_total",
                "counter",
                "Cumulative worker wall time preparing and issuing disk read batches; Linux kernel submission is included in wait time.",
                (|s: &Self| &s.disk_submit_ns) as Field,
            ),
            (
                "disk_wait_nanoseconds_total",
                "counter",
                "Cumulative worker wall time in disk completion waits, including Linux io_uring submission.",
                (|s: &Self| &s.disk_wait_ns) as Field,
            ),
            (
                "disk_complete_nanoseconds_total",
                "counter",
                "Cumulative worker wall time processing disk completions and copying rows, excluding completion waits.",
                (|s: &Self| &s.disk_complete_ns) as Field,
            ),
            (
                "prefetch_rows_loaded_total",
                "counter",
                "Row-cache misses loaded from disk by advisory warming before a real gather requested them.",
                (|s: &Self| &s.prefetch_rows_loaded) as Field,
            ),
            (
                "prefetch_errors_total",
                "counter",
                "Disk errors ignored by advisory warming; real gathers still report storage failures.",
                (|s: &Self| &s.prefetch_errors) as Field,
            ),
        ] {
            let total = stores.clone().fold(0u64, |acc, stats| {
                acc.saturating_add(field(stats).load(Ordering::Relaxed))
            });
            let _ = writeln!(
                text,
                "# HELP flare_engram_{name} {help}\n# TYPE flare_engram_{name} {kind}\nflare_engram_{name} {total}"
            );
        }
        if !stores
            .clone()
            .any(|stats| stats.read_ahead.load(Ordering::Relaxed))
        {
            return;
        }
        for (name, help, field) in [
            ("read_ahead_rows_total", "Predicted prefill rows handed to disk-table readers ahead of their graph.", (|s: &Self| &s.read_ahead_queued) as Field),
            ("read_ahead_rows_loaded_total", "Rows read ahead from disk into the row cache (resident rows are pinned, not counted).", (|s: &Self| &s.read_ahead_loaded) as Field),
            ("read_ahead_rows_dropped_total", "Predicted rows not read ahead because the advisory queue or a batch was full.", (|s: &Self| &s.read_ahead_dropped) as Field),
            ("read_ahead_windows_skipped_total", "Read-ahead windows dropped unread because their gather was already served or their request left.", (|s: &Self| &s.read_ahead_skipped) as Field),
            ("read_ahead_errors_total", "Read-ahead batches that failed; a failure fails the table as a failed gather does.", (|s: &Self| &s.read_ahead_errors) as Field),
        ] {
            let total = stores.clone().fold(0u64, |acc, stats| {
                acc.saturating_add(field(stats).load(Ordering::Relaxed))
            });
            let _ = writeln!(
                text,
                "# HELP flare_engram_{name} {help}\n# TYPE flare_engram_{name} counter\nflare_engram_{name} {total}"
            );
        }
    }
}

pub use reader::default_gather_threads;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Storage {
    #[default]
    Disk,
    Ram,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Table {
    pub(crate) layer: u32,
    pub(crate) planes: [Plane; 2],
    pub(crate) heads: usize,
    /// True when each rank stages only its own local head subset (e.g. 8 of 24 heads on TP3),
    /// so every rank publishes distinct row IDs and receives its own staging frames even when
    /// reading from a shared unpartitioned host table.
    pub(crate) per_rank: bool,
    pub(crate) weights: String,
    pub(crate) scales: String,
    pub(crate) hashes: String,
    pub(crate) event: String,
    pub(crate) request: Option<String>,
    /// TP3 fork (perf/engram-readahead): the declared row hash when the host can predict this
    /// table's rows (unpartitioned `XOR_MODULO`); None never reads ahead.
    pub(crate) hash: Option<Arc<RowHash>>,
    pub(crate) prefetch: Option<(String, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Index {
    pub(crate) tables: Vec<Table>,
}

impl Table {
    fn staging_payload_bytes(&self, max_tokens: usize) -> Result<usize> {
        self.planes.iter().try_fold(0usize, |total, plane| total.checked_add(plane.row_bytes))
            .and_then(|bytes| bytes.checked_mul(self.heads))
            .and_then(|bytes| bytes.checked_mul(max_tokens))
            .ok_or_else(|| "embedding staging exceeds host range".into())
    }
}

pub(crate) fn staging_bytes(index: &Index, max_tokens: usize, ranks: usize) -> Result<u64> {
    index.tables.iter().try_fold(0u64, |total, table| {
        let lanes = if table.per_rank { ranks.max(1) } else { 1 } as u64;
        let payload = table.staging_payload_bytes(max_tokens)? as u64;
        payload.checked_add(4)
            .and_then(|bytes| bytes.checked_mul(STAGING_FRAMES as u64))
            .and_then(|bytes| bytes.checked_mul(lanes))
            .and_then(|bytes| total.checked_add(bytes))
            .ok_or_else(|| "embedding staging exceeds the memory budget".into())
    })
}

pub(crate) fn prefetch_queue_bytes(index: &Index) -> Result<u64> {
    index.tables.iter().try_fold(0u64, |total, table| {
        let queue = table
            .prefetch
            .as_ref()
            .map_or(0u64, |&(_, cap)| cap as u64)
            .checked_mul(std::mem::size_of::<i64>() as u64)
            .ok_or("embedding prefetch queue exceeds the memory budget")?;
        total
            .checked_add(queue)
            .ok_or_else(|| "embedding prefetch queue exceeds the memory budget".into())
    })
}

struct Staging {
    data: PinnedHost,
    ready: PinnedHost,
    error: Mutex<Option<Error>>,
}

impl Staging {
    fn signal(&self, generation: u32) {
        unsafe { &*(self.ready.address() as *const AtomicU32) }.store(generation, Ordering::Release);
    }
}

#[cfg(test)]
struct WorkerFrame<'a> {
    data: usize,
    data_bytes: usize,
    ready: &'a AtomicU32,
    error: &'a Mutex<Option<Error>>,
}

#[cfg(test)]
impl WorkerFrame<'_> {
    fn signal(&self, generation: u32) {
        self.ready.store(generation, Ordering::Release);
    }
}
#[derive(Clone, Copy)]
struct AdvisoryMailbox {
    address: usize,
    count: usize,
    flag: usize,
    max_rows: usize,
}

impl AdvisoryMailbox {
    /// Snapshot advisory row IDs published for `sequence` into `out`.
    ///
    /// Safety relies on the reader-thread serialization: this copy completes before
    /// `buffers.signal(job.generation)` releases the consuming graph, and every participating
    /// rank must retire that graph before the next submission can launch the producer and
    /// overwrite the mapped-host mailbox. The mailbox is not separately registered in
    /// `State::prepare`/`finish`; `CachedReader::warm` clamps every copied ID against plane
    /// bounds and drops negatives.
    fn append_snapshot(self, sequence: u64, out: &mut Vec<i64>) {
        let ready = unsafe { &*(self.flag as *const AtomicU64) };
        if ready.load(Ordering::Acquire) != sequence {
            return;
        }
        let raw_count = unsafe { std::ptr::read_volatile(self.count as *const i64) };
        if raw_count <= 0 {
            return;
        }
        let count = (raw_count as usize).min(self.max_rows);
        let slice = unsafe { std::slice::from_raw_parts(self.address as *const i64, count) };
        out.extend_from_slice(slice);
    }

    #[cfg(test)]
    fn snapshot(self, sequence: u64, out: &mut Vec<i64>) {
        out.clear();
        self.append_snapshot(sequence, out);
    }
}

enum Requests {
    Host(Vec<i64>),
    Device {
        address: usize,
        flag: usize,
        sequence: u64,
        rows: usize,
        advisory: Option<AdvisoryMailbox>,
    },
}
impl Requests {
    /// Whether `read` would return without waiting for the graph to publish its ids.
    fn ready(&self) -> bool {
        match self {
            Self::Host(_) => true,
            Self::Device { flag, sequence, .. } => {
                unsafe { &*(*flag as *const AtomicU64) }.load(Ordering::Acquire) == *sequence
            }
        }
    }
    fn rows(&self) -> usize {
        match self {
            Self::Host(ids) => ids.len(),
            Self::Device { rows, .. } => *rows,
        }
    }
    fn device_flag_ptr(&self) -> Option<usize> {
        match self {
            Self::Host(_) => None,
            Self::Device { flag, .. } => Some(*flag),
        }
    }
    fn is_ready(&self, cancelled: &AtomicBool) -> bool {
        if cancelled.load(Ordering::Acquire) {
            return true;
        }
        match self {
            Self::Host(_) => true,
            Self::Device { flag, sequence, .. } => {
                let ready = unsafe { &*(*flag as *const AtomicU64) };
                ready.load(Ordering::Acquire) == *sequence
            }
        }
    }
    #[cfg(test)]
    fn read(self, cancelled: &AtomicBool) -> Result<Vec<i64>> {
        let mut out = Vec::new();
        self.read_into(cancelled, &mut out)?;
        Ok(out)
    }

    fn read_into(self, cancelled: &AtomicBool, out: &mut Vec<i64>) -> Result<()> {
        match self {
            Self::Host(ids) => {
                out.clear();
                out.extend_from_slice(&ids);
                Ok(())
            }
            Self::Device {
                address,
                flag,
                sequence,
                rows,
                ..
            } => {
                let ready = unsafe { &*(flag as *const AtomicU64) };
                // On AMD Zen 4 (CPUID 0x80000001 ECX bit 29), arm MONITORX/MWAITX on the mailbox
                // flag so the reader wakes in < 1 us on the coherent write without memory-bus/IF
                // spin contention or falling into NAP_MAX=250 us sleep. Bounded timer guarantees
                // prompt observation of cancellation on a separate cacheline.
                #[cfg(target_arch = "x86_64")]
                if engram_mwaitx_enabled() {
                    while ready.load(Ordering::Acquire) != sequence {
                        if cancelled.load(Ordering::Acquire) {
                            return Err("n-gram request cancelled".into());
                        }
                        let seen = ready.load(Ordering::Acquire);
                        if seen == sequence {
                            break;
                        }
                        let _ = crate::execution::host_wait::wait_u64_mwaitx(
                            ready,
                            seen,
                            ENGRAM_MWAITX_LIMIT_US,
                        );
                    }
                    out.clear();
                    out.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(address as *const i64, rows)
                    });
                    return Ok(());
                }
                // The graph publishes these ids part-way through the step that
                // consumes them, so this wait spins only while they may still be in
                // flight and gives the core up once they are not. Optional
                // FLARE_ENGRAM_SPIN_US (default 0) extends the initial spin window.
                let spin_budget_us = engram_spin_us();
                let mut spins = 0u32;
                let mut deadline: Option<Instant> = None;
                while ready.load(Ordering::Acquire) != sequence {
                    if cancelled.load(Ordering::Acquire) {
                        return Err("n-gram request cancelled".into());
                    }
                    if spin_budget_us > 0 {
                        if spins & 0x3ff == 0 {
                            let limit = *deadline.get_or_insert_with(|| {
                                Instant::now() + Duration::from_micros(spin_budget_us)
                            });
                            if Instant::now() >= limit {
                                yield_core((spins >> 10).saturating_sub(1));
                                spins = spins.saturating_add(1);
                                continue;
                            }
                        }
                        std::hint::spin_loop();
                    } else if spins < SPIN_ROUNDS {
                        std::hint::spin_loop();
                    } else {
                        yield_core(spins - SPIN_ROUNDS);
                    }
                    spins = spins.saturating_add(1);
                }
                out.clear();
                out.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(address as *const i64, rows)
                });
                Ok(())
            }
        }
    }
}
fn engram_spin_us() -> u64 {
    static SPIN_US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SPIN_US.get_or_init(|| {
        std::env::var("FLARE_ENGRAM_SPIN_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
    })
}

/// Bounded MWAITX timer for Engram mailbox waits: keeps cancellation latency <= 100 us while
/// letting coherent GPU/host writes to the flag cacheline wake the reader in < 1 us.
#[cfg(target_arch = "x86_64")]
const ENGRAM_MWAITX_LIMIT_US: u64 = 100;

/// Bounded MWAITX timer for multi-lane Engram disk reader waits: wakes in < 1 us when the
/// monitored lane publishes, and caps worst-case wake for an asymmetric sibling lane or
/// cancellation at 25 us.
#[cfg(target_arch = "x86_64")]
const MULTI_LANE_MWAITX_LIMIT_US: u64 = 25;

/// Default coalesce spin window (microseconds) for multi-lane disk Engram batching (Wave 32.3 4A).
/// On TP3 all 3 GPUs publish their mailbox flags within ~0.5 us of each other; 5 us captures
/// all 3 ranks cleanly while bounding partial-arrival overhead.
const DEFAULT_ENGRAM_DISK_COALESCE_US: u64 = 5;
const MAX_ENGRAM_DISK_COALESCE_US: u64 = 500;

fn parse_engram_disk_batch_env(value: Option<&str>) -> bool {
    let Some(raw) = value else {
        return true;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return true;
    }
    !matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "0" | "false" | "off" | "no"
    )
}

fn engram_disk_batch_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let value = std::env::var("FLARE_ENGRAM_DISK_BATCH").ok();
        parse_engram_disk_batch_env(value.as_deref())
    })
}

fn parse_engram_disk_coalesce_us(value: Option<&str>) -> u64 {
    let Some(raw) = value else {
        return DEFAULT_ENGRAM_DISK_COALESCE_US;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return DEFAULT_ENGRAM_DISK_COALESCE_US;
    }
    trimmed
        .parse::<u64>()
        .map_or(DEFAULT_ENGRAM_DISK_COALESCE_US, |us| {
            us.min(MAX_ENGRAM_DISK_COALESCE_US)
        })
}

fn engram_disk_coalesce_us() -> u64 {
    static COALESCE_US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *COALESCE_US.get_or_init(|| {
        let value = std::env::var("FLARE_ENGRAM_DISK_COALESCE_US").ok();
        parse_engram_disk_coalesce_us(value.as_deref())
    })
}

fn parse_engram_mwaitx_env(
    value: Option<&str>,
    host_wait: Option<&str>,
    has_mwaitx: bool,
) -> bool {
    if !has_mwaitx {
        return false;
    }
    match value
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty())
        .as_deref()
    {
        Some("0" | "false" | "off" | "no") => false,
        Some(_) => true,
        None => !matches!(
            host_wait.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("pause")
        ),
    }
}

fn engram_mwaitx_enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            let env_val = std::env::var("FLARE_ENGRAM_MWAITX").ok();
            let host_wait = std::env::var("FLARE_HOST_WAIT").ok();
            parse_engram_mwaitx_env(
                env_val.as_deref(),
                host_wait.as_deref(),
                crate::execution::host_wait::mwaitx_available(),
            )
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
const STAGING_FRAMES: usize = 2;
/// Rounds a waiting gather spins before it starts napping, enough to catch ids
/// the graph published before the wait began.
const SPIN_ROUNDS: u32 = 1 << 12;
/// Nap growth per round after the spin; the tenth round reaches `NAP_MAX`.
const NAP_GROWTH: Duration = Duration::from_micros(25);
/// Longest nap between rounds, under one decode step so that a nap delays the
/// published ids by no more than its own length.
const NAP_MAX: Duration = Duration::from_micros(250);

/// Gives up the core for one round of a wait that has spent its spin, napping
/// `NAP_GROWTH` longer each round up to `NAP_MAX`.
///
/// Windows keeps the spin: its timer granularity is longer than `NAP_MAX`, so a
/// nap there could delay the ids by more than the decode step this wait stays
/// under.
#[cfg(not(windows))]
fn nap_duration(rounds: u32) -> Duration {
    NAP_GROWTH
        .saturating_mul(rounds.saturating_add(1))
        .min(NAP_MAX)
}

#[cfg(not(windows))]
fn yield_core(rounds: u32) {
    thread::sleep(nap_duration(rounds));
}

#[cfg(windows)]
fn yield_core(_: u32) {
    std::hint::spin_loop();
}

/// Rows warmed per advisory disk micro-batch before re-checking for a ready real gather.
const WARM_BATCH_ROWS: usize = 1024;

/// Per-step advisory warming accumulator supporting both single-lane (`lanes == 1`) and
/// multi-lane shared disk tables (`per_rank = true`, `lanes > 1`).
///
/// On multi-lane tables, all lanes participating in `sequence` append their lookahead rows
/// without discarding sibling lanes' snapshots, and synchronous disk warming is gated until
/// every lane for `sequence` has completed its live gather.
struct WarmAccumulator {
    lanes: usize,
    all_lanes_mask: u32,
    current_sequence: u64,
    served_mask: u32,
    pending_warm: Vec<i64>,
    warm_cursor: usize,
}

impl WarmAccumulator {
    fn new(lanes: usize, prefetch_cap: usize) -> Self {
        debug_assert!(lanes >= 1 && lanes <= u32::BITS as usize);
        let all_lanes_mask = if lanes == u32::BITS as usize {
            u32::MAX
        } else {
            (1u32 << lanes) - 1
        };
        Self {
            lanes,
            all_lanes_mask,
            current_sequence: 0,
            served_mask: 0,
            pending_warm: Vec::with_capacity(prefetch_cap.saturating_mul(lanes)),
            warm_cursor: 0,
        }
    }

    fn begin_gather(&mut self, sequence: u64) {
        if sequence > self.current_sequence {
            // A newer step supersedes any unconsumed advisory tail from earlier steps.
            self.current_sequence = sequence;
            self.served_mask = 0;
            self.pending_warm.clear();
            self.warm_cursor = 0;
        }
    }

    fn finish_gather(&mut self, sequence: u64, lane: usize, advisory: Option<(u64, AdvisoryMailbox)>) {
        if sequence != self.current_sequence {
            return;
        }
        debug_assert!(lane < self.lanes);
        self.served_mask |= 1u32 << lane;
        if let Some((adv_seq, mailbox)) = advisory {
            mailbox.append_snapshot(adv_seq, &mut self.pending_warm);
            self.warm_cursor = 0;
        }
    }

    fn clear(&mut self) {
        self.pending_warm.clear();
        self.warm_cursor = 0;
    }

    fn has_warm_work(&self) -> bool {
        self.warm_cursor < self.pending_warm.len()
            && (self.lanes <= 1 || self.served_mask == self.all_lanes_mask)
    }

    /// Wave 32.3 4A (Fix A5): Abort stale prefill advisory warming when a newer decode-sized
    /// (or non-consecutive) sequence is already queued in `held`, preventing a 9 ms 1,024-row
    /// prefill warm batch from head-of-line blocking decode entry while preserving 2-frame
    /// pipelined lookahead warming between consecutive large prefill chunks.
    fn should_abort_for_held(&self, held: &[Job], decode_max_rows: usize) -> bool {
        if !self.has_warm_work() {
            return false;
        }
        held.iter().any(|job| {
            job.sequence > self.current_sequence
                && (job.requests.rows() <= decode_max_rows
                    || job.sequence > self.current_sequence.saturating_add(1))
        })
    }

    fn next_batch(&self, max_rows: usize) -> (&[i64], usize) {
        let batch = WARM_BATCH_ROWS.min(max_rows).max(1);
        let end = (self.warm_cursor + batch).min(self.pending_warm.len());
        (&self.pending_warm[self.warm_cursor..end], end)
    }

    fn advance(&mut self, end: usize) {
        self.warm_cursor = end;
        if self.warm_cursor >= self.pending_warm.len() {
            self.pending_warm.clear();
            self.warm_cursor = 0;
        }
    }
}

fn poison_layer(all_buffers: &[Arc<[Staging; STAGING_FRAMES]>], stop: &AtomicBool, error: Error) {
    for lane_buffers in all_buffers {
        for frame in lane_buffers.iter() {
            frame
                .error
                .lock()
                .unwrap()
                .get_or_insert_with(|| error.clone());
        }
    }
    stop.store(true, Ordering::Release);
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
enum ReaderAction {
    Gather,
    Warm,
    WaitReady,
    BlockRecv,
    Exit,
}

#[cfg(test)]
fn next_reader_action(
    held: &mut Option<Job>,
    receiver: &mpsc::Receiver<Job>,
    has_warm_work: bool,
    cancelled: &AtomicBool,
) -> ReaderAction {
    if held.is_none() {
        match receiver.try_recv() {
            Ok(job) => *held = Some(job),
            Err(mpsc::TryRecvError::Disconnected) => return ReaderAction::Exit,
            Err(mpsc::TryRecvError::Empty) => {}
        }
    }
    if held
        .as_ref()
        .is_some_and(|job| job.requests.is_ready(cancelled))
    {
        return ReaderAction::Gather;
    }
    if has_warm_work && !cancelled.load(Ordering::Acquire) {
        return ReaderAction::Warm;
    }
    if held.is_some() {
        ReaderAction::WaitReady
    } else {
        ReaderAction::BlockRecv
    }
}

struct Job {
    lane: usize,
    frame: usize,
    generation: u32,
    /// Submission sequence (TP3 fork, perf/engram-readahead: read-ahead drops windows whose
    /// gather was served).
    sequence: u64,
    requests: Requests,
}

fn commit_gathered_misses_to_error(
    reader: &mut reader::Reader,
    error: &Mutex<Option<Error>>,
    stop: &AtomicBool,
    on_panic: impl FnOnce(),
) {
    if stop.load(Ordering::Acquire) {
        reader.clear_pending_commit();
        return;
    }
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reader.commit_misses();
    }))
    .is_err()
    {
        on_panic();
        *error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            Some("Engram reader panicked".into());
        stop.store(true, Ordering::Release);
    }
}

#[cfg(test)]
fn commit_gathered_misses(
    reader: &mut reader::Reader,
    buffers: &WorkerFrame<'_>,
    stop: &AtomicBool,
    pending_warm: &mut Vec<i64>,
    warm_cursor: &mut usize,
) {
    commit_gathered_misses_to_error(reader, buffers.error, stop, || {
        pending_warm.clear();
        *warm_cursor = 0;
    });
}

#[cfg(test)]
fn run_reader_worker(
    reader: &mut reader::Reader,
    planes: [Plane; 2],
    prefetch_cap: usize,
    warm_batch: usize,
    frames: [WorkerFrame<'_>; STAGING_FRAMES],
    receiver: &mpsc::Receiver<Job>,
    stop: &AtomicBool,
) {
    let row_bytes = planes.iter().map(|plane| plane.row_bytes).sum::<usize>();
    let warm_batch = warm_batch.max(1);
    let mut held: Option<Job> = None;
    let mut pending_warm: Vec<i64> = Vec::with_capacity(prefetch_cap);
    let mut ids_buf: Vec<i64> = Vec::new();
    let mut warm_cursor = 0usize;
    loop {
        match next_reader_action(
            &mut held,
            receiver,
            warm_cursor < pending_warm.len(),
            stop,
        ) {
            ReaderAction::Gather => {
                let job = held.take().unwrap();
                // Any unconsumed advisory tail from the previous step is superseded.
                pending_warm.clear();
                warm_cursor = 0;
                // Each frame stays owned until every rank retires its consuming graph.
                // The reader alone writes its data before publishing the ready flag.
                let buffers = &frames[job.frame];
                let advisory = match job.requests {
                    Requests::Device {
                        sequence,
                        advisory: Some(mailbox),
                        ..
                    } if prefetch_cap != 0 => Some((sequence, mailbox)),
                    _ => None,
                };
                let output_bytes = job.requests.rows() * row_bytes;
                assert!(output_bytes <= buffers.data_bytes);
                let output = unsafe {
                    std::slice::from_raw_parts_mut(buffers.data as *mut u8, output_bytes)
                };
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if stop.load(Ordering::Acquire) {
                        return Err("n-gram request cancelled".into());
                    }
                    job.requests.read_into(stop, &mut ids_buf)?;
                    reader.gather_into_output(&planes, &ids_buf, output)
                }))
                .unwrap_or_else(|_| Err("Engram reader panicked".into()));
                let has_pending_misses = match result {
                    Ok(pending) => {
                        if let Some((sequence, mailbox)) = advisory {
                            // Copy advisory IDs before the consuming graph can
                            // advance and overwrite the mailbox.
                            mailbox.snapshot(sequence, &mut pending_warm);
                        }
                        pending
                    }
                    Err(error) => {
                        output.fill(0);
                        *buffers
                            .error
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(error);
                        stop.store(true, Ordering::Release);
                        false
                    }
                };
                // Release failed reads too, so shutdown can drain the graph.
                buffers.signal(job.generation);
                if has_pending_misses {
                    commit_gathered_misses(
                        reader,
                        buffers,
                        stop,
                        &mut pending_warm,
                        &mut warm_cursor,
                    );
                }
            }
            ReaderAction::Warm => {
                let end = (warm_cursor + warm_batch).min(pending_warm.len());
                // Advisory warming is best-effort and never poisons a staging frame.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    reader.warm(&planes, &pending_warm[warm_cursor..end])
                }));
                warm_cursor = end;
                if warm_cursor >= pending_warm.len() {
                    pending_warm.clear();
                    warm_cursor = 0;
                }
            }
            ReaderAction::WaitReady => {
                std::hint::spin_loop();
            }
            ReaderAction::BlockRecv => match receiver.recv() {
                Ok(job) => held = Some(job),
                Err(_) => break,
            },
            ReaderAction::Exit => break,
        }
    }
}
#[derive(Clone, Copy, Default)]
struct State {
    sequence: u64,
    generation: u32,
    rows: usize,
    submitted: usize,
    completed: usize,
}
impl State {
    fn prepare(&mut self, rank: usize, sequence: u64, rows: usize, ranks: usize) -> Result<bool> {
        if sequence == 0 || rank >= ranks {
            return Err("invalid Engram submission identity".into());
        }
        let fresh = self.sequence != sequence;
        if fresh {
            if self.sequence > sequence
                || (self.sequence != 0 && self.completed != (1 << ranks) - 1)
            {
                return Err("Engram staging reused before all ranks completed".into());
            }
            *self = Self {
                sequence,
                generation: self.generation.wrapping_add(1),
                rows,
                submitted: 0,
                completed: 0,
            };
        }
        if self.rows != rows {
            return Err("ranks submitted different Engram row counts".into());
        }
        if self.submitted & (1 << rank) != 0 {
            return Err("rank submitted Engram generation twice".into());
        }
        self.submitted |= 1 << rank;
        Ok(fresh)
    }

    fn finish(&mut self, rank: usize, sequence: u64) -> Result<()> {
        if self.sequence != sequence || self.submitted & (1 << rank) == 0 {
            return Err("Engram completion does not match its submission".into());
        }
        if self.completed & (1 << rank) != 0 {
            return Err("rank completed Engram generation twice".into());
        }
        self.completed |= 1 << rank;
        Ok(())
    }
}

/// Host-accessible (`MAPPED_HOST`) destination registered by a rank's `Transfers::new`
/// when `engram_*_weights` and/or `engram_*_scales` live in mapped host memory rather
/// than device memory. Direct CPU delivery skips `cuMemcpyHtoDAsync_v2` onto host
/// destinations, avoiding CUDA's synchronous host-to-host stream drain deadlock.
#[derive(Clone)]
struct HostTarget {
    weights: Option<(usize, usize)>,
    scales: Option<(usize, usize)>,
    /// Pinned 4-byte word written on `transfer.stream` via `cuStreamWriteValue32_v2`
    /// strictly after `cuStreamWaitEvent(inputs_ready)` so the CPU reader never overwrites
    /// buffers still consumed by the previous GPU frame.
    free_word: Arc<PinnedHost>,
    /// Set on `Transfers::drop` before draining in-flight deliveries so any reader spinning
    /// on `free_word` exits immediately instead of blocking or touching unmapped memory.
    retired: Arc<AtomicBool>,
}

/// CPU-visible pointers for one registered host target (decoupled from `PinnedHost` so
/// unit tests can verify synchronization, multi-rank delivery, pipelining, and cancellation
/// on CPU without a CUDA device).
#[derive(Clone, Copy)]
struct HostTargetPtrs {
    weights: Option<(usize, usize)>,
    scales: Option<(usize, usize)>,
    free_word_ptr: usize,
}

impl HostTarget {
    fn ptrs(&self) -> HostTargetPtrs {
        HostTargetPtrs {
            weights: self.weights,
            scales: self.scales,
            free_word_ptr: self.free_word.address(),
        }
    }
}

struct DeliveryGuard<'a> {
    targets: &'a HostTargets,
}

impl Drop for DeliveryGuard<'_> {
    fn drop(&mut self) {
        let mut active = self
            .targets
            .active_deliveries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *active = active.saturating_sub(1);
        if *active == 0 {
            self.targets.idle_cv.notify_all();
        }
    }
}

/// Shared registry of per-rank `MAPPED_HOST` destinations for one Engram layer.
pub(super) struct HostTargets {
    per_rank: bool,
    any_registered: AtomicBool,
    ranks: Mutex<Vec<Option<HostTarget>>>,
    active_deliveries: Mutex<usize>,
    idle_cv: Condvar,
}

impl HostTargets {
    fn new(ranks: usize, per_rank: bool) -> Self {
        Self {
            per_rank,
            any_registered: AtomicBool::new(false),
            ranks: Mutex::new(vec![None; ranks]),
            active_deliveries: Mutex::new(0),
            idle_cv: Condvar::new(),
        }
    }

    fn register(&self, rank: usize, target: HostTarget) {
        let mut slots = self
            .ranks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if rank < slots.len() {
            if let Some(prev) = slots[rank].take() {
                prev.retired.store(true, Ordering::Release);
            }
            slots[rank] = Some(target);
            self.any_registered.store(true, Ordering::Release);
        }
    }

    fn unregister_and_drain(&self, rank: usize) {
        let removed = {
            let mut slots = self
                .ranks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let prev = if rank < slots.len() {
                slots[rank].take()
            } else {
                None
            };
            let any = slots.iter().any(Option::is_some);
            self.any_registered.store(any, Ordering::Release);
            prev
        };
        if let Some(target) = removed {
            target.retired.store(true, Ordering::Release);
        }
        let mut active = self
            .active_deliveries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while *active > 0 {
            active = self
                .idle_cv
                .wait(active)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn begin_delivery(&self, lane: usize) -> Option<(Vec<HostTarget>, DeliveryGuard<'_>)> {
        if !self.any_registered.load(Ordering::Acquire) {
            return None;
        }
        {
            let mut active = self
                .active_deliveries
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *active += 1;
        }
        let guard = DeliveryGuard { targets: self };
        let targets: Vec<HostTarget> = {
            let slots = self
                .ranks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if self.per_rank {
                slots.get(lane).and_then(Clone::clone).into_iter().collect()
            } else {
                slots.iter().filter_map(Clone::clone).collect()
            }
        };
        if targets.is_empty() {
            drop(guard);
            return None;
        }
        Some((targets, guard))
    }

    /// Acquire one `DeliveryGuard` covering multiple coalesced lanes in a single lock acquisition.
    fn begin_delivery_lanes(
        &self,
        lanes: &[usize],
    ) -> Option<(Vec<Vec<HostTarget>>, DeliveryGuard<'_>)> {
        if !self.any_registered.load(Ordering::Acquire) {
            return None;
        }
        {
            let mut active = self
                .active_deliveries
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *active += 1;
        }
        let guard = DeliveryGuard { targets: self };
        let per_lane: Vec<Vec<HostTarget>> = {
            let slots = self
                .ranks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            lanes
                .iter()
                .map(|&lane| {
                    if self.per_rank {
                        slots.get(lane).and_then(Clone::clone).into_iter().collect()
                    } else {
                        slots.iter().filter_map(Clone::clone).collect()
                    }
                })
                .collect()
        };
        if per_lane.iter().all(Vec::is_empty) {
            drop(guard);
            return None;
        }
        Some((per_lane, guard))
    }
}

fn wait_host_target_free(
    free_word_ptr: usize,
    sequence: u64,
    stop: &AtomicBool,
    retired: Option<&AtomicBool>,
) -> Result<()> {
    let expected = sequence as u32;
    let flag = unsafe { &*(free_word_ptr as *const AtomicU32) };
    #[cfg(target_arch = "x86_64")]
    if engram_mwaitx_enabled() {
        loop {
            let seen = flag.load(Ordering::Acquire);
            // Signed difference matches CU_STREAM_WAIT_VALUE_GEQ wrap semantics.
            if seen != 0 && (seen.wrapping_sub(expected) as i32) >= 0 {
                return Ok(());
            }
            if stop.load(Ordering::Acquire) || retired.is_some_and(|r| r.load(Ordering::Acquire)) {
                return Err("n-gram request cancelled".into());
            }
            let _ = crate::execution::host_wait::wait_u32_mwaitx(
                flag,
                seen,
                ENGRAM_MWAITX_LIMIT_US,
            );
        }
    }
    let mut spins = 0u32;
    loop {
        let seen = flag.load(Ordering::Acquire);
        // Signed difference matches CU_STREAM_WAIT_VALUE_GEQ wrap semantics.
        if seen != 0 && (seen.wrapping_sub(expected) as i32) >= 0 {
            return Ok(());
        }
        if stop.load(Ordering::Acquire) || retired.is_some_and(|r| r.load(Ordering::Acquire)) {
            return Err("n-gram request cancelled".into());
        }
        if spins < SPIN_ROUNDS {
            std::hint::spin_loop();
        } else {
            yield_core(spins - SPIN_ROUNDS);
        }
        spins = spins.saturating_add(1);
    }
}

#[cfg(test)]
fn deliver_to_host_targets_ptrs(
    targets: &[HostTargetPtrs],
    sequence: u64,
    weights_bytes: usize,
    scales_bytes: usize,
    staging_output: &[u8],
    stop: &AtomicBool,
) -> Result<()> {
    deliver_to_host_targets_ptrs_checked(
        targets,
        &[],
        sequence,
        weights_bytes,
        scales_bytes,
        staging_output,
        stop,
    )
}

fn deliver_to_host_targets_ptrs_checked(
    targets: &[HostTargetPtrs],
    retired: &[&AtomicBool],
    sequence: u64,
    weights_bytes: usize,
    scales_bytes: usize,
    staging_output: &[u8],
    stop: &AtomicBool,
) -> Result<()> {
    if targets.is_empty() {
        return Ok(());
    }
    let required = weights_bytes
        .checked_add(scales_bytes)
        .ok_or("Engram host delivery size overflow")?;
    if staging_output.len() < required {
        return Err("Engram staging output smaller than plane delivery extents".into());
    }
    for (idx, target) in targets.iter().enumerate() {
        if let Some((_, cap)) = target.weights {
            if weights_bytes > cap {
                return Err("Engram mapped-host weights buffer smaller than staged rows".into());
            }
        }
        if let Some((_, cap)) = target.scales {
            if scales_bytes > cap {
                return Err("Engram mapped-host scales buffer smaller than staged rows".into());
            }
        }
        wait_host_target_free(target.free_word_ptr, sequence, stop, retired.get(idx).copied())?;
        unsafe {
            if let Some((dst, _)) = target.weights {
                if weights_bytes > 0 {
                    std::ptr::copy_nonoverlapping(
                        staging_output.as_ptr(),
                        dst as *mut u8,
                        weights_bytes,
                    );
                }
            }
            if let Some((dst, _)) = target.scales {
                if scales_bytes > 0 {
                    std::ptr::copy_nonoverlapping(
                        staging_output.as_ptr().add(weights_bytes),
                        dst as *mut u8,
                        scales_bytes,
                    );
                }
            }
        }
    }
    Ok(())
}

fn direct_host_gather_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("FLARE_ENGRAM_DIRECT_HOST_GATHER")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

fn ranges_overlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let Some(a_end) = a_start.checked_add(a_len) else {
        return true;
    };
    let Some(b_end) = b_start.checked_add(b_len) else {
        return true;
    };
    a_start < b_end && b_start < a_end
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn gather_and_deliver_ptrs(
    reader: &mut reader::Reader,
    planes: &[Plane; 2],
    ids: &[i64],
    staging_output: &mut [u8],
    targets: &[HostTargetPtrs],
    sequence: u64,
    stop: &AtomicBool,
    direct_host: bool,
) -> Result<bool> {
    let mut direct_host_used = false;
    gather_and_deliver_ptrs_checked(
        reader,
        planes,
        ids,
        staging_output,
        targets,
        &[],
        sequence,
        stop,
        direct_host,
        &mut direct_host_used,
    )
}

#[allow(clippy::too_many_arguments)]
fn gather_and_deliver_ptrs_checked(
    reader: &mut reader::Reader,
    planes: &[Plane; 2],
    ids: &[i64],
    staging_output: &mut [u8],
    targets: &[HostTargetPtrs],
    retired: &[&AtomicBool],
    sequence: u64,
    stop: &AtomicBool,
    direct_host: bool,
    direct_host_used: &mut bool,
) -> Result<bool> {
    let weights_bytes = ids
        .len()
        .checked_mul(planes[0].row_bytes)
        .ok_or("Engram host delivery size overflow")?;
    let scales_bytes = ids
        .len()
        .checked_mul(planes[1].row_bytes)
        .ok_or("Engram host delivery size overflow")?;
    // Wave 30.10 S6.1: When a single MAPPED_HOST target owns both planes on a RAM-resident
    // table (our per-rank compact TP3 path), wait for GPU `free_word` and gather directly into
    // `(target.weights, target.scales)` with zero intermediate copy into `staging_output`.
    if direct_host
        && reader.ram_planes().is_some()
        && let [target] = targets
        && let (Some((w_dst, w_cap)), Some((s_dst, s_cap))) = (target.weights, target.scales)
    {
        *direct_host_used = true;
        let required = weights_bytes
            .checked_add(scales_bytes)
            .ok_or("Engram host delivery size overflow")?;
        if staging_output.len() != required {
            return Err("Engram staging size differs from row count".into());
        }
        if weights_bytes > w_cap {
            return Err("Engram mapped-host weights buffer smaller than staged rows".into());
        }
        if scales_bytes > s_cap {
            return Err("Engram mapped-host scales buffer smaller than staged rows".into());
        }
        reader::validate_row_ids(planes, ids)?;
        let ptrs_valid = (weights_bytes == 0 || w_dst != 0)
            && (scales_bytes == 0 || s_dst != 0)
            && !ranges_overlap(w_dst, weights_bytes, s_dst, scales_bytes);
        if ptrs_valid {
            if stop.load(Ordering::Acquire)
                || retired.first().is_some_and(|r| r.load(Ordering::Acquire))
            {
                return Err("n-gram request cancelled".into());
            }
            wait_host_target_free(
                target.free_word_ptr,
                sequence,
                stop,
                retired.first().copied(),
            )?;
            let out_weights = if weights_bytes == 0 {
                &mut [][..]
            } else {
                // SAFETY: `wait_host_target_free` observed the GPU release fence for `sequence`,
                // capacities and non-overlap were validated above, and the target remains live
                // until the reader signals `staging.ready` and drops its `DeliveryGuard`.
                unsafe { std::slice::from_raw_parts_mut(w_dst as *mut u8, weights_bytes) }
            };
            let out_scales = if scales_bytes == 0 {
                &mut [][..]
            } else {
                // SAFETY: Same lifetime, ownership, and non-overlap invariants as `out_weights`.
                unsafe { std::slice::from_raw_parts_mut(s_dst as *mut u8, scales_bytes) }
            };
            // Wave 31 FC-H5: Zero `out_weights`/`out_scales` on gather failure/panic ONLY
            // after `wait_host_target_free` succeeded (never touching unused `staging_output`
            // and never racing with GPU reads if the wait failed/cancelled).
            let gather_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                reader.gather_resident_split_with_sequence(
                    planes,
                    ids,
                    out_weights,
                    out_scales,
                    sequence,
                )
            }))
            .unwrap_or_else(|_| Err("Engram reader panicked".into()));
            return match gather_result {
                Ok(pending) => {
                    std::sync::atomic::fence(Ordering::Release);
                    Ok(pending)
                }
                Err(error) => {
                    out_weights.fill(0);
                    out_scales.fill(0);
                    std::sync::atomic::fence(Ordering::Release);
                    Err(error)
                }
            };
        }
        *direct_host_used = false;
    }
    let pending = reader.gather_into_output_with_sequence(planes, ids, staging_output, sequence)?;
    deliver_to_host_targets_ptrs_checked(
        targets,
        retired,
        sequence,
        weights_bytes,
        scales_bytes,
        staging_output,
        stop,
    )?;
    Ok(pending)
}

#[allow(clippy::too_many_arguments)]
fn gather_and_deliver(
    reader: &mut reader::Reader,
    planes: &[Plane; 2],
    ids: &[i64],
    staging_output: &mut [u8],
    registry: &HostTargets,
    lane: usize,
    sequence: u64,
    stop: &AtomicBool,
    direct_host_used: &mut bool,
) -> Result<bool> {
    let direct_host = direct_host_gather_enabled();
    let Some((targets, _guard)) = registry.begin_delivery(lane) else {
        return gather_and_deliver_ptrs_checked(
            reader,
            planes,
            ids,
            staging_output,
            &[],
            &[],
            sequence,
            stop,
            direct_host,
            direct_host_used,
        );
    };
    match targets.as_slice() {
        [single] => gather_and_deliver_ptrs_checked(
            reader,
            planes,
            ids,
            staging_output,
            &[single.ptrs()],
            &[single.retired.as_ref()],
            sequence,
            stop,
            direct_host,
            direct_host_used,
        ),
        many => {
            let ptrs: Vec<HostTargetPtrs> = many.iter().map(HostTarget::ptrs).collect();
            let retired: Vec<&AtomicBool> = many.iter().map(|t| t.retired.as_ref()).collect();
            gather_and_deliver_ptrs_checked(
                reader,
                planes,
                ids,
                staging_output,
                &ptrs,
                &retired,
                sequence,
                stop,
                direct_host,
                direct_host_used,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gather_and_deliver_batch_ptrs_checked(
    reader: &mut reader::Reader,
    planes: &[Plane; 2],
    lane_ids: &[&[i64]],
    staging_outputs: &mut [&mut [u8]],
    lane_targets: &[&[HostTargetPtrs]],
    lane_retired: &[&[&AtomicBool]],
    sequence: u64,
    stop: &AtomicBool,
    direct_host: bool,
    direct_host_used: &mut [bool],
) -> Result<bool> {
    let count = lane_ids.len();
    if count == 0
        || staging_outputs.len() != count
        || lane_targets.len() != count
        || lane_retired.len() != count
        || direct_host_used.len() != count
    {
        return Err("invalid coalesced Engram batch arguments".into());
    }
    direct_host_used.fill(false);
    let [weights_row_bytes, scales_row_bytes] = planes.map(|p| p.row_bytes);
    for ids in lane_ids {
        reader::validate_row_ids(planes, ids)?;
    }

    let mut direct_spans: Vec<(usize, usize)> = Vec::with_capacity(count * 2);
    let mut direct_ptrs: Vec<Option<(usize, usize, usize, usize)>> = vec![None; count];

    for k in 0..count {
        let rows = lane_ids[k].len();
        let weights_bytes = rows
            .checked_mul(weights_row_bytes)
            .ok_or("Engram host delivery size overflow")?;
        let scales_bytes = rows
            .checked_mul(scales_row_bytes)
            .ok_or("Engram host delivery size overflow")?;
        let required = weights_bytes
            .checked_add(scales_bytes)
            .ok_or("Engram host delivery size overflow")?;
        if staging_outputs[k].len() != required {
            return Err("Engram staging size differs from row count".into());
        }
        if direct_host
            && let [target] = lane_targets[k]
            && let (Some((w_dst, w_cap)), Some((s_dst, s_cap))) = (target.weights, target.scales)
        {
            if weights_bytes > w_cap {
                return Err("Engram mapped-host weights buffer smaller than staged rows".into());
            }
            if scales_bytes > s_cap {
                return Err("Engram mapped-host scales buffer smaller than staged rows".into());
            }
            let ptrs_valid = (weights_bytes == 0 || w_dst != 0)
                && (scales_bytes == 0 || s_dst != 0)
                && !ranges_overlap(w_dst, weights_bytes, s_dst, scales_bytes)
                && !direct_spans.iter().any(|&(base, len)| {
                    ranges_overlap(base, len, w_dst, weights_bytes)
                        || ranges_overlap(base, len, s_dst, scales_bytes)
                });
            if ptrs_valid {
                if stop.load(Ordering::Acquire)
                    || lane_retired[k]
                        .first()
                        .is_some_and(|r| r.load(Ordering::Acquire))
                {
                    return Err("n-gram request cancelled".into());
                }
                wait_host_target_free(
                    target.free_word_ptr,
                    sequence,
                    stop,
                    lane_retired[k].first().copied(),
                )?;
                direct_host_used[k] = true;
                direct_ptrs[k] = Some((w_dst, weights_bytes, s_dst, scales_bytes));
                direct_spans.push((w_dst, weights_bytes));
                direct_spans.push((s_dst, scales_bytes));
            }
        }
    }

    let mut lane_outputs: Vec<reader::LaneOutput<'_>> = Vec::with_capacity(count);
    for (k, staging) in staging_outputs.iter_mut().enumerate() {
        let rows = lane_ids[k].len();
        let weights_bytes = rows * weights_row_bytes;
        let scales_bytes = rows * scales_row_bytes;
        if let Some((w_dst, w_len, s_dst, s_len)) = direct_ptrs[k] {
            let weights = if w_len == 0 {
                &mut [][..]
            } else {
                // SAFETY: `wait_host_target_free` observed the GPU release fence for `sequence`,
                // capacities and pairwise non-overlap across all lanes were validated above, and
                // targets remain live until `DeliveryGuard` drops after signaling.
                unsafe { std::slice::from_raw_parts_mut(w_dst as *mut u8, w_len) }
            };
            let scales = if s_len == 0 {
                &mut [][..]
            } else {
                // SAFETY: Same lifetime, ownership, and pairwise non-overlap invariants.
                unsafe { std::slice::from_raw_parts_mut(s_dst as *mut u8, s_len) }
            };
            lane_outputs.push(reader::LaneOutput { weights, scales });
        } else {
            let (weights, scales) = staging.split_at_mut(weights_bytes);
            lane_outputs.push(reader::LaneOutput {
                weights,
                scales: &mut scales[..scales_bytes],
            });
        }
    }

    let any_direct = direct_host_used.iter().any(|&used| used);
    let gather_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reader.gather_batch_into_lanes(planes, lane_ids, &mut lane_outputs, sequence)
    }))
    .unwrap_or_else(|_| Err("Engram reader panicked".into()));

    match gather_result {
        Ok(pending) => {
            drop(lane_outputs);
            if any_direct {
                std::sync::atomic::fence(Ordering::Release);
            }
            for k in 0..count {
                if !direct_host_used[k] && !lane_targets[k].is_empty() {
                    let rows = lane_ids[k].len();
                    deliver_to_host_targets_ptrs_checked(
                        lane_targets[k],
                        lane_retired[k],
                        sequence,
                        rows * weights_row_bytes,
                        rows * scales_row_bytes,
                        staging_outputs[k],
                        stop,
                    )?;
                }
            }
            Ok(pending)
        }
        Err(error) => {
            for out in &mut lane_outputs {
                out.weights.fill(0);
                out.scales.fill(0);
            }
            drop(lane_outputs);
            if any_direct {
                std::sync::atomic::fence(Ordering::Release);
            }
            Err(error)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gather_and_deliver_batch(
    reader: &mut reader::Reader,
    planes: &[Plane; 2],
    lane_ids: &[&[i64]],
    staging_outputs: &mut [&mut [u8]],
    registry: &HostTargets,
    job_lanes: &[usize],
    sequence: u64,
    stop: &AtomicBool,
    direct_host_used: &mut [bool],
) -> Result<bool> {
    let direct_host = direct_host_gather_enabled();
    let count = job_lanes.len();
    let Some((per_lane, _guard)) = registry.begin_delivery_lanes(job_lanes) else {
        let empty_targets = vec![&[][..]; count];
        let empty_retired = vec![&[][..]; count];
        return gather_and_deliver_batch_ptrs_checked(
            reader,
            planes,
            lane_ids,
            staging_outputs,
            &empty_targets,
            &empty_retired,
            sequence,
            stop,
            direct_host,
            direct_host_used,
        );
    };
    let ptrs_owned: Vec<Vec<HostTargetPtrs>> = per_lane
        .iter()
        .map(|targets| targets.iter().map(HostTarget::ptrs).collect())
        .collect();
    let retired_owned: Vec<Vec<&AtomicBool>> = per_lane
        .iter()
        .map(|targets| targets.iter().map(|t| t.retired.as_ref()).collect())
        .collect();
    let ptr_slices: Vec<&[HostTargetPtrs]> = ptrs_owned.iter().map(Vec::as_slice).collect();
    let retired_slices: Vec<&[&AtomicBool]> = retired_owned.iter().map(Vec::as_slice).collect();
    gather_and_deliver_batch_ptrs_checked(
        reader,
        planes,
        lane_ids,
        staging_outputs,
        &ptr_slices,
        &retired_slices,
        sequence,
        stop,
        direct_host,
        direct_host_used,
    )
}

struct Layer {
    per_rank: bool,
    staging: Vec<Arc<[Staging; STAGING_FRAMES]>>,
    host_targets: Arc<HostTargets>,
    senders: Vec<Option<mpsc::SyncSender<Job>>>,
    workers: Vec<JoinHandle<()>>,
    states: Vec<Mutex<[State; STAGING_FRAMES]>>,
    cancelled: Arc<AtomicBool>,
    /// TP3 fork (perf/engram-readahead): Some only for a table that reads ahead; its reader
    /// thread then parks instead of blocking on `sender`, so producers unpark `thread`.
    advisory: Option<(Arc<Advisory>, Thread)>,
}
impl Layer {
    fn wake(&self) {
        if let Some((_, thread)) = &self.advisory {
            thread.unpark();
        }
    }
    fn lane_routing(&self, rank: usize, ranks: usize) -> (usize, usize, usize) {
        if self.per_rank {
            (rank, 0, 1)
        } else {
            (0, rank, ranks)
        }
    }
}
impl Drop for Layer {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        for sender in &mut self.senders {
            sender.take();
        }
        // A read-ahead thread parks rather than blocking on the closed channel.
        self.wake();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Serve one real gather into its staging frame and release the frame (the reader loop body of
/// tp3-main, shared unchanged by both loops below).
#[allow(clippy::too_many_arguments)]
fn serve(
    reader: &mut reader::Reader,
    planes: &[Plane; 2],
    buffers: &[Staging; STAGING_FRAMES],
    host_targets: &HostTargets,
    row_bytes: usize,
    stop: &AtomicBool,
    ids_buf: &mut Vec<i64>,
    job: Job,
) {
    // Each frame stays owned until every rank retires its consuming graph.
    // The reader alone writes its data before publishing the ready flag.
    let buffers = &buffers[job.frame];
    let rows = job.requests.rows();
    let output = unsafe {
        std::slice::from_raw_parts_mut(buffers.data.address() as *mut u8, rows * row_bytes)
    };
    let mut direct_host_used = false;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if stop.load(Ordering::Acquire) {
            return Err("n-gram request cancelled".into());
        }
        job.requests.read_into(stop, ids_buf)?;
        gather_and_deliver(
            reader,
            planes,
            ids_buf,
            output,
            host_targets,
            job.lane,
            job.sequence,
            stop,
            &mut direct_host_used,
        )
    }))
    .unwrap_or_else(|_| Err("Engram reader panicked".into()));
    let has_pending_misses = match result {
        Ok(pending) => pending,
        Err(error) => {
            // In `direct_host` mode, `gather_and_deliver_ptrs_checked` already zeroed
            // `out_weights`/`out_scales` if and only if `wait_host_target_free` succeeded;
            // do not touch unused `staging_output`.
            if !direct_host_used {
                output.fill(0);
            }
            *buffers
                .error
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(error);
            stop.store(true, Ordering::Release);
            false
        }
    };
    // Release failed reads too, so graph shutdown can drain before reporting the error.
    buffers.signal(job.generation);
    if has_pending_misses {
        commit_gathered_misses_to_error(reader, &buffers.error, stop, || {});
    }
}

pub(crate) struct Shared {
    pub index: Arc<Index>,
    layers: Vec<Layer>,
    ranks: usize,
    max_tokens: usize,
    stats: Arc<Stats>,
    /// TP3 fork (perf/engram-readahead): any layer reads ahead.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    read_ahead: bool,
}
/// CPU/NVMe-loaded Engram table readers prior to binding CUDA staging memory and worker threads.
/// Loading readers has zero CUDA driver interaction and can safely overlap with GPU weight loading.
pub(crate) struct PreparedReaders {
    index: Arc<Index>,
    readers: Vec<reader::Reader>,
    stats: Arc<Stats>,
}

impl Shared {
    #[cfg(test)]
    pub(crate) fn layout_fixture(index: Index, ranks: usize) -> Arc<Self> {
        Arc::new(Self {
            index: Arc::new(index),
            layers: Vec::new(),
            ranks,
            max_tokens: 4096,
            stats: Arc::new(Stats::default()),
            read_ahead: false,
        })
    }

    /// Load RAM-resident planes and initialize disk/cache readers on CPU without touching CUDA.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_readers(
        index: Index,
        files: &[Arc<std::fs::File>],
        max_tokens: usize,
        storage: &[Storage],
        cache_bytes: u64,
        workers: usize,
        gather_threads: usize,
        resident_scales: bool,
    ) -> Result<PreparedReaders> {
        Self::load_readers_with_progress(
            index,
            files,
            max_tokens,
            storage,
            cache_bytes,
            workers,
            gather_threads,
            resident_scales,
            None,
        )
    }

    /// Load RAM-resident planes and initialize disk/cache readers on CPU, optionally accumulating
    /// loaded resident bytes into `progress`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_readers_with_progress(
        index: Index,
        files: &[Arc<std::fs::File>],
        max_tokens: usize,
        storage: &[Storage],
        cache_bytes: u64,
        workers: usize,
        gather_threads: usize,
        resident_scales: bool,
        progress: Option<&std::sync::atomic::AtomicU64>,
    ) -> Result<PreparedReaders> {
        Self::load_readers_with_progress_cancel(
            index,
            files,
            max_tokens,
            storage,
            cache_bytes,
            workers,
            gather_threads,
            resident_scales,
            progress,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_readers_with_progress_cancel(
        index: Index,
        files: &[Arc<std::fs::File>],
        max_tokens: usize,
        storage: &[Storage],
        cache_bytes: u64,
        workers: usize,
        gather_threads: usize,
        resident_scales: bool,
        progress: Option<&std::sync::atomic::AtomicU64>,
        cancel: Option<&AtomicBool>,
    ) -> Result<PreparedReaders> {
        if storage.len() != index.tables.len() {
            return Err("embedding table storage list does not match the table count".into());
        }
        if cache_bytes != 0 && storage.iter().all(|s| *s == Storage::Ram) {
            return Err("embedding row cache requires disk table storage".into());
        }
        let index = Arc::new(index);
        let stats = Arc::new(Stats::default());
        // Disk tables of this set share the row-cache budget in proportion to their bytes;
        // RAM-resident tables take none of it.
        let disk_bytes: u128 = index
            .tables
            .iter()
            .zip(storage)
            .filter(|(_, storage)| **storage == Storage::Disk)
            .flat_map(|(table, _)| &table.planes)
            .map(|plane| plane.nbytes as u128)
            .sum::<u128>()
            .max(1);
        // Wave 30 FC30-3: Load multiple embedding tables (e.g. DS4.1 L1 + L14) concurrently
        // while preserving deterministic table ordering in `readers`.
        let readers = if index.tables.len() > 1 {
            std::thread::scope(|scope| -> Result<Vec<_>> {
                let mut handles = Vec::with_capacity(index.tables.len());
                for (table_idx, (table, storage)) in index.tables.iter().zip(storage).enumerate() {
                    let ram = *storage == Storage::Ram;
                    let bytes: u128 = table.planes.iter().map(|plane| plane.nbytes as u128).sum();
                    let budget = if ram {
                        0
                    } else {
                        usize::try_from(cache_bytes as u128 * bytes / disk_bytes)
                            .map_err(|_| "embedding row cache exceeds host address range")?
                    };
                    let rows = max_tokens
                        .checked_mul(table.heads)
                        .ok_or("embedding row capacity exceeds host range")?;
                    let stats = stats.clone();
                    handles.push(
                        std::thread::Builder::new()
                            .name(format!("flare-engram-table-{table_idx}"))
                            .spawn_scoped(scope, move || {
                                reader::Reader::from_files_with_progress_cancel(
                                    files,
                                    &table.planes,
                                    ram,
                                    budget,
                                    rows,
                                    stats,
                                    workers,
                                    resident_scales && !ram,
                                    progress,
                                    cancel,
                                )
                                .map(|reader| reader.with_gather_threads(gather_threads))
                            })
                            .map_err(|e| format!("start Engram table loader: {e}"))?,
                    );
                }
                let mut readers = Vec::with_capacity(handles.len());
                let mut first_err: Option<Error> = None;
                for handle in handles {
                    match handle.join() {
                        Ok(Ok(reader)) => readers.push(reader),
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
                                first_err = Some("Engram table loader panicked".into());
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
                Ok(readers)
            })?
        } else {
            index
                .tables
                .iter()
                .zip(storage)
                .map(|(table, storage)| {
                    let ram = *storage == Storage::Ram;
                    let bytes: u128 = table.planes.iter().map(|plane| plane.nbytes as u128).sum();
                    let budget = if ram {
                        0
                    } else {
                        usize::try_from(cache_bytes as u128 * bytes / disk_bytes)
                            .map_err(|_| "embedding row cache exceeds host address range")?
                    };
                    let rows = max_tokens
                        .checked_mul(table.heads)
                        .ok_or("embedding row capacity exceeds host range")?;
                    reader::Reader::from_files_with_progress_cancel(
                        files,
                        &table.planes,
                        ram,
                        budget,
                        rows,
                        stats.clone(),
                        workers,
                        resident_scales && !ram,
                        progress,
                        cancel,
                    )
                    .map(|reader| reader.with_gather_threads(gather_threads))
                })
                .collect::<Result<Vec<_>>>()?
        };
        Ok(PreparedReaders {
            index,
            readers,
            stats,
        })
    }

    /// Attach previously loaded CPU readers to CUDA staging buffers and spawn reader threads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attach_readers(
        prepared: PreparedReaders,
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        pin_cpu_base: usize,
        prefetch: bool,
    ) -> Result<Arc<Self>> {
        Self::with_readers(
            prepared.index,
            prepared.readers,
            ranks,
            max_tokens,
            context,
            device,
            prepared.stats,
            pin_cpu_base,
            prefetch,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        index: Index,
        files: &[Arc<std::fs::File>],
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        storage: &[Storage],
        cache_bytes: u64,
        workers: usize,
        gather_threads: usize,
        resident_scales: bool,
        pin_cpu_base: usize,
        prefetch: bool,
    ) -> Result<Arc<Self>> {
        let prepared = Self::load_readers(
            index,
            files,
            max_tokens,
            storage,
            cache_bytes,
            workers,
            gather_threads,
            resident_scales,
        )?;
        Self::attach_readers(prepared, ranks, max_tokens, context, device, pin_cpu_base, prefetch)
    }

    fn with_readers(
        index: Arc<Index>,
        readers: Vec<reader::Reader>,
        ranks: usize,
        max_tokens: usize,
        context: usize,
        device: i32,
        stats: Arc<Stats>,
        pin_cpu_base: usize,
        prefetch: bool,
    ) -> Result<Arc<Self>> {
        if ranks == 0 || ranks > 16 || max_tokens == 0 || readers.len() != index.tables.len() {
            return Err("invalid embedding delivery geometry".into());
        }
        let stream = Stream::open(context, device)?;
        static ANNOUNCED_WAIT: std::sync::Once = std::sync::Once::new();
        ANNOUNCED_WAIT.call_once(|| {
            eprintln!(
                "[flare] engram request wait: {}",
                if engram_mwaitx_enabled() {
                    "MWAITX"
                } else {
                    "spin+nap"
                }
            );
        });
        let mut layers = Vec::new();
        let mut read_ahead = false;
        let mut next_pin_cpu = pin_cpu_base;
        let min_layer = index.tables.iter().map(|t| t.layer).min().unwrap_or(0);
        for (table, mut reader) in index.tables.iter().zip(readers) {
            let priority_layer = table.layer;
            let preemptible = priority_layer > min_layer;
            reader = reader.with_priority_layer(priority_layer, preemptible);
            let per_rank = table.per_rank && ranks > 1;
            let lanes = if per_rank { ranks } else { 1 };
            let staging_bytes = table.staging_payload_bytes(max_tokens)?;
            let mut staging = Vec::with_capacity(lanes);
            for _ in 0..lanes {
                let mut frames = Vec::with_capacity(STAGING_FRAMES);
                for _ in 0..STAGING_FRAMES {
                    frames.push(Staging {
                        data: stream.mapped_host_buffer(staging_bytes)?,
                        ready: stream.mapped_host_buffer(4)?,
                        error: Mutex::new(None),
                    });
                }
                let frames: Arc<[Staging; STAGING_FRAMES]> = Arc::new(
                    frames
                        .try_into()
                        .map_err(|_| "invalid Engram staging frame count")?,
                );
                staging.push(frames);
            }
            let planes = table.planes;
            let row_bytes = planes.iter().map(|plane| plane.row_bytes).sum::<usize>();
            let cancelled = Arc::new(AtomicBool::new(false));
            let host_targets = Arc::new(HostTargets::new(ranks, per_rank));
            let mut senders = Vec::with_capacity(lanes);
            let mut workers = Vec::new();
            let prefetch_cap = if prefetch {
                table.prefetch.as_ref().map_or(0, |&(_, cap)| cap)
            } else {
                0
            };
            let advisory = if per_rank && reader.ram_planes().is_some() {
                // Compact per-rank staging on a shared RAM table: keep one backing resident
                // table in host RAM and give each rank its own parallel reader thread and
                // compact staging frames.
                let ram_planes = reader.ram_planes().unwrap().clone();
                let gather_threads = reader.gather_threads();
                drop(reader);
                for (lane, lane_staging) in staging.iter().enumerate() {
                    let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
                    let buffers = lane_staging.clone();
                    let targets = host_targets.clone();
                    let stop = cancelled.clone();
                    let mut lane_reader = reader::Reader::resident(ram_planes.clone(), stats.clone())
                        .with_gather_threads(gather_threads)
                        .with_priority_layer(priority_layer, preemptible);
                    let pin_cpu = next_pin_cpu;
                    next_pin_cpu += 1;
                    let max_rows = max_tokens.saturating_mul(table.heads);
                    let worker = thread::Builder::new()
                        .name(format!("flare-{}-r{lane}", table.event))
                        .spawn(move || {
                            crate::os::pin_current_thread(pin_cpu);
                            let mut ids_buf: Vec<i64> = Vec::with_capacity(max_rows);
                            while let Ok(job) = receiver.recv() {
                                serve(
                                    &mut lane_reader,
                                    &planes,
                                    &buffers,
                                    &targets,
                                    row_bytes,
                                    &stop,
                                    &mut ids_buf,
                                    job,
                                );
                            }
                        })
                        .map_err(|e| format!("start Engram reader: {e}"))?;
                    senders.push(Some(sender));
                    workers.push(worker);
                }
                None
            } else {
                let reader_stats = stats.clone();
                let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES * lanes);
                let all_buffers = staging.clone();
                let targets = host_targets.clone();
                let stop = cancelled.clone();
                // TP3 fork (perf/engram-readahead): only a disk table with a row cache and a
                // predictable hash, with FLARE_ENGRAM_READ_AHEAD=1, gets advisory state.
                let advisory = read_ahead::advisory_for(&reader, table.hash.as_ref());
                if advisory.is_some() && prefetch_cap != 0 {
                    static ANNOUNCED_OVERRIDE: std::sync::Once = std::sync::Once::new();
                    ANNOUNCED_OVERRIDE.call_once(|| {
                        eprintln!(
                            "[flare] FLARE_ENGRAM_READ_AHEAD=1 overrides graph-driven advisory prefetch for disk-backed Engram tables"
                        );
                    });
                }
                let worker_advisory = advisory.clone();
                let hash = advisory.as_ref().and(table.hash.clone());
                let pin_cpu = next_pin_cpu;
                next_pin_cpu += 1;
                // One worker serves every rank whose rows this table holds; a rank-partitioned
                // table becomes a separate `Shared` with its own workers.
                let max_rows = max_tokens.saturating_mul(table.heads);
                let decode_max_rows = 128usize.saturating_mul(table.heads).max(128);
                let worker = thread::Builder::new()
                    .name(format!("flare-{}", table.event))
                    .spawn(move || {
                        crate::os::pin_current_thread(pin_cpu);
                        if let (Some(advisory), Some(hash)) = (worker_advisory, hash) {
                            read_ahead::run_reader(
                                receiver,
                                &advisory,
                                &hash,
                                &mut reader,
                                &planes,
                                &all_buffers,
                                &targets,
                                row_bytes,
                                &stop,
                                &reader_stats,
                            );
                            return;
                        }
                        let mut held: Vec<Job> = Vec::with_capacity(STAGING_FRAMES * lanes);
                        let mut warm = WarmAccumulator::new(lanes, prefetch_cap);
                        let mut ids_buf: Vec<i64> = Vec::with_capacity(max_rows);
                        let mut batch_jobs: Vec<Job> = Vec::with_capacity(lanes);
                        let mut batch_ids_buf: Vec<i64> =
                            Vec::with_capacity(decode_max_rows.saturating_mul(lanes));
                        let mut batch_id_ranges: Vec<(usize, usize)> = Vec::with_capacity(lanes);
                        let mut batch_advisories: Vec<Option<(u64, AdvisoryMailbox)>> =
                            Vec::with_capacity(lanes);
                        let mut batch_lanes: Vec<usize> = Vec::with_capacity(lanes);
                        let mut batch_direct_used: Vec<bool> = Vec::with_capacity(lanes);
                        let disk_batch = lanes > 1 && engram_disk_batch_enabled();
                        let coalesce_us = engram_disk_coalesce_us();
                        let mut multi_lane_spins = 0u32;
                        let mut channel_closed = false;
                        loop {
                            if !channel_closed {
                                loop {
                                    match receiver.try_recv() {
                                        Ok(job) => held.push(job),
                                        Err(mpsc::TryRecvError::Empty) => break,
                                        Err(mpsc::TryRecvError::Disconnected) => {
                                            channel_closed = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            // Wave 32.3 4A (Fix A5): Abort stale prefill advisory warming as soon
                            // as a newer decode-sized (or non-consecutive) sequence enters `held`.
                            if warm.should_abort_for_held(&held, decode_max_rows) {
                                warm.clear();
                            }

                            let ready_idx = held
                                .iter()
                                .enumerate()
                                .filter(|(_, job)| job.requests.is_ready(&stop))
                                .min_by_key(|(_, job)| (job.sequence, job.lane))
                                .map(|(idx, _)| idx);

                            // Wave 32.3 4A (Fix A2): Coalesce sibling TP ranks of the same sequence
                            // into ONE `DiskReader::gather` (`io_uring` submission), scatter to all
                            // ranks, signal all ranks simultaneously, and commit misses post-signal.
                            if ready_idx.is_some() && disk_batch && !stop.load(Ordering::Acquire) {
                                let target_seq = held
                                    .iter()
                                    .filter(|job| job.requests.is_ready(&stop))
                                    .map(|job| job.sequence)
                                    .min()
                                    .unwrap();
                                if coalesce_us > 0 {
                                    let ready_count = held
                                        .iter()
                                        .filter(|job| {
                                            job.sequence == target_seq
                                                && job.requests.is_ready(&stop)
                                        })
                                        .count();
                                    if ready_count < lanes {
                                        let deadline =
                                            Instant::now() + Duration::from_micros(coalesce_us);
                                        loop {
                                            if !channel_closed {
                                                loop {
                                                    match receiver.try_recv() {
                                                        Ok(job) => held.push(job),
                                                        Err(mpsc::TryRecvError::Empty) => break,
                                                        Err(mpsc::TryRecvError::Disconnected) => {
                                                            channel_closed = true;
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                            if stop.load(Ordering::Acquire) {
                                                break;
                                            }
                                            let ready_now = held
                                                .iter()
                                                .filter(|job| {
                                                    job.sequence == target_seq
                                                        && job.requests.is_ready(&stop)
                                                })
                                                .count();
                                            if ready_now >= lanes || Instant::now() >= deadline {
                                                break;
                                            }
                                            std::hint::spin_loop();
                                        }
                                    }
                                }
                                batch_jobs.clear();
                                let mut i = 0;
                                while i < held.len() {
                                    if held[i].sequence == target_seq
                                        && held[i].requests.is_ready(&stop)
                                    {
                                        batch_jobs.push(held.swap_remove(i));
                                    } else {
                                        i += 1;
                                    }
                                }
                                batch_jobs.sort_unstable_by_key(|job| job.lane);
                                let total_rows: usize = batch_jobs
                                    .iter()
                                    .try_fold(0usize, |acc, job| acc.checked_add(job.requests.rows()))
                                    .unwrap_or(usize::MAX);
                                let distinct_lanes = batch_jobs
                                    .windows(2)
                                    .all(|pair| pair[0].lane != pair[1].lane);
                                if batch_jobs.len() > 1
                                    && distinct_lanes
                                    && total_rows <= reader.max_batch_rows()
                                    && !stop.load(Ordering::Acquire)
                                {
                                    multi_lane_spins = 0;
                                    warm.begin_gather(target_seq);
                                    batch_ids_buf.clear();
                                    batch_id_ranges.clear();
                                    batch_advisories.clear();
                                    batch_lanes.clear();
                                    batch_direct_used.clear();
                                    batch_direct_used.resize(batch_jobs.len(), false);
                                    let mut staging_outputs: Vec<&mut [u8]> =
                                        Vec::with_capacity(batch_jobs.len());
                                    let mut job_meta: Vec<(usize, usize, u32)> =
                                        Vec::with_capacity(batch_jobs.len());
                                    let mut read_err: Option<Error> = None;
                                    for job in batch_jobs.drain(..) {
                                        let advisory = match job.requests {
                                            Requests::Device {
                                                sequence,
                                                advisory: Some(mailbox),
                                                ..
                                            } if prefetch_cap != 0 => Some((sequence, mailbox)),
                                            _ => None,
                                        };
                                        let rows = job.requests.rows();
                                        let buffers = &all_buffers[job.lane][job.frame];
                                        // SAFETY: `distinct_lanes` guarantees every job in this
                                        // batch owns a disjoint staging buffer.
                                        let output = unsafe {
                                            std::slice::from_raw_parts_mut(
                                                buffers.data.address() as *mut u8,
                                                rows * row_bytes,
                                            )
                                        };
                                        staging_outputs.push(output);
                                        batch_advisories.push(advisory);
                                        batch_lanes.push(job.lane);
                                        job_meta.push((job.lane, job.frame, job.generation));
                                        if read_err.is_none() {
                                            let start = batch_ids_buf.len();
                                            match std::panic::catch_unwind(
                                                std::panic::AssertUnwindSafe(|| {
                                                    if stop.load(Ordering::Acquire) {
                                                        return Err(
                                                            "n-gram request cancelled".into(),
                                                        );
                                                    }
                                                    job.requests.read_into(&stop, &mut ids_buf)?;
                                                    batch_ids_buf.extend_from_slice(&ids_buf);
                                                    Ok(())
                                                }),
                                            )
                                            .unwrap_or_else(|_| Err("Engram reader panicked".into()))
                                            {
                                                Ok(()) => {
                                                    batch_id_ranges
                                                        .push((start, batch_ids_buf.len()));
                                                }
                                                Err(err) => {
                                                    read_err = Some(err);
                                                    batch_id_ranges.push((start, start));
                                                }
                                            }
                                        } else {
                                            let start = batch_ids_buf.len();
                                            batch_id_ranges.push((start, start));
                                        }
                                    }
                                    let result = if let Some(err) = read_err {
                                        Err(err)
                                    } else {
                                        let lane_id_slices: Vec<&[i64]> = batch_id_ranges
                                            .iter()
                                            .map(|&(s, e)| &batch_ids_buf[s..e])
                                            .collect();
                                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                            || {
                                                gather_and_deliver_batch(
                                                    &mut reader,
                                                    &planes,
                                                    &lane_id_slices,
                                                    &mut staging_outputs,
                                                    &targets,
                                                    &batch_lanes,
                                                    target_seq,
                                                    &stop,
                                                    &mut batch_direct_used,
                                                )
                                            },
                                        ))
                                        .unwrap_or_else(|_| Err("Engram reader panicked".into()))
                                    };
                                    let has_pending_misses = match result {
                                        Ok(pending) => {
                                            // Snapshot every rank's advisory mailbox before
                                            // releasing any rank's ready flag.
                                            for (&lane, advisory) in
                                                batch_lanes.iter().zip(batch_advisories.drain(..))
                                            {
                                                warm.finish_gather(target_seq, lane, advisory);
                                            }
                                            pending
                                        }
                                        Err(error) => {
                                            for (k, output) in
                                                staging_outputs.iter_mut().enumerate()
                                            {
                                                if !batch_direct_used[k] {
                                                    output.fill(0);
                                                }
                                            }
                                            for &(lane, frame, _) in &job_meta {
                                                *all_buffers[lane][frame]
                                                    .error
                                                    .lock()
                                                    .unwrap_or_else(|poisoned| {
                                                        poisoned.into_inner()
                                                    }) = Some(error.clone());
                                            }
                                            stop.store(true, Ordering::Release);
                                            warm.clear();
                                            false
                                        }
                                    };
                                    // Signal ALL collected ranks together (0 us rank skew!).
                                    for &(lane, frame, generation) in &job_meta {
                                        all_buffers[lane][frame].signal(generation);
                                    }
                                    // Commit misses to RowCache ONCE after all ranks are released.
                                    if has_pending_misses {
                                        if stop.load(Ordering::Acquire) {
                                            reader.clear_pending_commit();
                                        } else if std::panic::catch_unwind(
                                            std::panic::AssertUnwindSafe(|| {
                                                reader.commit_misses();
                                            }),
                                        )
                                        .is_err()
                                        {
                                            warm.clear();
                                            let err: Error = "Engram reader panicked".into();
                                            for &(lane, frame, _) in &job_meta {
                                                *all_buffers[lane][frame]
                                                    .error
                                                    .lock()
                                                    .unwrap_or_else(|poisoned| {
                                                        poisoned.into_inner()
                                                    }) = Some(err.clone());
                                            }
                                            stop.store(true, Ordering::Release);
                                        }
                                    }
                                    continue;
                                }
                                // Fall back to single-job path (e.g. 1 ready lane or giant prefill
                                // exceeding CachedReader::max_rows): restore jobs into `held`.
                                held.extend(batch_jobs.drain(..));
                            }

                            let ready_idx = held
                                .iter()
                                .enumerate()
                                .filter(|(_, job)| job.requests.is_ready(&stop))
                                .min_by_key(|(_, job)| (job.sequence, job.lane))
                                .map(|(idx, _)| idx);

                            let action = if let Some(idx) = ready_idx {
                                Some(Ok(held.swap_remove(idx)))
                            } else if warm.has_warm_work() && !stop.load(Ordering::Acquire) {
                                None
                            } else if held.is_empty() {
                                if channel_closed {
                                    break;
                                }
                                match receiver.recv() {
                                    Ok(job) => {
                                        held.push(job);
                                        continue;
                                    }
                                    Err(_) => break,
                                }
                            } else if lanes == 1 {
                                // Single-lane WaitReady enters Requests::read directly so AMD
                                // Zen 4 MWAITX (or spin+nap) handles the wait with < 1 us wake.
                                Some(Ok(held.remove(0)))
                            } else {
                                Some(Err(()))
                            };

                            match action {
                                Some(Ok(job)) => {
                                    multi_lane_spins = 0;
                                    warm.begin_gather(job.sequence);
                                    // Each frame stays owned until every rank retires its consuming graph.
                                    // The reader alone writes its data before publishing the ready flag.
                                    let buffers = &all_buffers[job.lane][job.frame];
                                    let advisory = match job.requests {
                                        Requests::Device {
                                            sequence,
                                            advisory: Some(mailbox),
                                            ..
                                        } if prefetch_cap != 0 => Some((sequence, mailbox)),
                                        _ => None,
                                    };
                                    let rows = job.requests.rows();
                                    let output = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            buffers.data.address() as *mut u8,
                                            rows * row_bytes,
                                        )
                                    };
                                    let mut direct_host_used = false;
                                    let result = std::panic::catch_unwind(
                                        std::panic::AssertUnwindSafe(|| {
                                            if stop.load(Ordering::Acquire) {
                                                return Err("n-gram request cancelled".into());
                                            }
                                            job.requests.read_into(&stop, &mut ids_buf)?;
                                            gather_and_deliver(
                                                &mut reader,
                                                &planes,
                                                &ids_buf,
                                                output,
                                                &targets,
                                                job.lane,
                                                job.sequence,
                                                &stop,
                                                &mut direct_host_used,
                                            )
                                        }),
                                    )
                                    .unwrap_or_else(|_| Err("Engram reader panicked".into()));
                                    let has_pending_misses = match result {
                                        Ok(pending) => {
                                            // Snapshot the step's lookahead IDs before signalling the ready
                                            // flag so the GPU graph cannot advance and overwrite the mailbox.
                                            warm.finish_gather(job.sequence, job.lane, advisory);
                                            pending
                                        }
                                        Err(error) => {
                                            if !direct_host_used {
                                                output.fill(0);
                                            }
                                            *buffers
                                                .error
                                                .lock()
                                                .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                                                Some(error);
                                            stop.store(true, Ordering::Release);
                                            warm.clear();
                                            false
                                        }
                                    };
                                    // Release failed reads too, so graph shutdown can drain before reporting the error.
                                    buffers.signal(job.generation);
                                    if has_pending_misses {
                                        commit_gathered_misses_to_error(
                                            &mut reader,
                                            &buffers.error,
                                            &stop,
                                            || warm.clear(),
                                        );
                                    }
                                }
                                None => {
                                    multi_lane_spins = 0;
                                    let (batch, end) = warm.next_batch(reader.max_warm_rows());
                                    let warm_result = std::panic::catch_unwind(
                                        std::panic::AssertUnwindSafe(|| {
                                            reader.warm(&planes, batch)
                                        }),
                                    );
                                    match warm_result {
                                        Ok(Ok(_)) => warm.advance(end),
                                        Ok(Err(_)) if !reader.is_poisoned() => {
                                            // Benign non-poisoned advisory I/O error (counted in prefetch_errors).
                                            warm.advance(end);
                                        }
                                        Ok(Err(error)) => {
                                            eprintln!(
                                                "Engram advisory warm poisoned disk reader; failing the table: {error}"
                                            );
                                            poison_layer(&all_buffers, &stop, error);
                                            warm.clear();
                                        }
                                        Err(_) => {
                                            let error: Error =
                                                "Engram advisory warm panicked".into();
                                            eprintln!("{error}; failing the table");
                                            poison_layer(&all_buffers, &stop, error);
                                            warm.clear();
                                        }
                                    }
                                }
                                Some(Err(())) => {
                                    // Wave 32.3 4A (Fix A1): Multi-lane WaitReady arms AMD Zen 4
                                    // MONITORX/MWAITX on the earliest held device mailbox flag
                                    // (< 1 us coherent wake on GPU publish; bounded 25 us timer
                                    // ensures prompt observation of sibling lanes & cancellation).
                                    #[cfg(target_arch = "x86_64")]
                                    if engram_mwaitx_enabled() {
                                        if let Some(flag_ptr) = held
                                            .iter()
                                            .min_by_key(|job| (job.sequence, job.lane))
                                            .and_then(|job| job.requests.device_flag_ptr())
                                        {
                                            let flag = unsafe { &*(flag_ptr as *const AtomicU64) };
                                            let seen = flag.load(Ordering::Acquire);
                                            if !stop.load(Ordering::Acquire)
                                                && !held
                                                    .iter()
                                                    .any(|job| job.requests.is_ready(&stop))
                                            {
                                                let _ =
                                                    crate::execution::host_wait::wait_u64_mwaitx(
                                                        flag,
                                                        seen,
                                                        MULTI_LANE_MWAITX_LIMIT_US,
                                                    );
                                            }
                                            continue;
                                        }
                                    }
                                    // Fallback when MWAITX is unavailable/disabled: poll held jobs
                                    // and incoming sibling lanes without head-of-line blocking.
                                    if multi_lane_spins < SPIN_ROUNDS {
                                        std::hint::spin_loop();
                                    } else {
                                        yield_core(multi_lane_spins - SPIN_ROUNDS);
                                    }
                                    multi_lane_spins = multi_lane_spins.saturating_add(1);
                                }
                            }
                        }
                    })
                    .map_err(|e| format!("start Engram reader: {e}"))?;
                let advisory = advisory.map(|advisory| (advisory, worker.thread().clone()));
                for _ in 0..lanes {
                    senders.push(Some(sender.clone()));
                }
                workers.push(worker);
                advisory
            };
            read_ahead |= advisory.is_some();
            let states = (0..lanes)
                .map(|_| Mutex::new(std::array::from_fn(|_| State::default())))
                .collect();
            layers.push(Layer {
                per_rank,
                staging,
                host_targets,
                cancelled,
                senders,
                workers,
                states,
                advisory,
            });
        }
        stats.read_ahead.store(read_ahead, Ordering::Relaxed);
        Ok(Arc::new(Self {
            index,
            layers,
            ranks,
            max_tokens,
            stats,
            read_ahead,
        }))
    }

    #[cfg(feature = "server")]
    pub(crate) fn stats(&self) -> Arc<Stats> {
        self.stats.clone()
    }

    pub(crate) fn cache_bytes(&self) -> u64 {
        self.stats.cache_bytes.load(Ordering::Relaxed)
    }

    fn validate_start(&self, table: usize, rank: usize, sequence: u64, rows: usize) -> Result<()> {
        if rank >= self.ranks {
            return Err("invalid Engram submission identity".into());
        }
        if rows > self.max_tokens * self.index.tables[table].heads {
            return Err("Engram input exceeds staged capacity".into());
        }
        let layer = &self.layers[table];
        let (lane, state_rank, state_ranks) = layer.lane_routing(rank, self.ranks);
        let states = layer.states[lane].lock().unwrap();
        for staging in layer.staging[lane].iter() {
            if let Some(error) = staging.error.lock().unwrap().as_ref() {
                return Err(error.clone());
            }
        }
        let mut state = states[sequence as usize % STAGING_FRAMES];
        state.prepare(state_rank, sequence, rows, state_ranks)?;
        Ok(())
    }

    fn start(
        &self,
        table: usize,
        rank: usize,
        sequence: u64,
        requests: Requests,
    ) -> Result<(usize, u32)> {
        if rank >= self.ranks {
            return Err("invalid Engram submission identity".into());
        }
        let rows = requests.rows();
        if rows > self.max_tokens * self.index.tables[table].heads {
            return Err("Engram input exceeds staged capacity".into());
        }
        let layer = &self.layers[table];
        let (lane, state_rank, state_ranks) = layer.lane_routing(rank, self.ranks);
        let mut states = layer.states[lane].lock().unwrap();
        for staging in layer.staging[lane].iter() {
            if let Some(error) = staging.error.lock().unwrap().as_ref() {
                return Err(error.clone());
            }
        }
        let frame = sequence as usize % STAGING_FRAMES;
        let mut state = states[frame];
        let fresh = state.prepare(state_rank, sequence, rows, state_ranks)?;
        if fresh {
            layer.senders[lane]
                .as_ref()
                .unwrap()
                .send(Job {
                    lane,
                    frame,
                    generation: state.generation,
                    sequence,
                    requests,
                })
                .map_err(|_| "Engram reader disconnected")?;
            // No-op unless this table reads ahead (its thread parks instead of blocking in recv).
            layer.wake();
        }
        states[frame] = state;
        Ok((rows, state.generation))
    }
    fn finish(&self, rank: usize, sequence: u64) -> Result<()> {
        if rank >= self.ranks {
            return Err("invalid Engram submission identity".into());
        }
        let mut error = None;
        for layer in &self.layers {
            let (lane, state_rank, _) = layer.lane_routing(rank, self.ranks);
            let mut states = layer.states[lane].lock().unwrap();
            let frame = sequence as usize % STAGING_FRAMES;
            states[frame].finish(state_rank, sequence)?;
            error = error.or_else(|| layer.staging[lane][frame].error.lock().unwrap().clone());
        }
        error.map_or(Ok(()), Err)
    }
}

#[derive(Clone)]
pub struct Binding {
    pub(crate) shared: Arc<Shared>,
    pub(crate) rank: usize,
    pub(crate) events: Vec<usize>,
}
impl std::fmt::Debug for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngramBinding")
            .field("rank", &self.rank)
            .finish()
    }
}
struct Transfer {
    stream: Stream,
    flags: [usize; STAGING_FRAMES],
    weights: usize,
    scales: usize,
    weights_host: bool,
    scales_host: bool,
    /// When weights or scales live in `MAPPED_HOST`, GPU writes `sequence as u32` to
    /// `free_gpu` after `wait(inputs_ready)` so the CPU reader copies directly into mapped
    /// host memory without `cuMemcpyHtoDAsync_v2` (preventing synchronous H2H stream drain).
    host_free: Option<(usize, Arc<PinnedHost>)>,
    event: usize,
    request: Option<(usize, usize)>,
    prefetch: Option<AdvisoryMailbox>,
}
pub(crate) struct Transfers {
    binding: Binding,
    layers: Vec<Transfer>,
}
impl Drop for Transfers {
    fn drop(&mut self) {
        for (i, transfer) in self.layers.iter().enumerate() {
            if transfer.host_free.is_some() {
                let sync_ok = transfer.stream.synchronize().is_ok();
                if let Some(layer) = self.binding.shared.layers.get(i) {
                    if !sync_ok {
                        // Wave 31 FC-H5: On synchronize error, cancel the layer reader
                        // so any in-flight wait exits promptly before draining deliveries.
                        layer.cancelled.store(true, Ordering::Release);
                        layer.wake();
                    }
                    layer.host_targets.unregister_and_drain(self.binding.rank);
                }
            }
        }
    }
}
impl Transfers {
    pub fn new(binding: Binding, manifest: &ExecutionManifest) -> Result<Self> {
        if let Some(buffer) = manifest
            .buffers
            .iter()
            .find(|buffer| buffer.name == "readiness_timestamps")
        {
            if buffer.shape[1] / 3 != binding.shared.index.tables.len() {
                return Err(
                    "readiness interval count differs from the embedding table catalog".into(),
                );
            }
        }
        let mut transfers = Self {
            binding: binding.clone(),
            layers: Vec::with_capacity(binding.shared.index.tables.len()),
        };
        for (i, table) in binding.shared.index.tables.iter().enumerate() {
            let stream = Stream::open(manifest.context, manifest.device)?;
            let lane = if binding.shared.layers[i].per_rank {
                binding.rank
            } else {
                0
            };
            let mut flags = [0; STAGING_FRAMES];
            for (flag, staging) in flags
                .iter_mut()
                .zip(binding.shared.layers[i].staging[lane].iter())
            {
                *flag = stream.mapped_address(&staging.ready)?;
            }
            let resolve_mailbox = |name: &str| -> Result<(usize, usize)> {
                let buffer = manifest.buffer(name)?;
                let address = stream.host_address(buffer.address, buffer.nbytes)?;
                Ok((address, buffer.nbytes))
            };
            let request = table
                .request
                .as_deref()
                .map(|name| {
                    let (address, nbytes) = resolve_mailbox(name)?;
                    let required = binding
                        .shared
                        .max_tokens
                        .checked_mul(table.heads)
                        .and_then(|rows| rows.checked_add(1))
                        .and_then(|slots| slots.checked_mul(std::mem::size_of::<i64>()))
                        .ok_or("n-gram request mailbox exceeds host range")?;
                    if nbytes < required {
                        return Err("n-gram request mailbox is smaller than staged capacity".into());
                    }
                    Ok::<_, Error>((address, address + nbytes - 8))
                })
                .transpose()?;
            let prefetch = table
                .prefetch
                .as_ref()
                .map(|(name, max_rows)| {
                    let (address, nbytes) = resolve_mailbox(name)?;
                    let required = max_rows
                        .checked_add(2)
                        .and_then(|slots| slots.checked_mul(std::mem::size_of::<i64>()))
                        .ok_or("n-gram prefetch mailbox exceeds host range")?;
                    if nbytes < required {
                        return Err(
                            "n-gram prefetch mailbox is smaller than declared capacity".into(),
                        );
                    }
                    Ok::<_, Error>(AdvisoryMailbox {
                        address,
                        count: address + nbytes - 16,
                        flag: address + nbytes - 8,
                        max_rows: *max_rows,
                    })
                })
                .transpose()?;
            let weights_buf = manifest.buffer(&table.weights)?;
            let scales_buf = manifest.buffer(&table.scales)?;
            let weights_host_addr =
                stream.mapped_host_address(weights_buf.address, weights_buf.nbytes)?;
            let scales_host_addr =
                stream.mapped_host_address(scales_buf.address, scales_buf.nbytes)?;
            let host_free = if weights_host_addr.is_some() || scales_host_addr.is_some() {
                let free_word = Arc::new(stream.mapped_host_buffer(4)?);
                let free_gpu = stream.mapped_address(&free_word)?;
                binding.shared.layers[i].host_targets.register(
                    binding.rank,
                    HostTarget {
                        weights: weights_host_addr.map(|addr| (addr, weights_buf.nbytes)),
                        scales: scales_host_addr.map(|addr| (addr, scales_buf.nbytes)),
                        free_word: Arc::clone(&free_word),
                        retired: Arc::new(AtomicBool::new(false)),
                    },
                );
                Some((free_gpu, free_word))
            } else {
                None
            };
            transfers.layers.push(Transfer {
                stream,
                flags,
                weights: weights_buf.address,
                scales: scales_buf.address,
                weights_host: weights_host_addr.is_some(),
                scales_host: scales_host_addr.is_some(),
                host_free,
                event: binding.events[i],
                request,
                prefetch,
            });
        }
        Ok(transfers)
    }
    pub fn validate(&self, sequence: u64, tokens: usize, uploads: &[Upload<'_>]) -> Result<()> {
        for (i, (transfer, table)) in self
            .layers
            .iter()
            .zip(&self.binding.shared.index.tables)
            .enumerate()
        {
            let rows = if transfer.request.is_some() {
                tokens
                    .checked_mul(table.heads)
                    .ok_or("Engram row count overflow")?
            } else {
                let upload = uploads
                    .iter()
                    .find(|u| u.buffer == table.hashes)
                    .ok_or("step lacks n-gram hash IDs")?;
                if upload.offset != 0 || upload.bytes.len() % (table.heads * 8) != 0 {
                    return Err("invalid n-gram hash upload".into());
                }
                upload.bytes.len() / 8
            };
            self.binding
                .shared
                .validate_start(i, self.binding.rank, sequence, rows)?;
        }
        Ok(())
    }

    pub fn enqueue(
        &self,
        sequence: u64,
        tokens: usize,
        uploads: &[Upload<'_>],
        inputs_ready: &Event,
    ) -> Result<()> {
        self.enqueue_inner(sequence, tokens, uploads, inputs_ready, true)
    }

    /// Wave 32.3 4D (B4): Enqueue after `validate()` already succeeded on the same `sequence`
    /// with zero intervening mutation (skips duplicate per-layer state mutex lock acquisition).
    pub fn enqueue_prepared(
        &self,
        sequence: u64,
        tokens: usize,
        uploads: &[Upload<'_>],
        inputs_ready: &Event,
    ) -> Result<()> {
        self.enqueue_inner(sequence, tokens, uploads, inputs_ready, false)
    }

    fn enqueue_inner(
        &self,
        sequence: u64,
        tokens: usize,
        uploads: &[Upload<'_>],
        inputs_ready: &Event,
        validate_first: bool,
    ) -> Result<()> {
        if validate_first {
            self.validate(sequence, tokens, uploads)?;
        }
        for (i, (transfer, table)) in self
            .layers
            .iter()
            .zip(&self.binding.shared.index.tables)
            .enumerate()
        {
            let heads = table.heads;
            let requests = if let Some((address, flag)) = transfer.request {
                Requests::Device {
                    address,
                    flag,
                    sequence,
                    rows: tokens * heads,
                    advisory: transfer.prefetch,
                }
            } else {
                let upload = uploads
                    .iter()
                    .find(|u| u.buffer == table.hashes)
                    .ok_or("step lacks n-gram hash IDs")?;
                if upload.offset != 0 || upload.bytes.len() % (heads * 8) != 0 {
                    return Err("invalid n-gram hash upload".into());
                }
                Requests::Host(
                    upload
                        .bytes
                        .chunks_exact(8)
                        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                        .collect(),
                )
            };
            let (rows, generation) =
                self.binding
                    .shared
                    .start(i, self.binding.rank, sequence, requests)?;
            let frame = sequence as usize % STAGING_FRAMES;
            let lane = if self.binding.shared.layers[i].per_rank {
                self.binding.rank
            } else {
                0
            };
            let staging = &self.binding.shared.layers[i].staging[lane][frame];
            // The model stream records inputs_ready after the preceding graph, so DMA
            // cannot overwrite tables still consumed by that graph. Each graph waits for
            // its host gather before the following graph can overwrite the mailbox.
            transfer.stream.wait(inputs_ready)?;
            unsafe {
                if let Some((free_gpu, _)) = &transfer.host_free {
                    // Signal CPU reader once inputs_ready completes so mapped-host delivery
                    // never overwrites tables still read by the preceding graph, then wait
                    // for staged rows in one batched stream MemOp submission when supported.
                    transfer.stream.write_then_wait_value(
                        *free_gpu,
                        sequence as u32,
                        transfer.flags[frame],
                        generation,
                    )?;
                } else {
                    transfer
                        .stream
                        .wait_value(transfer.flags[frame], generation)?;
                }
                if !transfer.weights_host {
                    transfer.stream.upload(
                        transfer.weights,
                        &staging.data,
                        0,
                        rows * table.planes[0].row_bytes,
                    )?;
                }
                if !transfer.scales_host {
                    transfer.stream.upload(
                        transfer.scales,
                        &staging.data,
                        rows * table.planes[0].row_bytes,
                        rows * table.planes[1].row_bytes,
                    )?;
                }
                // The consumer is enqueued before a following submission re-records this event.
                transfer.stream.record_borrowed(transfer.event)?;
            }
        }
        Ok(())
    }
    pub fn finish(&self, sequence: u64) -> Result<()> {
        self.binding.shared.finish(self.binding.rank, sequence)
    }
    pub fn cancel(&self) {
        for layer in &self.binding.shared.layers {
            layer.cancelled.store(true, Ordering::Release);
            layer.wake();
        }
    }
    pub fn drain(&self) -> Result<()> {
        let mut error = None;
        for transfer in &self.layers {
            error = error.or(transfer.stream.synchronize().err());
        }
        error.map_or(Ok(()), Err)
    }
}

pub(crate) fn consumes(kind: GraphKind) -> bool {
    matches!(
        kind,
        GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::ScoredPrefill
            | GraphKind::Decode
            | GraphKind::Speculative
            | GraphKind::Mixed
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_budget_covers_two_payloads_and_ready_flags_per_table() {
        let table = Table {
            layer: 1,
            planes: [Plane { file: 0, offset: 0, nbytes: 1024, row_bytes: 64 },
                Plane { file: 0, offset: 1024, nbytes: 128, row_bytes: 8 }],
            heads: 4, per_rank: false, weights: "weights".into(), scales: "scales".into(),
            hashes: "hashes".into(), event: "ready".into(), request: None, hash: None,
            prefetch: None,
        };
        let index = Index { tables: vec![table.clone(), table] };
        assert_eq!(staging_bytes(&index, 128, 3).unwrap(), 2 * 2 * (128 * 4 * (64 + 8) + 4));
        assert!(staging_bytes(&index, usize::MAX, 1).is_err());

        // Per-rank compact staging multiplies staging frames by the rank count in the group.
        let compact = Table {
            layer: 1,
            planes: [Plane { file: 0, offset: 0, nbytes: 1024, row_bytes: 256 },
                Plane { file: 0, offset: 1024, nbytes: 32, row_bytes: 8 }],
            heads: 8, per_rank: true, weights: "weights".into(), scales: "scales".into(),
            hashes: "hashes".into(), event: "ready".into(), request: Some("requests".into()), hash: None,
            prefetch: None,
        };
        let legacy = Table { heads: 24, per_rank: false, ..compact.clone() };
        let compact_bytes = staging_bytes(&Index { tables: vec![compact] }, 16384, 3).unwrap();
        let legacy_bytes = staging_bytes(&Index { tables: vec![legacy] }, 16384, 3).unwrap();
        // Same total payload bytes across 3 ranks (3 * 8 == 24), plus 2 extra ready flags/frame.
        assert_eq!(compact_bytes - 3 * 2 * 4, legacy_bytes - 2 * 4);
    }

    #[test]
    fn two_frames_require_all_rank_retirement_before_reuse() {
        let mut states: [State; STAGING_FRAMES] = std::array::from_fn(|_| State::default());
        for sequence in 1..=2 {
            let state = &mut states[sequence as usize % STAGING_FRAMES];
            assert!(state.prepare(0, sequence, 24, 2).unwrap());
            assert!(!state.prepare(1, sequence, 24, 2).unwrap());
        }
        let first = &mut states[1];
        first.finish(0, 1).unwrap();
        assert!(first.prepare(0, 3, 48, 2).is_err());
        assert_eq!(first.sequence, 1);
        first.finish(1, 1).unwrap();
        assert!(first.prepare(0, 3, 48, 2).unwrap());
        assert_eq!(first.generation, 2);
        assert_eq!(first.rows, 48);
        assert_eq!(states[0].sequence, 2);
        assert_eq!(states[0].completed, 0);
    }

    #[test]
    fn frame_rejects_stale_duplicate_and_mismatched_rank_work() {
        let mut state = State::default();
        assert!(state.prepare(0, 0, 24, 2).is_err());
        assert!(state.prepare(2, 1, 24, 2).is_err());
        state.prepare(0, 1, 24, 2).unwrap();
        assert!(state.prepare(0, 1, 24, 2).is_err());
        assert!(state.prepare(1, 1, 48, 2).is_err());
        assert!(state.finish(1, 1).is_err());
        assert!(state.finish(0, 3).is_err());
        state.prepare(1, 1, 24, 2).unwrap();
        state.finish(0, 1).unwrap();
        assert!(state.finish(0, 1).is_err());
        state.finish(1, 1).unwrap();
        state.prepare(0, 3, 24, 2).unwrap();
        assert!(state.prepare(1, 1, 24, 2).is_err());
    }

    /// A device row set whose publication flag and cancellation the test owns.
    fn device_request(flag: &AtomicU64, ids: &[i64]) -> Requests {
        Requests::Device {
            address: ids.as_ptr() as usize,
            flag: flag as *const AtomicU64 as usize,
            sequence: 7,
            rows: ids.len(),
            advisory: None,
        }
    }

    /// Waits out the spin budget on any host, so a flag stored after it is stored
    /// while the reader is napping.
    const AFTER_SPIN: Duration = Duration::from_millis(5);

    #[test]
    fn device_request_wait_returns_ids_already_published() {
        let ids = [17i64, 31, 47];
        let flag = AtomicU64::new(7);
        assert_eq!(
            device_request(&flag, &ids).read(&AtomicBool::new(false)).unwrap(),
            ids
        );
    }

    #[test]
    fn device_request_read_into_reuses_scratch_buffer_without_reallocating() {
        let ids_a = [17i64, 31, 47];
        let ids_b = [99i64, 101];
        let flag = AtomicU64::new(7);
        let cancelled = AtomicBool::new(false);
        let mut scratch = Vec::with_capacity(8);
        let original_ptr = scratch.as_ptr();
        let original_cap = scratch.capacity();

        device_request(&flag, &ids_a)
            .read_into(&cancelled, &mut scratch)
            .unwrap();
        assert_eq!(scratch, ids_a);
        assert_eq!(scratch.as_ptr(), original_ptr);
        assert_eq!(scratch.capacity(), original_cap);

        device_request(&flag, &ids_b)
            .read_into(&cancelled, &mut scratch)
            .unwrap();
        assert_eq!(scratch, ids_b);
        assert_eq!(scratch.as_ptr(), original_ptr);
        assert_eq!(scratch.capacity(), original_cap);
    }

    #[test]
    fn device_request_wait_returns_ids_published_after_the_spin() {
        let ids = [17i64, 31, 47];
        let flag = AtomicU64::new(0);
        thread::scope(|scope| {
            let worker = scope.spawn(|| device_request(&flag, &ids).read(&AtomicBool::new(false)));
            thread::sleep(AFTER_SPIN);
            flag.store(7, Ordering::Release);
            assert_eq!(worker.join().unwrap().unwrap(), ids);
        });
    }

    #[test]
    fn device_request_wait_observes_cancellation_before_publication() {
        let ids = [17i64, 31, 47];
        let flag = AtomicU64::new(0);
        assert!(device_request(&flag, &ids)
            .read(&AtomicBool::new(true))
            .is_err());
    }

    #[test]
    fn device_request_wait_observes_cancellation_after_the_spin() {
        let ids = [17i64, 31, 47];
        let flag = AtomicU64::new(0);
        let cancelled = AtomicBool::new(false);
        thread::scope(|scope| {
            let worker = scope.spawn(|| device_request(&flag, &ids).read(&cancelled));
            thread::sleep(AFTER_SPIN);
            cancelled.store(true, Ordering::Release);
            assert!(worker.join().unwrap().is_err());
        });
    }

    #[test]
    fn engram_mwaitx_env_gating_and_fast_wake() {
        assert!(!parse_engram_mwaitx_env(None, None, false));
        assert!(!parse_engram_mwaitx_env(Some("1"), None, false));
        assert!(parse_engram_mwaitx_env(None, None, true));
        assert!(parse_engram_mwaitx_env(None, Some("auto"), true));
        assert!(parse_engram_mwaitx_env(None, Some("mwaitx"), true));
        assert!(!parse_engram_mwaitx_env(None, Some("pause"), true));
        assert!(!parse_engram_mwaitx_env(Some(""), Some("PAUSE"), true));
        assert!(parse_engram_mwaitx_env(Some("1"), Some("pause"), true));
        assert!(parse_engram_mwaitx_env(Some("1"), None, true));
        assert!(!parse_engram_mwaitx_env(Some("0"), None, true));
        assert!(!parse_engram_mwaitx_env(Some("off"), None, true));

        if !engram_mwaitx_enabled() {
            return;
        }
        #[repr(align(64))]
        struct AlignedFlag(AtomicU64);
        let ids = [17i64, 31, 47];
        let flag = AlignedFlag(AtomicU64::new(0));
        let cancelled = AtomicBool::new(false);
        thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let result = device_request(&flag.0, &ids).read(&cancelled);
                (Instant::now(), result)
            });
            // Wait well past any initial spin window so reader is parked in MWAITX.
            thread::sleep(AFTER_SPIN);
            let written_at = Instant::now();
            flag.0.store(7, Ordering::Release);
            let (woke_at, result) = worker.join().unwrap();
            assert_eq!(result.unwrap(), ids);
            let wake_latency = woke_at.saturating_duration_since(written_at);
            assert!(
                wake_latency < Duration::from_millis(5),
                "Engram MWAITX reader wake latency unexpectedly slow: {wake_latency:?}"
            );
        });
    }

    #[test]
    fn shared_ram_compact_tp3_gathers_interleaved_heads_per_rank_without_duplicating_table() {
        // Option B contract: 1x shared 24-head RAM table in host memory, while TP3 ranks
        // 0, 1, 2 each gather only their own 8 interleaved heads:
        //   rank 0 -> [0, 3, 6, 9, 12, 15, 18, 21]
        //   rank 1 -> [1, 4, 7, 10, 13, 16, 19, 22]
        //   rank 2 -> [2, 5, 8, 11, 14, 17, 20, 23]
        let world = 3usize;
        let canonical_heads = 24usize;
        let compact_heads = canonical_heads / world;
        let rows_per_head = 4usize;
        let total_rows = canonical_heads * rows_per_head;
        let weight_bytes = 256usize;
        let scale_bytes = 8usize;
        let row_bytes = weight_bytes + scale_bytes;

        let path = std::env::temp_dir().join(format!(
            "helios-engram-compact-tp3-shared-{}.bin",
            std::process::id()
        ));
        let mut blob = vec![0u8; total_rows * row_bytes];
        for row in 0..total_rows {
            let head = (row / rows_per_head) as u8;
            let local = (row % rows_per_head) as u8;
            let w_off = row * weight_bytes;
            for col in 0..weight_bytes {
                blob[w_off + col] = head.wrapping_mul(11).wrapping_add(local.wrapping_mul(3)).wrapping_add(col as u8);
            }
            let s_off = total_rows * weight_bytes + row * scale_bytes;
            for col in 0..scale_bytes {
                blob[s_off + col] = 100u8.wrapping_add(head).wrapping_add((col as u8) * 5).wrapping_add(local);
            }
        }
        std::fs::write(&path, &blob).unwrap();

        let planes = [
            Plane {
                file: 0,
                offset: 0,
                nbytes: total_rows * weight_bytes,
                row_bytes: weight_bytes,
            },
            Plane {
                file: 0,
                offset: (total_rows * weight_bytes) as u64,
                nbytes: total_rows * scale_bytes,
                row_bytes: scale_bytes,
            },
        ];
        let stats = Arc::new(Stats::default());
        let master = reader::Reader::open(&path, &planes, true, 0, 16, stats.clone()).unwrap();
        let ram_planes = master.ram_planes().expect("RAM table must expose shared Resident Arcs").clone();
        // Verify all 3 ranks share the exact same Resident allocations (1x host RAM, not 3x).
        let rank_readers: Vec<_> = (0..world)
            .map(|_| reader::Reader::resident(ram_planes.clone(), stats.clone()).with_gather_threads(1))
            .collect();
        drop(master);
        // 1 copy in `ram_planes` + 3 clones in `rank_readers` == 4 strong refs to the SAME Resident.
        assert_eq!(Arc::strong_count(&ram_planes[0]), 1 + world);
        assert_eq!(Arc::strong_count(&ram_planes[1]), 1 + world);

        // Two tokens: token 0 picks offset 1 within each head; token 1 picks offset 3.
        let tokens = 2usize;
        let expected_heads: [[usize; 8]; 3] = [
            [0, 3, 6, 9, 12, 15, 18, 21],
            [1, 4, 7, 10, 13, 16, 19, 22],
            [2, 5, 8, 11, 14, 17, 20, 23],
        ];
        let mut states: Vec<[State; STAGING_FRAMES]> = (0..world)
            .map(|_| std::array::from_fn(|_| State::default()))
            .collect();
        for (rank, mut reader) in rank_readers.into_iter().enumerate() {
            // Each per-rank lane has independent State (ranks = 1), so every rank submits fresh=true.
            assert!(states[rank][1].prepare(0, 1, tokens * compact_heads, 1).unwrap());
            let mut ids = Vec::with_capacity(tokens * compact_heads);
            for (t, offset_in_head) in [1usize, 3usize].into_iter().enumerate() {
                let _ = t;
                for &head in &expected_heads[rank] {
                    ids.push((head * rows_per_head + offset_in_head) as i64);
                }
            }
            let mut out = vec![0u8; ids.len() * row_bytes];
            reader.gather(&planes, &ids, &mut out).unwrap();
            let scale_base = ids.len() * weight_bytes;
            for (slot, &row_id) in ids.iter().enumerate() {
                let row = row_id as usize;
                assert_eq!(
                    &out[slot * weight_bytes..(slot + 1) * weight_bytes],
                    &blob[row * weight_bytes..(row + 1) * weight_bytes],
                    "rank {rank} slot {slot} weight mismatch for row {row}"
                );
                assert_eq!(
                    &out[scale_base + slot * scale_bytes..scale_base + (slot + 1) * scale_bytes],
                    &blob[total_rows * weight_bytes + row * scale_bytes
                        ..total_rows * weight_bytes + (row + 1) * scale_bytes],
                    "rank {rank} slot {slot} scale mismatch for row {row}"
                );
            }
            states[rank][1].finish(0, 1).unwrap();
        }
        std::fs::remove_file(path).unwrap();
    }

    #[cfg(feature = "server")]
    #[test]
    fn metrics_are_unchanged_without_read_ahead() {
        let stats = Stats::default();
        let mut off = String::new();
        stats.render(&mut off);
        assert!(!off.contains("read_ahead"));
        stats.read_ahead.store(true, Ordering::Relaxed);
        let mut on = String::new();
        stats.render(&mut on);
        assert!(on.starts_with(&off) && on.contains("flare_engram_read_ahead_rows_total 0"));
    }

    #[test]
    fn advisory_mailbox_snapshot_validates_sequence_and_clamps_row_count() {
        let storage = [11i64, 22, 33, 44, 3, 9];
        let mailbox = AdvisoryMailbox {
            address: storage.as_ptr() as usize,
            count: unsafe { storage.as_ptr().add(4) } as usize,
            flag: unsafe { storage.as_ptr().add(5) } as usize,
            max_rows: 4,
        };
        let mut out = vec![99];
        // Mismatched sequence yields empty snapshot.
        mailbox.snapshot(8, &mut out);
        assert!(out.is_empty());
        // Matching sequence copies exact count.
        mailbox.snapshot(9, &mut out);
        assert_eq!(out, vec![11, 22, 33]);
        // Excessive count is clamped to max_rows.
        unsafe { std::ptr::write_volatile(mailbox.count as *mut i64, 999) };
        mailbox.snapshot(9, &mut out);
        assert_eq!(out, vec![11, 22, 33, 44]);
        // Non-positive count yields empty snapshot.
        unsafe { std::ptr::write_volatile(mailbox.count as *mut i64, 0) };
        mailbox.snapshot(9, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn reader_action_prefers_ready_or_cancelled_gather_over_advisory_warming() {
        let ids = [3i64, 7];
        let flag = AtomicU64::new(0);
        let cancelled = AtomicBool::new(false);
        let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
        let mut held = None;

        // Idle with advisory work warms immediately.
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Warm
        );
        // Enqueue an unpublished device job: reader holds it and yields to warming.
        sender
            .send(Job {
                lane: 0,
                frame: 0,
                generation: 1,
                sequence: 5,
                requests: Requests::Device {
                    address: ids.as_ptr() as usize,
                    flag: &flag as *const AtomicU64 as usize,
                    sequence: 5,
                    rows: ids.len(),
                    advisory: None,
                },
            })
            .unwrap();
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Warm
        );
        assert!(held.is_some());
        // Once published, the held gather immediately outranks warming.
        flag.store(5, Ordering::Release);
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Gather
        );
        held = None;

        // An unpublished held job must still yield Gather when cancelled so its frame releases.
        flag.store(0, Ordering::Release);
        sender
            .send(Job {
                lane: 0,
                frame: 1,
                generation: 2,
                sequence: 6,
                requests: Requests::Device {
                    address: ids.as_ptr() as usize,
                    flag: &flag as *const AtomicU64 as usize,
                    sequence: 6,
                    rows: ids.len(),
                    advisory: None,
                },
            })
            .unwrap();
        assert_eq!(
            next_reader_action(&mut held, &receiver, false, &cancelled),
            ReaderAction::WaitReady
        );
        cancelled.store(true, Ordering::Release);
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Gather
        );
        held = None;
        // Disconnecting with nothing held exits cleanly.
        drop(sender);
        assert_eq!(
            next_reader_action(&mut held, &receiver, true, &cancelled),
            ReaderAction::Exit
        );
    }

    #[test]
    fn multi_lane_per_rank_warm_accumulates_all_lanes_and_waits_for_step_completion() {
        let lane0_buf = [10i64, 11, 2, 5];
        let lane1_buf = [20i64, 21, 22, 3, 5];
        let lane2_buf = [30i64, 1, 5];
        let mk_mailbox = |buf: &[i64]| AdvisoryMailbox {
            address: buf.as_ptr() as usize,
            count: unsafe { buf.as_ptr().add(buf.len() - 2) } as usize,
            flag: unsafe { buf.as_ptr().add(buf.len() - 1) } as usize,
            max_rows: buf.len() - 2,
        };

        let mut warm = WarmAccumulator::new(3, 8);
        assert!(!warm.has_warm_work());

        // Lane 0 finishes step 5: accumulates lane 0 rows, but warming MUST NOT run yet.
        warm.begin_gather(5);
        warm.finish_gather(5, 0, Some((5, mk_mailbox(&lane0_buf))));
        assert!(!warm.has_warm_work());

        // Lane 1 finishes step 5: must NOT discard lane 0's rows, warming still gated.
        warm.begin_gather(5);
        warm.finish_gather(5, 1, Some((5, mk_mailbox(&lane1_buf))));
        assert!(!warm.has_warm_work());

        // Lane 2 finishes step 5: all 3 lanes complete -> warming enabled with all 6 rows!
        warm.begin_gather(5);
        warm.finish_gather(5, 2, Some((5, mk_mailbox(&lane2_buf))));
        assert!(warm.has_warm_work());

        // Clamped micro-batch respects reader max_rows = 4 without dropping the tail.
        let (first, end1) = warm.next_batch(4);
        assert_eq!(first, &[10, 11, 20, 21]);
        warm.advance(end1);
        assert!(warm.has_warm_work());
        let (second, end2) = warm.next_batch(4);
        assert_eq!(second, &[22, 30]);
        warm.advance(end2);
        assert!(!warm.has_warm_work());

        // Starting step 6 clears any unconsumed tail from step 5 and re-gates warming.
        warm.begin_gather(6);
        warm.finish_gather(6, 0, Some((5, mk_mailbox(&lane0_buf))));
        assert!(!warm.has_warm_work());
    }

    #[test]
    fn deferred_commit_populates_output_before_cache_insertion() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-deferred-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * (80 + 10))
            .map(|i| ((i * 29 + 7) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: 0,
                nbytes: rows * 80,
                row_bytes: 80,
            },
            Plane {
                file: 0,
                offset: (rows * 80) as u64,
                nbytes: rows * 10,
                row_bytes: 10,
            },
        ];
        let stats = Arc::new(Stats::default());
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            4096,
            16,
            stats.clone(),
            1,
            false,
        )
        .unwrap();
        let mut reference = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            16,
            Arc::default(),
            1,
            false,
        )
        .unwrap();
        let ids = [3i64, 17, 3, -1];
        let mut output = vec![0xa5u8; ids.len() * 90];
        let pending = reader
            .gather_into_output(&planes, &ids, &mut output)
            .unwrap();
        assert!(pending);
        assert_eq!(stats.gathers.load(Ordering::Relaxed), 1);
        let gather_ns_before_commit = stats.gather_ns.load(Ordering::Relaxed);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);
        let mut ref_output = vec![0x3cu8; ids.len() * 90];
        reference.gather(&planes, &ids, &mut ref_output).unwrap();
        assert_eq!(output, ref_output);
        drop(reference);
        assert_eq!(&output[..80], &bytes[3 * 80..4 * 80]);
        assert_eq!(&output[80..160], &bytes[17 * 80..18 * 80]);
        assert_eq!(&output[160..240], &bytes[3 * 80..4 * 80]);
        assert_eq!(&output[240..320], &[0u8; 80]);
        assert_eq!(&output[320..330], &bytes[rows * 80 + 3 * 10..rows * 80 + 4 * 10]);
        assert_eq!(&output[330..340], &bytes[rows * 80 + 17 * 10..rows * 80 + 18 * 10]);
        assert_eq!(&output[340..350], &bytes[rows * 80 + 3 * 10..rows * 80 + 4 * 10]);
        assert_eq!(&output[350..360], &[0u8; 10]);

        reader.commit_misses();
        assert_eq!(stats.gathers.load(Ordering::Relaxed), 1);
        assert_eq!(
            stats.gather_ns.load(Ordering::Relaxed),
            gather_ns_before_commit
        );
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 2);
        #[cfg(feature = "server")]
        {
            let mut rendered = String::new();
            stats.render(&mut rendered);
            assert!(rendered.contains(
                "# HELP flare_engram_gather_nanoseconds_total Wall time staging embedding row gathers before signaling readiness, excluding deferred row-cache insertion."
            ));
        }

        let reads_after_first = stats.disk_reads.load(Ordering::Relaxed);
        let mut second = vec![0x5au8; ids.len() * 90];
        assert!(
            !reader
                .gather_into_output(&planes, &ids, &mut second)
                .unwrap()
        );
        assert_eq!(second, output);
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_after_first);

        // Overflow the bounded 4-way sets across batches to verify batched added/evicted counts.
        let capacity = stats.capacity_rows.load(Ordering::Relaxed) as usize;
        assert!(capacity > 0 && capacity < rows);
        let mut sweep_out = vec![0u8; 16 * 90];
        for chunk in (0..rows as i64).collect::<Vec<_>>().chunks(16) {
            if reader
                .gather_into_output(&planes, chunk, &mut sweep_out[..chunk.len() * 90])
                .unwrap()
            {
                reader.commit_misses();
            }
        }
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), capacity as u64);
        assert!(stats.evictions.load(Ordering::Relaxed) > 0);
        drop(reader);

        let mut uncached = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            0,
            16,
            Arc::default(),
            1,
            false,
        )
        .unwrap();
        let mut padding_only = vec![0xffu8; 90];
        assert!(
            !uncached
                .gather_into_output(&planes, &[-1], &mut padding_only)
                .unwrap()
        );
        assert_eq!(padding_only, vec![0u8; 90]);
        let mut uncached_out = vec![0u8; ids.len() * 90];
        assert!(
            !uncached
                .gather_into_output(&planes, &ids, &mut uncached_out)
                .unwrap()
        );
        assert_eq!(uncached_out, output);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn pending_commit_clears_across_validation_errors_disk_errors_and_warming() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-pending-commit-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * 90)
            .map(|i| ((i * 19 + 11) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: 0,
                nbytes: rows * 80,
                row_bytes: 80,
            },
            Plane {
                file: 0,
                offset: (rows * 80) as u64,
                nbytes: rows * 10,
                row_bytes: 10,
            },
        ];
        let stats = Arc::new(Stats::default());
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
        let mut reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            4,
            stats.clone(),
            1,
            false,
        )
        .unwrap();

        // 1. Staging size mismatch in Reader::gather_into_output clears prior pending_commit.
        let mut out = vec![0u8; 2 * 90];
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        assert!(reader.gather_into_output(&planes, &[3], &mut out).is_err());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);

        // 2. Out-of-range row ID in Reader::gather_into_output clears prior pending_commit.
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        let mut one = vec![0u8; 90];
        assert!(
            reader
                .gather_into_output(&planes, &[rows as i64], &mut one)
                .is_err()
        );
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);

        // 3. Workspace max_rows overflow in CachedReader::gather_into_output clears prior pending_commit.
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        let mut five = vec![0u8; 5 * 90];
        assert!(
            reader
                .gather_into_output(&planes, &[1, 2, 3, 4, 5], &mut five)
                .is_err()
        );
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 0);

        // 4. Advisory warm (including multi-chunk batches past max_rows) clears prior
        // uncommitted misses and never leaves stale commit state.
        assert!(reader.gather_into_output(&planes, &[3, 17], &mut out).unwrap());
        assert_eq!(reader.warm(&planes, &[42, 43, 44, 45, 46]).unwrap(), 5);
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 5);
        assert_eq!(stats.prefetch_rows_loaded.load(Ordering::Relaxed), 5);
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 5);
        let reads_before_probe = stats.disk_reads.load(Ordering::Relaxed);
        assert!(!reader.gather_into_output(&planes, &[42, 46], &mut out).unwrap());
        assert_eq!(stats.disk_reads.load(Ordering::Relaxed), reads_before_probe);
        assert!(reader.gather_into_output(&planes, &[3], &mut one).unwrap());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 6);

        // 5. Disk read failures in gather_into_output and warm clear pending state so
        // truncated bytes never enter RowCache.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(0)
            .unwrap();
        assert!(reader.gather_into_output(&planes, &[25], &mut one).is_err());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 6);
        assert!(reader.warm(&planes, &[26]).is_err());
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 6);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn worker_catches_commit_panic_and_drains_pipelined_frame_or_skips_on_stop() {
        let path = std::env::temp_dir().join(format!(
            "helios-engram-commit-panic-{}.bin",
            std::process::id()
        ));
        let rows = 64;
        let bytes: Vec<u8> = (0..rows * 90)
            .map(|i| ((i * 37 + 5) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let planes = [
            Plane {
                file: 0,
                offset: 0,
                nbytes: rows * 80,
                row_bytes: 80,
            },
            Plane {
                file: 0,
                offset: (rows * 80) as u64,
                nbytes: rows * 10,
                row_bytes: 10,
            },
        ];
        let file = Arc::new(crate::os::direct_file(&path, false).unwrap());

        // Teardown path: when `stop` is already set after staging, `commit_gathered_misses`
        // skips `commit_misses` (even if `RowCache` payload is truncated) and clears state.
        let teardown_stats = Arc::new(Stats::default());
        let mut teardown_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            8,
            teardown_stats.clone(),
            1,
            false,
        )
        .unwrap();
        let mut staged = vec![0u8; 2 * 90];
        assert!(
            teardown_reader
                .gather_into_output(&planes, &[3, 17], &mut staged)
                .unwrap()
        );
        teardown_reader.truncate_cache_payload_for_test();
        let teardown_ready = AtomicU32::new(0);
        let teardown_error = Mutex::new(None);
        let teardown_frame = WorkerFrame {
            data: staged.as_mut_ptr() as usize,
            data_bytes: staged.len(),
            ready: &teardown_ready,
            error: &teardown_error,
        };
        let teardown_stop = AtomicBool::new(true);
        let mut pending_warm = vec![19i64, 23];
        let mut warm_cursor = 0usize;
        commit_gathered_misses(
            &mut teardown_reader,
            &teardown_frame,
            &teardown_stop,
            &mut pending_warm,
            &mut warm_cursor,
        );
        assert!(teardown_error.lock().unwrap().is_none());
        assert_eq!(teardown_stats.resident_rows.load(Ordering::Relaxed), 0);
        teardown_reader.commit_misses();
        assert_eq!(teardown_stats.resident_rows.load(Ordering::Relaxed), 0);
        drop(teardown_reader);

        // Worker panic path (`STAGING_FRAMES = 2`): frame 0 stages misses and signals ready = 1,
        // then panics inside `commit_misses`. The worker must catch the panic, record the error,
        // set `stop = true`, and release pipelined frame 1 (whose device flag is still 0) instead
        // of unwinding and leaving frame 1 hung.
        let worker_stats = Arc::new(Stats::default());
        let mut worker_reader = reader::Reader::from_files(
            std::slice::from_ref(&file),
            &planes,
            false,
            1 << 20,
            8,
            worker_stats.clone(),
            1,
            false,
        )
        .unwrap();
        worker_reader.truncate_cache_payload_for_test();

        let mut frame0_bytes = vec![0xa5u8; 2 * 90];
        let mut frame1_bytes = vec![0x5au8; 2 * 90];
        let frame0_ptr = frame0_bytes.as_mut_ptr() as usize;
        let frame0_len = frame0_bytes.len();
        let frame1_ptr = frame1_bytes.as_mut_ptr() as usize;
        let frame1_len = frame1_bytes.len();
        let ready = [AtomicU32::new(0), AtomicU32::new(0)];
        let errors: [Mutex<Option<Error>>; STAGING_FRAMES] =
            std::array::from_fn(|_| Mutex::new(None));
        let stop = AtomicBool::new(false);

        let frame0_ids = [3i64, 17];
        let frame0_flag = AtomicU64::new(1);
        let advisory_storage = [19i64, 23, 2, 1];
        let advisory = AdvisoryMailbox {
            address: advisory_storage.as_ptr() as usize,
            count: unsafe { advisory_storage.as_ptr().add(2) } as usize,
            flag: unsafe { advisory_storage.as_ptr().add(3) } as usize,
            max_rows: 2,
        };
        let frame1_ids = [7i64, 11];
        let frame1_flag = AtomicU64::new(0);

        let (sender, receiver) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
        sender
            .send(Job {
                lane: 0,
                frame: 0,
                generation: 1,
                sequence: 1,
                requests: Requests::Device {
                    address: frame0_ids.as_ptr() as usize,
                    flag: &frame0_flag as *const AtomicU64 as usize,
                    sequence: 1,
                    rows: frame0_ids.len(),
                    advisory: Some(advisory),
                },
            })
            .unwrap();
        sender
            .send(Job {
                lane: 0,
                frame: 1,
                generation: 2,
                sequence: 2,
                requests: Requests::Device {
                    address: frame1_ids.as_ptr() as usize,
                    flag: &frame1_flag as *const AtomicU64 as usize,
                    sequence: 2,
                    rows: frame1_ids.len(),
                    advisory: None,
                },
            })
            .unwrap();
        drop(sender);

        thread::scope(|scope| {
            let stop_ref = &stop;
            let frames = [
                WorkerFrame {
                    data: frame0_ptr,
                    data_bytes: frame0_len,
                    ready: &ready[0],
                    error: &errors[0],
                },
                WorkerFrame {
                    data: frame1_ptr,
                    data_bytes: frame1_len,
                    ready: &ready[1],
                    error: &errors[1],
                },
            ];
            let handle = scope.spawn(move || {
                run_reader_worker(&mut worker_reader, planes, 2, 2, frames, &receiver, stop_ref);
            });
            handle.join().unwrap();
        });

        assert!(stop.load(Ordering::Acquire));
        assert_eq!(ready[0].load(Ordering::Acquire), 1);
        assert_eq!(ready[1].load(Ordering::Acquire), 2);
        assert_eq!(&frame0_bytes[..80], &bytes[3 * 80..4 * 80]);
        assert_eq!(&frame0_bytes[80..160], &bytes[17 * 80..18 * 80]);
        assert_eq!(frame1_bytes, vec![0u8; 2 * 90]);
        assert!(
            errors[0]
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|e| e.to_string().contains("panicked"))
        );
        assert!(
            errors[1]
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|e| e.to_string().contains("cancelled"))
        );
        assert_eq!(worker_stats.prefetch_rows_loaded.load(Ordering::Relaxed), 0);

        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn mapped_host_delivery_orders_on_gpu_free_word_across_ranks_and_pipelined_frames() {
        // Simulate 3 TP ranks whose weights and scales live in MAPPED_HOST memory.
        let weights_bytes = 64usize;
        let scales_bytes = 16usize;
        let mut r0_w = vec![0xAAu8; weights_bytes];
        let mut r0_s = vec![0xBBu8; scales_bytes];
        let mut r1_w = vec![0xCCu8; weights_bytes];
        let mut r1_s = vec![0xDDu8; scales_bytes];
        let mut r2_w = vec![0xEEu8; weights_bytes];
        let mut r2_s = vec![0xFFu8; scales_bytes];
        let free_words = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
        let stop = AtomicBool::new(false);

        let targets = [
            HostTargetPtrs {
                weights: Some((r0_w.as_mut_ptr() as usize, weights_bytes)),
                scales: Some((r0_s.as_mut_ptr() as usize, scales_bytes)),
                free_word_ptr: &free_words[0] as *const AtomicU32 as usize,
            },
            HostTargetPtrs {
                weights: Some((r1_w.as_mut_ptr() as usize, weights_bytes)),
                scales: Some((r1_s.as_mut_ptr() as usize, scales_bytes)),
                free_word_ptr: &free_words[1] as *const AtomicU32 as usize,
            },
            HostTargetPtrs {
                weights: Some((r2_w.as_mut_ptr() as usize, weights_bytes)),
                scales: Some((r2_s.as_mut_ptr() as usize, scales_bytes)),
                free_word_ptr: &free_words[2] as *const AtomicU32 as usize,
            },
        ];

        // Sequence 1..=4 (2-frame pipelining across 4 consecutive steps):
        // verify reader blocks until GPU releases each rank's free_word == seq, then copies exact bytes.
        for seq in 1u64..=4 {
            let mut staging = vec![0u8; weights_bytes + scales_bytes];
            for (i, b) in staging[..weights_bytes].iter_mut().enumerate() {
                *b = ((seq as usize * 17 + i) & 0xFF) as u8;
            }
            for (i, b) in staging[weights_bytes..].iter_mut().enumerate() {
                *b = ((seq as usize * 31 + i) & 0xFF) as u8;
            }
            let staging_ref = &staging;
            let free_ref = &free_words;
            let stop_ref = &stop;
            let delivered = AtomicBool::new(false);
            let delivered_ref = &delivered;

            thread::scope(|scope| {
                let reader = scope.spawn(move || {
                    deliver_to_host_targets_ptrs(
                        &targets,
                        seq,
                        weights_bytes,
                        scales_bytes,
                        staging_ref,
                        stop_ref,
                    )
                    .unwrap();
                    delivered_ref.store(true, Ordering::Release);
                });

                // Before rank 2 finishes prior GPU frame, delivery must NOT complete.
                free_ref[0].store(seq as u32, Ordering::Release);
                free_ref[1].store(seq as u32, Ordering::Release);
                thread::sleep(Duration::from_millis(5));
                assert!(
                    !delivered_ref.load(Ordering::Acquire),
                    "seq {seq}: delivery completed before rank 2 released free_word"
                );

                // Release rank 2 -> delivery completes promptly.
                free_ref[2].store(seq as u32, Ordering::Release);
                reader.join().unwrap();
            });

            assert!(delivered.load(Ordering::Acquire));
            assert_eq!(&r0_w[..], &staging[..weights_bytes]);
            assert_eq!(&r0_s[..], &staging[weights_bytes..]);
            assert_eq!(&r1_w[..], &staging[..weights_bytes]);
            assert_eq!(&r1_s[..], &staging[weights_bytes..]);
            assert_eq!(&r2_w[..], &staging[..weights_bytes]);
            assert_eq!(&r2_s[..], &staging[weights_bytes..]);
        }

        // Mixed host/device (weights in host, scales in device) copies only weights.
        let mut mixed_w = vec![0u8; weights_bytes];
        let mixed_free = AtomicU32::new(10);
        let mixed_staging = vec![0x5Au8; weights_bytes + scales_bytes];
        deliver_to_host_targets_ptrs(
            &[HostTargetPtrs {
                weights: Some((mixed_w.as_mut_ptr() as usize, weights_bytes)),
                scales: None,
                free_word_ptr: &mixed_free as *const AtomicU32 as usize,
            }],
            10,
            weights_bytes,
            scales_bytes,
            &mixed_staging,
            &stop,
        )
        .unwrap();
        assert_eq!(mixed_w, vec![0x5Au8; weights_bytes]);

        // Out-of-bounds target buffer returns an error without waiting or writing.
        let err = deliver_to_host_targets_ptrs(
            &[HostTargetPtrs {
                weights: Some((mixed_w.as_mut_ptr() as usize, weights_bytes - 1)),
                scales: None,
                free_word_ptr: &mixed_free as *const AtomicU32 as usize,
            }],
            11,
            weights_bytes,
            scales_bytes,
            &mixed_staging,
            &stop,
        )
        .unwrap_err();
        assert!(err.to_string().contains("smaller than staged rows"), "{err}");

        // Cancellation unblocks a stuck GPU free_word cleanly without hanging.
        let stuck_free = AtomicU32::new(0);
        let cancel = AtomicBool::new(false);
        let cancel_ref = &cancel;
        let stuck_ptr = &stuck_free as *const AtomicU32 as usize;
        let target = [HostTargetPtrs {
            weights: Some((mixed_w.as_mut_ptr() as usize, weights_bytes)),
            scales: None,
            free_word_ptr: stuck_ptr,
        }];
        let res = thread::scope(|scope| {
            let reader = scope.spawn(|| {
                deliver_to_host_targets_ptrs(
                    &target,
                    1,
                    weights_bytes,
                    scales_bytes,
                    &mixed_staging,
                    cancel_ref,
                )
            });
            thread::sleep(Duration::from_millis(5));
            cancel_ref.store(true, Ordering::Release);
            reader.join().unwrap()
        });
        assert!(res.unwrap_err().to_string().contains("cancelled"));
    }

    #[test]
    fn direct_mapped_host_gather_bypasses_staging_for_single_ram_target_and_falls_back_cleanly() {
        let rows = 32usize;
        let w_row = 256usize;
        let s_row = 8usize;
        let w_plane_bytes = rows * w_row;
        let s_plane_bytes = rows * s_row;
        let mut table_bytes = vec![0u8; w_plane_bytes + s_plane_bytes];
        for r in 0..rows {
            for b in 0..w_row {
                table_bytes[r * w_row + b] = ((r * 37 + b * 13 + 7) & 0xFF) as u8;
            }
            for b in 0..s_row {
                table_bytes[w_plane_bytes + r * s_row + b] = ((r * 19 + b * 5 + 120) & 0xFF) as u8;
            }
        }
        let path = std::env::temp_dir().join(format!(
            "flare-engram-direct-host-test-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &table_bytes).unwrap();
        let planes = [
            Plane { file: 0, offset: 0, nbytes: w_plane_bytes, row_bytes: w_row },
            Plane { file: 0, offset: w_plane_bytes as u64, nbytes: s_plane_bytes, row_bytes: s_row },
        ];
        let stats = Arc::new(Stats::default());
        let mut reader = reader::Reader::open(&path, &planes, true, 0, rows, stats.clone()).unwrap();
        assert!(reader.ram_planes().is_some());

        let ids = [3i64, -1, 17, 0, 31, -1, 12, 5];
        let w_bytes = ids.len() * w_row;
        let s_bytes = ids.len() * s_row;
        let mut expected_w = vec![0u8; w_bytes];
        let mut expected_s = vec![0u8; s_bytes];
        for (i, &id) in ids.iter().enumerate() {
            if id >= 0 {
                let r = id as usize;
                expected_w[i * w_row..(i + 1) * w_row]
                    .copy_from_slice(&table_bytes[r * w_row..(r + 1) * w_row]);
                expected_s[i * s_row..(i + 1) * s_row]
                    .copy_from_slice(&table_bytes[w_plane_bytes + r * s_row..w_plane_bytes + (r + 1) * s_row]);
            }
        }

        // 1. Single MAPPED_HOST target on RAM reader gathers directly with ZERO copy into staging.
        let mut dst_w = vec![0xAAu8; w_bytes];
        let mut dst_s = vec![0xBBu8; s_bytes];
        let mut staging = vec![0xDEu8; w_bytes + s_bytes];
        let free_word = AtomicU32::new(0);
        let stop = AtomicBool::new(false);
        let single_target = [HostTargetPtrs {
            weights: Some((dst_w.as_mut_ptr() as usize, w_bytes)),
            scales: Some((dst_s.as_mut_ptr() as usize, s_bytes)),
            free_word_ptr: &free_word as *const AtomicU32 as usize,
        }];
        let finished = AtomicBool::new(false);
        thread::scope(|scope| {
            let reader_ref = &mut reader;
            let staging_ref = &mut staging;
            let free_ref = &free_word;
            let stop_ref = &stop;
            let finished_ref = &finished;
            let h = scope.spawn(move || {
                let pending = gather_and_deliver_ptrs(
                    reader_ref,
                    &planes,
                    &ids,
                    staging_ref,
                    &single_target,
                    7,
                    stop_ref,
                    true,
                )
                .unwrap();
                assert!(!pending);
                finished_ref.store(true, Ordering::Release);
            });
            thread::sleep(Duration::from_millis(5));
            assert!(
                !finished_ref.load(Ordering::Acquire),
                "direct host gather must wait for GPU free_word before writing"
            );
            free_ref.store(7, Ordering::Release);
            h.join().unwrap();
        });
        assert!(finished.load(Ordering::Acquire));
        assert_eq!(dst_w, expected_w);
        assert_eq!(dst_s, expected_s);
        assert!(
            staging.iter().all(|&b| b == 0xDE),
            "single-target direct gather must not touch intermediate staging buffer"
        );
        assert_eq!(stats.gathers.load(Ordering::Relaxed), 1);

        // 2. Multi-target (targets.len() == 2) falls back cleanly to staging + copy.
        let mut r0_w = vec![0u8; w_bytes];
        let mut r0_s = vec![0u8; s_bytes];
        let mut r1_w = vec![0u8; w_bytes];
        let mut r1_s = vec![0u8; s_bytes];
        let f0 = AtomicU32::new(8);
        let f1 = AtomicU32::new(8);
        let multi = [
            HostTargetPtrs {
                weights: Some((r0_w.as_mut_ptr() as usize, w_bytes)),
                scales: Some((r0_s.as_mut_ptr() as usize, s_bytes)),
                free_word_ptr: &f0 as *const AtomicU32 as usize,
            },
            HostTargetPtrs {
                weights: Some((r1_w.as_mut_ptr() as usize, w_bytes)),
                scales: Some((r1_s.as_mut_ptr() as usize, s_bytes)),
                free_word_ptr: &f1 as *const AtomicU32 as usize,
            },
        ];
        gather_and_deliver_ptrs(&mut reader, &planes, &ids, &mut staging, &multi, 8, &stop, true)
            .unwrap();
        assert_eq!(r0_w, expected_w);
        assert_eq!(r0_s, expected_s);
        assert_eq!(r1_w, expected_w);
        assert_eq!(r1_s, expected_s);
        assert_eq!(&staging[..w_bytes], &expected_w[..]);
        assert_eq!(&staging[w_bytes..], &expected_s[..]);

        // 3. Mixed host/device (weights host, scales device) falls back so staging holds scales.
        let mut mix_w = vec![0u8; w_bytes];
        let mut mix_staging = vec![0xDEu8; w_bytes + s_bytes];
        let mix_free = AtomicU32::new(9);
        let mixed = [HostTargetPtrs {
            weights: Some((mix_w.as_mut_ptr() as usize, w_bytes)),
            scales: None,
            free_word_ptr: &mix_free as *const AtomicU32 as usize,
        }];
        gather_and_deliver_ptrs(&mut reader, &planes, &ids, &mut mix_staging, &mixed, 9, &stop, true)
            .unwrap();
        assert_eq!(mix_w, expected_w);
        assert_eq!(&mix_staging[w_bytes..], &expected_s[..]);

        // 4. Invalid row ID and undersized target fail immediately BEFORE waiting on stuck free_word.
        let stuck_free = AtomicU32::new(0);
        let mut small_w = vec![0x55u8; w_bytes];
        let mut small_s = vec![0x66u8; s_bytes];
        let bad_ids = [3i64, rows as i64, 0, 0, 0, 0, 0, 0];
        let stuck_target = [HostTargetPtrs {
            weights: Some((small_w.as_mut_ptr() as usize, w_bytes)),
            scales: Some((small_s.as_mut_ptr() as usize, s_bytes)),
            free_word_ptr: &stuck_free as *const AtomicU32 as usize,
        }];
        let err = gather_and_deliver_ptrs(
            &mut reader,
            &planes,
            &bad_ids,
            &mut staging,
            &stuck_target,
            10,
            &stop,
            true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("exceeds its table"), "{err}");
        assert!(small_w.iter().all(|&b| b == 0x55));

        let undersized = [HostTargetPtrs {
            weights: Some((small_w.as_mut_ptr() as usize, w_bytes - 1)),
            scales: Some((small_s.as_mut_ptr() as usize, s_bytes)),
            free_word_ptr: &stuck_free as *const AtomicU32 as usize,
        }];
        let err = gather_and_deliver_ptrs(
            &mut reader,
            &planes,
            &ids,
            &mut staging,
            &undersized,
            11,
            &stop,
            true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("smaller than staged rows"), "{err}");

        std::fs::remove_file(path).unwrap();
    }

    #[cfg(feature = "server")]
    #[test]
    fn render_all_sums_distinct_stores_and_matches_single_store_render() {
        let mut empty = String::new();
        Stats::render_all(&[], &mut empty);
        assert!(empty.is_empty());

        let stores: Vec<Arc<Stats>> = (1u64..=4)
            .map(|rank| {
                let s = Arc::new(Stats::default());
                s.gathers.store(rank * 10, Ordering::Relaxed);
                s.gather_ns.store(rank * 100, Ordering::Relaxed);
                s.hits.store(rank * 3, Ordering::Relaxed);
                s.misses.store(rank * 5, Ordering::Relaxed);
                s.evictions.store(rank * 7, Ordering::Relaxed);
                s.resident_rows.store(rank * 11, Ordering::Relaxed);
                s.capacity_rows.store(rank * 13, Ordering::Relaxed);
                s.cache_bytes.store(rank * 1024, Ordering::Relaxed);
                s.resident_scale_bytes.store(rank * 256, Ordering::Relaxed);
                s.disk_reads.store(rank * 17, Ordering::Relaxed);
                s.disk_bytes.store(rank * 4096, Ordering::Relaxed);
                s.disk_plan_ns.store(rank * 19, Ordering::Relaxed);
                s.disk_submit_ns.store(rank * 23, Ordering::Relaxed);
                s.disk_wait_ns.store(rank * 29, Ordering::Relaxed);
                s.disk_complete_ns.store(rank * 31, Ordering::Relaxed);
                s.prefetch_rows_loaded.store(rank * 37, Ordering::Relaxed);
                s.prefetch_errors.store(rank * 2, Ordering::Relaxed);
                s
            })
            .collect();

        let mut single = String::new();
        stores[0].render(&mut single);
        let mut single_all = String::new();
        Stats::render_all(&stores[..1], &mut single_all);
        assert_eq!(single_all, single);

        let mut aggregated = String::new();
        Stats::render_all(&stores, &mut aggregated);
        let expected_metrics = [
            ("flare_engram_gathers_total", "counter", 100u64),
            ("flare_engram_gather_nanoseconds_total", "counter", 1000),
            ("flare_engram_row_cache_hits_total", "counter", 30),
            ("flare_engram_row_cache_misses_total", "counter", 50),
            ("flare_engram_row_cache_evictions_total", "counter", 70),
            ("flare_engram_row_cache_resident_rows", "gauge", 110),
            ("flare_engram_row_cache_capacity_rows", "gauge", 130),
            ("flare_engram_row_cache_bytes", "gauge", 10240),
            ("flare_engram_resident_scale_bytes", "gauge", 2560),
            ("flare_engram_disk_reads_total", "counter", 170),
            ("flare_engram_disk_bytes_total", "counter", 40960),
            ("flare_engram_disk_plan_nanoseconds_total", "counter", 190),
            ("flare_engram_disk_submit_nanoseconds_total", "counter", 230),
            ("flare_engram_disk_wait_nanoseconds_total", "counter", 290),
            (
                "flare_engram_disk_complete_nanoseconds_total",
                "counter",
                310,
            ),
            ("flare_engram_prefetch_rows_loaded_total", "counter", 370),
            ("flare_engram_prefetch_errors_total", "counter", 20),
        ];
        assert_eq!(aggregated.lines().count(), expected_metrics.len() * 3);
        let mut prev_pos = 0usize;
        for (metric, kind, expected) in expected_metrics {
            let type_line = format!("# TYPE {metric} {kind}\n");
            let val_line = format!("{metric} {expected}\n");
            let pos = aggregated[prev_pos..]
                .find(&type_line)
                .unwrap_or_else(|| panic!("missing `{type_line}` in order:\n{aggregated}"));
            prev_pos += pos + type_line.len();
            assert!(
                aggregated[prev_pos..].starts_with(&val_line),
                "expected `{val_line}` after `{type_line}` in:\n{aggregated}"
            );
            prev_pos += val_line.len();
        }

        // Saturating addition avoids wrapping on extreme counter values.
        let a = Arc::new(Stats::default());
        let b = Arc::new(Stats::default());
        a.disk_bytes.store(u64::MAX - 5, Ordering::Relaxed);
        b.disk_bytes.store(100, Ordering::Relaxed);
        let mut sat = String::new();
        Stats::render_all(&[a, b], &mut sat);
        assert!(sat.contains(&format!("flare_engram_disk_bytes_total {}\n", u64::MAX)));
    }

    #[test]
    fn four_rank_partitioned_workers_warm_advisory_mailboxes_and_aggregate_metrics() {
        use std::io::Write as _;

        struct TempFile(std::path::PathBuf);
        impl Drop for TempFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        struct SenderGuard<'a> {
            senders: Vec<mpsc::SyncSender<Job>>,
            stops: &'a [AtomicBool],
        }
        impl Drop for SenderGuard<'_> {
            fn drop(&mut self) {
                for stop in self.stops {
                    stop.store(true, Ordering::Release);
                }
                self.senders.clear();
            }
        }

        const RANKS: usize = 4;
        const ROWS: usize = 64;
        const W_BYTES: usize = 80;
        const S_BYTES: usize = 10;
        const ROW_BYTES: usize = W_BYTES + S_BYTES;

        static UNIQUE_ID: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        let run_id = UNIQUE_ID.fetch_add(1, Ordering::Relaxed);
        let mut files_guard = Vec::with_capacity(RANKS);
        let mut rank_bytes = Vec::with_capacity(RANKS);
        let mut rank_readers = Vec::with_capacity(RANKS);
        let mut rank_stats = Vec::with_capacity(RANKS);
        let planes = [
            Plane {
                file: 0,
                offset: 0,
                nbytes: ROWS * W_BYTES,
                row_bytes: W_BYTES,
            },
            Plane {
                file: 0,
                offset: (ROWS * W_BYTES) as u64,
                nbytes: ROWS * S_BYTES,
                row_bytes: S_BYTES,
            },
        ];

        for rank in 0..RANKS {
            let mut attempt = 0u64;
            let (path, mut created) = loop {
                let candidate = std::env::temp_dir().join(format!(
                    "helios-engram-4rank-warm-{pid}-{run_id}-{attempt}-r{rank}.bin"
                ));
                match std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&candidate)
                {
                    Ok(file) => break (candidate, file),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => attempt += 1,
                    Err(e) => panic!("create temp file {}: {e}", candidate.display()),
                }
            };
            files_guard.push(TempFile(path.clone()));
            let bytes: Vec<u8> = (0..ROWS * ROW_BYTES)
                .map(|i| ((i * 31 + rank * 17 + 5) & 0xff) as u8)
                .collect();
            created.write_all(&bytes).unwrap();
            drop(created);
            let file = Arc::new(crate::os::direct_file(&path, false).unwrap());
            let stats = Arc::new(Stats::default());
            let reader = reader::Reader::from_files_with_depth(
                std::slice::from_ref(&file),
                &planes,
                false,
                1 << 20,
                16,
                stats.clone(),
                1,
                false,
                4,
            )
            .unwrap();
            rank_bytes.push(bytes);
            rank_readers.push(reader);
            rank_stats.push(stats);
        }

        let mut rank_frame0 = vec![vec![0xa5u8; 2 * ROW_BYTES]; RANKS];
        let mut rank_frame1 = vec![vec![0x5au8; 2 * ROW_BYTES]; RANKS];
        let ready: [[AtomicU32; STAGING_FRAMES]; RANKS] =
            std::array::from_fn(|_| [AtomicU32::new(0), AtomicU32::new(0)]);
        let errors: [[Mutex<Option<Error>>; STAGING_FRAMES]; RANKS] =
            std::array::from_fn(|_| std::array::from_fn(|_| Mutex::new(None)));
        let stops: [AtomicBool; RANKS] = std::array::from_fn(|_| AtomicBool::new(false));

        let step1_ids: [[i64; 2]; RANKS] = [[1, 2], [5, 6], [9, 10], [13, 14]];
        let step2_ids: [[i64; 2]; RANKS] = [[21, 22], [25, 26], [29, 30], [33, 34]];
        let step3_fault_advisory: [i64; 4] = [49, 50, 2, 3];
        let step1_flags: [AtomicU64; RANKS] = std::array::from_fn(|_| AtomicU64::new(1));
        let step2_flags: [AtomicU64; RANKS] = std::array::from_fn(|_| AtomicU64::new(2));
        let step3_flag_r2 = AtomicU64::new(3);
        let step1_advisory: [[i64; 4]; RANKS] =
            std::array::from_fn(|r| [step2_ids[r][0], step2_ids[r][1], 2, 1]);

        let frame_ptrs: [(usize, usize, usize, usize); RANKS] = std::array::from_fn(|r| {
            (
                rank_frame0[r].as_mut_ptr() as usize,
                rank_frame0[r].len(),
                rank_frame1[r].as_mut_ptr() as usize,
                rank_frame1[r].len(),
            )
        });

        let wait_until = |cond: &dyn Fn() -> bool, label: &str| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !cond() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for {label}"
                );
                thread::sleep(std::time::Duration::from_millis(1));
            }
        };

        thread::scope(|scope| {
            let mut senders = Vec::with_capacity(RANKS);
            let mut receivers = Vec::with_capacity(RANKS);
            for _ in 0..RANKS {
                let (tx, rx) = mpsc::sync_channel::<Job>(STAGING_FRAMES);
                senders.push(tx);
                receivers.push(rx);
            }
            let mut handles = Vec::with_capacity(RANKS);
            for (rank, (mut reader, rx)) in rank_readers
                .into_iter()
                .zip(receivers.into_iter())
                .enumerate()
            {
                let stop_ref = &stops[rank];
                let ready_ref = &ready[rank];
                let err_ref = &errors[rank];
                let (p0, l0, p1, l1) = frame_ptrs[rank];
                handles.push(scope.spawn(move || {
                    let frames = [
                        WorkerFrame {
                            data: p0,
                            data_bytes: l0,
                            ready: &ready_ref[0],
                            error: &err_ref[0],
                        },
                        WorkerFrame {
                            data: p1,
                            data_bytes: l1,
                            ready: &ready_ref[1],
                            error: &err_ref[1],
                        },
                    ];
                    run_reader_worker(&mut reader, planes, 4, 2, frames, &rx, stop_ref);
                }));
            }
            let sender_guard = SenderGuard {
                senders,
                stops: &stops,
            };

            for (rank, sender) in sender_guard.senders.iter().enumerate() {
                let adv = AdvisoryMailbox {
                    address: step1_advisory[rank].as_ptr() as usize,
                    count: unsafe { step1_advisory[rank].as_ptr().add(2) } as usize,
                    flag: unsafe { step1_advisory[rank].as_ptr().add(3) } as usize,
                    max_rows: 2,
                };
                sender
                    .send(Job {
                        lane: 0,
                        frame: 0,
                        generation: 1,
                        sequence: 1,
                        requests: Requests::Device {
                            address: step1_ids[rank].as_ptr() as usize,
                            flag: &step1_flags[rank] as *const AtomicU64 as usize,
                            sequence: 1,
                            rows: 2,
                            advisory: Some(adv),
                        },
                    })
                    .unwrap();
            }

            for (rank, (rank_ready, stats)) in ready.iter().zip(&rank_stats).enumerate() {
                wait_until(
                    &|| {
                        rank_ready[0].load(Ordering::Acquire) == 1
                            && stats.prefetch_rows_loaded.load(Ordering::Relaxed) == 2
                    },
                    &format!("rank {rank} step 1 advisory warm"),
                );
                assert_eq!(stats.misses.load(Ordering::Relaxed), 2);
                assert_eq!(stats.hits.load(Ordering::Relaxed), 0);
            }

            for (rank, sender) in sender_guard.senders.iter().enumerate() {
                sender
                    .send(Job {
                        lane: 0,
                        frame: 1,
                        generation: 2,
                        sequence: 2,
                        requests: Requests::Device {
                            address: step2_ids[rank].as_ptr() as usize,
                            flag: &step2_flags[rank] as *const AtomicU64 as usize,
                            sequence: 2,
                            rows: 2,
                            advisory: None,
                        },
                    })
                    .unwrap();
            }
            for (rank, ((rank_ready, stats), rank_err)) in
                ready.iter().zip(&rank_stats).zip(&errors).enumerate()
            {
                wait_until(
                    &|| rank_ready[1].load(Ordering::Acquire) == 2,
                    &format!("rank {rank} step 2 cached gather"),
                );
                assert_eq!(stats.gathers.load(Ordering::Relaxed), 2);
                assert_eq!(stats.misses.load(Ordering::Relaxed), 2);
                assert_eq!(stats.hits.load(Ordering::Relaxed), 2);
                assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 4);
                assert!(rank_err[0].lock().unwrap().is_none());
                assert!(rank_err[1].lock().unwrap().is_none());
            }

            std::fs::OpenOptions::new()
                .write(true)
                .open(&files_guard[2].0)
                .unwrap()
                .set_len(0)
                .unwrap();
            let fault_adv = AdvisoryMailbox {
                address: step3_fault_advisory.as_ptr() as usize,
                count: unsafe { step3_fault_advisory.as_ptr().add(2) } as usize,
                flag: unsafe { step3_fault_advisory.as_ptr().add(3) } as usize,
                max_rows: 2,
            };
            sender_guard.senders[2]
                .send(Job {
                    lane: 0,
                    frame: 0,
                    generation: 3,
                    sequence: 3,
                    requests: Requests::Device {
                        address: step1_ids[2].as_ptr() as usize,
                        flag: &step3_flag_r2 as *const AtomicU64 as usize,
                        sequence: 3,
                        rows: 2,
                        advisory: Some(fault_adv),
                    },
                })
                .unwrap();
            wait_until(
                &|| {
                    ready[2][0].load(Ordering::Acquire) == 3
                        && rank_stats[2].prefetch_errors.load(Ordering::Relaxed) == 1
                },
                "rank 2 advisory error recording",
            );
            assert!(!stops[2].load(Ordering::Acquire));
            assert!(errors[2][0].lock().unwrap().is_none());

            drop(sender_guard);
            for handle in handles {
                handle.join().unwrap();
            }
        });

        for ((bytes, frame1), ids) in rank_bytes.iter().zip(&rank_frame1).zip(&step2_ids) {
            let [r0, r1] = [ids[0] as usize, ids[1] as usize];
            assert_eq!(&frame1[..W_BYTES], &bytes[r0 * W_BYTES..(r0 + 1) * W_BYTES]);
            assert_eq!(
                &frame1[W_BYTES..2 * W_BYTES],
                &bytes[r1 * W_BYTES..(r1 + 1) * W_BYTES]
            );
            assert_eq!(
                &frame1[2 * W_BYTES..2 * W_BYTES + S_BYTES],
                &bytes[ROWS * W_BYTES + r0 * S_BYTES..ROWS * W_BYTES + (r0 + 1) * S_BYTES]
            );
            assert_eq!(
                &frame1[2 * W_BYTES + S_BYTES..2 * ROW_BYTES],
                &bytes[ROWS * W_BYTES + r1 * S_BYTES..ROWS * W_BYTES + (r1 + 1) * S_BYTES]
            );
        }

        #[cfg(feature = "server")]
        {
            assert_eq!(rank_stats[0].prefetch_errors.load(Ordering::Relaxed), 0);
            let mut text = String::new();
            Stats::render_all(&rank_stats, &mut text);
            let expected_cache_bytes: u64 = rank_stats
                .iter()
                .map(|s| s.cache_bytes.load(Ordering::Relaxed))
                .sum();
            let expected_capacity: u64 = rank_stats
                .iter()
                .map(|s| s.capacity_rows.load(Ordering::Relaxed))
                .sum();
            assert!(expected_cache_bytes > 0 && expected_capacity > 0);
            assert!(text.contains("flare_engram_gathers_total 9\n"), "{text}");
            assert!(
                text.contains("flare_engram_row_cache_hits_total 10\n"),
                "{text}"
            );
            assert!(
                text.contains("flare_engram_row_cache_misses_total 8\n"),
                "{text}"
            );
            assert!(
                text.contains("flare_engram_row_cache_resident_rows 16\n"),
                "{text}"
            );
            assert!(
                text.contains(&format!(
                    "flare_engram_row_cache_capacity_rows {expected_capacity}\n"
                )),
                "{text}"
            );
            assert!(
                text.contains(&format!(
                    "flare_engram_row_cache_bytes {expected_cache_bytes}\n"
                )),
                "{text}"
            );
            assert!(
                text.contains("flare_engram_prefetch_rows_loaded_total 8\n"),
                "{text}"
            );
            assert!(
                text.contains("flare_engram_prefetch_errors_total 1\n"),
                "{text}"
            );
        }
    }

    #[test]
    fn engram_disk_batch_and_coalesce_env_parsing() {
        assert!(parse_engram_disk_batch_env(None));
        assert!(parse_engram_disk_batch_env(Some("")));
        assert!(parse_engram_disk_batch_env(Some("1")));
        assert!(parse_engram_disk_batch_env(Some("true")));
        assert!(!parse_engram_disk_batch_env(Some("0")));
        assert!(!parse_engram_disk_batch_env(Some("false")));
        assert!(!parse_engram_disk_batch_env(Some("off")));
        assert!(!parse_engram_disk_batch_env(Some("no")));

        assert_eq!(parse_engram_disk_coalesce_us(None), DEFAULT_ENGRAM_DISK_COALESCE_US);
        assert_eq!(parse_engram_disk_coalesce_us(Some("")), DEFAULT_ENGRAM_DISK_COALESCE_US);
        assert_eq!(parse_engram_disk_coalesce_us(Some("bad")), DEFAULT_ENGRAM_DISK_COALESCE_US);
        assert_eq!(parse_engram_disk_coalesce_us(Some("0")), 0);
        assert_eq!(parse_engram_disk_coalesce_us(Some("3")), 3);
        assert_eq!(parse_engram_disk_coalesce_us(Some("99999")), MAX_ENGRAM_DISK_COALESCE_US);
    }

    #[test]
    fn warm_accumulator_aborts_for_newer_decode_but_preserves_consecutive_prefill() {
        let mut warm = WarmAccumulator::new(3, 8);
        let mk_mailbox = |buf: &[i64; 4]| AdvisoryMailbox {
            address: buf.as_ptr() as usize,
            count: unsafe { buf.as_ptr().add(2) } as usize,
            flag: unsafe { buf.as_ptr().add(3) } as usize,
            max_rows: 2,
        };
        let b0 = [10i64, 11, 2, 5];
        let b1 = [20i64, 21, 2, 5];
        let b2 = [30i64, 31, 2, 5];
        warm.begin_gather(5);
        warm.finish_gather(5, 0, Some((5, mk_mailbox(&b0))));
        warm.finish_gather(5, 1, Some((5, mk_mailbox(&b1))));
        warm.finish_gather(5, 2, Some((5, mk_mailbox(&b2))));
        assert!(warm.has_warm_work());

        let dummy_flag = AtomicU64::new(0);
        let dummy_ids = [0i64; 4];
        let mk_job = |sequence: u64, rows: usize| Job {
            lane: 0,
            frame: (sequence as usize) % STAGING_FRAMES,
            generation: 1,
            sequence,
            requests: Requests::Device {
                address: dummy_ids.as_ptr() as usize,
                flag: &dummy_flag as *const AtomicU64 as usize,
                sequence,
                rows,
                advisory: None,
            },
        };
        let decode_max_rows = 128 * 8;
        // Consecutive large prefill chunk (sequence = 6, rows = 147456) preserves prefill warming.
        assert!(!warm.should_abort_for_held(&[mk_job(6, 18_432 * 8)], decode_max_rows));
        // Decode-sized job (sequence = 6, rows = 32) immediately aborts stale prefill warming.
        assert!(warm.should_abort_for_held(&[mk_job(6, 32)], decode_max_rows));
        // Max C=16 verify job (sequence = 6, rows = 96 * 8 = 768) also aborts stale prefill warming.
        assert!(warm.should_abort_for_held(&[mk_job(6, 96 * 8)], decode_max_rows));
        // Non-consecutive sequence (sequence = 7 > 5 + 1) aborts regardless of row count.
        assert!(warm.should_abort_for_held(&[mk_job(7, 18_432 * 8)], decode_max_rows));
    }

    #[test]
    fn wait_host_target_free_wakes_and_honors_cancel_and_retired() {
        let free_word = AtomicU32::new(0);
        let stop = AtomicBool::new(false);
        let retired = AtomicBool::new(false);
        let free_ptr = &free_word as *const AtomicU32 as usize;

        // Already satisfied returns immediately.
        free_word.store(5, Ordering::Release);
        wait_host_target_free(free_ptr, 5, &stop, Some(&retired)).unwrap();

        // Threaded wake via MWAITX / fallback path.
        free_word.store(5, Ordering::Release);
        let wake_flag = Arc::new(AtomicU32::new(5));
        let writer_flag = Arc::clone(&wake_flag);
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_micros(50));
            writer_flag.store(6, Ordering::Release);
        });
        wait_host_target_free(wake_flag.as_ptr() as usize, 6, &stop, Some(&retired)).unwrap();
        handle.join().unwrap();

        // Retired cancels promptly.
        retired.store(true, Ordering::Release);
        assert!(wait_host_target_free(free_ptr, 99, &stop, Some(&retired)).is_err());
        retired.store(false, Ordering::Release);
        stop.store(true, Ordering::Release);
        assert!(wait_host_target_free(free_ptr, 99, &stop, Some(&retired)).is_err());
    }

    #[test]
    fn coalesced_multi_lane_disk_gather_batches_io_hits_and_direct_host() {
        let rows_in_table = 64usize;
        let w_row = 32usize;
        let s_row = 8usize;
        let row_bytes = w_row + s_row;
        let w_bytes_total = rows_in_table * w_row;
        let s_bytes_total = rows_in_table * s_row;

        let mut file_data = vec![0u8; w_bytes_total + s_bytes_total];
        for r in 0..rows_in_table {
            for b in 0..w_row {
                file_data[r * w_row + b] = ((r * 7 + b) & 0xff) as u8;
            }
            for b in 0..s_row {
                file_data[w_bytes_total + r * s_row + b] = ((r * 13 + b + 3) & 0xff) as u8;
            }
        }
        let path = std::env::temp_dir().join(format!(
            "helios-engram-batch-test-{}-{:?}.bin",
            std::process::id(),
            thread::current().id()
        ));
        std::fs::write(&path, &file_data).unwrap();
        let file = Arc::new(std::fs::File::open(&path).unwrap());
        let planes = [
            Plane {
                file: 0,
                offset: 0,
                nbytes: w_bytes_total,
                row_bytes: w_row,
            },
            Plane {
                file: 0,
                offset: w_bytes_total as u64,
                nbytes: s_bytes_total,
                row_bytes: s_row,
            },
        ];
        let stats = Arc::new(Stats::default());
        let mut reader = reader::Reader::from_files_with_progress_cancel(
            &[file],
            &planes,
            false,
            1 << 20,
            32,
            stats.clone(),
            1,
            false,
            None,
            None,
        )
        .unwrap();

        // 3 TP ranks with distinct + overlapping IDs + negative (-1) row.
        let ids0 = [1i64, 5, -1, 10];
        let ids1 = [5i64, 12, 20, 1];
        let ids2 = [30i64, -1, 10, 40];
        let lane_ids: [&[i64]; 3] = [&ids0, &ids1, &ids2];

        let mut stg0 = vec![0xAAu8; ids0.len() * row_bytes];
        let mut stg1 = vec![0xAAu8; ids1.len() * row_bytes];
        let mut stg2 = vec![0xAAu8; ids2.len() * row_bytes];
        let mut w_dst: [Vec<u8>; 3] = std::array::from_fn(|_| vec![0x55u8; 4 * w_row]);
        let mut s_dst: [Vec<u8>; 3] = std::array::from_fn(|_| vec![0x55u8; 4 * s_row]);
        let free_words: [AtomicU32; 3] = std::array::from_fn(|_| AtomicU32::new(1));
        let retired: [AtomicBool; 3] = std::array::from_fn(|_| AtomicBool::new(false));
        let stop = AtomicBool::new(false);

        let t0 = [HostTargetPtrs {
            weights: Some((w_dst[0].as_mut_ptr() as usize, w_dst[0].len())),
            scales: Some((s_dst[0].as_mut_ptr() as usize, s_dst[0].len())),
            free_word_ptr: &free_words[0] as *const AtomicU32 as usize,
        }];
        let t1 = [HostTargetPtrs {
            weights: Some((w_dst[1].as_mut_ptr() as usize, w_dst[1].len())),
            scales: Some((s_dst[1].as_mut_ptr() as usize, s_dst[1].len())),
            free_word_ptr: &free_words[1] as *const AtomicU32 as usize,
        }];
        let t2 = [HostTargetPtrs {
            weights: Some((w_dst[2].as_mut_ptr() as usize, w_dst[2].len())),
            scales: Some((s_dst[2].as_mut_ptr() as usize, s_dst[2].len())),
            free_word_ptr: &free_words[2] as *const AtomicU32 as usize,
        }];
        let r0 = [&retired[0]];
        let r1 = [&retired[1]];
        let r2 = [&retired[2]];
        let mut direct_used = [false; 3];

        // Pass 1: cold misses across all 3 ranks merged into 1 disk gather (7 unique positive IDs: 1,5,10,12,20,30,40).
        {
            let mut stg: [&mut [u8]; 3] = [&mut stg0, &mut stg1, &mut stg2];
            let pending = gather_and_deliver_batch_ptrs_checked(
                &mut reader,
                &planes,
                &lane_ids,
                &mut stg,
                &[&t0, &t1, &t2],
                &[&r0, &r1, &r2],
                1,
                &stop,
                true,
                &mut direct_used,
            )
            .unwrap();
            assert!(pending);
            assert_eq!(direct_used, [true, true, true]);
        }
        assert_eq!(stats.misses.load(Ordering::Relaxed), 7);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 0);
        // Verify direct mapped-host buffers received exact bytes and staging was untouched!
        assert!(stg0.iter().all(|&b| b == 0xAA));
        for (lane, ids) in lane_ids.iter().enumerate() {
            for (row, &id) in ids.iter().enumerate() {
                let got_w = &w_dst[lane][row * w_row..(row + 1) * w_row];
                let got_s = &s_dst[lane][row * s_row..(row + 1) * s_row];
                if id < 0 {
                    assert!(got_w.iter().all(|&b| b == 0));
                    assert!(got_s.iter().all(|&b| b == 0));
                } else {
                    let r = id as usize;
                    assert_eq!(got_w, &file_data[r * w_row..(r + 1) * w_row]);
                    assert_eq!(
                        got_s,
                        &file_data[w_bytes_total + r * s_row..w_bytes_total + (r + 1) * s_row]
                    );
                }
            }
        }
        // Post-signal commit populates RowCache once for all 7 unique misses.
        reader.commit_misses();
        assert_eq!(stats.resident_rows.load(Ordering::Relaxed), 7);

        // Pass 2: 100% cache hits across all 3 ranks -> pending == false, zero new misses!
        for buf in &mut w_dst {
            buf.fill(0x77);
        }
        for buf in &mut s_dst {
            buf.fill(0x77);
        }
        for fw in &free_words {
            fw.store(2, Ordering::Release);
        }
        {
            let mut stg: [&mut [u8]; 3] = [&mut stg0, &mut stg1, &mut stg2];
            let pending = gather_and_deliver_batch_ptrs_checked(
                &mut reader,
                &planes,
                &lane_ids,
                &mut stg,
                &[&t0, &t1, &t2],
                &[&r0, &r1, &r2],
                2,
                &stop,
                true,
                &mut direct_used,
            )
            .unwrap();
            assert!(!pending);
        }
        assert_eq!(stats.misses.load(Ordering::Relaxed), 7);
        assert_eq!(stats.hits.load(Ordering::Relaxed), 7);
        for (lane, ids) in lane_ids.iter().enumerate() {
            for (row, &id) in ids.iter().enumerate() {
                let got_w = &w_dst[lane][row * w_row..(row + 1) * w_row];
                let got_s = &s_dst[lane][row * s_row..(row + 1) * s_row];
                if id < 0 {
                    assert!(got_w.iter().all(|&b| b == 0));
                    assert!(got_s.iter().all(|&b| b == 0));
                } else {
                    let r = id as usize;
                    assert_eq!(got_w, &file_data[r * w_row..(r + 1) * w_row]);
                    assert_eq!(
                        got_s,
                        &file_data[w_bytes_total + r * s_row..w_bytes_total + (r + 1) * s_row]
                    );
                }
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}
