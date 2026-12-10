/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deferred CUDA graph instantiation & bounded LRU upload caches for prefill/vision
//! and cold/wide speculative graphs.
//!
//! At startup, `NativeResources::prepare_graphs` builds and validates every `CUgraph`
//! template (including node attributes, peer-copy detection, and dependency topology),
//! eagerly instantiating and uploading lifecycle (`init`, `restore`, `snapshot`, `resume`),
//! `decode`, `mixed`, the largest `terminal_prefill` graph (P3: eliminates the 53.5 ms
//! Chunk 7→8 cold upload stall), and the hot speculative anchor set (V1), while retaining
//! deferred `prefill`/`vision` and cold/intermediate `speculative` templates for on-demand
//! instantiation inside [`crate::execution::GraphExecutor`].
//!
//! Prefill/vision and speculative deferred graphs use **separate** bounded caches
//! (`lazy_graphs` and `lazy_spec_graphs`) so:
//! 1. Heavy prefill graphs (~8.0 MiB measured on SM120 DS41) and compact speculative graphs
//!    (~3.10 MiB measured across 71 DS41 spec graphs) each reserve VRAM proportional to their
//!    own size (`9 MiB/slot` cap vs `4 MiB/slot` cap).
//! 2. Prefill/vision launches never evict active speculative decode shapes, and speculative
//!    acceptance fluctuations never evict hot prefill graphs.
//! 3. Both caches enforce `max_slots >= 3` while `GraphExecutor` allows at most two frames
//!    in flight (`FRAMES == 2`), protecting the 2 most recently launched entries from eviction
//!    so the frequency-weighted victim always satisfies `victim.last_fence <= completed` and
//!    eviction order is 100% lockstep-deterministic across TP ranks.
//! 4. By default (`FLARE_LAZY_ASYNC_DESTROY=0`), evicted `CUgraphExec`s are destroyed
//!    synchronously before instantiation so `cuGraphExecDestroy` never contends with the
//!    execution thread on CUDA's `CUcontext` lock during live decode/ramp steps. Explicit
//!    `FLARE_LAZY_ASYNC_DESTROY=1` still opts into the rank-local background reaper with
//!    an automatic flush + synchronous-destroy retry fallback under tight VRAM.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

use crate::cache::Fence;

/// Toggle deferred instantiation/upload for all lazy graphs (`1` default, `0` eager).
pub const LAZY_PREFILL_GRAPHS_ENV: &str = "FLARE_LAZY_PREFILL_GRAPHS";
/// Maximum concurrently uploaded lazy prefill/vision `CUgraphExec`s per rank (`16` default, `3..=64`).
/// Wave 30.6 PF30.6-3: 16 lazy prefill slots @ 9 MiB cap (144 MiB reserve, capped by actual deferred
/// graph count) keeps every `Prefill` + `TerminalPrefill` bucket (`1024..18432`) permanently resident
/// across mixed prompt lengths (`8K..512K`) and `C=2..16` concurrent prefill bursts without LRU
/// eviction stalls. Tunable via `FLARE_LAZY_PREFILL_CACHE_SLOTS`.
pub const LAZY_PREFILL_CACHE_SLOTS_ENV: &str = "FLARE_LAZY_PREFILL_CACHE_SLOTS";
pub const DEFAULT_LAZY_PREFILL_CACHE_SLOTS: usize = 16;
pub const MIN_LAZY_PREFILL_CACHE_SLOTS: usize = 3;
pub const MAX_LAZY_PREFILL_CACHE_SLOTS: usize = 64;

/// Per-slot VRAM safety cap (MiB) for lazy prefill/vision graphs (`9` default, `4..=64`).
/// Wave 26 FC26-1 / Wave 30.6 PF30.6-3: SM120 DS41 prefill graphs measure 7.38 MiB avg / 8.0 MiB
/// max terminal prefill; 9 MiB/slot caps the default 16-slot reserve at 144 MiB (bounded by actual
/// deferred graph count), with synchronous destroy keeping peak live <= max_slots.
pub const LAZY_PREFILL_SLOT_CAP_MIB_ENV: &str = "FLARE_LAZY_PREFILL_SLOT_CAP_MIB";
pub const DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB: u64 = 9;
pub const MIN_LAZY_PREFILL_SLOT_CAP_MIB: u64 = 4;
pub const MAX_LAZY_PREFILL_SLOT_CAP_MIB: u64 = 64;

/// Wave 31.2/31.3 (4B-1): Base non-terminal BRRR-sized `prefill` graphs at or below this token
/// capacity (e.g. `prefill16`, `prefill32`, `prefill64`) are pinned eager alongside
/// `pinned_prefill` when `eager_terminal_prefill` is enabled. Keeping the cap at `64` avoids
/// eager-instantiating full 40-layer staged `prefill128` (~6-7 MiB / ~20 KV pages + ~1.2s boot)
/// while still guaranteeing zero cold-instantiate stall on short prompts and `<Assistant><think>`
/// post-anchor tails.
pub const EAGER_TINY_PREFILL_MAX_TOKENS: usize = 64;

/// Wave 27 PF27-1/PF27-7: Keep the largest base `prefill` graph (`prefill18432` on DS41; falling
/// back to the largest `terminal_prefill` when no `prefill` graph exists) and tiny BRRR base
/// `prefill` graphs (`token_capacity <= 64`) eagerly instantiated and uploaded at startup
/// (`1` default, `0` defer) — eliminates cold upload stalls and cost poisoning on 18K chunks and
/// tiny tails with 0 MiB KV regression.
pub const LAZY_EAGER_TERMINAL_PREFILL_ENV: &str = "FLARE_LAZY_EAGER_TERMINAL_PREFILL";

/// Wave 32 W32-4D: Pre-instantiate and pre-upload (`cuGraphUpload`) context-split prefill variant
/// graphs (e.g. `prefill18432-split-ctx32768`) eagerly at startup (`1` default, `0` defer) to
/// eliminate the 11.7 ms Chunk 1->2 variant-switch upload stall and 3.1 ms L0 H2D lookahead break.
pub const PREUPLOAD_PREFILL_GRAPHS_ENV: &str = "FLARE_PREUPLOAD_PREFILL_GRAPHS";

/// Wave 28 PF28-2: Pre-instantiate and upload the next known lazy prefill/tail bucket across all
/// ranks while a long `Prefill` chunk is executing on the GPU, and avoid draining the 2-frame
/// prefill pipeline purely for `!costs.is_fresh()` when the tail bucket is already known
/// (`1` default, `0`/`false`/`off`/`no` disables).
pub const LAZY_PREWARM_PREFILL_ENV: &str = "FLARE_LAZY_PREWARM_PREFILL";

/// Wave 32.3.1 hotfix: Retire evicted lazy `CUgraphExec`s on a rank-local background thread
/// after `cuGraphLaunch` (`0` default synchronous destroy before instantiate; explicit
/// `1`/`true`/`on`/`yes` opts in). Defaulting OFF eliminates background `CUcontext` lock
/// contention with live launches/instantiations and bounds live lazy graphs strictly to
/// `<= max_slots` (never transiently holding `max_slots + 2` under tight VRAM).
pub const LAZY_ASYNC_DESTROY_ENV: &str = "FLARE_LAZY_ASYNC_DESTROY";

/// Wave 32.3 4C: Smart high-batch working-set protection during lazy speculative LRU eviction
/// (`1` default ON; `0`/`false`/`off`/`no` reverts to plain aged-LFU/LRU). Protects warm
/// `B >= 8` working-set graphs from being evicted by one-shot `B=1,2` tail-drain graphs while
/// still aging stale shapes down to `hits == 0` on sustained regime shifts.
pub const LAZY_SPEC_SMART_EVICT_ENV: &str = "FLARE_LAZY_SPEC_SMART_EVICT";

/// Wave 22A V1: Policy for deferring cold/wide `speculative` graphs:
/// - unset/`""`/`1`/`true`/`on`/`hot`/`hot_only` (default): keep hot anchor set eager, defer cold buckets
/// - `0`/`false`/`off`/`no`/`eager`: keep all speculative graphs eager (Wave 21.1 behavior)
/// - `all`: defer all speculative graphs into the speculative LRU cache
pub const LAZY_SPEC_GRAPHS_ENV: &str = "FLARE_LAZY_SPEC_GRAPHS";
/// Optional batch-capacity ceiling (`N >= 0`) overriding `HotOnly`: keeps speculative graphs
/// with `batch_capacity <= N` eager and defers `batch_capacity > N`.
pub const LAZY_SPEC_MAX_EAGER_BATCH_ENV: &str = "FLARE_LAZY_SPEC_MAX_EAGER_BATCH";
/// Maximum concurrently uploaded lazy speculative `CUgraphExec`s per rank (`24` default, `10`
/// compact default when `<= 30` deferred speculative graphs; `3..=64` via
/// `FLARE_LAZY_SPEC_CACHE_SLOTS`).
/// Wave 32.3 4C: Keep full-catalog default at 24 slots so live VRAM KV stays well above the
/// 2.40M floor (`~2.417M` live KV) while `FLARE_LAZY_SPEC_SMART_EVICT=1` +
/// `FLARE_LAZY_ASYNC_DESTROY=1` protect the `B >= 8` working set and retire victims off-path.
pub const LAZY_SPEC_CACHE_SLOTS_ENV: &str = "FLARE_LAZY_SPEC_CACHE_SLOTS";
pub const DEFAULT_LAZY_SPEC_CACHE_SLOTS: usize = 24;
pub const COMPACT_LAZY_SPEC_CACHE_SLOTS: usize = 10;
pub const COMPACT_LAZY_SPEC_GRAPH_THRESHOLD: usize = 30;
/// Cold instantiation penalty (microseconds) applied by the scheduler when comparing a
/// non-resident lazy speculative graph against already-resident speculative shapes (`0`
/// default — opt-in via `FLARE_LAZY_SPEC_COLD_PENALTY_US`; non-zero penalties caused `C=16`
/// to downgrade into partial `B=12` rounds on DS41).
pub const LAZY_SPEC_COLD_PENALTY_US_ENV: &str = "FLARE_LAZY_SPEC_COLD_PENALTY_US";
pub const DEFAULT_LAZY_SPEC_COLD_PENALTY_US: u64 = 0;
pub const MAX_LAZY_SPEC_COLD_PENALTY_US: u64 = 100_000;
/// Per-slot VRAM safety cap (MiB) for lazy speculative graphs (`4` default, `2..=32`).
/// Measured 3.10 MiB/graph across DS41's 71 speculative graphs (220 MiB total); 24x4=96 MiB ceiling
/// (~83 MiB estimated for 24 DS41 ~650-node spec slots so 8 prefill + 24 spec slots never OOM).
pub const LAZY_SPEC_SLOT_CAP_MIB_ENV: &str = "FLARE_LAZY_SPEC_SLOT_CAP_MIB";
pub const DEFAULT_LAZY_SPEC_SLOT_CAP_MIB: u64 = 4;
pub const MIN_LAZY_SPEC_SLOT_CAP_MIB: u64 = 2;
pub const MAX_LAZY_SPEC_SLOT_CAP_MIB: u64 = 32;

/// Minimum speculative graph count before `HotOnly` starts deferring cold buckets.
/// Small or non-packed catalogs (`<= 16` graphs) stay fully eager with negligible VRAM cost.
pub const HOT_ONLY_MIN_SPEC_GRAPHS: usize = 16;

/// Policy controlling which `speculative` graphs are deferred into `lazy_spec_graphs`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LazySpecPolicy {
    /// Keep every speculative graph eagerly instantiated and uploaded.
    Disabled,
    /// Keep hot speculative anchor buckets eager (full-draft + acceptance-regime buckets per batch
    /// plus `B=1 W=1`) and defer cold/intermediate buckets when the catalog exceeds 16 spec graphs.
    HotOnly,
    /// Keep all speculative graphs with `batch_capacity <= max_batch` eager; defer wider batches.
    MaxEagerBatch(usize),
    /// Defer every non-excluded speculative graph into the speculative LRU cache.
    All,
}

/// Borrowed CUDA `CUgraph` template retained by `NativeResources` for deferred instantiation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LazyGraphTemplate {
    /// Nonzero `CUgraph` handle owned by `NativeResources::templates`.
    pub template: usize,
    /// `cuGraphInstantiateWithFlags` flags recorded in the prepared core.
    pub flags: u64,
    /// Graph node count used to size the KV-cache VRAM safety reservation.
    pub node_count: usize,
}

/// Minimal graph metadata needed to classify eager vs deferred instantiation at startup.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct LazyGraphSpec<'a> {
    pub name: &'a str,
    pub kind: &'a str,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub packed_token_capacity: usize,
    pub draft_tokens: usize,
}

/// Startup partition of deferred graph names by LRU cache pool.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct DeferredSelection<'a> {
    pub prefill: HashSet<&'a str>,
    pub speculative: HashSet<&'a str>,
}

impl DeferredSelection<'_> {
    #[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
    pub(crate) fn is_deferred(&self, name: &str) -> Option<bool> {
        if self.speculative.contains(name) {
            Some(true)
        } else if self.prefill.contains(name) {
            Some(false)
        } else {
            None
        }
    }
}

/// Parse a default-ON boolean flag: unset/empty defaults true; `0`/`false`/`off`/`no` disables.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn parse_lazy_prefill_enabled(value: Option<&str>) -> bool {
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

/// Parse `FLARE_LAZY_EAGER_TERMINAL_PREFILL`: defaults ON (`true`).
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn parse_lazy_eager_terminal_prefill(value: Option<&str>) -> bool {
    parse_lazy_prefill_enabled(value)
}

/// Parse `FLARE_PREUPLOAD_PREFILL_GRAPHS`: defaults ON (`true`).
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn parse_preupload_prefill_graphs(value: Option<&str>) -> bool {
    parse_lazy_prefill_enabled(value)
}

/// Parse `FLARE_LAZY_PREWARM_PREFILL`: defaults ON (`true`).
pub(crate) fn parse_lazy_prewarm_prefill(value: Option<&str>) -> bool {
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

/// Parse `FLARE_LAZY_ASYNC_DESTROY`: defaults OFF (`false`); explicit `1`/`true`/`on`/`yes` opts in.
pub(crate) fn parse_lazy_async_destroy(value: Option<&str>) -> bool {
    let Some(raw) = value else {
        return false;
    };
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes"
    )
}

/// Parse `FLARE_LAZY_SPEC_SMART_EVICT`: defaults ON (`true`); `0`/`false`/`off`/`no` disables.
pub(crate) fn parse_lazy_spec_smart_evict(value: Option<&str>) -> bool {
    parse_lazy_prefill_enabled(value)
}

/// Eviction protection tier for a speculative graph by `batch_capacity` (Wave 32.3 4C):
/// - `B >= 8` -> tier `2` (high-batch active working set)
/// - `B >= 4` -> tier `1` (mid-batch working set)
/// - `B < 4`  -> tier `0` (low-batch / 1-shot tail-drain)
pub(crate) fn spec_evict_priority_for_batch(batch_capacity: usize) -> u8 {
    if batch_capacity >= 8 {
        2
    } else if batch_capacity >= 4 {
        1
    } else {
        0
    }
}

/// Parse `FLARE_LAZY_PREFILL_CACHE_SLOTS`: defaults to 3 and clamps to `3..=64`.
pub(crate) fn parse_lazy_prefill_cache_slots(value: Option<&str>) -> usize {
    parse_clamped_slots(value, DEFAULT_LAZY_PREFILL_CACHE_SLOTS)
}

/// Parse `FLARE_LAZY_SPEC_CACHE_SLOTS`: defaults to 12 (or 10 for compact catalogs with
/// `<= 30` deferred speculative graphs) and clamps to `3..=64`.
#[cfg(test)]
pub(crate) fn parse_lazy_spec_cache_slots(value: Option<&str>) -> usize {
    parse_clamped_slots(value, DEFAULT_LAZY_SPEC_CACHE_SLOTS)
}

pub(crate) fn parse_lazy_spec_cache_slots_for(
    value: Option<&str>,
    deferred_spec_count: usize,
) -> usize {
    let default = if deferred_spec_count > 0 && deferred_spec_count <= COMPACT_LAZY_SPEC_GRAPH_THRESHOLD {
        COMPACT_LAZY_SPEC_CACHE_SLOTS
    } else {
        DEFAULT_LAZY_SPEC_CACHE_SLOTS
    };
    parse_clamped_slots(value, default)
}

fn parse_clamped_slots(value: Option<&str>, default: usize) -> usize {
    let Some(raw) = value else {
        return default;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return default;
    }
    trimmed
        .parse::<usize>()
        .ok()
        .filter(|&slots| slots > 0)
        .map_or(default, |slots| {
            slots.clamp(MIN_LAZY_PREFILL_CACHE_SLOTS, MAX_LAZY_PREFILL_CACHE_SLOTS)
        })
}

#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn parse_slot_cap_mib(value: Option<&str>, default: u64, min: u64, max: u64) -> u64 {
    let Some(raw) = value else {
        return default;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return default;
    }
    trimmed
        .parse::<u64>()
        .ok()
        .filter(|&mib| mib > 0)
        .map_or(default, |mib| mib.clamp(min, max))
}

/// Parse `FLARE_LAZY_SPEC_GRAPHS` and optional `FLARE_LAZY_SPEC_MAX_EAGER_BATCH`.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn parse_lazy_spec_policy(
    mode: Option<&str>,
    max_eager_batch: Option<&str>,
) -> LazySpecPolicy {
    if let Some(raw_mode) = mode.map(str::trim).filter(|s| !s.is_empty()) {
        match raw_mode.to_ascii_lowercase().as_str() {
            "0" | "false" | "off" | "no" | "eager" => return LazySpecPolicy::Disabled,
            "all" => return LazySpecPolicy::All,
            _ => {}
        }
    }
    if let Some(raw_batch) = max_eager_batch.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(batch) = raw_batch.parse::<usize>() {
            return if batch == 0 {
                LazySpecPolicy::All
            } else {
                LazySpecPolicy::MaxEagerBatch(batch)
            };
        }
    }
    LazySpecPolicy::HotOnly
}

/// Whether lazy instantiation/upload is enabled for this process.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_prefill_graphs_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let value = std::env::var(LAZY_PREFILL_GRAPHS_ENV).ok();
        parse_lazy_prefill_enabled(value.as_deref())
    })
}

/// Whether the largest `terminal_prefill` graph is pre-pinned eager at startup (P3).
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_eager_terminal_prefill() -> bool {
    static EAGER: OnceLock<bool> = OnceLock::new();
    *EAGER.get_or_init(|| {
        let value = std::env::var(LAZY_EAGER_TERMINAL_PREFILL_ENV).ok();
        parse_lazy_eager_terminal_prefill(value.as_deref())
    })
}

/// Whether context-split prefill variant graphs are pre-uploaded eagerly at startup (W32-4D).
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn preupload_prefill_graphs_enabled() -> bool {
    static PREUPLOAD: OnceLock<bool> = OnceLock::new();
    *PREUPLOAD.get_or_init(|| {
        let value = std::env::var(PREUPLOAD_PREFILL_GRAPHS_ENV).ok();
        parse_preupload_prefill_graphs(value.as_deref())
    })
}

/// Whether evicted lazy `CUgraphExec`s are retired asynchronously off the critical path.
pub(crate) fn lazy_async_destroy_enabled() -> bool {
    static ASYNC_DESTROY: OnceLock<bool> = OnceLock::new();
    *ASYNC_DESTROY.get_or_init(|| {
        let value = std::env::var(LAZY_ASYNC_DESTROY_ENV).ok();
        parse_lazy_async_destroy(value.as_deref())
    })
}

/// Whether smart high-batch working-set protection is enabled for lazy speculative eviction.
pub(crate) fn lazy_spec_smart_evict_enabled() -> bool {
    static SMART_EVICT: OnceLock<bool> = OnceLock::new();
    *SMART_EVICT.get_or_init(|| {
        let value = std::env::var(LAZY_SPEC_SMART_EVICT_ENV).ok();
        parse_lazy_spec_smart_evict(value.as_deref())
    })
}

/// Whether lazy prefill remainder buckets pre-instantiate behind in-flight prefill chunks.
pub(crate) fn lazy_prewarm_prefill_enabled() -> bool {
    static PREWARM: OnceLock<bool> = OnceLock::new();
    *PREWARM.get_or_init(|| {
        let value = std::env::var(LAZY_PREWARM_PREFILL_ENV).ok();
        parse_lazy_prewarm_prefill(value.as_deref())
    })
}

/// Policy for lazy cold/wide speculative graph deferral (V1).
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_spec_policy() -> LazySpecPolicy {
    static POLICY: OnceLock<LazySpecPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let mode = std::env::var(LAZY_SPEC_GRAPHS_ENV).ok();
        let max_batch = std::env::var(LAZY_SPEC_MAX_EAGER_BATCH_ENV).ok();
        parse_lazy_spec_policy(mode.as_deref(), max_batch.as_deref())
    })
}

/// Bounded per-rank LRU slot count for cached lazy prefill/vision `CUgraphExec`s.
pub(crate) fn lazy_prefill_cache_slots() -> usize {
    static SLOTS: OnceLock<usize> = OnceLock::new();
    *SLOTS.get_or_init(|| {
        let value = std::env::var(LAZY_PREFILL_CACHE_SLOTS_ENV).ok();
        parse_lazy_prefill_cache_slots(value.as_deref())
    })
}

/// Bounded per-rank LRU slot count for cached lazy speculative `CUgraphExec`s, respecting
/// `FLARE_LAZY_SPEC_CACHE_SLOTS` when set or selecting the compact default (`10`) when
/// `deferred_spec_count <= 30` (`12` otherwise).
pub(crate) fn lazy_spec_cache_slots_for(deferred_spec_count: usize) -> usize {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    let value = RAW.get_or_init(|| std::env::var(LAZY_SPEC_CACHE_SLOTS_ENV).ok());
    parse_lazy_spec_cache_slots_for(value.as_deref(), deferred_spec_count)
}

/// Parse `FLARE_LAZY_SPEC_COLD_PENALTY_US`: defaults to `6000` us (6 ms), `0` disables,
/// clamped to `0..=100_000` us and returned in nanoseconds.
pub(crate) fn parse_lazy_spec_cold_penalty_ns(value: Option<&str>) -> u64 {
    let us = match value.map(str::trim) {
        None | Some("") => DEFAULT_LAZY_SPEC_COLD_PENALTY_US,
        Some(raw) => raw
            .parse::<u64>()
            .map_or(DEFAULT_LAZY_SPEC_COLD_PENALTY_US, |us| {
                us.min(MAX_LAZY_SPEC_COLD_PENALTY_US)
            }),
    };
    us.saturating_mul(1_000)
}

/// Process-wide cold instantiation penalty (ns) for non-resident lazy speculative graphs.
pub(crate) fn lazy_spec_cold_penalty_ns() -> u64 {
    static PENALTY_NS: OnceLock<u64> = OnceLock::new();
    *PENALTY_NS.get_or_init(|| {
        let value = std::env::var(LAZY_SPEC_COLD_PENALTY_US_ENV).ok();
        parse_lazy_spec_cold_penalty_ns(value.as_deref())
    })
}

/// Per-slot reserve cap (MiB) for lazy prefill/vision graphs.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_prefill_slot_cap_mib() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        let value = std::env::var(LAZY_PREFILL_SLOT_CAP_MIB_ENV).ok();
        parse_slot_cap_mib(
            value.as_deref(),
            DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB,
            MIN_LAZY_PREFILL_SLOT_CAP_MIB,
            MAX_LAZY_PREFILL_SLOT_CAP_MIB,
        )
    })
}

/// Per-slot reserve cap (MiB) for lazy speculative graphs.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_spec_slot_cap_mib() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        let value = std::env::var(LAZY_SPEC_SLOT_CAP_MIB_ENV).ok();
        parse_slot_cap_mib(
            value.as_deref(),
            DEFAULT_LAZY_SPEC_SLOT_CAP_MIB,
            MIN_LAZY_SPEC_SLOT_CAP_MIB,
            MAX_LAZY_SPEC_SLOT_CAP_MIB,
        )
    })
}

/// Heavy prefill/vision graph kinds eligible for deferred instantiation/upload.
/// Lifecycle (`init`, `restore`, `snapshot`, `resume`), `decode`, and `mixed` graphs always
/// remain eagerly instantiated; `speculative` deferral is governed by [`select_deferred_graphs`].
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn is_lazy_graph_kind(kind: &str) -> bool {
    matches!(
        kind,
        "prefill" | "terminal_prefill" | "scored_prefill" | "vision"
    )
}

/// Select which execution graphs to defer into the prefill/vision and speculative LRU caches.
///
/// - **P3 (`eager_terminal_prefill`):** pins the largest base non-terminal `prefill` graph eager
///   at startup (falling back to the largest `terminal_prefill` when a catalog has no `prefill`
///   graphs) together with tiny base `prefill` graphs up to `EAGER_TINY_PREFILL_MAX_TOKENS` (64).
/// - **V1 (`spec_policy`):** under `HotOnly` (default), catalogs with `> 16` speculative graphs
///   keep a compact hot anchor set eager (`B=1 W=1`, the full-draft max-packed bucket for every
///   batch capacity `B`, a ~62.5% acceptance-regime bucket for batches with `>= 5` buckets, and a
///   ~75% bucket for wide batches with `>= 11` buckets — 15 of 71 graphs on DS41) while deferring
///   the remaining cold/intermediate buckets into the dedicated speculative LRU cache.
#[cfg(test)]
pub(crate) fn select_deferred_graphs<'a>(
    graphs: &[LazyGraphSpec<'a>],
    excluded: &HashSet<&str>,
    lazy_enabled: bool,
    eager_terminal_prefill: bool,
    spec_policy: LazySpecPolicy,
) -> DeferredSelection<'a> {
    select_deferred_graphs_with_variants(
        graphs,
        excluded,
        lazy_enabled,
        eager_terminal_prefill,
        spec_policy,
        false,
    )
}

#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn select_deferred_graphs_with_variants<'a>(
    graphs: &[LazyGraphSpec<'a>],
    excluded: &HashSet<&str>,
    lazy_enabled: bool,
    eager_terminal_prefill: bool,
    spec_policy: LazySpecPolicy,
    preupload_prefill_variants: bool,
) -> DeferredSelection<'a> {
    let mut selection = DeferredSelection::default();
    if !lazy_enabled {
        return selection;
    }

    // Wave 27 PF27-1/PF27-7: Pin the largest base non-terminal `prefill` graph (`prefill18432` on
    // DS41) eager — a net 0 MiB swap from rarely-hit `terminal_prefill18432` — preferring base
    // graphs over `-split-ctx` variants and falling back to the largest `terminal_prefill` when a
    // catalog has no `prefill` graphs.
    let pick_largest_base = |kind: &str| {
        graphs
            .iter()
            .filter(|g| g.kind == kind && g.batch_capacity == 1 && !excluded.contains(g.name))
            .max_by(|a, b| {
                a.token_capacity
                    .cmp(&b.token_capacity)
                    .then_with(|| {
                        crate::model::catalog::context_variant(a.name)
                            .is_none()
                            .cmp(&crate::model::catalog::context_variant(b.name).is_none())
                    })
                    .then_with(|| a.name.cmp(b.name))
            })
            .map(|g| g.name)
    };
    let pinned_prefill = if eager_terminal_prefill {
        pick_largest_base("prefill").or_else(|| pick_largest_base("terminal_prefill"))
    } else {
        None
    };
    // Wave 32 W32-4D: Also pre-upload solo context-split prefill variant graphs (e.g.
    // `prefill18432-split-ctx32768`) eagerly at startup when `preupload_prefill_variants` is
    // enabled (`FLARE_PREUPLOAD_PREFILL_GRAPHS=1`), eliminating the Chunk 1->2 cold upload stall.
    let is_preuploaded_prefill_variant = |g: &LazyGraphSpec<'a>| {
        preupload_prefill_variants
            && eager_terminal_prefill
            && matches!(g.kind, "prefill" | "terminal_prefill")
            && g.batch_capacity == 1
            && crate::model::catalog::context_variant(g.name).is_some()
    };
    // Wave 31.2 (4B-1) / Wave 31.3 / Wave 31.5: Also keep solo (`batch_capacity == 1`) base
    // non-terminal `prefill` graphs with `token_capacity <= EAGER_TINY_PREFILL_MAX_TOKENS` (64,
    // e.g. `prefill16`, `prefill32`, `prefill64`, excluding `-split-ctx` variants and
    // `scored_prefill`/`terminal_prefill`/packed `B >= 2`) pinned eager alongside `pinned_prefill`.
    let is_pinned_tiny_prefill = |g: &LazyGraphSpec<'a>| {
        eager_terminal_prefill
            && g.kind == "prefill"
            && g.batch_capacity == 1
            && g.token_capacity <= EAGER_TINY_PREFILL_MAX_TOKENS
            && crate::model::catalog::context_variant(g.name).is_none()
    };

    for g in graphs {
        if excluded.contains(g.name) {
            continue;
        }
        if is_lazy_graph_kind(g.kind)
            && Some(g.name) != pinned_prefill
            && !is_pinned_tiny_prefill(g)
            && !is_preuploaded_prefill_variant(g)
        {
            selection.prefill.insert(g.name);
        }
    }

    let spec_graphs: Vec<LazyGraphSpec<'a>> = graphs
        .iter()
        .copied()
        .filter(|g| g.kind == "speculative" && !excluded.contains(g.name))
        .collect();

    match spec_policy {
        LazySpecPolicy::Disabled => {}
        LazySpecPolicy::All => {
            for g in spec_graphs {
                selection.speculative.insert(g.name);
            }
        }
        LazySpecPolicy::MaxEagerBatch(max_batch) => {
            for g in spec_graphs {
                if g.batch_capacity > max_batch {
                    selection.speculative.insert(g.name);
                }
            }
        }
        LazySpecPolicy::HotOnly => {
            if spec_graphs.len() <= HOT_ONLY_MIN_SPEC_GRAPHS {
                return selection;
            }
            let mut by_batch: BTreeMap<usize, Vec<LazyGraphSpec<'a>>> = BTreeMap::new();
            for g in &spec_graphs {
                by_batch.entry(g.batch_capacity).or_default().push(*g);
            }
            let max_batch = by_batch.keys().copied().max().unwrap_or(1);
            let mut hot: HashSet<&'a str> = HashSet::new();
            for (batch, group) in by_batch {
                // Keep B=1 W=1 eager for zero-cold-upload non-speculative/grammar C=1 fallback.
                if batch == 1 {
                    for g in group.iter().filter(|g| g.token_capacity <= 1) {
                        hot.insert(g.name);
                    }
                }
                let packed: Vec<LazyGraphSpec<'a>> = group
                    .iter()
                    .copied()
                    .filter(|g| g.token_capacity > 1)
                    .collect();
                if packed.is_empty() {
                    for g in &group {
                        hot.insert(g.name);
                    }
                    continue;
                }
                let max_drafts = packed.iter().map(|g| g.draft_tokens).max().unwrap_or(0);
                let mut top_draft: Vec<LazyGraphSpec<'a>> = packed
                    .into_iter()
                    .filter(|g| g.draft_tokens == max_drafts)
                    .collect();
                top_draft.sort_by(|a, b| {
                    a.packed_token_capacity
                        .cmp(&b.packed_token_capacity)
                        .then_with(|| a.token_capacity.cmp(&b.token_capacity))
                        .then_with(|| a.name.cmp(b.name))
                });
                let len = top_draft.len();
                if let Some(full) = top_draft.last() {
                    hot.insert(full.name);
                }
                // Wave 30.10 S6.3: Rebalance the eager HotOnly anchor set at net 0 B VRAM
                // (14 eager on budget-64 DS41, 15 eager on budget-96 DS41): low-batch tiers
                // (B=2,4) run cleanly at full draft width, freeing 2 anchor slots for the
                // dominant production C=16 shapes (B=16 M=55 and B=12 M=25).
                if batch > 1 && batch.saturating_mul(3) >= max_batch && len >= 5 {
                    hot.insert(top_draft[(len * 5) / 8].name);
                }
                if batch > 1
                    && batch < max_batch
                    && batch.saturating_mul(4) >= max_batch.saturating_mul(3)
                    && len >= 8
                {
                    hot.insert(top_draft[(len * 3) / 8].name);
                }
                if batch > 1 && batch == max_batch {
                    if len >= 11 {
                        hot.insert(top_draft[(len * 2) / 3].name);
                        hot.insert(top_draft[(len * 3) / 4].name);
                    } else if len >= 9 {
                        hot.insert(top_draft[len - 2].name);
                    }
                }
            }
            for g in spec_graphs {
                if !hot.contains(g.name) {
                    selection.speculative.insert(g.name);
                }
            }
        }
    }

    selection
}

/// VRAM safety reservation (in bytes) held back during KV-cache sizing for deferred
/// prefill/vision executables (`DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB = 9 MiB/slot`).
#[cfg(test)]
pub(crate) fn lazy_graph_reserve_bytes(deferred_node_counts: &[usize], cache_slots: usize) -> u64 {
    lazy_graph_reserve_bytes_with_cap(
        deferred_node_counts,
        cache_slots,
        DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB,
    )
}

#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_graph_reserve_bytes_with_cap(
    deferred_node_counts: &[usize],
    cache_slots: usize,
    slot_cap_mib: u64,
) -> u64 {
    if deferred_node_counts.is_empty() || cache_slots == 0 {
        return 0;
    }
    let active_slots = cache_slots.min(deferred_node_counts.len());
    let mut sorted = deferred_node_counts.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let top_nodes: u64 = sorted.iter().take(active_slots).map(|&n| n as u64).sum();
    // Measured 7.38 MiB avg / 8.0 MiB max per DS41 SM120 prefill graph: budget 2.5 KiB/node
    // + 1 MiB fixed exec overhead per active cache slot + 6 MiB cushion, capped at
    // `slot_cap_mib` MiB/slot (default 9 MiB/slot -> 27 MiB for 3 slots).
    let estimate = top_nodes
        .saturating_mul(2560)
        .saturating_add((active_slots as u64).saturating_mul(1 << 20))
        .saturating_add(6 << 20);
    let cap = (active_slots as u64)
        .saturating_mul(slot_cap_mib << 20)
        .min(256 << 20);
    estimate.min(cap)
}

/// VRAM safety reservation (in bytes) held back during KV-cache sizing for deferred
/// speculative executables (`DEFAULT_LAZY_SPEC_SLOT_CAP_MIB = 3 MiB/slot`).
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_spec_reserve_bytes_with_cap(
    deferred_spec_node_counts: &[usize],
    cache_slots: usize,
    slot_cap_mib: u64,
) -> u64 {
    if deferred_spec_node_counts.is_empty() || cache_slots == 0 {
        return 0;
    }
    let active_slots = cache_slots.min(deferred_spec_node_counts.len());
    let mut sorted = deferred_spec_node_counts.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let top_nodes: u64 = sorted.iter().take(active_slots).map(|&n| n as u64).sum();
    // Empirically measured ~3.10 MiB/slot across DS41 SM120 speculative graphs:
    // budget 3 KiB/node + 1.25 MiB per slot + 8 MiB cushion (~83 MiB for 24x650-node DS41
    // slots, safely covering 24*3.10=74.4 MiB + driver fragmentation), capped at
    // `slot_cap_mib` MiB/slot (default 4 MiB/slot -> 96 MiB ceiling for large catalogs).
    let estimate = top_nodes
        .saturating_mul(3072)
        .saturating_add((active_slots as u64).saturating_mul(1280 << 10))
        .saturating_add(8 << 20);
    let cap = (active_slots as u64)
        .saturating_mul(slot_cap_mib << 20)
        .min(256 << 20);
    estimate.min(cap)
}

/// Saturating hit-count ceiling for LFU-protected eviction so stale shapes still age out
/// promptly across workload shifts (e.g. C=16 -> C=1).
const MAX_HOT_HITS: u32 = 8;

/// Number of most-recently-used entries strictly protected from eviction to guarantee
/// 2-frame pipelining safety (`FRAMES == 2`, `max_slots >= 3`).
const PIPELINE_PROTECTED_RECENT: usize = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CacheEntry<H> {
    graph_index: usize,
    handle: H,
    last_fence: Fence,
    hits: u32,
    priority: u8,
}

/// Single-threaded bounded cache of instantiated lazy `CUgraphExec`s owned by `GraphExecutor`.
///
/// Uses a 2-frame-safe, lockstep-deterministic aged-LFU/LRU policy (optionally enhanced with
/// Wave 32.3 4C smart high-batch working-set protection via `smart_evict`):
/// - The 2 most recently used entries (highest `last_fence`) are never evicted, guaranteeing
///   `victim.last_fence <= completed` under 2-frame pipelining without stream synchronization.
/// - Among remaining entries, the cache evicts the lowest `(effective_hits, [priority,] last_fence)`
///   entry so one-off cold/tail-drain scans (`B=1,2`) never evict hot prefill or active `B >= 8`
///   speculative working-set shapes.
/// - On each eviction, remaining entries decrement `hits` by 1 so previously hot shapes age out
///   cleanly (losing their priority bonus once `hits == 0`) when the serving regime changes.
pub(crate) struct LazyGraphCache<H = usize> {
    max_slots: usize,
    smart_evict: bool,
    entries: Vec<CacheEntry<H>>,
}

impl<H: Copy> LazyGraphCache<H> {
    pub(crate) fn new(max_slots: usize) -> Self {
        Self::with_smart_evict(max_slots, false)
    }

    pub(crate) fn with_smart_evict(max_slots: usize, smart_evict: bool) -> Self {
        let capacity = if max_slots == 0 {
            0
        } else {
            max_slots.max(MIN_LAZY_PREFILL_CACHE_SLOTS)
        };
        Self {
            max_slots: capacity,
            smart_evict,
            entries: Vec::with_capacity(capacity),
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if `graph_index` already has an instantiated executable cached.
    pub(crate) fn contains(&self, graph_index: usize) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.graph_index == graph_index)
    }

    /// True if `graph_index` is uncached and a free slot exists so prewarming will NEVER call
    /// synchronous `cuGraphExecDestroy` while a GPU graph is running (Wave 29 FC29-2).
    pub(crate) fn can_prewarm(&self, graph_index: usize) -> bool {
        self.max_slots > 0 && self.entries.len() < self.max_slots && !self.contains(graph_index)
    }

    /// True if the cache is full (`len >= max_slots`) and should proactively evict one
    /// LRU/aged-LFU victim while the GPU is completely idle (`outstanding == 0`) so the next
    /// in-flight `prewarm()` always has a free slot without blocking on `cuGraphExecDestroy`.
    pub(crate) fn needs_idle_evict(&self) -> bool {
        self.max_slots > 0 && self.entries.len() >= self.max_slots
    }

    /// Proactively evict one LRU/aged-LFU victim (`max_slots -> max_slots - 1`) while the GPU
    /// is idle (`outstanding == 0`), destroying its handle synchronously. Returns `Ok(true)` if
    /// a victim was evicted, or `Ok(false)` when a free slot already exists.
    pub(crate) fn evict_one_idle<E, Destroy>(
        &mut self,
        destroy: Destroy,
    ) -> std::result::Result<bool, E>
    where
        Destroy: FnOnce(H) -> std::result::Result<(), E>,
    {
        if !self.needs_idle_evict() {
            return Ok(false);
        }
        let victim_pos = self.select_victim_pos();
        let victim = self.entries.swap_remove(victim_pos);
        self.age_entries();
        destroy(victim.handle)?;
        Ok(true)
    }

    /// Pre-instantiate and cache `graph_index` ahead of launch while another frame is in-flight.
    ///
    /// Wave 29 FC29-2: Only runs when a free slot already exists (`entries.len() < max_slots`),
    /// so `prewarm()` NEVER calls synchronous `cuGraphExecDestroy` while a GPU graph is executing.
    /// Inserts the prewarmed entry at `last_fence = Fence(0)` so it never displaces the 2
    /// in-flight frames from `PIPELINE_PROTECTED_RECENT`. Returns `Ok(true)` if instantiated,
    /// `Ok(false)` if already cached or skipped because no free slot exists.
    pub(crate) fn prewarm<E, Inst>(
        &mut self,
        graph_index: usize,
        instantiate: Inst,
    ) -> std::result::Result<bool, E>
    where
        Inst: FnOnce() -> std::result::Result<H, E>,
    {
        if !self.can_prewarm(graph_index) {
            return Ok(false);
        }
        debug_assert!(self.entries.len() < self.max_slots);
        let handle = instantiate()?;
        self.entries.push(CacheEntry {
            graph_index,
            handle,
            last_fence: Fence(0),
            hits: 1,
            priority: 0,
        });
        Ok(true)
    }

    /// Deferred-destroy variant of [`Self::prewarm`] for explicit `FLARE_LAZY_ASYNC_DESTROY=1`.
    /// Also gated on a free slot (`entries.len() < max_slots`) so no victim is evicted in flight.
    pub(crate) fn prewarm_deferred<E, Inst, FlushFn>(
        &mut self,
        graph_index: usize,
        mut instantiate: Inst,
        mut flush_deferred: FlushFn,
    ) -> std::result::Result<bool, E>
    where
        Inst: FnMut() -> std::result::Result<H, E>,
        FlushFn: FnMut(),
    {
        if !self.can_prewarm(graph_index) {
            return Ok(false);
        }
        debug_assert!(self.entries.len() < self.max_slots);
        match instantiate() {
            Ok(handle) => {
                self.entries.push(CacheEntry {
                    graph_index,
                    handle,
                    last_fence: Fence(0),
                    hits: 1,
                    priority: 0,
                });
                Ok(true)
            }
            Err(_) => {
                flush_deferred();
                let handle = instantiate()?;
                self.entries.push(CacheEntry {
                    graph_index,
                    handle,
                    last_fence: Fence(0),
                    hits: 1,
                    priority: 0,
                });
                Ok(true)
            }
        }
    }

    /// Deterministically choose a victim slot outside the 2 most recently launched entries.
    fn select_victim_pos(&self) -> usize {
        debug_assert!(self.entries.len() > PIPELINE_PROTECTED_RECENT);
        // Find the two highest `last_fence` indices (the 2-frame in-flight window).
        let mut newest = (usize::MAX, Fence(0));
        let mut second = (usize::MAX, Fence(0));
        for (pos, entry) in self.entries.iter().enumerate() {
            if newest.0 == usize::MAX || entry.last_fence >= newest.1 {
                second = newest;
                newest = (pos, entry.last_fence);
            } else if second.0 == usize::MAX || entry.last_fence >= second.1 {
                second = (pos, entry.last_fence);
            }
        }
        if self.smart_evict {
            self.entries
                .iter()
                .enumerate()
                .filter(|&(pos, _)| pos != newest.0 && pos != second.0)
                .min_by_key(|(_, entry)| {
                    // Warm high-batch entries (`hits > 0`, `priority > 0`) receive a bounded
                    // effective-hit protection against 1-shot tail-drain (`B=1,2`) arrivals,
                    // while entries aged down to `hits == 0` lose both bonus and priority
                    // tie-breaking so they evict in pure LRU order on regime shifts.
                    let effective_priority = if entry.hits > 0 { entry.priority } else { 0 };
                    let bonus = u32::from(effective_priority).saturating_mul(2);
                    (
                        entry.hits.saturating_add(bonus),
                        effective_priority,
                        entry.last_fence,
                    )
                })
                .map(|(pos, _)| pos)
                .expect("full lazy graph cache (>=3 slots) must contain an evictable entry")
        } else {
            self.entries
                .iter()
                .enumerate()
                .filter(|&(pos, _)| pos != newest.0 && pos != second.0)
                .min_by_key(|(_, entry)| (entry.hits, entry.last_fence))
                .map(|(pos, _)| pos)
                .expect("full lazy graph cache (>=3 slots) must contain an evictable entry")
        }
    }

    fn age_entries(&mut self) {
        for entry in &mut self.entries {
            entry.hits = entry.hits.saturating_sub(1);
        }
    }

    /// Pre-commit lazy graph preparation (Wave 32.3.1 hotfix): ensure `graph_index` is
    /// instantiated and cached *before* `ring.commit(epoch)` so any `cuGraphInstantiate` /
    /// `cuGraphUpload` failure (e.g. tight-VRAM OOM on one rank) aborts cleanly across all ranks
    /// instead of stranding peers inside a committed TP collective.
    pub(crate) fn prepare_for_launch<E, Inst, SyncFn, FlushFn, Destroy>(
        &mut self,
        graph_index: usize,
        completed: Fence,
        mut instantiate: Inst,
        sync_stream: SyncFn,
        mut flush_deferred: FlushFn,
        destroy: Destroy,
    ) -> std::result::Result<bool, E>
    where
        Inst: FnMut() -> std::result::Result<H, E>,
        SyncFn: FnOnce() -> std::result::Result<(), E>,
        FlushFn: FnMut(),
        Destroy: FnOnce(H) -> std::result::Result<(), E>,
    {
        assert!(
            self.max_slots >= MIN_LAZY_PREFILL_CACHE_SLOTS,
            "lazy graph prepare_for_launch called on inactive cache"
        );
        if self.contains(graph_index) {
            return Ok(false);
        }
        flush_deferred();
        if self.entries.len() >= self.max_slots {
            let victim_pos = self.select_victim_pos();
            if self.entries[victim_pos].last_fence > completed {
                sync_stream()?;
            }
            let victim = self.entries.swap_remove(victim_pos);
            self.age_entries();
            destroy(victim.handle)?;
        }
        let handle = instantiate()?;
        self.entries.push(CacheEntry {
            graph_index,
            handle,
            last_fence: completed,
            hits: 0,
            priority: 0,
        });
        Ok(true)
    }

    /// Resolve a lazy graph executable for `graph_index` at submission `fence`, destroying any
    /// evicted victim synchronously *before* instantiating the replacement.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn resolve<E, Inst, SyncFn, Destroy>(
        &mut self,
        graph_index: usize,
        fence: Fence,
        completed: Fence,
        instantiate: Inst,
        sync_stream: SyncFn,
        destroy: Destroy,
    ) -> std::result::Result<H, E>
    where
        Inst: FnOnce() -> std::result::Result<H, E>,
        SyncFn: FnOnce() -> std::result::Result<(), E>,
        Destroy: FnOnce(H) -> std::result::Result<(), E>,
    {
        self.resolve_with_priority(
            graph_index,
            fence,
            completed,
            0,
            instantiate,
            sync_stream,
            destroy,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_with_priority<E, Inst, SyncFn, Destroy>(
        &mut self,
        graph_index: usize,
        fence: Fence,
        completed: Fence,
        priority: u8,
        instantiate: Inst,
        sync_stream: SyncFn,
        destroy: Destroy,
    ) -> std::result::Result<H, E>
    where
        Inst: FnOnce() -> std::result::Result<H, E>,
        SyncFn: FnOnce() -> std::result::Result<(), E>,
        Destroy: FnOnce(H) -> std::result::Result<(), E>,
    {
        assert!(
            self.max_slots >= MIN_LAZY_PREFILL_CACHE_SLOTS,
            "lazy graph resolve called on inactive cache"
        );
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|entry| entry.graph_index == graph_index)
        {
            entry.last_fence = fence;
            entry.hits = entry.hits.saturating_add(1).min(MAX_HOT_HITS);
            entry.priority = entry.priority.max(priority);
            return Ok(entry.handle);
        }
        if self.entries.len() >= self.max_slots {
            let victim_pos = self.select_victim_pos();
            if self.entries[victim_pos].last_fence > completed {
                sync_stream()?;
            }
            let victim = self.entries.swap_remove(victim_pos);
            self.age_entries();
            destroy(victim.handle)?;
        }
        let handle = instantiate()?;
        self.entries.push(CacheEntry {
            graph_index,
            handle,
            last_fence: fence,
            hits: 1,
            priority,
        });
        Ok(handle)
    }

    /// Resolve a lazy graph executable and return any evicted victim handle for post-launch
    /// deferred asynchronous destruction, keeping `cuGraphExecDestroy` (~12.5 ms) off the
    /// critical path before `cuGraphLaunch`.
    ///
    /// If `instantiate()` fails while VRAM is tight (holding `max_slots + 1` transiently or
    /// overlapping a previously retired async destroy), this automatically flushes any prior
    /// deferred destruction, destroys the evicted victim synchronously, and retries once.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn resolve_deferred<E, Inst, SyncFn, FlushFn, Destroy>(
        &mut self,
        graph_index: usize,
        fence: Fence,
        completed: Fence,
        instantiate: Inst,
        sync_stream: SyncFn,
        flush_deferred: FlushFn,
        destroy_sync: Destroy,
    ) -> std::result::Result<(H, Option<H>), E>
    where
        Inst: FnMut() -> std::result::Result<H, E>,
        SyncFn: FnOnce() -> std::result::Result<(), E>,
        FlushFn: FnMut(),
        Destroy: FnOnce(H) -> std::result::Result<(), E>,
    {
        self.resolve_deferred_with_priority(
            graph_index,
            fence,
            completed,
            0,
            instantiate,
            sync_stream,
            flush_deferred,
            destroy_sync,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_deferred_with_priority<E, Inst, SyncFn, FlushFn, Destroy>(
        &mut self,
        graph_index: usize,
        fence: Fence,
        completed: Fence,
        priority: u8,
        mut instantiate: Inst,
        sync_stream: SyncFn,
        mut flush_deferred: FlushFn,
        destroy_sync: Destroy,
    ) -> std::result::Result<(H, Option<H>), E>
    where
        Inst: FnMut() -> std::result::Result<H, E>,
        SyncFn: FnOnce() -> std::result::Result<(), E>,
        FlushFn: FnMut(),
        Destroy: FnOnce(H) -> std::result::Result<(), E>,
    {
        assert!(
            self.max_slots >= MIN_LAZY_PREFILL_CACHE_SLOTS,
            "lazy graph resolve_deferred called on inactive cache"
        );
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|entry| entry.graph_index == graph_index)
        {
            entry.last_fence = fence;
            entry.hits = entry.hits.saturating_add(1).min(MAX_HOT_HITS);
            entry.priority = entry.priority.max(priority);
            return Ok((entry.handle, None));
        }
        let evicted = if self.entries.len() >= self.max_slots {
            let victim_pos = self.select_victim_pos();
            if self.entries[victim_pos].last_fence > completed {
                sync_stream()?;
            }
            let victim = self.entries.swap_remove(victim_pos);
            self.age_entries();
            Some(victim.handle)
        } else {
            None
        };
        match instantiate() {
            Ok(handle) => {
                self.entries.push(CacheEntry {
                    graph_index,
                    handle,
                    last_fence: fence,
                    hits: 1,
                    priority,
                });
                Ok((handle, evicted))
            }
            Err(_) => {
                // Tight-VRAM fallback: reclaim both any previously retired background victim
                // and the newly evicted victim synchronously before retrying once.
                flush_deferred();
                if let Some(victim_handle) = evicted {
                    destroy_sync(victim_handle)?;
                }
                let handle = instantiate()?;
                self.entries.push(CacheEntry {
                    graph_index,
                    handle,
                    last_fence: fence,
                    hits: 1,
                    priority,
                });
                Ok((handle, None))
            }
        }
    }

    /// Destroy every cached executable in reverse insertion order.
    pub(crate) fn clear<Destroy>(&mut self, mut destroy: Destroy)
    where
        Destroy: FnMut(H),
    {
        for entry in self.entries.drain(..).rev() {
            destroy(entry.handle);
        }
    }
}

struct DeferredDestroyState<H, E> {
    pending: Option<H>,
    in_flight: bool,
    shutdown: bool,
    panicked: bool,
    last_error: Option<E>,
}

type DestroyFn<H, E> = Arc<Mutex<Box<dyn FnMut(H) -> std::result::Result<(), E> + Send>>>;

/// Rank-local background reaper for evicted lazy `CUgraphExec` handles.
///
/// Caps un-reclaimed evicted handles to at most 1 at any instant, runs off pinned execution
/// cores, captures any CUDA destroy error, and joins cleanly on [`Self::shutdown`] / [`Drop`].
pub(crate) struct DeferredDestroyer<H: Copy + Send + 'static = usize, E: Send + 'static = crate::Error> {
    shared: Arc<(Mutex<DeferredDestroyState<H, E>>, Condvar)>,
    destroy: DestroyFn<H, E>,
    worker: Option<JoinHandle<()>>,
}

impl<H: Copy + Send + 'static, E: Send + 'static> DeferredDestroyer<H, E> {
    pub(crate) fn spawn<F>(name: String, destroy: F) -> std::io::Result<Self>
    where
        F: FnMut(H) -> std::result::Result<(), E> + Send + 'static,
    {
        let shared = Arc::new((
            Mutex::new(DeferredDestroyState {
                pending: None,
                in_flight: false,
                shutdown: false,
                panicked: false,
                last_error: None,
            }),
            Condvar::new(),
        ));
        let destroy: DestroyFn<H, E> = Arc::new(Mutex::new(Box::new(destroy)));
        let worker_shared = shared.clone();
        let worker_destroy = destroy.clone();
        let worker = thread::Builder::new().name(name).spawn(move || {
            crate::os::unpin_current_thread();
            let (lock, cv) = &*worker_shared;
            loop {
                let handle = {
                    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while state.pending.is_none() && !state.shutdown {
                        state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
                    }
                    let Some(handle) = state.pending.take() else {
                        break;
                    };
                    state.in_flight = true;
                    handle
                };
                // Wave 31 FC-M3: Catch panics inside `destroy` so `in_flight` always clears
                // and waiters (`flush`/`retire`/`shutdown`) never deadlock.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut func = worker_destroy.lock().unwrap_or_else(|e| e.into_inner());
                    (func)(handle)
                }));
                let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
                let panicked = match result {
                    Ok(Ok(())) => false,
                    Ok(Err(err)) => {
                        if state.last_error.is_none() {
                            state.last_error = Some(err);
                        }
                        false
                    }
                    Err(_) => {
                        state.panicked = true;
                        state.shutdown = true;
                        true
                    }
                };
                state.in_flight = false;
                cv.notify_all();
                if panicked {
                    break;
                }
            }
        })?;
        Ok(Self {
            shared,
            destroy,
            worker: Some(worker),
        })
    }

    /// Hand an already-completed victim handle to the background reaper thread.
    ///
    /// Bounds concurrent un-reclaimed victims to at most 1: if a prior background destroy is
    /// still executing, waits for it to finish before queuing `handle`. If the reaper has already
    /// shut down (or exited after a panic), destroys `handle` synchronously so it never leaks.
    /// Returns any error recorded by an earlier asynchronous destruction (or synchronous fallback).
    pub(crate) fn retire(&self, handle: H) -> std::result::Result<(), E> {
        let (lock, cv) = &*self.shared;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        while state.pending.is_some() || state.in_flight {
            state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let prior_error = state.last_error.take();
        if !state.shutdown {
            state.pending = Some(handle);
            cv.notify_one();
            return match prior_error {
                Some(err) => Err(err),
                None => Ok(()),
            };
        }
        drop(state);
        let sync_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut func = self.destroy.lock().unwrap_or_else(|e| e.into_inner());
            (func)(handle)
        }))
        .unwrap_or(Ok(()));
        match prior_error {
            Some(err) => Err(err),
            None => sync_result,
        }
    }

    /// Wait until any queued or active background destruction finishes.
    pub(crate) fn flush(&self) {
        let (lock, cv) = &*self.shared;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        while state.pending.is_some() || state.in_flight {
            state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Drain all queued victims, join the reaper thread, and return any recorded error.
    pub(crate) fn shutdown(&mut self) -> std::result::Result<(), E> {
        let (lock, cv) = &*self.shared;
        {
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            cv.notify_all();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        match state.last_error.take() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

impl<H: Copy + Send + 'static, E: Send + 'static> Drop for DeferredDestroyer<H, E> {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ds41_catalog_names_and_specs() -> Vec<(String, &'static str, usize, usize, usize, usize)> {
        let mut items = Vec::new();
        for w in [
            128, 256, 512, 768, 1536, 2304, 3072, 4608, 6144, 8448, 9216, 12288, 15360, 18432,
        ] {
            items.push((format!("prefill{w}"), "prefill", 1, w, 0, 0));
        }
        items.push((
            "terminal_prefill18432".to_owned(),
            "terminal_prefill",
            1,
            18432,
            0,
            0,
        ));
        for w in [576, 1152, 2304, 4608, 9216] {
            items.push((format!("vision{w}"), "vision", 1, w, 0, 0));
        }
        for b in [1, 2, 4, 6, 8, 12, 16] {
            items.push((format!("speculative{b}x1"), "speculative", b, 1, b, 0));
        }
        let packed_d5: &[(usize, &[usize])] = &[
            (1, &[6]),
            (2, &[6, 7, 8, 10, 12]),
            (4, &[6, 7, 8, 9, 11, 13, 16, 20, 24]),
            (6, &[7, 8, 10, 12, 15, 18, 22, 27, 32, 36]),
            (8, &[9, 11, 12, 14, 17, 21, 26, 32, 39, 47]),
            (12, &[13, 16, 20, 25, 32, 38, 47, 62, 72]),
            (16, &[17, 19, 22, 28, 32, 36, 41, 47, 55, 64, 78, 96]),
        ];
        for &(b, ps) in packed_d5 {
            for &p in ps {
                items.push((
                    format!("packed-speculative{b}x6-drafts5-tokens{p}"),
                    "speculative",
                    b,
                    6,
                    p,
                    5,
                ));
            }
        }
        for b in [1, 2, 4] {
            items.push((
                format!("packed-speculative{b}x6-drafts4-tokens5"),
                "speculative",
                b,
                6,
                5,
                4,
            ));
        }
        for b in [1, 2] {
            items.push((
                format!("packed-speculative{b}x6-drafts3-tokens4"),
                "speculative",
                b,
                6,
                4,
                3,
            ));
            items.push((
                format!("packed-speculative{b}x6-drafts2-tokens3"),
                "speculative",
                b,
                6,
                3,
                2,
            ));
        }
        items.push((
            "packed-speculative1x6-drafts1-tokens2".to_owned(),
            "speculative",
            1,
            6,
            2,
            1,
        ));
        for b in [1, 2, 4, 6, 8, 12, 16] {
            for kind in ["resume", "init", "restore", "snapshot"] {
                items.push((format!("{kind}{b}"), kind, b, 1, 0, 0));
            }
        }
        assert_eq!(items.len(), 119);
        items
    }

    #[test]
    fn env_flag_parsing_defaults_on_and_honors_disable_tokens() {
        assert!(parse_lazy_prefill_enabled(None));
        assert!(parse_lazy_prefill_enabled(Some("")));
        assert!(parse_lazy_prefill_enabled(Some("   ")));
        assert!(parse_lazy_prefill_enabled(Some("1")));
        assert!(parse_lazy_prefill_enabled(Some("true")));
        assert!(parse_lazy_prefill_enabled(Some("ON")));
        assert!(!parse_lazy_prefill_enabled(Some("0")));
        assert!(!parse_lazy_prefill_enabled(Some("false")));
        assert!(!parse_lazy_prefill_enabled(Some("FALSE")));
        assert!(!parse_lazy_prefill_enabled(Some("off")));
        assert!(!parse_lazy_prefill_enabled(Some("no")));
        assert!(!parse_lazy_prefill_enabled(Some(" 0 ")));
        assert!(parse_lazy_eager_terminal_prefill(None));
        assert!(!parse_lazy_eager_terminal_prefill(Some("0")));
    }

    #[test]
    fn cache_slots_and_caps_parsing_default_and_clamp_to_safe_bounds() {
        assert_eq!(parse_lazy_prefill_cache_slots(None), 16);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("")), 16);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("invalid")), 16);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("0")), 16);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("1")), 3);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("2")), 3);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("3")), 3);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("4")), 4);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("6")), 6);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("8")), 8);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("999")), 64);

        assert_eq!(parse_lazy_spec_cache_slots(None), 24);
        assert_eq!(parse_lazy_spec_cache_slots_for(None, 28), 10);
        assert_eq!(parse_lazy_spec_cache_slots_for(None, 30), 10);
        assert_eq!(parse_lazy_spec_cache_slots_for(None, 54), 24);
        assert_eq!(parse_lazy_spec_cache_slots_for(None, 63), 24);
        assert_eq!(parse_lazy_spec_cache_slots_for(Some("16"), 28), 16);
        assert_eq!(parse_lazy_spec_cache_slots(Some("2")), 3);
        assert_eq!(parse_lazy_spec_cache_slots(Some("8")), 8);
        assert_eq!(parse_lazy_spec_cache_slots(Some("12")), 12);
        assert_eq!(parse_lazy_spec_cache_slots(Some("24")), 24);
        assert_eq!(parse_lazy_spec_cache_slots(Some("32")), 32);
        assert_eq!(parse_lazy_spec_cache_slots(Some("999")), 64);

        assert_eq!(parse_lazy_spec_cold_penalty_ns(None), 0);
        assert_eq!(parse_lazy_spec_cold_penalty_ns(Some("")), 0);
        assert_eq!(parse_lazy_spec_cold_penalty_ns(Some("bad")), 0);
        assert_eq!(parse_lazy_spec_cold_penalty_ns(Some("0")), 0);
        assert_eq!(parse_lazy_spec_cold_penalty_ns(Some("7500")), 7_500_000);
        assert_eq!(parse_lazy_spec_cold_penalty_ns(Some("9999999")), 100_000_000);

        assert_eq!(parse_slot_cap_mib(None, DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB, 4, 64), 9);
        assert_eq!(parse_slot_cap_mib(Some("1"), DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB, 4, 64), 4);
        assert_eq!(parse_slot_cap_mib(Some("22"), DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB, 4, 64), 22);
        assert_eq!(parse_slot_cap_mib(Some("200"), DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB, 4, 64), 64);

        assert_eq!(parse_slot_cap_mib(None, DEFAULT_LAZY_SPEC_SLOT_CAP_MIB, 2, 32), 4);
        assert_eq!(parse_slot_cap_mib(Some("1"), DEFAULT_LAZY_SPEC_SLOT_CAP_MIB, 2, 32), 2);
        assert_eq!(parse_slot_cap_mib(Some("4"), DEFAULT_LAZY_SPEC_SLOT_CAP_MIB, 2, 32), 4);

        // Wave 32.3.1 hotfix: async destroy defaults OFF to avoid CUcontext-lock stalls &
        // transient max_slots+2 VRAM spikes; explicit opt-in still works.
        assert!(!parse_lazy_async_destroy(None));
        assert!(!parse_lazy_async_destroy(Some("")));
        assert!(!parse_lazy_async_destroy(Some("   ")));
        assert!(!parse_lazy_async_destroy(Some("0")));
        assert!(!parse_lazy_async_destroy(Some("false")));
        assert!(!parse_lazy_async_destroy(Some("off")));
        assert!(!parse_lazy_async_destroy(Some("no")));
        assert!(parse_lazy_async_destroy(Some("1")));
        assert!(parse_lazy_async_destroy(Some(" 1 ")));
        assert!(parse_lazy_async_destroy(Some("true")));
        assert!(parse_lazy_async_destroy(Some("ON")));
        assert!(parse_lazy_async_destroy(Some("yes")));
    }

    #[test]
    fn lazy_spec_policy_parsing_supports_hot_only_disable_all_and_max_batch() {
        assert_eq!(parse_lazy_spec_policy(None, None), LazySpecPolicy::HotOnly);
        assert_eq!(parse_lazy_spec_policy(Some("hot_only"), None), LazySpecPolicy::HotOnly);
        assert_eq!(parse_lazy_spec_policy(Some("1"), None), LazySpecPolicy::HotOnly);
        assert_eq!(parse_lazy_spec_policy(Some("0"), None), LazySpecPolicy::Disabled);
        assert_eq!(parse_lazy_spec_policy(Some("off"), Some("4")), LazySpecPolicy::Disabled);
        assert_eq!(parse_lazy_spec_policy(Some("eager"), None), LazySpecPolicy::Disabled);
        assert_eq!(parse_lazy_spec_policy(Some("all"), None), LazySpecPolicy::All);
        assert_eq!(parse_lazy_spec_policy(None, Some("4")), LazySpecPolicy::MaxEagerBatch(4));
        assert_eq!(parse_lazy_spec_policy(None, Some("0")), LazySpecPolicy::All);
    }

    #[test]
    fn lazy_graph_kind_filter_keeps_decode_speculative_and_lifecycle_separate() {
        for deferred in ["prefill", "terminal_prefill", "scored_prefill", "vision"] {
            assert!(is_lazy_graph_kind(deferred), "{deferred} should be lazy");
        }
        for eager in [
            "init",
            "restore",
            "snapshot",
            "decode",
            "speculative",
            "mixed",
            "resume",
        ] {
            assert!(!is_lazy_graph_kind(eager), "{eager} must not match prefill/vision filter");
        }
    }

    #[test]
    fn ds41_catalog_p3_pins_terminal_prefill_and_v1_defers_56_cold_spec_graphs() {
        let raw = ds41_catalog_names_and_specs();
        let specs: Vec<LazyGraphSpec<'_>> = raw
            .iter()
            .map(|(name, kind, b, w, p, d)| LazyGraphSpec {
                name: name.as_str(),
                kind,
                batch_capacity: *b,
                token_capacity: *w,
                packed_token_capacity: *p,
                draft_tokens: *d,
            })
            .collect();
        let excluded = HashSet::new();

        // Wave 27 PF27-1/PF27-7 + Wave 31.3 4B-1: Pin largest non-terminal `prefill`
        // (`prefill18432`) and tiny BRRR `prefill` (`token_capacity <= 64`) eager; full-staged
        // `prefill128` stays deferred (+ ~6.7 MiB KV / faster boot).
        let sel = select_deferred_graphs(&specs, &excluded, true, true, LazySpecPolicy::HotOnly);
        assert!(!sel.prefill.contains("prefill18432"));
        assert!(sel.prefill.contains("prefill128"));
        assert!(sel.prefill.contains("prefill256"));
        assert_eq!(sel.prefill.len(), 19);
        assert!(sel.prefill.contains("terminal_prefill18432"));
        assert!(sel.prefill.contains("vision9216"));

        // Wave 30.10 S6.3 HotOnly: 56 of 71 speculative graphs deferred, 15 hot anchors across
        // all batch tiers (B=1,2,4,6,8,12,16) stay eager at 0 B extra VRAM, anchoring both
        // dominant C=16 shapes (B=16 M=55 and B=12 M=25).
        assert_eq!(sel.speculative.len(), 56);
        for must_be_eager in [
            "speculative1x1",
            "packed-speculative1x6-drafts5-tokens6",
            "packed-speculative2x6-drafts5-tokens12",
            "packed-speculative4x6-drafts5-tokens24",
            "packed-speculative6x6-drafts5-tokens22",
            "packed-speculative6x6-drafts5-tokens36",
            "packed-speculative8x6-drafts5-tokens26",
            "packed-speculative8x6-drafts5-tokens47",
            "packed-speculative12x6-drafts5-tokens25",
            "packed-speculative12x6-drafts5-tokens38",
            "packed-speculative12x6-drafts5-tokens72",
            "packed-speculative16x6-drafts5-tokens47",
            "packed-speculative16x6-drafts5-tokens55",
            "packed-speculative16x6-drafts5-tokens64",
            "packed-speculative16x6-drafts5-tokens96",
        ] {
            assert!(
                !sel.speculative.contains(must_be_eager),
                "{must_be_eager} must remain eager in HotOnly"
            );
        }
        // Cold/intermediate speculative buckets are deferred.
        for must_be_lazy in [
            "packed-speculative2x6-drafts5-tokens10",
            "packed-speculative4x6-drafts5-tokens13",
            "packed-speculative16x6-drafts5-tokens17",
            "packed-speculative16x6-drafts5-tokens78",
            "packed-speculative12x6-drafts5-tokens62",
            "packed-speculative1x6-drafts1-tokens2",
            "speculative16x1",
        ] {
            assert!(
                sel.speculative.contains(must_be_lazy),
                "{must_be_lazy} should be deferred in HotOnly"
            );
        }
        // Lifecycle graphs are never deferred.
        for lifecycle in ["init1", "restore16", "snapshot8", "resume16"] {
            assert_eq!(sel.is_deferred(lifecycle), None);
        }

        // Disabling eager prefill pin defers all 20 prefill/vision graphs.
        let no_p3 = select_deferred_graphs(&specs, &excluded, true, false, LazySpecPolicy::Disabled);
        assert!(no_p3.prefill.contains("prefill18432"));
        assert!(no_p3.prefill.contains("terminal_prefill18432"));
        assert_eq!(no_p3.prefill.len(), 20);
        assert!(no_p3.speculative.is_empty());

        // MaxEagerBatch(4) keeps all B<=4 spec graphs eager (26 graphs) and defers B>4 (45 graphs).
        let max_b4 =
            select_deferred_graphs(&specs, &excluded, true, true, LazySpecPolicy::MaxEagerBatch(4));
        assert_eq!(max_b4.speculative.len(), 45);
        assert!(!max_b4.speculative.contains("packed-speculative4x6-drafts5-tokens24"));
        assert!(max_b4.speculative.contains("packed-speculative6x6-drafts5-tokens36"));

        // Master disable turns off all deferral.
        let disabled = select_deferred_graphs(&specs, &excluded, false, true, LazySpecPolicy::All);
        assert!(disabled.prefill.is_empty());
        assert!(disabled.speculative.is_empty());
    }

    #[test]
    fn ds41_budget64_hot_only_anchors_b16_m55_and_b12_m25_with_zero_extra_vram() {
        // Production DS41 budget-64 package (68 speculative graphs: drops B=12 P=72 and B=16 P=78/96).
        let raw: Vec<_> = ds41_catalog_names_and_specs()
            .into_iter()
            .filter(|(name, _, _, _, _, _)| {
                !matches!(
                    name.as_str(),
                    "packed-speculative12x6-drafts5-tokens72"
                        | "packed-speculative16x6-drafts5-tokens78"
                        | "packed-speculative16x6-drafts5-tokens96"
                )
            })
            .collect();
        let specs: Vec<LazyGraphSpec<'_>> = raw
            .iter()
            .map(|(name, kind, b, w, p, d)| LazyGraphSpec {
                name: name.as_str(),
                kind,
                batch_capacity: *b,
                token_capacity: *w,
                packed_token_capacity: *p,
                draft_tokens: *d,
            })
            .collect();
        let sel = select_deferred_graphs(&specs, &HashSet::new(), true, true, LazySpecPolicy::HotOnly);
        // Exact 54 deferred / 14 eager (0 B extra VRAM vs live ds41-wave30.6).
        assert_eq!(sel.speculative.len(), 54);
        for must_be_eager in [
            "speculative1x1",
            "packed-speculative1x6-drafts5-tokens6",
            "packed-speculative2x6-drafts5-tokens12",
            "packed-speculative4x6-drafts5-tokens24",
            "packed-speculative6x6-drafts5-tokens22",
            "packed-speculative6x6-drafts5-tokens36",
            "packed-speculative8x6-drafts5-tokens26",
            "packed-speculative8x6-drafts5-tokens47",
            "packed-speculative12x6-drafts5-tokens25",
            "packed-speculative12x6-drafts5-tokens38",
            "packed-speculative12x6-drafts5-tokens62",
            "packed-speculative16x6-drafts5-tokens41",
            "packed-speculative16x6-drafts5-tokens55",
            "packed-speculative16x6-drafts5-tokens64",
        ] {
            assert!(
                !sel.speculative.contains(must_be_eager),
                "{must_be_eager} must remain eager on budget-64 DS41"
            );
        }
        // Reserve stays identical (24 slots capped at 4 MiB/slot) with 54 deferred spec graphs.
        let reserve_before = lazy_spec_reserve_bytes_with_cap(&[650; 54], DEFAULT_LAZY_SPEC_CACHE_SLOTS, DEFAULT_LAZY_SPEC_SLOT_CAP_MIB);
        let reserve_after = lazy_spec_reserve_bytes_with_cap(&vec![650; sel.speculative.len()], DEFAULT_LAZY_SPEC_CACHE_SLOTS, DEFAULT_LAZY_SPEC_SLOT_CAP_MIB);
        assert_eq!(reserve_after, reserve_before);
    }

    #[test]
    fn p3_only_pins_largest_terminal_prefill_on_multi_terminal_catalogs() {
        let specs = [
            LazyGraphSpec {
                name: "terminal_prefill512",
                kind: "terminal_prefill",
                batch_capacity: 1,
                token_capacity: 512,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "terminal_prefill4096",
                kind: "terminal_prefill",
                batch_capacity: 1,
                token_capacity: 4096,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "terminal_prefill18432",
                kind: "terminal_prefill",
                batch_capacity: 1,
                token_capacity: 18432,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
        ];
        let sel = select_deferred_graphs(&specs, &HashSet::new(), true, true, LazySpecPolicy::HotOnly);
        assert!(!sel.prefill.contains("terminal_prefill18432"));
        assert!(sel.prefill.contains("terminal_prefill512"));
        assert!(sel.prefill.contains("terminal_prefill4096"));
    }

    #[test]
    fn eager_prefill_pin_prefers_base_prefill_over_context_variant_and_terminal_prefill() {
        let specs = [
            LazyGraphSpec {
                name: "prefill18432",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 18432,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill18432-split-ctx32768",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 18432,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "terminal_prefill18432",
                kind: "terminal_prefill",
                batch_capacity: 1,
                token_capacity: 18432,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
        ];
        let sel = select_deferred_graphs(&specs, &HashSet::new(), true, true, LazySpecPolicy::HotOnly);
        assert!(!sel.prefill.contains("prefill18432"));
        assert!(sel.prefill.contains("prefill18432-split-ctx32768"));
        assert!(sel.prefill.contains("terminal_prefill18432"));

        // Wave 32 W32-4D: FLARE_PREUPLOAD_PREFILL_GRAPHS=1 eagerly pre-uploads prefill context variants.
        assert!(parse_preupload_prefill_graphs(None));
        assert!(parse_preupload_prefill_graphs(Some("1")));
        assert!(!parse_preupload_prefill_graphs(Some("0")));
        let preuploaded = select_deferred_graphs_with_variants(
            &specs,
            &HashSet::new(),
            true,
            true,
            LazySpecPolicy::HotOnly,
            true,
        );
        assert!(!preuploaded.prefill.contains("prefill18432"));
        assert!(!preuploaded.prefill.contains("prefill18432-split-ctx32768"));
        assert!(preuploaded.prefill.contains("terminal_prefill18432"));
    }

    #[test]
    fn eager_pin_keeps_tiny_base_prefill_up_to_64_and_defers_variants_and_scored() {
        let specs = [
            LazyGraphSpec {
                name: "prefill16",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 16,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill32",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 32,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill64",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 64,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill128",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 128,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill256",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 256,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill18432",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 18432,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill32-split-ctx32768",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 32,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill128-split-ctx32768",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 128,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "scored_prefill32",
                kind: "scored_prefill",
                batch_capacity: 1,
                token_capacity: 32,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "scored_prefill128",
                kind: "scored_prefill",
                batch_capacity: 1,
                token_capacity: 128,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "terminal_prefill128",
                kind: "terminal_prefill",
                batch_capacity: 1,
                token_capacity: 128,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
        ];

        let sel = select_deferred_graphs(&specs, &HashSet::new(), true, true, LazySpecPolicy::HotOnly);
        for eager in ["prefill16", "prefill32", "prefill64", "prefill18432"] {
            assert!(!sel.prefill.contains(eager), "{eager} must stay pinned eager");
        }
        for deferred in [
            "prefill128",
            "prefill256",
            "prefill32-split-ctx32768",
            "prefill128-split-ctx32768",
            "scored_prefill32",
            "scored_prefill128",
            "terminal_prefill128",
        ] {
            assert!(sel.prefill.contains(deferred), "{deferred} must remain deferred");
        }

        // Disabling `eager_terminal_prefill` defers every prefill graph including tiny buckets.
        let all_lazy =
            select_deferred_graphs(&specs, &HashSet::new(), true, false, LazySpecPolicy::HotOnly);
        assert_eq!(all_lazy.prefill.len(), specs.len());
    }

    #[test]
    fn small_spec_catalog_stays_eager_under_hot_only() {
        let specs: Vec<LazyGraphSpec<'_>> = [
            ("speculative1x1", 1, 1, 1, 0),
            ("speculative1x6", 1, 6, 6, 5),
            ("speculative4x6", 4, 6, 24, 5),
            ("speculative8x6", 8, 6, 48, 5),
        ]
        .into_iter()
        .map(|(name, b, w, p, d)| LazyGraphSpec {
            name,
            kind: "speculative",
            batch_capacity: b,
            token_capacity: w,
            packed_token_capacity: p,
            draft_tokens: d,
        })
        .collect();
        let sel = select_deferred_graphs(&specs, &HashSet::new(), true, true, LazySpecPolicy::HotOnly);
        assert!(sel.speculative.is_empty());
    }

    #[test]
    fn reserve_bytes_formulas_match_v3_and_v1_tightened_sm120_caps() {
        assert_eq!(lazy_graph_reserve_bytes(&[], 4), 0);
        assert_eq!(lazy_graph_reserve_bytes(&[3000, 3000], 0), 0);
        assert_eq!(lazy_spec_reserve_bytes_with_cap(&[], 8, 4), 0);

        // Small model with 2 prefill graphs of 512 nodes each:
        // 1024 * 2560 (2.5 MiB) + 2 * 1 MiB + 6 MiB = 10.5 MiB (< 26 MiB cap).
        let small = lazy_graph_reserve_bytes(&[512, 512], 4);
        assert_eq!(small, (10 << 20) + (512 << 10));

        // DS41-scale prefill graphs cap at 9 MiB/slot (27 MiB for 3 slots, 144 MiB for 16 slots).
        let huge3 = lazy_graph_reserve_bytes(&[100_000; 8], 3);
        assert_eq!(huge3, 27 << 20);
        let huge16 = lazy_graph_reserve_bytes(&[100_000; 20], DEFAULT_LAZY_PREFILL_CACHE_SLOTS);
        assert_eq!(huge16, 144 << 20);
        // When fewer deferred graphs exist than cache slots, reserve caps at actual graph count:
        let huge12 = lazy_graph_reserve_bytes(&[100_000; 12], DEFAULT_LAZY_PREFILL_CACHE_SLOTS);
        assert_eq!(huge12, 108 << 20);
        // Custom override (e.g. legacy 22 MiB/slot) honored cleanly.
        assert_eq!(lazy_graph_reserve_bytes_with_cap(&[100_000; 8], 3, 22), 66 << 20);

        // DS41-scale speculative cache (24 slots default, 4 MiB/slot cap -> 96 MiB ceiling):
        let spec24 = lazy_spec_reserve_bytes_with_cap(&[1800; 63], DEFAULT_LAZY_SPEC_CACHE_SLOTS, DEFAULT_LAZY_SPEC_SLOT_CAP_MIB);
        assert_eq!(spec24, 96 << 20);
        // DS41 ~650-node spec graphs (24 slots ~83 MiB) + 16x9 MiB prefill (144 MiB) -> ~227 MiB:
        let spec24_ds41 = lazy_spec_reserve_bytes_with_cap(&[650; 63], DEFAULT_LAZY_SPEC_CACHE_SLOTS, DEFAULT_LAZY_SPEC_SLOT_CAP_MIB);
        assert_eq!(
            spec24_ds41,
            24 * 650 * 3072 + 24 * (1280 << 10) + (8 << 20)
        );
        let ds41_total_mib = (huge16 + spec24_ds41).div_ceil(1 << 20);
        assert!(
            (223..=233).contains(&ds41_total_mib),
            "expected Wave 32.3 DS41 default reserve in 223..=233 MiB, got {ds41_total_mib} MiB"
        );
        let spec10_compact = lazy_spec_reserve_bytes_with_cap(&[650; 28], COMPACT_LAZY_SPEC_CACHE_SLOTS, DEFAULT_LAZY_SPEC_SLOT_CAP_MIB);
        let ds41_compact_mib = (huge16 + spec10_compact).div_ceil(1 << 20);
        assert!(
            (180..=188).contains(&ds41_compact_mib),
            "expected Wave 30.6 compact DS41 reserve in 180..=188 MiB, got {ds41_compact_mib} MiB"
        );
        // Small speculative graphs stay proportional below cap:
        let spec_small = lazy_spec_reserve_bytes_with_cap(&[512; 3], 24, 4);
        assert_eq!(spec_small, (3 * 512 * 3072 + 3 * (1280 << 10) + (8 << 20)).min(3 * (4 << 20)));
    }

    #[test]
    fn lru_cache_hits_update_recency_without_reinstantiating() {
        let mut cache = LazyGraphCache::new(3);
        let mut next_handle = 100usize;
        let mut inst_count = 0usize;
        let mut sync_count = 0usize;
        let mut destroyed = Vec::new();

        for (graph, fence) in [(0, 1), (1, 2), (2, 3)] {
            let h = cache
                .resolve::<(), _, _, _>(
                    graph,
                    Fence(fence),
                    Fence(fence.saturating_sub(2)),
                    || {
                        inst_count += 1;
                        let h = next_handle;
                        next_handle += 1;
                        Ok(h)
                    },
                    || {
                        sync_count += 1;
                        Ok(())
                    },
                    |h| {
                        destroyed.push(h);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(h, 100 + graph);
        }
        assert_eq!(inst_count, 3);
        assert_eq!(cache.len(), 3);

        // Re-touch graph 0 at fence 4 so graph 1 becomes the LRU victim.
        let h0 = cache
            .resolve::<(), _, _, _>(
                0,
                Fence(4),
                Fence(2),
                || panic!("hit must not re-instantiate"),
                || panic!("hit must not sync"),
                |_| panic!("hit must not evict"),
            )
            .unwrap();
        assert_eq!(h0, 100);

        // Now miss on graph 3 at fence 5 (completed = 3): graph 1 (last_fence = 2 <= 3) evicts!
        let h3 = cache
            .resolve::<(), _, _, _>(
                3,
                Fence(5),
                Fence(3),
                || {
                    inst_count += 1;
                    let h = next_handle;
                    next_handle += 1;
                    Ok(h)
                },
                || {
                    sync_count += 1;
                    Ok(())
                },
                |h| {
                    destroyed.push(h);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(h3, 103);
        assert_eq!(inst_count, 4);
        assert_eq!(sync_count, 0);
        assert_eq!(destroyed, vec![101]);
    }

    #[test]
    fn lru_cache_evicts_before_instantiating_to_bound_peak_vram() {
        use std::cell::{Cell, RefCell};

        let mut cache = LazyGraphCache::new(3);
        let events: RefCell<Vec<&'static str>> = RefCell::new(Vec::new());
        let live = Cell::new(0usize);
        let peak_live = Cell::new(0usize);

        for (step, graph) in [10, 11, 12, 13, 14].into_iter().enumerate() {
            let fence = (step + 1) as u64;
            let completed = fence.saturating_sub(2);
            cache
                .resolve::<(), _, _, _>(
                    graph,
                    Fence(fence),
                    Fence(completed),
                    || {
                        events.borrow_mut().push("instantiate");
                        let next = live.get() + 1;
                        live.set(next);
                        peak_live.set(peak_live.get().max(next));
                        Ok(graph + 1000)
                    },
                    || {
                        events.borrow_mut().push("sync");
                        Ok(())
                    },
                    |_| {
                        events.borrow_mut().push("destroy");
                        live.set(live.get() - 1);
                        Ok(())
                    },
                )
                .unwrap();
        }
        assert_eq!(peak_live.get(), 3, "peak live executables must never exceed max_slots");
        assert_eq!(
            events.into_inner(),
            vec![
                "instantiate",
                "instantiate",
                "instantiate",
                "destroy",
                "instantiate",
                "destroy",
                "instantiate",
            ]
        );
    }

    #[test]
    fn lru_cache_syncs_defensively_when_all_entries_exceed_completed_fence() {
        use std::cell::Cell;

        let mut cache = LazyGraphCache::new(3);
        for (graph, fence) in [(0, 10), (1, 11), (2, 12)] {
            cache
                .resolve::<(), _, _, _>(graph, Fence(fence), Fence(0), || Ok(graph + 1), || Ok(()), |_| Ok(()))
                .unwrap();
        }
        let synced = Cell::new(false);
        let mut destroyed = Vec::new();
        cache
            .resolve::<(), _, _, _>(
                3,
                Fence(13),
                Fence(5), // artificially lags behind oldest entry (10)
                || Ok(4),
                || {
                    synced.set(true);
                    Ok(())
                },
                |h| {
                    assert!(synced.get(), "sync_stream must precede destroying an uncompleted victim");
                    destroyed.push(h);
                    Ok(())
                },
            )
            .unwrap();
        assert!(synced.get());
        assert_eq!(destroyed, vec![1]);
    }

    #[test]
    fn lru_cache_eviction_is_lockstep_deterministic_across_tp_ranks_with_skewed_completions() {
        let mut rank0 = LazyGraphCache::new(4);
        let mut rank1 = LazyGraphCache::new(4);
        let mut rank2 = LazyGraphCache::new(4);
        let mut evicted = [Vec::new(), Vec::new(), Vec::new()];
        let sequence = [0, 1, 2, 3, 1, 4, 2, 5, 0, 6, 3, 7, 1, 4];
        for (idx, &graph) in sequence.iter().enumerate() {
            let fence = Fence((idx + 1) as u64);
            // Simulate realistic cross-rank completion skew within the 2-frame window:
            // rank0 has already completed F-1, rank1 is at F-2, rank2 is at F-2.
            let completions = [
                Fence(fence.0.saturating_sub(1)),
                Fence(fence.0.saturating_sub(2)),
                Fence(fence.0.saturating_sub(2)),
            ];
            for (rank_id, (cache, completed)) in [&mut rank0, &mut rank1, &mut rank2]
                .into_iter()
                .zip(completions)
                .enumerate()
            {
                let mut syncs = 0;
                cache
                    .resolve::<(), _, _, _>(
                        graph,
                        fence,
                        completed,
                        || Ok(graph),
                        || {
                            syncs += 1;
                            Ok(())
                        },
                        |h| {
                            evicted[rank_id].push(h);
                            Ok(())
                        },
                    )
                    .unwrap();
                assert_eq!(syncs, 0, "2-frame pipelining with >=3 slots must never stall");
            }
        }
        assert_eq!(evicted[0], evicted[1]);
        assert_eq!(evicted[1], evicted[2]);
        assert!(!evicted[0].is_empty());
    }

    #[test]
    fn lru_cache_clear_destroys_every_live_executable_and_failed_instantiate_does_not_leak() {
        let mut cache = LazyGraphCache::new(3);
        for (graph, fence) in [(0, 1), (1, 2), (2, 3)] {
            cache
                .resolve::<&'static str, _, _, _>(
                    graph,
                    Fence(fence),
                    Fence(0),
                    || Ok(graph + 50),
                    || Ok(()),
                    |_| Ok(()),
                )
                .unwrap();
        }
        let mut destroyed = Vec::new();
        let err = cache
            .resolve::<&'static str, _, _, _>(
                3,
                Fence(4),
                Fence(2),
                || Err("oom"),
                || Ok(()),
                |h| {
                    destroyed.push(h);
                    Ok(())
                },
            )
            .unwrap_err();
        assert_eq!(err, "oom");
        assert_eq!(destroyed, vec![50]);
        assert_eq!(cache.len(), 2);

        cache.clear(|h| destroyed.push(h));
        assert_eq!(cache.len(), 0);
        // swap_remove(0) moved 52 into slot 0 -> entries = [52, 51]; drain().rev() destroys 51 then 52.
        assert_eq!(destroyed, vec![50, 51, 52]);
    }

    #[test]
    fn lfu_protected_eviction_keeps_hot_shapes_across_cold_scans_and_ages_on_regime_shift() {
        let mut cache = LazyGraphCache::new(4);
        let mut fence = 1u64;
        let mut destroyed = Vec::new();
        let mut next =
            |cache: &mut LazyGraphCache<usize>, destroyed: &mut Vec<usize>, graph: usize| {
                let f = Fence(fence);
                let c = Fence(fence.saturating_sub(2));
                fence += 1;
                cache
                    .resolve::<(), _, _, _>(
                        graph,
                        f,
                        c,
                        || Ok(graph + 100),
                        || panic!("4-slot cache with 2-frame window must never sync"),
                        |h| {
                            destroyed.push(h);
                            Ok(())
                        },
                    )
                    .unwrap()
            };

        // Warm hot shape 10 (e.g. prefill18432 or spec (80,36)) with 5 hits, plus one cold shape 11.
        for _ in 0..5 {
            next(&mut cache, &mut destroyed, 10);
        }
        next(&mut cache, &mut destroyed, 11);
        next(&mut cache, &mut destroyed, 12);
        next(&mut cache, &mut destroyed, 13);
        // Cache now holds {10 (hits=5, old), 11 (hits=1), 12 (hits=1), 13 (hits=1)}.
        // 12 and 13 are the 2 most recently used (protected); between 10 (hits=5) and 11 (hits=1),
        // LFU must evict cold shape 11 — NOT hot shape 10!
        next(&mut cache, &mut destroyed, 14);
        assert_eq!(destroyed, vec![111]);
        // Re-hitting 10 is still a cache hit!
        let before_destroyed = destroyed.len();
        assert_eq!(next(&mut cache, &mut destroyed, 10), 110);
        assert_eq!(destroyed.len(), before_destroyed);

        // Now simulate a complete workload shift (new working set 20..30 never touching 10 again):
        // aging must eventually evict 10 rather than pinning it forever.
        for g in 20..32 {
            next(&mut cache, &mut destroyed, g);
        }
        assert!(
            destroyed.contains(&110),
            "aged LFU must eventually evict stale shape 10 after workload shift: {destroyed:?}"
        );
    }

    #[test]
    fn resolve_deferred_avoids_blocking_instantiate_and_recovers_on_tight_vram_oom() {
        use std::cell::Cell;

        let mut cache = LazyGraphCache::new(3);
        for (graph, fence) in [(0, 1), (1, 2), (2, 3)] {
            let (h, evicted) = cache
                .resolve_deferred::<&'static str, _, _, _, _>(
                    graph,
                    Fence(fence),
                    Fence(0),
                    || Ok(graph + 10),
                    || Ok(()),
                    || {},
                    |_| Ok(()),
                )
                .unwrap();
            assert_eq!(h, graph + 10);
            assert_eq!(evicted, None);
        }

        // Fast path: instantiate succeeds without destroying victim first; victim is returned
        // for post-launch deferred destruction.
        let flushed = Cell::new(false);
        let sync_destroyed = Cell::new(false);
        let (h3, evicted) = cache
            .resolve_deferred::<&'static str, _, _, _, _>(
                3,
                Fence(4),
                Fence(2),
                || Ok(13),
                || panic!("completed victim must not sync"),
                || flushed.set(true),
                |_| {
                    sync_destroyed.set(true);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(h3, 13);
        assert_eq!(evicted, Some(10));
        assert!(!flushed.get());
        assert!(!sync_destroyed.get());

        // Tight-VRAM fallback: first instantiate fails with OOM -> flushes deferred reaper,
        // synchronously destroys the evicted victim (11), and retries instantiate successfully.
        let attempts = Cell::new(0usize);
        let mut sync_victims = Vec::new();
        let (h4, evicted2) = cache
            .resolve_deferred::<&'static str, _, _, _, _>(
                4,
                Fence(5),
                Fence(3),
                || {
                    let n = attempts.get();
                    attempts.set(n + 1);
                    if n == 0 { Err("oom") } else { Ok(14) }
                },
                || Ok(()),
                || flushed.set(true),
                |v| {
                    sync_victims.push(v);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(attempts.get(), 2);
        assert!(flushed.get());
        assert_eq!(sync_victims, vec![11]);
        assert_eq!(h4, 14);
        assert_eq!(evicted2, None);
    }

    #[test]
    fn deferred_destroyer_reaps_off_critical_path_bounds_inflight_and_joins_on_shutdown() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let reaped = Arc::new(Mutex::new(Vec::new()));

        let active_w = active.clone();
        let max_active_w = max_active.clone();
        let reaped_w = reaped.clone();
        let mut destroyer = DeferredDestroyer::<usize, &'static str>::spawn(
            "test-graph-reap".into(),
            move |h| {
                let now = active_w.fetch_add(1, Ordering::AcqRel) + 1;
                max_active_w.fetch_max(now, Ordering::AcqRel);
                thread::sleep(Duration::from_millis(2));
                reaped_w.lock().unwrap().push(h);
                active_w.fetch_sub(1, Ordering::AcqRel);
                Ok(())
            },
        )
        .unwrap();

        for h in 1..=6 {
            destroyer.retire(h).unwrap();
        }
        destroyer.shutdown().unwrap();
        assert_eq!(*reaped.lock().unwrap(), vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(max_active.load(Ordering::Acquire), 1);
    }

    #[test]
    fn parse_lazy_prewarm_prefill_defaults_on_and_disables_cleanly() {
        assert!(parse_lazy_prewarm_prefill(None));
        assert!(parse_lazy_prewarm_prefill(Some("")));
        assert!(parse_lazy_prewarm_prefill(Some("1")));
        assert!(parse_lazy_prewarm_prefill(Some("true")));
        assert!(!parse_lazy_prewarm_prefill(Some("0")));
        assert!(!parse_lazy_prewarm_prefill(Some("false")));
        assert!(!parse_lazy_prewarm_prefill(Some("OFF")));
        assert!(!parse_lazy_prewarm_prefill(Some("no")));
    }

    #[test]
    fn prewarm_requires_free_slot_never_destroys_inflight_and_idle_evict_opens_slot() {
        assert_eq!(DEFAULT_LAZY_PREFILL_CACHE_SLOTS, 16);
        assert_eq!(DEFAULT_LAZY_SPEC_CACHE_SLOTS, 24);
        assert_eq!(COMPACT_LAZY_SPEC_CACHE_SLOTS, 10);
        let mut cache = LazyGraphCache::<usize>::new(4);
        let mut created = Vec::new();
        let mut destroyed = Vec::new();

        // Populate all 4 slots at fences 1..=4 -> cache is now full.
        for (idx, fence) in [(10, Fence(1)), (11, Fence(2)), (12, Fence(3)), (13, Fence(4))] {
            cache
                .resolve::<&str, _, _, _>(
                    idx,
                    fence,
                    Fence(fence.0.saturating_sub(2)),
                    || {
                        created.push(idx);
                        Ok(idx * 10)
                    },
                    || Ok(()),
                    |h| {
                        destroyed.push(h);
                        Ok(())
                    },
                )
                .unwrap();
        }
        assert_eq!(cache.len(), 4);
        assert!(cache.needs_idle_evict());

        // A FULL cache must NOT prewarm in-flight so `cuGraphExecDestroy` is never called
        // while a GPU graph is running!
        assert!(!cache.can_prewarm(14));
        let skipped = cache
            .prewarm::<&str, _>(14, || {
                created.push(14);
                Ok(140)
            })
            .unwrap();
        assert!(!skipped);
        assert!(destroyed.is_empty());

        // While idle (outstanding == 0), proactive idle eviction frees 1 slot (4 -> 3)
        // by evicting LRU victim (idx 10 -> handle 100) while keeping 11, 12, 13 warm.
        assert!(cache.evict_one_idle::<&str, _>(|h| {
            destroyed.push(h);
            Ok(())
        }).unwrap());
        assert_eq!(cache.len(), 3);
        assert_eq!(destroyed, vec![100]);
        assert!(!cache.needs_idle_evict());
        // Calling idle eviction again when a free slot already exists is a no-op.
        assert!(!cache.evict_one_idle::<&str, _>(|_| panic!("must not evict below max_slots - 1")).unwrap());

        // Now a free slot exists -> in-flight prewarm instantiates idx 14 with ZERO destroy calls!
        assert!(cache.can_prewarm(14));
        let warmed = cache
            .prewarm::<&str, _>(14, || {
                created.push(14);
                Ok(140)
            })
            .unwrap();
        assert!(warmed);
        assert_eq!(cache.len(), 4);
        assert!(cache.contains(14));
        assert!(cache.contains(12));
        assert!(cache.contains(13));
        assert!(cache.needs_idle_evict());

        // Re-prewarming an already-warm graph is a no-op.
        assert!(!cache.can_prewarm(14));

        // Subsequent resolve at Fence(5) is a warm hit (zero extra instantiate calls!).
        let before = created.len();
        let handle = cache
            .resolve::<&str, _, _, _>(
                14,
                Fence(5),
                Fence(3),
                || {
                    created.push(999);
                    Ok(999)
                },
                || Ok(()),
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(handle, 140);
        assert_eq!(created.len(), before);
    }

    #[test]
    fn deferred_destroyer_catches_unwind_and_destroys_sync_after_shutdown_and_clamps_slots() {
        use std::sync::atomic::{AtomicBool, Ordering};

        // Wave 31 FC-M3: Release-safe max_slots floor enforces >= MIN_LAZY_PREFILL_CACHE_SLOTS (3).
        let tiny_cache = LazyGraphCache::<usize>::new(1);
        assert_eq!(tiny_cache.max_slots, MIN_LAZY_PREFILL_CACHE_SLOTS);
        assert!(tiny_cache.max_slots >= 3);

        // Retire after shutdown destroys synchronously instead of leaking the handle.
        let destroyed = Arc::new(Mutex::new(Vec::new()));
        let destroyed_w = destroyed.clone();
        let mut destroyer = DeferredDestroyer::<usize, &'static str>::spawn(
            "test-sync-fallback".into(),
            move |h| {
                destroyed_w.lock().unwrap().push(h);
                Ok(())
            },
        )
        .unwrap();
        destroyer.retire(10).unwrap();
        destroyer.shutdown().unwrap();
        destroyer.retire(20).unwrap();
        assert_eq!(*destroyed.lock().unwrap(), vec![10, 20]);

        // Panicking destroy inside background reaper is caught via `catch_unwind` without
        // deadlocking `flush()` or `shutdown()`, and subsequent `retire()` runs synchronously.
        let should_panic = Arc::new(AtomicBool::new(true));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let panic_w = should_panic.clone();
        let seen_w = seen.clone();
        let mut panicking = DeferredDestroyer::<usize, &'static str>::spawn(
            "test-panic-reap".into(),
            move |h| {
                if panic_w.swap(false, Ordering::AcqRel) {
                    panic!("simulated cuGraphExecDestroy panic");
                }
                seen_w.lock().unwrap().push(h);
                Ok(())
            },
        )
        .unwrap();
        panicking.retire(1).unwrap();
        panicking.flush();
        // After reaper panicked and exited, retiring handle 2 executes synchronously.
        panicking.retire(2).unwrap();
        panicking.shutdown().unwrap();
        assert_eq!(*seen.lock().unwrap(), vec![2]);
    }

    #[test]
    fn packed_prefill_graphs_are_never_pinned_eager_even_when_width_is_tiny() {
        let specs = [
            LazyGraphSpec {
                name: "prefill64",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 64,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill4096",
                kind: "prefill",
                batch_capacity: 1,
                token_capacity: 4096,
                packed_token_capacity: 0,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "prefill_packed_b8_w64_p512",
                kind: "prefill",
                batch_capacity: 8,
                token_capacity: 64,
                packed_token_capacity: 512,
                draft_tokens: 0,
            },
            LazyGraphSpec {
                name: "terminal_prefill_packed_b8_w128_p1024",
                kind: "terminal_prefill",
                batch_capacity: 8,
                token_capacity: 128,
                packed_token_capacity: 1024,
                draft_tokens: 0,
            },
        ];
        let selection = select_deferred_graphs(
            &specs,
            &HashSet::new(),
            true,
            true,
            LazySpecPolicy::HotOnly,
        );
        // Solo tiny `prefill64` and largest solo `prefill4096` remain pinned eager.
        assert!(!selection.prefill.contains("prefill64"));
        assert!(!selection.prefill.contains("prefill4096"));
        // Packed `B >= 2` graphs must ALWAYS be deferred into `selection.prefill`, never pinned eager.
        assert!(selection.prefill.contains("prefill_packed_b8_w64_p512"));
        assert!(selection
            .prefill
            .contains("terminal_prefill_packed_b8_w128_p1024"));
    }

    #[test]
    fn smart_evict_protects_warm_high_batch_from_tail_drain_and_ages_on_regime_shift() {
        assert!(parse_lazy_spec_smart_evict(None));
        assert!(parse_lazy_spec_smart_evict(Some("1")));
        assert!(!parse_lazy_spec_smart_evict(Some("0")));
        assert!(!parse_lazy_spec_smart_evict(Some("off")));
        assert_eq!(spec_evict_priority_for_batch(16), 2);
        assert_eq!(spec_evict_priority_for_batch(8), 2);
        assert_eq!(spec_evict_priority_for_batch(6), 1);
        assert_eq!(spec_evict_priority_for_batch(4), 1);
        assert_eq!(spec_evict_priority_for_batch(2), 0);
        assert_eq!(spec_evict_priority_for_batch(1), 0);

        let mut cache = LazyGraphCache::<usize>::with_smart_evict(5, true);
        let mut destroyed = Vec::new();
        let resolve_one =
            |cache: &mut LazyGraphCache<usize>, destroyed: &mut Vec<usize>, idx: usize, fence: u64, batch: usize| {
                let prio = spec_evict_priority_for_batch(batch);
                cache
                    .resolve_with_priority::<&str, _, _, _>(
                        idx,
                        Fence(fence),
                        Fence(fence.saturating_sub(2)),
                        prio,
                        || Ok(idx * 100),
                        || Ok(()),
                        |h| {
                            destroyed.push(h);
                            Ok(())
                        },
                    )
                    .unwrap()
            };

        // Populate 2 warm B=16 working-set graphs (indices 10, 11) + 3 tail-drain B=1/2 graphs (1, 2, 3).
        resolve_one(&mut cache, &mut destroyed, 10, 1, 16);
        resolve_one(&mut cache, &mut destroyed, 11, 2, 16);
        resolve_one(&mut cache, &mut destroyed, 10, 3, 16); // hits=2, prio=2 -> eff=6
        resolve_one(&mut cache, &mut destroyed, 11, 4, 16); // hits=2, prio=2 -> eff=6
        resolve_one(&mut cache, &mut destroyed, 1, 5, 1); // hits=1, prio=0 -> eff=1
        resolve_one(&mut cache, &mut destroyed, 2, 6, 2); // hits=1, prio=0 -> eff=1
        resolve_one(&mut cache, &mut destroyed, 3, 7, 1); // hits=1, prio=0 -> eff=1

        // One-shot tail-drain arrival (graph 4, B=1) must evict low-batch graph 1, NOT warm B=16 graphs 10/11!
        resolve_one(&mut cache, &mut destroyed, 4, 8, 1);
        assert_eq!(destroyed, vec![100]);
        assert!(cache.contains(10));
        assert!(cache.contains(11));

        // Another one-shot tail-drain arrival (graph 5, B=2) evicts low-batch graph 2, keeping 10 & 11 resident!
        resolve_one(&mut cache, &mut destroyed, 5, 9, 2);
        assert_eq!(destroyed, vec![100, 200]);
        assert!(cache.contains(10));
        assert!(cache.contains(11));

        // Sustained regime shift to B=1/2 graphs (6, 7, 8, 9, ...) ages 10 & 11 down to hits==0
        // so they eventually evict cleanly without starving low-batch workloads.
        for step in 0..8u64 {
            resolve_one(&mut cache, &mut destroyed, 20 + step as usize, 10 + step, 1);
        }
        assert!(
            !cache.contains(10) || !cache.contains(11),
            "stale high-batch entries must age out on sustained low-batch regime shift"
        );
    }

    #[test]
    fn wave32_3_1_prepare_for_launch_pre_commit_hit_evict_cancel_and_oom_safe() {
        let mut cache = LazyGraphCache::<usize>::with_smart_evict(3, true);
        let mut destroyed = Vec::new();
        let mut flushed = 0usize;

        for (idx, fence, h) in [(10usize, 1u64, 100usize), (11, 2, 110), (12, 3, 120)] {
            cache
                .resolve_with_priority::<&str, _, _, _>(
                    idx,
                    Fence(fence),
                    Fence(1),
                    1,
                    || Ok(h),
                    || Ok(()),
                    |d| {
                        destroyed.push(d);
                        Ok(())
                    },
                )
                .unwrap();
        }

        let mut inst_calls = 0usize;
        assert!(!cache
            .prepare_for_launch::<&str, _, _, _, _>(
                11,
                Fence(1),
                || {
                    inst_calls += 1;
                    Ok(999)
                },
                || Ok(()),
                || flushed += 1,
                |d| {
                    destroyed.push(d);
                    Ok(())
                },
            )
            .unwrap());
        assert_eq!(inst_calls, 0);
        assert_eq!(flushed, 0);

        let mut synced = false;
        assert!(cache
            .prepare_for_launch::<&str, _, _, _, _>(
                13,
                Fence(1),
                || Ok(130),
                || {
                    synced = true;
                    Ok(())
                },
                || flushed += 1,
                |d| {
                    destroyed.push(d);
                    Ok(())
                },
            )
            .unwrap());
        assert!(!synced);
        assert_eq!(flushed, 1);
        assert_eq!(destroyed, vec![100]);

        // Cancel-safe: cancelled graph 13 (last_fence=1, hits=0) never displaces in-flight 11 & 12.
        assert!(cache
            .prepare_for_launch::<&str, _, _, _, _>(
                14,
                Fence(1),
                || Ok(140),
                || {
                    synced = true;
                    Ok(())
                },
                || flushed += 1,
                |d| {
                    destroyed.push(d);
                    Ok(())
                },
            )
            .unwrap());
        assert!(!synced);
        assert_eq!(destroyed, vec![100, 130]);

        let mut post_commit_inst = false;
        let handle = cache
            .resolve_with_priority::<&str, _, _, _>(
                14,
                Fence(4),
                Fence(2),
                2,
                || {
                    post_commit_inst = true;
                    Ok(999)
                },
                || {
                    synced = true;
                    Ok(())
                },
                |d| {
                    destroyed.push(d);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(handle, 140);
        assert!(!post_commit_inst);
        assert!(!synced);

        let err = cache.prepare_for_launch::<&str, _, _, _, _>(
            15,
            Fence(2),
            || Err("CUDA_ERROR_OUT_OF_MEMORY"),
            || Ok(()),
            || flushed += 1,
            |d| {
                destroyed.push(d);
                Ok(())
            },
        );
        assert_eq!(err, Err("CUDA_ERROR_OUT_OF_MEMORY"));
        assert!(!cache.contains(15));
    }
}
