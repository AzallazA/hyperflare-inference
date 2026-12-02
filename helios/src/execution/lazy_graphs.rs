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
//! Prefill/vision and speculative deferred graphs use **separate** bounded LRU caches
//! (`lazy_graphs` and `lazy_spec_graphs`) so:
//! 1. Heavy prefill graphs (~10–12 MiB) and compact speculative graphs (~3.15 MiB) each
//!    reserve VRAM proportional to their own size (`13 MiB/slot` vs `4 MiB/slot`).
//! 2. Prefill/vision launches never evict active speculative decode shapes, and speculative
//!    acceptance fluctuations never evict hot prefill graphs.
//! 3. Both caches enforce `max_slots >= 3` while `GraphExecutor` allows at most two frames
//!    in flight (`FRAMES == 2`), guaranteeing the LRU victim always satisfies
//!    `victim.last_fence <= completed` and eviction order is 100% deterministic across TP ranks.

use std::collections::{BTreeMap, HashSet};
use std::sync::OnceLock;

use crate::cache::Fence;

/// Toggle deferred instantiation/upload for all lazy graphs (`1` default, `0` eager).
pub const LAZY_PREFILL_GRAPHS_ENV: &str = "FLARE_LAZY_PREFILL_GRAPHS";
/// Maximum concurrently uploaded lazy prefill/vision `CUgraphExec`s per rank (`3` default, `3..=64`).
pub const LAZY_PREFILL_CACHE_SLOTS_ENV: &str = "FLARE_LAZY_PREFILL_CACHE_SLOTS";
pub const DEFAULT_LAZY_PREFILL_CACHE_SLOTS: usize = 3;
pub const MIN_LAZY_PREFILL_CACHE_SLOTS: usize = 3;
pub const MAX_LAZY_PREFILL_CACHE_SLOTS: usize = 64;

/// Per-slot VRAM safety cap (MiB) for lazy prefill/vision graphs (`13` default, `4..=64`).
/// Wave 22A V3: SM120 DS41 export logs measure 10–12 MiB per prefill graph (down from 22 MiB).
pub const LAZY_PREFILL_SLOT_CAP_MIB_ENV: &str = "FLARE_LAZY_PREFILL_SLOT_CAP_MIB";
pub const DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB: u64 = 13;
pub const MIN_LAZY_PREFILL_SLOT_CAP_MIB: u64 = 4;
pub const MAX_LAZY_PREFILL_SLOT_CAP_MIB: u64 = 64;

/// Wave 22A P3: Keep the largest `terminal_prefill` graph eagerly instantiated/uploaded at
/// startup (`1` default, `0` defer) to eliminate the ~53.5 ms Chunk 7→8 cold upload stall.
pub const LAZY_EAGER_TERMINAL_PREFILL_ENV: &str = "FLARE_LAZY_EAGER_TERMINAL_PREFILL";

/// Wave 22A V1: Policy for deferring cold/wide `speculative` graphs:
/// - unset/`""`/`1`/`true`/`on`/`hot`/`hot_only` (default): keep hot anchor set eager, defer cold buckets
/// - `0`/`false`/`off`/`no`/`eager`: keep all speculative graphs eager (Wave 21.1 behavior)
/// - `all`: defer all speculative graphs into the speculative LRU cache
pub const LAZY_SPEC_GRAPHS_ENV: &str = "FLARE_LAZY_SPEC_GRAPHS";
/// Optional batch-capacity ceiling (`N >= 0`) overriding `HotOnly`: keeps speculative graphs
/// with `batch_capacity <= N` eager and defers `batch_capacity > N`.
pub const LAZY_SPEC_MAX_EAGER_BATCH_ENV: &str = "FLARE_LAZY_SPEC_MAX_EAGER_BATCH";
/// Maximum concurrently uploaded lazy speculative `CUgraphExec`s per rank (`6` default, `3..=64`).
/// Wave 22B V1 polish: 6 slots cover 3× the 2-frame pipeline depth alongside the eager hot anchor
/// set while cutting DS41 lazy spec reserve from 19→15 MiB (+4 MiB KV) and worst-case resident
/// lazy spec VRAM from ~29→~22 MiB.
pub const LAZY_SPEC_CACHE_SLOTS_ENV: &str = "FLARE_LAZY_SPEC_CACHE_SLOTS";
pub const DEFAULT_LAZY_SPEC_CACHE_SLOTS: usize = 6;
/// Per-slot VRAM safety cap (MiB) for lazy speculative graphs (`4` default, `2..=32`).
/// Measured ~3.15 MiB/graph across DS41's 71 speculative graphs (224 MiB total).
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

/// Parse `FLARE_LAZY_PREFILL_CACHE_SLOTS`: defaults to 3 and clamps to `3..=64`.
pub(crate) fn parse_lazy_prefill_cache_slots(value: Option<&str>) -> usize {
    parse_clamped_slots(value, DEFAULT_LAZY_PREFILL_CACHE_SLOTS)
}

/// Parse `FLARE_LAZY_SPEC_CACHE_SLOTS`: defaults to 6 and clamps to `3..=64`.
pub(crate) fn parse_lazy_spec_cache_slots(value: Option<&str>) -> usize {
    parse_clamped_slots(value, DEFAULT_LAZY_SPEC_CACHE_SLOTS)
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

/// Bounded per-rank LRU slot count for cached lazy speculative `CUgraphExec`s.
pub(crate) fn lazy_spec_cache_slots() -> usize {
    static SLOTS: OnceLock<usize> = OnceLock::new();
    *SLOTS.get_or_init(|| {
        let value = std::env::var(LAZY_SPEC_CACHE_SLOTS_ENV).ok();
        parse_lazy_spec_cache_slots(value.as_deref())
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
/// - **P3 (`eager_terminal_prefill`):** pins the largest-capacity `terminal_prefill` graph eager
///   at startup (eliminating the ~53.5 ms Chunk 7→8 cold upload stall without pinning all
///   smaller `terminal_prefill` buckets on catalogs that have many).
/// - **V1 (`spec_policy`):** under `HotOnly` (default), catalogs with `> 16` speculative graphs
///   keep a compact hot anchor set eager (`B=1 W=1`, the full-draft max-packed bucket for every
///   batch capacity `B`, a ~62.5% acceptance-regime bucket for batches with `>= 5` buckets, and a
///   ~75% bucket for wide batches with `>= 11` buckets — 15 of 71 graphs on DS41) while deferring
///   the remaining cold/intermediate buckets into the dedicated speculative LRU cache.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn select_deferred_graphs<'a>(
    graphs: &[LazyGraphSpec<'a>],
    excluded: &HashSet<&str>,
    lazy_enabled: bool,
    eager_terminal_prefill: bool,
    spec_policy: LazySpecPolicy,
) -> DeferredSelection<'a> {
    let mut selection = DeferredSelection::default();
    if !lazy_enabled {
        return selection;
    }

    let pinned_terminal = if eager_terminal_prefill {
        graphs
            .iter()
            .filter(|g| g.kind == "terminal_prefill" && !excluded.contains(g.name))
            .max_by(|a, b| {
                a.token_capacity
                    .cmp(&b.token_capacity)
                    .then_with(|| a.name.cmp(b.name))
            })
            .map(|g| g.name)
    } else {
        None
    };

    for g in graphs {
        if excluded.contains(g.name) {
            continue;
        }
        if is_lazy_graph_kind(g.kind) && Some(g.name) != pinned_terminal {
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
                if len >= 5 {
                    hot.insert(top_draft[(len * 5) / 8].name);
                }
                if len >= 11 {
                    hot.insert(top_draft[(len * 3) / 4].name);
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
/// prefill/vision executables (`DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB = 13 MiB/slot`).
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
    // Measured ~10–12 MiB per DS41 SM120 prefill graph (~2.0–2.3 KiB/node): budget 2.5 KiB/node
    // + 1 MiB fixed exec overhead per active cache slot + 6 MiB cushion, capped at
    // `slot_cap_mib` MiB/slot (default 13 MiB/slot -> 39 MiB for 3 slots, down from 66 MiB).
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
/// speculative executables (`DEFAULT_LAZY_SPEC_SLOT_CAP_MIB = 4 MiB/slot`).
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
    // Measured ~3.15 MiB average per DS41 SM120 speculative graph (224 MiB / 71 graphs):
    // budget 2.25 KiB/node + 512 KiB per slot + 4 MiB cushion, capped at `slot_cap_mib`
    // MiB/slot (default 4 MiB/slot -> 32 MiB for 8 slots vs ~25.2 MiB actual).
    let estimate = top_nodes
        .saturating_mul(2304)
        .saturating_add((active_slots as u64).saturating_mul(512 << 10))
        .saturating_add(4 << 20);
    let cap = (active_slots as u64)
        .saturating_mul(slot_cap_mib << 20)
        .min(256 << 20);
    estimate.min(cap)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CacheEntry<H> {
    graph_index: usize,
    handle: H,
    last_fence: Fence,
}

/// Single-threaded bounded LRU cache of instantiated lazy `CUgraphExec`s owned by `GraphExecutor`.
pub(crate) struct LazyGraphCache<H = usize> {
    max_slots: usize,
    entries: Vec<CacheEntry<H>>,
}

impl<H: Copy> LazyGraphCache<H> {
    pub(crate) fn new(max_slots: usize) -> Self {
        let capacity = if max_slots == 0 {
            0
        } else {
            max_slots.max(MIN_LAZY_PREFILL_CACHE_SLOTS)
        };
        Self {
            max_slots: capacity,
            entries: Vec::with_capacity(capacity),
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Resolve a lazy graph executable for `graph_index` at submission `fence`.
    ///
    /// On a miss when the cache is full, the least-recently-used entry (strictly oldest
    /// `last_fence`) is destroyed *before* instantiating the replacement so peak VRAM never
    /// exceeds `max_slots` executables. If the victim's `last_fence` somehow exceeds
    /// `completed`, `sync_stream` drains the GPU before destruction.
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
        debug_assert!(
            self.max_slots >= MIN_LAZY_PREFILL_CACHE_SLOTS,
            "lazy graph resolve called on inactive cache"
        );
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|entry| entry.graph_index == graph_index)
        {
            entry.last_fence = fence;
            return Ok(entry.handle);
        }
        if self.entries.len() >= self.max_slots {
            let victim_pos = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.last_fence)
                .map(|(pos, _)| pos)
                .expect("full lazy graph cache must contain at least one entry");
            if self.entries[victim_pos].last_fence > completed {
                sync_stream()?;
            }
            let victim = self.entries.swap_remove(victim_pos);
            destroy(victim.handle)?;
        }
        let handle = instantiate()?;
        self.entries.push(CacheEntry {
            graph_index,
            handle,
            last_fence: fence,
        });
        Ok(handle)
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
        assert_eq!(parse_lazy_prefill_cache_slots(None), 3);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("")), 3);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("invalid")), 3);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("0")), 3);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("1")), 3);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("2")), 3);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("3")), 3);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("4")), 4);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("6")), 6);
        assert_eq!(parse_lazy_prefill_cache_slots(Some("999")), 64);

        assert_eq!(parse_lazy_spec_cache_slots(None), 6);
        assert_eq!(parse_lazy_spec_cache_slots(Some("2")), 3);
        assert_eq!(parse_lazy_spec_cache_slots(Some("8")), 8);
        assert_eq!(parse_lazy_spec_cache_slots(Some("12")), 12);
        assert_eq!(parse_lazy_spec_cache_slots(Some("999")), 64);

        assert_eq!(parse_slot_cap_mib(None, 13, 4, 64), 13);
        assert_eq!(parse_slot_cap_mib(Some("1"), 13, 4, 64), 4);
        assert_eq!(parse_slot_cap_mib(Some("22"), 13, 4, 64), 22);
        assert_eq!(parse_slot_cap_mib(Some("200"), 13, 4, 64), 64);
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

        // Default Wave 22A policy: P3 eager terminal_prefill + V1 HotOnly speculative.
        let sel = select_deferred_graphs(&specs, &excluded, true, true, LazySpecPolicy::HotOnly);
        // P3: terminal_prefill18432 stays eager; all 14 prefill + 5 vision graphs stay lazy.
        assert!(!sel.prefill.contains("terminal_prefill18432"));
        assert_eq!(sel.prefill.len(), 19);
        assert!(sel.prefill.contains("prefill18432"));
        assert!(sel.prefill.contains("vision9216"));

        // V1: 56 of 71 speculative graphs deferred (~177 MiB gross), 15 hot anchors stay eager.
        assert_eq!(sel.speculative.len(), 56);
        for must_be_eager in [
            "speculative1x1",
            "packed-speculative1x6-drafts5-tokens6",
            "packed-speculative2x6-drafts5-tokens10",
            "packed-speculative2x6-drafts5-tokens12",
            "packed-speculative4x6-drafts5-tokens13",
            "packed-speculative4x6-drafts5-tokens24",
            "packed-speculative6x6-drafts5-tokens22",
            "packed-speculative6x6-drafts5-tokens36",
            "packed-speculative8x6-drafts5-tokens26",
            "packed-speculative8x6-drafts5-tokens47",
            "packed-speculative12x6-drafts5-tokens38",
            "packed-speculative12x6-drafts5-tokens72",
            "packed-speculative16x6-drafts5-tokens47",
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
            "packed-speculative16x6-drafts5-tokens17",
            "packed-speculative16x6-drafts5-tokens55",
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

        // Disabling P3 defers terminal_prefill18432 again (20 prefill/vision graphs).
        let no_p3 = select_deferred_graphs(&specs, &excluded, true, false, LazySpecPolicy::Disabled);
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

        // DS41-scale prefill graphs cap at 13 MiB/slot (39 MiB for 3 slots, 52 MiB for 4 slots).
        let huge3 = lazy_graph_reserve_bytes(&[100_000; 8], 3);
        assert_eq!(huge3, 39 << 20);
        let huge4 = lazy_graph_reserve_bytes(&[100_000; 8], 4);
        assert_eq!(huge4, 52 << 20);
        // Custom override (e.g. legacy 22 MiB/slot) honored cleanly.
        assert_eq!(lazy_graph_reserve_bytes_with_cap(&[100_000; 8], 3, 22), 66 << 20);

        // DS41-scale speculative LRU (8 slots, ~1800 nodes each):
        // 14400 * 2304 (~31.6 MiB) + 8 * 0.5 MiB + 4 MiB -> capped at 8 * 4 MiB = 32 MiB.
        let spec8 = lazy_spec_reserve_bytes_with_cap(&[1800; 56], 8, 4);
        assert_eq!(spec8, 32 << 20);
        // Small speculative graphs stay proportional below cap:
        // 3 * 512 * 2304 (3.375 MiB) + 3 * 0.5 MiB (1.5 MiB) + 4 MiB = 8.875 MiB.
        let spec_small = lazy_spec_reserve_bytes_with_cap(&[512; 3], 8, 4);
        assert_eq!(spec_small, 3 * 512 * 2304 + 3 * (512 << 10) + (4 << 20));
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
}
