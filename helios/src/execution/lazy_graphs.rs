/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deferred CUDA graph instantiation & bounded LRU upload cache for prefill and vision graphs.
//!
//! At startup, `NativeResources::prepare_graphs` builds and validates every `CUgraph`
//! template (including node attributes, peer-copy detection, and dependency topology),
//! eagerly instantiating and uploading hot decode/speculative/mixed/lifecycle graphs while
//! optionally retaining `prefill`, `terminal_prefill`, `scored_prefill`, and `vision`
//! templates for on-demand instantiation inside [`crate::execution::GraphExecutor`].
//!
//! Because `GraphExecutor` allows at most two frames in flight (`FRAMES == 2`) and enforces
//! `max_slots >= 3`, the least-recently-used cached executable always has a distinct fence
//! strictly older than any in-flight frame (`victim.last_fence <= completed`). Every TP rank
//! receives the exact same sequence of `(graph_index, fence)` launches, so eviction order is
//! 100% deterministic across ranks without cross-rank synchronization or stream stalls.

use std::sync::OnceLock;

use crate::cache::Fence;

/// Toggle deferred instantiation/upload for prefill and vision graphs (`1` default, `0` eager).
pub const LAZY_PREFILL_GRAPHS_ENV: &str = "FLARE_LAZY_PREFILL_GRAPHS";
/// Maximum concurrently uploaded lazy `CUgraphExec`s per rank (`4` default, `3..=64`).
pub const LAZY_PREFILL_CACHE_SLOTS_ENV: &str = "FLARE_LAZY_PREFILL_CACHE_SLOTS";
pub const DEFAULT_LAZY_PREFILL_CACHE_SLOTS: usize = 3;
pub const MIN_LAZY_PREFILL_CACHE_SLOTS: usize = 3;
pub const MAX_LAZY_PREFILL_CACHE_SLOTS: usize = 64;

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

/// Parse `FLARE_LAZY_PREFILL_GRAPHS`: unset/empty defaults ON; `0`/`false`/`off`/`no` disables.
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

/// Parse `FLARE_LAZY_PREFILL_CACHE_SLOTS`: defaults to 3 and clamps to `3..=64`.
pub(crate) fn parse_lazy_prefill_cache_slots(value: Option<&str>) -> usize {
    let Some(raw) = value else {
        return DEFAULT_LAZY_PREFILL_CACHE_SLOTS;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return DEFAULT_LAZY_PREFILL_CACHE_SLOTS;
    }
    trimmed
        .parse::<usize>()
        .ok()
        .filter(|&slots| slots > 0)
        .map_or(DEFAULT_LAZY_PREFILL_CACHE_SLOTS, |slots| {
            slots.clamp(MIN_LAZY_PREFILL_CACHE_SLOTS, MAX_LAZY_PREFILL_CACHE_SLOTS)
        })
}

/// Whether lazy instantiation/upload of prefill and vision graphs is enabled for this process.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_prefill_graphs_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let value = std::env::var(LAZY_PREFILL_GRAPHS_ENV).ok();
        parse_lazy_prefill_enabled(value.as_deref())
    })
}

/// Bounded per-rank LRU slot count for cached lazy `CUgraphExec`s.
pub(crate) fn lazy_prefill_cache_slots() -> usize {
    static SLOTS: OnceLock<usize> = OnceLock::new();
    *SLOTS.get_or_init(|| {
        let value = std::env::var(LAZY_PREFILL_CACHE_SLOTS_ENV).ok();
        parse_lazy_prefill_cache_slots(value.as_deref())
    })
}

/// Graph kinds eligible for deferred instantiation/upload.
/// Hot decode/speculative/mixed and lifecycle graphs (`init`, `restore`, `snapshot`, `resume`)
/// always remain eagerly instantiated and uploaded.
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn is_lazy_graph_kind(kind: &str) -> bool {
    matches!(
        kind,
        "prefill" | "terminal_prefill" | "scored_prefill" | "vision"
    )
}

/// VRAM safety reservation (in bytes) held back during KV-cache sizing so runtime
/// `cuGraphInstantiateWithFlags` / `cuGraphUpload` of up to `cache_slots` deferred
/// prefill/vision executables cannot OOM even under tight headroom (`FLARE_ENGINE_HEADROOM_MIB`).
#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
pub(crate) fn lazy_graph_reserve_bytes(deferred_node_counts: &[usize], cache_slots: usize) -> u64 {
    if deferred_node_counts.is_empty() || cache_slots == 0 {
        return 0;
    }
    let active_slots = cache_slots.min(deferred_node_counts.len());
    let mut sorted = deferred_node_counts.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let top_nodes: u64 = sorted.iter().take(active_slots).map(|&n| n as u64).sum();
    // Measured ~2.6-2.9 KiB/node (~16-20 MiB per largest DS41 prefill graph) on Blackwell SM120;
    // budget 3.5 KiB/node + 2 MiB fixed exec overhead per active cache slot + 12 MiB cushion,
    // capped at 22 MiB/slot (66 MiB for 3 slots, 88 MiB for 4 slots).
    let estimate = top_nodes
        .saturating_mul(3584)
        .saturating_add((active_slots as u64).saturating_mul(2 << 20))
        .saturating_add(12 << 20);
    let cap = (active_slots as u64).saturating_mul(22 << 20).min(256 << 20);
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
    }

    #[test]
    fn cache_slots_parsing_defaults_and_clamps_to_safe_bounds() {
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
    }

    #[test]
    fn lazy_graph_kind_filter_keeps_decode_speculative_and_lifecycle_eager() {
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
            assert!(!is_lazy_graph_kind(eager), "{eager} must remain eager");
        }
    }

    #[test]
    fn reserve_bytes_formula_is_zero_when_empty_and_proportional_with_cap() {
        assert_eq!(lazy_graph_reserve_bytes(&[], 4), 0);
        assert_eq!(lazy_graph_reserve_bytes(&[3000, 3000], 0), 0);

        // DS41-scale: 40 deferred prefill/vision graphs with top 4 at ~3072 nodes each.
        let mut ds41_nodes = vec![1500; 36];
        ds41_nodes.extend([3072, 3072, 3072, 3072]);
        let ds41_reserve = lazy_graph_reserve_bytes(&ds41_nodes, 4);
        // 12288 * 3584 (42 MiB) + 4 * 2 MiB (8 MiB) + 12 MiB = 62 MiB.
        assert_eq!(ds41_reserve, 62 << 20);

        // Small model with only 2 lazy graphs of 512 nodes each.
        let small = lazy_graph_reserve_bytes(&[512, 512], 4);
        // 1024 * 3584 (3.5 MiB) + 2 * 2 MiB (4 MiB) + 12 MiB = 19.5 MiB.
        assert_eq!(small, (19 << 20) + (512 << 10));

        // Huge graphs cap at 22 MiB/slot (66 MiB for 3 slots, 88 MiB for 4 slots).
        let huge3 = lazy_graph_reserve_bytes(&[100_000; 8], 3);
        assert_eq!(huge3, 66 << 20);
        let huge4 = lazy_graph_reserve_bytes(&[100_000; 8], 4);
        assert_eq!(huge4, 88 << 20);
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
