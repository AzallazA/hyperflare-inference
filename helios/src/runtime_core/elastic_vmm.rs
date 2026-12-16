/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Elastic scratch-to-KV CUDA VMM pooling (`--elastic-scratch-vmm`).
//!
//! Large zero-initialized rank-local scratch allocations (e.g. `pool0` prefill workspace and
//! vision-only scratch buffers) are only needed up to a small static floor during decode,
//! speculative verification, and lifecycle graphs. By backing each reclaimable 2 MiB granule with
//! an independent, unshared `CUmemGenericAllocationHandle` mapped 1:1 (`offset = 0`,
//! `size = 2 MiB`) at EITHER its home scratch VA OR its elastic KV VA (never both simultaneously,
//! honoring Linux driver 615.71.x's partial-handle alias restriction), unused scratch VRAM expands
//! GPU KV capacity during decode and retracts cleanly before heavy prefill or vision graphs run.

use std::collections::{HashMap, HashSet};
use std::ptr::null_mut;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use flare_selene::Plane;

use super::{
    driver::{Access, AllocationProperties, Driver, Handle, Location},
    format::{Allocation, Core, Graph, Memory, Node, invalid},
};
use crate::{
    Error, ExecutionError, Result,
    execution::{ElasticKvConfig, ElasticVmmControl},
};

/// CUDA VMM granule size used for all elastic scratch-to-KV handles (2 MiB).
pub const VMM_GRANULE_BYTES: u64 = 2 << 20;

/// Conservative tail safety slack added to scanned kernel/copy/memset pointer offsets on
/// decode/speculative/lifecycle graphs (48 MiB = 24g), safely covering the widest M<=96 decode
/// scratch tensor beyond its scanned base VA across TP=1..4 with or without vocabulary-parallel
/// sampling (up to 96 * 129,280 * f32 = 47.34 MiB).
pub const DEFAULT_ELASTIC_SCRATCH_SLACK_BYTES: u64 = 48 << 20;

/// Deprecated fallback constant retained only for call-site clarity: prefill/vision/mixed/diffusion
/// graphs can allocate 100-256 MiB tensors beyond a scanned base VA, so whenever their exported
/// `high_water_granules` is absent or full-allocation they conservatively require the full
/// allocation (`alloc.granules`, i.e., `graph_max_kv_granules = 0`) before launching.
#[allow(dead_code)]
pub const PREFILL_VISION_FALLBACK_SLACK_BYTES: u64 = 32 << 20;

/// Default lazy-grow quantum (16 granules = 32 MiB) to amortize VMM remaps during decode growth.
pub const ELASTIC_GROW_QUANTUM_GRANULES: usize = 16;

/// Anti-thrash cooldown after an elastic shrink before allowing lazy grow again (500 ms).
pub const ELASTIC_SHRINK_COOLDOWN_NS: u64 = 500_000_000;

/// One rank-local zero-initialized device allocation eligible for elastic VMM reclamation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EligibleScratch {
    pub name: String,
    pub address: u64,
    pub nbytes: u64,
    pub granules: u64,
}

/// Collect fixed, rank-local, zero-initialized `Memory::Device` allocations eligible for elastic
/// scratch VMM pooling on `rank`.
pub(crate) fn find_eligible_scratch_allocations(
    core: &Core,
    rank: usize,
    peer_readers: &HashMap<u64, Vec<(usize, i32)>>,
    roce_counters: Option<(u64, u64)>,
) -> Vec<EligibleScratch> {
    let mut excluded_names: HashSet<&str> = HashSet::new();
    if let Some(exec) = core.execution.as_ref() {
        for buf in &exec.buffers {
            if let Some(reference) = buf.reference.as_ref() {
                excluded_names.insert(reference.allocation.as_str());
            }
        }
        for worker in &exec.persistent_workers {
            if let Some(flag) = worker.stop_flag.as_ref() {
                excluded_names.insert(flag.allocation.as_str());
            }
            if let Some(metrics) = worker.metrics.as_ref() {
                excluded_names.insert(metrics.allocation.as_str());
            }
        }
        for channel in &exec.async_transfers {
            excluded_names.insert(channel.device_pool.as_str());
            if let Some(comp) = channel.device_completions.as_ref() {
                excluded_names.insert(comp.allocation.as_str());
            }
        }
    }

    let mut eligible = Vec::new();
    for alloc in &core.allocations {
        if !is_eligible_scratch_allocation(
            core,
            alloc,
            rank,
            peer_readers,
            roce_counters,
            &excluded_names,
        ) {
            continue;
        }
        let address = alloc.address.unwrap();
        let nbytes = alloc.nbytes as u64;
        eligible.push(EligibleScratch {
            name: alloc.name.clone(),
            address,
            nbytes,
            granules: nbytes / VMM_GRANULE_BYTES,
        });
    }
    eligible.sort_by(|a, b| a.name.cmp(&b.name));
    eligible
}

fn is_eligible_scratch_allocation(
    core: &Core,
    alloc: &Allocation,
    rank: usize,
    peer_readers: &HashMap<u64, Vec<(usize, i32)>>,
    roce_counters: Option<(u64, u64)>,
    excluded_names: &HashSet<&str>,
) -> bool {
    if !matches!(alloc.memory, Memory::Device) {
        return false;
    }
    if alloc.sizing.is_some() {
        return false;
    }
    let Some(address) = alloc.address else {
        return false;
    };
    let nbytes = alloc.nbytes as u64;
    if nbytes < VMM_GRANULE_BYTES
        || !nbytes.is_multiple_of(VMM_GRANULE_BYTES)
        || !address.is_multiple_of(VMM_GRANULE_BYTES)
    {
        return false;
    }
    if excluded_names.contains(alloc.name.as_str()) {
        return false;
    }
    // Must be strictly zero-initialized (no stored payload, no strided initializers, no relocs).
    if alloc.stored_bytes() > 0
        || core.strided_destination_bytes(&alloc.name) > 0
        || !alloc.relocations.is_empty()
    {
        return false;
    }
    // Must be rank-local (no remote peer readers).
    if let Some(readers) = peer_readers.get(&address)
        && readers.iter().any(|&(reader_rank, _)| reader_rank != rank)
    {
        return false;
    }
    // Never touch RoCE collective counters.
    if let Some((c_addr, c_bytes)) = roce_counters
        && c_bytes > 0
        && address < c_addr.saturating_add(c_bytes)
        && c_addr < address.saturating_add(nbytes)
    {
        return false;
    }
    true
}

/// Incremental `WireNode` watermark scanner for one graph across all eligible scratch allocations.
pub(crate) struct GraphWatermarkScanner {
    /// Sorted by `address` for binary-search inline VA matching: `(start, end, alloc_idx)`.
    intervals: Vec<(u64, u64, usize)>,
    floor: u64,
    ceiling: u64,
    name_to_idx: HashMap<String, usize>,
    names: Vec<String>,
    max_bytes: Vec<u64>,
}

impl GraphWatermarkScanner {
    pub(crate) fn new(eligible: &[EligibleScratch]) -> Self {
        let mut intervals = Vec::with_capacity(eligible.len());
        let mut name_to_idx = HashMap::with_capacity(eligible.len());
        let mut names = Vec::with_capacity(eligible.len());
        for (idx, alloc) in eligible.iter().enumerate() {
            if let Some(end) = alloc.address.checked_add(alloc.nbytes) {
                intervals.push((alloc.address, end, idx));
            }
            name_to_idx.insert(alloc.name.clone(), idx);
            names.push(alloc.name.clone());
        }
        intervals.sort_unstable_by_key(|&(start, _, _)| start);
        let floor = intervals.first().map_or(u64::MAX, |&(start, _, _)| start);
        let ceiling = intervals.last().map_or(0, |&(_, end, _)| end);
        Self {
            intervals,
            floor,
            ceiling,
            name_to_idx,
            names,
            max_bytes: vec![0; eligible.len()],
        }
    }

    #[inline]
    fn record_name_end(&mut self, allocation: &str, end_byte: u64) {
        if let Some(&idx) = self.name_to_idx.get(allocation)
            && end_byte > self.max_bytes[idx]
        {
            self.max_bytes[idx] = end_byte;
        }
    }

    #[inline]
    fn record_inline_va(&mut self, value: u64) {
        if value < self.floor || value >= self.ceiling {
            return;
        }
        let pos = self.intervals.partition_point(|&(start, _, _)| start <= value);
        if pos > 0 {
            let (start, end, idx) = self.intervals[pos - 1];
            if value < end {
                let end_byte = (value - start).saturating_add(1);
                if end_byte > self.max_bytes[idx] {
                    self.max_bytes[idx] = end_byte;
                }
            }
        }
    }

    fn scan_blob(&mut self, blob: &super::format::Blob) {
        for reloc in &blob.relocations {
            let end_byte = (reloc.target.offset as u64).saturating_add(1);
            self.record_name_end(&reloc.target.allocation, end_byte);
        }
        // Scan 4-byte aligned 8-byte inline little-endian u64 windows inside kernel argument /
        // attribute blobs so device pointers packed after an odd number of i32/f32 args are never
        // missed.
        if blob.data.len() >= 8 {
            for offset in (0..=blob.data.len() - 8).step_by(4) {
                let value =
                    u64::from_le_bytes(blob.data[offset..offset + 8].try_into().unwrap());
                self.record_inline_va(value);
            }
        }
    }

    pub(crate) fn record_node(&mut self, node: &Node) {
        if self.names.is_empty() {
            return;
        }
        match node {
            Node::Copy {
                source,
                destination,
                nbytes,
            } => {
                let len = *nbytes as u64;
                if len > 0 {
                    self.record_name_end(
                        &source.allocation,
                        (source.offset as u64).saturating_add(len),
                    );
                    self.record_name_end(
                        &destination.allocation,
                        (destination.offset as u64).saturating_add(len),
                    );
                }
            }
            Node::Memset {
                destination,
                pitch,
                element_size,
                width,
                height,
                ..
            } => {
                let row_bytes = (*element_size as u64).saturating_mul(*width as u64);
                let span = if *height <= 1 {
                    row_bytes
                } else {
                    (*pitch as u64)
                        .saturating_mul((*height - 1) as u64)
                        .saturating_add(row_bytes)
                };
                if span > 0 {
                    self.record_name_end(
                        &destination.allocation,
                        (destination.offset as u64).saturating_add(span),
                    );
                }
            }
            Node::BatchMemOp { ops, .. } => {
                for op in ops {
                    if let Some(addr_ref) = op.address() {
                        let width = op.access_width().unwrap_or(8) as u64;
                        self.record_name_end(
                            &addr_ref.allocation,
                            (addr_ref.offset as u64).saturating_add(width),
                        );
                    }
                }
            }
            Node::Kernel {
                arguments,
                attributes,
                ..
            } => {
                for blob in arguments {
                    self.scan_blob(blob);
                }
                for attr in attributes {
                    self.scan_blob(&attr.value);
                }
            }
            Node::Empty | Node::EventWait { .. } => {}
        }
    }

    pub(crate) fn finish(self) -> HashMap<String, u64> {
        let mut out = HashMap::new();
        for (name, max_byte) in self.names.into_iter().zip(self.max_bytes) {
            if max_byte > 0 {
                out.insert(name, max_byte);
            }
        }
        out
    }
}

/// Resolve the effective 2 MiB high-water granule count that `graph` requires in `alloc`.
///
/// - If a CUDA module global used by `graph` targets `alloc`, conservatively returns `alloc.granules`.
/// - If exported `graph.high_water_granules` gives `hwg < alloc.granules` (e.g. `0` on
///   `init*/restore*/snapshot*` or `dev27`/`dev31`), trusts `hwg` directly.
/// - For small static-floor graphs (`allow_scanned_partial = true`: decode/speculative/lifecycle),
///   uses the decoded `WireNode` base-pointer watermark plus `slack_bytes`, clamped to `alloc.granules`.
/// - For large dynamic graphs (`allow_scanned_partial = false`: prefill/vision/mixed/diffusion),
///   a single tensor (e.g. `dcp_recon_kv` 144 MiB or `18432x7168` BF16 252 MiB) can extend hundreds
///   of MiB past its scanned base VA, so ANY touch (`scanned > 0` or `declared_reachable`) requires
///   the full `alloc.granules` (forcing a full elastic shrink to `0` before launching that graph).
pub(crate) fn effective_graph_high_water_granules(
    graph: &Graph,
    scanned_max_bytes: Option<&HashMap<String, u64>>,
    module_global_allocs: &HashSet<String>,
    alloc: &EligibleScratch,
    slack_bytes: u64,
    allow_scanned_partial: bool,
) -> u64 {
    if module_global_allocs.contains(&alloc.name) {
        return alloc.granules;
    }
    let exported = graph
        .high_water_granules
        .iter()
        .find(|(name, _)| *name == alloc.name)
        .map(|(_, granules)| *granules);
    if let Some(hwg) = exported
        && hwg < alloc.granules
    {
        return hwg;
    }
    let scanned = scanned_max_bytes
        .and_then(|map| map.get(&alloc.name).copied())
        .unwrap_or(0);
    if scanned > 0 {
        if allow_scanned_partial {
            return scanned
                .saturating_add(slack_bytes)
                .div_ceil(VMM_GRANULE_BYTES)
                .min(alloc.granules);
        }
        return alloc.granules;
    }
    // Zero direct node references found. If exported metadata explicitly declared this allocation
    // reachable (or full-granule), stay conservative in case of an indirect pointer table.
    let declared_reachable = exported.is_some_and(|hwg| hwg >= alloc.granules)
        || graph.allocations.iter().any(|name| *name == alloc.name);
    if declared_reachable {
        alloc.granules
    } else {
        0
    }
}

/// One reclaimable 2 MiB scratch granule on a single rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ElasticScratchSlot {
    pub alloc_name: String,
    pub alloc_base: u64,
    pub granule_index: u64,
    pub scratch_va: u64,
}

/// Per-rank elastic scratch inventory and per-graph maximum KV granule limits before KV pairing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ElasticScratchPlan {
    pub eligible: Vec<EligibleScratch>,
    /// Permanent static scratch floor (in 2 MiB granules) per allocation name.
    pub static_granules: HashMap<String, u64>,
    /// Ordered reclaimable 2 MiB scratch slots: index `0` is reclaimed first (`k_kv = 1`).
    /// For every allocation, its slots appear in strictly descending `granule_index` order so
    /// `[0 .. mapped)` of every scratch allocation stays contiguous for every `k_kv`.
    pub slots: Vec<ElasticScratchSlot>,
    /// Maximum `k_kv` allowed for each execution graph in `core.execution.graphs` order.
    pub graph_max_kv_granules: Vec<usize>,
}

fn is_static_floor_graph_kind(kind: &str) -> bool {
    matches!(
        kind,
        "decode" | "speculative" | "init" | "restore" | "snapshot" | "resume"
    )
}

/// Collect allocations referenced by any CUDA module global of functions used by `graph`.
fn graph_module_global_allocations(core: &Core, graph: &Graph) -> HashSet<String> {
    let mut modules: HashSet<&str> = HashSet::new();
    for &fn_id in &graph.functions {
        if let Some(func) = core.functions.iter().find(|f| f.id == fn_id) {
            modules.insert(func.module.as_str());
        }
    }
    let mut allocs = HashSet::new();
    for module in &core.modules {
        if !modules.contains(module.name.as_str()) {
            continue;
        }
        for global in &module.globals {
            for reloc in &global.relocations {
                allocs.insert(reloc.target.allocation.clone());
            }
        }
    }
    allocs
}

/// Build one rank's reclaimable elastic scratch plan from `core` and decoded `WireNode` watermarks.
pub(crate) fn plan_elastic_scratch(
    core: &Core,
    eligible: &[EligibleScratch],
    scanned_by_graph: &HashMap<String, HashMap<String, u64>>,
    slack_bytes: u64,
) -> ElasticScratchPlan {
    let Some(execution) = core.execution.as_ref() else {
        return ElasticScratchPlan {
            eligible: eligible.to_vec(),
            static_granules: HashMap::new(),
            slots: Vec::new(),
            graph_max_kv_granules: Vec::new(),
        };
    };
    let graph_by_name: HashMap<&str, &Graph> = core
        .graphs
        .iter()
        .map(|g| (g.name.as_str(), g))
        .collect();
    let worker_graphs: HashSet<&str> = execution
        .persistent_workers
        .iter()
        .map(|w| w.graph.as_str())
        .collect();

    // Effective HWG matrix: `exec_graph_idx -> alloc_idx -> granules`.
    let mut exec_hwg: Vec<Vec<u64>> = Vec::with_capacity(execution.graphs.len());
    let mut static_floor: Vec<u64> = vec![0; eligible.len()];

    for eg in &execution.graphs {
        let Some(&graph) = graph_by_name.get(eg.name.as_str()) else {
            exec_hwg.push(vec![0; eligible.len()]);
            continue;
        };
        let mod_globals = graph_module_global_allocations(core, graph);
        let scanned = scanned_by_graph.get(&eg.name);
        let allow_partial = is_static_floor_graph_kind(&eg.kind);
        let row: Vec<u64> = eligible
            .iter()
            .map(|alloc| {
                effective_graph_high_water_granules(
                    graph,
                    scanned,
                    &mod_globals,
                    alloc,
                    slack_bytes,
                    allow_partial,
                )
            })
            .collect();
        if is_static_floor_graph_kind(&eg.kind) {
            for (floor, &hwg) in static_floor.iter_mut().zip(&row) {
                *floor = (*floor).max(hwg);
            }
        }
        exec_hwg.push(row);
    }

    // Persistent worker graphs run continuously throughout serving; keep their scratch static.
    for worker_name in worker_graphs {
        if let Some(&graph) = graph_by_name.get(worker_name) {
            let mod_globals = graph_module_global_allocations(core, graph);
            let scanned = scanned_by_graph.get(worker_name);
            for (alloc_idx, alloc) in eligible.iter().enumerate() {
                let hwg = effective_graph_high_water_granules(
                    graph,
                    scanned,
                    &mod_globals,
                    alloc,
                    slack_bytes,
                    true,
                );
                static_floor[alloc_idx] = static_floor[alloc_idx].max(hwg);
            }
        }
    }

    let mut static_granules = HashMap::with_capacity(eligible.len());
    for (alloc_idx, alloc) in eligible.iter().enumerate() {
        static_granules.insert(alloc.name.clone(), static_floor[alloc_idx]);
    }

    // Build all reclaimable granules above static_floor and order top-down by reverse demand:
    // 1. Not needed by vision & not needed by non-vision (0-demand scratch, reclaimed first)
    // 2. Not needed by vision & needed by prefill (`pool0` high->low above vision)
    // 3. Needed by vision & not needed by prefill (`dev31`, `dev27`)
    // 4. Needed by vision & needed by prefill (`pool0` high->low below vision down to static floor)
    // Because HWG is a prefix `[0..hwg)` in every graph, both booleans are monotone non-increasing
    // as `granule_index` increases, guaranteeing every allocation's granules appear strictly
    // descending in `granule_index` so `[0..mapped)` is ALWAYS contiguous for every `k_kv`.
    struct CandidateSlot {
        alloc_idx: usize,
        granule_index: u64,
        needed_by_vision: bool,
        needed_by_non_vision: bool,
    }
    let mut candidates = Vec::new();
    for (alloc_idx, alloc) in eligible.iter().enumerate() {
        let floor = static_floor[alloc_idx];
        for g_idx in floor..alloc.granules {
            let mut needed_by_vision = false;
            let mut needed_by_non_vision = false;
            for (eg_idx, eg) in execution.graphs.iter().enumerate() {
                if exec_hwg[eg_idx][alloc_idx] > g_idx {
                    if eg.kind == "vision" {
                        needed_by_vision = true;
                    } else {
                        needed_by_non_vision = true;
                    }
                }
            }
            candidates.push(CandidateSlot {
                alloc_idx,
                granule_index: g_idx,
                needed_by_vision,
                needed_by_non_vision,
            });
        }
    }
    candidates.sort_by(|a, b| {
        a.needed_by_vision
            .cmp(&b.needed_by_vision)
            .then_with(|| a.needed_by_non_vision.cmp(&b.needed_by_non_vision))
            .then_with(|| eligible[b.alloc_idx].name.cmp(&eligible[a.alloc_idx].name))
            .then_with(|| b.granule_index.cmp(&a.granule_index))
    });

    let slots: Vec<ElasticScratchSlot> = candidates
        .iter()
        .map(|c| {
            let alloc = &eligible[c.alloc_idx];
            ElasticScratchSlot {
                alloc_name: alloc.name.clone(),
                alloc_base: alloc.address,
                granule_index: c.granule_index,
                scratch_va: alloc.address + c.granule_index * VMM_GRANULE_BYTES,
            }
        })
        .collect();

    let mut graph_max_kv_granules = Vec::with_capacity(execution.graphs.len());
    for (eg_idx, _) in execution.graphs.iter().enumerate() {
        let max_k = candidates
            .iter()
            .position(|c| exec_hwg[eg_idx][c.alloc_idx] > c.granule_index)
            .unwrap_or(candidates.len());
        graph_max_kv_granules.push(max_k);
    }

    ElasticScratchPlan {
        eligible: eligible.to_vec(),
        static_granules,
        slots,
        graph_max_kv_granules,
    }
}

/// One 2 MiB elastic KV granule target on a specific KV plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ElasticKvTarget {
    pub plane: usize,
    pub plane_name: String,
    pub granule_index: u64,
    pub kv_va: u64,
}

/// One 1:1 elastic 2 MiB handle pairing a home scratch VA with an optional elastic KV VA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ElasticGranuleBinding {
    pub scratch_alloc: String,
    pub scratch_va: u64,
    pub kv_plane: Option<String>,
    pub kv_va: Option<u64>,
}

/// Complete per-rank elastic scratch-to-KV layout plan after pairing with KV planes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ElasticKvPlan {
    pub base_device_pages: u64,
    pub elastic_pages: u64,
    pub host_pages: u64,
    /// Granule count `[0 .. base_end_granules[p])` permanently mapped in base VRAM per KV plane.
    pub base_end_granules: Vec<u64>,
    /// Granule count `[base_end_granules[p] .. elastic_end_granules[p])` mapped elastically per KV plane.
    pub elastic_end_granules: Vec<u64>,
    /// Paired 2 MiB elastic handles (`len == K_used`).
    pub bindings: Vec<ElasticGranuleBinding>,
    /// Permanent static prefix (in 2 MiB granules) kept in `Storage.mappings` per scratch allocation.
    pub permanent_scratch_granules: HashMap<String, u64>,
    /// Monotonic KV page capacity at `k` granules (`len == K_used + 1`).
    pub pages_at_granules: Vec<u32>,
    /// Lowest page ID that stays 100% resident when shrinking to `k` granules (`len == K_used + 1`).
    pub safe_page_floor_from: Vec<u32>,
    /// Per-execution-graph maximum `k_kv` clamped to `K_used`.
    pub graph_max_kv_granules: Vec<usize>,
}

/// Compute the elastic granule count needed across `planes` for `[base_pages .. base_pages + elastic_pages)`.
///
/// - `[0 .. base_pages)` boundary granules are always permanent in Base VRAM:
///   `base_end_g[p] = ceil(base_pages * u_p / 2 MiB)`.
/// - When `has_host_tier && !pinned_planes[p]`, the `[base_pages + elastic_pages ..)` boundary
///   granule is placed permanently in Host VMM so Host VMM and Elastic GPU swaps NEVER collide on
///   a shared 2 MiB granule:
///   `elastic_end_g[p] = floor((base_pages + elastic_pages) * u_p / 2 MiB).max(base_end_g[p])`.
/// - Otherwise (`!has_host_tier || pinned_planes[p]`):
///   `elastic_end_g[p] = ceil((base_pages + elastic_pages) * u_p / 2 MiB)`.
pub(crate) fn elastic_granules_needed(
    base_pages: u64,
    elastic_pages: u64,
    has_host_tier: bool,
    planes: &[Plane],
    pinned_planes: &[bool],
) -> u64 {
    let device_pages = base_pages.saturating_add(elastic_pages);
    let mut total = 0u64;
    for (plane, &pinned) in planes.iter().zip(pinned_planes) {
        let base_end = base_pages
            .saturating_mul(plane.unit_bytes)
            .div_ceil(VMM_GRANULE_BYTES);
        let elastic_end = if has_host_tier && !pinned {
            (device_pages.saturating_mul(plane.unit_bytes) / VMM_GRANULE_BYTES).max(base_end)
        } else {
            device_pages
                .saturating_mul(plane.unit_bytes)
                .div_ceil(VMM_GRANULE_BYTES)
        };
        total = total.saturating_add(elastic_end.saturating_sub(base_end));
    }
    total
}

/// Largest elastic page count `E` such that `base_pages + E <= max_pages` and
/// `elastic_granules_needed(base_pages, E, ...) <= max_granules`.
pub(crate) fn max_elastic_pages_for_budget(
    base_pages: u64,
    max_pages: u64,
    has_host_tier: bool,
    planes: &[Plane],
    pinned_planes: &[bool],
    max_granules: u64,
) -> u64 {
    if max_granules == 0 || max_pages <= base_pages || planes.is_empty() {
        return 0;
    }
    let cap = max_pages - base_pages;
    if elastic_granules_needed(base_pages, cap, has_host_tier, planes, pinned_planes)
        <= max_granules
    {
        return cap;
    }
    let mut lo = 0u64;
    let mut hi = cap;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if elastic_granules_needed(base_pages, mid, has_host_tier, planes, pinned_planes)
            <= max_granules
        {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Build the exact multi-plane elastic KV granule mapping, `pages_at_granules`, and
/// `safe_page_floor_from` tables for one rank.
pub(crate) fn build_elastic_kv_plan(
    base_pages: u64,
    elastic_pages: u64,
    host_pages: u64,
    planes: &[Plane],
    pinned_planes: &[bool],
    scratch_plan: &ElasticScratchPlan,
) -> Result<ElasticKvPlan> {
    if planes.len() != pinned_planes.len() {
        return Err(invalid(
            "elastic KV pinned plane mask must match KV plane count",
        ));
    }
    let has_host_tier = host_pages > 0;
    let device_pages = base_pages
        .checked_add(elastic_pages)
        .ok_or_else(|| invalid("elastic KV page count overflow"))?;
    let mut base_end_granules = Vec::with_capacity(planes.len());
    let mut elastic_end_granules = Vec::with_capacity(planes.len());
    let mut needed_granules = 0u64;
    for (plane, &pinned) in planes.iter().zip(pinned_planes) {
        let base_end = base_pages
            .checked_mul(plane.unit_bytes)
            .ok_or_else(|| invalid("elastic KV base offset overflow"))?
            .div_ceil(VMM_GRANULE_BYTES);
        let elastic_end = if has_host_tier && !pinned {
            (device_pages
                .checked_mul(plane.unit_bytes)
                .ok_or_else(|| invalid("elastic KV end offset overflow"))?
                / VMM_GRANULE_BYTES)
                .max(base_end)
        } else {
            device_pages
                .checked_mul(plane.unit_bytes)
                .ok_or_else(|| invalid("elastic KV end offset overflow"))?
                .div_ceil(VMM_GRANULE_BYTES)
        };
        needed_granules = needed_granules
            .checked_add(elastic_end.saturating_sub(base_end))
            .ok_or_else(|| invalid("elastic KV granule count overflow"))?;
        base_end_granules.push(base_end);
        elastic_end_granules.push(elastic_end);
    }
    let needed = usize::try_from(needed_granules)
        .map_err(|_| invalid("elastic KV granule count exceeds usize"))?;
    if needed > scratch_plan.slots.len() {
        return Err(invalid(format!(
            "elastic KV plan needs {needed} granules but only {} scratch granules are reclaimable",
            scratch_plan.slots.len()
        )));
    }

    // Order elastic KV targets by ascending logical page ID across all planes so every step of
    // `k` maximizes completely backed pages across all 8 planes.
    let mut kv_targets = Vec::with_capacity(needed);
    let mut mapped = base_end_granules.clone();
    for target_page in (base_pages + 1)..=device_pages {
        for (p_idx, plane) in planes.iter().enumerate() {
            let need_bytes = target_page.saturating_mul(plane.unit_bytes);
            while mapped[p_idx] < elastic_end_granules[p_idx]
                && mapped[p_idx].saturating_mul(VMM_GRANULE_BYTES) < need_bytes
            {
                let g_idx = mapped[p_idx];
                kv_targets.push(ElasticKvTarget {
                    plane: p_idx,
                    plane_name: plane.name.clone(),
                    granule_index: g_idx,
                    kv_va: plane.address + g_idx * VMM_GRANULE_BYTES,
                });
                mapped[p_idx] += 1;
            }
        }
    }
    // Emit any remaining elastic granules (defensive; shouldn't occur unless a plane has tiny units).
    for (p_idx, plane) in planes.iter().enumerate() {
        while mapped[p_idx] < elastic_end_granules[p_idx] {
            let g_idx = mapped[p_idx];
            kv_targets.push(ElasticKvTarget {
                plane: p_idx,
                plane_name: plane.name.clone(),
                granule_index: g_idx,
                kv_va: plane.address + g_idx * VMM_GRANULE_BYTES,
            });
            mapped[p_idx] += 1;
        }
    }
    debug_assert_eq!(kv_targets.len(), needed);

    let k_used = kv_targets.len();
    let mut bindings = Vec::with_capacity(k_used);
    for (slot, target) in scratch_plan.slots.iter().take(k_used).zip(&kv_targets) {
        bindings.push(ElasticGranuleBinding {
            scratch_alloc: slot.alloc_name.clone(),
            scratch_va: slot.scratch_va,
            kv_plane: Some(target.plane_name.clone()),
            kv_va: Some(target.kv_va),
        });
    }

    // Compute permanent static scratch prefix for each eligible allocation:
    // Every allocation's slots appear strictly descending in `granule_index`, so the slots
    // taken by `0..k_used` form a contiguous suffix `[split_g .. alloc.granules)` and
    // `[0 .. split_g)` remains permanently mapped in `Storage.mappings`.
    let mut permanent_scratch_granules: HashMap<String, u64> = scratch_plan
        .eligible
        .iter()
        .map(|alloc| (alloc.name.clone(), alloc.granules))
        .collect();
    for slot in scratch_plan.slots.iter().take(k_used) {
        if let Some(split) = permanent_scratch_granules.get_mut(&slot.alloc_name) {
            *split = (*split).min(slot.granule_index);
        }
    }

    // Compute exact monotonic `pages_at_granules[k]` and `safe_page_floor_from[k]`.
    let base_u32 =
        u32::try_from(base_pages).map_err(|_| invalid("base device pages exceed u32"))?;
    let device_u32 =
        u32::try_from(device_pages).map_err(|_| invalid("total device pages exceed u32"))?;
    let mut cov = base_end_granules.clone();
    let mut pages_at_granules = Vec::with_capacity(k_used + 1);
    let mut safe_page_floor_from = Vec::with_capacity(k_used + 1);

    let compute_backed = |cov: &[u64]| -> u32 {
        let mut min_pages = device_pages;
        for (p_idx, (plane, &pinned)) in planes.iter().zip(pinned_planes).enumerate() {
            let plane_pages = if cov[p_idx] >= elastic_end_granules[p_idx]
                && has_host_tier
                && !pinned
            {
                // All elastic granules for this plane are mapped AND the trailing boundary
                // granule is permanently mapped in Host VMM, so all `device_pages` are backed.
                device_pages
            } else {
                (cov[p_idx].saturating_mul(VMM_GRANULE_BYTES)) / plane.unit_bytes
            };
            min_pages = min_pages.min(plane_pages);
        }
        u32::try_from(min_pages.clamp(base_pages, device_pages)).unwrap_or(device_u32)
    };

    pages_at_granules.push(base_u32);
    safe_page_floor_from.push(base_u32);
    for target in &kv_targets {
        cov[target.plane] += 1;
        let p = compute_backed(&cov);
        pages_at_granules.push(p);
        safe_page_floor_from.push(p);
    }
    // Enforce exact boundary invariants: at `k = k_used` all `B + E` pages are available, and
    // `safe_page_floor_from[k]` never exceeds the lowest page touching any granule in `kv_targets[k..]`.
    if let Some(last) = pages_at_granules.last_mut() {
        *last = device_u32;
    }
    if let Some(last) = safe_page_floor_from.last_mut() {
        *last = device_u32;
    }
    // Verify `safe_page_floor_from[k]` directly against every granule in `kv_targets[k..]`.
    let mut running_min = device_pages;
    for k in (0..k_used).rev() {
        let t = &kv_targets[k];
        let first_touched = (t.granule_index.saturating_mul(VMM_GRANULE_BYTES)) / planes[t.plane].unit_bytes;
        running_min = running_min.min(first_touched);
        let safe = u32::try_from(running_min.clamp(base_pages, device_pages)).unwrap_or(device_u32);
        safe_page_floor_from[k] = safe_page_floor_from[k].min(safe);
        pages_at_granules[k] = pages_at_granules[k].min(safe_page_floor_from[k]);
    }
    // Guarantee non-decreasing monotonicity.
    for k in 1..=k_used {
        if pages_at_granules[k] < pages_at_granules[k - 1] {
            pages_at_granules[k] = pages_at_granules[k - 1];
        }
        if safe_page_floor_from[k] < safe_page_floor_from[k - 1] {
            safe_page_floor_from[k] = safe_page_floor_from[k - 1];
        }
    }

    let graph_max_kv_granules: Vec<usize> = scratch_plan
        .graph_max_kv_granules
        .iter()
        .map(|&k| k.min(k_used))
        .collect();

    Ok(ElasticKvPlan {
        base_device_pages: base_pages,
        elastic_pages,
        host_pages,
        base_end_granules,
        elastic_end_granules,
        bindings,
        permanent_scratch_granules,
        pages_at_granules,
        safe_page_floor_from,
        graph_max_kv_granules,
    })
}

/// Cluster-wide agreed elastic KV parameters clamped elementwise across all ranks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElasticClusterAgreement {
    pub base_device_pages: u32,
    pub elastic_pages: u32,
    pub max_granules: usize,
    pub pages_at_granules: Vec<u32>,
    pub safe_page_floor_from: Vec<u32>,
    pub graph_max_kv_granules: Vec<usize>,
}

impl ElasticClusterAgreement {
    pub(crate) fn from_plan(plan: &ElasticKvPlan) -> Self {
        Self {
            base_device_pages: plan.base_device_pages as u32,
            elastic_pages: plan.elastic_pages as u32,
            max_granules: plan.bindings.len(),
            pages_at_granules: plan.pages_at_granules.clone(),
            safe_page_floor_from: plan.safe_page_floor_from.clone(),
            graph_max_kv_granules: plan.graph_max_kv_granules.clone(),
        }
    }

    /// Elementwise minimum across two ranks/hosts so rank zero's scheduler never maps a page or
    /// launches a graph that any rank cannot safely back.
    pub fn clamp_min(&self, other: &Self) -> Result<Self> {
        if self.base_device_pages != other.base_device_pages {
            return Err(invalid(
                "ranks disagree on elastic KV base device page count",
            ));
        }
        if self.graph_max_kv_granules.len() != other.graph_max_kv_granules.len() {
            return Err(invalid("ranks disagree on elastic KV execution graph count"));
        }
        let max_granules = self.max_granules.min(other.max_granules);
        let mut pages_at_granules = Vec::with_capacity(max_granules + 1);
        let mut safe_page_floor_from = Vec::with_capacity(max_granules + 1);
        for k in 0..=max_granules {
            let p = self.pages_at_granules[k].min(other.pages_at_granules[k]);
            let s = self.safe_page_floor_from[k]
                .min(other.safe_page_floor_from[k])
                .min(p);
            pages_at_granules.push(p);
            safe_page_floor_from.push(s);
        }
        let elastic_pages = pages_at_granules
            .last()
            .copied()
            .unwrap_or(self.base_device_pages)
            .saturating_sub(self.base_device_pages);
        let graph_max_kv_granules = self
            .graph_max_kv_granules
            .iter()
            .zip(&other.graph_max_kv_granules)
            .map(|(&a, &b)| a.min(b).min(max_granules))
            .collect();
        Ok(Self {
            base_device_pages: self.base_device_pages,
            elastic_pages,
            max_granules,
            pages_at_granules,
            safe_page_floor_from,
            graph_max_kv_granules,
        })
    }

    /// Clamp elastic pages down to at most `max_elastic_pages`, cleanly truncating
    /// `max_granules`, `pages_at_granules`, `safe_page_floor_from`, and `graph_max_kv_granules`
    /// to the first granule count `new_max_k` reaching the highest backed page count
    /// `<= base_device_pages + max_elastic_pages` so `max_granules <= plan.bindings.len()` always
    /// holds when per-rank plans are materialized.
    pub fn clamp_elastic_pages(&mut self, max_elastic_pages: u32) {
        if self.elastic_pages <= max_elastic_pages {
            return;
        }
        let limit = self.base_device_pages.saturating_add(max_elastic_pages);
        let target_pages = self
            .pages_at_granules
            .iter()
            .copied()
            .filter(|&p| p <= limit)
            .max()
            .unwrap_or(self.base_device_pages);
        let new_max_k = self
            .pages_at_granules
            .iter()
            .position(|&p| p >= target_pages)
            .unwrap_or(0)
            .min(self.max_granules);
        self.max_granules = new_max_k;
        self.pages_at_granules.truncate(new_max_k + 1);
        self.safe_page_floor_from.truncate(new_max_k + 1);
        for (p, s) in self
            .pages_at_granules
            .iter_mut()
            .zip(self.safe_page_floor_from.iter_mut())
        {
            *p = (*p).min(target_pages);
            *s = (*s).min(*p);
        }
        for g in &mut self.graph_max_kv_granules {
            *g = (*g).min(new_max_k);
        }
        self.elastic_pages = self
            .pages_at_granules
            .last()
            .copied()
            .unwrap_or(self.base_device_pages)
            .saturating_sub(self.base_device_pages);
    }

    pub fn into_config(self) -> ElasticKvConfig {
        ElasticKvConfig {
            base_device_pages: self.base_device_pages,
            elastic_pages: self.elastic_pages,
            max_granules: self.max_granules,
            pages_at_granules: self.pages_at_granules,
            safe_page_floor_from: self.safe_page_floor_from,
            graph_max_kv_granules: self.graph_max_kv_granules,
        }
    }

    /// Encode to compact little-endian bytes for multi-host rendezvous exchange.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            20 + (self.pages_at_granules.len() + self.safe_page_floor_from.len()) * 4
                + self.graph_max_kv_granules.len() * 4,
        );
        out.extend_from_slice(&self.base_device_pages.to_le_bytes());
        out.extend_from_slice(&self.elastic_pages.to_le_bytes());
        out.extend_from_slice(&(self.max_granules as u32).to_le_bytes());
        out.extend_from_slice(&(self.graph_max_kv_granules.len() as u32).to_le_bytes());
        for &p in &self.pages_at_granules {
            out.extend_from_slice(&p.to_le_bytes());
        }
        for &s in &self.safe_page_floor_from {
            out.extend_from_slice(&s.to_le_bytes());
        }
        for &g in &self.graph_max_kv_granules {
            out.extend_from_slice(&(g as u32).to_le_bytes());
        }
        out
    }

    /// Decode from little-endian bytes exchanged over multi-host rendezvous.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 16 {
            return Err(invalid("elastic KV agreement payload is truncated"));
        }
        let read_u32 = |offset: usize| -> u32 {
            u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
        };
        let base_device_pages = read_u32(0);
        let elastic_pages = read_u32(4);
        let max_granules = read_u32(8) as usize;
        let graph_count = read_u32(12) as usize;
        let table_len = max_granules
            .checked_add(1)
            .ok_or_else(|| invalid("elastic KV agreement table overflow"))?;
        let expected_len = 16usize
            .checked_add(table_len.checked_mul(8).ok_or_else(|| invalid("overflow"))?)
            .and_then(|n| n.checked_add(graph_count.checked_mul(4)?))
            .ok_or_else(|| invalid("elastic KV agreement length overflow"))?;
        if bytes.len() != expected_len {
            return Err(invalid("elastic KV agreement payload length mismatch"));
        }
        let mut cursor = 16;
        let mut pages_at_granules = Vec::with_capacity(table_len);
        for _ in 0..table_len {
            pages_at_granules.push(read_u32(cursor));
            cursor += 4;
        }
        let mut safe_page_floor_from = Vec::with_capacity(table_len);
        for _ in 0..table_len {
            safe_page_floor_from.push(read_u32(cursor));
            cursor += 4;
        }
        let mut graph_max_kv_granules = Vec::with_capacity(graph_count);
        for _ in 0..graph_count {
            graph_max_kv_granules.push(read_u32(cursor) as usize);
            cursor += 4;
        }
        Ok(Self {
            base_device_pages,
            elastic_pages,
            max_granules,
            pages_at_granules,
            safe_page_floor_from,
            graph_max_kv_granules,
        })
    }
}

/// Low-level VMM driver operations abstracted for deterministic CPU unit testing.
pub(crate) trait VmmOps: Send {
    fn set_current(&mut self) -> Result<()>;
    fn create_granule(&mut self, bytes: u64) -> Result<u64>;
    fn release_granule(&mut self, handle: u64) -> Result<()>;
    fn map(&mut self, va: u64, bytes: u64, handle: u64) -> Result<()>;
    fn unmap(&mut self, va: u64, bytes: u64) -> Result<()>;
    fn set_scratch_access(&mut self, va: u64, bytes: u64) -> Result<()>;
    fn set_kv_access(&mut self, va: u64, bytes: u64, plane_name: Option<&str>) -> Result<()>;
    fn zero(&mut self, va: u64, bytes: u64) -> Result<()>;
    fn synchronize(&mut self) -> Result<()>;
}

/// Real CUDA driver VMM backend for one rank.
pub(crate) struct CudaVmmOps {
    driver: Arc<Driver>,
    context: Handle,
    device: i32,
    /// Per-KV-plane access descriptors (normally just `[local_rw_desc]`, plus any peer readers).
    kv_plane_access: HashMap<String, Vec<Access>>,
    local_access: [Access; 1],
}

// SAFETY: Every CUDA driver operation binds `self.context` under the enclosing `Mutex`.
unsafe impl Send for CudaVmmOps {}

impl CudaVmmOps {
    pub(crate) fn new(
        driver: Arc<Driver>,
        context: Handle,
        device: i32,
        kv_plane_readers: HashMap<String, Vec<i32>>,
    ) -> Self {
        let local_access = [Access {
            location: Location { kind: 1, device },
            flags: 3,
        }];
        let mut kv_plane_access = HashMap::with_capacity(kv_plane_readers.len());
        for (name, devices) in kv_plane_readers {
            let descs = if devices.is_empty() {
                local_access.to_vec()
            } else {
                devices
                    .into_iter()
                    .map(|dev| Access {
                        location: Location {
                            kind: 1,
                            device: dev,
                        },
                        flags: 3,
                    })
                    .collect()
            };
            kv_plane_access.insert(name, descs);
        }
        Self {
            driver,
            context,
            device,
            kv_plane_access,
            local_access,
        }
    }

    fn device_properties(&self) -> AllocationProperties {
        AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location {
                kind: 1,
                device: self.device,
            },
            windows: null_mut(),
            flags: [0; 8],
        }
    }
}

impl VmmOps for CudaVmmOps {
    fn set_current(&mut self) -> Result<()> {
        unsafe {
            self.driver
                .check("cuCtxSetCurrent(elastic_vmm)", (self.driver.context_set)(self.context))
        }
    }

    fn create_granule(&mut self, bytes: u64) -> Result<u64> {
        let props = self.device_properties();
        let mut handle = 0u64;
        unsafe {
            self.driver.check(
                "cuMemCreate(elastic_vmm)",
                (self.driver.physical_create)(&mut handle, bytes as usize, &props, 0),
            )?;
        }
        Ok(handle)
    }

    fn release_granule(&mut self, handle: u64) -> Result<()> {
        if handle == 0 {
            return Ok(());
        }
        unsafe {
            self.driver.check(
                "cuMemRelease(elastic_vmm)",
                (self.driver.physical_release)(handle),
            )
        }
    }

    fn map(&mut self, va: u64, bytes: u64, handle: u64) -> Result<()> {
        // CRITICAL Driver 615.71.x invariant: 1:1 full-handle mapping (`offset = 0`, `size = 2 MiB`).
        unsafe {
            self.driver.check(
                "cuMemMap(elastic_vmm)",
                (self.driver.map)(va, bytes as usize, 0, handle, 0),
            )
        }
    }

    fn unmap(&mut self, va: u64, bytes: u64) -> Result<()> {
        unsafe {
            self.driver.check(
                "cuMemUnmap(elastic_vmm)",
                (self.driver.unmap)(va, bytes as usize),
            )
        }
    }

    fn set_scratch_access(&mut self, va: u64, bytes: u64) -> Result<()> {
        unsafe {
            self.driver.check(
                "cuMemSetAccess(elastic_scratch)",
                (self.driver.access)(
                    va,
                    bytes as usize,
                    self.local_access.as_ptr(),
                    self.local_access.len(),
                ),
            )
        }
    }

    fn set_kv_access(&mut self, va: u64, bytes: u64, plane_name: Option<&str>) -> Result<()> {
        let access = plane_name
            .and_then(|name| self.kv_plane_access.get(name))
            .map_or(self.local_access.as_slice(), Vec::as_slice);
        unsafe {
            self.driver.check(
                "cuMemSetAccess(elastic_kv)",
                (self.driver.access)(va, bytes as usize, access.as_ptr(), access.len()),
            )
        }
    }

    fn zero(&mut self, va: u64, bytes: u64) -> Result<()> {
        unsafe {
            self.driver.check(
                "cuMemsetD8_v2(elastic_vmm)",
                (self.driver.zero)(va, 0, bytes as usize),
            )
        }
    }

    fn synchronize(&mut self) -> Result<()> {
        unsafe {
            self.driver
                .check("cuCtxSynchronize(elastic_vmm)", (self.driver.context_sync)())
        }
    }
}

/// Core per-rank state machine managing independent 2 MiB physical handles swapped between
/// scratch VAs and elastic KV VAs.
pub(crate) struct ElasticVmmEngine<O: VmmOps> {
    ops: O,
    bindings: Vec<ElasticGranuleBinding>,
    /// Independent `CUmemGenericAllocationHandle`s (`0` while sleeping or destroyed).
    handles: Vec<u64>,
    current_kv_granules: usize,
    sleeping: bool,
    poisoned: bool,
}

impl<O: VmmOps> ElasticVmmEngine<O> {
    /// Allocate and map all `bindings.len()` independent 2 MiB handles at their home scratch VAs
    /// (`k_kv = 0`), zeroing each newly created granule.
    pub(crate) fn initialize(mut ops: O, bindings: Vec<ElasticGranuleBinding>) -> Result<Self> {
        ops.set_current()?;
        let mut handles = Vec::with_capacity(bindings.len());
        let init_res = (|| -> Result<()> {
            for binding in &bindings {
                let handle = ops.create_granule(VMM_GRANULE_BYTES)?;
                if let Err(err) = ops.map(binding.scratch_va, VMM_GRANULE_BYTES, handle) {
                    let _ = ops.release_granule(handle);
                    return Err(err);
                }
                handles.push(handle);
                ops.set_scratch_access(binding.scratch_va, VMM_GRANULE_BYTES)?;
                ops.zero(binding.scratch_va, VMM_GRANULE_BYTES)?;
            }
            ops.synchronize()?;
            Ok(())
        })();
        if let Err(err) = init_res {
            let _ = ops.synchronize();
            for (idx, handle) in handles.into_iter().enumerate().rev() {
                let _ = ops.unmap(bindings[idx].scratch_va, VMM_GRANULE_BYTES);
                let _ = ops.release_granule(handle);
            }
            return Err(err);
        }
        Ok(Self {
            ops,
            bindings,
            handles,
            current_kv_granules: 0,
            sleeping: false,
            poisoned: false,
        })
    }

    pub(crate) fn current_kv_granules(&self) -> usize {
        self.current_kv_granules
    }

    #[cfg(test)]
    pub(crate) fn max_granules(&self) -> usize {
        self.bindings.len()
    }

    #[cfg(test)]
    pub(crate) fn is_sleeping(&self) -> bool {
        self.sleeping
    }

    #[cfg(test)]
    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    #[cfg(test)]
    pub(crate) fn ops(&self) -> &O {
        &self.ops
    }

    /// Transition elastic KV mapping count to `target_k`.
    ///
    /// - Zero-syscall fast path: returns `Ok(false)` immediately when `target_k == current_k`.
    /// - Batches all `cuMemUnmap(old_va, 2 MiB)` BEFORE any `cuMemMap(new_va, 2 MiB, 0, handle, 0)`
    ///   + `cuMemSetAccess(new_va, 2 MiB, ...)` so no handle is ever mapped at two VAs simultaneously.
    pub(crate) fn set_kv_granules(&mut self, target_k: usize) -> Result<bool> {
        if self.poisoned {
            return Err(Error::execution(
                ExecutionError::State,
                "elastic scratch VMM state is poisoned after a previous remap failure",
            ));
        }
        if self.sleeping {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot remap elastic scratch VMM while GPU is sleeping",
            ));
        }
        if target_k > self.bindings.len() {
            return Err(invalid(format!(
                "elastic KV target {target_k} exceeds maximum {} granules",
                self.bindings.len()
            )));
        }
        let cur_k = self.current_kv_granules;
        if target_k == cur_k {
            return Ok(false);
        }
        self.ops.set_current()?;
        let result = (|| -> Result<()> {
            // Drain any asynchronous copy/auxiliary stream on this context before unmapping VAs.
            self.ops.synchronize()?;
            if target_k > cur_k {
                // Grow: scratch -> KV. Unmap ALL scratch VAs first, then map + set_access KV VAs.
                for idx in cur_k..target_k {
                    if self.bindings[idx].kv_va.is_some() {
                        self.ops
                            .unmap(self.bindings[idx].scratch_va, VMM_GRANULE_BYTES)?;
                    }
                }
                for idx in cur_k..target_k {
                    if let Some(kv_va) = self.bindings[idx].kv_va {
                        self.ops.map(kv_va, VMM_GRANULE_BYTES, self.handles[idx])?;
                        self.ops.set_kv_access(
                            kv_va,
                            VMM_GRANULE_BYTES,
                            self.bindings[idx].kv_plane.as_deref(),
                        )?;
                    }
                }
            } else {
                // Shrink: KV -> scratch. Unmap ALL KV VAs first, then map + set_access + zero
                // scratch VAs so restored pool0 matches its boot-time zero-initialized contract.
                for idx in (target_k..cur_k).rev() {
                    if let Some(kv_va) = self.bindings[idx].kv_va {
                        self.ops.unmap(kv_va, VMM_GRANULE_BYTES)?;
                    }
                }
                for idx in (target_k..cur_k).rev() {
                    if self.bindings[idx].kv_va.is_some() {
                        let scratch_va = self.bindings[idx].scratch_va;
                        self.ops
                            .map(scratch_va, VMM_GRANULE_BYTES, self.handles[idx])?;
                        self.ops.set_scratch_access(scratch_va, VMM_GRANULE_BYTES)?;
                        self.ops.zero(scratch_va, VMM_GRANULE_BYTES)?;
                    }
                }
            }
            self.ops.synchronize()?;
            Ok(())
        })();
        if let Err(err) = result {
            self.poisoned = true;
            return Err(err);
        }
        self.current_kv_granules = target_k;
        Ok(true)
    }

    /// Release all elastic scratch handles during Level-1 or Level-2 VMM sleep (zero host backup).
    /// Requires `current_kv_granules == 0` (caller must retract elastic KV first).
    pub(crate) fn sleep_unmap(&mut self) -> Result<u64> {
        if self.poisoned {
            return Err(invalid(
                "elastic scratch VMM state is poisoned; cannot enter sleep",
            ));
        }
        if self.sleeping {
            return Ok(0);
        }
        if self.current_kv_granules != 0 {
            return Err(Error::execution(
                ExecutionError::State,
                format!(
                    "elastic scratch VMM must retract to 0 KV granules before sleep (active={})",
                    self.current_kv_granules
                ),
            ));
        }
        self.ops.set_current()?;
        let mut reclaimed = 0u64;
        let mut unmapped_any = false;
        let result = (|| -> Result<()> {
            for idx in (0..self.handles.len()).rev() {
                if self.handles[idx] == 0 {
                    continue;
                }
                self.ops
                    .unmap(self.bindings[idx].scratch_va, VMM_GRANULE_BYTES)?;
                unmapped_any = true;
                let handle = self.handles[idx];
                self.handles[idx] = 0;
                self.ops.release_granule(handle)?;
                reclaimed = reclaimed.saturating_add(VMM_GRANULE_BYTES);
            }
            Ok(())
        })();
        if let Err(err) = result {
            if unmapped_any {
                self.poisoned = true;
            }
            return Err(err);
        }
        self.sleeping = true;
        Ok(reclaimed)
    }

    /// Recreate and remap all elastic handles at their home scratch VAs during staged VMM wake.
    /// Leaves `self.sleeping = true` until [`Self::commit_wake`] so cross-rank wake rollback works.
    pub(crate) fn wake_remap_staged(&mut self) -> Result<(u64, usize)> {
        if self.poisoned {
            return Err(invalid(
                "elastic scratch VMM state is poisoned; cannot wake",
            ));
        }
        if !self.sleeping {
            return Ok((0, 0));
        }
        self.ops.set_current()?;
        let mut created = 0usize;
        let result = (|| -> Result<()> {
            for idx in 0..self.bindings.len() {
                let handle = self.ops.create_granule(VMM_GRANULE_BYTES)?;
                let scratch_va = self.bindings[idx].scratch_va;
                if let Err(err) = self.ops.map(scratch_va, VMM_GRANULE_BYTES, handle) {
                    let _ = self.ops.release_granule(handle);
                    return Err(err);
                }
                self.handles[idx] = handle;
                created += 1;
                self.ops.set_scratch_access(scratch_va, VMM_GRANULE_BYTES)?;
                self.ops.zero(scratch_va, VMM_GRANULE_BYTES)?;
            }
            Ok(())
        })();
        if let Err(err) = result {
            let _ = self.rollback_wake_staged(created);
            return Err(err);
        }
        Ok((created as u64 * VMM_GRANULE_BYTES, created))
    }

    /// Roll back `created` handles staged by [`Self::wake_remap_staged`] on OOM or peer wake failure.
    pub(crate) fn rollback_wake_staged(&mut self, created: usize) -> Result<()> {
        if created == 0 {
            return Ok(());
        }
        let result = (|| -> Result<()> {
            self.ops.set_current()?;
            let _ = self.ops.synchronize();
            for idx in (0..created.min(self.handles.len())).rev() {
                let handle = self.handles[idx];
                if handle == 0 {
                    continue;
                }
                self.ops
                    .unmap(self.bindings[idx].scratch_va, VMM_GRANULE_BYTES)?;
                self.handles[idx] = 0;
                self.ops.release_granule(handle)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    pub(crate) fn commit_wake(&mut self) {
        self.sleeping = false;
        self.current_kv_granules = 0;
    }

    /// Unmap every live handle from its currently active VA and release it on teardown.
    pub(crate) fn destroy(&mut self) {
        if !self.sleeping {
            let _ = self.ops.set_current();
            for idx in (0..self.handles.len()).rev() {
                let handle = self.handles[idx];
                if handle == 0 {
                    continue;
                }
                let active_va = if idx < self.current_kv_granules {
                    self.bindings[idx]
                        .kv_va
                        .unwrap_or(self.bindings[idx].scratch_va)
                } else {
                    self.bindings[idx].scratch_va
                };
                let _ = self.ops.unmap(active_va, VMM_GRANULE_BYTES);
                let _ = self.ops.release_granule(handle);
                self.handles[idx] = 0;
            }
        }
        self.sleeping = true;
        self.poisoned = true;
    }
}

/// Thread-safe per-rank elastic VMM controller shared by `NativeResources`, `ExecutionManifest`,
/// and `RankVmmState` (VMM sleep/wake).
pub(crate) struct ElasticVmmController {
    config: ElasticKvConfig,
    current_k: AtomicUsize,
    poisoned: AtomicBool,
    engine: Mutex<ElasticVmmEngine<CudaVmmOps>>,
}

impl ElasticVmmController {
    pub(crate) fn new(
        config: ElasticKvConfig,
        engine: ElasticVmmEngine<CudaVmmOps>,
    ) -> Self {
        let current_k = AtomicUsize::new(engine.current_kv_granules());
        let poisoned = AtomicBool::new(engine.poisoned);
        Self {
            config,
            current_k,
            poisoned,
            engine: Mutex::new(engine),
        }
    }

    pub(crate) fn sleep_unmap(&self) -> Result<u64> {
        let mut engine = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let res = engine.sleep_unmap();
        if engine.poisoned {
            self.poisoned.store(true, Ordering::Release);
        }
        res
    }

    pub(crate) fn wake_remap_staged(&self) -> Result<(u64, usize)> {
        let mut engine = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let res = engine.wake_remap_staged();
        if engine.poisoned {
            self.poisoned.store(true, Ordering::Release);
        }
        res
    }

    pub(crate) fn rollback_wake_staged(&self, created: usize) -> Result<()> {
        let mut engine = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let res = engine.rollback_wake_staged(created);
        if engine.poisoned {
            self.poisoned.store(true, Ordering::Release);
        }
        res
    }

    pub(crate) fn commit_wake(&self) {
        let mut engine = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        engine.commit_wake();
        self.current_k.store(0, Ordering::Release);
    }

    pub(crate) fn destroy(&self) {
        let mut engine = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        engine.destroy();
        self.poisoned.store(true, Ordering::Release);
    }
}

impl ElasticVmmControl for ElasticVmmController {
    fn config(&self) -> &ElasticKvConfig {
        &self.config
    }

    fn current_kv_granules(&self) -> usize {
        self.current_k.load(Ordering::Acquire)
    }

    fn set_kv_granules(&self, target_k: usize) -> Result<bool> {
        // Zero-syscall, lock-free fast path when target already matches active state and
        // the engine has not been poisoned by an earlier partial remap failure.
        if !self.poisoned.load(Ordering::Acquire)
            && target_k == self.current_k.load(Ordering::Acquire)
        {
            return Ok(false);
        }
        let mut engine = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let res = engine.set_kv_granules(target_k);
        if engine.poisoned {
            self.poisoned.store(true, Ordering::Release);
        }
        let changed = res?;
        self.current_k
            .store(engine.current_kv_granules(), Ordering::Release);
        Ok(changed)
    }
}

impl super::NativeResources {
    /// Re-back eligible scratch allocations' elastic suffixes as independent 2 MiB CUDA VMM
    /// handles (mapped at their home scratch VAs with `k_kv = 0`) and install the per-rank
    /// [`ElasticVmmController`].
    pub(super) unsafe fn install_elastic_vmm(
        &mut self,
        geometry: &flare_selene::CacheGeometry,
        plan: &ElasticKvPlan,
        agreed: ElasticClusterAgreement,
    ) -> Result<()> {
        if plan.bindings.is_empty() || agreed.elastic_pages == 0 {
            return Ok(());
        }
        if agreed.max_granules > plan.bindings.len() {
            return Err(invalid(format!(
                "agreed elastic KV granules ({}) exceed local bindings ({})",
                agreed.max_granules,
                plan.bindings.len(),
            )));
        }
        let properties = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location {
                kind: 1,
                device: self.device,
            },
            windows: null_mut(),
            flags: [0; 8],
        };
        unsafe {
            self.driver.check(
                "cuCtxSetCurrent(install_elastic_vmm)",
                (self.driver.context_set)(self.context),
            )?;
            // Re-back each participating scratch allocation: unmap its monolithic startup handle,
            // remap the permanent static prefix `[0 .. permanent_bytes)` as one handle, and leave
            // `[permanent_bytes .. nbytes)` unmapped for `ElasticVmmEngine::initialize`.
            let mut sorted_allocs: Vec<(&String, &u64)> =
                plan.permanent_scratch_granules.iter().collect();
            sorted_allocs.sort_by(|a, b| a.0.cmp(b.0));
            for (alloc_name, &permanent_granules) in sorted_allocs {
                let Some(storage) = self.allocations.get_mut(alloc_name) else {
                    continue;
                };
                let total_granules = (storage.nbytes as u64) / VMM_GRANULE_BYTES;
                if permanent_granules >= total_granules {
                    continue;
                }
                let base_addr = storage.address;
                while let Some((addr, len)) = storage.mappings.pop() {
                    self.driver.check(
                        "cuMemUnmap(elastic_scratch_split)",
                        (self.driver.unmap)(addr, len),
                    )?;
                }
                let permanent_bytes = permanent_granules * VMM_GRANULE_BYTES;
                self.elastic_permanent_scratch
                    .insert(alloc_name.clone(), permanent_bytes);
                if permanent_bytes > 0 {
                    let mut physical = 0u64;
                    self.driver.check(
                        "cuMemCreate(elastic_scratch_static)",
                        (self.driver.physical_create)(
                            &mut physical,
                            permanent_bytes as usize,
                            &properties,
                            0,
                        ),
                    )?;
                    let mapped =
                        (self.driver.map)(base_addr, permanent_bytes as usize, 0, physical, 0);
                    (self.driver.physical_release)(physical);
                    self.driver
                        .check("cuMemMap(elastic_scratch_static)", mapped)?;
                    self.allocations
                        .get_mut(alloc_name)
                        .unwrap()
                        .mappings
                        .push((base_addr, permanent_bytes as usize));
                    self.grant_storage_access(alloc_name)?;
                    self.driver.check(
                        "cuMemsetD8_v2(elastic_scratch_static)",
                        (self.driver.zero)(base_addr, 0, permanent_bytes as usize),
                    )?;
                }
            }
        }
        let mut kv_plane_readers: HashMap<String, Vec<i32>> =
            HashMap::with_capacity(geometry.planes.len());
        for plane in &geometry.planes {
            let devices = self
                .peer_readers
                .get(&plane.address)
                .map(|readers| readers.iter().map(|&(_, dev)| dev).collect())
                .unwrap_or_else(|| vec![self.device]);
            kv_plane_readers.insert(plane.name.clone(), devices);
        }
        let ops = CudaVmmOps::new(
            self.driver.clone(),
            self.context,
            self.device,
            kv_plane_readers,
        );
        let engine = ElasticVmmEngine::initialize(ops, plan.bindings.clone())?;
        self.elastic_vmm = Some(Arc::new(ElasticVmmController::new(
            agreed.into_config(),
            engine,
        )));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_core::{
        cache_memory::Layout,
        format::{
            Allocation, Attribute, Blob, Context, CooperativeGridPolicy, Core, Function, Global,
            Graph, Memory, Module, Node, Reference, Relocation, RelocationKind, ValidatedBatchMemOp,
        },
        protobuf::wire,
    };
    use flare_selene::{CacheGeometry, Plane};
    use std::collections::BTreeSet;

    fn device_alloc(name: &str, address: u64, granules: u64) -> Allocation {
        Allocation {
            name: name.into(),
            nbytes: (granules * VMM_GRANULE_BYTES) as usize,
            alignment: VMM_GRANULE_BYTES as usize,
            file: None,
            data_spans: Vec::new(),
            sources: Vec::new(),
            relocations: Vec::new(),
            address: Some(address),
            memory: Memory::Device,
            sizing: None,
        }
    }

    fn exec_graph(name: &str, kind: &str) -> wire::ExecutionGraph {
        wire::ExecutionGraph {
            name: name.into(),
            kind: kind.into(),
            sampling_mode: "general".into(),
            batch_capacity: 1,
            token_capacity: 1,
            prefill_capacity: 0,
            packed_token_capacity: 1,
            estimated_duration_ns: 0,
            input_bindings: Vec::new(),
            output_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
            draft_tokens: None,
            confidence_width: 0,
            ..Default::default()
        }
    }

    #[test]
    fn wire_node_watermark_scanner_and_top_down_ordering_contiguous_pool0() {
        let pool0_addr = 0x10_0000_0000u64; // 571 granules = 1,142 MiB
        let dev27_addr = 0x11_0000_0000u64; // 4 granules = 8 MiB
        let dev31_addr = 0x11_1000_0000u64; // 4 granules = 8 MiB
        let peer_addr = 0x11_2000_0000u64; // peer-shared, must be excluded
        let weight_addr = 0x11_3000_0000u64; // payload-backed, must be excluded

        let mut weight_alloc = device_alloc("weights", weight_addr, 8);
        weight_alloc.file = Some("weights.bin".into());
        weight_alloc.data_spans = vec![[0, 64]];

        let core = Core {
            resources: HashMap::new(),
            architecture: [12, 0],
            allocations: vec![
                device_alloc("device-42", pool0_addr, 571),
                device_alloc("device-27", dev27_addr, 4),
                device_alloc("device-31", dev31_addr, 4),
                device_alloc("peer-buf", peer_addr, 8),
                weight_alloc,
            ],
            modules: vec![Module {
                name: "mod_global".into(),
                file: "m.cubin".into(),
                globals: vec![Global {
                    symbol: "g_ptr".into(),
                    file: "g.bin".into(),
                    nbytes: 8,
                    relocations: vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "device-42".into(),
                            offset: 0,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                }],
            }],
            functions: vec![
                Function {
                    id: 0,
                    module: "mod_normal".into(),
                    symbol: "k_normal".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                },
                Function {
                    id: 1,
                    module: "mod_global".into(),
                    symbol: "k_global".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                },
            ],
            graphs: vec![
                Graph {
                    name: "init".into(),
                    flags: 0,
                    resource: "g_init".into(),
                    node_count: 0,
                    edge_count: 0,
                    functions: vec![0],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                    allocations: vec![],
                    // Exported hwg < alloc_granules trusted directly (0 on init).
                    high_water_granules: vec![
                        ("device-42".into(), 0),
                        ("device-27".into(), 0),
                        ("device-31".into(), 0),
                    ],
                },
                Graph {
                    name: "decode_b1".into(),
                    flags: 0,
                    resource: "g_dec".into(),
                    node_count: 4,
                    edge_count: 0,
                    functions: vec![0],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                    allocations: vec!["device-42".into()],
                    // Exported marks pool0 as 571/571 whenever any kernel pointer touches it.
                    high_water_granules: vec![
                        ("device-42".into(), 571),
                        ("device-27".into(), 0),
                        ("device-31".into(), 0),
                    ],
                },
                Graph {
                    name: "vision_enc".into(),
                    flags: 0,
                    resource: "g_vis".into(),
                    node_count: 2,
                    edge_count: 0,
                    functions: vec![0],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                    allocations: vec![
                        "device-42".into(),
                        "device-27".into(),
                        "device-31".into(),
                    ],
                    high_water_granules: vec![
                        ("device-42".into(), 571),
                        ("device-27".into(), 4),
                        ("device-31".into(), 4),
                    ],
                },
                Graph {
                    name: "prefill18432".into(),
                    flags: 0,
                    resource: "g_pre".into(),
                    node_count: 1,
                    edge_count: 0,
                    functions: vec![0],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                    allocations: vec!["device-42".into()],
                    high_water_granules: vec![
                        ("device-42".into(), 571),
                        ("device-27".into(), 0),
                        ("device-31".into(), 0),
                    ],
                },
                Graph {
                    name: "prefill_global".into(),
                    flags: 0,
                    resource: "g_glob".into(),
                    node_count: 0,
                    edge_count: 0,
                    functions: vec![1],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                    allocations: vec![],
                    high_water_granules: vec![],
                },
            ],
            reservations: vec![],
            execution: Some(wire::Execution {
                abi_version: 6,
                max_active: 1,
                input_frame_bytes: 0,
                buffers: vec![],
                graphs: vec![
                    exec_graph("init", "init"),
                    exec_graph("decode_b1", "decode"),
                    exec_graph("vision_enc", "vision"),
                    exec_graph("prefill18432", "prefill"),
                    exec_graph("prefill_global", "prefill"),
                ],
                tuning_graphs: vec![],
                persistent_workers: vec![],
                async_transfers: vec![],
                completion_token_capacity: 8,
            }),
            context: Context::default(),
            events: vec![],
            external_extents: vec![],
            strided_initializers: vec![],
        };

        let mut peer_readers = HashMap::new();
        peer_readers.insert(peer_addr, vec![(0, 0), (1, 1)]);
        let eligible = find_eligible_scratch_allocations(&core, 0, &peer_readers, None);
        let eligible_names: Vec<&str> = eligible.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(eligible_names, vec!["device-27", "device-31", "device-42"]);

        // Simulate WireNode scanning on decode_b1:
        // - Copy touching 100 MiB
        // - Memset touching 150 MiB
        // - BatchMemOp touching 160 MiB
        // - Kernel inline 8-byte VA touching 171.64 MiB (179_978_240 bytes -> 86g; +4 MiB slack = 88g!)
        let mut dec_scan = GraphWatermarkScanner::new(&eligible);
        dec_scan.record_node(&Node::Copy {
            source: Reference {
                allocation: "device-42".into(),
                offset: 96 << 20,
            },
            destination: Reference {
                allocation: "device-42".into(),
                offset: 98 << 20,
            },
            nbytes: 2 << 20,
        });
        dec_scan.record_node(&Node::Memset {
            destination: Reference {
                allocation: "device-42".into(),
                offset: 148 << 20,
            },
            pitch: 1 << 20,
            value: 0,
            element_size: 4,
            width: 1 << 18,
            height: 2,
        });
        dec_scan.record_node(&Node::BatchMemOp {
            ops: vec![ValidatedBatchMemOp::Write64 {
                address: Reference {
                    allocation: "device-42".into(),
                    offset: 160 << 20,
                },
                value: 1,
                flags: 0,
            }],
            flags: 0,
        });
        let inline_va = pool0_addr + 179_978_240u64; // 171.64 MiB
        let mut arg_bytes = vec![0u8; 24];
        arg_bytes[8..16].copy_from_slice(&inline_va.to_le_bytes());
        dec_scan.record_node(&Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: arg_bytes,
                relocations: vec![Relocation {
                    offset: 0,
                    target: Reference {
                        allocation: "device-42".into(),
                        offset: 120 << 20,
                    },
                    kind: RelocationKind::Pointer,
                }],
            }],
            attributes: vec![Attribute {
                id: 0,
                value: Blob {
                    data: vec![],
                    relocations: vec![],
                },
            }],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        });

        // Vision touches pool0 up to 496 MiB (248g + 2g slack = 250g) + dev27 + dev31.
        let mut vis_scan = GraphWatermarkScanner::new(&eligible);
        vis_scan.record_node(&Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: vec![],
                relocations: vec![
                    Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "device-42".into(),
                            offset: 496 << 20,
                        },
                        kind: RelocationKind::Pointer,
                    },
                    Relocation {
                        offset: 8,
                        target: Reference {
                            allocation: "device-27".into(),
                            offset: 6 << 20,
                        },
                        kind: RelocationKind::Pointer,
                    },
                    Relocation {
                        offset: 16,
                        target: Reference {
                            allocation: "device-31".into(),
                            offset: 6 << 20,
                        },
                        kind: RelocationKind::Pointer,
                    },
                ],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        });

        // Prefill touches full pool0 (571g = 1,142 MiB; granule 570 starts at 570 * 2 MiB).
        let mut pre_scan = GraphWatermarkScanner::new(&eligible);
        pre_scan.record_node(&Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: vec![],
                relocations: vec![Relocation {
                    offset: 0,
                    target: Reference {
                        allocation: "device-42".into(),
                        offset: (570 * VMM_GRANULE_BYTES as usize) + 1024,
                    },
                    kind: RelocationKind::Pointer,
                }],
            }],
            attributes: vec![],
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        });

        let mut scanned_by_graph = HashMap::new();
        scanned_by_graph.insert("decode_b1".into(), dec_scan.finish());
        scanned_by_graph.insert("vision_enc".into(), vis_scan.finish());
        scanned_by_graph.insert("prefill18432".into(), pre_scan.finish());

        let plan = plan_elastic_scratch(
            &core,
            &eligible,
            &scanned_by_graph,
            DEFAULT_ELASTIC_SCRATCH_SLACK_BYTES,
        );
        // Exact DeepSeek-V4.1-Flash numbers (48 MiB decode slack):
        // pool0 static floor = 110g (220 MiB), reclaimable = 571 - 110 = 461g.
        // dev27 = 4g, dev31 = 4g -> total = 469 granules = 938 MiB!
        assert_eq!(plan.static_granules["device-42"], 110);
        assert_eq!(plan.static_granules["device-27"], 0);
        assert_eq!(plan.static_granules["device-31"], 0);
        assert_eq!(plan.slots.len(), 469);

        // Verify top-down ordering:
        // Vision/prefill graphs without an explicit partial exported HWG conservatively require
        // the full allocation (`alloc.granules`) when scanned > 0, so both `vision_enc` and
        // `prefill18432` require full `pool0` (`graph_max_kv_granules == 0` when pool0 is touched).
        // 1. dev31 and dev27 (needed by vision only, not prefill) come first (8 granules total).
        let first_names: BTreeSet<&str> = plan.slots[..8]
            .iter()
            .map(|s| s.alloc_name.as_str())
            .collect();
        assert_eq!(first_names, BTreeSet::from(["device-27", "device-31"]));
        // 2. pool0 high->low down to static floor (570 down to 110).
        for (offset, slot) in plan.slots[8..].iter().enumerate() {
            assert_eq!(slot.alloc_name, "device-42");
            assert_eq!(slot.granule_index, 570 - offset as u64);
        }
        // 3. Verify [0..mapped) of EVERY allocation is strictly contiguous for EVERY k in 0..=469!
        for k in 0..=plan.slots.len() {
            let mut unmapped_pool0: Vec<u64> = plan.slots[..k]
                .iter()
                .filter(|s| s.alloc_name == "device-42")
                .map(|s| s.granule_index)
                .collect();
            unmapped_pool0.sort_unstable();
            if let Some(&first_unmapped) = unmapped_pool0.first() {
                let expected: Vec<u64> = (first_unmapped..571).collect();
                assert_eq!(unmapped_pool0, expected, "pool0 non-contiguous at k={k}");
            }
        }

        // Verify per-graph max_kv_granules:
        // init = 469, decode_b1 = 469, vision_enc = 0 (touches dev27/dev31 + pool0),
        // prefill18432 = 8 (dev27/dev31 not needed by prefill; pool0 required in full!),
        // prefill_global (module global touches pool0) = 8!
        assert_eq!(plan.graph_max_kv_granules, vec![469, 469, 0, 8, 8]);

        // Verify cluster agreement clamp_min + encode/decode round-trip.
        let a0 = ElasticClusterAgreement {
            base_device_pages: 1000,
            elastic_pages: 500,
            max_granules: 4,
            pages_at_granules: vec![1000, 1100, 1250, 1400, 1500],
            safe_page_floor_from: vec![1000, 1080, 1200, 1380, 1500],
            graph_max_kv_granules: vec![4, 4, 2, 0, 0],
        };
        let a1 = ElasticClusterAgreement {
            base_device_pages: 1000,
            elastic_pages: 450,
            max_granules: 3,
            pages_at_granules: vec![1000, 1120, 1220, 1450],
            safe_page_floor_from: vec![1000, 1090, 1210, 1450],
            graph_max_kv_granules: vec![3, 3, 1, 0, 0],
        };
        let clamped = a0.clamp_min(&a1).unwrap();
        assert_eq!(clamped.max_granules, 3);
        assert_eq!(clamped.elastic_pages, 400); // min(1400, 1450) - 1000
        assert_eq!(clamped.pages_at_granules, vec![1000, 1100, 1220, 1400]);
        assert_eq!(clamped.safe_page_floor_from, vec![1000, 1080, 1200, 1380]);
        assert_eq!(clamped.graph_max_kv_granules, vec![3, 3, 1, 0, 0]);
        assert_eq!(
            ElasticClusterAgreement::decode(&clamped.encode()).unwrap(),
            clamped
        );
    }

    #[test]
    fn multi_plane_eight_plane_boundary_safety_base_elastic_and_host_vmm() {
        // Exact DeepSeek-V4.1-Flash 8 paged KV planes.
        let units = [18432u64, 4352, 18432, 4352, 18432, 4352, 36864, 8704];
        let planes: Vec<Plane> = units
            .iter()
            .enumerate()
            .map(|(i, &u)| Plane {
                name: format!("kv-plane-{i}"),
                address: 0x20_0000_0000u64 + (i as u64) * 0x1_0000_0000u64,
                unit_bytes: u,
            })
            .collect();
        let row = Plane {
            name: "state-rows".into(),
            address: 0x18_0000_0000u64,
            unit_bytes: 32 << 20,
        };
        let scratch_slots: Vec<ElasticScratchSlot> = (0..491u64)
            .map(|i| ElasticScratchSlot {
                alloc_name: "pool0".into(),
                alloc_base: 0x10_0000_0000u64,
                granule_index: 570 - i,
                scratch_va: 0x10_0000_0000u64 + (570 - i) * VMM_GRANULE_BYTES,
            })
            .collect();
        let scratch_plan = ElasticScratchPlan {
            eligible: vec![EligibleScratch {
                name: "pool0".into(),
                address: 0x10_0000_0000u64,
                nbytes: 571 * VMM_GRANULE_BYTES,
                granules: 571,
            }],
            static_granules: HashMap::from([("pool0".into(), 80)]),
            slots: scratch_slots,
            graph_max_kv_granules: vec![491, 320, 0],
        };

        let base_pages = 3000u64;
        let max_pages = 50_000u64;

        // Test both H == 0 (device-only) and H > 0 (--kv-cache-extend with mixed pinned/unpinned planes).
        for (host_pages, pinned_planes) in [
            (0u64, vec![false; 8]),
            (
                2000u64,
                vec![false, true, false, true, false, false, false, true],
            ),
        ] {
            let has_host = host_pages > 0;
            let elastic_pages = max_elastic_pages_for_budget(
                base_pages,
                max_pages,
                has_host,
                &planes,
                &pinned_planes,
                scratch_plan.slots.len() as u64,
            );
            assert!(elastic_pages > 5000, "expected substantial elastic pages, got {elastic_pages}");
            let plan = build_elastic_kv_plan(
                base_pages,
                elastic_pages,
                host_pages,
                &planes,
                &pinned_planes,
                &scratch_plan,
            )
            .unwrap();
            let k_used = plan.bindings.len();
            assert!(k_used <= scratch_plan.slots.len());
            assert_eq!(plan.pages_at_granules.len(), k_used + 1);
            assert_eq!(plan.safe_page_floor_from.len(), k_used + 1);
            assert_eq!(plan.pages_at_granules[0], base_pages as u32);
            assert_eq!(plan.safe_page_floor_from[0], base_pages as u32);
            assert_eq!(
                *plan.pages_at_granules.last().unwrap(),
                (base_pages + elastic_pages) as u32
            );

            // Monotonicity & strict zero-collision guarantee across ALL 8 planes and EVERY k.
            for k in 0..=k_used {
                if k > 0 {
                    assert!(plan.pages_at_granules[k] >= plan.pages_at_granules[k - 1]);
                    assert!(plan.safe_page_floor_from[k] >= plan.safe_page_floor_from[k - 1]);
                }
                assert!(plan.safe_page_floor_from[k] <= plan.pages_at_granules[k]);
                // Verify NO page < safe_page_floor_from[k] touches ANY unmapped elastic granule in bindings[k..].
                let safe_p = u64::from(plan.safe_page_floor_from[k]);
                for binding in &plan.bindings[k..] {
                    let kv_va = binding.kv_va.unwrap();
                    let p_name = binding.kv_plane.as_ref().unwrap();
                    let plane = planes.iter().find(|p| p.name == *p_name).unwrap();
                    let g_byte_start = kv_va - plane.address;
                    assert!(
                        safe_p * plane.unit_bytes <= g_byte_start,
                        "page < safe_page_floor_from[{k}] ({safe_p}) collides with unmapped granule at offset {g_byte_start} on {}",
                        plane.name
                    );
                }
                // Verify NO Host VMM page >= B + E touches ANY elastic granule in bindings[0..k_used]!
                if has_host {
                    let first_host_page = base_pages + elastic_pages;
                    for (p_idx, plane) in planes.iter().enumerate() {
                        if !pinned_planes[p_idx] {
                            assert!(
                                plan.elastic_end_granules[p_idx] * VMM_GRANULE_BYTES
                                    <= first_host_page * plane.unit_bytes,
                                "elastic granule collides with Host VMM page on {}",
                                plane.name
                            );
                        }
                    }
                }
            }

            // Verify ContinuationAlias layout on base_geometry confines ALL aliases to [0..B) and
            // SharedCachePlan::zero_ranges NEVER overlaps any unmapped elastic KV granule!
            let total_pages = base_pages + elastic_pages + host_pages;
            let base_geom = CacheGeometry {
                page_tokens: 64,
                page_capacity: base_pages,
                row_capacity: 12,
                row: row.clone(),
                planes: planes.clone(),
                placement: Default::default(),
                codec_fields: Vec::new(),
                snapshot_pages: Vec::new(),
            };
            let full_geom = CacheGeometry {
                page_capacity: total_pages,
                ..base_geom.clone()
            };
            let alignments = vec![VMM_GRANULE_BYTES; planes.len()];
            let mut layout = Layout::new(&base_geom, 4, &alignments, VMM_GRANULE_BYTES).unwrap();
            for alias in &layout.aliases {
                assert!(
                    u64::from(alias.end) <= base_pages,
                    "continuation alias {:?} escaped base_pages {base_pages}",
                    alias
                );
            }
            if has_host {
                layout
                    .append_post_elastic_chunks(
                        &full_geom,
                        &plan.elastic_end_granules,
                        &pinned_planes,
                    )
                    .unwrap();
            }
            let plane_nbytes: Vec<(String, usize)> = planes
                .iter()
                .map(|p| {
                    let bytes = (total_pages * p.unit_bytes).div_ceil(VMM_GRANULE_BYTES)
                        * VMM_GRANULE_BYTES;
                    (p.name.clone(), bytes as usize)
                })
                .collect();
            let physical = layout.physical_plan(&full_geom, &plane_nbytes, None);
            for binding in &plan.bindings {
                let kv_start = binding.kv_va.unwrap();
                let kv_end = kv_start + VMM_GRANULE_BYTES;
                for &(z_addr, z_len) in &physical.zero_ranges {
                    let z_end = z_addr + z_len as u64;
                    assert!(
                        z_end <= kv_start || kv_end <= z_addr,
                        "SharedCachePlan zero_range [{z_addr:#x}..{z_end:#x}) overlaps unmapped elastic KV granule [{kv_start:#x}..{kv_end:#x})"
                    );
                }
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum MockOp {
        SetCurrent,
        Create(u64),
        Release(u64),
        Map(u64, u64, u64),
        Unmap(u64, u64),
        AccessScratch(u64),
        AccessKv(u64),
        Zero(u64),
        Sync,
    }

    struct MockVmmOps {
        next_handle: u64,
        live_handles: HashMap<u64, Option<u64>>, // handle -> currently mapped VA (at most ONE!)
        mapped_vas: HashMap<u64, u64>,           // va -> handle
        log: Vec<MockOp>,
        fail_create_after: Option<usize>,
        fail_map_after: Option<usize>,
        creates_done: usize,
        maps_done: usize,
    }

    impl MockVmmOps {
        fn new() -> Self {
            Self {
                next_handle: 1,
                live_handles: HashMap::new(),
                mapped_vas: HashMap::new(),
                log: Vec::new(),
                fail_create_after: None,
                fail_map_after: None,
                creates_done: 0,
                maps_done: 0,
            }
        }
    }

    impl VmmOps for MockVmmOps {
        fn set_current(&mut self) -> Result<()> {
            self.log.push(MockOp::SetCurrent);
            Ok(())
        }
        fn create_granule(&mut self, bytes: u64) -> Result<u64> {
            assert_eq!(bytes, VMM_GRANULE_BYTES);
            if self
                .fail_create_after
                .is_some_and(|limit| self.creates_done >= limit)
            {
                return Err(Error::execution(
                    ExecutionError::State,
                    "simulated CUDA_ERROR_OUT_OF_MEMORY",
                ));
            }
            self.creates_done += 1;
            let h = self.next_handle;
            self.next_handle += 1;
            self.live_handles.insert(h, None);
            self.log.push(MockOp::Create(h));
            Ok(h)
        }
        fn release_granule(&mut self, handle: u64) -> Result<()> {
            let mapped = self
                .live_handles
                .remove(&handle)
                .expect("release of unknown handle");
            assert!(
                mapped.is_none(),
                "handle {handle} released while still mapped at {mapped:?}"
            );
            self.log.push(MockOp::Release(handle));
            Ok(())
        }
        fn map(&mut self, va: u64, bytes: u64, handle: u64) -> Result<()> {
            assert_eq!(bytes, VMM_GRANULE_BYTES);
            if self
                .fail_map_after
                .is_some_and(|limit| self.maps_done >= limit)
            {
                return Err(Error::execution(
                    ExecutionError::State,
                    "simulated cuMemMap failure",
                ));
            }
            self.maps_done += 1;
            // CRITICAL Driver 615.71.x invariant: NEVER mapped at two VAs simultaneously!
            let slot = self
                .live_handles
                .get_mut(&handle)
                .expect("map of unknown handle");
            assert!(
                slot.is_none(),
                "Driver 615.71.x violation: handle {handle} already mapped at {:?}, attempted dual-map at {va:#x}",
                *slot
            );
            assert!(
                !self.mapped_vas.contains_key(&va),
                "VA {va:#x} already mapped"
            );
            *slot = Some(va);
            self.mapped_vas.insert(va, handle);
            self.log.push(MockOp::Map(va, bytes, handle));
            Ok(())
        }
        fn unmap(&mut self, va: u64, bytes: u64) -> Result<()> {
            assert_eq!(bytes, VMM_GRANULE_BYTES);
            let handle = self.mapped_vas.remove(&va).expect("unmap of unmapped VA");
            let slot = self.live_handles.get_mut(&handle).unwrap();
            assert_eq!(*slot, Some(va));
            *slot = None;
            self.log.push(MockOp::Unmap(va, bytes));
            Ok(())
        }
        fn set_scratch_access(&mut self, va: u64, bytes: u64) -> Result<()> {
            assert_eq!(bytes, VMM_GRANULE_BYTES);
            assert!(self.mapped_vas.contains_key(&va));
            self.log.push(MockOp::AccessScratch(va));
            Ok(())
        }
        fn set_kv_access(&mut self, va: u64, bytes: u64, _plane: Option<&str>) -> Result<()> {
            assert_eq!(bytes, VMM_GRANULE_BYTES);
            assert!(self.mapped_vas.contains_key(&va));
            self.log.push(MockOp::AccessKv(va));
            Ok(())
        }
        fn zero(&mut self, va: u64, bytes: u64) -> Result<()> {
            assert_eq!(bytes, VMM_GRANULE_BYTES);
            assert!(self.mapped_vas.contains_key(&va));
            self.log.push(MockOp::Zero(va));
            Ok(())
        }
        fn synchronize(&mut self) -> Result<()> {
            self.log.push(MockOp::Sync);
            Ok(())
        }
    }

    fn mock_bindings(count: usize) -> Vec<ElasticGranuleBinding> {
        (0..count)
            .map(|i| ElasticGranuleBinding {
                scratch_alloc: "pool0".into(),
                scratch_va: 0x1000_0000 + (i as u64) * VMM_GRANULE_BYTES,
                kv_plane: Some("kv0".into()),
                kv_va: Some(0x2000_0000 + (i as u64) * VMM_GRANULE_BYTES),
            })
            .collect()
    }

    #[test]
    fn vmm_engine_zero_syscall_fast_paths_driver_615_invariants_and_poison() {
        let bindings = mock_bindings(4);
        let mut engine = ElasticVmmEngine::initialize(MockVmmOps::new(), bindings.clone()).unwrap();
        assert_eq!(engine.current_kv_granules(), 0);
        assert_eq!(engine.max_granules(), 4);

        // Zero-syscall fast path at startup (k_kv == 0).
        let before_noop = engine.ops().log.len();
        assert!(!engine.set_kv_granules(0).unwrap());
        assert_eq!(engine.ops().log.len(), before_noop);

        // Grow 0 -> 3: verify ALL 3 unmaps precede ALL 3 maps + access grants.
        let before_grow = engine.ops().log.len();
        assert!(engine.set_kv_granules(3).unwrap());
        assert_eq!(engine.current_kv_granules(), 3);
        let grow_ops = &engine.ops().log[before_grow..];
        let last_unmap = grow_ops
            .iter()
            .rposition(|op| matches!(op, MockOp::Unmap(..)))
            .unwrap();
        let first_map = grow_ops
            .iter()
            .position(|op| matches!(op, MockOp::Map(..)))
            .unwrap();
        assert!(
            last_unmap < first_map,
            "all cuMemUnmap must precede cuMemMap: {grow_ops:?}"
        );
        // Handle 0..3 at kv_va, handle 3 still at scratch_va.
        for i in 0..3 {
            assert!(engine.ops().mapped_vas.contains_key(&bindings[i].kv_va.unwrap()));
            assert!(!engine.ops().mapped_vas.contains_key(&bindings[i].scratch_va));
        }
        assert!(engine.ops().mapped_vas.contains_key(&bindings[3].scratch_va));

        // Zero-syscall steady-state fast path at k_kv == 3.
        let before_steady = engine.ops().log.len();
        assert!(!engine.set_kv_granules(3).unwrap());
        assert_eq!(engine.ops().log.len(), before_steady);

        // Shrink 3 -> 1: verify ALL 2 unmaps precede ALL 2 maps + scratch access grants.
        let before_shrink = engine.ops().log.len();
        assert!(engine.set_kv_granules(1).unwrap());
        assert_eq!(engine.current_kv_granules(), 1);
        let shrink_ops = &engine.ops().log[before_shrink..];
        let last_unmap = shrink_ops
            .iter()
            .rposition(|op| matches!(op, MockOp::Unmap(..)))
            .unwrap();
        let first_map = shrink_ops
            .iter()
            .position(|op| matches!(op, MockOp::Map(..)))
            .unwrap();
        assert!(last_unmap < first_map);

        // Simulated map failure poisons the engine and fails closed on subsequent calls.
        let mut fail_ops = MockVmmOps::new();
        fail_ops.fail_map_after = Some(4); // 4 maps succeed during initialize, 5th fails on grow.
        let mut poisoned_engine = ElasticVmmEngine::initialize(fail_ops, bindings).unwrap();
        assert!(poisoned_engine.set_kv_granules(2).is_err());
        assert!(poisoned_engine.is_poisoned());
        assert!(poisoned_engine.set_kv_granules(0).is_err());
    }

    #[test]
    fn vmm_engine_sleep_wake_retract_and_oom_rollback() {
        let bindings = mock_bindings(4);
        let mut engine = ElasticVmmEngine::initialize(MockVmmOps::new(), bindings.clone()).unwrap();

        // Grow to k = 2; sleep_unmap MUST reject while k_kv > 0.
        assert!(engine.set_kv_granules(2).unwrap());
        assert!(engine.sleep_unmap().is_err());
        assert!(!engine.is_sleeping());

        // Retract to k = 0, then enter Level-1/2 sleep (0 host backup, all handles released).
        assert!(engine.set_kv_granules(0).unwrap());
        let reclaimed = engine.sleep_unmap().unwrap();
        assert_eq!(reclaimed, 4 * VMM_GRANULE_BYTES);
        assert!(engine.is_sleeping());
        assert!(engine.ops().live_handles.is_empty());
        assert!(engine.ops().mapped_vas.is_empty());
        // Cannot remap while sleeping.
        assert!(engine.set_kv_granules(1).is_err());

        // Simulate OOM on the 3rd handle during staged wake: must cleanly roll back handles 0..2
        // without poisoning so a subsequent wake retry succeeds!
        engine.ops.fail_create_after = Some(engine.ops.creates_done + 2);
        assert!(engine.wake_remap_staged().is_err());
        assert!(!engine.is_poisoned());
        assert!(engine.is_sleeping());
        assert!(engine.ops().live_handles.is_empty());
        assert!(engine.ops().mapped_vas.is_empty());

        // Retry wake without OOM: all 4 handles recreated, mapped at scratch VA, zeroed.
        engine.ops.fail_create_after = None;
        let (restored, created) = engine.wake_remap_staged().unwrap();
        assert_eq!(restored, 4 * VMM_GRANULE_BYTES);
        assert_eq!(created, 4);
        engine.commit_wake();
        assert!(!engine.is_sleeping());
        assert_eq!(engine.current_kv_granules(), 0);
        for b in &bindings {
            assert!(engine.ops().mapped_vas.contains_key(&b.scratch_va));
        }

        // Post-wake grow and teardown cleanly release every handle.
        assert!(engine.set_kv_granules(4).unwrap());
        engine.destroy();
        assert!(engine.ops().live_handles.is_empty());
        assert!(engine.ops().mapped_vas.is_empty());
    }

    #[test]
    fn m6_four_byte_aligned_va_scan_and_prefill_fallback_slack() {
        let pool0_base = 0x10_0000_0000u64;
        let pool0_granules = 256u64; // 512 MiB
        let pool0 = device_alloc("device-42", pool0_base, pool0_granules);
        let eligible = vec![EligibleScratch {
            name: "device-42".into(),
            address: pool0_base,
            nbytes: pool0_granules * VMM_GRANULE_BYTES,
            granules: pool0_granules,
        }];

        // Pack a 4-byte i32 followed immediately by a 64-bit pointer into `pool0` at offset
        // 100 MiB (50g). Byte offset 4..12 is 4-byte aligned, NOT 8-byte aligned!
        let mut blob_bytes = Vec::new();
        blob_bytes.extend_from_slice(&42i32.to_le_bytes());
        let inline_va = pool0_base + (100u64 << 20);
        blob_bytes.extend_from_slice(&inline_va.to_le_bytes());
        blob_bytes.extend_from_slice(&0u32.to_le_bytes());
        let kernel = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: blob_bytes,
                relocations: Vec::new(),
            }],
            attributes: Vec::new(),
            cooperative_grid_policy: CooperativeGridPolicy::Unspecified,
        };

        let mut scanner = GraphWatermarkScanner::new(&eligible);
        scanner.record_node(&kernel);
        let scanned = scanner.finish();
        assert_eq!(
            scanned.get("device-42").copied(),
            Some((100u64 << 20) + 1),
            "4-byte-aligned 8-byte window must catch VA after odd i32 arg"
        );

        // Both decode and prefill have exported full-allocation HWG (fallback path).
        // Decode uses `slack_bytes` (4 MiB -> ceil((100M+1+4M)/2M) = 53g);
        // Prefill uses `max(slack_bytes, 32 MiB)` (32 MiB -> ceil((100M+1+32M)/2M) = 67g).
        let decode_g = Graph {
            name: "decode".into(),
            flags: 0,
            resource: "g_dec".into(),
            node_count: 1,
            edge_count: 0,
            functions: Vec::new(),
            min_compute_sms: 0,
            max_cluster_size: 0,
            allocations: vec!["device-42".into()],
            high_water_granules: vec![("device-42".into(), pool0_granules)],
        };
        let mut prefill_g = decode_g.clone();
        prefill_g.name = "prefill256".into();

        let core = Core {
            resources: HashMap::new(),
            architecture: [12, 0],
            reservations: Vec::new(),
            allocations: vec![pool0],
            modules: Vec::new(),
            functions: Vec::new(),
            graphs: vec![decode_g, prefill_g],
            execution: Some(wire::Execution {
                graphs: vec![
                    exec_graph("decode", "decode"),
                    exec_graph("prefill256", "prefill"),
                ],
                ..Default::default()
            }),
            context: Context::default(),
            events: Vec::new(),
            external_extents: Vec::new(),
            strided_initializers: Vec::new(),
        };

        let mut scanned_by_graph = HashMap::new();
        scanned_by_graph.insert("decode".into(), scanned.clone());
        scanned_by_graph.insert("prefill256".into(), scanned);

        let plan = plan_elastic_scratch(
            &core,
            &eligible,
            &scanned_by_graph,
            DEFAULT_ELASTIC_SCRATCH_SLACK_BYTES,
        );
        // Decode static floor: ceil((100 MiB + 1 + 48 MiB) / 2 MiB) = 75g.
        assert_eq!(plan.static_granules["device-42"], 75);
        assert_eq!(plan.slots.len(), (256 - 75) as usize);
        // Decode can reclaim all 181g; prefill without an explicit partial exported HWG
        // conservatively requires full pool0 (`max_k = 0`) so wide tail tensors can never Xid 31.
        assert_eq!(plan.graph_max_kv_granules[0], 181);
        assert_eq!(plan.graph_max_kv_granules[1], 0);
    }

    #[test]
    fn b3_cluster_agreement_asymmetric_base_and_clamped_bindings_invariant() {
        let strides: [u64; 8] = [18_432, 4_352, 18_432, 4_352, 36_864, 8_704, 36_864, 8_704];
        let planes: Vec<Plane> = strides
            .iter()
            .enumerate()
            .map(|(i, &unit)| Plane {
                name: format!("kv_plane_{i}"),
                address: 0x20_0000_0000 + (i as u64) * 0x1000_0000,
                unit_bytes: unit,
            })
            .collect();
        let pinned = vec![false; 8];
        let mk_scratch = |slot_count: usize| ElasticScratchPlan {
            eligible: vec![EligibleScratch {
                name: "device-42".into(),
                address: 0x10_0000_0000,
                nbytes: (slot_count as u64 + 88) * VMM_GRANULE_BYTES,
                granules: slot_count as u64 + 88,
            }],
            static_granules: HashMap::from([("device-42".into(), 88)]),
            slots: (0..slot_count)
                .map(|i| {
                    let g = (slot_count as u64 + 88 - 1) - i as u64;
                    ElasticScratchSlot {
                        alloc_name: "device-42".into(),
                        alloc_base: 0x10_0000_0000,
                        granule_index: g,
                        scratch_va: 0x10_0000_0000 + g * VMM_GRANULE_BYTES,
                    }
                })
                .collect(),
            graph_max_kv_granules: vec![slot_count, slot_count / 2, 0],
        };

        // Asymmetric startup VRAM: host 0 has base=1600, host 1 has base=1200.
        // Agreeing on cluster_base = min(1600, 1200) = 1200 BEFORE building local plans allows
        // `clamp_min` to succeed cleanly even when scratch slot counts also differ (400 vs 320).
        let agreed_base = 1600u64.min(1200u64);
        for &host_pages in &[0u64, 1000u64] {
            let s0 = mk_scratch(400);
            let s1 = mk_scratch(320);
            let e0 = max_elastic_pages_for_budget(
                agreed_base,
                agreed_base + 10_000,
                host_pages > 0,
                &planes,
                &pinned,
                s0.slots.len() as u64,
            );
            let e1 = max_elastic_pages_for_budget(
                agreed_base,
                agreed_base + 10_000,
                host_pages > 0,
                &planes,
                &pinned,
                s1.slots.len() as u64,
            );
            // Match `memory.rs`: agree on `raw_cluster_device_pages = min(B + e0, B + e1)` across
            // hosts BEFORE materializing per-host plans for `agree.elastic_kv` so trailing Host-VMM
            // boundary granules at `B + E` match across all hosts!
            let cluster_elastic = e0.min(e1);
            let p0 = build_elastic_kv_plan(
                agreed_base,
                cluster_elastic,
                host_pages,
                &planes,
                &pinned,
                &s0,
            )
            .unwrap();
            let p1 = build_elastic_kv_plan(
                agreed_base,
                cluster_elastic,
                host_pages,
                &planes,
                &pinned,
                &s1,
            )
            .unwrap();
            let a0 = ElasticClusterAgreement::from_plan(&p0);
            let a1 = ElasticClusterAgreement::from_plan(&p1);
            let cluster = a0.clamp_min(&a1).unwrap();
            assert_eq!(cluster.base_device_pages, agreed_base as u32);
            assert!(cluster.max_granules <= p0.bindings.len());
            assert!(cluster.max_granules <= p1.bindings.len());

            // Verify per-rank rebuild with the cluster-agreed elastic page count matches
            // `cluster.max_granules <= rebuilt.bindings.len()` on BOTH hosts for both H == 0 and H > 0!
            let agreed_rebuilt0 = build_elastic_kv_plan(
                u64::from(cluster.base_device_pages),
                u64::from(cluster.elastic_pages),
                host_pages,
                &planes,
                &pinned,
                &s0,
            )
            .unwrap();
            let agreed_rebuilt1 = build_elastic_kv_plan(
                u64::from(cluster.base_device_pages),
                u64::from(cluster.elastic_pages),
                host_pages,
                &planes,
                &pinned,
                &s1,
            )
            .unwrap();
            assert!(
                cluster.max_granules <= agreed_rebuilt0.bindings.len(),
                "host_pages={host_pages}: cluster.max_granules={} > agreed_rebuilt0.bindings={}",
                cluster.max_granules,
                agreed_rebuilt0.bindings.len()
            );
            assert!(
                cluster.max_granules <= agreed_rebuilt1.bindings.len(),
                "host_pages={host_pages}: cluster.max_granules={} > agreed_rebuilt1.bindings={}",
                cluster.max_granules,
                agreed_rebuilt1.bindings.len()
            );

            // Also verify `clamp_elastic_pages` truncation invariants directly AND when
            // `max_elastic_for_cluster` caps elastic pages before `clamp_min` (matching `memory.rs`).
            let cap_elastic = (cluster.elastic_pages / 2).max(1);
            let mut clamped = cluster.clone();
            clamped.clamp_elastic_pages(cap_elastic);
            assert!(clamped.elastic_pages <= cap_elastic);
            assert_eq!(clamped.pages_at_granules.len(), clamped.max_granules + 1);
            assert_eq!(clamped.safe_page_floor_from.len(), clamped.max_granules + 1);
            assert!(
                clamped
                    .graph_max_kv_granules
                    .iter()
                    .all(|&g| g <= clamped.max_granules)
            );
            for k in 1..=clamped.max_granules {
                assert!(clamped.pages_at_granules[k] >= clamped.pages_at_granules[k - 1]);
                assert!(clamped.safe_page_floor_from[k] >= clamped.safe_page_floor_from[k - 1]);
                assert!(clamped.safe_page_floor_from[k] <= clamped.pages_at_granules[k]);
            }
            if host_pages == 0 {
                let rebuilt0 = build_elastic_kv_plan(
                    u64::from(clamped.base_device_pages),
                    u64::from(clamped.elastic_pages),
                    0,
                    &planes,
                    &pinned,
                    &s0,
                )
                .unwrap();
                assert!(clamped.max_granules <= rebuilt0.bindings.len());
            } else {
                // With H > 0, `memory.rs` caps `rank_elastic <= max_elastic_for_cluster` BEFORE
                // `agree.elastic_kv` so trailing boundary granules at `B + cap_elastic` move to
                // Host VMM consistently on every host.
                let c0 = build_elastic_kv_plan(
                    agreed_base,
                    u64::from(cap_elastic),
                    host_pages,
                    &planes,
                    &pinned,
                    &s0,
                )
                .unwrap();
                let c1 = build_elastic_kv_plan(
                    agreed_base,
                    u64::from(cap_elastic),
                    host_pages,
                    &planes,
                    &pinned,
                    &s1,
                )
                .unwrap();
                let ca = ElasticClusterAgreement::from_plan(&c0)
                    .clamp_min(&ElasticClusterAgreement::from_plan(&c1))
                    .unwrap();
                assert!(ca.max_granules <= c0.bindings.len());
                assert!(ca.max_granules <= c1.bindings.len());
            }
        }
    }
}
