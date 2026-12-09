/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Fixed-capacity graph execution over two pinned transport frames.

mod lazy_graphs;
mod manifest;
pub(crate) use manifest::valid_packed_prefill_geometry;
mod parallel;
mod rank_stream;
mod ranks;
mod readiness;
pub use readiness::{MAX_READINESS_INTERVALS, ReadinessIntervals};
pub mod rendezvous;
#[cfg(feature = "roce")]
pub mod roce;
pub mod roce_fabric;
mod threaded;
pub use rank_stream::RankStream;
pub use ranks::RankPeers;
mod transport;
#[cfg(any(all(target_arch = "aarch64", target_os = "linux"), target_arch = "x86_64"))]
pub(crate) use transport::host_wait;
pub(crate) use transport::validate_speculative_survival;
mod worker;
pub use parallel::{TensorParallelExecutor, serve_rank};
pub(crate) use ranks::RankExecutor;
pub use transport::{
    CompletionRecord, CompletionRecords, ExecutionTiming, FrameCompletion, GraphExecutor,
    PromptLogprobs, TokenLogprobs, TokenVector, Upload,
};
pub use worker::{ExecutionWorker, OwnedUpload};

#[cfg(test)]
mod tests;

pub use lazy_graphs::{
    COMPACT_LAZY_SPEC_CACHE_SLOTS, COMPACT_LAZY_SPEC_GRAPH_THRESHOLD,
    DEFAULT_LAZY_PREFILL_CACHE_SLOTS, DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB,
    DEFAULT_LAZY_SPEC_CACHE_SLOTS, DEFAULT_LAZY_SPEC_COLD_PENALTY_US,
    DEFAULT_LAZY_SPEC_SLOT_CAP_MIB, HOT_ONLY_MIN_SPEC_GRAPHS, LAZY_ASYNC_DESTROY_ENV,
    LAZY_EAGER_TERMINAL_PREFILL_ENV, LAZY_PREFILL_CACHE_SLOTS_ENV, LAZY_PREFILL_GRAPHS_ENV,
    LAZY_PREFILL_SLOT_CAP_MIB_ENV, LAZY_PREWARM_PREFILL_ENV, LAZY_SPEC_CACHE_SLOTS_ENV,
    LAZY_SPEC_COLD_PENALTY_US_ENV, LAZY_SPEC_GRAPHS_ENV, LAZY_SPEC_MAX_EAGER_BATCH_ENV,
    LAZY_SPEC_SLOT_CAP_MIB_ENV, LAZY_SPEC_SMART_EVICT_ENV, LazyGraphTemplate, LazySpecPolicy,
    MAX_LAZY_PREFILL_CACHE_SLOTS, MIN_LAZY_PREFILL_CACHE_SLOTS, PREUPLOAD_PREFILL_GRAPHS_ENV,
};
#[cfg_attr(not(feature = "runtime-core"), allow(unused_imports))]
pub(crate) use lazy_graphs::{
    DeferredDestroyer, LazyGraphCache, LazyGraphSpec, lazy_async_destroy_enabled,
    lazy_eager_terminal_prefill, lazy_graph_reserve_bytes_with_cap, lazy_prefill_cache_slots,
    lazy_prefill_graphs_enabled, lazy_prefill_slot_cap_mib, lazy_prewarm_prefill_enabled,
    lazy_spec_cache_slots_for, lazy_spec_cold_penalty_ns, lazy_spec_policy,
    lazy_spec_reserve_bytes_with_cap, lazy_spec_slot_cap_mib, lazy_spec_smart_evict_enabled,
    preupload_prefill_graphs_enabled, select_deferred_graphs_with_variants,
    spec_evict_priority_for_batch,
};
pub use manifest::{
    ABI_VERSION, BufferDescriptor, CollectiveHealth, Dtype, ExecutionManifest,
    GraphDescriptor, TuningGraphDescriptor, TunedBinding, GraphKind, PersistentWorkerControl,
    PersistentWorkerDescriptor, PersistentWorkerReader, PersistentWorkerSnapshot, PrefixAllocation,
    InputBinding, LOGPROB_FIELDS, LOGPROB_PAIR_FIELDS, DEFAULT_COMPLETION_TOKEN_CAPACITY,
    COMPLETION_METADATA_FIELDS, resolve_completion_token_capacity,
    MAX_TOP_LOGPROBS, MAX_LOGPROB_TOKEN_IDS, PROMPT_FIELDS, REQUEST_LANES, SamplingMode,
    WorkerState,
};

/// Debug A/B (DeepSeek decode-corruption hunt, flare#193): `FLARE_SINGLE_SUBMISSION=1` keeps at most one
/// generation submission in flight, disabling the two-frame CPU/GPU overlap introduced in bce032c.
pub(crate) fn single_submission() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var_os("FLARE_SINGLE_SUBMISSION").is_some_and(|v| v != "0" && !v.is_empty())
    })
}
