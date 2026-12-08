/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! A model core owns a disjoint resource bundle for every tensor-parallel rank.

use super::{
    AuthorizedCore, LoadOptions, NativeResources,
    format::{Memory, Core, Reservation, invalid},
    payload::Files,
    protection::AuthorizedKind,
    protection::FilesRef,
    protobuf,
};
use crate::{Result, execution::ExecutionManifest, startup::StartupProgress};
use blake2::{Blake2b, Digest, digest::consts::U32};
use std::{collections::HashSet, num::NonZeroU64, thread};

pub struct NativeModel {
    core_envelope_digest: [u8; 32],
    pub(super) ranks: Vec<NativeResources>,
    _core_files: Vec<std::sync::Arc<std::fs::File>>,
    pub(super) server_config: serde_json::Value,
    engram: Vec<(std::sync::Arc<crate::engram::Shared>, usize)>,
    pub(super) offload: flare_selene::offload::Startup,
    copy_gate: Option<std::sync::Arc<crate::offload::CopyEngineGate>>,
    gpu_codec_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    cluster: Option<ClusterRank>,
    roce: Vec<Option<RoceSpec>>,
    #[cfg(feature = "server")]
    preloaded_frontend: Option<crate::server::PreloadedFrontend>,
}

/// The rank this host serves of a model whose ranks run on separate hosts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClusterRank {
    pub world: usize,
    pub rank: usize,
    /// Names the export; every host must load the same one.
    pub export_id: String,
}

/// A RoCEnante transport a rank's graphs launch: the pinned region and device counters (restored
/// at these addresses and zeroed), the transport geometry the kernels were compiled for, and the
/// HCAs and per-peer rails preparation verified.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoceSpec {
    pub proxy_abi: u32,
    pub world: usize,
    pub rank: usize,
    pub region_address: u64,
    pub region_bytes: u64,
    pub counters_address: u64,
    pub counters_bytes: u64,
    pub slot_bytes: u64,
    pub pipe_bytes: u64,
    /// Per-rank capacity of the variable-length all-gather area (0 without one).
    pub varlen_bytes: u64,
    pub ctrl_offset: u64,
}

fn roce_spec(
    wire: protobuf::wire::RoceTransport,
    core: &super::format::Core,
) -> Result<RoceSpec> {
    let spec = RoceSpec {
        proxy_abi: wire.proxy_abi,
        world: wire.world as usize,
        rank: wire.rank as usize,
        region_address: wire.region_address,
        region_bytes: wire.region_bytes,
        counters_address: wire.counters_address,
        counters_bytes: wire.counters_bytes,
        slot_bytes: wire.slot_bytes,
        pipe_bytes: wire.pipe_bytes,
        varlen_bytes: wire.varlen_bytes,
        ctrl_offset: wire.ctrl_offset,
    };
    let within = |address: u64, nbytes: u64, memory: super::format::Memory| {
        core.allocations.iter().any(|a| {
            std::mem::discriminant(&a.memory) == std::mem::discriminant(&memory)
                && a.address.is_some_and(|base| {
                    base <= address
                        && address
                            .checked_add(nbytes)
                            .is_some_and(|end| end <= base + a.nbytes as u64)
                })
        })
    };
    if !(2..=16).contains(&spec.world) || spec.rank >= spec.world {
        return Err(invalid("RoCE transport geometry is inconsistent"));
    }
    if spec.region_bytes == 0
        || spec
            .ctrl_offset
            .checked_add(4096)
            .is_none_or(|end| end > spec.region_bytes)
        || !within(
            spec.region_address,
            spec.region_bytes,
            super::format::Memory::MappedHost,
        )
        || !within(
            spec.counters_address,
            spec.counters_bytes,
            super::format::Memory::Device,
        )
    {
        return Err(invalid(
            "RoCE transport memory must lie in the rank's mapped host and device allocations",
        ));
    }
    Ok(spec)
}

fn validate_persistent_worker_topology(
    cores: &[Core],
    cluster: Option<&ClusterRank>,
) -> Result<()> {
    let has_worker = cores.iter().any(|core| {
        core.execution
            .as_ref()
            .is_some_and(|execution| !execution.persistent_workers.is_empty())
    });
    if has_worker && (cores.len() > 1 || cluster.is_some()) {
        return Err(invalid(
            "persistent workers are only supported on single-rank cores",
        ));
    }
    Ok(())
}

/// Returns true only when every distinct pair of local GPUs has pairwise NVLink P2P access.
/// Falls back to `false` (treat as PCIe) when fewer than two ranks are local or NVML cannot
/// confirm NVLink connectivity.
fn all_nvlink_p2p(pci_bus_ids: &[String]) -> bool {
    if pci_bus_ids.len() < 2 {
        return false;
    }
    let Ok(nvml) = crate::nvml::Nvml::load() else {
        return false;
    };
    let mut handles = Vec::with_capacity(pci_bus_ids.len());
    for bus_id in pci_bus_ids {
        let Ok(c_bus_id) = std::ffi::CString::new(bus_id.as_str()) else {
            return false;
        };
        let Ok(handle) = nvml.device_by_pci_bus_id(&c_bus_id) else {
            return false;
        };
        handles.push(handle);
    }
    for i in 0..handles.len() {
        for j in (i + 1)..handles.len() {
            if nvml.device_p2p_status(handles[i], handles[j], crate::nvml::P2P_CAPS_INDEX_NVLINK)
                != Some(Ok(crate::nvml::P2P_STATUS_OK))
            {
                return false;
            }
        }
    }
    true
}

/// Decides whether `CopyEngineGate` is required and whether single-host PCIe multi-rank
/// kernel peer-access graphs must be gated alongside Copy Engine `Node::Copy(Memory::Peer)` graphs.
fn copy_gate_policy(
    local_ranks: usize,
    all_nvlink: bool,
    has_peer_copy_nodes: bool,
    has_peer_access_graphs: bool,
) -> (bool, bool) {
    let gate_peer_access = local_ranks > 1 && !all_nvlink;
    let enable_gate = has_peer_copy_nodes || (gate_peer_access && has_peer_access_graphs);
    (gate_peer_access, enable_gate)
}

/// The cluster an authorized core's ranks form: (world, export id), or None
/// when every rank runs on one host.
pub fn core_cluster(core: &AuthorizedCore) -> Option<(usize, String)> {
    match &core.kind {
        AuthorizedKind::Legacy { index, .. } => index
            .cluster
            .as_ref()
            .map(|c| (c.world as usize, c.export_id.clone())),
        AuthorizedKind::Payload(payload) => {
            payload.cluster().map(|c| (c.world as usize, c.export_id))
        }
    }
}

/// What one rank's bundle needs from its GPU before its KV cache is allocated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankNeeds {
    /// The compute capability the bundle was prepared for, as (major, minor).
    pub architecture: [i32; 2],
    /// Device bytes of the bundle's fixed allocations; capacity-sized allocations add their KV
    /// and state storage at load.
    pub device_bytes: u64,
}

/// Every rank bundle's needs, in index order: one entry per host of a multi-host core, or
/// one per GPU of a single-host tensor-parallel core.
pub fn rank_needs(core: &AuthorizedCore) -> Vec<RankNeeds> {
    let index = match &core.kind {
        AuthorizedKind::Legacy { index, .. } => index,
        AuthorizedKind::Payload(payload) => return payload.rank_needs(),
    };
    index
        .ranks
        .iter()
        .map(|bundle| RankNeeds {
            architecture: [
                bundle.architecture.first().copied().unwrap_or(0),
                bundle.architecture.get(1).copied().unwrap_or(0),
            ],
            device_bytes: bundle
                .allocations
                .iter()
                .filter(|a| {
                    protobuf::wire::Memory::try_from(a.memory) == Ok(protobuf::wire::Memory::Device)
                })
                // TP3 merged expert banks are device-resident only up to their declared device bytes.
                .map(|a| super::mixed_device_bytes_named(&a.name, a.nbytes).unwrap_or(a.nbytes))
                .sum(),
        })
        .collect()
}

/// Bytes the core's serving contract reserves on each GPU beyond its allocations.
pub fn reserve_bytes(core: &AuthorizedCore) -> u64 {
    let index = match &core.kind {
        AuthorizedKind::Legacy { index, .. } => index,
        AuthorizedKind::Payload(payload) => return payload.reserve_bytes(),
    };
    index
        .contract
        .as_ref()
        .and_then(|c| c.reserve_bytes)
        .unwrap_or(0)
}

/// The byte ranges of an authorized multi-host core, in offset order, that the host serving
/// `rank` reads. A copy holding only these, at the same offsets and length, verifies completely
/// and loads as that rank.
pub fn rank_ranges(
    core: &AuthorizedCore,
    rank: usize,
) -> Result<Vec<super::archive::CoreFile>> {
    let (archive, index) = match &core.kind {
        AuthorizedKind::Legacy { archive, index } => (archive, index),
        AuthorizedKind::Payload(payload) => return payload.rank_ranges(rank),
    };
    if index.cluster.is_none() {
        return Err(invalid(
            "only a multi-host core has ranks for separate hosts",
        ));
    }
    archive.rank_ranges(index, rank)
}

/// Startup agreement between ranks: register and approve pool memory before choosing the
/// smallest cache capacity every host can back.
pub trait CacheAgreement {
    fn caches(&mut self, local: (u64, u64)) -> Result<(u64, u64)>;

    fn pool(
        &mut self,
        offer: crate::offload::shard::PoolOffer,
    ) -> Result<Option<crate::offload::shard::PoolPeers>> {
        if offer.enabled {
            return Err(invalid("a multi-host pool requires a rank rendezvous"));
        }
        Ok(None)
    }

    fn pool_approved(&mut self, approved: bool, _world: usize) -> Result<bool> {
        Ok(approved)
    }

    /// Called immediately after local GPUs finish CUDA initialization and before
    /// model memory allocation or weight loading, with each rank's PCI bus ID.
    fn after_gpu_init(&mut self, _pci_bus_ids: &[String]) -> Result<()> {
        Ok(())
    }
}

impl<F: FnMut((u64, u64)) -> Result<(u64, u64)>> CacheAgreement for F {
    fn caches(&mut self, local: (u64, u64)) -> Result<(u64, u64)> {
        self(local)
    }
}

impl NativeModel {
    /// # Safety
    /// All rank bundles must be trusted and obey the CUDA execution contract.
    pub unsafe fn load(
        authorized: AuthorizedCore,
        devices: &[i32],
        options: &LoadOptions,
        progress: &StartupProgress,
    ) -> Result<Self> {
        unsafe { Self::load_agreeing(authorized, devices, options, progress, &mut Ok) }
    }

    /// Load an accepted core from either format, sizing caches through `agree`.
    ///
    /// # Safety
    /// All rank cores must be trusted and obey the CUDA execution contract.
    pub unsafe fn load_model_agreeing(
        core: super::ModelCore,
        devices: &[i32],
        options: &LoadOptions,
        progress: &StartupProgress,
        agree: &mut dyn CacheAgreement,
    ) -> Result<Self> {
        match core {
            super::ModelCore::Legacy(authorized) => unsafe {
                Self::load_agreeing(authorized, devices, options, progress, agree)
            },
            super::ModelCore::Payload(payload) => unsafe {
                let loadable = payload.is_loadable();
                Self::load_agreeing(
                    AuthorizedCore {
                        kind: AuthorizedKind::Payload(payload),
                        loadable,
                        pending_verification: None,
                    },
                    devices,
                    options,
                    progress,
                    agree,
                )
            },
        }
    }
}

/// A core resolved for one load, before any CUDA call: rank bundles decoded and validated,
/// graphs selected for the serving options, embedding tables indexed, and the serving
/// configuration assembled. Loading continues from here on the GPUs; the memory dry run
/// ([`super::plan`]) sizes caches from the same state without them.
pub(super) struct Staged {
    pub cores: Vec<Core>,
    pub files: FilesRef,
    pub cluster: Option<ClusterRank>,
    pub roce: Vec<Option<RoceSpec>>,
    /// Owner rank -> peer allocation address -> ranks that actually import it (upstream #286).
    pub peer_readers: Vec<std::collections::HashMap<u64, Vec<usize>>>,
    pub server_config: serde_json::Value,
    /// Selected concurrency.
    pub active: usize,
    /// Embedding table groups and the local ranks sharing each one.
    pub engram: Vec<(crate::engram::Index, Vec<usize>)>,
    /// Packed tokens of the largest graph consuming each embedding table group.
    pub engram_tokens: Vec<usize>,
    pub table_storage: super::selection::EmbeddingTableStorage,
    pub has_disk_tables: bool,
    /// Pinned host bytes of the embedding gather staging frames.
    pub staging_bytes: u64,
    /// The load options after the legacy embedding-storage environment shim.
    pub options: LoadOptions,
    /// The CUDA stack limit the first core recorded, before any override replaced it.
    pub recorded_stack_limit: Option<usize>,
}

/// Host bytes of embedding table planes kept resident: every plane of a RAM table, and the scale
/// plane of a disk table when scales stay resident.
pub(super) fn engram_resident_bytes(
    engram: &[(crate::engram::Index, Vec<usize>)],
    table_storage: &super::selection::EmbeddingTableStorage,
    resident_scales: bool,
) -> Result<u64> {
    engram
        .iter()
        .enumerate()
        .flat_map(|(position, (index, _))| {
            index
                .tables
                .iter()
                .enumerate()
                .map(move |(table_index, table)| (position, table_index, table))
        })
        .flat_map(|(position, table_index, table)| {
            table
                .planes
                .iter()
                .enumerate()
                .map(move |p| (position, table_index, p))
        })
        .filter(|(position, table_index, (ordinal, _))| {
            table_storage[*position][*table_index] == crate::engram::Storage::Ram
                || (resident_scales && *ordinal == 1)
        })
        .map(|(_, _, plane)| plane)
        .try_fold(0u64, |bytes, (_, plane)| {
            bytes
                .checked_add(plane.resident_bytes()? as u64)
                .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))
        })
}

impl Staged {
    /// Resolve `authorized` for `devices` under `options`, reporting the "Prepare model" phase.
    pub(super) fn prepare(
        authorized: AuthorizedCore,
        devices: &[i32],
        options: &LoadOptions,
        progress: &StartupProgress,
    ) -> Result<Self> {
        authorized.require_loadable()?;
        // Compatibility shim, kept at the entry of the load path: until the CLI populates
        // `embedding_table_storage_per_table`, the legacy FLARE_ENGRAM_RAM_TABLES/_LAYERS pair is
        // read here exactly once and then only the resolved options are consulted below. A parse
        // failure is held until the core's table geometry is known (tables: error; none: ignored).
        let legacy_env = match &options.embedding_table_storage_per_table {
            Some(_) => Ok(None),
            None => super::selection::EmbeddingTableStorageSpec::from_legacy_env(),
        };
        let mut options = match &legacy_env {
            Ok(Some(spec)) => LoadOptions {
                embedding_table_storage_per_table: Some(spec.clone()),
                ..options.clone()
            },
            _ => options.clone(),
        };
        // The stack-limit override is resolved here once, like the shim above: the option, else
        // FLARE_CUDA_STACK_LIMIT; later stages read only `options.cuda_stack_limit`.
        options.cuda_stack_limit = super::stack_limit::resolve_stack_limit(
            options.cuda_stack_limit,
            std::env::var(super::STACK_LIMIT_ENV).ok().as_deref(),
        )?;
        let device_labels = options.device_labels.as_deref().unwrap_or(devices);
        if device_labels.len() != devices.len() {
            return Err(invalid("GPU label count must match selected devices"));
        }
        let phase = progress.phase("Prepare model", None);
        let (mut descriptor, mut legacy_bundles, mut ready_cores, files) = match authorized.kind {
            AuthorizedKind::Legacy { archive, index } => {
                let (descriptor, bundles) = super::protection::LoadedModelDescriptor::from_legacy(index);
                (descriptor, Some(bundles), None, FilesRef::Legacy(archive))
            }
            AuthorizedKind::Payload(core) => {
                let descriptor = core.loaded_descriptor()?;
                let (source, cores) = core.into_parts();
                (descriptor, None, Some(cores), FilesRef::Payload(source))
            }
        };
        // A multi-host core holds every rank; each host keeps only the bundle it serves, so
        // it never maps another rank's storage.
        let cluster = match (descriptor.cluster.take(), options.cluster_rank) {
            (Some(c), rank) => {
                let rank = rank.unwrap_or(0);
                // Verification checked that the core holds every rank of its cluster.
                if !(2..=16).contains(&(c.world as usize)) || c.export_id.is_empty() {
                    return Err(invalid(
                        "a multi-host core must hold every rank of its cluster",
                    ));
                }
                let position = files.rank_position(rank)?;
                if rank >= c.world as usize || position >= descriptor.rank_roce.len() {
                    return Err(invalid(format!(
                        "rank {rank} is outside the core's {} ranks",
                        c.world
                    )));
                }
                let selected_roce = descriptor.rank_roce.swap_remove(position);
                descriptor.rank_roce = vec![selected_roce];
                if let Some(bundles) = legacy_bundles.as_mut()
                    && position < bundles.len()
                {
                    let bundle = bundles.swap_remove(position);
                    *bundles = vec![bundle];
                }
                if let Some(cores) = ready_cores.as_mut()
                    && position < cores.len()
                {
                    // A cluster host serves exactly the rank it selected.
                    let selected = cores.swap_remove(position);
                    *cores = vec![selected];
                }
                Some(ClusterRank {
                    world: c.world as usize,
                    rank,
                    export_id: c.export_id,
                })
            }
            (None, Some(_)) => {
                return Err(invalid("--rank applies only to a multi-host core"));
            }
            (None, None) => None,
        };
        let transports = std::mem::take(&mut descriptor.rank_roce);
        if devices.len() != transports.len()
            || devices.iter().collect::<HashSet<_>>().len() != devices.len()
        {
            return Err(invalid(
                "model rank count must match distinct selected devices",
            ));
        }
        let mut cores = match ready_cores {
            Some(cores) => cores,
            None => legacy_bundles
                .unwrap_or_default()
                .into_iter()
                .map(protobuf::decode)
                .collect::<Result<Vec<_>>>()?,
        };
        if cores.is_empty() || cores.len() != devices.len() {
            return Err(invalid("model rank count differs from its cores"));
        }
        let recorded_stack_limit = cores
            .first()
            .and_then(|core| super::stack_limit::recorded_stack_limit(&core.context.limits));
        for core in &mut cores {
            core.validate()?;
            Files::validate(&files, core)?;
        }
        validate_persistent_worker_topology(&cores, cluster.as_ref())?;
        let roce = transports
            .into_iter()
            .zip(&cores)
            .map(|(wire, core)| wire.map(|w| roce_spec(w, core)).transpose())
            .collect::<Result<Vec<_>>>()?;
        if roce.iter().flatten().any(|spec| {
            cluster
                .as_ref()
                .is_none_or(|c| (c.world, c.rank) != (spec.world, spec.rank))
        }) {
            return Err(invalid(
                "a RoCE transport requires its rank's cluster identity",
            ));
        }
        let mut server_config = protobuf::serving_contract(
            descriptor
                .contract
                .take()
                .ok_or_else(|| invalid("model core lacks a typed serving contract"))?,
            cores
                .first()
                .and_then(|core| core.execution.as_ref())
                .ok_or_else(|| invalid("model core has no serving contract"))?
                .max_active,
        )?;
        server_config["sampling_defaults"] = protobuf::sampling_defaults(
            descriptor
                .sampling_defaults
                .take()
                .ok_or_else(|| invalid("model core lacks sampling defaults"))?,
        )?;
        server_config["frontend"] = protobuf::frontend_settings(
            descriptor
                .frontend
                .take()
                .ok_or_else(|| invalid("model core lacks frontend settings"))?,
        )?;
        let mut assets = serde_json::Map::new();
        for asset in descriptor.assets {
            if !matches!(asset.name.as_str(), "tokenizer" | "chat_template") {
                return Err(invalid("unsupported runtime frontend asset"));
            }
            let span = asset
                .payload
                .ok_or_else(|| invalid("frontend asset lacks a payload"))?;
            let (_, offset) = files.source(&span)?;
            let asset_path = files.asset_path(&span)?;
            let value = serde_json::json!({ "path": asset_path, "offset": offset,
                "nbytes": span.nbytes, "sha256": asset.sha256 });
            if assets.insert(asset.name, value).is_some() {
                return Err(invalid("duplicate frontend asset"));
            }
        }
        server_config["assets"] = assets.into();
        let active = options.select(&mut cores, &mut server_config)?;
        let table_count = descriptor
            .engram
            .as_ref()
            .map_or(0, |catalog| catalog.tables.len());
        let mut engram: Vec<(crate::engram::Index, Vec<usize>)> = Vec::new();
        if let Some(catalog) = descriptor.engram.take() {
            for (local, core) in cores.iter().enumerate() {
                let (rank, world) = cluster
                    .as_ref()
                    .map_or((local, cores.len()), |c| (c.rank, c.world));
                let index = super::engram::decode(
                    catalog.clone(),
                    &files,
                    std::slice::from_ref(core),
                    rank,
                    world,
                )?;
                if let Some((_, ranks)) = engram.iter_mut().find(|(existing, _)| existing == &index)
                {
                    ranks.push(local);
                } else {
                    engram.push((index, vec![local]));
                }
            }
        }
        if options
            .embedding_table_cache_bytes
            .is_some_and(|bytes| bytes != 0)
            && engram.is_empty()
        {
            return Err(invalid(
                "embedding row cache requires an embedding table catalog",
            ));
        }
        if options.embedding_table_resident_scales == Some(true) && engram.is_empty() {
            return Err(invalid(
                "resident embedding scales require an embedding table catalog",
            ));
        }
        // The one resolution of per-table storage: explicit per-table spec, then the global
        // setting, then disk. Host accounting, the row-cache split and the table readers all use it.
        let table_storage = super::selection::resolve_embedding_table_storage(
            &options,
            &engram
                .iter()
                .map(|(index, _)| index.tables.len())
                .collect::<Vec<_>>(),
            &legacy_env,
        )?;
        let has_disk_tables = super::selection::any_disk_table(&table_storage);
        if !engram.is_empty() {
            // Disk-only options are judged by the resolved layout, whatever the global flag says.
            options.validate_embedding_storage(has_disk_tables)?;
        }
        let engram_tokens = engram.iter().map(|(_, ranks)| {
            ranks.iter().flat_map(|rank| cores[*rank].execution.as_ref().unwrap().graphs.iter())
                .filter(|graph| crate::execution::GraphKind::try_from(graph.kind.as_str())
                    .is_ok_and(crate::engram::consumes))
                .map(|graph| super::protobuf::size(graph.packed_tokens()))
                .collect::<Result<Vec<_>>>()?.into_iter().max()
                .ok_or_else(|| invalid("embedding tables lack a consuming graph"))
        }).collect::<Result<Vec<_>>>()?;
        let staging_bytes = engram.iter().zip(&engram_tokens).try_fold(0u64,
            |total, ((index, ranks), tokens)| {
                total.checked_add(crate::engram::staging_bytes(index, *tokens, ranks.len())?)
            }
                .ok_or_else(|| invalid("embedding staging exceeds the memory budget")))?;
        let prepared: crate::model::PreparedContract =
            serde_json::from_value(server_config["model_contract"].clone())
                .map_err(|error| invalid(format!("invalid prepared contract: {error}")))?;
        if prepared
            .graphs
            .iter()
            .flat_map(|g| &g.embedding_tables)
            .any(|table| *table as usize >= table_count)
        {
            return Err(invalid("graph requires an absent embedding-table resource"));
        }
        let state_rows = server_config["state_rows"]
            .as_u64()
            .filter(|rows| *rows > 0 && *rows < i32::MAX as u64)
            .ok_or_else(|| invalid("model configuration requires a shared state-row pool"))?;
        for core in &cores {
            core.validate()?;
            let pool = core
                .execution
                .as_ref()
                .unwrap()
                .buffers
                .iter()
                .find(|buffer| buffer.name == "state_pool")
                .ok_or_else(|| invalid("rank lacks continuation pool geometry"))?;
            if pool.dtype != "uint8"
                || pool.shape.len() != 2
                || pool.shape[0] != state_rows + 1
                || pool.shape[1] == 0
                || pool.strides != [pool.shape[1], 1]
                || pool.nbytes != pool.shape[0].checked_mul(pool.shape[1]).unwrap_or(0)
            {
                return Err(invalid(
                    "rank continuation pool differs from its serving capacity",
                ));
            }
            let reference = pool
                .reference
                .as_ref()
                .filter(|r| r.offset == 0)
                .ok_or_else(|| invalid("continuation storage must start at its allocation base"))?;
            if !core.allocations.iter().any(|a| {
                a.name == reference.allocation
                    && a.sizing.as_ref().is_some_and(|s| {
                        s.capacity == 0
                            && s.unit_bytes == pool.shape[1]
                            && s.maximum >= pool.shape[0]
                    })
            }) {
                return Err(invalid(
                    "continuation storage requires a matching runtime-sized allocation",
                ));
            }
            let capacity = core
                .execution
                .as_ref()
                .unwrap()
                .buffers
                .iter()
                .find(|b| b.name == "memory_capacity")
                .filter(|b| {
                    b.dtype == "int64" && b.shape == [2] && b.strides == [1] && b.nbytes == 16
                })
                .and_then(|b| b.reference.as_ref())
                .ok_or_else(|| invalid("model requires a runtime memory capacity binding"))?;
            if !core.allocations.iter().any(|a| {
                a.name == capacity.allocation
                    && a.sizing.is_none()
                    && capacity
                        .offset
                        .checked_add(16)
                        .is_some_and(|n| n <= a.nbytes as u64)
            }) {
                return Err(invalid(
                    "runtime memory capacity must fit a fixed allocation",
                ));
            }
        }
        let mut allocations = Vec::new();
        let mut ranges = Vec::new();
        for core in &mut cores {
            // Peer allocations name storage another rank owns and are checked against the model index below.
            for allocation in core
                .allocations
                .iter()
                .filter(|a| !matches!(a.memory, Memory::Peer))
            {
                let address = allocation
                    .address
                    .ok_or_else(|| invalid("model allocations require recorded addresses"))?;
                let end = address
                    .checked_add(allocation.extent() as u64)
                    .ok_or_else(|| invalid("allocation range overflow"))?;
                allocations.push((address, end));
            }
            for reservation in core.reservations.drain(..) {
                ranges.push((
                    reservation.address,
                    reservation.address + reservation.nbytes as u64,
                ));
            }
        }
        allocations.sort_unstable();
        if allocations.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(invalid("rank allocation addresses overlap"));
        }
        ranges.sort_unstable();
        let mut merged: Vec<Reservation> = Vec::new();
        for (start, end) in ranges {
            if let Some(previous) = merged
                .last_mut()
                .filter(|r| start <= r.address + r.nbytes as u64)
            {
                previous.nbytes = (end.max(previous.address + previous.nbytes as u64)
                    - previous.address) as usize;
            } else {
                merged.push(Reservation {
                    address: start,
                    nbytes: (end - start) as usize,
                });
            }
        }
        cores[0].reservations = merged;
        validate_peer_memory(&cores, &descriptor.peer_memory)?;
        let peer_readers = actual_peer_readers(&cores, &descriptor.peer_memory);
        phase.finish(format!(
            "{} rank{}",
            devices.len(),
            if devices.len() == 1 { "" } else { "s" }
        ));
        Ok(Self {
            cores,
            files,
            cluster,
            roce,
            peer_readers,
            server_config,
            active,
            engram,
            engram_tokens,
            table_storage,
            has_disk_tables,
            staging_bytes,
            options,
            recorded_stack_limit,
        })
    }
}

impl NativeModel {
    /// Load as [`NativeModel::load`] does, sizing caches through `agree`.
    ///
    /// # Safety
    /// All rank bundles must be trusted and obey the CUDA execution contract.
    pub unsafe fn load_agreeing(
        mut authorized: AuthorizedCore,
        devices: &[i32],
        options: &LoadOptions,
        progress: &StartupProgress,
        agree: &mut dyn CacheAgreement,
    ) -> Result<Self> {
        let core_envelope_digest = authorized.envelope_digest();
        let pending_verification = authorized.take_pending_verification();
        let Staged {
            mut cores,
            files,
            cluster,
            roce,
            peer_readers,
            server_config,
            active,
            mut engram,
            engram_tokens,
            table_storage,
            has_disk_tables,
            staging_bytes,
            options,
            recorded_stack_limit,
        } = Staged::prepare(authorized, devices, options, progress)?;
        let options = &options;
        let device_labels = options.device_labels.as_deref().unwrap_or(devices);
        let _root = files.path();
        // Windows direct reads can stall while any buffered handle remains open.
        // Keep every shard's write/delete exclusion through unbuffered guards;
        // the buffered startup readers close when loading returns.
        let core_files = files.retained_files()?;

        // Wave 30 FC30-3: Cancel-on-drop guard for background Engram loading.
        // Spawn immediately after manifest parse (before `Initialize GPUs` and
        // `Allocate model memory`) whenever all Engram tables are RAM-resident
        // and no `--memory-limit` is active, giving Dual-Gen5 NVMe an immediate
        // ~1.8 s head start while preserving strict `MADV_NOHUGEPAGE` (zero THP).
        struct EngramBgGuard {
            handle: Option<
                std::thread::JoinHandle<
                    Result<Vec<(Vec<usize>, usize, crate::engram::PreparedReaders)>>,
                >,
            >,
            cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
        }
        impl EngramBgGuard {
            fn none() -> Self {
                Self {
                    handle: None,
                    cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
                }
            }
            fn finish(
                mut self,
            ) -> Result<Vec<(Vec<usize>, usize, crate::engram::PreparedReaders)>> {
                match self.handle.take() {
                    None => Ok(Vec::new()),
                    Some(handle) => handle
                        .join()
                        .map_err(|_| invalid("background embedding table loader panicked"))?,
                }
            }
        }
        impl Drop for EngramBgGuard {
            fn drop(&mut self) {
                if let Some(handle) = self.handle.take() {
                    self.cancel.store(true, std::sync::atomic::Ordering::Release);
                    let _ = handle.join();
                }
            }
        }
        let has_engram = !engram.is_empty();
        let has_prefetch_mailbox = engram
            .iter()
            .flat_map(|(index, _)| &index.tables)
            .any(|table| table.prefetch.is_some());
        let engram_loaded_bytes = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let spawn_engram_loader = |engram_groups: &mut Vec<(crate::engram::Index, Vec<usize>)>,
                                   tokens_vec: &[usize],
                                   cache_bytes: u64,
                                   resident_scales: bool|
         -> Result<EngramBgGuard> {
            let cached_groups = table_storage
                .iter()
                .filter(|group| group.contains(&crate::engram::Storage::Disk))
                .count()
                .max(1) as u64;
            let group_budget = cache_bytes / cached_groups;
            let workers = options.embedding_workers();
            let gather_threads = options.embedding_gather_threads();
            let mut mapped_files = std::collections::BTreeMap::new();
            let mut direct_files = Vec::new();
            for (index, _) in engram_groups.iter_mut() {
                for table in &mut index.tables {
                    for plane in &mut table.planes {
                        let target = match mapped_files.entry(plane.file) {
                            std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
                            std::collections::btree_map::Entry::Vacant(slot) => {
                                let next = direct_files.len();
                                direct_files.push(files.direct_file(plane.file)?);
                                *slot.insert(next)
                            }
                        };
                        plane.file = target;
                    }
                }
            }
            let bg_storage = table_storage.clone();
            let bg_loaded_bytes = engram_loaded_bytes.clone();
            let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let bg_cancel = cancel.clone();
            let groups: Vec<_> = std::mem::take(engram_groups)
                .into_iter()
                .zip(tokens_vec.iter().copied())
                .collect();
            let handle = std::thread::Builder::new()
                .name("flare-engram-load".into())
                .spawn(move || {
                    let direct_files = &direct_files;
                    let bg_storage = &bg_storage;
                    let loaded_bytes = bg_loaded_bytes.as_ref();
                    let cancel_ref = bg_cancel.as_ref();
                    std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(groups.len());
                        for (position, ((index, ranks), tokens)) in
                            groups.into_iter().enumerate()
                        {
                            let group_storage = &bg_storage[position];
                            let has_disk =
                                group_storage.contains(&crate::engram::Storage::Disk);
                            let budget = if has_disk { group_budget } else { 0 };
                            handles.push(
                                std::thread::Builder::new()
                                    .name(format!("flare-engram-rank-{position}"))
                                    .spawn_scoped(scope, move || {
                                        crate::engram::Shared::load_readers_with_progress_cancel(
                                            index,
                                            direct_files,
                                            tokens,
                                            group_storage,
                                            budget,
                                            workers,
                                            gather_threads,
                                            resident_scales,
                                            Some(loaded_bytes),
                                            Some(cancel_ref),
                                        )
                                        .map(|prepared| (ranks, tokens, prepared))
                                    })
                                    .map_err(|e| {
                                        invalid(format!("start Engram rank loader: {e}"))
                                    })?,
                            );
                        }
                        let mut loaded = Vec::with_capacity(handles.len());
                        let mut first_err = None;
                        for handle in handles {
                            match handle.join() {
                                Ok(Ok(item)) => loaded.push(item),
                                Ok(Err(err)) => {
                                    cancel_ref.store(true, std::sync::atomic::Ordering::Release);
                                    if first_err.is_none() {
                                        first_err = Some(err);
                                    }
                                }
                                Err(_) => {
                                    cancel_ref.store(true, std::sync::atomic::Ordering::Release);
                                    if first_err.is_none() {
                                        first_err = Some(invalid("Engram rank loader panicked"));
                                    }
                                }
                            }
                        }
                        if let Some(err) = first_err {
                            return Err(err);
                        }
                        Ok(loaded)
                    })
                })
                .map_err(|e| invalid(format!("start background embedding loader: {e}")))?;
            Ok(EngramBgGuard {
                handle: Some(handle),
                cancel,
            })
        };
        let early_engram_bytes = if has_engram && !has_disk_tables && options.memory_limit.is_none()
        {
            Some(engram_resident_bytes(&engram, &table_storage, false)?)
        } else {
            None
        };
        let mut engram_loader = EngramBgGuard::none();

        let codec_gpu_module = super::selection::codec_gpu_module(&server_config).map(str::to_owned);
        let mut model = Self {
            core_envelope_digest,
            _core_files: core_files,
            ranks: Vec::new(),
            server_config,
            engram: Vec::new(),
            offload: Default::default(),
            copy_gate: None,
            gpu_codec_cubins: Vec::new(),
            cluster,
            roce,
            #[cfg(feature = "server")]
            preloaded_frontend: None,
        };
        #[cfg(feature = "server")]
        let frontend_preload;
        let va_guard = super::va_guard::acquire(&cores);
        unsafe {
            let before_contexts = if matches!(
                options.memory_limit,
                Some(super::MemoryLimit::Bytes(_) | super::MemoryLimit::Fraction(_))
            ) {
                Some(
                    devices
                        .iter()
                        .map(|&device| NativeResources::memory_before_context(device))
                        .collect::<Result<Vec<_>>>()?,
                )
            } else {
                None
            };
            let reserve_codec_partition = options.prefix_cache.enabled()
                && options.prefix_cache.compression == crate::offload::KvCompression::Gpu;
            let phase = progress.phase(
                if devices.len() == 1 {
                    "Initialize GPU"
                } else {
                    "Initialize GPUs"
                },
                None,
            );
            for (core, device) in cores.iter().zip(devices) {
                model.ranks.push(NativeResources::initialize_with_options(
                    core,
                    *device,
                    reserve_codec_partition,
                )?);
            }
            let rank_devices: Vec<_> = model.ranks.iter().map(|rank| rank.device).collect();
            for (owner, rank) in model.ranks.iter_mut().enumerate() {
                rank.rank = owner;
                for (&address, readers) in &peer_readers[owner] {
                    rank.peer_readers.insert(
                        address,
                        readers
                            .iter()
                            .map(|&reader| (reader, rank_devices[reader]))
                            .collect(),
                    );
                }
            }
            phase.finish(
                cores
                    .iter()
                    .zip(device_labels)
                    .map(|(core, device)| {
                        format!(
                            "GPU {device} · SM{}{}",
                            core.architecture[0], core.architecture[1]
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" / "),
            );
            let pci_bus_ids = model
                .ranks
                .iter()
                .map(NativeResources::pci_bus_id)
                .collect::<Result<Vec<_>>>()?;
            agree.after_gpu_init(&pci_bus_ids)?;
            let embedding_table_resident_scales = options.embedding_resident_scales(
                has_disk_tables,
                model.ranks.iter().any(|rank| rank.integrated),
            );
            let resident_bytes = match early_engram_bytes {
                Some(bytes) => bytes,
                None => engram_resident_bytes(
                    &engram,
                    &table_storage,
                    embedding_table_resident_scales,
                )?,
            };
            let embedding_table_cache_bytes = options.embedding_cache_bytes(
                has_disk_tables,
                model.ranks.iter().any(|rank| rank.integrated),
            );
            let embedding_table_prefetch =
                options.embedding_prefetch(has_disk_tables, embedding_table_cache_bytes);
            let prefetch_queue_bytes = if embedding_table_prefetch {
                engram.iter().try_fold(0u64, |total, (index, _)| {
                    total
                        .checked_add(crate::engram::prefetch_queue_bytes(index)?)
                        .ok_or_else(|| {
                            invalid("embedding prefetch queue exceeds the memory budget")
                        })
                })?
            } else {
                0
            };
            let embedding_host_bytes = resident_bytes
                .checked_add(staging_bytes)
                .and_then(|bytes| bytes.checked_add(embedding_table_cache_bytes))
                .and_then(|bytes| bytes.checked_add(prefetch_queue_bytes))
                .ok_or_else(|| {
                    invalid("embedding tables, staging, and row cache exceed the memory budget")
                })?;
            let initial = match before_contexts {
                Some(initial) => initial,
                None => model
                    .ranks
                    .iter()
                    .map(|rank| rank.memory_snapshot())
                    .collect::<Result<Vec<_>>>()?,
            };
            model.check_memory_limit(&cores, options, &initial, embedding_host_bytes)?;
            let (
                mut gpu_bytes,
                mut host_bytes,
                mut device_payload_bytes,
                mut host_payload_bytes,
                mut has_peer_memory,
            ) = (0u64, 0u64, 0u64, 0u64, false);
            for allocation in cores.iter().flat_map(|core| &core.allocations) {
                let stored = allocation.stored_bytes() as u64;
                match allocation.memory {
                    Memory::Device => {
                        let device =
                            super::mixed_device_bytes(allocation).unwrap_or(allocation.nbytes);
                        gpu_bytes += device as u64;
                        host_bytes += (allocation.nbytes - device) as u64;
                        device_payload_bytes += stored;
                    }
                    Memory::MappedHost => {
                        host_bytes += allocation.nbytes as u64;
                        host_payload_bytes += stored;
                    }
                    Memory::Peer => {
                        has_peer_memory = true;
                    }
                }
            }
            let payload_bytes = device_payload_bytes + host_payload_bytes;
            let phase = progress.phase("Allocate model memory", Some(gpu_bytes + host_bytes));
            // Reservations cover all ranks and must exist before parallel mapping.
            // Wave 31 FC-C1: Reserve CUDA VMM VA ranges and Unix MAP_FIXED_NOREPLACE MappedHost
            // VA ranges (after capturing `initial` memory snapshots) strictly BEFORE spawning
            // `spawn_engram_loader`, so 189 GiB anonymous `mmap(NULL)` never collides with fixed
            // addresses or skews `initial` host memory accounting.
            model.ranks[0].reserve(&cores[0])?;
            #[cfg(unix)]
            for (rank, core) in model.ranks.iter_mut().zip(&cores) {
                rank.reserve_mapped_host(core)?;
            }
            if early_engram_bytes.is_some() && engram_loader.handle.is_none() {
                engram_loader = spawn_engram_loader(&mut engram, &engram_tokens, 0, false)?;
            }
            model.parallel(&cores, &files, |rank, core, _| {
                rank.allocate(core, &phase)
            })?;
            drop(va_guard);
            phase.finish(format!(
                "{:.1} GiB GPU · {:.1} GiB host",
                gpu_bytes as f64 / (1u64 << 30) as f64,
                host_bytes as f64 / (1u64 << 30) as f64,
            ));
            if let Some(pool) = &options.prefix_cache.pool {
                let phase = progress.phase("Reach prefix cache pool", None);
                pool.reach(flare_selene::pool::STARTUP_WAIT)?;
                phase.finish("manager reached");
            }
            // Wave 30 FC30-3 / Wave 31 FC-C4: Enforce background supporting-payload SHA-256
            // verification strictly BEFORE reading any cubin, frontend asset, or weight payload,
            // and release page cache only AFTER verification completes.
            if let Some(pending) = pending_verification {
                pending.finish(Some(progress))?;
            }
            Files::release_page_cache(&files);
            if options.prefix_cache.compression == crate::offload::KvCompression::Gpu {
                let name = codec_gpu_module.as_deref().ok_or_else(|| {
                    invalid(
                        "GPU checkpoint compression requested, but this core was exported without embedded GPU codec kernels; use --lossless-kv-compression cpu or re-export the core",
                    )
                })?;
                let mut cubins = Vec::with_capacity(cores.len());
                for (rank_idx, core) in cores.iter().enumerate() {
                    let module = core
                        .modules
                        .iter()
                        .find(|m| m.name == name)
                        .ok_or_else(|| {
                            invalid(format!(
                                "rank {rank_idx} core is missing embedded GPU codec module {name:?}"
                            ))
                        })?;
                    let image = files.read(core, &module.file)?;
                    if !image.starts_with(b"\x7fELF") {
                        return Err(invalid(format!(
                            "rank {rank_idx} GPU codec module {name:?} is not a compiled cubin"
                        )));
                    }
                    cubins.push(std::sync::Arc::new(image));
                }
                model.gpu_codec_cubins = cubins;
            }
            #[cfg(feature = "server")]
            {
                frontend_preload = model
                    .cluster
                    .as_ref()
                    .is_none_or(|c| c.rank == 0)
                    .then(|| {
                        let snapshot = model.server_config.clone();
                        thread::Builder::new()
                            .name("flare-frontend-preload".into())
                            .spawn(move || crate::server::preload_frontend(&snapshot).ok())
                            .ok()
                    })
                    .flatten();
            }
            if has_engram && engram_loader.handle.is_none() {
                engram_loader = spawn_engram_loader(
                    &mut engram,
                    &engram_tokens,
                    embedding_table_cache_bytes,
                    embedding_table_resident_scales,
                )?;
            }

            let load_phase = progress.phase("Load weights", Some(payload_bytes));
            load_phase.advance_bytes(0);
            // Wave 30 FC30-3: Overlap pure-CPU cubin decompression and ELF stack parsing
            // across ranks with GPU device weight loading (zero concurrent CUDA calls).
            let mut preloaded_kernels: Option<Vec<super::PreloadedKernels>> = None;
            if device_payload_bytes > 0 {
                let skip_module = codec_gpu_module.as_deref();
                let (load_res, preload_res) = thread::scope(|scope| {
                    let files_ref = &files;
                    let cores_ref = &cores;
                    let kernel_preloader = thread::Builder::new()
                        .name("flare-kernel-preload".into())
                        .spawn_scoped(scope, move || -> Result<Vec<super::PreloadedKernels>> {
                            thread::scope(|inner| {
                                let mut workers = Vec::with_capacity(cores_ref.len());
                                for (rank_idx, core) in cores_ref.iter().enumerate() {
                                    workers.push(
                                        thread::Builder::new()
                                            .name(format!("flare-kernel-preload-{rank_idx}"))
                                            .spawn_scoped(inner, move || {
                                                super::PreloadedKernels::load(
                                                    files_ref,
                                                    core,
                                                    skip_module,
                                                )
                                            })
                                            .map_err(|e| {
                                                invalid(format!("start kernel preloader: {e}"))
                                            })?,
                                    );
                                }
                                let mut out = Vec::with_capacity(workers.len());
                                for worker in workers {
                                    out.push(
                                        worker
                                            .join()
                                            .map_err(|_| invalid("kernel preloader panicked"))??,
                                    );
                                }
                                Ok(out)
                            })
                        });
                    let load_res = model.parallel(&cores, &files, |rank, core, path| {
                        rank.load_device_payload(path, core, &load_phase, devices.len())
                    });
                    let preload_res = match kernel_preloader {
                        Ok(handle) => handle
                            .join()
                            .map_err(|_| invalid("kernel preloader coordinator panicked"))
                            .and_then(|res| res),
                        Err(e) => Err(invalid(format!("start kernel preloader: {e}"))),
                    };
                    (load_res, preload_res)
                });
                load_res?;
                preloaded_kernels = Some(preload_res?);
            }
            let mut prepare_runtime = |model: &mut Self,
                                       cores: &mut [Core],
                                       stage_progress: &StartupProgress,
                                       engram_loader: EngramBgGuard,
                                       preloaded_kernels: Option<Vec<super::PreloadedKernels>>|
             -> Result<()> {
                let kernels = cores
                    .iter()
                    .map(|p| p.functions.len() as u64)
                    .sum::<u64>();
                let modules = cores.iter().map(|p| p.modules.len() as u64).sum::<u64>();
                let phase = stage_progress.phase("Prepare kernels", Some(kernels + modules));
                let gpu_codec_cubins = model.gpu_codec_cubins.clone();
                let explicit_stack_limit = options.cuda_stack_limit;
                let mut preloaded_slots: Vec<Option<super::PreloadedKernels>> =
                    match preloaded_kernels {
                        Some(items) => items.into_iter().map(Some).collect(),
                        None => (0..cores.len()).map(|_| None).collect(),
                    };
                thread::scope(|scope| -> Result<()> {
                    let mut workers = Vec::with_capacity(model.ranks.len());
                    for ((rank, core), preloaded) in model
                        .ranks
                        .iter_mut()
                        .zip(cores.iter())
                        .zip(preloaded_slots.iter_mut())
                    {
                        let files_ref = &files;
                        let phase_ref = &phase;
                        let skip_ref = codec_gpu_module.as_deref();
                        let cache = preloaded.take();
                        let codec_cubins_ref = &gpu_codec_cubins;
                        workers.push(
                            thread::Builder::new()
                                .name(format!("flare-prepare-kernels-{}", rank.rank))
                                .spawn_scoped(scope, move || {
                                    let codec_cubin =
                                        codec_cubins_ref.get(rank.rank).map(|c| c.as_slice());
                                    rank.prepare_kernels_with_preloaded_and_codec(
                                        files_ref,
                                        core,
                                        phase_ref,
                                        skip_ref,
                                        reserve_codec_partition,
                                        cache,
                                        codec_cubin,
                                        explicit_stack_limit,
                                    )
                                })
                                .map_err(|e| invalid(format!("start kernel preparation: {e}")))?,
                        );
                    }
                    for worker in workers {
                        worker
                            .join()
                            .map_err(|_| invalid("kernel preparation thread panicked"))??;
                    }
                    Ok(())
                })?;
                let format_max_stack = |bytes: u64, symbol: &str| {
                    if bytes > super::stack_limit::MIN_AUTO_STACK_LIMIT && !symbol.is_empty() {
                        format!("max {bytes} B in {symbol}")
                    } else {
                        format!("max {bytes} B")
                    }
                };
                match options.cuda_stack_limit {
                    Some(limit) => {
                        let mut largest: Option<(u64, String)> = None;
                        for rank in &model.ranks {
                            if let Some((bytes, symbol)) = rank.check_stack_limit(limit)?
                                && largest.as_ref().is_none_or(|(prev, _)| bytes > *prev)
                            {
                                largest = Some((bytes, symbol));
                            }
                        }
                        let recorded = recorded_stack_limit
                            .map_or("none".to_owned(), |bytes| format!("{bytes} B"));
                        let (max_bytes, max_symbol) =
                            largest.unwrap_or_else(|| (0, String::new()));
                        let auto_target = super::stack_limit::align_auto_stack_limit(max_bytes)
                            .map(|aligned| {
                                recorded_stack_limit
                                    .map_or(aligned, |rec| rec.min(aligned))
                            })
                            .map_or("none".to_owned(), |bytes| format!("{bytes} B"));
                        let max_desc = format_max_stack(max_bytes, &max_symbol);
                        phase.finish(format!(
                            "{kernels} kernels · stack {limit} B override (auto {auto_target}, {max_desc}, recorded {recorded})"
                        ));
                    }
                    None => {
                        let applied_stack_limits: Vec<_> = model
                            .ranks
                            .iter()
                            .filter_map(|rank| rank.applied_stack_limit.as_ref())
                            .collect();
                        if !applied_stack_limits.is_empty() {
                            let target = applied_stack_limits
                                .iter()
                                .map(|s| s.target)
                                .max()
                                .unwrap_or(0);
                            let (largest, largest_sym) = applied_stack_limits
                                .iter()
                                .max_by_key(|s| s.max_verified)
                                .map(|s| (s.max_verified, s.max_symbol.as_str()))
                                .unwrap_or((0, ""));
                            let recorded = applied_stack_limits
                                .iter()
                                .map(|s| s.recorded)
                                .max()
                                .unwrap_or(0);
                            let max_desc = format_max_stack(largest, largest_sym);
                            if applied_stack_limits.len() == cores.len() {
                                phase.finish(format!(
                                    "{kernels} kernels · stack {target} B ({max_desc}, recorded {recorded} B)"
                                ));
                            } else {
                                phase.finish(format!(
                                    "{kernels} kernels · stack {target} B ({}/{} ranks, {max_desc}, recorded {recorded} B)",
                                    applied_stack_limits.len(),
                                    cores.len(),
                                ));
                            }
                        } else if let Some(recorded) = recorded_stack_limit {
                            let mut max_verified: Option<(u64, String)> = None;
                            let mut unbounded_reason: Option<&str> = None;
                            for rank in &model.ranks {
                                match &rank.kernel_stack {
                                    Ok(Some((bytes, sym))) => {
                                        if max_verified
                                            .as_ref()
                                            .is_none_or(|(prev, _)| *bytes > *prev)
                                        {
                                            max_verified = Some((*bytes, sym.clone()));
                                        }
                                    }
                                    Ok(None) => {}
                                    Err(err) if unbounded_reason.is_none() => {
                                        unbounded_reason = Some(err.as_str());
                                    }
                                    Err(_) => {}
                                }
                            }
                            if let Some(reason) = unbounded_reason {
                                phase.finish(format!(
                                    "{kernels} kernels · stack {recorded} B (unbounded: {reason})"
                                ));
                            } else if let Some((bytes, sym)) = max_verified {
                                let max_desc = format_max_stack(bytes, &sym);
                                phase.finish(format!(
                                    "{kernels} kernels · stack {recorded} B ({max_desc})"
                                ));
                            } else {
                                phase.finish(format!("{kernels} kernels"));
                            }
                        } else {
                            phase.finish(format!("{kernels} kernels"));
                        }
                    }
                }
                let nodes = cores
                    .iter()
                    .flat_map(|p| &p.graphs)
                    .map(|graph| graph.node_count as u64 + 1)
                    .sum();
                let phase = stage_progress.phase("Prepare execution", Some(nodes));
                model.parallel(cores, &files, |rank, core, files| {
                    rank.prepare_graphs(files, core, &phase)
                })?;
                let has_peer_copy_nodes = model
                    .ranks
                    .iter()
                    .any(NativeResources::has_any_peer_copy_graphs);
                let has_peer_access_graphs = model
                    .ranks
                    .iter()
                    .any(NativeResources::has_any_peer_access_graphs);
                let (gate_peer_access, enable_copy_gate) = copy_gate_policy(
                    model.ranks.len(),
                    all_nvlink_p2p(&pci_bus_ids),
                    has_peer_copy_nodes,
                    has_peer_access_graphs,
                );
                if gate_peer_access {
                    for rank in &mut model.ranks {
                        rank.set_gate_peer_access(true);
                    }
                }
                model.copy_gate = enable_copy_gate
                    .then(|| std::sync::Arc::new(crate::offload::CopyEngineGate::new()));
                let lazy_prefill = model
                    .ranks
                    .first()
                    .map_or(0, NativeResources::lazy_prefill_count);
                let lazy_spec = model
                    .ranks
                    .first()
                    .map_or(0, NativeResources::lazy_spec_count);
                if lazy_prefill > 0 || lazy_spec > 0 {
                    let prefill_slots = crate::execution::lazy_prefill_cache_slots();
                    let spec_slots = crate::execution::lazy_spec_cache_slots_for(lazy_spec);
                    let reserve_mib = model
                        .ranks
                        .iter()
                        .map(NativeResources::lazy_graph_reserve_bytes)
                        .max()
                        .unwrap_or(0)
                        .div_ceil(1 << 20);
                    if lazy_spec > 0 {
                        phase.finish(format!(
                            "concurrency {active} · {lazy_prefill} prefill ({prefill_slots} cached) + {lazy_spec} spec ({spec_slots} cached) lazy graphs ({reserve_mib} MiB reserve)"
                        ));
                    } else {
                        phase.finish(format!(
                            "concurrency {active} · {lazy_prefill} lazy graphs ({prefill_slots} cached, {reserve_mib} MiB reserve)"
                        ));
                    }
                } else {
                    phase.finish(format!("concurrency {active}"));
                }
                if has_engram {
                    // Disk-only progress guard: only attach a byte total and advance_bytes
                    // when resident bytes > 0 (pure disk tables without resident scales stay
                    // indeterminate rather than displaying 0.0 GiB).
                    let progress_total = (resident_bytes != 0).then_some(resident_bytes);
                    let phase =
                        stage_progress.phase("Prepare embedding tables", progress_total);
                    let initial_loaded = if resident_bytes != 0 {
                        let loaded =
                            engram_loaded_bytes.load(std::sync::atomic::Ordering::Relaxed);
                        phase.advance_bytes(loaded);
                        loaded
                    } else {
                        0
                    };
                    let loaded_groups = engram_loader.finish()?;
                    if resident_bytes != 0 {
                        let final_loaded =
                            engram_loaded_bytes.load(std::sync::atomic::Ordering::Relaxed);
                        phase.advance_bytes(final_loaded.saturating_sub(initial_loaded));
                    }
                    let mut bindings = Vec::new();
                    // Rank 0 runs on CPU 1 and ranks 1..N-1 on CPUs 2..N, leaving CPU 0 free for OS IRQs.
                    // Each Engram reader group (including per-rank sharded groups) receives disjoint CPUs.
                    let mut next_engram_cpu = 1 + devices.len();
                    for (position, (ranks, tokens, prepared)) in
                        loaded_groups.into_iter().enumerate()
                    {
                        let first = ranks[0];
                        let pin_cpu_base = next_engram_cpu;
                        next_engram_cpu += table_storage[position].len();
                        let shared = crate::engram::Shared::attach_readers(
                            prepared,
                            ranks.len(),
                            tokens,
                            model.ranks[first].context as usize,
                            devices[first],
                            pin_cpu_base,
                            embedding_table_prefetch,
                        )?;
                        for (delivery_rank, local) in ranks.into_iter().enumerate() {
                            bindings.push((local, shared.clone(), delivery_rank));
                        }
                    }
                    bindings.sort_by_key(|(local, _, _)| *local);
                    model.engram = bindings
                        .into_iter()
                        .map(|(_, shared, rank)| (shared, rank))
                        .collect();
                    let describe = |storage: crate::engram::Storage| match storage {
                        crate::engram::Storage::Disk if embedding_table_resident_scales => {
                            "disk weights, RAM scales"
                        }
                        crate::engram::Storage::Disk => "disk",
                        crate::engram::Storage::Ram => "RAM",
                    };
                    // Uniform layouts keep the single label; mixed layouts list each group (or table).
                    let uniform = table_storage
                        .iter()
                        .flatten()
                        .all(|s| *s == table_storage[0][0]);
                    let label = if uniform {
                        describe(table_storage[0][0]).to_owned()
                    } else {
                        table_storage
                            .iter()
                            .enumerate()
                            .flat_map(|(group, tables)| {
                                if tables.iter().all(|s| *s == tables[0]) {
                                    vec![format!("group {group} {}", describe(tables[0]))]
                                } else {
                                    tables
                                        .iter()
                                        .enumerate()
                                        .map(|(table, storage)| {
                                            format!("{group}.{table} {}", describe(*storage))
                                        })
                                        .collect()
                                }
                            })
                            .collect::<Vec<_>>()
                            .join("; ")
                    };
                    let cache_bytes: u64 = model
                        .engram
                        .iter()
                        .filter(|(_, rank)| *rank == 0)
                        .map(|(shared, _)| shared.cache_bytes())
                        .sum();
                    let prefetch_note = if embedding_table_prefetch && has_prefetch_mailbox {
                        " · lookahead prefetch"
                    } else {
                        ""
                    };
                    let resident_note = if resident_bytes != 0 {
                        format!(" · {:.1} GiB", resident_bytes as f64 / (1u64 << 30) as f64)
                    } else {
                        String::new()
                    };
                    phase.finish(if cache_bytes == 0 {
                        format!("{label}{resident_note}")
                    } else {
                        format!(
                            "{label}{resident_note} · {:.0} MiB row cache{prefetch_note}",
                            cache_bytes as f64 / (1u64 << 20) as f64
                        )
                    });
                }
                let (planned_offload_host, max_sequence_pages) = model.allocate_caches(
                    cores,
                    stage_progress,
                    active,
                    agree,
                    options,
                    &initial,
                    embedding_host_bytes,
                )?;
                model.prepare_offload(
                    options,
                    stage_progress,
                    active,
                    planned_offload_host,
                    max_sequence_pages,
                )?;
                Ok(())
            };
            if host_payload_bytes > 0 && !has_peer_memory {
                // MappedHost weight loading makes zero CUDA calls and streams directly via
                // O_DIRECT into already-registered host allocations, allowing kernel, graph,
                // Engram, cache, and host prefix cache setup to finish in parallel.
                let rank_chunks: Vec<(Vec<super::payload::Chunk>, usize)> = model
                    .ranks
                    .iter()
                    .zip(&cores)
                    .map(|(rank, core)| {
                        super::payload::collect_mapped_host_chunks(rank, &files, core, devices.len())
                    })
                    .collect::<Result<Vec<_>>>()?;
                let (bg_progress, bg_observation) = StartupProgress::observed();
                let cancel = std::sync::atomic::AtomicBool::new(false);
                let payload_path = files.path().to_path_buf();
                let (host_load_result, runtime_result) = thread::scope(|scope| {
                    let load_phase_ref = &load_phase;
                    let cancel_ref = &cancel;
                    let host_loader = thread::Builder::new()
                        .name("flare-host-payload".into())
                        .spawn_scoped(scope, move || {
                            thread::scope(|inner| -> Result<()> {
                                let mut workers = Vec::with_capacity(rank_chunks.len());
                                for (rank_idx, (chunks, readers)) in
                                    rank_chunks.iter().enumerate()
                                {
                                    let path = payload_path.as_path();
                                    workers.push(
                                        thread::Builder::new()
                                            .name(format!("flare-host-rank-{rank_idx}"))
                                            .spawn_scoped(inner, move || {
                                                super::payload::load_mapped_host_chunks(
                                                    chunks,
                                                    &[],
                                                    path,
                                                    load_phase_ref,
                                                    *readers,
                                                    cancel_ref,
                                                    &[],
                                                )
                                                .map(|_| ())
                                            })
                                            .map_err(|e| e.to_string())?,
                                    );
                                }
                                let mut first_err = None;
                                for worker in workers {
                                    match worker.join() {
                                        Ok(Ok(())) => {}
                                        Ok(Err(error)) => {
                                            cancel_ref.store(
                                                true,
                                                std::sync::atomic::Ordering::Relaxed,
                                            );
                                            if first_err.is_none() {
                                                first_err = Some(error);
                                            }
                                        }
                                        Err(_) => {
                                            cancel_ref.store(
                                                true,
                                                std::sync::atomic::Ordering::Relaxed,
                                            );
                                            if first_err.is_none() {
                                                first_err =
                                                    Some(invalid("host payload loader panicked"));
                                            }
                                        }
                                    }
                                }
                                if let Some(error) = first_err {
                                    return Err(error);
                                }
                                Ok(())
                            })
                        });
                    let runtime_result = prepare_runtime(
                        &mut model,
                        &mut cores,
                        &bg_progress,
                        engram_loader,
                        preloaded_kernels.take(),
                    );
                    if runtime_result.is_err() {
                        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    let host_load_result = match host_loader {
                        Ok(handle) => match handle.join() {
                            Ok(result) => result,
                            Err(_) => Err(invalid("host payload coordinator panicked")),
                        },
                        Err(error) => Err(error.to_string().into()),
                    };
                    (host_load_result, runtime_result)
                });
                host_load_result?;
                runtime_result?;
                model.parallel(&cores, &files, |rank, core, _| {
                    rank.apply_payload_relocations(core)
                })?;
                // Wave 31 FC-C4: Release page cache strictly after both verification and
                // `flare-host-payload` have joined.
                Files::release_page_cache(&files);
                load_phase.finish(format!(
                    "{:.1} GiB",
                    payload_bytes as f64 / (1u64 << 30) as f64
                ));
                progress.replay_completed(&bg_observation.completed_phases());
            } else {
                if host_payload_bytes > 0 {
                    model.parallel(&cores, &files, |rank, core, path| {
                        rank.load_mapped_host_payload(path, core, &load_phase, devices.len())
                    })?;
                }
                model.parallel(&cores, &files, |rank, core, _| {
                    rank.apply_payload_relocations(core)
                })?;
                load_phase.finish(format!(
                    "{:.1} GiB",
                    payload_bytes as f64 / (1u64 << 30) as f64
                ));
                prepare_runtime(
                    &mut model,
                    &mut cores,
                    progress,
                    engram_loader,
                    preloaded_kernels.take(),
                )?;
                Files::release_page_cache(&files);
            }
        }
        #[cfg(feature = "server")]
        if let Some(handle) = frontend_preload {
            model.preloaded_frontend = handle.join().ok().flatten();
        }
        Ok(model)
    }

    #[cfg(feature = "server")]
    pub(crate) fn take_preloaded_frontend(&mut self) -> Option<crate::server::PreloadedFrontend> {
        self.preloaded_frontend.take()
    }

    /// Resolve the host prefix store configuration, map and register its
    /// pools, and scan its record directory.
    unsafe fn prepare_offload(
        &mut self,
        options: &LoadOptions,
        progress: &StartupProgress,
        max_active: usize,
        planned_host_budget: Option<u64>,
        max_sequence_pages: NonZeroU64,
    ) -> Result<()> {
        if !options.prefix_cache.enabled() {
            return Ok(());
        }
        let phase = progress.phase("Prepare host prefix cache", None);
        let identity = offload_identity(&self.server_config)?;
        let geometry = self
            .ranks
            .iter()
            .map(|rank| {
                rank.cache_geometry()
                    .cloned()
                    .ok_or_else(|| invalid("rank lacks cache geometry"))
            })
            .collect::<Result<Vec<_>>>()?;
        let contexts: Vec<_> = self
            .ranks
            .iter()
            .map(|rank| (rank.offload_context() as usize, rank.device))
            .collect();
        let contract: crate::model::PreparedContract =
            serde_json::from_value(self.server_config["model_contract"].clone())
                .map_err(|error| invalid(format!("invalid prepared contract: {error}")))?;
        let manifest = self.ranks[0].execution_manifest()?;
        let staging = crate::offload::input_staging_bytes(&contract, |name| {
            manifest
                .buffers
                .iter()
                .find(|buffer| buffer.name == name)
                .map(|buffer| buffer.nbytes as u64)
        })?;
        let shard = self
            .cluster
            .as_ref()
            .map(|cluster| (cluster.rank, cluster.world));
        let integrated = self.ranks.iter().any(|rank| rank.integrated);
        let prepared = crate::offload::prepare_with_inputs_budget_with_progress(
            &options.prefix_cache,
            identity,
            geometry,
            contexts,
            crate::offload::PrepareInputs {
                max_active,
                input_staging: staging,
                shard,
                integrated,
                max_sequence_pages: Some(max_sequence_pages),
            },
            planned_host_budget,
            |step| phase.detail(step),
        )?;
        phase.finish(self.attach_offload(prepared)?);
        Ok(())
    }

    fn attach_offload(&mut self, prepared: crate::offload::Preparation) -> Result<String> {
        let copiers = crate::offload::transfer::Copiers::with_gate(
            self.gpu_codec_cubins.clone(),
            self.copy_gate.clone(),
        );
        Ok(self.offload.attach(prepared, &copiers)?)
    }

    pub fn copy_gate(&self) -> Option<std::sync::Arc<crate::offload::CopyEngineGate>> {
        self.copy_gate.clone()
    }

    fn parallel<F: super::payload::Files>(
        &mut self,
        cores: &[Core],
        archive: &F,
        operation: impl Fn(&mut NativeResources, &Core, &F) -> Result<()> + Sync,
    ) -> Result<()> {
        thread::scope(|scope| {
            let mut workers = Vec::new();
            for (index, (rank, core)) in self.ranks.iter_mut().zip(cores).enumerate() {
                let operation = &operation;
                workers.push(
                    thread::Builder::new()
                        .name(format!("flare-load-{index}"))
                        .spawn_scoped(scope, move || {
                            operation(rank, core, archive)
                                .map_err(|error| invalid(format!("rank {index}: {error}")))
                        })
                        .map_err(|error| error.to_string())?,
                );
            }
            // Join every rank before any error can release shared reservations.
            let results: Vec<_> = workers
                .into_iter()
                .map(|worker| {
                    worker
                        .join()
                        .unwrap_or_else(|_| Err(invalid("rank loader panicked")))
                })
                .collect();
            results.into_iter().collect()
        })
    }

    pub fn manifests(&self) -> Result<Vec<ExecutionManifest>> {
        self.ranks
            .iter()
            .enumerate()
            .map(|(index, rank)| {
                let mut manifest = rank.execution_manifest()?;
                manifest.offload = self.offload.binding(index).map(|b| {
                    crate::offload::Binding::new(
                        b,
                        self.gpu_codec_cubins.clone(),
                        self.copy_gate.clone(),
                    )
                });
                if let Some((shared, delivery_rank)) = self.engram.get(index) {
                    let events = shared
                        .index
                        .tables
                        .iter()
                        .map(|t| {
                            rank.events
                                .get(&t.event)
                                .map(|event| *event as usize)
                                .ok_or_else(|| invalid("Engram readiness event missing"))
                        })
                        .collect::<Result<_>>()?;
                    manifest.engram = Some(crate::engram::Binding {
                        shared: shared.clone(),
                        rank: *delivery_rank,
                        events,
                    });
                }
                let (logical_rank, world) = self
                    .cluster
                    .as_ref()
                    .map_or((index, self.ranks.len()), |c| (c.rank, c.world));
                let peer_ranks = (self.cluster.is_none() && self.ranks.len() == world)
                    .then_some(self.ranks.as_slice());
                manifest.host_embed =
                    rank.host_embed_binding(logical_rank, world, &manifest, peer_ranks)?;
                Ok(manifest)
            })
            .collect()
    }

    /// Digest of the authenticated core envelope used to load this model.
    pub fn core_envelope_digest(&self) -> [u8; 32] {
        self.core_envelope_digest
    }

    pub fn server_config(&self) -> &serde_json::Value {
        &self.server_config
    }

    /// This file's rank of a multi-host model, or None when every rank is local.
    pub fn cluster(&self) -> Option<&ClusterRank> {
        self.cluster.as_ref()
    }

    /// The host prefix store this process prepared, before the model worker opens it.
    pub fn offload(&self) -> Option<&crate::offload::Shared> {
        self.offload.shared()
    }

    /// Embedded per-rank GPU KV codec cubins loaded when `--lossless-kv-compression gpu` is active.
    pub fn gpu_codec_cubins(&self) -> &[std::sync::Arc<Vec<u8>>] {
        &self.gpu_codec_cubins
    }

    /// The RoCE transport local rank `rank` launches, if any.
    pub fn roce(&self, rank: usize) -> Option<&RoceSpec> {
        self.roce.get(rank).and_then(Option::as_ref)
    }
}

/// Three-phase cross-rank teardown barrier:
/// 1. Drain every rank (stop workers without short-circuiting and synchronize contexts)
///    before any rank unmaps peer-accessible `Memory::Device` or `Memory::MappedHost` allocations.
/// 2. Join Engram threads and reset host offload while `MappedHost` mailboxes and CUDA contexts
///    remain live, then destroy graphs, modules, and allocations across every rank.
/// 3. Release green contexts, shared VA reservations, and CUDA contexts (rank zero last).
///
/// Returns `false` without executing later phases if any rank fails to confirm drain.
fn teardown_model_ranks<R>(
    ranks: &mut Vec<R>,
    mut drain_rank: impl FnMut(&mut R) -> bool,
    release_host_subsystems: impl FnOnce(),
    mut destroy_rank: impl FnMut(&mut R) -> bool,
    mut release_rank_context: impl FnMut(R),
) -> bool {
    let mut all_drained = true;
    for rank in ranks.iter_mut().rev() {
        let drained = drain_rank(rank);
        all_drained &= drained;
    }
    if !all_drained {
        return false;
    }
    release_host_subsystems();
    let mut all_destroyed = true;
    for rank in ranks.iter_mut().rev() {
        let destroyed = destroy_rank(rank);
        all_destroyed &= destroyed;
    }
    if !all_destroyed {
        return false;
    }
    while let Some(rank) = ranks.pop() {
        release_rank_context(rank);
    }
    true
}

impl Drop for NativeModel {
    fn drop(&mut self) {
        // `FLARE_SHUTDOWN_TIMING=1` reports how long each part of the release takes (stderr).
        let timing = matches!(
            std::env::var("FLARE_SHUTDOWN_TIMING")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "true" | "on" | "yes")
        );
        let parts = std::cell::RefCell::new(Vec::new());
        let begin = std::cell::Cell::new(std::time::Instant::now());
        let lap = |label: String| {
            parts
                .borrow_mut()
                .push(format!("{label} {:.2}s", begin.get().elapsed().as_secs_f64()));
            begin.set(std::time::Instant::now());
        };
        let engram = &mut self.engram;
        let offload = &mut self.offload;
        let mut next_rank_label = self.ranks.len();
        let completed = teardown_model_ranks(
            &mut self.ranks,
            NativeResources::drain_execution_context,
            || {
                lap("drain contexts".into());
                // Join background Engram reader threads and tear down host prefix offload while
                // `MappedHost` mailboxes and CUDA contexts remain live on every rank.
                engram.clear();
                lap("embedding tables".into());
                offload.reset();
                lap("host prefix store".into());
            },
            NativeResources::destroy_execution_resources,
            |mut rank| {
                next_rank_label = next_rank_label.saturating_sub(1);
                rank.release_reservations_and_context();
                lap(format!("rank {next_rank_label}"));
            },
        );
        if !completed {
            let retained_offload = std::mem::take(&mut self.offload);
            let retained_engram = std::mem::take(&mut self.engram);
            let retained = std::mem::take(&mut self.ranks);
            std::mem::forget(retained_offload);
            std::mem::forget(retained_engram);
            std::mem::forget(retained);
        }
        if timing {
            eprintln!("Model release: {}", parts.borrow().join(" · "));
        }
    }
}

/// Namespace host records by model and the continuation state maintained by selected graphs.
pub(super) fn offload_identity(config: &serde_json::Value) -> Result<[u8; 32]> {
    let text = config["identity"]
        .as_str()
        .ok_or_else(|| invalid("model core lacks an identity"))?;
    if text.len() != 64 || !text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(invalid("model identity must be 64 hexadecimal characters"));
    }
    let mut digest = [0u8; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16)
            .map_err(|_| invalid("model identity must be hexadecimal"))?;
    }
    let widths = config["speculative_widths"]
        .as_array()
        .ok_or_else(|| invalid("selected speculative_widths must be an array"))?;
    let state = if widths.is_empty() { 0u8 } else { 1u8 };
    let mut hash = Blake2b::<U32>::new();
    hash.update(b"flare-prefix-state-v1\0");
    hash.update(digest);
    hash.update([state]);
    Ok(hash.finalize().into())
}

/// Validated imports determine access; reader declarations may include unused ranks.
fn actual_peer_readers(
    cores: &[Core],
    peers: &[protobuf::wire::PeerMemory],
) -> Vec<std::collections::HashMap<u64, Vec<usize>>> {
    let mut readers = vec![std::collections::HashMap::new(); cores.len()];
    for peer in peers {
        let owner = peer.owner as usize;
        let actual = cores
            .iter()
            .enumerate()
            .filter_map(|(rank, core)| {
                (rank == owner
                    || core.allocations.iter().any(|allocation| {
                        matches!(allocation.memory, Memory::Peer)
                            && allocation.address == Some(peer.address)
                    }))
                .then_some(rank)
            })
            .collect();
        readers[owner].insert(peer.address, actual);
    }
    readers
}

fn validate_peer_memory(cores: &[Core], peers: &[protobuf::wire::PeerMemory]) -> Result<()> {
    let mut shared = HashSet::new();
    for peer in peers {
        let owner = cores
            .get(peer.owner as usize)
            .ok_or_else(|| invalid("invalid peer-memory owner"))?;
        if !shared.insert(peer.address)
            || !peer.readers.contains(&peer.owner)
            || peer.readers.iter().collect::<HashSet<_>>().len() != peer.readers.len()
            || peer.readers.is_empty()
            || peer.readers.iter().any(|r| *r as usize >= cores.len())
            || !owner.allocations.iter().any(|a| {
                a.address == Some(peer.address)
                    && a.extent() as u64 == peer.nbytes
                    && matches!(a.memory, Memory::Device)
            })
        {
            return Err(invalid(
                "peer memory must name one owned device allocation and valid readers",
            ));
        }
    }
    for (rank, core) in cores.iter().enumerate() {
        for allocation in core
            .allocations
            .iter()
            .filter(|a| matches!(a.memory, Memory::Peer))
        {
            if !peers.iter().any(|peer| {
                peer.owner as usize != rank
                    && Some(peer.address) == allocation.address
                    && peer.nbytes == allocation.nbytes as u64
                    && peer.readers.contains(&(rank as u32))
            }) {
                return Err(invalid(
                    "peer allocation must name another rank's shared memory this rank reads",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use protobuf::wire;

    #[test]
    fn actual_imports_preserve_tp16_static_access_and_scope_dcp_cache_access() {
        for group_size in [8, 16] {
            for overdeclared in [false, true] {
                let address = |owner: usize, dynamic: bool| {
                    0x200000000000 + ((owner * 2 + usize::from(dynamic)) as u64) * (1 << 30)
                };
                let mut peers = Vec::new();
                for owner in 0..16 {
                    for dynamic in [false, true] {
                        peers.push(wire::PeerMemory {
                            owner: owner as u32,
                            address: address(owner, dynamic),
                            nbytes: 8 << 20,
                            readers: (0..16)
                                .filter(|rank| {
                                    overdeclared
                                        || !dynamic
                                        || rank / group_size == owner / group_size
                                })
                                .map(|rank| rank as u32)
                                .collect(),
                        });
                    }
                }
                let cores: Vec<_> = (0..16)
                    .map(|rank| {
                        let allocations = peers
                            .iter()
                            .filter(|peer| {
                                let dynamic = peer.address == address(peer.owner as usize, true);
                                !dynamic || rank / group_size == peer.owner as usize / group_size
                            })
                            .map(|peer| {
                                let owned = peer.owner as usize == rank;
                                let dynamic = peer.address == address(peer.owner as usize, true);
                                wire::Allocation {
                                    name: format!("allocation-{:x}", peer.address),
                                    address: Some(peer.address),
                                    alignment: 2 << 20,
                                    nbytes: if owned && dynamic { 0 } else { peer.nbytes },
                                    memory: if owned {
                                        wire::Memory::Device
                                    } else {
                                        wire::Memory::Peer
                                    } as i32,
                                    sizing: (owned && dynamic).then_some(wire::Sizing {
                                        capacity: 1,
                                        unit_bytes: 2 << 20,
                                        maximum: 4,
                                    }),
                                    ..Default::default()
                                }
                            })
                            .collect();
                        protobuf::decode(wire::BundleIndex {
                            architecture: vec![12, 0],
                            context: Some(Default::default()),
                            allocations,
                            ..Default::default()
                        })
                        .unwrap()
                    })
                    .collect();
                validate_peer_memory(&cores, &peers).unwrap();
                let actual = actual_peer_readers(&cores, &peers);
                for owner in 0..16 {
                    assert_eq!(actual[owner].len(), 2);
                    assert_eq!(
                        actual[owner][&address(owner, false)],
                        (0..16).collect::<Vec<_>>()
                    );
                    let first = owner / group_size * group_size;
                    assert_eq!(
                        actual[owner][&address(owner, true)],
                        (first..first + group_size).collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    fn disabled_offload_needs_no_model_metadata_or_cuda_resources() {
        let progress = StartupProgress::silent();
        let mut model = NativeModel {
            core_envelope_digest: [0; 32],
            _core_files: Vec::new(),
            ranks: Vec::new(),
            server_config: serde_json::Value::Null,
            engram: Vec::new(),
            offload: Default::default(),
            copy_gate: None,
            cluster: None,
            roce: Vec::new(),
            gpu_codec_cubins: Vec::new(),
            #[cfg(feature = "server")]
            preloaded_frontend: None,
        };
        for prefix_cache in [
            crate::offload::PrefixCacheOffload::default(),
            crate::offload::PrefixCacheOffload {
                compression: Default::default(),
                memory_bytes: Some(0),
                disk: Some("unopened-prefix-cache".into()),
                disk_limit: Some(0),
                drain_on_shutdown: Default::default(),
                max_age: std::time::Duration::ZERO,
                pool: None,
            },
        ] {
            let options = LoadOptions {
                prefix_cache,
                ..Default::default()
            };
            unsafe {
                model.prepare_offload(&options, &progress, 1, None, NonZeroU64::MIN).unwrap();
            }
            assert!(model.offload.shared().is_none());
        }
        let options = LoadOptions {
            prefix_cache: crate::offload::PrefixCacheOffload {
                memory_bytes: Some(1 << 30),
                ..Default::default()
            },
            ..Default::default()
        };
        let error =
            unsafe { model.prepare_offload(&options, &progress, 1, None, NonZeroU64::MIN) }.unwrap_err();
        assert!(error.to_string().contains("lacks an identity"));
    }

    #[test]
    fn peer_ownership_covers_virtual_extents_before_cache_backing() {
        let address = 0x200000000000;
        for dynamic in [false, true] {
            let extent = if dynamic { 8 << 20 } else { 2 << 20 };
            let allocation = wire::Allocation {
                name: "cache".into(),
                address: Some(address),
                alignment: 65536,
                nbytes: if dynamic { 0 } else { extent },
                sizing: dynamic.then_some(wire::Sizing {
                    capacity: 1,
                    unit_bytes: 2 << 20,
                    maximum: 4,
                }),
                ..Default::default()
            };
            let import = wire::Allocation {
                name: "peer-cache".into(),
                address: Some(address),
                alignment: 65536,
                nbytes: extent,
                memory: wire::Memory::Peer as i32,
                ..Default::default()
            };
            let cores: Vec<_> = [allocation, import]
                .into_iter()
                .map(|allocation| {
                    protobuf::decode(wire::BundleIndex {
                        architecture: vec![12, 0],
                        context: Some(Default::default()),
                        allocations: vec![allocation],
                        ..Default::default()
                    })
                    .unwrap()
                })
                .collect();
            let mut peers = vec![wire::PeerMemory {
                owner: 0,
                address,
                nbytes: extent,
                readers: vec![0, 1],
            }];
            validate_peer_memory(&cores, &peers).unwrap();
            assert_eq!(actual_peer_readers(&cores, &peers)[0][&address], [0, 1]);
            peers[0].nbytes /= 2;
            assert!(validate_peer_memory(&cores, &peers).is_err());
            peers[0].nbytes = extent;
            peers[0].readers.pop();
            assert!(validate_peer_memory(&cores, &peers).is_err());
            let owner_only = &cores[..1];
            validate_peer_memory(owner_only, &peers).unwrap();
            assert_eq!(actual_peer_readers(owner_only, &peers)[0][&address], [0]);
        }
    }

    #[test]
    fn copy_gate_policy_gates_pcie_kernel_peer_access_without_blocking_nvlink_or_single_rank() {
        // Single-host PCIe TP>=2 with kernel-only Memory::Peer access (no Node::Copy(Peer))
        // must enable CopyEngineGate and gate all peer-access graphs.
        assert_eq!(copy_gate_policy(4, false, false, true), (true, true));
        // Single-host PCIe TP>=2 with both Node::Copy(Peer) and kernel peer access.
        assert_eq!(copy_gate_policy(4, false, true, true), (true, true));
        // Single-host PCIe TP>=2 with no peer-touching graphs does not enable the gate.
        assert_eq!(copy_gate_policy(4, false, false, false), (true, false));
        // All-NVLink TP>=2 with SM kernel P2P (no Node::Copy(Peer)) skips PCIe gating.
        assert_eq!(copy_gate_policy(4, true, false, true), (false, false));
        // All-NVLink TP>=2 with explicit Node::Copy(Peer) still gates those copy graphs.
        assert_eq!(copy_gate_policy(4, true, true, true), (false, true));
        // Single-rank / multi-host RoCE rank does not enable PCIe peer-access gating.
        assert_eq!(copy_gate_policy(1, false, false, false), (false, false));
    }

    #[test]
    fn teardown_model_ranks_enforces_three_phase_cross_rank_barrier() {
        let events = std::cell::RefCell::new(Vec::new());
        let mut ranks = vec![0usize, 1, 2, 3];
        let ok = teardown_model_ranks(
            &mut ranks,
            |rank| {
                events.borrow_mut().push(format!("drain-{rank}"));
                true
            },
            || events.borrow_mut().push("host-subsystems".into()),
            |rank| {
                events.borrow_mut().push(format!("destroy-{rank}"));
                true
            },
            |rank| events.borrow_mut().push(format!("release-ctx-{rank}")),
        );
        assert!(ok);
        assert!(ranks.is_empty());
        assert_eq!(
            events.into_inner(),
            vec![
                "drain-3",
                "drain-2",
                "drain-1",
                "drain-0",
                "host-subsystems",
                "destroy-3",
                "destroy-2",
                "destroy-1",
                "destroy-0",
                "release-ctx-3",
                "release-ctx-2",
                "release-ctx-1",
                "release-ctx-0",
            ]
        );
    }

    #[test]
    fn teardown_model_ranks_drains_all_ranks_and_retains_resources_on_failed_drain() {
        let events = std::cell::RefCell::new(Vec::new());
        let mut ranks = vec![0usize, 1, 2, 3];
        let ok = teardown_model_ranks(
            &mut ranks,
            |rank| {
                events.borrow_mut().push(format!("drain-{rank}"));
                *rank != 2
            },
            || events.borrow_mut().push("host-subsystems".into()),
            |rank| {
                events.borrow_mut().push(format!("destroy-{rank}"));
                true
            },
            |rank| events.borrow_mut().push(format!("release-ctx-{rank}")),
        );
        assert!(!ok);
        assert_eq!(ranks, vec![0, 1, 2, 3]);
        // Every rank still attempts Phase 1 drain without short-circuiting, while Phases 2 and 3
        // are skipped so P2P Device memory, MappedHost mailboxes, and Engram/offload stay live.
        assert_eq!(
            events.into_inner(),
            vec!["drain-3", "drain-2", "drain-1", "drain-0"]
        );
    }
}

/// Verified identity of an authorized core, taken from signed metadata only.
///
/// Distribution uses this to place a core by its actual model, hardware, and
/// tensor-parallel deployment rather than by file names or unverified claims.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreIdentity {
    /// Signed model identity, e.g. `deepseek-v4.1-flash`.
    pub model: String,
    /// Signed hardware identity when the core records one.
    pub hardware: String,
    /// Selected deployment's tensor-parallel size.
    pub tensor_parallel: u32,
    /// Selected deployment's compute capabilities as `[major, minor]`.
    pub architecture: Vec<i32>,
    /// `true` when the core uses the payload format.
    pub payload_format: bool,
    /// Signed multi-host topology, when the core declares a cluster.
    pub cluster: Option<ClusterIdentity>,
}

/// Signed cluster topology of a prepared deployment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterIdentity {
    pub world: u32,
    pub export: String,
}

/// Identity of an authenticated legacy model index.
///
/// Only signed index fields are read: the contract's model id, the rank count as
/// the tensor-parallel size, and the first rank's compute capability. Legacy
/// cores carry no separate hardware identity, so the field stays empty rather
/// than borrowing the core identity string.
pub(crate) fn legacy_identity(
    index: &crate::runtime_core::protobuf::wire::ModelIndex,
) -> crate::Result<CoreIdentity> {
    let contract = index.contract.as_ref();
    let model = contract
        .map(|contract| contract.model_id.clone())
        .filter(|model| !model.is_empty())
        .ok_or_else(|| crate::Error::from("legacy core has no model identity"))?;
    let architecture = index
        .ranks
        .first()
        .map(|rank| rank.architecture.clone())
        .unwrap_or_default();
    // A copy holding one separately served rank of a multi-host core carries
    // only that rank's bundle, so the signed cluster world size is the deployment's
    // tensor-parallel size. Cores without a cluster keep the rank count.
    let tensor_parallel = match index.cluster.as_ref() {
        Some(cluster) if cluster.world != 0 => cluster.world,
        _ => u32::try_from(index.ranks.len())
            .map_err(|_| crate::Error::from("legacy core rank count overflow"))?,
    };
    Ok(CoreIdentity {
        model,
        hardware: String::new(),
        tensor_parallel,
        architecture,
        payload_format: false,
        cluster: index.cluster.as_ref().map(|cluster| ClusterIdentity {
            world: cluster.world,
            export: cluster.export_id.clone(),
        }),
    })
}

impl AuthorizedCore {
    /// The verified identity of this core's selected deployment.
    pub fn identity(&self) -> crate::Result<CoreIdentity> {
        match &self.kind {
            crate::runtime_core::protection::AuthorizedKind::Payload(core) => {
                let (model, hardware, tensor_parallel, architecture) = core.identity_parts()?;
                Ok(CoreIdentity {
                    model,
                    hardware,
                    tensor_parallel,
                    architecture,
                    payload_format: true,
                    cluster: core.cluster_identity(),
                })
            }
            crate::runtime_core::protection::AuthorizedKind::Legacy { index, .. } => {
                legacy_identity(index)
            }
        }
    }
}

#[cfg(test)]
mod identity_tests {
    use super::*;
    use crate::core::{PayloadId, container, export, schema::wire};
    use crate::runtime_core::Publisher;
    use ring::signature::{Ed25519KeyPair, KeyPair};

    fn published(
        dir: &std::path::Path,
        model: &str,
        hardware: &str,
        tp: u32,
    ) -> (Publisher, Vec<u8>) {
        let payload = b"identity payload".to_vec();
        let id = PayloadId::of(&payload);
        let raw = dir.join("weights.bin");
        std::fs::write(&raw, &payload).unwrap();
        let graph = dir.join("graph.bin");
        std::fs::write(&graph, b"graph-bytes").unwrap();
        let rng = ring::rand::SystemRandom::new();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Identity".into(),
            namespace: "identity".into(),
            public_key,
            development: false,
        };
        let contract = crate::runtime_core::wire::ServingContract {
            model_id: model.into(),
            served_names: vec!["recipe-alias".into()],
            identity: format!("{model}-{hardware}"),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(crate::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![crate::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let rank = wire::RankBody {
            rank: 0,
            deployment_id: format!("{hardware}-tp{tp}"),
            context: Some(Default::default()),
            allocations: vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: payload.len() as u64,
                alignment: 4096,
                ..Default::default()
            }],
            initializers: vec![wire::Initializer {
                allocation: "device-0".into(),
                destination_offset: 0,
                source: Some(wire::PayloadUse {
                    slice: Some(wire::PayloadSlice {
                        payload_id: id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: payload.len() as u64,
                    }),
                    role: wire::PayloadRole::Weights as i32,
                }),
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                resource: 0,
                node_count: 1,
                ..Default::default()
            }],
            ..Default::default()
        };
        let request = export::PublishRequest {
            core: wire::CoreBody {
                model_identity: model.into(),
                hardware_identity: hardware.into(),
                frontend: Some(crate::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    crate::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "identity".into(),
                    official_source: "https://huggingface.co/identity/model".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![export::PublishDeployment {
                payloads: vec![],
                body: wire::DeploymentBody {
                    deployment_id: format!("{hardware}-tp{tp}"),
                    architecture: vec![12, 0],
                    tensor_parallel: tp,
                    contract: Some(contract),
                    ..Default::default()
                },
                ranks: (0..tp)
                    .map(|index| export::PublishRank {
                        body: wire::RankBody {
                            rank: index,
                            ..rank.clone()
                        },
                        payloads: if index == 0 {
                            vec![export::PublishPayload {
                                role: wire::PayloadRole::Weights,
                                relative: "weights/layer-000.safetensors".into(),
                                tensor: Some(container::COMPANION_TENSOR.into()),
                                source: container::Slice::new(
                                    std::sync::Arc::new(std::fs::File::open(&raw).unwrap()),
                                    0,
                                    payload.len() as u64,
                                )
                                .unwrap(),
                                id,
                            }]
                        } else {
                            Vec::new()
                        },
                        resources: vec![export::PublishResource {
                            kind: wire::ExecutableKind::Graph,
                            path: graph.clone(),
                            nbytes: 11,
                        }],
                    })
                    .collect(),
            }],
            core_id: [21u8; 32],
            public_key,
            accepted: "identity".into(),
            no_weights: false,
        };
        export::publish(&request, &key, export::Destination::Directory(dir)).unwrap();
        let metadata = crate::core::reader::Metadata::open(dir).unwrap();
        (publisher, metadata.envelope)
    }

    #[test]
    fn legacy_identity_reads_the_signed_index_fields() {
        let mut index = crate::runtime_core::protobuf::wire::ModelIndex {
            version: 4,
            ..Default::default()
        };
        index.contract = Some(crate::runtime_core::wire::ServingContract {
            model_id: "qwen3.8-flash".into(),
            identity: "core-identity".into(),
            ..Default::default()
        });
        for (architecture, rank) in [(vec![12, 0], 0u32), (vec![12, 0], 1)] {
            let mut bundle = crate::runtime_core::protobuf::wire::BundleIndex::default();
            bundle.architecture = architecture;
            bundle.execution = None;
            index.ranks.push(bundle);
            let _ = rank;
        }
        // Architecture is recorded per rank's bundle header in the index itself.
        let identity = legacy_identity(&index).unwrap();
        assert_eq!(identity.model, "qwen3.8-flash");
        assert!(!identity.payload_format);
        assert_eq!(identity.tensor_parallel, 2);
        assert!(
            identity.hardware.is_empty(),
            "legacy has no hardware identity"
        );

        // A separately served rank of a multi-host legacy core holds one rank
        // bundle; the signed cluster world size is the deployment's TP.
        let mut single = index.clone();
        single.ranks.truncate(1);
        single.cluster = Some(crate::runtime_core::protobuf::wire::Cluster {
            world: 4,
            export_id: "cluster".into(),
        });
        let identity = legacy_identity(&single).unwrap();
        assert_eq!(identity.tensor_parallel, 4, "single-host copy reported 1");

        // A legacy index without a signed contract model id is rejected, never guessed.
        index.contract = None;
        assert!(legacy_identity(&index).is_err());
    }

    #[test]
    fn payload_identity_comes_from_signed_metadata() {
        let scratch = std::env::temp_dir().join(format!("helios-identity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&scratch);
        std::fs::create_dir_all(&scratch).unwrap();
        let (publisher, _envelope) = published(&scratch, "deepseek-v4.1-flash", "gb202", 2);
        let verified = crate::runtime_core::VerifiedCore::open(
            &scratch,
            std::slice::from_ref(&publisher),
            None,
        )
        .unwrap();
        let authorized = verified.authorize("identity", false).unwrap();
        assert_eq!(authorized.model_names().unwrap(), vec!["deepseek-v4.1-flash", "recipe-alias"]);
        let identity = authorized.identity().unwrap();
        assert_eq!(identity.model, "deepseek-v4.1-flash");
        assert_eq!(identity.hardware, "gb202");
        assert_eq!(identity.tensor_parallel, 2);
        assert_eq!(identity.architecture, vec![12, 0]);
        assert!(identity.payload_format);

        // A single served rank of a multi-host deployment still reports the full
        // deployment TP, both before and after authorization.
        let single = crate::runtime_core::VerifiedCore::open(
            &scratch,
            std::slice::from_ref(&publisher),
            Some(1),
        )
        .unwrap();
        let before = single.identity().unwrap();
        assert_eq!(before.model, "deepseek-v4.1-flash");
        assert_eq!(before.tensor_parallel, 2);
        assert!(before.cluster.is_none());
        let single = single.authorize("identity", false).unwrap();
        let after = single.identity().unwrap();
        assert_eq!(after.tensor_parallel, 2);
        assert_eq!(
            after,
            CoreIdentity {
                cluster: None,
                ..before
            }
        );
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn persistent_worker_topology_rejects_multi_rank_and_cluster_cores() {
        let worker_core = || Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [10, 3],
            allocations: vec![],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: Some(protobuf::wire::Execution {
                persistent_workers: vec![protobuf::wire::PersistentWorker {
                    worker_sm_count: 8,
                    graph: "worker_loop".into(),
                    stop_flag: Some(protobuf::wire::Reference {
                        allocation: "worker_ctrl".into(),
                        offset: 0,
                    }),
                    metrics: None,
                    metrics_count: 0,
                }],
                ..Default::default()
            }),
            context: super::super::format::Context::default(),
        };
        let plain_core = || Core {
            execution: Some(protobuf::wire::Execution::default()),
            ..worker_core()
        };
        let cluster = ClusterRank {
            world: 2,
            rank: 0,
            export_id: "cluster-export".into(),
        };

        validate_persistent_worker_topology(&[worker_core()], None).unwrap();
        validate_persistent_worker_topology(&[plain_core(), plain_core()], None).unwrap();
        validate_persistent_worker_topology(&[plain_core()], Some(&cluster)).unwrap();

        let multi_err = validate_persistent_worker_topology(&[worker_core(), worker_core()], None)
            .unwrap_err()
            .to_string();
        assert!(multi_err.contains("single-rank"), "{multi_err}");

        let cluster_err = validate_persistent_worker_topology(&[worker_core()], Some(&cluster))
            .unwrap_err()
            .to_string();
        assert!(cluster_err.contains("single-rank"), "{cluster_err}");
    }
}
