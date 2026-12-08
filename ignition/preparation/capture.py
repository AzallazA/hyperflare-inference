# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compile prepared model forwards and capture CUDA graphs for their shapes."""

from contextlib import ExitStack, contextmanager, nullcontext
import os
from time import monotonic

import torch

from ignition.progress import graph_catalog, phase

from .aot import ForwardCache, allocation_order
from .collectives import warmup_wait
from .compilation import _defer_full_collection
from .export_speed import forward_compile_settings, retain_compiled_forwards
from .host_memory import release_unused
from .memory_inventory import _cublas_workspace_sizes
from .runtime_core import capture_graph, instantiate_graph, record_export_graph


@contextmanager
def _capture_collectives(collective, *, stream):
    raw = (() if collective is None
           else tuple(collective) if isinstance(collective, (tuple, list))
           else (collective,))
    seen = set()
    with ExitStack() as stack:
        for item in raw:
            if item is not None and id(item) not in seen:
                seen.add(id(item))
                stack.enter_context(item.capture(stream=stream))
        yield


_warmup_streams = {}
_warmup_pools = {}


def _warmup_stream(device):
    """Return the per-device stream that eager warmups run on.

    PyTorch caches one cuBLAS/cuBLASLt workspace per (handle, stream).
    Warmups allocate inside transient storage, so their workspaces must
    stay off the capture stream: the first capture then allocates the
    stream's workspace inside the recording pool, and the cache retains
    it for every graph the stream captures afterward.
    """
    # The stream must be created outside PyTorch's round-robin pool: a
    # caller's later torch.cuda.Stream can alias a pool stream, and
    # workspaces are cached per CUDA stream, so an aliased capture stream
    # would reuse a warmup workspace's transient address. The stream and
    # its CUDA handle live for the life of the process.
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        stream = _warmup_streams.get(index)
        if stream is None:
            from cuda.bindings import driver as cuda

            status, handle = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cannot create warmup stream: {status}")
            stream = _warmup_streams[index] = torch.cuda.ExternalStream(int(handle), device=device)
    return stream


def _seed_warmup_workspaces(stream, device, pool=None):
    """Seed the calling thread's warmup-stream workspace in a dedicated pool.

    Workspaces are cached per thread's cuBLAS handle, so seeding runs on
    each capture call under the ambient BLAS backend, the backend the
    warmups use. A workspace created inside transient storage keeps its
    address in the cache after the transient backing is released, and a
    later call could reuse it. When ``pool`` is omitted, seeding uses a
    module-level pool outside transient storage, caller-owned pools, and
    the exported graph pool. When an export storage supplies
    ``warmup_pool()``, seeding uses that persistent pool instead so the
    backing stays mapped outside transient storage, ``storage.pool``, and
    ``storage.graph_pool`` while remaining inside declared core mappings.
    """
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        if pool is None:
            pool = _warmup_pools.get(index)
            if pool is None:
                pool = _warmup_pools[index] = torch.cuda.MemPool()
    with torch.cuda.device(index), torch.cuda.stream(stream), torch.cuda.use_mem_pool(pool):
        operand = torch.empty((512, 512), dtype=torch.bfloat16, device=device)
        bias = torch.empty((512,), dtype=torch.bfloat16, device=device)
        out = torch.empty_like(operand)
        torch.mm(operand, operand, out=out)
        torch.addmm(bias, operand, operand, out=out)
    stream.synchronize()


def _seed_auxiliary_workspaces(session, device, *, warmup_storage, pool=None):
    """Seed an overlap stream's cuBLAS workspace outside transient warmup storage.

    An auxiliary stream that runs cuBLAS ops during both eager warmups and
    graph capture cannot allocate its cached workspace from transient warmup
    storage, which is unmapped after warmup, nor from an unexported warmup pool
    during core export. Seeding inside the exported graph pool (or ``pool`` when
    explicitly provided, e.g. ``warmup_pool`` prior to cuBLAS workspace trimming)
    keeps the cached workspace mapped across warmups without prematurely
    populating ``graph_pool`` before ``_clear_warmup_cublas_workspaces``.
    """
    arena = getattr(session, "_scratch_arena", None)
    aux = getattr(arena, "_auxiliary_stream", None)
    extra = getattr(session, "_extra_auxiliary_streams", ()) or ()
    streams = []
    seen = set()
    for candidate in (aux, *extra):
        if candidate is None:
            continue
        key = _stream_handle(candidate) or id(candidate)
        if key not in seen:
            seen.add(key)
            streams.append(candidate)
    if not streams:
        return
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
    target_pool = getattr(warmup_storage, "graph_pool", None) if pool is None else pool
    for target_stream in streams:
        pool_ctx = nullcontext() if target_pool is None else torch.cuda.use_mem_pool(target_pool)
        with torch.cuda.device(index), torch.cuda.stream(target_stream), pool_ctx:
            operand = torch.empty((512, 512), dtype=torch.bfloat16, device=device)
            bias = torch.empty((512,), dtype=torch.bfloat16, device=device)
            out = torch.empty_like(operand)
            torch.mm(operand, operand, out=out)
            torch.addmm(bias, operand, operand, out=out)
            batched = operand.view(1, 512, 512)
            torch.bmm(batched, batched, out=out.view(1, 512, 512))
        target_stream.synchronize()


def _track_capture_min_compute_sms():
    from b12x._lib.utils.device import track_capture_min_compute_sms

    return track_capture_min_compute_sms()


def _track_capture_cooperative_policies():
    from ignition.runtime_patches.static_triton import track_capture_cooperative_policies

    return track_capture_cooperative_policies()


def _clear_warmup_cublas_workspaces_enabled():
    raw = os.environ.get("FLARE_CLEAR_WARMUP_CUBLAS_WORKSPACES", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _trim_cublas_workspaces_enabled():
    raw = os.environ.get("FLARE_TRIM_CUBLAS_WORKSPACES", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _pool_id(pool):
    if pool is None:
        return None
    if isinstance(pool, tuple) and len(pool) == 2 and all(type(v) is int for v in pool):
        return pool
    pool_id = getattr(pool, "id", None)
    if isinstance(pool_id, tuple) and len(pool_id) == 2 and all(type(v) is int for v in pool_id):
        return pool_id
    return None


def _stream_handle(stream):
    if isinstance(stream, int):
        return stream
    handle = getattr(stream, "cuda_stream", None)
    return int(handle) if isinstance(handle, int) else 0


def _should_trim_cublas_workspaces(warmup_storage, pool):
    if not _trim_cublas_workspaces_enabled() or warmup_storage is None:
        return False
    if not callable(getattr(warmup_storage, "cublas_workspace_pool", None)):
        return False
    pool_id = _pool_id(pool)
    graph_pool_id = _pool_id(getattr(warmup_storage, "graph_pool", None))
    return pool_id is not None and pool_id == graph_pool_id


def _active_cublas_workspace_streams(device, exclude_streams=()):
    """Return raw CUDA stream handles holding active cuBLAS workspace blocks on ``device``."""
    sizes = _cublas_workspace_sizes()
    if not sizes:
        return ()
    device_index = torch.device(device).index
    if device_index is None:
        device_index = torch.cuda.current_device()
    excluded = {0}
    for item in exclude_streams:
        handle = _stream_handle(item)
        if handle:
            excluded.add(handle)
    found = []
    seen = set()
    for segment in torch.cuda.memory_snapshot(include_traces=False):
        if segment.get("device") != device_index:
            continue
        handle = int(segment.get("stream", 0) or 0)
        if handle in excluded or handle in seen:
            continue
        if any(
            block.get("state") == "active_allocated"
            and block.get("requested_size") in sizes
            for block in segment.get("blocks", ())
        ):
            seen.add(handle)
            found.append(handle)
    return tuple(found)


def _seed_capture_cublas_workspaces(capture_stream, side_stream_handles, device, target_pool, *, scratch_pool=None):
    """Pre-allocate capture-stream and persistent side-stream cuBLAS workspaces in ``target_pool``.

    PyTorch's CUDACachingAllocator rounds each 8 MiB cuBLAS workspace up to a 20 MiB large-pool
    segment. Segments inside ``graph_pool`` cannot have their 12 MiB inactive tails trimmed
    because captured graphs leave graph-live temporaries marked inactive. Seeding into a
    CoreStorage-backed preparation pool outside ``graph_pool`` lets ``unused_ranges()`` and
    export trimming shrink each 20 MiB segment down to 8 MiB (saving 12 MiB per cuBLAS stream,
    or pruning to 0 MiB when no graph uses cuBLAS).
    """
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        if scratch_pool is None:
            scratch_pool = _warmup_pools.get(index)
            if scratch_pool is None:
                scratch_pool = _warmup_pools[index] = torch.cuda.MemPool()
        alloc_stream = torch.cuda.current_stream(device)
        with torch.cuda.use_mem_pool(scratch_pool):
            operand = torch.empty((512, 512), dtype=torch.bfloat16, device=device)
            bias = torch.empty((512,), dtype=torch.bfloat16, device=device)
            out = torch.empty_like(operand)
        streams = [capture_stream]
        for handle in side_stream_handles:
            streams.append(torch.cuda.ExternalStream(handle, device=device))
        for target_stream in streams:
            target_stream.wait_stream(alloc_stream)
            with torch.cuda.stream(target_stream), torch.cuda.use_mem_pool(target_pool):
                torch.mm(operand, operand, out=out)
                torch.addmm(bias, operand, operand, out=out)
                batched = operand.view(1, 512, 512)
                torch.bmm(batched, batched, out=out.view(1, 512, 512))
            target_stream.synchronize()


def _pool_has_active_blocks(pool):
    pool_id = _pool_id(pool)
    if pool_id is None:
        return None
    segments = torch.cuda.memory_snapshot(pool_id, include_traces=False)
    return any(
        block["state"] == "active_allocated"
        for segment in segments
        for block in segment["blocks"]
    )


def _clear_warmup_cublas_workspaces(warm, device, pool, warmup_pool=None):
    """Clear per-(handle, stream) cuBLAS workspaces warmed on recipe side streams before the
    first capture into an empty graph pool, then re-seed the dedicated warmup stream.

    ``_warmup_stream`` isolates main-stream warmups, but forwards that fork onto a persistent
    side stream (such as ``IndexSideChain``) allocate that side stream's 8 MiB PyTorch cuBLAS
    workspace inside transient/preparation storage during warmup. Clearing cached workspaces
    before the first capture into an empty ``pool`` frees those leaked warmup blocks so the
    first graph capture binds both main and side-stream cuBLAS workspaces inside ``pool``
    (shared graph pool) instead of dragging an extra 8 MiB into retained storage. When ``pool``
    already holds active blocks from earlier captures, workspaces are left untouched so earlier
    graphs never lose their bound workspace addresses.
    """
    if not _clear_warmup_cublas_workspaces_enabled():
        return False
    has_active = _pool_has_active_blocks(pool)
    if has_active is None or has_active:
        return False
    torch.cuda.synchronize(device)
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    if warmup_pool is not None:
        _seed_warmup_workspaces(warm, device, warmup_pool)
    else:
        _seed_warmup_workspaces(warm, device)
    return True


def _capture_order(names, compiled, coordinator):
    sizes = {name: forward.capture_allocation_sizes for name, forward in compiled.items()}
    return allocation_order(names, sizes, coordinator)


def pool_request_report(compiled):
    """One line: every compiled forward's Inductor graph-pool requests (``capture_allocation_sizes``), largest first.
    TP3 fork diagnostic for the Inductor-planned memory scheme: all serving graphs allocate their combined pools from
    one shared graph pool, so the largest request bounds the "Graph capture pool" and the KV that remains."""
    rows = []
    for name, forward in compiled.items():
        try:
            sizes = tuple(forward.capture_allocation_sizes)
        except AttributeError:  # an eager or guarded forward without an Inductor memory plan
            continue
        rows.append((max(sizes, default=0), sum(sizes), name, sizes))
    if not rows:
        return "Graph pool requests: no compiled forward reports a memory plan"
    rows.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)

    def mib(value):
        return f"{value / (1 << 20):.1f}"

    entries = ", ".join(f"{name} {mib(total)}" + ("" if len(sizes) <= 1 else f" ({'+'.join(mib(s) for s in sizes)})")
                        for _, total, name, sizes in rows)
    return (f"Graph pool requests (MiB, {len(rows)} compiled forwards, largest first; max {mib(rows[0][0])} "
            f"in {rows[0][2]}): {entries}")


@_defer_full_collection()
def capture_forwards(functions, signatures, *, session, device, stream, pool,
                     collective=None, coordinator=None, compile_decoder=True, materialize=None,
                     progress=None, label="Prepare serving graphs", cache_root=None, retain_graphs=False,
                     warmup_storage=None, capture_names=None, before_run=None,
                     report_catalog=True, retain_forwards=False, compile_options=None,
                     compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "mixed", "vision")):
    """Retain compiled resources and capture with an optional b12x IPC runtime.

    Persistent state and graph outputs must live in caller-owned storage.
    Only graph-local intermediates may use the shared graph memory pool;
    serving replays variants serially and may choose them in any order.
    All eager warmups precede capture so their transient workspaces do not
    coexist with retained graph intermediates.
    Graphs captured on one stream share that stream's cached workspace;
    resetting any of them frees the workspace the others still reference.
    Callers must reset all of a capture stream's graphs together or keep
    separately reset groups on separate streams.
    ``retain_graphs`` keeps templates and executables for export when
    ``warmup_storage`` supplies external CUDA pool owners.
    ``before_run`` restores caller-owned trial inputs outside compiled warmup
    and graph capture; it is unused for the ordinary serving catalog.
    ``retain_forwards`` preserves guarded Python execution for eager diagnostics.
    ``compile_options`` overrides Inductor configuration passed to ``ForwardCache``
    without mutating the module defaults.
    """
    if (report_catalog and progress is not None and not getattr(session, "_graph_catalog_reported", False)
            and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0)):
        graph_catalog(progress, (signatures[name] for name in functions))
        session._graph_catalog_reported = True
    names = tuple(functions) if capture_names is None else tuple(capture_names)
    if len(set(names)) != len(names) or not set(names) <= functions.keys():
        raise ValueError("capture selection must name distinct prepared forwards")
    graphs, compiled = {}, {}
    warmup = nullcontext if warmup_storage is None else warmup_storage.transient
    warm = _warmup_stream(device)
    warmup_pool = warmup_storage.warmup_pool() if hasattr(warmup_storage, "warmup_pool") else None
    if warmup_pool is not None:
        _seed_warmup_workspaces(warm, device, warmup_pool)
    else:
        # Keep the 2-argument call for non-export callers and existing test stubs.
        _seed_warmup_workspaces(warm, device)
    trim_cublas = _should_trim_cublas_workspaces(warmup_storage, pool)
    # Wave 29 FC29-3a (restoring Wave 27 v2 177a114a): eagerly seed the auxiliary stream's
    # cuBLAS workspace in `warmup_pool` when trimming so `_active_cublas_workspace_streams()`
    # always discovers `aux` and pre-seeds its trimmed 8 MiB workspace in `cublas_workspace_pool()`
    # (preventing cached forwards like `packed-speculative12x6-drafts5-tokens62` from lazily
    # allocating an extra 20 MiB large-pool segment inside the retained `Graph capture pool`).
    if trim_cublas and warmup_pool is not None:
        _seed_auxiliary_workspaces(session, device, warmup_storage=warmup_storage, pool=warmup_pool)
    else:
        _seed_auxiliary_workspaces(session, device, warmup_storage=warmup_storage)
    side_streams = set()
    with ExitStack() as capture_scope:
        if compile_decoder:
            # TP3 fork: FLARE_EXPORT_FORWARD_WORKERS / _WORKER_GIB / _WORKER_VRAM_MIB after tuning (export_speed.py); unset = tuning budget.
            compile_workers, forward_worker_bytes, forward_worker_device_bytes = forward_compile_settings(session)
            forward_ns = getattr(session, "forward_namespace", None)
            if forward_ns is None:
                forward_ns = session.namespace
            namespace_dict = forward_ns.to_dict() if hasattr(forward_ns, "to_dict") else dict(forward_ns)
            cache = ForwardCache(namespace=namespace_dict, device=device, root=cache_root,
                                 headroom_bytes=getattr(session, "headroom_bytes", 0),
                                 options=compile_options,
                                 compile_workers=compile_workers,
                                 forward_worker_bytes=forward_worker_bytes,
                                 forward_worker_device_bytes=forward_worker_device_bytes,
                                 lock_gpu_clocks=getattr(session, "lock_gpu_clocks", False) and session.autotune)
            forwards = {name: function for name, function in functions.items()
                        if name in names and signatures[name].kind in compile_kinds}
            stream_compiled = (
                not retain_forwards
                and not retain_compiled_forwards(coordinator=coordinator)
            )
            hold_lock = stream_compiled and bool(forwards) and hasattr(cache, "_publication_lock")
            if hold_lock:
                if hasattr(cache, "_catalog_roots"):
                    capture_scope.enter_context(
                        cache._publication_lock(coordinator, roots=cache._catalog_roots(forwards))
                    )
                else:
                    capture_scope.enter_context(cache._publication_lock(coordinator))
            warm.wait_stream(torch.cuda.current_stream(device))
            warm.wait_stream(stream)
            retention = nullcontext() if warmup_storage is None else warmup_storage.retain_transient_backing()
            with retention, warmup_wait(collective, coordinator):
                with torch.cuda.stream(warm):
                    prepare_kwargs = dict(progress=progress, coordinator=coordinator,
                                          materialize=materialize, warmup=warmup, before_run=before_run)
                    if stream_compiled:
                        prepare_kwargs["stream"] = True
                    if hold_lock:
                        prepare_kwargs["_locked"] = True
                    if not retain_forwards and isinstance(ForwardCache, type) and isinstance(cache, ForwardCache):
                        prepare_kwargs["require_identity"] = False
                    compiled = cache.prepare_many(forwards, signatures, **prepare_kwargs)
                warm.synchronize()
                if trim_cublas:
                    side_streams.update(_active_cublas_workspace_streams(device, (warm, stream)))
                if _clear_warmup_cublas_workspaces(warm, device, pool, warmup_pool):
                    if trim_cublas and warmup_pool is not None:
                        _seed_auxiliary_workspaces(
                            session, device, warmup_storage=warmup_storage, pool=warmup_pool,
                        )
                    else:
                        _seed_auxiliary_workspaces(session, device, warmup_storage=warmup_storage)
            with phase(progress, "Release serialized compiler state", total=len(compiled)) as stage:
                released, counted = 0, set()
                for forward in compiled.values():
                    artifact = id(getattr(forward, "artifact", forward))
                    size = forward.prepare_capture()
                    if artifact not in counted:
                        released += size
                        counted.add(artifact)
                    stage.update(advance=1)
                stage.update(f"{released >> 20} MiB; guards and kernel owners retained")
            release_unused()
        elif materialize is not None:
            materialize()
        local_to_warm = [name for name in names if name not in compiled or before_run is not None]
        if (
            coordinator is not None
            and getattr(coordinator, "group", None) is not None
            and torch.distributed.is_initialized()
        ):
            gathered_warm = [None] * len(coordinator.ranks)
            torch.distributed.all_gather_object(gathered_warm, local_to_warm, group=coordinator.group)
            to_warm = set().union(*gathered_warm)
        else:
            to_warm = set(local_to_warm)
        retain = getattr(warmup_storage, "retain_transient_backing", None)
        warm_retention = (
            nullcontext()
            if not to_warm or retain is None or getattr(warmup_storage, "_retention_scope", False)
            else retain()
        )
        with warm_retention, phase(progress, "Warm serving graphs", total=len(names)) as stage:
            if not to_warm:
                stage.update(advance=len(names))
            else:
                for name in names:
                    if name not in to_warm:
                        stage.update(advance=1)
                        continue
                    function = functions[name]
                    if coordinator is not None:
                        coordinator.barrier(f"capture warmup {name}", coordinator.ranks)
                    warm.wait_stream(torch.cuda.current_stream(device))
                    warm.wait_stream(stream)
                    with warmup(), torch.cuda.stream(warm):
                        if before_run is not None:
                            before_run(name)
                        if name not in compiled:
                            function()
                    warm.synchronize()
                    stage.update(advance=1)
        stream.wait_stream(warm)
        if trim_cublas:
            side_streams.update(_active_cublas_workspace_streams(device, (warm, stream)))
        cleared = _clear_warmup_cublas_workspaces(warm, device, pool, warmup_pool)
        torch.cuda.empty_cache()
        if cleared and trim_cublas:
            if warmup_pool is not None:
                _seed_capture_cublas_workspaces(
                    stream, tuple(sorted(side_streams)), device, warmup_storage.cublas_workspace_pool(),
                    scratch_pool=warmup_pool,
                )
            else:
                _seed_capture_cublas_workspaces(
                    stream, tuple(sorted(side_streams)), device, warmup_storage.cublas_workspace_pool(),
                )
        elif cleared:
            _seed_auxiliary_workspaces(session, device, warmup_storage=warmup_storage)
        ordered_names = _capture_order(names, compiled, coordinator)
        staged_peaks = [
            (
                max(getattr(fwd, "capture_allocation_sizes", ()), default=0),
                int(getattr(fwd, "carry_allocation_bytes", 0)),
            )
            for fwd in compiled.values()
            if getattr(fwd, "carry_allocation_bytes", 0) > 0
        ]
        largest_overall = max(
            (max(getattr(fwd, "capture_allocation_sizes", ()), default=0) for fwd in compiled.values()),
            default=0,
        )
        if staged_peaks:
            # Pair work + carry per forward when deciding whether priming is needed so we do not
            # sum independent max(work_i) + max(carry_j) across different graphs, and skip extra
            # carry priming when a larger forward already primes a single contiguous segment
            # covering every staged peak. Once priming is needed, size _work for largest_overall
            # (never smaller than the first captured graph) and _carry for the max carry across
            # staged forwards so an asymmetric staged forward never misses the carry segment.
            peak_work = max(work for work, _ in staged_peaks)
            peak_carry = max(carry for _, carry in staged_peaks)
            needs_prime = any(
                work >= (32 << 20) and carry > 0 and (work + carry) > largest_overall
                for work, carry in staged_peaks
            )
            prime_work = max(peak_work, largest_overall) if needs_prime else 0
            prime_carry = peak_carry if needs_prime else 0
        else:
            prime_work = 0
            prime_carry = 0
        pool_primed = not (prime_work >= (32 << 20) and prime_carry > 0)
        retired = False
        with phase(progress, label, total=len(names)) as stage:
            # Guard against cyclic Python references holding a previous graph's Inductor pool0
            # across generations under @_defer_full_collection() + retire_after_capture(gen=0).
            capture_baseline = torch.cuda.memory_allocated(device)
            for name in ordered_names:
                function = compiled.get(name, functions[name])
                if hasattr(function, "materialize_for_capture"):
                    if before_run is not None:
                        warm.wait_stream(stream)
                        with torch.cuda.stream(warm):
                            function = function.materialize_for_capture()
                        stream.wait_stream(warm)
                    else:
                        function = function.materialize_for_capture()
                if coordinator is not None:
                    coordinator.barrier(f"capture {name}", coordinator.ranks)
                started = monotonic()
                stream.wait_stream(torch.cuda.current_stream(device))
                exporting = retain_graphs and warmup_storage is not None
                graph = torch.cuda.CUDAGraph(keep_graph=True) if exporting else capture_graph(retain_graphs=retain_graphs)
                communication = _capture_collectives(collective, stream=stream)
                def memory_detail():
                    free, total = torch.cuda.mem_get_info(device)
                    allocated = torch.cuda.memory_allocated(device)
                    reserved = torch.cuda.memory_reserved(device)
                    return (f"{free / (1 << 20):.0f} MiB free, "
                            f"{allocated / (1 << 20):.0f} MiB allocated, "
                            f"{reserved / (1 << 20):.0f} MiB reserved, "
                            f"{(total - free - reserved) / (1 << 20):.0f} MiB outside PyTorch")

                try:
                    if progress is not None:
                        progress(f"capturing {name}: {memory_detail()}")
                    if before_run is not None:
                        warm.wait_stream(stream)
                        with torch.cuda.stream(warm):
                            before_run(name)
                        stream.wait_stream(warm)
                    with _track_capture_min_compute_sms() as sm_tracker, _track_capture_cooperative_policies() as coop_policies:
                        with communication, session.capture(), torch.cuda.graph(graph, pool=pool, stream=stream):
                            if not pool_primed:
                                # Prime the shared graph pool with separate work, carry, and 32 MiB
                                # stream-workspace segments so ascending stage pools reuse one work
                                # segment and neither persistent carry tensors nor cuBLAS workspace
                                # splits it.
                                _work = torch.empty((prime_work,), dtype=torch.uint8, device=device)
                                _carry = torch.empty((prime_carry,), dtype=torch.uint8, device=device)
                                _aux = torch.empty((32 << 20,), dtype=torch.uint8, device=device)
                                del _work, _carry, _aux
                                pool_primed = True
                            function()
                    min_compute_sms = int(sm_tracker.get("min_compute_sms", 0))
                    if exporting:
                        graph = record_export_graph(graph, warmup_storage, owners=(function,))
                    elif retain_graphs:
                        if progress is not None:
                            progress(f"instantiating {name}: {memory_detail()}")
                        instantiate_graph(graph)
                    if min_compute_sms > 0:
                        graph._flare_min_compute_sms = min_compute_sms
                    if coop_policies:
                        graph._flare_cooperative_grid_policies = dict(coop_policies)
                except Exception as error:
                    error.add_note(f"Graph {name!r} on {device}: {memory_detail()}")
                    raise
                if name in compiled and not retain_forwards:
                    function.retire_after_capture()
                    compiled[name] = function
                    retired = True
                graphs[name] = graph
                stage.update(advance=1)
                if progress is not None:
                    cached = " (compiled cache hit)" if name in compiled and compiled[name].cache_hit else ""
                    progress(f"captured {name} in {monotonic() - started:.2f}s{cached}")
                del function
                if torch.cuda.memory_allocated(device) > capture_baseline + (64 << 20):
                    torch.cuda.synchronize(device)
                    release_unused()
                    torch.cuda.empty_cache()
    if retired:
        release_unused()
    torch.cuda.synchronize(device)
    return graphs, compiled
