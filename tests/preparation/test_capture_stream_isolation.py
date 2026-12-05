# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Warmup execution must run on the dedicated warmup stream, never on the
capture stream.

cuBLAS workspaces are cached per (handle, stream); a workspace-allocating
call on the capture stream before capture can seed that stream's cache
with transient-backed memory the first graph then records. These tests
distinguish the two streams and assert every stream context that wraps
warmup work — compiled preparation, serving warmups, and before_run —
enters the warmup stream, while graph capture keeps the capture stream.
"""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

from ignition.preparation import capture


def _capture_streams(monkeypatch):
    """Install stream mocks that record which stream each context used.

    Returns (capture_stream, warm_stream, entered, captured_on):
    entered lists the stream passed to each torch.cuda.stream() context,
    captured_on the stream= argument of each torch.cuda.graph() call.
    """
    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    warm = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    entered, captured_on = [], []

    @contextmanager
    def record_stream(value):
        entered.append(value)
        yield

    @contextmanager
    def record_graph(graph, *, stream, **kwargs):
        captured_on.append(stream)
        yield

    monkeypatch.setattr(capture, "_warmup_stream", lambda device: warm)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(capture.torch.cuda, "stream", record_stream)
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(capture.torch.cuda, "graph", record_graph)
    monkeypatch.setattr(capture.torch.distributed, "is_initialized", lambda: False)
    return stream, warm, entered, captured_on


class _Forward:
    cache_hit = False
    capture_allocation_sizes = ()

    def prepare_capture(self):
        return 0

    def retire_after_capture(self):
        pass

    def __call__(self):
        pass


def _session():
    return SimpleNamespace(
        namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext)


def test_compiled_preparation_and_before_run_enter_the_warmup_stream(monkeypatch):
    stream, warm, entered, captured_on = _capture_streams(monkeypatch)

    class Cache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, functions, signatures, **kwargs):
            # The caller wraps this in a stream context; the assertion
            # below checks which one it was.
            return {name: _Forward() for name in functions}

    monkeypatch.setattr(capture, "ForwardCache", Cache)
    forward = _Forward()
    graphs, compiled = capture.capture_forwards(
        {"decode": forward}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=None,
        before_run=lambda name: None)

    assert entered and all(value is warm for value in entered), (
        "warmup work entered the capture stream's context")
    assert captured_on and all(value is stream for value in captured_on), (
        "graph capture did not use the capture stream")


def test_serving_warmup_enters_the_warmup_stream_without_compilation(monkeypatch):
    stream, warm, entered, captured_on = _capture_streams(monkeypatch)
    forward = _Forward()
    capture.capture_forwards(
        {"decode": forward}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=None,
        compile_decoder=False)

    assert entered and all(value is warm for value in entered), (
        "the serving warmup did not run entirely on the warmup stream")
    assert captured_on and all(value is stream for value in captured_on)


def test_empty_graph_pool_clears_side_stream_cublas_workspaces_and_reseeds_warm(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    events = []
    pool = SimpleNamespace(id=(0, 7))
    snapshots = []

    def fake_snapshot(pool_id, include_traces=False):
        snapshots.append((pool_id, include_traces))
        return [{"blocks": [{"state": "inactive"}]}]

    monkeypatch.setattr(capture.torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: events.append(("sync", device)))
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: events.append(("clear",)))
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: events.append(("empty_cache",)))
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda s, device: events.append(("seed", s is warm, device)))

    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=pool,
        compile_decoder=False)

    assert snapshots == [((0, 7), False)]
    # Initial seed before warmup, then sync -> clear -> empty_cache -> re-seed before capture loop.
    assert events[:5] == [
        ("seed", True, "cuda:0"),
        ("sync", "cuda:0"),
        ("clear",),
        ("empty_cache",),
        ("seed", True, "cuda:0"),
    ]


def test_populated_graph_pool_preserves_existing_cublas_workspaces(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    cleared = []
    pool = (0, 9)
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda pool_id, include_traces=False: [{"blocks": [{"state": "active_allocated"}]}],
    )
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: cleared.append(True))

    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=pool,
        compile_decoder=False)

    assert not cleared


def test_clear_warmup_cublas_workspaces_honors_env_disable(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    cleared = []
    monkeypatch.setenv("FLARE_CLEAR_WARMUP_CUBLAS_WORKSPACES", "0")
    monkeypatch.setattr(capture.torch.cuda, "memory_snapshot", lambda *a, **kw: [])
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: cleared.append(True))

    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=(0, 3),
        compile_decoder=False)

    assert not cleared


def test_trim_cublas_workspaces_seeds_capture_and_detected_side_streams_in_core_pool(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    stream.cuda_stream = 101
    warm.cuda_stream = 202
    side_handle = 303
    ws_size = 8 << 20
    graph_pool = SimpleNamespace(id=(0, 7))
    ws_pool = SimpleNamespace(id=(0, 11))
    storage = SimpleNamespace(
        graph_pool=graph_pool,
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        cublas_workspace_pool=lambda: ws_pool,
    )
    seeded = []
    events = []

    def fake_snapshot(pool_id=None, include_traces=False):
        if pool_id is None:
            return [
                {"device": 0, "stream": warm.cuda_stream, "blocks": [{"state": "active_allocated", "requested_size": ws_size}]},
                {"device": 0, "stream": side_handle, "blocks": [{"state": "active_allocated", "requested_size": ws_size}]},
                {"device": 0, "stream": 404, "blocks": [{"state": "inactive", "requested_size": ws_size}]},
                {"device": 1, "stream": 505, "blocks": [{"state": "active_allocated", "requested_size": ws_size}]},
            ]
        assert pool_id == (0, 7)
        return [{"blocks": [{"state": "inactive"}]}]

    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {ws_size})
    monkeypatch.setattr(capture.torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: events.append(("sync", device)))
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: events.append(("clear",)))
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: events.append(("empty_cache",)))
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda s, device: events.append(("seed_warm", s is warm)))
    monkeypatch.setattr(
        capture,
        "_seed_capture_cublas_workspaces",
        lambda cap_stream, side_handles, device, target_pool: (
            events.append(("seed_capture", cap_stream is stream, side_handles, target_pool is ws_pool)),
            seeded.append((cap_stream, side_handles, device, target_pool)),
        ),
    )

    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)

    assert seeded == [(stream, (side_handle,), "cuda:0", ws_pool)]
    # Capture workspace seeding must occur strictly after clearing warmup workspaces and empty_cache.
    assert events.index(("clear",)) < events.index(("seed_capture", True, (side_handle,), True))
    assert events.index(("empty_cache",)) < events.index(("seed_capture", True, (side_handle,), True))


def test_trim_cublas_workspaces_honors_env_disable_and_populated_pool(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    graph_pool = SimpleNamespace(id=(0, 7))
    storage = SimpleNamespace(
        graph_pool=graph_pool,
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        cublas_workspace_pool=lambda: SimpleNamespace(id=(0, 11)),
    )
    seeded = []
    monkeypatch.setattr(capture, "_seed_capture_cublas_workspaces", lambda *a, **kw: seeded.append(a))
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: None)
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: None)

    # Env disable skips seeding even on empty graph pool.
    monkeypatch.setenv("FLARE_TRIM_CUBLAS_WORKSPACES", "0")
    monkeypatch.setattr(capture.torch.cuda, "memory_snapshot", lambda *a, **kw: [{"blocks": [{"state": "inactive"}]}])
    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)
    assert not seeded

    # Populated graph pool skips both clear and capture workspace seeding.
    monkeypatch.delenv("FLARE_TRIM_CUBLAS_WORKSPACES", raising=False)
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda *a, **kw: [{"device": 0, "stream": 303, "blocks": [{"state": "active_allocated", "requested_size": 8 << 20}]}],
    )
    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {8 << 20})
    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)
    assert not seeded


def test_seed_auxiliary_workspaces_uses_graph_pool_and_aux_stream(monkeypatch):
    events = []
    aux = SimpleNamespace(synchronize=lambda: events.append("sync"))
    graph_pool = object()

    @contextmanager
    def fake_device(dev):
        events.append(("device", dev))
        yield

    @contextmanager
    def fake_stream(stream):
        events.append(("stream", stream))
        yield

    @contextmanager
    def fake_pool(pool):
        events.append(("pool", pool))
        yield

    class FakeTensor:
        def view(self, *shape):
            return self

    monkeypatch.setattr(capture.torch.cuda, "device", fake_device)
    monkeypatch.setattr(capture.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(capture.torch.cuda, "stream", fake_stream)
    monkeypatch.setattr(capture.torch.cuda, "use_mem_pool", fake_pool)
    monkeypatch.setattr(capture.torch, "empty", lambda *a, **k: FakeTensor())
    monkeypatch.setattr(capture.torch, "empty_like", lambda t: FakeTensor())
    monkeypatch.setattr(capture.torch, "mm", lambda *a, **k: events.append("mm"))
    monkeypatch.setattr(capture.torch, "addmm", lambda *a, **k: events.append("addmm"))
    monkeypatch.setattr(capture.torch, "bmm", lambda *a, **k: events.append("bmm"))

    capture._seed_auxiliary_workspaces(SimpleNamespace(), "cuda:0", warmup_storage=None)
    assert events == []

    session = SimpleNamespace(_scratch_arena=SimpleNamespace(_auxiliary_stream=aux))
    storage = SimpleNamespace(graph_pool=graph_pool)
    capture._seed_auxiliary_workspaces(session, "cuda:0", warmup_storage=storage)
    assert ("stream", aux) in events
    assert ("pool", graph_pool) in events
    assert ["mm", "addmm", "bmm", "sync"] == [e for e in events if isinstance(e, str)]


def test_trim_cublas_defers_unused_aux_stream_when_warmup_pool_and_empty_graph_pool(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    stream.cuda_stream = 101
    warm.cuda_stream = 202
    aux = SimpleNamespace(cuda_stream=303, synchronize=lambda: None)
    ws_size = 8 << 20
    graph_pool = SimpleNamespace(id=(0, 7))
    ws_pool = SimpleNamespace(id=(0, 11))
    warm_pool = SimpleNamespace(id=(0, 13))
    events = []

    @contextmanager
    def fake_retain():
        events.append("retain_enter")
        yield
        events.append("retain_exit")

    storage = SimpleNamespace(
        graph_pool=graph_pool,
        transient=nullcontext,
        retain_transient_backing=fake_retain,
        cublas_workspace_pool=lambda: ws_pool,
        warmup_pool=lambda: warm_pool,
    )
    aux_seeded = []
    seeded = []

    def fake_snapshot(pool_id=None, include_traces=False):
        if pool_id is None:
            # Only warm stream has an active cuBLAS block; aux ran zero cuBLAS ops.
            return [
                {"device": 0, "stream": warm.cuda_stream, "blocks": [{"state": "active_allocated", "requested_size": ws_size}]},
            ]
        assert pool_id == (0, 7)
        return [{"blocks": [{"state": "inactive"}]}]

    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {ws_size})
    monkeypatch.setattr(capture.torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: events.append(("sync", device)))
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: events.append("clear"))
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda s, device, pool=None: events.append(("seed_warm", pool is warm_pool)))
    monkeypatch.setattr(capture, "_seed_auxiliary_workspaces", lambda *a, **kw: aux_seeded.append((a, kw)))
    monkeypatch.setattr(
        capture,
        "_seed_capture_cublas_workspaces",
        lambda cap_stream, side_handles, device, target_pool, *, scratch_pool=None: (
            events.append(("seed_capture", side_handles, target_pool is ws_pool, scratch_pool is warm_pool)),
            seeded.append((cap_stream, side_handles, device, target_pool, scratch_pool)),
        ),
    )

    session = SimpleNamespace(
        namespace=SimpleNamespace(to_dict=lambda: {}),
        capture=nullcontext,
        _scratch_arena=SimpleNamespace(_auxiliary_stream=aux),
    )
    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=session, device="cuda:0", stream=stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)

    assert aux_seeded == []
    assert seeded == [(stream, (), "cuda:0", ws_pool, warm_pool)]
    # Clear happens inside retain_transient_backing() before unmap; capture seeding runs after exit.
    assert events.index("retain_enter") < events.index("clear") < events.index("retain_exit")
    assert events.index("retain_exit") < events.index(("seed_capture", (), True, True))


def test_trim_cublas_detects_and_seeds_aux_stream_when_forward_uses_cublas(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    stream.cuda_stream = 101
    warm.cuda_stream = 202
    aux_handle = 303
    ws_size = 8 << 20
    graph_pool = SimpleNamespace(id=(0, 7))
    ws_pool = SimpleNamespace(id=(0, 11))
    warm_pool = SimpleNamespace(id=(0, 13))
    aux_active = [False]
    seeded = []

    class AuxCublasForward(_Forward):
        def __call__(self):
            aux_active[0] = True

    def fake_snapshot(pool_id=None, include_traces=False):
        if pool_id is None:
            segs = [{"device": 0, "stream": warm.cuda_stream, "blocks": [{"state": "active_allocated", "requested_size": ws_size}]}]
            if aux_active[0]:
                segs.append({"device": 0, "stream": aux_handle, "blocks": [{"state": "active_allocated", "requested_size": ws_size}]})
            return segs
        assert pool_id == (0, 7)
        return [{"blocks": [{"state": "inactive"}]}]

    storage = SimpleNamespace(
        graph_pool=graph_pool,
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        cublas_workspace_pool=lambda: ws_pool,
        warmup_pool=lambda: warm_pool,
    )
    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {ws_size})
    monkeypatch.setattr(capture.torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: None)
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda s, device, pool=None: None)
    monkeypatch.setattr(capture, "_seed_auxiliary_workspaces", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected eager aux seed")))
    monkeypatch.setattr(
        capture,
        "_seed_capture_cublas_workspaces",
        lambda cap_stream, side_handles, device, target_pool, *, scratch_pool=None: seeded.append(
            (cap_stream, side_handles, target_pool, scratch_pool)
        ),
    )

    capture.capture_forwards(
        {"decode": AuxCublasForward()}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)

    assert seeded == [(stream, (aux_handle,), ws_pool, warm_pool)]


def test_trim_cublas_keeps_eager_aux_seed_when_graph_pool_populated(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    graph_pool = SimpleNamespace(id=(0, 7))
    warm_pool = SimpleNamespace(id=(0, 13))
    storage = SimpleNamespace(
        graph_pool=graph_pool,
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        cublas_workspace_pool=lambda: SimpleNamespace(id=(0, 11)),
        warmup_pool=lambda: warm_pool,
    )
    aux_pools = []
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda pool_id=None, include_traces=False: [{"blocks": [{"state": "active_allocated"}]}],
    )
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda s, device, pool=None: None)
    monkeypatch.setattr(capture, "_seed_auxiliary_workspaces", lambda s, d, *, warmup_storage, pool=None: aux_pools.append(pool))
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: None)

    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)

    assert aux_pools == [warm_pool]
