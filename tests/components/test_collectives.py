# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for PreparedReduceScatter piece_slice & ConcurrentReduceScatter shared output."""

from types import SimpleNamespace

import pytest
import torch

from ignition.components import collectives
from ignition.components.collectives import ConcurrentReduceScatter, PreparedReduceScatter
from ignition.preparation.scratch import ScratchArena


class _FakePlan:
    def __init__(self):
        self.requests = []

    def request(self, *, name, prepare_call, collective):
        req = SimpleNamespace(name=name, prepare_call=prepare_call, collective=collective)
        self.requests.append(req)
        return req

    def memory_requirements(self):
        return SimpleNamespace(scratch_nbytes=0)


class _FakeDmaRuntime:
    world_size = 3
    group = object()

    def __init__(self, *, accept_piece_slice=True):
        self.calls = []
        if accept_piece_slice:
            self.reduce_scatter = self._reduce_scatter_with_slice
        else:
            self.reduce_scatter = self._reduce_scatter_legacy

    def should_reduce_scatter(self, source):
        return True

    def _reduce_scatter_with_slice(self, source, *, out=None, plan=None, piece_slice=None):
        self.calls.append((source, out, plan, piece_slice))

    def _reduce_scatter_legacy(self, source, *, out=None, plan=None):
        self.calls.append((source, out, plan, "LEGACY"))


def _install_dma_stubs(monkeypatch, plan):
    from b12x.comm import pcie
    from b12x.comm.pcie import _dma_preparation

    declared = []
    monkeypatch.setattr(collectives, "_dma", lambda runtime: isinstance(runtime, _FakeDmaRuntime))
    monkeypatch.setattr(collectives, "row_shard_surfaces", lambda runtime: True)
    monkeypatch.setattr(collectives, "_row_shard_capacity_bytes", lambda runtime: 1 << 30)
    monkeypatch.setattr(collectives, "declare", lambda session, reqs, coordinator=None: declared.extend(reqs))
    monkeypatch.setattr(collectives, "register_finalizer", lambda session, fn: None)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: [0, 1, 2])
    monkeypatch.setattr(pcie, "plan", lambda query, runtime=None: plan)
    monkeypatch.setattr(_dma_preparation, "query_from_metadata", lambda runtime, shape, dtype: (shape, dtype))
    return declared


def test_prepared_reduce_scatter_piece_slice_forwarding_and_backward_compat(monkeypatch):
    plan = _FakePlan()
    declared = _install_dma_stubs(monkeypatch, plan)
    source = torch.zeros((6, 16), dtype=torch.bfloat16)
    output = torch.zeros((2, 16), dtype=torch.bfloat16)

    # 1. Backward compatibility: piece_slice=None does NOT pass piece_slice kwarg at all
    #    (legacy runtimes / state objects without piece_slice continue to work cleanly).
    legacy_rt = _FakeDmaRuntime(accept_piece_slice=False)
    assert PreparedReduceScatter.supports_piece_slice(legacy_rt) is False
    rs_default = PreparedReduceScatter(
        source, output, runtime=legacy_rt, session=object(), coordinator=object(), name="rs.default",
    )
    assert rs_default.piece_slice is None

    state_calls = []

    class LegacyState:
        def run_reduce_scatter(self, inp, *, out=None):
            state_calls.append((inp, out))

    prepared_default = declared[-1].prepare_call(LegacyState())
    prepared_default.run()
    assert state_calls == [(source, output)]
    collectives._dma_reduce_scatter_exec(rs_default, source, output)
    assert legacy_rt.calls == [(source, output, plan, "LEGACY")]

    # 2. piece_slice=(0, 2) and (1, 2) forward cleanly to BOTH state.run_reduce_scatter and runtime.reduce_scatter.
    slice_rt = _FakeDmaRuntime(accept_piece_slice=True)
    assert PreparedReduceScatter.supports_piece_slice(slice_rt) is True
    rs_a = PreparedReduceScatter(
        source, output, runtime=slice_rt, session=object(), coordinator=object(),
        name="rs.1a", piece_slice=(0, 2),
    )
    rs_b = PreparedReduceScatter(
        source, output, runtime=slice_rt, session=object(), coordinator=object(),
        name="rs.1b", piece_slice=(1, 2),
    )
    assert rs_a.piece_slice == (0, 2)
    assert rs_b.piece_slice == (1, 2)

    slice_state_calls = []

    class SliceState:
        def run_reduce_scatter(self, inp, *, out=None, piece_slice=None):
            slice_state_calls.append((inp, out, piece_slice))

    declared[-2].prepare_call(SliceState()).run()
    declared[-1].prepare_call(SliceState()).run()
    assert slice_state_calls == [(source, output, (0, 2)), (source, output, (1, 2))]

    collectives._dma_reduce_scatter_exec(rs_a, source, output)
    collectives._dma_reduce_scatter_exec(rs_b, source, output)
    assert slice_rt.calls == [
        (source, output, plan, (0, 2)),
        (source, output, plan, (1, 2)),
    ]


def test_prepared_reduce_scatter_validates_piece_slice_bounds_and_runtime(monkeypatch):
    source = torch.zeros((6, 16), dtype=torch.bfloat16)
    output = torch.zeros((6, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="PCIe DMA runtime"):
        PreparedReduceScatter(
            source, output, runtime=None, session=object(), coordinator=object(),
            name="rs.single", piece_slice=(0, 2),
        )
    for bad in [(2, 2), (-1, 2), (0, 0), (True, 2), (0, 1, 2), "0/2"]:
        with pytest.raises(ValueError, match="piece_slice"):
            PreparedReduceScatter(
                source, output, runtime=None, session=object(), coordinator=object(),
                name="rs.bad", piece_slice=bad,
            )


def test_concurrent_reduce_scatter_start_reuses_shared_output_without_alloc_or_clone(monkeypatch):
    plan = _FakePlan()
    _install_dma_stubs(monkeypatch, plan)
    rt = _FakeDmaRuntime(accept_piece_slice=True)
    source = torch.zeros((6, 16), dtype=torch.bfloat16)
    prep_out = torch.zeros((2, 16), dtype=torch.bfloat16)
    rs = PreparedReduceScatter(
        source, prep_out, runtime=rt, session=object(), coordinator=object(),
        name="rs.concurrent", piece_slice=(0, 2),
    ).functional(session=object())
    assert rs.output is None

    workspace = ScratchArena.__new__(ScratchArena)
    workspace.overlap = True
    workspace._released = False
    workspace._auxiliary_stream = SimpleNamespace(cuda_stream=4242)
    registered = []
    workspace.register_parallel = lambda a, b: registered.append((a, b))

    crs = ConcurrentReduceScatter(
        rs, workspace=workspace, session=object(), parallel_plans=(object(),),
    )
    started = []
    monkeypatch.setattr(
        collectives,
        "_start_reduce_scatter",
        lambda send, out, deps, handle, stream_handle: started.append((send, out, deps, handle, stream_handle)),
    )

    shared_out = torch.zeros((2, 16), dtype=torch.bfloat16)
    live_src = torch.ones((6, 16), dtype=torch.bfloat16)
    # Guard against unexpected allocation or cloning when output is supplied and clone=False.
    monkeypatch.setattr(
        torch, "empty_strided",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected output allocation")),
    )
    pending = crs.start(live_src, output=shared_out, clone=False)
    assert pending.output is shared_out
    assert pending.source is live_src
    assert len(started) == 1
    assert started[0][0] is live_src
    assert started[0][1] is shared_out
    assert started[0][3] == rs.handle
    assert started[0][4] == 4242
