# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for always-on warmup-pool / cuBLAS workspace pruning and aux-seed hooks."""

from __future__ import annotations

import ctypes as C
from contextlib import contextmanager
from enum import IntEnum
import os
import struct
import sys
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation import capture, memory_inventory, provenance, runtime_core, tensor_metadata
from ignition.preparation.runtime_core import (
    RecordedExportGraph,
    _unreferenced_workspace_pool_ranges,
)
from ignition.preparation.tuning import RecordedPreparationSession


class _FakeCUresult(IntEnum):
    CUDA_SUCCESS = 0
    CUDA_ERROR_INVALID_VALUE = 1


class _FakeCUgraphNodeType(IntEnum):
    CU_GRAPH_NODE_TYPE_KERNEL = 0
    CU_GRAPH_NODE_TYPE_MEMCPY = 1
    CU_GRAPH_NODE_TYPE_MEMSET = 2
    CU_GRAPH_NODE_TYPE_HOST = 3
    CU_GRAPH_NODE_TYPE_GRAPH = 4
    CU_GRAPH_NODE_TYPE_EMPTY = 5
    CU_GRAPH_NODE_TYPE_WAIT_EVENT = 6
    CU_GRAPH_NODE_TYPE_EVENT_RECORD = 7
    CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL = 8
    CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT = 9
    CU_GRAPH_NODE_TYPE_MEM_ALLOC = 10
    CU_GRAPH_NODE_TYPE_MEM_FREE = 11
    CU_GRAPH_NODE_TYPE_BATCH_MEM_OP = 12
    CU_GRAPH_NODE_TYPE_CONDITIONAL = 13


def _install_fake_cuda_driver(
    monkeypatch,
    *,
    graph_nodes: dict[int, list[int]],
    node_types: dict[int, int],
    kernel_params: dict[int, object] | None = None,
    func_param_sizes: dict[int, tuple[int, ...]] | None = None,
    memset_params: dict[int, object] | None = None,
    memcpy_params: dict[int, object] | None = None,
    batch_mem_op_params: dict[int, object] | None = None,
    child_graphs: dict[int, int] | None = None,
):
    kernel_params = kernel_params or {}
    func_param_sizes = func_param_sizes or {}
    memset_params = memset_params or {}
    memcpy_params = memcpy_params or {}
    batch_mem_op_params = batch_mem_op_params or {}
    child_graphs = child_graphs or {}

    def cuGraphGetNodes(graph, count):
        nodes = graph_nodes[int(graph)]
        if count == 0:
            return _FakeCUresult.CUDA_SUCCESS, None, len(nodes)
        return _FakeCUresult.CUDA_SUCCESS, nodes[:count], min(count, len(nodes))

    def cuGraphNodeGetType(node):
        return _FakeCUresult.CUDA_SUCCESS, node_types[node]

    def cuGraphKernelNodeGetParams(node):
        return _FakeCUresult.CUDA_SUCCESS, kernel_params[node]

    def cuFuncGetParamInfo(func, idx):
        sizes = func_param_sizes[int(func)]
        if idx >= len(sizes):
            return _FakeCUresult.CUDA_ERROR_INVALID_VALUE, 0, 0
        return _FakeCUresult.CUDA_SUCCESS, idx * 8, sizes[idx]

    def cuGraphMemsetNodeGetParams(node):
        return _FakeCUresult.CUDA_SUCCESS, memset_params[node]

    def cuGraphMemcpyNodeGetParams(node):
        return _FakeCUresult.CUDA_SUCCESS, memcpy_params[node]

    def cuGraphBatchMemOpNodeGetParams(node):
        return _FakeCUresult.CUDA_SUCCESS, batch_mem_op_params[node]

    def cuGraphChildGraphNodeGetGraph(node):
        return _FakeCUresult.CUDA_SUCCESS, child_graphs[node]

    fake_driver = SimpleNamespace(
        CUresult=_FakeCUresult,
        CUgraphNodeType=_FakeCUgraphNodeType,
        CUgraph=int,
        cuGraphGetNodes=cuGraphGetNodes,
        cuGraphNodeGetType=cuGraphNodeGetType,
        cuGraphKernelNodeGetParams=cuGraphKernelNodeGetParams,
        cuFuncGetParamInfo=cuFuncGetParamInfo,
        cuGraphMemsetNodeGetParams=cuGraphMemsetNodeGetParams,
        cuGraphMemcpyNodeGetParams=cuGraphMemcpyNodeGetParams,
        cuGraphBatchMemOpNodeGetParams=cuGraphBatchMemOpNodeGetParams,
        cuGraphChildGraphNodeGetGraph=cuGraphChildGraphNodeGetGraph,
    )
    fake_bindings = SimpleNamespace(driver=fake_driver)
    fake_cuda = SimpleNamespace(bindings=fake_bindings)
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_driver)


def test_warmup_pool_preserves_graph_referenced_blocks_and_prunes_unreferenced(monkeypatch):
    warmup_pool = SimpleNamespace(id=(0, 77))
    snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 77),
            "address": 0x10000000,
            "total_size": 0x4000000,
            "blocks": [
                # Referenced by a captured graph (e.g. aux stream seeded in warmup_pool when clearing skipped)
                {"state": "active_allocated", "address": 0x10000000, "size": 0x2000000, "requested_size": 0x800000},
                # Unreferenced warmup block -> safe to prune
                {"state": "active_allocated", "address": 0x12000000, "size": 0x2000000, "requested_size": 0x800000},
                {"state": "inactive", "address": 0x14000000, "size": 0x1000000, "requested_size": 0x1000000},
            ],
        },
        {
            "device": 1,
            "segment_pool_id": (0, 77),
            "address": 0x50000000,
            "total_size": 0x2000000,
            "blocks": [
                {"state": "active_allocated", "address": 0x50000000, "size": 0x2000000, "requested_size": 0x800000},
            ],
        },
    ]

    kp_arg0 = C.c_uint64(0x10000080)
    kp_array = (C.c_void_p * 1)(C.addressof(kp_arg0))
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={300: [1]},
        node_types={1: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL},
        kernel_params={1: SimpleNamespace(func=2001, kernelParams=C.addressof(kp_array), extra=0)},
        func_param_sizes={2001: (8,)},
    )

    graph = SimpleNamespace(raw_cuda_graph=lambda: 300)
    pruned = _unreferenced_workspace_pool_ranges({"decode": graph}, snapshot, (warmup_pool,), 0)
    assert pruned == {(0, 77): [(0x12000000, 0x14000000)]}
    assert _unreferenced_workspace_pool_ranges({"decode": graph}, snapshot, (None,), 0) == {}
    assert _unreferenced_workspace_pool_ranges({"decode": graph}, snapshot, (SimpleNamespace(),), 0) == {}
    assert _unreferenced_workspace_pool_ranges({}, snapshot, (warmup_pool,), 0) == {}


def test_unreferenced_workspace_pool_ranges_handles_batch_mem_op_and_non_memory_nodes(monkeypatch):
    ws_pool = SimpleNamespace(id=(0, 55))
    # 5 active blocks in ws_pool on device 0:
    # - 0x10000000: referenced via kernelParams
    # - 0x20000000: referenced via kernel extra buffer
    # - 0x30000000: referenced via child graph memset
    # - 0x38000000: referenced via BatchMemOp WRITE_VALUE_32 target address (MUST be preserved!)
    # - 0x40000000: unreferenced -> MUST be pruned even with BatchMemOp/event/empty/host nodes present
    snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 55),
            "blocks": [
                {"state": "active_allocated", "address": 0x10000000, "size": 0x2000000, "requested_size": 0x800000},
                {"state": "active_allocated", "address": 0x20000000, "size": 0x2000000, "requested_size": 0x800000},
                {"state": "active_allocated", "address": 0x30000000, "size": 0x2000000, "requested_size": 0x800000},
                {"state": "active_allocated", "address": 0x38000000, "size": 0x2000000, "requested_size": 0x800000},
                {"state": "active_allocated", "address": 0x40000000, "size": 0x2000000, "requested_size": 0x800000},
                {"state": "inactive", "address": 0x50000000, "size": 0x2000000, "requested_size": 0x800000},
            ],
        },
        {
            "device": 1,
            "segment_pool_id": (0, 55),
            "blocks": [
                {"state": "active_allocated", "address": 0x60000000, "size": 0x2000000, "requested_size": 0x800000},
            ],
        },
    ]

    # Kernel 1: kernelParams referencing 0x10000000 + 0x100 (inside requested_size)
    kp_arg0 = C.c_uint64(0x10000100)
    kp_arg1 = C.c_uint32(42)
    kp_array = (C.c_void_p * 2)(C.addressof(kp_arg0), C.addressof(kp_arg1))

    # Kernel 2: extra buffer referencing 0x20000000
    extra_buf = C.create_string_buffer(struct.pack("<QQ", 0x99999999, 0x20000000), 16)
    extra_sz = C.c_size_t(16)
    extra_arr = (C.c_void_p * 5)(
        1, C.addressof(extra_buf),
        2, C.addressof(extra_sz),
        0,
    )

    batch_op_write_ref = SimpleNamespace(
        operation=2,  # CU_STREAM_MEM_OP_WRITE_VALUE_32
        writeValue=SimpleNamespace(address=0x38000040),
    )
    batch_op_wait_unrelated = SimpleNamespace(
        operation=4,  # CU_STREAM_MEM_OP_WAIT_VALUE_64
        waitValue=SimpleNamespace(address=0x90000000),
    )
    batch_op_barrier = SimpleNamespace(operation=6)  # CU_STREAM_MEM_OP_BARRIER
    batch_op_flush = SimpleNamespace(operation=3)  # CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES

    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={
            100: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            200: [20, 21],
        },
        node_types={
            1: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL,
            2: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL,
            3: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_BATCH_MEM_OP,
            4: 12,  # raw integer BatchMemOp value
            5: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_EVENT_RECORD,
            6: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_WAIT_EVENT,
            7: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_EMPTY,
            8: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_HOST,
            9: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL,
            10: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT,
            11: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_GRAPH,
            20: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMSET,
            21: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMCPY,
        },
        kernel_params={
            1: SimpleNamespace(func=1001, kernelParams=C.addressof(kp_array), extra=0),
            2: SimpleNamespace(func=1002, kernelParams=0, extra=C.addressof(extra_arr)),
        },
        func_param_sizes={1001: (8, 4)},
        child_graphs={11: 200},
        memset_params={20: SimpleNamespace(dst=0x30000000)},
        memcpy_params={21: SimpleNamespace(srcDevice=0x77770000, srcXInBytes=0, dstDevice=0x88880000, dstXInBytes=0)},
        batch_mem_op_params={
            3: SimpleNamespace(count=2, paramArray=[batch_op_write_ref, batch_op_barrier]),
            4: SimpleNamespace(count=2, paramArray=[batch_op_wait_unrelated, batch_op_flush]),
        },
    )

    graph = SimpleNamespace(raw_cuda_graph=lambda: 100)
    pruned = _unreferenced_workspace_pool_ranges({"prefill": graph}, snapshot, (ws_pool,), 0)
    assert pruned == {(0, 55): [(0x40000000, 0x42000000)]}

    # Unknown BatchMemOp opcode fails closed conservatively.
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={100: [3]},
        node_types={3: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_BATCH_MEM_OP},
        batch_mem_op_params={3: SimpleNamespace(count=1, paramArray=[SimpleNamespace(operation=99)])},
    )
    assert _unreferenced_workspace_pool_ranges({"prefill": graph}, snapshot, (ws_pool,), 0) == {}


def test_unreferenced_workspace_pool_ranges_conservatively_bails_on_conditional_or_invalid(monkeypatch):
    ws_pool = SimpleNamespace(id=(0, 55))
    snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 55),
            "blocks": [
                {"state": "active_allocated", "address": 0x40000000, "size": 0x2000000, "requested_size": 0x800000},
            ],
        }
    ]

    # Conditional node forces conservative empty result.
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={100: [1]},
        node_types={1: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_CONDITIONAL},
    )
    assert _unreferenced_workspace_pool_ranges(
        {"g": SimpleNamespace(raw_cuda_graph=lambda: 100)}, snapshot, (ws_pool,), 0
    ) == {}

    # Unrecognized node type forces conservative empty result.
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={100: [1]},
        node_types={1: 99},
    )
    assert _unreferenced_workspace_pool_ranges(
        {"g": SimpleNamespace(raw_cuda_graph=lambda: 100)}, snapshot, (ws_pool,), 0
    ) == {}

    # RecordedExportGraph or released template (handle=0) forces conservative empty result.
    recorded = object.__new__(RecordedExportGraph)
    assert _unreferenced_workspace_pool_ranges({"g": recorded}, snapshot, (ws_pool,), 0) == {}
    assert _unreferenced_workspace_pool_ranges(
        {"g": SimpleNamespace(raw_cuda_graph=lambda: 0)}, snapshot, (ws_pool,), 0
    ) == {}


def test_driver_walker_fails_closed_on_malformed_or_unterminated_extra(monkeypatch):
    ws_pool = SimpleNamespace(id=(0, 55))
    snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 55),
            "blocks": [
                {"state": "active_allocated", "address": 0x40000000, "size": 0x2000000, "requested_size": 0x800000},
            ],
        }
    ]
    graph = SimpleNamespace(raw_cuda_graph=lambda: 100)

    # 1. Unterminated extra array hitting the 64-entry cap without CU_LAUNCH_PARAM_END (tag == 0).
    buf = C.create_string_buffer(struct.pack("<Q", 0x99999999), 8)
    sz_ok = C.c_size_t(8)
    unterminated = (C.c_void_p * 64)()
    for idx in range(0, 64, 2):
        unterminated[idx] = 1
        unterminated[idx + 1] = C.addressof(buf)
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={100: [1]},
        node_types={1: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL},
        kernel_params={1: SimpleNamespace(func=1001, kernelParams=0, extra=C.addressof(unterminated))},
    )
    assert _unreferenced_workspace_pool_ranges({"g": graph}, snapshot, (ws_pool,), 0) == {}

    # 2. Non-empty extra entry with buf_ptr == 0.
    null_buf_extra = (C.c_void_p * 5)(1, 0, 2, C.addressof(sz_ok), 0)
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={100: [1]},
        node_types={1: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL},
        kernel_params={1: SimpleNamespace(func=1001, kernelParams=0, extra=C.addressof(null_buf_extra))},
    )
    assert _unreferenced_workspace_pool_ranges({"g": graph}, snapshot, (ws_pool,), 0) == {}

    # 3. Non-empty extra entry with buf_size < 8.
    sz_small = C.c_size_t(4)
    small_buf_extra = (C.c_void_p * 5)(1, C.addressof(buf), 2, C.addressof(sz_small), 0)
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={100: [1]},
        node_types={1: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL},
        kernel_params={1: SimpleNamespace(func=1001, kernelParams=0, extra=C.addressof(small_buf_extra))},
    )
    assert _unreferenced_workspace_pool_ranges({"g": graph}, snapshot, (ws_pool,), 0) == {}

    # 4. Non-empty extra entry with null sz_ptr.
    null_sz_ptr_extra = (C.c_void_p * 5)(1, C.addressof(buf), 2, 0, 0)
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={100: [1]},
        node_types={1: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL},
        kernel_params={1: SimpleNamespace(func=1001, kernelParams=0, extra=C.addressof(null_sz_ptr_extra))},
    )
    assert _unreferenced_workspace_pool_ranges({"g": graph}, snapshot, (ws_pool,), 0) == {}

    # 5. Non-empty extra entry omitting CU_LAUNCH_PARAM_BUFFER_SIZE.
    missing_sz_extra = (C.c_void_p * 3)(1, C.addressof(buf), 0)
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={100: [1]},
        node_types={1: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL},
        kernel_params={1: SimpleNamespace(func=1001, kernelParams=0, extra=C.addressof(missing_sz_extra))},
    )
    assert _unreferenced_workspace_pool_ranges({"g": graph}, snapshot, (ws_pool,), 0) == {}

    # 6. Both kernelParams and extra non-zero fails closed.
    kp_arg0 = C.c_uint64(0x99999999)
    kp_arr = (C.c_void_p * 1)(C.addressof(kp_arg0))
    ok_extra = (C.c_void_p * 5)(1, C.addressof(buf), 2, C.addressof(sz_ok), 0)
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={100: [1]},
        node_types={1: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL},
        kernel_params={1: SimpleNamespace(func=1001, kernelParams=C.addressof(kp_arr), extra=C.addressof(ok_extra))},
        func_param_sizes={1001: (8,)},
    )
    assert _unreferenced_workspace_pool_ranges({"g": graph}, snapshot, (ws_pool,), 0) == {}


def test_driver_walker_handles_zero_param_kernel_without_disabling_pruning(monkeypatch):
    ws_pool = SimpleNamespace(id=(0, 55))
    snapshot = [
        {
            "device": 0,
            "segment_pool_id": (0, 55),
            "blocks": [
                {"state": "active_allocated", "address": 0x40000000, "size": 0x2000000, "requested_size": 0x800000},
            ],
        }
    ]
    graph = SimpleNamespace(raw_cuda_graph=lambda: 100)

    # Zero-parameter kernel (kernelParams == 0 and extra == 0, cuFuncGetParamInfo reports 0 params)
    # is safely inspected and allows pruning to proceed.
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={100: [1]},
        node_types={1: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL},
        kernel_params={1: SimpleNamespace(func=1001, kernelParams=0, extra=0)},
        func_param_sizes={1001: ()},
    )
    assert _unreferenced_workspace_pool_ranges({"g": graph}, snapshot, (ws_pool,), 0) == {
        (0, 55): [(0x40000000, 0x42000000)]
    }

    # Kernel declaring parameters yet providing neither kernelParams nor extra still fails closed.
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={100: [1]},
        node_types={1: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL},
        kernel_params={1: SimpleNamespace(func=1002, kernelParams=0, extra=0)},
        func_param_sizes={1002: (8,)},
    )
    assert _unreferenced_workspace_pool_ranges({"g": graph}, snapshot, (ws_pool,), 0) == {}


def test_export_model_always_prunes_warmup_pool_and_unreferenced_cublas_ws(monkeypatch, tmp_path):
    graph_pool = SimpleNamespace(id=(0, 2))
    ws_pool = SimpleNamespace(id=(0, 3))
    warmup_pool = SimpleNamespace(id=(0, 4))

    # Graph node 3 references a live warmup_pool block at 0x7000000 (must be preserved!),
    # while warmup_pool block 0x5000000 and ws_pool block 0x200000 are unreferenced (must be pruned!).
    kp_arg0 = C.c_uint64(0x7000000)
    kp_array = (C.c_void_p * 1)(C.addressof(kp_arg0))
    _install_fake_cuda_driver(
        monkeypatch,
        graph_nodes={500: [1, 2, 3]},
        node_types={
            1: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_BATCH_MEM_OP,
            2: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_EMPTY,
            3: _FakeCUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL,
        },
        kernel_params={3: SimpleNamespace(func=3001, kernelParams=C.addressof(kp_array), extra=0)},
        func_param_sizes={3001: (8,)},
        batch_mem_op_params={1: SimpleNamespace(count=1, paramArray=[SimpleNamespace(operation=6)])},
    )

    def fake_snapshot(*args, **kwargs):
        assert args == ()
        return [
            {"device": 0, "segment_pool_id": graph_pool.id, "address": 0x100000, "total_size": 0x20000},
            {
                "device": 0,
                "segment_pool_id": ws_pool.id,
                "address": 0x200000,
                "total_size": 0x2000000,
                "blocks": [
                    {"state": "active_allocated", "address": 0x200000, "size": 0x2000000, "requested_size": 0x800000},
                ],
            },
            {
                "device": 0,
                "segment_pool_id": warmup_pool.id,
                "address": 0x5000000,
                "total_size": 0x4000000,
                "blocks": [
                    {"state": "active_allocated", "address": 0x5000000, "size": 0x2000000, "requested_size": 0x800000},
                    {"state": "active_allocated", "address": 0x7000000, "size": 0x2000000, "requested_size": 0x800000},
                ],
            },
        ]

    captured_requests = []
    monkeypatch.setattr(torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setitem(
        sys.modules,
        "flare_heliopause",
        SimpleNamespace(
            current_context=lambda: (123, 0),
            export_synchronize=lambda ctx, owners: None,
        ),
    )
    monkeypatch.setattr(provenance, "flush_finalizers", lambda: None)
    monkeypatch.setattr(tensor_metadata, "live_metadata", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(memory_inventory, "collect_inventory", lambda *a, **kw: None)
    monkeypatch.setattr(runtime_core, "_graphs", lambda graphs, recorder=None: [])
    monkeypatch.setattr(
        runtime_core.RuntimeCore,
        "_capture",
        lambda self, request, owners, native: (
            captured_requests.append(request),
            setattr(self, "external", ()),
        ),
    )

    export_storage = SimpleNamespace(
        error=None,
        device=0,
        rank=0,
        world=1,
        local_ranks=[0],
        granularity=2 << 20,
        integrated=False,
        EXTERNAL_FLOOR=0,
        graph_pool=graph_pool,
        _cublas_workspace_pool=ws_pool,
        _warmup_pool=warmup_pool,
        dynamic_regions=(),
        unused_ranges=lambda *, snapshot=None: [(0x9000000, 0x9100000)],
        transports=(),
        mappings={},
        peer_storage=None,
        host_regions=(),
        numeric_storage={},
    )
    prepared = SimpleNamespace(
        _consumed=False,
        export_zero_ranges=(),
        buffers={},
        server_config={},
        graphs={"prefill": SimpleNamespace(raw_cuda_graph=lambda: 500)},
        export_events={},
        export_manifest=lambda: {},
        core_data=None,
        async_transfers=(),
        strided_initializers=(),
    )
    images = SimpleNamespace(allocations={}, native=None)

    runtime_core.export_model(prepared, images, export_storage, str(tmp_path / "unused"), options={}, bundle_only=True)
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert (0x9000000, 0x9100000) in req["inactive"]
    assert (0x5000000, 0x7000000) in req["inactive"]
    assert (0x7000000, 0x9000000) not in req["inactive"]
    assert (0x200000, 0x2200000) in req["inactive"]
    assert (0x5000000, 0x2000000) in req["zero_ranges"]
    assert (0x200000, 0x2000000) in req["zero_ranges"]


def test_set_skip_arena_aux_cublas_seed_skips_arena_aux_only(monkeypatch):
    session = object.__new__(RecordedPreparationSession)
    synced: list[int] = []

    class _FakeStream:
        def __init__(self, handle: int):
            self.cuda_stream = handle

        def synchronize(self):
            synced.append(self.cuda_stream)

    s_arena = _FakeStream(101)
    s_extra = _FakeStream(202)
    session._scratch_arena = SimpleNamespace(_auxiliary_stream=s_arena)
    session._extra_auxiliary_streams = []
    session._skip_arena_aux_cublas_seed = False
    session.add_auxiliary_streams((s_extra,))

    for bad in (1, 0, "true", None):
        with pytest.raises(TypeError, match="bool"):
            session.set_skip_arena_aux_cublas_seed(bad)  # type: ignore[arg-type]

    assert capture._explicit_side_stream_handles(session) == (101, 202)
    session.set_skip_arena_aux_cublas_seed(True)
    assert session._skip_arena_aux_cublas_seed is True
    assert capture._explicit_side_stream_handles(session) == (202,)

    stream_entries: list[int] = []

    @contextmanager
    def _noop_ctx(*args, **kwargs):
        yield

    @contextmanager
    def _fake_stream_ctx(s):
        stream_entries.append(s.cuda_stream)
        yield

    monkeypatch.setattr(torch.cuda, "device", _noop_ctx)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", _noop_ctx)
    monkeypatch.setattr(torch, "empty", lambda shape, dtype=None, device=None: torch.zeros((4, 4) if len(shape) == 2 else (4,), dtype=torch.float32))
    monkeypatch.setattr(torch, "empty_like", lambda t: torch.zeros_like(t))
    monkeypatch.setattr(torch, "mm", lambda a, b, out=None: out)
    monkeypatch.setattr(torch, "addmm", lambda bias, a, b, out=None: out)
    monkeypatch.setattr(torch, "bmm", lambda a, b, out=None: out)
    monkeypatch.setattr(torch.Tensor, "view", lambda self, *s: self)

    capture._seed_auxiliary_workspaces(session, "cpu", warmup_storage=SimpleNamespace(graph_pool=object()))
    assert stream_entries == [202]
    assert synced == [202]

    # Resetting skip=False restores seeding of the arena auxiliary stream.
    session.set_skip_arena_aux_cublas_seed(False)
    assert capture._explicit_side_stream_handles(session) == (101, 202)


def test_has_live_captured_workspaces_tracks_trial_graph_pools(monkeypatch):
    monkeypatch.setattr(capture, "_captured_cublas_pools", {})
    graph_pool = SimpleNamespace(id=(0, 10))
    trial_pool_id = (0, 99)
    storage = SimpleNamespace(
        graph_pool=graph_pool,
        _cublas_workspace_pool=None,
        _trial_graph_pools={trial_pool_id},
    )

    live_snapshot = [{"device": 0, "segment_pool_id": trial_pool_id, "address": 0x1000, "total_size": 0x2000}]
    assert capture._has_live_captured_workspaces("cuda:0", graph_pool, storage, snapshot=live_snapshot) is True

    empty_snapshot = [{"device": 0, "segment_pool_id": (0, 777), "address": 0x3000, "total_size": 0x2000}]
    assert capture._has_live_captured_workspaces("cuda:0", graph_pool, storage, snapshot=empty_snapshot) is False

    # snapshot=None delegates to _cuda_memory_snapshot(device).
    monkeypatch.setattr(capture, "_cuda_memory_snapshot", lambda dev: live_snapshot)
    assert capture._has_live_captured_workspaces("cuda:0", graph_pool, storage, snapshot=None) is True
    monkeypatch.setattr(capture, "_cuda_memory_snapshot", lambda dev: empty_snapshot)
    assert capture._has_live_captured_workspaces("cuda:0", graph_pool, storage, snapshot=None) is False


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_real_cuda_graph_walker_prunes_only_unreferenced_pool_block():
    """Exercise the real cuda.bindings.driver + ctypes graph walker on a captured CUDA graph."""
    pytest.importorskip("cuda.bindings.driver")
    device_index = torch.cuda.current_device()
    device = torch.device("cuda", device_index)
    ws_pool = torch.cuda.MemPool()
    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph(keep_graph=True)

    with torch.cuda.use_mem_pool(ws_pool):
        referenced_buf = torch.zeros(4096, dtype=torch.float32, device=device)
        unreferenced_buf = torch.zeros(4096, dtype=torch.float32, device=device)

    ref_ptr = referenced_buf.data_ptr()
    unref_ptr = unreferenced_buf.data_ptr()
    assert ref_ptr != unref_ptr

    # Warm up the kernel on the capture stream before entering CUDA graph capture.
    with torch.cuda.stream(stream):
        referenced_buf.add_(1.0)
    stream.synchronize()

    try:
        with torch.cuda.graph(graph, stream=stream):
            referenced_buf.add_(1.0)
        stream.synchronize()

        snapshot = torch.cuda.memory_snapshot(include_traces=False)
        pool_blocks = [
            (int(block["address"]), int(block["address"]) + int(block["size"]))
            for seg in snapshot
            if seg.get("device") == device_index
            and tuple(seg.get("segment_pool_id", ())) == tuple(ws_pool.id)
            for block in seg.get("blocks", ())
            if block.get("state") == "active_allocated"
        ]
        ref_blocks = [rng for rng in pool_blocks if rng[0] <= ref_ptr < rng[1]]
        unref_blocks = [rng for rng in pool_blocks if rng[0] <= unref_ptr < rng[1]]
        assert len(ref_blocks) == 1
        assert len(unref_blocks) == 1
        assert ref_blocks[0] != unref_blocks[0]

        pruned_by_pool = _unreferenced_workspace_pool_ranges(
            {"decode": graph}, snapshot, (ws_pool,), device_index
        )
        pruned = pruned_by_pool.get(tuple(ws_pool.id), [])
        assert unref_blocks[0] in pruned
        assert ref_blocks[0] not in pruned

        before = float(referenced_buf[0].item())
        graph.replay()
        torch.cuda.synchronize(device)
        assert float(referenced_buf[0].item()) == pytest.approx(before + 1.0)
    finally:
        torch.cuda.synchronize(device)
        graph.reset()
