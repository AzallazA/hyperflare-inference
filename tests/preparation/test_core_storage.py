# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Core storage keeps only requested allocator bytes and, on unified memory, library
allocations above the addresses a serving context occupies."""

import ctypes
import os
import struct

import pytest
import torch

from ignition.preparation.core_storage import CoreStorage


@pytest.mark.parametrize("local_ranks", [0, 4, True])
def test_local_export_rank_count_must_fit_the_global_group(local_ranks):
    with pytest.raises(ValueError, match="local preparation ranks"):
        CoreStorage(world=3, local_ranks=local_ranks)


@pytest.mark.parametrize("window", [
    (CoreStorage.EXTERNAL_FLOOR - (1 << 30), 1 << 36),
    (CoreStorage.EXTERNAL_FLOOR, 0),
])
def test_explicit_device_window_starts_at_the_floor_and_is_nonempty(window):
    with pytest.raises(ValueError, match="device window"):
        CoreStorage(device_window=window)


def test_cuda_access_descriptor_array_matches_driver_abi():
    from ignition.preparation.core_storage import _Access, _Location

    access = (_Access * 2)(_Access(_Location(3, 0), 3), _Access(_Location(1, 7), 3))
    assert bytes(access) == struct.pack("<6i", 3, 0, 3, 1, 7, 3)
    assert ctypes.sizeof(_Access) == 12


def test_unused_bytes_include_live_block_padding_and_retired_pools(monkeypatch):
    base = 0x200000000000
    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    storage._preparation_pools = {(0, 1), (0, 2)}
    storage._weight_arenas = []

    def block(offset, size, requested, state="active_allocated"):
        return dict(address=base + offset, size=size, requested_size=requested, state=state)

    def segment(device, pool, blocks):
        return dict(device=device, segment_pool_id=pool, blocks=blocks)

    def snapshot(*, include_traces):
        assert include_traces is False
        return [
            segment(0, (0, 1), [block(0, 64, 32), block(64, 32, 0, "inactive"), block(96, 32, 32)]),
            segment(0, (0, 2), [block(128, 64, 24, "active_awaiting_free")]),
            segment(0, (0, 3), [block(192, 64, 0, "inactive")]),
            segment(1, (0, 1), [block(256, 64, 0, "inactive")]),
        ]
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)
    unused = storage.unused_ranges()
    assert unused == [(base + 32, base + 64), (base + 64, base + 96), (base + 152, base + 192)]

@pytest.mark.skipif(os.name == "nt", reason="Linux core address layout")
def test_linux_device_ranges_avoid_mimalloc_arena_hints():
    # mimalloc hints its aligned arena reservations into 2-6 TiB; PyTorch allocates CPU tensors there.
    hint_start, hint_end = 2 << 40, 6 << 40
    for rank in range(16):
        start = CoreStorage.DEVICE_BASE + rank * CoreStorage.RESERVATION_BYTES
        end = start + CoreStorage.RESERVATION_BYTES
        assert end <= hint_start or start >= hint_end


@pytest.mark.skipif(os.name != "nt", reason="Windows WDDM address layout")
def test_windows_host_range_stays_below_stalling_wddm_addresses():
    # RTX Spark's driver stalls on host-address hints at 16 TiB and 32 TiB.
    assert CoreStorage.DEVICE_BASE + CoreStorage.RESERVATION_BYTES <= CoreStorage.HOST_BASE
    assert CoreStorage.HOST_BASE + CoreStorage.HOST_RESERVATION_BYTES <= 16 << 40


def test_scratch_pool_retire_guards_unbacked_and_materialize_syncs_with_gpudirect(monkeypatch):
    from types import SimpleNamespace
    from ignition.preparation import core_storage
    from ignition.preparation.core_storage import ScratchPool

    synced = []
    emptied = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: synced.append(device))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))

    # retire() rejects an unbacked pool.
    pool = ScratchPool.__new__(ScratchPool)
    pool.storage = SimpleNamespace(cuda=object(), device=2, gpudirect=True)
    pool.pool = object()
    pool.unbacked = [(0x1000, 4096), (0x2000, 8192)]
    with pytest.raises(RuntimeError, match="cannot retire unbacked ScratchPool"):
        pool.retire()
    assert pool.pool is not None and not emptied

    # Partial OOM during materialize() still synchronizes after >= 1 remapped segment and passes gpudirect.
    calls = []

    def fake_region(cuda, address, size, device, *, gpudirect=False):
        calls.append((address, size, device, gpudirect))
        if len(calls) == 2:
            raise MemoryError("simulated OOM on second segment")

    monkeypatch.setattr(core_storage, "DeviceRegion", fake_region)
    with pytest.raises(MemoryError, match="simulated OOM"):
        pool.materialize()
    assert calls == [
        (0x2000, 8192, 2, True),
        (0x1000, 4096, 2, True),
    ]
    assert synced == [2]
    assert pool.unbacked == [(0x1000, 4096)]

    # OOM on the very first segment (0 remapped) must not spuriously synchronize.
    synced.clear()
    monkeypatch.setattr(
        core_storage,
        "DeviceRegion",
        lambda *args, **kwargs: (_ for _ in ()).throw(MemoryError("immediate OOM")),
    )
    with pytest.raises(MemoryError, match="immediate OOM"):
        pool.materialize()
    assert synced == []
    assert pool.unbacked == [(0x1000, 4096)]

    # Successful materialization drains unbacked, synchronizes, and allows retire().
    calls.clear()
    monkeypatch.setattr(
        core_storage,
        "DeviceRegion",
        lambda cuda, address, size, device, *, gpudirect=False: calls.append((address, size, device, gpudirect)),
    )
    pool.materialize()
    assert calls == [(0x1000, 4096, 2, True)]
    assert synced == [2]
    assert pool.unbacked == []
    pool.retire()
    assert pool.pool is None and emptied == [True]


def test_warmup_pool_reuses_one_core_allocator_pool(monkeypatch):
    from types import SimpleNamespace

    created = []

    class FakeMemPool:
        def __init__(self, allocator):
            self.allocator = allocator
            self.id = (0, 99 + len(created))
            created.append(self)

    sentinel_alloc = object()
    storage = CoreStorage.__new__(CoreStorage)
    storage._allocator = SimpleNamespace(allocator=lambda: sentinel_alloc)
    storage._preparation_pools = set()
    monkeypatch.setattr(torch.cuda, "MemPool", FakeMemPool)

    first = storage.warmup_pool()
    second = storage.warmup_pool()
    assert first is second
    assert len(created) == 1
    assert first.allocator is sentinel_alloc
    assert first.id in storage._preparation_pools


def test_transient_pin_check_snapshots_without_mempool_id_and_filters_pool(monkeypatch):
    from types import SimpleNamespace

    calls = []

    def snapshot(*args, **kwargs):
        calls.append((args, kwargs))
        assert args == ()
        assert kwargs == {"include_traces": False}
        return [
            {
                "device": 0,
                "segment_pool_id": (0, 610),
                "blocks": [{"address": 0x1000, "requested_size": 64, "state": "active_allocated"}],
            },
            {
                "device": 1,
                "segment_pool_id": (0, 611),
                "blocks": [{"address": 0x2000, "requested_size": 64, "state": "active_allocated"}],
            },
            {
                "device": 0,
                "segment_pool_id": (0, 611),
                "blocks": [{"address": 0x3000, "requested_size": 0, "state": "inactive"}],
            },
        ]

    storage = CoreStorage.__new__(CoreStorage)
    storage.device = 0
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)

    storage._assert_no_pinned_transient_allocations(SimpleNamespace(id=(0, 611)))
    assert calls == [((), {"include_traces": False})]


def test_scratch_pool_release_backing_snapshots_without_mempool_id_and_filters_pool(monkeypatch):
    from types import SimpleNamespace
    from ignition.preparation.core_storage import ScratchPool

    calls = []
    unmapped = []

    def snapshot(*args, **kwargs):
        calls.append((args, kwargs))
        assert args == ()
        assert kwargs == {"include_traces": False}
        return [
            {"device": 0, "segment_pool_id": (0, 610), "address": 0x100000},
            {"device": 1, "segment_pool_id": (0, 611), "address": 0x200000},
            {"device": 0, "segment_pool_id": (0, 611), "address": 0x300000},
        ]

    class FakeCuda:
        def call(self, name, addr, size):
            assert name == "cuMemUnmap"
            unmapped.append((addr.value, size.value))

    scratch = ScratchPool.__new__(ScratchPool)
    scratch.pool_id = (0, 611)
    scratch.unbacked = []
    scratch.storage = SimpleNamespace(
        device=0,
        cuda=FakeCuda(),
        mappings={0x300000: SimpleNamespace(nbytes=0x200000)},
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)

    scratch.release_backing()
    assert calls == [((), {"include_traces": False})]
    assert unmapped == [(0x300000, 0x200000)]
    assert scratch.unbacked == [(0x300000, 0x200000)]


def test_scratch_pool_retire_discard_unbacked_snapshots_without_mempool_id(monkeypatch):
    from types import SimpleNamespace
    from ignition.preparation.core_storage import ScratchPool

    calls = []

    def snapshot(*args, **kwargs):
        calls.append((args, kwargs))
        assert args == ()
        assert kwargs == {"include_traces": False}
        return [
            {
                "device": 0,
                "segment_pool_id": (0, 610),
                "blocks": [{"size": 4096, "state": "active_allocated"}],
            },
            {
                "device": 0,
                "segment_pool_id": (0, 611),
                "blocks": [{"size": 0, "state": "inactive"}],
            },
        ]

    scratch = ScratchPool.__new__(ScratchPool)
    scratch.pool_id = (0, 611)
    scratch.pool = object()
    scratch.unbacked = [(0x300000, 0x200000)]
    scratch.storage = SimpleNamespace(device=0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)

    scratch.retire(discard_unbacked=True)
    assert calls == [((), {"include_traces": False})]
    assert scratch.unbacked == []
    assert scratch.pool is None
