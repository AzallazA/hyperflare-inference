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
