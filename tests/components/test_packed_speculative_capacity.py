# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packed catalogs refine physical row budgets independently of proposal depth."""

from fractions import Fraction

import pytest

from ignition.components.capacity import (
    PACKED_ALIGN_SM120_ENV,
    batch_capacities,
    packed_speculative_shapes,
    parallel_speculative_shapes,
)


@pytest.mark.parametrize("concurrency", [1, 3, 8, 32, 64])
@pytest.mark.parametrize("width", [2, 6, 8])
@pytest.mark.parametrize("capacity", [8, 31, 128, 512])
def test_catalog_covers_capacity_endpoints_without_exceeding_row_budget(concurrency, width, capacity):
    shapes = packed_speculative_shapes(concurrency, width, capacity)
    assert len(shapes) == len(set(shapes)) <= 64
    for batch in batch_capacities(concurrency):
        physical = [tokens for b, tokens in shapes if b == batch]
        upper = min(capacity, batch * width)
        if batch < upper:
            assert physical[0] == batch + 1
            assert physical[-1] == upper
        else:
            assert not physical
        assert all(batch < tokens <= upper for tokens in physical)
    assert (1, width) in shapes


@pytest.mark.parametrize("width,counts,saturation", [
    (6, (5, 7, 7, 8, 7, 9, 9, 7, 5), 445),
    (8, (5, 6, 8, 8, 9, 9, 9, 5, 5), 543),
])
def test_default_density_covers_intermediate_batches_within_graph_budget(width, counts, saturation):
    assert batch_capacities(32) == (1, 2, 4, 6, 8, 12, 16, 24, 32)
    shapes = packed_speculative_shapes(32, width, 128)
    assert len(shapes) == 64
    assert max(batch for batch, _ in shapes) == 32
    assert max(tokens for _, tokens in shapes) == 128
    assert tuple(sum(b == batch for b, _ in shapes) for batch in batch_capacities(32)) == counts
    assert (1, 2) in shapes and (1, width) in shapes
    complete = packed_speculative_shapes(32, width, 128, 1000)
    assert len(complete) == saturation
    assert set(complete) == {(batch, tokens) for batch in batch_capacities(32)
                             for tokens in range(batch + 1, min(128, batch * width) + 1)}


def test_each_budget_adds_one_graph_by_refining_the_largest_relative_gap():
    previous = packed_speculative_shapes(32, 6, 128, 18)
    for budget in range(19, 90):
        shapes = packed_speculative_shapes(32, 6, 128, budget)
        assert set(previous) < set(shapes)
        assert len(shapes) == budget
        batch, middle = (set(shapes) - set(previous)).pop()
        intervals = [(Fraction(upper, lower), b, lower, upper)
            for b in batch_capacities(32)
            for lower, upper in zip([p for old_b, p in previous if old_b == b],
                                    [p for old_b, p in previous if old_b == b][1:])
            if upper - lower > 1]
        _, selected_batch, lower, upper = min(intervals, key=lambda gap: (-gap[0], *gap[1:]))
        assert batch == selected_batch
        assert middle == min(range(lower + 1, upper), key=lambda value:
            (max(Fraction(value, lower), Fraction(upper, value)), value))
        previous = shapes


def test_small_domains_saturate_without_duplicate_endpoints():
    assert packed_speculative_shapes(1, 2, graph_budget=1) == ((1, 2),)
    assert packed_speculative_shapes(1, 2, graph_budget=64) == ((1, 2),)
    assert packed_speculative_shapes(32, 6, 6) == (
        (1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
        (2, 3), (2, 4), (2, 5), (2, 6), (4, 5), (4, 6))


@pytest.mark.parametrize("budget", [0, -1, 12, 17, True, 64.0, None])
def test_budget_must_cover_mandatory_endpoints(budget):
    with pytest.raises(ValueError, match="at least 18.*9 eligible request buckets"):
        packed_speculative_shapes(32, 6, 128, budget)


@pytest.mark.parametrize("width", [0, 1, 1 << 31, True, 6.0])
def test_logical_width_is_a_supported_positive_draft_block(width):
    with pytest.raises(ValueError, match="width"):
        packed_speculative_shapes(32, width)


@pytest.mark.parametrize("capacity", [96, 128])
@pytest.mark.parametrize("budget", [48, 64])
def test_sm120_alignment_selects_ds41_tp3_aligned_shapes_within_budget(capacity, budget):
    shapes = packed_speculative_shapes(16, 6, capacity, budget, aligned_sm120=True)
    assert len(shapes) == len(set(shapes)) == budget
    assert (16, 47) in shapes
    assert (6, 32) in shapes
    assert (8, 47) in shapes
    assert (8, 48) not in shapes
    assert (12, 32) in shapes
    assert (12, 31) not in shapes
    assert (12, 62) in shapes
    assert (12, 58) not in shapes
    for batch, tokens in shapes:
        assert batch < tokens <= min(capacity, batch * 6)


def test_sm120_env_flag_and_explicit_override_hooks(monkeypatch):
    default_shapes = packed_speculative_shapes(16, 6, 128, 64)
    assert (8, 48) in default_shapes
    assert (16, 47) not in default_shapes

    monkeypatch.setenv(PACKED_ALIGN_SM120_ENV, "1")
    env_aligned = packed_speculative_shapes(16, 6, 128, 64)
    assert env_aligned == packed_speculative_shapes(16, 6, 128, 64, aligned_sm120=True)
    assert packed_speculative_shapes(16, 6, 128, 64, aligned_sm120=False) == default_shapes

    parallel = parallel_speculative_shapes(16, (1, 6), 128, 64)
    assert (16, 6, 47) in parallel
    assert (6, 6, 32) in parallel
    assert (8, 6, 47) in parallel
    assert (8, 6, 48) not in parallel
    assert (12, 6, 32) in parallel
    assert (12, 6, 62) in parallel
    for batch in batch_capacities(16):
        assert (batch, 1, batch) in parallel

    # Minimal endpoint-only budget never raises even when SM120 anchors are active.
    minimal = packed_speculative_shapes(16, 6, 128, 14, aligned_sm120=True)
    assert len(minimal) == 14
    assert (8, 47) in minimal and (8, 48) not in minimal

    # Recipe override hooks respect bounds and avoid collisions.
    custom = packed_speculative_shapes(
        16,
        6,
        64,
        32,
        aligned_sm120=False,
        extra_shapes=((16, 47), (16, 999), (6, 32)),
        snap_shapes={(8, 48): 47, (1, 2): 2},
    )
    assert len(custom) == 32
    assert (16, 47) in custom and (16, 999) not in custom
    assert (6, 32) in custom
    assert (8, 47) in custom and (8, 48) not in custom
