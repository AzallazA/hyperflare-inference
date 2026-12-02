# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preserve temporary lifetimes, optional flat 1D pool packing, and retain compiler pool sizes for capture."""

import os
import random
import time
import sympy

from . import _replace

FLAT_POOL_SWITCH = "FLARE_FLAT_MEMORY_POOL"
FLAT_POOL_COMPACT_SWITCH = "FLARE_FLAT_MEMORY_POOL_COMPACT"
_DEFAULT_COMPACT_MIN_BYTES = 64 << 20


def flat_pool_enabled() -> bool:
    value = os.environ.get(FLAT_POOL_SWITCH, "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"{FLAT_POOL_SWITCH}={value!r}: expected 0 or 1")
    return value == "1"


def flat_pool_compact_enabled() -> bool:
    """Enable Balas-Taillard disjunctive-graph strip-packing compaction inside flat pool packing (default on)."""
    value = os.environ.get(FLAT_POOL_COMPACT_SWITCH, "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"{FLAT_POOL_COMPACT_SWITCH}={value!r}: expected 0 or 1")
    return value != "0"


class _FlatAllocationRoot:
    """Flat 1D offset-packed root for an Inductor AllocationPool (zero guillotine fragmentation)."""

    def __init__(self, total_bytes: int, assignments: list):
        self._total_bytes = int(total_bytes)
        self._assignments = assignments
        self.allocations = ()
        self._live_ranges = None

    def get_symbolic_size(self):
        return sympy.Integer(self._total_bytes)

    def get_live_ranges(self):
        if self._live_ranges is None:
            from torch._inductor.codegen.memory_planning import LiveRange, LiveRanges

            ranges = [block.live_range for block, _ in self._assignments]
            self._live_ranges = LiveRanges(ranges if ranges else [LiveRange(0, 0)])
        return self._live_ranges

    def finalize(self, pool, offset):
        base = int(offset)
        for block, block_offset in self._assignments:
            block.finalize(pool, sympy.Integer(base + block_offset))
        return self


def _align_up(value: int, align_bytes: int) -> int:
    return (value + align_bytes - 1) // align_bytes * align_bytes if value else 0


def _build_conflict_graph(beg: list[int], end: list[int]) -> list[list[int]]:
    """Build exact interval-overlap adjacency list for half-open [beg[i], end[i]) ranges."""
    n = len(beg)
    events = []
    for i in range(n):
        events.append((beg[i], 1, i))
        events.append((end[i], 0, i))
    events.sort()
    active: set[int] = set()
    adj: list[list[int]] = [[] for _ in range(n)]
    for _, kind, i in events:
        if kind == 0:
            active.remove(i)
        else:
            for j in active:
                adj[i].append(j)
                adj[j].append(i)
            active.add(i)
    for nbrs in adj:
        nbrs.sort()
    return adj


def _live_peak_aligned(indices, nb: list[int], beg: list[int], end: list[int], align_bytes: int) -> int:
    """Exact maximum simultaneous live byte footprint across ``indices`` (aligned up)."""
    events = []
    for i in indices:
        events.append((beg[i], nb[i]))
        events.append((end[i], -nb[i]))
    events.sort()
    cur = peak = 0
    for _, delta in events:
        cur += delta
        if cur > peak:
            peak = cur
    return _align_up(peak, align_bytes)


def _greedy_place_above(
    nodes: list[int],
    nb: list[int],
    span: list[int],
    beg: list[int],
    adj: list[list[int]],
    fixed_offs: dict[int, int],
    floor_of: list[int],
    align_bytes: int,
) -> dict[int, int]:
    offs = dict(fixed_offs)
    for i in sorted(nodes, key=lambda idx: (-nb[idx], -span[idx], beg[idx], idx)):
        occ = sorted((offs[j], offs[j] + nb[j]) for j in adj[i] if j in offs)
        cand = floor_of[i]
        nbytes = nb[i]
        for start, stop in occ:
            if cand + nbytes <= start:
                break
            if stop > cand:
                cand = _align_up(stop, align_bytes)
        offs[i] = cand
    return offs


def _balas_taillard_subdag(
    comp: list[int],
    nb: list[int],
    nb_al: list[int],
    adj: list[list[int]],
    sub_set: set[int],
    init_offs: dict[int, int],
    floor_of: list[int],
    target_stop: int,
    max_iters: int,
    deadline: float,
    seed: int,
    *,
    tabu_key_reversed: bool = True,
) -> tuple[list[int], int]:
    """Disjunctive-graph Balas-Taillard tabu compaction over ``comp``.

    Every interval conflict inside ``comp`` is oriented by ``init_offs`` into an acyclic DAG.
    Because every node has strictly positive size and ``dist`` holds exact longest-path offsets,
    reversing any tight critical arc ``(u -> v)`` is mathematically guaranteed to keep the DAG
    acyclic. External nodes in ``sub_set - comp`` stay fixed via ``cfloor`` / ``fixed_above``.
    """
    m = len(comp)
    comp_set = set(comp)
    cmap = {idx: k for k, idx in enumerate(comp)}
    cnb = [nb[idx] for idx in comp]
    cnb_al = [nb_al[idx] for idx in comp]
    cfloor = [floor_of[idx] for idx in comp]
    fixed_above = [1 << 62] * m
    for k, idx in enumerate(comp):
        ou = init_offs[idx]
        for j in adj[idx]:
            if j in sub_set and j not in comp_set:
                oj = init_offs[j]
                if oj < ou:
                    end_j = oj + nb_al[j]
                    if end_j > cfloor[k]:
                        cfloor[k] = end_j
                elif oj < fixed_above[k]:
                    fixed_above[k] = oj

    out_e: list[list[int]] = [[] for _ in range(m)]
    in_e: list[list[int]] = [[] for _ in range(m)]
    for u in range(m):
        ou = init_offs[comp[u]]
        for j in adj[comp[u]]:
            v = cmap.get(j)
            if v is not None and u < v:
                ov = init_offs[comp[v]]
                if ou < ov or (ou == ov and u < v):
                    out_e[u].append(v)
                    in_e[v].append(u)
                else:
                    out_e[v].append(u)
                    in_e[u].append(v)

    def fwd_bwd():
        indeg = [len(in_e[u]) for u in range(m)]
        topo = [u for u in range(m) if indeg[u] == 0]
        dist = list(cfloor)
        parent = [-1] * m
        qi = 0
        violated = False
        while qi < len(topo):
            u = topo[qi]
            qi += 1
            if dist[u] + cnb[u] > fixed_above[u]:
                violated = True
            du_end = dist[u] + cnb_al[u]
            for v in out_e[u]:
                if du_end > dist[v]:
                    dist[v] = du_end
                    parent[v] = u
                nd = indeg[v] - 1
                indeg[v] = nd
                if nd == 0:
                    topo.append(v)
        if len(topo) != m:
            raise AssertionError("disjunctive-graph compaction encountered a cycle")
        tail = list(cnb)
        for u in reversed(topo):
            tu = cnb_al[u]
            best_t = cnb[u]
            for v in out_e[u]:
                val = tu + tail[v]
                if val > best_t:
                    best_t = val
            tail[u] = best_t
        worst = 0
        worst_h = dist[0] + cnb[0]
        for u in range(1, m):
            h = dist[u] + cnb[u]
            if h > worst_h:
                worst_h = h
                worst = u
        return worst_h, dist, tail, parent, worst, violated

    cur_h, dist, tail, parent, worst, _ = fwd_bwd()
    best_h = cur_h
    best_d = list(dist)
    rng = random.Random(seed)
    tabu: dict[tuple[int, int], int] = {}
    no_imp = 0
    near_margin = max(1, best_h // 100)

    for it in range(1, max_iters + 1):
        if best_h <= target_stop:
            break
        if (it & 31) == 0 and time.perf_counter() >= deadline:
            break
        crit = []
        cur = worst
        while parent[cur] != -1:
            pred = parent[cur]
            crit.append((pred, cur))
            cur = pred
        if not crit:
            break
        best_mv = None
        best_est = 1 << 62
        best_any = None
        best_any_est = 1 << 62
        for u, v in crit:
            nd_v = cfloor[v]
            for p in in_e[v]:
                if p != u:
                    val = dist[p] + cnb_al[p]
                    if val > nd_v:
                        nd_v = val
            nd_u = dist[u]
            if nd_v + cnb_al[v] > nd_u:
                nd_u = nd_v + cnb_al[v]
            nt_u = cnb[u]
            tu_al = cnb_al[u]
            for s in out_e[u]:
                if s != v:
                    val = tu_al + tail[s]
                    if val > nt_u:
                        nt_u = val
            nt_v = cnb_al[v] + nt_u
            if cnb[v] > nt_v:
                nt_v = cnb[v]
            tv_al = cnb_al[v]
            for s in out_e[v]:
                val = tv_al + tail[s]
                if val > nt_v:
                    nt_v = val
            est = nd_u + nt_u if (nd_u + nt_u) >= (nd_v + nt_v) else (nd_v + nt_v)
            if est < best_any_est:
                best_any_est = est
                best_any = (u, v)
            if tabu.get((u, v), 0) <= it or est < best_h:
                if est < best_est:
                    best_est = est
                    best_mv = (u, v)
        if best_mv is None:
            best_mv = rng.choice(crit) if (not tabu_key_reversed or best_any is None) else best_any
        u, v = best_mv
        out_e[u].remove(v)
        in_e[v].remove(u)
        out_e[v].append(u)
        in_e[u].append(v)
        res = fwd_bwd()
        if res[5]:
            out_e[v].remove(u)
            in_e[u].remove(v)
            out_e[u].append(v)
            in_e[v].append(u)
            tabu[(u, v)] = it + 25
            continue
        tabu[(v, u) if tabu_key_reversed else (u, v)] = it + 8 + rng.randrange(14)
        cur_h, dist, tail, parent, worst, _ = res
        if cur_h < best_h:
            best_h = cur_h
            best_d = list(dist)
            no_imp = 0
        else:
            no_imp += 1
            if no_imp > 140:
                near = [u for u in range(m) if dist[u] + cnb[u] >= cur_h - near_margin]
                if near:
                    worst = rng.choice(near)
                no_imp = 0

    return best_d, best_h


def _finish_with_small_items(
    n: int,
    nb: list[int],
    span: list[int],
    beg: list[int],
    adj: list[list[int]],
    partial_offs: dict[int, int],
    align_bytes: int,
) -> tuple[int, list[int]]:
    placed = [-1] * n
    for idx, off in partial_offs.items():
        placed[idx] = off
    rem = [i for i in range(n) if placed[i] < 0]
    rem.sort(key=lambda idx: (-nb[idx], -span[idx], beg[idx], idx))
    for i in rem:
        occ = sorted((placed[j], placed[j] + nb[j]) for j in adj[i] if placed[j] >= 0)
        cand = 0
        nbytes = nb[i]
        for start, stop in occ:
            if cand + nbytes <= start:
                break
            if stop > cand:
                cand = _align_up(stop, align_bytes)
        placed[i] = cand
    total = _align_up(max((placed[i] + nb[i] for i in range(n)), default=0), align_bytes)
    return total, placed


def _compact_flat_pool_offsets(
    nb: list[int],
    beg: list[int],
    end: list[int],
    adj: list[list[int]],
    greedy_tot: int,
    greedy_offs: list[int],
    align_bytes: int,
    budget_s: float = 3.0,
) -> tuple[int, list[int]]:
    """Pinned-floor + coarse-to-fine Balas-Taillard disjunctive-graph strip-packing compaction.

    Always starts from the greedy baseline and returns ``min(greedy, rolling_dag, focused_dag)``
    so compaction can never regress pool size on any input.
    """
    n = len(nb)
    span = [end[i] - beg[i] for i in range(n)]
    nb_al = [_align_up(x, align_bytes) for x in nb]
    peak_al = _live_peak_aligned(range(n), nb, beg, end, align_bytes)
    gap_margin = max(align_bytes, min(256 << 10, peak_al // 256))
    if greedy_tot <= peak_al + gap_margin:
        return greedy_tot, greedy_offs

    min_b, max_e = min(beg), max(end)
    total_span = max(1, max_e - min_b)
    max_nb = max(nb)

    # Pin long-lived buffers (>= 20% of total graph span) cleanly at offset 0 so they never
    # stack atop transient staircases; short-lived buffers compact cleanly above their floor.
    pinned = [i for i in range(n) if span[i] >= total_span * 0.20]
    if len(pinned) == n:
        pinned = []
    pinned_set = set(pinned)
    pinned_offs = _greedy_place_above(pinned, nb, span, beg, adj, {}, [0] * n, align_bytes)
    floor_of = [0] * n
    for i in range(n):
        if i in pinned_set:
            continue
        floor = 0
        for j in adj[i]:
            if j in pinned_offs:
                top = pinned_offs[j] + nb_al[j]
                if top > floor:
                    floor = top
        floor_of[i] = floor

    best_tot = greedy_tot
    best_offs = greedy_offs
    t_start = time.perf_counter()

    # Coarse-to-fine size tiers (mirrors large activations -> medium temps -> 256 KiB polish).
    thr1 = max(align_bytes, max_nb // 8)
    thr2 = max(align_bytes, max_nb // 48)
    thr3 = max(align_bytes, min(256 << 10, max_nb // 128))
    big1 = [i for i in range(n) if i not in pinned_set and nb[i] >= thr1]
    big1_set = set(big1)
    big2 = [i for i in range(n) if i not in pinned_set and nb[i] >= thr2]
    big2_set = set(big2)
    big3 = [i for i in range(n) if i not in pinned_set and nb[i] >= thr3]
    rem12 = [i for i in big2 if i not in big1_set]
    rem23 = [i for i in big3 if i not in big2_set]
    peak1 = _live_peak_aligned(list(pinned_set) + big1, nb, beg, end, align_bytes)

    # Pass 1: Rolling BFS-window Balas-Taillard (3 coarse-to-fine stages, deterministic caps).
    def run_rolling_stage(
        sub: list[int],
        offs: dict[int, int],
        target_stop: int,
        max_rounds: int,
        max_win: int,
        stage_deadline: float,
        seed: int,
    ) -> dict[int, int]:
        if len(sub) < 2:
            return offs
        offs = dict(offs)
        sub_set = set(sub)
        stuck: dict[int, int] = {}
        for rnd in range(max_rounds):
            if time.perf_counter() >= stage_deadline:
                break
            worst_node = -1
            worst_h = 0
            alt_node = -1
            alt_h = 0
            for i in sub:
                h = offs[i] + nb[i]
                if h > worst_h:
                    worst_h = h
                    worst_node = i
                if h > alt_h and stuck.get(i, 0) <= rnd:
                    alt_h = h
                    alt_node = i
            if worst_h <= target_stop:
                break
            if alt_node != -1 and alt_h > target_stop:
                center = alt_node
                win_cap = max_win
                win_iters = 500
            else:
                center = worst_node
                win_cap = min(len(sub), max_win * 2)
                win_iters = 800
                stuck.clear()

            win = [center]
            win_set = {center}
            qi = 0
            while qi < len(win) and len(win) < win_cap:
                u = win[qi]
                qi += 1
                nbrs = [v for v in adj[u] if v in sub_set and v not in win_set]
                nbrs.sort(key=lambda v: (-(offs[v] + nb[v]), -nb[v], v))
                for v in nbrs:
                    if len(win) >= win_cap:
                        break
                    win_set.add(v)
                    win.append(v)
            if len(win) <= 2:
                stuck[center] = rnd + 8
                continue
            before_h = max(offs[i] + nb[i] for i in win)
            best_d, after_h = _balas_taillard_subdag(
                win, nb, nb_al, adj, sub_set, offs, floor_of, target_stop,
                win_iters, stage_deadline, seed + rnd * 997,
            )
            if after_h < before_h:
                for k, idx in enumerate(win):
                    offs[idx] = best_d[k]
            else:
                stuck[center] = rnd + 8
        return offs

    p1_budget = budget_s * 0.45
    offs1 = _greedy_place_above(big1, nb, span, beg, adj, pinned_offs, floor_of, align_bytes)
    offs1 = run_rolling_stage(big1, offs1, peak1, 28, 75, t_start + p1_budget * 0.40, 42)
    offs2 = _greedy_place_above(rem12, nb, span, beg, adj, offs1, floor_of, align_bytes)
    offs2 = run_rolling_stage(big2, offs2, peak_al, 24, 95, t_start + p1_budget * 0.78, 7)
    offs3 = _greedy_place_above(rem23, nb, span, beg, adj, offs2, floor_of, align_bytes)
    offs3 = run_rolling_stage(big3, offs3, peak_al, 12, 110, t_start + p1_budget, 19)
    cand_tot, cand_offs = _finish_with_small_items(n, nb, span, beg, adj, offs3, align_bytes)
    if cand_tot < best_tot:
        best_tot, best_offs = cand_tot, cand_offs

    # Pass 2: If a meaningful gap remains, run global hot-component Balas-Taillard (excels on
    # wider staircases where local BFS windows miss cross-layer couplings).
    if best_tot > peak_al + max(4 << 20, peak_al // 64) and time.perf_counter() - t_start < budget_s:
        def run_focused_stage(
            sub: list[int],
            offs: dict[int, int],
            target_stop: int,
            max_iters: int,
            stage_deadline: float,
            seed: int,
        ) -> dict[int, int]:
            if len(sub) < 2:
                return offs
            sub_set = set(sub)
            hot = [i for i in sub if offs[i] + nb[i] > target_stop]
            if not hot:
                return offs
            keep = set(hot)
            frontier = list(hot)
            for _ in range(4):
                nxt = []
                for u in frontier:
                    for v in adj[u]:
                        if v in sub_set and v not in keep:
                            keep.add(v)
                            nxt.append(v)
                frontier = nxt
            comps: list[list[int]] = []
            vis: set[int] = set()
            for u in sorted(keep):
                if u in vis:
                    continue
                comp = []
                stk = [u]
                vis.add(u)
                while stk:
                    x = stk.pop()
                    comp.append(x)
                    for y in adj[x]:
                        if y in keep and y not in vis:
                            vis.add(y)
                            stk.append(y)
                comp.sort()
                comps.append(comp)
            comps.sort(key=lambda c: (-max(offs[i] + nb[i] for i in c), c[0]))
            out = dict(offs)
            rem_time = max(0.05, stage_deadline - time.perf_counter())
            per_comp = rem_time / max(1, len(comps))
            for ci, comp in enumerate(comps):
                if len(comp) <= 2 or time.perf_counter() >= stage_deadline:
                    continue
                comp_deadline = min(stage_deadline, time.perf_counter() + per_comp)
                best_d, _ = _balas_taillard_subdag(
                    comp, nb, nb_al, adj, sub_set, out, floor_of, target_stop,
                    max_iters, comp_deadline, seed + ci * 997, tabu_key_reversed=False,
                )
                for k, idx in enumerate(comp):
                    out[idx] = best_d[k]
            return out

        thr3_f = max(align_bytes, min(1 << 20, max_nb // 128))
        big3_f = [i for i in range(n) if i not in pinned_set and nb[i] >= thr3_f]
        rem23_f = [i for i in big3_f if i not in big2_set]
        rem_s = max(0.2, budget_s - (time.perf_counter() - t_start))
        t_p2 = time.perf_counter()
        f1 = _greedy_place_above(big1, nb, span, beg, adj, pinned_offs, floor_of, align_bytes)
        f1 = run_focused_stage(big1, f1, peak1, 2000, t_p2 + rem_s * 0.45, 42)
        f2 = _greedy_place_above(rem12, nb, span, beg, adj, f1, floor_of, align_bytes)
        f2 = run_focused_stage(big2, f2, peak_al, 800, t_p2 + rem_s * 0.80, 7)
        f3 = _greedy_place_above(rem23_f, nb, span, beg, adj, f2, floor_of, align_bytes)
        f3 = run_focused_stage(big3_f, f3, peak_al, 300, t_p2 + rem_s, 19)
        cand_tot2, cand_offs2 = _finish_with_small_items(n, nb, span, beg, adj, f3, align_bytes)
        if cand_tot2 < best_tot:
            best_tot, best_offs = cand_tot2, cand_offs2

    return best_tot, best_offs


def _verify_flat_pool_layout(
    placed: list[tuple[int, int, int, int]],
    total: int,
    align_bytes: int,
) -> None:
    """Verify alignment, bounds, and zero spatio-temporal overlap via O(N log N + E) sweep."""
    events = []
    for idx, (b, e, o, oe) in enumerate(placed):
        if o < 0 or o % align_bytes != 0 or oe > total:
            raise AssertionError(f"flat pool alignment/bounds violated: [{o}, {oe}) vs {total}")
        events.append((b, 1, idx))
        events.append((e, 0, idx))
    events.sort()
    active: set[int] = set()
    for _, kind, idx in events:
        if kind == 0:
            active.remove(idx)
        else:
            b1, e1, o1, oe1 = placed[idx]
            for other in active:
                b2, e2, o2, oe2 = placed[other]
                if o1 < oe2 and o2 < oe1:
                    raise AssertionError(
                        f"flat pool overlap: [{b1},{e1})@[{o1},{oe1}) vs [{b2},{e2})@[{o2},{oe2})"
                    )
            active.add(idx)


def _pack_flat_pool(
    blocks,
    align_bytes: int = 256,
    *,
    compact: bool | None = None,
    compact_min_bytes: int = _DEFAULT_COMPACT_MIN_BYTES,
    compact_budget_s: float = 3.5,
):
    """1D offset packing over exact half-open LiveRange [begin, end) intervals.

    Computes a fast greedy largest-first baseline and, for large pools when compaction is enabled
    (``FLARE_FLAT_MEMORY_POOL_COMPACT=1``, default on), refines offsets with pinned-floor
    Balas-Taillard disjunctive-graph strip-packing compaction, keeping the strictly smaller layout.
    Returns ``(total_bytes, [(block, offset), ...])`` or ``None`` if any block has a symbolic or
    deferred size.
    """
    nonzero = []
    zero_blocks = []
    for block in blocks:
        if block.get_earliest_available() is not None:
            return None
        sym = block.symbolic_size
        if not isinstance(sym, (int, sympy.Integer)):
            return None
        nbytes = int(sym)
        if nbytes < 0:
            return None
        if nbytes == 0:
            zero_blocks.append(block)
        else:
            nonzero.append((block, nbytes, block.live_range.begin, block.live_range.end))

    if not nonzero:
        return 0, [(block, 0) for block in zero_blocks]

    # Canonical deterministic order: largest first, then longest live range, then earliest begin.
    nonzero.sort(key=lambda item: (-item[1], -(item[3] - item[2]), item[2]))
    nb = [item[1] for item in nonzero]
    beg = [item[2] for item in nonzero]
    end = [item[3] for item in nonzero]
    adj = _build_conflict_graph(beg, end)

    n = len(nonzero)
    greedy_offs = [-1] * n
    total = 0
    for i in range(n):
        nbytes = nb[i]
        occ = sorted((greedy_offs[j], greedy_offs[j] + nb[j]) for j in adj[i] if greedy_offs[j] >= 0)
        cand = 0
        for po, poe in occ:
            if cand + nbytes <= po:
                break
            if poe > cand:
                cand = _align_up(poe, align_bytes)
        greedy_offs[i] = cand
        if cand + nbytes > total:
            total = cand + nbytes
    total = _align_up(total, align_bytes)
    offs = greedy_offs

    do_compact = flat_pool_compact_enabled() if compact is None else compact
    if do_compact and n >= 4 and total >= compact_min_bytes:
        total, offs = _compact_flat_pool_offsets(
            nb, beg, end, adj, total, greedy_offs, align_bytes, budget_s=compact_budget_s,
        )

    placed = [(beg[i], end[i], offs[i], offs[i] + nb[i]) for i in range(n)]
    _verify_flat_pool_layout(placed, total, align_bytes)
    assignments = [(nonzero[i][0], offs[i]) for i in range(n)]
    assignments.extend((block, 0) for block in zero_blocks)
    return total, assignments


def _flat_allocate_groups(planner, fallback):
    """Optional flat 1D offset packer for combined memory pools (FLARE_FLAT_MEMORY_POOL=1)."""
    from torch._inductor import config
    from torch._inductor.codegen.memory_planning import AllocationPool

    if not flat_pool_enabled() or config.memory_pool != "combined" or not planner.buffer_groups:
        return fallback(planner)
    for group in planner.buffer_groups:
        group.make_allocation()
    by_device: dict = {}
    for group in planner.buffer_groups:
        if not group.allocation:
            raise AssertionError("group has no allocation")
        by_device.setdefault(group.allocation.device, []).append(group.allocation)
    for device, blocks in by_device.items():
        packed = _pack_flat_pool(blocks, align_bytes=256)
        if packed is None:
            for block in sorted(blocks, key=lambda x: (-x.size_hint, -len(x.live_range))):
                planner.pools.allocate(block)
            continue
        total, assignments = packed
        for block, _ in assignments:
            block.mark_allocated()
        pool = AllocationPool(device, _FlatAllocationRoot(total, assignments), can_expand=False)
        planner.pools.device_to_pools.setdefault(device, []).append(pool)
    planner.pools.finalize()


def replacements():
    from torch._inductor import memory
    from torch._inductor.codegen.memory_planning import MemoryPlanner
    from torch._inductor.output_code import CompiledFxGraph

    orig_allocate_groups = getattr(MemoryPlanner.allocate_groups, "_flare_orig", MemoryPlanner.allocate_groups)

    def allocate_groups(self):
        return _flat_allocate_groups(self, orig_allocate_groups)

    allocate_groups._flare_orig = orig_allocate_groups

    plan = _replace(MemoryPlanner.plan, ((
        "    self.allocate_groups()\n    self.mark_first_last_usage(lines)\n",
        "    self.allocate_groups()\n"
        "    V.graph._flare_pool_sizes = tuple(\n"
        "        (device.type, pool.root.get_symbolic_size())\n"
        "        for device, pools in self.pools.device_to_pools.items()\n"
        "        for pool in pools\n"
        "    )\n"
        "    self.mark_first_last_usage(lines)\n",
    ),), allow_applied=True)
    compiled_graph = _replace(CompiledFxGraph.__init__, ((
        "    self.metrics_deltas = metrics_deltas\n    self.counter_deltas = counter_deltas\n",
        "    self.metrics_deltas = metrics_deltas\n"
        "    self._flare_pool_sizes = getattr(graph, '_flare_pool_sizes', ())\n"
        "    self.counter_deltas = counter_deltas\n",
    ),), allow_applied=True)

    compute_live_ranges = _replace(MemoryPlanner.compute_live_ranges, (
        (
            "    for group in self.buffer_groups:\n",
            "    from torch._inductor.codegen.common import WorkspaceArg, WorkspaceZeroMode\n"
            "    for group in self.buffer_groups:\n",
        ),
        (
            "        if group.is_output:\n            group.update_usage(timestep)\n",
            "        if group.is_output or (\n"
            "            isinstance(group.node, WorkspaceArg)\n"
            "            and group.node.zero_mode == WorkspaceZeroMode.ZERO_PER_GRAPH\n"
            "        ):\n"
            "            group.update_usage(timestep)\n",
        ),
    ), allow_applied=True)
    assign_memory_planning_info = _replace(memory.assign_memory_planning_info_for_scheduler_nodes, (
        (
            "        for buffer in node.get_outputs():\n"
            "            for succ_node in buffer.mpi_buffer.succ_nodes:\n",
            "        for buffer in node.get_outputs():\n"
            "            if not config.reorder_for_peak_memory_debug and (\n"
            "                buffer.mpi_buffer.size_alloc == 0 and buffer.mpi_buffer.size_free == 0\n"
            "            ):\n"
            "                continue\n"
            "            for succ_node in buffer.mpi_buffer.succ_nodes:\n",
        ),
        (
            "    for freeable_buffer in name_to_freeable_input_buf.values():\n"
            "        for succ_node in freeable_buffer.mpi_buffer.succ_nodes:\n",
            "    for freeable_buffer in name_to_freeable_input_buf.values():\n"
            "        if not config.reorder_for_peak_memory_debug and (\n"
            "            freeable_buffer.mpi_buffer.size_alloc == 0\n"
            "            and freeable_buffer.mpi_buffer.size_free == 0\n"
            "        ):\n"
            "            continue\n"
            "        for succ_node in freeable_buffer.mpi_buffer.succ_nodes:\n",
        ),
    ), allow_applied=True)
    return [(MemoryPlanner, "plan", plan),
            (MemoryPlanner, "allocate_groups", allocate_groups),
            (CompiledFxGraph, "__init__", compiled_graph),
            (MemoryPlanner, "compute_live_ranges", compute_live_ranges),
            (memory, "assign_memory_planning_info_for_scheduler_nodes", assign_memory_planning_info)]
