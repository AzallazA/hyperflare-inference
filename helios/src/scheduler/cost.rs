/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Retained duration estimates; zero denotes an unmeasured graph cost.

use super::ScheduledStep;
use crate::{
    Result,
    execution::{ExecutionTiming, GraphDescriptor, GraphKind},
};

#[cfg(test)]
thread_local! {
    /// Cost-table lookups on this thread, for tests that bound planning work.
    pub(super) static ENTRY_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn observed_duration_ns(timing: ExecutionTiming) -> Option<u64> {
    let gpu = if timing.cold_graph_build {
        timing.gpu_ns.into_iter().flatten().filter(|ns| *ns > 0).min()
    } else {
        timing.gpu_ns.into_iter().flatten().max().filter(|ns| *ns > 0)
    };
    gpu.map(|ns| {
        if timing.queued || timing.cold_graph_build {
            ns
        } else {
            ns.max(timing.wall_ns)
        }
    })
}

/// Prefers the shortest positive measured duration, yielding `0` only when every
/// aggregated shape is unmeasured.
pub(super) fn min_measured_duration(current: Option<u64>, nanos: u64) -> Option<u64> {
    Some(match current {
        None | Some(0) => nanos,
        Some(old) if nanos == 0 => old,
        Some(old) => old.min(nanos),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Key {
    pub drafts: usize,
    pub kind: GraphKind,
    pub batch: usize,
    pub tokens: usize,
    pub prefill: usize,
    pub packed: usize,
}

impl Key {
    pub fn from_step(step: &ScheduledStep) -> Self {
        Self { drafts: step.draft_tokens, kind: step.kind, batch: step.batch_capacity, tokens: step.token_capacity,
            prefill: step.prefill_capacity(), packed: step.packed_token_capacity }
    }
}

pub(super) struct PackedRoundShape {
    pub batch: usize,
    pub drafts: usize,
    pub width: usize,
    pub tokens: usize,
    pub nanos: u64,
}

const PREFILL_FILL_STRATA: usize = 2;
const PREFILL_CTX_STRATA: usize = 4;
const PREFILL_STRATA: usize = PREFILL_FILL_STRATA * PREFILL_CTX_STRATA;
const PREFILL_CTX_SCALE: f64 = 4096.0;
const PREFILL_MAX_UPWARD_EXTRAPOLATION: f64 = 4.0;
/// Context-length boundary separating shallow (`<64K`) and deep (`>=64K`) speculative decode bins.
pub(super) const SPEC_DEEP_CONTEXT_THRESHOLD: u64 = 65_536;

pub(super) fn spec_context_bin_for_pos(max_pos: u64) -> usize {
    usize::from(max_pos >= SPEC_DEEP_CONTEXT_THRESHOLD)
}

fn spec_context_bin(step: &ScheduledStep) -> usize {
    let max_pos = step
        .lanes
        .iter()
        .map(|lane| lane.start_position)
        .max()
        .unwrap_or(0);
    spec_context_bin_for_pos(max_pos)
}

/// Enforces monotonic non-decreasing durations per `(kind, batch)` ordered by
/// `(tokens, packed, prefill, drafts)` via backward-min clamping across positive
/// (measured) entries satisfying the work dominance order (`a.tokens <= b.tokens &&
/// a.packed <= b.packed && a.prefill <= b.prefill`). Unmeasured (`0`) entries stay `0`.
#[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
fn enforce_monotonic_durations(items: &mut [(Key, u64)]) {
    let mut groups: std::collections::HashMap<(GraphKind, usize), Vec<usize>> =
        std::collections::HashMap::new();
    for (idx, (key, _)) in items.iter().enumerate() {
        groups.entry((key.kind, key.batch)).or_default().push(idx);
    }
    for mut group in groups.into_values() {
        group.sort_unstable_by_key(|&idx| {
            let k = items[idx].0;
            (k.tokens, k.packed, k.prefill, k.drafts)
        });
        for pos in (0..group.len()).rev() {
            let idx = group[pos];
            let (cur_key, cur_ns) = items[idx];
            if cur_ns == 0 {
                continue;
            }
            let mut upper = cur_ns;
            for &wider_idx in &group[(pos + 1)..] {
                let (wider_key, wider_ns) = items[wider_idx];
                if wider_ns == 0 {
                    continue;
                }
                if cur_key.tokens <= wider_key.tokens
                    && cur_key.packed <= wider_key.packed
                    && cur_key.prefill <= wider_key.prefill
                {
                    upper = upper.min(wider_ns);
                }
            }
            items[idx].1 = upper;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct FullChunkAffine {
    pub exact_constant_ns: Option<u64>,
    pub intercept_ns: f64,
    pub slope_per_pos_ns: f64,
}

fn clamp_nanos(value: f64) -> u64 {
    if !value.is_finite() || value <= 1.0 {
        1
    } else if value >= u64::MAX as f64 {
        u64::MAX
    } else {
        value.round() as u64
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PrefillPredictor {
    capacity: usize,
    constant_nanos: Option<u64>,
    theta: [f64; 3],
    pos_u_min: f64,
    pos_u_max: f64,
    t_at_umin: f64,
    pos_t_at_umax: f64,
    pos_h_at_umax: f64,
    has_zero_fill: bool,
    has_deep_context: bool,
}

impl PrefillPredictor {
    pub fn constant(capacity: usize, nanos: u64) -> Self {
        let nanos_f = nanos as f64;
        Self {
            capacity: capacity.max(1),
            constant_nanos: Some(nanos),
            theta: [nanos_f, 0.0, 0.0],
            pos_u_min: 1.0,
            pos_u_max: 1.0,
            t_at_umin: nanos_f,
            pos_t_at_umax: nanos_f,
            pos_h_at_umax: 0.0,
            has_zero_fill: false,
            has_deep_context: false,
        }
    }

    pub fn is_constant(&self) -> bool {
        self.constant_nanos.is_some()
    }

    #[cfg(test)]
    pub fn constant_ns(&self) -> Option<u64> {
        self.constant_nanos
    }

    pub fn has_positive_fill(&self) -> bool {
        self.pos_u_max > 0.0
    }

    pub fn has_deep_context(&self) -> bool {
        self.has_deep_context
    }

    pub fn context_slope_per_token(self) -> Option<f64> {
        (self.has_deep_context && self.theta[2] > 0.0 && self.theta[2].is_finite())
            .then_some(self.theta[2] / self.capacity.max(1) as f64)
    }

    pub fn with_borrowed_context_slope(mut self, theta2: f64) -> Self {
        if !self.has_deep_context && self.pos_u_max > 0.0 && theta2 > 0.0 && theta2.is_finite() {
            if self.pos_h_at_umax > 0.0 && self.pos_h_at_umax.is_finite() {
                // Anchor the borrowed slope at the observed (pos_u_max, pos_h_at_umax) point so a
                // capacity only ever seen as a deep-context tail chunk keeps its measured
                // runtime at pos_h_at_umax and scales upward at deeper contexts rather than
                // staying flat forever and hijacking larger prefill capacities.
                let shift = theta2 * self.pos_h_at_umax;
                let base_at_umax = self.theta[0] + self.theta[1] * self.pos_u_max;
                let floor = 0.25 * base_at_umax;
                self.theta[0] = (self.theta[0] - shift)
                    .max(floor - self.theta[1] * self.pos_u_max)
                    .max(0.0);
                self.pos_t_at_umax = (self.pos_t_at_umax - shift).max(0.25 * self.pos_t_at_umax);
            }
            self.theta[2] = theta2;
            self.constant_nanos = None;
        }
        self
    }

    fn upward_extrapolation_floor(&self, u: f64) -> f64 {
        if self.pos_u_max > 0.0
            && (self.pos_u_max - self.pos_u_min) < 0.15
            && u > self.pos_u_max
        {
            self.pos_t_at_umax * (u / self.pos_u_max).min(PREFILL_MAX_UPWARD_EXTRAPOLATION)
        } else {
            0.0
        }
    }

    /// Affine representation of full-chunk (`work == capacity`) duration as a function of
    /// `start_position`: `intercept_ns + slope_per_pos_ns * start_position`.
    pub fn full_chunk_affine(&self) -> FullChunkAffine {
        if let Some(nanos) = self.constant_nanos {
            return FullChunkAffine {
                exact_constant_ns: Some(nanos),
                intercept_ns: nanos as f64,
                slope_per_pos_ns: 0.0,
            };
        }
        if self.pos_u_max <= 0.0 {
            return FullChunkAffine {
                exact_constant_ns: Some(0),
                intercept_ns: 0.0,
                slope_per_pos_ns: 0.0,
            };
        }
        let intercept = (self.theta[0] + self.theta[1]).max(self.upward_extrapolation_floor(1.0));
        let slope = self.theta[2] / PREFILL_CTX_SCALE;
        if slope == 0.0 {
            let nanos = self.predict(self.capacity, 0);
            FullChunkAffine {
                exact_constant_ns: Some(nanos),
                intercept_ns: nanos as f64,
                slope_per_pos_ns: 0.0,
            }
        } else {
            FullChunkAffine {
                exact_constant_ns: None,
                intercept_ns: intercept,
                slope_per_pos_ns: slope,
            }
        }
    }

    pub fn predict(&self, work: usize, start_position: u64) -> u64 {
        if let Some(nanos) = self.constant_nanos {
            return nanos;
        }
        if work == 0 {
            // Only trust NNLS intercept `theta[0]` when an actual zero-fill sample anchors it;
            // barely sub-linear positive-fill pairs can otherwise fit a tiny positive intercept
            // and collapse decode-only pricing toward 1 ns.
            let base = if self.has_zero_fill && self.theta[0] > 0.0 && self.theta[0].is_finite() {
                self.theta[0]
            } else {
                self.t_at_umin
            };
            return clamp_nanos(base);
        }
        if self.pos_u_max <= 0.0 {
            // Only zero-fill (decode-only) samples have been observed; positive-fill duration
            // remains unmeasured (0 ns) until a positive-fill step executes.
            return 0;
        }
        let cap = self.capacity.max(1);
        let u = work.clamp(1, cap) as f64 / cap as f64;
        let h = u * (start_position as f64 / PREFILL_CTX_SCALE);
        // Bounded constant-throughput upward guard when only a narrow positive-fill regime has
        // been observed (`pos_u_max - pos_u_min < 0.15`), preventing partial fills from discounting
        // full-chunk cost while avoiding uncapped post-TTL lockout on large capacities.
        let base = (self.theta[0] + self.theta[1] * u).max(self.upward_extrapolation_floor(u));
        clamp_nanos(base + self.theta[2] * h)
    }
}

#[derive(Clone, Copy)]
struct Ring9<T> {
    samples: [T; 9],
    len: usize,
    next: usize,
}

impl<T: Copy + Default> Default for Ring9<T> {
    fn default() -> Self {
        Self {
            samples: [T::default(); 9],
            len: 0,
            next: 0,
        }
    }
}

impl<T: Copy + Default> Ring9<T> {
    fn push(&mut self, value: T) {
        self.samples[self.next] = value;
        self.next = (self.next + 1) % self.samples.len();
        self.len = (self.len + 1).min(self.samples.len());
    }

    fn reset(&mut self) {
        *self = Self::default();
    }

    fn sorted_by(&self, mut cmp: impl FnMut(&T, &T) -> std::cmp::Ordering) -> ([T; 9], usize) {
        let mut ordered = self.samples;
        ordered[..self.len].sort_unstable_by(&mut cmp);
        (ordered, self.len)
    }
}

#[derive(Clone, Copy, Default)]
struct PrefillSample {
    nanos: u64,
    u: f64,
    h: f64,
}

#[derive(Clone, Copy, Default)]
struct PrefillBucket {
    ring: Ring9<PrefillSample>,
}

impl PrefillBucket {
    fn observe(&mut self, sample: PrefillSample) {
        self.ring.push(sample);
    }

    fn median(&self) -> Option<(f64, f64, f64)> {
        let (ordered, len) = self.ring.sorted_by(|a, b| {
            a.nanos
                .cmp(&b.nanos)
                .then_with(|| a.u.total_cmp(&b.u))
                .then_with(|| a.h.total_cmp(&b.h))
        });
        if len == 0 {
            return None;
        }
        let mid = len / 2;
        if len % 2 == 0 {
            let lo = ordered[mid - 1];
            let hi = ordered[mid];
            let nanos = ((u128::from(lo.nanos) + u128::from(hi.nanos) + 1) / 2) as f64;
            Some((nanos, 0.5 * (lo.u + hi.u), 0.5 * (lo.h + hi.h)))
        } else {
            let s = ordered[mid];
            Some((s.nanos as f64, s.u, s.h))
        }
    }
}

#[derive(Clone)]
struct PrefillCostModel {
    capacity: usize,
    zero_fill: PrefillBucket,
    strata: [PrefillBucket; PREFILL_STRATA],
    predictor: Option<PrefillPredictor>,
}

impl PrefillCostModel {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            zero_fill: PrefillBucket::default(),
            strata: [PrefillBucket::default(); PREFILL_STRATA],
            predictor: None,
        }
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn reset_with_full(&mut self, nanos: u64) {
        self.zero_fill = PrefillBucket::default();
        self.strata = [PrefillBucket::default(); PREFILL_STRATA];
        if nanos == 0 {
            self.predictor = None;
            return;
        }
        self.strata[PREFILL_CTX_STRATA].observe(PrefillSample { nanos, u: 1.0, h: 0.0 });
        self.predictor = Some(PrefillPredictor::constant(self.capacity, nanos));
    }

    /// Records a prefill or mixed-graph replay sample and returns the fitted full-fill,
    /// zero-context prediction (`predict(capacity, 0)`), which `Estimate::nanos` and
    /// telemetry (`SubmittedTiming.retained_ns`) retain as the graph's baseline duration.
    fn observe(&mut self, nanos: u64, work: usize, start_position: u64, fresh: bool) -> u64 {
        if !fresh {
            self.zero_fill = PrefillBucket::default();
            self.strata = [PrefillBucket::default(); PREFILL_STRATA];
        }
        if work == 0 {
            self.zero_fill
                .observe(PrefillSample { nanos, u: 0.0, h: 0.0 });
        } else {
            let cap = self.capacity.max(1);
            let u = work.clamp(1, cap) as f64 / cap as f64;
            let h = u * (start_position as f64 / PREFILL_CTX_SCALE);
            let fill_bin = usize::from(u > 0.5);
            let ctx_bin = if start_position < 4096 {
                0
            } else if start_position < 32768 {
                1
            } else if start_position < 131_072 {
                2
            } else {
                3
            };
            self.strata[fill_bin * PREFILL_CTX_STRATA + ctx_bin]
                .observe(PrefillSample { nanos, u, h });
        }
        let predictor = self.fit();
        self.predictor = Some(predictor);
        if predictor.has_positive_fill() {
            predictor.predict(self.capacity, 0)
        } else {
            predictor.predict(0, 0)
        }
    }

    fn fit(&self) -> PrefillPredictor {
        let mut pts = [(0.0f64, 0.0f64, 0.0f64); PREFILL_STRATA + 1];
        let mut n = 0usize;
        let mut u_min = f64::INFINITY;
        let mut t_at_umin = 0.0f64;
        let mut h_at_umin = f64::INFINITY;
        let mut pos_u_min = f64::INFINITY;
        let mut pos_u_max = 0.0f64;
        let mut pos_t_at_umax = 0.0f64;
        let mut pos_h_at_umax = f64::INFINITY;
        let mut has_zero_fill = false;
        let mut ctx_strata_mask = 0u8;
        let mut record_point = |t: f64, u: f64, h: f64| {
            pts[n] = (t, u, h);
            n += 1;
            if u < u_min - 1e-12 || ((u - u_min).abs() <= 1e-12 && h < h_at_umin) {
                u_min = u;
                t_at_umin = t;
                h_at_umin = h;
            }
            if u > 0.0 {
                if u < pos_u_min - 1e-12 {
                    pos_u_min = u;
                }
                if u > pos_u_max + 1e-12
                    || ((u - pos_u_max).abs() <= 1e-12 && h < pos_h_at_umax)
                {
                    pos_u_max = u;
                    pos_t_at_umax = t;
                    pos_h_at_umax = h;
                }
            }
        };
        if let Some((t, u, h)) = self.zero_fill.median()
            && t > 0.0
            && t.is_finite()
        {
            has_zero_fill = true;
            record_point(t, u, h);
        }
        for (stratum_idx, bucket) in self.strata.iter().enumerate() {
            let Some((t, u, h)) = bucket.median() else {
                continue;
            };
            if t <= 0.0 || !t.is_finite() {
                continue;
            }
            ctx_strata_mask |= 1u8 << (stratum_idx % PREFILL_CTX_STRATA);
            record_point(t, u, h);
        }
        // Identifying an entry's own context slope requires observations in at least two
        // distinct context strata; a single deep tail observation cannot identify theta[2]
        // and must remain eligible to borrow the context slope from a larger capacity.
        let has_deep_context = ctx_strata_mask.count_ones() >= 2;
        if n == 0 {
            return PrefillPredictor::constant(self.capacity, 1);
        }
        let pts = &pts[..n];
        // Normal equations for relative-error weighted NNLS:
        // minimize sum_s ((theta_0 + theta_1*u_s + theta_2*h_s - t_s) / t_s)^2, theta >= 0.
        let mut ata = [[0.0f64; 3]; 3];
        let mut atb = [0.0f64; 3];
        for &(t, u, h) in pts {
            let inv = 1.0 / t;
            let row = [inv, u * inv, h * inv];
            for i in 0..3 {
                atb[i] += row[i];
                for j in 0..3 {
                    ata[i][j] += row[i] * row[j];
                }
            }
        }
        let mut best_theta = [if pos_u_max > 0.0 { pos_t_at_umax } else { t_at_umin }, 0.0, 0.0];
        let mut best_sse = f64::INFINITY;
        let mut best_params = usize::MAX;
        for mask in 1u8..8u8 {
            let mut idx = [0usize; 3];
            let mut k = 0usize;
            for j in 0..3 {
                if mask & (1 << j) != 0 {
                    idx[k] = j;
                    k += 1;
                }
            }
            let Some(sol) = solve_small_spd(&ata, &atb, &idx[..k]) else {
                continue;
            };
            if sol[..k].iter().any(|&v| !v.is_finite() || v < -1e-9) {
                continue;
            }
            let mut theta = [0.0f64; 3];
            for pos in 0..k {
                theta[idx[pos]] = sol[pos].max(0.0);
            }
            let sse: f64 = pts
                .iter()
                .map(|&(t, u, h)| {
                    let err = (theta[0] + theta[1] * u + theta[2] * h - t) / t;
                    err * err
                })
                .sum();
            let better = sse + 1e-12 < best_sse
                || ((sse - best_sse).abs() <= 1e-12 && k < best_params);
            if better {
                best_sse = sse;
                best_theta = theta;
                best_params = k;
            }
        }
        let constant_nanos = (best_theta[1] == 0.0
            && best_theta[2] == 0.0
            && pos_u_max > 0.0
            && (pos_u_max >= 1.0 - 1e-9 || (pos_u_max - pos_u_min) >= 0.15))
            .then_some(clamp_nanos(best_theta[0]));
        PrefillPredictor {
            capacity: self.capacity,
            constant_nanos,
            theta: best_theta,
            pos_u_min: if pos_u_max > 0.0 { pos_u_min } else { 0.0 },
            pos_u_max,
            t_at_umin,
            pos_t_at_umax,
            pos_h_at_umax: if pos_h_at_umax.is_finite() { pos_h_at_umax } else { 0.0 },
            has_zero_fill,
            has_deep_context,
        }
    }
}

fn solve_small_spd(a: &[[f64; 3]; 3], b: &[f64; 3], idx: &[usize]) -> Option<[f64; 3]> {
    let mut out = [0.0f64; 3];
    match idx.len() {
        1 => {
            let i = idx[0];
            if a[i][i] <= 1e-30 {
                return None;
            }
            out[0] = b[i] / a[i][i];
            Some(out)
        }
        2 => {
            let (i, j) = (idx[0], idx[1]);
            let (a00, a01, a11) = (a[i][i], a[i][j], a[j][j]);
            let det = a00 * a11 - a01 * a01;
            if det <= 1e-18 * (a00 * a11).max(1e-30) {
                return None;
            }
            out[0] = (b[i] * a11 - b[j] * a01) / det;
            out[1] = (a00 * b[j] - a01 * b[i]) / det;
            Some(out)
        }
        3 => {
            let mut m = [[0.0f64; 4]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] = a[idx[r]][idx[c]];
                }
                m[r][3] = b[idx[r]];
            }
            let scale = (m[0][0] * m[1][1] * m[2][2]).max(1e-30);
            let mut det = 1.0;
            for col in 0..3 {
                let mut pivot = col;
                for r in (col + 1)..3 {
                    if m[r][col].abs() > m[pivot][col].abs() {
                        pivot = r;
                    }
                }
                if pivot != col {
                    m.swap(col, pivot);
                }
                let diag = m[col][col];
                if diag.abs() <= 1e-30 {
                    return None;
                }
                det *= diag.abs();
                for r in (col + 1)..3 {
                    let factor = m[r][col] / diag;
                    for c in col..4 {
                        m[r][c] -= factor * m[col][c];
                    }
                }
            }
            if det <= 1e-18 * scale {
                return None;
            }
            for r in (0..3).rev() {
                let mut rhs = m[r][3];
                for c in (r + 1)..3 {
                    rhs -= m[r][c] * out[c];
                }
                out[r] = rhs / m[r][r];
            }
            Some(out)
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ObservationState {
    /// No valid observation in the current freshness epoch.
    #[default]
    Unmeasured,
    /// One observation in the current freshness epoch; eligible for early staleness if a
    /// confirmed warm sibling in the same batch is substantially faster.
    SingleSample,
    /// Single-sample observation marked stale after a warm sibling contradicted it,
    /// keeping its measured cost for ranking until funded refresh re-measures it.
    StaleSingleSample,
    /// Confirmed by repeated fresh observations, a completed recheck, or test setup.
    Confirmed,
}

struct Estimate {
    nanos: u64,
    replays: ReplayTimes,
    /// Two-bin context stratification for `GraphKind::Speculative`:
    /// index `0` = shallow context (`<64K` tokens), index `1` = deep context (`>=64K` tokens).
    spec_bins: [ReplayTimes; 2],
    spec_bin_nanos: [u64; 2],
    spec_bin_observed_at_ns: [u64; 2],
    spec_bin_state: [ObservationState; 2],
    last_spec_bin: usize,
    prefill: Option<PrefillCostModel>,
    observed_at_ns: u64,
    last_attempt_ns: u64,
    state: ObservationState,
    // A restored timing is a prior, not a live observation.
    seeded: bool,
}

#[derive(Default)]
struct ReplayTimes {
    ring: Ring9<u64>,
}

impl ReplayTimes {
    fn observe(&mut self, sample: u64, fresh: bool) -> u64 {
        if !fresh {
            self.ring.reset();
        }
        self.ring.push(sample);
        let (ordered, len) = self.ring.sorted_by(u64::cmp);
        let middle = len / 2;
        if len % 2 == 0 {
            ((u128::from(ordered[middle - 1]) + u128::from(ordered[middle]) + 1) / 2) as u64
        } else {
            ordered[middle]
        }
    }
}

impl Estimate {
    fn fresh(&self, now_ns: u64, ttl_ns: u64) -> bool {
        self.nanos != 0
            && !self.seeded
            && self.state != ObservationState::StaleSingleSample
            && now_ns.saturating_sub(self.observed_at_ns) < ttl_ns
    }

    fn spec_bin_fresh(&self, bin: usize, now_ns: u64, ttl_ns: u64) -> bool {
        self.spec_bin_nanos[bin] != 0
            && self.spec_bin_state[bin] != ObservationState::StaleSingleSample
            && now_ns.saturating_sub(self.spec_bin_observed_at_ns[bin]) < ttl_ns
    }

    fn spec_nanos_for_bin(&self, bin: usize) -> u64 {
        let b = bin.min(1);
        if self.spec_bin_nanos[b] > 0 {
            self.spec_bin_nanos[b]
        } else {
            self.nanos
        }
    }
}

fn kind_index(kind: GraphKind) -> usize {
    match kind {
        GraphKind::Init => 0,
        GraphKind::Restore => 1,
        GraphKind::Snapshot => 2,
        GraphKind::Prefill => 3,
        GraphKind::TerminalPrefill => 4,
        GraphKind::ScoredPrefill => 5,
        GraphKind::Decode => 6,
        GraphKind::Speculative => 7,
        GraphKind::Mixed => 8,
        GraphKind::Resume => 9,
        GraphKind::Vision => 10,
    }
}

fn prefill_kind_slot(kind: GraphKind) -> Option<usize> {
    match kind {
        GraphKind::Prefill => Some(0),
        GraphKind::TerminalPrefill => Some(1),
        GraphKind::ScoredPrefill => Some(2),
        _ => None,
    }
}

/// Maximum consecutive active-age cold-seed completions without a usable GPU
/// timing sample before cold discovery falls back to natural fit (after
/// yielding once more to any eligible age-priced service lane).
const MAX_COLD_SEED_MISSES: u8 = 2;

#[derive(Clone, Copy, Default)]
struct ColdSeedState {
    backed_off: bool,
    consecutive_misses: u8,
}

impl ColdSeedState {
    fn arm(&mut self) {
        self.backed_off = true;
        self.consecutive_misses = self.consecutive_misses.saturating_add(1);
    }

    fn reset(&mut self) {
        self.backed_off = false;
        self.consecutive_misses = 0;
    }

    fn exhausted(self) -> bool {
        self.consecutive_misses >= MAX_COLD_SEED_MISSES
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct PrefillDiscoveryAvailability {
    pub has_measured_decode: bool,
    pub has_measured_ordinary_prefill: bool,
    pub has_measured_scored_prefill: bool,
    pub ordinary_cold_seed_backed_off: bool,
    pub scored_cold_seed_backed_off: bool,
    pub ordinary_cold_seed_exhausted: bool,
    pub scored_cold_seed_exhausted: bool,
    pub yield_backed_off_cold_seed: bool,
}

impl PrefillDiscoveryAvailability {
    pub fn has_measured_prefill_peer(self, kind: GraphKind) -> bool {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => self.has_measured_ordinary_prefill,
            GraphKind::ScoredPrefill => self.has_measured_scored_prefill,
            _ => false,
        }
    }

    pub fn cold_seed_backed_off(self, kind: GraphKind) -> bool {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => self.ordinary_cold_seed_backed_off,
            GraphKind::ScoredPrefill => self.scored_cold_seed_backed_off,
            _ => false,
        }
    }

    pub fn cold_seed_exhausted(self, kind: GraphKind) -> bool {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => self.ordinary_cold_seed_exhausted,
            GraphKind::ScoredPrefill => self.scored_cold_seed_exhausted,
            _ => false,
        }
    }
}

#[derive(Default)]
pub(super) struct ActionCosts {
    entries: Vec<(Key, Estimate)>,
    index: std::collections::HashMap<Key, usize>,
    batches: [Vec<usize>; 11],
    packed_round_durations: [Vec<Vec<Option<u64>>>; 2],
    /// Per prefill kind, measured `(capacity, theta_2 / capacity, observed_at_ns)` peers
    /// sorted descending by `capacity` so unmeasured-at-deep-context smaller capacities can
    /// borrow KV-attention scaling from strictly larger fresh peers without extra lookups.
    prefill_context_slopes: [Vec<(usize, f64, u64)>; 3],
    /// Measured `(batch, width, prefill_capacity, theta_2 / prefill_capacity, observed_at_ns)`
    /// peers for `GraphKind::Mixed`, sorted descending by `prefill_capacity`.
    mixed_context_slopes: Vec<(usize, usize, usize, f64, u64)>,
    measured_decode_count: usize,
    measured_ordinary_prefill_count: usize,
    measured_scored_prefill_count: usize,
    ordinary_cold_seed: ColdSeedState,
    scored_cold_seed: ColdSeedState,
    now_ns: u64,
    ttl_ns: u64,
    /// Monotonic counter incremented on every measured observation update (EMA, prefill, bin-0/1)
    /// so idle cost-cache flushes persist refinements even when measured entry count is unchanged.
    revision: u64,
}

impl ActionCosts {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn cost_revision(&self) -> u64 {
        self.revision
    }

    #[cfg(test)]
    pub fn set_measured(&mut self, step: &ScheduledStep, nanos: u64) {
        let key = Key {
            drafts: step.draft_tokens,
            kind: step.kind,
            batch: step.batch_capacity,
            tokens: step.token_capacity,
            prefill: step.prefill_capacity(),
            packed: step.packed_token_capacity,
        };
        let was_measured = {
            let estimate = &mut self.entries[self.index[&key]].1;
            let was = estimate.nanos > 0;
            estimate.nanos = nanos;
            estimate.replays.observe(nanos, false);
            if key.kind == GraphKind::Speculative {
                estimate.spec_bins[0].observe(nanos, false);
                estimate.spec_bin_nanos[0] = nanos;
                estimate.spec_bin_observed_at_ns[0] = self.now_ns;
                estimate.spec_bin_state[0] = ObservationState::Confirmed;
                estimate.last_spec_bin = 0;
            }
            if let Some(model) = estimate.prefill.as_mut() {
                model.reset_with_full(nanos);
            }
            estimate.observed_at_ns = self.now_ns;
            estimate.state = ObservationState::Confirmed;
            estimate.seeded = false;
            was
        };
        let is_measured = nanos > 0;
        self.update_measured_counts(key, was_measured, is_measured);
        if is_measured {
            self.reset_cold_seed_for(key);
        }
        self.refresh_packed_durations();
        if (key.kind.is_prefill() && key.batch == 1) || key.kind == GraphKind::Mixed {
            self.refresh_prefill_context_slopes();
        }
    }

    pub fn prepared(graphs: &[GraphDescriptor], token_capacity: usize) -> Result<Self> {
        let mut entries = Vec::with_capacity(graphs.len());
        let mut index = std::collections::HashMap::with_capacity(graphs.len());
        for graph in graphs {
            let key = Key {
                drafts: graph.draft_tokens,
                kind: graph.kind,
                batch: graph.batch_capacity,
                tokens: graph.token_capacity,
                prefill: graph.prefill_capacity,
                packed: graph.packed_token_capacity,
            };
            if index.insert(key, entries.len()).is_some() {
                return Err("prepared graphs require unique shapes".into());
            }
            entries.push((
                key,
                Estimate {
                    nanos: 0,
                    replays: ReplayTimes::default(),
                    spec_bins: [ReplayTimes::default(), ReplayTimes::default()],
                    spec_bin_nanos: [0, 0],
                    spec_bin_observed_at_ns: [0, 0],
                    spec_bin_state: [ObservationState::Unmeasured; 2],
                    last_spec_bin: 0,
                    prefill: if key.kind.is_prefill() && key.batch == 1 {
                        Some(PrefillCostModel::new(key.tokens))
                    } else if key.kind == GraphKind::Mixed && key.prefill > 0 {
                        Some(PrefillCostModel::new(key.prefill))
                    } else {
                        None
                    },
                    observed_at_ns: 0,
                    last_attempt_ns: 0,
                    state: ObservationState::Unmeasured,
                    seeded: false,
                },
            ));
        }
        let index = entries.iter().enumerate().map(|(index, (key, _))| (*key, index)).collect();
        let mut batches: [Vec<usize>; 11] = Default::default();
        for (key, _) in &entries {
            batches[kind_index(key.kind)].push(key.batch);
        }
        for list in &mut batches {
            list.sort_unstable();
            list.dedup();
        }
        let mut costs = Self { entries, index, batches,
            packed_round_durations: std::array::from_fn(|_| {
                (0..=super::REQUEST_LANES)
                    .map(|_| vec![None; token_capacity + 1])
                    .collect()
            }),
            ttl_ns: super::PolicyConfig::default().estimate_ttl_ns, ..Default::default() };
        costs.refresh_packed_durations();
        Ok(costs)
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn persistent_key(key: Key) -> String {
        format!(
            "{:?}:{}:{}:{}:{}:{}",
            key.kind, key.batch, key.drafts, key.tokens, key.prefill, key.packed
        )
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn persistent_duration(&self, key: Key, estimate: &Estimate) -> u64 {
        if estimate.nanos == 0 {
            return 0;
        }
        if key.kind == GraphKind::Speculative {
            // Persist the shallow-context (<64K) baseline when observed so deep (>=64K)
            // decode samples cannot invert smaller shallow buckets in the cost cache.
            if estimate.spec_bin_nanos[0] > 0 {
                return estimate.spec_bin_nanos[0];
            }
            return estimate.nanos;
        }
        if key.kind.is_prefill() && key.batch == 1 {
            if let Some(mut predictor) = estimate.prefill.as_ref().and_then(|model| model.predictor)
                && !predictor.has_deep_context()
                && let Some(theta2) =
                    self.borrowed_prefill_context_slope_for_persistence(key.kind, key.tokens)
            {
                predictor = predictor.with_borrowed_context_slope(theta2);
                return predictor.predict(key.tokens, 0);
            }
        } else if key.kind == GraphKind::Mixed && key.prefill > 0 {
            if let Some(mut predictor) = estimate.prefill.as_ref().and_then(|model| model.predictor)
                && !predictor.has_deep_context()
                && let Some(theta2) = self.borrowed_mixed_context_slope_for_persistence(
                    key.batch,
                    key.tokens,
                    key.prefill,
                )
            {
                predictor = predictor.with_borrowed_context_slope(theta2);
                return predictor.predict(key.prefill, 0);
            }
        }
        estimate.nanos
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    pub(super) fn retained_durations(&self) -> Vec<(String, u64)> {
        let mut smoothed: Vec<(Key, u64)> = self
            .entries
            .iter()
            .map(|(key, estimate)| (*key, self.persistent_duration(*key, estimate)))
            .collect();
        enforce_monotonic_durations(&mut smoothed);
        let mut records: Vec<_> = smoothed
            .into_iter()
            .map(|(key, nanos)| (Self::persistent_key(key), nanos))
            .collect();
        records.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        records
    }

    /// Load only a complete, matching physical catalog. Zero remains unknown;
    /// nonzero priors rank normally (after monotonic backward-min smoothing)
    /// but remain stale until replaced by fresh live execution.
    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    pub(super) fn restore_durations(&mut self, records: &[(String, u64)]) -> Result<usize> {
        let expected = self.retained_durations();
        if records.len() != expected.len()
            || records
                .iter()
                .zip(&expected)
                .any(|(a, b)| a.0 != b.0 || a.1 > 600_000_000_000 || b.1 != 0)
        {
            return Err("scheduler cost cache does not match the unmeasured graph catalog".into());
        }
        let by_key: std::collections::HashMap<_, _> = records
            .iter()
            .map(|(key, nanos)| (key.as_str(), *nanos))
            .collect();
        let mut smoothed: Vec<(Key, u64)> = self
            .entries
            .iter()
            .map(|(key, _)| (*key, by_key[Self::persistent_key(*key).as_str()]))
            .collect();
        enforce_monotonic_durations(&mut smoothed);
        let mut restored = 0;
        let mut restored_keys = Vec::new();
        for ((key, estimate), (_, nanos)) in self.entries.iter_mut().zip(smoothed) {
            if nanos != 0 {
                let was = estimate.nanos > 0;
                estimate.nanos = nanos;
                if let Some(model) = estimate.prefill.as_mut() {
                    model.reset_with_full(nanos);
                }
                estimate.seeded = true;
                restored += 1;
                if !was {
                    restored_keys.push(*key);
                }
            }
        }
        for key in restored_keys {
            self.update_measured_counts(key, false, true);
            self.reset_cold_seed_for(key);
        }
        self.refresh_packed_durations();
        self.refresh_prefill_context_slopes();
        Ok(restored)
    }

    pub fn batches(&self, kind: GraphKind) -> &[usize] {
        &self.batches[kind_index(kind)]
    }

    pub fn advance_to(&mut self, now_ns: u64, ttl_ns: u64) {
        self.now_ns = now_ns;
        self.ttl_ns = ttl_ns;
    }

    pub fn duration(&self, kind: GraphKind, batch: usize, tokens: usize) -> Option<u64> {
        self.shape_duration(kind, batch, tokens, 0)
    }

    pub fn packed_prefill_duration(
        &self,
        kind: GraphKind,
        batch: usize,
        width: usize,
        packed: usize,
    ) -> Option<u64> {
        self.duration_key(Key {
            drafts: 0,
            kind,
            batch,
            tokens: width,
            prefill: 0,
            packed,
        })
    }

    pub fn prefill_duration(
        &self,
        kind: GraphKind,
        capacity: usize,
        work: usize,
        start_position: u64,
    ) -> Option<u64> {
        self.prefill_entry(kind, capacity)
            .map(|predictor| predictor.map_or(0, |p| p.predict(work, start_position)))
    }

    pub fn prefill_entry(
        &self,
        kind: GraphKind,
        capacity: usize,
    ) -> Option<Option<PrefillPredictor>> {
        let key = Key {
            drafts: 0,
            kind,
            batch: 1,
            tokens: capacity,
            prefill: 0,
            packed: 0,
        };
        let estimate = self.entry(key)?;
        if estimate.nanos == 0 {
            return Some(None);
        }
        let mut predictor = estimate
            .prefill
            .as_ref()
            .and_then(|model| model.predictor)
            .unwrap_or_else(|| PrefillPredictor::constant(capacity, estimate.nanos));
        if !predictor.has_deep_context()
            && let Some(theta2) = self.borrowed_prefill_context_slope(kind, capacity)
        {
            predictor = predictor.with_borrowed_context_slope(theta2);
        }
        Some(Some(predictor))
    }

    pub fn prefill_predictor(&self, kind: GraphKind, capacity: usize) -> Option<PrefillPredictor> {
        self.prefill_entry(kind, capacity).flatten()
    }

    pub fn mixed_entry(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
    ) -> Option<Option<PrefillPredictor>> {
        let key = Key {
            drafts: 0,
            kind: GraphKind::Mixed,
            batch,
            tokens: width,
            prefill,
            packed: 0,
        };
        let estimate = self.entry(key)?;
        if estimate.nanos == 0 {
            return Some(None);
        }
        let mut predictor = estimate
            .prefill
            .as_ref()
            .and_then(|model| model.predictor)
            .unwrap_or_else(|| PrefillPredictor::constant(prefill.max(1), estimate.nanos));
        if !predictor.has_deep_context()
            && let Some(theta2) = self.borrowed_mixed_context_slope(batch, width, prefill)
        {
            predictor = predictor.with_borrowed_context_slope(theta2);
        }
        Some(Some(predictor))
    }

    pub fn mixed_duration(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
        work: usize,
        start_position: u64,
    ) -> Option<u64> {
        self.mixed_entry(batch, width, prefill)
            .map(|predictor| predictor.map_or(0, |p| p.predict(work, start_position)))
    }

    fn update_measured_counts(&mut self, key: Key, was_measured: bool, is_measured: bool) {
        if was_measured == is_measured {
            return;
        }
        let counter = match key.kind {
            GraphKind::Decode | GraphKind::Speculative => &mut self.measured_decode_count,
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                &mut self.measured_ordinary_prefill_count
            }
            GraphKind::ScoredPrefill if key.batch == 1 => &mut self.measured_scored_prefill_count,
            _ => return,
        };
        if is_measured {
            *counter += 1;
        } else {
            *counter = counter.saturating_sub(1);
        }
    }

    fn reset_cold_seed_for(&mut self, key: Key) {
        match key.kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                self.ordinary_cold_seed.reset();
            }
            GraphKind::ScoredPrefill if key.batch == 1 => {
                self.scored_cold_seed.reset();
            }
            _ => {}
        }
    }

    /// Return decode and per-family pure-prefill measurement availability in
    /// O(1) time from incrementally maintained counts.
    pub fn prefill_discovery_availability(&self) -> PrefillDiscoveryAvailability {
        PrefillDiscoveryAvailability {
            has_measured_decode: self.measured_decode_count > 0,
            has_measured_ordinary_prefill: self.measured_ordinary_prefill_count > 0,
            has_measured_scored_prefill: self.measured_scored_prefill_count > 0,
            ordinary_cold_seed_backed_off: self.ordinary_cold_seed.backed_off,
            scored_cold_seed_backed_off: self.scored_cold_seed.backed_off,
            ordinary_cold_seed_exhausted: self.ordinary_cold_seed.exhausted(),
            scored_cold_seed_exhausted: self.scored_cold_seed.exhausted(),
            yield_backed_off_cold_seed: false,
        }
    }

    /// Arm cold-seed backoff for the family of `kind` after an active-age cold-seed
    /// prefill completes without producing a positive GPU timing sample.
    pub fn arm_cold_seed_backoff(&mut self, kind: GraphKind) {
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                self.ordinary_cold_seed.arm();
            }
            GraphKind::ScoredPrefill => {
                self.scored_cold_seed.arm();
            }
            _ => {}
        }
    }

    /// Clear any pending cold-seed backoff after a waiting age-priced lane
    /// (decode, speculative, resume, mixed with decode/speculative/resume, or
    /// terminal cleanup) completes. Preserves `consecutive_misses` until a
    /// positive prefill sample arrives so persistently missing timings escalate.
    pub fn clear_cold_seed_backoff(&mut self) {
        self.ordinary_cold_seed.backed_off = false;
        self.scored_cold_seed.backed_off = false;
    }

    /// Whether any full forward-pass decode graph (`Decode` or `Speculative`,
    /// excluding LM-head-only `Resume`) has a positive measured duration.
    #[cfg(test)]
    pub fn has_measured_decode(&self) -> bool {
        self.prefill_discovery_availability().has_measured_decode
    }

    /// Whether any pure-prefill peer of `kind` (`Prefill` / `TerminalPrefill`
    /// share siblings; `ScoredPrefill` is isolated) has a positive measured duration.
    pub fn has_measured_prefill_peer(&self, kind: GraphKind) -> bool {
        self.prefill_discovery_availability().has_measured_prefill_peer(kind)
    }

    /// Positive duration estimate for an unmeasured solo pure-prefill capacity
    /// derived strictly from already-measured GPU durations: first a measured
    /// sibling (`Prefill` <-> `TerminalPrefill`) at the same capacity, else
    /// linear interpolation between the nearest measured smaller peer (or the
    /// fastest measured decode step as a forward-pass floor) and the nearest
    /// measured strictly larger peer, else upward secant extrapolation from two
    /// smaller measured anchors (the two largest smaller peers, or the decode
    /// floor and the largest smaller peer) whenever the larger anchor is
    /// strictly slower. Returns `None` when no valid measured match, bracket,
    /// or upward secant exists.
    pub fn interpolated_prefill_duration(
        &self,
        kind: GraphKind,
        capacity: usize,
        work: usize,
        start_position: u64,
    ) -> Option<u64> {
        let sibling = match kind {
            GraphKind::Prefill => Some(GraphKind::TerminalPrefill),
            GraphKind::TerminalPrefill => Some(GraphKind::Prefill),
            GraphKind::ScoredPrefill => None,
            _ => return None,
        };
        if let Some(sib) = sibling
            && let Some(pred) = self.prefill_predictor(sib, capacity)
        {
            return Some(pred.predict(work, start_position).max(1));
        }
        self.interpolated_prefill_duration_impl(kind, sibling, capacity, start_position, false)
    }

    /// Positive duration estimate for an unmeasured packed multi-request
    /// prefill shape (`B >= 2`) with aggregate token capacity `packed`, derived
    /// from already-measured solo and packed pure-prefill peers (preferring
    /// packed peers on equal capacity ties) and the measured decode floor.
    pub fn interpolated_packed_prefill_duration(
        &self,
        kind: GraphKind,
        packed: usize,
        start_position: u64,
    ) -> Option<u64> {
        let sibling = match kind {
            GraphKind::Prefill => Some(GraphKind::TerminalPrefill),
            GraphKind::TerminalPrefill => Some(GraphKind::Prefill),
            _ => return None,
        };
        self.interpolated_prefill_duration_impl(kind, sibling, packed, start_position, true)
    }

    fn interpolated_prefill_duration_impl(
        &self,
        kind: GraphKind,
        sibling: Option<GraphKind>,
        capacity: usize,
        start_position: u64,
        target_packed: bool,
    ) -> Option<u64> {
        // Tie-break at equal token capacity prefers matching batch class (solo vs packed),
        // then matching GraphKind, then smaller full-capacity duration so results stay
        // independent of graph registration order.
        type Anchor = (usize, (bool, bool), u64);
        let better_rank = |rank: (bool, bool), ns: u64, cur_rank: (bool, bool), cur_ns: u64| {
            rank > cur_rank || (rank == cur_rank && ns < cur_ns)
        };
        let mut exact: Option<((bool, bool), u64)> = None;
        let mut lo: Option<Anchor> = None;
        let mut lo_prev: Option<Anchor> = None;
        let mut hi: Option<Anchor> = None;
        let mut decode_floor: Option<u64> = None;
        for (key, estimate) in &self.entries {
            if estimate.nanos == 0 {
                continue;
            }
            if matches!(key.kind, GraphKind::Decode | GraphKind::Speculative) {
                decode_floor = Some(decode_floor.map_or(estimate.nanos, |f| f.min(estimate.nanos)));
                continue;
            }
            if key.kind != kind && Some(key.kind) != sibling {
                continue;
            }
            let (peer_cap, peer_packed) = if key.batch == 1 {
                (key.tokens, false)
            } else if key.batch >= 2
                && matches!(key.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                && key.packed > 0
            {
                (key.packed, true)
            } else {
                continue;
            };
            let rank = (peer_packed == target_packed, key.kind == kind);
            if peer_cap == capacity {
                if exact.is_some_and(|(cur_rank, _)| cur_rank > rank) {
                    continue;
                }
            } else if peer_cap > capacity {
                if hi.is_some_and(|(c, cur_rank, _)| {
                    c < peer_cap || (peer_cap == c && cur_rank > rank)
                }) {
                    continue;
                }
            } else if let Some((lc, l_rank, _)) = lo {
                if (peer_cap == lc && l_rank > rank)
                    || (peer_cap < lc
                        && lo_prev.is_some_and(|(pc, p_rank, _)| {
                            peer_cap < pc || (peer_cap == pc && p_rank > rank)
                        }))
                {
                    continue;
                }
            }
            let full_ns = if peer_packed {
                estimate.nanos
            } else {
                let mut pred = estimate
                    .prefill
                    .as_ref()
                    .and_then(|model| model.predictor)
                    .unwrap_or_else(|| PrefillPredictor::constant(key.tokens, estimate.nanos));
                if !pred.has_deep_context()
                    && let Some(theta2) = self.borrowed_prefill_context_slope(key.kind, key.tokens)
                {
                    pred = pred.with_borrowed_context_slope(theta2);
                }
                pred.predict(key.tokens, start_position)
            };
            if full_ns == 0 {
                continue;
            }
            if peer_cap == capacity {
                if exact.is_none_or(|(cur_rank, cur_ns)| better_rank(rank, full_ns, cur_rank, cur_ns))
                {
                    exact = Some((rank, full_ns));
                }
            } else if peer_cap > capacity {
                if hi.is_none_or(|(c, cur_rank, cur_ns)| {
                    peer_cap < c || (peer_cap == c && better_rank(rank, full_ns, cur_rank, cur_ns))
                }) {
                    hi = Some((peer_cap, rank, full_ns));
                }
            } else {
                match lo {
                    None => lo = Some((peer_cap, rank, full_ns)),
                    Some((lc, _, _)) if peer_cap > lc => {
                        lo_prev = lo;
                        lo = Some((peer_cap, rank, full_ns));
                    }
                    Some((lc, l_rank, l_ns)) if peer_cap == lc => {
                        if better_rank(rank, full_ns, l_rank, l_ns) {
                            lo = Some((peer_cap, rank, full_ns));
                        }
                    }
                    Some(_) => {
                        if lo_prev.is_none_or(|(pc, p_rank, p_ns)| {
                            peer_cap > pc
                                || (peer_cap == pc && better_rank(rank, full_ns, p_rank, p_ns))
                        }) {
                            lo_prev = Some((peer_cap, rank, full_ns));
                        }
                    }
                }
            }
        }
        if let Some((_, t_exact)) = exact {
            return Some(t_exact.max(1));
        }
        if let Some((c_hi, _, t_hi)) = hi {
            let (c_lo, t_lo) = match lo {
                Some((c, _, t)) => (c, t),
                None => (0, decode_floor?.min(t_hi)),
            };
            if t_hi <= t_lo {
                return Some(t_hi.max(1));
            }
            let span = (c_hi - c_lo) as u128;
            let offset = (capacity - c_lo) as u128;
            let interp = u128::from(t_lo) + (u128::from(t_hi - t_lo) * offset) / span;
            return Some((interp.min(u128::from(u64::MAX)) as u64).max(1));
        }
        let (c_lo, _, t_lo) = lo?;
        let (c_0, t_0) = match lo_prev {
            Some((c_prev, _, t_prev)) if t_lo > t_prev => (c_prev, t_prev),
            _ => {
                let floor = decode_floor?;
                if t_lo <= floor {
                    return None;
                }
                (0, floor)
            }
        };
        let span = (c_lo - c_0) as u128;
        let offset = (capacity - c_lo) as u128;
        let extrap = u128::from(t_lo) + (u128::from(t_lo - t_0) * offset) / span;
        Some((extrap.min(u128::from(u64::MAX)) as u64).max(1))
    }

    fn borrowed_prefill_context_slope(&self, kind: GraphKind, capacity: usize) -> Option<f64> {
        let slot = prefill_kind_slot(kind)?;
        self.prefill_context_slopes[slot]
            .iter()
            .find(|&&(peer_cap, slope, observed_at_ns)| {
                peer_cap > capacity
                    && slope > 0.0
                    && self.now_ns.saturating_sub(observed_at_ns) < self.ttl_ns
            })
            .map(|&(_, slope, _)| slope * capacity.max(1) as f64)
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn borrowed_prefill_context_slope_for_persistence(
        &self,
        kind: GraphKind,
        capacity: usize,
    ) -> Option<f64> {
        if let Some(theta2) = self.borrowed_prefill_context_slope(kind, capacity) {
            return Some(theta2);
        }
        let slot = prefill_kind_slot(kind)?;
        if let Some(theta2) = self.prefill_context_slopes[slot]
            .iter()
            .find(|&&(peer_cap, slope, _)| peer_cap > capacity && slope > 0.0)
            .map(|&(_, slope, _)| slope * capacity.max(1) as f64)
        {
            return Some(theta2);
        }
        if kind == GraphKind::TerminalPrefill {
            return self
                .borrowed_prefill_context_slope(GraphKind::Prefill, capacity)
                .or_else(|| {
                    self.prefill_context_slopes[prefill_kind_slot(GraphKind::Prefill)?]
                        .iter()
                        .find(|&&(peer_cap, slope, _)| peer_cap > capacity && slope > 0.0)
                        .map(|&(_, slope, _)| slope * capacity.max(1) as f64)
                });
        }
        None
    }

    fn borrowed_mixed_context_slope(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
    ) -> Option<f64> {
        self.mixed_context_slopes
            .iter()
            .find(|&&(peer_batch, peer_width, peer_prefill, slope, observed_at_ns)| {
                peer_batch == batch
                    && peer_width == width
                    && peer_prefill > prefill
                    && slope > 0.0
                    && self.now_ns.saturating_sub(observed_at_ns) < self.ttl_ns
            })
            .map(|&(_, _, _, slope, _)| slope * prefill.max(1) as f64)
    }

    #[cfg(any(test, all(feature = "server", feature = "runtime-core", target_os = "linux")))]
    fn borrowed_mixed_context_slope_for_persistence(
        &self,
        batch: usize,
        width: usize,
        prefill: usize,
    ) -> Option<f64> {
        self.borrowed_mixed_context_slope(batch, width, prefill)
            .or_else(|| {
                self.mixed_context_slopes
                    .iter()
                    .find(|&&(peer_batch, peer_width, peer_prefill, slope, _)| {
                        peer_batch == batch
                            && peer_width == width
                            && peer_prefill > prefill
                            && slope > 0.0
                    })
                    .map(|&(_, _, _, slope, _)| slope * prefill.max(1) as f64)
            })
    }

    fn refresh_prefill_context_slopes(&mut self) {
        for list in &mut self.prefill_context_slopes {
            list.clear();
        }
        self.mixed_context_slopes.clear();
        for (key, estimate) in &self.entries {
            if estimate.nanos == 0 {
                continue;
            }
            let Some(slope) = estimate
                .prefill
                .as_ref()
                .and_then(|model| model.predictor)
                .and_then(PrefillPredictor::context_slope_per_token)
            else {
                continue;
            };
            if key.batch == 1
                && let Some(slot) = prefill_kind_slot(key.kind)
            {
                self.prefill_context_slopes[slot].push((key.tokens, slope, estimate.observed_at_ns));
            } else if key.kind == GraphKind::Mixed && key.prefill > 0 {
                self.mixed_context_slopes.push((
                    key.batch,
                    key.tokens,
                    key.prefill,
                    slope,
                    estimate.observed_at_ns,
                ));
            }
        }
        for list in &mut self.prefill_context_slopes {
            list.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        }
        self.mixed_context_slopes.sort_unstable_by(|a, b| b.2.cmp(&a.2));
    }

    fn refresh_packed_durations(&mut self) {
        for bin in 0..2 {
            for row in &mut self.packed_round_durations[bin] {
                row.fill(None);
            }
        }
        for (key, estimate) in &self.entries {
            if key.kind != GraphKind::Speculative || key.packed == 0 {
                continue;
            }
            let maximum = (key.drafts + 1).min(key.tokens).min(key.packed);
            for bin in 0..2 {
                let Some(row) = self.packed_round_durations[bin].get_mut(key.batch) else {
                    continue;
                };
                let nanos = estimate.spec_nanos_for_bin(bin);
                for duration in row.iter_mut().take(maximum + 1).skip(1) {
                    *duration = min_measured_duration(*duration, nanos);
                }
            }
        }
    }

    #[cfg(test)]
    pub fn packed_round_duration(&self, batch: usize, width: usize) -> Option<u64> {
        self.packed_round_duration_for_bin(0, batch, width)
    }

    pub fn packed_round_duration_for_bin(&self, bin: usize, batch: usize, width: usize) -> Option<u64> {
        self.packed_round_durations[bin.min(1)].get(batch)?.get(width).copied().flatten()
    }

    #[cfg(test)]
    pub fn packed_round_shapes(&self) -> impl Iterator<Item = PackedRoundShape> + '_ {
        self.packed_round_shapes_for_bin(0)
    }

    pub fn packed_round_shapes_for_bin(&self, bin: usize) -> impl Iterator<Item = PackedRoundShape> + '_ {
        let bin = bin.min(1);
        self.entries
            .iter()
            .filter(|(key, _)| key.kind == GraphKind::Speculative && key.packed != 0)
            .map(move |(key, estimate)| PackedRoundShape {
                batch: key.batch,
                drafts: key.drafts,
                width: key.tokens,
                tokens: key.packed,
                nanos: estimate.spec_nanos_for_bin(bin),
            })
    }

    pub fn speculative_duration_for_bin(&self, bin: usize, batch: usize, tokens: usize) -> Option<u64> {
        let bin = bin.min(1);
        self.entry(Key {
            drafts: tokens.saturating_sub(1),
            kind: GraphKind::Speculative,
            batch,
            tokens,
            prefill: 0,
            packed: batch * tokens,
        })
        .map(|estimate| estimate.spec_nanos_for_bin(bin))
    }

    pub fn shape_duration(
        &self,
        kind: GraphKind,
        batch: usize,
        tokens: usize,
        prefill: usize,
    ) -> Option<u64> {
        self.exact_duration(kind, batch, tokens, prefill, 0)
    }

    fn exact_duration(&self, kind: GraphKind, batch: usize, tokens: usize, prefill: usize, packed: usize) -> Option<u64> {
        self.entry(Key {
            drafts: if kind == GraphKind::Speculative { tokens - 1 } else { 0 },
            kind,
            batch,
            tokens,
            prefill,
            packed: if kind == GraphKind::Speculative { batch * tokens } else { packed },
        })
        .map(|estimate| estimate.nanos)
    }

    pub fn duration_key(&self, key: Key) -> Option<u64> {
        self.entry(key).map(|estimate| estimate.nanos)
    }

    pub fn is_fresh(&self, key: Key) -> bool {
        self.entry(key).is_some_and(|estimate| estimate.fresh(self.now_ns, self.ttl_ns))
    }

    pub fn is_fresh_for_spec_bin(&self, key: Key, spec_bin: usize) -> bool {
        let bin = spec_bin.min(1);
        self.entry(key).is_some_and(|estimate| {
            if key.kind == GraphKind::Speculative && estimate.spec_bin_nanos[bin] != 0 {
                estimate.spec_bin_fresh(bin, self.now_ns, self.ttl_ns)
            } else {
                estimate.fresh(self.now_ns, self.ttl_ns)
            }
        })
    }

    pub fn is_fresh_for_step(&self, step: &ScheduledStep, key: Key) -> bool {
        if key.kind == GraphKind::Speculative {
            self.is_fresh_for_spec_bin(key, spec_context_bin(step))
        } else {
            self.is_fresh(key)
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn fresh_duration(&self, kind: GraphKind, tokens: usize) -> Option<u64> {
        let batch = self.batches(kind).first().copied()?;
        let key = Key { drafts: 0, kind, batch, tokens, prefill: 0, packed: 0 };
        self.entry(key).filter(|estimate| estimate.fresh(self.now_ns, self.ttl_ns))
            .map(|estimate| estimate.nanos)
    }

    /// Returns the smallest declared batch with a positive measured duration,
    /// retaining measured estimates after `ttl_ns` expiry just like prefill costs.
    pub fn measured_duration(&self, kind: GraphKind, tokens: usize) -> Option<u64> {
        self.batches(kind).iter().find_map(|&batch| {
            let key = Key { drafts: 0, kind, batch, tokens, prefill: 0, packed: 0 };
            self.entry(key)
                .map(|estimate| estimate.nanos)
                .filter(|&nanos| nanos != 0)
        })
    }

    #[cfg(test)]
    pub fn stale_keys(&self) -> impl Iterator<Item = Key> + '_ {
        self.stale_keys_for_spec_bin(0)
    }

    #[cfg(test)]
    pub fn stale_keys_for_spec_bin(&self, spec_bin: usize) -> impl Iterator<Item = Key> + '_ {
        let bin = spec_bin.min(1);
        self.entries.iter().filter(move |(key, estimate)| {
            if key.kind == GraphKind::Speculative {
                if estimate.spec_bin_nanos[bin] != 0 {
                    !estimate.spec_bin_fresh(bin, self.now_ns, self.ttl_ns)
                } else {
                    estimate.nanos != 0 && !estimate.fresh(self.now_ns, self.ttl_ns)
                }
            } else {
                estimate.nanos != 0 && !estimate.fresh(self.now_ns, self.ttl_ns)
            }
        }).map(|(key, _)| *key)
    }

    pub fn stale_keys_any_bin(&self) -> impl Iterator<Item = Key> + '_ {
        self.entries.iter().filter(|(key, estimate)| {
            if estimate.nanos == 0 {
                return false;
            }
            if key.kind == GraphKind::Speculative {
                (0..2).any(|bin| {
                    if estimate.spec_bin_nanos[bin] != 0 {
                        !estimate.spec_bin_fresh(bin, self.now_ns, self.ttl_ns)
                    } else {
                        !estimate.fresh(self.now_ns, self.ttl_ns)
                    }
                })
            } else {
                !estimate.fresh(self.now_ns, self.ttl_ns)
            }
        }).map(|(key, _)| *key)
    }

    pub fn refresh_order(&self, key: Key) -> u64 {
        self.entry(key).map_or(0, |estimate| {
            let observed = if key.kind == GraphKind::Speculative {
                (0..2)
                    .filter_map(|bin| {
                        let (fresh, ts) = if estimate.spec_bin_nanos[bin] != 0 {
                            (
                                estimate.spec_bin_fresh(bin, self.now_ns, self.ttl_ns),
                                estimate.spec_bin_observed_at_ns[bin],
                            )
                        } else {
                            (
                                estimate.fresh(self.now_ns, self.ttl_ns),
                                estimate.observed_at_ns,
                            )
                        };
                        (!fresh).then_some(ts)
                    })
                    .min()
                    .unwrap_or(estimate.observed_at_ns)
            } else {
                estimate.observed_at_ns
            };
            observed.max(estimate.last_attempt_ns)
        })
    }

    pub fn record_attempt(&mut self, key: Key) {
        if let Some(&index) = self.index.get(&key) {
            let estimate = &mut self.entries[index].1;
            estimate.last_attempt_ns = self.now_ns;
        }
    }

    pub fn observation(&self, key: Key) -> Option<(u64, Option<u64>, bool)> {
        self.entry(key).map(|estimate| (estimate.nanos,
            (estimate.nanos != 0 && !estimate.seeded).then_some(estimate.observed_at_ns),
            estimate.fresh(self.now_ns, self.ttl_ns)))
    }

    fn entry(&self, key: Key) -> Option<&Estimate> {
        #[cfg(test)]
        ENTRY_LOOKUPS.set(ENTRY_LOOKUPS.get() + 1);
        self.index.get(&key).map(|&index| &self.entries[index].1)
    }

    pub fn get(&self, step: &ScheduledStep) -> Option<u64> {
        if step.kind.is_prefill() && step.batch_capacity == 1 {
            if let Some(lane) = step.lanes.first() {
                return self.prefill_duration(
                    step.kind,
                    step.token_capacity,
                    lane.tokens,
                    lane.start_position,
                );
            }
        }
        if step.kind == GraphKind::Mixed {
            let (work, start_position) = step
                .mixed
                .as_ref()
                .and_then(|m| m.prefill_row)
                .and_then(|row| step.lanes.get(row))
                .map_or((0, 0), |lane| (lane.tokens, lane.start_position));
            return self.mixed_duration(
                step.batch_capacity,
                step.token_capacity,
                step.prefill_capacity(),
                work,
                start_position,
            );
        }
        if step.kind == GraphKind::Speculative && !step.lanes.is_empty() {
            let bin = spec_context_bin(step);
            return self.entry(Key::from_step(step)).map(|estimate| {
                if estimate.spec_bin_nanos[bin] > 0 {
                    estimate.spec_bin_nanos[bin]
                } else {
                    estimate.nanos
                }
            });
        }
        self.duration_key(Key::from_step(step))
    }

    pub fn observe(&mut self, step: &ScheduledStep, timing: ExecutionTiming) {
        let serviced_age_priced = match step.kind {
            GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume => true,
            GraphKind::Mixed => (0..step.lanes.len()).any(|row| {
                matches!(
                    step.lane_kind(row),
                    GraphKind::Decode | GraphKind::Speculative | GraphKind::Resume
                )
            }),
            _ => false,
        };
        if serviced_age_priced {
            self.clear_cold_seed_backoff();
        }
        let prefill = if step.kind == GraphKind::Mixed {
            if step.lanes.is_empty() {
                (step.prefill_capacity(), 0)
            } else {
                step.mixed
                    .as_ref()
                    .and_then(|m| m.prefill_row)
                    .and_then(|row| step.lanes.get(row))
                    .map_or((0, 0), |lane| (lane.tokens, lane.start_position))
            }
        } else {
            step.lanes
                .first()
                .map_or((step.token_capacity, 0), |lane| (lane.tokens, lane.start_position))
        };
        let spec_bin = if step.kind == GraphKind::Speculative {
            spec_context_bin(step)
        } else {
            0
        };
        self.observe_key_with_prefill(Key::from_step(step), timing, Some(prefill), spec_bin);
    }

    fn observe_key_with_prefill(
        &mut self,
        key: Key,
        timing: ExecutionTiming,
        prefill: Option<(usize, u64)>,
        spec_bin: usize,
    ) {
        let raw_sample = if timing.cold_graph_build {
            // Cold lazy-graph instantiation/destroy/upload introduces asymmetric per-rank
            // launch skew: earlier ranks start their CUDA event and stall at the first
            // collective waiting for the slowest instantiator, while the slowest instantiator
            // measures the true GPU replay duration (`min` positive across ranks).
            timing.gpu_ns.into_iter().flatten().filter(|n| *n > 0).min()
        } else {
            timing.gpu_ns.into_iter().flatten().max().filter(|n| *n > 0)
        };
        let Some(raw_sample) = raw_sample else {
            return;
        };
        let sample = raw_sample.saturating_sub(timing.readiness.map_or(0, |intervals| intervals.wait_ns()));
        if sample == 0 {
            return;
        }
        if let Some(&index) = self.index.get(&key) {
            let (was_measured, is_measured, spec_confirmed) = {
                let estimate = &mut self.entries[index].1;
                let was_measured = estimate.nanos > 0;
                let (fresh, already_measured) = if key.kind == GraphKind::Speculative {
                    let bin = spec_bin.min(1);
                    (
                        estimate.spec_bin_fresh(bin, self.now_ns, self.ttl_ns),
                        estimate.spec_bin_nanos[bin] > 0,
                    )
                } else {
                    (estimate.fresh(self.now_ns, self.ttl_ns), was_measured)
                };
                // Never let a cold lazy-graph rebuild perturb an already-measured fresh steady-state
                // cost model; still allow cold discovery (`nanos == 0`) or stale refresh (`!fresh`)
                // using the skew-free `gpu_ns.min()` above (per context bin for Speculative graphs).
                if timing.cold_graph_build && already_measured && fresh {
                    return;
                }
                let mut spec_confirmed: Option<(usize, u64)> = None;
                if let Some(model) = estimate.prefill.as_mut() {
                    let (work, start_position) = prefill.unwrap_or((key.tokens, 0));
                    estimate.nanos = model.observe(sample, work, start_position, fresh);
                    estimate.state = ObservationState::Confirmed;
                    estimate.observed_at_ns = self.now_ns;
                } else if key.kind == GraphKind::Speculative {
                    let bin = spec_bin.min(1);
                    let bin_fresh = fresh;
                    let bin_state = estimate.spec_bin_state[bin];
                    let bin_prev = estimate.spec_bin_nanos[bin];
                    let (keep_window, next_state) =
                        if bin_state == ObservationState::StaleSingleSample {
                            (false, ObservationState::Confirmed)
                        } else if !bin_fresh {
                            (false, ObservationState::SingleSample)
                        } else if bin_state == ObservationState::SingleSample
                            && u128::from(sample) * 4 < u128::from(bin_prev) * 3
                        {
                            // Discard an unconfirmed cold-start first replay when the follow-up replay
                            // is substantially faster so the spike does not bias the two-sample median.
                            (false, ObservationState::Confirmed)
                        } else {
                            (true, ObservationState::Confirmed)
                        };
                    let median = estimate.spec_bins[bin].observe(sample, keep_window);
                    estimate.spec_bin_nanos[bin] = median;
                    estimate.spec_bin_observed_at_ns[bin] = self.now_ns;
                    estimate.spec_bin_state[bin] = next_state;
                    estimate.last_spec_bin = bin;
                    // Wave 31 FC-M2: Keep `estimate.nanos` anchored to shallow context bin 0 (or a
                    // restored shallow-context prior) so deep (>=64K) bin-1 samples never overwrite
                    // bin-0 baselines, while `packed_round_shapes_for_bin(bin)` prices deep batches
                    // from `spec_bin_nanos[1]`. When a shape is first observed only in bin 1
                    // (`estimate.nanos == 0`), populate `estimate.nanos` as a stale fallback so bin 0
                    // knows it has not been measured at shallow context yet.
                    if bin == 0 {
                        estimate.nanos = median;
                        estimate.state = next_state;
                        estimate.observed_at_ns = self.now_ns;
                        estimate.seeded = false;
                    } else if estimate.nanos == 0 {
                        estimate.nanos = median;
                        estimate.state = ObservationState::StaleSingleSample;
                        estimate.observed_at_ns = self.now_ns;
                        estimate.seeded = false;
                    }
                    if next_state == ObservationState::Confirmed {
                        spec_confirmed = Some((bin, median));
                    }
                } else {
                    estimate.nanos = estimate.replays.observe(sample, fresh);
                    estimate.state = ObservationState::Confirmed;
                    estimate.observed_at_ns = self.now_ns;
                    estimate.seeded = false;
                }
                if estimate.prefill.is_some() {
                    estimate.seeded = false;
                }
                (was_measured, estimate.nanos > 0, spec_confirmed)
            };
            self.revision = self.revision.wrapping_add(1);
            self.update_measured_counts(key, was_measured, is_measured);
            if is_measured {
                self.reset_cold_seed_for(key);
            }
            if let Some((bin, warm_nanos)) = spec_confirmed {
                self.mark_cold_siblings_stale(key, warm_nanos, bin);
            }
            self.refresh_packed_durations();
            if (key.kind.is_prefill() && key.batch == 1) || key.kind == GraphKind::Mixed {
                self.refresh_prefill_context_slopes();
            }
        }
    }

    /// Marks unconfirmed single-sample speculative siblings in the same batch stale when a
    /// confirmed warm sibling is substantially faster, and invalidates confirmed strictly
    /// narrower siblings that are >2% slower (`*50 > *51`) than a confirmed wider sibling
    /// in the same batch and context bin with immediate upper-bound clamping.
    fn mark_cold_siblings_stale(&mut self, warm_key: Key, warm_nanos: u64, bin: usize) {
        let now_ns = self.now_ns;
        let ttl_ns = self.ttl_ns;
        for (other_key, other) in &mut self.entries {
            if *other_key == warm_key
                || other_key.kind != GraphKind::Speculative
                || other_key.batch != warm_key.batch
            {
                continue;
            }
            let strictly_narrower = other_key.tokens <= warm_key.tokens
                && other_key.packed <= warm_key.packed
                && (other_key.tokens < warm_key.tokens || other_key.packed < warm_key.packed);
            if other.seeded && (bin == 0 || other.spec_bin_nanos[bin] == 0) {
                if strictly_narrower {
                    if bin == 0 && other.nanos > warm_nanos {
                        other.nanos = warm_nanos;
                    } else if bin == 1 && other.spec_nanos_for_bin(1) > warm_nanos {
                        other.spec_bin_nanos[1] = warm_nanos;
                        other.spec_bin_state[1] = ObservationState::StaleSingleSample;
                    }
                }
                continue;
            }
            if !other.spec_bin_fresh(bin, now_ns, ttl_ns) {
                // Clamp strictly narrower siblings that lack a fresh sample in `bin` (e.g. a
                // bin-1-only measurement when shifting back to bin 0, or a stale bin-0 prior
                // when pricing bin 1) without polluting the opposite bin.
                if strictly_narrower && other.spec_nanos_for_bin(bin) > warm_nanos {
                    other.spec_bin_nanos[bin] = warm_nanos;
                    other.spec_bin_state[bin] = ObservationState::StaleSingleSample;
                    if bin == 0 || (other.spec_bin_nanos[0] == 0 && !other.seeded) {
                        other.nanos = warm_nanos;
                        other.state = ObservationState::StaleSingleSample;
                    }
                }
                continue;
            }
            let other_nanos = other.spec_bin_nanos[bin];
            let anomalous = match other.spec_bin_state[bin] {
                ObservationState::SingleSample => {
                    if other_key.tokens <= warm_key.tokens && other_key.packed <= warm_key.packed {
                        other_nanos > warm_nanos
                    } else {
                        u128::from(other_nanos) * 4 > u128::from(warm_nanos) * 5
                    }
                }
                ObservationState::Confirmed if strictly_narrower => {
                    u128::from(other_nanos) * 50 > u128::from(warm_nanos) * 51
                }
                _ => false,
            };
            if anomalous {
                other.spec_bin_state[bin] = ObservationState::StaleSingleSample;
                if strictly_narrower && other_nanos > warm_nanos {
                    other.spec_bin_nanos[bin] = warm_nanos;
                }
                if bin == 0 {
                    other.state = other.spec_bin_state[bin];
                    other.nanos = other.spec_bin_nanos[bin];
                } else if other.spec_bin_nanos[0] == 0 && !other.seeded {
                    other.state = ObservationState::StaleSingleSample;
                    other.nanos = other.spec_bin_nanos[bin];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ActionCosts, ReplayTimes, ScheduledStep};
    use crate::execution::{GraphDescriptor, GraphKind, SamplingMode};

    #[test]
    fn restored_costs_are_known_but_not_fresh() {
        let graphs = super::super::tests::duration_graphs(1);
        let mut source = ActionCosts::prepared(&graphs, 8).unwrap();
        let key = source.entries[0].0;
        source.entries[0].1.nanos = 12_000_000;
        let records = source.retained_durations();
        let mut destination = ActionCosts::prepared(&graphs, 8).unwrap();
        assert_eq!(destination.restore_durations(&records).unwrap(), 1);
        assert_eq!(destination.duration_key(key), Some(12_000_000));
        assert_eq!(destination.observation(key), Some((12_000_000, None, false)));
        assert!(!destination.is_fresh(key));
        assert!(destination.stale_keys().any(|candidate| candidate == key));
        assert_eq!(destination.retained_durations(), records);
        assert!(destination.restore_durations(&records).is_err());
    }

    #[test]
    fn mismatched_or_invalid_records_do_not_modify_costs() {
        let graphs = super::super::tests::duration_graphs(1);
        let mut destination = ActionCosts::prepared(&graphs, 8).unwrap();
        let original = destination.retained_durations();
        let mut records = original.clone();
        records[0].1 = 123;
        records[1].0.push_str("-wrong");
        assert!(destination.restore_durations(&records).is_err());
        assert_eq!(destination.retained_durations(), original);
        let mut records = original.clone();
        records[0].1 = u64::MAX;
        assert!(destination.restore_durations(&records).is_err());
        assert_eq!(destination.retained_durations(), original);
    }

    #[test]
    fn isolated_slow_replay_does_not_displace_the_steady_cost() {
        let mut replays = ReplayTimes::default();
        for _ in 0..9 {
            assert_eq!(replays.observe(8_000_000, true), 8_000_000);
        }
        assert_eq!(replays.observe(16_000_000, true), 8_000_000);
        for _ in 0..9 {
            assert_eq!(replays.observe(8_000_000, true), 8_000_000);
        }
    }

    #[test]
    fn sustained_cost_changes_replace_the_window_and_staleness_resets_it() {
        let mut replays = ReplayTimes::default();
        for _ in 0..9 {
            replays.observe(8, true);
        }
        for _ in 0..4 {
            assert_eq!(replays.observe(16, true), 8);
        }
        assert_eq!(replays.observe(16, true), 16);
        assert_eq!(replays.observe(32, false), 32);
        assert_eq!(replays.observe(16, true), 24);
    }

    #[test]
    fn even_sample_median_does_not_overflow() {
        let mut replays = ReplayTimes::default();
        assert_eq!(replays.observe(u64::MAX, true), u64::MAX);
        assert_eq!(replays.observe(u64::MAX - 1, true), u64::MAX);
    }

    #[test]
    fn unmeasured_packed_sibling_does_not_zero_measured_round_duration() {
        let make = |name: &str, drafts, width, packed| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: 16,
            token_capacity: width,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |drafts, width, packed| ScheduledStep {
            draft_tokens: drafts,
            kind: GraphKind::Speculative,
            batch_capacity: 16,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };
        let graphs = vec![
            make("b16w4p64", 3, 4, 64),
            make("b16w6p39", 5, 6, 39),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        assert_eq!(costs.packed_round_duration(16, 4), Some(0));
        // Measured first entry must not be zeroed by trailing unmeasured sibling.
        costs.set_measured(&step_for(3, 4, 64), 24_000_000);
        assert_eq!(costs.packed_round_duration(16, 4), Some(24_000_000));
        assert_eq!(costs.packed_round_duration(16, 6), Some(0));
        // Measuring a faster second sibling replaces the positive minimum.
        costs.set_measured(&step_for(5, 6, 39), 18_000_000);
        assert_eq!(costs.packed_round_duration(16, 4), Some(18_000_000));
        assert_eq!(costs.packed_round_duration(16, 6), Some(18_000_000));

        // Reverse order: unmeasured first entry must not block a measured sibling.
        let mut reversed = ActionCosts::prepared(&graphs, 8).unwrap();
        reversed.set_measured(&step_for(5, 6, 39), 18_000_000);
        assert_eq!(reversed.packed_round_duration(16, 4), Some(18_000_000));
        assert_eq!(reversed.packed_round_duration(16, 6), Some(18_000_000));
    }

    #[test]
    fn fresh_duration_uses_smallest_declared_batch_when_batch_one_is_absent() {
        let graphs = vec![GraphDescriptor {
            name: "snapshot-b2".into(),
            kind: GraphKind::Snapshot,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 2,
            token_capacity: 1,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Snapshot,
            batch_capacity: 2,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };
        assert_eq!(costs.fresh_duration(GraphKind::Snapshot, 1), None);
        assert_eq!(costs.measured_duration(GraphKind::Snapshot, 1), None);
        costs.set_measured(&step, 750_000);
        assert_eq!(costs.fresh_duration(GraphKind::Snapshot, 1), Some(750_000));
        assert_eq!(costs.measured_duration(GraphKind::Snapshot, 1), Some(750_000));
        costs.advance_to(costs.ttl_ns, costs.ttl_ns);
        assert_eq!(costs.fresh_duration(GraphKind::Snapshot, 1), None);
        assert_eq!(costs.measured_duration(GraphKind::Snapshot, 1), Some(750_000));

        // Multi-batch catalog falls back to a measured wider batch when batch 1 is
        // still unmeasured, prefers batch 1 once observed, retains after ttl expiry,
        // and resets its rolling window on the next observation after expiry.
        use crate::execution::ExecutionTiming;
        let multi_graphs: Vec<_> = [1usize, 4]
            .into_iter()
            .map(|batch| GraphDescriptor {
                name: format!("snapshot-b{batch}"),
                kind: GraphKind::Snapshot,
                sampling_mode: SamplingMode::General,
                confidence_width: 0,
                draft_tokens: 0,
                handle: 1,
                batch_capacity: batch,
                token_capacity: 1,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![],
                tuned_bindings: vec![],
            })
            .collect();
        let mut multi = ActionCosts::prepared(&multi_graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        multi.advance_to(0, ttl);
        assert_eq!(multi.measured_duration(GraphKind::Snapshot, 1), None);
        let mut step_b4 = step.clone();
        step_b4.batch_capacity = 4;
        let mut step_b1 = step;
        step_b1.batch_capacity = 1;
        multi.set_measured(&step_b4, 900_000);
        assert_eq!(multi.measured_duration(GraphKind::Snapshot, 1), Some(900_000));
        multi.set_measured(&step_b1, 400_000);
        assert_eq!(multi.measured_duration(GraphKind::Snapshot, 1), Some(400_000));
        multi.advance_to(ttl, ttl);
        assert_eq!(multi.measured_duration(GraphKind::Snapshot, 1), Some(400_000));
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(550_000);
        multi.observe(
            &step_b1,
            ExecutionTiming { gpu_ns, wall_ns: 550_000, queued: false, cold_graph_build: false, readiness: None },
        );
        assert_eq!(multi.measured_duration(GraphKind::Snapshot, 1), Some(550_000));
    }

    #[test]
    fn prefill_cost_model_prevents_tail_poisoning_and_tracks_fill_and_context() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make_prefill = |name: &str, cap: usize| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |cap: usize, tokens: usize, start_position: u64| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens,
            }],
            requires_feedback: true,
        };
        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                cold_graph_build: false,
                readiness: None,
            }
        };

        let graphs = vec![make_prefill("p3584", 3584), make_prefill("p4096", 4096)];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // Kimi K3.1 #485 scenario: 3584 full chunk takes 7.81 s, 4096 full chunk takes 1.76 s.
        costs.observe(&step_for(3584, 3584, 0), timing(7_810_000_000));
        costs.observe(&step_for(4096, 4096, 0), timing(1_760_000_000));

        // 100 consecutive 128-token tails at 1.51 s must NOT evict or poison the full-chunk cost.
        for _ in 0..100 {
            costs.observe(&step_for(3584, 128, 0), timing(1_510_000_000));
        }
        let tail_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 128, 0).unwrap();
        let mid_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 1792, 0).unwrap();
        let full_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 3584, 0).unwrap();
        let full_4096 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        assert!((tail_3584 as i64 - 1_510_000_000).abs() < 50_000_000, "tail={tail_3584}");
        assert!((mid_3584 as i64 - 4_547_000_000).abs() < 100_000_000, "mid={mid_3584}");
        assert!((full_3584 as i64 - 7_810_000_000).abs() < 50_000_000, "full={full_3584}");
        assert!(full_4096 < full_3584 / 4, "4096 ({full_4096}) must beat 3584 ({full_3584})");

        // Post-TTL reset with ONLY a single 128-token tail at 1.51 s: bounded upward
        // extrapolation must prevent 3584 full-chunk from looking cheaper than 4096 at 1.76 s
        // without exploding to an uncapped 28x (42.28 s) lockout cost.
        costs.advance_to(1_000_000_000 + ttl + 1, ttl);
        costs.observe(&step_for(3584, 128, 0), timing(1_510_000_000));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 3584, 128, 0), Some(1_510_000_000));
        let guarded_full_3584 = costs.prefill_duration(GraphKind::Prefill, 3584, 3584, 0).unwrap();
        let expected_capped = 1_510_000_000 * 4;
        assert!(
            guarded_full_3584 >= expected_capped - 10_000_000
                && guarded_full_3584 <= expected_capped + 10_000_000,
            "single tail must be bounded at 4x upward extrapolation: guarded={guarded_full_3584}"
        );
        assert!(
            guarded_full_3584 > 1_760_000_000 * 3,
            "guarded 3584 ({guarded_full_3584}) must still not undercut 4096 at 1.76 s"
        );

        // Deep KV context scaling: 4096 full chunk at start=0 (100 ms) vs start=32768 (260 ms).
        costs.advance_to(1_000_000_000 + 2 * ttl + 2, ttl);
        costs.observe(&step_for(4096, 4096, 0), timing(100_000_000));
        costs.observe(&step_for(4096, 4096, 32768), timing(260_000_000));
        let shallow = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let mid_ctx = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 16384).unwrap();
        let deep = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 32768).unwrap();
        assert!((shallow as i64 - 100_000_000).abs() < 2_000_000, "shallow={shallow}");
        assert!((mid_ctx as i64 - 180_000_000).abs() < 2_000_000, "mid_ctx={mid_ctx}");
        assert!((deep as i64 - 260_000_000).abs() < 2_000_000, "deep={deep}");

        // Flat unmasked graph: partial and full chunks have identical runtime -> constant predictor.
        costs.advance_to(1_000_000_000 + 3 * ttl + 3, ttl);
        costs.observe(&step_for(4096, 4096, 0), timing(50_000_000));
        costs.observe(&step_for(4096, 128, 0), timing(50_000_000));
        let pred = costs.prefill_predictor(GraphKind::Prefill, 4096).unwrap();
        assert!(pred.is_constant());
        assert_eq!(pred.constant_ns(), Some(50_000_000));
    }

    #[test]
    fn smaller_prefill_borrows_larger_peer_context_slope_to_prevent_run1_ladder_drift() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make_prefill = |name: &str, cap: usize| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |cap: usize, tokens: usize, start_position: u64| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens,
            }],
            requires_feedback: true,
        };
        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                cold_graph_build: false,
                readiness: None,
            }
        };

        let graphs = vec![
            make_prefill("p4096", 4096),
            make_prefill("p7168", 7168),
            make_prefill("p8192", 8192),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // At start_position = 0, larger capacities are cheaper per token (24.4 vs 25.1 vs 26.9 ns/tok).
        costs.observe(&step_for(4096, 4096, 0), timing(110_000_000));
        costs.observe(&step_for(7168, 7168, 0), timing(180_000_000));
        costs.observe(&step_for(8192, 8192, 0), timing(200_000_000));

        // On Run 1 at 64k context, 8192 slows down by +80 ms (10 ms per 8k history).
        // 4096 and 7168 have never run at deep context yet.
        costs.observe(&step_for(8192, 8192, 65_536), timing(280_000_000));

        // At start_position = 0, borrowing must leave shallow costs untouched.
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(110_000_000));
        assert_eq!(costs.prefill_duration(GraphKind::Prefill, 7168, 7168, 0), Some(180_000_000));

        // At start_position = 98304, 4096 and 7168 borrow 8192's per-token KV slope, so
        // 8192 stays strictly cheaper per token (no Run-1 ladder drift onto stale 0k smaller shapes).
        let ns_8192 = costs.prefill_duration(GraphKind::Prefill, 8192, 8192, 98_304).unwrap();
        let ns_7168 = costs.prefill_duration(GraphKind::Prefill, 7168, 7168, 98_304).unwrap();
        let ns_4096 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 98_304).unwrap();
        assert!(
            u128::from(ns_8192) * 7168 < u128::from(ns_7168) * 8192,
            "8192 ({ns_8192}) must beat 7168 ({ns_7168}) per token at 96k"
        );
        assert!(
            u128::from(ns_8192) * 4096 < u128::from(ns_4096) * 8192,
            "8192 ({ns_8192}) must beat 4096 ({ns_4096}) per token at 96k"
        );

        // Once 4096 observes its own deep-context runtime, it uses its own fit rather than borrowing.
        costs.observe(&step_for(4096, 4096, 65_536), timing(120_000_000));
        let own_4096 = costs.prefill_duration(GraphKind::Prefill, 4096, 4096, 65_536).unwrap();
        assert!((own_4096 as i64 - 120_000_000).abs() < 2_000_000, "own_4096={own_4096}");
    }

    #[test]
    fn single_deep_tail_observation_still_borrows_peer_context_slope() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make_prefill = |name: &str, cap: usize| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |cap: usize, tokens: usize, start_position: u64| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens,
            }],
            requires_feedback: true,
        };
        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                cold_graph_build: false,
                readiness: None,
            }
        };

        let graphs = vec![
            make_prefill("p12288", 12288),
            make_prefill("p15360", 15360),
            make_prefill("p18432", 18432),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 60_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // DS41 32K -> 64K sequence: 18432 observed across 3 context strata (positive context slope),
        // while 15360 is observed once as a 32K tail (start=18432) and 12288 once as a 64K tail (start=55296).
        costs.observe(&step_for(18432, 18432, 0), timing(355_000_000));
        costs.observe(&step_for(18432, 18432, 18_432), timing(364_000_000));
        costs.observe(&step_for(18432, 18432, 36_864), timing(374_000_000));
        costs.observe(&step_for(15360, 14_334, 18_432), timing(305_000_000));
        costs.observe(&step_for(12288, 10_238, 55_296), timing(245_000_000));

        // Anchored at its observed tail point, 12288 preserves its measured runtime.
        let at_55k = costs.prefill_duration(GraphKind::Prefill, 12288, 10_238, 55_296).unwrap();
        assert!((at_55k as i64 - 245_000_000).abs() < 2_000_000, "at_55k={at_55k}");

        // At 128K, 256K, and 512K, 18432 must remain strictly cheaper per token than both 15360 and 12288.
        for start in [131_072u64, 262_144, 524_288] {
            let ns_18k = costs.prefill_duration(GraphKind::Prefill, 18432, 18432, start).unwrap();
            let ns_15k = costs.prefill_duration(GraphKind::Prefill, 15360, 15360, start).unwrap();
            let ns_12k = costs.prefill_duration(GraphKind::Prefill, 12288, 12288, start).unwrap();
            assert!(
                u128::from(ns_18k) * 15360 < u128::from(ns_15k) * 18432,
                "start={start}: 18432 ({ns_18k}) must beat 15360 ({ns_15k}) per token"
            );
            assert!(
                u128::from(ns_18k) * 12288 < u128::from(ns_12k) * 18432,
                "start={start}: 18432 ({ns_18k}) must beat 12288 ({ns_12k}) per token"
            );
        }
    }

    #[test]
    fn fourth_prefill_context_stratum_retains_deep_context_slope_under_mid_context_traffic() {
        let mut model = super::PrefillCostModel::new(18432);
        // True affine model: 350 ms + 0.5 ms * (start / 4096) for full chunks.
        let true_ns = |start: u64| 350_000_000 + (start / 4096) * 500_000;
        model.observe(true_ns(0), 18432, 0, true);
        model.observe(true_ns(16_384), 18432, 16_384, true);
        model.observe(true_ns(262_144), 18432, 262_144, true); // stratum 3 (>= 131_072)
        // Flood stratum 2 (32K..128K) with 12 samples so a 3-stratum model would have evicted 262K.
        for i in 0..12u64 {
            let start = 36_864 + (i % 4) * 18_432;
            model.observe(true_ns(start), 18432, start, true);
        }
        let predictor = model.predictor.unwrap();
        assert!(predictor.has_deep_context());
        let pred_512k = predictor.predict(18432, 524_288);
        let expected_512k = true_ns(524_288);
        assert!(
            (pred_512k as i64 - expected_512k as i64).abs() < 2_000_000,
            "pred_512k={pred_512k} expected={expected_512k}"
        );
    }

    #[test]
    fn interpolated_prefill_duration_uses_sibling_or_measured_peers() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make = |name: &str, kind: GraphKind, batch: usize, cap: usize| GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |kind: GraphKind, batch: usize, cap: usize, tokens: usize| ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position: 0,
                tokens,
            }],
            requires_feedback: true,
        };
        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming { gpu_ns, wall_ns: ns, queued: false, cold_graph_build: false, readiness: None }
        };

        let graphs = vec![
            make("p2048", GraphKind::Prefill, 1, 2048),
            make("p4096", GraphKind::Prefill, 1, 4096),
            make("p16384", GraphKind::Prefill, 1, 16384),
            make("t2048", GraphKind::TerminalPrefill, 1, 2048),
            make("d1", GraphKind::Decode, 1, 1),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);

        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), None);

        costs.observe(&step_for(GraphKind::Prefill, 1, 16384, 16384), timing(1_302_000_000));
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0), None);
        costs.observe(&step_for(GraphKind::Decode, 1, 1, 1), timing(18_000_000));
        let est_4k = costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let expected_4k = 18_000_000 + (1_302_000_000 - 18_000_000) / 4;
        assert_eq!(est_4k, expected_4k);
        assert!(u128::from(est_4k) * 16384 > u128::from(1_302_000_000u64) * 4096);

        costs.observe(&step_for(GraphKind::TerminalPrefill, 1, 2048, 2048), timing(240_000_000));
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 2048, 2048, 0),
            Some(240_000_000)
        );
        let est_4k_peer = costs.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0).unwrap();
        let expected_4k_peer = 240_000_000 + (1_302_000_000 - 240_000_000) * 2048 / 14336;
        assert_eq!(est_4k_peer, expected_4k_peer);
    }

    #[test]
    fn interpolated_prefill_duration_is_order_independent_for_same_kind_and_sibling() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make = |name: &str, kind: GraphKind, batch: usize, cap: usize| GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |kind: GraphKind, batch: usize, cap: usize, tokens: usize| ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position: 0,
                tokens,
            }],
            requires_feedback: true,
        };
        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming { gpu_ns, wall_ns: ns, queued: false, cold_graph_build: false, readiness: None }
        };

        let build = |prefill_first: bool, with_lo: bool| -> ActionCosts {
            let mut graphs = vec![
                make("p4096", GraphKind::Prefill, 1, 4096),
                make("t4096", GraphKind::TerminalPrefill, 1, 4096),
                make("d1", GraphKind::Decode, 1, 1),
            ];
            if prefill_first {
                graphs.push(make("p2048", GraphKind::Prefill, 1, 2048));
                graphs.push(make("t2048", GraphKind::TerminalPrefill, 1, 2048));
                graphs.push(make("p16384", GraphKind::Prefill, 1, 16384));
                graphs.push(make("t16384", GraphKind::TerminalPrefill, 1, 16384));
            } else {
                graphs.push(make("t2048", GraphKind::TerminalPrefill, 1, 2048));
                graphs.push(make("p2048", GraphKind::Prefill, 1, 2048));
                graphs.push(make("t16384", GraphKind::TerminalPrefill, 1, 16384));
                graphs.push(make("p16384", GraphKind::Prefill, 1, 16384));
            }
            let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
            costs.advance_to(1_000_000_000, 30_000_000_000);
            costs.observe(&step_for(GraphKind::Decode, 1, 1, 1), timing(18_000_000));
            costs.observe(&step_for(GraphKind::Prefill, 1, 16384, 16384), timing(1_312_000_000));
            costs.observe(
                &step_for(GraphKind::TerminalPrefill, 1, 16384, 16384),
                timing(1_200_000_000),
            );
            if with_lo {
                costs.observe(&step_for(GraphKind::Prefill, 1, 2048, 2048), timing(250_000_000));
                costs.observe(
                    &step_for(GraphKind::TerminalPrefill, 1, 2048, 2048),
                    timing(210_000_000),
                );
            }
            costs
        };

        let pf_no_lo = build(true, false);
        let tf_no_lo = build(false, false);
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(341_500_000)
        );
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            tf_no_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0)
        );
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            Some(313_500_000)
        );
        assert_eq!(
            pf_no_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            tf_no_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0)
        );

        let pf_with_lo = build(true, true);
        let tf_with_lo = build(false, true);
        let expected_p = 250_000_000 + (1_312_000_000 - 250_000_000) * 2048 / 14336;
        let expected_t = 210_000_000 + (1_200_000_000 - 210_000_000) * 2048 / 14336;
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(expected_p)
        );
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            tf_with_lo.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0)
        );
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            Some(expected_t)
        );
        assert_eq!(
            pf_with_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0),
            tf_with_lo.interpolated_prefill_duration(GraphKind::TerminalPrefill, 4096, 4096, 0)
        );
    }

    #[test]
    fn interpolated_prefill_duration_isolates_scored_prefill_and_clamps_non_monotonic_timings() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make = |name: &str, kind: GraphKind, batch: usize, cap: usize| GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |kind: GraphKind, batch: usize, cap: usize, tokens: usize| ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: batch,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position: 0,
                tokens,
            }],
            requires_feedback: true,
        };
        let timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming { gpu_ns, wall_ns: ns, queued: false, cold_graph_build: false, readiness: None }
        };

        let scored_graphs = vec![
            make("p2048", GraphKind::Prefill, 1, 2048),
            make("t2048", GraphKind::TerminalPrefill, 1, 2048),
            make("p16384", GraphKind::Prefill, 1, 16384),
            make("t16384", GraphKind::TerminalPrefill, 1, 16384),
            make("s2048", GraphKind::ScoredPrefill, 1, 2048),
            make("s4096", GraphKind::ScoredPrefill, 1, 4096),
            make("s16384", GraphKind::ScoredPrefill, 1, 16384),
            make("d1", GraphKind::Decode, 1, 1),
        ];
        let mut costs = ActionCosts::prepared(&scored_graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&step_for(GraphKind::Decode, 1, 1, 1), timing(18_000_000));
        costs.observe(&step_for(GraphKind::Prefill, 1, 2048, 2048), timing(200_000_000));
        costs.observe(&step_for(GraphKind::TerminalPrefill, 1, 2048, 2048), timing(210_000_000));
        costs.observe(&step_for(GraphKind::Prefill, 1, 16384, 16384), timing(1_300_000_000));
        costs.observe(&step_for(GraphKind::TerminalPrefill, 1, 16384, 16384), timing(1_310_000_000));
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 2048, 2048, 0), None);
        assert_eq!(costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 4096, 4096, 0), None);

        costs.observe(&step_for(GraphKind::ScoredPrefill, 1, 16384, 16384), timing(1_600_000_000));
        let expected_scored = 18_000_000 + (1_600_000_000 - 18_000_000) * 4096 / 16384;
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::ScoredPrefill, 4096, 4096, 0),
            Some(expected_scored)
        );

        let mono_graphs = vec![
            make("p2048", GraphKind::Prefill, 1, 2048),
            make("p4096", GraphKind::Prefill, 1, 4096),
            make("p16384", GraphKind::Prefill, 1, 16384),
            make("d1", GraphKind::Decode, 1, 1),
        ];
        let mut inverted = ActionCosts::prepared(&mono_graphs, 1).unwrap();
        inverted.advance_to(1_000_000_000, 30_000_000_000);
        inverted.observe(&step_for(GraphKind::Prefill, 1, 2048, 2048), timing(500_000_000));
        inverted.observe(&step_for(GraphKind::Prefill, 1, 16384, 16384), timing(300_000_000));
        assert_eq!(
            inverted.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(300_000_000)
        );

        let mut equal_peers = ActionCosts::prepared(&mono_graphs, 1).unwrap();
        equal_peers.advance_to(1_000_000_000, 30_000_000_000);
        equal_peers.observe(&step_for(GraphKind::Prefill, 1, 2048, 2048), timing(300_000_000));
        equal_peers.observe(&step_for(GraphKind::Prefill, 1, 16384, 16384), timing(300_000_000));
        assert_eq!(
            equal_peers.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(300_000_000)
        );

        let mut high_floor = ActionCosts::prepared(&mono_graphs, 1).unwrap();
        high_floor.advance_to(1_000_000_000, 30_000_000_000);
        high_floor.observe(&step_for(GraphKind::Decode, 1, 1, 1), timing(400_000_000));
        high_floor.observe(&step_for(GraphKind::Prefill, 1, 16384, 16384), timing(250_000_000));
        assert_eq!(
            high_floor.interpolated_prefill_duration(GraphKind::Prefill, 4096, 4096, 0),
            Some(250_000_000)
        );
    }

    #[test]
    fn mixed_cost_model_tracks_zero_fill_partial_fill_deep_context_and_peer_slope() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{MixedStep, RequestHandle, ScheduledLane};

        let make_test_timing = |ns: u64| {
            let mut gpu_ns = [None; 16];
            gpu_ns[0] = Some(ns);
            ExecutionTiming {
                gpu_ns,
                wall_ns: ns,
                queued: false,
                cold_graph_build: false,
                readiness: None,
            }
        };
        let make_mixed = |name: &str, batch: usize, width: usize, prefill: usize| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Mixed,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            prefill_capacity: prefill,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let mixed_step = |batch: usize,
                          width: usize,
                          prefill: usize,
                          prompt: Option<(usize, u64)>| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Mixed,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            mixed: Some(MixedStep {
                prefill_capacity: prefill,
                prefill_row: prompt.map(|_| 0),
                speculative: width > 1,
            }),
            lanes: match prompt {
                Some((tokens, start_position)) => vec![
                    ScheduledLane {
                        request: RequestHandle { slot: 0, generation: 1 },
                        start_position,
                        tokens,
                    },
                    ScheduledLane {
                        request: RequestHandle { slot: 1, generation: 1 },
                        start_position: 128,
                        tokens: width,
                    },
                ],
                None => vec![ScheduledLane {
                    request: RequestHandle { slot: 1, generation: 1 },
                    start_position: 128,
                    tokens: width,
                }],
            },
            requires_feedback: true,
        };

        let graphs = vec![
            make_mixed("m4-1-512", 4, 1, 512),
            make_mixed("m4-1-2048", 4, 1, 2048),
            make_mixed("m2-1-512", 2, 1, 512),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 30_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // Observe decode-only (work=0, 15 ms), full shallow prefill (2048 @ 0, 95 ms),
        // and deep-context full prefill (2048 @ 32768, 175 ms).
        costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
        costs.observe(&mixed_step(4, 1, 2048, Some((2048, 0))), make_test_timing(95_000_000));
        costs.observe(&mixed_step(4, 1, 2048, Some((2048, 32_768))), make_test_timing(175_000_000));

        // 50 consecutive decode-only or short-tail steps must not poison full-chunk predictions.
        for _ in 0..50 {
            costs.observe(&mixed_step(4, 1, 2048, None), make_test_timing(15_000_000));
            costs.observe(&mixed_step(4, 1, 2048, Some((256, 0))), make_test_timing(25_000_000));
        }
        let decode_only = costs.mixed_duration(4, 1, 2048, 0, 0).unwrap();
        let quarter_fill = costs.mixed_duration(4, 1, 2048, 512, 0).unwrap();
        let full_shallow = costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        let full_mid_ctx = costs.mixed_duration(4, 1, 2048, 2048, 16_384).unwrap();
        let full_deep = costs.mixed_duration(4, 1, 2048, 2048, 32_768).unwrap();
        assert!((decode_only as i64 - 15_000_000).abs() < 2_000_000, "decode_only={decode_only}");
        assert!((quarter_fill as i64 - 35_000_000).abs() < 3_000_000, "quarter={quarter_fill}");
        assert!((full_shallow as i64 - 95_000_000).abs() < 3_000_000, "shallow={full_shallow}");
        assert!((full_mid_ctx as i64 - 135_000_000).abs() < 3_000_000, "mid={full_mid_ctx}");
        assert!((full_deep as i64 - 175_000_000).abs() < 3_000_000, "deep={full_deep}");

        // ActionCosts::get routes Mixed steps through (work, start_position).
        assert_eq!(costs.get(&mixed_step(4, 1, 2048, None)), Some(decode_only));
        assert_eq!(costs.get(&mixed_step(4, 1, 2048, Some((2048, 32_768)))), Some(full_deep));

        // Smaller same-(batch, width) Mixed peer borrows per-token KV-context slope from 2048,
        // while a different-batch peer (batch=2) does not cross-borrow.
        costs.observe(&mixed_step(4, 1, 512, Some((512, 0))), make_test_timing(35_000_000));
        costs.observe(&mixed_step(2, 1, 512, Some((512, 0))), make_test_timing(30_000_000));
        let borrowed_512 = costs.mixed_duration(4, 1, 512, 512, 32_768).unwrap();
        let isolated_b2 = costs.mixed_duration(2, 1, 512, 512, 32_768).unwrap();
        assert!(
            (borrowed_512 as i64 - 55_000_000).abs() < 3_000_000,
            "same-(B,W) peer must borrow 20ms KV slope at 32k: {borrowed_512}"
        );
        assert_eq!(isolated_b2, 30_000_000, "different batch must not borrow slope");

        // Super-linear fill without a work==0 sample (NNLS clamps theta_0 = 0) must fall back
        // to t_at_umin for work==0 instead of returning 1 ns.
        costs.advance_to(1_000_000_000 + ttl + 1, ttl);
        costs.observe(&mixed_step(2, 1, 512, Some((128, 0))), make_test_timing(20_000_000));
        costs.observe(&mixed_step(2, 1, 512, Some((512, 0))), make_test_timing(90_000_000));
        let safe_zero = costs.mixed_duration(2, 1, 512, 0, 0).unwrap();
        assert!(
            safe_zero >= 20_000_000,
            "zero-intercept fit must not extrapolate work==0 below t_at_umin: {safe_zero}"
        );

        // Post-TTL single narrow positive tail (no zero_fill) applies bounded 4x upward floor.
        costs.advance_to(1_000_000_000 + 2 * ttl + 2, ttl);
        costs.observe(&mixed_step(4, 1, 2048, Some((128, 0))), make_test_timing(20_000_000));
        let guarded = costs.mixed_duration(4, 1, 2048, 2048, 0).unwrap();
        assert_eq!(guarded, 80_000_000);
    }

    #[test]
    fn cold_graph_build_excludes_wall_and_skew_from_prefill_cost_model() {
        use crate::execution::ExecutionTiming;
        use crate::scheduler::{RequestHandle, ScheduledLane};

        let make_prefill = |name: &str, cap: usize| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: 1,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |cap: usize, tokens: usize, start_position: u64| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens,
            }],
            requires_feedback: true,
        };

        let graphs = vec![make_prefill("p12288", 12288), make_prefill("p18432", 18432)];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = 60_000_000_000u64;
        costs.advance_to(1_000_000_000, ttl);

        // Cold discovery with asymmetric TP3 instantiate skew:
        // Rank 0 finished instantiate early and stalled at collective (405 ms),
        // Rank 2 finished instantiate last and measured actual GPU execution (360 ms),
        // wall_ns includes full 50 ms cold build (410 ms).
        let mut cold_gpu = [None; 16];
        cold_gpu[0] = Some(405_000_000);
        cold_gpu[1] = Some(382_000_000);
        cold_gpu[2] = Some(360_000_000);
        let cold_timing = ExecutionTiming {
            gpu_ns: cold_gpu,
            wall_ns: 410_000_000,
            queued: false,
            cold_graph_build: true,
            readiness: None,
        };
        // observed_duration_ns must exclude cold wall_ns AND cross-rank skew.
        assert_eq!(super::observed_duration_ns(cold_timing), Some(360_000_000));
        costs.observe(&step_for(18432, 18432, 0), cold_timing);
        assert_eq!(
            costs.prefill_duration(GraphKind::Prefill, 18432, 18432, 0),
            Some(360_000_000),
            "cold discovery must use skew-free gpu_ns.min()"
        );

        // Once warm and fresh, a subsequent cold rebuild (e.g. after cache eviction) must NOT
        // perturb the fresh steady-state PrefillCostModel even if all ranks measure higher.
        let mut hot_evict_gpu = [None; 16];
        hot_evict_gpu[0] = Some(450_000_000);
        hot_evict_gpu[1] = Some(440_000_000);
        hot_evict_gpu[2] = Some(430_000_000);
        let rebuild_timing = ExecutionTiming {
            gpu_ns: hot_evict_gpu,
            wall_ns: 490_000_000,
            queued: false,
            cold_graph_build: true,
            readiness: None,
        };
        costs.observe(&step_for(18432, 18432, 0), rebuild_timing);
        assert_eq!(
            costs.prefill_duration(GraphKind::Prefill, 18432, 18432, 0),
            Some(360_000_000),
            "fresh steady-state prefill cost must ignore subsequent cold rebuilds"
        );
    }

    fn speculative_graph(width: usize) -> GraphDescriptor {
        GraphDescriptor {
            name: format!("b1w{width}"),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: width - 1,
            draft_tokens: width - 1,
            handle: width,
            batch_capacity: 1,
            token_capacity: width,
            packed_token_capacity: width,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }
    }

    fn speculative_step(width: usize) -> ScheduledStep {
        ScheduledStep {
            draft_tokens: width - 1,
            kind: GraphKind::Speculative,
            batch_capacity: 1,
            token_capacity: width,
            packed_token_capacity: width,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        }
    }

    fn gpu_timing(ns: u64) -> crate::execution::ExecutionTiming {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        crate::execution::ExecutionTiming { gpu_ns, ..Default::default() }
    }

    #[test]
    fn cold_start_spike_on_wider_packed_widths_triggers_early_stale_refresh() {
        const MS: u64 = 1_000_000;
        let graphs: Vec<_> = [1, 2, 4, 8].into_iter().map(speculative_graph).collect();
        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        let ttl = super::super::PolicyConfig::default().estimate_ttl_ns;
        let key = |w| super::Key::from_step(&speculative_step(w));

        // Cold discovery: wider widths execute first while caches and clocks are cold.
        costs.advance_to(85 * MS, ttl);
        costs.observe(&speculative_step(8), gpu_timing(85 * MS));
        costs.advance_to(140 * MS, ttl);
        costs.observe(&speculative_step(4), gpu_timing(55 * MS));
        costs.advance_to(175 * MS, ttl);
        costs.observe(&speculative_step(2), gpu_timing(35 * MS));
        costs.advance_to(206 * MS, ttl);
        costs.observe(&speculative_step(1), gpu_timing(31 * MS));

        // Second replay confirms warm width-2 duration and marks cold single-sample
        // wider siblings stale immediately while retaining their costs for ranking.
        costs.advance_to(239 * MS, ttl);
        costs.observe(&speculative_step(2), gpu_timing(33 * MS));
        assert_eq!(costs.get(&speculative_step(2)), Some(34 * MS));
        assert_eq!(costs.get(&speculative_step(1)), Some(31 * MS));
        assert_eq!(costs.get(&speculative_step(4)), Some(55 * MS));
        assert_eq!(costs.get(&speculative_step(8)), Some(85 * MS));
        assert!(costs.is_fresh(key(1)));
        assert!(costs.is_fresh(key(2)));
        assert!(!costs.is_fresh(key(4)));
        assert!(!costs.is_fresh(key(8)));
        let stale: Vec<_> = costs.stale_keys().collect();
        assert!(stale.contains(&key(4)) && stale.contains(&key(8)));

        // Warm refresh replaces the stale cold spikes directly without averaging.
        costs.advance_to(276 * MS, ttl);
        costs.observe(&speculative_step(8), gpu_timing(37 * MS));
        costs.advance_to(310 * MS, ttl);
        costs.observe(&speculative_step(4), gpu_timing(34 * MS));
        assert_eq!(costs.get(&speculative_step(8)), Some(37 * MS));
        assert_eq!(costs.get(&speculative_step(4)), Some(34 * MS));
        assert!(costs.is_fresh(key(8)));
        assert!(costs.is_fresh(key(4)));
        assert_eq!(costs.packed_round_duration(1, 8), Some(37 * MS));
        assert_eq!(costs.packed_round_duration(1, 4), Some(34 * MS));

        // Direct follow-up on a single-sample cold spike drops the cold sample immediately.
        let mut single = ActionCosts::prepared(&[speculative_graph(8)], 8).unwrap();
        single.advance_to(85 * MS, ttl);
        single.observe(&speculative_step(8), gpu_timing(85 * MS));
        single.advance_to(122 * MS, ttl);
        single.observe(&speculative_step(8), gpu_timing(37 * MS));
        assert_eq!(single.get(&speculative_step(8)), Some(37 * MS));
    }

    #[test]
    fn warm_siblings_and_confirmed_slow_widths_stay_stable_without_rechecking() {
        const MS: u64 = 1_000_000;
        let graphs: Vec<_> = [1, 2, 4, 8].into_iter().map(speculative_graph).collect();
        let ttl = super::super::PolicyConfig::default().estimate_ttl_ns;
        let key = |w| super::Key::from_step(&speculative_step(w));

        // Already-warm widths within 1.25x remain fresh without triggering refresh.
        let mut warm = ActionCosts::prepared(&graphs, 8).unwrap();
        warm.advance_to(37 * MS, ttl);
        warm.observe(&speculative_step(8), gpu_timing(37 * MS));
        warm.advance_to(71 * MS, ttl);
        warm.observe(&speculative_step(4), gpu_timing(34 * MS));
        warm.advance_to(104 * MS, ttl);
        warm.observe(&speculative_step(2), gpu_timing(33 * MS));
        warm.advance_to(135 * MS, ttl);
        warm.observe(&speculative_step(1), gpu_timing(31 * MS));
        warm.advance_to(168 * MS, ttl);
        warm.observe(&speculative_step(2), gpu_timing(33 * MS));
        assert!(warm.is_fresh(key(8)));
        assert!(warm.is_fresh(key(4)));
        assert_eq!(warm.get(&speculative_step(8)), Some(37 * MS));
        assert_eq!(warm.get(&speculative_step(4)), Some(34 * MS));

        // A genuinely slow wider width is marked stale at most once per freshness epoch,
        // then stays fresh and stable under repeated warm replays of narrower widths.
        let mut slow = ActionCosts::prepared(&graphs, 8).unwrap();
        slow.advance_to(85 * MS, ttl);
        slow.observe(&speculative_step(8), gpu_timing(85 * MS));
        slow.advance_to(120 * MS, ttl);
        slow.observe(&speculative_step(2), gpu_timing(35 * MS));
        slow.advance_to(153 * MS, ttl);
        slow.observe(&speculative_step(2), gpu_timing(33 * MS));
        assert!(!slow.is_fresh(key(8)));
        assert_eq!(slow.get(&speculative_step(8)), Some(85 * MS));

        // Refresh confirms 85 ms is genuine; subsequent warm replays keep width 8 fresh.
        slow.advance_to(238 * MS, ttl);
        slow.observe(&speculative_step(8), gpu_timing(85 * MS));
        assert!(slow.is_fresh(key(8)));
        assert_eq!(slow.get(&speculative_step(8)), Some(85 * MS));
        for i in 1..=20u64 {
            slow.advance_to((238 + i * 33) * MS, ttl);
            slow.observe(&speculative_step(2), gpu_timing(33 * MS));
            assert!(slow.is_fresh(key(8)));
            assert_eq!(slow.get(&speculative_step(8)), Some(85 * MS));
        }
    }

    #[test]
    fn confirmed_narrower_sibling_marked_stale_when_wider_sibling_is_substantially_faster() {
        const MS: u64 = 1_000_000;
        let graphs: Vec<_> = [1, 2, 4, 8].into_iter().map(speculative_graph).collect();
        let ttl = super::super::PolicyConfig::default().estimate_ttl_ns;
        let key = |w| super::Key::from_step(&speculative_step(w));

        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        // Confirm narrower width 2 at 30 ms on an earlier heavier workload.
        costs.advance_to(30 * MS, ttl);
        costs.observe(&speculative_step(2), gpu_timing(30 * MS));
        costs.advance_to(60 * MS, ttl);
        costs.observe(&speculative_step(2), gpu_timing(30 * MS));
        assert!(costs.is_fresh(key(2)));
        assert_eq!(costs.get(&speculative_step(2)), Some(30 * MS));

        // Wider width 4 confirms at 25 ms (>2% faster than width 2's 30 ms):
        // width 2 is marked stale AND immediately upper-bound clamped to 25 ms.
        costs.advance_to(85 * MS, ttl);
        costs.observe(&speculative_step(4), gpu_timing(25 * MS));
        costs.advance_to(110 * MS, ttl);
        costs.observe(&speculative_step(4), gpu_timing(25 * MS));
        assert!(!costs.is_fresh(key(2)));
        assert_eq!(costs.get(&speculative_step(2)), Some(25 * MS));

        // Refresh replaces width 2's stale cost with the current 21 ms measurement.
        costs.advance_to(131 * MS, ttl);
        costs.observe(&speculative_step(2), gpu_timing(21 * MS));
        assert!(costs.is_fresh(key(2)));
        assert_eq!(costs.get(&speculative_step(2)), Some(21 * MS));
    }

    #[test]
    fn monotonic_smoothing_on_save_and_load_eliminates_inversions_and_preserves_zeros() {
        const MS: u64 = 1_000_000;
        let make_packed = |batch, packed| GraphDescriptor {
            name: format!("b{batch}w6p{packed}"),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: 5,
            draft_tokens: 5,
            handle: packed,
            batch_capacity: batch,
            token_capacity: 6,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let make_prefill = |cap| GraphDescriptor {
            name: format!("p{cap}"),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: cap,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let graphs = vec![
            make_packed(16, 17),
            make_packed(16, 32),
            make_packed(16, 47),
            make_packed(16, 64),
            make_packed(16, 96),
            make_prefill(4096),
            make_prefill(8192),
            make_prefill(18432),
        ];
        let mut source = ActionCosts::prepared(&graphs, 8).unwrap();
        // Inject an inverted curve directly (e.g. p17=19ms, p32=0 unmeasured, p47=16ms, p64=18ms, p96=15ms).
        source.entries[0].1.nanos = 19 * MS;
        source.entries[1].1.nanos = 0;
        source.entries[2].1.nanos = 16 * MS;
        source.entries[3].1.nanos = 18 * MS;
        source.entries[4].1.nanos = 15 * MS;
        source.entries[5].1.nanos = 220 * MS;
        source.entries[6].1.nanos = 0;
        source.entries[7].1.nanos = 180 * MS;

        let saved = source.retained_durations();
        let saved_map: std::collections::HashMap<_, _> = saved.iter().cloned().collect();
        assert_eq!(saved_map["Speculative:16:5:6:0:17"], 15 * MS);
        assert_eq!(saved_map["Speculative:16:5:6:0:32"], 0);
        assert_eq!(saved_map["Speculative:16:5:6:0:47"], 15 * MS);
        assert_eq!(saved_map["Speculative:16:5:6:0:64"], 15 * MS);
        assert_eq!(saved_map["Speculative:16:5:6:0:96"], 15 * MS);
        assert_eq!(saved_map["Prefill:1:0:4096:0:0"], 180 * MS);
        assert_eq!(saved_map["Prefill:1:0:8192:0:0"], 0);
        assert_eq!(saved_map["Prefill:1:0:18432:0:0"], 180 * MS);

        // Restoring a non-monotonic on-disk cache file must also clamp inversions on load.
        let mut raw_inverted = saved.clone();
        for (k, v) in &mut raw_inverted {
            match k.as_str() {
                "Speculative:16:5:6:0:17" => *v = 21 * MS,
                "Speculative:16:5:6:0:47" => *v = 14 * MS,
                "Speculative:16:5:6:0:64" => *v = 17 * MS,
                "Speculative:16:5:6:0:96" => *v = 16 * MS,
                "Prefill:1:0:4096:0:0" => *v = 250 * MS,
                "Prefill:1:0:18432:0:0" => *v = 190 * MS,
                _ => {}
            }
        }
        let mut dest = ActionCosts::prepared(&graphs, 8).unwrap();
        assert_eq!(dest.restore_durations(&raw_inverted).unwrap(), 6);
        assert_eq!(dest.duration_key(dest.entries[0].0), Some(14 * MS));
        assert_eq!(dest.duration_key(dest.entries[1].0), Some(0));
        assert_eq!(dest.duration_key(dest.entries[2].0), Some(14 * MS));
        assert_eq!(dest.duration_key(dest.entries[3].0), Some(16 * MS));
        assert_eq!(dest.duration_key(dest.entries[4].0), Some(16 * MS));
        assert_eq!(dest.prefill_duration(GraphKind::Prefill, 4096, 4096, 0), Some(190 * MS));
        assert_eq!(dest.prefill_duration(GraphKind::Prefill, 8192, 8192, 0), Some(0));
        assert_eq!(dest.prefill_duration(GraphKind::Prefill, 18432, 18432, 0), Some(190 * MS));
    }

    #[test]
    fn speculative_two_bin_context_stratification_and_two_percent_clamp() {
        use crate::scheduler::{RequestHandle, ScheduledLane};
        const MS: u64 = 1_000_000;
        let graphs: Vec<_> = [1, 2, 4, 8].into_iter().map(speculative_graph).collect();
        let ttl = super::super::PolicyConfig::default().estimate_ttl_ns;
        let step_at = |width: usize, start_position: u64| ScheduledStep {
            draft_tokens: width - 1,
            kind: GraphKind::Speculative,
            batch_capacity: 1,
            token_capacity: width,
            packed_token_capacity: width,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens: width,
            }],
            requires_feedback: false,
        };
        let key = |w| super::Key::from_step(&speculative_step(w));

        let mut costs = ActionCosts::prepared(&graphs, 8).unwrap();
        // Shallow (<64K) baseline: w2 = 12ms, w4 = 14ms, w8 = 16ms.
        costs.advance_to(10 * MS, ttl);
        for _ in 0..2 {
            costs.observe(&step_at(2, 16_384), gpu_timing(12 * MS));
            costs.observe(&step_at(4, 16_384), gpu_timing(14 * MS));
            costs.observe(&step_at(8, 16_384), gpu_timing(16 * MS));
        }

        // Deep (>=64K) 128K observation on w2 = 25ms must stay in deep bin, NOT poison
        // shallow queries or persisted baseline!
        costs.advance_to(50 * MS, ttl);
        costs.observe(&step_at(2, 131_072), gpu_timing(25 * MS));
        costs.observe(&step_at(2, 131_072), gpu_timing(25 * MS));
        assert_eq!(costs.get(&step_at(2, 16_384)), Some(12 * MS));
        assert_eq!(costs.get(&step_at(2, 131_072)), Some(25 * MS));

        // Persisted durations must save shallow baseline (12ms, 14ms, 16ms) rather than 25ms.
        let saved: std::collections::HashMap<_, _> =
            costs.retained_durations().into_iter().collect();
        assert_eq!(saved["Speculative:1:1:2:0:2"], 12 * MS);
        assert_eq!(saved["Speculative:1:3:4:0:4"], 14 * MS);
        assert_eq!(saved["Speculative:1:7:8:0:8"], 16 * MS);

        // Verify tightened >2% threshold (*50 > *51) with immediate upper-bound clamping:
        // w4 confirmed at 14.0ms, then w8 confirms at 13.5ms (14.0/13.5 = +3.7% > 2%).
        costs.advance_to(100 * MS, ttl);
        costs.observe(&step_at(8, 16_384), gpu_timing(13_500_000));
        costs.observe(&step_at(8, 16_384), gpu_timing(13_500_000));
        costs.observe(&step_at(8, 16_384), gpu_timing(13_500_000));
        assert!(!costs.is_fresh(key(4)), "w4 (+3.7% > 2%) must be marked stale");
        assert_eq!(
            costs.get(&step_at(4, 16_384)),
            Some(13_500_000),
            "stale narrower sibling must be immediately upper-bound clamped"
        );
    }

    #[test]
    fn deep_only_prefill_back_projects_to_zero_context_on_persistence() {
        use crate::scheduler::{RequestHandle, ScheduledLane};
        const MS: u64 = 1_000_000;
        let make_prefill = |kind, cap: usize| GraphDescriptor {
            name: format!("{kind:?}{cap}"),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: cap,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step = |kind, cap: usize, work: usize, start_position: u64| ScheduledStep {
            draft_tokens: 0,
            kind,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens: work,
            }],
            requires_feedback: true,
        };
        let graphs = vec![
            make_prefill(GraphKind::Prefill, 4096),
            make_prefill(GraphKind::Prefill, 18432),
            make_prefill(GraphKind::TerminalPrefill, 4096),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = super::super::PolicyConfig::default().estimate_ttl_ns;
        costs.advance_to(10 * MS, ttl);

        // Large peer observes shallow (start=0 -> 400ms) and deep (start=131072 -> 800ms),
        // establishing a 400ms context delta over h=32 (12.5ms per 4K ctx for 18432 tokens).
        costs.observe(&step(GraphKind::Prefill, 18432, 18432, 0), gpu_timing(400 * MS));
        costs.observe(&step(GraphKind::Prefill, 18432, 18432, 131_072), gpu_timing(800 * MS));

        // Smaller Prefill(4096) and TerminalPrefill(4096) ONLY observe deep context (131072) at 200ms.
        // Borrowed shift for 4096 tokens at h=32 is 400ms * (4096 / 18432) ~= 88.89ms,
        // so back-projected h=0 persistence must be ~111.1ms instead of raw 200ms.
        costs.observe(&step(GraphKind::Prefill, 4096, 4096, 131_072), gpu_timing(200 * MS));
        costs.observe(
            &step(GraphKind::TerminalPrefill, 4096, 4096, 131_072),
            gpu_timing(200 * MS),
        );

        let saved: std::collections::HashMap<_, _> =
            costs.retained_durations().into_iter().collect();
        let p4096 = saved["Prefill:1:0:4096:0:0"];
        let tp4096 = saved["TerminalPrefill:1:0:4096:0:0"];
        let p18432 = saved["Prefill:1:0:18432:0:0"];
        assert!(
            (p4096 as i64 - 111_111_111).abs() < 3 * MS as i64,
            "deep-only Prefill(4096) must back-project to h=0 (~111ms), got {p4096}"
        );
        assert!(
            (tp4096 as i64 - 111_111_111).abs() < 3 * MS as i64,
            "deep-only TerminalPrefill(4096) must back-project to h=0 (~111ms), got {tp4096}"
        );
        assert!(
            (p18432 as i64 - 400 * MS as i64).abs() < 3 * MS as i64,
            "Prefill(18432) h=0 must remain ~400ms, got {p18432}"
        );
    }

    #[test]
    fn speculative_two_bin_isolation_prevents_bin1_leak_and_tracks_revision() {
        use crate::scheduler::{RequestHandle, ScheduledLane};
        const MS: u64 = 1_000_000;
        let graphs = vec![speculative_graph(6)];
        let mut costs = ActionCosts::prepared(&graphs, 6).unwrap();
        let ttl = super::super::PolicyConfig::default().estimate_ttl_ns;
        let step_at = |start_position: u64| ScheduledStep {
            draft_tokens: 5,
            kind: GraphKind::Speculative,
            batch_capacity: 1,
            token_capacity: 6,
            packed_token_capacity: 6,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle {
                    slot: 0,
                    generation: 1,
                },
                start_position,
                tokens: 6,
            }],
            requires_feedback: true,
        };

        let rev0 = costs.cost_revision();
        assert_eq!(rev0, 0);

        // Observe bin 0 (shallow context < 65536) at 10 ms.
        costs.advance_to(100 * MS, ttl);
        costs.observe(&step_at(1024), gpu_timing(10 * MS));
        let rev1 = costs.cost_revision();
        assert!(rev1 > rev0, "initial observation must bump cost_revision");
        assert_eq!(costs.get(&step_at(1024)), Some(10 * MS));
        assert_eq!(costs.packed_round_duration(1, 6), Some(10 * MS));

        // Observe bin 1 (deep context >= 65536) at 18 ms.
        // Wave 31 FC-M2: bin-1 observation MUST bump cost_revision, update bin 1,
        // and MUST NOT overwrite bin-0 `estimate.nanos` or leak into `packed_round_shapes`!
        costs.advance_to(150 * MS, ttl);
        costs.observe(&step_at(65_536), gpu_timing(18 * MS));
        let rev2 = costs.cost_revision();
        assert!(rev2 > rev1, "bin-1 update must bump cost_revision");
        assert_eq!(costs.get(&step_at(1024)), Some(10 * MS));
        assert_eq!(costs.get(&step_at(65_536)), Some(18 * MS));
        assert_eq!(costs.packed_round_duration(1, 6), Some(10 * MS));
        let shape_nanos = costs
            .packed_round_shapes()
            .find(|s| s.batch == 1 && s.width == 6)
            .unwrap()
            .nanos;
        assert_eq!(
            shape_nanos,
            10 * MS,
            "bin-1 timing must not leak into bin-0 estimate.nanos / packed_round_shapes"
        );

        // Cold graph build check uses per-bin freshness: with bin 0 fresh and bin 1 fresh,
        // observing bin 1 again with a huge cold_graph_build spike must NOT overwrite bin 1 or bin 0.
        let mut spike = gpu_timing(200 * MS);
        spike.wall_ns = 200 * MS;
        spike.cold_graph_build = true;
        costs.advance_to(160 * MS, ttl);
        costs.observe(&step_at(65_536), spike);
        assert_eq!(costs.get(&step_at(65_536)), Some(18 * MS));
        assert_eq!(costs.get(&step_at(1024)), Some(10 * MS));

        // Subsequent bin-0 EMA update still advances cost_revision.
        costs.advance_to(170 * MS, ttl);
        costs.observe(&step_at(1024), gpu_timing(12 * MS));
        assert!(
            costs.cost_revision() > rev2,
            "EMA refinement on already-measured graph must bump cost_revision"
        );
    }

    #[test]
    fn speculative_packed_round_bin_routing_and_cross_bin_clamping() {
        use crate::scheduler::{RequestHandle, ScheduledLane};
        const MS: u64 = 1_000_000;
        let packed_graph = |packed: usize| GraphDescriptor {
            name: format!("spec16_p{packed}"),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 5,
            handle: packed,
            batch_capacity: 16,
            token_capacity: 6,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let graphs = vec![packed_graph(36), packed_graph(41), packed_graph(55)];
        let step = |packed: usize, start_position: u64| ScheduledStep {
            draft_tokens: 5,
            kind: GraphKind::Speculative,
            batch_capacity: 16,
            token_capacity: 6,
            packed_token_capacity: packed,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position,
                tokens: 6,
            }],
            requires_feedback: true,
        };
        let ttl = super::super::PolicyConfig::default().estimate_ttl_ns;

        let mut costs = ActionCosts::prepared(&graphs, 6).unwrap();
        costs.advance_to(10 * MS, ttl);

        // Observe P=41 and P=55 at bin 0 (<64K): 15ms and 18ms (confirmed by 2 samples).
        costs.observe(&step(41, 32_768), gpu_timing(15 * MS));
        costs.observe(&step(41, 32_768), gpu_timing(15 * MS));
        costs.observe(&step(55, 32_768), gpu_timing(18 * MS));
        costs.observe(&step(55, 32_768), gpu_timing(18 * MS));

        // Now shift to bin 1 (>=64K): P=41 measures 17ms, P=55 measures 21ms,
        // and P=36 (never seen at bin 0!) measures 16.5ms.
        costs.advance_to(20 * MS, ttl);
        costs.observe(&step(41, 131_072), gpu_timing(17 * MS));
        costs.observe(&step(41, 131_072), gpu_timing(17 * MS));
        costs.observe(&step(55, 131_072), gpu_timing(21 * MS));
        costs.observe(&step(55, 131_072), gpu_timing(21 * MS));
        costs.observe(&step(36, 131_072), gpu_timing(16_500_000));
        costs.observe(&step(36, 131_072), gpu_timing(16_500_000));

        // Bin-aware packed_round_shapes_for_bin returns true 128K timings for bin 1
        // while keeping bin 0 anchored to 32K timings.
        let shape_ns = |c: &ActionCosts, bin: usize, packed: usize| {
            c.packed_round_shapes_for_bin(bin)
                .find(|s| s.batch == 16 && s.tokens == packed)
                .unwrap()
                .nanos
        };
        assert_eq!(shape_ns(&costs, 0, 41), 15 * MS);
        assert_eq!(shape_ns(&costs, 0, 55), 18 * MS);
        assert_eq!(shape_ns(&costs, 1, 41), 17 * MS);
        assert_eq!(shape_ns(&costs, 1, 55), 21 * MS);
        assert_eq!(shape_ns(&costs, 1, 36), 16_500_000);
        assert_eq!(costs.packed_round_duration_for_bin(0, 16, 6), Some(15 * MS));
        assert_eq!(costs.packed_round_duration_for_bin(1, 16, 6), Some(16_500_000));

        // P=36 was only observed at bin 1, so it is marked stale for bin 0,
        // and confirming wider P=41 at bin 0 (15ms) must clamp narrower P=36's bin-0
        // fallback down from 16.5ms to 15ms without disturbing P=36's bin-1 timing!
        costs.advance_to(30 * MS, ttl);
        costs.observe(&step(41, 32_768), gpu_timing(15 * MS));
        assert_eq!(
            shape_ns(&costs, 0, 36),
            15 * MS,
            "confirming wider P=41 at bin 0 must clamp narrower bin-1-only P=36 in bin 0"
        );
        assert_eq!(
            shape_ns(&costs, 1, 36),
            16_500_000,
            "bin-0 clamping must not corrupt P=36 bin-1 timing"
        );
        let key36 = super::Key::from_step(&step(36, 32_768));
        assert!(
            costs.stale_keys_for_spec_bin(0).any(|k| k == key36),
            "clamped bin-1-only sibling must remain stale for bin 0 refresh"
        );
        assert!(
            !costs.stale_keys_for_spec_bin(1).any(|k| k == key36),
            "fresh bin-1 entry must not be reported stale in bin 1"
        );
        assert!(!costs.is_fresh_for_step(&step(36, 32_768), key36));
        assert!(costs.is_fresh_for_step(&step(36, 131_072), key36));
        assert!(costs.stale_keys_any_bin().any(|k| k == key36));

        // Confirming wider P=55 at bin 1 with faster duration than narrower P=41 at bin 1
        // marks P=41 stale in bin 1 while leaving P=41 fresh in bin 0; `is_fresh_for_step`
        // must match `stale_keys_any_bin` so bin-1 RefreshStart validation accepts it.
        costs.advance_to(35 * MS, ttl);
        for _ in 0..3 {
            costs.observe(&step(55, 131_072), gpu_timing(16 * MS));
        }
        let key41 = super::Key::from_step(&step(41, 131_072));
        assert!(costs.is_fresh_for_step(&step(41, 32_768), key41));
        assert!(!costs.is_fresh_for_step(&step(41, 131_072), key41));
        assert!(costs.stale_keys_any_bin().any(|k| k == key41));

        // Restoring saved bin-0 priors and then observing bin 1 must keep the restored
        // shallow prior intact in bin 0 while updating bin 1 cleanly.
        let saved = costs.retained_durations();
        let mut restored = ActionCosts::prepared(&graphs, 6).unwrap();
        restored.restore_durations(&saved).unwrap();
        restored.advance_to(40 * MS, ttl);
        restored.observe(&step(41, 131_072), gpu_timing(17_500_000));
        assert_eq!(
            shape_ns(&restored, 0, 41),
            15 * MS,
            "bin-1 observation must not overwrite restored bin-0 prior"
        );
        assert_eq!(
            shape_ns(&restored, 1, 41),
            17_500_000,
            "bin-1 observation must populate packed_round_shapes_for_bin(1)"
        );
    }

    #[test]
    fn active_age_cold_seed_discovery_and_upward_prefill_secant() {
        use crate::scheduler::{RequestHandle, ScheduledLane};
        const MS: u64 = 1_000_000;
        let make_graph = |kind, cap: usize| GraphDescriptor {
            name: format!("{kind:?}{cap}"),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            handle: cap,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let graphs = vec![
            make_graph(GraphKind::Decode, 1),
            make_graph(GraphKind::Prefill, 256),
            make_graph(GraphKind::Prefill, 512),
            make_graph(GraphKind::Prefill, 1024),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        let ttl = super::super::PolicyConfig::default().estimate_ttl_ns;
        costs.advance_to(10 * MS, ttl);

        assert!(!costs.has_measured_decode());
        let avail0 = costs.prefill_discovery_availability();
        assert!(!avail0.has_measured_decode);
        assert!(!avail0.has_measured_prefill_peer(GraphKind::Prefill));

        // Observe Decode(1) and two smaller prefill buckets (256 -> 20ms, 512 -> 36ms).
        let decode_step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Decode,
            batch_capacity: 1,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle {
                    slot: 0,
                    generation: 1,
                },
                start_position: 0,
                tokens: 1,
            }],
            requires_feedback: true,
        };
        let prefill_step = |cap: usize| ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle {
                    slot: 0,
                    generation: 1,
                },
                start_position: 0,
                tokens: cap,
            }],
            requires_feedback: true,
        };
        costs.observe(&decode_step, gpu_timing(5 * MS));
        costs.observe(&prefill_step(256), gpu_timing(20 * MS));
        costs.observe(&prefill_step(512), gpu_timing(36 * MS));

        assert!(costs.has_measured_decode());
        let avail1 = costs.prefill_discovery_availability();
        assert!(avail1.has_measured_decode);
        assert!(avail1.has_measured_prefill_peer(GraphKind::Prefill));

        // Upward secant extrapolation from (256->20ms, 512->36ms) to unmeasured 1024:
        // slope = (36 - 20) / 256 = 16/256 ms/tok -> at 1024: 36 + 512 * (16/256) = 68ms.
        let est1024 = costs
            .interpolated_prefill_duration(GraphKind::Prefill, 1024, 1024, 0)
            .expect("upward secant must estimate larger unmeasured prefill");
        assert!(
            (est1024 as i64 - 68 * MS as i64).abs() <= MS as i64,
            "expected upward secant ~68ms for Prefill(1024), got {est1024}"
        );
    }

    #[test]
    fn wave31_3_seeded_bin1_confirmation_respects_hysteresis_and_bin_aware_refresh_order() {
        use crate::scheduler::{RequestHandle, ScheduledLane};
        use super::{Key, ObservationState};
        const MS: u64 = 1_000_000;
        let make_spec_graph = |packed: usize| GraphDescriptor {
            name: format!("spec4x6p{packed}"),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 5,
            handle: packed,
            batch_capacity: 4,
            token_capacity: 6,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let graphs = vec![make_spec_graph(10), make_spec_graph(16)];
        let mut costs = ActionCosts::prepared(&graphs, 6).unwrap();
        let k10 = Key {
            kind: GraphKind::Speculative,
            batch: 4,
            tokens: 6,
            packed: 10,
            drafts: 5,
            prefill: 0,
        };
        let k16 = Key {
            kind: GraphKind::Speculative,
            batch: 4,
            tokens: 6,
            packed: 16,
            drafts: 5,
            prefill: 0,
        };
        let ttl = 60 * 1_000_000_000u64;
        costs.advance_to(10 * 1_000_000_000, ttl);
        // Restore shallow-context priors (`seeded = true`).
        costs
            .restore_durations(&[
                (ActionCosts::persistent_key(k10), 8 * MS),
                (ActionCosts::persistent_key(k16), 9 * MS),
            ])
            .unwrap();

        let make_spec_step = |packed: usize, start_pos: u64| ScheduledStep {
            draft_tokens: 5,
            kind: GraphKind::Speculative,
            batch_capacity: 4,
            token_capacity: 6,
            packed_token_capacity: packed,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle {
                    slot: 0,
                    generation: 1,
                },
                start_position: start_pos,
                tokens: 1,
            }],
            requires_feedback: true,
        };

        // Confirm narrow sibling k10 in deep bin 1 (>=64K) at 10.0ms (two samples -> Confirmed).
        // `seeded` remains true for bin 0, but `spec_bin_nanos[1] == 10.0ms` is live-confirmed.
        costs.observe(&make_spec_step(10, 80_000), gpu_timing(10 * MS));
        costs.observe(&make_spec_step(10, 80_000), gpu_timing(10 * MS));
        // Confirm wider sibling k16 in bin 1 at 9.9ms (1% faster — within the 2% hysteresis band!).
        costs.observe(&make_spec_step(16, 80_000), gpu_timing(9_900_000));
        costs.observe(&make_spec_step(16, 80_000), gpu_timing(9_900_000));
        let est10 = costs.entry(k10).unwrap();
        assert_eq!(
            est10.spec_bin_nanos[1],
            10 * MS,
            "live bin-1 confirmed entry within 2% hysteresis must NOT be clamped by seeded branch"
        );
        assert_eq!(est10.spec_bin_state[1], ObservationState::Confirmed);

        // Now confirm wider sibling k16 at 9.0ms (>2% faster, 3 samples so 5-sample median = 9.0ms)
        // -> narrow sibling k10 MUST clamp to 9.0ms and go stale.
        costs.observe(&make_spec_step(16, 80_000), gpu_timing(9 * MS));
        costs.observe(&make_spec_step(16, 80_000), gpu_timing(9 * MS));
        costs.observe(&make_spec_step(16, 80_000), gpu_timing(9 * MS));
        let est10_after = costs.entry(k10).unwrap();
        assert_eq!(est10_after.spec_bin_nanos[1], 9 * MS);
        assert_eq!(
            est10_after.spec_bin_state[1],
            ObservationState::StaleSingleSample
        );

        // Advance time so bin 1 goes stale (`observed_at = 10s`, `now = 100s`, `ttl = 60s`),
        // then observe bin 0 freshly at `now = 100s`. `refresh_order` must reflect stale bin 1 (10s),
        // NOT fresh bin 0 (100s).
        costs.advance_to(100 * 1_000_000_000, ttl);
        costs.observe(&make_spec_step(16, 1_024), gpu_timing(8 * MS));
        assert_eq!(
            costs.refresh_order(k16),
            10 * 1_000_000_000,
            "refresh_order must return stale bin-1 timestamp rather than fresh bin-0 observed_at_ns"
        );
    }

    #[test]
    fn wave31_4_expired_bin1_clamp_preserves_seeded_shallow_prior() {
        use crate::scheduler::{RequestHandle, ScheduledLane};
        use super::{Key, ObservationState};
        const MS: u64 = 1_000_000;
        let make_spec_graph = |packed: usize| GraphDescriptor {
            name: format!("spec4x6p{packed}"),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 5,
            handle: packed,
            batch_capacity: 4,
            token_capacity: 6,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let graphs = vec![make_spec_graph(10), make_spec_graph(16)];
        let mut costs = ActionCosts::prepared(&graphs, 6).unwrap();
        let k10 = Key {
            kind: GraphKind::Speculative,
            batch: 4,
            tokens: 6,
            packed: 10,
            drafts: 5,
            prefill: 0,
        };
        let k16 = Key {
            kind: GraphKind::Speculative,
            batch: 4,
            tokens: 6,
            packed: 16,
            drafts: 5,
            prefill: 0,
        };
        let ttl = 60 * 1_000_000_000u64;
        costs.advance_to(10 * 1_000_000_000, ttl);
        // Restore shallow-context priors (`seeded = true`, `spec_bin_nanos[0] == 0`).
        costs
            .restore_durations(&[
                (ActionCosts::persistent_key(k10), 8 * MS),
                (ActionCosts::persistent_key(k16), 9 * MS),
            ])
            .unwrap();

        let make_spec_step = |packed: usize, start_pos: u64| ScheduledStep {
            draft_tokens: 5,
            kind: GraphKind::Speculative,
            batch_capacity: 4,
            token_capacity: 6,
            packed_token_capacity: packed,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle {
                    slot: 0,
                    generation: 1,
                },
                start_position: start_pos,
                tokens: 1,
            }],
            requires_feedback: true,
        };

        // Observe k10 in deep bin 1 (>=64K) at 12ms while bin 0 remains seeded at 8ms.
        costs.observe(&make_spec_step(10, 80_000), gpu_timing(12 * MS));
        costs.observe(&make_spec_step(10, 80_000), gpu_timing(12 * MS));
        let est10_before = costs.entry(k10).unwrap();
        assert!(est10_before.seeded);
        assert_eq!(est10_before.nanos, 8 * MS);
        assert_eq!(est10_before.spec_bin_nanos[0], 0);
        assert_eq!(est10_before.spec_bin_nanos[1], 12 * MS);

        // Expire k10's bin-1 observation past TTL, then confirm wider sibling k16 faster in bin 1 (10ms).
        costs.advance_to(100 * 1_000_000_000, ttl);
        costs.observe(&make_spec_step(16, 80_000), gpu_timing(10 * MS));
        costs.observe(&make_spec_step(16, 80_000), gpu_timing(10 * MS));

        let est10_after = costs.entry(k10).unwrap();
        assert_eq!(
            est10_after.spec_bin_nanos[1],
            10 * MS,
            "expired bin-1 sibling must clamp down to wider sibling's 10ms bin-1 timing"
        );
        assert_eq!(
            est10_after.spec_bin_state[1],
            ObservationState::StaleSingleSample
        );
        assert_eq!(
            est10_after.nanos,
            8 * MS,
            "clamping expired bin-1 sibling must preserve restored shallow bin-0 prior (8ms), not overwrite upwards to 10ms"
        );
        assert!(est10_after.seeded);
        let shape_ns = |bin: usize| {
            costs
                .packed_round_shapes_for_bin(bin)
                .find(|s| s.batch == 4 && s.tokens == 10)
                .unwrap()
                .nanos
        };
        assert_eq!(shape_ns(0), 8 * MS);
        assert_eq!(shape_ns(1), 10 * MS);
    }

    fn make_test_graph(name: &str, kind: GraphKind, batch: usize, width: usize) -> GraphDescriptor {
        GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: if kind == GraphKind::Speculative { width.saturating_sub(1) } else { 0 },
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: if kind == GraphKind::Speculative { batch * width } else { 0 },
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }
    }

    fn make_test_step(kind: GraphKind, batch: usize, width: usize, tokens: usize) -> ScheduledStep {
        use crate::scheduler::{RequestHandle, ScheduledLane};
        ScheduledStep {
            draft_tokens: if kind == GraphKind::Speculative { width.saturating_sub(1) } else { 0 },
            kind,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: if kind == GraphKind::Speculative { batch * width } else { 0 },
            mixed: None,
            lanes: vec![ScheduledLane {
                request: RequestHandle { slot: 0, generation: 1 },
                start_position: 0,
                tokens,
            }],
            requires_feedback: kind.blocks_following(),
        }
    }

    fn make_test_timing(gpu_ns: u64) -> crate::execution::ExecutionTiming {
        let mut timing = crate::execution::ExecutionTiming::default();
        timing.gpu_ns[0] = Some(gpu_ns);
        timing
    }

    #[test]
    fn interpolated_packed_prefill_duration_interpolates_extrapolates_and_prefers_packed_peers() {
        const MS: u64 = 1_000_000;
        let make_packed = |name: &str, kind: GraphKind, batch: usize, width: usize, packed: usize| {
            let mut g = make_test_graph(name, kind, batch, width);
            g.packed_token_capacity = packed;
            g
        };
        let make_packed_step = |kind: GraphKind, batch: usize, width: usize, packed: usize| {
            let mut step = make_test_step(kind, batch, width, packed);
            step.packed_token_capacity = packed;
            step
        };
        let graphs = vec![
            make_test_graph("d2", GraphKind::Decode, 2, 1),
            make_test_graph("p256", GraphKind::Prefill, 1, 256),
            make_test_graph("p1024", GraphKind::Prefill, 1, 1024),
            make_packed("tp-b4-w128-p512", GraphKind::TerminalPrefill, 4, 128, 512),
            make_packed("tp-b8-w128-p1024", GraphKind::TerminalPrefill, 8, 128, 1024),
            make_packed("tp-b16-w128-p1024", GraphKind::TerminalPrefill, 16, 128, 1024),
            make_packed("tp-b16-w128-p2048", GraphKind::TerminalPrefill, 16, 128, 2048),
        ];
        let mut costs = ActionCosts::prepared(&graphs, 1).unwrap();
        costs.advance_to(1_000_000_000, 30_000_000_000);
        costs.observe(&make_test_step(GraphKind::Decode, 2, 1, 1), make_test_timing(45 * MS));
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 256, 256), make_test_timing(145 * MS));

        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 512, 0),
            Some(245 * MS)
        );
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 2048, 0),
            Some(845 * MS)
        );

        costs.observe(
            &make_packed_step(GraphKind::TerminalPrefill, 4, 128, 512),
            make_test_timing(265 * MS),
        );
        costs.observe(&make_test_step(GraphKind::Prefill, 1, 1024, 1024), make_test_timing(465 * MS));
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 1024, 0),
            Some(465 * MS)
        );
        costs.observe(
            &make_packed_step(GraphKind::TerminalPrefill, 8, 128, 1024),
            make_test_timing(485 * MS),
        );
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 1024, 0),
            Some(485 * MS)
        );
        assert_eq!(
            costs.interpolated_packed_prefill_duration(GraphKind::TerminalPrefill, 2048, 0),
            Some(925 * MS)
        );
        assert_eq!(
            costs.interpolated_prefill_duration(GraphKind::Prefill, 2048, 2048, 0),
            Some(865 * MS)
        );
    }

    #[test]
    fn prefill_discovery_availability_tracks_measured_counts_across_transitions() {
        let mut packed_graph = make_test_graph("packed_512", GraphKind::TerminalPrefill, 4, 128);
        packed_graph.packed_token_capacity = 512;
        let graphs = vec![
            make_test_graph("decode_b1", GraphKind::Decode, 1, 1),
            make_test_graph("spec_b1", GraphKind::Speculative, 1, 4),
            make_test_graph("resume_b1", GraphKind::Resume, 1, 1),
            make_test_graph("prefill_256", GraphKind::Prefill, 1, 256),
            make_test_graph("tprefill_256", GraphKind::TerminalPrefill, 1, 256),
            make_test_graph("scored_256", GraphKind::ScoredPrefill, 1, 256),
            packed_graph,
        ];
        let mut costs = ActionCosts::prepared(&graphs, 256).unwrap();
        let dec = make_test_step(GraphKind::Decode, 1, 1, 1);
        let spec = make_test_step(GraphKind::Speculative, 1, 4, 4);
        let res = make_test_step(GraphKind::Resume, 1, 1, 1);
        let pref = make_test_step(GraphKind::Prefill, 1, 256, 256);
        let tpref = make_test_step(GraphKind::TerminalPrefill, 1, 256, 256);
        let scored = make_test_step(GraphKind::ScoredPrefill, 1, 256, 256);
        let mut packed_step = make_test_step(GraphKind::TerminalPrefill, 4, 128, 512);
        packed_step.packed_token_capacity = 512;

        let a0 = costs.prefill_discovery_availability();
        assert!(!a0.has_measured_decode);
        assert!(!a0.has_measured_ordinary_prefill);
        assert!(!a0.has_measured_scored_prefill);

        costs.set_measured(&res, 1_000_000);
        assert!(!costs.prefill_discovery_availability().has_measured_decode);

        costs.set_measured(&dec, 2_000_000);
        costs.set_measured(&dec, 3_000_000);
        costs.set_measured(&spec, 4_000_000);
        assert!(costs.prefill_discovery_availability().has_measured_decode);
        costs.set_measured(&dec, 0);
        assert!(costs.prefill_discovery_availability().has_measured_decode);
        costs.set_measured(&spec, 0);
        assert!(!costs.prefill_discovery_availability().has_measured_decode);

        costs.set_measured(&pref, 5_000_000);
        costs.set_measured(&tpref, 6_000_000);
        costs.set_measured(&packed_step, 8_000_000);
        let a1 = costs.prefill_discovery_availability();
        assert!(a1.has_measured_ordinary_prefill);
        assert!(!a1.has_measured_scored_prefill);
        costs.set_measured(&pref, 0);
        costs.set_measured(&tpref, 0);
        assert!(costs.prefill_discovery_availability().has_measured_ordinary_prefill);
        costs.set_measured(&packed_step, 0);
        assert!(!costs.prefill_discovery_availability().has_measured_ordinary_prefill);

        costs.set_measured(&scored, 7_000_000);
        let a2 = costs.prefill_discovery_availability();
        assert!(!a2.has_measured_ordinary_prefill);
        assert!(a2.has_measured_scored_prefill);
        costs.set_measured(&scored, 0);
        assert!(!costs.prefill_discovery_availability().has_measured_scored_prefill);
    }
}
