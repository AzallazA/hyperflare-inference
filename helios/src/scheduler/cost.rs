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
    timing
        .gpu_ns
        .into_iter()
        .flatten()
        .max()
        .filter(|ns| *ns > 0)
        .map(|ns| if timing.queued { ns } else { ns.max(timing.wall_ns) })
}

pub(crate) fn observed_compute_duration_ns(timing: ExecutionTiming) -> Option<u64> {
    let wait_ns = timing.readiness.map_or(0, |intervals| intervals.wait_ns());
    observed_duration_ns(timing).map(|duration| duration.saturating_sub(wait_ns))
}

pub(crate) fn timing_refresh_duration_ns(timing: ExecutionTiming) -> u64 {
    observed_compute_duration_ns(timing).unwrap_or(timing.wall_ns)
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

pub(super) fn canonical_draft_source(
    kind: GraphKind,
    draft_source: Option<super::speculation::ProposalSource>,
) -> Option<super::speculation::ProposalSource> {
    if kind == GraphKind::Speculative {
        Some(draft_source.unwrap_or(super::speculation::ProposalSource::Mtp))
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Key {
    pub drafts: usize,
    pub kind: GraphKind,
    pub batch: usize,
    pub tokens: usize,
    pub prefill: usize,
    pub packed: usize,
    pub draft_source: Option<super::speculation::ProposalSource>,
}

impl Key {
    pub fn from_step(step: &ScheduledStep) -> Self {
        Self {
            drafts: step.draft_tokens,
            kind: step.kind,
            batch: step.batch_capacity,
            tokens: step.token_capacity,
            prefill: step.prefill_capacity(),
            packed: step.packed_token_capacity,
            draft_source: canonical_draft_source(step.kind, step.draft_source),
        }
    }
}

pub(super) struct PackedRoundShape {
    pub batch: usize,
    pub drafts: usize,
    pub width: usize,
    pub tokens: usize,
    pub nanos: u64,
    pub draft_source: Option<super::speculation::ProposalSource>,
}

struct Estimate {
    nanos: u64,
    replays: ReplayTimes,
    observed_at_ns: u64,
    last_attempt_ns: u64,
}

#[derive(Default)]
struct ReplayTimes {
    samples: [u64; 9],
    len: usize,
    next: usize,
}

impl ReplayTimes {
    fn observe(&mut self, sample: u64, fresh: bool) -> u64 {
        if !fresh {
            *self = Self::default();
        }
        self.samples[self.next] = sample;
        self.next = (self.next + 1) % self.samples.len();
        self.len = (self.len + 1).min(self.samples.len());
        let mut ordered = self.samples;
        ordered[..self.len].sort_unstable();
        let middle = self.len / 2;
        if self.len % 2 == 0 {
            ((u128::from(ordered[middle - 1]) + u128::from(ordered[middle]) + 1) / 2) as u64
        } else {
            ordered[middle]
        }
    }
}

impl Estimate {
    fn fresh(&self, now_ns: u64, ttl_ns: u64) -> bool {
        self.nanos != 0 && now_ns.saturating_sub(self.observed_at_ns) < ttl_ns
    }
}

#[derive(Default)]
pub(super) struct ActionCosts {
    entries: Vec<(Key, Estimate)>,
    index: std::collections::HashMap<Key, usize>,
    /// Packed `(batch, width)` duration tables indexed by `ProposalSource as usize` (`Mtp`, `Copy`).
    packed_round_durations: [[Vec<Option<u64>>; crate::execution::BATCH_CAPACITIES.len()]; 2],
    now_ns: u64,
    ttl_ns: u64,
}

impl ActionCosts {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub fn set_measured(&mut self, step: &ScheduledStep, nanos: u64) {
        let key = Key::from_step(step);
        let estimate = &mut self.entries[self.index[&key]].1;
        estimate.nanos = nanos;
        estimate.replays.observe(nanos, false);
        estimate.observed_at_ns = self.now_ns;
        self.refresh_packed_durations();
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
                draft_source: canonical_draft_source(graph.kind, graph.draft_source),
            };
            if index.insert(key, entries.len()).is_some() {
                return Err("prepared graphs require unique shapes".into());
            }
            entries.push((
                key,
                Estimate {
                    nanos: 0,
                    replays: ReplayTimes::default(),
                    observed_at_ns: 0,
                    last_attempt_ns: 0,
                },
            ));
        }
        let index = entries.iter().enumerate().map(|(index, (key, _))| (*key, index)).collect();
        let mut costs = Self { entries, index,
            packed_round_durations: std::array::from_fn(|_| {
                std::array::from_fn(|_| vec![None; token_capacity + 1])
            }),
            ttl_ns: super::PolicyConfig::default().estimate_ttl_ns, ..Default::default() };
        costs.refresh_packed_durations();
        Ok(costs)
    }

    pub fn advance_to(&mut self, now_ns: u64, ttl_ns: u64) {
        self.now_ns = now_ns;
        self.ttl_ns = ttl_ns;
    }

    pub fn duration(&self, kind: GraphKind, batch: usize, tokens: usize) -> Option<u64> {
        self.shape_duration(kind, batch, tokens, 0)
    }

    fn refresh_packed_durations(&mut self) {
        for table in &mut self.packed_round_durations {
            for row in table { row.fill(None); }
        }
        for (key, estimate) in &self.entries {
            if key.kind != GraphKind::Speculative || key.packed == 0 { continue; }
            let Some(slot) = crate::execution::batch_capacity_index(key.batch) else { continue; };
            let source = key.draft_source.unwrap_or(super::speculation::ProposalSource::Mtp) as usize;
            let maximum = (key.drafts + 1).min(key.tokens).min(key.packed);
            let nanos = estimate.nanos;
            for duration in self.packed_round_durations[source][slot]
                .iter_mut()
                .take(maximum + 1)
                .skip(1)
            {
                *duration = min_measured_duration(*duration, nanos);
            }
        }
    }

    pub fn packed_round_duration_for(
        &self,
        source: super::speculation::ProposalSource,
        batch: usize,
        width: usize,
    ) -> Option<u64> {
        let index = crate::execution::batch_capacity_index(batch)?;
        self.packed_round_durations[source as usize]
            .get(index)?
            .get(width)
            .copied()
            .flatten()
    }

    pub fn packed_round_shapes(&self) -> impl Iterator<Item = PackedRoundShape> + '_ {
        self.entries.iter().filter(|(key, _)| key.kind == GraphKind::Speculative && key.packed != 0)
            .map(|(key, estimate)| PackedRoundShape {
                batch: key.batch, drafts: key.drafts, width: key.tokens, tokens: key.packed,
                nanos: estimate.nanos, draft_source: key.draft_source,
            })
    }

    pub fn max_mtp_draft_tokens(&self) -> usize {
        self.entries
            .iter()
            .filter(|(key, _)| {
                key.kind == GraphKind::Speculative
                    && key.draft_source != Some(super::speculation::ProposalSource::Copy)
            })
            .map(|(key, _)| key.drafts)
            .max()
            .unwrap_or(0)
    }

    pub fn max_copy_width(&self) -> usize {
        self.entries
            .iter()
            .filter(|(key, _)| {
                key.kind == GraphKind::Speculative
                    && key.draft_source == Some(super::speculation::ProposalSource::Copy)
            })
            .map(|(key, _)| key.tokens)
            .max()
            .unwrap_or(0)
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
            draft_source: canonical_draft_source(kind, None),
        })
        .map(|estimate| estimate.nanos)
    }

    pub fn duration_key(&self, key: Key) -> Option<u64> {
        self.entry(key).map(|estimate| estimate.nanos)
    }

    pub fn is_fresh(&self, key: Key) -> bool {
        self.entry(key).is_some_and(|estimate| estimate.fresh(self.now_ns, self.ttl_ns))
    }

    pub fn fresh_duration(&self, kind: GraphKind, tokens: usize) -> Option<u64> {
        let key = Key {
            drafts: 0,
            kind,
            batch: 1,
            tokens,
            prefill: 0,
            packed: 0,
            draft_source: canonical_draft_source(kind, None),
        };
        self.entry(key).filter(|estimate| estimate.fresh(self.now_ns, self.ttl_ns))
            .map(|estimate| estimate.nanos)
    }

    pub fn probe_duration(&self, kind: GraphKind, tokens: usize) -> Option<u64> {
        let key = Key {
            drafts: 0,
            kind,
            batch: 1,
            tokens,
            prefill: 0,
            packed: 0,
            draft_source: canonical_draft_source(kind, None),
        };
        self.entry(key)
            .filter(|estimate| {
                !estimate.fresh(self.now_ns, self.ttl_ns)
                    && (estimate.last_attempt_ns == 0
                        || self.now_ns.saturating_sub(estimate.last_attempt_ns) >= self.ttl_ns)
            })
            .map(|estimate| estimate.nanos)
    }

    pub fn record_probe(&mut self, kind: GraphKind, tokens: usize) {
        let key = Key {
            drafts: 0,
            kind,
            batch: 1,
            tokens,
            prefill: 0,
            packed: 0,
            draft_source: canonical_draft_source(kind, None),
        };
        if let Some(&index) = self.index.get(&key) {
            // Zero denotes no attempt, so a probe at time zero is recorded as one.
            self.entries[index].1.last_attempt_ns = self.now_ns.max(1);
        }
    }

    pub fn stale_keys(&self) -> impl Iterator<Item = Key> + '_ {
        self.entries
            .iter()
            .filter(|(_, estimate)| {
                estimate.nanos != 0 && !estimate.fresh(self.now_ns, self.ttl_ns)
            })
            .map(|(key, _)| *key)
    }

    /// Stale keys eligible for cost-refresh probes under `source`.
    ///
    /// In `ProposalSource::Mtp` mode, secondary `Copy` shapes remain excluded so copy-only wide
    /// graphs never steal MTP refresh credit; in `ProposalSource::Copy` mode, `Copy` shapes are
    /// the primary speculative shapes and refresh normally.
    pub fn stale_keys_for(
        &self,
        source: super::speculation::ProposalSource,
    ) -> impl Iterator<Item = Key> + '_ {
        self.stale_keys().filter(move |key| {
            !(source == super::speculation::ProposalSource::Mtp
                && key.draft_source == Some(super::speculation::ProposalSource::Copy))
        })
    }

    pub fn refresh_order(&self, key: Key) -> u64 {
        self.entry(key)
            .map_or(0, |estimate| estimate.observed_at_ns.max(estimate.last_attempt_ns))
    }

    pub fn record_attempt(&mut self, key: Key) {
        if let Some(&index) = self.index.get(&key) {
            let estimate = &mut self.entries[index].1;
            estimate.last_attempt_ns = self.now_ns;
        }
    }

    pub fn observation(&self, key: Key) -> Option<(u64, Option<u64>, bool)> {
        self.entry(key).map(|estimate| (estimate.nanos,
            (estimate.nanos != 0).then_some(estimate.observed_at_ns),
            estimate.fresh(self.now_ns, self.ttl_ns)))
    }

    fn entry(&self, key: Key) -> Option<&Estimate> {
        #[cfg(test)]
        ENTRY_LOOKUPS.set(ENTRY_LOOKUPS.get() + 1);
        self.index.get(&key).map(|&index| &self.entries[index].1)
    }

    pub fn get(&self, step: &ScheduledStep) -> Option<u64> {
        self.duration_key(Key::from_step(step))
    }

    pub fn observe(&mut self, step: &ScheduledStep, timing: ExecutionTiming) {
        self.observe_key(Key::from_step(step), timing);
    }

    pub fn observe_key(&mut self, key: Key, timing: ExecutionTiming) {
        let Some(raw_sample) = timing.gpu_ns.into_iter().flatten().max().filter(|n| *n > 0) else {
            return;
        };
        let sample = raw_sample.saturating_sub(timing.readiness.map_or(0, |intervals| intervals.wait_ns()));
        if sample == 0 {
            return;
        }
        if let Some(&index) = self.index.get(&key) {
            let estimate = &mut self.entries[index].1;
            let fresh = estimate.fresh(self.now_ns, self.ttl_ns);
            estimate.nanos = estimate.replays.observe(sample, fresh);
            estimate.observed_at_ns = self.now_ns;
            self.refresh_packed_durations();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ActionCosts, ReplayTimes, ScheduledStep};
    use crate::execution::{GraphDescriptor, GraphKind, SamplingMode};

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
            draft_source: Some(super::super::speculation::ProposalSource::Mtp),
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
            draft_source: Some(super::super::speculation::ProposalSource::Mtp),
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
        assert_eq!(costs.packed_round_duration_for(super::super::speculation::ProposalSource::Mtp, 16, 4), Some(0));
        // Measured first entry must not be zeroed by trailing unmeasured sibling.
        costs.set_measured(&step_for(3, 4, 64), 24_000_000);
        assert_eq!(costs.packed_round_duration_for(super::super::speculation::ProposalSource::Mtp, 16, 4), Some(24_000_000));
        assert_eq!(costs.packed_round_duration_for(super::super::speculation::ProposalSource::Mtp, 16, 6), Some(0));
        // Measuring a faster second sibling replaces the positive minimum.
        costs.set_measured(&step_for(5, 6, 39), 18_000_000);
        assert_eq!(costs.packed_round_duration_for(super::super::speculation::ProposalSource::Mtp, 16, 4), Some(18_000_000));
        assert_eq!(costs.packed_round_duration_for(super::super::speculation::ProposalSource::Mtp, 16, 6), Some(18_000_000));

        // Reverse order: unmeasured first entry must not block a measured sibling.
        let mut reversed = ActionCosts::prepared(&graphs, 8).unwrap();
        reversed.set_measured(&step_for(5, 6, 39), 18_000_000);
        assert_eq!(reversed.packed_round_duration_for(super::super::speculation::ProposalSource::Mtp, 16, 4), Some(18_000_000));
        assert_eq!(reversed.packed_round_duration_for(super::super::speculation::ProposalSource::Mtp, 16, 6), Some(18_000_000));
    }

    #[test]
    fn compute_refresh_duration_excludes_readiness_wait_and_refresh_order_tracks_age() {
        use crate::execution::{ExecutionTiming, ReadinessIntervals, SamplingMode};
        let timestamps = [1_000u64, 256_000, 256_100]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect::<Vec<_>>();
        let readiness = ReadinessIntervals::decode(&timestamps).unwrap();
        assert_eq!(readiness.wait_ns(), 255_000);
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(400_000);
        let timing = ExecutionTiming { gpu_ns, readiness: Some(readiness), wall_ns: 410_000, queued: false };
        assert_eq!(super::observed_compute_duration_ns(timing), Some(155_000));
        assert_eq!(super::timing_refresh_duration_ns(timing), 155_000);
        let queued = ExecutionTiming { queued: true, ..timing };
        assert_eq!(super::observed_compute_duration_ns(queued), Some(145_000));
        assert_eq!(super::timing_refresh_duration_ns(queued), 145_000);
        let invalid = ExecutionTiming { readiness: Some(readiness), wall_ns: 100_000, ..Default::default() };
        assert_eq!(super::observed_compute_duration_ns(invalid), None);
        assert_eq!(super::timing_refresh_duration_ns(invalid), 100_000);

        let graph = GraphDescriptor {
            name: "p512".into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            confidence_width: 0,
            draft_tokens: 0,
            draft_source: None,
            handle: 1,
            batch_capacity: 1,
            token_capacity: 512,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step = ScheduledStep {
            draft_tokens: 0,
            draft_source: None,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: 512,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };
        let key = super::Key::from_step(&step);
        let mut costs = ActionCosts::prepared(&[graph], 8).unwrap();
        let ttl = 30_000_000_000;
        costs.advance_to(10_000, ttl);
        costs.record_attempt(key);
        costs.observe(&step, ExecutionTiming { gpu_ns, ..Default::default() });
        // Primary refresh order is age: observed_at_ns.max(last_attempt_ns).
        costs.advance_to(10_000 + ttl, ttl);
        assert_eq!(costs.refresh_order(key), 10_000);
        // An attempt while stale that yields no valid observation advances last_attempt_ns.
        costs.record_attempt(key);
        assert_eq!(costs.refresh_order(key), 10_000 + ttl);
        // A later valid observation updates observed_at_ns.
        costs.advance_to(20_000 + ttl, ttl);
        costs.observe(&step, ExecutionTiming { gpu_ns, ..Default::default() });
        costs.advance_to(20_000 + 2 * ttl, ttl);
        assert_eq!(costs.refresh_order(key), 20_000 + ttl);
    }

    #[test]
    fn unmeasured_mtp_and_measured_copy_coexist_at_identical_shape_and_stay_isolated() {
        use super::super::speculation::ProposalSource;
        let make = |name: &str, drafts, width, packed, source| GraphDescriptor {
            name: name.into(),
            kind: GraphKind::Speculative,
            sampling_mode: SamplingMode::General,
            confidence_width: if source == ProposalSource::Mtp { drafts } else { 0 },
            draft_tokens: drafts,
            draft_source: Some(source),
            handle: 1,
            batch_capacity: 1,
            token_capacity: width,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let step_for = |drafts, width, packed, source| ScheduledStep {
            draft_tokens: drafts,
            draft_source: Some(source),
            kind: GraphKind::Speculative,
            batch_capacity: 1,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };
        let graphs = vec![
            make("mtp-b1w8p8", 7, 8, 8, ProposalSource::Mtp),
            make("copy-b1w8p8", 7, 8, 8, ProposalSource::Copy),
            make("copy-b1w16p16", 15, 16, 16, ProposalSource::Copy),
        ];
        // Identical B/D/W/P shapes with distinct draft_source coexist in ActionCosts.
        let mut costs = ActionCosts::prepared(&graphs, 16).unwrap();
        assert_eq!(costs.len(), 3);
        let ttl = 30_000_000_000;
        costs.advance_to(1_000, ttl);
        // Copy measurements stay isolated from MTP packed duration queries.
        costs.set_measured(&step_for(7, 8, 8, ProposalSource::Copy), 5_200_000);
        costs.set_measured(&step_for(15, 16, 16, ProposalSource::Copy), 5_950_000);
        assert_eq!(costs.packed_round_duration_for(ProposalSource::Mtp, 1, 8), Some(0));
        assert_eq!(costs.packed_round_duration_for(ProposalSource::Mtp, 1, 16), None);
        assert_eq!(costs.packed_round_duration_for(ProposalSource::Copy, 1, 8), Some(5_200_000));
        assert_eq!(costs.packed_round_duration_for(ProposalSource::Copy, 1, 16), Some(5_950_000));
        // Measuring MTP leaves Copy unaffected, and stale_keys() excludes Copy entries.
        costs.set_measured(&step_for(7, 8, 8, ProposalSource::Mtp), 6_000_000);
        assert_eq!(costs.get(&step_for(7, 8, 8, ProposalSource::Mtp)), Some(6_000_000));
        assert_eq!(costs.get(&step_for(7, 8, 8, ProposalSource::Copy)), Some(5_200_000));
        assert_eq!(costs.packed_round_duration_for(ProposalSource::Mtp, 1, 8), Some(6_000_000));
        assert_eq!(costs.packed_round_duration_for(ProposalSource::Mtp, 1, 16), None);
        costs.advance_to(1_000 + ttl, ttl);
        // In MTP mode, stale_keys_for(Mtp) excludes secondary Copy shapes.
        let mtp_stale: Vec<_> = costs.stale_keys_for(ProposalSource::Mtp).collect();
        assert_eq!(mtp_stale, vec![super::Key::from_step(&step_for(7, 8, 8, ProposalSource::Mtp))]);
        // Unfiltered stale_keys() and stale_keys_for(Copy) include stale Copy shapes so Copy mode can refresh them.
        let copy_stale: Vec<_> = costs.stale_keys_for(ProposalSource::Copy).collect();
        assert_eq!(copy_stale.len(), 3);
        assert!(copy_stale.contains(&super::Key::from_step(&step_for(7, 8, 8, ProposalSource::Copy))));
        assert!(copy_stale.contains(&super::Key::from_step(&step_for(15, 16, 16, ProposalSource::Copy))));
        assert_eq!(costs.stale_keys().count(), 3);
    }
}
