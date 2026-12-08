/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Coordinates host prefix-cache Copy Engine transfers against in-graph peer copies.
//!
//! Tensor-parallel graphs that drive peer-to-peer transfers through CUDA Copy Engine
//! nodes (`Node::Copy` targeting `Memory::Peer`, such as `b12x`'s PCIe DMA ring
//! collectives) can deadlock on discrete PCIe GPUs when another stream issues
//! concurrent device-to-host or host-to-device Copy Engine batches on the same
//! devices. This gate lets offload workers issue batches concurrently across ranks
//! while no peer-copy graph is in flight, pauses new offload batches between
//! `BATCH_BYTES` windows while peer-copy graphs execute, and grants bounded
//! fairness turns to waiting offload batches under continuous pipelined peer-copy
//! traffic so neither inbound restores nor outbound checkpoint unpins starve.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::{Error, ExecutionError, Result, cache::Fence};

/// Maximum time a model worker waits for in-flight offload Copy Engine batches
/// to drain before failing the submission rather than hanging silently.
/// Aligned with `ThreadedExecutor`'s 120 s stall deadline.
pub const PEER_GRAPH_GATE_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum consecutive peer-copy graph admissions while at least one urgent offload
/// batch (e.g. inbound H2D prefix restore) is waiting before the gate yields one
/// concurrent wave to waiting offload workers. Bounds starvation under 2-frame
/// pipelined decode while keeping prefill bursts prioritized.
const MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING: usize = 4;

/// Wave 30 FC30-2: Maximum consecutive peer-copy graph admissions while ONLY
/// background outbound KV writebacks (`Direction::Out`) are waiting (`24` default,
/// tunable via `FLARE_OFFLOAD_BG_PEER_STREAK` in `1..=256`).
///
/// Letting pipelined decode run longer between non-urgent writeback waves lets
/// small 7 MiB writebacks accumulate and coalesce under one gate turn (or drain
/// with zero delay at the first idle gap when `peer_graphs_active == 0`) instead
/// of draining the 2-frame decode pipeline every 4 steps. Urgent inbound restores
/// (`Direction::In`) always retain `MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING = 4`.
pub const OFFLOAD_BG_PEER_STREAK_ENV: &str = "FLARE_OFFLOAD_BG_PEER_STREAK";
pub const DEFAULT_OFFLOAD_BG_PEER_STREAK: usize = 24;
const MAX_OFFLOAD_BG_PEER_STREAK: usize = 256;

fn parse_bg_peer_streak(value: Option<&str>) -> usize {
    match value.map(str::trim) {
        None | Some("") => DEFAULT_OFFLOAD_BG_PEER_STREAK,
        Some(raw) => raw
            .parse::<usize>()
            .ok()
            .filter(|&v| v > 0)
            .map_or(DEFAULT_OFFLOAD_BG_PEER_STREAK, |v| {
                v.min(MAX_OFFLOAD_BG_PEER_STREAK)
            }),
    }
}

fn configured_bg_peer_streak() -> usize {
    static STREAK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *STREAK.get_or_init(|| {
        let value = std::env::var(OFFLOAD_BG_PEER_STREAK_ENV).ok();
        parse_bg_peer_streak(value.as_deref())
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Turn {
    #[default]
    Peer,
    Offload,
}

#[derive(Debug)]
struct State {
    peer_graphs_active: usize,
    peer_graphs_waiting: usize,
    offload_batches_active: usize,
    offload_batches_waiting: usize,
    urgent_offload_waiting: usize,
    peer_entries_while_offload_waiting: usize,
    bg_peer_streak: usize,
    turn: Turn,
    offload_wave_remaining: usize,
}

impl Default for State {
    fn default() -> Self {
        Self {
            peer_graphs_active: 0,
            peer_graphs_waiting: 0,
            offload_batches_active: 0,
            offload_batches_waiting: 0,
            urgent_offload_waiting: 0,
            peer_entries_while_offload_waiting: 0,
            bg_peer_streak: configured_bg_peer_streak(),
            turn: Turn::Peer,
            offload_wave_remaining: 0,
        }
    }
}

impl State {
    fn streak_limit(&self) -> usize {
        if self.urgent_offload_waiting > 0 {
            MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING
        } else {
            self.bg_peer_streak
        }
    }

    fn maybe_arm_offload_wave(&mut self) -> bool {
        if self.peer_graphs_active == 0
            && self.turn == Turn::Peer
            && self.offload_batches_waiting > 0
            && self.peer_entries_while_offload_waiting >= self.streak_limit()
        {
            self.turn = Turn::Offload;
            self.offload_wave_remaining = self.offload_batches_waiting;
            self.peer_entries_while_offload_waiting = 0;
            true
        } else {
            false
        }
    }
}

/// Per-runtime gate serializing offload Copy Engine batches against peer-copy graphs.
///
/// Offload workers on different ranks may hold [`OffloadBatchGuard`] concurrently.
/// Multiple pipelined peer-copy graphs may hold [`PeerGraphGuard`] concurrently.
/// Peer-copy graphs take priority by default, yield a bounded concurrent wave to
/// waiting offload batches after [`MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING`]
/// consecutive admissions so pipelined decode cannot starve offload, and fail
/// with a timeout error if an offload batch fails to drain within
/// [`PEER_GRAPH_GATE_TIMEOUT`]. Every guard releases on drop including panic unwind.
#[derive(Default, Debug)]
pub struct CopyEngineGate {
    state: Mutex<State>,
    changed: Condvar,
}

impl CopyEngineGate {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    pub(crate) fn with_bg_peer_streak(bg_peer_streak: usize) -> Self {
        Self {
            state: Mutex::new(State {
                bg_peer_streak: bg_peer_streak.clamp(1, MAX_OFFLOAD_BG_PEER_STREAK),
                ..State::default()
            }),
            changed: Condvar::new(),
        }
    }

    /// True when waiting offload batches have earned the next Copy Engine turn so
    /// a pipelined executor should pause submitting additional frames until active
    /// peer-copy frames drain to zero.
    pub fn should_yield_to_offload(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.turn == Turn::Offload
            || (state.offload_batches_waiting > 0
                && state.peer_entries_while_offload_waiting >= state.streak_limit())
    }

    /// Wait up to [`PEER_GRAPH_GATE_TIMEOUT`] for any in-flight offload Copy Engine
    /// batches to finish and hold the gate open for a peer-copy graph until the
    /// returned guard drops.
    pub fn enter_peer_graph(self: &Arc<Self>) -> Result<PeerGraphGuard> {
        self.enter_peer_graph_timeout(PEER_GRAPH_GATE_TIMEOUT)
    }

    /// Bounded variant of [`Self::enter_peer_graph`] with an explicit timeout.
    fn enter_peer_graph_timeout(
        self: &Arc<Self>,
        timeout: Duration,
    ) -> Result<PeerGraphGuard> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.maybe_arm_offload_wave() {
            self.changed.notify_all();
        }
        // Only wait for an offload turn when no peer graph is currently active so
        // a single-threaded pipelined caller can never self-deadlock on its own frame.
        let needs_wait = |s: &State| {
            s.offload_batches_active > 0
                || (s.peer_graphs_active == 0
                    && s.turn == Turn::Offload
                    && s.offload_wave_remaining > 0)
        };
        if needs_wait(&state) {
            state.peer_graphs_waiting += 1;
            let deadline = Instant::now() + timeout;
            while needs_wait(&state) {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    state.peer_graphs_waiting = state.peer_graphs_waiting.saturating_sub(1);
                    if state.peer_graphs_waiting == 0 {
                        self.changed.notify_all();
                    }
                    return Err(Error::execution(
                        ExecutionError::Drain,
                        format!(
                            "timed out after {timeout:?} waiting for offload Copy Engine batches to drain \
                             (offload_active={}, offload_waiting={}, turn={:?}, wave_remaining={})",
                            state.offload_batches_active,
                            state.offload_batches_waiting,
                            state.turn,
                            state.offload_wave_remaining,
                        ),
                    ));
                }
                let (guard, wait_res) = self
                    .changed
                    .wait_timeout(state, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                state = guard;
                if wait_res.timed_out() && needs_wait(&state) {
                    continue;
                }
            }
            state.peer_graphs_waiting = state.peer_graphs_waiting.saturating_sub(1);
        }
        state.turn = Turn::Peer;
        if state.offload_batches_waiting > 0 {
            state.peer_entries_while_offload_waiting += 1;
        } else {
            state.peer_entries_while_offload_waiting = 0;
        }
        state.peer_graphs_active += 1;
        Ok(PeerGraphGuard {
            gate: Arc::clone(self),
        })
    }

    /// Wait until no peer-copy graph is active and this urgent offload batch is
    /// permitted to run, returning the active offload batch lease.
    pub fn enter_offload_batch(&self) -> OffloadBatchGuard<'_> {
        self.enter_offload_batch_with_priority(true)
    }

    /// Wait until no peer-copy graph is active and this non-urgent background
    /// writeback batch (`Direction::Out`) is permitted to run. Enters immediately
    /// when the GPU is idle (`peer_graphs_active == 0`), and under continuous
    /// pipelined peer-copy graphs yields after `bg_peer_streak` steps rather than
    /// breaking 2-frame decode pipelining every 4 steps.
    pub fn enter_offload_batch_background(&self) -> OffloadBatchGuard<'_> {
        self.enter_offload_batch_with_priority(false)
    }

    fn enter_offload_batch_with_priority(&self, urgent: bool) -> OffloadBatchGuard<'_> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let must_wait = |s: &State| {
            s.peer_graphs_active > 0
                || (s.peer_graphs_waiting > 0
                    && !(s.turn == Turn::Offload && s.offload_wave_remaining > 0))
        };
        if must_wait(&state) {
            state.offload_batches_waiting += 1;
            if urgent {
                state.urgent_offload_waiting += 1;
            }
            while must_wait(&state) {
                state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.offload_batches_waiting = state.offload_batches_waiting.saturating_sub(1);
            if urgent {
                state.urgent_offload_waiting = state.urgent_offload_waiting.saturating_sub(1);
            }
        }
        self.take_offload_lease(&mut state)
    }

    fn take_offload_lease(&self, state: &mut State) -> OffloadBatchGuard<'_> {
        if state.turn == Turn::Offload && state.offload_wave_remaining > 0 {
            state.offload_wave_remaining -= 1;
            if state.offload_wave_remaining == 0 {
                state.turn = Turn::Peer;
            }
        }
        state.offload_batches_active += 1;
        OffloadBatchGuard { gate: self }
    }

    /// Non-blocking variant of [`Self::enter_offload_batch`] for foreground callers
    /// that can fall back to CPU decoding when a peer-copy graph holds the gate.
    pub fn try_enter_offload_batch(&self) -> Option<OffloadBatchGuard<'_>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let must_wait = state.peer_graphs_active > 0
            || (state.peer_graphs_waiting > 0
                && !(state.turn == Turn::Offload && state.offload_wave_remaining > 0));
        if must_wait {
            return None;
        }
        Some(self.take_offload_lease(&mut state))
    }

    /// Number of offload batches currently blocked inside [`Self::enter_offload_batch`].
    #[cfg(test)]
    pub(crate) fn offload_waiting(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .offload_batches_waiting
    }

    #[cfg(test)]
    pub(crate) fn wait_offload_waiting(&self, count: usize, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.offload_batches_waiting < count {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out after {timeout:?} waiting for {count} offload batch(es) at CopyEngineGate (saw {})",
                state.offload_batches_waiting
            );
            let (guard, _) = self
                .changed
                .wait_timeout(state, remaining)
                .unwrap_or_else(|e| e.into_inner());
            state = guard;
        }
    }
}

/// Active peer-copy graph lease; dropping resumes paused offload batches once the
/// last active peer-copy graph completes.
#[derive(Debug)]
pub struct PeerGraphGuard {
    gate: Arc<CopyEngineGate>,
}

impl Drop for PeerGraphGuard {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        state.peer_graphs_active = state.peer_graphs_active.saturating_sub(1);
        if state.peer_graphs_active == 0 {
            if !state.maybe_arm_offload_wave() && state.offload_batches_waiting == 0 {
                state.peer_entries_while_offload_waiting = 0;
                if state.offload_wave_remaining == 0 {
                    state.turn = Turn::Peer;
                }
            }
            self.gate.changed.notify_all();
        }
    }
}

/// Active offload Copy Engine batch lease; dropping unblocks waiting peer-copy
/// graphs once all active offload batches finish.
#[derive(Debug)]
pub struct OffloadBatchGuard<'a> {
    gate: &'a CopyEngineGate,
}

impl Drop for OffloadBatchGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.gate.state.lock().unwrap_or_else(|e| e.into_inner());
        state.offload_batches_active = state.offload_batches_active.saturating_sub(1);
        if state.offload_batches_active == 0 {
            self.gate.changed.notify_all();
        }
    }
}

/// Tracks active [`PeerGraphGuard`] leases in fence order for an executor loop.
#[derive(Debug, Default)]
pub struct PeerGraphLeases {
    copy_gate: Option<Arc<CopyEngineGate>>,
    peer_copy_graphs: Vec<bool>,
    guards: VecDeque<(Fence, PeerGraphGuard)>,
}

impl PeerGraphLeases {
    pub fn new(copy_gate: Option<Arc<CopyEngineGate>>, peer_copy_graphs: Vec<bool>) -> Self {
        Self {
            copy_gate,
            peer_copy_graphs,
            guards: VecDeque::new(),
        }
    }

    /// True when the executor holds at least one active peer-copy lease and waiting
    /// offload batches have earned a bounded turn, signaling the worker to drain
    /// in-flight frames before submitting another pipelined frame.
    pub fn should_drain_for_offload(&self) -> bool {
        !self.guards.is_empty()
            && self
                .copy_gate
                .as_deref()
                .is_some_and(CopyEngineGate::should_yield_to_offload)
    }

    /// Acquire a peer-copy lease when `graph` contains peer-copy nodes and a gate is attached.
    pub fn enter(&self, graph: usize) -> Result<Option<PeerGraphGuard>> {
        if self.peer_copy_graphs.get(graph).copied().unwrap_or(false) {
            self.copy_gate
                .as_ref()
                .map(CopyEngineGate::enter_peer_graph)
                .transpose()
        } else {
            Ok(None)
        }
    }

    /// Record an acquired lease against its submitted fence.
    pub fn track(&mut self, fence: Option<Fence>, guard: Option<PeerGraphGuard>) {
        if let (Some(fence), Some(guard)) = (fence, guard) {
            self.guards.push_back((fence, guard));
        }
    }

    /// Release every lease whose fence completed at or before `fence`.
    pub fn release_through(&mut self, fence: Fence) {
        while self
            .guards
            .front()
            .is_some_and(|(queued, _)| *queued <= fence)
        {
            self.guards.pop_front();
        }
    }

    /// Release all remaining leases after executor drain or teardown so host-store
    /// close cannot block waiting on paused offload threads.
    pub fn clear(&mut self) {
        self.guards.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::thread;

    #[test]
    fn offload_batches_run_concurrently_across_ranks() {
        let gate = Arc::new(CopyEngineGate::new());
        let barrier = Arc::new(Barrier::new(2));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    let _guard = gate.enter_offload_batch();
                    barrier.wait();
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    fn peer_graph_waits_for_active_offload_and_blocks_new_batches_until_all_complete() {
        let gate = Arc::new(CopyEngineGate::new());
        let offload_started = Arc::new(Barrier::new(2));
        let release_offload = Arc::new(Barrier::new(2));
        let peer_entered = Arc::new(AtomicBool::new(false));
        let second_offload_entered = Arc::new(AtomicBool::new(false));

        // 1. Start an offload batch and hold it active.
        let g1 = Arc::clone(&gate);
        let started = Arc::clone(&offload_started);
        let release = Arc::clone(&release_offload);
        let first_offload = thread::spawn(move || {
            let _guard = g1.enter_offload_batch();
            started.wait();
            release.wait();
        });
        offload_started.wait();

        // 2. Request a peer-copy graph: it must block while first_offload is active.
        let g2 = Arc::clone(&gate);
        let entered = Arc::clone(&peer_entered);
        let peer_ready = Arc::new(Barrier::new(2));
        let peer_release = Arc::new(Barrier::new(2));
        let pr = Arc::clone(&peer_ready);
        let pl = Arc::clone(&peer_release);
        let peer_thread = thread::spawn(move || {
            let guard1 = g2.enter_peer_graph().unwrap();
            // Pipelined second peer-copy graph must enter immediately without blocking.
            let guard2 = g2.enter_peer_graph().unwrap();
            entered.store(true, Ordering::Release);
            pr.wait();
            drop(guard1);
            // Still holding guard2: new offload batches must stay blocked.
            thread::sleep(Duration::from_millis(20));
            pl.wait();
            drop(guard2);
        });

        thread::sleep(Duration::from_millis(15));
        assert!(
            !peer_entered.load(Ordering::Acquire),
            "peer-copy graph entered while offload batch was active"
        );

        // 3. Release first offload -> peer-copy graph enters.
        release_offload.wait();
        first_offload.join().unwrap();
        peer_ready.wait();
        assert!(peer_entered.load(Ordering::Acquire));

        // 4. Start a second offload batch while guard2 is still active -> must block.
        let g3 = Arc::clone(&gate);
        let second_entered = Arc::clone(&second_offload_entered);
        let second_offload = thread::spawn(move || {
            let _guard = g3.enter_offload_batch();
            second_entered.store(true, Ordering::Release);
        });

        thread::sleep(Duration::from_millis(15));
        assert!(
            !second_offload_entered.load(Ordering::Acquire),
            "offload batch entered while pipelined peer-copy graph was still active"
        );

        // 5. Release guard2 -> second offload completes.
        peer_release.wait();
        peer_thread.join().unwrap();
        second_offload.join().unwrap();
        assert!(second_offload_entered.load(Ordering::Acquire));
    }

    #[test]
    fn peer_graph_takes_priority_over_continuous_offload_stream() {
        let gate = Arc::new(CopyEngineGate::new());
        let stop = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicUsize::new(0));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let stop = Arc::clone(&stop);
                let completed = Arc::clone(&completed);
                thread::spawn(move || {
                    while !stop.load(Ordering::Acquire) {
                        let _guard = gate.enter_offload_batch();
                        completed.fetch_add(1, Ordering::Relaxed);
                        thread::sleep(Duration::from_millis(1));
                    }
                })
            })
            .collect();

        while completed.load(Ordering::Relaxed) < 4 {
            thread::yield_now();
        }
        let started = Instant::now();
        let guard = gate.enter_peer_graph().unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "peer-copy graph was starved by continuous offload batches"
        );
        drop(guard);
        stop.store(true, Ordering::Release);
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    fn offload_makes_forward_progress_under_pipelined_peer_graphs() {
        let gate = Arc::new(CopyEngineGate::new());
        let stop = Arc::new(AtomicBool::new(false));
        let offload_completed = Arc::new(AtomicUsize::new(0));

        // Simulate Worker::run's single-threaded 2-frame pipelined loop using
        // PeerGraphLeases: poll one completed frame, pause pipelining whenever
        // should_drain_for_offload() is true, and otherwise submit up to depth 2.
        let gp = Arc::clone(&gate);
        let sp = Arc::clone(&stop);
        let pipeline = thread::spawn(move || {
            let mut leases = PeerGraphLeases::new(Some(gp), vec![true]);
            let mut in_flight: VecDeque<Fence> = VecDeque::new();
            let mut next_fence = 1u64;
            while !sp.load(Ordering::Acquire) {
                while in_flight.len() < 2 && !leases.should_drain_for_offload() {
                    let guard = leases.enter(0).unwrap();
                    let fence = Fence(next_fence);
                    next_fence += 1;
                    leases.track(Some(fence), guard);
                    in_flight.push_back(fence);
                }
                thread::sleep(Duration::from_millis(1));
                if let Some(done) = in_flight.pop_front() {
                    leases.release_through(done);
                }
            }
            leases.clear();
        });

        // Two offload ranks must both make repeated forward progress concurrently.
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let completed = Arc::clone(&offload_completed);
                thread::spawn(move || {
                    for _ in 0..4 {
                        let _guard = gate.enter_offload_batch();
                        completed.fetch_add(1, Ordering::Relaxed);
                        thread::sleep(Duration::from_millis(1));
                    }
                })
            })
            .collect();

        let started = Instant::now();
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(offload_completed.load(Ordering::Acquire), 8);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "offload starved under 2-frame pipelined peer graphs"
        );
        stop.store(true, Ordering::Release);
        pipeline.join().unwrap();
    }

    #[test]
    fn enter_peer_graph_times_out_without_stranding_gate() {
        let gate = Arc::new(CopyEngineGate::new());
        let offload = gate.enter_offload_batch();
        let err = gate
            .enter_peer_graph_timeout(Duration::from_millis(20))
            .expect_err("peer graph must time out while offload holds the gate");
        assert!(
            err.to_string().contains("timed out"),
            "unexpected timeout error: {err}"
        );
        // Releasing the stuck offload batch must leave the gate clean for both sides.
        drop(offload);
        let peer = gate
            .enter_peer_graph_timeout(Duration::from_millis(100))
            .unwrap();
        drop(peer);
        let _offload2 = gate.enter_offload_batch();
    }

    #[test]
    fn panic_unwind_releases_guards_without_stranding_waiters() {
        let gate = Arc::new(CopyEngineGate::new());
        let g = Arc::clone(&gate);
        let _ = thread::spawn(move || {
            let _guard = g.enter_peer_graph().unwrap();
            panic!("simulated panic holding peer graph guard");
        })
        .join();
        // Subsequent offload batch must acquire immediately.
        let offload = gate.enter_offload_batch();
        drop(offload);

        let g = Arc::clone(&gate);
        let _ = thread::spawn(move || {
            let _guard = g.enter_offload_batch();
            panic!("simulated panic holding offload batch guard");
        })
        .join();
        // Subsequent peer-copy graph must acquire immediately.
        let _peer = gate.enter_peer_graph().unwrap();
    }

    #[test]
    fn peer_graph_leases_release_in_fence_order_and_clear_on_close() {
        let gate = Arc::new(CopyEngineGate::new());
        let mut leases = PeerGraphLeases::new(Some(Arc::clone(&gate)), vec![false, true]);

        // Unflagged graph takes no lease.
        assert!(leases.enter(0).unwrap().is_none());

        // Track two pipelined peer-copy graphs on fences 10 and 11.
        let g1 = leases.enter(1).unwrap();
        assert!(g1.is_some());
        leases.track(Some(Fence(10)), g1);
        let g2 = leases.enter(1).unwrap();
        assert!(g2.is_some());
        leases.track(Some(Fence(11)), g2);

        // Completing fence 10 pops only the first lease; offload must still block on fence 11.
        leases.release_through(Fence(10));
        let entered = Arc::new(AtomicBool::new(false));
        let g_off = Arc::clone(&gate);
        let ent = Arc::clone(&entered);
        let worker = thread::spawn(move || {
            let _guard = g_off.enter_offload_batch();
            ent.store(true, Ordering::Release);
        });
        thread::sleep(Duration::from_millis(15));
        assert!(
            !entered.load(Ordering::Acquire),
            "offload entered while fence 11 lease was still active"
        );

        // Clearing residual leases on close immediately unblocks waiting offload.
        leases.clear();
        worker.join().unwrap();
        assert!(entered.load(Ordering::Acquire));
    }

    #[test]
    fn peer_deferred_ready_drains_active_frames_for_waiting_offload() {
        // Exercises the serve_rank PREPARE -> deferred READY -> poll drain -> READY -> COMMIT
        // protocol when rank 0 pipelines frames while the peer's local gate has waiting offload.
        let gate = Arc::new(CopyEngineGate::new());
        let stop = Arc::new(AtomicBool::new(false));
        let offload_completed = Arc::new(AtomicUsize::new(0));

        let gp = Arc::clone(&gate);
        let sp = Arc::clone(&stop);
        let peer = thread::spawn(move || {
            let mut leases = PeerGraphLeases::new(Some(gp), vec![true]);
            let mut in_flight: VecDeque<Fence> = VecDeque::new();
            let mut prepared: Option<Fence> = None;
            let mut ready_pending = false;
            let mut next_fence = 1u64;
            while !sp.load(Ordering::Acquire) {
                // Incoming PREPARE from rank 0 whenever peer has capacity (< 2 in-flight).
                if prepared.is_none() && in_flight.len() < 2 {
                    let fence = Fence(next_fence);
                    next_fence += 1;
                    prepared = Some(fence);
                    if leases.should_drain_for_offload() {
                        ready_pending = true;
                    } else {
                        // Immediate READY -> COMMIT -> enter + track.
                        let fence = prepared.take().unwrap();
                        let guard = leases.enter(0).unwrap();
                        leases.track(Some(fence), guard);
                        in_flight.push_back(fence);
                    }
                }
                thread::sleep(Duration::from_millis(1));
                if let Some(done) = in_flight.pop_front() {
                    leases.release_through(done);
                }
                if ready_pending && !leases.should_drain_for_offload() {
                    ready_pending = false;
                    let fence = prepared.take().unwrap();
                    let guard = leases.enter(0).unwrap();
                    leases.track(Some(fence), guard);
                    in_flight.push_back(fence);
                }
            }
            leases.clear();
        });

        let g_off = Arc::clone(&gate);
        let completed = Arc::clone(&offload_completed);
        let worker = thread::spawn(move || {
            for _ in 0..4 {
                let _guard = g_off.enter_offload_batch();
                completed.fetch_add(1, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(1));
            }
        });

        let started = Instant::now();
        worker.join().unwrap();
        assert_eq!(offload_completed.load(Ordering::Acquire), 4);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "peer offload starved under deferred-READY pipelining"
        );
        stop.store(true, Ordering::Release);
        peer.join().unwrap();
    }

    #[test]
    fn fc30_background_offload_defers_for_longer_peer_streak_while_urgent_yields_at_four() {
        assert_eq!(parse_bg_peer_streak(None), DEFAULT_OFFLOAD_BG_PEER_STREAK);
        assert_eq!(parse_bg_peer_streak(Some("")), DEFAULT_OFFLOAD_BG_PEER_STREAK);
        assert_eq!(parse_bg_peer_streak(Some("0")), DEFAULT_OFFLOAD_BG_PEER_STREAK);
        assert_eq!(parse_bg_peer_streak(Some("16")), 16);
        assert_eq!(parse_bg_peer_streak(Some("999")), MAX_OFFLOAD_BG_PEER_STREAK);

        let gate = Arc::new(CopyEngineGate::with_bg_peer_streak(10));
        let peer1 = gate.enter_peer_graph().unwrap();

        // Spawn a background writeback waiter while peer1 holds the gate.
        let g_bg = Arc::clone(&gate);
        let bg_entered = Arc::new(AtomicBool::new(false));
        let bg_flag = Arc::clone(&bg_entered);
        let bg = thread::spawn(move || {
            let _guard = g_bg.enter_offload_batch_background();
            bg_flag.store(true, Ordering::Release);
        });
        while gate.offload_waiting() < 1 {
            thread::yield_now();
        }

        // 4 pipelined peer graphs must NOT yield yet for background writeback (streak limit is 10).
        for _ in 0..4 {
            let g = gate.enter_peer_graph().unwrap();
            drop(g);
        }
        assert!(
            !gate.should_yield_to_offload(),
            "background writeback must not interrupt decode at streak 4"
        );

        // Once 10 peer entries have passed, the gate yields for bounded background fairness.
        for _ in 0..6 {
            let g = gate.enter_peer_graph().unwrap();
            drop(g);
        }
        assert!(
            gate.should_yield_to_offload(),
            "background writeback must earn fairness turn at bg_peer_streak"
        );
        drop(peer1);
        bg.join().unwrap();
        assert!(bg_entered.load(Ordering::Acquire));

        // Urgent inbound restore still yields promptly at 4 peer entries.
        let peer2 = gate.enter_peer_graph().unwrap();
        let g_urg = Arc::clone(&gate);
        let urg = thread::spawn(move || {
            let _guard = g_urg.enter_offload_batch();
        });
        while gate.offload_waiting() < 1 {
            thread::yield_now();
        }
        for _ in 0..4 {
            let g = gate.enter_peer_graph().unwrap();
            drop(g);
        }
        assert!(
            gate.should_yield_to_offload(),
            "urgent inbound restore must yield at streak 4"
        );
        drop(peer2);
        urg.join().unwrap();
    }
}
