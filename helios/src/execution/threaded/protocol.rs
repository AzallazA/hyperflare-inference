/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{fmt::Write as _, time::Duration};

use super::{ExecutionManifest, Fence, FrameCompletion, Result, VecDeque, invalid};
use crate::execution::{GraphDescriptor, GraphKind, OutputReadback};

pub(crate) trait PendingFrame {
    fn fence(&self) -> Fence;
    fn graph(&self) -> usize;
    fn blocks_following(&self) -> bool;
    fn committed(&self) -> bool;
    fn ready(&self) -> &[bool];
    fn ready_mut(&mut self) -> &mut [bool];
    fn completions(&self) -> &[Option<FrameCompletion>];
    fn completions_mut(&mut self) -> &mut [Option<FrameCompletion>];
}

/// Returns effective `(requires_empty_queue, blocks_following)` barrier flags
/// after incorporating `descriptor`'s bulk output readback and pipelining rules.
///
/// `TerminalPrefill` and `Snapshot` without `output_bindings` may opt into
/// non-blocking 2-frame slot-disjoint pipelining when the scheduler explicitly
/// passes `blocks_following = false`.
pub(in crate::execution) fn effective_step_barriers(
    descriptor: &crate::execution::GraphDescriptor,
    requires_empty_queue: bool,
    blocks_following: bool,
) -> (bool, bool) {
    let requires_empty_queue = requires_empty_queue || !descriptor.output_bindings.is_empty();
    let may_pipeline_disjoint = descriptor.output_bindings.is_empty()
        && matches!(descriptor.kind, GraphKind::TerminalPrefill | GraphKind::Snapshot);
    let blocks_following =
        blocks_following || (!descriptor.can_pipeline() && !may_pipeline_disjoint);
    (requires_empty_queue, blocks_following)
}

/// Maps a single-flag (`grammar`) submission onto `(requires_empty_queue, blocks_following)`,
/// requiring an empty queue whenever `grammar` is set or `graph` cannot pipeline.
pub(in crate::execution) fn single_flag_step_barriers(
    manifest: &ExecutionManifest,
    graph: usize,
    grammar: bool,
) -> (bool, bool) {
    let requires_empty_queue = grammar
        || !manifest
            .graphs
            .get(graph)
            .is_some_and(crate::execution::GraphDescriptor::can_pipeline);
    (requires_empty_queue, grammar)
}

/// Summary of the currently pending frames for queue-chaining checks.
#[derive(Clone, Copy, Debug)]
pub(in crate::execution) struct PendingChainState {
    pub all_non_feedback_pipelining: bool,
    pub all_non_feedback_text_pipelining: bool,
    pub all_non_feedback_prefill: bool,
    pub all_non_feedback_snapshot: bool,
    pub all_non_feedback_diffusion_denoise: bool,
}

impl PendingChainState {
    pub(in crate::execution) fn from_frames<'a>(
        frames: impl IntoIterator<Item = (&'a crate::execution::GraphDescriptor, bool)>,
    ) -> Self {
        let mut state = Self {
            all_non_feedback_pipelining: true,
            all_non_feedback_text_pipelining: true,
            all_non_feedback_prefill: true,
            all_non_feedback_snapshot: true,
            all_non_feedback_diffusion_denoise: true,
        };
        for (descriptor, blocks_following) in frames {
            let kind = descriptor.kind;
            let no_outputs = descriptor.output_bindings.is_empty();
            if blocks_following || !descriptor.can_pipeline() {
                state.all_non_feedback_pipelining = false;
                state.all_non_feedback_text_pipelining = false;
            } else if kind.is_diffusion() {
                state.all_non_feedback_text_pipelining = false;
            }
            if blocks_following
                || !no_outputs
                || !matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            {
                state.all_non_feedback_prefill = false;
            }
            if blocks_following || !no_outputs || kind != GraphKind::Snapshot {
                state.all_non_feedback_snapshot = false;
            }
            if blocks_following || !no_outputs || kind != GraphKind::DiffusionDenoise {
                state.all_non_feedback_diffusion_denoise = false;
            }
        }
        state
    }
}

/// Whether submitting a graph of `kind` requires an empty execution queue ahead of it.
///
/// Ordinary pipelining steps (`kind.pipelines() && !blocks_following`) overlap freely behind
/// committed non-blocking pipelining steps. `Prefill` and `TerminalPrefill` may chain behind
/// non-blocking `Prefill`, `TerminalPrefill`, or `Snapshot` frames; slot-disjoint `Init`,
/// `Resume`, and `Snapshot` steps may chain behind non-blocking text pipelining frames
/// (and `Init`/`Snapshot` behind non-blocking `Prefill`/`TerminalPrefill` frames); and trailing
/// `DiffusionDenoise` barriers may chain only behind non-blocking `DiffusionDenoise` frames.
pub(in crate::execution) fn step_requires_empty_queue(
    kind: GraphKind,
    requires_empty_queue: bool,
    blocks_following: bool,
    pending: PendingChainState,
) -> bool {
    let can_chain = (kind.pipelines() && !blocks_following && pending.all_non_feedback_pipelining)
        || (matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            && (pending.all_non_feedback_prefill || pending.all_non_feedback_snapshot))
        || (matches!(kind, GraphKind::Init | GraphKind::Resume | GraphKind::Snapshot)
            && pending.all_non_feedback_text_pipelining)
        || (matches!(kind, GraphKind::Init | GraphKind::Snapshot)
            && pending.all_non_feedback_prefill)
        || (kind == GraphKind::DiffusionDenoise && pending.all_non_feedback_diffusion_denoise);
    requires_empty_queue || !can_chain
}

pub(crate) fn can_submit_pending<P: PendingFrame>(
    pending: &VecDeque<P>,
    barrier: bool,
    manifest: &ExecutionManifest,
) -> bool {
    pending.len() < 2
        && pending.back().is_none_or(|frame| frame.committed())
        && (!barrier || pending.is_empty())
        && !pending.iter().any(|frame| {
            frame.blocks_following() || !manifest.graphs[frame.graph()].can_pipeline()
        })
}

pub(crate) fn can_submit_pending_step<P: PendingFrame>(
    pending: &VecDeque<P>,
    graph: usize,
    requires_empty_queue: bool,
    blocks_following: bool,
    manifest: &ExecutionManifest,
) -> bool {
    let Some(descriptor) = manifest.graphs.get(graph) else {
        return false;
    };
    let (requires_empty_queue, blocks_following) =
        effective_step_barriers(descriptor, requires_empty_queue, blocks_following);
    let chain_state = PendingChainState::from_frames(
        pending
            .iter()
            .map(|frame| (&manifest.graphs[frame.graph()], frame.blocks_following())),
    );
    let must_be_empty = step_requires_empty_queue(
        descriptor.kind,
        requires_empty_queue,
        blocks_following,
        chain_state,
    );
    pending.len() < 2
        && pending.back().is_none_or(|frame| frame.committed())
        && (!must_be_empty || pending.is_empty())
}

pub(crate) fn record_ready<P: PendingFrame>(
    pending: &mut VecDeque<P>,
    peer: usize,
    fence: Fence,
    graph: usize,
) -> Result<()> {
    let frame = pending
        .iter_mut()
        .find(|frame| frame.fence() == fence)
        .ok_or_else(|| invalid("unexpected rank readiness fence"))?;
    if frame.graph() != graph || frame.ready()[peer] || frame.committed() {
        return Err(invalid("rank readiness identity or state differs"));
    }
    frame.ready_mut()[peer] = true;
    Ok(())
}

pub(crate) fn record_local_completion<P: PendingFrame>(
    pending: &mut VecDeque<P>,
    completion: FrameCompletion,
) -> Result<()> {
    let frame = pending
        .iter_mut()
        .find(|frame| frame.fence() == completion.fence)
        .ok_or_else(|| invalid("unexpected rank-zero completion fence"))?;
    if !frame.committed() || frame.graph() != completion.graph_index {
        return Err(invalid("rank-zero completion identity or state differs"));
    }
    if frame.completions()[0].is_some() {
        return Err(invalid("duplicate rank-zero completion"));
    }
    frame.completions_mut()[0] = Some(completion);
    Ok(())
}

pub(crate) fn record_peer_completion<P: PendingFrame>(
    pending: &mut VecDeque<P>,
    peer: usize,
    completion: FrameCompletion,
) -> Result<()> {
    let expected = pending
        .iter_mut()
        .find(|frame| frame.completions()[peer + 1].is_none())
        .ok_or_else(|| invalid("unexpected rank completion"))?;
    if !expected.committed()
        || expected.fence() != completion.fence
        || expected.graph() != completion.graph_index
    {
        return Err(invalid("rank completion order or identity differs"));
    }
    expected.completions_mut()[peer + 1] = Some(completion);
    Ok(())
}

pub(crate) fn ready_to_commit<P: PendingFrame>(frame: &P) -> bool {
    !frame.committed() && frame.ready().iter().all(|ready| *ready)
}

pub(crate) fn dispatch_commit<P>(
    peers: &mut [P],
    mut send: impl FnMut(&mut P) -> Result<()>,
) -> Result<()> {
    for peer in peers {
        send(peer)?;
    }
    Ok(())
}

pub(crate) fn commit_and_launch<P>(
    peers: &mut [P],
    send: impl FnMut(&mut P) -> Result<()>,
    local_submit: impl FnOnce() -> Result<()>,
) -> Result<()> {
    dispatch_commit(peers, send)?;
    local_submit()
}

pub(crate) fn pop_completed_front<P: PendingFrame>(pending: &mut VecDeque<P>) -> Option<P> {
    if !pending
        .front()
        .is_some_and(|frame| frame.completions().iter().all(Option::is_some))
    {
        return None;
    }
    pending.pop_front()
}

fn host_output_bindings<'a>(
    manifest: &'a ExecutionManifest,
    graph_index: usize,
    descriptor: &'a GraphDescriptor,
) -> impl Iterator<Item = &'a OutputReadback> + 'a {
    descriptor
        .output_bindings
        .iter()
        .filter(move |binding| !manifest.is_video_output(graph_index, &binding.buffer_name))
}

/// Verify that a peer rank's bulk output readbacks agree with rank zero's copies.
///
/// A binding with `rank_zero_only == false` is copied on every rank, and every rank
/// registers that buffer with the same dtype, shape, and extent. Rank zero reports one
/// host-readback copy per non-video declared binding in declaration order, and one
/// NVENC-encoded entry in `video_outputs` per `VIDEO_NV12_U8` binding in declaration
/// order; peers report one copy per all-rank binding in declaration order and no video
/// outputs. Each all-rank copy must be present on both ranks with equal dtype, shape,
/// and bytes. The published completion keeps rank zero's copy. `OutputReadback` declares
/// no shard layout, so distinct per-rank contents are a contract violation rather than
/// an output to assemble.
fn validate_root_outputs<'a>(
    root: &FrameCompletion,
    manifest: &'a ExecutionManifest,
) -> Result<&'a GraphDescriptor> {
    let descriptor = manifest
        .graphs
        .get(root.graph_index)
        .ok_or_else(|| invalid("rank-zero completion references an unknown graph"))?;
    let host_count = host_output_bindings(manifest, root.graph_index, descriptor).count();
    if root.outputs.len() != host_count
        || root
            .outputs
            .iter()
            .zip(host_output_bindings(manifest, root.graph_index, descriptor))
            .any(|(output, binding)| output.buffer_name != binding.buffer_name)
    {
        return Err(invalid(
            "rank-zero output readbacks differ from the graph bindings",
        ));
    }
    let video_bindings = || {
        descriptor
            .output_bindings
            .iter()
            .filter(|binding| manifest.is_video_output(root.graph_index, &binding.buffer_name))
    };
    if root.video_outputs.len() != video_bindings().count()
        || root
            .video_outputs
            .iter()
            .zip(video_bindings())
            .any(|(output, binding)| output.buffer_name != binding.buffer_name)
    {
        return Err(invalid(
            "rank-zero video outputs differ from the graph bindings",
        ));
    }
    Ok(descriptor)
}

pub(crate) fn agree_outputs(
    root: &FrameCompletion,
    peer: &FrameCompletion,
    manifest: &ExecutionManifest,
) -> Result<()> {
    let descriptor = validate_root_outputs(root, manifest)?;
    if !peer.video_outputs.is_empty() {
        return Err(invalid(
            "peer reported video outputs for a rank-zero-only binding",
        ));
    }
    let all_rank_copies = || {
        host_output_bindings(manifest, root.graph_index, descriptor)
            .zip(&root.outputs)
            .filter(|(binding, _)| !binding.rank_zero_only)
    };
    if peer.outputs.len() != all_rank_copies().count() {
        return Err(invalid(
            "peer output readback count differs from the graph bindings",
        ));
    }
    for ((binding, output), copy) in all_rank_copies().zip(&peer.outputs) {
        if copy.buffer_name != binding.buffer_name
            || copy.dtype != output.dtype
            || copy.shape != output.shape
            || copy.bytes != output.bytes
        {
            return Err(invalid(format!(
                "output readback {:?} differs between rank zero and the peer",
                binding.buffer_name
            )));
        }
    }
    Ok(())
}

pub(crate) const OUTPUT_DIGEST_BYTES: usize = 32;

/// Compact digest of one all-rank output readback carried over a socket `COMPLETE` packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OutputDigest {
    pub buffer_name: String,
    pub nbytes: usize,
    pub digest: [u8; OUTPUT_DIGEST_BYTES],
}

/// Compute the 32-byte Blake2b-256 digest of an output readback payload.
pub(crate) fn output_digest(bytes: &[u8]) -> [u8; OUTPUT_DIGEST_BYTES] {
    use blake2::{Blake2b, Digest, digest::consts::U32};
    Blake2b::<U32>::digest(bytes).into()
}

/// Compute rank zero's expected `(buffer_name, nbytes, blake2b-256)` digests for every
/// all-rank host output binding of `root.graph_index` once per completing frame.
pub(crate) fn root_output_digests(
    root: &FrameCompletion,
    manifest: &ExecutionManifest,
) -> Result<Vec<OutputDigest>> {
    let descriptor = validate_root_outputs(root, manifest)?;
    Ok(host_output_bindings(manifest, root.graph_index, descriptor)
        .zip(&root.outputs)
        .filter(|(binding, _)| !binding.rank_zero_only)
        .map(|(binding, output)| OutputDigest {
            buffer_name: binding.buffer_name.clone(),
            nbytes: output.bytes.len(),
            digest: output_digest(&output.bytes),
        })
        .collect())
}

/// Verify that a socket peer's `(nbytes, blake2b-256)` output digests match rank zero's copies.
pub(crate) fn agree_output_digests(
    root_digests: &[OutputDigest],
    peer_digests: &[OutputDigest],
) -> Result<()> {
    if peer_digests.len() != root_digests.len() {
        return Err(invalid(
            "peer output readback count differs from the graph bindings",
        ));
    }
    for (expected, actual) in root_digests.iter().zip(peer_digests) {
        if actual.buffer_name != expected.buffer_name
            || actual.nbytes != expected.nbytes
            || actual.digest != expected.digest
        {
            return Err(invalid(format!(
                "output readback {:?} differs between rank zero and the peer",
                expected.buffer_name
            )));
        }
    }
    Ok(())
}

pub(crate) fn format_completion_deadline_error<P: PendingFrame>(
    frame: &P,
    manifest: &ExecutionManifest,
    elapsed: Duration,
    pending_count: usize,
) -> String {
    let mut message = String::from("tensor-parallel graph completion deadline expired:");
    match manifest.graphs.get(frame.graph()) {
        Some(graph) => {
            let _ = write!(
                message,
                " graph={} (index={}, kind={:?}, batch={}, tokens={}, packed={})",
                graph.name,
                frame.graph(),
                graph.kind,
                graph.batch_capacity,
                graph.token_capacity,
                graph.packed_tokens(),
            );
        }
        None => {
            let _ = write!(message, " graph=<unknown> (index={})", frame.graph());
        }
    }
    let mut ranks_done = Vec::new();
    let mut ranks_pending = Vec::new();
    for (rank, completion) in frame.completions().iter().enumerate() {
        if completion.is_some() {
            ranks_done.push(rank);
        } else {
            ranks_pending.push(rank);
        }
    }
    let _ = write!(
        message,
        " fence={} barrier={} committed={} pending={} elapsed_ms={} ranks_done={ranks_done:?} ranks_pending={ranks_pending:?}",
        frame.fence().0,
        frame.blocks_following(),
        frame.committed(),
        pending_count,
        elapsed.as_millis(),
    );
    if !frame.committed() && !frame.ready().is_empty() {
        let mut peers_ready = Vec::new();
        let mut peers_not_ready = Vec::new();
        for (peer, ready) in frame.ready().iter().enumerate() {
            if *ready {
                peers_ready.push(peer + 1);
            } else {
                peers_not_ready.push(peer + 1);
            }
        }
        let _ = write!(
            message,
            " peers_ready={peers_ready:?} peers_not_ready={peers_not_ready:?}",
        );
    }
    message
}
