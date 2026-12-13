/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::sync::{Mutex, OnceLock};
#[cfg(test)]
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};

use crate::Result;

pub use flare_selene::{HASH_BLOCK_TOKENS, PrefixKey};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConditioningEvent {
    pub position: u64,
    pub identity: [u8; 32],
}

#[inline]
fn update_tokens_le(hash: &mut Blake2b<U16>, tokens: &[u32]) {
    let mut buf = [0u8; HASH_BLOCK_TOKENS * 4];
    for chunk in tokens.chunks(HASH_BLOCK_TOKENS) {
        for (dst, &token) in buf.chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&token.to_le_bytes());
        }
        hash.update(&buf[..chunk.len() * 4]);
    }
}

const PREFIX_BLOCK_DOMAIN: &[u8; 22] = b"flare-prefix-block-v1\0";

#[inline]
fn prefix_block_base_hasher(identity: [u8; 32]) -> Blake2b<U16> {
    let mut hash = Blake2b::<U16>::new();
    hash.update(PREFIX_BLOCK_DOMAIN);
    hash.update(identity);
    hash
}

#[inline]
fn finalize_prefix_block(
    base_hash: &Blake2b<U16>,
    parent: PrefixKey,
    tokens: &[u32],
    events: &[ConditioningEvent],
) -> PrefixKey {
    debug_assert_eq!(tokens.len(), HASH_BLOCK_TOKENS);
    let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
    let mut hash = base_hash.clone();
    let mut header = [0u8; 24];
    header[..16].copy_from_slice(&parent.digest);
    header[16..24].copy_from_slice(&consumed_tokens.to_le_bytes());
    hash.update(header);
    update_tokens_le(&mut hash, tokens);
    if events.is_empty() {
        hash.update([0u8; 8]);
    } else {
        hash.update((events.len() as u64).to_le_bytes());
        for event in events {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
    }
    PrefixKey {
        consumed_tokens,
        digest: hash.finalize().into(),
    }
}

#[inline]
fn hash_prefix_tail(
    identity: [u8; 32],
    parent: PrefixKey,
    consumed_tokens: u64,
    tokens: &[u32],
    events: &[ConditioningEvent],
) -> PrefixKey {
    let mut hash = Blake2b::<U16>::new();
    hash.update(b"flare-prefix-tail-v1\0");
    hash.update(identity);
    hash.update(parent.digest);
    hash.update(consumed_tokens.to_le_bytes());
    update_tokens_le(&mut hash, tokens);
    hash.update((events.len() as u64).to_le_bytes());
    for event in events {
        hash.update(event.position.to_le_bytes());
        hash.update(event.identity);
    }
    PrefixKey {
        consumed_tokens,
        digest: hash.finalize().into(),
    }
}

fn append_hashed_blocks(
    identity: [u8; 32],
    tokens: &[u32],
    events: &[ConditioningEvent],
    block0: &OnceLock<[u8; 16]>,
    #[cfg(test)] block_hash_count: &AtomicUsize,
    out: &mut Vec<PrefixKey>,
    start_block: usize,
    target_blocks: usize,
) {
    debug_assert!(target_blocks > start_block);
    debug_assert_eq!(out.len(), start_block + 1);
    out.reserve(target_blocks - start_block);
    let base_hash = prefix_block_base_hasher(identity);
    let mut parent = *out.last().expect("boundaries always start with root");
    let mut event_index = if events.is_empty() || start_block == 0 {
        0
    } else {
        let start_pos = (start_block * HASH_BLOCK_TOKENS) as u64;
        events.partition_point(|e| e.position < start_pos)
    };
    for block_idx in start_block..target_blocks {
        let tok_start = block_idx * HASH_BLOCK_TOKENS;
        let block_end_pos = ((block_idx + 1) * HASH_BLOCK_TOKENS) as u64;
        let ev_start = event_index;
        while event_index < events.len() && events[event_index].position < block_end_pos {
            event_index += 1;
        }
        let boundary = finalize_prefix_block(
            &base_hash,
            parent,
            &tokens[tok_start..tok_start + HASH_BLOCK_TOKENS],
            &events[ev_start..event_index],
        );
        #[cfg(test)]
        block_hash_count.fetch_add(1, Ordering::Relaxed);
        if block_idx == 0 {
            let _ = block0.set(boundary.digest);
        }
        out.push(boundary);
        parent = boundary;
    }
}

/// Incremental token and conditioning identity for a single model/recipe.
/// Hash blocks contain 64 tokens independently of physical cache page geometry.
///
/// Events belong to token positions in the appended segment. Events at the same
/// position retain caller order. A boundary at N contains positions less than N;
/// appending conditioning at N cannot change that boundary's digest.
///
/// Block digests are computed lazily and incrementally on demand. Querying block 0
/// (`block0_digest()`, `block0_key()`, or `key_at(64)`) hashes only the first 64 tokens,
/// and `key_at(n)` / `bucket_at(n)` extend cached block digests only through `n / 64`,
/// allowing GPU-only cold misses and short shared-prefix probes to bypass hashing blocks
/// beyond the queried endpoint while producing bit-identical `PrefixKey` chains.
/// Non-empty host-store and Selene pool lookups still materialize the full chain via
/// `aligned_boundaries()`.
#[derive(Debug)]
pub struct PrefixHistory {
    identity: [u8; 32],
    root: PrefixKey,
    block0: OnceLock<[u8; 16]>,
    partial_boundaries: Mutex<Vec<PrefixKey>>,
    full_boundaries: OnceLock<Vec<PrefixKey>>,
    tokens: Vec<u32>,
    events: Vec<ConditioningEvent>,
    #[cfg(test)]
    block_hash_count: Arc<AtomicUsize>,
}

impl Clone for PrefixHistory {
    fn clone(&self) -> Self {
        let block0 = OnceLock::new();
        if let Some(&digest) = self.block0.get() {
            let _ = block0.set(digest);
        }
        let full_boundaries = OnceLock::new();
        let partial = if let Some(full) = self.full_boundaries.get() {
            let _ = full_boundaries.set(full.clone());
            Vec::new()
        } else {
            self.partial_boundaries
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        };
        Self {
            identity: self.identity,
            root: self.root,
            block0,
            partial_boundaries: Mutex::new(partial),
            full_boundaries,
            tokens: self.tokens.clone(),
            events: self.events.clone(),
            #[cfg(test)]
            block_hash_count: Arc::clone(&self.block_hash_count),
        }
    }
}

impl PrefixHistory {
    pub fn new(identity: [u8; 32]) -> Self {
        Self::with_core_parameters(identity, std::iter::empty::<(&str, f32)>())
    }

    pub fn with_core_parameters<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
    ) -> Self {
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-root-v1\0");
        hash.update(identity);
        for (name, value) in parameters {
            let value = crate::model::contract::canonical_core_parameter(value);
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update(value.to_bits().to_le_bytes());
        }
        let root = PrefixKey {
            consumed_tokens: 0,
            digest: hash.finalize().into(),
        };
        Self {
            identity,
            root,
            block0: OnceLock::new(),
            partial_boundaries: Mutex::new(Vec::new()),
            full_boundaries: OnceLock::new(),
            tokens: Vec::new(),
            events: Vec::new(),
            #[cfg(test)]
            block_hash_count: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    pub fn token_count(&self) -> u64 {
        self.tokens.len() as u64
    }

    #[inline]
    fn events_in(&self, start: u64, end: u64) -> &[ConditioningEvent] {
        if self.events.is_empty() {
            return &[];
        }
        let first = self.events.partition_point(|e| e.position < start);
        let last = self.events.partition_point(|e| e.position < end);
        &self.events[first..last]
    }

    /// Computes and caches the aligned 64-token block-0 digest without materializing
    /// blocks `1..N/64`.
    #[inline]
    pub fn block0_digest(&self) -> Option<[u8; 16]> {
        if self.tokens.len() < HASH_BLOCK_TOKENS {
            return None;
        }
        Some(*self.block0.get_or_init(|| {
            if let Some(full) = self.full_boundaries.get()
                && full.len() >= 2
            {
                return full[1].digest;
            }
            let base_hash = prefix_block_base_hasher(self.identity);
            let block0_events = self.events_in(0, HASH_BLOCK_TOKENS as u64);
            #[cfg(test)]
            self.block_hash_count.fetch_add(1, Ordering::Relaxed);
            finalize_prefix_block(
                &base_hash,
                self.root,
                &self.tokens[..HASH_BLOCK_TOKENS],
                block0_events,
            )
            .digest
        }))
    }

    /// Computes and caches the aligned 64-token block-0 key without materializing
    /// blocks `1..N/64`.
    #[inline]
    pub fn block0_key(&self) -> Option<PrefixKey> {
        self.block0_digest().map(|digest| PrefixKey {
            consumed_tokens: HASH_BLOCK_TOKENS as u64,
            digest,
        })
    }

    fn boundary_at(&self, block_idx: usize) -> PrefixKey {
        if let Some(full) = self.full_boundaries.get() {
            return full[block_idx];
        }
        let mut partial = self
            .partial_boundaries
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if partial.len() <= block_idx {
            if partial.is_empty() {
                partial.push(self.root);
            }
            if partial.len() == 1
                && let Some(&b0_digest) = self.block0.get()
            {
                partial.push(PrefixKey {
                    consumed_tokens: HASH_BLOCK_TOKENS as u64,
                    digest: b0_digest,
                });
            }
            let already_hashed = partial.len() - 1;
            if block_idx > already_hashed {
                append_hashed_blocks(
                    self.identity,
                    &self.tokens,
                    &self.events,
                    &self.block0,
                    #[cfg(test)]
                    &self.block_hash_count,
                    &mut partial,
                    already_hashed,
                    block_idx,
                );
            }
        }
        partial[block_idx]
    }

    fn materialize_full_boundaries(&self) -> &[PrefixKey] {
        self.full_boundaries.get_or_init(|| {
            let num_blocks = self.tokens.len() / HASH_BLOCK_TOKENS;
            let mut out = {
                let mut partial = self
                    .partial_boundaries
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut *partial)
            };
            if out.is_empty() {
                out.push(self.root);
            }
            if out.len() == 1
                && num_blocks > 0
                && let Some(&b0_digest) = self.block0.get()
            {
                out.push(PrefixKey {
                    consumed_tokens: HASH_BLOCK_TOKENS as u64,
                    digest: b0_digest,
                });
            }
            let already_hashed = out.len() - 1;
            if num_blocks > already_hashed {
                append_hashed_blocks(
                    self.identity,
                    &self.tokens,
                    &self.events,
                    &self.block0,
                    #[cfg(test)]
                    &self.block_hash_count,
                    &mut out,
                    already_hashed,
                    num_blocks,
                );
            }
            out
        })
    }

    #[cfg(test)]
    pub fn is_materialized(&self) -> bool {
        self.full_boundaries.get().is_some()
            || !self
                .partial_boundaries
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
    }

    #[cfg(test)]
    pub fn materialized_blocks(&self) -> usize {
        if let Some(full) = self.full_boundaries.get() {
            return full.len().saturating_sub(1);
        }
        self.partial_boundaries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
            .saturating_sub(1)
    }

    #[cfg(test)]
    pub fn block_hash_count(&self) -> usize {
        self.block_hash_count.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn block_hash_counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.block_hash_count)
    }

    pub fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
        let end = usize::try_from(consumed_tokens).ok()?;
        if end > self.tokens.len() {
            return None;
        }
        if end == 0 {
            return Some(self.root);
        }
        if end < HASH_BLOCK_TOKENS {
            return Some(hash_prefix_tail(
                self.identity,
                self.root,
                consumed_tokens,
                &self.tokens[..end],
                self.events_in(0, consumed_tokens),
            ));
        }
        if end == HASH_BLOCK_TOKENS {
            return self.block0_key();
        }
        if end < 2 * HASH_BLOCK_TOKENS {
            let parent = self.block0_key()?;
            return Some(hash_prefix_tail(
                self.identity,
                parent,
                consumed_tokens,
                &self.tokens[HASH_BLOCK_TOKENS..end],
                self.events_in(HASH_BLOCK_TOKENS as u64, consumed_tokens),
            ));
        }
        let index = end / HASH_BLOCK_TOKENS;
        let parent = self.boundary_at(index);
        if end.is_multiple_of(HASH_BLOCK_TOKENS) {
            return Some(parent);
        }
        let start = index * HASH_BLOCK_TOKENS;
        Some(hash_prefix_tail(
            self.identity,
            parent,
            consumed_tokens,
            &self.tokens[start..end],
            self.events_in(start as u64, consumed_tokens),
        ))
    }

    pub fn aligned_boundaries(&self) -> &[PrefixKey] {
        &self.materialize_full_boundaries()[1..]
    }

    /// Digest of the aligned boundary at or below `consumed_tokens`, which keys
    /// every endpoint inside that hash block in host-store buckets.
    pub fn bucket_at(&self, consumed_tokens: u64) -> Option<[u8; 16]> {
        let aligned = consumed_tokens - consumed_tokens % HASH_BLOCK_TOKENS as u64;
        self.key_at(aligned).map(|key| key.digest)
    }

    pub fn append(&mut self, tokens: &[u32], events: &[ConditioningEvent]) -> Result<()> {
        let start = self.token_count();
        let end = start
            .checked_add(tokens.len() as u64)
            .ok_or("token length overflow")?;
        let mut last_position = start;
        for event in events {
            if event.position < last_position || event.position >= end {
                return Err(
                    "conditioning events must be ordered within the appended token segment".into(),
                );
            }
            last_position = event.position;
        }
        self.tokens.extend_from_slice(tokens);
        self.events.extend_from_slice(events);
        // Only hash incrementally if full boundaries were already materialized; cold and
        // partially-probed prompts remain lazy through `partial_boundaries`.
        if let Some(boundaries) = self.full_boundaries.get_mut() {
            let target_blocks = self.tokens.len() / HASH_BLOCK_TOKENS;
            let already_hashed = boundaries.len() - 1;
            if target_blocks > already_hashed {
                append_hashed_blocks(
                    self.identity,
                    &self.tokens,
                    &self.events,
                    &self.block0,
                    #[cfg(test)]
                    &self.block_hash_count,
                    boundaries,
                    already_hashed,
                    target_blocks,
                );
            }
        }
        Ok(())
    }
}

impl flare_selene::History for PrefixHistory {
    fn token_count(&self) -> u64 {
        PrefixHistory::token_count(self)
    }

    fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
        PrefixHistory::key_at(self, consumed_tokens)
    }

    fn aligned_boundaries(&self) -> &[PrefixKey] {
        PrefixHistory::aligned_boundaries(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_prefix_block(
        identity: [u8; 32],
        parent: PrefixKey,
        tokens: &[u32],
        events: &[ConditioningEvent],
    ) -> PrefixKey {
        assert_eq!(tokens.len(), HASH_BLOCK_TOKENS);
        let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-block-v1\0");
        hash.update(identity);
        hash.update(parent.digest);
        hash.update(consumed_tokens.to_le_bytes());
        for token in tokens {
            hash.update(token.to_le_bytes());
        }
        hash.update((events.len() as u64).to_le_bytes());
        for event in events {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
        PrefixKey {
            consumed_tokens,
            digest: hash.finalize().into(),
        }
    }

    #[test]
    fn lazy_prefix_history_preseeded_hasher_bit_exact_with_reference() {
        let identity: [u8; 32] =
            std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
        let num_blocks = 2048;
        let total_tokens = num_blocks * HASH_BLOCK_TOKENS + 19;
        let tokens: Vec<u32> = (0..total_tokens)
            .map(|i| ((i as u32).wrapping_mul(2654435761)) ^ 0xA5A5_5A5A)
            .collect();

        let mut history = PrefixHistory::new(identity);
        history.append(&tokens, &[]).unwrap();
        assert!(!history.is_materialized());
        let b0 = history.block0_key().unwrap();
        assert!(
            !history.is_materialized(),
            "block0_key must not materialize full chain"
        );

        let mut parent = history.key_at(0).unwrap();
        assert_eq!(
            b0,
            reference_prefix_block(identity, parent, &tokens[..HASH_BLOCK_TOKENS], &[])
        );

        let aligned = history.aligned_boundaries();
        assert!(history.is_materialized());
        assert_eq!(aligned.len(), num_blocks);
        for (block_idx, &actual) in aligned.iter().enumerate() {
            let start = block_idx * HASH_BLOCK_TOKENS;
            let expected = reference_prefix_block(
                identity,
                parent,
                &tokens[start..start + HASH_BLOCK_TOKENS],
                &[],
            );
            assert_eq!(
                actual, expected,
                "block {block_idx} digest diverged from reference Blake2b<U16>"
            );
            parent = expected;
        }

        let events = vec![
            ConditioningEvent {
                position: 0,
                identity: [0x11; 32],
            },
            ConditioningEvent {
                position: 64,
                identity: [0x22; 32],
            },
            ConditioningEvent {
                position: 191,
                identity: [0x33; 32],
            },
        ];
        let mut whole = PrefixHistory::new(identity);
        whole.append(&tokens[..320], &events).unwrap();

        let mut piecewise = PrefixHistory::new(identity);
        piecewise.append(&tokens[..17], &events[..1]).unwrap();
        piecewise.append(&tokens[17..135], &events[1..2]).unwrap();
        piecewise.append(&tokens[135..320], &events[2..]).unwrap();
        assert_eq!(piecewise.aligned_boundaries(), whole.aligned_boundaries());
        assert_eq!(piecewise.key_at(320), whole.key_at(320));
    }

    #[test]
    fn bounded_key_at_and_bucket_at_only_hash_through_queried_endpoint() {
        let identity = [0x42; 32];
        let num_blocks = 64; // 4096 tokens
        let tokens: Vec<u32> = (0..(num_blocks * HASH_BLOCK_TOKENS + 17))
            .map(|i| (i as u32).wrapping_mul(17).wrapping_add(3))
            .collect();
        let mut history = PrefixHistory::new(identity);
        history.append(&tokens, &[]).unwrap();

        assert!(!history.is_materialized());
        assert_eq!(history.materialized_blocks(), 0);
        assert_eq!(history.block_hash_count(), 0);

        // Querying 128 tokens must hash only blocks 0..2, not all 64 blocks.
        let k128 = history.key_at(128).unwrap();
        assert_eq!(history.materialized_blocks(), 2);
        assert_eq!(history.block_hash_count(), 2);

        // Querying bucket_at(260) aligns to 256 (block 4) and reuses blocks 0..2.
        let b260 = history.bucket_at(260).unwrap();
        assert_eq!(b260, history.key_at(256).unwrap().digest);
        assert_eq!(history.materialized_blocks(), 4);
        assert_eq!(history.block_hash_count(), 4);

        // Re-querying an already-hashed endpoint performs zero additional block hashes.
        assert_eq!(history.key_at(128).unwrap(), k128);
        assert_eq!(history.block_hash_count(), 4);

        // Appending more tokens to a partially-materialized history keeps it bounded.
        let extra: Vec<u32> = (0..128).map(|i| 90_000 + i).collect();
        history.append(&extra, &[]).unwrap();
        assert_eq!(history.materialized_blocks(), 4);
        assert_eq!(history.block_hash_count(), 4);

        // Cloning preserves partially materialized boundaries without re-hashing.
        let cloned = history.clone();
        assert_eq!(cloned.materialized_blocks(), 4);
        assert_eq!(cloned.key_at(256).unwrap().digest, b260);
        assert_eq!(cloned.block_hash_count(), 4);

        // Materializing full boundaries reuses blocks 0..4 and hashes only the remainder.
        let total_blocks = (tokens.len() + extra.len()) / HASH_BLOCK_TOKENS;
        let full = history.aligned_boundaries();
        assert_eq!(full.len(), total_blocks);
        assert_eq!(history.materialized_blocks(), total_blocks);
        assert_eq!(history.block_hash_count(), total_blocks);
        assert_eq!(full[1], k128);
        assert_eq!(full[3].digest, b260);

        // Appending after full materialization extends full_boundaries incrementally.
        let tail: Vec<u32> = (0..64).map(|i| 190_000 + i).collect();
        history.append(&tail, &[]).unwrap();
        assert_eq!(history.aligned_boundaries().len(), total_blocks + 1);
        assert_eq!(history.block_hash_count(), total_blocks + 1);

        let mut reference = PrefixHistory::new(identity);
        reference.append(&tokens, &[]).unwrap();
        reference.append(&extra, &[]).unwrap();
        reference.append(&tail, &[]).unwrap();
        assert_eq!(history.aligned_boundaries(), reference.aligned_boundaries());
    }
}
