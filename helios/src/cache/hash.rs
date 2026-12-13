/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::sync::OnceLock;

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
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u32` has no padding bytes and on little-endian targets its in-memory
        // representation is byte-for-byte identical to `u32::to_le_bytes()`.
        let bytes = unsafe {
            std::slice::from_raw_parts(tokens.as_ptr().cast::<u8>(), std::mem::size_of_val(tokens))
        };
        hash.update(bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for token in tokens {
            hash.update(token.to_le_bytes());
        }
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

/// Incremental token and conditioning identity for a single model/recipe.
/// Hash blocks contain 64 tokens independently of physical cache page geometry.
///
/// Events belong to token positions in the appended segment. Events at the same
/// position retain caller order. A boundary at N contains positions less than N;
/// appending conditioning at N cannot change that boundary's digest.
///
/// Block digests are computed lazily on demand. Querying block 0 (`block0_key()` or
/// `key_at(64)`) hashes only the first 64 tokens, allowing cold prefix-cache misses to
/// bypass hashing blocks `1..N/64` on the TTFT critical path while producing bit-identical
/// `PrefixKey` chains whenever full boundaries are needed (warm hits or checkpoint publication).
#[derive(Clone, Debug)]
pub struct PrefixHistory {
    identity: [u8; 32],
    root: PrefixKey,
    block0: OnceLock<PrefixKey>,
    boundaries: OnceLock<Vec<PrefixKey>>,
    tokens: Vec<u32>,
    events: Vec<ConditioningEvent>,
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
            boundaries: OnceLock::new(),
            tokens: Vec::new(),
            events: Vec::new(),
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

    /// Computes and caches the aligned 64-token block-0 key without materializing
    /// blocks `1..N/64`.
    #[inline]
    pub fn block0_key(&self) -> Option<PrefixKey> {
        if self.tokens.len() < HASH_BLOCK_TOKENS {
            return None;
        }
        if let Some(boundaries) = self.boundaries.get()
            && boundaries.len() >= 2
        {
            return Some(boundaries[1]);
        }
        Some(*self.block0.get_or_init(|| {
            let base_hash = prefix_block_base_hasher(self.identity);
            let block0_events = self.events_in(0, HASH_BLOCK_TOKENS as u64);
            finalize_prefix_block(
                &base_hash,
                self.root,
                &self.tokens[..HASH_BLOCK_TOKENS],
                block0_events,
            )
        }))
    }

    fn materialize_boundaries(&self) -> &[PrefixKey] {
        self.boundaries.get_or_init(|| {
            let num_blocks = self.tokens.len() / HASH_BLOCK_TOKENS;
            let mut out = Vec::with_capacity(1 + num_blocks);
            out.push(self.root);
            if num_blocks == 0 {
                return out;
            }
            let base_hash = prefix_block_base_hasher(self.identity);
            let mut parent = self.root;
            let mut start_block = 0usize;
            if let Some(&b0) = self.block0.get() {
                out.push(b0);
                parent = b0;
                start_block = 1;
            }
            let mut event_index = if self.events.is_empty() || start_block == 0 {
                0
            } else {
                let start_pos = (start_block * HASH_BLOCK_TOKENS) as u64;
                self.events.partition_point(|e| e.position < start_pos)
            };
            for block_idx in start_block..num_blocks {
                let tok_start = block_idx * HASH_BLOCK_TOKENS;
                let block_end_pos = ((block_idx + 1) * HASH_BLOCK_TOKENS) as u64;
                let ev_start = event_index;
                while event_index < self.events.len()
                    && self.events[event_index].position < block_end_pos
                {
                    event_index += 1;
                }
                let boundary = finalize_prefix_block(
                    &base_hash,
                    parent,
                    &self.tokens[tok_start..tok_start + HASH_BLOCK_TOKENS],
                    &self.events[ev_start..event_index],
                );
                if block_idx == 0 {
                    let _ = self.block0.set(boundary);
                }
                out.push(boundary);
                parent = boundary;
            }
            out
        })
    }

    #[cfg(test)]
    pub fn is_materialized(&self) -> bool {
        self.boundaries.get().is_some()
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
        let boundaries = self.materialize_boundaries();
        let index = end / HASH_BLOCK_TOKENS;
        let parent = *boundaries.get(index)?;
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
        &self.materialize_boundaries()[1..]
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
        // Only hash incrementally if boundaries were already materialized; cold prompts stay
        // unmaterialized so prefix-cache lookup can early-exit on block 0.
        if let Some(boundaries) = self.boundaries.get_mut() {
            let target_blocks = self.tokens.len() / HASH_BLOCK_TOKENS;
            let already_hashed = boundaries.len() - 1;
            if target_blocks > already_hashed {
                boundaries.reserve(target_blocks - already_hashed);
                let base_hash = prefix_block_base_hasher(self.identity);
                let mut parent = *boundaries.last().unwrap();
                let start_pos = (already_hashed * HASH_BLOCK_TOKENS) as u64;
                let mut event_index = if self.events.is_empty() {
                    0
                } else {
                    self.events.partition_point(|e| e.position < start_pos)
                };
                for block_idx in already_hashed..target_blocks {
                    let tok_start = block_idx * HASH_BLOCK_TOKENS;
                    let block_end_pos = ((block_idx + 1) * HASH_BLOCK_TOKENS) as u64;
                    let ev_start = event_index;
                    while event_index < self.events.len()
                        && self.events[event_index].position < block_end_pos
                    {
                        event_index += 1;
                    }
                    let boundary = finalize_prefix_block(
                        &base_hash,
                        parent,
                        &self.tokens[tok_start..tok_start + HASH_BLOCK_TOKENS],
                        &self.events[ev_start..event_index],
                    );
                    if block_idx == 0 {
                        let _ = self.block0.set(boundary);
                    }
                    boundaries.push(boundary);
                    parent = boundary;
                }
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
        let identity: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
        let num_blocks = 2048;
        let total_tokens = num_blocks * HASH_BLOCK_TOKENS + 19;
        let tokens: Vec<u32> = (0..total_tokens)
            .map(|i| ((i as u32).wrapping_mul(2654435761)) ^ 0xA5A5_5A5A)
            .collect();

        let mut history = PrefixHistory::new(identity);
        history.append(&tokens, &[]).unwrap();
        assert!(!history.is_materialized());
        let b0 = history.block0_key().unwrap();
        assert!(!history.is_materialized(), "block0_key must not materialize full chain");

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
}
