/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native Rust DS4.1 zero-allocation pre-tokenizer and lock-free BPE fast path.
//!
//! At tokenizer load time, [`Ds41FastTokenizer::try_from_json_bytes`] strictly fingerprints the
//! exact DeepSeek V4.1 `tokenizer.json` specification (no-op normalizer, 3-regex `Split(Isolated)`
//! + `ByteLevel(add_prefix_space=false, use_regex=false)` pre-tokenizer, ByteLevel post-processor
//! with `trim_offsets=false`, standard BPE without dropout/unk/prefix/suffix/byte_fallback, and
//! plain added tokens with `lstrip=rstrip=single_word=false`). Any other tokenizer automatically
//! falls back to the reference `tokenizers` crate.
//!
//! Eliminates `tokenizers` + `onig` 3-pass regex overhead (`~1.85 MB/s/core`) and global
//! `RwLock<Cache>` BPE contention by running:
//! 1. A single-pass zero-allocation ASCII-fast-path UTF-8 state machine reproducing the exact
//!    3-regex `Split(Isolated)` + `ByteLevel` mapping (using Oniguruma 69.9.3's exact Unicode
//!    property tables in [`super::ds41_unicode`]).
//! 2. A read-only flat open-addressed BPE merge table paired with a lock-free `thread_local!`
//!    direct-mapped piece cache and hybrid stack/heap BPE merge loop.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value as Json;
use tokenizers::Tokenizer;

use super::ds41_unicode::{
    ASCII_CLASS, CLS_LETTER, CLS_MARK, CLS_NUM, CLS_PUNCT_SYM, CLS_SPACE, classify_non_ascii,
    is_cjk_kana,
};

const DS41_REGEX_NUM: &str = r"\p{N}{1,3}";
const DS41_REGEX_CJK: &str = "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+";
const DS41_REGEX_MAIN: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|"##,
    "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|",
    " ?[\\p{P}\\p{S}]+[\r\n]*|",
    "\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
);

static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

const PAIR_EMPTY_KEY: u64 = u64::MAX;

#[repr(C)]
#[derive(Clone, Copy)]
struct PairSlot {
    key: u64,
    rank: u32,
    merged_id: u32,
}

struct FlatPairTable {
    slots: Box<[PairSlot]>,
    mask: usize,
    shift: u32,
}

impl FlatPairTable {
    fn build(entries: &[(u32, u32, u32, u32)]) -> Self {
        // Target <= 30% load factor for ~1.15 avg probes in L2/L3 cache.
        let min_cap = entries.len().saturating_mul(4).max(16);
        let cap = min_cap.next_power_of_two();
        let mask = cap - 1;
        let shift = 64 - cap.trailing_zeros();
        let mut slots = vec![
            PairSlot {
                key: PAIR_EMPTY_KEY,
                rank: 0,
                merged_id: 0,
            };
            cap
        ]
        .into_boxed_slice();
        for &(a, b, rank, merged_id) in entries {
            let key = ((a as u64) << 32) | (b as u64);
            let mut idx = Self::hash_idx(key, shift, mask);
            loop {
                if slots[idx].key == PAIR_EMPTY_KEY || slots[idx].key == key {
                    slots[idx] = PairSlot {
                        key,
                        rank,
                        merged_id,
                    };
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }
        Self { slots, mask, shift }
    }

    #[inline(always)]
    fn hash_idx(key: u64, shift: u32, mask: usize) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> shift) as usize & mask
    }

    #[inline(always)]
    fn get(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let key = ((a as u64) << 32) | (b as u64);
        let mut idx = Self::hash_idx(key, self.shift, self.mask);
        loop {
            // SAFETY: `idx` is masked by `self.mask == self.slots.len() - 1`.
            let slot = unsafe { *self.slots.get_unchecked(idx) };
            if slot.key == key {
                return Some((slot.rank, slot.merged_id));
            }
            if slot.key == PAIR_EMPTY_KEY {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

struct TrieNode {
    value: Option<u32>,
    edges: Vec<(u8, u32)>,
}

/// Exact `LeftmostLongest` byte-trie matcher mirroring `tokenizers`'s `DoubleArrayAhoCorasick`.
struct AddedTokenMatcher {
    first_byte: [bool; 256],
    first_byte_list: Vec<u8>,
    root_edges: [u32; 256],
    nodes: Vec<TrieNode>,
    has_newline: bool,
    has_space: bool,
    max_len: usize,
}

impl AddedTokenMatcher {
    fn build(tokens: &[(&str, u32)]) -> Option<Self> {
        if tokens.is_empty() {
            return None;
        }
        let mut first_byte = [false; 256];
        let mut root_edges = [0u32; 256];
        let mut nodes = vec![TrieNode {
            value: None,
            edges: Vec::new(),
        }];
        let mut has_newline = false;
        let mut has_space = false;
        let mut max_len = 0usize;
        for &(content, id) in tokens {
            let bytes = content.as_bytes();
            if bytes.is_empty() {
                continue;
            }
            max_len = max_len.max(bytes.len());
            if bytes.contains(&b'\n') || bytes.contains(&b'\r') {
                has_newline = true;
            }
            if bytes.contains(&b' ') {
                has_space = true;
            }
            let b0 = bytes[0];
            first_byte[b0 as usize] = true;
            let mut cur = if root_edges[b0 as usize] != 0 {
                root_edges[b0 as usize] as usize
            } else {
                let next_idx = nodes.len() as u32;
                nodes.push(TrieNode {
                    value: None,
                    edges: Vec::new(),
                });
                root_edges[b0 as usize] = next_idx;
                next_idx as usize
            };
            for &b in &bytes[1..] {
                let next = match nodes[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    Ok(pos) => nodes[cur].edges[pos].1 as usize,
                    Err(pos) => {
                        let next_idx = nodes.len() as u32;
                        nodes.push(TrieNode {
                            value: None,
                            edges: Vec::new(),
                        });
                        nodes[cur].edges.insert(pos, (b, next_idx));
                        next_idx as usize
                    }
                };
                cur = next;
            }
            nodes[cur].value = Some(id);
        }
        let first_byte_list: Vec<u8> = (0u8..=255)
            .filter(|&b| first_byte[b as usize])
            .collect();
        if first_byte_list.is_empty() {
            return None;
        }
        Some(Self {
            first_byte,
            first_byte_list,
            root_edges,
            nodes,
            has_newline,
            has_space,
            max_len,
        })
    }

    #[inline]
    fn find_next(&self, bytes: &[u8], mut pos: usize) -> Option<(usize, usize, u32)> {
        let len = bytes.len();
        while pos < len {
            // Fast skip to next possible starting byte (for DS4.1: only `<` or `0xEF`).
            match self.first_byte_list.as_slice() {
                [b0] => {
                    let b0 = *b0;
                    while pos < len && bytes[pos] != b0 {
                        pos += 1;
                    }
                }
                [b0, b1] => {
                    let (b0, b1) = (*b0, *b1);
                    while pos < len && bytes[pos] != b0 && bytes[pos] != b1 {
                        pos += 1;
                    }
                }
                _ => {
                    while pos < len && !self.first_byte[bytes[pos] as usize] {
                        pos += 1;
                    }
                }
            }
            if pos >= len {
                return None;
            }
            let mut cur = self.root_edges[bytes[pos] as usize] as usize;
            let mut best: Option<(usize, u32)> = self.nodes[cur].value.map(|id| (pos + 1, id));
            let mut k = pos + 1;
            while k < len {
                let b = bytes[k];
                let edges = &self.nodes[cur].edges;
                let found = if edges.len() <= 8 {
                    edges.iter().find(|&&(eb, _)| eb == b).map(|&(_, next)| next)
                } else {
                    edges
                        .binary_search_by_key(&b, |&(eb, _)| eb)
                        .ok()
                        .map(|idx| edges[idx].1)
                };
                let Some(next) = found else {
                    break;
                };
                cur = next as usize;
                k += 1;
                if let Some(id) = self.nodes[cur].value {
                    best = Some((k, id));
                }
            }
            if let Some((end, id)) = best {
                return Some((pos, end, id));
            }
            pos += 1;
        }
        None
    }
}

const PIECE_CACHE_BITS: usize = 12; // 4096 direct-mapped entries per worker thread (~360 KiB, L2-resident)
const PIECE_CACHE_SIZE: usize = 1 << PIECE_CACHE_BITS;
const PIECE_CACHE_MASK: usize = PIECE_CACHE_SIZE - 1;
const PIECE_CACHE_MAX_KEY_LEN: usize = 24;
const PIECE_CACHE_MAX_OUT_LEN: usize = 12;

#[derive(Clone, Copy)]
struct PieceCacheSlot {
    tok_id: u64,
    key_len: u8,
    out_len: u8,
    key: [u8; PIECE_CACHE_MAX_KEY_LEN],
    out: [u32; PIECE_CACHE_MAX_OUT_LEN],
}

impl Default for PieceCacheSlot {
    fn default() -> Self {
        Self {
            tok_id: 0,
            key_len: 0,
            out_len: 0,
            key: [0; PIECE_CACHE_MAX_KEY_LEN],
            out: [0; PIECE_CACHE_MAX_OUT_LEN],
        }
    }
}

struct ThreadPieceCache {
    slots: Box<[PieceCacheSlot]>,
}

impl ThreadPieceCache {
    fn new() -> Self {
        Self {
            slots: vec![PieceCacheSlot::default(); PIECE_CACHE_SIZE].into_boxed_slice(),
        }
    }
}

thread_local! {
    static PIECE_CACHE: RefCell<ThreadPieceCache> = RefCell::new(ThreadPieceCache::new());
}

#[inline(always)]
fn hash_short_piece(bytes: &[u8]) -> usize {
    // Fast FNV/FxHash-style word mixer for 2..=24 byte pieces.
    let mut h: u64 = (bytes.len() as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    let mut i = 0usize;
    let len = bytes.len();
    while i + 8 <= len {
        let word = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
        h = (h.rotate_left(5) ^ word).wrapping_mul(0x517C_C1B7_2722_0A95);
        i += 8;
    }
    if i + 4 <= len {
        let word = u32::from_ne_bytes(bytes[i..i + 4].try_into().unwrap()) as u64;
        h = (h.rotate_left(5) ^ word).wrapping_mul(0x517C_C1B7_2722_0A95);
        i += 4;
    }
    while i < len {
        h = (h.rotate_left(5) ^ bytes[i] as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        i += 1;
    }
    ((h ^ (h >> 32)) as usize) & PIECE_CACHE_MASK
}

fn gpt2_byte_to_char() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut mapped = [false; 256];
    for b in b'!'..=b'~' {
        map[b as usize] = b as char;
        mapped[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        map[b as usize] = b as char;
        mapped[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        map[b as usize] = b as char;
        mapped[b as usize] = true;
    }
    let mut extra = 0u32;
    for b in 0..256usize {
        if !mapped[b] {
            map[b] = char::from_u32(256 + extra).unwrap();
            extra += 1;
        }
    }
    map
}

#[inline(always)]
fn decode_utf8_char(bytes: &[u8], i: usize) -> (u32, usize) {
    // SAFETY: `bytes` is always valid UTF-8 and `i` is a valid char boundary `< bytes.len()`.
    let b0 = unsafe { *bytes.get_unchecked(i) };
    if b0 < 0x80 {
        return (b0 as u32, 1);
    }
    if b0 < 0xE0 {
        let b1 = unsafe { *bytes.get_unchecked(i + 1) };
        let cp = (((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32);
        return (cp, 2);
    }
    if b0 < 0xF0 {
        let b1 = unsafe { *bytes.get_unchecked(i + 1) };
        let b2 = unsafe { *bytes.get_unchecked(i + 2) };
        let cp =
            (((b0 & 0x0F) as u32) << 12) | (((b1 & 0x3F) as u32) << 6) | ((b2 & 0x3F) as u32);
        return (cp, 3);
    }
    let b1 = unsafe { *bytes.get_unchecked(i + 1) };
    let b2 = unsafe { *bytes.get_unchecked(i + 2) };
    let b3 = unsafe { *bytes.get_unchecked(i + 3) };
    let cp = (((b0 & 0x07) as u32) << 18)
        | (((b1 & 0x3F) as u32) << 12)
        | (((b2 & 0x3F) as u32) << 6)
        | ((b3 & 0x3F) as u32);
    (cp, 4)
}

#[inline(always)]
fn classify_at(bytes: &[u8], i: usize) -> (u32, usize, u8) {
    let b0 = unsafe { *bytes.get_unchecked(i) };
    if b0 < 0x80 {
        return (b0 as u32, 1, ASCII_CLASS[b0 as usize]);
    }
    let (cp, len) = decode_utf8_char(bytes, i);
    (cp, len, classify_non_ascii(cp))
}

#[inline(always)]
fn is_subspan_boundary(bytes: &[u8], i: usize) -> bool {
    if i >= bytes.len() {
        return true;
    }
    let b0 = unsafe { *bytes.get_unchecked(i) };
    if b0 < 0x80 {
        return ASCII_CLASS[b0 as usize] == CLS_NUM;
    }
    let (cp, _) = decode_utf8_char(bytes, i);
    is_cjk_kana(cp) || classify_non_ascii(cp) == CLS_NUM
}

/// Native Rust DS4.1 tokenizer engine supporting both full (with added tokens) and ordinary
/// (no added tokens) modes with 100% bit-exact parity against `tokenizers 0.23.2`.
pub(super) struct Ds41FastTokenizer {
    instance_id: u64,
    byte_to_id: [u32; 256],
    merges: FlatPairTable,
    token_byte_len: Box<[u16]>,
    non_normalized_added: Option<AddedTokenMatcher>,
    normalized_added: Option<AddedTokenMatcher>,
    added_has_newline: bool,
    added_has_space: bool,
    max_added_len: usize,
}

impl Ds41FastTokenizer {
    /// Fingerprints `json_bytes` and `tokenizer` (after `preserve_offsets`, padding/truncation
    /// cleared). Returns `Some` ONLY when the tokenizer matches the exact DS4.1 specification.
    pub(super) fn try_from_json_bytes(json_bytes: &[u8], tokenizer: &Tokenizer) -> Option<Self> {
        if tokenizer.get_encode_special_tokens() {
            return None;
        }
        // Verify post-processor is no-op (either None or ByteLevel with trim_offsets == false).
        if let Some(pp) = tokenizer.get_post_processor() {
            match pp {
                tokenizers::processors::PostProcessorWrapper::ByteLevel(bl)
                    if !bl.trim_offsets => {}
                _ => return None,
            }
        }
        let root: Json = serde_json::from_slice(json_bytes).ok()?;
        let obj = root.as_object()?;

        // 1. Normalizer must be absent/null or empty Sequence.
        match obj.get("normalizer") {
            None | Some(Json::Null) => {}
            Some(Json::Object(norm)) => {
                if norm.get("type").and_then(Json::as_str) != Some("Sequence") {
                    return None;
                }
                let list = norm.get("normalizers").and_then(Json::as_array)?;
                if !list.is_empty() {
                    return None;
                }
            }
            _ => return None,
        }

        // 2. Pre-tokenizer must be exact 4-stage DS4.1 Sequence.
        let pre = obj.get("pre_tokenizer")?.as_object()?;
        if pre.get("type").and_then(Json::as_str) != Some("Sequence") {
            return None;
        }
        let stages = pre.get("pretokenizers")?.as_array()?;
        if stages.len() != 4 {
            return None;
        }
        let check_split = |stage: &Json, expected_regex: &str| -> Option<()> {
            let s = stage.as_object()?;
            if s.get("type").and_then(Json::as_str) != Some("Split")
                || s.get("behavior").and_then(Json::as_str) != Some("Isolated")
                || s.get("invert").and_then(Json::as_bool) != Some(false)
            {
                return None;
            }
            let pat = s.get("pattern")?.as_object()?;
            if pat.get("Regex").and_then(Json::as_str) != Some(expected_regex) {
                return None;
            }
            Some(())
        };
        check_split(&stages[0], DS41_REGEX_NUM)?;
        check_split(&stages[1], DS41_REGEX_CJK)?;
        check_split(&stages[2], DS41_REGEX_MAIN)?;

        let bl = stages[3].as_object()?;
        if bl.get("type").and_then(Json::as_str) != Some("ByteLevel")
            || bl.get("add_prefix_space").and_then(Json::as_bool) != Some(false)
            || bl.get("use_regex").and_then(Json::as_bool) != Some(false)
        {
            return None;
        }

        // 3. Model must be plain ByteLevel BPE.
        let model = obj.get("model")?.as_object()?;
        if model.get("type").and_then(Json::as_str) != Some("BPE") {
            return None;
        }
        if !matches!(model.get("dropout"), None | Some(Json::Null))
            || !matches!(model.get("unk_token"), None | Some(Json::Null))
            || !matches!(model.get("continuing_subword_prefix"), None | Some(Json::Null))
            || !matches!(model.get("end_of_word_suffix"), None | Some(Json::Null))
            || model.get("fuse_unk").and_then(Json::as_bool).unwrap_or(false)
            || model
                .get("byte_fallback")
                .and_then(Json::as_bool)
                .unwrap_or(false)
            || !matches!(
                model.get("ignore_merges"),
                None | Some(Json::Null) | Some(Json::Bool(false))
            )
        {
            return None;
        }

        let vocab_obj = model.get("vocab")?.as_object()?;
        let mut vocab: HashMap<&str, u32> = HashMap::with_capacity(vocab_obj.len());
        let mut max_vocab_id = 0u32;
        for (tok, val) in vocab_obj {
            let id = u32::try_from(val.as_u64()?).ok()?;
            max_vocab_id = max_vocab_id.max(id);
            vocab.insert(tok.as_str(), id);
        }
        let mut token_byte_len = vec![0u16; max_vocab_id as usize + 1].into_boxed_slice();
        for (&tok, &id) in &vocab {
            let byte_len = u16::try_from(tok.chars().count()).ok()?;
            token_byte_len[id as usize] = byte_len;
        }

        // Verify all 256 GPT-2 ByteLevel single-byte symbols exist in vocab.
        let b2c = gpt2_byte_to_char();
        let mut byte_to_id = [0u32; 256];
        let mut char_buf = [0u8; 4];
        for b in 0..256usize {
            let s = b2c[b].encode_utf8(&mut char_buf);
            byte_to_id[b] = *vocab.get(s)?;
        }

        // Parse merges (supports both `"a b"` and `["a", "b"]` JSON representations).
        let merges_arr = model.get("merges")?.as_array()?;
        let mut merge_entries = Vec::with_capacity(merges_arr.len());
        let mut merged_buf = String::with_capacity(64);
        for (rank, entry) in merges_arr.iter().enumerate() {
            let (left, right) = match entry {
                Json::String(s) => s.split_once(' ')?,
                Json::Array(pair) if pair.len() == 2 => {
                    (pair[0].as_str()?, pair[1].as_str()?)
                }
                _ => return None,
            };
            let id_a = *vocab.get(left)?;
            let id_b = *vocab.get(right)?;
            merged_buf.clear();
            merged_buf.push_str(left);
            merged_buf.push_str(right);
            let merged_id = *vocab.get(merged_buf.as_str())?;
            merge_entries.push((id_a, id_b, u32::try_from(rank).ok()?, merged_id));
        }
        let merges = FlatPairTable::build(&merge_entries);

        // 4. Parse added_tokens; require plain exact matching (no lstrip/rstrip/single_word).
        let mut non_norm_pairs: Vec<(&str, u32)> = Vec::new();
        let mut norm_pairs: Vec<(&str, u32)> = Vec::new();
        if let Some(added) = obj.get("added_tokens").and_then(Json::as_array) {
            for item in added {
                let t = item.as_object()?;
                if t.get("lstrip").and_then(Json::as_bool).unwrap_or(false)
                    || t.get("rstrip").and_then(Json::as_bool).unwrap_or(false)
                    || t.get("single_word").and_then(Json::as_bool).unwrap_or(false)
                {
                    return None;
                }
                let id = u32::try_from(t.get("id")?.as_u64()?).ok()?;
                let content = t.get("content")?.as_str()?;
                if content.is_empty() {
                    return None;
                }
                let special = match t.get("special") {
                    None | Some(Json::Null) => false,
                    Some(Json::Bool(b)) => *b,
                    Some(_) => return None,
                };
                let normalized = match t.get("normalized") {
                    None | Some(Json::Null) => !special,
                    Some(Json::Bool(b)) => *b,
                    Some(_) => return None,
                };
                if normalized {
                    norm_pairs.push((content, id));
                } else {
                    non_norm_pairs.push((content, id));
                }
            }
        }
        let non_normalized_added = AddedTokenMatcher::build(&non_norm_pairs);
        let normalized_added = AddedTokenMatcher::build(&norm_pairs);
        let added_has_newline = non_normalized_added
            .as_ref()
            .is_some_and(|m| m.has_newline)
            || normalized_added.as_ref().is_some_and(|m| m.has_newline);
        let added_has_space = non_normalized_added.as_ref().is_some_and(|m| m.has_space)
            || normalized_added.as_ref().is_some_and(|m| m.has_space);
        let max_added_len = non_normalized_added
            .as_ref()
            .map_or(0, |m| m.max_len)
            .max(normalized_added.as_ref().map_or(0, |m| m.max_len));

        Some(Self {
            instance_id: NEXT_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            byte_to_id,
            merges,
            token_byte_len,
            non_normalized_added,
            normalized_added,
            added_has_newline,
            added_has_space,
            max_added_len,
        })
    }

    /// Returns whether splitting `text` at `cut` is provably zero-straddle without verification.
    #[inline]
    pub(super) fn is_provably_safe_cut(
        &self,
        text: &str,
        cut: usize,
        allow_added: bool,
    ) -> bool {
        let bytes = text.as_bytes();
        if cut == 0 || cut >= bytes.len() || !text.is_char_boundary(cut) {
            return false;
        }
        // Proof 1: Right after `\n` followed by non-whitespace (`CLS_SPACE` covers `\r`, `\n`,
        // ASCII whitespace, and Unicode `\s` so `\s*[\r\n]+` can never bridge across `cut` into a
        // whitespace-only line like `\n    \n`, `\n\t\n`, or `\n \r\n`); safe for added tokens
        // when none contain `\r` or `\n`.
        if bytes[cut - 1] == b'\n'
            && classify_at(bytes, cut).2 != CLS_SPACE
            && (!allow_added || !self.added_has_newline)
        {
            return true;
        }
        // Proof 2 (single-line fallback): Between an ASCII letter and an ASCII space: Stage 3
        // Alt 1/2 always ends right before `' '`, and `' '` cannot merge backwards.
        if bytes[cut - 1].is_ascii_alphabetic()
            && bytes[cut] == b' '
            && (!allow_added || !self.added_has_space)
        {
            return true;
        }
        false
    }

    pub(super) fn max_added_len(&self) -> usize {
        self.max_added_len
    }

    /// Encodes `text` (with byte offsets shifted by `base_offset` when `need_offsets` is true).
    /// When `allow_added` is `false`, mirrors `Frontend::ordinary_tokenizer` (empty added vocab).
    pub(super) fn encode_into(
        &self,
        text: &str,
        base_offset: usize,
        allow_added: bool,
        need_offsets: bool,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        if text.is_empty() {
            return;
        }
        // Reserve ~len/3.5 tokens heuristically to avoid Vec reallocations on large chunks.
        let est = (text.len() / 3).max(8);
        ids_out.reserve(est);
        if need_offsets {
            offsets_out.reserve(est);
        }
        PIECE_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            if !allow_added {
                self.pretokenize_and_encode(
                    text,
                    base_offset,
                    need_offsets,
                    &mut cache,
                    ids_out,
                    offsets_out,
                );
            } else {
                self.encode_with_added(
                    text,
                    base_offset,
                    need_offsets,
                    &mut cache,
                    ids_out,
                    offsets_out,
                );
            }
        });
    }

    pub(super) fn encode(
        &self,
        text: &str,
        allow_added: bool,
        need_offsets: bool,
    ) -> (Vec<u32>, Vec<(usize, usize)>) {
        let mut ids = Vec::new();
        let mut offsets = Vec::new();
        self.encode_into(text, 0, allow_added, need_offsets, &mut ids, &mut offsets);
        (ids, offsets)
    }

    fn encode_with_added(
        &self,
        text: &str,
        base_offset: usize,
        need_offsets: bool,
        cache: &mut ThreadPieceCache,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        let Some(non_norm) = self.non_normalized_added.as_ref() else {
            self.encode_with_normalized_added(
                text,
                base_offset,
                need_offsets,
                cache,
                ids_out,
                offsets_out,
            );
            return;
        };
        let bytes = text.as_bytes();
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            if let Some((start, end, id)) = non_norm.find_next(bytes, cursor) {
                if start > cursor {
                    self.encode_with_normalized_added(
                        &text[cursor..start],
                        base_offset + cursor,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                ids_out.push(id);
                if need_offsets {
                    offsets_out.push((base_offset + start, base_offset + end));
                }
                cursor = end;
            } else {
                self.encode_with_normalized_added(
                    &text[cursor..],
                    base_offset + cursor,
                    need_offsets,
                    cache,
                    ids_out,
                    offsets_out,
                );
                break;
            }
        }
    }

    fn encode_with_normalized_added(
        &self,
        text: &str,
        base_offset: usize,
        need_offsets: bool,
        cache: &mut ThreadPieceCache,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        let Some(norm) = self.normalized_added.as_ref() else {
            self.pretokenize_and_encode(
                text,
                base_offset,
                need_offsets,
                cache,
                ids_out,
                offsets_out,
            );
            return;
        };
        let bytes = text.as_bytes();
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            if let Some((start, end, id)) = norm.find_next(bytes, cursor) {
                if start > cursor {
                    self.pretokenize_and_encode(
                        &text[cursor..start],
                        base_offset + cursor,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                ids_out.push(id);
                if need_offsets {
                    offsets_out.push((base_offset + start, base_offset + end));
                }
                cursor = end;
            } else {
                self.pretokenize_and_encode(
                    &text[cursor..],
                    base_offset + cursor,
                    need_offsets,
                    cache,
                    ids_out,
                    offsets_out,
                );
                break;
            }
        }
    }

    /// Single-pass zero-allocation implementation of DS4.1's 3 sequential `Split(Isolated)`
    /// regex stages feeding directly into ByteLevel BPE.
    fn pretokenize_and_encode(
        &self,
        text: &str,
        base_offset: usize,
        need_offsets: bool,
        cache: &mut ThreadPieceCache,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        let mut gap_start = usize::MAX;

        macro_rules! flush_gap {
            ($end:expr) => {
                if gap_start != usize::MAX {
                    self.encode_piece(
                        &text[gap_start..$end],
                        base_offset + gap_start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                    gap_start = usize::MAX;
                }
            };
        }

        while i < len {
            let b0 = unsafe { *bytes.get_unchecked(i) };

            // === Ultra-fast ASCII path (>99% of English prose, code, JSON) ===
            if b0 < 0x80 {
                let cls0 = ASCII_CLASS[b0 as usize];
                match cls0 {
                    // Stage 1: `\p{N}{1,3}`
                    CLS_NUM => {
                        flush_gap!(i);
                        let start = i;
                        let mut count = 1usize;
                        i += 1;
                        while count < 3 && i < len {
                            let nb = unsafe { *bytes.get_unchecked(i) };
                            if nb < 0x80 {
                                if ASCII_CLASS[nb as usize] != CLS_NUM {
                                    break;
                                }
                                i += 1;
                                count += 1;
                            } else {
                                let (ncp, nlen) = decode_utf8_char(bytes, i);
                                if classify_non_ascii(ncp) != CLS_NUM {
                                    break;
                                }
                                i += nlen;
                                count += 1;
                            }
                        }
                        self.encode_piece(
                            &text[start..i],
                            base_offset + start,
                            need_offsets,
                            cache,
                            ids_out,
                            offsets_out,
                        );
                        continue;
                    }
                    // Stage 3 Alt 2a: `[\p{L}\p{M}]+` starting with ASCII letter
                    CLS_LETTER => {
                        flush_gap!(i);
                        let start = i;
                        i += 1;
                        i = Self::consume_letters_and_marks(bytes, i, true);
                        self.encode_piece(
                            &text[start..i],
                            base_offset + start,
                            need_offsets,
                            cache,
                            ids_out,
                            offsets_out,
                        );
                        continue;
                    }
                    // Stage 3 Alt 1 (`[ASCII_PUNCT][A-Za-z]+`) or Alt 3a (`[\p{P}\p{S}]+[\r\n]*`)
                    CLS_PUNCT_SYM => {
                        flush_gap!(i);
                        let start = i;
                        if i + 1 < len && unsafe { *bytes.get_unchecked(i + 1) }.is_ascii_alphabetic()
                        {
                            i += 2;
                            while i < len && unsafe { *bytes.get_unchecked(i) }.is_ascii_alphabetic()
                            {
                                i += 1;
                            }
                        } else {
                            i += 1;
                            i = Self::consume_punct_sym_and_crlf(bytes, i, true);
                        }
                        self.encode_piece(
                            &text[start..i],
                            base_offset + start,
                            need_offsets,
                            cache,
                            ids_out,
                            offsets_out,
                        );
                        continue;
                    }
                    // Stage 3 Alt 2b (`[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+`), Alt 3b (` [\p{P}\p{S}]+[\r\n]*`),
                    // or Alt 4/5/6 (`\s*[\r\n]+|\s+(?!\S)|\s+`)
                    CLS_SPACE => {
                        flush_gap!(i);
                        let start = i;
                        if b0 != b'\r' && b0 != b'\n' && i + 1 < len {
                            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
                            if b1 < 0x80 {
                                let cls1 = ASCII_CLASS[b1 as usize];
                                if cls1 == CLS_LETTER {
                                    i = Self::consume_letters_and_marks(bytes, i + 2, true);
                                    self.encode_piece(
                                        &text[start..i],
                                        base_offset + start,
                                        need_offsets,
                                        cache,
                                        ids_out,
                                        offsets_out,
                                    );
                                    continue;
                                }
                                if b0 == b' ' && cls1 == CLS_PUNCT_SYM {
                                    i = Self::consume_punct_sym_and_crlf(bytes, i + 2, true);
                                    self.encode_piece(
                                        &text[start..i],
                                        base_offset + start,
                                        need_offsets,
                                        cache,
                                        ids_out,
                                        offsets_out,
                                    );
                                    continue;
                                }
                            } else {
                                let (cp1, len1) = decode_utf8_char(bytes, i + 1);
                                if !is_cjk_kana(cp1) {
                                    let cls1 = classify_non_ascii(cp1);
                                    if cls1 == CLS_LETTER || cls1 == CLS_MARK {
                                        i = Self::consume_letters_and_marks(
                                            bytes,
                                            i + 1 + len1,
                                            true,
                                        );
                                        self.encode_piece(
                                            &text[start..i],
                                            base_offset + start,
                                            need_offsets,
                                            cache,
                                            ids_out,
                                            offsets_out,
                                        );
                                        continue;
                                    }
                                    if b0 == b' ' && cls1 == CLS_PUNCT_SYM {
                                        i = Self::consume_punct_sym_and_crlf(
                                            bytes,
                                            i + 1 + len1,
                                            true,
                                        );
                                        self.encode_piece(
                                            &text[start..i],
                                            base_offset + start,
                                            need_offsets,
                                            cache,
                                            ids_out,
                                            offsets_out,
                                        );
                                        continue;
                                    }
                                }
                            }
                        }
                        // Alt 4/5/6: scan full contiguous whitespace run
                        i = Self::consume_whitespace_piece(bytes, start, 1, b0, true);
                        self.encode_piece(
                            &text[start..i],
                            base_offset + start,
                            need_offsets,
                            cache,
                            ids_out,
                            offsets_out,
                        );
                        continue;
                    }
                    // CLS_OTHER (ASCII control char): matches Alt 2b iff next char is `L|M` (non-CJK)
                    _ => {
                        if i + 1 < len {
                            let b1 = unsafe { *bytes.get_unchecked(i + 1) };
                            if b1 < 0x80 {
                                if ASCII_CLASS[b1 as usize] == CLS_LETTER {
                                    flush_gap!(i);
                                    let start = i;
                                    i = Self::consume_letters_and_marks(bytes, i + 2, true);
                                    self.encode_piece(
                                        &text[start..i],
                                        base_offset + start,
                                        need_offsets,
                                        cache,
                                        ids_out,
                                        offsets_out,
                                    );
                                    continue;
                                }
                            } else {
                                let (cp1, len1) = decode_utf8_char(bytes, i + 1);
                                if !is_cjk_kana(cp1) {
                                    let cls1 = classify_non_ascii(cp1);
                                    if cls1 == CLS_LETTER || cls1 == CLS_MARK {
                                        flush_gap!(i);
                                        let start = i;
                                        i = Self::consume_letters_and_marks(
                                            bytes,
                                            i + 1 + len1,
                                            true,
                                        );
                                        self.encode_piece(
                                            &text[start..i],
                                            base_offset + start,
                                            need_offsets,
                                            cache,
                                            ids_out,
                                            offsets_out,
                                        );
                                        continue;
                                    }
                                }
                            }
                        }
                        if gap_start == usize::MAX {
                            gap_start = i;
                        }
                        i += 1;
                        continue;
                    }
                }
            }

            // === Non-ASCII path ===
            let (cp0, len0) = decode_utf8_char(bytes, i);
            let cls0 = classify_non_ascii(cp0);

            // Stage 1: `\p{N}{1,3}`
            if cls0 == CLS_NUM {
                flush_gap!(i);
                let start = i;
                let mut count = 1usize;
                i += len0;
                while count < 3 && i < len {
                    let (_, nlen, ncls) = classify_at(bytes, i);
                    if ncls != CLS_NUM {
                        break;
                    }
                    i += nlen;
                    count += 1;
                }
                self.encode_piece(
                    &text[start..i],
                    base_offset + start,
                    need_offsets,
                    cache,
                    ids_out,
                    offsets_out,
                );
                continue;
            }

            // Stage 2: `[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+`
            if is_cjk_kana(cp0) {
                flush_gap!(i);
                let start = i;
                let mut all_lm = cls0 == CLS_LETTER || cls0 == CLS_MARK;
                i += len0;
                while i < len {
                    let nb = unsafe { *bytes.get_unchecked(i) };
                    if nb < 0x80 {
                        break;
                    }
                    let (ncp, nlen) = decode_utf8_char(bytes, i);
                    if !is_cjk_kana(ncp) {
                        break;
                    }
                    if all_lm {
                        let ncls = classify_non_ascii(ncp);
                        all_lm = ncls == CLS_LETTER || ncls == CLS_MARK;
                    }
                    i += nlen;
                }
                if all_lm {
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                } else {
                    // Rare Kana non-letter chars (e.g. U+30FB `・`, U+30A0, U+309B..C): run Stage 3
                    // inside the isolated Stage-2 slice without re-splitting on `is_cjk_kana`.
                    self.split_stage3_isolated(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                continue;
            }

            // Stage 3 on non-ASCII char outside Stage 1/2
            match cls0 {
                CLS_LETTER | CLS_MARK => {
                    flush_gap!(i);
                    let start = i;
                    i = Self::consume_letters_and_marks(bytes, i + len0, true);
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                CLS_PUNCT_SYM => {
                    flush_gap!(i);
                    let start = i;
                    i = Self::consume_punct_sym_and_crlf(bytes, i + len0, true);
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                CLS_SPACE => {
                    flush_gap!(i);
                    let start = i;
                    let next_i = i + len0;
                    if next_i < len {
                        let (cp1, len1, cls1) = classify_at(bytes, next_i);
                        if !is_cjk_kana(cp1) && (cls1 == CLS_LETTER || cls1 == CLS_MARK) {
                            i = Self::consume_letters_and_marks(bytes, next_i + len1, true);
                            self.encode_piece(
                                &text[start..i],
                                base_offset + start,
                                need_offsets,
                                cache,
                                ids_out,
                                offsets_out,
                            );
                            continue;
                        }
                    }
                    i = Self::consume_whitespace_piece(bytes, start, len0, 0, true);
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                _ => {
                    // CLS_OTHER (e.g. Cf, Cn): matches Alt 2b iff followed by non-CJK `L|M`
                    let next_i = i + len0;
                    if next_i < len {
                        let (cp1, len1, cls1) = classify_at(bytes, next_i);
                        if !is_cjk_kana(cp1) && (cls1 == CLS_LETTER || cls1 == CLS_MARK) {
                            flush_gap!(i);
                            let start = i;
                            i = Self::consume_letters_and_marks(bytes, next_i + len1, true);
                            self.encode_piece(
                                &text[start..i],
                                base_offset + start,
                                need_offsets,
                                cache,
                                ids_out,
                                offsets_out,
                            );
                            continue;
                        }
                    }
                    if gap_start == usize::MAX {
                        gap_start = i;
                    }
                    i = next_i;
                }
            }
        }
        if gap_start != usize::MAX {
            self.encode_piece(
                &text[gap_start..len],
                base_offset + gap_start,
                need_offsets,
                cache,
                ids_out,
                offsets_out,
            );
        }
    }

    /// Runs Stage 3 only on an already-isolated Stage-2 slice (containing rare non-letter Kana
    /// code points such as `U+30FB` or `U+309B`), where `is_cjk_kana` is NOT a boundary.
    fn split_stage3_isolated(
        &self,
        text: &str,
        base_offset: usize,
        need_offsets: bool,
        cache: &mut ThreadPieceCache,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;
        let mut gap_start = usize::MAX;

        macro_rules! flush_gap {
            ($end:expr) => {
                if gap_start != usize::MAX {
                    self.encode_piece(
                        &text[gap_start..$end],
                        base_offset + gap_start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                    gap_start = usize::MAX;
                }
            };
        }

        while i < len {
            let (cp0, len0, cls0) = classify_at(bytes, i);
            match cls0 {
                CLS_LETTER | CLS_MARK => {
                    flush_gap!(i);
                    let start = i;
                    i = Self::consume_letters_and_marks(bytes, i + len0, false);
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                CLS_PUNCT_SYM => {
                    flush_gap!(i);
                    let start = i;
                    i = Self::consume_punct_sym_and_crlf(bytes, i + len0, false);
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                CLS_SPACE => {
                    flush_gap!(i);
                    let start = i;
                    let next_i = i + len0;
                    if cp0 != b'\r' as u32 && cp0 != b'\n' as u32 && next_i < len {
                        let (_, len1, cls1) = classify_at(bytes, next_i);
                        if cls1 == CLS_LETTER || cls1 == CLS_MARK {
                            i = Self::consume_letters_and_marks(bytes, next_i + len1, false);
                            self.encode_piece(
                                &text[start..i],
                                base_offset + start,
                                need_offsets,
                                cache,
                                ids_out,
                                offsets_out,
                            );
                            continue;
                        }
                        if cp0 == b' ' as u32 && cls1 == CLS_PUNCT_SYM {
                            i = Self::consume_punct_sym_and_crlf(bytes, next_i + len1, false);
                            self.encode_piece(
                                &text[start..i],
                                base_offset + start,
                                need_offsets,
                                cache,
                                ids_out,
                                offsets_out,
                            );
                            continue;
                        }
                    }
                    let first_ascii = if cp0 < 0x80 { cp0 as u8 } else { 0 };
                    i = Self::consume_whitespace_piece(bytes, start, len0, first_ascii, false);
                    self.encode_piece(
                        &text[start..i],
                        base_offset + start,
                        need_offsets,
                        cache,
                        ids_out,
                        offsets_out,
                    );
                }
                _ => {
                    let next_i = i + len0;
                    if next_i < len {
                        let (_, len1, cls1) = classify_at(bytes, next_i);
                        if cls1 == CLS_LETTER || cls1 == CLS_MARK {
                            flush_gap!(i);
                            let start = i;
                            i = Self::consume_letters_and_marks(bytes, next_i + len1, false);
                            self.encode_piece(
                                &text[start..i],
                                base_offset + start,
                                need_offsets,
                                cache,
                                ids_out,
                                offsets_out,
                            );
                            continue;
                        }
                    }
                    if gap_start == usize::MAX {
                        gap_start = i;
                    }
                    i = next_i;
                }
            }
        }
        if gap_start != usize::MAX {
            self.encode_piece(
                &text[gap_start..len],
                base_offset + gap_start,
                need_offsets,
                cache,
                ids_out,
                offsets_out,
            );
        }
    }

    #[inline(always)]
    fn consume_letters_and_marks(bytes: &[u8], mut i: usize, stop_cjk: bool) -> usize {
        let len = bytes.len();
        while i < len {
            let b = unsafe { *bytes.get_unchecked(i) };
            if b < 0x80 {
                if ASCII_CLASS[b as usize] != CLS_LETTER {
                    break;
                }
                i += 1;
            } else {
                let (cp, clen) = decode_utf8_char(bytes, i);
                if stop_cjk && is_cjk_kana(cp) {
                    break;
                }
                let cls = classify_non_ascii(cp);
                if cls != CLS_LETTER && cls != CLS_MARK {
                    break;
                }
                i += clen;
            }
        }
        i
    }

    #[inline(always)]
    fn consume_punct_sym_and_crlf(bytes: &[u8], mut i: usize, stop_cjk: bool) -> usize {
        let len = bytes.len();
        while i < len {
            let b = unsafe { *bytes.get_unchecked(i) };
            if b < 0x80 {
                if ASCII_CLASS[b as usize] != CLS_PUNCT_SYM {
                    break;
                }
                i += 1;
            } else {
                let (cp, clen) = decode_utf8_char(bytes, i);
                if stop_cjk && is_cjk_kana(cp) {
                    break;
                }
                if classify_non_ascii(cp) != CLS_PUNCT_SYM {
                    break;
                }
                i += clen;
            }
        }
        while i < len {
            let b = unsafe { *bytes.get_unchecked(i) };
            if b != b'\r' && b != b'\n' {
                break;
            }
            i += 1;
        }
        i
    }

    #[inline(always)]
    fn consume_whitespace_piece(
        bytes: &[u8],
        start: usize,
        first_len: usize,
        first_ascii: u8,
        stop_subspan: bool,
    ) -> usize {
        let len = bytes.len();
        let mut last_nl_end = if first_ascii == b'\r' || first_ascii == b'\n' {
            start + first_len
        } else {
            0
        };
        let mut last_ws_start = start;
        let mut ws_end = start + first_len;
        while ws_end < len {
            let b = unsafe { *bytes.get_unchecked(ws_end) };
            if b < 0x80 {
                if ASCII_CLASS[b as usize] != CLS_SPACE {
                    break;
                }
                last_ws_start = ws_end;
                ws_end += 1;
                if b == b'\r' || b == b'\n' {
                    last_nl_end = ws_end;
                }
            } else {
                let (cp, clen) = decode_utf8_char(bytes, ws_end);
                if classify_non_ascii(cp) != CLS_SPACE {
                    break;
                }
                last_ws_start = ws_end;
                ws_end += clen;
            }
        }
        // Alt 4: `\s*[\r\n]+`
        if last_nl_end != 0 {
            return last_nl_end;
        }
        // Alt 5: `\s+(?!\S)`
        let at_end = if stop_subspan {
            is_subspan_boundary(bytes, ws_end)
        } else {
            ws_end == len
        };
        if at_end {
            return ws_end;
        }
        if last_ws_start > start {
            return last_ws_start;
        }
        // Alt 6: `\s+` (single whitespace char before `\S`)
        ws_end
    }

    #[inline(always)]
    fn encode_piece(
        &self,
        piece: &str,
        piece_offset: usize,
        need_offsets: bool,
        cache: &mut ThreadPieceCache,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        let bytes = piece.as_bytes();
        let n = bytes.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            ids_out.push(self.byte_to_id[bytes[0] as usize]);
            if need_offsets {
                offsets_out.push((piece_offset, piece_offset + 1));
            }
            return;
        }
        // Fast thread-local direct-mapped cache for 2..=24 byte pieces (zero lock, zero alloc).
        if n <= PIECE_CACHE_MAX_KEY_LEN {
            let slot_idx = hash_short_piece(bytes);
            let slot = unsafe { cache.slots.get_unchecked_mut(slot_idx) };
            if slot.tok_id == self.instance_id
                && slot.key_len as usize == n
                && &slot.key[..n] == bytes
            {
                let emitted = &slot.out[..slot.out_len as usize];
                ids_out.extend_from_slice(emitted);
                if need_offsets {
                    self.emit_piece_offsets(piece, piece_offset, emitted, offsets_out);
                }
                return;
            }
            let mut syms = [0u32; PIECE_CACHE_MAX_KEY_LEN];
            for k in 0..n {
                syms[k] = self.byte_to_id[bytes[k] as usize];
            }
            let out_len = self.bpe_merge_small(&mut syms, n);
            let emitted = &syms[..out_len];
            if out_len <= PIECE_CACHE_MAX_OUT_LEN {
                slot.tok_id = self.instance_id;
                slot.key_len = n as u8;
                slot.out_len = out_len as u8;
                slot.key[..n].copy_from_slice(bytes);
                slot.out[..out_len].copy_from_slice(emitted);
            }
            ids_out.extend_from_slice(emitted);
            if need_offsets {
                self.emit_piece_offsets(piece, piece_offset, emitted, offsets_out);
            }
            return;
        }
        if n <= 64 {
            let mut syms = [0u32; 64];
            for k in 0..n {
                syms[k] = self.byte_to_id[bytes[k] as usize];
            }
            let out_len = self.bpe_merge_small(&mut syms, n);
            let emitted = &syms[..out_len];
            ids_out.extend_from_slice(emitted);
            if need_offsets {
                self.emit_piece_offsets(piece, piece_offset, emitted, offsets_out);
            }
            return;
        }
        // O(L log L) heap BPE for rare >64-byte pieces.
        let start_out = ids_out.len();
        self.bpe_merge_large(bytes, ids_out);
        if need_offsets {
            self.emit_piece_offsets(piece, piece_offset, &ids_out[start_out..], offsets_out);
        }
    }

    #[inline(always)]
    fn emit_piece_offsets(
        &self,
        piece: &str,
        piece_offset: usize,
        emitted: &[u32],
        offsets_out: &mut Vec<(usize, usize)>,
    ) {
        if piece.is_ascii() {
            let mut bpos = piece_offset;
            for &id in emitted {
                let blen = self.token_byte_len[id as usize] as usize;
                offsets_out.push((bpos, bpos + blen));
                bpos += blen;
            }
            return;
        }
        // Non-ASCII ByteLevel offset rule: a token covering raw UTF-8 bytes `[b_start, b_end)`
        // maps to `[floor_char_boundary(b_start), ceil_char_boundary(b_end))` (matching
        // `tokenizers::pre_tokenizers::byte_level::ByteLevel` with `trim_offsets = false`).
        let mut bpos = 0usize;
        let plen = piece.len();
        for &id in emitted {
            let blen = self.token_byte_len[id as usize] as usize;
            let b_end = bpos + blen;
            let mut s = bpos;
            while s > 0 && !piece.is_char_boundary(s) {
                s -= 1;
            }
            let mut e = b_end;
            while e < plen && !piece.is_char_boundary(e) {
                e += 1;
            }
            offsets_out.push((piece_offset + s, piece_offset + e));
            bpos = b_end;
        }
    }

    /// Exact in-place BPE merge for short pieces (`n <= 64`): leftmost lowest-rank merge wins,
    /// mathematically identical to `tokenizers::models::bpe::Word::merge_all`.
    #[inline]
    fn bpe_merge_small(&self, syms: &mut [u32], mut len: usize) -> usize {
        while len >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pos = 0usize;
            let mut best_id = 0u32;
            for i in 0..(len - 1) {
                if let Some((rank, merged_id)) = self.merges.get(syms[i], syms[i + 1])
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pos = i;
                    best_id = merged_id;
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            syms[best_pos] = best_id;
            syms.copy_within((best_pos + 2)..len, best_pos + 1);
            len -= 1;
        }
        len
    }

    /// Exact O(L log L) linked-list + min-heap BPE merge for long pieces (`n > 64`).
    #[cold]
    fn bpe_merge_large(&self, bytes: &[u8], ids_out: &mut Vec<u32>) {
        #[derive(Clone, Copy)]
        struct Sym {
            id: u32,
            prev: i32,
            next: i32,
            alive: bool,
        }
        let n = bytes.len();
        let mut syms: Vec<Sym> = (0..n)
            .map(|i| Sym {
                id: self.byte_to_id[bytes[i] as usize],
                prev: if i == 0 { -1 } else { (i - 1) as i32 },
                next: if i + 1 == n { -1 } else { (i + 1) as i32 },
                alive: true,
            })
            .collect();
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32)>> = BinaryHeap::with_capacity(n);
        for i in 0..(n - 1) {
            if let Some((rank, merged_id)) = self.merges.get(syms[i].id, syms[i + 1].id) {
                heap.push(Reverse((rank, i, merged_id)));
            }
        }
        while let Some(Reverse((rank, pos, new_id))) = heap.pop() {
            if !syms[pos].alive || syms[pos].next < 0 {
                continue;
            }
            let next_pos = syms[pos].next as usize;
            if !syms[next_pos].alive {
                continue;
            }
            let Some((cur_rank, cur_merged)) = self.merges.get(syms[pos].id, syms[next_pos].id)
            else {
                continue;
            };
            if cur_rank != rank || cur_merged != new_id {
                continue;
            }
            let after = syms[next_pos].next;
            syms[pos].id = new_id;
            syms[pos].next = after;
            syms[next_pos].alive = false;
            if after >= 0 {
                syms[after as usize].prev = pos as i32;
            }
            let prev = syms[pos].prev;
            if prev >= 0 {
                let prev_idx = prev as usize;
                if let Some((r, mid)) = self.merges.get(syms[prev_idx].id, syms[pos].id) {
                    heap.push(Reverse((r, prev_idx, mid)));
                }
            }
            if after >= 0 {
                let after_idx = after as usize;
                if let Some((r, mid)) = self.merges.get(syms[pos].id, syms[after_idx].id) {
                    heap.push(Reverse((r, pos, mid)));
                }
            }
        }
        for sym in syms {
            if sym.alive {
                ids_out.push(sym.id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::{
        EncodeThreadBudget, SEGMENT_ENCODE_CACHE_CAPACITY, SegmentEncodeCache, boundaries,
        encode_with_budget_fast, encode_with_budget_impl,
    };

    fn build_synthetic_ds41() -> (Tokenizer, Tokenizer, Ds41FastTokenizer, Vec<u8>) {
        let b2c = gpt2_byte_to_char();
        let encode_bytes = |raw: &[u8]| -> String {
            raw.iter().map(|&b| b2c[b as usize]).collect()
        };

        let mut vocab = serde_json::Map::new();
        let mut next_id = 0u32;
        for b in 0..256usize {
            vocab.insert(b2c[b].to_string(), serde_json::json!(next_id));
            next_id += 1;
        }

        // Deterministic BPE merges covering whitespace-only lines (`\n    \n`, `\n\t\n`,
        // `\n \r\n`, `\n\u{00A0}\n`), ASCII prose, code, digits, punctuation, and UTF-8 bytes.
        let raw_merges: &[(&[u8], &[u8])] = &[
            (b" ", b" "),
            (b"  ", b"  "),
            (b"\n", b" "),
            (b"\n", b"    "),
            (b"\n    ", b"\n"),
            (b"\n", b"\t"),
            (b"\n\t", b"\n"),
            (b"\n ", b"\r"),
            (b"\n \r", b"\n"),
            (b"\r", b"\n"),
            (b"\n", b"\n"),
            (&"\u{00A0}".as_bytes()[..1], &"\u{00A0}".as_bytes()[1..2]),
            (b"\n", "\u{00A0}".as_bytes()),
            ("\n\u{00A0}".as_bytes(), b"\n"),
            (b"t", b"h"),
            (b"th", b"e"),
            (b" ", b"t"),
            (b" t", b"h"),
            (b" th", b"e"),
            (b"i", b"n"),
            (b"in", b"g"),
            (b"e", b"r"),
            (b"a", b"n"),
            (b"o", b"n"),
            (b"s", b"t"),
            (b"f", b"n"),
            (b"1", b"2"),
            (b"12", b"3"),
            (b".", b"."),
            (b"..", b"."),
            (b"a", b"a"),
            (b"aa", b"aa"),
            (b"aaaa", b"aaaa"),
            (&"中".as_bytes()[..1], &"中".as_bytes()[1..2]),
            (&"中".as_bytes()[..2], &"中".as_bytes()[2..3]),
            (&"é".as_bytes()[..1], &"é".as_bytes()[1..2]),
        ];

        let mut merges = Vec::with_capacity(raw_merges.len());
        for &(left_bytes, right_bytes) in raw_merges {
            let left = encode_bytes(left_bytes);
            let right = encode_bytes(right_bytes);
            assert!(vocab.contains_key(&left), "missing left merge symbol");
            assert!(vocab.contains_key(&right), "missing right merge symbol");
            let merged = format!("{left}{right}");
            if !vocab.contains_key(&merged) {
                vocab.insert(merged, serde_json::json!(next_id));
                next_id += 1;
            }
            merges.push(serde_json::json!(format!("{left} {right}")));
        }

        let added_specs: &[(&str, bool, bool)] = &[
            ("<｜begin▁of▁sentence｜>", true, false),
            ("<｜System｜>", true, false),
            ("<｜User｜>", true, false),
            ("<｜Assistant｜>", true, false),
            ("<think>", true, false),
            ("</think>", true, false),
            ("｜DSML｜", false, false),
            ("<|EOT|>", true, false),
            ("<｜deepseek_image｜>", true, false),
            ("<<NORM_TOKEN>>", false, true),
        ];
        let mut added_tokens = Vec::with_capacity(added_specs.len());
        for &(content, special, normalized) in added_specs {
            let id = next_id;
            next_id += 1;
            added_tokens.push(serde_json::json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": normalized,
                "special": special,
            }));
        }

        let root = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": DS41_REGEX_NUM },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "Split",
                        "pattern": { "Regex": DS41_REGEX_CJK },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "Split",
                        "pattern": { "Regex": DS41_REGEX_MAIN },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": merges
            }
        });

        let bytes = serde_json::to_vec(&root).unwrap();
        let mut tok = Tokenizer::from_bytes(&bytes).unwrap();
        tok.with_truncation(None).unwrap();
        tok.with_padding(None);
        boundaries::preserve_offsets(&mut tok);
        let fast = Ds41FastTokenizer::try_from_json_bytes(&bytes, &tok)
            .expect("synthetic DS4.1 tokenizer.json MUST match Ds41FastTokenizer fingerprint");
        let mut ord = tok.clone();
        ord.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        (tok, ord, fast, bytes)
    }

    fn assert_parity_case(
        tok: &Tokenizer,
        ord: &Tokenizer,
        fast: &Ds41FastTokenizer,
        text: &str,
        label: &str,
    ) {
        // 1. Ordinary (no added tokens)
        let ref_ord = ord.encode(text, false).unwrap();
        let (fast_ord_ids, fast_ord_offs) = fast.encode(text, false, true);
        assert_eq!(
            fast_ord_ids.as_slice(),
            ref_ord.get_ids(),
            "[{label}] ordinary IDs mismatch on {:?}",
            &text[..text.len().min(120)]
        );
        assert_eq!(
            fast_ord_offs.as_slice(),
            ref_ord.get_offsets(),
            "[{label}] ordinary offsets mismatch on {:?}",
            &text[..text.len().min(120)]
        );
        // Also verify ids-only path matches identical IDs
        let (fast_ord_ids_only, fast_ord_offs_only) = fast.encode(text, false, false);
        assert_eq!(fast_ord_ids_only, fast_ord_ids);
        assert!(fast_ord_offs_only.is_empty());

        // 2. Full (with added tokens), both add_special_tokens=false and true
        let ref_full = tok.encode(text, false).unwrap();
        let ref_full_spec = tok.encode(text, true).unwrap();
        assert_eq!(ref_full.get_ids(), ref_full_spec.get_ids());
        assert_eq!(ref_full.get_offsets(), ref_full_spec.get_offsets());
        let (fast_full_ids, fast_full_offs) = fast.encode(text, true, true);
        assert_eq!(
            fast_full_ids.as_slice(),
            ref_full.get_ids(),
            "[{label}] full IDs mismatch on {:?}",
            &text[..text.len().min(120)]
        );
        assert_eq!(
            fast_full_offs.as_slice(),
            ref_full.get_offsets(),
            "[{label}] full offsets mismatch on {:?}",
            &text[..text.len().min(120)]
        );
    }

    #[test]
    fn ds41_fast_fingerprint_rejects_non_ds41_tokenizers() {
        let (tok, _, _, bytes) = build_synthetic_ds41();
        let root: Json = serde_json::from_slice(&bytes).unwrap();

        // Mutation 1: non-empty normalizer must fall back to None.
        let mut bad_norm = root.clone();
        bad_norm["normalizer"] = serde_json::json!({"type": "NFC"});
        assert!(
            Ds41FastTokenizer::try_from_json_bytes(&serde_json::to_vec(&bad_norm).unwrap(), &tok)
                .is_none()
        );

        // Mutation 2: altered pre-tokenizer regex must fall back to None.
        let mut bad_regex = root.clone();
        bad_regex["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
            Json::String(r"\p{N}{1,4}".into());
        assert!(
            Ds41FastTokenizer::try_from_json_bytes(&serde_json::to_vec(&bad_regex).unwrap(), &tok)
                .is_none()
        );

        // Mutation 3: ByteLevel add_prefix_space=true must fall back to None.
        let mut bad_bl = root.clone();
        bad_bl["pre_tokenizer"]["pretokenizers"][3]["add_prefix_space"] = Json::Bool(true);
        assert!(
            Ds41FastTokenizer::try_from_json_bytes(&serde_json::to_vec(&bad_bl).unwrap(), &tok)
                .is_none()
        );

        // Mutation 4: added token with lstrip=true must fall back to None.
        let mut bad_added = root.clone();
        bad_added["added_tokens"][0]["lstrip"] = Json::Bool(true);
        assert!(
            Ds41FastTokenizer::try_from_json_bytes(&serde_json::to_vec(&bad_added).unwrap(), &tok)
                .is_none()
        );

        // Mutation 5: byte_fallback=true must fall back to None.
        let mut bad_bf = root.clone();
        bad_bf["model"]["byte_fallback"] = Json::Bool(true);
        assert!(
            Ds41FastTokenizer::try_from_json_bytes(&serde_json::to_vec(&bad_bf).unwrap(), &tok)
                .is_none()
        );

        // Mutation 6: ignore_merges=true must fall back to None.
        let mut bad_im = root.clone();
        bad_im["model"]["ignore_merges"] = Json::Bool(true);
        assert!(
            Ds41FastTokenizer::try_from_json_bytes(&serde_json::to_vec(&bad_im).unwrap(), &tok)
                .is_none()
        );

        // Mutation 7: omitted `normalized` on an added token defaults to `!special` (matching `tokenizers`).
        let mut omitted_norm = root.clone();
        let added = omitted_norm["added_tokens"].as_array_mut().unwrap();
        for item in added.iter_mut() {
            item.as_object_mut().unwrap().remove("normalized");
        }
        let omitted_bytes = serde_json::to_vec(&omitted_norm).unwrap();
        let omitted_fast = Ds41FastTokenizer::try_from_json_bytes(&omitted_bytes, &tok)
            .expect("omitted normalized must still parse using !special default");
        // Special tokens (`special: true`) -> `non_normalized_added`; non-special (`special: false`, e.g. `｜DSML｜`) -> `normalized_added`.
        assert!(omitted_fast.non_normalized_added.is_some());
        assert!(omitted_fast.normalized_added.is_some());
    }

    #[test]
    fn ds41_fast_bit_exact_across_diverse_corpora_and_edge_cases() {
        let (tok, ord, fast, _) = build_synthetic_ds41();

        let cases: &[(&str, &str)] = &[
            ("empty", ""),
            ("single_ascii", "a"),
            ("single_space", " "),
            ("single_newline", "\n"),
            ("single_digit", "7"),
            ("ascii_prose", "The quick brown fox jumps over the lazy dog. Twice, in fact!\nNew paragraph with   multiple spaces."),
            ("numbers_1_to_10", "0 1 12 123 1234 12345 123456 1234567 12345678 123456789 1234567890 a1234b 123abc abc123 123.456 .123 123."),
            ("unicode_numbers", "²³¹¼½¾ ٠١٢٣٤٥٦٧٨٩ ０１２３４５６７８９ ⅠⅡⅢⅣ 12٣45"),
            ("punct_letters", "!foo _bar $var .foo ..foo ...foo  .foo \t.foo a+b=c <tag> @user #hash ^caret ~tilde `tick |pipe \\slash /path"),
            ("punct_crlf", "...---!!!\r\n\r\n ???\n\n  ...\r\nnext .é .É _é"),
            ("whitespace_edge", "   \n  \r\n \n   foo   \t\tbar\t.baz  \n  \r  \u{00A0}word \u{00A0}. \u{3000}test   "),
            ("trailing_ws", "hello   \t  \u{00A0}  "),
            ("ws_before_digits", "   123   4567   \t 89"),
            ("ws_before_cjk", "   中文   日本語   カタカナ・テスト"),
            ("control_chars", "\x00\x01\x02\x00abc\x00123\x00.\x00 \x00中\x7f\x7fxyz"),
            ("cjk_zh_ja_ko", "你好世界！DeepSeek V4.1 测试123456。\n日本語のテスト：ひらがな・カタカナ゠゛゜ゟ。\n한국어 테스트입니다! 1234"),
            ("rare_kana_boundaries", "abc\u{3099}def \u{3040}\u{3097}\u{3098}\u{3099}\u{309a}\u{309b}\u{309c}\u{30a0}\u{30fb} カタカナ・テスト・123"),
            ("combining_marks", "e\u{0301} a\u{0300}\u{0301} \u{0301}abc  \u{0301} .\u{0301} 1\u{0301}"),
            ("emojis_multibyte", "Hello 😀🌍🚀🔥👩\u{200d}🔬👍🏽 café naïve résumé — “quotes” ©™€£¥"),
            ("rust_code", "pub fn fib(n: usize) -> u64 {\n    match n {\n        0 | 1 => n as u64,\n        _ => fib(n - 1) + fib(n - 2),\n    }\n}\n"),
            ("python_code", "def parse_kv(s: str) -> dict[str, int]:\n    return {k.strip(): int(v) for line in s.splitlines() if '=' in line for k, v in [line.split('=', 1)]}\n"),
            ("cpp_code", "#include <vector>\ntemplate<typename T>\nconstexpr auto sum(const std::vector<T>& v) noexcept { T acc{}; for (auto& x : v) acc += x; return acc; }\n"),
            ("added_tokens", "<｜begin▁of▁sentence｜><｜System｜>You are helpful.<｜User｜>Hi<｜Assistant｜><think>hmm</think>｜DSML｜<dsml:call></dsml:call><|EOT|><｜deepseek_image｜>"),
            ("added_partials_and_adjacent", "<｜ <｜Sys <thin </thin ｜DSML ｜DSML｜DSML｜ <think><think></think><｜User｜>123<｜Assistant｜>"),
            ("long_pieces_gt64_ascii", &"a".repeat(250)),
            ("long_pieces_gt64_spaces", &" ".repeat(250)),
            ("long_pieces_gt64_punct", &"!".repeat(250)),
            ("long_pieces_gt64_cjk", &"中".repeat(120)),
            ("long_pieces_gt64_emoji", &"😀".repeat(80)),
        ];

        for &(label, text) in cases {
            assert_parity_case(&tok, &ord, &fast, text, label);
        }

        // Real Rust source file parity (our own `ds41_fast.rs`!)
        let self_src = include_str!("ds41_fast.rs");
        assert_parity_case(&tok, &ord, &fast, self_src, "self_ds41_fast_rs");
    }

    #[test]
    fn ds41_fast_bit_exact_all_unicode_scalars() {
        let (tok, ord, fast, _) = build_synthetic_ds41();
        // Exhaustively verify EVERY SINGLE valid Unicode scalar 0x0000..=0x10FFFF in multiple
        // surrounding contexts (isolated, after space, before ASCII letter, after punct).
        // Batch into strings of 256 chars so Oniguruma runs in ~1-2s total.
        let mut buf = String::with_capacity(4096);
        let mut batch_idx = 0usize;
        for cp in 0u32..=0x10FFFF {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            buf.push(ch);
            buf.push(' ');
            buf.push(ch);
            buf.push('a');
            buf.push('.');
            buf.push(ch);
            buf.push('\n');
            if buf.len() >= 3072 {
                assert_parity_case(
                    &tok,
                    &ord,
                    &fast,
                    &buf,
                    &format!("unicode_batch_{batch_idx}_up_to_U+{cp:04X}"),
                );
                buf.clear();
                batch_idx += 1;
            }
        }
        if !buf.is_empty() {
            assert_parity_case(&tok, &ord, &fast, &buf, "unicode_batch_final");
        }
    }

    #[test]
    fn ds41_fast_bit_exact_prng_fuzz_and_parallel_chunks() {
        let (tok, ord, fast, _) = build_synthetic_ds41();
        // Deterministic xorshift64 PRNG fuzzing 1,500 tricky mixed strings.
        let alphabet: &[&str] = &[
            "a", "Z", "e", "0", "9", " ", "  ", "\t", "\r", "\n", "\r\n", ".", "!", "_", "$", "+",
            "<", ">", "｜", "é", "\u{0301}", "\u{00A0}", "\u{3000}", "中", "あ", "カ", "・",
            "\u{3099}", "\u{309B}", "\u{30A0}", "한", "😀", "²", "٠", "\x00", "\x07",
            "<think>", "</think>", "｜DSML｜", "<｜User｜>", "<|EOT|>",
        ];
        let mut rng: u64 = 0xD541_3610_CAFE_BABEu64;
        let mut next = || -> usize {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as usize
        };
        for case_idx in 0..1500 {
            let pieces = 1 + (next() % 28);
            let mut s = String::with_capacity(128);
            for _ in 0..pieces {
                s.push_str(alphabet[next() % alphabet.len()]);
            }
            assert_parity_case(&tok, &ord, &fast, &s, &format!("fuzz_{case_idx}"));
        }

        // Parallel multi-chunk parity across 8K, 32K, 128K (multi-line AND single-line!).
        let budget = EncodeThreadBudget::new(16);
        let padding_unit = "The quick brown fox jumps over the lazy dog 1234567890! Café 日本語・テスト 😀\n";
        let multiline_128k = padding_unit.repeat(7500); // ~600 KB (~128K+ tokens)
        let singleline_64k = "alpha beta gamma delta epsilon 12345 _ident .field foo+bar ".repeat(2200);
        let with_added_64k =
            "<｜User｜>Analyze <think>step 12345</think> ｜DSML｜ result_ok!\n".repeat(1600);

        for (label, text, allow_added) in [
            ("parallel_multiline_128k_ord", multiline_128k.as_str(), false),
            ("parallel_multiline_128k_full", multiline_128k.as_str(), true),
            ("parallel_singleline_64k_ord", singleline_64k.as_str(), false),
            ("parallel_with_added_64k_full", with_added_64k.as_str(), true),
        ] {
            let ref_tok = if allow_added { &tok } else { &ord };
            let expected = ref_tok.encode(text, false).unwrap();
            let (par_ids, par_offs) = encode_with_budget_fast(
                ref_tok,
                Some(&fast),
                allow_added,
                text,
                false,
                true,
                &budget,
                false,
            )
            .unwrap();
            assert_eq!(par_ids.as_slice(), expected.get_ids(), "{label} IDs mismatch");
            assert_eq!(
                par_offs.as_slice(),
                expected.get_offsets(),
                "{label} offsets mismatch"
            );
            let (par_ids_only, _) = encode_with_budget_fast(
                ref_tok,
                Some(&fast),
                allow_added,
                text,
                false,
                false,
                &budget,
                false,
            )
            .unwrap();
            assert_eq!(par_ids_only, par_ids, "{label} ids-only mismatch");
        }
    }

    #[test]
    fn ds41_fast_parallel_chunks_never_split_indented_blank_lines() {
        let (tok, ord, fast, _) = build_synthetic_ds41();

        // Direct unit check on `is_provably_safe_cut` for whitespace-only lines.
        for (sample, label) in [
            ("alpha\n    \nbeta", "spaces_blank_line"),
            ("alpha\n\t\nbeta", "tab_blank_line"),
            ("alpha\n \r\nbeta", "space_crlf_blank_line"),
            ("alpha\n\x0b\nbeta", "vtab_blank_line"),
            ("alpha\n\u{00A0}\nbeta", "nbsp_blank_line"),
        ] {
            let cut = sample.find('\n').unwrap() + 1;
            assert!(
                !fast.is_provably_safe_cut(sample, cut, false),
                "must reject cut after \\n before whitespace for {label}"
            );
            assert!(
                !fast.is_provably_safe_cut(sample, cut, true),
                "must reject cut after \\n before whitespace (allow_added) for {label}"
            );
        }
        assert!(fast.is_provably_safe_cut("alpha\nbeta", 6, false));
        assert!(fast.is_provably_safe_cut("alpha\n中文", 6, false));

        // Construct >= 32 KiB prompts placing `\n    \n`, `\n\t\n`, `\n \r\n`, and `\n\u{00A0}\n`
        // directly across parallel chunk boundaries (lo = (len * i) / threads).
        let budget = EncodeThreadBudget::new(8);
        let mut mixed_blank_lines = String::with_capacity(64 * 1024);
        let patterns = [
            "line_alpha 123\n    \n",
            "line_beta 456\n\t\n",
            "line_gamma 789\n \r\n",
            "line_delta 012\n\u{00A0}\n",
        ];
        for i in 0..3200 {
            mixed_blank_lines.push_str(patterns[i % patterns.len()]);
        }
        assert!(mixed_blank_lines.len() >= 32 * 1024);

        // Also place dense indented-blank-line runs specifically at every 8 KiB / 16 KiB boundary.
        let filler = "The quick brown fox jumps over the lazy dog 12345!\n";
        let mut boundary_targeted = String::with_capacity(64 * 1024);
        for block in 0..8 {
            while boundary_targeted.len() < block * 8192 + 7800 {
                boundary_targeted.push_str(filler);
            }
            boundary_targeted.push_str("boundary_anchor");
            boundary_targeted.push_str("\n    \n\t\n \r\n\u{00A0}\n    \n\t\n \r\n");
            boundary_targeted.push_str("after_blank_lines\n");
        }
        assert!(boundary_targeted.len() >= 32 * 1024);

        for (label, text) in [
            ("dense_indented_blank_lines", mixed_blank_lines.as_str()),
            ("boundary_targeted_blank_lines", boundary_targeted.as_str()),
        ] {
            for allow_added in [false, true] {
                let chunks = crate::frontend::find_parallel_chunks_ds41(&fast, text, allow_added, 8)
                    .expect("prompt >= 32 KiB must engage parallel DS4.1 chunking");
                assert!(chunks.len() >= 2, "{label} must split into >= 2 chunks");
                for range in &chunks[..chunks.len() - 1] {
                    let cut = range.end;
                    if text.as_bytes()[cut - 1] == b'\n' {
                        assert_ne!(
                            classify_at(text.as_bytes(), cut).2,
                            CLS_SPACE,
                            "{label}: cut {cut} must never land between \\n and whitespace"
                        );
                    }
                }
                let ref_tok = if allow_added { &tok } else { &ord };
                let expected = ref_tok.encode(text, false).unwrap();
                let (par_ids, par_offs) = encode_with_budget_fast(
                    ref_tok,
                    Some(&fast),
                    allow_added,
                    text,
                    false,
                    true,
                    &budget,
                    false,
                )
                .unwrap();
                assert_eq!(
                    par_ids.as_slice(),
                    expected.get_ids(),
                    "{label} (allow_added={allow_added}) parallel IDs mismatch"
                );
                assert_eq!(
                    par_offs.as_slice(),
                    expected.get_offsets(),
                    "{label} (allow_added={allow_added}) parallel offsets mismatch"
                );
            }
        }
    }

    #[test]
    fn segment_encode_cache_two_hit_filter_skips_cold_large_copy_and_admits_on_second_hit() {
        let (_, ord, fast, _) = build_synthetic_ds41();
        let cache = SegmentEncodeCache::new(SEGMENT_ENCODE_CACHE_CAPACITY);
        let budget = EncodeThreadBudget::new(4);
        // > 256 KiB cold unique segment
        let large_text = "Cold unique benchmark padding line 0123456789 with prose.\n".repeat(5200);
        assert!(large_text.len() > 256 * 1024);

        // 1st cold miss: NOT cached (zero Box::<str>::from(text) copy, returns Owned).
        let first = cache
            .encode_ids_only_with_fast(&ord, Some(&fast), &large_text, true, false, &budget)
            .unwrap();
        assert!(first.cached_arc().is_none(), "first miss > 256 KiB must skip LRU admission");
        assert_eq!(cache.stats(), (0, 1, 0, 0));

        // 2nd miss of the same large segment: admitted to LRU cache!
        let second = cache
            .encode_ids_only_with_fast(&ord, Some(&fast), &large_text, true, false, &budget)
            .unwrap();
        assert!(second.cached_arc().is_some(), "second hit > 256 KiB must admit to LRU");
        assert_eq!(second.ids(), first.ids());
        assert_eq!(cache.stats(), (0, 2, 0, 1));

        // 3rd call: instant LRU hit!
        let third = cache
            .encode_ids_only_with_fast(&ord, Some(&fast), &large_text, true, false, &budget)
            .unwrap();
        assert!(third.cached_arc().is_some());
        assert_eq!(third.ids(), first.ids());
        assert_eq!(cache.stats(), (1, 2, 0, 1));
    }

    /// Release-mode CPU A/B microbenchmark comparing `main` baselines vs `#1061` across
    /// (1) tokenization on 8K–512K prompts (using `FLARE_DEEPSEEK_TEST_SNAPSHOT/tokenizer.json`
    /// when set, else the synthetic DS4.1 tokenizer), (2) lazy vs eager `PrefixHistory` hashing,
    /// and (3) zero-copy vs copying HTTP identity JSON body decoding.
    #[test]
    #[ignore]
    fn bench_ds41_fast_vs_reference_8k_to_512k() {
        use std::hint::black_box;
        use std::time::Instant;

        let (tok, ord, fast, vocab_label) =
            if let Some(dir) = std::env::var_os("FLARE_DEEPSEEK_TEST_SNAPSHOT") {
                let tok_path = std::path::PathBuf::from(dir).join("tokenizer.json");
                let bytes = std::fs::read(&tok_path).unwrap();
                let tok = Tokenizer::from_bytes(&bytes).unwrap();
                let mut ord_json: Json = serde_json::from_slice(&bytes).unwrap();
                ord_json["added_tokens"] = Json::Array(Vec::new());
                let ord_bytes = serde_json::to_vec(&ord_json).unwrap();
                let ord = Tokenizer::from_bytes(&ord_bytes).unwrap();
                let fast = Ds41FastTokenizer::try_from_json_bytes(&bytes, &tok)
                    .expect("real DeepSeek-V4.1 tokenizer.json must match Ds41FastTokenizer fingerprint");
                (tok, ord, fast, "real DeepSeek-V4.1 vocab")
            } else {
                let (tok, ord, fast, _) = build_synthetic_ds41();
                (tok, ord, fast, "synthetic DS4.1 vocab")
            };
        let _ = tok;

        let block = concat!(
            "In distributed inference systems, prefill latency scales with prompt length, ",
            "KV cache page alignment, and tokenizer throughput across worker threads.\n",
            "fn schedule_chunk(pos: usize, len: usize) -> usize { (pos + len).min(524288) }\n",
            "Measurements recorded at 8192, 32768, 131072, 262144, and 524288 tokens.\n",
        );
        let block_tokens = fast.encode(block, false, false).0.len();

        let make_prompt = |target_tokens: usize| -> String {
            let reps = target_tokens.div_ceil(block_tokens);
            let mut s = String::with_capacity(reps * block.len());
            for i in 0..reps {
                s.push_str(block);
                if i % 16 == 0 {
                    s.push_str(&format!("section_{i}: value={}\n", i * 17 + 3));
                }
            }
            s
        };

        fn median_ms(iters: usize, mut f: impl FnMut()) -> f64 {
            f(); // warmup
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                f();
                samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            samples.sort_by(f64::total_cmp);
            samples[samples.len() / 2]
        }

        eprintln!("=== DS4.1 CPU Tokenizer Benchmark ({vocab_label}, ids-only + full bit-exact parity) ===");
        let b16 = EncodeThreadBudget::new(16);
        let _ = b16.pool.ensure_workers(15);
        let b24 = EncodeThreadBudget::new(24);
        let _ = b24.pool.ensure_workers(23);
        let b1 = EncodeThreadBudget::new(1);

        for (label, target_toks) in [
            ("8K", 8_192usize),
            ("32K", 32_768usize),
            ("128K", 131_072usize),
            ("512K", 524_288usize),
        ] {
            let prompt = make_prompt(target_toks);
            let expected = ord.encode(prompt.as_str(), false).unwrap();
            let actual_toks = expected.get_ids().len();
            let mb = prompt.len() as f64 / (1024.0 * 1024.0);

            // Verify 100% bit-exact ID AND offset parity on the real vocabulary!
            let (fast_ids, fast_offs) = encode_with_budget_fast(
                &ord,
                Some(&fast),
                false,
                &prompt,
                false,
                true,
                &b24,
                false,
            )
            .unwrap();
            assert_eq!(fast_ids.as_slice(), expected.get_ids(), "{label} IDs parity failed!");
            assert_eq!(fast_offs.as_slice(), expected.get_offsets(), "{label} offsets parity failed!");

            let iters = if target_toks >= 524_288 { 5 } else { 9 };
            // main baseline: HF tokenizers with main's PARALLEL_ENCODE_MAX_THREADS=16 (and T=1)
            let ref_t1_ms = median_ms(3, || {
                let enc = ord.encode(prompt.as_str(), false).unwrap();
                black_box(enc.get_ids().len());
            });
            let ref_t16_ms = median_ms(iters, || {
                let r = encode_with_budget_impl(&ord, &prompt, false, false, &b16, false).unwrap();
                black_box(r.0.len());
            });
            let fast_t1_ms = median_ms(iters, || {
                let r = encode_with_budget_fast(&ord, Some(&fast), false, &prompt, false, false, &b1, false).unwrap();
                black_box(r.0.len());
            });
            let fast_t16_ms = median_ms(iters, || {
                let r = encode_with_budget_fast(&ord, Some(&fast), false, &prompt, false, false, &b16, false).unwrap();
                black_box(r.0.len());
            });
            let fast_t24_ms = median_ms(iters, || {
                let r = encode_with_budget_fast(&ord, Some(&fast), false, &prompt, false, false, &b24, false).unwrap();
                black_box(r.0.len());
            });
            eprintln!(
                "  {label:4} ({actual_toks:6} tok, {mb:5.2} MiB): main_HF[T=1]={ref_t1_ms:7.2}ms [T=16]={ref_t16_ms:6.2}ms | fast[T=1]={fast_t1_ms:6.2}ms [T=16]={fast_t16_ms:5.2}ms [T=24]={fast_t24_ms:5.2}ms | speedup(T16)={:.1}x speedup(T24)={:.1}x",
                ref_t16_ms / fast_t16_ms,
                ref_t16_ms / fast_t24_ms,
            );
        }

        eprintln!("=== High-Entropy Unique Text Benchmark ({vocab_label}, piece-cache miss stress) ===");
        let vocab_words: Vec<String> = (0..12_000usize)
            .map(|i| {
                const PREFIXES: &[&str] = &[
                    "hyper", "micro", "quant", "tensor", "sched", "cache", "prefill", "decode",
                    "kernel", "stream", "radix", "graph", "layer", "block", "chunk", "token",
                ];
                const SUFFIXES: &[&str] = &[
                    "alpha", "beta", "gamma", "delta", "omega", "sigma", "theta", "kappa",
                    "lambda", "vector", "matrix", "scalar", "buffer", "offset", "cursor", "window",
                ];
                format!(
                    "{}_{}_{}",
                    PREFIXES[i % PREFIXES.len()],
                    SUFFIXES[(i / PREFIXES.len()) % SUFFIXES.len()],
                    i
                )
            })
            .collect();
        let make_high_entropy = |target_bytes: usize| -> String {
            let mut s = String::with_capacity(target_bytes + 256);
            let mut rng = 0x5EED_CAFE_BABE_1234u64;
            let mut col = 0usize;
            while s.len() < target_bytes {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let w = &vocab_words[(rng as usize) % vocab_words.len()];
                s.push_str(w);
                col += 1;
                if col >= 12 {
                    s.push_str(".\n");
                    col = 0;
                } else {
                    s.push(' ');
                }
            }
            s
        };
        for (label, bytes_target) in [
            ("8K-HE", 44 * 1024usize),
            ("32K-HE", 176 * 1024usize),
            ("128K-HE", 704 * 1024usize),
            ("512K-HE", 2816 * 1024usize),
        ] {
            let prompt = make_high_entropy(bytes_target);
            let expected = ord.encode(prompt.as_str(), false).unwrap();
            let actual_toks = expected.get_ids().len();
            let mb = prompt.len() as f64 / (1024.0 * 1024.0);
            let (fast_ids, fast_offs) = encode_with_budget_fast(
                &ord,
                Some(&fast),
                false,
                &prompt,
                false,
                true,
                &b24,
                false,
            )
            .unwrap();
            assert_eq!(fast_ids.as_slice(), expected.get_ids(), "{label} IDs parity failed!");
            assert_eq!(fast_offs.as_slice(), expected.get_offsets(), "{label} offsets parity failed!");

            let iters = if bytes_target >= 2000 * 1024 { 5 } else { 7 };
            let ref_t16_ms = median_ms(iters, || {
                let r = encode_with_budget_impl(&ord, &prompt, false, false, &b16, false).unwrap();
                black_box(r.0.len());
            });
            let fast_t1_ms = median_ms(iters, || {
                let r = encode_with_budget_fast(&ord, Some(&fast), false, &prompt, false, false, &b1, false).unwrap();
                black_box(r.0.len());
            });
            let fast_t16_ms = median_ms(iters, || {
                let r = encode_with_budget_fast(&ord, Some(&fast), false, &prompt, false, false, &b16, false).unwrap();
                black_box(r.0.len());
            });
            let fast_t24_ms = median_ms(iters, || {
                let r = encode_with_budget_fast(&ord, Some(&fast), false, &prompt, false, false, &b24, false).unwrap();
                black_box(r.0.len());
            });
            eprintln!(
                "  {label:7} ({actual_toks:6} tok, {mb:5.2} MiB): main_HF[T=16]={ref_t16_ms:6.2}ms | fast[T=1]={fast_t1_ms:6.2}ms [T=16]={fast_t16_ms:5.2}ms [T=24]={fast_t24_ms:5.2}ms | speedup(T16)={:.1}x speedup(T24)={:.1}x",
                ref_t16_ms / fast_t16_ms,
                ref_t16_ms / fast_t24_ms,
            );
        }

        eprintln!("=== PrefixHistory Cold-Miss Hash Benchmark (main eager vs PR lazy block0) ===");
        let identity = [0x42u8; 32];
        for ntoks in [8_192usize, 32_768, 131_072, 524_288] {
            let tokens: Vec<u32> = (0..ntoks).map(|i| ((i * 2654435761) & 0x1ffff) as u32).collect();
            let eager_ms = median_ms(11, || {
                let mut h = crate::cache::PrefixHistory::new(identity);
                h.append(&tokens, &[]).unwrap();
                // main materialized all N/64 blocks upfront during append/lookup:
                let key = h.key_at(ntoks as u64);
                black_box(key);
            });
            let lazy_ms = median_ms(11, || {
                let mut h = crate::cache::PrefixHistory::new(identity);
                h.append(&tokens, &[]).unwrap();
                // PR cold-miss lookup only evaluates block0_key():
                let b0 = h.block0_key();
                debug_assert!(!h.is_materialized());
                black_box(b0);
            });
            eprintln!(
                "  PrefixHistory ({ntoks:6} tok): main_eager={eager_ms:7.3}ms | PR_lazy_block0={lazy_ms:7.3}ms | speedup={:.1}x",
                eager_ms / lazy_ms,
            );
        }
    }
}
