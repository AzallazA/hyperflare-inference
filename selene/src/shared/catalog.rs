/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Self-healing per-directory metadata catalog (`.catalog`) for `.ckpt` startup scans.
//!
//! `.ckpt` files remain the authoritative on-disk source of truth. On Unix, the
//! catalog is a compact, CRC32-framed, append-only sidecar inside each
//! `DirectoryLock`-owned namespace directory that caches each record's trimmed
//! header metadata keyed by `(file_name, FileStamp)`.
//!
//! On startup, `record::scan` reads `.catalog` in one sequential read, sweeps
//! `.ckpt` entries in `d_ino` order via `symlink_metadata`, verifies POSIX
//! identity/size/timestamps/mode/ownership and effective-user DAC readability,
//! and skips opening `.ckpt` files whose stamp matches. Any missing, resized,
//! replaced, chmodded, chowned, or unreadable-by-DAC file misses the catalog
//! and falls back to opening and reading the `.ckpt` header from disk.
//!
//! Trade-off and assumptions: the catalog assumes exclusive ownership under
//! `DirectoryLock` by the current Unix user (sidecars with foreign ownership
//! or group/world write bits are ignored). Skipping `.ckpt` opens on a matching
//! POSIX `FileStamp` means silent on-disk media errors with unchanged inode
//! metadata are detected on subsequent read rather than at boot, and an
//! external same-tick, same-length in-place edit that alters header parent
//! metadata could affect orphan pruning before a read detects it. All catalog
//! writes are best-effort hints: failures never fail startup or record
//! publication.

#[cfg(unix)]
use std::collections::HashMap;
#[cfg(unix)]
use std::fs::{self, File};
#[cfg(unix)]
use std::path::Path;

#[cfg(unix)]
use super::packed;
#[cfg(unix)]
use super::record::{HEADER_BYTES, Header};

#[cfg(unix)]
pub(crate) const CATALOG_NAME: &str = ".catalog";
pub(crate) const CATALOG_TEMP_NAME: &str = ".catalog.tmp";

#[cfg(unix)]
const MAGIC: [u8; 8] = *b"FLRCAT01";
#[cfg(unix)]
const VERSION: u32 = 1;
#[cfg(unix)]
const FILE_HEADER_BYTES: usize = 12;
#[cfg(unix)]
const KIND_FULL: u8 = 1;
#[cfg(unix)]
const KIND_STAT: u8 = 2;
#[cfg(unix)]
const KIND_CAPPED: u8 = 3;
#[cfg(unix)]
const STAMP_BYTES: usize = 68;
#[cfg(unix)]
const MAX_META_BYTES: usize = HEADER_BYTES + packed::MAX_DIRECTORY;
#[cfg(unix)]
const MAX_NAME_BYTES: usize = 256;
#[cfg(unix)]
const MAX_PAYLOAD_BYTES: usize = 1 + STAMP_BYTES + 2 + MAX_NAME_BYTES + 2 + 4 + MAX_META_BYTES;
#[cfg(unix)]
pub(crate) const MAX_CATALOG_BYTES: u64 = 512 << 20;
#[cfg(unix)]
const CAPPED_FRAME_BYTES: u64 = 9;

/// Exact POSIX inode identity, size, timestamps, mode, and ownership stamp.
/// Combined with an effective-user DAC readability check, this invalidates
/// entries across normal local filesystem mutations (`write`, `truncate`,
/// `rename`, `chmod`, `chown`, cross-device copy, and credential changes).
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileStamp {
    pub(crate) dev: u64,
    pub(crate) ino: u64,
    pub(crate) size: u64,
    pub(crate) mtime_sec: i64,
    pub(crate) mtime_nsec: i64,
    pub(crate) ctime_sec: i64,
    pub(crate) ctime_nsec: i64,
    pub(crate) mode: u32,
    pub(crate) uid: u32,
    pub(crate) gid: u32,
}

#[cfg(unix)]
impl FileStamp {
    pub(crate) fn from_metadata(metadata: &fs::Metadata) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        Some(Self {
            dev: metadata.dev(),
            ino: metadata.ino(),
            size: metadata.size(),
            mtime_sec: metadata.mtime(),
            mtime_nsec: metadata.mtime_nsec(),
            ctime_sec: metadata.ctime(),
            ctime_nsec: metadata.ctime_nsec(),
            mode: metadata.mode(),
            uid: metadata.uid(),
            gid: metadata.gid(),
        })
    }

    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.dev.to_le_bytes());
        out.extend_from_slice(&self.ino.to_le_bytes());
        out.extend_from_slice(&self.size.to_le_bytes());
        out.extend_from_slice(&self.mtime_sec.to_le_bytes());
        out.extend_from_slice(&self.mtime_nsec.to_le_bytes());
        out.extend_from_slice(&self.ctime_sec.to_le_bytes());
        out.extend_from_slice(&self.ctime_nsec.to_le_bytes());
        out.extend_from_slice(&self.mode.to_le_bytes());
        out.extend_from_slice(&self.uid.to_le_bytes());
        out.extend_from_slice(&self.gid.to_le_bytes());
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < STAMP_BYTES {
            return None;
        }
        Some(Self {
            dev: u64::from_le_bytes(bytes[0..8].try_into().ok()?),
            ino: u64::from_le_bytes(bytes[8..16].try_into().ok()?),
            size: u64::from_le_bytes(bytes[16..24].try_into().ok()?),
            mtime_sec: i64::from_le_bytes(bytes[24..32].try_into().ok()?),
            mtime_nsec: i64::from_le_bytes(bytes[32..40].try_into().ok()?),
            ctime_sec: i64::from_le_bytes(bytes[40..48].try_into().ok()?),
            ctime_nsec: i64::from_le_bytes(bytes[48..56].try_into().ok()?),
            mode: u32::from_le_bytes(bytes[56..60].try_into().ok()?),
            uid: u32::from_le_bytes(bytes[60..64].try_into().ok()?),
            gid: u32::from_le_bytes(bytes[64..68].try_into().ok()?),
        })
    }
}

/// Effective Unix UID used for zero-syscall owner-only DAC checks.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Credentials {
    pub(crate) euid: u32,
}

#[cfg(unix)]
pub(crate) fn current_credentials() -> Credentials {
    // SAFETY: `geteuid` is thread-safe, has no preconditions, and cannot fail.
    unsafe {
        Credentials {
            euid: libc::geteuid(),
        }
    }
}

/// Conservative POSIX DAC fast path: accept a catalog hit without opening the
/// checkpoint only when the current effective UID owns the file and the owner
/// read bit (`0o400`) is set. Any non-owner file (including supplementary-group
/// or `0604` edge cases) or `0000` mode forces an authoritative `open()` so the
/// kernel decides readability.
#[cfg(unix)]
pub(crate) fn stamp_is_readable(stamp: FileStamp, creds: Credentials) -> bool {
    stamp.uid == creds.euid && (stamp.mode & 0o400) != 0
}

/// Verify that an opened `.catalog` sidecar is a single-linked regular file
/// owned by the current effective user and not group- or world-writable.
#[cfg(unix)]
pub(crate) fn sidecar_metadata_trusted(meta: &fs::Metadata, creds: Credentials) -> bool {
    use std::os::unix::fs::MetadataExt;
    meta.is_file()
        && meta.nlink() == 1
        && meta.uid() == creds.euid
        && (meta.mode() & 0o022) == 0
}

/// Lossless compact representation of a `.ckpt` record's raw header metadata.
///
/// The fixed 4,096-byte header block is stored only through its last nonzero
/// byte and zero-padded back to `HEADER_BYTES` on decode; any trailing v4
/// packed directory is stored verbatim after it. This preserves exact original
/// bytes (including legacy encoding versions) while shrinking typical v3
/// catalog entries by ~92%.
#[cfg(unix)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompactMeta {
    fixed_len: u16,
    bytes: Vec<u8>,
}

#[cfg(unix)]
impl CompactMeta {
    pub(crate) fn from_raw(raw: &[u8]) -> Option<Self> {
        if raw.len() < HEADER_BYTES || raw.len() > MAX_META_BYTES {
            return None;
        }
        let fixed_block = &raw[..HEADER_BYTES];
        let trimmed_len = fixed_block
            .iter()
            .rposition(|&b| b != 0)
            .map_or(0, |idx| idx + 1);
        let dir = &raw[HEADER_BYTES..];
        let mut bytes = Vec::with_capacity(trimmed_len + dir.len());
        bytes.extend_from_slice(&fixed_block[..trimmed_len]);
        bytes.extend_from_slice(dir);
        Some(Self {
            fixed_len: trimmed_len as u16,
            bytes,
        })
    }

    fn from_parts(fixed: &[u8], dir: &[u8]) -> Option<Self> {
        if fixed.len() > HEADER_BYTES || dir.len() > packed::MAX_DIRECTORY {
            return None;
        }
        let mut bytes = Vec::with_capacity(fixed.len() + dir.len());
        bytes.extend_from_slice(fixed);
        bytes.extend_from_slice(dir);
        Some(Self {
            fixed_len: fixed.len() as u16,
            bytes,
        })
    }

    pub(crate) fn fixed(&self) -> &[u8] {
        &self.bytes[..self.fixed_len as usize]
    }

    pub(crate) fn dir(&self) -> &[u8] {
        &self.bytes[self.fixed_len as usize..]
    }

    pub(crate) fn decode_header(&self) -> crate::Result<Header> {
        let fixed = self.fixed();
        let dir = self.dir();
        if dir.is_empty() {
            let mut block = [0u8; HEADER_BYTES];
            block[..fixed.len()].copy_from_slice(fixed);
            Header::decode(&block)
        } else {
            let mut block = vec![0u8; HEADER_BYTES + dir.len()];
            block[..fixed.len()].copy_from_slice(fixed);
            block[HEADER_BYTES..].copy_from_slice(dir);
            Header::decode(&block)
        }
    }

    pub(crate) fn encoded_frame_bytes(&self, name_len: usize) -> u64 {
        (8 + 1 + STAMP_BYTES + 2 + name_len + 2 + 4 + self.bytes.len()) as u64
    }
}

#[cfg(unix)]
pub(crate) struct CatalogEntry {
    pub(crate) stamp: FileStamp,
    pub(crate) meta: CompactMeta,
}

#[cfg(unix)]
pub(crate) struct Catalog {
    pub(crate) entries: HashMap<String, CatalogEntry>,
    pub(crate) existed: bool,
    pub(crate) total_frames: usize,
    pub(crate) had_corruption: bool,
    pub(crate) capped: bool,
}

#[cfg(unix)]
impl Catalog {
    fn empty(existed: bool, had_corruption: bool) -> Self {
        Self {
            entries: HashMap::new(),
            existed,
            total_frames: 0,
            had_corruption,
            capped: false,
        }
    }

    /// Sequentially load `.catalog` from `directory`. Never fails: missing,
    /// symlinked, multiply linked, non-regular, oversized, or partially written
    /// catalogs degrade cleanly to whatever valid prefix was recovered.
    pub(crate) fn load(directory: &Path) -> Self {
        Self::load_with_limit(directory, MAX_CATALOG_BYTES)
    }

    fn load_with_limit(directory: &Path, max_bytes: u64) -> Self {
        use std::io::Read;

        let path = directory.join(CATALOG_NAME);
        let Ok(file) = imp::open_read_nofollow(&path) else {
            return Self::empty(false, false);
        };
        let Ok(meta) = file.metadata() else {
            return Self::empty(false, false);
        };
        if !sidecar_metadata_trusted(&meta, current_credentials()) {
            return Self::empty(false, false);
        }
        if meta.len() > max_bytes {
            return Self::empty(true, true);
        }
        let mut buf = Vec::with_capacity(meta.len() as usize);
        if file
            .take(max_bytes.saturating_add(1))
            .read_to_end(&mut buf)
            .is_err()
            || buf.len() as u64 > max_bytes
        {
            return Self::empty(true, true);
        }
        Self::parse(&buf)
    }

    pub(crate) fn lookup(
        &self,
        name: &str,
        stamp: FileStamp,
        creds: Credentials,
    ) -> Option<&CatalogEntry> {
        if !stamp_is_readable(stamp, creds) {
            return None;
        }
        let entry = self.entries.get(name)?;
        (entry.stamp == stamp).then_some(entry)
    }

    fn parse(buf: &[u8]) -> Self {
        if buf.len() < FILE_HEADER_BYTES
            || buf[..8] != MAGIC
            || u32::from_le_bytes(buf[8..12].try_into().unwrap()) != VERSION
        {
            return Self::empty(true, true);
        }
        let mut catalog = Self::empty(true, false);
        let mut cursor = FILE_HEADER_BYTES;
        while cursor < buf.len() {
            if buf.len() - cursor < 8 {
                catalog.had_corruption = true;
                break;
            }
            let payload_len =
                u32::from_le_bytes(buf[cursor..cursor + 4].try_into().unwrap()) as usize;
            let expected_crc = u32::from_le_bytes(buf[cursor + 4..cursor + 8].try_into().unwrap());
            cursor += 8;
            if payload_len == 0 || payload_len > MAX_PAYLOAD_BYTES || buf.len() - cursor < payload_len
            {
                catalog.had_corruption = true;
                break;
            }
            let payload = &buf[cursor..cursor + payload_len];
            cursor += payload_len;
            if crc32fast::hash(payload) != expected_crc {
                catalog.had_corruption = true;
                break;
            }
            catalog.total_frames += 1;
            if !catalog.apply_payload(payload) {
                catalog.had_corruption = true;
                break;
            }
        }
        catalog
    }

    fn apply_payload(&mut self, payload: &[u8]) -> bool {
        let Some(&kind) = payload.first() else {
            return false;
        };
        let body = &payload[1..];
        match kind {
            KIND_FULL => {
                let Some(stamp) = FileStamp::decode(body) else {
                    return false;
                };
                let rest = &body[STAMP_BYTES..];
                if rest.len() < 2 {
                    return false;
                }
                let name_len = u16::from_le_bytes(rest[0..2].try_into().unwrap()) as usize;
                let rest = &rest[2..];
                if name_len == 0 || name_len > MAX_NAME_BYTES || rest.len() < name_len + 6 {
                    return false;
                }
                let Ok(name) = std::str::from_utf8(&rest[..name_len]) else {
                    return false;
                };
                let rest = &rest[name_len..];
                let fixed_len = u16::from_le_bytes(rest[0..2].try_into().unwrap()) as usize;
                let dir_len = u32::from_le_bytes(rest[2..6].try_into().unwrap()) as usize;
                let rest = &rest[6..];
                let Some(expected) = fixed_len.checked_add(dir_len) else {
                    return false;
                };
                if fixed_len > HEADER_BYTES
                    || dir_len > packed::MAX_DIRECTORY
                    || rest.len() != expected
                {
                    return false;
                }
                let Some(meta) = CompactMeta::from_parts(&rest[..fixed_len], &rest[fixed_len..])
                else {
                    return false;
                };
                self.entries
                    .insert(name.to_owned(), CatalogEntry { stamp, meta });
                true
            }
            KIND_STAT => {
                if body.len() < STAMP_BYTES * 2 + 2 {
                    return false;
                }
                let Some(old_stamp) = FileStamp::decode(&body[..STAMP_BYTES]) else {
                    return false;
                };
                let Some(new_stamp) = FileStamp::decode(&body[STAMP_BYTES..STAMP_BYTES * 2]) else {
                    return false;
                };
                let rest = &body[STAMP_BYTES * 2..];
                let name_len = u16::from_le_bytes(rest[0..2].try_into().unwrap()) as usize;
                let rest = &rest[2..];
                if name_len == 0 || name_len > MAX_NAME_BYTES || rest.len() != name_len {
                    return false;
                }
                let Ok(name) = std::str::from_utf8(rest) else {
                    return false;
                };
                if new_stamp.dev == old_stamp.dev
                    && new_stamp.ino == old_stamp.ino
                    && new_stamp.size < old_stamp.size
                    && new_stamp.size >= HEADER_BYTES as u64
                    && let Some(entry) = self.entries.get_mut(name)
                    && entry.stamp == old_stamp
                {
                    entry.stamp = new_stamp;
                }
                true
            }
            KIND_CAPPED => {
                if !body.is_empty() {
                    return false;
                }
                self.capped = true;
                true
            }
            _ => false,
        }
    }

    pub(crate) fn needs_rewrite(&self, live_records: usize, hits: usize, misses: usize) -> bool {
        if live_records == 0 {
            return self.existed;
        }
        if !self.existed || self.had_corruption {
            return true;
        }
        if self.capped {
            // A capped catalog intentionally covers a bounded prefix of the
            // directory. Avoid rewriting on every boot unless its live hit
            // coverage has materially degraded or stale frames accumulated.
            let stale_entries = self.entries.len().saturating_sub(hits);
            return stale_entries > self.entries.len() / 4
                || self.total_frames > self.entries.len() + self.entries.len() / 4 + 16;
        }
        misses > 0
            || self.entries.len() > live_records + live_records / 4
            || self.total_frames > live_records + live_records / 4 + 16
    }
}

/// Best-effort removal of a leftover `.catalog.tmp` sidecar so failure to
/// remove a catalog temporary file never aborts mandatory startup recovery.
#[cfg(unix)]
pub(crate) fn cleanup_temp(directory: &Path) {
    let _ = fs::remove_file(directory.join(CATALOG_TEMP_NAME));
}

/// Atomically rewrite `.catalog` with the verified surviving records (or remove
/// it if empty), enforcing `MAX_CATALOG_BYTES`. Best-effort: I/O errors are
/// ignored and `.catalog.tmp` is cleaned up on failure.
#[cfg(unix)]
pub(crate) fn rewrite(directory: &Path, items: &[(FileStamp, &str, &CompactMeta)]) {
    imp::rewrite_with_limit(directory, items, MAX_CATALOG_BYTES);
}

/// Best-effort append of a newly published `.ckpt` record to `.catalog` using
/// the already-open file descriptor (`fstat`) and raw metadata bytes.
#[cfg(unix)]
pub(crate) fn append_published(path: &Path, file: &File, meta: &[u8]) {
    imp::append_published_with_limit(path, file, meta, MAX_CATALOG_BYTES);
}

/// Best-effort append of a post-truncate stat update so row-truncated `.ckpt`
/// files remain catalog hits without re-reading their headers on next boot.
#[cfg(unix)]
pub(crate) fn append_stat_update(
    path: &Path,
    old_meta: &fs::Metadata,
    new_meta: &fs::Metadata,
) {
    imp::append_stat_update_with_limit(path, old_meta, new_meta, MAX_CATALOG_BYTES);
}

#[cfg(unix)]
mod imp {
    use std::collections::hash_map::DefaultHasher;
    use std::fs::{self, File, OpenOptions};
    use std::hash::{Hash, Hasher};
    use std::io::{self, BufWriter, Write};
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::Path;
    use std::sync::{Mutex, OnceLock};

    use super::{
        CAPPED_FRAME_BYTES, CATALOG_NAME, CATALOG_TEMP_NAME, CompactMeta, FILE_HEADER_BYTES,
        FileStamp, HEADER_BYTES, KIND_CAPPED, KIND_FULL, KIND_STAT, MAGIC, MAX_NAME_BYTES,
        MAX_PAYLOAD_BYTES, STAMP_BYTES, VERSION, current_credentials, sidecar_metadata_trusted,
    };

    const LOCK_STRIPES: usize = 64;

    /// Per-directory in-process serialization so concurrent writeback workers
    /// (e.g. `selene-manager`) never race on initial `.catalog` header creation
    /// or partial-write rollback.
    fn directory_lock(directory: &Path) -> &'static Mutex<()> {
        static STRIPES: OnceLock<[Mutex<()>; LOCK_STRIPES]> = OnceLock::new();
        let stripes = STRIPES.get_or_init(|| std::array::from_fn(|_| Mutex::new(())));
        let mut hasher = DefaultHasher::new();
        directory.hash(&mut hasher);
        &stripes[(hasher.finish() as usize) % LOCK_STRIPES]
    }

    pub(super) fn rewrite_with_limit(
        directory: &Path,
        items: &[(FileStamp, &str, &CompactMeta)],
        max_bytes: u64,
    ) {
        let _guard = directory_lock(directory)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let final_path = directory.join(CATALOG_NAME);
        if let Ok(existing) = fs::symlink_metadata(&final_path)
            && !sidecar_metadata_trusted(&existing, current_credentials())
        {
            return;
        }
        if items.is_empty() {
            let _ = fs::remove_file(&final_path);
            return;
        }
        if max_bytes < FILE_HEADER_BYTES as u64 + CAPPED_FRAME_BYTES {
            return;
        }
        let temp_path = directory.join(CATALOG_TEMP_NAME);
        let _ = fs::remove_file(&temp_path);
        let result: io::Result<()> = (|| {
            let file = create_new_nofollow(&temp_path)?;
            let mut writer = BufWriter::with_capacity(64 * 1024, file);
            write_file_header(&mut writer)?;
            let mut written = FILE_HEADER_BYTES as u64;
            let mut frame = Vec::new();
            let mut capped = false;
            for &(stamp, name, meta) in items {
                if !encode_full_frame(&mut frame, stamp, name, meta) {
                    continue;
                }
                let next_written = written.saturating_add(frame.len() as u64);
                // Reserve space for `KIND_CAPPED` whenever more items may follow.
                if next_written.saturating_add(CAPPED_FRAME_BYTES) > max_bytes {
                    capped = true;
                    break;
                }
                writer.write_all(&frame)?;
                written = next_written;
            }
            if capped {
                encode_capped_frame(&mut frame);
                writer.write_all(&frame)?;
            }
            writer.flush()?;
            drop(writer);
            fs::rename(&temp_path, &final_path)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp_path);
        }
    }

    pub(super) fn append_published_with_limit(
        path: &Path,
        file: &File,
        raw_meta: &[u8],
        max_bytes: u64,
    ) {
        let Some(directory) = path.parent() else {
            return;
        };
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            return;
        };
        let Ok(file_meta) = file.metadata() else {
            return;
        };
        let Some(stamp) = FileStamp::from_metadata(&file_meta) else {
            return;
        };
        let Some(compact) = CompactMeta::from_raw(raw_meta) else {
            return;
        };
        let mut frame = Vec::new();
        if !encode_full_frame(&mut frame, stamp, name, &compact) {
            return;
        }
        append_frame(directory, &frame, true, max_bytes);
    }

    pub(super) fn append_stat_update_with_limit(
        path: &Path,
        old_meta: &fs::Metadata,
        new_meta: &fs::Metadata,
        max_bytes: u64,
    ) {
        let Some(directory) = path.parent() else {
            return;
        };
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            return;
        };
        let (Some(old_stamp), Some(new_stamp)) = (
            FileStamp::from_metadata(old_meta),
            FileStamp::from_metadata(new_meta),
        ) else {
            return;
        };
        if old_stamp.dev != new_stamp.dev
            || old_stamp.ino != new_stamp.ino
            || new_stamp.size >= old_stamp.size
            || new_stamp.size < HEADER_BYTES as u64
        {
            return;
        }
        let mut frame = Vec::new();
        if !encode_stat_frame(&mut frame, old_stamp, new_stamp, name) {
            return;
        }
        append_frame(directory, &frame, false, max_bytes);
    }

    fn write_file_header(writer: &mut impl Write) -> io::Result<()> {
        let mut header = [0u8; FILE_HEADER_BYTES];
        header[..8].copy_from_slice(&MAGIC);
        header[8..12].copy_from_slice(&VERSION.to_le_bytes());
        writer.write_all(&header)
    }

    fn encode_full_frame(
        out: &mut Vec<u8>,
        stamp: FileStamp,
        name: &str,
        meta: &CompactMeta,
    ) -> bool {
        let fixed = meta.fixed();
        let dir = meta.dir();
        if name.is_empty() || name.len() > MAX_NAME_BYTES || fixed.len() > HEADER_BYTES {
            return false;
        }
        let payload_len = 1 + STAMP_BYTES + 2 + name.len() + 2 + 4 + fixed.len() + dir.len();
        if payload_len > MAX_PAYLOAD_BYTES {
            return false;
        }
        out.clear();
        out.reserve(8 + payload_len);
        out.extend_from_slice(&(payload_len as u32).to_le_bytes());
        out.extend_from_slice(&[0u8; 4]); // CRC placeholder
        let payload_start = out.len();
        out.push(KIND_FULL);
        stamp.encode(out);
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(fixed.len() as u16).to_le_bytes());
        out.extend_from_slice(&(dir.len() as u32).to_le_bytes());
        out.extend_from_slice(fixed);
        out.extend_from_slice(dir);
        let crc = crc32fast::hash(&out[payload_start..]);
        out[4..8].copy_from_slice(&crc.to_le_bytes());
        true
    }

    fn encode_stat_frame(
        out: &mut Vec<u8>,
        old_stamp: FileStamp,
        new_stamp: FileStamp,
        name: &str,
    ) -> bool {
        if name.is_empty() || name.len() > MAX_NAME_BYTES {
            return false;
        }
        let payload_len = 1 + STAMP_BYTES * 2 + 2 + name.len();
        if payload_len > MAX_PAYLOAD_BYTES {
            return false;
        }
        out.clear();
        out.reserve(8 + payload_len);
        out.extend_from_slice(&(payload_len as u32).to_le_bytes());
        out.extend_from_slice(&[0u8; 4]);
        let payload_start = out.len();
        out.push(KIND_STAT);
        old_stamp.encode(out);
        new_stamp.encode(out);
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        let crc = crc32fast::hash(&out[payload_start..]);
        out[4..8].copy_from_slice(&crc.to_le_bytes());
        true
    }

    fn encode_capped_frame(out: &mut Vec<u8>) {
        out.clear();
        out.reserve(CAPPED_FRAME_BYTES as usize);
        out.extend_from_slice(&1u32.to_le_bytes());
        let crc = crc32fast::hash(&[KIND_CAPPED]);
        out.extend_from_slice(&crc.to_le_bytes());
        out.push(KIND_CAPPED);
    }

    fn append_frame(directory: &Path, frame: &[u8], create: bool, max_bytes: u64) {
        let _guard = directory_lock(directory)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let catalog_path = directory.join(CATALOG_NAME);
        let Ok(mut file) = OpenOptions::new()
            .create(create)
            .append(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(&catalog_path)
        else {
            return;
        };
        let Ok(meta) = file.metadata() else {
            return;
        };
        if !sidecar_metadata_trusted(&meta, current_credentials()) {
            return;
        }
        let prev_len = meta.len();
        let extra = if prev_len == 0 {
            FILE_HEADER_BYTES.saturating_add(frame.len()) as u64
        } else {
            frame.len() as u64
        };
        if prev_len.saturating_add(extra) > max_bytes {
            return;
        }
        let write_result = if prev_len == 0 {
            let mut combined = Vec::with_capacity(FILE_HEADER_BYTES + frame.len());
            combined.extend_from_slice(&MAGIC);
            combined.extend_from_slice(&VERSION.to_le_bytes());
            combined.extend_from_slice(frame);
            file.write_all(&combined)
        } else {
            file.write_all(frame)
        };
        if write_result.is_err() {
            // Roll back any torn partial frame so subsequent appends stay readable.
            let _ = file.set_len(prev_len);
        }
    }

    pub(super) fn open_read_nofollow(path: &Path) -> io::Result<File> {
        OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(path)
    }

    fn create_new_nofollow(path: &Path) -> io::Result<File> {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(path)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::PrefixKey;
    use crate::shared::disk::{DiskThread, Job, PackedPayload};
    use crate::shared::record::{DirectoryLock, RankSizes, file_name, scan_with_stats};
    use crate::shared::wire::{
        PackedOffer, PackedUnit,
        packed_unit::{Kind, Representation},
    };
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    const IDENTITY: [u8; 32] = [0x44; 32];
    const FINGERPRINT: [u8; 16] = [0x55; 16];
    const BUCKET: [u8; 16] = [0x66; 16];
    const PAGE_TOKENS: u64 = 64;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "flare-catalog-test-{}-{}-{n}",
                std::process::id(),
                label
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn ranks() -> Vec<RankSizes> {
        vec![RankSizes {
            planes: vec![4096],
            row_bytes: 4096,
        }]
    }

    fn make_key(chain: u64, step: u64) -> PrefixKey {
        let mut digest = [0u8; 16];
        digest[..8].copy_from_slice(&chain.to_be_bytes());
        digest[8..16].copy_from_slice(&step.to_be_bytes());
        PrefixKey {
            consumed_tokens: (step + 1) * PAGE_TOKENS,
            digest,
        }
    }

    fn make_header(chain: u64, step: u64, packed: bool) -> Header {
        let ranks = ranks();
        let key = make_key(chain, step);
        let parent = (step > 0).then(|| make_key(chain, step - 1));
        let base = Header::from_sizes(
            PAGE_TOKENS,
            ranks.clone(),
            IDENTITY,
            FINGERPRINT,
            key,
            parent,
            BUCKET,
            1,
            1_750_000_000 + chain * 10 + step,
        )
        .unwrap();
        if !packed {
            return base;
        }
        let first_page = parent.map_or(0, |p| p.consumed_tokens / PAGE_TOKENS);
        let units = vec![
            PackedUnit {
                kind: Kind::Page as i32,
                logical_index: first_page,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x42; 32],
                original_length: ranks[0].page_record_bytes(),
                stored_length: 256,
                replicas: Vec::new(),
                stored_crc: 11,
                original_crc: 22,
                raw_xxh3: 0,
            },
            PackedUnit {
                kind: Kind::Row as i32,
                logical_index: 0,
                stored_rank: 0,
                representation: Representation::Packet as i32,
                profile: vec![0x42; 32],
                original_length: ranks[0].row_record_bytes(),
                stored_length: 256,
                replicas: Vec::new(),
                stored_crc: 33,
                original_crc: 44,
                raw_xxh3: 0,
            },
        ];
        base.with_packed(PackedOffer { first_page, units }).unwrap()
    }

    fn write_ckpt(dir: &Path, header: &Header) -> (PathBuf, Vec<u8>) {
        let path = dir.join(file_name(&header.key));
        let meta = if header.packed.is_some() {
            header.packed_metadata().unwrap()
        } else {
            header.encode().unwrap().to_vec()
        };
        let mut bytes = vec![0u8; header.length_with_row() as usize];
        bytes[..meta.len()].copy_from_slice(&meta);
        fs::write(&path, &bytes).unwrap();
        (path, meta)
    }

    #[test]
    fn compact_meta_trims_v3_padding_and_roundtrips_v3_and_v4() {
        let v3 = make_header(1, 0, false);
        let v3_raw = v3.encode().unwrap();
        let v3_compact = CompactMeta::from_raw(&v3_raw).unwrap();
        assert!(
            v3_compact.fixed().len() < 300,
            "expected trimmed v3 fixed header < 300B, got {}",
            v3_compact.fixed().len()
        );
        assert!(v3_compact.dir().is_empty());
        assert_eq!(v3_compact.decode_header().unwrap(), v3);

        let v4 = make_header(2, 0, true);
        let v4_raw = v4.packed_metadata().unwrap();
        let v4_compact = CompactMeta::from_raw(&v4_raw).unwrap();
        assert!(v4_compact.fixed().len() < 300);
        assert_eq!(v4_compact.dir(), &v4_raw[HEADER_BYTES..]);
        assert_eq!(v4_compact.decode_header().unwrap(), v4);
    }

    #[test]
    fn cold_scan_builds_compact_0600_catalog_and_warm_rescan_hits_all() {
        let dir = TempDir::new("cold-warm");
        let ranks = ranks();
        let mut expected = Vec::new();
        for chain in 0..8 {
            for step in 0..3 {
                let h = make_header(chain, step, (chain + step) % 2 == 1);
                write_ckpt(&dir.0, &h);
                expected.push(h.key);
            }
        }
        let lock = DirectoryLock::acquire(&dir.0).unwrap();

        let (first, first_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(first.len(), expected.len());
        assert_eq!(first_stats.hits, 0);
        assert_eq!(first_stats.misses, expected.len());

        let catalog_meta = fs::symlink_metadata(dir.0.join(CATALOG_NAME)).unwrap();
        assert_eq!(catalog_meta.permissions().mode() & 0o777, 0o600);
        assert!(
            catalog_meta.len() < 16 * 1024,
            "expected compact catalog < 16 KiB for 24 records, got {}",
            catalog_meta.len()
        );

        let (second, second_stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(second.len(), expected.len());
        assert_eq!(second_stats.hits, expected.len());
        assert_eq!(second_stats.misses, 0);
        assert_eq!(
            first.iter().map(|r| (r.header.key, r.row)).collect::<Vec<_>>(),
            second.iter().map(|r| (r.header.key, r.row)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn external_mutations_and_credential_drift_force_miss_or_fail_closed() {
        let dir = TempDir::new("mutations");
        let ranks = ranks();
        let h0 = make_header(1, 0, false);
        let h1 = make_header(1, 1, false);
        let h2 = make_header(2, 0, true);
        let (p0, _) = write_ckpt(&dir.0, &h0);
        let (p1, _) = write_ckpt(&dir.0, &h1);
        let (p2, _) = write_ckpt(&dir.0, &h2);
        let lock = DirectoryLock::acquire(&dir.0).unwrap();

        let (_, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.misses, 3);

        // Verify owner-only DAC check rejects different UIDs (including 0604
        // supplementary-group edge cases) even with an identical FileStamp.
        let p0_stamp = FileStamp::from_metadata(&fs::symlink_metadata(&p0).unwrap()).unwrap();
        let mut restricted_stamp = p0_stamp;
        restricted_stamp.mode = 0o100604;
        assert!(stamp_is_readable(
            restricted_stamp,
            Credentials {
                euid: restricted_stamp.uid,
            }
        ));
        assert!(!stamp_is_readable(
            restricted_stamp,
            Credentials {
                euid: restricted_stamp.uid.wrapping_add(1),
            }
        ));

        // 1) Truncating h0 externally to page-only misses and recomputes `row = false`.
        let file = File::options().write(true).open(&p0).unwrap();
        file.set_len(h0.row_segment).unwrap();
        drop(file);
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 1);
        assert!(!scanned.iter().find(|r| r.header.key == h0.key).unwrap().row);

        // 2) Corrupting h1 externally causes a miss and invalidation/deletion.
        fs::write(&p1, b"corrupt-bytes").unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 1);
        assert!(!p1.exists());
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].header.key, h2.key);

        // 3) Unreadable chmod 0000 misses catalog and fails closed (non-root).
        if current_credentials().euid != 0 {
            fs::set_permissions(&p2, fs::Permissions::from_mode(0o000)).unwrap();
            let err = scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks);
            fs::set_permissions(&p2, fs::Permissions::from_mode(0o600)).unwrap();
            assert!(err.is_err(), "unreadable 0000 file must fail scan closed");
            assert!(p2.exists(), "unreadable file must not be deleted");
        }
    }

    #[test]
    fn stat_update_rejects_stale_header_before_truncate() {
        let dir = TempDir::new("stat-stale");
        let ranks = ranks();
        let h0 = make_header(10, 0, false);
        let h1 = make_header(10, 1, false);
        let (p0, _) = write_ckpt(&dir.0, &h0);
        write_ckpt(&dir.0, &h1);
        let lock = DirectoryLock::acquire(&dir.0).unwrap();

        // Populate catalog with valid h0 and h1.
        let (_, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.misses, 2);

        // Corrupt h0's header bytes in place (changing mtime/ctime/size slightly
        // or rewriting in place), then simulate a truncate appending KIND_STAT.
        let mut corrupt = fs::read(&p0).unwrap();
        corrupt[0..8].copy_from_slice(b"BADMAGIC");
        fs::write(&p0, &corrupt).unwrap();
        let f = File::options().write(true).open(&p0).unwrap();
        let old_meta = f.metadata().unwrap();
        f.set_len(h0.row_segment).unwrap();
        let new_meta = f.metadata().unwrap();
        append_stat_update(&p0, &old_meta, &new_meta);
        drop(f);

        // Next scan MUST NOT accept the stale cached header for p0: `old_stamp`
        // did not match the catalog's original stamp, so p0 misses, fails
        // header decode, and gets deleted (along with its now-orphaned child h1).
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.hits, 1); // h1 hit before orphan pruning
        assert_eq!(stats.misses, 1); // p0 missed and detected corruption
        assert!(scanned.is_empty());
        assert!(!p0.exists());
    }

    #[test]
    fn corrupt_tail_and_symlink_and_fifo_and_hardlink_sidecars_are_safe() {
        let dir = TempDir::new("corrupt-safe");
        let ranks = ranks();
        let h0 = make_header(3, 0, false);
        let h1 = make_header(4, 0, true);
        write_ckpt(&dir.0, &h0);
        write_ckpt(&dir.0, &h1);
        let lock = DirectoryLock::acquire(&dir.0).unwrap();

        scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        let catalog_path = dir.0.join(CATALOG_NAME);

        // 1) Truncate catalog mid-second-frame: valid prefix survives, tail repaired.
        let raw = fs::read(&catalog_path).unwrap();
        fs::write(&catalog_path, &raw[..raw.len() - 17]).unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 2);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);

        // Next scan hits both after rewrite repaired the corrupt tail.
        let (_, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 0);

        // 2) Symlink at `.catalog` is ignored and never overwritten.
        let outside = dir.0.join("outside.txt");
        fs::write(&outside, b"do-not-touch").unwrap();
        fs::remove_file(&catalog_path).unwrap();
        std::os::unix::fs::symlink(&outside, &catalog_path).unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 2);
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 2);
        assert_eq!(fs::read(&outside).unwrap(), b"do-not-touch");
        fs::remove_file(&catalog_path).unwrap();

        // 3) Hard-linked `.catalog` (`nlink == 2`) is never read or written.
        fs::hard_link(&outside, &catalog_path).unwrap();
        let (p0, meta0) = write_ckpt(&dir.0, &h0);
        let f0 = File::open(&p0).unwrap();
        append_published(&p0, &f0, &meta0);
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 2);
        assert_eq!(stats.hits, 0);
        assert_eq!(fs::read(&outside).unwrap(), b"do-not-touch");
        fs::remove_file(&catalog_path).unwrap();

        // 4) FIFO at `.catalog` never blocks `Catalog::load` or `append_published`.
        let c_path = std::ffi::CString::new(catalog_path.to_str().unwrap()).unwrap();
        // SAFETY: valid NUL-terminated path with 0600 mode.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        append_published(&p0, &f0, &meta0);
        let loaded = Catalog::load(&dir.0);
        assert!(loaded.entries.is_empty());
        fs::remove_file(&catalog_path).unwrap();

        // 5) Group- or world-writable `.catalog` is rejected on load and append.
        append_published(&p0, &f0, &meta0);
        fs::set_permissions(&catalog_path, fs::Permissions::from_mode(0o660)).unwrap();
        let before_len = fs::symlink_metadata(&catalog_path).unwrap().len();
        append_published(&p0, &f0, &meta0);
        assert_eq!(
            fs::symlink_metadata(&catalog_path).unwrap().len(),
            before_len,
            "append must refuse group-writable sidecar"
        );
        assert!(Catalog::load(&dir.0).entries.is_empty());
        fs::remove_file(&catalog_path).unwrap();
    }

    #[test]
    fn concurrent_first_publishes_write_one_valid_header_and_all_frames() {
        let dir = TempDir::new("concurrent-init");
        let ranks = ranks();
        let mut files = Vec::new();
        for chain in 0..24 {
            let h = make_header(chain, 0, chain % 2 == 1);
            let (path, meta) = write_ckpt(&dir.0, &h);
            files.push((path, meta));
        }

        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for chunk in files.chunks(3) {
                let b = &barrier;
                scope.spawn(move || {
                    b.wait();
                    for (path, meta) in chunk {
                        let f = File::open(path).unwrap();
                        append_published(path, &f, meta);
                    }
                });
            }
        });

        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), files.len());
        assert_eq!(stats.hits, files.len());
        assert_eq!(stats.misses, 0);
    }

    #[test]
    fn byte_cap_bounds_rewrite_and_avoids_infinite_rewrite_loop() {
        let dir = TempDir::new("byte-cap");
        let mut items = Vec::new();
        for chain in 0..20 {
            let h = make_header(chain, 0, false);
            let (path, meta) = write_ckpt(&dir.0, &h);
            let stamp = FileStamp::from_metadata(&fs::symlink_metadata(&path).unwrap()).unwrap();
            let name = path.file_name().unwrap().to_str().unwrap().to_owned();
            items.push((stamp, name, CompactMeta::from_raw(&meta).unwrap()));
        }
        let borrowed: Vec<(FileStamp, &str, &CompactMeta)> = items
            .iter()
            .map(|(s, n, m)| (*s, n.as_str(), m))
            .collect();

        // Cap at 2,000 bytes: fits ~5 records plus header and KIND_CAPPED marker.
        let limit = 2_000u64;
        imp::rewrite_with_limit(&dir.0, &borrowed, limit);
        let len = fs::symlink_metadata(dir.0.join(CATALOG_NAME)).unwrap().len();
        assert!(len <= limit, "catalog size {len} exceeded cap {limit}");

        let loaded = Catalog::load_with_limit(&dir.0, limit);
        assert!(loaded.existed);
        assert!(!loaded.had_corruption);
        assert!(loaded.capped);
        assert!(!loaded.entries.is_empty());
        assert!(loaded.entries.len() < items.len());
        // With all capped entries hitting and the tail missing, no rewrite loop!
        assert!(!loaded.needs_rewrite(
            items.len(),
            loaded.entries.len(),
            items.len() - loaded.entries.len()
        ));
        // If most capped entries disappeared, rewrite IS triggered.
        assert!(loaded.needs_rewrite(items.len(), 0, items.len()));
    }

    #[test]
    fn disk_thread_write_record_write_packed_and_truncate_populate_catalog() {
        let dir = TempDir::new("disk-thread-e2e");
        let ranks = ranks();
        let mut disk = DiskThread::start("catalog-e2e").unwrap();
        let wait_one = |disk: &DiskThread| {
            let mut replies = Vec::new();
            while replies.is_empty() {
                disk.poll(&mut replies);
                if replies.is_empty() {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            replies.pop().unwrap()
        };

        // 1) Publish v3 record via `Job::write_record` (manager-style whole record).
        let h0 = make_header(50, 0, false);
        let h0_len = h0.length_with_row();
        let mut h0_buf = vec![0u8; h0_len as usize];
        h0_buf[..HEADER_BYTES].copy_from_slice(&h0.encode().unwrap());
        let p0 = dir.0.join(file_name(&h0.key));
        let tmp0 = dir.0.join(".tmp-h0.tmp");
        disk.submit(Job::write_record(
            crate::store::JobId(1),
            tmp0,
            0,
            &h0_buf,
            Some((p0.clone(), h0_len)),
        ))
        .unwrap();
        assert!(wait_one(&disk).result.is_ok());

        // 2) Publish v4 record via `Job::WritePacked`.
        let h1 = make_header(50, 1, true);
        let p1 = dir.0.join(file_name(&h1.key));
        let tmp1 = dir.0.join(".tmp-h1.tmp");
        let meta1 = h1.packed_metadata().unwrap();
        let payload1 = vec![0xABu8; (h1.length_with_row() as usize) - meta1.len()];
        disk.submit(Job::WritePacked {
            id: crate::store::JobId(2),
            temporary: tmp1,
            path: p1.clone(),
            header: h1.clone(),
            metadata: meta1,
            payloads: PackedPayload::Owned(vec![payload1]),
            sync: false,
        })
        .unwrap();
        assert!(wait_one(&disk).result.is_ok());

        // 3) Truncate h0 to page-only via `Job::Truncate`.
        disk.submit(Job::Truncate {
            id: crate::store::JobId(3),
            path: p0.clone(),
            length: h0.row_segment,
        })
        .unwrap();
        assert!(wait_one(&disk).result.is_ok());
        disk.close().unwrap();

        // Restart scan through `DirectoryLock` must get 100% catalog hits and
        // see `h0.row == false`, `h1.row == true`.
        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (scanned, stats) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 2);
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 0);
        assert!(!scanned[0].row);
        assert!(scanned[1].row);
    }

    #[test]
    fn catalog_tmp_leftover_does_not_fail_scan_and_gets_cleaned() {
        let dir = TempDir::new("catalog-tmp");
        let ranks = ranks();
        let h0 = make_header(70, 0, false);
        write_ckpt(&dir.0, &h0);
        let tmp = dir.0.join(CATALOG_TEMP_NAME);
        let mut f = File::create(&tmp).unwrap();
        f.write_all(b"partial").unwrap();
        drop(f);

        let lock = DirectoryLock::acquire(&dir.0).unwrap();
        let (scanned, _) =
            scan_with_stats(&lock, &IDENTITY, &FINGERPRINT, PAGE_TOKENS, &ranks).unwrap();
        assert_eq!(scanned.len(), 1);
        assert!(!tmp.exists());
    }
}
