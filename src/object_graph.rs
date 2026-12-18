//! Phase D v0 · Object graph deserializer — starter pieces.
//!
//! This module contains partial parsers for specific record types we've
//! successfully reverse-engineered from the decompressed `Global/Latest`
//! and `Partitions/NN` streams. It grows incrementally as more classes
//! are mapped; the `rvt-rs` v0.1 ships only the pieces we can verify
//! byte-for-byte against the 11-version reference corpus.
//!
//! # Currently supported
//!
//! - `DocumentHistory` — the sequence of Revit version strings recorded
//!   every time this file has been opened and saved in a different Revit
//!   release. Lives near the top of decompressed `Global/Latest`. Format:
//!
//!   ```text
//!   [header ~0x48 bytes: size + sentinels + counts]
//!   repeated:
//!     [u32 LE unknown_tag]     // often 0x00000007
//!     [u32 LE char_length]     // number of UTF-16 code units + separator
//!     [UTF-16LE bytes]         // the version string
//!   ```
//!
//!   Strings look like `"Revit 2024  20230308_1635(x64)"` or
//!   `"Revit 2018 - Preview Pre-Release 2018 (2018.000) : 20170106_1515(x64)/"`.

use crate::{Result, compression, reader::RevitFile, streams::GLOBAL_LATEST};
use encoding_rs::UTF_16LE;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentHistory {
    /// Ordered list of Revit version strings this file has seen, oldest first.
    pub entries: Vec<String>,
    /// Offset in the decompressed Global/Latest stream where the strings begin.
    pub string_section_offset: usize,
}

impl DocumentHistory {
    /// Extract document history from a Revit file.
    pub fn from_revit_file(rf: &mut RevitFile) -> Result<Self> {
        let bytes = rf.read_stream(GLOBAL_LATEST)?;
        // Family files prefix the gzip body with an 8-byte custom header;
        // `.rvt` project files observed in the wild sometimes have no
        // prefix and the magic sits at offset 0. `inflate_at_auto` picks
        // whichever the file actually has.
        let (_, decompressed) = compression::inflate_stream_auto(GLOBAL_LATEST, &bytes)?;
        Self::from_decompressed(&decompressed)
    }

    /// Extract from already-decompressed Global/Latest bytes.
    pub fn from_decompressed(decomp: &[u8]) -> Result<Self> {
        // Scan for every UTF-16LE occurrence of "Revit " and decode the
        // string that follows. Each entry lives near a length prefix but
        // the framing between entries isn't perfectly consistent across
        // versions, so we're resilient: find each marker, read until
        // terminator (null or non-printable), dedupe.
        const PROBE: [u8; 12] = [b'R', 0, b'e', 0, b'v', 0, b'i', 0, b't', 0, b' ', 0];
        let mut entries = Vec::new();
        let first = decomp
            .windows(PROBE.len())
            .position(|w| w == PROBE)
            .ok_or_else(|| {
                crate::Error::Decompress(
                    "no 'Revit ' UTF-16LE marker found in decompressed Global/Latest".into(),
                )
            })?;
        let string_section_offset = first.saturating_sub(8);

        let mut scan = 0usize;
        while scan + PROBE.len() <= decomp.len() {
            let idx = match decomp[scan..].windows(PROBE.len()).position(|w| w == PROBE) {
                Some(p) => scan + p,
                None => break,
            };
            // Read UTF-16LE until we hit a null code unit (00 00) or 256 chars.
            let mut end = idx;
            let max_end = (idx + 512).min(decomp.len());
            while end + 2 <= max_end {
                let c = u16::from_le_bytes([decomp[end], decomp[end + 1]]);
                if c == 0 {
                    break;
                }
                // Accept typical string chars only — stop on control bytes.
                if c < 0x20 && c != b' ' as u16 {
                    break;
                }
                end += 2;
            }
            if end > idx {
                let (text, _, _) = UTF_16LE.decode(&decomp[idx..end]);
                let s = text.trim_end_matches(&['\0', '/', ' '] as &[_]).to_string();
                if s.starts_with("Revit ") && !entries.contains(&s) {
                    entries.push(s);
                }
            }
            scan = end.max(idx + 1);
        }

        Ok(Self {
            entries,
            string_section_offset,
        })
    }
}

/// A length-prefixed UTF-16LE string record discovered in the decompressed
/// `Global/Latest` stream. These appear to be the canonical "string value"
/// record format in Revit's object graph — found as:
///
/// ```text
/// [u32 LE tag]  [u32 LE char_count]  [char_count * u16 LE]
/// ```
///
/// Tags observed in the 2024 reference file include:
/// - `0x0000_0007` — the original "Revit version" tag (first entry only)
/// - `0x0029_0034` (2,687,028) — later document-version string
/// - `0x0000_0001` — sheet / level / elevation identifiers
///   (examples: `"Level 1"`, `"A100"`, `"Elevation 0"`)
/// - `0xFFFF_FFFF` — tombstone / sentinel marker
/// - Many record-specific tags
///
/// The tag value is almost certainly the class-ID that binds the record
/// to an entry in `Formats/Latest`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StringRecord {
    pub offset: usize,
    pub tag: u32,
    pub value: String,
}

/// Extract every length-prefixed UTF-16LE string record from the decompressed
/// `Global/Latest` bytes. Returns records sorted by offset.
///
/// Heuristic: at every byte position, try to read `[u32 tag][u32 char_count]`
/// and validate that the following `2 * char_count` bytes decode as mostly
/// printable UTF-16LE. False-positive rate is low in practice because
/// binary bytes rarely satisfy both the length bound and the printable-text
/// check simultaneously.
pub fn extract_string_records(decomp: &[u8]) -> Vec<StringRecord> {
    extract_string_records_range(decomp, 0, decomp.len()).0
}

fn extract_string_records_range(decomp: &[u8], start: usize, end: usize) -> (Vec<StringRecord>, usize) {
    use crate::walker::export_timing;
    // Sample hot-loop stages rather than calling into JS for every candidate.
    // Raw sample milliseconds/counts below are not full-stage totals.
    let started = export_timing::now();
    let (mut queries, mut bounded) = (0usize, 0usize);
    let (mut body_bytes, mut decoded_bytes) = (0u64, 0u64);
    let (mut mask_ms, mut body_ms, mut decode_ms, mut push_ms) = (0.0, 0.0, 0.0, 0.0);
    let (mut mask_samples, mut body_samples, mut decode_samples) = (0usize, 0usize, 0usize);
    let mut out = Vec::new();
    let mut candidates = RecordCandidates::default();
    let mut i = start;
    while i + 8 < decomp.len() {
        // Every offset the checks below accept has its count's two high
        // bytes and its first code unit's high byte zero. Offsets without
        // them are rejected one byte at a time, so jump past them.
        let sample_mask = queries % 4096 == 0;
        let tick = if sample_mask { export_timing::now() } else { 0.0 };
        let next = candidates.next(decomp, i);
        queries += 1;
        if sample_mask { mask_ms += export_timing::now() - tick; mask_samples += 1; }
        let Some(next) = next else { break; };
        if next >= end { break; }
        i = next;
        let tag = u32::from_le_bytes([decomp[i], decomp[i + 1], decomp[i + 2], decomp[i + 3]]);
        let cnt = u32::from_le_bytes([decomp[i + 4], decomp[i + 5], decomp[i + 6], decomp[i + 7]])
            as usize;
        if (1..=400).contains(&cnt) && i + 8 + 2 * cnt <= decomp.len() {
            bounded += 1;
            body_bytes += (2 * cnt) as u64;
            let body = &decomp[i + 8..i + 8 + 2 * cnt];
            // Screen on the raw code units before decoding. Every char an
            // accepted record can hold is ASCII (see `is_printable_ascii_utf16le`),
            // so acceptance is decidable on the bytes, and a length field
            // that happened to land in 1..=400 — which binary data does at
            // a large fraction of offsets — is rejected on its first code
            // unit instead of after a full decode and heap allocation.
            let tick = if sample_mask { export_timing::now() } else { 0.0 };
            let printable = is_printable_ascii_utf16le(body);
            if sample_mask { body_ms += export_timing::now() - tick; body_samples += 1; }
            if printable {
                let sample_decode = out.len() % 256 == 0;
                let tick = if sample_decode { export_timing::now() } else { 0.0 };
                let (cow, _, _) = UTF_16LE.decode(body);
                let text = cow.into_owned();
                let value = text.trim_end_matches(&['\0', '/', ' ', '\t'] as &[_]).to_string();
                decoded_bytes += body.len() as u64;
                if sample_decode { decode_ms += export_timing::now() - tick; decode_samples += 1; }
                let tick = if sample_decode { export_timing::now() } else { 0.0 };
                out.push(StringRecord {
                    offset: i,
                    tag,
                    value,
                });
                if sample_decode { push_ms += export_timing::now() - tick; }
                i += 8 + 2 * cnt;
                continue;
            }
        }
        i += 1;
    }
    let total_ms = export_timing::now() - started;
    export_timing::mark(&format!(
        "partition/string-records/scan-stats bytes={} records={} candidate_queries={queries} bounded_candidates={bounded} body_candidate_bytes={body_bytes} decoded_utf16_bytes={decoded_bytes} total_ms={total_ms:.3} mask_sample_ms={mask_ms:.3} mask_samples={mask_samples} body_sample_ms={body_ms:.3} body_samples={body_samples} decode_trim_sample_ms={decode_ms:.3} decode_samples={decode_samples} vector_push_sample_ms={push_ms:.3} vector_push_samples={decode_samples}",
        decomp.len(), out.len(),
    ));
    (out, i)
}

/// The offsets where a string record could start. The `u32` count at `+4`
/// is at most 400, so byte `+5` is 0 or 1 and bytes `+6` and `+7` are zero;
/// the first code unit at `+8` is printable ASCII, so byte `+8` is not zero
/// and byte `+9` is.
///
/// Sixty-four offsets are tested at once, and the block's result is kept
/// while the scan walks through it: masks of the bytes that are zero, and
/// that are 0 or 1, from the block's first offset + 5 are built eight bytes
/// at a time, and an offset qualifies when its five bits agree. The offsets
/// it skips are exactly those the byte-by-byte test would reject, so the
/// records found do not change.
#[derive(Default)]
struct RecordCandidates {
    /// First offset of the cached block, when one is cached.
    start: Option<usize>,
    /// Bit `k` set when offset `start + k` qualifies.
    hits: u64,
}

impl RecordCandidates {
    /// The first qualifying offset at or after `from`.
    fn next(&mut self, buf: &[u8], from: usize) -> Option<usize> {
        const LOW7: u64 = 0x7f7f_7f7f_7f7f_7f7f;
        // One bit per byte of `word`, set where the byte is zero.
        let zero_bits = |word: u64| -> u64 {
            let high = !((word & LOW7).wrapping_add(LOW7) | word | LOW7);
            (high >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56
        };
        let mut at = from;
        loop {
            if let Some(start) = self
                .start
                .filter(|start| (*start..*start + 64).contains(&at))
            {
                let left = self.hits >> (at - start);
                if left != 0 {
                    return Some(at + left.trailing_zeros() as usize);
                }
                at = start + 64;
                continue;
            }
            // 64 offsets need 68 bytes from `at + 5`, read as 72.
            if at + 5 + 72 > buf.len() {
                break;
            }
            // COPIED FROM rvt-rs e56245f RecordCandidates: the same masks,
            // kept in wasm's native i64 rather than emulated u128 shifts.
            // Only the zero mask needs four bits beyond this 64-offset block.
            let (mut zeros, mut small) = (0u64, 0u64);
            for word in 0..8 {
                let first = at + 5 + 8 * word;
                let bytes: [u8; 8] = buf[first..first + 8].try_into().expect("8 bytes");
                let value = u64::from_le_bytes(bytes);
                zeros |= zero_bits(value) << (8 * word);
                small |= zero_bits(value & !0x0101_0101_0101_0101) << (8 * word);
            }
            let tail = zero_bits(u64::from_le_bytes(
                buf[at + 69..at + 77].try_into().expect("8 bytes"),
            ));
            self.start = Some(at);
            // Bit j is byte at + 5 + j: +5 small, +6 +7 zero, +8 not, +9 zero.
            self.hits = small
                & ((zeros >> 1) | (tail << 63))
                & ((zeros >> 2) | (tail << 62))
                & !((zeros >> 3) | (tail << 61))
                & ((zeros >> 4) | (tail << 60));
        }
        // The last few offsets, one at a time.
        while at + 9 < buf.len() {
            if buf[at + 5] <= 1
                && buf[at + 6] == 0
                && buf[at + 7] == 0
                && buf[at + 8] != 0
                && buf[at + 9] == 0
            {
                return Some(at);
            }
            at += 1;
        }
        None
    }
}

/// Whether `body` is a non-empty UTF-16LE run of printable ASCII.
///
/// This is the byte-level statement of the strict record test: every
/// char must be `is_ascii_graphic`, space, tab or newline, and no char
/// may be NUL. Only ASCII scalar values encode as `[byte, 0x00]` in
/// UTF-16LE, and every other sequence — non-ASCII, an astral pair, a
/// lone surrogate that decodes to U+FFFD — yields a char outside that
/// set, so the two tests accept exactly the same bodies.
///
/// (Strictness matters: the pre-#211 90 %/integer-division check
/// false-positived on length-1 records where `9 / 10 == 0`, letting
/// `\xFF\xFF` plus a single control character through and consuming the
/// cursor past real adjacent records like `Elevation 0` or `A100`.)
fn is_printable_ascii_utf16le(body: &[u8]) -> bool {
    !body.is_empty()
        && body.chunks_exact(2).all(|unit| {
            unit[1] == 0
                && (unit[0].is_ascii_graphic()
                    || unit[0] == b' '
                    || unit[0] == b'\t'
                    || unit[0] == b'\n')
        })
}

/// Pull all string records from a Revit file's `Global/Latest` stream.
pub fn string_records_from_file(rf: &mut crate::RevitFile) -> Result<Vec<StringRecord>> {
    let bytes = rf.read_stream(GLOBAL_LATEST)?;
    let (_, decomp) = compression::inflate_stream_auto(GLOBAL_LATEST, &bytes)?;
    Ok(extract_string_records(&decomp))
}

/// Pull string records from the version-specific `Partitions/NN` stream.
/// That stream contains 5-10 concatenated gzip chunks; we decompress all of
/// them and search across the concatenation. Partitions/NN is where the
/// bulk Revit content lives — category names, OmniClass/Uniformat codes,
/// Autodesk parameter-group + spec identifiers, localized format strings,
/// timestamps, asset-library references, etc.
pub fn string_records_from_partitions(rf: &mut crate::RevitFile) -> Result<Vec<StringRecord>> {
    Ok(rf.partition_string_records()?.as_ref().clone())
}

/// Uncached extraction behind [`crate::reader::RevitFile::partition_string_records`].
pub(crate) fn extract_partition_string_records(
    rf: &mut crate::RevitFile,
) -> Result<Vec<StringRecord>> {
    crate::walker::export_timing::mark("partition/string-records/source/start");
    let partition_name = rf
        .partition_stream_name()
        .ok_or_else(|| crate::Error::StreamNotFound("no Partitions/NN stream".into()))?;
    crate::walker::export_timing::mark("partition/string-records/source/end");
    let inflated = rf.inflated_partition_for_strings(&partition_name)?;
    crate::walker::export_timing::mark("partition/string-records/scan/start");
    let records = extract_segmented_string_records(inflated.chunks());
    crate::walker::export_timing::mark(&format!("partition/string-records/scan/end bytes={} records={}",
        inflated.bytes().len() + 16 * inflated.chunk_count().saturating_sub(1), records.len()));
    Ok(records)
}

fn extract_segmented_string_records<'a>(chunks: impl Iterator<Item = &'a [u8]>) -> Vec<StringRecord> {
    let mut out = Vec::new();
    let mut base = 0;
    for (index, chunk) in chunks.enumerate() {
        let mut start = 0;
        if index > 0 {
            base += 16;
            // COPIED FROM rvt-rs e56245f's joined scan: a count or printable
            // body cannot cross the FF separator, but up to four tag bytes
            // may lie in its tail. Stage only those starts and their largest
            // possible record (8 + 2 * 400 bytes), never the whole partition.
            let mut seam = [0xff; 4 + 8 + 2 * 400];
            let length = chunk.len().min(seam.len() - 4);
            seam[4..4 + length].copy_from_slice(&chunk[..length]);
            let (records, cursor) = extract_string_records_range(&seam[..4 + length], 0, 4);
            out.extend(records.into_iter().map(|mut record| {
                record.offset += base - 4;
                record
            }));
            start = cursor.saturating_sub(4);
        }
        let (records, _) = extract_string_records_range(chunk, start, chunk.len());
        out.extend(records.into_iter().map(|mut record| {
            record.offset += base;
            record
        }));
        base += chunk.len();
    }
    out
}

#[cfg(test)]
mod string_records_t10_tests {
    use super::*;

    fn reference(buf: &[u8]) -> Vec<(usize, u32, String)> {
        let mut out = Vec::new();
        let mut at = 0;
        while at + 8 < buf.len() {
            let tag = u32::from_le_bytes(buf[at..at + 4].try_into().unwrap());
            let count = u32::from_le_bytes(buf[at + 4..at + 8].try_into().unwrap()) as usize;
            if (1..=400).contains(&count) && at + 8 + 2 * count <= buf.len() {
                let body = &buf[at + 8..at + 8 + 2 * count];
                if is_printable_ascii_utf16le(body) {
                    let (text, _, _) = UTF_16LE.decode(body);
                    out.push((at, tag, text.trim_end_matches(&['\0', '/', ' ', '\t'] as &[_]).to_string()));
                    at += 8 + 2 * count;
                    continue;
                }
            }
            at += 1;
        }
        out
    }

    fn assert_equivalent(buf: &[u8]) {
        let actual: Vec<_> = extract_string_records(buf).into_iter()
            .map(|record| (record.offset, record.tag, record.value)).collect();
        assert_eq!(actual, reference(buf));
        // Also check offsets rejected by the body test, every block edge,
        // and arbitrary forward cursor jumps after an accepted record.
        let mut candidates = RecordCandidates::default();
        for from in 0..buf.len() {
            let expected = (from..buf.len().saturating_sub(9)).find(|&at| {
                buf[at + 5] <= 1 && buf[at + 6] == 0 && buf[at + 7] == 0
                    && buf[at + 8] != 0 && buf[at + 9] == 0
            });
            assert_eq!(candidates.next(buf, from), expected, "from={from}");
        }
    }

    fn record(buf: &mut Vec<u8>, count: u32, unit: u16) {
        buf.extend(7u32.to_le_bytes());
        buf.extend(count.to_le_bytes());
        for _ in 0..count { buf.extend(unit.to_le_bytes()); }
    }

    #[test]
    fn segmented_chunks_equal_joined_records_and_offsets() {
        for padding in 0..80 {
            let mut first = vec![0xff; padding];
            record(&mut first, 2, 65);
            // This record would span the chunks without the FF separator.
            record(&mut first, 3, 66);
            let second = first.split_off(first.len() - 2);
            for tag_prefix in 0..=4 {
                let mut next = second.clone();
                next.extend([0xff; 80]);
                record(&mut next, 2, 90);
                // Count/body at chunk start can form a record whose tag is
                // partly or wholly in the separator. Preserve that record.
                let mut boundary = Vec::new();
                record(&mut boundary, 2, 67);
                boundary.drain(..tag_prefix);
                boundary.extend(&next);
                let mut joined = first.clone();
                joined.extend([0xff; 16]);
                joined.extend(&boundary);
                let tuples = |records: Vec<StringRecord>| records.into_iter()
                    .map(|r| (r.offset, r.tag, r.value)).collect::<Vec<_>>();
                let expected = tuples(extract_string_records(&joined));
                assert!(expected.iter().any(|(_, _, value)| value == "AA"));
                assert!(expected.iter().any(|(_, _, value)| value == "ZZ"));
                assert!(!expected.iter().any(|(_, _, value)| value == "BBB"));
                assert_eq!(tuples(extract_segmented_string_records([first.as_slice(), boundary.as_slice()].into_iter())),
                    expected, "padding={padding} tag_prefix={tag_prefix}");
            }
        }
        // Empty chunks still contribute separators, including leading ones.
        let mut record_bytes = Vec::new();
        record(&mut record_bytes, 400, 68);
        let mut joined = vec![0xff; 32];
        joined.extend(&record_bytes[4..]);
        let actual = extract_segmented_string_records([&[][..], &[][..], &record_bytes[4..]].into_iter());
        assert_eq!(serde_json::to_string(&actual).unwrap(),
            serde_json::to_string(&extract_string_records(&joined)).unwrap());
    }

    #[test]
    fn block_edges_lengths_trimming_and_invalid_utf16_equal_byte_scan() {
        for padding in 0..80 {
            let mut buf = vec![0xff; padding];
            for (count, unit) in [(1, 65), (255, 32), (256, 9), (400, 47),
                (401, 66), (1, 0), (1, 0xd800), (1, 0xff), (1, 10)] {
                record(&mut buf, count, unit);
            }
            buf.extend([0xff; 16]);
            record(&mut buf, 2, 90);
            // Full byte-scan parity includes adjacent records and EOF bodies.
            let actual: Vec<_> = extract_string_records(&buf).into_iter()
                .map(|record| (record.offset, record.tag, record.value)).collect();
            assert_eq!(actual, reference(&buf), "padding={padding}");
        }
    }

    #[test]
    fn candidate_masks_equal_predicate_for_dense_sparse_and_short_buffers() {
        let mut state = 0x1234_5678u32;
        for length in 0..256 {
            let mut buf = Vec::new();
            for _ in 0..length {
                state ^= state << 13; state ^= state >> 17; state ^= state << 5;
                buf.push(match state & 7 { 0..=3 => 0, 4 => 1, _ => (state >> 8) as u8 });
            }
            assert_equivalent(&buf);
            assert_equivalent(&vec![0; length]);
            assert_equivalent(&vec![0xff; length]);
        }
    }
}
