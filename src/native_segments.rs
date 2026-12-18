//! Forward-only physical partition markers and continuation groups.
//! Class tags come from the structural registry, never gzip/name searching.
use crate::{compression::InflatedStream, schema_registry::Registry};
use anyhow::{Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{borrow::Cow, io::Read};

#[derive(Debug, Clone, Serialize)]
pub struct GroupSource {
    pub content_key: Option<[u8; 16]>,
    /// The element count the keyed `ContentMarker` before the group states
    /// (`m_nElementCount`); `None` outside a keyed block.
    pub content_element_count: Option<u32>,
    pub channel: u64,
    pub first_marker_offset: usize,
    pub segment_count: usize,
    pub declared_objects: u64,
    pub declared_body_bytes: u64,
}
#[derive(Debug, Default, Clone, Serialize)]
pub struct Statistics {
    pub segments: usize,
    pub groups: usize,
    pub content_sections: usize,
    pub inflated_bytes: u64,
    pub skipped_compressed_bytes: u64,
    pub skipped_declared_body_bytes: u64,
    pub trailing_padding_bytes: usize,
    pub opaque_terminal_bytes: usize,
    pub opaque_terminal_sha256: String,
}
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow::anyhow!("partition marker overflow"))?;
        let b = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| anyhow::anyhow!("truncated partition marker at {}", self.pos))?;
        self.pos = end;
        Ok(b)
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
}
/// The member of `inflated` at `offset` where it is the whole gzip member
/// `compressed`, as the decoder in [`walk_inflated`] would read it: a header
/// with no optional fields, the DEFLATE stream, then a CRC and ISIZE that
/// match the member, ending at the segment's end, within the group budget.
fn whole_member<'a>(
    inflated: &'a InflatedStream,
    offset: usize,
    compressed: &[u8],
    max_group_bytes: usize,
) -> Option<&'a [u8]> {
    let (member, consumed) = inflated.member_at(offset)?;
    let trailer = compressed.get(consumed..)?;
    if compressed.get(3) != Some(&0) || trailer.len() != 8 || member.len() > max_group_bytes {
        return None;
    }
    let mut crc = flate2::Crc::new();
    crc.update(member);
    (trailer[..4] == crc.sum().to_le_bytes() && trailer[4..] == (member.len() as u32).to_le_bytes())
        .then_some(member)
}
/// Walk a checksum-prepared partition. Each callback receives a complete
/// continuation group, not a claimed live element. Maximum reassembled group
/// size is an explicit caller budget. Gzip CRC, ISIZE, boundary, checkback and
/// continuation flags are checked before a group is exposed.
pub fn walk(
    prepared: &[u8],
    registry: &Registry,
    max_group_bytes: usize,
    callback: impl FnMut(&GroupSource, &[u8]) -> Result<()>,
) -> Result<Statistics> {
    walk_inflated(prepared, None, registry, max_group_bytes, callback)
}
/// [`walk`], taking each segment's inflated bytes from `inflated`, the same
/// stream's members inflated once for every reader of the file
/// ([`crate::RevitFile::inflated_partition`]), where it holds them, rather
/// than inflating them again (B82). A member is taken only where it is the
/// whole segment, with a CRC and ISIZE that match it; any other segment is
/// inflated and checked as [`walk`] does.
pub fn walk_inflated(
    prepared: &[u8],
    inflated: Option<&InflatedStream>,
    registry: &Registry,
    max_group_bytes: usize,
    callback: impl FnMut(&GroupSource, &[u8]) -> Result<()>,
) -> Result<Statistics> {
    walk_inflated_filtered(prepared, inflated, registry, max_group_bytes, |_, _| true, callback)
}
/// COPIED FROM rvt-rs e56245f src/native_segments.rs: physical walker.
/// The predicate runs once per group, before any payload inflate or CRC.
/// Excluded groups still validate framing, continuation and checkbacks, but
/// do not validate gzip payloads or consume the reassembled-byte budget.
/// Statistics count all physical groups/segments; inflated_bytes counts only
/// selected payloads. Only selected complete groups reach the callback.
pub fn walk_inflated_filtered(
    prepared: &[u8],
    inflated: Option<&InflatedStream>,
    registry: &Registry,
    max_group_bytes: usize,
    mut include: impl FnMut(u64, Option<&[u8; 16]>) -> bool,
    mut callback: impl FnMut(&GroupSource, &[u8]) -> Result<()>,
) -> Result<Statistics> {
    ensure!(max_group_bytes > 0, "zero partition group budget");
    let tag = |name: &str| {
        registry
            .named(name)
            .map(|c| c.tag)
            .ok_or_else(|| anyhow::anyhow!("partition schema class absent: {name}"))
    };
    let content_tag = tag("ContentMarker")?;
    let content_key_tag = tag("ContentKey")?;
    let segment_tag = tag("SegmentMarker")?;
    let checkback_tag = tag("SegmentCheckback")?;
    // The 2016 and 2017 schemas have no `SignatureMarker` class and their
    // partitions write none (#421); it is required only where it is met.
    let signature_tag = registry.named("SignatureMarker").map(|c| c.tag);
    let mut r = Reader {
        bytes: prepared,
        pos: 0,
    };
    r.take(8)?;
    let mut stats = Statistics::default();
    let mut content_key = None;
    let mut content_element_count = None;
    let mut last_size = None;
    let mut active: Option<(GroupSource, Cow<[u8]>, bool)> = None;
    loop {
        let offset = r.pos;
        let next = r.u16()?;
        if next == content_tag {
            ensure!(
                active.is_none(),
                "content boundary interrupts continued segment"
            );
            let token = r.u32()?;
            let count = if token == 0 {
                content_key = None;
                content_element_count = None;
                r.u32()?
            } else {
                ensure!(
                    token == u32::MAX && r.u16()? == content_key_tag,
                    "unsupported content key pointer"
                );
                let count = r.u32()?;
                content_key = Some(r.take(16)?.try_into()?);
                content_element_count = Some(count);
                count
            };
            if token == 0 && count == u32::MAX {
                let tail = &prepared[r.pos..];
                ensure!(
                    tail.len() <= crate::compression::REVIT_STORED_PAGE_BYTES,
                    "partition opaque terminal exceeds one storage page"
                );
                stats.trailing_padding_bytes = tail.iter().take_while(|&&v| v == 0).count();
                stats.opaque_terminal_bytes = tail.len();
                stats.opaque_terminal_sha256 = Sha256::digest(tail)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>();
                return Ok(stats);
            }
            stats.content_sections += 1;
        } else if next == segment_tag {
            let flags = r.u32()?;
            let count = r.u32()?;
            let size = r.u32()?;
            let raw = r.u32()?;
            if size == 0 {
                ensure!(
                    flags == 0 && count == 0 && raw == 0 && active.is_none(),
                    "invalid empty segment marker"
                );
                continue;
            }
            // `m_continuationBits` is `(n << 2) | flags`: flag 1 continues the
            // previous segment, flag 2 continues into the next. `n` is 1 on
            // every segment from Revit 2018 on and 100 or more before, rising
            // through a stream (#421); it is not read beyond being set.
            ensure!(
                flags >> 2 != 0 && size >= 18,
                "unsupported segment flags/size at {offset}"
            );
            let channel = r.u64()?;
            let compressed_at = r.pos;
            let compressed = r.take(size as usize - 8)?;
            let selected = active.as_ref().map_or_else(
                || include(channel, content_key.as_ref()),
                |(_, _, selected)| *selected,
            );
            let bytes = if !selected {
                stats.skipped_compressed_bytes += compressed.len() as u64;
                stats.skipped_declared_body_bytes += u64::from(raw);
                Cow::Borrowed(&[][..])
            } else { match inflated
                .and_then(|stream| whole_member(stream, compressed_at, compressed, max_group_bytes))
            {
                Some(member) => Cow::Borrowed(member),
                None => {
                    let mut decoder = flate2::bufread::GzDecoder::new(compressed);
                    let mut bytes = Vec::new();
                    (&mut decoder)
                        .take(max_group_bytes as u64 + 1)
                        .read_to_end(&mut bytes)?;
                    ensure!(
                        bytes.len() <= max_group_bytes,
                        "inflated segment group budget exceeded"
                    );
                    ensure!(
                        decoder.get_ref().is_empty(),
                        "gzip does not consume exact declared segment boundary"
                    );
                    Cow::Owned(bytes)
                }
            }};
            stats.segments += 1;
            stats.inflated_bytes += bytes.len() as u64;
            last_size = Some(size);
            let from_previous = flags & 1 != 0;
            let to_next = flags & 2 != 0;
            ensure!(
                from_previous == active.is_some(),
                "segment continuation state mismatch at {offset}"
            );
            if let Some((source, data, _)) = &mut active {
                ensure!(
                    source.channel == channel && source.content_key == content_key,
                    "continuation channel/content mismatch"
                );
                ensure!(
                    data.len()
                        .checked_add(bytes.len())
                        .is_some_and(|n| n <= max_group_bytes),
                    "reassembled group budget exceeded"
                );
                if selected {
                    data.to_mut().extend_from_slice(&bytes);
                }
                source.segment_count += 1;
                source.declared_objects += u64::from(count);
                source.declared_body_bytes += u64::from(raw);
            } else {
                active = Some((
                    GroupSource {
                        content_key,
                        content_element_count,
                        channel,
                        first_marker_offset: offset,
                        segment_count: 1,
                        declared_objects: u64::from(count),
                        declared_body_bytes: u64::from(raw),
                    },
                    bytes,
                    selected,
                ));
            }
            if !to_next {
                let (source, bytes, selected) = active.take().unwrap();
                if selected {
                    callback(&source, &bytes)?;
                }
                stats.groups += 1;
            }
        } else if next == checkback_tag {
            ensure!(
                last_size == Some(r.u32()?),
                "segment checkback mismatch at {offset}"
            );
            last_size = None;
        } else if Some(next) == signature_tag {
            ensure!(active.is_none(), "signature interrupts continued segment");
            let count = r.u32()? as usize;
            ensure!(count <= 1_000_000, "partition signature budget exceeded");
            r.take(count)?;
            let units = r.u32()? as usize;
            ensure!(
                units <= 1_000_000,
                "partition signature string budget exceeded"
            );
            let text = r
                .take(units * 2)?
                .chunks_exact(2)
                .map(|s| u16::from_le_bytes([s[0], s[1]]))
                .collect::<Vec<_>>();
            String::from_utf16(&text)?;
        } else {
            anyhow::bail!("unsupported partition marker {next} at {offset}");
        }
    }
}

#[cfg(test)]
mod channel_filter_tests {
    use super::*;
    use crate::schema_registry::{Class, Reference};
    use std::io::Write;

    fn registry() -> Registry {
        Registry {
            source_sha256: String::new(), consumed_bytes: 0,
            reference_count: 0, terminator_offset: 0,
            classes: ["ContentMarker", "ContentKey", "SegmentMarker", "SegmentCheckback"]
                .iter().enumerate().map(|(i, name)| Class {
                    tag: 12 + i as u16, name: (*name).into(), offset: 0,
                    parent_reference: Reference { offset: 0, tag: 0, introduces_definition: false },
                    version_like_word: 0, fields: Vec::new(), opaque_16byte_entry_count: 0,
                    opaque_entries_offset: 0, opaque_entries_sha256: String::new(), end: 0,
                }).collect(),
        }
    }
    fn segment(out: &mut Vec<u8>, channel: u64, flags: u32, payload: &[u8], checkback_delta: u32) {
        let size = 8 + payload.len() as u32;
        out.extend(14u16.to_le_bytes());
        for word in [flags, 1, size, 0] { out.extend(word.to_le_bytes()); }
        out.extend(channel.to_le_bytes());
        out.extend(payload);
        out.extend(15u16.to_le_bytes());
        out.extend((size + checkback_delta).to_le_bytes());
    }
    fn terminal(out: &mut Vec<u8>) {
        out.extend(12u16.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(u32::MAX.to_le_bytes());
    }
    fn gzip(bytes: &[u8]) -> Vec<u8> {
        let mut writer = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        writer.write_all(bytes).unwrap();
        writer.finish().unwrap()
    }
    #[test]
    fn selected_continuations_equal_unfiltered_and_excluded_payload_is_not_inflated() {
        let registry = registry();
        let mut bytes = vec![0; 8];
        segment(&mut bytes, 7, 6, &gzip(b"first"), 0);
        segment(&mut bytes, 7, 5, &gzip(b"second"), 0);
        segment(&mut bytes, 8, 4, &gzip(b"unwanted"), 0);
        terminal(&mut bytes);
        let mut expected = Vec::new();
        walk(&bytes, &registry, 64, |source, data| {
            if source.channel == 7 { expected.push((source.segment_count, data.to_vec())); }
            Ok(())
        }).unwrap();
        let mut actual = Vec::new();
        let stats = walk_inflated_filtered(&bytes, None, &registry, 64,
            |channel, key| channel == 7 && key.is_none(),
            |source, data| { actual.push((source.segment_count, data.to_vec())); Ok(()) }
        ).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual, vec![(2, b"firstsecond".to_vec())]);
        assert_eq!((stats.segments, stats.groups, stats.inflated_bytes), (3, 2, 11));
        let mut corrupt = vec![0; 8];
        segment(&mut corrupt, 8, 6, &[0xff; 10], 0);
        segment(&mut corrupt, 8, 5, &[0xff; 10], 0);
        terminal(&mut corrupt);
        assert!(walk(&corrupt, &registry, 64, |_, _| Ok(())).is_err());
        let stats = walk_inflated_filtered(&corrupt, None, &registry, 64,
            |_, _| false, |_, _| panic!("excluded callback")
        ).unwrap();
        assert_eq!((stats.segments, stats.groups, stats.inflated_bytes), (2, 1, 0));
    }
    #[test]
    fn excluded_groups_still_check_continuation_channel_and_checkback() {
        for (flags, channel, delta) in [(4, 8, 0), (5, 9, 0), (5, 8, 1)] {
            let mut bytes = vec![0; 8];
            segment(&mut bytes, 8, 6, &[0xff; 10], 0);
            segment(&mut bytes, channel, flags, &[0xff; 10], delta);
            terminal(&mut bytes);
            assert!(walk_inflated_filtered(&bytes, None, &registry(), 64,
                |_, _| false, |_, _| panic!("excluded callback")
            ).is_err());
        }
    }
    #[test]
    fn content_filter_skips_keyed_group_and_selected_crc_and_budget_remain_checked() {
        let mut bytes = vec![0; 8];
        bytes.extend(12u16.to_le_bytes()); bytes.extend(u32::MAX.to_le_bytes());
        bytes.extend(13u16.to_le_bytes()); bytes.extend(1u32.to_le_bytes());
        bytes.extend([42; 16]);
        segment(&mut bytes, 7, 4, &[0xff; 10], 0);
        terminal(&mut bytes);
        let mut calls = 0;
        walk_inflated_filtered(&bytes, None, &registry(), 64,
            |channel, key| { calls += 1; assert_eq!(channel, 7); assert_eq!(key, Some(&[42; 16])); false },
            |_, _| panic!("excluded callback")
        ).unwrap();
        assert_eq!(calls, 1);
        let mut bad_crc = gzip(b"selected");
        let n = bad_crc.len(); bad_crc[n - 8] ^= 1;
        for (payload, budget) in [(bad_crc, 64), (gzip(b"selected"), 4)] {
            let mut bytes = vec![0; 8];
            segment(&mut bytes, 7, 4, &payload, 0); terminal(&mut bytes);
            assert!(walk_inflated_filtered(&bytes, None, &registry(), budget,
                |_, _| true, |_, _| Ok(())
            ).is_err());
        }
    }
}
