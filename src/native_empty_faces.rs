//! Strict classifier for the observed empty-trim saved-graphics records.
//!
//! Saved channel-103 cutout evidence contains Plane-backed `Face` records
//! with no trim loop.  They are retained by the graphics reader as an
//! unbounded-face diagnostic today.  This module only identifies the exact
//! observed record shape; it does not discard the face or assign general
//! meaning to its flags.  A match is not a general free-plane classification:
//! callers must retain the raw graph record and its provenance.

use crate::native_metadata::identifier;
use crate::native_parameters::ObjectGraph;
use crate::native_saved_mesh::PointerIndex;
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

const OBSERVED_GINFO_FLAGS: u64 = 0x8204;
const OBSERVED_FACE_FLAGS_V9: u64 = 6;

/// Return true only for the observed channel-103 empty-trim Plane face.
///
/// The predicate is deliberately conservative and returns false for every
/// malformed, incomplete, differently flagged, looped, filled, or
/// actively/linked-edge-referenced face.  The caller must preserve the raw face and graph
/// provenance even when this returns true.
pub fn is_observed_empty_trim_face(graph: &ObjectGraph, face_index: usize) -> bool {
    let index = PointerIndex::new(graph);
    let references = FaceReferences::new(graph, &index);
    is_empty_trim_face(graph, &index, &references, face_index)
}

pub(crate) fn is_empty_trim_face(
    graph: &ObjectGraph,
    index: &PointerIndex<'_>,
    references: &Result<FaceReferences>,
    face_index: usize,
) -> bool {
    let Some(face) = graph.objects.get(face_index) else {
        return false;
    };
    if face.class_name != "Face" {
        return false;
    }
    let Some(fields) = face.fields.as_object() else {
        return false;
    };
    if fields
        .get("m_GInfo")
        .and_then(Value::as_object)
        .and_then(|v| v.get("m_flags"))
        .and_then(Value::as_u64)
        != Some(OBSERVED_GINFO_FLAGS)
    {
        return false;
    }
    if fields.get("m_faceFlags_v9").and_then(Value::as_u64) != Some(OBSERVED_FACE_FLAGS_V9)
        || fields
            .get("m_faceRegions")
            .and_then(Value::as_array)
            .map(Vec::len)
            != Some(0)
        || !is_minus_one_id(fields.get("m_renderStyleId"))
        || !is_null_pointer(fields.get("m_pFirstLoop"))
        || !is_null_pointer(fields.get("m_pGFilling"))
        || !is_null_pointer(fields.get("m_oBackgroundFilling"))
    {
        return false;
    }
    if !references.as_ref().is_ok_and(|r| r.only_retired_edges(graph, face_index)) {
        return false;
    }
    let Some(surface_value) = fields.get("m_pSurf") else {
        return false;
    };
    let Ok(Some(surface_index)) = index.resolve(face_index, surface_value) else {
        return false;
    };
    let Some(surface) = graph.objects.get(surface_index) else {
        return false;
    };
    surface.class_name == "Plane" && ordered_finite_envelope(&surface.fields)
}

fn is_null_pointer(value: Option<&Value>) -> bool {
    value
        .and_then(Value::as_object)
        .and_then(|v| v.get("pointer_token"))
        .and_then(Value::as_u64)
        == Some(0)
}

fn is_minus_one_id(value: Option<&Value>) -> bool {
    value.is_some_and(|v| identifier(v).ok() == Some(-1))
}

/// Which Edge objects name each Face, and which Edges a trim chain still links. Built once per graph: asking the whole
/// graph again for every face took minutes on a Toposolid (1 837 empty faces, 17 564 edges).
pub(crate) struct FaceReferences {
    edges_of_face: BTreeMap<usize, Vec<usize>>,
    linked_edges: Result<BTreeSet<usize>>,
}

impl FaceReferences {
    /// An Edge whose face pair cannot be read makes every answer unknown.
    pub(crate) fn new(graph: &ObjectGraph, index: &PointerIndex<'_>) -> Result<Self> {
        let mut edges_of_face: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (source, object) in graph.objects.iter().enumerate() {
            let Some(values) = object.fields.get("m_pFace").filter(|_| object.class_name == "Edge") else {
                continue;
            };
            let values = values.as_array().context("Edge.m_pFace is not an array")?;
            ensure!(values.len() == 2, "Edge.m_pFace must contain two face pointers");
            for value in values {
                if let Some(face) = index.resolve(source, value)? {
                    edges_of_face.entry(face).or_default().push(source);
                }
            }
        }
        Ok(Self { edges_of_face, linked_edges: linked_edges(graph, index) })
    }

    /// The observed records are retired Edge objects: both adjacency arrays exist, have two sides, and contain only null
    /// pointers, and no Edge or EdgeLoop reaches them. Any linked adjacency makes the face active (or malformed), so
    /// fail closed.
    fn only_retired_edges(&self, graph: &ObjectGraph, face: usize) -> bool {
        self.edges_of_face.get(&face).into_iter().flatten().all(|&edge| {
            let unlinked = ["m_next", "m_prev"].iter().all(|field| {
                graph.objects[edge].fields.get(field).and_then(Value::as_array).is_some_and(|entries| {
                    entries.len() == 2 && entries.iter().all(|entry| is_null_pointer(Some(entry)))
                })
            });
            unlinked && self.linked_edges.as_ref().is_ok_and(|linked| !linked.contains(&edge))
        })
    }
}

fn linked_edges(graph: &ObjectGraph, index: &PointerIndex<'_>) -> Result<BTreeSet<usize>> {
    let mut linked = BTreeSet::new();
    for (source, object) in graph.objects.iter().enumerate() {
        if !matches!(object.class_name.as_str(), "Edge" | "EdgeLoop" | "EdgeLoopWithChainEnvelopes") {
            continue;
        }
        for adjacency in ["m_next", "m_prev"].iter().filter_map(|field| object.fields.get(field)) {
            let entries = adjacency.as_array().map_or(std::slice::from_ref(adjacency), Vec::as_slice);
            for entry in entries {
                linked.extend(index.resolve(source, entry)?);
            }
        }
    }
    Ok(linked)
}

fn ordered_finite_envelope(fields: &Value) -> bool {
    let Some(corners) = fields
        .get("m_Envelope")
        .and_then(Value::as_object)
        .and_then(|v| v.get("m_corners"))
        .and_then(Value::as_array)
    else {
        return false;
    };
    if corners.len() != 2 {
        return false;
    }
    let Some(first) = corners[0].as_array() else {
        return false;
    };
    let Some(second) = corners[1].as_array() else {
        return false;
    };
    if first.len() != 2 || second.len() != 2 {
        return false;
    }
    let Some(a) = first.iter().map(Value::as_f64).collect::<Option<Vec<_>>>() else {
        return false;
    };
    let Some(b) = second.iter().map(Value::as_f64).collect::<Option<Vec<_>>>() else {
        return false;
    };
    a.iter().chain(b.iter()).all(|value| value.is_finite()) && b[0] > a[0] && b[1] > a[1]
}
