//! Tessellation of bounded saved planar and cylindrical BRep faces. No application or vendor runtime.
use crate::native_parameters::ObjectGraph;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceMesh {
    pub face_index: usize,
    pub face_tag: i64,
    pub render_style_id: i64,
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub normal: [f64; 3],
    #[serde(default)]
    pub normals: Vec<[f64; 3]>,
    #[serde(default)]
    pub analytic_surface: Option<AnalyticCylinder>,
    #[serde(default)]
    pub trim_uv: Vec<[f64; 2]>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyticCylinder {
    pub center: [f64; 3],
    pub radius: f64,
    pub x_vec: [f64; 3],
    pub y_vec: [f64; 3],
    pub z_vec: [f64; 3],
    pub orient_flag: bool,
    pub u_range: [f64; 2],
    pub v_range: [f64; 2],
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CylinderTessellationProfile {
    pub chord_error: f64,
    pub max_v_edge: f64,
}
impl Default for CylinderTessellationProfile {
    fn default() -> Self {
        Self {
            chord_error: 0.001,
            max_v_edge: 1.0,
        }
    }
}
pub(crate) struct PointerIndex<'a> {
    graph: &'a ObjectGraph,
    edges: BTreeMap<(usize, usize), Vec<usize>>,
    tokens: BTreeMap<u64, Vec<usize>>,
}
impl<'a> PointerIndex<'a> {
    pub(crate) fn new(graph: &'a ObjectGraph) -> Self {
        let mut edges: BTreeMap<_, Vec<_>> = BTreeMap::new();
        let mut tokens: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for (i, e) in graph.edges.iter().enumerate() {
            edges
                .entry((e.source_object_index, e.pointer_offset))
                .or_default()
                .push(i);
        }
        for (i, o) in graph.objects.iter().enumerate() {
            tokens.entry(o.token as u64).or_default().push(i);
        }
        Self {
            graph,
            edges,
            tokens,
        }
    }
    pub(crate) fn resolve(&self, source: usize, v: &Value) -> Result<Option<usize>> {
        let g = self.graph;
        let t = v["pointer_token"]
            .as_u64()
            .context("missing pointer token")?;
        if t == 0 {
            return Ok(None);
        }
        let off = v["offset"].as_u64().context("pointer offset")? as usize;
        let edges = self
            .edges
            .get(&(source, off))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if edges.len() == 1 {
            let e = &g.edges[edges[0]];
            let target = g
                .objects
                .get(e.target_object_index)
                .context("pointer target out of bounds")?;
            ensure!(
                e.pointer_token as u64 == t && target.class_tag == e.target_class_tag,
                "pointer edge metadata mismatch"
            );
            if let Some(tag) = v["class_tag"].as_u64() {
                ensure!(
                    tag == target.class_tag as u64,
                    "pointer target class mismatch"
                )
            }
            return Ok(Some(e.target_object_index));
        }
        ensure!(edges.is_empty(), "ambiguous pointer edge");
        ensure!(t != u32::MAX as u64, "unresolved anonymous pointer");
        let objs = self.tokens.get(&t).map(Vec::as_slice).unwrap_or(&[]);
        ensure!(objs.len() == 1, "unresolved or ambiguous token {t}");
        Ok(Some(objs[0]))
    }
}
pub fn pointer(g: &ObjectGraph, source: usize, v: &Value) -> Result<Option<usize>> {
    let t = v["pointer_token"]
        .as_u64()
        .context("missing pointer token")?;
    if t == 0 {
        return Ok(None);
    }
    let off = v["offset"].as_u64().context("pointer offset")? as usize;
    let edges: Vec<_> = g
        .edges
        .iter()
        .filter(|e| e.source_object_index == source && e.pointer_offset == off)
        .collect();
    if edges.len() == 1 {
        let e = edges[0];
        let target = g
            .objects
            .get(e.target_object_index)
            .context("pointer target out of bounds")?;
        ensure!(
            e.pointer_token as u64 == t && target.class_tag == e.target_class_tag,
            "pointer edge metadata mismatch"
        );
        if let Some(tag) = v["class_tag"].as_u64() {
            ensure!(
                tag == target.class_tag as u64,
                "pointer target class mismatch"
            )
        }
        return Ok(Some(e.target_object_index));
    }
    ensure!(edges.is_empty(), "ambiguous pointer edge");
    ensure!(t != u32::MAX as u64, "unresolved anonymous pointer");
    let objs: Vec<_> = g
        .objects
        .iter()
        .enumerate()
        .filter(|(_, o)| o.token as u64 == t)
        .collect();
    ensure!(objs.len() == 1, "unresolved or ambiguous token {t}");
    Ok(Some(objs[0].0))
}
fn point<const N: usize>(v: &Value) -> Result<[f64; N]> {
    let a = v.as_array().context("point array")?;
    ensure!(a.len() == N, "point dimension");
    let mut p = [0.; N];
    for (i, x) in a.iter().enumerate() {
        p[i] = x.as_f64().context("point number")?;
        ensure!(p[i].is_finite(), "nonfinite point")
    }
    Ok(p)
}
fn gap(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}
fn close(a: [f64; 2], b: [f64; 2]) -> bool {
    gap(a, b) < 1e-7
}
fn cross(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}
fn area(r: &[[f64; 2]]) -> f64 {
    (0..r.len())
        .map(|i| r[i][0] * r[(i + 1) % r.len()][1] - r[(i + 1) % r.len()][0] * r[i][1])
        .sum::<f64>()
        / 2.
}
fn retain_boundary_points(
    points: &[[f64; 2]],
    boundary_edges: &BTreeSet<(u32, u32)>,
    triangles: &mut Vec<[u32; 3]>,
) -> Result<()> {
    for pi in 0..points.len() {
        if triangles.iter().any(|t| t.contains(&(pi as u32))) {
            continue;
        }
        let p = points[pi];
        let mut split = None;
        for (ti, t) in triangles.iter().enumerate() {
            for edge in 0..3 {
                let a = t[edge] as usize;
                let b = t[(edge + 1) % 3] as usize;
                let c = t[(edge + 2) % 3];
                let edge_key = (
                    t[edge].min(t[(edge + 1) % 3]),
                    t[edge].max(t[(edge + 1) % 3]),
                );
                let boundary_line = boundary_edges.contains(&edge_key)
                    || boundary_edges.iter().any(|(u, v)| {
                        cross(points[*u as usize], points[*v as usize], points[a]).abs() <= 1e-8
                            && cross(points[*u as usize], points[*v as usize], points[b]).abs()
                                <= 1e-8
                            && cross(points[*u as usize], points[*v as usize], p).abs() <= 1e-8
                    });
                if !boundary_line {
                    continue;
                }
                let ab = [points[b][0] - points[a][0], points[b][1] - points[a][1]];
                let ap = [p[0] - points[a][0], p[1] - points[a][1]];
                let length2 = ab[0] * ab[0] + ab[1] * ab[1];
                let dot = ap[0] * ab[0] + ap[1] * ab[1];
                if length2 > 1e-24
                    && cross(points[a], points[b], p).abs() <= 1e-8
                    && dot > 1e-12
                    && dot < length2 - 1e-12
                {
                    split = Some((
                        ti,
                        [t[edge], pi as u32, c],
                        [pi as u32, t[(edge + 1) % 3], c],
                    ));
                    break;
                }
            }
            if split.is_some() {
                break;
            }
        }
        let Some((ti, first, second)) = split else {
            bail!("boundary sample was discarded by triangulation")
        };
        triangles[ti] = first;
        triangles.push(second);
    }
    Ok(())
}

// Refine a particular shared edge in its curved surface's parameter domain.
// The planar side is reconstructed from the same evaluated 3D positions, not
// from interpolation along the old polygon's chords.
fn refined_plane_edge(
    g: &ObjectGraph,
    index: &PointerIndex<'_>,
    face: usize,
    edge_index: usize,
    plane_side: usize,
    original: Vec<[f64; 2]>,
) -> Result<Vec<[f64; 2]>> {
    let edge = &g.objects[edge_index];
    let faces = edge.fields["m_pFace"]
        .as_array()
        .context("edge face pair")?;
    ensure!(faces.len() == 2, "edge face pair length");
    let other_side = 1 - plane_side;
    let Some(other) = index.resolve(edge_index, &faces[other_side])? else {
        return Ok(original);
    };
    let other_surface = index
        .resolve(other, &g.objects[other].fields["m_pSurf"])?
        .context("shared edge surface missing")?;
    let kind = g.objects[other_surface].class_name.as_str();
    if !matches!(kind, "CylSurf" | "ConeSurf" | "SurfRev" | "RuledSurf" | "HermiteSurf") {
        return Ok(original);
    }
    type SurfaceEval = Box<dyn Fn([f64; 2]) -> Result<[f64; 3]>>;
    let (u_values, v_values, evaluate): (Vec<f64>, Vec<f64>, SurfaceEval) = if kind == "CylSurf" {
        let profile = CylinderTessellationProfile::default();
        let mesh = cylinder_face_indexed(g, index, other, profile)?;
        let cylinder = mesh
            .analytic_surface
            .context("cylinder analytic metadata missing")?;
        let min: [f64; 2] = std::array::from_fn(|k| {
            mesh.trim_uv
                .iter()
                .map(|p| p[k])
                .fold(f64::INFINITY, f64::min)
        });
        let max: [f64; 2] = std::array::from_fn(|k| {
            mesh.trim_uv
                .iter()
                .map(|p| p[k])
                .fold(f64::NEG_INFINITY, f64::max)
        });
        let step = (4.
            * (profile.chord_error / (2. * cylinder.radius))
                .min(1.)
                .sqrt()
                .asin())
        .min(std::f64::consts::FRAC_PI_2);
        let us = tessellation_axis(min[0], max[0], step, mesh.trim_uv.iter().map(|p| p[0]))?;
        let vs = tessellation_axis(
            min[1],
            max[1],
            profile.max_v_edge,
            mesh.trim_uv.iter().map(|p| p[1]),
        )?;
        let eval = Box::new(move |uv: [f64; 2]| {
            let (sn, cs) = uv[0].sin_cos();
            Ok(std::array::from_fn(|k| {
                cylinder.center[k]
                    + cylinder.radius * (cs * cylinder.x_vec[k] + sn * cylinder.y_vec[k])
                    + uv[1] * cylinder.z_vec[k]
            }))
        });
        (us, vs, eval)
    } else {
        let grid = crate::native_parametric_mesh::face_grid(g, index, other)?;
        (
            grid.u,
            grid.v,
            Box::new(move |uv: [f64; 2]| grid.surface.evaluate(uv[0], uv[1])),
        )
    };
    let ends = edge.fields["m_firstAndLastEdgePnts"]
        .as_array()
        .context("edge endpoints")?;
    ensure!(ends.len() == 2, "edge endpoint count");
    let mut samples = vec![point::<2>(&ends[0]["uv"][other_side])?];
    for sample in edge.fields["m_interiorEdgePnts"]
        .as_array()
        .context("edge interior samples")?
    {
        samples.push(point::<2>(&sample["uv"][other_side])?);
    }
    samples.push(point::<2>(&ends[1]["uv"][other_side])?);
    let start = samples[0];
    let end = *samples.last().unwrap();
    let axis = if (start[1] - end[1]).abs() < 1e-7 && (start[0] - end[0]).abs() > 1e-7 {
        0
    } else if (start[0] - end[0]).abs() < 1e-7 && (start[1] - end[1]).abs() > 1e-7 {
        1
    } else {
        // T6: a sloped cut: the plane keeps the saved samples. The clipped curved face adds a point where the edge
        // crosses a u grid line, so hairline T-junctions are possible on that edge (volume is not affected).
        return Ok(original);
    };
    ensure!(
        samples
            .iter()
            .all(|uv| (uv[1 - axis] - start[1 - axis]).abs() < 1e-7),
        "shared curved edge changes its fixed parameter"
    );
    let plane_index = index
        .resolve(face, &g.objects[face].fields["m_pSurf"])?
        .context("plane surface missing")?;
    let plane = &g.objects[plane_index];
    ensure!(
        plane.class_name == "Plane",
        "edge refinement requires a plane"
    );
    let origin = point::<3>(&plane.fields["m_origin"])?;
    let x = point::<3>(&plane.fields["m_xVec"])?;
    let y = point::<3>(&plane.fields["m_yVec"])?;
    let dot = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let xx = dot(x, x);
    let xy = dot(x, y);
    let yy = dot(y, y);
    let det = xx * yy - xy * xy;
    ensure!(
        det.is_finite() && det > 1e-24,
        "singular shared plane basis"
    );
    let project = |uv: [f64; 2]| -> Result<[f64; 2]> {
        let q = evaluate(uv)?;
        let d = std::array::from_fn(|k| q[k] - origin[k]);
        let dx = dot(d, x);
        let dy = dot(d, y);
        let p = [(dx * yy - dy * xy) / det, (dy * xx - dx * xy) / det];
        let residual = (0..3)
            .map(|k| (origin[k] + p[0] * x[k] + p[1] * y[k] - q[k]).powi(2))
            .sum::<f64>();
        ensure!(
            residual <= 1e-14,
            "shared curved edge leaves adjacent plane"
        );
        Ok(p)
    };
    ensure!(
        samples.len() == original.len(),
        "shared edge sample count mismatch"
    );
    for (uv, expected) in samples.iter().zip(&original) {
        ensure!(
            close(project(*uv)?, *expected),
            "shared edge surface samples disagree"
        );
    }
    let knots = if axis == 0 { u_values } else { v_values };
    let lo = start[axis].min(end[axis]);
    let hi = start[axis].max(end[axis]);
    let mut values = knots
        .into_iter()
        .filter(|v| *v > lo + 1e-12 && *v < hi - 1e-12)
        .collect::<Vec<_>>();
    values.insert(0, lo);
    values.push(hi);
    if start[axis] > end[axis] {
        values.reverse();
    }
    values
        .into_iter()
        .map(|t| {
            let mut uv = start;
            uv[axis] = t;
            project(uv)
        })
        .collect()
}
fn inside(p: [f64; 2], r: &[[f64; 2]]) -> bool {
    let mut hit = false;
    for i in 0..r.len() {
        let a = r[i];
        let b = r[(i + 1) % r.len()];
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            hit = !hit
        }
    }
    hit
}
/// Ring `r` lies inside ring `s`. The first corner alone cannot tell: rings that only touch, or a notch in a corner,
/// have it on the other ring's edge, so a point between the edges of `r` is asked.
fn within(r: &[[f64; 2]], s: &[[f64; 2]]) -> bool {
    if area(r).abs() >= area(s).abs() {
        return false;
    }
    let mut us: Vec<f64> = r.iter().map(|p| p[0]).collect();
    us.sort_by(f64::total_cmp);
    let Some(gap) = us.windows(2).max_by(|a, b| (a[1] - a[0]).total_cmp(&(b[1] - b[0]))) else { return false };
    let u = (gap[0] + gap[1]) / 2.;
    let mut vs: Vec<f64> = (0..r.len())
        .map(|i| (r[i], r[(i + 1) % r.len()]))
        .filter(|(a, b)| (a[0] < u) != (b[0] < u))
        .map(|(a, b)| a[1] + (u - a[0]) / (b[0] - a[0]) * (b[1] - a[1]))
        .collect();
    vs.sort_by(f64::total_cmp);
    vs.len() >= 2 && inside([u, (vs[0] + vs[1]) / 2.], s)
}
fn ring(
    g: &ObjectGraph,
    index: &PointerIndex<'_>,
    face: usize,
    li: usize,
    radius: f64,
) -> Result<Vec<[f64; 2]>> {
    let out = ring_impl(g, index, face, li, false, radius)?;
    ensure!(!out.is_empty(), "degenerate boundary");
    Ok(out)
}
fn ring_impl(
    g: &ObjectGraph,
    index: &PointerIndex<'_>,
    face: usize,
    li: usize,
    refine_plane: bool,
    // Feet for one unit of u: 1 on a plane, the radius on a cylinder, whose u is an angle.
    u_scale: f64,
) -> Result<Vec<[f64; 2]>> {
    let gap = |a: [f64; 2], b: [f64; 2]| gap([a[0] * u_scale, a[1]], [b[0] * u_scale, b[1]]);
    let l = &g.objects[li];
    ensure!(
        ["EdgeLoop", "EdgeLoopWithChainEnvelopes"].contains(&l.class_name.as_str()),
        "unsupported loop {}",
        l.class_name
    );
    ensure!(l.fields["m_open"] == false, "open face loop");
    ensure!(
        index.resolve(li, &l.fields["m_pFace"])? == Some(face),
        "loop owner mismatch"
    );
    let mut cur = index
        .resolve(li, &l.fields["m_next"])?
        .context("empty loop")?;
    let mut seen = BTreeSet::new();
    let mut segments = Vec::new();
    while cur != li {
        ensure!(seen.insert(cur), "edge chain cycle before loop sentinel");
        let e = &g.objects[cur];
        ensure!(e.class_name == "Edge", "nonedge loop member");
        let faces = e.fields["m_pFace"].as_array().context("edge face pair")?;
        let sides: Vec<_> = faces
            .iter()
            .enumerate()
            .filter_map(|(i, p)| match index.resolve(cur, p) {
                Ok(Some(f)) if f == face => Some(Ok(i)),
                Err(e) => Some(Err(e)),
                _ => None,
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(sides.len() == 1, "ambiguous edge face side");
        let side = sides[0];
        let endpoints = e.fields["m_firstAndLastEdgePnts"]
            .as_array()
            .context("edge endpoints")?;
        ensure!(endpoints.len() == 2, "edge endpoint count");
        let mut pts = vec![point::<2>(&endpoints[0]["uv"][side])?];
        for p in e.fields["m_interiorEdgePnts"]
            .as_array()
            .context("edge interior points")?
        {
            pts.push(point::<2>(&p["uv"][side])?)
        }
        pts.push(point::<2>(&endpoints[1]["uv"][side])?);
        if refine_plane {
            // The saved samples are right by themselves: a neighbour that cannot be sampled along this edge costs a
            // hairline gap there, not the face.
            pts = refined_plane_edge(g, index, face, cur, side, pts.clone()).unwrap_or(pts);
        }
        segments.push(pts);
        cur = index
            .resolve(cur, &e.fields["m_next"][side])?
            .context("null next edge")?;
    }
    // Saved circular loops can be represented by two connected arc edges
    // (typically two semicircles). A third edge is not a topology invariant;
    // closure, nonzero area, and connected ordering below remain mandatory.
    ensure!(segments.len() >= 2, "too few boundary edges");
    ensure!(
        segments.iter().all(|s: &Vec<_>| !s.is_empty()),
        "empty boundary edge"
    );
    let mut output = None;
    // An edge shorter than the short-curve tolerance is not saved: only when the edges do not meet, its two neighbours
    // keep their own ends.
    // Last, on a plane: the two halves of an insulated elbow that reaches its own turning axis meet in an axis line that
    // is saved with neither (Golden Nugget 3266050), so the loop is closed by that line.
    for (reverse, bridge, axis) in
        [(false, false, false), (true, false, false), (false, true, false), (true, true, false), (false, true, refine_plane), (true, true, refine_plane)]
    {
        let mut out = segments[0].clone();
        if reverse {
            out.reverse()
        };
        let mut valid = true;
        for s in &segments[1..] {
            let last = *out.last().unwrap();
            let end = s[s.len() - 1];
            use crate::native_parametric_mesh::{SHORT_CURVE_TOLERANCE, VERTEX_TOLERANCE};
            let (first, second) = (gap(last, s[0]), gap(last, end));
            let missing = bridge && first.min(second) >= VERTEX_TOLERANCE && first.min(second) < SHORT_CURVE_TOLERANCE;
            let (joined, skip) = if missing {
                (Some(second < first), 0)
            } else {
                (crate::native_parametric_mesh::joining_end(first, second), 1)
            };
            match joined {
                Some(false) => out.extend_from_slice(&s[skip..]),
                Some(true) => out.extend(s.iter().rev().skip(skip).copied()),
                None => {
                    valid = false;
                    break;
                }
            }
        }
        let closing = gap(out[0], out[out.len() - 1]);
        let same = closing < crate::native_parametric_mesh::VERTEX_TOLERANCE;
        if valid && (same || axis || bridge && closing < crate::native_parametric_mesh::SHORT_CURVE_TOLERANCE) {
            if same {
                out.pop();
            }
            output = Some(out);
            break;
        }
    }
    let mut out = output.context("disconnected UV boundary")?;
    out.dedup_by(|a, b| close(*a, *b));
    // A loop without area bounds nothing.
    if out.len() < 3 || area(&out).abs() <= 1e-12 {
        out.clear();
    }
    Ok(out)
}

fn tessellation_axis(
    min: f64,
    max: f64,
    step: f64,
    knots: impl Iterator<Item = f64>,
) -> Result<Vec<f64>> {
    ensure!(
        min.is_finite() && max.is_finite() && step.is_finite() && step > 0. && max > min,
        "invalid tessellation axis"
    );
    let count = ((max - min) / step).ceil();
    ensure!(
        count.is_finite() && (1. ..=2_000_000.).contains(&count),
        "tessellation axis too large"
    );
    let n = count as usize;
    let mut values = (0..=n)
        .map(|i| min + (max - min) * i as f64 / n as f64)
        .collect::<Vec<_>>();
    values.extend(knots.filter(|v| v.is_finite() && *v > min && *v < max));
    values.sort_by(f64::total_cmp);
    values.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
    ensure!(values.len() >= 2, "degenerate tessellation axis");
    Ok(values)
}
/// Returns no mesh for a face with no trimming boundary (an auxiliary surface).
pub fn face(g: &ObjectGraph, fi: usize) -> Result<Option<FaceMesh>> {
    face_indexed(g, &PointerIndex::new(g), fi)
}
fn face_indexed(g: &ObjectGraph, index: &PointerIndex<'_>, fi: usize) -> Result<Option<FaceMesh>> {
    let f = g.objects.get(fi).context("face index")?;
    ensure!(f.class_name == "Face", "not Face");
    let Some(mut li) = index.resolve(fi, &f.fields["m_pFirstLoop"])? else {
        return Ok(None);
    };
    // T119: see native_parametric_mesh.rs, a face region does not change the face's boundary.
    ensure!(f.fields["m_faceRegions"].as_array().is_some(), "face regions need subdivision");
    let pi = index
        .resolve(fi, &f.fields["m_pSurf"])?
        .context("face surface")?;
    let p = &g.objects[pi];
    if p.class_name == "CylSurf" {
        return Ok(Some(cylinder_face_indexed(
            g,
            index,
            fi,
            CylinderTessellationProfile::default(),
        )?));
    }
    if matches!(p.class_name.as_str(), "ConeSurf" | "SurfRev" | "RuledSurf" | "HermiteSurf") {
        return Ok(Some(crate::native_parametric_mesh::face(g, index, fi)?));
    }
    ensure!(
        p.class_name == "Plane",
        "unsupported surface {}",
        p.class_name
    );
    let origin = point::<3>(&p.fields["m_origin"])?;
    let x = point::<3>(&p.fields["m_xVec"])?;
    let y = point::<3>(&p.fields["m_yVec"])?;
    let orient = p.fields["m_orientFlag"]
        .as_bool()
        .context("plane orientation")?
        ^ (f.fields["m_faceFlags_v9"].as_u64().context("face flags")? & 2 != 0);
    let mut normal = [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ];
    let norm = normal.iter().map(|v| v * v).sum::<f64>().sqrt();
    ensure!(norm > 1e-12, "singular plane");
    for v in &mut normal {
        *v /= if orient { norm } else { -norm }
    }
    let mut loops = Vec::new();
    let mut seen = BTreeSet::new();
    loop {
        ensure!(seen.insert(li), "loop-list cycle");
        let ring = ring_impl(g, index, fi, li, true, 1.)?;
        if !ring.is_empty() {
            loops.push(ring);
        }
        match index.resolve(li, &g.objects[li].fields["m_nextLoop"])? {
            Some(next) => li = next,
            None => break,
        }
    }
    if loops.is_empty() {
        return Ok(None);
    }
    // A face can contain multiple disconnected outer rings, with nested holes.
    let depths: Vec<_> = loops
        .iter()
        .enumerate()
        .map(|(i, r)| {
            loops
                .iter()
                .enumerate()
                .filter(|(j, s)| *j != i && within(r, s))
                .count()
        })
        .collect();
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for (i, outer) in loops
        .iter()
        .enumerate()
        .filter(|(i, _)| depths[*i] % 2 == 0)
    {
        let mut pts = outer.clone();
        let mut holes = Vec::new();
        let mut boundary_edges = BTreeSet::new();
        let mut add_boundary_edges = |start: usize, end: usize| {
            for k in start..end {
                let a = k as u32;
                let b = (if k + 1 == end { start } else { k + 1 }) as u32;
                boundary_edges.insert((a.min(b), a.max(b)));
            }
        };
        add_boundary_edges(0, pts.len());
        let mut expected = area(outer).abs();
        for (j, h) in loops.iter().enumerate() {
            if depths[j] == depths[i] + 1 && within(h, outer) {
                holes.push(pts.len() as u32);
                let start = pts.len();
                pts.extend_from_slice(h);
                add_boundary_edges(start, pts.len());
                expected -= area(h).abs()
            }
        }
        let mut ts = Vec::<u32>::new();
        earcut::Earcut::new().earcut(pts.iter().copied(), &holes, &mut ts);
        ensure!(
            !ts.is_empty() && ts.len().is_multiple_of(3),
            "triangulation failed"
        );
        let mut earcut_triangles = ts
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect::<Vec<_>>();
        ensure!(
            earcut_triangles
                .iter()
                .flatten()
                .all(|i| (*i as usize) < pts.len()),
            "triangle bounds"
        );
        // Earcut can retain collinear points only in zero-area triangles. Drop
        // those first so boundary restoration does not mistake them for usable
        // incident triangles and subsequently leave a T-junction behind.
        earcut_triangles.retain(|t| {
            cross(pts[t[0] as usize], pts[t[1] as usize], pts[t[2] as usize]).abs() > 1e-12
        });
        let ear_area = |triangles: &[[u32; 3]]| -> f64 {
            triangles
                .iter()
                .map(|t| cross(pts[t[0] as usize], pts[t[1] as usize], pts[t[2] as usize]).abs() / 2.)
                .sum()
        };
        // Ear clipping drops boundary points or area on some real faces (near-touching rings, long slivers); the
        // column fill does not, but makes more triangles, so it only takes those.
        if retain_boundary_points(&pts, &boundary_edges, &mut earcut_triangles).is_err()
            || (ear_area(&earcut_triangles) - expected).abs() > 1e-7 * expected.max(1.)
        {
            let mut rings = vec![outer.clone()];
            rings.extend((0..loops.len()).filter(|j| depths[*j] == depths[i] + 1 && within(&loops[*j], outer)).map(|j| loops[j].clone()));
            let range = |k: usize| {
                let values = outer.iter().map(|p| p[k]);
                [values.clone().fold(f64::INFINITY, f64::min), values.fold(f64::NEG_INFINITY, f64::max)]
            };
            let filled = fill_rings(&rings, &range(0), &range(1)).or_else(|error| {
                // A saved outline can cross itself (a glass panel whose corner folds over): fill its loops.
                let loops = rings.iter().flat_map(|r| split_at_crossings(r)).collect::<Vec<_>>();
                if loops.len() == rings.len() {
                    return Err(error);
                }
                let filled = fill_rings(&loops, &range(0), &range(1))?;
                expected = filled.1.iter().map(|t| cross(filled.0[t[0] as usize], filled.0[t[1] as usize], filled.0[t[2] as usize]) / 2.).sum();
                Ok(filled)
            });
            (pts, earcut_triangles) = filled?;
        }
        let mut sum = 0.;
        let base = vertices.len() as u32;
        for t in &mut earcut_triangles {
            ensure!(
                t.iter().all(|v| (*v as usize) < pts.len()),
                "triangle bounds"
            );
            let a = cross(pts[t[0] as usize], pts[t[1] as usize], pts[t[2] as usize]);
            sum += a.abs() / 2.;
            if a.abs() <= 1e-12 {
                continue;
            }
            if (a > 0.) != orient {
                t.swap(1, 2)
            }
            triangles.push([base + t[0], base + t[1], base + t[2]])
        }
        ensure!(
            (sum - expected).abs() <= 1e-7 * expected.max(1.),
            "triangulated area mismatch: {sum} vs {expected}"
        );
        for uv in pts {
            vertices.push(std::array::from_fn(|k| {
                origin[k] + uv[0] * x[k] + uv[1] * y[k]
            }))
        }
    }
    if triangles.is_empty() {
        bail!("no bounded triangles")
    }
    let vertex_count = vertices.len();
    Ok(Some(FaceMesh {
        face_index: fi,
        face_tag: f.fields["m_GInfo"]["m_tag"].as_i64().unwrap_or(-1),
        render_style_id: crate::native_metadata::identifier(&f.fields["m_renderStyleId"])
            .context("render style id")?,
        vertices,
        triangles,
        normal,
        normals: vec![normal; vertex_count],
        analytic_surface: None,
        trim_uv: Vec::new(),
    }))
}

/// The loops of a ring that crosses itself, cut at every crossing; a ring that does not cross itself comes back alone.
fn split_at_crossings(ring: &[[f64; 2]]) -> Vec<Vec<[f64; 2]>> {
    let n = ring.len();
    for i in 0..n {
        for j in i + 2..n {
            let (a, b, c, d) = (ring[i], ring[i + 1], ring[j], ring[(j + 1) % n]);
            let (from, to) = (cross(c, d, a), cross(c, d, b));
            if from * to < 0. && cross(a, b, c) * cross(a, b, d) < 0. {
                let k = from / (from - to);
                let point = [a[0] + k * (b[0] - a[0]), a[1] + k * (b[1] - a[1])];
                let rest = [&ring[..=i], &[point], &ring[j + 1..]].concat();
                let mut cut = ring[i + 1..=j].to_vec();
                cut.push(point);
                return [split_at_crossings(&rest), split_at_crossings(&cut)].concat();
            }
        }
    }
    vec![ring.to_vec()]
}

/// The part of a UV grid inside the saved trim rings (outer rings and holes, even-odd). Every ring point starts a new
/// column, so an edge crosses a column from side to side and each column is a stack of trapezoids: no ear clipping, which
/// lost slivers on real faces. Returns UV points and counter-clockwise triangles; their total area must equal the rings',
/// else the face stays unsupported.
pub(crate) fn fill_rings(rings: &[Vec<[f64; 2]>], us: &[f64], vs: &[f64]) -> Result<(Vec<[f64; 2]>, Vec<[u32; 3]>)> {
    let mut columns = us.to_vec();
    columns.extend(rings.iter().flatten().map(|p| p[0]));
    columns.sort_by(f64::total_cmp);
    columns.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    ensure!(
        us.len() >= 2 && vs.len() >= 2 && (columns.len() - 1).saturating_mul(vs.len() - 1) <= 100_000,
        "clipped trim grid too large"
    );
    let expected: f64 = rings
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let depth = rings.iter().enumerate().filter(|(j, s)| *j != i && within(r, s)).count();
            if depth % 2 == 0 { area(r).abs() } else { -area(r).abs() }
        })
        .sum();
    // Keep the part of a convex polygon above (sign 1) or below (sign -1) a v line.
    let cut = |input: &[[f64; 2]], bound: f64, sign: f64| {
        let mut out = Vec::with_capacity(input.len() + 1);
        for i in 0..input.len() {
            let (a, b) = (input[i], input[(i + 1) % input.len()]);
            let (da, db) = (sign * (a[1] - bound), sign * (b[1] - bound));
            if da >= 0. {
                out.push(a);
            }
            if (da > 0. && db < 0.) || (da < 0. && db > 0.) {
                out.push([a[0] + da / (da - db) * (b[0] - a[0]), bound]);
            }
        }
        out
    };
    let (mut points, mut triangles, mut sum) = (Vec::new(), Vec::new(), 0.);
    for column in columns.windows(2) {
        let (left, right) = (column[0], column[1]);
        let middle = (left + right) / 2.;
        let mut crossings: Vec<[f64; 3]> = Vec::new();
        for r in rings {
            for i in 0..r.len() {
                let (a, b) = (r[i], r[(i + 1) % r.len()]);
                if (a[0] < middle) != (b[0] < middle) {
                    let at = |u: f64| a[1] + ((u - a[0]) / (b[0] - a[0])).clamp(0., 1.) * (b[1] - a[1]);
                    crossings.push([at(middle), at(left), at(right)]);
                }
            }
        }
        crossings.sort_by(|a, b| a[0].total_cmp(&b[0]));
        ensure!(crossings.len().is_multiple_of(2), "open trim ring");
        for pair in crossings.chunks_exact(2) {
            let (low, high) = (pair[0], pair[1]);
            let quad = [[left, low[1]], [right, low[2]], [right, high[2]], [left, high[1]]];
            let (bottom, top) = (low[1].min(low[2]), high[1].max(high[2]));
            for (k, v) in vs.windows(2).enumerate() {
                // The first and last rows also take what rounding left just outside the grid.
                let (first, last) = (k == 0, k + 2 == vs.len());
                if (v[1] <= bottom && !last) || (v[0] >= top && !first) {
                    continue;
                }
                let mut piece = quad.to_vec();
                if !first {
                    piece = cut(&piece, v[0], 1.);
                }
                if !last {
                    piece = cut(&piece, v[1], -1.);
                }
                piece.dedup();
                while piece.len() > 1 && piece[0] == piece[piece.len() - 1] {
                    piece.pop();
                }
                if piece.len() < 3 {
                    continue;
                }
                sum += area(&piece);
                let base = points.len() as u32;
                let before = triangles.len();
                for i in 1..piece.len() - 1 {
                    if cross(piece[0], piece[i], piece[i + 1]) > 1e-12 {
                        triangles.push([base, base + i as u32, base + i as u32 + 1]);
                    }
                }
                if triangles.len() > before {
                    points.extend(piece);
                }
            }
        }
    }
    ensure!(
        !triangles.is_empty() && (sum - expected).abs() <= 1e-7 * expected.max(1.),
        "clipped trim area mismatch: {sum} vs {expected}"
    );
    Ok((points, triangles))
}

/// Tessellate one Face whose saved surface is a bounded cylindrical surface.
/// The analytic surface and UV trim are retained alongside the mesh.
pub fn cylinder_face(
    g: &ObjectGraph,
    fi: usize,
    profile: CylinderTessellationProfile,
) -> Result<FaceMesh> {
    cylinder_face_indexed(g, &PointerIndex::new(g), fi, profile)
}
fn cylinder_face_indexed(
    g: &ObjectGraph,
    index: &PointerIndex<'_>,
    fi: usize,
    profile: CylinderTessellationProfile,
) -> Result<FaceMesh> {
    ensure!(
        profile.chord_error.is_finite() && profile.chord_error > 0.,
        "invalid cylinder chord error"
    );
    ensure!(
        profile.max_v_edge.is_finite() && profile.max_v_edge > 0.,
        "invalid cylinder V edge"
    );
    let face = g.objects.get(fi).context("face index")?;
    ensure!(face.class_name == "Face", "not Face");
    // T119: see native_parametric_mesh.rs, a face region does not change the face's boundary.
    ensure!(face.fields["m_faceRegions"].as_array().is_some(), "face regions need subdivision");
    let surface_index = index
        .resolve(fi, &face.fields["m_pSurf"])?
        .context("face surface")?;
    let surface = &g.objects[surface_index];
    ensure!(
        surface.class_name == "CylSurf",
        "unsupported surface {}",
        surface.class_name
    );
    let center = point::<3>(&surface.fields["m_center"])?;
    let radius = surface.fields["m_radius"]
        .as_f64()
        .context("cylinder radius")?;
    ensure!(radius.is_finite() && radius > 0., "invalid cylinder radius");
    let x_vec = point::<3>(&surface.fields["m_xVec"])?;
    let y_vec = point::<3>(&surface.fields["m_yVec"])?;
    let z_vec = point::<3>(&surface.fields["m_zVec"])?;
    let dot = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let norm = |a: [f64; 3]| dot(a, a).sqrt();
    ensure!(
        (norm(x_vec) - 1.).abs() < 1e-7
            && (norm(y_vec) - 1.).abs() < 1e-7
            && (norm(z_vec) - 1.).abs() < 1e-7,
        "cylinder basis not unit"
    );
    ensure!(
        dot(x_vec, y_vec).abs() < 1e-7
            && dot(x_vec, z_vec).abs() < 1e-7
            && dot(y_vec, z_vec).abs() < 1e-7,
        "cylinder basis not orthogonal"
    );
    let cross_xy = [
        x_vec[1] * y_vec[2] - x_vec[2] * y_vec[1],
        x_vec[2] * y_vec[0] - x_vec[0] * y_vec[2],
        x_vec[0] * y_vec[1] - x_vec[1] * y_vec[0],
    ];
    // T115: a left-handed basis (x cross y = -z; rolled steel fillets) is a valid cylinder.
    // T6: its orient flag refers to du x dv, not to the radial direction (W12X26 779279: flag true, concave
    // fillet, outward = -radial; volume 0.2509 against Revit's 0.2508). So the winding follows the flag alone
    // and the radial normal is negated when the flag and the handedness differ.
    let right_handed = dot(cross_xy, z_vec) > 1. - 1e-7;
    ensure!(
        right_handed || dot(cross_xy, z_vec) < -1. + 1e-7,
        "degenerate cylinder basis"
    );
    let envelope = surface.fields["m_Envelope"]["m_corners"]
        .as_array()
        .context("cylinder envelope")?;
    ensure!(envelope.len() == 2, "cylinder envelope bounds");
    let u_range = [
        envelope[0][0].as_f64().context("u min")?,
        envelope[1][0].as_f64().context("u max")?,
    ];
    let v_range = [
        envelope[0][1].as_f64().context("v min")?,
        envelope[1][1].as_f64().context("v max")?,
    ];
    ensure!(
        u_range.iter().chain(v_range.iter()).all(|v| v.is_finite()),
        "nonfinite cylinder envelope"
    );
    ensure!(
        u_range[1] > u_range[0]
            && u_range[1] - u_range[0] <= std::f64::consts::TAU + 1e-7
            && v_range[1] > v_range[0],
        "invalid cylinder envelope or seam crossing"
    );
    let mut next = index.resolve(fi, &face.fields["m_pFirstLoop"])?;
    ensure!(next.is_some(), "cylinder trim loop");
    let mut seen = BTreeSet::new();
    let mut rings = Vec::new();
    while let Some(loop_index) = next {
        ensure!(seen.insert(loop_index), "loop-list cycle");
        rings.push(ring(g, index, fi, loop_index, radius)?);
        next = index.resolve(loop_index, &g.objects[loop_index].fields["m_nextLoop"])?;
    }
    let trim_uv = rings.concat();
    ensure!(!trim_uv.is_empty(), "empty cylinder trim");
    let mut trim_min = [f64::INFINITY; 2];
    let mut trim_max = [f64::NEG_INFINITY; 2];
    for uv in &trim_uv {
        for k in 0..2 {
            trim_min[k] = trim_min[k].min(uv[k]);
            trim_max[k] = trim_max[k].max(uv[k]);
        }
    }
    ensure!(
        (trim_min[0] - trim_max[0]).abs() > 1e-12 && (trim_min[1] - trim_max[1]).abs() > 1e-12,
        "degenerate cylinder trim"
    );
    let tol = 1e-7;
    // T6: a trim with an edge off its UV bounding box is meshed from the saved polygon.
    let rectangular = rings.len() == 1 && trim_uv.iter().zip(trim_uv.iter().cycle().skip(1)).all(|(a, b)| {
        [0, 1].iter().any(|&k| {
            [trim_min[k], trim_max[k]].iter().any(|&side| (a[k] - side).abs() < tol && (b[k] - side).abs() < tol)
        })
    });
    if !rectangular {
        ensure!(
            trim_uv.iter().all(|p| p[0] >= u_range[0] - tol && p[0] <= u_range[1] + tol
                && p[1] >= v_range[0] - tol && p[1] <= v_range[1] + tol),
            "cylinder trim outside envelope"
        );
        let step = (4. * (profile.chord_error / (2. * radius)).min(1.).sqrt().asin()).min(std::f64::consts::FRAC_PI_2);
        let u_values = tessellation_axis(trim_min[0], trim_max[0], step, trim_uv.iter().map(|p| p[0]))?;
        let (uvs, mut triangles) = fill_rings(&rings, &u_values, &[trim_min[1], trim_max[1]])?;
        let orient = surface.fields["m_orientFlag"].as_bool().context("cylinder orientation")?
            ^ (face.fields["m_faceFlags_v9"].as_u64().context("face flags")? & 2 != 0);
        if !orient {
            for t in &mut triangles {
                t.swap(1, 2);
            }
        }
        let sign = if orient == right_handed { 1. } else { -1. };
        let mut vertices = Vec::new();
        let mut normals = Vec::new();
        for uv in uvs {
            let (s, c) = uv[0].sin_cos();
            let n: [f64; 3] = std::array::from_fn(|k| c * x_vec[k] + s * y_vec[k]);
            vertices.push(std::array::from_fn(|k| center[k] + radius * n[k] + uv[1] * z_vec[k]));
            normals.push(n.map(|v| sign * v));
        }
        return Ok(FaceMesh {
            face_index: fi,
            face_tag: face.fields["m_GInfo"]["m_tag"].as_i64().unwrap_or(-1),
            render_style_id: crate::native_metadata::identifier(&face.fields["m_renderStyleId"])?,
            vertices,
            triangles,
            normal: normals[0],
            normals,
            analytic_surface: Some(AnalyticCylinder {
                center,
                radius,
                x_vec,
                y_vec,
                z_vec,
                orient_flag: orient,
                u_range,
                v_range,
            }),
            trim_uv,
        });
    }
    ensure!(trim_uv.len() >= 4, "nonrectangular cylinder trim");
    let mut covered = [0.; 4];
    let mut perimeter = 0.;
    for (a, b) in trim_uv
        .iter()
        .zip(trim_uv.iter().cycle().skip(1))
        .take(trim_uv.len())
    {
        ensure!(
            a[0] >= u_range[0] - tol
                && a[0] <= u_range[1] + tol
                && a[1] >= v_range[0] - tol
                && a[1] <= v_range[1] + tol
                && b[0] >= u_range[0] - tol
                && b[0] <= u_range[1] + tol
                && b[1] >= v_range[0] - tol
                && b[1] <= v_range[1] + tol,
            "cylinder trim outside envelope"
        );
        let du = b[0] - a[0];
        let dv = b[1] - a[1];
        let length = du.hypot(dv);
        ensure!(length > tol, "repeated cylinder trim vertex");
        ensure!(
            du.abs() < tol || dv.abs() < tol,
            "nonrectangular cylinder trim"
        );
        let side = if dv.abs() < tol && (a[1] - trim_min[1]).abs() < tol {
            0
        } else if du.abs() < tol && (a[0] - trim_max[0]).abs() < tol {
            1
        } else if dv.abs() < tol && (a[1] - trim_max[1]).abs() < tol {
            2
        } else if du.abs() < tol && (a[0] - trim_min[0]).abs() < tol {
            3
        } else {
            bail!("nonrectangular cylinder trim")
        };
        covered[side] += length;
        perimeter += length;
    }
    let expected_perimeter = 2. * ((trim_max[0] - trim_min[0]) + (trim_max[1] - trim_min[1]));
    ensure!(
        (perimeter - expected_perimeter).abs() <= tol * expected_perimeter.max(1.),
        "incomplete or self-intersecting cylinder trim"
    );
    // Both ends of a side may be off by the tolerance that put them there.
    ensure!(
        (0..4).all(|side| (covered[side] - (trim_max[side % 2] - trim_min[side % 2])).abs() <= 2. * tol),
        "incomplete cylinder trim perimeter"
    );
    // Keep a full-turn trim from collapsing to coincident seam vertices when a
    // deliberately coarse profile is supplied. This is a geometric validity
    // bound, independent of the analytic chord-error policy.
    let sagitta_ratio = (profile.chord_error / (2. * radius)).min(1.);
    let angular_step = (4. * sagitta_ratio.sqrt().asin()).min(std::f64::consts::FRAC_PI_2);
    ensure!(
        angular_step.is_finite() && angular_step > 0.,
        "cylinder tessellation precision underflow"
    );
    let u_values = tessellation_axis(
        trim_min[0],
        trim_max[0],
        angular_step,
        trim_uv.iter().map(|p| p[0]),
    )
    .context("cylinder tessellation grid too large")?;
    let v_values = tessellation_axis(
        trim_min[1],
        trim_max[1],
        profile.max_v_edge,
        trim_uv.iter().map(|p| p[1]),
    )
    .context("cylinder tessellation grid too large")?;
    const MAX_GRID_VERTICES: usize = 2_000_000;
    ensure!(
        u_values.len() <= MAX_GRID_VERTICES && v_values.len() <= MAX_GRID_VERTICES,
        "cylinder tessellation grid too large"
    );
    let nu = u_values.len() - 1;
    let nv = v_values.len() - 1;
    let grid_vertices = (nu + 1)
        .checked_mul(nv + 1)
        .context("cylinder vertex count overflow")?;
    let grid_triangles = nu
        .checked_mul(nv)
        .and_then(|v| v.checked_mul(2))
        .context("cylinder triangle count overflow")?;
    ensure!(
        grid_vertices <= MAX_GRID_VERTICES && grid_triangles <= MAX_GRID_VERTICES * 2,
        "cylinder tessellation grid too large"
    );
    let orient = surface.fields["m_orientFlag"]
        .as_bool()
        .context("cylinder orientation")?
        ^ (face.fields["m_faceFlags_v9"]
            .as_u64()
            .context("face flags")?
            & 2
            != 0);
    let eval = |u: f64, v: f64| {
        let (s, c) = u.sin_cos();
        [
            center[0] + radius * (c * x_vec[0] + s * y_vec[0]) + v * z_vec[0],
            center[1] + radius * (c * x_vec[1] + s * y_vec[1]) + v * z_vec[1],
            center[2] + radius * (c * x_vec[2] + s * y_vec[2]) + v * z_vec[2],
        ]
    };
    let mut vertices = Vec::new();
    let mut normals = Vec::new();
    for &v in v_values.iter().take(nv + 1) {
        for &u in u_values.iter().take(nu + 1) {
            vertices.push(eval(u, v));
            let (s, c) = u.sin_cos();
            let mut n = [
                c * x_vec[0] + s * y_vec[0],
                c * x_vec[1] + s * y_vec[1],
                c * x_vec[2] + s * y_vec[2],
            ];
            if orient != right_handed {
                n = [-n[0], -n[1], -n[2]];
            }
            normals.push(n);
        }
    }
    let mut triangles = Vec::new();
    let row = nu + 1;
    for j in 0..nv {
        for i in 0..nu {
            let a = (j * row + i) as u32;
            let b = a + 1;
            let c = a + row as u32;
            let d = c + 1;
            if orient {
                triangles.extend([[a, b, d], [a, d, c]]);
            } else {
                triangles.extend([[a, d, b], [a, c, d]]);
            }
        }
    }
    Ok(FaceMesh {
        face_index: fi,
        face_tag: face.fields["m_GInfo"]["m_tag"].as_i64().unwrap_or(-1),
        render_style_id: crate::native_metadata::identifier(&face.fields["m_renderStyleId"])?,
        vertices,
        triangles,
        normal: normals[0],
        normals,
        analytic_surface: Some(AnalyticCylinder {
            center,
            radius,
            x_vec,
            y_vec,
            z_vec,
            orient_flag: orient,
            u_range,
            v_range,
        }),
        trim_uv,
    })
}
fn no_style() -> i64 {
    -1
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Primitive {
    pub source_owner_id: Option<u64>,
    pub object_index: usize,
    /// Graphics style of the solid or mesh itself: the sub-category that shows or hides it (-1 when none is saved).
    #[serde(default = "no_style")]
    pub object_style_id: i64,
    pub face_tag: i64,
    pub render_style_id: i64,
    pub material_id: Option<i64>,
    pub vertices: Vec<[f64; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
}
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct GraphicsMeshes {
    pub primitives: Vec<Primitive>,
    pub diagnostics: Vec<String>,
    pub unbounded_faces: usize,
    /// Boundary-empty cutout records recognized by an observed saved profile.
    /// Their source records remain in the native graph; no surface is invented.
    #[serde(default)]
    pub empty_trim_faces: usize,
    pub rejected_filters: usize,
    #[serde(default)]
    pub excluded_visibility_branches: usize,
    #[serde(default)]
    pub excluded_non_surface_branches: usize,
    #[serde(default)]
    pub profile_observations: Vec<String>,
}
/// Decode selected saved graphics. Positions and normals are in the owning
/// document frame; length units remain Revit internal feet.
pub fn graphics(g: &ObjectGraph) -> GraphicsMeshes {
    graphics_with_resolver(g, &|_| None)
}
pub fn graphics_with_resolver<'a>(
    g: &'a ObjectGraph,
    resolver: &dyn Fn(u64) -> Option<&'a ObjectGraph>,
) -> GraphicsMeshes {
    graphics_with_resolver_at_detail(g, resolver, 3)
}
/// Decode the explicit saved3D detail representation (native levels1,2,3).
pub fn graphics_with_resolver_at_detail<'a>(
    g: &'a ObjectGraph,
    resolver: &dyn Fn(u64) -> Option<&'a ObjectGraph>,
    detail_level: i64,
) -> GraphicsMeshes {
    let selection = crate::native_graphics_traversal::select_graphics_with_resolver_at_detail(
        g,
        resolver,
        detail_level,
    );
    let mut out = GraphicsMeshes {
        diagnostics: selection
            .diagnostics
            .iter()
            .map(|d| format!("object {}: {}", d.object_index, d.message))
            .collect(),
        rejected_filters: selection.rejected_filters,
        excluded_visibility_branches: selection.excluded_visibility_branches,
        excluded_non_surface_branches: selection.excluded_non_surface_branches,
        profile_observations: selection.profile_observations,
        ..Default::default()
    };
    let mut pointer_indices = BTreeMap::new();
    for selected in selection.selected {
        let g = match selected.source_owner_id {
            None => g,
            Some(id) => match resolver(id) {
                Some(graph) => graph,
                None => {
                    out.diagnostics
                        .push(format!("resolved graphics owner {id} disappeared"));
                    continue;
                }
            },
        };
        let (index, references) = pointer_indices
            .entry(selected.source_owner_id)
            .or_insert_with(|| (PointerIndex::new(g), std::cell::OnceCell::new()));
        let index = &*index;
        let oi = selected.object_index;
        let obj = &g.objects[oi];
        let mut decoded = Vec::new();
        let result = (|| -> Result<()> {
            if obj.class_name == "Geometry" {
                for ptr in obj.fields["m_pFaces"]
                    .as_array()
                    .context("geometry faces")?
                {
                    let fi = index.resolve(oi, ptr)?.context("null geometry face")?;
                    if !in_result(&g.objects[fi].fields) {
                        continue;
                    }
                    match face_indexed(g, index, fi)? {
                        Some(m) => {
                            let normals = if m.normals.len() == m.vertices.len() {
                                m.normals.clone()
                            } else {
                                vec![m.normal; m.vertices.len()]
                            };
                            decoded.push(Primitive {
                                source_owner_id: selected.source_owner_id,
                                object_index: oi,
                    object_style_id: crate::native_metadata::identifier(&obj.fields["m_GInfo"]["m_categoryId"]).unwrap_or(-1),
                                face_tag: m.face_tag,
                                render_style_id: m.render_style_id,
                                material_id: None,
                                vertices: m.vertices,
                                normals,
                                triangles: m.triangles,
                            })
                        }
                        None => {
                            let references = references
                                .get_or_init(|| crate::native_empty_faces::FaceReferences::new(g, index));
                            if crate::native_empty_faces::is_empty_trim_face(g, index, references, fi) {
                                out.empty_trim_faces += 1;
                            } else {
                                out.unbounded_faces += 1;
                            }
                        }
                    }
                }
            } else if obj.class_name == "GPolyMesh" {
                let ti = index
                    .resolve(oi, &obj.fields["m_pFacetedTopology"])?
                    .context("faceted topology")?;
                let topology = &g.objects[ti];
                ensure!(
                    topology.class_name.starts_with("FacetedTopology"),
                    "unsupported faceted topology {}",
                    topology.class_name
                );
                let (vertices, normals, triangles) = facets(&topology.fields)?;
                decoded.push(Primitive {
                    source_owner_id: selected.source_owner_id,
                    object_index: oi,
                    object_style_id: crate::native_metadata::identifier(&obj.fields["m_GInfo"]["m_categoryId"]).unwrap_or(-1),
                    face_tag: obj.fields["m_GInfo"]["m_tag"].as_i64().unwrap_or(-1),
                    render_style_id: crate::native_metadata::identifier(
                        &obj.fields["m_interiorGStyleID"],
                    )
                    .context("polymesh style")?,
                    material_id: Some(
                        crate::native_metadata::identifier(&obj.fields["m_materialID"])
                            .context("polymesh material")?,
                    )
                    .filter(|v| *v >= 0),
                    vertices,
                    normals,
                    triangles,
                })
            }
            for mesh in &mut decoded {
                transform(mesh, selected.world_transform)?
            }
            Ok(())
        })();
        match result {
            Ok(()) => out.primitives.extend(decoded),
            Err(e) => out.diagnostics.push(format!("object {oi}: {e:#}")),
        }
    }
    out
}
/// A solid cut by its neighbours keeps the faces it had before the cut beside the ones it has now; only the latter carry
/// this flag (Snowdon Facades: the seven columns cut by their walls, drawn with 2.1 times Revit's area).
fn in_result(face: &Value) -> bool {
    face["m_GInfo"]["m_flags"].as_u64().is_none_or(|flags| flags & 0x80000 != 0)
}

/// The triangles of a saved polymesh, each with its own three corners. The number in the class name
/// (FacetedTopology0, 8, 45, ...) only says which extra arrays are saved (UVs, edge flags, a common normal).
/// `m_normalsFlag` is Revit's DistributionOfNormals: 0 at each point, 1 one for the face, 2 on each facet.
/// Flag 0 is also saved with one normal per facet or none.
fn facets(f: &Value) -> Result<(Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<[u32; 3]>)> {
    let list = |name: &str| -> Result<Vec<[f64; 3]>> {
        f[name].as_array().with_context(|| format!("mesh {name}"))?.iter().map(point::<3>).collect()
    };
    let points = list("m_pointsArr")?;
    let saved = list("m_normalsArr")?;
    let flag = f["m_normalsFlag"].as_u64().context("mesh normal binding")?;
    let common = if flag == 1 && saved.is_empty() { Some(point::<3>(&f["m_commonNormal"])?) } else { saved.first().copied() };
    let mut corners = Vec::new();
    let mut normals = Vec::new();
    let mut triangles = Vec::new();
    let facets = f["m_facetsArr"].as_array().context("mesh facets")?;
    ensure!(
        match flag {
            0 => saved.is_empty() || saved.len() == points.len() || saved.len() == facets.len(),
            1 => saved.len() <= 1,
            2 => saved.len() == facets.len(),
            _ => false,
        },
        "unsupported normal binding {flag} with {} normals", saved.len()
    );
    for (i, v) in facets.iter().enumerate() {
        let a = v.as_array().context("facet array")?;
        ensure!(a.len() == 3, "nontriangle facet");
        let mut t = [0usize; 3];
        for k in 0..3 {
            // Saved as unsigned 16-bit, decoded as signed: a mesh of more than 32,767 points has negative numbers here.
            let index = a[k].as_i64().context("facet index")?;
            t[k] = usize::try_from(if (-0x8000..0).contains(&index) { index + 0x10000 } else { index })?;
            ensure!(t[k] < points.len(), "facet index bounds")
        }
        let [a, b, c] = t.map(|k| points[k]);
        let u: [f64; 3] = std::array::from_fn(|k| b[k] - a[k]);
        let v: [f64; 3] = std::array::from_fn(|k| c[k] - a[k]);
        let flat = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let usable = |n: [f64; 3]| n.iter().map(|x| x * x).sum::<f64>().sqrt() > 1e-12;
        let of_corner = |k: usize| match flag {
            _ if saved.is_empty() && flag != 1 => flat,
            0 if saved.len() == points.len() => saved[t[k]],
            1 => common.unwrap_or(flat),
            _ => saved[i],
        };
        let own: [[f64; 3]; 3] = std::array::from_fn(|k| if usable(of_corner(k)) { of_corner(k) } else { flat });
        // A facet without area and without a normal draws nothing.
        if !own.iter().all(|n| usable(*n)) {
            continue;
        }
        let base = corners.len() as u32;
        corners.extend([a, b, c]);
        normals.extend(own);
        triangles.push([base, base + 1, base + 2]);
    }
    Ok((corners, normals, triangles))
}
fn transform(p: &mut Primitive, m: [[f64; 4]; 4]) -> Result<()> {
    let a = [m[0][0], m[1][0], m[2][0]];
    let b = [m[0][1], m[1][1], m[2][1]];
    let c = [m[0][2], m[1][2], m[2][2]];
    let cp = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let bc = cp(b, c);
    let ca = cp(c, a);
    let ab = cp(a, b);
    let det = (0..3).map(|i| a[i] * bc[i]).sum::<f64>();
    ensure!(
        det.is_finite() && det.abs() > 1e-12,
        "singular graphics transform"
    );
    for v in &mut p.vertices {
        let old = *v;
        *v = std::array::from_fn(|i| m[i][3] + (0..3).map(|j| m[i][j] * old[j]).sum::<f64>());
        ensure!(
            v.iter().all(|x| x.is_finite()),
            "nonfinite transformed vertex"
        )
    }
    for n in &mut p.normals {
        let old = *n;
        *n = std::array::from_fn(|i| (bc[i] * old[0] + ca[i] * old[1] + ab[i] * old[2]) / det);
        let len = n.iter().map(|v| v * v).sum::<f64>().sqrt();
        ensure!(len > 1e-12 && len.is_finite(), "invalid transformed normal");
        for v in n {
            *v /= len
        }
    }
    if det < 0. {
        for t in &mut p.triangles {
            t.swap(1, 2)
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled(rings: &[Vec<[f64; 2]>], us: &[f64], vs: &[f64]) -> (Vec<[f64; 2]>, Vec<[u32; 3]>, f64) {
        let (points, triangles) = fill_rings(rings, us, vs).unwrap();
        let mut total = 0.;
        for t in &triangles {
            let doubled = cross(points[t[0] as usize], points[t[1] as usize], points[t[2] as usize]);
            assert!(doubled > 0., "clockwise triangle");
            total += doubled / 2.;
        }
        (points, triangles, total)
    }

    #[test]
    fn a_hole_stays_open_whatever_way_it_is_drawn() {
        let outer = vec![[0., 0.], [10., 0.], [10., 6.], [0., 6.]];
        let mut hole = vec![[3., 2.], [5., 1.], [7., 3.], [5., 5.]];
        for _ in 0..2 {
            let rings = [outer.clone(), hole.clone()];
            let (points, triangles, total) = filled(&rings, &[0., 2.5, 5., 7.5, 10.], &[0., 3., 6.]);
            assert!((total - (60. - area(&hole).abs())).abs() < 1e-9, "{total}");
            for t in &triangles {
                let c = std::array::from_fn(|k| t.iter().map(|i| points[*i as usize][k]).sum::<f64>() / 3.);
                assert!(!inside(c, &hole), "triangle in the hole at {c:?}");
            }
            hole.reverse();
        }
    }

    #[test]
    fn an_outline_that_crosses_itself_is_cut_into_its_loops() {
        // Snowdon Architectural, panel 1446617: the last edge crosses the slanted one at x = 0.
        let ring = [[0., 0.], [0.1, 0.], [0.1, -0.2], [-1.1, -0.2], [-1.1, -2.4], [0., -2.4]];
        let loops = split_at_crossings(&ring);
        assert_eq!(loops.len(), 2);
        let areas: Vec<f64> = loops.iter().map(|r| area(r).abs()).collect();
        assert!((areas[0] - 0.02).abs() < 1e-12 && (areas[1] - 2.42).abs() < 1e-12, "{areas:?}");
        assert!(fill_rings(&[ring.to_vec()], &[-1.1, 0.1], &[-2.4, 0.]).is_err());
        let (points, triangles) = fill_rings(&loops, &[-1.1, 0.1], &[-2.4, 0.]).unwrap();
        let total: f64 = triangles.iter().map(|t| cross(points[t[0] as usize], points[t[1] as usize], points[t[2] as usize]) / 2.).sum();
        assert!((total - 2.44).abs() < 1e-9, "{total}");
        assert_eq!(split_at_crossings(&[[0., 0.], [1., 0.], [1., 1.], [0., 1.]]).len(), 1);
    }

    #[test]
    fn a_concave_trim_keeps_its_area_and_the_grid_rows() {
        let ring = vec![[0., 0.], [8., 0.], [8., 5.], [5., 5.], [4., 1.], [3., 5.], [0., 5.]];
        let expected = area(&ring).abs();
        let (points, triangles, total) = filled(&[ring], &[0., 4., 8.], &[0., 2., 5.]);
        assert!((total - expected).abs() < 1e-9, "{total} {expected}");
        for t in &triangles {
            let v = t.map(|i| points[i as usize][1]);
            assert!(v.iter().all(|v| *v <= 2. + 1e-12) || v.iter().all(|v| *v >= 2. - 1e-12), "triangle spans a row");
        }
    }

    #[test]
    fn rings_that_cross_are_refused() {
        let a = vec![[0., 0.], [4., 0.], [4., 4.], [0., 4.]];
        let b = vec![[2., 1.], [6., 1.], [6., 3.], [2., 3.]];
        assert!(fill_rings(&[a, b], &[0., 6.], &[0., 4.]).is_err());
    }

    #[test]
    fn a_polymesh_of_more_than_32767_points_keeps_every_facet() {
        let mut points = vec![serde_json::json!([0., 0., 0.]); 40_000];
        points[39_998] = serde_json::json!([1., 0., 0.]);
        points[39_999] = serde_json::json!([0., 1., 0.]);
        let mesh = |last: i64| serde_json::json!({
            "m_pointsArr": points, "m_facetsArr": [[0, 39_998 - 65_536, last]], "m_normalsArr": [], "m_normalsFlag": 0,
        });
        let (corners, _, triangles) = facets(&mesh(39_999 - 65_536)).unwrap();
        assert_eq!((corners, triangles.len()), (vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], 1));
        assert!(facets(&mesh(-1)).is_err(), "65,535 is not a point of this mesh");
    }

    #[test]
    fn a_polymesh_takes_its_normals_from_points_facets_or_the_face() {
        let points = serde_json::json!([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 0.]]);
        let mesh = |flag: u64, normals: serde_json::Value| serde_json::json!({
            "m_pointsArr": points, "m_facetsArr": [[0, 1, 2], [0, 2, 3]], "m_normalsArr": normals,
            "m_normalsFlag": flag, "m_commonNormal": [0., 0., 1.],
        });
        // FacetedTopology45, the keystones of Snowdon Facades: one normal for each point.
        let (corners, normals, triangles) = facets(&mesh(0, serde_json::json!(
            [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [-1., 0., 0.], [0., 0., 1.]]))).unwrap();
        assert_eq!(corners.len(), 6);
        assert_eq!(triangles, vec![[0, 1, 2], [3, 4, 5]]);
        assert_eq!(normals[1], [0., 1., 0.]);
        assert_eq!(normals[5], [-1., 0., 0.]);
        // FacetedTopology8, the trees: one for each facet.
        let (_, normals, _) = facets(&mesh(2, serde_json::json!([[0., 0., 1.], [0., 1., 0.]]))).unwrap();
        assert_eq!(normals[3], [0., 1., 0.]);
        assert_eq!(facets(&mesh(1, serde_json::json!([]))).unwrap().1, vec![[0., 0., 1.]; 6]);
        assert_eq!(facets(&mesh(0, serde_json::json!([]))).unwrap().1, vec![[0., 0., 1.]; 6]);
        assert!(facets(&mesh(2, serde_json::json!([[0., 0., 1.]]))).is_err());
    }

    #[test]
    fn rings_that_touch_are_not_nested_and_a_corner_notch_is() {
        let square = |u: [f64; 2], v: [f64; 2]| vec![[u[0], v[0]], [u[1], v[0]], [u[1], v[1]], [u[0], v[1]]];
        let l_shape = [[0., 0.], [11., 0.], [11., 2.], [7., 2.], [7., 0.5], [1., 0.5], [1., 2.], [0., 2.]];
        // Golden Nugget 2095986: the second ring fills the notch of the first.
        assert!(!within(&square([1., 7.], [0.5, 2.]), &l_shape));
        assert!(within(&square([0., 7.], [0., 0.4]), &l_shape));
        assert!(!within(&l_shape, &square([0., 7.], [0., 0.4])));
        let (_, _, total) = filled(&[square([0., 4.], [0., 4.]), square([0., 1.], [0., 1.])], &[0., 4.], &[0., 4.]);
        assert!((total - 15.).abs() < 1e-9, "{total}");
    }

    #[test]
    fn faces_from_before_a_cut_are_not_part_of_the_solid() {
        // Column 844360: face 17 as modelled, face 858 after the wall cut it.
        let face = |flags: u64| serde_json::json!({ "m_GInfo": { "m_flags": flags } });
        assert!(!in_result(&face(0x8204)));
        assert!(in_result(&face(0x88204)) && in_result(&face(0x88004)) && in_result(&serde_json::json!({})));
    }
}