//! Bounded UV-grid meshing for decoded parametric surfaces.

use crate::native_saved_mesh::PointerIndex;
use crate::native_parameters::ObjectGraph;
use crate::native_parametric_surface::ParametricSurface;
use crate::native_saved_mesh::FaceMesh;
use anyhow::{Context, Result, ensure};

#[derive(Debug, Clone)]
pub struct ParametricMesh {
    pub vertices: Vec<[f64; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}
fn uv_point(v: &serde_json::Value) -> Result<[f64; 2]> {
    let a = v.as_array().context("UV array")?;
    ensure!(a.len() == 2, "UV dimension");
    let p = [
        a[0].as_f64().context("UV number")?,
        a[1].as_f64().context("UV number")?,
    ];
    ensure!(p.iter().all(|x| x.is_finite()), "nonfinite UV");
    Ok(p)
}

pub(crate) struct FaceGrid {
    pub surface: ParametricSurface,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub trim: Vec<[f64; 2]>,
    pub bounds: [[f64; 2]; 2],
    /// The ordered trim rings when the trim is not one UV rectangle, else empty.
    pub rings: Vec<Vec<[f64; 2]>>,
    /// The rings are filled in columns of v instead of u.
    pub along_v: bool,
}

// Only complete rectangular boundaries (including analytic collapsed poles)
// are accepted. Merely lying on the rectangle's perimeter is insufficient.
fn ruled_surface_component(
    g: &ObjectGraph,
    index: &PointerIndex<'_>,
    start_face: usize,
) -> Result<std::collections::BTreeSet<usize>> {
    // The saved graph does not consistently materialize Edge -> Face pointer
    // records in g.edges.  Resolve the authoritative m_pFace pair on each
    // Edge instead; pointer() also covers token-only references.  Malformed
    // disconnected edges are ignored while building this component index so
    // they cannot taint an otherwise resolvable ruled-surface component.
    let mut adjacency: std::collections::BTreeMap<usize, std::collections::BTreeSet<usize>> =
        std::collections::BTreeMap::new();
    let mut invalid_by_face = std::collections::BTreeSet::new();
    for (edge_index, edge) in g
        .objects
        .iter()
        .enumerate()
        .filter(|(_, object)| object.class_name == "Edge")
    {
        let Some(faces) = edge
            .fields
            .get("m_pFace")
            .and_then(|value| value.as_array())
        else {
            continue;
        };
        let resolved = faces
            .iter()
            .map(|value| {
                index.resolve(edge_index, value)
                    .ok()
                    .flatten()
            })
            .collect::<Vec<_>>();
        let valid_faces = resolved
            .iter()
            .filter_map(|target| *target)
            .filter(|target| {
                g.objects
                    .get(*target)
                    .is_some_and(|object| object.class_name == "Face")
            })
            .collect::<Vec<_>>();
        // T119: an Edge linked to no loop (both m_next null; the four wire edges of a round footing's
        // side face carry one face and a null) bounds nothing; it must not taint the component.
        let disconnected = edge.fields.get("m_next").and_then(|value| value.as_array()).is_some_and(|links| {
            links.iter().all(|link| index.resolve(edge_index, link).ok().flatten().is_none())
        });
        if disconnected {
            continue;
        }
        if faces.len() != 2 || valid_faces.len() != 2 {
            invalid_by_face.extend(valid_faces);
            continue;
        }
        let first = valid_faces[0];
        let second = valid_faces[1];
        adjacency.entry(first).or_default().insert(second);
        adjacency.entry(second).or_default().insert(first);
    }
    let mut component = std::collections::BTreeSet::from([start_face]);
    let mut queue = std::collections::VecDeque::from([start_face]);
    while let Some(face) = queue.pop_front() {
        for &other_face in adjacency.get(&face).into_iter().flatten() {
            if component.insert(other_face) {
                queue.push_back(other_face);
            }
        }
    }
    if let Some(face) = component.iter().find(|face| invalid_by_face.contains(face)) {
        anyhow::bail!("malformed ruled-surface edge is connected to face {face}");
    }
    Ok(component)
}

/// The saved edges of one trim loop, as UV points on `fi`'s side, in loop order.
fn trim_segments(g: &ObjectGraph, index: &PointerIndex<'_>, fi: usize, li: usize, surface: &ParametricSurface) -> Result<Vec<Vec<[f64; 2]>>> {
    let l = &g.objects[li];
    ensure!(
        ["EdgeLoop", "EdgeLoopWithChainEnvelopes"].contains(&l.class_name.as_str()),
        "unsupported trim loop"
    );
    ensure!(l.fields["m_open"] == false, "open trim loop");
    ensure!(
        index.resolve(li, &l.fields["m_pFace"])? == Some(fi),
        "loop owner mismatch"
    );
    let mut cur = index.resolve(li, &l.fields["m_next"])?.context("empty trim")?;
    let mut seen = std::collections::BTreeSet::new();
    let mut segments = Vec::new();
    while cur != li {
        ensure!(seen.insert(cur), "trim edge cycle");
        let e = &g.objects[cur];
        ensure!(e.class_name == "Edge", "nonedge trim member");
        let faces = e.fields["m_pFace"].as_array().context("edge face pair")?;
        ensure!(faces.len() == 2, "edge face pair length");
        let mut side = None;
        for (i, p) in faces.iter().enumerate() {
            if index.resolve(cur, p)? == Some(fi) {
                ensure!(side.is_none(), "ambiguous face side");
                side = Some(i);
            }
        }
        let side = side.context("edge does not belong to face")?;
        let ends = e.fields["m_firstAndLastEdgePnts"]
            .as_array()
            .context("edge endpoints")?;
        ensure!(ends.len() == 2, "edge endpoint count");
        let mut points = vec![uv_point(&ends[0]["uv"][side])?];
        for p in e.fields["m_interiorEdgePnts"]
            .as_array()
            .context("edge interior points")?
        {
            points.push(uv_point(&p["uv"][side])?);
        }
        points.push(uv_point(&ends[1]["uv"][side])?);
        segments.push(points);
        cur = index.resolve(cur, &e.fields["m_next"][side])?.context("null trim next")?;
    }
    ensure!(segments.len() >= 2, "too few parametric edges");
    ensure!(
        segments.iter().all(|s: &Vec<_>| !s.is_empty()),
        "empty parametric edge"
    );
    let env = surface.bounds();
    for segment in &mut segments {
        for p in segment {
            for k in 0..2 {
                ensure!(
                    p[k] >= env[0][k] - VERTEX_TOLERANCE && p[k] <= env[1][k] + VERTEX_TOLERANCE,
                    "trim outside surface envelope"
                );
                p[k] = p[k].clamp(env[0][k], env[1][k]);
            }
        }
    }
    Ok(segments)
}

/// Revit's `Application.VertexTolerance` in feet: two points closer than this are one vertex.
pub(crate) const VERTEX_TOLERANCE: f64 = 0.0005233832795;

/// Revit's `Application.ShortCurveTolerance` in feet (1/32 inch and a little): no shorter edge exists.
pub(crate) const SHORT_CURVE_TOLERANCE: f64 = 0.00256026455729167;

/// Which end of the next edge continues a loop, from the distances to its first and last point: false = first, true =
/// last. An exact meeting wins; saved edges cut by another face can miss each other by less than the vertex tolerance.
pub(crate) fn joining_end(first: f64, last: f64) -> Option<bool> {
    if first < 1e-7 {
        Some(false)
    } else if last < 1e-7 {
        Some(true)
    } else {
        (first.min(last) < VERTEX_TOLERANCE).then_some(last < first)
    }
}

/// One loop's edges joined end to end; neighbouring ends must be the same point of the surface.
fn trim_ring(segments: &[Vec<[f64; 2]>], surface: &ParametricSurface) -> Result<Vec<[f64; 2]>> {
    for reverse in [false, true] {
        let mut out = segments[0].clone();
        if reverse {
            out.reverse();
        }
        let mut valid = true;
        for seg in &segments[1..] {
            let last = *out.last().context("empty trim polygon")?;
            let p = surface.evaluate(last[0], last[1])?;
            let (a, b) = (seg[0], seg[seg.len() - 1]);
            // At a pole or a seam two edges meet in one point of the surface with two UV points: both are corners of the
            // trim, only the same UV point is written once.
            let from = |end: [f64; 2]| usize::from((end[0] - last[0]).hypot(end[1] - last[1]) < 0.01);
            match joining_end(distance(p, surface.evaluate(a[0], a[1])?), distance(p, surface.evaluate(b[0], b[1])?)) {
                Some(false) => out.extend(seg.iter().skip(from(a)).copied()),
                Some(true) => out.extend(seg.iter().rev().skip(from(b)).copied()),
                None => {
                    valid = false;
                    break;
                }
            }
        }
        if valid && out.len() >= 3 {
            return Ok(out);
        }
    }
    anyhow::bail!("disconnected parametric trim polygon")
}

/// Every side of the trim's rectangle is covered once from end to end, or is a single point of the surface.
fn covers_rectangle(sides: &mut [Vec<[f64; 2]>; 4], min: [f64; 2], max: [f64; 2], surface: &ParametricSurface) -> Result<()> {
    for (side, intervals) in sides.iter_mut().enumerate() {
        let axis = if side % 2 == 0 { 0 } else { 1 };
        if intervals.is_empty() {
            // A revolution's horizontal UV edge can collapse to a pole. The
            // half-turn distance is exactly twice the profile's radial norm.
            // So can a ruled surface's side that is a point.
            ensure!(axis == 0, "missing rectangular trim side");
            let v = if side == 0 { min[1] } else { max[1] };
            let a = surface.evaluate(min[0], v)?;
            let b = surface.evaluate((min[0] + max[0]) * 0.5, v)?;
            let c = surface.evaluate(max[0], v)?;
            ensure!(
                distance(a, b) < 1e-9 && distance(a, c) < 1e-9,
                "missing noncollapsed trim side"
            );
            continue;
        }
        intervals.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let mut end = min[axis];
        for p in intervals {
            ensure!(
                (p[0] - end).abs() < 1e-7,
                "overlapping or incomplete trim perimeter"
            );
            end = p[1];
        }
        ensure!((end - max[axis]).abs() < 1e-7, "incomplete trim perimeter");
    }
    Ok(())
}

pub(crate) fn face_grid(g: &ObjectGraph, index: &PointerIndex<'_>, fi: usize) -> Result<FaceGrid> {
    use crate::native_parametric_surface::Curve;
    let f = g.objects.get(fi).context("face index")?;
    ensure!(f.class_name == "Face", "not Face");
    // T119: a face region (Revit split-face / paint region) only subdivides the face for colouring; the outer
    // loop still bounds the whole face, so the face is meshed whole.
    ensure!(f.fields["m_faceRegions"].as_array().is_some(), "face regions need subdivision");
    let si = index.resolve(fi, &f.fields["m_pSurf"])?.context("face surface")?;
    let surface = ParametricSurface::read(g, si)?;
    let li = index.resolve(fi, &f.fields["m_pFirstLoop"])?.context("face loop")?;
    let segments = trim_segments(g, index, fi, li, &surface)?;
    let mut others = Vec::new();
    let mut listed = std::collections::BTreeSet::from([li]);
    let mut next = index.resolve(li, &g.objects[li].fields["m_nextLoop"])?;
    while let Some(other) = next {
        ensure!(listed.insert(other), "trim loop list cycle");
        others.push(trim_segments(g, index, fi, other, &surface)?);
        next = index.resolve(other, &g.objects[other].fields["m_nextLoop"])?;
    }
    let mut closes = false;
    for reverse in [false, true] {
        let first = if reverse {
            *segments[0].last().unwrap()
        } else {
            segments[0][0]
        };
        let mut last = if reverse {
            segments[0][0]
        } else {
            *segments[0].last().unwrap()
        };
        let mut valid = true;
        for seg in &segments[1..] {
            let p = surface.evaluate(last[0], last[1])?;
            let a = seg[0];
            let b = *seg.last().unwrap();
            match joining_end(distance(p, surface.evaluate(a[0], a[1])?), distance(p, surface.evaluate(b[0], b[1])?)) {
                Some(false) => last = b,
                Some(true) => last = a,
                None => {
                    valid = false;
                    break;
                }
            }
        }
        if valid
            && distance(
                surface.evaluate(first[0], first[1])?,
                surface.evaluate(last[0], last[1])?,
            ) < VERTEX_TOLERANCE
        {
            closes = true;
            break;
        }
    }
    ensure!(closes, "disconnected parametric trim in model coordinates");
    let trim = segments.iter().chain(others.iter().flatten()).flatten().copied().collect::<Vec<_>>();
    let min = std::array::from_fn(|k| trim.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min));
    let max = std::array::from_fn(|k| trim.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max));
    ensure!(
        max[0] > min[0] && max[1] > min[1],
        "degenerate parametric domain"
    );
    let mut rectangular = others.is_empty();
    let mut sides: [Vec<[f64; 2]>; 4] = std::array::from_fn(|_| Vec::new());
    for seg in &segments {
        for pair in seg.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if (a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12 {
                continue;
            }
            let (side, axis) = if (a[1] - min[1]).abs() < 1e-7 && (b[1] - min[1]).abs() < 1e-7 {
                (0, 0)
            } else if (a[0] - max[0]).abs() < 1e-7 && (b[0] - max[0]).abs() < 1e-7 {
                (1, 1)
            } else if (a[1] - max[1]).abs() < 1e-7 && (b[1] - max[1]).abs() < 1e-7 {
                (2, 0)
            } else if (a[0] - min[0]).abs() < 1e-7 && (b[0] - min[0]).abs() < 1e-7 {
                (3, 1)
            } else {
                rectangular = false;
                continue;
            };
            sides[side].push([a[axis].min(b[axis]), a[axis].max(b[axis])]);
        }
    }
    // Sides that do not cover the rectangle once each (an edge folded back on itself, a cut corner) are a polygon.
    let whole = if rectangular { covers_rectangle(&mut sides, min, max, &surface) } else { Ok(()) };
    let mut rings = Vec::new();
    if !rectangular || whole.is_err() {
        let ring = trim_ring(&segments, &surface);
        rings.push(if rectangular { ring.or(whole.map(|()| Vec::new()))? } else { ring? });
        for other in &others {
            rings.push(trim_ring(other, &surface)?);
        }
    }
    const CHORD: f64 = 0.001;
    let length = |p: [f64; 3]| p.iter().map(|x| x * x).sum::<f64>().sqrt();
    let angular = |r: f64| {
        (4. * (CHORD / (2. * r.max(CHORD))).min(1.).sqrt().asin()).min(std::f64::consts::FRAC_PI_2)
    };
    let mut lines: [Vec<f64>; 2] = Default::default();
    let (du, dv) = match &surface {
        ParametricSurface::HermiteSurf { us, vs, nodes, .. } => {
            lines = ParametricSurface::spline_axes(us, vs, nodes, CHORD);
            (f64::INFINITY, f64::INFINITY)
        }
        ParametricSurface::SurfRev { profile, .. } => match profile {
            Curve::Line {
                origin, direction, ..
            } => {
                let radius = [min[1], max[1]]
                    .into_iter()
                    .map(|v| (origin[0] + v * direction[0]).hypot(origin[1] + v * direction[1]))
                    .fold(0., f64::max);
                (angular(radius), 1. / length(*direction))
            }
            Curve::Hermite { nodes, range } => (
                angular(nodes.iter().map(|n| n.1[0].hypot(n.1[1])).fold(0., f64::max)),
                (range[1] - range[0]) / Curve::spline_pieces(nodes, *range, CHORD),
            ),
            Curve::Arc { center, radius, radius_y, .. } => (
                angular(center[0].hypot(center[1]) + 2. * radius.max(*radius_y)),
                angular(radius.max(*radius_y)),
            ),
        },
        ParametricSurface::RuledSurf { .. } => {
            // A shared normalized grid across ruled patches preserves their
            // common straight generator edges even when profile lengths differ.
            let mut n = 1.0_f64;
            let mut across = 1.0_f64;
            let component = ruled_surface_component(g, index, fi)?;
            for i in component.into_iter().filter(|i| {
                g.objects
                    .get(*i)
                    .and_then(|face| face.fields.get("m_pSurf"))
                    .is_some()
            }) {
                let Some(surface_index) =
                    index.resolve(i, &g.objects[i].fields["m_pSurf"])?
                else {
                    continue;
                };
                if g.objects[surface_index].class_name != "RuledSurf" {
                    continue;
                }
                let s = ParametricSurface::read(g, surface_index)?;
                // T117: a RuledSurf between two arcs (a round foundation's side) is gridded by its
                // angular step, as the SurfRev arc above, instead of failing "curvature policy".
                if let ParametricSurface::RuledSurf { profile1, profile2, .. } = &s {
                    if matches!(profile1, Curve::Arc { .. } | Curve::Hermite { .. })
                        || matches!(profile2, Curve::Arc { .. } | Curve::Hermite { .. })
                    {
                        let mut pieces = 1.0_f64;
                        for profile in [profile1, profile2] {
                            pieces = pieces.max(match profile {
                                Curve::Arc { radius, radius_y, range, .. } => ((range[1] - range[0]).abs() / angular(radius.max(*radius_y))).ceil(),
                                Curve::Hermite { nodes, range } => Curve::spline_pieces(nodes, *range, CHORD),
                                Curve::Line { direction, range, .. } => {
                                    length(std::array::from_fn(|k| direction[k] * (range[1] - range[0]))).ceil()
                                }
                            });
                        }
                        n = n.max(pieces);
                        // From one profile to the other the surface is straight: only its twist needs cuts, and a cell of a
                        // bilinear patch leaves its corners' plane by a quarter of the twist across it. Profiles of unlike
                        // shape (a line and an arc) would ask for more than the curve itself; the curve's count is enough.
                        across = across.max((s.ruled_twist() / (4. * CHORD * pieces)).ceil().min(pieces));
                        continue;
                    }
                }
                let ParametricSurface::RuledSurf {
                    profile1:
                        Curve::Line {
                            direction: a,
                            range: ra,
                            ..
                        },
                    profile2:
                        Curve::Line {
                            direction: b,
                            range: rb,
                            ..
                        },
                    ..
                } = s
                else {
                    anyhow::bail!("nonlinear ruled profiles need a curvature policy")
                };
                let da = std::array::from_fn(|k| a[k] * (ra[1] - ra[0]));
                let db = std::array::from_fn(|k| b[k] * (rb[1] - rb[0]));
                let mixed = length(std::array::from_fn(|k| da[k] - db[k]));
                let pieces = (mixed / CHORD)
                    .sqrt()
                    .ceil()
                    .max(length(da).ceil())
                    .max(length(db).ceil());
                n = n.max(pieces);
                across = across.max(pieces);
            }
            (1. / n, 1. / across)
        }
    };
    let axis = |k: usize, step: f64, with_trim: bool| -> Result<Vec<f64>> {
        let count = ((max[k] - min[k]) / step).ceil().max(1.);
        ensure!(
            count.is_finite() && count <= 10000.,
            "parametric axis budget exceeded"
        );
        let count = count as usize;
        let mut a = (0..=count)
            .map(|i| min[k] + (max[k] - min[k]) * i as f64 / count as f64)
            .collect::<Vec<_>>();
        if with_trim {
            a.extend(trim.iter().map(|p| p[k]));
        }
        a.extend(lines[k].iter().filter(|t| **t > min[k] && **t < max[k]));
        a.sort_by(f64::total_cmp);
        a.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        Ok(a)
    };
    let (mut u, mut v) = (axis(0, du, true)?, axis(1, dv, true)?);
    let mut along_v = false;
    if !rings.is_empty() {
        // Every ring point starts a column, so only the columns need the trim values: the direction with fewer cells wins.
        let (bare_u, bare_v) = (axis(0, du, false)?, axis(1, dv, false)?);
        along_v = v.len() * bare_u.len() < u.len() * bare_v.len();
        if along_v {
            u = bare_u;
        } else {
            v = bare_v;
        }
    }
    Ok(FaceGrid {
        u,
        v,
        along_v,
        surface,
        trim,
        bounds: [min, max],
        rings,
    })
}

pub(crate) fn face(g: &ObjectGraph, index: &PointerIndex<'_>, fi: usize) -> Result<FaceMesh> {
    let grid = face_grid(g, index, fi)?;
    let f = &g.objects[fi];
    let flags = f.fields["m_faceFlags_v9"].as_u64().context("face flags")?;
    if !grid.rings.is_empty() {
        let fill = crate::native_saved_mesh::fill_rings;
        let (uvs, mut triangles) = if grid.along_v {
            let turned: Vec<Vec<_>> = grid.rings.iter().map(|r| r.iter().map(|p| [p[1], p[0]]).collect()).collect();
            let (points, triangles) = fill(&turned, &grid.v, &grid.u)?;
            (points.iter().map(|p| [p[1], p[0]]).collect(), triangles.iter().map(|t| [t[0], t[2], t[1]]).collect())
        } else {
            fill(&grid.rings, &grid.u, &grid.v)?
        };
        let orient = flags & 2 == 0;
        if grid.surface.orientation() != orient {
            for t in &mut triangles {
                t.swap(1, 2);
            }
        }
        let mut vertices = Vec::new();
        let mut normals = Vec::new();
        for uv in uvs {
            vertices.push(grid.surface.evaluate(uv[0], uv[1])?);
            let n = grid.surface.normal(uv[0], uv[1])?;
            normals.push(if orient { n } else { n.map(|v| -v) });
        }
        return Ok(FaceMesh {
            face_index: fi,
            face_tag: f.fields["m_GInfo"]["m_tag"].as_i64().unwrap_or(-1),
            render_style_id: crate::native_metadata::identifier(&f.fields["m_renderStyleId"])?,
            normal: normals[0],
            vertices,
            normals,
            triangles,
            analytic_surface: None,
            trim_uv: grid.trim,
        });
    }
    let mesh = tessellate_uv(
        &grid.surface,
        &grid.u,
        &grid.v,
        grid.bounds,
        flags & 2 == 0,
        2_000_000,
    )?;
    Ok(FaceMesh {
        face_index: fi,
        face_tag: f.fields["m_GInfo"]["m_tag"].as_i64().unwrap_or(-1),
        render_style_id: crate::native_metadata::identifier(&f.fields["m_renderStyleId"])?,
        normal: mesh.normals[0],
        vertices: mesh.vertices,
        normals: mesh.normals,
        triangles: mesh.triangles,
        analytic_surface: None,
        trim_uv: grid.trim,
    })
}

pub fn tessellate(
    surface: &ParametricSurface,
    u_segments: usize,
    v_segments: usize,
    max_vertices: usize,
) -> Result<ParametricMesh> {
    ensure!(
        u_segments > 0 && v_segments > 0 && max_vertices > 3 && max_vertices <= u32::MAX as usize,
        "invalid parametric mesh budget"
    );
    let e = surface.bounds();
    let u_count = u_segments
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("U grid overflow"))?;
    let v_count = v_segments
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("V grid overflow"))?;
    let grid_count = u_count
        .checked_mul(v_count)
        .ok_or_else(|| anyhow::anyhow!("parametric mesh vertex count overflow"))?;
    ensure!(
        grid_count <= max_vertices,
        "parametric mesh vertex budget exceeded"
    );
    ensure!(
        grid_count <= u32::MAX as usize,
        "parametric mesh exceeds index range"
    );
    let mut us = Vec::with_capacity(u_count);
    let mut vs = Vec::with_capacity(v_count);
    for i in 0..=u_segments {
        us.push(e[0][0] + (e[1][0] - e[0][0]) * (i as f64 / u_segments as f64));
    }
    for j in 0..=v_segments {
        vs.push(e[0][1] + (e[1][1] - e[0][1]) * (j as f64 / v_segments as f64));
    }
    tessellate_uv(surface, &us, &vs, e, true, max_vertices)
}

pub fn tessellate_uv(
    surface: &ParametricSurface,
    u_knots: &[f64],
    v_knots: &[f64],
    trim: [[f64; 2]; 2],
    orient: bool,
    max_vertices: usize,
) -> Result<ParametricMesh> {
    ensure!(
        u_knots.len() >= 2
            && v_knots.len() >= 2
            && max_vertices > 3
            && max_vertices <= u32::MAX as usize,
        "invalid parametric mesh budget"
    );
    ensure!(
        u_knots.iter().all(|x| x.is_finite())
            && v_knots.iter().all(|x| x.is_finite())
            && u_knots.windows(2).all(|w| w[1] > w[0])
            && v_knots.windows(2).all(|w| w[1] > w[0]),
        "knots must be finite and strictly increasing"
    );
    ensure!(
        trim.iter().flatten().all(|x| x.is_finite())
            && trim[1][0] > trim[0][0]
            && trim[1][1] > trim[0][1],
        "invalid trim rectangle"
    );
    let bounds = surface.bounds();
    ensure!(
        trim[0][0] >= bounds[0][0]
            && trim[1][0] <= bounds[1][0]
            && trim[0][1] >= bounds[0][1]
            && trim[1][1] <= bounds[1][1],
        "trim outside surface envelope"
    );
    ensure!(
        u_knots.first().unwrap() >= &trim[0][0]
            && u_knots.last().unwrap() <= &trim[1][0]
            && v_knots.first().unwrap() >= &trim[0][1]
            && v_knots.last().unwrap() <= &trim[1][1],
        "knots outside trim rectangle"
    );
    let count = u_knots
        .len()
        .checked_mul(v_knots.len())
        .ok_or_else(|| anyhow::anyhow!("parametric mesh vertex count overflow"))?;
    ensure!(
        count <= max_vertices && count <= u32::MAX as usize,
        "parametric mesh vertex budget exceeded"
    );
    let mut vertices = Vec::with_capacity(count);
    let mut normals = Vec::with_capacity(count);
    for &v in v_knots {
        for &u in u_knots {
            vertices.push(surface.evaluate(u, v)?);
            let mut n = surface.normal(u, v)?;
            if !orient {
                for value in &mut n {
                    *value = -*value;
                }
            }
            normals.push(n);
        }
    }
    let cells = u_knots
        .len()
        .checked_sub(1)
        .unwrap()
        .checked_mul(v_knots.len().checked_sub(1).unwrap())
        .ok_or_else(|| anyhow::anyhow!("parametric mesh cell count overflow"))?;
    let mut triangles = Vec::with_capacity(
        cells
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("parametric triangle count overflow"))?,
    );
    let surface_orient = surface.orientation();
    let winding = surface_orient == orient;
    let stride = u_knots.len();
    for j in 0..v_knots.len() - 1 {
        for i in 0..u_knots.len() - 1 {
            let a = (j * stride + i) as u32;
            let b = a + 1;
            let c = ((j + 1) * stride + i + 1) as u32;
            let d = ((j + 1) * stride + i) as u32;
            let area = |x: u32, y: u32, z: u32| {
                let p = vertices[x as usize];
                let q = vertices[y as usize];
                let r = vertices[z as usize];
                let u = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let v = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
                (u[1] * v[2] - u[2] * v[1])
                    .hypot((u[2] * v[0] - u[0] * v[2]).hypot(u[0] * v[1] - u[1] * v[0]))
            };
            // A sweep that turns back on itself has flat triangles: they show nothing, the rest of the face does.
            for [x, y, z] in [[a, b, c], [a, c, d]] {
                if area(x, y, z) > 1e-12 {
                    triangles.push(if winding { [x, y, z] } else { [x, z, y] });
                }
            }
        }
    }
    ensure!(
        !triangles.is_empty(),
        "parametric surface produced no triangles"
    );
    Ok(ParametricMesh {
        vertices,
        normals,
        triangles,
    })
}

#[cfg(test)]
mod tests {
    use super::joining_end;

    #[test]
    fn a_loop_continues_at_the_nearest_end_within_the_vertex_tolerance() {
        assert_eq!(joining_end(0., 0.), Some(false));
        assert_eq!(joining_end(3., 0.), Some(true));
        assert_eq!(joining_end(3., 2e-5), Some(true));
        assert_eq!(joining_end(4e-4, 2e-5), Some(true));
        assert_eq!(joining_end(3., 1e-3), None);
    }

    #[test]
    fn a_trim_through_a_pole_keeps_both_of_its_corners() {
        // Snowdon Facades 810064: a half dome whose side edges u = 0 and u = pi meet in the pole v = -pi/2.
        use super::{ParametricSurface, trim_ring};
        use crate::native_parametric_surface::Curve;
        use std::f64::consts::{FRAC_PI_2, PI};
        let surface = ParametricSurface::SurfRev {
            center: [0.; 3], x: [1., 0., 0.], y: [0., 1., 0.], z: [0., 0., 1.], envelope: [[0., -FRAC_PI_2], [PI, 0.]], orient: true,
            profile: Curve::Arc { center: [0.; 3], x: [1., 0., 0.], y: [0., 0., 1.], radius: 1., radius_y: 1., range: [-FRAC_PI_2, 0.] },
        };
        let ring = trim_ring(&[
            vec![[0., 0.], [0., -FRAC_PI_2]], vec![[PI, -FRAC_PI_2], [PI, 0.]], vec![[PI, 0.], [2., -1.], [0., 0.]],
        ], &surface).unwrap();
        assert!(ring.contains(&[0., -FRAC_PI_2]) && ring.contains(&[PI, -FRAC_PI_2]), "{ring:?}");
        assert_eq!(ring.iter().filter(|p| **p == [PI, 0.]).count(), 1);
    }
}