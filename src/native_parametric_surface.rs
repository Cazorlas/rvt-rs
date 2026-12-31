//! Typed evaluators for the non-planar surfaces observed in saved graphs.

use crate::native_parameters::ObjectGraph;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

pub type Point = [f64; 3];
fn p(v: &Value, n: &str) -> Result<Point> {
    let a = v
        .as_array()
        .with_context(|| format!("{n} must be an array"))?;
    ensure!(a.len() == 3, "{n} must have three coordinates");
    let r = [
        a[0].as_f64().context("coordinate")?,
        a[1].as_f64().context("coordinate")?,
        a[2].as_f64().context("coordinate")?,
    ];
    ensure!(
        r.iter().all(|x| x.is_finite()),
        "{n} has nonfinite coordinate"
    );
    Ok(r)
}
fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn add(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: Point, s: f64) -> Point {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn len(a: Point) -> f64 {
    dot(a, a).sqrt()
}
fn range(v: &Value, n: &str) -> Result<[f64; 2]> {
    let a = v
        .as_array()
        .with_context(|| format!("{n} must be an array"))?;
    ensure!(a.len() == 2, "{n} must have two values");
    let r = [
        a[0].as_f64().context("range")?,
        a[1].as_f64().context("range")?,
    ];
    ensure!(
        r.iter().all(|x| x.is_finite()) && r[1] > r[0],
        "invalid {n}"
    );
    Ok(r)
}
fn corner(v: &Value) -> Result<[f64; 2]> {
    let a = v.as_array().context("envelope corner")?;
    ensure!(a.len() == 2, "envelope corner must have two coordinates");
    let r = [
        a[0].as_f64().context("envelope coordinate")?,
        a[1].as_f64().context("envelope coordinate")?,
    ];
    ensure!(
        r.iter().all(|x| x.is_finite()),
        "nonfinite envelope coordinate"
    );
    Ok(r)
}

fn target(g: &ObjectGraph, source: usize, v: &Value) -> Result<usize> {
    crate::native_saved_mesh::pointer(g, source, v)?.context("missing surface pointer target")
}

fn basis(f: &Value) -> Result<(Point, Point, Point)> {
    let x = p(&f["m_xVec"], "surface x basis")?;
    let y = p(&f["m_yVec"], "surface y basis")?;
    let z = p(&f["m_zVec"], "surface z basis")?;
    ensure!(
        (len(x) - 1.).abs() <= 1e-6 && (len(y) - 1.).abs() <= 1e-6 && (len(z) - 1.).abs() <= 1e-6,
        "surface basis is not unit"
    );
    ensure!(
        dot(x, y).abs() <= 1e-6 && dot(x, z).abs() <= 1e-6 && dot(y, z).abs() <= 1e-6,
        "surface basis is not orthogonal"
    );
    Ok((x, y, z))
}

pub fn surface_of_revolution_point(g: &ObjectGraph, si: usize, u: f64, v: f64) -> Result<Point> {
    let surface = ParametricSurface::read(g, si)?;
    ensure!(
        matches!(surface, ParametricSurface::SurfRev { .. }),
        "not SurfRev"
    );
    surface.evaluate(u, v)
}

pub fn ruled_surface_point(g: &ObjectGraph, si: usize, u: f64, v: f64) -> Result<Point> {
    let surface = ParametricSurface::read(g, si)?;
    ensure!(
        matches!(surface, ParametricSurface::RuledSurf { .. }),
        "not RuledSurf"
    );
    surface.evaluate(u, v)
}

#[derive(Debug, Clone)]
pub enum Curve {
    /// T6: GHermiteSpline, the cubic through saved (parameter, point, d point / d parameter) nodes
    /// (floor 935216's curved edges).
    Hermite {
        nodes: Vec<(f64, Point, Point)>,
        range: [f64; 2],
    },
    Line {
        origin: Point,
        direction: Point,
        range: [f64; 2],
    },
    Arc {
        center: Point,
        x: Point,
        y: Point,
        radius: f64,
        /// Semi-axis along `y`; equal to `radius` for a circle.
        radius_y: f64,
        range: [f64; 2],
    },
}

impl Curve {
    pub fn line(origin: Point, direction: Point, range: [f64; 2]) -> Self {
        Self::Line {
            origin,
            direction,
            range,
        }
    }
    fn read(g: &ObjectGraph, i: usize) -> Result<Self> {
        let o = g.objects.get(i).context("profile object")?;
        match o.class_name.as_str() {
            "GLine" => {
                let direction = p(&o.fields["m_dirVec"], "line direction")?;
                ensure!(len(direction) > 1e-12, "singular line direction");
                Ok(Self::Line {
                    origin: p(&o.fields["m_origin"], "line origin")?,
                    direction,
                    range: range(&o.fields["m_endParams"], "line range")?,
                })
            }
            "GArc" => {
                let x = p(&o.fields["m_xVec"], "arc x basis")?;
                let y = p(&o.fields["m_yVec"], "arc y basis")?;
                let radius = o.fields["m_radius"].as_f64().context("arc radius")?;
                ensure!(
                    radius.is_finite()
                        && radius > 0.
                        && (len(x) - 1.).abs() <= 1e-6
                        && (len(y) - 1.).abs() <= 1e-6
                        && dot(x, y).abs() <= 1e-6,
                    "invalid arc basis"
                );
                Ok(Self::Arc {
                    center: p(&o.fields["m_center"], "arc center")?,
                    x,
                    y,
                    radius,
                    radius_y: radius,
                    range: range(&o.fields["m_endParams"], "arc range")?,
                })
            }
            // T115: Revit stores a circle (equal axis lengths) as a GEllipse; other axis lengths are a true ellipse,
            // center + xLen cos t X + yLen sin t Y (Revit API Ellipse; railing 1348410 of the Site sample).
            "GEllipse" => {
                let x = p(&o.fields["m_xVec"], "ellipse x basis")?;
                let y = p(&o.fields["m_yVec"], "ellipse y basis")?;
                let x_len = o.fields["m_xLen"].as_f64().context("ellipse x length")?;
                let y_len = o.fields["m_yLen"].as_f64().context("ellipse y length")?;
                ensure!(
                    x_len.is_finite()
                        && x_len > 0.
                        && y_len.is_finite()
                        && y_len > 0.
                        && (len(x) - 1.).abs() <= 1e-6
                        && (len(y) - 1.).abs() <= 1e-6
                        && dot(x, y).abs() <= 1e-6,
                    "invalid ellipse profile"
                );
                Ok(Self::Arc {
                    center: p(&o.fields["m_center"], "ellipse center")?,
                    x,
                    y,
                    radius: x_len,
                    radius_y: y_len,
                    range: range(&o.fields["m_endParams"], "ellipse range")?,
                })
            }
            "GHermiteSpline" => {
                ensure!(o.fields["m_Periodic"] == false, "periodic Hermite profile");
                let nodes = o.fields["m_NodeArray"]
                    .as_array()
                    .context("spline nodes")?
                    .iter()
                    .map(|n| {
                        Ok((
                            n["m_iParametr"].as_f64().context("spline parameter")?,
                            p(&n["m_iPoint"], "spline point")?,
                            p(&n["m_iTangent"], "spline tangent")?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let range = range(&o.fields["m_endParams"], "spline range")?;
                ensure!(
                    nodes.len() >= 2
                        && nodes.windows(2).all(|w| w[1].0 > w[0].0)
                        && range[0] >= nodes[0].0 - 1e-9
                        && range[1] <= nodes[nodes.len() - 1].0 + 1e-9,
                    "invalid spline nodes"
                );
                Ok(Self::Hermite { nodes, range })
            }
            name => bail!("unsupported parametric profile curve {name}"),
        }
    }
    /// T6: pieces needed for `chord` error: max |second derivative| (linear inside a span) * step^2 / 8.
    pub(crate) fn spline_pieces(nodes: &[(f64, Point, Point)], range: [f64; 2], chord: f64) -> f64 {
        let mut second = 0.0_f64;
        for w in nodes.windows(2) {
            let (h, a, b) = (w[1].0 - w[0].0, &w[0], &w[1]);
            for s in [0.0, 1.0] {
                let dd: Point = std::array::from_fn(|k| {
                    ((12. * s - 6.) * (a.1[k] - b.1[k]) + h * ((6. * s - 4.) * a.2[k] + (6. * s - 2.) * b.2[k])) / (h * h)
                });
                second = second.max(len(dd));
            }
        }
        ((range[1] - range[0]).abs() * (second / (8. * chord)).sqrt()).ceil().max(1.)
    }
    /// T6: point (order 0) or derivative (order 1) of a cubic Hermite spline.
    fn hermite(nodes: &[(f64, Point, Point)], t: f64, order: u8) -> Point {
        let i = nodes.partition_point(|n| n.0 <= t).clamp(1, nodes.len() - 1) - 1;
        let (a, b) = (&nodes[i], &nodes[i + 1]);
        let h = b.0 - a.0;
        let s = (t - a.0) / h;
        let w = if order == 0 {
            [2. * s * s * s - 3. * s * s + 1., (s * s * s - 2. * s * s + s) * h,
                -2. * s * s * s + 3. * s * s, (s * s * s - s * s) * h]
        } else {
            [(6. * s * s - 6. * s) / h, 3. * s * s - 4. * s + 1., (-6. * s * s + 6. * s) / h, 3. * s * s - 2. * s]
        };
        std::array::from_fn(|k| w[0] * a.1[k] + w[1] * a.2[k] + w[2] * b.1[k] + w[3] * b.2[k])
    }
    fn eval(&self, t: f64) -> Point {
        match self {
            Self::Hermite { nodes, .. } => Self::hermite(nodes, t, 0),
            Self::Line {
                origin, direction, ..
            } => add(*origin, mul(*direction, t)),
            Self::Arc {
                center,
                x,
                y,
                radius,
                radius_y,
                ..
            } => add(
                *center,
                add(mul(*x, radius * t.cos()), mul(*y, radius_y * t.sin())),
            ),
        }
    }
    fn derivative(&self, t: f64) -> Point {
        match self {
            Self::Hermite { nodes, .. } => Self::hermite(nodes, t, 1),
            Self::Line { direction, .. } => *direction,
            Self::Arc { x, y, radius, radius_y, .. } => {
                add(mul(*x, -radius * t.sin()), mul(*y, radius_y * t.cos()))
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum ParametricSurface {
    SurfRev {
        center: Point,
        x: Point,
        y: Point,
        z: Point,
        envelope: [[f64; 2]; 2],
        orient: bool,
        profile: Curve,
    },
    RuledSurf {
        envelope: [[f64; 2]; 2],
        orient: bool,
        profile1: Curve,
        profile2: Curve,
    },
    /// Bicubic patches through a net of nodes. A node is the point, its u and v tangents and the mixed derivative; nodes
    /// run along u first.
    HermiteSurf {
        envelope: [[f64; 2]; 2],
        orient: bool,
        us: Vec<f64>,
        vs: Vec<f64>,
        nodes: Vec<[Point; 4]>,
    },
}

/// The span of `knots` holding `t`, and the cubic Hermite weights there of (start value, start slope, end value, end
/// slope), differentiated `order` times.
fn cubic_weights(knots: &[f64], t: f64, order: u8) -> (usize, [f64; 4]) {
    let i = knots.partition_point(|k| *k <= t).clamp(1, knots.len() - 1) - 1;
    let h = knots[i + 1] - knots[i];
    let s = (t - knots[i]) / h;
    let w = match order {
        0 => [(1. + 2. * s) * (1. - s) * (1. - s), s * (1. - s) * (1. - s), s * s * (3. - 2. * s), s * s * (s - 1.)],
        1 => [6. * s * (s - 1.), (1. - s) * (1. - 3. * s), 6. * s * (1. - s), s * (3. * s - 2.)],
        _ => [12. * s - 6., 6. * s - 4., 6. - 12. * s, 6. * s - 2.],
    };
    let scale = h.powi(-i32::from(order));
    (i, [w[0] * scale, w[1] * scale * h, w[2] * scale, w[3] * scale * h])
}

/// A bicubic net's point (orders 0, 0) or partial derivative.
fn bicubic(us: &[f64], vs: &[f64], nodes: &[[Point; 4]], u: f64, v: f64, orders: [u8; 2]) -> Point {
    let (i, a) = cubic_weights(us, u, orders[0]);
    let (j, b) = cubic_weights(vs, v, orders[1]);
    let mut out = [0.; 3];
    for (p, q) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let node = &nodes[i + p + (j + q) * us.len()];
        let weights = [a[2 * p] * b[2 * q], a[2 * p + 1] * b[2 * q], a[2 * p] * b[2 * q + 1], a[2 * p + 1] * b[2 * q + 1]];
        for (value, weight) in node.iter().zip(weights) {
            out = add(out, mul(*value, weight));
        }
    }
    out
}

impl ParametricSurface {
    pub fn read(g: &ObjectGraph, si: usize) -> Result<Self> {
        let s = g.objects.get(si).context("surface index")?;
        let corners = s.fields["m_Envelope"]["m_corners"]
            .as_array()
            .context("surface envelope")?;
        ensure!(corners.len() == 2, "surface envelope corners");
        let a = corner(&corners[0])?;
        let b = corner(&corners[1])?;
        ensure!(
            b[0] > a[0] && b[1] > a[1],
            "surface envelope is not ordered"
        );
        let envelope = [a, b];
        match s.class_name.as_str() {
            "SurfRev" => {
                let profile = Curve::read(g, target(g, si, &s.fields["m_pProfileCurve"])?)?;
                let (x, y, z) = basis(&s.fields)?;
                Ok(Self::SurfRev {
                    center: p(&s.fields["m_center"], "surface center")?,
                    x,
                    y,
                    z,
                    envelope,
                    orient: s.fields["m_orientFlag"]
                        .as_bool()
                        .context("surface orientation")?,
                    profile,
                })
            }
            // A cone is the revolution of the straight generator through its apex: v is the distance from the apex along
            // it (Revit API ConicalSurface: origin + v [sin a (cos u X + sin u Y) + cos a Z]).
            "ConeSurf" => {
                let half_angle = s.fields["m_halfAngle"].as_f64().context("cone half angle")?;
                ensure!(
                    half_angle != 0. && half_angle.abs() < std::f64::consts::FRAC_PI_2,
                    "invalid cone half angle"
                );
                let (x, y, z) = basis(&s.fields)?;
                Ok(Self::SurfRev {
                    center: p(&s.fields["m_center"], "surface center")?,
                    x,
                    y,
                    z,
                    envelope,
                    orient: s.fields["m_orientFlag"]
                        .as_bool()
                        .context("surface orientation")?,
                    profile: Curve::line([0.; 3], [half_angle.sin(), 0., half_angle.cos()], [envelope[0][1], envelope[1][1]]),
                })
            }
            "RuledSurf" => {
                // A side without a curve is a point (Revit API RuledSurface.HasFirstProfilePoint), kept in m_Point1/2.
                let side = |curve: &str, point: &str| match crate::native_saved_mesh::pointer(g, si, &s.fields[curve])? {
                    Some(i) => Curve::read(g, i),
                    None => Ok(Curve::line(p(&s.fields[point], "ruled surface point")?, [0.; 3], [0., 1.])),
                };
                Ok(Self::RuledSurf {
                    envelope,
                    orient: s.fields["m_orientFlag"]
                        .as_bool()
                        .context("surface orientation")?,
                    profile1: side("m_pProfileCurve1", "m_Point1")?,
                    profile2: side("m_pProfileCurve2", "m_Point2")?,
                })
            }
            "HermiteSurf" => {
                let knots = |name: &str| -> Result<Vec<f64>> {
                    let k = s.fields[name].as_array().context("spline surface parameters")?.iter()
                        .map(|v| v.as_f64().context("spline surface parameter")).collect::<Result<Vec<_>>>()?;
                    ensure!(k.len() >= 2 && k.windows(2).all(|w| w[1] > w[0]), "spline surface parameters must increase");
                    Ok(k)
                };
                let (us, vs) = (knots("m_uParams")?, knots("m_vParams")?);
                let nodes = s.fields["m_NodeArray"].as_array().context("spline surface nodes")?.iter().map(|n| {
                    Ok([p(&n["m_iPoint"], "spline node")?, p(&n["m_iTangent"][0], "spline u tangent")?,
                        p(&n["m_iTangent"][1], "spline v tangent")?, p(&n["m_iMixedDer"], "spline mixed derivative")?])
                }).collect::<Result<Vec<_>>>()?;
                ensure!(nodes.len() == us.len() * vs.len(), "spline surface node count");
                Ok(Self::HermiteSurf {
                    envelope,
                    orient: s.fields["m_orientFlag"].as_bool().context("surface orientation")?,
                    us,
                    vs,
                    nodes,
                })
            }
            name => bail!("unsupported parametric surface {name}"),
        }
    }
    pub fn bounds(&self) -> [[f64; 2]; 2] {
        match self {
            Self::SurfRev { envelope, .. } | Self::RuledSurf { envelope, .. } | Self::HermiteSurf { envelope, .. } => *envelope,
        }
    }
    /// The u and v grid lines that keep a chord within `chord` of a spline net: each span is cut by its own curvature,
    /// so one tight bend does not refine the whole surface.
    pub(crate) fn spline_axes(us: &[f64], vs: &[f64], nodes: &[[Point; 4]], chord: f64) -> [Vec<f64>; 2] {
        let samples = |k: &[f64]| k.windows(2).flat_map(|w| [w[0], (w[0] + w[1]) / 2., w[1]]).collect::<Vec<_>>();
        let cut = |knots: &[f64], bend: &dyn Fn(f64) -> f64| {
            let mut out = vec![knots[0]];
            for w in knots.windows(2) {
                // The second derivative is linear along a span, so its ends hold the largest value.
                let inset = 1e-9 * (w[1] - w[0]);
                let most = bend(w[0] + inset).max(bend(w[1] - inset));
                let pieces = ((w[1] - w[0]) * (most / (8. * chord)).sqrt()).ceil().clamp(1., 64.) as usize;
                out.extend((1..=pieces).map(|i| w[0] + (w[1] - w[0]) * i as f64 / pieces as f64));
            }
            out
        };
        let (at_u, at_v) = (samples(us), samples(vs));
        [
            cut(us, &|u| at_v.iter().map(|&v| len(bicubic(us, vs, nodes, u, v, [2, 0]))).fold(0., f64::max)),
            cut(vs, &|v| at_u.iter().map(|&u| len(bicubic(us, vs, nodes, u, v, [0, 2]))).fold(0., f64::max)),
        ]
    }
    /// The largest difference between the two profiles' directions of a ruled surface, sampled; 0 for other surfaces.
    pub(crate) fn ruled_twist(&self) -> f64 {
        let Self::RuledSurf { profile1, profile2, .. } = self else {
            return 0.;
        };
        let slope = |c: &Curve, u: f64| {
            let r = c_range(c);
            mul(c.derivative(r[0] + u * (r[1] - r[0])), r[1] - r[0])
        };
        (0..=16).map(|i| f64::from(i) / 16.).map(|u| len(sub(slope(profile1, u), slope(profile2, u)))).fold(0., f64::max)
    }
    pub fn orientation(&self) -> bool {
        match self {
            Self::SurfRev { orient, .. } | Self::RuledSurf { orient, .. } | Self::HermiteSurf { orient, .. } => *orient,
        }
    }
    pub fn evaluate(&self, u: f64, v: f64) -> Result<Point> {
        let e = self.bounds();
        ensure!(
            u >= e[0][0] - 1e-9
                && u <= e[1][0] + 1e-9
                && v >= e[0][1] - 1e-9
                && v <= e[1][1] + 1e-9,
            "surface coordinates outside envelope"
        );
        Ok(match self {
            Self::HermiteSurf { us, vs, nodes, .. } => bicubic(us, vs, nodes, u, v, [0, 0]),
            Self::SurfRev {
                center,
                x,
                y,
                z,
                profile,
                ..
            } => {
                let q = profile.eval(v);
                let local = [
                    q[0] * u.cos() - q[1] * u.sin(),
                    q[0] * u.sin() + q[1] * u.cos(),
                    q[2],
                ];
                add(
                    *center,
                    add(add(mul(*x, local[0]), mul(*y, local[1])), mul(*z, local[2])),
                )
            }
            Self::RuledSurf {
                envelope: _,
                profile1,
                profile2,
                ..
            } => {
                let t = |c: &Curve| c_range(c)[0] + u * (c_range(c)[1] - c_range(c)[0]);
                add(
                    mul(profile1.eval(t(profile1)), 1. - v),
                    mul(profile2.eval(t(profile2)), v),
                )
            }
        })
    }
    pub fn normal(&self, u: f64, v: f64) -> Result<Point> {
        let e = self.bounds();
        ensure!(
            u.is_finite()
                && v.is_finite()
                && u >= e[0][0] - 1e-9
                && u <= e[1][0] + 1e-9
                && v >= e[0][1] - 1e-9
                && v <= e[1][1] + 1e-9,
            "coordinates outside envelope"
        );
        if let Self::SurfRev {
            x,
            y,
            z,
            profile,
            orient,
            ..
        } = self
        {
            let q = profile.eval(v);
            let dq = profile.derivative(v);
            let cu = u.cos();
            let su = u.sin();
            let ru = [-q[0] * su - q[1] * cu, q[0] * cu - q[1] * su, 0.];
            let rv = [dq[0] * cu - dq[1] * su, dq[0] * su + dq[1] * cu, dq[2]];
            let transform = |q: Point| add(add(mul(*x, q[0]), mul(*y, q[1])), mul(*z, q[2]));
            let tu = transform(ru);
            let tv = transform(rv);
            let mut n = cross(tu, tv);
            ensure!(
                n.iter().all(|value| value.is_finite()),
                "nonfinite surface normal"
            );
            if len(n) <= 1e-12 {
                // At a revolution pole, the U derivative collapses.  Use the
                // limiting radial/axial profile tangent instead.
                ensure!(
                    q[0].abs() <= 1e-9 && q[1].abs() <= 1e-9 && dq[1].abs() <= 1e-9,
                    "unsupported nonmeridional parametric singularity"
                );
                // Serialized meridian profiles have their radial tangent in
                // local X.  At the rotation axis the limiting normal is
                // continuous in U; projecting dq onto the current radial
                // direction would spuriously change the pole sign.
                let pole_du = transform([-su, cu, 0.]);
                let pole_dv = transform([dq[0] * cu, dq[0] * su, dq[2]]);
                n = cross(pole_du, pole_dv);
                ensure!(len(n) > 1e-12, "surface normal is singular");
            }
            return Ok(mul(n, if *orient { 1. / len(n) } else { -1. / len(n) }));
        }
        if let Self::HermiteSurf { us, vs, nodes, orient, .. } = self {
            let at = |u: f64, v: f64| cross(bicubic(us, vs, nodes, u, v, [1, 0]), bicubic(us, vs, nodes, u, v, [0, 1]));
            let mut n = at(u, v);
            if len(n) <= 1e-12 {
                // At a side that is a point, the direction next to it.
                let inward = |t: f64, k: usize| t + ((e[0][k] + e[1][k]) / 2. - t) * 1e-3;
                n = at(inward(u, 0), inward(v, 1));
            }
            let l = len(n);
            ensure!(l.is_finite() && l > 1e-12, "surface normal is singular");
            return Ok(mul(n, if *orient { 1. / l } else { -1. / l }));
        }
        let Self::RuledSurf {
            profile1,
            profile2,
            orient,
            ..
        } = self
        else {
            unreachable!()
        };
        let r1 = c_range(profile1);
        let r2 = c_range(profile2);
        let t1 = r1[0] + u * (r1[1] - r1[0]);
        let t2 = r2[0] + u * (r2[1] - r2[0]);
        let p1 = profile1.eval(t1);
        let p2 = profile2.eval(t2);
        let along = |v: f64| {
            add(
                mul(profile1.derivative(t1), (1. - v) * (r1[1] - r1[0])),
                mul(profile2.derivative(t2), v * (r2[1] - r2[0])),
            )
        };
        let mut du = along(v);
        if len(du) <= 1e-12 {
            // At a side that is a point, the direction next to it.
            du = along(0.5);
        }
        let dv = sub(p2, p1);
        let n = cross(du, dv);
        ensure!(
            n.iter().all(|value| value.is_finite()),
            "nonfinite surface normal"
        );
        let l = len(n);
        ensure!(l > 1e-12, "surface normal is singular");
        Ok(mul(n, if *orient { 1. / l } else { -1. / l }))
    }
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn c_range(c: &Curve) -> [f64; 2] {
    match c {
        Curve::Line { range, .. } | Curve::Arc { range, .. } | Curve::Hermite { range, .. } => *range,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_parameters::GraphObject;
    use serde_json::json;

    fn graph(class_name: &str, fields: Value) -> ObjectGraph {
        let object = GraphObject { class_tag: 1, class_name: class_name.into(), token: 1, start: 0, fields_end: 0, fields };
        ObjectGraph { consumed_bytes: 0, objects: vec![object], edges: vec![] }
    }

    #[test]
    fn a_cone_runs_from_its_apex_along_the_half_angle() {
        let a = 0.5_f64;
        let g = graph("ConeSurf", json!({
            "m_center": [1., 2., 3.], "m_xVec": [1., 0., 0.], "m_yVec": [0., 1., 0.], "m_zVec": [0., 0., 1.], "m_halfAngle": a,
            "m_Envelope": { "m_corners": [[0., 0.], [std::f64::consts::PI, 10.]] }, "m_orientFlag": true }));
        let s = ParametricSurface::read(&g, 0).unwrap();
        let near = |p: Point, q: Point| assert!(len(sub(p, q)) < 1e-12, "{p:?} {q:?}");
        near(s.evaluate(0., 0.).unwrap(), [1., 2., 3.]);
        near(s.evaluate(0., 10.).unwrap(), [1. + 10. * a.sin(), 2., 3. + 10. * a.cos()]);
        near(s.evaluate(std::f64::consts::FRAC_PI_2, 4.).unwrap(), [1., 2. + 4. * a.sin(), 3. + 4. * a.cos()]);
        // Outward, away from the axis and back towards the apex; the same limit at the apex itself.
        near(s.normal(0., 5.).unwrap(), [a.cos(), 0., -a.sin()]);
        near(s.normal(0., 0.).unwrap(), [a.cos(), 0., -a.sin()]);
    }

    #[test]
    fn a_ruled_side_without_a_curve_is_its_point() {
        let mut g = graph("RuledSurf", json!({
            "m_Envelope": { "m_corners": [[0., 0.], [1., 1.]] }, "m_orientFlag": true, "m_Point1": [0., 0., 2.], "m_Point2": [0., 0., 0.],
            "m_pProfileCurve1": { "class_tag": null, "offset": 0, "pointer_token": 0 },
            "m_pProfileCurve2": { "class_tag": 1, "offset": 4, "pointer_token": 2 } }));
        let line = json!({ "m_origin": [1., 0., 0.], "m_dirVec": [0., 1., 0.], "m_endParams": [0., 4.] });
        g.objects.push(GraphObject { class_tag: 1, class_name: "GLine".into(), token: 2, start: 0, fields_end: 0, fields: line });
        let s = ParametricSurface::read(&g, 0).unwrap();
        assert!(len(sub(s.evaluate(0.3, 0.).unwrap(), [0., 0., 2.])) < 1e-12);
        assert!(len(sub(s.evaluate(1., 1.).unwrap(), [1., 4., 0.])) < 1e-12);
        assert!(len(sub(s.normal(0.5, 0.).unwrap(), s.normal(0.5, 0.5).unwrap())) < 1e-9);
    }

    #[test]
    fn a_spline_net_passes_its_nodes_and_keeps_a_cubic() {
        // S(u, v) = (u, v, u^3 + u v^2): bicubic, so the net must give it back everywhere.
        let (us, vs) = ([0., 1., 3.], [0., 2.]);
        let nodes: Vec<Value> = vs.iter().flat_map(|&v: &f64| us.iter().map(move |&u: &f64| json!({
            "m_iPoint": [u, v, u * u * u + u * v * v], "m_iTangent": [[1., 0., 3. * u * u + v * v], [0., 1., 2. * u * v]],
            "m_iMixedDer": [0., 0., 2. * v] }))).collect();
        let g = graph("HermiteSurf", json!({
            "m_Envelope": { "m_corners": [[0., 0.], [3., 2.]] }, "m_orientFlag": true, "m_uParams": us, "m_vParams": vs, "m_NodeArray": nodes }));
        let s = ParametricSurface::read(&g, 0).unwrap();
        for (u, v) in [(0., 0.), (1., 2.), (3., 2.), (0.4, 1.3), (2.2, 0.7)] {
            let (u, v): (f64, f64) = (u, v);
            assert!(len(sub(s.evaluate(u, v).unwrap(), [u, v, u * u * u + u * v * v])) < 1e-12);
            let n = [-(3. * u * u + v * v), -2. * u * v, 1.];
            assert!(len(sub(s.normal(u, v).unwrap(), mul(n, 1. / len(n)))) < 1e-12);
        }
    }

    #[test]
    fn an_ellipse_keeps_both_axis_lengths() {
        let g = graph("GEllipse", json!({
            "m_center": [0., 0., 1.], "m_xVec": [1., 0., 0.], "m_yVec": [0., 0., 1.], "m_xLen": 3., "m_yLen": 2., "m_endParams": [0., 3.] }));
        let c = Curve::read(&g, 0).unwrap();
        assert!(len(sub(c.eval(0.), [3., 0., 1.])) < 1e-12);
        assert!(len(sub(c.eval(std::f64::consts::FRAC_PI_2), [0., 0., 3.])) < 1e-12);
        let (h, t) = (1e-6, 0.7);
        let slope = mul(sub(c.eval(t + h), c.eval(t - h)), 0.5 / h);
        assert!(len(sub(slope, c.derivative(t))) < 1e-8);
    }
}
