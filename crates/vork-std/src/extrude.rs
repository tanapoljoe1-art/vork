//! Polygon outline with holes → closed prism along Z, sharing text's cap tessellation.
use crate::text::{
    Mesh, fill,
    orientation::{above_midpoint, orient, orient_midpoint, winding},
};
use anyhow::{Context, Result, ensure};
use lyon_path::math::{Point, Vector, point, vector};
use lyon_tessellation::VertexBuffers;
use serde::Deserialize;

/// Blender 5.2.1 Shade Auto Smooth / Smooth by Angle default, as SMOOTH_ANGLE_DEGREES in
/// packages/ts/src/lib/constants.ts: wall corners turning further are sharp.
const SMOOTH_ANGLE_DEGREES: f32 = 30.;

fn default_name() -> String {
    "extrude".into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Options {
    #[serde(default = "default_name")]
    name: String,
    #[serde(default)]
    outline: Option<Vec<[f32; 2]>>,
    #[serde(default)]
    d: Option<String>,
    #[serde(default)]
    holes: Vec<Vec<[f32; 2]>>,
    #[serde(default = "default_depth")]
    depth: f32,
    /// Inward rounded rim radius in metres; preserves outline bounds and total depth.
    #[serde(default)]
    bevel_depth: f32,
    /// Quarter-circle subdivisions (1..32).
    #[serde(default = "default_bevel_resolution")]
    bevel_resolution: u32,
}
fn default_bevel_resolution() -> u32 {
    4
}
fn default_depth() -> f32 {
    1.
}

pub(crate) fn evaluate(argument: &str) -> Result<String> {
    Ok(serde_json::to_string(&geometry(serde_json::from_str(
        argument,
    )?)?)?)
}

/// Drop repeats (including a closing repeat of the first point) and points on the chord
/// joining their neighbours; the first point always stays.
fn clean(contour: &mut Vec<Point>) {
    let mut i = 1;
    let mut kept = 0;
    while contour.len() >= 3 && kept < contour.len() - 1 {
        let n = contour.len();
        let chord = [contour[i - 1], contour[(i + 1) % n]];
        if on_segment(contour[i], chord) {
            contour.remove(i);
            kept = 0;
        } else {
            i += 1;
            kept += 1;
        }
        if i >= contour.len() {
            i = 1;
        }
    }
    if contour.len() == 2 && contour[0] == contour[1] {
        contour.pop();
    }
}
type Edge = [Point; 2];

fn edges(contour: &[Point]) -> impl Iterator<Item = Edge> + '_ {
    contour
        .iter()
        .copied()
        .zip(contour.iter().copied().cycle().skip(1))
        .map(|(a, b)| [a, b])
}

fn xy(p: Point) -> [f64; 2] {
    [f64::from(p.x), f64::from(p.y)]
}

#[derive(Clone, Copy)]
struct EdgeBounds {
    lo: Point,
    hi: Point,
}

impl EdgeBounds {
    fn new([a, b]: Edge) -> Self {
        Self {
            lo: a.min(b),
            hi: a.max(b),
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    fn distance_lower_bound(self, other: Self) -> f64 {
        let ([ax, ay], [bx, by]) = (xy(self.lo), xy(self.hi));
        let ([cx, cy], [dx, dy]) = (xy(other.lo), xy(other.hi));
        let gap = (ax - dx).max(cx - bx).max(ay - dy).max(cy - by);
        // The largest axis gap bounds every endpoint-to-segment distance.
        // Leave room for rounding in the gap and in point_segment's residual.
        let magnitude = ax
            .abs()
            .max(bx.abs())
            .max(cx.abs())
            .max(dx.abs())
            .max(ay.abs())
            .max(by.abs())
            .max(cy.abs())
            .max(dy.abs());
        gap - 16. * f64::EPSILON * magnitude
    }

    fn overlaps(self, other: Self) -> bool {
        self.lo.x <= other.hi.x
            && other.lo.x <= self.hi.x
            && self.lo.y <= other.hi.y
            && other.lo.y <= self.hi.y
    }
}

/// Spatial map of the authored edges. Leaves retain their ring-order indices so
/// the search can reject earlier edges and visit each unordered pair at most once.
struct EdgeTree {
    bounds: EdgeBounds,
    last: usize,
    children: Option<Box<[Self; 2]>>,
}

impl EdgeTree {
    fn build(edges: &mut [(usize, EdgeBounds)]) -> Self {
        let bounds = edges
            .iter()
            .map(|&(_, bounds)| bounds)
            .reduce(EdgeBounds::union)
            .unwrap();
        let last = edges.iter().map(|&(index, _)| index).max().unwrap();
        let children = if edges.len() == 1 {
            None
        } else {
            let [x, y] = xy(bounds.hi);
            let [u, v] = xy(bounds.lo);
            let axis = usize::from(y - v > x - u);
            let center = |bounds: EdgeBounds| xy(bounds.lo)[axis] + xy(bounds.hi)[axis];
            let mid = edges.len() / 2;
            edges.select_nth_unstable_by(mid, |&(i, a), &(j, b)| {
                center(a).total_cmp(&center(b)).then(i.cmp(&j))
            });
            let (left, right) = edges.split_at_mut(mid);
            Some(Box::new([Self::build(left), Self::build(right)]))
        };
        Self {
            bounds,
            last,
            children,
        }
    }

    fn visit(
        &self,
        index: usize,
        bounds: EdgeBounds,
        separation: &mut f64,
        inspect: &mut impl FnMut(usize, bool, &mut f64) -> Result<()>,
    ) -> Result<()> {
        if self.last <= index {
            return Ok(());
        }
        let overlaps = bounds.overlaps(self.bounds);
        if !overlaps && bounds.distance_lower_bound(self.bounds) > *separation {
            return Ok(());
        }
        if let Some(children) = &self.children {
            for child in children.iter() {
                child.visit(index, bounds, separation, inspect)?;
            }
            Ok(())
        } else {
            inspect(self.last, overlaps, separation)
        }
    }
}

fn crosses([a, b]: Edge, [c, d]: Edge) -> bool {
    orient(a, b, c) * orient(a, b, d) < 0 && orient(c, d, a) * orient(c, d, b) < 0
}

fn on_segment(p: Point, [a, b]: Edge) -> bool {
    a.x.min(b.x) <= p.x
        && p.x <= a.x.max(b.x)
        && a.y.min(b.y) <= p.y
        && p.y <= a.y.max(b.y)
        && orient(a, b, p) == 0
}

pub(crate) fn point_segment(p: Point, [a, b]: Edge) -> f64 {
    let ([px, py], [ax, ay], [bx, by]) = (xy(p), xy(a), xy(b));
    let (dx, dy) = (bx - ax, by - ay);
    let length = dx * dx + dy * dy;
    let t = if length > 0. {
        (((px - ax) * dx + (py - ay) * dy) / length).clamp(0., 1.)
    } else {
        0.
    };
    (px - ax - t * dx).hypot(py - ay - t * dy)
}

fn edge_error(reason: &str, [a, b]: Edge, [c, d]: Edge) -> anyhow::Error {
    anyhow::anyhow!(
        "{reason}: edges {:?}-{:?} and {:?}-{:?}",
        a.to_array(),
        b.to_array(),
        c.to_array(),
        d.to_array()
    )
}

fn inside(contour: &[Point], segment: Edge) -> bool {
    edges(contour)
        .filter(|&[a, b]| {
            if above_midpoint(a.y, segment) == above_midpoint(b.y, segment) {
                return false;
            }
            let side = orient_midpoint(a, b, segment);
            side != 0 && (side > 0) == (b.y > a.y)
        })
        .count()
        % 2
        != 0
}

fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

/// Validate simple rings, record point contacts, and insert them on both cap and wall edges.
/// Return the bevel clearance and the smallest positive edge separation for cap tessellation.
fn validate(contours: &mut [Vec<Point>]) -> Result<(f64, f64)> {
    validate_edges(contours, || {})
}

fn validate_edges(contours: &mut [Vec<Point>], mut count_pair: impl FnMut()) -> Result<(f64, f64)> {
    use std::collections::BTreeMap;
    let segments: Vec<_> = contours
        .iter()
        .enumerate()
        .flat_map(|(ring, contour)| {
            edges(contour)
                .enumerate()
                .map(move |(i, edge)| (ring, i, edge))
        })
        .collect();
    let tree = EdgeTree::build(
        &mut segments
            .iter()
            .enumerate()
            .map(|(i, &(_, _, edge))| (i, EdgeBounds::new(edge)))
            .collect::<Vec<_>>(),
    );
    let mut splits = vec![Vec::new(); segments.len()];
    let mut contacts = BTreeMap::<_, BTreeMap<usize, Edge>>::new();
    let mut witnesses = BTreeMap::new();
    let mut clearance = f64::INFINITY;
    let mut separation = f64::INFINITY;
    for (i, &(ring, a, s)) in segments.iter().enumerate() {
        let [x, y] = xy(s[0]);
        let [u, v] = xy(s[1]);
        clearance = clearance.min((x - u).hypot(y - v));
        tree.visit(
            i,
            EdgeBounds::new(s),
            &mut separation,
            &mut |j, overlaps, separation| {
                count_pair();
                let (other, b, t) = segments[j];
                let adjacent =
                    ring == other && (b == a + 1 || (a == 0 && b + 1 == contours[ring].len()));
                let [c, d] = t;
                let mut touch = None;
                if overlaps {
                    if crosses(s, t) {
                        return Err(edge_error("outline and hole rings must not cross", s, t));
                    }
                    for p in [s[0], s[1], c, d] {
                        if on_segment(p, s) && on_segment(p, t) {
                            if touch.is_some_and(|q| p != q) {
                                return Err(edge_error(
                                    "ring edges must not share a segment or fold back and touch",
                                    s,
                                    t,
                                ));
                            }
                            touch = Some(p);
                        }
                    }
                }
                if adjacent {
                    return Ok(());
                }
                if let Some(p) = touch {
                    if ring == other {
                        return Err(edge_error("a ring must not touch itself", s, t));
                    }
                    clearance = 0.;
                    splits[i].push(p);
                    splits[j].push(p);
                    let key = p.to_array().map(f32::to_bits);
                    contacts
                        .entry(key)
                        .or_default()
                        .extend([(ring, s), (other, t)]);
                    witnesses.entry((ring, other)).or_insert((s, t));
                } else {
                    let distance = point_segment(s[0], t)
                        .min(point_segment(s[1], t))
                        .min(point_segment(c, s))
                        .min(point_segment(d, s));
                    clearance = clearance.min(distance);
                    if distance > 0. {
                        *separation = separation.min(distance);
                    }
                }
                Ok(())
            },
        )?;
    }
    for (i, contour) in contours.iter().enumerate() {
        let what = if i == 0 { "outline" } else { "hole" };
        ensure!(winding(contour) != 0, "{what} must enclose an area");
    }

    let mut split_contours = vec![Vec::new(); contours.len()];
    for ((ring, _, [a, b]), mut points) in segments.into_iter().zip(splits) {
        let axis = if a.x != b.x { 0 } else { 1 };
        let coord = |p: Point| p.to_array()[axis];
        points.retain(|&p| p != a && p != b);
        points.sort_by(|&p, &q| coord(p).total_cmp(&coord(q)));
        if coord(a) > coord(b) {
            points.reverse();
        }
        points.dedup();
        split_contours[ring].push(a);
        split_contours[ring].extend(points);
    }
    for (k, contour) in split_contours.iter().enumerate().skip(1) {
        for (j, other) in split_contours.iter().enumerate().take(k) {
            let witness = witnesses.get(&(j, k)).copied();
            // With no contact, one edge suffices. At a contact, every open edge
            // must stay on the same side, including when the rings cross at vertices.
            let checks = |c: &[Point]| if witness.is_some() { c.len() } else { 1 };
            for edge in edges(contour).take(checks(contour)) {
                if inside(other, edge) != (j == 0) {
                    let reason = if j == 0 {
                        "hole must lie inside the outline and must not cross it"
                    } else {
                        "holes must not cross or nest"
                    };
                    return Err(edge_error(
                        reason,
                        edge,
                        witness.map_or([other[0], other[1]], |w| w.0),
                    ));
                }
            }
            if j > 0 {
                for edge in edges(other).take(checks(other)) {
                    if inside(contour, edge) {
                        return Err(edge_error(
                            "holes must not cross or nest",
                            edge,
                            witness.map_or([contour[0], contour[1]], |w| w.1),
                        ));
                    }
                }
            }
        }
    }

    // The bipartite ring/contact graph must be acyclic. Two contacts linking the
    // same connected rings enclose a separate interior component. Several rings
    // meeting at one point count as one contact, so they do not form a cycle.
    let mut parents: Vec<_> = (0..contours.len()).collect();
    for rings in contacts.values() {
        let (&first, &s) = rings.first_key_value().unwrap();
        let component = root(&mut parents, first);
        for (&ring, &t) in rings.iter().skip(1) {
            let other = root(&mut parents, ring);
            if other == component {
                return Err(edge_error(
                    "ring contacts disconnect the polygon interior",
                    s,
                    t,
                ));
            }
            parents[other] = component;
        }
    }
    contours.swap_with_slice(&mut split_contours);
    Ok((clearance, separation))
}
/// Check the cap against the wall boundary by position, since normals and UVs
/// give the cap and walls separate vertex indices.
fn cap_matches(contours: &[Vec<Point>], cap: &mut VertexBuffers<Point, u32>) -> bool {
    use std::collections::HashMap;
    let mut boundary = HashMap::new();
    let key = |p: Point| p.to_array().map(|x| (x + 0.).to_bits());
    let mut add_edge = |a, b| {
        let (a, b) = (key(a), key(b));
        let (edge, direction) = if a < b { ((a, b), 1) } else { ((b, a), -1) };
        *boundary.entry(edge).or_insert(0) += direction;
    };
    for contour in contours {
        for [a, b] in edges(contour) {
            add_edge(a, b);
        }
    }
    for t in cap.indices.chunks_exact_mut(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| cap.vertices[i as usize]);
        // The winding of thin cap triangles can round to zero in f32.
        let cross = orient(a, b, c);
        if cross == 0 {
            return false;
        }
        let (b, c) = if cross < 0 {
            t.swap(1, 2);
            (c, b)
        } else {
            (b, c)
        };
        add_edge(b, a);
        add_edge(c, b);
        add_edge(a, c);
    }
    boundary.values().all(|&count| count == 0)
}

/// Complete the boundary graph with visible diagonals, then walk its interior
/// faces. This handles touching rings as shared vertices and uses the original
/// binary32 coordinates throughout, including at gaps the Lyon sweep bridges.
fn triangulate_cap(contours: &[Vec<Point>]) -> Result<VertexBuffers<Point, u32>> {
    use std::collections::HashMap;

    let mut cap = VertexBuffers::new();
    let mut ids = HashMap::new();
    let rings: Vec<Vec<_>> = contours
        .iter()
        .map(|ring| {
            ring.iter()
                .map(|&p| {
                    *ids.entry(p.to_array().map(|x| (x + 0.).to_bits()))
                        .or_insert_with(|| {
                            cap.vertices.push(p);
                            cap.vertices.len() - 1
                        })
                })
                .collect()
        })
        .collect();
    let vertices = &cap.vertices;
    let mut neighbors = vec![Vec::new(); vertices.len()];
    let mut constraints = Vec::new();
    for ring in &rings {
        for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            // The interior is to the left of each oriented boundary edge.
            neighbors[a].push((b, true));
            neighbors[b].push((a, false));
            constraints.push([vertices[a], vertices[b]]);
        }
    }
    // Euler's relation and 3 edges per interior face bound the completed graph.
    let edge_count = 3 * (vertices.len() + contours.len() - 2) - constraints.len();
    'diagonals: for (a, &p) in vertices.iter().enumerate() {
        for (b, &q) in vertices.iter().enumerate().skip(a + 1) {
            if constraints.len() == edge_count {
                break 'diagonals;
            }
            let diagonal = [p, q];
            if neighbors[a].iter().any(|&(v, _)| v == b)
                || constraints.iter().any(|&edge| obstructs(diagonal, edge))
                || !inside(&contours[0], diagonal)
                || contours[1..].iter().any(|hole| inside(hole, diagonal))
            {
                continue;
            }
            neighbors[a].push((b, true));
            neighbors[b].push((a, true));
            constraints.push(diagonal);
        }
    }

    for (a, next) in neighbors.iter_mut().enumerate() {
        let p = vertices[a];
        // Angular order without atan2 or subtracting nearby coordinates.
        let lower = |q: Point| q.y < p.y || (q.y == p.y && q.x < p.x);
        next.sort_unstable_by(|&(b, _), &(c, _)| {
            lower(vertices[b])
                .cmp(&lower(vertices[c]))
                .then_with(|| orient(p, vertices[c], vertices[b]).cmp(&0))
        });
    }
    let turn = |a, b: usize| {
        let list = &neighbors[b];
        let i = list.iter().position(|&(v, _)| v == a).unwrap();
        list[(i + list.len() - 1) % list.len()]
    };
    for (a, next) in neighbors.iter().enumerate() {
        for &(b, interior) in next {
            if interior {
                let (c, next_interior) = turn(a, b);
                ensure!(
                    next_interior && turn(b, c) == (a, true),
                    "cap tessellation left an untriangulated face"
                );
                if a < b && a < c {
                    cap.indices.extend([a as u32, b as u32, c as u32]);
                }
            }
        }
    }
    Ok(cap)
}

fn obstructs([a, b]: Edge, [c, d]: Edge) -> bool {
    if !EdgeBounds::new([a, b]).overlaps(EdgeBounds::new([c, d])) {
        return false;
    }
    [a, b]
        .into_iter()
        .any(|p| p != c && p != d && on_segment(p, [c, d]))
        || [c, d]
            .into_iter()
            .any(|p| p != a && p != b && on_segment(p, [a, b]))
        || crosses([a, b], [c, d])
}

pub(crate) fn fill_cap(
    contours: &[Vec<Point>],
    tolerance: f32,
    extent: f64,
) -> Result<VertexBuffers<Point, u32>> {
    // Lyon's sweep uses binary32 products. Skip it when squaring the extent
    // would overflow or underflow that precision.
    if (f32::MIN_POSITIVE.sqrt() as f64..=f32::MAX.sqrt() as f64 / 2.).contains(&extent)
        && let Ok(mut cap) = fill(contours, tolerance)
        && cap_matches(contours, &mut cap)
    {
        return Ok(cap);
    }
    let mut cap = triangulate_cap(contours)?;
    ensure!(
        cap_matches(contours, &mut cap),
        "cap tessellation could not match the outline and hole edges at mesh precision"
    );
    Ok(cap)
}

/// Right-hand unit normal of the edge from `a` to `b`: outward on a counter-clockwise outline,
/// into the hole on a clockwise hole.
fn right(a: Point, b: Point) -> Vector {
    let ([ax, ay], [bx, by]) = (xy(a), xy(b));
    let (dx, dy) = (bx - ax, by - ay);
    let length = dx.hypot(dy);
    vector((dy / length) as f32, (-dx / length) as f32)
}

fn geometry(mut o: Options) -> Result<serde_json::Value> {
    ensure!(
        !o.name.is_empty() && !o.name.contains('/'),
        "extrude name must be nonempty without /"
    );
    // The second positive subnormal is the smallest depth with a nonzero half.
    const MIN_DEPTH: f32 = f32::from_bits(2);
    ensure!(
        o.depth.is_finite() && o.depth >= MIN_DEPTH,
        "depth must be finite and at least {MIN_DEPTH:e}"
    );
    ensure!(
        o.bevel_depth.is_finite() && o.bevel_depth >= 0.,
        "bevel_depth must be finite and nonnegative"
    );
    ensure!(
        (1..=32).contains(&o.bevel_resolution),
        "bevel_resolution must be in 1..32"
    );
    ensure!(
        o.outline.is_some() != o.d.is_some(),
        "extrude requires exactly one of outline or d"
    );
    if let Some(d) = &o.d {
        ensure!(
            o.holes.is_empty(),
            "holes cannot be combined with d; use SVG subpaths"
        );
        let (cmds, _) = crate::moda::path_commands(d)?;
        // Bound flattening error relative to the authored geometry, in object-space metres.
        let bounds = crate::moda::path_bounds(&cmds).context("d must enclose an area")?;
        let extent = (bounds[2] - bounds[0]).max(bounds[3] - bounds[1]);
        ensure!(extent.is_finite() && extent > 0., "d must enclose an area");
        // Moda's flattening for its own extrusion: every subpath closed, repeated points dropped.
        let mut contours = moda_engine::solid::outline::flatten(&cmds, extent * 0.0001);
        ensure!(!contours.is_empty(), "d must enclose an area");
        // SVG fill implicitly closes open subpaths. Extrude retains its existing
        // one-outline-with-holes contract, including intersection validation below.
        let points = |c: Vec<[f64; 2]>| {
            c.into_iter()
                .map(|[x, y]| [x as f32, y as f32])
                .collect::<Vec<_>>()
        };
        o.outline = Some(points(contours.remove(0)));
        o.holes = contours.into_iter().map(points).collect();
    }
    let outline = o.outline.as_ref().unwrap();
    let mut contours: Vec<Vec<Point>> = std::iter::once(outline)
        .chain(&o.holes)
        .map(|c| c.iter().map(|&[x, y]| point(x + 0., y + 0.)).collect())
        .collect();
    ensure!(
        contours
            .iter()
            .flatten()
            .all(|p| p.x.is_finite() && p.y.is_finite()),
        "outline and hole points must be finite [x, y]"
    );
    let (lo, hi) = contours[0].iter().fold(
        (
            point(f32::INFINITY, f32::INFINITY),
            point(f32::NEG_INFINITY, f32::NEG_INFINITY),
        ),
        |(lo, hi), p| (lo.min(*p), hi.max(*p)),
    );
    let [sx, sy] = [
        f64::from(hi.x) - f64::from(lo.x),
        f64::from(hi.y) - f64::from(lo.y),
    ];
    let extent = sx.max(sy);
    ensure!(
        extent.is_finite() && extent > 0.,
        "outline must enclose an area"
    );
    // Keep this margin between moving edges of a bevel.
    let merge = (extent * 8. * f64::from(f32::EPSILON)) as f32;
    for (k, contour) in contours.iter_mut().enumerate() {
        let what = if k == 0 { "outline" } else { "hole" };
        clean(contour);
        ensure!(contour.len() >= 3, "{what} must enclose an area");
        let direction = winding(contour);
        // Outline counter-clockwise, holes clockwise: the non-zero fill then leaves holes
        // empty. The first point stays first: it anchors the wall UV seam.
        if (direction > 0) != (k == 0) {
            contour[1..].reverse();
        }
    }
    let (clearance, separation) = validate(&mut contours)?;
    // Offset line intersections use the same contour orientation for outline and holes.
    // Bound every vertex's motion below half the shortest edge/non-neighbour clearance:
    // no edge can reverse and no moving contours can meet anywhere along the bevel.
    let miters: Vec<Vec<Vector>> = contours
        .iter()
        .map(|c| {
            (0..c.len())
                .map(|i| {
                    let a = right(c[(i + c.len() - 1) % c.len()], c[i]);
                    let b = right(c[i], c[(i + 1) % c.len()]);
                    (a + b) / (1. + a.dot(b))
                })
                .collect()
        })
        .collect();
    if o.bevel_depth > 0. {
        let longest = miters
            .iter()
            .flatten()
            .map(|m| m.length())
            .fold(0f32, f32::max);
        ensure!(
            miters
                .iter()
                .flatten()
                .all(|m| m.x.is_finite() && m.y.is_finite()),
            "profile must have finite inward rim intersections"
        );
        // Leave the merge tolerance between moving edges. Round down so the strict
        // clearance bound remains safe when converted back to output precision.
        let limit = (clearance - f64::from(merge)) / (2. * f64::from(longest));
        let rounded = limit as f32;
        let profile_limit = if f64::from(rounded) >= limit {
            rounded.next_down()
        } else {
            rounded
        };
        o.bevel_depth = crate::clamp_radii(
            &[o.bevel_depth],
            &[(o.depth, &[0, 0]), (profile_limit.max(0.), &[0])],
        )[0];
    }
    // Each contour point needs at least one wall column. Admit that lower bound
    // before triangulation, then account for actual caps and split columns below.
    let z = o.depth / 2.;
    // (inset, z, outward normal component, cap normal component), front to back.
    let mut rings = Vec::new();
    if o.bevel_depth > 0. {
        let r = o.bevel_depth;
        for sign in [1f32, -1.] {
            for step in 0..=o.bevel_resolution {
                let k = if sign > 0. {
                    step
                } else {
                    o.bevel_resolution - step
                };
                let angle = k as f32 / o.bevel_resolution as f32 * std::f32::consts::FRAC_PI_2;
                let (inset, height, nxy, nz) = if k == 0 {
                    (r, sign * z, 0., sign)
                } else if k == o.bevel_resolution {
                    (0., sign * (z - r), 1., 0.)
                } else {
                    (
                        r * (1. - angle.sin()),
                        sign * (z - r + r * angle.cos()),
                        angle.sin(),
                        sign * angle.cos(),
                    )
                };
                if sign < 0. && step == 0 && r == z {
                    continue;
                }
                rings.push((inset, height, nxy, nz));
            }
        }
    } else {
        rings.extend([(0., z, 1., 0.), (0., -z, 1., 0.)]);
    }
    crate::check_shape_vertices(0, contours.iter().map(Vec::len).sum(), rings.len())?;
    let cap_contours: Vec<Vec<Point>> = contours
        .iter()
        .zip(&miters)
        .map(|(c, m)| {
            c.iter()
                .zip(m)
                .map(|(p, m)| {
                    if o.bevel_depth > 0. {
                        *p - *m * o.bevel_depth
                    } else {
                        *p
                    }
                })
                .collect()
        })
        .collect();
    // Keep representable narrow gaps open instead of merging them in the sweep.
    let tolerance = if o.bevel_depth == 0. {
        merge.min((separation / 8.) as f32)
    } else {
        merge
    };
    let caps = fill_cap(&cap_contours, 2. * tolerance.max(f32::from_bits(2)), extent)?;
    crate::check_shape_vertices(0, caps.vertices.len(), 2)?;
    let mut mesh = Mesh::default();
    // Caps span the outline's bounds: u along +X (mirrored on the back, as seen from behind),
    // v down from the top.
    for sign in [1f32, -1.] {
        let base = mesh.p.len() as u32;
        for p in &caps.vertices {
            let u = ((f64::from(p.x) - f64::from(lo.x)) / sx) as f32;
            mesh.vertex_uv(
                [p.x, p.y, sign * z],
                [0., 0., sign],
                [
                    if sign > 0. { u } else { 1. - u },
                    ((f64::from(hi.y) - f64::from(p.y)) / sy) as f32,
                ],
            );
        }
        for t in caps.indices.chunks_exact(3) {
            let (b, c) = if sign > 0. {
                (t[1], t[2])
            } else {
                (t[2], t[1])
            };
            mesh.i.extend([base + t[0], base + b, base + c]);
        }
    }
    // Walls: u by length along each contour from its first point, v from front (0) to back (1).
    let smooth = SMOOTH_ANGLE_DEGREES.to_radians().cos();
    let rows = rings.len() as u32;
    for (contour, miter) in contours.iter().zip(&miters) {
        let n = contour.len();
        let mut along = vec![0.];
        for [a, b] in edges(contour) {
            let ([ax, ay], [bx, by]) = (xy(a), xy(b));
            along.push(along.last().unwrap() + (bx - ax).hypot(by - ay));
        }
        let normal: Vec<_> = (0..n)
            .map(|i| right(contour[i], contour[(i + 1) % n]))
            .collect();
        // Every corner has one column, with a second at the UV seam or a sharp turn.
        let split = (1..n).filter(|&i| normal[i - 1].dot(normal[i]) < smooth).count();
        let columns = n + 1 + split;
        crate::check_shape_vertices(mesh.p.len(), columns, rings.len())?;
        let mut column = |i: usize, normal: Vector, u: f32| {
            let front = mesh.p.len() as u32;
            for &(inset, height, nxy, nz) in &rings {
                let p = if inset > 0. {
                    contour[i] - miter[i] * inset
                } else {
                    contour[i]
                };
                mesh.vertex_uv(
                    [p.x, p.y, height],
                    [normal.x * nxy, normal.y * nxy, nz],
                    [u, (z - height) / o.depth],
                );
            }
            front
        };
        // starts[e] / ends[e]: the front vertex of edge e's columns at its first / last point.
        let (mut starts, mut ends) = (vec![0; n], vec![0; n]);
        for i in 0..n {
            let (incoming, outgoing) = (normal[(i + n - 1) % n], normal[i]);
            let shared =
                (incoming.dot(outgoing) >= smooth).then(|| (incoming + outgoing).normalize());
            let u = (along[i] / along[n]) as f32;
            let previous = (i + n - 1) % n;
            match shared {
                // The first point is also the seam at u = 1.
                Some(normal) if i > 0 => {
                    let c = column(i, normal, u);
                    (ends[previous], starts[i]) = (c, c);
                }
                _ => {
                    ends[previous] =
                        column(i, shared.unwrap_or(incoming), if i == 0 { 1. } else { u });
                    starts[i] = column(i, shared.unwrap_or(outgoing), u);
                }
            }
        }
        for e in 0..n {
            let (a, b) = (starts[e], ends[e]);
            for row in 0..rows - 1 {
                // Rings descend in Z, and the solid is left of the oriented edge.
                mesh.i.extend([
                    a + row,
                    b + row + 1,
                    b + row,
                    a + row,
                    a + row + 1,
                    b + row + 1,
                ]);
            }
        }
    }
    Ok(mesh.fragment(&o.name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::tests::watertight;
    use serde_json::{Value, json};

    fn extrude(options: Value) -> Result<Value> {
        geometry(serde_json::from_value(options)?)
    }
    fn data<T: serde::de::DeserializeOwned>(g: &Value, key: &str) -> T {
        serde_json::from_value(g["buffers"][format!("e_{key}")]["data"].clone()).unwrap()
    }
    const SQUARE: [[f32; 2]; 4] = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]];

    #[test]
    fn toothed_outline_avoids_all_pairs() {
        fn visits(teeth: usize) -> usize {
            let width = (2 * teeth) as f32;
            let mut ring: Vec<_> = (0..=2 * teeth)
                .map(|i| point(i as f32, (i % 2) as f32))
                .collect();
            ring.extend([point(width, -4.), point(0., -4.)]);
            let edge_count = ring.len();
            let mut pairs = 0;
            let (clearance, separation) = validate_edges(&mut [ring], || pairs += 1).unwrap();
            assert!((clearance - std::f64::consts::SQRT_2).abs() <= f64::EPSILON);
            assert!((separation - std::f64::consts::SQRT_2).abs() <= f64::EPSILON);
            assert!(
                pairs < 8 * edge_count,
                "{pairs} pairs for {edge_count} edges"
            );
            pairs
        }

        assert!(visits(4096) < 5 * visits(1024));
    }

    #[test]
    fn depth_that_rounds_to_zero_when_halved_is_rejected() {
        let result = extrude(json!({"name":"e","outline":SQUARE,"depth":f32::from_bits(1)}));
        let error = match result {
            Ok(mesh) => panic!(
                "accepted the smallest positive depth: {:?}",
                watertight(&mesh, "e")
            ),
            Err(error) => error,
        };
        assert_eq!(error.to_string(), "depth must be finite and at least 3e-45");
    }

    #[test]
    fn smallest_accepted_depth_has_distinct_caps_and_nondegenerate_walls() {
        let mesh = extrude(json!({"name":"e","outline":SQUARE,"depth":f32::from_bits(2)})).unwrap();
        let positions: Vec<[f32; 3]> = data(&mesh, "position");
        let half_depth = f32::from_bits(1);
        assert!(positions.iter().any(|p| p[2] == half_depth));
        assert!(positions.iter().any(|p| p[2] == -half_depth));
        watertight(&mesh, "e").unwrap();
    }

    #[test]
    fn svg_and_outline_produce_the_same_mesh() {
        for bevel in [0., 0.03] {
            let outline = extrude(json!({"name":"e", "outline":SQUARE,
                "holes":[[[-0.3,-0.3],[-0.3,0.3],[0.3,0.3],[0.3,-0.3]]], "bevel_depth":bevel}))
            .unwrap();
            let svg = extrude(
                json!({"name":"e", "d":"M-1-1h2v2h-2z M -0.3 -0.3 v 0.6 h 0.6 v -0.6 z", "bevel_depth":bevel}),
            )
            .unwrap();
            assert_eq!(svg, outline);
            watertight(&svg, "e").unwrap();
        }
        for options in [
            json!({}),
            json!({"outline":SQUARE,"d":"M0 0L1 0L0 1Z"}),
            json!({"d":"M0 0h1v1z","holes":[SQUARE]}),
            json!({"d":"M0 0L"}),
        ] {
            assert!(extrude(options).is_err());
        }
    }

    #[test]
    fn svg_cleanup_is_independent_of_coordinate_units() {
        for size in [1e-10_f32, 1e-6, 1., 1e6] {
            let svg = extrude(
                json!({"name":"e", "d":format!("M0 0 L{size} 0 L0 {size} Z"), "depth":size}),
            )
            .unwrap();
            let array =
                extrude(json!({"name":"e", "outline":[[0.,0.],[size,0.],[0.,size]], "depth":size}))
                    .unwrap();
            assert_eq!(svg, array, "size {size}");
        }
        // A hole below the consumer's output precision must be refused, not
        // silently discarded by the path flattener (which would fill it in).
        assert!(extrude(json!({"name":"e", "d":"M0 0h1v1h-1z M.1 .1l1e-10 0l0 1e-10z"})).is_err());
    }

    fn assert_svg_builder_subdivision(d: &str, extent: f64) {
        // Compare the complete builder output to an array-outline reference at
        // the independently known extent, rather than testing the bounds helper.
        let (commands, _) = crate::moda::path_commands(d).unwrap();
        let contours = moda_engine::solid::outline::flatten(&commands, extent * 0.0001);
        assert_eq!(contours.len(), 1);
        let outline: Vec<_> = contours[0]
            .iter()
            .map(|&[x, y]| [x as f32, y as f32])
            .collect();
        let reference = extrude(json!({"name":"e", "outline":outline, "depth":0.25})).unwrap();
        let built = extrude(json!({"name":"e", "d":d, "depth":0.25})).unwrap();
        assert_eq!(
            data::<Vec<[f32; 3]>>(&built, "position").len(),
            data::<Vec<[f32; 3]>>(&reference, "position").len(),
            "subdivision: {d}"
        );
        assert_eq!(built, reference, "mesh: {d}");
    }

    #[test]
    fn svg_builder_subdivision_uses_major_arc_extent() {
        // Near-complete arcs have diameter 2r despite endpoints one unit apart.
        for (d, extent) in [
            ("M0 0 A10 10 0 1 1 1 0 Z", 20.),
            ("M0 0 A1000 1000 0 1 1 1 0 Z", 2000.),
        ] {
            assert_svg_builder_subdivision(d, extent);
        }
    }

    #[test]
    fn svg_builder_subdivision_ordinary_curve_control() {
        // This quadratic stays inside its unit control box, so the copied
        // endpoint/control bounds and geometric bounds agree.
        assert_svg_builder_subdivision("M0 0 Q0 1 1 1 L1 0 Z", 1.);
    }

    #[test]
    fn svg_curves_extrude_watertight_without_spurious_closing_edges() {
        for d in [
            "M1 0 a1 1 0 0 1 -2 0 a1 1 0 0 1 2 0 Z",
            "M0 0 A2 1 31 0 1 2 0 A2 1 31 1 1 0 0 Z",
            "M-3 -3 H3 V3 H-3 Z M1 0 a1 1 0 0 0 -2 0 a1 1 0 0 0 2 0 Z",
        ] {
            let mesh = extrude(json!({"name":"e", "d":d, "depth":0.3})).unwrap();
            watertight(&mesh, "e").unwrap();
            let p: Vec<[f32; 3]> = data(&mesh, "position");
            let i: Vec<usize> = data(&mesh, "indices");
            for triangle in i.chunks_exact(3) {
                for (a, b) in triangle.iter().zip(triangle.iter().cycle().skip(1)) {
                    // These outlines have no authored feature below a millimetre.
                    let edge = glam::Vec3::from(p[*a]) - glam::Vec3::from(p[*b]);
                    assert!(edge.length() > 0.001, "{d}: {:?} to {:?}", p[*a], p[*b]);
                }
            }
        }
    }

    #[test]
    fn svg_arc_keeps_a_short_authored_line_after_its_endpoint() {
        let (commands, _) = crate::moda::path_commands("M2 0 A2 1 31 0 1 0 0 v.00000001 H2 Z").unwrap();
        let contours = moda_engine::solid::outline::flatten(&commands, 0.0001);
        assert!(contours[0].windows(2).any(|pair| pair == [[0., 0.], [0., 1e-8]]));
    }

    #[test]
    fn plate_with_holes_is_closed_outward_and_exact() {
        // Either winding is accepted for the outline and for each hole.
        let hole = |x: f32| vec![[x, -0.2], [x, 0.2], [x + 0.4, 0.2], [x + 0.4, -0.2]];
        for (outline, holes) in [
            (SQUARE.to_vec(), vec![]),
            (
                SQUARE.iter().rev().copied().collect(),
                vec![hole(-0.6), hole(0.2)],
            ),
        ] {
            let g =
                extrude(json!({"name":"e","outline":outline,"holes":holes,"depth":0.5})).unwrap();
            watertight(&g, "e").unwrap();
            let p: Vec<[f64; 3]> = data(&g, "position");
            let i: Vec<usize> = data(&g, "indices");
            let volume: f64 = i
                .chunks_exact(3)
                .map(|t| {
                    let [a, b, c] = [p[t[0]], p[t[1]], p[t[2]]];
                    a[0] * (b[1] * c[2] - b[2] * c[1])
                        + a[1] * (b[2] * c[0] - b[0] * c[2])
                        + a[2] * (b[0] * c[1] - b[1] * c[0])
                })
                .sum::<f64>()
                / 6.;
            let expected = (4. - 0.16 * holes.len() as f64) * 0.5;
            assert!((volume - expected).abs() < 1e-5, "{volume} != {expected}");
            assert!(p.iter().all(|p| p[2].abs() == 0.25));
        }
    }

    #[test]
    fn bevels_close_concave_profiles_and_holes_without_changing_bounds() {
        let star: Vec<[f32; 2]> = (0..10)
            .map(|i| {
                let a = i as f32 * std::f32::consts::PI / 5.;
                let r = if i % 2 == 0 { 1. } else { 0.45 };
                [r * a.cos(), r * a.sin()]
            })
            .collect();
        for outline in [SQUARE.to_vec(), star] {
            for resolution in [1, 4, 32] {
                for depth in [0.2, 0.04] {
                    let g = extrude(json!({"name":"e", "outline":outline, "depth":depth,
                        "bevel_depth":0.02, "bevel_resolution":resolution}))
                    .unwrap();
                    watertight(&g, "e").unwrap_or_else(|e| {
                        panic!("{outline:?}, resolution {resolution}, depth {depth}: {e}")
                    });
                    let p: Vec<[f32; 3]> = data(&g, "position");
                    let n: Vec<[f32; 3]> = data(&g, "normal");
                    assert!(p.iter().all(|p| p[2].abs() <= depth / 2.));
                    assert!(n.iter().any(|n| n[2] > 0. && n[2] < 1.) || resolution == 1);
                    assert!(
                        n.iter()
                            .all(|n| (n.iter().map(|v| v * v).sum::<f32>() - 1.).abs() < 1e-5)
                    );
                    for axis in 0..2 {
                        for fold in [f32::min as fn(f32, f32) -> f32, f32::max] {
                            let expected = outline.iter().map(|p| p[axis]).reduce(fold).unwrap();
                            let actual = p.iter().map(|p| p[axis]).reduce(fold).unwrap();
                            assert_eq!(actual, expected);
                        }
                    }
                }
            }
        }
        for reverse in [false, true] {
            let mut outline = SQUARE.to_vec();
            let mut hole = vec![[-0.3, -0.3], [-0.3, 0.3], [0.3, 0.3], [0.3, -0.3]];
            if reverse {
                outline.reverse();
                hole.reverse();
            }
            let g = extrude(
                json!({"name":"e","outline":outline,"holes":[hole],"depth":0.3,"bevel_depth":0.03}),
            )
            .unwrap();
            watertight(&g, "e").unwrap();
        }
        for options in [
            json!({"outline":SQUARE,"bevel_depth":-0.1}),
            json!({"outline":SQUARE,"bevel_resolution":0}),
            json!({"outline":SQUARE,"bevel_resolution":33}),
        ] {
            assert!(extrude(options).unwrap_err().to_string().contains("bevel"));
        }
    }

    #[test]
    fn oversized_bevel_matches_maximum_exactly() {
        for (outline, depth) in [
            (SQUARE.to_vec(), 0.1),
            (vec![[0., 0.], [2., 0.], [2., 0.01], [0., 0.01]], 1.),
        ] {
            let oversized =
                extrude(json!({"name":"e","outline":outline,"depth":depth,"bevel_depth":100.}))
                    .unwrap();
            // Exercise both the depth bound and the thin profile clearance bound.
            let maximum = if depth == 0.1 {
                depth / 2.
            } else {
                let merge = 2. * 8. * f32::EPSILON;
                let bound = (f64::from(0.01f32) - f64::from(merge)) / (2. * f64::from(2f32.sqrt()));
                let rounded = bound as f32;
                if f64::from(rounded) >= bound {
                    rounded.next_down()
                } else {
                    rounded
                }
            };
            assert_eq!(
                oversized,
                extrude(json!({"name":"e","outline":outline,"depth":depth,"bevel_depth":maximum}))
                    .unwrap()
            );
            watertight(&oversized, "e").unwrap();
        }
    }

    #[test]
    fn corners_split_above_the_smooth_angle() {
        // A 64-gon has 5.6° corners: smooth walls. A square's 90° corners: flat walls.
        let circle: Vec<[f32; 2]> = (0..64)
            .map(|i| {
                let a = i as f32 * std::f32::consts::TAU / 64.;
                [a.cos(), a.sin()]
            })
            .collect();
        for (outline, smooth) in [(circle, true), (SQUARE.to_vec(), false)] {
            let g = extrude(json!({"name":"e","outline":outline})).unwrap();
            watertight(&g, "e").unwrap();
            let p: Vec<[f32; 3]> = data(&g, "position");
            let n: Vec<[f32; 3]> = data(&g, "normal");
            let uv: Vec<[f32; 2]> = data(&g, "TEXCOORD_0");
            assert!(uv.iter().flatten().all(|c| (0. ..=1.).contains(c)));
            for (p, n) in p.iter().zip(&n) {
                assert!(((n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() - 1.).abs() < 1e-5);
                if n[2] == 0. {
                    let radial = (n[0] * p[0] + n[1] * p[1]) / (p[0] * p[0] + p[1] * p[1]).sqrt();
                    if smooth {
                        assert!(radial > 0.9999, "{p:?} {n:?}");
                    } else {
                        assert!(
                            (n[0].abs() == 1. && n[1] == 0.) || (n[1].abs() == 1. && n[0] == 0.),
                            "{n:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn uvs_follow_the_documented_axes() {
        let g = extrude(json!({"name":"e","outline":[[0,0],[2,0],[2,1],[0,1]]})).unwrap();
        let p: Vec<[f32; 3]> = data(&g, "position");
        let n: Vec<[f32; 3]> = data(&g, "normal");
        let uv: Vec<[f32; 2]> = data(&g, "TEXCOORD_0");
        for ((p, n), uv) in p.iter().zip(&n).zip(&uv) {
            if n[2] == 1. {
                assert_eq!(*uv, [p[0] / 2., 1. - p[1]]);
            } else if n[2] == -1. {
                assert_eq!(*uv, [1. - p[0] / 2., 1. - p[1]]);
            } else {
                assert_eq!(uv[1], if p[2] > 0. { 0. } else { 1. });
            }
        }
        // Wall u runs by length from the first point [0,0] around the perimeter of 6.
        let wall = |at: [f32; 2]| -> Vec<f32> {
            p.iter()
                .zip(&n)
                .zip(&uv)
                .filter(|((p, n), _)| n[2] == 0. && p[0] == at[0] && p[1] == at[1] && p[2] > 0.)
                .map(|(_, uv)| uv[0])
                .collect()
        };
        assert_eq!(wall([0., 0.]), [1., 0.]);
        assert_eq!(wall([2., 0.]), [2. / 6., 2. / 6.]);
        assert_eq!(wall([2., 1.]), [3. / 6., 3. / 6.]);
    }

    fn assert_triangle_caps(mut outline: [[f32; 2]; 3], area: f64) {
        for _ in 0..3 {
            let g = extrude(json!({"name":"e","outline":outline})).unwrap();
            watertight(&g, "e").unwrap();
            let p: Vec<[f32; 3]> = data(&g, "position");
            let indices: Vec<usize> = data(&g, "indices");
            let mut areas = [0.; 2];
            for t in indices.chunks_exact(3) {
                let [mut a, mut b, mut c] = [t[0], t[1], t[2]].map(|i| p[i].map(f64::from));
                if a[2] == b[2] && b[2] == c[2] {
                    // Use the origin as the subtraction anchor for the exact test areas.
                    if b[..2] == [0., 0.] {
                        (a, b, c) = (b, c, a);
                    } else if c[..2] == [0., 0.] {
                        (a, b, c) = (c, a, b);
                    }
                    let cross = b[0] * c[1] - b[1] * c[0];
                    assert!(cross * a[2] > 0., "{outline:?}");
                    areas[usize::from(a[2] < 0.)] += cross.abs() / 2.;
                }
            }
            assert_eq!(areas, [area; 2], "{outline:?}");
            outline.rotate_left(1);
        }
    }

    #[test]
    fn thin_triangle_survives_fill_classification() {
        assert_triangle_caps([[0., 0.], [10000., 10001.], [20001., 20003.]], 0.5);
    }

    #[test]
    fn small_corner_survives_cleanup() {
        assert_triangle_caps([[1., 1.], [1e-18, 0.], [0., 0.]], f64::from(1e-18_f32) / 2.);
    }

    #[test]
    fn caps_survive_extreme_coordinate_scales() {
        for scale in [f32::from_bits(1), 1e-30, 1e30, f32::MAX] {
            assert_triangle_caps(
                [[0., 0.], [scale, 0.], [0., scale]],
                f64::from(scale).powi(2) / 2.,
            );
        }
        let tiny = f32::from_bits(1);
        assert_triangle_caps(
            [[f32::MAX, f32::MAX], [tiny, 0.], [0., 0.]],
            f64::from(f32::MAX) * f64::from(tiny) / 2.,
        );
    }

    #[test]
    fn near_collinear_chain_stays_in_the_shell() {
        let outline = [
            [0., 0.],
            [1., 1e-18],
            [2., 0.],
            [3., 1e-18],
            [4., 0.],
            [4., 1.],
            [0., 1.],
        ];
        let g = extrude(json!({"name":"e","outline":outline})).unwrap();
        watertight(&g, "e").unwrap();
        let p: Vec<[f32; 3]> = data(&g, "position");
        for [x, y] in outline {
            assert!(p.contains(&[x, y, 0.5]));
        }
    }

    #[test]
    fn far_thin_and_reordered_outlines_stay_closed_and_outward() {
        for outline in [
            // Far from the origin: f32 products there would cancel the area.
            json!([[4096, 4096], [4097, 4096], [4097, 4097], [4096, 4097]]),
            // Thin but valid.
            json!([[0, 0], [1, 0], [1, 0.000_01], [0, 0.000_01]]),
            // The first point lies mid-edge, and the winding is clockwise.
            json!([[1, 0], [0, 0], [0, 1], [2, 1], [2, 0]]),
        ] {
            let g = extrude(json!({"name":"e","outline":outline,"depth":0.1})).unwrap();
            watertight(&g, "e").unwrap_or_else(|e| panic!("{outline}: {e}"));
        }
        // The supplied first point anchors the wall seam even when the winding is reversed.
        let g = extrude(json!({"name":"e","outline":[[1,0],[0,0],[0,1],[2,1],[2,0]]})).unwrap();
        let p: Vec<[f32; 3]> = data(&g, "position");
        let n: Vec<[f32; 3]> = data(&g, "normal");
        let uv: Vec<[f32; 2]> = data(&g, "TEXCOORD_0");
        let seam: Vec<f32> = p
            .iter()
            .zip(&n)
            .zip(&uv)
            .filter(|((p, n), _)| n[2] == 0. && p[0] == 1. && p[1] == 0. && p[2] > 0.)
            .map(|(_, uv)| uv[0])
            .collect();
        assert_eq!(seam, [1., 0.]);
    }

    /// Every malformed input is an ordinary error, never a panic.
    #[test]
    fn malformed_inputs_error_without_panicking() {
        let square = json!([[0, 0], [1, 0], [1, 1], [0, 1]]);
        let shapes = [
            json!([]),
            json!([[0, 0]]),
            json!([[0, 0], [0, 0], [0, 0]]),
            json!([[0, 0], [1, 0]]),
        ];
        let mut cases: Vec<Value> = shapes
            .iter()
            .map(|s| json!({"name":"e","outline":s}))
            .collect();
        cases.extend(
            shapes
                .iter()
                .map(|s| json!({"name":"e","outline":square,"holes":[s]})),
        );
        cases.extend([
            json!({"name":"e","outline":square,"holes":[[], []]}),
            json!({"name":"e","outline":square,"depth":-1}),
            json!({"name":"","outline":square}),
            json!({"name":"e"}),
            json!({"name":"e","outline":[[0]]}),
            json!({"name":"e","outline":"square"}),
        ]);
        for case in cases {
            let text = case.to_string();
            let outcome = std::panic::catch_unwind(|| evaluate(&text));
            assert!(
                outcome.expect(&format!("{text} panicked")).is_err(),
                "{text}"
            );
        }
    }

    #[test]
    fn point_contacts_close_caps_and_walls() {
        use std::collections::BTreeMap;
        let outline = json!([[0, 0], [1, 0], [1, 1], [0, 1]]);
        for (holes, pinch, walls, area) in [
            (
                json!([[[0.5, 0], [0.7, 0.3], [0.3, 0.3]]]),
                Some(([0.5, 0.], 4)),
                8,
                0.94,
            ),
            (
                json!([[[0.5, 1e-8], [0.7, 0.3], [0.3, 0.3]]]),
                None,
                7,
                0.940000002,
            ),
            (
                json!([
                    [[0.25, 0.25], [0.5, 0.25], [0.5, 0.5], [0.25, 0.5]],
                    [[0.5, 0.5], [0.75, 0.5], [0.75, 0.75], [0.5, 0.75]]
                ]),
                Some(([0.5, 0.5], 4)),
                12,
                0.875,
            ),
            (
                json!([
                    [[0.5, 0.5], [0.25, 0.375], [0.25, 0.625]],
                    [[0.5, 0.5], [0.625, 0.25], [0.75, 0.375]],
                    [[0.5, 0.5], [0.75, 0.625], [0.625, 0.75]]
                ]),
                Some(([0.5, 0.5], 6)),
                13,
                0.921875,
            ),
        ] {
            let g =
                extrude(json!({"name":"e","outline":outline,"holes":holes,"depth":0.5})).unwrap();
            let positions: Vec<[f64; 3]> = data(&g, "position");
            let indices: Vec<usize> = data(&g, "indices");
            let mut edges = BTreeMap::<_, usize>::new();
            let (mut wall_triangles, mut cap_area) = (0, 0.);
            for t in indices.chunks_exact(3) {
                let [a, b, c] = [positions[t[0]], positions[t[1]], positions[t[2]]];
                if a[2] == b[2] && b[2] == c[2] {
                    let twice_area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                    assert!(twice_area * a[2] > 0.);
                    if a[2] > 0. {
                        cap_area += twice_area * 0.5;
                    }
                } else {
                    assert!((a[0] != b[0] || a[1] != b[1]) || (a[0] != c[0] || a[1] != c[1]));
                    wall_triangles += 1;
                }
                let key = |p: [f64; 3]| p.map(|x| (x + 0.).to_bits());
                for (p, q) in [(a, b), (b, c), (c, a)] {
                    assert_ne!(key(p), key(q));
                    *edges.entry((key(p), key(q))).or_default() += 1;
                }
            }
            for (&(a, b), &count) in &edges {
                let expected = pinch
                    .filter(|(p, _)| a[..2] == p.map(f64::to_bits) && a[..2] == b[..2])
                    .map_or(1, |(_, walls)| walls / 2);
                assert_eq!(
                    count,
                    expected,
                    "{holes}: {:?} to {:?}",
                    a.map(f64::from_bits),
                    b.map(f64::from_bits)
                );
                assert_eq!(edges.get(&(b, a)), Some(&count), "{holes}");
            }
            assert_eq!(wall_triangles, 2 * walls, "{holes}");
            assert!(
                (cap_area - area).abs() < 1e-7,
                "{holes}: area {cap_area} != {area}"
            );
        }
    }

    #[test]
    fn exact_cap_triangulates_point_contacts() {
        let mut rings = vec![
            vec![point(0., 0.), point(1., 0.), point(1., 1.), point(0., 1.)],
            vec![
                point(0.5, 0.),
                point(0.25, 0.375),
                point(0.5, 0.5),
                point(0.75, 0.375),
            ],
            vec![point(0.5, 0.5), point(0.375, 0.75), point(0.625, 0.75)],
        ];
        validate(&mut rings).unwrap();
        assert!(cap_matches(&rings, &mut triangulate_cap(&rings).unwrap()));
    }

    fn oblique_gap() -> ([[f64; 2]; 4], [[f64; 2]; 3]) {
        let angle = 100_f64.to_radians();
        let (sin, cos) = angle.sin_cos();
        let rotate = |[x, y]: [f64; 2]| [x * cos - y * sin, x * sin + y * cos];
        let outline = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]].map(rotate);
        let hole = [[0.5, 1e-8], [0.7, 0.3], [0.3, 0.3]].map(rotate);
        (outline, hole)
    }

    #[test]
    fn oblique_sub_tolerance_gap_stays_open() {
        let (outline, hole) = oblique_gap();
        let g = extrude(json!({"name":"e","outline":outline,"holes":[hole],"depth":0.01})).unwrap();
        watertight(&g, "e").unwrap();
    }

    #[test]
    fn oblique_gap_is_closed_in_all_quarter_turns() {
        let (mut outline, mut hole) = oblique_gap();
        let mut rings: Vec<Vec<_>> = [outline.to_vec(), hole.to_vec()]
            .into_iter()
            .map(|ring| {
                ring.into_iter()
                    .map(|[x, y]| point(x as f32 + 0., y as f32 + 0.))
                    .collect()
            })
            .collect();
        rings[1][1..].reverse();
        validate(&mut rings).unwrap();
        assert!(cap_matches(&rings, &mut triangulate_cap(&rings).unwrap()));
        for _ in 0..4 {
            let g =
                extrude(json!({"name":"e","outline":outline,"holes":[hole],"depth":0.01})).unwrap();
            watertight(&g, "e").unwrap();
            outline = outline.map(|[x, y]| [-y, x]);
            hole = hole.map(|[x, y]| [-y, x]);
        }
    }

    #[test]
    fn invalid_ring_relationships_name_edges() {
        for (outline, holes, reason) in [
            // Proper crossing and a crossing exactly at ring vertices.
            (
                json!(SQUARE),
                json!([[[-0.5, -0.5], [1.5, -0.5], [0, 0.5]]]),
                "cross",
            ),
            (
                json!(SQUARE),
                json!([[[1, -0.5], [0, 0], [1, 0.5], [2, 0]]]),
                "cross",
            ),
            // Inward notch returning to the shell, and a hole touching itself.
            (
                json!([[-2, -2], [2, -2], [2, 2], [0, 2], [0, -2], [-1, 1], [-2, 2]]),
                json!([]),
                "touch itself",
            ),
            (
                json!(SQUARE),
                json!([[
                    [0, 0],
                    [0.5, 0],
                    [0.5, 0.5],
                    [0, 0],
                    [0, -0.5],
                    [-0.25, -0.5]
                ]]),
                "touch itself",
            ),
            // Positive-length shell/hole and hole/hole overlap.
            (
                json!(SQUARE),
                json!([[[-0.5, -1], [0.5, -1], [0, 0]]]),
                "share a segment",
            ),
            (
                json!(SQUARE),
                json!([
                    [[0, 0], [0.5, -0.5], [0.5, 0]],
                    [[0, 0], [0.5, 0], [0.5, 0.5]]
                ]),
                "share a segment",
            ),
            (json!(SQUARE), json!([[[2, 2], [3, 2], [3, 3]]]), "inside"),
            (
                json!(SQUARE),
                json!([[[1, 0], [2, -0.5], [2, 0.5]]]),
                "inside",
            ),
            (
                json!(SQUARE),
                json!([
                    [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
                    [[0, 0], [0.25, 0], [0, 0.25]]
                ]),
                "nest",
            ),
            // A single hole spanning the shell, and two holes forming a chain across it.
            (
                json!(SQUARE),
                json!([[[0, -1], [0.5, 0], [0, 1], [-0.5, 0]]]),
                "disconnect",
            ),
            (
                json!(SQUARE),
                json!([
                    [[0, -1], [0.5, -0.5], [0, 0], [-0.5, -0.5]],
                    [[0, 0], [0.5, 0.5], [0, 1], [-0.5, 0.5]]
                ]),
                "disconnect",
            ),
            // A closed chain of holes enclosing an island of material.
            (
                json!(SQUARE),
                json!([
                    [[0, -0.5], [-0.5, 0], [-0.5, -0.5]],
                    [[-0.5, 0], [0, 0.5], [-0.5, 0.5]],
                    [[0, 0.5], [0.5, 0], [0.5, 0.5]],
                    [[0.5, 0], [0, -0.5], [0.5, -0.5]]
                ]),
                "disconnect",
            ),
        ] {
            let error = extrude(json!({"outline":outline,"holes":holes}))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(reason) && error.contains(": edges [") && error.contains(" and ["),
                "{outline} {holes}: {error}"
            );
        }
    }

    #[test]
    fn invalid_outlines_fail_with_a_reason() {
        for (options, reason) in [
            (json!({"name":"e","outline":[[0,0],[1,0]]}), "area"),
            (json!({"name":"e","outline":[[0,0],[1,0],[2,0]]}), "area"),
            // A spike folding back along its own edge.
            (
                json!({"name":"e","outline":[[0,0],[2,0],[1,0],[1,1]]}),
                "touch",
            ),
            (
                json!({"name":"e","outline":[[0,0],[2,2],[2,0],[0,1]]}),
                "cross",
            ),
            (
                json!({"name":"e","outline":SQUARE,"holes":[[[2,2],[3,2],[3,3]]]}),
                "inside",
            ),
            (
                json!({"name":"e","outline":SQUARE,"holes":[[[-0.5,-0.5],[1.5,-0.5],[0,0.5]]]}),
                "cross",
            ),
            (json!({"name":"e","outline":SQUARE,"depth":0}), "depth"),
            (json!({"name":"e/x","outline":SQUARE}), "name"),
        ] {
            let error = extrude(options.clone()).unwrap_err().to_string();
            assert!(error.contains(reason), "{options}: {error}");
        }
        assert!(serde_json::from_str::<Options>(r#"{"name":"e","outline":[],"hole":[]}"#).is_err());
    }
}
