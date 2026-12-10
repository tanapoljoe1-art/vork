//! gradient.rs — gradient model and GPU instance layout.
//!
//! Packs gradient parameters and stops into the `PathGradientData` WGSL struct
//! layout (`wgsl/path-gradient.wgsl`; 328 words / 1312 bytes, with the last 272
//! words holding freeform gradient points, colors, slopes, and reaches).
//!
//! Semantics:
//! - the gradient a node draws is its top fill's paint (`moda_scene::paint`);
//!   this module builds the paint it is handed;
//! - conic gradient strokes are not drawn yet (`strokeGradientMeta.x` ∈
//!   {0,1,2}); a conic, image, video, or shader stroke paints nothing;
//! - stops are clamped to `[0, 1]` and sorted, preserving duplicate positions
//!   for hard stops (matching CSS and SVG/PDF);
//! - stop colors parse via `color_to_normalized_rgba` (no `"transparent"`
//!   keyword, no lowercase retry), falling back to opaque white on parse failure.

use bytemuck::{Pod, Zeroable};
use moda_scene::paint::{
    self as scene_paint, ConicGradientPaint, FreeformGradientPaint, GradientStop as PaintStop,
    GradientStopRange, GradientStops, LinearGradientPaint, Paint, PaintPoint, RadialGradientPaint, Stroke,
    StrokeGradientMode, MAX_FREEFORM_POINTS,
};
use moda_scene::types::RawNode;
use moda_scene::value::Value;

use crate::color::{color_to_normalized_rgba, Rgba};

// ---------------------------------------------------------------------------
// GPU instance ABI — `PathGradientData` (wgsl/path-gradient.wgsl)
// ---------------------------------------------------------------------------

/// The 1312-byte `PathGradientData` storage-buffer instance. Field order and
/// offsets mirror the WGSL struct exactly (linear layout, no implicit padding:
/// every vec2 lands on an 8-byte and every vec4/array on a 16-byte boundary).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GradientInstance {
    /// floats 0..16 — column-major model matrix.
    pub model_matrix: [f32; 16],
    /// floats 16..20 — gradient fill: white with a = node opacity; solid
    /// fill: real color (a × opacity); stroke-only overlay: (0,0,0,0).
    pub color: [f32; 4],
    /// floats 20..24 — [vertexOffset, vertexCount, depth, fillType]
    /// (fillType: 0 solid, 1 linear, 2 radial, 3 conic, 4 diamond,
    /// 5 freeform). NOTE: depth in .z —
    /// different from path-solid/pattern (.w).
    pub path_info: [f32; 4],
    /// floats 24..28 — gradient stroke: white with a = node opacity; solid
    /// stroke: real color (a × opacity).
    pub stroke_color: [f32; 4],
    /// floats 28..30 — linear start point OR radial/conic center (% 0-100).
    pub gradient_start: [f32; 2],
    /// floats 30..32 — linear end point OR radial radiusX/radiusY (%).
    pub gradient_end: [f32; 2],
    /// floats 32..36 — the box gradient percentages span, [minX, minY, w, h]
    /// in node-local space: the path's geometric bounds, not the stroke's
    /// ([`gradient_box`]).
    pub bounds: [f32; 4],
    /// Word 36 — number of freeform points.
    pub freeform_count: u32,
    /// float 37 — `node.strokeWidth || 1`.
    pub stroke_width: f32,
    /// float 38 — radial rotation OR conic start angle, radians.
    pub gradient_rotation: f32,
    /// The fill's interpolation space + 8 × dither (`GradientOptions::shader_flags`).
    pub gradient_flags: f32,
    pub fill_stop_range: GradientStopRange,
    pub stroke_stop_range: GradientStopRange,
    pub page_clip_bounds: [f32; 4],
    pub stroke_gradient_start: [f32; 2],
    pub stroke_gradient_end: [f32; 2],
    /// x = paint type (0 solid, 1 linear, 2 radial, 4 diamond),
    /// z = rotation (radians), w = stroke placement and gradient flags.
    pub stroke_gradient_meta: [f32; 4],
    /// floats 56..120 — freeform fill (fillType 5): per point
    /// `[x%, y%, spread%, link]`, `link` 0 = a lone point, 1 = joined to the
    /// next point (a line segment), 2 = a line's last point ([`pack_freeform`]).
    pub freeform_points: [[f32; 4]; MAX_FREEFORM_POINTS],
    /// floats 120..184 — the freeform points' straight RGBA.
    pub freeform_colors: [[f32; 4]; MAX_FREEFORM_POINTS],
    /// floats 184..312 — each freeform point's colour slope per box px,
    /// RGBA along x at `2i`, along y at `2i + 1` ([`freeform_slopes`]).
    pub freeform_slopes: [[f32; 4]; 2 * MAX_FREEFORM_POINTS],
    /// floats 312..328 — each freeform point's slope reach (box px), point
    /// `i` at `[i / 4][i % 4]`.
    pub freeform_reach: [[f32; 4]; MAX_FREEFORM_POINTS / 4],
}

const _: () = assert!(core::mem::size_of::<GradientInstance>() == 1312);

/// Path paint prepared on the CPU. The frame resolves GPU stop ranges when collecting its draws.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientBody {
    pub instance: GradientInstance,
    pub fill_stops: GradientStops,
    pub stroke_stops: GradientStops,
}

// Placement and depth passes see the same geometry record before its stop ranges are assigned.
impl std::ops::Deref for GradientBody {
    type Target = GradientInstance;

    fn deref(&self) -> &Self::Target { &self.instance }
}

impl std::ops::DerefMut for GradientBody {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.instance }
}

// ---------------------------------------------------------------------------
// Gradient model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradientStop {
    pub offset: f64,
    pub color: Rgba,
}

/// How far outside its box a gradient point may sit, and the largest radial radius, in percent of the box (a
/// safety bound against overflow, not a design limit: one gradient spread over several layers places each layer's
/// ends and radii far outside it). The WGSL (`path-gradient`, `shape-gradient`, `mask-coverage`) uses the same bound.
pub const MAX_POINT_PERCENTAGE: f64 = 100_000.0;
const MAX_RADIAL_RADIUS: f64 = 100_000.0;

fn clamp_point(p: (f64, f64)) -> (f64, f64) {
    (
        p.0.clamp(-MAX_POINT_PERCENTAGE, MAX_POINT_PERCENTAGE),
        p.1.clamp(-MAX_POINT_PERCENTAGE, MAX_POINT_PERCENTAGE),
    )
}

/// Normalize rotation angle in degrees to `[0, 360)`.
fn normalize_rotation_degrees(r: f64) -> f64 {
    let mut normalized = r % 360.0;
    if normalized < 0.0 {
        normalized += 360.0;
    }
    normalized
}

/// Parse gradient stops from a raw `[offset, color, offset, color, …]` JSON array.
pub fn parse_gradient_stops(color_stops: Option<&Vec<Value>>) -> Vec<GradientStop> {
    match color_stops {
        None => parse_stop_pairs(std::iter::empty()),
        Some(a) => parse_stop_pairs(a.chunks(2).map(|c| {
            (
                c[0].as_f64().unwrap_or(0.0),
                c.get(1).and_then(Value::as_str),
            )
        })),
    }
}

/// [`parse_gradient_stops`] for a paint's stops.
pub fn parse_paint_stops(stops: &[PaintStop]) -> Vec<GradientStop> {
    parse_stop_pairs(stops.iter().map(|s| (s.offset, s.color.as_str())))
}

/// `(offset, color)` pairs → validated stops. A non-number offset arrives as
/// 0 (JS would carry NaN; unreachable on valid scenes), a non-string colour
/// (variable refs) as white.
fn parse_stop_pairs<'a>(pairs: impl Iterator<Item = (f64, Option<&'a str>)>) -> Vec<GradientStop> {
    let white = Rgba {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };
    let mut stops: Vec<GradientStop> = Vec::new();

    for (offset, color_value) in pairs {
        // The gradient line can have stops on either side of the painted box.
        // Keep their interval representable when it is uploaded as f32.
        let limit = f64::from(f32::MAX) / 4.0;
        let validated_offset = if offset.is_finite() { offset.clamp(-limit, limit) } else { 0.0 };
        let color = match color_value {
            Some(s) => color_to_normalized_rgba(s).unwrap_or(white),
            None => white, // unresolved variable refs / non-string stop colors fall back to white
        };
        let clamped = Rgba {
            r: color.r.clamp(0.0, 1.0),
            g: color.g.clamp(0.0, 1.0),
            b: color.b.clamp(0.0, 1.0),
            a: color.a.clamp(0.0, 1.0),
        };
        stops.push(GradientStop {
            offset: validated_offset,
            color: clamped,
        });
    }

    if stops.is_empty() {
        stops.push(GradientStop {
            offset: 0.0,
            color: white,
        });
    }

    // Sort by offset (stable: stops at one position keep their order, a hard stop).
    stops.sort_by(|a, b| a.offset.partial_cmp(&b.offset).unwrap());
    stops
}

fn pack_gradient_stops(stops: &[GradientStop]) -> GradientStops {
    scene_paint::pack_gradient_stops(stops.iter().map(|stop| {
        let Rgba { r, g, b, a } = stop.color;
        (stop.offset, [r, g, b, a])
    }))
}

pub const EMPTY_FREEFORM: [[f32; 4]; MAX_FREEFORM_POINTS] = [[0.0; 4]; MAX_FREEFORM_POINTS];

// ---------------------------------------------------------------------------
// Node paint views (E3.1 P3: every read goes through `moda_scene::paint`)
// ---------------------------------------------------------------------------
//
// The paint the body draws is the node's top visible fill (`paint::top_fill`):
// its `type` is the route. No fill, or a colour that doesn't parse, draws
// nothing (there is no default fill or stroke colour).
// A paint stack draws each layer as its own clone (`layers`, E3.1 P6), so
// this is the layer being drawn.

/// The node's top fill paint (`None`: no fill).
pub fn fill_paint(node: &RawNode) -> Option<Paint> {
    scene_paint::top_fill(node).map(|f| f.paint)
}

/// The node's top stroke (`None`: no stroke paint).
pub fn top_stroke(node: &RawNode) -> Option<Stroke> {
    scene_paint::top_stroke(node)
}

fn is_gradient(paint: &Paint) -> bool {
    matches!(
        paint,
        Paint::Linear(_)
            | Paint::Radial(_)
            | Paint::Conic(_)
            | Paint::Diamond(_)
            | Paint::Freeform(_)
    )
}

/// A gradient's stop (or freeform point) colours, parsed as stops are:
/// unparseable → white; a freeform gradient's first [`MAX_FREEFORM_POINTS`].
fn gradient_colors(paint: &Paint) -> Vec<Rgba> {
    match paint {
        Paint::Freeform(f) => f
            .points
            .iter()
            .take(MAX_FREEFORM_POINTS)
            .map(|p| point_color(&p.color))
            .collect(),
        _ => parse_paint_stops(scene_paint::paint_stops(paint).unwrap_or(&[]))
            .iter()
            .map(|s| s.color)
            .collect(),
    }
}

/// `hasGradientFill`: the top fill is a gradient.
pub fn has_gradient_fill(node: &RawNode) -> bool {
    fill_paint(node).as_ref().is_some_and(is_gradient)
}

/// Fully transparent: what no paint (or an unparseable colour) draws.
pub const NO_PAINT: Rgba = Rgba {
    r: 0.0,
    g: 0.0,
    b: 0.0,
    a: 0.0,
};

/// The colour a solid fill paints; transparent for no fill or an unparseable
/// colour.
pub fn solid_fill_color(paint: Option<&Paint>) -> Rgba {
    paint.and_then(Paint::solid_rgba).unwrap_or(NO_PAINT)
}

/// Whether the fill can contribute alpha. This is intentionally independent
/// of [`super::FillRoute`]: the gradient pipeline can be selected solely for a
/// gradient STROKE, while its fill remains the node's ordinary solid color.
/// Image, video and shader fills always paint (their source alpha is not
/// knowable from node fields).
pub fn fill_paints(node: &RawNode) -> bool {
    match fill_paint(node) {
        Some(ref p) if is_gradient(p) => gradient_colors(p).iter().any(|c| c.a > 0.0),
        Some(Paint::Image(_) | Paint::Video(_) | Paint::Program(_)) => true,
        p => solid_fill_color(p.as_ref()).a > 0.0,
    }
}

/// `getStrokeGradientType`: a gradient stroke is linear or radial ([Q6]:
/// conic and incomplete gradients read as the solid `stroke`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrokeGradientType {
    Linear,
    Radial,
}

fn stroke_gradient_type_of(stroke: &Stroke) -> Option<StrokeGradientType> {
    match stroke.paint {
        Paint::Linear(_) => Some(StrokeGradientType::Linear),
        Paint::Radial(_) | Paint::Diamond(_) => Some(StrokeGradientType::Radial),
        _ => None,
    }
}

pub fn stroke_gradient_type(node: &RawNode) -> Option<StrokeGradientType> {
    moda_scene::paint::with_top_stroke(node, |s| s.and_then(stroke_gradient_type_of))
}

/// Returns true if the node's top stroke is a supported gradient with positive width.
pub fn has_visible_gradient_stroke(node: &RawNode) -> bool {
    moda_scene::paint::with_top_stroke(node, |s| s.is_some_and(|s| stroke_gradient_type_of(s).is_some() && s.width > 0.0))
}

/// `hasStrokePaint`: the node has a visible stroke (any paint; a transparent
/// colour still counts, as hit testing sees the band).
pub fn has_stroke_paint(node: &RawNode) -> bool {
    moda_scene::paint::with_top_stroke(node, |s| s.is_some())
}

/// `getPaintedStrokeWidth`: the stroke width a body tessellates with, the top
/// stroke's width, `0.0` without a stroke.
pub fn painted_stroke_width(node: &RawNode) -> f64 {
    moda_scene::paint::with_top_stroke(node, |s| s.map_or(0.0, |s| s.width.max(0.0)))
}

fn stops_have_transparency(stops: &[PaintStop]) -> bool {
    stops.iter().any(|s| {
        s.color
            .as_str()
            .and_then(color_to_normalized_rgba)
            .is_some_and(|c| c.a < 1.0)
    })
}

/// `gradientHasTransparency`: the top fill is a gradient with a translucent
/// stop (or freeform point).
pub fn gradient_has_transparency(node: &RawNode) -> bool {
    match fill_paint(node) {
        Some(Paint::Freeform(f)) => {
            f.points.is_empty()
                || gradient_colors(&Paint::Freeform(f))
                    .iter()
                    .any(|c| c.a < 1.0)
        }
        Some(p) => scene_paint::paint_stops(&p).is_some_and(stops_have_transparency),
        None => false,
    }
}

/// Returns true if the node's top stroke is a gradient with at least one
/// translucent stop.
pub fn stroke_gradient_has_transparency(node: &RawNode) -> bool {
    moda_scene::paint::with_top_stroke(node, |s| {
        s.is_some_and(|s| {
            stroke_gradient_type_of(s).is_some()
                && scene_paint::paint_stops(&s.paint).is_some_and(stops_have_transparency)
        })
    })
}

// ---------------------------------------------------------------------------
// Paint builders
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct FillGradientPaint {
    pub fill_color: Rgba,
    /// 0 solid · 1 linear · 2 radial · 3 conic · 4 diamond · 5 freeform.
    pub fill_type: f32,
    pub gradient_start: [f32; 2],
    pub gradient_end: [f32; 2],
    pub gradient_rotation: f32,
    pub freeform_count: u32,
    pub gradient_stops: GradientStops,
    /// Freeform fills (fill type 5): [`pack_freeform`]'s points and colours;
    /// `freeform_count` counts them.
    pub freeform_points: [[f32; 4]; MAX_FREEFORM_POINTS],
    pub freeform_colors: [[f32; 4]; MAX_FREEFORM_POINTS],
    /// `GradientOptions::shader_flags` of a stop gradient (0 otherwise).
    pub gradient_flags: f32,
}

#[derive(Debug, Clone)]
pub struct StrokeGradientPaint {
    pub stroke_color: Rgba,
    pub stroke_gradient_start: [f32; 2],
    pub stroke_gradient_end: [f32; 2],
    pub stroke_gradient_meta: [f32; 4],
    pub stroke_gradient_stops: GradientStops,
}

fn pt(p: &PaintPoint) -> (f64, f64) {
    (p.x, p.y)
}

/// Validate and clamp a linear gradient's endpoints and stops (degenerate
/// `< 1%` spans fall back to `+50%` along X).
fn create_linear(l: &LinearGradientPaint) -> ((f64, f64), (f64, f64), Vec<GradientStop>) {
    let valid_start = clamp_point(pt(&l.start));
    let mut valid_end = clamp_point(pt(&l.end));
    let dx = valid_end.0 - valid_start.0;
    let dy = valid_end.1 - valid_start.1;
    if (dx * dx + dy * dy).sqrt() < 1.0 {
        valid_end.0 = valid_start.0 + 50.0;
    }
    (valid_start, valid_end, parse_paint_stops(&l.stops))
}

/// Validate and clamp a radial/diamond gradient's center, radii (zero defaults
/// to `50%`), rotation (radians), and stops.
fn create_radial(r: &RadialGradientPaint) -> ((f64, f64), (f64, f64), f64, Vec<GradientStop>) {
    let valid_center = clamp_point(pt(&r.center));
    let mut final_rx = r.radius_x.max(0.0).min(MAX_RADIAL_RADIUS);
    let mut final_ry = r.radius_y.max(0.0).min(MAX_RADIAL_RADIUS);
    let final_rotation = normalize_rotation_degrees(r.rotation).to_radians();
    if final_rx == 0.0 {
        final_rx = 50.0;
    }
    if final_ry == 0.0 {
        final_ry = 50.0;
    }
    (
        valid_center,
        (final_rx, final_ry),
        final_rotation,
        parse_paint_stops(&r.stops),
    )
}

/// Validate and clamp a conic gradient's center, start angle (radians), and stops.
fn create_conic(c: &ConicGradientPaint) -> ((f64, f64), f64, Vec<GradientStop>) {
    let valid_center = clamp_point(pt(&c.center));
    let angle_radians = normalize_rotation_degrees(c.angle).to_radians();
    (valid_center, angle_radians, parse_paint_stops(&c.stops))
}

/// A freeform point's colour, parsed as a stop's (unparseable or a variable
/// reference → white), clamped to 0..1.
fn point_color(color: &Value) -> Rgba {
    let c = color
        .as_str()
        .and_then(color_to_normalized_rgba)
        .unwrap_or(Rgba {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 1.0,
        });
    Rgba {
        r: c.r.clamp(0.0, 1.0),
        g: c.g.clamp(0.0, 1.0),
        b: c.b.clamp(0.0, 1.0),
        a: c.a.clamp(0.0, 1.0),
    }
}

/// Pack a freeform gradient for `calculateFreeformColor` (`path-gradient.wgsl`):
/// `(count, points, colors)`. Only the first [`MAX_FREEFORM_POINTS`] points are
/// included: lone points first, then each line of two or more points (by first
/// appearance), its points in array order, linked to the next (`link = 1`) up
/// to the last (`link = 2`). A line of one point is treated as a lone point.
/// Positions stay in `0..=100` box percent and spread in `%` (the shader scales
/// both by the gradient box).
pub fn pack_freeform(
    f: &FreeformGradientPaint,
) -> (
    u32,
    [[f32; 4]; MAX_FREEFORM_POINTS],
    [[f32; 4]; MAX_FREEFORM_POINTS],
) {
    let finite = |v: f64, or: f64| if v.is_finite() { v } else { or };
    let mut lone: Vec<&scene_paint::FreeformGradientPoint> = Vec::new();
    let mut lines: Vec<(f64, Vec<&scene_paint::FreeformGradientPoint>)> = Vec::new();
    for p in f.points.iter().take(MAX_FREEFORM_POINTS) {
        match p.line.filter(|l| l.is_finite()) {
            Some(id) => match lines.iter_mut().find(|(l, _)| *l == id) {
                Some((_, pts)) => pts.push(p),
                None => lines.push((id, vec![p])),
            },
            None => lone.push(p),
        }
    }
    for (_, pts) in &lines {
        if pts.len() == 1 {
            lone.push(pts[0]);
        }
    }
    let mut ordered: Vec<(&scene_paint::FreeformGradientPoint, f32)> =
        lone.into_iter().map(|p| (p, 0.0)).collect();
    for (_, pts) in lines.iter().filter(|(_, pts)| pts.len() > 1) {
        for (i, p) in pts.iter().enumerate() {
            ordered.push((p, if i + 1 < pts.len() { 1.0 } else { 2.0 }));
        }
    }
    let mut points = [[0.0f32; 4]; MAX_FREEFORM_POINTS];
    let mut colors = [[0.0f32; 4]; MAX_FREEFORM_POINTS];
    for (i, (p, link)) in ordered.iter().enumerate() {
        let spread = p.spread.map_or(0.0, |s| finite(s, 0.0).clamp(0.0, 100.0));
        points[i] = [
            finite(p.x, 50.0) as f32,
            finite(p.y, 50.0) as f32,
            spread as f32,
            *link,
        ];
        let c = point_color(&p.color);
        colors[i] = [c.r as f32, c.g as f32, c.b as f32, c.a as f32];
    }
    (ordered.len() as u32, points, colors)
}

/// Compute each packed freeform point's color slope (in box px) and reach:
/// the least-squares fit (weights `1/d⁴`, ridge `1e-3` of the trace) of the
/// color change to every other packed point; reach is twice the nearest other
/// point's distance. Line points (`link > 0`) keep no slope. `size` is the
/// gradient box's size.
pub fn freeform_slopes(
    count: u32,
    points: &[[f32; 4]; MAX_FREEFORM_POINTS],
    colors: &[[f32; 4]; MAX_FREEFORM_POINTS],
    size: [f32; 2],
) -> (
    [[f32; 4]; 2 * MAX_FREEFORM_POINTS],
    [[f32; 4]; MAX_FREEFORM_POINTS / 4],
) {
    let n = (count as usize).min(MAX_FREEFORM_POINTS);
    let at = |i: usize| {
        (
            points[i][0] as f64 * 0.01 * size[0] as f64,
            points[i][1] as f64 * 0.01 * size[1] as f64,
        )
    };
    let mut slopes = [[0.0f32; 4]; 2 * MAX_FREEFORM_POINTS];
    let mut reach = [[0.0f32; 4]; MAX_FREEFORM_POINTS / 4];
    for i in 0..n {
        if points[i][3] > 0.5 {
            continue;
        }
        let (px, py) = at(i);
        let (mut a, mut b, mut c) = (0.0f64, 0.0f64, 0.0f64);
        let mut near = f64::INFINITY;
        let mut bx = [0.0f64; 4];
        let mut by = [0.0f64; 4];
        for j in 0..n {
            let (qx, qy) = at(j);
            let (dx, dy) = (qx - px, qy - py);
            let d2 = dx * dx + dy * dy;
            if j == i || d2 <= 1e-12 {
                continue;
            }
            near = near.min(d2.sqrt());
            let w = 1.0 / (d2 * d2);
            a += w * dx * dx;
            b += w * dx * dy;
            c += w * dy * dy;
            for k in 0..4 {
                let dc = colors[j][k] as f64 - colors[i][k] as f64;
                bx[k] += w * dx * dc;
                by[k] += w * dy * dc;
            }
        }
        if !near.is_finite() {
            continue;
        }
        let ridge = 1e-3 * (a + c);
        let (aa, cc) = (a + ridge, c + ridge);
        let det = aa * cc - b * b;
        if !(det > 0.0) {
            continue;
        }
        for k in 0..4 {
            slopes[2 * i][k] = ((cc * bx[k] - b * by[k]) / det) as f32;
            slopes[2 * i + 1][k] = ((aa * by[k] - b * bx[k]) / det) as f32;
        }
        reach[i / 4][i % 4] = (2.0 * near) as f32;
    }
    (slopes, reach)
}

/// Build GPU fill-gradient paint data for one fill paint.
/// `transparent_solid_fill` zeros out solid fills for the pattern/shader
/// gradient-stroke overlay case.
pub fn fill_gradient_paint(
    paint: Option<&Paint>,
    transparent_solid_fill: bool,
) -> FillGradientPaint {
    let white = Rgba {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };
    match paint {
        Some(Paint::Linear(l)) => {
            let (start, end, stops) = create_linear(l);
            return FillGradientPaint {
                fill_color: white,
                fill_type: 1.0,
                gradient_start: [start.0 as f32, start.1 as f32],
                gradient_end: [end.0 as f32, end.1 as f32],
                gradient_rotation: 0.0,
                freeform_count: 0,
                gradient_stops: pack_gradient_stops(&stops),
                freeform_points: EMPTY_FREEFORM,
                freeform_colors: EMPTY_FREEFORM,
                gradient_flags: paint.map_or(0.0, |p| p.gradient_options().shader_flags()),
            };
        }
        Some(Paint::Conic(c)) => {
            let (center, angle, stops) = create_conic(c);
            return FillGradientPaint {
                fill_color: white,
                fill_type: 3.0,
                gradient_start: [center.0 as f32, center.1 as f32],
                gradient_end: [0.0, 0.0],
                gradient_rotation: angle as f32,
                freeform_count: 0,
                gradient_stops: pack_gradient_stops(&stops),
                freeform_points: EMPTY_FREEFORM,
                freeform_colors: EMPTY_FREEFORM,
                gradient_flags: paint.map_or(0.0, |p| p.gradient_options().shader_flags()),
            };
        }
        // Diamond is placed like the radial and ramps by the L1 distance
        // (fill type 4 in the gradient WGSL; E3.1 P6).
        Some(p @ (Paint::Radial(r) | Paint::Diamond(r))) => {
            let (center, radii, rotation, stops) = create_radial(r);
            return FillGradientPaint {
                fill_color: white,
                fill_type: if matches!(p, Paint::Diamond(_)) { 4.0 } else { 2.0 },
                gradient_start: [center.0 as f32, center.1 as f32],
                gradient_end: [radii.0 as f32, radii.1 as f32],
                gradient_rotation: rotation as f32,
                freeform_count: 0,
                gradient_stops: pack_gradient_stops(&stops),
                freeform_points: EMPTY_FREEFORM,
                freeform_colors: EMPTY_FREEFORM,
                gradient_flags: paint.map_or(0.0, |p| p.gradient_options().shader_flags()),
            };
        }
        Some(Paint::Freeform(f)) => {
            let (count, freeform_points, freeform_colors) = pack_freeform(f);
            return FillGradientPaint {
                fill_color: white,
                fill_type: 5.0,
                gradient_start: [0.0, 0.0],
                gradient_end: [0.0, 0.0],
                gradient_rotation: 0.0,
                freeform_count: count,
                gradient_stops: GradientStops::default(),
                freeform_points,
                freeform_colors,
                gradient_flags: 0.0,
            };
        }
        _ => {}
    }

    FillGradientPaint {
        fill_color: if transparent_solid_fill {
            Rgba {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 0.0,
            }
        } else {
            solid_fill_color(paint)
        },
        fill_type: 0.0,
        gradient_start: [0.0, 0.0],
        gradient_end: [0.0, 0.0],
        gradient_rotation: 0.0,
        freeform_count: 0,
        gradient_stops: GradientStops::default(),
        freeform_points: EMPTY_FREEFORM,
        freeform_colors: EMPTY_FREEFORM,
        gradient_flags: 0.0,
    }
}

/// [`fill_gradient_paint`] for the node's top fill.
pub fn build_fill_gradient_paint(
    node: &RawNode,
    transparent_solid_fill: bool,
) -> FillGradientPaint {
    fill_gradient_paint(fill_paint(node).as_ref(), transparent_solid_fill)
}

/// Build GPU stroke-gradient paint data for one stroke (`None`: no stroke,
/// transparent).
pub fn stroke_gradient_paint(stroke: Option<&Stroke>) -> StrokeGradientPaint {
    let white = Rgba {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };
    // E8.18: meta.w = how the gradient lies on the stroke (0 within, 1 along, 2 across).
    // Plus 4 × the paint's interpolation / dither flags (`GradientOptions::shader_flags`), decoded in the WGSL.
    let mode = match stroke.map(Stroke::gradient_mode) {
        Some(StrokeGradientMode::Along) => 1.0,
        Some(StrokeGradientMode::Across) => 2.0,
        _ => 0.0,
    } + 4.0 * stroke.map_or(0.0, |s| s.paint.gradient_options().shader_flags());
    match stroke.map(|s| &s.paint) {
        Some(Paint::Linear(l)) => {
            let (start, end, stops) = create_linear(l);
            StrokeGradientPaint {
                stroke_color: white,
                stroke_gradient_start: [start.0 as f32, start.1 as f32],
                stroke_gradient_end: [end.0 as f32, end.1 as f32],
                stroke_gradient_meta: [1.0, 0.0, 0.0, mode],
                stroke_gradient_stops: pack_gradient_stops(&stops),
            }
        }
        Some(p @ (Paint::Radial(r) | Paint::Diamond(r))) => {
            let (center, radii, rotation, stops) = create_radial(r);
            let kind = if matches!(p, Paint::Diamond(_)) {
                4.0
            } else {
                2.0
            };
            StrokeGradientPaint {
                stroke_color: white,
                stroke_gradient_start: [center.0 as f32, center.1 as f32],
                stroke_gradient_end: [radii.0 as f32, radii.1 as f32],
                stroke_gradient_meta: [kind, 0.0, rotation as f32, mode],
                stroke_gradient_stops: pack_gradient_stops(&stops),
            }
        }
        paint => StrokeGradientPaint {
            stroke_color: solid_stroke_color(paint),
            stroke_gradient_start: [0.0, 0.0],
            stroke_gradient_end: [0.0, 0.0],
            stroke_gradient_meta: [0.0, 0.0, 0.0, 0.0],
            stroke_gradient_stops: GradientStops::default(),
        },
    }
}

/// The colour a solid stroke paints; transparent for no stroke, a paint the
/// stroke lanes don't draw yet (image, video, shader, conic), or an
/// unparseable colour.
pub fn solid_stroke_color(paint: Option<&Paint>) -> Rgba {
    paint.and_then(Paint::solid_rgba).unwrap_or(NO_PAINT)
}

/// [`stroke_gradient_paint`] for the node's top stroke.
pub fn build_stroke_gradient_paint(node: &RawNode) -> StrokeGradientPaint {
    stroke_gradient_paint(top_stroke(node).as_ref())
}

/// `strokeWidth || 1`: the instance stroke width (the top stroke's).

pub fn instance_stroke_width(node: &RawNode) -> f32 {
    let w = scene_paint::node_stroke_style(node).width.unwrap_or(0.0);
    (if w == 0.0 { 1.0 } else { w }) as f32
}

/// The box a node's fill and stroke gradients span, node-local
/// `[x, y, w, h]`: the path's geometric bounds (`path_bounds`, from
/// `tess::path_bounds`), never the stroke — Illustrator's convention, and the
/// box the gradient handles and the SVG / PDF exports (`paintBox`) use. A
/// straight horizontal or vertical path has no extent across itself; that axis
/// spans the stroke's width, centred on the path. `fallback` (the tessellated
/// bounds) when the path has no bounds.
pub fn gradient_box(
    path_bounds: Option<[f64; 4]>,
    stroke_width: f64,
    fallback: [f32; 4],
) -> [f32; 4] {
    let Some([x0, y0, x1, y1]) = path_bounds else {
        return fallback;
    };
    let half = (stroke_width / 2.0).max(0.0);
    let axis = |lo: f64, hi: f64| {
        if hi > lo {
            (lo, hi - lo)
        } else {
            ((lo + hi) / 2.0 - half, 2.0 * half)
        }
    };
    let (x, w) = axis(x0, x1);
    let (y, h) = axis(y0, y1);
    [x as f32, y as f32, w as f32, h as f32]
}

/// Pack the full `PathGradientData` instance for one node.
/// `vertex_offset`/`vertex_count` are executor-time values; pass 0 at plan time
/// and fix up at upload.
#[allow(clippy::too_many_arguments)]
pub fn build_gradient_instance(
    node: &RawNode,
    model_matrix: [f32; 16],
    depth: f32,
    bounds: [f32; 4],
    page_clip_bounds: [f32; 4],
    stroke_only_overlay: bool,
) -> GradientBody {
    let opacity = node.f64("opacity").unwrap_or(1.0) as f32;
    let fill = build_fill_gradient_paint(node, stroke_only_overlay);
    let stroke = build_stroke_gradient_paint(node);
    let stroke_width = instance_stroke_width(node);
    let (freeform_slopes, freeform_reach) = if fill.fill_type == 5.0 {
        freeform_slopes(
            fill.freeform_count,
            &fill.freeform_points,
            &fill.freeform_colors,
            [bounds[2], bounds[3]],
        )
    } else {
        (
            [[0.0; 4]; 2 * MAX_FREEFORM_POINTS],
            [[0.0; 4]; MAX_FREEFORM_POINTS / 4],
        )
    };

    let instance = GradientInstance {
        model_matrix,
        color: [
            fill.fill_color.r as f32,
            fill.fill_color.g as f32,
            fill.fill_color.b as f32,
            fill.fill_color.a as f32 * opacity,
        ],
        path_info: [0.0, 0.0, depth, fill.fill_type],
        stroke_color: [
            stroke.stroke_color.r as f32,
            stroke.stroke_color.g as f32,
            stroke.stroke_color.b as f32,
            stroke.stroke_color.a as f32 * opacity,
        ],
        gradient_start: fill.gradient_start,
        gradient_end: fill.gradient_end,
        bounds,
        freeform_count: fill.freeform_count,
        stroke_width,
        gradient_rotation: fill.gradient_rotation,
        gradient_flags: fill.gradient_flags,
        fill_stop_range: [0; 2],
        stroke_stop_range: [0; 2],
        page_clip_bounds,
        stroke_gradient_start: stroke.stroke_gradient_start,
        stroke_gradient_end: stroke.stroke_gradient_end,
        stroke_gradient_meta: stroke.stroke_gradient_meta,
        freeform_points: fill.freeform_points,
        freeform_colors: fill.freeform_colors,
        freeform_slopes,
        freeform_reach,
    };
    GradientBody {
        instance,
        fill_stops: fill.gradient_stops,
        stroke_stops: stroke.stroke_gradient_stops,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moda_scene::value::json;

    fn raw(v: moda_scene::value::Value) -> RawNode {
        RawNode::from_value(v).unwrap()
    }

    fn stroked(stroke: moda_scene::value::Value) -> RawNode {
        raw(json!({"id": "n", "type": "rectangle", "strokes": [stroke]}))
    }

    #[test]
    fn painted_stroke_width_gates_on_paint_route_and_width() {
        // no stroke → 0.0 (there is no default black stroke)
        assert_eq!(
            painted_stroke_width(&raw(json!({"id": "n", "type": "rectangle"}))),
            0.0
        );
        // a stroke without a width is not a stroke layer
        assert_eq!(
            painted_stroke_width(&stroked(
                json!({"id": "stroke-0", "paint": {"type": "solid", "color": "#ff0000"}})
            )),
            0.0
        );
        // a hidden stroke paints nothing
        assert_eq!(
            painted_stroke_width(&stroked(json!({"id": "stroke-0", "visible": false,
                "paint": {"type": "solid", "color": "#ff0000"}, "width": 2.0}))),
            0.0
        );
        // solid stroke → width; transparent solid is still a route
        assert_eq!(
            painted_stroke_width(&stroked(
                json!({"id": "stroke-0", "paint": {"type": "solid", "color": "#ff0000"}, "width": 2.0})
            )),
            2.0
        );
        assert_eq!(
            painted_stroke_width(&stroked(
                json!({"id": "stroke-0", "paint": {"type": "solid", "color": "rgba(0,0,0,0)"}, "width": 2.0})
            )),
            2.0
        );
        // gradient strokes → width
        assert_eq!(
            painted_stroke_width(&stroked(json!({"id": "stroke-0", "width": 2.0,
                "paint": {"type": "linear", "start": {"x": 0.0, "y": 0.0}, "end": {"x": 1.0, "y": 0.0},
                          "stops": [{"offset": 0.0, "color": "#ff0000"}, {"offset": 1.0, "color": "#0000ff"}]}}))),
            2.0
        );
        assert_eq!(
            painted_stroke_width(&stroked(json!({"id": "stroke-0", "width": 2.0,
                "paint": {"type": "radial", "center": {"x": 50.0, "y": 50.0}, "radiusX": 50.0, "radiusY": 50.0,
                          "rotation": 0.0, "stops": []}}))),
            2.0
        );
        // width gate still applies with a paint
        assert_eq!(
            painted_stroke_width(&stroked(
                json!({"id": "stroke-0", "paint": {"type": "solid", "color": "#ff0000"}, "width": 0.0})
            )),
            0.0
        );
    }

    #[test]
    fn gradient_box_preserves_positive_extents_and_expands_collapsed_strokes() {
        let thin = 2.0f64.powi(-24);
        assert_eq!(
            gradient_box(Some([2.0, 3.0, 2.0 + thin, 23.0]), 4.0, [0.0; 4]),
            [2.0, 3.0, thin as f32, 20.0],
        );
        assert_eq!(
            gradient_box(Some([2.0, 3.0, 2.0, 23.0]), 4.0, [0.0; 4]),
            [0.0, 3.0, 4.0, 20.0],
        );
    }

    #[test]
    fn stop_parse_sort_keeps_signed_positions() {
        // A hard stop (two stops at 0.5) and a near-hard one (0.5 / 0.501) keep their positions: the shaders step
        // between stops closer than 0.001 and interpolate the rest, as CSS draws them.
        let stops_json = json!([0, "#ef476f", 0.5, "#ef476f", 0.5, "#118ab2", 1, "#118ab2"]);
        let stops = parse_gradient_stops(Some(stops_json.as_array().unwrap()));
        assert_eq!(stops.iter().map(|s| s.offset).collect::<Vec<_>>(), vec![0.0, 0.5, 0.5, 1.0]);
        assert!(stops[1].color.r > stops[1].color.b && stops[2].color.b > stops[2].color.r, "equal stops keep their order");
        let stops_json = json!([-0.5, "#ef476f", 0.501, "#118ab2", 0.5, "#ef476f", 1.5, "#118ab2"]);
        let stops = parse_gradient_stops(Some(stops_json.as_array().unwrap()));
        assert_eq!(stops.iter().map(|s| s.offset).collect::<Vec<_>>(), vec![-0.5, 0.5, 0.501, 1.5]);

        // Unparsable color → white; missing stops → single white stop.
        let stops = parse_gradient_stops(None);
        assert_eq!(stops.len(), 1);
        assert_eq!(stops[0].color.r, 1.0);
    }

    #[test]
    fn fill_dispatch_copies_the_bugs() {
        // A radial paint with zero radii and no stops: the radii default to
        // 50/50 and the stops to a single white stop. (Was: `fillPriority`
        // 'radial-gradient' with only linear fields present; the stored paint
        // type now routes, so that quirk is gone.)
        let node = raw(json!({
            "id": "n", "type": "rectangle",
            "fills": [{"id": "fill-0", "paint": {"type": "radial", "center": {"x": 50, "y": 50},
                       "radiusX": 0, "radiusY": 0, "rotation": 0, "stops": []}}]
        }));
        assert!(has_gradient_fill(&node));
        let paint = build_fill_gradient_paint(&node, false);
        assert_eq!(paint.fill_type, 2.0);
        assert_eq!(paint.gradient_start, [50.0, 50.0]);
        assert_eq!(paint.gradient_end, [50.0, 50.0]);
        assert_eq!(paint.gradient_stops.len(), 1);

        // Degenerate linear gradient (start == end) extends +50 in x.
        let node = raw(json!({
            "id": "n", "type": "rectangle",
            "fills": [{"id": "fill-0", "paint": {"type": "linear", "start": {"x": 50, "y": 50}, "end": {"x": 50, "y": 50}, "stops": [{"offset": 0, "color": "#ffbe0b"}, {"offset": 1, "color": "#fb5607"}]}}]
        }));
        let paint = build_fill_gradient_paint(&node, false);
        assert_eq!(paint.fill_type, 1.0);
        assert_eq!(paint.gradient_end, [100.0, 50.0]);

        // Points outside the box are kept (gl-beyond-100: start x −50), within ±100,000 %.
        let node = raw(json!({
            "id": "n", "type": "rectangle",
            "fills": [{"id": "fill-0", "paint": {"type": "linear", "start": {"x": -50, "y": 50}, "end": {"x": 250, "y": 50}, "stops": [{"offset": 0, "color": "#ef476f"}, {"offset": 1, "color": "#118ab2"}]}}]
        }));
        let paint = build_fill_gradient_paint(&node, false);
        assert_eq!(paint.gradient_start, [-50.0, 50.0]);
        assert_eq!(paint.gradient_end, [250.0, 50.0]);
        let node = raw(json!({
            "id": "n", "type": "rectangle",
            "fills": [{"id": "fill-0", "paint": {"type": "linear", "start": {"x": -800, "y": 900}, "end": {"x": 3e6, "y": 50}, "stops": []}}]
        }));
        let paint = build_fill_gradient_paint(&node, false);
        assert_eq!(paint.gradient_start, [-800.0, 900.0]);
        assert_eq!(paint.gradient_end, [100_000.0, 50.0]);
    }

    #[test]
    fn conic_angle_and_rotation_normalization() {
        let node = raw(json!({
            "id": "n", "type": "rectangle",
            "fills": [{"id": "fill-0", "paint": {"type": "conic", "center": {"x": 30, "y": 70}, "angle": -90, "stops": [{"offset": 0, "color": "#000000"}, {"offset": 1, "color": "#ffffff"}]}}]
        }));
        let paint = build_fill_gradient_paint(&node, false);
        assert_eq!(paint.fill_type, 3.0);
        // −90° normalizes to 270° then radians.
        assert!((paint.gradient_rotation - (270.0f64.to_radians() as f32)).abs() < 1e-6);
    }

    #[test]
    fn stroke_gradient_meta_and_conic_gap() {
        // A conic stroke is NOT a gradient stroke (Q-18): not drawn yet, so
        // it paints nothing (transparent), and a solid stroke paints its colour.
        let node = raw(json!({
            "id": "n", "type": "rectangle",
            "strokes": [{"id": "stroke-0", "paint": {"type": "conic", "center": {"x": 50, "y": 50}, "angle": 0,
                         "stops": [{"offset": 0, "color": "#ff0000"}, {"offset": 1, "color": "#0000ff"}]}, "width": 4}]
        }));
        assert_eq!(stroke_gradient_type(&node), None);
        let paint = build_stroke_gradient_paint(&node);
        assert_eq!(paint.stroke_gradient_meta, [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(paint.stroke_color.a, 0.0);
        let node = raw(json!({
            "id": "n", "type": "rectangle",
            "strokes": [{"id": "stroke-0", "paint": {"type": "solid", "color": "#102030"}, "width": 4}]
        }));
        assert_eq!(stroke_gradient_type(&node), None);
        let paint = build_stroke_gradient_paint(&node);
        assert_eq!(paint.stroke_gradient_meta, [0.0, 0.0, 0.0, 0.0]);
        assert!((paint.stroke_color.r - 16.0 / 255.0).abs() < 1e-9);

        // Linear stroke gradient: meta [1, numStops, 0, 0], white color.
        let node = raw(json!({
            "id": "n", "type": "rectangle",
            "strokes": [{"id": "stroke-0", "paint": {"type": "linear", "start": {"x": 0, "y": 0}, "end": {"x": 100, "y": 0}, "stops": [{"offset": 0, "color": "#ff0000"}, {"offset": 0.5, "color": "rgba(0, 255, 0, 0.5)"}, {"offset": 1, "color": "#0000ff"}]}, "width": 4}]
        }));
        assert_eq!(
            stroke_gradient_type(&node),
            Some(StrokeGradientType::Linear)
        );
        assert!(stroke_gradient_has_transparency(&node));
        let paint = build_stroke_gradient_paint(&node);
        assert_eq!(paint.stroke_gradient_meta, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(paint.stroke_gradient_stops.len(), 3);
        assert_eq!(paint.stroke_color.r, 1.0);

        // E8.18: meta.w carries how the gradient lies on the stroke.
        for (mode, w) in [("within", 0.0), ("along", 1.0), ("across", 2.0)] {
            let node = raw(json!({
                "id": "n", "type": "rectangle",
                "strokes": [{"id": "stroke-0", "gradientMode": mode, "width": 4, "paint": {"type": "radial",
                    "center": {"x": 50, "y": 50}, "radiusX": 50, "radiusY": 50, "rotation": 0,
                    "stops": [{"offset": 0, "color": "#ff0000"}, {"offset": 1, "color": "#0000ff"}]}}]
            }));
            assert_eq!(
                build_stroke_gradient_paint(&node).stroke_gradient_meta[3],
                w,
                "{mode}"
            );
        }
    }

    #[test]
    fn transparency_predicates() {
        let node = raw(json!({
            "id": "n", "type": "rectangle",
            "fills": [{"id": "fill-0", "paint": {"type": "radial", "center": {"x": 50, "y": 50}, "radiusX": 70, "radiusY": 70, "rotation": 0, "stops": [{"offset": 0, "color": "#ef476f"}, {"offset": 1, "color": "rgba(239, 71, 111, 0)"}]}}]
        }));
        assert!(gradient_has_transparency(&node));

        let node = raw(json!({
            "id": "n", "type": "rectangle",
            "fills": [{"id": "fill-0", "paint": {"type": "linear", "start": {"x": 0, "y": 50}, "end": {"x": 100, "y": 50}, "stops": [{"offset": 0, "color": "#ff006e"}, {"offset": 1, "color": "#3a86ff"}]}}]
        }));
        assert!(!gradient_has_transparency(&node));
    }

    #[test]
    fn freeform_packs_lone_points_then_lines() {
        let paint: Paint = moda_scene::value::from_value(json!({"type": "freeform", "points": [
            {"x": 10, "y": 20, "color": "#ff0000", "line": 7},
            {"x": 30, "y": 40, "color": "#00ff00"},
            {"x": 50, "y": 60, "color": "#0000ff", "line": 7, "spread": 150},
            {"x": 70, "y": 80, "color": "not a colour", "line": 9},
            {"x": 90, "y": 10, "color": "rgba(0, 0, 0, 0.5)", "line": 7}
        ]}))
        .unwrap();
        let Paint::Freeform(f) = &paint else {
            unreachable!()
        };
        let (count, points, colors) = pack_freeform(f);
        assert_eq!(count, 5);
        // Lone point, then the one-point line 9 (a lone point), then line 7 in array order.
        assert_eq!(points[0], [30.0, 40.0, 0.0, 0.0]);
        assert_eq!(points[1], [70.0, 80.0, 0.0, 0.0]);
        assert_eq!(
            colors[1],
            [1.0, 1.0, 1.0, 1.0],
            "an unparseable colour is white, as a stop"
        );
        assert_eq!(points[2], [10.0, 20.0, 0.0, 1.0]);
        assert_eq!(points[3], [50.0, 60.0, 100.0, 1.0], "spread clamps to 100");
        assert_eq!(points[4], [90.0, 10.0, 0.0, 2.0]);
        assert_eq!(colors[4], [0.0, 0.0, 0.0, 0.5]);

        let node =
            raw(json!({"id": "n", "type": "rectangle", "fills": [{"id": "f", "paint": paint}]}));
        let fill = build_fill_gradient_paint(&node, false);
        assert_eq!(fill.fill_type, 5.0);
        assert_eq!(fill.freeform_count, 5);
        assert!(has_gradient_fill(&node) && fill_paints(&node));
        assert!(gradient_has_transparency(&node), "a translucent point");

        // At most MAX_FREEFORM_POINTS points draw.
        let many: Vec<_> = (0..20)
            .map(|i| json!({"x": i, "y": 0, "color": "#000"}))
            .collect();
        let Paint::Freeform(f) =
            moda_scene::value::from_value(json!({"type": "freeform", "points": many})).unwrap()
        else {
            unreachable!()
        };
        assert_eq!(pack_freeform(&f).0 as usize, MAX_FREEFORM_POINTS);
    }

    #[test]
    fn a_freeform_stroke_paints_nothing() {
        let node = raw(
            json!({"id": "n", "type": "rectangle", "strokes": [{"id": "s", "width": 4,
            "paint": {"type": "freeform", "points": [{"x": 0, "y": 0, "color": "#ff0000"}]}}]}),
        );
        assert_eq!(stroke_gradient_type(&node), None);
        assert_eq!(build_stroke_gradient_paint(&node).stroke_color.a, 0.0);
    }
}
