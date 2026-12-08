//! Font outlines are authoring-time geometry. The renderer never sees a font or glyph.
//! Moda's text engine (crate `moda-text`, the 2D canvas's text) lays the text out and gives each
//! glyph's outline; this builder fills and extrudes them.
#[path = "orientation.rs"]
pub(super) mod orientation;

use orientation::orient;
use crate::moda;
use anyhow::{Context, Result, ensure};
use glam::DVec2;
use lyon_path::{
    Path,
    geom::LineSegment,
    math::{Point, point},
};
use lyon_tessellation::{BuffersBuilder, FillOptions, FillTessellator, FillVertex, VertexBuffers};
use serde::Deserialize;
use serde_json::{Value, json};

fn default_name() -> String {
    "text".into()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Options {
    #[serde(default = "default_name")]
    name: String,
    body: String,
    font: String,
    #[serde(default = "default_size")]
    size: f32,
    #[serde(default = "default_extrude")]
    extrude: f32,
    #[serde(default = "default_bevel_depth")]
    bevel_depth: f32,
    #[serde(default = "default_bevel_resolution")]
    bevel_resolution: u32,
    #[serde(default = "default_align_x")]
    align_x: String,
    #[serde(default = "default_align_y")]
    align_y: String,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            name: "text".into(),
            body: String::new(),
            font: String::new(),
            size: 1.,
            extrude: 0.,
            bevel_depth: 0.,
            bevel_resolution: 4,
            align_x: "left".into(),
            align_y: "top_baseline".into(),
        }
    }
}
const ALIGN_X: &[&str] = &["left", "center", "right"];
const ALIGN_Y: &[&str] = &["top_baseline", "top", "center", "bottom_baseline", "bottom"];

/// Builder facts generated from the same defaults used by serde.
pub fn input_help() -> String {
    let d = Options::default();
    format!(
        "std/text.name: string; default {name}; standalone prefix only.\n\
std/text.body: string; required; text to lay out.\n\
std/text.font: string; required; TrueType/OpenType file such as bundled Aileron Bold (Aileron-Bold.otf) in the vork install's examples/2d/assets/.\n\
std/text.size: number; default {size}; metres per font em; > 0.\n\
std/text.extrude: number; default {extrude}; metres; half-depth; >= 0.\n\
std/text.bevel_depth: number; default {bevel}; metres; >= 0.\n\
std/text.bevel_resolution: uint; default {resolution}; range [0,32]; subdivisions.\n\
std/text.align_x: enum {x_tokens}; default {x}.\n\
std/text.align_y: enum {y_tokens}; default {y}.\n",
        name = d.name,
        size = d.size,
        extrude = d.extrude,
        bevel = d.bevel_depth,
        resolution = d.bevel_resolution,
        x = d.align_x,
        y = d.align_y,
        x_tokens = ALIGN_X.join("|"),
        y_tokens = ALIGN_Y.join("|")
    )
}

fn default_size() -> f32 {
    Options::default().size
}
fn default_extrude() -> f32 {
    Options::default().extrude
}
fn default_bevel_depth() -> f32 {
    Options::default().bevel_depth
}
fn default_bevel_resolution() -> u32 {
    Options::default().bevel_resolution
}
fn default_align_x() -> String {
    Options::default().align_x
}
fn default_align_y() -> String {
    Options::default().align_y
}
#[derive(Default)]
pub(crate) struct Mesh {
    pub(crate) p: Vec<[f32; 3]>,
    pub(crate) n: Vec<[f32; 3]>,
    pub(crate) uv: Vec<[f32; 2]>,
    pub(crate) i: Vec<u32>,
}
impl Mesh {
    fn vertex(&mut self, p: [f32; 3], n: [f32; 3]) -> u32 {
        self.vertex_uv(p, n, [p[0], p[1]])
    }
    pub(crate) fn vertex_uv(&mut self, p: [f32; 3], n: [f32; 3], uv: [f32; 2]) -> u32 {
        let id = self.p.len() as u32;
        self.p.push(p);
        self.n.push(n);
        self.uv.push(uv);
        id
    }
    /// Wind the triangle so its front faces the first vertex's normal.
    pub(crate) fn tri(&mut self, a: u32, b: u32, c: u32) {
        let p = self.p[a as usize];
        let q = self.p[b as usize];
        let r = self.p[c as usize];
        let u = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let v = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
        let cross = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let n = self.n[a as usize];
        if cross.iter().zip(n).map(|(a, b)| a * b).sum::<f32>() >= 0. {
            self.i.extend([a, b, c]);
        } else {
            self.i.extend([a, c, b]);
        }
    }
}
/// Drop repeated and collinear points: those within `threshold` of the segment joining
/// their neighbours, until none remain.
pub(crate) fn simplify(contour: &mut Vec<Point>, threshold: f32) {
    let mut i = 0;
    let mut kept = 0;
    while contour.len() >= 3 && kept < contour.len() {
        let n = contour.len();
        let chord = LineSegment {
            from: contour[(i + n - 1) % n],
            to: contour[(i + 1) % n],
        };
        if chord.from == chord.to || chord.distance_to_point(contour[i]) <= threshold {
            contour.remove(i);
            kept = 0;
        } else {
            i += 1;
            kept += 1;
        }
        i %= contour.len();
    }
}
/// Lyon joins vertices that share a sweep line with zero-area triangles, leaving the
/// neighbouring triangle's long edge across them. Drop those triangles and split the
/// long edge at their middle vertex, so the caps meet the walls edge for edge.
fn conform(caps: &mut VertexBuffers<Point, u32>) -> Result<()> {
    type Splits = std::collections::HashMap<(u32, u32), u32>;
    // Corners from `a` towards `b`, excluding `b`, following nested splits.
    fn edge(splits: &Splits, a: u32, b: u32, out: &mut Vec<u32>) {
        if let Some(&m) = splits.get(&(a.min(b), a.max(b))) {
            edge(splits, a, m, out);
            edge(splits, m, b, out);
        } else {
            out.push(a);
        }
    }
    let vertices = &caps.vertices;
    let p = |i: u32| vertices[i as usize];
    let mut splits = Splits::new();
    let mut triangles = Vec::new();
    for t in caps.indices.chunks_exact(3) {
        let mut t = [t[0], t[1], t[2]];
        let side = orient(p(t[0]), p(t[1]), p(t[2]));
        if side != 0 {
            if side < 0 {
                t.swap(1, 2);
            }
            triangles.push(t);
        } else {
            t.sort_by(|&a, &b| {
                (p(a).x + 0.).total_cmp(&(p(b).x + 0.))
                    .then_with(|| (p(a).y + 0.).total_cmp(&(p(b).y + 0.)))
            });
            if p(t[0]) != p(t[1]) && p(t[1]) != p(t[2]) {
                splits.insert((t[0].min(t[2]), t[0].max(t[2])), t[1]);
            }
        }
    }
    if splits.is_empty() {
        caps.indices = triangles.into_iter().flatten().collect();
        return Ok(());
    }
    let mut indices = Vec::new();
    for t in triangles {
        let mut ring = Vec::new();
        for i in 0..3 {
            edge(&splits, t[i], t[(i + 1) % 3], &mut ring);
        }
        // The ring is a convex triangle with vertices along its sides. Clip
        // convex ears while leaving a non-collinear remainder. Every triangle
        // uses existing vertices, so even a very thin cap needs no rounded
        // centroid to use as a fan apex.
        while ring.len() > 3 {
            let n = ring.len();
            let ear = (0..n).find_map(|i| {
                let [a, b, c] = [ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]];
                (orient(p(a), p(b), p(c)) > 0
                    && ring.iter().any(|&q| orient(p(a), p(c), p(q)) > 0))
                    .then_some((i, [a, b, c]))
            }).context("tessellate split cap triangle")?;
            indices.extend(ear.1);
            ring.remove(ear.0);
        }
        indices.extend(ring);
    }
    caps.indices = indices;
    Ok(())
}
/// Non-zero fill of closed polyline contours into cap triangles whose edges meet the
/// contours edge for edge (see `conform`).
pub(crate) fn fill(contours: &[Vec<Point>], tolerance: f32) -> Result<VertexBuffers<Point, u32>> {
    let mut builder = Path::builder();
    for contour in contours {
        builder.begin(contour[0]);
        for p in &contour[1..] {
            builder.line_to(*p);
        }
        builder.end(true);
    }
    let path = builder.build();
    let mut caps: VertexBuffers<Point, u32> = VertexBuffers::new();
    FillTessellator::new().tessellate_path(
        &path,
        &FillOptions::default()
            .with_fill_rule(lyon_path::FillRule::NonZero)
            .with_tolerance(tolerance)
            // Lyon's vertical sweep misjoins some vertices sharing a scanline
            // (U+0593); the horizontal sweep tessellates every bundled glyph.
            .with_sweep_orientation(lyon_tessellation::Orientation::Horizontal),
        &mut BuffersBuilder::new(&mut caps, |v: FillVertex| v.position()),
    )?;
    conform(&mut caps)?;
    Ok(caps)
}
fn validate_options(o: &Options) -> Result<()> {
    ensure!(
        !o.name.is_empty() && !o.name.contains('/'),
        "text name must be nonempty without /"
    );
    ensure!(
        o.size.is_finite()
            && o.size > 0.
            && o.extrude.is_finite()
            && o.extrude >= 0.
            && o.bevel_depth.is_finite()
            && o.bevel_depth >= 0.
            && o.bevel_resolution <= 32,
        "invalid text size/extrude/bevel"
    );
    ensure!(
        !matches!(o.align_x.as_str(), "justify" | "flush"),
        "{}", vork_scene::migration::message("std/text.align_x", &[("align_x", &o.align_x)])
    );
    ensure!(ALIGN_X.contains(&o.align_x.as_str()), "invalid align_x");
    ensure!(ALIGN_Y.contains(&o.align_y.as_str()), "invalid align_y");
    Ok(())
}
pub(crate) fn evaluate(argument: &str, observed: &dyn Fn(&std::path::Path, &[u8]) -> Result<()>) -> Result<String> {
    let options: Options = serde_json::from_str(argument)?;
    let bytes = if let Some(inputs) = vork_inputs::ExportBytes::current() {
        inputs.read_regular(std::path::Path::new(&options.font))
    } else {
        let metadata = std::fs::metadata(&options.font)
            .with_context(|| format!("read font {}; restore the font file or correct its path", options.font))?;
        if !metadata.is_file() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput,
                format!("font {} is not a regular file; restore a readable font file or correct its path", options.font)).into());
        }
        vork_inputs::bytes(&options.font)
    }.with_context(|| format!("read font {}", options.font))?;
    observed(std::path::Path::new(&options.font), &bytes)?;
    let label = options.font.clone();
    Ok(serde_json::to_string(&geometry(options, &label, &bytes)?)?)
}
/// Moda's text host, vector font store and degraded tier for one font, kept per thread: std/text lays
/// out many strings in few fonts, and the store keeps each glyph's outline once parsed.
struct Hosted {
    host: moda_text::TextHost,
    store: moda_text::vector::VectorFontStore,
    degraded: std::cell::OnceCell<moda_text::degraded::DegradedEngine>,
    font_bytes: usize,
}
impl Hosted {
    /// Moda's degraded tier, the lane that shapes right-to-left and complex scripts, on the same font.
    fn degraded(&self) -> &moda_text::degraded::DegradedEngine {
        self.degraded.get_or_init(|| self.host.degraded_engine())
    }
}
thread_local! {
    static HOSTS: std::cell::RefCell<std::collections::VecDeque<([u8; 32], std::rc::Rc<Hosted>)>> = Default::default();
}
fn hosted(label: &str, bytes: &[u8]) -> Result<std::rc::Rc<Hosted>> {
    let key = *blake3::hash(bytes).as_bytes();
    if let Some(hosted) = HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        let index = hosts.iter().position(|(k, h)| *k == key && h.host.uses_current_font_inputs())?;
        let entry = hosts.remove(index)?;
        let host = entry.1.clone();
        hosts.push_back(entry);
        Some(host)
    }) {
        return Ok(hosted);
    }
    let host = moda::host(vec![vec![moda::Face { label: label.into(), bytes: bytes.to_vec() }]])?;
    let store = host.vector_font_store_lenient();
    let hosted = std::rc::Rc::new(Hosted { host, store, degraded: Default::default(), font_bytes: bytes.len() });
    HOSTS.with(|hosts| {
        let mut hosts = hosts.borrow_mut();
        hosts.push_back((key, hosted.clone()));
        // Entry and byte ceilings bound both small parsed stores and large font binaries.
        while hosts.len() > 8 || hosts.iter().map(|(_, h)| h.font_bytes).sum::<usize>() > 64 * 1024 * 1024 {
            hosts.pop_front();
        }
    });
    Ok(hosted)
}
/// One placed line of laid-out text (px, y down): its top, height and baseline, and where its advance
/// starts and how wide it is.
struct Line {
    top: f64,
    height: f64,
    baseline: f64,
    start: f64,
    width: f64,
}
fn lines_of(layout: &Value) -> Vec<Line> {
    let at = |line: &Value, key: &str| line[key].as_f64().unwrap_or(0.);
    layout["paragraphs"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|paragraph| paragraph["lines"].as_array().into_iter().flatten())
        .map(|line| Line {
            top: at(line, "lineTopY"),
            height: at(line, "lineHeightPx"),
            baseline: at(line, "baselineY"),
            start: at(line, "lineStartX"),
            width: at(line, "totalWidth"),
        })
        .collect()
}
/// Closed contours grouped by glyph, in font units (x right, y down).
type GlyphOutline = Vec<Vec<Point>>;

/// The laid-out text, aligned in the box of its widest line.
struct Laid {
    glyphs: Vec<GlyphOutline>,
    lines: Vec<Line>,
    box_width: f64,
}
/// Moda's vector lane: the text laid out at one px per font unit, aligned in the widest line by CSS
/// text-align, each placed glyph's outline Moda's, flattened as its extrusion flattens it.
fn vector_laid(o: &Options, label: &str, hosted: &Hosted, style: &str, upem: f64) -> Result<Option<Laid>> {
    let html = paragraphs(&o.body, &format!("text-align: {}; {style}; font-size: {upem}px", o.align_x));
    let mut spec = moda_text::RichTextNodeSpec { node_id: o.name.clone(), html_content: html, auto_width: true, ..Default::default() };
    let layout = moda_text::vector::layout_rich_text_node_vector(&spec, &hosted.store, &hosted.host.catalog);
    if layout["engine"].as_str() != Some("vector") {
        return Ok(None);
    }
    let box_width = moda::widest_line(&layout);
    spec.width = Some(box_width);
    let layout = moda_text::vector::layout_rich_text_node_vector(&spec, &hosted.store, &hosted.host.catalog);
    let Some(runs) = moda_text::vector::extract::extract_vector_text_runs(&spec, &hosted.store, &hosted.host.catalog) else {
        return Ok(None);
    };
    let mut glyphs = Vec::new();
    for run in &runs {
        let variations = moda_text::font_variations::parse_font_variation_settings(&run.font_variations);
        let instance = moda_text::vector::measure::Instance { size_px: Some(run.font_size_px), variations: &variations };
        let font = hosted
            .store
            .font_for_variant(&hosted.host.catalog, &run.family, run.weight, &run.style, instance)
            .with_context(|| format!("font {label}: Moda's vector text lane cannot read it"))?;
        for glyph in &run.glyphs {
            // Moda's outline in em, y down from the glyph's origin.
            let rings = font
                .glyph_em_contours(glyph.glyph_id)
                .map_err(|error| anyhow::anyhow!("font {label}: glyph {}: {}", glyph.glyph_id, error.message()))?;
            let baseline = run.baseline_y_px - glyph.y_offset_px;
            glyphs.push(rings.iter().map(|ring| {
                ring.iter()
                    .map(|[x, y]| point((glyph.x_px + x * run.font_size_px) as f32, (baseline + y * run.font_size_px) as f32))
                    .collect()
            }).collect());
        }
    }
    Ok(Some(Laid { glyphs, lines: lines_of(&layout), box_width }))
}
/// Moda's degraded tier, the lane that shapes what the vector lane declines (right-to-left and bidi text,
/// Arabic joining, Indic and Southeast Asian clusters): the same paragraphs laid out and shaped by it, each
/// glyph's outline the face's at the size it is drawn. The tier draws through a raster, so it lays the text
/// out at a size whose raster fits and the result is scaled to font units; its lines start at the left and
/// are aligned in the widest line here, by their advances, as text-align aligns them.
fn degraded_laid(o: &Options, hosted: &Hosted, style: &str, upem: f64) -> Result<Laid> {
    let engine = hosted.degraded();
    let spec_at = |size: f64| moda_text::ops::TextNodeSpec {
        node_id: o.name.clone(),
        html: paragraphs(&o.body, &format!("text-align: left; {style}; font-size: {size}px")).into(),
        opacity: 1.,
        auto_width: true,
        ..Default::default()
    };
    // Raster budget: the walk draws at twice its logical size and refuses textures past 8192 px.
    let (w, h) = engine.canvas_logical_size(&spec_at(upem));
    let size = upem * (1500. / w.max(1.)).min(1500. / h.max(1.)).min(1.);
    let k = upem / size;
    let spec = spec_at(size);
    let layout = engine.layout_json(&spec).map_err(|error| anyhow::anyhow!("std/text.body: Moda's degraded text lane: {error}"))?;
    let mut lines = lines_of(&layout);
    let outlines = engine.glyph_outlines(&spec).map_err(|error| anyhow::anyhow!("std/text.body: Moda's degraded text lane: {error}"))?;
    let box_width = lines.iter().map(|line| line.width).fold(0., f64::max);
    // Each line's shift into the box, by text-align.
    let shift = |line: &Line| match o.align_x.as_str() {
        "center" => (box_width - line.width) * 0.5 - line.start,
        "right" => box_width - line.width - line.start,
        _ => -line.start,
    };
    let mut glyphs = Vec::new();
    for glyph in &outlines {
        let Some(line) = lines.iter().min_by(|a, b| {
            (a.baseline - f64::from(glyph.pen[1])).abs().total_cmp(&(b.baseline - f64::from(glyph.pen[1])).abs())
        }) else {
            continue;
        };
        let dx = shift(line);
        let at = |p: [f32; 2]| point(((f64::from(p[0]) + dx) * k) as f32, (f64::from(p[1]) * k) as f32);
        let mut builder = Path::builder();
        let mut open = false;
        for segment in &glyph.segments {
            use moda_text::degraded::OutlineSegment as S;
            match *segment {
                S::MoveTo(p) => {
                    if open {
                        builder.end(true);
                    }
                    builder.begin(at(p));
                    open = true;
                }
                S::LineTo(p) if open => _ = builder.line_to(at(p)),
                S::QuadTo(c, p) if open => _ = builder.quadratic_bezier_to(at(c), at(p)),
                S::CurveTo(a, b, p) if open => _ = builder.cubic_bezier_to(at(a), at(b), at(p)),
                S::Close if open => {
                    builder.end(true);
                    open = false;
                }
                _ => {}
            }
        }
        if open {
            builder.end(true);
        }
        use lyon_path::iterator::PathIterator;
        let mut contours = Vec::new();
        let mut ring = Vec::new();
        // A quarter of a font unit, five times the distance at which points merge (`geometry`).
        for event in builder.build().iter().flattened(0.25) {
            match event {
                lyon_path::PathEvent::Begin { at } => ring = vec![at],
                lyon_path::PathEvent::Line { to, .. } => ring.push(to),
                lyon_path::PathEvent::End { .. } => contours.push(std::mem::take(&mut ring)),
                _ => {}
            }
        }
        glyphs.push(contours);
    }
    for line in &mut lines {
        let dx = shift(line);
        *line = Line { top: line.top * k, height: line.height * k, baseline: line.baseline * k, start: (line.start + dx) * k, width: line.width * k };
    }
    Ok(Laid { glyphs, lines, box_width: box_width * k })
}
/// One paragraph per line of `body`, styled with `style`.
fn paragraphs(body: &str, style: &str) -> String {
    body.split('\n').map(|line| format!("<p style=\"{style}\">{}</p>", moda::escape_html(line))).collect()
}
fn geometry(o: Options, label: &str, bytes: &[u8]) -> Result<Value> {
    validate_options(&o)?;
    for ch in o.body.chars() {
        ensure!(ch == '\n' || !ch.is_control(), "unsupported text control character {ch:?}");
    }
    let face = moda::parse_face(label, bytes)?;
    for ch in o.body.chars().filter(|c| !c.is_whitespace()) {
        ensure!(face.glyph_index(ch).is_some_and(|g| g.0 != 0), "font has no glyph for {ch:?}");
    }
    ensure!(o.body.chars().any(|c| !c.is_whitespace()), "text has no outlined glyphs");
    // Moda lays out in px: at one px per font unit its numbers are the font's own.
    let upem = f64::from(face.units_per_em());
    let scale = o.size / upem as f32;
    let hosted = hosted(label, bytes)?;
    // One paragraph per line. CSS line-height 1 puts the lines one size apart (Blender Text's
    // space_line 1); the box is the widest line, so text-align places each line within it.
    let style = format!(
        "font-family: '{}'; font-weight: {}; font-style: {}; line-height: 1",
        moda::family(0),
        face.weight().to_number(),
        if face.is_italic() { "italic" } else { "normal" }
    );
    // Moda's vector lane draws what it can shape; what it declines its degraded tier shapes.
    let laid = match vector_laid(&o, label, &hosted, &style, upem)? {
        Some(laid) => laid,
        None => degraded_laid(&o, &hosted, &style, upem)?,
    };
    let (Some(first), Some(last)) = (laid.lines.first(), laid.lines.last()) else {
        anyhow::bail!("text has no outlined glyphs");
    };
    let (top, bottom) = (first.top, last.top + last.height);
    // The layout's point (px, y down) that becomes the geometry's origin.
    let origin_x = match o.align_x.as_str() {
        "center" => laid.box_width * 0.5,
        "right" => laid.box_width,
        _ => 0.,
    };
    let origin_y = match o.align_y.as_str() {
        "top" => top,
        "center" => (top + bottom) * 0.5,
        "bottom_baseline" => last.baseline,
        "bottom" => bottom,
        _ => first.baseline,
    };
    let mesh = mesh_outlines(&o, &laid.glyphs, scale, [origin_x, origin_y])?;
    ensure!(!mesh.i.is_empty(), "text has no outlined glyphs");
    Ok(mesh.fragment(&o.name))
}

fn mesh_outlines(
    o: &Options,
    glyphs: &[GlyphOutline],
    scale: f32,
    [origin_x, origin_y]: [f64; 2],
) -> Result<Mesh> {
    use moda_engine::solid::outline::nonzero_shapes;

    // Work in font units so the cleanup tolerances stay independent of text size.
    const MERGE: f32 = 0.05;
    let mut filled_glyphs = glyphs.iter().filter_map(|glyph| {
        let contours = glyph
            .iter()
            .filter_map(|ring| {
                let mut ring = ring.iter().map(|p| point(p.x, -p.y)).collect::<Vec<_>>();
                simplify(&mut ring, MERGE);
                (ring.len() >= 3)
                    .then(|| ring.iter().map(|p| p.to_array().map(f64::from)).collect())
            })
            .collect::<Vec<_>>();
        let shapes = nonzero_shapes(&contours, true);
        (!shapes.is_empty()).then_some(shapes)
    });
    let mut shapes = filled_glyphs.next().unwrap_or_default();
    if let Some(second) = filled_glyphs.next() {
        // Every glyph is now oriented with positive winding in its interior.
        // Union the placed glyphs too, since shaped glyphs can overlap each other.
        let contours = shapes
            .into_iter()
            .chain(second)
            .chain(filled_glyphs.flatten())
            .flatten()
            .collect::<Vec<_>>();
        shapes = nonzero_shapes(&contours, true);
    }
    // Isolated contacts in 2D become shared vertical edges with four faces in
    // 3D. Give each contact a small filled neighbourhood before triangulation.
    // Retaining collinear split points above exposes vertex-on-edge contacts too.
    let mut seen = std::collections::HashSet::new();
    let mut bridged = std::collections::HashSet::new();
    let mut bridges = Vec::new();
    let r = f64::from(MERGE);
    for &[x, y] in shapes.iter().flatten().flatten() {
        let key = [x, y].map(|v| (v + 0.).to_bits());
        if !seen.insert(key) && bridged.insert(key) {
            bridges.push(vec![
                [x - r, y - r],
                [x + r, y - r],
                [x + r, y + r],
                [x - r, y + r],
            ]);
        }
    }
    if !bridges.is_empty() {
        bridges.extend(shapes.into_iter().flatten());
        shapes = nonzero_shapes(&bridges, false);
    }
    let mut placed_shapes = Vec::with_capacity(shapes.len());
    for shape in shapes {
        let mut contours = Vec::with_capacity(shape.len());
        for (i, source) in shape.into_iter().enumerate() {
            let mut ring = source
                .into_iter()
                .map(|[x, y]| {
                    point(
                        ((x - origin_x) * f64::from(scale)) as f32 + 0.,
                        ((y + origin_y) * f64::from(scale)) as f32 + 0.,
                    )
                })
                .collect::<Vec<_>>();
            // Placement can round distinct boolean vertices to the same mesh point.
            ring.dedup();
            if ring.first() == ring.last() {
                ring.pop();
            }
            let winding = if ring.len() < 3 {
                0
            } else {
                orientation::area_sign(&ring)
            };
            if winding == 0 {
                if i == 0 {
                    break; // Holes belong only to a surviving exterior.
                }
                continue;
            }
            if (winding > 0) != (i == 0) {
                ring.reverse();
            }
            contours.push(ring);
        }
        if !contours.is_empty() {
            placed_shapes.push(contours);
        }
    }
    let depth = o.extrude + o.bevel_depth;
    ensure!(
        depth.is_finite(),
        "text extrusion and bevel sum must be finite"
    );
    let radii = bevel_radii(&placed_shapes, o.bevel_depth)?;
    let mut mesh = Mesh::default();
    for (contours, radius) in placed_shapes.iter().zip(radii) {
        mesh_shape(
            contours,
            scale * MERGE,
            depth,
            radius,
            o.bevel_resolution.max(1),
            &mut mesh,
        )?;
    }
    Ok(mesh)
}

fn double(p: Point) -> DVec2 {
    DVec2::new(f64::from(p.x), f64::from(p.y))
}

/// Unit outward normal and in-plane displacement per unit bevel radius at a corner.
fn wall_frame(prev: Point, at: Point, next: Point) -> Option<(DVec2, DVec2)> {
    let a = (double(at) - double(prev)).try_normalize()?;
    let b = (double(next) - double(at)).try_normalize()?;
    let normal = -(a + b).perp().try_normalize()?;
    let miter = normal / normal.dot(-b.perp());
    miter.is_finite().then_some((normal, miter))
}

fn frames(contour: &[Point]) -> impl Iterator<Item = Option<(DVec2, DVec2)>> + Clone + '_ {
    (0..contour.len()).map(|i| {
        wall_frame(
            contour[(i + contour.len() - 1) % contour.len()],
            contour[i],
            contour[(i + 1) % contour.len()],
        )
    })
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: DVec2,
    hi: DVec2,
}

impl Bounds {
    fn union(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    fn overlaps(self, other: Self) -> bool {
        self.lo.cmple(other.hi).all() && other.lo.cmple(self.hi).all()
    }
}

struct BevelEdge {
    id: usize,
    shape: usize,
    ends: [DVec2; 2],
    velocity: [DVec2; 2],
    radius: f64,
    swept: Bounds,
    subtree: Bounds,
}

impl BevelEdge {
    fn new(id: usize, shape: usize, ends: [DVec2; 2], velocity: [DVec2; 2], radius: f64) -> Self {
        let [a, b] = ends;
        let [u, v] = velocity;
        let c = a + radius * u;
        let d = b + radius * v;
        let swept = Bounds {
            lo: a.min(b).min(c).min(d),
            hi: a.max(b).max(c).max(d),
        };
        Self {
            id,
            shape,
            ends,
            velocity,
            radius,
            swept,
            subtree: swept,
        }
    }

    /// The swept edge is a convex quadrilateral before the edge collapses.
    /// Its separating axes stay fixed because its two rim edges are parallel.
    /// Each projection grows monotonically as the sweep radius increases, so
    /// first contact is when the last separating axis closes.
    fn contact_radius(&self, other: &Self) -> f64 {
        let origin = self.ends[0];
        let axes = [
            (self.ends[1] - origin).perp(),
            (other.ends[1] - other.ends[0]).perp(),
            self.velocity[0].perp(),
            self.velocity[1].perp(),
            other.velocity[0].perp(),
            other.velocity[1].perp(),
            // Also separate collinear segments when a sweep has zero width.
            DVec2::X,
            DVec2::Y,
        ];
        let mut contact: f64 = 0.;
        for axis in axes {
            let projected = |edge: &Self| {
                let [a, b] = edge.ends.map(|p| (p - origin).dot(axis));
                let [u, v] = edge.velocity.map(|v| v.dot(axis));
                [(a, u), (b, v)]
            };
            let a = projected(self);
            let b = projected(other);
            let separates = |a: [(f64, f64); 2], ra, b: [(f64, f64); 2], rb| {
                let max = a.map(|(p, v)| p + ra * v.max(0.));
                let min = b.map(|(p, v)| p + rb * v.min(0.));
                f64::max(max[0], max[1]) < f64::min(min[0], min[1])
            };
            if separates(a, self.radius, b, other.radius) || separates(b, other.radius, a, self.radius) {
                return f64::INFINITY;
            }
            contact = contact
                .max(projection_contact(a, b))
                .max(projection_contact(b, a));
        }
        contact
    }
}

/// First radius at which the rightmost point of A can reach the leftmost of B.
fn projection_contact(a: [(f64, f64); 2], b: [(f64, f64); 2]) -> f64 {
    let mut contact = f64::INFINITY;
    for (p, u) in a {
        for (q, v) in b {
            if p >= q {
                return 0.;
            }
            let closing = u.max(0.) - v.min(0.);
            if closing > 0. {
                contact = contact.min((q - p) / closing);
            }
        }
    }
    contact
}

/// Store a balanced bounding-box hierarchy in median order in the edge slice.
fn index_bevel_edges(edges: &mut [BevelEdge]) {
    let Some(bounds) = edges.iter().map(|e| e.swept).reduce(Bounds::union) else {
        return;
    };
    let size = bounds.hi - bounds.lo;
    let axis = usize::from(size.y > size.x);
    let center = |e: &BevelEdge| e.swept.lo[axis] + e.swept.hi[axis];
    let (left, mid, right) = edges.select_nth_unstable_by(edges.len() / 2, |a, b| {
        center(a).total_cmp(&center(b))
    });
    mid.subtree = bounds;
    index_bevel_edges(left);
    index_bevel_edges(right);
}

fn visit_bevel_overlaps(edges: &[BevelEdge], query: &BevelEdge, visit: &mut impl FnMut(&BevelEdge)) {
    let (left, tail) = edges.split_at(edges.len() / 2);
    let Some((mid, right)) = tail.split_first() else {
        return;
    };
    if !query.swept.overlaps(mid.subtree) {
        return;
    }
    if mid.id > query.id && query.swept.overlaps(mid.swept) {
        visit(mid);
    }
    visit_bevel_overlaps(left, query, visit);
    visit_bevel_overlaps(right, query, visit);
}

fn bevel_radii(shapes: &[Vec<Vec<Point>>], requested: f32) -> Result<Vec<f32>> {
    if requested == 0. {
        return Ok(vec![0.; shapes.len()]);
    }

    let mut limits = vec![f64::from(requested); shapes.len()];
    let mut indexed = Vec::new();
    let mut edges = Vec::new();
    for (shape, contours) in shapes.iter().enumerate() {
        for ring in contours {
            let corners = ring.iter().copied().map(double).zip(frames(ring));
            for ((a, u), (b, v)) in corners.clone().zip(corners.cycle().skip(1)) {
                let (_, u) = u.context("degenerate text outline corner")?;
                let (_, v) = v.context("degenerate text outline corner")?;
                let length = (b - a).length();
                let shrink = (u - v).dot((b - a) / length);
                if shrink > 0. {
                    limits[shape] = limits[shape].min(0.99 * length / shrink);
                }
                edges.push(([a, b], [u, v]));
            }
        }
        let start = indexed.len();
        indexed.extend(edges.drain(..).enumerate().map(|(i, (ends, velocity))| {
            BevelEdge::new(start + i, shape, ends, velocity, limits[shape])
        }));
    }
    index_bevel_edges(&mut indexed);
    for edge in &indexed {
        visit_bevel_overlaps(&indexed, edge, &mut |other| {
            if edge.ends.iter().any(|p| other.ends.contains(p)) {
                return;
            }
            // Different components can be at different offsets at the same
            // height. Keep their entire sweeps disjoint.
            let limit = 0.99 * edge.contact_radius(other);
            for shape in [edge.shape, other.shape] {
                limits[shape] = limits[shape].min(limit);
            }
        });
    }
    Ok(limits.into_iter().map(|r| r as f32).collect())
}

fn mesh_shape(
    contours: &[Vec<Point>],
    merge: f32,
    depth: f32,
    radius: f32,
    steps: u32,
    mesh: &mut Mesh,
) -> Result<()> {
    let (lo, hi) = contours[0].iter().fold(
        (
            point(f32::INFINITY, f32::INFINITY),
            point(f32::NEG_INFINITY, f32::NEG_INFINITY),
        ),
        |(lo, hi), p| (lo.min(*p), hi.max(*p)),
    );
    let extent = f64::from((hi - lo).x.max((hi - lo).y));
    let caps = crate::extrude::fill_cap(contours, 2. * merge.max(f32::from_bits(2)), extent)
        .context("tessellate font outlines")?;
    let sides = if depth > 0. { 2 } else { 1 };
    crate::check_shape_vertices(mesh.p.len(), caps.vertices.len(), sides)?;
    let cap_base = mesh.p.len() as u32;
    let cap_len = caps.vertices.len() as u32;
    let cap_signs = [1., -1.];
    for (side, &sign) in cap_signs.iter().take(sides).enumerate() {
        let base = cap_base + side as u32 * cap_len;
        for p in &caps.vertices {
            mesh.vertex([p.x, p.y, sign * depth], [0., 0., sign]);
        }
        for tri in caps.indices.chunks_exact(3) {
            let (b, c) = if sign > 0. {
                (tri[1], tri[2])
            } else {
                (tri[2], tri[1])
            };
            mesh.i.extend([base + tri[0], base + b, base + c]);
        }
    }
    if depth == 0. {
        return Ok(());
    }

    let extrude = depth - radius;
    let mut rings = Vec::new();
    if radius > 0. {
        // Cap vertices already carry the correct normals and UVs at the ends
        // of the bevel. The rows here exclude those two rims.
        for sign in [1., -1.] {
            for k in 1..=steps {
                let k = if sign > 0. { k } else { steps + 1 - k };
                if sign < 0. && k == steps && extrude == 0. {
                    continue;
                }
                let (sin, cos) = if k == steps {
                    (1., 0.)
                } else {
                    (k as f32 / steps as f32 * std::f32::consts::FRAC_PI_2).sin_cos()
                };
                rings.push((
                    radius * sin,
                    sign * (extrude + radius * cos),
                    sin,
                    sign * cos,
                ));
            }
        }
        rings.dedup_by_key(|r| (r.0, r.1));
    } else {
        rings.extend([(0., extrude, 1., 0.), (0., -extrude, 1., 0.)]);
    }
    let point_key = |p: Point| p.to_array().map(|v| (v + 0.).to_bits());
    let cap_indices = if radius > 0. {
        caps.vertices
            .iter()
            .enumerate()
            .map(|(i, &p)| (point_key(p), i as u32))
            .collect::<std::collections::HashMap<_, _>>()
    } else {
        Default::default()
    };
    for contour in contours {
        crate::check_shape_vertices(mesh.p.len(), contour.len(), rings.len())?;
        let normals = frames(contour)
            .collect::<Option<Vec<_>>>()
            .context("degenerate text outline corner")?;
        let mut rows = Vec::new();
        if radius > 0. {
            rows.push(
                contour
                    .iter()
                    .map(|&p| cap_base + cap_indices[&point_key(p)])
                    .collect::<Vec<_>>(),
            );
        }
        for &(offset, z, nxy, nz) in &rings {
            rows.push(
                contour
                    .iter()
                    .zip(&normals)
                    .map(|(p, (n, miter))| {
                        mesh.vertex(
                            [
                                (f64::from(p.x) + miter.x * f64::from(offset)) as f32,
                                (f64::from(p.y) + miter.y * f64::from(offset)) as f32,
                                z,
                            ],
                            [n.x as f32 * nxy, n.y as f32 * nxy, nz],
                        )
                    })
                    .collect(),
            );
        }
        if radius > 0. {
            rows.push(
                contour
                    .iter()
                    .map(|&p| cap_base + cap_len + cap_indices[&point_key(p)])
                    .collect(),
            );
        }
        for rows in rows.windows(2) {
            for i in 0..contour.len() {
                let j = (i + 1) % contour.len();
                let [a, b, c, d] = [rows[0][i], rows[0][j], rows[1][j], rows[1][i]];
                mesh.i.extend([a, c, b, a, d, c]);
            }
        }
    }
    Ok(())
}
impl Mesh {
    /// The std geometry fragment: `{name}_position`, `_normal`, `_TEXCOORD_0` and `_indices`.
    pub(crate) fn fragment(&self, name: &str) -> Value {
        let p = format!("{name}_position");
        let n = format!("{name}_normal");
        let uv = format!("{name}_TEXCOORD_0");
        let i = format!("{name}_indices");
        json!({"buffers":{&p:{"type":"vec3","data":self.p},&n:{"type":"vec3","data":self.n},&uv:{"type":"vec2","data":self.uv},&i:{"type":"u32","data":self.i}},
        "geometry":{name:{"topology":"triangles","attributes":{"POSITION":p,"NORMAL":n,"TEXCOORD_0":uv},"indices":i}}})
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    const FONT: &[u8] = include_bytes!("../tests/fonts/LiberationSans-Regular.ttf");
    fn text(o: Options) -> Result<Value> {
        geometry(o, "LiberationSans-Regular.ttf", FONT)
    }
    fn points(g: &Value) -> Vec<[f32; 3]> {
        serde_json::from_value(g["buffers"]["text_position"]["data"].clone()).unwrap()
    }
    #[test]
    fn retired_parsed_hosts_are_evicted() {
        HOSTS.with(|hosts| hosts.borrow_mut().clear());
        let original = include_bytes!("../tests/fonts/LiberationSans-Regular.ttf");
        let first = hosted("first", original).unwrap();
        let retired = std::rc::Rc::downgrade(&first);
        drop(first);
        for suffix in 0..16u8 {
            let mut bytes = original.to_vec();
            bytes.push(suffix);
            drop(hosted("varied", &bytes).unwrap());
        }
        assert!(retired.upgrade().is_none(), "retired parsed font host remains rooted");
    }

    #[test]
    fn complex_scripts_are_shaped_by_the_degraded_tier() {
        // Arabic joins: the shaped word is narrower than its letters set apart.
        let arabic = include_bytes!("../tests/fonts/NotoSansArabic-Regular.ttf");
        let width = |body: &str| {
            let g = geometry(Options { body: body.into(), extrude: 0.01, ..Options::default() }, "NotoSansArabic-Regular.ttf", arabic).unwrap();
            let x: Vec<f32> = points(&g).iter().map(|p| p[0]).collect();
            x.iter().copied().fold(f32::NEG_INFINITY, f32::max) - x.iter().copied().fold(f32::INFINITY, f32::min)
        };
        let joined = width("سلام");
        let apart = width("س ل ا م");
        assert!(joined > 0.3 && joined < apart, "{joined} {apart}");
        // align_x centres the line's advance on the origin.
        let g = geometry(
            Options {
                body: "سَلام".into(),
                align_x: "center".into(),
                extrude: 0.01,
                bevel_depth: 0.0004,
                ..Options::default()
            },
            "NotoSansArabic-Regular.ttf",
            arabic,
        )
        .unwrap();
        watertight(&g, "text").unwrap();
        let x: Vec<f32> = points(&g).iter().map(|p| p[0]).collect();
        let (left, right) = (x.iter().copied().fold(f32::INFINITY, f32::min), x.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        assert!((left + right).abs() < 0.1 * (right - left), "{left} {right}");
    }
    #[test]
    fn what_moda_declines_is_refused() {
        for align_x in ["justify", "flush"] {
            let error = text(Options {
                body: "a b\nc".into(),
                align_x: align_x.into(),
                ..Options::default()
            })
            .unwrap_err()
            .to_string();
            assert!(error.contains(&format!("std/text.align_x {align_x} was removed")), "{error}");
            assert_eq!(error.lines().count(), 1, "{error}");
            assert!(error.contains("write left, center or right") && error.ends_with("see vork help upgrade"), "{error}");
        }
    }
    #[test]
    fn lines_are_one_size_apart_and_aligned() {
        let lowest = |body: &str, align_x: &str| {
            let p = points(
                &text(Options {
                    body: body.into(),
                    size: 2.,
                    align_x: align_x.into(),
                    ..Options::default()
                })
                .unwrap(),
            );
            let x = p.iter().map(|p| p[0]);
            (
                p.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min),
                x.clone().fold(f32::INFINITY, f32::min),
                x.fold(f32::NEG_INFINITY, f32::max),
            )
        };
        let (one, ..) = lowest("H", "left");
        let (two, ..) = lowest("H\nH", "left");
        let (three, ..) = lowest("H\n\nH", "left");
        assert!((one - two - 2.).abs() < 1e-3, "{one} {two}");
        assert!((one - three - 4.).abs() < 1e-3, "{one} {three}");
        let (_, left, _) = lowest("HH", "left");
        let (_, _, right) = lowest("HH", "right");
        let (_, centre_left, centre_right) = lowest("HH", "center");
        assert!(left >= 0. && left < 0.3, "{left}");
        assert!(right <= 0. && right > -0.3, "{right}");
        assert!((centre_left + centre_right).abs() < 1e-3, "{centre_left} {centre_right}");
    }
    #[test]
    fn counters_survive_caps_and_extrusion() {
        let o = Options {
            body: "O8".into(),
            extrude: 0.1,
            bevel_depth: 0.02,
            ..Options::default()
        };
        let g = text(o).unwrap();
        let p = g["buffers"]["text_position"]["data"].as_array().unwrap();
        let indices = g["buffers"]["text_indices"]["data"].as_array().unwrap();
        assert!(indices.len() > 100);
        assert!(p.iter().all(|v| {
            v.as_array()
                .unwrap()
                .iter()
                .all(|n| n.as_f64().unwrap().is_finite())
        }));
        assert!(
            p.iter()
                .any(|p| (p[2].as_f64().unwrap() - 0.12).abs() < 1e-6)
        );
        // No cap triangle may fill O's central counter.
        for t in indices.chunks_exact(3) {
            let pts: Vec<_> = t.iter().map(|i| &p[i.as_u64().unwrap() as usize]).collect();
            if pts
                .iter()
                .all(|v| (v[2].as_f64().unwrap() - 0.12).abs() < 1e-6)
            {
                let x = pts.iter().map(|p| p[0].as_f64().unwrap()).sum::<f64>() / 3.;
                let y = pts.iter().map(|p| p[1].as_f64().unwrap()).sum::<f64>() / 3.;
                assert!(!(x > 0.3 && x < 0.45 && y > 0.25 && y < 0.45));
            }
        }
    }
    #[test]
    fn invalid_options_and_missing_glyphs_fail() {
        assert!(
            text(Options {
                size: -1.,
                ..Options::default()
            })
            .is_err()
        );
        assert!(
            text(Options {
                body: "\u{10ffff}".into(),
                ..Options::default()
            })
            .is_err()
        );
        assert!(serde_json::from_str::<Options>(r#"{"bevel":1}"#).is_err());
    }
    fn closed(body: &str, bevel_depth: f32) -> Result<(), String> {
        let g = text(Options {
            body: body.into(),
            extrude: 0.01,
            bevel_depth,
            ..Options::default()
        })
        .map_err(|e| e.to_string())?;
        watertight(&g, "text")
    }
    #[test]
    fn conform_keeps_thin_triangle_winding() {
        let mut caps = VertexBuffers {
            vertices: vec![point(0., 0.), point(10000., 10001.), point(20001., 20003.)],
            indices: vec![0, 1, 2],
        };
        conform(&mut caps).unwrap();
        assert_eq!(caps.indices, [0, 2, 1]);
    }

    /// Welded geometry uses every directed edge once and its reverse once, without
    /// zero-area triangles, and is wound outward. A cap triangle outside the outline
    /// leaves an open edge and reuses another.
    pub(crate) fn watertight(g: &Value, name: &str) -> Result<(), String> {
        let data = |key: &str| g["buffers"][key]["data"].clone();
        let p: Vec<[f64; 3]> = serde_json::from_value(data(&format!("{name}_position"))).unwrap();
        let indices: Vec<usize> = serde_json::from_value(data(&format!("{name}_indices"))).unwrap();
        let mut welded = std::collections::HashMap::new();
        let id: Vec<usize> = p
            .iter()
            .map(|v| {
                let n = welded.len();
                *welded.entry(v.map(f64::to_bits)).or_insert(n)
            })
            .collect();
        let mut edges = std::collections::HashMap::<_, u32>::new();
        let (mut volume, mut slivers) = (0., 0);
        for t in indices.chunks_exact(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| p[i]);
            let cross = [
                b[1] * c[2] - b[2] * c[1],
                b[2] * c[0] - b[0] * c[2],
                b[0] * c[1] - b[1] * c[0],
            ];
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let degenerate = if a[2] == b[2] && a[2] == c[2] {
                let [a, b, c] = [a, b, c].map(|p| point(p[0] as f32, p[1] as f32));
                orient(a, b, c) == 0
            } else {
                u[1] * w[2] == u[2] * w[1]
                    && u[2] * w[0] == u[0] * w[2]
                    && u[0] * w[1] == u[1] * w[0]
            };
            slivers += usize::from(degenerate);
            volume += a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2];
            for (x, y) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *edges.entry((id[x], id[y])).or_default() += 1;
            }
        }
        let open = edges
            .iter()
            .filter(|&(&(a, b), &n)| n != 1 || edges.get(&(b, a)) != Some(&1))
            .count();
        if open > 0 || slivers > 0 || volume <= 0. {
            return Err(format!(
                "{open} unpaired edges, {slivers} zero-area triangles, volume {volume}"
            ));
        }
        Ok(())
    }
    #[test]
    fn outlined_text_resolves_overlaps_and_point_contacts_before_meshing() {
        let ring = |points: &[[f32; 2]]| points.iter().map(|&[x, y]| point(x, -y)).collect();
        let square = |x, y| ring(&[[x, y], [x + 5., y], [x + 5., y + 5.], [x, y + 5.]]);
        let options = Options {
            extrude: 0.03,
            ..Options::default()
        };
        let cases = [
            vec![square(0., 0.), square(3., 2.)],
            vec![square(0., 0.), square(5., 5.)],
            vec![square(0., 0.), ring(&[[5., 2.5], [7., 1.], [7., 4.]])],
        ];
        for rings in cases {
            let mesh = mesh_outlines(&options, &[rings], 0.02, [0.; 2]).unwrap();
            assert_boolean_solid(mesh).unwrap();
        }
    }

    #[test]
    fn text_mesh_discards_edges_collapsed_by_final_placement() {
        // At 2^24 the f32 spacing is two. The short horizontal edge
        // disappears, while the surrounding outline still encloses area.
        let outline = vec![
            point(0., 0.),
            point(1., 0.),
            point(8., -4.),
            point(8., -12.),
            point(0., -12.),
        ];
        let options = Options {
            extrude: 2.,
            ..Options::default()
        };
        let mesh = mesh_outlines(&options, &[vec![outline]], 1., [-16_777_216., 0.]).unwrap();
        assert_boolean_solid(mesh).unwrap();
    }

    #[test]
    fn placement_discards_collapsed_holes_and_components() {
        let exterior = square_outline(0., 0., 32.);
        let mut hole = square_outline(8., 8., 1.);
        hole.reverse();
        let glyphs = vec![vec![exterior, hole], vec![square_outline(40., 0., 1.)]];
        let options = Options {
            extrude: 2.,
            ..Options::default()
        };
        let origin = [-16_777_216., 0.];
        let mesh = mesh_outlines(&options, &glyphs, 1., origin).unwrap();
        assert!(mesh.p.iter().all(|p| p[0] <= 16_777_248.));
        assert_boolean_solid(mesh).unwrap();
    }

    #[test]
    fn bevel_rims_are_joined_with_and_without_straight_walls() {
        let ring = vec![
            point(0., 0.),
            point(10., 0.),
            point(10., 10.),
            point(0., 10.),
        ];
        for extrude in [0., 0.03] {
            let options = Options {
                extrude,
                bevel_depth: 0.01,
                ..Options::default()
            };
            let mesh = mesh_outlines(&options, &[vec![ring.clone()]], 0.02, [0.; 2]).unwrap();
            assert_boolean_solid(mesh).unwrap();
        }
    }

    fn square_outline(x: f32, y: f32, size: f32) -> Vec<Point> {
        vec![
            point(x, -y),
            point(x + size, -y),
            point(x + size, -y - size),
            point(x, -y - size),
        ]
    }

    #[test]
    fn a_small_convex_mark_and_large_letter_keep_the_requested_bevel() {
        let glyphs = [
            vec![square_outline(0., 0., 1.)],
            vec![square_outline(40., 0., 20.)],
        ];
        let options = Options { extrude: 0.03, bevel_depth: 0.06, ..Options::default() };
        let mesh = mesh_outlines(&options, &glyphs, 0.02, [0.; 2]).unwrap();
        let expected = [-0.06_f32, 1.26];
        let actual = mesh.p.iter().map(|p| p[0]).fold(
            [f32::INFINITY, f32::NEG_INFINITY],
            |[lo, hi], x| [lo.min(x), hi.max(x)],
        );
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
        }
        assert_boolean_solid(mesh).unwrap();
    }

    #[test]
    fn a_tight_counter_does_not_limit_separate_lines() {
        let mut hole = square_outline(4.5, 4.5, 1.);
        hole.reverse();
        let mut glyphs = vec![vec![square_outline(0., 0., 10.), hole]];
        for row in 1..=8 {
            for col in 0..24 {
                glyphs.push(vec![square_outline(30. * col as f32, 30. * row as f32, 10.)]);
            }
        }
        let options = Options { extrude: 0.03, bevel_depth: 0.06, ..Options::default() };
        let mesh = mesh_outlines(&options, &glyphs, 0.02, [0.; 2]).unwrap();
        let widest = |min_y: f32, max_y: f32| {
            mesh.p.iter()
                .filter(|p| p[1] >= min_y && p[1] <= max_y)
                .map(|p| p[0])
                .fold(f32::NEG_INFINITY, f32::max)
        };
        assert!((widest(-0.1, 0.3) - 0.2099).abs() < 1e-6);
        assert!((widest(4.7, 5.1) - 14.06).abs() < 1e-6);
        assert_boolean_solid(mesh).unwrap();
    }

    #[test]
    fn an_oversized_bevel_preserves_counters_and_disjoint_letters() {
        let square = |x, y, size| {
            vec![
                point(x, y),
                point(x + size, y),
                point(x + size, y + size),
                point(x, y + size),
            ]
        };
        let mut hole = square(2., 2., 6.);
        hole.reverse();
        let glyphs = [vec![square(0., 0., 10.), hole], vec![square(11., 0., 10.)]];
        let options = Options {
            extrude: 0.03,
            bevel_depth: 0.1,
            ..Options::default()
        };
        let mesh = mesh_outlines(&options, &glyphs, 0.02, [0.; 2]).unwrap();
        assert_boolean_solid(mesh).unwrap();
    }

    #[test]
    fn every_fixture_glyph_is_a_boolean_solid() {
        use moda_text::vector::otjs::OtjsFont;
        use std::sync::Arc;

        let fixtures: [(&str, &[u8], &[(&str, f32)]); 6] = [
            ("Liberation Sans", FONT, &[]),
            (
                "Michroma",
                include_bytes!("../tests/fonts/text-manifold/Michroma-Regular.ttf"),
                &[],
            ),
            (
                "Syncopate Regular",
                include_bytes!("../tests/fonts/text-manifold/Syncopate-Regular.ttf"),
                &[],
            ),
            (
                "Syncopate Bold",
                include_bytes!("../tests/fonts/text-manifold/Syncopate-Bold.ttf"),
                &[],
            ),
            (
                "Fraunces",
                include_bytes!("../tests/fonts/text-manifold/Fraunces-Latin.ttf"),
                &[("wght", 900.), ("SOFT", 100.)],
            ),
            (
                "Lobster subset",
                include_bytes!("../tests/fonts/text-manifold/VorkScriptFixture-Regular.ttf"),
                &[],
            ),
        ];
        let mut failures = Vec::new();
        for (name, bytes, axes) in fixtures {
            let axes = axes
                .iter()
                .map(|&(tag, value)| (tag.to_owned(), value))
                .collect::<Vec<_>>();
            let face = ttf_parser::Face::parse(bytes, 0).unwrap();
            let font = OtjsFont::parse_instance(&Arc::new(bytes.to_vec()), &axes).unwrap();
            let upem = f32::from(face.units_per_em());
            let options = Options {
                extrude: 0.03,
                ..Options::default()
            };
            let mut checked = 0;
            for glyph in 0..face.number_of_glyphs() {
                let rings = font.glyph_em_contours(u32::from(glyph)).unwrap();
                if rings.is_empty() {
                    continue;
                }
                let rings = rings
                    .iter()
                    .map(|ring| {
                        ring.iter()
                            .map(|&[x, y]| point(x as f32 * upem, y as f32 * upem))
                            .collect()
                    })
                    .collect::<Vec<_>>();
                let result = mesh_outlines(&options, &[rings], 0.1 / upem, [0.; 2])
                    .and_then(assert_boolean_solid);
                checked += 1;
                if let Err(error) = result {
                    failures.push(format!("{name}, glyph {glyph}: {error:#}"));
                }
            }
            assert!(checked > 100, "{name}: only {checked} outlined glyphs");
            eprintln!("{name}: {checked} outlined glyphs");
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    fn assert_boolean_solid(mesh: Mesh) -> Result<()> {
        let faces = mesh
            .i
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect::<Vec<_>>();
        let normal = crate::modelling::Channel {
            width: 3,
            values: mesh.n.iter().map(|&[x, y, z]| [x, y, z, 0.]).collect(),
        };
        let solid = crate::modelling::Mesh {
            positions: mesh.p,
            vertex_ids: vec![],
            slots: vec![0; faces.len()],
            faces,
            slot_count: 1,
            channels: [("NORMAL".into(), normal)].into(),
            missing: Default::default(),
        }
        .solid()?;
        ensure!(solid.volume() > 0., "glyph must enclose positive volume");
        Ok(())
    }

    #[test]
    fn extruded_ascii_is_closed_and_outward() {
        let ascii: String = (' '..='~').collect();
        for bevel in [0., 0.0004] {
            closed(&format!("{ascii}\n{ascii}"), bevel).unwrap();
        }
    }
}
