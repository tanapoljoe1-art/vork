//! paint/ — gradients, patterns, filters, and perspective warps.
//!
//! Submodules:
//! - `gradient` — gradient model, `PathGradientData`, bounds including stroke,
//!   and conic CSS parity (conic strokes remain unsupported).
//! - `pattern` — `PathPatternData` packing (repeat encode, HSV/colorChange/
//!   overlay chain data, inverse-homography perspective, placeholder constants),
//! - `homography` — 2D projective transforms and distort matrix validation,
//! - `image_source` — pattern texture sourcing (`data:` URIs and `moda-assets`
//!   bindings),
//! - `draw` — GPU-side helpers (pattern texture upload + bind-group cache).
//!
//! The WGSL shaders (`wgsl/path-gradient.wgsl`, `wgsl/path-pattern.wgsl`)
//! perform the paint math; this module packs instance data and routes draws.
//! Blend/depth state comes from the shader manifest pipeline descriptors.
//!
//! ## Paint routing (order is significant)
//!
//! The fill is the node's top visible layer (`moda_scene::paint::node_fills`):
//! its paint `type` determines the route. Every visible layer draws: a paint
//! stack draws one clone of the node per layer (`layers`), so each clone's
//! top layer is the layer it draws.
//!
//! 1. custom shader fill (a renderable `shader` effect, or a shader paint) →
//!    shader pipeline,
//! 2. a gradient paint → gradient pipeline,
//! 3. an image or video paint → pattern pipeline; a visible gradient
//!    stroke adds a second, stroke-only gradient overlay draw,
//! 4. visible gradient stroke on a solid/no fill → gradient pipeline
//!    (fillType 0 keeps the fill solid),
//! 5. otherwise → solid pipeline.

/// Link one Slang-generated paint function with the path draw's stage interface.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PathProgramSource {
    pub image_count: u32,
    pub time: bool,
    pub input_words: Vec<u32>,
    /// Supplied-mask word and bit, then the word holding the image slot.
    pub image_inputs: Vec<(u32, u32, u32)>,
    pub wgsl: String,
    pub entry: String,
}

/// Extend a planned texture key with the installed paint values behind its bindings.
pub(crate) fn revised_key(key: u64, paint_revision: u64) -> u64 {
    use std::hash::BuildHasher;
    rustc_hash::FxBuildHasher.hash_one((key, paint_revision))
}

// WGSL locals shadow module functions. Keep every wrapper binding distinct
// from the paint entries it calls, including the bitmap's multi-unit dispatch.
fn paint_argument_prefix(entries: &[&str]) -> String {
    (0..).map(|i| format!("paintArg{i}_"))
        .find(|prefix| entries.iter().all(|entry| !entry.starts_with(prefix)))
        .expect("finite paint entry names")
}

impl PathProgramSource {
    pub fn body_module(&self) -> String {
        format!("{}\n{}\n{}\n{}", moda_shaders::PATH_CLIP, self.library(), include_str!("program-record.wgsl"), include_str!("program.wgsl"))
    }

    /// The bitmap fallback shades the ordered Swash coverages in one fragment.
    /// Units share the material input table and evaluate on the bitmap source grid.
    pub(crate) fn bitmap_source(sources: &[Self], units: &[u32]) -> Self {
        use std::fmt::Write;
        let mut wgsl = String::new();
        for &unit in units { wgsl.push_str(&sources[unit as usize].wgsl); }
        let entries = units.iter().map(|&unit| sources[unit as usize].entry.as_str()).collect::<Vec<_>>();
        let arg = paint_argument_prefix(&entries);
        writeln!(wgsl, "\nvar<private> bitmapPaintUnit: u32;").unwrap();
        writeln!(wgsl, "fn bitmapPaint({arg}p:vec2f, {arg}uv:vec2f, {arg}stroke:vec2f, {arg}time:f32,
            {arg}base:u32, {arg}ink:vec4f, {arg}glyph:u32, {arg}count:u32, {arg}line:u32,
            {arg}ordinal:u32, {arg}run:u32, {arg}glyphUV:vec2f)->vec4f {{ switch bitmapPaintUnit {{").unwrap();
        for &unit in units {
            let source = &sources[unit as usize];
            writeln!(wgsl, "case {unit}u: {{ return {}({arg}p,{arg}uv,{arg}stroke,{arg}time,{arg}base,{arg}ink,
                {arg}glyph,{arg}count,{arg}line,{arg}ordinal,{arg}run,{arg}glyphUV); }}", source.entry).unwrap();
        }
        wgsl.push_str("default: { return vec4f(0); } } }\n");
        Self { image_count: sources.first().map_or(0, |s| s.image_count), wgsl, entry: "bitmapPaint".into(), time:false, input_words:Vec::new(), image_inputs:Vec::new() }
    }

    pub(crate) fn library(&self) -> String {
        let sampler = if self.image_count == 0 {
            "fn vork_sample_image(slot:u32,uv:vec2f,dx:vec2f,dy:vec2f)->vec4f{return vec4f(1);}".to_owned()
        } else {
            format!("{}\n{}\n", moda_shaders::texture_image_sampler("materialImage", "paintTextures"),
                include_str!("program-images.wgsl").replace("IMAGE_COUNT", &self.image_count.to_string()))
        };
        let prefix = paint_argument_prefix(&[self.entry.as_str()]);
        let link = |template: &str| template.replace("PAINT_ARG_", &prefix).replace("PAINT_ENTRY", &self.entry);
        format!("{}\n{}\n{}\n{}\n{}\n{}", self.wgsl, sampler, moda_shaders::STROKE_UV,
            link(include_str!("program-inputs.wgsl")), include_str!("program-errors.wgsl"), link(include_str!("text-inputs.wgsl")))
    }
}

pub mod draw;
pub mod gradient;
pub mod homography;
pub mod image_source;
pub use moda_assets::{ImageFrame, ImageSlot};
pub mod layers;
mod mask_footprint;
mod bitmap_derivatives;
pub mod pattern;
pub mod shape_sdf;

pub use gradient::{
    build_gradient_instance, fill_paints, gradient_box, gradient_has_transparency,
    has_gradient_fill, has_stroke_paint, has_visible_gradient_stroke, painted_stroke_width,
    stroke_gradient_has_transparency, GradientInstance,
};
pub use image_source::{
    resolve_pattern_source, DecodedImage, ExternalTextureRef, PatternTexture,
    PatternTextureState,
};
pub use pattern::{
    build_pattern_instance, node_distort, NodeDistort, PatternInstance, PatternInstanceContext,
    PerspectivePattern,
};
pub use shape_sdf::{
    build_gradient_shape_instance, build_solid_shape_instance, classify_gradient_shape,
    classify_solid_shape_body, stroke_preserves_shadow_cover, ShapeGradientSdfInstance,
    ShapeSolidSdfInstance, ShapeType, StrokeFields,
};

use moda_scene::paint::Paint;
use moda_scene::types::RawNode;

/// A pattern body's full draw payload: packed instance + resolved texture +
/// sampler selection. Carried by `seams::BodyPaint::Pattern` (GPU-free, so
/// the `CoveragePlan` IR stays consumable by a CPU backend).
#[derive(Clone, PartialEq)]
pub struct PatternBody {
    pub instance: PatternInstance,
    pub texture: PatternTexture,
    /// Private GPU storage for a retained pattern whose texels changed in place.
    pub(crate) texture_slot: Option<u64>,
    pub sampler: moda_scene::paint::ImageSampler,
}

// The private GPU slot does not enter plan debug fingerprints.
impl std::fmt::Debug for PatternBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut body = f.debug_struct("PatternBody");
        body.field("instance", &self.instance).field("texture", &self.texture);
        // Keep existing diagnostics stable for the original sampler pair.
        if self.sampler == draw::placement_sampler(true) {
            body.field("clamp_sampler", &true);
        } else if self.sampler == draw::placement_sampler(false) {
            body.field("clamp_sampler", &false);
        } else {
            body.field("sampler", &self.sampler);
        }
        body.finish()
    }
}

impl PartialEq for PatternTexture {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key && self.state == other.state
    }
}

impl PartialEq for GradientInstance {
    fn eq(&self, other: &Self) -> bool {
        bytemuck::bytes_of(self) == bytemuck::bytes_of(other)
    }
}

impl PartialEq for PatternInstance {
    fn eq(&self, other: &Self) -> bool {
        bytemuck::bytes_of(self) == bytemuck::bytes_of(other)
    }
}

/// How a body's FILL routes (step 1 is reported separately since M3f owns it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillRoute {
    Program(moda_scene::paint::PathProgram),

    /// Gradient pipeline owns the whole body (fill gradient, or solid fill +
    /// gradient stroke).
    Gradient,
    /// Pattern pipeline owns the fill (gradient-stroke overlay drawn extra).
    Pattern,
    Solid,
}

/// Production routing order — see module docs.
///
/// Routes the node's fill stack (`moda_scene::paint::node_fills`) from the top
/// layer down: the first visible layer's paint type names the pipeline (a
/// paint stack routes each layer's clone, `layers`).
pub fn classify_fill(node: &RawNode) -> FillRoute {
    // A renderable shader fill beats lower fills (including pattern); a stale
    // or invalid shader effect falls through to the underlying fill.

    for fill in moda_scene::paint::node_fills_shared(node).iter().rev() {
        // Use the same eligibility as the layer plan, including programs evaluated before opacity.
        if !moda_scene::paint::evaluates(&fill.paint, fill.visible, fill.opacity) {
            continue;
        }
        match fill.paint {

            Paint::Linear(_)
            | Paint::Radial(_)
            | Paint::Conic(_)
            | Paint::Diamond(_)
            | Paint::Freeform(_) => return FillRoute::Gradient,
            // A video fill renders through the pattern texture path (its
            // poster, or the live `video:<nodeId>` stream), exactly like an
            // image; a missing poster/src resolves to the same white
            // placeholder.
            Paint::Image(_) | Paint::Video(_) => return FillRoute::Pattern,

            Paint::Program(program) => return FillRoute::Program(program),
            Paint::Solid(_) => break,
        }
    }
    if let Some(program) = moda_scene::paint::with_top_stroke(node, |stroke| match stroke?.paint {
        Paint::Program(program) => Some(program), _ => None,
    }) { return FillRoute::Program(program); }
    if has_visible_gradient_stroke(node) {
        return FillRoute::Gradient;
    }
    FillRoute::Solid
}

#[cfg(test)]
mod tests {
    use super::*;
    use moda_scene::value::json;

    fn raw(v: moda_scene::value::Value) -> RawNode {
        RawNode::from_value(v).unwrap()
    }

    const LINEAR: &str = r##"{"type": "linear", "start": {"x": 0, "y": 0}, "end": {"x": 100, "y": 0},
        "stops": [{"offset": 0, "color": "#fff"}, {"offset": 1, "color": "#000"}]}"##;

    fn linear() -> moda_scene::value::Value {
        moda_scene::value::from_str(LINEAR).unwrap()
    }

    #[test]
    fn video_fill_routes_to_pattern() {
        // A `'video'` fill renders its poster through the pattern
        // texture path — it routes to Pattern just like an image pattern.
        let node = raw(json!({"id": "n", "type": "rectangle",
            "fills": [{"id": "fill-0", "paint": {"type": "video", "posterSrc": "data:x", "playback": {}, "placement": {}}}]}));
        assert_eq!(classify_fill(&node), FillRoute::Pattern);

        // Mirrors pattern: a video fill with no poster still routes to Pattern
        // (resolves to the white placeholder downstream).
        let node = raw(json!({"id": "n", "type": "rectangle", "fills": [{"id": "fill-0", "paint": {"type": "video", "playback": {}, "placement": {}}}]}));
        assert_eq!(classify_fill(&node), FillRoute::Pattern);

        // A gradient layer above the video routes to Gradient (the top layer
        // draws; it used to be any stale gradient field, [Q1]).
        let node = raw(json!({"id": "n", "type": "rectangle", "fills": [
            {"id": "fill-0", "paint": {"type": "video", "posterSrc": "data:x"}},
            {"id": "fill-1", "paint": linear()}]}));
        assert_eq!(classify_fill(&node), FillRoute::Gradient);
    }
}

#[cfg(test)]
mod retained_native_regressions {
    use super::*;
    use moda_scene::value::json;
    fn raw(v: moda_scene::value::Value) -> RawNode { RawNode::from_value(v).unwrap() }
    fn linear() -> moda_scene::value::Value {
        json!({"type": "linear", "start": {"x": 0, "y": 0}, "end": {"x": 100, "y": 0},
            "stops": [{"offset": 0, "color": "#fff"}, {"offset": 1, "color": "#000"}]})
    }

    #[test]
    fn routing_order_copies_the_bugs() {
        // The top visible fill's paint type routes ([Q1]: gradient fields no
        // longer beat the chosen image). An image over a gradient → Pattern.
        let node = raw(json!({"id": "n", "type": "rectangle", "fills": [
            {"id": "fill-0", "paint": linear()},
            {"id": "fill-1", "paint": {"type": "image", "src": "data:x"}}]}));
        assert_eq!(classify_fill(&node), FillRoute::Pattern);
        // …and with the image hidden, the gradient under it routes.
        let node = raw(json!({"id": "n", "type": "rectangle", "fills": [
            {"id": "fill-0", "paint": linear()},
            {"id": "fill-1", "visible": false, "paint": {"type": "image", "src": "data:x"}}]}));
        assert_eq!(classify_fill(&node), FillRoute::Gradient);
        // …and so does a 0% image (it doesn't draw): the solid under it routes, as the layer plan draws it.
        let node = raw(json!({"id": "n", "type": "rectangle", "fills": [
            {"id": "fill-0", "paint": {"type": "solid", "color": "#ff0000"}},
            {"id": "fill-1", "opacity": 0.0, "paint": {"type": "image", "src": "data:x"}}]}));
        assert_eq!(classify_fill(&node), FillRoute::Solid);

        // Solid fill + visible gradient stroke → gradient pipeline.
        let node = raw(json!({"id": "n", "type": "rectangle",
            "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#ff0000"}}],
            "strokes": [{"id": "stroke-0", "paint": linear(), "width": 4}]}));
        assert_eq!(classify_fill(&node), FillRoute::Gradient);

        // Zero-width gradient stroke falls through to solid.
        let node = raw(json!({"id": "n", "type": "rectangle",
            "fills": [{"id": "fill-0", "paint": {"type": "solid", "color": "#ff0000"}}],
            "strokes": [{"id": "stroke-0", "paint": linear(), "width": 0}]}));
        assert_eq!(classify_fill(&node), FillRoute::Solid);

        let node = raw(json!({"id": "n", "type": "rectangle",
            "fills": [{"id": "fill-0", "paint": {"type": "image", "src": "data:x", "placement": {}}}]}));
        assert_eq!(classify_fill(&node), FillRoute::Pattern);
    }
}

pub(crate) mod stroke_stencil;
