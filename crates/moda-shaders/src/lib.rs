//! moda-shaders — WGSL shaders and pipeline-state manifest for `moda-engine`.
//!
//! `build.rs` naga-validates every module under `wgsl/` and embeds the sources;
//! this crate exposes them plus a typed view of `manifest.json` (bind layouts,
//! vertex layouts, blend/depth state, packing tables, pinned constants).

pub mod working_color;
pub use working_color::WorkingColor;

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde::Deserialize;

/// One extracted WGSL module, embedded byte-for-byte at compile time.
#[derive(Debug, Clone, Copy)]
pub struct ShaderSource {
    /// Extraction module id (= file stem), e.g. `path-solid` or `backdrop-blur`.
    pub id: &'static str,
    /// Path relative to the crate root, e.g. `wgsl/path-solid.wgsl`.
    pub file: &'static str,
    /// The composed production WGSL.
    pub source: &'static str,
}

include!(concat!(env!("OUT_DIR"), "/modules_gen.rs"));
include!(concat!(env!("OUT_DIR"), "/pattern_instance.rs"));

/// Gradient placement and interpolation shared by path and native bitmap text paint.
pub const GRADIENT_FILL: &str = concat!(include_str!("../wgsl/include/srgb.wgsl"), "\n",
    include_str!("../wgsl/include/gradient-stops.wgsl"), "\n",
    include_str!("../wgsl/include/gradient-space.wgsl"), "\n",
    include_str!("../wgsl/include/gradient-geometry.wgsl"), "\n", include_str!("../wgsl/include/gradient-fill.wgsl"));

/// Explicit sampler addressing, footprint selection and interpolation shared by canvas paints.
pub fn texture_image_sampler(prefix: &str, textures: &str) -> String {
    include_str!("image-sampler.wgsl").replace("PREFIX", prefix).replace("TEXTURES", textures)
}

/// Decode the stroke coordinate stream in path paint programs and gradients.
pub const STROKE_UV: &str = include_str!("../wgsl/include/stroke-uv.wgsl");

/// Common frame/clip code for the path material pipeline.
pub const PATH_CLIP: &str = concat!(include_str!("../wgsl/include/path-frame.wgsl"), "\n",
    include_str!("../wgsl/include/rect-clip.wgsl"), "
",
    include_str!("../wgsl/include/vector-text-bounds.wgsl"), "
",
    include_str!("../wgsl/include/path-placement.wgsl"));

/// The raw extraction manifest (see `Manifest` for the typed view).
pub const MANIFEST_JSON: &str = include_str!("../manifest.json");

pub fn module_source(id: &str) -> Option<&'static ShaderSource> {
    let file = &manifest().modules.get(id)?.file;
    MODULES.iter().find(|m| m.file == file)
}

/// Each vertex carries its ordinary paint owner. The owner's slot selects its
/// projection and destination view. Only the layered entry reads this binding.
pub fn layered_path_vertex(width: u32) -> String {
    format!(r#"
struct CaptureProjection {{ viewProjection: mat4x4f, worldToPixel: vec4f }}
@group(0) @binding(0) var<uniform> captures: array<CaptureProjection, {width}>;

@vertex fn layeredVertex(vertex: VertexInput, @builtin(view_index) view: u32) -> VertexOutput {{
    let owner = vertex.owner;
    let path = paths[owner];
    let frame = captures[view];
    var output = solidVertex(vertex, owner, models[owner], frame.viewProjection,
                             projectRectClipIn(path.pageClipBounds, frame.worldToPixel));
    if view != path.slot {{ output.position = vec4f(0., 0., -1., 1.); }}
    return output;
}}
"#)
}

// ---------------------------------------------------------------------------
// Typed manifest
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub struct Manifest {
    pub counts: Counts,
    pub pinned_constants: PinnedConstants,
    /// Fixed-function blend approximations as data (note overlay's `src-alpha`
    /// color factor; it is *not* literally "normal").
    pub blend_modes: BTreeMap<String, BlendState>,
    pub modules: BTreeMap<String, ModuleMeta>,
    /// Vector text engine pinned constants (instance ABI, curve extraction
    /// tolerances, AA pad, effect defaults).
    pub vector_text: VectorTextConstants,
}

#[derive(Debug, Deserialize)]
pub struct VectorTextConstants {
    /// 17 words / 68 bytes per glyph instance: pen(2) + fontSizePx(1) +
    /// emBox(4) + firstCurve/curveCount as raw u32(2), then the KineticText
    /// per-glyph transform glyphLin(4) + glyphOff(2) + glyphOpacity(1) + localAaPx(1).
    #[serde(rename = "ANALYTIC_INSTANCE_FLOATS")]
    pub analytic_instance_floats: u32,
    #[serde(rename = "ANALYTIC_INSTANCE_BYTES")]
    pub analytic_instance_bytes: u32,
    #[serde(rename = "TEXT_GRADIENT_UNIFORM_BYTES")]
    pub text_gradient_uniform_bytes: u32,
    /// Max deviation (em) when subdividing CFF cubics into quadratics.
    #[serde(rename = "CUBIC_TOLERANCE_EM")]
    pub cubic_tolerance_em: f64,
    #[serde(rename = "MAX_CUBIC_SEGMENTS")]
    pub max_cubic_segments: u32,
    #[serde(rename = "DEGENERATE_EPSILON_SQ")]
    pub degenerate_epsilon_sq: f64,
    /// Extra device px around each glyph quad so the AA feather isn't clipped.
    #[serde(rename = "ANALYTIC_AA_PAD_DEVICE_PX")]
    pub analytic_aa_pad_device_px: f64,
    #[serde(rename = "EFFECT_PAD_MAX_EM")]
    pub effect_pad_max_em: f64,
    #[serde(rename = "DEFAULT_SHADOW_OFFSET_PX")]
    pub default_shadow_offset_px: f64,
    #[serde(rename = "DEFAULT_SHADOW_OPACITY")]
    pub default_shadow_opacity: f64,
    /// 3 control points × vec2<f32> per quadratic segment in the curve storage buffer.
    pub floats_per_curve: u32,
}

#[derive(Debug, Deserialize)]
pub struct Counts {
    pub total_modules: usize,
}

#[derive(Debug, Deserialize)]
pub struct PinnedConstants {
    #[serde(rename = "STROKE_DEPTH_OFFSET")]
    pub stroke_depth_offset: f64,
    pub drop_shadow_blur_algorithm: String,
    pub depth_format: String,
    pub msaa_sample_count: u32,
    pub mask_bind_group_index: MaskBindGroupIndex,
    #[serde(rename = "AA_PIXEL_EXPANSION")]
    pub aa_pixel_expansion: f64,
    #[serde(rename = "MIN_BLUR_RADIUS")]
    pub min_blur_radius: f64,
    #[serde(rename = "MIN_GRADIENT_STOP_DIFF")]
    pub min_gradient_stop_diff: f64,
}

#[derive(Debug, Deserialize)]
pub struct MaskBindGroupIndex {
    pub default: u32,
    pub image_backed: u32,
}

#[derive(Debug, Deserialize)]
pub struct ModuleMeta {
    pub file: String,
    pub label: String,
    /// `backdrop` | `system`
    pub class: String,
    /// `render` | `compute` | `fragment-library`
    pub kind: String,
    #[serde(default)]
    pub pipelines: Vec<PipelineDesc>,

    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct PipelineDesc {
    pub kind: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub vertex: Option<VertexStateDesc>,
    #[serde(default)]
    pub fragment: Option<FragmentStateDesc>,
    #[serde(default)]
    pub compute: Option<ProgrammableStageDesc>,
    #[serde(default, rename = "depthStencil")]
    pub depth_stencil: Option<DepthStencilDesc>,
    #[serde(default)]
    pub multisample: Option<MultisampleDesc>,
    #[serde(default)]
    pub primitive: Option<PrimitiveDesc>,
}

#[derive(Debug, Deserialize)]
pub struct ModuleRef {
    #[serde(rename = "$module")]
    pub module: String,
}

#[derive(Debug, Deserialize)]
pub struct VertexStateDesc {
    pub module: ModuleRef,
    #[serde(rename = "entryPoint")]
    pub entry_point: String,
    #[serde(default)]
    pub buffers: Option<Vec<VertexBufferDesc>>,
}

#[derive(Debug, Deserialize)]
pub struct VertexBufferDesc {
    #[serde(rename = "arrayStride")]
    pub array_stride: u64,
    /// `"vertex"` (default when absent) or `"instance"` (the vector-text
    /// analytic glyph-instance buffer).
    #[serde(default, rename = "stepMode")]
    pub step_mode: Option<String>,
    pub attributes: Vec<VertexAttributeDesc>,
}

#[derive(Debug, Deserialize)]
pub struct VertexAttributeDesc {
    pub format: String,
    pub offset: u64,
    #[serde(rename = "shaderLocation")]
    pub shader_location: u32,
}

#[derive(Debug, Deserialize)]
pub struct FragmentStateDesc {
    pub module: ModuleRef,
    #[serde(rename = "entryPoint")]
    pub entry_point: String,
    pub targets: Vec<Option<ColorTargetDesc>>,
}

#[derive(Debug, Deserialize)]
pub struct ColorTargetDesc {
    pub format: String,
    #[serde(default)]
    pub blend: Option<BlendState>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct BlendState {
    pub color: BlendComponent,
    pub alpha: BlendComponent,
}

#[derive(Debug, Deserialize, Clone)]
pub struct BlendComponent {
    #[serde(rename = "srcFactor")]
    pub src_factor: String,
    #[serde(rename = "dstFactor")]
    pub dst_factor: String,
    pub operation: String,
}

#[derive(Debug, Deserialize)]
pub struct ProgrammableStageDesc {
    pub module: ModuleRef,
    #[serde(rename = "entryPoint")]
    pub entry_point: String,
}

#[derive(Debug, Deserialize)]
pub struct DepthStencilDesc {
    pub format: String,
    #[serde(rename = "depthWriteEnabled")]
    pub depth_write_enabled: bool,
    #[serde(rename = "depthCompare")]
    pub depth_compare: String,
}

#[derive(Debug, Deserialize)]
pub struct MultisampleDesc {
    pub count: u32,
}

#[derive(Debug, Deserialize)]
pub struct PrimitiveDesc {
    #[serde(default)]
    pub topology: Option<String>,
}

/// Parsed manifest singleton.
pub fn manifest() -> &'static Manifest {
    static MANIFEST: OnceLock<Manifest> = OnceLock::new();
    MANIFEST
        .get_or_init(|| serde_json::from_str(MANIFEST_JSON).expect("manifest.json deserializes"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_blend_is_src_alpha_not_normal_prose() {
        // DECISION §1.3: blend state ships as extracted data precisely because
        // overlay's color factor is src-alpha (not "one" like normal).
        let overlay = &manifest().blend_modes["overlay"];
        assert_eq!(overlay.color.src_factor, "src-alpha");
        assert_eq!(overlay.color.dst_factor, "one-minus-src-alpha");
        let normal = &manifest().blend_modes["normal"];
        assert_eq!(normal.color.src_factor, "one");
    }

    #[test]
    fn path_and_page_helpers_are_shared_and_preserve_alpha_conventions() {
        let dead_defs = [
            "const AA_PIXEL_EXPANSION",
            "const MIN_BLUR_RADIUS",
            "const MIN_GRADIENT_STOP_DIFF",
            "fn getQuadUV(",
            "fn getCenteredQuadPosition(",
            "fn rotate2(",
            "fn srgbToLinear(",
            "fn linearToSrgb(",
            "fn luminance(",
            "fn desaturate(",
            "fn applyOpacity(",
            "fn blendNormal(",
        ];
        for module in MODULES {
            for def in dead_defs {
                assert!(
                    !module.source.contains(def),
                    "{}: unreachable utility definition `{def}` should not be present",
                    module.id,
                );
            }
        }

        // Authored straight sRGB shaders convert to working color before premultiplying;
        // working-space shaders premultiply directly without double-converting.
        for id in ["path-solid", "path-gradient", "page-fill", "path-shadow"] {
            let src = module_source(id).expect(id).source;
            assert!(
                src.contains("return premultiplyAuthoredAlpha("),
                "{id} must convert authored color to working color before premultiplying",
            );
        }
        for id in ["path-pattern", "shape-gradient"] {
            let src = module_source(id).expect(id).source;
            assert!(
                src.contains("return premultiplyAlpha("),
                "{id} must premultiply working-space color directly",
            );
            assert!(
                !src.contains("return premultiplyAuthoredAlpha("),
                "{id} must not double-convert working-space color via premultiplyAuthoredAlpha",
            );
        }

        // Vertex-index quad shaders share quad-position.wgsl; vertex-buffer path shaders omit it.
        for id in ["page-fill", "layer-blur-composite"] {
            let src = module_source(id).expect(id).source;
            assert!(src.contains("getUnitQuadPosition("), "{id} should use shared unit quad");
            assert_eq!(src.matches("fn getUnitQuadPosition(").count(), 1, "{id}");
        }
        for id in ["path-shadow", "shape-solid", "shape-gradient"] {
            let src = module_source(id).expect(id).source;
            assert!(src.contains("getNormalizedQuadPosition("), "{id} should use shared normalized quad");
            assert_eq!(src.matches("fn getNormalizedQuadPosition(").count(), 1, "{id}");
        }
        for id in ["path-solid", "path-pattern", "path-gradient"] {
            let src = module_source(id).expect(id).source;
            assert!(!src.contains("fn getUnitQuadPosition("), "{id} should not include quad helpers");
            assert!(!src.contains("fn getNormalizedQuadPosition("), "{id} should not include quad helpers");
        }
    }

}

#[cfg(test)]
mod retained_native_regressions {
    use super::*;

    #[test]
    fn working_colour_is_spliced_where_authored_colour_meets_the_frame() {
        use super::working_color::{specialize, WorkingColor};
        use vork_scene::v2::WorkingColorSpace as S;
        let spliced: std::collections::BTreeSet<&str> =
            MODULES.iter().filter(|m| m.source.contains("// working-color begin")).map(|m| m.id).collect();
        let expected: std::collections::BTreeSet<&str> = [
            "layer-filter-shadow", "mask-coverage", "page-fill", "path-gradient", "path-pattern", "path-shadow", "path-solid",
            "shape-gradient", "shape-solid", "text-decoration",
            "vector-text-analytic", "vector-text-analytic-gradient", "vector-text-tess",
        ].into_iter().collect();
        assert_eq!(spliced, expected);
        // Display P3: every step of both conversions (columns of linear Rec.709 to P3, and back).
        let p3 = WorkingColor {
            from_srgb: S::Srgb.conversion(S::DisplayP3),
            to_srgb: S::DisplayP3.conversion(S::Srgb),
        };
        let identity = "fn workingRgb(c: vec3<f32>) -> vec3<f32> { return c; }";
        let col0 = p3.from_srgb.steps().1.unwrap().to_cols_array_2d()[0];
        let first_column = format!("mat3x3<f32>(vec3<f32>({:?}, {:?}, {:?})", col0[0], col0[1], col0[2]);
        for m in MODULES {
            let default = specialize(None, m.source.into());
            assert_eq!(default.as_ref(), m.source, "{}: an sRGB engine compiles the module as it is", m.id);
            let converted = specialize(Some(&p3), m.source.into());
            if !spliced.contains(m.id) {
                assert_eq!(converted.as_ref(), m.source, "{}", m.id);
                continue;
            }
            assert!(m.source.contains(identity), "{}", m.id);
            assert!(!converted.contains(identity), "{}: the sRGB definitions are replaced", m.id);
            assert_eq!(converted.matches("fn workingRgb(").count(), 1, "{}", m.id);
            assert_eq!(converted.matches("fn workingToSrgb(").count(), 1, "{}", m.id);
            assert!(converted.contains(&first_column), "{}: {first_column}", m.id);
        }
        // The conversion on the CPU is the same arithmetic: sRGB red as Display P3 code values, and back.
        let red = p3.rgba([1., 0., 0., 0.5]);
        for (a, b) in red.into_iter().zip([0.9174876, 0.2002867, 0.1385606, 0.5]) { assert!((a - b).abs() < 2e-5, "{red:?}"); }
        let back = p3.to_srgb.apply([red[0], red[1], red[2]]);
        for (a, b) in back.into_iter().zip([1., 0., 0.]) { assert!((a - b).abs() < 2e-5, "{back:?}"); }
        // A linear working space decodes authored colour and encodes on the way back; equal primaries have no matrix.
        let linear = WorkingColor {
            from_srgb: S::Srgb.conversion(S::LinearRec709),
            to_srgb: S::LinearRec709.conversion(S::Srgb),
        };
        assert!((linear.rgba([0.5, 0.5, 0.5, 1.])[0] - 0.21404114).abs() < 1e-6);
        assert_eq!(linear.from_srgb.wgsl("f").matches(" v = ").count(), 2);
        // Extended range: the transfer is linear below zero and its power curve continues above one.
        assert!((linear.from_srgb.apply([-0.1292, 0., 2.])[0] + 0.01).abs() < 1e-7);
        assert!((linear.to_srgb.apply(linear.from_srgb.apply([0., 0., 2.]))[2] - 2.).abs() < 1e-4);
    }
}
