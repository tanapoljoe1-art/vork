//! text_draw.rs — text rendering (consumes `seams::TextQuadBatch`).
//!
//! Two halves:
//!
//! 1. **Plan side** (no GPU): `build_richtext_item` / `build_shape_text_item` / `plan_connector_text` lay a text
//!    node out on the vector lane (`moda_text::vector::build_vector_node_ops`: glyph outlines drawn analytically)
//!    and emit `DrawItem::Text(TextQuadBatch)`. A node the vector lane declines (no usable font for a run, a
//!    shaping failure) falls to the degraded tier: one cosmic-text raster quad (`build_degraded_batch`).
//!
//! 2. **GPU side**: `TextDraw` builds the extracted text pipelines (`vector-text-*`, `<id>.vector-text-fill`,
//!    `text-decoration`, `text-emoji` — blend/depth/vertex state from the manifest descriptors, never hand-coded),
//!    uploads glyph curves / emoji cells / degraded rasters, packs a 256-aligned uniform arena (model/color/
//!    params/clip per draw — the production dynamic-offset ring), and draws batches inside the transparent bucket
//!    loop AFTER paths (`renderTransparentItemsWithText`).
//!
//! Fonts come from a `moda_text::TextHost` — vendored bytes under `fixtures/oracle/fonts` natively (env
//! `MODA_FONTS_DIR` overrides), the installed VFS on wasm.

use std::io::Write as _;
mod bitmap;

use crate::records::{Column, PendingRecords};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use moda_text::lru::ByteLruCache;
use moda_text::ops::{TextNodeSpec, TextOp, TextOpPipeline};
use moda_text::TextHost;

use crate::device::GpuContext;
use crate::seams::TextQuadBatch;

/// Local-to-screen scales shared with the prepared-batch cache. Outline AA uses
/// the shorter axis and scalable glyph rasters sample at the longer axis.
pub fn model_axis_scales(model_matrix: &[f32; 16]) -> [f64; 2] {
    let sx = f64::from(model_matrix[0]).hypot(f64::from(model_matrix[1]));
    let sy = f64::from(model_matrix[4]).hypot(f64::from(model_matrix[5]));
    [sx.min(sy), sx.max(sy)]
}

/// The packed operation record indexes a compact placement shared by all operations of this batch.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VectorUniform {
    placement: u32,
    _pad: [u32; 3],
    color: [f32; 4],
    params: [f32; 4],
    clip: [f32; 4],
    distort: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VectorPlacement {
    model: [f32; 16],
    padding: [f32; 2],
    _pad: [f32; 2],
}

impl VectorPlacement {
    fn new(model: [f32; 16], padding: Option<f64>) -> Self {
        Self { model, padding: padding.map_or([-1., 0.], padding_words), _pad: [0.; 2] }
    }
    fn of(batch: &TextQuadBatch) -> Self {
        let pad = batch.vector.as_ref().and_then(|v| v.uniform_padding).map(|_| batch.quad_padding());
        Self::new(batch.model_matrix, pad)
    }
}

/// Each image op indexes the placed glyph that owns its face, raster scale and effect.
fn vector_emoji_ops(emojis: &[moda_text::vector::VectorEmoji]) -> Vec<TextOp> {
    let mut ops = Vec::with_capacity(emojis.len());
    for (index, e) in emojis.iter().enumerate() {
        let c = e.corners;
        ops.push(TextOp {
            pipeline: TextOpPipeline::Emoji { emoji: index as u32 },
            color: [1.0, 1.0, 1.0, 1.0],
            opacity: e.opacity,
            blur_px: 0.0,
            stroke_px: 0.0,
            #[rustfmt::skip]
            verts: vec![
                c[0], c[1], 0.0, 0.0,
                c[2], c[3], 1.0, 0.0,
                c[4], c[5], 1.0, 1.0,
                c[6], c[7], 0.0, 1.0,
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
        });
    }
    ops
}

fn emoji_program(b: &TextQuadBatch, index: u32) -> Option<(&moda_text::ops::TextProgram, &moda_text::vector::VectorEmoji, moda_text::ops::GlyphPaintContext, moda_text::ops::PathProgram)> {
    let v = b.vector.as_ref()?;
    let text = v.program.as_deref()?;
    let emoji = v.emojis.get(index as usize)?;
    let glyph = *text.glyphs.get(emoji.code_point as usize)?;
    let binding = if emoji.effect.is_some() { text.stroke } else { text.default_fill.or_else(|| text.fills.get(glyph.run as usize).copied().flatten()) }?;
    Some((text, emoji, glyph, binding))
}

type BitmapPaintUniform = [[u32; 4]; 5];

fn bitmap_words(glyph: moda_text::ops::GlyphPaintContext, rect: [f32;4], size: [f32;2],
    binding: moda_text::ops::PathProgram, mode: u32) -> BitmapPaintUniform {
    [glyph.ink.map(f32::to_bits), glyph.indices, rect.map(f32::to_bits),
        [size[0].to_bits(), size[1].to_bits(), glyph.run, binding.inputs],
        [binding.clock, binding.site, mode, 0]]
}

fn fixed_emoji(b: &TextQuadBatch, i: u32) -> Option<(&moda_text::ops::TextProgram,&moda_text::vector::VectorEmoji)> {
    let v = b.vector.as_ref()?;
    let text = v.program.as_deref()?;
    let glyph = v.emojis.get(i as usize)?;
    (glyph.effect.is_none() && !text.fixed_fills.descriptors.is_empty()).then_some((text,glyph))
}

fn emoji_module(b: &TextQuadBatch, emoji: u32) -> String {
    if let Some((text, _)) = fixed_emoji(b,emoji) { return format!("text-emoji-fixed:{}", text.fixed_fills.frames.len()); }
    if let Some((_, _, _, binding)) = emoji_program(b, emoji) {
        return format!("text-emoji/{}", binding.unit);
    }
    let additive = b.vector.as_ref().and_then(|v| v.emojis.get(emoji as usize))
        .and_then(|e| e.effect.as_ref()).is_some_and(|fx| fx.additive);
    if additive {
        "text-emoji-additive".into()
    } else {
        "text-emoji".into()
    }
}

/// Vector lane for one planned text node: try the vector path, and on any
/// per-node fallback (emoji runs, unresolved variants, missing TTFs, uncovered
/// chunks, shaping/outline errors) return `None` so the caller falls back to
/// the secondary lane.
///
/// `render_scale` feeds `analytic_pad_scale`: the minimum local→screen axis
/// scale (`min(model sx, sy) × export scale`). `fall_label` names the fallback
/// path for diagnostics (e.g. `"vector→msdf"` or `"hybrid→degraded"`).
///
/// `placement` (FIX r2, Q-120): the page-global vector lane keeps
/// `VectorParity` (browser vector-text truth); the hybrid arm passes
/// `Canvas2dParity` so middle/bottom-aligned fallback-class nodes sit where
/// the default-config golden's Canvas2D raster sits.
#[allow(clippy::too_many_arguments)]
pub fn try_build_vector_batch(
    store: &moda_text::vector::VectorFontStore,
    host: &TextHost,
    spec: &TextNodeSpec,
    model_matrix: [f32; 16],
    z: f64,
    page_clip: [f32; 4],
    render_scale: f64,
    placement: moda_text::vector::VectorPlacement,
) -> Result<std::result::Result<TextBuildOutcome, String>> {
    let layout = match moda_text::vector::accept_vector_layout(spec, store, &host.catalog, placement, false, Some(host)) {
        Ok(layout) => layout,
        // The caller draws the node through the degraded tier (`vector_or_degraded`) or refuses it with this reason.
        Err(moda_text::vector::VectorDecline { reason, cause, families, .. }) => {
            return Ok(Err(format!("{reason} ({cause}; families {families:?})")))
        }
    };
    build_vector_batch(&layout, store, host, spec, model_matrix, z, page_clip, render_scale)
}

/// One draw of a text node from its accepted layout (`moda_text::vector::VectorLayout`): `spec` gives what the
/// draw adds to the layout (opacity, paint, stroke, effects, KineticText units), the model matrix and
/// `render_scale` its antialiasing pad. The inner error is the vector lane's decline of this draw.
#[allow(clippy::too_many_arguments)]
pub fn build_vector_batch(
    layout: &moda_text::vector::VectorLayout,
    store: &moda_text::vector::VectorFontStore,
    host: &TextHost,
    spec: &TextNodeSpec,
    model_matrix: [f32; 16],
    z: f64,
    page_clip: [f32; 4],
    render_scale: f64,
) -> Result<std::result::Result<TextBuildOutcome, String>> {
    let [min, max] = model_axis_scales(&model_matrix);
    let font = layout.uniform_padding_font(spec);
    let pad_scale = if font.is_some() { f64::INFINITY } else { (min * render_scale).max(1e-6) };
    let mut ops = match layout.draw_ops(spec, store, &host.catalog, pad_scale, max * render_scale, Some(host)) {
        Ok(ops) => ops,
        Err(e) => {
            let families: Vec<String> = Vec::new();
            return Ok(Err(format!("vector-error: {} (vector-error; families {families:?})", e.message())));
        }
    };
    ops.uniform_padding = font.map(|f| (f, render_scale));
    if ops.ops.is_empty() && ops.emojis.is_empty() {
        // "nothing visible, but handled (don't fall back)"
        // (drawRunsAnalytic:582) — consume the node, draw nothing.
        return Ok(Ok(TextBuildOutcome::Empty));
    }
    let emoji_ops = vector_emoji_ops(&ops.emojis);
    Ok(Ok(TextBuildOutcome::Item(std::sync::Arc::new(TextQuadBatch {
        emoji_engine: (!ops.emojis.is_empty()).then(|| host.canvas_engine().clone()),
        node_id: spec.node_id.clone(),
        z,
        model_matrix,
        page_clip_bounds: page_clip,
        ops: emoji_ops,
        degraded: None,
        vector: Some(ops),
        distort: spec.distort,
        content_key: None, paint_geometry_key: None,
    }))))
}

/// A text node's draw: the vector lane (glyph outlines), or, when it declines (complex script, a glyph no
/// fallback face covers), the degraded raster tier with the bundled fallback set.
#[allow(clippy::too_many_arguments)]
pub fn vector_or_degraded(
    store: &moda_text::vector::VectorFontStore,
    host: &TextHost,
    engine: &moda_text::degraded::DegradedEngine,
    spec: &TextNodeSpec,
    model: [f32; 16],
    z: f64,
    clip: [f32; 4],
    render_scale: f64,
) -> Result<TextBuildOutcome> {
    if let Ok(out) = try_build_vector_batch(
        store,
        host,
        spec,
        model,
        z,
        clip,
        render_scale,
        moda_text::vector::VectorPlacement::VectorParity,
    )? {
        return Ok(out);
    }
    build_degraded_batch(engine, spec, model, z, clip, render_scale, None).or_else(|e| {
        Ok(TextBuildOutcome::Degraded {
            reason: format!("vector declined; degraded raster failed: {e}"),
        })
    })
}

/// Build the raster batch for fallback text: quad = texture logical size,
/// alignment offsets against the node box, and node opacity applied once to
/// the raster.
///
/// The raster is as fine as the output ([`moda_text::degraded::output_raster_scale`]): `render_scale` px per
/// canvas unit × the model's MIN axis scale.
pub fn build_degraded_batch(
    engine: &moda_text::degraded::DegradedEngine,
    spec: &TextNodeSpec,
    model_matrix: [f32; 16],
    z: f64,
    page_clip: [f32; 4],
    render_scale: f64,
    working: Option<moda_shaders::working_color::Conversion>,
) -> Result<TextBuildOutcome> {
    // Both native ink and program-painted ink are filtered as associated RGBA16F.
    let conversion = working.unwrap_or(moda_shaders::working_color::Conversion::IDENTITY);
    let raster = engine
        .render_node_at_in(spec, render_scale * model_axis_scales(&model_matrix)[0], Some(conversion))
        .map_err(|e| anyhow!("degraded raster: {e}"))?;
    let (offset_x, offset_y) = moda_text::degraded::raster_quad_offset(spec, &raster);
    let opacity = spec.opacity as f32;
    Ok(TextBuildOutcome::Item(std::sync::Arc::new(TextQuadBatch {
        emoji_engine: None,
        node_id: spec.node_id.clone(),
        z,
        model_matrix,
        page_clip_bounds: page_clip,
        ops: Vec::new(),
        degraded: Some(crate::seams::DegradedQuad {
            raster: Arc::new(raster),
            offset: [offset_x as f32, offset_y as f32],
            opacity,
        }),
        vector: None,
        // The Degraded raster quad stays unwarped (only the
        // vector lane consumes the rows — the accepted fallback gap).
        distort: None,
        content_key: None, paint_geometry_key: None,
    })))
}

// ---------------------------------------------------------------------------
// Plan side — node → TextQuadBatch
// ---------------------------------------------------------------------------

/// Outcome of planning one text item.
pub enum TextBuildOutcome {
    Item(std::sync::Arc<TextQuadBatch>),
    /// Browser renders this node via Canvas2D — fallback class; the page must
    /// report Degraded/unsupported in the manifest, never silently differ.
    Degraded {
        reason: String,
    },
    /// Nothing to draw (no content / fully empty layout).
    Empty,
}

// ---------------------------------------------------------------------------
// GPU side
// ---------------------------------------------------------------------------

pub(crate) const UNIFORM_ALIGN: u64 = 256;

/// Per-Engine text renderer state (pipelines + texture caches).
struct TextLayouts {
    sampler: wgpu::Sampler,
    bgl0: wgpu::BindGroupLayout,
    /// Group 1 of the textured modules (`text-emoji`, the degraded raster): sampler + texture.
    texture_bgl: wgpu::BindGroupLayout,
    bitmap_bgl: wgpu::BindGroupLayout,
    bitmap_publish_bgl: wgpu::BindGroupLayout,
    brush_layouts: std::sync::Mutex<HashMap<usize, wgpu::BindGroupLayout>>,
    layout_textured: wgpu::PipelineLayout,
    layout_solid: wgpu::PipelineLayout,
    // Tessellation and analytic pipelines share the frame, packed operation
    // records and batch placements. Analytic draws add curve storage and
    // gradient draws also bind a dynamically aligned gradient uniform.
    vec_tess_bgl: wgpu::BindGroupLayout,
    vec_analytic_bgl: wgpu::BindGroupLayout,
    vec_gradient_bgl: wgpu::BindGroupLayout,
    layout_vec_tess: wgpu::PipelineLayout,
    layout_vec_analytic: wgpu::PipelineLayout,
    layout_vec_gradient: wgpu::PipelineLayout,
}

type BitmapLinker = Arc<dyn Fn(&[u32]) -> Result<String> + Send + Sync>;

#[derive(Clone, Default)]
pub struct TextPaintSources {
    pub material_image_count: u32,
    pub units: Vec<String>,
    pub bitmap_library: Option<BitmapLinker>,
}

#[derive(Clone)]
struct BitmapProgram {
    image_count: usize,
    units: Vec<u32>,
    library: Arc<str>,
    publish: Option<Vec<wgpu::RenderPipeline>>,
}

pub struct TextDraw {
    programs: RefCell<TextPaintSources>,
    bitmap_programs: RefCell<Vec<Option<BitmapProgram>>>,
    publications: RefCell<bitmap::Publications>,
    program_layout: RefCell<Option<wgpu::BindGroupLayout>>,
    program_inputs: RefCell<Option<wgpu::BindGroup>>,
    layouts: Arc<TextLayouts>,
    /// (module id, sample_count) → pipeline. String keys: the per-shader
    /// `<id>.vector-text-fill` modules are dynamic.
    pipelines: RefCell<Arc<HashMap<(String, u32), TextPipelines>>>,
    /// Shaped run, resolution and optional silhouette effect → texture bind group.
    emoji_bind_groups: RefCell<ByteLruCache<(u64, u32, Option<[u32; 9]>), Arc<wgpu::BindGroup>>>,
    /// Node-local vertices, indices and curves can be shared across placement
    /// edits. The owning engine enables this cache when it retains GPU geometry.
    vec_arena_cache: RefCell<crate::vec_arena_cache::VecArenaCache<Arc<wgpu::Buffer>>>,
    /// The owning engine's immutable frame color format — every text
    /// pipeline's color target (text draws straight into the main-pass frame
    /// attachment). Emoji/raster SOURCE textures stay `Rgba8Unorm` regardless
    /// (sampled, channel-order neutral).
    frame_format: wgpu::TextureFormat,
    /// The owning engine's working colour (`moda_shaders::working_color`): text and decoration colours are
    /// authored sRGB and converted to it where they are drawn, and a text raster's or an emoji's texture is
    /// uploaded in it. `None` is sRGB.
    working: Option<moda_shaders::WorkingColor>,
}

// T9: cache role discriminators folded into the content key so the same bytes
// used as VERTEX vs INDEX vs STORAGE never alias to one entry (different `wgpu`
// usage flags).
const VEC_ROLE_VERTS: u8 = 0;
const VEC_ROLE_INDICES: u8 = 1;
const VEC_ROLE_CURVES: u8 = 2;

#[derive(Clone)]
struct TextPipelines {
    color: wgpu::RenderPipeline,
    coverage: Option<wgpu::RenderPipeline>,
}

impl TextDraw {
    /// `frame_format` is the owning engine's immutable frame color format and `working` its working colour
    /// — see the field docs.
    pub fn new(gpu: &GpuContext, frame_format: wgpu::TextureFormat, working: Option<moda_shaders::WorkingColor>) -> Result<TextDraw> {
        let device = &gpu.device;
        // Group 0 (manifest BGL 295): binding 0 = frame uniform (static),
        // 1-4 = dynamic-offset uniforms (model / color / params / pageClip).
        let uniform_entry = |binding: u32, dynamic: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Text Uniforms BGL (solid/emoji)"),
            entries: &[
                uniform_entry(0, false),
                uniform_entry(1, true),
                uniform_entry(2, true),
                uniform_entry(3, true),
                uniform_entry(4, true),
            ],
        });
        // Group 1 (manifest BGLs 298/302/306): sampler + texture.
        let texture_entries = [
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
        ];
        let texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Text Texture BGL"), entries: &texture_entries,
        });
        let words_entry = wgpu::BindGroupLayoutEntry {
            binding: 2, visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false, min_binding_size: None }, count: None,
        };
        let mut bitmap_entries = texture_entries.to_vec();
        bitmap_entries.push(wgpu::BindGroupLayoutEntry {
            binding: 4, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT, ..words_entry
        });
        let bitmap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Text bitmap coverage"), entries: &bitmap_entries,
        });
        let bitmap_publish_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Text bitmap publication"),
            entries: &[uniform_entry(2, false), wgpu::BindGroupLayoutEntry {
                binding: 5, visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false, min_binding_size: None }, count: None,
            }],
        });
        let layout_textured = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Text Textured Pipeline Layout"),
            bind_group_layouts: &[Some(&bgl0), Some(&texture_bgl)],
            ..Default::default()
        });
        let layout_solid = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Text Solid Pipeline Layout"),
            bind_group_layouts: &[Some(&bgl0)],
            ..Default::default()
        });
        // All vector pipelines read frame projection, the packed operation
        // records, and the shared batch placement. The analytic pipelines also
        // bind glyph curves and, for a gradient, its dynamic uniform.
        let frame_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let curve_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let draw_uniform_entry = wgpu::BindGroupLayoutEntry {
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ..curve_entry(1)
        };
        let placement_entry = wgpu::BindGroupLayoutEntry {
            visibility: wgpu::ShaderStages::VERTEX,
            ..curve_entry(4)
        };
        let vec_tess_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Vector Text Tess BGL"),
            entries: &[frame_entry, draw_uniform_entry, placement_entry],
        });
        let vec_analytic_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Vector Text Analytic BGL"),
            entries: &[frame_entry, draw_uniform_entry, curve_entry(2), placement_entry],
        });
        let vec_gradient_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Vector Text Analytic Gradient BGL"),
            entries: &[
                frame_entry,
                draw_uniform_entry,
                placement_entry,
                curve_entry(2),
                curve_entry(5),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout_vec_tess = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Vector Text Tess Pipeline Layout"),
            bind_group_layouts: &[Some(&vec_tess_bgl)],
            ..Default::default()
        });
        let layout_vec_analytic = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Vector Text Analytic Pipeline Layout"),
            bind_group_layouts: &[Some(&vec_analytic_bgl)],
            ..Default::default()
        });
        let layout_vec_gradient = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Vector Text Gradient Pipeline Layout"),
            bind_group_layouts: &[Some(&vec_gradient_bgl)],
            ..Default::default()
        });
        // The ONE sampler the textured text pipelines share: linear mag/min,
        // clamp-to-edge, no mipmaps.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("text sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let layouts = Arc::new(TextLayouts {
            sampler, bgl0, texture_bgl, bitmap_bgl, bitmap_publish_bgl, brush_layouts: Default::default(), layout_textured, layout_solid, vec_tess_bgl,
            vec_analytic_bgl, vec_gradient_bgl, layout_vec_tess, layout_vec_analytic, layout_vec_gradient,
        });
        Ok(Self::from_layouts(frame_format, working, layouts, Default::default()))
    }

    pub fn replica(&self) -> Self {
        let replica = Self::from_layouts(self.frame_format, self.working, self.layouts.clone(), self.pipelines.borrow().clone());
        replica.bitmap_programs.replace(self.bitmap_programs.borrow().clone());
        replica.programs.replace(self.programs.borrow().clone());
        replica.program_layout.replace(self.program_layout.borrow().clone());
        replica.program_inputs.replace(self.program_inputs.borrow().clone());
        replica
    }

    fn from_layouts(frame_format: wgpu::TextureFormat, working: Option<moda_shaders::WorkingColor>,
        layouts: Arc<TextLayouts>, pipelines: Arc<HashMap<(String, u32), TextPipelines>>) -> Self {
        Self { frame_format, working, layouts, pipelines: RefCell::new(pipelines),
            bitmap_programs: Default::default(), programs: Default::default(), program_layout: Default::default(), program_inputs: Default::default(),
            publications: RefCell::new(ByteLruCache::new(crate::vec_arena_cache::VEC_ARENA_BUDGET_BYTES as u64, moda_text::host::EMOJI_CACHE_MAX_ENTRIES)),
            emoji_bind_groups: RefCell::new(ByteLruCache::new(
                moda_text::host::emoji_cap_bytes(),
                moda_text::host::EMOJI_CACHE_MAX_ENTRIES,
            )),
            vec_arena_cache: RefCell::new(crate::vec_arena_cache::VecArenaCache::new(
                crate::vec_arena_cache::VEC_ARENA_BUDGET_BYTES,
            )),
        }
    }

    /// Enable/disable the content-addressed node-local text arena cache. Driven
    /// by the engine's `set_retained` (OFF by default). Disabling drops cached
    /// buffers and recreates/uploads per `prepare`.
    pub fn set_vec_arena_cache_enabled(&self, on: bool) {
        self.vec_arena_cache.borrow_mut().set_enabled(on);
        if !on { self.publications.borrow_mut().retain(|_| false); }
    }

    /// T9: drop the node-local text arena cache's GPU buffers (keeps it enabled).
    /// Called from `Engine::clear_retained_gpu` so the memory-guard ALARM /
    /// retained-off teardown frees this cache's residency alongside the rest of the
    /// retained GPU state; it repopulates lazily on the next `prepare`.
    pub fn clear_vec_arena_cache(&self) {
        self.vec_arena_cache.borrow_mut().clear();
        self.publications.borrow_mut().retain(|_| false);
    }

    /// T9: get-or-create a content-addressed GPU buffer for a node-local text
    /// arena. Returns `(buffer, uploaded_bytes)` where `uploaded_bytes` is the
    /// data actually written to the GPU this call (0 on a cache hit — the win).
    /// On a miss (or when the cache is disabled) it creates + uploads the buffer;
    /// on a miss with the cache enabled it also inserts it. Byte-exact: a hit
    /// reuses a buffer whose bytes equal this `prepare`'s arena (the content key
    /// + length guarantee it), and every draw offset is recomputed identically
    /// from the same byte-identical batches.
    fn cache_buffer(
        &self,
        gpu: &GpuContext,
        role: u8,
        label: &str,
        data: &[u8],
        usage: wgpu::BufferUsages,
    ) -> (Arc<wgpu::Buffer>, u64) {
        let upload_len = data.len() as u64;
        let mut cache = self.vec_arena_cache.borrow_mut();
        if !cache.is_enabled() {
            return (
                Arc::new(create_filled_buffer(gpu, label, data, usage)),
                upload_len,
            );
        }
        let key = crate::vec_arena_cache::content_key(role, data);
        if let Some(buf) = cache.get(key, data.len()) {
            return (buf, 0);
        }
        let buf = Arc::new(create_filled_buffer(gpu, label, data, usage));
        let bytes = buf.size() as usize;
        cache.put(key, buf.clone(), data.len(), bytes);
        (buf, upload_len)
    }

    pub fn set_programs(&self, sources: Option<TextPaintSources>, layout: &wgpu::BindGroupLayout, inputs: Option<&wgpu::BindGroup>) {
        if let Some(sources) = sources {
            let old = self.programs.replace(sources);
            let new = self.programs.borrow();
            let unchanged = |i: usize| old.units.get(i) == new.units.get(i);
            let mut bitmaps = self.bitmap_programs.borrow_mut();
            for slot in bitmaps.iter_mut() {
                if slot.as_ref().is_some_and(|p| p.units.iter().any(|&i| !unchanged(i as usize))) { *slot = None; }
            }
            Arc::make_mut(&mut *self.pipelines.borrow_mut()).retain(|(name,_),_| {
                text_program_unit(name).is_none_or(|(module, i)| {
                    if module == "text-bitmap" { bitmaps.get(i).is_some_and(Option::is_some) }
                    else { unchanged(i) }
                })
            });
        }
        self.program_layout.replace(Some(layout.clone()));
        self.program_inputs.replace(inputs.cloned());
    }

    fn brush_layout(&self, device: &wgpu::Device, images: usize) -> Result<wgpu::BindGroupLayout> {
        let count = u32::try_from(images)?;
        let limit = device.limits().max_binding_array_elements_per_shader_stage;
        anyhow::ensure!(count <= limit, "glyph paint needs {count} image bindings, device supports {limit}");
        let mut layouts = self.layouts.brush_layouts.lock().unwrap();
        Ok(layouts.entry(images).or_insert_with(|| {
            let mut entries = vec![wgpu::BindGroupLayoutEntry {
                binding: 2, visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false, min_binding_size: None }, count: None,
            }];
            if let Some(count) = std::num::NonZeroU32::new(count) {
                entries.push(wgpu::BindGroupLayoutEntry {
                    binding: 3, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: Some(count),
                });
            }
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Glyph coverage and brush textures"), entries: &entries,
            })
        }).clone())
    }

    fn brush_group(&self, gpu: &GpuContext, words: &wgpu::Buffer, brushes: &moda_text::ops::BitmapBrushes, held: &mut Vec<Arc<wgpu::TextureView>>) -> Result<wgpu::BindGroup> {
        let layout = self.brush_layout(&gpu.device, brushes.frames.len())?;
        let mut entries = vec![wgpu::BindGroupEntry { binding: 2, resource: words.as_entire_binding() }];
        let views = brushes.frames.iter().map(|frame| frame.view(&gpu.device, &gpu.queue)).collect::<Result<Vec<_>>>()?;
        let start = held.len();
        held.extend(views);
        let refs: Vec<_> = held[start..].iter().map(Arc::as_ref).collect();
        if !refs.is_empty() { entries.push(wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureViewArray(&refs) }); }
        Ok(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Glyph coverage and brush textures"), layout: &layout, entries: &entries,
        }))
    }

    fn ensure_pipeline(&self, gpu: &GpuContext, module_id: &str, sample_count: u32) -> Result<()> {
        if self
            .pipelines
            .borrow()
            .contains_key(&(module_id.to_string(), sample_count))
        {
            return Ok(());
        }
        let key = module_id;
        let program = text_program_unit(key);
        let shader_kind = program.map_or(key, |(base, _)| base);
        let composed = shader_kind == "text-bitmap";
        let fixed_count = key.strip_prefix("text-emoji-fixed:").and_then(|s| s.parse::<usize>().ok());
        let fixed = fixed_count.is_some();
        let shader_kind = if fixed { "text-emoji-fixed" } else { shader_kind };
        let associated_raster = composed || shader_kind == "text-raster";
        let module_id = if fixed || associated_raster { "text-emoji" } else { shader_kind };
        // Retain the native blend precision on normalized canvases. Other targets
        // accept an associated source directly. Both use one-minus-source-alpha below.
        let native_blend = self.working.is_none() && gpu.device.features().contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        let factored = native_blend && !composed && (program.is_some() || fixed);
        let dynamic_layout;
        let layout = if fixed {
            // Five text uniforms, intrinsic glyph texture and fixed brush words.
            crate::device::PaintFragment { textures: 1, buffers: 6 }
                .check(&gpu.device, u32::try_from(fixed_count.unwrap())?, "fixed glyph paint")?;
            dynamic_layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Fixed intrinsic glyph paint"),
                bind_group_layouts: &[Some(&self.layouts.bgl0), Some(&self.layouts.texture_bgl), Some(&self.brush_layout(&gpu.device, fixed_count.unwrap())?)],
                ..Default::default()
            });
            &dynamic_layout
        } else if program.is_some() {
            let bgl = if module_id == "vector-text-tess" { &self.layouts.vec_tess_bgl } else { &self.layouts.vec_analytic_bgl };
            let material = !composed || !self.bitmap_programs.borrow()[program.unwrap().1].as_ref().unwrap().units.is_empty();
            let inputs = self.program_layout.borrow();
            if material {
                let fragment = if module_id == "text-emoji" {
                    // Five uniforms, three material buffers, optional bitmap coverage.
                    crate::device::PaintFragment { textures: 1, buffers: 8 + u32::from(composed) }
                } else {
                    // Frame and draw records, optional analytic curves, three material buffers.
                    crate::device::PaintFragment { textures: 0, buffers: 5 + u32::from(module_id != "vector-text-tess") }
                };
                fragment.check(&gpu.device, self.programs.borrow().material_image_count, "glyph material paint")?;
            }
            dynamic_layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Canvas glyph paint layout"),
                bind_group_layouts: &if module_id == "text-emoji" {
                    vec![Some(&self.layouts.bgl0), Some(if composed { &self.layouts.bitmap_bgl } else { &self.layouts.texture_bgl }), inputs.as_ref().filter(|_| material)]
                } else { vec![Some(bgl), inputs.as_ref()] }, ..Default::default()
            });
            &dynamic_layout
        } else { match module_id {
            "text-emoji" | "text-emoji-additive" => &self.layouts.layout_textured,
            "text-decoration" => &self.layouts.layout_solid,
            // Vector text engine modules.
            "vector-text-tess" => &self.layouts.layout_vec_tess,
            // The additive (glow) variant shares the analytic BGL; only the
            // blend state differs (from its manifest descriptor).
            "vector-text-analytic" | "vector-text-analytic-additive" => &self.layouts.layout_vec_analytic,
            "vector-text-analytic-gradient" => &self.layouts.layout_vec_gradient,
            other => bail!("unknown text module '{other}'"),
        } };
        let manifest = moda_shaders::manifest();
        let meta = manifest
            .modules
            .get(module_id)
            .ok_or_else(|| anyhow!("module '{module_id}' missing from manifest"))?;
        let desc = meta
            .pipelines
            .first()
            .ok_or_else(|| anyhow!("module '{module_id}' has no pipeline descriptor"))?;
        let source: std::borrow::Cow<'static, str> = moda_shaders::module_source(module_id)
            .ok_or_else(|| anyhow!("no extracted WGSL module '{module_id}'"))?
            .source
            .into();
        let source = if let Some((_, unit)) = program {
            let bitmaps = self.bitmap_programs.borrow();
            let programs = self.programs.borrow();
            let library = if composed {
                bitmaps.get(unit).and_then(Option::as_ref).map(|p| p.library.as_ref())
            } else { programs.units.get(unit).map(String::as_str) }.context("missing glyph paint program")?;
            text_program_shader(&source, library, shader_kind, factored, if composed { bitmaps[unit].as_ref().unwrap().image_count } else { 0 }).into()
        } else if fixed { text_program_shader(&source, "", shader_kind, factored, fixed_count.unwrap()).into() }
        else { source };
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(module_id),
                source: wgpu::ShaderSource::Wgsl(moda_shaders::working_color::specialize(self.working.as_ref(), source)),
            });

        // Vertex layout from the manifest descriptor (one buffer,
        // arrayStride 16, two float32x2 attributes).
        let empty: Vec<moda_shaders::VertexBufferDesc> = Vec::new();
        let buffer_descs = desc
            .vertex
            .as_ref()
            .and_then(|v| v.buffers.as_ref())
            .unwrap_or(&empty);
        let mut attr_storage: Vec<Vec<wgpu::VertexAttribute>> = buffer_descs
            .iter()
            .map(|b| {
                b.attributes
                    .iter()
                    .map(|a| wgpu::VertexAttribute {
                        format: match a.format.as_str() {
                            "float32" => wgpu::VertexFormat::Float32,
                            "float32x2" => wgpu::VertexFormat::Float32x2,
                            "float32x4" => wgpu::VertexFormat::Float32x4,
                            // vector-text analytic instance curve range
                            "uint32x2" => wgpu::VertexFormat::Uint32x2,
                            other => panic!("unmapped text vertex format '{other}'"),
                        },
                        offset: a.offset,
                        shader_location: a.shader_location,
                    })
                    .collect()
            })
            .collect();
        let paint_record = program.is_some() && module_id == "vector-text-analytic";
        if paint_record {
            for (offset, format, shader_location) in [
                (68, wgpu::VertexFormat::Float32x4, 9), (84, wgpu::VertexFormat::Uint32x4, 10),
                (100, wgpu::VertexFormat::Uint32, 11),
            ] {
                attr_storage[0].push(wgpu::VertexAttribute { format, offset, shader_location });
            }
        }
        let buffers: Vec<wgpu::VertexBufferLayout> = buffer_descs
            .iter()
            .zip(attr_storage.iter())
            .map(|(b, attrs)| wgpu::VertexBufferLayout {
                array_stride: if paint_record { 104 } else { b.array_stride },
                // stepMode from the manifest descriptor (the vector-text
                // analytic instance buffer is "instance"; absent = vertex).
                step_mode: match b.step_mode.as_deref() {
                    Some("instance") => wgpu::VertexStepMode::Instance,
                    _ => wgpu::VertexStepMode::Vertex,
                },
                attributes: attrs,
            })
            .collect();

        let fragment = desc
            .fragment
            .as_ref()
            .ok_or_else(|| anyhow!("text pipeline lacks fragment state"))?;
        // Glyph fragments supply associated working colour to the blend unit.
        let targets: Vec<Option<wgpu::ColorTargetState>> = fragment
            .targets
            .iter()
            .map(|t| {
                t.as_ref().map(|t| wgpu::ColorTargetState {
                    // Text draws into the main-pass frame attachment,
                    // whose format is per-engine (the manifest's recorded
                    // rgba8unorm/bgra8unorm both name this same attachment).
                    format: self.frame_format,
                    blend: t.blend.as_ref().map(|b| wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: if factored { wgpu::BlendFactor::Src1 }
                                else if native_blend && !associated_raster && !fixed { text_blend_factor(&b.color.src_factor) }
                                else { wgpu::BlendFactor::One },
                            dst_factor: text_blend_factor(&b.color.dst_factor),
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: text_blend_factor(&b.alpha.src_factor),
                            dst_factor: text_blend_factor(&b.alpha.dst_factor),
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })
            })
            .collect();
        let depth_stencil = desc
            .depth_stencil
            .as_ref()
            .map(|d| wgpu::DepthStencilState {
                format: crate::depth::FORMAT,
                depth_write_enabled: Some(d.depth_write_enabled),
                depth_compare: Some(match d.depth_compare.as_str() {
                    "less" => wgpu::CompareFunction::Less,
                    "less-equal" => wgpu::CompareFunction::LessEqual,
                    "always" => wgpu::CompareFunction::Always,
                    other => panic!("unmapped text depth compare '{other}'"),
                }),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            });

        // M5b (docs/productionization.md): env-gated pipeline-compile stats.
        if std::env::var_os("MODA_PIPELINE_STATS").is_some() {
            let _ = writeln!(std::io::stderr(), "moda-pipeline-stat: {module_id} desc=text msaa={sample_count} blend=-");
        }
        let make_pipeline = |check: bool| {
            let bitmap_check = check && composed;
            let mut targets = targets.clone();
            let mut depth_stencil = depth_stencil.clone();
            if check {
                for target in targets.iter_mut().flatten() { target.write_mask = wgpu::ColorWrites::empty(); target.blend = None; }
                if let Some(depth) = &mut depth_stencil {
                    depth.depth_compare = Some(wgpu::CompareFunction::Always);
                    depth.depth_write_enabled = Some(false);
                }
            }
            crate::device::create_render_pipeline(&gpu.device, &wgpu::RenderPipelineDescriptor {
                label: Some(&format!("{module_id} s{sample_count}")),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(if bitmap_check { "vsCheckBitmap" } else {
                        desc.vertex
                            .as_ref()
                            .map(|v| v.entry_point.as_str())
                            .unwrap_or("vs")
                    }),
                    compilation_options: Default::default(),
                    buffers: if bitmap_check { &[] } else { &buffers },
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(if check { "checkCoverage" } else if associated_raster { "fsRaster" } else if program.is_some() || fixed { "fsPaint" } else { &fragment.entry_point }),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: if !native_blend && program.is_none() && !fixed && !associated_raster {
                            &[("associateTextSource",1.)]
                        } else { &[] },
                        ..Default::default()
                    },
                    targets: &targets,
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil,
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    ..Default::default()
                },
                multiview_mask: None,
                cache: None,
            })
        };
        let has_material = program.is_some_and(|(_, unit)| !composed ||
            !self.bitmap_programs.borrow()[unit].as_ref().unwrap().units.is_empty());
        let pipelines = TextPipelines { color: make_pipeline(false), coverage: has_material.then(|| make_pipeline(true)) };
        Arc::make_mut(&mut self.pipelines.borrow_mut()).insert((key.to_string(), sample_count), pipelines);
        Ok(())
    }

    fn vector_emoji_bind_group(&self, gpu: &GpuContext, batch: &TextQuadBatch, index: u32) -> Result<Arc<wgpu::BindGroup>> {
        let emoji = batch.vector.as_ref().and_then(|v| v.emojis.get(index as usize))
            .ok_or_else(|| anyhow!("emoji index {index} out of range"))?;
        let run = emoji.shaped.as_ref().ok_or_else(|| anyhow!("unresolved colour emoji {:?}", emoji.cluster))?;
        let engine = batch.emoji_engine.as_ref().ok_or_else(|| anyhow!("missing colour font engine"))?;
        let key = (run.id, emoji.ppem, emoji.effect.as_ref().map(|fx| fx.key()));
        if let Some(hit) = self.emoji_bind_groups.borrow_mut().get(&key) { return Ok(hit); }
        let img = emoji.image(engine).ok_or_else(|| anyhow!("cannot rasterize colour emoji {:?}", emoji.cluster))?;
        let bytes = img.width as u64 * img.height as u64 * if self.working.is_some() { 8 } else { 4 };
        let view = self.create_texture_view(gpu, &img.rgba, img.width, img.height, "emoji");
        let made = Arc::new(self.texture_group(gpu, &view, None, "emoji"));
        self.emoji_bind_groups.borrow_mut().insert(key, made.clone(), bytes);
        Ok(made)
    }

    /// The texture of a text raster or an emoji cell (straight-alpha sRGB bytes, one level) and its bind
    /// group. In an engine that blends in another encoding (`working`) the texture is half floats in that
    /// encoding, each texel's colour converted here and its alpha kept straight, as the text shaders take
    /// it: the sampler then filters colour in the encoding the engine blends in.
    fn create_texture_view(
        &self,
        gpu: &GpuContext,
        rgba: &[u8],
        width: u32,
        height: u32,
        label: &str,
    ) -> wgpu::TextureView {
        let converted: Option<Vec<u8>> = self.working.map(|working| {
            let mut texels = Vec::with_capacity(rgba.len() * 2);
            for texel in rgba.chunks_exact(4) {
                let colour = working.from_srgb.apply([texel[0], texel[1], texel[2]].map(|c| f32::from(c) / 255.0));
                for value in [colour[0], colour[1], colour[2], f32::from(texel[3]) / 255.0] {
                    texels.extend_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
                }
            }
            texels
        });
        let (texels, texel_bytes, format) = match &converted {
            Some(texels) => (texels.as_slice(), 8, wgpu::TextureFormat::Rgba16Float),
            // rgba8unorm, never -srgb (render-semantics §7).
            None => (rgba, 4, wgpu::TextureFormat::Rgba8Unorm),
        };
        self.upload_text_texture(gpu, texels, width, height, label, format, texel_bytes)
    }

    fn upload_text_texture(&self, gpu: &GpuContext, texels: &[u8], width: u32, height: u32,
        label: &str, format: wgpu::TextureFormat, texel_bytes: u32) -> wgpu::TextureView {
        let device = &gpu.device;
        let tex = gpu.admission.texture(device, &wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.admission.charge(0, texels.len() as u64);
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            texels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * texel_bytes),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        tex.create_view(&wgpu::TextureViewDescriptor::default())
    }

    fn texture_group(&self, gpu: &GpuContext, view: &wgpu::TextureView, publication: Option<&wgpu::Buffer>, label: &str) -> wgpu::BindGroup {
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.layouts.sampler) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(view) },
        ];
        if let Some(buffer) = publication {
            entries.push(wgpu::BindGroupEntry { binding: 4, resource: buffer.as_entire_binding() });
        }
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: if publication.is_some() { &self.layouts.bitmap_bgl } else { &self.layouts.texture_bgl },
            entries: &entries,
        })
    }

    /// Build all GPU resources for the plan's text batches (call BEFORE the
    /// render pass; only immutable borrows happen at draw time).
    pub fn prepare(
        &self,
        gpu: &GpuContext,
        frame_uniform: &wgpu::Buffer,
        batches: &[&TextQuadBatch],
        sample_count: u32,
        picture_scale: [f32; 2],
    ) -> Result<PreparedText> {
        let vec_gradient_uniform_size = std::mem::size_of::<[u32; 16]>();
        debug_assert_eq!(
            vec_gradient_uniform_size,
            moda_shaders::manifest().vector_text.text_gradient_uniform_bytes as usize,
        );
        if batches.is_empty() {
            return Ok(PreparedText::default());
        }
        // T9: advance the arena cache's LRU clock once per `prepare` (its render
        // sweep) so entries untouched by recent prepares age out under budget.
        self.vec_arena_cache.borrow_mut().begin_frame();

        // Pipelines used by the plan.
        let mut want: Vec<String> = Vec::new();
        for b in batches {
            for op in &b.ops {
                let m: String = match op.pipeline {
                    TextOpPipeline::Solid => "text-decoration".into(),
                    TextOpPipeline::Emoji { emoji } => emoji_module(b, emoji).into(),
                };
                if !want.contains(&m) {
                    want.push(m);
                }
            }
            // M4d: Degraded raster quads draw via the text-emoji image
            // module (sampled texture, color uniform ignored).
            if let Some(quad) = &b.degraded {
                let module = self.bitmap_draw_module(&quad.raster)?;
                if !want.contains(&module) { want.push(module); }
            }
            // Track C: vector-engine modules used by this batch.
            if let Some(v) = &b.vector {
                for op in &v.ops {
                    let m = vector_module(v, op);
                    if !want.contains(&m) {
                        want.push(m);
                    }
                }
            }
        }
        for m in &want {
            self.ensure_pipeline(gpu, m, sample_count)?;
        }

        // Uniform arena (256-aligned slots) + vertex/index arenas.
        let mut uniforms: Vec<UniformSlot> = Vec::new();
        let mut verts: Vec<u8> = Vec::new();
        let mut indices: Vec<u8> = Vec::new();
        let alloc = |data: &[u8], uniforms: &mut Vec<UniformSlot>| -> u32 {
            let off = (uniforms.len() as u64 * UNIFORM_ALIGN) as u32;
            for chunk in data.chunks(UNIFORM_ALIGN as usize) {
                let mut slot = [0; UNIFORM_ALIGN as usize];
                slot[..chunk.len()].copy_from_slice(chunk);
                uniforms.push(slot);
            }
            off
        };

        let mut prepared_batches: Vec<PreparedBatch> = Vec::new();
        let mut padding = Vec::new();
        let mut brush_views = Vec::new();
        let mut textures: Vec<Arc<wgpu::BindGroup>> = Vec::new();
        // Track C: vector-engine resources. Curve buffers are created
        // immediately (no arena dependency); group-0 bind groups are
        // recorded as (flavor, curve buffer index) and created once the
        // operation and placement buffers exist.
        // T9: curve buffers are `Arc` so a cache hit shares the handle (an Arc
        // pointer-bump, no re-upload) and `PreparedText` still keeps them alive.
        let mut curve_bufs: Vec<Arc<wgpu::Buffer>> = Vec::new();
        // T9: bytes actually uploaded for per-node curve storage this `prepare`
        // (0 for each cache hit) — folded into `uploaded_bytes`/`pf_text_bytes`.
        let mut curve_uploaded_bytes: u64 = 0;
        let mut pending_vec_groups: Vec<(usize, Option<usize>)> = Vec::new();
        // Every draw in the chunk uses the same operation and placement buffers.
        // The layout and the curve buffer identify its bind group.
        let mut group_indices = HashMap::new();
        let mut operations = Vec::new();
        let mut gradient_stops = Vec::new();
        // Size the vertex arena for the vector ops up front (their triangles and per-glyph
        // analytic instances are nearly all of it): grown by doubling, a frame with every
        // text node of a large document in view held up to three times its final size at
        // once (the old and new blocks of each realloc) — one of the biggest transients of
        // opening one.
        verts.reserve_exact(
            batches
                .iter()
                .filter_map(|b| b.vector.as_ref())
                .flat_map(|v| v.ops.iter())
                .map(|op| op.tris.len() * 4 + op.records.len() * std::mem::size_of::<moda_text::vector::ops::VectorAnalyticRecord>())
                .sum(),
        );
        let mut fixed_groups = HashMap::new();
        let mut bitmap_encoder = None;
        let mut bitmap_bindings = Vec::new();
        let mut publications = Vec::new();
        for b in batches {
            // Quad draws bind separate dynamic ranges for the model and clip.
            let mut quad_uniforms = None;
            let mut quad_offsets = |uniforms: &mut Vec<UniformSlot>, color, params| {
                let (model, clip) = *quad_uniforms.get_or_insert_with(|| (
                    alloc(bytemuck::cast_slice(&b.model_matrix), uniforms),
                    alloc(bytemuck::cast_slice(&b.page_clip_bounds), uniforms),
                ));
                vec![model, color, params, clip]
            };
            let depth = crate::depth::linear_depth(b.z) as f32;

            let mut draws: Vec<PreparedDraw> = Vec::new();

            // One textured quad per Degraded-tier batch (2x raster minifies
            // through the linear sampler).
            if let Some(dq) = &b.degraded {
                let r = &dq.raster;
                let step = [r.logical_w as f32 / r.width as f32, r.logical_h as f32 / r.height as f32];
                let local_rect = |px: [f32; 4]| std::array::from_fn(|i| dq.offset[i%2] + px[i] * step[i%2]);
                let mut push = |tex: usize, rect: [f32; 4], uv: [f32; 4], module: String, words: &[u8]| {
                    let [x0,y0,x1,y1] = rect;
                    let [u0,v0,u1,v1] = uv;
                    let quad: [f32;16] = [x0,y0,u0,v0, x1,y0,u1,v0, x1,y1,u1,v1, x0,y1,u0,v1];
                    let color = alloc(words, &mut uniforms);
                    let params = alloc(bytemuck::cast_slice(&[depth,dq.opacity,0.,0.]), &mut uniforms);
                    let v_off = verts.len() as u64;
                    let i_off = indices.len() as u64;
                    verts.extend_from_slice(bytemuck::cast_slice(&quad));
                    indices.extend_from_slice(bytemuck::cast_slice(&[0u32,1,2,0,2,3]));
                    draws.push(PreparedDraw { module, offsets: quad_offsets(&mut uniforms, color, params),
                        tex: Some(tex), fixed: None, v_off, v_len: 64, i_off, i_len: 24, index_count: 6 });
                };
                let rect = [dq.offset[0], dq.offset[1], dq.offset[0]+r.logical_w as f32, dq.offset[1]+r.logical_h as f32];
                let uv = [0.,0.,1.,1.];
                let module = self.bitmap_draw_module(r)?;
                let mut words = BitmapPaintUniform::default();
                let composed = r.paint.as_ref().filter(|_| module.starts_with("text-bitmap/"));
                if let Some(paint) = composed {
                    if let Some(binding) = paint.bindings.first() { words[4] = [binding.clock, binding.site, 0, 0]; }
                    words[2] = rect.map(f32::to_bits);
                    words[3][..2].copy_from_slice(&paint.size.map(f32::to_bits));
                }
                let group = if let Some(paint) = composed {
                    // Columns of the source-texel -> picture matrix. Store its
                    // inverse columns for native dpdx/dpdy in picture units.
                    let m = &b.model_matrix;
                    let [sx,sy] = picture_scale;
                    let (a,b,c,d) = (m[0]*sx*step[0],m[1]*sy*step[0],m[4]*sx*step[1],m[5]*sy*step[1]);
                    let det = a*d-b*c;
                    let jacobian = if paint.spatial && det != 0. { [d/det,-b/det,-c/det,a/det] } else { [0.;4] };
                    words[0] = jacobian.map(f32::to_bits);
                    words[4][2] = if paint.spatial { 2 } else { 3 };
                    bitmap_bindings.extend_from_slice(&paint.bindings);
                    let key = (Arc::as_ptr(r) as usize,words[2],words[0]);
                    if let Some(group) = self.published_bitmap(key) { group } else {
                        anyhow::ensure!(paint.coverage_word_count(r.width, r.height) as u64 * 4 <= u64::from(gpu.device.limits().max_storage_buffer_binding_size), "bitmap text coverage exceeds device storage binding");
                        let coverage = create_filled_buffer(gpu, "Text bitmap spans", bytemuck::cast_slice(&paint.coverage_words(r.width, r.height, local_rect)), wgpu::BufferUsages::STORAGE);
                        let encoder = bitmap_encoder.get_or_insert_with(|| gpu.device.create_command_encoder(
                            &wgpu::CommandEncoderDescriptor { label: Some("Native text bitmaps") }));
                        let (image,palette) = self.publish_bitmap(gpu,encoder,&module,&coverage,&paint.fixed_fills,&mut brush_views,&words,r.width,r.height,
                            if paint.spatial { 1 } else { paint.palette_words() })?;
                        let group = Arc::new(self.texture_group(gpu,&image,Some(&palette),"Painted native text bitmap"));
                        let bytes = palette.size() + u64::from(r.width)*u64::from(r.height)*8;
                        if self.vec_arena_cache.borrow().is_enabled() { publications.push((r,key,group.clone(),bytes)); }
                        group
                    }
                } else {
                    let view = if r.working_half {
                        self.upload_text_texture(gpu, &r.rgba, r.width, r.height, "degraded text raster", wgpu::TextureFormat::Rgba16Float, 8)
                    } else {
                        self.create_texture_view(gpu, &r.rgba, r.width, r.height, "degraded text raster")
                    };
                    Arc::new(self.texture_group(gpu,&view,None,"degraded text raster"))
                };
                let tex = textures.len();
                textures.push(group);
                push(tex, rect, uv, module, bytemuck::cast_slice(&words));
            }

            for op in &b.ops {
                // Texture bind group (emoji).
                let tex: Option<usize> = match op.pipeline {
                    TextOpPipeline::Emoji { emoji } => {
                        let bg = self.vector_emoji_bind_group(gpu, b, emoji)
                            .map_err(|e| e.context(format!("text node {}", b.node_id)))?;
                        textures.push(bg);
                        Some(textures.len() - 1)
                    }
                    TextOpPipeline::Solid => None,
                };
                let fixed = match op.pipeline {
                    TextOpPipeline::Emoji { emoji } => fixed_emoji(b,emoji),
                    _ => None,
                };
                let fixed_group = if let Some((text, _)) = fixed {
                    let key = Arc::as_ptr(&text.fixed_fills);
                    if let Some(&slot) = fixed_groups.get(&key) { Some(slot) } else {
                        let data = &text.fixed_fills.descriptors[0];
                        let brush = create_filled_buffer(gpu,"Intrinsic glyph brush",bytemuck::cast_slice(data),wgpu::BufferUsages::STORAGE);
                        textures.push(Arc::new(self.brush_group(gpu, &brush, &text.fixed_fills, &mut brush_views)?));
                        let slot = textures.len()-1;
                        fixed_groups.insert(key, slot);
                        Some(slot)
                    }
                } else { None };
                let color_off = match op.pipeline {
                    _ if fixed.is_some() => {
                        let (text,glyph) = fixed.unwrap();
                        let mut words = BitmapPaintUniform::default();
                        words[2] = glyph.local_rect.map(f32::to_bits);
                        words[3][..2].copy_from_slice(&text.size.map(f32::to_bits));
                        alloc(bytemuck::cast_slice(&words), &mut uniforms)
                    }
                    TextOpPipeline::Emoji { emoji } if emoji_program(b, emoji).is_some() => {
                        let (text, e, glyph, binding) = emoji_program(b, emoji).unwrap();
                        let words = bitmap_words(glyph, e.local_rect, text.size, binding,
                            u32::from(e.effect.is_some()));
                        alloc(bytemuck::cast_slice(&words), &mut uniforms)
                    }
                    _ => alloc(bytemuck::cast_slice(&op.color), &mut uniforms),
                };
                let params: [f32; 4] = [depth, op.opacity, op.blur_px, op.stroke_px];
                let params_off = alloc(bytemuck::cast_slice(&params), &mut uniforms);

                let v_off = verts.len() as u64;
                verts.extend_from_slice(bytemuck::cast_slice(&op.verts));
                let i_off = indices.len() as u64;
                indices.extend_from_slice(bytemuck::cast_slice(&op.indices));

                let offsets: Vec<u32> = quad_offsets(&mut uniforms, color_off, params_off);
                let module: String = match op.pipeline {
                    TextOpPipeline::Solid => "text-decoration".into(),
                    TextOpPipeline::Emoji { emoji } => emoji_module(b, emoji).into(),
                };
                draws.push(PreparedDraw {
                    module,
                    fixed: fixed_group,
                    offsets,
                    tex,
                    v_off,
                    v_len: (op.verts.len() * 4) as u64,
                    i_off,
                    i_len: (op.indices.len() * 4) as u64,
                    index_count: op.indices.len() as u32,
                });
            }
            // ── Track C: vector-engine draws (drawRunsAnalytic op stream) ──
            let mut vector_draws: Vec<PreparedVectorDraw> = Vec::new();
            if let Some(v) = &b.vector {
                let depth = crate::depth::linear_depth(b.z) as f32;
                // Per-node curve buffer (the GlyphCurveStore upload).
                let curve_buffer = if v.curve_points.is_empty() {
                    None
                } else {
                    // T9: content-addressed — a transform-only drag reuses the
                    // already-uploaded curve buffer (skips the per-node upload).
                    let (buf, up) = self.cache_buffer(
                        gpu,
                        VEC_ROLE_CURVES,
                        // Static label — a `format!` here would allocate per node
                        // every prepare, including on cache hits where the GPU
                        // buffer (and its label) is never created.
                        "vector text curves",
                        bytemuck::cast_slice(&v.curve_points[..]),
                        wgpu::BufferUsages::STORAGE,
                    );
                    curve_uploaded_bytes += up;
                    Some(buf)
                };
                let mut gradient_uniform = |g: &moda_text::ops::TextGradientUniforms| {
                    let mut words = [0; 16];
                    words[..4].copy_from_slice(&g.text_bounds.map(f32::to_bits));
                    words[4..8].copy_from_slice(&g.params.map(f32::to_bits));
                    words[8..12].copy_from_slice(&g.config.map(f32::to_bits));
                    words[12..14].copy_from_slice(&moda_text::ops::append_gradient_stops(&mut gradient_stops, &g.stops));
                    words
                };
                let vec_grad_off = v.gradient.as_ref()
                    .map(|g| alloc(bytemuck::cast_slice(&gradient_uniform(g)), &mut uniforms));
                let mut group_for = |flavor: usize| -> usize {
                    let curve = if flavor == VEC_FLAVOR_TESS { None } else { curve_buffer.as_ref() };
                    *group_indices.entry((flavor, curve.map(Arc::as_ptr))).or_insert_with(|| {
                        let curve_idx = curve.map(|buffer| {
                            curve_bufs.push(buffer.clone());
                            curve_bufs.len() - 1
                        });
                        let index = pending_vec_groups.len();
                        pending_vec_groups.push((flavor, curve_idx));
                        index
                    })
                };

                for op in &v.ops {
                    let operation = operations.len() as u32;

                    use moda_text::vector::VectorOpPipeline as VP;
                    match op.pipeline {
                        VP::Tess => {
                            if op.tris.len() < 6 {
                                continue;
                            }
                            let v_off = verts.len() as u64;
                            verts.extend_from_slice(bytemuck::cast_slice(&op.tris));
                            vector_draws.push(PreparedVectorDraw {
                                module: vector_module(v, op),
                                kind: VectorDrawKind::Tess {
                                    vertex_count: (op.tris.len() / 2) as u32,
                                },
                                group: Some(group_for(VEC_FLAVOR_TESS)),
                                operation, gradient_offset: None,
                                v_off,
                                v_len: (op.tris.len() * 4) as u64,
                            });
                        }

                        VP::Analytic | VP::AnalyticGradient => {
                            if op.records.is_empty() {
                                continue;
                            }
                            if curve_buffer.is_none() {
                                bail!("vector analytic op without curve points ({})", b.node_id);
                            };
                            // Instance attribute order matches the analytic layouts in the shader manifest.
                            let v_off = verts.len() as u64;
                            for r in op.records.iter() {
                                verts.extend_from_slice(&r.pen_x.to_le_bytes());
                                verts.extend_from_slice(&r.baseline_y.to_le_bytes());
                                verts.extend_from_slice(&r.font_size_px.to_le_bytes());
                                for c in r.em_box {
                                    verts.extend_from_slice(&c.to_le_bytes());
                                }
                                verts.extend_from_slice(&r.first_curve.to_le_bytes());
                                verts.extend_from_slice(&r.curve_count.to_le_bytes());
                                for c in r.glyph_lin {
                                    verts.extend_from_slice(&c.to_le_bytes());
                                }
                                for c in r.glyph_off {
                                    verts.extend_from_slice(&c.to_le_bytes());
                                }
                                verts.extend_from_slice(&r.glyph_opacity.to_le_bytes());
                                verts.extend_from_slice(&r.local_aa_px.to_le_bytes());
                                if let Some(text) = v.program.as_ref().filter(|p| program_for(p, op).is_some()) {
                                    let glyph = text.glyphs.get(r.code_point as usize).copied().unwrap_or_default();
                                    verts.extend_from_slice(bytemuck::cast_slice(&glyph.ink));
                                    verts.extend_from_slice(bytemuck::cast_slice(&glyph.indices));
                                    verts.extend_from_slice(&glyph.run.to_le_bytes());
                                }
                            }
                            let v_len = verts.len() as u64 - v_off;
                            let kind = VectorDrawKind::Analytic {
                                instance_count: op.records.len() as u32,
                            };
                            match op.pipeline {
                                // Glow passes use the additive blend variant of
                                // the same analytic module; identical BGL, so
                                // the group-0 layout is shared.
                                VP::Analytic => vector_draws.push(PreparedVectorDraw {
                                    module: vector_module(v, op),
                                    kind,
                                    group: Some(group_for(VEC_FLAVOR_ANALYTIC)),
                                    operation, gradient_offset: None,
                                    v_off,
                                    v_len,
                                }),
                                VP::AnalyticGradient => {
                                    // A text range's own gradient (`--nf-text-fill`), else the node's.
                                    let op_grad_off = op.gradient.as_ref().map(|g| {
                                        alloc(bytemuck::cast_slice(&gradient_uniform(g)), &mut uniforms)
                                    });
                                    let g = op_grad_off.or(vec_grad_off).ok_or_else(|| {
                                        anyhow!(
                                            "vector gradient op without gradient uniforms ({})",
                                            b.node_id
                                        )
                                    })?;
                                    vector_draws.push(PreparedVectorDraw {
                                        module: "vector-text-analytic-gradient".into(),
                                        kind,
                                        group: Some(group_for(VEC_FLAVOR_GRADIENT)),
                                        operation, gradient_offset: Some(g),
                                        v_off,
                                        v_len,
                                    });
                                }
                                VP::Tess => unreachable!(),
                            }
                        }
                    }
                    operations.push(vector_uniform(b, op, depth, prepared_batches.len() as u32));
                }
            }
            let params = b.vector.as_ref().and_then(|v| v.uniform_padding);
            if padding.last().and_then(|&(_, previous)| previous) != params {
                padding.push((prepared_batches.len(), params));
            }
            prepared_batches.push(PreparedBatch {
                geometry: uniform_geometry(b), draws,
                vector_draws,
            });
        }

        bitmap_bindings.sort_unstable_by_key(|b| (b.unit,b.inputs,b.clock,b.site,b.stroke_uv));
        bitmap_bindings.dedup();
        if let Some(encoder) = bitmap_encoder {
            gpu.queue.submit([encoder.finish()]);
            for (r,key,group,bytes) in publications { self.keep_bitmap(r,key,group,bytes); }
        }
        if uniforms.is_empty() && operations.is_empty() {
            return Ok(PreparedText { bitmap_bindings, batches: prepared_batches, padding, ..Default::default() });
        }
        let device = &gpu.device;
        let mk = |label: &str, data: &[u8], usage: wgpu::BufferUsages| -> wgpu::Buffer {
            create_filled_buffer(gpu, label, data, usage)
        };
        // Quad and gradient bindings require aligned dynamic uniform offsets.
        // Vector draws index dense operation records and independently writable
        // batch placements. Their node-local geometry can stay in the arena cache.
        let uniform_buf = (!uniforms.is_empty()).then(|| mk("text uniforms",
            bytemuck::cast_slice(&uniforms), wgpu::BufferUsages::UNIFORM));
        let operation_buf = (!operations.is_empty()).then(|| mk("vector text operations",
            bytemuck::cast_slice(&operations), wgpu::BufferUsages::STORAGE));
        let (vbuf, verts_uploaded) = self.cache_buffer(
            gpu,
            VEC_ROLE_VERTS,
            "text vertices",
            &verts,
            wgpu::BufferUsages::VERTEX,
        );
        let (ibuf, indices_uploaded) = self.cache_buffer(
            gpu,
            VEC_ROLE_INDICES,
            "text indices",
            &indices,
            wgpu::BufferUsages::INDEX,
        );

        let placements: Vec<_> = if pending_vec_groups.is_empty() { Vec::new() }
            else { batches.iter().map(|b| VectorPlacement::of(b)).collect() };
        let placement_buf = (!placements.is_empty()).then(|| mk("vector text placements",
            bytemuck::cast_slice(&placements), wgpu::BufferUsages::STORAGE));
        anyhow::ensure!(std::mem::size_of_val(gradient_stops.as_slice()) as u64
            <= u64::from(device.limits().max_storage_buffer_binding_size),
            "text gradient stops exceed the device storage binding size");
        let gradient_stop_buf = pending_vec_groups.iter().any(|&(flavor, _)| flavor == VEC_FLAVOR_GRADIENT)
            .then(|| {
                let bytes = bytemuck::cast_slice(&gradient_stops);
                mk("vector text gradient stops", if bytes.is_empty() { &[0; 4] } else { bytes },
                    wgpu::BufferUsages::STORAGE)
            });
        let gradient_uniform_size = std::num::NonZeroU64::new(vec_gradient_uniform_size as u64);
        let mut vector_binds: Vec<wgpu::BindGroup> = Vec::new();
        for (flavor, curve_idx) in &pending_vec_groups {
            let draw_binding = wgpu::BindGroupEntry {
                binding: 1,
                resource: operation_buf.as_ref().expect("vector operations").as_entire_binding(),
            };
            let frame_binding = wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_uniform.as_entire_binding(),
            };
            let placement_binding = wgpu::BindGroupEntry {
                binding: 4,
                resource: placement_buf.as_ref().expect("vector placement buffer").as_entire_binding(),
            };
            let bg = match flavor {
                &VEC_FLAVOR_TESS => device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("vector text tess bind0"),
                    layout: &self.layouts.vec_tess_bgl,
                    entries: &[frame_binding, draw_binding, placement_binding],
                }),
                &VEC_FLAVOR_ANALYTIC => {
                    let curve = &curve_bufs[curve_idx.expect("analytic group needs curves")];
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("vector text analytic bind0"),
                        layout: &self.layouts.vec_analytic_bgl,
                        entries: &[
                            frame_binding,
                            draw_binding,
                            placement_binding,
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: curve.as_entire_binding(),
                            },
                        ],
                    })
                }
                _ => {
                    let curve = &curve_bufs[curve_idx.expect("gradient group needs curves")];
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("vector text gradient bind0"),
                        layout: &self.layouts.vec_gradient_bgl,
                        entries: &[
                            frame_binding,
                            draw_binding,
                            placement_binding,
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: curve.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: gradient_stop_buf.as_ref().expect("gradient stop storage").as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: uniform_buf.as_ref().expect("gradient uniform"),
                                    offset: 0,
                                    size: gradient_uniform_size,
                                }),
                            },
                        ],
                    })
                }
            };
            vector_binds.push(bg);
        }

        // Group-0 bind groups against the arena (production binds the same
        // ring buffers with per-draw dynamic offsets).
        let vec4 = std::num::NonZeroU64::new(16);
        let mat4 = std::num::NonZeroU64::new(64);
        let bind0 = uniform_buf.as_ref().filter(|_| prepared_batches.iter().any(|b| !b.draws.is_empty())).map(|buffer| {
            let arena = |size: Option<std::num::NonZeroU64>| {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: 0,
                    size,
                })
            };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("text bind0"),
                layout: &self.layouts.bgl0,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: frame_uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: arena(mat4),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: arena(wgpu::BufferSize::new(std::mem::size_of::<BitmapPaintUniform>() as u64)),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: arena(vec4),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: arena(vec4),
                    },
                ],
            })
        });
        // The pipelines the draws use, resolved once: a draw looks its module up here (a handful of entries)
        // instead of cloning its name into a hashed key into the shared map every frame.
        let pipes: Vec<(String, TextPipelines)> = {
            let pipelines = self.pipelines.borrow();
            let mut modules: Vec<&str> = Vec::new();
            for b in &prepared_batches {
                for m in b.draws.iter().map(|d| d.module.as_str()).chain(b.vector_draws.iter().map(|d| d.module.as_str())) {
                    if !modules.contains(&m) {
                        modules.push(m);
                    }
                }
            }
            modules
                .into_iter()
                .filter_map(|m| {
                    pipelines
                        .get(&(m.to_string(), sample_count))
                        .map(|p| (m.to_string(), p.clone()))
                })
                .collect()
        };
        Ok(PreparedText {
            bitmap_bindings,
            pipes,
            operation_buf,
            vbuf: Some(vbuf),
            ibuf: Some(ibuf),
            bind0,
            textures,
            _brush_views: brush_views,
            batches: prepared_batches, padding,
            vector_binds,
            _curve_bufs: curve_bufs,
            uploaded_bytes: std::mem::size_of_val(operations.as_slice()) as u64 + std::mem::size_of_val(placements.as_slice()) as u64
                + uniforms.len() as u64 * UNIFORM_ALIGN
                + verts_uploaded
                + indices_uploaded
                + curve_uploaded_bytes,
            placement_buf,
            placements: RefCell::new(Column::of(placements)),
            operations: RefCell::new(Column::of(operations)),
        })
    }

    /// Draw one prepared batch inside the transparent bucket loop (AFTER the
    /// bucket's paths — `renderTransparentItemsWithText`). The caller must
    /// re-bind its own pipeline/bind groups afterwards.
    pub fn draw_batch<'p>(
        &self,
        pass: &mut impl wgpu::util::RenderEncoder<'p>,
        prepared: &'p PreparedText,
        batch_index: usize,
        inputs: Option<&'p wgpu::BindGroup>,
    ) {
        self.encode_batch(pass, prepared, batch_index, false, inputs);
    }

    /// Record the same glyph geometry before visible draws, with depth and colour writes disabled.
    pub fn check_coverage<'p>(&self, pass: &mut impl wgpu::util::RenderEncoder<'p>, prepared: &'p PreparedText, inputs: Option<&'p wgpu::BindGroup>) {
        if prepared.pipes.iter().any(|(_, pipes)| pipes.coverage.is_some()) {
            for i in 0..prepared.batches.len() { self.encode_batch(pass, prepared, i, true, inputs); }
        }
    }

    fn encode_batch<'p>(&self, pass: &mut impl wgpu::util::RenderEncoder<'p>,
        prepared: &'p PreparedText, batch_index: usize, check: bool, inputs: Option<&'p wgpu::BindGroup>) {
        let Some(batch) = prepared.batches.get(batch_index) else {
            return;
        };
        let (Some(vbuf), Some(ibuf)) = (&prepared.vbuf, &prepared.ibuf)
        else {
            return;
        };
        let mut current_module: Option<&str> = None;
        for d in &batch.draws {
            if current_module != Some(d.module.as_str()) {
                let Some(p) = prepared.pipe(&d.module, check) else { continue };
                pass.set_pipeline(p);
                current_module = Some(d.module.as_str());
            }
            pass.set_bind_group(0, Some(prepared.bind0.as_ref().expect("quad uniforms")), &d.offsets);
            if let Some(fixed) = d.fixed {
                pass.set_bind_group(2,Some(prepared.textures[fixed].as_ref()), &[]);
            } else if let Some(inputs) = inputs.filter(|_| text_program_unit(&d.module).is_some()) {
                pass.set_bind_group(2, Some(inputs), &[]);
            }
            if let Some(tex) = d.tex {
                pass.set_bind_group(1, Some(prepared.textures[tex].as_ref()), &[]);
            }
            if check && d.module.starts_with("text-bitmap/") {
                // The source pass retained the result of checking every ink texel.
                pass.draw(0..3, 0..1);
                continue;
            }
            pass.set_vertex_buffer(0, vbuf.slice(d.v_off..d.v_off + d.v_len));
            pass.set_index_buffer(
                ibuf.slice(d.i_off..d.i_off + d.i_len),
                wgpu::IndexFormat::Uint32,
            );
            pass.draw_indexed(0..d.index_count, 0, 0..1);
        }

        // ── Track C: vector-engine draws (drawRunsAnalytic submission
        // order is the op order — same depth, no depth write, order layers).
        for d in &batch.vector_draws {
            if current_module != Some(d.module.as_str()) {
                let Some(p) = prepared.pipe(&d.module, check) else { continue };
                pass.set_pipeline(p);
                current_module = Some(d.module.as_str());
            }
            if text_program_unit(&d.module).is_some() {
                pass.set_bind_group(1, Some(inputs.expect("text paint inputs")), &[]);
            }
            let group = &prepared.vector_binds[d.group.expect("vector group")];
            pass.set_bind_group(0, Some(group), d.gradient_offset.as_slice());
            match d.kind {
                VectorDrawKind::Tess { vertex_count } => {
                    pass.set_vertex_buffer(0, vbuf.slice(d.v_off..d.v_off + d.v_len));
                    pass.draw(0..vertex_count, d.operation..d.operation + 1);
                }
                VectorDrawKind::Analytic { instance_count } => {
                    // The six vertices of this operation select the quad corners.
                    // Instance zero still addresses the first glyph in this slice.
                    let first = d.operation * 6;
                    pass.set_vertex_buffer(0, vbuf.slice(d.v_off..d.v_off + d.v_len));
                    pass.draw(first..first + 6, 0..instance_count);
                }
            }
        }
    }
}

fn program_for(p: &moda_text::ops::TextProgram, op: &moda_text::vector::VectorOp) -> Option<moda_text::ops::PathProgram> {
    if op.stroke_px > 0. { p.stroke } else {
        op.paint.map_or(p.default_fill, |i| p.fills.get(i as usize).copied().flatten())
    }
}

fn vector_module(v: &moda_text::vector::VectorNodeOps, op: &moda_text::vector::VectorOp) -> String {
    use moda_text::vector::VectorOpPipeline as P;
    let base = match op.pipeline {
        P::Tess => "vector-text-tess", P::AnalyticGradient => "vector-text-analytic-gradient",
        P::Analytic if op.additive => "vector-text-analytic-additive", P::Analytic => "vector-text-analytic",
    };
    match v.program.as_ref().and_then(|p| program_for(p, op)) {
        Some(binding) => format!("{base}/{}", binding.unit),
        None => base.to_owned(),
    }
}

fn text_program_unit(name: &str) -> Option<(&str, usize)> {
    let (base, slot) = name.split_once('/')?;
    Some((base, slot.parse().ok()?))
}

fn text_program_shader(base: &str, library: &str, module: &str, factored: bool, image_count: usize) -> String {
    let wgsl = glyph_shader(base, library, module, image_count);
    let out = if factored { include_str!("paint-output-factored.wgsl") } else { include_str!("paint-output-associated.wgsl") };
    let signature = if factored { "-> GlyphOutput" } else { "-> @location(0) vec4f" };
    let enable = if factored { "enable dual_source_blending;\n" } else { "" };
    format!("{enable}{wgsl}\n{out}").replace("-> GLYPH_OUTPUT",signature)
}

fn glyph_shader(base: &str, library: &str, module: &str, image_count: usize) -> String {
    let base = base.replace("// TEXT_PAINT_FRAME", "groupPlacement: array<vec4f,3>, pictureFromRaster: vec4f,");
    let fixed_shader = || {
        let sampler = if image_count == 0 {
            "fn fixedImageSample(slot:u32,h:vec4u,u:vec2f,x:vec2f,y:vec2f)->vec4f{return vec4f(0);}".into()
        } else {
            let group = if module == "text-emoji-fixed" { 2 } else { 1 };
            format!("@group({group}) @binding(3) var brushTextures: binding_array<texture_2d<f32>, {image_count}>;\n{}",
                moda_shaders::texture_image_sampler("fixedImage", "brushTextures"))
        };
        format!("{}\n{sampler}\n{}", moda_shaders::GRADIENT_FILL, include_str!("bitmap-fixed.wgsl"))
    };
    if module == "text-emoji-fixed" {
        return format!("{base}\n{}\n{}", fixed_shader(), include_str!("emoji-fixed.wgsl"));
    }
    if module == "text-bitmap" {
        let adapter = if library.is_empty() {
            // Fixed-only nodes have no material input table or diagnostic buffer.
            "fn rawBrush(at:u32, local:vec2f)->vec4f { return vec4f(0,0,0,1); }
             fn reportBitmapError(inputs:u32) {}".into()
        } else {
            format!("{}\n{}\n{}", library.replace("@group(1)", "@group(2)"),
                include_str!("text-paint.wgsl"), include_str!("bitmap-material.wgsl"))
        };
        return format!("{base}\n{adapter}\n{}\n{}", fixed_shader(), include_str!("bitmap-compose.wgsl"));
    }
    let library = format!("{library}\n{}", include_str!("text-paint.wgsl"));
    if module == "text-emoji" {
        let library = library.replace("@group(1)", "@group(2)");
        let fragment = include_str!("bitmap-paint.wgsl");
        return format!("{base}\n{library}\n{fragment}");
    }
    let mut source = base;
    let output_alpha = if module == "vector-text-tess" {
        source = source.replace("/* TEXT_PAINT_TESS_VARYINGS */", "@location(2) local: vec2f,")
            .replace("// TEXT_PAINT_TESS_VERTEX", "o.local = pos;");
        "draw.params.y"
    } else {
        source = source.replace("// TEXT_PAINT_VARYINGS", "@location(6) local: vec2f, @location(7) @interpolate(flat) ink: vec4f, @location(8) @interpolate(flat) indices: vec4u, @location(9) @interpolate(flat) run: u32,")
            .replace("// TEXT_PAINT_ATTRIBUTES", "@location(9) ink: vec4f, @location(10) indices: vec4u, @location(11) run: u32,")
            .replace("// TEXT_PAINT_VERTEX", "o.local = pen + vertex.em * fontSizePx; o.ink = ink; o.indices = indices; o.run = run;");
        "draw.params.y * input.glyphOpacity"
    };
    let shape = if module == "vector-text-tess" { "1." } else { "glyphAlpha(input)" };
    let context = if module == "vector-text-tess" { "vec4f(0), vec4u(0), 0u" } else { "input.ink, input.indices, input.run" };
    format!("{source}\n{library}\nfn glyphPaint(input: VSOut) -> vec4f {{
        let draw = draws[input.operation];
        return samplePicturePaint(input.pos.xy, frameUniforms.pictureFromRaster, vec4f(input.local,0,0), PicturePaintContext(draw.color.xy, {context}, draw.clock, draw.inputs));
    }}
    @fragment fn checkCoverage(input: VSOut) -> @location(0) vec4f {{
        let paint = glyphPaint(input);
        if {shape} <= 0. {{ discard; }}
        let draw = draws[input.operation];
        return checkedPathPaint(paint, draw.site, draw.color.z > 0., draw.inputs);
    }}
    @fragment fn fsPaint(input: VSOut) -> GLYPH_OUTPUT {{
        let draw = draws[input.operation];
        let paint = glyphPaint(input);
        let coverage = {shape} * {output_alpha};
        if outsideRectClip(input.pos.xy, input.clip) || coverage <= 0. {{ discard; }}
        return glyphOutput(paint,coverage);
    }}")
}

/// Create a 4-byte-rounded buffer with `usage | COPY_DST` and fill it (skipping
/// the write for empty data). Shared by the `prepare` `mk` closure and the T9
/// content-addressed arena cache so a cached buffer is byte-/size-/usage-
/// identical to a freshly created one.
fn create_filled_buffer(
    gpu: &GpuContext,
    label: &str,
    data: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let size = (data.len().max(4) as u64).next_multiple_of(4);
    gpu.admission.charge(size, data.len() as u64);
    let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !data.is_empty() {
        gpu.queue.write_buffer(&buf, 0, data);
    }
    buf
}

/// Blend factors used by the four text pipelines (extracted manifest data).
fn text_blend_factor(s: &str) -> wgpu::BlendFactor {
    match s {
        "zero" => wgpu::BlendFactor::Zero,
        "one" => wgpu::BlendFactor::One,
        "src-alpha" => wgpu::BlendFactor::SrcAlpha,
        "one-minus-src-alpha" => wgpu::BlendFactor::OneMinusSrcAlpha,
        other => panic!("unmapped text blend factor '{other}'"),
    }
}

struct PreparedDraw {
    fixed: Option<usize>,
    module: String,
    offsets: Vec<u32>,
    tex: Option<usize>,
    v_off: u64,
    v_len: u64,
    i_off: u64,
    i_len: u64,
    index_count: u32,
}

// Track C — vector-engine draw records (group-0 flavor indexes the pending
// list built in prepare()).
const VEC_FLAVOR_TESS: usize = 0;
const VEC_FLAVOR_ANALYTIC: usize = 1;
const VEC_FLAVOR_GRADIENT: usize = 2;

enum VectorDrawKind {
    /// `drawSolidTriangles`: slot 0 = flat xy triangles, non-indexed.
    Tess { vertex_count: u32 },
    /// Instanced glyph quads: slot 0 = packed VectorAnalyticRecord instances.
    Analytic { instance_count: u32 },
}

struct PreparedVectorDraw {
    module: String,
    kind: VectorDrawKind,
    /// Index into `PreparedText::vector_binds`.
    group: Option<usize>,
    operation: u32,
    gradient_offset: Option<u32>,
    v_off: u64,
    v_len: u64,
}

// A packet needs a proof for the immutable part of the draw, even after the planner
// evicts the source batch. The host key identifies node-local geometry. A scale change can
// affect baked glyph padding. Batches with a padding uniform keep their local geometry at any affine.
fn uniform_geometry(batch: &TextQuadBatch) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let key = batch.paint_geometry_key?;
    let vector = batch.vector.as_ref()?;
    if vector.program.is_some() || !batch.ops.is_empty() || batch.degraded.is_some()
        || !vector.emojis.is_empty() || vector.gradient.is_some()
        || vector.ops.iter().any(|op| op.gradient.is_some()) { return None; }
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    let mut model = batch.model_matrix;
    if vector.uniform_padding.is_some() {
        for i in [0, 1, 4, 5] { model[i] = 0.; }
    }
    model[12] = 0.;
    model[13] = 0.;
    vector.baked_padding_scale.map(f64::to_bits).hash(&mut hash);
    (key, vector.uniform_padding.map(|(size, scale)| (size.to_bits(), scale.to_bits())), &batch.node_id, model.map(f32::to_bits), batch.z.to_bits(),
        batch.page_clip_bounds.map(f32::to_bits), batch.distort.map(|h| h.map(f32::to_bits))).hash(&mut hash);
    for op in &vector.ops {
        (op.pipeline as u8, op.additive, op.stroke_px.to_bits(), op.blur_px.to_bits()).hash(&mut hash);
    }
    Some(hash.finish())
}

type UniformSlot = [u8; UNIFORM_ALIGN as usize];

pub(crate) fn padding_words(pad: f64) -> [f32; 2] {
    let hi = pad as f32;
    [hi, (pad - f64::from(hi)) as f32]
}

/// The same DrawUniforms words for collection and for updates of the retained slot.
fn vector_uniform(batch: &TextQuadBatch, op: &moda_text::vector::VectorOp, depth: f32, placement: u32) -> VectorUniform {
    let distort = match batch.distort {
        Some(h) => [[h[0], h[1], h[2], 1.], [h[3], h[4], h[5], 0.], [h[6], h[7], h[8], 0.]],
        None => [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
    };
    let paint = batch.vector.as_ref().and_then(|v| v.program.as_ref()).and_then(|p| Some((program_for(p, op)?, p.size)));
    let (words, color) = paint.map_or(([0; 3], op.color), |(b, size)| ([b.inputs, b.clock, b.site], [size[0], size[1], f32::from(op.stroke_px > 0.), 1.]));
    VectorUniform {
        placement, _pad: words, color, params: [depth, op.opacity, op.blur_px, op.stroke_px],
        clip: batch.page_clip_bounds, distort,
    }
}

struct PreparedBatch {
    geometry: Option<u64>,
    draws: Vec<PreparedDraw>,
    /// Track C: vector-engine draws (set ⇔ the batch carries `vector` ops).
    vector_draws: Vec<PreparedVectorDraw>,
}

/// All GPU resources for a frame's text draws (built by `prepare`). The
/// prepared-frame fast path (M2) stores this behind an `Arc<PreparedText>` on its
/// packet, so a hit reuses it with an O(1) refcount bump — never a deep clone of
/// the inner draw metadata (hence no `Clone` derive: the packet shares the Arc).
#[derive(Default)]
pub struct PreparedText {
    pub bitmap_bindings: Vec<moda_text::ops::PathProgram>,
    /// The pipelines this text's draws use, by module name (see `prepare`).
    pipes: Vec<(String, TextPipelines)>,
    operation_buf: Option<wgpu::Buffer>,
    operations: RefCell<Column<VectorUniform>>,
    placement_buf: Option<wgpu::Buffer>,
    placements: RefCell<Column<VectorPlacement>>,
    /// T9: `Arc` so a content-cache hit shares the already-uploaded buffer with
    /// the cache (an `Arc` pointer-bump, not a re-upload) while this
    /// `PreparedText` still keeps it alive for the frame.
    vbuf: Option<Arc<wgpu::Buffer>>,
    ibuf: Option<Arc<wgpu::Buffer>>,
    bind0: Option<wgpu::BindGroup>,
    textures: Vec<Arc<wgpu::BindGroup>>,
    _brush_views: Vec<Arc<wgpu::TextureView>>,
    batches: Vec<PreparedBatch>,
    /// Run starts in batch order. Fonts and render scales usually agree across a text chunk.
    padding: Vec<(usize, Option<(f64, f64)>)>,
    /// Prepared bind groups for tessellated, analytic and gradient draws.
    vector_binds: Vec<wgpu::BindGroup>,
    /// T9: `Arc` per-node curve storage (shared with the content cache on a hit).
    _curve_bufs: Vec<Arc<wgpu::Buffer>>,
    /// Bytes uploaded by collection, including operation, placement and uniform
    /// records. Geometry and curves contribute only on cache misses.
    uploaded_bytes: u64,
}

impl PreparedText {
    /// A placement recipe preserves this batch's geometry and draw order. A
    /// replacement also compares the host's content and immutable draw fields.
    pub fn can_update_uniforms(&self, at: usize, new: &TextQuadBatch, placement_only: bool) -> bool {
        // The vector uniform writer cannot install the selected face's texture binding.
        // Check both sides, including a source re-emitted into a certified placement slot.
        self.batches.get(at).is_some_and(|b| b.geometry.is_some()
            && new.vector.as_ref().is_some_and(|v| v.emojis.is_empty() && v.ops.len() == b.vector_draws.len())
            && (placement_only || b.geometry == uniform_geometry(new)))
    }

    pub fn padding_bytes(&self) -> usize {
        self.padding.capacity() * std::mem::size_of::<(usize, Option<(f64, f64)>)>()
    }

    fn padding_at(&self, at: usize) -> Option<(f64, f64)> {
        let end = self.padding.partition_point(|&(start, _)| start <= at);
        self.padding.get(end.checked_sub(1)?)?.1
    }

    pub fn admits_matrix(&self, at: usize) -> bool {
        self.batches.get(at).is_some_and(|batch| batch.geometry.is_some()) && self.padding_at(at).is_some()
    }

    pub fn stage_matrix(&self, at: usize, matrix: &[f32; 16]) {
        if self.batches[at].vector_draws.is_empty() { return; }
        let params = self.padding_at(at).expect("certified uniform padding");
        let pad = TextQuadBatch::matrix_padding(matrix, params);
        self.placements.borrow_mut().put(at as u32, &VectorPlacement::new(*matrix, Some(pad)))
            .expect("prepared text placement");
    }

    pub fn fit_uniforms(&self, bytes: usize) -> usize {
        let used = self.placements.borrow_mut().fit_budget(bytes);
        used + self.operations.borrow_mut().fit_budget(bytes - used)
    }

    pub fn stage_paint(&self, at: usize, batch: &TextQuadBatch, placement_only: bool) {
        if self.batches[at].vector_draws.is_empty() { return; }
        self.placements.borrow_mut().put(at as u32, &VectorPlacement::of(batch))
            .expect("prepared text placement");
        if placement_only { return; }
        let mut column = self.operations.borrow_mut();
        let depth = crate::depth::linear_depth(batch.z) as f32;
        for (draw, op) in self.batches[at].vector_draws.iter().zip(&batch.vector.as_ref().unwrap().ops) {
            let record = vector_uniform(batch, op, depth, at as u32);
            column.put_words(draw.operation, &record, 0..std::mem::size_of::<VectorUniform>())
                .expect("prepared vector operation");
        }
    }

    pub fn commit_paint(&self, mut write: impl FnMut(&wgpu::Buffer, u64, &[u8])) -> u64 {
        let mut written = 0;
        self.placements.borrow_mut().commit(&mut |offset, bytes| {
            write(self.placement_buf.as_ref().unwrap(), offset, bytes);
            written += bytes.len() as u64;
        });
        self.operations.borrow_mut().commit(&mut |offset, bytes| {
            write(self.operation_buf.as_ref().unwrap(), offset, bytes);
            written += bytes.len() as u64;
        });
        written
    }

    fn pipe(&self, module: &str, check: bool) -> Option<&wgpu::RenderPipeline> {
        let (_, p) = self.pipes.iter().find(|(m, _)| m == module)?;
        if check { p.coverage.as_ref() } else { Some(&p.color) }
    }

    pub fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    /// Bytes uploaded to the text arenas by the `prepare` that built this (0 on
    /// the default/empty value). Read by the engine's `pf_text_bytes` counter.
    pub fn uploaded_bytes(&self) -> u64 {
        self.uploaded_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_vector_run_moves_without_a_placement_buffer() {
        let prepared = PreparedText {
            batches: vec![PreparedBatch { geometry: Some(7), draws: vec![], vector_draws: vec![] }],
            padding: vec![(0, Some((16., 1.)))],
            ..Default::default()
        };
        assert!(prepared.admits_matrix(0));
        prepared.stage_matrix(0, &[0.; 16]);
        assert_eq!(prepared.commit_paint(|_, _, _| panic!("empty batch uploaded bytes")), 0);
    }

    #[test]
    fn uniform_updates_reject_recollected_baked_padding_at_another_scale() {
        let batch = |scale| TextQuadBatch {
            node_id: "stroke".into(), model_matrix: [0.; 16], z: 1., page_clip_bounds: [0.; 4],
            ops: Vec::new(), degraded: None, emoji_engine: None, distort: None,
            vector: Some(moda_text::vector::VectorNodeOps { baked_padding_scale: Some(scale), ..Default::default() }),
            paint_geometry_key: Some([7; 4]), content_key: None,
        };
        let original = batch(1.);
        let collected = PreparedText { batches: vec![PreparedBatch { geometry: uniform_geometry(&original),
            draws: vec![], vector_draws: vec![] }], ..Default::default() };
        assert!(collected.can_update_uniforms(0, &batch(1.), false));
        assert!(!collected.can_update_uniforms(0, &batch(2.), false));

        // An image in the restored source needs a texture binding even if the
        // node key, baked padding and number of analytic draws still match.
        let mut with_image = batch(1.);
        with_image.vector.as_mut().unwrap().emojis.push(moda_text::vector::VectorEmoji {
            code_point: 0, local_rect: [0.; 4],
            cluster: "✅".into(), shaped: None, ppem: 64, corners: [0.; 8], opacity: 1., effect: None,
        });
        for placement_only in [false, true] {
            assert!(!collected.can_update_uniforms(0, &with_image, placement_only));
        }
    }
}

#[cfg(test)]
mod paint_tests {
    use super::*;

    #[test]
    fn programmed_coverage_links_the_existing_vertex_and_fragment_interfaces() -> Result<()> {
        let library = "var<private> bitmapPaintUnit: u32; const pathPaintUsesDerivatives = true; fn samplePicturePaint(pixel:vec2f, mapping:vec4f, coords:vec4f, ctx:PicturePaintContext)->vec4f {return evaluatePicturePaint(coords,ctx);}
            fn evaluateTextPaint(local:vec2f, size:vec2f, ink:vec4f, indices:vec4u,
            run:u32, clock:u32, inputs:u32)->vec4f { return vec4f(fwidth(local), 0., 1.); }
            fn checkedPathPaint(c:vec4f, site:u32, stroke:bool, inputs:u32)->vec4f {return c;}";
        for name in ["vector-text-analytic", "vector-text-tess", "text-emoji", "text-emoji-fixed", "text-bitmap"] {
            let base = if matches!(name,"text-bitmap" | "text-emoji-fixed") { "text-emoji" } else { name };
            for factored in [false,true] {
                let wgsl = text_program_shader(moda_shaders::module_source(base).unwrap().source, library, name, factored, 2);
                let module = wgpu::naga::front::wgsl::parse_str(&wgsl)
                    .map_err(|e| anyhow!("{name}: {}", e.emit_to_string(&wgsl)))?;
                use wgpu::naga::valid::Capabilities;
                let mut caps = Capabilities::SHADER_FLOAT16_IN_FLOAT32 | Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY | Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY_NON_UNIFORM_INDEXING;
                caps.set(Capabilities::DUAL_SOURCE_BLENDING, factored);
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(),caps).validate(&module)
                    .map_err(|e| anyhow!("{name}: {}", e.emit_to_string(&wgsl)))?;
            }
        }
        Ok(())
    }
}
