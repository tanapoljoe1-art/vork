//! Pictures crossing between a 2D canvas and a 3D world (END-STATE-API §7), on the GPU: neither side's
//! pixels pass through the CPU.
//!
//! - A world inside a canvas (`composition: {space: "3d"}` on a canvas node) is its own scene installed on the
//!   canvas's device. Each frame the 3D renderer draws it at the world node's local time; its viewed picture,
//!   floating point (the view's code values for sRGB, with the world's output dither, unquantized),
//!   becomes a texture of Moda's pixel pool, registered as a GPU capture (`moda_engine::external_texture`), and
//!   the world node is a rectangle the size of the canvas's box filled with that image. The crossing converts
//!   it to the encoding the canvas blends in, as Moda's engine converts a decoded image it uploads.
//! - A canvas inside a world (`composition: {space: "2d"}` on a node of a 3D world) is seen through a picture of
//!   it: an image whose `render.root` names the node. Each frame Moda's engine draws the canvas at the node's local
//!   time and its picture after its view, sRGB code values whatever encoding the canvas blends in
//!   (`canvas::Pictures::reader_stage`), is written into the image's texture, scene-linear with associated
//!   alpha as a render image holds it, which materials then sample.
//!
//! Pictures cross between compositions as sRGB code values, floating point where they hold more than eight
//! bits: a composition's working encoding is its own, and its view is the one thing that reads it.
use anyhow::Result;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Which way a picture crosses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Crossing {
    /// A world's viewed picture (straight alpha, sRGB code values) into the canvas: the encoding the canvas
    /// blends in, associated alpha, the form of Moda's image paints.
    ToCanvas,
    /// A viewed canvas already has associated alpha. Convert its straight colour once.
    AssociatedToCanvas,
    /// An 8-bit canvas's frame (associated alpha, sRGB-encoded) into the world: scene-linear associated alpha.
    ToWorld,
    /// A canvas's float picture (a float canvas's, or any canvas's through its reader's view stage) into the
    /// world: as `ToWorld`, keeping values beyond the display range.
    ToWorldFloat,
}

/// The crossing shader. `{canvas}` is the straight colour a picture enters a canvas with, an expression of the
/// sRGB code values `c.rgb`: those values themselves for an sRGB canvas, else `to_canvas_encoding(c.rgb)`, a
/// function declared before the shader (`Convert::into_canvas`).
const SHADER: &str = "@group(0) @binding(0) var source: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn to_canvas(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(source, vec2<i32>(at.xy), 0);
    return vec4<f32>({canvas} * c.a, c.a);
}
@fragment fn to_world(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(source, vec2<i32>(at.xy), 0);
    if (c.a <= 0.0) { return vec4<f32>(0.0); }
    let e = min(c.rgb / c.a, vec3<f32>(1.0));
    let linear = decode_srgb(e);
    return vec4<f32>(linear * c.a, c.a);
}
@fragment fn to_world_float(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(source, vec2<i32>(at.xy), 0);
    if (c.a <= 0.0) { return vec4<f32>(0.0); }
    // Code values outside [0, 1] decode by the extended transfer: linear below zero, the power curve above one.
    let e = c.rgb / c.a;
    let linear = decode_srgb(e);
    // RGBA16F holds magnitudes up to 65504: a brighter component saturates there instead of becoming infinite.
    return vec4<f32>(clamp(linear * c.a, vec3<f32>(-65504.0), vec3<f32>(65504.0)), c.a);
}";

/// The crossing passes: one full-frame draw from a source texture into a target of the same size.
#[derive(Default)]
pub(crate) struct Convert {
    pipelines: RefCell<HashMap<(Crossing, wgpu::TextureFormat), wgpu::RenderPipeline>>,
    /// The WGSL function `to_canvas_encoding`, sRGB code values as the encoding of the canvas the pictures
    /// enter; `None` for an sRGB canvas, which takes them as they are.
    canvas: Option<String>,
}
impl Convert {
    /// The crossings of a canvas that blends in `working`: a world's picture, sRGB code values like every
    /// picture that crosses, enters the canvas in that encoding, so Moda filters and blends it there (the
    /// conversion Moda's engine gives a decoded image when it uploads it; `canvas_draw::working_color`).
    pub(crate) fn into_canvas(working: vork_scene::v2::WorkingColorSpace) -> Self {
        Self { pipelines: Default::default(), canvas: crate::canvas_draw::working_color(working).map(|working| working.from_srgb.wgsl("to_canvas_encoding")) }
    }
    pub(crate) fn encode(&self, renderer: &crate::Renderer, encoder: &mut wgpu::CommandEncoder, source: &wgpu::Texture, target: &wgpu::TextureView,
        format: wgpu::TextureFormat, crossing: Crossing) {
        let device = &renderer.device;
        let mut pipelines = self.pipelines.borrow_mut();
        let pipeline = pipelines.entry((crossing, format)).or_insert_with(|| {
            let decode = vork_scene::v2::WorkingColorSpace::Srgb
                .conversion(vork_scene::v2::WorkingColorSpace::LinearRec709)
                .wgsl("decode_srgb");
            let source = match &self.canvas {
                Some(function) => format!("{decode}{function}{}", SHADER.replace("{canvas}", "to_canvas_encoding(c.rgb)")),
                None => format!("{decode}{}", SHADER.replace("{canvas}", "c.rgb")),
            };
            let source = if crossing == Crossing::AssociatedToCanvas {
                let rgb = if self.canvas.is_some() { "to_canvas_encoding(p.rgb / p.a)" } else { "p.rgb / p.a" };
                format!("{source}\n@fragment fn associated_to_canvas(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{\n\
                    let p = textureLoad(source, vec2<i32>(at.xy), 0); if (p.a <= 0.0) {{ return vec4<f32>(0.0); }}\n\
                    return vec4<f32>(({rgb}) * p.a, p.a); }}")
            } else { source };
            let module = crate::timing::shader_module(device, wgpu::ShaderModuleDescriptor { label: Some("picture crossing"), source: wgpu::ShaderSource::Wgsl(source.into()) });
            // Through the persistent pipeline cache; the compiler chooses `cache`.
            renderer.compiler.render_cached(&wgpu::RenderPipelineDescriptor {
                label: Some("picture crossing"),
                layout: None,
                vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(match crossing { Crossing::ToCanvas => "to_canvas", Crossing::AssociatedToCanvas => "associated_to_canvas", Crossing::ToWorld => "to_world", Crossing::ToWorldFloat => "to_world_float" }),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        });
        let view = source.create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("picture crossing"), layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
        });
        #[cfg(feature = "frame-profile")]
        let _profile = moda_engine::prof::span("canvas.world_crossing");
        let timestamps = moda_engine::gpu_profile::pass_timestamps();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("picture crossing"),
            timestamp_writes: moda_engine::gpu_profile::render_writes(&timestamps),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target, resolve_target: None, depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// A world inside a canvas: its scene installed on the canvas's device, and the frame slot it draws through.
struct WorldRecording {
    slot: Option<crate::FrameSlot>,
    history: Arc<std::sync::Mutex<Option<crate::frame::RayHistory>>>,
    preserve_rays: bool,
}
impl Drop for WorldRecording {
    fn drop(&mut self) {
        if self.preserve_rays {
            if let Some(slot) = self.slot.take() {
                *self.history.lock().unwrap() = slot.into_ray_history();
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct InterruptedWorld;
impl std::fmt::Display for InterruptedWorld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("world still interrupted") }
}
impl std::error::Error for InterruptedWorld {}

pub(crate) struct World {
    scene: Box<crate::InstalledScene>,
    slot: crate::residency::Cache<std::sync::Mutex<WorldRecording>>,
    // A delivered prefix owns its camera working set until the next draw or edit.
    prefix: Option<Arc<std::sync::Mutex<WorldRecording>>>,
    ray_history: Arc<std::sync::Mutex<Option<crate::frame::RayHistory>>>,
    preserve_rays: bool,
    history_bytes: u64,
    recording_bytes: Option<u64>,
    pub size: [u32; 2],
    requested_denoiser: bool,
    /// Copies the viewed world out of the staging planes.
    copy: wgpu::ComputePipeline,
}
impl World {
    pub(crate) fn install(renderer: &crate::Renderer, scene: &vork_scene::Scene, base: &Path, opened: &crate::footage::Opened) -> Result<Self> {
        let size = scene.render.resolution;
        // The world's view keeps its result floating point for the canvas (`display_program`).
        let variants = crate::pipelines::VariantCompile::Pinned;
        // Session installs reserve privately writable material records, as for a standalone world.
        let previous_resources = crate::programs::session_inputs::current().map(|_| Default::default());
        let requested_denoiser = scene.render.settings.integrator.denoiser().is_some();
        let mut install_scene = scene.clone();
        if requested_denoiser && crate::denoise::ensure_runtime(renderer).is_err() {
            install_scene.render.settings.disable_denoiser();
        }
        let mut installed = crate::shot::install_world(renderer, install_scene, base, crate::InstallOptions { previous_resources, opened: opened.clone(), readback: Default::default(), view_picture: true, request_denoise: true, variants, ..Default::default() })?;
        crate::shot::worker::retain_authored_bindings(&mut installed, scene)?;
        let scene = installed;
        let module = crate::timing::shader_module(&renderer.device, wgpu::ShaderModuleDescriptor {
            label:Some("floating world view"), source:wgpu::ShaderSource::Wgsl(r#"
@group(0) @binding(0) var<storage,read> pixels:array<u32>;
@group(0) @binding(1) var picture_output:texture_storage_2d<rgba16float,write>;
@group(0) @binding(2) var<uniform> info:vec4<u32>;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) p:vec3<u32>) {
    if(any(p.xy>=info.yz)){return;} let count=info.y*info.z;let i=p.y*info.y+p.x;
    // RGBA16F holds magnitudes up to 65504: a brighter component saturates there instead of becoming infinite.
    textureStore(picture_output,p.xy,clamp(vec4(bitcast<f32>(pixels[info.x*count+i]),bitcast<f32>(pixels[(info.x+1u)*count+i]),bitcast<f32>(pixels[(info.x+2u)*count+i]),bitcast<f32>(pixels[(info.x+3u)*count+i])),vec4(-65504.),vec4(65504.)));
}"#.into()),
        });
        // Through the persistent pipeline cache; the compiler chooses `cache`.
        let copy = renderer.compiler.compute_cached(&wgpu::ComputePipelineDescriptor {
            label:Some("floating world view"), layout:None,module:&module,entry_point:Some("main"),compilation_options:Default::default(),cache:None,
        });
        let preserve_rays = crate::frame::RayHistory::supports(&scene);
        Ok(Self { scene, prefix: None, slot: crate::residency::Cache::new(&renderer.residency),
            ray_history: Arc::new(std::sync::Mutex::new(None)), preserve_rays, history_bytes: 0, recording_bytes: None, size, requested_denoiser, copy })
    }
    pub(crate) fn plan_edit(&self, old: &vork_scene::Scene, new: &vork_scene::Scene) -> Result<crate::shot::worker::ValueEdit> {
        if old.simulation.is_some() {
            return Ok(crate::shot::worker::ValueEdit::Reinstall("canvas child simulation requires reinstall"));
        }
        self.scene.plan_values(old, new, serde_json::to_value(&old.animation)? != serde_json::to_value(&new.animation)?)
    }

    pub(crate) fn publish_edit(&mut self, renderer: &crate::Renderer, plan: crate::shot::worker::Updates, next: &vork_scene::Scene) {
        self.hide();
        self.recording_bytes = None;
        self.history_bytes = 0;
        self.ray_history = Default::default();
        self.scene.write_values(plan, next, &renderer.uploads);
    }

    pub(crate) fn include_inputs(&self) -> Result<()> {
        crate::programs::session_inputs::include_installed(self.scene.compiler_inputs.as_ref())
    }
    pub(crate) fn set_request_denoise(&mut self, renderer: &crate::Renderer, settings: &vork_scene::Settings) -> Result<bool> {
        let requested_denoiser = settings.integrator.denoiser().is_some();
        let mut effective = std::borrow::Cow::Borrowed(settings);
        if requested_denoiser && crate::denoise::ensure_runtime(renderer).is_err() {
            effective.to_mut().disable_denoiser();
        }
        let settings = effective.as_ref();
        if self.scene.render.settings.integrator.denoiser() == settings.integrator.denoiser()
            && self.scene.render.settings.reconstruct == settings.reconstruct
            && self.scene.render.settings.explicit_denoise == settings.explicit_denoise {
            self.requested_denoiser = requested_denoiser;
            return Ok(true);
        }
        self.prefix = None;
        self.slot.take();
        self.recording_bytes = None;
        let updated = self.scene.set_request_denoise(renderer, settings)?;
        if updated { self.requested_denoiser = requested_denoiser; }
        Ok(updated)
    }
    pub(crate) fn warn_delivery_denoise(&self, renderer: &crate::Renderer, window: Option<crate::shot::SampleWindow>) {
        if self.requested_denoiser && self.scene.render.settings.integrator.denoiser().is_none()
            && !window.is_some_and(|w| w.denoise == Some(false))
            && let Err(error) = crate::denoise::ensure_runtime(renderer)
        {
            crate::denoise::warn_unavailable(&error);
        }
    }
    pub(crate) fn resize_view(&mut self, renderer: &crate::Renderer, next: &vork_scene::Scene) -> Result<bool> {
        if self.size == next.render.resolution { return Ok(true); }
        self.prefix = None;
        self.slot.take();
        self.recording_bytes = None;
        if !self.scene.resize_view(renderer, next, false)? { return Ok(false); }
        self.size = next.render.resolution;
        Ok(true)
    }
    pub(crate) fn set_sample_budget(&mut self, renderer: &crate::Renderer, samples: u32) -> Result<()> {
        if self.scene.render().settings.samples != samples {
            self.prefix = None;
            self.slot.take();
            // Reprice the new camera recording when the planner next needs this world.
            self.recording_bytes = None;
            self.scene.set_sampling(renderer, samples, self.scene.render().settings.seed)?;
        }
        Ok(())
    }

    /// Hidden worlds retain their installation and cached backing, but do not
    /// pin a camera working set. The device ledger can reclaim unleased backing
    /// under pressure; a roomy device reuses it when the world becomes visible.
    pub(crate) fn hide(&mut self) { self.prefix = None; self.slot.take(); }

    /// Price the installed 3D renderer's real camera resources before the 2D
    /// placement. A cold world acquires its normal recording once. The device
    /// ledger can still reclaim an idle camera between this and its draw.
    pub(crate) fn prepare_recording(&mut self, renderer: &crate::Renderer) -> Result<()> {
        if self.recording_bytes.is_none() { self.recording(renderer)?; }
        Ok(())
    }

    /// Resident storage is already deducted from a native headroom reading.
    /// An evicted but needed camera must also fit when its world is drawn.
    pub(crate) fn storage(&self, needed: bool) -> (u64, u64) {
        let slot = self.recording_bytes.unwrap_or(0);
        if self.slot.is_resident() {
            (self.history_bytes + slot, 0)
        } else {
            (self.history_bytes, if needed { slot } else { 0 })
        }
    }

    fn recording(&mut self, renderer: &crate::Renderer) -> Result<Arc<std::sync::Mutex<WorldRecording>>> {
        if let Some(slot) = self.slot.get() { return Ok(slot); }
        let allocated = || renderer.device.generate_allocator_report().map(|r| r.total_allocated_bytes)
            .or_else(|| crate::residency::gpu_usage_headroom(&renderer.device).map(|(used, _)| used)).unwrap_or(0);
        let history = match self.ray_history.lock().unwrap().take() {
            Some(history) => Some(history),
            None if self.preserve_rays => {
                let before = allocated();
                let history = crate::frame::RayHistory::new(&self.scene, renderer)?;
                self.history_bytes = allocated().saturating_sub(before);
                Some(history)
            }
            None => None,
        };
        let before = allocated();
        let cached_before = renderer.residency.retained_bytes();
        let slot = crate::FrameSlot::resume_ray_history(&self.scene, renderer, Default::default(), history)?;
        let bytes = allocated().saturating_sub(before);
        // Shared transients are charged to this frame but their eviction
        // belongs to their own ledger entries. Preserve the cold footprint
        // when a recreated recording borrows a backing that is already live.
        self.recording_bytes = Some(self.recording_bytes.unwrap_or(0).max(bytes));
        let shared = renderer.residency.retained_bytes().saturating_sub(cached_before);
        Ok(self.slot.insert(std::sync::Mutex::new(WorldRecording {
            slot: Some(slot), history: self.ray_history.clone(), preserve_rays: self.preserve_rays,
        }), bytes.saturating_sub(shared)))
    }

    pub(crate) fn render_settings(
        &self,
        profile: &serde_json::Value,
        frames: usize,
        sample_window: Option<crate::shot::SampleWindow>,
    ) -> serde_json::Value {
        let render = self.scene.render();
        let adaptive = self.scene.path.as_ref().is_some_and(|path| path.adaptive());
        crate::shot::world_render_settings(&render.settings, adaptive, render.resolution, profile, frames, sample_window)
    }

    pub(crate) fn warn_view_enclosures(&self, request: &vork_time::Request) {
        self.scene.warn_view_enclosures(request);
    }

    /// The world's viewed picture at `request`, its node's local time: straight alpha, the view's code values
    /// for sRGB with the world's output dither, unquantized and unclamped (RGBA16F), left on the GPU.
    pub(crate) fn draw(
        &mut self,
        renderer: &crate::Renderer,
        request: &vork_time::Request,
        stop: Option<&std::sync::Arc<dyn crate::shot::StopSignal>>,
        window: Option<crate::shot::SampleWindow>,
    ) -> Result<(wgpu::Texture, crate::frame::FrameTiming)> {
        self.warn_view_enclosures(request);
        let retained = self.recording(renderer)?;
        self.prefix = None;
        let mut guard = retained.lock().unwrap();
        let slot = guard.slot.as_mut().expect("resident world recording");
        if let Some(window) = window {
            if window.first != 0 {
                anyhow::ensure!(slot.sample_window.is_some_and(|prior| prior.budget == window.budget && prior.end == window.first),
                    "embedded world accumulation expired");
            }
            slot.advance_ring();
        }
        slot.sample_window = window;
        slot.stop_still = stop.cloned();
        slot.profile = moda_engine::prof::capturing();
        let paused = moda_engine::prof::capturing().then(moda_engine::gpu_profile::pause);
        let timing = crate::shot::retry_exposure(renderer, &mut self.scene, std::slice::from_mut(slot), 0, 0, |scene, slot| {
            slot.submit_outputs(scene, renderer, request.clone(), crate::ReadbackOutputs::default())?;
            let _wait = moda_engine::prof::span("canvas.output.wait_readback");
            slot.collect_readback(renderer)
        }, |_, _| {}).map_err(crate::failure::device)?.timing;
        if moda_engine::prof::capturing() {
            crate::canvas_timing::record_world_gpu(timing.gpu_work_ms(), timing.gpu_elapsed_ms);
        }
        drop(paused);
        if stop.is_some_and(|signal| signal.requested()) {
            slot.advance_ring();
            return Err(InterruptedWorld.into());
        }
        let params = crate::init(&renderer.device,"world picture planes",bytemuck::cast_slice(&[
            slot.view.post.display_base.expect("world view staging"),self.size[0],self.size[1],0u32]),wgpu::BufferUsages::UNIFORM);
        let picture = crate::gpu_memory::texture(&renderer.device, &wgpu::TextureDescriptor {
            label: Some("floating world view"), size: wgpu::Extent3d {width:self.size[0],height:self.size[1],depth_or_array_layers:1},
            mip_level_count:1, sample_count:1, dimension:wgpu::TextureDimension::D2, format:wgpu::TextureFormat::Rgba16Float,
            usage:wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING, view_formats:&[],
        });
        let target=picture.create_view(&Default::default());
        let group=renderer.device.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("world picture"),layout:&self.copy.get_bind_group_layout(0),entries:&[
            crate::entry(0,slot.view.post.pixels.as_entire_binding()),crate::entry(1,wgpu::BindingResource::TextureView(&target)),crate::entry(2,params.as_entire_binding()),
        ]});
        let mut encoder=renderer.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {label:Some("world picture")});
        {
            #[cfg(feature = "frame-profile")]
            let _profile = moda_engine::prof::span("canvas.world_picture_copy");
            let timestamps = moda_engine::gpu_profile::pass_timestamps();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: moda_engine::gpu_profile::compute_writes(&timestamps),
            });
            pass.set_pipeline(&self.copy);
            pass.set_bind_group(0,&group,&[]);
            pass.dispatch_workgroups(self.size[0].div_ceil(8),self.size[1].div_ceil(8),1);
        }
        #[cfg(feature = "frame-profile")]
        crate::frame_profile::count("queue_submissions", 1);
        let command = encoder.finish();
        renderer.errors.check()?;
        renderer.queue.submit([command]);
        drop(guard);
        if window.is_some_and(|w| w.end < w.budget) { self.prefix = Some(retained); }
        self.include_inputs()?;
        Ok((picture, timing))
    }
}

/// A canvas seen in a world: the canvas's own document, drawn by Moda's engine on the thread that renders the
/// world. The document holds Moda's text and engine state, which stay on that thread.
#[derive(Clone)]
pub(crate) struct Picture {
    opened: crate::footage::Opened,
    id: u64,
    node: String,
    world_samples: Option<u32>,
    scene: Arc<vork_scene::Scene>,
    base: Arc<PathBuf>,
    _held: Arc<Held>,
}
/// Releases a picture's thread state when the last copy of the picture goes.
struct Held(u64);
impl Drop for Held {
    fn drop(&mut self) {
        let removed = STATES.try_with(|states| states.borrow_mut().remove(&self.0));
        drop(removed);
    }
}
struct State {
    document: crate::canvas::Document,
    engine: Option<Box<crate::canvas_draw::Engine>>,
    convert: Convert,
    worlds: Option<Box<crate::canvas::Pictures>>,
}
thread_local! {
    static STATES: RefCell<HashMap<u64, Box<State>>> = RefCell::new(HashMap::new());
}
impl Picture {
    /// The picture of canvas node `node`, whose document is `scene`. Its text lays out now, so a canvas that
    /// cannot be drawn is refused at install.
    pub(crate) fn new(renderer: &crate::Renderer, node: &str, scene: vork_scene::Scene, base: &Path, opened: &crate::footage::Opened) -> Result<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let picture = Self { opened: opened.clone(), id, node: node.to_string(), world_samples: scene.has_composition_parts().then_some(scene.render.settings.samples), scene: Arc::new(scene), base: Arc::new(base.to_path_buf()), _held: Arc::new(Held(id)) };
        picture.with_state(|state| {
            state.worlds = Some(Box::new(crate::canvas::Pictures::new(renderer, &state.document, base, true)?));
            Ok(())
        })?;
        Ok(picture)
    }
    /// The canvas node's name.
    pub(crate) fn node(&self) -> &str { &self.node }
    /// The picture's size in px.
    pub(crate) fn size(&self) -> [u32; 2] { self.scene.render.resolution }
    pub(crate) fn sample_budget(&self) -> Option<u32> { self.world_samples }

    pub(crate) fn set_sample_budget(&mut self, samples: u32) {
        if let Some(budget) = &mut self.world_samples { *budget = samples; }
    }

    fn with_state<T>(&self, f: impl FnOnce(&mut State) -> Result<T>) -> Result<T> {
        // Release the registry borrow before entering another composition: nested worlds can
        // install and draw their own canvas pictures on this same thread.
        let state = STATES.with(|states| states.borrow_mut().remove(&self.id));
        let mut state = match state {
            Some(state) => state,
            None => {
                let document = crate::canvas::Document::new_with_paints(&self.scene, &self.base, None, &self.opened)?;
                document.install_images()?;
                Box::new(State { document, engine: None, convert: Convert::default(), worlds: None })
            }
        };
        let result = f(&mut state);
        STATES.with(|states| states.borrow_mut().insert(self.id, state));
        result
    }
    /// Draw the canvas at `request` (its node's local time) and write the frame into `target`, a texture of the
    /// picture's size, as scene-linear associated alpha. Moda submits its drawing before the caller's encoder.
    /// `errors`: the owning frame's shader diagnostics, where this picture's view reports a non-finite result.
    pub(crate) fn encode(&self, renderer: &crate::Renderer, encoder: &mut wgpu::CommandEncoder, request: &vork_time::Request, target: &wgpu::TextureView,
        errors: Option<&wgpu::Buffer>) -> Result<Option<crate::canvas::FramePaintErrors>> {
        self.with_state(|state| {
            if state.engine.is_none() {
                state.engine = Some(Box::new(crate::canvas_draw::Engine::new_picture(renderer, state.document.float(), state.document.working())?));
            }
            if state.worlds.is_none() {
                state.worlds = Some(Box::new(crate::canvas::Pictures::new(renderer, &state.document, &self.base, true)?));
            }
            let engine = state.engine.as_deref().expect("made");
            let worlds = state.worlds.as_deref().expect("installed");
            if let Some(samples) = self.world_samples { worlds.set_sample_budget(renderer, samples)?; }
            let (drawn, paints) = state.document.draw_for_world(engine, worlds, renderer, request, errors)?;
            let crossing = if drawn.format() == wgpu::TextureFormat::Rgba16Float { Crossing::ToWorldFloat } else { Crossing::ToWorld };
            state.convert.encode(renderer, encoder, &drawn, target, wgpu::TextureFormat::Rgba16Float, crossing);
            Ok(paints)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires GPU and pinned Slang"]
    fn partial_world_releases_its_only_recording_on_edit() -> Result<()> {
        let mut renderer = crate::test_renderer()?;
        let mut document: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/computed-cutout/scene.json"))?;
        document.as_object_mut().unwrap().remove("programs");
        document["materials"].as_object_mut().unwrap().remove("move");
        document.as_object_mut().unwrap().remove("images");
        document["materials"]["cutout"]["inputs"]["geometry_opacity"] = 1.into();
        let scene = |doc| -> Result<vork_scene::Scene> {
            let mut scene: vork_scene::Scene = vork_scene::v2::from_test_value(doc)?;
            scene.render.settings = vork_scene::Settings::for_test_profile("std/path", Default::default());
            scene.render.settings.samples = 4;
            Ok(scene)
        };
        let old = scene(document.clone())?;
        let mut world = World::install(&renderer, &old, Path::new("."), &Default::default())?;
        let request = vork_time::Request::Frame(0, vork_time::Time::integer(24));
        let window = crate::shot::SampleWindow { first: 0, end: 1, budget: 4, denoise: None };
        world.draw(&renderer, &request, None, Some(window))?;
        let (one_recording, pending) = world.storage(true);
        assert_eq!(pending, 0);
        renderer.camera_memory = one_recording;
        let recording = Arc::downgrade(world.prefix.as_ref().unwrap());
        document["nodes"][0]["translation"] = serde_json::json!([0,0,7]);
        let next = scene(document)?;
        let crate::shot::worker::ValueEdit::Write(plan) = world.plan_edit(&old, &next)? else {
            panic!("camera move requires a value edit");
        };
        world.publish_edit(&renderer, plan, &next);
        assert!(recording.upgrade().is_none(), "one camera recording must fit before the next draw");
        world.draw(&renderer, &request, None, Some(window))?;
        Ok(())
    }

    #[test]
    fn nested_world_install_fits_a_1mib_stack() -> Result<()> {
        // Installing a 3D world containing a 2D canvas containing a nested 3D world
        // must stay well under a 1 MiB stack even in unoptimized dev/light builds.
        std::thread::Builder::new()
            .name("nested-world-stack-check".into())
            .stack_size(1024 * 1024)
            .spawn(|| -> Result<()> {
                let renderer = pollster::block_on(crate::Renderer::create(
                    crate::DeviceNeeds::ALL,
                    crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
                ))?;
                let camera = serde_json::json!({
                    "type": "camera",
                    "name": "camera",
                    "translation": [0, 0, 4],
                    "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 2.0}}
                });
                let mut inner_camera = camera.clone();
                inner_camera["name"] = serde_json::json!("inside_camera");
                let document = serde_json::json!({
                    "version": 2,
                    "render": {"resolution": [8, 8], "camera": "camera", "background": [0, 0, 0]},
                    "geometry": {
                        "quad": {
                            "attributes": {
                                "POSITION": {"type": "vec3", "data": [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]},
                                "TEXCOORD_0": {"type": "vec2", "data": [[0, 1], [1, 1], [1, 0], [0, 0]]}
                            },
                            "indices": {"type": "u32", "data": [0, 1, 2, 0, 2, 3]}
                        }
                    },
                    "materials": {
                        "screen": {"inputs": {"base_weight": 0, "specular_weight": 0, "emission_color": {"image": "picture"}, "emission_luminance": 1.0}},
                        "red": {"inputs": {"base_weight": 0, "specular_weight": 0, "emission_color": [1, 0, 0], "emission_luminance": 1.0}}
                    },
                    "images": {"picture": {"render": {"root": "ui", "resolution": [8, 8]}}},
                    "nodes": [
                        camera,
                        {"type": "mesh", "geometry": "quad", "materials": ["screen"]},
                        {
                            "name": "ui",
                            "composition": {"space": "2d", "viewBox": [0, 0, 8, 8]},
                            "children": [{
                                "name": "world",
                                "composition": {"space": "3d"},
                                "children": [
                                    inner_camera,
                                    {"type": "mesh", "geometry": "quad", "materials": ["red"]}
                                ]
                            }]
                        }
                    ]
                });
                let mut scene: vork_scene::Scene = vork_scene::v2::from_test_value(document)?;
                scene.render.settings = vork_scene::Settings::for_test_profile("std/path", Default::default());
                let _installed = renderer.install_with_options_boxed(scene, Path::new("."), Default::default())?;
                Ok(())
            })?
            .join()
            .expect("nested world install overflowed or panicked")
    }
}
