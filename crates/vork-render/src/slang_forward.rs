//! The Slang shader backend for built-in and programmed scenes (docs/design/shaders.md).
//! Geometry pipelines use the shader stages and specialization constants selected
//! for their role. Slang stages generated at install retain their native code in
//! the disk cache. Media link the same transport as resolve.
use crate::{
    disk_cache,
    forward_variant::{ForwardKey, METAL_TARGET, NATIVE_OPTIMIZATION, SLANG_FLAGS, SPIRV_TARGET, Stage},
    native, programs,
    pipelines::{GeometryKey, ProgramKernel, Role, try_init},
};
use anyhow::Context;
use std::{
    fs::{File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

/// Compiler inputs that outlive the frame which requested an optional path stage.
pub(crate) struct PathTarget {
    pub(crate) split_medium_leg: bool,
    supports_builtin_compute: bool,
    metal: bool,
    group_row: u32,
    disk_cache: disk_cache::Store,
    check_spirv_shape: bool,
}

impl PathTarget {
    pub(crate) fn supports_builtin_compute(r: &crate::Renderer) -> bool {
        Self::compute_width(&r.device) >= crate::passes::path::BUILTIN_SURFACE_WIDTH
    }

    pub(crate) fn compute_width(device: &wgpu::Device) -> u32 {
        let limits = device.limits();
        limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x)
    }

    pub(crate) fn new(r: &crate::Renderer) -> Self {
        Self { split_medium_leg: r.radv_aco_scratch_wrap, supports_builtin_compute: Self::supports_builtin_compute(r),
            metal: r.adapter_info.backend == wgpu::Backend::Metal,
            group_row: wgpu::Limits::default().max_compute_workgroups_per_dimension.min(r.device.limits().max_compute_workgroups_per_dimension),
            disk_cache: r.disk_cache.clone(), check_spirv_shape: r.noop() }
    }

    #[cfg(test)]
    pub(crate) fn for_loop_proof(r: &crate::Renderer) -> Self {
        Self { check_spirv_shape: false, ..Self::new(r) }
    }

    pub(crate) fn limit_group_row(&mut self, limit: u32) { self.group_row = self.group_row.min(limit); }

    /// A device-free target for comparing fixed engine keys.
    pub(crate) fn for_keys(metal: bool, supports_builtin_compute: bool, disk_cache: disk_cache::Store) -> Self {
        Self { split_medium_leg: false, supports_builtin_compute, metal, group_row: wgpu::Limits::default().max_compute_workgroups_per_dimension,
            disk_cache, check_spirv_shape: false }
    }
}

/// The Surface stage shades each path's closest hit.
pub(crate) const SURFACE_STAGE: u32 = 0;
/// The compile name of a stage's medium-leg callable (`PathStage::medium_leg_unit`).
const MEDIUM_LEG_MAIN: &str = "path_medium_leg";
/// Entries built from a path stage's raygen source and arguments.
fn path_stage_program(main: &str) -> bool {
    main == "path_raygen" || main == MEDIUM_LEG_MAIN
}
/// The closest-hit stage traverses straight rays.
pub(crate) const CLOSEST_STAGE: u32 = 2;
/// The shadow shading stage shades the blockers a shadow ray passes through.
pub(crate) const SHADOW_SHADING_STAGE: u32 = 12;

pub(crate) const MEDIUM_INTEGRATION_STAGE: u32 = 32;
pub(crate) const MEDIUM_LIGHT_SOURCES_STAGE: u32 = 35;

const BASE_SURFACE: &str = "-DVORK_BASE_SURFACE";
const NO_FIELD_SOURCE: &str = "-DVORK_NO_FIELD_SOURCE";

/// Surface variants in selector order, with their shader proposal loop bounds.
pub(crate) const SURFACE_VARIANTS: &[(&str, Option<&str>, Option<&str>)] = &[
    ("no-field", Some(NO_FIELD_SOURCE), Some("-DVORK_SURFACE_FAMILY_COUNT=3")),
    ("base", Some(BASE_SURFACE), Some("-DVORK_SURFACE_FAMILY_COUNT=4")),
    ("general", None, None),
];

/// Code a fixed path stage keeps only for scenes with one fact. Installation
/// drops it with `define` when the scene lacks the fact; exhaustive setup
/// prepares the stage again with the fact. Both read this table, so a new
/// specialization cannot change an installed key without changing setup.
pub(crate) struct StagePrune {
    stage: u32,
    define: &'static str,
    /// Whether the scene, or the stage's flight implementation, runs the code.
    needs: fn(&SlangScene, bool) -> bool,
    /// Give a setup scene the fact that keeps the code.
    pub(crate) keep: fn(&mut SlangScene),
}

pub(crate) const STAGE_PRUNES: [StagePrune; 5] = [
    // Deferred spectral response: glass dispersion, curves, pane connections,
    // photon caustics and propagated flight resolve wavelengths after shading.
    StagePrune { stage: SURFACE_STAGE, define: "-DVORK_NO_DEFERRED_SPECTRUM",
        needs: |scene, flight| flight || scene.dispersion_only || scene.native_curves
            || scene.pane_connection || scene.photon_bounds.is_some(),
        keep: |scene| scene.dispersion_only = true },
    // Stage 38 supplies every field and volume proposal consumed by Surface.
    StagePrune { stage: SURFACE_STAGE, define: NO_FIELD_SOURCE,
        needs: |scene, flight| flight || scene.dispersion_only || scene.pane_connection
            || scene.photon_bounds.is_some() || scene.path_field_sources
            || (!scene.native_curves && scene.surface_response == SurfaceResponse::Base),
        keep: |scene| scene.path_field_sources = true },
    // Implicit field hits.
    StagePrune { stage: SHADOW_SHADING_STAGE, define: "-DVORK_NO_IMPLICIT",
        needs: |scene, _| scene.path_fields, keep: |scene| scene.path_fields = true },
    // The studio rig's key and fill responses in lit receiver lighting. Only a
    // raster profile carries the rig; a path view has it only when a camera
    // program promotes one.
    StagePrune { stage: crate::passes::path::MARKER_RECORD_LIT, define: "-DVORK_NO_STUDIO_LIGHTING",
        needs: |scene, _| scene.studio_lighting, keep: |scene| scene.studio_lighting = true },
    // Clay previs samples each light at its centre; the same promotion rule applies.
    StagePrune { stage: crate::passes::path::MARKER_RECORD_LIT, define: "-DVORK_NO_CENTER_LIGHTING",
        needs: |scene, _| scene.center_lighting, keep: |scene| scene.center_lighting = true },
];

impl StagePrune {
    /// Whether building `stage` for this scene drops the code.
    pub(crate) fn applies(&self, scene: &SlangScene, stage: u32, flight: bool) -> bool {
        stage == self.stage && !(self.needs)(scene, flight)
    }
}

/// What a path stage build produces: native code, an offline check, or
/// (in tests) only the fixed engine's cache key and compiler arguments.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StageBuild { Code, Check, Installed, #[cfg(test)] Key }

/// Authored stage inputs selected by the installed camera bin plan. A single
/// primary uses its prebuilt program module. A group dispatches on the draw tag.
#[derive(Clone, Default)]
pub(crate) struct CameraConsumers {
    pub(crate) primary_transparent: Option<bool>,
    pub(crate) table: Option<Arc<programs::Native>>,
    pub(crate) primary: Option<Arc<programs::Native>>,
    pub(crate) casters: Option<Arc<programs::Native>>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum SurfaceResponse {
    #[default]
    Full,
    NoFilm,
    Base,
}

impl SurfaceResponse {
    pub(crate) fn no_film(self) -> bool { self != Self::Full }
}

/// What a scene adds to the Slang modules: its material programs and its named
/// geometry attributes (VORK_ATTRIBUTES; then the stages carrying full varyings
/// compile at install too), and the shared mesh-medium transport.
#[derive(Clone, Default)]
pub(crate) struct SlangScene {
    pub(crate) preparation_program: Option<String>,
    pub(crate) setup_lit_direction: bool,
    /// No lamp, emitting mesh or field reaches Surface: only the environment
    /// is sampled there. The lamp count otherwise is a runtime choice.
    pub(crate) no_local_surface_sources: bool,
    /// The installed lamp plan fits the flat CDF. Only the scene's background
    /// direct Surface reads it; setup recipes keep the runtime lamp class.
    pub(crate) flat_surface_lamps: bool,
    pub(crate) probe_table_attributes: bool,
    /// At least one drawn built-in surface reads a named material tap.
    pub(crate) camera_table_attributes: bool,
    pub(crate) object_grey: bool,
    pub(crate) base_color_emission: bool,
    pub(crate) studio_lighting: bool,
    /// Some view samples analytic lights at their centre (clay previs).
    pub(crate) center_lighting: bool,
    pub(crate) queued: bool,
    /// Whether the installed lights use narrow area emission. Shared raster
    /// registries carry no installed-light proof.
    pub(crate) area_spread: Option<bool>,
    pub(crate) photon_bounds: Option<[f32;4]>,
    pub(crate) batch_shadow_domains:bool,
    pub(crate) revision_files: vork_slang::RevisionFiles,
    pub(crate) installed_inputs: Option<Arc<Mutex<vork_slang::InstalledInputs>>>,
    pub(crate) program_trace: bool,
    pub(crate) propagation: Option<crate::propagation::Native>,
    pub(crate) camera: Option<Arc<crate::camera_program::Native>>,
    pub(crate) environment: Option<crate::environment_program::Primary>,
    pub(crate) programs: Option<Arc<programs::Native>>,
    pub(crate) camera_consumers: std::collections::HashMap<crate::pipelines::ShadeStage, CameraConsumers>,
    pub(crate) attributes: u32,
    pub(crate) hit_attribute_table: bool,
    pub(crate) textures: u32,
    pub(crate) samplers: u32,
    pub(crate) aov_count: usize,
    pub(crate) ray_refraction: bool,
    pub(crate) connection_transmission: bool,
    pub(crate) pane_connection: bool,
    /// Installed coverage proof, shared by table, imported and program materials.
    pub(crate) surface_coverage: bool,
    pub(crate) ranked_coverage: bool,
    pub(crate) attribute_coverage: bool,
    pub(crate) evaluated_coverage: bool,
    pub(crate) shadow_capacity: u32,
    pub(crate) no_shadow_containment: bool,
    /// Installed geometry contains no point domains; omit compact hit decoding.
    pub(crate) no_points: bool,
    pub(crate) procedural_hits: bool,
    pub(crate) native_curves: bool,
    pub(crate) mesh_surface_calls: bool,
    pub(crate) no_boundary_transactions: bool,
    /// All installed closures have specular_weight == 1, including program outputs.
    pub(crate) unit_ior: bool,
    /// All possible transmitting closures have unit weight; opaque weights do not occupy media.
    pub(crate) unit_boundary_ior: bool,
    /// No installed record uses glTF boundary tint semantics.
    pub(crate) no_gltf_tint: bool,
    pub(crate) gltf_dielectric_specular: bool,
    /// No installed material can produce film, including secondary ray hits.
    pub(crate) surface_response: SurfaceResponse,
    /// One-based callable slots reached by ordinary, uncached material evaluation.
    pub(crate) direct_surface_slots: Vec<usize>,
    pub(crate) setup_catalogue: bool,
    /// Whether a reachable material record can call an authored surface. Before records
    /// are available the compiler conservatively uses the supplied material bank.
    pub(crate) surface_calls: Option<bool>,
    /// The irradiance volume (probes.slang) replaces world diffuse light.
    pub(crate) probes: bool,
    /// Raster physical-fibre resources participate in pipeline layout identity.
    pub(crate) fibre: bool,
    pub(crate) denoise: bool,
    pub(crate) no_spatial_lighting: bool,
    pub(crate) centroid_composition: bool,
    pub(crate) opaque_camera_slots: bool,
    pub(crate) opaque_camera_composition: bool,
    pub(crate) field_controls: bool,
    pub(crate) path_fields: bool,
    pub(crate) path_field_sources: bool,
    pub(crate) dispersion_only: bool,
    pub(crate) triangle_flight: bool,
    pub(crate) native_triangle_closest: bool,
    pub(crate) opaque_transport_surfaces: bool,
    pub(crate) shared_lamp_hits: bool,
    pub(crate) closest_filter_programs: std::collections::BTreeSet<u32>,
    /// Software raster interpolation must use the retained surface point before depth tests.
    pub(crate) software_raster: bool,
    pub(crate) approximate_field_boundaries: bool,
    pub(crate) medium: Option<Arc<crate::medium::Native>>,
}

/// Input selection for shader compilation. Only the general compute kernels
/// also select a pipeline recipe.
#[derive(Clone, Copy)]
enum ShaderInputs {
    General(Option<ProgramKernel>),
    StagedPath { medium_bounds: Option<u32> },
    PathMediumCallable { motion_grids: bool, dense_grids_only: bool },
    PathEnvironment,
}

#[derive(Clone, Copy)]
struct EntryPrograms<'a> {
    table: Option<&'a programs::Native>,
    primary: Option<&'a programs::Native>,
    casters: Option<&'a programs::Native>,
}

impl<'a> EntryPrograms<'a> {
    fn camera(self) -> Option<&'a programs::Native> {
        self.primary.or(self.table.filter(|_| self.casters.is_none()))
    }
}

fn screen_camera_evaluator(kernel: Option<crate::pipelines::ProgramKernel>) -> bool {
    use crate::pipelines::{ProgramKernel, ShadeStage};
    matches!(kernel, Some(ProgramKernel::Decoupled {
        stage: ShadeStage::EvaluateProgram(_) | ShadeStage::Evaluate | ShadeStage::EvaluateOpaque, ..
    }))
}

// Release catalogues and scene installs can request the same cold input.
fn path_compile_lock(path: &Path) -> Arc<Mutex<()>> {
    type Locks = std::collections::HashMap<PathBuf, std::sync::Weak<Mutex<()>>>;
    static LOCKS: std::sync::LazyLock<Mutex<Locks>> = std::sync::LazyLock::new(Default::default);
    let mut locks = LOCKS.lock().unwrap();
    if let Some(lock) = locks.get(path).and_then(std::sync::Weak::upgrade) {
        return lock;
    }
    locks.retain(|_, lock| lock.strong_count() > 0);
    let lock = Arc::new(Mutex::new(()));
    locks.insert(path.to_owned(), Arc::downgrade(&lock));
    lock
}

type PathStageTrace = (PathBuf, Mutex<Option<File>>);
static PATH_STAGE_TRACE: OnceLock<Option<PathStageTrace>> = OnceLock::new();

pub(crate) fn finish_path_stage_trace() {
    // Only the process whose stages initialized the sink can complete it.
    // The render supervisor must never open a new sink over a failed trace.
    if PATH_STAGE_TRACE.get().is_some() {
        path_stage_event(|| serde_json::json!({"event": "path_stage_trace_complete"}));
    }
}

fn path_stage_event(event: impl FnOnce() -> serde_json::Value) {
    let Some((path, file)) = PATH_STAGE_TRACE.get_or_init(|| {
        let path = PathBuf::from(std::env::var_os("VORK_PATH_STAGE_EVENTS")?);
        match OpenOptions::new().create(true).append(true).open(&path) {
            Ok(file) => Some((path, Mutex::new(Some(file)))),
            Err(error) => {
                let _ = writeln!(std::io::stderr(), "warning: could not open path stage trace {}: {error}", path.display());
                None
            }
        }
    }) else { return };
    let mut file = file.lock().unwrap();
    if let Some(stream) = file.as_mut() {
        let line = format!("{}\n", event());
        if let Err(error) = stream.write_all(line.as_bytes()) {
            let _ = writeln!(std::io::stderr(), "warning: could not write path stage trace {}: {error}", path.display());
            *file = None;
        }
    }
}

impl SlangScene {
    /// Straight camera escapes keep their original direction and observer through
    /// null coverage. Evaluate that radiance separately from reusable transport.
    /// Authored propagation can bend the escape and evaluates it in transport.
    pub(crate) fn path_environment_prepass(&self)->bool {
        self.environment.as_ref().is_some_and(|e|e.constant_camera.is_none()) && self.propagation.is_none()
    }

    /// Kernels that see the environment program along camera rays: raster
    /// composition, the straight-ray prepass, and propagated path escapes. Material
    /// evaluation keeps its shipped executables; its world-unlinked glass
    /// estimate reads the retained camera layer (environment.md).
    fn camera_environment(&self, inputs: ShaderInputs) -> Option<&crate::environment_program::Primary> {
        self.environment.as_ref().filter(|_| match inputs {
            ShaderInputs::StagedPath { .. } => self.propagation.is_some(),
            ShaderInputs::PathEnvironment => true,
            ShaderInputs::General(Some(ProgramKernel::Decoupled { stage, .. })) =>
                stage == crate::pipelines::ShadeStage::Compose,
            _ => false,
        })
    }

    /// Owning-cell admission only changes kernels that can encounter implicit fields.
    pub(crate) fn approximate_field_admission(&self) -> bool {
        self.field_controls && self.approximate_field_boundaries
    }

    #[cfg(test)]
    pub(crate) fn test_entry_inputs(&self,main:&str,entry:(&str,&str),kernel:Option<crate::pipelines::ProgramKernel>)->(Vec<String>,blake3::Hash) {
        self.test_shader_inputs(main, entry, ShaderInputs::General(kernel))
    }

    #[cfg(test)]
    fn test_shader_inputs(&self, main: &str, entry: (&str, &str), inputs: ShaderInputs) -> (Vec<String>, blake3::Hash) {
        self.with_entry_inputs(false,false,false,main,None,entry,inputs,None,|modules,args,_,_,transforms| {
            let mut hash=transforms.prefix((0,0,0));
            // This test fingerprint observes the actual assembled request. Runtime
            // keys use Slang's validated import closure rather than the full module list.
            for part in modules.iter().flat_map(|(name,source)|[*name,*source]).chain(args.iter().copied()) {
                hash.update(&(part.len() as u64).to_le_bytes());hash.update(part.as_bytes());
            }
            (args.iter().map(|arg|(*arg).to_owned()).collect(),hash.finalize())
        })
    }

    /// Assemble the exact request consumed by native compilation and cache lookup.
    /// Keep policy decisions here; pipeline identities must not reinterpret scene flags.
    #[allow(clippy::too_many_arguments)]
    fn with_entry_inputs<T>(
        &self, metal:bool, ray_shadows:bool, msaa:bool,
        main:&str, text:Option<&str>, entry:(&str,&str),
        inputs:ShaderInputs, program:Option<u32>,
        consume:impl FnOnce(&[(&str,&str)],&[&str],&std::collections::BTreeMap<String,Vec<u8>>,&[vork_slang::InputIdentity],EntryTransforms)->T,
    )->T {
        let _revision = self.revision_files.enter();
        let _host = self.installed_inputs.as_ref().and_then(|inputs| inputs.lock().unwrap().host.enter_worker());
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let (_, target, flags) = if metal {
            METAL_TARGET
        } else {
            SPIRV_TARGET
        };
        let kernel = match inputs { ShaderInputs::General(kernel) => kernel, _ => None };
        let compose = matches!(kernel, Some(ProgramKernel::Decoupled { stage: ShadeStage::Compose, .. }));
        let staged_path = matches!(inputs, ShaderInputs::StagedPath { .. });
        let path_environment = matches!(inputs, ShaderInputs::PathEnvironment);
        let path_inputs = staged_path || path_environment;
        let clay_geometry = self.object_grey && program.is_none()
            && matches!(main, "depth" | "decoupled_visibility" | "scene_controls");
        let selection = if path_environment || clay_geometry {
            EntryPrograms { table: None, primary: None, casters: None }
        } else {
            self.entry_programs(kernel, program, ray_shadows)
        };
        let EntryPrograms {table: all_programs, primary, casters} = selection;
        let programs = selection.camera();
        let medium_bounds = match inputs { ShaderInputs::StagedPath { medium_bounds } => medium_bounds, _ => None };
        let path_medium = medium_bounds.map(|_| self.medium.as_ref().expect("installed path medium"));
        let medium_callable = matches!(inputs, ShaderInputs::PathMediumCallable { .. });
        let mut kernel_defines = vec![format!("-DVORK_AOV_COUNT={}", self.aov_count)];
        // Composition reads retained shading results. It does not trace
        // shadow connections or decode their candidates.
        if !compose {
            kernel_defines.push(format!("-DVORK_SHADOW_CAPACITY={}", self.shadow_capacity));
        }
        if !metal && main == "path_material" {
            kernel_defines.push("-DVORK_PATH_MATERIAL_COLORS".into());
        }
        if let Some(flag) = crate::forward_variant::raster_film_flag(main, Some(entry.0)) {
            kernel_defines.push(flag.into());
        }
        if self.object_grey && !path_inputs {
            kernel_defines.push("-DVORK_OBJECT_GREY".into());
        }
        if self.base_color_emission && !path_inputs {
            kernel_defines.push("-DVORK_SKIP_LIT".into());
        }
        if programs.is_some() {
            let outputs: &[&str] = match (main, entry.0) {
                ("program_depth", "depth_fs" | "masked_fs") =>
                    &["-DVORK_SELECT_OUTPUTS", "-DVORK_READ_geometry_opacity"],
                _ if self.object_grey && !path_inputs =>
                    &["-DVORK_SELECT_OUTPUTS", "-DVORK_READ_geometry_opacity"],
                _ if self.base_color_emission && !path_inputs =>
                    &["-DVORK_SELECT_OUTPUTS", "-DVORK_READ_base_color", "-DVORK_READ_emission_color", "-DVORK_READ_emission_luminance", "-DVORK_READ_geometry_opacity"],
                // pack_response consumes reflected and diffuse response, roughness
                // and normal. Emission contributes only to the discarded radiance.
                (_, "controls_fs" | "transparent_controls_fs") =>
                    &["-DVORK_SKIP_emission_color", "-DVORK_SKIP_emission_luminance"],
                _ => &[],
            };
            kernel_defines.extend(outputs.iter().map(|flag| (*flag).to_owned()));
        }
        if self.approximate_field_admission() && !staged_path {
            kernel_defines.push("-DVORK_APPROXIMATE_FIELD_ADMISSION".into());
        }
        if self.batch_shadow_domains {kernel_defines.push("-DVORK_BATCH_SHADOW_DOMAINS".into());}
        if path_stage_program(main) && self.queued && self.batch_shadow_domains {
            kernel_defines.push("-DVORK_STAGED_CAMERA".into());
        }
        if self.queued {
            kernel_defines.push("-DVORK_QUEUED_PATH".into());
        }
        // Reconstruct named inputs on demand from the immutable hit buffers.
        let raster_hit_attributes = (1..=4).contains(&self.attributes)
            && !self.field_controls && !self.procedural_hits
            // A shadow candidate can change the current hit before a later lighting
            // stage or lobe evaluates the original receiver again.
            // With multiple evaluators, reloading vertices in each material body
            // costs more than interpolating the shared hit once before dispatch.
            && self.programs.as_ref().is_none_or(|p| {
                p.camera.len() <= 1 && !p.capabilities.lit && !p.capabilities.lobes
            })
            && matches!(main, "gi_programs" | "reflections_programs" | "probe_programs");
        let camera_attribute_table = kernel.is_some_and(|kernel| self.packed_camera_attributes(kernel))
            && !self.software_raster && !self.field_controls;
        if self.hit_attribute_table || raster_hit_attributes || camera_attribute_table {
            kernel_defines.push("-DVORK_HIT_ATTRIBUTE_TABLE".into());
        }
        if camera_attribute_table {
            kernel_defines.push("-DVORK_CAMERA_ATTRIBUTE_TABLE".into());
        }
        if metal && matches!(kernel, Some(ProgramKernel::Decoupled { .. })) {
            kernel_defines.push(format!("-D{}", crate::camera_native::HIT_REGISTER_DEFINE));
        }
        if self.mesh_surface_calls {kernel_defines.push("-DVORK_MESH_SURFACE_CALLS".into());}
        if self.no_spatial_lighting && matches!(kernel,Some(ProgramKernel::Decoupled {..} | ProgramKernel::Reflections {..})) {
            kernel_defines.push("-DVORK_NO_SPATIAL_LIGHTING".into());
        }
        if self.software_raster {kernel_defines.push("-DVORK_SOFTWARE_RASTER".into());}
        if self.program_trace {kernel_defines.push("-DVORK_PROGRAM_TRACE".into());}
        if self.program_trace && ((main=="program_depth" && entry.0=="masked_fs") || (self.software_raster && (matches!(main,"depth"|"decoupled_visibility"|"program_depth") || matches!(entry.0,"controls_fs"|"transparent_controls_fs")))) {
            kernel_defines.push("-DVORK_RAY_BINDING_GROUP=4".into());
            if metal {
                // Global/material buffers, fragment storage, and four fragment
                // geometry buffers precede visibility's retained shadow group.
                kernel_defines.extend(["-DVORK_RAY_SCENE_REGISTER=t17","-DVORK_RAY_ALPHA_REGISTER=t18","-DVORK_RAY_HITS_REGISTER=b19"].map(str::to_owned));
            }
        }
        if !self.field_controls && !staged_path {kernel_defines.push("-DVORK_NO_IMPLICIT".into());}
        if self.queued {kernel_defines.push("-DVORK_FIELD_OUTLINE".into());}
        if self.unit_ior {kernel_defines.push("-DVORK_UNIT_IOR".into());}
        if self.unit_boundary_ior {kernel_defines.push("-DVORK_UNIT_BOUNDARY_IOR".into());}
        if self.no_gltf_tint {kernel_defines.push("-DVORK_NO_GLTF_TINT".into());}
        if self.no_points {kernel_defines.push("-DVORK_NO_POINTS".into());}
        if self.native_curves {
            kernel_defines.push("-DVORK_NATIVE_CURVES".into());
            if metal { kernel_defines.push("-DVORK_METAL_CURVES".into()); }
        } else {
            // Curve hit records exist only for curve draws (rt::hit_record).
            kernel_defines.push("-DVORK_NO_CURVES".into());
        }
        if !self.procedural_hits {kernel_defines.push("-DVORK_NO_PROCEDURAL_HITS".into());}
        if !compose && self.no_shadow_containment {kernel_defines.push("-DVORK_NO_SHADOW_CONTAINMENT".into());}
        if self.no_boundary_transactions && staged_path {kernel_defines.push("-DVORK_NO_BOUNDARY_TRANSACTIONS".into());}
        if !compose && !self.connection_transmission {kernel_defines.push("-DVORK_NO_CONNECTION_TRANSMISSION".into());}
        // Medium kernels already have their own outlining policy. Combining it
        // with field outlining makes the NVIDIA driver expand nested closures.
        if self.field_controls && self.medium.is_none() {kernel_defines.push("-DVORK_FIELD_OUTLINE".into());}
        if self.field_controls && matches!(entry.0,"controls_fs"|"transparent_controls_fs") {kernel_defines.push("-DVORK_IMPLICIT_CONTROLS".into());}
        #[cfg(any(test, feature="test-support"))]
        if staged_path {
            if let Ok(mode)=std::env::var("VORK_TEST_POISON_PATH_SAMPLE") {
                kernel_defines.push(format!("-DVORK_TEST_POISON_PATH_SAMPLE={}",if mode=="all" {2}else{1}));
            }
        }
        if let ShaderInputs::PathMediumCallable { motion_grids: true, dense_grids_only } = inputs {
            kernel_defines.push("-DVORK_VOLUME_MOTION=1".into());
            if dense_grids_only {
                kernel_defines.push("-DVORK_DENSE_GRIDS_ONLY=1".into());
            }
        }
        if let Some((count, native)) = medium_bounds.zip(path_medium) {
            if native.spatial_majorants {kernel_defines.push("-DVORK_SPATIAL_MAJORANTS".to_owned());}
            if native.local_lights {kernel_defines.push("-DVORK_MEDIUM_LOCAL_LIGHTS".into());}
            if native.punctual_lights {kernel_defines.push("-DVORK_MEDIUM_PUNCTUAL_LIGHTS".into());}
            if native.opaque_views {kernel_defines.push("-DVORK_OPAQUE_MEDIA_VIEWS".to_owned());}
            if native.convex {
                kernel_defines.push("-DVORK_MEDIUM_CONVEX".to_owned());
            }
            if let Some(limit)=native.work_limit {kernel_defines.push(format!("-DVORK_MEDIUM_WORK_LIMIT={limit}"));}
            if native.dense_grids_only {kernel_defines.push("-DVORK_DENSE_GRIDS_ONLY=1".to_owned());}
            if native.motion_grids {kernel_defines.push("-DVORK_VOLUME_MOTION=1".into());}
            if !native.homogeneous && !native.emission_free {kernel_defines.push("-DVORK_MEDIUM_EMISSION".to_owned());}
            if !native.homogeneous && native.finite_analytic && native.scattering_free && native.emission_free {kernel_defines.push("-DVORK_MEDIUM_ABSORPTION_ONLY".to_owned());}
            kernel_defines.extend(["-DVORK_PATH_MEDIA".to_owned(),format!("-DVORK_PATH_MEDIUM_BOUNDS={count}"),format!("-DVORK_PATH_HETEROGENEOUS={}",u8::from(!native.homogeneous))]);
        }
        // Secondary hits can reach every installed material. The same union
        // used by camera evaluators proves the shared film response absent.
        if self.surface_response.no_film()
            && matches!(kernel, Some(ProgramKernel::Gi { .. } | ProgramKernel::Reflections { .. }))
        {
            kernel_defines.push("-DVORK_NO_FILM".into());
        }
        if let Some(ProgramKernel::Decoupled {stage,features,boundaries,..})=kernel {
            if self.surface_response.no_film() && (stage.table() || matches!(stage,ShadeStage::EvaluateProgram(_))) {
                kernel_defines.push("-DVORK_NO_FILM".into());
            }
            kernel_defines.extend(crate::camera_native::COMPILER_FLAGS.iter().map(|flag|(*flag).to_owned()));
            kernel_defines.push(format!("-DVORK_REFRACTION_BOUNDARIES={boundaries}"));
            kernel_defines.push("-DVORK_CAMERA_SPLIT".into());
            if stage==ShadeStage::Compose {
                kernel_defines.push("-DVORK_COMPOSE_STORED".into());
                if self.ranked_coverage {
                    kernel_defines.push("-DVORK_RANKED_COVERAGE".into());
                }
                if self.opaque_camera_composition {
                    kernel_defines.push("-DVORK_CAMERA_OPAQUE_SLOTS".into());
                }
            }
            if self.opaque_camera_slots && matches!(stage, ShadeStage::Classify | ShadeStage::Scatter) {
                kernel_defines.push("-DVORK_CAMERA_OPAQUE_SLOTS".into());
            }
            if features & crate::forward_variant::FEATURE_RECEIVER_DIFFUSION!=0 {kernel_defines.push("-DVORK_RECEIVER_DIFFUSION".into());}
            if matches!(stage,ShadeStage::Index|ShadeStage::Classify|ShadeStage::Prefix|ShadeStage::Scatter) {kernel_defines.push("-DVORK_CAMERA_CLASSIFY".into());}
            if stage==ShadeStage::Compose {kernel_defines.push(NATIVE_OPTIMIZATION.to_owned());}
            if stage==ShadeStage::Compose && msaa {kernel_defines.push("-DVORK_RASTER_MSAA".into());}
        }

        // Bound secondary material graphs at every quality. Keep O2 draft-only:
        // changing optimization changes final secondary sample results.
        let secondary_kernel = matches!(kernel, Some(ProgramKernel::Gi {..} | ProgramKernel::Reflections {..}));
        // Authored Metal hit kernels already have scene-specific cache keys.
        // Apply installed scene facts without making a new fixed recipe.
        let authored_metal_secondary = metal && secondary_kernel && programs.is_some();
        let vulkan_lighting = !metal && (secondary_kernel || screen_camera_evaluator(kernel));
        if (authored_metal_secondary || vulkan_lighting) && self.area_spread == Some(false) {
            kernel_defines.push("-DVORK_NO_AREA_SPREAD".into());
        }
        if secondary_kernel && (!metal || authored_metal_secondary) && !self.studio_lighting {
            kernel_defines.push("-DVORK_NO_STUDIO_LIGHTING".into());
        }
        let surface_outlining = !metal && !self.field_controls && self.medium.is_none() && secondary_kernel;
        // Camera kernels otherwise duplicate the implicit grid walk at every
        // classify/evaluate call site. Keep their existing Slang boundaries.
        let camera_outlining = !metal && matches!(kernel, Some(ProgramKernel::Decoupled {..}));
        let camera_dispatch_outlining = camera_outlining && self.medium.is_none()
            && self.ray_refraction && casters.is_none()
            && matches!(kernel,Some(ProgramKernel::Decoupled {
                stage:ShadeStage::Evaluate | ShadeStage::EvaluateProgram(_), boundaries:1.., ..
            }));
        // Retain one surface-lighting body through Slang for camera receivers
        // too. For implicit refraction, keep that boundary through native
        // compilation like the field walk and material dispatch.
        let camera_surface_outlining = camera_outlining && self.medium.is_none()
            && (!self.field_controls || camera_dispatch_outlining)
            && matches!(kernel, Some(ProgramKernel::Decoupled {stage,..}) if stage.table() || matches!(stage,ShadeStage::EvaluateProgram(_)));
        if surface_outlining || camera_surface_outlining {kernel_defines.push("-DVORK_SURFACE_SLANG_OUTLINE".into());}
        let transport_outlining = path_inputs
            || surface_outlining;
        if transport_outlining || medium_callable {
            if !metal && (staged_path || medium_callable) {
                // Slang 2026.21 only appends -Xspirv-opt flags to its preset.
                // Select the empty preset to omit O2's early local promotion
                // and keep its later ssa-rewrite. SPIRV-Tools has no such preset.
                kernel_defines.push("-O0".into());
                for pass in include_str!("path_spirv_opt.txt").split_whitespace() {
                    kernel_defines.push("-Xspirv-opt".into());
                    kernel_defines.push(pass.into());
                }
            } else if path_inputs || medium_callable {
                kernel_defines.push(NATIVE_OPTIMIZATION.to_owned());
            }
        }
        if transport_outlining {
            kernel_defines.push("-DVORK_PATH_SLANG_OUTLINE".into());
        }
        if path_medium.is_some() || medium_callable {
            kernel_defines.extend(vork_slang::MEDIUM_FP_FLAGS.map(str::to_owned));
        }
        let mut program_modules = programs.map_or_else(Vec::new, |p| p.modules.clone());
        if staged_path {
            if let Some(p)=&self.propagation {
                kernel_defines.push("-DVORK_PROPAGATION".into());
                for module in &p.modules {
                    if !program_modules.iter().any(|(name,_)|name==&module.0) {program_modules.push(module.clone());}
                }
            }
        }
        let camera = self.camera.as_ref().filter(|_| path_inputs);
        if let Some(camera) = camera {
            kernel_defines.push("-DVORK_LIGHT_PATHS".into());
            for module in &camera.modules {
                if !program_modules.iter().any(|(name,_)|name==&module.0) {program_modules.push(module.clone());}
            }
        }

        if let Some(environment)=self.camera_environment(inputs) {
            kernel_defines.push("-DVORK_CAMERA_ENVIRONMENT".into());
            for module in &environment.modules {
                if !program_modules.iter().any(|(name,_)|name==&module.0) {program_modules.push(module.clone());}
            }
        }
        let full_candidates = self.full_candidate_inputs(all_programs.is_some_and(|p|p.capabilities.coverage || self.fibre));
        // Screen evaluators have no refraction transport. Their only secondary
        // consumer is a shadow candidate reaching a planned caster.
        let screen=!self.ray_refraction && screen_camera_evaluator(kernel);
        let secondary=entry.1=="compute" && !compose && !(screen && casters.is_none())
            && (self.ray_refraction || ray_shadows && full_candidates);
        // A secondary hit may call the same material under a different key.
        // Only an exclusively primary evaluator inherits the camera key's reads.
        if !secondary && !self.program_trace && primary.is_some() {
            if let Some(ProgramKernel::Decoupled { stage: ShadeStage::EvaluateProgram(_), features, .. }) = kernel {
                use crate::forward_variant::*;
                if features & FEATURE_SPECIALIZED != 0 {
                    // surface_response overwrites these outputs before any consumer
                    // sees them. The program can still read them to compute live fields.
                    for (feature, field) in [
                        (FEATURE_COAT, "coat_weight"),
                        (FEATURE_FUZZ, "fuzz_weight"),
                        (FEATURE_TINT, "specular_color"),
                        (FEATURE_ANISOTROPY, "specular_roughness_anisotropy"),
                        (FEATURE_COAT_ANISOTROPY, "coat_roughness_anisotropy"),
                        (FEATURE_FILM, "thin_film_weight"),
                        (FEATURE_WEIGHTED_IOR, "specular_weight"),
                    ] {
                        if features & feature == 0 {
                            kernel_defines.push(format!("-DVORK_SKIP_{field}"));
                        }
                    }
                }
            }
        }
        let extra_programs = casters.or(all_programs.filter(|_| primary.is_some() && secondary));
        // Keep the source of the lighting loops identical for entries without
        // a retained reader. Specializing a wider function later changed
        // Slang's inlining decisions even when it removed all ranking work.
        if (path_inputs || !self.base_color_emission) && [programs, extra_programs]
            .into_iter().flatten().any(|p| p.capabilities.lit_reads_direction)
        {
            kernel_defines.push("-DVORK_LIT_DIRECTION".into());
        }
        if let Some(extra) = extra_programs {
            for module in &extra.modules {
                if let Some(existing)=program_modules.iter_mut().find(|(name,_)|name==&module.0) {*existing=module.clone();} else {program_modules.push(module.clone());}
            }
        }
        if camera_dispatch_outlining {
            // Lighting and the dielectric walk call the same tag switches.
            // Use their existing value ABI to keep one copy through Slang.
            // Implicit field kernels also keep those calls outlined for the driver.
            for (name, source) in &mut program_modules {
                if matches!(name.as_str(), "program_dispatch" | "lobe_dispatch" | "hair_dispatch"
                    | "primary_program_dispatch" | "primary_lobe_dispatch" | "primary_hair_dispatch") {
                    source.insert_str(0, "#define VORK_PATH_SLANG_OUTLINE\n");
                }
            }
        }
        // Secondary camera transport already receives CameraPrograms as P.
        // Shadow/probe candidate callbacks still import their shared dispatcher.
        let medium_sources=self.medium.as_ref().is_some_and(|m|m.mesh_sources);
        // Screen evaluators link no secondary material (#3723), but their ray
        // shadow candidates still read blocker attributes, transmission colour and the
        // absorption of the domain a connection starts in. That route reads the
        // installed hit tables through NoPrograms: the dispatcher stays out and
        // authored casters keep their table records.
        let screen_candidates=entry.1=="compute" && !self.ray_refraction && screen_camera_evaluator(kernel)
            && ray_shadows && self.full_candidate_inputs(false);
        let program_coverage=screen_candidates || secondary && ray_shadows && (medium_sources || full_candidates);
        if let Some(p)=all_programs.filter(|_|program_coverage) {
            let p=casters.unwrap_or_else(|| if !self.connection_transmission && !medium_sources {p.for_coverage()} else {p});
            program_modules.push(("scene_programs".into(),p.code.replace("struct Programs :","struct ScenePrograms :")));
        }
        if program_coverage && all_programs.is_none() {
            program_modules.push(("scene_programs".into(), "import surface; typedef NoPrograms ScenePrograms;".into()));
        }
        if let Some(native)=path_medium {
            if programs.is_none() {program_modules.extend(programs::abi().native_modules());}
            program_modules.extend(native.modules.clone());
            program_modules.push(("path_medium_scene".into(),format!("import frame;\n{}",native.point)));
        }
        let camera_without_attributes = camera_attribute_table
            || kernel.is_some_and(|kernel| self.camera_without_attributes(kernel, ray_shadows));
        let attributes = if raster_hit_attributes || camera_without_attributes
            || (main == "decoupled_visibility" && matches!(entry.0, "fs" | "single_fs")) {
            0
        } else {
            self.attributes
        };
        let define = format!("-DVORK_ATTRIBUTES={attributes}");
        // Controls do not produce lighting; only compute consumers read probes.
        let probes = self.probes && entry.1 == "compute";
        // Secondary compute kernels own group 2; decoupled colour shares the
        // raster shadow group and reads the volume after its shadow entries.
        let fibre = self.fibre && main == "decoupled_programs";
        let fibre_binding="-DVORK_FIBRE_BINDING=4";
        let probe_binding = format!("-DVORK_PROBE_BINDING={}", if main == "decoupled_programs" { 9 } else { 0 });
        // Decoupled frame, sampling and record buffers precede probes.
        let probe_register: Option<u32> = if metal && probes {
            match main { "decoupled_programs" => Some(16), _ => None }
        } else {None};
        let denoise=self.denoise && matches!(entry.0,"controls_fs"|"transparent_controls_fs");
        let mut modules = native::SOURCES.to_vec();
        for (name, source) in &program_modules {
            if let Some(module)=modules.iter_mut().find(|(n,_)|*n==name) {*module=(name,source);} else {modules.push((name,source));}
        }
        if let Some(text) = text {
            modules.push((main, text));
        }
        let dependencies = if casters.is_some() {primary} else if secondary {all_programs} else {programs};
        let mut include: Vec<String> = dependencies
            .map_or(&[][..], |p| &p.include[..])
            .iter()
            .map(|d| d.display().to_string())
            .collect();
        if let Some(casters) = casters {
            include.extend(casters.include.iter().map(|p|p.display().to_string()));
            include.sort();
            include.dedup();
        }
        if let Some(environment)=self.camera_environment(inputs) {include.extend(environment.include.iter().map(|p|p.display().to_string()));}
        if let Some(p)=&self.propagation {include.extend(p.include.iter().map(|p|p.display().to_string()));}
        if let Some(camera)=&self.camera {include.extend(camera.include.iter().map(|p|p.display().to_string()));}
        if let Some(native)=path_medium {include.extend(native.includes.iter().map(|p|p.display().to_string()));}
        let query_defines:Vec<_> = if metal && entry.1=="vertex" {
            vec!["-DVORK_MATERIAL_WORDS_REGISTER=t3","-DVORK_FRAME_LIGHTS_REGISTER=t30","-DVORK_FRAME_CLUSTERS_REGISTER=b29","-DVORK_POINT_WORDS_REGISTER=t2"]
        }else{Vec::new()};
        let kernel_module = match main {
            "gi_programs" => "gi_ray",
            "reflections_programs" => "reflections_hits", "probe_programs" => "probe_update",
            _ => "",
        };
        let mut native_registers = if metal {
            crate::forward_variant::hit_kernel_registers(kernel_module,
                main == "probe_programs" || (self.probes && matches!(main,"gi_programs"|"reflections_programs")))
        } else {Vec::new()};
        if metal && matches!(main, "path_raygen"|"path_coverage"|"path_material"|"path_camera_unit"|"path_environment_unit"|"path_propagation_unit") {
            native_registers=crate::forward_variant::hit_kernel_registers("path",false);
        }
        if let Some(first) = probe_register {
            native_registers.extend(crate::forward_variant::probe_registers(first));
        }
        let args: Vec<&str> = ["-target", target]
            .into_iter()
            .chain(SLANG_FLAGS.iter().copied())
            .chain(flags.iter().copied())
            .chain(native_registers.iter().map(String::as_str))
            .chain(program_coverage.then_some("-DVORK_PROGRAM_COVERAGE"))
            .chain(self.attribute_coverage.then_some("-DVORK_ATTRIBUTE_COVERAGE"))
            .chain(self.evaluated_coverage.then_some("-DVORK_EVALUATED_COVERAGE"))
            .chain(kernel_defines.iter().map(String::as_str))
            .chain(query_defines.iter().copied())

            .chain((ray_shadows || (main=="decoupled_programs" && self.ray_refraction && casters.is_none())).then_some("-DVORK_RAY_BINDINGS"))
            .chain((main=="decoupled_programs" && self.ray_refraction && casters.is_none()).then_some("-DVORK_RAY_REFRACTION"))
            .chain(denoise.then_some("-DVORK_DENOISE"))
            .chain(probes.then_some("-DVORK_PROBES"))
            .chain(fibre.then_some("-DVORK_FIBRE"))
            .chain(fibre.then_some(fibre_binding))
            .chain(probes.then_some(probe_binding.as_str()))
            .chain((self.attributes > 0 && !camera_without_attributes).then_some(define.as_str()))
            // Metal takes no array as a stage input: stream.slang then declares
            // the attributes after the eighth as separate members.
            .chain((metal && attributes > 8).then_some("-DVORK_STAGE_SCALARS"))
            .chain(include.iter().flat_map(|d| ["-I", d.as_str()]))
            .collect();
        let mut identities=dependencies.map(|p|p.identities.clone()).unwrap_or_default();
        let inputs=dependencies.map(|p|p.inputs.as_slice()).unwrap_or(&[]);
        let selected_inputs;
        let inputs = if let Some(casters) = casters {
            identities.extend(casters.identities.clone());
            selected_inputs = [inputs, casters.inputs.as_slice()].concat();
            selected_inputs.as_slice()
        } else { inputs };
        let combined;
        let inputs = if let Some(camera) = camera.filter(|camera| !camera.inputs.is_empty()) {
            combined = [inputs, camera.inputs.as_slice()].concat();
            combined.as_slice()
        } else { inputs };
        consume(&modules,&args,&identities,inputs,EntryTransforms {
            localize_blends:transport_outlining && !metal,
            // Callable material helpers can otherwise retain a driver call that faults
            // on the first dense-grid lookup (the water table on an L4).
            driver_inline:(secondary_kernel || entry.1=="callable" || self.field_controls || transport_outlining || camera_surface_outlining)
                && !metal && (!camera_outlining || camera_surface_outlining && !self.field_controls),
        })
    }

    fn entry_programs(&self, kernel: Option<crate::pipelines::ProgramKernel>, program: Option<u32>, ray_shadows: bool) -> EntryPrograms<'_> {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let table = self.table_programs(kernel,ray_shadows);
        let consumers = match kernel {
            Some(ProgramKernel::Decoupled { stage, .. }) => self.camera_consumers.get(&stage),
            _ => None,
        };
        let tag = program.or_else(|| match kernel {
            Some(ProgramKernel::Decoupled {stage: ShadeStage::EvaluateProgram(id), ..}) => Some(id),
            _ => None,
        });
        let primary = consumers.and_then(|c| c.primary.as_deref())
            .or_else(|| tag.and_then(|id| table.map(|p| &p.camera[id as usize - 1])));
        let casters = consumers.and_then(|c| c.casters.as_deref());
        // The primary bin still supports its material. Screen transport and shadow
        // candidate admission consume the material table, including texture alpha.
        // Only ray shadow candidates that evaluate authored coverage link the
        // planned casters; every other screen evaluator keeps table-free inputs.
        if !self.ray_refraction && screen_camera_evaluator(kernel) {
            let primary = primary.filter(|source| self.needs_surface_program(source));
            let coverage = table.is_some_and(|p| p.capabilities.coverage || self.fibre);
            let casters = casters.filter(|_| ray_shadows && self.full_candidate_inputs(coverage));
            return EntryPrograms {table: table.filter(|_| casters.is_some()), primary, casters};
        }
        EntryPrograms {table, primary, casters}
    }

    fn needs_surface_program(&self, source: &programs::Native) -> bool {
        // Displacement retains the material tag and input words. Clay's
        // camera and guide shaders only need the surface for coverage, or
        // for a retained fibre or material AOV consumer.
        !self.object_grey || self.ray_refraction || self.fibre || self.aov_count != 0
            || source.capabilities.coverage
    }

    fn table_programs(&self,kernel:Option<crate::pipelines::ProgramKernel>,ray_shadows:bool)->Option<&programs::Native> {
        // Composition consumes stored closures and explicitly calls NoPrograms.
        // Do not import the scene dispatcher merely to define an unused type.
        if matches!(kernel,Some(crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Compose,..})) {return None;}
        if let Some(crate::pipelines::ProgramKernel::Decoupled {stage, ..}) = kernel {
            if let Some(table) = self.camera_consumers.get(&stage).and_then(|c| c.table.as_deref()) { return Some(table); }
        }
        let table=matches!(kernel,Some(crate::pipelines::ProgramKernel::Decoupled {stage,..}) if stage.table());
        self.programs.as_deref().filter(|_|!table || self.transport_programs(ray_shadows))
    }
    fn transport_programs(&self,ray_shadows:bool)->bool {
        self.programs.as_ref().is_some_and(|p|self.ray_refraction || ray_shadows && (p.capabilities.coverage || self.connection_transmission) || self.fibre)
    }


    #[allow(clippy::too_many_arguments)]
    fn entry_key(&self,metal:bool,ray_shadows:bool,msaa:bool,request:&Entry,lookup_only:bool,cache:&dyn Fn(blake3::Hash)->PathBuf,prepared:&PreparedEntries)->anyhow::Result<blake3::Hash> {
        self.with_entry_inputs(metal,ray_shadows,msaa,&request.main,request.text.as_deref(),request.entry,ShaderInputs::General(request.kernel),request.program,|modules,args,identities,inputs,transforms| {
            let compiler=vork_slang::Compiler::discover();
            let identity=if lookup_only {
                // A scheduling lookup never compiles or prepares inputs; it admits the compiler,
                // which runs it only when the store has not seen this toolchain pass.
                // Unknown receipts are cold.
                programs::cached_native_input_identity(cache,&compiler,modules,&request.main,&[request.entry],args,identities,inputs)?
                    .context("native entry inputs have not been captured")?
            } else {
                // Registry lookup must validate external imports, too. Reuse the
                // existing resolver receipt; on a cold request capture inputs
                // without generating code or publishing a remembered pipeline.
                let (identity, snapshot)=programs::native_input_identity(cache,&compiler,modules,&request.main,&[request.entry],args,identities,inputs)?;
                let artifact = request.artifact_key(metal, transforms, &identity.identity);
                if let Some(snapshot)=snapshot.filter(|_|disk_cache::read(&cache(artifact)).is_none()) {
                    let path=programs::native_input_receipt_path(cache,&compiler,modules,&request.main,&[request.entry],args,identities,inputs)?;
                    prepared.lock().unwrap().insert(path,snapshot);
                }
                identity
            };
            if !lookup_only && let Some(inputs) = &self.installed_inputs {
                inputs.lock().unwrap().record(&identity)?;
            }
            Ok(request.artifact_key(metal, transforms, &identity.identity))
        })
    }


}

/// A generated entry is shared by code generation and remembered-key lookup.
struct Entry {
    main:String,
    text:Option<String>,
    entry:(&'static str,&'static str),
    threads:(u32,u32,u32),
    kernel:Option<crate::pipelines::ProgramKernel>,
    program:Option<u32>,
}

impl Entry {
    fn artifact_key(&self, metal: bool, transforms: EntryTransforms, inputs: &[u8]) -> blake3::Hash {
        let threads = if metal { self.threads } else { (0, 0, 0) };
        let mut hash = transforms.prefix(threads);
        hash.update(inputs);
        hash.finalize()
    }
}

enum ComputeModule<'a> {
    Shipped(&'static native::Compiled),
    Surface(&'static native::Compiled, Vec<(&'static str, crate::forward_variant::Capability)>),
    Generated(&'a SlangForward, Entry),
}

fn finish_path_unit(compiler: &vork_slang::Compiler, metal: bool, main: &str, code: Vec<u8>) -> anyhow::Result<Vec<u8>> {
    if !metal && main == "path_material" {
        compiler.compact_large_callable(code)
    } else {
        Ok(code)
    }
}

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) struct EntryTransforms {
    pub(crate) localize_blends:bool,
    pub(crate) driver_inline:bool,
}
impl EntryTransforms {
    pub(crate) fn prefix(self,threads:(u32,u32,u32))->blake3::Hasher {
        let mut hash=blake3::Hasher::new();
        hash.update(b"native-entry-transforms-v2");
        hash.update(&[u8::from(self.localize_blends),u8::from(self.driver_inline)]);
        for size in [threads.0,threads.1,threads.2] {hash.update(&size.to_le_bytes());}
        hash
    }
}

type PreparedEntries = Mutex<std::collections::HashMap<PathBuf,vork_slang::PreparedModules>>;

/// A retained capture has the same resolver validation as a disk receipt. It
/// remains usable when persistence is disabled or its receipt was evicted.
fn take_prepared(
    prepared:&PreparedEntries,
    path:&std::path::Path,inputs:&[vork_slang::InputIdentity],
)->Option<vork_slang::PreparedModules> {
    let snapshot=prepared.lock().unwrap().remove(path);
    snapshot.filter(|snapshot| {
        let identity=snapshot.receipt();
        identity.valid() && inputs.iter().all(|input|identity.verify(input).is_ok())
    })
}

impl SlangScene {
    /// Scalar table candidates use the compact UV/alpha record. These inputs
    /// need the full hit resources, including an authored caster off camera.
    pub(crate) fn full_candidate_inputs(&self, program_coverage: bool) -> bool {
        self.connection_transmission || self.attribute_coverage || program_coverage
    }

    /// Match the installed hit and camera payloads to the resource interface of
    /// a shipped surface. Feature specialization happens after this succeeds.
    fn shipped_surface_interface(&self, kernel: crate::pipelines::ProgramKernel, metal: bool, ray_shadows: bool) -> Option<(u32, bool)> {
        use crate::pipelines::ProgramKernel;
        // Shipped reflections contain only triangle traversal. Curve intersections
        // require the scene entry compiled with VORK_NATIVE_CURVES.
        if self.native_curves && matches!(kernel, ProgramKernel::Reflections { .. }) {return None;}
        // The shipped secondary modules omit the studio rig.
        if self.studio_lighting && matches!(kernel, ProgramKernel::Gi { .. } | ProgramKernel::Reflections { .. }) {
            return None;
        }
        if self.software_raster && matches!(kernel,ProgramKernel::Decoupled {..}) {return None;}
        if self.ranked_coverage && matches!(kernel,ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Compose,..}) {return None;}
        if self.surface_coverage && matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {..}) {return None;}
        if metal || self.evaluated_coverage || self.field_controls || (self.attributes != 0 && !self.packed_secondary_attributes(kernel)
                && !self.packed_camera_attributes(kernel) && !self.camera_without_attributes(kernel, ray_shadows)) || self.aov_count!=0
            || self.camera_environment(ShaderInputs::General(Some(kernel))).is_some() || self.fibre
            || !self.no_shadow_containment || self.connection_transmission && (self.programs.is_some() || !ray_shadows)
            || self.table_programs(Some(kernel),ray_shadows).is_some() {return None;}
        let boundaries=match kernel {ProgramKernel::Decoupled {boundaries,..}=>boundaries,_=>0};
        // Shared transport has no authored medium continuation. Keep those links
        // on their existing runtime path even when the active set fits one slot.
        if boundaries>1 || self.ray_refraction && self.medium.is_some() {return None;}
        // Setup warms refraction with probes. Keep non-probe refraction on its
        // established runtime executable: late-specialized native arithmetic can
        // perturb narrow glass highlights before denoising in that configuration.
        if self.ray_refraction && !self.probes {return None;}
        // Full candidate evaluation reads hit records installed for transmission.
        // No containment alone does not provide those records: an opaque scene
        // can have only compact alpha entries, whose hit address is NO_ALPHA.
        // Caster links force even opaque geometry through the candidate reader.
        let coverage=self.connection_transmission && self.no_shadow_containment && ray_shadows;
        Some((boundaries, coverage))
    }

    // The camera bins for table materials never read authored surface inputs.
    // Keep the full varying ABI when rays can call authored transport.
    fn camera_without_attributes(&self, kernel: crate::pipelines::ProgramKernel, ray_shadows: bool) -> bool {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        match kernel {
            ProgramKernel::Decoupled { stage, .. } if stage.table() =>
                !self.camera_table_attributes && self.table_programs(Some(kernel), ray_shadows).is_none(),
            _ => false,
        }
    }

    fn packed_camera_attributes(&self, kernel: crate::pipelines::ProgramKernel) -> bool {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        self.camera_table_attributes && !self.connection_transmission && !self.ray_refraction
            && !self.surface_coverage && !self.evaluated_coverage && !self.native_curves
            && !self.procedural_hits && !self.program_trace
            && matches!(kernel, ProgramKernel::Decoupled { stage: ShadeStage::EvaluateOpaque, .. })
    }

    fn packed_secondary_attributes(&self, kernel: crate::pipelines::ProgramKernel) -> bool {
        use crate::pipelines::ProgramKernel;
        self.attributes != 0 && self.surface_response.no_film()
            && !self.probes && !self.native_curves && !self.connection_transmission
            && !self.attribute_coverage && !self.surface_coverage && !self.program_trace
            && matches!(kernel, ProgramKernel::Gi { .. } | ProgramKernel::Reflections { .. })
    }
}

pub(crate) struct SlangForward {
    // Transfer cold registry captures to code generation; dropping a candidate
    // also drops snapshots for entries that will never be built.
    prepared: PreparedEntries,
    device: wgpu::Device,
    metal: bool,
    check_only: bool,
    recipe_capture: Option<Arc<disk_cache::setup_recipes::Recorder>>,
    ray_shadows: bool,
    msaa: bool,
    /// The camera vertex stage, shared by depth and forward (bit-identical depth).
    camera: wgpu::ShaderModule,
    single_depth: [wgpu::ShaderModule; 2],
    opaque_depth_fragment: Option<wgpu::ShaderModule>,
    masked_depth: OnceLock<wgpu::ShaderModule>,
    hashed_depth: OnceLock<wgpu::ShaderModule>,
    /// Decoupled visibility keys (decoupled_visibility.slang): vertex, double- and
    /// single-sided fragment, the alpha-tested vertex, then transparent draws' fragment lists.
    visibility: [wgpu::ShaderModule; 5],
    masked_visibility: OnceLock<wgpu::ShaderModule>,
    /// Shared geometry vertex stage for fibre captures.
    fibre_vertex: wgpu::ShaderModule,

    authored_coverage: Mutex<std::collections::HashMap<(u32,crate::pipelines::CoverageStage),Arc<OnceLock<wgpu::ShaderModule>>>>,
    fibre: [OnceLock<wgpu::ShaderModule>;crate::fibre_transport::Stage::ALL.len()],
    scene: SlangScene,
    authored_controls: Mutex<std::collections::HashMap<(ForwardKey,u32),Arc<OnceLock<wgpu::ShaderModule>>>>,
    /// One generic fragment module per controls stage and input width.
    generic: Mutex<std::collections::HashMap<(Stage, u32), Arc<OnceLock<wgpu::ShaderModule>>>>,
    /// Alternate embedded controls vertices, shared across fetch layouts and roles.
    embedded_vertices: Mutex<std::collections::HashMap<blake3::Hash, Arc<OnceLock<wgpu::ShaderModule>>>>,
    /// Disk-cache path for a variant's native code, by its module text.
    cache: Box<dyn Fn(blake3::Hash) -> PathBuf + Send + Sync>,
}

#[derive(Clone, Copy)]
enum ControlFragment {
    Generic(ForwardKey, u32, Option<&'static native::Compiled>),
    Program(ForwardKey, u32),
}

#[derive(Clone, Copy)]
enum GeometryStage<'a> {
    Stream(StreamStage<'a>),
    Embedded(&'static native::Compiled),
    Shipped(&'static native::Compiled, &'a wgpu::ShaderModule),
    Generated(&'static str, &'static str, &'a OnceLock<wgpu::ShaderModule>),
    Software(&'static str, &'static str, Option<&'a wgpu::ShaderModule>),
    Coverage {program:u32, stage:crate::pipelines::CoverageStage, entry:&'static str},
    Fibre(crate::fibre_transport::Stage),
    Control(ControlFragment),
}

impl GeometryStage<'_> {
    fn entry(self) -> &'static str {
        match self {
            Self::Stream(stage) => stage.entry,
            Self::Embedded(shader) | Self::Shipped(shader, _) => shader.entry,
            Self::Generated(_, entry, _) | Self::Software(_, entry, _) |
                Self::Coverage { entry, .. } => entry,
            Self::Fibre(stage) => stage.entry(),
            Self::Control(ControlFragment::Generic(_, _, Some(shader))) => shader.entry,
            Self::Control(ControlFragment::Generic(key, _, None) | ControlFragment::Program(key, _)) => key.entry().0,
        }
    }
}

/// The chosen stages supply the entry names, input keys and modules.
#[derive(Clone, Copy)]
pub(crate) struct GeometryStages<'a> {
    vertex: GeometryStage<'a>,
    fragment: Option<GeometryStage<'a>>,
}

impl GeometryStages<'_> {
    pub(crate) fn entries(self) -> (&'static str, Option<&'static str>) {
        (self.vertex.entry(), self.fragment.map(GeometryStage::entry))
    }
}

#[derive(Clone, Copy)]
struct StreamStage<'a> {
    main: &'static str,
    entry: &'static str,
    base: &'static native::Compiled,
    module: &'a wgpu::ShaderModule,
}

impl SlangForward {
    #[cfg(test)]
    pub(crate) fn native_triangle_closest(&self) -> bool {
        self.scene.native_triangle_closest
    }

    pub(crate) fn new(
        r: &crate::Renderer,
        ray_shadows: bool,
        msaa: bool,
        scene: SlangScene,
    ) -> Self {
        let store = r.disk_cache.clone();
        let metal = r.adapter_info.backend == wgpu::Backend::Metal;
        let mut this = Self {
            prepared: Default::default(),
            device: r.device.clone(),
            check_only: r.check_only(),
            recipe_capture: r.recipe_capture.clone(),
            metal,
            ray_shadows,
            msaa,
            camera: native::shader_module(&r.device, &native::DEPTH_MAIN_VS),
            single_depth: [
                native::shader_module(&r.device, &native::DEPTH_OPAQUE_SINGLE_DEPTH_VS),
                native::shader_module(&r.device, &native::DEPTH_OPAQUE_SINGLE_DEPTH_FS),
            ],
            opaque_depth_fragment: (metal && !scene.software_raster)
                .then(|| native::shader_module(&r.device, &native::DEPTH_OPAQUE_DEPTH_FS)),
            masked_depth: OnceLock::new(),
            hashed_depth: OnceLock::new(),
            visibility: [
                native::shader_module(&r.device, &native::DECOUPLED_VISIBILITY_VS),
                native::shader_module(&r.device, &native::DECOUPLED_VISIBILITY_FS),
                native::shader_module(&r.device, &native::DECOUPLED_VISIBILITY_SINGLE_FS),
                native::shader_module(&r.device, &native::DECOUPLED_VISIBILITY_MASKED_VS),
                native::shader_module(&r.device, if scene.field_controls {&native::DECOUPLED_VISIBILITY_TRANSPARENT_FRAGMENTS_FS} else {&native::DECOUPLED_VISIBILITY_TRANSPARENT_TRIANGLES_FS}),
            ],
            masked_visibility: OnceLock::new(),
            fibre_vertex: native::shader_module(&r.device,&native::DEPTH_SHADOW_VS),
            authored_coverage:Default::default(),
            fibre:Default::default(),
            scene,
            authored_controls:Default::default(),
            generic: Default::default(),
            embedded_vertices: Default::default(),
            cache: Box::new(move |hash| store.path("slang-variant", 1, hash)),
        };
        let attributes=this.scene.attributes;
        if this.scene.software_raster {
            let compile=|module,entry| this.build_entry(&this.stream_entry(module,entry)).expect("compile software raster surface");
            let camera=compile("depth","main_vs");
            let opaque=compile("depth","software_depth_vs");
            let single=[opaque,compile("depth","software_single_depth_fs")];
            let visibility=[compile("decoupled_visibility","vs"),compile("decoupled_visibility","fs"),compile("decoupled_visibility","single_fs"),compile("decoupled_visibility","masked_vs"),compile("decoupled_visibility","transparent_fragments_fs")];
            this.camera=camera;this.single_depth=single;this.visibility=visibility;
        }
        if attributes > 0 && !this.scene.software_raster {
            let stream = |module, entry| {
                if let Some(shader)=this.stream_shader(module,entry) {
                    native::shader_module(&this.device,shader)
                } else {
                    this.build_entry(&this.stream_entry(module,entry)).expect("compile scene attribute stream")
                }
            };
            let camera=stream("depth","main_vs");
            let fibre_vertex=stream("depth","shadow_vs");
            let masked_vs=stream("decoupled_visibility","masked_vs");
            let transparent_fs=stream("decoupled_visibility",if this.scene.field_controls {"transparent_fragments_fs"} else {"transparent_triangles_fs"});
            let base_camera = std::mem::replace(&mut this.camera, camera);
            this.embedded_vertices.get_mut().unwrap().insert(
                native::DEPTH_MAIN_VS.input_key(metal),
                Arc::new(OnceLock::from(base_camera)),
            );
            this.fibre_vertex=fibre_vertex;
            this.visibility[3]=masked_vs;this.visibility[4]=transparent_fs;
        }
        this
    }
    fn generic(&self,key:ForwardKey,attributes:u32,shipped:Option<&'static native::Compiled>)->wgpu::ShaderModule {
        let slot = self.generic.lock().unwrap().entry((key.stage, attributes)).or_default().clone();
        slot.get_or_init(|| {
            if let Some(shader)=shipped {
                native::shader_module(&self.device,shader)
            } else {
                let request=self.control_entry(key,None);
                self.build_entry(&request).expect("compile scene attribute controls")
            }
        }).clone()
    }

    /// A coverage stage with the scene's programs: masked depth, masked shadow, or
    /// alpha-tested visibility keys (surface.slang program_covers).
    fn coverage_entry(&self, entry: &'static str, program:u32) -> Entry {
        let programs=&self.scene.programs.as_ref().unwrap().camera[program as usize-1];
        let (visibility,ret,body)=match entry {
            "depth_fs" => ("","void","v.primitive=primitive;let s=surface<Unspecialized,Programs>(v,front);if(s.discarded){discard;}"),
            "masked_fs" => ("import decoupled_fragments;","VisibilityOutput","return masked_visibility<Programs>(v,front,primitive);"),
            _ => unreachable!("unsupported coverage entry"),
        };
        let software_depth=self.scene.software_raster && entry=="depth_fs";
        let (visibility,ret,body)=if software_depth {("import software_surface;","float","v=software_surface(v.object,primitive,v.position,floor(v.position.xy)+sample_position,float2(0.));v.primitive=primitive;let s=surface<Unspecialized,Programs>(v,front);if(s.discarded){discard;}return v.position.z;")} else {(visibility,ret,body)};
        let sample=if software_depth {",float2 sample_position:SV_VulkanSamplePosition"} else {""};
        let target=if software_depth {" : SV_Depth"} else if matches!(ret,"void"|"VisibilityOutput") {""} else {" : SV_Target0"};
        let text=format!("import vork_constants;import frame;import stream;import material;import surface;import variant;import vork_shadow_coverage;{visibility}\n{}\n[shader(\"fragment\")] {ret} {entry}(Varying v,bool front:SV_IsFrontFace,uint primitive:SV_PrimitiveID{sample}){target} {{{body}}}",programs.code);
        let text=if self.scene.program_trace {format!("import vork_rays;\n{text}")} else {text};
        Entry {main:"program_depth".into(),text:Some(text),entry:(entry,"fragment"),threads:(0,0,0),kernel:None,program:Some(program)}
    }

    fn build_entry(&self, request: &Entry) -> anyhow::Result<wgpu::ShaderModule> {
        self.entry_module(request).map(|(module, _)| module)
    }

    fn entry_module(&self, request: &Entry) -> anyhow::Result<(wgpu::ShaderModule, Option<blake3::Hash>)> {
        let (main,text,entry,threads,kernel,program)=(&*request.main,request.text.as_deref(),request.entry,request.threads,request.kernel,request.program);
        let label=entry.0;
        // Authored stages and their effect proofs were validated before this
        // backend link. The check-only renderer cannot execute this module and
        // never writes a native artifact or marks a cache entry as compiled.
        if self.check_only && self.recipe_capture.is_none() {
            return Ok((native::module(&self.device, label, None, Some(""), threads), None));
        }
        let diagnostic=kernel.and_then(crate::pipelines::ProgramKernel::camera_label);
        let label=diagnostic.as_deref().unwrap_or(label);
        self.scene.with_entry_inputs(self.metal,self.ray_shadows,self.msaa,main,text,entry,ShaderInputs::General(kernel),program,|modules,args,identities,inputs,transforms| {
        let compiler=vork_slang::Compiler::discover();
        // Embedded renderer modules and compiler inputs have a shader-only
        // content identity in the store, independent of host builds/devices.
        let artifact = |identity: &[u8]| (self.cache)(request.artifact_key(self.metal, transforms, identity));
        if self.recipe_capture.is_some() {
            let identity = programs::cached_native_input_identity(self.cache.as_ref(), &compiler, &modules,
                main, &[entry], &args, &identities, inputs)?.with_context(|| format!("missing prepared inputs for {label}"))?;
            let code = disk_cache::read(&artifact(&identity.identity)).with_context(|| format!("missing prepared raster module {label}"))?;
            let module = if self.metal {
                native::module(&self.device, label, None, Some(std::str::from_utf8(&code)?), threads)
            } else {
                native::module(&self.device, label, Some(&code), None, (0, 0, 0))
            };
            let key = request.artifact_key(self.metal, transforms, &identity.identity);
            return Ok((module, Some(key)));
        }
        let receipt_path = programs::native_input_receipt_path(self.cache.as_ref(), &compiler, &modules, main, &[entry], &args, &identities, inputs)?;
        let (identity,prepared)=if let Some(snapshot)=take_prepared(&self.prepared,&receipt_path,inputs) {
            (snapshot.receipt(),Some(snapshot))
        } else {
            programs::native_input_identity(self.cache.as_ref(),&compiler,&modules,main,&[entry],&args,&identities,inputs)?
        };
        let expected = self.scene.installed_inputs.as_ref().map(|_| identity.identity.clone());
        let (code, installed_identity) = programs::native_code(identity, prepared, inputs, &receipt_path, artifact, || compiler.prepare_identified_modules(&modules, main, &[entry], &args, &identities), |prepared| {
            let start = std::time::Instant::now();
            if crate::setup_audit::enabled() && inputs.is_empty() && !args.contains(&"-I") {
                anyhow::bail!("fixed raster stage {label} requires Slang compilation");
            }
            let mut code = prepared.compile()?;
            crate::timing::creation(&self.device,label,"Slang",start.elapsed().as_secs_f64()*1000.,0.);
            if transforms.localize_blends {
                let start = std::time::Instant::now();
                let _event = vork_slang::progress::announce("SPIR-V optimization", label);
                code=compiler.localize_native_blends(&code)?;
                crate::timing::creation(&self.device,label,"SPIR-V optimization",start.elapsed().as_secs_f64()*1000.,0.);
            }
            if transforms.driver_inline {
                vork_slang::spirv::allow_driver_inlining(&mut code)?;
            }
            Ok(code)
        })?;
        if let Some(inputs) = &self.scene.installed_inputs {
            anyhow::ensure!(expected.as_deref() == Some(&installed_identity.identity),
                "native inputs for {label} changed after pipeline lookup; retry the command");
            inputs.lock().unwrap().record(&installed_identity)?;
        }
        let module = if self.metal {
            let source=String::from_utf8(code)?;
            vork_slang::metal_source::validate(&source)?;
            native::module(&self.device, label, None, Some(&source), threads)
        } else {
            native::module(&self.device, label, Some(&code), None, (0, 0, 0))
        };
        if !inputs.is_empty() || args.contains(&"-I") {
            crate::setup_audit::scene_dependent(&self.device, &module);
        }
        let key = request.artifact_key(self.metal, transforms, &installed_identity.identity);
        Ok((module, Some(key)))
        })
    }

    fn camera_scalar_opaque(&self, kernel: ProgramKernel) -> bool {
        use crate::pipelines::ShadeStage;
        matches!(kernel, ProgramKernel::Decoupled { stage: ShadeStage::EvaluateOpaque, boundaries: 0, .. })
            && self.ray_shadows && self.scene.surface_coverage
            && !self.scene.connection_transmission && !self.scene.ray_refraction
            && !self.scene.attribute_coverage && !self.scene.evaluated_coverage
            && !self.scene.procedural_hits && !self.scene.native_curves
            && !self.scene.fibre && !self.scene.program_trace
            && self.scene.medium.is_none()
            && self.scene.entry_programs(Some(kernel), None, self.ray_shadows).casters.is_none()
    }

    fn camera_shipped(&self,kernel:crate::pipelines::ProgramKernel,allow_generic_table:bool)->Option<&'static native::Compiled> {
        use crate::pipelines::{ProgramKernel,ShadeStage};
        let ProgramKernel::Decoupled {stage,features,boundaries,..}=kernel else {return None;};
        let scalar_screen_shadows = self.camera_scalar_opaque(kernel);
        if stage.table() && !scalar_screen_shadows
            && (!allow_generic_table || self.scene.transport_programs(self.ray_shadows)
                || self.scene.connection_transmission || boundaries > 0) {
            return None;
        }
        if !stage.table() && allow_generic_table { return None; }
        // Shipped camera kernels specialize for triangle-only scenes.
        // Prefix scans material counts and writes indirect dispatch arguments. Its inputs
        // are identical for field, software and triangle visibility producers.
        if stage!=ShadeStage::Prefix && (self.scene.software_raster || self.scene.field_controls) {return None;}
        if stage == ShadeStage::Compose && self.scene.attributes > crate::constants::PRECOMPILED_ATTRIBUTE_SLOTS as u32 {return None;}
        if self.scene.ranked_coverage && stage == ShadeStage::Compose { return None; }
        let image_composition = stage == ShadeStage::Compose && self.scene.environment.as_ref().is_some_and(|environment|
            environment.builtin_image
                && !self.scene.procedural_hits && !self.scene.native_curves
                && features & crate::forward_variant::FEATURE_RECEIVER_DIFFUSION == 0
        );
        // Shipped records carry no AOVs. The image compositor reads retained
        // opacity, and the screen evaluator reads scalar candidate coverage
        // from built-in material records, including texture and vertex alpha.
        if matches!(stage, ShadeStage::EvaluateOpaque | ShadeStage::Evaluate | ShadeStage::Compose)
            && (self.scene.aov_count != 0
                || self.scene.surface_coverage && !(image_composition || scalar_screen_shadows)) {
            return None;
        }
        let name=match stage {
            ShadeStage::Index=>"index",
            ShadeStage::Classify if self.scene.opaque_camera_slots => "classify_opaque",
            ShadeStage::Scatter if self.scene.opaque_camera_slots => "scatter_opaque",
            ShadeStage::Classify=>"classify",ShadeStage::Prefix=>"prefix",ShadeStage::Scatter=>"scatter",
            ShadeStage::EvaluateOpaque if self.scene.packed_camera_attributes(kernel) => "evaluate_opaque_attributes",
            ShadeStage::EvaluateOpaque | ShadeStage::Evaluate if self.scene.camera_table_attributes => return None,
            ShadeStage::EvaluateOpaque if scalar_screen_shadows => crate::camera_native::SCALAR_COVERAGE_ENTRY,
            ShadeStage::EvaluateOpaque=>"evaluate_opaque",ShadeStage::Evaluate=>"evaluate",ShadeStage::EvaluateProgram(_)|ShadeStage::Occupancy|ShadeStage::Indirect=>return None,
            // The bundled image program and its decoder ship with the same
            // composition ABI. Image handles and camera transforms are frame data.
            ShadeStage::Compose if image_composition && self.scene.no_spatial_lighting => "combine_environment_unfiltered",
            ShadeStage::Compose if image_composition => "combine_environment",
            ShadeStage::Compose if self.scene.environment.is_some() => return None,
            ShadeStage::Compose if features & crate::forward_variant::FEATURE_RECEIVER_DIFFUSION!=0=>"combine_diffusion",
            ShadeStage::Compose if self.scene.centroid_composition=>"combine_centroid",
            ShadeStage::Compose if self.scene.opaque_camera_composition && self.scene.no_spatial_lighting
                && features & crate::forward_variant::FEATURE_RECORD_WORDS == 0 => "combine_opaque_color",
            ShadeStage::Compose if self.scene.opaque_camera_composition && self.scene.no_spatial_lighting => "combine_opaque_unfiltered",
            ShadeStage::Compose if self.scene.opaque_camera_composition => "combine_opaque",
            ShadeStage::Compose if self.scene.no_spatial_lighting=>"combine_unfiltered",
            ShadeStage::Compose=>"combine",
        };
        Some(native::CAMERAS.iter().find(|(m,r,n,_)|*m==u8::from(self.msaa && stage==ShadeStage::Compose) && *r==u8::from(self.ray_shadows) && *n==name).unwrap().3)
    }
    /// Fixed classification, composition and table evaluation without authored shadow casters.
    fn camera_fixed(&self,kernel:crate::pipelines::ProgramKernel)->Option<&'static native::Compiled> {
        self.camera_shipped(kernel, false)
    }

    fn surface_fixed(&self,kernel:crate::pipelines::ProgramKernel)->Option<(&'static native::Compiled,Vec<(&'static str,crate::forward_variant::Capability)>)> {
        use crate::pipelines::{ProgramKernel,ShadeStage};
        use crate::surface_native::{SurfaceInterface, SurfaceKernel};
        let (boundaries, coverage) = self.scene.shipped_surface_interface(kernel, self.metal, self.ray_shadows)?;
        let (family,features,ray_shadows,subsurface,emitter_profiles)=match kernel {
            // The existing fixed probe entry owns the unspecialized zero key.
            ProgramKernel::Probes {features:0,..}=>return None,
            ProgramKernel::Gi {features,emitter_profiles} if self.scene.medium.is_none()=>(SurfaceKernel::Gi,features,false,false,emitter_profiles),
            ProgramKernel::Reflections {features,emitter_profiles} if self.scene.medium.is_none()=>(SurfaceKernel::Reflections,features,false,false,emitter_profiles),
            ProgramKernel::Probes {features,directional:true} if self.scene.medium.is_none()=>(SurfaceKernel::Directional,features,false,false,false),
            ProgramKernel::Probes {features,directional:false} if self.scene.medium.is_none()=>(SurfaceKernel::Probes,features,false,false,false),
            ProgramKernel::Decoupled {stage:ShadeStage::Evaluate|ShadeStage::EvaluateOpaque,features,subsurface,emitter_profiles,..}=>(SurfaceKernel::Evaluate,features,self.ray_shadows,subsurface,emitter_profiles),
            ProgramKernel::Decoupled {stage:ShadeStage::Indirect,features,subsurface,emitter_profiles,..}
                if self.scene.medium.is_none() && self.scene.probes && self.ray_shadows=>(SurfaceKernel::Indirect,features,self.ray_shadows,subsurface,emitter_profiles),
            ProgramKernel::Decoupled {stage:ShadeStage::Occupancy,features,subsurface,emitter_profiles,boundaries:1}
                if coverage=>(SurfaceKernel::Occupancy,features,self.ray_shadows,subsurface,emitter_profiles),
            _=>return None,
        };
        if subsurface && !self.ray_shadows {return None;}
        let interface = SurfaceInterface {
            family,
            rays: family.camera() && self.ray_shadows,
            probes: self.scene.probes,
            coverage,
            boundaries,
            packed_attributes: self.scene.packed_secondary_attributes(kernel)
                || self.scene.packed_camera_attributes(kernel),
        };
        let &(_, shader) = native::SURFACES.iter()
            .find(|(key, _)| *key == interface)
            .expect("shipped surface resource interface");
        Some((shader,crate::forward_variant::variant_capabilities(features,ray_shadows,subsurface,emitter_profiles)))
    }


    /// Each program owns its evaluation bin, so table slots hold only built-in
    /// materials: table camera stages take the scene's programs only when secondary
    /// transport (ray refraction, program shadow coverage, fibres) can reach one.
    /// Then no table kernel grows with the scene's program count.
    fn camera_entry(&self,kernel:crate::pipelines::ProgramKernel)->Entry {
        use crate::pipelines::{ProgramKernel,ShadeStage};
        if let ProgramKernel::Decoupled {stage,..}=kernel {
            let fixed=match stage {
                ShadeStage::Index=>Some(("index","camera_index")),
                ShadeStage::Classify=>Some(("classify","camera_classify")),
                ShadeStage::Prefix=>Some(("prefix","camera_prefix")),
                ShadeStage::Scatter=>Some(("scatter","camera_scatter")),
                _=>None,
            };
            if let Some((stage,entry))=fixed {
                let source=crate::camera_native::entry_source(stage);
                return Entry {main:"camera_field_classification".into(),text:Some(source),entry:(entry,"compute"),threads:(8,8,1),kernel:Some(kernel),program:None};
            }
        }
        let selection = self.scene.entry_programs(Some(kernel), None, self.ray_shadows);
        let narrow = selection.casters.is_some();
        let camera = selection.camera();
        let code=camera.map_or_else(String::new,|source|source.code.replace("struct Programs :","struct CameraPrograms :"));
        let secondary=selection.table.filter(|_|selection.primary.is_some() && self.scene.ray_refraction && !narrow).map_or_else(String::new,|source|source.code.clone());
        let program=if camera.is_some() {"CameraPrograms"} else {"NoPrograms"};
        let transport=if narrow {"NoPrograms"} else if secondary.is_empty() {program} else {"Programs"};
        let decode_table=!matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::EvaluateProgram(_),..});
        let compose=matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Compose,..});
        let occupancy=matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Occupancy,..});
        let indirect=matches!(kernel,crate::pipelines::ProgramKernel::Decoupled {stage:crate::pipelines::ShadeStage::Indirect,..});
        let (threads,call)=if occupancy {
            ((8,8,1),format!("prepare_refraction_occupancy<Key,{transport}>(gid);"))
        } else if indirect {
            ((vork_slang::registry::CAMERA_INDIRECT_GROUP,1,1),format!("indirect_material<Key,{program}>(gid);"))
        } else if compose {
            ((8,8,1),crate::camera_native::compose_body("Key", self.scene.opaque_camera_composition))
        } else {
            // Classification splits built-in slots by transparency. An authored bin
            // can also have one slot kind across all installed material records.
            let stage=match kernel {ProgramKernel::Decoupled {stage,..}=>stage,_=>unreachable!()};
            let kind=match stage {
                ShadeStage::Evaluate=>Some(true),
                ShadeStage::EvaluateOpaque=>Some(false),
                _=>self.scene.camera_consumers.get(&stage).and_then(|c|c.primary_transparent),
            };
            let kind=kind.map_or(-1,i32::from);
            let primary=if decode_table {"NoPrograms"} else {program};
            ((vork_slang::registry::CAMERA_BIN_GROUP_WIDTH,1,1),format!("evaluate_material<Key,{primary},{decode_table},{transport},{kind}>(gid);"))
        };
        let text=format!("import camera_config;import decoupled;import surface;import frame;\n{secondary}\n{code}\n[shader(\"compute\")][numthreads({},{},{})] void decoupled_programs(uint3 gid:SV_DispatchThreadID) {{{call}}}",threads.0,threads.1,threads.2);
        let text={
            let crate::pipelines::ProgramKernel::Decoupled {features,subsurface,emitter_profiles,..}=kernel else {unreachable!("camera program key")};
            crate::forward_variant::variant_module(features,self.ray_shadows,subsurface,emitter_profiles,None,&text)
        };
        Entry {main:"decoupled_programs".into(),text:Some(text),entry:("decoupled_programs","compute"),threads,kernel:Some(kernel),program:None}
    }

    fn fibre_entry(&self,stage:crate::fibre_transport::Stage)->Entry {
        let programs=self.scene.programs.as_ref().expect("fibre entry needs compiled hair programs");
        let entry=stage.entry();
        let body:String=match stage {
            crate::fibre_transport::Stage::Accumulate=>"return fibre_accumulate<Programs>(v,front);".into(),
            crate::fibre_transport::Stage::Near=>"fibre_depth<Programs>(v,front);return uint2(v.object,uint(v.tangent_metadata.y));".into(),
            crate::fibre_transport::Stage::Far=>"fibre_depth<Programs>(v,front);".into(),
        };
        let result=match stage {
            crate::fibre_transport::Stage::Accumulate=>"float4",
            crate::fibre_transport::Stage::Near=>"uint2", _=>"void"};
        let semantic=if result!="void" {":SV_Target0"} else {""};
        let text=format!("import fibre_capture;\n{}\n[shader(\"fragment\")] {result} {entry}(Varying v,bool front:SV_IsFrontFace,uint primitive:SV_PrimitiveID,out float depth:SV_Depth) {semantic} {{v.primitive=primitive;depth=fibre_capture_depth(v);{body}}}",programs.code);
        Entry {main:"fibre_programs".into(),text:Some(text),entry:(entry,"fragment"),threads:(0,0,0),kernel:None,program:None}
    }

    fn control_entry(&self,key:ForwardKey,program:Option<u32>)->Entry {
        let source=program.map(|program|&self.scene.programs.as_ref().unwrap().camera[program as usize-1]);
        Entry {main:if program.is_some() {key.name()} else {"scene_controls".into()},text:Some(key.module_with(source.map(|p|p.code.as_str()))),entry:key.entry(),threads:(0,0,0),kernel:None,program}
    }

    fn generic_shader(&self,stage:Stage,attributes:u32)->Option<&'static native::Compiled> {
        native::CONTROL_GENERICS.iter().find(|&&(a,d,s,_)|!self.scene.software_raster && !self.scene.field_controls && a==attributes && d==self.scene.denoise && s==stage as usize).map(|v|v.3)
    }

    fn stream_key(&self,main:&str,entry:&'static str,base:&native::Compiled,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        if self.scene.software_raster {
            if entry=="shadow_vs" {Ok(base.input_key(self.metal))}
            else {self.entry_key(&self.stream_entry(main,entry),lookup_only)}
        }
        else if self.scene.attributes==0 {Ok(base.input_key(self.metal))}
        else if let Some(shader)=self.stream_shader(main,entry) {Ok(shader.input_key(self.metal))}
        else {self.entry_key(&self.stream_entry(main,entry),lookup_only)}
    }
    fn camera_vertex(&self) -> StreamStage<'_> {
        StreamStage {main:"depth",entry:"main_vs",base:&native::DEPTH_MAIN_VS,module:&self.camera}
    }
    fn masked_vertex(&self) -> StreamStage<'_> {
        StreamStage {main:"decoupled_visibility",entry:"masked_vs",base:&native::DECOUPLED_VISIBILITY_MASKED_VS,module:&self.visibility[3]}
    }
    fn coverage_stages(&self,stage:crate::pipelines::CoverageStage)->(StreamStage<'_>, &'static str) {
        use crate::pipelines::CoverageStage;
        match stage {
            CoverageStage::Depth=>(self.camera_vertex(),"depth_fs"),
            CoverageStage::Visibility=>(self.masked_vertex(),"masked_fs"),
        }
    }
    fn transparent_fragment(&self)->StreamStage<'_> {
        let (entry,base)=if self.scene.field_controls || self.scene.software_raster {
            ("transparent_fragments_fs",&native::DECOUPLED_VISIBILITY_TRANSPARENT_FRAGMENTS_FS)
        } else {
            ("transparent_triangles_fs",&native::DECOUPLED_VISIBILITY_TRANSPARENT_TRIANGLES_FS)
        };
        StreamStage {main:"decoupled_visibility",entry,base,module:&self.visibility[4]}
    }
    fn stream_shader(&self,main:&str,entry:&str)->Option<&'static native::Compiled> {
        native::STREAMS.iter().find(|&&(a,m,e,_)|a==self.scene.attributes && m==main && e==entry).map(|v|v.3)
    }

    fn stream_entry(&self,main:&str,entry:&'static str)->Entry {
        Entry {main:main.into(),text:None,entry:(entry,if entry.ends_with("vs") {"vertex"} else {"fragment"}),threads:(0,0,0),kernel:None,program:None}
    }

    fn control_stages(&self,role:Role,attributes:u32)->(GeometryStage<'_>,ControlFragment) {
        let (stage,features,program)=match role {
            Role::Controls(features)=>(Stage::OpaqueControls,features,None),
            Role::TransparentControls(features)=>(Stage::Controls,features,None),
            Role::ProgramControls {program,features,transparent}=>
                (if transparent {Stage::Controls} else {Stage::OpaqueControls},features,Some(program)),
            _=>unreachable!("expected a controls role"),
        };
        let key=ForwardKey::new(stage,features);
        let program = program.filter(|&id| {
            let source = &self.scene.programs.as_ref().unwrap().camera[id as usize - 1];
            self.scene.needs_surface_program(source)
        });
        let fragment=match program {
            Some(program)=>ControlFragment::Program(key,program),
            None=>ControlFragment::Generic(ForwardKey::generic(stage),attributes,self.generic_shader(stage,attributes)),
        };
        let vertex = if attributes == self.scene.attributes {
            GeometryStage::Stream(self.camera_vertex())
        } else {
            let shader = if attributes == 0 { &native::DEPTH_MAIN_VS } else {
                native::STREAMS.iter().find(|&&(count, module, entry, _)|
                    count == attributes && module == "depth" && entry == "main_vs").unwrap().3
            };
            GeometryStage::Embedded(shader)
        };
        (vertex,fragment)
    }
    fn control_module(&self,fragment:ControlFragment)->anyhow::Result<wgpu::ShaderModule> {
        match fragment {
            ControlFragment::Generic(key,attributes,shipped)=>Ok(self.generic(key,attributes,shipped)),
            ControlFragment::Program(key,program)=> {
                let slot=self.authored_controls.lock().unwrap().entry((key,program)).or_default().clone();
                try_init(&slot,||self.build_entry(&self.control_entry(key,Some(program)))).cloned()
            }
        }
    }
    fn control_key(&self,fragment:ControlFragment,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        match fragment {
            ControlFragment::Generic(_,_,Some(shader))=>Ok(shader.input_key(self.metal)),
            ControlFragment::Generic(key,_,None)=>self.entry_key(&self.control_entry(key,None),lookup_only),
            ControlFragment::Program(key,program)=>self.entry_key(&self.control_entry(key,Some(program)),lookup_only),
        }
    }

    pub(crate) fn geometry_stages(&self, (layout, role): GeometryKey) -> GeometryStages<'_> {
        use GeometryStage::*;
        let (vertex, fragment) = match role {
            Role::OpaqueDepth if self.scene.software_raster=>(
                Software("depth","software_depth_vs",Some(&self.single_depth[0])),Some(Software("depth","software_depth_fs",None))),
            Role::OpaqueDepth=>(
                Shipped(&native::DEPTH_OPAQUE_SINGLE_DEPTH_VS,&self.single_depth[0]),
                self.opaque_depth_fragment.as_ref().map(|module| Shipped(&native::DEPTH_OPAQUE_DEPTH_FS,module))),
            Role::OpaqueSingleDepth if self.scene.software_raster=>(
                Software("depth","software_depth_vs",Some(&self.single_depth[0])),
                Some(Software("depth","software_single_depth_fs",Some(&self.single_depth[1])))),
            Role::OpaqueSingleDepth=>(Shipped(&native::DEPTH_OPAQUE_SINGLE_DEPTH_VS,&self.single_depth[0]),
                Some(Shipped(&native::DEPTH_OPAQUE_SINGLE_DEPTH_FS,&self.single_depth[1]))),
            Role::Visibility|Role::VisibilitySingle=> {
                let (entry,shader,module)=if role==Role::Visibility {("fs",&native::DECOUPLED_VISIBILITY_FS,&self.visibility[1])}
                    else {("single_fs",&native::DECOUPLED_VISIBILITY_SINGLE_FS,&self.visibility[2])};
                if self.scene.software_raster {
                    (Software("decoupled_visibility","vs",Some(&self.visibility[0])),Some(Software("decoupled_visibility",entry,Some(module))))
                } else {
                    (Shipped(&native::DECOUPLED_VISIBILITY_VS,&self.visibility[0]),Some(Shipped(shader,module)))
                }
            }
            Role::MaskedDepth {hashed}=>{
                let (entry,module)=if hashed {("hashed_depth_fs",&self.hashed_depth)} else {("depth_fs",&self.masked_depth)};
                (Stream(self.camera_vertex()),Some(Generated("depth",entry,module)))
            }
            Role::VisibilityMasked=>(Stream(self.masked_vertex()),Some(Generated("decoupled_visibility","masked_fs",&self.masked_visibility))),
            Role::TransparentFragments=>(Stream(self.masked_vertex()),Some(Stream(self.transparent_fragment()))),
            Role::ProgramCoverage {program,stage}=> {
                let (vertex,entry)=self.coverage_stages(stage);
                (Stream(vertex),Some(Coverage {program,stage,entry}))
            }
            Role::Fibre(stage)=>(Stream(StreamStage {main:"depth",entry:"shadow_vs",base:&native::DEPTH_SHADOW_VS,module:&self.fibre_vertex}),Some(Fibre(stage))),
            Role::Controls(_)|Role::TransparentControls(_)|Role::ProgramControls {..}=> {
                let (vertex,fragment)=self.control_stages(role,u32::from(layout.custom));
                (vertex,Some(Control(fragment)))
            }
        };
        GeometryStages { vertex, fragment }
    }
    fn geometry_stage_key(&self,stage:GeometryStage<'_>,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        use GeometryStage::*;
        match stage {
            Stream(s)=>self.stream_key(s.main,s.entry,s.base,lookup_only),
            Embedded(shader)|Shipped(shader,_)=>Ok(shader.input_key(self.metal)),
            Generated(main,entry,_)|Software(main,entry,_)=>self.entry_key(&self.stream_entry(main,entry),lookup_only),
            Coverage {program,entry,..}=>self.entry_key(&self.coverage_entry(entry,program),lookup_only),
            Fibre(stage)=>self.entry_key(&self.fibre_entry(stage),lookup_only),
            Control(fragment)=>self.control_key(fragment,lookup_only),
        }
    }
    fn geometry_module(&self,stage:GeometryStage<'_>)->anyhow::Result<wgpu::ShaderModule> {
        use GeometryStage::*;
        match stage {
            Stream(s)=>Ok(s.module.clone()),
            Embedded(shader) => {
                let slot = self.embedded_vertices.lock().unwrap()
                    .entry(shader.input_key(self.metal)).or_default().clone();
                Ok(slot.get_or_init(|| native::shader_module(&self.device, shader)).clone())
            }
            Shipped(_,module)|Software(_,_,Some(module))=>Ok(module.clone()),
            Generated(main,entry,module)=>try_init(module,||self.build_entry(&self.stream_entry(main,entry))).cloned(),
            Software(main,entry,None)=>self.build_entry(&self.stream_entry(main,entry)),
            Coverage {program,stage,entry}=> {
                let slot=self.authored_coverage.lock().unwrap().entry((program,stage)).or_default().clone();
                try_init(&slot,||self.build_entry(&self.coverage_entry(entry,program))).cloned()
            }
            Fibre(stage)=>try_init(&self.fibre[stage.index()],||self.build_entry(&self.fibre_entry(stage))).cloned(),
            Control(fragment)=>self.control_module(fragment),
        }
    }

}

impl SlangForward {
    pub(crate) fn geometry_input_key(&self, stages: GeometryStages<'_>, lookup_only: bool) -> anyhow::Result<blake3::Hash> {
        let GeometryStages { vertex, fragment } = stages;
        let mut hash=blake3::Hasher::new();
        hash.update(self.geometry_stage_key(vertex,lookup_only)?.as_bytes());
        if let Some(fragment)=fragment {hash.update(self.geometry_stage_key(fragment,lookup_only)?.as_bytes());}
        Ok(hash.finalize())
    }
    #[cfg(test)]
    pub(crate) fn kernel_input_key(&self,kernel:crate::pipelines::ProgramKernel,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        self.compute_program(kernel).input_key(lookup_only)
    }
    pub(crate) fn geometry_modules(&self, stages: GeometryStages<'_>) -> anyhow::Result<[wgpu::ShaderModule; 2]> {
        let GeometryStages { vertex, fragment } = stages;
        let vertex=self.geometry_module(vertex)?;
        // The pipeline builder ignores the second slot for position-only depth.
        let fragment=match fragment {Some(stage)=>self.geometry_module(stage)?,None=>vertex.clone()};
        Ok([vertex,fragment])
    }
    pub(crate) fn camera_generic(&self, kernel: crate::pipelines::ProgramKernel) -> Option<&'static native::Compiled> {
        self.camera_shipped(kernel,true)
    }
    pub(crate) fn constants(&self, key: GeometryKey) -> Vec<(&'static str, f64)> {
        match key.1 {
            Role::Fibre(_) | Role::ProgramCoverage {..} => Vec::new(),

            Role::OpaqueDepth
            | Role::OpaqueSingleDepth
            | Role::Visibility
            | Role::VisibilitySingle
            | Role::VisibilityMasked
            | Role::TransparentFragments
            | Role::MaskedDepth {..}
            | Role::ProgramControls {..}
            | Role::Controls(_)
            | Role::TransparentControls(_) => Vec::new(),
        }
    }
}

impl SlangForward {
    fn probe_fixed(&self,kernel:crate::pipelines::ProgramKernel)->Option<&'static native::Compiled> {
        if let crate::pipelines::ProgramKernel::Probes {features,directional}=kernel
            && self.scene.medium.is_none()
            && ((features==0 && self.scene.programs.is_none() && self.scene.attributes==0)
                || (!self.metal && !self.scene.probe_table_attributes)) {
            // Built-ins retain their full table closure. Authored materials contribute
            // their table defaults. Named inputs used only by authored programs never
            // reach this evaluator; hit records carry the actual vertex strides.
            Some(if directional {&native::PROBE_UPDATE_DIRECTIONAL_TRACE} else {&native::PROBE_UPDATE_TRACE})
        } else {None}
    }

    fn hit_entry(&self,kernel:crate::pipelines::ProgramKernel)->Entry {
        use crate::pipelines::ProgramKernel;
        let (native, module, entry, kernel_call) = match kernel {
            ProgramKernel::Gi { .. } => (&native::GI_RAY_COMPUTE, "gi_ray", "gi_programs", "gi_pixel<Key,"),
            ProgramKernel::Reflections { .. } => (&native::REFLECTIONS_HITS_COMPUTE, "reflections_hits", "reflections_programs", "reflections_pixel<Key,"),
            ProgramKernel::Probes {directional,..} => if directional {
                (&native::PROBE_UPDATE_DIRECTIONAL_TRACE,"probe_update","probe_programs","probe_directional_trace<Key,")
            } else {(&native::PROBE_UPDATE_TRACE,"probe_update","probe_programs","probe_trace<Key,")},
            ProgramKernel::Decoupled {..} => unreachable!("camera kernel handled above"),
        };
        // Programs or named attributes (VORK_ATTRIBUTES) need a per-scene compile;
        // every other kernel but the probe update (precompiled with VORK_PROBES)
        // is specialized to the scene's features.
        let (program, code) = self.scene.programs.as_deref().map_or(("NoPrograms", ""), |p| ("Programs", p.code.as_str()));
        // The registered kernel's threadgroup, on both native targets.
        let threads = native.threads;
        let (parameters, arguments) = match kernel {
            ProgramKernel::Probes { .. } => ("uint3 group:SV_GroupID,uint thread:SV_GroupIndex", "group,thread"),
            _ => ("uint3 gid:SV_DispatchThreadID", "gid"),
        };
        let type_arguments = program;
        let text = format!(
            "// Generated by slang_forward.rs: {module} with the scene's programs and attributes at ray hits.\n\
             import vork_constants;\nimport {module};\nimport surface;\nimport frame;\n{code}\
             [shader(\"compute\")]\n[numthreads({},{},{})]\n\
             void {entry}({parameters}) {{{kernel_call}{type_arguments}>({arguments});}}\n",
            threads.0, threads.1, threads.2
        );
        let specialization = match kernel {
            ProgramKernel::Reflections { features, emitter_profiles } | ProgramKernel::Gi { features, emitter_profiles } => Some((features, emitter_profiles, false)),
            ProgramKernel::Probes {features,..} => Some((features, false, false)),

            _ => None,
        };
        let text = if let Some((features, emitter_profiles, ray_shadows)) = specialization {
            crate::forward_variant::variant_module(features, ray_shadows, false, emitter_profiles, None, &text)
        } else { text };
        Entry {main:entry.into(),text:Some(text),entry:(entry,"compute"),threads,kernel:Some(kernel),program:None}
    }

    fn entry_key(&self,request:&Entry,lookup_only:bool)->anyhow::Result<blake3::Hash> {
        self.scene.entry_key(self.metal,self.ray_shadows,self.msaa,request,lookup_only,self.cache.as_ref(),&self.prepared)
    }

    pub(crate) fn compute_program(&self, kernel: crate::pipelines::ProgramKernel) -> ComputeProgram<'_> {
        use crate::pipelines::ProgramKernel;
        let module = if let Some(shader) = self.probe_fixed(kernel) {
            ComputeModule::Shipped(shader)
        } else if let Some(shader) = self.camera_fixed(kernel) {
            ComputeModule::Shipped(shader)
        } else if let Some((shader, capabilities)) = self.surface_fixed(kernel) {
            ComputeModule::Surface(shader, capabilities)
        } else {
            ComputeModule::Generated(self, match kernel {
                ProgramKernel::Decoupled { .. } => self.camera_entry(kernel),
                _ => self.hit_entry(kernel),
            })
        };
        ComputeProgram { metal: self.metal, device: &self.device, module }
    }
}

pub(crate) struct ComputeProgram<'a> {
    metal: bool,
    device: &'a wgpu::Device,
    module: ComputeModule<'a>,
}

impl<'a> ComputeProgram<'a> {
    pub(crate) fn shipped(r: &'a crate::Renderer, shader: &'static native::Compiled) -> Self {
        Self { metal: r.adapter_info.backend == wgpu::Backend::Metal, device: &r.device,
            module: ComputeModule::Shipped(shader) }
    }
    pub(crate) fn input_key(&self, lookup_only: bool) -> anyhow::Result<blake3::Hash> {
        match &self.module {
            ComputeModule::Shipped(shader) => Ok(shader.input_key(self.metal)),
            ComputeModule::Surface(shader, capabilities) => {
                let mut hash = blake3::Hasher::new();
                hash.update(shader.input_key(self.metal).as_bytes());
                hash.update(format!("{capabilities:?}").as_bytes());
                hash.update(b"surface-specialization-driver-inline-v1");
                Ok(hash.finalize())
            }
            ComputeModule::Generated(shader, request) => shader.entry_key(request, lookup_only),
        }
    }

    pub(crate) fn build(&self) -> anyhow::Result<(wgpu::ShaderModule, &'static str, Option<blake3::Hash>)> {
        Ok(match &self.module {
            ComputeModule::Generated(shader, request) => {
                let (module, input) = shader.entry_module(request)?;
                (module, request.entry.0, input)
            }
            ComputeModule::Shipped(shader) => {
                (native::shader_module(self.device, shader), shader.entry, Some(self.input_key(true)?))
            }
            ComputeModule::Surface(shader, capabilities) => {
                (native::surface_module(self.device, shader, capabilities)?, shader.entry, Some(self.input_key(true)?))
            }
        })
    }

    pub(crate) fn stored_input(&self, input: blake3::Hash) -> bool {
        match &self.module {
            ComputeModule::Generated(shader, _) => disk_cache::read(&(shader.cache)(input)).is_some(),
            _ => true,
        }
    }



}

pub(crate) use vork_slang::spirv::allow_driver_inlining;

#[cfg(test)]
mod tests {
    #[test]
    fn hit_entries_use_registered_threadgroups() -> anyhow::Result<()> {
        use crate::pipelines::ProgramKernel;
        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile),
        ))?;
        let forward = SlangForward::new(&renderer, false, false, SlangScene::default());
        for (kernel, shader) in [
            (ProgramKernel::Gi { features: 0, emitter_profiles: false }, &native::GI_RAY_COMPUTE),
            (ProgramKernel::Reflections { features: 0, emitter_profiles: false }, &native::REFLECTIONS_HITS_COMPUTE),
            (ProgramKernel::Probes { features: 0, directional: false }, &native::PROBE_UPDATE_TRACE),
            (ProgramKernel::Probes { features: 0, directional: true }, &native::PROBE_UPDATE_DIRECTIONAL_TRACE),
        ] {
            let entry = forward.hit_entry(kernel);
            assert_eq!(entry.threads, shader.threads);
            let (x, y, z) = shader.threads;
            let source = entry.text.context("missing hit shader source")?;
            assert!(source.contains(&format!("[numthreads({x},{y},{z})]")), "{}", entry.main);
        }
        Ok(())
    }

    #[test]
    fn surface_lamp_class_specializes_only_environment_recipes_and_direct_surfaces() {
        use super::{SlangScene, SURFACE_STAGE, CLOSEST_STAGE};
        let lit = SlangScene { flat_surface_lamps: true, ..Default::default() };
        // Setup-warmed recipes share one runtime flat/tree choice.
        assert_eq!(lit.surface_lamp_class(SURFACE_STAGE, false, false), None);
        assert_eq!(lit.surface_lamp_class(CLOSEST_STAGE, false, true), None);
        assert_eq!(lit.surface_lamp_class(SURFACE_STAGE, false, true), Some("-DVORK_FLAT_SURFACE_LAMPS"));
        let many = SlangScene::default();
        assert_eq!(many.surface_lamp_class(SURFACE_STAGE, false, true), None);
        let environment = SlangScene { no_local_surface_sources: true, flat_surface_lamps: true, ..Default::default() };
        for direct in [false, true] {
            assert_eq!(environment.surface_lamp_class(SURFACE_STAGE, false, direct), Some("-DVORK_NO_LOCAL_SURFACE_SOURCES"));
        }
        // Authored flight and field sources keep the local proposals.
        assert_eq!(environment.surface_lamp_class(SURFACE_STAGE, true, false), None);
        let fields = SlangScene { path_field_sources: true, ..environment };
        assert_eq!(fields.surface_lamp_class(SURFACE_STAGE, false, false), None);
    }

    use super::*;

    #[test]
    fn packaged_path_camera_leaves_environment_to_the_scene() {
        let camera = SlangScene::queued_mesh().camera.unwrap();
        assert!(camera.modules.iter().any(|(name, _)| name == "camera_dispatch"));
        assert!(camera.modules.iter().all(|(name, _)| name != "camera_environment"));
    }

    #[test]
    fn medium_callable_uses_staged_math_and_optimization() {
        let stages = SlangScene {
            medium: Some(Arc::new(crate::medium::Native::default())),
            ..Default::default()
        };
        let callable = SlangScene::default();
        for metal in [false, true] {
            let flags = |scene: &SlangScene, main, entry, inputs| {
                scene.with_entry_inputs(metal, true, false, main, None, entry, inputs, None,
                    |_, args, _, _, _| {
                        args.iter().enumerate().filter(|&(index, arg)| {
                            arg.starts_with("-O")
                                || ["-fp-mode", "-Xspirv-opt"].contains(arg)
                                || index > 0 && ["-fp-mode", "-Xspirv-opt"].contains(&args[index - 1])
                        }).map(|(_, arg)| (*arg).to_owned()).collect::<Vec<_>>()
                    })
            };
            let staged = flags(&stages, "path_raygen", ("path_raygen", if metal { "compute" } else { "raygeneration" }),
                ShaderInputs::StagedPath { medium_bounds: Some(1) });
            let separate = flags(&callable, "path_material", ("path_material", if metal { "compute" } else { "callable" }),
                ShaderInputs::PathMediumCallable { motion_grids: false, dense_grids_only: false });
            assert!(staged.ends_with(&["-fp-mode".into(), "precise".into()]));
            assert_eq!(separate, staged);
        }
    }

    /// Install-only measurement on wgpu's no-op backend: no GPU or frame work.
    #[test]
    #[ignore = "CPU shader install benchmark; set VORK_INSTALL_SCENES to a JSON array of scene paths"]
    fn cpu_shader_install_measurement() -> anyhow::Result<()> {
        let paths:Vec<PathBuf>=serde_json::from_str(&std::env::var("VORK_INSTALL_SCENES")?)?;
        let profile=std::env::var("VORK_INSTALL_PROFILE").unwrap_or_else(|_|"std/draft".into());
        let settings=vork_scene::Profile::load(&profile)?.resolve(&Default::default())?;
        let kind=std::env::var("VORK_INSTALL_KIND").unwrap_or_else(|_|"still".into());
        let renderer=pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        for path in paths {
            let mut scene=crate::load_with_settings(&path,settings.clone(),None)?;
            // Measure the profile's own install, not the no-op device's denoiser fallback.
            scene.render.settings.fallback=None;
            let options=match kind.as_str() {
                "still"=>crate::shot::install_plan(&renderer,&mut scene,
                    crate::ReadbackOutputs {color:true,..Default::default()},1,false,vork_time::Request::Numeric(2.5),Default::default(),None,&Default::default(),false)?.options,
                "check"=>crate::InstallOptions {variants:crate::pipelines::VariantCompile::Setup,..Default::default()},
                _=>anyhow::bail!("VORK_INSTALL_KIND must be still or check"),
            };
            let creations=crate::timing::creations(&renderer.device).len();
            let start=std::time::Instant::now();
            let installed=renderer.install_with_options(scene,path.parent().unwrap_or(std::path::Path::new(".")),
                options)?;
            let (passes,truncated)=vork_slang::progress::passes(start,std::time::Instant::now());
            anyhow::ensure!(!truncated,"install compiler timeline truncated");
            let frontend=passes.iter().filter(|(kind,_,_)|*kind==vork_slang::progress::Pass::FrontEnd).count();
            let codegen=passes.len()-frontend;
            let busy=|pass|passes.iter().filter(|(kind,_,_)|*kind==pass).map(|(_,start,end)|(*end-*start).as_secs_f64()*1000.).sum::<f64>();
            println!("CPU_INSTALL {}",serde_json::json!({"scene":path,"kind":kind,"install_ms":installed.install_time.as_secs_f64()*1000.,"pipeline_ms":installed.pipeline_ms,"frontend_passes":frontend,"codegen_passes":codegen,"frontend_busy_ms":busy(vork_slang::progress::Pass::FrontEnd),"codegen_busy_ms":busy(vork_slang::progress::Pass::CodeGeneration),"shader_creation":crate::timing::creations(&renderer.device).into_iter().skip(creations).collect::<Vec<_>>()}));
        }
        Ok(())
    }

    #[test]
    fn raster_hit_requests_share_small_attribute_widths() {
        let fingerprint = |attributes, module, entry| {
            SlangScene { attributes, ..Default::default() }.test_entry_inputs(module, entry, None).1
        };
        for module in ["gi_programs", "reflections_programs", "probe_programs"] {
            let hit = |width| fingerprint(width, module, (module, "compute"));
            let shared = hit(1);
            for width in 2..=4 {
                assert_eq!(hit(width), shared, "{module}, width {width}");
            }
            assert_ne!(hit(0), shared);
            assert_ne!(hit(5), shared);
        }
        let vertex = |width| fingerprint(width, "depth", ("main_vs", "vertex"));
        assert_ne!(vertex(1), vertex(2));
    }

    #[test]
    fn raster_lighting_omits_spread_only_with_an_installed_light_proof() {
        use crate::pipelines::ShadeStage;
        let requests = [
            ("gi_programs", ProgramKernel::Gi { features: 0, emitter_profiles: false }),
            ("reflections_programs", ProgramKernel::Reflections { features: 0, emitter_profiles: false }),
            ("decoupled_programs", ProgramKernel::Decoupled {
                stage: ShadeStage::EvaluateOpaque, features: 0, subsurface: false,
                emitter_profiles: false, boundaries: 0,
            }),
        ];
        for (module, kernel) in requests {
            for area_spread in [None, Some(true), Some(false)] {
                let scene = SlangScene { area_spread, ..Default::default() };
                let (flags, _) = scene.test_entry_inputs(module, (module, "compute"), Some(kernel));
                assert_eq!(
                    flags.iter().any(|flag| flag == "-DVORK_NO_AREA_SPREAD"),
                    area_spread == Some(false),
                    "{module} with installed area spread {area_spread:?}",
                );
            }
        }
    }

    #[test]
    fn retained_camera_composition_ignores_shadow_candidates() {
        let request = |scene: SlangScene, stage| {
            let kernel = ProgramKernel::Decoupled {
                stage, features: 0, subsurface: false, emitter_profiles: false, boundaries: 0,
            };
            scene.with_entry_inputs(
                false, true, false, "decoupled_programs", None, ("decoupled_programs", "compute"),
                ShaderInputs::General(Some(kernel)), None,
                |modules, args, _, _, _| {
                    let args = args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
                    let linked_casters = modules.iter().any(|(name, source)| {
                        *name == "scene_programs" && *source != include_str!("../shaders/scene_programs.slang")
                    });
                    (args, linked_casters)
                },
            )
        };
        use crate::pipelines::ShadeStage;
        let opaque = SlangScene { no_shadow_containment: true, ..Default::default() };
        let glass = SlangScene { connection_transmission: true, shadow_capacity: 3, ..Default::default() };
        let opaque_compose = request(opaque.clone(), ShadeStage::Compose);
        let glass_compose = request(glass.clone(), ShadeStage::Compose);
        assert_eq!(opaque_compose, glass_compose);
        assert!(!glass_compose.1);
        assert_ne!(request(opaque, ShadeStage::EvaluateOpaque), request(glass, ShadeStage::EvaluateOpaque));
    }

    #[test]
    fn camera_recipe_defines_opaque_for_both_opaque_evaluators() {
        use crate::camera_native::{SCALAR_COVERAGE_ENTRY, defines};

        let opaque = "VORK_CAMERA_OPAQUE";
        for rays in [false, true] {
            assert!(!defines(rays, "evaluate").iter().any(|define| define == opaque));
            assert!(defines(rays, "evaluate_opaque").iter().any(|define| define == opaque));
        }
        assert!(defines(true, SCALAR_COVERAGE_ENTRY).iter().any(|define| define == opaque));
    }

    #[test]
    fn shared_screen_evaluator_accepts_scalar_material_coverage() -> anyhow::Result<()> {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let renderer = pollster::block_on(crate::Renderer::create(
            crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Recipes),
        ))?;
        let kernel = ProgramKernel::Decoupled {
            stage: ShadeStage::EvaluateOpaque, features: 0, subsurface: false,
            emitter_profiles: false, boundaries: 0,
        };
        let scene = SlangScene {
            surface_coverage: true,
            ..Default::default()
        };
        let selected = SlangForward::new(&renderer, true, false, scene.clone());
        let fixed = selected.camera_fixed(kernel).unwrap();
        assert_eq!(fixed.name, "camera_0_1_evaluate_opaque_scalar_coverage");
        assert_eq!(selected.camera_generic(kernel).unwrap().name, fixed.name);
        for excluded in [
            SlangScene { connection_transmission: true, ..scene.clone() },
            SlangScene { attribute_coverage: true, ..scene.clone() },
            SlangScene { evaluated_coverage: true, ..scene.clone() },
            SlangScene { aov_count: 1, ..scene.clone() },
        ] {
            let generated = SlangForward::new(&renderer, true, false, excluded);
            assert!(generated.camera_fixed(kernel).is_none());
            assert!(generated.camera_generic(kernel).is_none());
        }
        let opaque = SlangForward::new(&renderer, true, false, SlangScene::default());
        assert!(opaque.camera_fixed(kernel).is_none());
        assert_eq!(opaque.camera_generic(kernel).unwrap().name, "camera_0_1_evaluate_opaque");
        Ok(())
    }

    /// Screen camera evaluators (no ray refraction) keep #3723's table-free
    /// inputs. Their ray shadow candidates still need built-in transmission
    /// colour and contained absorption, so a scene with transmission and ray
    /// shadows takes the full candidate route through NoPrograms. An opaque bin's
    /// evaluator never follows an authored program, and a scene without
    /// attribute coverage and transmission keeps the scalar candidate route.
    #[test]
    fn screen_candidates_carry_transmission_without_the_dispatcher() -> anyhow::Result<()> {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/fixtures");
        let install = |grey: f32| -> anyhow::Result<Arc<programs::Native>> {
            let scene = crate::test_scene(serde_json::json!({
                "version": 2,
                "materials": {"tint": {"program": "tint"}},
                "nodes": [{"type": "camera", "translation": [0, 0, 5]}],
                "programs": {"tint": {"source": format!("import vork; struct Inputs {{}}; Closure surface(ShadingContext ctx, Inputs i) {{Closure c = {{}}; c.base_color = float3({grey}); return c;}}")}},
            }), &base)?;
            let instance = programs::instance(&scene, "tint")?.context("program material")?;
            programs::install(&renderer, &scene, std::iter::once(("tint", &instance)), &base, false)?
                .context("programs")?.native.context("native programs")
        };
        let kernel = ProgramKernel::Decoupled {stage: ShadeStage::EvaluateOpaque, features: 0, subsurface: false, emitter_profiles: false, boundaries: 0};
        let forward = |programs: &Arc<programs::Native>, transmission: bool, rays: bool| SlangForward::new(&renderer, rays, false,
            SlangScene {programs: Some(programs.clone()), connection_transmission: transmission, ..Default::default()});
        // Whether the candidates take the full route, and with which programs.
        let route = |forward: &SlangForward| {
            let entry = forward.camera_entry(kernel);
            forward.scene.with_entry_inputs(false, forward.ray_shadows, false, &entry.main, entry.text.as_deref(), entry.entry,
                ShaderInputs::General(entry.kernel), entry.program, |_, args, _, _, _| {
                    args.contains(&"-DVORK_PROGRAM_COVERAGE")
                })
        };
        let (light, dark) = (install(0.2)?, install(0.8)?);
        for rays in [false, true] {
            let mut masked = forward(&light, false, rays);
            masked.scene.attribute_coverage = true;
            assert_eq!(route(&masked), rays, "attribute opacity on a shadow candidate");
            for transmission in [false, true] {
                let full = route(&forward(&light, transmission, rays));
                assert_eq!(full, rays && transmission, "rays={rays}, transmission={transmission}: full candidate route");
                assert_eq!(forward(&light, transmission, rays).kernel_input_key(kernel, false)?,
                    forward(&dark, transmission, rays).kernel_input_key(kernel, false)?,
                    "rays={rays}, transmission={transmission}: an authored program edit leaves the opaque bin's evaluator unchanged");
            }
        }
        Ok(())
    }

    /// Metal refuses an array as a vertex attribute or a fragment varying. A
    /// scene with more than eight named attributes (a Gaussian capture with SH
    /// degree 2 or 3 binds 9 or 16) failed to create its raster stream modules.
    #[test]
    fn metal_stage_inputs_past_eight_attributes_are_not_arrays() -> anyhow::Result<()> {
        for attributes in [9,16,19] {
            let scene=SlangScene {attributes,..Default::default()};
            for entry in [("main_vs","vertex"),("shadow_vs","vertex"),("depth_fs","fragment")] {
                let code=scene.with_entry_inputs(true,false,false,"depth",None,entry,ShaderInputs::General(None),None,|modules,args,_,_,_| {
                    assert!(args.contains(&"-DVORK_STAGE_SCALARS"),"{args:?}");
                    vork_slang::Compiler::discover().compile_modules(modules,"depth",&[entry],args)
                })?;
                let source=String::from_utf8(code)?;
                vork_slang::metal_source::validate(&source)?;
                for line in source.lines().filter(|line|line.contains("[[attribute(") || line.contains("[[user(")) {
                    assert!(!line.contains("array<"),"{attributes} attributes, {}: {line}",entry.0);
                }
                if entry.0=="main_vs" {
                    let varyings=source.lines().filter(|line|line.contains("[[user(VARYING_ATTRIBUTE")).count();
                    assert_eq!(varyings,attributes as usize,"one varying per named attribute");
                }
            }
            let (vulkan,_)=scene.test_entry_inputs("depth",("main_vs","vertex"),None);
            assert!(!vulkan.iter().any(|arg|arg=="-DVORK_STAGE_SCALARS"),"{vulkan:?}");
        }
        let (eight,_)=SlangScene {attributes:8,..Default::default()}.test_entry_inputs("depth",("main_vs","vertex"),None);
        assert!(!eight.iter().any(|arg|arg=="-DVORK_STAGE_SCALARS"));
        Ok(())
    }

    /// Screen camera evaluators (no ray refraction) link a planned caster only
    /// for ray shadow candidates. Otherwise a caster edit must not touch an
    /// unrelated bin's evaluator: #3723 keeps those inputs table-free.
    #[test]
    fn screen_casters_reach_only_ray_shadow_candidates() -> anyhow::Result<()> {
        use crate::pipelines::{ProgramKernel, ShadeStage};
        let renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/fixtures");
        let veil = |opacity: f32| serde_json::json!({
            "source": format!("import vork; struct Inputs {{}}; Closure surface(ShadingContext ctx, Inputs i) {{Closure c = {{}}; c.geometry_opacity = ctx.POSITION.x > 0. ? {opacity} : 0.; return c;}}"),
        });
        let install = |opacity: f32| -> anyhow::Result<programs::Programs> {
            let scene = crate::test_scene(serde_json::json!({
                "version": 2,
                "materials": {"bin": {"program": "bin"}, "veil": {"program": "veil", "opacity": "transmittance"}},
                "nodes": [{"type": "camera", "translation": [0, 0, 5]}],
                "programs": {
                    "bin": {"source": "import vork; struct Inputs {}; Closure surface(ShadingContext ctx, Inputs i) {Closure c = {}; c.base_color = float3(.5); return c;}"},
                    "veil": veil(opacity),
                },
            }), &base)?;
            let instances = ["bin", "veil"].map(|name| programs::instance(&scene, name).map(|i| (name, i.expect("program material"))));
            let instances = instances.into_iter().collect::<anyhow::Result<Vec<_>>>()?;
            programs::install(&renderer, &scene, instances.iter().map(|(name, i)| (*name, i)), &base, false)?.context("programs")
        };
        let kernel = ProgramKernel::Decoupled {stage: ShadeStage::EvaluateProgram(1), features: 0, subsurface: false, emitter_profiles: false, boundaries: 0};
        let key = |programs: &programs::Programs, casters: bool, rays: bool| -> anyhow::Result<blake3::Hash> {
            let native = programs.native.clone().context("native programs")?;
            assert!(native.capabilities.coverage, "the veil's opacity varies");
            let casters = casters.then(|| programs.camera_subset(&[2].into(), 0)).transpose()?.map(Arc::new);
            let scene = SlangScene {
                programs: Some(native),
                camera_consumers: [(ShadeStage::EvaluateProgram(1), CameraConsumers {primary_transparent: Some(false), casters, ..Default::default()})].into(),
                ..Default::default()
            };
            SlangForward::new(&renderer, rays, false, scene).kernel_input_key(kernel, false)
        };
        let (light, dark) = (install(0.35)?, install(0.6)?);
        let table_free = key(&light, false, false)?;
        assert_eq!(key(&light, true, false)?, table_free, "without ray shadows no candidate reaches the caster");
        assert_eq!(key(&dark, true, false)?, table_free, "a caster edit must not touch another bin");
        let linked = key(&light, true, true)?;
        assert_ne!(linked, key(&light, false, true)?, "ray shadow candidates link the planned caster");
        assert_ne!(linked, key(&dark, true, true)?, "and follow its edits");
        Ok(())
    }

    #[test]
    fn only_lit_receiver_keys_follow_material_direction() -> anyhow::Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/toon.json");
        let scene = crate::load_scene_document(&path)?;
        let renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL,
            crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let install = |name| -> anyhow::Result<_> {
            let instance = programs::instance(&scene, name)?.context("Toon material")?;
            programs::install(&renderer, &scene, std::iter::once((name, &instance)),
                path.parent().unwrap(), false)?.context("Toon programs")
        };
        let floor = install("floor")?;
        let toon = install("toon")?;
        assert!(!floor.has_lit_direction() && toon.has_lit_direction());
        let store = tempfile::tempdir()?;
        let scene = SlangScene::queued_mesh();
        for metal in [false, true] {
            let target = PathTarget::for_keys(metal, true, disk_cache::Store::for_test(store.path().into()));
            for (mode, receiver) in [(10, false), (6, true), (26, true)] {
                let key = |scene: &SlangScene, programs| scene.path_stage_engine_key(&target, programs, mode, false);
                let ordinary = key(&scene, &floor)?.context("fixed stage")?;
                let directional = key(&scene, &toon)?.context("fixed stage")?;
                assert_eq!(ordinary != directional, receiver, "stage {mode}, metal {metal}");
                let mut setup = scene.clone();
                setup.setup_lit_direction = receiver;
                assert_eq!(key(&setup, &programs::Programs::default())?, Some(directional));
            }
        }
        Ok(())
    }

    #[test]
    fn direct_surface_and_sbt_share_the_evaluator_body() -> anyhow::Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/fixtures/path-callables.json");
        let scene = crate::load_scene_document(&path)?;
        let renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let instance = programs::instance(&scene, "probe")?.context("fixture material")?;
        let programs = programs::install(&renderer, &scene, std::iter::once(("probe", &instance)),
            path.parent().unwrap(), false)?.context("fixture programs")?;
        let (shell, units) = programs.path_stages(Some(&[1]), true, false)?;
        let unit = units[0].as_ref().context("missing SBT surface")?;
        assert!(units[1..].iter().all(Option::is_none));
        let callable = programs::callable::CALLABLE_ENTRY;
        assert_eq!(unit.code.matches(callable).count(), 1);
        let expected = unit.code.replace(callable, "public void direct_path_slot_0");
        let expected = crate::forward_variant::variant_module(0, false, false, true, None, &expected);
        let module = |name| shell.modules.iter().find(|(id, _)| id == name).map(|(_, source)| source);
        assert_eq!(module("direct_path_slot_0"), Some(&expected));
        let dispatch = module("direct_dispatch").context("missing selected-slot dispatch")?;
        assert!(dispatch.contains("case 0: direct_path_slot_0(data)"));
        assert!(!dispatch.contains("case 1:"));
        assert!(dispatch.contains("default: CallShader(slot,data)"));
        Ok(())
    }

    #[test]
    fn emitted_material_callables_have_no_dynamic_payload_chains() -> anyhow::Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/fixtures/path-callables.json");
        let scene = crate::load_scene_document(&path)?;
        let instance = programs::instance(&scene, "probe")?.context("fixture material")?;
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        let base = path.parent().unwrap();
        let programs = programs::install(&renderer, &scene,
            std::iter::once(("probe", &instance)), base, false)?
            .context("fixture programs")?;
        assert_eq!(programs.callable_slots(), vec![[1, 2, 3]],
            "surface plus coverage, emission and lit");
        let compiler = vork_slang::Compiler::discover();
        let (_, units) = programs.path_stages(None, false, false)?;
        for unit in units {
            let unit = unit.context("generated callable")?;
            let source = crate::forward_variant::variant_module(0, false, false, true, None, &unit.code);
            let material = SlangScene {
                programs: Some(Arc::new(unit)),
                hit_attribute_table: true,
                procedural_hits: true,
                mesh_surface_calls: true,
                ..Default::default()
            };
            let entry = ("path_material", "callable");
            let bytes = material.with_entry_inputs(false, true, false, "path_material",
                Some(&source), entry, ShaderInputs::General(None), None, |modules, args, _, _, _| {
                    let mut args = args.to_vec();
                    args.extend(["-profile", "spirv_1_5"]);
                    compiler.compile_modules(modules, "path_material", &[entry], &args)
                })?;
            let bytes = compiler.compact_large_callable(bytes)?;
            vork_slang::spirv::check_shader_shape(&bytes)?;
        }
        let scene = SlangScene::queued_mesh();
        // Release preparation uses a no-op device. Select the compiler target
        // explicitly so both shader interfaces are exercised on either host.
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        for mode in [8, 26] {
            let stages = scene.path_stage_code(&renderer, &programs, mode, false, None)?;
            let raygen = stages.first().context("missing lit raygen")?;
            vork_slang::spirv::check_shader_shape(&raygen.bytes)
                .with_context(|| format!("lit raygen mode {mode}"))?;
        }
        // Metal dispatches through a visible-function table with whole-value
        // payloads. The emitted hooks describe that callable interface.
        renderer.adapter_info.backend = wgpu::Backend::Metal;
        for mode in [8, 26] {
            let stages = scene.path_stage_code(&renderer, &programs, mode, false, None)
                .with_context(|| format!("Metal lit stage mode {mode}"))?;
            let (caller, units) = stages.split_first().context("missing Metal lit stage")?;
            let source = std::str::from_utf8(&caller.bytes)?;
            vork_slang::metal_source::validate(source)?;
            for hook in ["[[kernel]] void path_raygen(", "[[buffer(30)]]", "vork_metal_call("] {
                assert!(source.contains(hook), "Metal lit stage mode {mode} missing {hook}");
            }
            assert_eq!(units.len(), programs.callable_count() as usize);
            for (slot, unit) in units.iter().enumerate() {
                let source = std::str::from_utf8(&unit.bytes)?;
                vork_slang::metal_source::validate(source)?;
                for hook in ["[[kernel]] void path_material(", "[[buffer(29)]]",
                    "vork_load_payload(", "vork_store_payload("] {
                    assert!(source.contains(hook), "Metal lit stage mode {mode}, callable {slot} missing {hook}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn generated_path_query_loops_have_counted_back_edges() -> anyhow::Result<()> {
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        renderer.adapter_info.backend = wgpu::Backend::Vulkan;
        let target = PathTarget::for_loop_proof(&renderer);
        let programs = programs::Programs::default();
        let mut scene = SlangScene::queued_mesh();
        use crate::passes::path::MediumFirstOutputs;

        let check = |scene: &SlangScene, mode| -> anyhow::Result<usize> {
            let mut checked = 0;
            let stages = scene.path_stage_units(&target, &programs, mode, false, None, false)?;
            for (unit, stage) in stages.iter().enumerate() {
                vork_slang::spirv::check_shader_shape(&stage.bytes)
                    .with_context(|| format!("shader shape of path stage {mode}, unit {unit}"))?;
                vork_slang::spirv::check_engine_loop_bounds(&stage.bytes)
                    .with_context(|| format!("all loops in path stage {mode}"))?;
                checked += vork_slang::spirv::check_query_loop_bounds(&stage.bytes)
                    .with_context(|| format!("query loops in path stage {mode}"))?;
            }
            Ok(checked)
        };

        let modes = [
            2, 3, 13, 17, 32, 34, 39,
            MediumFirstOutputs::Coverage as u32,
            MediumFirstOutputs::Opaque as u32,
            MediumFirstOutputs::TriangleGuides as u32,
        ];
        let checked: usize =
            programs::parallel_map_with_limit(&modes, programs::preparation_workers(), |&mode| {
                check(&scene, mode)
            })?
            .into_iter()
            .sum();
        assert!(checked > 0, "path fixtures did not instantiate any candidate loops");
        scene.pane_connection = true;
        scene.triangle_flight = true;
        scene.procedural_hits = false;
        scene.native_curves = false;
        assert_eq!(check(&scene, 0)?, 0);
        let pane_checked = check(&scene, 9)?;
        assert!(pane_checked > 0, "pane fixture did not instantiate a candidate loop");
        Ok(())
    }

    #[test]
    fn filtered_metal_closest_emits_linkable_coverage_entry() -> anyhow::Result<()> {
        let mut renderer = pollster::block_on(crate::Renderer::create(crate::DeviceNeeds::ALL, crate::DeviceMode::Noop(crate::NoopWork::Compile)))?;
        renderer.adapter_info.backend = wgpu::Backend::Metal;
        let mut scene = SlangScene::queued_mesh();
        scene.native_triangle_closest = true;
        scene.closest_filter_programs.insert(0);
        let code = scene.path_stage_code(&renderer, &programs::Programs::default(), 2, false, None)?;
        let source = crate::passes::path::metal::filtered_caller(
            std::str::from_utf8(&code[0].bytes)?, std::str::from_utf8(&code[1].bytes)?, (64,16))?;
        assert!(source.contains("vork_triangle_coverage"));
        assert!(!source.contains("intersection_query<"));
        if let Some(directory) = std::env::var_os("VORK_INSTALLED_METAL_DIR") {
            std::fs::write(std::path::Path::new(&directory).join("closest.metal"), source)?;
        }
        Ok(())
    }

    #[test]
    fn driver_inlining_clears_only_dont_inline() {
        let words = [0x07230203u32, 0x00010500, 0, 32, 0,
            (5 << 16) | 54, 1, 2, 0xe, 3, (1 << 16) | 56,
            (3 << 16) | 71, 2, 42]; // Preserve NoContraction decorations.
        let mut code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        allow_driver_inlining(&mut code).unwrap();
        let mut expected = words;
        expected[8] = 0xc; // Preserve Pure and Const; remove only DontInline.
        assert_eq!(code, expected.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
        for tail in [vec![0u32], vec![(5 << 16) | 54, 1]] {
            let mut bad: Vec<u8> = words[..5].iter().copied().chain(tail).flat_map(u32::to_le_bytes).collect();
            assert!(allow_driver_inlining(&mut bad).is_err());
        }
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn camera_profile_follows_installed_transport() -> anyhow::Result<()> {
        let r = crate::test_renderer()?;
        let kernel=crate::pipelines::ProgramKernel::Decoupled {
            stage:crate::pipelines::ShadeStage::Classify, features:0,
            subsurface:false, emitter_profiles:false, boundaries:0,
        };
        for rays in [false,true] {
            let shader=SlangForward::new(&r,rays,false,SlangScene::default());
            assert_eq!(shader.camera_fixed(kernel).unwrap().name,
                "camera_0_0_classify");
        }
        Ok(())
    }

}


impl SlangScene {
    /// Compile-time lamp class of a Surface build. Setup recipes choose flat
    /// or tree at run time; only an environment-only scene drops the local
    /// proposals. A scene's background direct Surface also fixes a flat plan.
    fn surface_lamp_class(&self, mode: u32, flight: bool, direct: bool) -> Option<&'static str> {
        if mode != SURFACE_STAGE { return None; }
        if self.no_local_surface_sources && !self.path_field_sources && !flight && self.propagation.is_none() {
            Some("-DVORK_NO_LOCAL_SURFACE_SOURCES")
        } else if direct && self.flat_surface_lamps {
            Some("-DVORK_FLAT_SURFACE_LAMPS")
        } else {
            None
        }
    }

    pub(crate) fn queued_mesh() -> Self {
        static CAMERA: std::sync::LazyLock<Arc<crate::camera_program::Native>> = std::sync::LazyLock::new(|| {
            let modules = serde_json::from_str(
                include_str!(concat!(env!("OUT_DIR"), "/camera-dispatch-modules.json"))
            ).expect("build-generated standard camera modules");
            Arc::new(crate::camera_program::Native {modules,standard_camera:true,..Default::default()})
        });
        Self { mesh_surface_calls:true, procedural_hits:true, native_curves:true, no_points:false, attributes:0, hit_attribute_table:true, aov_count:0,
            surface_coverage:true, attribute_coverage:true, evaluated_coverage:true, connection_transmission:true,
            batch_shadow_domains:true, shadow_capacity:4, camera:Some(CAMERA.clone()),..Default::default() }
    }

    pub(crate) fn plan_surface_calls<'a>(&mut self, records: impl Iterator<Item=&'a crate::materials::MaterialRecord>) {
        let mut reachable = false;
        self.direct_surface_slots.clear();
        for record in records.filter(|record| record.tag[0] != 0) {
            // A packed closure still calls its program outside the proof domain.
            reachable = true;
            if record.tag[2] & vork_slang::registry::FLAG_CONSTANT_SURFACE == 0 {
                self.direct_surface_slots.push(record.tag[0] as usize);
            }
        }
        self.direct_surface_slots.sort_unstable();
        self.direct_surface_slots.dedup();
        self.surface_calls = Some(reachable);
    }

    pub(crate) fn single_density_stage(&self, mode: u32) -> bool {
        crate::passes::path::stages::PathStage::of(mode).straight_medium
            && self.medium.as_ref().is_some_and(|m| !m.world_only && !m.homogeneous && m.point_entries.len() == 1)
    }

    /// Build the path stages from the same installed proofs and resource ABI as compute.
    pub(crate) fn path_stage_code(&self, r: &crate::Renderer, programs: &programs::Programs, mode:u32, flight:bool, retained: Option<(&[crate::passes::path::StageCode], &[usize])>) -> anyhow::Result<Vec<crate::passes::path::StageCode>> {
        self.path_stage_units(&PathTarget::new(r), programs, mode, flight, retained, false)
    }

    pub(crate) fn path_stage_units(&self, target: &PathTarget, programs: &programs::Programs, mode: u32, flight: bool,
        retained: Option<(&[crate::passes::path::StageCode], &[usize])>, direct: bool) -> anyhow::Result<Vec<crate::passes::path::StageCode>> {
        self.build_path_stage_units(target, programs, mode, flight, retained, direct, StageBuild::Code)
            .map(|units| units.into_iter().map(|unit| unit.expect("render path stage")).collect())
    }

    pub(crate) fn check_path_stage(&self, target: &PathTarget, programs: &programs::Programs,
        mode: u32, flight: bool) -> anyhow::Result<()> {
        self.build_path_stage_units(target, programs, mode, flight, None, false, StageBuild::Check)?;
        Ok(())
    }

    /// Catalogue lookup reads current portable units through their normal cache keys.
    /// Missing prepared inputs defer admission to the worker without invoking Slang.
    pub(crate) fn installed_stage_units(&self, target: &PathTarget, programs: &programs::Programs,
        mode: u32, flight: bool) -> anyhow::Result<Vec<crate::passes::path::StageCode>> {
        self.build_path_stage_units(target, programs, mode, flight, None, false, StageBuild::Installed)?
            .into_iter().map(|unit| unit.context("missing prepared stage")).collect()
    }

    /// Planned stage units (fixed engine keys, builtin-compute flag, and callable
    /// slots) without invoking Slang. Non-fixed units appear as `None`.
    #[cfg(test)]
    pub(crate) fn path_stage_key_units(&self, target: &PathTarget, programs: &programs::Programs,
        mode: u32, flight: bool) -> anyhow::Result<Vec<Option<crate::passes::path::StageCode>>> {
        self.build_path_stage_units(target, programs, mode, flight, None, false, StageBuild::Key)
    }

    /// The cache file and compiler arguments of the shippable fixed engine this
    /// scene installs for a stage, without compiling. None for a stage whose
    /// raygen is built from scene inputs.
    #[cfg(test)]
    pub(crate) fn path_stage_engine_key(&self, target: &PathTarget, programs: &programs::Programs,
        mode: u32, flight: bool) -> anyhow::Result<Option<String>> {
        let units = self.path_stage_key_units(target, programs, mode, flight)?;
        Ok(units.into_iter().next().flatten().map(|code| String::from_utf8_lossy(&code.bytes).into_owned()))
    }

    /// Every unit's engine key, in callable order; `None` for a unit that is not a fixed engine.
    #[cfg(test)]
    pub(crate) fn path_stage_unit_keys(&self, target: &PathTarget, programs: &programs::Programs,
        mode: u32, flight: bool) -> anyhow::Result<Vec<Option<String>>> {
        let units = self.path_stage_key_units(target, programs, mode, flight)?;
        Ok(units.into_iter().map(|code| code.map(|code| String::from_utf8_lossy(&code.bytes).into_owned())).collect())
    }

    fn build_path_stage_units(&self, target: &PathTarget, programs: &programs::Programs, mode: u32, flight: bool,
        retained: Option<(&[crate::passes::path::StageCode], &[usize])>, direct: bool,
        build: StageBuild) -> anyhow::Result<Vec<Option<crate::passes::path::StageCode>>> {
        let check = build == StageBuild::Check;
        #[cfg(test)]
        let key_only = build == StageBuild::Key;
        #[cfg(not(test))]
        let key_only = false;
        // Straight transport can name the density body at install when every
        // bounded carrier uses one program. Each carrier still supplies its own
        // transform and input base.
        use crate::passes::path::stages::{Launch, PathStage, Sensor};
        let requested = PathStage::of(mode);
        let stage_variant = crate::passes::path::StageVariant::select(mode,
            self.medium.as_ref().is_some_and(|m| m.repeated_homogeneous_binding),
            self.camera.as_ref().is_some_and(|camera| camera.sensor));
        let single_density = direct && self.single_density_stage(mode);
        // Only a reflecting lit closure can introduce a film response after surface evaluation.
        let no_film = requested.film && self.surface_response.no_film() && !programs.has_reflecting_lit();
        use crate::passes::path::MediumFirstOutputs;
        let stage = mode;
        let variant = MediumFirstOutputs::from_stage(mode);
        let opaque_medium_outputs = variant == Some(MediumFirstOutputs::Opaque);
        let medium_first_outputs = variant.is_some();
        // A variant has its own entry and material table; every other fact is its stage's.
        let mode = requested.installs_for();
        let row = PathStage::of(mode);
        let lit_direction = row.lit_direction && (self.setup_lit_direction || programs.has_lit_direction());
        let material_stage = requested.material_table;
        let mut scene=Self::queued_mesh();
        if variant == Some(MediumFirstOutputs::TriangleGuides) { scene.native_curves = false; }
        if mode == 0 { scene.native_curves = self.native_curves; }
        // Fixed traversal engines decode the candidate geometry type at traversal.
        // Setup and scene installs must share these engines across geometry mixes.
        let mut medium_bounds = None;
        let (units, first_medium_unit) = {
            scene.mesh_surface_calls = true;
            // Every material-table stage uses the same surface callable bank.
            // The check builds that bank with mode 0, which is always reachable.
            let requested = if direct && mode == 0 && !self.direct_surface_slots.is_empty() {
                Some(self.direct_surface_slots.as_slice())
            } else if direct { None } else if material_stage && (!check || mode == 0) {
                retained.map(|(_, slots)| slots)
            } else { Some(&[][..]) };
            let (mut shell,mut units)=programs.path_stages(requested, direct && mode == 0, lit_direction)?;
            let first_medium_unit = units.len();
            if row.hair {
                shell.modules.push(("hair_lighting".into(), include_str!("../shaders/programs/hair_lighting.slang").into()));
            }
            if row.medium_calls || (row.volume_sources && self.medium.as_ref().is_some_and(|m| m.volume_emitters)) {
                medium_bounds = Some(1); // One bounded component is cached locally.
                let payload="import vork_medium_point; public struct MediumCall { public float3 position; public float3 local_position; public uint base; public float wavelength; public MediumSample sample; };";
                shell.modules.push(("medium_call".into(),payload.into()));
                let mut dispatch = direct.then(|| programs::callable::DirectDispatch::new("medium_call", "MediumCall"));
                if let Some(native)=&self.medium {
                    anyhow::ensure!(native.modules.len() == native.point_entries.len(), "medium module and entry counts differ");
                    let medium_shell = shell.clone();
                    for ((name,source),entry) in native.modules.iter().zip(&native.point_entries) {
                        let mut unit=medium_shell.clone();
                        unit.include.extend(native.includes.clone());
                        unit.modules.push((name.clone(),source.clone()));
                        let source = |declaration: &str| format!("import medium_call; import vork_medium_point; import frame; import vork; import material; import {name}; {declaration}(inout MediumCall data) {{let m={entry}(data.local_position,frame.scene.x,data.base,data.position,data.wavelength);data.sample=MediumSample(m.absorption,m.scattering,m.emission,medium_phase_parameter(m.anisotropy,m.diameter));}}");
                        unit.code = source(programs::callable::CALLABLE_ENTRY);
                        if let Some(dispatch) = &mut dispatch { dispatch.add(&mut shell, &unit, units.len(), source)?; }
                        units.push(Some(unit));
                    }
                }
                if let Some(dispatch) = dispatch { dispatch.finish(&mut shell)?; }
                let binding = include_str!("passes/path_medium_binding.slang");
                let point = if stage_variant.repeated_binding {
                    // Keep the ordinary module and its installed cache key identical
                    // for every scene that cannot reuse a coefficient evaluation.
                    format!("#define path_medium_coefficients path_uncached_coefficients\n{binding}\n#undef path_medium_coefficients\n{}",
                        include_str!("passes/path_medium_binding_cache.slang"))
                } else { binding.into() };
                scene.medium=Some(Arc::new(crate::medium::Native {
                    point,world_only:true,opaque_views:false,local_lights:true,punctual_lights:true,
                    spatial_majorants: self.medium.as_ref().is_some_and(|m| m.spatial_majorants),
                    motion_grids: direct && self.medium.as_ref().is_some_and(|native| native.motion_grids),
                    dense_grids_only: direct && self.medium.as_ref().is_some_and(|native| native.motion_grids && native.dense_grids_only),
                    ..Default::default()
                }));
            }
            if direct {
                scene.revision_files = self.revision_files.clone();
                scene.installed_inputs = self.installed_inputs.clone();
                if mode == 0 {
                    shell.code = format!("import direct_dispatch;\n#define VORK_DIRECT_SURFACE 1\n{}", shell.code);
                } else {
                    let medium = Arc::make_mut(scene.medium.as_mut().context("direct medium stage without a medium")?);
                    let (module, call) = if single_density {
                        let entry = format!("direct_path_slot_{first_medium_unit}");
                        let call = format!("{entry}(payload)");
                        (entry, call)
                    } else {
                        ("direct_dispatch".to_owned(), "direct_path_call(slot,payload)".to_owned())
                    };
                    medium.point = format!("import {module};\n#define VORK_DIRECT_MEDIUM(slot,payload) {call}\n{}", medium.point);
                }
            }
            scene.programs=Some(Arc::new(shell));
            (units, first_medium_unit)
        };
        let inline_flight = row.inline_flight && self.propagation.is_some();
        if inline_flight {
            scene.attribute_coverage = self.attribute_coverage;
            scene.propagation = self.propagation.clone();
            scene.revision_files = self.revision_files.clone();
            scene.installed_inputs = self.installed_inputs.clone();
        }
        scene.queued=true;
        anyhow::ensure!(!requested.entry.is_empty(), "path stage {stage} has no program of its own");
        let entry = requested.entry.to_string();
        let stage_source = include_str!("passes/path_stages.slang");
        let lit_receiver_layout = crate::passes::path::LitReceiver::shader_layout(
            lit_direction,
        );
        let photon_source=if self.photon_bounds.is_some() && row.photon {include_str!("passes/path_photons.slang")} else {""};
        let pane_source;
        let pane_connection = matches!(mode, 0 | 9) && self.pane_connection;
        let stage_source = if pane_connection {
            pane_source = format!("#define VORK_PANE_CONNECTION 1\n#define VORK_PANE_SCALAR_MISMATCH(c) {}\n{stage_source}\n{}",
                crate::materials::PANE_SCALAR_MISMATCH, include_str!("passes/pane_connection.slang"));
            &pane_source
        } else { stage_source };
        let medium_sensor = stage_variant.medium_sensor;
        let flight_sensor = stage_variant.flight_sensor;
        let mut invocation="catcher_without_cg=catcher_pass(); catcher_enabled=has_catcher_film();".to_owned();
        if flight_sensor {
            invocation.push_str("path_camera_callable_base=path_settings.authored_flight.y+1u;");
        } else if medium_sensor {
            invocation.push_str("path_camera_callable_base=material_words[frame.medium.x+17u];");
        }
        let metal = target.metal;
        let builtin_compute = target.supports_builtin_compute && !metal && mode == SURFACE_STAGE && !flight
            && !self.surface_calls.unwrap_or_else(|| programs.has_surface_programs());
        let group_width = if builtin_compute { crate::passes::path::BUILTIN_SURFACE_WIDTH } else { crate::passes::path::GROUP_WIDTH };
        // The indirect dimension kernel and stage entry use the same grid. Keep the source
        // portable between release preparation and real Metal devices.
        let group_row = if metal {
            target.group_row
        } else { 1 };
        let wrapper=if builtin_compute {
            format!("[shader(\"compute\")][numthreads({group_width},1,1)] void path_raygen(uint3 id:SV_DispatchThreadID) {{ uint word=path_settings.propagation.z==PATH_MARKER_WALK_EXIT ? PATH_QUEUE_WALK_EXIT : PATH_QUEUE_SURFACE; if(id.x < path_pixels[header(word)]) {{ {invocation} shade_opaque<NoPrograms>(id); }} }}")
        } else if metal {
            let entry=entry.replace("DispatchRaysIndex()", "id").replace("DispatchRaysDimensions().x", "path_settings.metal_dispatch.y");
            let bound=match row.launch {
                Launch::Camera=>"((asuint(path_settings.adaptive.w)&PATH_ADAPTIVE)!=0u && path_settings.pool.y==1u ? path_pixels[header(path_settings.pool.w*round_words+PATH_QUEUE_SURFACE)] : path_settings.metal_dispatch.z)".to_owned(),Launch::Image=>"path_image_size().x".to_owned(),Launch::Admission=>"path_settings.metal_dispatch.z".to_owned(),Launch::CatcherCamera=>"path_pixels[PATH_CATCHER_DISPATCH]".to_owned(),Launch::Reset=>"path_settings.metal_dispatch.y".to_owned(),
                Launch::Queue(word)=>{
                    let word=row.alias().and_then(|alias| Some((alias.marker, alias.queue_word()?))).map_or_else(||word.to_string(),
                        |(marker,alternate)|format!("(path_settings.propagation.z=={marker}u ? {alternate}u : {word}u)"));
                    format!("path_pixels[header({word})]")
                }
            };
            let flatten = match row.launch {
                Launch::Camera | Launch::CatcherCamera => "if(id.x>=path_settings.metal_dispatch.z) return; if(path_settings.propagation.z==PATH_MARKER_ADMIT_CATCHER || ((asuint(path_settings.adaptive.w)&PATH_ADAPTIVE)!=0u && path_settings.pool.y==1u)) id.x+=id.y*path_settings.metal_dispatch.z;",
                Launch::Reset | Launch::Image | Launch::Admission => "",
                Launch::Queue(_) => "id.x += id.y * group_row * group_width;",
            };
            format!("[shader(\"compute\")][numthreads({group_width},1,1)] void path_raygen(uint3 id:SV_DispatchThreadID) {{ {flatten} if(id.x < {bound}) {{ {invocation} {entry}; }} }}")
        } else { format!("[shader(\"raygeneration\")] void path_raygen() {{ {invocation} {entry}; }}") };
        let body=format!("import vork_constants; import staged_transport; import frame; import variant;\n{}\nstatic const uint group_width = {group_width}u, group_row = {group_row}u;\n{lit_receiver_layout}{stage_source}\n{photon_source}\n",scene.programs.as_ref().context("missing surface programs")?.code);
        let raygen=format!("{body}{wrapper}");
        // The medium leg's callable is compiled from the raygen's own source and
        // arguments, so the leg runs the same code on either side of the call.
        let medium_leg_unit = row.medium_leg_unit && target.split_medium_leg;
        let medium_leg_source = medium_leg_unit.then(|| format!(
            "{body}{}(inout MediumLegCall call) {{ medium_leg_unit<Programs>(call); }}", programs::callable::CALLABLE_ENTRY));
        let trace_libraries = std::env::var_os("VORK_TRACE_PATH_LIBRARIES").is_some();
        path_stage_event(|| serde_json::json!({"event": "path_stage_request", "mode": mode}));
        let trace_compile = |main: &str, started: std::time::Instant| {
            let seconds = started.elapsed().as_secs_f64();
            if trace_libraries {
                vork_slang::progress::line(format!("path stage build {main} {seconds:.3}s"));
            }
            path_stage_event(|| serde_json::json!({
                "event": "path_stage_compile", "entry": main, "mode": mode, "seconds": seconds,
            }));
        };
        let compile=|scene:&Self, inputs, main:&str, entry, source:&str| {
            let stage_program = path_stage_program(main);
            let code = scene.with_entry_inputs(metal, true,false,main,Some(source),entry,inputs,None,|modules,args,ids,inputs,mut transforms| {
                // Keep the general shadow blocker's hit and optical routines out of
                // line. Surface shading samples the dielectric in its albedo integral,
                // where a native call per quadrature point slows warm frames.
                if stage_program && mode==SHADOW_SHADING_STAGE && !no_film {
                    transforms.driver_inline=false;
                }
                let compiler=vork_slang::Compiler::discover();
                let cache=|hash|target.disk_cache.path("path-stage",if main=="path_material" {2} else {1},hash);
                let mut args=args.to_vec();
                if stage_program && self.area_spread != Some(true) {
                    args.push("-DVORK_NO_AREA_SPREAD");
                }
                if stage_program && mode == 32 && single_density
                    && self.medium.as_ref().is_some_and(|medium| !medium.local_lights) {
                    args.push("-DVORK_NO_LOCAL_MEDIUM_GUIDES");
                }
                if stage_program {
                    args.extend(STAGE_PRUNES.iter().filter(|prune| prune.applies(self, mode, flight)).map(|prune| prune.define));
                }
                if !metal && main == "path_raygen" && mode == SURFACE_STAGE && !self.gltf_dielectric_specular {
                    args.push("-DVORK_OPENPBR_SPECULAR");
                }
                if main == "path_raygen" {
                    args.extend(self.surface_lamp_class(mode, flight, direct));
                }
                if stage_program && variant.is_some() && requested.material_table {
                    args.push("-DVORK_MEDIUM_CAMERA_COVERAGE");
                }
                if stage_program && variant == Some(MediumFirstOutputs::TriangleGuides) {
                    args.push("-DVORK_TRIANGLE_GUIDES");
                }
                if opaque_medium_outputs {
                    args.push("-DVORK_OPAQUE_FIRST_OUTPUTS");
                }
                if metal && stage_program && crate::proofs::Group::Coverage.disabled() {
                    args.push("-DVORK_AUDIT_COVERAGE");
                }
                if !metal {args.extend(["-profile","spirv_1_5"]);}
                if stage_program && !flight && row.lamp_hits && self.shared_lamp_hits {
                    args.push("-DVORK_SHARED_LAMP_HITS");
                }
                if metal && stage_program && mode==CLOSEST_STAGE && self.native_triangle_closest {
                    args.push("-DVORK_NATIVE_TRIANGLE_CLOSEST");
                    if !self.closest_filter_programs.is_empty() { args.push("-DVORK_FILTERED_TRIANGLE_CLOSEST"); }
                }
                if stage_program && self.photon_bounds.is_some() && row.photon {
                    args.push("-DVORK_PHOTON_CAUSTICS");
                }
                let fixed_engine = stage_program && !args.contains(&"-I") && inputs.is_empty();
                if stage_program && no_film {
                    args.push("-DVORK_NO_FILM");
                    if mode == SURFACE_STAGE && self.surface_response == SurfaceResponse::Base && !flight
                        && !self.native_curves && !pane_connection && self.photon_bounds.is_none() {
                        args.push(BASE_SURFACE);
                    }
                }
                if stage_program && inline_flight {
                    args.push("-DVORK_INLINE_FLIGHT");
                    if self.triangle_flight {
                        args.push("-DVORK_TRIANGLE_FLIGHT");
                        if !self.surface_coverage && !crate::proofs::Group::Coverage.disabled() {
                            args.push("-DVORK_FULL_FLIGHT_COVERAGE");
                        }
                    }
                }
                if stage_program && flight {
                    args.push("-DVORK_STAGED_PROPAGATION");
                }
                if main=="path_raygen" && medium_leg_unit {
                    args.push("-DVORK_MEDIUM_LEG_CALLABLE");
                }
                if stage_program && (inline_flight || row.staged_flight) {
                    args.extend(["-DVORK_STAGED_FLIGHT","-DVORK_PROPAGATION"]);
                }
                if main == "path_raygen" && mode == SURFACE_STAGE {
                    let &(variant, _, bound) = SURFACE_VARIANTS.iter()
                        .find(|(_, selector, _)| selector.is_none_or(|flag| args.contains(&flag)))
                        .expect("Surface variants need a fallback");
                    args.extend(bound);
                    path_stage_event(|| serde_json::json!({
                        "event": "path_surface_variant",
                        "variant": variant,
                        "defines": args.iter().filter(|arg| arg.starts_with("-D")).collect::<Vec<_>>(),
                    }));
                }
                let mut staged_modules;
                let modules = if !metal {
                    static BINDINGS: std::sync::LazyLock<String> = std::sync::LazyLock::new(||
                        crate::binding_abi::material_source_for(true));
                    staged_modules = modules.to_vec();
                    let bindings = staged_modules.iter_mut().find(|(name, _)| *name == "material_bindings")
                        .context("missing staged material binding declarations")?;
                    bindings.1 = BINDINGS.as_str();
                    staged_modules.as_slice()
                } else { modules };
                let entries=[entry];
                // Fixed stages with exclusively embedded imports can ship in the
                // release bundle. The target flags and full module graph are the key.
                if fixed_engine {
                    let fixed = !direct && !inline_flight;
                    let sensor_stage_53 = mode == 53 && self.camera.as_ref().is_some_and(|camera| camera.sensor);
                    let code = |bytes| {
                        let mut code = crate::passes::path::StageCode::new(bytes, fixed);
                        code.sensor_stage_53 = sensor_stage_53;
                        code
                    };
                    let engine_inputs = |args: &[&str]| {
                        let mut hash = transforms.prefix((0,0,0));
                        for part in args.iter().copied().chain(modules.iter().flat_map(|&(name, text)| [name, text])) {
                            hash.update(&(part.len() as u64).to_le_bytes());
                            hash.update(part.as_bytes());
                        }
                        hash.finalize()
                    };
                    let engine_path = |args: &[&str]| target.disk_cache.path("path-engine", 1, engine_inputs(args));
                    let read_engine = |path: &Path| {
                        if check { crate::disk_cache::read(path) }
                        else { crate::disk_cache::read_artifact(path, Some) }
                    };
                    let path = engine_path(&args);
                    if key_only {
                        let key = format!("{} {}", engine_inputs(&args).to_hex(), args.join(" "));
                        return Ok(fixed.then(|| code(key.into_bytes())));
                    }
                    if let Some(bytes) = read_engine(&path) { return Ok(Some(code(bytes))); }
                    anyhow::ensure!(build != StageBuild::Installed, "missing prepared path stage {stage}");
                    // Release preparation qualifies the fixed engine. An offline scene
                    // check only compiles a caller if the scene changes its shader code.
                    if check && !inline_flight && !medium_sensor && !flight_sensor
                        && !(metal && mode == CLOSEST_STAGE && self.native_triangle_closest)
                    {
                        return Ok(None);
                    }
                    if fixed && crate::setup_audit::enabled() {
                        anyhow::bail!("fixed path stage {stage} requires Slang compilation: {}", path.display());
                    }
                    let flight = path_compile_lock(&path);
                    let _flight = flight.lock().unwrap();
                    if let Some(bytes) = read_engine(&path) { return Ok(Some(code(bytes))); }
                    let start = std::time::Instant::now();
                    if fixed && medium_first_outputs && !self.setup_catalogue {
                        vork_slang::progress::line("Render: compiling the medium first-output pipeline for first use".into());
                    }
                    let mut bytes = compiler.compile_modules(modules, main, &entries, &args)?;
                    if transforms.localize_blends { bytes = compiler.localize_native_blends(&bytes)?; }
                    if transforms.driver_inline {
                        vork_slang::spirv::allow_driver_inlining(&mut bytes)?;
                    }
                    let _ = crate::disk_cache::write(&path, &bytes);
                    trace_compile(main, start);
                    return Ok(Some(code(bytes)));
                }
                if key_only { return Ok(None); }
                if build == StageBuild::Installed {
                    let identity = programs::cached_native_input_identity(&cache, &compiler, modules, main, &entries, &args, ids, inputs)?
                        .context("missing validated path stage inputs")?;
                    let mut hash = transforms.prefix((0, 0, 0));
                    hash.update(&identity.identity);
                    let bytes = crate::disk_cache::read(&cache(hash.finalize())).context("missing prepared path module")?;
                    return Ok(Some(crate::passes::path::StageCode::from(bytes)));
                }
                let receipt=programs::native_input_receipt_path(&cache,&compiler,modules,main,&entries,&args,ids,inputs)?;
                let flight = path_compile_lock(&receipt);
                let _flight=flight.lock().unwrap();
                let started=std::time::Instant::now();
                let (identity,prepared)=programs::native_input_identity(&cache,&compiler,modules,main,&entries,&args,ids,inputs)?;
                let (bytes,input)=programs::native_code(identity,prepared,inputs,&receipt,|identity| {
                    let mut hash=transforms.prefix((0,0,0)); hash.update(identity); cache(hash.finalize())
                },||compiler.prepare_identified_modules(modules,main,&entries,&args,ids),|p|{
                    let mut bytes=p.compile()?;
                    trace_compile(main, started);
                    if transforms.localize_blends {bytes=compiler.localize_native_blends(&bytes)?;}
                    if transforms.driver_inline {vork_slang::spirv::allow_driver_inlining(&mut bytes)?;}
                    finish_path_unit(&compiler, metal, main, bytes)
                })?;
                if let Some(installed)=&scene.installed_inputs {installed.lock().unwrap().record(&input)?;}
                anyhow::Ok(Some(crate::passes::path::StageCode::from(bytes)))
            })?;
            if target.check_spirv_shape && !metal && let Some(code) = &code {
                if builtin_compute && main == "path_raygen" {
                    vork_slang::spirv::check_compute_surface(&code.bytes)?;
                }
                let program = self.preparation_program.as_deref().unwrap_or(main);
                let kind = if entry.1 == "raygeneration" { "raygen" } else { entry.1 };
                let label = format!("{program} stage-{mode} {kind}");
                vork_slang::spirv::check_program_shape(&code.bytes, Some(&label))
                    .with_context(|| format!("stage {mode} {main} {}", code.digest))?;
            }
            anyhow::Ok(code)
        };
        if metal && mode == CLOSEST_STAGE && self.native_triangle_closest {
            let inputs = ShaderInputs::StagedPath { medium_bounds: None };
            let caller = compile(&scene,inputs,"path_raygen",("path_raygen","compute"),&raygen)?;
            if self.closest_filter_programs.is_empty() { return Ok(vec![caller]); }
            let mut coverage = self.clone();
            coverage.mesh_surface_calls = false;
            coverage.hit_attribute_table = true;
            coverage.evaluated_coverage = true;
            coverage.programs = if self.closest_filter_programs.iter().any(|&id| id != 0) {
                Some(Arc::new(programs.camera_subset(&self.closest_filter_programs, self.aov_count)?))
            } else { None };
            let dispatch = coverage.programs.as_ref().map_or("typedef NoPrograms Programs;", |p| p.code.as_str());
            let source = format!("import surface; import staged_transport; import ray_coverage;\n{dispatch}\n{}", include_str!("passes/closest_coverage.slang"));
            let mut filter = compile(&coverage,inputs,"path_coverage",("path_coverage","compute"),&source)?;
            if let Some(filter) = &mut filter { filter.fixed = coverage.programs.is_none(); }
            return Ok(vec![caller,filter]);
        }
        let mut slots = vec![0];
        if material_stage {
            slots.extend(units.iter().enumerate().filter_map(|(i, unit)|
                (!check || unit.is_some()).then_some(i + 1)));
        }
        let compile_unit = |material:&Self,inputs,main:&str,source:&str| {
            if metal {
                let begin=source.find("[shader(\"callable\")] void path_material(inout ").context("missing material entry")?;
                let signature=&source[begin..];
                let ty=signature.split_once("inout ").unwrap().1.split_whitespace().next().unwrap();
                // A visible function receives a thread-local value. A structured
                // buffer of the actual type would impose packed buffer layout.
                let evaluator=signature.replacen("[shader(\"callable\")] void path_material", "void evaluate_unit",1);
                let source=format!(r#"{prefix}{evaluator}
struct VorkPayloadRef {{ uint unused; }};
RWStructuredBuffer<VorkPayloadRef> vork_payload : register(u29);
T load_payload<T>(T witness,RWStructuredBuffer<VorkPayloadRef> p) {{ __intrinsic_asm "vork_load_payload($0,$1)"; }}
void store_payload<T>(T value,RWStructuredBuffer<VorkPayloadRef> p) {{ __intrinsic_asm "vork_store_payload($0,$1)"; }}
[shader("compute")][numthreads(1,1,1)] void path_material() {{
    {ty} witness={{}}; var data=load_payload(witness,vork_payload);
    evaluate_unit(data);
    store_payload(data,vork_payload);
}}"#,prefix=&source[..begin]);
                return compile(material,inputs,main,("path_material","compute"),&source);
            }
            compile(material,inputs,main,("path_material","callable"),source)
        };
        let build_slot = |&slot: &usize| {
            if let Some((code, changed)) = retained && !changed.contains(&slot) { return Ok(Some(code[slot].clone())); }
            if slot==0 {return compile(&scene,ShaderInputs::StagedPath { medium_bounds },"path_raygen",("path_raygen",if metal || builtin_compute {"compute"} else {"raygeneration"}),&raygen).map(|unit| unit.map(|mut code| {code.builtin_compute=builtin_compute; code}));}
            let unit=units[slot-1].as_ref().expect("requested callable stage");
            let material=Self { revision_files:self.revision_files.clone(),installed_inputs:self.installed_inputs.clone(),
                programs:Some(Arc::new(unit.clone())),aov_count:unit.aov_count,attributes:0,hit_attribute_table:true,
                program_trace:unit.requires_trace,
                procedural_hits:true,native_curves:self.native_curves,mesh_surface_calls:scene.mesh_surface_calls,..Default::default() };
            let source=crate::forward_variant::variant_module(0,false,false,true,None,&unit.code);
            let started = std::time::Instant::now();
            // These evaluators can also be linked directly into the medium
            // stage. Use its math and optimization settings at either entry.
            let inputs = if slot > first_medium_unit {
                ShaderInputs::PathMediumCallable {
                    motion_grids: self.medium.as_ref().is_some_and(|native| native.motion_grids),
                    dense_grids_only: self.medium.as_ref().is_some_and(|native| native.dense_grids_only),
                }
            } else {
                ShaderInputs::General(None)
            };
            let code = compile_unit(&material, inputs, "path_material", &source)?;
            if trace_libraries && let Some(code) = &code {
                vork_slang::progress::line(format!("path material input {slot} {} {:.6}s", code.digest, started.elapsed().as_secs_f64()));
            }
            Ok(code)
        };
        let compile_environment=|| {
            let env_scene=Self {camera:scene.camera.clone(), environment:self.environment.clone(),
                revision_files:self.revision_files.clone(),installed_inputs:self.installed_inputs.clone(),..Default::default()};
            let source=r#"import staged_transport; import frame; import camera_dispatch; import camera_environment;
                [shader("callable")] void path_material(inout PathCameraRay ray) {
                    ray.weight=primary_environment(frame.medium.z,mul(float4(ray.origin,0.),frame.environment_rotation).xyz,
                        normalize(mul(float4(ray.direction,0.),frame.environment_rotation).xyz),frame.scene.x);
                }"#;
            compile_unit(&env_scene,ShaderInputs::PathEnvironment,
                "path_environment_unit",source)
        };
        // The leg follows the propagation and camera units in the callable table.
        let append_medium_leg = |mut code: Vec<Option<crate::passes::path::StageCode>>| -> anyhow::Result<_> {
            if let Some(source) = &medium_leg_source {
                code.push(compile(&scene,ShaderInputs::StagedPath { medium_bounds },MEDIUM_LEG_MAIN,("path_material","callable"),source)?);
            }
            Ok(code)
        };
        if mode==4 && self.propagation.is_some() && self.environment.as_ref().is_some_and(|env|env.constant_camera.is_none()) {
            return Ok(vec![build_slot(&0)?,compile_environment()?]);
        }
        if row.flight == crate::passes::path::stages::Flight::Only && let Some(propagation)=&self.propagation {
            let mut code=programs::parallel_map_with_limit(&slots,4,build_slot)?;
            // Sensor tables use the slot immediately after the propagation unit.
            if !inline_flight || (mode == 52 && self.camera.as_ref().is_some_and(|c| c.sensor)) {
                let propagation_scene=Self { propagation:Some(propagation.clone()),revision_files:self.revision_files.clone(),
                    installed_inputs:self.installed_inputs.clone(),..Default::default() };
                code.push(compile_unit(&propagation_scene,ShaderInputs::StagedPath { medium_bounds: None },"path_propagation_unit",
                    include_str!("passes/path_propagation_unit.slang"))?);
            }
            if row.sensor == Sensor::Flight && let Some(camera)=&self.camera && camera.sensor {
                for unit in &camera.units {
                    let sensor_scene=Self { camera:Some(unit.clone()),revision_files:self.revision_files.clone(),
                        installed_inputs:self.installed_inputs.clone(),..Default::default() };
                    code.push(compile_unit(&sensor_scene,ShaderInputs::StagedPath { medium_bounds: None },"path_camera_unit",
                        "import camera_dispatch; [shader(\"callable\")] void path_material(inout CameraCall call) {call.ray.weight=sensor_dispatch(1u,call.base,call.sensor);}")?);
                }
            }
            return append_medium_leg(code);
        }
        let admission_environment=mode==1 && self.path_environment_prepass()
            || mode==31 && self.propagation.is_some() && self.environment.as_ref().is_some_and(|env|env.constant_camera.is_none());
        if admission_environment && self.camera.as_ref().is_none_or(|camera|camera.units.is_empty()) {
            return Ok(vec![build_slot(&0)?,compile_environment()?]);
        }
        if let Some(camera) = &self.camera && !camera.units.is_empty()
            && (matches!(row.launch, Launch::Camera | Launch::CatcherCamera) || camera.sensor && row.sensor.appends_camera_units()) {
            let mut code = programs::parallel_map(&slots, build_slot)?;
            if let Some((previous,_)) = retained {
                code.extend(previous[slots.len()..].iter().cloned().map(Some));
                return Ok(code);
            }
            for unit in &camera.units {
                let camera_scene = Self { camera:Some(unit.clone()), revision_files:self.revision_files.clone(),
                    installed_inputs:self.installed_inputs.clone(), ..Default::default() };
                code.push(compile_unit(&camera_scene,ShaderInputs::StagedPath { medium_bounds: None },"path_camera_unit",
                    "import camera_dispatch; [shader(\"callable\")] void path_material(inout CameraCall call) {if (call.sensing) call.ray.weight=sensor_dispatch(1u,call.base,call.sensor); else call.ray=camera_dispatch(1u,call.base,call.context);}")?);
            }
            if admission_environment {
                code.push(compile_environment()?);
            }
            return Ok(code);
        }
        if slots.len() == 1 {
            // Release preparation keeps each worker's checked imports for the next stage.
            return append_medium_leg(vec![build_slot(&0)?]);
        }
        append_medium_leg(programs::parallel_map(&slots, build_slot)?)
    }
}
