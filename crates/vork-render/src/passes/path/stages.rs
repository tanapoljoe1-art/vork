//! What each path stage is: one row per stage number. Every per-stage fact
//! the host reads (setup catalogue, install, dispatch and the stage build)
//! comes from this table. The numbers are the shader's stage markers and the
//! cache identities of the fixed engines, so they never change meaning.

use super::layout::{
    MARKER_ADMIT_CAMERA, MARKER_ADMIT_CATCHER, MARKER_CAMERA_BOUNDARY, MARKER_RECORD_LIT,
    MARKER_RESUME_LIT, MARKER_WALK_EXIT, MARKER_WALK_EXIT_OPTICS, MARKER_WALK_EXIT_SOURCES,
    QUEUE_ATTENUATE, QUEUE_BOUNDARY, QUEUE_CAMERA_BOUNDARY, QUEUE_CLOSEST, QUEUE_COMMIT,
    QUEUE_CONNECTION, QUEUE_FIBRE, QUEUE_FINISH, QUEUE_FIRST_OUTPUT, QUEUE_LIT_RECEIVER,
    QUEUE_MEDIUM_RESOLVE, QUEUE_MEDIUM_SOURCE, QUEUE_MISS, QUEUE_OPAQUE_ENDPOINT,
    QUEUE_REGION_PREFIX, QUEUE_SAMPLED_SOURCE, QUEUE_SHADOW_SHADE, QUEUE_SURFACE, QUEUE_WALK,
    QUEUE_WALK_EXIT,
};
use crate::slang_forward::{CLOSEST_STAGE, MEDIUM_INTEGRATION_STAGE, MEDIUM_LIGHT_SOURCES_STAGE, SHADOW_SHADING_STAGE, SURFACE_STAGE};

/// The stage that writes first-hit outputs. A medium installs one of its
/// variants (`MediumFirstOutputs`) in its place.
pub(crate) const FIRST_OUTPUTS_STAGE: u32 = 30;

/// How a stage's dispatch is sized.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Launch {
    /// Clears the round headers and region counters with a strided loop.
    Reset,
    /// Camera admission over the tile's pixels and sample planes.
    Camera,
    /// Catcher reference admission, sized by the published reference count.
    CatcherCamera,
    /// Adaptive admission over the tile's pixels.
    Admission,
    /// Sample publication over the whole image.
    Image,
    /// Indirect, from the round header word that counts this queue's entries.
    Queue(u32),
}

/// Which implementations a stage has: straight rays, propagated flight, or
/// both. Stages 46–54 implement flight directly. Camera admission, light
/// proposals, escape, arrival weighting and film publication have both.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Flight { Straight, Both, Only }

impl Flight {
    pub(crate) fn uses(self, propagation: bool) -> bool {
        self == Self::Only || self == Self::Both && propagation
    }

    /// The setup library builds each implementation once.
    pub(crate) fn implementations(self) -> &'static [bool] {
        match self { Self::Straight => &[false], Self::Both => &[false, true], Self::Only => &[true] }
    }
}

/// How an authored sensor reaches the stage.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Sensor {
    None,
    /// Camera callables are appended; the raygen is unchanged.
    Callables,
    /// The medium stage reads the sensor base from the medium table and has camera callables.
    Medium,
    /// Flight stages call sensor units after the propagation unit.
    Flight,
}

impl Sensor {
    pub(crate) fn appends_camera_units(self) -> bool {
        matches!(self, Self::Callables | Self::Medium)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// A program of its own, built by setup.
    Engine,
    /// Dispatched with another stage's program, which branches on this marker.
    Alias(u32),
    /// A shader installed in place of another stage.
    Variant(u32),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PathStage {
    pub(crate) mode: u32,
    /// The Slang call the stage's raygen makes; it also names the stage.
    pub(crate) entry: &'static str,
    pub(crate) kind: Kind,
    pub(crate) launch: Launch,
    pub(crate) flight: Flight,
    pub(crate) sensor: Sensor,
    /// The material units follow the raygen in Programs order.
    pub(crate) material_table: bool,
    /// Installation reuses the Surface stage's callable bank.
    pub(crate) surface_bank: bool,
    /// Has a second raygen without film response.
    pub(crate) film: bool,
    /// Can link its callables directly (`VORK_PATH_STAGE_SPECIALIZATION`).
    pub(crate) direct: bool,
    /// Installed only with a scene medium.
    pub(crate) requires_medium: bool,
    /// Links the medium density callables.
    pub(crate) medium_calls: bool,
    /// On ray-tracing pipelines, calls its per-chord medium leg as an engine
    /// callable after the propagation and sensor units. A resume shader per
    /// call site holds the rest of the chord loop; outside the loop the leg's
    /// own call sites no longer multiply that loop.
    pub(crate) medium_leg_unit: bool,
    /// A straight-ray medium segment stage: it can name the density body when
    /// one bounded carrier program is installed, and reuse a repeated
    /// homogeneous coefficient evaluation.
    pub(crate) straight_medium: bool,
    pub(crate) hair: bool,
    pub(crate) photon: bool,
    /// Builds the flight transport inline when the scene has propagation.
    pub(crate) inline_flight: bool,
    /// Always built with staged flight.
    pub(crate) staged_flight: bool,
    /// Appends volume-source density callables to the surface bank.
    pub(crate) volume_sources: bool,
    /// Shares lamp hits between closest-hit traversal and Surface shading
    /// when the scene's lamps allow it (`VORK_SHARED_LAMP_HITS`).
    pub(crate) lamp_hits: bool,
    /// Reads the lit closure's light direction when a program provides one
    /// (`VORK_PATH_LIT_DIRECTION`).
    pub(crate) lit_direction: bool,
    /// Walks subsurface segments and may trace the local walk TLAS.
    pub(crate) walk: bool,
    /// Its round starts by reading the closest queue.
    pub(crate) starts_closest_queue: bool,
    /// Runs only for eye paths, never in a photon light pass.
    pub(crate) eye_only: bool,
    /// Writes the control targets.
    pub(crate) controls: bool,
    /// `path_settings.propagation.z` in the first phase.
    pub(crate) marker: u32,
    /// Runs in the reflecting-lit second phase with this marker.
    pub(crate) lit_marker: Option<u32>,
    /// Setup order: longest compiler and driver work first.
    pub(crate) warm: u8,
    /// Vulkan common setup checkpoints after each group.
    pub(crate) group: u8,
}

const fn stage(mode: u32, entry: &'static str, launch: Launch) -> PathStage {
    PathStage {
        mode, entry, launch, kind: Kind::Engine, flight: Flight::Straight, sensor: Sensor::None,
        material_table: false, surface_bank: false, film: false, direct: false, requires_medium: false,
        medium_calls: false, medium_leg_unit: false, straight_medium: false, hair: false, photon: false, inline_flight: false,
        staged_flight: false, volume_sources: false, lamp_hits: false, lit_direction: false, walk: false, starts_closest_queue: false,
        eye_only: false, controls: true, marker: mode, lit_marker: None, warm: 3, group: 6,
    }
}

const fn alias(mode: u32, program: u32, word: u32) -> PathStage {
    PathStage { kind: Kind::Alias(program), ..stage(mode, "", Launch::Queue(word)) }
}

macro_rules! flags {
    ($($flag:ident),*) => { impl PathStage { $(const fn $flag(mut self) -> Self { self.$flag = true; self })* } };
}
flags!(material_table, surface_bank, film, direct, requires_medium, medium_calls, medium_leg_unit, straight_medium, hair, photon,
    inline_flight, staged_flight, volume_sources, lamp_hits, lit_direction, walk, starts_closest_queue, eye_only);

impl PathStage {
    const fn flight(mut self, flight: Flight) -> Self { self.flight = flight; self }
    const fn sensor(mut self, sensor: Sensor) -> Self { self.sensor = sensor; self }
    const fn no_controls(mut self) -> Self { self.controls = false; self }
    const fn marker(mut self, marker: u32) -> Self { self.marker = marker; self }
    const fn lit(mut self) -> Self { self.lit_marker = Some(self.marker); self }
    const fn lit_as(mut self, marker: u32) -> Self { self.lit_marker = Some(marker); self }
    const fn warm(mut self, warm: u8) -> Self { self.warm = warm; self }
    const fn group(mut self, group: u8) -> Self { self.group = group; self }
    const fn variant(self, mode: u32, entry: &'static str) -> Self {
        PathStage { kind: Kind::Variant(self.mode), ..stage(mode, entry, self.launch) }
    }
}

use Flight::{Both, Only};
use Launch::{Admission, Camera, CatcherCamera, Image, Queue, Reset};

const FIRST_OUTPUTS: PathStage = stage(FIRST_OUTPUTS_STAGE, "first_hit_outputs<Programs,Programs,false>(DispatchRaysIndex())", Queue(QUEUE_FIRST_OUTPUT))
    .material_table().surface_bank().hair().eye_only().group(0);
const MEDIUM_FIRST_OUTPUTS: &str = "first_hit_outputs<Programs,Programs,true>(DispatchRaysIndex())";

/// Engines first, in setup order (stable within a warm priority); the
/// Surface stage leads because installation builds its bank first.
pub(crate) const STAGES: [PathStage; 53] = [
    stage(SURFACE_STAGE, "shade_opaque<Programs>(DispatchRaysIndex())", Queue(QUEUE_SURFACE)).flight(Both)
        .material_table().film().direct().photon().lamp_hits().lit_as(MARKER_RESUME_LIT).warm(1).group(2),
    stage(MARKER_ADMIT_CAMERA, "admit_camera(DispatchRaysIndex())", Camera).flight(Both).photon().group(0),
    stage(CLOSEST_STAGE, "closest_hit<Programs,false>(DispatchRaysIndex())", Queue(QUEUE_CLOSEST)).material_table().surface_bank().starts_closest_queue()
        .lamp_hits().group(0),
    stage(3, "shadow_trace<Programs>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).material_table().surface_bank().lit().group(0),
    stage(4, "shade_miss(DispatchRaysIndex())", Queue(QUEUE_MISS)).flight(Both).group(0),
    stage(5, "finish_opaque(DispatchRaysIndex())", Queue(QUEUE_FINISH)).flight(Both).photon().lit().group(0),
    stage(6, "reset_all(DispatchRaysIndex(), DispatchRaysDimensions().x)", Reset).flight(Both).photon().lit_direction().group(0),
    stage(9, "resolve_vertex(DispatchRaysIndex())", Queue(QUEUE_SURFACE)).lit().group(0),
    stage(10, "prefix_regions(DispatchRaysIndex())", Queue(QUEUE_REGION_PREFIX)).group(0),
    stage(11, "scatter_material_ids(DispatchRaysIndex())", Queue(QUEUE_SURFACE)).group(0),
    stage(SHADOW_SHADING_STAGE, "shade_shadow<Programs>(DispatchRaysIndex())", Queue(QUEUE_SHADOW_SHADE))
        .material_table().surface_bank().film().lit().warm(1).group(1),
    stage(MARKER_CAMERA_BOUNDARY, "camera_boundary<Programs>(DispatchRaysIndex())", Queue(QUEUE_CAMERA_BOUNDARY)).material_table().surface_bank().group(2),
    stage(14, "prepare_boundary<Programs>(DispatchRaysIndex())", Queue(QUEUE_BOUNDARY)).material_table().surface_bank().warm(2).group(2),
    stage(15, "commit_boundary(DispatchRaysIndex())", Queue(QUEUE_COMMIT)).lit().group(2),
    stage(16, "attenuate_connection(DispatchRaysIndex())", Queue(QUEUE_ATTENUATE)).lit().group(2),
    stage(17, "walk_subsurface<SubsurfaceSegments>(DispatchRaysIndex())", Queue(QUEUE_WALK)).walk().lit(),
    stage(22, "shade_sampled_source<Programs>(DispatchRaysIndex())", Queue(QUEUE_SAMPLED_SOURCE)).material_table().surface_bank().lit().group(3),
    stage(23, "adaptive_admission(DispatchRaysIndex())", Admission).eye_only().group(0),
    stage(24, "adaptive_moments(DispatchRaysIndex())", Queue(QUEUE_FINISH)).eye_only().no_controls().lit().group(0),
    stage(25, "hair_response(DispatchRaysIndex())", Queue(QUEUE_FIBRE)).flight(Both).hair(),
    stage(26, "resolve_lit<Programs>(DispatchRaysIndex())", Queue(QUEUE_LIT_RECEIVER)).flight(Both).material_table().surface_bank()
        .lit_direction().group(4),
    stage(27, "shade_opaque_endpoint<Programs>(DispatchRaysIndex())", Queue(QUEUE_OPAQUE_ENDPOINT)).flight(Both).material_table().surface_bank().group(4),
    FIRST_OUTPUTS,
    stage(MARKER_ADMIT_CATCHER, "admit_catcher_reference(DispatchRaysIndex())", CatcherCamera).flight(Both).no_controls().group(0),
    stage(18, "resolve_catcher_film(DispatchRaysIndex())", Queue(QUEUE_FINISH)).flight(Both).no_controls().lit().group(0),
    stage(7, "publish_sample(DispatchRaysIndex())", Image).flight(Both).no_controls().group(0),
    // Lit receivers produce their lighting here; stage 26 resolves the hook.
    stage(MARKER_RECORD_LIT, "record_lit<Programs>(DispatchRaysIndex())", Queue(QUEUE_LIT_RECEIVER)).flight(Both).material_table().surface_bank()
        .lit_direction().warm(2).group(4),
    stage(MEDIUM_INTEGRATION_STAGE, "integrate_medium<Programs>(DispatchRaysIndex())", Queue(QUEUE_CLOSEST)).material_table().direct().requires_medium()
        .medium_calls().straight_medium().sensor(Sensor::Medium).warm(2),
    stage(34, "medium_connection(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).material_table().direct().requires_medium().medium_calls()
        .straight_medium().lit(),
    stage(MEDIUM_LIGHT_SOURCES_STAGE, "medium_light_sources<Programs>(DispatchRaysIndex())", Queue(QUEUE_MEDIUM_SOURCE)).flight(Both).material_table().direct()
        .requires_medium().medium_calls().warm(1),
    stage(36, "resolve_segment_light(DispatchRaysIndex())", Queue(QUEUE_MEDIUM_RESOLVE)).requires_medium().sensor(Sensor::Callables),
    stage(37, "merge_field_crossings<Programs>(DispatchRaysIndex())", Queue(QUEUE_CLOSEST)).material_table().surface_bank(),
    stage(38, "sample_field_source<Programs>(DispatchRaysIndex())", Queue(QUEUE_SURFACE)).material_table().surface_bank().volume_sources(),
    stage(39, "trace_field_blockers<Programs>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).material_table().surface_bank().lit(),
    stage(41, "measure_slab(DispatchRaysIndex())", Queue(QUEUE_SURFACE)),
    stage(42, "weight_vertex_arrivals(DispatchRaysIndex())", Queue(QUEUE_SURFACE)).flight(Both).sensor(Sensor::Callables).lit(),
    stage(43, "weight_miss_arrivals(DispatchRaysIndex())", Queue(QUEUE_MISS)).sensor(Sensor::Callables),
    stage(44, "measure_surface_optics(DispatchRaysIndex())", Queue(QUEUE_SURFACE)).lit(),
    stage(46, "closest_hit<Programs,true>(DispatchRaysIndex())", Queue(QUEUE_CLOSEST)).flight(Only).material_table().inline_flight()
        .starts_closest_queue().warm(2),
    stage(47, "propagated_shadow<Programs>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).flight(Only).material_table().lit().warm(5),
    // Both subsurface walkers publish to the exit-surface list.
    stage(48, "walk_subsurface<StagedSubsurfaceSegments>(DispatchRaysIndex())", Queue(QUEUE_WALK)).flight(Only).walk().marker(17)
        .lit().warm(5),
    stage(49, "closest_hit<Programs,true>(DispatchRaysIndex())", Queue(QUEUE_CLOSEST)).flight(Only).material_table().medium_calls()
        .medium_leg_unit().starts_closest_queue().sensor(Sensor::Flight).warm(5),
    stage(50, "propagated_shadow<Programs>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).flight(Only).material_table().medium_calls()
        .lit().warm(5),
    stage(51, "propagated_light<Programs,true>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).flight(Only).material_table()
        .staged_flight().sensor(Sensor::Flight).lit().warm(5),
    stage(52, "propagated_light<Programs,false>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).flight(Only).material_table()
        .inline_flight().staged_flight().sensor(Sensor::Flight).lit().warm(5),
    stage(53, "propagated_light<Programs,true>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).flight(Only).material_table()
        .medium_calls().staged_flight().sensor(Sensor::Flight).lit().warm(4),
    stage(54, "propagated_light<Programs,false>(DispatchRaysIndex())", Queue(QUEUE_CONNECTION)).flight(Only).material_table()
        .medium_calls().staged_flight().sensor(Sensor::Flight).lit().warm(4),
    // Shadow shading's second queue, and the second lit volume-source and
    // optics queues: their program reads the marker to pick the queue.
    alias(MARKER_WALK_EXIT, SURFACE_STAGE, QUEUE_WALK_EXIT).lit(),
    alias(MARKER_WALK_EXIT_SOURCES, 38, QUEUE_WALK_EXIT).lit(),
    alias(MARKER_WALK_EXIT_OPTICS, 44, QUEUE_WALK_EXIT).lit(),
    // Medium coverage and triangle guides keep the material table; the opaque
    // variant does not. Common setup starts the table variants with the opaque stages.
    FIRST_OUTPUTS.variant(55, MEDIUM_FIRST_OUTPUTS).material_table().warm(1).group(0),
    FIRST_OUTPUTS.variant(56, MEDIUM_FIRST_OUTPUTS),
    FIRST_OUTPUTS.variant(57, "first_hit_outputs<Programs,NoPrograms,true>(DispatchRaysIndex())").material_table().group(0),
];

/// Each round's dispatch order. The reflecting-lit phase runs the stages
/// with a lit marker, in the same order.
pub(crate) const ROUND: [u32; 42] = [
    CLOSEST_STAGE, 46, 49, 37, 32, 35, 27, 14, 10, 11, 44, 41, 38, SURFACE_STAGE, FIRST_OUTPUTS_STAGE, 25, 17, 48, 40, 45, 19, 22, 8,
    // Both surface passes publish fresh connections to their own phase header.
    // Straight connections can test transmittance on the resolved, visible
    // contribution. Authored propagation owns a sequence of ray legs.
    16, 39, 3, 47, 50, 51, 52, 53, 54, SHADOW_SHADING_STAGE, 34,
    36, 42, 9, 26, 43, 4, 15, 5,
];

const INDEX: [u8; 64] = {
    let mut index = [u8::MAX; 64];
    let mut row = 0;
    while row < STAGES.len() {
        let mode = STAGES[row].mode as usize;
        assert!(index[mode] == u8::MAX, "two rows for one path stage");
        index[mode] = row as u8;
        row += 1;
    }
    index
};

impl PathStage {
    pub(crate) fn of(mode: u32) -> &'static Self {
        INDEX.get(mode as usize).and_then(|&row| STAGES.get(row as usize))
            .unwrap_or_else(|| panic!("unknown path stage {mode}"))
    }

    /// Setup library engines in setup order.
    pub(crate) fn engines() -> impl Iterator<Item = &'static Self> {
        STAGES.iter().filter(|stage| stage.kind == Kind::Engine)
    }

    /// The stage whose program dispatches this one.
    pub(crate) fn program(&self) -> u32 {
        match self.kind { Kind::Alias(program) => program, _ => self.mode }
    }

    /// The stage this one's shader is installed for.
    pub(crate) fn installs_for(&self) -> u32 {
        match self.kind { Kind::Variant(stage) => stage, _ => self.mode }
    }

    /// The stage dispatched with this one's program and a different queue.
    pub(crate) fn alias(&self) -> Option<&'static Self> {
        STAGES.iter().find(|stage| stage.kind == Kind::Alias(self.mode))
    }

    pub(crate) fn queue_word(&self) -> Option<u32> {
        match self.launch { Launch::Queue(word) => Some(word), _ => None }
    }
}

/// The photon light pass's schedule from the eye schedule of `(step, mode)`
/// pairs: every stage except the eye-only ones, in either phase (a mode of 64
/// and up is its stage's reflecting-lit copy). An exterior camera's light
/// paths start at the camera boundary.
pub(crate) fn light_pass(eye: &[(usize, u32)], camera_exterior: bool) -> Vec<(usize, u32)> {
    let mut light = Vec::new();
    for &(step, mode) in eye {
        if !PathStage::of(mode % 64).eye_only { light.push((step, mode)); }
        if mode == 1 && camera_exterior { light.push((step, 13)); }
    }
    light
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_pass_has_no_eye_only_stage() {
        // Every stage in the base phase and every lit stage in the reflecting-lit phase.
        let eye: Vec<(usize, u32)> = STAGES.iter().map(|stage| (0, stage.mode))
            .chain(STAGES.iter().filter(|stage| stage.lit_marker.is_some()).map(|stage| (1, 64 + stage.mode)))
            .collect();
        assert!(eye.contains(&(0, 24)) && eye.contains(&(1, 64 + 24)), "adaptive moments run in both eye phases");
        for camera_exterior in [false, true] {
            let light = light_pass(&eye, camera_exterior);
            for &(_, mode) in &light {
                assert!(!PathStage::of(mode % 64).eye_only, "eye-only stage {mode} in the photon light pass");
            }
            let kept = eye.iter().filter(|&&(_, mode)| !PathStage::of(mode % 64).eye_only).count();
            assert_eq!(light.len(), kept + usize::from(camera_exterior), "the light pass keeps every other stage");
        }
    }

    #[test]
    fn stage_table_is_consistent() {
        assert_eq!(STAGES[0].mode, SURFACE_STAGE, "installation builds the Surface bank first");
        for stage in &STAGES {
            assert_eq!(PathStage::of(stage.mode).mode, stage.mode);
            match stage.kind {
                // An alias's program branches on its marker to read the alias queue.
                Kind::Alias(program) => {
                    let program = PathStage::of(program);
                    assert_eq!(program.kind, Kind::Engine, "stage {}", stage.mode);
                    assert!(stage.queue_word().is_some() && program.queue_word().is_some(), "stage {}", stage.mode);
                    assert_eq!(program.alias().map(|alias| alias.mode), Some(stage.mode));
                    assert!(ROUND.contains(&stage.mode), "alias {} is never dispatched", stage.mode);
                }
                Kind::Variant(base) => assert_eq!(PathStage::of(base).kind, Kind::Engine),
                Kind::Engine => {}
            }
        }
        for (index, &mode) in ROUND.iter().enumerate() {
            let stage = PathStage::of(mode);
            assert!(!ROUND[..index].contains(&mode), "stage {mode} twice in a round");
            assert!(stage.queue_word().is_some(), "round stage {mode} needs a queue");
            assert_eq!(stage.installs_for(), mode, "round stage {mode} is a variant");
        }
    }
}
