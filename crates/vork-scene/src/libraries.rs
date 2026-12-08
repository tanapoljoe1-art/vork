//! Bundled Slang libraries, shared by validation and every compiler workspace.
//!
//! A module named `<library>/<module>` is imported as `import <library>.<module>;`;
//! a material program is referenced as `"program": "<library>/<module>"`.
pub mod simulation;
pub mod terrain;
pub mod modelling;

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

pub struct Module {
    pub name: &'static str,
    pub source: &'static str,
    /// Whether the module exports an authored material stage rather than library functions.
    pub material: bool,
    /// Float input in stops shared by the display transform and transport.
    pub exposure_input: Option<&'static str>,
}

/// Bundled sockets can opt into the existing typed Attribute input when bound,
/// while retaining their literal type and initializer in the default variant.
pub fn attribute_input_switch(source: &str, input: &str) -> Option<String> {
    let symbol = format!("STD_ATTRIBUTE_{input}");
    let directive = format!("#ifdef {symbol}");
    source.lines().any(|line| line.trim() == directive).then_some(symbol)
}
#[derive(Clone, Copy)]
pub enum ProgramImage {
    Embedded(&'static [u8]),
    /// Path relative to the canonical executable's directory.
    File(&'static str),
}

pub struct Library {
    pub listed: bool,
    pub name: &'static str,
    /// `vork help <library>`.
    pub help: &'static str,
    /// A small ordinary scene exposing the fixed compute interfaces warmed by setup.
    pub compute_scenes: &'static [&'static str],
    pub modules: &'static [Module],
    /// Data a bundled program reads through an `Image` input the author leaves
    /// unbound. It ships with the library, like the program's source.
    pub images: &'static [ProgramData],
}
/// One bundled program's data for one unbound `Image` input (an OpenEXR source).
pub struct ProgramData {
    pub program: &'static str,
    pub input: &'static str,
    pub image: ProgramImage,
    /// The output displays this data is the program's rendering for; empty: every display. For any other
    /// display the input stays unbound.
    pub displays: &'static [crate::v2::OutputDisplay],
    /// The `[peak_luminance, reference_white]` pairs in cd/m² this data is baked for; empty: any.
    pub luminances: &'static [[f32; 2]],
    /// The input whose library data this stands in for at those displays. The program has that display's
    /// rendering only with the library's own data there: an authored binding of that input is refused.
    pub instead_of: Option<&'static str>,
    /// The enum input and token under which the program reads this data: the only value of that input the
    /// program has this display's rendering for. None: every value.
    pub read_when: Option<(&'static str, &'static str)>,
}

macro_rules! modules {
    ($library:literal: $($module:literal $material:literal $(=> $exposure:literal)?),* $(,)? $(; $root:literal)?) => {
        &[$(Module {
            name: $root,
            source: include_str!(concat!("../../../libraries/", $root, "/", $root, ".slang")),
            material: false,
            exposure_input: None,
        },)? $(Module {
            name: concat!($library, "/", $module),
            source: include_str!(concat!("../../../libraries/", $library, "/", $module, ".slang")),
            material: $material,
            exposure_input: modules!(@exposure $($exposure)?),
        }),*]
    };
    (@exposure $input:literal) => { Some($input) };
    (@exposure) => { None };
}

// The tables are statics: each is in the executable once, and `LIBRARIES` points at
// it. As consts their bytes were copied into every crate that names `LIBRARIES`
// (six copies of 3.3 MB that does not compress).
/// Blender AgX samples owned by the std display program.
static AGX_LUT: [u8; include_bytes!("../../../libraries/std/agx.exr").len()] = *include_bytes!("../../../libraries/std/agx.exr");
/// Blender's AgX view for Display P3, as its original OCIO cube (libraries/std/device-views-manifest.json).
static AGX_P3: [u8; include_bytes!("../../../libraries/std/agx-p3.exr").len()] = *include_bytes!("../../../libraries/std/agx-p3.exr");
/// Blender's "AgX - HDR 1000 nits" view, as its original OCIO cube: Rec.2100 HLG for a 1000 cd/m² display.
static AGX_HDR: [u8; include_bytes!("../../../libraries/std/agx-pq.exr").len()] = *include_bytes!("../../../libraries/std/agx-pq.exr");

pub const LIBRARIES: &[Library] = &[
    // Fundamental and hard to write correctly. `vork setup` prebuilds its programs.
    Library {
        name: "std",
        listed: true,
        help: include_str!("../../../libraries/std/HELP.txt"),
        compute_scenes: &[],
        modules: modules!("std":
            "openpbr_core" false, "texture" false, "normal_filter" false, "hair" true, "hair_bsdf" false,
            "ground" true, "soil" true, "stone" true, "terrain" true, "terrain_core" false, "terrain_scan" false,
            "height_fog" true, "camera" true, "sky" true, "environment_image" true, "grid" false, "pnanovdb" false,
            "color" false, "white_balance" false, "bloom" true, "procedurals" false, "vector" false,
            "agx" true => "exposure", "agx_destination" false, "standard" true => "exposure", "view" false, "gaussian_math" false, "gaussian" true),
        images: &[
            ProgramData { program: "std/agx", input: "lut", image: ProgramImage::Embedded(&AGX_LUT), displays: &[], luminances: &[], instead_of: None, read_when: None },
            // The destination bakes are the default look's; the other looks are baked for sRGB only.
            ProgramData { program: "std/agx", input: "destination_lut", image: ProgramImage::Embedded(&AGX_P3),
                displays: &[crate::v2::OutputDisplay::DisplayP3], luminances: &[], instead_of: Some("lut"), read_when: Some(("look", "none")) },
            // The view is published for a 1000 cd/m² display. Its two recipes are the manifest's: unit scene
            // white at 203 cd/m² (the default reference white), and the view as published (reference white 100).
            ProgramData { program: "std/agx", input: "destination_lut", image: ProgramImage::Embedded(&AGX_HDR),
                displays: &[crate::v2::OutputDisplay::Rec2100Pq, crate::v2::OutputDisplay::Rec2100Hlg],
                luminances: &[[1000., 203.], [1000., 100.]], instead_of: Some("lut"), read_when: Some(("look", "none")) },
        ],
    },
    Library {
        name: "geo",
        listed: false,
        help: include_str!("../../../libraries/geo/HELP.txt"),
        compute_scenes: &[],
        modules: &[], images: &[],
    },
    Library {
        name: "sim",
        listed: false,
        help: include_str!("../../../libraries/sim/HELP.txt"),
        compute_scenes: &[include_str!("../../../libraries/sim/smoke/compute.json"),
            RIGID_RECIPE],
        modules: modules!("sim": "sparse/grid" false, "sparse/cut_face" false, "sparse/collider_queries" false, "smoke/grid" false, "smoke/velocity" false, "smoke/advect" false, "smoke/sources" false,
            "smoke/forces" false, "smoke/divergence" false, "smoke/pressure" false, "smoke/project" false; "sim"), images: &[],
    },
    // Blender node and socket compatibility for the bridge and Blender-faithful scenes.
    Library {
        name: "blender",
        listed: true,
        help: include_str!("../../../libraries/blender/HELP.txt"),
        compute_scenes: &[],
        modules: modules!("blender":
            "nodes" false, "volume" false, "white_balance" false,
            "texture_coordinate" false, "color" false, "vector" false, "procedurals" false, "filmic" true => "exposure", "display_lut" false),
        images: &[ProgramData { program: "blender/filmic", input: "lut", image: ProgramImage::File("libraries/blender/filmic.exr"), displays: &[], luminances: &[], instead_of: None, read_when: None }],
    },
    Library {
        name: "fluid",
        listed: true,
        help: include_str!("../../../libraries/fluid/HELP.txt"),
        compute_scenes: &[],
        modules: modules!("fluid": "config" false, "solver" false, "surface" false, "whitewater" false, "film" false, "particles" false, "volume" false, "reconstruction" false, "entry" false),
        images: &[],
    },
    Library {
        name: "cloth",
        listed: true,
        help: include_str!("../../../libraries/sim/soft/cloth-help.txt"),
        compute_scenes: &[],
        modules: modules!("sim/soft":
            "solver" false, "stretch" false, "hinge" false, "body" false, "body_contacts" false,
            "body_contact_geometry" false, "body_memberships" false, "self" false, "self_geometry" false,
            "closest" false, "volume" false, "iso_constraint" false, "membrane" false, "triangle_pair" false,
            "contact" false, "contact_constraint" false, "rate" false),
        images: &[],
    },


];

impl Library {
    pub fn programs(&self) -> impl Iterator<Item = &'static str> {
        self.modules.iter().filter(|module| module.material).map(|module| module.name)
    }
}
/// Bundled material programs installed by exhaustive setup and portable preparation.
pub fn prebuilt_programs() -> impl Iterator<Item = &'static str> {
    LIBRARIES.iter().flat_map(Library::programs)
}

pub(crate) fn profile_name(name: &str) -> &str {
    if name == "std/draft" { "std/final" } else { name }
}

#[derive(Clone, Copy)]
pub(crate) enum StdJson {
    Profile,
    Fragment,
    Delivery,
}

impl StdJson {
    const ALL: [Self; 3] = [Self::Profile, Self::Fragment, Self::Delivery];

    fn directory(self) -> &'static str {
        match self {
            Self::Profile => "profiles",
            Self::Fragment => "fragments",
            Self::Delivery => "delivery",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Profile => "profile",
            Self::Fragment => "fragment",
            Self::Delivery => "delivery",
        }
    }

    fn prefix(self) -> &'static str {
        match self {
            Self::Profile | Self::Fragment => "std/",
            Self::Delivery => "std/delivery/",
        }
    }

    fn available(self, root: &Path) -> Result<Vec<String>> {
        let dir = root.join(self.directory());
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                anyhow::ensure!(root.is_dir(), "missing standard library installation at {}", root.display());
                return Ok(Vec::new());
            }
            Err(error) => return Err(error).with_context(|| format!("list {}", dir.display())),
        };
        let mut stems = Vec::new();
        for entry in entries {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == "json")
                && let Some(stem) = path.file_stem().and_then(|stem| stem.to_str())
                && valid_std_stem(stem)
                && !(matches!(self, Self::Profile) && stem == "draft")
                && path.is_file()
            {
                stems.push(stem.to_owned());
            }
        }
        stems.sort_unstable();
        Ok(stems)
    }

    pub(crate) fn path(self, root: &Path, name: &str) -> Result<PathBuf> {
        if let Some(stem) = name.strip_prefix(self.prefix()).filter(|stem| valid_std_stem(stem)) {
            let path = root.join(self.directory()).join(format!("{stem}.json"));
            match path.metadata() {
                Ok(metadata) if metadata.is_file() => return Ok(path),
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error).with_context(|| format!("inspect {}", path.display())),
            }
        }
        Err(self.unknown(root, name)?)
    }

    pub(crate) fn unknown(self, root: &Path, name: &str) -> Result<anyhow::Error> {
        let names = self.names(root)?;
        let available = if names.is_empty() { "none installed".into() } else { names.join(", ") };
        Ok(anyhow::anyhow!("unknown {} {name}; available: {available}", self.label()))
    }

    fn names(self, root: &Path) -> Result<Vec<String>> {
        Ok(self.available(root)?.into_iter().map(|stem| format!("{}{stem}", self.prefix())).collect())
    }
}

fn valid_std_stem(stem: &str) -> bool {
    !stem.is_empty() && !matches!(stem, "." | "..") && !stem.contains(['/', '\\', ':'])
}

/// Packaged data lives beside the executable. Cargo builds use the source
/// checkout when the executable has no installed std library directory.
pub(crate) fn std_json_root() -> Result<PathBuf> {
    let executable = std::env::current_exe()?;
    let executable = executable.canonicalize().unwrap_or(executable);
    Ok(std_json_root_for(&executable))
}

fn std_json_root_for(executable: &Path) -> PathBuf {
    let installed = executable.with_file_name("libraries").join("std");
    if installed.is_dir() {
        return installed;
    }
    // Cargo runs binaries from the profile directory and tests/examples from
    // its deps and examples subdirectories. A relocated binary is an install.
    let profile = Path::new(env!("OUT_DIR")).ancestors().nth(3).and_then(|p| p.canonicalize().ok());
    if let Some(profile) = profile
        && let Some(dir) = executable.parent()
        && (dir == profile || dir == profile.join("deps") || dir == profile.join("examples"))
    {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../libraries/std");
        if source.is_dir() {
            return source;
        }
    }
    installed
}

#[test]
fn relocated_program_looks_for_profiles_beside_its_executable() {
    let program = std::env::current_exe().unwrap().with_file_name("relocated").join("worker");
    let expected = program.with_file_name("libraries").join("std");
    let root = std_json_root_for(&program);
    assert_eq!(root, expected);
    let error = StdJson::Profile.path(&root, "std/final").unwrap_err();
    assert!(format!("{error:#}").contains(&expected.display().to_string()));
}

pub fn profile_names() -> Result<Vec<String>> {
    StdJson::Profile.names(&std_json_root()?)
}

/// External std recipe data to include in the release's library inventory.
pub fn std_json_inputs(source: Option<&Path>) -> Result<Vec<String>> {
    let root = match source {
        Some(source) => source.join("libraries/std"),
        None => std_json_root()?,
    };
    anyhow::ensure!(root.is_dir(), "missing std library directory {}", root.display());
    let mut paths = Vec::new();
    for kind in StdJson::ALL {
        for stem in kind.available(&root)? {
            paths.push(format!("libraries/std/{}/{stem}.json", kind.directory()));
        }
    }
    Ok(paths)
}

pub fn library(name: &str) -> Option<&'static Library> {
    LIBRARIES.iter().find(|library| library.name == name)
}
/// Every bundled module of every library.
pub fn modules() -> impl Iterator<Item = &'static Module> {
    LIBRARIES.iter().flat_map(|library| library.modules)
}
pub fn module(name: &str) -> Option<&'static Module> {
    modules().find(|module| module.name == name)
}
pub fn module_source(name: &str) -> Option<&'static str> {
    module(name).map(|module| module.source)
}
/// Resolved setup bindings from the bundled rigid solver description.
pub const RIGID_RECIPE: &str = include_str!(concat!(env!("OUT_DIR"), "/rigid_compute.json"));

/// Bindings initialized by this kernel on every simulation attempt.
pub fn rigid_attempt_scratch(unit: &str) -> &'static [&'static str] {
    let unit = unit.strip_suffix("_world").unwrap_or(unit);
    include!(concat!(env!("OUT_DIR"), "/rigid_scratch.rs"))
}

pub mod rigid_receipt { include!(concat!(env!("OUT_DIR"), "/rigid_receipt.rs")); }

/// Whole compute entries use the caller's typed bindings and dispatch.
pub fn compute_program(name: &str) -> Option<&'static str> {
    // The same vertex writer serves two sample times declared by the simulation registry.
    let name = if name == "sim/sparse_collider_midpoint" { "sim/sparse_collider_incoming" } else { name };
    // Both specializations share contact generation and solver formulas.
    // With no prescribed primitives the compiler can remove every pose override.
    macro_rules! pair_source {
        ($mode:literal, $stage:literal $(, $features:literal)*) => { concat!(
            $mode,
            include_str!(concat!(env!("OUT_DIR"), "/rigid_receipt.slang")),
            include_str!("../../../libraries/sim/rigid/pair_pose.slang"),
            $(include_str!(concat!("../../../libraries/sim/rigid/", $features)),)*
            include_str!(concat!("../../../libraries/sim/rigid/programs/", $stage, ".slang"))) };
    }
    macro_rules! pair_entries {
        ($($stage:literal $( => $features:literal)*),+) => { match name {
            $(concat!("sim/rigid_", $stage) => return Some(pair_source!("", $stage $(, $features)*)),
              concat!("sim/rigid_", $stage, "_world") =>
                  return Some(pair_source!("#define RIGID_WORLD_FEATURES_ONLY 1\n", $stage $(, $features)*)),)+
            _ => {}
        } };
    }
    pair_entries!("sphere_contact" => "pair_features.slang", "convex_axes" => "pair_features.slang" => "cached_pair.slang",
        "face_contact" => "pair_features.slang", "edge_contact" => "pair_features.slang",
        "advance_limit" => "pair_features.slang" => "cached_pair.slang", "prepare_contacts" => "cached_pair.slang",
        "solve_contacts" => "contact_impulse.slang", "dense_solve" => "contact_impulse.slang", "cache_contacts");
    macro_rules! entry {
        ("soft", "self_count") => { concat!("#define CLOTH_COUNT_ONLY\n",
            include_str!("../../../libraries/sim/soft/programs/self_generate.slang")) };
        ("rigid", "color_pairs") => { concat!(include_str!("../../../libraries/sim/rigid/contact_colour.slang"),
            include_str!("../../../libraries/sim/rigid/programs/color_pairs.slang")) };
        ("rigid", "dense_colour") => { concat!(include_str!("../../../libraries/sim/rigid/contact_colour.slang"),
            include_str!("../../../libraries/sim/rigid/programs/dense_colour.slang")) };
        ("rigid", "wake_changes") => { concat!(include_str!(concat!(env!("OUT_DIR"), "/rigid_receipt.slang")),
            include_str!("../../../libraries/sim/rigid/cached_pair.slang"),
            include_str!("../../../libraries/sim/rigid/programs/wake_changes.slang")) };
        ("rigid", $stage:tt) => { concat!(include_str!(concat!(env!("OUT_DIR"), "/rigid_receipt.slang")),
            include_str!(concat!("../../../libraries/sim/rigid/programs/", $stage, ".slang"))) };
        ($module:tt, $stage:tt) => { include_str!(concat!("../../../libraries/sim/", $module, "/programs/", $stage, ".slang")) };
    }
    macro_rules! entries {
        ($($module:tt => [$($stage:tt),+]),+) => { match name {
            $($(concat!("sim/", $module, "_", $stage) => Some(entry!($module, $stage)),)+)+
            _ => None,
        } };
    }
    entries!(
        "sparse" => ["reserve_rows", "collider_clock", "collider_incoming", "collider_vertices"],
        "soft" => ["visual","snapshot", "self_count", "self_generate", "self_refit", "self_solve", "save_tick", "start_tick", "check_tets", "finish_particles", "finish_attempt", "finish_tick", "bend", "contact", "apply_surface_contact", "surface_features", "active_contacts", "contact_patch", "assemble_contact", "refit_collider", "elastic", "predict", "publish", "reset_bend", "reset_membrane", "reset_tet", "strain", "update_velocity"],
        "smoke" => ["advect", "combustion", "forces", "divergence", "pressure", "project"],
        "rigid" => ["support_load", "wake_changes", "clock", "free_velocity", "sample_collider",
            "pose_shape", "advance_pose", "build_bounds", "color_pairs", "dense_colour", "islands", "kinematic_velocity",
            "order_pairs", "pair_offsets", "publish_instances", "query_pairs", "sort_bounds", "swept_bounds"]
    )
}
/// The library data a bundled program's unbound `Image` input reads when its result is for `display`. The
/// caller checks `luminances` against the destination's.
pub fn program_image(program: &str, input: &str, display: crate::v2::OutputDisplay) -> Option<&'static ProgramData> {
    LIBRARIES.iter().flat_map(|library| library.images)
        .find(|data| data.program == program && data.input == input && (data.displays.is_empty() || data.displays.contains(&display)))
}
impl ProgramData {
    /// Whether this data is baked for a destination of these luminances.
    pub fn baked_for(&self, peak: f32, white: f32) -> bool {
        self.luminances.is_empty() || self.luminances.contains(&[peak, white])
    }
}
/// The built-in table material and every bundled material program.
pub fn material_programs<'a>() -> impl Iterator<Item = &'a str> {
    std::iter::once("std/openpbr").chain(modules().filter(|module| module.material).map(|module| module.name))
}

/// Error-only guidance for removed module names; these never resolve to source.
pub fn removed_module(name: &str) -> Option<String> {
    let key = match name {
        "smoke" => "smoke",
        old if old.starts_with("smoke/") || old.starts_with("smoke.") => "smoke",
        "post/white_balance" | "post.white_balance" => "post/white_balance",
        "std/particles" | "std.particles" => "std/particles",
        "std/display" | "std.display" => "std/display",
        _ => return None,
    };
    Some(crate::migration::message(key, &[("name", name)]))
}

#[test]
fn permanent_std_homes_are_visible_and_unique() {
    for name in ["std/bloom", "std/procedurals", "std/vector", "std/color", "std/white_balance"] {
        assert!(library("std").unwrap().modules.iter().any(|module| module.name == name));
        assert_eq!(modules().filter(|module| module.name == name).count(), 1);
    }
}

#[test]
fn geometry_and_simulation_libraries_have_help() {
    for name in ["geo", "sim"] {
        let library = library(name).unwrap();
        assert!(!library.listed);
        assert!(library.help.starts_with(name));
    }
}

#[cfg(test)]
mod receipt_tests {
    use super::{compute_program, rigid_receipt};

    #[test]
    fn rigid_kernels_share_the_host_receipt_layout() {
        for unit in ["sim/rigid_clock", "sim/rigid_wake_changes", "sim/rigid_solve_contacts",
                     "sim/rigid_solve_contacts_world"] {
            let source = compute_program(unit).unwrap();
            for (name, offset) in [("STATUS_WORDS", rigid_receipt::STATUS_WORDS),
                                   ("WORK_WORDS", rigid_receipt::WORK_WORDS)] {
                let declaration = format!("static const uint RIGID_{name} = {offset};");
                assert!(source.contains(&declaration), "{unit} lacks {declaration}");
            }
        }
    }
}
