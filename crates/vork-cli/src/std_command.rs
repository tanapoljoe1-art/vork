//! Optional standard-library CLI registration; the renderer has no dependency on it.
use anyhow::{Context, Result};
use std::{
    io::{ErrorKind, Read},
    path::Path,
};

pub const HELP: &str = vork_std::HELP;

#[derive(clap::Args)]
#[command(after_help = crate::help_text(HELP))]
pub struct Args {
    function: String,
    /// Inline JSON, a file path, or - for stdin.
    argument: String,
}
impl Args {
    pub fn run(&self) -> Result<()> {
        let result = evaluate_argument("std", &self.function, &self.argument, |s| self.evaluate(s))
            .map_err(vork_render::failure::scene)?;
        output!("{result}");
        Ok(())
    }

    fn evaluate(&self, argument: &str) -> Result<String> {
        Ok(if self.function == "environment" {
            vork_std::environment::validate_arguments(argument)?;
            let cache = vork_render::disk_cache::Store::host();
            let read = |key| vork_render::disk_cache::read(&cache.path("std-environment", 1, key));
            let write = |key, bytes: &[u8]| {
                let _ =
                    vork_render::disk_cache::write(&cache.path("std-environment", 1, key), bytes);
            };
            let options: serde_json::Value = serde_json::from_str(argument)?;
            let file = options["file"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("environment file path"))?;
            if vork_render::footage::is_media(std::path::Path::new(file)) {
                let fps: vork_scene::Time = serde_json::from_value(
                    options
                        .get("fps")
                        .cloned()
                        .unwrap_or(vork_scene::libraries::std_helpers::EnvironmentImageOptions::DEFAULT_FPS.into()),
                )?;
                let mut source = vork_render::footage::Source::open(std::path::Path::new(file))
                    .map_err(|error| error.context(format!("open environment footage {file}")))?;
                let times = source.timeline(fps)?;
                let inputs = source.files().to_vec();
                vork_std::environment::prepare_frames(
                    argument,
                    &inputs,
                    &times,
                    |time| source.frame(time, fps, u32::MAX),
                    read,
                    write,
                )?
            } else {
                vork_std::environment::prepare(argument, read, write)?
            }
        } else if self.function == "expand" {
            let mut document = serde_json::from_str(argument)?;
            vork_render::expand_standard_geometry(&mut document, &std::env::current_dir()?)?;
            serde_json::to_string(&document)?
        } else if self.function == "geo/terrain" {
            vork_render::bake_terrain(argument)?
        } else {
            vork_std::evaluate(&self.function, argument)?
        })
    }
}

pub(crate) fn geo_document(builder: &str) -> Option<&'static str> {
    macro_rules! document {
        ($name:literal) => {{
            static TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
            let text = include_str!(concat!("../../../libraries/geo/", $name, "/HELP.txt"));
            let example = include_str!(concat!("../../../libraries/geo/", $name, "/example.json"));
            TEXT.get_or_init(|| {
                let json = serde_json::from_str::<serde_json::Value>(example)
                    .expect("valid geometry builder example");
                let argument = json.to_string().replace('\'', "'\"'\"'");
                text.replace("<!-- geo-example -->", &format!("vork geo {} '{argument}'", $name))
            }).as_str()
        }};
    }
    Some(match builder {
        "terrain" => document!("terrain"),
        "ocean" => document!("ocean"),
        "boolean" => document!("boolean"),
        "fracture" => document!("fracture"),
        "bevel" => document!("bevel"),
        "scatter" => document!("scatter"),
        _ => return None,
    })
}

fn geo_help(builder: &str) -> String {
    crate::help_text(geo_document(builder).expect("geometry builder help"))
}

#[derive(clap::Args)]
pub struct GeoArgs {
    #[command(subcommand)]
    builder: GeoBuilder,
}

#[derive(clap::Subcommand)]
enum GeoBuilder {
    /// Build an animated spectral ocean tile.
    #[command(after_help = geo_help("ocean"))]
    Ocean(GeoArgument),
    /// Build a mesh from height samples.
    #[command(after_help = crate::help::terrain_help())]
    Terrain(GeoArgument),
    /// Combine or cut closed solids.
    #[command(after_help = geo_help("boolean"))]
    Boolean(GeoArgument),
    /// Cut a closed mesh into Voronoi pieces.
    #[command(after_help = geo_help("fracture"))]
    Fracture(GeoArgument),
    /// Chamfer or round mesh edges.
    #[command(after_help = geo_help("bevel"))]
    Bevel(GeoArgument),
    /// Place instances on a triangle mesh.
    #[command(after_help = geo_help("scatter"))]
    Scatter(GeoArgument),
}

#[derive(clap::Args)]
struct GeoArgument {
    /// Inline JSON, a file path, or - for stdin.
    argument: String,
    /// Read the scene from this file instead of the argument's scene field.
    #[arg(long)]
    scene: Option<std::path::PathBuf>,
    /// Write the geometry fragment and its sidecar beside this file.
    #[arg(long)]
    output: Option<std::path::PathBuf>,
    #[arg(long, hide = true, conflicts_with = "output")]
    inline: bool,
}

enum GeoOutput {
    Published,
    Json(String),
    Scatter(vork_std::scatter::Fragment),
}

impl GeoArgs {
    pub fn run(&self) -> Result<()> {
        let (function, argument) = match &self.builder {
            GeoBuilder::Ocean(args) => ("ocean", args),
            GeoBuilder::Terrain(args) => ("terrain", args),
            GeoBuilder::Boolean(args) => ("boolean", args),
            GeoBuilder::Fracture(args) => ("fracture", args),
            GeoBuilder::Bevel(args) => ("bevel", args),
            GeoBuilder::Scatter(args) => ("scatter", args),
        };
        let result = evaluate_argument("geo", function, &argument.argument, |arg| {
            let mut options: serde_json::Value = serde_json::from_str(arg)?;
            let fields = options.as_object_mut().context("supply builder options as a JSON object")?;
            let expected_scene = r#"scene must be a v2 scene document with "version": 2 and a "nodes" array (which can be empty)"#;
            let (scene, base) = if let Some(path) = &argument.scene {
                anyhow::ensure!(!fields.contains_key("scene"), "supply --scene or a scene field");
                let path = std::path::absolute(path)?;
                let bytes = std::fs::read(&path)
                    .with_context(|| format!("read geo scene file {path:?}"))?;
                let scene = serde_json::from_str(decode(&bytes)?)
                    .with_context(|| format!("invalid JSON in geo scene file {path:?}"))?;
                (scene, path.parent().context("scene file must have a parent directory")?.to_owned())
            } else {
                (fields.remove("scene").context(expected_scene)?, std::env::current_dir()?)
            };
            anyhow::ensure!(
                scene.get("version").and_then(serde_json::Value::as_u64) == Some(2)
                    && scene.get("nodes").is_some_and(serde_json::Value::is_array),
                "{expected_scene}"
            );
            for table in ["buffers", "geometry"] {
                anyhow::ensure!(
                    scene.get(table).is_none_or(serde_json::Value::is_object),
                    "scene.{table} must be an object when present"
                );
            }
            match &self.builder {
                GeoBuilder::Fracture(_) => Ok(GeoOutput::Json(serde_json::to_string(&vork_render::fracture(&scene, options, &base)?)?)),
                GeoBuilder::Ocean(_) => vork_std::ocean::evaluate(options).map(GeoOutput::Json),
                GeoBuilder::Terrain(_) => vork_render::bake_terrain(&serde_json::to_string(&options)?).map(GeoOutput::Json),
                GeoBuilder::Boolean(_) | GeoBuilder::Bevel(_) => model_geometry(function, scene, options, &base, argument),
                GeoBuilder::Scatter(_) if options.get("volume_count").is_some() => {
                    Ok(GeoOutput::Json(serde_json::to_string(&vork_render::scatter_volume(&scene, options, &base)?)?))
                }
                GeoBuilder::Scatter(_) => vork_std::scatter::evaluate(&scene, options, &base).map(GeoOutput::Scatter),
            }
        })
        .map_err(vork_render::failure::scene)?;
        let destination = argument.output.as_deref();
        match result {
            GeoOutput::Published => Ok(()),
            GeoOutput::Json(result) => write_builder(serde_json::from_str(&result)?, destination, argument.inline, false),
            GeoOutput::Scatter(fragment) if argument.inline => write_builder(fragment.into_inline()?, destination, true, false),
            GeoOutput::Scatter(fragment) => {
                let bytes = crate::scene_writer::write_scatter(fragment, destination, &std::env::current_dir()?)
                    .map_err(vork_render::failure::scene)?;
                print_builder(bytes)
            }
        }
    }
}

pub(crate) fn write_builder(
    document: serde_json::Value,
    destination: Option<&Path>,
    inline: bool,
    simulation_reply: bool,
) -> Result<()> {
    let bytes = if inline {
        Some(serde_json::value_to_vec(&document)?)
    } else {
        crate::scene_writer::write(document, destination, &std::env::current_dir()?, simulation_reply)
            .map_err(vork_render::failure::scene)?
    };
    print_builder(bytes)
}

fn print_builder(bytes: Option<Vec<u8>>) -> Result<()> {
    if let Some(bytes) = bytes {
        output!("{}", std::str::from_utf8(&bytes)?);
    }
    Ok(())
}

fn model_geometry(
    function: &str,
    mut scene: serde_json::Value,
    mut options: serde_json::Value,
    base: &Path,
    argument: &GeoArgument,
) -> Result<GeoOutput> {
    let name = options
        .get("name")
        .and_then(serde_json::Value::as_str)
        .context("supply a string name prefix")?;
    anyhow::ensure!(
        !name.trim().is_empty() && !name.contains(['.', '/']),
        "supply a name without . or /"
    );
    let key = format!("{name}_mesh");
    anyhow::ensure!(
        scene["geometry"].get(key.as_str()).is_none(),
        "geometry {key} already exists"
    );
    options
        .as_object_mut()
        .expect("checked builder options")
        .remove("name");
    options["geo"] = function.into();
    scene["geometry"][key.as_str()] = options;
    let mut scene = vork_std::operation_graph::operand_scene(&scene, &key);
    if function == "bevel" {
        crate::scene_writer::write_bevel(&mut scene, base, &key, argument.output.as_deref(), argument.inline)?;
        return Ok(GeoOutput::Published);
    }
    vork_render::expand_standard_geometry(&mut scene, base)?;
    Ok(GeoOutput::Json(serde_json::to_string(
        &serde_json::json!({"geometry":{(key.as_str()):scene["geometry"][key.as_str()].take()}}),
    )?))
}

pub(crate) fn evaluate_argument<T>(
    library: &str,
    function: &str,
    argument: &str,
    evaluate: impl Fn(&str) -> Result<T>,
) -> Result<T> {
    evaluate_argument_with_path(library, function, argument, evaluate).map(|(value, _)| value)
}

pub(crate) fn evaluate_argument_with_path<T>(
    library: &str,
    function: &str,
    argument: &str,
    evaluate: impl Fn(&str) -> Result<T>,
) -> Result<(T, Option<std::path::PathBuf>)> {
    if argument == "-" {
        let mut bytes = Vec::new();
        std::io::stdin().read_to_end(&mut bytes)?;
        return evaluate(decode(&bytes)?).map(|value| (value, None));
    }

    // A valid JSON value wins even if a file has the same name. Successful
    // calls only parse in the evaluator. Check syntax after a failure to
    // distinguish a possible filename from a valid value with bad options.
    let mut syntax_error = None;
    if matches!(
        argument.trim_start().as_bytes().first(),
        Some(b'{' | b'[' | b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n')
    ) {
        match evaluate(argument) {
            Ok(result) => return Ok((result, None)),
            Err(error) => match serde_json::from_str::<serde_json::Value>(argument) {
                Ok(_) => return Err(error),
                Err(error) => syntax_error = Some(error),
            },
        }
    }

    let path = Path::new(argument);
    let context = || format!("read {library} argument file {path:?}");
    match std::fs::metadata(path) {
        Ok(metadata) if metadata.is_file() => {
            let bytes = std::fs::read(path).with_context(context)?;
            let invalid = || format!("invalid JSON in {library} argument file {path:?}");
            let source = decode(&bytes).with_context(invalid)?;
            evaluate(source)
                .map(|value| (value, Some(path.to_owned())))
                .or_else(|error| {
                    serde_json::from_str::<serde_json::Value>(source).with_context(invalid)?;
                    Err(error)
                })
        }
        Ok(_) => anyhow::bail!("{library} argument path {path:?} is not a regular file"),
        Err(error)
            if matches!(
                error.kind(),
                ErrorKind::NotFound | ErrorKind::NotADirectory | ErrorKind::InvalidFilename
            ) =>
        {
            let error = syntax_error.unwrap_or_else(|| {
                serde_json::from_str::<serde_json::Value>(argument).unwrap_err()
            });
            Err(anyhow::Error::new(error).context(format!(
                    "vork {library} {function} expects inline JSON, a file path, or - for stdin (no such file {path:?})"
                )))
        }
        Err(error) => Err(error).with_context(context),
    }
}

// Windows PowerShell pipes and files can begin with a UTF-8 byte-order mark.
fn decode(bytes: &[u8]) -> Result<&str> {
    Ok(std::str::from_utf8(vork_scene::diagnostics::without_bom(
        bytes,
    ))?)
}
