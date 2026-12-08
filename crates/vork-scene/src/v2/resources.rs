use super::*;
use anyhow::Context;

/// How a scene's loader reads the file a resource slot names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceRead {
    /// The file at that literal path, whatever its name.
    File,
    /// An imported asset or animation clip: the file at that literal path, a container
    /// (glTF, FBX, USD) that can read further files beside it, or a Gaussian splat.
    Asset,
    /// An image slot: a still, a movie, or, when its name has a `%d` or `%04d` field,
    /// the frames of a sequence.
    Footage,
    /// A published archive or an interchange directory.
    Take,
}

impl Scene {
    /// Resolve file-backed scene resources before writing a relocatable view.
    /// Inline source keeps its virtual filename so imports retain their base.
    pub fn make_resource_paths_absolute(&mut self, base:&Path) -> Result<()> {
        let base=std::path::absolute(base)?;
        fn absolute(file:&mut String,base:&Path) -> Result<()> {
            let path=Path::new(file);
            if path.is_relative() {*file=base.join(path).to_str().context("expanded resource path is not UTF-8")?.to_owned();}
            Ok(())
        }
        self.map_resource_paths(|file| absolute(file, &base))
    }

    /// Every external file the scene names, as authored (relative to the scene's
    /// directory unless absolute), with how its loader reads it: buffers, images,
    /// program files, clips, sound, assets, fonts and keyed font tracks. The slots
    /// `map_resource_paths` relocates, from the same inventory (`file_slots!`).
    pub fn resource_paths<'s>(&'s self) -> Vec<(&'s str, ResourceRead)> {
        let mut out = Vec::new();
        let collected: Result<()> = slots(&**self, &mut |file: &'s String, read| { out.push((file.as_str(), read)); Ok(()) }, &mut |_| Ok(()));
        collected.expect("collecting paths cannot fail");
        out
    }

    /// Remap the normalized scene's external resource slots, preserving inline data.
    pub fn map_resource_paths(&mut self, mut map: impl FnMut(&mut String) -> Result<()>) -> Result<()> {
        // Not a file: the virtual filename inline program source resolves its imports from.
        for (name, program) in &mut self.programs {
            let origin = if program.source.is_some() {
                Some(program.source_origin.get_or_insert_with(|| format!("programs.{name}")))
            } else { program.source_origin.as_mut() };
            if let Some(origin) = origin { map(origin)?; }
        }
        slots_mut(&mut **self, &mut |file, _| map(file),
            // Rebuild a font track's sampled values from its relocated authored keys.
            &mut |track| { *track = serde_json::from_value(serde_json::to_value(&*track)?)?; Ok(()) })
    }
}

/// The one inventory of a scene's file slots, written once and expanded for a shared
/// (`slots`) and a mutable (`slots_mut`) scene. Each slot is visited with how its loader
/// reads it; `track_done` follows each keyed font track. A new resource field is
/// added here and nowhere else.
macro_rules! file_slots {
    ($name:ident, $v:lifetime, $($m:tt)?) => {
        fn $name<'a>(scene: &'a $($m)? SceneFields, visit: &mut impl FnMut(&$v $($m)? String, ResourceRead) -> Result<()>,
            track_done: &mut impl FnMut(&$($m)? Track) -> Result<()>) -> Result<()> {
            use ResourceRead::{Asset, File, Footage};
            use serde_json::Value;
            /// A font value: one file or a list of files.
            fn fonts<'a>(value: &'a $($m)? Value, visit: &mut impl FnMut(&$v $($m)? String, ResourceRead) -> Result<()>) -> Result<()> {
                match value {
                    Value::String(file) => visit(file, File)?,
                    Value::Array(files) => for file in files { if let Value::String(file) = file { visit(file, File)?; } },
                    _ => {}
                }
                Ok(())
            }
            fn font_files<'a>(font: &'a $($m)? FontFiles, visit: &mut impl FnMut(&$v $($m)? String, ResourceRead) -> Result<()>) -> Result<()> {
                match font {
                    FontFiles::File(file) => visit(file, File)?,
                    FontFiles::List(files) => for file in files { visit(file, File)?; },
                }
                Ok(())
            }
            fn tracks<'a>(tracks: &'a $($m)? [Track], visit: &mut impl FnMut(&$v $($m)? String, ResourceRead) -> Result<()>,
                track_done: &mut impl FnMut(&$($m)? Track) -> Result<()>) -> Result<()> {
                for track in tracks {
                    let font = match track.path.last().map(String::as_str) { Some(field @ ("font" | "content")) => field == "font", _ => continue };
                    if matches!(track.path.as_slice(), [root, _, inputs, _] if root == "materials" && inputs == "inputs") { continue; }
                    let Keys::Inline(keys) = & $($m)? track.keys else { continue };
                    for key in keys {
                        let [_, value, ..] = & $($m)? key[..] else { continue };
                        if font { fonts(value, visit)?; continue; }
                        let Value::Array(runs) = value else { continue };
                        for run in runs {
                            let Value::Object(run) = run else { continue };
                            for (name, value) in run { if name == "font" { fonts(value, visit)?; } }
                        }
                    }
                    track_done(track)?;
                }
                Ok(())
            }
            fn walk<'a>(nodes: &'a $($m)? [Node], visit: &mut impl FnMut(&$v $($m)? String, ResourceRead) -> Result<()>,
                track_done: &mut impl FnMut(&$($m)? Track) -> Result<()>) -> Result<()> {
                for node in nodes {
                    if let Some(audio) = & $($m)? node.audio && let Some(file) = & $($m)? audio.file { visit(file, File)?; }
                    for layer in & $($m)? node.animation {
                        if let Some(clip) = & $($m)? layer.clip && let Some(file) = & $($m)? clip.file { visit(file, Asset)?; }
                        if let Some(layer_tracks) = & $($m)? layer.tracks { tracks(layer_tracks, visit, track_done)?; }
                    }
                    match & $($m)? node.kind {
                        NodeKind::Asset { file, .. } => visit(file, Asset)?,
                        NodeKind::Mesh { instances: Some(instances), .. } | NodeKind::Node { instances: Some(instances) } => {
                            if let Some(file) = & $($m)? instances.take { visit(file, ResourceRead::Take)?; }
                        }
                        NodeKind::Text { font, content, .. } => {
                            font_files(font, visit)?;
                            if let Content::Runs(runs) = content {
                                for run in runs { if let Some(font) = & $($m)? run.font { font_files(font, visit)?; } }
                            }
                        }
                        _ => {}
                    }
                    walk(& $($m)? node.children, visit, track_done)?;
                }
                Ok(())
            }
            for (_, geometry) in & $($m)? scene.geometry { if let Some(file) = & $($m)? geometry.take { visit(file, ResourceRead::Take)?; } }
            for (_, buffer) in & $($m)? scene.buffers { if let Some(file) = & $($m)? buffer.file { visit(file, File)?; } }
            for (_, image) in & $($m)? scene.images { if let Some(file) = & $($m)? image.file { visit(file, Footage)?; } }
            for (_, program) in & $($m)? scene.programs { if let Some(file) = & $($m)? program.file { visit(file, File)?; } }
            for layer in & $($m)? scene.animation {
                if let Some(clip) = & $($m)? layer.clip && let Some(file) = & $($m)? clip.file { visit(file, Asset)?; }
                if let Some(layer_tracks) = & $($m)? layer.tracks { tracks(layer_tracks, visit, track_done)?; }
            }
            walk(& $($m)? scene.nodes, visit, track_done)
        }
    };
}
// Collected paths borrow the scene; a relocation's borrow of a slot ends at each visit.
file_slots!(slots, 'a,);
file_slots!(slots_mut, '_, mut);

#[cfg(test)]
mod tests {
    use super::*;

    /// `resource_paths` reads the same file slots `map_resource_paths` relocates, each
    /// typed by how its loader reads it; both come from one inventory.
    #[test]
    fn resource_paths_are_the_relocated_slots() -> Result<()> {
        let mut scene: Scene = from_test_value(serde_json::json!({
            "version": 2,
            "geometry": {"water": {"take": "water.vtake", "attributes": {"POSITION":"p"}}},
            "buffers": {"p": {"type": "vec3", "file": "p.glb", "count": 1}},
            "images": {"brick": {"file": "tex/brick%04d.png"}},
            "animation": [{"clip": {"target": "fox", "file": "walk.glb"}}],
            "nodes": [
                {"type": "asset", "name": "fox", "file": "models/Fox%d.glb", "audio": {"file": "step.wav"},
                 "children": [{"type": "text", "name": "t", "content": [{"content": "a", "font": "b.ttf"}], "font": ["a.ttf", "c.ttf"],
                     "animation": [{"tracks": [{"path": ["font"], "keys": [[0, "keyed.ttf"], [1, ["k1.ttf", "k2.ttf"]]]}]}]}]},
                {"type": "mesh", "geometry":"water", "instances":{"take":"spray.vtake"}}, {"type": "camera"}]
        }))?;
        let mut authored = serde_json::to_value(&scene)?;
        let mut authored_files = Vec::new();
        crate::map_authored_resource_paths(&mut authored, |file| {
            authored_files.push(file.clone());
            Ok(())
        })?;
        authored_files.sort();
        let mut read: Vec<(String, ResourceRead)> = scene.resource_paths().into_iter().map(|(file, how)| (file.to_owned(), how)).collect();
        read.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(authored_files, read.iter().map(|(file, _)| file.clone()).collect::<Vec<_>>());
        let footage: Vec<_> = read.iter().filter(|(_, how)| *how == ResourceRead::Footage).map(|(file, _)| file.as_str()).collect();
        assert_eq!(footage, ["tex/brick%04d.png"], "only image slots are footage; a model named with %d is a file");
        let assets: Vec<_> = read.iter().filter(|(_, how)| *how == ResourceRead::Asset).map(|(file, _)| file.as_str()).collect();
        assert_eq!(assets, ["models/Fox%d.glb", "walk.glb"], "asset and clip slots are assets; a buffer named .glb is a file");
        let mut relocated = Vec::new();
        scene.map_resource_paths(|file| { relocated.push(file.clone()); file.insert_str(0, "moved/"); Ok(()) })?;
        relocated.sort();
        assert_eq!(read.iter().map(|(file, _)| file.clone()).collect::<Vec<_>>(), relocated);
        assert_eq!(read.iter().filter(|(_, how)| *how == ResourceRead::Take).map(|(file, _)| file.as_str()).collect::<Vec<_>>(), ["spray.vtake", "water.vtake"]);
        // Relocation rewrote every slot it visited, keyed tracks included.
        assert!(scene.resource_paths().iter().all(|(file, _)| file.starts_with("moved/")), "{:?}", scene.resource_paths());
        Ok(())
    }
}
