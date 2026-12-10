//! Author-side standard geometry expansion. Output is an ordinary buffer scene.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{collections::{BTreeMap, BTreeSet}, path::Path, sync::Arc};

/// A geometry definition that expansion evaluates: a std or geo builder.
pub(crate) fn is_generator(geometry: &Value) -> bool {
    geometry.get("std").is_some() || geometry.get("geo").is_some()
}

pub fn expand_scene(document: &mut Value, base: &Path) -> Result<()> {
    expand_scene_with(document, base, &|_, _, shape, args| super::evaluate(shape, args))
}

/// The evaluator receives the owner, authored builder options, builder name and resolved arguments.
type Evaluate<'a> = dyn Fn(&str, &Value, &str, &str) -> Result<String> + 'a;

/// Expand through the same builders with caller-owned persistence for closed inputs.
pub fn expand_scene_with(document: &mut Value, base: &Path, evaluate: &Evaluate) -> Result<()> {
    expand_geometry_with(document, base, Expansion::Complete, evaluate).map(drop)
}

/// Complete expansion publishes ordinary JSON. Loading admits the terrain used
/// by nodes and modelling operands directly as the renderer's numeric words.
pub enum Expansion<'a> {
    Complete,
    Load { operands: &'a BTreeSet<String>, erosion: &'a Erosion<'a> },
}

/// Runs one terrain's whole erosion (`terrain::Bake::erode`), so a cache can wrap all of it.
pub type Erosion<'a> = dyn Fn(&mut super::terrain::Bake, &super::terrain::Grid,
    &vork_scene::libraries::terrain::Erode, Option<&super::terrain::Bedding>) -> Result<()> + 'a;

pub type PackedColumns = BTreeMap<String, Arc<Vec<u32>>>;

/// What a load admits besides the expanded document: the drawn terrain's
/// numeric columns, and the named terrain nothing draws, still as authored.
/// A deferred entry is absent from the document's geometry table. Whoever
/// reads or rewrites geometry after loading builds it with [`pack_terrain`].
#[derive(Default)]
pub struct Packed {
    pub columns: PackedColumns,
    pub deferred: BTreeMap<String, Value>,
}

/// A terrain mesh as packed columns: the geometry entry naming them, their
/// buffer descriptors and their words.
pub struct PackedGeometry {
    pub geometry: Value,
    pub buffers: serde_json::Map<String, Value>,
    pub words: PackedColumns,
}

/// A generator's options as its builder reads them: the definition without
/// its `std`/`geo` selector, with the name of the fragment every builder
/// writes, and with a text font resolved against the scene directory. This is
/// the one admission of generator options; complete expansion serializes it
/// for the builder call and its cache key, and loading reads terrain from it.
fn builder_options<'a>(definition: &'a Value, base: &Path) -> Result<BTreeMap<&'a str, std::borrow::Cow<'a, Value>>> {
    use std::borrow::Cow;
    let options = definition.as_object().context("std geometry object")?;
    ensure!(!options.contains_key("name"), "std geometry uses its table key or inline position, not name");
    let library = if options.contains_key("geo") { "geo" } else { "std" };
    let mut argument: BTreeMap<_, _> = options.iter().filter(|(name, _)| *name != library)
        .map(|(name, value)| (name.as_str(), Cow::Borrowed(value))).collect();
    argument.insert("name", Cow::Owned(Value::from("shape")));
    if options.get("std").and_then(Value::as_str) == Some("text")
        && let Some(font) = options.get("font").and_then(Value::as_str) {
        argument.insert("font", Cow::Owned(Value::from(base.join(font).to_string_lossy().into_owned())));
    }
    Ok(argument)
}

/// A terrain definition admitted and validated, ready to build. Loading runs
/// this for every named terrain, drawn or not, so an invalid one is refused
/// with the words complete expansion and export use.
fn terrain_definition(definition: &Value) -> Result<super::terrain::Terrain> {
    use serde::Deserialize;
    // Terrain reads no files, so the scene directory is never consulted.
    let options = builder_options(definition, Path::new(""))?;
    let rows = options.iter().map(|(name, value)| (*name, value.as_ref()));
    let options = vork_scene::libraries::terrain::TerrainOptions::deserialize(
        serde::de::value::MapDeserializer::<_, serde_json::Error>::new(rows))?;
    super::terrain::Terrain::new(options)
}

/// Build one terrain definition (`{"geo":"terrain", ...}`) as packed columns.
/// Column names are content names; `reserved` holds the authored buffer names
/// they must not take.
pub fn pack_terrain(definition: Value, reserved: &BTreeSet<String>, erosion: &Erosion<'_>) -> Result<PackedGeometry> {
    let terrain = terrain_definition(&definition)?;
    // Free the authored height rows before the builder allocates the mesh columns.
    drop(definition);
    let mesh = super::terrain::packed(terrain, erosion)?;
    let mut packed = PackedGeometry { geometry: Value::Null, buffers: Default::default(), words: Default::default() };
    let mut attributes = serde_json::Map::new();
    let mut indices = Value::Null;
    for (semantic, kind, words) in mesh.columns {
        let count = u32::try_from(words.len() / kind.width())?;
        let descriptor = serde_json::json!({"type": kind, "count": count});
        let mut hash = blake3::Hasher::new();
        hash.update(&serde_json::value_to_vec(&descriptor)?);
        // All supported renderer hosts are little endian.
        hash.update(bytemuck::cast_slice(&words));
        let mut name = format!("~terrain-{}", hash.finalize().to_hex());
        while reserved.contains(&name) {
            name.push('_');
        }
        packed.buffers.entry(name.clone()).or_insert(descriptor);
        packed.words.entry(name.clone()).or_insert_with(|| Arc::new(words));
        if semantic == "indices" {
            indices = name.into();
        } else {
            attributes.insert(semantic.into(), name.into());
        }
    }
    packed.geometry = serde_json::json!({"attributes": attributes, "indices": indices});
    Ok(packed)
}

pub fn expand_geometry_with(document: &mut Value, base: &Path, mode: Expansion<'_>,
    evaluate: &Evaluate) -> Result<Packed> {
    // Nothing here reads the order a map holds its keys in: a builder's identity and its options are written
    // as sorted text, and the geometry table is visited by name. The document is sorted once, where it is
    // admitted.
    fn expand(value: &mut Value, owner: &str, base: &Path, built: &mut BTreeMap<Vec<u8>, (Value, usize)>, apply: bool, evaluate: &Evaluate, terrain: &mut Option<PackedTerrain<'_>>) -> Result<()> {
        let library = if value.get("geo").is_some() { "geo" } else { "std" };
        let Some(shape) = value.get(library) else {
            return Ok(());
        };
        let shape = shape
            .as_str()
            .context("std must name a geometry builder")?
            .to_owned();
        if library == "geo" { ensure!(shape == "terrain", "geo geometry accepts terrain"); }
        if library == "geo" && let Some(terrain) = terrain {
            return terrain.expand(value);
        }
        let key = serde_json::value_to_vec(value)?;
        if let Some((result, remaining)) = built.get_mut(&key) {
            if apply {
                *remaining -= 1;
                *value = if *remaining == 0 { result.take() } else { result.clone() };
            } else {
                *remaining += 1;
            }
            return Ok(());
        }
        let argument = serde_json::to_string(&builder_options(value, base)?)?;
        let built_fragment = evaluate(owner, value, if library == "geo" { "geo/terrain" } else { &shape }, &argument).map_err(|error| {
            if shape == "text"
                && let Some(font) = value.get("font").and_then(Value::as_str)
                && error.downcast_ref::<std::io::Error>().is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound)
            {
                let reference = vork_scene::v2::diagnostics::file_reference("font", font, &base.join(font));
                return anyhow::Error::new(error.downcast::<std::io::Error>().expect("missing font I/O cause"))
                    .context(format!("read {reference}: restore the font file or correct its path"));
            }
            error
        })?;
        let mut fragment: Value = serde_json::from_str(&built_fragment)?;
        drop(built_fragment);
        let mut geometry = fragment
            .pointer_mut(if library == "geo" { "/geometry/shape_mesh" } else { "/geometry/shape" })
            .context("std builder must return geometry")?
            .take();
        let mut uses = BTreeMap::<String, usize>::new();
        for attribute in geometry["attributes"].as_object().context("std geometry attributes")?.values() {
            *uses.entry(attribute.as_str().context("std attribute buffer name")?.to_owned()).or_default() += 1;
        }
        if let Some(indices) = geometry.get("indices") {
            *uses.entry(indices.as_str().context("std index buffer name")?.to_owned()).or_default() += 1;
        }
        let mut buffer = |name: &str| {
            let remaining = uses.get_mut(name).expect("counted buffer reference");
            *remaining -= 1;
            // Usually each buffer is used once. Preserve aliases, but move the
            // final reference instead of copying every numeric JSON token.
            if *remaining == 0 {
                fragment.get_mut("buffers").and_then(|buffers| buffers.get_mut(name))
                    .map(Value::take).unwrap_or(Value::Null)
            } else {
                fragment["buffers"][name].clone()
            }
        };
        for attribute in geometry["attributes"]
            .as_object_mut()
            .context("std geometry attributes")?
            .values_mut()
        {
            let name = attribute.as_str().context("std attribute buffer name")?;
            *attribute = buffer(name);
        }
        if let Some(indices) = geometry.get_mut("indices") {
            let name = indices.as_str().context("std index buffer name")?;
            *indices = buffer(name);
        }
        if apply { *value = geometry.clone(); }
        built.insert(key, (geometry, 1));
        Ok(())
    }
    fn nodes(value: &mut Value, parent: &str, base: &Path, built: &mut BTreeMap<Vec<u8>, (Value, usize)>, errors: &mut Vec<anyhow::Error>, apply: bool, evaluate: &Evaluate, terrain: &mut Option<PackedTerrain<'_>>) {
        for (index, node) in value.as_array_mut().into_iter().flatten().enumerate() {
            if node.get("geometry").is_some_and(is_generator) {
                let name = node.get("name").and_then(Value::as_str);
                let owner = name.map_or_else(|| format!("{parent}[{index}]"), |name| format!("node {name:?}"));
                if let Err(error) = expand(&mut node["geometry"], &owner, base, built, apply, evaluate, terrain) {
                    errors.push(error.context(format!("{owner}: geometry")));
                }
            }
            if let Some(children) = node.get_mut("children") {
                nodes(children, &format!("{parent}[{index}].children"), base, built, errors, apply, evaluate, terrain);
            }
        }
    }
    let (mut terrain, deferred) = match mode {
        Expansion::Complete => (None, BTreeMap::new()),
        Expansion::Load { operands, erosion } => {
            let deferred = defer_unused_terrain(document, operands);
            (Some(PackedTerrain::new(document, erosion)), deferred)
        }
    };
    let mut built = BTreeMap::new();
    let mut errors = Vec::new();
    let names = super::operation_graph::order(document)?.into_iter().map(str::to_owned).collect::<Vec<_>>();
    if let Some(table) = document.get_mut("geometry").and_then(Value::as_object_mut) {
        for name in &names {
            if let Err(error) = expand(&mut table[name.as_str()], &format!("geometry {name:?}"), base, &mut built, false, evaluate, &mut terrain).with_context(|| format!("geometry {name}")) {
                errors.push(error);
            }
        }
    }
    if let Some(value) = document.get_mut("nodes") {
        nodes(value, "nodes", base, &mut built, &mut errors, false, evaluate, &mut terrain);
    }
    // Terrain nothing draws stays unbuilt, but is admitted as if drawn.
    for (name, definition) in &deferred {
        if let Err(error) = terrain_definition(definition).with_context(|| format!("geometry {name}")) {
            errors.push(error);
        }
    }
    if !errors.is_empty() {
        let messages = errors.iter().map(|error| format!("{error:#}").replace(['\r', '\n'], " ")).collect::<Vec<_>>().join("; ");
        // One line for every builder, keeping a filesystem failure's I/O kind:
        // an unreadable font is an I/O failure (exit 5), not an invalid scene.
        let io = errors.iter().find_map(|error| error.chain().find_map(|cause| cause.downcast_ref::<std::io::Error>()).map(std::io::Error::kind));
        if let Some(kind) = io { return Err(std::io::Error::new(kind, messages).into()); }
        anyhow::bail!("{messages}");
    }
    // Publish only after every builder succeeds. The existing deduplication map
    // owns the prepared geometry, so this walk does not evaluate builders again.
    if let Some(table) = document.get_mut("geometry").and_then(Value::as_object_mut) {
        for geometry in table.values_mut() { expand(geometry, "", base, &mut built, true, evaluate, &mut terrain)?; }
    }
    if let Some(value) = document.get_mut("nodes") {
        nodes(value, "nodes", base, &mut built, &mut errors, true, evaluate, &mut terrain);
    }
    debug_assert!(errors.is_empty());
    let columns = terrain.map_or_else(|| Ok(BTreeMap::new()), |terrain| terrain.publish(document))?;
    Ok(Packed { columns, deferred })
}

/// Take the named terrain that nothing in this document draws out of the
/// geometry table, unbuilt. The decision belongs to this document: a later
/// revision, an edit or a reader of the geometry table builds it.
fn defer_unused_terrain(document: &mut Value, operands: &BTreeSet<String>) -> BTreeMap<String, Value> {
    fn referenced(list: &Value, out: &mut BTreeSet<String>) {
        for node in list.as_array().into_iter().flatten() {
            out.extend(node["geometry"].as_str().map(str::to_owned));
            referenced(&node["children"], out);
        }
    }
    let mut used = operands.clone();
    referenced(&document["nodes"], &mut used);
    let Some(table) = document.get_mut("geometry").and_then(Value::as_object_mut) else { return BTreeMap::new() };
    let unused = table.iter()
        .filter(|(name, shape)| shape.get("geo").and_then(Value::as_str) == Some("terrain") && !used.contains(*name))
        .map(|(name, _)| name.clone()).collect::<Vec<_>>();
    unused.into_iter().map(|name| { let shape = table.remove(&name).unwrap(); (name, shape) }).collect()
}

struct PackedTerrain<'a> {
    erosion: &'a Erosion<'a>,
    reserved: BTreeSet<String>,
    descriptors: serde_json::Map<String, Value>,
    words: PackedColumns,
    built: BTreeMap<[u8; 32], Value>,
}

impl<'a> PackedTerrain<'a> {
    fn new(document: &Value, erosion: &'a Erosion<'a>) -> Self {
        Self {
            erosion,
            reserved: document["buffers"].as_object().into_iter().flat_map(|buffers| buffers.keys().cloned()).collect(),
            descriptors: Default::default(),
            words: Default::default(),
            built: Default::default(),
        }
    }

    fn expand(&mut self, value: &mut Value) -> Result<()> {
        let key = *blake3::hash(&serde_json::value_to_vec(value)?).as_bytes();
        if let Some(geometry) = self.built.get(&key) {
            *value = geometry.clone();
            return Ok(());
        }
        let packed = pack_terrain(value.take(), &self.reserved, self.erosion)?;
        for (name, descriptor) in packed.buffers {
            self.descriptors.entry(name).or_insert(descriptor);
        }
        for (name, words) in packed.words {
            self.words.entry(name).or_insert(words);
        }
        self.built.insert(key, packed.geometry.clone());
        *value = packed.geometry;
        Ok(())
    }

    fn publish(self, document: &mut Value) -> Result<PackedColumns> {
        if !self.descriptors.is_empty() {
            let slot = document.as_object_mut().context("supply a scene object")?
                .entry("buffers").or_insert_with(|| Value::Object(Default::default()));
            slot.as_object_mut().context("buffers must be a table")?.extend(self.descriptors);
        }
        Ok(self.words)
    }
}

/// A copy of the document, expanded as [`expand_scene`] expands it, in which
/// only the generators the named nodes draw are evaluated: their inline
/// geometry and the table entries they name. Every other generator is
/// neither copied nor evaluated and stands as empty geometry. A generator
/// defines only its own content-named buffers, with no morphs, take or
/// bindings, so nothing else in the scene depends on what it would build.
pub(crate) fn expand_drawn_with_geometries(document: &serde_json::Map<String, Value>, base: &Path,
    nodes: &std::collections::HashSet<&str>, extra_geometries: &std::collections::HashSet<&str>) -> Result<Value> {
    fn named<'a>(list: &'a Value, nodes: &std::collections::HashSet<&str>, out: &mut std::collections::HashSet<&'a str>) {
        for node in list.as_array().into_iter().flatten() {
            if node["name"].as_str().is_some_and(|name| nodes.contains(name)) {
                out.extend(node["geometry"].as_str());
            }
            named(&node["children"], nodes, out);
        }
    }
    fn copy_nodes(list: &Value, nodes: &std::collections::HashSet<&str>) -> Value {
        let Some(list) = list.as_array() else { return list.clone() };
        Value::Array(list.iter().map(|node| {
            let Some(fields) = node.as_object() else { return node.clone() };
            let drawn = node["name"].as_str().is_some_and(|name| nodes.contains(name));
            Value::Object(fields.iter().map(|(key, value)| (key.clone(), match key.as_str() {
                "children" => copy_nodes(value, nodes),
                "geometry" if !drawn && is_generator(value) => unevaluated(),
                _ => value.clone(),
            })).collect())
        }).collect())
    }
    fn unevaluated() -> Value {
        serde_json::json!({"attributes": {}})
    }
    let mut drawn = std::collections::HashSet::new();
    if let Some(list) = document.get("nodes") {
        named(list, nodes, &mut drawn);
    }
    let mut copy = Value::Object(document.iter().map(|(key, value)| (key.clone(), match (key.as_str(), value) {
        ("nodes", _) => copy_nodes(value, nodes),
        ("geometry", Value::Object(table)) => Value::Object(table.iter().map(|(name, shape)| {
            let evaluated = drawn.contains(name.as_str()) || extra_geometries.contains(name.as_str()) || !is_generator(shape);
            (name.clone(), if evaluated { shape.clone() } else { unevaluated() })
        }).collect()),
        _ => value.clone(),
    })).collect());
    expand_scene(&mut copy, base)?;
    Ok(copy)
}

pub fn load_scene(path: &Path) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path)?;
    let mut document =
        serde_json::from_slice(bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(&bytes))?;
    expand_scene(&mut document, path.parent().unwrap_or(Path::new(".")))?;
    Ok(serde_json::value_to_vec(&document)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn inline_buffers_preserve_shared_references_and_missing_buffers() -> Result<()> {
        let payload = json!({"data":[0,1,2],"type":"SCALAR"});
        let fragment = json!({"geometry":{"shape":{"attributes":{"POSITION":"shared","NORMAL":"shared","ABSENT":"missing"},
            "indices":"shared"}},"buffers":{"shared":payload}}).to_string();
        let mut scene = json!({"geometry":{"shape":{"std":"test"}}});
        expand_scene_with(&mut scene, Path::new("."), &|_, _, _, _| Ok(fragment.clone()))?;
        let geometry = &scene["geometry"]["shape"];
        assert_eq!(geometry["attributes"]["POSITION"], payload);
        assert_eq!(geometry["attributes"]["NORMAL"], payload);
        assert_eq!(geometry["indices"], payload);
        assert!(geometry["attributes"]["ABSENT"].is_null());
        Ok(())
    }

    #[test]
    fn repeated_geometry_is_evaluated_once_and_published_in_every_position() -> Result<()> {
        let shape = json!({"std":"box"});
        let mut scene = json!({"geometry":{"a":shape,"b":shape},
            "nodes":[{"geometry":shape,"children":[{"geometry":shape}]}]});
        let calls = std::cell::Cell::new(0);
        expand_scene_with(&mut scene, Path::new("."), &|_, _, name, args| {
            calls.set(calls.get() + 1);
            super::super::evaluate(name, args)
        })?;
        assert_eq!(calls.get(), 1);
        let geometry = &scene["geometry"]["a"];
        assert!(geometry["attributes"]["POSITION"]["data"].is_array());
        for pointer in ["/geometry/b", "/nodes/0/geometry", "/nodes/0/children/0/geometry"] {
            assert_eq!(scene.pointer(pointer).unwrap(), geometry);
        }
        Ok(())
    }

    #[test]
    fn expansion_reports_independent_builder_failures_together() {
        let mut scene = json!({"version":2,"geometry":{
            "first":{"std":"not_a_builder"},"second":{"std":"also_not_a_builder"},"valid":{"std":"box"}},
            "nodes":[{"geometry":{"std":"third_invalid_builder"}},
                {"children":[{"geometry":{"std":"fourth_invalid_builder"}}]}]});
        let original = scene.clone();
        let error = format!("{:#}", expand_scene(&mut scene, Path::new(".")).unwrap_err());
        assert_eq!(scene, original, "a failed expansion must not publish successful siblings");
        for name in ["not_a_builder", "also_not_a_builder", "third_invalid_builder", "fourth_invalid_builder"] {
            assert!(error.contains(name), "{error}");
        }
    }

    #[test]
    fn unreadable_font_stays_one_line_and_an_io_failure() {
        let directory = std::env::temp_dir().join(format!("vork-font-directory-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        for (path, kind) in [
            (directory.clone(), std::io::ErrorKind::InvalidInput),
            (directory.join("missing.ttf"), std::io::ErrorKind::NotFound),
        ] {
            let font = path.to_string_lossy();
            let mut scene = json!({"nodes":[{"name":"title","geometry":{"std":"text","body":"A","font":font}}]});
            let error = expand_scene(&mut scene, Path::new(".")).unwrap_err();
            let text = format!("{error:#}");
            assert_eq!(text.lines().count(), 1, "{text}");
            let reported_font = if kind == std::io::ErrorKind::NotFound {
                format!("{font:?}")
            } else {
                font.into_owned()
            };
            assert!(text.contains("title") && text.contains(&reported_font), "{text}");
            let io = error.chain().find_map(|cause| cause.downcast_ref::<std::io::Error>());
            assert_eq!(io.map(std::io::Error::kind), Some(kind), "{text}");
        }
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn text_refusal_is_one_actionable_line_without_font_advice() {
        let mut scene = json!({"nodes":[{"name":"title","geometry":{"std":"text","body":"",
            "font":"tests/fonts/LiberationSans-Regular.ttf"}}]});
        let error = format!("{:#}", expand_scene(&mut scene, Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap_err());
        assert_eq!(error.lines().count(), 1, "{error}");
        assert!(error.contains("title"), "{error}");
        assert_eq!(error.matches("text has no outlined glyphs").count(), 1, "{error}");
        assert!(!error.contains("restore its font"), "{error}");
    }

    #[test]
    fn expansion_owns_identity_and_preserves_unvalidated_content() -> Result<()> {
        let definition = json!({"std":"rounded_box","radius":0});
        let mut document = json!({"version":"invalid", "programs":{"broken":{"unknown":true}},
            "geometry":{"custom":definition},
            "nodes":[{"children":[{"geometry":definition}]}]});
        let expanded: Value =
            serde_json::from_str(&super::super::evaluate("expand", &document.to_string())?)?;
        let table = &expanded["geometry"]["custom"];
        assert_eq!(table, &expanded["nodes"][0]["children"][0]["geometry"]);
        assert!(table.get("std").is_none());
        assert!(table["attributes"]["POSITION"]["data"].is_array());
        assert!(table["indices"]["data"].is_array());
        assert_eq!(expanded["version"], document["version"]);
        assert_eq!(expanded["programs"], document["programs"]);
        for pointer in ["/geometry/custom", "/nodes/0/children/0/geometry"] {
            document.pointer_mut(pointer).unwrap()["name"] = "forbidden".into();
            let error = format!(
                "{:#}",
                expand_scene(&mut document, Path::new(".")).unwrap_err()
            );
            assert!(error.contains("table key or inline position"), "{error}");
            document
                .pointer_mut(pointer)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove("name");
        }
        Ok(())
    }
}
