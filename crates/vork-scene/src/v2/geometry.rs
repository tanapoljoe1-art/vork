use super::*;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BufferType {
    F32,
    I32,
    U32,
    Vec2,
    Vec3,
    Vec4,
    Ivec2,
    Ivec3,
    Ivec4,
    Uvec2,
    Uvec3,
    Uvec4,
    Mat4,
}
/// Standard vertex attributes and their packed types. COLOR_n also accepts Vec3.
pub const STANDARD_ATTRIBUTES: [(&str, BufferType); 8] = [
    ("POSITION", BufferType::Vec3),
    ("NORMAL", BufferType::Vec3),
    ("TANGENT", BufferType::Vec4),
    ("TEXCOORD_0", BufferType::Vec2),
    ("TEXCOORD_1", BufferType::Vec2),
    ("COLOR_0", BufferType::Vec4),
    ("JOINTS_0", BufferType::Uvec4),
    ("WEIGHTS_0", BufferType::Vec4),
];
/// glTF colour sets are linear RGB or RGBA; RGB has implicit alpha one.
pub fn is_color_attribute(name: &str) -> bool {
    name.strip_prefix("COLOR_").is_some_and(|set| !set.is_empty() && set.bytes().all(|b| b.is_ascii_digit()))
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Buffer {
    #[serde(rename = "type")]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "buffer.type", "x-help" = "f32|i32|u32|vec2|vec3|vec4|ivec2|ivec3|ivec4|uvec2|uvec3|uvec4|mat4"))]
    pub element_type: BufferType,
    #[schemars(with = "Option<InlineDataSchema>")]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "buffer.data", "x-help" = "number[]|number[][]; XOR file; one typed element per outer entry; vector/matrix entries contain 2/3/4/16 scalar components, not a flat scalar stream; mat4 column-major"))]
    pub data: Option<Vec<serde_json::Value>>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "buffer.file", "x-help" = "file-path; little-endian, or .vdb/.nvdb with grid; XOR data"))]
    pub file: Option<String>,
    /// OpenVDB/NanoVDB field name; buffer.type describes voxel values.
    #[schemars(extend("x-source" = "OpenVDB/NanoVDB; USD OpenVDBAsset fieldName", "x-help-path" = "buffer.grid", "x-help" = "name|null; .vdb/.nvdb only; f32 or vec3 voxels"))]
    pub grid: Option<String>,
    /// Dense typed array, x contiguous. Initially zero unless data or a binary file is supplied.
    /// Field consumers interpret cell centres in local [-1,1]³.
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "buffer.dims", "x-help" = "[u32,u32,u32]|null; positive dense typed array dimensions; data or binary file optional; file count defaults to dims product and must match it; x contiguous; field cell centres span local [-1,1]³"))]
    pub dims: Option<[u32; 3]>,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "buffer.offset", "x-help" = "u64; bytes, multiple of 4"))]
    pub offset: u64,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "buffer.count", "x-help" = "u32|null; file only"))]
    pub count: Option<u32>,
}
impl Buffer {
    /// Numeric rows, optionally declared as a zero-initialized one-dimensional array.
    pub fn is_row_buffer(&self) -> bool {
        self.grid.is_none() && matches!(self.dims, None | Some([_, 1, 1]))
    }

    pub fn is_volume_grid(&self) -> bool {
        (self.grid.is_some() || self.dims.is_some())
            && matches!(self.element_type, BufferType::F32 | BufferType::Vec3)
    }

    /// Element count from inline data, a file count, or dense dimensions.
    pub fn len(&self) -> Option<usize> {
        self.data
            .as_ref()
            .map(Vec::len)
            .or(self.count.map(|c| c as usize))
            .or_else(|| self.dims.and_then(|d| d.into_iter().try_fold(1usize, |n, v| n.checked_mul(v as usize))))
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum Topology {
    #[default]
    Triangles,
    Points,
    Curves,
    /// Medium carrier with named grid buffers in attributes.
    Volume,
    /// Zero surface of one scalar dense grid; negative values are inside.
    Implicit,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CurveBasis {
    #[default]
    Centripetal,
    Linear,
}
/// The surface each `topology: points` row draws. Shape is always explicit:
/// a NORMAL attribute alone never makes a disc.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PointShape {
    #[default]
    Sphere,
    /// An open circular sheet through the point, facing its unit NORMAL.
    Disc,
}
/// A volume's attributes are cell columns in this committed simulation arena.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TileGrid {
    /// Logical cell counts, including clipped boundary tiles.
    #[schemars(extend("x-source" = "vork simulation publication", "x-help-path" = "geometry.tile_grid.dimensions", "x-help" = "positive x, y, z cell counts"))]
    pub dimensions: [u32; 3],
    /// Physical extent of the solver domain, independent of its display instances.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork simulation publication", "x-help-path" = "geometry.tile_grid.domain_size", "x-help" = "solver domain extent in metres along each grid axis, for world-space velocity channels"))]
    pub domain_size: Option<[f32; 3]>,
    /// One x-contiguous coarse grid key per compact row.
    #[schemars(extend("x-source" = "vork simulation publication", "x-help-path" = "geometry.tile_grid.keys", "x-help" = "u32 tile key buffer in the publication arena"))]
    pub keys: String,
    #[schemars(extend("x-source" = "vork simulation publication", "x-help-path" = "geometry.tile_grid.count", "x-help" = "single-u32 demand buffer containing the committed tile count"))]
    pub count: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork simulation publication", "x-help-path" = "geometry.tile_grid.ambient_kelvin", "x-help" = "optional positive ambient temperature in kelvin for excess-temperature channels"))]
    pub ambient_kelvin: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema, Default)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    #[serde(default,skip_serializing_if="Option::is_none")]
    #[schemars(extend("x-source" = "vork simulation publication", "x-help-path" = "geometry.tile_grid", "x-help" = "builder-generated directory for 8 by 8 by 8 cell tiles from one committed simulation arena"))]
    pub tile_grid: Option<TileGrid>,
    /// Published take file or interchange export directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork", "x-help-path" = "geometry.take", "x-help" = "file path; play a published take on the node resource clock"))]
    pub take: Option<String>,
    /// Named output within the published generation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork", "x-help-path" = "geometry.output", "x-help" = "named take output"))]
    pub output: Option<String>,
    /// Immutable publication identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork", "x-help-path" = "geometry.generation", "x-help" = "pinned take generation"))]
    pub generation: Option<String>,
    #[serde(default)]
    #[schemars(extend("x-source" = "glTF 2.0", "x-help-path" = "geometry.topology", "x-help" = "triangles|points|curves|volume|implicit; points render as spheres or point_shape discs; volume requires nonempty attributes mapping field names to dense or VDB grids"))]
    pub topology: Topology,
    /// Volume carriers require named f32 or vec3 grid buffers. Dense grids span local [-1,1]³.
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "geometry.attributes", "x-help" = "{name: buffer-name|inline buffer}; mesh POSITION required (glTF names and types; COLOR_n: linear vec3/vec4, alpha defaults to 1); volume: named f32/vec3 grids, dense dims span local [-1,1]³; bind the grid buffers to medium inputs with {grid: buffer-name}; implicit: exactly one f32 dense grid, zero threshold; custom f32/vec2/vec3/vec4 bind to material inputs"))]
    #[schemars(with = "Table<NameOr<Buffer>>")]
    pub attributes: Table<String>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "geometry.indices", "x-help" = "u32-buffer-name|inline buffer|null"))]
    #[schemars(with = "Option<NameOr<Buffer>>")]
    pub indices: Option<String>,
    /// Corners per polygon in the index buffer (USD/OpenSubdiv cage); absent means triangles.
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "geometry.face_vertex_counts", "x-help" = "u32[]|null; polygon corner counts; absent = triangles"))]
    pub face_vertex_counts: Option<Vec<u32>>,
    /// Endpoint vertex indices and OpenSubdiv/USD edge sharpness. Used by std subdivision.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "geometry.crease_edge", "x-help" = "{vertices:[u32,u32],crease:number}[]; OpenSubdiv sharpness, 0 smooth, ≥10 sharp"))]
    pub crease_edge: Vec<EdgeCrease>,
    /// Blender Subdivision Surface, evaluated after deformation and before displacement.
    #[schemars(extend("x-source" = "Blender 5.2.1 (offline render subset)", "x-help-path" = "geometry.subdivision", "x-help" = "{subdivision_type?,render_levels?,use_limit_surface?}|null; Blender Subdivision Surface; one material range"))]
    pub subdivision: Option<SubdivisionSurface>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "USD BasisCurves (vork subset)", "x-help-path" = "geometry.basis", "x-help" = "centripetal (default)|linear; centreline interpolation for curves"))]
    pub basis: Option<CurveBasis>,
    /// Number of authored points in each strand, one u32 per strand.
    #[schemars(extend("x-source" = "USD BasisCurves", "x-help-path" = "geometry.curve_vertex_counts", "x-help" = "u32 buffer; points per curve, ≥2; curves only"))]
    #[schemars(with = "Option<NameOr<Buffer>>")]
    pub curve_vertex_counts: Option<String>,
    /// Points only: every row is a sphere (default) or a disc facing its attributes.NORMAL.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "Arnold points.mode; Karma point discs (vork subset)", "x-help-path" = "geometry.point_shape", "x-help" = "sphere (default)|disc; points only; disc: open circular sheet, diameter widths, front faces attributes.NORMAL (required, one finite nonzero local vec3 per row, normalized); UVs span the disc"))]
    pub point_shape: Option<PointShape>,
    /// USD-style diameter in metres, one f32 per control point.
    #[schemars(extend("x-source" = "USD Points / BasisCurves", "x-help-path" = "geometry.widths", "x-help" = "f32 buffer; diameter per point; curves and points; required"))]
    #[schemars(with = "Option<NameOr<Buffer>>")]
    pub widths: Option<String>,
    /// Temporal point identities; a changed identity is a birth, even when a row is reused.
    #[schemars(extend("x-source" = "vork", "x-help-path" = "geometry.ids", "x-help" = "u32 buffer|null; points only; one unique identity per live point; matches previous poses across compact rows; births use current-pose motion placeholders"))]
    #[schemars(with = "Option<NameOr<Buffer>>")]
    pub ids: Option<String>,
    /// Live point prefix within the installed POSITION/width capacity.
    #[schemars(extend("x-source" = "vork", "x-help-path" = "geometry.count", "x-help" = "one-element u32 buffer|null; points only; overflow rejects the exposure"))]
    #[schemars(with = "Option<NameOr<Buffer>>")]
    pub count: Option<String>,
    /// Solver-owned sticky failure receipt, collected with evaluated geometry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork", "x-help-path" = "geometry.status", "x-help" = "{buffer,message}|null; one u32, zero succeeds, nonzero rejects output with message and value; producer keeps failure sticky until reset"))]
    pub status: Option<GeometryStatus>,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "geometry.material_ranges", "x-help" = "{start,count,material_index}[]; partition indices into node.materials slots; empty = one material"))]
    pub material_ranges: Vec<MaterialRange>,
    #[serde(default)]
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "geometry.morphs", "x-help" = "{name:{POSITION,NORMAL?}}"))]
    pub morphs: Table<Morph>,
}
impl Geometry {
    /// The drawn point shape; meaningful for `topology: points`.
    pub fn point_shape(&self) -> PointShape {
        self.point_shape.unwrap_or_default()
    }
    /// Live tiled volumes and native volume takes both publish NanoVDB channels.
    pub fn publishes_sparse_grids(&self) -> bool {
        matches!(self.topology, Topology::Volume) && (self.tile_grid.is_some() || self.take.is_some())
    }
    /// Payload shared by publication and playback. Point counts come from the
    /// recorded array lengths, while fixed triangle indices identify topology.
    pub fn take_columns(&self) -> impl Iterator<Item = (&str, &String)> {
        self.attributes.iter().map(|(semantic, name)| (semantic.as_str(), name))
            .chain(self.widths.iter().map(|name| ("widths", name)))
            .chain(self.ids.iter().map(|name| ("ids", name)))
    }
    /// Every scene buffer referenced by the geometry descriptor.
    pub fn buffer_dependencies(&self) -> impl Iterator<Item = &String> {
        self.take_columns().map(|(_, name)| name)
            .chain(self.count.iter())
            .chain(self.indices.iter())
            .chain(self.curve_vertex_counts.iter())
            .chain(self.status.iter().map(|status| &status.buffer))
            .chain(self.morphs.values().flat_map(|morph| std::iter::once(&morph.POSITION).chain(&morph.NORMAL)))
            .chain(self.tile_grid.iter().flat_map(|grid| [&grid.keys, &grid.count]))
    }
    /// Buffers a take plays into: its recorded columns and its count.
    pub fn take_destinations(&self) -> impl Iterator<Item = &String> {
        self.take.iter().flat_map(|_| self.take_columns().map(|(_, name)| name).chain(self.count.iter()))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GeometryStatus {
    #[schemars(extend("x-source" = "vork", "x-help-path" = "geometry.status.buffer", "x-help" = "one-element u32 buffer-name|inline buffer; zero succeeds, nonzero rejects the exposure"))]
    #[schemars(with = "NameOr<Buffer>")]
    pub buffer: String,
    #[schemars(extend("x-source" = "vork", "x-help-path" = "geometry.status.message", "x-help" = "nonempty failure message including producer identity and remedy; reported u32 value appended"))]
    pub message: String,
}
/// An undirected cage edge. Crease is OpenSubdiv sharpness: 0 is smooth; 10 or greater is infinitely sharp.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EdgeCrease {
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "geometry.crease_edge.vertices", "x-help" = "[u32,u32]"))]
    pub vertices: [u32; 2],
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "geometry.crease_edge.crease", "x-help" = "number; ≥0"))]
    pub crease: f32,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MaterialRange {
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "geometry.material_ranges.start", "x-help" = "u32; first index offset, a multiple of 3"))]
    pub start: u32,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "geometry.material_ranges.count", "x-help" = "u32; number of indices, a multiple of 3"))]
    pub count: u32,
    #[schemars(extend("x-source" = "Blender MeshPolygon.material_index", "x-help-path" = "geometry.material_ranges.material_index", "x-help" = "u32; node.materials slot"))]
    pub material_index: u32,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[allow(non_snake_case)]
pub struct Morph {
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "geometry.morphs.POSITION", "x-help" = "vec3-buffer-name|inline buffer"))]
    #[schemars(with = "NameOr<Buffer>")]
    pub POSITION: String,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "geometry.morphs.NORMAL", "x-help" = "buffer-name|inline buffer|null"))]
    #[schemars(with = "Option<NameOr<Buffer>>")]
    pub NORMAL: Option<String>,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Instances {
    /// Published native take file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork", "x-help-path" = "node.mesh.instances.take", "x-help" = "native take path; play rigid poses on the node resource clock"))]
    pub take: Option<String>,
    /// Producer node name in the take.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork", "x-help-path" = "node.mesh.instances.output", "x-help" = "producer node name in the take"))]
    pub output: Option<String>,
    /// Immutable publication identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("x-source" = "vork", "x-help-path" = "node.mesh.instances.generation", "x-help" = "pinned take generation"))]
    pub generation: Option<String>,
    #[schemars(extend("x-source" = "vork", "x-help-path" = "node.mesh.instances.ids", "x-help" = "u32 identity buffer; one unique ID per live row; omitted matches by row"))]
    #[schemars(with = "Option<NameOr<Buffer>>")]
    pub ids: Option<String>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.mesh.instances.count", "x-help" = "one-element u32 compute buffer; zero to attribute capacity; overflow rejects the exposure"))]
    #[schemars(with = "Option<NameOr<Buffer>>")]
    pub count: Option<String>,
    #[schemars(extend("x-source" = "glTF EXT_mesh_gpu_instancing; vork time_offset/pass_index", "x-help-path" = "node.mesh.instances.attributes", "x-help" = "equal-length buffers: TRANSLATION vec3, ROTATION vec4 (xyzw), SCALE vec3 (omitted = identity; any zero world-scale component hides the instance), time_offset f32 (seconds added to sample time for authored instance poses, deformation and animated material inputs), pass_index u32, custom float and integer columns bind to material inputs"))]
    #[serde(default)]
    #[schemars(with = "Table<NameOr<Buffer>>")]
    pub attributes: Table<String>,
}
impl Instances {
    pub fn take_columns(&self) -> impl Iterator<Item = (&str, &String)> {
        self.attributes.iter().map(|(key, value)| (key.as_str(), value))
            .chain(self.ids.iter().map(|name| ("id", name)))
    }
    /// Buffers a take plays recorded poses into.
    pub fn take_destinations(&self) -> impl Iterator<Item = &String> {
        self.take.iter().flat_map(|_| self.take_columns().map(|(_, name)| name).chain(self.count.iter()))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Skin {
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.mesh.skin.joints", "x-help" = "node-name[]"))]
    pub joints: Vec<String>,
    #[schemars(extend("x-source" = "vork (explicit contract/technique choice)", "x-help-path" = "node.mesh.skin.inverse_bind_matrices", "x-help" = "mat4-buffer-name|inline buffer"))]
    #[schemars(with = "NameOr<Buffer>")]
    pub inverse_bind_matrices: String,
}

/// Inline numeric elements. Matrices contain 16 column-major components.
#[derive(JsonSchema)]
#[serde(untagged)]
#[allow(dead_code)]
enum InlineDataSchema {
    Scalars(Vec<f64>),
    Vectors(Vec<Vec<f64>>),
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubdivisionSurface {
    #[serde(default)]
    #[schemars(extend("x-source" = "Blender 5.2.1 (offline render subset)", "x-help-path" = "geometry.subdivision.subdivision_type", "x-help" = "catmull_clark|simple"))]
    pub subdivision_type: SubdivisionType,
    #[serde(default = "constants::subdivision_render_levels")]
    #[schemars(extend("x-source" = "Blender 5.2.1 (offline render subset)", "x-help-path" = "geometry.subdivision.render_levels", "x-help" = "u32; refinement iterations; refinement checked against host memory and mesh index limits, device draws also check GPU buffer limits"))]
    pub render_levels: u32,
    #[serde(default = "constants::subdivision_limit")]
    #[schemars(extend("x-source" = "Blender 5.2.1 (offline render subset)", "x-help-path" = "geometry.subdivision.use_limit_surface", "x-help" = "bool"))]
    pub use_limit_surface: bool,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SubdivisionType { #[default] CatmullClark, Simple }
#[cfg(test)]
mod semantic_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn color_sets_accept_rgb_and_rgba() {
        for semantic in ["COLOR_0", "COLOR_1", "COLOR_7"] {
            for (ty, data) in [("vec3", json!([[0.1,0.2,0.3]])), ("vec4", json!([[0.1,0.2,0.3,0.4]]))] {
                let value = json!({"version":2,"nodes":[{"type":"camera"}],
                    "buffers":{"p":{"type":"vec3","data":[[0,0,0]]},"c":{"type":ty,"data":data}},
                    "geometry":{"mesh":{"attributes":{"POSITION":"p",semantic:"c"}}}});
                let scene: Scene = serde_json::from_value(value).unwrap();
                scene.validate().unwrap();
            }
        }
    }

    #[test]
    fn exact_gltf_semantics_validate_types_and_preserve_custom_names() {
        for (semantic, _) in STANDARD_ATTRIBUTES {
            let mut value = json!({"version":2,"nodes":[{"type":"camera"}],
                "buffers":{"p":{"type":"vec3","data":[[0,0,0]]},"bad":{"type":"f32","data":[1]}},
                "geometry":{"mesh":{"attributes":{"POSITION":"p","_temperature":"bad","freely_named":"bad"}}}});
            let scene: Scene = serde_json::from_value(value.clone()).unwrap();
            scene.validate().unwrap();
            value["geometry"]["mesh"]["attributes"][semantic] = json!("bad");
            let scene: Scene = serde_json::from_value(value).unwrap();
            let error = scene.validate().unwrap_err().to_string();
            assert!(error.contains(semantic) && error.contains("wrong type"), "{error}");
        }
    }
}

/// Authoring shorthand expanded by vork-std before kernel scene decoding.
/// Builder-specific options are validated by the selected standard-library builder.
#[derive(JsonSchema)]
#[allow(dead_code)]
pub struct StdGeometry {
    pub std: String,
    /// Text font path, resolved relative to the scene.
    pub font: Option<String>,
    #[serde(flatten)]
    pub options: Table<serde_json::Value>,
}
