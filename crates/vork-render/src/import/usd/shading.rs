use super::*;
use glam::{Affine2, Vec2};
use std::ffi::CStr;

/// A UsdUVTexture connected to a Preview Surface input: the glTF texture (its
/// image and wrap modes), the channel a scalar input reads, and the node's
/// affine value transform and colour space, applied per connection.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub(crate) struct TextureInput {
    pub(crate) texture: usize,
    /// The channel a scalar input reads; 0 for a colour input, which reads rgb.
    pub(crate) channel: u8,
    pub(crate) scale: [f32; 4],
    pub(crate) bias: [f32; 4],
    pub(crate) color_space: SourceColorSpace,
    pub(crate) coordinates: Coordinates,
}

/// Per-use texture coordinates in USD's bottom-left image convention.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub(crate) enum Coordinates {
    SchemaFallback,
    Authored([f32; 2]),
    ReaderFallback([f32; 2]),
    St { fallback: [f32; 2], transform: [f32; 6] },
}

impl Coordinates {
    pub(crate) fn constant(self) -> Option<[f32; 2]> {
        match self {
            Self::SchemaFallback => Some([0.; 2]),
            Self::Authored(st) | Self::ReaderFallback(st) => Some(st),
            Self::St { .. } => None,
        }
    }

    fn describe(self) -> Value {
        match self {
            Self::SchemaFallback => json!({"source":"schema_fallback", "st":[0., 0.]}),
            Self::Authored(st) => json!({"source":"constant", "st":st}),
            Self::ReaderFallback(st) => json!({"source":"primvar_reader_fallback", "st":st}),
            Self::St { fallback, transform } => {
                let mut value = json!({"source":"primvars:st", "fallback":fallback});
                if transform != Affine2::IDENTITY.to_cols_array() {
                    value["transform"] = json!(transform);
                }
                value
            }
        }
    }

    fn read(s: &Scene, node: usize, file: &Path) -> Result<Self> {
        let location = || format!("read USD texture coordinates on {}", s.paths[node]);
        if let Some(coordinates) = Self::resolve(s, node, file).with_context(location)? {
            return Ok(coordinates);
        }
        let connected = s.stage.connection(node, c"inputs:st", 0).is_some();
        if connected {
            visible_loss(file, &s.paths[node], c"inputs:st",
                "Using the UsdUVTexture coordinate fallback. Bake the UV connection to primvars:st.");
            if let Some(st) = s.stage.numeric_components(node, c"inputs:st").with_context(location)?.and_then(pair) {
                return Ok(Self::Authored(st));
            }
        } else if s.stage.authored(node, c"inputs:st") {
            visible_loss(file, &s.paths[node], c"inputs:st",
                "Using the UsdUVTexture coordinate fallback. Author a finite float2 value.");
        }
        Ok(Self::SchemaFallback)
    }

    fn resolve(s: &Scene, texture: usize, file: &Path) -> Result<Option<Self>> {
        let stage = &s.stage;
        let mut node = texture;
        let mut field = c"inputs:st".to_owned();
        let mut transform = Affine2::IDENTITY;
        let mut visited = std::collections::HashSet::new();
        while let Some(target) = stage.connection(node, &field, 0) {
            let Some((path, port)) = target.rsplit_once('.') else { return Ok(None) };
            let Some(&source) = s.ids.get(path) else { return Ok(None) };
            if !visited.insert(target.clone()) {
                return Ok(None);
            }
            node = source;
            if port.starts_with("inputs:") {
                field = std::ffi::CString::new(port)?;
                continue;
            }
            if port != "outputs:result" {
                return Ok(None);
            }
            match stage.token(node, c"info:id").as_deref() {
                Some("UsdTransform2d") => {
                    transform *= transform_2d(s, node)?;
                    if !transform.is_finite() {
                        return Ok(None);
                    }
                    field = c"inputs:in".to_owned();
                }
                Some("UsdPrimvarReader_float2") => {
                    let fallback = read_pair(s, node, c"inputs:fallback")?.unwrap_or_default();
                    let fallback = transform.transform_point2(fallback.into());
                    if !fallback.is_finite() {
                        return Ok(None);
                    }
                    let fallback = fallback.to_array();
                    if interface_value(s, node, c"inputs:varname", |stage, prim, field| Ok(stage.token(prim, field)))?.as_deref() == Some("st") {
                        return Ok(Some(Self::St { fallback, transform: transform.to_cols_array() }));
                    }
                    visible_loss(file, &s.paths[texture], c"inputs:st",
                        "Using the reader's fallback. This UV connection needs a reader for primvars:st.");
                    return Ok(Some(Self::ReaderFallback(fallback)));
                }
                _ => return Ok(None),
            }
        }
        let value = stage.numeric_components(node, &field)?.and_then(pair);
        let value = if field.as_c_str() == c"inputs:in" {
            value.or(Some([0.; 2]))
        } else {
            value
        };
        Ok(value
            .map(|st| transform.transform_point2(st.into()))
            .filter(|st| st.is_finite())
            .map(|st| Self::Authored(st.to_array())))
    }
}

fn pair(values: Vec<f64>) -> Option<[f32; 2]> {
    let [u, v] = <[f64; 2]>::try_from(values).ok()?;
    let uv = [u as f32, v as f32];
    uv.iter().all(|v| v.is_finite()).then_some(uv)
}

fn read_pair(s: &Scene, node: usize, field: &CStr) -> Result<Option<[f32; 2]>> {
    Ok(interface_value(s, node, field, Stage::numeric_components)?.and_then(pair))
}

fn transform_2d(s: &Scene, node: usize) -> Result<Affine2> {
    // USD measures counterclockwise rotation in degrees.
    let scale = read_pair(s, node, c"inputs:scale")?.unwrap_or([1.; 2]);
    let rotation = interface_value(s, node, c"inputs:rotation", |stage, prim, field| Ok(stage.number(prim, field)))?
        .unwrap_or(0.) as f32;
    let translation = read_pair(s, node, c"inputs:translation")?.unwrap_or_default();
    Ok(Affine2::from_scale_angle_translation(Vec2::from(scale), rotation.to_radians(), Vec2::from(translation)))
}

/// Follow interface connections before reading the terminal input's value.
fn interface_value<T>(
    s: &Scene,
    mut node: usize,
    field: &CStr,
    read: impl FnOnce(&Stage, usize, &CStr) -> Result<Option<T>>,
) -> Result<Option<T>> {
    let mut field = field.to_owned();
    let mut visited = std::collections::HashSet::new();
    while let Some(target) = s.stage.connection(node, &field, 0) {
        let Some((path, input)) = target.rsplit_once('.') else {
            return Ok(None);
        };
        if !input.starts_with("inputs:") || !visited.insert(target.clone()) {
            return Ok(None);
        }
        let (Some(&source), Ok(input)) = (s.ids.get(path), std::ffi::CString::new(input)) else {
            return Ok(None);
        };
        node = source;
        field = input;
    }
    read(&s.stage, node, &field)
}

/// A UsdUVTexture's `inputs:sourceColorSpace`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub(crate) enum SourceColorSpace {
    Auto,
    Raw,
    Srgb,
}
impl SourceColorSpace {
    fn of(s: &Scene, node: usize) -> Self {
        match s.stage.token(node, c"inputs:sourceColorSpace").as_deref() {
            None | Some("auto") => Self::Auto,
            Some("sRGB") => Self::Srgb,
            _ => Self::Raw,
        }
    }
}

/// The Preview Surface inputs read from textures. The glTF document names the
/// diffuse and emissive textures too, for readers that only ask whether a
/// material is textured; the renderer binds these.
#[derive(Default, serde::Deserialize, serde::Serialize)]
pub(crate) struct TextureInputs {
    pub(crate) base_color: Option<TextureInput>,
    pub(crate) emission_color: Option<TextureInput>,
    pub(crate) geometry_opacity: Option<TextureInput>,
    pub(crate) specular_roughness: Option<TextureInput>,
    pub(crate) base_metalness: Option<TextureInput>,
    pub(crate) normal_coordinates: Option<Coordinates>,
}

impl TextureInputs {
    fn coordinates_mut(&mut self) -> impl Iterator<Item = (&'static str, &mut Coordinates)> {
        [
            ("base_color", self.base_color.as_mut().map(|i| &mut i.coordinates)),
            ("emission_color", self.emission_color.as_mut().map(|i| &mut i.coordinates)),
            ("geometry_opacity", self.geometry_opacity.as_mut().map(|i| &mut i.coordinates)),
            ("specular_roughness", self.specular_roughness.as_mut().map(|i| &mut i.coordinates)),
            ("base_metalness", self.base_metalness.as_mut().map(|i| &mut i.coordinates)),
            ("geometry_normal", self.normal_coordinates.as_mut()),
        ].into_iter().filter_map(|(name, coord)| coord.map(|coord| (name, coord)))
    }

    pub(crate) fn describe_coordinates(mut self) -> serde_json::Map<String, Value> {
        self.coordinates_mut()
            .map(|(name, coord)| (name.into(), coord.describe()))
            .collect()
    }
}

pub(crate) fn texture_inputs(material: &gltf::Material<'_>) -> Result<TextureInputs> {
    let Some(raw) = material.extras().as_ref() else {
        return Ok(TextureInputs::default());
    };
    #[derive(serde::Deserialize)]
    struct Extras {
        #[serde(default)]
        usd_textures: TextureInputs,
    }
    Ok(serde_json::from_str::<Extras>(raw.get())?.usd_textures)
}

/// glTF wrap modes for a UsdUVTexture's `inputs:wrapS` or `inputs:wrapT`.
const REPEAT: u32 = 10497;
const CLAMP_TO_EDGE: u32 = 33071;
const MIRRORED_REPEAT: u32 = 33648;

#[derive(Default)]
pub(super) struct Shading {
    pub materials: Vec<Value>,
    pub images: Vec<Value>,
    pub textures: Vec<Value>,
    pub samplers: Vec<Value>,
    image_ids: HashMap<PathBuf, usize>,
    packaged_images: Vec<(usize, Vec<u8>, &'static str)>,
    /// Textures by image and wrap modes: one image file may be read with
    /// different wrapping by different texture nodes.
    texture_ids: HashMap<(usize, [u32; 2]), usize>,
    sampler_ids: HashMap<[u32; 2], usize>,
    variants: HashMap<(usize, bool, bool), (usize, bool)>,
    display: HashMap<([u32; 4], bool, bool), usize>,
}
impl Shading {
    pub(super) fn embed_packaged_images(&mut self, geometry: &mut crate::import::geometry::Geometry) {
        for (image, bytes, mime) in self.packaged_images.drain(..) {
            geometry.bytes.resize(geometry.bytes.len().next_multiple_of(4), 0);
            let offset = geometry.bytes.len();
            geometry.bytes.extend(bytes);
            let view = geometry.views.len();
            geometry.views.push(json!({"buffer":0,"byteOffset":offset,"byteLength":geometry.bytes.len() - offset}));
            self.images[image] = json!({"bufferView":view,"mimeType":mime});
        }
    }

    fn image(&mut self, scene: &Scene, id: usize, file: &Path) -> Option<usize> {
        use vork_usd::Texture;
        let source = scene.texture(id)?;
        if let Texture::Unresolved(path) = source {
            loss(file, &scene.paths[id], "inputs:file", &format!(
                "Showing the texture fallback: could not resolve {path:?} in its authoring layer. Restore the image or correct inputs:file."
            ));
            return None;
        }
        if let Texture::Packaged(path) = source {
            let key = PathBuf::from(&path);
            if let Some(&image) = self.image_ids.get(&key) {
                return Some(image);
            }
            let payload = scene.stage.read_packaged_asset(&path).and_then(|bytes| {
                let mime = match image::guess_format(&bytes)? {
                    image::ImageFormat::Png => "image/png",
                    image::ImageFormat::Jpeg => "image/jpeg",
                    image::ImageFormat::OpenExr => "image/x-exr",
                    _ => anyhow::bail!("package member is not PNG, JPEG or OpenEXR"),
                };
                Ok((bytes, mime))
            });
            let (bytes, mime) = match payload {
                Ok(payload) => payload,
                Err(error) => {
                    loss(file, &scene.paths[id], "inputs:file", &format!(
                        "Showing the texture fallback: could not read the packaged image ({error:#})."
                    ));
                    return None;
                }
            };
            let image = self.images.len();
            self.images.push(Value::Null);
            self.packaged_images.push((image, bytes, mime));
            self.image_ids.insert(key, image);
            return Some(image);
        }
        let Texture::File(path) = source else { unreachable!("external USD image") };
        let uri = crate::import::file_uri(&path).ok()?;
        Some(*self.image_ids.entry(path.clone()).or_insert_with(|| {
            self.images.push(json!({"uri":uri}));
            self.images.len() - 1
        }))
    }

    /// The glTF texture of the UsdUVTexture connected to `input`, the node and
    /// the connected output's name.
    fn texture(
        &mut self,
        s: &Scene,
        shader: usize,
        input: &CStr,
        file: &Path,
    ) -> Option<(usize, usize, String)> {
        let target = s.stage.connection(shader, input, 0)?;
        let (path, output) = target.rsplit_once(".outputs:")?;
        let id = *s.ids.get(path)?;
        if s.stage.token(id, c"info:id").as_deref() != Some("UsdUVTexture") {
            loss(
                file,
                &s.paths[shader],
                input.to_str().ok()?,
                "Showing the Preview Surface input fallback. Bake this connection to a UV texture.",
            );
            return None;
        }
        let image = self.image(s, id, file)?;
        let wrap = [c"inputs:wrapS", c"inputs:wrapT"].map(|field| wrap_mode(s, id, field, file));
        let texture = match self.texture_ids.get(&(image, wrap)) {
            Some(&texture) => texture,
            None => {
                let mut texture = json!({"source":image});
                // A texture without a sampler repeats.
                if wrap != [REPEAT; 2] {
                    let sampler = *self.sampler_ids.entry(wrap).or_insert_with(|| {
                        self.samplers.push(json!({"wrapS":wrap[0],"wrapT":wrap[1]}));
                        self.samplers.len() - 1
                    });
                    texture["sampler"] = json!(sampler);
                }
                self.textures.push(texture);
                self.texture_ids.insert((image, wrap), self.textures.len() - 1);
                self.textures.len() - 1
            }
        };
        Some((texture, id, output.to_owned()))
    }

    /// A texture connected to a colour input: its rgb output, with the node's
    /// scale and bias on the red, green and blue channels.
    fn color_texture(
        &mut self,
        s: &Scene,
        shader: usize,
        input: &CStr,
        file: &Path,
    ) -> Result<Option<TextureInput>> {
        let Some((texture, node, output)) = self.texture(s, shader, input, file) else {
            return Ok(None);
        };
        if output != "rgb" {
            loss(
                file,
                &s.paths[shader],
                input.to_str()?,
                "Showing the colour input fallback. Connect the texture's rgb output.",
            );
            return Ok(None);
        }
        self.affine(s, node, texture, 0, &[0, 1, 2], file)
    }

    fn scalar_texture(
        &mut self,
        s: &Scene,
        shader: usize,
        input: &CStr,
        file: &Path,
    ) -> Result<Option<TextureInput>> {
        let Some((texture, node, output)) = self.texture(s, shader, input, file) else {
            return Ok(None);
        };
        let channel = match output.as_str() {
            "r" => 0,
            "g" => 1,
            "b" => 2,
            "a" => 3,
            _ => {
                loss(
                    file,
                    &s.paths[shader],
                    input.to_str()?,
                    "Showing the scalar input fallback. Connect a single texture channel.",
                );
                return Ok(None);
            }
        };
        self.affine(s, node, texture, channel, &[usize::from(channel)], file)
    }

    /// The texture input with the node's scale, bias and colour space. Only the
    /// `read` channels must be finite.
    fn affine(&self, s: &Scene, node: usize, texture: usize, channel: u8, read: &[usize], file: &Path) -> Result<Option<TextureInput>> {
        let components = |field, default| -> Result<[f32; 4]> {
            let values = s.stage.numeric_components(node, field)
                .with_context(|| format!("read USD texture input on {}", s.paths[node]))?
                .unwrap_or_default();
            Ok(std::array::from_fn(|i| values.get(i).map_or(default, |&v| v as f32)))
        };
        let scale = components(c"inputs:scale", 1.)?;
        let bias = components(c"inputs:bias", 0.)?;
        if read.iter().any(|&i| !scale[i].is_finite() || !bias[i].is_finite()) {
            loss(
                file,
                &s.paths[node],
                "inputs:scale / inputs:bias",
                "Showing the Preview Surface input fallback. Use finite UV texture scale and bias.",
            );
            return Ok(None);
        }
        Ok(Some(TextureInput {
            texture,
            channel,
            // Other channels may be unused. A non-finite component only
            // invalidates connections that read that component.
            scale: scale.map(|v| if v.is_finite() { v } else { 1. }),
            bias: bias.map(|v| if v.is_finite() { v } else { 0. }),
            color_space: SourceColorSpace::of(s, node),
            coordinates: Coordinates::read(s, node, file)?,
        }))
    }

    pub fn material(&mut self, s: &Scene, prim: usize, file: &Path) -> Result<usize> {
        let mut value = json!({"name":s.paths[prim],"extras":{"usd_path":s.paths[prim]}});
        let source = s.stage.connection(prim, c"outputs:surface", 0);
        if let Some(shader) = source
            .as_deref()
            .and_then(|t| t.split_once(".outputs:"))
            .and_then(|(p, _)| s.ids.get(p))
            .copied()
        {
            if s.stage.token(shader, c"info:id").as_deref() == Some("UsdPreviewSurface") {
                let location = || format!("read USD shader input on {}", s.paths[shader]);
                let mut inputs = TextureInputs {
                    base_color: self.color_texture(s, shader, c"inputs:diffuseColor", file)?,
                    emission_color: self.color_texture(s, shader, c"inputs:emissiveColor", file)?,
                    geometry_opacity: self.scalar_texture(s, shader, c"inputs:opacity", file)?,
                    specular_roughness: self.scalar_texture(s, shader, c"inputs:roughness", file)?,
                    base_metalness: self.scalar_texture(s, shader, c"inputs:metallic", file)?,
                    normal_coordinates: None,
                };
                let alpha = s
                    .stage
                    .number(shader, c"inputs:opacity")
                    .unwrap_or(1.)
                    .clamp(0., 1.);
                let rgb = if inputs.base_color.is_some() {
                    vec![1.; 3]
                } else {
                    s.stage
                        .vec3(shader, c"inputs:diffuseColor").with_context(location)?
                        .unwrap_or_else(|| vec![0.18; 3])
                };
                let mut pbr = json!({"baseColorFactor":[rgb[0],rgb[1],rgb[2],if inputs.geometry_opacity.is_some() {1.} else {alpha}],
                    "metallicFactor":if inputs.base_metalness.is_some() {1.} else {s.stage.number(shader,c"inputs:metallic").unwrap_or(0.)},
                    "roughnessFactor":if inputs.specular_roughness.is_some() {1.} else {s.stage.number(shader,c"inputs:roughness").unwrap_or(0.5)}});
                if let Some(input) = &inputs.base_color {
                    pbr["baseColorTexture"] = json!({"index":input.texture});
                }
                let sampled_opacity = inputs.geometry_opacity.is_some();
                if let Some(input) = &inputs.emission_color {
                    // The texture replaces the constant emission, as the
                    // diffuse texture replaces the constant colour.
                    value["emissiveTexture"] = json!({"index":input.texture});
                    value["emissiveFactor"] = json!([1., 1., 1.]);
                } else if let Some(color) = s.stage.vec3(shader, c"inputs:emissiveColor").with_context(location)? {
                    value["emissiveFactor"] = json!(color);
                }
                if let Some(ior) = s.stage.number(shader, c"inputs:ior") {
                    if ior.is_finite() && ior >= 1. {
                        value["extensions"]["KHR_materials_ior"] = json!({"ior":ior});
                    } else {
                        loss(
                            file,
                            &s.paths[shader],
                            "inputs:ior",
                            &format!("Showing IOR 1.5 for ior {ior}. Use a finite ior of at least 1."),
                        );
                    }
                }
                value["pbrMetallicRoughness"] = pbr;
                if let Some((index, node, _)) = self.texture(s, shader, c"inputs:normal", file) {
                    inputs.normal_coordinates = Some(Coordinates::read(s, node, file)?);
                    value["normalTexture"] = json!({"index":index});
                }
                value["extras"]["usd_textures"] = serde_json::to_value(inputs)?;
                let threshold = s
                    .stage
                    .number(shader, c"inputs:opacityThreshold")
                    .unwrap_or(0.);
                if threshold > 0. {
                    value["alphaMode"] = json!("MASK");
                    value["alphaCutoff"] = json!(threshold);
                } else if sampled_opacity || alpha < 1. {
                    value["alphaMode"] = json!("BLEND");
                }
            } else {
                loss(
                    file,
                    &s.paths[prim],
                    "outputs:surface",
                    "Showing a default material. Supply a universal UsdPreviewSurface or override this material.",
                );
            }
        }
        let index = self.materials.len();
        self.materials.push(value);
        Ok(index)
    }

    /// A material can be bound to geometry with or without st, and to both
    /// single- and double-sided prims. Keep its authored override identity.
    pub fn variant(&mut self, source: usize, has_st: bool, double_sided: bool) -> Result<(usize, bool)> {
        if has_st && !double_sided {
            return Ok((source, false));
        }
        let key = (source, has_st, double_sided);
        if let Some(&variant) = self.variants.get(&key) {
            return Ok(variant);
        }
        let mut value = self.materials[source].clone();
        let mut missing_st = false;
        if !has_st && let Some(data) = value["extras"].get_mut("usd_textures") {
            let mut inputs: TextureInputs = serde_json::from_value(data.take())?;
            for (_, coordinates) in inputs.coordinates_mut() {
                if let Coordinates::St { fallback, .. } = *coordinates {
                    *coordinates = Coordinates::ReaderFallback(fallback);
                    missing_st = true;
                }
            }
            *data = serde_json::to_value(inputs)?;
        }
        let index = if missing_st || double_sided {
            value["extras"]["source_slot"] = json!(source);
            value["doubleSided"] = json!(double_sided);
            let index = self.materials.len();
            self.materials.push(value);
            index
        } else {
            source
        };
        let variant = (index, missing_st);
        self.variants.insert(key, variant);
        Ok(variant)
    }

    pub fn display_material(&mut self, rgba: [u32; 4], blend: bool, double_sided: bool) -> usize {
        *self.display.entry((rgba, blend, double_sided)).or_insert_with(|| {
            let rgba = rgba.map(f32::from_bits);
            let index = self.materials.len();
            self.materials.push(json!({
                "name": format!("Display color #{index}"),
                "doubleSided": double_sided,
                "alphaMode": if blend { "BLEND" } else { "OPAQUE" },
                "pbrMetallicRoughness": {
                    "baseColorFactor": rgba, "metallicFactor": 0., "roughnessFactor": 0.5
                }
            }));
            index
        })
    }

}

/// A UsdUVTexture wrap mode as a glTF one. Unauthored and `useMetadata` repeat
/// (image files carry no wrap metadata vork reads); `black` has no glTF or GPU
/// sampler form and clamps to the edge, with a warning.
fn wrap_mode(s: &Scene, node: usize, field: &CStr, file: &Path) -> u32 {
    match s.stage.token(node, field).as_deref() {
        None | Some("useMetadata" | "repeat") => REPEAT,
        Some("clamp") => CLAMP_TO_EDGE,
        Some("mirror") => MIRRORED_REPEAT,
        Some(mode) => {
            loss(
                file,
                &s.paths[node],
                field.to_str().unwrap_or("wrap"),
                &format!("Showing clamp to edge for wrap mode {mode:?}. Use repeat, mirror or clamp, or pad the image with black."),
            );
            CLAMP_TO_EDGE
        }
    }
}
