use super::*;

fn scalar(map: &ufbx::MaterialMap, fallback: f64) -> f64 {
    if map.has_value {
        map.value_vec4.x
    } else {
        fallback
    }
}

fn color(map: &ufbx::MaterialMap, fallback: [f64; 3]) -> [f64; 3] {
    if !map.has_value {
        return fallback;
    }
    let v = map.value_vec4;
    [v.x, v.y, v.z]
}

fn legacy_coverage(mat: &ufbx::Material, file: &Path, path: &str) -> f64 {
    let f = &mat.fbx;
    if f.transparency_color.has_value {
        let c = color(&f.transparency_color, [0.; 3]);
        if c[0] != c[1] || c[1] != c[2] {
            loss(
                file,
                path,
                "TransparentColor",
                "Reducing RGB transparency to luminance. Bake scalar coverage or override the material.",
            );
        }
        return 1. - scalar(&f.transparency_factor, 1.) * vork_scene::v2::luminance_rec709_f64(c);
    }
    if let Some(opacity) = ufbx::find_prop(&mat.element.props, "Opacity") {
        return opacity.value_vec4.x;
    }
    1. - scalar(&f.transparency_factor, 0.)
}

fn material(file: &Path, path: &str, mat: &ufbx::Material) -> Value {
    use ufbx::ShaderType::*;
    let p = &mat.pbr;
    let f = &mat.fbx;
    let legacy = matches!(mat.shader_type, FbxLambert | FbxPhong);
    let (mut base, weight, roughness, opacity, specular) = if legacy {
        let phong = mat.shader_type == FbxPhong;
        if phong {
            loss(
                file,
                path,
                "Shininess",
                "Microfacet highlight tails differ from Phong. Override the material to retune the highlight.",
            );
        }
        (
            color(&f.diffuse_color, [0.8; 3]),
            scalar(&f.diffuse_factor, 1.),
            if phong {
                (2. / (scalar(&f.specular_exponent, 20.).max(0.) + 2.)).powf(0.25)
            } else {
                1.
            },
            legacy_coverage(mat, file, path),
            if phong {
                scalar(&f.specular_factor, 1.)
            } else {
                0.
            },
        )
    } else {
        (
            color(&p.base_color, [0.8; 3]),
            scalar(&p.base_factor, 1.),
            if p.glossiness.has_value {
                p.roughness.value_vec4.x
            } else {
                scalar(&p.roughness, 0.5)
            },
            scalar(&p.opacity, 1.),
            scalar(&p.specular_factor, 1.),
        )
    };
    for channel in &mut base {
        *channel = (*channel * weight).clamp(0., 1.);
    }
    let mut m = json!({"name":path,"pbrMetallicRoughness":{"baseColorFactor":[base[0],base[1],base[2],opacity.clamp(0.,1.)],
        "roughnessFactor":roughness.clamp(0.,1.),"metallicFactor":scalar(&p.metalness,0.).clamp(0.,1.)},
        "extensions":{"KHR_materials_specular":{"specularFactor":specular.clamp(0.,1.),
            "specularColorFactor":color(if legacy {&f.specular_color} else {&p.specular_color},[1.;3])}}});
    if opacity < 1. {
        m["alphaMode"] = json!("BLEND");
    }
    for (map, ext, key) in [
        (&p.specular_ior, "KHR_materials_ior", "ior"),
        (
            &p.transmission_factor,
            "KHR_materials_transmission",
            "transmissionFactor",
        ),
        (&p.coat_factor, "KHR_materials_clearcoat", "clearcoatFactor"),
        (
            &p.coat_roughness,
            "KHR_materials_clearcoat",
            "clearcoatRoughnessFactor",
        ),
    ] {
        if map.has_value && !(legacy && ext == "KHR_materials_transmission") {
            let mut value = map.value_vec4.x;
            if key == "ior" && value < 1. {
                loss(
                    file,
                    path,
                    "specular_ior",
                    "Using IOR 1 for a sub-unit dielectric. Override the optical IOR to adjust refraction.",
                );
                value = 1.;
            }
            m["extensions"][ext][key] = json!(value);
        }
    }
    let emission = color(&p.emission_color, [0.; 3]);
    let intensity = scalar(&p.emission_factor, 1.);
    if intensity > 0. && emission.iter().any(|&c| c > 0.) {
        m["emissiveFactor"] = json!(emission);
        m["extensions"]["KHR_materials_emissive_strength"] = json!({"emissiveStrength":intensity});
    }
    m
}

#[derive(Default)]
pub(super) struct Textures<'a> {
    pub(super) sources: Option<&'a crate::asset_revision::SourceFiles>,
    pub(super) error: Option<anyhow::Error>,
    pub(super) images: Vec<Value>,
    pub(super) textures: Vec<Value>,
    pub(super) samplers: Vec<Value>,
    indices: HashMap<u32, usize>,
    pub(super) uv_sets: Vec<String>,
    pub(super) available: Option<std::collections::HashSet<String>>,
    pub(super) used_sets: std::collections::HashSet<String>,
}

pub(super) fn external_image(texture: &ufbx::Texture) -> Option<(String, &'static str)> {
    if texture.type_ != ufbx::TextureType::File {
        return None;
    }
    let source = if texture.relative_filename.is_empty() {
        &texture.filename
    } else {
        &texture.relative_filename
    };
    let name = source.replace('\\', "/");
    let mime = match Path::new(&name)
        .extension()?
        .to_str()?
        .to_ascii_lowercase()
        .as_str()
    {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "exr" => "image/x-exr",
        _ => return None,
    };
    Some((name, mime))
}

impl Textures<'_> {
    fn binding(
        &mut self,
        file: &Path,
        path: &str,
        field: &str,
        map: &ufbx::MaterialMap,
        geometry: &mut Geometry,
    ) -> Option<Value> {
        let texture = map
            .texture
            .as_ref()
            .filter(|_| map.texture_enabled && !map.feature_disabled)?;
        let unsupported = || {
            loss(
                file,
                path,
                field,
                "Using the source socket value. Bake this map to a local PNG, JPEG or OpenEXR, or override the material.",
            )
        };
        if texture.type_ != ufbx::TextureType::File {
            unsupported();
            return None;
        }
        let uv = texture.uv_set.as_ref();
        let uv = if uv == "default" { "" } else { uv };
        if self
            .available
            .as_ref()
            .is_some_and(|sets| !sets.contains(uv))
        {
            loss(
                file,
                path,
                field,
                "Using the socket value because its UV set is missing. Restore the UV set or override the material.",
            );
            return None;
        }
        if !self.used_sets.contains(uv) && self.used_sets.len() == 2 {
            loss(
                file,
                path,
                field,
                "Using the socket value because the material reads more than two UV sets. Bake its maps to a shared UV set.",
            );
            return None;
        }
        let id = texture.element.typed_id;
        let index = if let Some(&index) = self.indices.get(&id) {
            index
        } else {
            let external;
            let (data, mime, uri) = if texture.content.is_empty() {
                let Some((filename, mime)) = external_image(texture) else {
                    unsupported();
                    return None;
                };
                let path = file.parent().unwrap_or(Path::new(".")).join(&filename);
                let result = if let Some(sources) = self.sources {
                    sources.source(&path).read().map(Some)
                } else {
                    crate::asset_revision::SourceFiles::default().source(&path).open_regular().map(|_| None)
                };
                match result {
                    Ok(Some(bytes)) => {
                        external = bytes;
                        (external.as_slice(), mime, None)
                    }
                    Ok(None) => (
                        &[][..],
                        mime,
                        Some(
                            filename
                                .split('/')
                                .map(|s| urlencoding::encode(s))
                                .collect::<Vec<_>>()
                                .join("/"),
                        ),
                    ),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        loss(
                            file,
                            path.to_string_lossy().as_ref(),
                            field,
                            "Missing FBX texture. Restore the image to use this map.",
                        );
                        return None;
                    }
                    Err(e) => {
                        self.error = Some(
                            anyhow::Error::new(e)
                                .context(format!("read FBX texture {}", path.display())),
                        );
                        return None;
                    }
                }
            } else {
                let data: &[u8] = texture.content.as_ref();
                let mime = if data.starts_with(b"\x89PNG") {
                    "image/png"
                } else if data.starts_with(&[255, 216]) {
                    "image/jpeg"
                } else if data.starts_with(&[0x76, 0x2f, 0x31, 0x01]) {
                    "image/x-exr"
                } else {
                    unsupported();
                    return None;
                };
                (data, mime, None)
            };
            let image = if let Some(uri) = uri {
                json!({"uri":uri,"mimeType":mime})
            } else {
                while geometry.bytes.len() % 4 != 0 {
                    geometry.bytes.push(0);
                }
                let view = geometry.views.len();
                geometry.views.push(
                    json!({"buffer":0,"byteOffset":geometry.bytes.len(),"byteLength":data.len()}),
                );
                geometry.bytes.extend_from_slice(data);
                json!({"bufferView":view,"mimeType":mime})
            };
            let index = self.images.len();
            let wrap = |w| {
                if w == ufbx::WrapMode::Clamp {
                    33071
                } else {
                    10497
                }
            };
            self.images.push(image);
            self.samplers
                .push(json!({"wrapS":wrap(texture.wrap_u),"wrapT":wrap(texture.wrap_v)}));
            self.textures.push(json!({"source":index,"sampler":index}));
            self.indices.insert(id, index);
            index
        };
        let uv = texture.uv_set.as_ref();
        let set = if uv.is_empty() || uv == "default" {
            0
        } else {
            if !self.uv_sets.iter().any(|s| s == uv) {
                self.uv_sets.push(uv.to_owned());
            }
            1 + self.uv_sets.iter().position(|s| s == uv).unwrap()
        };
        let mut info = json!({"index":index,"texCoord":set});
        if texture.has_uv_transform {
            // Conjugate the sampling transform by the FBX-to-glTF V flip.
            let m = texture.uv_to_texture;
            let sx = m.m00.hypot(m.m10);
            let sy = if sx > 0. {
                (m.m00 * m.m11 - m.m01 * m.m10) / sx
            } else {
                m.m01.hypot(m.m11)
            };
            info["extensions"]["KHR_texture_transform"] = json!({"scale":[sx,sy],"rotation":(-m.m10).atan2(m.m00),"offset":[m.m03+m.m01,1.-m.m13-m.m11]});
        }
        self.used_sets
            .insert(if uv == "default" { "" } else { uv }.to_owned());
        Some(info)
    }
}

fn declared_space(
    map: &ufbx::MaterialMap,
    file: &Path,
    path: &str,
    field: &str,
) -> Option<vork_scene::v2::ColorSpace> {
    use vork_scene::v2::ColorSpace::*;
    let texture = map.texture.as_ref()?;
    let property = texture.element.props.props.iter().find(|p| {
        p.name
            .rsplit('|')
            .next()
            .is_some_and(|name| name.eq_ignore_ascii_case("ColorSpace"))
    })?;
    match property.value_str.to_ascii_lowercase().as_str() {
        "" | "srgb" => None,
        "raw" | "non-color" => Some(NonColor),
        "linear" | "linear rec.709" | "scene-linear rec.709-srgb" => Some(LinearRec709),
        "acescg" => Some(ACEScg),
        "display p3" => Some(DisplayP3),
        "linear rec.2020" => Some(LinearRec2020),
        _ => {
            loss(
                file,
                path,
                field,
                "Reading the unrecognized colour space as sRGB. Convert the image to sRGB or override the material.",
            );
            None
        }
    }
}

pub(super) fn shading(
    file: &Path,
    path: &str,
    mat: &ufbx::Material,
    geometry: &mut Geometry,
    textures: &mut Textures,
    metres_per_unit: f64,
) -> Value {
    let mut m = material(file, path, mat);
    if !matches!(
        mat.shader_type,
        ufbx::ShaderType::FbxPhong
            | ufbx::ShaderType::FbxLambert
            | ufbx::ShaderType::ShaderfxGraph
            | ufbx::ShaderType::ArnoldStandardSurface
            | ufbx::ShaderType::OslStandardSurface
            | ufbx::ShaderType::E3DsMaxPhysicalMaterial
    ) {
        loss(
            file,
            path,
            "shader model",
            "Using the available typed surface inputs. Bake maps to a supported material or override this material.",
        );
    }
    if mat.shader_type == ufbx::ShaderType::E3DsMaxPhysicalMaterial
        && mat
            .element
            .props
            .props
            .iter()
            .any(|p| p.name.ends_with("brdf_mode") && p.value_int != 0)
    {
        loss(
            file,
            path,
            "reflectance curve",
            "Using dielectric Fresnel from IOR. Override the material to match the custom reflectance curve.",
        );
    }
    let p = &mat.pbr;
    let legacy = matches!(
        mat.shader_type,
        ufbx::ShaderType::FbxLambert | ufbx::ShaderType::FbxPhong
    );
    let base = if legacy {
        &mat.fbx.diffuse_color
    } else {
        &p.base_color
    };
    if let Some(info) = textures.binding(file, path, "base_color", base, geometry) {
        m["pbrMetallicRoughness"]["baseColorTexture"] = info;
    }
    for (key, field, map) in [
        ("emissiveTexture", "emission_color", &p.emission_color),
        ("normalTexture", "geometry_normal", &p.normal_map),
    ] {
        if let Some(info) = textures.binding(file, path, field, map, geometry) {
            m[key] = info;
        }
    }
    let stingray = mat.shader_type == ufbx::ShaderType::ShaderfxGraph;
    let mut values = serde_json::Map::new();
    let mut maps = serde_json::Map::new();
    for (field, map, info) in [
        (
            "base_color",
            base,
            &m["pbrMetallicRoughness"]["baseColorTexture"],
        ),
        ("emission_color", &p.emission_color, &m["emissiveTexture"]),
    ] {
        if !info.is_null()
            && let Some(space) = declared_space(map, file, path, field)
        {
            maps.insert(
                field.into(),
                json!({"info":info,"rgb":true,"srgb":true,"space":space}),
            );
        }
    }
    for (key, map, rgb) in [
        ("geometry_opacity", &p.opacity, false),
        ("base_weight", &p.base_factor, false),
        ("base_metalness", &p.metalness, false),
        ("specular_roughness", &p.roughness, false),
        ("specular_color", &p.specular_color, true),
        ("specular_weight", &p.specular_factor, false),
        (
            "specular_roughness_anisotropy",
            &p.specular_anisotropy,
            false,
        ),
        ("transmission_color", &p.transmission_color, true),
        ("transmission_weight", &p.transmission_factor, false),
        ("transmission_depth", &p.transmission_depth, false),
        ("subsurface_weight", &p.subsurface_factor, false),
        ("subsurface_color", &p.subsurface_color, true),
        ("subsurface_radius_scale", &p.subsurface_radius, true),
        ("subsurface_radius", &p.subsurface_scale, false),
        (
            "subsurface_scatter_anisotropy",
            &p.subsurface_anisotropy,
            false,
        ),
        ("coat_weight", &p.coat_factor, false),
        ("coat_color", &p.coat_color, true),
        ("coat_roughness_anisotropy", &p.coat_anisotropy, false),
        ("coat_roughness", &p.coat_roughness, false),
        ("coat_ior", &p.coat_ior, false),
        ("fuzz_weight", &p.sheen_factor, false),
        ("fuzz_color", &p.sheen_color, true),
        ("fuzz_roughness", &p.sheen_roughness, false),
    ] {
        // ufbx also exposes legacy transparency as PBR transmission. For these
        // shaders it controls coverage, so it must not open a refraction lobe.
        if legacy && matches!(key, "transmission_weight" | "transmission_color") {
            if map.texture_enabled && map.texture.is_some() {
                loss(
                    file,
                    path,
                    "transparency map",
                    "Using scalar coverage. Bake the transparency map to an opacity mask and override the material.",
                );
            }
            continue;
        }
        if !legacy && map.has_value {
            values.insert(
                key.into(),
                if rgb {
                    json!(color(map, [1.; 3]))
                } else {
                    let units = if matches!(key, "transmission_depth" | "subsurface_radius") {
                        metres_per_unit
                    } else {
                        1.
                    };
                    json!([map.value_vec4.x * units])
                },
            );
        }
        if let Some(info) = textures.binding(file, path, key, map, geometry) {
            if key == "geometry_opacity" {
                m["alphaMode"] = json!("BLEND");
            }
            if (!map.has_value || stingray) && !rgb {
                values.insert(key.into(), json!([1.]));
            }
            maps.insert(key.into(), json!({"info":info,"rgb":rgb,"srgb":rgb,"space":if rgb {declared_space(map,file,path,key)} else {None}}));
        }
    }
    if !legacy {
        let base = if stingray && !m["pbrMetallicRoughness"]["baseColorTexture"].is_null() {
            [1.; 3]
        } else {
            color(&p.base_color, [0.8; 3])
        };
        if stingray && !m["emissiveTexture"].is_null() {
            m["emissiveFactor"] = json!([1., 1., 1.]);
            m["extensions"]["KHR_materials_emissive_strength"] =
                json!({"emissiveStrength":scalar(&p.emission_factor,1.)});
        }
        let rgba = &mut m["pbrMetallicRoughness"]["baseColorFactor"];
        for i in 0..3 {
            rgba[i] = json!(base[i]);
        }
        values.insert(
            "geometry_thin_walled".into(),
            json!([u8::from(mat.features.thin_walled.enabled)]),
        );
        if mat.features.sheen.enabled || mat.features.coat.enabled {
            loss(
                file,
                path,
                "sheen/coat",
                "Using OpenPBR fuzz and coat energy. Override their weights to match the source look.",
            );
        }
    }
    if p.opacity.has_value && p.opacity.value_components >= 3 {
        let c = color(&p.opacity, [1.; 3]);
        if c[0] != c[1] || c[1] != c[2] {
            let luma = vork_scene::v2::luminance_rec709_f64(c);
            m["pbrMetallicRoughness"]["baseColorFactor"][3] = json!(luma);
            values.insert("geometry_opacity".into(), json!([luma]));
            m["alphaMode"] = json!("BLEND");
            loss(
                file,
                path,
                "opacity",
                "Using luminance for RGB coverage. Bake a scalar opacity mask or override the material.",
            );
        }
    }
    for (key, map) in [
        ("ambient", &mat.fbx.ambient_color),
        ("reflection", &mat.fbx.reflection_color),
        ("ambient_occlusion", &p.ambient_occlusion),
    ] {
        if map.texture.is_some() && map.texture_enabled {
            loss(
                file,
                path,
                key,
                "Omitting baked lighting. Bake it into base colour or override the material.",
            );
        }
    }
    for (field, map, visible) in [
        (
            "diffuse_roughness",
            &p.diffuse_roughness,
            "using Lambert diffuse",
        ),
        (
            "specular_rotation",
            &p.specular_rotation,
            "using the mesh tangent for anisotropy",
        ),
        (
            "coat_rotation",
            &p.coat_rotation,
            "using the mesh tangent for coat anisotropy",
        ),
        (
            "transmission_extra_roughness",
            &p.transmission_extra_roughness,
            "using the shared specular roughness",
        ),
        (
            "transmission_scatter",
            &p.transmission_scatter,
            "using absorption without interior scattering",
        ),
        (
            "displacement",
            &p.displacement_map,
            "showing the original surface",
        ),
        (
            "matte",
            &p.matte_factor,
            "shading the surface as a regular material",
        ),
    ] {
        if (map.texture_enabled && map.texture.is_some())
            || (map.has_value
                && [map.value_vec4.x, map.value_vec4.y, map.value_vec4.z]
                    .iter()
                    .any(|v| v.abs() > 1e-8))
        {
            loss(
                file,
                path,
                field,
                &format!(
                    "FBX {field} approximation: {visible}. Bake the effect or override the material."
                ),
            );
        }
    }
    if p.coat_normal.texture.is_some() && p.coat_normal.texture_enabled {
        if let Some(info) =
            textures.binding(file, path, "geometry_coat_normal", &p.coat_normal, geometry)
        {
            maps.insert(
                "geometry_coat_normal".into(),
                json!({"info":info,"rgb":true,"srgb":false}),
            );
        }
    }
    m["extras"] = json!({"values":values,"maps":maps,"source_id":super::source_id(&mat.element)});
    m
}

/// Apply FBX sockets that have no equivalent in the glTF material model to the
/// OpenPBR builder before material classification.
pub(crate) fn bind_surface(
    installer: &mut crate::materials::TextureInstaller,
    doc: &gltf::Document,
    source: &gltf::Material,
    images: &crate::materials::ImportedImages,
    buffers: &[gltf::buffer::Data],
    file: &Path,
    clay: bool,
    builder: &mut crate::materials::RecordBuilder,
    uv_sources: &mut crate::materials::GltfUvSources,
) -> Result<()> {
    let Some(raw) = source.extras() else {
        return Ok(());
    };
    let extra: Value = serde_json::from_str(raw.get())?;
    if let Some(values) = extra["values"].as_object() {
        for (name, value) in values {
            // Retain optical scalars for validation before the caller strips clay optics.
            if clay && !matches!(name.as_str(), "geometry_opacity" | "transmission_weight" | "geometry_thin_walled") {
                continue;
            }
            let v: Vec<f32> = serde_json::from_value(value.clone())?;
            builder.set(name, &v);
        }
    }
    if let Some(maps) = extra["maps"].as_object() {
        for (name, binding) in maps {
            if clay && name != "geometry_opacity" {
                continue;
            }
            let info = &binding["info"];
            let source_uv = info["texCoord"].as_u64().unwrap_or(0) as u32;
            let uv = uv_sources.bind(source_uv)?;
            let texture = doc
                .textures()
                .nth(info["index"].as_u64().context("FBX texture index")? as usize)
                .context("FBX texture")?;
            let (image, key) = images.get(texture.source().index())?;
            let srgb = binding["srgb"] == true;
            let view = if let Some(space) = serde_json::from_value::<
                Option<vork_scene::v2::ColorSpace>,
            >(binding["space"].clone())?
            {
                let mut hash = blake3::Hasher::new();
                hash.update(key.as_bytes());
                hash.update(&serde_json::to_vec(&space)?);
                let key = hash.finalize();
                if image.integer16() {
                    installer.upload_declared_integer16(image, key, space)?
                } else {
                    let location = || format!("read FBX texture {} ({name}) from {}", texture.index(), file.display());
                    let (encoded, _) =
                        crate::materials::encoded_image(&texture.source(), buffers, file.parent()).with_context(location)?;
                    let format = vork_std::hdr::guess_format(&encoded).with_context(location)?;
                    let pixels = crate::texture_source::decode_color_format(
                        format,
                        &encoded,
                        installer.r.device.limits().max_texture_dimension_2d,
                        Some(space),
                        crate::texture_source::upload(false),
                    ).with_context(location)?;
                    let data = crate::materials::Image::from(crate::materials::decoded_data(pixels)?);
                    installer.upload(Some((&data, key)), false, false)?
                }
            } else {
                installer.upload(Some((image, key)), srgb && !image.float(), false)?
            };
            let sampler = crate::materials::material_sampler(&installer.r.device, Some(texture));
            let xf = &info["extensions"]["KHR_texture_transform"];
            let tap = crate::materials::Tap::from_srt(
                installer.slot(view, sampler),
                uv,
                serde_json::from_value(xf["scale"].clone()).unwrap_or([1.; 2]),
                xf["rotation"].as_f64().unwrap_or(0.) as f32,
                serde_json::from_value(xf["offset"].clone()).unwrap_or([0.; 2]),
            );
            builder.bind(name, tap, if binding["rgb"] == true { 4 } else { 0 })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejected_map_leaves_both_uv_slots_available() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut objects = String::new();
        let mut links = String::new();
        for (i, (set, ext)) in [("A", "tga"), ("B", "png"), ("C", "jpg")]
            .into_iter()
            .enumerate()
        {
            let mat = 10 + i;
            let tex = 20 + i;
            objects.push_str(&format!(
                r#"
 Material: {mat},"Material::{set}","" {{
 ShadingModel: "lambert"
 }}
 Texture: {tex},"Texture::{set}","" {{
 Type: "TextureVideoClip"
 FileName: "{set}.{ext}"
 RelativeFilename: "{set}.{ext}"
 Properties70: {{
 P: "UVSet","KString","","","{set}"
 }}
 }}
"#
            ));
            links.push_str(&format!(" C: \"OP\",{tex},{mat},\"DiffuseColor\"\n"));
            std::fs::write(dir.path().join(format!("{set}.{ext}")), [])?;
        }
        let file = format!(
            "; FBX 7.4.0 project file\nFBXHeaderExtension: {{ FBXVersion: 7400 }}\nObjects: {{{objects}}}\nConnections: {{\n{links}}}\n"
        );
        let scene = ufbx::load_memory(file.as_bytes(), Default::default())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let mut textures = Textures::default();
        let mut geometry = Geometry::default();
        let path = dir.path().join("maps.fbx");
        let accepted: Vec<_> = scene
            .materials
            .iter()
            .map(|m| {
                textures
                    .binding(
                        &path,
                        "/material",
                        "diffuse",
                        &m.fbx.diffuse_color,
                        &mut geometry,
                    )
                    .is_some()
            })
            .collect();
        assert_eq!(accepted, [false, true, true]);
        Ok(())
    }
}
