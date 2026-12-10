//! Static triangle packing, including corner expansion for generated normals.
use super::*;
use ::vork_scene::v2::{BufferType, diagnostics::buffer_reference};
use vork_limits::host::{Budget, Phase, Reservation};
use vork_std::modelling::Named;

pub(crate) fn triangle_geometry<'a>(
    scene: &Scene,
    name: &str,
    buffers: &SceneBuffers,
    names: &[String],
    generate_flat_normals: bool,
    room: &'a Budget,
) -> Result<(crate::geometry::Geometry, Reservation<'a>)> {
    let source = &scene.geometry[name];
    let reference = |id: &str| buffer_reference(id, &scene.buffers[id]);
    let column = |key: &str| -> Result<Option<&AttributeData>> {
        source
            .attributes
            .get(key)
            .map(|id| {
                buffers
                    .data
                    .get(id)
                    .with_context(|| format!("unknown attribute buffer {id}"))
            })
            .transpose()
    };
    let p = column("POSITION")?.context("missing geometry attribute POSITION")?;
    ensure!(p.element_type == BufferType::Vec3, "POSITION requires vec3");
    let vertices = p.count();
    u32::try_from(vertices).context("geometry vertex count exceeds u32")?;
    for (channel, id) in &source.attributes {
        let found = buffers.data[id].count();
        ensure!(
            found == vertices,
            "geometry {name:?}, {}: expected {vertices} {channel} elements to match POSITION {}, found {found}",
            reference(id),
            reference(&source.attributes["POSITION"])
        );
    }
    let normal = column("NORMAL")?;
    let tangent = column("TANGENT")?;
    let uvs = [column("TEXCOORD_0")?, column("TEXCOORD_1")?];
    ensure!(
        normal.is_none_or(|data| data.element_type == BufferType::Vec3),
        "NORMAL requires vec3"
    );
    ensure!(
        tangent.is_none_or(|data| data.element_type == BufferType::Vec4),
        "TANGENT requires vec4"
    );
    for (i, uv) in uvs.iter().enumerate() {
        ensure!(
            uv.is_none_or(|data| data.element_type == BufferType::Vec2),
            "TEXCOORD_{i} requires vec2"
        );
    }
    fn row<const N: usize>(data: &AttributeData, i: usize) -> [f32; N] {
        std::array::from_fn(|k| f32::from_bits(data.words[i * N + k]))
    }
    let index_data = source
        .indices
        .as_ref()
        .map(|id| {
            buffers
                .data
                .get(id)
                .context("unknown geometry index buffer")
        })
        .transpose()?;
    ensure!(
        index_data.is_none_or(|data| data.element_type == BufferType::U32),
        "indices require u32"
    );
    let raw = index_data.map(|data| data.words.as_slice());
    let corner_count = raw.map_or(vertices, <[u32]>::len);
    let polygons = if let Some(sizes) = &source.face_vertex_counts {
        let positions = room.array("polygon control points", vertices, |i| row::<3>(p, i))?;
        let implicit;
        let indices = if let Some(raw) = raw {
            raw
        } else {
            implicit = room.array("polygon control indices", vertices, |i| i as u32)?;
            &implicit[..]
        };
        Some(
            crate::polygon::triangulate_in(&positions, indices, sizes, room).with_context(|| {
                format!(
                    "geometry {name:?}, {} (POSITION {})",
                    reference(
                        source
                            .indices
                            .as_ref()
                            .unwrap_or(&source.attributes["POSITION"])
                    ),
                    reference(&source.attributes["POSITION"])
                )
            })?,
        )
    } else {
        None
    };
    let source_indices = polygons.as_deref().or(raw);
    let corners = source_indices.map_or(corner_count, <[u32]>::len);
    ensure!(
        corners % 3 == 0,
        "geometry {name:?}, {}: expected an index count divisible by 3, found {corners}",
        reference(
            source
                .indices
                .as_ref()
                .unwrap_or(&source.attributes["POSITION"])
        )
    );
    if let Some(indices) = source_indices {
        crate::polygon::validate_index_range(indices, vertices, "triangle")?;
    }
    let flat = generate_flat_normals && normal.is_none()
        && source
            .subdivision
            .as_ref()
            .is_none_or(|s| s.render_levels == 0);
    let output = if flat { corners } else { vertices };
    u32::try_from(output).context("flat-normal corner count exceeds u32 addressing")?;
    let index = |i: usize| source_indices.map_or(i, |values| values[i] as usize);
    let point = |i: usize| if flat { index(i) } else { i };
    let columns = || super::retained_point_columns(scene, name, buffers, names);
    let mut phase = Phase::default();
    let vertex_stream = phase.array(output)?;
    let indices = phase.array(corners)?;
    let primitives = phase.array(corners / 3)?;
    let ids = phase.array(if flat { output } else { 0 })?;
    let headers = phase.array(columns().count())?;
    let streams = phase.arrays(output, columns().count())?;
    let mut reserve = phase.reserve(room, "operand vertex decoding")?;
    let mut retained = Phase::default().reserve(room, "triangle geometry")?;
    let mut packed = reserve
        .fill(vertex_stream, |i| {
            let original = point(i);
            Vertex {
                POSITION: row(p, original),
                NORMAL: normal.map_or([0.; 3], |data| {
                    Vec3::from(row(data, original))
                        .normalize_or_zero()
                        .to_array()
                }),
                TEXCOORD_0: uvs[0].map_or([0.; 2], |uv| row(uv, original)),
                TEXCOORD_1: uvs[1].map_or([0.; 2], |uv| row(uv, original)),
                COLOR_0: [1.; 4],
                TANGENT: tangent.map_or([0.; 4], |data| row(data, original)),
                pad: [0.; 2],
            }
        })?
        .retain(&mut retained);
    if flat {
        for tri in packed.chunks_exact_mut(3) {
            let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(tri[i].POSITION));
            let normal = (b - a).cross(c - a).normalize_or_zero().to_array();
            for vertex in tri {
                vertex.NORMAL = normal;
                vertex.pad[0] = 1.;
            }
        }
    }
    let ids = reserve
        .fill(ids, |i| index(i) as u64)?
        .retain(&mut retained);
    let indices = reserve
        .fill(indices, |i| if flat { i as u32 } else { index(i) as u32 })?
        .retain(&mut retained);
    let mut groups = source
        .face_vertex_counts
        .iter()
        .flatten()
        .enumerate()
        .flat_map(|(face, size)| std::iter::repeat_n(face as u32, (*size - 2) as usize));
    let primitive_ids = reserve
        .fill(primitives, |i| groups.next().unwrap_or(i as u32))?
        .retain(&mut retained);
    let mut attributes = reserve
        .fill(headers, |_| (String::new(), Vec::new()))?
        .retain(&mut retained);
    for ((dst, (key, data, _)), entry) in attributes.iter_mut().zip(columns()).zip(streams) {
        let values = reserve
            .fill(entry, |i| {
                let start = point(i) * data.width;
                AttributeData::decode_point_row(&data.words[start..][..data.width])
            })?
            .retain(&mut retained);
        if key == "COLOR_0" {
            for (v, value) in packed.iter_mut().zip(&values) {
                v.COLOR_0 = *value;
            }
        }
        let bytes = room.array("geometry attribute name", key.len(), |i| key.as_bytes()[i])?;
        *dst = (String::from_utf8(bytes.retain(&mut retained))?, values);
    }
    let bounds = (0..vertices).fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), i| {
            let p = Vec3::from(row::<3>(p, i));
            (lo.min(p), hi.max(p))
        },
    );
    Ok((
        crate::geometry::Geometry {
            vertices: packed,
            indices,
            primitive_ids,
            vertex_ids: ids,
            attributes: Named::from_unique_entries(attributes),
            uv_sets: u8::from(uvs[0].is_some()) | (u8::from(uvs[1].is_some()) << 1),
            bounds,
            refinement: None,
            point_centers: Vec::new(),
            point_widths: Vec::new(),
            point_normals: Vec::new(),
            shared_point_shape: false,
            adaptive_point_lod: false,
        },
        retained,
    ))
}
