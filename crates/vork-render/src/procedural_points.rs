//! One bounded ray primitive per row. Static point clouds share their BLAS across frames.
//! Computed clouds get a frame-local BLAS after their producer publishes the shutter pose.
use crate::*;
use std::sync::Arc;

#[cfg(test)]
thread_local! { pub(crate) static TEST_CHUNK: std::cell::Cell<u32> = const {std::cell::Cell::new(u32::MAX)}; }

/// What one procedural row intersects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Primitive { Gaussian, Sphere, Disc }
impl Primitive {
    /// Spheres and discs: one analytic surface per authored row.
    pub(crate) fn analytic(self) -> bool { self != Self::Gaussian }
    pub(crate) fn hit_kind(self) -> u32 {
        use vork_slang::registry as reg;
        match self { Self::Gaussian => reg::HIT_KIND_GAUSSIAN, Self::Sphere => reg::HIT_KIND_SPHERE, Self::Disc => reg::HIT_KIND_DISC }
    }
}

#[derive(Clone)]
pub(crate) struct Geometry {
    pub blas: Option<wgpu::Blas>,
    pub primitive: Primitive,
    pub stride: u32,
    pub capture_count: u32,
    pub attribute_offsets: wgpu::Buffer,
}

pub(crate) fn upload_chunk(
    import: &mut import::GeometryUpload<'_>,
    primitive: Primitive,
    first: u32,
    count: u32,
    total: u32,
    stride: u32,
    offsets: &wgpu::Buffer,
    points: &[f32],
    aabbs: &[f32],
    lo: Vec3,
    hi: Vec3,
) -> Result<()> {
    let r = import.r;
    let d = &r.device;
    let vertices = init(
        d,
        "point attributes",
        bytemuck::cast_slice(points),
        wgpu::BufferUsages::STORAGE,
    );
    let blas = if import.stream_layout && primitive.analytic() {
        None
    } else {
        let bounds = init(
            d,
            "point bounds",
            bytemuck::cast_slice(aabbs),
            wgpu::BufferUsages::BLAS_INPUT,
        );
        Some(crate::rt::build_aabb_blas(
            r,
            "procedural points",
            &bounds,
            count,
        )?)
    };
    *import.min = import.min.min(lo);
    *import.max = import.max.max(hi);
    import.draws.push(install::Draw {
        curves: None, curve_attribute_stride: 0,
        procedural_points: Some(Arc::new(Geometry {
            blas,
            primitive,
            stride,
            capture_count: total,
            attribute_offsets: offsets.clone(),
        })),
        pulled_points: false,
        adaptive_point_lod: false,
        point_placement: None,
        implicit: None,
        sort_order: 0,
        vertices: vertices.clone(),
        attributes: vertices,
        layout: geometry::VertexLayout {
            points: false,
            deform: false,
            tangent: false,
            uv: [constants::VERTEX_DEFAULT_UV; 2],
            color: false,
            custom: import.attribute_names.len() as u8,
            stored_custom: import.attribute_names.len() as u8,
        },
        // Sphere and disc hits generate TEXCOORD_0 (point_sphere_uv, point_disc_uv).
        uv_sets: u8::from(primitive.analytic()),
        exit_geometry: None,
        exit_bvh: None,
        indices: import.placeholder.clone(),
        refit_indices: None,
        geometry_page: None,
        triangle_source: None,
        vertex_offset: 0,
        index_offset: 0,
        count: 0,
        vertex_count: count,
        ray_nonopaque: false,
        ray_corners: None,
        material: import.default,
        material_slot: Some(0),
        object: import.object,
        instances: import.object..import.object + 1,
        sort_stride: 1,
        local: Mat4::IDENTITY,
        gltf_node: (0, String::new()),
        gltf_path: Default::default(),
        primitive_start: first,
        center: (lo + hi) * 0.5,
        bounds: (lo, hi),
        generated_bounds: (lo, hi),
        computed: false,
        deform: None,
        displacement: None,
        final_stage: None,
        displacement_leader: None,
    });
    Ok(())
}

pub(crate) fn upload_points(
    import: &mut import::GeometryUpload<'_>,
    scene: &Scene,
    name: &str,
    buffers: &buffers::SceneBuffers,
    retain_displacement_source: bool,
) -> Result<()> {
    let source = &scene.geometry[name];
    let positions = &buffers.data[&source.attributes["POSITION"]];
    let widths = &buffers.data[source.widths.as_ref().context("points require widths")?];
    let total = u32::try_from(positions.count())?;
    ensure!(
        widths.count() == positions.count(),
        "point width count must match POSITION"
    );
    for (name, buffer) in &source.attributes {
        ensure!(
            buffers.data[buffer].count() == positions.count(),
            "point attribute {name} count must match POSITION"
        );
    }
    // A disc row keeps its unit normal in the words a sphere leaves zero.
    let normals = crate::points::disc_normals(scene, name, source, buffers)?;
    let primitive = if normals.is_empty() { Primitive::Sphere } else { Primitive::Disc };
    let color = source
        .attributes
        .get("COLOR_0")
        .map(|name| &buffers.data[name]);
    // Computed geometry gathers into the shared, fixed-width attribute layout.
    // Authored rows can use the hit reader's offset table to store only their data.
    let mut stride = 11u32;
    let columns: Vec<_> = import
        .attribute_names
        .iter()
        .map(|name| {
            let column = source
                .attributes
                .get(name)
                .map(|buffer| &buffers.data[buffer]);
            let width = column.and_then(|data| crate::attributes::arity(data.element_type).ok());
            let offset = width.map_or(u32::MAX, |width| stride | (width << 24));
            let stored = if import.stream_layout { 4 } else { width.unwrap_or(0) };
            stride += stored;
            (column, stored as usize, offset)
        })
        .collect();
    let offsets: Vec<_> = columns.iter().map(|&(_, _, offset)| offset).collect();
    let d = &import.r.device;
    let offsets = init(
        d,
        "sphere attribute offsets",
        bytemuck::cast_slice(if offsets.is_empty() {
            &[u32::MAX]
        } else {
            &offsets
        }),
        wgpu::BufferUsages::STORAGE,
    );
    let limits = d.limits();
    // Evaluated rows retain two ten-word endpoint records per primitive.
    let binding_bytes=if import.stream_layout {(stride*8).max(80)} else {stride*4};
    let binding_limit = vork_limits::storage_binding_bytes(
        limits.max_buffer_size,
        limits.max_storage_buffer_binding_size,
    );
    let displacement_capacity = if retain_displacement_source {
        crate::displacement::analytic_point_capacity(binding_limit, import.attribute_names.len())
    } else {
        u64::MAX
    };
    let chunk = (binding_limit / u64::from(binding_bytes))
        .min(displacement_capacity)
        .min(u64::from(limits.max_blas_primitive_count))
        .min(limits.max_buffer_size / 24) as u32;
    #[cfg(test)]
    let chunk=chunk.min(TEST_CHUNK.get());
    ensure!(chunk > 0, "point sphere exceeds device storage limit");
    let start = import.draws.len();
    for first in (0..total).step_by(chunk as usize) {
        let count = chunk.min(total - first);
        let mut points = Vec::with_capacity(count as usize * stride as usize);
        let mut aabbs = Vec::with_capacity(count as usize * 6);
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for row in first as usize..(first + count) as usize {
            let center = Vec3::from_array(std::array::from_fn(|i| {
                f32::from_bits(positions.words[3 * row + i])
            }));
            let radius = f32::from_bits(widths.words[row]) * 0.5;
            let normal = normals.get(row).map_or(Vec3::ZERO, |&n| Vec3::from(n));
            let extent = if primitive == Primitive::Disc {
                crate::points::disc_bound_extent(center, radius, normal)
            } else { Vec3::splat(radius) };
            let lower = center - extent;
            let upper = center + extent;
            ensure!(
                radius >= 0. && lower.is_finite() && upper.is_finite(),
                "invalid point {} at row {row}", if primitive == Primitive::Disc { "disc" } else { "sphere" }
            );
            lo = lo.min(lower);
            hi = hi.max(upper);
            if !import.stream_layout {
                aabbs.extend(lower.to_array());
                aabbs.extend(upper.to_array());
            }
            points.extend(center.to_array());
            points.push(radius);
            points.extend(normal.to_array());
            points.extend(color.and_then(|c| c.point_value(row)).unwrap_or([1.; 4]));
            for &(column, stored, _) in &columns {
                let value = column.and_then(|column| column.point_value(row)).unwrap_or([0.; 4]);
                points.extend_from_slice(&value[..stored]);
            }
        }
        upload_chunk(
            import, primitive, first, count, total, stride, &offsets, &points, &aabbs, lo, hi,
        )?;
        let draw = import.draws.last_mut().unwrap();
        if retain_displacement_source {
            // Displacement evaluates once at each center. One source vertex names a
            // point row here. No triangle connectivity is installed or manufactured.
            let records = points.chunks_exact(stride as usize);
            let mut source = geometry::Geometry::new(
                records
                    .clone()
                    .map(|row| Vertex {
                        POSITION: [row[0], row[1], row[2]],
                        COLOR_0: [row[7], row[8], row[9], row[10]],
                        ..Vertex::zeroed()
                    })
                    .collect(),
                Vec::new(),
                1,
            );
            source.bounds = (lo, hi);
            source.point_centers = source.vertices.iter().map(|v| v.POSITION).collect();
            source.point_widths = records.clone().map(|row| row[3] * 2.).collect();
            if primitive == Primitive::Disc {
                source.point_normals = records.clone().map(|row| [row[4], row[5], row[6]]).collect();
            }
            for (name, &(column, _, _)) in import.attribute_names.iter().zip(&columns) {
                if let Some(column) = column {
                    source.attributes.insert(name.clone(), (first..first + count)
                        .map(|row| column.point_value(row as usize).unwrap_or([0.; 4]))
                        .collect());
                }
            }
            draw.exit_geometry = Some(Arc::new(source));
        }
        draw.layout.deform = import.evaluated_layout;
        draw.layout.uv = [0, 1];
        draw.layout.color = true;
    }
    for draw in &mut import.draws[start..] {
        draw.generated_bounds = (*import.min, *import.max);
    }
    Ok(())
}
