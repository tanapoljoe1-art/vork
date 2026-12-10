//! Install-time point spheres and discs; the resulting mesh follows the ordinary retained path.
use vork_limits::MIN_RADIAL_SIDES;
use super::*;
use vork_scene::v2::PointShape;

pub(crate) fn triangles_per_point(sides: usize, shape: PointShape) -> Result<u64> {
    if shape == PointShape::Disc {
        return Ok(sides.saturating_sub(2) as u64);
    }
    (sides as u64).checked_mul(2)
        .and_then(|n| n.checked_mul(sides.div_ceil(2).saturating_sub(1) as u64))
        .context("point triangle count overflow")
}

/// The disc's right-handed in-plane basis (u, v) for a unit normal. The host
/// mirror of point_disc.slang's point_disc_frame: keep the two identical.
pub(crate) fn disc_frame(n: Vec3) -> (Vec3, Vec3) {
    let s = if n.z >= 0. { 1. } else { -1. };
    let a = -1. / (s + n.z);
    let b = n.x * n.y * a;
    (Vec3::new(1. + s * n.x * n.x * a, s * b, -s * n.x), Vec3::new(b, s + n.y * n.y * a, -n.y))
}

/// Relative outward pad on a disc's bound, so f32 rounding of centre ± extent never
/// shrinks the box inside the sheet. shaders/displacement.slangh uses the same value.
pub(crate) const DISC_BOUND_PAD: f32 = 1. / 1_048_576.;

/// A disc's half-extent per axis: r times the length of the other two normal
/// components, r·sqrt(1 - n_i²) computed without the cancellation that zeroes a
/// near-axis normal's thin extent, then padded outward. Mirrored for evaluated
/// discs in shaders/displacement.slangh.
pub(crate) fn disc_bound_extent(center: Vec3, radius: f32, n: Vec3) -> Vec3 {
    let across = Vec3::new(n.y.hypot(n.z), n.x.hypot(n.z), n.x.hypot(n.y));
    radius * across + (center.abs() + radius) * DISC_BOUND_PAD
}

/// Disc placement: local (x, y, z) maps to x·u + y·v + z·normal, scaled by the radius.
pub(crate) fn disc_placement(center: Vec3, radius: f32, normal: Vec3) -> Mat4 {
    let (u, v) = disc_frame(normal);
    Mat4::from_cols((u * radius).extend(0.), (v * radius).extend(0.), (normal * radius).extend(0.), center.extend(1.))
}

/// One unit normal per disc row. A missing, non-finite or zero normal names its row.
pub(crate) fn disc_normals(scene: &Scene, name: &str, source: &vork_scene::v2::Geometry, buffers: &crate::buffers::SceneBuffers) -> Result<Vec<[f32; 3]>> {
    use vork_scene::v2::{BufferType, diagnostics::buffer_reference};
    if source.point_shape() != PointShape::Disc { return Ok(Vec::new()); }
    let normal_name = source.attributes.get("NORMAL")
        .with_context(|| format!("geometry {name:?}: point_shape disc requires attributes.NORMAL"))?;
    let data = &buffers.data[normal_name];
    let reference = || format!("geometry {name:?}, NORMAL {}", buffer_reference(normal_name, &scene.buffers[normal_name]));
    ensure!(data.element_type == BufferType::Vec3, "{}: point_shape disc requires vec3 normals", reference());
    data.floats::<3>()?.into_iter().enumerate().map(|(row, value)| {
        let normal = finite_unit(Vec3::from_array(value)).with_context(|| format!(
            "{}: row {row} is {value:?}; each disc needs one finite nonzero normal facing its front", reference()))?;
        Ok(normal.to_array())
    }).collect()
}

/// A finite nonzero vector's direction, or None for a zero or non-finite one.
/// Divides by the largest component before taking the length, so no finite
/// vector over- or underflows on the way (the squared length of [1e20, 0, 0]
/// is infinite in f32, that of [1e-30, 0, 0] is zero). stream.slang's
/// finite_unit_normal is the shader's form of the same rule.
pub(crate) fn finite_unit(v: Vec3) -> Option<Vec3> {
    let scale = v.abs().max_element();
    (v.is_finite() && scale > 0.).then(|| (v / scale).normalize())
}

/// One unit disc in local XY facing +Z: a convex polygon inscribed in the
/// circle, wound counter-clockwise from the front, with the disc's UVs.
pub(crate) fn disc_shape(sides: usize) -> Result<crate::geometry::Geometry> {
    ensure!(sides >= MIN_RADIAL_SIDES,
        "point disc requires at least {MIN_RADIAL_SIDES} sides (got {sides})");
    let vertices = (0..sides).map(|corner| {
        let angle = std::f32::consts::TAU * corner as f32 / sides as f32;
        let (y, x) = angle.sin_cos();
        Vertex {
            POSITION: [x, y, 0.], NORMAL: [0., 0., 1.], TEXCOORD_0: [0.5 + 0.5 * x, 0.5 - 0.5 * y],
            TEXCOORD_1: [0.; 2], pad: [0.; 2], COLOR_0: [1.; 4], TANGENT: [0.; 4],
        }
    }).collect();
    let indices = (1..sides as u32 - 1).flat_map(|corner| [0, corner, corner + 1]).collect();
    Ok(crate::geometry::Geometry::new(vertices, indices, 1))
}

/// The compact-row template: each shape vertex's unit offset and UV. Sphere
/// templates read the first expanded sphere; disc templates use the unit disc,
/// which every row turns into its own frame.
pub(crate) fn template(mesh: &crate::geometry::Geometry, vertices: usize) -> Result<Vec<([f32; 3], [f32; 2])>> {
    // Path rows keep one source vertex per point and no raster shape.
    if mesh.point_normals.is_empty() || vertices == 1 {
        return Ok(mesh.vertices[..vertices].iter().map(|v| (v.NORMAL, v.TEXCOORD_0)).collect());
    }
    let shape = disc_shape(vertices)?;
    Ok(shape.vertices.iter().map(|v| (v.POSITION, v.TEXCOORD_0)).collect())
}

pub(crate) fn vertices_per_point(sides: usize, shape: PointShape) -> Result<usize> {
    if shape == PointShape::Disc {
        return Ok(sides);
    }
    sides.checked_add(1)
        .and_then(|n| n.checked_mul(sides.div_ceil(2) + 1))
        .context("point tessellation overflow")
}

/// The generated channels and retained columns define the expanded upload
/// before any vertices are decoded. The uploader packs this exact layout.
pub(crate) struct ExpandedUpload {
    pub(crate) layout: crate::geometry::VertexLayout,
    count: usize,
    sides: usize,
    shape: PointShape,
    columns: usize,
}

impl ExpandedUpload {
    pub(crate) fn new<'a>(
        count: usize,
        sides: usize,
        shape: PointShape,
        evaluated: bool,
        names: &[String],
        columns: impl Iterator<Item = (&'a str, &'a crate::buffers::AttributeData, usize)> + Clone,
    ) -> Self {
        let color = !evaluated && columns.clone().any(|(name, data, _)| {
            name == "COLOR_0" && (0..data.count()).any(|row| data.point_value(row) != Some([1.; 4]))
        });
        let mut layout = crate::geometry::VertexLayout {
            points: evaluated,
            deform: evaluated,
            tangent: evaluated,
            uv: [0, constants::VERTEX_DEFAULT_UV],
            color,
            custom: 0,
            stored_custom: 0,
        };
        layout = layout.with_geometry_attributes(evaluated, evaluated, names, |slot| {
            columns.clone().any(|(name, ..)| name == slot)
        });
        Self { layout, count, sides, shape, columns: columns.count() }
    }

    pub(crate) fn memory(&self, node: &str, limits: &wgpu::Limits) -> Result<ExpandedMemory> {
        let Self { layout, count, sides, shape, columns } = *self;
        let shape_vertices = vertices_per_point(sides, shape)?;
        let shape_indices = triangles_per_point(sides, shape)?.checked_mul(3).context("point index count overflow")?;
        let vertices = count.checked_mul(shape_vertices).context("point vertex count overflow")?;
        u32::try_from(vertices).context("points exceed u32 vertex indices")?;
        let indices = (count as u64).checked_mul(shape_indices).context("point index count overflow")?;
        let indices = u32::try_from(indices).context("points exceed u32 index count")? as usize;
        let streams = layout.stream_bytes(vertices, indices)?;
        crate::import::admit_geometry_streams(limits, node, streams)?;
        let row_bytes = size_of::<[f32; 3]>() + size_of::<f32>()
            + usize::from(shape == PointShape::Disc) * size_of::<[f32; 3]>();
        let point_rows = count as u64 * row_bytes as u64;
        let mesh = decoded_mesh_bytes(vertices as u64, indices as u64);
        let cache_payload = cache_payload_bytes(vertices as u64, indices as u64);
        let decoded = point_rows + mesh + vertices as u64 * columns as u64 * size_of::<[f32; 4]>() as u64;
        let decode_peak = decoded.max(point_rows + mesh + cache_payload.max(
            decoded_mesh_bytes(shape_vertices as u64, shape_indices),
        ));
        let device = streams.iter().sum();
        let upload_resident = if layout.deform { decoded } else { device };
        let upload_peak = if layout.deform { upload_resident + streams[0] + streams[1] } else { device };
        Ok(ExpandedMemory { layout, decoded, decode_peak, upload_peak, upload_resident, device })
    }
}

pub(crate) struct ExpandedMemory {
    pub(crate) layout: crate::geometry::VertexLayout,
    pub(crate) decoded: u64,
    pub(crate) decode_peak: u64,
    pub(crate) upload_peak: u64,
    pub(crate) upload_resident: u64,
    pub(crate) device: u64,
}

/// Host peaks and immediate device allocations for expanded points.
/// Packed static streams are admitted together by the page uploader.
#[derive(Default)]
pub(crate) struct ExpandedBudget {
    host: u64,
    device: u64,
    #[cfg(test)]
    host_cap: Option<u64>,
}

impl ExpandedBudget {
    #[cfg(test)]
    pub(crate) fn with_host_cap(host_cap: Option<u64>) -> Self {
        Self { host: 0, device: 0, host_cap }
    }
    pub(crate) fn check_remaining(
        &self,
        node: &str,
        memory: &ExpandedMemory,
        needs_decode: bool,
        needs_upload: bool,
        host: Option<u64>,
        device: impl FnOnce() -> Option<u64>,
        capacity: u64,
    ) -> Result<()> {
        if !needs_decode && !needs_upload {
            return Ok(());
        }
        self.admit_device(node, memory, device, capacity)?;
        let mut available = self.host_room(host);
        if needs_decode {
            Self::admit_host(node, memory.decode_peak, available)?;
            available = available.saturating_sub(memory.decoded);
        }
        if needs_upload {
            Self::admit_host(node, memory.upload_peak, available)?;
        }
        Ok(())
    }

    pub(crate) fn admit_decode(
        &mut self, node: &str, memory: &ExpandedMemory, host: Option<u64>,
    ) -> Result<()> {
        let available = self.host_room(host);
        Self::admit_host(node, memory.decode_peak, available)?;
        self.host += memory.decoded;
        Ok(())
    }

    pub(crate) fn admit_device(
        &self, node: &str, memory: &ExpandedMemory, device: impl FnOnce() -> Option<u64>, capacity: u64,
    ) -> Result<()> {
        if !memory.layout.deform {
            return Ok(());
        }
        let available = device().unwrap_or_else(|| self.device_room(capacity));
        ensure!(memory.device <= available, crate::gpu_memory::device_limit(
            format_args!("node {node:?}, expanded point geometry"),
            format_args!("{} bytes", memory.device),
            format_args!("{available} bytes of device memory available"),
            "reduce the point count or rendered resolution"));
        Ok(())
    }

    pub(crate) fn admit_upload(
        &mut self, node: &str, memory: &ExpandedMemory, host: Option<u64>,
        device: impl FnOnce() -> Option<u64>, capacity: u64,
    ) -> Result<()> {
        self.admit_device(node, memory, device, capacity)?;
        let available = self.host_room(host);
        Self::admit_host(node, memory.upload_peak, available)?;
        self.host += memory.upload_resident;
        if memory.layout.deform {
            self.device += memory.device;
        }
        Ok(())
    }

    pub(crate) fn device_room(&self, capacity: u64) -> u64 {
        // This is a bound on total stream bytes. Block-growth headroom alone
        // excludes reusable space inside blocks the allocator already owns.
        let capacity = capacity.min(wgpu::hal::worker_memory::limit().unwrap_or(u64::MAX));
        capacity.saturating_sub(self.device)
    }

    fn host_room(&self, host: Option<u64>) -> u64 {
        #[cfg(test)]
        if let Some(cap) = self.host_cap {
            return cap.saturating_sub(self.host);
        }
        host.unwrap_or_else(|| crate::subdivision::UNMEASURED_HOST_BUDGET.saturating_sub(self.host))
    }

    fn admit_host(node: &str, bytes: u64, available: u64) -> Result<()> {
        ensure!(bytes <= available,
            "node {node:?}, expanded point geometry needs {bytes} bytes of host memory; {available} bytes available; reduce the point count or rendered resolution");
        Ok(())
    }
}

fn decoded_mesh_bytes(vertices: u64, indices: u64) -> u64 {
    vertices * size_of::<Vertex>() as u64 + (indices + indices / 3) * size_of::<u32>() as u64
}

fn cache_payload_bytes(vertices: u64, indices: u64) -> u64 {
    size_of::<[u64; 2]>() as u64 + vertices * size_of::<CachedVertex>() as u64 + indices * size_of::<u32>() as u64
}

// Persist only generated channels. Constant colour/tangent/padding are reconstructed.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
#[allow(non_snake_case)]
struct CachedVertex {
    POSITION: [f32; 3],
    NORMAL: [f32; 3],
    TEXCOORD_0: [f32; 2],
}

/// Expanded point meshes: spheres, or discs when `normals` holds one unit normal per point.
pub(crate) fn cached_points(
    positions: &[[f32; 3]],
    widths: &[f32],
    normals: &[[f32; 3]],
    sides: usize,
    cache: Option<&crate::disk_cache::Store>,
) -> Result<crate::geometry::Geometry> {
    let mut hash = blake3::Hasher::new();
    hash.update(bytemuck::cast_slice(positions));
    hash.update(bytemuck::cast_slice(widths));
    hash.update(&(positions.len() as u64).to_le_bytes());
    hash.update(&(widths.len() as u64).to_le_bytes());
    hash.update(&(sides as u64).to_le_bytes());
    hash.update(&(sides.div_ceil(2) as u64).to_le_bytes());
    hash.update(bytemuck::cast_slice(normals));
    let (shape, kind) = if normals.is_empty() {
        (PointShape::Sphere, "point-spheres")
    } else {
        (PointShape::Disc, "point-discs")
    };
    let path = cache.map(|c| c.path(kind, 1, hash.finalize()));
    let vertices = positions.len().checked_mul(vertices_per_point(sides, shape)?)
        .context("point vertex count overflow")? as u64;
    let indices = (positions.len() as u64).checked_mul(triangles_per_point(sides, shape)?)
        .and_then(|n| n.checked_mul(3)).context("point index count overflow")?;
    let payload_bytes = cache_payload_bytes(vertices, indices);
    if let Some(payload) = path.as_ref().and_then(|p| {
        crate::disk_cache::read_bounded(p, payload_bytes + blake3::OUT_LEN as u64)
    }) {
        if payload.get(..16) == Some(bytemuck::bytes_of(&[vertices, indices]))
            && let Some(mesh) = decode(&payload)
        {
            return Ok(mesh);
        }
    }
    let mesh = if normals.is_empty() { spheres(positions, widths, sides)? } else { discs(positions, widths, normals, sides)? };
    if let Some(path) = path {
        let header = [mesh.vertices.len() as u64, mesh.indices.len() as u64];
        let vertices: Vec<_> = mesh
            .vertices
            .iter()
            .map(|v| CachedVertex {
                POSITION: v.POSITION,
                NORMAL: v.NORMAL,
                TEXCOORD_0: v.TEXCOORD_0,
            })
            .collect();
        let _ = crate::disk_cache::write_parts(
            &path,
            &[
                bytemuck::cast_slice(&header),
                bytemuck::cast_slice(&vertices),
                bytemuck::cast_slice(&mesh.indices),
            ],
        );
    }
    Ok(mesh)
}

fn decode(payload: &[u8]) -> Option<crate::geometry::Geometry> {
    crate::geometry::decode_cached_mesh(payload, 1, |v: CachedVertex| Vertex {
        POSITION: v.POSITION,
        NORMAL: v.NORMAL,
        TEXCOORD_0: v.TEXCOORD_0,
        TEXCOORD_1: [0.; 2],
        pad: [0.; 2],
        COLOR_0: [1.; 4],
        TANGENT: [0.; 4],
    })
}

pub(crate) fn spheres(positions: &[[f32; 3]], widths: &[f32], sides: usize) -> Result<crate::geometry::Geometry> {
    ensure!(
        !positions.is_empty(),
        "points require at least one position"
    );
    ensure!(
        positions.len() == widths.len(),
        "expected {} widths to match POSITION, found {}", positions.len(), widths.len()
    );
    ensure!(
        positions.iter().flatten().all(|v| v.is_finite())
            && widths.iter().all(|w| w.is_finite() && *w >= 0.),
        "point positions must be finite and widths finite and nonnegative"
    );
    ensure!(sides >= MIN_RADIAL_SIDES,
        "point sphere requires at least {MIN_RADIAL_SIDES} radial sides (got {sides})");
    let count = positions
        .len()
        .checked_mul(vertices_per_point(sides, PointShape::Sphere)?)
        .context("point vertex count overflow")?;
    ensure!(
        count <= u32::MAX as usize,
        "points exceed u32 vertex indices"
    );
    let shape = shape(sides)?;
    let mut vertices = Vec::with_capacity(count);
    let index_count = positions.len().checked_mul(shape.indices.len())
        .context("point index count overflow")?;
    let mut indices = Vec::with_capacity(index_count);
    for (&position, &width) in positions.iter().zip(widths) {
        let base = vertices.len() as u32;
        for vertex in &shape.vertices {
            let mut vertex = *vertex;
            let p = Vec3::from(position) + Vec3::from(vertex.NORMAL) * (width * 0.5);
            ensure!(p.is_finite(), "point sphere positions overflow");
            vertex.POSITION = p.to_array();
            vertices.push(vertex);
        }
        indices.extend(shape.indices.iter().map(|index| base + index));
    }
    Ok(crate::geometry::Geometry::new(vertices, indices, 1))
}

pub(crate) fn discs(positions: &[[f32; 3]], widths: &[f32], normals: &[[f32; 3]], sides: usize) -> Result<crate::geometry::Geometry> {
    ensure!(!positions.is_empty(), "points require at least one position");
    ensure!(positions.len() == widths.len() && positions.len() == normals.len(),
        "expected {} widths and normals to match POSITION, found {} and {}", positions.len(), widths.len(), normals.len());
    ensure!(
        positions.iter().flatten().all(|v| v.is_finite())
            && widths.iter().all(|w| w.is_finite() && *w >= 0.),
        "point positions must be finite and widths finite and nonnegative"
    );
    let shape = disc_shape(sides)?;
    let count = positions.len().checked_mul(shape.vertices.len()).context("point vertex count overflow")?;
    ensure!(count <= u32::MAX as usize, "points exceed u32 vertex indices");
    let mut vertices = Vec::with_capacity(count);
    let mut indices = Vec::with_capacity(positions.len().checked_mul(shape.indices.len()).context("point index count overflow")?);
    for ((&position, &width), &normal) in positions.iter().zip(widths).zip(normals) {
        let base = vertices.len() as u32;
        let placement = disc_placement(Vec3::from(position), width * 0.5, Vec3::from(normal));
        for vertex in &shape.vertices {
            let mut vertex = *vertex;
            let p = placement.transform_point3(Vec3::from(vertex.POSITION));
            ensure!(p.is_finite(), "point disc positions overflow");
            vertex.POSITION = p.to_array();
            vertex.NORMAL = normal;
            vertices.push(vertex);
        }
        indices.extend(shape.indices.iter().map(|index| base + index));
    }
    Ok(crate::geometry::Geometry::new(vertices, indices, 1))
}

/// Six-level unit-sphere ladder for GPU per-point projected LOD.
/// Level 0 (4 sides, 8 triangles) covers sub-pixel and offscreen particles;
/// higher levels keep sphere chord error within 1/8 pixel up to screen-filling spheres.
pub(crate) const ADAPTIVE_LOD_COUNT: usize = 6;
pub(crate) const ADAPTIVE_LOD_SIDES: [usize; ADAPTIVE_LOD_COUNT] = [4, 8, 16, 32, 64, 128];
/// Shared RT BLAS level (8 radial sides, 48 triangles) for adaptive pulled spheres.
pub(crate) const ADAPTIVE_RT_LOD: usize = 1;
pub(crate) const ADAPTIVE_RT_TRIANGLES: u32 = 48;
pub(crate) const ADAPTIVE_LOD_HEADER_WORDS: usize = 32;

pub(crate) struct AdaptiveTemplate {
    pub(crate) vertices: Vec<Vertex>,
    pub(crate) indices: Vec<u32>,
    pub(crate) lod_tris: [u32; ADAPTIVE_LOD_COUNT],
    pub(crate) lod_idx_start: [u32; ADAPTIVE_LOD_COUNT],
    pub(crate) lod_vtx_start: [u32; ADAPTIVE_LOD_COUNT],
    pub(crate) rt_vtx_start: usize,
    pub(crate) rt_vtx_count: usize,
    pub(crate) rt_idx_start: usize,
    pub(crate) rt_idx_count: usize,
}

pub(crate) fn adaptive_template() -> &'static AdaptiveTemplate {
    static TEMPLATE: std::sync::OnceLock<AdaptiveTemplate> = std::sync::OnceLock::new();
    TEMPLATE.get_or_init(|| {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut lod_tris = [0u32; ADAPTIVE_LOD_COUNT];
        let mut lod_idx_start = [0u32; ADAPTIVE_LOD_COUNT];
        let mut lod_vtx_start = [0u32; ADAPTIVE_LOD_COUNT];
        let mut rt_vtx_start = 0;
        let mut rt_vtx_count = 0;
        let mut rt_idx_start = 0;
        let mut rt_idx_count = 0;
        for (lod, &sides) in ADAPTIVE_LOD_SIDES.iter().enumerate() {
            let mesh = sphere_shape(sides).expect("fixed adaptive sphere LOD");
            lod_vtx_start[lod] = vertices.len() as u32;
            lod_idx_start[lod] = indices.len() as u32;
            lod_tris[lod] = (mesh.indices.len() / 3) as u32;
            if lod == ADAPTIVE_RT_LOD {
                rt_vtx_start = vertices.len();
                rt_vtx_count = mesh.vertices.len();
                rt_idx_start = indices.len();
                rt_idx_count = mesh.indices.len();
            }
            vertices.extend_from_slice(&mesh.vertices);
            indices.extend_from_slice(&mesh.indices);
        }
        debug_assert_eq!(lod_tris[ADAPTIVE_RT_LOD], ADAPTIVE_RT_TRIANGLES);
        AdaptiveTemplate {
            vertices,
            indices,
            lod_tris,
            lod_idx_start,
            lod_vtx_start,
            rt_vtx_start,
            rt_vtx_count,
            rt_idx_start,
            rt_idx_count,
        }
    })
}

/// Adaptive multi-LOD shared sphere geometry for computed and take-played point clouds.
pub(crate) fn adaptive_point_shape(
    source: &vork_scene::v2::Geometry,
    buffers: &crate::buffers::SceneBuffers,
) -> Result<crate::geometry::Geometry> {
    let centers = buffers.data[&source.attributes["POSITION"]].floats::<3>()?;
    let widths = buffers.data[source.widths.as_ref().context("points require widths")?]
        .floats::<1>()?
        .into_iter()
        .map(|[width]| width)
        .collect::<Vec<_>>();
    ensure!(!centers.is_empty() && centers.len() == widths.len(), "point widths must match POSITION");
    ensure!(
        centers.iter().flatten().all(|value| value.is_finite())
            && widths.iter().all(|width| width.is_finite() && *width >= 0.),
        "point positions must be finite and widths finite and nonnegative"
    );
    let template = adaptive_template();
    let mut shape = crate::geometry::Geometry::new(
        template.vertices.clone(),
        template.indices.clone(),
        1,
    );
    shape.bounds = centers.iter().zip(&widths).fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), (&center, &width)| {
            let center = Vec3::from_array(center);
            (lo.min(center - width * 0.5), hi.max(center + width * 0.5))
        },
    );
    shape.point_centers = centers;
    shape.point_widths = widths;
    shape.shared_point_shape = true;
    shape.adaptive_point_lod = true;
    Ok(shape)
}

/// One immutable unit-radius sphere. Point placement never changes this topology,
/// including seam vertices, pole handling and primitive order.
pub(crate) fn shape(sides: usize) -> Result<crate::geometry::Geometry> {
    ensure!(sides >= MIN_RADIAL_SIDES,
        "point sphere requires at least {MIN_RADIAL_SIDES} radial sides (got {sides})");
    sphere_shape(sides)
}

fn sphere_shape(sides: usize) -> Result<crate::geometry::Geometry> {
    ensure!(sides >= 4, "point sphere requires at least 4 radial sides (got {sides})");
    let count = vertices_per_point(sides, PointShape::Sphere)?;
    ensure!(count <= u32::MAX as usize, "point shape exceeds u32 vertex indices");
    let mut vertices = Vec::with_capacity(count);
    let mut indices = Vec::with_capacity(usize::try_from(triangles_per_point(sides, PointShape::Sphere)?.checked_mul(3)
        .context("point index count overflow")?)?);
    let longitude = sides;
    let latitude = sides.div_ceil(2);
    for y in 0..=latitude {
        let theta = std::f32::consts::PI * y as f32 / latitude as f32;
        for x in 0..=longitude {
            let phi = std::f32::consts::TAU * (x % longitude) as f32 / longitude as f32;
            let normal = if y == 0 {
                Vec3::Y
            } else if y == latitude {
                -Vec3::Y
            } else {
                Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin())
            };
            vertices.push(Vertex {
                POSITION: normal.to_array(), NORMAL: normal.to_array(),
                TEXCOORD_0: [x as f32 / longitude as f32, y as f32 / latitude as f32],
                TEXCOORD_1: [0.; 2], pad: [0.; 2], COLOR_0: [1.; 4], TANGENT: [0.; 4],
            });
        }
    }
    for y in 0..latitude {
        for x in 0..longitude {
            let a = (y * (longitude + 1) + x) as u32;
            let b = a + 1;
            let c = a + (longitude + 1) as u32;
            let d = c + 1;
            if y > 0 { indices.extend_from_slice(&[a, b, c]); }
            if y + 1 < latitude { indices.extend_from_slice(&[b, d, c]); }
        }
    }
    Ok(crate::geometry::Geometry::new(vertices, indices, 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disc_normals_keep_their_direction_at_every_finite_magnitude() {
        let tiny = f32::from_bits(1); // the smallest subnormal
        let cases = [
            ([1e20, 0., 0.], Vec3::X),
            ([0., -1e-30, 0.], -Vec3::Y),
            ([0., 0., tiny], Vec3::Z),
            ([f32::MAX, -f32::MAX, 0.], Vec3::new(1., -1., 0.).normalize()),
            ([f32::MAX; 3], Vec3::ONE.normalize()),
            ([1e-30, 2e-30, -2e-30], Vec3::new(1., 2., -2.) / 3.),
            ([f32::from_bits(3000), 0., -f32::from_bits(4000)], Vec3::new(0.6, 0., -0.8)),
            ([2e19, -1e-30, 0.], Vec3::X),
            ([1., 2., -3.], Vec3::new(1., 2., -3.).normalize()),
        ];
        for (raw, want) in cases {
            let unit = finite_unit(Vec3::from(raw)).unwrap_or_else(|| panic!("{raw:?} is a valid disc normal"));
            assert!(unit.is_finite() && (unit.length() - 1.).abs() < 1e-6, "{raw:?} gave {unit:?}");
            assert!(unit.distance(want) < 1e-6, "{raw:?} gave {unit:?}, want {want:?}");
            let (u, v) = disc_frame(unit);
            assert!(u.cross(v).distance(unit) < 1e-5, "{raw:?}: frame of {unit:?}");
        }
        for raw in [[0.; 3], [-0., 0., -0.], [f32::NAN, 0., 1.], [f32::INFINITY, 0., 0.], [1., f32::NEG_INFINITY, 1.]] {
            assert!(finite_unit(Vec3::from(raw)).is_none(), "{raw:?} must be refused");
        }
    }

    #[test]
    fn disc_bounds_hold_near_axis_normals() {
        // Normalizing (1, 1e-4, 0) rounds x to exactly 1 while y stays 1e-4, so
        // r·sqrt(1 - n_x²) in f32 gave a zero-width box that rays inside the rim missed.
        let raws = [Vec3::new(1., 1e-4, 0.), Vec3::new(1e-4, 0., -1.), Vec3::new(0., -1., 3e-4),
            Vec3::new(1., 1e-4, -1e-4), Vec3::new(-2e-5, 1., 0.), Vec3::new(1., 2., -3.)];
        for raw in raws {
            let n = raw.normalize();
            for (center, radius) in [(Vec3::ZERO, 1.), (Vec3::new(3., -2., 0.5), 8e-4), (Vec3::new(-250., 40., 1e3), 0.3)] {
                let e = disc_bound_extent(center, radius, n);
                let (lo, hi) = ((center - e).as_dvec3(), (center + e).as_dvec3());
                // Every rim point of the exact disc lies inside the f32 box.
                let n64 = n.as_dvec3().normalize();
                let u = n64.any_orthonormal_vector();
                let v = n64.cross(u);
                for k in 0..256 {
                    let a = k as f64 * std::f64::consts::TAU / 256.;
                    let p = center.as_dvec3() + f64::from(radius) * (a.cos() * u + a.sin() * v);
                    assert!(p.cmpge(lo).all() && p.cmple(hi).all(), "{raw:?} at {center:?}: rim {p:?} outside {lo:?}..{hi:?}");
                }
            }
        }
        // The reviewer's ray: parallel to Y at x = 5e-5 hits a unit disc with normal
        // (1, 1e-4, 0) inside its rim, so it must cross the disc's box.
        let n = Vec3::new(1., 1e-4, 0.).normalize();
        let (origin, direction) = (Vec3::new(5e-5, -10., 0.), Vec3::Y);
        let speed = direction.dot(n);
        let t = (Vec3::ZERO - origin).dot(n) / speed;
        let offset = origin + t * direction;
        assert!(t > 0. && offset.length_squared() <= 1., "the ray hits the sheet inside its rim");
        let e = disc_bound_extent(Vec3::ZERO, 1., n);
        let (lo, hi) = (-e, e);
        let crosses = (0..3).all(|i| direction[i] != 0. || (lo[i] <= origin[i] && origin[i] <= hi[i]));
        assert!(crosses, "near-axis disc box {lo:?}..{hi:?} misses a ray that hits the disc");
    }

    #[test]
    fn disc_frame_is_right_handed_and_orthonormal_for_every_hemisphere() {
        let normals = [Vec3::Z, -Vec3::Z, Vec3::X, -Vec3::Y, Vec3::new(1., 2., -3.).normalize(),
            Vec3::new(1e-4, -2e-4, -1.).normalize(), Vec3::new(1., 0., -0.)];
        for n in normals {
            let (u, v) = disc_frame(n);
            for (a, b) in [(u, v), (u, n), (v, n)] {
                assert!(a.dot(b).abs() < 1e-5, "{n:?}: {a:?} {b:?}");
            }
            assert!((u.length() - 1.).abs() < 1e-5 && (v.length() - 1.).abs() < 1e-5, "{n:?}");
            assert!(u.cross(v).distance(n) < 1e-5, "{n:?} is not u x v");
        }
    }

    #[test]
    fn disc_shape_faces_its_normal_with_uvs_spanning_the_disc() -> Result<()> {
        let shape = disc_shape(12)?;
        assert_eq!(shape.indices.len() as u64, triangles_per_point(12, PointShape::Disc)? * 3);
        assert_eq!(shape.vertices.len(), vertices_per_point(12, PointShape::Disc)?);
        for triangle in shape.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(shape.vertices[triangle[i] as usize].POSITION));
            assert!((b - a).cross(c - a).z > 0., "front winding faces +Z");
        }
        for vertex in &shape.vertices {
            let [x, y, z] = vertex.POSITION;
            assert_eq!(z, 0.);
            assert!(((x * x + y * y).sqrt() - 1.).abs() < 1e-6, "corners lie on the circle");
            assert_eq!(vertex.TEXCOORD_0, [0.5 + 0.5 * x, 0.5 - 0.5 * y]);
        }
        Ok(())
    }

    #[test]
    fn expanded_discs_lie_in_their_plane_at_their_radius() -> Result<()> {
        let positions = [[1., 2., 3.], [-4., 0., 0.5]];
        let widths = [0.5, 0.];
        let normals = [Vec3::new(0., 1., 1.).normalize().to_array(), [0., 0., -1.]];
        let mesh = discs(&positions, &widths, &normals, 9)?;
        let shape = disc_shape(9)?;
        assert_eq!(mesh.vertices.len(), 2 * shape.vertices.len());
        assert_eq!(mesh.indices.len(), 2 * shape.indices.len());
        for (point, chunk) in mesh.vertices.chunks_exact(shape.vertices.len()).enumerate() {
            let center = Vec3::from(positions[point]);
            let normal = Vec3::from(normals[point]);
            let placement = disc_placement(center, widths[point] * 0.5, normal);
            for (vertex, local) in chunk.iter().zip(&shape.vertices) {
                let p = Vec3::from(vertex.POSITION);
                assert!((p - center).dot(normal).abs() < 1e-5);
                assert!(((p - center).length() - widths[point] * 0.5).abs() < 1e-5);
                assert!(p.distance(placement.transform_point3(Vec3::from(local.POSITION))) < 1e-6);
                assert_eq!(vertex.NORMAL, normals[point]);
                assert_eq!(vertex.TEXCOORD_0, local.TEXCOORD_0);
            }
        }
        // Each disc's corners wind counter-clockwise seen from its front.
        let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(mesh.vertices[mesh.indices[i] as usize].POSITION));
        assert!((b - a).cross(c - a).dot(Vec3::from(normals[0])) > 0.);
        let mut template_mesh = mesh.clone();
        template_mesh.point_normals = normals.to_vec();
        let template = template(&template_mesh, shape.vertices.len())?;
        assert!(template.iter().zip(&shape.vertices).all(|((offset, uv), v)| *offset == v.POSITION && *uv == v.TEXCOORD_0));
        Ok(())
    }

    #[test]
    fn expanded_point_spheres_check_bindings_and_install_memory() -> Result<()> {
        let layout = ExpandedUpload::new(1, 241, PointShape::Sphere, false, &[], std::iter::empty()).layout;
        let shape = shape(241)?;
        assert_eq!(layout, crate::geometry::VertexLayout::for_vertices(&shape.vertices, false));
        assert_eq!(shape.vertices.len(), vertices_per_point(241, PointShape::Sphere)?);
        let limits = |binding| wgpu::Limits {
            max_storage_buffer_binding_size: binding,
            max_buffer_size: 1 << 40,
            ..Default::default()
        };
        let admit = |count, binding, host, device, evaluated| {
            let memory = ExpandedUpload::new(count, 241, PointShape::Sphere, evaluated, &[], std::iter::empty())
                .memory("cloud", &limits(binding))?;
            let mut budget = ExpandedBudget::default();
            budget.admit_device("cloud", &memory, || Some(device), device)?;
            budget.admit_decode("cloud", &memory, Some(host))?;
            budget.admit_upload("cloud", &memory, Some(host - memory.decoded), || Some(device), device)
        };
        let plentiful = 1 << 40;
        let error = admit(9_000, 1 << 31, plentiful, plentiful, false).unwrap_err();
        assert!(format!("{error:#}").contains("geometry vertices"));
        let error = admit(9_000, 1 << 40, 24 << 30, plentiful, false).unwrap_err();
        assert!(error.to_string().contains("bytes of host memory"));
        let error = admit(1, 1 << 40, plentiful, 1 << 20, true).unwrap_err();
        assert!(error.to_string().contains("bytes of device memory available"));
        admit(1, 1 << 31, 1 << 30, 1 << 30, false)?;
        Ok(())
    }

    #[test]
    fn deformable_point_upload_admits_both_decoded_copies() -> Result<()> {
        let count = 16;
        let sides = 9;
        let names = ["density".to_owned(), "absent".to_owned()];
        let density = crate::buffers::AttributeData {
            element_type: vork_scene::v2::BufferType::F32,
            words: vec![0.5f32.to_bits(); count].into(),
            width: 1,
        };
        for shape in [PointShape::Sphere, PointShape::Disc] {
            let upload = ExpandedUpload::new(count, sides, shape, true, &names,
                std::iter::once(("density", &density, 1)));
            let centers = vec![[0.; 3]; count];
            let widths = vec![0.25; count];
            let normals = match shape {
                PointShape::Sphere => Vec::new(),
                PointShape::Disc => vec![[0., 0., 1.]; count],
            };
            let mut mesh = cached_points(&centers, &widths, &normals, sides, None)?;
            mesh.point_centers = centers;
            mesh.point_widths = widths;
            mesh.point_normals = normals;
            mesh.attributes.insert("density".to_owned(), vec![[0.5; 4]; mesh.vertices.len()]);

            let (vertices, attributes) = upload.layout.pack(&mesh.vertices, &names, &mesh.attributes);
            assert_eq!(
                upload.layout.stream_bytes(mesh.vertices.len(), mesh.indices.len())?,
                [vertices.len() as u64, attributes.len() as u64, size_of_val(mesh.indices.as_slice()) as u64],
            );
            let decoded_bytes = |mesh: &crate::geometry::Geometry| {
                size_of_val(mesh.vertices.as_slice()) + size_of_val(mesh.indices.as_slice())
                    + size_of_val(mesh.primitive_ids.as_slice()) + size_of_val(mesh.point_centers.as_slice())
                    + size_of_val(mesh.point_widths.as_slice()) + size_of_val(mesh.point_normals.as_slice())
                    + mesh.attributes.values().map(|column| size_of_val(column.as_slice())).sum::<usize>()
            };
            let clone = mesh.clone();
            let packed = vertices.len() + attributes.len();
            let old_budget = (decoded_bytes(&mesh) + packed + size_of_val(mesh.indices.as_slice())) as u64;
            let actual_peak = (decoded_bytes(&mesh) + decoded_bytes(&clone) + packed) as u64;
            let limits = wgpu::Limits::default();
            let memory = upload.memory("cloud", &limits)?;
            for host in [old_budget, actual_peak - 1] {
                let mut budget = ExpandedBudget::default();
                budget.admit_decode("cloud", &memory, Some(host))?;
                let error = budget.admit_upload(
                    "cloud", &memory, Some(host - decoded_bytes(&mesh) as u64), || None, u64::MAX,
                ).unwrap_err();
                assert!(error.to_string().contains("bytes of host memory"));
            }
            let mut budget = ExpandedBudget::default();
            budget.admit_decode("cloud", &memory, Some(actual_peak))?;
            budget.admit_upload(
                "cloud", &memory, Some(actual_peak - decoded_bytes(&mesh) as u64), || None, u64::MAX,
            )?;
        }
        Ok(())
    }

    #[test]
    fn repeated_point_uploads_admit_even_when_decode_is_reused() -> Result<()> {
        for evaluated in [false, true] {
            let memory = ExpandedUpload::new(4, 9, PointShape::Disc, evaluated, &[], std::iter::empty())
                .memory("first", &wgpu::Limits::default())?;
            let host = memory.decode_peak.max(memory.decoded + memory.upload_peak);
            if evaluated {
                for measured_device in [Some(memory.device), None] {
                    let mut budget = ExpandedBudget::default();
                    budget.admit_decode("first", &memory, Some(host))?;
                    budget.admit_upload("first", &memory, Some(host - memory.decoded), || measured_device, memory.device)?;
                    let error = budget.admit_upload("second", &memory, Some(host),
                        || measured_device.map(|_| 0), memory.device).unwrap_err();
                    assert!(error.to_string().contains("0 bytes of device memory available"));
                }
            }

            let mut budget = ExpandedBudget::default();
            budget.admit_decode("first", &memory, Some(host))?;
            budget.admit_upload("first", &memory, Some(memory.upload_peak), || None, u64::MAX)?;
            let error = budget.admit_upload("second", &memory, Some(memory.upload_peak - 1), || None, u64::MAX).unwrap_err();
            assert!(error.to_string().contains("bytes of host memory"));
            budget.admit_upload("second", &memory, Some(memory.upload_peak), || None, u64::MAX)?;
        }
        Ok(())
    }

    #[test]
    fn remaining_budget_check_skips_cached_decode_and_upload_work() -> Result<()> {
        for evaluated in [false, true] {
            let memory = ExpandedUpload::new(4, 9, PointShape::Disc, evaluated, &[], std::iter::empty())
                .memory("first", &wgpu::Limits::default())?;
            let first_peak = memory.decode_peak.max(memory.decoded + memory.upload_peak);
            let mut budget = ExpandedBudget::default();
            // Full miss requires both decode and upload headroom (and device room when deformable).
            budget.check_remaining("first", &memory, true, true, Some(first_peak - 1), || Some(memory.device), memory.device)
                .unwrap_err();
            if evaluated {
                budget.check_remaining("first", &memory, true, true, Some(first_peak), || Some(memory.device - 1), memory.device)
                    .unwrap_err();
            }
            budget.check_remaining("first", &memory, true, true, Some(first_peak), || Some(memory.device), memory.device)?;
            budget.admit_decode("first", &memory, Some(first_peak))?;
            budget.admit_upload("first", &memory, Some(first_peak - memory.decoded), || Some(memory.device), memory.device)?;

            // Both decoded and uploaded caches hit: no remaining decode or upload work.
            budget.check_remaining("cached_both", &memory, false, false, Some(0), || Some(0), 0)?;

            // Decoded cache hit, upload miss: only upload peak (and device room when deformable) is required.
            budget.check_remaining("cached_decode", &memory, false, true, Some(memory.upload_peak - 1), || Some(memory.device), memory.device * 2)
                .unwrap_err();
            if evaluated {
                budget.check_remaining("cached_decode", &memory, false, true, Some(memory.upload_peak), || Some(memory.device - 1), memory.device * 2)
                    .unwrap_err();
            }
            budget.check_remaining("cached_decode", &memory, false, true, Some(memory.upload_peak), || Some(memory.device), memory.device * 2)?;

            // An actual second decode miss under upload-only headroom still fails.
            budget.check_remaining("actual_miss", &memory, true, true, Some(memory.upload_peak), || Some(memory.device), memory.device * 2)
                .unwrap_err();
        }
        Ok(())
    }

    #[test]
    fn shared_shape_preserves_closed_topology_and_point_correspondence() -> Result<()> {
        for sides in [8, 9, 418] {
            let shape = shape(sides)?;
            assert_eq!(shape.indices.len() as u64, triangles_per_point(sides, PointShape::Sphere)? * 3);
            let positions = [[3., -2., 4.], [-1., 7., 2.], [0.; 3]];
            let widths = [0.5, 2., 0.];
            let expanded = spheres(&positions, &widths, sides)?;
            assert_eq!(cached_points(&positions, &widths, &[], sides, None)?.vertices.len(), expanded.vertices.len());
            for point in 0..positions.len() {
                let first = point * shape.vertices.len();
                for (local, vertex) in shape.vertices.iter().enumerate() {
                    let actual = &expanded.vertices[first + local];
                    let expected = Vec3::from(positions[point]) + Vec3::from(vertex.NORMAL) * (widths[point] * 0.5);
                    assert_eq!(actual.POSITION, expected.to_array());
                    assert_eq!(actual.NORMAL, vertex.NORMAL);
                    assert_eq!(actual.TEXCOORD_0, vertex.TEXCOORD_0);
                }
                let first_index = point * shape.indices.len();
                for (local, index) in shape.indices.iter().enumerate() {
                    assert_eq!(expanded.indices[first_index + local], first as u32 + index);
                }
            }
            let (edges, degenerate) = crate::geometry::edge_uses(&shape.indices, |i| {
                crate::geometry::weld_key(shape.vertices[i as usize].POSITION)
            });
            assert!(!degenerate);
            assert!(edges.values().all(|&(uses, winding)| uses == 2 && winding == 0));
        }
        Ok(())
    }
}
