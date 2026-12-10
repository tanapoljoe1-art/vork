//! Raster views of compact point publications. The source point/shape domains
//! remain distinct; virtual vertex indices preserve authored primitive order.
use crate::*;

/// Indirect draws of take point rows: one `DrawIndirectArgs` per object, then
/// one camera-instance word per object. Every draw has first instance zero, so
/// adapters without indirect first-instance support draw only live rows too;
/// its instance stream starts at its object's word, `object + 1`, the camera
/// stream's mapped-object convention. The gather writes each vertex count.
pub(crate) struct PointDraws;
impl PointDraws {
    const COMMAND: u64 = std::mem::size_of::<wgpu::util::DrawIndirectArgs>() as u64;
    pub(crate) fn command(object: u32) -> u64 { u64::from(object) * Self::COMMAND }
    fn vertex_count(object: u32) -> u64 {
        Self::command(object) + std::mem::offset_of!(wgpu::util::DrawIndirectArgs, vertex_count) as u64
    }
    pub(crate) fn instance_stream(objects: usize, object: u32) -> u64 {
        objects as u64 * Self::COMMAND + u64::from(object) * 4
    }
    fn words(vertex_counts: Vec<u32>) -> Vec<u32> {
        let objects = vertex_counts.len();
        let mut words: Vec<u32> = vertex_counts.into_iter().flat_map(|count| [count, 1, 0, 0]).collect();
        words.extend(1..=objects as u32);
        words
    }
}

/// Active camera projection for GPU per-point adaptive sphere LOD.
#[derive(Clone, Copy)]
pub(crate) struct LodView {
    pub vp: Mat4,
    pub view: Mat4,
    pub pixels_per_unit: f32,
    pub near: f32,
    pub is_ortho: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LodCameraUniform {
    planes: [[f32; 4]; 5],
    depth_plane: [f32; 4],
    scale: [f32; 4],
    flags: [u32; 4],
    dispatch: [u32; 4],
}

fn matrix_row(m: Mat4, row: usize) -> [f64; 4] {
    [
        f64::from(m.x_axis[row]),
        f64::from(m.y_axis[row]),
        f64::from(m.z_axis[row]),
        f64::from(m.w_axis[row]),
    ]
}

fn normalize_plane(plane: [f64; 4]) -> [f32; 4] {
    let len = (plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2]).sqrt();
    if len.is_finite() && len > 1e-12 && plane[3].is_finite() {
        let inv = 1.0 / len;
        [
            (plane[0] * inv) as f32,
            (plane[1] * inv) as f32,
            (plane[2] * inv) as f32,
            (plane[3] * inv) as f32,
        ]
    } else {
        // Degenerate or non-finite plane: never falsely reject.
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Normalized world-space clip half-spaces `(nx, ny, nz, d)` with `n·p + d >= 0`
/// inside the frustum: left, right, bottom, top, and near. Extracted directly
/// from `vp` so perspective, orthographic, shifted, jittered, and DOF cameras
/// all share one exact distance test.
fn frustum_planes(vp: Mat4) -> [[f32; 4]; 5] {
    let r0 = matrix_row(vp, 0);
    let r1 = matrix_row(vp, 1);
    let r2 = matrix_row(vp, 2);
    let r3 = matrix_row(vp, 3);
    let add = |a: [f64; 4], b: [f64; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let sub = |a: [f64; 4], b: [f64; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    [
        normalize_plane(add(r3, r0)),
        normalize_plane(sub(r3, r0)),
        normalize_plane(add(r3, r1)),
        normalize_plane(sub(r3, r1)),
        normalize_plane(r2),
    ]
}

/// Normalized camera-forward plane `(nx, ny, nz, d)` such that `n·p + d = -view_p.z`.
fn depth_plane(view: Mat4) -> [f32; 4] {
    let r2 = matrix_row(view, 2);
    let neg = [-r2[0], -r2[1], -r2[2], -r2[3]];
    let len = (neg[0] * neg[0] + neg[1] * neg[1] + neg[2] * neg[2]).sqrt();
    if len.is_finite() && len > 1e-12 && neg[3].is_finite() {
        let inv = 1.0 / len;
        [
            (neg[0] * inv) as f32,
            (neg[1] * inv) as f32,
            (neg[2] * inv) as f32,
            (neg[3] * inv) as f32,
        ]
    } else {
        [0.0, 0.0, -1.0, 0.0]
    }
}

/// Cap adaptive raster draw vertices below 300M (100M triangles) so even an
/// adversarial cloud of huge overlapping spheres stays bounded and u32-safe.
const MAX_ADAPTIVE_DRAW_VERTICES: u32 = 300_000_000;

struct AdaptiveLodDraw {
    camera: wgpu::Buffer,
    scratch: wgpu::Buffer,
    bind: wgpu::BindGroup,
    object_start: u32,
    object_end: u32,
    capacity: u32,
    lod_base: u32,
    row_groups: u32,
    y_groups: u32,
}

struct AdaptiveLodPipelines {
    count: wgpu::ComputePipeline,
    prefix: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
}

fn adaptive_lod_source() -> String {
    format!(
        r#"
{finite_checks}
{object_abi}
struct LodCamera {{
    planes: array<vec4<f32>, 5>,
    depth_plane: vec4<f32>,
    scale: vec4<f32>,
    flags: vec4<u32>,
    dispatch: vec4<u32>,
}};
@group(0) @binding(0) var<uniform> cam: LodCamera;
@group(0) @binding(1) var<storage, read> objects: array<Object>;
@group(0) @binding(2) var<storage, read> bounds: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;
@group(0) @binding(4) var<storage, read_write> scratch: array<atomic<u32>>;

// Exact support radius of the transformed unit sphere `M * u` (||u|| <= 1)
// along a unit world-space direction `normal`: radius * ||M^T * normal||_2.
fn plane_support(c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, normal: vec3<f32>, radius: f32) -> f32 {{
    return radius * length(vec3<f32>(dot(c0, normal), dot(c1, normal), dot(c2, normal)));
}}

fn choose_lod(local_center: vec3<f32>, diameter: f32) -> u32 {{
    var best_radius_px = 0.0;
    var visible = false;
    let near = max(cam.scale.w, 1e-4);
    let local_radius = diameter * 0.5;
    for (var obj = cam.flags.z; obj < cam.flags.w; obj = obj + 1u) {{
        let m = objects[obj].model;
        let world = vec3<f32>(
            dot(m[0], vec4<f32>(local_center, 1.0)),
            dot(m[1], vec4<f32>(local_center, 1.0)),
            dot(m[2], vec4<f32>(local_center, 1.0)),
        );
        let c0 = vec3<f32>(m[0].x, m[1].x, m[2].x);
        let c1 = vec3<f32>(m[0].y, m[1].y, m[2].y);
        let c2 = vec3<f32>(m[0].z, m[1].z, m[2].z);
        // The largest absolute row sum of M^T M bounds its largest eigenvalue
        // (sigma_max(M)^2), including for sheared instances, and is exact for
        // orthogonal-column transforms.
        let xy = abs(dot(c0, c1));
        let xz = abs(dot(c0, c2));
        let yz = abs(dot(c1, c2));
        let scale = sqrt(max(
            dot(c0, c0) + xy + xz,
            max(dot(c1, c1) + xy + yz, dot(c2, c2) + xz + yz),
        ));
        let r = local_radius * scale;
        if (!(r > 0.0) || !finite_f32(r) || !finite3(world)) {{ continue; }}
        var in_frustum = true;
        for (var p = 0u; p < 5u; p = p + 1u) {{
            let plane = cam.planes[p];
            let support = plane_support(c0, c1, c2, plane.xyz, local_radius);
            if (dot(plane.xyz, world) + plane.w + support < 0.0) {{
                in_frustum = false;
                break;
            }}
        }}
        if (in_frustum) {{
            visible = true;
            var r_px = r * cam.scale.x;
            if (cam.flags.x == 0u) {{
                let depth = dot(cam.depth_plane.xyz, world) + cam.depth_plane.w;
                let depth_support = plane_support(c0, c1, c2, cam.depth_plane.xyz, local_radius);
                r_px = r_px / max(near, depth - depth_support);
            }}
            best_radius_px = max(best_radius_px, r_px);
        }}
    }}
    if (!visible) {{ return 0u; }}
    if (best_radius_px <= 0.42) {{ return 0u; }}
    if (best_radius_px <= 1.64) {{ return 1u; }}
    if (best_radius_px <= 6.50) {{ return 2u; }}
    if (best_radius_px <= 26.0) {{ return 3u; }}
    if (best_radius_px <= 104.0) {{ return 4u; }}
    return 5u;
}}

@compute @workgroup_size(64) fn lod_count(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let row = gid.x + gid.y * cam.dispatch.z * 64u;
    let live = min(bounds[{live_word}u], cam.dispatch.x);
    if (row >= live) {{ return; }}
    let p = 2u + row * 10u;
    let center = vec3<f32>(bitcast<f32>(output[p]), bitcast<f32>(output[p + 1u]), bitcast<f32>(output[p + 2u]));
    let diameter = bitcast<f32>(output[p + 3u]);
    if (!(diameter > 0.0) || !finite_f32(diameter) || !finite3(center)) {{ return; }}
    let lod = choose_lod(center, diameter);
    atomicAdd(&scratch[lod], 1u);
}}

@compute @workgroup_size(1) fn lod_prefix() {{
    let lb = cam.dispatch.y;
    var counts: array<u32, 6>;
    var tris: array<u32, 6>;
    for (var l = 0u; l < 6u; l = l + 1u) {{
        counts[l] = atomicLoad(&scratch[l]);
        tris[l] = output[lb + 12u + l];
    }}
    var max_lod = 5u;
    let max_tris = cam.flags.y / 3u;
    loop {{
        var total_tris = 0u;
        var overflow = false;
        for (var l = 0u; l < 6u; l = l + 1u) {{
            let c = counts[l];
            let t = tris[l];
            if (c > 0u && t > (max_tris - total_tris) / c) {{
                overflow = true;
                break;
            }}
            total_tris = total_tris + c * t;
        }}
        if (!overflow || max_lod == 0u) {{ break; }}
        counts[max_lod - 1u] = counts[max_lod - 1u] + counts[max_lod];
        counts[max_lod] = 0u;
        max_lod = max_lod - 1u;
    }}
    var row_off = 0u;
    var tri_off = 0u;
    for (var l = 0u; l < 6u; l = l + 1u) {{
        output[lb + 6u + l] = row_off;
        atomicStore(&scratch[6u + l], row_off);
        row_off = row_off + counts[l];
        var add_tris = 0u;
        if (counts[l] > 0u) {{
            if (tris[l] > (max_tris - tri_off) / counts[l]) {{
                add_tris = max_tris - tri_off;
            }} else {{
                add_tris = counts[l] * tris[l];
            }}
        }}
        tri_off = tri_off + add_tris;
        output[lb + l] = tri_off;
    }}
    atomicStore(&scratch[12u], max_lod);
    output[lb + 30u] = row_off;
    output[lb + 31u] = tri_off * 3u;
}}

@compute @workgroup_size(64) fn lod_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let row = gid.x + gid.y * cam.dispatch.z * 64u;
    let live = min(bounds[{live_word}u], cam.dispatch.x);
    if (row >= live) {{ return; }}
    let p = 2u + row * 10u;
    let center = vec3<f32>(bitcast<f32>(output[p]), bitcast<f32>(output[p + 1u]), bitcast<f32>(output[p + 2u]));
    let diameter = bitcast<f32>(output[p + 3u]);
    if (!(diameter > 0.0) || !finite_f32(diameter) || !finite3(center)) {{ return; }}
    let lod = min(choose_lod(center, diameter), atomicLoad(&scratch[12u]));
    let slot = atomicAdd(&scratch[6u + lod], 1u);
    output[cam.dispatch.y + 32u + slot] = row;
}}
"#,
        finite_checks = crate::compute::FINITE_WGSL,
        object_abi = crate::object_abi::wgsl("Object"),
        live_word = crate::computed_geometry::Bounds::LIVE_POINTS,
    )
}

pub(crate) struct Frame {
    pub buffer: wgpu::Buffer,
    pub commands: Option<wgpu::Buffer>,
    copies: Vec<(wgpu::Buffer,u64,u64,u64)>,
    counts: Vec<(wgpu::Buffer,u64,u64,u64)>,
    adaptive_pipelines: Option<AdaptiveLodPipelines>,
    adaptive_draws: Vec<AdaptiveLodDraw>,
}

#[derive(Default)]
struct Layout {
    bytes: u64,
    headers: Vec<(u32, [u32; 6])>,
}
impl Layout {
    fn reserve(&mut self, size: u64) -> Result<u32> {
        debug_assert_eq!(size % 4, 0);
        let offset = u32::try_from(self.bytes / 4).context("compact point raster publication offset overflow")?;
        self.bytes = self.bytes.checked_add(size).context("compact point raster publication size overflow")?;
        Ok(offset)
    }

    fn header(&mut self) -> Result<u32> {
        let offset = self.reserve(size_of::<[u32; 6]>() as u64)?;
        ensure!(offset < 1 << 31, "compact point raster publication header exceeds the 31-bit offset range");
        Ok(offset)
    }

    fn admit(&self, limits: &wgpu::Limits) -> Result<()> {
        gpu_memory::storage_binding(limits, "compact point raster publication", self.bytes, "reduce the point pool size")
    }
}

impl Frame {
    pub(crate) fn new(r:&Renderer,s:&InstalledScene,geometry:&[Option<EvaluatedGeometry>],objects:&wgpu::Buffer)->Result<Self> {
        let active=s.draws.iter().any(|d|d.curves.is_some() && d.rasterized()) || s.draws.iter().zip(geometry).any(|(draw,g)|draw.procedural_points.is_none() && g.as_ref().is_some_and(|g|g.point_domain.is_some()));
        if !active {return Ok(Self {buffer:init(&r.device,"no compact points",&[0;4],wgpu::BufferUsages::STORAGE),commands:None,copies:Vec::new(),counts:Vec::new(),adaptive_pipelines:None,adaptive_draws:Vec::new()});}
        let mut words=vec![0u32;1+s.objects.len()];words[0]=s.objects.len().try_into()?;
        let mut layout = Layout::default();
        layout.reserve(words.len() as u64 * 4)?;
        let mut initial=Vec::new();let mut copies=Vec::new();
        let mut curve_headers=std::collections::HashMap::new();
        let mut commands = false;
        let mut vertex_counts = vec![0; s.objects.len()];
        let mut counts = Vec::new();
        let mut adaptive_pipelines: Option<AdaptiveLodPipelines> = None;
        let mut adaptive_draws = Vec::new();
        let max_wg = r.device.limits().max_compute_workgroups_per_dimension;
        for (draw,geometry) in s.draws.iter().zip(geometry) {
            if let Some(shape)=draw.curves.as_ref().filter(|_|draw.rasterized()) {
                let pose=geometry.as_ref();
                let identity=(std::sync::Arc::as_ptr(shape),pose.map(|g|g.output.buffer.clone()));
                let header=if let Some(&existing)=curve_headers.get(&identity) {existing} else {
                    let header=layout.header()?;
                    let mut append=|source:&wgpu::Buffer,updates:bool|->Result<u32> {
                        let offset=layout.reserve(source.size())?;
                        let copy=(source.clone(),0,u64::from(offset)*4,source.size());
                        if updates {copies.push(copy);} else {initial.push(copy);}
                        Ok(offset)
                    };
                    let map=append(&shape.source,false)?;
                    let rest=append(&shape.controls,false)?;
                    let controls=if let Some(g)=pose {append(&g.output.buffer,true)?} else {rest};
                    let attrs=if let Some(g)=pose {append(g.attributes.as_ref().context("curve attributes")?,true)?}
                        else {append(&draw.attributes,false)?};
                    let history=if let Some(g)=pose {append(&g.previous_output.buffer,true)?} else {0};
                    layout.headers.push((header, [controls,map,attrs,draw.curve_attribute_stride,history,rest]));
                    curve_headers.insert(identity,header);
                    header
                };
                for object in draw.instances.clone() {words[object as usize+1]=header | (1<<31);}
                continue;
            }
            if draw.procedural_points.is_some() {continue;}
            let Some(geometry)=geometry else {continue};
            let Some((capacity, shape_vertices))=geometry.point_domain else {continue};
            let attributes=geometry.attributes.as_ref().context("compact point attributes")?;
            let header=layout.header()?;
            let position=layout.reserve(geometry.output.size)?;
            initial.push((geometry.output.buffer.clone(),geometry.output.offset,u64::from(position)*4,geometry.output.size));
            copies.push((geometry.output.buffer.clone(),geometry.output.offset+8,u64::from(position)*4+8,u64::from(capacity)*40));
            let attribute=layout.reserve(attributes.size())?;
            copies.push((attributes.clone(),0,u64::from(attribute)*4,attributes.size()));
            let history=layout.reserve(geometry.previous_output.size)?;
            copies.push((geometry.previous_output.buffer.clone(),geometry.previous_output.offset,u64::from(history)*4,geometry.previous_output.size));
            let (connectivity, shape_indices) = if draw.pulled_points {
                let size = draw.indices.size();
                let offset = layout.reserve(size)?;
                initial.push((draw.indices.clone(), 0, u64::from(offset) * 4, size));
                commands = true;
                if draw.adaptive_point_lod {
                    let lod_base = 2u32 + capacity * 10 + shape_vertices * 5;
                    let lod_words = crate::points::ADAPTIVE_LOD_HEADER_WORDS as u64 + u64::from(capacity);
                    copies.push((
                        geometry.output.buffer.clone(),
                        geometry.output.offset + u64::from(lod_base) * 4,
                        u64::from(position) * 4 + u64::from(lod_base) * 4,
                        lod_words * 4,
                    ));
                    for object in draw.instances.clone() {
                        counts.push((
                            geometry.output.buffer.clone(),
                            geometry.output.offset + u64::from(lod_base + 31) * 4,
                            PointDraws::vertex_count(object),
                            4,
                        ));
                    }
                    let pipelines = adaptive_pipelines.get_or_insert_with(|| {
                        let source = adaptive_lod_source();
                        let module = r.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some("adaptive point LOD"),
                            source: wgpu::ShaderSource::Wgsl(source.into()),
                        });
                        let bgl = r.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                            label: Some("adaptive point LOD"),
                            entries: &[
                                wgpu::BindGroupLayoutEntry {
                                    binding: 0,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                                    count: None,
                                },
                                wgpu::BindGroupLayoutEntry {
                                    binding: 1,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                                    count: None,
                                },
                                wgpu::BindGroupLayoutEntry {
                                    binding: 2,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                                    count: None,
                                },
                                wgpu::BindGroupLayoutEntry {
                                    binding: 3,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                                    count: None,
                                },
                                wgpu::BindGroupLayoutEntry {
                                    binding: 4,
                                    visibility: wgpu::ShaderStages::COMPUTE,
                                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                                    count: None,
                                },
                            ],
                        });
                        let pl = r.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some("adaptive point LOD"),
                            bind_group_layouts: &[Some(&bgl)],
                            immediate_size: 0,
                        });
                        let make = |entry| r.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(entry),
                            layout: Some(&pl),
                            module: &module,
                            entry_point: Some(entry),
                            compilation_options: Default::default(),
                            cache: None,
                        });
                        AdaptiveLodPipelines {
                            count: make("lod_count"),
                            prefix: make("lod_prefix"),
                            scatter: make("lod_scatter"),
                        }
                    });
                    let camera = gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
                        label: Some("adaptive point LOD camera"),
                        size: size_of::<LodCameraUniform>() as u64,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let scratch = gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
                        label: Some("adaptive point LOD scratch"),
                        size: 16 * 4,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let bounds = geometry.gpu_bounds.as_ref().context("adaptive point live count")?;
                    let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("adaptive point LOD"),
                        layout: &pipelines.count.get_bind_group_layout(0),
                        entries: &[
                            entry(0, camera.as_entire_binding()),
                            entry(1, objects.as_entire_binding()),
                            entry(2, bounds.as_entire_binding()),
                            entry(3, geometry.output.binding()),
                            entry(4, scratch.as_entire_binding()),
                        ],
                    });
                    let groups = capacity.div_ceil(64).max(1);
                    let row_groups = groups.min(max_wg);
                    let y_groups = groups.div_ceil(row_groups);
                    adaptive_draws.push(AdaptiveLodDraw {
                        camera,
                        scratch,
                        bind,
                        object_start: draw.instances.start,
                        object_end: draw.instances.end,
                        capacity,
                        lod_base,
                        row_groups,
                        y_groups,
                    });
                    (offset, u32::MAX)
                } else {
                    for object in draw.instances.clone() {
                        if draw.computed {
                            let bounds = geometry.gpu_bounds.as_ref().context("computed point count")?;
                            counts.push((bounds.clone(), crate::computed_geometry::Bounds::byte(crate::computed_geometry::Bounds::POINT_VERTICES),
                                PointDraws::vertex_count(object), 4));
                        } else {
                            vertex_counts[object as usize] = draw.count;
                        }
                    }
                    (offset, u32::try_from(size / 4)?)
                }
            } else { (0, 0) };
            layout.headers.push((header, [
                position, attribute, history, (draw.layout.attribute_stride()/4) as u32, connectivity, shape_indices,
            ]));
            for object in draw.instances.clone() {words[object as usize+1]=header;}
        }
        layout.admit(&r.device.limits())?;
        let buffer = gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some("compact point raster publication"),
            size: layout.bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        r.queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&words));
        for (offset, header) in layout.headers {
            r.queue.write_buffer(&buffer, u64::from(offset) * 4, bytemuck::bytes_of(&header));
        }
        let mut encoder=r.device.create_command_encoder(&Default::default());
        for (source,offset,destination,size) in initial {encoder.copy_buffer_to_buffer(&source,offset,&buffer,destination,size);}
        crate::command_finish::Segments::submit(&r.queue,encoder);
        let commands = commands.then(|| init(&r.device, "compact point draws", bytemuck::cast_slice(&PointDraws::words(vertex_counts)),
            wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC));
        Ok(Self {buffer,commands,copies,counts,adaptive_pipelines,adaptive_draws})
    }
    pub(crate) fn encode(&self, r: &Renderer, encoder: &mut wgpu::CommandEncoder, view: LodView) {
        if let Some(pipelines) = &self.adaptive_pipelines {
            let planes = frustum_planes(view.vp);
            let depth = depth_plane(view.view);
            for draw in &self.adaptive_draws {
                let uniform = LodCameraUniform {
                    planes,
                    depth_plane: depth,
                    scale: [view.pixels_per_unit, 0.0, 0.0, view.near],
                    flags: [
                        u32::from(view.is_ortho),
                        MAX_ADAPTIVE_DRAW_VERTICES,
                        draw.object_start,
                        draw.object_end,
                    ],
                    dispatch: [draw.capacity, draw.lod_base, draw.row_groups, 0],
                };
                let staging = init(&r.device, "adaptive point LOD camera staging", bytemuck::bytes_of(&uniform), wgpu::BufferUsages::COPY_SRC);
                encoder.copy_buffer_to_buffer(&staging, 0, &draw.camera, 0, size_of::<LodCameraUniform>() as u64);
                encoder.clear_buffer(&draw.scratch, 0, None);
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("adaptive point LOD count"), ..Default::default() });
                    pass.set_pipeline(&pipelines.count);
                    pass.set_bind_group(0, &draw.bind, &[]);
                    pass.dispatch_workgroups(draw.row_groups, draw.y_groups, 1);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("adaptive point LOD prefix"), ..Default::default() });
                    pass.set_pipeline(&pipelines.prefix);
                    pass.set_bind_group(0, &draw.bind, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("adaptive point LOD scatter"), ..Default::default() });
                    pass.set_pipeline(&pipelines.scatter);
                    pass.set_bind_group(0, &draw.bind, &[]);
                    pass.dispatch_workgroups(draw.row_groups, draw.y_groups, 1);
                }
            }
        }
        for (source,offset,destination,size) in &self.copies {encoder.copy_buffer_to_buffer(source,*offset,&self.buffer,*destination,*size);}
        if let Some(commands) = &self.commands {
            for (source, offset, destination, size) in &self.counts {
                encoder.copy_buffer_to_buffer(source, *offset, commands, *destination, *size);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_counts_all_point_payloads_without_host_storage() -> Result<()> {
        let mut layout = Layout::default();
        layout.reserve(5 * 4)?;
        for _ in 0..4 {
            let header = layout.header()?;
            let position = layout.reserve(40_000_008)?;
            let attributes = layout.reserve(16_000_000)?;
            let history = layout.reserve(80_000_000)?;
            layout.headers.push((header, [position, attributes, history, 4, 0, 0]));
        }
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: 256 << 20,
            max_buffer_size: 1 << 30,
            ..Default::default()
        };
        let error = layout.admit(&limits).unwrap_err().to_string();
        assert!(error.contains("544000148 bytes in one storage binding"), "{error}");
        assert_eq!(layout.headers[0], (5, [11, 10_000_013, 14_000_013, 4, 0, 0]));
        assert_eq!(layout.headers.len(), 4);
        Ok(())
    }

    #[test]
    fn adaptive_lod_wgsl_parses_and_validates() -> Result<()> {
        let source = adaptive_lod_source();
        let module = wgpu::naga::front::wgsl::parse_str(&source)
            .map_err(|error| anyhow::anyhow!("{}", error.emit_to_string(&source)))?;
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        );
        validator.validate(&module)?;
        Ok(())
    }

    fn sphere_in_frustum(planes: &[[f32; 4]; 5], model: Mat4, local_center: Vec3, local_radius: f32) -> bool {
        let world = model.transform_point3(local_center);
        let c0 = model.x_axis.truncate();
        let c1 = model.y_axis.truncate();
        let c2 = model.z_axis.truncate();
        planes.iter().all(|plane| {
            let n = Vec3::new(plane[0], plane[1], plane[2]);
            let support = local_radius * Vec3::new(c0.dot(n), c1.dot(n), c2.dot(n)).length();
            n.dot(world) + plane[3] + support >= 0.0
        })
    }

    #[test]
    fn frustum_planes_cover_perspective_edge_shifted_sheared_and_ortho() {
        // 1. Reported square 90-degree perspective camera: right plane is (-x - z)/sqrt(2) >= 0.
        let persp = Mat4::perspective_rh(std::f32::consts::FRAC_PI_2, 1.0, 0.1, 100.0);
        let planes = frustum_planes(persp);
        assert!(sphere_in_frustum(&planes, Mat4::from_translation(Vec3::new(11.1, 0.0, -10.0)), Vec3::ZERO, 1.0));
        assert!(!sphere_in_frustum(&planes, Mat4::from_translation(Vec3::new(11.5, 0.0, -10.0)), Vec3::ZERO, 1.0));
        // Sphere centered behind the camera crossing the near plane is accepted; one short of near is rejected.
        assert!(sphere_in_frustum(&planes, Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5)), Vec3::ZERO, 1.0));
        assert!(!sphere_in_frustum(&planes, Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5)), Vec3::ZERO, 0.55));

        // 2. Shifted perspective lens: shift_x = 0.5 gives c.screen.z = -1 -> right plane (-x - 2z)/sqrt(5) >= 0.
        let mut shift = Mat4::IDENTITY;
        shift.w_axis.x = -1.0;
        let shifted_planes = frustum_planes(shift * persp);
        assert!(sphere_in_frustum(&shifted_planes, Mat4::from_translation(Vec3::new(21.8, 0.0, -10.0)), Vec3::ZERO, 1.0));
        assert!(!sphere_in_frustum(&shifted_planes, Mat4::from_translation(Vec3::new(22.4, 0.0, -10.0)), Vec3::ZERO, 1.0));

        // 3. Sheared instance under narrow perspective (s_x = 4): exact right-plane support is sqrt(65/17) ~= 1.9554,
        // exceeding max column length sqrt(2.5) ~= 1.5811.
        let narrow = Mat4::perspective_rh(2.0 * (0.25f32).atan(), 1.0, 0.1, 100.0);
        let narrow_planes = frustum_planes(narrow);
        let sheared = Mat4::from_translation(Vec3::new(4.3, 0.0, -10.0))
            * Mat4::from_scale(Vec3::new(2.0, 1.0, 1.0))
            * Mat4::from_rotation_z(std::f32::consts::FRAC_PI_4);
        assert!(sphere_in_frustum(&narrow_planes, sheared, Vec3::ZERO, 1.0));
        let outside_sheared = Mat4::from_translation(Vec3::new(4.6, 0.0, -10.0))
            * Mat4::from_scale(Vec3::new(2.0, 1.0, 1.0))
            * Mat4::from_rotation_z(std::f32::consts::FRAC_PI_4);
        assert!(!sphere_in_frustum(&narrow_planes, outside_sheared, Vec3::ZERO, 1.0));

        // 4. Non-uniform pancake: accepted when straddling the right plane, rejected high above the top plane.
        let pancake_right = Mat4::from_translation(Vec3::new(110.0, 0.0, -10.0))
            * Mat4::from_scale(Vec3::new(100.0, 1.0, 1.0));
        assert!(sphere_in_frustum(&planes, pancake_right, Vec3::ZERO, 1.0));
        let pancake_above = Mat4::from_translation(Vec3::new(0.0, 20.0, -10.0))
            * Mat4::from_scale(Vec3::new(100.0, 1.0, 1.0));
        assert!(!sphere_in_frustum(&planes, pancake_above, Vec3::ZERO, 1.0));

        // 5. Shifted orthographic camera with non-trivial near plane.
        let mut ortho_shift = Mat4::IDENTITY;
        ortho_shift.w_axis.x = -0.5;
        let ortho = ortho_shift * Mat4::orthographic_rh(-2.0, 2.0, -2.0, 2.0, 2.0, 50.0);
        let ortho_planes = frustum_planes(ortho);
        // Right edge is at x = 2 * (1 - (-0.5)) = 3.0; near plane is at z = -2.0.
        assert!(sphere_in_frustum(&ortho_planes, Mat4::from_translation(Vec3::new(3.9, 0.0, -10.0)), Vec3::ZERO, 1.0));
        assert!(!sphere_in_frustum(&ortho_planes, Mat4::from_translation(Vec3::new(4.1, 0.0, -10.0)), Vec3::ZERO, 1.0));
        assert!(sphere_in_frustum(&ortho_planes, Mat4::from_translation(Vec3::new(0.0, 0.0, -1.1)), Vec3::ZERO, 1.0));
        assert!(!sphere_in_frustum(&ortho_planes, Mat4::from_translation(Vec3::new(0.0, 0.0, -0.9)), Vec3::ZERO, 1.0));

        // 6. Rotated & translated camera: world-space planes and depth_plane track the camera frame.
        let eye = Vec3::new(5.0, -3.0, 12.0);
        let view = Mat4::look_to_rh(eye, Vec3::new(1.0, 0.0, -1.0).normalize(), Vec3::Y);
        let rot_planes = frustum_planes(persp * view);
        let dp = depth_plane(view);
        let world_pos = view.inverse().transform_point3(Vec3::new(11.1, 0.0, -10.0));
        assert!(sphere_in_frustum(&rot_planes, Mat4::from_translation(world_pos), Vec3::ZERO, 1.0));
        let depth = Vec3::new(dp[0], dp[1], dp[2]).dot(world_pos) + dp[3];
        assert!((depth - 10.0).abs() < 1e-4, "expected depth 10, got {depth}");
    }

    fn read_indirect_vertex_count(r: &Renderer, commands: &wgpu::Buffer, object: u32) -> Result<u32> {
        let staging = r.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read indirect vertex count"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = r.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(commands, PointDraws::vertex_count(object), &staging, 0, 4);
        crate::command_finish::Segments::submit(&r.queue, encoder);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
        r.device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        let bytes = slice.get_mapped_range();
        let word = u32::from_le_bytes(bytes[..4].try_into()?);
        drop(bytes);
        staging.unmap();
        Ok(word)
    }

    fn edge_sphere_scene(
        nodes: serde_json::Value,
        camera_inputs: serde_json::Value,
        reference_mesh: Option<(&[[f32; 3]], &[u32])>,
    ) -> serde_json::Value {
        use serde_json::json;
        let (buffers, geometry) = if let Some((positions, indices)) = reference_mesh {
            (
                json!({
                    "pos": {"type": "vec3", "data": positions},
                    "idx": {"type": "u32", "data": indices},
                }),
                json!({
                    "sphere": {
                        "attributes": {"POSITION": "pos"},
                        "indices": "idx",
                    }
                }),
            )
        } else {
            (
                json!({
                    "p": {"type": "vec3", "data": [[0.0, 0.0, 0.0]]},
                    "w": {"type": "f32", "data": [2.0]},
                    "live": {"type": "u32", "data": [1]},
                }),
                json!({
                    "sphere": {
                        "topology": "points",
                        "attributes": {"POSITION": "p"},
                        "widths": "w",
                        "count": "live",
                    }
                }),
            )
        };
        let mut all_nodes = nodes.as_array().expect("nodes array").clone();
        all_nodes.push(json!({
            "type": "camera",
            "translation": [0, 0, 0],
            "material": {"program": "std/camera", "inputs": camera_inputs},
        }));
        json!({
            "version": 2,
            "render": {
                "resolution": [512, 512],
                "duration": 1,
                "background": [0, 0, 0],
                "settings": {"integrator": "raster", "samples": 1, "fast_gi": null, "reflections": "environment"},
            },
            "buffers": buffers,
            "geometry": geometry,
            "materials": {
                "glow": {"inputs": {"base_weight": 0, "specular_weight": 0, "emission_color": [1, 1, 1], "emission_luminance": 1}},
            },
            "nodes": all_nodes,
        })
    }

    fn assert_adaptive_matches_reference(
        r: &Renderer,
        label: &str,
        nodes: serde_json::Value,
        camera_inputs: serde_json::Value,
        ref_positions: &[[f32; 3]],
        ref_indices: &[u32],
    ) -> Result<()> {
        let dir = tempfile::tempdir()?;
        let adaptive_doc = edge_sphere_scene(nodes.clone(), camera_inputs.clone(), None);
        let mut adaptive = r.install(crate::test_scene(adaptive_doc, dir.path())?, dir.path())?;
        let draw = adaptive.draws.iter().find(|d| d.adaptive_point_lod).context("adaptive point draw")?;
        let object = draw.instances.start;
        let mut adaptive_slot = adaptive.create_frame_slot(r, crate::ReadbackPrecision::Float)?;
        let adaptive_img = adaptive.render_frame(r, &mut adaptive_slot, 0.0)?.linear_rgba.context("adaptive color")?;
        let commands = adaptive_slot.point_publication.commands.as_ref().context("point draw commands")?;
        let vertex_count = read_indirect_vertex_count(r, commands, object)?;

        let ref_doc = edge_sphere_scene(nodes, camera_inputs, Some((ref_positions, ref_indices)));
        let mut reference = r.install(crate::test_scene(ref_doc, dir.path())?, dir.path())?;
        let mut ref_slot = reference.create_frame_slot(r, crate::ReadbackPrecision::Float)?;
        let ref_img = reference.render_frame(r, &mut ref_slot, 0.0)?.linear_rgba.context("reference color")?;

        let mut overlap = 0usize;
        let mut union = 0usize;
        let mut adaptive_lit = 0usize;
        let mut ref_lit = 0usize;
        for (a, b) in adaptive_img.iter().zip(ref_img.iter()) {
            let ad = a[0] > 0.5;
            let bd = b[0] > 0.5;
            adaptive_lit += usize::from(ad);
            ref_lit += usize::from(bd);
            overlap += usize::from(ad && bd);
            union += usize::from(ad || bd);
        }
        let lod0_vertices = crate::points::adaptive_template().lod_tris[0] * 3;
        ensure!(
            vertex_count > lod0_vertices,
            "{label}: edge-straddling sphere fell back to LOD 0 ({vertex_count} vertices, adaptive_lit={adaptive_lit}, ref_lit={ref_lit})"
        );
        ensure!(
            ref_lit > 50 && overlap * 20 >= union * 19,
            "{label}: silhouette mismatch overlap={overlap}/{union} (adaptive={adaptive_lit}, ref={ref_lit}, vertex_count={vertex_count})"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU and pinned Slang toolchain"]
    fn adaptive_point_silhouette_crosses_perspective_edge() -> Result<()> {
        use serde_json::json;
        let r = crate::test_renderer()?;
        let ref_shape = crate::points::shape(128)?;
        let ref_positions: Vec<[f32; 3]> = ref_shape.vertices.iter().map(|v| v.POSITION).collect();
        let ref_indices = &ref_shape.indices;

        // 1. Reported case: square 90-degree perspective camera, unit sphere at
        // x=11.1, depth=10 (right-plane signed distance 1.1/sqrt(2) < 1).
        assert_adaptive_matches_reference(
            &r,
            "perspective-edge",
            json!([{
                "name": "sphere",
                "type": "mesh",
                "geometry": "sphere",
                "materials": ["glow"],
                "translation": [11.1, 0.0, -10.0],
            }]),
            json!({
                "projection": "persp",
                "fit": "horizontal",
                "lens": 18.0,
                "sensor_width": 36.0,
                "clip_start": 0.1,
                "clip_end": 100.0,
            }),
            &ref_positions,
            ref_indices,
        )?;

        // 2. Sheared transform: parent non-uniform scale [2, 1, 1] over a
        // 45-degree Z-rotated child has column lengths sqrt(2.5) ~= 1.5811,
        // while exact right-plane support under s_x = 4 is sqrt(65/17) ~= 1.9554.
        let s = (std::f32::consts::FRAC_PI_8).sin();
        let c = (std::f32::consts::FRAC_PI_8).cos();
        assert_adaptive_matches_reference(
            &r,
            "sheared-edge",
            json!([
                {
                    "name": "parent",
                    "translation": [4.3, 0.0, -10.0],
                    "scale": [2.0, 1.0, 1.0],
                    "children": [{
                        "name": "sphere",
                        "type": "mesh",
                        "geometry": "sphere",
                        "materials": ["glow"],
                        "rotation": [0.0, 0.0, s, c],
                    }],
                },
            ]),
            json!({
                "projection": "persp",
                "fit": "horizontal",
                "lens": 72.0,
                "sensor_width": 36.0,
                "clip_start": 0.1,
                "clip_end": 100.0,
            }),
            &ref_positions,
            ref_indices,
        )?;

        // 3. Shifted perspective lens: shift=[0.5, 0] turns the right plane into
        // -x - 2z >= 0 (normal length sqrt(5) ~= 2.236), so a unit sphere at
        // x=21.8, depth=10 crosses it even though unshifted sqrt(s_x^2 + 1)
        // would reject it.
        assert_adaptive_matches_reference(
            &r,
            "shifted-lens-edge",
            json!([{
                "name": "sphere",
                "type": "mesh",
                "geometry": "sphere",
                "materials": ["glow"],
                "translation": [21.8, 0.0, -10.0],
            }]),
            json!({
                "projection": "persp",
                "fit": "horizontal",
                "lens": 18.0,
                "sensor_width": 36.0,
                "shift": [0.5, 0.0],
                "clip_start": 0.1,
                "clip_end": 100.0,
            }),
            &ref_positions,
            ref_indices,
        )?;

        Ok(())
    }
}
