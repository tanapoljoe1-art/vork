//! Typed named streams gathered into the shared evaluated geometry at sample time.
//! Bounds remain GPU-resident; validation receipts are checked at output collection.
use crate::*;
use std::{collections::BTreeSet, fmt::Write};
use vork_scene::v2;

pub(crate) fn dynamic(scene: &Scene, g: &v2::Geometry) -> bool {
    scene.computed_geometry(g)
}
/// Membership and shading streams cannot invalidate authored spatial bounds.
pub(crate) fn spatial(scene: &Scene, g: &v2::Geometry) -> bool {
    g.take.is_some() || g.attributes.get("POSITION").into_iter().chain(g.widths.iter()).chain(g.status.iter().map(|s| &s.buffer)).any(|name|scene.writes_buffer(name))
}

/// One offset per vertex plus a sentinel, three index triples per face,
/// optional source rows, and the immutable rest frames.
fn admit_triangle_incidents(limits: &wgpu::Limits, vertices: u32, triangles: usize, rows: usize, rest: usize) -> Result<()> {
    let bytes = (u128::from(vertices) + 1 + 9 * triangles as u128 + rows as u128 + 10 * rest as u128) * 4;
    gpu_memory::storage_binding(limits, "computed triangle incidents", bytes.try_into().context("incident buffer exceeds u64 addressing")?, "reduce mesh density")
}

#[cfg(vork_private_tests)]
#[test]
fn soft_visual_incident_binding_limit() {
    let limits = wgpu::Limits { max_storage_buffer_binding_size: 128 << 20, ..Default::default() };
    assert!(admit_triangle_incidents(&limits, 1_200_000, 2_400_000, 1_200_000, 1_200_000).is_err());
    assert!(admit_triangle_incidents(&limits, 1_200_000, 2_400_000, 1_200_000, 0).is_ok());
}

type History = std::sync::Arc<std::sync::Mutex<std::collections::BTreeMap<compute::ComputeTimeKey, Vec<wgpu::Buffer>>>>;

pub(crate) struct Mesh {
    history: History,
    pipeline: [wgpu::ComputePipeline; 2],
    inputs: Vec<wgpu::Buffer>,
    count: u32,
    point_capacity: u32,
    point_template: Option<Vec<u32>>,
    curve_attribute_bytes: Option<u64>,
    point_vertices: u32,
    work_count: u32,
    sources: Vec<String>,
    position_sources: BTreeSet<String>,
    history_ranges: Vec<Vec<(u64, u64, u64)>>,
    id_pipeline: Option<wgpu::ComputePipeline>,
    identity_words: u64,
    id_count: u32,
    historical_attributes: bool,
    status_message: Option<String>,
    has_point_velocity: bool,
}
/// One computed geometry's GPU bounds record, in u32 words. The host reads
/// and the generated gather writes it only through these names (`wgsl`).
pub(crate) struct Bounds;
impl Bounds {
    /// Ordered-float minimum, three words (`BoundsPublication` reads 0..6).
    const MIN: u32 = 0;
    /// Ordered-float maximum, three words.
    const MAX: u32 = 3;
    /// Validation flags: `OVER_CAPACITY`, `NONFINITE`, `DUPLICATE_ID`.
    pub(crate) const FLAGS: u32 = 6;
    /// The previous pose's live count.
    const PREVIOUS_COUNT: u32 = 7;
    /// Solver status (maximum over the frame).
    pub(crate) const STATUS: u32 = 8;
    /// A pulled point draw's live vertex count (`PointDraws`).
    pub(crate) const POINT_VERTICES: u32 = 9;
    /// A pulled point draw's live row count (for GPU adaptive LOD).
    pub(crate) const LIVE_POINTS: u32 = 10;
    /// Sub-tick shutter offset in seconds (f32 bits) for current simulated point pose.
    const SHUTTER_ELAPSED: u32 = 11;
    /// Sub-tick shutter offset in seconds (f32 bits) for previous simulated point pose.
    const SHUTTER_PREVIOUS_ELAPSED: u32 = 12;
    const WORDS: u32 = 13;
    pub(crate) const OVER_CAPACITY: u32 = 1;
    const NONFINITE: u32 = 2;
    const DUPLICATE_ID: u32 = 4;
    /// Empty bounds (an inverted ordered-float box); every other word zero.
    const EMPTY: [u32; Self::WORDS as usize] = {
        let mut words = [0; Self::WORDS as usize];
        let mut c = 0;
        while c < 3 { words[(Self::MIN + c) as usize] = u32::MAX; c += 1; }
        words
    };
    pub(crate) const fn byte(word: u32) -> u64 { word as u64 * 4 }
    /// The record's word and flag names for the generated gather.
    fn wgsl() -> String {
        [("BOUNDS_MIN", Self::MIN), ("BOUNDS_MAX", Self::MAX), ("BOUNDS_FLAGS", Self::FLAGS),
            ("BOUNDS_PREVIOUS_COUNT", Self::PREVIOUS_COUNT), ("BOUNDS_STATUS", Self::STATUS),
            ("BOUNDS_POINT_VERTICES", Self::POINT_VERTICES), ("BOUNDS_LIVE_POINTS", Self::LIVE_POINTS),
            ("BOUNDS_SHUTTER_ELAPSED", Self::SHUTTER_ELAPSED), ("BOUNDS_SHUTTER_PREVIOUS_ELAPSED", Self::SHUTTER_PREVIOUS_ELAPSED),
            ("BOUNDS_OVER_CAPACITY", Self::OVER_CAPACITY),
            ("BOUNDS_NONFINITE", Self::NONFINITE), ("BOUNDS_DUPLICATE_ID", Self::DUPLICATE_ID)]
            .map(|(name, value)| format!("const {name}:u32={value}u;\n")).concat()
    }
    /// The diagnostic for a nonzero `FLAGS` word.
    pub(crate) fn validation_message(flags: u32) -> &'static str {
        if flags & Self::OVER_CAPACITY != 0 { "live count exceeds installed capacity" }
        else if flags & Self::DUPLICATE_ID != 0 { "duplicate point identities in the live prefix" }
        else { "nonfinite attribute or negative/nonfinite width" }
    }
}
pub(crate) struct Frame {
    pub geometry: EvaluatedGeometry,
    bind: wgpu::BindGroup,
    bounds: wgpu::Buffer,
    published: std::sync::atomic::AtomicBool,
    initial: wgpu::Buffer,
    identity: Option<wgpu::Buffer>,
    history: History,
}
impl Mesh {
    pub(crate) fn source_names(&self) -> &[String] { &self.sources }
    pub fn new(
        r: &Renderer,
        g: &v2::Geometry,
        draw: &install::Draw,
        names: &[String],
        buffers: &buffers::ProgramBuffers,
        historical_attributes: bool,
        simulated_visual: bool,
    ) -> Result<Self> {
        let points = matches!(g.topology, v2::Topology::Points);
        let curves = matches!(g.topology, v2::Topology::Curves);
        let identities=points && g.ids.is_some();
        let point_capacity=buffers.bindings[&g.attributes["POSITION"]].count;
        if let Some(ids)=&g.ids {ensure!(buffers.bindings[ids].count==point_capacity && buffers.bindings[ids].width==1,"point ids must match POSITION capacity");}
        let id_slots=if identities {u64::from(point_capacity).checked_next_power_of_two().and_then(|n|n.checked_mul(2)).context("point identity table overflow")?} else {0};
        let pose_base=if identities {2*(id_slots+1)} else {0};
        let identity_words=pose_base+if identities {u64::from(point_capacity)*5} else {0};
        if let Some(count) = &g.count {
            ensure!(
                buffers.bindings[count].count == 1 && buffers.bindings[count].width == 1,
                "geometry.count requires one u32 element"
            );
        }
        if let Some(status) = &g.status {
            let b = &buffers.bindings[&status.buffer];
            ensure!(b.count == 1 && b.width == 1, "geometry.status requires one u32 element");
        }
        let mut sources: Vec<_> = g
            .attributes
            .values()
            .chain(g.widths.iter())
            .chain(g.count.iter())
            .chain(g.ids.iter())
            .chain(g.status.iter().map(|s| &s.buffer))
            .cloned()
            .collect();
        sources.sort();
        sources.dedup();
        let pages: BTreeSet<_> = sources
            .iter()
            .flat_map(|n| buffers.bindings[n].spans.iter().map(|s| s.page))
            .collect();
        let mut inputs: Vec<_> = pages
            .iter()
            .map(|&i| buffers.storage[i as usize].clone())
            .collect();
        let point_velocity = points
            .then(|| {
                g.attributes
                    .get("velocity")
                    .filter(|name| buffers.bindings[*name].width == 3)
                    .cloned()
            })
            .flatten();
        let history_sources: BTreeSet<_> = g.attributes.iter()
            .filter(|(name,_)| {
                historical_attributes
                    || name.as_str() == "POSITION"
                    || (point_velocity.is_some() && name.as_str() == "velocity")
                    || (!points && matches!(name.as_str(),"NORMAL"|"TANGENT"))
            })
            .map(|(_,buffer)|buffer.clone())
            .chain(g.widths.iter().cloned()).chain(g.count.iter().cloned()).chain(g.ids.iter().cloned()).chain(g.status.iter().map(|s| s.buffer.clone())).collect();
        let history_ranges: Vec<Vec<(u64,u64,u64)>> = pages.iter().map(|page| {
            let mut spans: Vec<_> = history_sources.iter().flat_map(|n| buffers.bindings[n].spans.iter()
                .filter(move |s| s.page == *page).map(move |span| {
                    let first=u64::from(span.offset)*4;
                    (first,first+u64::from(span.count)*u64::from(buffers.bindings[n].width)*4)
                })).collect();
            spans.sort_unstable();
            let mut merged: Vec<(u64,u64)> = Vec::new();
            for (first,end) in spans {
                if let Some(last)=merged.last_mut().filter(|last|first<=last.1) {last.1=last.1.max(end);}
                else {merged.push((first,end));}
            }
            let mut destination=0;
            merged.into_iter().map(|(first,end)| {
                let size=end-first;let range=(first,destination,size);destination+=size;range
            }).collect()
        }).collect();
        let mut code = String::from(crate::compute::FINITE_WGSL);
        code.push_str(&Bounds::wgsl());
        for (binding, page) in pages.iter().enumerate() {
            writeln!(
                code,
                "@group(0) @binding({binding}) var<storage,read> page_{page}:array<u32>;"
            )?;
        }
        for (index, name) in sources.iter().enumerate() {
            let b = &buffers.bindings[name];
            writeln!(code, "fn load_{index}(i:u32,c:u32)->u32 {{")?;
            for span in &b.spans {
                writeln!(
                    code,
                    "if(i>={}u && i<{}u) {{return page_{}[{}u+(i-{}u)*{}u+c];}}",
                    span.first,
                    span.first + span.count,
                    span.page,
                    span.offset,
                    span.first,
                    b.width
                )?;
            }
            code.push_str("return 0u; }\n");
        }
        let load = |name: &str, i: &str, c: u32| {
            format!(
                "load_{}({i},{c}u)",
                sources.iter().position(|n| n == name).unwrap()
            )
        };
        let float = |name: &str, i: &str, c: u32| format!("bitcast<f32>({})", load(name, i, c));
        let vector = |name: &str, i: &str| {
            format!(
                "vec3<f32>({},{},{})",
                float(name, i, 0),
                float(name, i, 1),
                float(name, i, 2)
            )
        };
        let analytic=draw.procedural_points.as_ref().is_some_and(|shape|shape.primitive.analytic());
        let count = if let Some(shape)=&draw.curves {u32::try_from(shape.controls.size()/16)?} else if points && !analytic {point_capacity} else {draw.vertex_count};
        let limits = r.device.limits();
        let bytes = u64::from(count) * if curves { 32 } else { 80 };
        let curve_attribute_bytes = draw.curves.as_ref().map(|_| draw.attributes.size());
        let attributes = curve_attribute_bytes.unwrap_or(u64::from(count) * draw.layout.attribute_stride())
            * if historical_attributes { 2 } else { 1 };
        let limit = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        ensure!(
            bytes <= limit && attributes <= limit,
            crate::gpu_memory::device_limit("computed geometry", format_args!("{bytes} motion bytes and {attributes} attribute bytes"), format_args!("{limit} bytes per binding"), "reduce geometry density or point pool size")
        );
        let topology=draw.exit_geometry.as_deref();
        ensure!(curves || analytic || topology.is_some(),"computed geometry requires retained source topology");
        let placed_points=points && !analytic;
        let point_vertices=if placed_points {
            let mesh=topology.unwrap();
            (mesh.vertices.len() / if mesh.shared_point_shape { 1 } else { mesh.point_centers.len() }) as u32
        } else {0};
        let point_template=placed_points.then(|| {
            let mut words=vec![point_capacity,point_vertices];words.resize(2+point_capacity as usize*10,0);
            for vertex in &topology.unwrap().vertices[..point_vertices as usize] {words.extend(vertex.NORMAL.into_iter().chain(vertex.TEXCOORD_0).map(f32::to_bits));}
            if draw.adaptive_point_lod {
                let template = crate::points::adaptive_template();
                let mut header = [0u32; crate::points::ADAPTIVE_LOD_HEADER_WORDS];
                header[12..18].copy_from_slice(&template.lod_tris);
                header[18..24].copy_from_slice(&template.lod_idx_start);
                header[24..30].copy_from_slice(&template.lod_vtx_start);
                words.extend_from_slice(&header);
                words.resize(words.len() + point_capacity as usize, 0);
            }
            words
        });
        if let Some(template)=&point_template {gpu_memory::storage_binding(&limits,"compact point geometry",template.len() as u64*4, "reduce the point pool size")?;}
        // Point normals come from the immutable sphere. They never read triangle
        // adjacency; constructing it would replicate the shape for every point.
        if !points && !curves {
            let mesh = topology.context("computed mesh requires retained topology")?;
            admit_triangle_incidents(&limits, count, mesh.indices.len() / 3, mesh.vertex_ids.len(),
                if simulated_visual { mesh.vertices.len() } else { 0 })?;
        }
        let mut incidents = vec![Vec::new(); if points || curves {0} else {count as usize}];
        if !points && !curves {
            for tri in topology.unwrap().indices.chunks_exact(3) {
                for &v in tri {
                    incidents[v as usize].extend_from_slice(tri);
                }
            }
        }
        let mut adjacency = Vec::with_capacity(incidents.len() + 1);
        let mut offset = incidents.len() as u32 + 1;
        for v in &incidents {
            adjacency.push(offset);
            offset += v.len() as u32;
        }
        adjacency.push(offset);
        adjacency.extend(incidents.into_iter().flatten());
        // Flat-normal corners keep the authored stream row. Store the gather
        // map beside adjacency so all attributes and incident positions use
        // that identity without adding another GPU binding.
        if placed_points {
            let topology=topology.unwrap();
            adjacency=topology.point_centers.iter().zip(&topology.point_widths).flat_map(|(p,w)|[p[0],p[1],p[2],*w].map(f32::to_bits)).collect();
        }
        let rows = adjacency.len();
        if curves {
            adjacency=draw.curves.as_ref().context("computed curve controls")?.control_mapping.clone();
        } else if !points && topology.is_some_and(|g|!g.vertex_ids.is_empty()) {
            ensure!(
                topology.unwrap().vertex_ids.len() == count as usize,
                "computed vertex identity count mismatch"
            );
            for &id in &topology.unwrap().vertex_ids {
                let row = u32::try_from(id)
                    .context("computed vertex identity exceeds u32 addressing")?;
                ensure!(
                    row < buffers.bindings[&g.attributes["POSITION"]].count,
                    "computed vertex identity exceeds source capacity"
                );
                adjacency.push(row);
            }
            writeln!(
                code,
                "fn source_row(i:u32)->u32 {{return incidents[{rows}u+i];}}"
            )?;
        } else {
            code.push_str("fn source_row(i:u32)->u32 {return i;}\n");
        }
        if simulated_visual {
            let base = adjacency.len();
            for vertex in &topology.context("missing soft visual rest topology")?.vertices {
                adjacency.extend(vertex.POSITION.into_iter().chain(vertex.NORMAL).chain(vertex.TANGENT).map(f32::to_bits));
            }
            writeln!(code, "fn rest_word(i:u32,k:u32)->f32 {{return bitcast<f32>(incidents[{base}u+i*10u+k]);}}")?;
            code.push_str("fn rest_vec(i:u32,k:u32)->vec3<f32> {return vec3<f32>(rest_word(i,k),rest_word(i,k+1u),rest_word(i,k+2u));}\n");
        }
        inputs.extend([
            draw.vertices.clone(),
            draw.attributes.clone(),
            init(
                &r.device,
                "computed vertex incidents",
                bytemuck::cast_slice(&adjacency),
                wgpu::BufferUsages::STORAGE,
            ),
        ]);
        let base = pages.len();
        if historical_attributes {
            writeln!(code,"@group(0) @binding({}) var<storage,read_write> attribute_history:array<u32>;",base+7+usize::from(identities))?;
        }
        if identities {
            writeln!(code,"@group(0) @binding({}) var<storage,read_write> identity:array<atomic<u32>>;",base+7)?;
            code.push_str(crate::row_identity::HASH);
        }

        if placed_points {
            writeln!(code, "@group(0) @binding({}) var<storage,read_write> point_poses:array<vec4<f32>>;", base+7+usize::from(identities)+usize::from(historical_attributes))?;
        }

        for (i, (access, name, ty)) in [
            ("read", "source", "u32"),
            ("read", "source_attributes", "u32"),
            ("read", "incidents", "u32"),
            ("read_write", "vertices", "u32"),
            ("read_write", "endpoints", "u32"),
            ("read_write", "attributes", "u32"),
            ("read_write", "bounds", "atomic<u32>"),
        ]
        .iter()
        .enumerate()
        {
            writeln!(
                code,
                "@group(0) @binding({}) var<storage,{access}> {name}:array<{ty}>;",
                base + i
            )?;
        }
        let storage_limit=crate::pipelines::scalar_storage_limit(&r.device.limits(),r.adapter_info.backend==wgpu::Backend::Metal,0);
        ensure!(
            base + 7 + usize::from(identities) + usize::from(historical_attributes) + usize::from(placed_points) <= storage_limit as usize,
            crate::gpu_memory::device_limit("computed geometry", format_args!("{} storage bindings",base+7+usize::from(identities)+usize::from(historical_attributes)+usize::from(placed_points)), format_args!("{} storage bindings",storage_limit), "reduce geometry attribute buffer inputs")
        );
        code.push_str("fn ordered(v:f32)->u32 {let b=bitcast<u32>(v);return select(b^0x80000000u,~b,(b&0x80000000u)!=0u);}\n");
        let position = &g.attributes["POSITION"];
        writeln!(
            code,
            "fn position(i:u32)->vec3<f32> {{return {};}}",
            vector(position, if curves {"i"} else {"source_row(i)"})
        )?;
        if let Some(velocity) = &point_velocity {
            writeln!(
                code,
                "fn point_position(i:u32,previous:bool)->vec3<f32> {{var p=position(i);let sub_dt=bitcast<f32>(atomicLoad(&bounds[select(BOUNDS_SHUTTER_ELAPSED,BOUNDS_SHUTTER_PREVIOUS_ELAPSED,previous)]));if(sub_dt!=0.) {{let v={};if(finite3(v)) {{p+=v*sub_dt;}}}} return p;}}",
                vector(velocity, "source_row(i)")
            )?;
        } else {
            code.push_str("fn point_position(i:u32,previous:bool)->vec3<f32> {return position(i);}\n");
        }
        if curves {
            writeln!(code,"fn diameter(i:u32)->f32 {{return {};}}",float(g.widths.as_ref().unwrap(),"i",0))?;
            code.push_str(include_str!("curves/positions_changed.wgsl"));
        }
        let capacity = buffers.bindings[position].count;
        let live = g
            .count
            .as_ref()
            .map_or(format!("{capacity}u"), |n| load(n, "0u", 0));
        let stride = draw.layout.attribute_stride() / 4;
        let work_count=if identities {capacity} else {count};
        let groups = work_count.div_ceil(constants::DEFORM_GROUP);
        let width = groups.min(r.device.limits().max_compute_workgroups_per_dimension);
        writeln!(
            code,
            "fn gather(index:u32,previous:bool) {{ if(index>={work_count}u) {{return;}} let live=min({live},{capacity}u); if(index==0u) {{if({live}>{capacity}u) {{atomicOr(&bounds[BOUNDS_FLAGS],BOUNDS_OVER_CAPACITY);}} if(previous) {{atomicStore(&bounds[BOUNDS_PREVIOUS_COUNT],live);}} }}"
        )?;
        if let Some(status) = &g.status {
            writeln!(code,"if(index==0u) {{atomicMax(&bounds[BOUNDS_STATUS],{});}}",load(&status.buffer,"0u",0))?;
        }
        if draw.pulled_points {
            writeln!(code, "if(index==0u && !previous) {{atomicStore(&bounds[BOUNDS_LIVE_POINTS],live);}}")?;
            if !draw.adaptive_point_lod {
                let shape_indices = topology.unwrap().indices.len();
                writeln!(code, "if(index==0u && !previous) {{atomicStore(&bounds[BOUNDS_POINT_VERTICES],live*{shape_indices}u);}}")?;
            }
        }
        if curves {
            code.push_str("var p=curve_control(index);if(!finite4(p) || p.w<0.) {atomicOr(&bounds[BOUNDS_FLAGS],BOUNDS_NONFINITE);p=vec4<f32>(0.);}
");
            code.push_str("let bits=bitcast<vec4<u32>>(p);for(var c=0u;c<4u;c++) {endpoints[index*8u+select(4u,0u,previous)+c]=bits[c];if(!previous) {vertices[index*4u+c]=bits[c];}}
");
            code.push_str("if(!previous) {for(var c=0u;c<3u;c++) {atomicMin(&bounds[BOUNDS_MIN+c],ordered(p[c]-p.w));atomicMax(&bounds[BOUNDS_MAX+c],ordered(p[c]+p.w));}}
");
            let stride=draw.curve_attribute_stride;
            if stride==0 {
                code.push_str("if(!previous && index==0u) {for(var c=0u;c<4u;c++) {attributes[c]=source_attributes[c];}}
");
            } else {
                writeln!(code,"if(index<{capacity}u) {{let row=index;let at=row*{stride}u;")?;
                for (k,name) in std::iter::once("COLOR_0").chain(names.iter().map(String::as_str)).enumerate() {
                    for c in 0..4 {
                        let offset=k*4+c;
                        let value=g.attributes.get(name).filter(|n|c < buffers.bindings[*n].width as usize)
                            .map(|n|load(n,"row",c as u32)).unwrap_or_else(||format!("source_attributes[at+{offset}u]"));
                        writeln!(code,"if(!previous) {{attributes[at+{offset}u]={value};}}")?;
                        if historical_attributes {writeln!(code,"attribute_history[2u*at+select({stride}u,0u,previous)+{offset}u]={value};")?;}
                    }
                }
                code.push_str("}
");
            }
        } else {
        if !identities {code.push_str("let i=index;\n");}
        if identities {code.push_str("let row=index;\n");}
        else if points {
            writeln!(code,"let row=i+{}u;",if analytic {draw.primitive_start} else {0})?;
        } else {
            code.push_str("let row=source_row(i);\n");
        }
        if let Some(ids)=g.ids.as_ref().filter(|_|identities) {
            let id=load(ids,"row",0);let width=float(g.widths.as_ref().unwrap(),"row",0);
            writeln!(code,"if(previous) {{if(row<live) {{let o={pose_base}u+row*5u;let center=point_position(row,true);if(!finite3(center) || !finite_f32({width}) || {width}<0.) {{atomicOr(&bounds[BOUNDS_FLAGS],BOUNDS_NONFINITE);}} atomicStore(&identity[o],{id});atomicStore(&identity[o+1u],bitcast<u32>(center.x));atomicStore(&identity[o+2u],bitcast<u32>(center.y));atomicStore(&identity[o+3u],bitcast<u32>(center.z));atomicStore(&identity[o+4u],bitcast<u32>({width}));}} return;}} var prior_center=point_position(row,false);var prior_width={width};")?;
            let saved = format!("{pose_base}u+(entry-1u)*5u");
            let read = format!("atomicLoad(&identity[{saved}])");
            let found = format!("let o={saved};prior_center=vec3<f32>(bitcast<f32>(atomicLoad(&identity[o+1u])),bitcast<f32>(atomicLoad(&identity[o+2u])),bitcast<f32>(atomicLoad(&identity[o+3u])));prior_width=bitcast<f32>(atomicLoad(&identity[o+4u]));");
            let lookup = crate::row_identity::lookup("identity", 0, id_slots, "atomicLoad(&bounds[BOUNDS_PREVIOUS_COUNT])", &read, &found);
            let other = load(ids,"entry-1u",0);
            let claim = crate::row_identity::claim("identity", id_slots+1, id_slots, "live", &other, "atomicOr(&bounds[BOUNDS_FLAGS],BOUNDS_DUPLICATE_ID);");
            writeln!(code,"if(row<live) {{let id={id};{{{lookup}}}{{{claim}}}}}")?;
        }
        if placed_points {
            let guard="true";
            let diameter=float(g.widths.as_ref().unwrap(), "row", 0);
            writeln!(code,"if({guard}) {{var pose=vec4<f32>(0.); if(row<live) {{let center=point_position(row,previous);let diameter={diameter};if(finite3(center) && finite_f32(diameter) && diameter>=0.) {{pose=vec4<f32>(center,diameter);}}}} if(previous) {{point_poses[row*2u]=pose;}} else {{point_poses[row*2u+1u]=pose;")?;
            if identities {
                code.push_str("point_poses[row*2u]=select(vec4<f32>(0.),vec4<f32>(prior_center,prior_width),row<live);\n");
            } else {
                code.push_str("if(row>=atomicLoad(&bounds[BOUNDS_PREVIOUS_COUNT])) {point_poses[row*2u]=pose;}\n");
            }
            code.push_str("}}\n");
        }
        if identities {
            if analytic {
                let first=draw.primitive_start;
                let end=first+count;
                writeln!(code,"if(row<{first}u || row>={end}u) {{return;}} let i=row-{first}u;")?;
            } else {code.push_str("let i=row;\n");}
        }
        code.push_str("var p=vec3<f32>(0.);var n=vec3<f32>(0.,1.,0.);var t=vec4<f32>(0.);\n");
        if points {
            let shape=topology.map_or(&[][..],|mesh|&mesh.vertices[..point_vertices as usize]);
            let (lo,hi)=if analytic {(-Vec3::ONE,Vec3::ONE)} else {shape.iter().fold((Vec3::splat(f32::INFINITY),Vec3::splat(f32::NEG_INFINITY)),|(lo,hi),v|(lo.min(Vec3::from(v.NORMAL)),hi.max(Vec3::from(v.NORMAL))))};
            let vector=|v:Vec3|format!("vec3<f32>({:?},{:?},{:?})",v.x,v.y,v.z);
            writeln!(code,"if(row<live) {{let diameter={};let center=point_position(row,previous);if(!finite_f32(diameter) || diameter<0. || !finite3(center) || !finite3(center+{}*diameter*0.5) || !finite3(center+{}*diameter*0.5)) {{atomicOr(&bounds[BOUNDS_FLAGS],BOUNDS_NONFINITE);}} else {{p=center;n=vec3<f32>(diameter,0.,0.);}}}}",float(g.widths.as_ref().unwrap(),"row",0),vector(lo),vector(hi))?;
        } else {
            code.push_str("p=position(i);\n");
            if let Some(normal) = g.attributes.get("NORMAL") {
                writeln!(code, "n={};", vector(normal, "row"))?;
            } else if simulated_visual {
                code.push_str(include_str!("soft_visual_frame.wgsl"));
            } else {
                code.push_str("n=vec3<f32>(0.); for(var j=incidents[i];j<incidents[i+1u];j+=3u) {let a=position(incidents[j]);let b=position(incidents[j+1u]);let c=position(incidents[j+2u]);n+=cross(b-a,c-a);} if(dot(n,n)>0.) {n=normalize(n);} else {n=vec3<f32>(0.,1.,0.);}\n");
            }
            if let Some(tangent) = g.attributes.get("TANGENT") {
                writeln!(
                    code,
                    "t=vec4<f32>({},{},{},{});",
                    float(tangent, "row", 0),
                    float(tangent, "row", 1),
                    float(tangent, "row", 2),
                    float(tangent, "row", 3)
                )?;
            }
        }
        code.push_str("if(!finite3(p) || !finite3(n) || !finite4(t)) {atomicOr(&bounds[BOUNDS_FLAGS],BOUNDS_NONFINITE);p=vec3<f32>(0.);n=vec3<f32>(0.,1.,0.);t=vec4<f32>(0.);}\n");
        if placed_points {
            code.push_str("if(previous) {point_poses[row*2u]=vec4<f32>(p,n.x);} else {point_poses[row*2u+1u]=vec4<f32>(p,n.x);\n");
            if !identities {code.push_str("if(row>=atomicLoad(&bounds[BOUNDS_PREVIOUS_COUNT])) {point_poses[row*2u]=vec4<f32>(p,n.x);}\n");}
            code.push_str("}\n");
        }
        if identities {code.push_str("var prior=p; if(row<live) {prior=prior_center;}\n");}
        let position_base=if points && !analytic {2} else {0};
        // Current endpoints occupy the second interleaved record; newly born rows
        // also replace the first, so a dead slot never invents historical motion.
        for (offset, expr) in [
            "p.x", "p.y", "p.z", "n.x", "n.y", "n.z", "t.x", "t.y", "t.z", "t.w",
        ]
        .iter()
        .enumerate()
        {
            writeln!(
                code,
                "if(previous) {{endpoints[i*20u+{offset}u]=bitcast<u32>({expr});}} else {{vertices[{position_base}u+i*10u+{offset}u]=bitcast<u32>({expr});endpoints[i*20u+{}u]=bitcast<u32>({expr});",
                offset + 10
            )?;
            if identities {
                let prior=if offset<3 {format!("prior.{}",["x","y","z"][offset])} else if offset==3 {"prior_width".to_owned()} else {expr.to_string()};
                writeln!(code,"endpoints[i*20u+{offset}u]=bitcast<u32>({prior});")?;
            } else if points {
                writeln!(code,"if(row>=atomicLoad(&bounds[BOUNDS_PREVIOUS_COUNT])) {{endpoints[i*20u+{offset}u]=bitcast<u32>({expr});}}")?;
            }
            code.push_str("}\n");
        }
        let source_attribute=if draw.pulled_points {"0u".to_owned()} else if points && !analytic {format!("i*{point_vertices}u")} else {"i".to_owned()};
        if historical_attributes {
            writeln!(code,"let attribute_at=i*{stride}u*2u+select({stride}u,0u,previous); for(var c=0u;c<{stride}u;c++) {{let value=source_attributes[({source_attribute})*{stride}u+c];attribute_history[attribute_at+c]=value;if(!previous) {{attributes[i*{stride}u+c]=value;}}}}")?;
        } else {
            writeln!(code,"if(previous) {{return;}} for(var c=0u;c<{stride}u;c++) {{attributes[i*{stride}u+c]=source_attributes[({source_attribute})*{stride}u+c];}}")?;
        }
        if points && !analytic {
            if historical_attributes {writeln!(code,"for(var c=0u;c<4u;c++) {{let value=incidents[row*4u+c];attribute_history[attribute_at+c]=value;if(!previous) {{attributes[i*{stride}u+c]=value;}}}}")?;}
            else {writeln!(code,"for(var c=0u;c<4u;c++) {{attributes[i*{stride}u+c]=incidents[row*4u+c];}}")?;}
        }
        let mut columns = vec![
            ("TEXCOORD_0".to_owned(), 3u64, 2u32),
            ("TEXCOORD_1".to_owned(), 5, 2),
            ("COLOR_0".to_owned(), 7, 4),
        ];
        columns.extend(
            names
                .iter()
                .enumerate()
                .map(|(i, n)| (n.clone(), 11 + i as u64 * 4, 4)),
        );
        for (name, offset, dest_width) in columns {
            if let Some(buffer) = g.attributes.get(&name) {
                let source_width = buffers.bindings[buffer].width;
                for c in 0..dest_width {
                    let value = if c < source_width {
                        load(buffer, "row", c)
                    } else if v2::is_color_attribute(&name) && c == 3 {
                        "0x3f800000u".into()
                    } else {
                        "0u".into()
                    };
                    if historical_attributes {
                        let at=offset+u64::from(c);
                        writeln!(code,"if(row<live) {{let value={value};if(!finite_f32(bitcast<f32>(value))) {{atomicOr(&bounds[BOUNDS_FLAGS],BOUNDS_NONFINITE);}} attribute_history[attribute_at+{at}u]=value;if(!previous) {{attributes[i*{stride}u+{at}u]=value;}}}}")?;
                    } else { writeln!(
                        code,
                        "if(row<live) {{ let value={value}; if(!finite_f32(bitcast<f32>(value))) {{atomicOr(&bounds[BOUNDS_FLAGS],BOUNDS_NONFINITE);}} attributes[i*{stride}u+{}u]=value; }}",
                        offset + u64::from(c)
                    )?; }
                }
            }
        }
        // The complete tessellated sphere lies inside center +/- radius. Reduce
        // once per point instead of contending on six atomics for every vertex.
        // Keep the per-vertex finite checks above: finite centers and widths can
        // still overflow during reconstruction.
        let reduction = if points {
            let diameter=float(g.widths.as_ref().unwrap(), "row", 0);
            format!("if(row<live) {{let center=point_position(row,previous);let radius={diameter}*0.5;for(var c=0u;c<3u;c++) {{atomicMin(&bounds[BOUNDS_MIN+c],ordered(max(center[c]-radius,-3.402823466e+38)));atomicMax(&bounds[BOUNDS_MAX+c],ordered(min(center[c]+radius,3.402823466e+38)));}}}}")
        } else {
            "if(row<live) {for(var c=0u;c<3u;c++) {atomicMin(&bounds[BOUNDS_MIN+c],ordered(p[c]));atomicMax(&bounds[BOUNDS_MAX+c],ordered(p[c]));}}".to_owned()
        };
        if analytic {
            code.push_str("if(!previous) {let radius=n.x*0.5;vertices[i*10u+3u]=bitcast<u32>(radius);for(var axis=0u;axis<3u;axis++){vertices[i*10u+4u+axis]=bitcast<u32>(p[axis]-radius);vertices[i*10u+7u+axis]=bitcast<u32>(p[axis]+radius);}}");
        }
        code.push_str(&reduction);
        }

        writeln!(
            code,
            "}}\n@compute @workgroup_size({}) fn current(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32) {{gather((g.y*{width}u+g.x)*{}u+lane,false);}}\n@compute @workgroup_size({}) fn previous(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32) {{gather((g.y*{width}u+g.x)*{}u+lane,true);}}",
            constants::DEFORM_GROUP,
            constants::DEFORM_GROUP,
            constants::DEFORM_GROUP,
            constants::DEFORM_GROUP
        )?;
        if identities {
            let other = format!("atomicLoad(&identity[{pose_base}u+(entry-1u)*5u])");
            let claim = crate::row_identity::claim("identity", 0, id_slots, "atomicLoad(&bounds[BOUNDS_PREVIOUS_COUNT])", &other, "atomicOr(&bounds[BOUNDS_FLAGS],BOUNDS_DUPLICATE_ID);");
            writeln!(code,"@compute @workgroup_size({}) fn map_ids(@builtin(global_invocation_id) g:vec3<u32>) {{let row=g.x;if(row>=atomicLoad(&bounds[BOUNDS_PREVIOUS_COUNT])) {{return;}} let id=atomicLoad(&identity[{pose_base}u+row*5u]);{claim}}}",constants::DEFORM_GROUP)?;
        }
        let mut history_code = code.clone();
        for name in &sources {
            for span in &buffers.bindings[name].spans {
                let page = pages.iter().position(|p| *p == span.page).unwrap();
                let old = format!("return page_{}[{}u+",span.page,span.offset);
                if !history_sources.contains(name) {
                    let expression=format!("{old}(i-{}u)*{}u+c];",span.first,buffers.bindings[name].width);
                    history_code=history_code.replace(&expression,"return 0u;");
                    continue;
                }
                let source=u64::from(span.offset)*4;
                let &(first,destination,_) = history_ranges[page].iter().find(|&&(first,_,size)|source>=first && source<first+size).unwrap();
                let new = format!("return historical_page_{}[{}u+",span.page,(destination+source-first)/4);
                history_code = history_code.replace(&old,&new);
            }
        }
        let history_code = history_code.replace("historical_page_", "page_");
        let history_module = crate::timing::shader_module(&r.device, wgpu::ShaderModuleDescriptor {
            label: Some("historical geometry gather"), source: wgpu::ShaderSource::Wgsl(history_code.into()),
        });
        let module = crate::timing::shader_module(&r.device, wgpu::ShaderModuleDescriptor {
            label: Some("typed geometry gather"),
            source: wgpu::ShaderSource::Wgsl(code.into()),
        });
        // Both entries use the same explicit layout, including otherwise unused streams.
        let entries: Vec<_> = (0..base + 7 + usize::from(identities) + usize::from(historical_attributes) + usize::from(placed_points))
            .map(|i| {
                pipelines::buffer_entry(
                    i as u32,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage {
                        read_only: i < base + 3,
                    },
                )
            })
            .collect();
        let layout = r
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("typed geometry streams"),
                entries: &entries,
            });
        let pl = r
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("typed geometry"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = ["current", "previous"].map(|entry| {
            r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("typed geometry gather"),
                layout: Some(&pl),
                module: if entry == "previous" { &history_module } else { &module },
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: r.compiler.cache(),
            })
        });
        let id_pipeline=identities.then(||r.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label:Some("point identity correspondence"),layout:Some(&pl),module:&module,entry_point:Some("map_ids"),compilation_options:Default::default(),cache:r.compiler.cache(),
        }));
        let position_sources = g
            .attributes
            .get("POSITION")
            .into_iter()
            .chain(point_velocity.iter())
            .chain(g.widths.iter())
            .chain(g.count.iter())
            .chain(g.status.iter().map(|s| &s.buffer))
            .cloned()
            .collect();
        Ok(Self {
            historical_attributes,
            status_message: g.status.as_ref().map(|s| s.message.clone()),
            has_point_velocity: point_velocity.is_some(),
            point_capacity: if placed_points {point_capacity} else {0},
            point_template,
            curve_attribute_bytes,
            point_vertices,
            pipeline,
            inputs,
            count,
            work_count,
            sources,
            position_sources,
            history_ranges,
            history: Default::default(),
            id_pipeline,
            identity_words,
            id_count: if identities {point_capacity} else {0},
        })
    }
}
pub(crate) fn resources(r: &Renderer, s: &InstalledScene) -> Result<Vec<Option<Frame>>> {
    s.computed_geometry
        .iter()
        .enumerate()
        .map(|(i, mesh)| {
            let Some(mesh) = mesh else { return Ok(None) };
            let make = |label, size, usage| {
                gpu_memory::buffer(
                    &r.device,
                    &wgpu::BufferDescriptor {
                        label: Some(label),
                        size,
                        usage,
                        mapped_at_creation: false,
                    },
                )
            };
            let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC;
            let output = if let Some(template)=&mesh.point_template {
                init(&r.device,"compact point geometry",bytemuck::cast_slice(template),usage|wgpu::BufferUsages::COPY_SRC)
            } else {let stride=if mesh.curve_attribute_bytes.is_some() {16} else {40};make("computed vertices",u64::from(mesh.count)*stride,usage|rt::geometry_usage(s.rays.is_some()))};
            let previous = make(
                "computed motion endpoints",
                u64::from(mesh.count) * if mesh.curve_attribute_bytes.is_some() {32} else {80},
                usage,
            );
            let attributes = make(
                "computed surface attributes",
                mesh.curve_attribute_bytes.unwrap_or(u64::from(mesh.count) * s.draws[i].layout.attribute_stride()),
                usage,
            );
            let point_poses=(mesh.point_capacity>0).then(||make("compact point endpoints",u64::from(mesh.point_capacity)*32,wgpu::BufferUsages::STORAGE));
            let previous_attributes=mesh.historical_attributes.then(||make("computed historical attributes",attributes.size()*2,usage));
            let bounds = make(
                "computed bounds",
                Bounds::byte(Bounds::WORDS),
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            );
            let initial = init(
                &r.device,
                "empty computed bounds",
                bytemuck::cast_slice(&Bounds::EMPTY),
                wgpu::BufferUsages::COPY_SRC,
            );
            let identity=(mesh.identity_words>0).then(||make("point identity correspondence",mesh.identity_words*4,wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_DST));
            let buffers: Vec<_> = mesh
                .inputs
                .iter()
                .chain([&output, &previous, &attributes, &bounds])
                .chain(identity.iter())
                .chain(previous_attributes.iter())
                .chain(point_poses.iter())
                .collect();
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| entry(i as u32, b.as_entire_binding()))
                .collect();
            let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("computed geometry snapshot"),
                layout: &mesh.pipeline[0].get_bind_group_layout(0),
                entries: &entries,
            });
            Ok(Some(Frame {
                geometry: EvaluatedGeometry {
                    curves:s.draws[i].curves.as_ref().filter(|_|s.rays.is_some())
                        .map(|c|crate::curves::PosedCurves::new(r,c,&output).map(std::sync::Arc::new)).transpose()?,
                    point_poses,
                    point_domain: mesh.point_template.is_some().then_some((mesh.point_capacity,mesh.point_vertices)),
                    gpu_bounds: Some(bounds.clone()),
                    output: geometry::VertexStream {
                        size: output.size(),
                        buffer: output,
                        offset: 0,
                    },
                    previous_output: geometry::VertexStream {
                        size: previous.size(),
                        buffer: previous,
                        offset: 0,
                    },
                    attributes: Some(attributes),
                    previous_attributes,
                },
                bind,
                bounds,
                published: std::sync::atomic::AtomicBool::new(false),
                initial,
                identity,
                // A new shot allocates new draw outputs. Its previous pose can still
                // come from the same solver. Submission serializes history pruning
                // and gathering, and queued bind groups retain the selected buffers.
                history: if s.compute.as_ref().is_some_and(|compute| compute.has_simulation()) {
                    mesh.history.clone()
                } else { Default::default() },
            }))
        })
        .collect()
}

fn history_buffers(r: &Renderer, mesh: &Mesh) -> Vec<wgpu::Buffer> {
    mesh.history_ranges.iter().map(|ranges| {
        let size = ranges.iter().map(|&(_, _, size)| size).sum::<u64>().max(4);
        gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some("historical geometry columns"), size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }).collect()
}

fn copy_history(mesh: &Mesh, encoder: &mut wgpu::CommandEncoder, buffers: &[wgpu::Buffer]) {
    for (page, (ranges, buffer)) in mesh.history_ranges.iter().zip(buffers).enumerate() {
        for &(source, destination, size) in ranges {
            encoder.copy_buffer_to_buffer(&mesh.inputs[page], source, buffer, destination, size);
        }
    }
}

fn snapshot_sources(r: &Renderer, mesh: &Mesh, frame: &Frame, encoder: &mut wgpu::CommandEncoder, key: compute::ComputeTimeKey) {
    frame.history.lock().unwrap().entry(key).or_insert_with(|| {
        let buffers = history_buffers(r, mesh);
        copy_history(mesh, encoder, &buffers);
        buffers
    });
}

/// Evaluate the union of current and historical requests in scene-time order.
pub(crate) fn prepare_exposure(
    r: &Renderer, s: &InstalledScene, frames: &[Option<Frame>], compute: &compute::Compute,
    samples: &[vork_time::Request], previous: &[vork_time::Request], shutter_open: vork_time::Request,
    placement: bool, retain_checkpoint: bool,
    checkpoint: &mut Option<compute::Checkpoint>,
) -> Result<bool> {
    #[cfg(test)]
    if compute.cursor.lock().unwrap().test_legacy_shutter { return Ok(false); }

    let mut times = samples.iter().chain(previous).map(|time| Ok((time.exact()?, time)))
        .collect::<Result<Vec<_>>>()?;
    times.sort_by(|a, b| a.0.compare(&b.0));
    let canonical = compute.request_key(times.last().unwrap().1)?;
    let keys = samples.iter().map(|time| compute.request_key(time)).collect::<Result<BTreeSet<_>>>()?;
    let placement_keys = previous.iter().filter(|_| placement)
        .map(|time| compute.request_key(time)).collect::<Result<BTreeSet<_>>>()?;
    if !compute.has_exposure_outputs() { return Ok(false); }

    let geometry = frames.iter().zip(&s.computed_geometry)
        .filter_map(|(frame, mesh)| frame.as_ref().zip(mesh.as_ref())).collect::<Vec<_>>();
    // History is needed on either execution path. Reserve the missing buffers
    // before speculative output copies can consume the available device memory.
    let wanted = geometry.iter().map(|(frame, mesh)| {
        let wanted = previous.iter().map(|time| compute.geometry_time_key(&mesh.sources, time))
            .collect::<Result<BTreeSet<_>>>()?;
        let mut history = frame.history.lock().unwrap();
        history.retain(|key, _| wanted.contains(key));
        Ok(wanted)
    }).collect::<Result<Vec<_>>>()?;
    let mut reserved = geometry.iter().zip(wanted).map(|((frame, mesh), wanted)| {
        let history = frame.history.lock().unwrap();
        wanted.into_iter().filter(|key| !history.contains_key(key))
            .map(|key| (key, history_buffers(r, mesh)))
            .collect::<std::collections::BTreeMap<_, _>>()
    }).collect::<Vec<_>>();
    r.errors.check()?;
    let last_tick = canonical.tick;
    let Some(exposure) = compute.allocate_exposure(&keys, &placement_keys, canonical) else { return Ok(false); };

    let mut cursor = compute.cursor.lock().unwrap();
    compute.plan_exposure(&mut cursor, shutter_open, times[0].1, last_tick, retain_checkpoint)?;
    let mut encoder = r.device.create_command_encoder(&Default::default());
    let mut pending = keys;
    pending.extend(placement_keys);
    for (_, time) in times {
        let key = compute.request_key(time)?;
        let current = pending.remove(&key);
        let mut historical = Vec::new();
        for (&(frame, mesh), reserved) in geometry.iter().zip(&mut reserved) {
            let key = compute.geometry_time_key(&mesh.sources, time)?;
            if let Some(buffers) = reserved.remove(&key) {
                historical.push((frame, mesh, key, buffers));
            }
        }
        if !current && historical.is_empty() { continue; }
        let saved = compute.advance_with(&mut encoder, &mut cursor, time, |encoder| {
            let next = r.device.create_command_encoder(&Default::default());
            crate::command_finish::Segments::submit(&r.queue, std::mem::replace(encoder, next));
        })?;
        if checkpoint.is_none() { *checkpoint = saved; }
        if current { compute.save_exposure_sample(&mut encoder, &exposure, &key); }
        for (frame, mesh, key, buffers) in historical {
            copy_history(mesh, &mut encoder, &buffers);
            frame.history.lock().unwrap().insert(key, buffers);
        }
    }
    crate::command_finish::Segments::submit(&r.queue, encoder);
    cursor.exposure = Some(exposure);
    Ok(true)
}

/// Retain only geometry source columns at the exposure's historical times.
/// The submission owner calls this before any current shutter state is consumed.
pub(crate) fn prepare_history(r: &Renderer, s: &InstalledScene, frames: &[Option<Frame>], times: &[vork_time::Request], checkpoint: &mut Option<compute::Checkpoint>) -> Result<()> {
    if !frames.iter().any(Option::is_some) { return Ok(()); }
    let compute = s.compute.as_ref().context("computed geometry schedule")?;
    let mut cursor = compute.cursor.lock().unwrap();
    for (i,frame) in frames.iter().enumerate() {
        let Some(frame) = frame else {continue};
        let mesh = s.computed_geometry[i].as_ref().unwrap();
        let keys: BTreeSet<_> = times.iter().map(|t| compute.geometry_time_key(&mesh.sources,t)).collect::<Result<_>>()?;
        frame.history.lock().unwrap().retain(|key,_| keys.contains(key));
    }
    let mut times=times.iter().map(|t|Ok((t.exact()?,t))).collect::<Result<Vec<_>>>()?;
    times.sort_by(|a,b|a.0.compare(&b.0));times.dedup_by(|a,b|a.0==b.0);
    let mut encoder = r.device.create_command_encoder(&Default::default());
    for (_,time) in times {
        let missing = frames.iter().enumerate().any(|(i,frame)| frame.as_ref().is_some_and(|frame| {
            let mesh = s.computed_geometry[i].as_ref().unwrap();
            !frame.history.lock().unwrap().contains_key(&compute.geometry_time_key(&mesh.sources,time).unwrap())
        }));
        if !missing {continue;}
        let saved = compute.advance_with(&mut encoder,&mut cursor,time,|encoder| {
            let old = std::mem::replace(encoder,r.device.create_command_encoder(&Default::default()));
            crate::command_finish::Segments::submit(&r.queue,old);
        })?;
        if checkpoint.is_none() { *checkpoint = saved; }
        for (i,frame) in frames.iter().enumerate() {
            let Some(frame) = frame else {continue};
            let mesh = s.computed_geometry[i].as_ref().unwrap();
            let key = compute.geometry_time_key(&mesh.sources,time)?;
            snapshot_sources(r,mesh,frame,&mut encoder,key);

        }
    }
    crate::command_finish::Segments::submit(&r.queue,encoder);
    Ok(())
}

pub(crate) fn evaluate(
    r: &Renderer,
    s: &InstalledScene,
    frames: &[Option<Frame>],
    cached: &[Option<(Vec3, Vec3)>],
    changes: &mut values::ChangeTracker,
    time: &vork_time::Request,
    previous: &vork_time::Request,
    checkpoint: &mut Option<compute::Checkpoint>,
) -> Result<Vec<Option<(Vec3, Vec3)>>> {
    if !frames.iter().any(Option::is_some) {
        return Ok(Vec::new());
    }
    let compute = s
        .compute
        .as_ref()
        .context("computed geometry requires a compute schedule")?;
    let mut cursor = compute.cursor.lock().expect("compute cursor poisoned");
    let mut encoder = r
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("computed geometry before visibility"),
        });
    let mut advance =
        |encoder: &mut wgpu::CommandEncoder, cursor: &mut compute::Cursor, t: &vork_time::Request| -> Result<()> {
            // Retain the two generations bracketing each current publication.
            // Previous-frame arithmetic can request the preceding canonical tick
            // at a float boundary. Copies observe only ticks already executing.
            let mut wanted: BTreeSet<_> = cursor.requested.keys().flat_map(|&tick|[tick.saturating_sub(1),tick]).collect();
            for mesh in s.computed_geometry.iter().flatten().filter(|mesh|compute.geometry_uses_simulation_clock(&mesh.sources)) {
                let tick=compute.geometry_time_key(&mesh.sources,t)?.tick;
                wanted.extend([tick.saturating_sub(1),tick]);
            }
            let saved = compute.advance_observing(encoder, cursor, t, |encoder| {
                let next = r.device.create_command_encoder(&Default::default());
                let old = std::mem::replace(encoder, next);
                crate::command_finish::Segments::submit(&r.queue, old);
            }, None, |encoder,tick| {
                if !wanted.contains(&tick) {return;}
                for (i,frame) in frames.iter().enumerate() {
                    let Some(frame)=frame else {continue};
                    let mesh=s.computed_geometry[i].as_ref().unwrap();
                    if compute.geometry_uses_simulation_clock(&mesh.sources) {snapshot_sources(r,mesh,frame,encoder,compute::ComputeTimeKey::nominal(tick,0));}
                }
            })?;
            if checkpoint.is_none() {
                *checkpoint = saved;
            }
            Ok(())
        };
    if cursor.exposure.is_some() {
        compute.select_exposure_sample(&mut encoder, &mut cursor, time, compute::ExposureRead::Geometry)?;
    } else {
        advance(&mut encoder, &mut cursor, time)?;
    }
    for (i,frame) in frames.iter().enumerate() {
        let Some(frame) = frame else {continue};
        let mesh = s.computed_geometry[i].as_ref().unwrap();
        snapshot_sources(r,mesh,frame,&mut encoder,compute.geometry_time_key(&mesh.sources,time)?);
    }
    for (name, version) in &cursor.publications {
        changes.observe_stream(name, *version);
    }
    let mut active = Vec::new();
    let mut receipts=Vec::new();
    let mut sub_dts = Vec::with_capacity(frames.len());
    for (i, frame) in frames.iter().enumerate() {
        let Some(frame) = frame else {
            sub_dts.push((0.0f32, 0.0f32));
            continue;
        };
        let mesh = s.computed_geometry[i].as_ref().unwrap();
        let (cur_sub_dt, prev_sub_dt) = if mesh.has_point_velocity {
            (
                compute.point_shutter_elapsed(&mesh.sources, time)?,
                compute.point_shutter_elapsed(&mesh.sources, previous)?,
            )
        } else {
            (0.0f32, 0.0f32)
        };
        sub_dts.push((cur_sub_dt, prev_sub_dt));
        let mut key = Vec::new();
        for n in &mesh.sources {
            key.extend(changes.stream_version(n).to_le_bytes());
        }
        if compute.varying(&mesh.position_sources) {
            compute.geometry_time_key(&mesh.sources,time)?.append(&mut key);
            compute.geometry_time_key(&mesh.sources,previous)?.append(&mut key);
        }
        if mesh.has_point_velocity {
            key.extend(cur_sub_dt.to_bits().to_le_bytes());
            key.extend(prev_sub_dt.to_bits().to_le_bytes());
        }
        let dirty =
            changes.changed(values::ChangeKey::ComputedGeometry(i), &key) || !frame.published.load(std::sync::atomic::Ordering::Relaxed);
        let mut geometry_key = Vec::new();
        for n in &mesh.position_sources {
            geometry_key.extend(changes.stream_version(n).to_le_bytes());
        }
        if mesh.has_point_velocity {
            geometry_key.extend(cur_sub_dt.to_bits().to_le_bytes());
        }
        changes.changed(values::ChangeKey::ComputedPositions(i), &geometry_key);
        if dirty {
            active.push(i);
            encoder.copy_buffer_to_buffer(&frame.initial, 0, &frame.bounds, 0, frame.initial.size());
            if cur_sub_dt != 0. || prev_sub_dt != 0. {
                let words = [cur_sub_dt.to_bits(), prev_sub_dt.to_bits()];
                let staging = init(
                    &r.device,
                    "point shutter elapsed",
                    bytemuck::cast_slice(&words),
                    wgpu::BufferUsages::COPY_SRC,
                );
                encoder.copy_buffer_to_buffer(
                    &staging,
                    0,
                    &frame.bounds,
                    Bounds::byte(Bounds::SHUTTER_ELAPSED),
                    8,
                );
            }
            if let Some(identity)=&frame.identity {encoder.clear_buffer(identity,0,None);}
        }
    }
    if !active.is_empty() {
        for pose in [1,0] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gather named geometry streams"), timestamp_writes: None,
            });
            for &i in &active {
                let mesh = s.computed_geometry[i].as_ref().unwrap();
                let frame = frames[i].as_ref().unwrap();
                let history = frame.history.lock().unwrap();
                let bind;
                let selected = if pose == 1 {
                    let buffers = history.get(&compute.geometry_time_key(&mesh.sources,previous)?).context("missing planned geometry pose")?;
                    let inputs: Vec<_> = buffers.iter().chain(mesh.inputs[mesh.history_ranges.len()..].iter())
                        .chain([&frame.geometry.output.buffer,&frame.geometry.previous_output.buffer,frame.geometry.attributes.as_ref().unwrap(),&frame.bounds]).chain(frame.identity.iter()).chain(frame.geometry.previous_attributes.iter()).chain(frame.geometry.point_poses.iter()).collect();
                    let entries: Vec<_> = inputs.iter().enumerate().map(|(i,b)| entry(i as u32,b.as_entire_binding())).collect();
                    bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("historical geometry source"), layout: &mesh.pipeline[1].get_bind_group_layout(0), entries: &entries,
                    });
                    &bind
                } else { &frame.bind };
                pass.set_pipeline(&mesh.pipeline[pose]);
                pass.set_bind_group(0, selected, &[]);
                let groups = mesh.work_count.div_ceil(constants::DEFORM_GROUP);
                let width = groups.min(r.device.limits().max_compute_workgroups_per_dimension);
                pass.dispatch_workgroups(width, groups.div_ceil(width), 1);
            }
            drop(pass);
            if pose==1 {
                let mut pass=encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {label:Some("match point identities"),timestamp_writes:None});
                for &i in &active {
                    let mesh=s.computed_geometry[i].as_ref().unwrap();let Some(pipeline)=&mesh.id_pipeline else {continue};
                    pass.set_pipeline(pipeline);pass.set_bind_group(0,&frames[i].as_ref().unwrap().bind,&[]);
                    pass.dispatch_workgroups(mesh.id_count.div_ceil(constants::DEFORM_GROUP),1,1);
                }
            }
        }
        for &i in &active {
            let f = frames[i].as_ref().unwrap();
            let readback=r.device.create_buffer(&wgpu::BufferDescriptor {label:Some("computed geometry validation receipt"),size:4,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
            encoder.copy_buffer_to_buffer(&f.bounds,Bounds::byte(Bounds::FLAGS),&readback,0,4);
            if let Some(message)=&s.computed_geometry[i].as_ref().unwrap().status_message {
                let receipt=r.device.create_buffer(&wgpu::BufferDescriptor {label:Some("solver status receipt"),size:4,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
                encoder.copy_buffer_to_buffer(&f.bounds,Bounds::byte(Bounds::STATUS),&receipt,0,4);
                receipts.push((crate::graph::PublicationDiagnostic::SolverStatus(message.clone()),receipt));
            }
            receipts.push((crate::graph::PublicationDiagnostic::ComputedGeometry,readback));
        }
    }
    // Seeking to the previous pose and back may publish fresh generations. Freeze
    // those revisions now so the next same-time sample can retain this snapshot.
    for (name, version) in &cursor.publications {
        changes.observe_stream(name, *version);
    }
    for &i in &active {
        let mesh = s.computed_geometry[i].as_ref().unwrap();
        let (cur_sub_dt, prev_sub_dt) = sub_dts[i];
        let mut key = Vec::new();
        for n in &mesh.sources {
            key.extend(changes.stream_version(n).to_le_bytes());
        }
        if compute.varying(&mesh.position_sources) {
            compute.geometry_time_key(&mesh.sources,time)?.append(&mut key);
            compute.geometry_time_key(&mesh.sources,previous)?.append(&mut key);
        }
        if mesh.has_point_velocity {
            key.extend(cur_sub_dt.to_bits().to_le_bytes());
            key.extend(prev_sub_dt.to_bits().to_le_bytes());
        }
        changes.changed(values::ChangeKey::ComputedGeometry(i), &key);
        let mut key = Vec::new();
        for n in &mesh.position_sources {
            key.extend(changes.stream_version(n).to_le_bytes());
        }
        if mesh.has_point_velocity {
            key.extend(cur_sub_dt.to_bits().to_le_bytes());
        }
        changes.changed(values::ChangeKey::ComputedPositions(i), &key);
    }
    compute.restore_exposure_canonical(&mut encoder, &mut cursor);
    let submission = crate::command_finish::Segments::submit(&r.queue, encoder);
    drop(cursor);
    r.errors.check()?;
    if !receipts.is_empty() {
        s.transients.publication_checks.lock().unwrap().push((submission,receipts));
    }
    for &i in &active {frames[i].as_ref().unwrap().published.store(true,std::sync::atomic::Ordering::Relaxed);}
    // Unknown CPU bounds disable camera rejection. Shading consumes the reduced
    // GPU bounds below, while containment conservatively retains unknown solids.
    Ok(vec![None;cached.len()])
}

/// Publish reduced bounds after the sample's material uploads. Rest/Generated
/// bounds remain untouched; only the evaluated-bound fields change.
pub(crate) struct BoundsPublication(Vec<(wgpu::ComputePipeline,wgpu::BindGroup,u32,u32)>);
impl BoundsPublication {
    pub(crate) fn new(r:&Renderer,s:&InstalledScene,outputs:&[Option<EvaluatedGeometry>],materials:Option<&materials::FrameMaterials>)->Self {
        let mut jobs=Vec::new();
        for (draw,output) in s.draws.iter().zip(outputs) {
            let Some(bounds)=output.as_ref().and_then(|o|o.gpu_bounds.as_ref()) else {continue};
            let records=&materials.expect("computed geometry material rows").records;
            let addresses:Vec<u32>=draw.instances.clone().map(|object|s.objects[object as usize].metadata[2]+6).collect();
            let count=addresses.len() as u32;
            if count==0 {continue;}
            let width=count.div_ceil(64).min(r.device.limits().max_compute_workgroups_per_dimension);
            let code=r#"
@group(0) @binding(0) var<storage,read> bounds:array<u32>;
@group(0) @binding(1) var<storage,read> addresses:array<u32>;
@group(0) @binding(2) var<storage,read_write> materials:array<u32>;
fn decode(v:u32)->u32 {return select(~v,v^0x80000000u,(v&0x80000000u)!=0u);}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3<u32>) {
    let index=gid.x+gid.y*DISPATCH_WIDTH;
    if(index>=arrayLength(&addresses)) {return;}
    let base=addresses[index];
    for(var c=0u;c<6u;c++) {materials[base+c]=select(decode(bounds[c]),0u,bounds[0]==0xffffffffu);}
    materials[base+6u]=select(bitcast<u32>(1.),0u,bounds[0]==0xffffffffu);
}
"#.replace("DISPATCH_WIDTH",&format!("{}u",width*64));
            let pipeline=crate::compute::pipeline_layout(r,&code,"computed bound publication",&[Some(true),Some(true),Some(false)],"main");
            let addresses=init(&r.device,"computed bound destinations",bytemuck::cast_slice(&addresses),wgpu::BufferUsages::STORAGE);
            let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:Some("computed bound publication"),layout:&pipeline.get_bind_group_layout(0),entries:&[
                entry(0,bounds.as_entire_binding()),entry(1,addresses.as_entire_binding()),entry(2,records.as_entire_binding())]});
            jobs.push((pipeline,bind,count,width));
        }
        Self(jobs)
    }
    pub(crate) fn encode(&self,encoder:&mut wgpu::CommandEncoder) {
        if self.0.is_empty() {return;}
        let mut pass=encoder.begin_compute_pass(&Default::default());
        for (pipeline,bind,count,width) in &self.0 {pass.set_pipeline(pipeline);pass.set_bind_group(0,bind,&[]);pass.dispatch_workgroups(*width,count.div_ceil(64).div_ceil(*width),1);}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    fn scene(points: bool) -> Value {
        let luminance = if points {
            json!({"attribute":"heat"})
        } else {
            json!({"attribute":"TEXCOORD_0","channel":"r"})
        };
        let g = if points {
            json!({"topology":"points","attributes":{"POSITION":"p","COLOR_0":"color","heat":"heat"},"widths":"width","count":"live"})
        } else {
            json!({"attributes":{"POSITION":"p","NORMAL":"normal","TEXCOORD_0":"uv","COLOR_0":"color","heat":"heat"}})
        };
        json!({"version":2,"render":{"resolution":[40,32],"fps":4,"duration":2,"background":[0.02,0.03,0.04]},
            "buffers":{"p":{"type":"vec3","data":[[-8,0,0],[-7,0,0],[-8,1,0]]},
                "normal":{"type":"vec3","data":[[0,0,1],[0,0,1],[0,0,1]]},
                "uv":{"type":"vec2","data":[[0,0],[1,0],[0,1]]},
                "color":{"type":"vec3","data":[[1,1,1],[1,1,1],[1,1,1]]},
                "heat":{"type":"f32","data":[0.5,0.5,0.5]},
                "width":{"type":"f32","data":[0.5,0.5,0.5]},"live":{"type":"u32","data":[3]}},
            "geometry":{"g":g},"materials":{"move":{"program":"move","inputs":{"p":{"buffer":"p"},"color":{"buffer":"color"},"uv":{"buffer":"uv"},"heat":{"buffer":"heat"},"width":{"buffer":"width"},"live":{"buffer":"live"}}},"m":{"double_sided":true,"inputs":{"base_color":{"attribute":"COLOR_0"},"emission_color":{"attribute":"COLOR_0"},"emission_luminance":luminance,"specular_roughness":{"attribute":"heat"}}}},
            "programs":{"move":{"schedule":"frame","dispatch":3,"source":"struct Inputs {}; void compute(ComputeContext ctx, Inputs inputs) {uint i=ctx.id.x;float3 value=i==0u ? float3(-0.8,-0.6,0) : (i==1u ? float3(0.8,-0.6,0) : float3(0,0.8,0));p_store(i,value+float3(ctx.time*0.4,0,0));color_store(i,float3(0.2,0.5,0.8));uv_store(i,float2(0.25,0.75));heat_store(i,0.25);if(i==0u) live_store(0u,ctx.time>=1. ? 0u : (ctx.time>=0.5 ? 1u : 3u));}"}},
            "nodes":[{"type":"mesh","name":"moving","geometry":"g","materials":["m"]},{"type":"camera","name":"camera","translation":[0,0,4]}]})
    }
    fn oracle(mut value: Value, points: bool, time: f32) -> Value {
        value.as_object_mut().unwrap().remove("programs");
        value["materials"].as_object_mut().unwrap().remove("move");
        value["materials"].as_object_mut().unwrap().remove("initialize");
        // Unreferenced stream geometry must not require an installed schedule.
        value["geometry"]["unused"] = json!({"topology":"points","attributes":{"POSITION":"p"},"widths":"width","count":"live"});
        value["buffers"]["p"]["data"] = json!([
            [-0.8 + time * 0.4, -0.6, 0.],
            [0.8 + time * 0.4, -0.6, 0.],
            [time * 0.4, 0.8, 0.]
        ]);
        value["buffers"]["color"]["data"] = json!(vec![[0.2, 0.5, 0.8]; 3]);
        value["buffers"]["uv"]["data"] = json!(vec![[0.25, 0.75]; 3]);
        value["buffers"]["heat"]["data"] = json!([0.25, 0.25, 0.25]);
        if points {
            value["geometry"]["g"]
                .as_object_mut()
                .unwrap()
                .remove("count");
            value["buffers"]["width"]["data"] = json!(if time >= 1. {
                [0., 0., 0.]
            } else if time >= 0.5 {
                [0.5, 0., 0.]
            } else {
                [0.5, 0.5, 0.5]
            });
        }
        value
    }
    fn sphere_material_probe(predicate: &str, computed: bool) -> Result<()> {
        let r = crate::test_renderer()?;
        let mut value = scene(true);
        value["buffers"]["p"]["data"] = json!([[if computed {-4.} else {0.},0.,0.]]);
        value["buffers"]["width"]["data"] = json!([2.]);
        value["geometry"]["g"] = json!({"topology":"points","attributes":{"POSITION":"p"},"widths":"width"});
        let surface = format!("import vork; struct Inputs {{}}; Closure surface(ShadingContext c,Inputs i){{bool good={predicate};return unlit(good ? float3(0,1,0) : float3(1,0,0));}}");
        value["materials"] = json!({"m":{"program":"probe"}});
        value["programs"] = json!({"probe":{"source":surface}});
        if computed {
            value["materials"]["move"] = json!({"program":"move","inputs":{"p":{"buffer":"p"}}});
            value["programs"]["move"] = json!({"schedule":"frame","dispatch":1,
                "source":"struct Inputs {};void compute(ComputeContext c,Inputs i){p_store(0u,float3(0.));}"});
        }
        value["nodes"][1]["material"] = json!({"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.4}});
        value["render"]["resolution"] = json!([8,8]);
        v2::replace_integrator(&mut value,json!({"integrator":"path","samples":1,"denoiser":null}));
        let installed=r.install(v2::from_test_value(value)?,Path::new("."))?;
        let mut frame=installed.create_frame_slot(&r,crate::ReadbackPrecision::Float)?;
        frame.submit(&installed,&r,0.)?;
        let image=frame.collect(&r)?.linear_rgba.unwrap();
        assert!(image.iter().all(|p| p[1]>0.9 && p[0]<0.01), "probe failed: {image:?}");
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang"]
    fn chunked_points_preserve_global_rows_and_live_prefix() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut value = scene(true);
        v2::replace_integrator(&mut value,json!({"integrator":"path","samples":1,"denoiser":null}));
        crate::procedural_points::TEST_CHUNK.set(2);
        let installed = r.install(v2::from_test_value(value)?,Path::new("."));
        crate::procedural_points::TEST_CHUNK.set(u32::MAX);
        let installed=installed?;
        let mut frame=installed.create_frame_slot(&r,Default::default())?;
        for time in [0.,0.5,0.] {
            frame.submit(&installed,&r,time)?;
            frame.collect(&r)?;
            let stream=&frame.deforms[1].as_ref().unwrap().output;
            assert_eq!(stream.size,40,"the last chunk has one row");
            let readback=r.device.create_buffer(&wgpu::BufferDescriptor {
                label:None,size:40,usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::MAP_READ,mapped_at_creation:false
            });
            let mut encoder=r.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&stream.buffer,0,&readback,0,40);
            let submission=r.queue.submit([encoder.finish()]);
            let (tx,rx)=std::sync::mpsc::channel();
            readback.map_async(wgpu::MapMode::Read,..,move |v|{let _=tx.send(v);});
            r.device.poll(wgpu::PollType::Wait {submission_index:Some(submission),timeout:None})?;
            rx.recv()??;
            let mapped=readback.get_mapped_range(..);
            let pose:&[f32]=bytemuck::cast_slice(&mapped);
            let expected=if time==0. {[0.,0.8,0.,0.25]} else {[0.;4]};
            assert_eq!(&pose[..4],&expected);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn translated_point_rest_hit_lies_on_authored_sphere() -> Result<()> {
        sphere_material_probe("abs(length(c.rest_position-float3(-4,0,0))-1.)<.002",true)
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn point_surface_derivatives_match_spherical_chart() -> Result<()> {
        // At the front of a unit sphere, du/dx is -z/(2π(x²+z²))
        // along an object-axis displacement, and dv/dy is -1/(π sqrt(1-y²)).
        sphere_material_probe("abs(abs(c.duv_dx[0].x)-length(c.position_dx.xyz)*.159155)<.001 && abs(abs(c.duv_dy[0].y)-length(c.position_dy.xyz)*.318310)<.001 && length(c.position_dx.xyz)>.01",false)
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn shutter_reserves_history_before_optional_outputs() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut value = scene(false);
        v2::replace_integrator(&mut value, json!({"integrator":"raster","samples":1,
            "fast_gi":null,"reflections":"environment"}));
        let installed = r.install(serde_json::from_value(value)?, Path::new("."))?;
        let compute = installed.compute.as_ref().unwrap();
        let samples = [0.5_f32.into(), 0.75_f32.into()];
        let previous = [0_f32.into(), 0.25_f32.into()];

        let frames = resources(&r, &installed)?;
        let mut checkpoint = None;
        assert!(prepare_exposure(&r, &installed, &frames, compute, &samples, &previous, samples[0].clone(), false, true, &mut checkpoint)?);
        let (optional, required) = (
            compute.cursor.lock().unwrap().test_exposure_bytes(),
            frames.iter().flatten().flat_map(|frame| {
                frame.history.lock().unwrap().values().flatten().map(wgpu::Buffer::size).collect::<Vec<_>>()
            }).sum::<u64>(),
        );
        compute.cursor.lock().unwrap().exposure = None;
        r.wait(None)?;
        drop(frames);
        assert!(optional > 0 && required > 0);
        let capacity = optional.max(required);

        let frames = resources(&r, &installed)?;
        let (status, budget) = gpu_memory::test_exposure_budget(capacity, || {
            prepare_exposure(&r, &installed, &frames, compute, &samples, &previous, samples[0].clone(), false, true, &mut checkpoint)
        });
        eprintln!("capacity={capacity}, optional={optional}, required={required}, refused_optional={}, overcommitted_history={}",
            budget.refused_optional, budget.overcommitted_history);
        assert_eq!(budget.overcommitted_history, 0);
        assert!(budget.refused_optional > 0);
        assert!(!status?);
        prepare_history(&r, &installed, &frames, &previous, &mut checkpoint)?;
        r.errors.check()
    }

    #[test]
    #[ignore = "requires GPU and pinned Slang"]
    fn frame_producer_keeps_exact_shutter_poses_across_a_frame_boundary() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut value = scene(false);
        value["programs"]["move"]["source"] = json!("struct Inputs {}; void compute(ComputeContext c,Inputs i) {uint k=c.id.x;float3 v=k==0u ? float3(-.8,-.6,0) : (k==1u ? float3(.8,-.6,0) : float3(0,.8,0));p_store(k,v+float3(c.frame<4u ? 0. : 8.,0.,0.));}");
        value["materials"]["m"] = json!({"inputs":{"emission_color":[1,1,1],"emission_luminance":1}});
        v2::replace_integrator(&mut value, json!({"integrator":"raster","samples":1,"fast_gi":null,"reflections":"environment"}));
        let s = r.install(serde_json::from_value(value)?, Path::new("."))?;
        let mut slot = s.create_frame_slot(&r, Default::default())?;
        let before = vork_time::Request::Authored("999999999/1000000000".parse()?);
        let after = vork_time::Request::Authored("1000000001/1000000000".parse()?);
        assert_eq!(before.numeric()?, after.numeric()?);
        let compute = s.compute.as_ref().unwrap();
        assert!(compute.request_key(&after)? != compute.request_key(&1_f32.into())?);
        let outputs = ReadbackOutputs { color:true, ..Default::default() };
        slot.submit_outputs(&s,&r,&before,outputs)?;
        let visible = slot.collect(&r)?.rgba;
        slot.submit_outputs(&s,&r,&after,outputs)?;
        let absent = slot.collect(&r)?.rgba;
        let center = 4*(16*40+20);
        assert!(visible[center].saturating_sub(absent[center]) > 30);
        slot.submit_outputs(&s,&r,&before,outputs)?;
        assert_eq!(slot.collect(&r)?.rgba[center],visible[center]);
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn centred_shutter_reuses_stateful_frame_outputs() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut value = scene(true);
        value["geometry"]["g"].as_object_mut().unwrap().remove("count");
        value["render"]["duration"] = json!(14);
        value["render"]["motion_blur"] = json!({"shutter": 1});
        let rest = [[-0.75, -0.625, 0.], [0.75, -0.625, 0.], [0., 0.75, 0.]];
        value["buffers"]["p"]["data"] = json!(rest);
        value["materials"]["m"] = json!({"double_sided": true,
            "inputs": {"emission_color": [1, 1, 1], "emission_luminance": 1}});
        value["materials"]["move"]["inputs"] = json!({"p": {"buffer": "p"}});
        value["programs"]["move"]["source"] = json!(r#"
struct Inputs {};
void compute(ComputeContext c, Inputs i) {
    uint row = c.id.x;
    float dx = c.frame < 48u ? 0.0078125 : 0.25;
    p_store(row, p_load(row) + float3(dx, 0, 0));
}
"#);
        // Advance an independent reference in frame order and publish those
        // baked positions through the same point gather and motion passes.
        let mut baked = value.clone();
        let mut positions = Vec::new();
        let mut x = 0.;
        for frame in 0..50 {
            x += if frame < 48 { 1. / 128. } else { 0.25 };
            positions.extend(rest.map(|[px, py, pz]| [px + x, py, pz]));
        }
        baked["buffers"]["baked"] = json!({"type": "vec3", "data": positions});
        baked["materials"]["move"]["inputs"]["baked"] = json!({"buffer": "baked"});
        baked["programs"]["move"]["source"] = json!(r#"
struct Inputs {};
void compute(ComputeContext c, Inputs i) {
    uint row = c.id.x;
    p_store(row, baked_load(min(c.frame, 49u) * 3u + row));
}
"#);
        let render = |source: &Value, strata, legacy| -> Result<(FrameOutput, u64)> {
            let mut source = source.clone();
            v2::replace_integrator(&mut source, json!({"integrator": "path", "samples": strata,
                "denoiser": null}));
            let installed = r.install(serde_json::from_value(source)?, Path::new("."))?;
            if let Some(compute) = &installed.compute {
                compute.cursor.lock().unwrap().test_legacy_shutter = legacy;
            }
            let mut slot = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
            let outputs = ReadbackOutputs { float: FloatOutputs { color: true, motion: true,
                ..Default::default() }, ..Default::default() };
            slot.submit_outputs(&installed, &r, vork_time::Request::Frame(48, installed.render.fps), outputs)?;
            let output = slot.collect(&r)?;
            let dispatches = installed.compute.as_ref().map_or(0, |compute|
                compute.cursor.lock().unwrap().frame_dispatches);
            Ok((output, dispatches))
        };
        for strata in [8, 64] {
            let (actual, dispatches) = render(&value, strata, false)?;
            let (baseline, baseline_dispatches) = render(&value, strata, true)?;
            let (expected, _) = render(&baked, strata, true)?;
            eprintln!("{strata} strata: {baseline_dispatches} -> {dispatches} frame dispatches");
            assert_eq!(dispatches, 49, "advance once through producer frames 0 through 48");
            assert!(baseline_dispatches > dispatches);
            let actual_color = actual.linear_rgba.as_ref().unwrap();
            let baseline_color = baseline.linear_rgba.as_ref().unwrap();
            let expected_color = expected.linear_rgba.as_ref().unwrap();
            eprintln!("comparing retained and replayed shutter samples");
            crate::test_linear::assert_linear_eq(actual_color, baseline_color);
            eprintln!("comparing retained shutter samples with baked chronological positions");
            crate::test_linear::assert_linear_eq(actual_color, expected_color);
            let motion = actual.motion_f32.unwrap();
            let reference_motion = expected.motion_f32.unwrap();
            assert!(reference_motion.iter().any(|[x, _]| x.abs() > 0.01),
                "the reference must exercise the frame-48 motion endpoint");
            assert!(motion.iter().zip(reference_motion).all(|(a, b)|
                (a[0] - b[0]).abs().max((a[1] - b[1]).abs()) < 1e-4),
                "motion must use the chronological current and previous poses");
        }

        // Verify each held value independently inside its producer frame.
        value["render"].as_object_mut().unwrap().remove("motion_blur");
        baked["render"].as_object_mut().unwrap().remove("motion_blur");
        v2::replace_integrator(&mut value, json!({"integrator": "path", "samples": 8, "denoiser": null}));
        v2::replace_integrator(&mut baked, json!({"integrator": "path", "samples": 8, "denoiser": null}));
        let computed = r.install(serde_json::from_value(value)?, Path::new("."))?;
        let reference = r.install(serde_json::from_value(baked)?, Path::new("."))?;
        let mut slot = computed.create_frame_slot(&r, ReadbackPrecision::Float)?;
        let mut oracle = reference.create_frame_slot(&r, ReadbackPrecision::Float)?;
        let mut before = None;
        let outputs = ReadbackOutputs { float: FloatOutputs { color: true, ..Default::default() },
            ..Default::default() };
        for time in [11.9375, 12.0625] {
            slot.submit_outputs(&computed, &r, time, outputs)?;
            oracle.submit_outputs(&reference, &r, time, outputs)?;
            let actual = slot.collect(&r)?.linear_rgba.unwrap();
            let expected = oracle.collect(&r)?.linear_rgba.unwrap();
            crate::test_linear::assert_linear_eq(&actual, &expected);
            if let Some(before) = &before { assert_ne!(before, &actual); }
            before = Some(actual);
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires GPU and pinned Slang"]
    fn curve_frame_producer_matches_authored_subframe_after_seek() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut value = scene(false);
        let rest = [[-0.8_f32, -0.5, 0.], [-0.4, 0.4, 0.], [0., 0.6, 0.]];
        value["buffers"]["p"]["data"] = json!(rest);
        value["buffers"]["rest"] = value["buffers"]["p"].clone();
        value["buffers"]["strands"] = json!({"type":"u32","data":[3]});
        value["geometry"]["g"] = json!({"topology":"curves","attributes":{"POSITION":"p"},
            "widths":"width","curve_vertex_counts":"strands"});
        value["materials"]["m"] = json!({"inputs":{"emission_color":[0.9,0.4,0.1],"emission_luminance":1}});
        value["programs"]["move"] = json!({"source":"struct Inputs {}; void compute(ComputeContext c,Inputs i){uint k=c.id.x;p_store(k,rest_load(k)+float3(c.time,0,0));}",
            "schedule":"frame","dispatch":3});
        value["materials"]["move"] = serde_json::json!({"program":"move","inputs":{"p":{"buffer":"p"},"rest":{"buffer":"rest"}}});
        v2::replace_integrator(&mut value, json!({"integrator":"raster","samples":1,"fast_gi":null,"reflections":"environment"}));
        let mut physical = value.clone();
        v2::replace_integrator(&mut physical, json!({"integrator":"path","samples":1,"denoiser":null}));
        physical["materials"]["m"] = json!({"program":"std/hair"});
        let physical = r.install(serde_json::from_value(physical)?, Path::new("."))?;
        assert!(physical.fibre.is_none());
        assert!(physical.plan.draws.iter().any(|d| d.hair));
        assert!(physical.draws.iter().any(|d| d.curves.is_some()));
        assert!(physical.objects.iter().any(|o| o.material_index[1] == vork_slang::registry::PRIMITIVE_ID_STRAND));
        assert!(physical.objects.iter().all(|o| o.material_index[2] == 0));
        let mut physical_slot = physical.create_frame_slot(&r, Default::default())?;
        assert!(physical_slot.deforms.iter().flatten().any(|d| d.curves.is_some()));
        physical_slot.submit(&physical, &r, 0.125)?;
        assert!(!physical_slot.collect(&r)?.rgba.is_empty());
        let moving = r.install(serde_json::from_value(value.clone())?, Path::new("."))?;
        let mut slot = moving.create_frame_slot(&r, Default::default())?;
        value.as_object_mut().unwrap().remove("programs");
        value["materials"].as_object_mut().unwrap().remove("move");
        let mut first_pose = None;
        for time in [0.125, 0.1875, 1.0, 0.125] {
            value["buffers"]["p"]["data"] = json!(rest.map(|[x,y,z]| [x+time,y,z]));
            let authored = r.install(serde_json::from_value(value.clone())?, Path::new("."))?;
            let mut reference = authored.create_frame_slot(&r, Default::default())?;
            reference.submit(&authored, &r, time)?;
            slot.submit(&moving, &r, time)?;
            let expected = reference.collect(&r)?;
            let result = slot.collect(&r)?;
            if time == 1.0 {
                ensure!(first_pose.as_ref() != Some(&expected.rgba), "authored motion must be visible");
            } else if first_pose.is_none() {
                first_pose = Some(expected.rgba.clone());
            }
            let difference: u64 = expected.rgba.iter().zip(&result.rgba)
                .map(|(a,b)| u64::from(a.abs_diff(*b))).sum();
            ensure!(difference < result.rgba.len() as u64, "curve translation at {time}: total byte difference {difference}");
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn computed_mesh_and_live_points_match_authored_raster_and_rays() -> Result<()> {
        let r = crate::test_renderer()?;
        let rays = r
            .device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY | crate::rt::HIT_BUFFER_FEATURES);
        for settings in [
            json!({"integrator":"raster","samples":2,"shadow_method":"ray","reflections":"environment","fast_gi":null}),
            json!({"integrator":"raster","samples":2,"shadow_method":"ray","reflections":"ray","fast_gi":{"method":"ray"}}),
            json!({"integrator":"path","samples":4,"denoiser":null}),
        ] {
            if (settings["integrator"] == "path" || settings["shadow_method"] == "ray") && !rays {
                continue;
            }
            for points in [false, true] {
                let mut value = scene(points);
                v2::replace_integrator(&mut value, settings.clone());
                let installed =
                    r.install(serde_json::from_value(value.clone())?, Path::new("."))?;
                let mut slot = installed.create_frame_slot(&r, Default::default())?;
                if points {
                    let geometry=slot.deforms[0].as_ref().unwrap();
                    if settings["integrator"]=="path" {
                        assert!(geometry.point_poses.is_none());
                        assert!(geometry.point_domain.is_none());
                        assert_eq!(geometry.output.size,3*40);
                        assert_eq!(installed.rays.as_ref().unwrap().instances.len(),1);
                    } else {
                        assert_eq!(geometry.point_poses.as_ref().unwrap().size(),3*32);
                        let (capacity,shape_vertices)=geometry.point_domain.unwrap();
                        let adaptive_words = if installed.draws[0].adaptive_point_lod {
                            crate::points::ADAPTIVE_LOD_HEADER_WORDS as u64 + u64::from(capacity)
                        } else { 0 };
                        assert_eq!(geometry.output.size,(2+u64::from(capacity)*10+u64::from(shape_vertices)*5+adaptive_words)*4);
                        assert_eq!(installed.rays.as_ref().unwrap().instances.len(),3);
                    }
                    assert_eq!(geometry.previous_output.size,3*80);
                }
                // Computed-only geometry must complete with diagnostic query
                // resolves enabled, including retained and backward requests.
                slot.profile = true;
                for time in [0., 0.5, 1., 0.25, 0.] {
                    let expected = r.install(
                        serde_json::from_value(oracle(value.clone(), points, time))?,
                        Path::new("."),
                    )?;
                    if points {if let Some(rays)=&expected.rays {assert_eq!(rays.instances.len(),if settings["integrator"]=="path" {1} else {3});}}
                    let mut reference = expected.create_frame_slot(&r, Default::default())?;
                    slot.submit(&installed, &r, time)?;
                    reference.submit(&expected, &r, time)?;
                    let actual = slot.collect(&r)?;
                    let expected = reference.collect(&r)?;
                    let error = actual
                        .rgba
                        .iter()
                        .zip(&expected.rgba)
                        .map(|(a, b)| a.abs_diff(*b) as u64)
                        .sum::<u64>() as f64
                        / actual.rgba.len() as f64;
                    ensure!(
                        error < 1.5,
                        "computed {points} at {time}, {settings}: mean byte error {error}"
                    );
                    assert!(slot.geometry_bounds[0].is_none(), "computed bounds must remain GPU-resident");
                }
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn simulation_geometry_holds_subframes_and_replays() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut value = scene(false);
        value["programs"]["move"]["schedule"] = json!("simulation");
        value["programs"]["initialize"] = value["programs"]["move"].clone();
        value["materials"]["initialize"] = value["materials"]["move"].clone();
        value["materials"]["initialize"]["program"] = json!("initialize");
        value["simulation"] = json!({"t0":0,"dt":0.125,"seed":0,"state":["p","color","uv","heat","width","live"],"init":["initialize"],"steps":["move"]});
        v2::replace_integrator(
            &mut value,
            json!({"integrator":"raster","samples":1,"fast_gi":null,"reflections":"environment"}),
        );
        let s = r.install(serde_json::from_value(value.clone())?, Path::new("."))?;
        let mut f = s.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        for time in [0.25f32, 0.24, 0.375, 0., 0.25] {
            let state_time = ((time / 0.125).floor() - 1.).max(0.) * 0.125;
            let mut authored = oracle(value.clone(), false, state_time);
            authored.as_object_mut().unwrap().remove("simulation");
            let expected = r.install(serde_json::from_value(authored)?, Path::new("."))?;
            let mut reference = expected.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
            f.submit(&s, &r, time)?;
            reference.submit(&expected, &r, time)?;
            crate::test_linear::assert_linear_eq(f.collect(&r)?.linear_rgba.as_ref().unwrap(),reference.collect(&r)?.linear_rgba.as_ref().unwrap());
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn point_identities_preserve_motion_through_death_compaction_and_rebirth() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut value=scene(true);
        value["buffers"]["identity"]=json!({"type":"u32","data":[10,20,30]});
        value["geometry"]["g"]["ids"]=json!("identity");
        value["materials"]["move"]["inputs"]["identity"]=json!({"buffer":"identity"});
        value["programs"]["move"]["source"]=json!(r#"
struct Inputs {};
void compute(ComputeContext ctx,Inputs inputs) {
 uint i=ctx.id.x;float t=ctx.time;uint id;
 if(t<.125) id=i==0u ? 10u : (i==1u ? 20u : 30u);
 else if(t<.375) id=i==0u ? 20u : 30u;
 else id=i==0u ? (t<.625 ? 40u : 50u) : (i==1u ? 20u : 30u);
 float3 p=id==20u ? float3(.65,-.5,0.) : (id==30u ? float3(0.,.6,0.) : (id==50u ? float3(0.,-.5,0.) : float3(-.65,-.5,0.)));
 p_store(i,p);identity_store(i,id);
 if(i==0u) live_store(0u,t>=.125 && t<.375 ? 2u : 3u);
}
"#);
        v2::replace_integrator(&mut value,json!({"integrator":"raster","samples":1,"fast_gi":null,"reflections":"environment"}));
        let s=r.install(serde_json::from_value(value.clone())?,Path::new("."))?;
        let mut frame=s.create_frame_slot(&r,ReadbackPrecision::Float)?;
        for time in [0.,0.25,0.5,0.75] {
            frame.submit_outputs(&s,&r,time,ReadbackOutputs {float:FloatOutputs {color:true,motion:true,..Default::default()},..Default::default()})?;
            let output=frame.collect(&r)?;
            assert!(output.linear_rgba.as_ref().unwrap().iter().any(|p|p[0]>0.1),"no point reached the motion oracle");
            assert!(output.motion_f32.unwrap().iter().flatten().all(|v|v.abs()<1e-4),"stationary survivor or newborn acquired motion at {time}");
        }
        // Duplicate IDs in the current prefix must also reject, even when the
        // previous prefix was valid and every point has finite geometry.
        value["programs"]["move"]["source"]=value["programs"]["move"]["source"].as_str().unwrap().replace("identity_store(i,id);","identity_store(i,ctx.time>=.125 ? 20u : id);").into();
        let s=r.install(serde_json::from_value(value)?,Path::new("."))?;
        let mut frame=s.create_frame_slot(&r,Default::default())?;
        frame.submit(&s,&r,0.25)?;
        let error=frame.collect(&r).err().context("duplicate current point identities were admitted")?;
        assert!(format!("{error:#}").contains("duplicate point identities"));
        Ok(())
    }
    #[test]
    #[ignore = "requires GPU and pinned Slang"]
    fn late_blurred_frame_reuses_the_previous_solver_prefix() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut value = scene(false);
        value["render"]["fps"] = json!(8);
        value["render"]["duration"] = json!(4);
        value["programs"]["move"]["schedule"] = json!("simulation");
        value["programs"]["initialize"] = value["programs"]["move"].clone();
        value["materials"]["initialize"] = value["materials"]["move"].clone();
        value["materials"]["initialize"]["program"] = json!("initialize");
        value["simulation"] = json!({"t0":0,"dt":0.03125,"seed":0,
            "state":["p","color","uv","heat","width","live"],"init":["initialize"],"steps":["move"]});
        v2::replace_integrator(&mut value, json!({"integrator":"raster","samples":1,
            "fast_gi":null,"reflections":"environment"}));
        let samples = |tick: u32| [tick, tick + 2].map(|i| vork_time::Request::Numeric(i as f32 / 32.));
        let mut retry_ticks = Vec::new();
        for starts in [&[95, 95, 95, 99][..], &[118, 95, 95][..]] {
            // A fresh installation prevents the forward test from supplying
            // an older checkpoint to the backward seek from tick 120.
            let installed = r.install(serde_json::from_value(value.clone())?, Path::new("."))?;
            let compute = installed.compute.as_ref().unwrap();
            let mut checkpoint = None;
            for (index, &start) in starts.iter().enumerate() {
                let frames = resources(&r, &installed)?;
                let before = compute.cursor.lock().unwrap().replay_ticks;
                assert!(prepare_exposure(&r, &installed, &frames, compute, &samples(start),
                    &samples(start - 4), ((start - 1) as f32 / 32.).into(), true, true, &mut checkpoint)?);
                let mut cursor = compute.cursor.lock().unwrap();
                cursor.exposure = None;
                let ticks = cursor.replay_ticks - before;
                if index == 2 {
                    retry_ticks.push(ticks);
                }
                if index > 0 && starts[0] == 95 {
                    anyhow::ensure!(ticks <= 8, "late blurred frame ran {ticks} ticks for a four-tick frame");
                }
            }
        }
        // Both retries should restore history tick 91 and reuse shutter-open
        // tick 94 on the way to the last sample at tick 97.
        assert_eq!(retry_ticks[0], retry_ticks[1],
            "retry replay ticks after forward and backward seeks");
        r.wait(None)?;
        r.errors.check()
    }

    #[test]
    #[ignore = "requires GPU and pinned Slang"]
    fn final_blurred_exposure_retains_no_resident_checkpoint_and_releases_predecessor() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut value = scene(false);
        value["render"]["fps"] = json!(8);
        value["render"]["duration"] = json!(4);
        value["programs"]["move"]["schedule"] = json!("simulation");
        value["programs"]["initialize"] = value["programs"]["move"].clone();
        value["materials"]["initialize"] = value["materials"]["move"].clone();
        value["materials"]["initialize"]["program"] = json!("initialize");
        value["simulation"] = json!({"t0":0,"dt":0.03125,"seed":0,
            "state":["p","color","uv","heat","width","live"],"init":["initialize"],"steps":["move"]});
        v2::replace_integrator(&mut value, json!({"integrator":"raster","samples":1,
            "fast_gi":null,"reflections":"environment"}));
        let samples = |tick: u32| [tick, tick + 2].map(|i| vork_time::Request::Numeric(i as f32 / 32.));

        // One-shot frame at tick 0 allocates and retains no resident checkpoint.
        let installed = r.install(serde_json::from_value(value.clone())?, Path::new("."))?;
        let compute = installed.compute.as_ref().unwrap();
        let frames = resources(&r, &installed)?;
        let mut checkpoint = None;
        let (prepared, allocations) = gpu_memory::test_buffer_allocations(|| {
            prepare_exposure(&r, &installed, &frames, compute, &samples(4), &samples(0),
                (3.0_f32 / 32.).into(), true, false, &mut checkpoint)
        });
        assert!(prepared?);
        assert!(!allocations.iter().any(|label| label == "resident simulation checkpoint"),
            "tick-0 one-shot exposure allocated an unread resident checkpoint: {allocations:?}");
        {
            let mut cursor = compute.cursor.lock().unwrap();
            assert_eq!(cursor.test_resident_count(), 0, "tick-0 one-shot exposure must not retain resident checkpoints");
            cursor.exposure = None;
        }

        // One-shot late frame keeps only its history prefix while in flight so a
        // FrameRedo retry does not replay from tick 0, then releases it on acceptance.
        let installed = r.install(serde_json::from_value(value.clone())?, Path::new("."))?;
        let compute = installed.compute.as_ref().unwrap();
        let frames = resources(&r, &installed)?;
        let mut checkpoint = None;
        {
            let _guard = compute::ExposureGuard::new(compute, &r.queue);
            assert!(prepare_exposure(&r, &installed, &frames, compute, &samples(95), &samples(91),
                (94.0_f32 / 32.).into(), true, false, &mut checkpoint)?);
        }
        let frames = resources(&r, &installed)?;
        let before = compute.cursor.lock().unwrap().replay_ticks;
        {
            let _guard = compute::ExposureGuard::new(compute, &r.queue);
            assert!(prepare_exposure(&r, &installed, &frames, compute, &samples(95), &samples(91),
                (94.0_f32 / 32.).into(), true, false, &mut checkpoint)?);
        }
        {
            let ticks = compute.cursor.lock().unwrap().replay_ticks - before;
            anyhow::ensure!(ticks <= 8, "retried late one-shot frame ran {ticks} ticks instead of restoring history");
        }
        compute.release_resident_checkpoints();
        assert_eq!(compute.cursor.lock().unwrap().test_resident_count(), 0,
            "accepted late one-shot exposure must release its retry checkpoint");

        // A preceding frame retains its shutter-open checkpoint; consuming shutter
        // samples during an active exposure must not clear it. The final clip frame
        // allocates no new resident checkpoint, keeps the predecessor checkpoint
        // alive across a FrameRedo retry, and releases it on acceptance.
        let installed = r.install(serde_json::from_value(value)?, Path::new("."))?;
        let compute = installed.compute.as_ref().unwrap();
        let mut checkpoint = None;
        let frames = resources(&r, &installed)?;
        {
            let _guard = compute::ExposureGuard::new(compute, &r.queue);
            assert!(prepare_exposure(&r, &installed, &frames, compute, &samples(95), &samples(91),
                (95.0_f32 / 32.).into(), true, true, &mut checkpoint)?);
            let mut cursor = compute.cursor.lock().unwrap();
            for sample in samples(95) {
                compute.consume_request(&mut cursor, sample)?;
            }
        }
        assert!(compute.cursor.lock().unwrap().test_resident_count() > 0,
            "non-final exposure must keep its shutter-open checkpoint even when a sample matches shutter open");
        let frames = resources(&r, &installed)?;
        let before = compute.cursor.lock().unwrap().replay_ticks;
        let (prepared, allocations) = gpu_memory::test_buffer_allocations(|| {
            let _guard = compute::ExposureGuard::new(compute, &r.queue);
            prepare_exposure(&r, &installed, &frames, compute, &samples(99), &samples(95),
                (98.0_f32 / 32.).into(), true, false, &mut checkpoint)
        });
        assert!(prepared?);
        assert!(!allocations.iter().any(|label| label == "resident simulation checkpoint"),
            "final advancing exposure allocated a new resident checkpoint: {allocations:?}");
        {
            let ticks = compute.cursor.lock().unwrap().replay_ticks - before;
            anyhow::ensure!(ticks <= 8, "final frame ran {ticks} ticks instead of restoring predecessor checkpoint");
        }
        let frames = resources(&r, &installed)?;
        let before_retry = compute.cursor.lock().unwrap().replay_ticks;
        {
            let _guard = compute::ExposureGuard::new(compute, &r.queue);
            assert!(prepare_exposure(&r, &installed, &frames, compute, &samples(99), &samples(95),
                (98.0_f32 / 32.).into(), true, false, &mut checkpoint)?);
        }
        {
            let ticks = compute.cursor.lock().unwrap().replay_ticks - before_retry;
            anyhow::ensure!(ticks <= 8, "retried final clip frame ran {ticks} ticks instead of reusing predecessor checkpoint");
        }
        compute.release_resident_checkpoints();
        assert_eq!(compute.cursor.lock().unwrap().test_resident_count(), 0,
            "accepted final clip exposure must release predecessor resident checkpoint");
        r.wait(None)?;
        r.errors.check()
    }

    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn historical_columns_exclude_scratch_and_do_not_replay_previous_poses() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut value=scene(false);
        value["buffers"]["padding"]=json!({"type":"u32","dims":[65536,1,1]});
        value["materials"]["move"]["inputs"]["padding"]=json!({"buffer":"padding"});
        value["programs"]["move"]["schedule"]=json!("simulation");
        value["programs"]["initialize"]=value["programs"]["move"].clone();
        value["materials"]["initialize"]=value["materials"]["move"].clone();
        value["materials"]["initialize"]["program"]=json!("initialize");
        value["simulation"]=json!({"t0":0,"dt":0.125,"seed":0,"state":["p","color","uv","heat","width","live","padding"],"init":["initialize"],"steps":["move"]});
        v2::replace_integrator(&mut value,json!({"integrator":"raster","samples":1,"fast_gi":null,"reflections":"environment"}));
        let s=r.install(serde_json::from_value(value)?,Path::new("."))?;
        let frames=resources(&r,&s)?;let mut checkpoint=None;
        prepare_history(&r,&s,&frames,&[0_f32.into(),0.125_f32.into(),0.25_f32.into()],&mut checkpoint)?;
        for mesh in s.computed_geometry.iter().flatten() {
            assert_eq!(mesh.history_ranges.iter().flatten().map(|&(_,_,size)|size).sum::<u64>(),72,"history should retain only three positions and normals");
        }
        for frame in frames.iter().flatten() {
            let history=frame.history.lock().unwrap();
            assert_eq!(history.len(),3);
            assert!(history.values().all(|pages|pages.iter().map(wgpu::Buffer::size).sum::<u64>()<1024),"unrelated scratch leaked into geometry snapshots");
        }
        let compute=s.compute.as_ref().unwrap();
        let before=compute.cursor.lock().unwrap().replay_ticks;
        let mut changes=values::ChangeTracker::default();
        let mut cached=vec![None;frames.len()];
        for (time,previous) in [(0.375,0.),(0.5,0.125),(0.625,0.25)] {
            cached=evaluate(&r,&s,&frames,&cached,&mut changes,&vork_time::Request::Numeric(time),&vork_time::Request::Numeric(previous),&mut checkpoint)?;
        }
        assert_eq!(compute.cursor.lock().unwrap().replay_ticks-before,3,"historical gathers replayed the simulation");
        evaluate(&r,&s,&frames,&cached,&mut changes,&vork_time::Request::Numeric(1.),&vork_time::Request::Numeric(0.25),&mut checkpoint)?;
        let crossed=compute.cursor.lock().unwrap().replay_ticks;
        prepare_history(&r,&s,&frames,&[0.875_f32.into()],&mut checkpoint)?;
        assert_eq!(compute.cursor.lock().unwrap().replay_ticks,crossed,"the preceding published generation was replayed");
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn shading_only_stream_updates_retain_acceleration_structures() -> Result<()> {
        let r = crate::test_renderer()?;
        if !r
            .device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY | crate::rt::HIT_BUFFER_FEATURES)
        {
            return Ok(());
        }
        let mut value = scene(false);
        value["materials"]["move"]["inputs"] = json!({"color":{"buffer":"color"}});
        value["programs"]["move"]["source"] = json!(
            "struct Inputs {}; void compute(ComputeContext ctx, Inputs inputs) {color_store(ctx.id.x,float3(ctx.time,0.2,0.5));}"
        );
        v2::replace_integrator(
            &mut value,
            json!({"integrator":"path","samples":1,"denoiser":null}),
        );
        let s = r.install(serde_json::from_value(value)?, Path::new("."))?;
        let mut f = s.create_frame_slot(&r, Default::default())?;
        f.submit(&s, &r, 0.)?;
        f.collect(&r)?;
        let first = f.rays.as_ref().unwrap().builds;
        f.submit(&s, &r, 0.5)?;
        f.collect(&r)?;
        ensure!(
            f.rays.as_ref().unwrap().builds == first,
            "shading-only stream rebuilt AS"
        );
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn rejected_geometry_requires_reinstall_before_recovery() -> Result<()> {
        let r = crate::test_renderer()?;
        let mut value = scene(true);
        let source = value["programs"]["move"]["source"]
            .as_str()
            .unwrap()
            .to_owned();
        value["programs"]["move"]["source"]=source.replace("p_store(i,value+float3(ctx.time*0.4,0,0));", "p_store(i,ctx.frame==1u ? float3(asfloat(0x7f800000u),0,0) : value+float3(ctx.time*0.4,0,0));").replace("if(i==0u) live_store(0u,ctx.time>=1. ? 0u : (ctx.time>=0.5 ? 1u : 3u));", "if(i==0u) live_store(0u,3u);").into();
        value["animation"] = json!([{"tracks":[{"path":["materials","m","inputs","emission_luminance"],"keys":[[0,0.1],[0.25,0.5],[1,0.5]]}]}]);
        v2::replace_integrator(
            &mut value,
            json!({"integrator":"raster","samples":1,"fast_gi":null,"reflections":"environment"}),
        );
        let s = r.install(serde_json::from_value(value.clone())?, Path::new("."))?;
        let mut reused = s.create_frame_slot(&r, Default::default())?;
        reused.submit(&s, &r, 0.25)?;
        let error = reused.collect(&r).err().context("invalid geometry was delivered")?;
        ensure!(format!("{error:#}").contains("nonfinite"), "invalid geometry was admitted: {error:#}");
        // Recording may already have submitted canonical state or shared view
        // prefixes. Recovery belongs to the installation, not one slot.
        for slot in [&mut reused, &mut s.create_frame_slot(&r, Default::default())?] {
            let error = slot.submit(&s, &r, 0.75).unwrap_err();
            ensure!(format!("{error:#}").contains("reinstall"), "{error:#}");
        }
        let recovered = r.install(serde_json::from_value(value.clone())?, Path::new("."))?;
        let mut fresh = recovered.create_frame_slot(&r, Default::default())?;
        fresh.submit(&recovered, &r, 0.75)?;
        let actual = fresh.collect(&r)?;
        let mut authored = oracle(value, true, 0.75);
        // This producer keeps all three points live throughout the witness.
        authored["buffers"]["width"]["data"] = json!([0.5, 0.5, 0.5]);
        let expected = r.install(serde_json::from_value(authored)?, Path::new("."))?;
        let mut reference = expected.create_frame_slot(&r, Default::default())?;
        reference.submit(&expected, &r, 0.75)?;
        let expected = reference.collect(&r)?;
        let error = actual.rgba.iter().zip(&expected.rgba)
            .map(|(a,b)| a.abs_diff(*b) as u64).sum::<u64>() as f64 / actual.rgba.len() as f64;
        ensure!(error < 1.5, "reinstalled geometry differs from authored reference: mean byte error {error}");
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn solver_status_reports_authored_failure_without_nonfinite_geometry() -> Result<()> {
        let r = crate::test_renderer()?;
        for points in [false,true] {
            let mut value = scene(points);
            if points {value["buffers"]["live"]["data"]=json!([0]);}
            value["buffers"]["status"] = json!({"type":"u32","data":[0]});
            value["geometry"]["g"]["status"] = json!({"buffer":"status","message":"cloth node shirt: self-contact capacity 512; reduce collision_margin"});
            value["materials"]["move"]["inputs"]["status"] = json!({"buffer":"status"});
            value["programs"]["move"]["source"] = json!("struct Inputs {}; void compute(ComputeContext ctx, Inputs inputs) {if(ctx.id.x==0u && ctx.time>=0.5) status_store(0u,513u);}");
            let s = r.install(v2::from_test_value(value.clone())?, Path::new("."))?;
            let mut frame = s.create_frame_slot(&r, Default::default())?;
            frame.submit(&s, &r, 0.)?; frame.collect(&r)?;
            for time in [0.5,0.75] {
                let error = frame.submit(&s, &r, time).and_then(|()|frame.collect(&r).map(|_|())).unwrap_err();
                if time==0.5 {ensure!(crate::failure::exit_code(&error)==3,"solver failure must remain a scene error");}
                let message = format!("{error:#}");
                for part in ["cloth node shirt", "self-contact capacity 512", "513", "reduce collision_margin"] {
                    ensure!(message.contains(part), "{message}");
                }
                ensure!(!message.contains("nonfinite"), "{message}");
            }
            // Failed recording requires reinstall; initial state must clear status.
            let reset = r.install(v2::from_test_value(value)?, Path::new("."))?;
            let mut frame = reset.create_frame_slot(&r, Default::default())?;
            frame.submit(&reset, &r, 0.)?; frame.collect(&r)?;
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn point_overflow_and_bad_width_refuse_output() -> Result<()> {
        let r = crate::test_renderer()?;
        for (source, message) in [
            ("if(i==0u) live_store(0u,4u);", "capacity"),
            ("if(i==0u) live_store(0u,0xffffffffu);", "capacity"),
            ("width_store(i,-1.);", "width"),
            ("p_store(i,float3(asfloat(0x7f800000u),0,0));", "nonfinite"),
        ] {
            let mut value = scene(true);
            value["programs"]["move"]["source"] = format!(
                "struct Inputs {{}}; void compute(ComputeContext ctx, Inputs inputs) {{uint i=ctx.id.x;{source}}}"
            )
            .into();
            let s = r.install(serde_json::from_value(value)?, Path::new("."))?;
            let mut f = s.create_frame_slot(&r, Default::default())?;
            for _ in 0..2 {
                let err = match f.submit(&s, &r, 0.) {Ok(())=>f.collect(&r).err().context("invalid geometry was delivered")?,Err(err)=>err};
                ensure!(format!("{err:#}").contains(message), "{err:#}");
            }
        }
        Ok(())
    }

    /// Issue #6096: velocity-carrying simulated points, recorded point takes, and
    /// instanced simulated particles must extrapolate smoothly across sub-tick
    /// shutter samples, while non-simulated install-only points must stay fixed.
    #[test]
    #[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
    fn velocity_shutter_interpolates_live_points_point_takes_and_instanced_particles() -> Result<()> {
        let r = crate::test_renderer()?;
        // 1. Live simulation with both a simulated point cloud AND an unrelated install-only
        //    point cloud carrying velocity: at t = 0.375 (dt = 1/4, tick 1, elapsed = 0.125),
        //    only the simulation-written cloud moves to p(1) + v * 0.125 = (-1 + 1 + 0.5) = 0.5.
        let mut live_sim = json!({
            "version": 2,
            "render": {
                "resolution": [64, 16], "fps": 4, "duration": 1.0,
                "background": [0, 0, 0],
                "motion_blur": {"shutter": 0.5, "position": "center"}
            },
            "buffers": {
                "sim_p": {"type": "vec3", "data": [[-1.0, 0.0, 0.0]]},
                "sim_v": {"type": "vec3", "data": [[4.0, 0.0, 0.0]]},
                "sim_w": {"type": "f32", "data": [0.16]},
                "sim_live": {"type": "u32", "data": [1]},
                "static_p": {"type": "vec3", "data": [[0.0, 0.5, 0.0]]},
                "static_v": {"type": "vec3", "data": [[4.0, 0.0, 0.0]]},
                "static_w": {"type": "f32", "data": [0.16]}
            },
            "programs": {
                "step": {
                    "schedule": "simulation", "dispatch": 1,
                    "source": "struct Inputs {}; void compute(ComputeContext ctx, Inputs i) { p_store(0u, p_load(0u) + float3(4.0 * ctx.dt, 0.0, 0.0)); v_store(0u, float3(4.0, 0.0, 0.0)); w_store(0u, 0.16); live_store(0u, 1u); }"
                },
                "seed": {
                    "schedule": "install", "dispatch": 1,
                    "source": "struct Inputs {}; void compute(ComputeContext ctx, Inputs i) { p_store(0u, float3(0.0, 0.5, 0.0)); v_store(0u, float3(4.0, 0.0, 0.0)); w_store(0u, 0.16); }"
                }
            },
            "materials": {
                "step": {"program": "step", "inputs": {"p": {"buffer": "sim_p"}, "v": {"buffer": "sim_v"}, "w": {"buffer": "sim_w"}, "live": {"buffer": "sim_live"}}},
                "seed": {"program": "seed", "inputs": {"p": {"buffer": "static_p"}, "v": {"buffer": "static_v"}, "w": {"buffer": "static_w"}}},
                "glow": {"inputs": {"base_color": [1, 1, 1], "emission_color": [1, 1, 1], "emission_luminance": 8.0}}
            },
            "simulation": {"t0": 0, "dt": "1/4", "seed": 1, "state": ["sim_p", "sim_v", "sim_w", "sim_live"], "init": ["step"], "steps": ["step"]},
            "geometry": {
                "sim_pts": {"topology": "points", "attributes": {"POSITION": "sim_p", "velocity": "sim_v"}, "widths": "sim_w", "count": "sim_live"},
                "static_pts": {"topology": "points", "attributes": {"POSITION": "static_p", "velocity": "static_v"}, "widths": "static_w"}
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 0, 4],
                 "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 1.0}}},
                {"type": "mesh", "name": "sim_pts", "geometry": "sim_pts", "materials": ["glow"]},
                {"type": "mesh", "name": "static_pts", "geometry": "static_pts", "materials": ["glow"]}
            ]
        });
        v2::replace_integrator(&mut live_sim, json!({"integrator": "raster", "samples": 8, "denoiser": null}));
        let installed = r.install(v2::from_test_value(live_sim)?, Path::new("."))?;
        let compute = installed.compute.as_ref().unwrap();
        let req_mid = vork_time::Request::Numeric(0.375);
        assert!(
            (compute.point_shutter_elapsed(&["sim_p".into(), "sim_v".into()], &req_mid)? - 0.125).abs() < 1e-6,
            "simulated points must receive sub-tick elapsed offset"
        );
        assert_eq!(
            compute.point_shutter_elapsed(&["static_p".into(), "static_v".into()], &req_mid)?,
            0.0,
            "install-only points must not borrow an unrelated simulation's sub-tick offset"
        );
        // Render at t = 0.25 with shutter = 0.5 (span = [0.1875, 0.3125] -> x in [-0.25, +0.25]).
        // Ortho camera has ortho_scale = 1.0 across width 64 (x in [-0.5, +0.5]).
        // A radius-0.08 sphere frozen at x = 0 covers only pixels [27..37]; pixels 20 (x=-0.1875)
        // and 44 (x=+0.1875) are strictly dark without sub-tick velocity and lit with it.
        let mut slot = installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        slot.submit(&installed, &r, 0.25)?;
        let img = slot.collect(&r)?.linear_rgba.unwrap();
        let row = 8 * 64;
        let left_lit = img[row + 20][0];
        let right_lit = img[row + 44][0];
        assert!(
            left_lit > 0.1 && right_lit > 0.1,
            "live point shutter must smear across both sides of tick 1 (left={left_lit}, right={right_lit})"
        );

        // 2. Recorded point take (no live simulation) with velocity column:
        //    must smear across [0.1875, 0.3125] just like the live simulation,
        //    and clamp elapsed to 0 past the last recorded tick.
        let dir = tempfile::tempdir()?;
        let take_path = dir.path().join("rain.vtake");
        let mut writer = vork_take::Writer::new(dir.path(), "g".into())?;
        writer.set_clock("rain", vork_take::Clock { t0: vork_time::Time::ZERO, dt: vork_time::Time::new(1, 4)? })?;
        let pos_arr = vork_take::Array { scalar: vork_take::Scalar::F32, components: 3, count: 1, semantic: "POSITION".into() };
        let vel_arr = vork_take::Array { scalar: vork_take::Scalar::F32, components: 3, count: 1, semantic: "velocity".into() };
        let wid_arr = vork_take::Array { scalar: vork_take::Scalar::F32, components: 1, count: 1, semantic: "widths".into() };
        for (tick, x) in [(0i64, -1.0f32), (1, 0.0), (2, 1.0)] {
            writer.append(
                "rain",
                vork_time::Time::new(tick, 4)?,
                vork_take::Topology::Points,
                &[
                    (pos_arr.clone(), bytemuck::cast_slice(&[x, 0.0f32, 0.0])),
                    (vel_arr.clone(), bytemuck::cast_slice(&[4.0f32, 0.0, 0.0])),
                    (wid_arr.clone(), bytemuck::cast_slice(&[0.16f32])),
                ],
            )?;
        }
        writer.publish(&take_path)?;
        let mut take_scene = json!({
            "version": 2,
            "render": {
                "resolution": [64, 16], "fps": 4, "duration": 1.0,
                "background": [0, 0, 0],
                "motion_blur": {"shutter": 0.5, "position": "center"}
            },
            "buffers": {
                "p": {"type": "vec3", "dims": [1, 1, 1]},
                "v": {"type": "vec3", "dims": [1, 1, 1]},
                "w": {"type": "f32", "dims": [1, 1, 1]}
            },
            "materials": {
                "glow": {"inputs": {"base_color": [1, 1, 1], "emission_color": [1, 1, 1], "emission_luminance": 8.0}}
            },
            "geometry": {
                "rain": {
                    "topology": "points",
                    "take": take_path.file_name().unwrap().to_str().unwrap(),
                    "generation": "g",
                    "output": "rain",
                    "attributes": {"POSITION": "p", "velocity": "v"},
                    "widths": "w"
                }
            },
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 0, 4],
                 "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 1.0}}},
                {"type": "mesh", "name": "rain", "geometry": "rain", "materials": ["glow"]}
            ]
        });
        v2::replace_integrator(&mut take_scene, json!({"integrator": "raster", "samples": 8, "denoiser": null}));
        let take_installed = r.install(v2::from_test_value(take_scene)?, dir.path())?;
        let mut take_slot = take_installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        take_slot.submit(&take_installed, &r, 0.25)?;
        let take_img = take_slot.collect(&r)?.linear_rgba.unwrap();
        let take_left = take_img[row + 20][0];
        let take_right = take_img[row + 44][0];
        assert!(
            take_left > 0.1 && take_right > 0.1,
            "recorded point take shutter must smear across both sides of tick 1 (left={take_left}, right={take_right})"
        );

        // 3. Instanced simulated particle geometry (the `geometry:` control on sim/particles):
        //    must also extrapolate along `velocity` across sub-tick shutter samples.
        let mut inst_sim = json!({
            "version": 2,
            "render": {
                "resolution": [64, 16], "fps": 4, "duration": 1.0,
                "background": [0, 0, 0],
                "motion_blur": {"shutter": 0.5, "position": "center"}
            },
            "buffers": {
                "quad_p": {"type": "vec3", "data": [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]]},
                "quad_i": {"type": "u32", "data": [0, 1, 2, 0, 2, 3]},
                "sim_p": {"type": "vec3", "data": [[-1.0, 0.0, 0.0]]},
                "sim_v": {"type": "vec3", "data": [[4.0, 0.0, 0.0]]},
                "sim_s": {"type": "vec3", "data": [[0.16, 0.16, 0.16]]},
                "sim_live": {"type": "u32", "data": [1]},
                "sim_id": {"type": "u32", "data": [1]}
            },
            "geometry": {
                "quad": {"attributes": {"POSITION": "quad_p"}, "indices": "quad_i"}
            },
            "programs": {
                "step": {
                    "schedule": "simulation", "dispatch": 1,
                    "source": "struct Inputs {}; void compute(ComputeContext ctx, Inputs i) { p_store(0u, p_load(0u) + float3(4.0 * ctx.dt, 0.0, 0.0)); v_store(0u, float3(4.0, 0.0, 0.0)); s_store(0u, float3(0.16)); live_store(0u, 1u); id_store(0u, 1u); }"
                }
            },
            "materials": {
                "step": {"program": "step", "inputs": {"p": {"buffer": "sim_p"}, "v": {"buffer": "sim_v"}, "s": {"buffer": "sim_s"}, "live": {"buffer": "sim_live"}, "id": {"buffer": "sim_id"}}},
                "glow": {"inputs": {"base_color": [1, 1, 1], "emission_color": [1, 1, 1], "emission_luminance": 8.0}}
            },
            "simulation": {"t0": 0, "dt": "1/4", "seed": 1, "state": ["sim_p", "sim_v", "sim_s", "sim_live", "sim_id"], "init": ["step"], "steps": ["step"]},
            "nodes": [
                {"type": "camera", "name": "cam", "translation": [0, 0, 4],
                 "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 1.0}}},
                {"type": "mesh", "name": "inst_pts", "geometry": "quad", "materials": ["glow"],
                 "instances": {"attributes": {"TRANSLATION": "sim_p", "SCALE": "sim_s", "velocity": "sim_v"}, "count": "sim_live", "ids": "sim_id"}}
            ]
        });
        v2::replace_integrator(&mut inst_sim, json!({"integrator": "raster", "samples": 8, "denoiser": null}));
        let inst_installed = r.install(v2::from_test_value(inst_sim)?, Path::new("."))?;
        let mut inst_slot = inst_installed.create_frame_slot(&r, crate::ReadbackPrecision::Float)?;
        inst_slot.submit(&inst_installed, &r, 0.25)?;
        let inst_img = inst_slot.collect(&r)?.linear_rgba.unwrap();
        let inst_left = inst_img[row + 20][0];
        let inst_right = inst_img[row + 44][0];
        assert!(
            inst_left > 0.1 && inst_right > 0.1,
            "instanced simulated particle shutter must smear across both sides of tick 1 (left={inst_left}, right={inst_right})"
        );
        Ok(())
    }
}
