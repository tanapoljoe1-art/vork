use super::*;
use crate::{buffers, geometry::VertexLayout, install::Draw};

pub(super) struct Edit {
    draw: usize,
    replacement: Draw,
    rays: crate::rt::TriangleEdit,
    columns: Vec<String>,
    bound_rows: std::collections::BTreeSet<usize>,
}

impl Edit {
    pub(super) fn plan(world: &InstalledScene, before: &Scene, next: &Scene, paths: &[serde_json::Value],
        base: &Path, renderer: &Renderer) -> Result<Option<Self>> {
        if world.software_geometry.is_some() {
            if std::env::var_os("VORK_TRACE_OPEN").is_some() {
                let _ = writeln!(std::io::stderr(), "topology edit requires reinstall: software raster passes retain the installed draw buffers");
            }
            return Ok(None);
        }
        if !world.render.settings.integrator.is_path() || world.compute.is_some() || world.decoupled.is_some()
            || world.probes.is_some() || world.fibre.is_some()
            || next.has_composition_parts() || !world.image_order.is_empty() { return Ok(None); }
        let Some(columns) = paths.iter().map(|p| {
            let [table, name, field] = p.as_array()?.as_slice() else { return None };
            (table == "buffers" && field == "data").then(|| name.as_str()).flatten()
        }).collect::<Option<Vec<_>>>() else { return Ok(None) };
        if columns.is_empty() { return Ok(None); }
        let mut owners = next.geometry.iter().filter(|(_, g)| columns.iter().all(|c|
            g.indices.as_deref() == Some(*c) || g.attributes.values().any(|v| v.as_str() == *c)));
        let Some((name, source)) = owners.next() else { return Ok(None) };
        if owners.next().is_some() || !matches!(source.topology, vork_scene::Topology::Triangles)
            || !source.material_ranges.is_empty() || !source.morphs.is_empty() || source.subdivision.is_some()
            || source.face_vertex_counts.is_some() { return Ok(None); }
        if !exclusive_column_edit(before, next, name, &columns)? { return Ok(None); }
        let uses_mesh = |object: u32| matches!(&world.nodes[world.roots[object as usize].node].node.kind,
            NodeKind::Mesh { geometry, .. } if geometry == name);
        let mut draws = world.draws.iter().enumerate().filter(|(_, d)| d.instances.clone().any(uses_mesh));
        let Some((index, draw)) = draws.next() else { return Ok(None) };
        // Opaque grouping can coalesce instances into one draw. A sorted
        // transparent group can remap its object rows across draw slots.
        if world.draw_groups[index].len() > 1 || !draw.instances.clone().all(uses_mesh) { return Ok(None); }
        let material = &world.materials[draw.material];
        if draws.next().is_some() || draw.evaluated() || draw.exit_bvh.is_some() || draw.primitive_start != 0
            || material.solid_transmission || material.solid_absorption || material.subsurface || material.medium_boundary
            || (draw.ray_nonopaque && material.ray_coverage_uses_corners) { return Ok(None); }
        let Some(rays) = world.rays.as_ref() else { return Ok(None) };
        if source.attributes.values().chain(source.indices.iter()).any(|name| world.scene.generated_buffer_words.contains_key(name)
            || next.generated_buffer_words.contains_key(name)) { return Ok(None); }
        let mut data = buffers::SceneBuffers { data: Default::default(), grids: Default::default() };
        for column in source.attributes.values().chain(source.indices.iter()) {
            // Unchanged file-backed columns must come from the published version.
            let buffer = if columns.contains(&column.as_str()) { &next.buffers[column] }
                else { &world.scene.buffers[column] };
            data.data.insert(column.clone(), buffers::AttributeData::decode(buffer, base)?);
        }
        buffers::validate_geometry_buffers(next, name, source, &data.data)?;
        let names = crate::attributes::names(&world.scene)?;
        let mesh = buffers::geometry_v2(next, name, &data, &names, 0, None)?;
        let mesh = if mesh.indices.len() <= mesh.vertices.len() { mesh.indexed().unwrap_or(mesh) } else { mesh };
        if mesh.indices.is_empty() || mesh.indices.len()/3 > crate::rt::blas_triangle_budget(&renderer.device.limits()) as usize { return Ok(None); }
        let mut layout = VertexLayout::for_vertices(&mesh.vertices, false);
        layout.custom = names.len() as u8;
        layout.stored_custom = names.iter().rposition(|n| mesh.attributes.contains_key(n)).map_or(0, |i| (i+1) as u8);
        if layout != draw.layout { return Ok(None); }
        let mut replacement = draw.clone();
        replacement.generated_bounds = mesh.bounds;
        replacement.bounds = mesh.range_bounds(0..mesh.indices.len());
        replacement.center = (replacement.bounds.0 + replacement.bounds.1) * 0.5;
        let mut bound_rows = std::collections::BTreeSet::new();
        if replacement.bound_words() != draw.bound_words() {
            bound_rows.extend(draw.instances.clone().map(|id| world.objects[id as usize].metadata[2] as usize));
            if world.objects.iter().enumerate().any(|(id, object)| !draw.instances.contains(&(id as u32))
                && bound_rows.contains(&(object.metadata[2] as usize))) { return Ok(None); }
        }
        // Explicit normals and an already indexed mesh make the vertex streams
        // independent of connectivity. Flat normals or vertex welding do not.
        let indices_only = columns.len() == 1 && source.indices.as_deref() == Some(columns[0])
            && source.attributes.contains_key("NORMAL") && draw.count > draw.vertex_count
            && mesh.indices.len() > mesh.vertices.len()
            && data.data[&source.attributes["POSITION"]].count() == draw.vertex_count as usize;
        let limits = renderer.device.limits();
        use wgpu::BufferUsages as U;
        if !indices_only {
            let (vertices, attributes) = layout.pack(&mesh.vertices, &names, &mesh.attributes);
            for length in [vertices.len(), attributes.len()] {
                crate::gpu_memory::storage_binding(&limits, "edited vertex stream", length as u64, "reduce the mesh vertex count")?;
            }
            replacement.vertices = crate::init(&renderer.device, "edited vertices", &vertices, U::VERTEX | U::STORAGE | U::BLAS_INPUT);
            replacement.attributes = crate::init(&renderer.device, "edited attributes", &attributes, U::VERTEX | U::STORAGE);
            replacement.vertex_offset = 0;
        }
        let indices = bytemuck::cast_slice(&mesh.indices);
        crate::gpu_memory::storage_binding(&limits, "edited indices", indices.len() as u64, "reduce the mesh triangle count")?;
        replacement.indices = crate::init(&renderer.device, "edited indices", indices, U::INDEX | U::STORAGE | U::BLAS_INPUT);
        replacement.index_offset = 0;
        replacement.triangle_source = None;
        replacement.geometry_page = None;
        replacement.count = mesh.indices.len().try_into()?;
        replacement.vertex_count = mesh.vertices.len().try_into()?;
        replacement.exit_geometry = None;
        let keep_ray_history = world.ray_history.is_some()
            || world.reusable_slot.as_ref().is_some_and(|slot| slot.rays.is_some());
        let Some(rays) = rays.prepare_triangles(renderer, &world.draws, &world.materials, index, &replacement, keep_ray_history)? else { return Ok(None) };
        Ok(Some(Self { draw: index, replacement, rays, bound_rows, columns: columns.into_iter().map(str::to_owned).collect() }))
    }

    pub(super) fn publish(self, world: &mut InstalledScene, next: &Scene, uploads: &crate::upload::Uploads) {
        world.rays.as_mut().unwrap().publish_triangles(self.rays, world.ray_history.as_mut().map(|h| &mut h.rays), uploads);
        for row in self.bound_rows {
            world.material_table.write_words(uploads, row, &self.replacement.bound_words());
        }
        world.draws[self.draw] = self.replacement;
        for column in self.columns { world.scene.buffers.insert(column.clone(), next.buffers[&column].clone()); }
        world.camera_obstructions = Default::default();
        world.transients.submit.lock().unwrap().invalidate_captures();
        world.geometry_vertex_bytes = world.draws.iter().flat_map(|d| [&d.vertices, &d.attributes])
            .collect::<std::collections::HashSet<_>>().into_iter().map(|b| b.size()).sum();
    }
}

// Compare normalized revisions as expansion can change more than the authored paths.
// Keep numeric buffer payloads borrowed, including unrelated inline geometry.
fn exclusive_column_edit(before: &Scene, next: &Scene, owner: &str, columns: &[&str]) -> Result<bool> {
    use vork_scene::v2::{Buffer, SceneFields};
    if before.buffers.len() != next.buffers.len() { return Ok(false); }
    for (name, buffer) in &before.buffers {
        let Some(other) = next.buffers.get(name) else { return Ok(false) };
        let Buffer { element_type, data, file, grid, dims, offset, count } = buffer;
        if element_type != &other.element_type || file != &other.file || grid != &other.grid
            || dims != &other.dims || offset != &other.offset || count != &other.count
            || (!columns.contains(&name.as_str()) && data != &other.data) { return Ok(false); }
    }

    fn references(value: &serde_json::Value, names: &[&str]) -> bool {
        match value {
            serde_json::Value::String(s) => names.contains(&s.as_str()),
            serde_json::Value::Object(map) => map.values().any(|v| references(v, names)),
            serde_json::Value::Array(list) => list.iter().any(|v| references(v, names)),
            _ => false,
        }
    }
    fn descriptors(scene: &Scene) -> serde_json::Result<serde_json::Value> {
        let SceneFields { buffers: _, composite_reads: _, solver_ownership: _, generated_buffer_words: _, deferred_geometry: _, gaussian_proxy_geometry: _,
            origins: _, expansion_files: _, library_files: _, delivery: _, geometry: _, schema, version,
            composition, render, nodes, animation, images, programs, geometry_stages, simulation,
            materials, propagation } = &**scene;
        serde_json::to_value((schema, version, composition, render, nodes, animation, images, programs,
            geometry_stages, simulation, materials, propagation))
    }
    let descriptors_next = descriptors(next)?;
    if descriptors(before)? != descriptors_next || references(&descriptors_next, columns)
        || before.geometry.len() != next.geometry.len() { return Ok(false); }
    for (name, geometry) in &next.geometry {
        let Some(previous) = before.geometry.get(name) else { return Ok(false) };
        let value = serde_json::to_value(geometry)?;
        if serde_json::to_value(previous)? != value || (name != owner && references(&value, columns)) {
            return Ok(false);
        }
    }
    Ok(true)
}
