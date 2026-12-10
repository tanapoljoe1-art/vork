// Generated read-only stage inputs. Previous-state buffers are derived inputs,
// recopied before the entire scheduled tick; they are not checkpoint state.
#[derive(Clone, Copy)]
enum GeometryInput {
    Predecessor(u32),
    Previous(u32),
    Reference(tick_order::Sample),
}
struct GeometryInputBinding {
    binding: u32,
    input: GeometryInput,
}

pub(crate) fn geometry_has_deformation(scene: &v2::Scene, geometry: &v2::Geometry) -> bool {
    if !geometry.morphs.is_empty() { return true; }
    let Some((name,_)) = scene.geometry.iter().find(|(_,candidate)| std::ptr::eq(*candidate,geometry)) else { return false; };
    fn visit(nodes: &[v2::Node], name: &str) -> bool {
        nodes.iter().any(|node| matches!(&node.kind, v2::NodeKind::Mesh {geometry,skin:Some(_),..} if geometry==name)
            || visit(&node.children,name))
    }
    visit(&scene.nodes,name)
}

pub(crate) struct PredecessorPlan {
    pub buffers: ProgramBuffers,
    pub sizes: Vec<u64>,
    pub copies: Vec<(u32,u64,u32,u64,u64)>,
}

/// Reuse the geometry namespace packer for read-only columns. No unrelated
/// simulation ranges, leading page gaps or canonical checkpoint state are kept.
pub(crate) fn predecessor_plan(named: &ProgramBuffers, geometry: &v2::Geometry) -> Result<PredecessorPlan> {
    let names = geometry.attributes.values().chain(geometry.widths.iter())
        .chain(geometry.count.iter()).chain(geometry.ids.iter()).cloned().collect();
    let plan = private_geometry_plan(named,&names,&names,&BTreeSet::new())?;
    let sizes = plan.pages.into_iter().map(|page| match page {
        GeometryPage::Private(bytes) => bytes,
        GeometryPage::Shared(_) => unreachable!("all predecessor columns are packed"),
    }).collect();
    Ok(PredecessorPlan {buffers:plan.buffers,sizes,copies:plan.copies})
}
#[derive(Default)]
struct PreviousState {
    pages: std::collections::BTreeMap<usize, wgpu::Buffer>,
    ranges: Vec<(ComputeSchedule, usize, u64, u64)>,
}
impl PreviousState {
    fn bind(&mut self, r: &Renderer, pages: &[wgpu::Buffer], page: usize) -> &wgpu::Buffer {
        self.pages.entry(page).or_insert_with(|| crate::gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
            label: Some("read-only previous geometry stage state"), size: pages[page].size(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        }))
    }

}
fn readonly_accessor(header:&mut String, name:&str, layout:&AttributeBinding, kind:v2::BufferType, pages:&BTreeSet<u32>,table:&mut BindingTable) -> Result<()> {
    let record=table.add(layout,None,pages)?;
    address_header(header,name,record)?;
    load_header(header,name,name,"vork_geometry_read")?;
    typed_element_accessors(header,name,kind,false)
}
fn geometry_input_header(
    header: &mut String, scene: &v2::Scene, geometry: Option<&v2::Geometry>, packed: bool,
    named: &ProgramBuffers, material: &v2::Material,
    used: &BTreeSet<u32>, first_binding: u32, table:&mut BindingTable,
) -> Result<Vec<GeometryInputBinding>> {
    let mut bindings = Vec::new();
    for &page in used {
        let binding = first_binding + bindings.len() as u32;
        bindings.push(GeometryInputBinding { binding, input: GeometryInput::Previous(page) });
    }
    if let Some(geometry) = geometry {
        let packed = (packed || geometry_has_deformation(scene,geometry)).then(|| predecessor_plan(named,geometry)).transpose()?;
        let named = packed.as_ref().map_or(named,|plan| &plan.buffers);
        let names: BTreeSet<_> = geometry.attributes.values().chain(geometry.widths.iter())
            .chain(geometry.count.iter()).chain(geometry.ids.iter()).collect();
        let pages: BTreeSet<_> = names.iter().flat_map(|name| named.bindings[*name].spans.iter().map(|span| span.page)).collect();
        for page in pages.iter().copied() {
            let binding = first_binding + bindings.len() as u32;
            bindings.push(GeometryInputBinding { binding, input: GeometryInput::Predecessor(page) });
        }
        writeln!(header, "static const uint geometry_attribute_count = {}u;", geometry.attributes.len())?;
        for (index, (semantic, buffer)) in geometry.attributes.iter().enumerate() {
            let name = format!("geometry_attribute_{index}");
            readonly_accessor(header, &name, &named.bindings[buffer], scene.buffers[buffer].element_type, &pages,table)?;
            // Semantic aliases are reserved for the built-in glTF channels.
            // Numbered accessors retain unrestricted custom attribute names.
            if matches!(semantic.as_str(), "POSITION" | "NORMAL" | "TANGENT")
                || ["TEXCOORD_", "COLOR_", "JOINTS_", "WEIGHTS_"].iter().any(|prefix|
                    semantic.strip_prefix(*prefix).is_some_and(|index| !index.is_empty() && index.bytes().all(|c| c.is_ascii_digit()))) {
                readonly_accessor(header, &format!("geometry_{semantic}"), &named.bindings[buffer], scene.buffers[buffer].element_type, &pages,table)?;
            }
        }
        for (alias, buffer) in [("width", &geometry.widths), ("id", &geometry.ids), ("count", &geometry.count)] {
            if let Some(buffer) = buffer {
                readonly_accessor(header, &format!("geometry_{alias}"), &named.bindings[buffer], scene.buffers[buffer].element_type, &pages,table)?;
            }
        }
        let capacity = "geometry_POSITION_count";
        writeln!(header, "property uint geometry_vertex_capacity {{get {{return {capacity};}}}}")?;
        writeln!(header, "uint geometry_vertex_count() {{ return {}; }}",
            if geometry.count.is_some() {format!("min(geometry_count_load(0u),{capacity})")} else {format!("{capacity}")})?;
        writeln!(header, "uint geometry_source_vertex(uint i) {{return i<{capacity} ? i : 0xffffffffu;}}")?;
    }
    let referenced = material.inputs.values().any(|input| matches!(input, v2::Input::Geometry(_) | v2::Input::Geometries(_)));
    if referenced {
        let binding=3;
        let count_record=table.records.len();
        let all_names = crate::geometry_reference::names(scene);
        let has_targets = crate::geometry_reference::targets(material).next().is_some();
        table.records.push([if has_targets { all_names.len().try_into()? } else { 0 }, 0, 0, 0]);
        let endpoint = (scene.programs[&material.program].schedule == Some(ComputeSchedule::Simulation))
            .then(|| first_binding + bindings.len() as u32);
        header.push_str(&crate::geometry_reference::header(binding, count_record, endpoint));
        let slots: BTreeMap<_, _> = all_names.into_iter()
            .enumerate().map(|(slot, name)| (name, slot as u32)).collect();
        for (key, input) in &material.inputs {
            let v2::Input::Geometries(list) = input else { continue; };
            let slot_base = table.geometry_slots.len();
            for (i, name) in list.geometries.iter().enumerate() {
                if i % 4 == 0 { table.geometry_slots.push([0; 4]); }
                table.geometry_slots[slot_base + i / 4][i % 4] = slots[name];
            }
            let record = table.records.len();
            table.records.push([0, 0, slot_base.try_into()?, list.geometries.len().try_into()?]);
            table.geometry_records.push(record);
            writeln!(header, "uint {key}_count() {{ return vork_binding_record({record}u).w; }}
                Geometry {key}_at(uint i) {{
                    uint4 descriptor = vork_binding_record({record}u);
                    if (descriptor.w == 0u) return vork_geometry(0xffffffffu);
                    uint idx = min(i, descriptor.w - 1u);
                    return vork_geometry(vork_binding_record(descriptor.z + idx / 4u)[idx % 4u]);
                }}")?;
        }
        bindings.push(GeometryInputBinding { binding, input: GeometryInput::Reference(tick_order::Sample::Start) });
        if let Some(binding) = endpoint {
            bindings.push(GeometryInputBinding { binding, input: GeometryInput::Reference(tick_order::Sample::End) });
        }
    }
    Ok(bindings)
}

// Inspect the compiled entry, including calls through imported helpers. An
// unused implicit input adds neither a binding nor a state copy to old scenes.
fn used_compute_bindings(source: &str) -> Result<BTreeSet<u32>> {
    vork_slang::compute_used_bindings(source)
}
