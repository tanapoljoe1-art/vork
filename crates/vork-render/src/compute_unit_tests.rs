#[test]
#[ignore = "requires a supported GPU and pinned Slang"]
fn take_setup_warms_rigid_layouts() -> Result<()> {
    let renderer = crate::test_renderer()?;
    renderer.warm_compute_phase(crate::ComputePhase::Pipelines(crate::SetupTier::All))?;
    renderer.errors.check()
}

#[test]
fn volume_shutter_brackets_long_takes_without_rounding_the_clock() -> Result<()> {
    use vork_time::Request;

    let sim: v2::Simulation = serde_json::from_value(serde_json::json!({
        "t0": 100000000, "dt": "1/120", "seed": 0, "state": [], "init": [], "steps": []
    }))?;
    let start = Request::Tick(0, sim.t0.clone(), sim.dt.clone());
    assert!(simulation_shutter_sample(&sim, &start)?.is_none());
    assert!(simulation_shutter_sample(&sim, &Request::Numeric(0.))?.is_none());

    let half_tick = Request::Authored(serde_json::from_value(serde_json::json!("24000000001/240"))?);
    let sample = simulation_shutter_sample(&sim, &half_tick)?.context("missing upper generation")?;
    assert_eq!(sample.next, Request::Tick(1, sim.t0.clone(), sim.dt.clone()));
    assert_eq!(sample.elapsed, sample.duration * 0.5);
    assert!(simulation_shutter_sample(&sim, &sample.next)?.is_none());
    // The scheduler may visit the midpoint first. Both requests have the
    // same numeric camera time and committed tick, but only one uses advection.
    assert_eq!(half_tick.numeric()?, start.numeric()?);
    assert_eq!(simulation_tick(&sim, &half_tick)?, simulation_tick(&sim, &start)?);
    let endpoint = simulation_shutter_sample(&sim, &start)?;
    assert!(!SimulationShutterSample::can_reuse(Some(&sample), endpoint.as_ref()));
    assert!(SimulationShutterSample::can_reuse(endpoint.as_ref(), endpoint.as_ref()));
    Ok(())
}

mod atomic_contract_tests {
    use super::*;
    #[test]
    #[ignore = "requires real GPU and pinned Slang"]
    fn relocated_compute_reuses_code_and_writes_the_new_spans() -> Result<()> {
        let r=Renderer::new()?;
        let mut first=None;
        let tmp=std::env::temp_dir();
        for (base,name,count,padding,page_bytes) in [
            (Path::new("."),"small",8u32,1,128),
            (tmp.as_path(),"large",18u32,9,32),
        ] {
            let mut value=serde_json::json!({
                "version":2,"nodes":[],
                "buffers":{"a":{"type":"u32","dims":[padding,1,1]},"result":{"type":"u32","dims":[count,1,1]}},
                "programs":{}
            });
            value["programs"][name]=serde_json::json!({
                "source":"struct Inputs {}; void compute(ComputeContext c, Inputs i) {result_store(c.id.x,c.id.x+result_dims.x);}",
                "schedule":"install","dispatch":count-1
            });
            value["materials"]=serde_json::json!({(name):{"program":name,"inputs":{"result":{"buffer":"result"}}}});
            let scene=v2::from_test_value(value)?;
            let decoded=buffers::SceneBuffers::decode(&scene,base)?;
            let buffers=ProgramBuffers::install_with_page_limit(&r,&scene,&decoded,page_bytes)?;
            let prepared=prepare(&r,&scene,base,Some(&buffers),&[])?;
            let program=&prepared[&(name.to_owned(),None)];
            let identity=(program.key,program.identity.identity.clone());
            if let Some(first)=&first {assert_eq!(first,&identity);} else {first=Some(identity);}
            let _compute=Compute::install(&r,&scene,base,Some(&buffers),&prepared,None,&[],&[],&[],
                vork_time::Time::integer(24),1.,None,None,None,&[],&Default::default())?;
            let mut result=Vec::new();
            for span in &buffers.bindings["result"].spans {
                result.extend(read_words(&r,&buffers.storage[span.page as usize],u64::from(span.offset)*4,span.count as usize)?);
            }
            let expected=(count..2*count-1).chain([0]).collect::<Vec<_>>();
            assert_eq!(result,expected);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang"]
    fn scalar_atomic_helpers_compile_through_compute_validation() -> Result<()> {
        let layout = AttributeBinding { count: 2, width: 1, spans: vec![
            buffers::AttributeSpan { page: 0, offset: 7, first: 0, count: 1 },
            buffers::AttributeSpan { page: 1, offset: 3, first: 1, count: 1 },
        ] };
        let mut header = String::from(CONTEXT_BINDINGS);
        header.push_str(vork_slang::COMPUTE_PAGE_INTERFACE);
        let mut table=BindingTable::default();
        let record=table.add(&layout,None,&[0,1].into_iter().collect())?;
        address_header(&mut header,"u",record)?;
        address_header(&mut header,"f",record)?;
        atomic_accessors(&mut header,"u",v2::BufferType::U32,None,"u_count")?;
        atomic_accessors(&mut header,"f",v2::BufferType::F32,None,"f_count")?;
        let source = "struct Inputs {}; void compute(ComputeContext c, Inputs i) {uint j=c.id.x; uint x=u_atomic_add(j,1u); x+=u_atomic_sub(j,1u); x+=u_atomic_min(j,3u); x+=u_atomic_max(j,4u); x+=u_atomic_and(j,7u); x+=u_atomic_or(j,8u); x+=u_atomic_xor(j,1u); x+=u_atomic_exchange(j,9u); x+=u_atomic_compare_exchange(j,9u,x); f_atomic_add(j,float(x));}";
        let compiler=vork_slang::Compiler::discover();
        let artifact=compiler.compile_compute(source,Path::new("atomic-contract.slang"),&header,64)?;
        for pages in [[3,7].into_iter().collect(),[4].into_iter().collect()] {
            let physical=ComputePages::new(&pages,&pages,&pages,&[],true,false);
            let wgsl=format!("{}{}",artifact.wgsl,physical.wgsl(&[]));
            let active=used_compute_bindings(&wgsl)?;
            for slot in 0..pages.len() {assert!(active.contains(&(slot as u32+4)));}
        }
        Ok(())
    }
}

pub(crate) fn prepare(r:&Renderer,source:&v2::Scene,base:&std::path::Path,attributes:Option<&ProgramBuffers>,sources:&[Option<&v2::Node>])->Result<Prepared> {
    prepare_with_packed(r,source,base,attributes,sources,&BTreeSet::new())
}

/// Stand in for a build whose generated accessors differ from this one's.
/// Programs are prepared on worker threads, so this is process-wide; 0 is off.
static ACCESSOR_REVISION: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[derive(Default)]
struct TickSample {
    pending: [bool; REPLAY_SLOTS],
    total: f64,
    missing: bool,
}

impl TickSample {
    fn consume(&mut self, slot: usize, ms: Option<f64>) {
        if std::mem::take(&mut self.pending[slot]) {
            self.total += ms.unwrap_or_default();
            self.missing |= ms.is_none();
        }
    }
}

impl Cursor {
    fn begin_tick_measurement(&mut self) {
        self.measure_tick = true;
        if let Some(group) = &mut self.executor { group.tick_sample = None; }
    }

    fn measured_tick_ms(&mut self) -> Option<f64> {
        let group = self.executor.as_mut()?;
        let sample = group.tick_sample.as_mut()?;
        let timer = group.timer.as_mut()?;
        for (i, (_, cost, _)) in timer.slots.iter_mut().enumerate() {
            if sample.pending[i] { sample.consume(i, cost.value()); }
        }
        (!sample.missing).then_some(sample.total)
    }
}

fn read_words(
    r: &Renderer,
    buffer: &wgpu::Buffer,
    byte_offset: u64,
    word_count: usize,
) -> Result<Vec<u32>> {
    // GPU-produced counts can be invalid (including UINT_MAX sentinels).
    // Validate the source range before allocating or recording a readback.
    let bytes = u64::try_from(word_count)?
        .checked_mul(4)
        .context("compute readback size overflow")?;
    ensure!(
        byte_offset % wgpu::COPY_BUFFER_ALIGNMENT == 0,
        "compute readback offset is unaligned"
    );
    ensure!(
        byte_offset.checked_add(bytes).is_some_and(|end| end <= buffer.size()),
        "compute readback range exceeds source buffer: offset={byte_offset}, words={word_count}, size={}",
        buffer.size()
    );
    if bytes == 0 {
        return Ok(Vec::new());
    }
    let read = crate::gpu_memory::buffer(
        &r.device,
        &wgpu::BufferDescriptor {
            label: Some("compute test readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        },
    );
    let mut encoder = r.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, byte_offset, &read, 0, bytes);
    let submission = r.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
    r.device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: None,
    })?;
    rx.recv()??;
    let result = bytemuck::cast_slice(&read.slice(..).get_mapped_range()).to_vec();
    read.unmap();
    Ok(result)
}

#[test]
fn explicit_pipeline_builder_deduplicates_includes_implicit_and_checks_storage_budget() -> Result<()> {
    let mut renderer = pollster::block_on(Renderer::create(
        crate::DeviceNeeds::ALL,
        crate::DeviceMode::Noop(crate::NoopWork::Compile),
    ))?;
    // Bound the stage storage budget cleanly (Metal cap is 27 buffers vs unbounded Noop).
    renderer.adapter_info.backend = wgpu::Backend::Metal;
    let wgsl = "@compute @workgroup_size(64) fn vork_entry() {}".to_owned();
    let identity: vork_slang::InputIdentity = serde_json::from_value(serde_json::json!({
        "identity": [], "supplied_only": true, "observations": []
    }))?;
    let base_program = || PreparedProgram {
        artifact: vork_slang::ComputeProgram {
            wgsl: wgsl.clone(),
            slang: String::new(),
            inputs: vork_slang::InputLayout { fields: Vec::new(), words: 0 },
            dependencies: Vec::new(),
            previous_columns: Default::default(),
            queries: Vec::new(),
            warnings: String::new(),
            reads_rest_positions: false,
            reads_surface_area: false,
        },
        portable_wgsl: wgsl.clone(),
        native_template: String::new(),
        header: String::new(),
        native_pages: String::new(),
        native_header: String::new(),
        origin: PathBuf::from("test.slang"),
        identity: identity.clone(),
        input_binding: 3,
        key: blake3::hash(b"test"),
        lineage: blake3::hash(b"test"),
        used: [0u32].into_iter().collect(),
        writable_pages: Default::default(),
        atomic_columns: Some(Default::default()),
        layout: Vec::new(),
        binding_records: 0,
        uniform_layout: true,
        contiguous: true,
        implicit: Vec::new(),
        active_bindings: Default::default(),
        stop_buffer: None,
        transaction_writes: None,
    };

    let a = base_program();
    let b = base_program();
    let mut with_implicit = base_program();
    with_implicit.implicit.push(GeometryInputBinding { binding: 5, input: GeometryInput::Previous(0) });
    with_implicit.active_bindings.insert(5);
    let mut over_budget = base_program();
    let budget = storage_budget(&renderer, true) as usize;
    over_budget.used = (0..=(budget as u32)).collect();
    let mut query_program = base_program();
    query_program.artifact.queries.push(vork_slang::QueryFilter { mask: 0xff, object: None, include_hidden: false });

    let before = renderer.compiler.created();
    let built = build_explicit_pipelines(&renderer, [
        ("a", "a", &a),
        ("b", "b", &b),
        ("with_implicit", "with_implicit", &with_implicit),
        ("over_budget", "over_budget", &over_budget),
        ("query_program", "query_program", &query_program),
    ])?;
    assert!(built.contains_key("a") && built.contains_key("b"), "equal shader+layout passes share one build");
    assert!(built.contains_key("with_implicit"), "implicit-input passes still build through shared helper");
    assert!(!built.contains_key("over_budget"), "passes above storage_budget must be skipped");
    assert!(!built.contains_key("query_program"), "ray-query passes must be skipped");
    // Only 2 distinct explicit pipelines: (a == b) and with_implicit.
    assert_eq!(renderer.compiler.created() - before, 2);
    Ok(())
}

#[test]
fn compute_placed_transparent_instances_keep_one_draw() -> Result<()> {
    use serde_json::json;
    let r = pollster::block_on(Renderer::create(
        crate::DeviceNeeds::ALL,
        crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
    ))?;
    let capacity = 1024u32;
    let scene = json!({
        "version": 2,
        "render": {
            "camera": "cam",
            "resolution": [64, 64],
            "settings": {"integrator": "path", "samples": 1}
        },
        "buffers": {
            "pos": {"type": "vec3", "data": [[0,0,0],[1,0,0],[0,1,0]]},
            "idx": {"type": "u32", "data": [0,1,2]},
            "inst_t": {"type": "vec3", "dims": [capacity, 1, 1]},
            "inst_count": {"type": "u32", "dims": [1, 1, 1]}
        },
        "geometry": {"tri": {"attributes": {"POSITION": "pos"}, "indices": "idx"}},
        "materials": {
            "glass": {"inputs": {"base_color": [0.95, 1.0, 0.98], "transmission_weight": 0.9, "specular_ior": 1.5}},
            "place": {"program": "place", "inputs": {"t": {"buffer": "inst_t"}, "n": {"buffer": "inst_count"}}}
        },
        "programs": {
            "place": {
                "dispatch": capacity,
                "schedule": "install",
                "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) { t_store(c.id.x, float3(float(c.id.x) * 0.01, 0., 0.)); if (c.id.x == 0u) n_store(0u, t_count); }"
            }
        },
        "nodes": [
            {"name": "cam", "type": "camera", "translation": [0, 0, 5], "target": [0, 0, 0]},
            {"name": "env", "type": "light", "shape": "environment", "energy": 1.0},
            {"name": "static_glass_a", "type": "mesh", "geometry": "tri", "materials": ["glass"], "translation": [-2, 0, -1]},
            {"name": "spray", "type": "mesh", "geometry": "tri", "materials": ["glass"], "instances": {"attributes": {"TRANSLATION": "inst_t"}, "count": "inst_count"}},
            {"name": "static_glass_b", "type": "mesh", "geometry": "tri", "materials": ["glass"], "translation": [2, 0, 1]}
        ]
    });
    let installed = r.install(v2::from_test_value(scene)?, Path::new("."))?;
    let compute = installed.compute.as_ref().context("expected compute runtime")?;
    // One draw for the 1024-instance compute-placed spray plus one each for the two static glass meshes.
    assert_eq!(installed.draws.len(), 3);
    assert_eq!(compute.instances.len(), 1);
    let spray_draw = (0..installed.draws.len())
        .find(|&i| compute.computed_draw(i))
        .context("missing compute-placed draw")?;
    assert_eq!(installed.draws[spray_draw].instances.len(), capacity as usize);
    assert_eq!(installed.draw_groups[spray_draw], spray_draw..spray_draw + 1);
    assert_eq!(installed.dynamic_objects, vec![installed.draws[spray_draw].instances.start as usize]);
    // Transparent controls sorting must keep the compute-placed draw isolated without mapping its slots.
    let mut order: Vec<usize> = (0..installed.draws.len()).collect();
    let (values, _args, runs) = crate::passes::transparent::sort(
        &installed, &installed.objects, &mut order, glam::Mat4::IDENTITY, true,
    ).context("expected instanced transparent sort")?;
    assert_eq!(values.len(), 2, "only authored transparent draws write sorted instance slots");
    assert!(runs.contains(&spray_draw), "compute-placed draw must remain scheduled in transparent controls");
    Ok(())
}

#[test]
fn many_authored_transparent_draws_with_compute_install_linearly() -> Result<()> {
    use serde_json::json;
    let r = pollster::block_on(Renderer::create(
        crate::DeviceNeeds::ALL,
        crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: false }),
    ))?;
    let authored = 4096usize;
    let positions: Vec<[f32; 3]> = (0..authored).map(|i| [i as f32 * 0.01, 0., 0.]).collect();
    let scene = json!({
        "version": 2,
        "render": {
            "camera": "cam",
            "resolution": [64, 64],
            "settings": {"integrator": "path", "samples": 1}
        },
        "buffers": {
            "pos": {"type": "vec3", "data": [[0,0,0],[1,0,0],[0,1,0]]},
            "idx": {"type": "u32", "data": [0,1,2]},
            "authored_t": {"type": "vec3", "data": positions},
            "comp_t": {"type": "vec3", "dims": [8, 1, 1]}
        },
        "geometry": {"tri": {"attributes": {"POSITION": "pos"}, "indices": "idx"}},
        "materials": {
            "glass": {"inputs": {"base_color": [0.95, 1.0, 0.98], "transmission_weight": 0.9, "specular_ior": 1.5}},
            "opaque": {"inputs": {"base_color": [0.5, 0.5, 0.5]}},
            "place": {"program": "place", "inputs": {"t": {"buffer": "comp_t"}}}
        },
        "programs": {
            "place": {
                "dispatch": 8,
                "schedule": "install",
                "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) { t_store(c.id.x, float3(float(c.id.x), 0., 0.)); }"
            }
        },
        "nodes": [
            {"name": "cam", "type": "camera", "translation": [0, 0, 5], "target": [0, 0, 0]},
            {"name": "env", "type": "light", "shape": "environment", "energy": 1.0},
            {"name": "glass_many", "type": "mesh", "geometry": "tri", "materials": ["glass"], "instances": {"attributes": {"TRANSLATION": "authored_t"}}},
            {"name": "comp_many", "type": "mesh", "geometry": "tri", "materials": ["opaque"], "instances": {"attributes": {"TRANSLATION": "comp_t"}}}
        ]
    });
    let installed = r.install(v2::from_test_value(scene)?, Path::new("."))?;
    let compute = installed.compute.as_ref().context("expected compute runtime")?;
    assert_eq!(installed.draws.len(), authored + 1);
    let computed_count = (0..installed.draws.len()).filter(|&i| compute.computed_draw(i)).count();
    assert_eq!(computed_count, 1);
    assert_eq!(installed.dynamic_objects.len(), 1);
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn rigid_pair_offsets_superblock_scan_covers_single_tile_and_saturates() -> Result<()> {
    use serde_json::json;
    use vork_scene::libraries::rigid_receipt as receipt;

    let r = crate::test_renderer()?;
    let source = vork_scene::libraries::compute_program("sim/rigid_pair_offsets")
        .context("missing sim/rigid_pair_offsets program")?;

    let run_phase2 = |body_count: u32, scan_super_in: &[u32], capacity: u32| -> Result<(Vec<u32>, u32, Vec<u32>)> {
        let scene: v2::Scene = serde_json::from_value(json!({
            "version": 2,
            "nodes": [],
            "buffers": {
                "bounds_grew": {"type": "u32", "data": [1]},
                "event_count": {"type": "u32", "data": [0]},
                "event_words": {"type": "u32", "data": [0, 0, 0, 0, 0]},
                "capacities": {"type": "u32", "data": [capacity, 16]},
                "ccd_status": {"type": "u32", "data": vec![u32::MAX; receipt::STATUS_WORDS]},
                "pair_a": {"type": "u32", "dims": [capacity, 1, 1]},
                "counts": {"type": "u32", "data": [0]},
                "offsets": {"type": "u32", "data": [0]},
                "required": {"type": "u32", "data": [0xdead_beefu32]},
                "scan_blocks": {"type": "u32", "data": [0]},
                "scan_super": {"type": "u32", "data": scan_super_in},
                "remaining": {"type": "f32", "data": [1.0]}
            },
            "programs": {
                "scan": {"source": source, "schedule": "install", "dispatch": 64}
            },
            "materials": {
                "scan": {
                    "program": "scan",
                    "inputs": {
                        "bounds_grew": {"buffer": "bounds_grew"},
                        "skip_if_unmodified": 0,
                        "event_count": {"buffer": "event_count"},
                        "event_words": {"buffer": "event_words"},
                        "capacity": capacity,
                        "capacities": {"buffer": "capacities"},
                        "ccd_status": {"buffer": "ccd_status"},
                        "pair_a": {"buffer": "pair_a"},
                        "counts": {"buffer": "counts"},
                        "offsets": {"buffer": "offsets"},
                        "required": {"buffer": "required"},
                        "body_count": body_count,
                        "lanes": 64,
                        "phase": 2,
                        "scan_blocks": {"buffer": "scan_blocks"},
                        "scan_super": {"buffer": "scan_super"},
                        "remaining": {"buffer": "remaining"}
                    }
                }
            }
        }))?;
        let decoded = buffers::SceneBuffers::decode(&scene, Path::new("."))?;
        let attrs = ProgramBuffers::install(&r, &scene, &decoded)?;
        let _compute = Compute::test_install(
            &r,
            &scene,
            Path::new("."),
            Some(&attrs),
            &[],
            &[],
            &[],
            vork_time::Time::integer(24),
            1.,
        )?;
        let read_buf = |name: &str, len: usize| -> Result<Vec<u32>> {
            let span = &attrs.bindings[name].spans[0];
            read_words(&r, &attrs.storage[span.page as usize], u64::from(span.offset) * 4, len)
        };
        let super_out = read_buf("scan_super", scan_super_in.len())?;
        let required = read_buf("required", 1)?[0];
        let status = read_buf("ccd_status", receipt::STATUS_WORDS)?;
        Ok((super_out, required, status))
    };

    const TILE: u32 = 256;
    const MAX_SINGLE_TILE: u32 = TILE * TILE * TILE;

    // 1. Partial single-tile superblock count (5 superblocks, non-multiple of 4).
    let input_partial = [3u32, 5, 7, 11, 13];
    let (out_partial, req_partial, status_partial) =
        run_phase2(4 * TILE * TILE + 1, &input_partial, 100)?;
    assert_eq!(out_partial, vec![0, 3, 8, 15, 26], "partial superblock prefix mismatch");
    assert_eq!(req_partial, 39, "partial superblock total mismatch");
    assert_eq!(status_partial[receipt::FAIL_TICK], u32::MAX);

    // 2. Maximum supported single-tile boundary (256^3 bodies -> 256 superblocks).
    let input_256: Vec<u32> = (0..256u32).map(|i| (i % 7) + 1).collect();
    let (out_256, req_256, status_256) = run_phase2(MAX_SINGLE_TILE, &input_256, 10_000)?;
    let mut expected_256 = Vec::with_capacity(input_256.len());
    let mut acc = 0u32;
    for &v in &input_256 {
        expected_256.push(acc);
        acc = acc.saturating_add(v);
    }
    assert_eq!(out_256, expected_256, "256-superblock prefix mismatch");
    assert_eq!(req_256, acc, "256-superblock total mismatch");
    assert_eq!(status_256[receipt::FAIL_TICK], u32::MAX);

    // 3. Saturating accumulation within the supported 256-superblock tile
    //    (intra-lane, cross-lane prefix, published demand, and overflow receipt).
    let mut input_sat = vec![0u32; 256];
    input_sat[0] = u32::MAX - 5;
    input_sat[1] = 2;
    input_sat[254] = 10;
    input_sat[255] = 7;
    let (out_sat, req_sat, status_sat) = run_phase2(MAX_SINGLE_TILE, &input_sat, 100)?;
    let mut expected_sat = vec![u32::MAX - 3; 256];
    expected_sat[0] = 0;
    expected_sat[1] = u32::MAX - 5;
    expected_sat[255] = u32::MAX;
    assert_eq!(out_sat, expected_sat, "saturating prefix within single tile");
    assert_eq!(req_sat, u32::MAX, "saturating total within single tile");
    assert_eq!(status_sat[receipt::FAIL_TICK], 0);
    assert_eq!(status_sat[receipt::FAIL_REQUIRED], u32::MAX);

    Ok(())
}

#[test]
fn contiguous_compute_link_eliminates_page_switches_and_unused_atomics() -> Result<()> {
    let r = pollster::block_on(Renderer::create(
        crate::DeviceNeeds::ALL,
        crate::DeviceMode::Noop(crate::NoopWork::Check { shaders: true }),
    ))?;
    let base = Path::new(".");
    // 1. Simulation shader with writable u32 and f32 buffers but ZERO atomic calls:
    //    must specialize reads/writes directly to vork_storage_* with no
    //    vork_binding_address, no page switch, and no atomic<u32>/atomic<f32>.
    let scene = crate::test_scene(serde_json::json!({
        "version": 2,
        "render": {},
        "nodes": [{"type": "camera"}],
        "buffers": {
            "a": {"type": "u32", "data": vec![1; 64]},
            "b": {"type": "f32", "data": vec![2.0; 64]},
            "c": {"type": "u32", "data": vec![0; 64]}
        },
        "simulation": {
            "dt": "1/60",
            "t0": 0,
            "seed": 1,
            "state": ["a", "b", "c"],
            "init": ["step"],
            "steps": ["step"]
        },
        "programs": {
            "step": {
                "schedule": "simulation",
                "dispatch": 64,
                "source": "struct Inputs {}; void compute(ComputeContext ctx, Inputs i) { uint j = ctx.id.x; c_store(j, a_load(j) + asuint(b_load(j)) + previous_a_load(j)); }"
            }
        },
        "materials": {
            "step": {
                "program": "step",
                "inputs": {
                    "a": {"buffer": "a"},
                    "b": {"buffer": "b"},
                    "c": {"buffer": "c"}
                }
            }
        }
    }), base)?;
    let decoded = buffers::SceneBuffers::decode(&scene, base)?;
    let named = ProgramBuffers::install_with_page_limit(&r, &scene, &decoded, 256)?;
    let sim_index = PrepareSimIndex::new(&scene);
    let cache = PrepareCache::default();
    let prepared = prepare_program(
        &r, &scene, base, &named, &named, None, false,
        &scene.materials["step"], &scene.programs["step"], &sim_index, &cache,
    )?;
    let wgsl = &prepared.artifact.wgsl;
    assert!(prepared.used.len() >= 2, "expected multi-page layout");
    assert!(!wgsl.contains("vork_binding_address("), "expected direct storage addressing, got:\n{wgsl}");
    assert!(!wgsl.contains("vork_page_read("), "expected direct storage loads");
    assert!(!wgsl.contains("vork_previous_read("), "expected direct previous loads");
    assert!(!wgsl.contains("vork_page_write("), "expected direct storage stores");
    assert!(!wgsl.contains("vork_page_atomic("), "expected no atomic helper when unused");
    assert!(!wgsl.contains("atomic<"), "expected non-atomic storage buffers when shader calls no atomics");
    assert!(!wgsl.contains("const slots ="), "expected no const slots lookup table");
    // Validate the specialized WGSL parses and passes Naga validation cleanly.
    let module = wgpu::naga::front::wgsl::parse_str(wgsl)
        .map_err(|e| anyhow::anyhow!(e.emit_to_string(wgsl)))?;
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    ).validate(&module)?;

    // 2. Simulation shader that DOES call u32 atomic_add on `c` while reading `a` and `b`:
    //    only `c`'s page becomes atomic and uses a direct per-slot atomic helper
    //    without an outer page switch.
    let atomic_scene = crate::test_scene(serde_json::json!({
        "version": 2,
        "render": {},
        "nodes": [{"type": "camera"}],
        "buffers": {
            "a": {"type": "u32", "data": vec![1; 64]},
            "b": {"type": "u32", "data": vec![2; 64]},
            "c": {"type": "u32", "data": vec![0; 64]}
        },
        "simulation": {
            "dt": "1/60",
            "t0": 0,
            "seed": 1,
            "state": ["a", "b", "c"],
            "init": ["step"],
            "steps": ["step"]
        },
        "programs": {
            "step": {
                "schedule": "simulation",
                "dispatch": 64,
                "source": "struct Inputs {}; void compute(ComputeContext ctx, Inputs i) { uint j = ctx.id.x; c_atomic_add(0u, a_load(j) + b_load(j)); }"
            }
        },
        "materials": {
            "step": {
                "program": "step",
                "inputs": {
                    "a": {"buffer": "a"},
                    "b": {"buffer": "b"},
                    "c": {"buffer": "c"}
                }
            }
        }
    }), base)?;
    let decoded_a = buffers::SceneBuffers::decode(&atomic_scene, base)?;
    let named_a = ProgramBuffers::install_with_page_limit(&r, &atomic_scene, &decoded_a, 256)?;
    let sim_index_a = PrepareSimIndex::new(&atomic_scene);
    let prepared_a = prepare_program(
        &r, &atomic_scene, base, &named_a, &named_a, None, false,
        &atomic_scene.materials["step"], &atomic_scene.programs["step"], &sim_index_a, &cache,
    )?;
    let wgsl_a = &prepared_a.artifact.wgsl;
    assert!(!wgsl_a.contains("vork_binding_address("), "expected direct atomic addressing");
    assert!(!wgsl_a.contains("vork_page_atomic("), "expected direct per-slot atomic helper");
    assert!(wgsl_a.contains("vork_page_atomic_slot_"), "expected specialized atomic slot helper");
    assert_eq!(
        wgsl_a.lines().filter(|l| l.contains("vork_storage_") && l.contains("array<atomic<u32>>")).count(),
        1,
        "only c's storage page should be atomic<u32>"
    );
    let module_a = wgpu::naga::front::wgsl::parse_str(wgsl_a)
        .map_err(|e| anyhow::anyhow!(e.emit_to_string(wgsl_a)))?;
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    ).validate(&module_a)?;
    Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn hidden_particle_collider_catches_particles_without_exposing_to_public_trace() -> Result<()> {
    let r = crate::test_renderer()?;
    let base = serde_json::json!({
        "version": 2,
        "buffers": {
            "probe_hits": {"type": "u32", "data": [99, 99, 99]},
        },
        "geometry": {
            "floor_geo": {"std": "box", "size": [6.0, 0.2, 6.0]},
            "vis_geo": {"std": "box", "size": [1.0, 0.2, 1.0]},
            "spawn_geo": {"std": "box", "size": [0.05, 0.05, 0.05]},
        },
        "materials": {
            "red": {"inputs": {"base_color": [1.0, 0.0, 0.0], "emission_color": [1.0, 0.0, 0.0], "emission_luminance": 2.0}},
        },
        "programs": {
            "probe": {
                "source": "import vork; struct Inputs {}; void compute(ComputeContext c, Inputs i) {\n\
                    let by_id = trace(float3(0., 1., 0.), float3(0., -1., 0.), 0., 5., 255u, 10u);\n\
                    let cam_id = trace(float3(0., 1., 0.), float3(0., -1., 0.), 0., 5., 1u, 10u);\n\
                    let vis_only = trace(float3(4.5, 1., 0.), float3(0., -1., 0.), 0., 5., 255u, 10u);\n\
                    probe_hits_store(0u, by_id.hit ? 1u : 0u);\n\
                    probe_hits_store(1u, cam_id.hit ? 1u : 0u);\n\
                    probe_hits_store(2u, vis_only.hit ? 1u : 0u);\n\
                }",
                "schedule": "simulation",
                "dispatch": 1,
            },
        },
        "nodes": [
            {"type": "camera", "name": "cam", "translation": [0.0, 1.5, 2.0], "target": [0.0, 0.0, 0.0]},
            {"type": "mesh", "name": "emitter_box", "geometry": "spawn_geo", "translation": [0.0, 0.35, 0.0], "visible": false},
            {
                "type": "node",
                "name": "hidden_group",
                "visible": false,
                "children": [
                    {"type": "mesh", "name": "pcol_floor", "geometry": "floor_geo", "translation": [0.0, -0.1, 0.0], "pass_index": 10, "materials": ["red"]}
                ]
            },
            {"type": "mesh", "name": "vis_pad", "geometry": "vis_geo", "translation": [4.5, -0.1, 0.0], "pass_index": 10},
        ],
        "render": {"camera": "cam", "resolution": [32, 32], "fps": 24, "duration": 0.5},
    });
    let request = serde_json::json!({
        "scene": base,
        "options": {
            "name": "grit",
            "dt": "1/120",
            "rate": 120,
            "lifetime": 1.0,
            "gravity": [0.0, -9.81, 0.0],
            "emitter": {"type": "vertices", "node": "emitter_box"},
            "collider": {"object": 10, "response": "stick"},
        },
    });
    let reply = vork_std::sim::evaluate("particles", &request.to_string())?;
    let mut doc = reply["scene"].clone();
    doc["materials"]["probe"] = serde_json::json!({"program": "probe", "inputs": {"probe_hits": {"buffer": "probe_hits"}}});
    doc["simulation"]["state"].as_array_mut().unwrap().push(serde_json::json!("probe_hits"));
    doc["simulation"]["steps"].as_array_mut().unwrap().push(serde_json::json!("probe"));
    let mut scene = crate::test_scene(doc, Path::new("."))?;
    scene.render.settings = vork_scene::Settings::for_test_profile("std/path", Default::default());
    scene.render.settings.samples = 1;
    scene.render.settings.disable_denoiser();
    let installed = r.install(scene, Path::new("."))?;
    let compute = installed.compute.as_ref().context("missing compute")?;
    let mut frame = installed.create_frame_slot(&r, Default::default())?;
    frame.submit(&installed, &r, 0.45)?;
    let image = frame.collect(&r)?;
    // Hidden collider floor (bright red emissive) must stay invisible to camera rays.
    let red_pixels = image.rgba.chunks_exact(4).filter(|p| p[0] > 180 && p[1] < 40 && p[2] < 40).count();
    assert_eq!(red_pixels, 0, "hidden collider proxy must not render into camera rays");

    let read_buf = |name: &str| -> Result<Vec<u32>> {
        let cursor = compute.cursor.lock().unwrap();
        let mut out = Vec::new();
        for (buf, offset, bytes) in compute.committed_column(&cursor, name)? {
            out.extend(read_words(&r, buf, offset, (bytes / 4) as usize)?);
        }
        Ok(out)
    };
    let probe = read_buf("probe_hits")?;
    assert_eq!(probe, vec![0, 0, 1], "public trace() must miss hidden collider (by_id and wildcard) while hitting visible sibling with same pass_index: {probe:?}");

    let count = read_buf("grit_count")?[0] as usize;
    assert!(count >= 40, "expected live particles at t=0.45s, got {count}");
    let centres = read_buf("grit_centres")?;
    let ys: Vec<f32> = (0..count).map(|i| f32::from_bits(centres[i * 3 + 1])).collect();
    let min_y = ys.iter().copied().fold(f32::INFINITY, f32::min);
    let stuck_count = read_buf("grit_stuck")?.into_iter().filter(|&v| v != 0).count();
    assert!(min_y >= -0.005, "particles fell through hidden collider floor: min_y={min_y}");
    assert!(stuck_count >= 10, "expected particles stuck on hidden floor, got stuck_count={stuck_count}");

    // Also verify wildcard trace(..., 255u) stays blind to hidden colliders when both share a ComputeSnapshot.
    let wild_doc = serde_json::json!({
        "version": 2,
        "buffers": {"wild_hits": {"type": "u32", "data": [99, 99, 99]}},
        "geometry": {
            "floor_geo": {"std": "box", "size": [2.0, 0.2, 2.0]},
            "vis_geo": {"std": "box", "size": [1.0, 0.2, 1.0]},
        },
        "programs": {
            "wild_probe": {
                "source": "import vork; struct Inputs {}; void compute(ComputeContext c, Inputs i) {\n\
                    let col = _vork_trace_collider(float3(0., 1., 0.), float3(0., -1., 0.), 0., 5., 10u);\n\
                    let wild_hidden = trace(float3(0., 1., 0.), float3(0., -1., 0.), 0., 5., 255u);\n\
                    let wild_vis = trace(float3(4.5, 1., 0.), float3(0., -1., 0.), 0., 5., 255u);\n\
                    wild_hits_store(0u, col.hit ? 1u : 0u);\n\
                    wild_hits_store(1u, wild_hidden.hit ? 1u : 0u);\n\
                    wild_hits_store(2u, wild_vis.hit ? 1u : 0u);\n\
                }",
                "schedule": "simulation",
                "dispatch": 1,
            },
        },
        "materials": {"wild_probe": {"program": "wild_probe", "inputs": {"wild_hits": {"buffer": "wild_hits"}}}},
        "simulation": {"t0": 0.0, "dt": "1/24", "seed": 1, "state": ["wild_hits"], "init": ["wild_probe"], "steps": ["wild_probe"]},
        "nodes": [
            {"type": "camera", "name": "cam", "translation": [0.0, 1.5, 2.0], "target": [0.0, 0.0, 0.0]},
            {"type": "mesh", "name": "pcol_floor", "geometry": "floor_geo", "translation": [0.0, -0.1, 0.0], "pass_index": 10, "visible": false},
            {"type": "mesh", "name": "vis_pad", "geometry": "vis_geo", "translation": [4.5, -0.1, 0.0], "pass_index": 11},
        ],
        "render": {"camera": "cam", "resolution": [16, 16], "fps": 24, "duration": 0.2},
    });
    let mut wild_scene = crate::test_scene(wild_doc, Path::new("."))?;
    wild_scene.render.settings = vork_scene::Settings::for_test_profile("std/path", Default::default());
    wild_scene.render.settings.samples = 1;
    wild_scene.render.settings.disable_denoiser();
    let wild_installed = r.install(wild_scene, Path::new("."))?;
    let wild_compute = wild_installed.compute.as_ref().context("missing wild compute")?;
    let mut wild_frame = wild_installed.create_frame_slot(&r, Default::default())?;
    wild_frame.submit(&wild_installed, &r, 0.1)?;
    wild_frame.collect(&r)?;
    let wild_hits = {
        let cursor = wild_compute.cursor.lock().unwrap();
        let mut out = Vec::new();
        for (buf, offset, bytes) in wild_compute.committed_column(&cursor, "wild_hits")? {
            out.extend(read_words(&r, buf, offset, (bytes / 4) as usize)?);
        }
        out
    };
    assert_eq!(wild_hits, vec![1, 0, 1], "wildcard public trace must miss hidden collider while hitting visible mesh: {wild_hits:?}");
    Ok(())
}
