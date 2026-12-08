#[test]
#[ignore = "requires a supported GPU and pinned Slang"]
fn take_setup_warms_rigid_layouts() -> Result<()> {
    let renderer = crate::test_renderer()?;
    renderer.warm_compute_recipe(vork_scene::libraries::RIGID_RECIPE)?;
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

#[test]
#[ignore = "GPU phase timing through bench/bench; VORK_WATER_SCENE names the frozen fluid scene"]
fn fluid_step_timing() -> Result<()> {
    let path=PathBuf::from(std::env::var_os("VORK_WATER_SCENE").context("VORK_WATER_SCENE is required")?);
    let scene=Scene::from_json(&std::fs::read(&path)?)?;
    let base=path.parent().unwrap();let r=Renderer::new()?;
    ensure!(r.device.features().contains(wgpu::Features::TIMESTAMP_QUERY),"fluid timing needs GPU timestamps");
    let decoded=buffers::SceneBuffers::decode(&scene,base)?;
    let attrs=ProgramBuffers::install(&r,&scene,&decoded)?;
    let compute=Compute::test_install(&r,&scene,base,Some(&attrs),&[],&[],&[],vork_time::Time::integer(24),1.)?.context("fluid compute")?;
    let sim=compute.simulation.as_ref().context("fluid simulation")?;
    let split=sim.steps.iter().position(|name|name=="marker_advect").context("fluid marker advancement")?+1;
    let mut cursor=compute.cursor.lock().unwrap();r.wait(None)?;
    let mut totals=[0.;2];
    for tick in 0..6 {
        for (phase,names) in [&sim.steps[..split],&sim.steps[split..]].into_iter().enumerate() {
            let mut encoder=r.device.create_command_encoder(&Default::default());
            compute.set_tick(&mut encoder,tick,sim.t0.as_f64()+f64::from(tick)*sim.dt.as_f64(),sim.dt.as_f64(),sim.seed);
            let mut timer = SubmissionTimer::new(&compute);
            timer.stamp(&mut encoder, false);
            compute.execute_names(&mut encoder,&mut cursor,names,(sim.t0.as_f64()+f64::from(tick)*sim.dt.as_f64()) as f32,None,&mut |encoder| compute.submit(encoder))?;
            compute.close_interval(&mut cursor, &mut encoder);
            timer.finish(&mut encoder, 1, compute.timestamp_period);
            let submission=r.queue.submit([encoder.finish()]);r.wait(Some(submission))?;
            let gpu_ms=timer.slots[0].1.value().context("missing fluid phase GPU timestamps")?;
            if tick>0 {totals[phase]+=gpu_ms;}
        }
    }
    // Failed publication is not a fast simulation. Check both generations of
    // the fluid library's receipts before reporting any measurement.
    for (name,element,expected) in [("correction",3,1_f32.to_bits()),("fluid_status",0,0)] {
        let Some(binding)=attrs.bindings.get(name) else {continue};
        let span=binding.spans.iter().find(|span|element>=span.first && element<span.first+span.count).context("fluid timing receipt")?;
        let readback=r.device.create_buffer(&wgpu::BufferDescriptor {label:Some("fluid timing validity"),size:4,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
        let mut encoder=r.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&attrs.storage[span.page as usize],u64::from(span.offset+element-span.first)*4,&readback,0,4);
        let submission=r.queue.submit([encoder.finish()]);let(tx,rx)=std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read,..,move |value|{let _=tx.send(value);});r.wait(Some(submission))?;rx.recv()??;
        let data=readback.get_mapped_range(..);let actual=u32::from_le_bytes(data[..4].try_into().unwrap());drop(data);readback.unmap();
        ensure!(actual==expected,"{name} refused fluid timing: {actual:#x}");
    }
    let _ = writeln!(std::io::stderr(), "FLUID_STEP_TIMING {}",serde_json::json!({"simulation_gpu_ms":totals[0]/5.,"reconstruction_gpu_ms":totals[1]/5.,"step_gpu_ms":(totals[0]+totals[1])/5.,"steps":5,"warmup_steps":1}));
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
