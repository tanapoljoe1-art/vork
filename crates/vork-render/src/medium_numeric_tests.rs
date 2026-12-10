use super::*;
use wgpu::util::DeviceExt;

/// Signed crossings must cancel outside a closed carrier, including rays through
/// tangent edges and vertices, independently of face diagonals and orientation.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn medium_boundary_winding_matches_closed_carrier_membership() -> Result<()> {
    let r=crate::test_renderer()?;
    let mut cases=Vec::<[f32;4]>::new();
    for (scale,translation) in [([1.,1.,1.],[0.,0.,0.]),([0.25,4.,2.],[8.,-4.,2.]),([-2.,0.5,4.],[-8.,2.,-4.])] {
        for diagonal in [0.,1.] {for reverse in [0.,1.] {
            for x in [-3.,0.,3.] {for y in [-3.,0.,3.] {for z in [-3.,0.,3.] {
                for dx in -2..=2 {for dy in -2..=2 {for dz in -2..=2 {
                    if dx==0 && dy==0 && dz==0 {continue;}
                    let origin=[x,y,z];let direction=[dx as f32,dy as f32,dz as f32];
                    let expected=if origin==[0.;3] {1.} else {0.};
                    cases.extend([
                        [x*scale[0]+translation[0],y*scale[1]+translation[1],z*scale[2]+translation[2],expected],
                        [direction[0]*scale[0],direction[1]*scale[1],direction[2]*scale[2],0.],
                        [scale[0],scale[1],scale[2],diagonal],
                        [translation[0],translation[1],translation[2],reverse],
                    ]);
                }}}
            }}}
        }}
    }
    let source=r#"
import vork_medium_domain;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> values;
[[vk::binding(1,0)]] StructuredBuffer<float4> cases;
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    let origin=cases[id.x*4u].xyz;let direction=cases[id.x*4u+1u].xyz;
    let scale=cases[id.x*4u+2u];let translation=cases[id.x*4u+3u];
    float3 vertices[8]={float3(-1.,-1.,-1.),float3(1.,-1.,-1.),float3(1.,1.,-1.),float3(-1.,1.,-1.),
        float3(-1.,-1.,1.),float3(1.,-1.,1.),float3(1.,1.,1.),float3(-1.,1.,1.)};
    uint4 faces[6]={uint4(0,3,2,1),uint4(4,5,6,7),uint4(0,4,7,3),uint4(1,2,6,5),uint4(0,1,5,4),uint4(3,7,6,2)};
    var winding=0.;
    for(var face=0u;face<6u;face++) {for(var half=0u;half<2u;half++) {
        let q=faces[face];
        var indices=scale.w==0. ? (half==0u ? uint3(q.x,q.y,q.z) : uint3(q.x,q.z,q.w))
            : (half==0u ? uint3(q.y,q.z,q.w) : uint3(q.y,q.w,q.x));
        if(translation.w!=0.) {indices=indices.xzy;}
        let a=vertices[indices.x]*scale.xyz+translation.xyz;
        let b=vertices[indices.y]*scale.xyz+translation.xyz;
        let c=vertices[indices.z]*scale.xyz+translation.xyz;
        let edge1=b-a;let edge2=c-a;let determinant=dot(edge1,cross(direction,edge2));
        if(abs(determinant)<=1e-20 || !volume_crosses(a,b,c,origin,direction)) {continue;}
        let distance=dot(edge2,cross(origin-a,edge1))/determinant;
        if(distance>0.) {winding+=sign(determinant);}
    }}
    values[id.x]=float4(winding,0.,0.,0.);
}"#;
    let count=cases.len()/4;let bytes=(count*16) as u64;
    let output=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:Some("medium boundary winding"),size:bytes,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
    let input=r.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:None,contents:bytemuck::cast_slice(&cases),usage:wgpu::BufferUsages::STORAGE});
    let readback=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:None,size:bytes,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
    let entries=[pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false}),pipelines::buffer_entry(1,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:true})];
    let pipeline=test_pipeline(&r,source,&Native::default(),&entries,(1,1,1))?;
    let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[entry(0,output.as_entire_binding()),entry(1,input.as_entire_binding())]});
    let mut encoder=r.device.create_command_encoder(&Default::default());
    {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(count as u32,1,1);}
    encoder.copy_buffer_to_buffer(&output,0,&readback,0,bytes);
    let submission=r.queue.submit([encoder.finish()]);let (tx,rx)=std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read,..,move |v| {let _=tx.send(v);});r.device.poll(wgpu::PollType::Wait {submission_index:Some(submission),timeout:None})?;rx.recv()??;
    let mapped=readback.get_mapped_range(..);let values:&[[f32;4]]=bytemuck::cast_slice(&mapped);
    for (i,case) in cases.chunks_exact(4).enumerate() {
        assert_eq!(values[i][0].abs(),case[0][3],"closed-carrier winding case {i}: {case:?}");
    }
    r.errors.check()?;Ok(())
}

#[test]
#[ignore = "requires pinned Slang and Vulkan (lavapipe works)"]
fn path_medium_free_flight_and_phase() -> Result<()> {
    let r = crate::test_renderer()?;
    let source=r#"
import path_medium;
import vork_medium_point;
import vork_constants;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> values;
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    if(id.x==0u) {
        var sigma=16777216.;var bound=sigma;var reverse=0.;
        for(var j=0u;j<6u;j++) {sigma+=1.25;bound=medium_majorant_add(bound,1.25);reverse+=1.25;}
        reverse+=16777216.;
        values[27]=float4(sigma,bound,reverse,medium_majorant_add(0.,0.));
        values[28]=float4(medium_sample_majorant(float3(asfloat(1u)),float3(0.)),medium_phase(.999,1.),medium_phase(-.999,-1.),medium_phase(1.,1.));
        let extreme=2e38;
        let flight=medium_free_flight(float3(extreme),2.,float2(.5,.2));
        values[29]=float4(medium_channel_mean(float3(extreme*.8))/extreme,
            medium_channel_mean(float3(REG_FP32_MAX))/REG_FP32_MAX,
            flight.weight.x*medium_rescale(float3(extreme),flight.log_scale).x, float(flight.event));
        let chromatic=float3(2e38,1e38,0.);
        let cflight=medium_free_flight(chromatic,2.,float2(.1,.2));
        let cprod=cflight.weight*medium_rescale(chromatic,cflight.log_scale);
        values[30]=float4(cprod,float(cflight.event));
        let low=float3(2e-38);
        let lflight=medium_free_flight(low,REG_FP32_MAX,float2(.5,.99),true);
        let maxflight=medium_free_flight(float3(REG_FP32_MAX),2.,float2(.5,0.));
        values[31]=float4(lflight.weight.x*medium_rescale(low,lflight.log_scale).x, float(lflight.event),
            maxflight.weight.x*medium_rescale(float3(REG_FP32_MAX),maxflight.log_scale).x, float(maxflight.event));
    }
    float gs[9]={-1.,-.999,-.6,-.000001,0.,.000001,.6,.999,1.};
    let g=gs[id.x];let sigma=id.x%3u==0u ? float3(0.) : id.x%3u==1u ? float3(.2,.8,1.3) : float3(0.,.7,1.2);
    var survival=float3(0.);var collisions=float3(0.);var mean=0.;var second=0.;var norm=0.;
    for (var i=0u;i<8192u;i++) {
        let u=(float(i)+.5)/8192.;
        for (var c=0u;c<3u;c++) {
            let flight=medium_free_flight(sigma,2.,float2((float(c)+.5)/3.,u));
            if (flight.event) {collisions+=flight.weight*(sigma*.7);}else{survival+=flight.weight;}
        }
        let phase=medium_phase_sample(g,u);mean+=phase.cosine;second+=phase.cosine*phase.cosine;
        if(abs(g)<=.6) {norm+=medium_phase(g,2.*u-1.)*4.*REG_PI;}
    }
    values[id.x*3u]=float4(survival/24576.,0.);
    values[id.x*3u+1u]=float4(collisions/24576.,0.);
    values[id.x*3u+2u]=float4(mean/8192.,second/8192.,norm/8192.,medium_phase_sample(g,.5).delta ? 1. : 0.);
}"#;
    let bytes=32*16;
    let output=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:Some("path medium measures"),size:bytes,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
    let readback=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:None,size:bytes,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
    let entries=[pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false})];
    let pipeline=test_pipeline(&r,source,&Native::default(),&entries,(1,1,1))?;
    let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[entry(0,output.as_entire_binding())]});
    let mut encoder=r.device.create_command_encoder(&Default::default());
    {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(9,1,1);}
    encoder.copy_buffer_to_buffer(&output,0,&readback,0,bytes);
    let submission=r.queue.submit([encoder.finish()]);let (tx,rx)=std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read,..,move |v| {let _=tx.send(v);});
    r.device.poll(wgpu::PollType::Wait {submission_index:Some(submission),timeout:None})?;rx.recv()??;
    let mapped=readback.get_mapped_range(..);let values:&[[f32;4]]=bytemuck::cast_slice(&mapped);
    assert!(values[27][2]<values[27][0],"regression must expose reversed-order underbound");
    assert!(values[27][1]>=values[27][0],"outward bound must cover coefficient accumulation");
    assert_eq!(values[27][3],0.);
    assert_eq!(values[28][0],f32::MIN_POSITIVE);
    let g=f64::from(0.999_f32);let peak=(1.+g)/(4.*std::f64::consts::PI*(1.-g).powi(2));
    for c in [1,2] {assert!((f64::from(values[28][c])/peak-1.).abs()<1e-5,"HG peak {:?} != {peak}",values[28]);}
    assert_eq!(values[28][3],0.); // Delta has no finite solid-angle density.
    assert!((values[29][0]-0.8).abs()<1e-6,"extreme density: {:?}",values[29]);
    assert_eq!(values[29][1],1.,"maximum finite density");
    assert!((values[29][2]-1.).abs()<1e-5,"extreme flight weight: {:?}",values[29]);
    assert_eq!(values[29][3],1.,"extreme flight must collide");
    let t_y = (0.8_f64).sqrt();
    let mean_c = (2. * 0.8 + t_y) / 3.;
    assert!((f64::from(values[30][0]) - 2. * 0.8 / mean_c).abs() < 1e-5, "chromatic extreme flight: {:?}", values[30]);
    assert!((f64::from(values[30][1]) - t_y / mean_c).abs() < 1e-5, "chromatic extreme flight: {:?}", values[30]);
    assert_eq!(values[30][2], 0., "zero-extinction chromatic channel: {:?}", values[30]);
    assert_eq!(values[30][3], 1., "chromatic extreme flight must collide");
    assert!((values[31][0] - 1.).abs() < 1e-5, "extreme low flight weight: {:?}", values[31]);
    assert_eq!(values[31][1], 1., "extreme low flight must collide");
    assert!((values[31][2] - 1.).abs() < 1e-5, "FP32_MAX flight weight: {:?}", values[31]);
    assert_eq!(values[31][3], 1., "FP32_MAX flight must collide");
    for (i,g) in [-1_f32,-0.999,-0.6,-0.000001,0.,0.000001,0.6,0.999,1.].into_iter().enumerate() {
        let sigma=match i%3 {0=>[0_f32;3],1=>[0.2,0.8,1.3],_=>[0.,0.7,1.2]};
        for c in 0..3 {
            let survival=(-2.*sigma[c]).exp();
            assert!((values[i*3][c]-survival).abs()<0.001,"survival {i}/{c}: {:?}",values[i*3]);
            assert!((values[i*3+1][c]-0.7*(1.-survival)).abs()<0.001,"collision {i}/{c}: {:?}",values[i*3+1]);
        }
        let moments=values[i*3+2];
        assert!((moments[0]-g).abs()<0.001,"phase mean {g}: {moments:?}");
        assert!((moments[1]-(1.+2.*g*g)/3.).abs()<0.001,"phase second {g}: {moments:?}");
        if g.abs()<=0.6 {assert!((moments[2]-1.).abs()<0.001,"phase integral {g}: {moments:?}");}
        assert_eq!(moments[3],if g.abs()==1. {1.}else{0.});
    }
    r.errors.check()?;Ok(())
}

/// Compare retained exponential optical-depth numerics to an f64 reference.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn exponential_optical_depth_matches_f64_in_all_ray_limits() -> Result<()> {
    let r = crate::test_renderer()?;
    let source=r#"
import vork_constants;
import vork_medium_point;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> values;
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    if(id.x==8u) {
        let tau=medium_optical_depth(MediumExtinction(float3(1.),float3(REG_FP32_MAX)),2.);
        values[id.x]=float4(tau,0.);return;
    }
    if(id.x==7u) {
        let coefficient=medium_exponential_coefficient(float3(0.,1.,2.),1000.);
        values[id.x]=float4(coefficient,medium_exponential_tau(1.,1000.,-1.,0.,true));return;
    }
    float slopes[7]={0.,1.0e-7,-1.0e-7,.7,-.7,10.,-10.};let slope=slopes[id.x];
    let log_density=id.x==0u ? -81. : -.3;
    let a=id.x==0u ? 1.0e35 : .4;let length=2.;
    let full=medium_exponential_tau(a,log_density,slope,length,false);
    let split=medium_exponential_tau(a,log_density,slope,.3,false)+medium_exponential_tau(a,log_density+slope*.3,slope,1.7,false);
    values[id.x]=float4(full,split,medium_exponential_tau(a,log_density,slope,0.,true),medium_exponential_tau(0.,log_density,slope,0.,true));
}"#;
    let bytes=9*16;
    let output=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:Some("exponential optical depth"),size:bytes,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
    let readback=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:None,size:bytes,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
    let entries=[pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false})];
    let pipeline=test_pipeline(&r,source,&Native::default(),&entries,(1,1,1))?;
    let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[entry(0,output.as_entire_binding())]});
    let mut encoder=r.device.create_command_encoder(&Default::default());
    {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(9,1,1);}
    encoder.copy_buffer_to_buffer(&output,0,&readback,0,bytes);
    let submission=r.queue.submit([encoder.finish()]);let (tx,rx)=std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read,..,move |v| {let _=tx.send(v);});
    r.device.poll(wgpu::PollType::Wait {submission_index:Some(submission),timeout:None})?;rx.recv()??;
    let mapped=readback.get_mapped_range(..);let values:&[[f32;4]]=bytemuck::cast_slice(&mapped);
    for (i,slope) in [0_f64,1.0e-7,-1.0e-7,0.7,-0.7,10.,-10.].into_iter().enumerate() {
        let sigma=if i==0 {1.0e35*(-81_f64).exp()} else {0.4*(-0.3_f64).exp()};
        let expected=sigma*if slope==0. {2.} else {(2.*slope).exp_m1()/slope};
        for &actual in &values[i][..2] {assert!((f64::from(actual)/expected-1.).abs()<1.0e-5,"case {i}: {:?}, expected {expected}",values[i]);}
        if slope>=0. {assert!(values[i][2].is_infinite());}
        else {assert!((f64::from(values[i][2])/(sigma/-slope)-1.).abs()<1.0e-5);}
        assert_eq!(values[i][3],0.);
    }
    assert!(values[8][..3].iter().all(|v|v.is_infinite() && *v>0.),"opaque optical depth must reconstruct without a nonfinite source");
    assert_eq!(values[8][3],0.);
    assert_eq!(values[7],[0.,f32::MAX,f32::MAX,f32::MAX],"exponential saturation must stay finite after rounded exp");
    Ok(())
}



#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn exponential_free_flights_invert_integrated_majorants()->Result<()> {
    let r = crate::test_renderer()?;
    let mut cases=Vec::<[f32;4]>::new();
    for slope in [0.,1e-7,-1e-7,0.7,-0.7,10.,-10.] {
        for log_density in [-20.,-0.3,20.] {for optical in [1e-5,0.4,20.] {for limit in [2.,f32::MAX] {
            cases.extend([[0.,0.4,log_density,slope],[optical,limit,0.,0.]]);
        }}}
    }
    let source=r#"
import path_medium;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> values;
[[vk::binding(1,0)]] StructuredBuffer<float4> cases;
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    let p=cases[id.x*2u];let q=cases[id.x*2u+1u];
    let arrival=medium_log_distance(log(p.y)+p.z,p.w,q.x);
    let distance=arrival<0. ? q.y : min(arrival,q.y);
    values[id.x]=float4(distance,0.,0.,0.);
}"#;
    let bytes=(cases.len()/2*16) as u64;
    let output=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:Some("exponential free flights"),size:bytes,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
    let input=r.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:None,contents:bytemuck::cast_slice(&cases),usage:wgpu::BufferUsages::STORAGE});
    let readback=crate::gpu_memory::buffer(&r.device,&wgpu::BufferDescriptor {label:None,size:bytes,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
    let entries=[pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false}),pipelines::buffer_entry(1,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:true})];
    let pipeline=test_pipeline(&r,source,&Native::default(),&entries,(1,1,1))?;
    let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[entry(0,output.as_entire_binding()),entry(1,input.as_entire_binding())]});
    let mut encoder=r.device.create_command_encoder(&Default::default());
    {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups((cases.len()/2) as u32,1,1);}
    encoder.copy_buffer_to_buffer(&output,0,&readback,0,bytes);
    let submission=r.queue.submit([encoder.finish()]);let (tx,rx)=std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read,..,move |v| {let _=tx.send(v);});r.device.poll(wgpu::PollType::Wait {submission_index:Some(submission),timeout:None})?;rx.recv()??;
    let mapped=readback.get_mapped_range(..);let values:&[[f32;4]]=bytemuck::cast_slice(&mapped);
    for (i,c) in cases.chunks_exact(2).enumerate() {
        let [_,amplitude,log_density,slope]=c[0].map(f64::from);let optical=f64::from(c[1][0]);let limit=f64::from(c[1][1]);
        let tau=|distance:f64|amplitude*log_density.exp()*if slope==0. {distance}else{(slope*distance).exp_m1()/slope};
        let mut low=0.;let mut high=limit;
        if tau(limit)>optical {
            loop {let middle=low+(high-low)*0.5;if middle==low || middle==high {break;}if tau(middle)<optical {low=middle;}else{high=middle;}}
        }
        let actual=f64::from(values[i][0]);
        assert!((actual/high-1.).abs()<3e-4,"case {c:?}: {actual}, expected {high}");
    }
    r.errors.check()?;Ok(())
}

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn sparse_height_fog_free_flight_matches_analytic_depth() -> Result<()> {
    let r = crate::test_renderer()?;
    let length = 88_f64.exp() as f32;
    let expected = (-f64::from(length) * (-88_f64).exp()).exp();
    let source = r#"
import path_medium;
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> counts;
[[vk::binding(1,0)]] StructuredBuffer<float> limits;
uint mix_bits(uint x) {
    x ^= x >> 16u; x *= 0x7feb352du;
    x ^= x >> 15u; x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}
float random_unit(inout uint rng) {
    rng = mix_bits(rng+0x9e3779b9u);
    return float(rng >> 8u) * (1. / 16777216.);
}
[shader("compute")][numthreads(64,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    // Unit grey scattering and density, unit falloff, horizontal at y=88.
    let log_sigma = -88.;
    MediumRate rate = {};
    rate.add_log(log_sigma);
    let sigma = medium_scaled_density(float3(1.), log_sigma, rate.log_scale);
    let ratio = medium_collision_ratio(sigma, rate);
    uint rng = id.x;
    float cursor = 0.;
    uint proposals = 0u;
    for (;;) {
        let arrival = medium_log_distance(log_sigma, 0., -log(1.-random_unit(rng)));
        cursor += arrival;
        if (cursor >= limits[0]) {
            counts[id.x] = uint4(uint(proposals == 0u), 1u, 0u, 0u);
            return;
        }
        ++proposals;
        if (!(rate.scaled > 0.)) {
            counts[id.x] = uint4(0u, 0u, 1u, 0u);
            return;
        }
        if (random_unit(rng) < medium_channel_mean(ratio)) {
            counts[id.x] = uint4(0u);
            return;
        }
    }
}
"#;
    const TRIALS: u32 = 65_536;
    let size = u64::from(TRIALS) * 16;
    let output = gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
        label: Some("sparse height fog flight counts"), size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let input = r.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents: bytemuck::bytes_of(&length), usage: wgpu::BufferUsages::STORAGE,
    });
    let readback = gpu_memory::buffer(&r.device, &wgpu::BufferDescriptor {
        label: None, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let entries = [
        pipelines::buffer_entry(0, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: false }),
        pipelines::buffer_entry(1, wgpu::ShaderStages::COMPUTE, wgpu::BufferBindingType::Storage { read_only: true }),
    ];
    let pipeline = test_pipeline(&r, source, &Native::default(), &entries, (64, 1, 1))?;
    let bind = r.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipeline.get_bind_group_layout(0),
        entries: &[entry(0, output.as_entire_binding()), entry(1, input.as_entire_binding())],
    });
    let mut encoder = r.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(TRIALS / 64, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    let submission = r.queue.submit([encoder.finish()]);
    let (send, receive) = std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |result| { let _ = send.send(result); });
    r.wait(Some(submission))?;
    receive.recv()??;
    let mapped = readback.get_mapped_range(..);
    let (mut proposals, mut collisions, mut invalid) = (0, 0, 0);
    for &[proposal_survived, collision_survived, invalid_rate, _] in bytemuck::cast_slice::<_, [u32; 4]>(&mapped) {
        proposals += proposal_survived;
        collisions += collision_survived;
        invalid += invalid_rate;
    }
    let proposal_survival = f64::from(proposals) / f64::from(TRIALS);
    let collision_survival = f64::from(collisions) / f64::from(TRIALS);
    eprintln!("analytic={expected:.6}, proposal survival={proposal_survival:.6}, collision survival={collision_survival:.6}, invalid={invalid}");
    assert!((proposal_survival - expected).abs() < 0.01);
    assert_eq!(invalid, 0);
    assert!((collision_survival - expected).abs() < 0.01);
    r.errors.check()
}

#[test]
#[ignore = "requires pinned Slang and a real GPU; Decision D program preparation"]
fn decision_d_candidate_point_coefficients_match_physical_oracle() -> Result<()> {
    let r = crate::test_renderer()?;
    for (name, source, height) in [
        ("constantcandidate", include_str!("../tests/fixtures/fog-constant.slang"), false),
        ("heightcandidate", include_str!("../tests/fixtures/fog-height.slang"), true),
        ("namedheight", include_str!("../../../libraries/std/height_fog.slang"), true),
    ] {
        let program = Compiler::discover().compile_medium(&programs::abi(), source, Path::new("candidate.slang"), name)?;
        let mut inputs = serde_json::json!({"absorption":[0.1,0.2,0.3],"scattering":[0.3,0.1,0.2],"emission":[0.2,0.4,0.8],"anisotropy":0.6});
        if height { inputs["base_height"]=serde_json::json!(2.); inputs["falloff"]=serde_json::json!(0.7); }
        let extreme=name=="namedheight";
        if extreme {
            inputs["density"]=serde_json::json!(1e-37);
            inputs.as_object_mut().unwrap().remove("absorption");
            inputs.as_object_mut().unwrap().remove("scattering");
            for key in ["absorption_color","color"] {inputs[key]=serde_json::json!([2e38,0,1e38]);}
        }
        let words = program.inputs.pack(&serde_json::from_value(inputs)?, |_,_| unreachable!())?;
        let literals = words.iter().map(|w| format!("{w}u")).collect::<Vec<_>>().join(",");
        let native = Native { modules: vec![("candidate_point".into(), program.native)], includes: program.native_includes, ..Native::default() };
        let shader = format!(r#"
import vork;
import candidate_point;
import vork_medium_point;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> values;
export uint native_material_word(uint index) {{ uint words[{}] = {{{literals}}}; return words[index]; }}
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {{
    // Deliberately different local and world positions: height is world-relative.
    let p={}_coefficients(float3(0.,-100.,0.),0.,0u,float3(0.,float(id.x),0.));
    values[3u*id.x]=float4(p.absorption,p.anisotropy);
    values[3u*id.x+1u]=float4(p.scattering,0.);
    let log_density=log(1e-37)-.7*(float(id.x)-2.);
    let amplitude=float3(2e38,0.,1e38);
    let log_rate=medium_log_extinction(amplitude,amplitude,log_density);
    values[3u*id.x+2u]=float4(p.emission,medium_log_tau(log_rate,0.,.025,false).x);
}}
"#, words.len(), program.native_point);
        let bytes=5*3*16;
        let output=r.device.create_buffer(&wgpu::BufferDescriptor {label:Some("Decision D point coefficients"),size:bytes,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
        let readback=r.device.create_buffer(&wgpu::BufferDescriptor {label:None,size:bytes,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
        let entries=[pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false})];
        let pipeline=test_pipeline_defines(&r,&shader,&native,&entries,(1,1,1),&["-DVORK_NATIVE_MEDIUM"])?;
        let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[entry(0,output.as_entire_binding())]});
        let mut encoder=r.device.create_command_encoder(&Default::default());
        {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(5,1,1);}
        encoder.copy_buffer_to_buffer(&output,0,&readback,0,bytes);
        let submission=r.queue.submit([encoder.finish()]);let(tx,rx)=std::sync::mpsc::channel();
        readback.map_async(wgpu::MapMode::Read,..,move|v|{let _=tx.send(v);});
        r.device.poll(wgpu::PollType::Wait {submission_index:Some(submission),timeout:None})?;rx.recv()??;
        let mapped=readback.get_mapped_range(..);let actual:&[[f32;4]]=bytemuck::cast_slice(&mapped);
        for y in 0..5 {
            let scale=if height {(-0.7_f64*(y as f64-2.)).exp()} else {1.};
            for (field,coefficients) in [[0.1,0.2,0.3],[0.3,0.1,0.2],[0.2,0.4,0.8]].iter().enumerate() {
                for c in 0..3 {
                    let expected=if extreme && field<2 {[20.,0.,10.][c]*scale}
                        else {coefficients[c]*if field==2 {1.} else {scale}};
                    assert!((f64::from(actual[3*y+field][c])-expected).abs() <= 1e-6+1e-4*expected.abs(),"{name} y={y} field={field} channel={c}: {:?}, expected {expected}",actual[3*y+field]);
                }
            }
            if extreme {
                let point_rate=actual[3*y][0]+actual[3*y+1][0];
                let integrated=actual[3*y+2][3];
                assert!((integrated/(0.025*point_rate)-1.).abs()<2e-5,
                    "transport depth {integrated} vs named point rate {point_rate} at y={y}");
            }
            assert!((actual[3*y][3]-0.6).abs()<1e-6);
        }
    }
    Ok(())
}

#[test]
#[ignore = "Decision D convex spike requires a real GPU and pinned Slang"]
fn decision_d_convex_slabs_match_beer_and_emission() -> Result<()> {
    let r = crate::test_renderer()?;
    for (density,emission,inside,copies) in [(0.5_f32,0.,false,1),(0.5,0.,true,1),(0.5,0.,false,2),(0.,2.,false,1),(0.000001,2.,false,1)] {
        let mut s:serde_json::Value=vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"),include_str!("../tests/presets/analytic-7fefd52a.json"))?;
        s["animation"]=serde_json::json!([]);
        s["buffers"].as_object_mut().unwrap().retain(|name,_|name.starts_with("shape_box_"));
        s["geometry"].as_object_mut().unwrap().retain(|name,_|name=="shape_box");
        s["render"]=serde_json::json!({"resolution":[3,3],"background":"environment","settings":{"integrator":"path","denoiser":null,"samples":1}});
        s["materials"]=serde_json::json!({"fog":{"program":{"source":include_str!("../../vork-scene/tests/fixtures/medium.slang")},"inputs":{"density":density,"scattering":[0,0,0],"absorption":[1,1,1],"emission":[emission,emission*0.5,emission*0.25]}}});
        let mut nodes=vec![serde_json::json!({"name":"camera","type":"camera","translation":[0,0,if inside {0.}else{2.}],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1,"clip_start":0.0001}}}),serde_json::json!({"name":"env","type":"light","shape":"environment","color":[1,1,1],"energy":1})];
        for i in 0..copies {nodes.push(serde_json::json!({"name":format!("fog{i}"),"type":"mesh","geometry":"shape_box","materials":["fog"],"scale":[2,2,1]}));}
        s["nodes"]=serde_json::json!(nodes);
        let scene:vork_scene::v2::Scene=vork_scene::v2::from_test_value(s)?;
        let mut control:Option<Vec<[f32;4]>>=None;
        for work_limit in [None,Some(131072),Some(0)] {
            let installed=r.install_with_options(scene.clone(),Path::new("."),InstallOptions {
                test_convex_media:true,test_convex_work_limit:work_limit,
                test_volume_bounces:64,..Default::default()
            })?;
            let mut frame=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            frame.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
            let collected=frame.collect(&r);
            let output=collected?.linear_rgba.context("missing float output")?;
            if let Some(control)=&control {crate::test_linear::assert_linear_eq(control,&output);}
            else {control=Some(output);}
        }
        let output=control.context("missing control image")?;
        if density==0.5 && emission==0. && !inside && copies==1 {
            let mut invalid=scene.clone();
            invalid.programs.insert("invalidcoefficients".into(),serde_json::from_value(serde_json::json!({"source":"struct Inputs {}; MediumCoefficients medium(MediumContext c,Inputs i){MediumCoefficients m={};m.absorption=float3(-1.);return m;}"}))?);
            let material=invalid.materials.get_mut("fog").unwrap();
            material.program="invalidcoefficients".into();material.inputs.clear();
            let installed=r.install_convex_media_for_test(invalid,Path::new("."))?;
            let mut frame=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            frame.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
            let error=frame.collect(&r).err().context("invalid medium coefficients published an image")?;
            ensure!(format!("{error:#}").contains("invalid physical coefficients"),"{error:#}");
        }
        let length=if inside {0.5_f64-0.0001}else{1.};
        let sigma=f64::from(density)*copies as f64;let t=(-sigma*length).exp();
        let integral=if sigma==0. {length}else{-(-sigma*length).exp_m1()/sigma};
        for pixel in output {for (c,channel) in [1_f64,0.5,0.25].into_iter().enumerate() {
            let expected=t+f64::from(emission)*channel*copies as f64*integral;
            assert!((f64::from(pixel[c])-expected).abs() <= 1e-6+1e-4*expected.abs(),"convex density {density} inside {inside} copies {copies}: {pixel:?}, expected {expected}");
        }}
    }
    Ok(())
}

/// Packet refusal gate: three installs, rather than recompiling the complete
/// coefficient matrix already covered by the five external physical fixtures.
#[test]
#[ignore = "Decision D packet refusal oracle requires a real GPU and pinned Slang"]
fn decision_d_packet_refusals() -> Result<()> {
    let r = crate::test_renderer()?;
    for (absorption,limit,expected_error) in [(0.5_f32,0,Some("fog path exceeded the work limit")),(-1.,131072,Some("invalid physical coefficients")),(0.5,131072,None)] {
        let mut s:serde_json::Value=vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"),include_str!("../tests/presets/analytic-7fefd52a.json"))?;
        s["animation"]=serde_json::json!([]);
        s["buffers"].as_object_mut().unwrap().retain(|name,_|name.starts_with("shape_box_"));
        s["geometry"].as_object_mut().unwrap().retain(|name,_|name=="shape_box");
        s["render"]=serde_json::json!({"resolution":[3,3],"background":"environment","settings":{"integrator":"path","denoiser":null,"samples":1}});
        s["programs"]=serde_json::json!({"packetcoeff":{"source":format!("struct Inputs {{}}; MediumCoefficients medium(MediumContext c,Inputs i) {{MediumCoefficients m={{}};m.absorption=float3({absorption});return m;}}")}});
        s["materials"]=serde_json::json!({"fog":{"program":"packetcoeff"}});
        s["nodes"]=serde_json::json!([
            {"type":"camera","translation":[0,0,2],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1,"clip_start":0.0001}}},
            {"type":"light","shape":"environment","color":[1,1,1],"energy":1},
            {"type":"mesh","geometry":"shape_box","materials":["fog"],"scale":[2,2,1]}
        ]);
        let installed=r.install_with_options(vork_scene::v2::from_test_value(s)?,Path::new("."),InstallOptions {
            test_convex_media:true,test_convex_work_limit:Some(limit),test_volume_bounces:64,..Default::default()
        })?;
        let mut frame=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
        frame.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
        let collected=frame.collect(&r);
        if let Some(expected)=expected_error.filter(|_| limit != 0) {
            let error=collected.err().context("refused medium frame published an image")?;
            ensure!(format!("{error:#}").contains(expected),"{error:#}");
            let check_retry = |retry: anyhow::Error| {
                assert_eq!(crate::failure::exit_code(&retry), 3, "{retry:#}");
                let message = retry.to_string();
                assert!(message.contains("reinstall the scene") && message.contains(&error.to_string()), "{retry:#}");
            };
            check_retry(frame.submit_outputs(&installed,&r,0.,ReadbackOutputs::default()).unwrap_err());
            let mut successor=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            check_retry(successor.submit_outputs(&installed,&r,0.,ReadbackOutputs::default()).unwrap_err());

        } else {
            // Valid rendering after a capped and an invalid exposure verifies reuse.
            let pixels=collected?.linear_rgba.context("missing recovery image")?;
            for pixel in pixels {for channel in &pixel[..3] {ensure!((f64::from(*channel)-(-0.5_f64).exp()).abs()<1e-5,"{pixel:?}");}}
        }
    }
    Ok(())
}

/// Independent single-scatter integral: both camera and opposing sunlight travel
/// the same distance x through a unit slab, so integral_0^1 sigma_s*exp(-2*sigma_t*x) dx.
#[test]
#[ignore = "Decision D single-scatter oracle requires a real GPU and pinned Slang"]
fn decision_d_single_scatter_sun_slab() -> Result<()> {
    let r = crate::test_renderer()?;
    let mut s:serde_json::Value=vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"),include_str!("../tests/presets/analytic-7fefd52a.json"))?;
    s["animation"]=serde_json::json!([]);
    s["buffers"].as_object_mut().unwrap().retain(|name,_|name.starts_with("shape_box_"));
    s["geometry"].as_object_mut().unwrap().retain(|name,_|name=="shape_box");
    s["render"]=serde_json::json!({"resolution":[64,64],"background":"environment","settings":{"integrator":"path","denoiser":null,"samples":16}});
    s["programs"]=serde_json::json!({"coefficients":{"source":include_str!("../tests/fixtures/fog-constant.slang")}});
    s["materials"]=serde_json::json!({"fog":{"program":"coefficients","inputs":{"absorption":[0,0,0],"scattering":[0.5,0.5,0.5]}},"black":{"inputs":{"base_weight":0,"specular_weight":0}}});
    s["nodes"]=serde_json::json!([
        {"name":"camera","type":"camera","translation":[0,0,2],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1,"clip_start":0.0001}}},
        {"name":"world","type":"light","shape":"environment","energy":0},
        {"name":"sun","type":"light","shape":"sun","energy":4.*std::f64::consts::PI,"angle":0},
        {"name":"slab","type":"mesh","geometry":"shape_box","materials":["fog"],"scale":[2,2,1]},
        {"name":"back","type":"mesh","geometry":"shape_box","materials":["black"],"translation":[0,0,-2],"scale":[5,5,0.1]}
    ]);
    let scene:vork_scene::v2::Scene=vork_scene::v2::from_test_value(s)?;
    let mut control:Option<Vec<[f32;4]>>=None;
    for work_limit in [None,Some(131072)] {
        let installed=r.install_with_options(scene.clone(),Path::new("."),InstallOptions {
            test_convex_media:true,test_convex_work_limit:work_limit,
            test_volume_bounces:0,..Default::default()
        })?;
        let mut frame=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
        frame.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
        let pixels=frame.collect(&r)?.linear_rgba.context("missing oracle float output")?;
        if let Some(control)=&control {crate::test_linear::assert_linear_eq(control,&pixels);}
        let n=pixels.len() as f64;
        let mean=pixels.iter().map(|p|f64::from(p[0])).sum::<f64>()/n;
        let variance=pixels.iter().map(|p|(f64::from(p[0])-mean).powi(2)).sum::<f64>()/(n-1.);
        let stderr=(variance/n).sqrt();let expected=0.5*(1.-(-1_f64).exp());
        println!("FOG_SINGLE_SCATTER guarded={} mean={mean:.9} expected={expected:.9} stderr={stderr:.9}",work_limit.is_some());
        ensure!((mean-expected).abs()<=0.01*expected,"single scatter exceeds 1%: {mean} vs {expected}");
        ensure!((mean-expected).abs()<=3.*stderr,"single scatter exceeds three standard errors: {mean} vs {expected}, stderr {stderr}");
        control=Some(pixels);
    }
    Ok(())
}

#[test]
#[ignore = "Decision D world closure oracle requires a real GPU and pinned Slang"]
fn decision_d_world_infinity_closure() -> Result<()> {
    let r = crate::test_renderer()?;
    for (absorption,emission,divergent) in [
        ([0_f32;3],[0_f32;3],false),
        ([0.5,1.,2.],[1.,0.5,0.25],false),
        ([0.,1.2e-38,0.5],[0.,0.,1.5],false),
        ([1e-30;3],[0.;3],false),
        ([1.,0.,1.],[0.,1.,0.],true),
    ] {
        let mut s:serde_json::Value=vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"),include_str!("../tests/presets/analytic-7fefd52a.json"))?;
        s["animation"]=serde_json::json!([]);s["buffers"]=serde_json::json!({});s["geometry"]=serde_json::json!({});
        s["render"]=serde_json::json!({"resolution":[3,3],"background":"environment","settings":{"integrator":"path","denoiser":null,"samples":1}});
        s["programs"]=serde_json::json!({"coefficients":{"source":include_str!("../tests/fixtures/fog-constant.slang")}});
        s["materials"]=serde_json::json!({"fog":{"program":"coefficients","inputs":{"absorption":absorption,"scattering":[0,0,0],"emission":emission}}});
        s["nodes"]=serde_json::json!([
            {"name":"camera","type":"camera","translation":[0,0,2],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1,"clip_start":0.0001}}},
            {"name":"world","type":"light","shape":"environment","energy":1,"color":[1,1,1],"medium":"fog"}
        ]);
        let scene:vork_scene::v2::Scene=vork_scene::v2::from_test_value(s)?;
        let mut control:Option<Vec<[f32;4]>>=None;
        for work_limit in [None,Some(131072)] {
            let installed=r.install_with_options(scene.clone(),Path::new("."),InstallOptions {
                test_convex_media:true,test_convex_work_limit:work_limit,
                test_volume_bounces:0,..Default::default()
            })?;
            let mut frame=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            frame.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
            let collected=frame.collect(&r);
            if divergent {
                let error=collected.err().context("divergent world source published an image")?;
                ensure!(format!("{error:#}").contains("zero-extinction"),"{error:#}");continue;
            }
            let pixels=collected?.linear_rgba.context("missing world float output")?;
            if let Some(control)=&control {crate::test_linear::assert_linear_eq(control,&pixels);}
            for pixel in &pixels {for c in 0..3 {
                let expected=if absorption[c]>0. {f64::from(emission[c])/f64::from(absorption[c])}else{1.};
                ensure!((f64::from(pixel[c])-expected).abs()<=1e-6+1e-4*expected.abs(),"world absorption={absorption:?} emission={emission:?}, {pixel:?} vs channel {c}: {expected}");
            }}
            control=Some(pixels);
        }
    }
    Ok(())
}

/// Extreme homogeneous extinction (2e38) must preserve scattered energy across
/// volume bounces on FTZ GPUs, both in world-only and bounded-medium layouts.
#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn extreme_homogeneous_scattering_preserves_energy_across_bounces() -> Result<()> {
    let r = crate::test_renderer()?;
    for bounded in [false, true] {
        let mut s: serde_json::Value = vork_scene::v2::with_test_settings(
            include_str!("../tests/fixtures/analytic.json"),
            include_str!("../tests/presets/analytic-7fefd52a.json"),
        )?;
        s["animation"] = serde_json::json!([]);
        if bounded {
            s["buffers"].as_object_mut().unwrap().retain(|name, _| name.starts_with("shape_box_"));
            s["geometry"].as_object_mut().unwrap().retain(|name, _| name == "shape_box");
        } else {
            s["buffers"] = serde_json::json!({});
            s["geometry"] = serde_json::json!({});
        }
        s["render"] = serde_json::json!({"resolution":[3,3],"background":"environment","settings":{"integrator":"path","denoiser":null,"samples":1}});
        s["programs"] = serde_json::json!({"coefficients":{"source":include_str!("../tests/fixtures/fog-constant.slang")}});
        s["materials"] = serde_json::json!({
            "fog":{"program":"coefficients","inputs":{"absorption":[1e38,1e38,1e38],"scattering":[1e38,1e38,1e38],"emission":[1e38,1e38,1e38]}},
            "empty":{"program":"coefficients","inputs":{"absorption":[0,0,0],"scattering":[0,0,0],"emission":[0,0,0]}}
        });
        let mut nodes = vec![
            serde_json::json!({"name":"camera","type":"camera","translation":[0,0,2],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1,"clip_start":0.0001}}}),
            serde_json::json!({"name":"world","type":"light","shape":"environment","energy":0,"color":[1,1,1],"medium":"fog"}),
        ];
        if bounded {
            nodes.push(serde_json::json!({"name":"carrier","type":"mesh","geometry":"shape_box","materials":["empty"],"translation":[0,0,-10],"scale":[1,1,1]}));
        }
        s["nodes"] = serde_json::json!(nodes);
        let scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(s)?;
        let installed = r.install_with_options(scene, Path::new("."), InstallOptions {
            test_volume_bounces: 1,
            ..Default::default()
        })?;
        let mut frame = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
        frame.submit_outputs(&installed, &r, 0., ReadbackOutputs {
            float: FloatOutputs { color: true, ..Default::default() },
            ..Default::default()
        })?;
        let pixels = frame.collect(&r)?.linear_rgba.context("missing float output")?;
        // Single-bounce equilibrium: (j/sigma_t) * (1 + sigma_s/sigma_t) = 0.5 * 1.5 = 0.75.
        for pixel in &pixels {
            for c in 0..3 {
                ensure!(
                    (f64::from(pixel[c]) - 0.75).abs() < 1e-4,
                    "extreme homogeneous scatter bounded={bounded}: {pixel:?}, expected 0.75"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "Decision D height Beer oracle requires a real GPU and pinned Slang"]
fn decision_d_height_world_beer_closure() -> Result<()> {
    let r = crate::test_renderer()?;
    // Upward has finite optical depth; horizontal and downward tails are opaque
    // in each positive-extinction channel. Rotation keeps upward film points at
    // one world height, so no pixel-center or film-footprint approximation enters.
    let half=std::f64::consts::FRAC_1_SQRT_2;
    for (rotation,upward) in [([half,0.,0.,half],true),([-half,0.,0.,half],false),([0.,0.,0.,1.],false)] {
        let mut s:serde_json::Value=vork_scene::v2::with_test_settings(include_str!("../tests/fixtures/analytic.json"),include_str!("../tests/presets/analytic-7fefd52a.json"))?;
        s["animation"]=serde_json::json!([]);s["buffers"]=serde_json::json!({});s["geometry"]=serde_json::json!({});
        s["render"]=serde_json::json!({"resolution":[3,3],"background":"environment","settings":{"integrator":"path","denoiser":null,"samples":1}});
        s["materials"]=serde_json::json!({"fog":{"program":"std/height_fog","inputs":{"density":0.5,"absorption_color":[0,1,2],"color":[0,0,0],"falloff":0.7,"color2":[0,0,0],"absorption_color2":[0,2,1],"density2":0.03,"falloff2":0.1}}});
        s["nodes"]=serde_json::json!([
            {"name":"camera","type":"camera","rotation":rotation,"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1,"clip_start":0.0001}}},
            {"name":"world","type":"light","shape":"environment","energy":1,"color":[1,1,1],"medium":"fog"}
        ]);
        let scene:vork_scene::v2::Scene=vork_scene::v2::from_test_value(s)?;let mut control:Option<Vec<[f32;4]>>=None;
        for work_limit in [None,Some(131072),Some(0)] {
            let installed=r.install_with_options(scene.clone(),Path::new("."),InstallOptions {
                test_convex_media:true,test_convex_work_limit:work_limit,
                test_volume_bounces:0,..Default::default()
            })?;
            let mut frame=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            frame.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
            let collected=frame.collect(&r);
            let pixels=collected?.linear_rgba.context("missing height float output")?;
            if let Some(control)=&control {crate::test_linear::assert_linear_eq(control,&pixels);}
            for pixel in &pixels {for c in 0..3 {
                let sigma1 = [0., 0.5, 1.][c];
                let sigma2 = [0., 0.06, 0.03][c];
                let expected = if c == 0 {1.} else if upward {
                    (-sigma1*(-0.7_f64*0.0001).exp()/0.7 - sigma2*(-0.1_f64*0.0001).exp()/0.1).exp()
                } else {0.};
                ensure!((f64::from(pixel[c])-expected).abs()<=1e-6+1e-4*expected.abs(),"height rotation={rotation:?}, {pixel:?} vs channel {c}: {expected}");
            }}
            control=Some(pixels);
        }
    }
    Ok(())
}

fn fog_cutout_stack(candidate_count: usize) -> Result<vork_scene::v2::Scene> {
    let mut positions=Vec::new();
    for i in 0..candidate_count {
        let z=-(i as f32)*0.001;
        positions.extend([[-10.,-10.,z],[10.,-10.,z],[0.,10.,z]]);
    }
    let value=serde_json::json!({
        "version":2,
        "render":{"resolution":[1,1],"settings":{"integrator":"path","samples":1,"denoiser":null}},
        "buffers":{"positions":{"type":"vec3","data":positions}},
        "geometry":{"cutouts":{"attributes":{"POSITION":"positions"}}},
        "programs":{"constant-fog":{"source":include_str!("../tests/fixtures/fog-constant.slang")}},
        "materials":{
            "fog":{"program":"constant-fog","inputs":{"absorption":[0.01,0.01,0.01],"scattering":[0,0,0],"emission":[0.005,0.0025,0.01]}},
            "cutout":{"inputs":{"geometry_opacity":0.1,"alpha_cutoff":0.5}}
        },
        "nodes":[{"type":"camera","translation":[0,0,2],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1}}},
            {"type":"light","shape":"environment","medium":"fog"},
            {"type":"mesh","geometry":"cutouts","materials":["cutout"]}]
    });
    Ok(vork_scene::v2::from_test_value(value)?)
}

#[test]
#[ignore = "requires real GPU and pinned Slang"]
fn fog_finite_stack_completes_past_production_budget() -> Result<()> {
    let r = crate::test_renderer()?;
    // The first ray alone exhausted the former production allowance.
    let scene = fog_cutout_stack(65537)?;
    let installed = r.install_with_options(scene, Path::new("."), InstallOptions {
        test_participating_media: false, ..Default::default()
    })?;
    let mut frame = installed.create_frame_slot(&r, ReadbackPrecision::Float)?;
    frame.submit_outputs(&installed, &r, 0., ReadbackOutputs {
        float: FloatOutputs { color: true, ..Default::default() }, ..Default::default()
    })?;
    let result = frame.collect(&r)?;
    ensure!(result.timing.terminated_medium_paths == 0, "finite ray terminated");
    let pixels = result.linear_rgba.context("missing float output")?;
    ensure!(pixels.len() == 1, "expected one pixel");
    // Rejected surfaces contribute nothing. An infinite homogeneous absorbing
    // medium integrates to emission / absorption independently in each channel.
    for (channel, expected) in [0.5, 0.25, 1.].into_iter().enumerate() {
        ensure!((pixels[0][channel] - expected).abs() < 1e-5, "unexpected fog radiance {:?}", pixels[0]);
    }
    Ok(())
}

/// Rejected alpha candidates must spend the same invocation budget as accepted
/// geometry; transparent cutouts cannot bypass the safety bound.
#[test]
#[ignore = "requires real GPU and pinned Slang"]
fn fog_alpha_candidates_use_actual_work_reserve() -> Result<()> {
    let mut r = crate::test_renderer()?;
    r.test_gpu_segment_times=Some(Default::default());
    let scene = fog_cutout_stack(4096)?;
    for limit in [96,97,131072] {
        let installed=r.install_with_options(scene.clone(),Path::new("."),InstallOptions {
            test_convex_media:true,test_convex_work_limit:Some(limit),..Default::default()
        })?;
        let mut frame=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
        frame.submit_outputs(&installed,&r,0.,ReadbackOutputs {
            float: FloatOutputs {color:true,..Default::default()}, ..Default::default()
        })?;
        let collected=frame.collect(&r);
        {
            let output=collected?;
            ensure!(output.timing.terminated_medium_paths==0,"finite cutout stack exhausted the reserve");
            let pixels=output.linear_rgba.context("missing cutout stack radiance")?;
            ensure!(pixels.len()==1);
            // The cutouts transmit. The infinite fog integrates to emission / absorption.
            for (actual,expected) in pixels[0][..3].iter().zip([0.5,0.25,1.]) {
                ensure!((actual-expected).abs()<1e-5,"unexpected cutout stack radiance {:?}",pixels[0]);
            }
        }
    }
    fog_admission_segment_witness(&r)?;
    Ok(())
}

#[test]
#[ignore = "requires real GPU and pinned Slang"]
fn fog_work_ceiling_follows_the_queued_transport() -> Result<()> {
    let r = crate::test_renderer()?;
    let value=serde_json::json!({"version":2,
        "render":{"resolution":[3,3],"settings":{"integrator":"path","samples":1,"denoiser":null}},
        "programs":{"fog":{"source":include_str!("../tests/fixtures/fog-constant.slang")}},
        "materials":{"fog":{"program":"fog","inputs":{"absorption":[0.5,1,2],"scattering":[0,0,0],"emission":[1,0.5,0.25]}}},
        "nodes":[{"type":"camera"},{"type":"light","shape":"environment","energy":1,"medium":"fog"}]
    });
    let installed=r.install_with_options(vork_scene::v2::from_test_value(value)?,Path::new("."),InstallOptions {
        test_convex_media:true,test_convex_work_limit:Some(0),..Default::default()
    })?;
    let mut first=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
    let mut successor=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
    let outputs = ReadbackOutputs {
        float: FloatOutputs { color: true, ..Default::default() },
        ..ReadbackOutputs::ALL
    };
    first.submit_outputs(&installed,&r,0.,outputs)?;
    successor.submit_outputs(&installed,&r,1.,outputs)?;
    {
        // The world light is fully absorbed at infinity. Integrating the
        // homogeneous emission along the ray gives emission / absorption.
        let expected = [2.0, 0.5, 0.125];
        let abs_tolerance = 1e-4;
        let check = |frame: FrameOutput| -> Result<()> {
            ensure!(frame.timing.terminated_medium_paths == 0);
            let pixels = frame.linear_rgba.context("missing queued float output")?;
            ensure!(pixels.len() == 9);
            for pixel in pixels {
                ensure!(
                    pixel[..3].iter().zip(expected).all(|(actual, expected)|
                        (actual - expected).abs() <= abs_tolerance),
                    "queued radiance {pixel:?}, expected {expected:?} within {abs_tolerance}"
                );
            }
            Ok(())
        };
        check(successor.collect(&r)?)?;
        check(first.collect(&r)?)?;
        successor.submit_outputs(&installed,&r,2.,outputs)?;
        check(successor.collect(&r)?)?;
    }
    Ok(())
}

fn fog_admission_segment_witness(r:&Renderer)->Result<()> {
    let segments=r.test_gpu_segment_times.as_ref().context("missing GPU witnesses")?.lock().unwrap();
    ensure!(!segments.is_empty(),"no measured GPU segments");
    println!("FOG_ADMISSION_SEGMENTS {}",serde_json::to_string(&*segments)?);
    // A numeric qualification limit belongs to the measured device/driver packet,
    // not to image correctness. Without one this test collects timing evidence.
    let budget=std::env::var("VORK_FOG_SEGMENT_BUDGET_MS").ok()
        .map(|value|value.parse::<f64>()).transpose()?;
    if let Some(limit)=budget {ensure!(limit.is_finite() && limit>0.,"invalid measured GPU segment budget");}
    println!("FOG_SEGMENT_QUALIFICATION {}",serde_json::json!({
        "adapter":r.adapter_info.name,"budget_ms":budget,"measurement_only":budget.is_none()}));
    for (_,_,ms,source) in segments.iter() {
        ensure!(*source=="gpu_timestamp" && ms.is_finite() && *ms>0.,"invalid GPU segment {ms} ms ({source})");
        if let Some(limit)=budget {ensure!(*ms<=limit,"GPU segment {ms} ms exceeds measured device budget {limit} ms");}
    }
    Ok(())
}

/// A medium that emits and has no extinction covers nothing, and its glow over a
/// transparent background is radiance at alpha zero. The float readback is
/// associated colour and keeps it. Raw colour has the analytic value E.
/// Denoised colour must match the same medium over black, not E: OIDN is
/// a reconstruction filter, including at zero alpha, not an exact integrator.
#[test]
#[ignore="requires real GPU and pinned Slang"]
fn uncovered_medium_emission_survives_in_associated_float_output() -> Result<()> {
    let r = crate::test_renderer()?;
    let fixture:serde_json::Value=serde_json::from_str(include_str!("../tests/fixtures/analytic.json"))?;
    let positions=fixture["buffers"]["shape_box_position"]["data"].clone();
    let count=positions.as_array().unwrap().len() as u32;
    for denoise in [false,true] {
        let mut settings=serde_json::json!({"integrator":"path","samples":4});
        if !denoise {settings["denoiser"]=serde_json::Value::Null;}
        let mut images=Vec::new();
        for background in [serde_json::json!("transparent"),serde_json::json!([0,0,0])] {
        let scene:vork_scene::v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,"render":{"resolution":[16,16],"background":background,"settings":settings},
            "buffers":{"p":{"type":"vec3","data":positions},"i":{"type":"u32","data":(0..count).collect::<Vec<u32>>()}},
            "geometry":{"carrier":{"attributes":{"POSITION":"p"},"indices":"i"}},
            "programs":{"glow":{"source":"struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) {MediumCoefficients m={};m.emission=float3(0.4,0.8,1.2);return m;}"}},
            "materials":{"glow":{"program":"glow"}},
            "nodes":[{"type":"camera","translation":[0,0,2],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1}}},
                {"type":"mesh","name":"glow","geometry":"carrier","materials":["glow"]}]
        }))?;
        ensure!(scene.render.settings.integrator.denoiser().is_some()==denoise,"denoiser setting");
        let mut installed=r.install_with_options(scene,Path::new("."),InstallOptions {test_participating_media:false,..Default::default()})?;
        let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
        let output=installed.render_frame(&r,&mut slot,0.)?;
        images.push(output.linear_rgba.context("missing glow image")?);
        }
        for (pixel,black) in images[0].iter().zip(&images[1]) {
            ensure!(pixel[3]==0.,"a medium without extinction covers nothing (denoise {denoise}): {pixel:?}");
            ensure!(black[3]==1.,"opaque control: {black:?}");
            for c in 0..3 {
                ensure!(pixel[c].is_finite() && pixel[c]>0.,"lost uncovered emission (denoise {denoise}): {pixel:?}");
                ensure!((pixel[c]-black[c]).abs()<1e-5,"background changed associated RGB (denoise {denoise}): {pixel:?} vs {black:?}");
                if !denoise {ensure!((pixel[c]-[0.4,0.8,1.2][c]).abs()<1e-3,"raw uncovered emission: {pixel:?}");}
            }
        }
    }
    Ok(())
}

/// Two coincident carriers whose certified bounds are each finite and whose
/// sum leaves the float range: no certificate is broken, the scene's numbers
/// are out of range. The frame is refused as the scene's (exit 3).
#[test]
#[ignore="requires real GPU and pinned Slang"]
fn overlapping_bounds_past_float_range_refuse_as_the_scene() -> Result<()> {
    let r = crate::test_renderer()?;
    let fixture:serde_json::Value=serde_json::from_str(include_str!("../tests/fixtures/analytic.json"))?;
    let positions=fixture["buffers"]["shape_box_position"]["data"].clone();
    let count=positions.as_array().unwrap().len() as u32;
    let scene:vork_scene::v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
        "version":2,"render":{"resolution":[4,4],"background":"environment","settings":{"integrator":"path","samples":1,"denoiser":null}},
        "buffers":{"p":{"type":"vec3","data":positions},"i":{"type":"u32","data":(0..count).collect::<Vec<u32>>()}},
        "geometry":{"carrier":{"attributes":{"POSITION":"p"},"indices":"i"}},
        "programs":{"dense":{"source":"struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) {MediumCoefficients m={};m.absorption=float3(1.8e38+1e36*c.position.z);return m;}"}},
        "materials":{"dense":{"program":"dense"}},
        "nodes":[{"type":"camera","translation":[0,0,0],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1,"clip_start":0.0001}}},
            {"type":"light","shape":"environment","color":[1,1,1],"energy":1},
            {"type":"mesh","name":"a","geometry":"carrier","materials":["dense"]},
            {"type":"mesh","name":"b","geometry":"carrier","materials":["dense"]}]
    }))?;
    let mut installed=r.install_with_options(scene,Path::new("."),InstallOptions {test_participating_media:false,..Default::default()})?;
    let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
    let error=installed.render_frame(&r,&mut slot,0.).err().context("an overflowing summed bound delivered a frame")?;
    let message=format!("{error:#}");
    ensure!(message.contains("medium tracking rate exceeds finite numeric range"),"{message}");
    ensure!(crate::failure::exit_code(&error)==3,"a numeric-range refusal is the scene's: {message}");
    // One component alone: a constant medium whose finite absorption and
    // scattering add past the float range, beside an ordinary varying one.
    let scene:vork_scene::v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
        "version":2,"render":{"resolution":[4,4],"background":"environment","settings":{"integrator":"path","samples":1,"denoiser":null}},
        "buffers":{"p":{"type":"vec3","data":fixture["buffers"]["shape_box_position"]["data"].clone()},"i":{"type":"u32","data":(0..count).collect::<Vec<u32>>()}},
        "geometry":{"carrier":{"attributes":{"POSITION":"p"},"indices":"i"}},
        "programs":{
            "thin":{"source":"struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) {MediumCoefficients m={};m.absorption=float3(.1+.01*c.position.z);return m;}"},
            "dense":{"source":"struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) {MediumCoefficients m={};m.absorption=float3(1.8e38);m.scattering=float3(1.8e38);return m;}"}},
        "materials":{"thin":{"program":"thin"},"dense":{"program":"dense"}},
        "nodes":[{"type":"camera","translation":[0,0,0],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1,"clip_start":0.0001}}},
            {"type":"light","shape":"environment","color":[1,1,1],"energy":1},
            {"type":"mesh","name":"a","geometry":"carrier","materials":["thin"]},
            {"type":"mesh","name":"b","geometry":"carrier","materials":["dense"]}]
    }))?;
    let mut installed=r.install_with_options(scene,Path::new("."),InstallOptions {test_participating_media:false,..Default::default()})?;
    let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
    let error=installed.render_frame(&r,&mut slot,0.).err().context("an overflowing component delivered a frame")?;
    let message=format!("{error:#}");
    ensure!(message.contains("medium tracking rate exceeds finite numeric range"),"{message}");
    ensure!(crate::failure::exit_code(&error)==3,"a numeric-range refusal is the scene's: {message}");
    Ok(())
}

#[test]
#[ignore="requires real GPU and pinned Slang"]
fn general_fog_carriers_exceed_old_shape_and_count_limits() -> Result<()> {
    let mut r = crate::test_renderer()?;
    r.test_gpu_segment_times=Some(Default::default());
    // Three disjoint closed boxes make one nonconvex, 36-triangle carrier.
    let fixture:serde_json::Value=serde_json::from_str(include_str!("../tests/fixtures/analytic.json"))?;
    let original=fixture["buffers"]["shape_box_position"]["data"].as_array().unwrap();
    for (count,shifts) in [(9,&[0.][..]),(9,&[-3.,0.,3.][..]),(257,&[0.][..])] {
    let mut positions=Vec::new();
    for &x in shifts {for p in original {
        positions.push([p[0].as_f64().unwrap()+x,p[1].as_f64().unwrap(),p[2].as_f64().unwrap()]);
    }}
    let nodes:Vec<_>=std::iter::once(serde_json::json!({"type":"camera","translation":[0,0,2],
        "material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1}}}))
        .chain(std::iter::once(serde_json::json!({"type":"light","shape":"environment","color":[1,1,1],"energy":1})))
        .chain((0..count).map(|i|serde_json::json!({"type":"mesh","name":format!("fog{i}"),"geometry":"carrier","materials":["fog"]}))).collect();
    let scene:vork_scene::v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
        "version":2,"render":{"resolution":[8,8],"background":"environment","settings":{"integrator":"path","samples":1,"denoiser":null}},
        "buffers":{"p":{"type":"vec3","data":positions},"i":{"type":"u32","data":(0..positions.len() as u32).collect::<Vec<u32>>()}},
        "geometry":{"carrier":{"attributes":{"POSITION":"p"},"indices":"i"}},
        "programs":{"fog":{"source":format!("struct Inputs {{}}; MediumCoefficients medium(MediumContext c, Inputs i) {{MediumCoefficients m={{}};m.absorption=float3({});return m;}}",0.45/count as f64)}},
        "materials":{"fog":{"program":"fog"}},"nodes":nodes
    }))?;
    let mut reference:Option<Vec<[f32;4]>>=None;
    for force_general in [false,true] {
    // Exercise delivery admission and compare the optimization with its fallback.
    let mut installed=r.install_with_options(scene.clone(),Path::new("."),InstallOptions {test_participating_media:false,test_force_general_media:force_general,..Default::default()})?;
    let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
    let output=installed.render_frame(&r,&mut slot,0.)?;
    ensure!(output.timing.terminated_medium_paths==0,"ordinary carrier test unexpectedly hit the cap");
    let expected=(-0.45_f32).exp();
    let pixels=output.linear_rgba.context("missing general-carrier image")?;
    if let Some(previous)=&reference {crate::test_linear::assert_linear_eq(previous,&pixels);}
    for pixel in &pixels {
        for channel in &pixel[..3] {ensure!((*channel-expected).abs()<1e-4,"general carrier Beer law: {pixel:?}, expected {expected}");}
    }
    reference=Some(pixels);
    }
    }
    fog_admission_segment_witness(&r)?;
    Ok(())
}

/// Over a transparent background a medium's coverage is what it withholds from
/// the backdrop. An absorbing, emitting unit box of extinction σ and emission E
/// has alpha 1-exp(-σ) and premultiplied radiance (E/σ)·alpha, which the float
/// readback holds; alpha zero would discard the emission.
#[test]
#[ignore="requires real GPU and pinned Slang"]
fn medium_emission_keeps_its_coverage_over_a_transparent_background() -> Result<()> {
    let r = crate::test_renderer()?;
    let fixture:serde_json::Value=serde_json::from_str(include_str!("../tests/fixtures/analytic.json"))?;
    let positions=fixture["buffers"]["shape_box_position"]["data"].clone();
    let count=positions.as_array().unwrap().len() as u32;
    let scene:vork_scene::v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
        "version":2,"render":{"resolution":[8,8],"background":"transparent","settings":{"integrator":"path","samples":1,"denoiser":null}},
        "buffers":{"p":{"type":"vec3","data":positions},"i":{"type":"u32","data":(0..count).collect::<Vec<u32>>()}},
        "geometry":{"carrier":{"attributes":{"POSITION":"p"},"indices":"i"}},
        "programs":{"glow":{"source":"struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) {MediumCoefficients m={};m.absorption=float3(0.4);m.emission=float3(0.4,0.8,1.2);return m;}"}},
        "materials":{"glow":{"program":"glow"}},
        "nodes":[{"type":"camera","translation":[0,0,2],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1}}},
            {"type":"mesh","name":"glow","geometry":"carrier","materials":["glow"]}]
    }))?;
    let mut installed=r.install_with_options(scene,Path::new("."),InstallOptions {test_participating_media:false,..Default::default()})?;
    let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
    let output=installed.render_frame(&r,&mut slot,0.)?;
    let alpha=1.-(-0.4_f32).exp();
    for pixel in output.linear_rgba.context("missing transparent medium image")? {
        ensure!((pixel[3]-alpha).abs()<1e-4,"medium coverage: {pixel:?}, expected alpha {alpha}");
        for (channel,expected) in pixel[..3].iter().zip([1.,2.,3.]) {ensure!((*channel-expected*alpha).abs()<1e-3,"premultiplied emission: {pixel:?}");}
    }
    Ok(())
}

/// Coloured free flights across two carriers: an escaping sample carries the
/// product of its survival weights, so its coverage estimate is signed (here
/// 1-2.125) while a scattering sample is covered. Their mean is the coverage,
/// 1-mean(1,0.01,0.01) = 0.66; clamping each sample first would deliver 0.84.
#[test]
#[ignore="requires real GPU and pinned Slang"]
fn coloured_scattering_coverage_averages_signed_samples() -> Result<()> {
    let r = crate::test_renderer()?;
    let fixture:serde_json::Value=serde_json::from_str(include_str!("../tests/fixtures/analytic.json"))?;
    let original=fixture["buffers"]["shape_box_position"]["data"].as_array().unwrap();
    let mut positions=Vec::new();
    for z in [0.,-3.] {for p in original {
        positions.push([p[0].as_f64().unwrap(),p[1].as_f64().unwrap(),p[2].as_f64().unwrap()+z]);
    }}
    let scene:vork_scene::v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
        "version":2,"render":{"resolution":[8,8],"background":"transparent","settings":{"integrator":"path","samples":4096,"denoiser":null}},
        "buffers":{"p":{"type":"vec3","data":positions},"i":{"type":"u32","data":(0..positions.len() as u32).collect::<Vec<u32>>()}},
        "geometry":{"carrier":{"attributes":{"POSITION":"p"},"indices":"i"}},
        "programs":{"haze":{"source":"struct Inputs {}; MediumCoefficients medium(MediumContext c, Inputs i) {MediumCoefficients m={};m.scattering=float3(0.,2.302585093,2.302585093);return m;}"}},
        "materials":{"haze":{"program":"haze"}},
        "nodes":[{"type":"camera","translation":[0,0,2],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1}}},
            {"type":"mesh","name":"haze","geometry":"carrier","materials":["haze"]}]
    }))?;
    let mut installed=r.install_with_options(scene,Path::new("."),InstallOptions {test_participating_media:false,..Default::default()})?;
    let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
    let output=installed.render_frame(&r,&mut slot,0.)?;
    let pixels=output.linear_rgba.context("missing coloured haze image")?;
    let mean=pixels.iter().map(|pixel|f64::from(pixel[3])).sum::<f64>()/pixels.len() as f64;
    ensure!((mean-0.66).abs()<0.01,"coloured scattering coverage: mean alpha {mean}, expected 0.66");
    Ok(())
}

/// Null collisions in a production-admitted exponential world must estimate
/// the same coverage under unit, channel-zero and all-zero radiance gains.
#[test]
#[ignore="requires real GPU and pinned Slang"]
fn propagation_gain_does_not_change_medium_coverage() -> Result<()> {
    let r = crate::test_renderer()?;
    // Looking upward from the near plane: optical depths (0, exp(-.0005),
    // 2*exp(-.0005)). Coloured extinction makes genuine null collisions.
    let tau=(-0.0005_f64).exp();
    let expected=1.-(1.+(-tau).exp()+(-2.*tau).exp())/3.;
    let mut reference=None;
    for gain in ["float3(1.)","float3(0.,1.,1.)","float3(0.)"] {
        let scene:vork_scene::v2::Scene=vork_scene::v2::from_test_value(serde_json::json!({
            "version":2,"render":{"resolution":[8,8],"background":"transparent","settings":{"integrator":"path","samples":4096,"denoiser":null}},
            "programs":{
                "gain":{"source":format!("struct Inputs {{}}; PropagationStep propagation(PropagationContext c,Inputs i) {{PropagationStep s;s.direction=c.direction;s.distance=.25;s.radiance={gain};return s;}}")}},
            "propagation":{"program":"gain","bounds":[[-2,-2,-2],[2,2,3]]},
            "materials":{"haze":{"program":"std/height_fog","inputs":{"density":1,"color":[0,0.5,1],"absorption_color":[0,0,0],"base_height":0,"falloff":0.5,"anisotropy":0}}},
            "nodes":[{"type":"camera","rotation":[0.7071067811865476,0,0,0.7071067811865476],"material":{"program":"std/camera","inputs":{"projection":"ortho","ortho_scale":0.1,"clip_start":0.001}}},
                {"type":"light","shape":"environment","color":[0,0,0],"medium":"haze"}]
        }))?;
        let mut installed=r.install_with_options(scene,Path::new("."),InstallOptions {test_participating_media:false,..Default::default()})?;
        let mut slot=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
        let output=installed.render_frame(&r,&mut slot,0.)?;
        let pixels=output.linear_rgba.context("missing propagated haze image")?;
        let alpha=pixels.iter().map(|pixel|pixel[3]).collect::<Vec<_>>();
        let mean=alpha.iter().map(|&a|f64::from(a)).sum::<f64>()/alpha.len() as f64;
        ensure!((mean-expected).abs()<0.01,"coverage under propagation gain {gain}: mean alpha {mean}, expected {expected}");
        if let Some(ref reference)=reference {ensure!(&alpha==reference,"propagation gain {gain} changed coverage");}
        else {reference=Some(alpha);}
    }
    Ok(())
}

/// Height free flights plus independent banks must not spend fictitious worst-case
/// instruction credits. Same-seed unguarded transport is the energy oracle.
#[test]
#[ignore = "requires pinned Slang and a real GPU"]
fn height_carriers_preserve_uncapped_radiance() -> Result<()> {
    let r = crate::test_renderer()?;
    let mut value:serde_json::Value=serde_json::from_str(include_str!("../tests/fixtures/fog-height-carriers.json"))?;
    value["render"]["settings"]=serde_json::json!({"integrator":"path","samples":32,"denoiser":null});
    let scene:vork_scene::v2::Scene=vork_scene::v2::from_test_value(value)?;
    // Isolate the watchdog: hold boundary representation fixed on both sides.
    // Plane/BVH sampling differences belong to the separate energy comparison.
    for force_general in [false,true] {
        let mut reference:Option<Vec<[f32;4]>>=None;
        for limit in [None,Some(131072),Some(256)] {
            let installed=r.install_with_options(scene.clone(),Path::new("."),InstallOptions {
                test_participating_media:limit.is_none(),test_convex_media:limit.is_none(),
                test_force_general_media:force_general,test_convex_work_limit:limit,
                test_volume_bounces:64,..Default::default()
            })?;
            let mut frame=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            frame.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
            let collected=frame.collect(&r);
            {
                let output=collected?;
                let image=output.linear_rgba.context("missing linear radiance")?;
                ensure!(output.timing.terminated_medium_paths==0,"ordinary fog reached watchdog");
                ensure!(output.timing.discarded_medium_radiance==0.,"ordinary fog discarded energy");
                if let Some(control)=&reference {crate::test_linear::assert_linear_eq(control,&image);}
                else {reference=Some(image);}
            }
        }
    }
    Ok(())
}


/// Exercise the production reserve for every finite initial-solid count up to
/// the hard ceiling, including the shared allowance across auxiliary ledgers.
#[test]
#[ignore = "requires pinned Slang and Vulkan (lavapipe works)"]
fn fog_coverage_reserve_covers_containing_solids() -> Result<()> {
    let r = crate::test_renderer()?;
    const LIMIT:u32=131072;
    let source=r#"
import path_medium_work;
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> values;
[shader("compute")][numthreads(1,1,1)] void numerical_test(uint3 id:SV_DispatchThreadID) {
    PathMediumWork work={VORK_MEDIUM_WORK_LIMIT,false};
    values[0]=uint4(1u,work.remaining,invocation_medium_steps,0u);
    for(uint n=1u;n<=VORK_MEDIUM_WORK_LIMIT;n++) {
        let ok=medium_work_step(work);
        values[n]=uint4(ok ? 1u : 0u,work.remaining,invocation_medium_steps,work.failed ? 1u : 0u);
    }
    PathMediumWork auxiliary={VORK_MEDIUM_WORK_LIMIT,false};
    let exhausted=!medium_work_step(auxiliary);
    let sticky=!medium_work_step(auxiliary);
    values[VORK_MEDIUM_WORK_LIMIT+1u]=uint4(exhausted ? 1u : 0u,sticky ? 1u : 0u,work.remaining,invocation_medium_steps);
}"#;
    let bytes=u64::from(LIMIT+2)*16;
    let output=r.device.create_buffer(&wgpu::BufferDescriptor {label:None,size:bytes,usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
    let readback=r.device.create_buffer(&wgpu::BufferDescriptor {label:None,size:bytes,usage:wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST,mapped_at_creation:false});
    let define=format!("-DVORK_MEDIUM_WORK_LIMIT={LIMIT}");
    let pipeline=test_pipeline_defines(&r,source,&Native::default(),&[pipelines::buffer_entry(0,wgpu::ShaderStages::COMPUTE,wgpu::BufferBindingType::Storage {read_only:false})],(1,1,1),&[&define])?;
    let bind=r.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&pipeline.get_bind_group_layout(0),entries:&[entry(0,output.as_entire_binding())]});
    let mut encoder=r.device.create_command_encoder(&Default::default());
    {let mut pass=encoder.begin_compute_pass(&Default::default());pass.set_pipeline(&pipeline);pass.set_bind_group(0,&bind,&[]);pass.dispatch_workgroups(1,1,1);}
    encoder.copy_buffer_to_buffer(&output,0,&readback,0,bytes);
    let submission=r.queue.submit([encoder.finish()]);let (tx,rx)=std::sync::mpsc::channel();
    readback.map_async(wgpu::MapMode::Read,..,move |v| {let _=tx.send(v);});
    r.device.poll(wgpu::PollType::Wait {submission_index:Some(submission),timeout:None})?;rx.recv()??;
    let mapped=readback.get_mapped_range(..);let values:&[[u32;4]]=bytemuck::cast_slice(&mapped);
    for n in 0..=LIMIT {assert_eq!(values[n as usize],[1,LIMIT-n,n,0],"{n} containing solids");}
    assert_eq!(values[(LIMIT+1) as usize],[1,1,0,LIMIT],"auxiliary ledger renewed the invocation allowance");
    Ok(())
}

/// Finite overlapping glass/liquid needs 2N initial coverage reservations,
/// before any camera, shadow or contact work. No fog path may erase the emitter.
#[test]
#[ignore = "requires pinned Slang and a rendering device"]
fn fog_containing_glass_and_liquid_preserve_light() -> Result<()> {
    let r = crate::test_renderer()?;
    for (count,fog_x) in [(1,0.),(31,0.),(32,0.),(33,0.),(33,1000.),(65,0.)] {
        let mut value=serde_json::json!({"version":2,
            "render":{"resolution":[3,3],"background":[1,1,1]},
            "programs":{"fog":{"source":include_str!("../tests/fixtures/fog-constant.slang")}},
            "materials":{
                "fog":{"program":"fog","inputs":{"absorption":[1e-12,1e-12,1e-12],"scattering":[0,0,0]}},
                "glass":{"inputs":{"base_weight":0,"transmission_weight":1,"specular_ior":1.5,"specular_roughness":0}},
                "liquid":{"priority":1,"inputs":{"base_weight":0,"transmission_weight":1,"specular_ior":1.33,"specular_roughness":0}},
                "white":{"inputs":{"base_weight":0,"specular_weight":0,"emission_color":[1,1,1],"emission_luminance":1}}},
            "nodes":[
                {"type":"camera","material":{"program":"std/camera","inputs":{"clip_start":0.001}}},
                {"type":"mesh","geometry":{"std":"rounded_box","radius":0,"size":[2,2,2]},"materials":["fog"],"translation":[fog_x,0,0]},
                {"type":"mesh","geometry":{"attributes":{"POSITION":{"type":"vec3","data":[[-0.1,-0.1,-0.05],[0.1,-0.1,-0.05],[0.1,0.1,-0.05],[-0.1,0.1,-0.05]]}},"indices":{"type":"u32","data":[0,1,2,0,2,3]}},"materials":["white"]}]
        });
        for n in 0..count {
            let size=0.4+0.02*n as f64;
            value["nodes"].as_array_mut().unwrap().push(serde_json::json!({"type":"mesh",
                "geometry":{"std":"rounded_box","radius":0,"size":[size,size,size]},"materials":[if n==0 {"liquid"} else {"glass"}]}));
        }
        // Fog needs path transport; raster profiles refuse it.
        for profile in ["std/path"] {
            let mut scene=crate::test_scene(value.clone(),Path::new("."))?;
            scene.render.settings=vork_scene::v2::Profile::load(profile)?.resolve(serde_json::json!({"samples":1,"denoise":false}).as_object().unwrap())?;
            let installed=r.install(scene,Path::new("."))?;
            let mut frame=installed.create_frame_slot(&r,ReadbackPrecision::Float)?;
            frame.submit_outputs(&installed,&r,0.,ReadbackOutputs {float:FloatOutputs {color:true,..Default::default()},..Default::default()})?;
            let output=frame.collect(&r)?;
            assert_eq!(output.timing.terminated_medium_paths,0,"{count} solids, {profile}");
            assert_eq!(output.timing.discarded_medium_radiance,0.);
            for pixel in output.linear_rgba.context("missing linear output")? {
                for channel in &pixel[..3] {assert!((*channel-1.).abs()<1e-6,"lost emitter: {count} solids, {profile}, {pixel:?}");}
            }
        }
    }
    Ok(())
}
