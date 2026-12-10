@group(0) @binding(0) var<storage,read> controls: array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> spans: array<u32>;
@group(0) @binding(2) var<storage,read_write> cones: array<u32>;
@group(0) @binding(3) var<storage,read_write> boxes: array<f32>;

const SLOTS_PER_SPAN: u32 = 13u;

fn center(a:vec4<f32>, b:vec4<f32>, c:vec4<f32>, d:vec4<f32>, t:f32)->vec4<f32> {
    let q=mix(b,c,t);
    return mix(mix(mix(a,b,t),q,t),mix(q,mix(c,d,t),t),t);
}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let id=(group.y*65535u+group.x)*64u+lane;
    let span_count=arrayLength(&spans)/5u;
    let total_slots=span_count*SLOTS_PER_SPAN;
    let meta_offset=4u+total_slots*4u;
    if(id==0u) {cones[0]=meta_offset;cones[1]=0u;cones[2]=0u;cones[3]=0u;}
    if(id>=total_slots) {return;}
    let span=id/SLOTS_PER_SPAN;
    let step=id%SLOTS_PER_SPAN;
    let first=spans[span*5u];let left=spans[span*5u+3u];
    let a=controls[first];let b=controls[first+1u];let c=controls[first+2u];let d=controls[first+3u];
    let bend=max(length(a.xyz-2.*b.xyz+c.xyz),length(b.xyz-2.*c.xyz+d.xyz));
    var count=1u;
    if(bend>0.) {count=u32(clamp(ceil(sqrt(12.*bend/max(min(a.w,d.w),1e-30))),1.,12.));}
    let t0=f32(min(step,count))/f32(count);
    let p=select(select(center(a,b,c,d,t0),a,step==0u),d,step>=count);
    let tip=f32(left+1u)*bitcast<f32>(spans[span*5u+4u])>=0.99999994;
    let capped=(left==0u && step==0u) || (tip && step==count);
    let v_off=4u+id*4u;
    cones[v_off]=bitcast<u32>(p.x);
    cones[v_off+1u]=bitcast<u32>(p.y);
    cones[v_off+2u]=bitcast<u32>(p.z);
    cones[v_off+3u]=bitcast<u32>(p.w) | select(0u,0x80000000u,capped);
    let m_off=meta_offset+id*2u;
    cones[m_off]=span;
    cones[m_off+1u]=(step<<4u) | count;
    if(step<count) {
        let t1=f32(step+1u)/f32(count);
        let q=select(center(a,b,c,d,t1),d,step+1u==count);
        for(var k=0u;k<3u;k++) {
            boxes[id*6u+k]=min(p[k]-p.w,q[k]-q.w);
            boxes[id*6u+3u+k]=max(p[k]+p.w,q[k]+q.w);
        }
    } else {
        boxes[id*6u]=bitcast<f32>(0x7fc00000u);
        for(var k=1u;k<6u;k++) {boxes[id*6u+k]=0.;}
    }
}
