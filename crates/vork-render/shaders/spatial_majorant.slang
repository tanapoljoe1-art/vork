#ifdef VORK_PATH_CONTEXT
#ifdef VORK_SPATIAL_MAJORANTS
uint radial_knot(uint at,float radius) {
    uint index=0u;
    for(uint stride=REG_SPATIAL_CELLS/2u;stride>0u;stride>>=1u) {
        let next=index+stride;
        if(next<REG_SPATIAL_CELLS && asfloat(material_words[at+REG_SPATIAL_DATA+REG_SPATIAL_KNOT_WORDS*next])<=radius) index=next;
    }
    return index;
}
// Find a ray/sphere crossing as a proposed subdivision only. spatial_span
// independently certifies the complete chord using its guarded radius.
float next_radial_face(uint at,float3 a,float3 velocity,float begin,float limit) {
    let speed=length(velocity);
    if(!(speed>0.) || !isfinite(speed)) return limit;
    let unit=velocity/speed;
    // Move a few world-ray ulps to the outgoing side of a rounded face.
    let delta=max(16.*REG_FP32_EPSILON*max(1.,abs(begin)),
                  8.*REG_FP32_EPSILON*length(a)/speed);
    if(!(delta<limit-begin)) return limit;
    let probe=a+delta*velocity;
    let scale=max(abs(probe.x),max(abs(probe.y),abs(probe.z)));
    if(!(scale>0.) || !isfinite(scale)) return limit;
    let q=probe/scale;
    let norm=length(q);
    let k=radial_knot(at,norm*scale);
    let along=dot(q,unit);
    let perp=cross(q,unit);
    let transverse=dot(perp,perp);
    float step=-1.;
    if(along<0. && k>0u) {
        let r=asfloat(material_words[at+REG_SPATIAL_DATA+REG_SPATIAL_KNOT_WORDS*k])/scale;
        let disc=r*r-transverse;
        if(disc>0.) step=(norm-r)*(norm+r)/(-along+sqrt(disc));
    }
    if(!(step>0.) && k+1u<REG_SPATIAL_CELLS) {
        let r=asfloat(material_words[at+REG_SPATIAL_DATA+REG_SPATIAL_KNOT_WORDS*(k+1u)])/scale;
        let disc=r*r-transverse;
        if(disc>0.) {
            let root=sqrt(disc);
            step=along<0. ? root-along : (r-norm)*(r+norm)/(root+along);
        }
    }
    let face=(begin+delta)+step*scale/speed;
    return step>0. && face>begin && isfinite(face) ? min(face,limit) : limit;
}
// Find the next local Cartesian face in world-ray metres. The rounded face
// is only a proposed subdivision: certify the complete span before using a
// smaller rate. Failure costs a global-rate span, even for degenerate rays.
float spatial_span(PathMediumInterval medium,float3 origin,float3 direction,float begin,float limit,
                   out float end) {
    end=limit;
    let at=medium.spatial_directory;
    let dims=float3(material_words[at+REG_SPATIAL_DIMS],material_words[at+REG_SPATIAL_DIMS+1u],material_words[at+REG_SPATIAL_DIMS+2u]);
    let lo=volume_vec3(at+REG_SPATIAL_LOW);
    let hi=volume_vec3(at+REG_SPATIAL_HIGH);
    let width=(hi-lo)/dims;
    let kind=material_words[at+REG_SPATIAL_KIND];
    let inverse=kind==3u ? float4x4(float4(1.,0.,0.,0.),float4(0.,1.,0.,0.),float4(0.,0.,1.,0.),float4(0.,0.,0.,1.))
                         : transpose(object_normal(medium.spatial_object));
    let a=mul(float4(origin+direction*begin,1.),inverse).xyz;
    let velocity=mul(float4(direction,0.),inverse).xyz;
    if(!all(isfinite(a)) || !all(isfinite(velocity)) || !all(width>0.)) return medium.majorant;
    var cell=clamp(floor((a-lo)/width),float3(0.),dims-1.);
    var low_face=lo+cell*width;
    for(uint axis=0u;axis<3u;++axis) {
        let v=velocity[axis];
        if(v==0.) continue;
        var face=low_face[axis]+(v>0. ? width[axis] : 0.);
        var step=(face-a[axis])/v;
        // Landing on or within one ULP of the outgoing face means the chord is
        // already entering the neighbouring cell. Advance the cell index so
        // the next face clips `end` instead of falling back to the global
        // majorant for the remainder of the ray.
        if(!(step>0. && begin+step>begin)) {
            if(v<0. && cell[axis]>0.) {
                cell[axis]-=1.;
                low_face[axis]=lo[axis]+cell[axis]*width[axis];
                face=low_face[axis];
                step=(face-a[axis])/v;
            } else if(v>0. && cell[axis]+1.<dims[axis]) {
                cell[axis]+=1.;
                low_face[axis]=lo[axis]+cell[axis]*width[axis];
                face=low_face[axis]+width[axis];
                step=(face-a[axis])/v;
            }
        }
        if(step>0. && begin+step>begin) end=min(end,begin+step);
    }
    // Very thick limb intervals can touch dense air only at one endpoint.
    // Split those chords at certified shells before spending the dense rate.
    if(kind==2u && (medium.majorant-medium.other_majorant)*(end-begin)>8.)
        end=next_radial_face(at,a,velocity,begin,end);
    let b=mul(float4(origin+direction*end,1.),inverse).xyz;
    // Absolute operand sums include cancellation in the world ray *and* in
    // the inverse transform. Two ray operations and a four-term affine dot
    // fit inside gamma(8) for each endpoint and interior evaluation. Reserve
    // twice that for endpoint interpolation, plus the face/width arithmetic.
    let scale=abs(origin)+abs(direction)*end;
    let magnitude=scale.x*abs(inverse[0].xyz)+scale.y*abs(inverse[1].xyz)
                 +scale.z*abs(inverse[2].xyz)+abs(inverse[3].xyz);
    let error=64.*REG_FP32_EPSILON*(magnitude+max(abs(lo),abs(hi)))+1.17549435e-38;
    if(!all(isfinite(error)) || !all(isfinite(b))) return medium.majorant;
    float bound=0.;
    if(kind==2u) {
        // A supporting plane bounds radius throughout the chord. Its normal
        // can be approximate: every unit direction gives a valid lower
        // bound. Use a normal towards the chord's closest point for tightness.
        let delta=b-a;
        let den=dot(delta,delta);
        let t=den>0. ? saturate(-dot(a,delta)/den) : 0.;
        let near=a+t*delta;
        let largest=max(abs(near.x),max(abs(near.y),abs(near.z)));
        if(!(largest>0.) || !isfinite(largest)) return medium.majorant;
        let n=near/largest;
        let projected=min(dot(n,a),dot(n,b));
        let guard=dot(abs(n),error);
        let radius=(projected-guard)/(length(n)*(1.+16.*REG_FP32_EPSILON));
        if(!isfinite(radius)) return medium.majorant;
        let index=radial_knot(at,radius);
        bound=asfloat(material_words[at+REG_SPATIAL_DATA+1u+REG_SPATIAL_KNOT_WORDS*index]);
    } else {
        // Baked domains overlap by a quarter cell. The smaller on-device
        // margin leaves room for rounding in this comparison itself.
        if(any(min(a,b)-error<low_face-width*.125) ||
           any(max(a,b)+error>low_face+width*1.125)) return medium.majorant;
        let index=uint(cell.x)+uint(dims.x)*(uint(cell.y)+uint(dims.y)*uint(cell.z));
        bound=asfloat(material_words[at+REG_SPATIAL_DATA+index]);
    }
    return min(medium.majorant,medium_majorant_add(medium.other_majorant,bound));
}
#endif
// Always-compiled tracking work guard for one ray-interval phase (transmission
// or collision). The base allowance covers thin/empty intervals and normal
// Poisson upper tails while catching runaway loose bounds with negligible real
// extinction. Observed real optical depth (sum of max-channel sigma/rate)
// scales the allowance so thick valid heterogeneous media integrate through
// their full fp32 transmittance range at moderate majorant looseness, capped
// by an unconditional hard ceiling per phase and per invocation.
static const uint MEDIUM_TRACKING_BASE_PROPOSALS=448u;
static const float MEDIUM_TRACKING_PROPOSALS_PER_TAU=32.;
static const uint MEDIUM_TRACKING_MAX_PROPOSALS=4096u;
static const uint MEDIUM_INVOCATION_MAX_PROPOSALS=16384u;

static uint medium_invocation_proposals=0u;

struct MediumTrackingWork {
    uint proposals;
    float optical_depth;
};

void medium_tracking_observe(inout MediumTrackingWork tracking,float3 ratio) {
    let real=saturate(max(ratio.x,max(ratio.y,ratio.z)));
    if(isfinite(real)) tracking.optical_depth=min(tracking.optical_depth+real,1e6);
}

bool medium_tracking_allow(inout MediumTrackingWork tracking) {
    let scaled=float(MEDIUM_TRACKING_BASE_PROPOSALS)
        +MEDIUM_TRACKING_PROPOSALS_PER_TAU*tracking.optical_depth;
    let limit=min(MEDIUM_TRACKING_MAX_PROPOSALS,uint(min(scaled,float(MEDIUM_TRACKING_MAX_PROPOSALS))));
    if(tracking.proposals>=limit || medium_invocation_proposals>=MEDIUM_INVOCATION_MAX_PROPOSALS) {
        path_boundary_error(REG_PATH_MEDIUM_WORK,0u);
        return false;
    }
    tracking.proposals++;
    medium_invocation_proposals++;
    return true;
}

float next_medium_proposal(inout PathMediumInterval medium,float3 origin,float3 direction,float cursor,
    float limit,bool collision,out float rate,inout uint rng,inout MediumTrackingWork tracking VORK_WORK_PARAMETER) {
    rate=medium.majorant;
    if(!medium.valid) return limit;
    // One representable distance per proposal guarantees progress but can
    // still spend millions of coefficient evaluations inside a single span.
    if(!medium_tracking_allow(tracking)) {
        medium.valid=false;
        return limit;
    }
#ifdef VORK_SPATIAL_MAJORANTS
    // Below one expected arrival even an empty table saves less than one
    // coefficient query. The original process is exact over that tail.
    if(medium.spatial_directory!=0u && limit<REG_FP32_MAX && rate*(limit-cursor)>1.) {
        // One optical-depth variate crosses successive constant-rate spans.
        // Height fog keeps its existing independent inhomogeneous proposal.
        let height=collision && medium.exponential;
        float optical=0.;
        if(!height) {
#ifdef VORK_MEDIUM_WORK_LIMIT
            if(!medium_work_step(medium_work)) return REG_FP32_MAX;
#endif
            optical=-log(1.-path_random(rng));
        }
        for(uint span=0u;span<152u;++span) {
            if(!(medium.span_begin<=cursor && cursor<medium.span_end)) {
                medium.span_begin=cursor;
                float endpoint;
                medium.span_rate=spatial_span(medium,origin,direction,cursor,limit,endpoint);
                medium.span_end=endpoint;
            }
            let end=min(limit,medium.span_end);
            rate=max(medium.source_floor,medium.span_rate);
            if(height) {
                let candidate=medium_interval_candidate(medium,origin,direction,cursor,rate,end,rng VORK_WORK_ARGUMENT);
                if(candidate<end) return candidate;
            } else if(rate>0.) {
                let tau=rate*(end-cursor);
                if(optical<tau) {
                    let candidate=max(cursor+optical/rate,asfloat(asuint(cursor)+1u));
                    if(candidate<end) return candidate;
                    optical=0.;
                } else optical-=tau;
            }
            if(end>=limit) return limit;
            cursor=end;
        }
        rate=medium.majorant;
        if(!height && rate>0.) return max(cursor+optical/rate,asfloat(asuint(cursor)+1u));
    }
#endif
    return collision ? medium_interval_candidate(medium,origin,direction,cursor,rate,limit,rng VORK_WORK_ARGUMENT)
                     : medium_candidate(cursor,rate,rng VORK_WORK_ARGUMENT);
}
#endif
