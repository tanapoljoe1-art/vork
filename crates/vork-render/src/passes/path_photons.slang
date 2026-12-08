import photon_tickets;
import photon_strata;
// Included in the private Surface, admission, reset and finish variants.
bool photon_pass() { return (path_settings.sampling.z & PATH_PHOTON_PASS)!=0u; }
static const uint photon_ids=REG_PHOTON_IDS, photon_buckets=REG_PHOTON_BUCKETS;
static const uint photon_receiver_chain=1u<<24u, photon_glass_chain=1u<<25u;

// Each pass jitters a shared set of wavelength strata. A camera path that has
// sampled a wavelength can merge with photons at exactly the same wavelength.
float photon_wavelength(uint stratum) {
    uint rng=pixel_hash(exposure_seed() ^ 0x5c5fe783u ^
        pixel_hash(uint(frame.temporal.x)) ^ pixel_hash(stratum));
    return REG_SPECTRAL_MIN_NM+REG_SPECTRAL_SPAN_NM*
        ((float(stratum)+path_random(rng))/float(photon_wavelength_strata));
}

uint photon_count() { return min(photon_ids,path_settings.pool.x); }
uint photon_base() {
    uint count,stride;
    path_blockers.GetDimensions(count,stride);
    return count-photon_buckets-REG_PHOTON_RECORD_WORDS*photon_count();
}
// Frame.params packs near, far, inverse display gain and the sun launch distance.
float photon_launch_distance() { return frame.params.w; }
// Clip w is axial eye distance for perspective and one for orthographic.
float photon_depth(float3 position) {
    return abs(mul(float4(position,1.),frame.vp).w);
}
float photon_radius_scale() {
    // An eight-pixel initial disk with the surface KDE rate R ~ N^(-1/6):
    // squared bias scales as R^4 and variance as 1/(N R^2).
    let scale=16.*pow(1.+frame.temporal.x,-1./6.)/(float(path_image_size().y)*abs(frame.projection.x));
    return frame.flags.x>.5 ? scale : min(.25,scale);
}
float photon_grid_depth(float3 relative) {
    return frame.flags.x>.5 ? 1. : length(relative);
}
int photon_level(float depth) {
    if(frame.flags.x>.5) return 0;
    return int(floor(log2(min(REG_FP32_MAX,max(depth,max(1e-8,frame.params.x))))));
}
int3 photon_cell(float3 relative,float width) {
    // Largest and smallest fp32 values convertible to signed cell indices.
    return int3(clamp(floor(relative/width),-2147483648.,2147483520.));
}
uint photon_bucket(int3 cell,int level) {
    uint3 u=asuint(cell);
    return pixel_hash(u.x ^ pixel_hash(u.y ^ pixel_hash(u.z ^ pixel_hash(asuint(level))))) % photon_buckets;
}
void photon_write3(uint at,float3 value) {
    for(uint k=0;k<3;k++) path_blockers[at+k]=asuint(value[k]);
}
float3 photon_read3(uint at) {
    return asfloat(uint3(path_blockers[at],path_blockers[at+1u],path_blockers[at+2u]));
}
void photon_deposit(uint id,uint object,float3 position,float3 flux,float3 incoming,uint transmissions,uint reflections,
    float wavelength,float spectral_flux) {
    uint at=photon_base()+photon_buckets+REG_PHOTON_RECORD_WORDS*id;
    photon_write3(at+REG_PHOTON_POSITION,position);
    photon_write3(at+REG_PHOTON_FLUX,flux);
    photon_write3(at+REG_PHOTON_INCOMING,incoming);
    path_blockers[at+REG_PHOTON_OBJECT]=object;
    // Both halves share the profile's path and lobe budgets.
    path_blockers[at+REG_PHOTON_COUNTS]=transmissions|(reflections<<8u);
    path_blockers[at+REG_PHOTON_WAVELENGTH]=asuint(wavelength);
    path_blockers[at+REG_PHOTON_SPECTRAL_FLUX]=asuint(spectral_flux);
    let relative=position-frame.eye.xyz;
    let level=photon_level(photon_grid_depth(relative));
    let cell=photon_cell(relative,exp2(float(level)+1.)*photon_radius_scale());
    uint previous;
    InterlockedExchange(path_blockers[photon_base()+photon_bucket(cell,level)],id+1u,previous);
    path_blockers[at+REG_PHOTON_NEXT]=previous;
}
// Rough dielectric reflection on a matte receiver can see the same focused
// light as its diffuse lobe. Leaving that event to a backward path produces
// isolated sun hits in an otherwise smooth density estimate.
uint photon_receiver_events(Closure c) {
    return REG_RAY_DIFFUSE | ((c.specular_roughness>0. && (path_settings.limits.w&3u)==3u) ? REG_RAY_SPECULAR : 0u);
}
float3 photon_gather(uint slot,uint object,float3 position,float3 normal,Closure c,float3 view,
    float3 smooth_normal,float3 throughput,float weight) {
    let depth=photon_depth(position);
    let scale=photon_radius_scale();
    let radius=frame.flags.x>.5 ? scale : max(depth,max(1e-8,frame.params.x))*scale;
    let base=photon_base();
    let depths=path_depths(slot);
    let eye_depth=depths.x;
    let eye_transmissions=depths.w;
    let eye_reflections=depths.z;
    if((path_settings.limits.w&PATH_REFRACTIVE_CAUSTICS)==0u) return 0.;
    uint events=photon_receiver_events(c);
    if(depths.y>=path_settings.bounces.y) events &= ~REG_RAY_DIFFUSE;
    if(eye_reflections>=path_settings.bounces.z) events &= ~REG_RAY_SPECULAR;
    if(events==0u) return 0.;
    let prepared=transport_prepare(c,view,false,smooth_normal,normal);
    let eye_wavelength=vork_path_wavelength;
    let eye_spectral=eye_wavelength>0.;
    // With no preceding surface response, integrate every wavelength at the
    // receiver. Otherwise the prefix is evaluated at one shared wavelength.
    let primary=!eye_spectral && eye_depth==0u &&
        path_pixels[column_address(PathColumn.TransparentCount,slot)]==0u &&
        (!tracks_optics() || path_pixels[column_address(PathColumn.OpticalCount,slot)]==0u);
    let merge_nm=eye_spectral ? eye_wavelength : (spectral_camera() ? prefix_wavelength(slot) : 0.);
    let merge_weight=eye_spectral ? throughput.x : (merge_nm>0. ? prefix_weight(slot).x*weight : 0.);
    let merge_response=merge_nm>0. ? spectral_response(merge_nm)*float(photon_wavelength_strata) : float3(0.);
    let merge_closure=eye_spectral || merge_nm<=0. ? c : sampled_reflectance(c,spectral_basis(merge_nm));
    var merge_prepared=prepared;
    if(!primary && !eye_spectral && merge_nm>0.) {
        vork_path_wavelength=merge_nm;
        merge_prepared=transport_prepare(merge_closure,view,false,smooth_normal,normal);
        vork_path_wavelength=eye_wavelength;
    }
    float3 rgb_sum=0., spectral_sum=0.;
    // A point in the support disk differs in distance to the eye by at most
    // radius. Eye-relative coordinates preserve precision at distant origins.
    let relative=position-frame.eye.xyz;
    let grid_depth=photon_grid_depth(relative);
    let depth_span=frame.flags.x>.5 ? 0. : radius;
    let first_level=photon_level(grid_depth-depth_span);
    let last_level=photon_level(grid_depth+depth_span);
    // The perspective radius is at most a quarter of the near-clamped eye
    // distance. The radial interval spans less than a factor of two, hence
    // at most two adjacent octaves. Orthographic photons all occupy level 0.
    let levels=uint(clamp(last_level-first_level+1,0,2));
    for(uint l=0u;l<levels;l++) {
        let level=first_level+int(l);
        let width=exp2(float(level)+1.)*scale;
        let lo=photon_cell(relative-radius,width);
        let hi=photon_cell(relative+radius,width);
        // The disk diameter is under three cell widths. At distant origins
        // fp32 endpoint arithmetic can also round across coarse grid indices.
        // In the signed cell range each rounding costs at most 128 cells
        // (half an ulp at 2^31), at each of two operations on each endpoint.
        let cells=min(asuint(hi)-asuint(lo),uint3(515u))+1u;
        for(uint z=0u;z<cells.z;z++) for(uint y=0u;y<cells.y;y++) for(uint x=0u;x<cells.x;x++) {
            let cell=lo+int3(x,y,z);
            uint link=path_blockers[base+photon_bucket(cell,level)];
            for(uint steps=0u;steps<photon_count();steps++) {
                if(link==0u || link>photon_count()) break;
                let at=base+photon_buckets+REG_PHOTON_RECORD_WORDS*(link-1u);
                link=path_blockers[at+REG_PHOTON_NEXT];
                if(path_blockers[at+REG_PHOTON_OBJECT]!=object) continue;
                let point=photon_read3(at+REG_PHOTON_POSITION);
                let delta=point-position;
                if(dot(delta,delta)>radius*radius) continue;
                let relative_point=point-frame.eye.xyz;
                if(photon_level(photon_grid_depth(relative_point))!=level || any(photon_cell(relative_point,width)!=cell)) continue;
                let incoming=photon_read3(at+REG_PHOTON_INCOMING);
                if(dot(normal,incoming)<=0.) continue;
                let counts=path_blockers[at+REG_PHOTON_COUNTS];
                let transmissions=counts&255u;
                let reflections=counts>>8u;
                if(eye_depth+1u+transmissions+reflections>path_settings.bounces.x ||
                    eye_transmissions+transmissions>path_settings.bounces.w ||
                    eye_reflections+reflections>path_settings.bounces.z ||
                    (reflections>0u && (path_settings.limits.w&PATH_REFLECTIVE_CAUSTICS)==0u)) continue;
                let receiver_events=eye_reflections+reflections==path_settings.bounces.z ? events&~REG_RAY_SPECULAR : events;
                // A normalized parabolic disk reaches zero continuously at its edge.
                let nm=asfloat(path_blockers[at+REG_PHOTON_WAVELENGTH]);
                let kernel=2.*(1.-dot(delta,delta)/(radius*radius));
                let cosine=dot(normal,incoming);
                // Negative wavelength tags the spectral prefix of an RGB photon.
                if(nm<=0. && !eye_spectral) {
                    rgb_sum+=kernel*photon_read3(at+REG_PHOTON_FLUX)*transport_eval_mask(c,view,incoming,receiver_events,prepared)/cosine;
                } else if(nm!=0. && (primary || abs(nm)==merge_nm)) {
                    let flux=asfloat(path_blockers[at+REG_PHOTON_SPECTRAL_FLUX]);
                    if(primary) {
                        vork_path_wavelength=nm;
                        let receiver=sampled_reflectance(c,spectral_basis(nm));
                        let spectral_prepared=transport_prepare(receiver,view,false,smooth_normal,normal);
                        spectral_sum+=kernel*flux*transport_eval_mask(receiver,view,incoming,receiver_events,spectral_prepared).x/cosine*spectral_response(nm)*weight;
                    } else {
                        vork_path_wavelength=merge_nm;
                        spectral_sum+=kernel*flux*transport_eval_mask(merge_closure,view,incoming,receiver_events,merge_prepared).x/cosine*merge_response*merge_weight;
                    }
                    vork_path_wavelength=eye_wavelength;
                }
            }
        }
    }
    let normalization=REG_PI*radius*radius*float(photon_count());
    return throughput*(rgb_sum/normalization)+spectral_sum/normalization;
}
// The initial partition covers constant mesh emission, rectangular area lights and delta suns.
// Other source families retain their ordinary estimator.
bool photon_lamp(uint index) {
    return (lights[index].shadow_offsets[REG_LIGHT_RAY_WORD]&REG_LIGHT_RAY_PHOTON)!=0u;
}
struct PathPhotonSourceWeights : IPhotonSourceWeights {
    static float weight(uint i, uint lamps) {
        if(i==lamps) {
            return path_words[mesh_emitters()]!=0u ? path_emitter_weights[1]*REG_PI : 0.;
        }
        if(!photon_lamp(i)) return 0.;
        let source=light_values<Unspecialized>(i);
        let aperture=path_settings.photon_aperture;
        let power=max(source.radiance.x,max(source.radiance.y,source.radiance.z));
        let delta=aperture.xyz-source.position.xyz;
        return power*(source.position.w==0. ? REG_PI*aperture.w*aperture.w :
            min(1.,aperture.w*aperture.w/max(dot(delta,delta),1e-30)));
    }
}
// The reset dispatch owns the source prefix immediately before the hash heads.
void photon_build_sources() {
    let count=uint(frame_light_count(frame))+1u;
    photon_build_prefix<PathPhotonSourceWeights>(path_blockers,photon_base()-count,count);
}
bool photon_source(uint id,out float3 origin,out float3 direction,out float3 power) {
    origin=0.;direction=float3(0.,1.,0.);power=0.;
    uint pass_seed=pixel_hash(exposure_seed() ^ 0xa4b73291u ^ pixel_hash(uint(frame.temporal.x)+17u));
    uint rng=pixel_hash(id ^ pass_seed);
    let lamps=uint(frame_light_count(frame));
    let aperture=path_settings.photon_aperture;
    let start=photon_base()-(lamps+1u);
    if(path_blockers[start+lamps]==0u) return false;
    float inverse_probability;
    let choice=photon_select_ticket(path_blockers,start,lamps,rng,inverse_probability);
    // Use the same scrambled Sobol prefix at every tile size. The four
    // dimensions cover both the source aperture and emission direction.
    let sampler=path_sampler(uint2(0u),id,photon_ids,pass_seed);
    let emission=path_camera_sample(sampler);
    let uv=emission.xy;
    let disk=polar_disk(uv);
    if(choice<lamps) {
        let lamp=light_values<Unspecialized>(choice);
        if(lamp.position.w==3. && lamp.emitter_u.w==0.) {
            let a=emission.z-.5;
            let b=emission.w-.5;
            origin=lamp.position.xyz+a*lamp.emitter_u.xyz+b*lamp.emitter_v.xyz;
            float pdf_ratio;
            direction=area_photon_direction(lamp,origin,aperture,uv,disk,pdf_ratio);
            power=inverse_probability*pdf_ratio*lamp.radiance.rgb*emitter_profile<Unspecialized>(lamp,direction,material_words);
            return any(power>0.);
        }
        if(lamp.position.w!=0.) return false;
        float unused_distance;
        direction=-emitter_direction(lamp,float3(0.),emission.zw,unused_distance);
        origin=aperture.xyz+basis_direction(direction,float3(disk,0.))*aperture.w
            -photon_launch_distance()*direction;
        power=lamp.radiance.rgb*emitter_profile<Unspecialized>(lamp,direction,material_words)*(inverse_probability*REG_PI*aperture.w*aperture.w/pow(cos(.5*lamp.params.y),2.));
    } else {
        let g=PathGeometry(path_words,path_hit_buffers);
        if(path_emitter_weights[1]<=0.) return false;
        let u=path_triangle(sampler);
        let tri=emitter_mesh_sample<PathGeometry>(g,mesh_emitters(),u,path_point_primitive_bits(sampler),path_emitter_weights);
        let point=hit_emitter<PathGeometry>(g,tri.instance,tri.primitive,tri.object,(float3x4)object_normal(tri.object),tri.barycentrics);
        let material=material_record(tri.object);
        let flags=material_records[material].tag.z;
        if((flags&REG_FLAG_CONSTANT_PROGRAM_EMISSION)==0u || tri.probability<=0.) return false;
        bool two=(flags&REG_FLAG_DOUBLE_SIDED)!=0u;
        let normal=two && path_random(rng)<.5 ? -point.face : point.face;
        direction=basis_direction(normal,float3(disk,sqrt(max(0.,1.-dot(disk,disk)))));
        origin=origin_offset(tri.object,point.point,normal,direction);
        power=constant_radiance(material)*material_constant_alpha(material)*(REG_PI*point.area*inverse_probability*(two?2.:1.)/tri.probability);
    }
    return any(power>0.);
}
bool photon_matte(Closure c) {
    return c.base_weight>0. && c.base_metalness==0. &&
        c.transmission_weight==0. && c.subsurface_weight==0. &&
        c.coat_weight==0. && c.fuzz_weight==0. && !c.geometry_thin_walled;
}
bool photon_dielectric(bool solid, Closure c) {
    return solid && !c.geometry_thin_walled && c.specular_roughness==0. && c.transmission_weight>0.;
}
