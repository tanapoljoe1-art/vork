DielectricHit pane_first_hit(float3 origin,float3 direction,uint mask) {
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(path_scene,RAY_FLAG_NONE,mask,path_ray(origin,direction,REG_FP32_MAX));
    DielectricHit hit={};
    hit.t=-1.;
    for(uint trips=0u;query.Proceed();trips++) {
        if(loop_exhausted(trips,REG_RAY_QUERY_CANDIDATE_ALLOWANCE,REG_LOOP_SITE_PANE_QUERY)) return hit;
    }
    if(query.CommittedStatus()==COMMITTED_TRIANGLE_HIT) {
        hit.t=query.CommittedRayT();
        hit.instance=query.CommittedInstanceIndex();
        hit.object=query.CommittedInstanceID();
        hit.primitive=query.CommittedPrimitiveIndex();
        hit.world_to_object=query.CommittedWorldToObject3x4();
        hit.barycentrics=query.CommittedTriangleBarycentrics();
    }
    return hit;
}

// The air-to-air direction Jacobian of two parallel planar faces is one.
// Start at the receiver. Only the interior and exit origin change direction
// or position. Each query uses the current triangle pose.
[noinline]
float3 pane_transmittance(float3 origin,float3 launch) {
    float3 direction=launch;
    float3 weight=1.;
    float3 entry_point=0.,entry_normal=0.;
    uint owner=~0u;
    DielectricSegment medium={};
    let geometry=PathGeometry(path_words,path_hit_buffers);
    for(uint k=0u;k<2u;k++) {
        let hit=pane_first_hit(origin,direction,0xffu);
        if(hit.t<=0. || material_records[material_record(hit.object)].tag.x!=0u) return 0.;
        let visibility=REG_RAY_DIFFUSE|REG_RAY_SPECULAR|REG_RAY_SHADOW|REG_RAY_TRANSMISSION;
        if((objects[hit.object].metadata.y&visibility)!=visibility) return 0.;
        let solid=instance_solid<PathGeometry>(geometry,hit.instance,path_settings.boundaries.xw);
        if(solid==~0u || (k==1u && solid!=owner)) return 0.;
        let h=dielectric_surface<Unspecialized,NoPrograms,PathGeometry>(geometry,hit,direction,float2(0.),Lobe(0u,0.));
        let c=h.s.closure;
        if(h.s.discarded || !material_covers_side<Unspecialized>(h.v,h.entering) ||
           h.entering!=(k==0u) || c.geometry_thin_walled ||
           VORK_PANE_SCALAR_MISMATCH(c)) return 0.;
        let tri=hit_triangle<PathGeometry>(geometry,hit.instance,hit.primitive,hit.object,hit.world_to_object);
        if(any(tri.c[0].NORMAL!=tri.c[1].NORMAL) || any(tri.c[0].NORMAL!=tri.c[2].NORMAL)) return 0.;
        let n=transport_valid_interface_normal(c.geometry_normal,h.face,-direction);
        if(length(cross(n,h.face))>1e-6 || dot(n,direction)>=0.) return 0.;
        let ior=dielectric_ior(c);
        if(k==0u) {
            // The ordinary null connection already owns index-matched glass.
            if(ior==1. && (c.transmission_depth<=0. || all(c.transmission_color==1.))) return 0.;
            owner=solid;entry_point=h.v.world;entry_normal=n;
            medium=path_segment(path_boundary(hit.object,c,material_record(hit.object)));
        } else {
            if(ior!=medium.ior || length(n-entry_normal)>1e-6) return 0.;
            weight*=segment_attenuation(medium,length(h.v.world-entry_point));
        }
        let relative=k==0u ? ior : 1./ior;
        let outgoing=refract(direction,n,1./relative);
        if(!any(outgoing)) return 0.;
        let sampled=prepare_for_wavelength(RgbClosure(c));
        let cosine=-dot(n,direction);
        let reflection=dielectric_specular_only(c) ? gltf_dielectric_fresnel(sampled.value,cosine,relative)
            : float3(fresnel(cosine,relative));
        weight*=(1.-reflection)*surface_transmission_tint(sampled.value);
        direction=k==0u ? normalize(outgoing) : launch;
        origin=path_origin(h,h.v.world,surface_position_error(hit.object,h.v.world),direction);
    }
    return pane_first_hit(origin,launch,0xffu).t<0. ? weight : float3(0.);
}

// Every powered analytic lamp has nonzero selection probability in the light tree
// and the receiver-guided mixture. Global links allow the exit to identify the
// competing proposal without retaining receiver-specific light links per pixel.
bool pane_sun(uint i) {
    let lamp=lights[i];
    let events=REG_RAY_DIFFUSE|REG_RAY_SPECULAR|REG_RAY_TRANSMISSION|REG_LIGHT_LINK_ALL;
    let shadows=REG_LIGHT_RAY_SHADOWED|REG_LIGHT_RAY_SHADOWED_BY_ALL;
    return lamp.position.w==0. && (lamp.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&events)==events &&
        (lamp.shadow_offsets[REG_LIGHT_RAY_WORD]&shadows)==shadows && any(lamp.radiance.rgb>0.);
}
bool pane_disk_hit(float3 world,float3 direction) {
    for(uint i=0u;i<uint(frame_light_count(frame));i++) {
        if(pane_sun(i) && emitter_eval_li<Unspecialized>(light_values<Unspecialized>(i),world,direction).pdf>0.) return true;
    }
    return false;
}
bool pane_sun_direction_match(float3 direction) {
    for(uint i=0u;i<uint(frame_light_count(frame));i++) {
        if(!pane_sun(i)) continue;
        let l=light_values<Unspecialized>(i);
        let axis=normalize(-l.direction.xyz);
        if(dot(axis,direction)<=0.) continue;
        if(emitter_delta(l)) {
            if(dot(axis,direction)>=1.-1e-4) return true;
        } else {
            let sine=sin(l.params.y);
            let perp=cross(axis,direction);
            if(dot(perp,perp)<=sine*sine+1e-6) return true;
        }
    }
    return false;
}
