#ifdef VORK_PATH_SAMPLING_CONTEXT
[[vk::binding(27,0)]] StructuredBuffer<uint> path_environment_images : register(t17);
#ifdef VORK_CAMERA_ENVIRONMENT
export float4 camera_environment_image(uint address,float2 uv) {
    return environment_image_at(path_environment_images,material_words,address,uv);
}
#endif
// `linked` callers have already applied the light's receiver links themselves: a
// medium scatter weights each component by its own carrier's groups, so no one
// receiver set stands for the scattering point.
float3 path_environment_rgb_only(float3 direction, uint event, uint groups, float3 origin, bool linked=false,
    bool replay_camera_environment=false, float3 replayed_camera_rgb=float3(0.)) {
    if ((frame.environment_links.x&event)==0u || (event!=REG_RAY_CAMERA && !linked && !light_receives(frame.environment_links.x,frame.environment_links.y,groups))) {return float3(0.);}
    var radiance=frame.radiance.xyz;
    if (frame.environment.x>0.) {
        float3 source;
#ifdef VORK_CAMERA_ENVIRONMENT
        if (event==REG_RAY_CAMERA) {
            source=primary_environment(frame.medium.z,mul(float4(origin,0.),frame.environment_rotation).xyz,normalize(mul(float4(direction,0.),frame.environment_rotation).xyz),frame.scene.x);
        } else
#endif
        if (event==REG_RAY_CAMERA && path_settings.matte.z!=PATH_CAMERA_ENVIRONMENT_LIGHTING) {
            // Transport consumes the sample saved by camera admission. Catcher
            // replay evaluates its plate during admission and has the RGB locally.
#ifdef VORK_STAGED_PROPAGATION
            if (path_settings.matte.z==PATH_CAMERA_ENVIRONMENT_PROPAGATED) {source=escaped_environment;}
            else
#endif
            if (path_settings.matte.z==PATH_CAMERA_ENVIRONMENT_CONSTANT) {source=path_environment_constant[0].rgb;}
            else if (replay_camera_environment) {source=replayed_camera_rgb;}
            else if (path_settings.matte.z==PATH_CAMERA_ENVIRONMENT_SAMPLE && path_settings.pool.y>1u) {
                uint2 size = path_image_size();
                let at=output_address(path_environment_plane,path_camera_pixel.y*size.x+path_camera_pixel.x,0u);
                source=asfloat(uint3(path_pixels[at],path_pixels[at+1u],path_pixels[at+2u]));
            } else {source=path_output[path_camera_pixel].rgb;}
        }
        // The retained view contains lighting only; camera escapes evaluate the program.
        else {source=environment_radiance(path_environment_source,environment_uv(direction,frame.environment_rotation),uint(frame.environment_color.w));}
        radiance+=source*frame.environment.x*frame.environment_color.rgb;
    }
    return radiance;
}
float3 path_environment_rgb(float3 direction, uint event, uint groups, float3 origin, bool linked=false,
    bool replay_camera_environment=false, float3 replayed_camera_rgb=float3(0.)) {
    let distant=event==REG_RAY_CAMERA ? camera_distant_lights(frame,lights,direction) : float3(0.);
    return distant + path_environment_rgb_only(direction,event,groups,origin,linked,replay_camera_environment,replayed_camera_rgb);
}
float3 path_environment(float3 direction, uint event, uint groups, float3 origin=float3(0.), bool linked=false) {
    return path_spectrum(path_environment_rgb(direction,event,groups,origin,linked),true);
}
bool environment_strategy() {return frame.environment.x>0.;}
float environment_density(float3 direction) {
    let local=normalize(mul(float4(direction,0.),frame.environment_rotation).xyz);
    return environment_proposal_pdf(path_environment_distribution,path_settings.environment.xy,local);
}
float3 environment_direction(float2 u, out float pdf) {
    let local=environment_proposal_sample(path_environment_distribution,path_settings.environment.xy,u,pdf);
    return normalize(mul(frame.environment_rotation,float4(local,0.)).xyz);
}

#endif
