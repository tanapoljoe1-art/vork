// Normal-frame and surface-gradient numerics.
float3 vector_safe_normalize(float3 v) { float n=length(v);return n>0.?v/n:float3(0.); }
// Cofactors map the two sampled height changes to a world-space slope.
// The material compiler recognizes this solve when selecting its ray footprint.
float3 vork_surface_gradient_numerator(float3 position_dx,float3 position_dy,float3 normal,
    float height_dx,float height_dy,out float determinant) {
    float3 rx=cross(position_dy,normal),ry=cross(normal,position_dx);
    determinant=dot(position_dx,rx);
    return height_dx*rx+height_dy*ry;
}
// Surface-gradient bump: callers supply screen derivatives (raster), analytical
// derivatives or ray differentials. No invented derivatives in ray/path contexts.
public float3 bump(float3 normal,float3 position_dx,float3 position_dy,float height_dx,float height_dy,
    float strength=1.,float distance=0.001,bool invert=false) {
    if(height_dx==0. && height_dy==0.) return normal;
    float determinant;
    float3 numerator=vork_surface_gradient_numerator(position_dx,position_dy,normal,height_dx,height_dy,determinant);
    if(abs(determinant)<1.e-20) return normal;
    float sign=determinant<0.?-1.:1.;
    float3 gradient=sign*numerator;
    float3 perturbed=vector_safe_normalize(abs(determinant)*normal-(invert?-distance:distance)*gradient);
    return vector_safe_normalize(lerp(normal,perturbed,saturate(strength)));
}

// Offset is measured in pixels around the shaded point. Evaluate the complete
// height expression at that offset, including its texture-coordinate mapping.
public interface BumpHeight { float evaluate(float2 pixel_offset); }
public float3 bump<T:BumpHeight>(T height, float3 normal, float3 pixel_x, float3 pixel_y,
    float strength=1., float distance=.001, float filter_width=.1, bool invert=false) {
    float width=max(filter_width,0.);
    if(width==0.) return normal;
    // Evaluate center at exact offset 0 so shared subgraphs CSE with albedo/roughness,
    // while keeping one loop copy for the two finite-difference offsets.
    float h0=height.evaluate(float2(0.));
    float samples[2];
    const float2 offsets[2]={float2(width,0.),float2(0.,width)};
    [loop] for(uint i=0u;i<2u;i++) {
        samples[i]=height.evaluate(offsets[i]);
    }
    return bump(normal,pixel_x*width,pixel_y*width,
        samples[0]-h0,
        samples[1]-h0,strength,distance,invert);
}
