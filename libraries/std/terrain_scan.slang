// Terrain-local metres, with a right-handed UV frame on each positive axis.
import vork;
import std.texture;
import std.procedurals;

public struct RockScan {
    public Image albedo;
    public Image roughness;
    public Image normal;
    public Image height;
    public float width;
    public float depth;
    public float height_center;
};

public float rock_scan_exposure(float soil, float talus, float slope) {
    // Terrain stores vertical thickness. Measure cover through the face,
    // including current sediment in soil. Cumulative deposition is history.
    float normal_fraction = max(0.15,cos(slope));
    return (1.-smoothstep(0.025,0.145,soil*normal_fraction))
         * (1.-smoothstep(0.015,0.12,talus*normal_fraction));
}

float2 project_rock(float3 p, int axis) {
    if (axis == 0) return p.zy*float2(-1.,1.);
    if (axis == 1) return p.xz*float2(1.,-1.);
    return p.xy;
}

float3 lift_rock(float2 v, int axis) {
    if (axis == 0) return float3(0.,v.y,-v.x);
    if (axis == 1) return float3(v.x,0.,-v.y);
    return float3(v,0.);
}

float3 rock_weights(float3 n) {
    float3 w = max(abs(n)-0.12,0.);
    w *= w;
    w *= w;
    return w/(w.x+w.y+w.z);
}

struct RockChart {
    float2 uv;
    float2 dx;
    float2 dy;
    float3 weight;
    int2 first;
    int2 second;
    int2 third;
};

RockChart rock_chart(float2 uv, float2 dx, float2 dy) {
    // A triangle lattice assigns three repeat offsets to every point.
    // Neighbouring triangles agree on the two vertices of their shared edge.
    // Offset each whole chart: the scan's physical scale is preserved.
    float2 lattice = float2(uv.x-0.577350269*uv.y,1.154700538*uv.y);
    int2 cell = int2(floor(lattice));
    float2 f = frac(lattice);
    bool upper = f.x+f.y > 1.;
    float3 w = upper ? float3(f.x+f.y-1.,1.-f.y,1.-f.x)
                     : float3(1.-f.x-f.y,f.x,f.y);
    w = w*w*(3.-2.*w);
    return RockChart(uv,dx,dy,w/(w.x+w.y+w.z),
                     cell+(upper ? int2(1,1) : int2(0,0)),cell+int2(1,0),cell+int2(0,1));
}

float2 rock_offset(int2 cell, int axis) {
    return float2(tex_random(int3(cell,axis)),tex_random(int3(cell,axis+11)));
}

float4 rock_map(Image image, RockChart chart, int axis, ShadingContext ctx) {
    TextureFootprint f = texture_footprint(chart.uv,chart.dx,chart.dy,ctx);
    f.uv += rock_offset(chart.first,axis);
    float4 a = texture_sample(image,f,ctx);
    f.uv = chart.uv+rock_offset(chart.second,axis);
    float4 b = texture_sample(image,f,ctx);
    f.uv = chart.uv+rock_offset(chart.third,axis);
    return a*chart.weight.x+b*chart.weight.y+texture_sample(image,f,ctx)*chart.weight.z;
}

RockChart rock_low_band(RockChart chart, float width) {
    chart.dx = float2(width,0.);
    chart.dy = float2(0.,width);
    return chart;
}

float rock_geometry_height(Image height, RockChart chart, int axis, ShadingContext ctx, float cutoff) {
    // Use the same isotropic mip lookup at a vertex and in the shading residual.
    ctx.sample_spread = float3(0.);
    return rock_map(height,rock_low_band(chart,cutoff),axis,ctx).r;
}

float rock_geometry_weight(float cutoff) {
    return 1.-smoothstep(0.65,1.,cutoff);
}

public float3 rock_scan_displace(DisplacementContext ctx, RockScan scan, float exposure, float mesh_edge) {
    if (!(scan.width > 0.) || scan.depth <= 0. || exposure <= 0.) return float3(0.);
    float cutoff = 2.*mesh_edge/scan.width;
    float geometry_weight = rock_geometry_weight(cutoff);
    if (geometry_weight <= 0.) return float3(0.);
    ShadingContext sampling = {};
    float3 w = rock_weights(ctx.NORMAL);
    float h = 0.;
    for (int axis=0; axis<3; ++axis) {
        float2 uv = project_rock(ctx.POSITION,axis)/scan.width;
        RockChart chart = rock_chart(uv,float2(0.),float2(0.));
        h += w[axis]*(rock_geometry_height(scan.height,chart,axis,sampling,cutoff)-scan.height_center);
    }
    return ctx.NORMAL*(h*exposure*scan.depth*geometry_weight);
}

float rock_residual(RockScan scan, RockChart chart, int axis, ShadingContext ctx, float mesh_edge) {
    float h = rock_map(scan.height,chart,axis,ctx).r;
    if (mesh_edge > 0. && 2.*mesh_edge < scan.width) {
        // Small pixel footprints see full height minus the very same band
        // sent to vertices. Once mip filtering is coarser than the mesh band,
        // the residual should vanish, leaving the geometric relief.
        float filter_width = max(length(chart.dx),length(chart.dy));
        float cutoff = 2.*mesh_edge/scan.width;
        float residual = h-rock_geometry_height(scan.height,chart,axis,ctx,max(filter_width,cutoff));
        residual *= 1.-smoothstep(0.5*cutoff,cutoff,filter_width);
        h = lerp(h,residual,rock_geometry_weight(cutoff));
    }
    return h;
}

public struct RockSurface {
    public float3 albedo;
    public float roughness;
    public float3 gradient;
};

public RockSurface rock_scan_surface(ShadingContext ctx, RockScan scan, float3 p, float3 n,
                                     float3 dx, float3 dy, float mesh_edge) {
    RockSurface result = {};
    if (!(scan.width > 0.)) return result;
    float3 w = rock_weights(n);
    for (int axis=0; axis<3; ++axis) {
        if (w[axis] == 0.) continue;
        float2 uv = project_rock(p,axis)/scan.width;
        float2 du = project_rock(dx,axis)/scan.width;
        float2 dv = project_rock(dy,axis)/scan.width;
        RockChart chart = rock_chart(uv,du,dv);
        result.albedo += w[axis]*rock_map(scan.albedo,chart,axis,ctx).rgb;
        result.roughness += w[axis]*rock_map(scan.roughness,chart,axis,ctx).r;
        if (scan.depth <= 0. || max(length(du),length(dv)) >= 0.5) continue;

        // Offset the whole field for each derivative, including the weights.
        // The minimum step regularizes slopes below the scan's useful detail.
        float step = max(0.004,max(length(du),length(dv))*0.5);
        float2 x = float2(step,0.), y = float2(0.,step);
        float a = rock_residual(scan,rock_chart(uv+x,du,dv),axis,ctx,mesh_edge);
        float b = rock_residual(scan,rock_chart(uv-x,du,dv),axis,ctx,mesh_edge);
        float c = rock_residual(scan,rock_chart(uv+y,du,dv),axis,ctx,mesh_edge);
        float d = rock_residual(scan,rock_chart(uv-y,du,dv),axis,ctx,mesh_edge);
        float2 gradient = float2(a-b,c-d)*(scan.depth/(2.*step*scan.width));

        // The scan's tangent normal adds only the finest grain. Removing its
        // low pass prevents its large relief from being counted a second time.
        if (step < 0.02) {
            float2 detail = rock_map(scan.normal,chart,axis,ctx).xy
                          - rock_map(scan.normal,rock_low_band(chart,0.02),axis,ctx).xy;
            gradient -= detail*float2(1.,-1.)*(1.-smoothstep(0.008,0.02,step));
        }
        result.gradient += w[axis]*(1.-smoothstep(0.25,0.5,max(length(du),length(dv))))*lift_rock(gradient,axis);
    }
    return result;
}
