// Texture functions in scene-linear space. No lights, resources or kernel state.
// Independent implementations of the node definitions documented in Blender's
// manual; no Blender implementation source is incorporated.
// Integer mixing uses Bob Jenkins' public-domain lookup3 finalizer.
import vork_procedurals;
static const float TEX_PI = 3.14159265358979323846;
public float tex_random(int3 p) { return vork_tex_random(p); }
public enum NoiseType { FBM, Multifractal, Hybrid_Multifractal, Ridged_Multifractal, Hetero_Terrain };
public struct NoiseOptions {
    public float scale = 5.;
    public float detail = 2.;
    public float roughness = 0.5;
    public float lacunarity = 2.;
    public float distortion = 0.;
    public bool normalize = true;
    public NoiseType type = NoiseType.FBM;
    public int dimensions = 3;
    public float w = 0.;
    public float offset = 0.;
    public float gain = 1.;

    public __init() {}
}
float tex_noise(float3 vector, NoiseOptions options, float4 seed) {
    int dimensions=clamp(options.dimensions,1,4);
    float4 p=float4(vector,options.w)*options.scale;
    if(dimensions==1) p=float4(options.w*options.scale,0.,0.,0.);
    if(dimensions==2) p.zw=0.;
    if(dimensions==3) p.w=0.;
    // Channel offsets are independent of spatial scale, including scale zero.
    p+=seed;
    if(options.distortion!=0.) {
        float4 warped=p;
        for(int axis=0;axis<4;axis++) {
            if(axis>=dimensions) break;
            warped[axis]+=options.distortion*vork_tex_perlin_nd(p+float4(13.5+axis*19.1,7.2+axis*3.4,19.1+axis*11.2,5.7+axis*8.3),dimensions);
        }
        p=warped;
    }
    return vork_std_fractal(p,dimensions,options.detail,options.roughness,options.lacunarity,options.normalize,int(options.type),options.offset,options.gain);
}
// In 1D, W supplies the coordinate; in 4D it supplies the fourth coordinate.
// Detail counts layers beyond the base octave; fractional detail blends the last.
public float noise(float3 vector, NoiseOptions options = NoiseOptions()) {
    return tex_noise(vector, options, float4(0.));
}
public float3 noise_color(float3 vector, NoiseOptions options = NoiseOptions()) {
    const float4 seeds[3] = { float4(0.), float4(19.1,7.3,41.7,17.1), float4(73.2,11.8,29.6,53.7) };
    float3 out_c;
    [loop] for(int ch=0; ch<3; ch++) {
        out_c[ch] = tex_noise(vector, options, seeds[ch]);
    }
    return out_c;
}
public enum VoronoiFeature { F1, F2, Smooth_F1, Distance_To_Edge, N_Sphere_Radius };
public enum DistanceMetric { Euclidean, Manhattan, Chebychev, Minkowski };
public struct VoronoiResult { public float distance; public float3 color; public float3 position; public float w; public float radius; };
public struct VoronoiOptions {
    public float scale = 5.;
    public float randomness = 1.;
    public VoronoiFeature feature = VoronoiFeature.F1;
    public DistanceMetric metric = DistanceMetric.Euclidean;
    public float smoothness = 1.;
    public float exponent = 0.5;
    public int dimensions = 3;
    public float w = 0.;
    public float detail = 0.;
    public float roughness = 0.5;
    public float lacunarity = 2.;
    public bool normalize = false;

    public __init() {}
}
public VoronoiResult voronoi(float3 vector, VoronoiOptions options = VoronoiOptions()) {
    int dimensions=clamp(options.dimensions,1,4);float4 p=float4(vector,options.w)*options.scale;
    if(dimensions==1) p=float4(options.w*options.scale,0.,0.,0.);
    for(int lane=0;lane<4;lane++) {
        int axis=dimensions+lane;
        if(axis>=4) break;
        p[axis]=0.;
    }
    float detail=clamp(options.detail,0.,15.);
    float roughness=saturate(options.roughness);
    VoronoiResult result={};float amplitude=1.,weight=0.,frequency=1.;
    int whole=int(floor(detail));
    if(int(options.feature) == int(VoronoiFeature.N_Sphere_Radius)) whole=0;
    for(int octave=0;octave<17;octave++) {
        if(octave>whole+1) break;
        float blend=octave==whole+1?frac(detail):1.;
        if(int(options.feature) == int(VoronoiFeature.N_Sphere_Radius) && octave>0) break;
        if(blend==0.) break;
        VorkVoronoiRaw sample=vork_std_voronoi(p*frequency,options.scale*frequency,dimensions,saturate(options.randomness),int(options.feature),int(options.metric),clamp(options.smoothness*0.5,0.,0.5),options.exponent);
        float a=amplitude*blend;
        result.distance+=sample.distance*a;result.color+=sample.color*a;
        result.position+=sample.position*a;result.w+=sample.w*a;result.radius+=sample.radius*a;
        weight+=a;amplitude*=roughness;frequency*=options.lacunarity;
    }
    if(options.normalize && weight>0.) {
        // Normalize Euclidean distance to the diagonal of the jitter cell.
        float maximum=int(options.metric) == int(DistanceMetric.Manhattan)?float(dimensions):int(options.metric) == int(DistanceMetric.Chebychev)?1.:
            int(options.metric) == int(DistanceMetric.Minkowski)?pow(float(dimensions),1./max(options.exponent,0.000001)):sqrt(float(dimensions));
        result.distance/=weight*maximum;
    }
    // Color/position identify the average feature independently of normalization.
    if(weight>0.) {result.color/=weight;result.position/=weight;result.w/=weight;result.radius/=weight;}
    return result;
}
// White noise hashes IEEE coordinate bits: continuous input, no implicit cells.
// Signed zero is canonicalized so equal coordinates always hash equally.
public struct WhiteNoiseResult { public float value; public float3 color; };
public WhiteNoiseResult white_noise(float3 vector,int dimensions=3,float w=0.) {
    dimensions=clamp(dimensions,1,4);float4 p=float4(vector,w);
    if(dimensions==1) p=float4(w,0.,0.,0.);
    for(int lane=0;lane<4;lane++) {
        int axis=dimensions+lane;
        if(axis>=4) break;
        p[axis]=0.;
    }
    int4 bits;for(int axis=0;axis<4;axis++) bits[axis]=int(asuint(p[axis]==0.?0.:p[axis]));
    float4 random=vork_tex_random4(bits);WhiteNoiseResult result;result.value=random.x;result.color=random.xyz;return result;
}
public struct GaborResult { public float value; public float phase; public float intensity; };
public struct GaborOptions {
    public float scale = 5.;
    public float frequency = 2.;
    public float anisotropy = 1.;
    public int dimensions = 2;
    public float orientation = 0.7853981633974483;
    public float3 direction = float3(1.41421356237,1.41421356237,0.);

    public __init() {}
}
public GaborResult gabor(float3 vector, GaborOptions options = GaborOptions()) {
    int dimensions=options.dimensions==2?2:3;float3 p=vector*options.scale;
    if(dimensions==2) p.z=0.;
    int3 cell=int3(floor(p));float3 local=frac(p);float2 sum=0.;
    float3 axis=dimensions==2?float3(cos(options.orientation),sin(options.orientation),0.):options.direction;
    axis=dot(axis,axis)>0.?normalize(axis):float3(1.,0.,0.);
    // Compact Gaussian-windowed sparse convolution, independent impulse process.
    int ez=dimensions==3?1:0;
    for(int index=0;index<3;index++) {
        if(index>2*ez) break;
        int z=index-ez;
        for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++) {
            int3 offset=int3(x,y,z);
            for(int impulse=0;impulse<8;impulse++) {
                int3 key=cell+offset+int3(impulse*101,impulse*47,impulse*19);
                float3 random=vork_tex_random3(key),delta=float3(offset)+random-local;
                if(dimensions==2) delta.z=0.;
                float r2=dot(delta,delta);if(r2>=1.) continue;
                float3 random_axis=vork_tex_random3(key+int3(73,29,11))*2.-1.;
                if(dimensions==2) {float angle=random_axis.x*TEX_PI;random_axis=float3(cos(angle),sin(angle),0.);}
                float3 dir=lerp(random_axis,axis,saturate(options.anisotropy));
                dir=dot(dir,dir)>0.?normalize(dir):axis;
                float phase=2.*TEX_PI*(max(options.frequency,0.)*dot(dir,delta)+tex_random(key+int3(17,59,83)));
                float envelope=exp(-TEX_PI*3.*r2)-exp(-TEX_PI*3.);
                sum+=envelope*float2(cos(phase),sin(phase));
            }
        }
    }
    GaborResult result;
    // Display value is a centered, inverted sine of the complex phase.
    // L2 energy of exp(-3*pi*r^2), with eight impulses per cell.
    float kernel_energy=pow(1./6.,float(dimensions)*0.5);
    float normalization=0.25*rsqrt(8.*kernel_energy);
    result.intensity=saturate(length(sum)*normalization);result.phase=frac(atan2(sum.y,sum.x)/(2.*TEX_PI));
    result.value=0.5-0.5*sin(2.*TEX_PI*result.phase)*result.intensity;return result;
}

// Blender Wave, Brick and Magic textures in scene-linear space. Independent
// implementations of the node definitions documented in Blender's manual; no
// Blender implementation source is incorporated.
static const float BLENDER_TEX_PI = 3.14159265358979323846;
public enum WaveType { Bands, Rings };
public enum WaveDirection { X, Y, Z, Diagonal };
public enum WaveProfile { Sin, Saw, Tri };
public struct WaveOptions {
    public float scale = 5.;
    public float distortion = 0.;
    public float detail = 2.;
    public float detail_scale = 1.;
    public float detail_roughness = 0.5;
    public float phase_offset = 0.;
    public WaveType type = WaveType.Bands;
    public WaveDirection direction = WaveDirection.X;
    public WaveProfile profile = WaveProfile.Sin;

    public __init() {}
}
public float wave(float3 vector, WaveOptions options = WaveOptions()) {
    float3 p=vector*options.scale; float n;
    if(int(options.type) == int(WaveType.Bands)) n=(int(options.direction) == int(WaveDirection.X)?p.x:int(options.direction) == int(WaveDirection.Y)?p.y:int(options.direction) == int(WaveDirection.Z)?p.z:p.x+p.y+p.z)*20.;
    else n=length(int(options.direction) == int(WaveDirection.X)?p.yz:int(options.direction) == int(WaveDirection.Y)?p.xz:p.xy)*20.;
    if(int(options.type) == int(WaveType.Rings) && int(options.direction) == int(WaveDirection.Diagonal)) n=length(p)*20.;
    n+=options.phase_offset;
    if(options.distortion!=0.) {
        NoiseOptions warp = NoiseOptions();
        warp.scale = 1.;
        warp.detail = options.detail;
        warp.roughness = options.detail_roughness;
        n+=options.distortion*(noise(p*options.detail_scale, warp)*2.-1.);
    }
    if(int(options.profile) == int(WaveProfile.Saw)) return frac(n/(2.*BLENDER_TEX_PI));
    if(int(options.profile) == int(WaveProfile.Tri)) return abs(frac(n/(2.*BLENDER_TEX_PI)+0.5)*2.-1.);
    return 0.5+0.5*sin(n-BLENDER_TEX_PI*0.5);
}
public struct BrickResult { public float3 color; public float factor; };
public struct BrickOptions {
    public float3 color1 = float3(0.8);
    public float3 color2 = float3(0.2);
    public float3 mortar = float3(0.);
    public float scale = 5.;
    public float mortar_size = 0.02;
    public float mortar_smooth = 0.;
    public float bias = 0.;
    public float brick_width = 0.5;
    public float row_height = 0.25;
    public float offset = 0.5;
    public int offset_frequency = 2;
    public float squash = 1.;
    public int squash_frequency = 2;

    public __init() {}
}
public BrickResult brick(float3 vector, BrickOptions options = BrickOptions()) {
    float2 p=vector.xy*options.scale; float height=max(options.row_height,0.000001);int row=int(floor(p.y/height));
    float width=max(options.brick_width,0.000001);
    if(options.squash_frequency>0 && row%options.squash_frequency==0) width*=max(options.squash,0.000001);
    if(options.offset_frequency>0 && row%options.offset_frequency==0) p.x+=width*options.offset;
    int column=int(floor(p.x/width));float2 local=float2(p.x-float(column)*width,p.y-float(row)*height);
    float dist=min(min(local.x,width-local.x),min(local.y,height-local.y));
    float factor=dist<options.mortar_size?1.:0.;
    if(options.mortar_smooth>0. && options.mortar_size>0.) factor=1.-smoothstep(options.mortar_size*(1.-options.mortar_smooth),options.mortar_size,dist);
    BrickResult result;result.factor=factor;
    result.color=lerp(lerp(options.color1,options.color2,saturate(tex_random(int3(column,row,0))+options.bias)),options.mortar,factor);return result;
}
public struct MagicResult { public float3 color; public float factor; };
public struct MagicOptions {
    public float scale = 5.;
    public float distortion = 1.;
    public int depth = 2;

    public __init() {}
}
public MagicResult magic(float3 vector, MagicOptions options = MagicOptions()) {
    // Coupled trigonometric iteration; each pass feeds the next channel.
    float3 p=vector*options.scale*5.;
    float3 v=float3(sin(p.x+p.y+p.z),cos(-p.x+p.y-p.z),-cos(-p.x-p.y+p.z));
    for(int i=0;i<10;i++) {
        if(i>=options.depth) break;
        int axis=i%3;
        v[axis]=sin((v[(axis+1)%3]+v[(axis+2)%3])*options.distortion);
    }
    MagicResult result;result.color=0.5-0.5*v;result.factor=(result.color.x+result.color.y+result.color.z)/3.;return result;
}
