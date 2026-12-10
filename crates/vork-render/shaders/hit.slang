// Ray-hit surfaces: a hit triangle's corners, read in place from the raster
// vertex, attribute and index buffers (rt::hit_record), become the raster
// Varying and Coordinates, so hits shade through surface_at with the same
// material table and programs as raster fragments.
import vork_constants;
import frame;
import stream;
import material;
import surface;
import variant;

__exported import hit_geometry;
#ifndef VORK_ATTRIBUTES
#define VORK_ATTRIBUTES 0
#endif

// Transport the camera footprint to the incoming ray before intersecting the
// receiver. Projecting camera-plane axes directly along a sideways secondary
// ray can collapse the footprint to a line even at normal incidence.
public float3 camera_pixel_offset(float3 world, float4 clip, float2 pixel, uint axis, float3 direction, bool surface_gradient) {
    // An early return inlined into field_point triggers NVIDIA's Windows compiler bug.
    float3 result;
    // An image filter measures neighbouring screen points even when its
    // footprint is a line. Only a surface gradient needs independent axes.
    if(!surface_gradient) {
        var shifted=clip;shifted[axis]+=pixel[axis]*clip.w;
        let h=mul(shifted,frame.inverse_vp);
        result=h.xyz/h.w-world;
    } else {
        let right=float3(frame.view[0].x,frame.view[1].x,frame.view[2].x);
        let up=float3(frame.view[0].y,frame.view[1].y,frame.view[2].y);
        let forward=-float3(frame.view[0].z,frame.view[1].z,frame.view[2].z);
        let camera=frame.flags.x>.5 ? forward : finite_unit_normal(world-frame.eye.xyz,forward);
        let offset=axis==0u ? right*(pixel.x*clip.w/frame.projection.y) : up*(pixel.y*clip.w/frame.projection.x);
        // Two reflections rotate the camera ray into the incident ray. At an
        // exact reversal any perpendicular rotation axis is valid.
        let bisector=finite_unit_normal(camera+direction,cross(camera,up));
        result=reflect(reflect(offset,camera),bisector);
    }
    return result;
}
#if VORK_ATTRIBUTES > 0
// Image programs sample an authored socket at the centre and adjacent screen
// points, as raster ddx/ddy do. A uniform channel has the same value at both.
float4 socket_screen_difference(float4 a,float4 b,float4 c,float3 weights,float3 neighbour) {
    let center=a*weights.x+b*weights.y+c*weights.z;
    let adjacent=a*neighbour.x+b*neighbour.y+c*neighbour.z;
    return select((a==b)&(a==c),float4(0.),adjacent-center);
}
#endif
// The pixel footprint at a hit (pbrt-v4's camera approximation): the camera's
// pixel spread at the hit, carried along the arriving ray onto the triangle's
// plane. At camera-ray hits this is the raster derivative; secondary hits take
// the footprint a camera ray would have there. Barycentric differentials then
// difference every hit attribute, so programs and textures see one footprint.
#if (defined(VORK_SURFACE_SLANG_OUTLINE) && (defined(VORK_NO_IMPLICIT) || !defined(VORK_CAMERA_SPLIT))) || defined(VORK_PATH_SURFACE_SLANG_OUTLINE)
[noinline]
#endif
Coordinates hit_coordinates<let need_shadow_offset:bool=true, let load_attributes:bool=true>(HitTriangle t, float3 b, Varying v, float3 geometric, bool object_front, float3 direction, float2 pixel, bool surface_gradient) {
    Coordinates k={};k.incoming=-direction;
#ifdef VORK_HIT_ATTRIBUTE_TABLE
    attribute_buffer=t.attribute_buffer;
    attribute_count=t.attribute_count;
    attribute_corner=t.attribute_corner;
    attribute_weights=b;
    attribute_db=float4(0.);
    attribute_surface_gradient=surface_gradient;
#endif
    if(need_shadow_offset && abs(v.tangent_metadata.x)<2.) {k.shadow_offset=hit_shadow_offset(t,b,object_front);}
    if (all(pixel==float2(0.))) {return k;}
    let model=object_model(t.object);
    let w0=mul(float4(t.c[0].POSITION,1.),model).xyz;
    let e1=mul(float4(t.c[1].POSITION,1.),model).xyz-w0;let e2=mul(float4(t.c[2].POSITION,1.),model).xyz-w0;
    let n=cross(e1,e2);let area=dot(n,n);
    if (!(area>0.)) {return k;}
    let clip=mul(float4(v.world,1.),frame.vp);
    let facing=dot(direction,n);
    let along=direction/(abs(facing)>1e-4*sqrt(area) ? facing : 1e-4*sqrt(area));
    float3 dp[2];float2 db[2];
    for (uint axis=0u;axis<2u;axis++) {
        let offset=camera_pixel_offset(v.world,clip,pixel,axis,direction,surface_gradient);
        dp[axis]=offset-along*dot(offset,n);
        let b1=dot(cross(dp[axis],e2),n)/area;let b2=dot(cross(e1,dp[axis]),n)/area;
        db[axis]=float2(b1,b2);
    }
    // Positions and UVs are linear on the triangle; sockets (programs only) are
    // evaluated at the offset points like the raster quad's neighbours.
#ifdef VORK_HIT_ATTRIBUTE_TABLE
    attribute_db=float4(db[0],db[1]);
#endif
    if (load_attributes) {
        k.position_dx=dp[0];k.position_dy=dp[1];
        let uv1_used=abs(v.tangent_metadata.x)<2.;
        k.uv_dx=(t.c[1].TEXCOORD_0-t.c[0].TEXCOORD_0)*db[0].x+(t.c[2].TEXCOORD_0-t.c[0].TEXCOORD_0)*db[0].y;
        k.uv_dy=(t.c[1].TEXCOORD_0-t.c[0].TEXCOORD_0)*db[1].x+(t.c[2].TEXCOORD_0-t.c[0].TEXCOORD_0)*db[1].y;
        k.uv1_dx=uv1_used ? (t.c[1].TEXCOORD_1-t.c[0].TEXCOORD_1)*db[0].x+(t.c[2].TEXCOORD_1-t.c[0].TEXCOORD_1)*db[0].y : float2(0.);
        k.uv1_dy=uv1_used ? (t.c[1].TEXCOORD_1-t.c[0].TEXCOORD_1)*db[1].x+(t.c[2].TEXCOORD_1-t.c[0].TEXCOORD_1)*db[1].y : float2(0.);
        k.rest_dx=(t.c[1].rest-t.c[0].rest)*db[0].x+(t.c[2].rest-t.c[0].rest)*db[0].y;
        k.rest_dy=(t.c[1].rest-t.c[0].rest)*db[1].x+(t.c[2].rest-t.c[0].rest)*db[1].y;
#if VORK_ATTRIBUTES > 0
        [unroll] for(uint i=0u;i<VORK_ATTRIBUTES;i++) {
            let a=t.c[0].attributes[i];let c1=t.c[1].attributes[i];let c2=t.c[2].attributes[i];
            if(surface_gradient) {
                k.attribute_dx[i]=(c1-a)*db[0].x+(c2-a)*db[0].y;
                k.attribute_dy[i]=(c1-a)*db[1].x+(c2-a)*db[1].y;
            } else {
                k.attribute_dx[i]=socket_screen_difference(a,c1,c2,b,b+float3(-db[0].x-db[0].y,db[0]));
                k.attribute_dy[i]=socket_screen_difference(a,c1,c2,b,b+float3(-db[1].x-db[1].y,db[1]));
            }
        }
#endif
    }
    // A flat triangle has one shading normal at every sample.
    if(any(t.c[1].NORMAL!=t.c[0].NORMAL) || any(t.c[2].NORMAL!=t.c[0].NORMAL)) {
        let world_face=mul(t.face,t.normal_matrix);
        let side=select(object_front,1.,-1.);
        let bx=b+float3(-db[0].x-db[0].y,db[0]);
        let by=b+float3(-db[1].x-db[1].y,db[1]);
        let nx=winding_normal(mul(t.c[0].NORMAL*bx.x+t.c[1].NORMAL*bx.y+t.c[2].NORMAL*bx.z,t.normal_matrix),world_face);
        let ny=winding_normal(mul(t.c[0].NORMAL*by.x+t.c[1].NORMAL*by.y+t.c[2].NORMAL*by.z,t.normal_matrix),world_face);
        k.normal_dx=finite_unit_normal(nx,float3(0.,0.,1.))*side-geometric;
        k.normal_dy=finite_unit_normal(ny,float3(0.,0.,1.))*side-geometric;
    }
    return k;
}
public struct HitSurface { public Surface s; public Varying v; public Coordinates k; public float3 face; public bool entering; };
// The surface a ray arriving along `direction` sees at barycentrics `barycentrics`.
public HitSurface hit_surface<V:IVariant, P:IProgram, G:IHitGeometry>(G g,uint instance, uint primitive, uint object, float3x4 world_to_object, float2 barycentrics, float3 direction, float2 pixel) {
    return hit_surface<V,P,G>(g,instance,primitive,object,world_to_object,barycentrics,direction,pixel,Lobe(0u,0.));
}
// `lobe` selects a mixed surface's lobe (surface.slang Lobe).
public HitSurface hit_surface<V:IVariant, P:IProgram, G:IHitGeometry>(G g,uint instance, uint primitive, uint object, float3x4 world_to_object, float2 barycentrics, float3 direction, float2 pixel, Lobe lobe) {
    return triangle_surface<V,P>(hit_triangle<G>(g,instance,primitive,object,world_to_object),primitive,barycentrics,direction,pixel,lobe);
}
public Varying triangle_varying<let load_attributes:bool=true>(HitTriangle t,uint primitive,float2 barycentrics) {
    let b=finite_barycentrics(barycentrics);
    var v=hit_varying<load_attributes>(t,b);v.primitive=primitive+t.primitive_offset;
    return v;
}
// Shared retained point/footprint reconstruction, also used to prove that a
// transparent collection candidate cannot contribute at its shading sample.
#ifdef VORK_METAL
[ForceInline]
#endif
public HitSurface triangle_point<let need_shadow_offset:bool=true, let load_attributes:bool=true>(HitTriangle t, uint primitive, float2 barycentrics, float3 direction, float2 pixel, bool surface_gradient=false) {
    let b=finite_barycentrics(barycentrics);
    var h=(HitSurface)0;
    h.v=triangle_varying<load_attributes>(t,primitive,barycentrics);
    h.face=hit_face(t);
    h.entering=dot(h.face,direction)<0.;
    let geometric=surface_geometric(h.v,h.entering);
    h.k=hit_coordinates<need_shadow_offset,load_attributes>(t,b,h.v,geometric,h.entering,direction,pixel,surface_gradient);
#ifdef VORK_MESH_SURFACE_CALLS
    h.k.triangle_id=uint2(t.instance,primitive);
    h.k.bary_pixel=float4(b.yz,pixel);
    h.k.normal_matrix=t.normal_matrix;
#endif
    return h;
}
// The surface of an already loaded triangle `t` (primitive `primitive`) at `barycentrics`.
public HitSurface triangle_surface<V:IVariant, P:IProgram,let decode_table:bool=true>(HitTriangle t, uint primitive, float2 barycentrics, float3 direction, float2 pixel, Lobe lobe, float3 filter=float3(0.)) {
    var h=triangle_point(t,primitive,barycentrics,direction,pixel,P.gradient_material(t.object));
    h.k.material_filter=filter;
    h.s=surface_at<V,P,decode_table>(h.v,h.entering,-direction,h.k,lobe);
    if (!h.entering) {h.face=-h.face;}
    return h;
}
