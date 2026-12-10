#define SPARSE_BOUNDARY_BVH
#include "sim/sparse/collider_queries.slang"
#include "sim/sparse/cut_face.slang"
struct Inputs {float3 cell;float3 origin;};
// Oriented +x crossings use half-open projected triangle edges. A ray
// through a shared diagonal is owned by exactly one incident triangle.
int crossing(float3 p,float3 a,float3 b,float3 c) {
    a-=p; b-=p; c-=p;
    float det=sparse_edge(b.yz-a.yz,c.yz-a.yz);
    if(det==0.) return 0;
    float side=sign(det);
    float x=sparse_edge(b.yz,c.yz)*side, y=sparse_edge(c.yz,a.yz)*side, z=sparse_edge(a.yz,b.yz)*side;
    if(!sparse_accepts_edge(x,(c.yz-b.yz)*side) || !sparse_accepts_edge(y,(a.yz-c.yz)*side)
        || !sparse_accepts_edge(z,(b.yz-a.yz)*side)) return 0;
    return x*a.x+y*b.x+z*c.x>0. ? int(side) : 0;
}
#if !defined(SMOKE_RESET_POSE) && !defined(SMOKE_FIXED)
// Normal-column ray bracketing the MAC plane between the nearest lower and
// upper surface crossings. Linear interpolation between their material
// velocities reproduces affine motion throughout a solid.
struct WallRay {
    float lower,upper,lowerSpeed,upperSpeed;
    int winding;
};
WallRay empty_wall_ray() {
    WallRay r;
    r.lower=-3.402823e38;
    r.upper=3.402823e38;
    r.lowerSpeed=0.;
    r.upperSpeed=0.;
    r.winding=0;
    return r;
}
void hit_wall_ray(inout WallRay r,float2 offset,float2 x,float2 y,float2 z,
                  float det,float side,float3 axisDepth,float3 displacement) {
    float3 w=side*float3(sparse_edge(y-offset,z-offset),sparse_edge(z-offset,x-offset),
                         sparse_edge(x-offset,y-offset));
    if(!sparse_accepts_edge(w.x,(z-y)*side) || !sparse_accepts_edge(w.y,(x-z)*side)
       || !sparse_accepts_edge(w.z,(y-x)*side)) return;
    w/=abs(det);
    float depth=dot(w,axisDepth);
    if(depth<=0.) {
        r.winding+=int(side);
        if(depth>r.lower) {
            r.lower=depth;
            r.lowerSpeed=dot(w,displacement);
        }
    } else if(depth<r.upper) {
        r.upper=depth;
        r.upperSpeed=dot(w,displacement);
    }
}
bool wall_ray_inside(WallRay r,out float displacement) {
    if(r.winding!=0 && r.lower>-3.402823e38 && r.upper<3.402823e38) {
        displacement=lerp(r.lowerSpeed,r.upperSpeed,-r.lower/(r.upper-r.lower));
        return true;
    }
    displacement=0.;
    return false;
}
WallRay sample_wall_centroid(float3 q,float3 cell,uint axis,float2 offset,float t) {
    uint u=(axis+1u)%3u,v=(axis+2u)%3u;
    float2 target=float2(q[u],q[v])+offset;
    float2 eps=1e-6*float2(cell[u],cell[v]);
    WallRay r=empty_wall_ray();
    uint next=0u;
    while(next<nodes_count) {
        uint index=next;
        uint3 node=nodes_load(index);
        float3 lo=lower_load(index),hi=upper_load(index);
        bool keep=lo[u]<=target.x+eps.x && hi[u]>=target.x-eps.x
               && lo[v]<=target.y+eps.y && hi[v]>=target.y-eps.y;
        next=keep ? index+1u : node.z;
        if(!keep || next!=node.z) continue;
        for(uint j=node.x;j<node.x+node.y;++j) {
            uint3 tri=triangles_load(order_load(j));
            float3 a0=start_load(tri.x),b0=start_load(tri.y),c0=start_load(tri.z);
            float3 a=incoming_load(tri.x),b=incoming_load(tri.y),c=incoming_load(tri.z);
            float3 pa=lerp(a0,a,t)-q,pb=lerp(b0,b,t)-q,pc=lerp(c0,c,t)-q;
            float2 x=float2(pa[u],pa[v]),y=float2(pb[u],pb[v]),z=float2(pc[u],pc[v]);
            float det=sparse_edge(y-x,z-x);
            if(det==0.) continue;
            float3 axisDepth=float3(pa[axis],pb[axis],pc[axis]);
            float3 displacement=float3(a[axis]-a0[axis],b[axis]-b0[axis],c[axis]-c0[axis]);
            hit_wall_ray(r,offset,x,y,z,det,sign(det),axisDepth,displacement);
        }
    }
    return r;
}
bool sample_wall_gauss(float3 q,float3 cell,uint axis,float t,out float displacement) {
    uint u=(axis+1u)%3u,v=(axis+2u)%3u;
    float2 faceLo=float2(q[u]-.5*cell[u],q[v]-.5*cell[v]);
    float2 faceHi=float2(q[u]+.5*cell[u],q[v]+.5*cell[v]);
    WallRay rays[4];
    for(uint k=0u;k<4u;++k) rays[k]=empty_wall_ray();
    uint next=0u;
    while(next<nodes_count) {
        uint index=next;
        uint3 node=nodes_load(index);
        float3 lo=lower_load(index),hi=upper_load(index);
        bool keep=lo[u]<=faceHi.x && hi[u]>=faceLo.x
               && lo[v]<=faceHi.y && hi[v]>=faceLo.y;
        next=keep ? index+1u : node.z;
        if(!keep || next!=node.z) continue;
        for(uint j=node.x;j<node.x+node.y;++j) {
            uint3 tri=triangles_load(order_load(j));
            float3 a0=start_load(tri.x),b0=start_load(tri.y),c0=start_load(tri.z);
            float3 a=incoming_load(tri.x),b=incoming_load(tri.y),c=incoming_load(tri.z);
            float3 pa=lerp(a0,a,t)-q,pb=lerp(b0,b,t)-q,pc=lerp(c0,c,t)-q;
            float2 x=float2(pa[u],pa[v]),y=float2(pb[u],pb[v]),z=float2(pc[u],pc[v]);
            float det=sparse_edge(y-x,z-x);
            if(det==0.) continue;
            float side=sign(det);
            float3 axisDepth=float3(pa[axis],pb[axis],pc[axis]);
            float3 disp=float3(a[axis]-a0[axis],b[axis]-b0[axis],c[axis]-c0[axis]);
            for(uint point=0u;point<4u;++point) {
                float2 offset=.2886751346*float2(cell[u],cell[v])*
                    float2((point&1u)!=0u?1.:-1.,(point&2u)!=0u?1.:-1.);
                hit_wall_ray(rays[point],offset,x,y,z,det,side,axisDepth,disp);
            }
        }
    }
    float sum=0.;
    uint inside=0u;
    for(uint k=0u;k<4u;++k) {
        float s;
        if(wall_ray_inside(rays[k],s)) {
            sum+=s;
            ++inside;
        }
    }
    if(inside>0u) {
        displacement=sum/float(inside);
        return true;
    }
    displacement=0.;
    return false;
}
// Sample the prescribed wall speed at the swept patch's space-time centroid
// (exact for any affine velocity over a convex cross-section, including thin
// rotating or deforming slabs that cross between fixed quadrature instants).
// If the centroid lands in a non-convex hole or right on a thin boundary, fall
// back to Gauss points at the centroid time, Gauss times, then the nearest
// surface crossing along the centroid ray.
float wall_speed(float4 patch,float3 q,float3 cell,uint axis,float dt) {
    if(dt<=0. || patch.x==0.) return 0.;
    uint u=(axis+1u)%3u,v=(axis+2u)%3u;
    float2 offset=clamp(patch.yz/patch.x,-.5,.5)*float2(cell[u],cell[v]);
    float t=saturate(patch.w/patch.x);
    WallRay center=sample_wall_centroid(q,cell,axis,offset,t);
    float disp;
    if(wall_ray_inside(center,disp)) return disp/dt;
    if(sample_wall_gauss(q,cell,axis,t,disp)) return disp/dt;
    float s0,s1;
    bool h0=sample_wall_gauss(q,cell,axis,.2113248654,s0);
    bool h1=sample_wall_gauss(q,cell,axis,.7886751346,s1);
    if(h0 || h1) return (h0 && h1 ? .5*(s0+s1) : (h0 ? s0 : s1))/dt;
    bool hasLower=center.lower>-3.402823e38;
    bool hasUpper=center.upper<3.402823e38;
    if(hasLower && hasUpper)
        return (-center.lower<=center.upper ? center.lowerSpeed : center.upperSpeed)/dt;
    if(hasLower) return center.lowerSpeed/dt;
    if(hasUpper) return center.upperSpeed/dt;
    return 0.;
}
#endif
void compute(ComputeContext tick, Inputs i) {
#ifdef SMOKE_RESET_POSE
    if(any_jump_load(0)==0u) return;
#endif
    uint id=tick.id.x,key=keys_load(id>>9);
    if(mask_load(key)==0u) return;
    uint3 p=sparse_cell_coord(key,id&511u,page_dims);
    float3 centre=i.origin+(float3(p)+.5)*i.cell;
#ifdef SMOKE_JOINT
#ifdef SMOKE_RESET_POSE
    bool joint=true;
#else
    bool joint=motion_load(1)==0u;
#endif
#else
    bool joint=false;
#endif
    int winding=0;
    float4 patches[3]={0.,0.,0.};
#ifdef SMOKE_OPEN
    uint3 shape=shape_load(0);
    float4 patches_high[3]={0.,0.,0.};
#endif
    uint next=0u;
    uint2 range;
    while(sparse_next_boundary_leaf(next,centre,i.cell,range)) {
        for(uint j=range.x;j<range.x+range.y;++j) {
            uint3 tri=triangles_load(order_load(j));
            float3 a=incoming_load(tri.x),b=incoming_load(tri.y),c=incoming_load(tri.z);
            float3 a0=start_load(tri.x),b0=start_load(tri.y),c0=start_load(tri.z);
            winding+=crossing(centre,a,b,c);
            if(joint) continue;
            for(uint axis=0;axis<3;++axis) {
                float3 q=centre;q[axis]-=.5*i.cell[axis];
                patches[axis]+=sparse_swept_face(q,i.cell,axis,a0,b0,c0,a,b,c);
#ifdef SMOKE_OPEN
                if(p[axis]+1u==shape[axis]) {
                    q[axis]+=i.cell[axis];
                    patches_high[axis]+=sparse_swept_face(q,i.cell,axis,a0,b0,c0,a,b,c);
                }
#endif
            }
        }
    }
    uint flags=solid_load(id);
    if(winding!=0) flags|=8u;
    if(joint) {solid_store(id,flags);return;}
    float3 previous=covered_load(id);
    float3 area=abs(float3(patches[0].x,patches[1].x,patches[2].x));
    float3 occupied=min(area,1.-previous);
    float3 total=previous+occupied;
    float3 wall=wall_velocity_load(id);
    for(uint axis=0;axis<3;++axis) {
#if !defined(SMOKE_RESET_POSE) && !defined(SMOKE_FIXED)
        if(occupied[axis]>0.) {
            float3 q=centre;q[axis]-=.5*i.cell[axis];
            wall[axis]+=occupied[axis]*wall_speed(patches[axis],q,i.cell,axis,tick.dt);
        }
#endif
        if(total[axis]>=1.-1e-6) flags|=1u<<axis;
#ifdef SMOKE_OPEN
        if(p[axis]+1u==shape[axis]) {
            float3 outer=covered_high_load(id);
            float take=min(abs(patches_high[axis].x),1.-outer[axis]);
            uint slot=sparse_exterior_slot(p,shape,axis);
            float prior=outer[axis]>0. ? wall_high_load(slot) : 0.;
#if !defined(SMOKE_RESET_POSE) && !defined(SMOKE_FIXED)
            if(take>0.) {
                float3 q=centre;q[axis]+=.5*i.cell[axis];
                prior+=take*wall_speed(patches_high[axis],q,i.cell,axis,tick.dt);
            }
#endif
            outer[axis]+=take;
            if(outer[axis]>=1.-1e-6) flags|=16u<<axis;
            covered_high_store(id,outer);
            wall_high_store(slot,prior);
        }
#endif
    }
    covered_store(id,total);
    wall_velocity_store(id,wall);
    solid_store(id,flags);
}
