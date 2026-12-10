// Integrate the union of stationary cross sections on one MAC face. The
// slice is taken from the positive-axis side, matching sparse_cut_face's
// inclusive clipping plane. Positions are in units of the face dimensions.
bool face_candidate(uint m,float3 q,float3 cell,uint axis) {
    float3 radius=.5*cell;radius[axis]=0.;
    uint root=ranges_load(m).x;
    return moving_load(m)==0u && all(bounds_load(2u*root)<=q+radius) && all(bounds_load(2u*root+1u)>=q-radius);
}
#ifdef SMOKE_HAS_FIXED_CACHE
bool dynamic_face_candidate(float3 q,float3 cell,uint axis) {
    for(uint m=0;m<ranges_count;++m) {
        if(dynamic_load(m)!=0u && face_candidate(m,q,cell,axis)) return true;
    }
    return false;
}
#endif
struct Inputs { float3 origin; float3 cell; };
struct Slice { float2 a; float2 b; };
bool slice_edge(uint triangle,float3 q,float3 cell,uint axis,out Slice edge) {
    edge=(Slice)0;
    uint3 vertices=faces_load(triangle);
    float3 corners[3];
    for(uint k=0;k<3;++k) corners[k]=(pose_load(vertices[k])-q)/cell;
    uint u=(axis+1u)%3u,v=(axis+2u)%3u;
    bool cuts=false;
    for(uint k=0;k<3;++k) {
        float3 a=corners[k],b=corners[(k+1)%3];
        bool behind=a[axis]<=0.;
        if(behind==(b[axis]<=0.)) continue;
        // Canonical endpoint order makes shared triangle edges meet exactly.
        if(!behind) {float3 swap=a;a=b;b=swap;}
        float3 p=lerp(a,b,-a[axis]/(b[axis]-a[axis]));
        if(behind) edge.a=float2(p[u],p[v]); else edge.b=float2(p[u],p[v]);
        cuts=true;
    }
    return cuts && edge.a.x!=edge.b.x;
}
// The winding ray extends below the face along v. Skip subtrees disjoint
// from the slice plane, the u interval, or the ray's upper limit.
struct Cursor {uint node;uint stop;uint triangle;uint end;};
Cursor cursor(uint mesh) {
    uint2 range=ranges_load(mesh);
    Cursor c={range.x,range.y,0u,0u};
    return c;
}
bool next_edge(inout Cursor c,float3 q,float3 cell,uint axis,out uint id,out Slice e) {
    uint u=(axis+1u)%3u,v=(axis+2u)%3u;
    while(true) {
        while(c.triangle<c.end) {
            id=c.triangle++;
            if(slice_edge(id,q,cell,axis,e)) return true;
        }
        if(c.node>=c.stop) break;
        uint index=c.node;
        uint3 node=tree_load(index);
        float3 lo=bounds_load(2u*index),hi=bounds_load(2u*index+1u);
        bool keep=lo[axis]<=q[axis] && hi[axis]>=q[axis] && lo[u]<=q[u]+.5*cell[u]
            && hi[u]>=q[u]-.5*cell[u] && lo[v]<=q[v]+.5*cell[v];
        c.node=keep ? index+1u : node.z;
        if(keep && c.node==node.z) {c.triangle=node.x;c.end=node.x+node.y;}
    }
    e=(Slice)0;id=0u;return false;
}
float height(Slice edge,float x) {
    if(edge.b.x<edge.a.x) {float2 swap=edge.a;edge.a=edge.b;edge.b=swap;}
    return lerp(edge.a.y,edge.b.y,(x-edge.a.x)/(edge.b.x-edge.a.x));
}
// Each face owns bounded scratch. Report exhaustion through the solver's
// status word so a dense section cannot silently publish partial coverage.
static const uint edge_capacity=64;
static const uint event_capacity=128;
struct Section {
    Slice edges[edge_capacity];
    uint owners[edge_capacity];
    uint count;
};
struct Events {
    float x[event_capacity];
    uint count;
};
bool insert_event(inout Events events,float x) {
    if(x<=-.5 || x>=.5) return true;
    uint i=0;
    while(i<events.count && events.x[i]<x) ++i;
    if(i<events.count && events.x[i]==x) return true;
    if(events.count==event_capacity) return false;
    for(uint j=events.count;j>i;--j) events.x[j]=events.x[j-1];
    events.x[i]=x;
    ++events.count;
    return true;
}
float section_length(Section section,float x) {
    float heights[edge_capacity];
    uint indices[edge_capacity];
    int winding[edge_capacity];
    uint count=0;
    for(uint j=0;j<section.count;++j) {
        winding[j]=0;
        Slice e=section.edges[j];
        if(x<min(e.a.x,e.b.x) || x>=max(e.a.x,e.b.x)) continue;
        float y=clamp(height(e,x),-.5,.5);
        uint k=count;
        while(k>0 && heights[k-1]>y) {
            heights[k]=heights[k-1];indices[k]=indices[k-1];--k;
        }
        heights[k]=y;indices[k]=j;++count;
    }
    float length=0.,previous=-.5;
    int occupied=0;
    for(uint k=0;k<count;++k) {
        uint j=indices[k],owner=section.owners[j];
        float y=heights[k];
        if(occupied>0) length+=y-previous;
        occupied-=int(winding[owner]!=0);
        winding[owner]+=section.edges[j].b.x>section.edges[j].a.x ? 1 : -1;
        occupied+=int(winding[owner]!=0);
        previous=y;
    }
    return length+(occupied>0 ? .5-previous : 0.);
}
float dense_face() {
    status_atomic_or(0,4u);
    return 0.;
}
float joint_area(float3 q,float3 cell,uint axis) {
    Section section;
    section.count=0;
    Events events;
    events.count=0;
    for(uint m=0;m<ranges_count;++m) {
        if(!face_candidate(m,q,cell,axis)) continue;
        Cursor scan=cursor(m);
        uint id,owner=section.count;
        Slice e;
        while(next_edge(scan,q,cell,axis,id,e)) {
            float lo=min(e.a.x,e.b.x),hi=max(e.a.x,e.b.x);
            if(hi<=-.5 || lo>=.5 || min(e.a.y,e.b.y)>=.5) continue;
            if(section.count==edge_capacity) return dense_face();
            if(!insert_event(events,lo) || !insert_event(events,hi)) return dense_face();
            for(uint side=0;side<2;++side) {
                float bound=float(side)-.5;
                if(bound<=min(e.a.y,e.b.y) || bound>=max(e.a.y,e.b.y)) continue;
                if(!insert_event(events,lerp(e.a.x,e.b.x,(bound-e.a.y)/(e.b.y-e.a.y)))) return dense_face();
            }
            for(uint j=0;j<section.count;++j) {
                Slice f=section.edges[j];
                float left=max(-.5,max(lo,min(f.a.x,f.b.x)));
                float right=min(.5,min(hi,max(f.a.x,f.b.x)));
                if(left>=right) continue;
                float a=height(e,left)-height(f,left),b=height(e,right)-height(f,right);
                if(((a<0. && b>0.) || (a>0. && b<0.)) &&
                    !insert_event(events,lerp(left,right,a/(a-b)))) return dense_face();
            }
            section.edges[section.count]=e;
            section.owners[section.count++]=owner;
        }
    }
    float area=0.,left=-.5;
    for(uint j=0;j<=events.count;++j) {
        float right=j==events.count ? .5 : events.x[j];
        area+=(right-left)*section_length(section,.5*(left+right));
        left=right;
    }
    return saturate(area);
}
void compute(ComputeContext tick,Inputs i) {
#ifdef SMOKE_RESET_POSE
    if(any_jump_load(0)==0u) return;
#endif
    uint id=tick.id.x;
    uint3 p=sparse_cell_coord(keys_load(id>>9),id&511u,page_dims);
    float3 centre=i.origin+(float3(p)+.5)*i.cell;
    float3 area=covered_load(id);
    uint flags=solid_load(id);
#ifdef SMOKE_OPEN
    float3 high=covered_high_load(id);
    uint3 shape=shape_load(0);
#endif
    for(uint axis=0;axis<3;++axis) {
        float3 q=centre;q[axis]-=.5*i.cell[axis];
#ifdef SMOKE_HAS_FIXED_CACHE
        if(dynamic_face_candidate(q,i.cell,axis))
#endif
        {
            area[axis]=joint_area(q,i.cell,axis);
            if(area[axis]>=1.-1e-6) flags|=1u<<axis;
        }
#ifdef SMOKE_OPEN
        if(p[axis]+1u==shape[axis]) {
            q[axis]+=i.cell[axis];
#ifdef SMOKE_HAS_FIXED_CACHE
            if(dynamic_face_candidate(q,i.cell,axis))
#endif
            {
                high[axis]=joint_area(q,i.cell,axis);
                if(high[axis]>=1.-1e-6) flags|=16u<<axis;
            }
            wall_high_store(sparse_exterior_slot(p,shape,axis),0.);
        }
#endif
    }
    solid_store(id,flags);
    covered_store(id,area);
#ifdef SMOKE_OPEN
    covered_high_store(id,high);
#endif
}
