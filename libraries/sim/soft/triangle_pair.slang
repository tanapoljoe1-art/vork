struct TrianglePair {
    float3 shell[3], collider[3], previousShell[3], previousCollider[3];
    float3 outward;
    float gap;
    float3 normal;
    uint support;
    bool separatedAtStart;
    float prefixEnd,suffixStart;
    float endGap;
    float3 endNormal;
    uint endSupport;
};

// A direction that separates every vertex pair at both endpoints separates
// their entire linear trajectories. Prefer such a plane to changing the side
// of a thin collider. Among planes available at the start, maximize end gap.
void consider_axis(inout TrianglePair pair,float3 direction) {
    if(all(direction==0)) return;
    float3 axis=cloth_unit(direction);
    for(uint signIndex=0;signIndex<2;signIndex++,axis=-axis) {
        float gap=3.402823e38,previousGap=3.402823e38;
        uint support=0;
        for(uint i=0;i<3;i++) {
            for(uint j=0;j<3;j++) {
                previousGap=min(previousGap,dot(pair.previousShell[i]-pair.previousCollider[j],axis));
                float distance=dot(pair.shell[i]-pair.collider[j],axis);
                if(distance<gap) {gap=distance;support=j;}
            }
        }
        bool separated=previousGap>=0;
        // The winding selects the free side for an initially coincident face.
        if(previousGap==0 && dot(axis,pair.outward)<0) continue;
        // The minimum of the linearly interpolated vertex gaps is concave.
        // The chord between its endpoint minima certifies a clear interval.
        // Different axes may cover takeoff and landing in a near miss.
        if(previousGap>0 && gap>=0) pair.prefixEnd=1;
        else if(previousGap>0) pair.prefixEnd=max(pair.prefixEnd,previousGap/(previousGap-gap));
        if(gap>0 && previousGap>=0) pair.suffixStart=0;
        else if(gap>0) pair.suffixStart=min(pair.suffixStart,previousGap/(previousGap-gap));
        if(gap>pair.endGap) {
            pair.endGap=gap; pair.endNormal=axis; pair.endSupport=support;
        }
        if((separated && !pair.separatedAtStart) || (separated==pair.separatedAtStart && gap>pair.gap)) {
            pair.separatedAtStart=separated;
            pair.gap=gap;
            pair.normal=axis;
            pair.support=support;
        }
    }
}
bool clear_pair(TrianglePair pair,float separation) {
    return (pair.separatedAtStart && pair.gap>=separation) ||
           (pair.prefixEnd>pair.suffixStart && pair.endGap>=separation);
}
void triangle_axes(inout TrianglePair pair,float3 x[3],float3 a[3],float separation) {
    float3 face=cross(a[1]-a[0],a[2]-a[0]);
    float3 shellFace=cross(x[1]-x[0],x[2]-x[0]);
    consider_axis(pair,face);
    if(clear_pair(pair,separation)) return;
    consider_axis(pair,shellFace);
    for(uint i=0;i<3;i++) {
        if(clear_pair(pair,separation)) return;
        float3 edge=a[(i+1)%3]-a[i];
        // In-plane edge normals distinguish disjoint coplanar triangles.
        consider_axis(pair,cross(face,edge));
        consider_axis(pair,cross(shellFace,x[(i+1)%3]-x[i]));
        for(uint j=0;j<3;j++) consider_axis(pair,cross(edge,x[(j+1)%3]-x[j]));
    }
}
void separate_triangle(uint3 ids,float3 old[3],float3 cur[3],float3 prev[3],Inputs inputs) {
    TrianglePair pair;
    pair.gap=-3.402823e38; pair.normal=0; pair.support=0; pair.separatedAtStart=false;
    pair.endGap=pair.gap; pair.endNormal=0; pair.endSupport=0;
    pair.prefixEnd=0; pair.suffixStart=1;
    pair.outward=cross(prev[1]-prev[0],prev[2]-prev[0]);
    // Leaf chunks follow mesh index order. Cull each face against the latest
    // elastic iterate before testing the more expensive edge axes.
    float3 lo=3.402823e38,hi=-lo,colliderLo=lo,colliderHi=hi;
    float3 x[3];
    for(uint k=0;k<3;k++) {
        x[k]=p_load(ids[k]);
        lo=min(lo,min(old[k],x[k])); hi=max(hi,max(old[k],x[k]));
        colliderLo=min(colliderLo,min(prev[k],cur[k])); colliderHi=max(colliderHi,max(prev[k],cur[k]));
        pair.shell[k]=x[k]; pair.previousShell[k]=old[k];
        pair.collider[k]=cur[k]; pair.previousCollider[k]=prev[k];
    }
    if(any(lo-colliderHi>inputs.restOffset)||any(colliderLo-hi>inputs.restOffset)) return;
    triangle_axes(pair,x,cur,inputs.restOffset);
    if(!clear_pair(pair,inputs.restOffset)) triangle_axes(pair,old,prev,inputs.restOffset);
    if(pair.prefixEnd>pair.suffixStart) {
        pair.gap=pair.endGap; pair.normal=pair.endNormal; pair.support=pair.endSupport;
    }
    if(pair.gap>=inputs.restOffset || all(pair.normal==0)) return;
    float4 plane=float4(pair.normal,dot(cur[pair.support],pair.normal)+inputs.restOffset);
    for(uint k=0;k<3;k++) {
        uint id=ids[k];
        float3 split=split_shift_load(id),w,correction,positional;
        float3 q=cloth_closest(x[k],cur[0],cur[1],cur[2],w);
        float3 motion=q-(w.x*prev[0]+w.y*prev[1]+w.z*prev[2]);
        if(contact_displacements(plane,0,motion,x[k],old[k],split,inputs.staticFriction,
                                 inputs.dynamicFriction,correction,positional)) {
            p_store(id,x[k]+correction);
            split_shift_store(id,split+positional);
        }
    }
}
