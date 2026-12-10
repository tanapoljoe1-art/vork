float3 cloth_unit(float3 x) {float l=length(x);if(l>0&&isfinite(l))return x/l;float scale=max(abs(x.x),max(abs(x.y),abs(x.z)));if(scale==0)return float3(0,1,0);x/=scale;return x/length(x);}
float cloth_vec_length(float3 v) {
 float magnitude=length(v);
 // Below 2^-51 the squared norm is under 2^-102: still a normal float, but
 // within 2^24 of the subnormal boundary (2^-126), where a square keeps
 // fewer than a float's digits before it reaches zero. Normalise by the
 // largest component first.
 if((magnitude<4.4408921e-16||!isfinite(magnitude))&&any(v!=float3(0))) {
  float scale=max(abs(v.x),max(abs(v.y),abs(v.z)));
  magnitude=scale*length(v/scale);
 }
 return magnitude;
}
float3 cloth_closest(float3 p,float3 a,float3 b,float3 c,out float3 bary) {
 float3 ab=b-a,ac=c-a,ap=p-a;
 float ab2=dot(ab,ab),ac2=dot(ac,ac),bc2=dot(c-b,c-b),abac=dot(ab,ac);
 if(ab2*ac2-abac*abac<=1e-6*ab2*ac2) {
  // A collapsed triangle reduces to its longest edge, including a point.
  float3 start=a,edge=ab,first=float3(1,0,0),last=float3(0,1,0);float e2=ab2;
  if(ac2>e2){edge=ac;last=float3(0,0,1);e2=ac2;}
  if(bc2>e2){start=b;edge=c-b;first=float3(0,1,0);last=float3(0,0,1);e2=bc2;}
  float t=e2>0?saturate(dot(p-start,edge)/e2):0;bary=lerp(first,last,t);return start+t*edge;
 }
 float d1=dot(ab,ap),d2=dot(ac,ap);
 if(d1<=0&&d2<=0){bary=float3(1,0,0);return a;}
 float3 bp=p-b;float d3=dot(ab,bp),d4=dot(ac,bp);
 if(d3>=0&&d4<=d3){bary=float3(0,1,0);return b;}
 float vc=d1*d4-d3*d2;
 if(vc<=0&&d1>=0&&d3<=0){float v=d1/(d1-d3);bary=float3(1-v,v,0);return a+v*ab;}
 float3 cp=p-c;float d5=dot(ab,cp),d6=dot(ac,cp);
 if(d6>=0&&d5<=d6){bary=float3(0,0,1);return c;}
 float vb=d5*d2-d1*d6;
 if(vb<=0&&d2>=0&&d6<=0){float w=d2/(d2-d6);bary=float3(1-w,0,w);return a+w*ac;}
 float va=d3*d6-d5*d4;
 if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0){float w=(d4-d3)/((d4-d3)+(d5-d6));bary=float3(0,1-w,w);return b+w*(c-b);}
 float denom=va+vb+vc;
 if(abs(denom)<=1e-6*dot(ab,ab)*dot(ac,ac)){bary=float3(1,0,0);return a;}
 float v=vb/denom,w=vc/denom;bary=float3(1-v-w,v,w);return a+v*ab+w*ac;
}

// Normalize source coordinates before subtracting them. A Vulkan device
// may flush a subnormal operand even when the scaled result is normal.
float3 sim_scale_position(float3 p,float3 scale) {
    uint3 bits=asuint(p),magnitude=bits&0x7fffffffu;
    float3 mantissa=select((bits>>31)!=0,-float3(magnitude),float3(magnitude));
    int3 shift=int3(asuint(scale)>>23)-127;
    return select(magnitude<0x00800000u,ldexp(mantissa,shift-149),p*scale);
}

// Return the single linear root and leave the trajectories in the common
// scaled frame used for the signed tetrahedra at this crossing.
bool sim_fixed_plane_root(inout float3 p0,inout float3 p1,inout float3 a0,inout float3 b0,inout float3 c0,
                          inout float3 a,inout float3 b,inout float3 c,bool either,out float4 root) {
    // Use the same positive diagonal transform for every tetrahedron.
    // Negate each binary32 exponent about its bias of 127.
    const uint magnitude=0x7fffffffu;
    uint3 extent=max(asuint(p0)&magnitude,asuint(p1)&magnitude);
    extent=max(extent,max(asuint(a0)&magnitude,asuint(a)&magnitude));
    extent=max(extent,max(asuint(b0)&magnitude,asuint(b)&magnitude));
    extent=max(extent,max(asuint(c0)&magnitude,asuint(c)&magnitude));
    int3 exponent=int3(extent>>23);
    float3 scale=asfloat(uint3(clamp(254-exponent,1,253))<<23);
    p0=sim_scale_position(p0,scale); p1=sim_scale_position(p1,scale);
    a0=sim_scale_position(a0,scale); a=sim_scale_position(a,scale);
    b0=sim_scale_position(b0,scale); b=sim_scale_position(b,scale);
    c0=sim_scale_position(c0,scale); c=sim_scale_position(c,scale);
    float3 normal=cross(b0-a0,c0-a0),r=p0-a0;
    float start=dot(r,normal),rate=dot((p1-a)-r,normal);
    float side=rate<0?1.:-1.;
    root=0;
    if(rate==0 || side*start<0 || side*(start+rate)>0 || (side<0 && !either)) return false;
    float t=saturate(-start/rate);
    uint bits=asuint(abs(t));
    root=float4(t>0?asfloat(bits-1u):0,min(1.,asfloat(bits+1u)),side,t);
    return true;
}

// Bracket every moving-plane crossing root on [0,1] of a point moving linearly
// from p0 to p1 against a triangle moving linearly from (a0,b0,c0) to (a,b,c).
// The signed point-plane determinant is cubic for linear vertex trajectories.
// Its derivative partitions [0,1] into at most three monotone intervals. A
// crossing runs from the front (the winding normal's side) to the back or,
// with either, the other way too. Each crossing is stored in chronological
// order as float4(lo, hi, side, fixed_t), where [lo,hi] brackets the root to
// adjacent floats, side is +1 (front-to-back) or -1 (back-to-front), and
// fixed_t is the rounded linear root for a translating face (hi otherwise).
uint sim_plane_crossings(float3 p0,float3 p1,float3 a0,float3 b0,float3 c0,
                         float3 a,float3 b,float3 c,bool either,out float4 roots[3]) {
    roots[0]=0; roots[1]=0; roots[2]=0;
    float3 u=b0-a0,v=c0-a0,r=p0-a0;
    float3 du=(b-a)-u,dv=(c-a)-v,dr=(p1-a)-r;
    if(all(du==0) && all(dv==0))
        return sim_fixed_plane_root(p0,p1,a0,b0,c0,a,b,c,either,roots[0])?1u:0u;
    float3 n0=cross(u,v),n1=cross(du,v)+cross(u,dv),n2=cross(du,dv);
    float h0=dot(r,n0),h1=dot(dr,n0)+dot(r,n1);
    float h2=dot(dr,n1)+dot(r,n2),h3=dot(dr,n2);
    float cuts[4]={0,1,1,1};
    if(h3!=0) {
        // Scale the derivative before taking its discriminant.
        float scale=max(abs(3*h3),max(abs(2*h2),abs(h1)));
        float A=3*h3/scale,B=2*h2/scale,C=h1/scale;
        float disc=B*B-4*A*C;
        if(disc>0) {
            float q=-0.5*(B+(B>=0?sqrt(disc):-sqrt(disc)));
            cuts[1]=saturate(min(q/A,C/q));
            cuts[2]=saturate(max(q/A,C/q));
        }
    } else if(h2!=0) cuts[1]=saturate(-0.5*h1/h2);
    uint count=0;
    for(uint interval=0;interval<3;++interval) {
        float lo=cuts[interval],hi=cuts[interval+1];
        if(lo==hi) continue;
        float left=((h3*lo+h2)*lo+h1)*lo+h0;
        float right=((h3*hi+h2)*hi+h1)*hi+h0;
        if(left==right) continue;
        // s is the side the point leaves: the interval must run from s to -s.
        float s=left>right?1.:-1.;
        if(s*left<0 || s*right>0 || (s<0 && !either)) continue;
        // Retain the whole sign bracket, including when no further
        // representable time separates its endpoints.
        for(;;) {
            float t=lo+(hi-lo)*0.5;
            if(t==lo || t==hi) break;
            float h=dot(mad(t,dr,r),cross(mad(t,du,u),mad(t,dv,v)));
            if(s*h>0) lo=t; else hi=t;
        }
        roots[count++]=float4(lo,hi,s,hi);
    }
    return count;
}

// Error-free transform of the difference a-b into its rounded value and tail.
float3 sim_difference_tail(float3 a,float3 b,float3 difference) {
    bool3 keepA=abs(a)>=abs(b);
    precise float3 hi=select(keepA,a,-b),lo=select(keepA,-b,a);
    // Count hi-difference in ulps. Keeping the cancelled part in integer
    // arithmetic prevents shader backends from reassociating it to -lo.
    uint3 h=asuint(hi)&0x7fffffffu,d=asuint(difference)&0x7fffffffu;
    int3 eh=max(int3(h>>23),1),ed=max(int3(d>>23),1),e=min(eh,ed);
    uint3 mh=(h&0x7fffffu)|select(h>=0x800000u,0x800000u,0u);
    uint3 md=(d&0x7fffffu)|select(d>=0x800000u,0x800000u,0u);
    int3 units=int3(mh<<min(eh-e,1))-int3(md<<min(ed-e,1));
    float3 delta=ldexp(float3(select(hi<0,-units,units)),e-150);
    // A result more than one binade below hi is an exact subtraction.
    return select(eh-ed>1,float3(0),lo+delta);
}

// Low part of a binary32 product. Vulkan permits an unfused Fma, so
// recover it with Dekker's split on the power-of-two-scaled operands.
float3 sim_product_tail(float3 a,float3 b,float3 product) {
    precise float3 ah=asfloat((asuint(a)+0x800u)&~0xfffu),al=a-ah;
    precise float3 bh=asfloat((asuint(b)+0x800u)&~0xfffu),bl=b-bh;
    precise float3 tail=(((ah*bh-product)+al*bh)+ah*bl)+al*bl;
    return tail;
}

// Signed tetrahedron dot(cross(p0-start,p1-end),next-start), in a
// common scaled frame. For a translating edge, end is its new start.
float sim_swept_edge_volume(float3 p0,float3 p1,float3 start,float3 end,float3 next) {
    precise float3 q0=p0-start,q1=p1-end;
    // Keep the subtraction tails. A long sweep can otherwise erase
    // a face width, even when the final determinant is well scaled.
    precise float3 tail0=sim_difference_tail(p0,start,q0);
    precise float3 tail1=sim_difference_tail(p1,end,q1);
    precise float3 edge=next-start;
    precise float3 edgeTail=sim_difference_tail(next,start,edge);
    // Retain product residuals through the edge dot at slanted boundaries.
    precise float3 left=q0.yzx*q1.zxy,right=q0.zxy*q1.yzx;
    precise float3 moment=left-right;
    precise float3 residual=sim_difference_tail(left,right,moment);
    residual+=sim_product_tail(q0.yzx,q1.zxy,left)-sim_product_tail(q0.zxy,q1.yzx,right)
             +cross(tail0,q1)+cross(q0,tail1)+cross(tail0,tail1);
    precise float3 product=moment*edge;
    precise float xy=product.x+product.y,splitY=xy-product.x;
    precise float lost=(product.x-(xy-splitY))+(product.y-splitY);
    precise float3 low=sim_product_tail(moment,edge,product)+residual*edge+moment*edgeTail;
    precise float area=(xy+product.z)+(lost+dot(low,float3(1)));
    return area;
}

// Earliest time in [0,1] at which a point moving linearly from p0 to p1
// crosses a finite triangle moving linearly from (a0,b0,c0) to (a,b,c).
// Shares moving-plane root bracketing with sim_plane_crossings and applies the
// finite-face edge-area acceptance test. side is +1 when the point came from
// the front and -1 when it came from the back; normal is the unit winding
// normal at the crossing.
bool sim_face_crossing(float3 p0,float3 p1,float3 a0,float3 b0,float3 c0,
                       float3 a,float3 b,float3 c,bool either,out float time,out float3 weights,out float3 normal,out float side) {
    time=2; weights=0; normal=0; side=1;
    float4 roots[3];
    float3 u=b0-a0,v=c0-a0,r=p0-a0;
    float3 du=(b-a)-u,dv=(c-a)-v,dr=(p1-a)-r;
    bool fixedFace=all(du==0) && all(dv==0);
    if(fixedFace) {
        float4 root;
        if(!sim_fixed_plane_root(p0,p1,a0,b0,c0,a,b,c,either,root)) return false;
        float3 N=cross(u,v);
        float normalScale=max(abs(N.x),max(abs(N.y),abs(N.z)));
        if(normalScale==0 || !all(isfinite(N))) return false;
        float3 areas=-root.z*float3(sim_swept_edge_volume(p0,p1,b0,b,c0),
                                    sim_swept_edge_volume(p0,p1,c0,c,a0),
                                    sim_swept_edge_volume(p0,p1,a0,a,b0));
        if(any(areas<0)) return false;
        float largest=max(areas.x,max(areas.y,areas.z));
        if(!(largest>0)) return false;
        areas/=largest;
        weights=areas/(areas.x+areas.y+areas.z);
        normal=normalize(N/normalScale);
        time=root.y; side=root.z; return true;
    }
    uint count=sim_plane_crossings(p0,p1,a0,b0,c0,a,b,c,either,roots);
    for(uint idx=0;idx<count;++idx) {
        float lo=roots[idx].x,hi=roots[idx].y,s=roots[idx].z;
        float3 U=mad(hi,du,u),V=mad(hi,dv,v),R=mad(hi,dr,r),N=cross(U,V);
        uint axis=abs(N.x)>abs(N.y)?0:1;
        if(abs(N.z)>abs(N[axis])) axis=2;
        if(N[axis]==0 || !all(isfinite(N))) continue;
        // Bound the projected oriented edge area throughout [lo,hi].
        // If e and q vary by at most de and dq, cross(e,q) varies by
        // cross(de,q) + cross(e,dq) + cross(de,dq), with absolute products.
        uint x=(axis+1)%3,y=(axis+2)%3;
        float winding=sign(N[axis]);
        float3 eHi[3]={V-U,-V,U}, qHi[3]={R-U,R-V,R};
        float3 areas;
        bool separated=false;
        for(uint k=0;k<3;k++) {
            float3 E=eHi[k],Q=qHi[k];
            float end=winding*(E[x]*Q[y]-E[y]*Q[x]);
            areas[k]=end;
            if(end>=0) continue;
            float3 eRate=k==0?dv-du:(k==1?-dv:du);
            float3 qRate=k==0?dr-du:(k==1?dr-dv:dr);
            // Include rounding of endpoint differences, affine evaluation,
            // edge subtraction and products (at most eight binary32 ops
            // along a dependency chain). This also covers unfused multiply-add.
            const float gamma8=8.*5.96046448e-8/(1.-8.*5.96046448e-8);
            float3 uSize=abs(u)+hi*abs(du),vSize=abs(v)+hi*abs(dv);
            float3 rSize=abs(r)+hi*abs(dr);
            float3 eSize=k==0?uSize+vSize:(k==1?vSize:uSize);
            float3 qSize=rSize+(k==0?uSize:(k==1?vSize:float3(0)));
            float3 de=(hi-lo)*abs(eRate)+gamma8*eSize;
            float3 dq=(hi-lo)*abs(qRate)+gamma8*qSize;
            float bound=de[x]*(abs(Q[y])+dq[y])+de[y]*(abs(Q[x])+dq[x])
                       +abs(E[x])*dq[y]+abs(E[y])*dq[x];
            if(end < -bound){separated=true;break;}
        }
        if(separated) continue;
        // Recover one weight by the partition of unity. At extreme travel
        // endpoint areas can lose an entire face width to rounding.
        float twiceArea=abs(N[axis]);
        weights=max(float3(twiceArea-areas.y-areas.z,areas.y,areas.z),0.);
        weights/=weights.x+weights.y+weights.z;
        // Scale before squaring so a tiny plane still has a unit normal.
        time=hi; normal=normalize(N/twiceArea); side=s; return true;
    }
    return false;
}

// Strictly interior barycentrics certify the finite face even when reconstructing
// the closest point loses several ulps.
bool cloth_face_region(float3 bary,float3 projected,float3 closest,float thickness) {
    float epsilon=2.5e-5*thickness;
    return all(bary>0)||dot(projected-closest,projected-closest)<=epsilon*epsilon;
}

float3 cloth_surface_tangent(float3 normal,float3 tangent) {
    float length2=dot(tangent,tangent);
    tangent-=dot(tangent,normal)*normal;
    if(dot(tangent,tangent)<=1e-12*length2)
        tangent=cross(abs(normal.y)<.9?float3(0,1,0):float3(1,0,0),normal);
    return tangent;
}
