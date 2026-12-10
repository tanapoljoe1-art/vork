// Raster-only compact point vertex pulling. Ray readers use their hit buffers.
import frame;
import stream;
import curve_raster;
import point_disc;
#ifndef VORK_ATTRIBUTES
#define VORK_ATTRIBUTES 0
#endif
#ifndef VORK_POINT_WORDS_REGISTER
#define VORK_POINT_WORDS_REGISTER t29
#endif
[[vk::binding(11,0)]] StructuredBuffer<uint> point_words : register(VORK_POINT_WORDS_REGISTER);
uint point_header(uint object) {if(point_words[0]==0u) return 0u;return point_words[object+1u];}
float3 point_vec3(uint at) {return asfloat(uint3(point_words[at],point_words[at+1u],point_words[at+2u]));}
float4 point_vec4(uint at) {return float4(point_vec3(at),asfloat(point_words[at+3u]));}
CurveRasterVertex raster_strand(uint header,uint vertex,uint pose,out uint key,out uint strand) {
    let span=vertex/432u;
    let map=point_words[header+1u]+span*5u;
    let step=pose==1u || pose==2u ? 8u : 4u;
    let base=pose==3u ? point_words[header+5u] : (pose==0u ? point_words[header] : point_words[header+4u]);
    let first=base+step*point_words[map]+(pose==2u ? 4u : 0u);
    key=point_words[map+1u];strand=point_words[map+2u];
    let left=point_words[map+3u];
    let inv=asfloat(point_words[map+4u]);
    let a=point_vec4(first);
    let d=point_vec4(first+3u*step);
    var preceding=a.xyz;
    var following=d.xyz;
    // If a handle rounds onto its key, use the other end of its span.
    if(left>0u) {
        preceding=point_vec3(first-step);
        if(all(preceding==a.xyz)) preceding=point_vec3(first-3u*step);
    }
    if(float(left+1u)*inv<0.99999994) {
        following=point_vec3(first+4u*step);
        if(all(following==d.xyz)) following=point_vec3(first+6u*step);
    }
    return curve_raster_vertex(a,point_vec4(first+step),point_vec4(first+step*2u),d,
        preceding,following,left,inv,(vertex/3u)%144u,vertex%3u);
}
uint2 point_row_vertex(uint header, uint vertex, uint base, uint count, uint shape_vertices) {
    let indices = point_words[header + 5u];
    if (indices == 0u) return uint2(vertex / shape_vertices, vertex % shape_vertices);
    if (indices == 0xffffffffu) {
        let lod_base = base + 2u + count * 10u + shape_vertices * 5u;
        let tri = vertex / 3u;
        let corner = vertex % 3u;
        uint lod = 0u;
        uint tri_base = 0u;
        [ForceUnroll] for (uint l = 0u; l < 5u; l++) {
            let end = point_words[lod_base + l];
            if (tri >= end) { lod = l + 1u; tri_base = end; }
        }
        let tris = max(point_words[lod_base + 12u + lod], 1u);
        let local_tri = tri - tri_base;
        let row = point_words[lod_base + 32u + point_words[lod_base + 6u + lod] + local_tri / tris];
        let idx_start = point_words[lod_base + 18u + lod];
        let vtx_start = point_words[lod_base + 24u + lod];
        let shape_vertex = vtx_start + point_words[point_words[header + 4u] + idx_start + (local_tri % tris) * 3u + corner];
        return uint2(row, shape_vertex);
    }
    return uint2(vertex / indices, point_words[point_words[header + 4u] + vertex % indices]);
}
float3 point_position(float3 fallback,uint object,uint vertex_index) {
    let header=point_header(object);if(header==0u) return fallback;
    if((header>>31u)!=0u) {uint key,strand;return raster_strand(header&0x7fffffffu,vertex_index,0u,key,strand).position;}
    let base=point_words[header];let count=point_words[base];let shape_count=point_words[base+1u];
    let rv=point_row_vertex(header,vertex_index,base,count,shape_count);
    let row=rv.x;let shape=base+2u+count*10u+rv.y*5u;
    let pose=base+2u+row*10u;let a=point_words[header+1u]+row*point_words[header+3u];
    return point_vec3(pose)+point_shape_offset(point_vec3(a+4u),point_vec3(shape))*asfloat(point_words[pose+3u])*0.5;
}
VertexIn point_vertex(VertexIn v,uint object) {
    let header=point_header(object);if(header==0u) return v;
    if((header>>31u)!=0u) {
        let h=header&0x7fffffffu;
        uint key,strand;
        let p=raster_strand(h,v.vertex_index,0u,key,strand);
        let stride=point_words[h+3u];let off=point_words[h+2u]+key*stride;
        v.POSITION=p.position;v.rest=p.position;v.previous_p=p.position;v.next_p=p.position;
        if(point_words[h+4u]!=0u) {
            v.previous_p=raster_strand(h,v.vertex_index,1u,key,strand).position;
            v.next_p=raster_strand(h,v.vertex_index,2u,key,strand).position;
            v.rest=raster_strand(h,v.vertex_index,3u,key,strand).position;
        }
        v.NORMAL=p.normal;v.TANGENT=float4(p.tangent,2.);
        v.TEXCOORD_0=p.uv;v.TEXCOORD_1=float2(float(strand),0.);
        v.COLOR_0=lerp(point_vec4(off),point_vec4(off+stride),p.t);
#if VORK_ATTRIBUTES > 0
        v.attr0=stride==0u ? float4(0.) : lerp(point_vec4(off+4u),point_vec4(off+stride+4u),p.t);
#endif
#if VORK_ATTRIBUTES > 1
        v.attr1=stride==0u ? float4(0.) : lerp(point_vec4(off+8u),point_vec4(off+stride+8u),p.t);
#endif
#if VORK_ATTRIBUTES > 2
        v.attr2=stride==0u ? float4(0.) : lerp(point_vec4(off+12u),point_vec4(off+stride+12u),p.t);
#endif
#if VORK_ATTRIBUTES > 3
        v.attr3=stride==0u ? float4(0.) : lerp(point_vec4(off+16u),point_vec4(off+stride+16u),p.t);
#endif
#if VORK_ATTRIBUTES > 4
        v.attr4=stride==0u ? float4(0.) : lerp(point_vec4(off+20u),point_vec4(off+stride+20u),p.t);
#endif
#if VORK_ATTRIBUTES > 5
        v.attr5=stride==0u ? float4(0.) : lerp(point_vec4(off+24u),point_vec4(off+stride+24u),p.t);
#endif
#if VORK_ATTRIBUTES > 6
        v.attr6=stride==0u ? float4(0.) : lerp(point_vec4(off+28u),point_vec4(off+stride+28u),p.t);
#endif
#if VORK_ATTRIBUTES > 7
        v.attr7=stride==0u ? float4(0.) : lerp(point_vec4(off+32u),point_vec4(off+stride+32u),p.t);
#endif
#if VORK_ATTRIBUTES > 8
        for(uint i=0u;i<VORK_ATTRIBUTES-8u;i++) {
            let a=off+36u+i*4u;
            let value=stride==0u ? float4(0.) : lerp(point_vec4(a),point_vec4(a+stride),p.t);
#ifdef VORK_STAGE_SCALARS
            set_attribute_extra(v,i,value);
#else
            v.attr_extra[i]=value;
#endif
        }
#endif
        return v;
    }
    let base=point_words[header];let count=point_words[base];let shape_count=point_words[base+1u];
    let rv=point_row_vertex(header,v.vertex_index,base,count,shape_count);
    let row=rv.x;let shape=base+2u+count*10u+rv.y*5u;
    let pose=base+2u+row*10u;let a=point_words[header+1u]+row*point_words[header+3u];
    let history=point_words[header+2u]+row*20u;
    // Every pose of a row shares its authored orientation (a+4: zero for a sphere).
    let unit=point_vec3(shape);let row_normal=point_vec3(a+4u);
    let offset=point_shape_offset(row_normal,unit);
    v.NORMAL=point_shape_normal(row_normal,unit);v.TANGENT=float4(0.);
    v.POSITION=point_vec3(pose)+offset*asfloat(point_words[pose+3u])*0.5;
    v.previous_p=point_vec3(history)+offset*asfloat(point_words[history+3u])*0.5;
    v.next_p=point_vec3(history+10u)+offset*asfloat(point_words[history+13u])*0.5;
    v.rest=point_vec3(a)+offset*asfloat(point_words[a+3u])*0.5;
    v.TEXCOORD_0=asfloat(uint2(point_words[shape+3u],point_words[shape+4u]));v.TEXCOORD_1=float2(0.);
    v.COLOR_0=point_vec4(a+7u);
#if VORK_ATTRIBUTES > 0
    v.attr0=point_vec4(a+11u);
#endif
#if VORK_ATTRIBUTES > 1
    v.attr1=point_vec4(a+15u);
#endif
#if VORK_ATTRIBUTES > 2
    v.attr2=point_vec4(a+19u);
#endif
#if VORK_ATTRIBUTES > 3
    v.attr3=point_vec4(a+23u);
#endif
#if VORK_ATTRIBUTES > 4
    v.attr4=point_vec4(a+27u);
#endif
#if VORK_ATTRIBUTES > 5
    v.attr5=point_vec4(a+31u);
#endif
#if VORK_ATTRIBUTES > 6
    v.attr6=point_vec4(a+35u);
#endif
#if VORK_ATTRIBUTES > 7
    v.attr7=point_vec4(a+39u);
#endif
#if VORK_ATTRIBUTES > 8
#ifdef VORK_STAGE_SCALARS
    [unroll] for(uint i=0u;i<VORK_ATTRIBUTES-8u;i++) set_attribute_extra(v,i,point_vec4(a+43u+i*4u));
#else
    [unroll] for(uint i=0u;i<VORK_ATTRIBUTES-8u;i++) v.attr_extra[i]=point_vec4(a+43u+i*4u);
#endif
#endif
    return v;
}
