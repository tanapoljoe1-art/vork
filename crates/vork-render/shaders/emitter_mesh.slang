// Source-domain radiance over the shared geometric proposal.
import hit;
import material;
import vork_constants;
import stream;
import variant;
import bsdf;
__exported import emitter_mesh_proposal;
import surface;

// The surface closure is the sole physical emission definition. Light samples
// carry zero differentials; hits retain their footprint. Lit is never queried.
float3 emitter_mesh_lobe<V:IVariant>(Surface lobe, float3 view) {
    return surface_emission(lobe.closure,layers<V,false>(lobe.closure,view))*lobe.weight;
}

// The picked lobe's share: the whole emission of a single-lobe surface. It
// evaluates no material, so a caller that already holds the closure adds none.
float3 emitter_mesh_first_lobe<V:IVariant>(HitSurface source) {
    let first=source.s;
    if(first.discarded || first.is_hair) {return float3(0.);}
    return emitter_mesh_lobe<V>(first,first.view);
}
float3 emitter_mesh_sum<V:IVariant,P:IProgram,let decode_table:bool=true>(HitSurface source) {
    let first=source.s;
    if(first.discarded || first.is_hair) {return float3(0.);}
    var radiance=emitter_mesh_lobe<V>(first,first.view);
    for(uint i=1u;i<first.lobes;i++) {
        let s=surface_at<V,P,decode_table>(source.v,source.entering,first.view,source.k,Lobe(i,0.));
        radiance+=emitter_mesh_lobe<V>(s,first.view);
    }
    return radiance;
}

float3 emitter_mesh_radiance<V:IVariant,P:IProgram,let decode_table:bool=true>(HitSurface source) {
#if defined(VORK_MESH_SURFACE_CALLS) && !defined(VORK_PROGRAM_TRACE)
    // The callable installer already omits the emission slot for a dark
    // program. glTF unlit records can still turn its base colour into light.
    let record=material_records[material_record(source.v.object)];
    if(record.tag.x!=0u && (record.tag.z&REG_FLAG_GLTF_UNLIT)==0u) {
        if(material_words[record.tag.w-1u]==0xffffffffu) return float3(0.);
    }
#endif
    if(P.lobes && (material_records[material_record(source.v.object)].tag.z
        &(REG_FLAG_NO_PROGRAM_EMISSION|REG_FLAG_GLTF_UNLIT))==REG_FLAG_NO_PROGRAM_EMISSION) {return float3(0.);}
    if(P.lobes || (P.lit && P.lit_material(source.v))) {
        source.s=surface_at<V,P,decode_table>(source.v,source.entering,source.s.view,source.k,Lobe(0u,0.));
    }
    return emitter_mesh_sum<V,P,decode_table>(source);
}

float3 emitter_mesh_first_radiance<V:IVariant,P:IProgram>(HitSurface source) {
#ifdef VORK_PROGRAM_TRACE
    // Authored traces charge the global ray budget on each material evaluation.
    return emitter_mesh_radiance<V,P>(source);
#else
    return emitter_mesh_sum<V,P>(source);
#endif
}
