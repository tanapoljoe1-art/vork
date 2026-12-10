//! OpenPBR types and composition follow the single checked-in parameter table.
use super::*;
use vork_scene::v2::{OPENPBR, OpenPbrKind};

pub fn openpbr_fields() -> Vec<Field> {
    OPENPBR
        .iter()
        .filter(|p| p.closure)
        .map(|p| {
            let (ty, default, frame) = match p.kind {
                OpenPbrKind::Float => (Type::Float, Some(format!("{:?}", p.default[0])), false),
                OpenPbrKind::Bool => (Type::Bool, Some((p.default[0] != 0.).to_string()), false),
                OpenPbrKind::Color3 => (
                    Type::Vector(3),
                    Some(format!(
                        "float3({})",
                        p.default
                            .iter()
                            .map(|v| format!("{v:?}"))
                            .collect::<Vec<_>>()
                            .join(",")
                    )),
                    false,
                ),
                OpenPbrKind::Vector3 => (Type::Vector(3), None, true),
            };
            Field {
                frame,
                ..Field::new(p.name, ty, default.as_deref())
            }
        })
        .collect()
}

/// Exact IEEE-754 bit patterns of each packed `float4` row in `openpbr_fields()`
/// when every field holds its OpenPBR default (and frame vectors are zero).
pub fn openpbr_default_vec4s() -> Vec<[u32; 4]> {
    let mut flat: Vec<u32> = Vec::new();
    for p in OPENPBR.iter().filter(|p| p.closure) {
        match p.kind {
            OpenPbrKind::Float => flat.push(p.default[0].to_bits()),
            OpenPbrKind::Bool => flat.push(if p.default[0] != 0. { 1.0f32 } else { 0.0f32 }.to_bits()),
            OpenPbrKind::Color3 => flat.extend(p.default.iter().map(|v| v.to_bits())),
            OpenPbrKind::Vector3 => flat.extend([0u32; 3]),
        }
    }
    let count = flat.len().div_ceil(4);
    let mut rows = vec![[0u32; 4]; count];
    for (i, bits) in flat.into_iter().enumerate() {
        rows[i / 4][i % 4] = bits;
    }
    rows
}

/// Slang statements resetting dead zero-weight lobe parameters in `bank` (`float4[K]`)
/// back to their exact OpenPBR default bit patterns so sparse surface transfer skips
/// writing and reading inactive lobe rows.
pub fn openpbr_canonicalize_dead_lobes_slang(bank: &str) -> String {
    let mut ranges: std::collections::HashMap<&str, (usize, usize)> = std::collections::HashMap::new();
    let mut defaults: Vec<u32> = Vec::new();
    for p in OPENPBR.iter().filter(|p| p.closure) {
        let start = defaults.len();
        match p.kind {
            OpenPbrKind::Float => defaults.push(p.default[0].to_bits()),
            OpenPbrKind::Bool => defaults.push(if p.default[0] != 0. { 1.0f32 } else { 0.0f32 }.to_bits()),
            OpenPbrKind::Color3 => defaults.extend(p.default.iter().map(|v| v.to_bits())),
            OpenPbrKind::Vector3 => defaults.extend([0u32; 3]),
        }
        ranges.insert(p.name, (start, defaults.len()));
    }
    let groups: &[(&str, &[&str])] = &[
        ("transmission_weight", &["transmission_color", "transmission_depth", "transmission_dispersion_scale", "transmission_dispersion_abbe_number"]),
        ("subsurface_weight", &["subsurface_color", "subsurface_radius", "subsurface_radius_scale", "subsurface_scatter_anisotropy"]),
        ("coat_weight", &["coat_color", "coat_roughness", "coat_roughness_anisotropy", "coat_ior", "coat_darkening", "geometry_coat_normal", "geometry_coat_tangent"]),
        ("fuzz_weight", &["fuzz_color", "fuzz_roughness"]),
        ("emission_luminance", &["emission_color"]),
        ("thin_film_weight", &["thin_film_thickness", "thin_film_ior"]),
    ];
    let mut s = String::new();
    for &(gate, dependents) in groups {
        let Some(&(g, _)) = ranges.get(gate) else { continue };
        writeln!(s, "    if ({bank}[{}][{}] <= 0.) {{", g / 4, g % 4).unwrap();
        writeln!(s, "        {bank}[{}][{}] = asfloat({:#010x}u);", g / 4, g % 4, defaults[g]).unwrap();
        for &name in dependents {
            let Some(&(start, end)) = ranges.get(name) else { continue };
            for i in start..end {
                writeln!(s, "        {bank}[{}][{}] = asfloat({:#010x}u);", i / 4, i % 4, defaults[i]).unwrap();
            }
        }
        s.push_str("    }\n");
    }
    s
}

/// The Slang `Closure`: every OpenPBR field on every build. Fields absent from `closure` (hair and test ABIs) never
/// cross into the kernel.
pub(super) fn declared_closure(closure: &[Field]) -> Vec<Field> {
    openpbr_fields()
        .into_iter()
        .map(|p| closure.iter().find(|f| f.name == p.name).cloned().unwrap_or(p))
        .collect()
}

pub(crate) fn module(closure: &[Field]) -> String {
    let fields = openpbr_fields();
    let mut s = String::from("// OpenPBR inputs.\npublic struct OpenPbr {\n");
    for f in &fields {
        writeln!(
            s,
            "public {} = {};",
            f.slang(),
            f.default.as_deref().unwrap_or("0")
        )
        .unwrap();
    }
    s.push_str("};\npublic OpenPbr openpbr(Closure c) { OpenPbr p = {};\n");
    for f in closure
        .iter()
        .filter(|f| fields.iter().any(|p| p.name == f.name))
    {
        writeln!(s, "p.{0}=c.{0};", f.name).unwrap();
    }
    s.push_str(
        "return p; }\npublic Closure mix_closure(Closure a, Closure b, float w) { Closure c = {};\n",
    );
    // Shared values are kept exactly, one scalar at a time (see effects.rs, Mix).
    for (_, f, at) in super::slots(closure) {
        let x = format!("{}{at}", f.name);
        let value = if matches!(f.ty, Type::Bool | Type::Int | Type::Uint) {
            format!("w < 0.5 ? a.{x} : b.{x}")
        } else {
            format!("a.{x} == b.{x} ? a.{x} : lerp(a.{x}, b.{x}, w)")
        };
        writeln!(s, "c.{x}={value};").unwrap();
    }
    s.push_str("return c; }\n");
    if [
        "base_weight",
        "specular_weight",
        "emission_color",
        "emission_luminance",
    ]
    .iter()
    .all(|name| closure.iter().any(|f| f.name == *name))
    {
        s.push_str("public Closure unlit(float3 color) { Closure c = {};\n");
        for name in [
            "base_weight",
            "specular_weight",
            "coat_weight",
            "fuzz_weight",
            "transmission_weight",
            "subsurface_weight",
        ] {
            if closure.iter().any(|f| f.name == name) {
                writeln!(s, "c.{name}=0;").unwrap();
            }
        }
        s.push_str("c.emission_color=color; c.emission_luminance=1; return c; }\n");
        if closure.iter().any(|f| f.name == "geometry_opacity") {
            s.push_str("public Closure unlit(float3 color, float alpha) { Closure c=unlit(color); c.geometry_opacity=alpha; return c; }\n");
        }
    }
    s.push_str(&blend_module(closure));
    s
}

/// A predicate rather than squared weights: tiny nonzero weights must not
/// disappear through underflow, nor signed weights through cancellation.
pub(super) fn scattering_effect(closure: &[Field]) -> String {
    let weights=["base_weight","specular_weight","coat_weight","fuzz_weight","transmission_weight","subsurface_weight"];
    let terms=weights.into_iter().filter(|name|closure.iter().any(|f|f.name==*name))
        .map(|name|format!("c.{name}!=0.")).collect::<Vec<_>>();
    if terms.is_empty() {"0.".into()} else {format!("({}) ? 1. : 0.",terms.join(" || "))}
}

pub(super) fn emission_effect(closure: &[Field]) -> String {
    if ["emission_color", "emission_luminance"].iter().all(|name| closure.iter().any(|f| f.name == *name)) {
        format!("(c.emission_color.x*c.emission_color.x+c.emission_color.y*c.emission_color.y+c.emission_color.z*c.emission_color.z)*c.emission_luminance*c.emission_luminance{}",
            if closure.iter().any(|f|f.name=="geometry_opacity") {"*c.geometry_opacity*c.geometry_opacity"} else {""})
    } else { "0.".into() }
}

/// Solid-interior effect, separate from the thin sheet scattering response.
pub(super) fn spatial_subsurface(closure: &[Field]) -> String {
    if !closure.iter().any(|f| f.name == "subsurface_weight") { return "0.".into(); }
    if closure.iter().any(|f| f.name == "geometry_thin_walled") {
        "c.geometry_thin_walled ? 0. : c.subsurface_weight*c.subsurface_weight".into()
    } else { "c.subsurface_weight*c.subsurface_weight".into() }
}

/// `Blend` sums independently shaded closures, rather than interpolating them.
fn blend_module(closure: &[Field]) -> String {
    blend_module_with_capacity(closure, BLEND_LOBES, false)
}

fn blend_module_with_capacity(closure: &[Field], capacity: u32, layer_effects: bool) -> String {
    let square = |field: &str, value: &str| if closure.iter().any(|f| f.name == field) { format!("({value})*({value})") } else { "0.".into() };
    let dispersion=if ["transmission_weight","transmission_dispersion_scale"].into_iter().all(|name|closure.iter().any(|f|f.name==name)) {
        square("transmission_dispersion_scale","c.transmission_weight*c.transmission_dispersion_scale")
    } else {"0.".into()};
    let opacity = if closure.iter().any(|f| f.name == "geometry_opacity") {
        "s.lobes[i].geometry_opacity"
    } else {
        "1."
    };
    let set_opacity = if closure.iter().any(|f| f.name == "geometry_opacity") {
        "c.geometry_opacity=opacity;"
    } else {
        ""
    };
    // The WGSL/effect representation stores full lobes. Native replay captures
    // the Closure directly, avoiding a second nominal type and field adapters.
    let copy = |from: &str, to: &str| closure.iter().map(|f| format!("{to}.{0}={from}.{0}; ", f.name)).collect::<String>();
    let (to_lobe, to_closure) = (copy("c", "l"), copy("l", "c"));
    let lobe_fields = closure.iter().map(|f| format!("{}; ", f.slang())).collect::<String>();
    let lobe_storage=format!("struct BlendLobe {{ {lobe_fields}}};\nBlendLobe blend_pack(__constref Closure c) {{ BlendLobe l; {to_lobe}return l; }}\nClosure blend_closure(__constref BlendLobe l) {{ Closure c={{}}; {to_closure}return c; }}\nBlendLobe blend_lobe(__constref Closure c) {{ return blend_pack(c); }}\n");
    let (lobe_return,selected,tail)=("Closure","var c=blend_closure(s.lobes[pick]);","Closure d={}; s.lobes[i]=blend_lobe(d);");
    // The opaque probe calls prevent Slang from cancelling dependencies between
    // different closure components or complementary mixture weights.
    let wavelength=slots(closure).into_iter().map(|(_,f,at)|format!("{WAVELENGTH_EFFECT}({})",to_f32_slang(f.ty,&format!("c.{}{at}",f.name)))).collect::<Vec<_>>().join("+");
    let wavelength=if wavelength.is_empty() {"0."} else {&wavelength};
    // Count and effect summaries do not depend on the storage append loop. Keep
    // them explicit so the effect probe can prove bounds and absent features
    // without expanding capacity-many aggregate copies.
    format!(
        "{lobe_storage}\n\
         public struct Blend {{ internal BlendLobe lobes[{capacity}]; internal float weights[{capacity}]; internal uint count; {effect_fields}{layer_field} }};\n\
         public Blend blend(__constref Closure c) {{ Blend s; for (uint i=0u;i<{capacity}u;i++) {{ {tail} s.weights[i]=0.; }} s.lobes[0]=blend_lobe(c); s.weights[0]=1.; s.count=1u; {effect_init}{layer_init} return s; }}\n\
         void blend_append(inout Blend a, __constref Blend b, float w) {{\n    \
         for (uint i=0u;i<{capacity}u;i++) {{\n        \
         if (i>=b.count || a.count+i>={capacity}u) {{ break; }}\n        \
         a.lobes[a.count+i]=b.lobes[i]; a.weights[a.count+i]=b.weights[i]*w;\n    }}\n    \
         a.count=min(a.count+b.count,{overflow}u); {effect_sum} {layer_sum} }}\n\
         Blend blend_sum(__constref Blend a, __constref Blend b, float wa=1., float wb=1.) {{ Blend r={{}}; blend_append(r,a,wa); blend_append(r,b,wb); return r; }}\n\
         // The compiler's effect slice (subsurface, transparency, transmission) of every\n\
         // closure in the Blend, as sums of squares so a constant zero proves absence.\n\
         public uint vork_blend_count(__constref Blend s) {{ return s.count; }}\n\
         {layer_reader}\n\
         {effect_readers}\n\
         // Both closures at full weight.\n\
         public Blend add(__constref Blend a, __constref Blend b) {{ return blend_sum(a,b); }}\n\
         public Blend add(__constref Closure a, __constref Blend b) {{ return blend_sum(blend(a),b); }}\n\
         public Blend add(__constref Blend a, __constref Closure b) {{ return blend_sum(a,blend(b)); }}\n\
         public Blend add(__constref Closure a, __constref Closure b) {{ return blend_sum(blend(a),blend(b)); }}\n\
         // `a` weighted 1-weight and `b` weighted weight, weight clamped to [0,1].\n\
         // Each closure is shaded on its own; `mix_closure` interpolates parameters instead.\n\
         public Blend blend(__constref Blend a, __constref Blend b, float weight) {{ let f=saturate(weight); return blend_sum(a,b,1.-f,f); }}\n\
         public Blend blend(__constref Closure a, __constref Blend b, float weight) {{ return blend(blend(a),b,weight); }}\n\
         public Blend blend(__constref Blend a, __constref Closure b, float weight) {{ return blend(a,blend(b),weight); }}\n\
         public Blend blend(__constref Closure a, __constref Closure b, float weight) {{ return blend(blend(a),blend(b),weight); }}\n\
         // The renderer's view of a Blend. As for Blender's Transparent BSDF, the\n\
         // transparency weights add: T = sum weight_i * (1 - opacity_i), the surface\n\
         // covers O = 1 - min(T, 1) and every lobe reports O. Lobe i reflects\n\
         // e_i = weight_i * opacity_i. A lobe index returns that lobe with\n\
         // radiance weight e_i / O; UINT_MAX picks by `u` in [0,1) with probability\n\
         // e_i / sum e and weight sum e / O. `count` is the number of lobes.\n\
         public {lobe_return} vork_lobe(__constref Blend s, uint lobe, float u, out float weight, out uint count) {{\n    \
         count=s.count; float e[{capacity}]; float total=0.; float transparency=0.;\n    \
         for (uint i=0u;i<{capacity}u;i++) {{\n        \
         let w=i<s.count ? max(s.weights[i],0.) : 0.; let o=saturate({opacity});\n        \
         e[i]=w*o; total+=e[i]; transparency+=w*(1.-o);\n    }}\n    \
         let opacity=1.-min(transparency,1.);\n    \
         var pick=min(lobe,{last}u);\n    \
         if (lobe==0xffffffffu) {{\n        \
         pick=0u; var sum=0.; let target=u*total;\n        \
         for (uint i=0u;i<{capacity}u;i++) {{ if (e[i]>0.) {{ pick=i; sum+=e[i]; if (sum>target) {{ break; }} }} }}\n        \
         weight=opacity>0. ? total/opacity : 0.;\n    \
         }} else {{ weight=opacity>0. ? e[pick]/opacity : 0.; }}\n    \
         {selected} {set_opacity} return c;\n}}\n\
         public {lobe_return} vork_checked_lobe(__constref Blend s, uint capacity, uint lobe, float u, out float weight, out uint count) {{\n\
         if (s.count>capacity) {{ vork_blend_overflow(s.count,capacity); weight=0.; count=1u; {lobe_return} c={{}}; return c; }}\n\
         return vork_lobe(s,lobe,u,weight,count); }}\n",
        overflow = u32::MAX,
        last = capacity - 1,
        layer_field = if layer_effects {" internal float transparency; internal float3 layers; internal float weighted_ior; internal float wavelength; internal float emission; internal float3 emitted; internal float scattering;"} else {""},
        layer_init = if layer_effects {format!(" s.transparency={}; s.layers={}; s.weighted_ior=vork_closure_weighted_ior(c); s.wavelength=vork_closure_wavelength(c); s.emission=vork_closure_emission(c); s.emitted={}; s.scattering=vork_closure_scattering(c);",if closure.iter().any(|f|f.name=="geometry_opacity") {"1.-saturate(c.geometry_opacity)"} else {"0."},format!("float3({},{},{})",square("coat_weight", "c.coat_weight"),square("fuzz_weight", "c.fuzz_weight"), if closure.iter().any(|f| f.name == "specular_color") {"(c.specular_color.x-1.)*(c.specular_color.x-1.)+(c.specular_color.y-1.)*(c.specular_color.y-1.)+(c.specular_color.z-1.)*(c.specular_color.z-1.)"} else {"0."}), if closure.iter().any(|f| f.name == "emission_color") && closure.iter().any(|f| f.name == "emission_luminance") {"float3(c.emission_color.x*c.emission_luminance,c.emission_color.y*c.emission_luminance,c.emission_color.z*c.emission_luminance)"} else {"float3(0.)"})}else{String::new()},
        layer_sum = if layer_effects {"a.transparency+=w*b.transparency; a.layers=float3(a.layers.x+b.layers.x,a.layers.y+b.layers.y,a.layers.z+b.layers.z); a.weighted_ior+=b.weighted_ior; a.wavelength+=b.wavelength+vork_effect_wavelength(w); a.emission+=b.emission*w*w; a.emitted=float3(a.emitted.x+w*b.emitted.x,a.emitted.y+w*b.emitted.y,a.emitted.z+w*b.emitted.z); a.scattering+=b.scattering;"} else {""},
        layer_reader = if layer_effects {format!("public float vork_blend_coverage(__constref Blend s) {{return 1.-min(s.transparency,1.);}}\npublic float vork_closure_scattering(__constref Closure c) {{return {scattering};}}\npublic float vork_blend_scattering(__constref Blend s) {{return s.scattering;}}\npublic float vork_closure_weighted_ior(__constref Closure c) {{return {weighted_ior};}}\npublic float vork_blend_weighted_ior(__constref Blend s) {{return s.weighted_ior;}}\npublic float vork_closure_emission(__constref Closure c) {{return {emission};}}\npublic float vork_blend_emission(__constref Blend s) {{return s.emission;}}\npublic float3 vork_blend_emitted(__constref Blend s) {{return s.emitted;}}\npublic float3 vork_blend_layers(__constref Blend s) {{ return s.layers; }}\npublic float {WAVELENGTH_EFFECT}(float v) {{ __target_switch {{case wgsl: __intrinsic_asm \"{WAVELENGTH_EFFECT}($0)\"; }} }}\npublic float vork_closure_wavelength(__constref Closure c) {{return {wavelength};}}\npublic float vork_blend_wavelength(__constref Blend s) {{return s.wavelength;}}", scattering=scattering_effect(closure), emission=emission_effect(closure), weighted_ior=square("specular_weight","c.specular_weight-1.")) } else {String::new()},
        effect_fields = "internal float4 effects; internal float4 response;",
        effect_init = format!("s.effects=float4({},{},{},{}); s.response=float4({},{},{},{});", square("subsurface_weight", "c.subsurface_weight"), square("geometry_opacity", "1.-c.geometry_opacity"), square("transmission_weight", "c.transmission_weight"), spatial_subsurface(closure), format!("{}+{}",square("specular_roughness_anisotropy", "c.specular_roughness_anisotropy"),square("coat_roughness_anisotropy", "c.coat_weight*c.coat_roughness_anisotropy")), square("thin_film_weight", "c.thin_film_weight"), dispersion, square("coat_roughness_anisotropy", "c.coat_weight*c.coat_roughness_anisotropy")),
        effect_sum = "a.effects=float4(a.effects.x+b.effects.x,a.effects.y+b.effects.y,a.effects.z+b.effects.z,a.effects.w+b.effects.w); a.response=float4(a.response.x+b.response.x,a.response.y+b.response.y,a.response.z+b.response.z,a.response.w+b.response.w);",
        effect_readers = "public float4 vork_blend_response(__constref Blend s) { return s.response; }\npublic float4 vork_blend_effects(__constref Blend s) { return s.effects; }",
    )
}

// A native Blend is a pure expression DAG. Re-evaluating it assigns the same
// postorder node IDs, even when locals are reused. Walk from the root to one
// requested leaf by replaying that expression; retain only scalar summaries and
// the chosen Closure. No lobe-sized private arrays or aggregate copies reach a
// driver, and neither lobe count nor expression depth needs a storage ceiling.
fn replay_module(closure: &[Field]) -> String {
    // Positional initialization must follow the declaration, including fields absent from transport.
    let zero=declared_closure(closure).iter().map(|f|format!("{}(0)",f.ty.slang())).collect::<Vec<_>>().join(",");
    let opacity=if closure.iter().any(|f|f.name=="geometry_opacity") {"saturate(c.geometry_opacity)"} else {"1."};
    let set_opacity=if closure.iter().any(|f|f.name=="geometry_opacity") {"c.geometry_opacity=opacity;"} else {""};
    format!(r#"
public struct BlendLobe {{ public uint leaf=0xffffffffu; public float geometry_opacity; }};
public struct Blend {{ internal uint node; internal uint count; internal float energy; internal float transparency; }};
static uint vork_node_cursor;
static uint vork_target_node;
static uint vork_target_index;
static float vork_target_energy;
static float vork_leaf_scale;
static float vork_leaf_opacity;
static float vork_root_opacity;
static float vork_root_energy;
static bool vork_random_leaf;
static bool vork_only_leaf;
static bool vork_found_leaf;
static Closure vork_selected_closure;
public void vork_begin_blend(uint node) {{
    vork_node_cursor=0u;vork_target_node=node;vork_found_leaf=node==0xffffffffu;
    vork_selected_closure={{{zero}}};
}}
public bool vork_blend_done() {{return vork_found_leaf;}}
public void vork_continue_blend() {{vork_node_cursor=0u;}}
void vork_capture_leaf(Blend s,__constref Closure c) {{
    if(s.node==vork_target_node) {{vork_selected_closure=c;vork_leaf_opacity=s.energy;vork_found_leaf=true;}}
}}
public Blend blend(__constref Closure c) {{
    Blend s;s.node=vork_node_cursor++;s.count=1u;s.energy={opacity};s.transparency=1.-s.energy;
    vork_capture_leaf(s,c);
    return s;
}}
Blend blend_sum(Blend a,Blend b,float wa=1.,float wb=1.) {{
    Blend s;s.node=vork_node_cursor++;s.count=a.count+b.count;
    s.energy=a.energy*wa+b.energy*wb;s.transparency=a.transparency*wa+b.transparency*wb;
    if(s.node==vork_target_node) {{
        bool left=vork_random_leaf ? (b.energy*wb<=0. || (a.energy*wa>0. && vork_target_energy<a.energy*wa)) : vork_target_index<a.count;
        if(a.energy*wa>0. && b.energy*wb>0.) vork_only_leaf=false;
        if(left) {{
            vork_target_node=a.node;vork_target_energy=wa>0. ? vork_target_energy/wa : 0.;vork_leaf_scale*=wa;
        }} else {{
            vork_target_node=b.node;vork_target_index-=a.count;
            vork_target_energy=wb>0. ? (vork_target_energy-a.energy*wa)/wb : 0.;vork_leaf_scale*=wb;
        }}
    }}
    return s;
}}
// A parent just chose a child. When the expression supplied that child as
// a Closure, its full value is still in hand in this pass of the DAG.
void vork_finish_child(Blend node,__constref Closure c) {{
#if defined(VORK_PATH_SLANG_OUTLINE) && !defined(VORK_PROGRAM_TRACE)
    if(!vork_found_leaf) vork_capture_leaf(node,c);
#endif
}}
Blend blend_sum(Closure a,Blend b,float wa,float wb) {{
    let left=blend(a);let result=blend_sum(left,b,wa,wb);
    vork_finish_child(left,a);
    return result;
}}
Blend blend_sum(Blend a,Closure b,float wa,float wb) {{
    let right=blend(b);let result=blend_sum(a,right,wa,wb);
    vork_finish_child(right,b);
    return result;
}}
Blend blend_sum(Closure a,Closure b,float wa,float wb) {{
    let left=blend(a);let right=blend(b);let result=blend_sum(left,right,wa,wb);
    vork_finish_child(left,a);vork_finish_child(right,b);
    return result;
}}
public Blend add(Blend a,Blend b) {{return blend_sum(a,b);}}
public Blend add(Closure a,Blend b) {{return blend_sum(a,b,1.,1.);}}
public Blend add(Blend a,Closure b) {{return blend_sum(a,b,1.,1.);}}
public Blend add(Closure a,Closure b) {{return blend_sum(a,b,1.,1.);}}
public Blend blend(Blend a,Blend b,float weight) {{let f=saturate(weight);return blend_sum(a,b,1.-f,f);}}
public Blend blend(Closure a,Blend b,float weight) {{let f=saturate(weight);return blend_sum(a,b,1.-f,f);}}
public Blend blend(Blend a,Closure b,float weight) {{let f=saturate(weight);return blend_sum(a,b,1.-f,f);}}
public Blend blend(Closure a,Closure b,float weight) {{let f=saturate(weight);return blend_sum(a,b,1.-f,f);}}
public uint vork_blend_count(Blend s) {{return s.count;}}
public BlendLobe vork_lobe(Blend s,uint lobe,float u,out float weight,out uint count) {{
    count=s.count;vork_random_leaf=lobe==0xffffffffu;vork_target_index=lobe;
    vork_root_opacity=1.-min(s.transparency,1.);vork_root_energy=s.energy;
    vork_target_energy=u*s.energy;vork_leaf_scale=!vork_random_leaf && lobe>=s.count ? 0. : 1.;
    if(!vork_random_leaf && lobe>=s.count) vork_target_index=0u;
    vork_leaf_opacity=0.;weight=0.;
    vork_only_leaf=true;
    BlendLobe selected;selected.leaf=s.node;selected.geometry_opacity=vork_root_opacity;return selected;
}}
public float vork_blend_weight() {{return vork_root_opacity>0. ? (vork_random_leaf ? vork_root_energy : vork_leaf_scale*vork_leaf_opacity)/vork_root_opacity : 0.;}}
// A random walk starts at UINT_MAX and subtracts each skipped left count.
public float2 vork_picked_leaf() {{
    let weight=vork_root_opacity>0. ? vork_leaf_scale*vork_leaf_opacity/vork_root_opacity : 0.;
    return float2((!vork_random_leaf || vork_only_leaf) ? -1. : float(~vork_target_index),weight);
}}
public void vork_blend_init(uint lobe,float u) {{}}
public Closure vork_replay_closure(float opacity) {{var c=vork_selected_closure;{set_opacity}return c;}}
"#)
}

/// Single-pass streaming Blend selector for path surface callables: selects one
/// leaf Closure in a single surface() evaluation without lobe-sized arrays or
/// replay passes.
fn pick_replay_module(closure: &[Field]) -> String {
    let opacity = if closure.iter().any(|f| f.name == "geometry_opacity") { "saturate(c.geometry_opacity)" } else { "1." };
    let set_opacity = if closure.iter().any(|f| f.name == "geometry_opacity") { "c.geometry_opacity=opacity;" } else { "" };
    format!(r#"
public struct BlendLobe {{ public uint leaf=0xffffffffu; public float geometry_opacity; }};
public struct Blend {{ internal uint count; internal uint first_leaf; internal float energy; internal float transparency; internal uint picked_leaf; internal float picked_energy; internal bool only_leaf; internal Closure chosen; }};
static uint vork_blend_lobe;
static float vork_blend_u;
static uint vork_blend_rng;
static uint vork_leaf_cursor;
static float vork_root_opacity;
static float vork_root_energy;
static uint vork_picked_leaf_idx;
static float vork_picked_energy;
static bool vork_random_leaf;
static bool vork_only_leaf;
static Closure vork_selected_closure;
public void vork_blend_init(uint lobe,float u) {{
    vork_blend_lobe=lobe;
    vork_blend_u=clamp(u,0.,0.99999994);
    vork_blend_rng=asuint(u)^0x9e3779b9u;
}}
public void vork_begin_blend(uint node) {{vork_leaf_cursor=0u;}}
public bool vork_blend_done() {{return true;}}
public void vork_continue_blend() {{}}
[ForceInline]
public Blend blend(__constref Closure c) {{
    let op={opacity};
    Blend s;s.count=1u;s.first_leaf=vork_leaf_cursor++;s.energy=op;s.transparency=1.-op;
    s.picked_leaf=0u;s.picked_energy=op;s.only_leaf=true;s.chosen=c;
    return s;
}}
[ForceInline]
Blend blend_sum(Blend a,Blend b,float wa=1.,float wb=1.) {{
    let ea=a.energy*wa;
    let eb=b.energy*wb;
    let total=ea+eb;
    bool random_pick=vork_blend_lobe==0xffffffffu;
    bool left;
    if(random_pick) {{
        left=eb<=0. || (ea>0. && vork_blend_u*total<ea);
        if(ea>0. && eb>0.) {{
            float p=ea/total;
            if(p>1.e-4 && p<1.-1.e-4) {{
                vork_blend_u=left ? vork_blend_u/p : (vork_blend_u-p)/(1.-p);
            }} else {{
                vork_blend_rng=vork_blend_rng*747796405u+2891336453u;
                uint w=((vork_blend_rng>>((vork_blend_rng>>28u)+4u))^vork_blend_rng)*277803737u;
                vork_blend_u=float((w>>22u)^w)*(1./4294967296.);
            }}
            vork_blend_u=clamp(vork_blend_u,0.,0.99999994);
        }}
    }} else {{
        left=vork_blend_lobe<a.first_leaf+a.count;
    }}
    Blend s;s.count=a.count+b.count;s.first_leaf=a.first_leaf;
    s.energy=total;s.transparency=a.transparency*wa+b.transparency*wb;
    s.only_leaf=(ea>0. && eb>0.) ? false : (left ? a.only_leaf : b.only_leaf);
    s.picked_leaf=left ? a.picked_leaf : (a.count+b.picked_leaf);
    s.picked_energy=left ? (a.picked_energy*wa) : (b.picked_energy*wb);
    s.chosen=left ? a.chosen : b.chosen;
    return s;
}}
[ForceInline]
Blend blend_sum(Closure a,Blend b,float wa,float wb) {{return blend_sum(blend(a),b,wa,wb);}}
[ForceInline]
Blend blend_sum(Blend a,Closure b,float wa,float wb) {{return blend_sum(a,blend(b),wa,wb);}}
[ForceInline]
Blend blend_sum(Closure a,Closure b,float wa,float wb) {{return blend_sum(blend(a),blend(b),wa,wb);}}
[ForceInline]
public Blend add(Blend a,Blend b) {{return blend_sum(a,b);}}
[ForceInline]
public Blend add(Closure a,Blend b) {{return blend_sum(a,b,1.,1.);}}
[ForceInline]
public Blend add(Blend a,Closure b) {{return blend_sum(a,b,1.,1.);}}
[ForceInline]
public Blend add(Closure a,Closure b) {{return blend_sum(a,b,1.,1.);}}
[ForceInline]
public Blend blend(Blend a,Blend b,float weight) {{let f=saturate(weight);return blend_sum(a,b,1.-f,f);}}
[ForceInline]
public Blend blend(Closure a,Blend b,float weight) {{let f=saturate(weight);return blend_sum(a,b,1.-f,f);}}
[ForceInline]
public Blend blend(Blend a,Closure b,float weight) {{let f=saturate(weight);return blend_sum(a,b,1.-f,f);}}
[ForceInline]
public Blend blend(Closure a,Closure b,float weight) {{let f=saturate(weight);return blend_sum(a,b,1.-f,f);}}
public uint vork_blend_count(Blend s) {{return s.count;}}
public BlendLobe vork_lobe(Blend s,uint lobe,float u,out float weight,out uint count) {{
    count=s.count;vork_random_leaf=lobe==0xffffffffu;
    vork_root_opacity=1.-min(s.transparency,1.);vork_root_energy=s.energy;
    vork_picked_leaf_idx=s.picked_leaf;
    vork_picked_energy=(!vork_random_leaf && lobe>=s.count) ? 0. : s.picked_energy;
    vork_only_leaf=s.only_leaf;
    vork_selected_closure=s.chosen;
    weight=0.;
    BlendLobe selected;selected.leaf=0xffffffffu;selected.geometry_opacity=vork_root_opacity;return selected;
}}
public float vork_blend_weight() {{return vork_root_opacity>0. ? (vork_random_leaf ? vork_root_energy : vork_picked_energy)/vork_root_opacity : 0.;}}
public float2 vork_picked_leaf() {{
    let w=vork_root_opacity>0. ? vork_picked_energy/vork_root_opacity : 0.;
    return float2((!vork_random_leaf || vork_only_leaf) ? -1. : float(vork_picked_leaf_idx),w);
}}
public Closure vork_replay_closure(float opacity) {{var c=vork_selected_closure;{set_opacity}return c;}}
"#)
}

/// Single-pass emission-only Blend accumulator for MeshEmissionCall callables
/// whose program has no coat, fuzz, or hair: sums weighted leaf emission and
/// root opacity in one surface() evaluation instead of replaying every lobe.
fn emission_replay_module(closure: &[Field]) -> String {
    let zero = declared_closure(closure).iter().map(|f| format!("{}(0)", f.ty.slang())).collect::<Vec<_>>().join(",");
    let opacity = if closure.iter().any(|f| f.name == "geometry_opacity") { "saturate(c.geometry_opacity)" } else { "1." };
    let emission = if closure.iter().any(|f| f.name == "emission_color") && closure.iter().any(|f| f.name == "emission_luminance") {
        "c.emission_color*c.emission_luminance"
    } else {
        "float3(0.)"
    };
    let set_opacity = if closure.iter().any(|f| f.name == "geometry_opacity") { "c.geometry_opacity=opacity;" } else { "" };
    let set_emission = if closure.iter().any(|f| f.name == "emission_color") && closure.iter().any(|f| f.name == "emission_luminance") {
        "c.emission_color=vork_emitted_sum;c.emission_luminance=1.;"
    } else {
        ""
    };
    format!(r#"
public struct BlendLobe {{ public uint leaf=0xffffffffu; public float geometry_opacity; }};
public struct Blend {{ internal uint count; internal float3 emission; internal float transparency; }};
static float3 vork_emitted_sum;
public void vork_begin_blend(uint node) {{}}
public bool vork_blend_done() {{return true;}}
public void vork_continue_blend() {{}}
public Blend blend(__constref Closure c) {{
    let op={opacity};
    Blend s;s.count=1u;s.emission=op*({emission});s.transparency=1.-op;
    return s;
}}
Blend blend_sum(Blend a,Blend b,float wa=1.,float wb=1.) {{
    Blend s;s.count=a.count+b.count;s.emission=a.emission*wa+b.emission*wb;s.transparency=a.transparency*wa+b.transparency*wb;
    return s;
}}
Blend blend_sum(Closure a,Blend b,float wa,float wb) {{return blend_sum(blend(a),b,wa,wb);}}
Blend blend_sum(Blend a,Closure b,float wa,float wb) {{return blend_sum(a,blend(b),wa,wb);}}
Blend blend_sum(Closure a,Closure b,float wa,float wb) {{return blend_sum(blend(a),blend(b),wa,wb);}}
public Blend add(Blend a,Blend b) {{return blend_sum(a,b);}}
public Blend add(Closure a,Blend b) {{return blend_sum(a,b,1.,1.);}}
public Blend add(Blend a,Closure b) {{return blend_sum(a,b,1.,1.);}}
public Blend add(Closure a,Closure b) {{return blend_sum(a,b,1.,1.);}}
public Blend blend(Blend a,Blend b,float weight) {{let f=saturate(weight);return blend_sum(a,b,1.-f,f);}}
public Blend blend(Closure a,Blend b,float weight) {{let f=saturate(weight);return blend_sum(a,b,1.-f,f);}}
public Blend blend(Blend a,Closure b,float weight) {{let f=saturate(weight);return blend_sum(a,b,1.-f,f);}}
public Blend blend(Closure a,Closure b,float weight) {{let f=saturate(weight);return blend_sum(a,b,1.-f,f);}}
public uint vork_blend_count(Blend s) {{return s.count;}}
public BlendLobe vork_lobe(Blend s,uint lobe,float u,out float weight,out uint count) {{
    let opacity=1.-min(s.transparency,1.);
    vork_emitted_sum=opacity>0. ? s.emission/opacity : float3(0.);
    weight=1.;count=1u;
    BlendLobe selected;selected.leaf=0xffffffffu;selected.geometry_opacity=opacity;return selected;
}}
public float vork_blend_weight() {{return 1.;}}
public float2 vork_picked_leaf() {{return float2(-1.,1.);}}
public void vork_blend_init(uint lobe,float u) {{}}
public Closure vork_replay_closure(float opacity) {{Closure c={{{zero}}};{set_emission}{set_opacity}return c;}}
"#)
}

fn replace_blend_module(module: &str, closure: &[Field], replacement: &str) -> String {
    let needle = blend_module(closure);
    let matches = module.matches(&needle).count();
    assert_eq!(
        matches, 1,
        "expected exactly one Blend module template to replace, found {matches}"
    );
    module.replacen(&needle, replacement, 1)
}

/// Default storage when the compiler cannot prove a Blend's lobe bound.
pub const BLEND_LOBES: u32 = 4;
/// Specialize the generated Blend storage without rewriting authored source.
pub(crate) fn with_capacity(module: &str, closure: &[Field], capacity: u32) -> String {
    replace_blend_module(module, closure, &blend_module_with_capacity(closure, capacity, false))
}

/// Native Blend values carry scalar expression summaries. Replaying the pure
/// expression walks to one selected leaf without lobe-sized storage. Node IDs
/// preserve reuse of a Blend local (including adding a local to itself).
pub(crate) fn with_replay(module: &str, closure: &[Field]) -> String {
    replace_blend_module(module, closure, &replay_module(closure))
}

/// Replace Blend with a single-pass streaming selector for path surface callables.
pub(crate) fn with_pick_replay(module: &str, closure: &[Field]) -> String {
    replace_blend_module(module, closure, &pick_replay_module(closure))
}

/// Replace Blend with a single-pass emission accumulator for emission-only callables.
pub(crate) fn with_emission_replay(module: &str, closure: &[Field]) -> String {
    replace_blend_module(module, closure, &emission_replay_module(closure))
}

/// Extra abstract-effect state belongs to the probe, never runtime Blend values.
pub(crate) fn with_layer_effects(module: &str, closure: &[Field]) -> String {
    replace_blend_module(module, closure, &blend_module_with_capacity(closure, BLEND_LOBES, true))
}

#[cfg(test)]
mod replay_tests {
    use super::*;

    #[test]
    fn native_blends_have_no_lobe_sized_storage() {
        let abi=Abi {aov_count:0,context:Abi::spec_context(),closure:openpbr_fields()};
        let module=abi.native_module();
        let fields=module.split("public struct Blend {").nth(1).unwrap().split("};").next().unwrap();
        assert!(!fields.contains('['));
        assert!(fields.contains("uint node") && fields.contains("uint count"));
        assert!(!fields.contains("Closure"));
    }

    #[test]
    fn native_replay_has_no_effect_accumulators_or_closure_adapters() {
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        {
            let module = abi.native_module();
            assert!(module.contains("static Closure vork_selected_closure;"));
            assert!(module.contains("vork_selected_closure={float(0),float3(0),"));
            assert!(!module.contains("vork_selected_closure={};"));
            for redundant in ["SelectedLobe", "blend_pack(", "blend_closure(",
                "internal float4 effects;", "internal float4 response;",
                "vork_blend_effects(", "vork_blend_response(", "vork_blend_wavelength("] {
                assert!(!module.contains(redundant), "runtime retains {redundant}");
            }
        }
        let probe = with_layer_effects(&abi.module(), &abi.closure);
        for required in ["internal float4 effects;", "internal float4 response;",
            "vork_blend_effects(", "vork_blend_response(", "vork_blend_layers("] {
            assert!(probe.contains(required), "effect probe lost {required}");
        }
    }

    #[test]
    fn native_replay_initializes_each_phase_before_reading_scratch() {
        // native_blend::separate relies on this generator contract: no replay
        // state survives a material call. Keep the phase boundaries explicit.
        let module = replay_module(&openpbr_fields());
        let begin = module.split("public void vork_begin_blend(uint node) {").nth(1).unwrap()
            .split("\n}").next().unwrap();
        let zero = openpbr_fields().iter().map(|f| format!("{}(0)", f.ty.slang()))
            .collect::<Vec<_>>().join(",");
        assert_eq!(begin.trim(), format!(
            "vork_node_cursor=0u;vork_target_node=node;vork_found_leaf=node==0xffffffffu;\n    vork_selected_closure={{{zero}}};"));
        // During the metadata pass the sentinel target cannot match a node.
        // Reads of selection state must stay inside that target guard.
        let sum = module.split("Blend blend_sum(").nth(1).unwrap();
        assert!(sum.contains("if(s.node==vork_target_node) {\n        bool left=vork_random_leaf"));
        let lobe = module.split("public BlendLobe vork_lobe(").nth(1).unwrap()
            .split("\n}").next().unwrap().split_once(" {\n").unwrap().1;
        assert!(lobe.starts_with(concat!(
            "    count=s.count;vork_random_leaf=lobe==0xffffffffu;vork_target_index=lobe;\n",
            "    vork_root_opacity=1.-min(s.transparency,1.);vork_root_energy=s.energy;\n",
            "    vork_target_energy=u*s.energy;vork_leaf_scale=!vork_random_leaf && lobe>=s.count ? 0. : 1.;\n",
            "    if(!vork_random_leaf && lobe>=s.count) vork_target_index=0u;\n",
            "    vork_leaf_opacity=0.;weight=0.;\n")));
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn native_blend_selection_and_replay_share_one_outlined_wrapper() -> Result<()> {
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        let program = Compiler::discover().compile_surface(&abi,
            "struct Inputs {}; Blend surface(ShadingContext ctx, Inputs inputs) { return add(unlit(float3(.2)), unlit(float3(.4))); }",
            Path::new("outlined-blend.slang"), "outlinedblend")?;
        let (outlined, ordinary) = program.slang.split_once("#else\npublic void vork_surface_outlinedblend(").expect("outlined and ordinary native boundaries");
        assert!(outlined.contains("[noinline]\nvork_surface_outlinedblend_result vork_surface_outlinedblend("), "{}",program.slang);
        assert_eq!(outlined.matches("surface(ctx, inputs)").count(), 2);
        assert_eq!(ordinary.matches("surface(ctx, inputs)").count(), 2);
        // Pin the ordering, including the first surface evaluation and LOBE_COVERAGE
        // early exit: moving the reset after it would invalidate per-wrapper scratch localization.
        assert!(ordinary.contains(concat!(
            "vork_begin_blend(0xffffffffu);\n",
            "    let selected=vork_lobe(surface(ctx, inputs), lobe, u, weight, count);\n",
            "    if(lobe==0xfffffffeu) { lobes=float4(1.,float(count),-1.,1.); Closure c={}; c.geometry_opacity=selected.geometry_opacity;     vork_pack_surface_closure(c, r);\n return; }\n",
            "    vork_begin_blend(selected.leaf);\n",
            "    [loop] while(!vork_blend_done()) {surface(ctx, inputs);vork_continue_blend();}\n",
            "    weight=vork_blend_weight();\n",
            "    Closure c=vork_replay_closure(selected.geometry_opacity);")), "{}", program.slang);
        assert!(outlined.contains(concat!(
            "vork_begin_blend(0xffffffffu);\n",
            "    let selected=vork_lobe(surface(ctx, inputs), lobe, u, weight, count);\n",
            "    if(lobe==0xfffffffeu) { lobes=float4(1.,float(count),-1.,1.); Closure c={}; c.geometry_opacity=selected.geometry_opacity;     vork_pack_surface_closure(c, r);\n {vork_surface_outlinedblend_result value;\n")), "{}", program.slang);
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn native_blend_replay_has_no_closure_arrays() -> Result<()> {
        let fields = openpbr_fields();
        let compiler = Compiler::discover();
        for capacity in [4, 5, 6, 8, 65] {
            let mut source = String::from("public struct Closure {\n");
            for f in &fields {
                writeln!(source, "public {} = {};", f.slang(), f.default.as_deref().unwrap_or("0"))?;
            }
            source.push_str("};\nRWStructuredBuffer<float4> result;\nvoid vork_blend_overflow(uint n,uint cap) { result[1]=float4(n,cap,0,0); }\n");
            source.push_str(&with_replay(&blend_module(&fields), &fields));
            source.push_str(&format!("Blend surface(float x) {{ Closure c={{}};c.emission_color=float3(x);var s=blend(c);for(uint i=1u;i<{capacity}u;i++) {{c.emission_color+=1.;s=add(s,c);}}return s;}}\n"));
            source.push_str("[shader(\"compute\")][numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID) { vork_begin_blend(0xffffffffu); float w;uint n;let pick=vork_lobe(surface(float(id.x)),0xffffffffu,.7,w,n);vork_begin_blend(pick.leaf);while(!vork_blend_done()) {surface(float(id.x));vork_continue_blend();}w=vork_blend_weight();let c=vork_replay_closure(pick.geometry_opacity); result[0]=float4(c.emission_color*w,float(n)); }");
            let spirv=compiler.compile_modules(&[("probe",&source)],"probe",&[("main","compute")],&["-target","spirv","-O2"])?;
            assert!(!spirv.is_empty());
            let msl = compiler.compile_modules(&[("probe", &source)], "probe", &[("main", "compute")], &["-target", "metal", "-O2"])?;
            let msl = String::from_utf8(msl)?;
            assert!(!msl.contains("SelectedLobe"), "redundant replay closure type survived lowering");
            assert!(!msl.contains("array<Closure"), "closure array survived replay lowering");
            assert!(!msl.contains("array<Blend"), "native Blend must not retain lobe-sized private arrays");
            if let Ok(directory) = std::env::var("VORK_BLEND_EVIDENCE_DIR") {
                std::fs::create_dir_all(&directory)?;
                std::fs::write(Path::new(&directory).join(format!("replay-{capacity}.metal")), &msl)?;
            }
        }
        Ok(())
    }

    #[test]
    fn emission_native_module_replaces_blend_template() {
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        let module = abi.emission_native_module();
        assert!(module.contains("static float3 vork_emitted_sum;"));
        assert!(module.contains("public bool vork_blend_done() {return true;}"));
        assert!(!module.contains("internal BlendLobe lobes["));
        assert!(!module.contains("static Closure vork_selected_closure;"));
    }

    #[test]
    #[should_panic(expected = "expected exactly one Blend module template to replace, found 0")]
    fn with_emission_replay_panics_when_blend_template_is_absent() {
        let fields = openpbr_fields();
        let _ = with_emission_replay(&emission_replay_module(&fields), &fields);
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn emission_native_module_eliminates_blend_replay_loop() -> Result<()> {
        let abi = Abi { aov_count: 0, context: Abi::spec_context(), closure: openpbr_fields() };
        let compiler = Compiler::discover();
        let vork = abi.emission_native_module();
        assert!(vork.contains("static float3 vork_emitted_sum;"));
        assert!(vork.contains("public bool vork_blend_done() {return true;}"));
        let program = compiler.compile_surface(
            &abi,
            "import vork;\nstruct Inputs {};\n\
             Blend surface(ShadingContext ctx, Inputs inputs) {\n\
                 Closure a = unlit(float3(1.2, 0.2, 0.1), 0.3);\n\
                 a.emission_luminance = 4.;\n\
                 Closure b = unlit(float3(0.1, 0.9, 0.3), 0.8);\n\
                 b.emission_luminance = 3.;\n\
                 Closure c = unlit(float3(0.2, 0.4, 1.5), 0.6);\n\
                 c.emission_luminance = 5.;\n\
                 return blend(blend(a, b, saturate(ctx.NORMAL.y * 0.5 + 0.5)), c, 0.35);\n\
             }",
            Path::new("emission-blend.slang"),
            "emblend",
        )?;
        let material = r#"module material;
public StructuredBuffer<uint> material_words;
public float4 material_image(uint slot, float2 uv, float2 ddx, float2 ddy) { return float4(1.); }
public struct MaterialAttribute { public float4 value; public float4 dx; public float4 dy; };
public MaterialAttribute material_attribute_sample(uint slot) { MaterialAttribute a = {}; return a; }
public float4 material_attribute(uint slot, uint differential) { return float4(0.); }
public uint4 material_instance_words(uint slot) { return uint4(0u); }
"#;
        let frame = r#"module frame;
public struct ObjectRecord { public uint reserved; };
public StructuredBuffer<ObjectRecord> objects;
public float4x4 object_model(uint i) { return float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1); }
public float4x4 object_normal(uint i) { return float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1); }
public struct FrameUniforms { public float4x4 view; public float4x4 vp; };
public ConstantBuffer<FrameUniforms> frame;
"#;
        let (c, k) = (abi.context_vec4s(), abi.closure_vec4s());
        let probe = format!(
            "module probe;\nimport vork;\nimport program_emblend;\n\
             RWStructuredBuffer<float4> result;\n\
             [shader(\"compute\")][numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID) {{\n\
                 float4 a[{c}] = {{}}; a[0] = float4(0., float(id.x) * 0.25, 1., 0.);\n\
                 float4 r[{k}] = {{}}; float4 lobes = float4(1., 1., -1., 1.);\n\
                 vork_surface_emblend(a, 0u, 0u, 0., r, lobes);\n\
                 result[id.x] = float4(r[0].xyz, lobes.x);\n\
             }}\n"
        );
        let modules = [
            ("program_trace", include_str!("trace_types.slang")),
            ("material", material),
            ("frame", frame),
            ("vork", vork.as_str()),
            ("program_emblend", program.slang.as_str()),
            ("probe", probe.as_str()),
        ];
        let spirv = compiler.compile_modules(&modules, "probe", &[("main", "compute")], &["-target", "spirv", "-O2"])?;
        assert!(!spirv.is_empty());
        let msl = compiler.compile_modules(&modules, "probe", &[("main", "compute")], &["-target", "metal", "-O2"])?;
        let msl = String::from_utf8(msl)?;
        assert!(!msl.contains("array<Closure"), "closure array survived emission lowering");
        assert!(!msl.contains("array<Blend"), "blend array survived emission lowering");
        assert!(!msl.contains("vork_selected_closure"), "replay scratch survived emission lowering");
        assert!(!msl.contains("while"), "replay loop survived emission lowering:\n{msl}");
        Ok(())
    }

    #[test]
    #[ignore = "requires pinned Slang toolchain"]
    fn pick_native_module_eliminates_blend_replay_loop() -> Result<()> {
        let fields = openpbr_fields();
        let compiler = Compiler::discover();
        let module = pick_replay_module(&fields);
        let source = format!(
            "public struct Closure {{\n{}}}\nRWStructuredBuffer<float4> result;\n{}\n\
             Blend surface(float x) {{ Closure a={{}}; a.geometry_opacity=1.; a.base_color=float3(x,0.,0.); Closure b={{}}; b.geometry_opacity=.5; b.base_color=float3(0.,x,0.); Closure c={{}}; c.geometry_opacity=1.; c.base_color=float3(0.,0.,x); return blend(blend(a,b,.4),c,.25); }}\n\
             [shader(\"compute\")][numthreads(1,1,1)] void main(uint3 id:SV_DispatchThreadID) {{ vork_blend_init(0xffffffffu,.37); vork_begin_blend(0xffffffffu); float w; uint n; let pick=vork_lobe(surface(float(id.x)+1.), 0xffffffffu, .37, w, n); vork_begin_blend(pick.leaf); while(!vork_blend_done()) {{ surface(float(id.x)+1.); vork_continue_blend(); }} w=vork_blend_weight(); let c=vork_replay_closure(pick.geometry_opacity); result[0]=float4(c.base_color*w, float(n)); }}\n",
            fields
                .iter()
                .map(|f| format!("public {} = {};\n", f.slang(), f.default.as_deref().unwrap_or("0")))
                .collect::<String>(),
            module,
        );
        let spirv = compiler.compile_modules(&[("probe", &source)], "probe", &[("main", "compute")], &["-target", "spirv", "-O2"])?;
        assert!(!spirv.is_empty());
        let msl = compiler.compile_modules(&[("probe", &source)], "probe", &[("main", "compute")], &["-target", "metal", "-O2"])?;
        let msl = String::from_utf8(msl)?;
        assert!(!msl.contains("array<Closure"), "closure array survived pick lowering");
        assert!(!msl.contains("array<Blend"), "blend array survived pick lowering");
        assert!(!msl.contains("blend_sum_"), "non-inlined blend_sum crashes Apple Metal AGX backend when returning Closure");
        assert!(module.contains("public bool vork_blend_done() {return true;}"), "pick replay must terminate in one pass");
        Ok(())
    }
}
