// Physical storage declarations and selection are linked to the portable compute
// artifact at install. Native query pipelines consume the same slot assignment.
struct ComputePage {
    binding: u32,
    slot: usize,
    reader: &'static str,
    writable: bool,
    atomic: bool,
}
// Below WebGPU's guaranteed 16 KiB uniform binding limit. Larger tables
// (including arbitrary split-span lists) use the storage provider.
const UNIFORM_LAYOUT_RECORDS: usize = 256;
struct ComputePages {
    pages: Vec<ComputePage>,
    error_binding: u32,
    float_pages: BTreeSet<usize>,
    uniform: bool,
    contiguous: bool,
}

fn predecessor_pages(implicit: &[GeometryInputBinding]) -> impl Iterator<Item = ComputePage> + '_ {
    implicit.iter()
        .filter(|entry| matches!(entry.input, GeometryInput::Predecessor(_)))
        .enumerate()
        .map(|(slot, entry)| ComputePage {
            binding: entry.binding,
            slot,
            reader: "vork_geometry_read",
            writable: false,
            atomic: false,
        })
}

impl ComputePages {
    fn new(
        used: &BTreeSet<u32>,
        writable: &BTreeSet<u32>,
        atomic: &BTreeSet<u32>,
        implicit: &[GeometryInputBinding],
        uniform: bool,
        contiguous: bool,
    ) -> Self {
        let mut pages: Vec<_> = used
            .iter()
            .enumerate()
            .map(|(slot, page)| ComputePage {
                binding: 4 + slot as u32,
                slot,
                reader: "vork_page_read",
                writable: writable.contains(page),
                atomic: atomic.contains(page),
            })
            .collect();
        pages.extend(predecessor_pages(implicit));
        for entry in implicit {
            let GeometryInput::Previous(page) = entry.input else { continue };
            let slot = used.iter().position(|p| *p == page).unwrap();
            pages.push(ComputePage {
                binding: entry.binding,
                slot,
                reader: "vork_previous_read",
                writable: false,
                atomic: false,
            });
        }
        Self {
            pages,
            error_binding: used.len() as u32 + implicit.len() as u32 + 5,
            float_pages: BTreeSet::new(),
            uniform,
            contiguous,
        }
    }

    fn single_slot_per_reader(&self) -> bool {
        self.pages.iter().all(|p| p.slot == 0)
    }

    fn wgsl(&self, binding_records: &[[u32; 4]]) -> String {
        let error_binding = self.error_binding;
        let mut shader = if self.uniform {
            format!(
                "@group(0) @binding(2) var<uniform> vork_layout:array<vec4<u32>,{UNIFORM_LAYOUT_RECORDS}>;\n"
            )
        } else {
            "@group(0) @binding(2) var<storage,read> vork_layout:array<vec4<u32>>;\n".into()
        };
        shader.push_str("fn vork_binding_record(i:u32)->vec4<u32>{return vork_layout[i];}\n");
        shader.push_str(
            "fn vork_binding_address(i:u32,word:u32)->vec2<u32> {let range=vork_layout[i];\n",
        );
        if self.contiguous {
            if self.single_slot_per_reader() {
                shader.push_str("return vec2(0u,range.x+word);}\n");
            } else if binding_records.is_empty() {
                shader.push_str("return vec2(range.z,range.x+word);}\n");
            } else {
                // Each accessor supplies a literal record index. Keeping the
                // slot constant lets the driver discard the other cases of
                // every page switch it inlines. Offsets and counts stay in the
                // runtime table. Growth regenerates this provider if a column
                // moves to another slot.
                let count = binding_records.len() / 2;
                write!(shader, "const slots = array<u32,{count}>(").unwrap();
                for record in binding_records.iter().skip(1).step_by(2) {
                    write!(shader, "{}u,", record[2]).unwrap();
                }
                shader.push_str(");return vec2(slots[i/2u],range.x+word);}\n");
            }
        } else {
            shader.push_str(
                r#"
    if(word<range.w) {return vec2(range.z,range.x+word);}
    for(var j=0u;j<range.y;j++) {
        let span=vork_layout[range.x+j];
        if(word>=span.x && word<span.y) {return vec2(span.w,span.z+(word-span.x));}
    }
    return vec2(0xffffffffu,0u);
}
"#,
            );
        }
        for page in &self.pages {
            let access = if page.writable { "read_write" } else { "read" };
            let ty = if page.atomic && self.float_pages.contains(&page.slot) { "atomic<f32>" } else if page.atomic { "atomic<u32>" } else { "u32" };
            let binding = page.binding;
            writeln!(shader,"@group(0) @binding({binding}) var<storage,{access}> vork_storage_{binding}:array<{ty}>;").unwrap();
        }
        for reader in ["vork_page_read", "vork_previous_read", "vork_geometry_read"] {
            let column = if reader == "vork_previous_read" { ",column:u32" } else { "" };
            writeln!(shader, "fn {reader}(a:vec2<u32>{column})->u32 {{ switch a.x {{").unwrap();
            for page in self.pages.iter().filter(|page| page.reader == reader) {
                let at = format!("vork_storage_{}[a.y]", page.binding);
                let load = if page.atomic && self.float_pages.contains(&page.slot) {format!("bitcast<u32>(atomicLoad(&{at}))")} else if page.atomic {
                    format!("atomicLoad(&{at})")
                } else {
                    at
                };
                writeln!(shader, "case {}u: {{return {load};}}", page.slot).unwrap();
            }
            shader.push_str("default: {return 0u;} } }\n");
        }
        shader.push_str("fn vork_page_write(a:vec2<u32>,v:u32) {switch a.x {\n");
        for page in self.pages.iter().filter(|page| page.writable) {
            let at = format!("vork_storage_{}[a.y]", page.binding);
            let store = if page.atomic && self.float_pages.contains(&page.slot) {format!("atomicStore(&{at},bitcast<f32>(v))")} else if page.atomic {
                format!("atomicStore(&{at},v)")
            } else {
                format!("{at}=v")
            };
            writeln!(shader, "case {}u: {{{store};}}", page.slot).unwrap();
        }
        shader.push_str("default: {} } }\n");
        use vork_slang::registry::{LOOP_EXHAUSTED, LOOP_SITE_WORD, LOOP_SITE_SIM_COMPARE, LOOP_SITE_SIM_FLOAT_ADD, SIM_ATOMIC_ATTEMPTS};
        writeln!(shader,"@group(0) @binding({error_binding}) var<storage,read_write> vork_errors:array<atomic<u32>>;").unwrap();
        let (compare_visit, add_visit) = if vork_slang::registry::LOOP_CENSUS_ENABLED != 0 {
            let base = vork_slang::registry::LOOP_CENSUS_BASE;
            writeln!(shader,"fn vork_atomic_visit(site:u32,count:u32) {{
                let word={base}u+2u*site;
                atomicMax(&vork_errors[word],count);
                atomicMax(&vork_errors[word+1u],0xfffffffeu-({SIM_ATOMIC_ATTEMPTS}u-count));
            }}
            fn vork_atomic_exhausted(site:u32) {{
                let word={base}u+2u*site;
                atomicMax(&vork_errors[word],{SIM_ATOMIC_ATTEMPTS}u+1u);
                atomicMax(&vork_errors[word+1u],0xffffffffu);
                atomicMax(&vork_errors[0],{LOOP_EXHAUSTED}u);
                atomicMax(&vork_errors[{LOOP_SITE_WORD}],site);
            }}").unwrap();
            (format!("vork_atomic_visit({LOOP_SITE_SIM_COMPARE}u,i+1u);"),
             format!("vork_atomic_visit({LOOP_SITE_SIM_FLOAT_ADD}u,i+1u);"))
        } else {
            writeln!(shader,"fn vork_atomic_exhausted(site:u32) {{atomicMax(&vork_errors[0],{LOOP_EXHAUSTED}u);atomicMax(&vork_errors[{LOOP_SITE_WORD}],site);}}").unwrap();
            (String::new(), String::new())
        };
        shader.push_str(
            "fn vork_page_atomic(a:vec2<u32>,op:u32,v:u32,desired:u32)->u32 {switch a.x {\n",
        );
        for page in self.pages.iter().filter(|page| page.atomic) {
            let at = format!("&vork_storage_{}[a.y]", page.binding);
            if self.float_pages.contains(&page.slot) {
                writeln!(shader,"case {}u: {{return bitcast<u32>(atomicAdd({at},bitcast<f32>(v)));}}",page.slot).unwrap();
                continue;
            }
            writeln!(shader, "case {}u: {{switch op {{", page.slot).unwrap();
            for (code, operation) in ["Add", "Sub", "Min", "Max", "And", "Or", "Xor", "Exchange"]
                .iter()
                .enumerate()
            {
                writeln!(
                    shader,
                    "case {code}u: {{return atomic{operation}({at},v);}}"
                )
                .unwrap();
            }
            writeln!(shader,"case 8u: {{for(var i=0u;i<{SIM_ATOMIC_ATTEMPTS}u;i++) {{{compare_visit}let r=atomicCompareExchangeWeak({at},v,desired); if(r.exchanged || r.old_value!=v) {{return r.old_value;}}}} vork_atomic_exhausted({LOOP_SITE_SIM_COMPARE}u);return v;}}
                default: {{var old=atomicLoad({at}); for(var i=0u;i<{SIM_ATOMIC_ATTEMPTS}u;i++) {{{add_visit}let r=atomicCompareExchangeWeak({at},old,bitcast<u32>(bitcast<f32>(old)+bitcast<f32>(v))); if(r.exchanged) {{return old;}} old=r.old_value;}} vork_atomic_exhausted({LOOP_SITE_SIM_FLOAT_ADD}u);return old;}} }} }}").unwrap();
        }
        shader.push_str("default: {} } return select(0u,0xffffffffu,op==2u); }\n");
        shader
    }

    fn slang(&self) -> String {
        let error_binding = self.error_binding;
        let mut shader = if self.uniform {
            format!(
                "struct VorkLayout {{uint4 rows[{UNIFORM_LAYOUT_RECORDS}];}}; [[vk::binding(2,0)]] ConstantBuffer<VorkLayout> vork_layout;\nuint4 vork_binding_record(uint i) {{return vork_layout.rows[i];}}\n"
            )
        } else {
            "[[vk::binding(2,0)]] StructuredBuffer<uint4> vork_layout;\nuint4 vork_binding_record(uint i) {return vork_layout[i];}\n".into()
        };
        shader.push_str(
            "uint2 vork_binding_address(uint i,uint word) {uint4 range=vork_binding_record(i);\n",
        );
        if self.contiguous {
            let slot = if self.single_slot_per_reader() {
                "0u"
            } else {
                "range.z"
            };
            write!(shader, "return uint2({slot},range.x+word); }}\n").unwrap();
        } else {
            shader.push_str(
                r#"
    if(word<range.w) return uint2(range.z,range.x+word);
    for(uint j=0;j<range.y;++j) {
        uint4 span=vork_binding_record(range.x+j);
        if(word>=span.x && word<span.y) return uint2(span.w,span.z+(word-span.x));
    }
    return uint2(0xffffffffu,0u);
}
"#,
            );
        }
        for page in &self.pages {
            let access = if page.writable { "RW" } else { "" };
            let ty = if page.atomic && self.float_pages.contains(&page.slot) { "Atomic<float>" } else if page.atomic { "Atomic<uint>" } else { "uint" };
            let binding = page.binding;
            writeln!(shader,"[[vk::binding({binding},0)]] {access}StructuredBuffer<{ty}> vork_storage_{binding};").unwrap();
        }
        for reader in ["vork_page_read", "vork_previous_read", "vork_geometry_read"] {
            let column = if reader == "vork_previous_read" { ",uint column" } else { "" };
            writeln!(shader, "uint {reader}(uint2 a{column}) {{switch(a.x) {{").unwrap();
            for page in self.pages.iter().filter(|page| page.reader == reader) {
                if page.atomic && self.float_pages.contains(&page.slot) {
                    writeln!(shader,"case {}: return asuint(vork_storage_{}[a.y].load());",page.slot,page.binding).unwrap();
                    continue;
                }
                let load = if page.atomic { ".load()" } else { "" };
                writeln!(
                    shader,
                    "case {}: return vork_storage_{}[a.y]{load};",
                    page.slot, page.binding
                )
                .unwrap();
            }
            shader.push_str("default: return 0u;} }\n");
        }
        shader.push_str("void vork_page_write(uint2 a,uint v) {switch(a.x) {\n");
        for page in self.pages.iter().filter(|page| page.writable) {
            let store = if page.atomic && self.float_pages.contains(&page.slot) { ".store(asfloat(v))" } else if page.atomic { ".store(v)" } else { "=v" };
            writeln!(
                shader,
                "case {}: vork_storage_{}[a.y]{store};return;",
                page.slot, page.binding
            )
            .unwrap();
        }
        shader.push_str("default: return;} }\n");
        use vork_slang::registry::{LOOP_EXHAUSTED, LOOP_SITE_WORD, LOOP_SITE_SIM_FLOAT_ADD, SIM_ATOMIC_ATTEMPTS};
        writeln!(shader,"[[vk::binding({error_binding},0)]] RWStructuredBuffer<uint> vork_errors;").unwrap();
        let (add_visit, exhaustion) = if vork_slang::registry::LOOP_CENSUS_ENABLED != 0 {
            let word = vork_slang::registry::LOOP_CENSUS_BASE + 2 * LOOP_SITE_SIM_FLOAT_ADD;
            (format!("InterlockedMax(vork_errors[{word}],i+1u); InterlockedMax(vork_errors[{}],0xfffffffeu-({SIM_ATOMIC_ATTEMPTS}u-(i+1u)));",word+1),
             format!("InterlockedMax(vork_errors[{word}],{SIM_ATOMIC_ATTEMPTS}u+1u); InterlockedMax(vork_errors[{}],0xffffffffu);",word+1))
        } else {
            (String::new(),String::new())
        };
        shader.push_str(
            "uint vork_page_atomic(uint2 a,uint op,uint v,uint desired) {switch(a.x) {\n",
        );
        for page in self.pages.iter().filter(|page| page.atomic) {
            let at = format!("vork_storage_{}[a.y]", page.binding);
            if self.float_pages.contains(&page.slot) {
                writeln!(shader,"case {}: return asuint({at}.add(asfloat(v)));",page.slot).unwrap();
                continue;
            }
            writeln!(shader, "case {}: switch(op) {{", page.slot).unwrap();
            for (code, method) in vork_slang::COMPUTE_ATOMICS[..8].iter().enumerate() {
                writeln!(shader, "case {code}: return {at}.{method}(v);").unwrap();
            }
            writeln!(shader,"case 8: return {at}.compareExchange(v,desired); default: {{uint old={at}.load(); for(uint i=0;i<{SIM_ATOMIC_ATTEMPTS}u;i++) {{{add_visit}uint prior={at}.compareExchange(old,asuint(asfloat(old)+asfloat(v))); if(prior==old) return old; old=prior;}} {exhaustion}InterlockedMax(vork_errors[0],{LOOP_EXHAUSTED}u); InterlockedMax(vork_errors[{LOOP_SITE_WORD}],{LOOP_SITE_SIM_FLOAT_ADD}u); return old; }} }}").unwrap();
        }
        shader.push_str("default: return op==2u ? 0xffffffffu : 0u;} }\n");
        shader
    }
}
