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

    fn page_for(&self, reader: &str, slot: usize) -> Option<&ComputePage> {
        self.pages.iter().find(|p| p.reader == reader && p.slot == slot)
    }

    fn record_slot(binding_records: &[[u32; 4]], record: usize) -> Option<usize> {
        (record % 2 == 1)
            .then(|| binding_records.get(record).map(|r| r[2] as usize))
            .flatten()
    }

    fn direct_load_expr(&self, page: &ComputePage, record: usize, word: &str) -> String {
        let at = format!("vork_storage_{}[vork_layout[{record}u].x + ({word})]", page.binding);
        if page.atomic && self.float_pages.contains(&page.slot) {
            format!("bitcast<u32>(atomicLoad(&{at}))")
        } else if page.atomic {
            format!("atomicLoad(&{at})")
        } else {
            at
        }
    }

    fn direct_store_stmt(&self, page: &ComputePage, record: usize, word: &str, value: &str) -> String {
        let at = format!("vork_storage_{}[vork_layout[{record}u].x + ({word})]", page.binding);
        if page.atomic && self.float_pages.contains(&page.slot) {
            format!("atomicStore(&{at}, bitcast<f32>({value}));")
        } else if page.atomic {
            format!("atomicStore(&{at}, ({value}));")
        } else {
            format!("{at} = ({value});")
        }
    }

    fn emit_atomic_error_helpers(&self, shader: &mut String) -> (String, String) {
        use vork_slang::registry::{LOOP_EXHAUSTED, LOOP_SITE_WORD, LOOP_SITE_SIM_COMPARE, LOOP_SITE_SIM_FLOAT_ADD, SIM_ATOMIC_ATTEMPTS};
        let error_binding = self.error_binding;
        writeln!(shader,"@group(0) @binding({error_binding}) var<storage,read_write> vork_errors:array<atomic<u32>>;").unwrap();
        if vork_slang::registry::LOOP_CENSUS_ENABLED != 0 {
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
        }
    }

    fn emit_atomic_op_switch(shader: &mut String, at: &str, compare_visit: &str, add_visit: &str) {
        use vork_slang::registry::{LOOP_SITE_SIM_COMPARE, LOOP_SITE_SIM_FLOAT_ADD, SIM_ATOMIC_ATTEMPTS};
        shader.push_str("switch op {\n");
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
            default: {{var old=atomicLoad({at}); for(var i=0u;i<{SIM_ATOMIC_ATTEMPTS}u;i++) {{{add_visit}let r=atomicCompareExchangeWeak({at},old,bitcast<u32>(bitcast<f32>(old)+bitcast<f32>(v))); if(r.exchanged) {{return old;}} old=r.old_value;}} vork_atomic_exhausted({LOOP_SITE_SIM_FLOAT_ADD}u);return old;}} }}").unwrap();
    }

    fn link_wgsl(&self, body: &str, binding_records: &[[u32; 4]]) -> String {
        if !self.contiguous || binding_records.is_empty() {
            let mut out = String::with_capacity(body.len() + 2048);
            out.push_str(body);
            out.push_str(&self.wgsl(binding_records));
            return out;
        }
        // Specialize contiguous literal-record storage accesses directly to
        // vork_storage_{binding}[vork_layout[record].x + word], eliminating
        // vork_binding_address, const slot arrays, and per-access page switches.
        // Any call that does not match falls back to the general provider helpers.
        let mut used_atomic_slots = BTreeSet::new();
        let rewritten = self.specialize_contiguous_wgsl(body, binding_records, &mut used_atomic_slots);
        let need_addr = rewritten.contains("vork_binding_address(");
        let need_read = rewritten.contains("vork_page_read(");
        let need_prev = rewritten.contains("vork_previous_read(");
        let need_geom = rewritten.contains("vork_geometry_read(");
        let need_write = rewritten.contains("vork_page_write(");
        let need_atomic = rewritten.contains("vork_page_atomic(");
        let need_error_helpers = need_atomic || !used_atomic_slots.is_empty();

        let mut shader = rewritten;
        if self.uniform {
            writeln!(
                shader,
                "@group(0) @binding(2) var<uniform> vork_layout:array<vec4<u32>,{UNIFORM_LAYOUT_RECORDS}>;"
            ).unwrap();
        } else {
            shader.push_str("@group(0) @binding(2) var<storage,read> vork_layout:array<vec4<u32>>;\n");
        }
        shader.push_str("fn vork_binding_record(i:u32)->vec4<u32>{return vork_layout[i];}\n");
        if need_addr {
            shader.push_str(
                "fn vork_binding_address(i:u32,word:u32)->vec2<u32> {let range=vork_layout[i];\n",
            );
            if self.single_slot_per_reader() {
                shader.push_str("return vec2(0u,range.x+word);}\n");
            } else {
                let count = binding_records.len() / 2;
                write!(shader, "const slots = array<u32,{count}>(").unwrap();
                for record in binding_records.iter().skip(1).step_by(2) {
                    write!(shader, "{}u,", record[2]).unwrap();
                }
                shader.push_str(");return vec2(slots[i/2u],range.x+word);}\n");
            }
        }
        for page in &self.pages {
            let access = if page.writable { "read_write" } else { "read" };
            let ty = if page.atomic && self.float_pages.contains(&page.slot) { "atomic<f32>" } else if page.atomic { "atomic<u32>" } else { "u32" };
            let binding = page.binding;
            writeln!(shader,"@group(0) @binding({binding}) var<storage,{access}> vork_storage_{binding}:array<{ty}>;").unwrap();
        }
        for (reader, needed) in [
            ("vork_page_read", need_read),
            ("vork_previous_read", need_prev),
            ("vork_geometry_read", need_geom),
        ] {
            if !needed { continue; }
            let column = if reader == "vork_previous_read" { ",column:u32" } else { "" };
            writeln!(shader, "fn {reader}(a:vec2<u32>{column})->u32 {{ switch a.x {{").unwrap();
            for page in self.pages.iter().filter(|page| page.reader == reader) {
                let at = format!("vork_storage_{}[a.y]", page.binding);
                let load = if page.atomic && self.float_pages.contains(&page.slot) {
                    format!("bitcast<u32>(atomicLoad(&{at}))")
                } else if page.atomic {
                    format!("atomicLoad(&{at})")
                } else {
                    at
                };
                writeln!(shader, "case {}u: {{return {load};}}", page.slot).unwrap();
            }
            shader.push_str("default: {return 0u;} } }\n");
        }
        if need_write {
            shader.push_str("fn vork_page_write(a:vec2<u32>,v:u32) {switch a.x {\n");
            for page in self.pages.iter().filter(|page| page.writable) {
                let at = format!("vork_storage_{}[a.y]", page.binding);
                let store = if page.atomic && self.float_pages.contains(&page.slot) {
                    format!("atomicStore(&{at},bitcast<f32>(v))")
                } else if page.atomic {
                    format!("atomicStore(&{at},v)")
                } else {
                    format!("{at}=v")
                };
                writeln!(shader, "case {}u: {{{store};}}", page.slot).unwrap();
            }
            shader.push_str("default: {} } }\n");
        }
        if need_error_helpers {
            let (compare_visit, add_visit) = self.emit_atomic_error_helpers(&mut shader);
            for &slot in &used_atomic_slots {
                if let Some(page) = self.pages.iter().find(|p| p.atomic && p.slot == slot) {
                    let at = format!("&vork_storage_{}[index]", page.binding);
                    writeln!(shader, "fn vork_page_atomic_slot_{slot}(index:u32,op:u32,v:u32,desired:u32)->u32 {{").unwrap();
                    Self::emit_atomic_op_switch(&mut shader, &at, &compare_visit, &add_visit);
                    shader.push_str("}\n");
                }
            }
            if need_atomic {
                shader.push_str(
                    "fn vork_page_atomic(a:vec2<u32>,op:u32,v:u32,desired:u32)->u32 {switch a.x {\n",
                );
                for page in self.pages.iter().filter(|page| page.atomic) {
                    let at = format!("&vork_storage_{}[a.y]", page.binding);
                    if self.float_pages.contains(&page.slot) {
                        writeln!(shader,"case {}u: {{return bitcast<u32>(atomicAdd({at},bitcast<f32>(v)));}}",page.slot).unwrap();
                        continue;
                    }
                    writeln!(shader, "case {}u: {{", page.slot).unwrap();
                    Self::emit_atomic_op_switch(&mut shader, &at, &compare_visit, &add_visit);
                    shader.push_str("}\n");
                }
                shader.push_str("default: {} } return select(0u,0xffffffffu,op==2u); }\n");
            }
        }
        shader
    }

    fn specialize_contiguous_wgsl(
        &self,
        body: &str,
        binding_records: &[[u32; 4]],
        used_atomic_slots: &mut BTreeSet<usize>,
    ) -> String {
        let fns = parse_wgsl_top_level_fns(body);
        let mut addr_fns: BTreeMap<&str, (usize, usize, usize)> = BTreeMap::new();
        for f in &fns {
            if let Some(record) = parse_addr_wrapper(body, f) {
                addr_fns.insert(f.name, (record, f.start, f.end));
            }
        }
        // Rewrite load/store wrapper functions that call a known address wrapper.
        let mut replacements: Vec<(usize, usize, String)> = Vec::new();
        for f in &fns {
            if let Some((reader, addr_name, param)) = parse_load_wrapper(body, f)
                && let Some(&(record, _, _)) = addr_fns.get(addr_name)
                && let Some(slot) = Self::record_slot(binding_records, record)
                && let Some(page) = self.page_for(reader, slot)
            {
                let expr = self.direct_load_expr(page, record, param);
                replacements.push((f.body_open + 1, f.body_close, format!("\n    return {expr};\n")));
            } else if let Some((addr_name, p_word, p_val)) = parse_store_wrapper(body, f)
                && let Some(&(record, _, _)) = addr_fns.get(addr_name)
                && let Some(slot) = Self::record_slot(binding_records, record)
                && let Some(page) = self.page_for("vork_page_read", slot)
                && page.writable
            {
                let stmt = self.direct_store_stmt(page, record, p_word, p_val);
                replacements.push((f.body_open + 1, f.body_close, format!("\n    {stmt}\n")));
            }
        }
        let mut text = apply_span_replacements(body, replacements);
        // Rewrite inline vork_page_write(vork_binding_address(u32(R), word), val);
        text = rewrite_direct_writes(&text, |record, word, val| {
            let slot = Self::record_slot(binding_records, record)?;
            let page = self.page_for("vork_page_read", slot)?;
            page.writable.then(|| self.direct_store_stmt(page, record, word, val))
        });
        // Rewrite inline vork_page_atomic(vork_binding_address(u32(R), word), op, val, desired)
        text = rewrite_direct_atomics(&text, |record, word, op, val, desired| {
            let slot = Self::record_slot(binding_records, record)?;
            let page = self.page_for("vork_page_read", slot)?;
            if !page.atomic { return None; }
            if self.float_pages.contains(&page.slot) {
                let at = format!("&vork_storage_{}[vork_layout[{record}u].x + ({word})]", page.binding);
                Some(format!("bitcast<u32>(atomicAdd({at}, bitcast<f32>({val})))"))
            } else {
                used_atomic_slots.insert(page.slot);
                Some(format!(
                    "vork_page_atomic_slot_{}(vork_layout[{record}u].x + ({word}), {op}, {val}, {desired})",
                    page.slot
                ))
            }
        });
        // Drop address wrapper definitions that no longer have any callers.
        if !addr_fns.is_empty() {
            let updated_fns = parse_wgsl_top_level_fns(&text);
            let mut drops = Vec::new();
            for f in &updated_fns {
                if addr_fns.contains_key(f.name) && count_ident_occurrences(&text, f.name) <= 1 {
                    let mut end = f.end;
                    if text.as_bytes().get(end) == Some(&b'\n') { end += 1; }
                    drops.push((f.start, end, String::new()));
                }
            }
            if !drops.is_empty() {
                text = apply_span_replacements(&text, drops);
            }
        }
        text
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

    fn slang(&self, allow_float_atomics: bool) -> String {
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
            let float_atomic = allow_float_atomics && page.atomic && self.float_pages.contains(&page.slot);
            let ty = if float_atomic { "Atomic<float>" } else if page.atomic { "Atomic<uint>" } else { "uint" };
            let binding = page.binding;
            writeln!(shader,"[[vk::binding({binding},0)]] {access}StructuredBuffer<{ty}> vork_storage_{binding};").unwrap();
        }
        for reader in ["vork_page_read", "vork_previous_read", "vork_geometry_read"] {
            let column = if reader == "vork_previous_read" { ",uint column" } else { "" };
            writeln!(shader, "uint {reader}(uint2 a{column}) {{switch(a.x) {{").unwrap();
            for page in self.pages.iter().filter(|page| page.reader == reader) {
                if allow_float_atomics && page.atomic && self.float_pages.contains(&page.slot) {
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
            let store = if allow_float_atomics && page.atomic && self.float_pages.contains(&page.slot) { ".store(asfloat(v))" } else if page.atomic { ".store(v)" } else { "=v" };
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
            if allow_float_atomics && self.float_pages.contains(&page.slot) {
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

struct WgslFnSpan<'a> {
    name: &'a str,
    params: &'a str,
    ret: Option<&'a str>,
    start: usize,
    body_open: usize,
    body_close: usize,
    end: usize,
}

fn is_wgsl_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn find_matching_delim(bytes: &[u8], open_idx: usize, open: u8, close: u8) -> Option<usize> {
    if bytes.get(open_idx) != Some(&open) {
        return None;
    }
    let mut depth = 0usize;
    let mut i = open_idx;
    while i < bytes.len() {
        let b = bytes[i];
        if b == open {
            depth += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn strip_outer_parens(mut s: &str) -> &str {
    loop {
        s = s.trim();
        let bytes = s.as_bytes();
        if bytes.first() == Some(&b'(')
            && find_matching_delim(bytes, 0, b'(', b')') == Some(bytes.len() - 1)
        {
            s = &s[1..bytes.len() - 1];
        } else {
            return s;
        }
    }
}

fn split_top_level_args(s: &str) -> Vec<&str> {
    let mut args = Vec::new();
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                args.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() || !args.is_empty() {
        args.push(tail);
    }
    args
}

fn parse_u32_literal(s: &str) -> Option<usize> {
    let s = strip_outer_parens(s);
    if let Some(inner) = s.strip_prefix("u32(").and_then(|t| t.strip_suffix(')')) {
        return strip_outer_parens(inner).strip_suffix('u').unwrap_or(strip_outer_parens(inner)).parse().ok();
    }
    s.strip_suffix('u').unwrap_or(s).parse().ok()
}

fn parse_call<'a>(s: &'a str) -> Option<(&'a str, Vec<&'a str>)> {
    let s = strip_outer_parens(s);
    let open = s.find('(')?;
    let callee = s[..open].trim();
    if callee.is_empty() || !callee.bytes().all(is_wgsl_ident) {
        return None;
    }
    let bytes = s.as_bytes();
    if find_matching_delim(bytes, open, b'(', b')') != Some(bytes.len() - 1) {
        return None;
    }
    Some((callee, split_top_level_args(&s[open + 1..bytes.len() - 1])))
}

fn parse_wgsl_top_level_fns(src: &str) -> Vec<WgslFnSpan<'_>> {
    let bytes = src.as_bytes();
    let mut fns = Vec::new();
    let mut brace_depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'{' {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if b == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if brace_depth == 0
            && src[i..].starts_with("fn")
            && (i == 0 || !is_wgsl_ident(bytes[i - 1]))
            && bytes.get(i + 2).is_some_and(|c| c.is_ascii_whitespace())
        {
            let start = i;
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() { j += 1; }
            let name_start = j;
            while j < bytes.len() && is_wgsl_ident(bytes[j]) { j += 1; }
            let name = &src[name_start..j];
            while j < bytes.len() && bytes[j].is_ascii_whitespace() { j += 1; }
            if !name.is_empty() && bytes.get(j) == Some(&b'(') {
                if let Some(params_close) = find_matching_delim(bytes, j, b'(', b')') {
                    let params = &src[j + 1..params_close];
                    let mut k = params_close + 1;
                    while k < bytes.len() && bytes[k].is_ascii_whitespace() { k += 1; }
                    let ret = if src[k..].starts_with("->") {
                        k += 2;
                        let ret_start = k;
                        while k < bytes.len() && bytes[k] != b'{' { k += 1; }
                        Some(src[ret_start..k].trim())
                    } else {
                        while k < bytes.len() && bytes[k] != b'{' { k += 1; }
                        None
                    };
                    if let Some(body_close) = find_matching_delim(bytes, k, b'{', b'}') {
                        fns.push(WgslFnSpan {
                            name,
                            params,
                            ret,
                            start,
                            body_open: k,
                            body_close,
                            end: body_close + 1,
                        });
                        i = body_close + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    fns
}

fn parse_single_u32_param<'a>(params: &'a str) -> Option<&'a str> {
    let args = split_top_level_args(params);
    if args.len() != 1 { return None; }
    let (name, ty) = args[0].split_once(':')?;
    let name = name.trim();
    (ty.trim() == "u32" && !name.is_empty() && name.bytes().all(is_wgsl_ident)).then_some(name)
}

fn parse_two_u32_params<'a>(params: &'a str) -> Option<(&'a str, &'a str)> {
    let args = split_top_level_args(params);
    if args.len() != 2 { return None; }
    let (n0, t0) = args[0].split_once(':')?;
    let (n1, t1) = args[1].split_once(':')?;
    let (n0, n1) = (n0.trim(), n1.trim());
    (t0.trim() == "u32"
        && t1.trim() == "u32"
        && !n0.is_empty()
        && !n1.is_empty()
        && n0.bytes().all(is_wgsl_ident)
        && n1.bytes().all(is_wgsl_ident))
    .then_some((n0, n1))
}

fn parse_var_init<'a>(stmt: &'a str) -> Option<(&'a str, &'a str)> {
    let rest = stmt
        .trim()
        .strip_prefix("var")
        .or_else(|| stmt.trim().strip_prefix("let"))?;
    if !rest.as_bytes().first().is_some_and(|c| c.is_ascii_whitespace()) {
        return None;
    }
    let (lhs, rhs) = rest.split_once('=')?;
    let name = lhs.split(':').next()?.trim();
    (!name.is_empty() && name.bytes().all(is_wgsl_ident)).then_some((name, rhs.trim()))
}

fn body_statements<'a>(src: &'a str, f: &WgslFnSpan<'a>) -> Vec<&'a str> {
    src[f.body_open + 1..f.body_close]
        .split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_addr_wrapper(src: &str, f: &WgslFnSpan<'_>) -> Option<usize> {
    if f.ret != Some("vec2<u32>") { return None; }
    let param = parse_single_u32_param(f.params)?;
    let stmts = body_statements(src, f);
    let expr = match stmts.as_slice() {
        [s0, s1] => {
            let (var_name, rhs) = parse_var_init(s0)?;
            let ret_expr = strip_outer_parens(s1.strip_prefix("return")?.trim());
            if ret_expr != var_name { return None; }
            rhs
        }
        [s0] => s0.strip_prefix("return")?.trim(),
        _ => return None,
    };
    let (callee, args) = parse_call(expr)?;
    if callee != "vork_binding_address" || args.len() != 2 { return None; }
    if strip_outer_parens(args[1]) != param { return None; }
    parse_u32_literal(args[0])
}

fn parse_load_wrapper<'a>(src: &'a str, f: &WgslFnSpan<'a>) -> Option<(&'a str, &'a str, &'a str)> {
    if f.ret != Some("u32") { return None; }
    let param = parse_single_u32_param(f.params)?;
    let stmts = body_statements(src, f);
    if stmts.len() != 3 { return None; }
    let (t1, rhs1) = parse_var_init(stmts[0])?;
    let (addr_callee, addr_args) = parse_call(rhs1)?;
    if addr_args.len() != 1 || strip_outer_parens(addr_args[0]) != param { return None; }
    let (t2, rhs2) = parse_var_init(stmts[1])?;
    let (reader, read_args) = parse_call(rhs2)?;
    let valid_reader = match reader {
        "vork_page_read" | "vork_geometry_read" => read_args.len() == 1,
        "vork_previous_read" => read_args.len() == 2,
        _ => false,
    };
    if !valid_reader || strip_outer_parens(read_args[0]) != t1 { return None; }
    let ret_expr = strip_outer_parens(stmts[2].strip_prefix("return")?.trim());
    (ret_expr == t2).then_some((reader, addr_callee, param))
}

fn parse_store_wrapper<'a>(src: &'a str, f: &WgslFnSpan<'a>) -> Option<(&'a str, &'a str, &'a str)> {
    if f.ret.is_some() { return None; }
    let (p_word, p_val) = parse_two_u32_params(f.params)?;
    let stmts = body_statements(src, f);
    let (s0, s1) = match stmts.as_slice() {
        [s0, s1] => (*s0, *s1),
        [s0, s1, s2] if *s2 == "return" => (*s0, *s1),
        _ => return None,
    };
    let (t1, rhs1) = parse_var_init(s0)?;
    let (addr_callee, addr_args) = parse_call(rhs1)?;
    if addr_args.len() != 1 || strip_outer_parens(addr_args[0]) != p_word { return None; }
    let (writer, write_args) = parse_call(s1)?;
    if writer != "vork_page_write" || write_args.len() != 2 { return None; }
    if strip_outer_parens(write_args[0]) != t1 || strip_outer_parens(write_args[1]) != p_val {
        return None;
    }
    Some((addr_callee, p_word, p_val))
}

fn apply_span_replacements(src: &str, mut replacements: Vec<(usize, usize, String)>) -> String {
    if replacements.is_empty() {
        return src.to_owned();
    }
    replacements.sort_by_key(|(start, _, _)| *start);
    let mut out = String::with_capacity(src.len());
    let mut cursor = 0usize;
    for (start, end, text) in replacements {
        if start < cursor { continue; }
        out.push_str(&src[cursor..start]);
        out.push_str(&text);
        cursor = end;
    }
    out.push_str(&src[cursor..]);
    out
}

fn rewrite_direct_writes(
    src: &str,
    mut build: impl FnMut(usize, &str, &str) -> Option<String>,
) -> String {
    let needle = "vork_page_write(";
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut cursor = 0usize;
    while let Some(rel) = src[cursor..].find(needle) {
        let start = cursor + rel;
        if start > 0 && is_wgsl_ident(bytes[start - 1]) {
            out.push_str(&src[cursor..start + needle.len()]);
            cursor = start + needle.len();
            continue;
        }
        let open = start + needle.len() - 1;
        if let Some(close) = find_matching_delim(bytes, open, b'(', b')') {
            let mut stmt_end = close + 1;
            while stmt_end < bytes.len() && bytes[stmt_end].is_ascii_whitespace() { stmt_end += 1; }
            if bytes.get(stmt_end) == Some(&b';') {
                let args = split_top_level_args(&src[open + 1..close]);
                if args.len() == 2
                    && let Some((callee, addr_args)) = parse_call(args[0])
                    && callee == "vork_binding_address"
                    && addr_args.len() == 2
                    && let Some(record) = parse_u32_literal(addr_args[0])
                    && let Some(replacement) = build(record, strip_outer_parens(addr_args[1]), strip_outer_parens(args[1]))
                {
                    out.push_str(&src[cursor..start]);
                    out.push_str(&replacement);
                    cursor = stmt_end + 1;
                    continue;
                }
            }
        }
        out.push_str(&src[cursor..start + needle.len()]);
        cursor = start + needle.len();
    }
    out.push_str(&src[cursor..]);
    out
}

fn rewrite_direct_atomics(
    src: &str,
    mut build: impl FnMut(usize, &str, &str, &str, &str) -> Option<String>,
) -> String {
    let needle = "vork_page_atomic(";
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut cursor = 0usize;
    while let Some(rel) = src[cursor..].find(needle) {
        let start = cursor + rel;
        if start > 0 && is_wgsl_ident(bytes[start - 1]) {
            out.push_str(&src[cursor..start + needle.len()]);
            cursor = start + needle.len();
            continue;
        }
        let open = start + needle.len() - 1;
        if let Some(close) = find_matching_delim(bytes, open, b'(', b')') {
            let args = split_top_level_args(&src[open + 1..close]);
            if args.len() == 4
                && let Some((callee, addr_args)) = parse_call(args[0])
                && callee == "vork_binding_address"
                && addr_args.len() == 2
                && let Some(record) = parse_u32_literal(addr_args[0])
                && let Some(replacement) = build(
                    record,
                    strip_outer_parens(addr_args[1]),
                    strip_outer_parens(args[1]),
                    strip_outer_parens(args[2]),
                    strip_outer_parens(args[3]),
                )
            {
                out.push_str(&src[cursor..start]);
                out.push_str(&replacement);
                cursor = close + 1;
                continue;
            }
        }
        out.push_str(&src[cursor..start + needle.len()]);
        cursor = start + needle.len();
    }
    out.push_str(&src[cursor..]);
    out
}

fn count_ident_occurrences(src: &str, ident: &str) -> usize {
    let bytes = src.as_bytes();
    let mut count = 0usize;
    let mut cursor = 0usize;
    while let Some(rel) = src[cursor..].find(ident) {
        let start = cursor + rel;
        let end = start + ident.len();
        let left_ok = start == 0 || !is_wgsl_ident(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_wgsl_ident(bytes[end]);
        if left_ok && right_ok {
            count += 1;
        }
        cursor = end;
    }
    count
}
