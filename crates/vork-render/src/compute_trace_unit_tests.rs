mod tests {
    use super::*;

    #[test]
    fn compute_loop_report_compiles_with_only_query_tables() -> Result<()> {
        let tables = compute_trace_tables(None);
        let mut modules: Vec<_> = native::SOURCES.iter().copied()
            .filter(|(name, _)| matches!(*name, "loop_bound" | "vork_constants"))
            .collect();
        modules.push(("compute_trace_tables", tables.as_str()));
        modules.push(("report_test", r#"
            import loop_bound;
            [shader("compute")] [numthreads(1,1,1)]
            void report() { loop_report(1u); }
        "#));
        vork_slang::Compiler::discover().compile_modules(
            &modules, "report_test", &[("report", "compute")], COMPUTE_TRACE_ARGS,
        )?;
        Ok(())
    }

    #[test]
    fn compute_trace_metal_msl_matches_wgpu_buffer_slots() -> Result<()> {
        // 3 dense bindings in group 1 (tick=0, offset=1, output=2) => metal slots 2, 3, 4;
        // group 2 tables at 5, 6, 7, 8; group 3 hit buffers argument buffer at 9.
        let dense: std::collections::BTreeMap<u32, usize> = [(0, 0), (1, 1), (3, 2)].into_iter().collect();
        let raw_header = concat!(
            "struct VorkTick { uint frame; float time; float dt; uint reserved; };\n",
            "[[vk::binding(0,0)]] ConstantBuffer<VorkTick> vork_tick;\n",
            "struct VorkOffset { uint4 value; };\n",
            "[[vk::binding(1,0)]] ConstantBuffer<VorkOffset> vork_offset;\n",
            "[[vk::binding(3,0)]] RWStructuredBuffer<Atomic<uint>> vork_storage_3;\n",
        );
        let header = remap_header_for_metal(raw_header, &dense, 3, 4);
        assert!(header.contains("vork_tick : register(b2);"), "{header}");
        assert!(header.contains("vork_offset : register(b3);"), "{header}");
        assert!(header.contains("vork_storage_3 : register(u4);"), "{header}");

        let tables = compute_trace_tables(Some(2 + dense.len()));
        let mut modules: Vec<(String, String)> = native::SOURCES.iter().map(|(n, s)| ((*n).into(), (*s).into())).collect();
        for (name, mut text) in programs::abi().native_modules() {
            if name == "vork" {
                text = format!("import compute_inputs;\n{}", text.replace("return material_words[index];", "return compute_input(index);"));
            }
            if let Some(module) = modules.iter_mut().find(|m| m.0 == name) {
                *module = (name, text);
            } else {
                modules.push((name, text));
            }
        }
        modules.push(("compute_trace_tables".into(), tables));
        modules.push(("compute_inputs".into(), "public uint compute_input(uint i){return 0u;}".into()));
        modules.push(("compute_query_provider".into(), PROVIDER.into()));
        modules.push(("compute_query_main".into(), format!(
            r#"
import compute_query_provider;
import vork;
{header}
[shader("compute")][numthreads(64,1,1)]
void vork_entry(uint3 id : SV_DispatchThreadID) {{
    if (id.x >= vork_offset.value.w) return;
    TraceHit h = trace(float3(0., 1., 0.), float3(0., -1., 0.), 0., 5., 255u, 10u);
    uint old = vork_storage_3[id.x].load();
    vork_storage_3[id.x].compareExchange(old, asuint(asfloat(old) + h.distance + vork_tick.dt));
}}
"#
        )));
        let module_refs: Vec<_> = modules.iter().map(|(n, s)| (n.as_str(), s.as_str())).collect();
        let (_, target, flags) = forward_variant::METAL_TARGET;
        let args: Vec<&str> = ["-target", target, "-O2", "-matrix-layout-row-major", "-DVORK_COMPUTE_TRACE_TABLES"]
            .into_iter()
            .chain(flags.iter().copied())
            .collect();
        let code = vork_slang::Compiler::discover().compile_modules(
            &module_refs, "compute_query_main", &[("vork_entry", "compute")], &args,
        )?;
        let msl = std::str::from_utf8(&code)?;
        // Verify entry point signature maps all 10 buffer slots 0..=9 sequentially for Metal.
        let sig_start = msl.find("[[kernel]] void vork_entry(").expect("vork_entry kernel signature");
        let sig_end = msl[sig_start..].find("\n{").expect("signature opening brace") + sig_start;
        let sig = &msl[sig_start..sig_end];
        for slot in [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9] {
            assert!(
                sig.contains(&format!("[[buffer({slot})]]")),
                "expected [[buffer({slot})]] in Metal signature:\n{sig}"
            );
        }
        Ok(())
    }
}
