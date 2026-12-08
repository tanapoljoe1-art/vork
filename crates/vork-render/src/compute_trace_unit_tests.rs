mod tests {
    use super::*;

    #[test]
    fn compute_loop_report_compiles_with_only_query_tables() -> Result<()> {
        let mut modules: Vec<_> = native::SOURCES.iter().copied()
            .filter(|(name, _)| matches!(*name, "loop_bound" | "vork_constants"))
            .collect();
        modules.push(("compute_trace_tables", TABLES));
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
}
