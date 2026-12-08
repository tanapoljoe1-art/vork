mod attribute_source_tests {
    use super::*;
    #[test]
    fn external_material_reader_preserves_geometry_producer_context() -> Result<()> {
        let mut scene:v2::Scene = v2::from_test_value(serde_json::from_str(include_str!("../tests/fixtures/computed-attribute.json"))?)?;
        let sources:Vec<_>=scene.nodes.iter().map(Some).collect();
        assert!(!global_solver_consumers(&scene,&sources).contains("compute_inputs"),
            "a material reader must not erase the geometry producer's predecessor context");
        let mut other=scene.nodes[0].clone();
        other.name="second_producer".into();
        scene.nodes.push(other);
        let sources:Vec<_>=scene.nodes.iter().map(Some).collect();
        assert!(global_solver_consumers(&scene,&sources).contains("compute_inputs"),
            "multiple geometry producers retain the global named namespace");
        Ok(())
    }
}
