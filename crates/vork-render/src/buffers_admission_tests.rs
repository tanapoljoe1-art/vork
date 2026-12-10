    #[test]
    fn point_expansion_is_checked_without_allocating_it() {
        let mut total = 0;
        let error = super::admit_point_triangle_instances(50_000 * crate::points::triangles_per_point(12, vork_scene::v2::PointShape::Sphere).unwrap(),
            20_000, &mut total).unwrap_err();
        assert!(error.to_string().contains("reduce geometry density or instance count"));
        let mut total = 0;
        super::admit_point_triangle_instances(1_000, 20_000, &mut total).unwrap();
        assert_eq!(total, 20_000_000);
        assert!(super::admit_point_triangle_instances(u64::MAX, 2, &mut total).is_err());
    }

    #[test]
    fn adaptive_computed_million_points_pass_admission() -> anyhow::Result<()> {
        let scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version": 2,
            "buffers": {
                "p": {"type": "vec3", "dims": [1041667, 1, 1]},
                "w": {"type": "f32", "dims": [1041667, 1, 1]},
                "c": {"type": "u32", "dims": [1, 1, 1]}
            },
            "geometry": {
                "cloud": {"topology": "points", "attributes": {"POSITION": "p"}, "widths": "w", "count": "c"}
            },
            "nodes": [
                {"type": "camera", "translation": [0, 0, 4]},
                {"type": "mesh", "name": "cloud_points", "geometry": "cloud"}
            ]
        }))?;
        let buffers = super::SceneBuffers::decode(&scene, std::path::Path::new("."))?;
        let mut sides = std::collections::HashMap::new();
        sides.insert("cloud".to_owned(), 209);
        super::admit_points(&scene, &buffers, &sides)?;
        let template = crate::points::adaptive_template();
        assert_eq!(template.lod_tris, [8, 48, 224, 960, 3968, 16128]);
        assert_eq!(template.rt_idx_count, 144);
        Ok(())
    }

    #[test]
    fn raster_point_sides_are_bounded_independently_of_resolution_and_omit_extreme_nodes_with_warning() -> anyhow::Result<()> {
        use vork_scene::v2::PointShape;
        // fold-like 2,200-point cloud: even with huge raw projected sides (140 or 394 at high res),
        // bounded sides stay constant and expanded vertex count stays well below 500k (~40 MB, not 2.3 GB).
        let fold_low = super::bounded_raster_point_sides(140, PointShape::Sphere, 2_200, 1);
        let fold_high = super::bounded_raster_point_sides(394, PointShape::Sphere, 2_200, 1);
        assert_eq!(fold_low, fold_high, "bounded raster sides must not grow with resolution");
        assert!(fold_low <= 20, "2,200-point cloud should stay modest, got {fold_low} sides");
        let fold_verts = 2_200 * crate::points::vertices_per_point(fold_low, PointShape::Sphere)?;
        assert!(fold_verts <= 500_000, "expanded vertices should stay <= 500k, got {fold_verts}");

        // keepers-light-like 60,000-point cloud with raw 394 sides: caps to 8 sides (2.88M tris,
        // 8.64M indices << u32::MAX) so raster installs and draws it instead of refusing.
        let spindrift = super::bounded_raster_point_sides(394, PointShape::Sphere, 60_000, 1);
        assert_eq!(spindrift, vork_limits::MIN_RADIAL_SIDES);
        let spindrift_tris = 60_000 * crate::points::triangles_per_point(spindrift, PointShape::Sphere)?;
        assert!(spindrift_tris <= 4_000_000);
        assert!(u32::try_from(spindrift_tris * 3).is_ok());

        // Single hero sphere stays smooth (capped at 64 sides, not unbounded).
        assert_eq!(super::bounded_raster_point_sides(394, PointShape::Sphere, 1, 1), 64);

        // Extreme point cloud that exceeds u32 indices even at the given sides:
        // strict mode refuses with a descriptive error (never bare TryFromIntError);
        // approximate_path_looks mode omits the node so the rest of the scene renders.
        let scene: vork_scene::v2::Scene = vork_scene::v2::from_test_value(serde_json::json!({
            "version": 2,
            "buffers": {
                "p": {"type": "vec3", "dims": [60000, 1, 1]},
                "w": {"type": "f32", "dims": [60000, 1, 1]}
            },
            "geometry": {
                "spindrift": {"topology": "points", "attributes": {"POSITION": "p"}, "widths": "w"}
            },
            "nodes": [
                {"type": "camera", "translation": [0, 0, 4]},
                {"type": "mesh", "name": "spindrift", "geometry": "spindrift"}
            ]
        }))?;
        let buffers = super::SceneBuffers::decode(&scene, std::path::Path::new("."))?;
        let mut raw_sides = std::collections::HashMap::new();
        raw_sides.insert("spindrift".to_owned(), 394);
        let err = super::admit_points_collect(&scene, &buffers, &raw_sides, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("spindrift") && msg.contains("point spheres expand"), "unexpected error: {msg}");
        let omitted = super::admit_points_collect(&scene, &buffers, &raw_sides, true)?;
        assert!(omitted.contains_key(&("spindrift".to_owned(), "spindrift".to_owned())));
        Ok(())
    }
