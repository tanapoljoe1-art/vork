    use super::*;

    fn document(content: &str, extra: serde_json::Value) -> Result<Document> {
        let mut node = serde_json::json!({"name":"title","type":"text","content":content,
            "font":"../vork-std/tests/fonts/LiberationSans-Regular.ttf","font-size":40});
        node.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({
            "version":2,"composition":{"space":"2d"},"nodes":[node]
        }))?)?;
        Document::new(&scene, Path::new(env!("CARGO_MANIFEST_DIR")))
    }

    const FONT_COLLECTION: &str = "../vork-std/tests/fonts/FontCollection.ttc";

    #[test]
    fn font_collection_selects_bold_and_falls_back_to_arabic() -> Result<()> {
        use serde_json::json;
        let bold = document("Collection", json!({"font":"../vork-std/tests/fonts/LiberationSans-Bold.ttf"}))?;
        let collection = document("Collection", json!({
            "content":[{"content":"Collection", "font":FONT_COLLECTION, "font-weight":"bold"}]
        }))?;
        let bold = bold.text_item(&bold.items[0]).unwrap();
        let collection = collection.text_item(&collection.items[0]).unwrap();
        assert_eq!(collection.layout.metrics, bold.layout.metrics);
        let outlines = collection.layout.vector.as_ref().expect("outlined collection face");
        assert!(outlines.code_point_boxes(10).iter().all(Option::is_some));

        let arabic = document("مرحبا", json!({"font":"../vork-std/tests/fonts/NotoSansArabic-Regular.ttf", "direction":"rtl"}))?;
        let collection = document("مرحبا", json!({"font":FONT_COLLECTION, "direction":"rtl"}))?;
        let arabic = arabic.text_item(&arabic.items[0]).unwrap();
        let collection = collection.text_item(&collection.items[0]).unwrap();
        assert!(collection.layout.metrics[0][0] > 0.);
        assert_eq!(collection.layout.metrics, arabic.layout.metrics);
        Ok(())
    }

    #[test]
    fn malformed_selected_collection_face_warns_with_source_and_reason() -> Result<()> {
        use serde_json::json;
        let fixture = include_bytes!("../../vork-std/tests/fonts/FontCollection.ttc");
        let directory = tempfile::tempdir()?;
        for (index, weight, tag, other_weight) in [
            (1, "bold", b"prep", "normal"),
            (0, "normal", b"gasp", "bold"),
        ] {
            let mut bytes = fixture.to_vec();
            let index_offset = 12 + index * 4;
            let face_offset = u32::from_be_bytes(bytes[index_offset..index_offset + 4].try_into()?) as usize;
            let count = u16::from_be_bytes(bytes[face_offset + 4..face_offset + 6].try_into()?) as usize;
            let records = face_offset + 12;
            let table = bytes[records..records + count * 16].chunks_exact_mut(16)
                .find(|record| &record[..4] == tag).expect("optional table in fixture");
            table[8..12].copy_from_slice(&u32::MAX.to_be_bytes());
            let path = directory.path().join(format!("malformed-{index}.ttc"));
            std::fs::write(&path, bytes)?;

            let collector = crate::warnings::Collector::default();
            let _scope = collector.enter();
            let other = document("Collection", json!({"font": &path, "font-weight": other_weight}))?;
            assert!(other.text_item(&other.items[0]).unwrap().layout.vector.is_some());
            assert!(collector.snapshot().is_empty());

            let copy = directory.path().join(format!("copy-{index}.ttc"));
            std::fs::copy(&path, &copy)?;
            let selected = document("Collection", json!({"font": &path, "font-weight": weight}))?;
            let selected_copy = document("Collection", json!({"font": &copy, "font-weight": weight}))?;
            let warnings = collector.snapshot();
            assert_eq!(warnings.len(), 2, "{warnings:?}");
            for (warning, path) in warnings.iter().zip([&path, &copy]) {
                assert_eq!(warning.code, "font_collection_face_invalid");
                assert_eq!(warning.requested["node"], "title");
                let detail = &warning.dropped;
                assert!(detail.contains(&path.display().to_string()), "{detail}");
                assert!(detail.contains(&format!("collection face {index}")), "{detail}");
                assert!(detail.contains("truncated font"), "{detail}");
            }
            for doc in [&selected, &selected_copy] {
                let layout = &doc.text_item(&doc.items[0]).unwrap().layout;
                assert!(layout.vector.is_none());
                assert!(layout.metrics[0][0] > 0.);
            }
        }
        Ok(())
    }

    fn assert_collection_warnings_per_node(extraction_failure: bool, reason: &str) -> Result<()> {
        use serde_json::json;
        let mut bytes = include_bytes!("../../vork-std/tests/fonts/FontCollection.ttc").to_vec();
        let face = u32::from_be_bytes(bytes[16..20].try_into()?) as usize;
        let count = u16::from_be_bytes(bytes[face + 4..face + 6].try_into()?) as usize;
        let records = face + 12;
        let tag = if extraction_failure { b"prep" } else { b"GPOS" };
        let table = bytes[records..records + count * 16].chunks_exact_mut(16)
            .find(|record| &record[..4] == tag).expect("table in bold fixture face");
        if extraction_failure {
            table[8..12].copy_from_slice(&u32::MAX.to_be_bytes());
        } else {
            let offset = u32::from_be_bytes(table[8..12].try_into()?) as usize;
            bytes[offset..offset + 4].copy_from_slice(&[0, 2, 0, 0]);
        }
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("malformed.ttc");
        std::fs::write(&path, bytes)?;

        let node = |name, content| json!({
            "name": name, "type": "text", "content": content, "font": path,
            "font-size": 40, "font-weight": "bold",
        });
        let collector = crate::warnings::Collector::default();
        let _scope = collector.enter();
        let doc = emoji_doc(json!([
            node("first", "Collection"),
            node("second", "Collection"),
            node("different_layout", "CollectionCollection"),
        ]), json!([]))?;
        let layouts: Vec<_> = doc.items.iter().map(|item| &doc.text_item(item).unwrap().layout).collect();
        assert!(Arc::ptr_eq(layouts[0], layouts[1]));
        assert!(!Arc::ptr_eq(layouts[0], layouts[2]));
        assert!(layouts.iter().all(|layout| layout.vector.is_none() && layout.metrics[0][0] > 0.));

        let warnings = collector.snapshot();
        assert_eq!(warnings.len(), 3, "{warnings:?}");
        for (warning, name) in warnings.iter().zip(["first", "second", "different_layout"]) {
            assert_eq!(warning.code, "font_collection_face_invalid");
            assert_eq!(warning.requested["node"], name);
            for detail in [path.to_str().unwrap(), "collection face 1", reason] {
                assert!(warning.dropped.contains(detail), "{warning:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn collection_extraction_failure_warns_for_each_node() -> Result<()> {
        assert_collection_warnings_per_node(true, "truncated font")
    }

    #[test]
    fn collection_vector_parse_failure_warns_for_each_node() -> Result<()> {
        assert_collection_warnings_per_node(false, "Unsupported GSUB/GPOS table version 2.0")
    }

    #[test]
    fn font_collection_missing_style_names_available_faces() -> Result<()> {
        let collector = crate::warnings::Collector::default();
        let _scope = collector.enter();
        let doc = document("Collection", serde_json::json!({"font":FONT_COLLECTION, "font-style":"italic"}))?;
        let warnings = collector.snapshot();
        assert!(doc.text_item(&doc.items[0]).unwrap().layout.metrics[0][0] > 0.);
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].code, "font_collection_face_unavailable");
        for name in ["Vork Fixture Sans Regular", "Vork Fixture Sans Bold", "Vork Fixture Arabic Regular"] {
            assert!(warnings[0].dropped.contains(name), "{:?}", warnings[0].dropped);
        }
        Ok(())
    }

    #[test]
    fn blank_lines_keep_base_typography_and_source_indices() -> Result<()> {
        use serde_json::json;
        let node = |name: &str, content: serde_json::Value| json!({
            "name":name, "type":"text", "content":content,
            "font":"../vork-std/tests/fonts/LiberationSans-Regular.ttf",
            "font-size":80, "line-height":1, "white-space":"pre-line"
        });
        let doc = emoji_doc(json!([
            node("blank", json!("\nH\n\nH\n")),
            node("control", json!([
                {"content":"H","fill":"transparent"}, {"content":"\nH\n"},
                {"content":"H","fill":"transparent"}, {"content":"\nH\n"},
                {"content":"H","fill":"transparent"}
            ]))
        ]), json!([]))?;
        let blank = doc.text_item(&doc.items[0]).unwrap();
        let control = doc.text_item(&doc.items[1]).unwrap();
        assert_eq!(blank.layout.metrics.len(), 5);
        assert_eq!(blank.layout.height, control.layout.height);
        for (blank, control) in blank.layout.metrics.iter().zip(&control.layout.metrics) {
            assert_eq!(blank[1], control[1], "each line has the same baseline");
        }
        assert_eq!(blank.code_points, 6);
        assert_eq!(blank.units[&TextUnit::Glyphs], [vec![1], vec![4]]);
        assert_eq!(blank.units[&TextUnit::Lines], [vec![], vec![1], vec![], vec![4], vec![]]);
        Ok(())
    }

    fn check_whitespace_positions(
        mode: &str, align: &str, width: f64, expected: &[(f64, f64)], lines: usize,
    ) -> Result<()> {
        use serde_json::json;
        let control = document("X", json!({"line-height":1}))?;
        let text = control.text_item(&control.items[0]).unwrap();
        let ink = text.layout.vector.as_ref().unwrap().code_point_boxes(1)[0].unwrap();
        let doc = document("  X  X\tX             X\n\n X  \n", json!({
            "line-height":1,"white-space":mode,"text-align":align,"width":width
        }))?;
        let text = doc.text_item(&doc.items[0]).unwrap();
        let points = text.layout.vector.as_ref().unwrap().code_point_boxes(text.code_points);
        let glyphs: Vec<_> = points.iter().flatten().collect();
        assert_eq!(text.layout.metrics.len(), lines, "{mode}");
        assert_eq!(glyphs.len(), expected.len(), "{mode}");
        for (glyph, &(x, row)) in glyphs.iter().zip(expected) {
            let offset = (glyph[0] - ink[0], glyph[1] - ink[1]);
            assert!((offset.0 - x).abs() < 0.01, "{mode}: {offset:?} expected x={x}");
            assert!((offset.1 - row * 40.).abs() < 0.01, "{mode}: {offset:?} expected row {row}");
        }
        Ok(())
    }

    // Liberation Sans advances at 40 px, from the font's 2048-unit em.
    const X: f64 = 1366. * 40. / 2048.;
    const SPACE: f64 = 569. * 40. / 2048.;

    #[test]
    fn pre_preserves_spaces_tabs_and_hard_lines_with_no_wrap() -> Result<()> {
        check_whitespace_positions("pre", "left", 210., &[
            (2. * SPACE, 0.), (X + 4. * SPACE, 0.), (16. * SPACE, 0.),
            (X + 29. * SPACE, 0.), (SPACE, 2.),
        ], 3)
    }

    #[test]
    fn pre_wrap_preserves_spaces_and_tabs_and_hangs_at_soft_breaks() -> Result<()> {
        let shift = 210. - X - 16. * SPACE;
        check_whitespace_positions("pre-wrap", "right", 210., &[
            (shift + 2. * SPACE, 0.), (shift + X + 4. * SPACE, 0.), (210. - X, 0.),
            (210. - X, 1.), (210. - X - 2. * SPACE, 3.),
        ], 4)
    }

    #[test]
    fn existing_white_space_modes_keep_their_glyph_positions() -> Result<()> {
        let step = X + SPACE;
        check_whitespace_positions("normal", "left", 110., &[
            (0., 0.), (step, 0.), (2. * step, 0.), (0., 1.), (step, 1.),
        ], 2)?;
        check_whitespace_positions("nowrap", "left", 110., &[
            (0., 0.), (step, 0.), (2. * step, 0.), (3. * step, 0.), (4. * step, 0.),
        ], 1)?;
        check_whitespace_positions("pre-line", "left", 110., &[
            (0., 0.), (step, 0.), (2. * step, 0.), (0., 1.), (0., 3.),
        ], 5)
    }

    #[test]
    fn css_tabs_use_the_block_font_and_skip_stops_closer_than_half_a_ch() -> Result<()> {
        use serde_json::json;
        for (tab_size, tab_end) in [(json!(8), 8. * SPACE), (json!("55px"), 110.), (json!(0), 2. * X)] {
            let doc = document("", json!({
                "white-space":"pre","tab-size":tab_size,
                "content":[{"content":"X\t","font-size":80},{"content":"X"}]
            }))?;
            let text = doc.text_item(&doc.items[0]).unwrap();
            let boxes = text.layout.vector.as_ref().unwrap().code_point_boxes(text.code_points);
            let control = document("X", json!({}))?;
            let control = control.text_item(&control.items[0]).unwrap();
            let ink = control.layout.vector.as_ref().unwrap().code_point_boxes(1)[0].unwrap();
            assert!((boxes[2].unwrap()[0] - ink[0] - tab_end).abs() < 0.01, "{tab_size}: {boxes:?}");
            assert_eq!(text.units[&TextUnit::Lines], [vec![0,1,2]]);
        }
        Ok(())
    }

    const WIDE: &str = "../moda-text/tests/fonts/colour/Wide.ttf";
    const NARROW: &str = "../moda-text/tests/fonts/colour/Narrow.ttf";
    const EMOJI: &str = "../moda-text/tests/fonts/colour/Emoji.ttf";

    fn emoji_doc(nodes: serde_json::Value, animation: serde_json::Value) -> Result<Document> {
        let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({
            "version":2, "composition":{"space":"2d"}, "nodes":nodes, "animation":animation
        }))?)?;
        Document::new(&scene, Path::new(env!("CARGO_MANIFEST_DIR")))
    }

    fn emoji_ops(doc: &Document, scale: f64) -> Result<Vec<moda_text::vector::VectorEmoji>> {
        let frame = doc.snapshot(&vork_time::Request::Numeric(0.))?;
        let mut emojis = Vec::new();
        for draw in frame.batches() {
            if let Some(batch) = doc.fonts.build(draw, 0., [0., 0., 2048., 2048.], scale, None)? {
                emojis.extend(batch.vector.as_ref().unwrap().emojis.iter().cloned());
            }
        }
        Ok(emojis)
    }

    #[test]
    fn emoji_font_order_follows_each_node_and_run_into_the_raster() -> Result<()> {
        use serde_json::json;
        for (first, second, advances, colours) in [
            (WIDE, NARROW, [64.,32.], [[255,0,0],[0,0,255]]),
            (NARROW, WIDE, [32.,64.], [[0,0,255],[255,0,0]]),
        ] {
            let doc = emoji_doc(json!([
                {"type":"text","name":"one","font":[first,second],"font-size":64,"content":"✅","stroke":"black","stroke-width":3},
                {"type":"text","name":"two","font":[second,first],"font-size":64,"content":"✅","stroke":"black","stroke-width":3},
                {"type":"text","name":"runs","font":first,"font-size":64,"content":[
                    {"font":[first,second],"content":"✅"},{"font":[second,first],"content":"✅"}]}
            ]), json!([]))?;
            for (item, width) in doc.items.iter().zip([advances[0], advances[1], advances.iter().sum()]) {
                assert_eq!(doc.text_item(item).unwrap().layout.metrics[0][0], width);
            }
            let ops = emoji_ops(&doc, 1.)?;
            let engine = doc.fonts.host.canvas_engine();
            let strokes: Vec<_> = ops.iter().filter(|op| op.effect.is_some())
                .map(|op| op.image(engine).unwrap().width).collect();
            assert_eq!(strokes.len(), 2);
            assert_eq!(strokes[0].cmp(&strokes[1]), advances[0].partial_cmp(&advances[1]).unwrap());
            let fills: Vec<_> = ops.iter().filter(|op| op.effect.is_none()).collect();
            assert_eq!(fills.len(), 4);
            for (op, rgb) in fills.iter().zip(colours.into_iter().cycle()) {
                let run = op.shaped.as_ref().unwrap();
                let cell = doc.fonts.host.canvas_engine().emoji_raster(run, op.ppem).unwrap();
                let opaque = cell.image.rgba.chunks_exact(4).find(|p| p[3] >= 250).unwrap();
                assert!(opaque[..3].iter().zip(rgb).all(|(c, expected)| c.abs_diff(expected) <= 3));
            }
        }
        Ok(())
    }

    #[test]
    fn retained_emoji_records_keep_the_selected_face_across_scale_changes() -> Result<()> {
        use serde_json::json;
        let doc = emoji_doc(json!([{
            "type":"text","name":"title","font":WIDE,"font-size":64,
            "content":[{"content":"✅","font":WIDE},{"content":"✅","font":NARROW}]
        }]), json!([{"tracks":[{"path":["nodes","title","scale"],
            "keys":[[0,[1,1,1]],[1,[3,1,1]]]}]}]))?;
        let mut face_ids = None;
        for (time, ppem) in [(0., 64), (1., 192), (0., 64)] {
            let frame = doc.snapshot(&vork_time::Request::Numeric(time))?;
            let plan = doc.plan_snapshot(&frame, &[])?;
            let mut ids = Vec::new();
            for item in &plan.items {
                let moda_engine::seams::DrawItem::Text(batch) = item else { continue };
                let vector = batch.vector.as_ref().unwrap();
                assert!(vector.uniform_padding.is_none());
                for op in &batch.ops {
                    let moda_text::ops::TextOpPipeline::Emoji { emoji } = op.pipeline else { continue };
                    let draw = &vector.emojis[emoji as usize];
                    assert_eq!(draw.ppem, ppem);
                    let run = draw.shaped.as_ref().unwrap();
                    ids.push((run.id, run.advance_em));
                }
            }
            assert_eq!(ids.len(), 2);
            assert_ne!(ids[0].0, ids[1].0);
            assert_eq!([ids[0].1, ids[1].1], [1., 0.5]);
            assert_eq!(&ids, face_ids.get_or_insert_with(|| ids.clone()));
        }
        Ok(())
    }

    #[test]
    fn emoji_base_fill_is_emitted_once_across_fill_and_stroke_passes() -> Result<()> {
        use serde_json::json;
        let doc = emoji_doc(json!([{
            "type":"text","name":"title","font":WIDE,"font-size":64,"content":"✅🟥",
            "fill":"green","stroke":"black","stroke-width":3
        }]), json!([{"tracks":[{"path":["nodes","title","glyphs",1,"fill"],"keys":[[0,"red"]]}]}]))?;
        let frame = doc.snapshot(&vork_time::Request::Numeric(0.))?;
        assert!(frame.batches().count() >= 3);
        let mut base = Vec::new();
        let mut strokes = Vec::new();
        for draw in frame.batches() {
            let mut draw = draw.clone();
            Arc::make_mut(&mut draw.spec).opacity = 0.5;
            if let Some(batch) = doc.fonts.build(&draw, 0., [0.,0.,512.,512.], 1., None)? {
                for glyph in &batch.vector.as_ref().unwrap().emojis {
                    if glyph.effect.is_some() { strokes.push(glyph.cluster.clone()); }
                    else { base.push((glyph.cluster.clone(), glyph.opacity)); }
                }
            }
        }
        base.sort_by(|a,b| a.0.cmp(&b.0));
        strokes.sort();
        assert_eq!(base, [("✅".into(), 0.5), ("🟥".into(), 0.5)]);
        assert_eq!(strokes, ["✅", "🟥"]);
        Ok(())
    }

    #[test]
    fn emoji_ink_owns_the_query_and_unit_pivot_at_independent_raster_scales() -> Result<()> {
        use serde_json::json;
        let node = json!([{"type":"text","name":"title","font":WIDE,"font-size":100,"content":"✅"}]);
        let rest = emoji_doc(node.clone(), json!([]))?;
        let text = rest.text_item(&rest.items[0]).unwrap();
        let ink = text.layout.vector.as_ref().unwrap().code_point_boxes(1)[0].unwrap();
        let baseline = text.layout.metrics[0][1];
        for (got, expected) in ink.into_iter().zip([10.,baseline-60.,80.,baseline]) {
            assert!((got - expected).abs() <= 1., "{ink:?}, baseline {baseline}");
        }
        let bounds = rest.measure("title", "node", "bounds", &vork_time::Request::Numeric(0.),
            &mut rest.bounds_batch(["title"].into_iter()))?;
        for (value, expected) in bounds.as_array().unwrap().iter().flat_map(|xy| xy.as_array().unwrap()).zip(ink) {
            assert!((value.as_f64().unwrap() - expected).abs() < 0.01, "queried {bounds}, ink {ink:?}");
        }
        let normal = emoji_ops(&rest, 1.)?.remove(0);
        let zoomed = emoji_ops(&rest, 4.)?.remove(0);
        let engine = rest.fonts.host.canvas_engine();
        let normal_image = engine.emoji_raster(normal.shaped.as_ref().unwrap(), normal.ppem).unwrap();
        let zoomed_image = engine.emoji_raster(zoomed.shaped.as_ref().unwrap(), zoomed.ppem).unwrap();
        assert!(zoomed_image.image.width >= 3 * normal_image.image.width);
        assert!(f64::from(normal.corners[0]) < ink[0]);
        let moving = emoji_doc(node, json!([{"tracks":[
            {"path":["nodes","title","glyphs",0,"scale"], "keys":[[0,[2,2,1]]]}
        ]}]))?;
        let moved = emoji_ops(&moving, 1.)?.remove(0);
        let cx = (ink[0] + ink[2]) / 2.;
        let cy = (ink[1] + ink[3]) / 2.;
        for (before, after) in normal.corners.chunks_exact(2).zip(moved.corners.chunks_exact(2)) {
            assert!((f64::from(after[0]) - (2.*f64::from(before[0])-cx)).abs() <= 2.);
            assert!((f64::from(after[1]) - (2.*f64::from(before[1])-cy)).abs() <= 2.);
        }
        Ok(())
    }

    #[test]
    fn emoji_nonpack_sequences_and_positioned_colour_glyphs() -> Result<()> {
        use serde_json::json;
        let tag = "🏴\u{e0078}\u{e007f}";
        // The first font has the bare flag. Only the second covers the tag sequence.
        let ordered = emoji_doc(json!([{"type":"text","name":"title","font":[NARROW,WIDE],
            "font-size":100,"content":tag}]), json!([]))?;
        let ordered_ops = emoji_ops(&ordered, 1.)?;
        assert_eq!(ordered_ops[0].shaped.as_ref().unwrap().advance_em, 1.);
        for cluster in ["🇽🇽", tag, "✅‍🟥"] {
            let doc = emoji_doc(json!([{"type":"text","name":"title","font":WIDE,"font-size":100,
                "content":cluster}]), json!([]))?;
            let ops = emoji_ops(&doc, 1.)?;
            assert_eq!(ops.len(), 1);
            let glyph = &ops[0];
            assert_eq!(glyph.cluster, cluster);
            let run = glyph.shaped.as_ref().unwrap();
            let [x0,y0,x1,y1] = run.ink_em;
            if cluster == "✅‍🟥" {
                // Two marks, positioned by GPOS. Their ink extends beyond one em.
                assert!((run.advance_em - 1.875).abs() < 0.001, "{run:?}");
                assert!((x1 - x0 - 1.575).abs() < 0.02, "{run:?}");
            } else {
                // The custom flag ligature is half as tall as the bare flag.
                assert!((y1 - y0 - 0.3).abs() < 0.02, "{run:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn text_shadows_have_a_capable_owner() -> Result<()> {
        for (content, font) in [("مرحبا", "NotoSansArabic-Regular.ttf"), ("AB", "LiberationSans-Regular.ttf")] {
            let doc = document(content, serde_json::json!({
                "font": format!("../vork-std/tests/fonts/{font}"), "filter":"drop-shadow(8px 4px 0px red)"
            }))?;
            let frame = doc.snapshot(&vork_time::Request::Numeric(0.))?;
            let nodes = doc.items.iter().map(|item| &item.node).collect::<Vec<_>>();
            let lowered = crate::canvas_draw::document(&doc.page, &nodes, &frame.values)?;
            // Vector and raster text alike: the group's captured picture casts the shadow, from the text's own alpha.
            let owner = lowered["nodes"].as_array().unwrap().iter().find(|n| n["effects"].as_array().is_some_and(|fx| !fx.is_empty())).unwrap();
            assert_eq!(owner["type"], "group", "{content}: {lowered}");
            assert_eq!(owner["effects"][0]["type"], "filter-shadow", "{content}: {lowered}");
        }
        Ok(())
    }

    #[test]
    fn text_units_preserve_unicode_spaces_and_blank_lines() -> Result<()> {
        for content in ["A\u{a0}\u{a0}B", "\u{2007}A\u{202f}", "A\n\nB"] {
            let doc = document(content, serde_json::json!({"white-space":"pre-line"}))?;
            let text = doc.text_item(&doc.items[0]).unwrap();
            assert_eq!(text.code_points, content.chars().count(), "{content:?}");
            assert_eq!(text.units[&TextUnit::Glyphs].len(), v2::unit_ranges(content, TextUnit::Glyphs).len(), "{content:?}");
        }
        Ok(())
    }

    #[test]
    fn preserved_unicode_glyph_targets_reach_the_draw() -> Result<()> {
        let scene = Scene::from_json(&serde_json::to_vec(&serde_json::json!({
            "version":2,"composition":{"space":"2d"},
            "nodes":[{"name":"title","type":"text","content":"A\u{a0}\u{a0}B",
                "font":"../vork-std/tests/fonts/LiberationSans-Regular.ttf","font-size":40}],
            "animation":[{"tracks":[{"path":["nodes","title","glyphs",3,"translation"],"keys":[[0,[30,0,0]]]}]}]
        }))?)?;
        let doc = Document::new(&scene, Path::new(env!("CARGO_MANIFEST_DIR")))?;
        let frame = doc.snapshot(&vork_time::Request::Numeric(0.))?;
        let first = frame.batches().next().unwrap();
        assert_eq!(first.spec.unit_transforms[3].off[0], 30.);
        assert_eq!(first.spec.unit_transforms[2].off[0], 0.);
        Ok(())
    }

    #[test]
    fn sanitized_controls_do_not_lose_the_following_ink_box() -> Result<()> {
        let content = format!("A{}B", "\u{2060}".repeat(16));
        let doc = document(&content, serde_json::json!({}))?;
        let boxes = doc.text_item(&doc.items[0]).unwrap().layout.vector.as_ref().unwrap().code_point_boxes(content.chars().count());
        assert!(boxes[17].is_some(), "B keeps its authored character index after sanitization");
        Ok(())
    }

    #[test]
    fn variable_weight_ink_boxes_use_the_drawn_instance() -> Result<()> {
        let make = |extra: serde_json::Value| {
            let mut node = serde_json::json!({"font":"../moda-text/tests/fonts/NotoSans-WeightSubset.ttf"});
            node.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            document("Hamburgefonts", node)
        };
        let regular = make(serde_json::json!({}))?;
        let heavy = make(serde_json::json!({"font-weight":800}))?;
        let explicit = make(serde_json::json!({"font-variation-settings":"'wght' 800"}))?;
        let boxes = |doc: &Document| doc.text_item(&doc.items[0]).unwrap().layout.vector.as_ref().unwrap().code_point_boxes("Hamburgefonts".chars().count());
        assert_ne!(boxes(&regular), boxes(&heavy));
        assert_eq!(boxes(&heavy), boxes(&explicit));
        Ok(())
    }

    #[test]
    #[ignore = "requires real GPU"]
    fn canvas_renders_colour_emoji_in_the_measured_text() -> Result<()> {
        let renderer = Renderer::new()?;
        let engine = crate::canvas_draw::Engine::new_picture(&renderer, false, v2::WorkingColorSpace::Srgb)?;
        for (cluster, content) in [
            ("🙂", serde_json::json!("A🙂B")),
            ("👨‍👩‍👧‍👦", serde_json::json!("A👨‍👩‍👧‍👦B")),
            ("👍🏽", serde_json::json!("A👍🏽B")),
            ("🇺🇸", serde_json::json!("A🇺🇸B")),
            ("1️⃣", serde_json::json!([{"content":"A1","fill":"black"},{"content":"️⃣B","fill":"white"}])),
            ("©️", serde_json::json!([{"content":"A©","fill":"black"},{"content":"\u{2060}️B","fill":"white"}])),
        ] {
            let doc = document("", serde_json::json!({
                "content": content,
                "font": ["../vork-std/tests/fonts/LiberationSans-Regular.ttf", EMOJI],
            }))?;
            let text = doc.text_item(&doc.items[0]).unwrap();
            let boxes = text.layout.vector.as_ref().unwrap().code_point_boxes(text.code_points);
            let [left, top, right, bottom] = boxes[1].expect("the emoji has a measured box");
            assert!(right > left && bottom > top);
            let frame = doc.snapshot(&vork_time::Request::Numeric(0.))?;
            let texture = engine.render_to_texture(&doc.plan_snapshot(&frame, &[])?)?;
            let (w, h) = (texture.width(), texture.height());
            let rgba = moda_engine::readback::read_texture_rgba(&renderer.device, &renderer.queue, &texture, w, h)?;
            let mut ink = false;
            let mut chromatic = false;
            for y in top.max(0.) as u32..(bottom.ceil() as u32).min(h) {
                for x in left.max(0.) as u32..(right.ceil() as u32).min(w) {
                    let pixel = &rgba[((y * w + x) * 4) as usize..][..4];
                    if pixel[3] > 100 {
                        ink |= pixel[..3].iter().any(|&channel| (20..230).contains(&channel));
                        chromatic |= pixel[..3].iter().max().unwrap() - pixel[..3].iter().min().unwrap() > 20;
                    }
                }
            }
            assert!(ink, "{cluster} has no ink in its box");
            if matches!(cluster, "🙂" | "👍🏽" | "🇺🇸" | "1️⃣") {
                assert!(chromatic, "{cluster} lost its colours");
            }

        }
        Ok(())
    }

    #[test]
    fn text_presentation_across_styled_runs_stays_text() {
        let catalog = moda_text::catalog::Catalog::from_catalog_json(&serde_json::json!({}));
        let paragraphs = moda_text::parser::parse_rich_text_to_paragraphs(
            "<p><span style='color: blue'>A✈</span><span style='color: red'>\u{fe0e}B</span></p>"
        );
        let runs = moda_text::runs::map_paragraphs_to_msdf_runs(&paragraphs, &catalog);
        assert!(runs.iter().all(|run| run.kind == moda_text::runs::RunKind::Text), "{runs:?}");
        assert_eq!(runs.iter().map(|run| run.text.as_str()).collect::<String>(), "A✈B");
        for run in &runs {
            assert_eq!(run.color, if run.text.contains('B') { "red" } else { "blue" });
        }
    }

    #[test]
    fn emoji_classification_ignores_style_boundaries() {
        use moda_text::{emoji::Segment, runs::RunKind};
        let catalog = moda_text::catalog::Catalog::from_catalog_json(&serde_json::json!({}));
        for text in ["A✈\u{fe0e}B", "©\u{fe0f}", "1\u{fe0f}\u{20e3}", "👍🏽", "👩\u{200d}💻", "🇺🇸", "🏴\u{e0067}\u{e0062}\u{e007f}"] {
            let expected = moda_text::emoji::split_text_into_segments(text);
            for split in text.char_indices().skip(1).map(|(i, _)| i) {
                let paragraphs = moda_text::parser::parse_rich_text_to_paragraphs(&format!(
                    "<p><span style='color: blue'>{}</span><span style='color: red'>{}</span></p>",
                    &text[..split], &text[split..]
                ));
                let runs = moda_text::runs::map_paragraphs_to_msdf_runs(&paragraphs, &catalog);
                let mut actual = Vec::new();
                for run in runs {
                    match (run.kind, actual.last_mut()) {
                        (RunKind::Text, Some(Segment::Text(previous))) => previous.push_str(&run.text),
                        (RunKind::Text, _) => actual.push(Segment::Text(run.text)),
                        (RunKind::Emoji, _) => {
                            assert_eq!(run.color, "blue", "emoji uses its base's style");
                            actual.push(Segment::Emoji(run.text));
                        }
                    }
                }
                let mut canonical = Vec::new();
                for segment in &expected {
                    match (segment, canonical.last_mut()) {
                        (Segment::Text(text), Some(Segment::Text(previous))) => previous.push_str(text),
                        _ => canonical.push(segment.clone()),
                    }
                }
                assert_eq!(actual, canonical, "{text:?} split at byte {split}");
            }
        }
    }

    #[test]
    fn missing_glyph_refusal_identifies_character() {
        let error = match document("A \u{10ffff} B", serde_json::json!({})) {
            Ok(_) => panic!("missing glyph must refuse instead of drawing notdef"),
            Err(error) => format!("{error:#}"),
        };
        assert_eq!(error.lines().count(), 1, "{error}");
        for part in ["node \"title\"", "\\u{10ffff}"] {
            assert!(error.contains(part), "{error}");
        }
        assert!(!error.contains("lane"), "{error}");
    }

    #[test]
    fn complex_text_stroke_refuses_without_internal_lane_details() {
        let error = match document("مرحبا", serde_json::json!({
            "font":"../vork-std/tests/fonts/NotoSansArabic-Regular.ttf", "stroke":"red","stroke-width":1
        })) {
            Ok(_) => panic!("complex text strokes are not built"),
            Err(error) => format!("{error:#}"),
        };
        assert!(error.contains("node \"title\""), "{error}");
        assert!(error.contains("not built yet"), "{error}");
        assert_eq!(error.lines().count(), 1, "{error}");
        assert!(!error.contains("Moda") && !error.contains("tier"), "{error}");
    }
