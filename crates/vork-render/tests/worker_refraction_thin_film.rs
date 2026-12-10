#[path = "../../test_thin_film.rs"]
mod test_thin_film;

use serde_json::json;
use vork_render::shot::{
    Shot,
    worker::{Reuse, Source, Worker},
};

#[test]
fn warm_raster_ray_refraction_preserves_thin_film_on_the_material_behind_the_pane() {
    if std::env::var("VORK_GPU_TESTS").as_deref() != Ok("1") {
        return;
    }

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    // The CLI's Final profile uses a screen capture. Select the ray provider
    // through the worker's test settings to reach the camera-hidden geometry.
    // Refraction carries the card's emission directly, without diffuse GI.
    let shot = Shot {
        scene: root.join("fresh.json"),
        at: Some("0".parse().unwrap()),
        profile: Some(vork_scene::Profile::load("std/final").unwrap()),
        settings: serde_json::from_value(json!({"samples":128,"denoise":false,"seed":17})).unwrap(),
        test_techniques: serde_json::from_value(json!({"refraction":"ray","fast_gi":null})).unwrap(),
        ..Default::default()
    };
    let mut worker = Worker::new();
    let mut fresh = Worker::new();
    // Zero thickness gives the bare interface while keeping the film capability
    // installed. Both edits must update the existing raster installation.
    test_thin_film::assert_thin_film_edit("thin_film_thickness", 0, 1, 120, |index, doc| {
        std::fs::write(&shot.scene, serde_json::to_vec(doc).unwrap()).unwrap();
        // Drop the reference world between renders. A separate persistent device
        // lets the reference reuse pipelines without reusing the scene.
        fresh.close();
        fresh.open(Source::File(&shot.scene)).unwrap();
        fresh
            .render(Shot {
                out: vec![root.join("fresh-%06d.exr").into()],
                ..shot.clone()
            })
            .unwrap();
        assert_eq!(fresh.installs(), index as u64 + 1);
        let opened = worker
            .open(Source::Document { document: doc.clone(), base: root })
            .unwrap();
        let (receipt, _) = worker
            .render(Shot {
                out: vec![root.join("kept-%06d.exr").into()],
                ..shot.clone()
            })
            .unwrap();
        if index > 0 {
            assert_eq!(opened.reuse, Reuse::Updated);
            assert_eq!(receipt["install_reused"], true);
        }
        (
            test_thin_film::read_session_exr(root, "kept", 64),
            test_thin_film::read_session_exr(root, "fresh", 64),
        )
    });
}
