//! Shared thin-film transmission regression helper used by both CLI session
//! tests (`crates/vork-cli/tests/session.rs`) and direct worker tests
//! (`crates/vork-render/tests/worker_refraction_thin_film.rs`).
use std::{path::Path, process::Command};

use serde_json::json;

pub fn read_session_exr(root: &Path, name: &str, pixels: usize) -> Vec<f32> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(root.join(format!("{name}-000000.exr")))
        .args([
            "-frames:v",
            "1",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gbrpf32le",
            "pipe:1",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout.len(), pixels * 3 * 4);
    output
        .stdout
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

pub fn assert_linear_session_rgb(kept: &[f32], fresh: &[f32]) {
    assert_eq!(kept.len(), fresh.len());
    assert!(kept.iter().chain(fresh).all(|value| value.is_finite()));
    let errors = kept.iter().zip(fresh).map(|(a, b)| (a - b).abs());
    let maximum = errors.clone().fold(0., f32::max);
    let rmse = (errors.map(|e| f64::from(e).powi(2)).sum::<f64>() / kept.len() as f64).sqrt();
    assert!(
        maximum <= 0.001 && rmse <= 0.0002,
        "kept vs fresh RGB max-abs {maximum}, RMSE {rmse}"
    );
}

pub fn assert_thin_film_edit(
    field: &str,
    thickness: u32,
    weight: u32,
    coated_value: u32,
    mut render: impl FnMut(usize, &serde_json::Value) -> (Vec<f32>, Vec<f32>),
) {
    // The film and card are hidden from the opaque camera capture.
    let mut doc = json!({
        "version":2, "render":{"resolution":[8,8],"background":[0,0,0]},
        "geometry":{"quad":{"attributes":{"POSITION":{"type":"vec3",
            "data":[[-4,-4,0],[4,-4,0],[4,4,0],[-4,-4,0],[4,4,0],[-4,4,0]]}}}},
        "materials":{
            "pane":{"inputs":{"base_weight":0,"transmission_weight":1,"geometry_thin_walled":true,
                "specular_ior":1,"specular_roughness":0}},
            "rear":{"inputs":{"base_weight":0,"transmission_weight":1,"geometry_thin_walled":true,
                "specular_ior":1.5,"specular_roughness":0,"thin_film_weight":weight,
                "thin_film_ior":2.2,"thin_film_thickness":thickness}},
            "card":{"inputs":{"base_weight":0,"specular_weight":0,"emission_luminance":1}}
        },
        "nodes":[
            {"type":"camera","translation":[0,0,3],"material":{"program":"std/camera",
                "inputs":{"projection":"ortho","ortho_scale":1}}},
            {"type":"mesh","geometry":"quad","materials":["pane"]},
            {"type":"mesh","geometry":"quad","translation":[0,0,-1],"materials":["rear"],"visible_camera":false},
            {"type":"mesh","geometry":"quad","translation":[0,0,-2],"materials":["card"],"visible_camera":false},
            {"type":"light","shape":"environment","energy":0}
        ]
    });
    let mut uncoated: Option<Vec<f32>> = None;
    for (index, value) in [0, coated_value, 0].into_iter().enumerate() {
        doc["materials"]["rear"]["inputs"][field] = json!(value);
        let (kept, fresh) = render(index, &doc);
        assert_linear_session_rgb(&kept, &fresh);
        match (index, &uncoated) {
            (1, Some(bare)) => {
                let changed = kept
                    .iter()
                    .zip(bare)
                    .filter(|(a, b)| (*a - *b).abs() > 0.01)
                    .count();
                assert!(
                    changed >= 64,
                    "the rear coating must visibly affect transmission ({changed} samples)"
                );
            }
            (2, Some(bare)) => assert_linear_session_rgb(&kept, bare),
            _ => {
                assert!(kept.iter().all(|v| *v > 0.65), "uncoated sheets must transmit the card");
                uncoated = Some(kept);
            }
        }
    }
}
