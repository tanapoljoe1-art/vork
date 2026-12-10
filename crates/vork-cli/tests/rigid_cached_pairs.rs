mod support;

use vork_scene::libraries::{RIGID_RECIPE, compute_program, rigid_receipt};

fn run_stages(script: &str, stages: &[&str]) {
    // Supply the registered stage sources directly so each fixture can bind
    // synthetic snapshots without a rigid solver record replacing its buffers.
    let mut recipe: serde_json::Value = serde_json::from_str(RIGID_RECIPE).unwrap();
    for &stage in stages {
        let source = compute_program(&format!("sim/rigid_{stage}")).unwrap();
        recipe["programs"][stage]["source"] = source.into();
    }
    recipe["receipt"] = serde_json::json!({
        "words": rigid_receipt::WORK_WORDS, "merges": rigid_receipt::MERGES,
        "exhausted": rigid_receipt::EXHAUSTED_SWEEPS,
    });
    let work = tempfile::tempdir().unwrap();
    let recipe_path = work.path().join("recipe.json");
    serde_json::to_writer(std::fs::File::create(&recipe_path).unwrap(), &recipe).unwrap();
    let test = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(script);
    assert!(std::process::Command::new("python3")
        .arg(test)
        .arg(recipe_path)
        .env("VORK_BIN", support::binary())
        .status()
        .expect("run rigid stage check")
        .success());
}

#[test]
#[ignore = "requires a supported GPU and pinned Slang"]
fn rigid_stages_agree_on_cached_pairs_after_row_moves() {
    run_stages("rigid_cached_pairs.py", &["convex_axes", "advance_limit", "prepare_contacts", "wake_changes"]);
}

#[test]
#[ignore = "requires a supported GPU and pinned Slang"]
fn exhaustion_counts_only_final_island_trajectories() {
    run_stages("rigid_clock_replay.py", &["clock"]);
}

#[test]
#[ignore = "requires a supported GPU and pinned Slang"]
fn multi_sweep_shutter_turns_land_on_committed_rotation() {
    run_stages("rigid_shutter_turn.py", &["advance_pose"]);
}
