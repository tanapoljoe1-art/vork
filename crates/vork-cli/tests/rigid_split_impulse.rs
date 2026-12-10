mod support;

#[test]
#[ignore = "requires a supported GPU and pinned Slang"]
fn split_impulse_eliminates_baumgarte_velocity_across_512_pair_threshold_and_joints() {
    let test = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/rigid_split_impulse.py");
    assert!(std::process::Command::new("python3")
        .arg(test)
        .env("VORK_BIN", support::binary())
        .status()
        .expect("run split impulse check")
        .success());
}
