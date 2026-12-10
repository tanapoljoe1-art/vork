mod support;

#[test]
#[ignore = "requires a supported GPU and pinned Slang"]
fn compound_shapes_and_convex_decomposition_settle_and_carry() {
    let test = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/rigid_compound_shapes.py");
    assert!(std::process::Command::new("python3")
        .arg(test)
        .env("VORK_BIN", support::binary())
        .status()
        .expect("run compound shapes check")
        .success());
}
