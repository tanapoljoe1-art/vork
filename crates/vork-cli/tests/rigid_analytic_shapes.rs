mod support;

#[test]
#[ignore = "requires a supported GPU and pinned Slang"]
fn analytic_cylinders_and_capsules_roll_and_stack_cleanly() {
    let test = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/rigid_analytic_shapes.py");
    assert!(std::process::Command::new("python3")
        .arg(test)
        .env("VORK_BIN", support::binary())
        .status()
        .expect("run analytic shapes check")
        .success());
}
