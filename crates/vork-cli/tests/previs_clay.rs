#![cfg(target_os = "linux")]

use std::process::Command;

#[test]
#[ignore = "requires Vulkan and pinned Slang"]
fn shipped_previs_clay_pictures() -> anyhow::Result<()> {
    let status = Command::new("python3")
        .args(["tests/previs_clay.py", "-v"])
        .env("VORK_BIN", env!("CARGO_BIN_EXE_vork"))
        .status()?;
    anyhow::ensure!(status.success(), "previs clay picture checks failed: {status}");
    Ok(())
}
