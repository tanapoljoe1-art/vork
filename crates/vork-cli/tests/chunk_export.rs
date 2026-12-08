#![cfg(target_os = "linux")]

mod support;

use std::process::Command;

fn run(cases: &[&str]) -> anyhow::Result<()> {
    let out = tempfile::tempdir()?;
    for case in cases {
        let status = Command::new("python3")
            .args(["tests/chunk_export.py", case, "--binary"])
            .arg(support::binary())
            .arg("--out")
            .arg(out.path())
            .env(
                "VORK_GPU",
                std::env::var_os("VORK_GPU").unwrap_or_else(|| "cpu".into()),
            )
            .status()?;
        anyhow::ensure!(status.success(), "chunk_export.py {case} failed: {status}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan and FFmpeg"]
fn chunk_publication() -> anyhow::Result<()> {
    run(&["first", "second", "mix", "publication"])
}

#[test]
#[ignore = "requires Vulkan and FFmpeg"]
fn chunk_audio_remix() -> anyhow::Result<()> {
    run(&[
        "first",
        "second",
        "scene",
        "asset",
        "override",
        "mix",
        "other-mix",
        "full",
        "full-repeat",
        "old-full",
        "changed-sound-picture",
        "check",
        "buffered-gain",
    ])
}

#[test]
#[ignore = "requires Vulkan, Slang and FFmpeg"]
fn chunk_programs() -> anyhow::Result<()> {
    run(&[
        "program-first",
        "program-second",
        "program-root",
        "program-import",
        "program-mix",
        "program-missing",
        "check-programs",
    ])
}

#[test]
#[ignore = "requires Vulkan, Slang and FFmpeg"]
fn chunk_fog() -> anyhow::Result<()> {
    run(&[
        "fog-first",
        "fog-second",
        "fog-density",
        "fog-camera",
        "fog-mix",
        "check-fog",
    ])
}

#[test]
#[ignore = "requires Vulkan, Slang and FFmpeg"]
fn chunk_screen() -> anyhow::Result<()> {
    run(&[
        "screen-first",
        "screen-second",
        "screen-full",
        "screen-key",
        "screen-font",
        "screen-missing",
        "check-screen",
    ])
}

#[test]
#[ignore = "requires Vulkan, Slang and FFmpeg"]
fn chunk_session() -> anyhow::Result<()> {
    run(&["session-ranges"])
}

#[test]
#[ignore = "requires Vulkan, Slang and FFmpeg"]
fn smoke_ranges() -> anyhow::Result<()> {
    run(&["smoke"])
}

#[test]
#[ignore = "requires Vulkan, Slang and FFmpeg"]
fn rigid_ranges() -> anyhow::Result<()> {
    run(&["rigid"])
}
