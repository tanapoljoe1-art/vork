use anyhow::{Context, Result};
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct Args {
    /// Read the scene from this file or use - to read the scene from stdin.
    scene: PathBuf,
    /// Supply a JSON list of questions or use - to read stdin.
    questions: String,
    #[arg(long = "set", value_name = "KEY=VALUE", value_parser = crate::setting)]
    set: Vec<(String, serde_json::Value)>,
}

#[derive(Debug)]
pub(crate) struct AskDiagnostic(String);

impl std::fmt::Display for AskDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

pub(crate) fn single_line(error: anyhow::Error) -> anyhow::Error {
    let mut message = crate::output::diagnostic(&error)
        .split_whitespace().collect::<Vec<_>>().join(" ");
    if vork_render::failure::suggests_setup(&error) {
        message.push_str("; run vork setup to check the required tools");
    }
    error.context(AskDiagnostic(message))
}

impl Args {
    pub fn run(&self) -> Result<()> {
        let result = (|| {
            anyhow::ensure!(
                self.scene != std::path::Path::new("-") || self.questions != "-",
                anyhow::anyhow!("ask: supply questions as a JSON argument when reading the scene from stdin")
                    .context(vork_render::failure::FailureKind::Usage)
            );
            let bytes = if self.questions == "-" {
                let mut bytes = Vec::new();
                std::io::Read::read_to_end(&mut std::io::stdin(), &mut bytes)?;
                bytes
            } else {
                self.questions.as_bytes().to_vec()
            };
            let questions = serde_json::from_slice(vork_scene::diagnostics::without_bom(&bytes))
                .context("ask: supply a JSON list directly or use - to read stdin")
                .context(vork_render::failure::FailureKind::Usage)?;
            let call = vork_scene::CallOverrides::resolve(self.set.iter().cloned())
                .context(vork_render::failure::FailureKind::Usage)?;
            anyhow::ensure!(call.settings.is_empty() && call.resolution.is_none() && call.fps.is_none(),
                anyhow::anyhow!("ask --set accepts camera").context(vork_render::failure::FailureKind::Usage));
            vork_render::ask::run(&self.scene, &questions, call.camera.as_deref())
        })()
        .map_err(single_line)?;
        output!("{}", serde_json::to_string(&result)?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::single_line;
    use vork_render::failure::{FailureKind, GpuLost, kind};

    #[test]
    fn single_line_preserves_the_cause_for_classification_and_recovery() {
        for category in [
            FailureKind::InvalidView,
            FailureKind::NoOpenScene,
            FailureKind::Requires3dScene,
            FailureKind::BufferValue,
            FailureKind::Output,
        ] {
            let error = single_line(anyhow::anyhow!("first\nsecond").context(category));
            assert_eq!(kind(&error), Some(category));
            assert!(crate::output::diagnostic(&error).contains("first second"));
        }
        assert!(single_line(anyhow::Error::new(GpuLost)).is::<GpuLost>());
    }
}
