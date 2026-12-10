//! Release admission belongs to the reader and public documentation, independent of profiles.
use serde_json::Value;
use std::path::Path;

struct Feature {
    name: &'static str,
    guidance: &'static str,
    members: &'static [&'static str],
    /// Report each explicitly authored use as a document-relative path.
    uses: fn(&Value, &mut Vec<String>),
    /// Remove the corresponding members from the authored schema before deriving documents.
    omit: fn(&mut Value),
}

pub const OPEN_FLOOR_STOCK_FIRE: &str = "sim/smoke.open_floor_stock_fire";

pub const DENSE_SMOKE_COLLIDERS: &str = "sim/smoke.dense_colliders";

const HELD_BACK: &[Feature] = &[
    Feature {
        name: "stock fire with an open floor boundary",
        guidance: " Leave boundary at its default (closed floor) or close y_min, or add a floor collider.",
        members: &[OPEN_FLOOR_STOCK_FIRE],
        // The smoke builder checks the decoded option combination, including defaults.
        uses: |_, _| {},
        omit: |_| {},
    },
    Feature {
        name: "dense smoke collision meshes",
        guidance: " Use a simpler closed collision proxy or refine the smoke grid around the mesh.",
        members: &[DENSE_SMOKE_COLLIDERS],
        uses: |_, _| {},
        omit: |_| {},
    },
    #[cfg(vork_switch_fixture)]
    FIXTURE,
];

#[cfg(any(test, vork_switch_fixture))]
const FIXTURE: Feature = Feature {
    name: "editor schema fixture",
    guidance: "",
    members: &["scene.$schema"],
    uses: |value, paths| {
        if value.get("$schema").is_some() {
            paths.push("/$schema".into());
        }
    },
    omit: |schema| {
        schema["properties"].as_object_mut().unwrap().remove("$schema");
    },
};

#[cfg(any(test, feature = "test-support"))]
std::thread_local! {
    static OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Restores the previous override on the thread that created the guard.
///
/// ```compile_fail,E0277
/// let guard = vork_scene::v2::experimental::override_for_test(true);
/// std::thread::scope(|scope| {
///     scope.spawn(move || drop(guard));
/// });
/// ```
#[cfg(any(test, feature = "test-support"))]
pub struct OverrideGuard {
    previous: Option<bool>,
    thread_affinity: std::marker::PhantomData<*const ()>,
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for OverrideGuard {
    fn drop(&mut self) {
        OVERRIDE.with(|slot| slot.set(self.previous));
    }
}

/// Override release admission on the current thread until the returned guard drops.
#[cfg(any(test, feature = "test-support"))]
pub fn override_for_test(enabled: bool) -> OverrideGuard {
    let previous = OVERRIDE.with(|slot| slot.replace(Some(enabled)));
    OverrideGuard {
        previous,
        thread_affinity: std::marker::PhantomData,
    }
}

fn enabled() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(value) = OVERRIDE.with(std::cell::Cell::get) {
        return value;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VORK_EXPERIMENTAL").is_some_and(|v| v == "1"))
}

pub fn full_help() -> bool {
    !HELD_BACK.is_empty() && enabled()
}

pub(super) fn stable_visible(member: &str) -> bool {
    !HELD_BACK.iter().any(|f| f.members.contains(&member))
}

fn hidden(member: &str) -> Option<&'static Feature> {
    HELD_BACK.iter().find(|f| f.members.contains(&member)).filter(|_| !enabled())
}

pub fn visible(member: &str) -> bool {
    hidden(member).is_none()
}

/// Admission for members recognized after decoding, including program inputs supplied by a session.
pub fn admit_member(member: &str, location: &str) -> anyhow::Result<()> {
    if let Some(feature) = hidden(member) {
        anyhow::bail!("{}", refusal(feature, location));
    }
    Ok(())
}

fn release_version() -> &'static str {
    let version = env!("CARGO_PKG_VERSION");
    version.split('-').next().unwrap_or(version)
}

fn refusal(feature: &Feature, location: &str) -> String {
    format!(
        "{location} uses {}, held back from {}.{} Set VORK_EXPERIMENTAL=1 and retry.",
        feature.name,
        release_version(),
        feature.guidance,
    )
}

pub(super) fn stable_schema(mut schema: Value) -> Value {
    for feature in HELD_BACK {
        (feature.omit)(&mut schema);
    }
    schema
}

pub fn admit(value: &Value, file: Option<&Path>) -> anyhow::Result<()> {
    if HELD_BACK.is_empty() || enabled() {
        return Ok(());
    }
    check(HELD_BACK, value, file)
}

fn check(features: &[Feature], value: &Value, file: Option<&Path>) -> anyhow::Result<()> {
    let mut errors = Vec::new();
    let source = file.map_or_else(|| "scene".into(), |p| p.display().to_string());
    for feature in features {
        let mut locations = Vec::new();
        (feature.uses)(value, &mut locations);
        for location in locations {
            errors.push(refusal(feature, &format!("{source}{location}")));
        }
    }
    anyhow::ensure!(errors.is_empty(), "{}", errors.join("\n"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_presence_and_public_schema_agree() {
        let schema = super::super::schema::authored_schema().to_value();
        let mut stable = schema.clone();
        (FIXTURE.omit)(&mut stable);
        assert!(schema["properties"].get("$schema").is_some());
        assert!(stable["properties"].get("$schema").is_none());
        assert!(super::super::schema::reference(&schema).contains("scene.$schema:"));
        assert!(!super::super::schema::reference(&stable).contains("scene.$schema:"));
        check(&[FIXTURE], &serde_json::json!({"version": 2}), None).unwrap();
        let err = check(&[FIXTURE], &serde_json::json!({"$schema": null}), None).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!(
                "scene/$schema uses editor schema fixture, held back from {}. Set VORK_EXPERIMENTAL=1 and retry.",
                release_version(),
            )
        );
    }

    #[test]
    fn override_for_test_is_thread_local_nestable_and_restored_on_drop() {
        {
            let _off = override_for_test(false);
            assert!(!visible(OPEN_FLOOR_STOCK_FIRE));
            assert!(admit_member(OPEN_FLOOR_STOCK_FIRE, "sim/smoke options").is_err());
            {
                let _on = override_for_test(true);
                assert!(visible(OPEN_FLOOR_STOCK_FIRE));
                assert!(visible(DENSE_SMOKE_COLLIDERS));
                admit_member(OPEN_FLOOR_STOCK_FIRE, "sim/smoke options").unwrap();
                admit_member(DENSE_SMOKE_COLLIDERS, "sim/smoke collider admission").unwrap();
                // Another thread does not observe this thread's override.
                let other_override = std::thread::spawn(|| OVERRIDE.with(std::cell::Cell::get))
                    .join()
                    .unwrap();
                assert_eq!(other_override, None);
            }
            // Restored to outer override (false) after inner guard drops.
            assert!(!visible(OPEN_FLOOR_STOCK_FIRE));
            assert!(admit_member(OPEN_FLOOR_STOCK_FIRE, "sim/smoke options").is_err());
        }
        // Restored after panic unwind.
        let _off = override_for_test(false);
        let panicked = std::panic::catch_unwind(|| {
            let _on = override_for_test(true);
            assert!(visible(OPEN_FLOOR_STOCK_FIRE));
            panic!("unwind test");
        });
        assert!(panicked.is_err());
        assert!(!visible(OPEN_FLOOR_STOCK_FIRE));
    }
}
