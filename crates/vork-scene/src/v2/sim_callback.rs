//! Trusted library contracts for scheduled simulation callbacks.
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::borrow::Cow;

#[derive(Debug, PartialEq, Eq)]
pub struct HookContract {
    pub name: &'static str,
    pub slot: &'static str,
    pub signature: &'static str,
    pub outputs: &'static [&'static str],
    pub adapter: &'static str,
    pub context: Option<&'static HookContext>,
    pub diagnostic: HookDiagnostic,
}

/// An adapter may prepend shared declarations and use the tiled dispatch wrapper.
#[derive(Debug, PartialEq, Eq)]
pub struct HookContext {
    pub source: &'static str,
    pub define_if_bound: &'static [(&'static str, &'static str)],
    pub tile_binding: &'static str,
}

#[derive(Debug, PartialEq, Eq)]
pub struct HookDiagnostic {
    pub fields: [&'static str; 3],
    pub fix: &'static str,
    pub invalid: &'static str,
    pub unavailable: &'static str,
}

const LIBRARIES: &[&[HookContract]] = include!("../../../../libraries/sim/hooks.rs");

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SimCallback(&'static HookContract);

impl std::fmt::Debug for SimCallback {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.0.name)
    }
}

impl SimCallback {
    pub fn named(name: &str) -> Option<Self> {
        LIBRARIES
            .iter()
            .flat_map(|hooks| hooks.iter())
            .find(|hook| hook.name == name)
            .map(Self)
    }

    pub fn contract(self) -> &'static HookContract {
        self.0
    }

    pub fn is_diagnostic_code(code: &str) -> bool {
        LIBRARIES
            .iter()
            .flat_map(|hooks| hooks.iter())
            .any(|hook| hook.diagnostic.invalid == code || hook.diagnostic.unavailable == code)
    }

    pub(super) fn writes_binding(self, alias: &str) -> bool {
        alias
            .strip_prefix("__vork_sim_")
            .is_some_and(|slot| self.0.outputs.contains(&slot))
    }
}

impl Serialize for SimCallback {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0.name)
    }
}

impl<'de> Deserialize<'de> for SimCallback {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = Cow::<'de, str>::deserialize(deserializer)?;
        Self::named(&name).ok_or_else(|| {
            serde::de::Error::custom(format!("unknown simulation callback {name:?}"))
        })
    }
}

impl JsonSchema for SimCallback {
    fn schema_name() -> Cow<'static, str> {
        "SimCallback".into()
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        let names: Vec<_> = LIBRARIES
            .iter()
            .flat_map(|hooks| hooks.iter().map(|hook| hook.name))
            .collect();
        json_schema!({"type": "string", "enum": names})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn registered_hooks_round_trip_and_restrict_writes_to_reserved_outputs() {
        let mut names = BTreeSet::new();
        for hook in LIBRARIES.iter().flat_map(|hooks| hooks.iter()) {
            assert!(names.insert(hook.name), "duplicate hook {}", hook.name);
            let json = serde_json::json!(hook.name);
            let role: SimCallback = serde_json::from_value(json.clone()).unwrap();
            assert_eq!(serde_json::to_value(role).unwrap(), json);
            assert!(role.writes_binding("__vork_sim_status"));
            for output in hook.outputs {
                assert!(role.writes_binding(&format!("__vork_sim_{output}")));
                assert!(!role.writes_binding(output));
            }
            assert!(!role.writes_binding("__vork_sim_undeclared"));
        }
        assert!(serde_json::from_value::<SimCallback>(serde_json::json!("unknown")).is_err());
    }
}
