//! Filename slots in authored scene JSON, before normalization.
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::LazyLock,
};

#[derive(Deserialize)]
struct ResourceSlots {
    root: Slot,
    defs: BTreeMap<String, Slot>,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct Slot {
    file: bool,
    #[serde(rename = "ref")]
    reference: Option<String>,
    branches: Vec<Slot>,
    key_prefixes: Vec<KeyPrefix>,
    key_values: Vec<KeyValue>,
    properties: BTreeMap<String, Slot>,
    items: Option<Box<Slot>>,
    values: Option<Box<Slot>>,
}

type Pattern = Vec<Option<String>>;

#[derive(Deserialize)]
struct KeyPrefix {
    path: Pattern,
    repeat: bool,
}

#[derive(Deserialize)]
struct KeyValue {
    paths: Vec<Pattern>,
    value: Slot,
}

static RESOURCE_SLOTS: LazyLock<ResourceSlots> = LazyLock::new(|| {
    serde_json::from_str(include_str!("resource_slots.json"))
        .expect("generated scene resource graph")
});

impl Slot {
    fn files<'a>(&self, value: &Value, path: &mut Vec<String>, files: &mut BTreeSet<Vec<String>>) {
        if self.file && value.is_string() {
            files.insert(path.clone());
        }
        if let Some(reference) = &self.reference {
            RESOURCE_SLOTS.defs[reference].files(value, path, files);
        }
        for branch in &self.branches {
            branch.files(value, path, files);
        }
        if let Some(object) = value.as_object() {
            if !self.key_values.is_empty()
                && let (Some(track), Some(keys)) =
                    (value["path"].as_array(), value["keys"].as_array())
                && let Some(slot) = self.track_value(track)
            {
                path.push("keys".into());
                for (index, pair) in keys.iter().enumerate() {
                    if let Some(key) = pair.as_array().and_then(|pair| pair.get(1)) {
                        path.extend([index.to_string(), "1".into()]);
                        slot.files(key, path, files);
                        path.truncate(path.len() - 2);
                    }
                }
                path.pop();
            }
            for (key, child) in object {
                if let Some(slot) = self.properties.get(key) {
                    visit_slot(child, key, slot, path, files);
                }
                if let Some(slot) = &self.values {
                    visit_slot(child, key, slot, path, files);
                }
            }
        } else if let (Some(items), Some(slot)) = (value.as_array(), &self.items) {
            for (index, item) in items.iter().enumerate() {
                visit_slot(item, &index.to_string(), slot, path, files);
            }
        }
    }

    fn track_value(&self, mut path: &[Value]) -> Option<&Slot> {
        let matches = |path: &[Value], pattern: &Pattern| {
            path.len() >= pattern.len()
                && path
                    .iter()
                    .zip(pattern)
                    .all(|(key, name)| name.as_ref().is_none_or(|s| key == s.as_str()))
        };
        for prefix in &self.key_prefixes {
            while matches(path, &prefix.path) {
                path = &path[prefix.path.len()..];
                if !prefix.repeat {
                    break;
                }
            }
        }
        self.key_values
            .iter()
            .find(|entry| {
                entry
                    .paths
                    .iter()
                    .any(|pattern| path.len() == pattern.len() && matches(path, pattern))
            })
            .map(|entry| &entry.value)
    }
}

fn visit_slot(
    value: &Value,
    key: &str,
    slot: &Slot,
    path: &mut Vec<String>,
    files: &mut BTreeSet<Vec<String>>,
) {
    path.push(key.to_owned());
    slot.files(value, path, files);
    path.pop();
}

/// Remap file names in an authored document, including resources in inline animation keys.
pub fn map_authored_resource_paths(
    scene: &mut Value,
    mut map: impl FnMut(&mut String) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let mut files = BTreeSet::new();
    RESOURCE_SLOTS
        .root
        .files(scene, &mut Vec::new(), &mut files);
    for path in files {
        let mut slot = &mut *scene;
        for key in path {
            slot = if slot.is_array() {
                &mut slot[key.parse::<usize>()?]
            } else {
                &mut slot[key]
            };
        }
        let Value::String(file) = slot else {
            unreachable!("resource graph selected a string")
        };
        map(file)?;
    }
    Ok(())
}
