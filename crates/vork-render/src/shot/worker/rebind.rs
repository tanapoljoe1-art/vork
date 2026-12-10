//! A privately editable surface record can change owner when its last binding moves
//! to a previously unused finish. Draws and ray instances keep the same record.
use super::*;

pub(super) struct Rebind {
    previous: String,
    replacement: String,
}

fn replace_local(node: &mut Node, from: &str, to: &str) {
    if let NodeKind::Asset { nodes, .. } = &mut node.kind {
        for name in nodes
            .values_mut()
            .flat_map(|node| node.materials.values_mut())
        {
            if name == from {
                *name = to.to_owned();
            }
        }
    }
    for child in &mut node.children {
        replace_local(child, from, to);
    }
}

/// Resolve the authored change address through the normalized node tree.
fn local_slot<'a>(scene: &'a Scene, parts: &[serde_json::Value]) -> Option<&'a str> {
    let [address @ .., imported_nodes, imported_node, materials, selector] = parts else {
        return None;
    };
    if imported_nodes != "nodes" || materials != "materials" {
        return None;
    }
    let mut nodes = scene.nodes.as_slice();
    let mut field = "nodes";
    let mut address = address;
    loop {
        let [list, key, children @ ..] = address else {
            return None;
        };
        if list != field {
            return None;
        }
        let node = if let Some(index) = key.as_u64() {
            nodes.get(usize::try_from(index).ok()?)?
        } else {
            let name = key.as_str()?;
            nodes.iter().find(|node| node.name == name)?
        };
        if children.is_empty() {
            let NodeKind::Asset { nodes, .. } = &node.kind else {
                return None;
            };
            return nodes.get(imported_node.as_str()?)?
                .materials.get(selector.as_str()?).map(String::as_str);
        }
        nodes = &node.children;
        field = "children";
        address = children;
    }
}

fn node_uses(nodes: &[Node], from: &str, to: &str, uses: &mut [usize; 2]) {
    for node in nodes {
        let count = |name: &String| {
            uses[0] += usize::from(name == from);
            uses[1] += usize::from(name == to);
        };
        match &node.kind {
            NodeKind::Mesh { materials, .. } => materials.iter().for_each(count),
            NodeKind::Asset { materials, nodes, .. } => {
                vork_scene::AssetNodeOverrides::material_names(materials, nodes).for_each(count);
            }
            NodeKind::Camera { material, .. } => material.iter().for_each(count),
            NodeKind::Light { material, medium, .. } => material.iter().chain(medium).for_each(count),
            _ => {}
        }
        node_uses(&node.children, from, to, uses);
    }
}

impl Rebind {
    pub(super) fn plan(
        world: &InstalledScene,
        before: &Scene,
        next: &Scene,
        paths: &[serde_json::Value],
    ) -> Result<Option<Updates>> {
        let [change] = paths else { return Ok(None) };
        let Some(parts) = change.as_array() else {
            return Ok(None);
        };
        let (Some(from), Some(to)) = (local_slot(before, parts), local_slot(next, parts)) else {
            return Ok(None);
        };
        // Installation's editable record proves the old finish is live. With
        // exactly one typed reference, every use of that record comes from this
        // slot (which can cover several primitives, such as with a wildcard).
        let mut uses = [0, 0];
        node_uses(&before.nodes, from, to, &mut uses);
        if uses != [1, 0]
            || world.editable_bindings.contains_key(to)
            || !matches!(
                world.editable_bindings.get(from),
                Some((_, crate::materials::BindingSignature::OpenPbr(_), _, _))
            )
        {
            return Ok(None);
        }
        let (Some(old), Some(new)) = (before.materials.get(from), next.materials.get(to)) else {
            return Ok(None);
        };
        let mut equivalent = old.clone();
        equivalent.inputs.clone_from(&new.inputs);
        if &equivalent != new
            || before.materials.get(to) != Some(new)
            || next.materials.get(from) != Some(old)
            || world.edit_animated_inputs.contains_key(to)
            || world
                .scene
                .materials
                .get(from)
                .is_none_or(|m| m.inputs != old.inputs)
            || world
                .scene
                .materials
                .get(to)
                .is_none_or(|m| m.inputs != new.inputs)
        {
            return Ok(None);
        }
        // Restore the old record's owner for the value planner. It proves that the
        // remaining normalized changes are valid on this installation.
        let mut values = next.clone();
        for node in &mut values.nodes {
            replace_local(node, to, from);
        }
        values.materials.insert(from.to_owned(), equivalent);
        let ValueEdit::Write(mut update) = world.plan_values(before, &values, false)? else {
            return Ok(None);
        };
        for binding in &mut update.bindings {
            if binding.name == from {
                binding.name = to.to_owned();
            }
        }
        update.rebind = Some(Self {
            previous: from.to_owned(),
            replacement: to.to_owned(),
        });
        Ok(Some(update))
    }

    pub(super) fn rename_warning(&self, notices: &mut crate::warnings::Notices, next: &Scene, is_path: bool) {
        use crate::warnings::WarningSource;
        notices.rebind_warnings(
            &WarningSource::OpenPbr(self.previous.clone()),
            WarningSource::OpenPbr(self.replacement.clone()),
            || crate::materials::openpbr_warnings(next, &self.replacement, &Default::default(), is_path),
        );
    }

    pub(super) fn publish(self, world: &mut InstalledScene) {
        let record = world
            .editable_bindings
            .remove(&self.previous)
            .expect("planned private surface record");
        world
            .editable_bindings
            .insert(self.replacement.clone(), record);
        for node in &mut world.scene.nodes {
            replace_local(node, &self.previous, &self.replacement);
        }
        for node in &mut world.nodes {
            replace_local(&mut node.node, &self.previous, &self.replacement);
        }
    }
}
