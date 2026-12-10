//! Which buffers a scene document can write, judged before it loads.
use super::{Geometry, Instances, Program, inline::{definitions, named_references}};
use serde::de::DeserializeOwned;
use serde_json::Value;

/// Whether anything in a scene `document` can write a buffer that `operand`
/// accepts. `operand` sees a buffer slot as authored: a table name, or an
/// inline definition, which loading names by its content.
///
/// The rule is [`super::Scene::writes_buffer`], applied to each candidate
/// writer's own entry: a take on a geometry definition or on a node's
/// instances anywhere in the tree, inline or in a table, and a material whose
/// program is a compute entry of the scene's table. A writer is decoded on
/// its own, so a malformed entry elsewhere cannot refuse; one that names
/// such a buffer but does not decode counts as a writer.
pub fn document_writes(document: &Value, operand: &dyn Fn(&Value) -> bool) -> bool {
    let named = |name: &String| operand(&Value::String(name.clone()));
    let programs = document.get("programs").and_then(Value::as_object);
    let state = document.pointer("/simulation/state").and_then(Value::as_array);
    let simulation_state = |slot: &Value| state.is_some_and(|state| state.contains(slot));
    let mut writes = false;
    definitions("scene", document, &mut |kind, entry| {
        writes = writes || match kind {
            "geometry" if entry.get("take").is_some() => decoded::<Geometry>(entry)
                .map_or_else(|| names_any("geometry", entry, operand), |geometry| geometry.take_destinations().any(named)),
            "node" => entry.get("instances").filter(|instances| instances.get("take").is_some())
                .is_some_and(|instances| decoded::<Instances>(instances).map_or_else(
                    || names_any("node", &serde_json::json!({"instances": instances}), operand),
                    |instances| instances.take_destinations().any(named))),
            "materials" => material_writes(entry, programs, operand, &simulation_state),
            _ => false,
        };
    });
    writes
}

/// A material writes through its program's writable bindings of the operand.
/// The program resolves in the scene's table first; a library material
/// program is a surface, and one that is neither may compute.
fn material_writes(material: &Value, programs: Option<&serde_json::Map<String, Value>>,
    operand: &dyn Fn(&Value) -> bool, simulation_state: &dyn Fn(&Value) -> bool) -> bool {
    let bound: Vec<_> = material.get("inputs").and_then(Value::as_object).into_iter().flatten()
        .filter_map(|(alias, input)| Some((alias, input.get("buffer")?)))
        .filter(|(_, slot)| operand(slot)).collect();
    let program = match material.get("program") {
        _ if bound.is_empty() => return false,
        None => return false,
        Some(Value::String(name)) => match programs.and_then(|table| table.get(name)) {
            Some(program) => program,
            None => return !crate::libraries::material_programs().any(|library| library == name),
        },
        Some(inline) => inline,
    };
    decoded::<Program>(program).is_none_or(|program| program.is_compute()
        && bound.iter().any(|(alias, slot)| program.binding_writes(alias, simulation_state(slot))))
}

fn decoded<T: DeserializeOwned>(entry: &Value) -> Option<T> {
    serde_json::from_value(entry.clone()).ok()
}

/// Whether any buffer slot of an entry that did not decode is the operand's.
fn names_any(kind: &str, entry: &Value, operand: &dyn Fn(&Value) -> bool) -> bool {
    let mut any = false;
    named_references(kind, entry, &mut |table, name| {
        any = any || (table == "buffers" && operand(&Value::String(name.into())));
    });
    definitions(kind, entry, &mut |table, definition| any = any || (table == "buffers" && operand(definition)));
    any
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::Scene;
    use serde_json::json;

    /// The raw document's answer for buffer `p`, asserted equal to the loaded
    /// scene's.
    fn writes_p(document: &Value) -> bool {
        let raw = document_writes(document, &|slot| slot == "p");
        let bytes = serde_json::to_vec(document).unwrap();
        let scene = Scene::parse_json_with_source(&bytes, &bytes, None).unwrap();
        assert_eq!(raw, scene.writes_buffer("p"), "{document}");
        raw
    }

    #[test]
    fn a_document_and_its_scene_agree_on_writers() {
        let base = json!({"version":2,
            "buffers":{"p":{"type":"vec3","data":[[0,0,0]]},"q":{"type":"vec3","data":[[0,0,0]]}},
            "geometry":{"cube":{"attributes":{"POSITION":"q"}},"blank":{"attributes":{"POSITION":"p"}}},
            "nodes":[{"name":"group","children":[
                {"name":"crowd","type":"mesh","geometry":"cube","instances":{"attributes":{"TRANSLATION":"p"}}}]}]});
        assert!(!writes_p(&base));
        // Playback writes the shared translation column, however deep the node.
        let mut playing = base.clone();
        playing["nodes"][0]["children"][0]["instances"]["take"] = json!("crowd.take");
        assert!(writes_p(&playing));
        // A geometry take writes its columns, named in the table or inline.
        let take = json!({"take":"rain.take","attributes":{"POSITION":"p"}});
        let mut named = base.clone();
        named["geometry"]["rain"] = take.clone();
        assert!(writes_p(&named));
        let mut inline = base.clone();
        inline["nodes"][0]["children"].as_array_mut().unwrap().push(json!({"name":"rain","type":"mesh","geometry":take}));
        assert!(writes_p(&inline));
        // Authored programs resolve before the library namespace.
        let mut deform = base.clone();
        deform["programs"] = json!({"std/deform":{"source":"x","schedule":"frame","dispatch":1}});
        deform["materials"] = json!({"wind":{"program":"std/deform","inputs":{"positions":{"buffer":"p"}}}});
        assert!(writes_p(&deform));
        // A library surface program and a program without a schedule read.
        deform["materials"]["wind"]["program"] = json!("std/openpbr");
        assert!(!writes_p(&deform));
        deform["materials"]["wind"]["program"] = json!("std/deform");
        deform["programs"]["std/deform"].as_object_mut().unwrap().remove("schedule");
        assert!(!writes_p(&deform));
        // A frame program only reads simulation state; a simulation program
        // writes it, and a callback writes only its role's slots.
        let mut simulation = base.clone();
        simulation["programs"] = json!({"look":{"source":"x","schedule":"frame","dispatch":1},
            "step":{"source":"x","schedule":"simulation","dispatch":1}});
        simulation["materials"] = json!({"look":{"program":"look","inputs":{"state":{"buffer":"p"}}}});
        simulation["simulation"] = json!({"t0":0,"dt":0.01,"seed":7,"state":["p"],"init":["step"],"steps":["step"]});
        assert!(!writes_p(&simulation));
        simulation["materials"]["look"]["program"] = json!("step");
        assert!(writes_p(&simulation));
        // A simulation pass reads non-state buffers read-only (with or without a simulation block).
        let mut non_state = simulation.clone();
        non_state["simulation"]["state"] = json!(["q"]);
        assert!(!writes_p(&non_state));
        non_state.as_object_mut().unwrap().remove("simulation");
        assert!(!writes_p(&non_state));
        simulation["programs"]["step"]["sim_callback"] = json!("rigid_force");
        assert!(!writes_p(&simulation));
        simulation["materials"]["look"]["inputs"] = json!({"__vork_sim_acceleration":{"buffer":"p"}});
        assert!(writes_p(&simulation));
    }
}
