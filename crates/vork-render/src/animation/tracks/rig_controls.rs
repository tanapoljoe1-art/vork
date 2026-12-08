//! A rig record's weight keyed only in a layer whose weight is zero falls
//! back to its authored value there: the ordinary layer rule. For an IK
//! record that can mean full weight toward goals nobody meant to pull, so
//! install names the record, the layer and the fallback, and the scene renders
//! as authored. The warning is read from the scene's structure alone and says
//! nothing about when: a warning that can be wrong is worse than none (see
//! docs/design/rig.md#weight-fallback-warning).
use super::*;
use std::collections::HashMap;
use vork_time::exact::{Germ, ieee};

/// How a layer's weight is zero, when the scene's structure makes that certain.
#[derive(Clone, Copy)]
enum Gate {
    /// Authored 0 and keyed by nothing.
    Off,
    /// Keyed to exactly 0, at a scene time playback reaches, by the one
    /// weight track in this earlier scene-clock layer.
    Keyed(usize),
}

impl Plan {
    /// Warn once per rig record with a positive authored weight when every
    /// track that keys that weight is in one layer and that layer's weight is
    /// certainly zero somewhere. Goals and poles are not judged, and a gate
    /// that may never reach zero stays silent.
    pub(super) fn warn_inactive_rig_controls(&self, nodes: &[super::super::EvalNode]) {
        // Writers, indexed once: of each record weight, and of each layer weight.
        let mut records: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
        let mut drivers: Vec<Vec<(usize, &PropertyTrack)>> = vec![Vec::new(); self.layers.len()];
        for (index, layer) in self.layers.iter().enumerate() {
            for track in &layer.tracks {
                if let Some(target) = track.weight_target {
                    drivers[target].push((index, track));
                } else if let Some(v2::TrackTarget::Node { node, property: v2::NodeProperty::RigWeight(record) }) = &track.target {
                    records.entry((node.as_str(), record.as_str())).or_default().push(index);
                }
            }
        }
        if records.is_empty() {
            return;
        }
        // Each gated layer is judged once, however many records it holds.
        let mut gates: HashMap<usize, Option<Gate>> = HashMap::new();
        for owner in nodes {
            for record in &owner.node.rig {
                let Some(name) = record.name.as_deref() else { continue };
                let Some(writers) = records.get(&(owner.node.name.as_str(), name)) else { continue };
                // A record at or below zero is off where its keys are not read.
                let positive = record.weight > 0.;
                if !positive || writers.iter().any(|&layer| layer != writers[0]) {
                    continue;
                }
                if let Some(gate) = *gates.entry(writers[0]).or_insert_with(|| self.gate(writers[0], &drivers)) {
                    self.warn(nodes, &owner.node.name, name, record.weight, writers[0], gate);
                }
            }
        }
    }

    /// Whether layer `index`'s weight is certainly zero somewhere. Weight
    /// tracks are read in layer order, from earlier layers only.
    fn gate(&self, index: usize, drivers: &[Vec<(usize, &PropertyTrack)>]) -> Option<Gate> {
        let authored = self.layers[index].source.weight;
        let &[(driver, track)] = &drivers[index][..] else {
            return (drivers[index].is_empty() && authored == 0.).then_some(Gate::Off);
        };
        let layer = &self.layers[driver];
        let weight = layer.source.weight;
        // A driver whose own weight is keyed, or that runs on a node's clock,
        // may never be read at zero.
        if layer.owner.is_some() || !drivers[driver].is_empty() || !weight.is_finite() {
            return None;
        }
        if weight == 0. {
            // A layer at zero weight is not read.
            return (authored == 0.).then_some(Gate::Off);
        }
        // A sample of 0 gives authored + weight × 0 (combine) or
        // authored + weight × (0 − authored) (replace): exactly 0 here.
        let replace = !matches!(layer.source.blend, v2::Blend::Add);
        if authored != 0. && !(replace && weight == 1.) {
            return None;
        }
        let Channel::Numeric(curve) = &track.channel else { return None };
        layer.reaches_zero(track, curve).then_some(Gate::Keyed(driver))
    }

    /// The layer as the text and the receipt name it: its name, or its place
    /// in the scene's or its node's animation list.
    fn layer_id(&self, nodes: &[super::super::EvalNode], index: usize) -> String {
        let layer = &self.layers[index];
        if let Some(name) = &layer.source.name {
            return name.clone();
        }
        match layer.owner_node {
            None => format!("animation[{index}]"),
            Some(owner) => {
                let place = layer.owner_layer_ordinal;
                format!("animation[{place}] on {:?}", nodes[owner].node.name)
            }
        }
    }

    fn warn(&self, nodes: &[super::super::EvalNode], owner: &str, record: &str, weight: f32, layer: usize, gate: Gate) {
        let quoted = |index: usize, id: &str| {
            if self.layers[index].source.name.is_some() { format!("{id:?}") } else { id.to_owned() }
        };
        let layer_id = self.layer_id(nodes, layer);
        let (keyed_by, why) = match gate {
            Gate::Off => (None, format!("whose weight is 0, so its keys are not read and the rig uses its authored weight {weight}")),
            Gate::Keyed(driver) => {
                let driver_id = self.layer_id(nodes, driver);
                let why = format!(
                    "which layer {} keys to weight 0; wherever that layer's weight is 0 its keys are not read and the rig uses its authored weight {weight}",
                    quoted(driver, &driver_id),
                );
                (Some(driver_id), why)
            }
        };
        crate::warnings::dropped(
            "rig_weight_in_gated_layer",
            serde_json::json!({
                "node": owner,
                "rig": record,
                "layer": layer_id,
                "keyed_by": keyed_by,
                "authored_weight": weight,
            }),
            format!("rig {record:?} on {owner:?}: its weight is keyed only in layer {}, {why}. Key the weight in a layer that is always on", quoted(layer, &layer_id)),
        );
    }
}

impl CompiledLayer {
    /// Whether playback reads this scene-clock layer's single-value curve as
    /// exactly 0 at some scene time from 0 on. The candidates are stretches
    /// of local time where the curve is 0: a held end, a STEP key, or a
    /// LINEAR or CUBIC segment that is flat at 0. An isolated zero key is not
    /// counted: rounding may step over it.
    fn reaches_zero(&self, track: &PropertyTrack, curve: &Curve) -> bool {
        let (offset, speed) = (self.source.offset, self.source.speed);
        if curve.width != 1 {
            return false;
        }
        if speed == 0. {
            // A frozen clock reads one local time at every scene time.
            return self.reads_zero(track, curve, 0.);
        }
        let cubic = curve.interpolation == Interpolation::Cubic;
        let stride = if cubic { 3 } else { 1 };
        let value = |key: usize| curve.values[key * stride + usize::from(cubic)];
        let last = curve.times.len() - 1;
        let mut zeros = Vec::new();
        if value(0) == 0. {
            zeros.push((f32::NEG_INFINITY, curve.times[0]));
        }
        if value(last) == 0. {
            zeros.push((curve.times[last], f32::INFINITY));
        }
        for key in 0..last {
            let flat = match curve.interpolation {
                Interpolation::Step => value(key) == 0.,
                // Out-tangent of `key` and in-tangent of the next, both zero.
                Interpolation::Cubic => value(key) == 0. && value(key + 1) == 0.
                    && curve.values[key * 3 + 2] == 0. && curve.values[(key + 1) * 3] == 0.,
                _ => value(key) == 0. && value(key + 1) == 0.,
            };
            if flat {
                zeros.push((curve.times[key], curve.times[key + 1]));
            }
        }
        // Local times reached from scene time 0 on: the loop's span, or the
        // ray from the offset in the direction of the speed.
        let (low, high) = match self.loop_bounds() {
            Some(span) => span,
            None if speed > 0. => (offset, f32::INFINITY),
            None => (f32::NEG_INFINITY, offset),
        };
        zeros.into_iter().any(|(a, b)| {
            let (a, b) = (a.max(low), b.min(high));
            // STEP keys are read at the exact local time, which an exact
            // request puts anywhere in a stretch of positive width. Other
            // curves are read at the clock's rounded local time.
            a < b && (track.discrete_keys.is_some() || self.witness(track, curve, a, b))
        })
    }

    fn loop_bounds(&self) -> Option<(f32, f32)> {
        self.span.filter(|(a, b)| self.source.looping && b > a)
    }

    /// Whether a scene time from 0 on, mapped into local stretch (a, b),
    /// reads 0. The scene times nearest its middle are tried; when the clock
    /// rounds over the whole stretch there is no witness, and no warning.
    fn witness(&self, track: &PropertyTrack, curve: &Curve, a: f32, b: f32) -> bool {
        let (offset, speed) = (self.source.offset, self.source.speed);
        let local = match (a.is_finite(), b.is_finite()) {
            (true, true) => a + (b - a) / 2.,
            (true, false) => a + a.abs().max(1.),
            (false, true) => b - b.abs().max(1.),
            (false, false) => 0.,
        };
        let mut scene = (local - offset) / speed;
        if let Some((start, end)) = self.loop_bounds() {
            scene = scene.rem_euclid((end - start) / speed.abs());
        }
        if !scene.is_finite() {
            return false;
        }
        let (mut down, mut up) = (scene.max(0.), scene.max(0.));
        for _ in 0..3 {
            if self.reads_zero(track, curve, down) || self.reads_zero(track, curve, up) {
                return true;
            }
            (down, up) = (down.next_down().max(0.), up.next_up());
        }
        false
    }

    /// Whether playback reads `curve` as exactly 0 at scene time `scene`:
    /// STEP keys at the exact local time, other curves at the numeric one.
    fn reads_zero(&self, track: &PropertyTrack, curve: &Curve, scene: f32) -> bool {
        let local = self.scene_local(scene);
        let upper = match &track.discrete_keys {
            Some(keys) => {
                let Ok(exact) = ieee(scene).and_then(|time| self.exact_local(&Germ::point(time))) else { return false };
                keys.upper(&exact)
            }
            None => curve.times.partition_point(|t| *t <= local),
        };
        let mut value = [0.];
        curve.sample_interval::<false>(local, upper, &mut value);
        value[0] == 0.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn warnings(animation: serde_json::Value) -> Result<Vec<crate::warnings::RenderWarning>> {
        warnings_owned(animation, json!([]), 1.)
    }

    /// With `owned` as the arm's own (node-clock) layers and `weight` as the
    /// record's authored weight.
    fn warnings_owned(animation: serde_json::Value, owned: serde_json::Value, weight: f32) -> Result<Vec<crate::warnings::RenderWarning>> {
        let scene: v2::Scene = vork_scene::v2::from_test_value(json!({
            "version": 2,
            "nodes": [
                {"type": "node", "name": "goal"},
                {"type": "node", "name": "arm", "rig": [{"name": "reach", "ik": ["a", "b"], "target": "goal", "weight": weight}], "animation": owned}
            ],
            "animation": animation,
        }))?;
        let mut plan = Plan::compile(&scene, std::path::Path::new("."))?;
        let mut nodes: Vec<_> = scene.nodes.iter().map(|node| crate::EvalNode {
            camera: None, node: node.clone(), parent: None,
            world: glam::Mat4::IDENTITY, dynamic: false, embedded: None,
        }).collect();
        let collector = crate::warnings::Collector::quiet();
        let scope = collector.enter();
        plan.mark_nodes(&mut nodes, 0)?;
        drop(scope);
        Ok(collector.snapshot())
    }

    /// The rig layer, holding the record's weight keys after `before`.
    fn gated(before: serde_json::Value, rig: serde_json::Value) -> serde_json::Value {
        let mut layers = before.as_array().unwrap().clone();
        let mut rig = rig;
        rig["name"] = json!("rig");
        rig["tracks"] = json!([
            {"path": ["nodes", "arm", "rig", "reach", "weight"], "keys": [[0, 0], [6.35, 0], [6.65, 1]]},
            {"path": ["nodes", "goal", "translation"], "keys": [[0, [1, 1, 0]], [4, [1, 2, 0]]]}
        ]);
        layers.push(rig);
        json!(layers)
    }

    #[test]
    fn sizzles_n_rig_weight_keys_in_a_keyed_off_layer_warn_without_times() -> Result<()> {
        // The n-rig wall (W3): an earlier layer keys the rig layer from 0 to
        // 1 at 6.35-6.65 s, so the weight keys of 0 there are not read and
        // IK runs at weight 1 toward the goal.
        let found = warnings(gated(
            json!([{"name": "weights", "tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 0], [6.35, 0], [6.65, 1]]}]}]),
            json!({}),
        ))?;
        assert_eq!(found.len(), 1, "{found:?}");
        let warning = &found[0];
        assert_eq!(warning.code, "rig_weight_in_gated_layer");
        assert_eq!(warning.dropped, r#"rig "reach" on "arm": its weight is keyed only in layer "rig", which layer "weights" keys to weight 0; wherever that layer's weight is 0 its keys are not read and the rig uses its authored weight 1. Key the weight in a layer that is always on"#);
        assert_eq!(warning.requested, json!({
            "node": "arm", "rig": "reach", "layer": "rig", "keyed_by": "weights", "authored_weight": 1.0,
        }));
        Ok(())
    }

    #[test]
    fn a_rig_weight_in_a_literal_zero_layer_warns() -> Result<()> {
        let found = warnings(gated(json!([]), json!({"weight": 0})))?;
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].dropped.contains(r#"keyed only in layer "rig", whose weight is 0, so its keys are not read and the rig uses its authored weight 1."#), "{}", found[0].dropped);
        assert_eq!(found[0].requested["keyed_by"], json!(null));
        // A driver whose own weight is 0 is not read either.
        let found = warnings(gated(
            json!([{"weight": 0, "tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 1]]}]}]),
            json!({"weight": 0}),
        ))?;
        assert_eq!(found.len(), 1, "{found:?}");
        Ok(())
    }

    #[test]
    fn gates_that_certainly_reach_zero_warn() -> Result<()> {
        for (driver, rig) in [
            // A STEP switch: off until 2 s.
            (json!({"tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 0], [2, 1]], "interpolation": "STEP"}]}), json!({"weight": 0})),
            // Off from 1.5 s to 3 s, through a flat LINEAR segment.
            (json!({"tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 1], [1, 1], [1.5, 0], [3, 0], [3.5, 1]]}]}), json!({})),
            // A combine driver on a zero layer, off at its last key on.
            (json!({"blend": "combine", "weight": 0.5, "tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 1], [2, 0]]}]}), json!({"weight": 0})),
            // A looping gate, off for the first second of each 2 s cycle.
            (json!({"loop": true, "tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 0], [1, 1], [2, 1]], "interpolation": "STEP"}]}), json!({"weight": 0})),
            // A flat CUBIC stretch at 0.
            (json!({"tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 1, 0]], "interpolation": "CUBICSPLINE"}]}), json!({})),
        ] {
            let found = warnings(gated(json!([driver]), rig))?;
            assert_eq!(found.len(), 1, "{driver}: {found:?}");
        }
        Ok(())
    }

    #[test]
    fn uncertain_gates_and_other_hazards_stay_silent() -> Result<()> {
        let silent = |animation: serde_json::Value| -> Result<()> {
            let found = warnings(animation.clone())?;
            assert!(found.is_empty(), "{animation}: {found:?}");
            Ok(())
        };
        let driver = |keys: serde_json::Value| json!([{"tracks": [{"path": ["animation", "rig", "weight"], "keys": keys}]}]);
        // An always-on layer: the sizzle fix.
        silent(gated(json!([]), json!({})))?;
        // A driver that never reaches zero, or touches it only at an
        // isolated key that rounding may step over.
        silent(gated(driver(json!([[0, 0.5], [2, 1]])), json!({"weight": 0})))?;
        silent(gated(driver(json!([[0, 1], [1, 0], [2, 1]])), json!({})))?;
        // Zero only before scene time 0.
        silent(gated(json!([{"offset": 5, "tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 0], [1, 1]]}]}]), json!({"weight": 0})))?;
        // A combine driver over a nonzero authored weight, a replace driver
        // at partial weight over one: neither lands on zero.
        silent(gated(json!([{"blend": "combine", "tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 0]]}]}]), json!({})))?;
        silent(gated(json!([{"weight": 0.5, "tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 0]]}]}]), json!({})))?;
        // A driver that is itself driven, and two drivers.
        silent(gated(json!([
            {"tracks": [{"path": ["animation", "d", "weight"], "keys": [[0, 1]]}]},
            {"name": "d", "tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 0]]}]}
        ]), json!({"weight": 0})))?;
        silent(gated(json!([
            {"tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 0]]}]},
            {"tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 1]]}]}
        ]), json!({"weight": 0})))?;
        // Weight keys in two layers.
        let mut two = gated(json!([]), json!({"weight": 0}));
        two.as_array_mut().unwrap().push(json!({"tracks": [{"path": ["nodes", "arm", "rig", "reach", "weight"], "keys": [[0, 1]]}]}));
        silent(two)?;
        // Goal-only: the goal keys in an off layer, the weight keyed in an on one.
        silent(json!([
            {"tracks": [{"path": ["nodes", "arm", "rig", "reach", "weight"], "keys": [[0, 0], [1, 1]]}]},
            {"weight": 0, "tracks": [{"path": ["nodes", "goal", "translation"], "keys": [[0, [1, 1, 0]]]}]}
        ]))?;
        // A record authored at zero falls back to off.
        let found = warnings_owned(gated(json!([]), json!({"weight": 0})), json!([]), 0.)?;
        assert!(found.is_empty(), "{found:?}");
        Ok(())
    }

    #[test]
    fn a_dip_the_rounded_clock_steps_over_stays_silent() -> Result<()> {
        // Audit 354 (1): a LINEAR replace driver dips to 0 for 1 µs of local
        // time. Offset to scene time 64.5 s, where adjacent scene floats are
        // 7.6 µs apart, every reading lands outside the dip and samples 1.
        let dip = |offset: f32| gated(json!([{"offset": offset, "tracks": [{"path": ["animation", "rig", "weight"],
            "keys": [[0.5, 1], [0.500001, 0], [0.500002, 0], [0.500003, 1]]}]}]), json!({}));
        let found = warnings(dip(-64.))?;
        assert!(found.is_empty(), "{found:?}");
        // Near scene time 0.5 s the clock resolves the dip, and the warning stands.
        let found = warnings(dip(0.))?;
        assert_eq!(found.len(), 1, "{found:?}");
        Ok(())
    }

    #[test]
    fn a_frozen_driver_is_judged_at_its_one_reading() -> Result<()> {
        // Audit 354 (3): speed 0 holds the driver at local time 0 forever.
        let frozen = |keys: serde_json::Value, interpolation: &str| warnings(gated(
            json!([{"speed": 0, "tracks": [{"path": ["animation", "rig", "weight"], "keys": keys, "interpolation": interpolation}]}]),
            json!({}),
        ));
        for interpolation in ["LINEAR", "STEP"] {
            assert_eq!(frozen(json!([[0, 0]]), interpolation)?.len(), 1, "{interpolation}");
            assert!(frozen(json!([[0, 1]]), interpolation)?.is_empty(), "{interpolation}");
            // Zero only after the frozen reading.
            assert!(frozen(json!([[0, 1], [1, 1], [2, 0]]), interpolation)?.is_empty(), "{interpolation}");
        }
        Ok(())
    }

    #[test]
    fn unnamed_layers_are_named_by_place_in_text_and_receipt() -> Result<()> {
        // Audit 354 (4). An unnamed driver keys the rig layer; only a missing
        // driver leaves `keyed_by` empty.
        let found = warnings(gated(json!([{"tracks": [{"path": ["animation", "rig", "weight"], "keys": [[0, 0]]}]}]), json!({})))?;
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].requested, json!({
            "node": "arm", "rig": "reach", "layer": "rig", "keyed_by": "animation[0]", "authored_weight": 1.0,
        }));
        assert!(found[0].dropped.contains(r#"keyed only in layer "rig", which layer animation[0] keys to weight 0;"#), "{}", found[0].dropped);
        // An unnamed rig layer, literally off, after a named layer.
        let found = warnings(json!([
            {"name": "walk", "tracks": [{"path": ["nodes", "goal", "translation"], "keys": [[0, [1, 1, 0]]]}]},
            {"weight": 0, "tracks": [{"path": ["nodes", "arm", "rig", "reach", "weight"], "keys": [[0, 0], [1, 1]]}]}
        ]))?;
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].requested, json!({
            "node": "arm", "rig": "reach", "layer": "animation[1]", "keyed_by": null, "authored_weight": 1.0,
        }));
        assert!(found[0].dropped.contains("keyed only in layer animation[1], whose weight is 0"), "{}", found[0].dropped);
        // Count earlier layers owned by the arm, independent of scene layers.
        let found = warnings_owned(
            json!([{"tracks": [{"path": ["nodes", "goal", "translation"], "keys": [[0, [1, 1, 0]]]}]}]),
            json!([
                {"name": "rest", "tracks": [{"path": ["translation"], "keys": [[0, [0, 0, 0]]]}]},
                {"weight": 0, "tracks": [{"path": ["rig", "reach", "weight"], "keys": [[0, 0]]}]}
            ]),
            1.,
        )?;
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].requested["layer"], json!(r#"animation[1] on "arm""#));
        assert!(found[0].dropped.contains(r#"keyed only in layer animation[1] on "arm", whose weight is 0"#), "{}", found[0].dropped);
        Ok(())
    }

    #[test]
    fn a_node_owned_weight_layer_warns_only_when_literally_off() -> Result<()> {
        // The arm's own layer is the record weight's only writer. Its weight
        // is literal, so an authored zero warns and a weight of 1 does not.
        let found = warnings_owned(json!([]), json!([{"weight": 0, "tracks": [{"path": ["rig", "reach", "weight"], "keys": [[0, 0]]}]}]), 1.)?;
        assert_eq!(found.len(), 1, "{found:?}");
        let found = warnings_owned(json!([]), json!([{"tracks": [{"path": ["rig", "reach", "weight"], "keys": [[0, 0]]}]}]), 1.)?;
        assert!(found.is_empty(), "{found:?}");
        Ok(())
    }
}
