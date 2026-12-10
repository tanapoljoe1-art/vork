//! Install-time dependency order for node aiming and object focus.
use super::{EvalNode, Mat4, NodeKind, Result, Vec3, ensure};

#[derive(Clone, Debug)]
pub(crate) struct Plan {
    pub order: Vec<usize>,
    pub aims: Vec<Option<Aim>>,
    pub focus: Vec<(usize, usize)>,
    pub rig_dependencies: Vec<Vec<usize>>,
    /// Native records by chain root, with their owners. A record solves just
    /// before its root's world, from its root's evaluated parent world.
    native: std::collections::BTreeMap<usize, Vec<(usize, crate::animation::ik::Record)>>,
    /// Goal and pole of every bound record by (owner, record index), resolved
    /// once against the complete scene name table, imported nodes included.
    rig_inputs: std::collections::BTreeMap<(usize, usize), (usize, Option<usize>)>,
    parents: Vec<Option<usize>>,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Aim { Node(usize), Point }
impl Aim {
    pub(crate) fn node(self) -> Option<usize> { match self { Self::Node(index)=>Some(index),Self::Point=>None } }
}
impl Plan {
    pub fn compile(nodes: &mut [EvalNode]) -> Result<Self> {
        let names: std::collections::HashMap<_, _> = nodes.iter().enumerate()
            .filter(|(_, n)| !n.node.name.is_empty()).map(|(i, n)| (n.node.name.as_str(), i)).collect();
        let resolve = |name: &str, node: &EvalNode, field: &str| -> Result<usize> {
            names.get(name).copied().ok_or_else(|| anyhow::anyhow!(
                "node {:?}: {field}: {}", node.node.name,
                vork_scene::v2::diagnostics::unknown("node", name, names.keys().copied())))
        };
        let mut aims = vec![None; nodes.len()];
        let mut focus = Vec::new();
        for (i, node) in nodes.iter().enumerate() {
            if let NodeKind::Camera { focus_object, .. } = &node.node.kind {
                if let Some(name) = focus_object.as_ref() { focus.push((i, resolve(name, node, "focus_object")?)); }
            }
            if let Some(target) = &node.node.target { aims[i] = Some(match target {
                vork_scene::AimTarget::Node(name)=>Aim::Node(resolve(name,node,"target")?),
                vork_scene::AimTarget::Point(_)=>Aim::Point,
            }); }
        }
        let mut native = std::collections::BTreeMap::<usize, Vec<_>>::new();
        let mut rig_inputs = std::collections::BTreeMap::new();
        // Each native joint has one owning character; a second owner would
        // overwrite the first one's solve.
        let mut claimed = std::collections::HashMap::<usize, usize>::new();
        let mut rig_dependencies = vec![Vec::new(); nodes.len()];
        let mut offset_inputs = Vec::new();
        for (i, owner) in nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| !n.node.rig.is_empty())
        {
            // Each character consumes all of its sampled goals before publishing solved worlds.
            // A goal can be parented under the character in a separate FK branch.
            let mut driven = std::collections::BTreeSet::new();
            let mut goals = std::collections::BTreeSet::new();
            if matches!(owner.node.kind, NodeKind::Asset { .. }) {
                driven.extend(
                    nodes
                        .iter()
                        .enumerate()
                        .filter_map(|(j, n)| n.embedded.filter(|e| e.2 == i).map(|_| j)),
                );
            }
            for (index, record) in owner.node.rig.iter().enumerate() {
                let bind = || -> Result<_> {
                    let goal = |s: &str| resolve(s, owner, "rig");
                    let target = goal(&record.target)?;
                    let pole = record.pole.as_deref().map(goal).transpose()?;
                    let bound = if matches!(owner.node.kind, NodeKind::Asset { .. }) {
                        None
                    } else {
                        let joint = |s: &str| {
                            let j = resolve(s, owner, "ik")?;
                            ensure!(
                                std::iter::successors(nodes[j].parent, |&p| nodes[p].parent)
                                    .any(|p| p == i),
                                "joint {s:?} must descend from {:?}",
                                owner.node.name
                            );
                            ensure!(
                                nodes[j].embedded.is_none(),
                                "joint {s:?} is inside an imported asset; put the rig on that asset's node"
                            );
                            ensure!(
                                aims[j].is_none(),
                                "joint {s:?} has a target; aiming and IK cannot both turn it"
                            );
                            if let Some(&other) = claimed.get(&j).filter(|&&o| o != i) {
                                anyhow::bail!(
                                    "joint {s:?} is already solved by {:?}'s rig; give each joint one rig owner",
                                    nodes[other].node.name
                                );
                            }
                            Ok(j)
                        };
                        let mut r = crate::animation::ik::Record::bind(
                            index,
                            &owner.node.name,
                            record,
                            |j| nodes[j].parent,
                            joint,
                        )?;
                        (r.goal, r.pole) = (target, pole);
                        Some(r)
                    };
                    let mut inputs = goals.clone();
                    inputs.insert(target);
                    inputs.extend(pole);
                    let mut outputs = driven.clone();
                    if let Some(r) = &bound {
                        outputs.insert(r.joints[0]);
                    }
                    let mut pending: Vec<_> = inputs.iter().copied().collect();
                    let mut seen = std::collections::BTreeSet::new();
                    while let Some(d) = pending.pop() {
                        ensure!(
                            !outputs.contains(&d),
                            "goal belongs to a solved subtree; move it outside that subtree"
                        );
                        if seen.insert(d) {
                            pending.extend(nodes[d].parent);
                            pending.extend(aims[d].and_then(Aim::node));
                            pending.extend(rig_dependencies[d].iter().copied());
                        }
                    }
                    Ok((bound, inputs, outputs, target, pole))
                };
                match bind() {
                    Ok((record, inputs, outputs, target, pole)) => {
                        goals = inputs;
                        driven = outputs;
                        // Nested owners can share a driven node; keep every owner's goals.
                        for &j in &driven {
                            let dependencies = &mut rig_dependencies[j];
                            dependencies.extend(goals.iter().copied());
                            dependencies.sort_unstable();
                            dependencies.dedup();
                        }
                        rig_inputs.insert((i, index), (target, pole));
                        if let Some(r) = record {
                            for &j in &r.joints {
                                claimed.insert(j, i);
                            }
                            native.entry(r.joints[0]).or_default().push((i, r));
                        }
                    }
                    Err(error) => {
                        crate::warnings::diagnostic(&format!(
                            "{} rig {:?}: skipped IK: {error:#}",
                            owner.node.name, record.name
                        ));
                    }
                }
            }
            offset_inputs.push((i, goals));
        }
        let mut order = Vec::new();
        if aims.iter().any(Option::is_some) || rig_dependencies.iter().any(|d| !d.is_empty()) {
            fn visit(
                i: usize,
                nodes: &[EvalNode],
                aims: &[Option<Aim>],
                rigs: &[Vec<usize>],
                state: &mut [u8],
                order: &mut Vec<usize>,
            ) -> Result<()> {
                ensure!(
                    state[i] != 1,
                    "node {:?}: parent/target dependency cycle",
                    nodes[i].node.name
                );
                if state[i] == 2 {
                    return Ok(());
                }
                state[i] = 1;
                for dependency in [nodes[i].parent, aims[i].and_then(Aim::node)]
                    .into_iter()
                    .flatten()
                    .chain(rigs[i].iter().copied())
                {
                    visit(dependency, nodes, aims, rigs, state, order)?;
                }
                state[i] = 2;
                order.push(i);
                Ok(())
            }
            let mut state = vec![0; nodes.len()];
            for i in 0..nodes.len() {
                visit(i, nodes, &aims, &rig_dependencies, &mut state, &mut order)?;
            }
        }
        drop(names);
        // Aim changes propagate through both the target and transform-parent edges.
        for &i in &order {
            nodes[i].dynamic |= !rig_dependencies[i].is_empty()
                || aims[i].is_some()
                || nodes[i].parent.is_some_and(|p| nodes[p].dynamic)
                || aims[i]
                    .and_then(Aim::node)
                    .is_some_and(|target| nodes[target].dynamic);
        }
        // Offset sampling selects both its asset and the FK inputs of its goals.
        for (owner, goals) in offset_inputs {
            rig_dependencies[owner].extend(goals);
        }
        for &(camera, _) in &focus {
            nodes[camera].dynamic = true;
        }
        Ok(Self {
            order,
            aims,
            focus,
            native,
            rig_inputs,
            rig_dependencies,
            parents: nodes.iter().map(|node| node.parent).collect(),
        })
    }
    pub fn reset_rig(&self, originals: &[EvalNode], values: &mut [Option<EvalNode>]) {
        for (_, rig) in self.native.values().flatten() {
            for &j in &rig.joints {
                if let Some(v) = &mut values[j] {
                    v.node.transform.rotation = originals[j].node.transform.rotation;
                }
            }
        }
    }

    /// Bind an imported record's goal and pole from the complete name table;
    /// `false` when the plan refused the record.
    pub fn bind_rig_inputs(&self, owner: usize, record: &mut crate::animation::ik::Record) -> bool {
        let Some(&(goal, pole)) = self.rig_inputs.get(&(owner, record.index)) else {
            return false;
        };
        (record.goal, record.pole) = (goal, pole);
        true
    }

    /// Solve the native records rooted at `index`, just before its world is
    /// evaluated. Its parent's world is final here: the parent precedes it in
    /// `order`, after every aim and every solve above it.
    pub fn solve_native(
        &self,
        index: usize,
        originals: &[EvalNode],
        values: &mut [Option<EvalNode>],
        worlds: &[Mat4],
        absent: impl Fn(usize) -> bool,
        mut misses: Option<&mut crate::animation::ik::Misses>,
    ) {
        let Some(records) = self.native.get(&index) else {
            return;
        };
        let parent = originals[index].parent.expect("a chain root descends from its owner");
        for (owner, r) in records {
            let current = |i: usize| values[i].as_ref().unwrap_or(&originals[i]);
            let weight = current(*owner).node.rig[r.index].weight;
            let incoming: Vec<_> =
                r.joints.iter().map(|&j| current(j).node.transform.clone()).collect();
            let rest: Vec<_> = r
                .joints
                .iter()
                .map(|&j| glam::Quat::from_array(originals[j].node.transform.resolved_rotation()))
                .collect();
            let miss = misses.as_deref_mut().and_then(|m| m.get_mut(owner)).map(|rows| &mut rows[r.index]);
            if let Some(rotations) = r.solve(worlds[parent], &incoming, &rest, worlds, &absent, weight, miss) {
                for (&j, q) in r.joints.iter().zip(rotations) {
                    values[j]
                        .as_mut()
                        .expect("rig marks joints dynamic")
                        .node
                        .transform
                        .rotation = Some(q.to_array());
                }
            }
        }
    }
    /// World-space aim target for node `i`, or `None` when it has no `target`.
    /// `absent` says which nodes do not exist at this sample: a node never aims at one (rule 1).
    pub fn target_world(
        &self,
        i: usize,
        worlds: &[Mat4],
        node: &vork_scene::Node,
        absent: impl Fn(usize) -> bool,
    ) -> Result<Option<Vec3>> {
        let Some(target) = self.aims[i] else {
            return Ok(None);
        };
        let point = match target {
            Aim::Node(index) => {
                let name = match &node.target {
                    Some(vork_scene::AimTarget::Node(name)) => name.as_str(),
                    _ => "",
                };
                ensure!(
                    !absent(index),
                    "node {:?}: target {name:?} is absent (active); aim at a node that exists",
                    node.name
                );
                worlds[index].w_axis.truncate()
            }
            Aim::Point => {
                let Some(vork_scene::AimTarget::Point(point)) = &node.target else {
                    unreachable!("a point aim retains its target form throughout the installation");
                };
                Vec3::from_array(*point)
            }
        };
        Ok(Some(point))
    }

    /// `absent` says which nodes do not exist at this sample: a node never aims at one (rule 1).
    pub fn aim(&self, i: usize, world: Mat4, worlds: &[Mat4], node: &vork_scene::Node, absent: impl Fn(usize) -> bool) -> Result<Mat4> {
        let Some(target) = self.target_world(i, worlds, node, absent)? else { return Ok(world); };
        let eye = world.w_axis.truncate();
        let direction = target - eye;
        ensure!(direction.length_squared() > super::constants::ORIENTATION_EPSILON,
            "node {:?}: target coincides with the node origin", node.name);
        let direction = super::values::view_axis(eye, direction.normalize());
        let up = if direction.dot(Vec3::Y).abs() > super::constants::ORIENTATION_UP_PARALLEL { Vec3::Z } else { Vec3::Y };
        // The aim replaces the parent's orientation and keeps its affine
        // stretch. Split the parent's linear map into an orthogonal frame,
        // from its X then Y columns, whose third axis carries the map's
        // parity, and an upper-triangular stretch with a positive diagonal.
        // The stretch applies before the local rotation, so a rotation track
        // cannot change it.
        let parent = glam::Mat3::from_mat4(self.parents[i].map_or(Mat4::IDENTITY, |p| worlds[p]));
        let x = parent.x_axis.try_normalize()
            .or_else(|| parent.y_axis.cross(parent.z_axis).try_normalize()).unwrap_or(Vec3::X);
        let y = (parent.y_axis - x * x.dot(parent.y_axis)).try_normalize()
            .or_else(|| parent.z_axis.cross(x).try_normalize())
            .unwrap_or_else(|| {
                let axis = if x.dot(Vec3::Y).abs() < 0.9 { Vec3::Y } else { Vec3::Z };
                (axis - x * x.dot(axis)).normalize()
            });
        let parity = if parent.determinant() < 0. { -1. } else { 1. };
        let frame = glam::Mat3::from_cols(x, y, x.cross(y) * parity);
        let stretch = frame.transpose() * parent;
        // A mirrored parent keeps its child mirrored. The reflection is
        // carried explicitly, across X in aim space, which keeps the aimed -Z
        // axis and the up hint: the node's signed -Z axis meets the target.
        let linear = glam::Mat3::from_diagonal(Vec3::new(parity, 1., 1.))
            * stretch
            * glam::Mat3::from_diagonal(Vec3::from_array(node.transform.scale));
        // A camera's picture follows its actual ray, the affine -Z column,
        // which shear in the stretch tilts: turn that ray onto the signed
        // axis first, so the camera looks where it is aimed.
        let ray = (linear * Vec3::NEG_Z).try_normalize();
        let correction = match (&node.kind, ray) {
            (NodeKind::Camera { .. }, Some(ray)) => glam::Quat::from_rotation_arc(ray, Vec3::NEG_Z),
            _ => glam::Quat::IDENTITY,
        };
        // Aim rotates the basis around the authored origin. Inverting a translated
        // view matrix would round that origin again, visibly moving distant cameras.
        Ok(Mat4::from_translation(eye) * Mat4::look_to_rh(Vec3::ZERO, direction, up).transpose()
            * Mat4::from_quat(glam::Quat::from_array(node.transform.resolved_rotation()).normalize() * correction)
            * Mat4::from_mat3(linear))
    }
}

pub(crate) fn focus_distance(camera: Mat4, target: Mat4) -> f32 {
    let axis = camera.z_axis.truncate().normalize();
    (target.w_axis.truncate() - camera.w_axis.truncate()).dot(axis).abs().max(super::constants::MIN_FOCUS_DISTANCE)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn nodes(value: serde_json::Value) -> Vec<EvalNode> {
        vork_scene::v2::from_test_value::<Vec<vork_scene::Node>>(value).unwrap().into_iter()
            .map(|node| EvalNode { camera: None, world: node.transform.matrix(), node, parent: None, dynamic: false, embedded: None }).collect()
    }
    #[test]
    fn aim_preserves_parent_stretch_without_local_rotation_contamination() {
        let mut nodes = nodes(serde_json::json!([
            {"type":"node","name":"parent"},
            {"type":"node","name":"child","target":[0,0,-1],"scale":[1,2,3]}
        ]));
        nodes[1].parent = Some(0);
        let plan = Plan::compile(&mut nodes).unwrap();
        // QR residual has nonuniform scale, shear and reflection.
        let stretch = Mat4::from_cols(glam::vec4(2.,0.,0.,0.),glam::vec4(0.6,1.,0.,0.),
            glam::vec4(0.2,0.3,-1.,0.),glam::Vec4::W);
        let parent = Mat4::from_rotation_y(0.7) * stretch;
        for angle in [0.,std::f32::consts::FRAC_PI_4,std::f32::consts::FRAC_PI_2] {
            nodes[1].node.transform.rotation = Some(glam::Quat::from_rotation_z(angle).to_array());
            let world = parent * nodes[1].node.transform.matrix();
            let actual = plan.aim(1,world,&[parent,world],&nodes[1].node,|_|false).unwrap();
            // The parent's reflection is carried across X in aim space; the
            // stretch keeps a positive diagonal, so -Z still meets the target.
            let positive = Mat4::from_scale(Vec3::new(1.,1.,-1.)) * stretch;
            let expected = Mat4::from_rotation_z(angle) * Mat4::from_scale(Vec3::new(-1.,1.,1.)) * positive
                * Mat4::from_scale(Vec3::new(1.,2.,3.));
            assert!(actual.abs_diff_eq(expected,1e-5),"angle {angle}: {actual:?}");
        }
    }
    #[test]
    fn aimed_descendants_under_mirrored_parents_face_their_targets_and_stay_mirrored() {
        // Design witness: a parent with a reflection (one negative scale, or
        // three) or a half-turn in disguise (two). The aimed child's signed
        // -Z axis meets the target; its geometry keeps the parent's parity;
        // a descendant on its -Z axis lies on the sightline.
        let target = Vec3::new(3.,1.,-2.);
        let mut failures = Vec::new();
        for scale in [[-1.,1.,1.],[-2.,1.,0.5],[-1.,1.,-1.],[1.,-3.,1.],[-1.,-1.,-1.],[2.,1.,1.]] {
            let mut nodes = nodes(serde_json::json!([
                {"type":"node","name":"parent"},
                {"type":"node","name":"child","target":target.to_array(),"translation":[0.5,0.2,0.1],"scale":[1.,2.,0.5]},
                {"type":"node","name":"tip","translation":[0,0,-1]}
            ]));
            nodes[1].parent = Some(0);
            nodes[2].parent = Some(1);
            let plan = Plan::compile(&mut nodes).unwrap();
            let parent = Mat4::from_scale_rotation_translation(Vec3::from_array(scale), glam::Quat::from_rotation_y(0.4), Vec3::new(1.,0.,0.));
            let world = parent * nodes[1].node.transform.matrix();
            let aimed = plan.aim(1, world, &[parent, world], &nodes[1].node, |_| false).unwrap();
            let eye = aimed.w_axis.truncate();
            let direction = (target - eye).normalize();
            let axis = aimed.transform_vector3(Vec3::NEG_Z).normalize();
            if !axis.abs_diff_eq(direction, 1e-5) {
                failures.push(format!("{scale:?}: -Z {axis} not {direction}"));
            }
            if aimed.determinant().signum() != world.determinant().signum() {
                failures.push(format!("{scale:?}: parity {} lost", world.determinant()));
            }
            let tip = (aimed * nodes[2].node.transform.matrix()).w_axis.truncate();
            if !(tip - eye).normalize().abs_diff_eq(direction, 1e-5) {
                failures.push(format!("{scale:?}: descendant at {tip} off the sightline"));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
    #[test]
    fn an_aimed_camera_looks_along_its_actual_ray_under_a_sheared_parent() {
        // Design witness: shear in the parent's stretch tilts the affine -Z
        // column. The camera's picture follows that ray, so the ray wins.
        let target = Vec3::new(-2.,1.5,-4.);
        let stretch = Mat4::from_cols(glam::vec4(2.,0.,0.,0.),glam::vec4(0.6,1.,0.,0.),
            glam::vec4(0.7,-0.4,1.5,0.),glam::Vec4::W);
        for mirror in [1., -1.] {
            let parent = Mat4::from_rotation_y(0.7) * Mat4::from_scale(Vec3::new(mirror,1.,1.)) * stretch;
            let mut nodes = nodes(serde_json::json!([
                {"type":"node","name":"rig"},
                {"type":"camera","name":"cam","target":target.to_array(),"translation":[0.5,0.2,0.1]}
            ]));
            nodes[1].parent = Some(0);
            let plan = Plan::compile(&mut nodes).unwrap();
            let world = parent * nodes[1].node.transform.matrix();
            let aimed = plan.aim(1, world, &[parent, world], &nodes[1].node, |_| false).unwrap();
            let eye = aimed.w_axis.truncate();
            let view = crate::values::node_view(1, &nodes, &[parent, aimed]).unwrap();
            let ray = view.inverse().transform_vector3(Vec3::NEG_Z).normalize();
            assert!(ray.abs_diff_eq((target - eye).normalize(), 1e-5), "mirror {mirror}: ray {ray}");
        }
    }
    #[test]
    fn every_node_kind_composes_aim_with_local_rotation() {
        for kind in ["node","mesh","asset","camera","light"] {
            let mut value=serde_json::json!({"type":kind,"name":"aimed","target":[1,0,-1],"rotation":{"euler":[0,0,0.4]},"scale":[2,3,4]});
            match kind {
                "mesh" => {value["geometry"]="g".into();},
                "asset" => {value["file"]="model.gltf".into();},
                "light" => {value["shape"]="environment".into();},
                _ => {}
            }
            let mut nodes=nodes(serde_json::json!([value]));
            let plan=Plan::compile(&mut nodes).unwrap();
            let expected=Mat4::look_to_rh(Vec3::ZERO,Vec3::new(1.,0.,-1.).normalize(),Vec3::Y).inverse()
                * Mat4::from_rotation_z(0.4) * Mat4::from_scale(Vec3::new(2.,3.,4.));
            let actual=plan.aim(0,nodes[0].world,&[nodes[0].world],&nodes[0].node,|_|false).unwrap();
            assert!(actual.abs_diff_eq(expected,1e-6),"{kind}: {actual:?}");
        }
    }
    #[test]
    fn aiming_preserves_direction_at_large_world_translations() {
        let mut nodes=nodes(serde_json::json!([{"type":"camera","name":"camera","target":[100000096,100000064,99999872],"translation":[100000000,100000000,100000000]}]));
        let plan=Plan::compile(&mut nodes).unwrap();let world=nodes[0].world;
        let aimed=plan.aim(0,world,&[world],&nodes[0].node,|_|false).unwrap();
        assert!(aimed.transform_vector3(Vec3::NEG_Z).normalize().abs_diff_eq(Vec3::new(96.,64.,-128.).normalize(),1e-6));
    }

    #[test]
    fn point_targets_remain_in_world_space_when_the_parent_moves() {
        let mut nodes=nodes(serde_json::json!([
            {"type":"camera","name":"camera","target":[0,0,0],"translation":[1,0,3],"scale":[2,3,4]},
            {"type":"node","name":"rig"}]));
        nodes[0].parent=Some(1);
        nodes[1].dynamic=true;
        let plan=Plan::compile(&mut nodes).unwrap();
        for x in [5.,10.] {
            let parent=Mat4::from_translation(Vec3::new(x,0.,0.));
            let world=parent*nodes[0].world;
            let aimed=plan.aim(0,world,&[world,parent],&nodes[0].node,|_|false).unwrap();
            assert!(aimed.transform_vector3(Vec3::NEG_Z).normalize().abs_diff_eq(-world.w_axis.truncate().normalize(),1e-6));
            assert!(aimed.to_scale_rotation_translation().0.abs_diff_eq(Vec3::new(2.,3.,4.),1e-6));
        }
    }
    #[test]
    fn targets_order_dependencies_propagate_motion_and_keep_scale() {
        let mut nodes = nodes(serde_json::json!([
            {"type":"camera","name":"camera","target":"subject","scale":[2,3,4]},
            {"type":"node","name":"subject","translation":[1,0,-1]}
        ]));
        nodes[1].dynamic = true;
        let plan = Plan::compile(&mut nodes).unwrap();
        assert_eq!(plan.order, [1, 0]);
        assert!(nodes[0].dynamic);
        let worlds = nodes.iter().map(|n| n.world).collect::<Vec<_>>();
        let aimed = plan.aim(0, worlds[0], &worlds, &nodes[0].node, |_| false).unwrap();
        let direction = aimed.transform_vector3(Vec3::NEG_Z).normalize();
        assert!(direction.abs_diff_eq(Vec3::new(1.,0.,-1.).normalize(), 1e-6));
        assert!(aimed.to_scale_rotation_translation().0.abs_diff_eq(Vec3::new(2.,3.,4.), 1e-6));
    }
    #[test]
    fn missing_and_cyclic_targets_are_errors() {
        for value in [
            serde_json::json!([{"type":"camera","name":"cam","target":"missing"}]),
            serde_json::json!([{"type":"camera","name":"a","target":"b"},{"type":"light","name":"b","shape":"sun","target":"a"}]),
        ] { assert!(Plan::compile(&mut nodes(value)).is_err()); }
        let mut nodes = nodes(serde_json::json!([{"type":"camera","name":"cam","target":"child"},{"type":"node","name":"child"}]));
        nodes[1].parent = Some(0);
        assert!(Plan::compile(&mut nodes).unwrap_err().to_string().contains("cycle"));
    }
    #[test]
    fn focus_uses_absolute_view_axis_distance_instead_of_radial_distance() {
        let camera = Mat4::from_translation(Vec3::new(1.,2.,3.));
        assert_eq!(focus_distance(camera, Mat4::from_translation(Vec3::new(8.,9.,-2.))), 5.);
        assert_eq!(focus_distance(camera, Mat4::from_translation(Vec3::new(8.,9.,8.))), 5.);
    }
}
