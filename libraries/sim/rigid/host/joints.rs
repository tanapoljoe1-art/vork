//! Resolve authored attachment frames once. GPU rows address COMs, while
//! scene frames are authored at the render pivot of a body or collider node.
use super::{check_keys, solids::numbers};
use anyhow::{Context, Result, ensure};
use glam::{DQuat, DVec3};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Revolute = 0,
    Prismatic = 1,
    Spherical = 2,
    Fixed = 3,
    Distance = 4,
    Glue = 5,
    Piston = 6,
    Generic = 7,
    GenericSpring = 8,
    Motor = 9,
    ConeTwist = 10,
}

const FLAG_DISABLE_COLLISIONS: u32 = 1 << 0;
const FLAG_LIN_SPRING_BASE: u32 = 1;
const FLAG_ANG_SPRING_BASE: u32 = 4;
const FLAG_MOTOR_LIN: u32 = 1 << 7;
const FLAG_MOTOR_ANG: u32 = 1 << 8;
const FLAG_LIN_LIMIT_BASE: u32 = 9;
const FLAG_ANG_LIMIT_BASE: u32 = 12;
const FLAG_CONE_SWING: u32 = 1 << 15;
const FLAG_CONE_TWIST: u32 = 1 << 16;
const FLAG_ANG_MODE_SHIFT: u32 = 17;
const FLAG_MOTOR_ACTIVE: u32 = 1 << 20;
const FLAG_ALL_LOCKED: u32 = 1 << 21;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SpringAxis {
    pub stiffness: f32,
    pub damping: f32,
    pub target: f32,
}

#[derive(Debug)]
pub(super) struct Frame {
    pub translation: DVec3,
    pub rotation: DQuat,
}

impl Frame {
    fn read(value: Option<&Value>, path: &str) -> Result<Self> {
        let mut frame = Self {
            translation: DVec3::ZERO,
            rotation: DQuat::IDENTITY,
        };
        if let Some(value) = value {
            let object = value
                .as_object()
                .with_context(|| format!("{path}: give a local attachment frame"))?;
            check_keys(
                object,
                path,
                vork_scene::libraries::builders::schema_keys::<vork_scene::libraries::sim::RigidFrame>(),
            )?;
            if let Some(translation) = object.get("translation") {
                frame.translation = DVec3::from_array(
                    numbers(translation).with_context(|| format!("{path}.translation"))?,
                );
                ensure!(
                    frame.translation.as_vec3().is_finite(),
                    "{path}.translation: give finite metres"
                );
            }
            if let Some(rotation) = object.get("rotation") {
                let q = vork_scene::v2::Rotation::parse(rotation)
                    .with_context(|| format!("{path}.rotation"))?;
                frame.rotation = DQuat::from_array(q.map(f64::from));
                ensure!(
                    frame.rotation.is_finite() && (frame.rotation.length_squared() - 1.).abs() < 1e-5,
                    "{path}.rotation: give a unit xyzw quaternion or {{\"euler\": [x,y,z]}}"
                );
                frame.rotation = frame.rotation.normalize();
            }
        }
        Ok(frame)
    }
}

pub(super) const WORLD: u32 = u32::MAX;

#[derive(Debug)]
pub(super) struct Joint {
    pub kind: Kind,
    pub a: u32,
    pub b: u32,
    pub frame_a: Frame,
    pub frame_b: Frame,
    pub limits: Option<[f32; 2]>,
    pub linear_limits: [Option<[f32; 2]>; 3],
    pub angular_limits: [Option<[f32; 2]>; 3],
    pub linear_spring: [Option<SpringAxis>; 3],
    pub angular_spring: [Option<SpringAxis>; 3],
    pub linear_velocity: Option<f32>,
    pub angular_velocity: Option<f32>,
    pub max_force: Option<f32>,
    pub max_torque: Option<f32>,
    pub swing_limits: Option<[f32; 2]>,
    pub twist_limits: Option<[f32; 2]>,
    pub disable_collisions: bool,
    pub break_force: Option<f32>,
    pub break_torque: Option<f32>,
}

fn read_axis_limits(value: &Value, path: &str, only_x: bool) -> Result<[Option<[f32; 2]>; 3]> {
    let obj = value
        .as_object()
        .with_context(|| format!("{path}: give an object with optional x, y, z [lower, upper] bounds"))?;
    check_keys(
        obj,
        path,
        vork_scene::libraries::builders::schema_keys::<vork_scene::libraries::sim::RigidAxisLimits>(),
    )?;
    let mut out = [None; 3];
    for (idx, axis) in ["x", "y", "z"].into_iter().enumerate() {
        let Some(v) = obj.get(axis) else { continue };
        if v.is_null() { continue; }
        ensure!(
            !only_x || idx == 0,
            "{path}.{axis}: piston joints only allow limits on the x axis"
        );
        let [lo, hi] = numbers(v).with_context(|| format!("{path}.{axis}"))?;
        ensure!(
            lo <= hi && (lo as f32).is_finite() && (hi as f32).is_finite(),
            "{path}.{axis}: give two ordered finite bounds"
        );
        out[idx] = Some([lo as f32, hi as f32]);
    }
    Ok(out)
}

fn read_axis_springs(value: &Value, path: &str) -> Result<[Option<SpringAxis>; 3]> {
    let obj = value
        .as_object()
        .with_context(|| format!("{path}: give an object with optional x, y, z spring settings"))?;
    check_keys(
        obj,
        path,
        vork_scene::libraries::builders::schema_keys::<vork_scene::libraries::sim::RigidAxisSprings>(),
    )?;
    let mut out = [None; 3];
    for (idx, axis) in ["x", "y", "z"].into_iter().enumerate() {
        let Some(v) = obj.get(axis) else { continue };
        if v.is_null() { continue; }
        let axis_path = format!("{path}.{axis}");
        let sp = v
            .as_object()
            .with_context(|| format!("{axis_path}: give a spring object with stiffness and optional damping, target"))?;
        check_keys(
            sp,
            &axis_path,
            vork_scene::libraries::builders::schema_keys::<vork_scene::libraries::sim::RigidSpringAxis>(),
        )?;
        let stiffness = sp
            .get("stiffness")
            .and_then(Value::as_f64)
            .map(|n| n as f32)
            .filter(|n| n.is_finite() && *n >= 0.)
            .with_context(|| format!("{axis_path}.stiffness: give a nonnegative finite stiffness"))?;
        let damping = sp
            .get("damping")
            .map(|v| {
                v.as_f64()
                    .map(|n| n as f32)
                    .filter(|n| n.is_finite() && *n >= 0.)
                    .with_context(|| format!("{axis_path}.damping: give a nonnegative finite damping"))
            })
            .transpose()?
            .unwrap_or(0.);
        let target = sp
            .get("target")
            .map(|v| {
                v.as_f64()
                    .map(|n| n as f32)
                    .filter(|n| n.is_finite())
                    .with_context(|| format!("{axis_path}.target: give a finite equilibrium offset"))
            })
            .transpose()?
            .unwrap_or(0.);
        out[idx] = Some(SpringAxis { stiffness, damping, target });
    }
    Ok(out)
}

pub(super) fn read(
    value: &Value,
    bodies: &BTreeMap<&str, usize>,
    colliders: &BTreeMap<&str, usize>,
) -> Result<Vec<Joint>> {
    let list = value
        .as_array()
        .context("options.joint: give a list of joints")?;
    let mut degree = BTreeMap::new();
    list.iter().enumerate().map(|(i, row)| {
        let path = format!("options.joint[{i}]");
        let obj = row.as_object().with_context(|| format!("{path}: give a joint object"))?;
        check_keys(
            obj,
            &path,
            vork_scene::libraries::builders::schema_keys::<vork_scene::libraries::sim::RigidJoint>(),
        )?;
        let kind = match row["type"].as_str() {
            Some("revolute") => Kind::Revolute,
            Some("prismatic") => Kind::Prismatic,
            Some("spherical") => Kind::Spherical,
            Some("fixed") => Kind::Fixed,
            Some("glue") => Kind::Glue,
            Some("distance") => Kind::Distance,
            Some("piston") => Kind::Piston,
            Some("generic") => Kind::Generic,
            Some("generic_spring") => Kind::GenericSpring,
            Some("motor") => Kind::Motor,
            Some("cone_twist") => Kind::ConeTwist,
            _ => anyhow::bail!(
                "{path}.type: choose revolute, prismatic, spherical, fixed, glue, distance, piston, generic, generic_spring, motor or cone_twist"
            ),
        };
        let body = |key: &str| -> Result<u32> {
            let name = row[key].as_str();
            let id = name.and_then(|n| bodies.get(n)).with_context(|| format!(
                "{path}.{key}: unknown body {}. Name the body with body.name, then use that name as the endpoint.", row[key]))?;
            Ok(u32::try_from(*id)?)
        };
        let a = body("a")?;
        let b = if row["b"] == "world" { WORLD }
            else if let Some(node) = row["b"].as_object() {
                check_keys(
                    node,
                    &format!("{path}.b"),
                    vork_scene::libraries::builders::schema_keys::<vork_scene::libraries::sim::ColliderNode>(),
                )?;
                let name = row["b"]["node"].as_str().with_context(|| format!("{path}.b.node: give a collider node name"))?;
                u32::try_from(*colliders.get(name).with_context(|| format!("{path}.b.node: no declared collider {name:?}"))?)?
            } else { body("b")? };
        ensure!(a != b, "{path}: give two distinct endpoints");
        for (key, id) in [("a", a), ("b", b)] {
            if id == WORLD || row[key].is_object() { continue; }
            let count = degree.entry(id).or_insert(0);
            *count += 1;
            let limit = vork_limits::MAX_RIGID_JOINTS_PER_BODY;
            ensure!(*count <= limit, "{path}.{key}: body {} exceeds the limit of {limit} joints per dynamic body", row[key]);
        }
        let limits = obj.get("limits").map(|v| -> Result<[f32; 2]> {
            ensure!(
                matches!(kind, Kind::Revolute | Kind::Prismatic | Kind::Distance),
                "{path}.limits: this joint type has no scalar limits (use linear_limits/angular_limits for piston/generic/generic_spring, or swing_limits/twist_limits for cone_twist)"
            );
            let [lo, hi] = numbers(v).with_context(|| format!("{path}.limits"))?;
            ensure!(lo <= hi && (lo as f32).is_finite() && (hi as f32).is_finite(), "{path}.limits: give two ordered finite bounds");
            ensure!(kind != Kind::Distance || lo >= 0., "{path}.limits: distance cannot be negative");
            Ok([lo as f32, hi as f32])
        }).transpose()?;
        ensure!(kind != Kind::Distance || limits.is_some(), "{path}.limits: give [min,max] separation in metres");

        let linear_limits = match obj.get("linear_limits") {
            Some(v) => {
                ensure!(
                    matches!(kind, Kind::Piston | Kind::Generic | Kind::GenericSpring),
                    "{path}.linear_limits: linear_limits applies only to piston, generic or generic_spring joints"
                );
                read_axis_limits(v, &format!("{path}.linear_limits"), kind == Kind::Piston)?
            }
            None => [None; 3],
        };
        let angular_limits = match obj.get("angular_limits") {
            Some(v) => {
                ensure!(
                    matches!(kind, Kind::Piston | Kind::Generic | Kind::GenericSpring),
                    "{path}.angular_limits: angular_limits applies only to piston, generic or generic_spring joints"
                );
                read_axis_limits(v, &format!("{path}.angular_limits"), kind == Kind::Piston)?
            }
            None => [None; 3],
        };
        let linear_spring = match obj.get("linear_spring") {
            Some(v) => {
                ensure!(
                    kind == Kind::GenericSpring,
                    "{path}.linear_spring: linear_spring applies only to generic_spring joints"
                );
                read_axis_springs(v, &format!("{path}.linear_spring"))?
            }
            None => [None; 3],
        };
        let angular_spring = match obj.get("angular_spring") {
            Some(v) => {
                ensure!(
                    kind == Kind::GenericSpring,
                    "{path}.angular_spring: angular_spring applies only to generic_spring joints"
                );
                read_axis_springs(v, &format!("{path}.angular_spring"))?
            }
            None => [None; 3],
        };

        let finite_number = |key: &str| {
            obj.get(key)
                .map(|v| {
                    v.as_f64()
                        .map(|n| n as f32)
                        .filter(|n| n.is_finite())
                        .with_context(|| format!("{path}.{key}: give a finite number"))
                })
                .transpose()
        };
        let threshold = |key: &str| {
            obj.get(key)
                .map(|v| {
                    v.as_f64()
                        .map(|n| n as f32)
                        .filter(|n| n.is_finite() && *n > 0.)
                        .with_context(|| format!("{path}.{key}: give a positive finite threshold"))
                })
                .transpose()
        };

        let linear_velocity = finite_number("linear_velocity")?;
        let angular_velocity = finite_number("angular_velocity")?;
        let max_force = threshold("max_force")?;
        let max_torque = threshold("max_torque")?;
        if linear_velocity.is_some() || angular_velocity.is_some() || max_force.is_some() || max_torque.is_some() {
            ensure!(
                kind == Kind::Motor,
                "{path}: linear_velocity, angular_velocity, max_force and max_torque apply only to motor joints"
            );
        }
        if kind == Kind::Motor {
            ensure!(
                linear_velocity.is_some() || angular_velocity.is_some(),
                "{path}: motor joints require linear_velocity and/or angular_velocity"
            );
            ensure!(
                max_force.is_none() || linear_velocity.is_some(),
                "{path}.max_force: set linear_velocity to enable the linear motor"
            );
            ensure!(
                max_torque.is_none() || angular_velocity.is_some(),
                "{path}.max_torque: set angular_velocity to enable the angular motor"
            );
        }

        let swing_limits = obj.get("swing_limits").map(|v| -> Result<[f32; 2]> {
            ensure!(kind == Kind::ConeTwist, "{path}.swing_limits: swing_limits applies only to cone_twist joints");
            let [sy, sz] = numbers(v).with_context(|| format!("{path}.swing_limits"))?;
            let pi = std::f64::consts::PI;
            ensure!(
                sy.is_finite() && sz.is_finite() && (0. ..=pi).contains(&sy) && (0. ..=pi).contains(&sz),
                "{path}.swing_limits: give two swing angles in [0, pi] radians"
            );
            Ok([sy as f32, sz as f32])
        }).transpose()?;
        let twist_limits = obj.get("twist_limits").map(|v| -> Result<[f32; 2]> {
            ensure!(kind == Kind::ConeTwist, "{path}.twist_limits: twist_limits applies only to cone_twist joints");
            let [lo, hi] = numbers(v).with_context(|| format!("{path}.twist_limits"))?;
            ensure!(
                lo <= hi && (lo as f32).is_finite() && (hi as f32).is_finite(),
                "{path}.twist_limits: give two ordered finite twist bounds in radians"
            );
            Ok([lo as f32, hi as f32])
        }).transpose()?;

        let disable_collisions = obj
            .get("disable_collisions")
            .map(|v| v.as_bool().with_context(|| format!("{path}.disable_collisions: give true or false")))
            .transpose()?
            .unwrap_or(true);

        let mut force = threshold("break_force")?;
        let mut torque = threshold("break_torque")?;
        if obj.contains_key("area") || obj.contains_key("strength") {
            ensure!(kind == Kind::Glue, "{path}: area and strength apply only to glue joints");
            let positive = |key: &str| row[key].as_f64().filter(|x| x.is_finite() && *x > 0.)
                .with_context(|| format!("{path}.{key}: give a positive finite number"));
            let area = positive("area")?;
            let capacity = positive("strength")? * area;
            let section_radius = (area / std::f64::consts::PI).sqrt();
            for (value, derived, key) in [
                (&mut force, capacity, "break_force"),
                (&mut torque, capacity * section_radius / 4., "break_torque"),
            ] {
                let n = value.get_or_insert(derived as f32);
                ensure!(n.is_finite() && *n > 0., "{path}.{key}: derived threshold is outside the solver range");
            }
        }
        Ok(Joint {
            kind, a, b,
            frame_a: Frame::read(obj.get("frame_a"), &format!("{path}.frame_a"))?,
            frame_b: Frame::read(obj.get("frame_b"), &format!("{path}.frame_b"))?,
            limits,
            linear_limits,
            angular_limits,
            linear_spring,
            angular_spring,
            linear_velocity,
            angular_velocity,
            max_force,
            max_torque,
            swing_limits,
            twist_limits,
            disable_collisions,
            break_force: force,
            break_torque: torque,
        })
    }).collect()
}

/// Adjacent authored joints conflict only at writable bodies. A deterministic
/// colour per edge stays valid when contacts join islands or thresholds remove edges.
pub(super) fn columns(
    joints: &[Joint],
    active: usize,
    centres: &[f64],
) -> Result<(BTreeMap<String, crate::sim::Rows>, usize)> {
    use crate::sim::Rows;
    use std::collections::BTreeSet;
    let mut used = vec![BTreeSet::new(); active];
    let mut adjacent = vec![Vec::new(); active];
    let mut colors = Vec::new();
    let mut color_count = 0;
    let mut endpoints = Vec::new();
    let mut settings = Vec::new();
    let mut flags_col = Vec::new();
    let mut translation = Vec::new();
    let mut rotation = Vec::new();
    let mut limits = Vec::new();
    let mut dof_limits = Vec::new();
    let mut dof_spring = Vec::new();
    for (index, j) in joints.iter().enumerate() {
        let (a, b) = (j.a as usize, j.b as usize);
        let color = (0..)
            .find(|c| !used[a].contains(c) && !used.get(b).is_some_and(|set| set.contains(c)))
            .unwrap();
        used[a].insert(color);
        adjacent[a].push(index as u64);
        if b < active {
            used[b].insert(color);
            adjacent[b].push(index as u64);
        }
        colors.push(color as u64);
        color_count = color_count.max(color + 1);
        endpoints.extend([u64::from(j.a), u64::from(j.b)]);
        settings.push(j.kind as u64);

        let mut flags = 0u32;
        if j.disable_collisions {
            flags |= FLAG_DISABLE_COLLISIONS;
        }
        let mut slot_lim = [[-f32::MAX, f32::MAX]; 6];
        let mut slot_spr = [[0.0_f32; 4]; 6];
        match j.kind {
            Kind::Fixed | Kind::Glue => {
                flags |= FLAG_ALL_LOCKED;
            }
            Kind::Piston => {
                if let Some([lo, hi]) = j.linear_limits[0] {
                    flags |= 1 << FLAG_LIN_LIMIT_BASE;
                    slot_lim[0] = [lo, hi];
                }
                if let Some([lo, hi]) = j.angular_limits[0] {
                    flags |= 1 << FLAG_ANG_LIMIT_BASE;
                    slot_lim[3] = [lo, hi];
                }
            }
            Kind::Generic | Kind::GenericSpring => {
                let mut all_locked = true;
                for axis in 0..3 {
                    if let Some([lo, hi]) = j.linear_limits[axis] {
                        flags |= 1 << (FLAG_LIN_LIMIT_BASE + axis as u32);
                        slot_lim[axis] = [lo, hi];
                        if lo != hi { all_locked = false; }
                    } else {
                        all_locked = false;
                    }
                    if let Some([lo, hi]) = j.angular_limits[axis] {
                        flags |= 1 << (FLAG_ANG_LIMIT_BASE + axis as u32);
                        slot_lim[3 + axis] = [lo, hi];
                        if lo != hi { all_locked = false; }
                    } else {
                        all_locked = false;
                    }
                    if let Some(sp) = j.linear_spring[axis] {
                        flags |= 1 << (FLAG_LIN_SPRING_BASE + axis as u32);
                        slot_spr[axis] = [sp.stiffness, sp.damping, sp.target, 0.];
                    }
                    if let Some(sp) = j.angular_spring[axis] {
                        flags |= 1 << (FLAG_ANG_SPRING_BASE + axis as u32);
                        slot_spr[3 + axis] = [sp.stiffness, sp.damping, sp.target, 0.];
                    }
                }
                if all_locked {
                    flags |= FLAG_ALL_LOCKED;
                }
                // Classify gimbal-free angular mode when 2 or 3 angular axes are locked at [0, 0] without springs.
                let locked_zero = |axis: usize| {
                    j.angular_limits[axis] == Some([0., 0.]) && j.angular_spring[axis].is_none()
                };
                let ang_mode = match (locked_zero(0), locked_zero(1), locked_zero(2)) {
                    (true, true, true) => 1u32,
                    (false, true, true) => 2u32,
                    (true, false, true) => 3u32,
                    (true, true, false) => 4u32,
                    _ => 0u32,
                };
                flags |= ang_mode << FLAG_ANG_MODE_SHIFT;
            }
            Kind::Motor => {
                if let Some(v) = j.linear_velocity {
                    flags |= FLAG_MOTOR_LIN;
                    slot_lim[0] = [v, j.max_force.unwrap_or(f32::MAX)];
                    if v != 0. { flags |= FLAG_MOTOR_ACTIVE; }
                }
                if let Some(w) = j.angular_velocity {
                    flags |= FLAG_MOTOR_ANG;
                    slot_lim[3] = [w, j.max_torque.unwrap_or(f32::MAX)];
                    if w != 0. { flags |= FLAG_MOTOR_ACTIVE; }
                }
            }
            Kind::ConeTwist => {
                if let Some([lo, hi]) = j.twist_limits {
                    flags |= FLAG_CONE_TWIST;
                    slot_lim[3] = [lo, hi];
                }
                if let Some([sy, sz]) = j.swing_limits {
                    flags |= FLAG_CONE_SWING;
                    slot_lim[4] = [sy, sz];
                }
                if j.swing_limits == Some([0., 0.]) && j.twist_limits.is_some_and(|[lo, hi]| lo == hi) {
                    flags |= FLAG_ALL_LOCKED;
                }
            }
            Kind::Revolute | Kind::Prismatic | Kind::Spherical | Kind::Distance => {}
        }
        flags_col.push(u64::from(flags));
        for pair in slot_lim {
            dof_limits.extend(pair.map(f64::from));
        }
        for sp in slot_spr {
            dof_spring.extend(sp.map(f64::from));
        }

        for (endpoint, frame) in [(j.a, &j.frame_a), (j.b, &j.frame_b)] {
            let centre = if endpoint == WORLD {
                DVec3::ZERO
            } else {
                DVec3::from_slice(&centres[3 * endpoint as usize..])
            };
            let pivot = frame.translation - centre;
            ensure!(
                pivot.as_vec3().is_finite(),
                "options.joint[{index}]: attachment is outside the solver's coordinate range"
            );
            translation.extend(pivot.to_array());
            rotation.extend(frame.rotation.to_array());
        }
        let [lo, hi] = j.limits.unwrap_or([-f32::MAX, f32::MAX]);
        limits.extend(
            [
                lo,
                hi,
                j.break_force.unwrap_or(f32::MAX),
                j.break_torque.unwrap_or(f32::MAX),
            ]
            .map(f64::from),
        );
    }
    let mut offsets = vec![0];
    let mut edges = Vec::new();
    for list in adjacent {
        edges.extend(list);
        offsets.push(edges.len() as u64);
    }
    let mut by_color = vec![Vec::new(); color_count];
    for (index, &c) in colors.iter().enumerate() {
        by_color[c as usize].push(index as u64);
    }
    let mut color_offsets = vec![0u64];
    let mut color_rows = Vec::with_capacity(joints.len());
    for bucket in by_color {
        color_rows.extend(bucket);
        color_offsets.push(color_rows.len() as u64);
    }
    let columns = [
        ("joint_endpoint", Rows::wholes(endpoints)),
        ("joint_kind", Rows::wholes(settings)),
        ("joint_flags", Rows::wholes(flags_col)),
        ("joint_translation", Rows::floats(3, translation)),
        ("joint_rotation", Rows::floats(4, rotation)),
        ("joint_limits", Rows::floats(4, limits)),
        ("joint_dof_limits", Rows::floats(2, dof_limits)),
        ("joint_dof_spring", Rows::floats(4, dof_spring)),
        ("joint_color", Rows::wholes(colors)),
        ("joint_color_offsets", Rows::wholes(color_offsets)),
        ("joint_color_rows", Rows::wholes(color_rows)),
        ("joint_offsets", Rows::wholes(offsets)),
        ("joint_edges", Rows::wholes(edges)),
    ];
    Ok((
        columns
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect(),
        color_count,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn attachment_frames_use_centres_of_mass_and_prescribed_nodes_keep_their_pose() -> Result<()> {
        let bodies = BTreeMap::from([("A", 0), ("B", 1)]);
        let nodes = BTreeMap::from([("gate", 2)]);
        let links = read(
            &json!([
                {"type":"fixed","a":"A","b":"B","frame_a":{"translation":[2,0,0]},"break_force":20},
                {"type":"spherical","a":"A","b":{"node":"gate"},"break_torque":10},
                {"type":"distance","a":"B","b":"world","limits":[0,3]}
            ]),
            &bodies,
            &nodes,
        )?;
        let (columns, colors) = columns(&links, 2, &[1., 0., 0., 0., 0., 0., -1., 0., 0.])?;
        assert_eq!(colors, 2);
        assert_eq!(
            columns["joint_color"],
            crate::sim::Rows::wholes(vec![0, 1, 1])
        );
        assert_eq!(
            columns["joint_endpoint"],
            crate::sim::Rows::wholes(vec![0, 1, 0, 2, 1, u64::from(WORLD)])
        );
        assert_eq!(
            columns["joint_translation"].number(0),
            crate::sim::Number::Float(1.)
        );
        assert_eq!(
            columns["joint_translation"].number(9),
            crate::sim::Number::Float(1.)
        );
        Ok(())
    }

    #[test]
    fn degree_counts_either_dynamic_endpoint_and_excludes_shared_anchors() -> Result<()> {
        let limit = vork_limits::MAX_RIGID_JOINTS_PER_BODY;
        let names: Vec<_> = (0..=limit).map(|i| format!("spoke{i}")).collect();
        let bodies: BTreeMap<_, _> = names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .chain([("hub", names.len())])
            .collect();
        let nodes = BTreeMap::from([("gate", bodies.len())]);
        for anchor in [json!("world"), json!({"node":"gate"})] {
            let rows: Vec<_> = names
                .iter()
                .map(|n| json!({"type":"fixed","a":n,"b":anchor}))
                .collect();
            read(&json!(rows), &bodies, &nodes)?;
        }
        let mut rows: Vec<_> = names[..limit]
            .iter()
            .enumerate()
            .map(|(i, n)| {
                if i % 2 == 0 {
                    json!({"type":"fixed","a":"hub","b":n})
                } else {
                    json!({"type":"fixed","a":n,"b":"hub"})
                }
            })
            .collect();
        read(&json!(rows), &bodies, &nodes)?;
        rows.push(json!({"type":"fixed","a":names[limit],"b":"hub"}));
        let error = read(&json!(rows), &bodies, &nodes).unwrap_err().to_string();
        assert!(error.contains(&format!("options.joint[{limit}].b")) && error.contains("hub"));
        Ok(())
    }

    #[test]
    fn glue_capacities_follow_face_area_and_allow_independent_overrides() -> Result<()> {
        let area = std::f64::consts::PI;
        let row = json!({"type":"glue","a":"A","b":"world","area":area,"strength":100.});
        let mut custom = row.clone();
        custom["break_force"] = json!(7.);
        let links = read(&json!([row, custom]), &BTreeMap::from([("A", 0)]), &BTreeMap::new())?;
        assert_eq!(links[0].break_force, Some((area * 100.) as f32));
        assert_eq!(links[1].break_force, Some(7.));
        for link in links { assert_eq!(link.break_torque, Some((area * 25.) as f32)); }
        Ok(())
    }

    #[test]
    fn joint_frames_accept_euler_rotation_matching_node_rotation() -> Result<()> {
        let bodies = BTreeMap::from([("A", 0), ("B", 1)]);
        let angles_a = [0.3_f32, -0.4, 1.2];
        let angles_b = [0.0_f32, std::f32::consts::FRAC_PI_2, 0.0];
        let raw: Value = serde_json::from_str(&format!(
            r#"[{{"type":"revolute","a":"A","b":"B","frame_a":{{"rotation":{{"euler":[0.3,-0.4,1.2]}}}},"frame_b":{{"rotation":{{"euler":[0,{},0]}}}}}}]"#,
            std::f32::consts::FRAC_PI_2
        ))?;
        let links = read(&raw, &bodies, &BTreeMap::new())?;
        for (got, angles) in [
            (links[0].frame_a.rotation, angles_a),
            (links[0].frame_b.rotation, angles_b),
        ] {
            let want = vork_scene::v2::Rotation::Euler { euler: angles }.quaternion();
            for (g, w) in got.to_array().into_iter().zip(want) {
                assert!((g - f64::from(w)).abs() < 1e-6, "got {g}, want {w}");
            }
        }
        Ok(())
    }

    #[test]
    fn invalid_limits_and_strengths_name_the_row_and_field() {
        for (kind, key, value) in [
            ("distance", "limits", json!([-1, 1])),
            ("prismatic", "limits", json!([1, 0])),
            ("fixed", "limits", json!([0, 1])),
            ("fixed", "break_force", json!(0)),
            ("spherical", "break_torque", json!(-2)),
            ("revolute", "frame_a", json!({"rotation":[0,0,0,0]})),
            ("revolute", "frame_a", json!({"rotation":{"euler":[0,0]}})),
            ("revolute", "frame_b", json!({"rotation":{"euler":[0,0,0],"order":"ZYX"}})),
            ("revolute", "frame_b", json!({"rotation":{"euler":[1e40,0,0]}})),
        ] {
            let mut row = json!({"type":kind,"a":"A","b":"world"});
            row[key] = value;
            let err =
                read(&json!([row]), &BTreeMap::from([("A", 0)]), &BTreeMap::new()).unwrap_err();
            assert!(
                format!("{err:#}").contains(&format!("options.joint[0].{key}")),
                "{err:#}"
            );
        }
    }

    #[test]
    fn blender_joint_types_encode_flags_limits_springs_motors_and_cone_twist() -> Result<()> {
        let bodies = BTreeMap::from([("A", 0), ("B", 1)]);
        let links = read(
            &json!([
                {
                    "type": "piston", "a": "A", "b": "world",
                    "linear_limits": {"x": [-0.5, 0.5]},
                    "angular_limits": {"x": [-0.3, 0.3]}
                },
                {
                    "type": "generic", "a": "A", "b": "B",
                    "linear_limits": {"x": [0, 0], "y": [0, 0], "z": [0, 0]},
                    "angular_limits": {"x": [0, 0], "y": [-1.5, 1.5], "z": [0, 0]},
                    "disable_collisions": false
                },
                {
                    "type": "generic_spring", "a": "A", "b": "world",
                    "linear_limits": {"x": [0, 0], "y": [-0.2, 0.2], "z": [0, 0]},
                    "angular_limits": {"x": [0, 0], "y": [0, 0], "z": [0, 0]},
                    "linear_spring": {"y": {"stiffness": 120.0, "damping": 8.0, "target": 0.05}},
                    "break_force": 500.0
                },
                {
                    "type": "motor", "a": "A", "b": "world",
                    "angular_velocity": 6.0, "max_torque": 25.0
                },
                {
                    "type": "cone_twist", "a": "A", "b": "B",
                    "swing_limits": [0.8, 0.5], "twist_limits": [-0.4, 0.4]
                }
            ]),
            &bodies,
            &BTreeMap::new(),
        )?;
        let (cols, _) = columns(&links, 2, &[0.; 6])?;
        assert_eq!(
            cols["joint_kind"],
            crate::sim::Rows::wholes(vec![6, 7, 8, 9, 10])
        );
        // Piston: disable_collisions + lin_x + ang_x
        let f_piston = match cols["joint_flags"].number(0) {
            crate::sim::Number::Whole(v) => v as u32,
            _ => unreachable!(),
        };
        assert_ne!(f_piston & FLAG_DISABLE_COLLISIONS, 0);
        assert_ne!(f_piston & (1 << FLAG_LIN_LIMIT_BASE), 0);
        assert_ne!(f_piston & (1 << FLAG_ANG_LIMIT_BASE), 0);
        // Generic door around Y: disable_collisions=false, ang_mode=3 (Y single axis)
        let f_gen = match cols["joint_flags"].number(1) {
            crate::sim::Number::Whole(v) => v as u32,
            _ => unreachable!(),
        };
        assert_eq!(f_gen & FLAG_DISABLE_COLLISIONS, 0);
        assert_eq!((f_gen >> FLAG_ANG_MODE_SHIFT) & 7, 3);
        // GenericSpring: lin spring Y enabled, ang_mode=1 (all 3 angular locked at 0)
        let f_spr = match cols["joint_flags"].number(2) {
            crate::sim::Number::Whole(v) => v as u32,
            _ => unreachable!(),
        };
        assert_ne!(f_spr & (1 << (FLAG_LIN_SPRING_BASE + 1)), 0);
        assert_eq!((f_spr >> FLAG_ANG_MODE_SHIFT) & 7, 1);
        // Motor: angular motor active
        let f_mot = match cols["joint_flags"].number(3) {
            crate::sim::Number::Whole(v) => v as u32,
            _ => unreachable!(),
        };
        assert_ne!(f_mot & FLAG_MOTOR_ANG, 0);
        assert_ne!(f_mot & FLAG_MOTOR_ACTIVE, 0);
        // ConeTwist: both swing and twist enabled
        let f_cone = match cols["joint_flags"].number(4) {
            crate::sim::Number::Whole(v) => v as u32,
            _ => unreachable!(),
        };
        assert_ne!(f_cone & FLAG_CONE_SWING, 0);
        assert_ne!(f_cone & FLAG_CONE_TWIST, 0);
        Ok(())
    }

    #[test]
    fn rejects_invalid_blender_joint_options() {
        let bodies = BTreeMap::from([("A", 0)]);
        for row in [
            json!({"type":"piston","a":"A","b":"world","linear_limits":{"y":[0,0]}}),
            json!({"type":"piston","a":"A","b":"world","limits":[-1,1]}),
            json!({"type":"generic","a":"A","b":"world","linear_spring":{"y":{"stiffness":10}}}),
            json!({"type":"generic_spring","a":"A","b":"world","linear_spring":{"x":{"stiffness":-1}}}),
            json!({"type":"motor","a":"A","b":"world"}),
            json!({"type":"motor","a":"A","b":"world","max_force":10}),
            json!({"type":"motor","a":"A","b":"world","linear_velocity":2,"max_torque":10}),
            json!({"type":"cone_twist","a":"A","b":"world","swing_limits":[-0.1,0.5]}),
            json!({"type":"cone_twist","a":"A","b":"world","swing_limits":[3.5,0.5]}),
            json!({"type":"cone_twist","a":"A","b":"world","twist_limits":[0.5,-0.5]}),
            json!({"type":"revolute","a":"A","b":"world","angular_velocity":5}),
        ] {
            assert!(
                read(&json!([row]), &bodies, &BTreeMap::new()).is_err(),
                "expected error for {row}"
            );
        }
    }
}
