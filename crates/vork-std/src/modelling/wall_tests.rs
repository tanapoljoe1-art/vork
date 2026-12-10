//! Sizzle's n-interior and n-luthier modelling walls, built from the std
//! shapes and the kind of meshes the SDK sends.
use super::*;
use std::f64::consts::FRAC_PI_6;

/// A std shape as the host resolver hands it to geo: positions, normals and
/// UVs per vertex, no source vertex identity.
pub(crate) fn shape(function: &str, options: Value) -> Mesh {
    let mut options = options;
    options["name"] = "s".into();
    let fragment: Value =
        serde_json::from_str(&crate::evaluate(function, &options.to_string()).unwrap()).unwrap();
    let column = |key: &str| {
        fragment["buffers"][format!("s_{key}")]["data"]
            .as_array()
            .unwrap()
            .clone()
    };
    let vec = |v: &Value| -> [f32; 4] {
        let a = v.as_array().unwrap();
        std::array::from_fn(|k| a.get(k).map_or(0., |x| x.as_f64().unwrap() as f32))
    };
    let positions: Vec<[f32; 3]> = column("position")
        .iter()
        .map(|v| {
            let [x, y, z, _] = vec(v);
            [x, y, z]
        })
        .collect();
    let normals = column("normal")
        .iter()
        .map(|v| {
            let n = glam::Vec3::from_slice(&vec(v)[..3]).normalize_or_zero();
            [n.x, n.y, n.z, 0.]
        })
        .collect();
    let uvs = column("TEXCOORD_0").iter().map(vec).collect();
    let indices: Vec<u32> = column("indices")
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let faces: Vec<[u32; 3]> = indices
        .chunks_exact(3)
        .map(|t| [t[0], t[1], t[2]])
        .collect();
    Mesh {
        positions,
        vertex_ids: vec![],
        slots: vec![0; faces.len()],
        faces,
        slot_count: 1,
        channels: BTreeMap::from([
            (
                "NORMAL".into(),
                Channel {
                    width: 3,
                    values: normals,
                },
            ),
            (
                "TEXCOORD_0".into(),
                Channel {
                    width: 2,
                    values: uvs,
                },
            ),
        ]).into(),
        missing: Default::default(),
    }
}

pub(super) fn name(n: &str) -> GeometryOperand {
    GeometryOperand::Name(n.into())
}

pub(super) fn placed(
    n: &str,
    translation: [f64; 3],
    rotation: Option<[f64; 4]>,
) -> GeometryOperand {
    let mut v = json!({"geometry": n, "translation": translation});
    if let Some(r) = rotation {
        v["rotation"] = json!(r);
    }
    serde_json::from_value(v).unwrap()
}

fn volume(mesh: &Mesh) -> f64 {
    mesh.solid().unwrap().volume()
}

// W4: a box with a round bore, then bevel. Every width used to fail on an
// open edge in the bevel output.
#[test]
fn bevel_after_a_boolean_bore() {
    let cut = boolean(
        BooleanOperation::Difference,
        vec![
            (&name("a"), shape("box", json!({"size": [1, 1, 1]}))),
            (
                &name("b"),
                shape("cylinder", json!({"radius": 0.3, "height": 2})),
            ),
        ],
    )
    .unwrap();
    for width in [0.03, 0.01, 0.001, 0.0001] {
        let part = test_bevel(&cut, &name("cut"), width, 3, FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX))
            .unwrap_or_else(|e| panic!("width {width}: {e:#}"));
        assert!(volume(&part) < volume(&cut), "width {width}");
    }
}

// W5: a tube, coaxial cylinders with matching segment counts.
#[test]
fn coaxial_tube_with_matching_segments() {
    for (outer, inner) in [
        (
            json!({"radius": 1, "height": 1}),
            json!({"radius": 0.8, "height": 2}),
        ),
        (
            json!({"radius": 0.066, "height": 0.008}),
            json!({"radius": 0.058, "height": 0.01}),
        ),
    ] {
        let tube = boolean(
            BooleanOperation::Difference,
            vec![
                (&name("a"), shape("cylinder", outer.clone())),
                (&name("b"), shape("cylinder", inner.clone())),
            ],
        )
        .unwrap_or_else(|e| panic!("{outer} - {inner}: {e:#}"));
        let r = |v: &Value| v["radius"].as_f64().unwrap();
        let h = outer["height"].as_f64().unwrap();
        // Polygonal annulus: 32-gon area is 16 r^2 sin(2 pi / 32).
        let expected =
            16. * (std::f64::consts::TAU / 32.).sin() * (r(&outer).powi(2) - r(&inner).powi(2)) * h;
        assert!(
            (volume(&tube) - expected).abs() < expected * 1e-5,
            "{} vs {expected}",
            volume(&tube)
        );
    }
}

// W5 second repro: a bevelled puck with a torus groove in its top face.
#[test]
fn bevelled_puck_with_a_torus_groove() {
    for (puck_segments, torus_segments, bevelled, y) in [
        (64, 96, true, 0.015),
        (64, 96, false, 0.015),
        (64, 64, true, 0.015),
        (64, 96, true, 0.0151),
    ] {
        let mut puck = shape(
            "cylinder",
            json!({"radius": 0.085, "height": 0.03, "segments": puck_segments}),
        );
        if bevelled {
            puck = test_bevel(&puck, &name("p"), 0.007, 3, FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX)).unwrap();
        }
        let torus = shape(
            "torus",
            json!({"radius": 0.062, "tube": 0.004, "segments": torus_segments, "rings": 12}),
        );
        boolean(
            BooleanOperation::Difference,
            vec![(&name("p"), puck), (&placed("t", [0., y, 0.], None), torus)],
        )
        .unwrap_or_else(|e| {
            panic!("{puck_segments}/{torus_segments} bevelled {bevelled} y {y}: {e:#}")
        });
    }
}

// W6: bevel a std cone and a revolve (lamp shade shell).
#[test]
fn bevel_a_cone_and_a_revolve() {
    let cone = shape(
        "cone",
        json!({"radius": 0.075, "height": 0.13, "segments": 72}),
    );
    for width in [0.004, 0.001] {
        let part = test_bevel(&cone, &name("cone"), width, 2, FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX))
            .unwrap_or_else(|e| panic!("cone width {width}: {e:#}"));
        assert!(volume(&part) < volume(&cone));
    }
    let shell = shape(
        "revolve",
        json!({"profile": [[0, 0.13], [0.02, 0.128], [0.075, 0.0], [0.071, 0.0], [0.017, 0.121], [0, 0.123]], "segments": 72}),
    );
    let part = test_bevel(&shell, &name("shell"), 0.0012, 2, FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX))
        .unwrap_or_else(|e| panic!("revolve: {e:#}"));
    assert!(volume(&part) < volume(&shell));
}

// W7: five bevelled spokes crossing at the centre inside a bevelled hub.
#[test]
fn union_of_overlapping_spokes_and_a_hub() {
    let spoke = test_bevel(
        &shape("box", json!({"size": [0.30, 0.035, 0.05]})),
        &name("s"),
        0.008,
        2,
        FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX),
    )
    .unwrap();
    let hub = test_bevel(
        &shape(
            "cylinder",
            json!({"radius": 0.045, "height": 0.05, "segments": 41}),
        ),
        &name("h"),
        0.008,
        2,
        FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX),
    )
    .unwrap();
    let operands: Vec<_> = (0..5)
        .map(|k| {
            let a = k as f64 * 1.2566;
            let r = |x: f64| (x * 1e5).round() / 1e5;
            let q = glam::DQuat::from_axis_angle(DVec3::Y, a);
            placed(
                "spoke",
                [r(0.15 * a.cos()), 0., r(-0.15 * a.sin())],
                Some(q.to_array()),
            )
        })
        .collect();
    let hub_name = name("hub");
    let mut inputs = vec![(&hub_name, hub)];
    inputs.extend(operands.iter().map(|o| (o, spoke.clone())));
    let star = boolean(BooleanOperation::Union, inputs).unwrap_or_else(|e| panic!("{e:#}"));
    assert!(volume(&star) > 5. * 0.3 * 0.035 * 0.05 * 0.5);
}

fn triangular_prism() -> Mesh {
    // A triangular prism: its caps meet the sides at 90 degrees, its long
    // edges turn 108 and 143 degrees. With angle above 90 degrees only the
    // long edges are bevelled, and each ends at a vertex with no other.
    let positions = vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [0.2, 0.6, 0.],
        [0., 0., 1.],
        [1., 0., 1.],
        [0.2, 0.6, 1.],
    ];
    let mut faces = vec![[0, 2, 1], [3, 4, 5]];
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        faces.extend([[i, j, j + 3], [i, j + 3, i + 3]]);
    }
    Mesh {
        positions,
        vertex_ids: vec![],
        slots: vec![0; faces.len()],
        faces,
        slot_count: 1,
        channels: Channels::default(),
        missing: Default::default(),
    }
}

#[test]
fn double_ended_bevel_refuses_before_outline_constraints() {
    let mut prism = triangular_prism();
    // A disjoint regular tetrahedron has four continuing fans. Its requested
    // inset consumes the shell, but the prism's topology already rules out
    // this bevel before any face needs an outline search.
    prism.positions.extend([
        [4., 1., 1.], [4., -1., -1.], [2., 1., -1.], [2., -1., 1.],
    ]);
    prism.faces.extend([[6, 7, 8], [6, 9, 7], [6, 8, 9], [7, 9, 8]]);
    prism.slots.resize(prism.faces.len(), 0);
    let budget = vork_limits::host::Budget::new(usize::MAX);
    let error = test_bevel(&prism, &name("prism"), 4., 2, 1.7, &budget)
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("terminates at both ends"), "{error:#}");
}

// The refusals that remain say where and what to change.
#[test]
fn remaining_bevel_refusals_name_the_place_and_a_working_width() {
    let prism = triangular_prism();
    let error = format!(
        "{:#}",
        test_bevel(&prism, &name("prism"), 0.01, 2, 1.7, &vork_limits::host::Budget::new(usize::MAX)).err().unwrap()
    );
    assert!(
        error.contains(") to (")
            && error.contains("terminates at both ends")
            && error.contains("lower the angle"),
        "{error}"
    );
    // An 8 mm plate cannot take a 6 mm setback from both faces.
    let error = format!(
        "{:#}",
        test_bevel(
            &shape("box", json!({"size": [0.08, 0.05, 0.008]})),
            &name("plate"),
            0.006,
            3,
            FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX)
        )
        .err()
        .unwrap()
    );
    assert!(error.contains("consumes the 8.00 mm edge"), "{error}");
    let works = limit(&error);
    assert!((0.0039..0.004).contains(&works), "{error}");
    test_bevel(
        &shape("box", json!({"size": [0.08, 0.05, 0.008]})),
        &name("plate"),
        works,
        3,
        FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX),
    )
    .unwrap();
}

// n-luthier W2: bevel after a boolean on real parts. Sizzle's meshes are
// numpy prisms with centroid-fan caps and smoothed per-vertex normals; a
// boolean retriangulates their cut faces into slivers.

/// A closed mesh as sizzle's numpy helpers send it: welded positions and
/// area-weighted smooth normals, wound outward.
fn smooth(points: Vec<DVec3>, faces: Vec<[u32; 3]>) -> Mesh {
    let mut normals = vec![DVec3::ZERO; points.len()];
    for f in &faces {
        let [a, b, c] = f.map(|v| points[v as usize]);
        let n = (b - a).cross(c - a);
        for &v in f {
            normals[v as usize] += n;
        }
    }
    let mut mesh = Mesh {
        positions: points.iter().map(|p| p.as_vec3().to_array()).collect(),
        vertex_ids: vec![],
        slots: vec![0; faces.len()],
        faces,
        slot_count: 1,
        channels: BTreeMap::from([(
            "NORMAL".into(),
            Channel {
                width: 3,
                values: normals
                    .iter()
                    .map(|n| {
                        let n = n.normalize();
                        [n.x as f32, n.y as f32, n.z as f32, 0.]
                    })
                    .collect(),
            },
        )]).into(),
        missing: Default::default(),
    };
    let signed: f64 = mesh
        .faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|v| points[v as usize]);
            a.dot(b.cross(c))
        })
        .sum();
    if signed < 0. {
        for f in &mut mesh.faces {
            f.swap(1, 2);
        }
        for n in &mut mesh.channels.get_mut("NORMAL").unwrap().values {
            for x in &mut n[..3] {
                *x = -*x;
            }
        }
    }
    mesh
}

/// Two rings joined by a band and capped by fans from their centres, as
/// sizzle's `rings_mesh`.
fn rings(first: &[DVec3], second: &[DVec3], start: DVec3, end: DVec3) -> Mesh {
    let n = first.len() as u32;
    let mut points: Vec<DVec3> = first.iter().chain(second).copied().collect();
    points.extend([start, end]);
    let mut faces = vec![];
    for j in 0..n {
        let k = (j + 1) % n;
        faces.push([j, k, k + n]);
        faces.push([j, k + n, j + n]);
        faces.push([2 * n, k, j]);
        faces.push([2 * n + 1, j + n, k + n]);
    }
    smooth(points, faces)
}

/// A box as sizzle's `_box`: a prism of the (x, z) outline between two
/// heights, capped by fans from the centroid, rotated by `angle` about
/// `axis` and moved to `centre`.
fn smooth_box(lo: [f64; 3], hi: [f64; 3], axis: DVec3, angle: f64, centre: [f64; 3]) -> Mesh {
    let q = glam::DQuat::from_axis_angle(axis.normalize(), angle);
    let place = |x: f64, y: f64, z: f64| q * DVec3::new(x, y, z) + DVec3::from_array(centre);
    let outline = [[lo[0], lo[2]], [hi[0], lo[2]], [hi[0], hi[2]], [lo[0], hi[2]]];
    let ring = |y: f64| -> Vec<DVec3> { outline.iter().map(|&[x, z]| place(x, y, z)).collect() };
    let (cx, cz) = ((lo[0] + hi[0]) / 2., (lo[2] + hi[2]) / 2.);
    rings(&ring(lo[1]), &ring(hi[1]), place(cx, lo[1], cz), place(cx, hi[1], cz))
}

/// A cylinder along x as sizzle's gouge `cyl_x`.
fn cylinder_x(radius: f64, x0: f64, x1: f64, y: f64, segments: u32) -> Mesh {
    let ring = |x: f64| -> Vec<DVec3> {
        (0..segments)
            .map(|i| {
                let a = std::f64::consts::TAU * i as f64 / segments as f64;
                DVec3::new(x, y + radius * a.sin(), radius * a.cos())
            })
            .collect()
    };
    rings(&ring(x0), &ring(x1), DVec3::new(x0, y, 0.), DVec3::new(x1, y, 0.))
}

/// Sizzle's 12 mm bench chisel: a 115 x 4.2 x 12 mm blade blank minus two
/// 45 degree side cutters and a 25 degree tip wedge.
pub(super) fn chisel() -> Mesh {
    let (length, thickness, width) = (0.115, 0.0042, 0.012);
    let blank = smooth_box(
        [-length, 0., -width / 2.],
        [0.004, thickness, width / 2.],
        DVec3::X,
        0.,
        [0.; 3],
    );
    let cutter = |size: [f64; 3], axis, angle, centre| {
        smooth_box(size.map(|s| -s / 2.), size.map(|s| s / 2.), axis, angle, centre)
    };
    let mut inputs = vec![(name("blank"), blank)];
    for side in [-1., 1.] {
        inputs.push((
            name("side"),
            cutter(
                [length * 1.3, 0.004, 0.004],
                DVec3::X,
                side * 45f64.to_radians(),
                [-length / 2., thickness + 0.0008, side * (width / 2. + 0.0004)],
            ),
        ));
    }
    inputs.push((
        name("tip"),
        cutter(
            [0.03, 0.012, width * 2.],
            DVec3::Z,
            -25f64.to_radians(),
            [-length - 0.002, thickness + 0.004, 0.],
        ),
    ));
    boolean(
        BooleanOperation::Difference,
        inputs.iter().map(|(n, m)| (n, m.clone())).collect(),
    )
    .unwrap()
}

/// Sizzle's 14 mm gouge: a U channel from a 28-sided outer cylinder minus a
/// 30-sided inner one and the top half, its tip ground at 30 degrees.
pub(super) fn gouge() -> Mesh {
    let (length, r) = (0.115, 0.007);
    let inputs = vec![
        (name("outer"), cylinder_x(r, -length, 0.004, r, 28)),
        (name("inner"), cylinder_x(r - 0.0022, -length - 0.01, 0.010, r + 0.0006, 30)),
        (
            name("top"),
            smooth_box([-length - 0.02, r * 1.05, -r * 2.], [-0.012, r * 3., r * 2.], DVec3::X, 0., [0.; 3]),
        ),
        (
            name("tip"),
            smooth_box(
                [-0.015, -0.006, -0.014],
                [0.015, 0.006, 0.014],
                DVec3::Z,
                30f64.to_radians(),
                [-length - 0.004, 0., 0.],
            ),
        ),
    ];
    boolean(
        BooleanOperation::Difference,
        inputs.iter().map(|(n, m)| (n, m.clone())).collect(),
    )
    .unwrap()
}

/// Bevel after the boolean works on the cut faces as polygons, so no sliver
/// of a retriangulated face turns inside out. Main refused the gouge at
/// every width tried with "turns the face ... inside out" on a sliver.
#[test]
fn bevel_after_a_boolean_on_a_real_part() {
    let blade = gouge();
    for width in [0.00004, 0.00002] {
        let part = test_bevel(&blade, &name("gouge"), width, 1, FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX))
            .unwrap_or_else(|e| panic!("width {width}: {e:#}"));
        assert!(volume(&part) < volume(&blade), "width {width}");
    }
}

/// The width a refusal offers: below the outline limit, rounded toward
/// safety.
fn limit(error: &str) -> f64 {
    error
        .rsplit("a width of at most ")
        .next()
        .and_then(|w| w.parse().ok())
        .unwrap_or_else(|| panic!("{error}"))
}

/// A width the part cannot take is refused once, without rebuilding,
/// naming the edges it consumes shortest first and the outline limit; a
/// bevel at that limit builds.
#[test]
fn a_refused_bevel_names_its_short_edges_and_a_width_that_works() {
    let blade = chisel();
    let budget = vork_limits::host::Budget::new(usize::MAX);
    // The 0.4 mm bevel now builds by narrowing around the 0.1 mm tip facets.
    let local = test_bevel(&blade, &name("blade"), 0.0004, 1, FRAC_PI_6, &budget).unwrap();
    assert!(volume(&local) < volume(&blade));
    let error = format!(
        "{:#}",
        test_bevel(&blade, &name("blade"), 10., 1, FRAC_PI_6, &budget)
            .err()
            .expect("the whole blade is smaller than the requested width")
    );
    assert!(
        error.starts_with("bevel width 10 consumes the 0.108 mm edge from ("),
        "{error}"
    );
    let works = limit(&error);
    let part = test_bevel(&blade, &name("blade"), works, 1, FRAC_PI_6, &vork_limits::host::Budget::new(usize::MAX))
        .unwrap_or_else(|e| panic!("suggested width {works}: {e:#}"));
    assert!(volume(&part) < volume(&blade));
}

#[test]
fn two_selected_tetrahedron_edges_end_on_the_uncut_fan() {
    for length in [2., 3.] {
        let tetrahedron = smooth(
            vec![DVec3::ZERO, DVec3::X * length, DVec3::Y, DVec3::Z],
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        );
        for segments in [1, 3] {
            let rounded = test_bevel(
                &tetrahedron,
                &name("tetrahedron"),
                0.01,
                segments,
                120_f64.to_radians(),
                &vork_limits::host::Budget::new(usize::MAX),
            )
            .unwrap();
            assert!(volume(&rounded) < volume(&tetrahedron));
            assert!(rounded.positions.contains(&[0., 1., 0.]));
            assert!(rounded.positions.contains(&[0., 0., 1.]));
        }
    }
}
