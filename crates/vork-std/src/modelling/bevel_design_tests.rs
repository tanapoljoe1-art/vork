//! The witnesses `docs/design/bevel.md` asks of the bevel build: painted and
//! seamed values inside a face survive (audit 328-1), placement changes no
//! decision (328-2), overlay work follows what is near (328-5), and a
//! refused width is answered from the outline, without rebuilding (328-6,
//! 328 kludge 1).
use super::bevel::outline::work as outline_work;
use super::bevel::overlay::work;
use super::bevel::{Bevelled, INDEX_LIMIT, Room, Stop, within};
use super::wall_tests::{chisel, gouge, name, placed, shape};
use super::*;
use crate::test_heap as heap;
use std::f64::consts::FRAC_PI_6;

/// An `n`-sided prism of radius 1 and height 0.5 whose top cap is a fan
/// about a centre vertex, painted: the centre takes `centre`, rim vertex
/// `i` takes `rim(i)`; the bottom is black. Vertices are welded.
fn painted_fan(n: usize, centre: f32, rim: impl Fn(usize) -> f32) -> Mesh {
    let h = 0.5f32;
    let at = |i: usize, y: f32| {
        let a = std::f32::consts::TAU * i as f32 / n as f32;
        [a.cos(), y, a.sin()]
    };
    let mut positions: Vec<[f32; 3]> = vec![];
    let mut colors: Vec<[f32; 4]> = vec![];
    let mut faces: Vec<[u32; 3]> = vec![];
    let mut vertex = |p: [f32; 3], c: f32| {
        positions.push(p);
        colors.push([c, c, c, 1.]);
        positions.len() as u32 - 1
    };
    // Outward winding: the normal points away from the axis or the middle.
    let push = |faces: &mut Vec<[u32; 3]>, positions: &[[f32; 3]], t: [u32; 3], out: DVec3| {
        let [a, b, c] = t.map(|i| DVec3::from_array(positions[i as usize].map(f64::from)));
        let n = (b - a).cross(c - a);
        faces.push(if n.dot(out) >= 0. {
            t
        } else {
            [t[0], t[2], t[1]]
        });
    };
    // One vertex per point: the sides share the rims.
    let top = vertex([0., h, 0.], centre);
    let rim_top: Vec<u32> = (0..n).map(|i| vertex(at(i, h), rim(i))).collect();
    let bottom = vertex([0., 0., 0.], 0.);
    let rim_bottom: Vec<u32> = (0..n).map(|i| vertex(at(i, 0.), 0.)).collect();
    for i in 0..n {
        let j = (i + 1) % n;
        push(
            &mut faces,
            &positions,
            [top, rim_top[i], rim_top[j]],
            DVec3::Y,
        );
        push(
            &mut faces,
            &positions,
            [bottom, rim_bottom[i], rim_bottom[j]],
            -DVec3::Y,
        );
        let mid = DVec3::from_array(at(i, 0.).map(f64::from))
            + DVec3::from_array(at(j, 0.).map(f64::from));
        let [a, b, c, d] = [rim_top[i], rim_top[j], rim_bottom[j], rim_bottom[i]];
        push(&mut faces, &positions, [a, b, c], mid);
        push(&mut faces, &positions, [a, c, d], mid);
    }
    Mesh {
        positions,
        vertex_ids: vec![],
        slots: vec![0; faces.len()],
        faces,
        slot_count: 1,
        channels: channels::Named::from_unique_entries(vec![(
            "COLOR_0".into(),
            Channel {
                width: 4,
                values: colors,
            },
        )]),
        missing: Default::default(),
    }
}

/// A channel's value at `(x, z)` on the face at height `y`, interpolated in
/// the triangle there.
fn sample(mesh: &Mesh, channel: &str, y: f32, x: f64, z: f64) -> [f64; 4] {
    let values = &mesh.channels[channel].values;
    for f in &mesh.faces {
        let p = f.map(|i| mesh.positions[i as usize]);
        if p.iter().any(|q| (q[1] - y).abs() > 1e-5) {
            continue;
        }
        let q = p.map(|q| glam::DVec2::new(q[0] as f64, q[2] as f64));
        let s = glam::DVec2::new(x, z);
        let whole = (q[1] - q[0]).perp_dot(q[2] - q[0]);
        if whole.abs() < 1e-14 {
            continue;
        }
        let w = [
            (q[1] - s).perp_dot(q[2] - s) / whole,
            (q[2] - s).perp_dot(q[0] - s) / whole,
            (q[0] - s).perp_dot(q[1] - s) / whole,
        ];
        if w.iter().all(|&w| w >= -1e-9) {
            return std::array::from_fn(|k| {
                (0..3).map(|j| w[j] * values[f[j] as usize][k] as f64).sum()
            });
        }
    }
    panic!("no face at ({x}, {y}, {z})");
}

fn build(
    mesh: &Mesh,
    operand: &GeometryOperand,
    width: f64,
    segments: u32,
    host: u64,
) -> Result<Mesh> {
    match within(
        mesh,
        operand,
        width,
        segments,
        FRAC_PI_6,
        Room {
            index: INDEX_LIMIT,
            host: &vork_limits::host::Budget::new(host.try_into().unwrap_or(usize::MAX)),
        },
        Stop::Build,
    )? {
        Bevelled::Built(mesh, _) => Ok(mesh),
        Bevelled::Counted(_) => unreachable!(),
    }
}

fn count(mesh: &Mesh, operand: &GeometryOperand, width: f64) -> Result<u128> {
    match within(
        mesh,
        operand,
        width,
        2,
        FRAC_PI_6,
        Room {
            index: INDEX_LIMIT,
            host: &vork_limits::host::Budget::new(usize::MAX),
        },
        Stop::Count,
    )? {
        Bevelled::Counted(n) => Ok(n),
        Bevelled::Built(..) => unreachable!(),
    }
}

/// 328-1. A fan cap painted white at its centre and black at its rim keeps
/// its centre white after a bevel of the rim, and every point still on the
/// cap keeps the value it had. Main remeshed the cap from its outline, lost
/// the centre vertex, and painted the centre near black.
#[test]
fn a_painted_fan_keeps_its_centre() {
    let fan = painted_fan(16, 1., |_| 0.);
    let part = build(&fan, &name("fan"), 0.05, 2, u64::MAX).unwrap();
    for (x, z) in [(0., 0.), (0.3, 0.1), (-0.5, -0.2), (0.1, 0.8)] {
        let before = sample(&fan, "COLOR_0", 0.5, x, z)[0];
        let after = sample(&part, "COLOR_0", 0.5, x, z)[0];
        assert!(
            (before - after).abs() < 1e-5,
            "at ({x}, {z}): {before} before the bevel, {after} after"
        );
    }
    assert!((sample(&part, "COLOR_0", 0.5, 0., 0.)[0] - 1.).abs() < 1e-6);
}

/// 328-1. A UV gradient that changes slope at a continuous edge inside a
/// face keeps both slopes: the box's top is two triangles whose U is zero
/// along their shared diagonal and rises to 1 on one side and 3 on the
/// other. Sampled on either side of the diagonal and at each triangle's
/// centre, the bevelled face gives the source's values.
#[test]
fn a_gradient_that_changes_slope_at_an_edge_survives() {
    let mut cube = shape("box", json!({"size": [1, 1, 1]}));
    let top: Vec<usize> = (0..cube.faces.len())
        .filter(|&f| {
            cube.faces[f]
                .iter()
                .all(|&i| cube.positions[i as usize][1] == 0.5)
        })
        .collect();
    assert_eq!(top.len(), 2);
    let [a, b] = [cube.faces[top[0]], cube.faces[top[1]]];
    let shared: Vec<u32> = a.iter().copied().filter(|i| b.contains(i)).collect();
    assert_eq!(shared.len(), 2, "the top's triangles share a diagonal");
    let only = |t: [u32; 3]| t.into_iter().find(|i| !shared.contains(i)).unwrap();
    let uv = &mut cube.channels.get_mut("TEXCOORD_0").unwrap().values;
    for &i in &shared {
        uv[i as usize][0] = 0.;
    }
    uv[only(a) as usize][0] = 1.;
    uv[only(b) as usize][0] = 3.;
    let part = build(&cube, &name("cube"), 0.1, 2, u64::MAX).unwrap();
    let flat = |i: u32| {
        let p = cube.positions[i as usize];
        glam::DVec2::new(p[0] as f64, p[2] as f64)
    };
    let (d0, d1) = (flat(shared[0]), flat(shared[1]));
    let mid = (d0 + d1) / 2.;
    let across = (d1 - d0).perp().normalize();
    let mut points = vec![mid + across * 0.02, mid - across * 0.02];
    for t in [a, b] {
        points.push(t.into_iter().map(flat).sum::<glam::DVec2>() / 3.);
    }
    for p in points {
        let before = sample(&cube, "TEXCOORD_0", 0.5, p.x, p.y)[0];
        let after = sample(&part, "TEXCOORD_0", 0.5, p.x, p.y)[0];
        assert!(
            (before - after).abs() < 1e-5,
            "at {p}: U {before} before the bevel, {after} after"
        );
    }
}

/// 328-2. A thin plate decides the same faces, bevelled edges, output and
/// outline limit wherever it is placed: here at the origin and a million
/// metres along X. Main measured flatness against the largest coordinate,
/// so far away both skins and the sides flooded into one face. Built a
/// kilometre or a million metres away, the result is the one at the origin,
/// moved, to the packing precision there.
#[test]
fn a_placed_plate_makes_the_same_decisions() {
    let plate = shape("box", json!({"size": [0.8, 0.5, 0.1]}));
    let here = name("plate");
    let far = placed("plate", [1e6, 0., 0.], None);
    assert_eq!(
        count(&plate, &here, 0.01).unwrap(),
        count(&plate, &far, 0.01).unwrap()
    );
    let limit = |operand: &GeometryOperand| {
        let error = format!("{:#}", count(&plate, operand, 0.06).err().unwrap());
        error
            .rsplit("a width of at most ")
            .next()
            .unwrap()
            .to_string()
    };
    assert_eq!(limit(&here), limit(&far));
    let local = build(&plate, &here, 0.01, 2, u64::MAX).unwrap();
    let moved = build(
        &plate,
        &placed("plate", [1000., 0., 0.], None),
        0.01,
        2,
        u64::MAX,
    )
    .unwrap();
    assert_eq!(local.faces, moved.faces);
    for (p, q) in local.positions.iter().zip(&moved.positions) {
        assert!((q[0] as f64 - 1000. - p[0] as f64).abs() < 1e-4 && q[1] == p[1] && q[2] == p[2]);
    }
    // A million metres away the packed result is as coarse as f32 is
    // there (6 cm), and it is the same result.
    let distant = build(&plate, &far, 0.01, 2, u64::MAX).unwrap();
    assert_eq!(local.faces, distant.faces);
    for (p, q) in local.positions.iter().zip(&distant.positions) {
        assert!((q[0] as f64 - 1e6 - p[0] as f64).abs() <= 0.0625 && q[1] == p[1] && q[2] == p[2]);
    }
}

/// 328-5. Laying a fan's inset outline over its triangles examines work
/// close to in proportion to the fan, not its square: quadrupling the fan
/// multiplies the segments examined by about five (9,103, 49,938, 255,415
/// for 64, 256 and 1,024 sides; the spokes meet in the centre cells), where
/// main's scan of every triangle for every rim corner multiplied it by
/// sixteen. Each inset corner lies on a spoke, so no outline edge is split.
#[test]
fn overlay_work_follows_the_fan() {
    let mut probes = vec![];
    for n in [64, 256, 1024] {
        let fan = painted_fan(n, 1., |_| 0.);
        let (result, examined, splits) = work::count(|| count(&fan, &name("fan"), 0.001));
        result.unwrap();
        assert_eq!(splits, 0, "{n}-gon");
        probes.push(examined);
        eprintln!("{n}-gon: {examined} segments examined, {splits} splits");
    }
    for pair in probes.windows(2) {
        let growth = pair[1] as f64 / pair[0] as f64;
        assert!((2. ..6.).contains(&growth), "probes {probes:?}");
    }
}

/// 328-6 and kludge 1. A plate too thin for the width, under a host budget
/// too small for the bevel it asks for, is refused for its width, from its
/// outline, before any output: the refusal names the consumed edges and a
/// width the outlines take, and holds no more than the input and planning.
/// Main searched down through narrower widths, rebuilding the solid each
/// time; the narrower trials hit the budget, and it reported that the shape
/// itself needed changing.
#[test]
fn an_over_wide_plate_under_a_small_budget_is_refused_for_its_width() {
    let plate = shape("box", json!({"size": [0.08, 0.05, 0.008]}));
    let (_, budget) = heap::peak(|| build(&plate, &name("plate"), 0.006, 3, u64::MAX).map(|_| ()));
    let (result, peak) = heap::peak(|| build(&plate, &name("plate"), 0.006, 3, budget).map(|_| ()));
    let error = format!("{:#}", result.err().unwrap());
    assert!(
        error.starts_with("bevel width 0.006 consumes the 8.00 mm edge")
            && error.ends_with("so use a width of at most 0.00399"),
        "{error}"
    );
    assert!(
        !error.contains("shape itself") && !error.contains("host memory"),
        "{error}"
    );
    assert!(
        peak <= budget,
        "the refusal held {peak} bytes, admitted {budget}"
    );
}

/// Every width below the outline limit a refusal names builds, at one and
/// three segments, with the default angle and with every edge bevelled, on
/// std shapes, boolean parts and sizzle's gouge and chisel. A sweep of this
/// kind found strips whose long diagonals packing pushed into their faces,
/// caps whose layers came apart where a profile's end normal was rotated
/// rather than its face's own (main fails on a 32-segment sphere at three
/// segments: "has 1 forward and 0 reverse faces"), and an outline edge
/// shorter than the packing precision that a boolean leaves on a tube.
#[test]
fn every_width_below_the_outline_limit_builds() {
    let difference = |a: Mesh, b: Mesh| {
        boolean(
            BooleanOperation::Difference,
            vec![(&name("a"), a), (&name("b"), b)],
        )
        .unwrap()
    };
    let parts: Vec<(&str, Mesh, &[f64])> = vec![
        (
            "box",
            shape("box", json!({"size": [1, 0.5, 0.2]})),
            &[FRAC_PI_6, 0.01],
        ),
        (
            "cylinder",
            shape(
                "cylinder",
                json!({"radius": 0.5, "height": 1, "segments": 24}),
            ),
            &[FRAC_PI_6, 0.01],
        ),
        (
            "cone",
            shape("cone", json!({"radius": 0.5, "height": 1, "segments": 24})),
            &[FRAC_PI_6, 0.01],
        ),
        (
            "sphere",
            shape(
                "sphere",
                json!({"radius": 0.5, "segments": 32, "rings": 16}),
            ),
            &[0.01],
        ),
        (
            "torus",
            shape(
                "torus",
                json!({"radius": 0.5, "tube": 0.15, "segments": 12}),
            ),
            &[FRAC_PI_6, 0.01],
        ),
        (
            "bored box",
            difference(
                shape("box", json!({"size": [1, 1, 1]})),
                shape("cylinder", json!({"radius": 0.3, "height": 2})),
            ),
            &[FRAC_PI_6, 0.01],
        ),
        (
            "tube",
            difference(
                shape(
                    "cylinder",
                    json!({"radius": 0.05, "height": 0.1, "segments": 48}),
                ),
                shape(
                    "cylinder",
                    json!({"radius": 0.04, "height": 0.1, "segments": 48}),
                ),
            ),
            &[FRAC_PI_6],
        ),
        ("gouge", gouge(), &[FRAC_PI_6, 0.01]),
        ("chisel", chisel(), &[FRAC_PI_6, 0.01]),
    ];
    for (part, mesh, angles) in &parts {
        for &angle in *angles {
            let error = match within(
                mesh,
                &name("p"),
                10.,
                1,
                angle,
                Room {
                    index: INDEX_LIMIT,
                    host: &vork_limits::host::Budget::new(usize::MAX),
                },
                Stop::Build,
            ) {
                Err(e) => format!("{e:#}"),
                Ok(_) => panic!("{part}: 10 m is past every outline limit"),
            };
            let limit: f64 = error
                .rsplit("a width of at most ")
                .next()
                .and_then(|w| w.parse().ok())
                .unwrap_or_else(|| panic!("{part}: {error}"));
            for fraction in [1., 0.2, 0.02] {
                for segments in [1, 3] {
                    let width = limit * fraction;
                    within(
                        mesh,
                        &name("p"),
                        width,
                        segments,
                        angle,
                        Room {
                            index: INDEX_LIMIT,
                            host: &vork_limits::host::Budget::new(usize::MAX),
                        },
                        Stop::Build,
                    )
                    .unwrap_or_else(|e| {
                        panic!("{part} at angle {angle}, width {width}, {segments} segments: {e:#}")
                    });
                }
            }
        }
    }
}

/// A 2 x 1 x 0.5 box whose top is two 1 x 1 quads side by side, left (x < 0)
/// and right, each two triangles, listed left first; the front and back
/// share the top's middle vertices. `paint` gives each point's COLOR_0 and
/// `slot` each top quad's slot (the rest take slot 0).
fn two_quad_top(paint: impl Fn([f32; 3]) -> f32, slot: [u32; 2]) -> Mesh {
    let (h, d) = (0.5f32, 0.5f32);
    let positions: Vec<[f32; 3]> = vec![
        // Top, back row (z = -d) then front row: 0 1 2, 3 4 5.
        [-1., h, -d],
        [0., h, -d],
        [1., h, -d],
        [-1., h, d],
        [0., h, d],
        [1., h, d],
        // Bottom corners: 6 7 (back), 8 9 (front).
        [-1., 0., -d],
        [1., 0., -d],
        [-1., 0., d],
        [1., 0., d],
    ];
    let mut faces: Vec<[u32; 3]> = vec![];
    let mut slots = vec![];
    let mut push = |t: [u32; 3], out: DVec3, s: u32| {
        let [a, b, c] = t.map(|i| DVec3::from_array(positions[i as usize].map(f64::from)));
        let n = (b - a).cross(c - a);
        faces.push(if n.dot(out) >= 0. {
            t
        } else {
            [t[0], t[2], t[1]]
        });
        slots.push(s);
    };
    // The top: left quad, then right quad, two triangles each.
    push([0, 1, 4], DVec3::Y, slot[0]);
    push([0, 4, 3], DVec3::Y, slot[0]);
    push([1, 2, 5], DVec3::Y, slot[1]);
    push([1, 5, 4], DVec3::Y, slot[1]);
    push([6, 7, 9], -DVec3::Y, 0);
    push([6, 9, 8], -DVec3::Y, 0);
    // Back and front: a fan from the bottom left corner over the three top
    // points and the bottom right corner.
    push([6, 0, 1], -DVec3::Z, 0);
    push([6, 1, 2], -DVec3::Z, 0);
    push([6, 2, 7], -DVec3::Z, 0);
    push([8, 3, 4], DVec3::Z, 0);
    push([8, 4, 5], DVec3::Z, 0);
    push([8, 5, 9], DVec3::Z, 0);
    push([0, 3, 8], -DVec3::X, 0);
    push([0, 8, 6], -DVec3::X, 0);
    push([2, 5, 9], DVec3::X, 0);
    push([2, 9, 7], DVec3::X, 0);
    let colors = positions
        .iter()
        .map(|&p| {
            let c = paint(p);
            [c, c, c, 1.]
        })
        .collect();
    Mesh {
        positions,
        vertex_ids: vec![],
        slots,
        faces,
        slot_count: 2,
        channels: channels::Named::from_unique_entries(vec![(
            "COLOR_0".into(),
            Channel {
                width: 4,
                values: colors,
            },
        )]),
        missing: Default::default(),
    }
}

/// Audit 366-5. A flat top made of two patches, each two triangles, keeps
/// each patch's own values and material after a bevel of its rim. Painted,
/// the left quad is black and the right one ramps with x (continuous across
/// the middle, so the two are one face of two patches); every point still
/// on the top keeps its colour. With two materials, every output triangle
/// of the top keeps the material of the quad it lies in. Main numbered the
/// patches in the union-find's own array, so the right quad's second
/// triangle followed a numbered link into the left patch and took its
/// values and material.
#[test]
fn a_two_patch_face_keeps_each_patch() {
    let painted = two_quad_top(|p| p[0].max(0.), [0, 0]);
    let part = build(&painted, &name("top"), 0.05, 2, u64::MAX).unwrap();
    for (x, z) in [
        (-0.6, -0.2),
        (-0.3, 0.3),
        (0.2, -0.3),
        (0.4, 0.1),
        (0.7, 0.35),
        (0.8, -0.4),
        (0.3, 0.4),
    ] {
        let before = sample(&painted, "COLOR_0", 0.5, x, z)[0];
        let after = sample(&part, "COLOR_0", 0.5, x, z)[0];
        assert!(
            (before - after).abs() < 1e-5,
            "at ({x}, {z}): {before} before the bevel, {after} after"
        );
    }
    let two = two_quad_top(|_| 1., [0, 1]);
    let part = build(&two, &name("top"), 0.05, 2, u64::MAX).unwrap();
    let mut seen = [0; 2];
    for (f, t) in part.faces.iter().enumerate() {
        let p = t.map(|i| part.positions[i as usize]);
        if p.iter().any(|q| (q[1] - 0.5).abs() > 1e-5) {
            continue;
        }
        let x = p.iter().map(|q| q[0]).sum::<f32>() / 3.;
        let want = u32::from(x > 0.);
        assert_eq!(part.slots[f], want, "top triangle {p:?}");
        seen[want as usize] += 1;
    }
    assert!(seen[0] > 0 && seen[1] > 0, "{seen:?}");
}

/// Audit 366-11. A many-sided fan prism bevelled past its cap's inradius is
/// refused with work in proportion to its sides: the outline events found
/// are the collapses alone (the cap's edges, each side's two vertical
/// edges, the bottom's edges: four per side, three per side once each),
/// and three are written. Main also listed every corner of the cap meeting
/// every edge on its way past the middle (2.86 million events at 2,048
/// sides), and deduplicated the vanishing edges by scanning all of them
/// for each.
#[test]
fn an_over_wide_prism_is_refused_in_proportion_to_its_sides() {
    for n in [256, 1024] {
        let fan = painted_fan(n, 1., |_| 0.);
        let (result, steps, events) = outline_work::count(|| count(&fan, &name("fan"), 2.));
        let error = format!("{:#}", result.err().unwrap());
        assert_eq!(events, 4 * n as u64, "{n} sides: {error}");
        // Audit 374: the contact search takes steps in proportion to the
        // faces' triangles (on each cap n - 3 cuts and a merge to remove its
        // centre, then n - 2 triangles; two on each side), not one per pair
        // of features whose paths' boxes overlap.
        assert_eq!(steps, 6 * n as u64 - 8, "{n} sides: {error}");
        assert!(
            error.starts_with("bevel width 2 consumes the ")
                && error.contains(&format!(", and {} more: ", 3 * n - 3))
                && error.ends_with("so use a width of at most 0.249"),
            "{n} sides: {error}"
        );
        assert_eq!(error.matches("consumes the ").count(), 3, "{error}");
    }
}

/// A welded prism of height `h` over a counterclockwise outline in x and z.
fn prism(outline: &[[f64; 2]], h: f64) -> Mesh {
    let n = outline.len();
    let mut positions: Vec<[f32; 3]> = vec![];
    for y in [h, 0.] {
        positions.extend(outline.iter().map(|&[x, z]| [x as f32, y as f32, z as f32]));
    }
    let mut faces: Vec<[u32; 3]> = vec![];
    let mut push = |t: [u32; 3], out: DVec3| {
        let [a, b, c] = t.map(|i| DVec3::from_array(positions[i as usize].map(f64::from)));
        faces.push(if (b - a).cross(c - a).dot(out) >= 0. {
            t
        } else {
            [t[0], t[2], t[1]]
        });
    };
    let room = vork_limits::host::Budget::new(usize::MAX);
    for t in &vork_manifold::triangulate(&[outline.to_vec()], &room).unwrap() {
        let t = t.map(|i| i as u32);
        push(t, DVec3::Y);
        push(t.map(|i| i + n as u32), -DVec3::Y);
    }
    for i in 0..n {
        let j = (i + 1) % n;
        let (a, b) = (outline[i], outline[j]);
        // Counterclockwise in (x, z): the outside is to the right.
        let out = DVec3::new(b[1] - a[1], 0., a[0] - b[0]);
        let [ti, tj, bi, bj] = [i, j, i + n, j + n].map(|k| k as u32);
        push([ti, tj, bj], out);
        push([ti, bj, bi], out);
    }
    Mesh {
        positions,
        vertex_ids: vec![],
        slots: vec![0; faces.len()],
        faces,
        slot_count: 1,
        channels: Default::default(),
        missing: Default::default(),
    }
}

/// Audit 382. A dumbbell plate whose 0.2 m bar closes at width 0.1, well
/// before any of its edges vanishes (the 0.4 m sides at 0.2): refused at
/// 0.5, the message names the bar's contact first, as what sets the limit.
/// Main named the three shortest vanishing edges first, and dropped any
/// contact at a corner of an edge that vanishes anywhere within the width.
#[test]
fn a_refusal_names_what_sets_the_limit_first() {
    let dumbbell = prism(
        &[
            [0., 0.],
            [1., 0.],
            [1., 0.9],
            [3., 0.9],
            [3., 0.],
            [4., 0.],
            [4., 2.],
            [3., 2.],
            [3., 1.1],
            [1., 1.1],
            [1., 2.],
            [0., 2.],
        ],
        0.4,
    );
    let error = format!("{:#}", count(&dumbbell, &name("d"), 0.5).err().unwrap());
    eprintln!("{error}");
    assert!(
        error.starts_with("bevel width 0.5 brings the corner at (")
            && error.contains(", consumes the ")
            && error.ends_with("so use a width of at most 0.0999"),
        "{error}"
    );
}

#[test]
fn segmented_rim_on_a_triangular_hole() {
    for half in [0.5, 1. / 3.] {
        let mesh = shape(
            "extrude",
            json!({
                "outline": [[-1,-1],[1,-1],[1,1],[-1,1]],
                "holes": [[[-half,-0.5],[half,-0.5],[0,0.5]]],
                "depth": 0.3
            }),
        );
        for segments in [1, 2, 8] {
            let mesh = build(&mesh, &name("hole"), 0.01, segments, u64::MAX).unwrap();
            assert_forward_normals(&mesh);
        }
    }
}

fn assert_forward_normals(mesh: &Mesh) {
    for tri in &mesh.faces {
        let [a, b, c] = tri.map(|i| DVec3::from_array(mesh.positions[i as usize].map(f64::from)));
        let face = (b - a).cross(c - a);
        for &i in tri {
            let [x, y, z, _] = mesh.channels.get("NORMAL").unwrap().values[i as usize];
            assert!(
                face.dot(DVec3::new(x as f64, y as f64, z as f64)) >= 0.,
                "{tri:?}"
            );
        }
    }
}

#[test]
fn rotated_cutters_have_forward_bevel_normals() {
    for (shape_name, translation, rotation) in [
        (
            "box",
            [-0.0888309877482576, -0.404706918699165, -0.5146553211240988],
            [
                -0.12234920418476847,
                -0.5912310414353953,
                0.3547626959640967,
                0.713876710245444,
            ],
        ),
        (
            "torus",
            [0.2723806185141274, -0.5311901436884974, 0.3994841721585768],
            [
                0.4092793664929473,
                -0.893762588236531,
                -0.09591245673288083,
                0.15645969664847237,
            ],
        ),
    ] {
        let cut = boolean(
            BooleanOperation::Difference,
            vec![
                (&name("a"), shape("box", json!({}))),
                (
                    &placed("b", translation, Some(rotation)),
                    shape(shape_name, json!({})),
                ),
            ],
        )
        .unwrap();
        assert_forward_normals(&build(&cut, &name("cut"), 0.02, 2, u64::MAX).unwrap());
    }
}

/// A short chamfer limits its two ends. The opposite corner still takes
/// the full setback on all three incident faces.
#[test]
fn a_short_chamfer_only_limits_its_endpoints() {
    let width = 0.04;
    for cut in [0.015, 0.025] {
        let shape = shape(
            "extrude",
            json!({
                "outline": [[-1,-1],[1,-1],[1,1.-cut],[1.-cut,1],[-1,1]],
                "depth": 0.4
            }),
        );
        thread_local! {
            static SEARCHES: std::cell::RefCell<Vec<(usize, f64)>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        super::bevel::OBSERVE_SEARCH.set(Some(|p, x| SEARCHES.with_borrow_mut(|v| v.push((p, x)))));
        let rounded = build(&shape, &name("blank"), width, 3, u64::MAX).unwrap();
        super::bevel::OBSERVE_SEARCH.set(None);
        let searches = SEARCHES.take();
        // The left wall is opposite the short chamfer. It needs just its initial search.
        let left = searches.iter().map(|&(_, max_x)| max_x).min_by(f64::total_cmp).unwrap();
        assert_eq!(searches.iter().filter(|(_, max_x)| *max_x == left).count(), 1);
        assert!(searches.iter().any(|(p, _)| searches.iter().filter(|(q, _)| p == q).count() > 1));
        let far = DVec3::new(-1. + width, -1. + width, 0.2);
        assert!(
            rounded.positions.iter().any(|&p| {
                DVec3::from_array(p.map(f64::from)).distance(far) < f32::EPSILON as f64
            })
        );
        let rim = rounded.positions.iter().filter(|p| p[2] == 0.2_f32)
            .map(|p| f64::from(p[0]) + f64::from(p[1])).fold(f64::NEG_INFINITY, f64::max);
        let setback = (2. - cut - rim) / std::f64::consts::SQRT_2;
        assert!(setback > 0. && setback < width, "short chamfer setback {setback}");
        assert_forward_normals(&rounded);
    }
}

#[test]
fn successive_setback_reductions_visit_only_incident_corners() {
    thread_local! {
        static VISITS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mut blank = shape("extrude", json!({
        "outline": [[-1,-1],[1,-1],[1,1],[-1,1]],
        "holes": [
            [[-0.98,-0.5],[-0.5,-0.5],[-0.5,0],[-0.98,0]],
            [[0.5,0],[0.95,0],[0.95,0.5],[0.5,0.5]]
        ],
        "depth": 0.4
    }));
    // The extruder splits its rim for shading. Identify the common vertices
    // explicitly when assembling it with a separately indexed shell.
    let mut ids = std::collections::BTreeMap::new();
    blank.vertex_ids = blank.positions.iter().map(|p| {
        let next = ids.len() as u64;
        *ids.entry(p.map(f32::to_bits)).or_insert(next)
    }).collect();
    blank.channels = Default::default();
    let measure = |mesh: &Mesh| {
        super::bevel::OBSERVE_REDUCTION.set(Some(|count| VISITS.with_borrow_mut(|v| v.push(count))));
        let result = build(mesh, &name("blank"), 0.04, 3, u64::MAX);
        super::bevel::OBSERVE_REDUCTION.set(None);
        result.unwrap();
        VISITS.take()
    };
    let visits = measure(&blank);
    assert!(visits.len() >= 2, "{visits:?}");
    let shell = painted_fan(48, 0., |_| 0.);
    let base = blank.positions.len() as u32;
    let first_id = ids.len() as u64;
    blank.vertex_ids.extend((0..shell.positions.len() as u64).map(|i| first_id + i));
    blank.positions.extend(shell.positions.into_iter().map(|[x, y, z]| [x + 5., y, z]));
    blank.faces.extend(shell.faces.into_iter().map(|t| t.map(|i| base + i)));
    blank.slots.extend(shell.slots);
    assert_eq!(measure(&blank), visits);
}

#[test]
fn setback_at_boolean_cut_stays_inside_capsule_support() {
    let source = name("capsule");
    let cutter = placed(
        "cutter",
        [0., 0., -0.4668],
        Some([0.5014, 0.35567, 0.15255, -0.77384]),
    );
    let cut = boolean(
        BooleanOperation::Difference,
        vec![
            (&source, shape("capsule", json!({"segments": 9}))),
            (&cutter, shape("rounded_box", json!({}))),
        ],
    )
    .unwrap();
    let limit = cut
        .positions
        .iter()
        .map(|p| -f64::from(p[0]))
        .fold(f64::NEG_INFINITY, f64::max);
    // Bend only the upper dome past the side plane. The cut below the
    // equator has the same incident faces and must keep its setback.
    let mut bent = cut.clone();
    for [x, y, _] in &mut bent.positions {
        *x -= 1.5 * (*y - 0.5).max(0.);
    }
    let budget = vork_limits::host::Budget::new(usize::MAX);
    let result = test_bevel(&bent, &name("baked"), 0.0368, 1, 1., &budget).unwrap();
    let extent = result.positions.iter()
        .filter(|p| p[1] < 0.45)
        .map(|p| -f64::from(p[0]))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(extent <= limit + 2. * f32::EPSILON as f64, "{extent} > {limit}");
    let rotation = DQuat::from_rotation_y(0.7);
    let translation = DVec3::new(1., 2., 3.);
    let separation = 5.;
    let shell = painted_fan(8, 0., |_| 0.);
    let mut pair = cut.clone();
    let next_vertex = cut.positions.len() as u32;
    pair.positions
        .extend(shell.positions.iter().map(|&[x, y, z]| [x - separation, y, z]));
    pair.faces
        .extend(shell.faces.iter().map(|t| t.map(|v| next_vertex + v)));
    pair.slots.extend(shell.slots);
    for (_, channel) in pair.channels.iter_mut() {
        channel.values.resize(pair.positions.len(), channel.values[0]);
    }
    // Preserve the capsule's shared vertices when adding indexed triangles.
    let mut ids = std::collections::BTreeMap::new();
    pair.vertex_ids = pair
        .positions
        .iter()
        .map(|p| {
            let next = ids.len() as u64;
            *ids.entry(p.map(|x| if x == 0. { 0 } else { x.to_bits() })).or_insert(next)
        })
        .collect();
    for (operand, normal, shift) in [
        (name("baked"), -DVec3::X, DVec3::ZERO),
        (
            placed("baked", translation.to_array(), Some(rotation.to_array())),
            rotation * -DVec3::X,
            translation,
        ),
    ] {
        let budget = vork_limits::host::Budget::new(usize::MAX);
        for mesh in [&cut, &pair] {
            let result = test_bevel(mesh, &operand, 0.0368, 1, 1., &budget).unwrap();
            let extent = result
                .positions
                .iter()
                .map(|p| normal.dot(DVec3::from_array(p.map(f64::from)) - shift))
                .filter(|&p| p < f64::from(separation) / 2.)
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(extent.is_finite());
            assert!(extent - limit <= 2. * f32::EPSILON as f64, "{extent} > {limit}");
        }
    }
}
