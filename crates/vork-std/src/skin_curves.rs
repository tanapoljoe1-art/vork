//! Author-side root binding. Runtime state consists solely of ordinary scene buffers.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::json;

/// The frame producer emitted by the standard root-binding builder.
pub const SKIN_CURVES_PROGRAM: &str = include_str!("skin_curves.slang");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Arguments {
    name: String,
    skeleton: Option<String>,
    attachment: Option<Attachment>,
    #[serde(rename = "POSITION")]
    positions: Vec<[f32; 3]>,
    widths: Vec<f32>,
    curve_vertex_counts: Vec<u32>,
    roots: Option<Vec<Binding>>,
    surface: Option<Vec<SurfacePoint>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Attachment {
    node: String,
    seeds: Vec<Seed>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seed {
    triangle: u32,
    barycentric: [f32; 3],
}

pub const SURFACE_CURVES_PROGRAM: &str = include_str!("surface_curves.slang");

#[derive(Clone, Copy, Deserialize)]
struct Binding {
    joints: [u32; 4],
    weights: [f32; 4],
}

#[derive(Deserialize)]
struct SurfacePoint {
    position: [f32; 3],
    #[serde(flatten)]
    binding: Binding,
}

// Median splits keep the install-time nearest search balanced for dense coats.
fn partition(points: &mut [usize], surface: &[SurfacePoint], depth: usize) {
    if points.len() < 2 {
        return;
    }
    let axis = depth % 3;
    let middle = points.len() / 2;
    let (left, _, right) = points.select_nth_unstable_by(middle, |&a, &b| {
        surface[a].position[axis]
            .total_cmp(&surface[b].position[axis])
            .then(a.cmp(&b))
    });
    partition(left, surface, depth + 1);
    partition(right, surface, depth + 1);
}

fn nearest(
    points: &[usize],
    surface: &[SurfacePoint],
    p: [f32; 3],
    depth: usize,
    best: &mut (f64, usize),
) {
    if points.is_empty() {
        return;
    }
    let middle = points.len() / 2;
    let index = points[middle];
    let delta =
        std::array::from_fn::<_, 3, _>(|i| f64::from(p[i]) - f64::from(surface[index].position[i]));
    let distance = delta.iter().map(|x| x * x).sum();
    *best = if (distance, index) < *best {
        (distance, index)
    } else {
        *best
    };
    let plane = delta[depth % 3];
    let (near, far) = if plane <= 0. {
        (&points[..middle], &points[middle + 1..])
    } else {
        (&points[middle + 1..], &points[..middle])
    };
    nearest(near, surface, p, depth + 1, best);
    if plane * plane <= best.0 {
        nearest(far, surface, p, depth + 1, best);
    }
}

pub(super) fn evaluate(argument: &str) -> Result<String> {
    let a: Arguments = serde_json::from_str(argument).map_err(|error| {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(argument) {
            for field in ["positions", "counts"] {
                if value.get(field).is_some() {
                    return anyhow::anyhow!(vork_scene::migration::message(&format!("skin-curves.{field}"), &[]));
                }
            }
        }
        anyhow::Error::from(error)
    })?;
    ensure!(
        !a.name.is_empty(),
        "name the curves and the skinned mesh node"
    );
    ensure!(
        !a.curve_vertex_counts.is_empty() && a.curve_vertex_counts.iter().all(|&n| n >= 2),
        "each strand needs at least two control points"
    );
    let count: u64 = a.curve_vertex_counts.iter().copied().map(u64::from).sum();
    ensure!(
        count <= u64::from(u32::MAX)
            && count == a.positions.len() as u64
            && a.positions.len() == a.widths.len(),
        "curve_vertex_counts, POSITION and widths must cover the same points"
    );
    ensure!(
        a.widths.iter().all(|w| w.is_finite() && *w >= 0.)
            && a.positions.iter().flatten().all(|x| x.is_finite()),
        "expected finite positions and nonnegative widths"
    );
    let mut rows = Vec::with_capacity(a.positions.len());
    for (strand, &length) in a.curve_vertex_counts.iter().enumerate() {
        rows.extend(std::iter::repeat_n(strand as u32, length as usize));
    }
    let name = a.name;
    let key = |field: &str| format!("{name}_{field}");
    let program = key("skin");
    let mut buffers = json!({
        (key("posed")):{"type":"vec3","data":a.positions},
        (key("strand")):{"type":"u32","data":rows},(key("widths")):{"type":"f32","data":a.widths},(key("counts")):{"type":"u32","data":a.curve_vertex_counts}
    });
    let mut inputs = json!({"posed":{"buffer":key("posed")},"strand":{"buffer":key("strand")}});
    let mut column = |field: &str, ty: &str, data| {
        buffers[key(field)] = json!({"type":ty,"data":data});
        inputs[field] = json!({"buffer":key(field)});
    };
    let (target, source) = if let Some(attachment) = a.attachment {
        ensure!(
            a.skeleton.is_none() && a.roots.is_none() && a.surface.is_none(),
            "attachment replaces skeleton and joint bindings"
        );
        ensure!(
            !attachment.node.is_empty() && attachment.seeds.len() == a.curve_vertex_counts.len(),
            "attachment needs a surface node and one seed per strand"
        );
        let mut delta = a.positions;
        let mut first = 0;
        for (&length, seed) in a.curve_vertex_counts.iter().zip(&attachment.seeds) {
            let w = seed.barycentric;
            ensure!(
                w.iter().all(|x| *x >= 0.) && (w.iter().sum::<f32>() - 1.).abs() <= 1e-5,
                "seed barycentric weights must be nonnegative and sum to one"
            );
            let root = delta[first];
            for point in &mut delta[first..first + length as usize] {
                *point = std::array::from_fn(|i| point[i] - root[i]);
                ensure!(
                    point.iter().all(|x| x.is_finite()),
                    "strand offsets exceed finite geometry range"
                );
            }
            first += length as usize;
        }
        column("offset", "vec3", json!(delta));
        column(
            "triangle",
            "u32",
            json!(
                attachment
                    .seeds
                    .iter()
                    .map(|s| s.triangle)
                    .collect::<Vec<_>>()
            ),
        );
        column(
            "bary",
            "vec3",
            json!(
                attachment
                    .seeds
                    .iter()
                    .map(|s| s.barycentric)
                    .collect::<Vec<_>>()
            ),
        );
        (attachment.node, SURFACE_CURVES_PROGRAM)
    } else {
        let skeleton = a
            .skeleton
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("supply skeleton or attachment"))?;
        let roots = match (a.roots, a.surface) {
            (Some(roots), None) => roots,
            (None, Some(surface)) if !surface.is_empty() => {
                ensure!(
                    surface
                        .iter()
                        .all(|p| p.position.iter().all(|x| x.is_finite())),
                    "expected finite surface positions"
                );
                let mut tree: Vec<_> = (0..surface.len()).collect();
                partition(&mut tree, &surface, 0);
                let mut offset = 0;
                a.curve_vertex_counts
                    .iter()
                    .map(|&length| {
                        let mut best = (f64::INFINITY, usize::MAX);
                        nearest(&tree, &surface, a.positions[offset], 0, &mut best);
                        offset += length as usize;
                        surface[best.1].binding
                    })
                    .collect()
            }
            _ => anyhow::bail!("supply roots or a nonempty skinned surface point list"),
        };
        ensure!(
            roots.len() == a.curve_vertex_counts.len(),
            "supply one root binding per strand"
        );
        let mut weights = Vec::with_capacity(roots.len());
        for root in &roots {
            let sum: f32 = root.weights.iter().sum();
            ensure!(
                root.weights.iter().all(|&w| w >= 0.) && sum.is_finite() && sum > 0.,
                "root weights must be finite, nonnegative and have positive sum"
            );
            weights.push(root.weights.map(|w| w / sum));
        }
        column("rest", "vec3", json!(a.positions));
        column("weights", "vec4", json!(weights));
        column(
            "joints",
            "uvec4",
            json!(roots.iter().map(|r| r.joints).collect::<Vec<_>>()),
        );
        (skeleton, SKIN_CURVES_PROGRAM)
    };
    inputs["body"] = json!({"geometry":target});
    Ok(serde_json::to_string(&json!({
        "geometry":{(name.clone()):{"topology":"curves","attributes":{"POSITION":key("posed")},"widths":key("widths"),"curve_vertex_counts":key("counts")}},
        "buffers":buffers,
        "programs":{(program.clone()):{"source":source,"schedule":"frame","dispatch":count}},
        "materials":{(program.clone()):{"program":program,"inputs":inputs}}
    }))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_binding_is_selected_once_at_the_root() -> Result<()> {
        let args = json!({
            "name":"fur","skeleton":"body","curve_vertex_counts":[2,2],
            "POSITION":[[0,0,0],[5,1,0],[5,0,0],[0,1,0]],"widths":[1,0,1,0],
            "surface":[
                {"position":[5,0,0],"joints":[7,0,0,0],"weights":[2,0,0,0]},
                {"position":[0,0,0],"joints":[3,4,0,0],"weights":[3,1,0,0]}
            ]
        });
        for (old, new) in [("positions", "POSITION"), ("counts", "curve_vertex_counts")] {
            let mut legacy = args.clone();
            legacy[old] = legacy.as_object_mut().unwrap().remove(new).unwrap();
            assert_eq!(evaluate(&legacy.to_string()).unwrap_err().to_string(),
                format!("skin-curves argument {old} was renamed to {new}; see vork help upgrade"));
        }
        let result: serde_json::Value = serde_json::from_str(&evaluate(&args.to_string())?)?;
        assert_eq!(result["buffers"]["fur_strand"]["data"], json!([0, 0, 1, 1]));
        assert_eq!(
            result["buffers"]["fur_joints"]["data"],
            json!([[3, 4, 0, 0], [7, 0, 0, 0]])
        );
        assert_eq!(
            result["buffers"]["fur_weights"]["data"],
            json!([[0.75, 0.25, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
        );
        Ok(())
    }

    #[test]
    fn attachment_rejects_non_finite_strand_offsets() -> Result<()> {
        for positions in [
            json!([[-3e38, 0, 0], [3e38, 0, 0]]),
            json!([[3e38, 0, 0], [-3e38, 0, 0]]),
            json!([[0, -3e38, 0], [0, 0, 0], [0, 3e38, 0]]),
            json!([[0, 0, 3e38], [0, 0, -3e38]]),
        ] {
            let count = positions.as_array().unwrap().len();
            let args = json!({
                "name": "h",
                "attachment": {
                    "node": "m",
                    "seeds": [{"triangle": 0, "barycentric": [1, 0, 0]}]
                },
                "POSITION": positions,
                "widths": vec![0.1; count],
                "curve_vertex_counts": [count]
            });
            let error = evaluate(&args.to_string()).unwrap_err().to_string();
            assert_eq!(error, "strand offsets exceed finite geometry range");
        }

        let second_strand = json!({
            "name": "h",
            "attachment": {
                "node": "m",
                "seeds": [
                    {"triangle": 0, "barycentric": [1, 0, 0]},
                    {"triangle": 0, "barycentric": [0, 1, 0]}
                ]
            },
            "POSITION": [[0, 0, 0], [1, 0, 0], [-3e38, 0, 0], [3e38, 0, 0]],
            "widths": [0.1, 0.1, 0.1, 0.1],
            "curve_vertex_counts": [2, 2]
        });
        assert_eq!(
            evaluate(&second_strand.to_string()).unwrap_err().to_string(),
            "strand offsets exceed finite geometry range"
        );

        let finite = json!({
            "name": "h",
            "attachment": {
                "node": "m",
                "seeds": [{"triangle": 0, "barycentric": [1, 0, 0]}]
            },
            "POSITION": [[1, 2, 3], [4, 6, 8]],
            "widths": [0.1, 0.1],
            "curve_vertex_counts": [2]
        });
        let result: serde_json::Value = serde_json::from_str(&evaluate(&finite.to_string())?)?;
        assert_eq!(
            result["buffers"]["h_offset"]["data"],
            json!([[0.0, 0.0, 0.0], [3.0, 4.0, 5.0]])
        );
        Ok(())
    }
}
