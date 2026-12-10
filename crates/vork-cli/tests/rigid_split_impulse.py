"""Velocity-free split-impulse penetration recovery across solver regimes.

Verifies equivalent 240:1 mass-ratio contacts on both sides of the 512-pair
threshold and on jointed piles:
  - resident <= 512 pairs (contact-only)
  - resident > 512 pairs (active <= 512, contact-only)
  - dense_solve > 512 pairs (active > 512, multi-workgroup dense solver)
  - resident jointed piles (<= 512 and > 512 pairs, including joints directly
    under the loaded heavy contact)

1. Overlap recovery (12 mm initial overlap at rest, bounciness=0): all five
   regimes recover penetration without injecting artificial Baumgarte velocity
   into the heavy slab or light pads, while jointed pads keep anchor spacing.
2. High-mass-ratio inelastic drop (12 kg sphere dropped 0.25 m onto 0.05 kg
   pads, bounciness=0): resident <=512, dense >512, and jointed piles settle
   cleanly on the pads without Baumgarte velocity explosions.

Run with VORK_BIN set; pass --report to print every measured number."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

VORK = os.environ["VORK_BIN"]
REPORT = "--report" in sys.argv
G = 9.81
HZ = 240
PIECE = {"attributes": {"POSITION": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}}}


def simulate(name, bodies, colliders, joints, duration, work, hz=HZ):
    geometry = {"piece": PIECE}
    nodes = [{"type": "camera", "name": "camera", "translation": [0, 1, 4]}]
    collider_opts = []
    for col in colliders:
        key = col["node"]
        geometry[key] = {"std": "box", "size": col["shape"]["size"]}
        nodes.append({"type": "mesh", "name": key, "geometry": key, "translation": col["translation"]})
        collider_opts.append({k: v for k, v in col.items() if k != "translation"})
    scene = {"version": 2, "render": {"resolution": [16, 16]}, "nodes": nodes, "geometry": geometry}
    options = {
        "name": "rig",
        "dt": 1 / hz,
        "gravity": [0.0, -G, 0.0],
        "body": bodies,
        "collider": collider_opts,
    }
    if joints:
        options["joint"] = joints
    built = json.loads(subprocess.check_output(
        [VORK, "sim", "rigid", "-"],
        cwd=work,
        input=json.dumps({"scene": scene, "options": options}).encode(),
    ))["scene"]
    has_dense = any(
        built["programs"][s]["program"] in ("sim/rigid_dense_solve", "sim/rigid_dense_solve_world")
        for s in built["simulation"]["steps"]
    )
    n = len(bodies)
    count = 2 * n + 1
    built["buffers"]["probe_out"] = {"type": "vec3", "data": [[0, 0, 0]] * count}
    built["programs"]["probe"] = {
        "schedule": "frame",
        "dispatch": count,
        "source": """
struct Inputs { uint bodies; };
void compute(ComputeContext c, Inputs i) {
    uint k = c.id.x;
    if (k < i.bodies) {
        p_store(k, x_load(k));
    } else if (k < 2u * i.bodies) {
        p_store(k, v_load(k - i.bodies));
    } else {
        uint maxIsl = 0u;
        for (uint b = 0u; b < i.bodies; ++b) {
            maxIsl = max(maxIsl, isz_load(b));
        }
        p_store(k, float3(float(req_load(0u)), float(maxIsl), 0.0));
    }
}""",
    }
    built["materials"]["probe"] = {
        "program": "probe",
        "inputs": {
            "bodies": n,
            "p": {"buffer": "probe_out"},
            "x": {"buffer": "rig_position"},
            "v": {"buffer": "rig_velocity"},
            "req": {"buffer": "rig_required"},
            "isz": {"buffer": "rig_island_size"},
        },
    }
    built["geometry"]["probe"] = {
        "topology": "points",
        "attributes": {"POSITION": "probe_out"},
        "widths": {"type": "f32", "data": [0.001] * count},
    }
    built["nodes"].append({"name": "probe", "type": "mesh", "geometry": "probe"})
    built["render"].update(duration=duration, fps=60)
    path = work / f"{name}.json"
    take = work / f"{name}.vtake"
    path.write_text(json.dumps(built))
    subprocess.run(
        [VORK, "take", "publish", str(path), "--output", str(take)],
        check=True,
        stdout=subprocess.DEVNULL,
        cwd=work,
    )
    data = take.read_bytes()
    offset, = struct.unpack_from("<Q", data, len(data) - 16)
    frames = []
    for sample in json.loads(data[offset:-16])["outputs"]["probe"]:
        column = next(c for c in sample["columns"] if c["array"]["semantic"] == "POSITION")
        values = [v for v, in struct.iter_unpack("<f", data[column["offset"]:column["offset"] + 12 * count])]
        rows = [values[3 * i:3 * i + 3] for i in range(count)]
        frames.append((rows[:n], rows[n:2 * n], rows[2 * n]))
    return has_dense, frames


def build_pad_carpet(nx, nz, pad_w=0.1, pad_h=0.05, mass=0.05):
    bodies = []
    x0 = -0.5 * (nx - 1) * pad_w
    z0 = -0.5 * (nz - 1) * pad_w
    for iz in range(nz):
        for ix in range(nx):
            bodies.append({
                "name": f"p_{ix}_{iz}",
                "geometry": "piece",
                "shape": {"type": "box", "size": [pad_w, pad_h, pad_w]},
                "translation": [x0 + ix * pad_w, 0.5 * pad_h, z0 + iz * pad_w],
                "mass": mass,
                "friction": 0.5,
                "bounciness": 0.0,
            })
    return bodies


def center_joints(nx, nz, pad_w=0.1):
    """Weld a row of pads passing directly under the heavy center contact."""
    iz = nz // 2
    joints = []
    joint_pairs = []
    for ix in range(nx - 1):
        joints.append({
            "type": "fixed",
            "a": f"p_{ix}_{iz}",
            "b": f"p_{ix + 1}_{iz}",
            "frame_a": {"translation": [0.5 * pad_w, 0.0, 0.0]},
            "frame_b": {"translation": [-0.5 * pad_w, 0.0, 0.0]},
        })
        joint_pairs.append((iz * nx + ix, iz * nx + ix + 1))
    return joints, joint_pairs


def metrics(frames, heavy_idx, nominal_y, joint_pairs=(), pad_w=0.1):
    max_vy = -1e9
    max_light = 0.0
    max_isl = 0
    max_joint_err = 0.0
    for pos, vel, meta in frames:
        max_isl = max(max_isl, int(meta[1]))
        for row in pos + vel:
            if not all(math.isfinite(c) for c in row):
                return None
        max_vy = max(max_vy, vel[heavy_idx][1])
        for i, v in enumerate(vel):
            if i == heavy_idx:
                continue
            max_light = max(max_light, math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
        for ia, ib in joint_pairs:
            dist = math.dist(pos[ia], pos[ib])
            max_joint_err = max(max_joint_err, abs(dist - pad_w))
    init_y = frames[0][0][heavy_idx][1]
    final_y = frames[-1][0][heavy_idx][1]
    return {
        "max_isl": max_isl,
        "max_vy": max_vy,
        "max_light": max_light,
        "recovery_mm": (final_y - init_y) * 1e3,
        "final_err_mm": (final_y - nominal_y) * 1e3,
        "joint_err_mm": max_joint_err * 1e3,
    }


def check_overlap_regimes(work, floor):
    failures = []
    pad_h, slab_h = 0.05, 0.20
    nom_y = pad_h + 0.5 * slab_h
    regimes = [
        ("ovlp_res_le512", 10, 10, False, False, False),
        ("ovlp_res_gt512", 18, 18, False, False, True),
        ("ovlp_dense_gt512", 24, 24, False, True, True),
        ("ovlp_joint_le512", 10, 10, True, False, False),
        ("ovlp_joint_gt512", 18, 18, True, False, True),
    ]
    for label, nx, nz, jointed, expect_dense, expect_gt512 in regimes:
        bodies = build_pad_carpet(nx, nz, pad_h=pad_h, mass=0.05)
        heavy_idx = len(bodies)
        bodies.append({
            "name": "heavy",
            "geometry": "piece",
            "shape": {"type": "box", "size": [0.35, slab_h, 0.35]},
            "translation": [0.0, nom_y - 0.012, 0.0],
            "mass": 12.0,
            "friction": 0.5,
            "bounciness": 0.0,
        })
        joints, joint_pairs = center_joints(nx, nz) if jointed else ([], [])
        has_dense, frames = simulate(label, bodies, floor, joints, 0.25, work)
        m = metrics(frames, heavy_idx, nom_y, joint_pairs)
        if m is None:
            failures.append(f"{label}: produced non-finite state")
            continue
        if REPORT:
            print(
                f"{label:18s} dense={int(has_dense)} maxIsl={m['max_isl']:4d} "
                f"heavyVy={m['max_vy']:.4f}m/s lightSpd={m['max_light']:.4f}m/s "
                f"recov={m['recovery_mm']:+.2f}mm jErr={m['joint_err_mm']:.3f}mm",
                flush=True,
            )
        if has_dense != expect_dense:
            failures.append(f"{label}: expected dense={expect_dense}, got {has_dense}")
        if (m["max_isl"] > 512) != expect_gt512:
            failures.append(f"{label}: expected island >512={expect_gt512}, got max_isl={m['max_isl']}")
        if m["max_vy"] > 0.02:
            failures.append(f"{label}: Baumgarte velocity leak into heavy slab ({m['max_vy']:.4f} m/s)")
        if m["max_light"] > 0.02:
            failures.append(f"{label}: Baumgarte velocity leak into light pads ({m['max_light']:.4f} m/s)")
        if m["recovery_mm"] < 0.5:
            failures.append(f"{label}: insufficient penetration recovery ({m['recovery_mm']:.2f} mm)")
        if jointed and m["joint_err_mm"] > 1.0:
            failures.append(f"{label}: loaded fixed joints separated by {m['joint_err_mm']:.3f} mm")
    return failures


def check_inelastic_drops(work, floor):
    failures = []
    pad_h, r = 0.05, 0.18
    nom_y = pad_h + r
    regimes = [
        ("drop_res_le512", 10, 10, False, False, False, 1.15),
        ("drop_dense_gt512", 24, 24, False, True, True, 0.85),
        ("drop_joint_le512", 10, 10, True, False, False, 1.15),
    ]
    for label, nx, nz, jointed, expect_dense, expect_gt512, max_vy_bound in regimes:
        bodies = build_pad_carpet(nx, nz, pad_h=pad_h, mass=0.05)
        heavy_idx = len(bodies)
        bodies.append({
            "name": "heavy",
            "geometry": "piece",
            "shape": {"type": "sphere", "radius": r},
            "translation": [0.0, nom_y + 0.25, 0.0],
            "mass": 12.0,
            "friction": 0.5,
            "bounciness": 0.0,
        })
        joints, joint_pairs = center_joints(nx, nz) if jointed else ([], [])
        has_dense, frames = simulate(label, bodies, floor, joints, 0.5, work)
        m = metrics(frames, heavy_idx, nom_y, joint_pairs)
        if m is None:
            failures.append(f"{label}: produced non-finite state")
            continue
        if REPORT:
            print(
                f"{label:18s} dense={int(has_dense)} maxIsl={m['max_isl']:4d} "
                f"heavyVy={m['max_vy']:.4f}m/s lightSpd={m['max_light']:.4f}m/s "
                f"endErr={m['final_err_mm']:+.2f}mm jErr={m['joint_err_mm']:.3f}mm",
                flush=True,
            )
        if has_dense != expect_dense:
            failures.append(f"{label}: expected dense={expect_dense}, got {has_dense}")
        if (m["max_isl"] > 512) != expect_gt512:
            failures.append(f"{label}: expected island >512={expect_gt512}, got max_isl={m['max_isl']}")
        if m["max_vy"] > max_vy_bound:
            failures.append(f"{label}: heavy sphere rebounded at {m['max_vy']:.4f} m/s (limit {max_vy_bound})")
        if abs(m["final_err_mm"]) > 15.0:
            failures.append(f"{label}: heavy sphere failed to settle on pads (endErr={m['final_err_mm']:+.2f} mm)")
        if jointed and m["joint_err_mm"] > 2.0:
            failures.append(f"{label}: loaded fixed joints separated by {m['joint_err_mm']:.3f} mm")
    return failures


def main():
    floor = [{"node": "floor", "shape": {"type": "box", "size": [20.0, 0.2, 20.0]},
              "translation": [0.0, -0.1, 0.0], "friction": 0.5, "bounciness": 0.0}]
    failures = []
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        failures += check_overlap_regimes(work, floor)
        failures += check_inelastic_drops(work, floor)
    if failures:
        sys.exit("\n".join(failures))


if __name__ == "__main__":
    main()
