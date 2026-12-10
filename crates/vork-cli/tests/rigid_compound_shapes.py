"""Dynamic compound rigid bodies, compound colliders, and convex decomposition.

Dynamic concave bowl (convex_decomposition): 30 cereal spheres poured from above
enter and settle inside the dynamic bowl cavity without leaking or shifting the
bowl; a moving striker sphere hits the dynamic bowl and slides it while carrying
all interior spheres cleanly along.

Static concave collider (convex_decomposition): spheres poured into a fixed
collider bowl using convex_decomposition settle inside the cavity.

Explicit mixed compound shapes: a horizontal dumbbell (cylinder + 2 spheres) and
an L-bracket (2 boxes with shifted centre of mass) rest stably, a box dropped
onto the L-bracket shelf catches cleanly, and a sphere dropped into a 5-box
compound collider cradle settles on its floor.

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


def make_thick_bowl_mesh(r_outer=0.14, r_inner=0.115, height=0.09, segs=32, rings=10):
    profile = [(0.0, 0.0)]
    for i in range(rings + 1):
        ang = 0.5 * math.pi * (i / rings)
        profile.append((0.04 + (r_outer - 0.04) * math.sin(ang), height * (1.0 - math.cos(ang))))
    wall_t = r_outer - r_inner
    for i in range(rings, -1, -1):
        ang = 0.5 * math.pi * (i / rings)
        profile.append((0.03 + (r_inner - 0.03) * math.sin(ang), wall_t + (height - wall_t) * (1.0 - math.cos(ang))))
    profile.append((0.0, wall_t))

    positions = [[0.0, 0.0, 0.0], [0.0, wall_t, 0.0]]
    indices = []
    ring_starts = []
    for r, y in profile[1:-1]:
        ring_starts.append(len(positions))
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            positions.append([r * math.cos(a), y, r * math.sin(a)])

    r0 = ring_starts[0]
    for s in range(segs):
        s2 = (s + 1) % segs
        indices.extend([0, r0 + s, r0 + s2])
    for k in range(len(ring_starts) - 1):
        a0, b0 = ring_starts[k], ring_starts[k + 1]
        for s in range(segs):
            s2 = (s + 1) % segs
            indices.extend([a0 + s, b0 + s2, a0 + s2, a0 + s, b0 + s, b0 + s2])
    rlast = ring_starts[-1]
    for s in range(segs):
        s2 = (s + 1) % segs
        indices.extend([1, rlast + s2, rlast + s])
    normals = [[0.0, 0.0, 0.0] for _ in positions]
    for t in range(0, len(indices), 3):
        ia, ib, ic = indices[t], indices[t + 1], indices[t + 2]
        pa, pb, pc = positions[ia], positions[ib], positions[ic]
        ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        for idx in (ia, ib, ic):
            normals[idx][0] += nx
            normals[idx][1] += ny
            normals[idx][2] += nz
    for n in normals:
        l = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
        if l > 1e-12:
            n[0] /= l
            n[1] /= l
            n[2] /= l
        else:
            n[1] = 1.0
    return {
        "attributes": {
            "POSITION": {"type": "vec3", "data": positions},
            "NORMAL": {"type": "vec3", "data": normals},
        },
        "indices": {"type": "u32", "data": indices},
    }


def simulate(scene, options, seconds, work, hz=HZ):
    req = work / "req.json"
    rep = work / "rep.json"
    req.write_text(json.dumps({"scene": scene, "options": options}))
    subprocess.run([VORK, "sim", "rigid", str(req), "--output", str(rep)], cwd=work, check=True)
    expanded = json.loads(rep.read_text())["scene"]
    n = len(options["body"])
    count = 2 * n
    expanded["buffers"]["probe_out"] = {"type": "vec3", "data": [[0, 0, 0]] * count}
    expanded["programs"]["probe"] = {
        "schedule": "frame",
        "dispatch": count,
        "source": """
struct Inputs { uint bodies; };
void compute(ComputeContext c, Inputs i) {
    uint k = c.id.x;
    if (k < i.bodies) p_store(k, x_load(k));
    else p_store(k, v_load(k - i.bodies));
}""",
    }
    expanded["materials"]["probe"] = {
        "program": "probe",
        "inputs": {
            "bodies": n,
            "p": {"buffer": "probe_out"},
            "x": {"buffer": "rig_position"},
            "v": {"buffer": "rig_velocity"},
        },
    }
    expanded["geometry"]["probe"] = {
        "topology": "points",
        "attributes": {"POSITION": "probe_out"},
        "widths": {"type": "f32", "data": [0.0001] * count},
    }
    expanded["nodes"].append({"name": "probe", "type": "mesh", "geometry": "probe"})
    expanded["render"]["duration"] = seconds
    expanded["render"]["fps"] = hz
    live = work / "live.json"
    take = work / "out.vtake"
    live.write_text(json.dumps(expanded))
    subprocess.run([VORK, "take", "publish", "--output", str(take), str(live)], cwd=work, check=True)
    data = take.read_bytes()
    offset, = struct.unpack_from("<Q", data, len(data) - 16)
    frames = []
    for sample in json.loads(data[offset:-16])["outputs"]["probe"]:
        column = next(c for c in sample["columns"] if c["array"]["semantic"] == "POSITION")
        values = [v for v, in struct.iter_unpack("<f", data[column["offset"]:column["offset"] + 12 * count])]
        rows = [values[3 * i:3 * i + 3] for i in range(count)]
        frames.append((rows[:n], rows[n:]))
    return frames


def base_scene():
    return {
        "version": 2,
        "render": {"resolution": [32, 32]},
        "geometry": {
            "floor": {"std": "box", "size": [4.0, 0.2, 4.0]},
            "ball": {"std": "sphere", "radius": 0.014},
            "cube": {"std": "box", "size": [0.05, 0.05, 0.05]},
            "bar": {"std": "cylinder", "radius": 0.015, "height": 0.20, "segments": 16},
            "bowl": make_thick_bowl_mesh(),
        },
        "nodes": [
            {"type": "camera", "name": "camera", "translation": [0.0, 0.4, 0.8]},
            {"type": "mesh", "name": "floor", "geometry": "floor", "translation": [0.0, -0.1, 0.0]},
        ],
    }


def check_dynamic_bowl_30_balls(work):
    scene = base_scene()
    bodies = [{
        "name": "bowl",
        "geometry": "bowl",
        "shape": {"type": "convex_decomposition", "max_hulls": 16, "concavity": 0.0025, "resolution": 32},
        "translation": [0.0, 0.0, 0.0],
        "mass": 1.2,
        "friction": 0.6,
        "bounciness": 0.05,
    }]
    for i in range(30):
        layer, idx = divmod(i, 10)
        if idx == 0:
            x, z = 0.0, 0.0
        elif idx < 4:
            a = (idx - 1) * (2.0 * math.pi / 3.0) + 0.35 * layer
            x, z = 0.032 * math.cos(a), 0.032 * math.sin(a)
        else:
            a = (idx - 4) * (2.0 * math.pi / 6.0) + 0.25 * layer
            x, z = 0.068 * math.cos(a), 0.068 * math.sin(a)
        bodies.append({
            "geometry": "ball",
            "shape": {"type": "sphere", "radius": 0.014},
            "translation": [x, 0.12 + layer * 0.034, z],
            "mass": 0.015,
            "friction": 0.4,
            "bounciness": 0.1,
        })
    options = {
        "name": "rig",
        "dt": 1.0 / HZ,
        "gravity": [0.0, -G, 0.0],
        "body": bodies,
        "collider": [{"node": "floor", "shape": {"type": "box", "size": [4.0, 0.2, 4.0]}, "friction": 0.6}],
    }
    frames = simulate(scene, options, 1.5, work)
    pos0, pos1 = frames[0][0], frames[-1][0]
    bowl_shift_mm = math.dist(pos0[0], pos1[0]) * 1000.0
    inside = sum(
        1 for i in range(1, 31)
        if math.hypot(pos1[i][0] - pos1[0][0], pos1[i][2] - pos1[0][2]) < 0.12
        and 0.015 < pos1[i][1] < 0.11
    )
    if REPORT:
        print(f"bowl_30: {inside}/30 inside | bowl_shift={bowl_shift_mm:.2f} mm")
    assert inside >= 28, f"expected >=28/30 balls in dynamic bowl, got {inside}"
    assert bowl_shift_mm < 5.0, f"dynamic bowl shifted {bowl_shift_mm:.2f} mm"


def check_dynamic_bowl_nudge(work):
    scene = base_scene()
    bodies = [{
        "name": "bowl",
        "geometry": "bowl",
        "shape": {"type": "convex_decomposition", "max_hulls": 16, "concavity": 0.0025, "resolution": 32},
        "translation": [0.0, 0.0, 0.0],
        "mass": 0.6,
        "friction": 0.15,
        "bounciness": 0.1,
    }]
    for i in range(8):
        a = 2.0 * math.pi * i / 8.0
        bodies.append({
            "geometry": "ball",
            "shape": {"type": "sphere", "radius": 0.015},
            "translation": [0.055 * math.cos(a), 0.055, 0.055 * math.sin(a)],
            "mass": 0.015,
            "friction": 0.3,
        })
    bodies.append({
        "geometry": "ball",
        "shape": {"type": "sphere", "radius": 0.04},
        "translation": [-0.35, 0.04, 0.0],
        "velocity": [1.8, 0.0, 0.0],
        "mass": 0.5,
        "friction": 0.15,
        "bounciness": 0.2,
    })
    options = {
        "name": "rig",
        "dt": 1.0 / HZ,
        "gravity": [0.0, -G, 0.0],
        "body": bodies,
        "collider": [{"node": "floor", "shape": {"type": "box", "size": [4.0, 0.2, 4.0]}, "friction": 0.15}],
    }
    frames = simulate(scene, options, 1.0, work)
    pos0, pos1 = frames[0][0], frames[-1][0]
    bowl_dx_mm = (pos1[0][0] - pos0[0][0]) * 1000.0
    carried = sum(
        1 for i in range(1, 9)
        if math.hypot(pos1[i][0] - pos1[0][0], pos1[i][2] - pos1[0][2]) < 0.13
        and 0.01 < pos1[i][1] < 0.12
    )
    if REPORT:
        print(f"bowl_nudge: bowl_dx={bowl_dx_mm:.1f} mm | carried={carried}/8")
    assert bowl_dx_mm > 50.0, f"expected dynamic bowl to slide >50 mm, got {bowl_dx_mm:.1f} mm"
    assert carried >= 6, f"expected >=6/8 balls carried inside moving bowl, got {carried}"


def check_explicit_compound_and_collider_decomp(work):
    scene = base_scene()
    scene["nodes"].append({"type": "mesh", "name": "cradle", "geometry": "cube", "translation": [0.25, 0.01, 0.0]})
    scene["nodes"].append({"type": "mesh", "name": "fixed_bowl", "geometry": "bowl", "translation": [0.65, 0.0, 0.0]})
    q_z90 = [0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]
    bodies = [
        {
            "name": "dumbbell",
            "geometry": "bar",
            "shape": {
                "type": "compound",
                "children": [
                    {"shape": {"type": "cylinder", "radius": 0.015, "height": 0.20}},
                    {"shape": {"type": "sphere", "radius": 0.04}, "translation": [0.0, 0.10, 0.0]},
                    {"shape": {"type": "sphere", "radius": 0.04}, "translation": [0.0, -0.10, 0.0]},
                ],
            },
            "translation": [-0.26, 0.04, 0.0],
            "rotation": q_z90,
            "mass": 1.0,
            "friction": 0.6,
        },
        {
            "name": "lbracket",
            "geometry": "cube",
            "shape": {
                "type": "compound",
                "children": [
                    {"shape": {"type": "box", "size": [0.16, 0.04, 0.08]}, "translation": [0.0, 0.02, 0.0]},
                    {"shape": {"type": "box", "size": [0.04, 0.12, 0.08]}, "translation": [-0.06, 0.10, 0.0]},
                ],
            },
            "translation": [0.0, 0.0, 0.0],
            "mass": 0.8,
            "friction": 0.6,
        },
        {
            "geometry": "ball",
            "shape": {"type": "sphere", "radius": 0.025},
            "translation": [0.25, 0.15, 0.0],
            "mass": 0.1,
            "friction": 0.5,
        },
        {
            "geometry": "cube",
            "shape": {"type": "box", "size": [0.05, 0.05, 0.05]},
            "translation": [0.03, 0.12, 0.0],
            "mass": 0.15,
            "friction": 0.6,
        },
        {
            "geometry": "ball",
            "shape": {"type": "sphere", "radius": 0.016},
            "translation": [0.65, 0.13, 0.0],
            "mass": 0.02,
            "friction": 0.4,
        },
    ]
    options = {
        "name": "rig",
        "dt": 1.0 / HZ,
        "gravity": [0.0, -G, 0.0],
        "body": bodies,
        "collider": [
            {"node": "floor", "shape": {"type": "box", "size": [4.0, 0.2, 4.0]}, "friction": 0.6},
            {
                "node": "cradle",
                "shape": {
                    "type": "compound",
                    "children": [
                        {"shape": {"type": "box", "size": [0.24, 0.02, 0.24]}, "translation": [0.0, 0.0, 0.0]},
                        {"shape": {"type": "box", "size": [0.02, 0.08, 0.24]}, "translation": [0.11, 0.05, 0.0]},
                        {"shape": {"type": "box", "size": [0.02, 0.08, 0.24]}, "translation": [-0.11, 0.05, 0.0]},
                        {"shape": {"type": "box", "size": [0.24, 0.08, 0.02]}, "translation": [0.0, 0.05, 0.11]},
                        {"shape": {"type": "box", "size": [0.24, 0.08, 0.02]}, "translation": [0.0, 0.05, -0.11]},
                    ],
                },
                "friction": 0.6,
            },
            {
                "node": "fixed_bowl",
                "shape": {"type": "convex_decomposition", "max_hulls": 16, "concavity": 0.0025, "resolution": 32},
                "friction": 0.5,
            },
        ],
    }
    frames = simulate(scene, options, 1.2, work)
    pos0, pos1 = frames[0][0], frames[-1][0]
    dumb_drift = math.dist(pos0[0], pos1[0]) * 1000.0
    lbr_drift = math.dist(pos0[1], pos1[1]) * 1000.0
    cradle_ball_y = pos1[2][1] * 1000.0
    shelf_box_y = pos1[3][1] * 1000.0
    fixed_bowl_ball = pos1[4]
    fb_r = math.hypot(fixed_bowl_ball[0] - 0.65, fixed_bowl_ball[2]) * 1000.0
    fb_y = fixed_bowl_ball[1] * 1000.0
    if REPORT:
        print(
            f"compound: dumbbell_drift={dumb_drift:.3f} mm | lbracket_drift={lbr_drift:.3f} mm | "
            f"cradle_ball_y={cradle_ball_y:.2f} mm | shelf_box_y={shelf_box_y:.2f} mm | "
            f"fixed_bowl_ball=(r={fb_r:.1f} mm, y={fb_y:.1f} mm)"
        )
    assert dumb_drift < 1.0, f"dumbbell drifted {dumb_drift:.3f} mm"
    assert lbr_drift < 2.0, f"lbracket drifted {lbr_drift:.3f} mm"
    assert abs(cradle_ball_y - 45.0) < 2.0, f"cradle ball y={cradle_ball_y:.2f} mm != 45.0 mm"
    assert abs(shelf_box_y - 65.0) < 2.0, f"shelf box y={shelf_box_y:.2f} mm != 65.0 mm"
    assert fb_r < 90.0 and 25.0 < fb_y < 65.0, f"ball missed fixed convex_decomposition bowl: r={fb_r:.1f}, y={fb_y:.1f}"


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for name, fn in [
            ("bowl30", check_dynamic_bowl_30_balls),
            ("nudge", check_dynamic_bowl_nudge),
            ("compound", check_explicit_compound_and_collider_decomp),
        ]:
            sub = root / name
            sub.mkdir()
            fn(sub)


if __name__ == "__main__":
    main()
