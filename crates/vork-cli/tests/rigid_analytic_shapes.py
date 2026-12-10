"""Analytic cylinder/capsule primitives and symmetry-preserving hull cooking.

Slopes (2 and 10 degrees): analytic cylinders (can and tall pin) and an
analytic capsule roll down gentle and steep slopes within 2% of the analytic
rolling acceleration without jamming; a 64-sided convex_hull cylinder also
rolls cleanly without asymmetric 48-vertex jamming.

Stack and impacts: a stack of four upright analytic cylinders and a resting
horizontal capsule settle with sub-millimetre drift and fall asleep; a rolling
sphere strikes and knocks over an upright cylinder; two cylinders collide and
transfer momentum cleanly.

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


def cylinder_hull_points(radius, height, sides=64):
    pts = []
    for y in (-0.5 * height, 0.5 * height):
        for i in range(sides):
            a = 2.0 * math.pi * i / sides
            pts.append([radius * math.cos(a), y, radius * math.sin(a)])
    return pts


def simulate(name, bodies, colliders, gravity, seconds, work, hz=HZ):
    geometry = {"piece": PIECE}
    nodes = [{"type": "camera", "name": "camera", "translation": [0, 1, 4]}]
    collider_opts = []
    for i, col in enumerate(colliders):
        key = col["node"]
        geometry[key] = {"std": "box", "size": col["shape"]["size"]}
        nodes.append({"type": "mesh", "name": key, "geometry": key, "translation": col["translation"]})
        collider_opts.append({k: v for k, v in col.items() if k != "translation"})
    scene = {"version": 2, "render": {"resolution": [16, 16]}, "nodes": nodes, "geometry": geometry}
    options = {"name": "rig", "dt": 1 / hz, "gravity": gravity, "body": bodies, "collider": collider_opts}
    scene = json.loads(subprocess.check_output(
        [VORK, "sim", "rigid", "-"],
        cwd=work,
        input=json.dumps({"scene": scene, "options": options}).encode(),
    ))["scene"]
    n = len(bodies)
    count = 2 * n
    scene["buffers"]["probe_out"] = {"type": "vec3", "data": [[0, 0, 0]] * count}
    scene["programs"]["probe"] = {"schedule": "frame", "dispatch": count, "source": """
struct Inputs { uint bodies; };
void compute(ComputeContext c, Inputs i) {
    uint k = c.id.x;
    if (k < i.bodies) p_store(k, x_load(k));
    else p_store(k, v_load(k - i.bodies));
}"""}
    scene["materials"]["probe"] = {"program": "probe", "inputs": {
        "bodies": n, "p": {"buffer": "probe_out"}, "x": {"buffer": "rig_position"}, "v": {"buffer": "rig_velocity"}}}
    scene["geometry"]["probe"] = {"topology": "points", "attributes": {"POSITION": "probe_out"},
                                  "widths": {"type": "f32", "data": [0.001] * count}}
    scene["nodes"].append({"name": "probe", "type": "mesh", "geometry": "probe"})
    scene["render"].update(duration=seconds, fps=hz)
    path, take = work / f"{name}.json", work / f"{name}.vtake"
    path.write_text(json.dumps(scene))
    subprocess.run([VORK, "take", "publish", str(path), "--output", str(take)], check=True,
                   stdout=subprocess.DEVNULL, cwd=work)
    data = take.read_bytes()
    offset, = struct.unpack_from("<Q", data, len(data) - 16)
    frames = []
    for sample in json.loads(data[offset:-16])["outputs"]["probe"]:
        column = next(c for c in sample["columns"] if c["array"]["semantic"] == "POSITION")
        values = [v for v, in struct.iter_unpack("<f", data[column["offset"]:column["offset"] + 12 * count])]
        rows = [values[3 * i:3 * i + 3] for i in range(count)]
        frames.append((rows[:n], rows[n:]))
    return frames


def capsule_roll_factor(r, h):
    """Analytic a / (g sin theta) = 1 / (1 + I_yy / (m r^2)) for a capsule."""
    cyl_h = max(0.0, h - 2.0 * r)
    vc = math.pi * r * r * cyl_h
    vs = (4.0 / 3.0) * math.pi * r ** 3
    i_over_mr2 = (vc * 0.5 + vs * 0.4) / (vc + vs)
    return 1.0 / (1.0 + i_over_mr2)


def check_slopes(work):
    failures = []
    # Rotate Y-up cylinder/capsule by 90 deg around X so symmetry axis lies along Z and rolls along +X.
    q_x90 = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    for deg in (2.0, 10.0):
        theta = math.radians(deg)
        gravity = [G * math.sin(theta), -G * math.cos(theta), 0.0]
        colliders = [{"node": "floor", "shape": {"type": "box", "size": [40.0, 0.2, 20.0]},
                      "translation": [0.0, -0.1, 0.0], "friction": 0.6}]
        bodies = [
            {"geometry": "piece", "shape": {"type": "cylinder", "radius": 0.04, "height": 0.12},
             "translation": [0.0, 0.04, -1.5], "rotation": q_x90, "mass": 0.5, "friction": 0.6},
            {"geometry": "piece", "shape": {"type": "cylinder", "radius": 0.03, "height": 0.24},
             "translation": [0.0, 0.03, -0.5], "rotation": q_x90, "mass": 0.5, "friction": 0.6},
            {"geometry": "piece", "shape": {"type": "capsule", "radius": 0.04, "height": 0.20},
             "translation": [0.0, 0.04, 0.5], "rotation": q_x90, "mass": 0.5, "friction": 0.6},
            {"geometry": "piece", "shape": {"type": "convex_hull", "vertices": cylinder_hull_points(0.04, 0.12, 64)},
             "translation": [0.0, 0.04, 1.5], "rotation": q_x90, "mass": 0.5, "friction": 0.6},
        ]
        frames = simulate(f"slope_{int(deg)}", bodies, colliders, gravity, 1.0, work)
        a_cyl = (2.0 / 3.0) * G * math.sin(theta)
        a_cap = capsule_roll_factor(0.04, 0.20) * G * math.sin(theta)
        names = ["can_cyl", "pin_cyl", "capsule", "can_hull64"]
        expected = [a_cyl, a_cyl, a_cap, a_cyl]
        for idx, (label, exp) in enumerate(zip(names, expected)):
            dx = frames[-1][0][idx][0] - frames[0][0][idx][0]
            ratio = (2.0 * dx) / exp
            if REPORT:
                print(f"slope {deg:.0f} deg {label}: dx={dx * 1e3:.2f} mm, ratio={ratio:.4f}")
            if idx < 3:
                if not abs(ratio - 1.0) < 0.02:
                    failures.append(f"slope {deg:.0f} deg {label}: acceleration ratio {ratio:.4f} not within 2% of 1.0")
            else:
                if ratio < 0.60:
                    failures.append(f"slope {deg:.0f} deg {label}: symmetric hull jammed or dragged (ratio={ratio:.4f})")
    return failures


def check_stack_and_impacts(work):
    failures = []
    q_x90 = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    colliders = [{"node": "floor", "shape": {"type": "box", "size": [20.0, 0.2, 20.0]},
                  "translation": [0.0, -0.1, 0.0], "friction": 0.6}]
    bodies = []
    # 0..3: stack of 4 upright cylinders (r=0.05, h=0.10)
    for level in range(4):
        bodies.append({"geometry": "piece", "shape": {"type": "cylinder", "radius": 0.05, "height": 0.10},
                       "translation": [-1.0, 0.05 + level * 0.10, 0.0], "mass": 0.5, "friction": 0.6})
    # 4: horizontal capsule at rest
    bodies.append({"geometry": "piece", "shape": {"type": "capsule", "radius": 0.04, "height": 0.20},
                   "translation": [0.0, 0.04, 0.0], "rotation": q_x90, "mass": 0.5, "friction": 0.6})
    # 5: moving sphere knocking down 6: standing cylinder
    bodies.append({"geometry": "piece", "shape": {"type": "sphere", "radius": 0.04},
                   "translation": [0.8, 0.06, 0.0], "velocity": [2.0, 0.0, 0.0], "mass": 0.5, "friction": 0.4})
    bodies.append({"geometry": "piece", "shape": {"type": "cylinder", "radius": 0.04, "height": 0.14},
                   "translation": [1.0, 0.07, 0.0], "mass": 0.3, "friction": 0.4})
    # 7: moving cylinder striking 8: stationary cylinder
    bodies.append({"geometry": "piece", "shape": {"type": "cylinder", "radius": 0.04, "height": 0.12},
                   "translation": [0.8, 0.06, 1.0], "velocity": [1.5, 0.0, 0.0], "mass": 0.5, "friction": 0.2})
    bodies.append({"geometry": "piece", "shape": {"type": "cylinder", "radius": 0.04, "height": 0.12},
                   "translation": [1.0, 0.06, 1.0], "mass": 0.5, "friction": 0.2})

    frames = simulate("stack_impacts", bodies, colliders, [0.0, -G, 0.0], 1.2, work)
    first, (x, v) = frames[0][0], frames[-1]
    for i, pos in enumerate(x):
        if not all(math.isfinite(c) for c in pos):
            failures.append(f"body {i} produced non-finite position {pos}")
            return failures
    stack_drift = max(max(abs(x[i][c] - first[i][c]) for c in range(3)) for i in range(4))
    stack_awake = any(any(c != 0.0 for c in v[i]) for i in range(4))
    cap_drift = max(abs(x[4][c] - first[4][c]) for c in range(3))
    can_move = math.dist(x[6], first[6])
    cyl_hit_move = math.dist(x[8], first[8])
    if REPORT:
        print(f"stack drift: {stack_drift * 1e3:.4f} mm ({'awake' if stack_awake else 'asleep'})")
        print(f"capsule drift: {cap_drift * 1e3:.4f} mm")
        print(f"sphere->cylinder move: {can_move * 1e3:.2f} mm")
        print(f"cylinder->cylinder move: {cyl_hit_move * 1e3:.2f} mm")
    if stack_drift >= 1e-3:
        failures.append(f"upright cylinder stack drifted {stack_drift * 1e3:.3f} mm")
    if stack_awake:
        failures.append("upright cylinder stack is still awake after 1.2 s")
    if cap_drift >= 1e-3:
        failures.append(f"horizontal resting capsule drifted {cap_drift * 1e3:.3f} mm")
    if can_move < 0.05:
        failures.append(f"standing cylinder barely moved when struck by sphere ({can_move * 1e3:.2f} mm)")
    # Velocity-free split impulse removes phantom Baumgarte velocity on this
    # bounciness=0 impact (true inelastic slide distance is ~49.8 mm).
    if cyl_hit_move < 0.045:
        failures.append(f"cylinder barely moved when struck by cylinder ({cyl_hit_move * 1e3:.2f} mm)")
    return failures


def main():
    failures = []
    with tempfile.TemporaryDirectory() as directory:
        for case in (check_slopes, check_stack_and_impacts):
            failures += case(Path(directory))
    if failures:
        sys.exit("\n".join(failures))


if __name__ == "__main__":
    main()
