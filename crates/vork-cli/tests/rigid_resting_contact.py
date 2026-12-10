"""Resting contact and Coulomb friction in sim/rigid at the default tick.

Slope: gravity tilted by 30 degrees stands in for a ramp. A box with friction
0.3 slides at g (sin 30 - 0.3 cos 30) within 1%; a box with friction 0.6
(tan 30 = 0.577) holds without creeping and falls asleep. Columns: ten boxes
stacked exactly, with friction 0.05, 0.6 and 1.0, stay where they were placed
and fall asleep; more friction never makes a column move. Jenga push: a rod
pushes the middle block of level 8 of an eighteen-level tower out at 1/480;
static friction holds the nine levels above it, so no other block moves.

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
SIZE = 0.1
PIECE = {"attributes": {"POSITION": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}}}


def box(translation, friction):
    return {"geometry": "piece", "shape": {"type": "box", "size": [SIZE] * 3}, "translation": list(translation),
            "mass": 0.5, "friction": friction}


def floors(frictions, spacing):
    """One floor per lane so each lane's pair friction is exactly its own."""
    geometry, nodes, colliders = {}, [], []
    for lane, friction in enumerate(frictions):
        # A collider node owns its geometry; a shared key would instance it.
        name = f"floor{lane}"
        geometry[name] = {"std": "box", "size": [40, 0.2, 0.8]}
        nodes.append({"type": "mesh", "name": name, "geometry": name, "translation": [0, -0.1, spacing * lane]})
        colliders.append({"node": name, "shape": {"type": "box", "size": [40, 0.2, 0.8]}, "friction": friction})
    return geometry, nodes, colliders


def simulate(name, geometry, nodes, colliders, bodies, gravity, seconds, work, hz=HZ, tracks=()):
    """Each body's position and velocity at every tick, through a take."""
    scene = {"version": 2, "render": {"resolution": [16, 16]},
             "nodes": [{"type": "camera", "name": "camera", "translation": [0, 1, 4]}] + nodes,
             "geometry": {"piece": PIECE, **geometry}}
    if tracks:
        scene["animation"] = [{"tracks": list(tracks)}]
    options = {"name": "rig", "dt": 1 / hz, "gravity": gravity, "body": bodies, "collider": colliders}
    # Large solver buffers go to a sidecar beside the working directory.
    scene = json.loads(subprocess.check_output([VORK, "sim", "rigid", "-"], cwd=work,
                                               input=json.dumps({"scene": scene, "options": options}).encode()))["scene"]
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
                   stdout=subprocess.DEVNULL)
    data = take.read_bytes()
    offset, = struct.unpack_from("<Q", data, len(data) - 16)
    frames = []
    for sample in json.loads(data[offset:-16])["outputs"]["probe"]:
        column = next(c for c in sample["columns"] if c["array"]["semantic"] == "POSITION")
        values = [v for v, in struct.iter_unpack("<f", data[column["offset"]:column["offset"] + 12 * count])]
        rows = [values[3 * i:3 * i + 3] for i in range(count)]
        frames.append((rows[:n], rows[n:]))
    return frames


def check_slope(work):
    failures = []
    slope = math.radians(30)
    gravity = [G * math.sin(slope), -G * math.cos(slope), 0]
    geometry, nodes, colliders = floors([0.3, 0.6], 1.0)
    bodies = [box([0, SIZE / 2, 0], 0.3), box([0, SIZE / 2, 1.0], 0.6)]
    frames = simulate("slope", geometry, nodes, colliders, bodies, gravity, 1.0, work)
    # Sliding: the radial clamp of each corner's coupled impulse read ~6% weak.
    expected = G * (math.sin(slope) - 0.3 * math.cos(slope))
    early, late = frames[24][1][0][0], frames[120][1][0][0]
    measured = (late - early) / (96 / HZ)
    if REPORT:
        print(f"slope: friction 0.3 slides at {measured:.4f} m/s2, Coulomb {expected:.4f}")
    if not abs(measured / expected - 1) < 0.01:
        failures.append(f"friction 0.3 on 30 degrees slides at {measured:.4f} m/s2, Coulomb gives {expected:.4f}")
    # Holding: friction 0.6 is inside the cone; the box must not creep.
    x, v = frames[-1][0][1], frames[-1][1][1]
    if REPORT:
        print(f"slope: friction 0.6 moved {x[0] * 1e3:.4f} mm along the slope, final speed {v}")
    if not abs(x[0]) < 1e-4:
        failures.append(f"friction 0.6 on 30 degrees crept {x[0] * 1e3:.3f} mm in 1 s")
    if any(c != 0 for c in v):
        failures.append(f"friction 0.6 on 30 degrees is still awake after 1 s: velocity {v}")
    return failures


def check_columns(work):
    failures = []
    frictions = [0.05, 0.6, 1.0]
    geometry, nodes, colliders = floors(frictions, 1.0)
    bodies = [box([0, SIZE / 2 + SIZE * level, lane], friction)
              for lane, friction in enumerate(frictions) for level in range(10)]
    frames = simulate("columns", geometry, nodes, colliders, bodies, [0, -G, 0], 1.5, work)
    first, (x, v) = frames[0][0], frames[-1]
    for lane, friction in enumerate(frictions):
        worst, awake = 0.0, False
        for level in range(10):
            k = 10 * lane + level
            worst = max(worst, max(abs(x[k][i] - first[k][i]) for i in range(3)))
            awake |= any(c != 0 for c in v[k])
        peak = max(math.sqrt(sum(c * c for c in frame[1][10 * lane + 9])) for frame in frames[HZ // 2:])
        if REPORT:
            print(f"column, friction {friction}: largest move {worst * 1e3:.4f} mm, top speed after 0.5 s"
                  f" {peak * 1e3:.3f} mm/s, {'awake' if awake else 'asleep'} at 1.5 s")
        if not worst < 1e-3:
            failures.append(f"column with friction {friction}: a box moved {worst * 1e3:.3f} mm")
        if awake:
            failures.append(f"column with friction {friction} is still awake after 1.5 s")
    return failures


def check_jenga_push(work):
    """Blocks 25 x 15 x 75 mm, 18 g, friction 0.45, 0.5 mm apart. The pushed
    block carries a third of the nine levels above it; the two still blocks
    of its level hold the rest by static friction. With 12 solver passes the
    residual slip of each tick dragged the upper tower along with the block."""
    w, h, length, gap, levels, pushed = 0.025, 0.015, 0.075, 0.0005, 18, 8
    bodies = []
    for level in range(levels):
        for k in range(3):
            offset, y = (k - 1) * (w + gap), h / 2 + level * h
            along_z = level % 2 == 0
            bodies.append({"geometry": "piece", "mass": 0.018, "friction": 0.45,
                           "shape": {"type": "box", "size": [w, h, length] if along_z else [length, h, w]},
                           "translation": [offset, y, 0] if along_z else [0, y, offset]})
    geometry = {"floor": {"std": "box", "size": [2, 0.2, 2]}, "rod": {"std": "box", "size": [0.006, 0.006, 0.06]}}
    y = h / 2 + pushed * h
    start, end = [0, y, -length / 2 - 0.0305], [0, y, -length / 2 - 0.0305 + 0.08]
    nodes = [{"type": "mesh", "name": "floor", "geometry": "floor", "translation": [0, -0.1, 0]},
             {"type": "mesh", "name": "rod", "geometry": "rod", "translation": start}]
    colliders = [{"node": "floor", "shape": {"type": "box", "size": [2, 0.2, 2]}, "friction": 0.5},
                 {"node": "rod", "shape": {"type": "box", "size": [0.006, 0.006, 0.06]}, "friction": 0.3}]
    tracks = [{"path": ["nodes", "rod", "translation"], "keys": [[0, start], [1.0, start], [3.0, end], [4.0, end]]}]
    frames = simulate("jenga", geometry, nodes, colliders, bodies, [0, -G, 0], 3.4, work, hz=480, tracks=tracks)
    first, (x, _) = frames[0][0], frames[-1]
    block = 3 * pushed + 1
    worst = max(max(abs(x[k][i] - first[k][i]) for i in range(3)) for k in range(len(bodies)) if k != block)
    travel = x[block][2] - first[block][2]
    if REPORT:
        print(f"jenga push: pushed block travelled {travel * 1e3:.1f} mm, largest other move {worst * 1e3:.3f} mm")
    failures = []
    if not travel > 0.05:
        failures.append(f"jenga push: the pushed block travelled only {travel * 1e3:.1f} mm")
    if not worst < 2e-3:
        failures.append(f"jenga push: a block other than the pushed one moved {worst * 1e3:.3f} mm")
    return failures


failures = []
with tempfile.TemporaryDirectory() as directory:
    for case in (check_slope, check_columns, check_jenga_push):
        failures += case(Path(directory))
assert not failures, "\n".join(failures)
