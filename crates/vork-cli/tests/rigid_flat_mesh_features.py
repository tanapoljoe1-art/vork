"""A sphere rolling over a seam edge or an interior vertex of a flat
triangle_mesh collider keeps its line: neither feature is a collision
feature while a coplanar triangle around it supports the sphere. A
perimeter vertex still collides."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

VORK = os.environ["VORK_BIN"]
LATERAL = 0.0005  # m/s
PIECE = {"attributes": {"POSITION": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}}}


def ball(translation, velocity):
    return {"geometry": "piece", "shape": {"type": "sphere", "radius": 0.008},
            "translation": translation, "velocity": velocity,
            "mass": 0.016836, "friction": 0.3, "bounciness": 0.2}


def bench():
    return {"attributes": {"POSITION": {"type": "vec3",
                                        "data": [[-1.5, 0, -0.7], [-1.5, 0, 0.7], [1.5, 0, 0.7], [1.5, 0, -0.7]]}},
            "indices": {"type": "u32", "data": [0, 1, 2, 0, 2, 3]}}


def seam():
    """Two triangles of a bench; the diagonal crosses the path at x = 0.9
    away from its endpoints. A domino ahead makes it a strike on a bench."""
    bodies = [ball([0.95, 0.008, 0.42], [-0.85, 0, 0]),
              {"geometry": "piece", "shape": {"type": "box", "size": [0.0075, 0.048, 0.024]},
               "translation": [0.85, 0.0242, 0.42], "mass": 0.005962, "friction": 0.38, "bounciness": 0.05}]
    # Through the seam crossing, before the strike.
    return bench(), bodies, 0.1, rolled([(0, 0.89)])


def fan(sides):
    """Coplanar triangles meet at a vertex. Beside it, the projection lies
    in one triangle while the vertex is the nearest feature of triangles
    that share no edge with that one; in a fan of hundreds, triangles
    hundreds of seams from it. The kick depends on where the ticks fall, so
    balls pass at two speeds and four offsets, each over its own fan."""
    points, indices, bodies = [], [], []
    for speed in (0.1, 0.25):
        for offset in (0.0001, 0.0002, 0.0004, 0.0007):
            centre_z = 3. * len(bodies)
            base = len(points)
            points.append([0, 0, centre_z])
            for k in range(sides):
                angle = math.pi * (2 * k + 1) / sides
                points.append([math.cos(angle), 0, centre_z - math.sin(angle)])
            indices += [base + i for k in range(sides) for i in (0, 1 + k, 1 + (k + 1) % sides)]
            bodies.append(ball([0.06 * speed, 0.008, centre_z + offset], [-speed, 0, 0]))
    floor = {"attributes": {"POSITION": {"type": "vec3", "data": points}},
             "indices": {"type": "u32", "data": indices}}
    return floor, bodies, 0.15, rolled([(body, -0.003) for body in range(len(bodies))])


def fan8():
    return fan(8)


def fan600():
    return fan(600)


def corner():
    """A ball overhanging the bench's outer corner, where both bench
    triangles meet, rests on that vertex and rolls off it outward."""
    lean = 0.004
    bodies = [ball([1.5 + lean, math.sqrt(0.008 ** 2 - 2 * lean ** 2), 0.7 + lean], [0, 0, 0])]

    def check(name, frames):
        vx, _, vz = frames[-1][1][0]
        print(f"{name}: end velocity x {vx:.4f} z {vz:.4f} m/s")
        return [] if vx > 0.01 and vz > 0.01 else [f"{name}: the corner gave no support ({vx}, {vz})"]
    return bench(), bodies, 0.05, check


def rolled(checks):
    def check(name, frames):
        failures = []
        for body, end_x in checks:
            # Every tick: a NaN fails the bound, and max() alone could skip one.
            lateral = [abs(velocity[body][2]) for _, velocity in frames]
            peak = max(lateral)
            x, y, _ = frames[-1][0][body]
            print(f"{name} body {body}: peak lateral {peak * 1000:.4f} mm/s, end x {x:.4f} y {y:.5f}")
            bad = [tick for tick, v in enumerate(lateral) if not v < LATERAL]
            if bad:
                failures.append(f"{name} body {body} moved {lateral[bad[0]]} m/s laterally at tick {bad[0]}"
                                f" ({len(bad)} ticks)")
            if not (x < end_x and abs(y - 0.008) < 0.0002):
                failures.append(f"{name} body {body} did not roll across: x {x}, y {y}")
        return failures
    return check


def samples(name, floor, bodies, seconds, hz, work):
    """Each body's position and velocity at every tick, through a take."""
    up = {"type": "vec3", "data": [[0, 1, 0]] * len(floor["attributes"]["POSITION"]["data"])}
    floor = {**floor, "attributes": {**floor["attributes"], "NORMAL": up}}
    scene = {"version": 2, "render": {"resolution": [16, 16]},
             "nodes": [{"type": "camera", "name": "camera", "translation": [0, 1, 2]},
                       {"type": "mesh", "name": "floor", "geometry": "floor"}],
             "geometry": {"piece": PIECE, "floor": floor}}
    options = {"name": "rig", "dt": 1 / hz, "body": bodies,
               "collider": [{"node": "floor", "shape": {"type": "triangle_mesh"}}]}
    scene = json.loads(subprocess.check_output([VORK, "sim", "rigid", "-"],
                                               input=json.dumps({"scene": scene, "options": options}).encode(),
                                               cwd=work))["scene"]
    # Each frame copies every body's position and velocity into a point set
    # the take records.
    count = 2 * len(bodies)
    scene["buffers"]["probe_out"] = {"type": "vec3", "data": [[0, 0, 0]] * count}
    scene["programs"]["probe"] = {"schedule": "frame", "dispatch": count, "source": """
struct Inputs { uint bodies; };
void compute(ComputeContext c, Inputs i) {
    uint k = c.id.x;
    if (k < i.bodies) p_store(k, x_load(k));
    else p_store(k, v_load(k - i.bodies));
}"""}
    scene["materials"]["probe"] = {"program": "probe", "inputs": {
        "bodies": len(bodies), "p": {"buffer": "probe_out"},
        "x": {"buffer": "rig_position"}, "v": {"buffer": "rig_velocity"}}}
    scene["geometry"]["probe"] = {"topology": "points", "attributes": {"POSITION": "probe_out"},
                                  "widths": {"type": "f32", "data": [0.001] * count}}
    scene["nodes"].append({"name": "probe", "type": "mesh", "geometry": "probe"})
    scene["render"].update(duration=seconds, fps=hz)
    path, take = work / f"{name}-{hz}.json", work / f"{name}-{hz}.vtake"
    path.write_text(json.dumps(scene))
    subprocess.run([VORK, "take", "publish", str(path), "--output", str(take)], check=True)
    data = take.read_bytes()
    offset, = struct.unpack_from("<Q", data, len(data) - 16)
    result = []
    for sample in json.loads(data[offset:-16])["outputs"]["probe"]:
        column = next(c for c in sample["columns"] if c["array"]["semantic"] == "POSITION")
        values = [v for v, in struct.iter_unpack("<f", data[column["offset"]:column["offset"] + 12 * count])]
        rows = [values[3 * i:3 * i + 3] for i in range(count)]
        result.append((rows[:len(bodies)], rows[len(bodies):]))
    return result


failures = []
with tempfile.TemporaryDirectory() as directory:
    for case in (seam, fan8, fan600, corner):
        floor, bodies, seconds, check = case()
        for hz in (240, 480):
            frames = samples(case.__name__, floor, bodies, seconds, hz, Path(directory))
            failures += check(f"{case.__name__} 1/{hz}", frames)
assert not failures, "\n".join(failures)
