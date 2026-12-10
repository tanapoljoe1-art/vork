"""Sphere contacts: one contact per physical touch, the right gap, and a
rebound bounded by restitution where a fast ball grazes an edge.

Sliver: a ball dropped on an isolated triangle a hundred thousand times
longer than it is wide, over a point inside it, comes to rest on it. Far:
a ball at rest without gravity beside a triangle 1.5e6 m from the origin,
where position rounding is 0.125 m, stays at rest; its face is 72 mm away,
beyond the 50 mm radius. Pole: a ball resting on the shared vertex of a
flat fan of 600 triangles is held by one contact constraint, not one per
triangle. Graze: without gravity, a 5 mm ball descending at 1 degree
touches the leading top edge of a 1 mm plate (a box collider, and the same
plate built of triangles) from directly above, at 20, 50 and 200 m/s; with
bounciness 0.1 it leaves upwards at no more than 0.1 times its incoming
vertical speed, and keeps its horizontal speed. A frictionless ball whose
path meets the edge at 40 degrees rebounds as the analytic impulse says.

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
PIECE = {"attributes": {"POSITION": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}}}


def ball(radius, translation, velocity=(0, 0, 0), bounciness=0.0, mass=0.05):
    return {"geometry": "piece", "shape": {"type": "sphere", "radius": radius}, "translation": list(translation),
            "velocity": list(velocity), "mass": mass, "friction": 0.3, "bounciness": bounciness}


def mesh(points, indices):
    return {"attributes": {"POSITION": {"type": "vec3", "data": points},
                           "NORMAL": {"type": "vec3", "data": [[0, 1, 0]] * len(points)}},
            "indices": {"type": "u32", "data": indices}}


def box_mesh(lo, hi):
    corners = [[(lo, hi)[(k >> i) & 1][i] for i in range(3)] for k in range(8)]
    quads = [(0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6), (0, 1, 3, 2), (4, 6, 7, 5)]
    return mesh(corners, [i for a, b, c, d in quads for i in (a, b, c, a, c, d)])


def simulate(name, geometry, colliders, bodies, seconds, work, gravity=None, hz=240):
    """Per tick: each body's position and velocity, the solver's contact
    constraints summed over its candidate pairs, and their least reported
    separation."""
    scene = {"version": 2, "render": {"resolution": [16, 16]},
             "nodes": [{"type": "camera", "name": "camera", "translation": [0, 1, 2]}]
             + [{"type": "mesh", "name": key, "geometry": key, **({"translation": at} if at else {})}
                for key, (_, at) in geometry.items()],
             "geometry": {"piece": PIECE, **{key: g for key, (g, _) in geometry.items()}}}
    options = {"name": "rig", "dt": 1 / hz, "body": bodies, "collider": colliders}
    if gravity is not None:
        options["gravity"] = gravity
    scene = json.loads(subprocess.check_output([VORK, "sim", "rigid", "-"],
                                               input=json.dumps({"scene": scene, "options": options}).encode(),
                                               cwd=work))["scene"]
    n = len(bodies)
    count = 2 * n + 2
    scene["buffers"]["probe_out"] = {"type": "vec3", "data": [[0, 0, 0]] * count}
    scene["programs"]["probe"] = {"schedule": "frame", "dispatch": count, "source": """
struct Inputs { uint bodies; };
void compute(ComputeContext c, Inputs i) {
    uint k = c.id.x;
    if (k < i.bodies) p_store(k, x_load(k));
    else if (k < 2 * i.bodies) p_store(k, v_load(k - i.bodies));
    else {
        uint pairs = required_load(0), contacts = 0, touching = 0;
        float least = 3.4028234e38;
        for (uint pair = 0; pair < pairs; ++pair) {
            uint m = contact_count_load(pair);
            contacts += m;
            touching += m > 0 ? 1 : 0;
            least = min(least, separation_load(pair));
        }
        if (k == 2 * i.bodies) p_store(k, float3(float(contacts), float(touching), float(pairs)));
        else p_store(k, float3(least, 0, 0));
    }
}"""}
    scene["materials"]["probe"] = {"program": "probe", "inputs": {
        "bodies": n, "p": {"buffer": "probe_out"}, "x": {"buffer": "rig_position"},
        "v": {"buffer": "rig_velocity"}, "required": {"buffer": "rig_required"},
        "contact_count": {"buffer": "rig_contact_count"}, "separation": {"buffer": "rig_separation"}}}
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
        frames.append((rows[:n], rows[n:2 * n], rows[2 * n] + [rows[2 * n + 1][0]]))
    return frames


def sliver(work):
    """Ericson's region tests cancel in the determinants of a sliver and
    name an edge for a point inside; the edge's own side then hid it."""
    radius = 0.01
    floor = mesh([[0, 0, 0], [1, 0, 0], [1, 0, 1e-5]], [0, 1, 2])
    frames = simulate("sliver", {"floor": (floor, None)}, [{"node": "floor", "shape": {"type": "triangle_mesh"}}],
                      [ball(radius, [0.75, 0.03, 3e-6])], 0.5, work)
    lowest = min(x[0][1] for x, _, _ in frames)
    x, v, (contacts, _, _, _) = frames[-1]
    print(f"sliver: lowest centre y {lowest * 1000:.3f} mm (radius {radius * 1000} mm), end y {x[0][1] * 1000:.3f} mm,"
          f" end vy {v[0][1]:.4f} m/s, {contacts:.0f} contacts")
    if not (lowest > radius - 0.0005 and abs(x[0][1] - radius) < 0.0005 and abs(v[0][1]) < 0.01 and contacts == 1):
        return [f"sliver: the ball fell to y {lowest} and ends at y {x[0][1]}, vy {v[0][1]}, {contacts} contacts"]
    return []


def far(work):
    """At 1.5e6 m the face point x - plane n rounds back to x, so the gap
    read from it was minus the radius: a contact for a ball 22 mm clear."""
    c, s, radius = 1572864.0, 0.125, 0.05
    floor = mesh([[c + s, c, c], [c, c + s, c], [c, c, c + s]], [0, 1, 2])
    frames = simulate("far", {"floor": (floor, None)}, [{"node": "floor", "shape": {"type": "triangle_mesh"}}],
                      [ball(radius, [c, c, c])], 0.25, work, gravity=[0, 0, 0])
    moved = max(math.dist(x[0], (c, c, c)) for x, _, _ in frames)
    fastest = max(math.hypot(*v[0]) for _, v, _ in frames)
    expected = s / math.sqrt(3) - radius
    gaps = [probe[3] for _, _, probe in frames[1:]]
    print(f"far: reported gap {min(gaps) * 1000:.3f}..{max(gaps) * 1000:.3f} mm (face {expected * 1000:.3f} mm clear),"
          f" largest displacement {moved:.4f} m, fastest {fastest:.5f} m/s")
    if not (moved == 0 and fastest < 1e-6 and all(abs(g - expected) < 1e-4 for g in gaps)):
        return [f"far: a ball {expected} m clear reported gaps {min(gaps)}..{max(gaps)}, moved {moved} m"]
    return []


def pole(work):
    """Every triangle of a fan names the shared vertex for a ball above it;
    one of them supplies the contact."""
    sides, radius = 600, 0.01
    points = [[0, 0, 0]] + [[math.cos(2 * math.pi * k / sides), 0, -math.sin(2 * math.pi * k / sides)]
                            for k in range(sides)]
    indices = [i for k in range(sides) for i in (0, 1 + k, 1 + (k + 1) % sides)]
    frames = simulate("pole", {"floor": (mesh(points, indices), None)},
                      [{"node": "floor", "shape": {"type": "triangle_mesh"}}],
                      [ball(radius, [0, radius + 0.002, 0])], 0.25, work)
    counts = [round(probe[0]) for _, _, probe in frames]
    settled = counts[len(counts) // 2:]
    x, v, (_, _, pairs, _) = frames[-1]
    print(f"pole: contacts per tick after landing {min(settled)}..{max(settled)} over {pairs:.0f} candidate pairs,"
          f" end y {x[0][1] * 1000:.3f} mm, end speed {math.hypot(*v[0]):.5f} m/s")
    failures = []
    if settled != [1] * len(settled):
        failures.append(f"pole: {max(settled)} contact constraints for one resting ball")
    if not (abs(x[0][1] - radius) < 0.0005 and math.hypot(x[0][0], x[0][2]) < 1e-6):
        failures.append(f"pole: the ball ends at {x[0]}")
    return failures


def corner_miss(work):
    # Relative to the leading top edge, the closest point on the path is
    # 1.1 radii away. Start 0.8 radii before it and cross it in one tick.
    radius = 0.005
    diagonal = radius / math.sqrt(2)
    size = [1, 0.1, 0.2]
    box = ({"std": "box", "size": size}, [0.5, -0.05, 0])
    triangle = (mesh([[0, 0, -0.1], [0, 0, 0.1], [1, 0, 0]], [0, 1, 2]), None)
    for geometry, shape in [(box, {"type": "box", "size": size}), (triangle, {"type": "triangle_mesh"})]:
        name = f"corner-miss-{shape['type']}"
        frames = simulate(name, {"solid": geometry}, [{"node": "solid", "shape": shape}],
                          [ball(radius, [-1.9 * diagonal, 0.3 * diagonal, 0], [4, 4, 0])],
                          3 / 240, work, gravity=[0, 0, 0])
        _, _, (_, _, pairs, gap) = frames[1]
        if pairs != 1 or not math.isclose(gap, 0.1 * radius, abs_tol=1e-6):
            return [f"{name}: expected one pair clearing the edge by {0.1 * radius} m, got {pairs} pairs and gap {gap} m"]
        if any(math.dist(vel[0], [4, 4, 0]) > 1e-5 for _, vel, _ in frames):
            return [f"{name}: the sphere changed velocity"]
    return []


def graze(work):
    """Without gravity a path through the point a radius above the plate's
    leading top edge touches that edge from directly above: the contact
    normal is vertical and only s sin 1 degree closes. A contact read at the
    shell distance, before the touch, had a normal tilted back towards the
    ball and launched it. A path a smaller height above the edge really
    hits it; without friction the rebound is the analytic restitution
    impulse along the normal at the touch."""
    radius, bounciness, angle, hit = 0.005, 0.1, math.radians(1.0), math.radians(40)
    size, top, front = [1.0, 0.001, 0.2], 0.1005, 0.3
    geometry, colliders, bodies, cases = {}, [], [], []
    z = 0.0
    for case, speed in [("graze", 20.0), ("graze", 50.0), ("graze", 200.0), ("hit", 50.0)]:
        for kind in ("box", "triangles"):
            key = f"{case}_{kind}{speed:g}"
            if kind == "box":
                geometry[key] = ({"std": "box", "size": size}, [0.8, 0.1, z])
                colliders.append({"node": key, "shape": {"type": "box", "size": size}})
            else:
                geometry[key] = (box_mesh([front, 0.0995, z - 0.1], [front + 1.0, top, z + 0.1]), None)
                colliders.append({"node": key, "shape": {"type": "triangle_mesh"}})
            if case == "graze":
                bodies.append(ball(radius, [0.0, top + radius + front * math.tan(angle), z],
                                   [speed * math.cos(angle), -speed * math.sin(angle), 0], bounciness, 0.004))
            else:
                body = ball(radius, [0.0, top + radius * math.cos(hit), z], [speed, 0, 0], bounciness, 0.004)
                body["friction"] = 0.0
                bodies.append(body)
            cases.append((key, case, speed))
            z += 1.0
    frames = simulate("graze", geometry, colliders, bodies, 0.05, work, gravity=[0, 0, 0])
    failures = []
    for body, (key, case, speed) in enumerate(cases):
        over = [(x[body], v[body]) for x, v, _ in frames if front < x[body][0] < front + 1.0]
        if not over:
            failures.append(f"{key}: the ball never crossed over the plate")
            continue
        if case == "graze":
            # The first tick after the ball has crossed the edge, while it is over the plate.
            v = over[0][1]
            allowed = bounciness * speed * math.sin(angle) + 0.02
            lowest = min(x[1] for x, _ in over)
            line = (f"{key}: after the edge v ({v[0]:.3f}, {v[1]:+.4f}) m/s, allowed vy <= {allowed:.3f};"
                    f" lowest centre {(lowest - top) * 1000:.3f} mm above the plate")
            bad = v[1] > allowed or v[0] < 0.98 * speed * math.cos(angle) or lowest < top + radius - 0.0005
        else:
            v = frames[-1][1][body]
            closing = speed * math.sin(hit)
            want = (speed - (1 + bounciness) * closing * math.sin(hit), (1 + bounciness) * closing * math.cos(hit))
            line = f"{key}: rebound v ({v[0]:.3f}, {v[1]:+.3f}) m/s, analytic ({want[0]:.3f}, {want[1]:+.3f})"
            bad = math.dist(v[:2], want) > 0.01 * speed or abs(v[2]) > 1e-3
        if REPORT or bad:
            print(line)
        if bad:
            failures.append(line)
    if not REPORT and not failures:
        print(f"graze: {len(cases)} balls leave the edge as restitution allows")
    return failures


failures = []
with tempfile.TemporaryDirectory() as directory:
    for case in (sliver, far, pole, graze, corner_miss):
        failures += case(Path(directory))
assert not failures, "\n".join(failures)
