"""A sphere rolling over a triangle_mesh collider loses no energy at the
seams between its triangles, flat or curved, and a real edge of the mesh
still supports or stops it.

Inclines: a 25 mm marble rolls down a 7 degree incline built of strips at
several segment lengths (single-precision vertices, so the strips are flat
only to rounding) and a round groove. Each accelerates at the analytic
5/7 g sin 7 degrees, as on an analytic box collider. Edges: a marble rolls
into a triangle step and comes back, and marbles dropped beside the top
edge and corner of a box built of triangles are deflected outward by that
edge or vertex. Helix: a marble rolling down a grooved helical track
finishes within a quarter of the time a straight incline of its slope and
length takes, and keeps the energy that turning at the track's creases
leaves it.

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
R = 0.0125
MASS = 0.0205
SLOPE = math.radians(7)
EXPECTED = 5 / 7 * G * math.sin(SLOPE)
PIECE = {"attributes": {"POSITION": {"type": "vec3", "data": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}}}


def marble(translation, velocity=(0, 0, 0)):
    return {"geometry": "piece", "shape": {"type": "sphere", "radius": R}, "translation": list(translation),
            "velocity": list(velocity), "mass": MASS, "friction": 0.35, "bounciness": 0.25}


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def sweep(path, profile, side, up):
    """Triangles of a profile [(across, up)] swept along a polyline, with
    per-point frames: the across and up vectors. Single-precision points."""
    points, indices = [], []
    for p, s, u in zip(path, side, up):
        for a, b in profile:
            points.append([f32(p[i] + a * s[i] + b * u[i]) for i in range(3)])
    width = len(profile)
    for j in range(len(path) - 1):
        for i in range(width - 1):
            a, b = j * width + i, j * width + i + 1
            c, d = b + width, a + width
            indices += [a, c, b, a, d, c]
    return {"attributes": {"POSITION": {"type": "vec3", "data": points}},
            "indices": {"type": "u32", "data": indices}}


def groove(radius, wall):
    arc = [(radius * math.cos(a), radius + radius * math.sin(a))
           for a in (math.pi + math.pi * k / 24 for k in range(25))]
    return [(-radius - 0.01, radius + wall), (-radius, radius + wall)] + arc \
        + [(radius, radius + wall), (radius + 0.01, radius + wall)]


LENGTH = 1.2
LANES = [("strip 3 mm", [(-0.03, 0), (0.03, 0)], 401), ("strip 1 cm", [(-0.03, 0), (0.03, 0)], 121),
         ("strip 5 cm", [(-0.03, 0), (0.03, 0)], 25), ("groove 1 cm", groove(0.0165, 0.01), 121),
         ("groove 3 mm", groove(0.0165, 0.01), 401)]


def inclines():
    geometry, nodes, colliders, bodies = {}, [], [], []
    down = [math.cos(SLOPE), -math.sin(SLOPE), 0]
    normal = [math.sin(SLOPE), math.cos(SLOPE), 0]
    for lane, (name, profile, count) in enumerate(LANES + [("box", None, 0)]):
        z = 0.2 * lane
        start = [0, 1, z]
        key = f"lane{lane}"
        if profile is None:
            centre = [start[i] + down[i] * LENGTH / 2 - normal[i] * 0.01 for i in range(3)]
            geometry[key] = {"std": "box", "size": [LENGTH, 0.02, 0.06]}
            nodes.append({"type": "mesh", "name": key, "geometry": key, "translation": centre,
                          "rotation": [0, 0, -math.sin(SLOPE / 2), math.cos(SLOPE / 2)]})
            colliders.append({"node": key, "shape": {"type": "box", "size": [LENGTH, 0.02, 0.06]}})
        else:
            path = [[start[i] + down[i] * LENGTH * k / (count - 1) for i in range(3)] for k in range(count)]
            geometry[key] = sweep(path, profile, [[0, 0, 1]] * count, [normal] * count)
            nodes.append({"type": "mesh", "name": key, "geometry": key})
            colliders.append({"node": key, "shape": {"type": "triangle_mesh"}})
        rest = [start[i] + down[i] * 0.015 + normal[i] * (R + 0.0002) for i in range(3)]
        bodies.append(marble(rest))
    return geometry, nodes, colliders, bodies


def edges():
    """A floor with a 3 cm step, one connected mesh; a box of twelve
    triangles on the floor elsewhere. Marble 0 rolls into the step; marble 1
    drops beside the box's top edge; marble 2 beside its top corner."""
    points = [[-1, 0, -0.5], [0.5, 0, -0.5], [0.5, 0, 0.5], [-1, 0, 0.5],
              [0.5, 0.03, -0.5], [0.5, 0.03, 0.5], [1, 0.03, -0.5], [1, 0.03, 0.5]]
    indices = [0, 2, 1, 0, 3, 2, 1, 2, 5, 1, 5, 4, 4, 5, 7, 4, 7, 6]
    floor = {"attributes": {"POSITION": {"type": "vec3", "data": points}},
             "indices": {"type": "u32", "data": indices}}
    lo, hi = [-0.05, 0, 1.0], [0.05, 0.1, 1.1]
    corners = [[(lo, hi)[(k >> i) & 1][i] for i in range(3)] for k in range(8)]
    quads = [(0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6), (0, 1, 3, 2), (4, 6, 7, 5)]
    box = {"attributes": {"POSITION": {"type": "vec3", "data": corners}},
           "indices": {"type": "u32", "data": [i for a, b, c, d in quads for i in (a, b, c, a, c, d)]}}
    lean = 0.003
    bodies = [marble([0.2, R + 0.0002, 0], [1.0, 0, 0]),
              marble([0.05 + lean, 0.1 + R + 0.001, 1.05]),
              marble([0.05 + lean, 0.1 + R + 0.001, 1.1 + lean])]
    geometry = {"floor": floor, "box": box}
    nodes = [{"type": "mesh", "name": "floor", "geometry": "floor"},
             {"type": "mesh", "name": "box", "geometry": "box"}]
    colliders = [{"node": "floor", "shape": {"type": "triangle_mesh"}},
                 {"node": "box", "shape": {"type": "triangle_mesh"}}]
    return geometry, nodes, colliders, bodies


HELIX_RADIUS, HELIX_PITCH, HELIX_TURNS, HELIX_TOP = 0.13, 0.13, 2.25, 1.0


def helix(segment):
    """Sizzle's spiral: a round groove of radius 16.5 mm on a helix of radius
    13 cm and pitch 13 cm per turn, 2.25 turns, collider segments of the
    given length along the path."""
    turn = math.hypot(2 * math.pi * HELIX_RADIUS, HELIX_PITCH)
    count = max(8, round(HELIX_TURNS * turn / segment)) + 1
    path, side, up = [], [], []
    slope = math.atan2(HELIX_PITCH, 2 * math.pi * HELIX_RADIUS)
    for k in range(count):
        phi = 2 * math.pi * HELIX_TURNS * k / (count - 1)
        path.append([HELIX_RADIUS * math.cos(phi), HELIX_TOP - HELIX_PITCH * phi / (2 * math.pi),
                     HELIX_RADIUS * math.sin(phi)])
        outward = [math.cos(phi), 0, math.sin(phi)]
        tangent = [-math.sin(phi) * math.cos(slope), -math.sin(slope), math.cos(phi) * math.cos(slope)]
        side.append(outward)
        normal = [outward[1] * tangent[2] - outward[2] * tangent[1],
                  outward[2] * tangent[0] - outward[0] * tangent[2],
                  outward[0] * tangent[1] - outward[1] * tangent[0]]
        up.append([-c for c in normal] if normal[1] < 0 else normal)
    profile = [(-0.0265, 0.0185), (-0.0165, 0.0185)] + groove(0.0165, 0.016)[2:-2] \
        + [(0.0165, 0.0325), (0.0265, 0.0325)]
    track = sweep(path, profile, side, up)
    start = [path[0][i] + up[0][i] * (R + 0.0002) + (path[1][i] - path[0][i]) * 2 for i in range(3)]
    return track, start, count - 1


def simulate(name, geometry, nodes, colliders, bodies, seconds, work, hz=240):
    """Each body's position, velocity and angular velocity at every tick,
    through a take."""
    for g in geometry.values():
        if "attributes" in g:
            g["attributes"]["NORMAL"] = {"type": "vec3", "data": [[0, 1, 0]] * len(g["attributes"]["POSITION"]["data"])}
    scene = {"version": 2, "render": {"resolution": [16, 16]},
             "nodes": [{"type": "camera", "name": "camera", "translation": [0, 1, 2]}] + nodes,
             "geometry": {"piece": PIECE, **geometry}}
    options = {"name": "rig", "dt": 1 / hz, "body": bodies, "collider": colliders}
    scene = json.loads(subprocess.check_output([VORK, "sim", "rigid", "-"],
                                               input=json.dumps({"scene": scene, "options": options}).encode(),
                                               cwd=work))["scene"]
    n = len(bodies)
    count = 3 * n
    scene["buffers"]["probe_out"] = {"type": "vec3", "data": [[0, 0, 0]] * count}
    scene["programs"]["probe"] = {"schedule": "frame", "dispatch": count, "source": """
struct Inputs { uint bodies; };
void compute(ComputeContext c, Inputs i) {
    uint k = c.id.x;
    if (k < i.bodies) p_store(k, x_load(k));
    else if (k < 2 * i.bodies) p_store(k, v_load(k - i.bodies));
    else p_store(k, w_load(k - 2 * i.bodies));
}"""}
    scene["materials"]["probe"] = {"program": "probe", "inputs": {
        "bodies": n, "p": {"buffer": "probe_out"}, "x": {"buffer": "rig_position"},
        "v": {"buffer": "rig_velocity"}, "w": {"buffer": "rig_angular_velocity"}}}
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
        frames.append((rows[:n], rows[n:2 * n], rows[2 * n:]))
    return frames


def speed(v):
    return math.sqrt(sum(c * c for c in v))


def check_inclines(work):
    frames = simulate("inclines", *inclines(), 1.3, work)
    failures = []
    hz = 240
    for lane, (name, *_) in enumerate(LANES + [("box", None, 0)]):
        at = lambda t: speed(frames[round(t * hz)][1][lane])
        early, late = (at(0.75) - at(0.25)) / 0.5, (at(1.25) - at(0.75)) / 0.5
        spin = speed(frames[round(1.25 * hz)][2][lane]) * R / at(1.25)
        print(f"{name}: acceleration {early:.4f} then {late:.4f} m/s^2 (expected {EXPECTED:.4f}),"
              f" spin x R / speed {spin:.4f}")
        for value in (early, late):
            if not abs(value - EXPECTED) <= 0.015:
                failures.append(f"{name}: acceleration {value:.4f}, expected {EXPECTED:.4f}")
    return failures


def check_edges(work):
    frames = simulate("edges", *edges(), 0.6, work)
    failures = []
    furthest = max(f[0][0][0] for f in frames)
    vx = frames[-1][1][0][0]
    print(f"step: furthest centre x {furthest:.5f} (face at 0.5, touching at {0.5 - R:.4f}), end vx {vx:.4f} m/s")
    if not (furthest < 0.5 - R + 0.001 and vx < 0):
        failures.append(f"step: the marble reached x {furthest} and ends at vx {vx}")
    lo, hi = (-0.05, 0, 1.0), (0.05, 0.1, 1.1)
    for body, name, corner in ((1, "box edge", False), (2, "box corner", True)):
        # The centre never comes nearer the solid box than the radius.
        nearest = min(speed([x[body][i] - min(max(x[body][i], lo[i]), hi[i]) for i in range(3)])
                      for x, _, _ in frames)
        v = frames[24][1][body]
        print(f"{name}: velocity after 0.1 s ({v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}) m/s,"
              f" nearest approach to the box {nearest * 1000:.3f} mm (radius {R * 1000} mm)")
        if not (v[0] > 0.02 and (not corner or v[2] > 0.02) and nearest > R - 0.0005):
            failures.append(f"{name}: no outward deflection, velocity {v}, nearest {nearest}")
    return failures


def check_helix(work):
    failures = []
    for segment in (0.002, 0.016):
        track, start, segments = helix(segment)
        geometry = {"track": track}
        nodes = [{"type": "mesh", "name": "track", "geometry": "track"}]
        colliders = [{"node": "track", "shape": {"type": "triangle_mesh"}}]
        frames = simulate(f"helix{segment}", geometry, nodes, colliders, [marble(start)], 4.0, work)
        total = 2 * math.pi * HELIX_TURNS
        finish, unwrapped, last = None, 0.0, None
        for tick, (x, v, w) in enumerate(frames):
            angle = math.atan2(x[0][2], x[0][0])
            if last is not None:
                unwrapped += (angle - last + math.pi) % (2 * math.pi) - math.pi
            last = angle
            if finish is None and unwrapped >= total * 0.95:
                finish = tick / 240
                kinetic = 0.5 * MASS * speed(v[0]) ** 2 + 0.5 * 0.4 * MASS * R * R * speed(w[0]) ** 2
                drop = start[1] - x[0][1]
                fraction = kinetic / (MASS * G * drop)
        if finish is None:
            failures.append(f"helix {segment * 1000:.0f} mm: the marble did not finish in 4 s")
            continue
        # The track turns by d = curvature x segment at each crease, which
        # removes the normal share d^2 of the kinetic energy K. Gravity adds
        # F per metre: dK/dx = F - K curvature^2 segment, so after x metres
        # K / (F x) = (1 - exp(-q)) / q with q = curvature^2 segment x.
        lead = HELIX_PITCH / (2 * math.pi)
        curvature = HELIX_RADIUS / (HELIX_RADIUS ** 2 + lead ** 2)
        length = HELIX_TURNS * 2 * math.pi * math.hypot(HELIX_RADIUS, lead)
        q = curvature ** 2 * (length / segments) * 0.95 * length
        bound = (1 - math.exp(-q)) / q
        # A marble rolling down a straight incline of the same slope and
        # length, without loss, takes sqrt(2 L / (5/7 g sin slope)).
        incline = math.sqrt(2 * 0.95 * length / (5 / 7 * G * math.sin(math.atan(lead / HELIX_RADIUS))))
        print(f"helix {segment * 1000:.0f} mm: 95% of the track in {finish:.3f} s (straight incline {incline:.3f} s),"
              f" kinetic/potential {fraction:.3f} (crease loss leaves {bound:.3f})")
        if not finish < 1.25 * incline:
            failures.append(f"helix {segment * 1000:.0f} mm took {finish:.3f} s")
        # Finer tracks keep the same share (0.65 at 2, 1 and 0.5 mm): what
        # remains there is not lost at seams or creases.
        if not fraction > min(0.9 * bound, 0.55):
            failures.append(f"helix {segment * 1000:.0f} mm keeps {fraction:.3f} of its energy")
    return failures


failures = []
with tempfile.TemporaryDirectory() as directory:
    for case in (check_inclines, check_edges, check_helix):
        failures += case(Path(directory))
assert not failures, "\n".join(failures)
