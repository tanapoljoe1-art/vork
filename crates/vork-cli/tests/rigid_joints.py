"""Physical witnesses for joints and committed rigid take events. Set VORK_BIN."""
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


def box(name, size, **options):
    return {"name": name, "geometry": "piece", "shape": {"type": "box", "size": size}, **options}


def ball(radius, **options):
    return {"geometry": "piece", "shape": {"type": "sphere", "radius": radius}, **options}


def joint(kind, a, b, **options):
    return {"type": kind, "a": a, "b": b, **options}


def publish(directory, name, bodies, joints, *, duration, dt=1 / 120, gravity=(0, -9.81, 0), floor=False, replay=False, paddle=None, default_sleep=False):
    binary = os.environ.get("VORK_BIN") or shutil.which("vork")
    scene = {"version": 2, "geometry": {"piece": {"std": "box", "size": [1, 1, 1]}},
             "nodes": [{"type": "camera", "translation": [0, 1, 5]}],
             "render": {"resolution": [32, 32], "duration": duration, "fps": 30}}
    options = {"name": name, "body": bodies, "joint": joints, "dt": dt, "gravity": gravity}
    if not default_sleep:
        options["sleep"] = False
    if floor:
        scene["nodes"].append({"type": "mesh", "name": "floor", "geometry": "piece", "translation": [0, -.05, 0]})
        options["collider"] = [{"node": "floor", "shape": {"type": "box", "size": [5, .1, 5]}}]
    if paddle:
        scene["geometry"]["paddle_mesh"] = {"std": "box", "size": [.1, 1, 1]}
        scene["geometry"]["second_paddle_mesh"] = dict(scene["geometry"]["paddle_mesh"])
        scene["nodes"].append({"type": "node", "name": "carrier", "children": [
            {"type": "mesh", "name": "paddle", "geometry": "paddle_mesh"},
            {"type": "mesh", "name": "secondPaddle", "geometry": "second_paddle_mesh", "translation": [0, 3, 0]}]})
        scene["animation"] = [{"tracks": [{"path": ["nodes", "carrier", "translation"],
            "interpolation": paddle, "keys": [[0, [-1, 0, 0]], [1/32, [1, 0, 0]], [1/16, [-1, 0, 0]]]}]}]
        options["collider"] = [{"node": node, "shape": {"type": "box", "size": [.1, 1, 1]}}
                               for node in ("paddle", "secondPaddle")]
    def command(*args, data=None):
        return subprocess.run([binary, *args], cwd=directory, input=data, text=True,
                              stdout=subprocess.PIPE, check=True).stdout
    built = json.loads(command("sim", "rigid", "-", "--inline", data=json.dumps({"scene": scene, "options": options})))
    source = directory / (name + ".json")
    source.write_text(json.dumps(built["scene"]))
    archive = source.with_suffix(".vtake")
    def record(path):
        generation = json.loads(command("take", "publish", "--ticks", source, "--output", path))["generation"]
        def read_events():
            return [json.loads(line) for line in command("take", "events", path, "--generation", generation,
                                                         "--solver", name).splitlines()]
        events = read_events()
        assert read_events() == events
        return events
    events = record(archive)
    if replay:
        replay_events = record(directory / (name + "-replay.vtake"))
        assert replay_events == events, (name, events, replay_events)
    data = archive.read_bytes()
    index = json.loads(data[struct.unpack_from("<Q", data, len(data)-16)[0]:-16])
    samples, = index["outputs"].values()  # one shared render geometry
    def column(row, semantic):
        info = next(c for c in row["columns"] if c["array"]["semantic"] == semantic)
        components = info["array"]["components"]
        count = info["array"]["count"]
        stride = 4 * components
        raw = bytearray(data[info["offset"]:info["offset"] + stride * count])
        for offset, length in info.get("patches", ()):
            end = offset + length
            while offset < end:
                idx, = struct.unpack_from("<I", data, offset)
                offset += 4
                for comp in range(components):
                    diff, = struct.unpack_from("<h", data, offset)
                    offset += 2
                    target = idx * stride + comp * 4
                    if diff == -32768:
                        val, = struct.unpack_from("<I", data, offset)
                        offset += 4
                    else:
                        old, = struct.unpack_from("<I", raw, target)
                        val = (old + diff) & 0xffffffff
                    struct.pack_into("<I", raw, target, val)
        return list(struct.iter_unpack("<" + "f" * components, raw))
    poses = [(column(s, "TRANSLATION"), column(s, "ROTATION")) for s in samples]
    return poses, events


def mechanisms(work):
    for sign in (-1, 1):
        rows, _ = publish(work, "hinge" + ("P" if sign > 0 else "N"),
            [box("beam", [1, 1, 1], translation=[0, 0, 1])],
            [joint("revolute", "beam", "world", frame_a={"translation": [0, 0, -1]}, limits=[-.45, .45])],
            gravity=[0, sign*9.81, 0], duration=1)
        angles = [2*math.atan2(q[0][0], q[0][3]) for _, q in rows]
        limit = max(-sign * angle for angle in angles)
        print("hinge", sign, "stop radians", limit, flush=True)
        assert .43 < limit < .48
    rows, _ = publish(work, "slide", [box("carriage", [1, 1, 1], velocity=[2, 1, 2])],
                      [joint("prismatic", "carriage", "world", limits=[-.5, .5])], duration=.7)
    print("carriage final translation", rows[-1][0][0], flush=True)
    assert abs(rows[-1][0][0][0] - .5) < .02
    assert max(max(abs(pos[0][1]), abs(pos[0][2])) for pos, _ in rows) < .01
    rows, _ = publish(work, "rope", [ball(.1, name="weight", translation=[.4, 0, 0], velocity=[2, 0, 0])],
                      [joint("distance", "weight", "world", limits=[0, 1])], gravity=[0, 0, 0], duration=.6)
    print("rope slack and taut x", rows[len(rows)//4][0][0][0], rows[-1][0][0][0], flush=True)
    assert abs(rows[len(rows)//4][0][0][0] - .7) < .04
    assert .99 < rows[-1][0][0][0] < 1.01
    for loaded in (False, True):
        bodies = [box("seesaw", [.35, .1, 2], translation=[0, .8, 0])]
        if loaded:
            bodies.append(ball(.1, name="marble", translation=[0, 1.6, .65], mass=.5))
        rows, _ = publish(work, "seesaw" + str(int(loaded)), bodies,
            [joint("revolute", "seesaw", "world", frame_b={"translation": [0, .8, 0]}, limits=[-.6, .6])], duration=.8)
        angle = max(2*abs(math.atan2(q[0][0], q[0][3])) for _, q in rows)
        print("seesaw", loaded, "max radians", angle, flush=True)
        assert (.1 < angle < .66) if loaded else angle < .01


def rope_sleep(work):
    rope = [joint("distance", "weight", "world", limits=[0, 1])]
    for label, start, gravity, duration, sleeping in [
        ("slack", [.4, 0, 0], -.001, 2, 0),
        ("taut", [0, -1, 0], -9.81, 2, 1),
        ("swing", [.6, 0, 0], -9.81, .6, 0),
    ]:
        rows, _ = publish(work, label, [ball(.1, name="weight", translation=start)], rope,
                          gravity=[0, gravity, 0], duration=duration, default_sleep=True)
        pos = rows[-1][0][0]
        if label == "slack":
            assert -.0021 < pos[1] < -.0019, pos
        elif label == "swing":
            assert pos[0] < .5 and abs(math.hypot(*pos) - 1) < .01, pos
        query = [{"buffer": label + "_asleep", "at": duration}]
        binary = os.environ.get("VORK_BIN") or shutil.which("vork")
        result = json.loads(subprocess.check_output(
            [binary, "ask", str(work / (label + ".json")), json.dumps(query)], cwd=work))
        assert result == [[sleeping]], (label, result)
        print(label, pos, "asleep", sleeping, flush=True)


def limit_crossings(work):
    for y, z in ((1, 0), (0, -2)):
        rows, _ = publish(work, f"pin{abs(y)}", [ball(.01, name="bob", velocity=[0, y, z])],
            [joint("distance", "bob", "world", limits=[0, 0])], gravity=[0, 0, 0], duration=.04)
        assert all(math.dist(pos[0], (0, 0, 0)) < 1e-6 for pos, _ in rows)
    # A second ball is struck before the first reaches its rope limit. With
    # equal masses an elastic hit transfers the full incident momentum.
    for hz in (100, 80):
        dt = 1 / hz
        _, events = publish(work, "earlyHit" + str(hz),
            [ball(.01, name="bob", mass=1, translation=[.99, 0, 0], velocity=[2, 0, 0], bounciness=0),
             ball(.01, name="other", mass=1, translation=[1.014, 0, 0], bounciness=1)],
            [joint("distance", "bob", "world", limits=[0, 1])], dt=dt, gravity=[0, 0, 0], duration=.05)
        hit = next(e for e in events if e["type"] == "impact")
        assert hit["time"] < .005 and abs(abs(hit["impulse"][0])-2) < .02, hit


def rotating_distance(work):
    for moving in (False, True):
        bodies = [ball(.1, name="spinner", angular_velocity=[0, 0, 1])]
        anchor = "world"
        frame_b = [2, 0, 0]
        if moving:
            anchor = "sled"
            bodies.append(ball(.1, name=anchor, translation=[2, 0, 0], velocity=[.02, 0, 0]))
            frame_b = [0, 0, 0]
        rows, _ = publish(work, "movingRope" if moving else "spinningRope", bodies,
            [joint("distance", "spinner", anchor, limits=[0, 1.007],
                   frame_a={"translation":[1, 0, 0]}, frame_b={"translation":frame_b})],
            gravity=[0, 0, 0], duration=.1, dt=1 / 10)
        centres, turns = rows[-1]
        x, y, z, w = turns[0]
        offset = (1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y))
        point = [c+r for c, r in zip(centres[0], offset)]
        length = math.dist(point, centres[1] if moving else frame_b)
        print("rotating rope", anchor, "distance", length, flush=True)
        assert len(rows) >= 2 and 1.006 < length < 1.0075, (anchor, length)


def impacts(work):
    for mass in (1, 2):
        _, onset = publish(work, f"overlap{mass}",
            [ball(.1, mass=mass, translation=[0, .09, 0], velocity=[0, -.1, 0], bounciness=0)],
            [], floor=True, duration=.04, gravity=[0, 0, 0])
        assert len(onset) == 1 and abs(onset[0]["impulse"][1] + .1*mass) < 1e-4, onset
    _, events = publish(work, "bounces", [ball(.1, translation=[0, 1.1, 0], bounciness=.65)], [],
                        floor=True, duration=1.2, replay=True)
    print("bounces", events, flush=True)
    assert len(events) == 2 and events[0]["time"] < events[1]["time"]
    for row in events:
        assert row["type"] == "impact" and row["a"] == {"id": 0} and row["b"] == {"node": "floor"}
        assert row["normal"][1] < -.99 and row["impulse"][1] < 0 and abs(row["point"][1]) < .005
        assert abs(row["time"] - ((row["tick"] - 1)/120 + row["offset"])) < 1e-6
    _, events = publish(work, "rest", [ball(.1, translation=[0, .1, 0])], [], floor=True, duration=2)
    print("rest event count", len(events), flush=True)
    assert not events


def pane(work):
    for hz in (120, 240):
        bodies = [box("left", [.5, 1, .12], translation=[-.25, 0, 0]),
                  box("right", [.5, 1, .12], translation=[.25, 0, 0]),
                  ball(.08, name="first", mass=.08, velocity=[0, 0, 2], translation=[.25, -.2, -.4], bounciness=.3),
                  ball(.08, name="second", mass=1, velocity=[0, 0, 6], translation=[.25, .2, -2.25], bounciness=.3)]
        for control in ("intact", "loose", "break"):
            joints = [joint("fixed", "left", "world", frame_b={"translation": [-.25, 0, 0]})]
            if control != "loose":
                seam = joint("fixed", "left", "right", frame_a={"translation": [.25, 0, 0]},
                             frame_b={"translation": [-.25, 0, 0]})
                if control == "break":
                    seam["break_force"] = 70
                joints.append(seam)
            rows, events = publish(work, control+str(hz), bodies, joints, dt=1 / hz, duration=.8, gravity=[0, 0, 0],
                                   replay=control == "break")
            breaks = [r for r in events if r["type"] == "break"]
            print("pane", hz, control, "right final z", rows[-1][0][1][2], "breaks", breaks, flush=True)
            assert len(breaks) == int(control == "break")
            if control == "intact":
                assert abs(rows[-1][0][1][2]) < .02
            elif control == "loose":
                assert rows[int(.32*hz)][0][1][2] > .01
            else:
                assert breaks[0]["a"] == "left" and breaks[0]["b"] == "right"
                assert .32 < breaks[0]["time"] < .42
                assert abs(rows[int(.3*hz)][0][1][2]) < .01 and rows[-1][0][1][2] > .03


def glue_support_and_impact(work):
    # The floor reaction exceeds this deliberately weak bond's force limit.
    # Settling cannot break it. A closing contact with the same floor can.
    for drop in (0., .25):
        bodies = [box("lower", [.2]*3, mass=1, translation=[0, .1+drop, 0]),
                  box("upper", [.2]*3, mass=1, translation=[0, .3+drop, 0])]
        glue = joint("glue", "lower", "upper", frame_a={"translation": [0, .1, 0]},
                     frame_b={"translation": [0, -.1, 0]}, break_force=1)
        poses, events = publish(work, "glueDrop" if drop else "glueRest", bodies, [glue],
                                duration=.45, floor=True)
        breaks = [r for r in events if r["type"] == "break"]
        if drop:
            impact = next(r for r in events if r["type"] == "impact" and r["b"] == {"node": "floor"})
            assert len(breaks) == 1 and abs(breaks[0]["time"]-impact["time"]) < 1e-6
        else:
            assert not breaks
            assert max(math.dist(row[i], poses[0][0][i])
                       for row, _ in poses for i in range(2)) < .001


def gentle_onset_stack(work):
    # A tiny contact onset in one corner of a multi-course resting island must
    # not charge unconverged gravity support to distant glue seams (#5750).
    bodies, joints = [], []
    for r in range(4):
        for c in range(3):
            x, y = .6 * (c - 1), .14 + .28 * r
            a, b = f"b{r}_{c}_l", f"b{r}_{c}_r"
            bodies.append(box(a, [.3, .28, .24], mass=10, translation=[x - .15, y, 0]))
            bodies.append(box(b, [.3, .28, .24], mass=10, translation=[x + .15, y, 0]))
            joints.append(joint("glue", a, b, frame_a={"translation": [.15, 0, 0]},
                                frame_b={"translation": [-.15, 0, 0]}, break_force=20, break_torque=5))
    bodies.append(ball(.02, name="pebble", mass=.001, translation=[-.6, .70, .22], velocity=[0, 0, -.5]))
    _, events = publish(work, "gentleStack", bodies, joints, duration=.3, floor=True)
    breaks = [r for r in events if r["type"] == "break"]
    print("gentle stack breaks", len(breaks), flush=True)
    assert not breaks, breaks


def fast_inelastic_glue(work):
    # A fast inelastic projectile must reach time of impact instead of shedding
    # impulse into a speculative stop without onset events or glue failure (#5751).
    bodies = [box("front", [.6, .28, .12], mass=30, translation=[0, .14, .06], asleep=True),
              box("back", [.6, .28, .12], mass=30, translation=[0, .14, -.06], asleep=True),
              ball(.1, name="ball", mass=5, translation=[0, .14, 2.], velocity=[0, 0, -1000], bounciness=0)]
    joints = [joint("glue", "front", "back", frame_a={"translation": [0, 0, -.06]},
                    frame_b={"translation": [0, 0, .06]}, break_force=500, break_torque=50)]
    _, events = publish(work, "fastInelastic", bodies, joints, duration=.02, floor=True, default_sleep=True)
    hit = next(r for r in events if r["type"] == "impact" and "ball" in (r["a"], r["b"]))
    breaks = [r for r in events if r["type"] == "break"]
    print("fast inelastic", hit, breaks, flush=True)
    assert abs(hit["time"] - 0.00178) < 1e-4, hit
    assert abs(hit["point"][2] - 0.12) < .01, hit
    assert math.dist(hit["impulse"], [0, 0, 0]) > 3500., hit
    assert len(breaks) == 1 and abs(breaks[0]["time"] - hit["time"]) < 1e-6, breaks


def glue_causal_chain(work):
    # A glue bond must not transmit an impact impulse beyond its breaking
    # capacity across a chain of glued pieces on one tick.
    bodies = [box(f"b{i}", [.2, .2, .2], mass=1., translation=[.2 * i, 0., 0.]) for i in range(5)]
    bodies.append(ball(.05, name="striker", mass=2., translation=[0., 0., -.25], velocity=[0., 0., 20.], bounciness=.2))
    joints = [joint("glue", f"b{i}", f"b{i+1}", frame_a={"translation": [.1, 0., 0.]},
                    frame_b={"translation": [-.1, 0., 0.]}, break_force=100., break_torque=50.)
              for i in range(4)]
    rows, events = publish(work, "glueCausal", bodies, joints, duration=.05, dt=1 / 240, gravity=[0, 0, 0])
    breaks = [r for r in events if r["type"] == "break"]
    print("glue causal chain", len(breaks), breaks, "final z", [round(rows[-1][0][i][2], 3) for i in range(5)], flush=True)
    assert len(breaks) == 1 and breaks[0]["a"] == "b0" and breaks[0]["b"] == "b1", breaks
    assert rows[-1][0][0][2] > .25 and abs(rows[-1][0][4][2]) < .05, rows[-1][0]
    # Asymmetric world-anchored glue with only break_force must not inject phantom
    # angular impulse from unclamped linear reactions before the linear clamp runs.
    anchor_bodies = [box("pane", [.2, .2, .2], mass=1., translation=[0., 0., 0.]),
                     ball(.05, name="striker", mass=2., translation=[0., 0., -.25], velocity=[0., 0., 20.], bounciness=.2)]
    anchor_joints = [joint("glue", "pane", "world", frame_a={"translation": [.1, 0., 0.]},
                           frame_b={"translation": [.1, 0., 0.]}, break_force=100.)]
    _, anchor_events = publish(work, "glueAnchor", anchor_bodies, anchor_joints, duration=.03, dt=1 / 240, gravity=[0, 0, 0])
    anchor_breaks = [r for r in anchor_events if r["type"] == "break"]
    print("glue anchor break", anchor_breaks, flush=True)
    assert len(anchor_breaks) == 1, anchor_breaks
    assert math.dist(anchor_breaks[0]["angular_impulse"], [0, 0, 0]) < .25, anchor_breaks[0]


def coplanar_hull_stack(work):
    # A convex hull with a multi-triangle face whose f64 normals differ only
    # below f32 precision leaves internal diagonals with a zero f32 wedge.
    # Edge-edge SAT must ignore those degenerate wedges instead of reporting
    # a false separating axis and letting stacked hulls pass through each other.
    verts = [
        [-.15, -.14, -.12], [.15, -.14, -.12], [.15, -.14, .12], [-.15, -.14, .12],
        [-.15,  .14, -.12], [.15,  .14, -.12], [.15,  .14, .12], [-.15,  .14, .12],
        # Perturbed ~1e-8 outward on the +x/+z slant to force distinct f64 normals
        # that round to equal f32 normals across the diagonal.
        [.15 + 1e-8, 0.0, 0.0], [.15, 0.04, -.04], [.15, -.04, .04],
    ]
    bodies = [
        {"name": "lower", "geometry": "piece", "shape": {"type": "convex_hull", "vertices": verts},
         "mass": 5, "translation": [0, .14, 0]},
        {"name": "upper", "geometry": "piece", "shape": {"type": "convex_hull", "vertices": verts},
         "mass": 5, "translation": [0, .42, 0]},
    ]
    rows, events = publish(work, "coplanarStack", bodies, [], duration=.1, floor=True)
    print("coplanar stack final y", rows[-1][0][0][1], rows[-1][0][1][1], "events", len(events), flush=True)
    assert not events, events
    assert abs(rows[-1][0][1][1] - .42) < .002, rows[-1][0][1]


def pure_couple(work):
    # The centres and attachment coincide. Arresting this spin takes torque
    # alone, so a force-only threshold must leave the joint intact.
    for field, threshold in (("break_force", 1), ("break_torque", 5)):
        rows, events = publish(work, field, [box("rotor", [1, 1, 1], mass=1, angular_velocity=[0, 0, 3])],
            [joint("fixed", "rotor", "world", **{field: threshold})], gravity=[0, 0, 0], duration=.05)
        breaks = [row for row in events if row["type"] == "break"]
        print("pure couple", field, breaks, flush=True)
        assert len(breaks) == int(field == "break_torque")
        if breaks:
            event = breaks[0]
            assert event["a"] == "rotor" and event["b"] == "world"
            assert math.dist(event["impulse"], [0, 0, 0]) < 1e-5 and event["angular_impulse"][2] > .45


def glue_rigidity_and_sleep(work):
    # Unbroken glue clusters must hold zero seam separation across grounded
    # (sleeping or awake), floor-resting, and freely spinning assemblies (#6168).
    def qmul(a, b):
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return (aw*bx + bw*ax + ay*bz - az*by, aw*by + bw*ay + az*bx - ax*bz,
                aw*bz + bw*az + ax*by - ay*bx, aw*bw - ax*bx - ay*by - az*bz)
    def qconj(q):
        return (-q[0], -q[1], -q[2], q[3])
    def qrot(q, v):
        qx, qy, qz, qw = q
        vx, vy, vz = v
        tx, ty, tz = 2*(qy*vz - qz*vy), 2*(qz*vx - qx*vz), 2*(qx*vy - qy*vx)
        return (vx + qw*tx + qy*tz - qz*ty, vy + qw*ty + qz*tx - qx*tz, vz + qw*tz + qx*ty - qy*tx)
    def max_rel_error(rows):
        p0_0, q0_0 = rows[0][0][0], rows[0][1][0]
        p1_0, q1_0 = rows[0][0][1], rows[0][1][1]
        rel0 = tuple(p1_0[k] - p0_0[k] for k in range(3))
        max_pos = max_rot = 0.0
        for pos, rot in rows:
            qc = qmul(rot[0], qconj(q0_0))
            exp_p1 = tuple(pos[0][k] + r for k, r in enumerate(qrot(qc, rel0)))
            max_pos = max(max_pos, math.dist(pos[1], exp_p1))
            qd = qmul(rot[1], qconj(qmul(qc, q1_0)))
            max_rot = max(max_rot, 2*math.atan2(math.hypot(*qd[:3]), abs(qd[3])))
        return max_pos, max_rot

    # 1. Grounded asleep glue stack stays asleep with zero drift under gravity.
    bodies = [box("lo", [.2, .2, .2], mass=1, translation=[0, .1, 0], asleep=True),
              box("hi", [.2, .2, .2], mass=1, translation=[0, .3, 0], asleep=True)]
    joints = [joint("glue", "lo", "world", frame_b={"translation": [0, .1, 0]}, break_force=500),
              joint("glue", "lo", "hi", frame_a={"translation": [0, .1, 0]},
                    frame_b={"translation": [0, -.1, 0]}, break_force=500)]
    rows, events = publish(work, "glueSleep", bodies, joints, duration=.1, default_sleep=True)
    assert not events and all(pos == rows[0][0] and rot == rows[0][1] for pos, rot in rows)
    binary = os.environ.get("VORK_BIN") or shutil.which("vork")
    asleep = json.loads(subprocess.check_output(
        [binary, "ask", str(work / "glueSleep.json"), json.dumps([{"buffer": "glueSleep_asleep", "at": .1}])], cwd=work))
    assert asleep == [[1, 1]], asleep

    # 2. Grounded awake glue stack keeps exact zero drift under gravity.
    awake = [box("lo", [.2, .2, .2], mass=1, translation=[0, .1, 0]),
             box("hi", [.2, .2, .2], mass=1, translation=[0, .3, 0])]
    rows, _ = publish(work, "glueAwake", awake, joints, duration=.1)
    assert all(pos == rows[0][0] and rot == rows[0][1] for pos, rot in rows)

    # 3. Ungrounded floor-resting and mid-air spinning glued pairs keep exact rigid pose.
    pair_joint = [joint("glue", "lo", "hi", frame_a={"translation": [0, .1, 0]},
                        frame_b={"translation": [0, -.1, 0]}, break_force=500)]
    rows, _ = publish(work, "glueFloor", awake, pair_joint, duration=.1, floor=True)
    pos_err, rot_err = max_rel_error(rows)
    print("glue floor rel err", pos_err, rot_err, flush=True)
    assert pos_err < 1e-6 and rot_err < 1e-5, (pos_err, rot_err)

    w0 = (0., 6., 2.)
    spin_bodies = [
        box("lo", [.2, .2, .2], mass=1, translation=[0, -.1, 0], velocity=[.2, 0., 0.], angular_velocity=list(w0)),
        box("hi", [.2, .2, .2], mass=1, translation=[0, .1, 0], velocity=[-.2, 0., 0.], angular_velocity=list(w0)),
    ]
    rows, _ = publish(work, "glueSpin", spin_bodies, pair_joint, duration=.25, dt=1 / 240, gravity=[0, 0, 0])
    pos_err, rot_err = max_rel_error(rows)
    qd = qmul(rows[-1][1][0], qconj(rows[-2][1][0]))
    w_final = 2*math.atan2(math.hypot(*qd[:3]), abs(qd[3])) * 240.0
    print("glue spin rel err", pos_err, rot_err, "w", w_final, flush=True)
    assert pos_err < 1e-6 and rot_err < 1e-5, (pos_err, rot_err)
    assert abs(w_final - math.hypot(*w0)) / math.hypot(*w0) < 0.02, w_final


def moving_paddle(work):
    for mode in ("STEP", "LINEAR"):
        bodies = [ball(.05, name="ball"), ball(.05, name="remote", translation=[0, 10, 0]),
                  ball(.05, name="second", translation=[0, 3, 0])]
        rows, events = publish(work, "paddle" + mode, bodies, [], duration=.125, dt=1 / 16,
                               gravity=[0, 0, 0], paddle=mode)
        assert all(pos[1] == (0., 10., 0.) for pos, _ in rows)
        hits = [e for e in events if e["type"] == "impact" and e["b"] == {"node": "paddle"}]
        second = [e for e in events if e["type"] == "impact" and e["b"] == {"node": "secondPaddle"}]
        assert [e["time"] for e in hits] == [e["time"] for e in second]
        print("returning paddle", mode, "hits", hits, flush=True)
        if mode == "STEP":
            assert not hits and all(pos[0] == (0., 0., 0.) for pos, _ in rows)
        else:
            assert hits and 0.013 < hits[0]["time"] < 0.016 and rows[-1][0][0][0] > .1


def blender_joints(work):
    # 1. Generic 6-DOF hinged door around Y with asymmetric limits [-1.4, 0.2] (tests gimbal-free Y axis past 90 deg)
    rows, _ = publish(work, "genericDoor",
        [box("door", [0.9, 2.0, 0.06], translation=[0.45, 1.0, 0.0], mass=12.0,
             velocity=[0.0, 0.0, -2.25], angular_velocity=[0.0, 5.0, 0.0])],
        [joint("generic", "door", "world",
               frame_a={"translation": [-0.45, 0.0, 0.0]},
               frame_b={"translation": [0.0, 1.0, 0.0]},
               linear_limits={"x": [0, 0], "y": [0, 0], "z": [0, 0]},
               angular_limits={"x": [0, 0], "y": [-1.4, 0.2], "z": [0, 0]})],
        duration=0.8, dt=1 / 240)
    angles = [2 * math.atan2(q[0][1] if q[0][3] >= 0 else -q[0][1], abs(q[0][3])) for _, q in rows]
    print("generic door max/end rad", max(angles), angles[-1], flush=True)
    assert 1.38 < max(angles) < 1.42, max(angles)
    assert all(abs(pos[0][1] - 1.0) < 0.005 for pos, _ in rows)

    # 2. Piston: free/limited linear X and angular X, locked Y/Z translation and Y/Z rotation
    rows, _ = publish(work, "piston",
        [box("rod", [0.4, 0.4, 0.4], velocity=[3.0, 2.0, -2.0], angular_velocity=[5.0, 2.0, -2.0])],
        [joint("piston", "rod", "world",
               linear_limits={"x": [-0.3, 0.3]},
               angular_limits={"x": [-0.8, 0.8]})],
        gravity=[0, 0, 0], duration=0.5, dt=1 / 240)
    end_x = rows[-1][0][0][0]
    end_ang = 2 * math.atan2(rows[-1][1][0][0], rows[-1][1][0][3])
    max_yz = max(max(abs(p[0][1]), abs(p[0][2])) for p, _ in rows)
    print("piston end x/ang/yz", end_x, end_ang, max_yz, flush=True)
    assert abs(end_x - 0.3) < 0.01 and abs(end_ang - 0.8) < 0.02 and max_yz < 0.002

    # 3. Generic spring (SPRING2): 10 kg mass, k=400 N/m, c=80 N*s/m -> exact static sag mg/k = 0.24525 m
    rows, _ = publish(work, "springSag",
        [box("mass", [0.3, 0.3, 0.3], translation=[0.0, 1.0, 0.0], mass=10.0)],
        [joint("generic_spring", "mass", "world",
               frame_b={"translation": [0.0, 1.0, 0.0]},
               linear_limits={"x": [0, 0], "y": [-0.5, 0.5], "z": [0, 0]},
               angular_limits={"x": [0, 0], "y": [0, 0], "z": [0, 0]},
               linear_spring={"y": {"stiffness": 400.0, "damping": 80.0}})],
        duration=2.0, dt=1 / 240)
    sag = 1.0 - rows[-1][0][0][1]
    print("spring static sag", sag, "analytic", 98.1 / 400.0, flush=True)
    assert abs(sag - 98.1 / 400.0) < 0.005, sag

    # 4. Motor: revolute + angular motor (I_x=1.0 for 6 kg unit cube -> alpha = 2/1 = 2 rad/s^2, target 4 rad/s)
    rows, _ = publish(work, "motorWheel",
        [box("wheel", [1.0, 1.0, 1.0], mass=6.0)],
        [joint("revolute", "wheel", "world"),
         joint("motor", "wheel", "world", angular_velocity=4.0, max_torque=2.0)],
        gravity=[0, 0, 0], duration=1.5, dt=1 / 240)
    # At t=1.5s, omega should have ramped at 2 rad/s^2 to 3.0 rad/s, angle = 0.5 * 2 * 1.5^2 = 2.25 rad
    unwrapped = 0.0
    prev = 0.0
    for i, (_, q) in enumerate(rows):
        p = 2 * math.atan2(q[0][0], q[0][3])
        if i > 0:
            d = p - prev
            d -= 2 * math.pi * round(d / (2 * math.pi))
            unwrapped += d
        prev = p
    print("motor wheel angle@1.5s", unwrapped, "analytic 2.25", flush=True)
    assert abs(unwrapped - 2.25) < 0.05, unwrapped

    # 5. Cone-twist: elliptical swing cone [0.6, 0.3] + twist [-0.4, 0.4]
    rows, _ = publish(work, "coneTwist",
        [box("limb", [0.8, 0.1, 0.1], translation=[0.4, 0.0, 0.0], mass=1.0,
             velocity=[0.0, 2.0, -1.2], angular_velocity=[4.0, 3.0, 5.0])],
        [joint("cone_twist", "limb", "world",
               frame_a={"translation": [-0.4, 0.0, 0.0]},
               swing_limits=[0.6, 0.3], twist_limits=[-0.4, 0.4])],
        gravity=[0, 0, 0], duration=0.6, dt=1 / 240)
    max_ellipse = 0.0
    max_twist = 0.0
    for _, q in rows:
        qx, qy, qz, qw = -q[0][0], -q[0][1], -q[0][2], q[0][3]
        if qw < 0:
            qx, qy, qz, qw = -qx, -qy, -qz, -qw
        tw_len = math.hypot(qx, qw)
        tx, tw = qx / tw_len, qw / tw_len
        twist = abs(2 * math.atan2(tx, tw))
        max_twist = max(max_twist, twist)
        # q_swing = q * conj(q_twist)
        sy = qy * tw - qz * tx
        sz = qz * tw + qy * tx
        sw = qx * tx + qw * tw
        sh = math.hypot(sy, sz)
        th = 2 * math.atan2(sh, max(sw, 0.0))
        if sh > 1e-6:
            ty, tz = sy * th / sh, sz * th / sh
            max_ellipse = max(max_ellipse, (ty / 0.6) ** 2 + (tz / 0.3) ** 2)
    print("cone_twist max ellipse/twist", max_ellipse, max_twist, flush=True)
    assert max_ellipse < 1.15 and max_twist < 0.45, (max_ellipse, max_twist)

    # 6. disable_collisions=False vs True + breakable generic_spring
    for dc, want_sign in ((False, -1), (True, 1)):
        rows, _ = publish(work, f"dc{int(dc)}",
            [box("left", [0.4, 0.4, 0.4], translation=[-0.35, 0, 0], velocity=[2.0, 0, 0], bounciness=0.5),
             box("right", [0.4, 0.4, 0.4], translation=[0.35, 0, 0], velocity=[-2.0, 0, 0], bounciness=0.5)],
            [joint("generic", "left", "right",
                   linear_limits={"y": [0, 0], "z": [0, 0]},
                   angular_limits={"x": [0, 0], "y": [0, 0], "z": [0, 0]},
                   disable_collisions=dc)],
            gravity=[0, 0, 0], duration=0.4, dt=1 / 240)
        end_left = rows[-1][0][0][0]
        print("disable_collisions", dc, "end_left_x", end_left, flush=True)
        assert end_left * want_sign > 0.2, (dc, end_left)

    _, events = publish(work, "breakSpring",
        [box("panel", [0.4, 0.4, 0.4], mass=1.0),
         ball(0.1, name="ball", translation=[0, 0, -0.6], velocity=[0, 0, 12.0], mass=2.0)],
        [joint("generic_spring", "panel", "world",
               linear_limits={"x": [0, 0], "y": [0, 0], "z": [-0.5, 0.5]},
               angular_limits={"x": [0, 0], "y": [0, 0], "z": [0, 0]},
               linear_spring={"z": {"stiffness": 1000.0, "damping": 5.0}},
               break_force=60.0)],
        gravity=[0, 0, 0], duration=0.4, dt=1 / 240)
    breaks = [e for e in events if e["type"] == "break"]
    print("breakable spring breaks", len(breaks), flush=True)
    assert len(breaks) == 1, breaks


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        failures = []
        for witness in (mechanisms, rope_sleep, limit_crossings, rotating_distance, impacts, pane, glue_support_and_impact, gentle_onset_stack, fast_inelastic_glue, glue_causal_chain, coplanar_hull_stack, pure_couple, glue_rigidity_and_sleep, moving_paddle, blender_joints):
            try:
                witness(work)
            except (AssertionError, subprocess.CalledProcessError) as error:
                import traceback
                traceback.print_exc()
                failures.append((witness.__name__, str(error)))
        if failures:
            raise SystemExit(f"Rigid joint witnesses failed: {failures}")
