"""Verify multi-sweep shutter turn endpoint consistency and winding preservation.

Covers both direct advance_pose multi-sweep kernels (perpendicular > pi sweeps,
fixed-axis > pi / crossing-pi / exact-2pi winding, and 3-sweep non-collinear
spins) and end-to-end sim/rigid live and take playback endpoint continuity.
"""
import copy
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

VORK = os.environ["VORK_BIN"]


def q_mul(a, b):
    return [
        a[3] * b[0] + b[3] * a[0] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] + b[3] * a[1] + a[2] * b[0] - a[0] * b[2],
        a[3] * b[2] + b[3] * a[2] + a[0] * b[1] - a[1] * b[0],
        a[3] * b[3] - (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]),
    ]


def pose_turn(q, turn, weight=1.0):
    angle = math.sqrt(sum(c * c for c in turn))
    half = 0.5 * weight * angle
    scale = math.sin(half) / angle if half > 1e-5 else 0.5 * weight
    axis = [c * scale for c in turn]
    cosine = math.cos(half)
    r = q_mul(axis + [cosine], q)
    length = math.sqrt(sum(x * x for x in r))
    return [x / length for x in r]


def q_angle_rad(a, b):
    d1 = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    d2 = math.sqrt(sum((x + y) ** 2 for x, y in zip(a, b)))
    return 4.0 * math.asin(min(1.0, min(d1, d2) / 2.0))


def check_advance_pose_stage(work, recipe):
    # Five dynamic bodies tested in parallel across three sweeps in one tick:
    # 0: two 150-deg sweeps about perpendicular axes X then Y (sum len 3.70 > pi, #6187)
    # 1: two 150-deg sweeps about fixed axis Z (300 deg > pi; preserves winding)
    # 2: three 90-deg sweeps about fixed axis Z (270 deg; crosses pi at sweep 2)
    # 3: two 180-deg sweeps about unit axis (1, 2, -2)/3 (exact 2*pi; preserves winding)
    # 4: three 150-deg sweeps about X, Y, Z from a non-identity initial quaternion
    a150 = math.radians(150.0)
    a90 = math.radians(90.0)
    a180 = math.radians(180.0)
    u3 = [1.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0]
    q_nonid = [0.3, -0.5, 0.7, math.sqrt(1.0 - 0.09 - 0.25 - 0.49)]

    q0s = [
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        q_nonid,
    ]
    sweeps = [
        # (w1, w2, w3) with dt = 1.0 per sweep
        ([a150, 0.0, 0.0], [0.0, a150, 0.0], [0.0, 0.0, 0.0]),
        ([0.0, 0.0, a150], [0.0, 0.0, a150], [0.0, 0.0, 0.0]),
        ([0.0, 0.0, a90], [0.0, 0.0, a90], [0.0, 0.0, a90]),
        ([c * a180 for c in u3], [c * a180 for c in u3], [0.0, 0.0, 0.0]),
        ([a150, 0.0, 0.0], [0.0, a150, 0.0], [0.0, 0.0, a150]),
    ]
    count = len(q0s)

    bindings = dict(recipe["materials"]["advance_pose"]["inputs"])
    buffers = {}
    for value in bindings.values():
        if not isinstance(value, dict) or "buffer" not in value:
            continue
        name = value["buffer"]
        vtype = recipe["buffers"][name]["type"]
        zero = [0] * int(vtype[-1]) if "vec" in vtype else 0
        buffers[name] = {"type": vtype, "data": [zero] * max(count, 1)}

    buffers["inverse_mass"]["data"] = [1.0] * count
    buffers["rotation"]["data"] = [list(q) for q in q0s]
    buffers["inertia_x"]["data"] = [[1.0, 0.0, 0.0]] * count
    buffers["inertia_y"]["data"] = [[0.0, 1.0, 0.0]] * count
    buffers["inertia_z"]["data"] = [[0.0, 0.0, 1.0]] * count
    buffers["local_inverse_x"]["data"] = [[1.0, 0.0, 0.0]] * count
    buffers["local_inverse_y"]["data"] = [[0.0, 1.0, 0.0]] * count
    buffers["local_inverse_z"]["data"] = [[0.0, 0.0, 1.0]] * count
    buffers["advance"]["data"] = [1.0]
    buffers["remaining"]["data"] = [0.0]
    buffers["remaining_word"]["data"] = [0]
    buffers["local_step"]["data"] = [1.0] * count
    buffers["w_sweep1"] = {"type": "vec3", "data": [s[0] for s in sweeps]}
    buffers["w_sweep2"] = {"type": "vec3", "data": [s[1] for s in sweeps]}
    buffers["w_sweep3"] = {"type": "vec3", "data": [s[2] for s in sweeps]}
    # Pack rotation (rows 0..count) as (x,y,z) + (w,0,0) and turn (rows 2*count..3*count)
    probe_rows = 3 * count
    buffers["probe_out"] = {"type": "vec3", "data": [[0.0, 0.0, 0.0]] * probe_rows}

    set_w_source = """
struct Inputs { uint reset_turn; };
void compute(ComputeContext c, Inputs i) {
    uint b = c.id.x;
    angular_velocity_store(b, w_src_load(b));
    if (i.reset_turn != 0u) turn_store(b, float3(0.));
}"""
    programs = {
        "init_turn": {
            "schedule": "simulation",
            "dispatch": count,
            "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) { turn_store(c.id.x, float3(0.)); }",
        },
        "set_w1": {"schedule": "simulation", "dispatch": count, "source": set_w_source},
        "set_w2": {"schedule": "simulation", "dispatch": count, "source": set_w_source},
        "set_w3": {"schedule": "simulation", "dispatch": count, "source": set_w_source},
        "advance_pose": {
            "schedule": "simulation",
            "dispatch": count,
            "stop_output": recipe["programs"]["advance_pose"]["stop_output"],
            "source": recipe["programs"]["advance_pose"]["source"],
        },
        "probe": {
            "schedule": "frame",
            "dispatch": count,
            "source": f"""
struct Inputs {{}};
void compute(ComputeContext c, Inputs i) {{
    uint b = c.id.x;
    float4 q = rotation_load(b);
    probe_out_store(b, q.xyz);
    probe_out_store({count}u + b, float3(q.w, 0., 0.));
    probe_out_store({2 * count}u + b, turn_load(b));
}}""",
        },
    }
    materials = {
        "init_turn": {"program": "init_turn", "inputs": {"turn": {"buffer": "turn"}}},
        "advance_pose": {"program": "advance_pose", "inputs": bindings},
        "set_w1": {
            "program": "set_w1",
            "inputs": {
                "reset_turn": 1,
                "angular_velocity": {"buffer": "angular_velocity"},
                "turn": {"buffer": "turn"},
                "w_src": {"buffer": "w_sweep1"},
            },
        },
        "set_w2": {
            "program": "set_w2",
            "inputs": {
                "reset_turn": 0,
                "angular_velocity": {"buffer": "angular_velocity"},
                "turn": {"buffer": "turn"},
                "w_src": {"buffer": "w_sweep2"},
            },
        },
        "set_w3": {
            "program": "set_w3",
            "inputs": {
                "reset_turn": 0,
                "angular_velocity": {"buffer": "angular_velocity"},
                "turn": {"buffer": "turn"},
                "w_src": {"buffer": "w_sweep3"},
            },
        },
        "probe": {
            "program": "probe",
            "inputs": {
                "rotation": {"buffer": "rotation"},
                "turn": {"buffer": "turn"},
                "probe_out": {"buffer": "probe_out"},
            },
        },
    }
    scene = {
        "version": 2,
        "render": {"resolution": [16, 16], "duration": 2.0, "fps": 1},
        "nodes": [
            {"type": "camera", "name": "camera", "translation": [0, 1, 2]},
            {"type": "mesh", "name": "probe", "geometry": "probe"},
        ],
        "geometry": {
            "probe": {
                "topology": "points",
                "attributes": {"POSITION": "probe_out"},
                "widths": {"type": "f32", "data": [0.001] * probe_rows},
            }
        },
        "buffers": buffers,
        "programs": programs,
        "materials": materials,
        "simulation": {
            "t0": 0,
            "dt": 1.0,
            "seed": 0,
            "state": sorted(set(buffers) - {"probe_out"}),
            "init": ["init_turn"],
            "steps": ["set_w1", "advance_pose", "set_w2", "advance_pose", "set_w3", "advance_pose"],
        },
    }
    src = work / "advance_pose_stage.json"
    take = work / "advance_pose_stage.vtake"
    src.write_text(json.dumps(scene))
    subprocess.run([VORK, "take", "publish", str(src), "--output", str(take)], check=True, cwd=work)

    blob = take.read_bytes()
    idx_off, = struct.unpack_from("<Q", blob, len(blob) - 16)
    sample = json.loads(blob[idx_off:-16])["outputs"]["probe"][1]
    col = next(c for c in sample["columns"] if c["array"]["semantic"] == "POSITION")
    rows = [
        list(struct.unpack_from("<3f", blob, col["offset"] + 12 * r))
        for r in range(probe_rows)
    ]

    expected_fixed_turns = {
        1: [0.0, 0.0, 2.0 * a150],
        2: [0.0, 0.0, 3.0 * a90],
        3: [c * 2.0 * a180 for c in u3],
    }
    for b in range(count):
        q_end = rows[b] + [rows[count + b][0]]
        turn = rows[2 * count + b]
        q_interp = pose_turn(q0s[b], turn, 1.0)
        end_err = q_angle_rad(q_interp, q_end)
        print(f"stage body {b}: q_end={[round(x, 4) for x in q_end]} turn={[round(x, 4) for x in turn]} end_err={end_err:.2e} rad", flush=True)
        assert end_err < 5e-4, f"body {b}: endpoint mismatch {end_err} rad (turn={turn}, q_end={q_end})"
        if b in expected_fixed_turns:
            want = expected_fixed_turns[b]
            wind_err = math.sqrt(sum((x - y) ** 2 for x, y in zip(turn, want)))
            assert wind_err < 1e-3, f"body {b}: fixed-axis winding lost ({turn} vs {want}, err={wind_err})"


def read_exr(path):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path),
        "-pix_fmt", "gbrpf32le", "-f", "rawvideo", "-",
    ])
    return struct.unpack(f"<{len(raw) // 4}f", raw)


def mean_abs_diff(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def render_endpoint_pair(doc, work, prefix):
    d_end = copy.deepcopy(doc)
    d_end["render"]["motion_blur"] = {"shutter": 0, "position": "center"}
    d_end["render"]["background"] = [0, 0, 0]
    d_pre = copy.deepcopy(doc)
    d_pre["render"]["motion_blur"] = {"shutter": 0.001, "position": "center"}
    d_pre["render"]["background"] = [0, 0, 0]
    out_end = work / f"{prefix}-end-%06d.exr"
    out_pre = work / f"{prefix}-pre-%06d.exr"
    requests = [
        {"id": 1, "op": "open", "document": d_end, "base": str(work)},
        {"id": 2, "op": "render", "at": 0.25, "out": [str(out_end)], "profile": "std/path", "set": {"samples": 1, "denoise": False}},
        {"id": 3, "op": "open", "document": d_pre, "base": str(work)},
        {"id": 4, "op": "render", "at": 0.2495, "out": [str(out_pre)], "profile": "std/path", "set": {"samples": 1, "denoise": False}},
        {"id": 5, "op": "close"},
    ]
    replies = subprocess.check_output(
        [VORK, "session"],
        input="\n".join(json.dumps(r) for r in requests) + "\n",
        text=True,
    )
    for line in replies.splitlines():
        reply = json.loads(line)
        assert reply["ok"], reply
    return (
        read_exr(next(work.glob(f"{prefix}-pre-*.exr"))),
        read_exr(next(work.glob(f"{prefix}-end-*.exr"))),
    )


def check_live_and_take_playback(work):
    dt = 0.25
    geometry = {
        "bar": {"std": "box", "size": [0.2, 0.2, 1.2]},
        "bumper": {"std": "box", "size": [0.2, 0.2, 0.2]},
    }
    materials = {
        "white": {"inputs": {"base_weight": 0, "specular_weight": 0, "emission_color": [1, 1, 1], "emission_luminance": 1}},
        "black": {"inputs": {"base_weight": 0, "specular_weight": 0}},
    }
    nodes = [
        {"type": "camera", "name": "camera", "translation": [0.5, 0.4, 3.0]},
        {"type": "mesh", "name": "bumper", "geometry": "bumper", "materials": ["black"], "translation": [0.5, 0.0, 0.35]},
    ]
    scene = {
        "version": 2,
        "render": {"resolution": [64, 64], "fps": 4, "duration": 0.25},
        "nodes": nodes,
        "geometry": geometry,
        "materials": materials,
    }
    options = {
        "name": "rig",
        "dt": dt,
        "gravity": [0, 0, 0],
        "body": [{
            "name": "spinner",
            "geometry": "bar",
            "materials": ["white"],
            "shape": {"type": "box", "size": [0.2, 0.2, 1.2]},
            "mass": 1.0,
            "bounciness": 1.0,
            "friction": 0.5,
            "translation": [0.0, 0.0, 0.0],
            "velocity": [2.8, 0.0, 0.0],
            "angular_velocity": [22.0, 0.0, 0.0],
        }],
        "collider": [{
            "node": "bumper",
            "shape": {"type": "box", "size": [0.2, 0.2, 0.2]},
            "bounciness": 1.0,
            "friction": 0.5,
        }],
    }
    live = json.loads(subprocess.check_output(
        [VORK, "sim", "rigid", "-"],
        cwd=work,
        input=json.dumps({"scene": scene, "options": options}).encode(),
    ))["scene"]
    live["render"].update(duration=0.25, fps=4)
    src = work / "live.json"
    take = work / "rig.vtake"
    src.write_text(json.dumps(live))
    pub = json.loads(subprocess.check_output(
        [VORK, "take", "publish", str(src), "--output", str(take)],
        cwd=work,
    ))

    # Verify archive certification and endpoint consistency of turn vs ROTATION.
    blob = take.read_bytes()
    idx_off, = struct.unpack_from("<Q", blob, len(blob) - 16)
    idx = json.loads(blob[idx_off:-16])
    samples = idx["outputs"]["rig_pieces_0"]
    assert samples[1]["topology"] == {"Instances": {"certified": True}}, samples[1]["topology"]
    c0 = {c["array"]["semantic"]: c for c in samples[0]["columns"]}
    c1 = {c["array"]["semantic"]: c for c in samples[1]["columns"]}
    q0 = list(struct.unpack_from("<4f", blob, c0["ROTATION"]["offset"]))
    q1 = list(struct.unpack_from("<4f", blob, c1["ROTATION"]["offset"]))
    t1 = list(struct.unpack_from("<3f", blob, c1["turn"]["offset"]))
    end_err_deg = math.degrees(q_angle_rad(pose_turn(q0, t1, 1.0), q1))
    print(f"rigid take tick 1: turn={[round(x, 3) for x in t1]} |turn|={math.sqrt(sum(c*c for c in t1)):.3f} end_err={end_err_deg:.4f} deg", flush=True)
    assert end_err_deg < 0.05, f"take endpoint rotation jump: {end_err_deg} deg"

    # Build take playback scene and compare rendered endpoints for live vs take.
    played = copy.deepcopy(live)
    del played["simulation"], played["programs"]
    played["materials"] = materials
    for node in played["nodes"]:
        if node.get("name", "").startswith("rig_pieces_"):
            node["instances"].update(take=take.name, generation=pub["generation"], output=node["name"])

    live_pre, live_end = render_endpoint_pair(live, work, "live")
    take_pre, take_end = render_endpoint_pair(played, work, "take")
    live_jump = mean_abs_diff(live_pre, live_end)
    take_jump = mean_abs_diff(take_pre, take_end)
    live_take_pre = mean_abs_diff(live_pre, take_pre)
    live_take_end = mean_abs_diff(live_end, take_end)
    lit = sum(live_end) / len(live_end)
    print(
        f"playback: lit={lit:.4f} live_jump={live_jump:.4f} take_jump={take_jump:.4f} "
        f"live_vs_take_pre={live_take_pre:.4f} live_vs_take_end={live_take_end:.4f}",
        flush=True,
    )
    assert lit > 0.02, f"spinner not visible in frame: lit={lit}"
    assert live_jump < 0.005, f"live shutter jumped at tick endpoint: mad={live_jump}"
    assert take_jump < 0.005, f"take shutter jumped at tick endpoint: mad={take_jump}"
    assert live_take_pre < 1e-4, f"live vs take pre-endpoint mismatch: mad={live_take_pre}"
    assert live_take_end < 1e-4, f"live vs take endpoint mismatch: mad={live_take_end}"


if __name__ == "__main__":
    recipe = json.loads(Path(sys.argv[1]).read_text())
    with tempfile.TemporaryDirectory(prefix="rigid-shutter-turn-") as work:
        check_advance_pose_stage(Path(work), recipe)
        check_live_and_take_playback(Path(work))
