"""Verify take column ownership through the publish command."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def scene(deform, write_positions=False):
    doc = {
        "version": 2,
        "render": {"resolution": [64, 48], "duration": 1, "fps": 2},
        "nodes": [
            {"name": "patch", "type": "mesh", "geometry": "triangle", "materials": ["surface"]},
            {"name": "camera", "type": "camera", "translation": [0, 0, 4]},
        ],
        "geometry": {"triangle": {"attributes": {"POSITION": "p", "COLOR_0": "colour"}}},
        "buffers": {
            "p": {"type": "vec3", "data": [[-1, -1, 0], [1, -1, 0], [0, 1, 0]]},
            "colour": {"type": "vec4", "data": [[0, 0, 0, 1]] * 3},
        },
        "programs": {"paint": {
            "schedule": "frame", "dispatch": 3,
            "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) {"
                      "colour_store(c.id.x, float4(c.time, 0.5, 0.25, 1));}",
        }},
        "materials": {
            "paint": {"program": "paint", "inputs": {"colour": {"buffer": "colour"}}},
            "surface": {"inputs": {"base_color": {"attribute": "COLOR_0"}}},
        },
    }
    attributes = doc["geometry"]["triangle"]["attributes"]
    if deform == "skin":
        doc["nodes"][0]["skin"] = {"joints": ["joint"], "inverse_bind_matrices": "bind"}
        doc["nodes"].append({"name": "joint", "type": "node"})
        attributes.update(JOINTS_0="joints", WEIGHTS_0="weights")
        doc["buffers"].update(
            joints={"type": "uvec4", "data": [[0, 0, 0, 0]] * 3},
            weights={"type": "vec4", "data": [[1, 0, 0, 0]] * 3},
            bind={"type": "mat4", "data": [[1, 0, 0, 0, 0, 1, 0, 0,
                                            0, 0, 1, 0, 0, 0, 0, 1]]},
        )
        doc["animation"] = [{"tracks": [
            {"path": ["nodes", "joint", "translation"], "keys": [[0, [0, 0, 0]], [1, [1, 0, 0]]]},
        ]}]
    if deform == "morph":
        doc["geometry"]["triangle"]["morphs"] = {"lift": {"POSITION": "lift"}}
        doc["buffers"]["lift"] = {"type": "vec3", "data": [[0, 1, 0]] * 3}
        doc["animation"] = [{"tracks": [
            {"path": ["nodes", "patch", "morph_weights", "lift"], "keys": [[0, 0], [1, 1]]},
        ]}]
    if write_positions:
        doc["programs"]["move"] = {
            "schedule": "simulation", "dispatch": 3,
            "source": "struct Inputs {}; void compute(ComputeContext c, Inputs i) {"
                      "p_store(c.id.x, geometry_POSITION_load(c.id.x));}",
        }
        doc["materials"]["move"] = {"program": "move", "inputs": {"p": {"buffer": "p"}}}
        doc["simulation"] = {"dt": "1/4", "t0": 0, "seed": 0,
                             "state": ["p"], "init": ["move"], "steps": ["move"]}
    return doc


def columns(path, semantic, width):
    data = path.read_bytes()
    index_offset, = struct.unpack_from("<Q", data, len(data) - 16)
    index = json.loads(data[index_offset:-16])
    return [(tuple(sample["time"]), struct.unpack_from("<" + "f" * width, data, column["offset"]))
            for sample in index["outputs"]["patch"]
            for column in sample["columns"] if column["array"]["semantic"] == semantic]


def verify(directory):
    binary = os.environ["VORK_BIN"]
    for case, deform, writes, missing in [
        ("skin-colour", "skin", False, "POSITION"),
        ("morph-colour", "morph", False, "POSITION"),
        ("colour-only", None, False, None),
        ("morph-position", "morph", True, None),
        ("morph-frame", "morph", True, "NORMAL, TANGENT"),
    ]:
        source = directory / f"{case}.json"
        take = directory / f"{case}.vtake"
        doc = scene(deform, writes)
        if case == "morph-frame":
            doc["geometry"]["triangle"]["attributes"].update(NORMAL="n", TANGENT="t")
            doc["buffers"].update(n={"type": "vec3", "data": [[0, 0, 1]] * 3},
                                  t={"type": "vec4", "data": [[1, 0, 0, 1]] * 3},
                                  dn={"type": "vec3", "data": [[1, 0, 0]] * 3})
            doc["geometry"]["triangle"]["morphs"]["lift"]["NORMAL"] = "dn"
        source.write_text(json.dumps(doc))
        publish = subprocess.run([binary, "take", "publish", source, "--output", take],
                                 capture_output=True, text=True)
        if missing:
            assert publish.returncode, case
            diagnostic = f"take output patch cannot capture {missing} from native deformation"
            assert diagnostic in publish.stderr, publish.stderr
            assert not list(directory.glob(f"{case}*.vtake")), case
            print(f"{case} refused before publication", flush=True)
            continue
        assert publish.returncode == 0, publish.stderr
        # Simulated takes keep every solver tick, including the end of the
        # duration. The paint program still runs only at nominal frame times.
        times = [(0, 1), (1, 2)]
        frame_times = [0, 0.5]
        if writes:
            times = [(0, 1), (1, 4), (1, 2), (3, 4), (1, 1)]
            frame_times = [0, 0, 0.5, 0.5, 0.5]
        expected_colors = [(time, (frame, 0.5, 0.25, 1))
                           for time, frame in zip(times, frame_times)]
        colors = columns(take, "COLOR_0", 4)
        assert colors == expected_colors, (case, colors)
        position_samples = columns(take, "POSITION", 3)
        assert [time for time, _ in position_samples] == times, (case, position_samples)
        positions = [value for _, value in position_samples]
        if writes:
            # Each fixed advance reads the morph at its left endpoint.
            assert positions == [(-1, y, 0) for y in [-1, -1, -0.75, -0.5, -0.25]], positions
        else:
            assert positions == [(-1, -1, 0)] * 2, positions
        print(f"{case} published positions {positions}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        verify(args.out)
    else:
        with tempfile.TemporaryDirectory() as directory:
            verify(Path(directory))
