"""Exercise the same take producer, archive and render paths as the CLI."""
from copy import deepcopy
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vtake_bytes import column_bytes

VORK = os.environ["VORK_BIN"]
TRIANGLE = {
    "attributes": {"POSITION": "vertices"},
    "indices": "indices",
}


def command(*args, check=True, **kwargs):
    result = subprocess.run([VORK, *args], capture_output=True, text=True, **kwargs)
    if check:
        assert result.returncode == 0, result.stderr
    return result


def scene():
    return {
        "version": 2,
        "render": {"resolution": [32, 32], "duration": 2, "fps": 4},
        "buffers": {
            "vertices": {"type": "vec3", "data": [[-.7, -.7, 0], [.7, -.7, 0], [0, .7, 0]]},
            "indices": {"type": "u32", "data": [0, 1, 2]},
        },
        "geometry": {"patch": deepcopy(TRIANGLE)},
        "materials": {"glow": {"double_sided": True, "inputs": {
            "base_weight": 0, "specular_weight": 0, "emission_luminance": 1, "emission_color": [1, .2, .1],
        }}},
        "nodes": [{"type": "camera", "translation": [0, 0, 3]}],
    }


def cloth():
    doc = scene()
    doc["buffers"]["cloth_p"] = deepcopy(doc["buffers"]["vertices"])
    doc["buffers"]["cloth_v"] = {"type": "vec3", "data": [[0.0, 0.0, 0.0]] * 3}
    doc["buffers"]["cloth_mass"] = {"type": "f32", "data": [0.0, 1.0, 1.0]}
    doc["geometry"]["cloth_mesh"] = {
        "attributes": {"POSITION": "cloth_p"},
        "indices": "indices",
    }
    doc["nodes"].append({"type": "mesh", "name": "cloth", "geometry": "cloth_mesh", "materials": ["glow"]})
    doc["programs"] = {
        "step": {
            "schedule": "simulation",
            "dispatch": 3,
            "source": """
struct Inputs {};
void compute(ComputeContext c, Inputs inputs) {
    uint i = c.id.x;
    if (i >= p_count) return;
    float3 v = velocity_load(i);
    if (c.frame > 0) p_store(i, p_load(i) + v * c.dt);
}
""",
        },
        "release": {
            "schedule": "simulation",
            "dispatch": 1,
            "source": """
struct Inputs {};
void compute(ComputeContext c, Inputs inputs) {
    if (c.frame == 3) {
        mass_store(0, 3e38);
        // Apply a force impulse after releasing the pin, using its restored inverse mass.
        velocity_store(0, float3((mass_load(0) * 32.0) * c.dt, 0., 0.));
    }
}
""",
        },
    }
    doc["materials"]["step"] = {
        "program": "step",
        "inputs": {"p": {"buffer": "cloth_p"}, "velocity": {"buffer": "cloth_v"}},
    }
    doc["materials"]["release"] = {
        "program": "release",
        "inputs": {"mass": {"buffer": "cloth_mass"}, "velocity": {"buffer": "cloth_v"}},
    }
    doc["simulation"] = {
        "t0": 0,
        "dt": "1/8",
        "seed": 1,
        "state": ["cloth_p", "cloth_v", "cloth_mass"],
        "init": ["step"],
        "steps": ["step", "release"],
    }
    return doc


def rigid():
    doc = scene()
    doc["render"].update(duration=8, fps=1)
    doc["programs"] = {"kick": {"source": """
import sim;
public struct Inputs {};
public float3 force(Point p, Inputs i) {
    return p.time >= 4.0 ? float3(3e38, 0., 0.) : float3(0.);
}
"""}}
    request = {"scene": doc, "options": {
        "name": "rig", "dt": 2, "gravity": [0, 0, 0], "sleep": False,
        "body": [{"geometry": "patch", "materials": ["glow"], "shape": {"type": "sphere", "radius": .25}}],
        "force": {"program": "kick"},
    }}
    return json.loads(command("sim", "rigid", "-", input=json.dumps(request)).stdout)["scene"]


def write_scene(path, doc):
    path.write_text(json.dumps(doc))


def read_archive(path):
    data = path.read_bytes()
    index_offset, = struct.unpack_from("<Q", data, len(data) - 16)
    return data, json.loads(data[index_offset:-16])


def refused_publish(work, doc, kind, tick, time, last):
    source, dest = work / f"{kind}.json", work / f"{kind}.vtake"
    write_scene(source, doc)
    result = command("take", "publish", "--ticks", source, "--output", dest, check=False)
    assert result.returncode and not dest.exists(), result
    print(result.stderr)
    expected = ["take publish: tick 0/", "take publish: tick 1/", "ETA",
                f"tick {tick}, t={time}s", f"saved playable prefix through t={float(last):g}s"]
    # A rigid refusal names the body by its pieces node and instance ID.
    expected += ["element 0", "non-finite"] if kind == "cloth" else ["(instance ID 0)", "velocity is nonfinite"]
    assert all(part in result.stderr for part in expected), result.stderr
    prefix, = work.glob(f"{kind}.partial-*.vtake")
    data, index = read_archive(prefix)
    name, = index["outputs"]
    samples = index["outputs"][name]
    owner = f'output "{name}"' if kind == "cloth" else f'node "{name}"'
    assert owner in result.stderr, result.stderr
    assert Fraction(*samples[-1]["time"]) == last, samples[-1]
    for sample in samples:
        for column in sample["columns"]:
            info = column["array"]
            if info["scalar"] == "F32":
                values = struct.iter_unpack("<f", column_bytes(data, column, info["components"]))
                assert all(math.isfinite(value) for value, in values)
    return prefix, name, index


def play_scene(doc, prefix, output, generation, path):
    doc.pop("programs")
    doc.pop("simulation")
    doc["materials"] = {"glow": doc["materials"]["glow"]}
    node = next(node for node in doc["nodes"] if node.get("name") == output)
    target = node["instances"] if "instances" in node else doc["geometry"][node["geometry"]]
    target.update(take=prefix.name, output=output, generation=generation)
    write_scene(path, doc)
    return target


def render(source, picture, *args, check=True):
    return command("render", source, "--profile", "std/previs", "--set", "samples=1",
                   "--set", "denoise=false", "--out", picture, *args, check=check)


def publication_and_playback(work):
    for kind, doc, tick, time, last in [
        ("cloth", cloth(), 5, 0.625, Fraction(1, 2)),
        ("rigid", rigid(), 3, 6, Fraction(4)),
    ]:
        prefix, output, index = refused_publish(work, doc, kind, tick, time, last)
        source, picture = work / f"play-{kind}.json", work / f"{kind}.png"
        target = play_scene(doc, prefix, output, index["generation"], source)
        render(source, picture, "--at", str(float(last)))
        assert picture.is_file()
        if kind == "cloth":
            # Simulate an archive accepted by an older build. Use a different
            # destination node name to distinguish it from the archive output.
            data, _ = read_archive(prefix)
            position = next(c for c in index["outputs"][output][-1]["columns"] if c["array"]["semantic"] == "POSITION")
            bad = bytearray(data)
            struct.pack_into("<f", bad, position["offset"], math.nan)
            target["take"] = "legacy.vtake"
            (work / target["take"]).write_bytes(bad)
            doc["nodes"][-1]["name"] = "playback cloth"
            write_scene(source, doc)
            failed = render(source, work / "frames", "--frame-start", "1", "--frame-end", "5", check=False)
            print(failed.stderr)
            assert failed.returncode, failed
            for part in ["frame 2 at t=0.5s", 'node "playback cloth"', 'attribute "POSITION"',
                         "non-finite values at t=0.5s", "Republish after fixing", 'output "cloth"']:
                assert part in failed.stderr, failed.stderr
            assert "reinstall the scene" not in failed.stderr, failed.stderr


def sparse_padding(work):
    doc = scene()
    doc["render"]["duration"] = 0.5
    doc["buffers"].update({
        "keys": {"type": "u32", "dims": [2, 1, 1]},
        "tiles": {"type": "u32", "dims": [1, 1, 1]},
        "density": {"type": "f32", "dims": [1024, 1, 1], "data": [1] * 1024},
    })
    doc["geometry"]["gas"] = {
        "topology": "volume",
        "tile_grid": {"dimensions": [9, 8, 8], "keys": "keys", "count": "tiles"},
        "attributes": {"density": "density"},
    }
    doc["nodes"].append({"type": "mesh", "name": "gas", "geometry": "gas", "materials": ["gas"]})
    doc["programs"] = {
        "gas": {"source": """
import std.grid;
struct Inputs { FloatGrid density; };
MediumCoefficients medium(MediumContext c, Inputs i) {
    float density = sample_grid(i.density, c.position);
    MediumCoefficients m = {};
    m.absorption = density;
    m.emission = density * float3(1., .3, .1);
    return m;
}
"""},
        "directory": {"schedule": "simulation", "dispatch": 1, "source": """
struct Inputs {};
void compute(ComputeContext c, Inputs inputs) {
    keys_store(0, 0u);
    keys_store(1, 1u);
    tiles_store(0, 2u);
}
"""},
        "inject": {"schedule": "simulation", "dispatch": 1, "source": """
struct Inputs { uint slot; };
void compute(ComputeContext c, Inputs inputs) {
    density_store(512 + inputs.slot, asfloat(0x7fc00000u));
}
"""},
    }
    doc["materials"]["gas"] = {"program": "gas", "inputs": {"density": {"grid": "density"}}}
    doc["materials"]["directory"] = {"program": "directory", "inputs": {
        "keys": {"buffer": "keys"}, "tiles": {"buffer": "tiles"},
    }}
    inputs = {"density": {"buffer": "density"}, "slot": 1}
    doc["materials"]["inject"] = {"program": "inject", "inputs": inputs}
    doc["simulation"] = {
        "t0": 0, "dt": "1/8", "seed": 0, "state": ["keys", "tiles", "density"],
        "init": ["directory"], "steps": ["inject"],
        "repeats": [{"start": 0, "end": 1, "iterations": 1,
                     "grow": {"count": "tiles", "buffers": ["keys", "density"]}}],
    }
    source = work / "sparse.json"
    write_scene(source, doc)
    picture = work / "sparse-padding.png"
    command("render", source, "--profile", "std/path", "--set", "samples=4",
            "--set", "denoise=false", "--set", "seed=17", "--at", "0.125", "--out", picture)
    assert picture.is_file()
    command("take", "publish", source, "--output", work / "sparse-padding.vtake")

    # x=0 is live in this edge tile, immediately beside the unused x=1 slot.
    inputs["slot"] = 0
    write_scene(source, doc)
    bad = command("take", "publish", source, "--output", work / "sparse-live.vtake", check=False)
    print(bad.stderr)
    assert bad.returncode and "tick 1, t=0.125s" in bad.stderr, bad.stderr
    assert 'attribute "density": non-finite value at tile 1, voxel 0, component 0' in bad.stderr


if __name__ == "__main__":
    keep = os.environ.get("VORK_TAKE_TEST_OUT")
    if keep:
        publication_and_playback(Path(keep))
        sparse_padding(Path(keep))
    else:
        with tempfile.TemporaryDirectory() as directory:
            publication_and_playback(Path(directory))
            sparse_padding(Path(directory))
