"""Build particle proof scenes using the installed CLI."""
import argparse
import json
from pathlib import Path
import subprocess


def build(scene, builder, **options):
    request = json.dumps({"scene": scene, "options": options})
    reply = subprocess.run(["vork", "sim", builder, "-", "--inline"], input=request,
                           text=True, stdout=subprocess.PIPE, check=True)
    return json.loads(reply.stdout)["scene"]


def prepare(mode, campfire, primitive="point"):
    scene = {"version": 2, "nodes": [
        {"type": "camera", "name": "camera", "translation": [0, 1.5, 4], "target": [0, .6, 0]},
    ], "render": {"camera": "camera", "fps": 24, "duration": 2, "resolution": [480, 270],
                  "motion_blur": {"shutter": .75}}}
    if mode == "million":
        options = {}
        if primitive == "mesh":
            scene["geometry"] = {"bead": {"std": "sphere", "radius": 1, "segments": 8, "rings": 4}}
            options = {"geometry": "bead"}
        scene["programs"] = {"box_source": {"source": Path(__file__).with_name("box-source.slang").read_text()}}
        return build(scene, "particles", name="cloud", dt="1/24", rate=1000000, lifetime=1,
                     source={"program": "box_source"},
                     gravity=[0, 0, 0], velocity=[0, .12, 0], **options)
    if mode == "sparks":
        scene["nodes"].append({"type": "mesh", "name": "floor", "pass_index": 10,
                               "geometry": {"std": "box", "size": [6, .1, 4]}, "translation": [0, -.05, 0]})
        scene["programs"] = {"sphere_source": {"source": Path(__file__).with_name("sphere-source.slang").read_text()}}
        return build(scene, "particles", name="sparks", dt="1/120", rate=160, lifetime=1.5,
                     source={"program": "sphere_source"},
                     velocity=[1.4, .2, 0],
                     collider={"object": 10, "response": "bounce", "restitution": .7})
    scene = json.loads(campfire.read_text())
    scene["nodes"] = [n for n in scene["nodes"] if n.get("name") != "embers"]
    for label in ("force", "source"):
        scene["programs"]["plume_" + label] = {
            "source": Path(__file__).with_name("plume-" + label + ".slang").read_text()}
    fields = {alias: {"buffer": "fire_" + key} for alias, key in
              [("domain", "domain"), ("shape", "shape"), ("pages", "page")]}
    return build(scene, "particles", name="embers", rate=1200, lifetime=1.4,
                 velocity=[0, .12, 0], gravity=[0, -.12, 0], drag=.2,
                 source={"program": "plume_source", "inputs": {**fields, "flame": {"buffer": "fire_flame"}}},
                 force={"program": "plume_force", "inputs": {**fields, "flow": {"buffer": "fire_velocity_centred"}}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["sparks", "million", "embers"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--campfire", type=Path, help="Expanded sparse campfire; write the output beside it")
    parser.add_argument("--primitive", choices=["point", "mesh"], default="point",
                        help="Primitive to measure in the million-particle scene")
    args = parser.parse_args()
    if args.mode != "million" and args.primitive != "point":
        parser.error("--primitive applies to the million-particle scene")
    if args.mode == "embers" and not args.campfire:
        parser.error("embers requires --campfire")
    args.output.write_text(json.dumps(prepare(args.mode, args.campfire, args.primitive)) + "\n")
