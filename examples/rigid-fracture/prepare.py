"""Write a sim/rigid authoring envelope for a wall impact, a resting wall, a falling rock or a shard throughput take."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages/python"))
from vork import geo


def fracture_brick(scene, name, pieces, seed, strength):
    # The rigid solver places instances. Build the still geometry in a staging
    # scene so the assembled prop does not render a second time at the origin.
    staging = dict(scene, nodes=[], geometry=dict(scene["geometry"]))
    slots = ["outside", "inside"]
    sites = geo.scatter(staging, name, geometry="source", volume_count=pieces, seed=seed)
    cut = geo.fracture(staging, name, input="source", sites=sites,
                       materials=slots[:1], interior_material=slots[1])
    parts = {piece["name"]: piece for piece in cut["pieces"]}
    bodies = []
    for key, part in parts.items():
        scene["geometry"][key] = staging["geometry"][key]
        bodies.append({"name": key, "geometry": key, "materials": slots,
                       "translation": part["center"], "mass": 1800 * part["volume"],
                       "shape": {"type": "convex_hull", "vertices": part["vertices"]}})
    joints = []
    for seam in cut["adjacency"]:
        joint = {"type": "glue", "area": seam["area"], "strength": strength}
        for side in ("a", "b"):
            key = seam[side]
            joint[side] = key
            joint["frame_" + side] = {"translation": [x - y for x, y in
                                      zip(seam["centroid"], parts[key]["center"])]}
        joints.append(joint)
    return {"body": bodies, "joint": joints}


def witness(shot, pieces):
    rock = shot == "rock"
    scale = shot == "scale"
    floor = [28 if scale else 12, .2, 12]
    duration = {"rock": 1.45, "wall": .85, "rest": 10, "scale": 1.1}[shot]
    scene = {"version": 2, "render": {"resolution": [480, 320], "duration": duration, "fps": 30},
             "materials": {k: {"inputs": {"base_color": color}} for k, color in
                           (("outside", [.35, .12, .07]), ("inside", [.67, .41, .24]))},
             "nodes": [{"type": "mesh", "name": "floor", "geometry": {"std": "box", "size": floor},
                        "translation": [0, -.1, 0]},
                       {"type": "light", "shape": "rectangle", "size": 4, "energy": 720,
                        "translation": [-3, 5, 4], "target": [0, .5, 0]},
                       {"type": "camera", "translation": [2, 1.6, 3], "target": [0, .6, 0]}]}
    if rock:
        scene["nodes"][-1].update(translation=[3.4, 1.6, 3], target=[1.4, .4, 0])
    scene["geometry"] = {"source": (json.loads(Path(__file__).with_name("rock.json").read_text())
                                    if rock else {"std": "box", "size": [.6, .28, .24]})}
    options = {"name": "rock" if rock else "wall", "body": [], "joint": [], "dt": 1 / 120,
               "collider": [{"node": "floor", "shape": {"type": "box", "size": floor}}]}
    if rock:
        offsets = [(0, 3.2, 0)]
    elif scale:
        offsets = [((col - 14) * .61, .14, (row - 6) * .25)
                   for row in range(12) for col in range(28)]
    else:
        offsets = [(.605 * (col - 1), .14 + .28 * row, 0)
                   for row in range(3) for col in range(3)]

    # The throughput shot instances one six-shard geometry set across the floor.
    # Each copy still owns all its bodies, contact state and breakable joints.
    for i, offset in enumerate(offsets):
        if i == 0 or not scale:
            prototype = fracture_brick(scene, f"solid{i}", pieces, i + 7,
                                       1_000_000 if scale else 25_000)
        prefix = f"b{i}_" if scale else ""
        for shard in prototype["body"]:
            x, y, _ = shard["translation"]
            body = dict(shard, name=prefix + shard["name"],
                        translation=[a+b for a, b in zip(shard["translation"], offset)])
            if rock:
                # Centre velocity plus omega cross the offset to each shard COM.
                body.update(velocity=[1.5-4*y, 4*x, 0], angular_velocity=[0, 0, 4])
            else:
                body["asleep"] = True
            options["body"].append(body)
        for seam in prototype["joint"]:
            options["joint"].append(dict(seam, a=prefix + seam["a"], b=prefix + seam["b"]))

    if shot in ("wall", "scale"):
        scene["geometry"]["ball"] = {"std": "sphere", "radius": .15}
        options["body"].append({"name": "ball", "geometry": "ball",
                                "shape": {"type": "sphere", "radius": .15},
                                "translation": [0, .17, 1.75] if scale else [0, .63, 1.5], "velocity": [0, 0, -8], "mass": 15})
    return {"scene": scene, "options": options}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", choices=["wall", "rest", "rock", "scale"])
    parser.add_argument("--pieces", type=int, default=6)
    args = parser.parse_args()
    json.dump(witness(args.shot, args.pieces), sys.stdout, separators=(",", ":"))
