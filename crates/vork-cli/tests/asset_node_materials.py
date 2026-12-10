"""Render shared mesh instances and compare them with explicitly assigned glTF materials."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "packages/python"))
from png_pixels import count_channel_margin, count_dominant_channel, read_png, rgb_channel_rms, write_rgb_png
from vork import Session


def check_rebind_with_matching_node_name(root):
    scene = {
        "version": 2, "render": {"resolution": [16, 16]},
        "materials": {"Blue": {"inputs": {"base_color": [0.05, 0.08, 0.8]}},
                      "Ochre": {"inputs": {"base_color": [0.8, 0.4, 0.05]}}},
        "nodes": [{"type": "camera", "translation": [0, 0, 3]},
                  {"type": "asset", "file": "shared.gltf",
                   "nodes": {"Cap": {"materials": {"Paint": "Blue"}}}},
                  {"type": "light", "name": "Blue", "shape": "point", "translation": [0, 0, 2]}],
    }
    with Session() as worker:
        worker.open(scene, base=str(root))
        worker.render(str(root / "matched-name.png"), profile="std/path", set={"samples": 1, "denoise": False})
        scene["nodes"][1]["nodes"]["Cap"]["materials"]["Paint"] = "Ochre"
        opened = worker.open(scene, base=str(root))
        assert opened["reuse"] == "updated", opened


def write_shared_asset(root):
    points = [-0.45, -0.45, 0, 0.45, -0.45, 0, 0, 0.45, 0]
    (root / "tri.bin").write_bytes(struct.pack("<9f", *points))
    mesh = {"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}
    source = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"name": "Body", "mesh": 0, "translation": [-0.5, 0, 0]},
                  {"name": "Cap", "mesh": 0, "translation": [0.5, 0, 0]}],
        "meshes": [mesh], "materials": [{"name": "Paint"}],
        "buffers": [{"uri": "tri.bin", "byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                       "min": [-0.45, -0.45, 0], "max": [0.45, 0.45, 0]}],
    }
    (root / "shared.gltf").write_text(json.dumps(source))
    return points, source


def main(root):
    points, source = write_shared_asset(root)
    colors = {"Green": [0, 1, 0], "Red": [1, 0, 0], "Blue": [0, 0, 1]}
    source["meshes"].append({"primitives": [{"attributes": {"POSITION": 0}, "material": 1}]})
    source["nodes"][1]["mesh"] = 1
    source["materials"].append({"name": "CapPaint"})
    (root / "explicit.gltf").write_text(json.dumps(source))

    def render(name, file, overrides):
        nodes = [{"type": "camera", "name": "shot", "translation": [0, 0, 5],
                  "material": {"program": "std/camera", "inputs": {"projection": "ortho", "ortho_scale": 2.5}}}]
        for y, bindings in zip((-0.55, 0.55), overrides):
            nodes.append({"type": "asset", "file": file, "translation": [0, y, 0], **bindings})
        scene = {"version": 2, "render": {"resolution": [96, 96], "background": [0, 0, 0]}, "nodes": nodes,
                 "composition": {"view": {"program": "std/standard"}},
                 "materials": {color: {"inputs": {"base_weight": 0, "emission_luminance": 1, "emission_color": value}}
                               for color, value in colors.items()}}
        path = root / (name + ".json")
        path.write_text(json.dumps(scene))
        picture = path.with_suffix(".png")
        subprocess.run([os.environ.get("VORK_BIN", "vork"), "render", str(path), "--out", str(picture),
                        "--profile", "std/path", "--set", "samples=4", "--set", "seed=42", "--set", "denoise=false"], check=True)
        return read_png(picture)

    # Two placements reuse one file. Both use the same mesh twice within each placement.
    local = render("local", "shared.gltf", [
        {"materials": {"*": "Green"}, "nodes": {"Cap": {"materials": {"Paint": "Blue"}}}},
        {"materials": {"Paint": "Green"}, "nodes": {"#0": {"materials": {"*": "Red"}}}},
    ])
    reference = render("reference", "explicit.gltf", [
        {"materials": {"Paint": "Green", "CapPaint": "Blue"}},
        {"materials": {"Paint": "Red", "CapPaint": "Green"}},
    ])
    for i in range(3):
        assert count_dominant_channel(reference, i, 31) > 20, "the reference must show each finish"
    rms = rgb_channel_rms(local, reference)
    assert max(rms) < 1, f"effective materials differ (RGB RMS {rms})"

    # The file finish samples UV2, which must occupy a packed channel. An inline replacement samples UV0 on its sibling.
    uv_source = json.loads((root / "shared.gltf").read_text())
    write_rgb_png(root / "swatch.png", 2, 1, [(255, 0, 0), (0, 255, 0)])
    uv_source.update(images=[{"uri": "swatch.png"}], textures=[{"source": 0}])
    uv_source["materials"] = [{"emissiveFactor": [1, 1, 1], "emissiveTexture": {"index": 0, "texCoord": 2}}]
    uv_source["buffers"][0] = {"uri": "uv.bin", "byteLength": 84}
    (root / "uv.bin").write_bytes(struct.pack("<21f", *points, *([0.25, 0.5] * 3 + [0.75, 0.5] * 3)))
    primitive = uv_source["meshes"][0]["primitives"][0]
    for uv in range(2):
        uv_source["bufferViews"].append({"buffer": 0, "byteOffset": 36 + uv * 24, "byteLength": 24})
        uv_source["accessors"].append({"bufferView": uv + 1, "componentType": 5126, "count": 3, "type": "VEC2"})
        primitive["attributes"][f"TEXCOORD_{2 * uv}"] = uv + 1
    primitive["attributes"]["TEXCOORD_1"] = 2
    (root / "uv.gltf").write_text(json.dumps(uv_source))
    replacement = {"inputs": {"base_weight": 0, "emission_luminance": 1, "emission_color": {"image": {"file": "swatch.png"}}}}
    uv_bindings = [{"nodes": {"Cap": {"materials": {"*": replacement}}}}, {}]
    uv_local = render("uv-local", "uv.gltf", uv_bindings)
    # Split the mesh explicitly so an erroneous shared upload cannot also affect the reference.
    uv_source["meshes"].append({"primitives": [primitive]})
    uv_source["nodes"][1]["mesh"] = 1
    (root / "uv-explicit.gltf").write_text(json.dumps(uv_source))
    uv_reference = render("uv-reference", "uv-explicit.gltf", uv_bindings)
    assert max(rgb_channel_rms(uv_local, uv_reference)) < 1
    red, green, _ = uv_local.rgb_channels()
    for first, second in [(red, green), (green, red)]:
        assert count_channel_margin(first, second, 31) > 20

    # FBX model IDs are source addresses, while the imported node array is dense.
    (root / "shared.fbx").write_text("""; FBX 7.4.0 project file
FBXHeaderExtension: { FBXHeaderVersion: 1003
 FBXVersion: 7400
}
GlobalSettings: {
 Properties70: {
 P: "UpAxis","int","","",1
 P: "FrontAxis","int","","",2
 P: "FrontAxisSign","int","","",1
 P: "UnitScaleFactor","double","","",1
 }
}
Objects: {
 Model: 73,"Model::Chair","Mesh" {
 Properties70: { P: "Lcl Translation","Lcl Translation","","A",-50,0,0 }
 }
 Model: 91,"Model::Chair","Mesh" {
 Properties70: { P: "Lcl Translation","Lcl Translation","","A",50,0,0 }
 }
 Geometry: 42,"Geometry::Triangle","Mesh" {
 Vertices: *9 { a: -45,-45,0,45,-45,0,0,45,0 }
 PolygonVertexIndex: *3 { a: 0,1,-3 }
 }
}
Connections: {
 C: "OO",73,0
 C: "OO",91,0
 C: "OO",42,73
 C: "OO",42,91
}
""")
    fbx = render("fbx", "shared.fbx", [
        {"materials": {"*": "Green"}, "nodes": {"#91": {"materials": {"*": "Blue"}}}},
        {"materials": {"*": "Green"}, "nodes": {"#73": {"materials": {"*": "Red"}}}},
    ])
    assert max(rgb_channel_rms(fbx, reference)) < 1

    # Reopen the very same placement, then compare the result with a fresh render.
    scene = json.loads((root / "local.json").read_text())
    scene["materials"]["Blue"] = {"inputs": {"base_color": [0.05, 0.08, 0.8]}}
    scene["materials"]["Ochre"] = {"inputs": {"base_color": [0.8, 0.4, 0.05]}}
    scene["nodes"].append({"type": "light", "shape": "point", "translation": [0, 0, 2], "energy": 4})
    settings = dict(profile="std/path", set={"samples": 4, "seed": 42, "denoise": False})
    with Session() as worker:
        worker.open(scene, base=str(root))
        first = worker.render(str(root / "before.png"), **settings)
        scene["nodes"][1]["nodes"]["Cap"]["materials"]["Paint"] = "Ochre"
        opened = worker.open(scene, base=str(root))
        assert opened["reuse"] == "updated", opened
        edited = worker.render(str(root / "edited.png"), **settings)
        assert edited["installs"] == first["installs"]
        scene["nodes"][1]["nodes"]["Cap"]["materials"]["Paint"] = "Blue"
        assert worker.open(scene, base=str(root))["reuse"] == "updated"
        restored = worker.render(str(root / "restored.png"), **settings)
        assert restored["installs"] == first["installs"]
    scene["nodes"][1]["nodes"]["Cap"]["materials"]["Paint"] = "Ochre"
    with Session() as worker:
        worker.open(scene, base=str(root))
        worker.render(str(root / "fresh.png"), **settings)
    fresh = read_png(root / "fresh.png")
    edited = read_png(root / "edited.png")
    assert max(rgb_channel_rms(edited, fresh)) < 1
    before = read_png(root / "before.png")
    restored = read_png(root / "restored.png")
    assert max(rgb_channel_rms(before, restored)) < 1
    assert max(rgb_channel_rms(before, fresh)) > 2


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        if sys.argv[1:] == ["name-collision"]:
            write_shared_asset(root)
            check_rebind_with_matching_node_name(root)
        else:
            main(root)
