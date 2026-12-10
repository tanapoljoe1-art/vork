#!/usr/bin/env python3
"""Render and verify chunk exports. chunk_export.rs groups cases with their prerequisites.

To include a cross-build input in the remix check, run the build case with
--other-build before running check in the same output directory.
"""
import argparse
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import struct
import subprocess
import sys
from unittest.mock import patch
import wave
import zlib

CASES = ("first", "second", "scene", "asset", "override", "build", "mix", "other-mix", "full", "full-repeat", "old-full", "changed-sound-picture")
PROGRAM_CASES = ("program-first", "program-second", "program-root", "program-import", "program-mix", "program-missing")
FOG_CASES = ("fog-first", "fog-second", "fog-density", "fog-camera", "fog-mix")
# A 3D screen whose material reads a canvas through images.*.render.
SCREEN_CASES = ("screen-first", "screen-second", "screen-full", "screen-key", "screen-font", "screen-missing")
FONTS = Path(__file__).resolve().parents[3] / "examples" / "world-type" / "fonts"
FRAME_COUNT = 4
RATE = "30000/1001"


def image(path, rgb):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes((0, *rgb)), level=0))
        + chunk(b"IEND", b"")
    )


def render(case, binary, out):
    base = out / case
    base.mkdir(parents=True, exist_ok=True)
    scene = {
        "version": 2,
        "composition": {"space": "2d", "viewBox": [0, 0, 128, 64]},
        "render": {"resolution": [128, 64], "fps": RATE, "duration": "1001/7500",
                   "background": "#17243a"},
        "images": {"tile": {"file": "tile.png"}},
        "nodes": [
            {"type": "path", "d": "M8 8H120V56H8Z", "fill": {"image": "tile", "fit": "cover"}},
            {"type": "path", "name": "marker", "d": "M30 20H65V44H30Z", "fill": "#153348"},
            {"name": "music", "audio": {"file": "tone.wav"}},
        ],
        "animation": [{"tracks": [
            {"path": ["nodes", "marker", "translation"], "keys": [[0, [0, 0, 0]], [0.1, [32, 0, 0]]]},
            {"path": ["nodes", "music", "audio", "gain"], "keys": [[0, 1], [0.1, 1]]},
        ]}],
    }
    if case == "scene":
        scene["nodes"][1]["fill"] = "#f5ab35"
    remixed = case in ("mix", "full", "full-repeat", "changed-sound-picture")
    if remixed:
        scene["nodes"][2]["audio"].update(file="rebalanced.wav", gain=0.5)
        scene["animation"][0]["tracks"][1]["keys"][1][1] = 0.25
    if case in PROGRAM_CASES:
        scene["programs"] = {"grade": {"file": "grade.slang"}}
        scene["materials"] = {"grade": {"program": "grade"}}
        scene["composition"]["compositor"] = ["grade"]
        scale = "0.5" if case == "program-root" else "1.0"
        red = "0.9" if case == "program-import" else "0.3"
        (base / "grade.slang").write_text(
            "import vork; import palette;\n"
            "struct Inputs {};\n"
            f"float4 composite(CompositeContext c, Inputs i) {{ return float4({scale} * color(), 1.0); }}\n"
        )
        (base / "palette.slang").write_text(
            "module palette; import colors;\npublic float3 color() { return gradeColor(); }\n"
        )
        (base / "colors.slang").write_text(
            f"module colors; public float3 gradeColor() {{ return float3({red}, 0.6, 0.8); }}\n"
        )
    if case in FOG_CASES:
        scene = {
            "version": 2,
            "render": {"resolution": [128, 64], "fps": RATE, "duration": "1001/7500",
                       "camera": "wide"},
            "geometry": {
                "card": {"attributes": {"POSITION": {
                    "type": "vec3", "data": [[-1, -1, 0], [1, -1, 0], [0, 1, 0]],
                }}},
            },
            "materials": {
                "mist": {"program": "std/height_fog", "inputs": {
                    "density": 0.7 if case == "fog-density" else 0.2,
                    "color": [0.5, 0.6, 0.8], "falloff": 0.0,
                }},
            },
            "nodes": [
                {"type": "camera", "name": "wide", "translation": [0, 0, 5]},
                {"type": "camera", "name": "close", "translation": [0, 0, 3]},
                {"type": "light", "shape": "environment", "medium": "mist", "energy": 0.5},
                {"type": "light", "shape": "sun", "energy": 1},
                {"type": "mesh", "geometry": "card"},
                {"audio": {"file": "tone.wav"}},
            ],
        }
    (base / "scene.json").write_text(json.dumps(scene))
    tile = base / "tile.png"
    image(tile, (55, 192, 142))
    original = tile.stat()
    if case == "asset":
        image(tile, (152, 56, 203))
    os.utime(tile, ns=(original.st_atime_ns, 1000000000000000000))
    if case == "program-missing":
        tile.unlink()

    with wave.open(str(base / scene["nodes"][-1]["audio"]["file"]), "wb") as tone:
        tone.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        level = 6000 if remixed else 4000
        tone.writeframes(struct.pack("<96h", *([level] * 48 + [-level] * 48)) * 70)
    if case == "changed-sound-picture":
        (base / "rebalanced.wav").unlink()

    args = ["--profile", "std/final"]
    if case in FOG_CASES:
        args = ["--profile", "std/path", "--set", "samples=2"]
        if case != "fog-camera":
            args += ["--set", "camera=close"]
    if case == "override":
        args += ["--set", "seed=1"]
    if case.endswith("mix"):
        args += ["--out", base / "mix.wav", "--export-identity"]
    elif case in ("full", "full-repeat", "old-full"):
        args += ["--out", base / "clip.mp4", "--export-identity"]
    else:
        start = 0 if case in ("first", "program-first", "program-missing", "fog-first") else 2
        args += ["--out", base / "clip.mp4", "--no-audio", "--frame-start", str(start),
                 "--frame-end", str(start + 1)]
    if case == "program-second":
        args += ["--export-identity"]
    cmd = [binary, "render", base / "scene.json", *args]
    if case == "program-missing":
        result = subprocess.run(cmd, text=True, capture_output=True)
        assert result.returncode != 0 and "cannot establish export identity" in result.stderr, result.stderr
        assert "tile.png" in result.stderr, result.stderr
        assert not (base / "clip.mp4").exists()
        assert not (base / "clip.mp4.meta.json").exists()
        print(result.stderr.strip())
    else:
        subprocess.run(cmd, check=True)


def screen(case, binary, out):
    base = out / case
    base.mkdir(parents=True, exist_ok=True)
    scene = {
        "version": 2,
        "render": {"resolution": [128, 64], "fps": RATE, "duration": "1001/7500"},
        "images": {"ui": {"render": {"root": "ui", "resolution": [128, 64]}}},
        "materials": {"screen": {"inputs": {"base_color": [0, 0, 0], "emission_color": {"image": "ui"},
                                            "emission_luminance": 1}}},
        "nodes": [
            {"name": "ui", "composition": {"space": "2d"}, "children": [
                {"type": "path", "name": "bg", "d": "M0 0H128V64H0Z", "fill": "#203040"},
                {"type": "text", "name": "label", "content": "AB", "font": "face.ttf", "font-size": 40,
                 "fill": "#ffffff", "translation": [4, 8, 0]},
            ]},
            {"type": "mesh", "name": "panel", "geometry": {"std": "grid", "size": [2, 1]},
             "rotation": {"euler": [1.5708, 0, 0]}, "materials": ["screen"]},
            {"type": "camera", "name": "cam", "translation": [0, 0, 1.2], "target": [0, 0, 0]},
        ],
        "animation": [{"tracks": [
            {"path": ["nodes", "label", "translation"], "keys": [[0, [4, 8, 0]], [0.1, [60, 8, 0]]]},
            {"path": ["nodes", "label", "content"], "keys": [[0, "AB"], [0.05, "BA"]], "interpolation": "STEP"},
        ]}],
    }
    if case == "screen-key":
        scene["animation"][0]["tracks"][1]["keys"][1][1] = "BB"
    (base / "scene.json").write_text(json.dumps(scene))
    face = FONTS / ("NotoSansHebrew-Regular.ttf" if case == "screen-font" else "Lato-Regular.ttf")
    if case != "screen-missing":
        shutil.copyfile(face, base / "face.ttf")
    args = [binary, "render", base / "scene.json", "--profile", "std/final", "--out", base / "clip.mp4"]
    if case == "screen-full":
        args += ["--export-identity"]
    else:
        start = 2 if case == "screen-second" else 0
        args += ["--frame-start", str(start), "--frame-end", str(start + 1)]
    result = subprocess.run(args, text=True, capture_output=True)
    if case == "screen-missing":
        assert result.returncode != 0 and "face.ttf" in result.stderr, result.stderr
        assert "rendered image" not in result.stderr, result.stderr
        assert not (base / "clip.mp4").exists()
        print(result.stderr.strip())
    else:
        assert result.returncode == 0, result.stderr
        # Each range draws the same pictures as frames of the same range in a PNG directory.
        if case != "screen-full":
            frames = base / "frames"
            subprocess.run([binary, "render", base / "scene.json", "--profile", "std/final",
                            "--out", f"{frames}{os.sep}", "--frame-start", str(start),
                            "--frame-end", str(start + 1)], check=True)
            pngs = b"".join(subprocess.check_output([
                "ffmpeg", "-v", "error", "-i", frames / f"{i:06d}.png", "-f", "rawvideo", "-pix_fmt", "gray", "-",
            ]) for i in (start, start + 1))
            error = compare_luma(pngs, decoded_luma(base / "clip.mp4"))
            print(f"{case}: mean 8-bit luma error against PNG frames {error:.3f} (limit 3)")


def check_screen(out, stitch, binary):
    first, second = out / "screen-first" / "clip.mp4", out / "screen-second" / "clip.mp4"
    joined = out / "screen-joined.mp4"
    picture = receipt(first)["picture_identity"]
    assert receipt(second)["picture_identity"] == picture
    join(stitch, joined, first, second)
    full = out / "screen-full" / "clip.mp4"
    assert receipt(full)["export_identity"] == picture
    # Same frame count, order and timing as the full export, each frame within render noise of its frame.
    def timestamps(path):
        return subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                        "packet=pts_time,duration_time", "-of", "csv=p=0", path], text=True).split()
    assert timestamps(joined) == timestamps(full) and len(timestamps(full)) == FRAME_COUNT
    pixels = 128 * 64
    reference, actual = decoded_luma(full), decoded_luma(joined)
    assert len(reference) == len(actual) == FRAME_COUNT * pixels
    assert len(set(reference[:pixels])) > 4, "the screen shows the canvas"
    assert reference[:pixels] != reference[3 * pixels:], "the canvas animates"
    errors = [compare_luma(reference[i * pixels:(i + 1) * pixels], actual[i * pixels:(i + 1) * pixels])
              for i in range(FRAME_COUNT)]
    # Order: each joined frame is nearer its own full frame than any other.
    for i in range(FRAME_COUNT):
        frame = actual[i * pixels:(i + 1) * pixels]
        nearest = min(range(FRAME_COUNT), key=lambda j: sum(abs(a - b) for a, b in
                                                             zip(frame, reference[j * pixels:(j + 1) * pixels])))
        assert nearest == i or errors[i] == 0, (i, nearest)
    error = max(errors)
    for case in ("key", "font"):
        assert receipt(out / f"screen-{case}" / "clip.mp4")["picture_identity"] != picture, case
        join(stitch, joined, first, out / f"screen-{case}" / "clip.mp4",
             expected="picture export identity differs")
    print(f"Screen chunks matched the full export; worst per-frame mean 8-bit luma error "
          f"{error:.3f} (limit 3). "
          "A changed canvas key and a changed font file refused.")


def receipt(path):
    return json.loads(path.with_name(path.name + ".meta.json").read_text())


def decoded_luma(path, seek=None):
    args = ["-ss", seek] if seek else []
    return subprocess.check_output([
        "ffmpeg", "-v", "error", *args, "-i", path, "-map", "0:v:0",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ])


def compare_luma(reference, actual, tolerance=3):
    assert len(actual) == len(reference) and actual
    error = sum(abs(a - b) for a, b in zip(actual, reference)) / len(actual)
    assert error <= tolerance, (error, tolerance)
    return error


def audio_rms(path):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-ac", "1", "-f", "f32le", "-",
    ])
    samples = [sample for (sample,) in struct.iter_unpack("<f", raw)]
    assert samples
    return math.sqrt(sum(sample * sample for sample in samples) / len(samples))


def join(stitch, joined, first, part, audio=None, *, expected=None):
    output = joined if expected is None else joined.with_name("refused.mp4")
    cmd = [sys.executable, stitch, "--frames", str(FRAME_COUNT), "--out", output, first, part]
    if audio:
        cmd += ["--audio", audio]
    result = subprocess.run(cmd, text=True, capture_output=True)
    if expected is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1 and expected in result.stderr, result.stderr
        assert not output.exists() and not output.with_name(output.name + ".meta.json").exists()


def session_ranges(out, stitch, binary):
    canvas = {
        "version": 2,
        "composition": {"space": "2d"},
        "render": {"resolution": [128, 64], "fps": RATE, "duration": "1001/7500",
                   "background": "#17243a"},
        "images": {"tile": {"file": "tile.png"}},
        "nodes": [{"type": "path", "d": "M8 8H120V56H8Z", "fill": {"image": "tile"}}],
    }
    world = {
        "version": 2,
        "render": {"resolution": [128, 64], "fps": RATE, "duration": "1001/7500",
                   "background": [0.02, 0.04, 0.08]},
        "nodes": [
            {"type": "camera", "translation": [0, 0, 4]},
            {"type": "mesh", "geometry": {"std": "sphere", "radius": 0.9},
             "materials": [{"inputs": {"base_color": [0.8, 0.3, 0.2]}}]},
            {"type": "light", "shape": "point", "translation": [1.5, 3, 2], "energy": 140},
        ],
    }
    for name, scene in (("canvas", canvas), ("world", world)):
        base = out / name
        base.mkdir(parents=True, exist_ok=True)
        source, tile = base / "scene.json", base / "tile.png"
        source.write_text(json.dumps(scene))
        if name == "canvas":
            image(tile, (55, 192, 142))
        first, second, cold, changed = (base / f"{part}.mp4"
                                        for part in ("first", "second", "cold", "changed"))
        profile = "std/final"
        settings = {"samples": 1, "denoise": False}
        subprocess.run([binary, "render", source, "--profile", profile,
                        "--set", "samples=1", "--set", "denoise=false",
                        "--frame-start", "2", "--frame-end", "3", "--no-audio", "--out", cold], check=True)
        with subprocess.Popen([binary, "session"], text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as process:
            def request(op, **fields):
                process.stdin.write(json.dumps(dict(op=op, **fields)) + "\n")
                process.stdin.flush()
                reply = json.loads(process.stdout.readline())
                assert reply["ok"], reply
                return reply

            def render(chunk, start, **options):
                return request("render", out=str(chunk), profile=profile, set=settings,
                               frame_start=start, frame_end=start + 1, **options)

            if name == "canvas":
                request("open", scene=str(source))
            else:
                request("open", document=scene, base=str(base))
            request("render", out=str(base / "preview.png"), profile=profile, set=settings)
            assert render(first, 0)["device_reused"] is True
            assert render(second, 2)["device_reused"] is True
            preview = request("render", out=str(base / "preview-again.png"), profile=profile, set=settings)
            assert preview["install_reused"] is True
            if name == "canvas":
                # The authored path and document stay fixed across this edit.
                replacement = base / "replacement.png"
                image(replacement, (48, 13, 37))
                replacement.replace(tile)
            else:
                scene["nodes"][2]["energy"] = 600
                request("open", document=scene, base=str(base))
            render(changed, 2)
            if name == "world":
                scene["nodes"].append({"name": "alternate", "type": "camera", "translation": [0, 0, 6]})
                request("open", document=scene, base=str(base))
                view = base / "view.mp4"
                render(view, 2, view={"translation": [0, 0, 3]})
                assert receipt(view)["picture_identity"].startswith("v3:picture:")
            request("close")
            process.stdin.close()
            assert process.wait() == 0

        reference = receipt(first)["picture_identity"]
        assert reference == receipt(second)["picture_identity"] == receipt(cold)["picture_identity"]
        assert receipt(changed)["picture_identity"] != reference
        assert decoded_luma(changed) != decoded_luma(second)
        for partner in (second, cold):
            joined = base / f"joined-{partner.stem}.mp4"
            join(stitch, joined, first, partner)
            assert decoded_luma(joined) == decoded_luma(first) + decoded_luma(partner)
        join(stitch, base / "unused.mp4", first, changed, expected="picture export identity differs")
        print(f"{name}: mixed and Session-only joins passed; changed input refused", flush=True)


def check_picture_mismatches(out, stitch, binary, prefix, mismatches):
    first = out / f"{prefix}-first" / "clip.mp4"
    second = out / f"{prefix}-second" / "clip.mp4"
    joined = out / f"{prefix}-joined.mp4"
    wav = out / f"{prefix}-mix" / "mix.wav"
    join(stitch, joined, first, second, wav)
    compare_luma(decoded_luma(first) + decoded_luma(second), decoded_luma(joined))
    for case in mismatches:
        join(stitch, joined, first, out / f"{prefix}-{case}" / "clip.mp4",
             expected="picture export identity differs")


def check(out, stitch, binary):
    first = out / "first" / "clip.mp4"
    second = out / "second" / "clip.mp4"
    joined = out / "joined.mp4"
    wav = out / "mix" / "mix.wav"

    def join_part(part, audio=None, *, expected=None):
        join(stitch, joined, first, part, audio, expected=expected)

    join_part(second, wav.parent / "rebalanced.wav", expected="rebalanced.wav.meta.json")
    join_part(second)
    assert decoded_luma(joined) == decoded_luma(first) + decoded_luma(second)
    picture = receipt(first)["picture_identity"]
    join_part(second, wav)
    audio = receipt(wav)["audio_identity"]
    full = out / "full" / "clip.mp4"
    full_meta = receipt(full)
    assert full_meta["picture_identity"] == picture and full_meta["audio_identity"] == audio
    assert full_meta["export_identity"] == receipt(out / "full-repeat" / "clip.mp4")["export_identity"]
    original = receipt(out / "old-full" / "clip.mp4")
    assert original["picture_identity"] == picture and original["audio_identity"] != audio
    assert original["export_identity"] != full_meta["export_identity"]
    reference = decoded_luma(full)
    picture_error = compare_luma(reference, decoded_luma(joined))
    # Seek immediately before frame 2, whose timestamp is 0.066733... seconds.
    seek_error = compare_luma(reference[2 * 128 * 64:], decoded_luma(joined, "0.0667"))
    joined_rms, full_rms = audio_rms(joined), audio_rms(full)
    assert joined_rms > 0.01 and math.isclose(joined_rms, full_rms, rel_tol=0.1)
    assert receipt(out / "changed-sound-picture" / "clip.mp4")["picture_identity"] == picture
    join_part(out / "changed-sound-picture" / "clip.mp4", wav)
    for case in ("scene", "asset", "override"):
        part = out / case / "clip.mp4"
        join_part(part, expected="picture export identity differs")
    other_build = out / "build" / "clip.mp4"
    if other_build.exists():
        join_part(other_build, expected="picture export identity differs")
    join_part(second, out / "other-mix" / "mix.wav")
    assert not math.isclose(audio_rms(joined), joined_rms, rel_tol=0.1)
    for correct, other in [(second, out / "scene" / "clip.mp4"), (wav, out / "other-mix" / "mix.wav")]:
        wrong = out / ("mispaired" + correct.suffix)
        shutil.copyfile(other, wrong)
        shutil.copyfile(str(correct) + ".meta.json", str(wrong) + ".meta.json")
        if correct == wav:
            join_part(second, wrong, expected="payload digest differs")
        else:
            join_part(wrong, expected="payload digest differs")
    legacy = out / "old.mp4"
    metadata = receipt(second)
    metadata["export_identity"] = "v2:" + "0" * 64
    legacy.with_name("old.mp4.meta.json").write_text(json.dumps(metadata))
    join_part(legacy, expected="no supported picture export identity")
    print(f"Remix joined; mean 8-bit luma error {picture_error:.3f}, "
          f"seek error {seek_error:.3f} (limit 3), AAC RMS {joined_rms:.4f} "
          f"(full render {full_rms:.4f}). Changed picture inputs and mispaired receipts refused.")


def buffered_gain(out, stitch, binary):
    out.mkdir(parents=True, exist_ok=True)
    source = out / "scene.json"
    scene = {
        "version": 2,
        "composition": {"space": "2d", "viewBox": [0, 0, 128, 64]},
        "render": {"resolution": [128, 64], "fps": 30, "duration": "2/15", "background": "#17243a"},
        "buffers": {name: {"type": "f32", "file": "keys.bin", "offset": offset, "count": 2}
                    for name, offset in [("times", 0), ("gains", 8)]},
        "nodes": [
            {"name": "marker", "type": "path", "d": "M8 8H72V56H8Z", "fill": "#34b881"},
            {"name": "music", "audio": {"file": "tone.wav"}},
        ],
        "animation": [{"loop": True, "tracks": [
            {"path": ["nodes", "marker", "translation"], "keys": [[0, [0, 0, 0]], [0.05, [24, 0, 0]]]},
            {"path": ["nodes", "music", "audio", "gain"], "keys": {"times": "times", "values": "gains"}},
        ]}],
    }
    source.write_text(json.dumps(scene))
    with wave.open(str(out / "tone.wav"), "wb") as tone:
        tone.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        tone.writeframes(struct.pack("<96h", *([6000] * 48 + [-6000] * 48)) * 70)

    def keys(end, gain):
        (out / "keys.bin").write_bytes(struct.pack("<4f", 0, end, 1, gain))

    def export(name, *args):
        path = out / name
        subprocess.run([binary, "render", source, "--profile", "std/final", "--out", path,
                        "--export-identity", *args], check=True)
        return path

    keys(0.08, 1)
    first = export("first.mp4", "--no-audio", "--frame-start", "0", "--frame-end", "1")
    old_mix = export("old.wav")
    keys(0.08, 0.25)
    second = export("second.mp4", "--no-audio", "--frame-start", "2", "--frame-end", "3")
    mix = export("new.wav")
    assert receipt(old_mix)["audio_identity"] != receipt(mix)["audio_identity"]
    assert receipt(first)["picture_identity"] == receipt(second)["picture_identity"], "gain changed picture identity"
    joined = out / "joined.mp4"
    join(stitch, joined, first, second, mix)
    full = export("full.mp4")
    assert receipt(full)["audio_identity"] == receipt(mix)["audio_identity"]
    reference = decoded_luma(full)
    error = compare_luma(reference, decoded_luma(joined))
    seek_error = compare_luma(reference[2 * 128 * 64:], decoded_luma(joined, "0.0666"))

    keys(0.11, 0.25)
    changed = export("changed.mp4", "--no-audio", "--frame-start", "2", "--frame-end", "3")
    join(stitch, joined, first, changed, expected="picture export identity differs")
    assert receipt(changed)["picture_identity"] != receipt(first)["picture_identity"]

    # The same view can feed audio gain and a visible property.
    scene["animation"][0]["tracks"].append({
        "path": ["nodes", "marker", "opacity"], "keys": {"times": "times", "values": "gains"},
    })
    source.write_text(json.dumps(scene))
    shared = export("shared.mp4", "--no-audio", "--frame-start", "0", "--frame-end", "1")
    keys(0.11, 0.75)
    changed_shared = export("changed-shared.mp4", "--no-audio", "--frame-start", "2", "--frame-end", "3")
    join(stitch, joined, shared, changed_shared, expected="picture export identity differs")
    print(f"Buffered remix joined, changed loop endpoint and shared visual gain refused. "
          f"Luma error {error:.3f}, seek error {seek_error:.3f} (limit 3).")


def publication(out, stitch, binary):
    first, second = [out / case / "clip.mp4" for case in ("first", "second")]
    output = out / "publication.mp4"
    renamed = out / "part's [with spaces].mp4"
    shutil.copyfile(first, renamed)
    shutil.copyfile(str(first) + ".meta.json", str(renamed) + ".meta.json")
    join(stitch, output, renamed, second, out / "mix" / "mix.wav")
    assert audio_rms(output) > 0.01
    join(stitch, output, renamed, second)
    assert decoded_luma(output) == decoded_luma(first) + decoded_luma(second)
    assert not Path(str(output) + ".meta.json").exists()
    assert not list(out.glob(".chunk-export-*"))
    original = renamed.read_bytes()
    alias = subprocess.run([sys.executable, stitch, "--frames", str(FRAME_COUNT),
                            "--out", renamed, renamed, second], capture_output=True, text=True)
    assert alias.returncode == 1 and "output must differ" in alias.stderr, alias.stderr
    assert renamed.read_bytes() == original
    # A producer may replace its input after verification. The muxer must
    # consume the verified snapshot even when the original path changes.
    run = subprocess.run

    def replace_before_mux(command, *args, **kwargs):
        if command[0] == "ffmpeg":
            renamed.write_bytes(b"damaged chunk")
        return run(command, *args, **kwargs)

    stitch_parts = runpy.run_path(str(stitch))["stitch"]
    with patch.object(subprocess, "run", replace_before_mux):
        stitch_parts([renamed, second], output, FRAME_COUNT, None)
    assert renamed.read_bytes() == b"damaged chunk"
    assert decoded_luma(output) == decoded_luma(first) + decoded_luma(second)
    published = output.read_bytes()
    result = subprocess.run([sys.executable, stitch, "--frames", str(FRAME_COUNT),
                             "--out", output, renamed, second], capture_output=True, text=True)
    assert result.returncode == 1 and "payload digest differs" in result.stderr, result.stderr
    assert output.read_bytes() == published
    assert not list(out.glob(".chunk-export-*"))


def simulation_case(kind, binary, out):
    """Compare independent replays at absolute frames 2 and 3 (8 fps)."""
    out.mkdir(parents=True, exist_ok=True)
    scene = {
        "version": 2,
        "render": {"resolution": [128, 96], "fps": 8, "duration": "1/2", "camera": "cam"},
        "nodes": [{"type": "camera", "name": "cam", "translation": [0, 0, 3]},
                  {"type": "light", "shape": "environment", "energy": 1},
                  {"audio": {"file": "tone.wav"}}],
    }
    options = {"name": "test", "dt": 1 / 32, "seed": 42}
    if kind == "smoke":
        options.update(
            domain={"center": [0, 0, 0], "size": [1, 1, 1], "voxel_size": 1 / 12},
            sources=[
                {"shape": "sphere", "center": [0, -0.2, 0], "radius": 0.32, "field": "density", "operation": "add", "value": 4},
                {"shape": "sphere", "center": [0, -0.2, 0], "radius": 0.32, "field": "temperature", "operation": "add", "value": 30000},
                {"shape": "sphere", "center": [0, -0.2, 0], "radius": 0.32, "field": "fuel", "operation": "add", "value": 2},
            ],
        )
    else:
        scene["geometry"] = {"piece": {"attributes": {"POSITION": {"type": "vec3", "data":
            [[-0.3, -0.2, 0], [0.3, -0.2, 0], [0, 0.4, 0]]}}}}
        scene["materials"] = {"marker": {"inputs": {"emission_luminance": 4, "emission_color": [1, 1, 1]}}}
        options["body"] = [{"geometry": "piece", "materials": ["marker"], "translation": [0, 0.3, 0],
                            "shape": {"type": "box", "size": [0.6, 0.6, 0.1]}}]
    request = json.dumps({"scene": scene, "options": options})
    scene = json.loads(subprocess.check_output([binary, "sim", kind, request]))["scene"]
    source = out / "scene.json"
    with wave.open(str(out / "tone.wav"), "wb") as wav:
        wav.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack("<24000h", *(int(6000 * math.sin(i*i*1e-6)) for i in range(24000))))

    def export(stem, ext, ranged=False):
        path = out / (stem + ext)
        args = [binary, "render", source, "--profile", "std/path", "--set", "samples=8",
                "--export-identity", "--out", path]
        if ranged:
            args += ["--frame-start", "2", "--frame-end", "3"]
        subprocess.run(args, check=True)
        return receipt(path)

    def decode(name, args):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", out / name, *args, "-"])

    def pictures(stem, count):
        raw = decode(stem + ".mp4", ["-f", "rawvideo", "-pix_fmt", "gray"])
        pixels = 128 * 96
        assert len(raw) == count * pixels
        return [raw[i:i+pixels] for i in range(0, len(raw), pixels)]

    def check_pictures(full_stem, range_stem):
        full, part = pictures(full_stem, 4), pictures(range_stem, 2)
        picture_errors = []
        for reference, frame in zip(full[2:], part):
            mae = sum(abs(a-b) for a, b in zip(reference, frame)) / len(frame)
            picture_errors.append(mae)
            assert mae <= 3, (kind, full_stem, "mean luma error / 255", mae)
        print(f"{kind} {full_stem} mean absolute luma errors (8-bit): {picture_errors}", flush=True)
        return full, part

    if kind == "rigid":
        # Both identity resolution and GPU compilation must expose solver state as read-only.
        scene["buffers"]["seen"] = {"type": "u32", "data": [0]}
        scene["programs"]["read_status"] = {
            "schedule": "simulation", "dispatch": 1,
            "source": "#ifdef VORK_BOUND_fluid_status\n#error solver-owned binding incorrectly writable\n#endif\n"
                      "struct Inputs {}; void compute(ComputeContext c, Inputs i) { seen_store(0,fluid_status_count); }",
        }
        scene["materials"]["read_status"] = {"program": "read_status", "inputs": {
            "seen": {"buffer": "seen"}, "fluid_status": {"buffer": "test_mesh_escape"}}}
        scene["simulation"]["state"].append("seen")
        scene["simulation"]["steps"].append("read_status")
        source.write_text(json.dumps(scene))
        original = export("builder-full", ".mp4")
        assert export("builder-range", ".mp4", ranged=True)["export_identity"] == original["export_identity"]
        check_pictures("builder-full", "builder-range")

        buffer = scene["buffers"]["test_velocity"]
        initial = b"".join(struct.pack("<3f", *row) for row in buffer.pop("data"))
        buffer["file"] = "initial-state.bin"
        (out / buffer["file"]).write_bytes(initial)
    source.write_text(json.dumps(scene))

    proof = export("full", ".mp4")
    for stem, ext in [("range", ".mp4"), ("full", ".wav"), ("range", ".wav")]:
        actual = export(stem, ext, stem == "range")
        assert actual["audio_identity"] == proof["audio_identity"], (kind, stem + ext, actual, proof)
        if ext == ".mp4":
            assert actual["export_identity"] == proof["export_identity"]

    full, part = check_pictures("full", "range")
    if kind == "rigid":
        # Projected pose of the only body, measured from its silhouette.
        def center(frame):
            samples = [i for i, value in enumerate(frame) if abs(value-frame[0]) > 35]
            assert len(samples) > 20
            return [sum(i % 128 for i in samples)/len(samples),
                    sum(i // 128 for i in samples)/len(samples)]
        assert math.dist(center(full[0]), center(full[-1])) > 4
        for ref, frame in zip(full[2:], part):
            distance = math.dist(center(ref), center(frame))
            print(f"rigid projected pose error: {distance:.3f} px", flush=True)
            assert distance <= 1.0
    else:
        assert sum(abs(a-b) for a,b in zip(full[0], full[-1])) > len(full[0])

    def pcm(stem):
        raw = decode(stem + ".wav", ["-ac", "1", "-ar", "48000", "-f", "s16le"])
        return struct.unpack(f"<{len(raw)//2}h", raw)
    reference, excerpt = pcm("full"), pcm("range")
    assert len(reference) == 24000 and len(excerpt) == 12000
    peak = max(abs(a-b) for a,b in zip(reference[12000:], excerpt))
    print(f"{kind} audio peak error: {peak} PCM16 units", flush=True)
    assert peak <= 2
    scene["simulation"]["seed"] += 1
    source.write_text(json.dumps(scene))
    assert export("edited", ".wav")["audio_identity"] == proof["audio_identity"]

    if kind == "rigid":
        buffer["file"] = "missing-state.bin"
        source.write_text(json.dumps(scene))
        failure = subprocess.run([binary, "render", source, "--export-identity", "--out", out/"missing.wav"],
                                 capture_output=True, text=True)
        assert failure.returncode == 0, failure.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=shutil.which("vork"))
    parser.add_argument("--other-build", type=Path, help="Different vork build for the cross-build fixture")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stitch", type=Path)
    checks = {
        "session-ranges": session_ranges,
        "check": check,
        "buffered-gain": buffered_gain,
        "publication": publication,
        "check-programs": lambda out, stitch, binary: check_picture_mismatches(
            out, stitch, binary, "program", ("root", "import")),
        "check-fog": lambda out, stitch, binary: check_picture_mismatches(
            out, stitch, binary, "fog", ("density", "camera")),
        "check-screen": check_screen,
    }
    parser.add_argument("case", choices=(*CASES, *PROGRAM_CASES, *FOG_CASES, *SCREEN_CASES, "smoke", "rigid", *checks))
    args = parser.parse_args()
    if args.case in SCREEN_CASES:
        screen(args.case, args.binary.resolve(), args.out.resolve())
    elif args.case in ("smoke", "rigid"):
        simulation_case(args.case, args.binary.resolve(), args.out.resolve() / args.case)
    elif args.case in checks:
        stitch = args.stitch or (Path(__file__).resolve().parents[3]
                                 / "skills" / "vork" / "scripts" / "chunk-export.py")
        checks[args.case](args.out.resolve(), stitch.resolve(), args.binary.resolve())
    else:
        binary = args.other_build if args.case == "build" else args.binary
        if binary is None:
            parser.error("the build case needs --other-build" if args.case == "build" else "provide --binary")
        render(args.case, binary.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
