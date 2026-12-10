#!/usr/bin/env python3
"""Run the clay picture regressions with a packaged vork on a GPU."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from png_pixels import read_png, rgba_max_abs_diff

# Bound total concurrent vork subprocesses across test methods and sub-pools
# so total lavapipe threads stay within one CI job's 8-thread budget.
_RENDER_SLOTS = threading.BoundedSemaphore(4)


def _run_vork(*args, **kwargs):
    with _RENDER_SLOTS:
        return subprocess.run(*args, **kwargs)


def _check_output_vork(*args, **kwargs):
    with _RENDER_SLOTS:
        return subprocess.check_output(*args, **kwargs)


def scene(inputs=None, **material):
    return {
        "version": 2,
        "materials": {"subject": {"inputs": inputs or {}, **material}},
        "nodes": [
            {
                "type": "camera", "name": "camera", "translation": [0, 0, 4],
                "material": {"program": "std/camera", "inputs": {
                    "use_dof": True, "aperture_fstop": 0.05, "focus_distance": 0.5,
                }},
            },
            {"type": "mesh", "name": "subject", "geometry": {"std": "box"},
             "materials": ["subject"]},
        ],
        "render": {"resolution": [64, 64], "camera": "camera", "background": "transparent", "duration": 2},
    }


class ClayPictures(unittest.TestCase):
    def setUp(self):
        evidence = os.environ.get("VORK_CLAY_OUTPUT_DIR")
        if evidence:
            self.root = Path(evidence)
            self.root.mkdir(parents=True, exist_ok=True)
        else:
            self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def scene_lighting_profile(self):
        profile = self.root / "scene-clay.json"
        profile.write_text(json.dumps({
            "version": 1,
            "base": "std/previs",
            "fragment": None,
        }))
        return str(profile)

    def render(self, name, document, samples=8, at=0, profile="std/previs"):
        source = self.root / f"{name}.json"
        output = source.with_suffix(".png")
        source.write_text(json.dumps(document))
        _run_vork(
            [os.environ.get("VORK_BIN", "vork"), "render", str(source),
             "--profile", profile, "--at", str(at), "--out", str(output),
             "--set", "resolution=64x64", "--set", f"samples={samples}"],
            check=True,
        )
        return read_png(output)

    def assert_same(self, first, second, tolerance=1):
        self.assertLessEqual(rgba_max_abs_diff(first, second), tolerance)

    def test_custom_material_warning(self):
        document = scene(program="custom")
        document["nodes"][0]["material"]["inputs"] = {}
        document["programs"] = {"custom": {"source": """
            import vork;
            struct Inputs {};
            Closure surface(ShadingContext ctx, Inputs inputs) {
                return unlit(float3(1., 0., 0.));
            }
        """}}
        document["materials"]["other"] = {"program": "custom"}
        document["materials"]["unused"] = {"program": "custom"}
        document["nodes"].extend([
            {**document["nodes"][1], "name": "repeat", "translation": [-1, 0, 0]},
            {**document["nodes"][1], "name": "other", "translation": [1, 0, 0],
             "materials": ["other"]},
        ])
        source = self.root / "custom.json"
        source.write_text(json.dumps(document))
        profile = self.root / "material.json"
        profile.write_text(json.dumps({
            "version": 1, "base": "std/previs", "shading": "material",
        }))
        def run_case(item):
            name, settings, expected = item
            output = self.root / f"custom-{name}.png"
            run = _run_vork(
                [os.environ.get("VORK_BIN", "vork"), "render", str(source),
                 "--profile", settings, "--at", "0", "--out", str(output),
                 "--set", "resolution=32x32", "--set", "samples=1"],
                capture_output=True, text=True,
            )
            return name, expected, output, run

        cases = (("clay", "std/previs", 1), ("material", str(profile), 0))
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(run_case, cases))
        for name, expected, output, run in results:
            with self.subTest(shading=name):
                self.assertEqual(run.returncode, 0, run.stderr)
                receipt = json.loads(output.with_suffix(".png.meta.json").read_text())
                warnings = [entry for entry in receipt["warnings"]
                            if entry["code"] == "clay_custom_materials"]
                self.assertEqual(len(warnings), expected, receipt)
                self.assertEqual(
                    run.stderr.count("Clay shading replaced the appearance of custom materials"),
                    expected, run.stderr,
                )
                if expected:
                    self.assertEqual(warnings[0]["requested"]["materials"], ["other", "subject"])
                    self.assertIn(warnings[0]["dropped"], run.stderr)
                    self.assertIn("shading: material", warnings[0]["dropped"])

    def test_capture_preserves_clay_and_pinhole(self):
        document = scene({"base_color": [1, 0, 0]})
        reference = self.render("main", document)
        backdrop = reference.pixel(0, 0)
        self.assertEqual(backdrop[3], 255)
        self.assertGreater(backdrop[0], 0)
        self.assertNotEqual(reference.pixel(32, 32), backdrop)
        document["images"] = {"capture": {"render": {
            "camera": "camera", "resolution": [64, 64], "background": "transparent",
        }}}
        document["composition"] = {"space": "3d", "compositor": [{"material": {
            "program": {"source": """
                struct Inputs { Image capture; };
                float4 composite(CompositeContext c, Inputs i) {
                    return compositor_sample(i.capture, c.uv);
                }
            """},
            "inputs": {"capture": {"image": "capture"}},
        }}]}
        actual = self.render("capture", document)
        self.assert_same(reference, actual, tolerance=3)

    def test_clay_glass_normal_and_cutout(self):
        profile = self.scene_lighting_profile()
        matte = scene()
        world = {"type": "light", "shape": "environment", "color": [0.75, 0.1, 0.2], "energy": 2}
        sun = {"type": "light", "shape": "sun", "energy": 1, "angle": 0}
        matte["nodes"].extend([world, sun])

        # A positive transmission track used to bypass clay's static table pruning.
        glass_doc = scene({
            "transmission_weight": 1, "base_color": [1, 0, 0],
            "geometry_opacity": 1, "alpha_cutoff": 0.5, "geometry_normal": [0, 1, 0],
        })
        glass_doc["nodes"].extend([world, sun])
        glass_doc["animation"] = [{"tracks": [
            {"path": ["materials", "subject", "inputs", "transmission_weight"],
             "keys": [[0, 1], [1, 1]]},
            {"path": ["materials", "subject", "inputs", "geometry_normal"],
             "keys": [[0, [0, 1, 0]], [1, [0, 1, 0]]]},
        ]}]
        cutout_doc = json.loads(json.dumps(glass_doc))
        cutout_doc["materials"]["subject"]["inputs"]["geometry_opacity"] = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            reference, glass, cutout = list(pool.map(
                lambda item: self.render(item[0], item[1], profile=profile),
                (("matte", matte), ("glass", glass_doc), ("cutout", cutout_doc)),
            ))
        self.assert_same(reference, glass)
        self.assertEqual(cutout.channel_extrema(3), (0, 0))

    def test_light_cap_skips_inactive_candidates(self):
        profile = self.scene_lighting_profile()
        live_doc = scene()
        light = {"type": "light", "shape": "sun", "energy": 1}
        live_doc["nodes"].append({"name": "live", **light})
        capped_doc = json.loads(json.dumps(live_doc))
        capped_doc["nodes"][2:2] = [
            {"name": "another-zero", **light, "energy": 0},
            {"name": "zero", **light, "energy": 0},
            {"name": "black", **light, "color": [0, 0, 0]},
            {"name": "hidden", **light, "visible": False},
            {"name": "animated-off", **light},
        ]
        capped_doc["animation"] = [{"tracks": [{
            "path": ["nodes", "animated-off", "energy"], "keys": [[0, 0], [1, 1]],
        }]}]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            reference, capped, animated = list(pool.map(
                lambda item: self.render(item[0], item[1], at=item[2], profile=profile),
                (("live", live_doc, 0), ("capped", capped_doc, 0), ("capped-later", capped_doc, 1)),
            ))
        self.assertGreater(reference.pixel(32, 32)[0], 0)
        self.assert_same(reference, capped)
        self.assertGreater(animated.pixel(32, 32)[0], reference.pixel(32, 32)[0])

    def test_authored_shutter_preserves_pinhole_sampling(self):
        closed_doc = scene()
        # Slanted edges cross the visibility lattice at different subpixel phases.
        closed_doc["nodes"][-1]["rotation"] = [0, 0, 0.258819, 0.965926]
        closed_doc["render"]["motion_blur"] = {"shutter": 0}
        open_doc = json.loads(json.dumps(closed_doc))
        open_doc["render"]["motion_blur"] = {"shutter": 1}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            reference, actual = list(pool.map(
                lambda item: self.render(item[0], item[1], at=1),
                (("closed-shutter", closed_doc), ("open-shutter", open_doc)),
            ))
        for name in ("open-shutter", "closed-shutter"):
            timings = json.loads((self.root / f"{name}.png.timings.json").read_text())
            self.assertEqual(timings["render_settings"]["samples"], 8)
            self.assertEqual(timings["samples"][0]["sample_count"], 8, name)
        self.assert_same(reference, actual)

    def test_starter_geometry_survives_retention_and_denoising(self):
        starter = Path(__file__).resolve().parents[3] / "examples" / "first-scene.json"
        binary = os.environ.get("VORK_BIN", "vork")
        retained = self.root / "retained.png"
        retained_denoised = self.root / "retained-denoised.png"
        denoised = self.root / "denoised.png"
        requests = [
            {"op": "open", "scene": str(starter)},
            {"op": "render", "profile": "std/previs", "out": str(retained),
             "set": {"resolution": "320x180", "samples": 2}},
            {"op": "render", "profile": "std/previs", "out": str(retained_denoised),
             "set": {"resolution": "320x180", "samples": 2, "denoise": True}},
            {"op": "close"},
        ]
        output = _check_output_vork(
            [binary, "session"], text=True,
            input="".join(json.dumps(request) + "\n" for request in requests),
        )
        replies = [json.loads(line) for line in output.splitlines()]
        self.assertEqual(len(replies), len(requests))
        for reply in replies:
            self.assertTrue(reply["ok"], reply)
        _run_vork(
            [binary, "render", str(starter), "--profile", "std/previs",
             "--set", "resolution=320x180", "--set", "samples=2",
             "--set", "denoise=true", "--out", str(denoised)], check=True,
        )
        for path in (retained, retained_denoised, denoised):
            with self.subTest(mode=path.stem):
                image = read_png(path)
                # The camera targets the sphere. Display dithering can vary a
                # flat background by two codes across the frame.
                self.assertGreater(image.pixel(160, 90)[0] - image.pixel(0, 0)[0], 12)

    def test_standalone_raster_profiles_draw_starter_sphere(self):
        starter = Path(__file__).resolve().parents[3] / "examples" / "first-scene.json"

        def render_profile(profile):
            output = self.root / f"starter-{profile}.png"
            _run_vork(
                [os.environ.get("VORK_BIN", "vork"), "render", str(starter),
                 "--profile", f"std/{profile}", "--set", "resolution=160x90",
                 "--set", "samples=2", "--set", "denoise=false", "--out", str(output)],
                check=True,
            )
            return profile, output

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            rendered = list(pool.map(render_profile, ("previs", "final")))
        for profile, output in rendered:
            with self.subTest(profile=profile):
                image = read_png(output)
                # The camera targets the sphere. Compare two patches so
                # display dithering cannot pass for foreground coverage.
                center = image.crop_channel(1, (76, 41, 84, 49))
                sky = image.crop_channel(1, (4, 4, 12, 12))
                self.assertGreater(sum(center) - sum(sky), 12 * 64)

    def test_uniform_grey_is_independent_of_object_identity(self):
        document = scene()
        subject = document["nodes"][-1]
        subject["translation"] = [-0.5, 0, 0]
        document["nodes"].append({**subject, "name": "other", "translation": [0.5, 0, 0]})
        image = self.render("uniform-grey", document)
        left, right = image.pixel(21, 32), image.pixel(42, 32)
        self.assertEqual(left[3], 255)
        self.assertEqual(right[3], 255)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(left, right)), 1)


def _run_parallel():
    loader = unittest.defaultTestLoader
    names = loader.getTestCaseNames(ClayPictures)
    if os.environ.get("VORK_CLAY_OUTPUT_DIR") or len(names) <= 1:
        unittest.main()
        return
    # Keep total lavapipe threads within one CI job's 8-thread budget.
    budget = max(1, int(os.environ.get("LP_NUM_THREADS", "8")))
    os.environ["LP_NUM_THREADS"] = str(max(1, budget // 4))
    verbosity = 2 if "-v" in sys.argv or "--verbose" in sys.argv else 1

    def run_one(name):
        suite = unittest.TestSuite([ClayPictures(name)])
        result = unittest.TestResult()
        suite.run(result)
        return name, result

    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for name, result in pool.map(run_one, names):
            status = "ok" if result.wasSuccessful() else "FAIL"
            if verbosity >= 2:
                print(f"{name} ... {status}", file=sys.stderr, flush=True)
            if not result.wasSuccessful():
                failed = True
                for _, tb in result.errors + result.failures:
                    print(tb, file=sys.stderr, flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    # Honor explicit unittest test-name filters via unittest.main(); parallelize full runs.
    if any(not arg.startswith("-") for arg in sys.argv[1:]):
        unittest.main()
    else:
        _run_parallel()
