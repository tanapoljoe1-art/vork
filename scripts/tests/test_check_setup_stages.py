import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from test_support import write_executable

check = runpy.run_path(str(SCRIPTS / "check-setup-stages"))["check"]

ZERO_CENSUS = {
    "accepted": 0,
    "prepared": 0,
    "cutout": 0,
    "lit_resume": 0,
    "walk_exit": 0,
    "opaque_endpoint": 0,
    "surface_queue_peak": 0,
}


def run_fake_vork(stderr_lines, surface_census=True):
    with tempfile.TemporaryDirectory() as directory:
        worker = Path(directory) / "vork"
        body = "#!/bin/sh\ncat <<'EOF' >&2\n" + "\n".join(stderr_lines) + "\nEOF\n"
        write_executable(worker, body)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = check(worker, "scene.json", [], {}, surface_census=surface_census)
        return status, stderr.getvalue()


class SetupStagesTest(unittest.TestCase):
    def test_unavailable_feedback_fails_qualification_without_a_miss(self):
        status, stderr = run_fake_vork([
            "vork fixed stage hit: one pipeline",
            "vork fixed stage unsupported: another pipeline",
        ], surface_census=False)
        self.assertEqual(status, 1)
        self.assertIn("qualification unsupported for another pipeline", stderr)
        self.assertIn("0 distinct missed stages", stderr)

    def test_independent_queue_counts_detect_a_missing_preparation(self):
        census = {**ZERO_CENSUS, "prepared": 5, "accepted": 3, "cutout": 2, "surface_queue_peak": 5}
        for actual, expected in [(5, 0), (4, 1)]:
            status, _ = run_fake_vork([
                "vork fixed stage hit: Surface",
                f"path stage profile sample=0 tile=0 round=0 mode=0 items={actual} gpu_ms=0.1",
                f"surface-census {json.dumps(census)}",
            ])
            self.assertEqual(status, expected)

    def test_zero_valued_complete_surface_census_reconciles(self):
        status, _ = run_fake_vork([
            "vork fixed stage hit: Surface",
            "path stage profile sample=0 tile=0 round=0 mode=0 items=0 gpu_ms=0.1",
            f"surface-census {json.dumps(ZERO_CENSUS)}",
        ])
        self.assertEqual(status, 0)

    def test_missing_surface_census_fields_fail(self):
        for payload in ["{}", *(json.dumps({k: v for k, v in ZERO_CENSUS.items() if k != drop}) for drop in ZERO_CENSUS)]:
            with self.subTest(payload=payload):
                status, _ = run_fake_vork([
                    "vork fixed stage hit: Surface",
                    "path stage profile sample=0 tile=0 round=0 mode=0 items=0 gpu_ms=0.1",
                    f"surface-census {payload}",
                ])
                self.assertEqual(status, 1)

        incomplete = {k: v for k, v in ZERO_CENSUS.items() if k != "cutout"}
        status, _ = run_fake_vork([
            "vork fixed stage hit: Surface",
            "path stage profile sample=0 tile=0 round=0 mode=0 items=0 gpu_ms=0.1",
            f"surface-census {json.dumps(ZERO_CENSUS)}",
            f"surface-census {json.dumps(incomplete)}",
        ])
        self.assertEqual(status, 1)

    def test_invalid_surface_census_values_and_json_fail(self):
        bad_payloads = [
            "{",
            "[]",
            "0",
            json.dumps({**ZERO_CENSUS, "accepted": True}),
            json.dumps({**ZERO_CENSUS, "accepted": False}),
            json.dumps({**ZERO_CENSUS, "accepted": -1}),
            json.dumps({**ZERO_CENSUS, "accepted": 1.0}),
            json.dumps({**ZERO_CENSUS, "accepted": "0"}),
            json.dumps({**ZERO_CENSUS, "accepted": None}),
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                status, _ = run_fake_vork([
                    "vork fixed stage hit: Surface",
                    "path stage profile sample=0 tile=0 round=0 mode=0 items=0 gpu_ms=0.1",
                    f"surface-census {payload}",
                ])
                self.assertEqual(status, 1)

    def test_malformed_path_stage_profile_line_fails(self):
        for bad_line in [
            "path stage profile garbage",
            "path stage profile sample=0 tile=0 round=0 mode=0 items=-1 gpu_ms=0.1",
            "path stage profile mode=0 items=0",
        ]:
            with self.subTest(bad_line=bad_line):
                status, _ = run_fake_vork([
                    "vork fixed stage hit: Surface",
                    "path stage profile sample=0 tile=0 round=0 mode=0 items=0 gpu_ms=0.1",
                    bad_line,
                    f"surface-census {json.dumps(ZERO_CENSUS)}",
                ])
                self.assertEqual(status, 1)

    def test_missing_surface_queue_mode_fails(self):
        for payload in ["{}", json.dumps(ZERO_CENSUS)]:
            with self.subTest(payload=payload):
                status, _ = run_fake_vork([
                    "vork fixed stage hit: Surface",
                    "path stage profile sample=0 tile=0 round=0 mode=7 items=0 gpu_ms=0.1",
                    f"surface-census {payload}",
                ])
                self.assertEqual(status, 1)

    def test_walk_exit_and_opaque_endpoint_queue_reconciliation(self):
        walk_census = {**ZERO_CENSUS, "accepted": 3, "cutout": 2, "walk_exit": 2, "prepared": 7, "surface_queue_peak": 5}
        status, _ = run_fake_vork([
            "vork fixed stage hit: Surface",
            "path stage profile sample=0 tile=0 round=0 mode=0 items=5 gpu_ms=0.1",
            f"surface-census {json.dumps(walk_census)}",
        ])
        self.assertEqual(status, 1)

        status, _ = run_fake_vork([
            "vork fixed stage hit: Surface",
            "path stage profile sample=0 tile=0 round=0 mode=0 items=5 gpu_ms=0.1",
            "path stage profile sample=0 tile=0 round=0 mode=19 items=2 gpu_ms=0.1",
            f"surface-census {json.dumps(walk_census)}",
        ])
        self.assertEqual(status, 0)

        endpoint_census = {**ZERO_CENSUS, "accepted": 5, "prepared": 5, "opaque_endpoint": 3, "surface_queue_peak": 5}
        status, _ = run_fake_vork([
            "vork fixed stage hit: Surface",
            "path stage profile sample=0 tile=0 round=0 mode=0 items=5 gpu_ms=0.1",
            f"surface-census {json.dumps(endpoint_census)}",
        ])
        self.assertEqual(status, 1)

        status, _ = run_fake_vork([
            "vork fixed stage hit: Surface",
            "path stage profile sample=0 tile=0 round=0 mode=0 items=5 gpu_ms=0.1",
            "path stage profile sample=0 tile=0 round=0 mode=27 items=3 gpu_ms=0.1",
            f"surface-census {json.dumps(endpoint_census)}",
        ])
        self.assertEqual(status, 0)

        zero_endpoint = {**ZERO_CENSUS, "accepted": 5, "prepared": 5, "surface_queue_peak": 5}
        status, _ = run_fake_vork([
            "vork fixed stage hit: Surface",
            "path stage profile sample=0 tile=0 round=0 mode=0 items=5 gpu_ms=0.1",
            "path stage profile sample=0 tile=0 round=0 mode=27 items=3 gpu_ms=0.1",
            f"surface-census {json.dumps(zero_endpoint)}",
        ])
        self.assertEqual(status, 1)
