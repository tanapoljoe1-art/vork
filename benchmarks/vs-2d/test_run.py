"""Regression tests for replay selection, failure reporting and binary identity."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run

PIN = "a" * 40


class ReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name).resolve()
        self.out = self.work / "evidence"
        self.scene = {
            "id": "slack-thread", "width": 1920, "height": 1080, "fps": 30,
            "frames": 930, "inputs": [], "engines": {},
        }
        self.suite = {"versions": {"vork": PIN, "fframes": PIN, "remotion": "4.0.548"},
                      "scenes": [self.scene]}

    def add_engine(self, engine, version=None):
        program = self.work / engine
        if version:
            program.write_text(f"#!/bin/sh\nprintf '%s\\n' '{version}'\n")
            program.chmod(0o755)
        self.scene["engines"][engine] = {
            "encoder": "libx264", "command": [str(program), "{out}"],
        }
        return program

    def replay(self, *args, statuses=("ok",) * 4):
        (self.work / "suite.json").write_text(json.dumps(self.suite))
        output = StringIO()
        rows = [{"scene": self.scene["id"], "engine": "remotion", "repetition": i,
                 "status": status, "wall_seconds": 2.0} for i, status in enumerate(statuses)]
        with (patch.object(sys, "argv", ["run.py", str(self.work), str(self.out), *args]),
              patch.object(run, "machine", return_value={}),
              patch.object(run, "trial", side_effect=rows) as trial,
              redirect_stdout(output), redirect_stderr(output)):
            status = run.main()
        evidence = json.loads((self.out / "trials.json").read_text()) if (self.out / "trials.json").exists() else {}
        return status, output.getvalue(), evidence, trial

    def test_failed_and_invalid_trials_make_cell_fail(self):
        self.add_engine("remotion")
        status, output, evidence, _ = self.replay(
            statuses=("timeout", "failed", "mismatched_output", "uniform_review_frame"))
        self.assertEqual(status, 1)
        self.assertIn("slack-thread remotion: FAILED", output)
        for name in ("timeout", "failed", "mismatched_output", "uniform_review_frame"):
            self.assertIn(name, output.split("slack-thread remotion: FAILED")[-1])
        self.assertEqual(len(evidence["trials"]), 4)

    def test_sweep_repeats_fast_configs_and_keeps_failed_configs_in_evidence(self):
        self.add_engine("remotion")

        def report_trial(scene, engine, _spec, _workspace, _out, repetition, _timeout, *, configuration):
            return {
                "scene": scene["id"], "engine": engine, "repetition": repetition,
                "configuration": configuration,
                "status": "failed" if configuration == "angle-egl-2-h264_nvenc" else "ok",
                "wall_seconds": ([20.0, 1.0, 1.2, 1.1][repetition]
                                 if configuration == "vulkan-2-h264_nvenc" else 2.0),
            }

        (self.work / "suite.json").write_text(json.dumps(self.suite))
        with (patch.object(sys, "argv", ["run.py", str(self.work), str(self.out), "--sweep"]),
              patch.object(run, "machine", return_value={}),
              patch.object(run.platform, "system", return_value="Linux"),
              patch.object(run.os, "sched_getaffinity", return_value={0, 1}, create=True),
              patch.object(run, "trial", side_effect=report_trial),
              redirect_stdout(StringIO())):
            self.assertEqual(run.main(), 0)

        evidence = json.loads((self.out / "trials.json").read_text())
        self.assertEqual(evidence["failed_cells"], [])
        trials = evidence["trials"]
        for configuration in ("vulkan-2-h264_nvenc", "default-auto-libx264"):
            self.assertCountEqual([row["repetition"] for row in trials
                                   if row["configuration"] == configuration], range(4))
        self.assertEqual([(row["repetition"], row["status"]) for row in trials
                          if row["configuration"] == "angle-egl-2-h264_nvenc"],
                         [(0, "failed"), (1, "failed"), (2, "failed")])

    def test_each_export_checks_declared_frame_content(self):
        self.add_engine("remotion")
        spec = self.scene["engines"]["remotion"]
        fixture = self.work / "sample.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                        "color=c=0x29334a:s=16x16:r=30", "-frames:v", "1",
                        "-c:v", "libx264", "-threads", "1", fixture], check=True)
        self.out.mkdir()
        scene = dict(self.scene, id="renamed", width=16, height=16, frames=1,
                     review={"content": "solid", "rgb": [41, 51, 74], "codec_tolerance": 4})

        def export(command, *_args):
            Path(command[-1]).write_bytes(fixture.read_bytes())
            return 0.1, 0, {}

        with patch.object(run, "export", side_effect=export):
            for repetition in (0, 1, 2, 3):
                row = run.trial(scene, "remotion", spec, self.work, self.out, repetition, 10)
                self.assertEqual(row["status"], "ok", row)
            self.assertEqual(list(self.out.glob("*.png")), [self.out / "renamed-remotion.png"])
            scene["review"]["rgb"] = [255, 0, 0]
            row = run.trial(scene, "remotion", spec, self.work, self.out, 2, 10)
            self.assertEqual(row["status"], "unexpected_review_frame_color", row)
            scene["review"] = {"content": "nonuniform"}
            row = run.trial(scene, "remotion", spec, self.work, self.out, 3, 10)
            self.assertEqual(row["status"], "uniform_review_frame", row)

    def test_hyperframes_caps_worker_candidates_before_deduplicating(self):
        self.add_engine("hyperframes")
        spec = self.scene["engines"]["hyperframes"]
        for cpus, counts in ((1, [1]), (10, [1, 5, 10]), (40, [1, 20, 24]), (64, [1, 24])):
            with self.subTest(cpus=cpus):
                configs = list(run.configurations("hyperframes", spec, cpus, sweep=True))
                self.assertEqual(len(configs), 6 * (len(counts) + 1))
                for backend in ("auto", "gpu", "software"):
                    software = [(name, variant["command"]) for name, variant in configs
                                if name.startswith(f"{backend}-") and name.endswith("-libx264")]
                    self.assertEqual([name for name, _ in software],
                                     [f"{backend}-{count}-libx264" for count in ["auto", *counts]])
                    self.assertNotIn("--workers", software[0][1])
                    self.assertEqual([int(command[command.index("--workers") + 1])
                                      for _, command in software[1:]], counts)

    def test_hyperframes_receipt_records_capture_workers_even_when_export_fails(self):
        self.add_engine("hyperframes")
        spec = self.scene["engines"]["hyperframes"]
        self.out.mkdir()
        for log_text, expected in (
            ("30fps · auto workers (8 cores usable)\n", None),
            ("25%  Streaming frame 1/930 (3 workers)\n", 3),
            ("25%  Capturing frame 1/930 (4 workers)\n30%  Capturing frame 20/930\n", 1),
        ):
            with self.subTest(log_text=log_text):
                def failed_export(_command, _cwd, log, _samples, _timeout):
                    log.write_text(log_text)
                    return 1.0, 7, {}

                with patch.object(run, "export", side_effect=failed_export):
                    row = run.trial(self.scene, "hyperframes", spec, self.work, self.out, 0, 60)
                self.assertEqual(row["status"], "failed")
                self.assertEqual(row["capture_workers"], expected)

    def test_requested_unprepared_engine_fails(self):
        self.add_engine("remotion")
        status, output, evidence, trial = self.replay("--engine", "fframes")
        self.assertEqual(status, 1)
        self.assertIn("slack-thread fframes: FAILED (not prepared)", output)
        self.assertEqual(evidence["trials"], [])
        trial.assert_not_called()

    def test_direct_browser_selection_skips_encoder_control(self):
        self.add_engine("remotion")
        self.suite["scenes"].append(dict(self.scene, id="encoder-control", engines={
            "vork": {"encoder": "h264_nvenc", "command": ["vork", "{out}"]},
        }))
        status, output, evidence, trial = self.replay("--engine", "remotion")
        self.assertEqual(status, 0, output)
        self.assertEqual(evidence["failed_cells"], [])
        self.assertEqual(trial.call_count, 4)

    def test_prepare_reads_review_beside_an_authored_scene(self):
        import prepare

        repo = self.work / "repo"
        repo.mkdir()
        scene = repo / "flat.json"
        fixture = prepare.INPUTS / "encoder-control" / "scene.json"
        scene.write_bytes(fixture.read_bytes())
        scene.with_suffix(".review.json").write_text(
            json.dumps({"content": "solid", "rgb": [41, 51, 74], "codec_tolerance": 4})
        )
        with patch.dict(prepare.REAL, {"flat": "flat.json"}):
            cell = prepare.prepare("flat", repo, self.work, ["vork"])
        self.assertEqual(cell["review"], {"content": "solid", "rgb": [41, 51, 74], "codec_tolerance": 4})
        self.assertEqual(list(cell["engines"]), ["vork"])

    def test_wrapper_prepares_and_runs_only_selected_engine(self):
        # Stand in for browser installation and bundling. The real preparation
        # and runner still build and execute the schedule against this fixture.
        scripts = self.work / "bin"
        scripts.mkdir()
        for name, script in {
            "npm": """mkdir -p node_modules/.bin
printf '#!/bin/sh\n[ \"$1\" = browser ] || exit 7\ntouch remotion-browser-ready\n' > node_modules/.bin/remotion
printf '#!/bin/sh\nexit 99\n' > node_modules/.bin/browsers
chmod +x node_modules/.bin/remotion node_modules/.bin/browsers
""",
            "ffmpeg": "echo 'ffmpeg test stub'\n",
            "nvidia-smi": "exit 0\n",
            "node": "exit 0\n",
            "uv": """while [ \"$1\" != python ]; do shift; done
shift
exec \"$VS2D_TEST_PYTHON\" \"$@\"
""",
        }.items():
            program = scripts / name
            program.write_text("#!/bin/sh\nset -eu\n" + script)
            program.chmod(0o755)

        repo = self.work / "repo"
        repo.mkdir()
        work = self.work / "wrapper"
        env = dict(os.environ, PATH=f"{scripts}{os.pathsep}{os.environ['PATH']}",
                   VS2D_TEST_PYTHON=sys.executable)
        env.pop("GPU_TEST_CACHE_ERROR", None)
        result = subprocess.run([
            "bash", str(Path(run.__file__).with_name("run.sh")), str(repo), str(work),
            "--scene", "ferry-ridership", "--scene", "encoder-control", "--engine", "remotion",
        ], env=env, text=True, capture_output=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertTrue((work / "remotion-browser-ready").is_file())
        suite = json.loads((work / "prepared/suite.json").read_text())
        scheduled = {(scene["id"], engine) for scene in suite["scenes"] for engine in scene["engines"]}
        self.assertEqual(scheduled, {("ferry-ridership", "remotion")})
        self.assertNotIn("ffmpeg", suite["versions"])
        evidence = json.loads((work / "evidence/trials.json").read_text())
        self.assertEqual([(row["scene"], row["engine"], row["exit_code"]) for row in evidence["trials"]],
                         [("ferry-ridership", "remotion", 7)] * 4)
        self.assertEqual([(row["scene"], row["engine"]) for row in evidence["failed_cells"]],
                         [("ferry-ridership", "remotion")])
        self.assertEqual(evidence["binaries"], [])

    def test_wrapper_runs_native_control_without_browser_installers(self):
        scripts = self.work / "bin"
        scripts.mkdir()
        pin = "b" * 40
        stream = {"width": 1920, "height": 1080, "avg_frame_rate": "30/1",
                  "nb_read_frames": "600", "codec_name": "h264", "pix_fmt": "yuv420p"}
        for name, script in {
            "npm": "echo 'browser installers unavailable' >&2\nexit 99\n",
            "node": "exit 99\n",
            "nvidia-smi": "exit 0\n",
            "uv": """while [ "$1" != python ]; do shift; done
shift
exec "$VS2D_TEST_PYTHON" "$@"
""",
            "vork": f"""if [ "$1" = --version ]; then
    echo 'vork test (commit {pin[:12]}; API v2)'
else
    [ "$1" = render ] && [ -f "$2" ] && [ "$3" = --out ] || exit 7
    touch "$4"
fi
""",
            "ffprobe": f"echo '{json.dumps({'streams': [stream]})}'\n",
            "ffmpeg": """if [ "$1" = -version ]; then echo 'ffmpeg test stub'; exit; fi
case " $* " in
    *" -f rawvideo "*) printf '\\051\\063\\112'; exit;;
esac
for output do :; done
if [ "$output" != - ]; then touch "$output"; fi
for key in YMIN YMAX UMIN UMAX VMIN VMAX; do echo "lavfi.signalstats.$key=48"; done
""",
        }.items():
            program = scripts / name
            program.write_text("#!/bin/sh\nset -eu\n" + script)
            program.chmod(0o755)

        env = dict(os.environ, PATH=f"{scripts}{os.pathsep}{os.environ['PATH']}",
                   VS2D_TEST_PYTHON=sys.executable)
        for key in ("GPU_TEST_CACHE_ERROR", "FFRAMES_BENCH"):
            env.pop(key, None)
        for engines, expected in (([], {"vork", "ffmpeg"}),
                                  (["vork"], {"vork"}),
                                  (["vork", "remotion", "hyperframes"], {"vork"})):
            with self.subTest(engines=engines):
                args = [arg for engine in engines for arg in ("--engine", engine)]
                work = self.work / ("-".join(engines) or "default")
                result = subprocess.run([
                    "bash", str(Path(run.__file__).with_name("run.sh")), str(self.work), str(work),
                    "--scene", "encoder-control", "--vork-commit", pin, *args,
                ], env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                evidence = json.loads((work / "evidence/trials.json").read_text())
                self.assertCountEqual([(row["engine"], row["status"]) for row in evidence["trials"]],
                                      [(engine, "ok") for engine in expected for _ in range(4)])

    def test_failed_export_returns_nonzero_from_cli(self):
        self.add_engine("remotion")
        self.scene["engines"]["remotion"]["command"] = [sys.executable, "-c", "raise SystemExit(7)"]
        (self.work / "suite.json").write_text(json.dumps(self.suite))
        result = subprocess.run([
            sys.executable, run.__file__, str(self.work), str(self.out),
        ], text=True, capture_output=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("slack-thread remotion: FAILED", result.stdout)
        evidence = json.loads((self.out / "trials.json").read_text())
        self.assertEqual([row["exit_code"] for row in evidence["trials"]], [7] * 4)

    def test_short_local_commit_and_explicit_replay_pin(self):
        commit = "b" * 40
        self.add_engine("vork", f"vork dev (commit {commit[:12]}; API v2)")
        status, _, evidence, trial = self.replay("--vork-commit", commit)
        self.assertEqual(status, 0)
        self.assertEqual(evidence["versions"]["vork"], commit)
        self.assertEqual(evidence["binaries"][0]["commit"], commit[:12])
        self.assertEqual(trial.call_count, 4)

    def test_slow_version_probe_finishes_before_export(self):
        program = self.add_engine("vork", f"vork dev (commit {PIN}; API v2)")
        program.write_text(program.read_text().replace("printf", "sleep 4\nprintf"))
        identity, error = run.binary_identity("vork", str(program), self.work, PIN)
        self.assertIsNone(error)
        self.assertEqual(identity["commit"], PIN)

    def test_manifest_identifies_binary_built_for_another_store_entry(self):
        program = self.add_engine("vork", "vork dev")
        entry = ["file", 0o555, hashlib.sha256(program.read_bytes()).hexdigest()]
        manifest = {"inputs": {"commit": "b" * 40, "built_commit": PIN}, "files": {"vork": entry}}
        (self.work / "manifest.json").write_text(json.dumps(manifest))
        identity, error = run.binary_identity("vork", str(program), self.work, PIN)
        self.assertIsNone(error)
        self.assertEqual(identity["commit"], PIN)
        program.write_text(program.read_text() + "# replaced executable\n")
        self.assertIsNotNone(run.binary_identity("vork", str(program), self.work, PIN)[1])

    def test_linux_cpu_model_precedes_architecture(self):
        with (patch.object(run.platform, "system", return_value="Linux"),
              patch.object(run.platform, "processor", return_value="x86_64"),
              patch.object(Path, "read_text", return_value="model name\t: Test CPU") as read):
            self.assertEqual(run.cpu_model(), "Test CPU")
            read.return_value = "processor: 0"
            self.assertEqual(run.cpu_model(), "x86_64")
            read.side_effect = FileNotFoundError()
            self.assertEqual(run.cpu_model(), "x86_64")

    def test_vork_mismatch_is_refused(self):
        program = self.add_engine("vork", f"vork 0.8.0-dev (commit {'b' * 40}; API v2)")
        status, output, evidence, trial = self.replay()
        self.assertEqual(status, 1)
        self.assertIn("slack-thread vork: FAILED", output)
        self.assertIn(PIN, output)
        self.assertEqual(evidence["binaries"][0]["sha256"], hashlib.sha256(program.read_bytes()).hexdigest())
        trial.assert_not_called()

    def test_fframes_without_build_identity_is_refused(self):
        self.add_engine("fframes", "vork-suite")
        status, output, _, trial = self.replay()
        self.assertEqual(status, 1)
        self.assertIn("slack-thread fframes: FAILED", output)
        trial.assert_not_called()

    def test_matching_native_binary_is_recorded_and_used(self):
        version = f"vork-suite (fframes commit {PIN})"
        program = self.add_engine("fframes", version)
        link = self.work / "adapter"
        link.symlink_to(program)
        self.scene["engines"]["fframes"]["command"][0] = "{work}/adapter"
        status, _, evidence, trial = self.replay()
        self.assertEqual(status, 0)
        self.assertEqual(evidence["binaries"][0], {
            "engine": "fframes", "path": str(program), "version": version, "commit": PIN,
            "sha256": hashlib.sha256(program.read_bytes()).hexdigest(),
        })
        self.assertEqual(trial.call_args.args[2]["command"][0], str(program))
        self.assertEqual(trial.call_count, 4)

    def test_sampler_selection_and_separate_adapter_samples(self):
        with (patch.object(run.platform, "system", return_value="Darwin"),
              patch.object(run.shutil, "which", return_value="/tools/nvidia-smi")):
            backend, command = run.sample_command()
            self.assertEqual(backend, "metal")
            self.assertEqual(command[0], "/usr/sbin/ioreg")
        path = self.work / "samples"
        path.write_text("timestamp-1, GPU-a, 0, 0, 0\n"
                        "timestamp-1, GPU-b, 99, 60, 2\n"
                        "timestamp-2, GPU-b, 98, 61, [N/A]\n")
        receipt = run.load_samples(path, "nvidia")
        self.assertEqual(receipt["gpu_pct"], [])
        self.assertIsNone(receipt["render_adapter"])
        self.assertEqual(receipt["adapters"]["GPU-a"], [
            {"timestamp": "timestamp-1", "gpu_pct": 0, "encoder_pct": 0, "decoder_pct": 0},
        ])
        self.assertEqual(receipt["adapters"]["GPU-b"], [
            {"timestamp": "timestamp-1", "gpu_pct": 99, "encoder_pct": 60, "decoder_pct": 2},
            {"timestamp": "timestamp-2", "gpu_pct": 98, "encoder_pct": 61},
        ])



if __name__ == "__main__":
    unittest.main()
