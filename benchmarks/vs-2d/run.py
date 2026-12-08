#!/usr/bin/env python3
"""Time prepared 2D exports and preserve individual trials and review frames."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
from statistics import median
import subprocess
import threading
import time
from fractions import Fraction

from scenes import ENCODER_CONTROLS, applicable_engines

HYPERFRAMES_MAX_WORKERS = 24


def probe(path):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames,bit_rate:stream_tags=encoder",
        "-of", "json", path,
    ], check=True, capture_output=True, text=True)
    if result.stderr:
        raise ValueError(result.stderr.strip())
    data = json.loads(result.stdout)
    return data["streams"][0]


UTILISATION_FIELDS = ("gpu_pct", "encoder_pct", "decoder_pct")


def sample_command():
    if platform.system() == "Darwin":
        return "metal", ["/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"]
    if shutil.which("nvidia-smi"):
        return "nvidia", [
            "nvidia-smi", "--query-gpu=timestamp,uuid,utilization.gpu,utilization.encoder,utilization.decoder",
            "--format=csv,noheader,nounits", "--loop-ms=100",
        ]
    return None, []


def load_samples(path, backend):
    adapters = {}
    raw = path.read_text(errors="replace")
    for row in csv.reader(raw.splitlines()):
        if backend == "metal" and len(row) == 2:
            timestamp, load = row
            adapter = "apple-integrated"
            values = {"gpu_pct": float(load)}
        elif backend == "nvidia" and len(row) == 5 and row[1].strip().startswith("GPU-"):
            timestamp, adapter = (value.strip() for value in row[:2])
            values = {}
            for field, value in zip(UTILISATION_FIELDS, row[2:]):
                value = value.strip()
                if value.isdigit():
                    values[field] = int(value)
        else:
            continue
        adapters.setdefault(adapter, []).append(dict(timestamp=timestamp, **values))
    # The renderer has not named an adapter. Summarize a single observed device
    # as host telemetry only and keep multiple devices' measurements separate.
    single = next(iter(adapters.values())) if len(adapters) == 1 else ()
    return {**{field: [row[field] for row in single if field in row] for field in UTILISATION_FIELDS},
            "backend": backend, "adapters": adapters, "render_adapter": None}


def sample_metal(command, stop, output):
    while not stop.is_set():
        sampled_at = time.monotonic()
        reading = command_output(command)
        if reading and not stop.is_set():
            value = re.search(r'"Device Utilization %"\s*=\s*([0-9.]+)', reading)
            if value:
                print(f"{time.time_ns()},{value[1]}", file=output, flush=True)
        stop.wait(max(0, 0.1 - (time.monotonic() - sampled_at)))


def export(command, cwd, log_path, samples_path, timeout):
    backend, sampler_cmd = sample_command()
    env = dict(os.environ, LC_ALL="C")
    with log_path.open("w") as log, samples_path.open("w") as samples:
        sampler = None
        metal = None
        stop = threading.Event()
        if backend == "metal":
            metal = threading.Thread(target=sample_metal, args=(sampler_cmd, stop, samples))
            metal.start()
        elif backend == "nvidia":
            sampler = subprocess.Popen(sampler_cmd, stdout=samples, stderr=samples, env=env)
        start = time.monotonic()
        try:
            with subprocess.Popen(command, cwd=cwd, stdout=log, stderr=log, env=env,
                                  process_group=0) as process:
                try:
                    code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    code = None
        finally:
            seconds = time.monotonic() - start
            if metal:
                stop.set()
                metal.join()
            if sampler:
                if sampler.poll() is None:
                    sampler.send_signal(signal.SIGINT)
                try:
                    sampler.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    sampler.kill()
                    sampler.wait()
    return seconds, code, load_samples(samples_path, backend)


def command_output(command, timeout=3):
    try:
        return subprocess.check_output(command, stderr=subprocess.DEVNULL, text=True, timeout=timeout).strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def cpu_model():
    if platform.system() == "Darwin":
        return command_output(["sysctl", "-n", "machdep.cpu.brand_string"])
    if platform.system() == "Linux":
        try:
            lines = Path("/proc/cpuinfo").read_text().splitlines()
        except OSError:
            lines = []
        for line in lines:
            key, _, value = line.partition(":")
            if key.strip() == "model name" and value.strip():
                return value.strip()
    return platform.processor()


def machine():
    return {
        "os": platform.platform(),
        "node": command_output(["node", "--version"]),
        "hyperframes_chrome": command_output([os.environ["HYPERFRAMES_BROWSER_PATH"], "--version"])
        if "HYPERFRAMES_BROWSER_PATH" in os.environ else None,
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "cpu": cpu_model(),
        "gpu_driver": command_output([
            "nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
        "ffmpeg": (command_output(["ffmpeg", "-version"]) or "").splitlines()[:1],
        "vork_cache_state": os.getenv("GPU_TEST_CACHE_STATE", os.getenv("VS2D_VORK_CACHE_STATE")),
        "sampler": sample_command()[1],
    }


def input_digest(workspace, paths):
    digest = hashlib.sha256()
    for relative in sorted(set(paths)):
        digest.update(relative.encode() + b"\0")
        digest.update(hashlib.sha256((workspace / relative).read_bytes()).digest())
    return digest.hexdigest()


def configurations(engine, spec, cpus, sweep):
    if not sweep or engine not in {"remotion", "hyperframes", "fframes"}:
        yield "baseline", spec
        return

    mac = platform.system() == "Darwin"
    hardware = "h264_videotoolbox" if mac else "h264_nvenc"
    command = spec["command"]
    if engine == "remotion":
        base = [arg for arg in command if not arg.startswith("--hardware-acceleration=")]
        backends = ["default", "angle"] if mac else ["default", "angle-egl", "vulkan", "angle"]
        for backend in backends:
            graphics = [] if backend == "default" else [f"--gl={backend}"]
            for workers in ["auto", *range(1, cpus + 1)]:
                concurrency = [] if workers == "auto" else [f"--concurrency={workers}"]
                for encoder in ["libx264", hardware]:
                    encode = [] if encoder == "libx264" else ["--hardware-acceleration=required"]
                    yield f"{backend}-{workers}-{encoder}", dict(
                        spec, command=base + graphics + concurrency + encode, encoder=encoder
                    )
                if workers in ("auto", cpus):
                    yield f"{backend}-{workers}-libx264-ultrafast", dict(
                        spec, command=base + graphics + concurrency + ["--x264-preset=ultrafast"],
                        encoder="libx264",
                    )
        if not mac and cpus >= 2:
            yield "chrome-for-testing-angle-egl-2-libx264", dict(
                spec, command=base + ["--chrome-mode=chrome-for-testing", "--gl=angle-egl",
                                      "--concurrency=2"], encoder="libx264",
            )
    elif engine == "hyperframes":
        base = [arg for arg in command if arg != "--gpu"]
        worker_counts = sorted({
            min(HYPERFRAMES_MAX_WORKERS, count) for count in (1, max(1, cpus // 2), cpus)
        })
        for backend, graphics in [
            ("auto", []), ("gpu", ["--browser-gpu"]), ("software", ["--no-browser-gpu"]),
        ]:
            for workers in ["auto", *worker_counts]:
                concurrency = [] if workers == "auto" else ["--workers", str(workers)]
                for encoder in ["libx264", hardware]:
                    encode = [] if encoder == "libx264" else ["--gpu"]
                    yield f"{backend}-{workers}-{encoder}", dict(
                        spec, command=base + graphics + concurrency + encode, encoder=encoder
                    )
    else:
        for encoder in ["libx264", hardware]:
            yield f"cpu-all-{encoder}", dict(
                spec, command=command + ["cpu", "max", encoder], encoder=encoder
            )
            for contexts in ["max", *range(1, max(1, cpus // 3) + 1)]:
                yield f"skia-{contexts}-{encoder}", dict(
                    spec, command=command + ["skia", str(contexts), encoder], encoder=encoder
                )


def finalists(configs, results, mac):
    """Keep the defaults and configurations with the fastest warm median."""
    hardware = "h264_videotoolbox" if mac else "h264_nvenc"
    always = {
        "baseline", "default-auto-libx264", "auto-auto-libx264", f"auto-auto-{hardware}",
        f"skia-max-{hardware if mac else 'libx264'}",
    }
    if mac:
        always.add(f"default-auto-{hardware}")
    best = {(engine, name) for engine, name, _ in configs if name in always}
    for engine in ("remotion", "hyperframes", "fframes"):
        successful = sorted(
            (median(row["wall_seconds"] for row in rows[1:]), name)
            for (candidate, name), rows in results.items()
            if candidate == engine and len(rows) == 3 and all(row["status"] == "ok" for row in rows)
        )
        for rank, (seconds, name) in enumerate(successful):
            if rank >= 3 and seconds > successful[0][0] * 1.05:
                break
            best.add((engine, name))
    return [config for config in configs if config[:2] in best]


def binary_identity(engine, executable, workspace, pin):
    executable = executable.replace("{work}", str(workspace))
    if "/" in executable:
        executable = str(workspace / executable)
    found = shutil.which(executable)
    identity = {"engine": engine, "path": None, "version": None, "commit": None, "sha256": None}
    if not found:
        return identity, f"executable {executable} unavailable, expected commit {pin}"
    path = Path(found).resolve()
    identity["path"] = str(path)
    try:
        with path.open("rb") as binary:
            identity["sha256"] = hashlib.file_digest(binary, "sha256").hexdigest()
    except OSError as error:
        return identity, f"cannot hash {path}: {error}"
    version = command_output([str(path), "--version"], timeout=30)
    identity["version"] = version
    if engine == "vork":
        match = re.match(r"vork\s+[^\n]*?\bcommit ([0-9a-f]{12,40})(?=[;)\s]|$)", version or "")
    else:
        match = re.fullmatch(r"vork-suite \(fframes commit ([0-9a-f]{40})\)", version or "")
    if match:
        identity["commit"] = match[1]
    manifest_path = path.with_name("manifest.json")
    if engine == "vork" and manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text())
            inputs = manifest.get("inputs", {})
            if "commit" in inputs:
                entry = manifest["files"]["vork"]
                built = inputs.get("built_commit", inputs["commit"])
                if (len(entry) != 3 or entry[0] != "file" or entry[2] != identity["sha256"]
                        or not re.fullmatch(r"[0-9a-f]{40}", built)
                        or (match and not built.startswith(match[1]))):
                    return identity, f"build manifest does not match {path}"
                identity["commit"] = built
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            return identity, f"invalid build manifest at {manifest_path}: {error}"
    commit = identity["commit"]
    if not commit or not re.fullmatch(r"[0-9a-f]{40}", pin) or not pin.startswith(commit):
        return identity, f"expected commit {pin}, got {version or 'no version'} from {path}"
    return identity, None


def save_evidence(out, data):
    temporary = out / "trials.tmp"
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(out / "trials.json")


def hyperframes_capture_workers(log):
    workers = None
    with log.open(errors="replace") as output:
        for line in output:
            # The pinned CLI omits the worker suffix in single-worker capture.
            progress = re.search(r"(?:Capturing|Streaming) frame \d+/\d+(?: \((\d+) workers\))?", line)
            if progress:
                workers = int(progress[1] or 1)
    return workers


def review_frame(scene, mp4, preview):
    frame = scene.get("review_frame", scene["frames"] // 2)
    select = f"select=eq(n\\,{frame})"
    base = ["ffmpeg", "-v", "error", "-i", mp4]
    stats = subprocess.check_output([
        *base, "-vf", f"{select},signalstats,metadata=mode=print:file=-",
        "-frames:v", "1", "-threads", "1",
        *([preview] if preview else ["-f", "null", "-"]),
    ], text=True)
    limits = dict(re.findall(r"lavfi\.signalstats\.([YUV](?:MIN|MAX))=(\d+)", stats))
    if len(limits) != 6 or (preview and not preview.is_file()):
        return "missing_review_frame", limits
    spread = max(int(limits[f"{channel}MAX"]) - int(limits[f"{channel}MIN"]) for channel in "YUV")
    criteria = scene.get("review", {"content": "nonuniform"})
    if criteria["content"] == "nonuniform":
        return ("ok" if spread else "uniform_review_frame"), limits
    if criteria["content"] != "solid" or len(criteria["rgb"]) != 3:
        raise ValueError("invalid review-frame criteria")
    average = subprocess.check_output([
        *base, "-vf", f"{select},scale=1:1:flags=area", "-frames:v", "1",
        "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    tolerance = criteria["codec_tolerance"]
    if (len(average) != 3 or spread > tolerance
            or any(abs(actual - expected) > tolerance for actual, expected in zip(average, criteria["rgb"]))):
        return "unexpected_review_frame_color", limits
    return "ok", limits


def trial(scene, engine, spec, workspace, out, repetition, timeout, configuration="baseline"):
    review_label = f"{scene['id']}-{engine}"
    if configuration != "baseline":
        review_label += f"-{configuration}"
    label = f"{review_label}-{repetition}"
    mp4 = out / f"{label}.mp4"
    command = [arg.replace("{out}", str(mp4)).replace("{work}", str(workspace))
               for arg in spec["command"]]
    log = out / f"{label}.log"
    samples = out / f"{label}.util.log"
    row = {
        "engine": engine,
        "configuration": configuration,
        "scene": scene["id"],
        "repetition": repetition,
        "encoder": spec["encoder"],
        "target_bitrate_bps": spec.get("target_bitrate_bps"),
        "command": spec["command"],
    }
    if engine == "hyperframes":
        row["capture_workers"] = None
    try:
        seconds, code, utilisation = export(command, workspace, log, samples, timeout)
        row.update(wall_seconds=seconds, exit_code=code, utilisation=utilisation)
        if engine == "hyperframes":
            row["capture_workers"] = hyperframes_capture_workers(log)
        if code is None:
            row["status"] = "timeout"
        elif code != 0:
            row["status"] = "failed"
        else:
            row["video"] = video = probe(mp4)
            actual = (video["width"], video["height"], Fraction(video["avg_frame_rate"]),
                      int(video["nb_read_frames"]), video["codec_name"])
            expected = (scene["width"], scene["height"], Fraction(scene["fps"]), scene["frames"], "h264")
            good = actual == expected and video["pix_fmt"] in {"yuv420p", "yuvj420p", "nv12"}
            row["status"] = "ok" if good else "mismatched_output"
            timing = mp4.with_suffix(".mp4.timings.json")
            if engine == "vork" and timing.is_file():
                row["vork_timings"] = json.loads(timing.read_text())
            if row["status"] == "ok":
                preview = out / f"{review_label}.png" if repetition == 1 else None
                row["status"], row["review_signal_range"] = review_frame(scene, mp4, preview)
    except (OSError, KeyError, ValueError, IndexError, ZeroDivisionError,
            subprocess.CalledProcessError) as error:
        row.update(status="failed", error=str(error))
    finally:
        mp4.unlink(missing_ok=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="prepared workspace with suite.json")
    parser.add_argument("out", type=Path, help="new evidence directory")
    parser.add_argument("--scene", action="append", help="run only named scenes")
    parser.add_argument("--engine", action="append", help="run only named engines")
    parser.add_argument("--sweep", action="store_true",
                        help="screen documented settings and repeat the fastest")
    parser.add_argument("--timeout", type=int, default=600, help="seconds per export")
    parser.add_argument("--vork-commit", help="expected full vork commit for this replay")
    args = parser.parse_args()
    workspace, out = args.workspace.resolve(), args.out.resolve()
    suite = json.loads((workspace / "suite.json").read_text())
    scenes = [row for row in suite["scenes"] if not args.scene or row["id"] in args.scene]
    if not scenes or (args.scene and set(args.scene) != {row["id"] for row in scenes}):
        parser.error("unknown scene")
    versions = suite["versions"]
    if args.vork_commit is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", args.vork_commit):
            parser.error("--vork-commit requires a full lowercase Git commit")
        versions["vork"] = args.vork_commit
    if args.engine and set(args.engine) - versions.keys():
        parser.error("unknown engine")
    schedule = []
    for scene in scenes:
        if args.sweep and not args.scene and scene["id"] in ENCODER_CONTROLS:
            continue
        if args.engine:
            selected = applicable_engines(scene["id"], dict.fromkeys(args.engine))
        else:
            selected = list(scene["engines"])
        if selected or (not args.engine and scene["id"] not in ENCODER_CONTROLS):
            schedule.append((scene, selected))
    if not schedule:
        parser.error("no selected engines apply to the selected scenes")
    if os.getenv("GPU_TEST_CACHE_ERROR"):
        parser.error("gpu-test reported a vork setup cache failure")
    out.mkdir()
    data = {
        "schema": 1, "started_utc": datetime.now(timezone.utc).isoformat(),
        "machine": machine(), "versions": versions, "binaries": [],
        "sweep": args.sweep, "scenes": {}, "trials": [], "failed_cells": [],
    }
    identities = {}
    summaries = []
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    mac = platform.system() == "Darwin"
    for scene, selected in schedule:
        scene_id = scene["id"]
        data["scenes"][scene_id] = {
            **{key: scene[key] for key in ("width", "height", "fps", "frames")},
            "input_sha256": input_digest(workspace, scene["inputs"]),
            "review_frame": scene.get("review_frame", scene["frames"] // 2),
            "review": scene.get("review", {"content": "nonuniform"}),
        }
        prepared = scene["engines"]
        problems = {}
        filtered = []
        for engine in selected:
            if engine not in prepared:
                problems[engine] = "not prepared"
                continue
            spec = prepared[engine]
            if engine in {"vork", "fframes"}:
                executable, *arguments = spec["command"]
                key = (engine, executable)
                if key not in identities:
                    identities[key] = binary_identity(engine, executable, workspace, versions[engine])
                    data["binaries"].append(identities[key][0])
                identity, problem = identities[key]
                if problem:
                    problems[engine] = problem
                    continue
                spec = dict(spec, command=[identity["path"], *arguments])
            filtered.extend((engine, configuration, variant)
                            for configuration, variant in configurations(engine, spec, cpus or 1, args.sweep))
        if not selected:
            selected = ["(no engine)"]
            problems[selected[0]] = "not prepared"

        results = {(engine, configuration): [] for engine, configuration, _ in filtered}
        for repetition in range(4):
            if repetition == 3 and args.sweep:
                filtered = finalists(filtered, results, mac)
            # Rotate the order so a warm run does not always follow the same engine.
            offset = repetition % max(1, len(filtered))
            for engine, configuration, spec in filtered[offset:] + filtered[:offset]:
                row = trial(scene, engine, spec, workspace, out, repetition, args.timeout,
                            configuration=configuration)
                results[engine, configuration].append(row)
                data["trials"].append(row)
                save_evidence(out, data)
                name = f"{engine} {configuration}" if args.sweep else engine
                print(scene_id, name, repetition, row["status"], row.get("wall_seconds"), flush=True)
        for engine in selected:
            complete = [
                (configuration, rows) for (name, configuration), rows in results.items()
                if name == engine and len(rows) == 4 and all(row["status"] == "ok" for row in rows)
            ]
            if not complete:
                reason = problems.get(engine)
                if not reason and not args.sweep:
                    rows = results.get((engine, "baseline"), [])
                    reason = ", ".join(f"trial {row['repetition']} {row['status']}"
                                       for row in rows if row["status"] != "ok")
                reason = reason or "no configuration completed all trials"
                data["failed_cells"].append({"scene": scene_id, "engine": engine, "reason": reason})
                summaries.append(f"{scene_id} {engine}: FAILED ({reason})")
            for configuration, rows in complete:
                name = f"{engine} {configuration}" if args.sweep else engine
                times = [row["wall_seconds"] for row in rows]
                summaries.append(f"{scene_id} {name}: first {times[0]:.3f}s, "
                                 f"warm {median(times[1:]):.3f}s [{min(times[1:]):.3f}–{max(times[1:]):.3f}]s")
    save_evidence(out, data)
    print("\n".join(summaries))
    return int(bool(data["failed_cells"]))


if __name__ == "__main__":
    raise SystemExit(main())
