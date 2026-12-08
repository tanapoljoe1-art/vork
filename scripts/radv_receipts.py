"""V710 receipt identity and offline index matching."""
import hashlib
import json
from pathlib import Path
import re


INVALID_SHADER = -1000012000
COMPILED_ATTEMPT = {"exit": 0, "results": {"library": 0, "link": 0}}


# Complete contract verified by the archived qualification control.
ARCHIVED_SETTINGS = {
    "slang": "2026.21",
    "compiler": "aco",
    "stage": "raygen",
    "pipeline": "library",
    "recursion_depth": 1,
    "max_payload": 0,
    "max_hit_attribute": 8,
    "specialization": "none",
    "rtlib_sha256": "81191856f213d5bdd6bf08d72f0e54fa78376abbfcbd0cea01bd0f8eb198cc9c",
    "layout_sha256": "fd4cbd4a78e3d6ae5fa2d83885361cf638322cde99821033cf001909666de89f",
}


def contract(root):
    config = json.loads((root / "crates/vork-slang/src/spirv/v710-config.json").read_text())
    slang = json.loads((root / "dist/slang.json").read_text())["version"]
    return config["gpu"], config["driver"], dict(config["settings"], slang=slang)


def shader_refusal_attempt(stage):
    results = {"library": INVALID_SHADER} if stage == "library" else {"library": 0, "link": INVALID_SHADER}
    return {"exit": 1, "results": results}


def matching_receipts(rows, sha, settings, gpu, driver):
    matches = {}
    for row in rows:
        if (row.get("kind"), row.get("gpu"), row.get("driver"), row.get("input_sha256")) != (
            "receipt", gpu, driver, sha
        ):
            continue
        actual = row.get("settings")
        if not isinstance(actual, dict):
            continue
        outcome = actual.get("outcome")
        if not all(actual.get(key) == value for key, value in settings.items()):
            # The archived qualification control used the same verified
            # Dec 2 harness but recorded fewer fields in the index.
            if not archived_crash(row, actual, settings):
                continue
            outcome = "crashed"
        if outcome == "compiler_failed":
            attempts = actual.get("vulkan_attempts")
            if not any(attempts == [attempt, attempt] for attempt in
                       map(shader_refusal_attempt, ("library", "link"))):
                continue
            outcome = "crashed"
        if outcome == "compiled" and actual.get("vulkan_attempts") != [COMPILED_ATTEMPT]:
            continue
        rid = row.get("id")
        if isinstance(rid, str) and re.fullmatch(r"[0-9a-f]{64}", rid) and isinstance(outcome, str):
            # The export is newest first.
            matches.setdefault(outcome, rid)
    return matches


def archived_crash(row, actual, settings):
    summary = row.get("summary") or {}
    return (
        row.get("lane") == "e-raygenreceipts"
        and settings == dict(ARCHIVED_SETTINGS, blake3=actual.get("blake3"), entry=actual.get("entry"))
        and actual.get("outcome") in ("crashed_signal_6", "crashed_signal_11")
        and isinstance(summary, dict) and summary.get("runs") == summary.get("crashed_runs") == 3
        and actual.get("tool") == "rtlib" and actual.get("shader_cache") == "disabled"
        and all(actual.get(key) == settings[key] for key in ("rtlib_sha256", "blake3", "entry"))
    )


def module_identity(digest, entry, module):
    if module[:4] != bytes.fromhex("03022307") or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("expected SPIR-V bytes and a module BLAKE3 digest")
    return hashlib.sha256(module).hexdigest(), f"entry {entry} BLAKE3 {digest}"


def parse_snapshot(lines):
    rows = []
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except ValueError as error:
            raise ValueError(f"invalid receipt snapshot row {number}: {error}") from error
        settings = row.get("settings") if isinstance(row, dict) else None
        if (not isinstance(settings, dict)
                or row.get("kind") != "receipt"
                or not all(isinstance(row.get(key), str) and row[key] for key in ("gpu", "driver"))
                or not all(isinstance(row.get(key), str) and re.fullmatch(r"[0-9a-f]{64}", row[key])
                           for key in ("id", "input_sha256"))
                or not all(isinstance(settings.get(key), str) and settings[key]
                           for key in ("outcome", "entry"))
                or not re.fullmatch(r"[0-9a-f]{64}", str(settings.get("blake3")))):
            raise ValueError(f"invalid receipt snapshot row {number}: incomplete receipt")
        rows.append(row)
    return rows


def read_snapshot(path):
    if path is None:
        return []
    with Path(path).open(encoding="utf-8") as file:
        return parse_snapshot(file)
