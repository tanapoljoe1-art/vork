"""Look up V710 receipts offline during shader preparation."""
import os
from pathlib import Path
import sys
import tempfile

from radv_receipts import contract, matching_receipts, module_identity, read_snapshot


def main(digest, entry):
    sha, identity = module_identity(digest, entry, sys.stdin.buffer.read())
    identity = f"{identity} SHA-256 {sha}"
    snapshot = os.environ.get("VORK_RADV_RECEIPT_SNAPSHOT")
    gpu, driver, settings = contract(Path(os.environ.get("VORK_RADV_SOURCE", Path(__file__).resolve().parents[1])))
    try:
        rows = read_snapshot(snapshot)
        matches = matching_receipts(rows, sha, dict(settings, blake3=digest, entry=entry), gpu, driver)
    except (OSError, ValueError) as error:
        print(f"V710 receipt snapshot infrastructure failure: {error}", file=sys.stderr)
        sys.exit(2)
    if rid := matches.get("crashed"):
        print(f"WARNING: V710 stored negative receipt: {identity} record {rid}; "
              "admitted (known AMD refusal; see the stored compiler diagnostic)", file=sys.stderr)
        if admissions := os.environ.get("VORK_RADV_ADMISSIONS_DIR"):
            row = next(row for row in rows if row["id"] == rid)
            scene = row.get("scene_id")
            program = row["settings"].get("program") or os.environ.get("VORK_RADV_PROGRAM")
            label = identity
            if scene and scene != "vork-raygen/qualification":
                label += f"; scene {scene}"
            if program:
                label += f"; program {program}"
            # Helpers can run in parallel and revisit the same module.
            with tempfile.NamedTemporaryFile(mode="w", dir=admissions, delete=False, encoding="utf-8") as file:
                file.write(f"{label}; record {rid}")
        return
    if rid := matches.get("compiled"):
        print(f"V710 stored positive receipt: {identity} record {rid}", file=sys.stderr)
    else:
        print(f"V710 unseen over-budget raygen: {identity}; admitted for post-merge qualification", file=sys.stderr)


if __name__ == "__main__":
    main(*sys.argv[1:])
