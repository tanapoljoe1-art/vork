"""Exercise a fixture package built with --cfg vork_switch_fixture after regenerating its SDK."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def qualify(binary, root, work):
    scene = work / "fixture.json"
    output = work / "frame.png"
    document = {"version": 2, "composition": {"space": "2d", "viewBox": [0, 0, 16, 16]},
                "render": {"resolution": [16, 16]}, "nodes": []}

    def run(args, setting, success):
        env = dict(os.environ)
        env.pop("VORK_EXPERIMENTAL", None)
        if setting is not None:
            env["VORK_EXPERIMENTAL"] = setting
        result = subprocess.run([binary, *args], env=env, capture_output=True, text=True)
        assert (result.returncode == 0) == success, (args, setting, result)
        return result.stdout + result.stderr

    version_line = run(["--version"], None, True).strip()
    release_version = version_line.split()[-1].split("-")[0]

    for explicit in (False, True):
        if explicit:
            document["$schema"] = None
        scene.write_text(json.dumps(document))
        for setting in (None, "0", "true", "1"):
            allowed = not explicit or setting == "1"
            for args in (["check", scene], ["render", scene, "--at", "0", "--out", output]):
                message = run(args, setting, allowed)
                if not allowed:
                    assert f"{scene}/$schema uses editor schema fixture, held back from {release_version}. Set VORK_EXPERIMENTAL=1 and retry." in message, message
                elif args[0] == "render":
                    assert output.read_bytes().startswith(b"\x89PNG")
                    output.unlink()

    for setting in (None, "1"):
        visible = setting == "1"
        result = run(["help", "field", "scene.$schema"], setting, visible)
        assert ("scene.$schema: string" in result) == visible
        root_help = run(["help", "--all"], setting, True)
        assert ("$schema" in root_help) == visible
        assert ("$schema" in run(["help", "sdk", "--all"], setting, True)) == visible
        result = run(["help", "field", "scene"], setting, True)
        assert ("scene.$schema: string" in result) == visible

    for path in ("packages/ts/README.md", "packages/python/README.md"):
        prose = [line for line in (root / path).read_text().splitlines() if not line.startswith("<!--")]
        assert all("$schema" not in line for line in prose), path

    schema = json.loads((root / "packages/ts/scene.schema.json").read_text())
    assert "$schema" not in schema["properties"]
    for path in ("crates/vork-scene/src/v2/reference.txt", "packages/ts/src/schema.ts", "packages/python/vork/types.py"):
        assert "$schema" not in (root / path).read_text(), path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installed_binary", type=Path)
    parser.add_argument("fixture_checkout", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        qualify(args.installed_binary.resolve(), args.fixture_checkout, Path(work))
