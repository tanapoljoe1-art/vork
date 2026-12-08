"""Verify that the relocated Linux reader loads its bundled dependency closure."""
import os
from pathlib import Path
import subprocess
import sys

reader = Path(sys.argv[1]).resolve()
env = os.environ.copy()
env.pop("LD_LIBRARY_PATH", None)
linked = subprocess.check_output(["ldd", reader], env=env, text=True)
for line in linked.splitlines():
    name, arrow, location = line.strip().partition(" => ")
    if arrow and name.startswith(("libusd_", "libtbb.")):
        resolved = location.split(" (", 1)[0]
        if Path(resolved) != reader.parent / name:
            raise RuntimeError(f"{name} resolved to {resolved} outside the package")
