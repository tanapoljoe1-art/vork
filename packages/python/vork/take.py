"""Read committed rigid events from an immutable take generation."""
import json
from collections.abc import Iterator
import subprocess
from typing import Literal, TypedDict, Union

from ._engine import engine


class Collider(TypedDict):
    node: str


class UnnamedBody(TypedDict):
    id: int


class _Event(TypedDict):
    tick: int
    offset: float
    time: float
    a: Union[str, Collider, UnnamedBody]
    b: Union[str, Collider, UnnamedBody]
    point: list[float]
    normal: list[float]
    impulse: list[float]


class Impact(_Event):
    type: Literal["impact"]


class Break(_Event):
    type: Literal["break"]
    angular_impulse: list[float]


def events(file: str, *, generation: str, solver: str) -> Iterator[Union[Impact, Break]]:
    """Yield ordered records. An empty recorded stream yields no rows."""
    args = [engine(), "take", "events", file, "--generation", generation, "--solver", solver]
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True, encoding="utf-8") as process:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                yield json.loads(line)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, args)
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
