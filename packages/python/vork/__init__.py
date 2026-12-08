"""Scene input types, the shared vork standard library, scene writing and rendering."""
from ._call_keys import CALL_KEYS as _CALL_KEYS
import json
import os
from ._engine import run_engine as _run_engine
import tempfile
from typing import Any, Optional, Sequence, Union, TypedDict
from .types import Scene
from ._validate import helper_options as _helper_options
from .session import Session, SessionError
from .ask import ask

def write_scene(scene: Scene, path: str, base_dir: Optional[str] = None) -> str:
    """Write scene JSON and binary buffers using the installed renderer's scene writer."""
    destination = os.path.abspath(path)
    base = os.path.abspath(base_dir if base_dir is not None else os.getcwd())
    reply = _run_engine(['write-scene', '-', '--output', destination, '--base-dir', base],
                        text=True, capture_output=True, input=json.dumps(scene, allow_nan=False))
    if reply.returncode:
        raise ValueError(reply.stderr.strip())
    return destination


def std(function: str, argument: Any = None, **options: Any) -> Any:
    """Evaluate a shared std helper; pass either a JSON argument or keyword options.

    VORK_BIN selects the executable. Failures raise RuntimeError carrying the CLI's message.
    """
    if argument is not None and options:
        raise TypeError('pass an argument or keyword options')
    result = _run_engine(
        ['std', function, '-'],
        input=json.dumps(options if argument is None else argument, allow_nan=False),
        text=True, capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(f'vork std {function}: {result.stderr.strip() or f"exit {result.returncode}"}')
    return json.loads(result.stdout)


@_helper_options
def _render_arguments(scene: str, out: Union[str, dict, Sequence[Union[str, dict]]], *, at: Optional[float] = None,
                     frame_start: Optional[int] = None, frame_end: Optional[int] = None, gpu_memory_mib: Optional[int] = None,
                     profile: Optional[str] = None,
                     set: Optional[dict] = None,
                     channels: Optional[Sequence[str]] = None) -> list:
    """The `vork render` command line; channels default to color, ["all"] selects all.

    set accepts resolution, fps, seed, samples, denoise and camera.
    """
    args = ['render', str(scene)]
    if gpu_memory_mib is not None:
        args += ['--gpu-memory-mib', str(gpu_memory_mib)]
    for path in [out] if isinstance(out, (str, dict)) else out:
        args += ['--out', json.dumps(path, allow_nan=False, separators=(',', ':')) if isinstance(path, dict) else str(path)]
    if at is not None:
        args += ['--at', str(at)]
    if frame_start is not None:
        args += ['--frame-start', str(frame_start)]
    if frame_end is not None:
        args += ['--frame-end', str(frame_end)]
    if profile is not None:
        args += ['--profile', str(profile)]
    for key, value in (set or {}).items():
        if key not in _CALL_KEYS:
            raise TypeError('unknown render-call field: ' + key)
        if key == 'resolution' and isinstance(value, str):
            encoded = value
        else:
            encoded = json.dumps(value, allow_nan=False, separators=(',', ':'))
        args += ['--set', key + '=' + encoded]
    if channels:
        args += ['--channels', ','.join(channels)]
    return args


class ExposureSummary(TypedDict):
    frames: int
    coverage: float
    clipped: Optional[float]
    near_black: Optional[float]
    mean: Optional[float]
    worst_clipped: Optional[dict[str, Union[float, int]]]
    worst_near_black: Optional[dict[str, Union[float, int]]]


class ExposureOutput(TypedDict):
    output: str
    exposure: ExposureSummary


class RenderWarning(TypedDict):
    code: str
    requested: dict[str, Any]
    dropped: str


class RenderResult(TypedDict):
    warnings: list[RenderWarning]
    exposure: list[ExposureOutput]


def render(scene: str, out: Union[str, dict, Sequence[Union[str, dict]]], **options: Any) -> RenderResult:
    """Render, print the CLI exposure report, and return full-precision statistics per output.

    Options are render-time choices (at, frame_start, frame_end, profile,
    set, channels). EXR and control-only outputs have no exposure entry.
    VORK_BIN selects the executable; the scene file is unchanged.
    """
    with tempfile.TemporaryDirectory(prefix='vork-render-') as directory:
        path = os.path.join(directory, 'report.json')
        _run_engine([*_render_arguments(scene, out, **options), '--report-file', path], check=True)
        with open(path, encoding='utf-8') as stream:
            report = json.load(stream)
    warnings = []
    for warning in report['warnings']:
        if warning not in warnings:
            warnings.append(warning)
    return {'exposure': report.get('exposure', []), 'warnings': warnings}


@_helper_options
def environment_image(file: str, output: str, *, name: str = 'environment', threshold: float = 10,
                      color_space: Optional[str] = None, fps: float = 24,
                      scene_dir: Optional[str] = None) -> dict:
    """Preprocess HDR lighting. Image references are relative to scene_dir or the working directory."""
    options = dict(file=file, output=output, name=name, threshold=threshold, fps=fps)
    if color_space is not None:
        options['color_space'] = color_space
    if scene_dir is not None:
        options['scene_dir'] = scene_dir
    return std('environment', options)


@_helper_options
def sky(*, name: str = 'sky', sun_elevation: float = 0.261799, sun_rotation: float = 0,
        altitude: float = 100, air_density: float = 1, aerosol_density: float = 1,
        ozone_density: float = 1, sun_size: float = 0.00951204, sun_intensity: float = 1) -> dict:
    """Nishita atmosphere and an ordinary solar emitter."""
    return std('sky', dict(name=name, sun_elevation=sun_elevation, sun_rotation=sun_rotation,
                          altitude=altitude, air_density=air_density, aerosol_density=aerosol_density,
                          ozone_density=ozone_density, sun_size=sun_size, sun_intensity=sun_intensity))


def export_asset(scene: str, out: str, *, root: Optional[str] = None,
                 at: Optional[Union[float, str]] = None,
                 frame_start: Optional[int] = None, frame_end: Optional[int] = None,
                 allow_losses: Optional[Sequence[str]] = None) -> dict:
    """Export an evaluated glTF/GLB snapshot or frame-range clip and return NAME.export.json.

    Each allowed loss names one diagnostic code; unsupported stages still fail.
    """
    args = ['export', str(scene), '--out', str(out)]
    if root is not None:
        args += ['--root', root]
    if at is not None:
        args += ['--at', str(at)]
    if frame_start is not None:
        args += ['--frame-start', str(frame_start)]
    if frame_end is not None:
        args += ['--frame-end', str(frame_end)]
    for code in allow_losses or []:
        args += ['--allow-loss', code]
    _run_engine(args, check=True)
    with open(os.path.splitext(out)[0] + '.export.json', encoding='utf-8') as file:
        return json.load(file)


def publish_take(scene: str, output: str) -> str:
    """Publish the scene's simulated outputs and return the immutable generation."""
    result = _run_engine(['take', 'publish', str(scene), '--output', str(output)],
                         check=True, stdout=-1, text=True)
    return json.loads(result.stdout)['generation']


def export_take(take: str, output: str) -> None:
    """Export the take to a new directory of Alembic and OpenVDB files."""
    _run_engine(['take', 'export', str(take), '--output', str(output)], check=True)
from . import geo, sim
