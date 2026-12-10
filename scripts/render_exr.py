"""Shared EXR readers and scene frame-count helper for rendering checks.

Importing this module uses the Python standard library only. The optional
OpenEXR + NumPy helpers (`read_exr_channels`, `read_exr_rgb`, `read_exr_rgba`,
`extract_exr_rgb`, `extract_exr_rgba`) lazy-import `OpenEXR` and `numpy` on
call so stdlib-only callers stay dependency-free.
"""
from pathlib import Path
import struct
import json
import math
from fractions import Fraction
from functools import cache

BEAUTY_PREFIXES = ('', 'beauty.', 'Combined.', 'color.', 'rgba.', 'ViewLayer.Combined.')


def read_exr(path):
    """Uncompressed single-part scanline EXR (`--exr-codec none`) -> {channel: [floats]}."""
    data = Path(path).read_bytes()
    assert data[:4] == b'\x76\x2f\x31\x01', 'not an EXR'
    pos, attrs = 8, {}
    while data[pos] != 0:
        end = data.index(b'\0', pos)
        name = data[pos:end].decode()
        end2 = data.index(b'\0', end + 1)
        kind = data[end + 1:end2].decode()
        size = struct.unpack_from('<i', data, end2 + 1)[0]
        attrs[name] = (kind, data[end2 + 5:end2 + 5 + size])
        pos = end2 + 5 + size
    pos += 1
    assert attrs['compression'][1] == b'\0', 'expected uncompressed EXR'
    xmin, ymin, xmax, ymax = struct.unpack('<4i', attrs['dataWindow'][1])
    width, height = xmax - xmin + 1, ymax - ymin + 1
    channels, raw, i = [], attrs['channels'][1], 0
    while raw[i] != 0:
        end = raw.index(b'\0', i)
        ptype = struct.unpack_from('<i', raw, end + 1)[0]
        channels.append((raw[i:end].decode(), ptype))
        i = end + 17
    sizes = {0: 4, 1: 2, 2: 4}
    fmt = {0: 'I', 1: 'e', 2: 'f'}
    pos += 8 * height  # offset table
    out = {name: [] for name, _ in channels}
    for _ in range(height):
        pos += 8  # y, byte count
        for name, ptype in channels:
            n = width * sizes[ptype]
            out[name].extend(struct.unpack_from(f'<{width}{fmt[ptype]}', data, pos))
            pos += n
    return out, width, height


def read_exr_channels(path, *, domain=None, separate_channels=True):
    """Read an EXR via OpenEXR + NumPy -> ({channel_name: ndarray}, header)."""
    import OpenEXR

    kwargs = {'separate_channels': separate_channels} if separate_channels else {}
    with OpenEXR.File(str(path), **kwargs) as image:
        header = dict(image.header()) if hasattr(image, 'header') else {}
        if domain is not None and header.get('vork:reference_domain', 'scene') != domain:
            raise ValueError(f'{path}: expected {domain}-referred EXR')
        parts = getattr(image, 'parts', None)
        if parts is not None:
            channels = {name: channel.pixels for part in parts for name, channel in part.channels.items()}
        else:
            channels = {name: channel.pixels for name, channel in image.channels().items()}
    return channels, header


def extract_exr_rgba(channels, *, prefixes=BEAUTY_PREFIXES, dtype=None, path=None):
    """Extract beauty RGBA as canonical (H, W, 4) ndarray and has_alpha bool.

    A file without an alpha channel returns NaN in the alpha plane and
    has_alpha=False so callers never mistake missing alpha for opaque coverage.
    """
    import numpy as np

    cast = (lambda arr: np.asarray(arr, dtype=dtype)) if dtype is not None else np.asarray

    def pack_rgb_no_alpha(rgb):
        if not np.issubdtype(rgb.dtype, np.floating):
            rgb = rgb.astype(np.float32)
        return np.concatenate([rgb, np.full_like(rgb[..., :1], np.nan)], axis=-1), False

    if 'RGBA' in channels:
        return cast(channels['RGBA'][..., :4]), True
    if 'RGB' in channels:
        return pack_rgb_no_alpha(cast(channels['RGB'][..., :3]))
    for prefix in prefixes:
        group = prefix.rstrip('.')
        if group and group in channels:
            arr = cast(channels[group])
            if arr.ndim == 3 and arr.shape[-1] == 4:
                return arr, True
            if arr.ndim == 3 and arr.shape[-1] == 3:
                return pack_rgb_no_alpha(arr)
        if all(prefix + c in channels for c in 'RGB'):
            rgb = [cast(channels[prefix + c]) for c in 'RGB']
            has_alpha = prefix + 'A' in channels
            if has_alpha:
                alpha = cast(channels[prefix + 'A'])
                return np.stack([*rgb, alpha], axis=-1), True
            return pack_rgb_no_alpha(np.stack(rgb, axis=-1))
    where = f'{path}: ' if path is not None else ''
    raise ValueError(f'{where}no RGB channels in {sorted(channels)}')


def extract_exr_rgb(channels, *, prefixes=BEAUTY_PREFIXES, dtype=None, finite=False, path=None):
    """Extract beauty RGB as canonical (H, W, 3) ndarray."""
    import numpy as np

    cast = (lambda arr: np.asarray(arr, dtype=dtype)) if dtype is not None else np.asarray
    rgb = None
    if 'RGBA' in channels:
        rgb = cast(channels['RGBA'][..., :3])
    elif 'RGB' in channels:
        rgb = cast(channels['RGB'][..., :3])
    else:
        for prefix in prefixes:
            group = prefix.rstrip('.')
            if group and group in channels:
                arr = cast(channels[group])
                if arr.ndim == 3 and arr.shape[-1] >= 3:
                    rgb = arr[..., :3]
                    break
            if all(prefix + c in channels for c in 'RGB'):
                rgb = np.stack([cast(channels[prefix + c]) for c in 'RGB'], axis=-1)
                break
    if rgb is None:
        where = f'{path}: ' if path is not None else ''
        raise ValueError(f'{where}no RGB channels in {sorted(channels)}')
    if finite and not np.isfinite(rgb).all():
        where = f' in {path}' if path is not None else ''
        raise ValueError(f'Nonfinite beauty RGB{where}')
    return rgb


def read_exr_rgb(path, *, domain=None, prefixes=BEAUTY_PREFIXES, dtype=None, finite=False,
                 return_header=False, selective=False):
    """Read beauty RGB as canonical (H, W, 3) ndarray via OpenEXR + NumPy.

    When selective=True and prefixes == ('',), uses OpenEXR.InputFile to decode
    only R, G, B without unpacking unrelated AOV planes in large EXRs.
    """
    if selective and prefixes == ('',):
        import numpy as np
        import OpenEXR

        with Path(path).open('rb') as stream:
            image = OpenEXR.InputFile(stream)
            try:
                header = dict(image.header())
                ref_domain = header.get('vork:reference_domain', 'scene')
                if isinstance(ref_domain, bytes):
                    ref_domain = ref_domain.decode('utf-8', 'replace')
                if domain is not None and ref_domain != domain:
                    raise ValueError(f'{path}: expected {domain}-referred EXR')
                if not all(key in header['channels'] for key in 'RGB'):
                    raise ValueError(f'{path}: missing beauty RGB channels')
                window = header['dataWindow']
                shape = (window.max.y - window.min.y + 1, window.max.x - window.min.x + 1)
                pixel_type = type(header['channels']['R'].type)
                raw = image.channels(list('RGB'), pixel_type(pixel_type.FLOAT))
                rgb = np.stack([np.frombuffer(p, dtype=np.float32).reshape(shape) for p in raw], axis=-1)
            finally:
                image.close()
        if dtype is not None:
            rgb = rgb.astype(dtype, copy=False)
        if finite and not np.isfinite(rgb).all():
            raise ValueError(f'Nonfinite beauty RGB in {path}')
        return (rgb, header) if return_header else rgb
    channels, header = read_exr_channels(path, domain=domain, separate_channels=True)
    rgb = extract_exr_rgb(channels, prefixes=prefixes, dtype=dtype, finite=finite, path=path)
    return (rgb, header) if return_header else rgb


def read_exr_rgba(path, *, domain=None, prefixes=BEAUTY_PREFIXES, dtype=None, finite=False,
                  return_header=False):
    """Read beauty RGBA as canonical (H, W, 4) ndarray plus has_alpha bool via OpenEXR + NumPy."""
    import numpy as np
    import OpenEXR

    with OpenEXR.File(str(path)) as image:
        header = dict(image.header()) if hasattr(image, 'header') else {}
        if domain is not None and header.get('vork:reference_domain', 'scene') != domain:
            raise ValueError(f'{path}: expected {domain}-referred EXR')
        parts = getattr(image, 'parts', None)
        if parts is not None:
            for part in parts:
                channels = {name: channel.pixels for name, channel in part.channels.items()}
                try:
                    rgba, has_alpha = extract_exr_rgba(channels, prefixes=prefixes, dtype=dtype, path=path)
                    break
                except ValueError:
                    continue
            else:
                raise ValueError(f'{path}: no RGB in {[list(p.channels.keys()) for p in parts]}')
        else:
            channels = {name: channel.pixels for name, channel in image.channels().items()}
            rgba, has_alpha = extract_exr_rgba(channels, prefixes=prefixes, dtype=dtype, path=path)
    if finite:
        check = rgba if has_alpha else rgba[..., :3]
        if not np.isfinite(check).all():
            raise ValueError(f'Nonfinite beauty RGBA in {path}')
    return (rgba, has_alpha, header) if return_header else (rgba, has_alpha)



def display_rgb(image):
    """Apply Reinhard x / (1 + x) tone mapping followed by the sRGB OETF.

    Accepts either a Python scalar (stdlib-only) or a NumPy array / array-like
    (lazy-imports NumPy).
    """
    if isinstance(image, (int, float)):
        x = max(0.0, float(image))
        x = x / (1.0 + x)
        return 12.92 * x if x <= 0.0031308 else 1.055 * (x ** (1.0 / 2.4)) - 0.055
    import numpy as np

    rgb = np.maximum(image, 0)
    rgb = rgb / (1 + rgb)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(rgb, 1 / 2.4) - 0.055)


@cache
def timing_defaults():
    # Generated from the Rust scene types; do not duplicate field defaults here.
    schema = json.loads((Path(__file__).resolve().parents[1] / 'packages/ts/scene.schema.json').read_text())
    fields = schema['$defs']['Render']['properties']
    return {name: fields[name]['default'] for name in ('fps', 'duration')}


def frame_count(scene):
    """Match the renderer's exact authored clock product before ceil."""
    render = scene.get('render', {})
    defaults = timing_defaults()
    rate = Fraction(str(render.get('fps', defaults['fps'])))
    duration = Fraction(str(render.get('duration', defaults['duration'])))
    return math.ceil(rate * duration)
