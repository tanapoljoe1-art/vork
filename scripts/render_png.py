"""Read and write native renderer PNG output (stdlib only)."""
from pathlib import Path
import struct
import subprocess
import zlib


def read_png_rgb(path, expected_size=None):
    """Decode an 8/16-bit greyscale/RGB(A) PNG to (width, height, rgb_bytes)."""
    data = Path(path).read_bytes()
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('invalid PNG signature')
    pos, idat, header, ended, idat_closed = 8, b'', False, False, False
    seen_idat, seen_palette = False, False
    while pos < len(data):
        if len(data) - pos < 12:
            raise ValueError('truncated PNG chunk')
        n, kind = struct.unpack('>I4s', data[pos:pos + 8])
        if pos + n + 12 > len(data):
            raise ValueError('truncated PNG chunk')
        if not all(65 <= c <= 90 or 97 <= c <= 122 for c in kind) or kind[2] & 32:
            raise ValueError('invalid PNG chunk type')
        body = data[pos + 8:pos + 8 + n]
        crc = struct.unpack_from('>I', data, pos + 8 + n)[0]
        if zlib.crc32(kind + body) & 0xffffffff != crc:
            raise ValueError('invalid PNG chunk CRC')
        if not header and kind != b'IHDR':
            raise ValueError('PNG must start with IHDR')
        if kind == b'IHDR':
            if header or n != 13:
                raise ValueError('invalid PNG IHDR')
            w, h, depth, ctype, compression, filtering, interlace = struct.unpack('>IIBBBBB', body)
            if not 0 < w < 2**31 or not 0 < h < 2**31 or depth not in (8, 16) or ctype not in (0, 2, 4, 6) or (compression, filtering, interlace) != (0, 0, 0):
                raise ValueError('unsupported PNG IHDR')
            if expected_size and (w, h) != expected_size:
                raise ValueError(f'expected PNG dimensions {expected_size}, got {(w, h)}')
            header = True
        elif kind == b'IDAT':
            if idat_closed:
                raise ValueError('PNG IDAT chunks must be consecutive')
            seen_idat = True
            idat += body
        elif kind == b'IEND':
            if n or not idat or pos + 12 != len(data):
                raise ValueError('invalid PNG IEND')
            ended = True
            break
        elif kind == b'PLTE':
            if seen_palette or seen_idat or ctype in (0, 4) or not n or n % 3 or n > 768:
                raise ValueError('invalid PNG palette')
            seen_palette = True
        elif not kind[0] & 32:
            raise ValueError('unsupported critical PNG chunk')
        if seen_idat and kind != b'IDAT':
            idat_closed = True
        pos += 12 + n
    if not ended:
        raise ValueError('PNG missing IEND')
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    bpp = channels * depth // 8
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(idat) + decoder.flush()
    except zlib.error as error:
        raise ValueError('invalid PNG compressed stream') from error
    if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError('invalid PNG compressed stream')
    stride = w * bpp
    if len(raw) != h * (stride + 1):
        raise ValueError('PNG row length mismatch')
    rows, prev, i = [], bytearray(stride), 0
    for _ in range(h):
        f, line = raw[i], bytearray(raw[i + 1:i + 1 + stride])
        if f > 4:
            raise ValueError('invalid PNG row filter')
        i += 1 + stride
        for x in range(stride):
            a = line[x - bpp] if x >= bpp else 0
            b, c = prev[x], prev[x - bpp] if x >= bpp else 0
            if f == 1:
                line[x] = (line[x] + a) & 255
            elif f == 2:
                line[x] = (line[x] + b) & 255
            elif f == 3:
                line[x] = (line[x] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(bytes(line))
        prev = line
    step = depth // 8
    rgb = bytearray(w * h * 3)
    out = 0
    for line in rows:
        if channels == 3 and step == 1:
            rgb[out:out + w * 3] = line
            out += w * 3
            continue
        for x in range(w):
            base = x * channels * step
            if channels >= 3:
                rgb[out] = line[base]
                rgb[out + 1] = line[base + step]
                rgb[out + 2] = line[base + 2 * step]
            else:
                v = line[base]
                rgb[out] = rgb[out + 1] = rgb[out + 2] = v
            out += 3
    return w, h, bytes(rgb)


def read_png(path, expected_size=None):
    """Decode an 8/16-bit greyscale/RGB(A) PNG to a flat list of RGB triplets (stdlib only)."""
    _, _, rgb = read_png_rgb(path, expected_size=expected_size)
    return [(rgb[i], rgb[i + 1], rgb[i + 2]) for i in range(0, len(rgb), 3)]


def write_png(path, width, height, rgb):
    """Write an 8-bit RGB PNG from flat RGB bytes of length width * height * 3 (stdlib only)."""
    if width <= 0 or height <= 0:
        raise ValueError(f'invalid PNG dimensions {(width, height)}')
    raw_rgb = memoryview(rgb)
    stride = width * 3
    if len(raw_rgb) != height * stride:
        raise ValueError(f'expected {height * stride} RGB bytes for {width}x{height}, got {len(raw_rgb)}')

    def chunk(kind, body):
        return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xffffffff)

    scanlines = b''.join(b'\0' + bytes(raw_rgb[y * stride:(y + 1) * stride]) for y in range(height))
    Path(path).write_bytes(
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
        + chunk(b'IDAT', zlib.compress(scanlines))
        + chunk(b'IEND', b'')
    )


def read_png_dimensions(path, expected_size=None):
    """Validate the 24-byte PNG signature + IHDR header and return (width, height)."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'{path.name} is missing')
    with path.open('rb') as stream:
        header = stream.read(24)
    if len(header) != 24 or header[:16] != b'\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR':
        raise ValueError(f'{path.name} has no PNG header')
    width, height = struct.unpack('>II', header[16:])
    if width <= 0 or height <= 0:
        raise ValueError(f'{path.name} has invalid PNG dimensions {(width, height)}')
    if expected_size is not None and (width, height) != expected_size:
        raise ValueError(f'{path.name} has dimensions {(width, height)}, expected {expected_size}')
    return width, height


def verify_png_ffmpeg(path, expected_size=None, *, runner=None, decode_rgb=False):
    """Check the 24-byte PNG header and decode the image via ffmpeg.

    When decode_rgb is True, returns (width, height, rgb_bytes); otherwise returns
    (width, height). Pass runner(argv, *, binary) to run ffmpeg through a suite's
    command harness (timeout, logging, environment); defaults to subprocess.run.
    """
    width, height = read_png_dimensions(path, expected_size=expected_size)
    if decode_rgb:
        argv = ('ffmpeg', '-v', 'error', '-xerror', '-threads', '1', '-i', str(path),
                '-frames:v', '1', '-threads', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-')
    else:
        argv = ('ffmpeg', '-v', 'error', '-xerror', '-threads', '1', '-i', str(path),
                '-f', 'null', '-')
    if runner is None:
        result = subprocess.run(argv, capture_output=True)
        if result.returncode:
            message = result.stderr.decode(errors='replace').strip()
            raise ValueError(f'Cannot decode PNG {Path(path).name}: {message}')
        output = result.stdout
    else:
        output = runner(argv, binary=decode_rgb)
    if decode_rgb:
        if len(output) != width * height * 3:
            raise ValueError(f'{Path(path).name} did not decode a complete frame')
        return width, height, output
    return width, height


def check_composed_usd_frame(path):
    pixels = read_png(path, expected_size=(96, 96))
    # Sample each side of the lit triangle against the background on the same row.
    for x, y, outside in ((48, 40, 8), (42, 56, 8), (54, 56, 87)):
        inside = pixels[y * 96 + x]
        background = pixels[y * 96 + outside]
        if max(abs(a - b) for a, b in zip(inside, background)) < 16:
            raise ValueError(f'composed USD triangle missing at {(x, y)}: '
                             f'interior {inside}, background {background}')
