"""Read native renderer PNG output for qualification."""
from pathlib import Path
import struct
import zlib


def read_png(path, expected_size=None):
    """Decode an 8/16-bit greyscale/RGB(A) PNG to a flat list of RGB triplets (stdlib only)."""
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
    pixels = []
    for line in rows:
        for x in range(w):
            px = [line[(x * channels + c) * step] for c in range(channels)]
            pixels.append(tuple(px[:3]) if channels >= 3 else (px[0],) * 3)
    return pixels


def check_composed_usd_frame(path):
    pixels = read_png(path, expected_size=(96, 96))
    # Sample each side of the lit triangle against the background on the same row.
    for x, y, outside in ((48, 40, 8), (42, 56, 8), (54, 56, 87)):
        inside = pixels[y * 96 + x]
        background = pixels[y * 96 + outside]
        if max(abs(a - b) for a, b in zip(inside, background)) < 16:
            raise ValueError(f'composed USD triangle missing at {(x, y)}: '
                             f'interior {inside}, background {background}')
