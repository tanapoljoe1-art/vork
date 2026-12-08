"""Read a dense or keyframe-relative native rigid column for offline measurements."""
import struct


def column_bytes(archive, column, components):
    count = column["array"]["count"]
    stride = 4 * components
    offset = column["offset"]
    data = archive[offset:offset + stride * count]
    if not column.get("patches"):
        return data
    data = bytearray(data)
    for offset, length in column["patches"]:
        end = offset + length
        while offset < end:
            row, = struct.unpack_from("<I", archive, offset)
            offset += 4
            if row >= count:
                raise ValueError("invalid delta row")
            for component in range(components):
                diff, = struct.unpack_from("<h", archive, offset)
                offset += 2
                target = row * stride + component * 4
                if diff == -32768:
                    value, = struct.unpack_from("<I", archive, offset)
                    offset += 4
                else:
                    old, = struct.unpack_from("<I", data, target)
                    value = (old + diff) & 0xffffffff
                struct.pack_into("<I", data, target, value)
        if offset != end:
            raise ValueError("truncated component delta")
    return data
