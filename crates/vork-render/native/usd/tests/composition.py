"""Exercise the installed reader without OpenUSD Python bindings or a compiler."""
import ctypes as c
import os
from pathlib import Path
import struct
import sys
import tempfile
import zipfile

# Exercise only the schema resources shipped with this package.
os.environ.pop("PXR_PLUGINPATH_NAME", None)
library = Path(sys.argv[1]).resolve()
dll_directory = os.add_dll_directory(str(library.parent)) if os.name == "nt" else None
reader = c.CDLL(str(library))
size, ptr, string = c.c_size_t, c.c_void_p, c.c_char_p


def bind(name, result, *params):
    function = getattr(reader, "vork_usd_" + name)
    function.restype = result
    function.argtypes = params
    return function


def text(function, *args):
    length = function(*args, None, 0)
    if length == 0:
        return None
    buffer = c.create_string_buffer(length)
    assert function(*args, buffer, length) == length
    return buffer.value.decode()


class Units(c.Structure):
    _fields_ = [("meters", c.c_double), ("kilograms", c.c_double),
                ("rate", c.c_double), ("z_up", c.c_int32)]


class Budget(c.Structure):
    _fields_ = [("prims", c.c_uint64), ("path_bytes", c.c_uint64)]


assert bind("abi", c.c_uint32)() == 8
open_stage = bind("open", ptr, string, c.POINTER(Budget), ptr, size)
steps = bind("admission_steps", c.c_uint64, ptr)
close = bind("close", None, ptr)
count = bind("prim_count", size, ptr)


def write_usdz(path, members):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in members:
            member = zipfile.ZipInfo(name)
            # A ZIP local header, the member name and the extra field header
            # all precede the data. USDZ aligns the data to 64 bytes.
            padding = -(archive.fp.tell() + 30 + len(name.encode()) + 4) % 64
            member.extra = b"\xff\xff" + padding.to_bytes(2, "little") + bytes(padding)
            archive.writestr(member, data)


with tempfile.TemporaryDirectory() as temporary:
    package = Path(temporary) / "package.usdz"
    root = '#usda 1.0\ndef Shader "Root" (references = @./layers/leaf.usda@</Leaf>) {}\n'
    leaf = '#usda 1.0\ndef Shader "Leaf" {\n asset inputs:file = @../textures/pixel.png@\n}\n'
    payload = b"package member bytes"
    write_usdz(package, [
        ("root.usda", root), ("layers/leaf.usda", leaf), ("textures/pixel.png", payload),
    ])
    error = c.create_string_buffer(1024)
    localize = bind("localize_layer", c.c_int, string, ptr, ptr, ptr, size)
    # No callback invocations are needed for self-contained packages.
    resolve = c.CFUNCTYPE(size, ptr, string, ptr, size)(lambda *args: 0)
    assert localize(os.fsencode(package), resolve, None, error, len(error)), error.value
    stage = open_stage(os.fsencode(package), c.byref(Budget(100, 10000)), error, len(error))
    assert stage, error.value
    try:
        assert count(stage) == 1
        path = bind("packaged_asset_path", size, ptr, size, string, ptr, size)
        member = text(path, stage, 0, b"inputs:file")
        assert member and member.endswith("[textures/pixel.png]"), member
        read = bind("packaged_asset_bytes", size, string, ptr, size)
        result = c.create_string_buffer(len(payload))
        assert read(member.encode(), result, len(result)) == len(payload)
        assert result.raw == payload
    finally:
        close(stage)

    outside = Path(temporary) / "external.usdz"
    write_usdz(outside, [("root.usda", root.replace("./layers/leaf.usda", "./missing.usda"))])
    assert not localize(os.fsencode(outside), resolve, None, error, len(error))
    assert b"missing.usda" in error.value


def nested(levels):
    """Each level holds two instanceable references to the one below; one triangle at the leaf."""
    text = ['#usda 1.0\nclass Mesh "L0" {\n int[] faceVertexCounts = [3]\n'
            ' int[] faceVertexIndices = [0, 1, 2]\n point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n}\n']
    for level in range(1, levels + 1):
        text.append(f'class Xform "L{level}" {{\n' + "".join(
            f' def "{name}" (instanceable = true\n prepend references = </L{level - 1}>) {{}}\n'
            for name in "AB") + '}\n')
    text.append(f'def Xform "World" (instanceable = true\n prepend references = </L{levels}>) {{}}\n')
    return "".join(text)


def targeted(levels, *targets):
    """The nested assembly beneath an over, outside the default traversal, reached
    only as a point-instancer prototype; one instancer per target, in order."""
    assembly = nested(levels).replace('def Xform "World"', 'over "Protos" {\ndef Xform "World"') + "}\n"
    return assembly + "".join(f'def PointInstancer "I{i}" {{\n rel prototypes = [<{target}>]\n}}\n'
                              for i, target in enumerate(targets, 1))


def kept(stage):
    paths = [text(prim_path, stage, i) for i in range(count(stage))]
    return paths, sum(len(p.encode()) for p in paths)


def shared_roots(levels, roots, inside=False):
    """2^levels occurrences (inherits keep outside targets) of one instancer naming `roots` prims beneath an
    over, and with `inside`, also an over inside the prototype, which maps to each occurrence."""
    text = ['#usda 1.0\nover "Roots" {\n'] + [f' def Xform "R{i}" {{\n }}\n' for i in range(roots)] + ['}\n']
    targets = (["</L0/Inside>"] if inside else []) + [f"</Roots/R{i}>" for i in range(roots)]
    text.append('class Xform "L0" {\n' + (' over "Inside" {\n def Xform "X" {\n }\n }\n' if inside else '')
                + ' def PointInstancer "I" {\n rel prototypes = [' + ", ".join(targets) + ']\n }\n}\n')
    for level in range(1, levels + 1):
        text.append(f'class Xform "L{level}" {{\n' + "".join(
            f' def "{name}" (instanceable = true\n prepend inherits = </L{level - 1}>) {{}}\n' for name in "AB") + '}\n')
    text.append(f'def Xform "World" (instanceable = true\n prepend inherits = </L{levels}>) {{}}\n')
    return "".join(text)


def peak_mib():
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1 << 20) if sys.platform == "darwin" else peak / 1024


prim_path = bind("prim_path", size, ptr, size, ptr, size)

with tempfile.TemporaryDirectory() as scratch:
    error = c.create_string_buffer(512)
    stage_file = Path(scratch, "rig.usda")
    stage_file.write_text('''#usda 1.0
def Xform "Parent" {
    double3 xformOp:translate = (90, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def SkelRoot "Rig" {
        double3 xformOp:translate.timeSamples = {0: (3, 0, 0), 10: (8, 0, 0)}
        float3 xformOp:scale = (2, 3, 4)
        uniform token[] xformOpOrder = ["!resetXformStack!", "xformOp:translate", "xformOp:scale"]
    }
}
''')
    rig = open_stage(os.fsencode(stage_file), c.byref(Budget(10, 1024)), error, len(error))
    assert rig, error.value
    try:
        samples = bind("time_samples", size, ptr, size, string, ptr, size)
        times = (c.c_double * 2)()
        assert samples(rig, 1, None, times, len(times)) == 2 and times[:] == [0, 10]
        local = bind("local_transform", c.c_int, ptr, size, ptr, ptr)
        world = bind("world_transform", c.c_int, ptr, size, ptr)
        set_time = bind("set_time", None, ptr, c.c_double)
        for t, x in [(0, 3), (5, 5.5), (10, 8)]:
            set_time(rig, t)
            matrix, reset = (c.c_double * 16)(), c.c_int()
            assert local(rig, 1, matrix, c.byref(reset)) and reset.value
            assert (matrix[0], matrix[5], matrix[10], matrix[12]) == (2, 3, 4, x)
            assert world(rig, 1, matrix) and matrix[12] == x
    finally:
        close(rig)

    stage_file = Path(scratch, "arrays.usda")
    stage_file.write_text('''#usda 1.0
def Mesh "Mesh" {
    point3f[] points = []
    int[] faceVertexCounts = [3]
    texCoord2d[] primvars:st = [(0, 0)]
}
def Mesh "Malformed" {
    string points = "not an array"
    string faceVertexCounts = "not an array"
}
''')
    mesh = open_stage(os.fsencode(stage_file), c.byref(Budget(10, 1024)), error, len(error))
    assert mesh, error.value
    try:
        missing = size(-1).value
        texcoords = bind("float2_array", size, ptr, size, string, ptr, size)
        points = bind("float3_array", size, ptr, size, string, ptr, size)
        integers = bind("int_array", size, ptr, size, string, ptr, size)
        assert points(mesh, 0, b"points", None, 0) == 0
        assert texcoords(mesh, 0, b"primvars:st", None, 0) == missing
        assert integers(mesh, 0, b"faceVertexIndices", None, 0) == missing
        assert points(mesh, 1, b"points", None, 0) == missing - 1
        assert integers(mesh, 1, b"faceVertexCounts", None, 0) == missing - 1
        assert points(mesh, 2, b"points", None, 0) == missing - 1
        values = (c.c_int32 * 1)()
        assert integers(mesh, 0, b"faceVertexCounts", values, 1) == 1 and values[:] == [3]
    finally:
        close(mesh)

    # Audit 351 review: 8192 occurrences of an instancer naming the same 4000 roots
    # queue each root once, not 32 million times (that took 271 MiB). First, so the
    # process peak is still low.
    stage_file = Path(scratch, "shared.usda")
    stage_file.write_text(shared_roots(13, 4000))
    before = peak_mib()
    shared = open_stage(os.fsencode(stage_file), c.byref(Budget(1_000_000, 256 << 20)), error, len(error))
    assert shared and count(shared) == 2 ** 14 - 1 + 2 ** 13 + 4000, (count(shared) if shared else error.value)
    close(shared)
    assert before is None or peak_mib() - before < 128, (before, peak_mib())

    def admission_steps(text):
        stage_file.write_text(text)
        stage = open_stage(os.fsencode(stage_file), c.byref(Budget(1_000_000, 256 << 20)), error, len(error))
        assert stage, error.value
        try:
            return count(stage), steps(stage)
        finally:
            close(stage)

    # Each outside target costs its own steps once, not once per occurrence: 1024
    # occurrences of a prototype with one inside target (an over, kept per occurrence)
    # and 2000 outside roots. Scanning the outside list per occurrence adds 2 million.
    one, many = admission_steps(shared_roots(10, 1, inside=True)), admission_steps(shared_roots(10, 2000, inside=True))
    assert many[0] - one[0] == 1999 and many[1] - one[1] < 16 * 1999, (one, many)
    # Audit 351-2: instancers sharing one 500-prim target beneath an over walk it once.
    def sharing(instancers):
        tree = "".join(f'  def Xform "B{i}" {{\n  }}\n' for i in range(499))
        return ('#usda 1.0\nover "Protos" {\n def Xform "Tree" {\n' + tree + ' }\n}\n' + "".join(
            f'def PointInstancer "I{i}" {{\n rel prototypes = [</Protos/Tree>]\n}}\n' for i in range(instancers)))
    one, many = admission_steps(sharing(1)), admission_steps(sharing(2000))
    assert many[0] - one[0] == 1999 and many[1] - one[1] < 16 * 1999, (one, many)
    stage_file = Path(scratch, "nested.usda")
    # Three levels compose World, 2 + 4 + 8 instance proxies: 15 prims.
    stage_file.write_text(nested(3))
    small = open_stage(os.fsencode(stage_file), c.byref(Budget(15, 1 << 20)), error, len(error))
    assert small and error.value == b"", error.value
    assert count(small) == 15
    close(small)
    # One prim over the budget is refused before any proxy is kept.
    assert not open_stage(os.fsencode(stage_file), c.byref(Budget(14, 1 << 20)), error, len(error))
    assert error.value == (b"the composed stage has more than 14 prims (instance /World alone expands to 15 prims);"
                           b" reduce instance nesting or split the asset"), error.value
    # The path-byte limit alone: 158 bytes of composed paths fit, 157 do not (audit 351).
    small = open_stage(os.fsencode(stage_file), c.byref(Budget(15, 158)), error, len(error))
    assert small, error.value
    close(small)
    assert not open_stage(os.fsencode(stage_file), c.byref(Budget(15, 157)), error, len(error))
    assert error.value.startswith(b"the composed stage has more than 157 bytes of prim paths (instance /World"), error.value
    # A flat stage names the stage, not instances (audit 351-4).
    stage_file.write_text("#usda 1.0\n" + "".join(f'def Xform "X{i}" {{\n}}\n' for i in range(20)))
    assert not open_stage(os.fsencode(stage_file), c.byref(Budget(19, 1 << 20)), error, len(error))
    assert error.value == b"the composed stage has more than 19 prims; split the asset", error.value
    # A cut reason ends on a character boundary, so it still decodes (audit 351-4).
    stage_file.write_text(
        nested(3).replace('"World"', '"\u4e16\u754c\u4e16\u754c"').replace("</World>", "</\u4e16\u754c\u4e16\u754c>"),
        encoding="utf-8",
    )
    reason = b"the composed stage has more than 14 prims (instance /" + "\u4e16\u754c".encode()
    for cut in range(len(reason) - 5, len(reason) + 1):
        short = c.create_string_buffer(cut + 1)
        assert not open_stage(os.fsencode(stage_file), c.byref(Budget(14, 1 << 20)), short, len(short))
        assert reason.startswith(short.value) and len(short.value) >= cut - 2, (cut, short.value)
        short.value.decode()
    # 25 levels would compose 2^26 - 1 prims; refused from the instance graph in moments.
    stage_file.write_text(nested(25))
    assert not open_stage(os.fsencode(stage_file), c.byref(Budget(1_000_000, 256 << 20)), error, len(error))
    assert b"more than 1000000 prims" in error.value, error.value
    # Audit 351-1: prototypes beneath an over are admitted with the stage, from the
    # instance graph, before any proxy is kept. Two instancers share the target, and a
    # target inside it is reached in either order: each prim is charged once.
    stage_file.write_text(targeted(25, "/Protos/World"))
    assert not open_stage(os.fsencode(stage_file), c.byref(Budget(1_000_000, 256 << 20)), error, len(error))
    assert b"instance /Protos/World alone expands to 67108863 prims" in error.value, error.value
    for targets in [("/Protos/World", "/Protos/World"), ("/Protos/World/A", "/Protos/World"),
                    ("/Protos/World", "/Protos/World/A/B")]:
        stage_file.write_text(targeted(3, *targets))
        # Two instancers and World's 15 prims.
        fits = open_stage(os.fsencode(stage_file), c.byref(Budget(17, 1 << 20)), error, len(error))
        assert fits and error.value == b"", (targets, error.value)
        paths, path_bytes = kept(fits)
        assert len(paths) == len(set(paths)) == 17 and "/Protos/World/B/A/B" in paths, (targets, paths)
        close(fits)
        assert not open_stage(os.fsencode(stage_file), c.byref(Budget(16, 1 << 20)), error, len(error))
        assert b"more than 16 prims" in error.value, (targets, error.value)
        # The path-byte limit is exact too.
        fits = open_stage(os.fsencode(stage_file), c.byref(Budget(17, path_bytes)), error, len(error))
        assert fits, (targets, error.value)
        close(fits)
        assert not open_stage(os.fsencode(stage_file), c.byref(Budget(17, path_bytes - 1)), error, len(error))
        assert f"more than {path_bytes - 1} bytes of prim paths".encode() in error.value, (targets, error.value)
    # A target the default traversal already kept adds only what lies beneath an over,
    # here inside an instance's prototype.
    stage_file.write_text('#usda 1.0\nclass Xform "Asset" {\n def Mesh "Geo" {\n }\n'
                          ' over "Hidden" {\n def Mesh "In" {\n }\n }\n}\n'
                          'def "W" (instanceable = true\n prepend references = </Asset>) {}\n'
                          'def PointInstancer "P" {\n rel prototypes = [</W>]\n}\n')
    fits = open_stage(os.fsencode(stage_file), c.byref(Budget(5, 1 << 20)), error, len(error))
    assert fits, error.value
    assert kept(fits)[0] == ["/W", "/W/Geo", "/P", "/W/Hidden", "/W/Hidden/In"], kept(fits)
    close(fits)
    assert not open_stage(os.fsencode(stage_file), c.byref(Budget(4, 1 << 20)), error, len(error))

stage = open_stage(os.fsencode(Path(__file__).with_name("composed.usda")),
                   c.byref(Budget(1_000_000, 256 << 20)), None, 0)
assert stage
try:
    path = bind("prim_path", size, ptr, size, ptr, size)
    schema = bind("schema", size, ptr, size, size, ptr, size)
    paths = {text(path, stage, i): i for i in range(bind("prim_count", size, ptr)(stage))}
    root, mesh = paths["/Asset"], paths["/Asset/Visual"]
    schemas = {text(schema, stage, root, i) for i in range(32)}
    assert schemas >= {"PhysicsMassAPI", "OmniPhysicsDeformableBodyAPI", "MaterialBindingAPI", "FuturePhysicsAPI"}
    mass = c.c_double()
    assert bind("number", c.c_int, ptr, size, string, c.POINTER(c.c_double))(stage, root, b"physics:mass", c.byref(mass))
    assert abs(mass.value - 2) < 1e-6
    target = bind("target", size, ptr, size, string, size, ptr, size)
    assert text(target, stage, root, b"physxDeformableBody:cookingSourceMesh", 0) == "/Asset/Visual"
    material = bind("material", size, ptr, size, string, ptr, size)
    assert text(material, stage, mesh, b"physics") == "/Asset/Soft"
    assert text(bind("purpose", size, ptr, size, ptr, size), stage, mesh) == "guide"
    units = Units()
    assert bind("units", c.c_int, ptr, c.POINTER(Units))(stage, c.byref(units))
    assert (units.meters, units.kilograms, units.rate, units.z_up) == (0.01, 0.001, 30, 1)
    matrix = (c.c_double * 16)()
    assert bind("world_transform", c.c_int, ptr, size, ptr)(stage, mesh, matrix)
    assert matrix[12:15] == [2, 3, 4]
    triangle = (c.c_int32 * 3)()
    assert bind("int3_array", size, ptr, size, string, ptr, size)(stage, mesh, b"omniphysics:restTriVtxIndices", triangle, 3) == 3
    assert triangle[:] == [0, 1, 2]
finally:
    bind("close", None, ptr)(stage)


class Skinning(c.Structure):
    _fields_ = [("geom_bind", c.c_double * 16), ("influences", c.c_int32), ("joints", c.c_int32),
                ("sub_shapes", c.c_int32), ("method", c.c_int32), ("varying", c.c_int32)]


class Influence(c.Structure):
    _fields_ = [("joint", c.c_int32), ("weight", c.c_float)]


class SubShape(c.Structure):
    _fields_ = [("shape", c.c_uint32), ("kind", c.c_int32), ("weight", c.c_float)]


def array(function, kind, *args):
    length = function(*args, None, 0)
    assert length != 2 ** (8 * c.sizeof(c.c_size_t)) - 1, (function, args)
    values = (kind * length)()
    assert function(*args, values, length) == length
    return list(values)


# UsdSkel ships registered: SkelRoot keeps its placement, and OpenUSD resolves the
# inherited binding, the prim's joint order, rigid influences, inbetweens and a
# sparse animation over the rest pose.
stage = open_stage(os.fsencode(Path(__file__).with_name("skel.usda")), c.byref(Budget(1_000, 1 << 20)), None, 0)
assert stage
try:
    paths = {text(prim_path, stage, i): i for i in range(count(stage))}
    rig, skel, bar = paths["/Rig"], paths["/Rig/Skel"], paths["/Rig/Bar"]
    matrix, reset = (c.c_double * 16)(), c.c_int()
    assert bind("local_transform", c.c_int, ptr, size, ptr, c.POINTER(c.c_int))(stage, rig, matrix, c.byref(reset))
    assert matrix[12:15] == [3, 0, 0], matrix[:]
    skinning_of = bind("skinning", c.c_int, ptr, size, c.POINTER(Skinning))
    skin = Skinning()
    assert skinning_of(stage, paths["/Loose"], c.byref(skin)) == -1
    assert skinning_of(stage, bar, c.byref(skin)) == 1
    assert (skin.influences, skin.joints, skin.sub_shapes, skin.method, skin.varying) == (1, 1, 3, 0, 0)
    assert text(bind("skinning_skeleton", size, ptr, size, ptr, size), stage, bar) == "/Rig/Skel"
    assert array(bind("skinning_joints", size, ptr, size, ptr, size), c.c_int32, stage, bar) == [1]
    influences = array(bind("skinning_influences", size, ptr, size, size, ptr, size), Influence, stage, bar, 3)
    assert [(i.joint, i.weight) for i in influences] == [(0, 1.0)] * 3
    subs = array(bind("skinning_sub_shapes", size, ptr, size, ptr, size), SubShape, stage, bar)
    assert [(s.shape, s.kind, s.weight) for s in subs] == [(0, 0, 0.0), (0, 2, 0.5), (0, 1, 1.0)]
    name = bind("skinning_sub_shape_name", size, ptr, size, size, ptr, size)
    assert [text(name, stage, bar, i) for i in range(3)] == ["Lift", "Lift:half", "Lift"]
    offsets = bind("skinning_offsets", size, ptr, size, size, c.c_int, ptr, size)
    assert [array(offsets, c.c_float, stage, bar, i, 0) for i in range(3)] == [[], [0, 0.25, 0], [0, 1, 0]]
    assert array(offsets, c.c_float, stage, bar, 2, 1) == []
    assert array(bind("skinning_point_indices", size, ptr, size, size, ptr, size), c.c_int32, stage, bar, 0) == [2]
    weights = bind("skinning_weights", size, ptr, size, c.c_int, ptr, size)
    bind("set_time", None, ptr, c.c_double)(stage, 5)
    assert array(weights, c.c_float, stage, bar, 0) == [0.5]
    assert array(weights, c.c_float, stage, bar, 1) == [0, 1, 0]
    assert array(bind("skeleton_parents", size, ptr, size, ptr, size), c.c_int32, stage, skel) == [-1, 0]
    times = bind("skeleton_times", size, ptr, size, c.c_int, ptr, size)
    assert array(times, c.c_double, stage, skel, 0) == array(times, c.c_double, stage, skel, 1) == [0, 10]
    transforms = bind("skeleton_transforms", size, ptr, size, c.c_int, ptr, size)
    binds = array(transforms, c.c_double, stage, skel, 0)
    assert binds[28:31] == [0, 1, 0], binds
    local = array(transforms, c.c_double, stage, skel, 1)
    # The root keeps its rest pose; the tip turns 45 degrees about Z at t = 5.
    assert local[:16] == [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], local[:16]
    assert abs(local[16] - 0.5 ** 0.5) < 1e-6 and abs(local[17] - 0.5 ** 0.5) < 1e-6 and local[28:31] == [0, 1, 0], local[16:]
finally:
    close(stage)


def build_usdc(nodes, specs):
    """Build an uncompressed Crate v0.3.0 layer for spec/children validation tests.

    nodes: nested tuple (path_index, elem_token, is_prop, [child_nodes...]) rooted at '/'.
    specs: list of (path_index, spec_type, [(field_name, kind, value), ...]).
    """
    tokens = [""]
    token_id = {"": 0}

    def intern(tok):
        if tok not in token_id:
            token_id[tok] = len(tokens)
            tokens.append(tok)
        return token_id[tok]

    def walk_tokens(node):
        _, elem, _, children = node
        if elem is not None:
            intern(elem)
        for child in children:
            walk_tokens(child)

    walk_tokens(nodes)

    body = bytearray(88)
    fields = []
    fieldsets = []
    spec_rows = []
    for path_idx, spec_type, spec_fields in specs:
        fs_start = len(fieldsets)
        for name, kind, value in spec_fields:
            key_idx = intern(name)
            if kind == "token_vec":
                offset = len(body)
                idxs = [intern(v) for v in value]
                body += struct.pack("<Q", len(idxs))
                for idx in idxs:
                    body += struct.pack("<I", idx)
                rep = (41 << 48) | offset
            elif kind == "specifier":
                rep = (1 << 62) | (42 << 48) | value
            elif kind == "variability":
                rep = (1 << 62) | (44 << 48) | value
            elif kind == "bool":
                rep = (1 << 62) | (1 << 48) | int(bool(value))
            elif kind == "token":
                rep = (1 << 62) | (11 << 48) | intern(value)
            else:
                raise ValueError(kind)
            fieldsets.append(len(fields))
            fields.append((key_idx, rep))
        fieldsets.append(0xFFFFFFFF)
        spec_rows.append((path_idx, fs_start, spec_type))

    sections = []

    def add_section(name, payload):
        start = len(body)
        body.extend(payload)
        sections.append((name, start, len(payload)))

    blob = b"".join(t.encode() + b"\x00" for t in tokens)
    add_section("TOKENS", struct.pack("<QQ", len(tokens), len(blob)) + blob)
    add_section("STRINGS", struct.pack("<Q", 0))
    add_section("FIELDS", struct.pack("<Q", len(fields)) +
                b"".join(struct.pack("<IIQ", 0, k, rep) for k, rep in fields))
    add_section("FIELDSETS", struct.pack("<Q", len(fieldsets)) +
                b"".join(struct.pack("<I", fi) for fi in fieldsets))

    num_paths = max(pi for pi, _, _ in specs) + 1
    paths_start = len(body)
    body += struct.pack("<Q", num_paths)

    def emit_paths(siblings):
        for i, (pi, elem, is_prop, children) in enumerate(siblings):
            has_child = bool(children)
            has_sibling = i + 1 < len(siblings)
            bits = (1 if has_child else 0) | (2 if has_sibling else 0) | (4 if is_prop else 0)
            body.extend(struct.pack("<IIB3x", pi, 0 if elem is None else intern(elem), bits))
            sib_pos = None
            if has_child and has_sibling:
                sib_pos = len(body)
                body.extend(struct.pack("<q", 0))
            if has_child:
                emit_paths(children)
            if sib_pos is not None:
                struct.pack_into("<q", body, sib_pos, len(body))

    emit_paths([nodes])
    sections.append(("PATHS", paths_start, len(body) - paths_start))
    add_section("SPECS", struct.pack("<Q", len(spec_rows)) +
                b"".join(struct.pack("<III", pi, fsi, st) for pi, fsi, st in spec_rows))

    toc_offset = len(body)
    body += struct.pack("<Q", len(sections))
    for name, start, length in sections:
        body += name.encode().ljust(16, b"\x00") + struct.pack("<qq", start, length)
    body[0:24] = b"PXR-USDC" + bytes([0, 3, 0, 0, 0, 0, 0, 0]) + struct.pack("<q", toc_offset)
    return bytes(body)


SPEC_ATTR, SPEC_PRIM, SPEC_PSEUDO, SPEC_VAR, SPEC_VSET = 1, 6, 7, 10, 11
BASE_TREE = (0, None, False, [
    (1, "Root", False, [
        (2, "Child", False, []),
        (3, "x", True, []),
        (4, "{mode=}", False, []),
        (5, "{mode=a}", False, [
            (6, "Inside", False, []),
            (7, "y", True, []),
        ]),
        (8, "{mode=1-b}", False, []),
    ]),
])


def base_specs():
    return [
        (0, SPEC_PSEUDO, [("primChildren", "token_vec", ["Root"])]),
        (1, SPEC_PRIM, [
            ("specifier", "specifier", 0),
            ("primChildren", "token_vec", ["Child"]),
            ("properties", "token_vec", ["x"]),
            ("variantSetChildren", "token_vec", ["mode"]),
        ]),
        (2, SPEC_PRIM, [("specifier", "specifier", 0)]),
        (3, SPEC_ATTR, [
            ("typeName", "token", "float"),
            ("variability", "variability", 0),
            ("custom", "bool", False),
        ]),
        (4, SPEC_VSET, [("variantChildren", "token_vec", ["a", "1-b"])]),
        (5, SPEC_VAR, [
            ("specifier", "specifier", 1),
            ("primChildren", "token_vec", ["Inside"]),
            ("properties", "token_vec", ["y"]),
        ]),
        (6, SPEC_PRIM, [("specifier", "specifier", 0)]),
        (7, SPEC_ATTR, [
            ("typeName", "token", "float"),
            ("variability", "variability", 0),
            ("custom", "bool", False),
        ]),
        (8, SPEC_VAR, [("specifier", "specifier", 1)]),
    ]


def replace_field(specs, path_idx, field_name, new_value):
    out = []
    for pi, st, fields in specs:
        if pi == path_idx:
            fields = [(k, kind, new_value if k == field_name else v) for k, kind, v in fields]
        out.append((pi, st, fields))
    return out


def replace_spec_type(specs, path_idx, new_type):
    return [(pi, new_type if pi == path_idx else st, fields) for pi, st, fields in specs]


with tempfile.TemporaryDirectory() as temporary:
    tmp = Path(temporary)
    localize = bind("localize_layer", c.c_int, string, ptr, ptr, ptr, size)
    resolve = c.CFUNCTYPE(size, ptr, string, ptr, size)(lambda *args: 0)
    error = c.create_string_buffer(1024)

    # Valid .usdc with prims, properties, variant sets, variants, and nested variant prims.
    valid = tmp / "valid.usdc"
    valid.write_bytes(build_usdc(BASE_TREE, base_specs()))
    assert localize(os.fsencode(valid), resolve, None, error, len(error)), error.value
    stage = open_stage(os.fsencode(valid), c.byref(Budget(100, 10000)), error, len(error))
    assert stage, error.value
    close(stage)

    # Corrupt children lists and spec types must be refused cleanly, never aborting.
    corrupt_cases = {
        "pseudoroot-empty-prim": replace_field(base_specs(), 0, "primChildren", ["Root", ""]),
        "pseudoroot-missing-prim": replace_field(base_specs(), 0, "primChildren", ["Root", "Ghost"]),
        "pseudoroot-dup-prim": replace_field(base_specs(), 0, "primChildren", ["Root", "Root"]),
        "pseudoroot-wrong-child-type": replace_spec_type(base_specs(), 1, SPEC_ATTR),
        "prim-wrong-child-type": replace_spec_type(base_specs(), 2, SPEC_ATTR),
        "variant-empty-prim": replace_field(base_specs(), 5, "primChildren", [""]),
        "variant-missing-prim": replace_field(base_specs(), 5, "primChildren", ["Ghost"]),
        "prim-empty-vset": replace_field(base_specs(), 1, "variantSetChildren", [""]),
        "prim-missing-vset": replace_field(base_specs(), 1, "variantSetChildren", ["ghost"]),
        "vset-empty-variant": replace_field(base_specs(), 4, "variantChildren", [""]),
        "vset-missing-variant": replace_field(base_specs(), 4, "variantChildren", ["ghost"]),
        "prim-empty-prop": replace_field(base_specs(), 1, "properties", [""]),
        "prim-missing-prop": replace_field(base_specs(), 1, "properties", ["ghost"]),
        "root-wrong-spec-type": replace_spec_type(base_specs(), 0, SPEC_PRIM),
        "prop-wrong-spec-type": replace_spec_type(base_specs(), 3, SPEC_PRIM),
    }
    for name, mutated in corrupt_cases.items():
        path = tmp / f"{name}.usdc"
        path.write_bytes(build_usdc(BASE_TREE, mutated))
        assert localize(os.fsencode(path), resolve, None, error, len(error)) == 0, name
        assert error.value, (name, "missing diagnostic")
        assert not open_stage(os.fsencode(path), c.byref(Budget(100, 10000)), error, len(error)), name

    # A corrupt .usdc inside a .usdz package must also be refused cleanly.
    bad_pkg = tmp / "corrupt.usdz"
    write_usdz(bad_pkg, [("root.usdc", build_usdc(BASE_TREE, corrupt_cases["pseudoroot-empty-prim"]))])
    assert localize(os.fsencode(bad_pkg), resolve, None, error, len(error)) == 0
    assert error.value
