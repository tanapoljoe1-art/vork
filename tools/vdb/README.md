# VDB conversion

`vork setup` installs the version-matched converter for a release build. For a development build,
build `vork-vdb` with CMake against OpenVDB 13.1 carrying the patches in `dist/vdb/patches/`
(as built by `scripts/build-vdb`), matching NanoVDB headers, zlib and Blosc. Set `VORK_VDB`
to the installed binary. No dependencies are downloaded by the renderer or CMake. OpenVDB/NanoVDB
are Apache-2.0; system transitive libraries are Boost (BSL), TBB (Apache-2.0), Imath (BSD),
Blosc (BSD) and zlib. No Blender code is used.

For a standalone OpenVDB installation, point CMake at its installed find modules
and the matching NanoVDB header root (the directory containing `nanovdb/`):

```sh
cmake -S tools/vdb -B build/vdb -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$OPENVDB_PREFIX" \
  -DCMAKE_MODULE_PATH="$OPENVDB_PREFIX/lib/cmake/OpenVDB" \
  -DNANOVDB_INCLUDE_DIR="$NANOVDB_ROOT"
cmake --build build/vdb --target vork-vdb vork-vdb-fixture
export VORK_VDB="$PWD/build/vdb/vork-vdb"
```

`vork-vdb --version` prints `vork-vdb 1` to stdout and exits successfully.
The number identifies the converter protocol.

`vork-vdb FILE GRID f32|vec3` selects a field, converts OpenVDB to NanoVDB and
writes the private `VORKVDB1` stream: width u32, payload bytes u32, six f32 bounds,
then NanoVDB bytes (all little endian). Diagnostics go to stderr. `.vdb` maps must
be affine. The renderer can also load raw single-grid NanoVDB buffers directly.

`raw-fixture.py` generates the tiny scalar/vector root-tile fixtures used by the
GPU sampler test and `scenes/nodes/medium-grids.json`. The nonidentity map,
sparse background and tile boundary test both coordinate conversion and filtering.
`vork-vdb-fixture` generates a spherical OpenVDB fixture for converter testing.
The C++ converter requires those native dependencies; pure raw-grid tests do not.

PNanoVDB 13.1 source: https://github.com/AcademySoftwareFoundation/openvdb/blob/v13.1.0/nanovdb/nanovdb/PNanoVDB.h
Vendored license: `libraries/std/third_party/OpenVDB-LICENSE`.

Build with `scripts/build-vdb --fixture` to also produce `vork-vdb-witness`.
Run `vork-vdb-witness DIRECTORY` and copy `witness.json` and `witness.slang` there.
The tool writes a real OpenVDB file and two raw NanoVDB grids exported from
the same in-memory fields. The grid map has 0.025-unit voxels, a 0.41-radian
Z rotation and a translation. The temperature grid covers an emission-only
pocket outside the density field. Render `witness.json` with std/path, then
set both buffer files to `witness.vdb` and render again with the same settings.
