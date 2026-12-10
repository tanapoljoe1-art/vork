"""Verify tools/vdb CMake configure re-probes OpenVDB stream-bounds support."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
VDB_SOURCE = ROOT / "tools/vdb"

PATCHED_HEADER = (
    "#pragma once\n"
    "#include <cstdint>\n"
    "#include <istream>\n"
    "namespace openvdb {\n"
    "namespace io {\n"
    "void checkStreamAvailable(std::istream&, uint64_t numBytes);\n"
    "}\n"
    "}\n"
)

UNPATCHED_HEADER = (
    "#pragma once\n"
    "namespace openvdb {\n"
    "namespace io {\n"
    "// Unpatched OpenVDB 13.1 without checkStreamAvailable.\n"
    "}\n"
    "}\n"
)


@unittest.skipUnless(shutil.which("cmake"), "cmake not installed")
class VdbConfigureGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmpdir.name)

        stub_src = cls.tmp / "stubs"
        stub_src.mkdir()
        (stub_src / "patched.cc").write_text(
            "#include <cstdint>\n"
            "#include <istream>\n"
            "namespace openvdb { namespace io {\n"
            "void checkStreamAvailable(std::istream&, uint64_t) {}\n"
            "} }\n",
            encoding="utf-8",
        )
        (stub_src / "unpatched.cc").write_text(
            "namespace openvdb { namespace io { void unpatched_stub() {} } }\n",
            encoding="utf-8",
        )
        (stub_src / "blosc.cc").write_text('extern "C" void blosc_stub() {}\n', encoding="utf-8")
        (stub_src / "z.cc").write_text('extern "C" void zlib_stub() {}\n', encoding="utf-8")
        (stub_src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.20)\n"
            "project(vork_vdb_probe_stubs LANGUAGES CXX)\n"
            "set(CMAKE_CXX_STANDARD 17)\n"
            "add_library(openvdb_patched STATIC patched.cc)\n"
            "add_library(openvdb_unpatched STATIC unpatched.cc)\n"
            "add_library(blosc STATIC blosc.cc)\n"
            "add_library(z STATIC z.cc)\n",
            encoding="utf-8",
        )

        stub_build = cls.tmp / "stubs-build"
        subprocess.run(
            ["cmake", "-S", str(stub_src), "-B", str(stub_build), "-DCMAKE_BUILD_TYPE=Release"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["cmake", "--build", str(stub_build), "--config", "Release"],
            check=True,
            capture_output=True,
            text=True,
        )

        def find_lib(name):
            for candidate in (
                stub_build / f"lib{name}.a",
                stub_build / f"{name}.lib",
                stub_build / "Release" / f"{name}.lib",
                stub_build / "Release" / f"lib{name}.a",
            ):
                if candidate.is_file():
                    return candidate
            raise FileNotFoundError(f"built stub library for {name} not found under {stub_build}")

        cls.patched_lib = find_lib("openvdb_patched")
        cls.unpatched_lib = find_lib("openvdb_unpatched")
        cls.blosc_lib = find_lib("blosc")
        cls.zlib_lib = find_lib("z")

        cls.common_inc = cls.tmp / "common-include"
        (cls.common_inc / "nanovdb").mkdir(parents=True)
        (cls.common_inc / "blosc.h").write_text("// stub\n", encoding="utf-8")
        (cls.common_inc / "zlib.h").write_text('#define ZLIB_VERSION "1.3.1"\n', encoding="utf-8")
        (cls.common_inc / "nanovdb/NanoVDB.h").write_text("// stub\n", encoding="utf-8")

        cls.patched_dir = cls._make_openvdb_package("openvdb-patched", PATCHED_HEADER, cls.patched_lib)
        cls.unpatched_dir = cls._make_openvdb_package("openvdb-unpatched", UNPATCHED_HEADER, cls.unpatched_lib)
        cls.header_only_dir = cls._make_openvdb_package("openvdb-header-only", PATCHED_HEADER, cls.unpatched_lib)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    @classmethod
    def _make_openvdb_package(cls, name, header_text, library_path):
        prefix = cls.tmp / name
        (prefix / "include/openvdb/io").mkdir(parents=True)
        (prefix / "lib/cmake/OpenVDB").mkdir(parents=True)
        (prefix / "include/openvdb/io/io.h").write_text(header_text, encoding="utf-8")
        local_lib = prefix / "lib" / library_path.name
        shutil.copy2(library_path, local_lib)
        (prefix / "lib/cmake/OpenVDB/OpenVDBConfigVersion.cmake").write_text(
            'set(PACKAGE_VERSION "13.1.0")\n'
            "set(PACKAGE_VERSION_COMPATIBLE TRUE)\n"
            "set(PACKAGE_VERSION_EXACT TRUE)\n",
            encoding="utf-8",
        )
        (prefix / "lib/cmake/OpenVDB/OpenVDBConfig.cmake").write_text(
            'set(OpenVDB_VERSION "13.1.0")\n'
            "if(NOT TARGET OpenVDB::openvdb)\n"
            "  add_library(OpenVDB::openvdb STATIC IMPORTED)\n"
            "endif()\n"
            "set_target_properties(OpenVDB::openvdb PROPERTIES\n"
            f'  IMPORTED_LOCATION "${{CMAKE_CURRENT_LIST_DIR}}/../../{local_lib.name}"\n'
            '  INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/../../../include"\n'
            ")\n",
            encoding="utf-8",
        )
        return prefix / "lib/cmake/OpenVDB"

    def _configure(self, build_dir, extra_args, include_common=True):
        cmd = ["cmake", "-S", str(VDB_SOURCE), "-B", str(build_dir)]
        if include_common:
            cmd.extend([
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_TESTING=OFF",
                f"-DBLOSC_INCLUDE_DIR={self.common_inc.as_posix()}",
                f"-DBLOSC_LIBRARY={self.blosc_lib.as_posix()}",
                f"-DZLIB_INCLUDE_DIR={self.common_inc.as_posix()}",
                f"-DZLIB_LIBRARY={self.zlib_lib.as_posix()}",
                f"-DNANOVDB_INCLUDE_DIR={self.common_inc.as_posix()}",
            ])
        cmd.extend(extra_args)
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_reconfigure_patched_then_unpatched_fails(self):
        build_dir = self.tmp / "build-patched-then-unpatched"
        first = self._configure(build_dir, [f"-DOpenVDB_DIR={self.patched_dir.as_posix()}"])
        self.assertEqual(first.returncode, 0, msg=first.stdout + first.stderr)

        second = self._configure(
            build_dir,
            [f"-DOpenVDB_DIR={self.unpatched_dir.as_posix()}"],
            include_common=False,
        )
        self.assertNotEqual(second.returncode, 0, msg="reconfiguring against unpatched OpenVDB must fail")
        self.assertIn("missing vork's stream-bounds patch", second.stderr)
        self.assertIn("openvdb::io::checkStreamAvailable", second.stderr)

        third = self._configure(
            build_dir,
            [f"-DOpenVDB_DIR={self.patched_dir.as_posix()}"],
            include_common=False,
        )
        self.assertEqual(third.returncode, 0, msg=third.stdout + third.stderr)

    def test_reconfigure_patched_then_header_only_unpatched_library_fails(self):
        build_dir = self.tmp / "build-header-only"
        first = self._configure(build_dir, [f"-DOpenVDB_DIR={self.patched_dir.as_posix()}"])
        self.assertEqual(first.returncode, 0, msg=first.stdout + first.stderr)

        second = self._configure(
            build_dir,
            [f"-DOpenVDB_DIR={self.header_only_dir.as_posix()}"],
            include_common=False,
        )
        self.assertNotEqual(second.returncode, 0, msg="unpatched library with patched header must fail at link probe")
        self.assertIn("missing vork's stream-bounds patch", second.stderr)

    def test_cli_cache_override_cannot_bypass_probe(self):
        build_dir = self.tmp / "build-cli-override"
        result = self._configure(
            build_dir,
            [
                f"-DOpenVDB_DIR={self.unpatched_dir.as_posix()}",
                "-DVORK_OPENVDB_HAS_STREAM_BOUNDS=1",
            ],
        )
        self.assertNotEqual(result.returncode, 0, msg="-DVORK_OPENVDB_HAS_STREAM_BOUNDS=1 must not bypass probe")
        self.assertIn("missing vork's stream-bounds patch", result.stderr)

    def test_in_place_unpatched_replacement_fails_on_reconfigure(self):
        mutable_dir = self._make_openvdb_package("openvdb-mutable", PATCHED_HEADER, self.patched_lib)
        prefix = mutable_dir.parents[2]
        build_dir = self.tmp / "build-in-place"

        first = self._configure(build_dir, [f"-DOpenVDB_DIR={mutable_dir.as_posix()}"])
        self.assertEqual(first.returncode, 0, msg=first.stdout + first.stderr)

        # Overwrite the installed header and static library in place with unpatched ones.
        (prefix / "include/openvdb/io/io.h").write_text(UNPATCHED_HEADER, encoding="utf-8")
        shutil.copy2(self.unpatched_lib, prefix / "lib" / self.patched_lib.name)

        second = self._configure(build_dir, [], include_common=False)
        self.assertNotEqual(second.returncode, 0, msg="in-place replacement with unpatched OpenVDB must fail")
        self.assertIn("missing vork's stream-bounds patch", second.stderr)


if __name__ == "__main__":
    unittest.main()
