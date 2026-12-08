"""Build and package the bridge against a release-built v25.11 SDK."""
import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

parser = argparse.ArgumentParser()
parser.add_argument("sdk", type=Path)
parser.add_argument("openusd_source", type=Path)
parser.add_argument("tbb_source", type=Path)
parser.add_argument("archive", type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
native = root / "crates/vork-render/native/usd"
sdk = args.sdk.resolve()
windows = platform.system() == "Windows"
linux = platform.system() == "Linux"


def relocate_macos(lib):
    libraries = sorted(lib.glob("*.dylib"))
    names = {library.name for library in libraries}
    for library in libraries:
        arch = subprocess.check_output(["lipo", "-archs", library], text=True).strip()
        if arch != "arm64":
            raise RuntimeError(f"{library.name}: expected arm64, found {arch}")
        changes = ["-id", f"@loader_path/{library.name}"]
        linked = subprocess.check_output(["otool", "-L", library], text=True)
        # The first entry is the dylib's own ID.
        for row in linked.splitlines()[2:]:
            dependency = row.strip().split(" (compatibility version", 1)[0]
            name = Path(dependency).name
            if name in names:
                relocated = f"@loader_path/{name}"
                if dependency != relocated:
                    changes.extend(["-change", dependency, relocated])
            elif not dependency.startswith(("/usr/lib/", "/System/Library/")):
                raise RuntimeError(f"{library.name}: unbundled dependency {dependency}")
        commands = subprocess.check_output(["otool", "-l", library], text=True)
        for rpath in re.findall(r"cmd LC_RPATH\s+cmdsize \d+\s+path (.+) \(offset \d+\)", commands):
            if rpath != "@loader_path":
                changes.extend(["-delete_rpath", rpath])
        subprocess.run(["install_name_tool", *changes, library], check=True)
        subprocess.run(["codesign", "--force", "--sign", "-", library], check=True)
        subprocess.run(["codesign", "--verify", "--strict", library], check=True)


libraries = Path(__file__).with_name("runtime-modules.txt").read_text().split()
with tempfile.TemporaryDirectory() as work:
    work = Path(work)
    build = work / "build"
    pack = work / "runtime"
    lib = pack / "lib"
    licenses = pack / "licenses"
    lib.mkdir(parents=True)
    licenses.mkdir()
    if windows:
        config = ["-G", "Visual Studio 17 2022", "-A", "x64"]
    elif linux:
        config = ["-DCMAKE_BUILD_TYPE=Release"]
    else:
        minimum = (root / "dist/macos-minimum.txt").read_text().strip()
        config = [
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_OSX_ARCHITECTURES=arm64",
            f"-DCMAKE_OSX_DEPLOYMENT_TARGET={minimum}",
            "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-headerpad_max_install_names",
        ]
    subprocess.run(["cmake", "-S", native, "-B", build, f"-DCMAKE_PREFIX_PATH={sdk}",
                    f"-DCMAKE_INSTALL_PREFIX={pack}", *config], check=True)
    subprocess.run(["cmake", "--build", build, "--config", "Release", "--target", "install"], check=True)
    if windows:
        shutil.move(pack / "bin/vork_usd_reader.dll", lib)
        shutil.rmtree(pack / "bin")
        shutil.copy2(sdk / "bin/tbb12.dll", lib)
    elif linux:
        shutil.copy2(sdk / "lib/libtbb.so.12", lib)
    else:
        shutil.copy2((sdk / "lib/libtbb.12.dylib").resolve(), lib / "libtbb.12.dylib")
    extension = "so" if linux else "dylib"
    for name in libraries:
        library = f"usd_{name}.dll" if windows else f"libusd_{name}.{extension}"
        shutil.copy2(sdk / "lib" / library, lib)
        resources = sdk / "lib/usd" / name
        if resources.exists():
            shutil.copytree(resources, lib / "usd" / name)
    shutil.copy2(args.openusd_source / "LICENSE.txt", licenses / "OpenUSD-LICENSE.txt")
    shutil.copy2(args.openusd_source / "NOTICE.txt", licenses / "OpenUSD-NOTICE.txt")
    shutil.copy2(args.tbb_source / "LICENSE.txt", licenses / "oneTBB-LICENSE.txt")
    subprocess.run([sys.executable, Path(__file__).with_name("install-schemas.py"), pack], check=True)
    if windows:
        sys.path.insert(0, str(root / "scripts"))
        from msvc_runtime import ship_vc_runtime
        vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        vs = Path(subprocess.check_output([vswhere, "-latest", "-products", "*", "-property", "installationPath"],text=True).strip())
        version = (vs/"VC/Auxiliary/Build/Microsoft.VCRedistVersion.default.txt").read_text().strip()
        crt, = (vs/"VC/Redist/MSVC"/version/"x64").glob("Microsoft.VC*.CRT")
        ship_vc_runtime(lib, crt)
        shutil.copy2(root/"dist/licenses/msvc-runtime.txt",licenses)
    elif linux:
        subprocess.run(["cmake", f"-Dlibdir={lib}", "-P", Path(__file__).with_name("relocate-linux.cmake")], check=True)
        subprocess.run(["strip", "--strip-unneeded", *lib.glob("*.so")], check=True)
    else:
        relocate_macos(lib)
    with tarfile.open(args.archive, "w:gz") as archive:
        for member in sorted(pack.rglob("*")):
            archive.add(member, member.relative_to(pack), recursive=False)
    installed = work / "installed"
    start = time.monotonic()
    with tarfile.open(args.archive) as archive:
        archive.extractall(installed)
    duration = time.monotonic() - start
    reader = "vork_usd_reader.dll" if windows else f"libvork_usd_reader.{extension}"
    if linux:
        subprocess.run([sys.executable, native / "tests/linux-package.py", installed / "lib" / reader], check=True)
    subprocess.run([sys.executable, native / "tests/composition.py", installed / "lib" / reader], check=True, cwd=installed)
    print("archive bytes", args.archive.stat().st_size, "installed file bytes",
          sum(p.stat().st_size for p in installed.rglob("*") if p.is_file()), "unpack seconds", duration)
