#!/usr/bin/env python3
"""Validated build-time Slang cache. No driver binaries or runtime receipts."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time
import zipfile
import zlib
from shader_compiler import toolchain, toolchain_stamp


def digest(data):
    return hashlib.sha256(data).hexdigest()


def host_identity():
    if sys.platform == 'win32':
        # platform.platform() queries WMI for the CPU model on Python 3.12.
        # The OS version and Python architecture do not depend on WMI availability.
        return sys.getwindowsversion().platform_version, sysconfig.get_platform()
    return platform.platform(), platform.machine()


@contextlib.contextmanager
def locked(path):
    with path.open('a+b') as file:
        if os.name == 'nt':
            with windows_lock(file):
                yield
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX)
            yield


@contextlib.contextmanager
def windows_lock(file):
    import ctypes
    from ctypes import wintypes
    import msvcrt

    class Overlapped(ctypes.Structure):
        _fields_ = [('Internal', ctypes.c_size_t), ('InternalHigh', ctypes.c_size_t),
                    ('Offset', wintypes.DWORD), ('OffsetHigh', wintypes.DWORD),
                    ('hEvent', wintypes.HANDLE)]

    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    lock = kernel32.LockFileEx
    lock.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                     wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(Overlapped)]
    lock.restype = wintypes.BOOL
    unlock = kernel32.UnlockFileEx
    unlock.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                       wintypes.DWORD, ctypes.POINTER(Overlapped)]
    unlock.restype = wintypes.BOOL

    # Lock byte zero on the live handle, even for an empty lock file. The
    # synchronous handle lets Windows wait for contention without a retry limit.
    handle = msvcrt.get_osfhandle(file.fileno())
    exclusive = 0x2  # LOCKFILE_EXCLUSIVE_LOCK
    if not lock(handle, exclusive, 0, 1, 0, ctypes.byref(Overlapped())):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        if not unlock(handle, 0, 1, 0, ctypes.byref(Overlapped())):
            raise ctypes.WinError(ctypes.get_last_error())


def snapshot(compiler, args):
    includes = [Path(args[i + 1]).resolve() for i, arg in enumerate(args) if arg == '-I']
    native = '-reflection-json' in args
    def label(path):
        path = path.resolve()
        if native:
            for i, root in enumerate(includes):
                if path.is_relative_to(root):
                    return f'<include:{i}>/' + path.relative_to(root).as_posix()
        return str(path)
    with tempfile.TemporaryDirectory(prefix='vork-slang-key-') as temporary:
        work = Path(temporary)
        command = args.copy()
        for flag in ('-o', '-reflection-json'):
            if flag in command:
                index = command.index(flag) + 1
                command[index] = str(work / ('capture-output' + Path(command[index]).suffix))
        repro = work / 'capture.repro'
        for tail in ([*command, '-no-codegen', '-dump-repro', str(repro)], ['-extract-repro', str(repro)]):
            result = subprocess.run([str(compiler), *tail], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if result.returncode:
                return None
        section = ''; files = []; stamps = []
        for line in (work / 'capture/manifest.txt').read_text().splitlines():
            if line.startswith('['):
                section = line
            elif section == '[files]' and line:
                name, origin = line.split(' -> ', 1)
                path = Path(origin).resolve()
                data = (work / 'capture' / name).read_bytes()
                if any(token in data for token in (b'__FILE__', b'__FILE_NAME__', b'__BASE_FILE__', b'__DATE__', b'__TIME__', b'__TIMESTAMP__', b'##')):
                    return None
                stat = path.stat()
                stamp = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                if path.read_bytes() != data or not current([stamp]):
                    return None
                stamps.append(stamp)
                files.append((label(path), digest(data)))
        if not files:
            return None
        # Re-capture on every lookup includes new/shadowing imports. Directory
        # stamps additionally reject ABA edits during compilation/publication.
        for root in includes:
            for path in [root, *(p for p in root.rglob('*') if p.is_dir())]:
                stat = path.stat()
                stamps.append((str(path), stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns))
        normalized = []; i = 0
        while i < len(args):
            arg = args[i]
            if native and arg in ('-o', '-reflection-json', '-I'):
                normalized += [arg, '<output>' if arg != '-I' else f'<include:{includes.index(Path(args[i+1]).resolve())}>']
                i += 2
            else:
                normalized.append(label(Path(arg)) if i == 0 else arg)
                i += 1
        return (normalized, sorted(files)), sorted(stamps)


def identity_compiler(compiler):
    compiler = compiler.resolve()
    real = os.environ.get('VORK_BUILD_REAL_SLANGC')
    candidates = [Path(real).resolve()] if real else []
    sibling = compiler.with_name(compiler.name + '.real')
    if sibling.is_file():
        candidates.append(sibling.resolve())
    codegen = compiler.with_name('slang-codegen')
    for candidate in candidates:
        # The VM's guard executes this same native binary after admission.
        if candidate == sibling and codegen.is_file() and codegen.samefile(candidate):
            return candidate
    return compiler


def restore(entry, outputs, key):
    try:
        with zipfile.ZipFile(io.BytesIO(entry.read_bytes())) as archive:
            manifest = json.loads(archive.read('manifest.json'))
            data = [archive.read(str(i)) for i in range(len(outputs))]
        if manifest['key'] != key or len(manifest['files']) != len(outputs):
            return False
        if [digest(value) for value in data] != manifest['files']:
            return False
        for output, value in zip(outputs, data):
            with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as file:
                temporary = Path(file.name); file.write(value)
            os.replace(temporary, output)
        return True
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile, zlib.error):
        return False


def supported(args):
    pairs = {'-I', '-target', '-entry', '-stage', '-warnings-as-errors', '-fp-mode',
             '-line-directive-mode', '-o', '-reflection-json'}
    singles = {'-matrix-layout-row-major', '-zero-initialize', '-O0', '-O1', '-O2', '-O3',
               '-emit-spirv-directly', '-fvk-use-entrypoint-name'}
    if not args or '-target' not in args or '-reflection-json' not in args or '-o' not in args:
        return False
    if any(args.count(flag) != 1 or args.index(flag) + 1 == len(args) for flag in ('-target', '-reflection-json', '-o')):
        return False
    target = args[args.index('-target') + 1]
    if target not in ('spirv', 'metal'):
        return False
    if target == 'metal' and '-line-directive-mode' not in args:
        return False
    if '-line-directive-mode' in args and (args.index('-line-directive-mode') + 1 == len(args) or args[args.index('-line-directive-mode') + 1] != 'none'):
        return False
    i = 1
    while i < len(args):
        if any(token in args[i] for token in ('__FILE__', '__FILE_NAME__', '__BASE_FILE__', '__DATE__', '__TIME__', '__TIMESTAMP__', '##')):
            return False
        if args[i] in pairs and i + 1 < len(args):
            i += 2
        elif args[i] in singles or args[i].startswith('-D'):
            i += 1
        else:
            return False
    return True


def native_libraries():
    environment = {k: v for k, v in os.environ.items() if k.startswith(('SLANG', 'LD_', 'DYLD_'))}
    # Cargo adds proc-macro and rustc libraries to the native search path.
    # Hash loader overrides in order, excluding Rust's hash-named libraries
    # and rustc's private LLVM. Slang cannot load either by those names.
    rust_library = re.compile(r'lib[\w]+-[0-9a-f]{16}\.(?:so|dylib)|libLLVM[.-][\w.-]+-rust-[\w.-]+')
    libraries = []
    for value in ('LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH', 'DYLD_FALLBACK_LIBRARY_PATH'):
        for directory in os.environ.get(value, '').split(os.pathsep):
            if not directory:
                continue
            path = Path(directory)
            if path.is_dir():
                files = [(p.name, digest(p.read_bytes())) for p in sorted(path.iterdir())
                         if p.is_file() and ('.so' in p.name or p.suffix in ('.dll', '.dylib'))
                         and not rust_library.fullmatch(p.name)]
                if files:
                    libraries.append((str(path.resolve()), files))
        environment.pop(value, None)
    if environment:
        return None
    return libraries

def current(stamps):
    for row in stamps:
        try:
            stat = Path(row[0]).stat()
            actual = (row[0], stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if len(row) == 4:
                actual = (row[0], stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns)
            if tuple(row) != actual:
                return False
        except OSError:
            return False
    return True


def run(root, compiler, args, *, log_events=True):
    started = time.monotonic()
    # Only the renderer's known output-producing commands enter this tool.
    # Unknown/path-sensitive commands still execute normally.
    # A depfile describes the checkout consuming a hit. Keep it out of the
    # portable key and reconstruct it from this lookup's compiler capture.
    capture_args = args.copy()
    depfile = None
    if capture_args.count('-depfile') == 1:
        i = capture_args.index('-depfile')
        if i + 1 < len(capture_args):
            depfile = Path(capture_args[i + 1])
            del capture_args[i:i + 2]
    if not supported(capture_args) or any(os.environ.get(k) for k in ('LD_PRELOAD', 'LD_AUDIT', 'DYLD_INSERT_LIBRARIES')):
        return subprocess.call([str(compiler), *args])
    outputs = [Path(args[args.index(flag) + 1]) for flag in ('-o', '-reflection-json') if flag in args]
    try:
        before = snapshot(compiler, capture_args)
        native = identity_compiler(compiler)
        identity = toolchain(native)
    except (OSError, ValueError):
        before = None
    if before is None:
        return subprocess.call([str(compiler), *args])
    libraries = native_libraries()
    if libraries is None:
        return subprocess.call([str(compiler), *args])
    key = digest(json.dumps([digest(Path(__file__).read_bytes()), *host_identity(), identity, libraries, before[0]], sort_keys=True).encode())
    code = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        with locked(root / (key + '.lock')):
            entry = root / (key + '.zip')
            if current(before[1]) and toolchain(native) == identity and native_libraries() == libraries and restore(entry, outputs, key):
                if depfile is not None:
                    def escape(path):
                        return re.sub(r'([\\ :#\[\]])', r'\\\1', str(path)).replace('$', '$$')
                    files = [escape(stamp[0]) for stamp in before[1] if len(stamp) == 5]
                    depfile.write_text(escape(outputs[0]) + ': ' + ' '.join(files) + '\n')
                event = 'hit'
                code = 0
                os.utime(entry, None)
            else:
                event = 'miss'
                code = subprocess.call([str(compiler), *args])
                # The capture already resolved every input. File/directory ctime
                # stamps reject concurrent edits without a second compiler parse.
                if code == 0 and current(before[1]) and toolchain(native) == identity and native_libraries() == libraries:
                    with tempfile.TemporaryDirectory(prefix=key + '.', dir=root) as temporary:
                        staged = Path(temporary) / 'entry.zip'
                        hashes = []
                        payload = io.BytesIO()
                        with zipfile.ZipFile(payload, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                            for i, output in enumerate(outputs):
                                data = output.read_bytes()
                                hashes.append(digest(data))
                                archive.writestr(str(i), data)
                            archive.writestr('manifest.json', json.dumps(dict(key=key, files=hashes)))
                        # Readers on another host may not share this host's
                        # flock. One atomic file replacement publishes both
                        # outputs together even when two hosts miss the key.
                        staged.write_bytes(payload.getbuffer())
                        staged.replace(entry)
            if log_events:
                with locked(root / 'events.lock'), (root / 'events.jsonl').open('a') as log:
                    log.write(json.dumps(dict(event=event, key=key, source=args[0], output=str(outputs[0]), args=args, seconds=time.monotonic()-started, time=time.time())) + '\n')
    except (OSError, ValueError) as error:
        print(f'Slang shared cache: {error}', file=sys.stderr)
        if code is None:
            return subprocess.call([str(compiler), *args])
    return code


def cache_entry_stat(entry, key):
    """Return the last-use timestamp and bytes of a cache-owned entry."""
    try:
        info = entry.lstat()
        if entry.suffix == '.zip':
            if stat.S_ISREG(info.st_mode):
                return info.st_mtime_ns, info.st_size
            return None
        if not stat.S_ISDIR(info.st_mode):
            return None
        manifest = entry / 'manifest.json'
        files = {path.name: path.lstat() for path in entry.iterdir()}
        # The old writer always published a shader and its reflection together.
        # Only delete directories with that exact layout and a matching receipt.
        if files.keys() != {'manifest.json', '0', '1'} or not all(
            stat.S_ISREG(file.st_mode) for file in files.values()
        ):
            return None
        receipt = json.loads(manifest.read_text())
        if not isinstance(receipt, dict) or receipt.get('key') != key:
            return None
        hashes = receipt.get('files')
        if not isinstance(hashes, list) or len(hashes) != 2 or not all(
            isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) for value in hashes
        ):
            return None
        return files['manifest.json'].st_mtime_ns, sum(file.st_size for file in files.values())
    except (OSError, ValueError):
        return None


def prune(root, limit=2 * 1024**3):
    entries = []
    for entry in root.glob('*'):
        key = entry.stem if entry.suffix == '.zip' else entry.name
        if re.fullmatch('[0-9a-f]{64}', key) and (info := cache_entry_stat(entry, key)):
            age, size = info
            entries.append((age, entry, key, size))
    total = sum(size for _, _, _, size in entries)
    for age, entry, key, size in sorted(entries):
        if total <= limit:
            break
        # Do not unlink locks. A process already waiting holds the inode.
        with locked(root / (key + '.lock')):
            current_info = cache_entry_stat(entry, key)
            if current_info != (age, size):
                total += (current_info[1] if current_info else 0) - size
                continue
            try:
                if entry.suffix == '.zip':
                    entry.unlink()
                else:
                    shutil.rmtree(entry)
                total -= size
            except FileNotFoundError:
                pass


if __name__ == '__main__':
    if sys.argv[1] == '--identity':
        compiler = identity_compiler(Path(sys.argv[2]))
        before = toolchain_stamp(compiler)
        identity = toolchain(compiler)
        if before != toolchain_stamp(compiler):
            raise SystemExit('compiler changed while fingerprinting')
        print(json.dumps(dict(digest=identity, stamp=before)))
        raise SystemExit(0)
    if sys.argv[1] == '--prune':
        prune(Path(sys.argv[2]))
        raise SystemExit(0)
    if sys.argv[1] == '--shared':
        root, compiler = map(Path, sys.argv[2:4])
        args = sys.argv[4:]
        fallback_path = os.environ.pop('VORK_BUILD_DYLD_FALLBACK_LIBRARY_PATH', None)
        if fallback_path is not None:
            os.environ['DYLD_FALLBACK_LIBRARY_PATH'] = fallback_path
        try:
            result = run(root, compiler, args, log_events=os.environ.get('VORK_SLANG_CACHE_TRACE') == '1')
        except (OSError, ValueError) as error:
            print(f'Slang shared cache: {error}', file=sys.stderr)
            result = subprocess.call([str(compiler), *args])
        raise SystemExit(result)
    raise SystemExit(run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]))
