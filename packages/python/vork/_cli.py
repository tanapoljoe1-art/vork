"""Resolve the release wheel's native renderer and forward CLI arguments."""
import errno
import os
from pathlib import Path
import subprocess
import sys

from ._engine import resolve_renderer as executable
from ._version import VERSION


def _cache_root():
    if sys.platform == 'darwin':
        return Path.home() / 'Library/Caches'
    if sys.platform == 'win32':
        configured = os.environ.get('LOCALAPPDATA')
        fallback = Path.home() / 'AppData/Local'
    else:
        configured = os.environ.get('XDG_CACHE_HOME')
        fallback = Path.home() / '.cache'
    return Path(configured) if configured and Path(configured).is_absolute() else fallback


def _lock(file):
    if os.name == 'nt':
        import msvcrt
        import time
        while True:
            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError as error:
                if error.errno != errno.EACCES:
                    raise
                time.sleep(0.1)
    else:
        import fcntl
        fcntl.flock(file, fcntl.LOCK_EX)


def installed_renderer():
    windows = os.name == 'nt'
    prefix = _cache_root() / 'vork' / 'releases' / VERSION
    binary = prefix / ('vork.exe' if windows else 'bin/vork')
    if binary.is_file():
        return str(binary)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock outside the tree the installer replaces. Closing releases it.
    with (prefix.parent / (VERSION + '.lock')).open('a+b') as lock:
        _lock(lock)
        if binary.is_file():
            return str(binary)
        scripts = Path(__file__).parent
        command = (['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
                    '-File', str(scripts / 'install.ps1')] if windows else
                   ['sh', str(scripts / 'install.sh')])
        env = dict(os.environ, VERSION=VERSION, PREFIX=str(prefix),
                   VORK_NO_MODIFY_PATH='1', VORK_SKIP_SETUP='1')
        stream = sys.stderr
        try:
            output = stream.fileno() if stream is not None else subprocess.DEVNULL
        except (AttributeError, OSError, ValueError):
            output = subprocess.PIPE
        result = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT)
        if result.stdout:
            stream.write(result.stdout.decode(errors='replace'))
        result.check_returncode()
    return str(binary)


def main():
    try:
        binary = executable()
    except subprocess.CalledProcessError as error:
        return error.returncode
    except RuntimeError as error:
        if sys.stderr is not None:
            print(error, file=sys.stderr)
        return 1
    if os.name == 'nt':
        return subprocess.call([binary, *sys.argv[1:]])
    os.execv(binary, [binary, *sys.argv[1:]])
