"""Release targets and their registry packaging metadata."""

import gzip
import hashlib
import lzma
import os
from pathlib import Path
import platform

# Registry builds and npm publication use declaration order.
TARGETS = {
    'linux-x64': ('linux', 'x64', 'manylinux_2_35_x86_64'),
    'darwin-arm64': ('darwin', 'arm64', None),  # tag comes from the Mach-O minimum
    'windows-x64': ('win32', 'x64', 'win_amd64'),
}
WINDOWS = 'windows-x64'
# Archive manifests historically list Darwin last.
PLATFORMS = tuple(sorted(TARGETS, key=lambda platform: TARGETS[platform][0] == 'darwin'))
HOST_TARGETS = {
    ('Linux', 'x86_64'): 'linux-x64',
    ('Darwin', 'arm64'): 'darwin-arm64',
    ('Windows', 'amd64'): 'windows-x64',
}
MAX_NPM_BYTES = 200_000_000  # raised from 180_000_000 for 0.9.1 portable shader growth (#5747)
NPM_MAIN = '@voyager-so/vork'
NPM_NATIVE = {platform: f'{NPM_MAIN}-{platform}' for platform in TARGETS}


def host_target(*, strict: bool = True):
    """Return the release target name for the current host."""
    key = (platform.system(), platform.machine().lower())
    target = HOST_TARGETS.get(key)
    if target is None and strict:
        raise ValueError(f'unsupported host platform: {key[0]} {key[1]}')
    return target


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file (Python 3.10+ compatible)."""
    with Path(path).open('rb') as stream:
        if hasattr(hashlib, 'file_digest'):
            return hashlib.file_digest(stream, 'sha256').hexdigest()
        hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
        return hasher.hexdigest()


def extended_windows_path(path: Path) -> Path:
    """Use extended Win32 paths for Python filesystem operations."""
    if os.name != 'nt' or path.drive.startswith('\\\\?\\'):
        return path
    if path.drive.startswith('\\\\'):
        return Path('\\\\?\\UNC\\' + str(path)[2:])
    return Path('\\\\?\\' + str(path))


def check_compact(folder: Path, version: str, platforms=PLATFORMS) -> None:
    """Each .tar.xz must hold its .tar.gz's tar stream byte for byte."""
    for target in platforms:
        name = compact_name(version, target)
        if name is None:
            continue
        try:
            with gzip.open(folder / archive_name(version, target), 'rb') as tested, lzma.open(folder / name, 'rb') as compact:
                while True:
                    a, b = tested.read(1 << 20), compact.read(1 << 20)
                    if a != b:
                        raise ValueError(f'{name} does not hold the same tar stream as {archive_name(version, target)}')
                    if not a:
                        break
        except (OSError, EOFError, lzma.LZMAError) as error:
            raise ValueError(f'{name} cannot be compared with {archive_name(version, target)}: {error}') from error


def manifest_platforms(manifest):
    """Full releases may omit platforms, including manifests already published."""
    platforms = manifest.get('platforms', list(PLATFORMS))
    if (not isinstance(platforms, list) or not platforms
            or any(platform not in PLATFORMS for platform in platforms)
            or len(platforms) != len(set(platforms))):
        raise ValueError('tested manifest platforms must be a nonempty list of distinct release platforms')
    return tuple(platform for platform in PLATFORMS if platform in platforms)


def archive_platform(name):
    for platform in PLATFORMS:
        if name.endswith((f'-{platform}.tar.gz', f'-{platform}.tar.xz', f'-{platform}.zip')):
            return platform
    return None


def archive_name(version, platform):
    return f'vork-{version}-{platform}.{"zip" if platform == WINDOWS else "tar.gz"}'


def compact_name(version, platform):
    """The .tar.xz published beside a platform's .tar.gz; Windows has only its zip."""
    return None if platform == WINDOWS else archive_name(version, platform).removesuffix('.gz') + '.xz'
