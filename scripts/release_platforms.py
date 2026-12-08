"""Release targets and their registry packaging metadata."""

import os
from pathlib import Path

# Registry builds and npm publication use declaration order.
TARGETS = {
    'linux-x64': ('linux', 'x64', 'manylinux_2_35_x86_64'),
    'darwin-arm64': ('darwin', 'arm64', None),  # tag comes from the Mach-O minimum
    'windows-x64': ('win32', 'x64', 'win_amd64'),
}
WINDOWS = 'windows-x64'
# Archive manifests historically list Darwin last.
PLATFORMS = tuple(sorted(TARGETS, key=lambda platform: TARGETS[platform][0] == 'darwin'))
MAX_NPM_BYTES = 200_000_000  # raised from 180_000_000 for 0.9.1 portable shader growth (#5747)
NPM_MAIN = '@voyager-so/vork'
NPM_NATIVE = {platform: f'{NPM_MAIN}-{platform}' for platform in TARGETS}


def extended_windows_path(path: Path) -> Path:
    """Use extended Win32 paths for Python filesystem operations."""
    if os.name != 'nt' or path.drive.startswith('\\\\?\\'):
        return path
    if path.drive.startswith('\\\\'):
        return Path('\\\\?\\UNC\\' + str(path)[2:])
    return Path('\\\\?\\' + str(path))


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
