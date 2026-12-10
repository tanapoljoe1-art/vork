"""Release version spelling shared by metadata generation and verification."""
import re

NUMBER = r'(?:0|[1-9][0-9]*)'
STABLE_PATTERN = rf'{NUMBER}\.{NUMBER}\.{NUMBER}'
DEV_PATTERN = rf'{STABLE_PATTERN}-dev'
CHANNELS = {'internal': '.dev', 'alpha': 'a', 'beta': 'b', 'rc': 'rc'}
RELEASE_PATTERN = re.compile(rf'({STABLE_PATTERN})(?:-dev|-({"|".join(CHANNELS)})\.({NUMBER}))?')


def is_dev_version(version):
    return bool(re.fullmatch(DEV_PATTERN, version))


def version_core(version):
    match = RELEASE_PATTERN.fullmatch(version)
    if not match:
        raise ValueError('workspace version must be X.Y.Z, X.Y.Z-dev or X.Y.Z-{internal,alpha,beta,rc}.N')
    return tuple(map(int, match.group(1).split('.')))


def next_dev_version(released):
    if not re.fullmatch(STABLE_PATTERN, released):
        raise ValueError(f'expected stable release version X.Y.Z, got {released!r}')
    major, minor, patch = map(int, released.split('.'))
    return f'{major}.{minor}.{patch + 1}-dev'


def pep440(version):
    match = RELEASE_PATTERN.fullmatch(version)
    if not match:
        raise ValueError('workspace version must be X.Y.Z, X.Y.Z-dev or X.Y.Z-{internal,alpha,beta,rc}.N')
    base, channel, serial = match.groups()
    if channel:
        return base + CHANNELS[channel] + serial
    return base + '.dev0' if version.endswith('-dev') else base
