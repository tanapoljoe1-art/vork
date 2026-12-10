"""Pack the executable separately from its adjacent runtime files."""
import json
from pathlib import Path
import shutil
import subprocess

from release_platforms import MAX_NPM_BYTES, NPM_NATIVE, TARGETS

# npm provenance (trusted publishing) requires the package's repository metadata
# to name the public repository that publishes it, case-sensitively.
REPOSITORY = {'type': 'git', 'url': 'git+https://github.com/voyager-so/vork.git'}


def pack_platform(runtime, platform, version, stage, output, *, source_root=None, enforce_limit=True):
    os_name, cpu, _ = TARGETS[platform]
    native = stage / 'native'
    native.mkdir()
    # Materialize internal links with identical target bytes for npm and wheels.
    for name, source in runtime.items():
        dest = native / 'runtime' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    meta = dict(name=NPM_NATIVE[platform], version=version, os=[os_name], cpu=[cpu],
                license='SEE LICENSE IN runtime/LICENSE', repository=REPOSITORY)
    if platform == 'linux-x64':
        meta['libc'] = ['glibc']
    engine = native.parent / 'engine'
    engine.mkdir()
    name = 'vork.exe' if meta['os'] == ['win32'] else 'vork'
    (native / 'runtime' / name).rename(engine / name)
    engine_meta = dict(meta, name=meta['name'] + '-engine', license='SEE LICENSE IN LICENSE')
    shutil.copyfile(native / 'runtime/LICENSE', engine / 'LICENSE')
    shutil.copyfile(Path(__file__).with_name('npm-runtime.cjs'), native / 'install.cjs')
    installer = 'install.ps1' if meta['os'] == ['win32'] else 'install.sh'
    base_root = Path(source_root) if source_root is not None else Path(__file__).resolve().parents[1]
    shutil.copyfile(base_root / installer, native / installer)
    base_meta = dict(meta, dependencies={engine_meta['name']: meta['version']},
                     scripts={'postinstall': 'node install.cjs'})
    npm = shutil.which('npm')
    if not npm:
        raise FileNotFoundError('npm executable not found on PATH')
    sizes = {}
    for directory, metadata in [(engine, engine_meta), (native, base_meta)]:
        (directory / 'package.json').write_text(json.dumps(metadata, indent=2) + '\n')
        packed = subprocess.check_output([npm, 'pack', '--silent', '--ignore-scripts',
                                          '--pack-destination', str(output.resolve())],
                                         cwd=directory, text=True).strip()
        size = (output / packed).stat().st_size
        sizes[metadata['name']] = size
        if enforce_limit and size > MAX_NPM_BYTES:
            raise ValueError(f'{packed}: {size} compressed bytes exceeds {MAX_NPM_BYTES}')
    return sizes
