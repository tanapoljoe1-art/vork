"""Pack the executable separately from its adjacent runtime files."""
import json
from pathlib import Path
import shutil
import subprocess

from release_platforms import MAX_NPM_BYTES


def pack_platform(native, meta, output):
    engine = native.parent / 'engine'
    engine.mkdir()
    name = 'vork.exe' if meta['os'] == ['win32'] else 'vork'
    (native / 'runtime' / name).rename(engine / name)
    engine_meta = dict(meta, name=meta['name'] + '-engine', license='SEE LICENSE IN LICENSE')
    shutil.copyfile(native / 'runtime/LICENSE', engine / 'LICENSE')
    shutil.copyfile(Path(__file__).with_name('npm-runtime.cjs'), native / 'install.cjs')
    installer = 'install.ps1' if meta['os'] == ['win32'] else 'install.sh'
    shutil.copyfile(Path(__file__).resolve().parents[1] / installer, native / installer)
    base_meta = dict(meta, dependencies={engine_meta['name']: meta['version']},
                     scripts={'postinstall': 'node install.cjs'})
    for directory, metadata in [(engine, engine_meta), (native, base_meta)]:
        (directory / 'package.json').write_text(json.dumps(metadata, indent=2) + '\n')
        packed = subprocess.check_output([shutil.which('npm'), 'pack', '--silent', '--ignore-scripts',
                                          '--pack-destination', str(output.resolve())],
                                         cwd=directory, text=True).strip()
        size = (output / packed).stat().st_size
        if size > MAX_NPM_BYTES:
            raise ValueError(f'{packed}: {size} compressed bytes exceeds {MAX_NPM_BYTES}')
