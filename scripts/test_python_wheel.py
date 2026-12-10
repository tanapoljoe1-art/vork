#!/usr/bin/env python3
"""Install the SDK wheel in a clean venv and test its public import/runtime contract."""
import argparse
import importlib.machinery
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import venv


def check_launcher(empty):
    import os
    from vork._version import VERSION

    launcher = Path(sys.executable).with_name('vork.exe' if os.name == 'nt' else 'vork')
    os.environ['VORK_BIN'] = sys.executable
    result = subprocess.run([launcher, '-c', 'print(41 + 1)'], capture_output=True, check=True)
    assert result.stdout.strip() == b'42', result
    os.environ.pop('VORK_BIN')
    if sys.platform.startswith('linux'):
        from concurrent.futures import ThreadPoolExecutor
        from vork import _cli
        os.environ.update(HOME=empty, XDG_CACHE_HOME='')
        installer = Path(_cli.__file__).with_name('install.sh')
        installer.write_text('set -eu\necho installing >> "$HOME/count"\nsleep 1\n'
                             'mkdir -p "$PREFIX/bin"\ncp /bin/echo "$PREFIX/bin/vork"\n'
                             'echo installer-progress\n')
        probe = ('import io,sys; from vork import _cli; sys.stderr = io.StringIO(); '
                 'print(_cli.executable()); print(sys.stderr.getvalue())')
        with ThreadPoolExecutor(4) as workers:
            outputs = list(workers.map(lambda _: subprocess.check_output(
                [sys.executable, '-I', '-c', probe], text=True, cwd=empty), range(4)))
        expected = Path(empty) / '.cache/vork/releases' / VERSION / 'bin/vork'
        assert all(output.splitlines()[0] == str(expected) for output in outputs), outputs
        assert sum('installer-progress' in output for output in outputs) == 1, outputs
        assert (Path(empty) / 'count').read_text().splitlines() == ['installing']
        assert subprocess.check_output([launcher, 'cached']).strip() == b'cached'
        expected.unlink()
        result = subprocess.run([sys.executable, '-I', '-c',
            'import sys; from vork import _cli; sys.stderr = None; _cli.executable()'],
            check=True, capture_output=True)
        assert result.stdout == b'', result


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv == ['--check-launcher']:
        with tempfile.TemporaryDirectory() as directory:
            check_launcher(directory)
        return 0

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('wheel', nargs='?', type=Path, help='prebuilt Python SDK wheel (omit with --build)')
    p.add_argument('--build', action='store_true', help='build the Python SDK wheel with pip before testing')
    a = p.parse_args(argv)
    if bool(a.wheel) == bool(a.build):
        p.error('pass either a wheel path or --build')
    version = tomllib.loads((ROOT / 'packages/python/pyproject.toml').read_text())['project']['version']
    assert (ROOT / 'packages/python/LICENSE').read_bytes() == (ROOT / 'LICENSE').read_bytes()
    # The release wheel also supplies the native renderer launcher.
    loader = importlib.machinery.SourceFileLoader('package_registries', str(ROOT / 'scripts/package-registries'))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / 'scripts'))
    loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix='vork-wheel-') as directory:
        work = Path(directory)
        if a.build:
            built_dir = work / 'built'
            subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-deps',
                            str(ROOT / 'packages/python'), '--wheel-dir', str(built_dir)], check=True)
            pip_wheel = next(built_dir.glob('vork-*.whl'))
        else:
            pip_wheel = a.wheel.resolve()
        module.wheel(work, 'vork', version, 'any', module.sdk_wheel_members())
        # Test each packaging route in its own fresh environment.
        for index, wheel in enumerate((pip_wheel, next(work.glob('*.whl')))):
            env = work / str(index)
            venv.EnvBuilder(with_pip=True).create(env)
            python = env / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
            subprocess.run([str(python), '-m', 'pip', 'install', '--no-index', str(wheel)], check=True)
            subprocess.run([str(python), '-I', '-c', '''
from importlib.metadata import distribution
from pathlib import Path
import os, sys, tempfile
import vork
import vork.geo
import vork.sim
from vork import Scene, std, render, write_scene
package = distribution('vork')
assert package.version == sys.argv[1], package.version
assert Path(vork.__file__).is_relative_to(sys.prefix), vork.__file__
assert 'Root-Is-Purelib: true' in package.read_text('WHEEL')
assert 'Tag: py3-none-any' in package.read_text('WHEEL')
assert not package.requires, package.requires
has_cli = bool(package.entry_points.select(group='console_scripts', name='vork'))
assert has_cli == (sys.argv[2] == '1')
if has_cli:
    for filename in ('install.sh', 'install.ps1'):
        assert Path(package.locate_file('vork/' + filename)).read_bytes() == (Path(sys.argv[3]) / filename).read_bytes()
assert 'vork --version' in package.read_text('METADATA')
assert any(str(f).endswith('licenses/LICENSE') for f in package.files)
assert (Path(sys.executable).parent / ('vork.exe' if os.name == 'nt' else 'vork')).exists() == has_cli
with tempfile.TemporaryDirectory() as empty:
    os.environ['VORK_BIN'] = 'missing-test-renderer'
    os.environ['PATH'] = empty
    scene: Scene = {'version': 2, 'nodes': []}
    for call in (lambda: write_scene(scene, str(Path(empty) / 'scene.json')),
                 lambda: std('rounded_box'), lambda: render('scene.json', 'out.png')):
        try:
            call()
        except RuntimeError as error:
            message = str(error)
            for text in ('vork renderer not found', 'VORK_BIN', 'npm install -g @voyager-so/vork', 'Curl installer: https://github.com/voyager-so/vork#install'):
                assert text in message, message
            print(message)
        else:
            raise AssertionError('missing renderer must explain installation')
print('Installed SDK import, metadata and missing-renderer checks passed')
''', version, str(index), str(ROOT)], cwd=work, check=True)
            if index == 1:
                subprocess.run([str(python), '-I', str(Path(__file__).resolve()), '--check-launcher'],
                               cwd=work, check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
