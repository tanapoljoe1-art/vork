import {test} from 'node:test';
import assert from 'node:assert/strict';
import {chmodSync, copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {pathToFileURL} from 'node:url';
import {EventEmitter} from 'node:events';
import vm from 'node:vm';

const source = readFileSync(new URL('../../../scripts/registry-cli.cjs', import.meta.url), 'utf8');
test('registry launcher preserves Windows console shutdown and forwards Unix signals', () => {
  for (const platform of ['win32', 'linux']) {
    const process = Object.assign(new EventEmitter(), {platform, arch: 'x64', argv: ['node', 'cli', 'render'], env: {}, pid: 123});
    const child = new EventEmitter();
    const killed = [];
    child.kill = signal => killed.push(signal);
    const os = platform === 'win32' ? 'windows' : platform;
    const native = `@voyager-so/vork-${os}-x64`;
    const require = Object.assign((module) => {
      if (module === './package.json') return {optionalDependencies: {[native]: '1.0.0'}};
      if (module === `${native}/install.cjs`) return () => '/native/vork';
      assert.equal(module, 'node:child_process');
      return {spawn: (_binary, args, options) => {
        assert.deepEqual(Array.from(args), ['render']);
        assert.equal(options.env.VORK_NPM_CONTEXT, '1');
        return child;
      }};
    }, {resolve: (request) => {
      assert.equal(request, `${native}/package.json`);
      return '/native/vork';
    }});
    vm.runInNewContext(source, {process, require, console});
    for (const signal of platform === 'win32' ? ['SIGINT', 'SIGBREAK'] : ['SIGINT', 'SIGTERM']) process.emit(signal);
    assert.deepEqual(killed, platform === 'win32' ? [] : ['SIGINT', 'SIGTERM']);
    child.emit('exit', 130, null);
    assert.equal(process.exitCode, 130);
  }
});

test('only an absent platform package gets optional dependency advice', async t => {
  const root = mkdtempSync(join(tmpdir(), 'vork-runtime-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const native = `@voyager-so/vork-${process.platform.replace('win32', 'windows')}-${process.arch}`;
  mkdirSync(join(root, 'dist/lib'), {recursive: true});
  writeFileSync(join(root, 'package.json'), JSON.stringify({type: 'module', optionalDependencies: {[native]: '1'}}));
  copyFileSync(new URL('../dist/lib/engine.js', import.meta.url), join(root, 'dist/lib/engine.js'));
  writeFileSync(join(root, 'cli.cjs'), source);
  const {engine} = await import(pathToFileURL(join(root, 'dist/lib/engine.js')));
  const previous = process.env.VORK_BIN;
  delete process.env.VORK_BIN;
  t.after(() => { if (previous !== undefined) process.env.VORK_BIN = previous; });
  function cliError() {
    const result = spawnSync(process.execPath, [join(root, 'cli.cjs')], {encoding: 'utf8'});
    assert.equal(result.status, 1);
    return result.stderr;
  }
  assert.throws(engine, /--include=optional/);
  assert.match(cliError(), /--include=optional/);
  const dir = join(root, 'node_modules', native);
  mkdirSync(dir, {recursive: true});
  writeFileSync(join(dir, 'package.json'), '{}');
  writeFileSync(join(dir, 'install.cjs'), `module.exports = () => {
    const err = new Error('EROFS: read-only file system'); err.code = 'EROFS'; throw err;
  };`);
  assert.throws(engine, e => e.cause.code === 'EROFS' && /EROFS.*VORK_BIN/.test(e.message));
  const diagnostic = cliError();
  assert.match(diagnostic, /EROFS.*read-only/);
  assert.doesNotMatch(diagnostic, /--include=optional/);
  writeFileSync(join(dir, 'install.cjs'), "require('./missing-helper.cjs');");
  assert.match(cliError(), /missing-helper/);
  assert.doesNotMatch(cliError(), /--include=optional/);
});

test('Unix npm installer reports a read-only runtime and copies when linking fails', {
  skip: process.platform === 'win32',
}, t => {
  const root = mkdtempSync(join(tmpdir(), 'vork-copy-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const runtime = join(root, 'runtime');
  const engine = join(root, 'node_modules/fixture-engine');
  mkdirSync(runtime);
  mkdirSync(engine, {recursive: true});
  writeFileSync(join(root, 'package.json'), '{"name":"fixture"}');
  writeFileSync(join(engine, 'vork'), 'fixture executable');
  copyFileSync(new URL('../../../scripts/npm-runtime.cjs', import.meta.url), join(root, 'install.cjs'));
  copyFileSync(new URL('../../../install.sh', import.meta.url), join(root, 'install.sh'));
  // Exercise the copy path even when both packages share a filesystem.
  writeFileSync(join(root, 'ln'), '#!/bin/sh\nexit 1\n', {mode: 0o755});
  function install() {
    return spawnSync(process.execPath, ['install.cjs'], {
      cwd: root, env: {...process.env, PATH: root + ':' + process.env.PATH}, encoding: 'utf8',
    });
  }
  if (process.getuid() !== 0) {
    chmodSync(runtime, 0o555);
    try {
      const failure = install();
      assert.equal(failure.status, 1);
      assert.match(failure.stderr, /permission denied/i);
    } finally {
      chmodSync(runtime, 0o755);
    }
  }
  const success = install();
  assert.equal(success.status, 0, success.stderr);
  assert.equal(readFileSync(join(runtime, 'vork'), 'utf8'), 'fixture executable');
});
