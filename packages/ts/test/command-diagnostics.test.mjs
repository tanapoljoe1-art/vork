import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {spawnSync} from 'node:child_process';
import {writeExecutable} from './executable-fixture.mjs';

test('successful library commands forward stderr', {skip: process.platform === 'win32'}, async () => {
  const directory = await mkdtemp(join(tmpdir(), 'vork-sdk-command-diagnostics-'));
  try {
    const executable = join(directory, 'vork');
    writeExecutable(executable, `#!/usr/bin/env node
process.stderr.write(process.argv[3] + ' warning\\n');
console.log(JSON.stringify({scene:{version:2}, result:{}}));
`);
    const module = new URL('../dist/lib/cli.js', import.meta.url).href;
    for (const [library, builder] of [['sim', 'rigid'], ['sim', 'smoke'], ['geo', 'terrain'], ['std', 'sky']]) {
      const result = spawnSync(process.execPath, ['--input-type=module', '-e', `
import {stdCommand} from ${JSON.stringify(module)};
console.log(JSON.stringify(stdCommand(${JSON.stringify(builder)}, {}, ${JSON.stringify(library)})));
`], {encoding:'utf8', env:{...process.env, VORK_BIN:executable}});
      assert.equal(result.status, 0, result.stderr);
      assert.equal(result.stderr, `${builder} warning\n`);
      assert.deepEqual(JSON.parse(result.stdout), {scene:{version:2}, result:{}});
    }
  } finally {
    await rm(directory, {recursive:true, force:true});
  }
});
