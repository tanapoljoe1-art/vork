#!/usr/bin/env node
'use strict';
const {spawn} = require('node:child_process');
const target = `${process.platform === 'win32' ? 'windows' : process.platform}-${process.arch}`;
const native = `@voyager-so/vork-${target}`;
if (!Object.hasOwn(require('./package.json').optionalDependencies, native)) {
  console.error(`vork: unsupported platform ${target}`);
  process.exit(1);
}
try {
  require.resolve(`${native}/package.json`);
} catch (error) {
  console.error(error.code === 'MODULE_NOT_FOUND'
    ? 'vork: native package missing. Reinstall @voyager-so/vork with optional dependencies enabled (--include=optional).'
    : error.message);
  process.exit(1);
}
let binary;
try {
  binary = require(`${native}/install.cjs`)();
} catch (error) {
  console.error(`Could not prepare ${native}: ${String(error.message ?? error).trimEnd()}. Run vork --version before making the install read-only.`);
  process.exit(1);
}
const args = process.argv.slice(2);
const child = spawn(binary, args, {stdio: 'inherit', env: {...process.env, VORK_NPM_CONTEXT: '1'}});
// Windows console events already reach both processes. child.kill would force
// termination and bypass the native renderer's clean console shutdown.
const signals = process.platform === 'win32' ? ['SIGINT', 'SIGBREAK'] : ['SIGINT', 'SIGTERM'];
for (const signal of signals) process.on(signal, () => {
  if (process.platform !== 'win32') child.kill(signal);
});
child.on('error', error => {
  console.error(`vork: ${error.message}`);
  process.exitCode = 1;
});
child.on('exit', (code, signal) => {
  if (signal) {
    for (const forwarded of signals) process.removeAllListeners(forwarded);
    process.kill(process.pid, signal);
  }
  else process.exitCode = code ?? 1;
});
