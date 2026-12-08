// The native package and its exact-version engine dependency may be hoisted
// independently. Place the signed executable beside its runtime libraries.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const meta = require('./package.json');
const file = process.platform === 'win32' ? 'vork.exe' : 'vork';
const target = path.join(__dirname, 'runtime', file);
function install() {
  if (fs.existsSync(target)) return target;
  const source = require.resolve(meta.name + '-engine/' + file);
  const windows = process.platform === 'win32';
  const installer = path.join(__dirname, windows ? 'install.ps1' : 'install.sh');
  const args = windows
    ? ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', installer, '-NpmEngine', source, '-RuntimeDirectory', path.dirname(target)]
    : [installer, '--npm-engine', source, path.dirname(target)];
  require('node:child_process').execFileSync(windows ? 'powershell.exe' : 'sh', args, {stdio: ['inherit', 'inherit', 'pipe']});
  return target;
}
module.exports = install;
if (require.main === module) install();
