import { engine, launchError } from './engine.js';
import { spawnSync } from 'node:child_process';

/** Run `vork std FUNCTION -` (VORK_BIN overrides the executable); failures carry the CLI's message. */
export function stdCommand(name: string, argument: unknown, library = 'std', flags: string[] = []): unknown {
  const reply = spawnSync(engine(), [library, name, '-', ...flags], {
    input: JSON.stringify(argument), encoding: 'utf8', maxBuffer: Infinity,
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  if (reply.error) launchError(reply.error);
  if (reply.status !== 0) {
    const message = reply.stderr.trim() || `process ended with ${reply.signal ?? reply.status}`;
    throw new Error(`vork ${library} ${name}: ${message}`);
  }
  if (reply.stderr) process.stderr.write(reply.stderr);
  return JSON.parse(reply.stdout);
}
