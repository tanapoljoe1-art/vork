import { execFile } from 'node:child_process';
import { resolve } from 'node:path';
import { engine } from './lib/engine.js';
import type { Scene } from './schema.js';
export type * from './schema.js';

// CLI FailureKind::BufferValue.
const invalidBufferExitCode = 6;

/** Write scene JSON and binary buffers using the installed renderer's scene writer. */
export async function writeScene(value: Scene, path: string, baseDir = process.cwd()): Promise<string> {
  const destination = resolve(path);
  const input = JSON.stringify(value);
  const executable = engine();
  await new Promise<void>((resolveWrite, reject) => {
    const child = execFile(executable, ['write-scene', '-', '--output', destination, '--base-dir', resolve(baseDir)],
      (error, _stdout, stderr) => {
        if (!error) {
          resolveWrite();
          return;
        }
        const message = stderr.trim() || error.message;
        reject(error.code === invalidBufferExitCode
          ? new RangeError(message, { cause: error })
          : new Error(message, { cause: error }));
      });
    child.stdin?.on('error', error => {
      if ((error as NodeJS.ErrnoException).code !== 'EPIPE') reject(error);
    });
    child.stdin?.end(input);
  });
  return destination;
}

export { box, sphere, grid, cylinder, cone, torus, capsule, revolve, roundedBox } from './lib/shapes.js';
export type { GeometryFragment } from './lib/shapes.js';
export { text, type TextOptions } from './lib/text.js';
export { extrude, type ExtrudeOptions } from './lib/extrude.js';
export { sweep, type SweepOptions } from './lib/sweep.js';
export { render, type RenderOptions, type RenderResult, type RenderWarning, type ExposureSummary } from './lib/render.js';
export { ask, type AskQuestion, type AskTime } from './lib/ask.js';
export { Session, type SessionOptions, type SessionOpenOptions, type SessionRenderOptions, type SessionOpenResult, type SessionRenderResult, type SessionReuse, type ChangedPath } from './lib/session.js';
export { environmentImage, sky, type EnvironmentImageOptions, type EnvironmentFragment } from './lib/environment.js';

export {exportAsset, exportTake, publishTake} from './lib/export.js';
export type {ExportOptions, ExportReport, ExportIssue} from './lib/export.js';
export * as geo from './geo/index.js';
export * as sim from './sim/index.js';
export * as take from './lib/take.js';
