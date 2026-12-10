import type { OutputDestination } from '../schema.js';
import { engine, launchError } from './engine.js';
import {callKeys} from './call-keys.js';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { checkOptions } from './validate.js';

export interface RenderOptions {
  /** Worker GPU memory allowance in MiB. */
  gpuMemoryMiB?: number;
  /** MP4, MOV, one still .png, PNG/control directory or %06d.exr frames; several render together. */
  out: string | OutputDestination | (string | OutputDestination)[];
  /** Still time in seconds, or an exact rational such as "1/24". */
  at?: number | string;
  /** First frame index to render (inclusive, absolute; `--frame-start`). */
  frameStart?: number;
  /** Last frame index to render (inclusive, absolute; `--frame-end`). */
  frameEnd?: number;
  /** Render settings profile: `std/final` (default), `std/previs`, `std/path` or a profile file. */
  profile?: string;
  /** Render-call fields; scene content and animation are authored in the scene. */
  set?: { resolution?: [number, number];
    fps?: number | string; seed?: number; samples?: number; denoise?: boolean | 'sequence'; camera?: string };
  /** Default color; ["all"] includes controls and declared AOVs. */
  channels?: string[];
}
export interface ExposureSummary {
  frames: number;
  /** Mean alpha; exposure values are null when no frame has coverage. */
  coverage: number;
  /** Share with a display channel at 99% or more; also null for a canvas with no world, view or compositor. */
  clipped: number | null;
  near_black: number | null;
  mean: number | null;
  worst_clipped: { share: number; frame: number } | null;
  worst_near_black: { share: number; frame: number } | null;
}
export interface RenderWarning {
  code: string;
  requested: Record<string, unknown>;
  dropped: string;
}
export interface RenderResult {
  /** Visible losses and compatibility removal/rewrite notices. */
  warnings: RenderWarning[];
  /** Display-image statistics per output; EXR and control-only outputs have no entry. */
  exposure: { output: string; exposure: ExposureSummary }[];
}
/** Render a scene file, print the CLI's exposure report, and return its full-precision statistics.
 * Options are render-time choices; the scene file is unchanged.
 */
export function render(scene: string, options: RenderOptions): RenderResult {
  const args = renderArguments(scene, options);
  const directory = mkdtempSync(join(tmpdir(), 'vork-render-'));
  try {
    const path = join(directory, 'report.json');
    try {
      execFileSync(engine(), [...args, '--report-file', path], { stdio: ['ignore', 'inherit', 'inherit'] });
    } catch (error) {
      launchError(error);
    }
    const report: Pick<RenderResult, 'warnings'> & Partial<Pick<RenderResult, 'exposure'>> =
      JSON.parse(readFileSync(path, 'utf8'));
    const warnings = new Map(report.warnings.map(warning => [JSON.stringify(warning), warning]));
    return { exposure: report.exposure ?? [], warnings: [...warnings.values()] };
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
}
/** The `vork render` command line for a scene file and options. */
function renderArguments(scene: string, options: RenderOptions): string[] {
  checkOptions(options, ['gpuMemoryMiB','out','at','frameStart','frameEnd','profile','set','channels']);
  const args = ['render', scene];
  if (options.gpuMemoryMiB !== undefined) args.push('--gpu-memory-mib', String(options.gpuMemoryMiB));
  for (const out of Array.isArray(options.out) ? options.out : [options.out]) args.push('--out', typeof out === 'string' ? out : JSON.stringify(out));
  if (options.at !== undefined) args.push('--at', String(options.at));
  if (options.frameStart !== undefined) args.push('--frame-start', String(options.frameStart));
  if (options.frameEnd !== undefined) args.push('--frame-end', String(options.frameEnd));
  if (options.profile !== undefined) args.push('--profile', options.profile);
  for (const [key, value] of Object.entries(options.set ?? {})) {
    checkOptions({[key]: value}, callKeys);
    const encoded = key === 'resolution' && typeof value === 'string' ? value : JSON.stringify(value);
    args.push('--set', `${key}=${encoded}`);
  }
  if (options.channels?.length) args.push('--channels', options.channels.join(','));
  return args;
}
