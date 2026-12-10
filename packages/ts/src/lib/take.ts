import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {createInterface} from 'node:readline';
import {engine} from './engine.js';

type Endpoint = string | {node: string} | {id: number};
type Vector = [number, number, number];
export type RigidEvent = {
  tick: number;
  offset: number;
  time: number;
  a: Endpoint;
  b: Endpoint;
  point: Vector;
  normal: Vector;
  impulse: Vector;
} & ({type: 'impact'} | {type: 'break'; angular_impulse: Vector});

/** Read an immutable solver stream in archive order. */
export async function* events(file: string, {generation, solver}: {
  generation: string; solver: string;
}): AsyncGenerator<RigidEvent> {
  const child = spawn(engine(), ['take', 'events', file, '--generation', generation, '--solver', solver],
    {stdio: ['ignore', 'pipe', 'inherit']});
  const closed = once(child, 'close').then(([code]) => ({code}), (error: Error) => ({error}));
  const lines = createInterface({input: child.stdout, crlfDelay: Infinity});
  try {
    for await (const line of lines) yield JSON.parse(line) as RigidEvent;
    const result = await closed;
    if ('error' in result) throw result.error;
    if (result.code !== 0) throw new Error(`vork take events exited with code ${result.code}`);
  } finally {
    lines.close();
    if (child.exitCode === null && child.signalCode === null) child.kill();
    await closed;
  }
}
