import { stdCommand } from './cli.js';
import { checkName, checkOptions } from './validate.js';
import type { Scene, Geometry } from '../schema.js';

/** Valid options for each shape constructor. */
const shapeOptionNames = {
  box: ['size'],
  sphere: ['radius', 'segments', 'rings'],
  cylinder: ['radius', 'height', 'segments'],
  cone: ['radius', 'height', 'segments'],
  torus: ['radius', 'tube', 'segments', 'rings'],
  capsule: ['radius', 'height', 'segments', 'rings'],
  rounded_box: ['size', 'radius', 'segments'],
  grid: ['size', 'segments'],
  revolve: ['profile', 'segments'],
} as const;

type V3 = [number, number, number];
type V2 = [number, number];
export type GeometryFragment = Required<Pick<Scene, 'buffers'>> & {geometry: {[k: string]: Geometry}};

/** Centred box; size is full XYZ extent in metres. UVs span each face. */
export function box(name: string = "box", {size = [2, 2, 2], ...unknown}: {size?: V3} = {}): GeometryFragment {
  checkName(name, 'shape name');
  checkOptions(unknown, shapeOptionNames.box);
  return stdCommand('box', {name, size}) as GeometryFragment;
}

/** Y-up UV sphere; radius is in metres. Seam and poles have separate UV vertices. */
export function sphere(name: string = "sphere", {radius = 1, segments = 32, rings = 16, ...unknown}:
  {radius?: number; segments?: number; rings?: number} = {}): GeometryFragment {
  checkName(name, 'shape name');
  checkOptions(unknown, shapeOptionNames.sphere);
  return stdCommand('sphere', {name, radius, segments, rings}) as GeometryFragment;
}

/** Closed Y-axis cylinder; radius and full height are in metres. */
export function cylinder(name: string = "cylinder", {radius = 1, height = 2, segments = 32, ...unknown}:
  {radius?: number; height?: number; segments?: number} = {}): GeometryFragment {
  checkName(name, 'shape name');
  checkOptions(unknown, shapeOptionNames.cylinder);
  return stdCommand('cylinder', {name, radius, height, segments}) as GeometryFragment;
}

/** Closed Y-axis cone, apex at +height/2. */
export function cone(name: string = "cone", {radius = 1, height = 2, segments = 32, ...unknown}:
  {radius?: number; height?: number; segments?: number} = {}): GeometryFragment {
  checkName(name, 'shape name');
  checkOptions(unknown, shapeOptionNames.cone);
  return stdCommand('cone', {name, radius, height, segments}) as GeometryFragment;
}

/** Torus around Y; radius is the distance to the tube centre, tube is its radius. */
export function torus(name: string = "torus", {radius = 1, tube = 0.25, segments = 48, rings = 12, ...unknown}:
  {radius?: number; tube?: number; segments?: number; rings?: number} = {}): GeometryFragment {
  checkName(name, 'shape name');
  checkOptions(unknown, shapeOptionNames.torus);
  return stdCommand('torus', {name, radius, tube, segments, rings}) as GeometryFragment;
}

/** Y-axis capsule; height is total extent including hemispheres; rings is subdivisions per hemisphere. */
export function capsule(name: string = "capsule", {radius = 0.5, height = 2, segments = 32, rings = 24, ...unknown}:
  {radius?: number; height?: number; segments?: number; rings?: number} = {}): GeometryFragment {
  checkName(name, 'shape name');
  checkOptions(unknown, shapeOptionNames.capsule);
  return stdCommand('capsule', {name, radius, height, segments, rings}) as GeometryFragment;
}

/** Box with a spherical edge radius, centred at the origin; size is full XYZ extent.
 * Segments controls bevel subdivisions (rounded up to an even count); flat faces stay planar.
 */
export function roundedBox(name: string = "rounded_box", {size = [1, 1, 1], radius = 0.1, segments = 8, ...unknown}:
  {size?: V3; radius?: number; segments?: number} = {}): GeometryFragment {
  checkName(name, 'shape name');
  checkOptions(unknown, shapeOptionNames.rounded_box);
  return stdCommand('rounded_box', {name, size, radius, segments}) as GeometryFragment;
}

/** Flat XZ grid facing +Y, centred; size is the full [x, z] extent in metres, segments the [x, z]
 * cell counts. UV u runs 0→1 along +X, v 0→1 along +Z.
 * @help XZ plane facing +Y; size,segments:[x,z]; u along +X, v along +Z
 */
export function grid(name: string = "grid", {size = [2, 2], segments = [1, 1], ...unknown}: {size?: V2; segments?: V2} = {}): GeometryFragment {
  checkName(name, 'shape name');
  checkOptions(unknown, shapeOptionNames.grid);
  return stdCommand('grid', {name, size, segments}) as GeometryFragment;
}

/** Lathe: turn a [radius, height] profile once around +Y. Faces point away from the region the
 * profile encloses with the axis (a profile enclosing none faces right of its direction of travel).
 * Consecutive repeated points are ignored. Ends at radius 0 close the surface; other ends stay open rims. A profile whose last point repeats
 * its first is a closed loop (a ring). Corners turning more than 30° are sharp. UV u runs around
 * from +X towards -Z, v along the profile by length from its first point.
 * @help profile:[radius,height][] around +Y; consecutive duplicates ignored; radius-0 ends close; other ends open; last=first closes loop; corners >30° sharp; u from +X toward -Z, v along profile
 */
export function revolve(name: string = "revolve", {profile, segments = 32, ...unknown}: {profile: V2[]; segments?: number}): GeometryFragment {
  checkName(name, 'shape name');
  checkOptions(unknown, shapeOptionNames.revolve);
  return stdCommand('revolve', {name, profile, segments}) as GeometryFragment;
}
