import type { ProceduralGalaxyParams } from './types';

/** Level 1 controls from a model or a manually constructed scene edit.
 * All values are absolute. The existing scene retains its seed and pose.
 */
export interface SceneConditioningV1 {
  version: 1;
  intrinsic: Partial<Pick<ProceduralGalaxyParams,
    'bulge' | 'bar' | 'arms' | 'pitchDeg' | 'thick' | 'dust' | 'intrinsicLum1e6LsunR'
  >>;
}

const bounds = {
  bulge: [0, 1],
  bar: [0, 1],
  // The common restricted generator path supports at most eight arms.
  arms: [0, 8],
  pitchDeg: [5, 52],
  thick: [0.04, 0.35],
  dust: [0, 1.6],
  // 10^14 solar r-band luminosities, above the galaxy regime and safe in float32.
  intrinsicLum1e6LsunR: [0, 1e8],
} satisfies Record<keyof SceneConditioningV1['intrinsic'], readonly [number, number]>;

function isJsonRecord(input: unknown): input is Record<string, unknown> {
  if (!input || typeof input !== 'object') return false;
  const prototype = Object.getPrototypeOf(input);
  return (prototype === Object.prototype || prototype === null) && Reflect.ownKeys(input).every(key => {
    const property = Object.getOwnPropertyDescriptor(input, key);
    return typeof key === 'string' && property?.enumerable === true && Object.hasOwn(property, 'value');
  });
}

export function parseSceneConditioning(input: unknown): SceneConditioningV1['intrinsic'] {
  if (!isJsonRecord(input)) {
    throw new TypeError('Scene conditioning must be a JSON object');
  }
  if (
    !Object.hasOwn(input, 'version') || input.version !== 1
    || Object.keys(input).some(key => key !== 'version' && key !== 'intrinsic')
  ) {
    throw new TypeError('Expected scene conditioning format version 1');
  }
  if (!Object.hasOwn(input, 'intrinsic') || !isJsonRecord(input.intrinsic)) {
    throw new TypeError('Scene conditioning requires an intrinsic controls object');
  }

  const patch: SceneConditioningV1['intrinsic'] = {};
  for (const [key, value] of Object.entries(input.intrinsic)) {
    if (!Object.hasOwn(bounds, key)) {
      throw new TypeError(`Unsupported intrinsic control: ${key}`);
    }
    const field = key as keyof typeof bounds;
    const [lo, hi] = bounds[field];
    if (
      typeof value !== 'number' || !Number.isFinite(value) || value < lo || value > hi
      || (field === 'arms' && !Number.isInteger(value))
    ) {
      throw new RangeError(`Invalid scene conditioning value for ${key}`);
    }
    patch[field] = value;
  }
  return patch;
}
