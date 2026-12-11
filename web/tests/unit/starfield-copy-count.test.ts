import { expect, it } from 'vitest';
import type { CameraState } from '../../src/rosse-core/camera';
import { generateProceduralSplats, PRESETS } from '../../src/photometric/procedural';
import { CameraStarfieldRefiner } from '../../src/photometric/subsystems/camera-starfield';
import { RADIATIVE_SPLAT_3D_FLOATS } from '../../src/photometric/types';

it('marks a changed partial cell prefix for reupload and reuses identical prefixes', () => {
  const model = generateProceduralSplats({ ...PRESETS.spiral, seed: 628, nFgStars: 0, gcSwarm: 0.8 });
  const target = model.structureCtx.anchors.find(anchor =>
    anchor.kind === 1 && anchor.lum1e6Lsun > 2 && anchor.x > 0.5,
  )!;
  const camera: CameraState = {
    mode: 'orbit', inclDeg: 22, azDeg: 0, paDeg: 0, winding: 1,
    zoom: 36, width: 1280, height: 1280, baseScale256: 58.32701158731756,
    persp: 0, panGal: [target.x, target.y, target.z], autoPersp: false,
  };
  const donor = new CameraStarfieldRefiner();
  const refiner = new CameraStarfieldRefiner();
  for (const starfield of [donor, refiner]) {
    starfield.setModel('partial-copy', model.structureCtx, model.resolvedStarLum1e6LsunR);
  }

  const cell = donor.generatePrefetchCellsForPoses([camera], new Set(), 1500).find(
    entry => entry.buffer.byteLength > 0,
  )!;
  const stride = RADIATIVE_SPLAT_3D_FLOATS;
  const pattern = new Float32Array(cell.buffer);
  // A synthetic oversized cell exercises truncation after the normal level headroom check.
  const initialCount = 76000;
  const oversized = new Float32Array((initialCount + 17) * stride);
  for (let i = 0; i < oversized.length; i += pattern.length) {
    oversized.set(pattern.subarray(0, Math.min(pattern.length, oversized.length - i)), i);
  }
  expect(refiner.ingestPrefetchedCells('partial-copy', [{ key53: cell.key53, buffer: oversized.buffer }])).toBe(1);

  const packed = new Float32Array((initialCount + 1) * stride);
  const weights = new Float32Array(initialCount + 1);
  const capture = (count: number) => refiner.updateDynamicOctree(camera, packed, weights, 0, count);
  expect(capture(initialCount)).toMatchObject({ dynamicPrimCount: initialCount, splatsChanged: true });
  const end = initialCount * stride;
  expect(Array.from(packed.subarray(end))).toEqual(new Array(stride).fill(0));
  expect(capture(initialCount + 1)).toMatchObject({ dynamicPrimCount: initialCount + 1, splatsChanged: true });
  expect(packed.subarray(end)).toEqual(oversized.subarray(end, end + stride));
  expect(capture(initialCount + 1).splatsChanged).toBe(false);
  expect(capture(initialCount)).toMatchObject({ dynamicPrimCount: initialCount, splatsChanged: true });
});
