import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { findScenario } from '../../web/src/photometric/presets';
import { generateProceduralSplats, PRESETS } from '../../web/src/photometric/procedural';
import { CameraStarfieldRefiner } from '../../web/src/photometric/subsystems/camera-starfield';
import * as geometry from '../../web/src/photometric/subsystems/galaxy-field';
import { RADIATIVE_SPLAT_3D_FLOATS as stride } from '../../web/src/photometric/types';
import sedTable from '../../web/src/photometric/default_sed_v2.json';
import type { CameraState } from '../../web/src/rosse-core/camera';

const standard = findScenario('spiral').params;
const cases = [
  ...[628, 7, 941].map(seed => ({ id: `spiral-${seed}`, active: true, interior: true, params: { ...standard, seed } })),
  { id: 'spiral-reverse', active: true, interior: false, params: { ...standard, winding: -1 as const } },
  { id: 'spiral-plain', active: true, interior: false, params: { ...standard, bar: 0 } },
  ...Object.entries(PRESETS).filter(([name]) => name !== 'spiral')
    .map(([id, params]) => ({ id, active: false, interior: false, params })),
];
const native = JSON.parse(readFileSync(new URL('../../configs/realism_checkpoints_s1_s6.json', import.meta.url), 'utf8'));
const poses = native.checkpoints.S5.views as { id: string; camera: CameraState }[];

const hash = (values: Float32Array | Uint32Array) =>
  createHash('sha256').update(new Uint8Array(values.buffer, values.byteOffset, values.byteLength)).digest('hex');

const filterIds = ['galex.fuv', 'hst.wfc3.f657n', 'hst.acs.f814w', 'jwst.nircam.f200w'] as const;
function half(word: number): number {
  const exp = (word >>> 10) & 31;
  const m = word & 1023;
  if (exp === 31) throw new Error('Non-finite packed spectrum');
  return (word & 0x8000 ? -1 : 1) * (exp ? (1024 + m) * 2 ** (exp - 25) : m * 2 ** -24);
}

function bracket(grid: number[], x: number): [number, number, number] {
  let i = 0;
  while (i < grid.length - 2 && x > grid[i + 1]!) i++;
  return [i, i + 1, Math.max(0, Math.min(1, (x - grid[i]!) / (grid[i + 1]! - grid[i]!)))];
}

function bilinear(m: number[][], [x0, x1, fx]: [number, number, number], [y0, y1, fy]: [number, number, number]): number {
  const a = m[x0]![y0]! * (1 - fy) + m[x0]![y1]! * fy;
  const b = m[x1]![y0]! * (1 - fy) + m[x1]![y1]! * fy;
  return a * (1 - fx) + b * fx;
}

function stats(values: Float32Array) {
  const words = new Uint32Array(values.buffer, values.byteOffset, values.length);
  const orderedIdentity = Uint32Array.from({ length: values.length / stride * 2 }, (_, j) =>
    words[Math.floor(j / 2) * stride + (j % 2 === 0 ? 3 : 15)]!);
  const radiometric = Uint32Array.from({ length: values.length / stride * 4 }, (_, j) =>
    words[Math.floor(j / 4) * stride + [7, 12, 13, 14][j % 4]!]!);
  const orderedSeed = Uint32Array.from({ length: values.length / stride }, (_, i) => words[i * stride + 15]!);
  const counts: Record<string, number> = {};
  const flux = Object.fromEntries(filterIds.map(id => [id, 0]));
  const luminosities: Record<string, number> = {};
  for (let i = 0; i < words.length; i += stride) {
    const pop = words[i + 3]!;
    const archetype = String((pop >>> 20) & 7);
    counts[archetype] = (counts[archetype] ?? 0) + 1;
    const logAmp = values[i + 12]!;
    const lum = logAmp > 20 ? logAmp : Math.log1p(Math.exp(logAmp));
    luminosities[archetype] = (luminosities[archetype] ?? 0) + lum;
    if (logAmp < -16) continue;
    const dust = (pop >>> 14 & 1) !== 0;
    const u = words[i + 13]!;
    const f = Math.max(0, Math.min(1, values[i + 7]!));
    const x = bracket(dust ? sedTable.grids.q_pah : sedTable.grids.log10_z_solar, half(u >>> (dust ? 0 : 16) & 65535));
    const y = bracket(dust ? sedTable.grids.log10_u_min : sedTable.grids.log10_age_yr, half(u >>> (dust ? 16 : 0) & 65535));
    for (const id of filterIds) {
      const band = sedTable.bands[id];
      const main = bilinear((dust ? band.dust_diff_by_z : band.star_cont_by_z)[0]!, x, y);
      const companion = bilinear((dust ? band.dust_pdr_by_z : band.star_neb_delta_by_z)[0]!, x, y);
      flux[id] += lum * (dust ? main * (1 - f) + companion * f : main + companion * f);
    }
  }
  return { hash: hash(values), identity: hash(orderedIdentity), seed: hash(orderedSeed), spectra: hash(radiometric), counts, luminosities, flux };
}

const wrap = (angle: number) => Math.atan2(Math.sin(angle), Math.cos(angle));
const h = 1e-5;
// The no-treatment snapshot predates the optional tangent diagnostic export.
const correction = (geometry as typeof geometry & {
  armSegmentTangentCorrection?: (c: geometry.GalaxyStructureContext, k: number, r: number) => number;
}).armSegmentTangentCorrection;
for (const { id, active, params, interior } of cases) {
  const model = generateProceduralSplats(params);
  const c = model.structureCtx;
  const curve = (k: number, r: number, phase = 0) => geometry.spiralArmAngleAtR(c, k, r, phase);
  const completeRadii = Array.from({ length: 601 }, (_, i) => 0.74 * Math.pow(2.4 / 0.74, i / 600));
  const edgeRadius = geometry.barTipRadius(c);
  const extra = [edgeRadius, edgeRadius + 0.65, edgeRadius * Math.exp(0.5), 0.74, 2.4];
  const samples = c.arms.map((_, k) => [...completeRadii, ...extra].map(r => {
    const slope = wrap(curve(k, r * Math.exp(h)) - curve(k, r * Math.exp(-h))) / (2 * h);
    return [curve(k, r), slope, correction?.(c, k, r) ?? 0, curve(k, r, 0.37)];
  }));
  const branches = c.armBranches.map((br) =>
    [br.rFork, br.rMax, br.amp, br.tanPitchBranch, wrap(geometry.evalArmBranchAngleAtR(c, br, br.rFork) - curve(br.parentArmIdx, br.rFork))]);
  const spurs = c.spurs.map((spur, index) => [spur.armIdx, spur.r0, spur.length, spur.amp,
    wrap(geometry.evalSpurPoint(c, index, 0).phi - curve(spur.armIdx, spur.r0, geometry.evalSpiralKinematics(c, spur.r0).dustPhaseRad))]);
  const field = new CameraStarfieldRefiner();
  const base = field.setModel(id, c, model.resolvedStarLum1e6LsunR);
  const dynamic = [];
  if (interior) {
    const capacity = geometry.tierBudgets(params.qualityTier).octreeDynamicCap;
    const splats = new Float32Array(capacity * stride);
    const weights = new Float32Array(capacity);
    for (const { id: pose, camera } of poses) {
      const count = field.updateDynamicOctree(camera, splats, weights, 0, capacity).dynamicPrimCount;
      dynamic.push({ pose, count, hash: hash(splats.subarray(0, count * stride)), weights: hash(weights.subarray(0, count)) });
    }
  }
  console.log(JSON.stringify({
    id, active, samples, sampleRadii: [...completeRadii, ...extra], branches, spurs,
    segments: c.arms.map(arm => (arm as typeof arm & { segment?: object }).segment ?? null),
    macro: stats(model.splats), base: stats(base.baseStars), dynamic, absorbed: model.absorbedBol1e6Lsun,
    emittedIr: model.emittedIr1e6Lsun, resolvedBudget: model.resolvedStarLum1e6LsunR,
  }));
}
