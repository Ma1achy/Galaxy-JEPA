import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { findScenario } from './web/src/photometric/presets';
import { generateProceduralSplats } from './web/src/photometric/procedural';
import {
  BAND_LUT_HEADER_VEC4S, BAND_LUT_N_AGE, BAND_LUT_N_STAR, compileBandLut,
} from './web/src/photometric/spectra';
import { CameraStarfieldRefiner } from './web/src/photometric/subsystems/camera-starfield';
import { tierBudgets } from './web/src/photometric/subsystems/galaxy-field';
import {
  RADIATIVE_SPLAT_3D_FLOATS as stride, SplatArchetype, SplatComponent, SplatFlags, type ObsState,
} from './web/src/photometric/types';
import type { CameraState } from './web/src/rosse-core/camera';

const obs = {
  presentMode: 2, surveyPreset: 'custom_bands', distanceMpc: 8.58, redshiftZ: 0,
  bandIds: ['hst.wfc3.f657n', 'hst.wfc3.f657n', 'hst.acs.f814w'],
  bandWavelengthsUm: [0.6567, 0.6567, 0.8057],
} satisfies Partial<ObsState>;
const lut = compileBandLut(obs as ObsState).lut;
const recipe = {
  preset: 'spiral', fixedSeeds: [628, 7, 941], observations: obs,
  camera: {
    mode: 'orbit', inclDeg: 22, azDeg: 0, paDeg: 0, winding: 1,
    zoom: 1, width: 1280, height: 1280, baseScale256: 58.32701158731756,
    persp: 0, panGal: [0, 0, 0], autoPersp: false,
  } satisfies CameraState,
};
const variants = {
  baseline: {},
  noCompactHii: { enableHiiNebulae: false },
  noClusters: { enableStarClusters: false },
  noCamera: { enableCameraStars: false },
};
const poses = {
  exp0067: recipe.camera,
  zoom14: { ...recipe.camera, zoom: 14 },
};
const f32 = Math.fround;
function sha(bytes: ArrayBufferView) {
  return createHash('sha256').update(Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength)).digest('hex');
}
function half(value: number) {
  const sign = (value & 0x8000) === 0 ? 1 : -1;
  const exponent = (value >>> 10) & 31;
  const mantissa = value & 1023;
  if (exponent === 0) return sign * 2 ** -24 * mantissa;
  assert.notEqual(exponent, 31, 'unpacked scores must be finite');
  return sign * 2 ** (exponent - 15) * (1 + mantissa / 1024);
}
function amplitude(value: number, round: typeof f32) {
  if (value < -16) return 0;
  if (value > 20) return value;
  const e = round(Math.exp(value));
  if (value < -8) return round(e * round(1 + round(e * round(-0.5 + round(e / 3)))));
  return round(Math.log(round(1 + e)));
}
function bracket(value: number, offset: number, count: number, round: typeof f32) {
  const x = Math.min(lut[offset + count - 1], Math.max(lut[offset], value));
  let right = 1;
  for (let j = 1; j < count - 1; j++) if (lut[offset + j] <= x) right = j + 1;
  const span = Math.max(round(lut[offset + right] - lut[offset + right - 1]), 1e-8);
  const f = Math.max(0, Math.min(1, round(round(x - lut[offset + right - 1]) / span)));
  return { left: right - 1, right, f };
}
function interpolate(left: number, weights: number[], indices: number[], channel: number, round: typeof f32) {
  let sum = round(weights[0] * lut[4 * (left + indices[0]) + channel]);
  for (let i = 1; i < 4; i++) {
    sum = round(sum + round(weights[i] * lut[4 * (left + indices[i]) + channel]));
  }
  return sum;
}
function stellarFlux(age: number, metal: number, nebFraction: number, amp: number, round: typeof f32) {
  const a = bracket(age, 5, 22, round);
  const z = bracket(metal, 0, 5, round);
  const weights = [
    round(round(1 - z.f) * round(1 - a.f)), round(round(1 - z.f) * a.f),
    round(z.f * round(1 - a.f)), round(z.f * a.f),
  ];
  const index = [
    z.left * BAND_LUT_N_AGE + a.left, z.left * BAND_LUT_N_AGE + a.right,
    z.right * BAND_LUT_N_AGE + a.left, z.right * BAND_LUT_N_AGE + a.right,
  ];
  return [0, 2].map(channel => {
    const sc = interpolate(BAND_LUT_HEADER_VEC4S, weights, index, channel, round);
    const sn = interpolate(BAND_LUT_HEADER_VEC4S + BAND_LUT_N_STAR, weights, index, channel, round);
    return { continuum: round(amp * sc), nebular: round(amp * round(nebFraction * sn)) };
  });
}
const lutDustStart = 4 * (BAND_LUT_HEADER_VEC4S + 2 * BAND_LUT_N_STAR);
for (let i = 4 * BAND_LUT_HEADER_VEC4S; i < lut.length; i += 4) {
  assert.equal(lut[i], lut[i + 1], 'duplicate F657N channels');
  if (i >= lutDustStart) {
    assert.equal(lut[i], 0, 'F657N dust emission');
    assert.equal(lut[i + 2], 0, 'F814W dust emission');
  }
}
function sourceGroup(component: number, archetype: number, flags: number, pool: string) {
  if (flags & SplatFlags.IS_DUST_EMISSION) return pool + 'Dust';
  if (pool === 'base') {
    assert.equal(archetype, SplatArchetype.POINT_STAR);
    return 'basePoint';
  }
  if (pool === 'dynamic') {
    if (archetype === SplatArchetype.HII_NEBULA) return 'dynamicHii';
    if (archetype === SplatArchetype.POINT_STAR) return 'dynamicPoint';
    if (archetype === SplatArchetype.AGN_OUTFLOW) return 'dynamicReflection';
    throw new Error('unexpected dynamic archetype: ' + archetype);
  }
  if (flags & SplatFlags.IS_FOREGROUND_STAR) return 'macroForeground';
  if (archetype === SplatArchetype.HII_NEBULA) return 'macroHii';
  if (archetype === SplatArchetype.STAR_CLUSTER) {
    return component === SplatComponent.CLUMP ? 'macroYoungCluster' : 'macroOldCluster';
  }
  if (archetype === SplatArchetype.DIFFUSE_STELLAR) {
    return component === SplatComponent.DISC ? 'macroDiffuseDisc' : 'macroOtherDiffuse';
  }
  if (archetype === SplatArchetype.POINT_STAR || archetype === SplatArchetype.AGN_OUTFLOW) return 'macroAgn';
  throw new Error('unexpected macro archetype: ' + archetype);
}
function makeGroup() {
  return {
    count: 0, activeCount: 0, fNebNonzeroCount: 0, nebularNonzeroCount: 0,
    lrAmp: 0, continuumF657N: 0, nebularF657N: 0, continuumF814W: 0, nebularF814W: 0,
    nebularF657NDouble: 0,
    nebularF657NByLogAge: [0, 0, 0, 0],
    effectiveFNebValues: {} as Record<string, number>,
  };
}
function summarize(buffer: Float32Array, pool: string, weights?: Float32Array) {
  assert.equal(buffer.length % stride, 0);
  const words = new Uint32Array(buffer.buffer, buffer.byteOffset, buffer.length);
  const groups: Record<string, ReturnType<typeof makeGroup>> = {};
  const positions: Record<string, ReturnType<typeof createHash>> = {};
  for (let i = 0; i < buffer.length; i += stride) {
    const word = words[i + 3];
    const flags = word >>> 14;
    const kind = sourceGroup((word >>> 8) & 15, (flags >>> 6) & 7, flags, pool);
    const group = groups[kind] ??= makeGroup();
    group.count += 1;
    const hash = positions[kind] ??= createHash('sha256');
    hash.update(Buffer.from(words.buffer, words.byteOffset + 4 * i, 4 * 3));
    const weight = weights?.[i / stride] ?? 1;
    const logAmp = buffer[i + 12];
    const amp = amplitude(logAmp, f32);
    if (weight <= 1e-6 || amp <= 0) continue;
    group.activeCount += 1;
    if (flags & SplatFlags.IS_DUST_EMISSION) continue;
    const age = half(words[i + 13] & 0xffff);
    const metal = half(words[i + 13] >>> 16);
    const nebScale = Math.max(0, Math.min(1, buffer[i + 7]));
    const bands = stellarFlux(age, metal, nebScale, amp, f32);
    const extended = stellarFlux(age, metal, nebScale, amplitude(logAmp, x => x), x => x);
    for (const band of bands) assert(band.continuum >= 0 && band.nebular >= 0);
    if (nebScale > 0) {
      group.fNebNonzeroCount += 1;
      const key = nebScale.toFixed(4);
      group.effectiveFNebValues[key] = (group.effectiveFNebValues[key] ?? 0) + 1;
    }
    if (bands[0].nebular > 0) group.nebularNonzeroCount += 1;
    const ageBin = age < 6.5 ? 0 : age < 6.75 ? 1 : age < 7.3 ? 2 : 3;
    group.lrAmp += f32(weight * amp);
    group.continuumF657N += f32(weight * bands[0].continuum);
    group.nebularF657N += f32(weight * bands[0].nebular);
    group.continuumF814W += f32(weight * bands[1].continuum);
    group.nebularF814W += f32(weight * bands[1].nebular);
    group.nebularF657NDouble += weight * extended[0].nebular;
    group.nebularF657NByLogAge[ageBin] += f32(weight * bands[0].nebular);
  }
  const positionHashes = Object.fromEntries(Object.entries(positions).map(([name, h]) => [name, h.digest('hex')]));
  assert.equal(Object.values(groups).reduce((sum, group) => sum + group.count, 0), buffer.length / stride);
  for (const group of Object.values(groups)) {
    assert(Math.abs(group.nebularF657N - group.nebularF657NDouble) <= 0.001 * group.nebularF657NDouble);
    assert(Math.abs(group.nebularF657N - group.nebularF657NByLogAge.reduce((x, y) => x + y, 0))
      <= 1e-12 * group.nebularF657N);
  }
  return { count: buffer.length / stride, sha256: sha(buffer), groups, positionHashes };
}
function anchors(model: ReturnType<typeof generateProceduralSplats>) {
  const result = [{ count: 0, lrAmp: 0 }, { count: 0, lrAmp: 0 }, { count: 0, lrAmp: 0 }];
  for (const anchor of model.structureCtx.anchors) {
    result[anchor.kind].count += 1;
    result[anchor.kind].lrAmp += anchor.lum1e6Lsun;
  }
  return result;
}
function sum(grouped: ReturnType<typeof summarize>) {
  const result = { continuumF657N: 0, nebularF657N: 0, continuumF814W: 0, nebularF814W: 0 };
  for (const group of Object.values(grouped.groups)) {
    for (const field of ['continuumF657N', 'nebularF657N', 'continuumF814W', 'nebularF814W'] as const) {
      result[field] += group[field];
    }
  }
  return result;
}
function run(seed: number, variant: keyof typeof variants, options: typeof variants[keyof typeof variants]) {
  const params = { ...findScenario(recipe.preset).params, seed, nFgStars: 0, ...options };
  const model = generateProceduralSplats(params);
  const starfield = new CameraStarfieldRefiner();
  const { baseStars, baseCount } = starfield.setModel('witness', model.structureCtx, model.resolvedStarLum1e6LsunR);
  assert.equal(model.count, model.splats.length / stride);
  assert.equal(baseCount, baseStars.length / stride);
  const macro = summarize(model.splats, 'macro');
  const base = summarize(baseStars, 'base');
  assert.equal(base.groups.basePoint?.fNebNonzeroCount ?? 0, 0);
  const dynamic: Record<string, unknown> = {};
  if (variant === 'baseline') {
    const cap = baseCount > 0 ? tierBudgets(params.qualityTier).octreeDynamicCap : 0;
    for (const [name, camera] of Object.entries(poses)) {
      const data = new Float32Array(cap * stride);
      const weights = new Float32Array(cap);
      let stats: ReturnType<typeof starfield.updateDynamicOctree>;
      for (let warm = 0; warm < 3; warm++) stats = starfield.updateDynamicOctree(camera, data, weights, 0, cap);
      const used = stats!.dynamicPrimCount;
      const visibleWeights = weights.subarray(0, used);
      const snapshot = summarize(data.subarray(0, used * stride), 'dynamic', visibleWeights);
      dynamic[name] = { ...snapshot, ...sum(snapshot), capacity: cap, weightsSha256: sha(visibleWeights),
        activeOctreeLevels: stats!.activeOctreeLevels };
    }
  }
  if (variant === 'noCamera') assert.equal(base.count, 0);
  if (variant === 'noCompactHii') assert(!macro.groups.macroHii);
  if (variant === 'noClusters') assert(!macro.groups.macroYoungCluster && !macro.groups.macroOldCluster);
  return {
    seed, variant, totalLrModel: params.intrinsicLum1e6LsunR,
    resolvedStarLrAllocated: model.resolvedStarLum1e6LsunR,
    effectiveParams: params,
    anchorsByKind: anchors(model), macro, base, dynamic,
    totalMacro: sum(macro), totalBase: sum(base),
  };
}
const cases = recipe.fixedSeeds.flatMap(seed => Object.entries(variants)
  .map(([variant, options]) => run(seed, variant as keyof typeof variants, options)));
for (const seed of recipe.fixedSeeds) {
  const ofSeed = cases.filter(item => item.seed === seed);
  for (const item of ofSeed) {
    assert.equal(item.macro.positionHashes.macroDiffuseDisc, ofSeed[0].macro.positionHashes.macroDiffuseDisc,
      'subsystem toggle unexpectedly moved diffuse disc positions');
  }
}
console.log(JSON.stringify({ recipe, lutSha256: sha(lut), cases }, null, 2));
