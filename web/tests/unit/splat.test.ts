import { describe, expect, it } from 'vitest';
import { cameraRotationMatrix, defaultCamera } from '../../src/rosse-core/camera';
import { pcg4d, randF32 } from '../../src/rosse-core/rng';
import { PhotoStream, ROSSE_RESERVED_STREAM_LIMIT } from '../../src/rosse-core/streams';
import {
  decodeStateFromHash,
  encodeStateToHash,
  exportSplatsToDotSplat,
  exportSplatsToPly,
} from '../../src/photometric/export';
import { morton3D, SparseOctreeLodCache } from '../../src/photometric/lod-cache';
import {
  defaultParams,
  fromVotesPhotometric,
  generateProceduralSplats,
} from '../../src/photometric/procedural';
import {
  attenuationKLambda,
  compileObsSpectralMatrices,
  SURVEY_PRESETS,
} from '../../src/photometric/spectra';
import {
  PROJECTED_SPLAT_2D_FLOATS,
  RADIATIVE_SPLAT_3D_FLOATS,
  SPLAT_RESIDUAL_FLOATS,
  type PersistentGalaxyState,
} from '../../src/photometric/types';

describe('Rosse-core & canonical binary contract', () => {
  it('matches exact WGSL struct byte sizes (64 B / 64 B / 48 B)', () => {
    expect(RADIATIVE_SPLAT_3D_FLOATS * 4).toBe(64);
    expect(SPLAT_RESIDUAL_FLOATS * 4).toBe(64);
    expect(PROJECTED_SPLAT_2D_FLOATS * 4).toBe(48);
  });

  it('keeps Rosse ink RNG streams 0..63 strictly reserved', () => {
    for (const id of Object.values(PhotoStream)) {
      expect(id).toBeGreaterThanOrEqual(ROSSE_RESERVED_STREAM_LIMIT);
    }
  });

  it('produces deterministic pcg4d values matching Python structs.py bit-for-bit', () => {
    const [x, y, z, w] = pcg4d(7, 64, 42, 3);
    // Exact cross-engine oracle from Python galaxy_jepa.splats.structs.pcg4d(7, 64, 42, 3)
    expect([x, y, z, w]).toEqual([373923860, 165502903, 292166604, 2193348780]);
    const u = randF32(7, 64, 42, 3);
    expect(u).toBeCloseTo(0.0870609283, 10);
  });

  it('builds an orthonormal camera rotation matrix', () => {
    const cam = defaultCamera(256, 256);
    cam.inclDeg = 63;
    cam.azDeg = 112;
    cam.paDeg = 37;
    const r = cameraRotationMatrix(cam);
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const dot =
          (r[i * 3 + 0] ?? 0) * (r[j * 3 + 0] ?? 0) +
          (r[i * 3 + 1] ?? 0) * (r[j * 3 + 1] ?? 0) +
          (r[i * 3 + 2] ?? 0) * (r[j * 3 + 2] ?? 0);
        expect(dot).toBeCloseTo(i === j ? 1 : 0, 5);
      }
    }
  });
});

describe('Multi-wavelength spectra & procedural generator', () => {
  it('enforces UV > Optical > NIR extinction and strong JWST MIRI PAH emission', () => {
    expect(attenuationKLambda(0.15)).toBeGreaterThan(attenuationKLambda(0.55));
    expect(attenuationKLambda(0.55)).toBeCloseTo(1.0, 3);
    expect(attenuationKLambda(2.0)).toBeLessThan(0.25);

    const miri = SURVEY_PRESETS.jwst_miri;
    const mat = compileObsSpectralMatrices({
      surveyPreset: 'jwst_miri',
      bandWavelengthsUm: [...miri.wavelengthsUm] as [number, number, number],
      bandLabels: [...miri.bandLabels] as [string, string, string],
      psfSigmaPx: miri.psfSigmaPx,
      exposureScale: 0.25,
      enableDust: true,
      redshiftZ: 0,
      spikeMode: 2,
      provenanceFilter: -1,
      observedBandNote: 'Simulated Procedural',
    });
    // PAH channel (dustMatB[0] @ 7.7 um & dustMatG[0] @ 11.3 um) must be strongly positive!
    expect(mat.dustMatB[0]).toBeGreaterThan(0.5);
    expect(mat.dustMatG[0]).toBeGreaterThan(0.5);
    expect(mat.dustMatR[1]).toBeGreaterThan(0.3);
  });

  it('supports unrestricted 12-arm + 3-ring generation and raw-only fromVotesPhotometric', () => {
    expect(() =>
      fromVotesPhotometric({ t01_smooth_or_features_a01_smooth_debiased: 0.5 }),
    ).toThrow(/Disqualified GZ2 vote variant/);

    const gen = generateProceduralSplats(
      defaultParams({ nStellar: 256, nDustEmit: 64, arms: 12, nRings: 3, ring: 0.7, unrestricted: true }),
    );
    expect(gen.count).toBeGreaterThanOrEqual(256);
    expect(gen.splats.length).toBe(gen.count * 16);
    expect(gen.residuals.every((v) => v === 0)).toBe(true);
  });
});

describe('Tier-2 Morton octree LOD cache & 3DGS exporters', () => {
  it('achieves 0 cache misses on constant-zoom orbit revisit', () => {
    const cache = new SparseOctreeLodCache(1024, 64);
    const visible = [0, 1, 2, 3, 4];
    const radii = new Float32Array([6, 8, 2, 10, 5]);
    const pos = new Float32Array(5 * 16);
    expect(morton3D(0.1, -0.2, 0.01)).toBeGreaterThan(0);

    const pass1 = cache.update(visible, radii, pos, 4.0, 1);
    expect(pass1.tasks.length).toBe(4);
    expect(pass1.stats.cacheMisses).toBe(4);

    // Second frame at identical zoom -> 100% cache hits, 0 misses!
    const pass2 = cache.update(visible, radii, pos, 4.0, 1);
    expect(pass2.tasks.length).toBe(0);
    expect(pass2.stats.cacheMisses).toBe(0);
    expect(pass2.stats.cacheHits).toBe(4);
  });

  it('round-trips persistent URL hash state and writes valid .ply and .splat binaries', () => {
    const state: PersistentGalaxyState = {
      version: 'galaxy-jepa-s0-v1',
      params: defaultParams({ nStellar: 64, nDustEmit: 16 }),
      camera: defaultCamera(256, 256),
      obs: {
        surveyPreset: 'sdss_opt',
        bandWavelengthsUm: [0.748, 0.6166, 0.4686],
        bandLabels: ['i', 'r', 'g'],
        psfSigmaPx: 1.45,
        exposureScale: 0.25,
        enableDust: true,
        redshiftZ: 0,
        spikeMode: 0,
        provenanceFilter: -1,
        observedBandNote: 'Simulated Procedural',
      },
    };
    const hash = encodeStateToHash(state);
    const decoded = decodeStateFromHash(hash);
    expect(decoded).toEqual(state);

    const gen = generateProceduralSplats(state.params);
    const ply = exportSplatsToPly(gen.splats, gen.count);
    expect(new TextDecoder().decode(ply.slice(0, 32))).toContain('ply\nformat binary_little_endian');
    const dotSplat = exportSplatsToDotSplat(gen.splats, gen.count);
    expect(dotSplat.byteLength).toBe(gen.count * 32);
  });
});
