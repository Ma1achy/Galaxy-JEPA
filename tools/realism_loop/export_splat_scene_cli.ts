import fs from 'node:fs';
import { FourArySplatHierarchy } from '../../web/src/photometric/lod-cache';
import { PRESETS, generateProceduralSplats, type CorePresetId } from '../../web/src/photometric/procedural';
import { parseSceneConditioning } from '../../web/src/photometric/scene-conditioning';
import { compileBandLut } from '../../web/src/photometric/spectra';
import { spiralArmAngleAtR } from '../../web/src/photometric/subsystems/galaxy-field';
import { defaultCamera } from '../../web/src/rosse-core/camera';
import {
  RADIATIVE_SPLAT_3D_FLOATS,
  type ObsState,
  type ProceduralGalaxyParams,
} from '../../web/src/photometric/types';

interface ExportRequest {
  preset?: CorePresetId;
  paramsPatch?: Partial<ProceduralGalaxyParams>;
  sceneConditioning?: unknown;
  bandIds?: [string, string, string];
  outBinPath: string;
  outMetaPath: string;
  outDownstreamPath?: string;
}

function wrapPi(a: number): number {
  return ((((a + Math.PI) % (2.0 * Math.PI)) + 2.0 * Math.PI) % (2.0 * Math.PI)) - Math.PI;
}

function main(): void {
  const reqJson = process.argv[2];
  if (!reqJson) {
    console.error('Usage: vite-node export_splat_scene_cli.ts <request_json_or_path>');
    process.exit(2);
  }
  const req: ExportRequest = reqJson.trim().startsWith('{')
    ? JSON.parse(reqJson)
    : JSON.parse(fs.readFileSync(reqJson, 'utf8'));

  const base = PRESETS[req.preset ?? 'spiral'];
  const params: ProceduralGalaxyParams = {
    ...base,
    ...(req.paramsPatch ?? {}),
    ...(req.sceneConditioning === undefined ? {} : parseSceneConditioning(req.sceneConditioning)),
  };

  const gen = generateProceduralSplats(params);
  fs.writeFileSync(
    req.outBinPath,
    Buffer.from(gen.splats.buffer, gen.splats.byteOffset, gen.splats.byteLength),
  );

  // Compute exact signed downstream phase s_down = -winding * min_k wrap(phi - phi_arm_k(R))
  if (req.outDownstreamPath) {
    const ctx = gen.structureCtx;
    const sDown = new Float32Array(gen.count);
    const nArms = Math.max(1, ctx.armsEff);
    for (let i = 0; i < gen.count; i++) {
      const o = i * RADIATIVE_SPLAT_3D_FLOATS;
      const x = gen.splats[o + 0] ?? 0;
      const y = gen.splats[o + 1] ?? 0;
      const r = Math.hypot(x, y);
      const phi = Math.atan2(y, x);
      let bestAbs = 1e9;
      let bestSigned = 0;
      for (let k = 0; k < nArms; k++) {
        const phiArm = spiralArmAngleAtR(ctx, k, r, 0.0);
        const d = wrapPi(phi - phiArm);
        if (Math.abs(d) < bestAbs) {
          bestAbs = Math.abs(d);
          bestSigned = -ctx.winding * d;
        }
      }
      sDown[i] = bestSigned;
    }
    fs.writeFileSync(
      req.outDownstreamPath,
      Buffer.from(sDown.buffer, sDown.byteOffset, sDown.byteLength),
    );
  }

  const bandIds: [string, string, string] = req.bandIds ?? ['sdss.g', 'sdss.r', 'sdss.i'];
  const obs: ObsState = {
    surveyPreset: 'custom_bands',
    bandIds,
    bandWavelengthsUm: [0.4686, 0.6166, 0.748],
    bandLabels: bandIds,
    distanceMpc: 100.0,
    redshiftZ: 0.0,
    displayPsfSigmaPx: 0.0,
    exposureScale: 1.0,
    enableDust: true,
    presentMode: 0,
    provenanceFilter: -1,
  };
  const compiledLut = compileBandLut(obs);

  // Measure FourArySplatHierarchy L0 -> L1 -> L2 branch weight partition conservation:
  // Every L1 child receives 1/4 parent flux & every L2 grandchild receives 1/16 parent flux,
  // so total effective L0-equivalent flux factor = (1/N_L0) * [sum_{L0} w + 0.25*sum_{L1} w + 0.0625*sum_{L2} w]
  // Wait: let's track exact level of each child block via hierarchy tasks!
  const hier = new FourArySplatHierarchy({
    maxLevel: 2,
    childPoolCapacity: 131072,
    maxSpawnsPerFrame: 16384,
  });
  hier.setBaseScene(gen.splats, gen.count, params.seed, 64);

  // 1. True unsplit L0 intrinsic luminosity sum across all base splats
  const softplus = (la: number): number => (la < -18 ? 0 : la > 20 ? la : Math.log1p(Math.exp(la)));
  let lumL0Total = 0;
  for (let i = 0; i < gen.count; i++) {
    lumL0Total += softplus(gen.splats[i * RADIATIVE_SPLAT_3D_FLOATS + 12] ?? -22);
  }

  // 2. Increase zoom=4 inside huge 131072x131072 frustum (0 culled bricks, no pool saturation)
  const camSplit = defaultCamera(131072, 131072);
  camSplit.baseScale256 = 36;
  camSplit.zoom = 4.0;
  const weightsSplit = new Float32Array(gen.count + hier.childPoolCapacity);
  let lastStats = null;
  for (let pass = 0; pass < 6; pass++) {
    const res = hier.update(camSplit, weightsSplit, false);
    lastStats = res.stats;
    if (res.tasks.length === 0) break;
  }
  const childBuf = (hier as unknown as { cpuChildPool: Float32Array }).cpuChildPool;
  let lumSplitTotal = 0;
  for (let i = 0; i < gen.count; i++) {
    lumSplitTotal += softplus(gen.splats[i * RADIATIVE_SPLAT_3D_FLOATS + 12] ?? -22) * (weightsSplit[i] ?? 0);
  }
  for (let c = 0; c < hier.childPoolCapacity; c++) {
    const w = weightsSplit[gen.count + c] ?? 0;
    if (w <= 0) continue;
    lumSplitTotal += softplus(childBuf[c * RADIATIVE_SPLAT_3D_FLOATS + 12] ?? -22) * w;
  }
  const lodFluxConservationRatio = lumL0Total > 1e-9 ? lumSplitTotal / lumL0Total : 1.0;

  const meta = {
    count: gen.count,
    resolvedStarLum1e6LsunR: gen.resolvedStarLum1e6LsunR,
    absorbedBol1e6Lsun: gen.absorbedBol1e6Lsun,
    emittedIr1e6Lsun: gen.emittedIr1e6Lsun,
    hRDust: gen.hRDust,
    hZDust: gen.hZDust,
    ringREff: gen.ringREff,
    winding: gen.structureCtx.winding,
    tanPitch: gen.structureCtx.tanPitch,
    rCorotation: gen.structureCtx.rCorotation,
    armsEff: gen.structureCtx.armsEff,
    kExt: compiledLut.kExt,
    lodStats: lastStats,
    lodFluxConservationRatio,
  };
  fs.writeFileSync(req.outMetaPath, JSON.stringify(meta, null, 2));
}

main();
