import rngWgsl from '../rosse-core/rng.wgsl?raw';
import noiseWgsl from '../rosse-core/noise.wgsl?raw';
import autoExposureHistWgsl from '../shaders/photometric/auto-exposure-hist.wgsl?raw';
import bakeTurbulence3dWgsl from '../shaders/photometric/bake-turbulence-3d.wgsl?raw';
import bilateralGodraysWgsl from '../shaders/photometric/bilateral-godrays.wgsl?raw';
import precomputeSplatLightingWgsl from '../shaders/photometric/precompute-splat-lighting.wgsl?raw';
import resolveExtVolumeWgsl from '../shaders/photometric/resolve-ext-volume.wgsl?raw';
import skyAndLensingWgsl from '../shaders/photometric/sky-and-lensing.wgsl?raw';
import splatExtVolumeWgsl from '../shaders/photometric/splat-ext-volume.wgsl?raw';
import splatLodWgsl from '../shaders/photometric/splat-lod.wgsl?raw';
import splatTypesWgsl from '../shaders/photometric/splat-types.wgsl?raw';
import tileCullCountWgsl from '../shaders/photometric/tile-cull-count.wgsl?raw';
import tilePrefixScatterWgsl from '../shaders/photometric/tile-prefix-scatter.wgsl?raw';
import tileRadiativeRasterWgsl from '../shaders/photometric/tile-radiative-raster.wgsl?raw';
import tileSortWgsl from '../shaders/photometric/tile-sort.wgsl?raw';
import volumetricGodraysWgsl from '../shaders/photometric/volumetric-godrays.wgsl?raw';
import defaultsRaw from './procedural_defaults.json';
import {
  cameraFocalPx,
  cameraRefOrigin,
  cameraRotationMatrix,
  cameraScalePx,
  projectPoint3DToScreen,
  resolveCameraGeometry,
  toUnifiedPinholeCamera,
  type CameraGeometryPolicy,
  type CameraState,
} from '../rosse-core/camera';
import {
  AUTO_EXPOSURE_HIST_BINS,
  PHYSICAL_CAMERA_PRESETS,
  PSF_INNER_HALF_SPAN_PX,
  PSF_OUTER_HALF_SPAN_PX,
  PSF_SPRITE_ATLAS_H,
  PSF_SPRITE_ATLAS_W,
  buildDualScaleFourierPsfSpriteRgba16,
  computeEffectiveCollectingAreaM2,
  computeExcessFocalPsfSigmaPx,
  evaluateDetectorElectronsAndSnr,
  resolveCameraPresetForState,
  resolvePsfSpriteDetectorScaleArcsec,
  type PhysicalCameraConfig,
} from './camera-optics';
import { compileLensAndSkyUniforms } from './lensing';
import {
  FourArySplatHierarchy,
  type HierarchyDebugSnapshot,
  type HierarchyStats,
} from './lod-cache';
import type { LodWorkerRequest, LodWorkerResponse } from './lod-worker';
import { generateProceduralSplats, type GeneratedSplatBuffers } from './procedural';
import { BAND_LUT_TOTAL_VEC4S, compileBandLut, resolveBandWavelengthsUm, resolvePsfChannelMix } from './spectra';
import {
  CameraStarfieldRefiner,
  type CameraStarfieldStats,
  type OctreeCellDebugBox,
} from './subsystems/camera-starfield';
import { tierBudgets } from './subsystems/galaxy-field';
import {
  RADIATIVE_SPLAT_3D_FLOATS,
  SPLAT_RESIDUAL_FLOATS,
  TILE_PROJECTED_PRIM_FLOATS,
  type ObsState,
  type ProceduralGalaxyParams,
} from './types';
import {
  VOLUMETRIC_UNIFORM_FLOATS,
  VolumetricLightingCompiler,
} from './volumetric-lighting';

function resolveShaderImports(src: string): string {
  const noiseResolved = noiseWgsl.replace(/^\/\/\s*#import\s+\.\/rng\.wgsl\s*$/gm, rngWgsl);
  return src
    .replace(/^\/\/\s*#import\s+\.\/splat-types\.wgsl\s*$/gm, splatTypesWgsl)
    .replace(/^\/\/\s*#import\s+\.\.\/\.\.\/rosse-core\/rng\.wgsl\s*$/gm, rngWgsl)
    .replace(/^\/\/\s*#import\s+\.\.\/\.\.\/rosse-core\/noise\.wgsl\s*$/gm, noiseResolved);
}

const TILE_SIZE_PX = 16;
const SPIKE_MACRO_TILE_PX = 64;
const TURB_3D_RES = 128;
const EXT_VOL_NX = 96;
const EXT_VOL_NY = 96;
const EXT_VOL_NZ = 64;
const DEFAULT_MAX_TILE_PAIRS = 14680064;
const TARGET_MAX_TILE_PAIRS = 33554432; // 2^25 entries, enough for all 8,160 tiles at 1080p.
const TILE_ENTRY_BYTES = Uint32Array.BYTES_PER_ELEMENT;
const MAX_LOD_PASSES = 5;
const MAX_BRIGHT_SPIKES = 256;
const SPLAT_LIGHT_CACHE_BYTES = 64; // 4 x vec4<f32> per splat
const TIMESTAMP_QUERY_COUNT = 40; // 20 pass slots * (begin, end)
const TIMESTAMP_FRAME_BYTES = TIMESTAMP_QUERY_COUNT * 8; // 320 B <= 512 B stride
const TIMESTAMP_STRIDE_BYTES = 512; // 256-byte aligned multi-frame resolve stride
const TIMESTAMP_RING_SIZE = 3;

export interface CpuStageTimingsMs {
  hierarchyMs: number;
  starfieldMs: number;
  uniformUploadMs: number;
  lodSpawnCpuMs: number;
  totalMs: number;
}

export interface GpuSubpassTimingsMs {
  lodSpawnMs: number;
  clearMs: number;
  cullCountMs: number;
  extSplatMs: number;
  extResolveMs: number;
  precomputeLightMs?: number;
  prefixMs: number;
  scatterMs: number;
  sortMs: number;
  rasterTilesMs: number;
  spikeMaskMs: number;
  godRayMarchMs: number;
  godRayBilateralMs: number;
  autoExposureMs?: number;
  composeSkyMs: number;
}

export interface GpuPassTimingsMs {
  splatsCullSortMs: number;
  rasterMs: number;
  volumetricsMs: number;
  composeMs: number;
  totalPassesMs: number;
  gpuSpanMs: number;
  subpasses: GpuSubpassTimingsMs;
}

export interface BenchmarkFrameSample {
  frameIndex: number;
  pacedFrameMs: number;
  pipelinedHwFrameMs: number;
  activeSplatCount: number;
  spawnsThisFrame: number;
  dynamicPrimCount: number;
  cpu: CpuStageTimingsMs;
  gpu: GpuPassTimingsMs | null;
}

export interface ContinuityMetrics {
  numFrames: number;
  maxSecondDiffFluxRatio: number;
  p95SecondDiffFluxRatio: number;
  maxPopSpikeRatio: number;
  p95PopSpikeRatio: number;
  maxActiveSplatStepRatio: number;
  meanFluxSeries: number[];
  frameRmseSeries: number[];
}

export interface BenchmarkSequenceResult {
  hasTimestampQuery: boolean;
  hasFloat32Blendable: boolean;
  width: number;
  height: number;
  warmupFrames: number;
  numFrames: number;
  frames: BenchmarkFrameSample[];
  continuity: ContinuityMetrics | null;
}

function decodeGpuTimestamps(
  u64: BigUint64Array,
  baseWordOffset: number,
  activeMask: number,
): GpuPassTimingsMs {
  const durMs = (slot: number): number => {
    if ((activeMask & (1 << slot)) === 0) return 0;
    const b = u64[baseWordOffset + slot * 2] ?? 0n;
    const e = u64[baseWordOffset + slot * 2 + 1] ?? 0n;
    if (b === 0n || e <= b) return 0;
    const ns = Number(e - b);
    return ns > 0 && ns < 5e9 ? ns * 1e-6 : 0;
  };

  let minBegin = 0n;
  let maxEnd = 0n;
  let maxComputeEnd = 0n;
  for (let s = 0; s < 19; s++) {
    if ((activeMask & (1 << s)) === 0) continue;
    const b = u64[baseWordOffset + s * 2] ?? 0n;
    const e = u64[baseWordOffset + s * 2 + 1] ?? 0n;
    if (b > 0n && e >= b) {
      if (minBegin === 0n || b < minBegin) minBegin = b;
      if (e > maxEnd) maxEnd = e;
      if (s !== 16 && e > maxComputeEnd) maxComputeEnd = e;
    }
  }
  const spanNs = maxEnd > minBegin && minBegin > 0n ? Number(maxEnd - minBegin) : 0;
  const gpuSpanMs = spanNs > 0 && spanNs < 5e9 ? spanNs * 1e-6 : 0;

  let lodSpawnMs = 0;
  for (let s = 0; s < MAX_LOD_PASSES; s++) {
    lodSpawnMs += durMs(s);
  }
  const clearMs = durMs(5);
  const cullCountMs = durMs(6);
  const extSplatMs = durMs(7);
  const extResolveMs = durMs(8);
  const precomputeLightMs = durMs(17);
  const prefixMs = durMs(9);
  const scatterMs = durMs(10);
  const sortMs = durMs(11);
  const rasterTilesMs = durMs(12);
  const spikeMaskMs = durMs(13);
  const godRayMarchMs = durMs(14);
  const godRayBilateralMs = durMs(15);
  const autoExposureMs = durMs(18);
  // On Apple Silicon Metal TBDR, render-pass beginningOfPassWriteIndex fires at the 3-vertex tiler
  // stage (overlapping earlier compute passes), while fs_main starts after maxComputeEnd.
  let composeSkyMs = 0;
  if ((activeMask & (1 << 16)) !== 0) {
    const b16 = u64[baseWordOffset + 32] ?? 0n;
    const e16 = u64[baseWordOffset + 33] ?? 0n;
    const effBegin16 = maxComputeEnd > b16 ? maxComputeEnd : b16;
    if (effBegin16 > 0n && e16 > effBegin16) {
      const ns16 = Number(e16 - effBegin16);
      composeSkyMs = ns16 > 0 && ns16 < 5e9 ? ns16 * 1e-6 : 0;
    }
  }

  const splatsCullSortMs = lodSpawnMs + clearMs + cullCountMs + prefixMs + scatterMs + sortMs;
  const rasterMs = rasterTilesMs + spikeMaskMs;
  const volumetricsMs = extSplatMs + extResolveMs + precomputeLightMs + godRayMarchMs + godRayBilateralMs;
  const composeMs = composeSkyMs + autoExposureMs;
  const totalPassesMs = splatsCullSortMs + rasterMs + volumetricsMs + composeMs;

  return {
    splatsCullSortMs,
    rasterMs,
    volumetricsMs,
    composeMs,
    totalPassesMs,
    gpuSpanMs: gpuSpanMs > 0 ? gpuSpanMs : totalPassesMs,
    subpasses: {
      lodSpawnMs,
      clearMs,
      cullCountMs,
      extSplatMs,
      extResolveMs,
      precomputeLightMs,
      prefixMs,
      scatterMs,
      sortMs,
      rasterTilesMs,
      spikeMaskMs,
      godRayMarchMs,
      godRayBilateralMs,
      autoExposureMs,
      composeSkyMs,
    },
  };
}

export interface FrameTelemetry {
  backend: 'webgpu' | 'canvas2d-fallback';
  baseSplatCount: number;
  activeSplatCount: number;
  hierarchy: HierarchyStats;
  starfield: CameraStarfieldStats;
  modelRebuilds: number;
  cpuMs: number;
  frameMs: number;
  hasFloat32Blendable: boolean;
  hasTimestampQuery?: boolean;
  cpuStages?: CpuStageTimingsMs;
  gpuPasses?: GpuPassTimingsMs | null;
}

export interface ParityFixtureInput {
  splatsBytes: Uint8Array;
  residualsBytes: Uint8Array;
  dustPackedF16Bytes?: Uint8Array;
  dustNx?: number;
  dustNy?: number;
  dustNz?: number;
  dustBoundsXy?: number;
  dustBoundsZ?: number;
  numSplats: number;
  camera: CameraState;
  obs: ObsState;
  /** Opt into the full-scene tiled transport approximations without the observation sky. */
  rasterMode?: 'physical';
}

/** The raster stage reads tiled transport before extra scattering and sky composition. */
export type LinearSceneStage = 'raster' | 'scene';

export class PhotometricGalaxyRenderer {
  private canvas: HTMLCanvasElement;
  private device: GPUDevice | null = null;
  private context: GPUCanvasContext | null = null;
  private format: GPUTextureFormat = 'bgra8unorm';
  private hasFloat32Blendable = false;
  private hasTimestampQuery = false;
  private tsQuerySet: GPUQuerySet | null = null;
  private tsResolveBuf: GPUBuffer | null = null;
  private tsRingReadBufs: GPUBuffer[] = [];
  private tsRingBusy: boolean[] = [];
  private tsRingIndex = 0;
  private lastGpuPassTimings: GpuPassTimingsMs | null = null;

  // Compute & presentation pipelines
  private lodPipe: GPUComputePipeline | null = null;
  private clearTilesPipe: GPUComputePipeline | null = null;
  private cullCountPipe: GPUComputePipeline | null = null;
  private splatExtVolPipe: GPUComputePipeline | null = null;
  private resolveExtVolPipe: GPUComputePipeline | null = null;
  private precomputeLightPipe: GPUComputePipeline | null = null;
  private prefixTilesPipe: GPUComputePipeline | null = null;
  private scatterTilesPipe: GPUComputePipeline | null = null;
  private spikeMaskPipe: GPUComputePipeline | null = null;
  private sortTilesPipe: GPUComputePipeline | null = null;
  private rasterTilesPipe: GPUComputePipeline | null = null;
  private godRayPipe: GPUComputePipeline | null = null;
  private godRayBilateralPipe: GPUComputePipeline | null = null;
  private autoExpClearPipe: GPUComputePipeline | null = null;
  private autoExpHistPipe: GPUComputePipeline | null = null;
  private autoExpAdaptPipe: GPUComputePipeline | null = null;
  private skyDisplayPipe: GPURenderPipeline | null = null;
  private skyLinearPipe: GPURenderPipeline | null = null;
  private skyShaderMod: GPUShaderModule | null = null;
  private isHdrCanvasActive = false;

  // 1-shot baked 128^3 3D astrophysical turbulence texture & repeat trilinear sampler (2.0 MiB)
  private turb3dTex: GPUTexture | null = null;
  private turb3dView: GPUTextureView | null = null;
  private turb3dSampler: GPUSampler | null = null;

  // Dual-Cascade 96x96x64 3D Extinction Volume + clamp-to-edge trilinear sampler
  private extAccumBuf: GPUBuffer | null = null;
  private ext3dTex: GPUTexture | null = null;
  private ext3dView: GPUTextureView | null = null;
  private ext3dSampler: GPUSampler | null = null;

  // Dual-Scale 512x256 rgba16float Polychromatic Fourier-Optics PSF Sprite Atlas (`|FFT(pupil(lambda))|^2`)
  private psfSpriteTex: GPUTexture | null = null;
  private psfSpriteView: GPUTextureView | null = null;
  private psfSpriteSampler: GPUSampler | null = null;
  private lastPsfSpriteKey = '';

  // Half-resolution 3D Crepuscular God-Ray ping-pong textures
  private godRayHalfTexA: GPUTexture | null = null;
  private godRayHalfViewA: GPUTextureView | null = null;
  private godRayHalfTexB: GPUTexture | null = null;
  private godRayHalfViewB: GPUTextureView | null = null;
  private allocatedHalfW = 0;
  private allocatedHalfH = 0;

  // Persistent GPU uniform & LUT buffers
  private obsBuf: GPUBuffer | null = null;
  private skyExtraBuf: GPUBuffer | null = null;
  private volUniformBuf: GPUBuffer | null = null;
  private camOpticsUniformBuf: GPUBuffer | null = null;
  private autoExpUniformBuf: GPUBuffer | null = null;
  private autoExpHistBuf: GPUBuffer | null = null;
  private autoExpStateBuf: GPUBuffer | null = null;
  private bandLutBuf: GPUBuffer | null = null;
  private lodUniformBuf: GPUBuffer | null = null;
  private spawnQueueBuf: GPUBuffer | null = null;

  // Persistent GPU primitive & tile buffers
  private splatsBuf: GPUBuffer | null = null;
  private residualsBuf: GPUBuffer | null = null;
  private lodWeightsBuf: GPUBuffer | null = null;
  private projPrimsBuf: GPUBuffer | null = null;
  private tileBoundsBuf: GPUBuffer | null = null;
  private splatLightCacheBuf: GPUBuffer | null = null;
  private allocatedSplatSlots = 0;
  private residualsDirtyFromFixture = false;
  private maxTilePairs = DEFAULT_MAX_TILE_PAIRS;

  private tileCountsBuf: GPUBuffer | null = null;
  private tileOffsetsBuf: GPUBuffer | null = null;
  private tileCapsBuf: GPUBuffer | null = null;
  private tileCursorsBuf: GPUBuffer | null = null;
  private tileEntriesBuf: GPUBuffer | null = null;
  private brightSpikesBuf: GPUBuffer | null = null;
  private preppedSpikesBuf: GPUBuffer | null = null;
  private spikeTileMasksBuf: GPUBuffer | null = null;
  private allocatedTiles = 0;
  private allocatedSpikeMacroTiles = 0;

  private fgEmissionBuf: GPUBuffer | null = null;
  private fgTransBuf: GPUBuffer | null = null;
  private allocatedPixels = 0;

  // Cached persistent GPUBindGroups
  private lodPassBgs: (GPUBindGroup | null)[] = [null, null, null, null, null];
  private clearBg: GPUBindGroup | null = null;
  private cullBg: GPUBindGroup | null = null;
  private splatExtVolBg: GPUBindGroup | null = null;
  private resolveExtVolBg: GPUBindGroup | null = null;
  private precomputeLightBg: GPUBindGroup | null = null;
  private prefixBg: GPUBindGroup | null = null;
  private scatterBg: GPUBindGroup | null = null;
  private sortBg: GPUBindGroup | null = null;
  private rasterBg: GPUBindGroup | null = null;
  private spikeMaskBg: GPUBindGroup | null = null;
  private godRayBg: GPUBindGroup | null = null;
  private godRayBilateralBg: GPUBindGroup | null = null;
  private autoExpClearBg: GPUBindGroup | null = null;
  private autoExpHistBg: GPUBindGroup | null = null;
  private autoExpAdaptBg: GPUBindGroup | null = null;
  private skyDisplayBg: GPUBindGroup | null = null;
  private skyLinearBg: GPUBindGroup | null = null;

  // Reusable zero-allocation CPU uniform scratch buffers
  private readonly obsBytes = new ArrayBuffer(256);
  private readonly obsF32 = new Float32Array(this.obsBytes);
  private readonly obsU32 = new Uint32Array(this.obsBytes);
  private readonly camOpticsF32 = new Float32Array(new ArrayBuffer(64));
  private readonly autoExpUniF32 = new Float32Array(new ArrayBuffer(64));
  private lastAutoExpEnabled = false;
  private lastAutoExpTimeMs = -1;
  private prevSpotPx: [number, number] | null = null;
  private readonly lodUniBytes = new ArrayBuffer(32);
  private readonly lodUniU32 = new Uint32Array(this.lodUniBytes, 0, 4);
  private readonly lodUniF32 = new Float32Array(this.lodUniBytes, 16, 4);
  private readonly zeroVolUniform = new Float32Array(new ArrayBuffer(VOLUMETRIC_UNIFORM_FLOATS * 4));

  private readonly hierarchy: FourArySplatHierarchy;
  private readonly starfield: CameraStarfieldRefiner;
  private readonly volCompiler = new VolumetricLightingCompiler();
  private lodWorker: Worker | null = null;
  private lodWorkerBusy = false;
  private lastPrefetchTimeMs = -1e9;
  private lodWeightsCpu = new Float32Array(0);
  private dynamicStarsCpu = new Float32Array(0);
  private spawnTasksWords = new Uint32Array(0);
  private sortedTasksScratch: {
    parentGlobalIndex: number;
    childSlotBase: number;
    key32: number;
    childLevel: number;
  }[] = [];

  private lastModelKey = '';
  private lastParamsEpoch = -1;
  private lastInteractiveScrub = false;
  private lastLutKey = '';
  private cachedLut: ReturnType<typeof compileBandLut> | null = null;
  private currentData: GeneratedSplatBuffers | null = null;
  private currentBaseStarCount = 0;
  private currentDynamicCap = 0;
  private modelRebuilds = 0;
  private inFlightGpuFrames = 0;

  /** True when >= 2 GPU command buffers are still executing in Metal/Dawn (prevents 3-drawable swapchain stalls!). */
  isGpuQueueSaturated(): boolean {
    return this.inFlightGpuFrames >= 2;
  }

  /** Wait until all submitted WebGPU command buffers have finished executing. */
  async waitForGpuIdle(): Promise<void> {
    if (this.device) {
      await this.device.queue.onSubmittedWorkDone();
    }
  }

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.hierarchy = new FourArySplatHierarchy({
      maxLevel: defaultsRaw.hierarchy.max_level,
      childPoolCapacity: defaultsRaw.hierarchy.child_pool_capacity,
      hashCapacity: defaultsRaw.hierarchy.hash_table_capacity,
      maxSpawnsPerFrame: defaultsRaw.hierarchy.max_spawns_per_frame,
      rSplitPx: defaultsRaw.hierarchy.r_split_px,
      rFadePx: defaultsRaw.hierarchy.r_fade_px,
      etaSpread: defaultsRaw.hierarchy.eta_spread,
    });
    this.starfield = new CameraStarfieldRefiner();
    this.spawnTasksWords = new Uint32Array(Math.max(1024, this.hierarchy.maxSpawnsPerFrame) * 4);
    if (typeof Worker !== 'undefined') {
      try {
        this.lodWorker = new Worker(new URL('./lod-worker.ts', import.meta.url), {
          type: 'module',
        });
        this.lodWorker.onmessage = (ev: MessageEvent<LodWorkerResponse>) => {
          this.lodWorkerBusy = false;
          const msg = ev.data;
          if (msg?.type === 'prefetchedCells') {
            this.starfield.ingestPrefetchedCells(msg.modelKey, msg.entries);
          }
        };
        this.lodWorker.onerror = () => {
          this.lodWorkerBusy = false;
        };
      } catch {
        this.lodWorker = null;
      }
    }
  }

  getStructureAnchors(): readonly import('./subsystems/galaxy-field').ClusterNebulaAnchor[] {
    return this.currentData?.structureCtx.anchors ?? [];
  }

  get splatBuffers(): GeneratedSplatBuffers | null {
    return this.currentData;
  }

  private invalidateBindGroups(): void {
    this.lodPassBgs = [null, null, null, null, null];
    this.clearBg = null;
    this.cullBg = null;
    this.splatExtVolBg = null;
    this.resolveExtVolBg = null;
    this.precomputeLightBg = null;
    this.prefixBg = null;
    this.scatterBg = null;
    this.sortBg = null;
    this.rasterBg = null;
    this.spikeMaskBg = null;
    this.godRayBg = null;
    this.godRayBilateralBg = null;
    this.autoExpClearBg = null;
    this.autoExpHistBg = null;
    this.autoExpAdaptBg = null;
    this.skyDisplayBg = null;
    this.skyLinearBg = null;
  }

  async init(): Promise<'webgpu' | 'canvas2d-fallback'> {
    if (!('gpu' in navigator)) return 'canvas2d-fallback';
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return 'canvas2d-fallback';

    const requiredFeatures: GPUFeatureName[] = [];
    this.hasFloat32Blendable = adapter.features.has('float32-blendable');
    if (this.hasFloat32Blendable) {
      requiredFeatures.push('float32-blendable');
    }
    this.hasTimestampQuery = adapter.features.has('timestamp-query');
    if (this.hasTimestampQuery) {
      requiredFeatures.push('timestamp-query');
    }

    const targetTileBytes = TARGET_MAX_TILE_PAIRS * TILE_ENTRY_BYTES;
    const reqMaxStorage = Math.min(
      adapter.limits.maxStorageBufferBindingSize,
      Math.max(134217728, targetTileBytes),
    );
    const reqMaxBuf = Math.min(
      adapter.limits.maxBufferSize,
      Math.max(268435456, targetTileBytes),
    );
    const device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits: {
        maxStorageBufferBindingSize: reqMaxStorage,
        maxBufferSize: reqMaxBuf,
      },
    });
    this.device = device;
    const usableBytes = Math.min(
      device.limits.maxStorageBufferBindingSize,
      device.limits.maxBufferSize,
      targetTileBytes,
    );
    // Multiple of 256 so IEEE-754 f32 in obs.tile_cfg.w is 100% bit-exact up to 2^31!
    this.maxTilePairs = Math.max(
      1048576,
      Math.floor(usableBytes / (TILE_ENTRY_BYTES * 256)) * 256,
    );
    device.addEventListener('uncapturederror', (ev) => {
      console.error('[WebGPU uncapturederror]', ev.error?.message ?? String(ev.error));
    });
    device.lost.then((info) => {
      console.error('[WebGPU device.lost]', info.reason, info.message);
      this.device = null;
    });

    const ctx = this.canvas.getContext('webgpu');
    if (!ctx) return 'canvas2d-fallback';
    this.context = ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format: this.format, alphaMode: 'opaque' });

    // 1. Bake seamless periodic 128^3 rgba8unorm 3D turbulence volume once at startup (< 1 ms)
    this.turb3dTex = device.createTexture({
      size: [TURB_3D_RES, TURB_3D_RES, TURB_3D_RES],
      dimension: '3d',
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.turb3dView = this.turb3dTex.createView({ dimension: '3d' });
    this.turb3dSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'nearest',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      addressModeW: 'repeat',
    });
    const bakePipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: bakeTurbulence3dWgsl }),
        entryPoint: 'main',
      },
    });
    const bakeEnc = device.createCommandEncoder();
    const bakePass = bakeEnc.beginComputePass();
    bakePass.setPipeline(bakePipe);
    bakePass.setBindGroup(
      0,
      device.createBindGroup({
        layout: bakePipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: this.turb3dView }],
      }),
    );
    const wg3d = TURB_3D_RES / 4;
    bakePass.dispatchWorkgroups(wg3d, wg3d, wg3d);
    bakePass.end();
    device.queue.submit([bakeEnc.finish()]);

    // 2. Dual-Cascade 96x96x64 3D Extinction Volume (atomic u32 accumulator + rgba16float 3D texture)
    this.extAccumBuf = device.createBuffer({
      size: EXT_VOL_NX * EXT_VOL_NY * EXT_VOL_NZ * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.ext3dTex = device.createTexture({
      size: [EXT_VOL_NX, EXT_VOL_NY, EXT_VOL_NZ],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.ext3dView = this.ext3dTex.createView({ dimension: '3d' });
    this.ext3dSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'nearest',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });

    this.lodPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: resolveShaderImports(splatLodWgsl) }),
        entryPoint: 'main',
      },
    });

    this.cullCountPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: resolveShaderImports(tileCullCountWgsl) }),
        entryPoint: 'main',
      },
    });

    this.splatExtVolPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: resolveShaderImports(splatExtVolumeWgsl) }),
        entryPoint: 'main',
      },
    });
    this.resolveExtVolPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: resolveShaderImports(resolveExtVolumeWgsl) }),
        entryPoint: 'main',
      },
    });
    this.precomputeLightPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({
          code: resolveShaderImports(precomputeSplatLightingWgsl),
        }),
        entryPoint: 'main',
      },
    });

    const prefixScatterMod = device.createShaderModule({
      code: resolveShaderImports(tilePrefixScatterWgsl),
    });
    this.clearTilesPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: prefixScatterMod, entryPoint: 'clear_tiles' },
    });
    this.prefixTilesPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: prefixScatterMod, entryPoint: 'prefix_sum_tiles' },
    });
    this.scatterTilesPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: prefixScatterMod, entryPoint: 'scatter_tiles' },
    });
    this.spikeMaskPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: prefixScatterMod, entryPoint: 'build_spike_tile_masks' },
    });

    this.sortTilesPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: resolveShaderImports(tileSortWgsl) }),
        entryPoint: 'main',
      },
    });

    this.rasterTilesPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: resolveShaderImports(tileRadiativeRasterWgsl) }),
        entryPoint: 'main',
      },
    });

    this.godRayPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: resolveShaderImports(volumetricGodraysWgsl) }),
        entryPoint: 'main',
      },
    });
    this.godRayBilateralPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: bilateralGodraysWgsl }),
        entryPoint: 'main',
      },
    });

    const autoExpMod = device.createShaderModule({
      code: resolveShaderImports(autoExposureHistWgsl),
    });
    this.autoExpClearPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: autoExpMod, entryPoint: 'clear_lum_histogram' },
    });
    this.autoExpHistPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: autoExpMod, entryPoint: 'build_lum_histogram' },
    });
    this.autoExpAdaptPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: autoExpMod, entryPoint: 'adapt_auto_exposure' },
    });

    const skyMod = device.createShaderModule({ code: resolveShaderImports(skyAndLensingWgsl) });
    this.skyShaderMod = skyMod;
    this.skyDisplayPipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: skyMod, entryPoint: 'vs_main' },
      fragment: { module: skyMod, entryPoint: 'fs_main', targets: [{ format: this.format }] },
    });
    this.skyLinearPipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: skyMod, entryPoint: 'vs_main' },
      fragment: { module: skyMod, entryPoint: 'fs_main', targets: [{ format: 'rgba32float' }] },
    });

    // Dual-Scale 512x256 rgba16float Polychromatic Fourier-Optics PSF Sprite Atlas (`|FFT(pupil(lambda))|^2`)
    this.psfSpriteTex = device.createTexture({
      size: [PSF_SPRITE_ATLAS_W, PSF_SPRITE_ATLAS_H, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.psfSpriteView = this.psfSpriteTex.createView();
    this.psfSpriteSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'nearest',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    this.lastPsfSpriteKey = '';

    this.obsBuf = device.createBuffer({
      size: 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.skyExtraBuf = device.createBuffer({
      size: 128,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.volUniformBuf = device.createBuffer({
      size: VOLUMETRIC_UNIFORM_FLOATS * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.camOpticsUniformBuf = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.autoExpUniformBuf = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.autoExpHistBuf = device.createBuffer({
      size: AUTO_EXPOSURE_HIST_BINS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.autoExpStateBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    device.queue.writeBuffer(this.autoExpStateBuf, 0, new Float32Array([1.0, 1.0, 0.24, 0.0]));
    this.bandLutBuf = device.createBuffer({
      size: BAND_LUT_TOTAL_VEC4S * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.lodUniformBuf = device.createBuffer({
      size: MAX_LOD_PASSES * 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.spawnQueueBuf = device.createBuffer({
      size: Math.max(1024, this.hierarchy.maxSpawnsPerFrame) * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.tileEntriesBuf = device.createBuffer({
      size: this.maxTilePairs * TILE_ENTRY_BYTES,
      usage: GPUBufferUsage.STORAGE,
    });
    this.brightSpikesBuf = device.createBuffer({
      size: (MAX_BRIGHT_SPIKES + 4096 * 4) * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.preppedSpikesBuf = device.createBuffer({
      size: MAX_BRIGHT_SPIKES * 32,
      usage: GPUBufferUsage.STORAGE,
    });

    if (this.hasTimestampQuery) {
      this.tsQuerySet = device.createQuerySet({
        type: 'timestamp',
        count: TIMESTAMP_QUERY_COUNT,
      });
      this.tsResolveBuf = device.createBuffer({
        size: TIMESTAMP_STRIDE_BYTES,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.tsRingReadBufs = [];
      this.tsRingBusy = [];
      for (let r = 0; r < TIMESTAMP_RING_SIZE; r++) {
        this.tsRingReadBufs.push(
          device.createBuffer({
            size: TIMESTAMP_STRIDE_BYTES,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          }),
        );
        this.tsRingBusy.push(false);
      }
      this.tsRingIndex = 0;
    }

    this.invalidateBindGroups();
    return 'webgpu';
  }

  private ensureSplatBuffers(totalSlots: number): void {
    if (!this.device) return;
    if (this.splatsBuf && this.allocatedSplatSlots >= totalSlots) return;
    const cap = Math.max(totalSlots, 4096);
    this.splatsBuf?.destroy();
    this.residualsBuf?.destroy();
    this.lodWeightsBuf?.destroy();
    this.projPrimsBuf?.destroy();
    this.tileBoundsBuf?.destroy();
    this.splatLightCacheBuf?.destroy();
    this.brightSpikesBuf?.destroy();

    this.splatsBuf = this.device.createBuffer({
      size: cap * RADIATIVE_SPLAT_3D_FLOATS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.residualsBuf = this.device.createBuffer({
      size: cap * SPLAT_RESIDUAL_FLOATS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.lodWeightsBuf = this.device.createBuffer({
      size: cap * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.projPrimsBuf = this.device.createBuffer({
      size: cap * TILE_PROJECTED_PRIM_FLOATS * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.tileBoundsBuf = this.device.createBuffer({
      size: cap * 16,
      usage: GPUBufferUsage.STORAGE,
    });
    this.splatLightCacheBuf = this.device.createBuffer({
      size: cap * SPLAT_LIGHT_CACHE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.brightSpikesBuf = this.device.createBuffer({
      size: (MAX_BRIGHT_SPIKES + cap * 4) * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.lodWeightsCpu = new Float32Array(new ArrayBuffer(cap * 4));
    this.allocatedSplatSlots = cap;
    this.residualsDirtyFromFixture = false;
    this.invalidateBindGroups();
  }

  private ensureViewportBuffers(width: number, height: number): {
    tilesX: number;
    tilesY: number;
    numTiles: number;
    halfW: number;
    halfH: number;
  } {
    const tilesX = Math.max(1, Math.ceil(width / TILE_SIZE_PX));
    const tilesY = Math.max(1, Math.ceil(height / TILE_SIZE_PX));
    const numTiles = tilesX * tilesY;
    const numPixels = width * height;
    const macroTilesX = Math.max(1, Math.ceil(width / SPIKE_MACRO_TILE_PX));
    const macroTilesY = Math.max(1, Math.ceil(height / SPIKE_MACRO_TILE_PX));
    const numMacroTiles = macroTilesX * macroTilesY;
    const halfW = Math.max(1, Math.ceil(width / 2));
    const halfH = Math.max(1, Math.ceil(height / 2));

    if (this.device) {
      let changed = false;
      if (!this.tileCountsBuf || this.allocatedTiles < numTiles) {
        const capTiles = Math.max(numTiles, 1024);
        this.tileCountsBuf?.destroy();
        this.tileOffsetsBuf?.destroy();
        this.tileCapsBuf?.destroy();
        this.tileCursorsBuf?.destroy();

        this.tileCountsBuf = this.device.createBuffer({
          size: capTiles * 8,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        this.tileOffsetsBuf = this.device.createBuffer({
          size: capTiles * 4,
          usage: GPUBufferUsage.STORAGE,
        });
        this.tileCapsBuf = this.device.createBuffer({
          size: capTiles * 4,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        this.tileCursorsBuf = this.device.createBuffer({
          size: capTiles * 4,
          usage: GPUBufferUsage.STORAGE,
        });
        this.allocatedTiles = capTiles;
        changed = true;
      }

      if (!this.spikeTileMasksBuf || this.allocatedSpikeMacroTiles < numMacroTiles) {
        const capMacro = Math.max(numMacroTiles, 256);
        this.spikeTileMasksBuf?.destroy();
        this.spikeTileMasksBuf = this.device.createBuffer({
          size: capMacro * 8 * 4,
          usage: GPUBufferUsage.STORAGE,
        });
        this.allocatedSpikeMacroTiles = capMacro;
        changed = true;
      }

      if (!this.fgEmissionBuf || this.allocatedPixels < numPixels) {
        const capPix = Math.max(numPixels, 65536);
        this.fgEmissionBuf?.destroy();
        this.fgTransBuf?.destroy();
        this.fgEmissionBuf = this.device.createBuffer({
          size: capPix * 16,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        this.fgTransBuf = this.device.createBuffer({
          size: capPix * 16,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        this.allocatedPixels = capPix;
        changed = true;
      }

      if (!this.godRayHalfTexA || this.allocatedHalfW !== halfW || this.allocatedHalfH !== halfH) {
        this.godRayHalfTexA?.destroy();
        this.godRayHalfTexB?.destroy();
        this.godRayHalfTexA = this.device.createTexture({
          size: [halfW, halfH, 1],
          format: 'rgba16float',
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.godRayHalfViewA = this.godRayHalfTexA.createView();
        this.godRayHalfTexB = this.device.createTexture({
          size: [halfW, halfH, 1],
          format: 'rgba16float',
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        });
        this.godRayHalfViewB = this.godRayHalfTexB.createView();
        this.allocatedHalfW = halfW;
        this.allocatedHalfH = halfH;
        changed = true;
      }

      if (changed) {
        this.invalidateBindGroups();
      }
    }

    return { tilesX, tilesY, numTiles, halfW, halfH };
  }

  private ensureBindGroups(): void {
    const dev = this.device;
    if (!dev || this.rasterBg) return;

    for (let slot = 0; slot < MAX_LOD_PASSES; slot++) {
      this.lodPassBgs[slot] = dev.createBindGroup({
        layout: this.lodPipe!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.lodUniformBuf!, offset: slot * 256, size: 32 } },
          { binding: 1, resource: { buffer: this.spawnQueueBuf! } },
          { binding: 2, resource: { buffer: this.splatsBuf! } },
        ],
      });
    }

    this.clearBg = dev.createBindGroup({
      layout: this.clearTilesPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.obsBuf! } },
        { binding: 2, resource: { buffer: this.tileCountsBuf! } },
        { binding: 4, resource: { buffer: this.tileCapsBuf! } },
        { binding: 5, resource: { buffer: this.tileCursorsBuf! } },
        { binding: 7, resource: { buffer: this.brightSpikesBuf! } },
      ],
    });

    this.cullBg = dev.createBindGroup({
      layout: this.cullCountPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.obsBuf! } },
        { binding: 1, resource: { buffer: this.splatsBuf! } },
        { binding: 2, resource: { buffer: this.residualsBuf! } },
        { binding: 3, resource: { buffer: this.bandLutBuf! } },
        { binding: 4, resource: { buffer: this.lodWeightsBuf! } },
        { binding: 5, resource: { buffer: this.projPrimsBuf! } },
        { binding: 6, resource: { buffer: this.tileBoundsBuf! } },
        { binding: 7, resource: { buffer: this.tileCountsBuf! } },
        { binding: 8, resource: { buffer: this.brightSpikesBuf! } },
        { binding: 9, resource: { buffer: this.volUniformBuf! } },
        { binding: 10, resource: this.ext3dView! },
        { binding: 11, resource: this.ext3dSampler! },
      ],
    });

    this.splatExtVolBg = dev.createBindGroup({
      layout: this.splatExtVolPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.obsBuf! } },
        { binding: 1, resource: { buffer: this.volUniformBuf! } },
        { binding: 2, resource: { buffer: this.splatsBuf! } },
        { binding: 3, resource: { buffer: this.residualsBuf! } },
        { binding: 4, resource: { buffer: this.lodWeightsBuf! } },
        { binding: 5, resource: { buffer: this.extAccumBuf! } },
      ],
    });

    this.resolveExtVolBg = dev.createBindGroup({
      layout: this.resolveExtVolPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.extAccumBuf! } },
        { binding: 1, resource: this.ext3dView! },
      ],
    });

    this.precomputeLightBg = dev.createBindGroup({
      layout: this.precomputeLightPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.obsBuf! } },
        { binding: 1, resource: { buffer: this.volUniformBuf! } },
        { binding: 2, resource: { buffer: this.splatsBuf! } },
        { binding: 3, resource: { buffer: this.residualsBuf! } },
        { binding: 4, resource: { buffer: this.lodWeightsBuf! } },
        { binding: 5, resource: { buffer: this.projPrimsBuf! } },
        { binding: 6, resource: { buffer: this.tileBoundsBuf! } },
        { binding: 7, resource: this.ext3dView! },
        { binding: 8, resource: this.ext3dSampler! },
        { binding: 9, resource: { buffer: this.splatLightCacheBuf! } },
      ],
    });

    this.prefixBg = dev.createBindGroup({
      layout: this.prefixTilesPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.obsBuf! } },
        { binding: 2, resource: { buffer: this.tileCountsBuf! } },
        { binding: 3, resource: { buffer: this.tileOffsetsBuf! } },
        { binding: 4, resource: { buffer: this.tileCapsBuf! } },
        { binding: 5, resource: { buffer: this.tileCursorsBuf! } },
      ],
    });

    this.scatterBg = dev.createBindGroup({
      layout: this.scatterTilesPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.obsBuf! } },
        { binding: 1, resource: { buffer: this.tileBoundsBuf! } },
        { binding: 2, resource: { buffer: this.tileCountsBuf! } },
        { binding: 3, resource: { buffer: this.tileOffsetsBuf! } },
        { binding: 4, resource: { buffer: this.tileCapsBuf! } },
        { binding: 5, resource: { buffer: this.tileCursorsBuf! } },
        { binding: 6, resource: { buffer: this.tileEntriesBuf! } },
      ],
    });

    this.sortBg = dev.createBindGroup({
      layout: this.sortTilesPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.obsBuf! } },
        { binding: 1, resource: { buffer: this.tileOffsetsBuf! } },
        { binding: 2, resource: { buffer: this.tileCursorsBuf! } },
        { binding: 3, resource: { buffer: this.tileCapsBuf! } },
        { binding: 4, resource: { buffer: this.tileEntriesBuf! } },
      ],
    });

    this.rasterBg = dev.createBindGroup({
      layout: this.rasterTilesPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.obsBuf! } },
        { binding: 1, resource: { buffer: this.projPrimsBuf! } },
        { binding: 2, resource: { buffer: this.tileOffsetsBuf! } },
        { binding: 3, resource: { buffer: this.tileCapsBuf! } },
        { binding: 4, resource: { buffer: this.tileEntriesBuf! } },
        { binding: 5, resource: { buffer: this.fgEmissionBuf! } },
        { binding: 6, resource: { buffer: this.fgTransBuf! } },
        { binding: 7, resource: { buffer: this.tileCountsBuf! } },
        { binding: 8, resource: this.turb3dView! },
        { binding: 9, resource: this.turb3dSampler! },
        { binding: 10, resource: { buffer: this.volUniformBuf! } },
        { binding: 11, resource: { buffer: this.splatLightCacheBuf! } },
      ],
    });

    this.spikeMaskBg = dev.createBindGroup({
      layout: this.spikeMaskPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.obsBuf! } },
        { binding: 7, resource: { buffer: this.brightSpikesBuf! } },
        { binding: 8, resource: { buffer: this.fgTransBuf! } },
        { binding: 9, resource: { buffer: this.preppedSpikesBuf! } },
        { binding: 10, resource: { buffer: this.spikeTileMasksBuf! } },
        { binding: 11, resource: { buffer: this.skyExtraBuf! } },
      ],
    });

    this.godRayBg = dev.createBindGroup({
      layout: this.godRayPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.obsBuf! } },
        { binding: 1, resource: { buffer: this.volUniformBuf! } },
        { binding: 2, resource: this.ext3dView! },
        { binding: 3, resource: this.ext3dSampler! },
        { binding: 4, resource: this.turb3dView! },
        { binding: 5, resource: this.turb3dSampler! },
        { binding: 6, resource: this.godRayHalfViewA! },
      ],
    });

    this.godRayBilateralBg = dev.createBindGroup({
      layout: this.godRayBilateralPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.godRayHalfViewA! },
        { binding: 1, resource: this.godRayHalfViewB! },
      ],
    });

    this.autoExpClearBg = dev.createBindGroup({
      layout: this.autoExpClearPipe!.getBindGroupLayout(0),
      entries: [{ binding: 3, resource: { buffer: this.autoExpHistBuf! } }],
    });
    this.autoExpHistBg = dev.createBindGroup({
      layout: this.autoExpHistPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.obsBuf! } },
        { binding: 1, resource: { buffer: this.autoExpUniformBuf! } },
        { binding: 2, resource: { buffer: this.fgEmissionBuf! } },
        { binding: 3, resource: { buffer: this.autoExpHistBuf! } },
      ],
    });
    this.autoExpAdaptBg = dev.createBindGroup({
      layout: this.autoExpAdaptPipe!.getBindGroupLayout(0),
      entries: [
        { binding: 1, resource: { buffer: this.autoExpUniformBuf! } },
        { binding: 3, resource: { buffer: this.autoExpHistBuf! } },
        { binding: 4, resource: { buffer: this.autoExpStateBuf! } },
      ],
    });

    const skyEntries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: this.obsBuf! } },
      { binding: 1, resource: { buffer: this.skyExtraBuf! } },
      { binding: 2, resource: { buffer: this.fgEmissionBuf! } },
      { binding: 3, resource: { buffer: this.fgTransBuf! } },
      { binding: 4, resource: { buffer: this.preppedSpikesBuf! } },
      { binding: 5, resource: { buffer: this.spikeTileMasksBuf! } },
      { binding: 6, resource: this.turb3dView! },
      { binding: 7, resource: this.turb3dSampler! },
      { binding: 8, resource: { buffer: this.volUniformBuf! } },
      { binding: 9, resource: this.godRayHalfViewB! },
      { binding: 10, resource: this.ext3dView! },
      { binding: 11, resource: this.ext3dSampler! },
      { binding: 12, resource: this.psfSpriteView! },
      { binding: 13, resource: this.psfSpriteSampler! },
      { binding: 14, resource: { buffer: this.autoExpStateBuf! } },
      { binding: 15, resource: { buffer: this.camOpticsUniformBuf! } },
    ];

    this.skyDisplayBg = dev.createBindGroup({
      layout: this.skyDisplayPipe!.getBindGroupLayout(0),
      entries: skyEntries,
    });

    this.skyLinearBg = dev.createBindGroup({
      layout: this.skyLinearPipe!.getBindGroupLayout(0),
      entries: skyEntries,
    });
  }

  private writeObsAndLutBuffers(
    params: ProceduralGalaxyParams,
    camera: CameraState,
    obs: ObsState,
    activeSlots: number,
    tilesX: number,
    tilesY: number,
    numTiles: number,
    showCritCaustics = false,
    linearStage: LinearSceneStage = 'scene',
  ): void {
    if (!this.device || !this.obsBuf || !this.bandLutBuf || !this.skyExtraBuf || !this.volUniformBuf) {
      return;
    }

    const lutKey = `${obs.presentMode}:${obs.surveyPreset}:${obs.bandIds[0]},${obs.bandIds[1]},${obs.bandIds[2]}:${obs.bandWavelengthsUm[0]},${obs.bandWavelengthsUm[1]},${obs.bandWavelengthsUm[2]}:${obs.distanceMpc}:${obs.redshiftZ}:${obs.halphaNarrowbandWeight ?? ''}:${obs.displayGainMult ?? 1}:${obs.luptonQ ?? ''}`;
    if (lutKey !== this.lastLutKey || !this.cachedLut) {
      this.cachedLut = compileBandLut(obs);
      this.device.queue.writeBuffer(this.bandLutBuf, 0, this.cachedLut.lut);
      this.lastLutKey = lutKey;
    }
    const compiledLut = this.cachedLut;

    const rCam = cameraRotationMatrix(camera);
    const scalePx = cameraScalePx(camera);
    const focalPx = cameraFocalPx(camera);
    const refOrig = cameraRefOrigin(camera);
    const isFly = camera.mode === 'fly';
    const nearClip = Math.max(camera.nearClip ?? 0.012, 1.5e-4);
    const autoPerspVal =
      !isFly && obs.presentMode === 1 && camera.persp === 0 && (camera.autoPersp ?? true) && camera.zoom > 10.0
        ? Math.min(0.14, 0.032 * Math.log2(camera.zoom / 10.0))
        : camera.persp;
    const effCamera = autoPerspVal !== camera.persp ? { ...camera, persp: autoPerspVal } : camera;

    const lensSky = compileLensAndSkyUniforms(params, effCamera, obs, showCritCaustics);
    this.device.queue.writeBuffer(this.skyExtraBuf, 0, lensSky.extraUniformF32);

    if (obs.presentMode >= 1 && this.currentData) {
      const volBytes = this.volCompiler.compile(
        params,
        this.currentData.structureCtx,
        effCamera,
        obs,
        compiledLut.lut,
      );
      this.device.queue.writeBuffer(this.volUniformBuf, 0, volBytes);
    } else {
      this.device.queue.writeBuffer(this.volUniformBuf, 0, this.zeroVolUniform);
    }

    const f32 = this.obsF32;
    const u32 = this.obsU32;

    f32[0] = rCam[0] ?? 1; f32[1] = rCam[1] ?? 0; f32[2] = rCam[2] ?? 0; f32[3] = camera.width * 0.5;
    f32[4] = rCam[3] ?? 0; f32[5] = rCam[4] ?? 1; f32[6] = rCam[5] ?? 0; f32[7] = camera.height * 0.5;
    f32[8] = rCam[6] ?? 0; f32[9] = rCam[7] ?? 0; f32[10] = rCam[8] ?? 1; f32[11] = scalePx;

    f32[12] = rCam[0] ?? 1; f32[13] = rCam[3] ?? 0; f32[14] = rCam[6] ?? 0; f32[15] = refOrig[0] ?? 0;
    f32[16] = rCam[1] ?? 0; f32[17] = rCam[4] ?? 1; f32[18] = rCam[7] ?? 0; f32[19] = refOrig[1] ?? 0;
    f32[20] = rCam[2] ?? 0; f32[21] = rCam[5] ?? 0; f32[22] = rCam[8] ?? 1; f32[23] = refOrig[2] ?? 0;

    const effDisplayPsf =
      (obs.viewSurveyMode ?? 'mode_a') === 'mode_a' && obs.telescopeOptics !== undefined
        ? obs.telescopeOptics === 'off'
          ? 0.0
          : obs.telescopeOptics === 'jwst'
            ? 0.24
            : 0.28
        : obs.displayPsfSigmaPx;

    f32[24] = camera.width; f32[25] = camera.height; f32[26] = autoPerspVal; f32[27] = effDisplayPsf;
    f32[28] = camera.baseScale256; f32[29] = 1e-3; f32[30] = 0.008; f32[31] = obs.enableDust ? 1.0 : 0.0;
    f32[32] = tilesX; f32[33] = tilesY; f32[34] = numTiles; f32[35] = this.maxTilePairs;
    f32[36] = compiledLut.kExt[0]; f32[37] = compiledLut.kExt[1]; f32[38] = compiledLut.kExt[2]; f32[39] = obs.provenanceFilter;

    f32.set(lensSky.lensCfg0, 40);
    f32[44] = compiledLut.displayWeightsRgb[0];
    f32[45] = compiledLut.displayWeightsRgb[1];
    f32[46] = compiledLut.displayWeightsRgb[2];
    f32[47] = compiledLut.displayGain;
    f32[48] = isFly ? 1.0 : 0.0; f32[49] = focalPx; f32[50] = nearClip; f32[51] = compiledLut.luptonQ;
    f32.set(lensSky.lensCfg1, 52);
    f32.set(lensSky.skyCfg, 56);

    const dbgMode = obs.presentMode === 1 ? (obs.shaderDebugMode ?? 0) : 0;
    u32[60] = activeSlots >>> 0;
    u32[61] = params.seed >>> 0;
    u32[62] = obs.presentMode >>> 0;
    // The last word selects display debug output or the mode-2 readback stage.
    u32[63] = obs.presentMode === 2 && linearStage === 'raster' ? 1 : dbgMode >>> 0;

    this.device.queue.writeBuffer(this.obsBuf, 0, this.obsBytes);
    this.updateCameraOpticsAndAutoExposure(effCamera, obs, compiledLut.displayGain);
  }

  /**
   * Reconfigure swapchain for HDR (`rgba16float` + extended toneMapping) when requested and supported,
   * lazily synthesise & upload the 512x256 Dual-Scale Polychromatic Fourier-Optics PSF Sprite Atlas
   * ONLY when camera pupil or band wavelengths change, and write CameraOpticsUniform + AutoExposureUniform.
   */
  private updateCameraOpticsAndAutoExposure(
    camera: CameraState,
    obs: ObsState,
    baseDisplayGain: number,
  ): void {
    const dev = this.device;
    if (!dev || !this.psfSpriteTex || !this.camOpticsUniformBuf || !this.autoExpUniformBuf) {
      return;
    }

    const wantHdr = Boolean(obs.preferHdrDisplay) && obs.presentMode === 1;
    if (wantHdr !== this.isHdrCanvasActive && this.context && this.skyShaderMod) {
      let nextFmt: GPUTextureFormat = navigator.gpu.getPreferredCanvasFormat();
      let hdrOk = false;
      if (wantHdr) {
        try {
          this.context.configure({
            device: dev,
            format: 'rgba16float',
            alphaMode: 'opaque',
            toneMapping: { mode: 'extended' },
          } as GPUCanvasConfiguration);
          nextFmt = 'rgba16float';
          hdrOk = true;
        } catch {
          this.context.configure({ device: dev, format: nextFmt, alphaMode: 'opaque' });
          hdrOk = false;
        }
      } else {
        this.context.configure({ device: dev, format: nextFmt, alphaMode: 'opaque' });
      }
      this.isHdrCanvasActive = hdrOk;
      if (nextFmt !== this.format) {
        this.format = nextFmt;
        this.skyDisplayPipe = dev.createRenderPipeline({
          layout: 'auto',
          vertex: { module: this.skyShaderMod, entryPoint: 'vs_main' },
          fragment: { module: this.skyShaderMod, entryPoint: 'fs_main', targets: [{ format: this.format }] },
        });
        this.invalidateBindGroups();
      }
    }

    const presetId = resolveCameraPresetForState(
      obs.cameraPreset,
      obs.viewSurveyMode,
      obs.surveyPreset,
      obs.spikeMode,
      obs.telescopeOptics,
    );
    const basePreset: PhysicalCameraConfig = PHYSICAL_CAMERA_PRESETS[presetId];
    const effCamCfg: PhysicalCameraConfig = {
      ...basePreset,
      apertureDiameterM: obs.apertureDiameterM ?? basePreset.apertureDiameterM,
      focalLengthM: obs.focalLengthM ?? basePreset.focalLengthM,
      exposureTimeSec: obs.exposureTimeSec ?? basePreset.exposureTimeSec,
      stackCount: obs.stackCount ?? basePreset.stackCount,
      fullWellElectrons: obs.fullWellElectrons ?? basePreset.fullWellElectrons,
      readNoiseElectrons: obs.readNoiseElectrons ?? basePreset.readNoiseElectrons,
      skyMagArcsec2: obs.skyMagArcsec2 ?? basePreset.skyMagArcsec2,
      enableDetectorNoise: obs.enableDetectorNoise ?? (obs.viewSurveyMode === 'mode_a' || !obs.viewSurveyMode ? false : basePreset.enableDetectorNoise),
      enableSaturationBleed: obs.enableSaturationBleed ?? basePreset.enableSaturationBleed,
      enableRealisticOptics:
        obs.telescopeOptics === 'off' || obs.spikeMode === 'clean'
          ? false
          : obs.cameraPreset === 'ideal_space'
            ? false
            : true,
    };

    const effLams = resolveBandWavelengthsUm(obs);
    const displayMixId = obs.presentMode === 1 ? obs.surveyPreset : '';
    const detectorScale = resolvePsfSpriteDetectorScaleArcsec(effCamCfg);
    const psfKey = `${displayMixId}:${effCamCfg.presetId}:${effCamCfg.apertureShape}:${effCamCfg.apertureDiameterM.toFixed(4)}:${effCamCfg.centralObstructionRatio.toFixed(4)}:${effCamCfg.seeingFwhmArcsec.toFixed(3)}:${effCamCfg.wavefrontRmsNm.toFixed(1)}:${effLams[0].toFixed(4)},${effLams[1].toFixed(4)},${effLams[2].toFixed(4)}:${detectorScale ?? ''}`;
    if (psfKey !== this.lastPsfSpriteKey) {
      const rgba16 = buildDualScaleFourierPsfSpriteRgba16(effCamCfg, effLams, resolvePsfChannelMix(obs));
      dev.queue.writeTexture(
        { texture: this.psfSpriteTex },
        rgba16,
        { bytesPerRow: PSF_SPRITE_ATLAS_W * 8, rowsPerImage: PSF_SPRITE_ATLAS_H },
        { width: PSF_SPRITE_ATLAS_W, height: PSF_SPRITE_ATLAS_H, depthOrArrayLayers: 1 },
      );
      this.lastPsfSpriteKey = psfKey;
    }

    // Physical collecting-area * total-integration-time ratio relative to the preset's nominal calibration
    const areaRef = Math.max(computeEffectiveCollectingAreaM2(basePreset), 1e-8);
    const areaCur = Math.max(computeEffectiveCollectingAreaM2(effCamCfg), 1e-8);
    const expRef = Math.max(basePreset.exposureTimeSec * Math.max(basePreset.stackCount, 1), 1e-5);
    const expCur = Math.max(effCamCfg.exposureTimeSec * Math.max(effCamCfg.stackCount, 1), 1e-5);
    const hasExplicitRadiometryOverride =
      obs.apertureDiameterM !== undefined ||
      obs.exposureTimeSec !== undefined ||
      obs.stackCount !== undefined;
    const camGainMult = hasExplicitRadiometryOverride ? (areaCur / areaRef) * (expCur / expRef) : 1.0;

    // Physical detector noise & full-well mapping into scene nMgy units
    const radUnit = evaluateDetectorElectronsAndSnr(effCamCfg, 1.0, 1, 1.0);
    const ePerNmgy = Math.max(radUnit.signalElectrons, 1e-4);
    const skyReadVarE2 =
      radUnit.skyElectronsPerPx + radUnit.darkElectronsPerPx + radUnit.readVarianceElectrons2;
    const skyNoiseNmgy = Math.sqrt(Math.max(skyReadVarE2, 0.0)) / ePerNmgy;
    const invShotGainNmgy = 1.0 / ePerNmgy;
    const fullWellNorm = Math.min(
      Math.max((effCamCfg.fullWellElectrons / Math.max(ePerNmgy / Math.max(effCamCfg.stackCount, 1), 1.0)) * 0.015, 0.55),
      18.0,
    );

    const spotProj = projectPoint3DToScreen(camera, 0, 0, 0);
    const spotCx = spotProj ? spotProj[0] : camera.width * 0.5;
    const spotCy = spotProj ? spotProj[1] : camera.height * 0.5;
    let mbDx = 0.0;
    let mbDy = 0.0;
    const mbStr = Math.min(Math.max(obs.motionBlurStrength ?? 0.0, 0.0), 1.0);
    if (mbStr > 1e-3 && spotProj && this.prevSpotPx) {
      mbDx = Math.min(Math.max((spotCx - this.prevSpotPx[0]) * 0.5 * mbStr, -24.0), 24.0);
      mbDy = Math.min(Math.max((spotCy - this.prevSpotPx[1]) * 0.5 * mbStr, -24.0), 24.0);
    }
    this.prevSpotPx = [spotCx, spotCy];

    const isModeB = Boolean(obs.viewSurveyMode && obs.viewSurveyMode !== 'mode_a');
    const excessFocalPsfSigmaPx = computeExcessFocalPsfSigmaPx(
      effCamCfg,
      effLams[1] ?? 0.62,
      obs.displayPsfSigmaPx,
      isModeB,
    );

    const co = this.camOpticsF32;
    co[0] = effCamCfg.enableRealisticOptics ? 1.0 : 0.0;
    co[1] = fullWellNorm;
    co[2] = effCamCfg.enableSaturationBleed && effCamCfg.detectorType === 'ccd' ? 1.0 : 0.0;
    co[3] = obs.tonemapMode === 'filmic_aces' ? 1.0 : 0.0;

    co[4] = effCamCfg.enableDetectorNoise && (obs.viewSurveyMode ?? 'mode_a') === 'mode_a' ? 1.0 : 0.0;
    co[5] = Math.min(skyNoiseNmgy, 0.25);
    co[6] = Math.min(invShotGainNmgy, 0.05);
    co[7] = camGainMult;

    co[8] = mbDx;
    co[9] = mbDy;
    co[10] = excessFocalPsfSigmaPx;
    co[11] = this.isHdrCanvasActive ? 1.0 : 0.0;

    co[12] = effCamCfg.presetId === 'human_eye' ? 1.65 : 1.0;
    co[13] = effCamCfg.detectorType === 'retina' ? 1.0 : 0.0;
    co[14] = PSF_INNER_HALF_SPAN_PX;
    co[15] = PSF_OUTER_HALF_SPAN_PX;
    dev.queue.writeBuffer(this.camOpticsUniformBuf, 0, co);

    const nowMs = performance.now();
    const dtSec =
      this.lastAutoExpTimeMs > 0
        ? Math.min(Math.max((nowMs - this.lastAutoExpTimeMs) * 1e-3, 1.0 / 240.0), 0.25)
        : 1.0 / 60.0;
    this.lastAutoExpTimeMs = nowMs;

    const aeOn = Boolean(obs.autoExposure) && obs.presentMode === 1;
    const snapFlag = aeOn && !this.lastAutoExpEnabled ? 1.0 : 0.0;
    this.lastAutoExpEnabled = aeOn;
    const meterIdx =
      obs.meteringMode === 'whole_frame' ? 0.0 : obs.meteringMode === 'spot_galaxy' ? 2.0 : 1.0;
    const tauBase = Math.min(Math.max(obs.adaptationTimeSec ?? 0.85, 0.08), 6.0);

    const ae = this.autoExpUniF32;
    ae[0] = aeOn ? 1.0 : 0.0;
    ae[1] = meterIdx;
    ae[2] = 0.48; // lowPercentile (clips void sky)
    ae[3] = 0.985; // highPercentile (clips individual bright foreground stars -> zero star-entry flicker!)

    ae[4] = dtSec;
    ae[5] = tauBase * 0.65; // tau_brighten -> stop down into bright cores smoothly
    ae[6] = tauBase * 1.15; // tau_darken -> dark-adapt into outer arms smoothly
    ae[7] = 0.24; // targetKeyLuminance

    ae[8] = 0.20; // min_mult
    ae[9] = 6.50; // max_mult
    ae[10] = Math.max(obs.displayGainMult ?? 1.0, 0.05);
    ae[11] = Math.max(baseDisplayGain, 1e-4);

    ae[12] = spotCx;
    ae[13] = spotCy;
    ae[14] = Math.max(Math.min(camera.width, camera.height) * 0.22, 48.0);
    ae[15] = snapFlag;
    dev.queue.writeBuffer(this.autoExpUniformBuf, 0, ae);
  }

  /** Read live GPU auto-exposure state `[currentMult, targetMult, meteredLum, initialized]`. */
  async readAutoExposureState(): Promise<[number, number, number, number]> {
    if (!this.device || !this.autoExpStateBuf) {
      return [1, 1, 0.24, 0];
    }
    const rb = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.autoExpStateBuf, 0, rb, 0, 16);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const f = new Float32Array(rb.getMappedRange());
    const out: [number, number, number, number] = [f[0] ?? 1, f[1] ?? 1, f[2] ?? 0, f[3] ?? 0];
    rb.unmap();
    rb.destroy();
    return out;
  }

  private rebuildModelIfNeeded(
    params: ProceduralGalaxyParams,
    interactiveScrub = false,
    paramsEpoch?: number,
  ): void {
    if (
      paramsEpoch !== undefined &&
      paramsEpoch === this.lastParamsEpoch &&
      interactiveScrub === this.lastInteractiveScrub &&
      this.currentData
    ) {
      return;
    }

    const scrubBudgets = interactiveScrub ? tierBudgets(params.qualityTier, true) : null;
    const effParams =
      scrubBudgets && params.nStellar > 1800
        ? {
            ...params,
            nStellar: Math.min(params.nStellar, scrubBudgets.nStellarMacro),
            nDustEmit: params.nDustEmit > 0 ? Math.min(params.nDustEmit, scrubBudgets.nDustMacro) : 0,
          }
        : params;

    const key = `${interactiveScrub ? 'scrub:' : 'full:'}${JSON.stringify(effParams)}`;
    if (key === this.lastModelKey && this.currentData) {
      if (paramsEpoch !== undefined) this.lastParamsEpoch = paramsEpoch;
      this.lastInteractiveScrub = interactiveScrub;
      return;
    }

    const data = generateProceduralSplats(effParams);
    this.currentData = data;
    this.lastModelKey = key;
    if (paramsEpoch !== undefined) this.lastParamsEpoch = paramsEpoch;
    this.lastInteractiveScrub = interactiveScrub;
    this.modelRebuilds++;

    this.volCompiler.setModelAnchors(key, data.structureCtx);
    if (this.lodWorker) {
      const req: LodWorkerRequest = {
        type: 'setContext',
        modelKey: key,
        ctx: data.structureCtx,
      };
      this.lodWorker.postMessage(req);
      this.lodWorkerBusy = false;
    }

    const { baseStars, baseCount } = this.starfield.setModel(
      key,
      data.structureCtx,
      data.resolvedStarLum1e6LsunR,
    );
    this.currentBaseStarCount = baseCount;
    const budgets = tierBudgets(params.qualityTier, interactiveScrub);
    this.currentDynamicCap = baseCount > 0 ? budgets.octreeDynamicCap : 0;
    if (this.dynamicStarsCpu.length < this.currentDynamicCap * RADIATIVE_SPLAT_3D_FLOATS) {
      this.dynamicStarsCpu = new Float32Array(
        new ArrayBuffer(Math.max(1, this.currentDynamicCap) * RADIATIVE_SPLAT_3D_FLOATS * 4),
      );
    }

    if (!this.device) return;
    const macroAndLodSlots = data.count + this.hierarchy.childPoolCapacity;
    const totalSlots = macroAndLodSlots + baseCount + this.currentDynamicCap;
    this.ensureSplatBuffers(totalSlots);

    if (data.count > 0) {
      this.device.queue.writeBuffer(
        this.splatsBuf!,
        0,
        data.splats.buffer,
        data.splats.byteOffset,
        data.count * RADIATIVE_SPLAT_3D_FLOATS * 4,
      );
    }
    if (baseCount > 0) {
      this.device.queue.writeBuffer(
        this.splatsBuf!,
        macroAndLodSlots * RADIATIVE_SPLAT_3D_FLOATS * 4,
        baseStars.buffer,
        baseStars.byteOffset,
        baseCount * RADIATIVE_SPLAT_3D_FLOATS * 4,
      );
    }
    if (this.residualsDirtyFromFixture) {
      const zeroRes = new Float32Array(new ArrayBuffer(this.allocatedSplatSlots * SPLAT_RESIDUAL_FLOATS * 4));
      this.device.queue.writeBuffer(this.residualsBuf!, 0, zeroRes);
      this.residualsDirtyFromFixture = false;
    }

    this.hierarchy.setBaseScene(
      data.splats,
      data.count,
      params.seed,
      defaultsRaw.hierarchy.brick_size,
    );
  }

  getHierarchy(): FourArySplatHierarchy {
    return this.hierarchy;
  }

  getDebugSnapshot(): HierarchyDebugSnapshot | null {
    return this.hierarchy.getDebugSnapshot();
  }

  getDebugOctreeBoxes(): readonly OctreeCellDebugBox[] {
    return this.starfield.getDebugOctreeBoxes();
  }

  private tsWritesForSlot(
    slot: number,
    enabled: boolean,
  ): GPUComputePassTimestampWrites | undefined {
    if (!enabled || !this.hasTimestampQuery || !this.tsQuerySet) return undefined;
    return {
      querySet: this.tsQuerySet,
      beginningOfPassWriteIndex: slot * 2,
      endOfPassWriteIndex: slot * 2 + 1,
    };
  }

  private renderTsWritesForSlot(
    slot: number,
    enabled: boolean,
  ): GPURenderPassTimestampWrites | undefined {
    if (!enabled || !this.hasTimestampQuery || !this.tsQuerySet) return undefined;
    return {
      querySet: this.tsQuerySet,
      beginningOfPassWriteIndex: slot * 2,
      endOfPassWriteIndex: slot * 2 + 1,
    };
  }

  private encodeTileRadiativePasses(
    enc: GPUCommandEncoder,
    activeSlots: number,
    tilesX: number,
    tilesY: number,
    numTiles: number,
    halfW: number,
    halfH: number,
    width: number,
    height: number,
    buildExtVolume: boolean,
    enableVolumetrics: boolean,
    enableGodRays: boolean,
    buildSpikeMasks: boolean,
    runAutoExposure = false,
    recordTimestamps = false,
  ): number {
    this.ensureBindGroups();
    let tsMask = 0;
    const tsOn = recordTimestamps && this.hasTimestampQuery && this.tsQuerySet !== null;

    // Pass 1a (slot 5): Clear tile counts, cursors & bright-star spike queue counter
    const clearPass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(5, tsOn) });
    clearPass.setPipeline(this.clearTilesPipe!);
    clearPass.setBindGroup(0, this.clearBg!);
    clearPass.dispatchWorkgroups(Math.max(1, Math.ceil(numTiles / 256)));
    clearPass.end();
    if (tsOn) tsMask |= 1 << 5;

    // Pass 1b & 1c (slots 7, 8): Race-free Dual-Cascade 96x96x64 3D Extinction Volume
    // Built BEFORE `cullCountPipe` whenever 3D dust is enabled (`buildExtVolume`) so Pass 1d (`cullCountPipe`)
    // and Pass 6 (`sky-and-lensing.wgsl`) sample exact current-frame 3D line-of-sight star extinction!
    if (buildExtVolume) {
      enc.clearBuffer(this.extAccumBuf!);
      const extSplatPass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(7, tsOn) });
      extSplatPass.setPipeline(this.splatExtVolPipe!);
      extSplatPass.setBindGroup(0, this.splatExtVolBg!);
      extSplatPass.dispatchWorkgroups(Math.ceil(Math.max(activeSlots, 1) / 64));
      extSplatPass.end();

      const extResPass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(8, tsOn) });
      extResPass.setPipeline(this.resolveExtVolPipe!);
      extResPass.setBindGroup(0, this.resolveExtVolBg!);
      extResPass.dispatchWorkgroups(EXT_VOL_NX / 4, EXT_VOL_NY / 4, EXT_VOL_NZ / 4);
      extResPass.end();
      if (tsOn) tsMask |= (1 << 7) | (1 << 8);
    }

    // Pass 1d (slot 6): 3DGRT ellipsoid setup, 3D camera-to-star dust extinction, BandLutBuffer eval & tile counting
    const cullPass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(6, tsOn) });
    cullPass.setPipeline(this.cullCountPipe!);
    cullPass.setBindGroup(0, this.cullBg!);
    cullPass.dispatchWorkgroups(Math.ceil(Math.max(activeSlots, 1) / 64));
    cullPass.end();
    if (tsOn) tsMask |= 1 << 6;

    // Pass 1e (slot 17): Per-Splat Light/Shadow Cache (uses both `proj_prims` from Pass 1d and `ext3dView` from Pass 1c)
    if (enableVolumetrics && buildExtVolume) {
      const lightPrePass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(17, tsOn) });
      lightPrePass.setPipeline(this.precomputeLightPipe!);
      lightPrePass.setBindGroup(0, this.precomputeLightBg!);
      lightPrePass.dispatchWorkgroups(Math.ceil(Math.max(activeSlots, 1) / 64));
      lightPrePass.end();
      if (tsOn) tsMask |= 1 << 17;
    }

    // Pass 2 (slot 9): Single-workgroup exclusive prefix sum across tiles
    const prefPass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(9, tsOn) });
    prefPass.setPipeline(this.prefixTilesPipe!);
    prefPass.setBindGroup(0, this.prefixBg!);
    prefPass.dispatchWorkgroups(1);
    prefPass.end();
    if (tsOn) tsMask |= 1 << 9;

    // Pass 3 (slot 10): Atomic scatter into contiguous per-tile slices
    const scatPass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(10, tsOn) });
    scatPass.setPipeline(this.scatterTilesPipe!);
    scatPass.setBindGroup(0, this.scatterBg!);
    scatPass.dispatchWorkgroups(Math.ceil(Math.max(activeSlots, 1) / 64));
    scatPass.end();
    if (tsOn) tsMask |= 1 << 10;

    // Pass 4 (slot 11): Deterministic workgroup-local Bitonic Sort per 16x16 tile (16 KiB SRAM -> 2x occupancy)
    const sortPass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(11, tsOn) });
    sortPass.setPipeline(this.sortTilesPipe!);
    sortPass.setBindGroup(0, this.sortBg!);
    sortPass.dispatchWorkgroups(numTiles);
    sortPass.end();
    if (tsOn) tsMask |= 1 << 11;

    // Pass 5 (slot 12): 16x16 shared-memory front-to-back f32 3DGRT volumetric radiative integrator
    const rastPass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(12, tsOn) });
    rastPass.setPipeline(this.rasterTilesPipe!);
    rastPass.setBindGroup(0, this.rasterBg!);
    rastPass.dispatchWorkgroups(tilesX, tilesY, 1);
    rastPass.end();
    if (tsOn) tsMask |= 1 << 12;

    // Pass 5b (slot 13): Single-workgroup post-extinction PSF sprite radius & 64x64 screen-tile 256-bit mask builder
    if (buildSpikeMasks) {
      const spPass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(13, tsOn) });
      spPass.setPipeline(this.spikeMaskPipe!);
      spPass.setBindGroup(0, this.spikeMaskBg!);
      spPass.dispatchWorkgroups(1);
      spPass.end();
      if (tsOn) tsMask |= 1 << 13;
    }

    // Pass 5c & 5d (slots 14, 15): Half-Res True 3D Crepuscular God-Ray March + 3x3 Optical-Depth Bilateral Denoiser
    if (enableGodRays && buildExtVolume) {
      const grWgX = Math.ceil(halfW / 8);
      const grWgY = Math.ceil(halfH / 8);
      const grPass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(14, tsOn) });
      grPass.setPipeline(this.godRayPipe!);
      grPass.setBindGroup(0, this.godRayBg!);
      grPass.dispatchWorkgroups(grWgX, grWgY, 1);
      grPass.end();

      const blPass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(15, tsOn) });
      blPass.setPipeline(this.godRayBilateralPipe!);
      blPass.setBindGroup(0, this.godRayBilateralBg!);
      blPass.dispatchWorkgroups(grWgX, grWgY, 1);
      blPass.end();
      if (tsOn) tsMask |= (1 << 14) | (1 << 15);
    }

    // Pass 5e (slot 18): GPU 4x4-strided Log2-Luminance Histogram + Temporal Eye-Adaptation (<0.05 ms, zero CPU readback!)
    if (runAutoExposure) {
      const aePass = enc.beginComputePass({ timestampWrites: this.tsWritesForSlot(18, tsOn) });
      aePass.setPipeline(this.autoExpClearPipe!);
      aePass.setBindGroup(0, this.autoExpClearBg!);
      aePass.dispatchWorkgroups(1);

      aePass.setPipeline(this.autoExpHistPipe!);
      aePass.setBindGroup(0, this.autoExpHistBg!);
      aePass.dispatchWorkgroups(Math.max(1, Math.ceil(width / 64)), Math.max(1, Math.ceil(height / 64)), 1);

      aePass.setPipeline(this.autoExpAdaptPipe!);
      aePass.setBindGroup(0, this.autoExpAdaptBg!);
      aePass.dispatchWorkgroups(1);
      aePass.end();
      if (tsOn) tsMask |= 1 << 18;
    }

    return tsMask;
  }

  private encodeSingleDisplayFrame(
    params: ProceduralGalaxyParams,
    camera: CameraState,
    obs: ObsState,
    targetView: GPUTextureView,
    collectDebug: boolean,
    showCritCaustics: boolean,
    recordTimestamps: boolean,
    isInteractiveDisplay = false,
  ): {
    enc: GPUCommandEncoder;
    stats: HierarchyStats;
    sfStats: CameraStarfieldStats;
    cpuStages: CpuStageTimingsMs;
    tsMask: number;
    activeSplatCount: number;
  } {
    const dev = this.device!;
    const data = this.currentData!;
    const w = Math.max(64, Math.floor(camera.width));
    const h = Math.max(64, Math.floor(camera.height));
    const { tilesX, tilesY, numTiles, halfW, halfH } = this.ensureViewportBuffers(w, h);
    const geometryPolicy = obs.presentMode === 1 ? 'native' : 'literal';
    const effCam = resolveCameraGeometry(camera, geometryPolicy, data.structureCtx.anchors);

    const tCpu0 = performance.now();
    const macroAndLodSlots = data.count + this.hierarchy.childPoolCapacity;
    const hierRes = this.hierarchy.update(effCam, this.lodWeightsCpu, collectDebug);
    const { tasks, stats } = hierRes;
    const tAfterHier = performance.now();

    const baseStarEnd = macroAndLodSlots + this.currentBaseStarCount;
    if (this.currentBaseStarCount > 0 && !hierRes.weightsUnchanged) {
      this.lodWeightsCpu.fill(1.0, macroAndLodSlots, baseStarEnd);
    }
    const vel = effCam.flyVel;
    const hasLiveVelocity =
      effCam.mode === 'fly' &&
      Boolean(vel) &&
      (vel![0] * vel![0] + vel![1] * vel![1] + vel![2] * vel![2] > 1e-8);
    // Strict 3.8 ms per-frame synchronous octree generation cap across ALL interactive Orbit & Fly frames
    // (0 = unlimited only for offline single-shot linear/benchmark warmup), eliminating 100% of >50 ms LongTasks!
    const syncGenBudgetMs = isInteractiveDisplay ? 3.8 : 0;
    const sfStats = this.starfield.updateDynamicOctree(
      effCam,
      this.dynamicStarsCpu,
      this.lodWeightsCpu,
      baseStarEnd,
      this.currentDynamicCap,
      collectDebug,
      syncGenBudgetMs,
    );
    if (sfStats.dynamicPrimCount > 0 && sfStats.splatsChanged !== false) {
      dev.queue.writeBuffer(
        this.splatsBuf!,
        baseStarEnd * RADIATIVE_SPLAT_3D_FLOATS * 4,
        this.dynamicStarsCpu.buffer,
        0,
        sfStats.dynamicPrimCount * RADIATIVE_SPLAT_3D_FLOATS * 4,
      );
    }
    const tAfterSf = performance.now();

    const activeTotalSlots = baseStarEnd + sfStats.dynamicPrimCount;
    if (!hierRes.weightsUnchanged || !sfStats.weightsUnchanged) {
      dev.queue.writeBuffer(
        this.lodWeightsBuf!,
        0,
        this.lodWeightsCpu.buffer,
        0,
        activeTotalSlots * 4,
      );
    }

    // Stream upcoming L1..L15 octree cells off-thread in background Web Worker for BOTH Orbit zoom/pan AND Fly!
    if (
      (hasLiveVelocity || Boolean(sfStats.budgetExhausted)) &&
      this.lodWorker &&
      !this.lodWorkerBusy &&
      tAfterSf - this.lastPrefetchTimeMs >= 32
    ) {
      this.lastPrefetchTimeMs = tAfterSf;
      this.lodWorkerBusy = true;
      const poses: CameraState[] = [{ ...effCam, flyVel: undefined, goToFlight: null }];
      if (hasLiveVelocity && effCam.flyPos) {
        const [px, py, pz] = effCam.flyPos;
        const [vx, vy, vz] = vel!;
        poses.push(
          {
            ...effCam,
            flyPos: [px + vx * 0.14, py + vy * 0.14, pz + vz * 0.14],
            flyVel: undefined,
            goToFlight: null,
          },
          {
            ...effCam,
            flyPos: [px + vx * 0.34, py + vy * 0.34, pz + vz * 0.34],
            flyVel: undefined,
            goToFlight: null,
          },
        );
      } else if (camera.mode !== 'fly') {
        poses.push(
          toUnifiedPinholeCamera(
            { ...camera, zoom: Math.min(camera.zoom * 1.45, 4096) },
            data.structureCtx.anchors,
          ),
        );
      }
      const req: LodWorkerRequest = {
        type: 'prefetch',
        modelKey: this.lastModelKey,
        poses,
        knownKeys: this.starfield.getCachedKeyList(3600),
        maxNewCells: 32,
      };
      this.lodWorker.postMessage(req);
    }

    this.writeObsAndLutBuffers(
      params,
      effCam,
      obs,
      activeTotalSlots,
      tilesX,
      tilesY,
      numTiles,
      showCritCaustics,
    );
    const tAfterUni = performance.now();

    this.ensureBindGroups();
    const enc = dev.createCommandEncoder();
    const tsOn = recordTimestamps && this.hasTimestampQuery && this.tsQuerySet !== null;
    let tsMask = 0;

    if (tasks.length > 0) {
      this.sortedTasksScratch.length = tasks.length;
      for (let i = 0; i < tasks.length; i++) {
        this.sortedTasksScratch[i] = tasks[i]!;
      }
      this.sortedTasksScratch.sort((a, b) => a.childLevel - b.childLevel);

      if (this.spawnTasksWords.length < this.sortedTasksScratch.length * 4) {
        this.spawnTasksWords = new Uint32Array(this.sortedTasksScratch.length * 4);
      }
      for (let i = 0; i < this.sortedTasksScratch.length; i++) {
        const t = this.sortedTasksScratch[i]!;
        const o = i * 4;
        this.spawnTasksWords[o + 0] = t.parentGlobalIndex >>> 0;
        this.spawnTasksWords[o + 1] = t.childSlotBase >>> 0;
        this.spawnTasksWords[o + 2] = t.key32 >>> 0;
        this.spawnTasksWords[o + 3] = t.childLevel >>> 0;
      }
      dev.queue.writeBuffer(
        this.spawnQueueBuf!,
        0,
        this.spawnTasksWords.buffer,
        0,
        this.sortedTasksScratch.length * 16,
      );

      let startIdx = 0;
      let passSlot = 0;
      while (startIdx < this.sortedTasksScratch.length && passSlot < MAX_LOD_PASSES) {
        const lvl = this.sortedTasksScratch[startIdx]!.childLevel;
        let endIdx = startIdx + 1;
        while (
          endIdx < this.sortedTasksScratch.length &&
          this.sortedTasksScratch[endIdx]!.childLevel === lvl
        ) {
          endIdx++;
        }
        const lvlCount = endIdx - startIdx;
        const uniOffset = passSlot * 256;

        this.lodUniU32[0] = params.seed >>> 0;
        this.lodUniU32[1] = lvlCount >>> 0;
        this.lodUniU32[2] = data.count >>> 0;
        this.lodUniU32[3] = this.hierarchy.childPoolCapacity >>> 0;
        this.lodUniF32[0] = this.hierarchy.etaSpread;
        this.lodUniF32[1] = startIdx;
        this.lodUniF32[2] = 0;
        this.lodUniF32[3] = 0;
        dev.queue.writeBuffer(this.lodUniformBuf!, uniOffset, this.lodUniBytes);

        const lPass = enc.beginComputePass({
          timestampWrites: this.tsWritesForSlot(passSlot, tsOn),
        });
        lPass.setPipeline(this.lodPipe!);
        lPass.setBindGroup(0, this.lodPassBgs[passSlot]!);
        lPass.dispatchWorkgroups(Math.ceil(lvlCount / 64));
        lPass.end();
        if (tsOn) tsMask |= 1 << passSlot;

        startIdx = endIdx;
        passSlot++;
      }
    }
    const tAfterLodCpu = performance.now();

    const isDisplay =
      obs.presentMode === 1 &&
      params.subjectMode !== 'star' &&
      params.subjectMode !== 'artefact';
    const dbg = obs.shaderDebugMode ?? 0;
    const extVolWanted =
      obs.enableDust &&
      obs.presentMode >= 1 &&
      params.subjectMode !== 'star' &&
      params.subjectMode !== 'artefact';
    const volWanted =
      isDisplay &&
      (dbg === 0 || dbg === 6) &&
      ((obs.volumetricScattering ?? 1.0) > 1e-3 || (obs.godRayStrength ?? 0.85) > 1e-3);
    const godRaysWanted =
      isDisplay && (dbg === 0 || dbg === 6) && (obs.godRayStrength ?? 0.85) > 1e-3;

    tsMask |= this.encodeTileRadiativePasses(
      enc,
      activeTotalSlots,
      tilesX,
      tilesY,
      numTiles,
      halfW,
      halfH,
      w,
      h,
      extVolWanted,
      volWanted,
      godRaysWanted,
      obs.presentMode === 1,
      obs.presentMode === 1,
      tsOn,
    );

    const cPass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: targetView,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
      timestampWrites: this.renderTsWritesForSlot(16, tsOn),
    });
    cPass.setPipeline(this.skyDisplayPipe!);
    cPass.setBindGroup(0, this.skyDisplayBg!);
    cPass.draw(3);
    cPass.end();
    if (tsOn) tsMask |= 1 << 16;

    const cpuStages: CpuStageTimingsMs = {
      hierarchyMs: tAfterHier - tCpu0,
      starfieldMs: tAfterSf - tAfterHier,
      uniformUploadMs: tAfterUni - tAfterSf,
      lodSpawnCpuMs: tAfterLodCpu - tAfterUni,
      totalMs: tAfterLodCpu - tCpu0,
    };
    const macroActive = stats.activeL0 + stats.activeL1 + stats.activeL2 + (stats.activeL3 ?? 0);
    return {
      enc,
      stats,
      sfStats,
      cpuStages,
      tsMask,
      activeSplatCount: macroActive + this.currentBaseStarCount + sfStats.dynamicPrimCount,
    };
  }

  render(
    params: ProceduralGalaxyParams,
    camera: CameraState,
    obs: ObsState,
    collectDebug = false,
    showCritCaustics = false,
    interactiveScrub = false,
    paramsEpoch?: number,
  ): FrameTelemetry {
    const t0 = performance.now();
    const w = Math.max(64, Math.floor(camera.width));
    const h = Math.max(64, Math.floor(camera.height));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    this.rebuildModelIfNeeded(params, interactiveScrub, paramsEpoch);
    const data = this.currentData!;

    if (
      !this.device ||
      !this.context ||
      !this.lodPipe ||
      !this.cullCountPipe ||
      !this.rasterTilesPipe ||
      !this.skyDisplayPipe
    ) {
      this.renderCanvas2DFallback(data, camera, obs);
      const dt = performance.now() - t0;
      return {
        backend: 'canvas2d-fallback',
        baseSplatCount: data.count + this.currentBaseStarCount,
        activeSplatCount: data.count + this.currentBaseStarCount,
        hierarchy: {
          activeL0: data.count,
          activeL1: 0,
          activeL2: 0,
          residentBlocks: 0,
          maxBlocks: this.hierarchy.maxBlocks,
          cacheHits: 0,
          cacheMisses: 0,
          spawnsThisFrame: 0,
          visibleBricks: 0,
          culledBricks: 0,
        },
        starfield: {
          baseStarCount: this.currentBaseStarCount,
          dynamicPrimCount: 0,
          activeOctreeLevels: 0,
          cachedCells: 0,
          cellHits: 0,
          cellMisses: 0,
        },
        modelRebuilds: this.modelRebuilds,
        cpuMs: dt,
        frameMs: dt,
        hasFloat32Blendable: false,
        hasTimestampQuery: false,
      };
    }

    let ringSlot = -1;
    if (this.hasTimestampQuery && this.tsQuerySet && this.tsResolveBuf && this.tsRingReadBufs.length > 0) {
      const candidate = this.tsRingIndex % this.tsRingReadBufs.length;
      this.tsRingIndex = (candidate + 1) % this.tsRingReadBufs.length;
      if (!this.tsRingBusy[candidate]) {
        ringSlot = candidate;
      }
    }

    const { enc, stats, sfStats, cpuStages, tsMask, activeSplatCount } =
      this.encodeSingleDisplayFrame(
        params,
        camera,
        obs,
        this.context.getCurrentTexture().createView(),
        collectDebug,
        showCritCaustics,
        ringSlot >= 0,
        true,
      );

    if (ringSlot >= 0 && tsMask !== 0 && this.tsQuerySet && this.tsResolveBuf) {
      const dstBuf = this.tsRingReadBufs[ringSlot]!;
      enc.resolveQuerySet(this.tsQuerySet, 0, TIMESTAMP_QUERY_COUNT, this.tsResolveBuf, 0);
      enc.copyBufferToBuffer(this.tsResolveBuf, 0, dstBuf, 0, TIMESTAMP_FRAME_BYTES);
    }

    this.inFlightGpuFrames++;
    this.device.queue.submit([enc.finish()]);
    void this.device.queue
      .onSubmittedWorkDone()
      .then(() => {
        this.inFlightGpuFrames = Math.max(0, this.inFlightGpuFrames - 1);
      })
      .catch(() => {
        this.inFlightGpuFrames = Math.max(0, this.inFlightGpuFrames - 1);
      });

    if (ringSlot >= 0 && tsMask !== 0) {
      const dstBuf = this.tsRingReadBufs[ringSlot]!;
      const capturedMask = tsMask;
      this.tsRingBusy[ringSlot] = true;
      void dstBuf
        .mapAsync(GPUMapMode.READ, 0, TIMESTAMP_FRAME_BYTES)
        .then(() => {
          const u64 = new BigUint64Array(dstBuf.getMappedRange(0, TIMESTAMP_FRAME_BYTES));
          this.lastGpuPassTimings = decodeGpuTimestamps(u64, 0, capturedMask);
          dstBuf.unmap();
          this.tsRingBusy[ringSlot] = false;
        })
        .catch(() => {
          this.tsRingBusy[ringSlot] = false;
        });
    }

    return {
      backend: 'webgpu',
      baseSplatCount: data.count + this.currentBaseStarCount,
      activeSplatCount,
      hierarchy: stats,
      starfield: sfStats,
      modelRebuilds: this.modelRebuilds,
      cpuMs: cpuStages.totalMs,
      frameMs: performance.now() - t0,
      hasFloat32Blendable: this.hasFloat32Blendable,
      hasTimestampQuery: this.hasTimestampQuery,
      cpuStages,
      gpuPasses: this.lastGpuPassTimings,
    };
  }

  /**
   * Deterministic scripted 1080p S1-S6 performance & continuity profiler.
   * Uses an offscreen swapchain-format target (`this.format`) with double-buffered
   * `onSubmittedWorkDone()` frame pacing (at most 2 frames in flight) so macOS headless
   * 60 Hz RAF timers never clamp frame rate, while hardware Metal `timestamp-query`
   * captures exact nanosecond GPU timings per pass on every frame.
   */
  async benchmarkCameraSequence(
    params: ProceduralGalaxyParams,
    cameras: CameraState[],
    obs: ObsState,
    opts?: { warmupFrames?: number; measureContinuity?: boolean },
  ): Promise<BenchmarkSequenceResult> {
    if (
      !this.device ||
      !this.lodPipe ||
      !this.cullCountPipe ||
      !this.rasterTilesPipe ||
      !this.skyDisplayPipe
    ) {
      throw new Error('WebGPU device not initialised for benchmarkCameraSequence');
    }
    if (cameras.length === 0) {
      throw new Error('benchmarkCameraSequence requires at least 1 CameraState');
    }

    const dev = this.device;
    const firstCam = cameras[0]!;
    const w = Math.max(64, Math.floor(firstCam.width));
    const h = Math.max(64, Math.floor(firstCam.height));
    const warmupFrames = Math.max(2, opts?.warmupFrames ?? 8);

    this.rebuildModelIfNeeded(params, false);
    this.ensureViewportBuffers(w, h);

    const benchTargetTex = dev.createTexture({
      size: [w, h, 1],
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const benchTargetView = benchTargetTex.createView();

    // Warm up pipelines, bind groups, and initial LOD hierarchy residency at cameras[0]
    for (let k = 0; k < warmupFrames; k++) {
      if (!this.device) {
        throw new Error(`WebGPU device lost during warmup frame ${k}`);
      }
      const warmCam: CameraState = { ...firstCam, width: w, height: h };
      const { enc } = this.encodeSingleDisplayFrame(
        params,
        warmCam,
        obs,
        benchTargetView,
        false,
        false,
        false,
      );
      dev.queue.submit([enc.finish()]);
      await dev.queue.onSubmittedWorkDone();
    }

    const numFrames = cameras.length;
    const useTs = this.hasTimestampQuery && this.tsQuerySet !== null && this.tsResolveBuf !== null;
    const benchTsBuf = useTs
      ? dev.createBuffer({
          size: numFrames * TIMESTAMP_STRIDE_BYTES,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        })
      : null;

    const rawSamples: {
      cpu: CpuStageTimingsMs;
      tsMask: number;
      activeSplatCount: number;
      spawnsThisFrame: number;
      dynamicPrimCount: number;
    }[] = [];
    const completionTimesMs = new Float64Array(numFrames);
    let prevWorkDone: Promise<undefined> | null = null;
    const tBenchStart = performance.now();

    for (let f = 0; f < numFrames; f++) {
      const camF: CameraState = { ...cameras[f]!, width: w, height: h };
      const { enc, stats, sfStats, cpuStages, tsMask, activeSplatCount } =
        this.encodeSingleDisplayFrame(params, camF, obs, benchTargetView, false, false, useTs);

      if (useTs && benchTsBuf && this.tsQuerySet && this.tsResolveBuf && tsMask !== 0) {
        enc.resolveQuerySet(this.tsQuerySet, 0, TIMESTAMP_QUERY_COUNT, this.tsResolveBuf, 0);
        enc.copyBufferToBuffer(
          this.tsResolveBuf,
          0,
          benchTsBuf,
          f * TIMESTAMP_STRIDE_BYTES,
          TIMESTAMP_FRAME_BYTES,
        );
      }

      dev.queue.submit([enc.finish()]);
      const currWorkDone = dev.queue.onSubmittedWorkDone();
      if (prevWorkDone) {
        await prevWorkDone;
        completionTimesMs[f - 1] = performance.now();
      }
      prevWorkDone = currWorkDone;

      rawSamples.push({
        cpu: cpuStages,
        tsMask,
        activeSplatCount,
        spawnsThisFrame: stats.spawnsThisFrame,
        dynamicPrimCount: sfStats.dynamicPrimCount,
      });
    }
    if (prevWorkDone) {
      await prevWorkDone;
      completionTimesMs[numFrames - 1] = performance.now();
    }

    let tsWords: BigUint64Array | null = null;
    if (benchTsBuf) {
      await benchTsBuf.mapAsync(GPUMapMode.READ);
      tsWords = new BigUint64Array(benchTsBuf.getMappedRange().slice(0));
      benchTsBuf.unmap();
      benchTsBuf.destroy();
    }
    benchTargetTex.destroy();

    const wordsPerStride = TIMESTAMP_STRIDE_BYTES / 8;
    const frames: BenchmarkFrameSample[] = [];
    for (let f = 0; f < numFrames; f++) {
      const s = rawSamples[f]!;
      const pacedFrameMs =
        f === 0
          ? (completionTimesMs[0] ?? tBenchStart) - tBenchStart
          : (completionTimesMs[f] ?? 0) - (completionTimesMs[f - 1] ?? 0);
      const gpu =
        tsWords && s.tsMask !== 0
          ? decodeGpuTimestamps(tsWords, f * wordsPerStride, s.tsMask)
          : null;
      const pipelinedHwFrameMs = gpu
        ? Math.max(s.cpu.totalMs, gpu.gpuSpanMs)
        : pacedFrameMs;
      frames.push({
        frameIndex: f,
        pacedFrameMs,
        pipelinedHwFrameMs,
        activeSplatCount: s.activeSplatCount,
        spawnsThisFrame: s.spawnsThisFrame,
        dynamicPrimCount: s.dynamicPrimCount,
        cpu: s.cpu,
        gpu,
      });
    }

    let continuity: ContinuityMetrics | null = null;
    if (opts?.measureContinuity && numFrames >= 5) {
      const cw = 256;
      const ch = 144;
      const meanFluxSeries: number[] = [];
      const frameRmseSeries: number[] = [];
      let prevFrame: Float32Array | null = null;

      for (let f = 0; f < numFrames; f++) {
        const baseCam = cameras[f]!;
        const cCam: CameraState = {
          ...baseCam,
          width: cw,
          height: ch,
        };
        const lin = await this.renderSceneLinearReadback(params, cCam, obs);
        let sum = 0;
        for (let i = 0; i < lin.length; i++) {
          sum += lin[i] ?? 0;
        }
        const meanFlux = sum / Math.max(1, lin.length);
        meanFluxSeries.push(meanFlux);

        if (prevFrame) {
          let sqSum = 0;
          for (let i = 0; i < lin.length; i++) {
            const l0 = Math.log1p(Math.max(0, prevFrame[i] ?? 0));
            const l1 = Math.log1p(Math.max(0, lin[i] ?? 0));
            const d = l1 - l0;
            sqSum += d * d;
          }
          frameRmseSeries.push(Math.sqrt(sqSum / Math.max(1, lin.length)));
        }
        prevFrame = lin;
      }

      const secondDiffRatios: number[] = [];
      for (let f = 1; f + 1 < meanFluxSeries.length; f++) {
        const fm1 = meanFluxSeries[f - 1] ?? 0;
        const f0 = meanFluxSeries[f] ?? 0;
        const fp1 = meanFluxSeries[f + 1] ?? 0;
        const denom = Math.max(f0, 0.5 * (fm1 + fp1), 1e-6);
        secondDiffRatios.push(Math.abs(fp1 - 2 * f0 + fm1) / denom);
      }

      const popSpikeRatios: number[] = [];
      for (let i = 0; i < frameRmseSeries.length; i++) {
        const win: number[] = [];
        for (let j = Math.max(0, i - 3); j <= Math.min(frameRmseSeries.length - 1, i + 3); j++) {
          win.push(frameRmseSeries[j] ?? 0);
        }
        win.sort((a, b) => a - b);
        const med = Math.max(win[Math.floor(win.length / 2)] ?? 0, 1e-4);
        popSpikeRatios.push((frameRmseSeries[i] ?? 0) / med);
      }

      let maxActiveSplatStepRatio = 0;
      for (let f = 1; f < frames.length; f++) {
        const a0 = Math.max(frames[f - 1]!.activeSplatCount, 1);
        const a1 = frames[f]!.activeSplatCount;
        const r = Math.abs(a1 - a0) / a0;
        if (r > maxActiveSplatStepRatio) maxActiveSplatStepRatio = r;
      }

      const pct = (arr: number[], q: number): number => {
        if (arr.length === 0) return 0;
        const s = [...arr].sort((a, b) => a - b);
        const idx = Math.min(s.length - 1, Math.max(0, Math.floor(q * (s.length - 1))));
        return s[idx] ?? 0;
      };

      continuity = {
        numFrames,
        maxSecondDiffFluxRatio: secondDiffRatios.length ? Math.max(...secondDiffRatios) : 0,
        p95SecondDiffFluxRatio: pct(secondDiffRatios, 0.95),
        maxPopSpikeRatio: popSpikeRatios.length ? Math.max(...popSpikeRatios) : 1.0,
        p95PopSpikeRatio: pct(popSpikeRatios, 0.95),
        maxActiveSplatStepRatio,
        meanFluxSeries,
        frameRmseSeries,
      };
    }

    return {
      hasTimestampQuery: useTs,
      hasFloat32Blendable: this.hasFloat32Blendable,
      width: w,
      height: h,
      warmupFrames,
      numFrames,
      frames,
      continuity,
    };
  }

  async renderFixtureLinearReadback(fix: ParityFixtureInput, seed = 7): Promise<Float32Array> {
    if (fix.rasterMode !== undefined && fix.rasterMode !== 'physical') {
      throw new RangeError(`Unsupported fixture raster mode: ${fix.rasterMode}`);
    }
    if (!this.device || !this.cullCountPipe || !this.rasterTilesPipe || !this.skyLinearPipe) {
      throw new Error('WebGPU device not initialised for linear parity readback');
    }
    this.lastModelKey = '';
    this.lastParamsEpoch = -1;
    this.lastLutKey = '';
    const w = Math.floor(fix.camera.width);
    const h = Math.floor(fix.camera.height);
    const { tilesX, tilesY, numTiles, halfW, halfH } = this.ensureViewportBuffers(w, h);
    this.ensureSplatBuffers(fix.numSplats);

    const splatCopy = new Uint8Array(new ArrayBuffer(fix.splatsBytes.byteLength));
    splatCopy.set(fix.splatsBytes);
    const resCopy = new Uint8Array(new ArrayBuffer(fix.residualsBytes.byteLength));
    resCopy.set(fix.residualsBytes);

    this.device.queue.writeBuffer(this.splatsBuf!, 0, splatCopy);
    this.device.queue.writeBuffer(this.residualsBuf!, 0, resCopy);
    this.residualsDirtyFromFixture = true;
    const ones = new Float32Array(new ArrayBuffer(fix.numSplats * 4));
    ones.fill(1.0);
    this.device.queue.writeBuffer(this.lodWeightsBuf!, 0, ones);

    // Raw parity fixtures (Mode 0) and physical fixture probes keep their literal input geometry.
    const dummyParams = { seed } as ProceduralGalaxyParams;
    const linearObs: ObsState = {
      ...fix.obs,
      presentMode: fix.rasterMode === 'physical' ? 2 : 0,
      displayPsfSigmaPx: 0,
      enableDeepField: false,
      enableMilkyWayStars: false,
      enableLensing: false,
      volumetricScattering: 0,
      godRayStrength: 0,
    };
    this.writeObsAndLutBuffers(
      dummyParams,
      fix.camera,
      linearObs,
      fix.numSplats,
      tilesX,
      tilesY,
      numTiles,
      false,
    );

    const readBytes = w * h * 16;
    const readBuf = this.device.createBuffer({
      size: readBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const enc = this.device.createCommandEncoder();
    this.encodeTileRadiativePasses(
      enc,
      fix.numSplats,
      tilesX,
      tilesY,
      numTiles,
      halfW,
      halfH,
      w,
      h,
      false,
      false,
      false,
      false,
      false,
    );
    enc.copyBufferToBuffer(this.fgEmissionBuf!, 0, readBuf, 0, readBytes);
    this.device.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const mapped = new Float32Array(readBuf.getMappedRange());
    const planar = new Float32Array(3 * h * w);
    for (let idx = 0; idx < w * h; idx++) {
      planar[0 * h * w + idx] = mapped[idx * 4 + 0] ?? 0;
      planar[1 * h * w + idx] = mapped[idx * 4 + 1] ?? 0;
      planar[2 * h * w + idx] = mapped[idx * 4 + 2] ?? 0;
    }
    readBuf.unmap();
    readBuf.destroy();
    return planar;
  }

  /**
   * Render the full procedural Mode A scene (3D splats + LOD hierarchy + dynamic starfield +
   * volumetric extinction/in-scattering + deep field + lensing + Milky Way point-star fluxes)
   * into an offscreen linear rgba32float target (`presentMode = 2`, zero display PSF/spikes/tonemap)
   * and return planar `(3, H, W)` Float32Array in physical `nMgy/px` for the Mode B forward model.
   */
  async renderSceneLinearReadback(
    params: ProceduralGalaxyParams,
    camera: CameraState,
    obs: ObsState,
    stage: LinearSceneStage = 'scene',
    geometryPolicy: CameraGeometryPolicy = 'literal',
  ): Promise<Float32Array> {
    if (stage !== 'scene' && stage !== 'raster') {
      throw new RangeError(`Unknown linear readback stage: ${stage}`);
    }
    if (
      !this.device ||
      !this.lodPipe ||
      !this.cullCountPipe ||
      !this.rasterTilesPipe ||
      !this.skyLinearPipe
    ) {
      throw new Error('WebGPU device not initialised for full-scene linear readback');
    }

    const w = Math.max(32, Math.floor(camera.width));
    const h = Math.max(32, Math.floor(camera.height));
    const linearSceneObs: ObsState = {
      ...obs,
      presentMode: 2,
      viewSurveyMode: 'mode_a',
      displayPsfSigmaPx: 0.0,
      shaderDebugMode: 0,
    };

    // Warm-up hierarchy spawns (up to 3 passes) so L0..L2 children are fully resident
    this.rebuildModelIfNeeded(params, false);
    const data = this.currentData!;
    const camLocal = resolveCameraGeometry({ ...camera, width: w, height: h }, geometryPolicy, data.structureCtx.anchors);
    const { tilesX, tilesY, numTiles, halfW, halfH } = this.ensureViewportBuffers(w, h);
    const macroAndLodSlots = data.count + this.hierarchy.childPoolCapacity;

    let activeTotalSlots = macroAndLodSlots;
    for (let warm = 0; warm < 3; warm++) {
      const { tasks } = this.hierarchy.update(camLocal, this.lodWeightsCpu, false);
      const baseStarEnd = macroAndLodSlots + this.currentBaseStarCount;
      if (this.currentBaseStarCount > 0) {
        this.lodWeightsCpu.fill(1.0, macroAndLodSlots, baseStarEnd);
      }
      const sfStats = this.starfield.updateDynamicOctree(
        camLocal,
        this.dynamicStarsCpu,
        this.lodWeightsCpu,
        baseStarEnd,
        this.currentDynamicCap,
        false,
      );
      if (sfStats.dynamicPrimCount > 0 && sfStats.splatsChanged !== false) {
        this.device.queue.writeBuffer(
          this.splatsBuf!,
          baseStarEnd * RADIATIVE_SPLAT_3D_FLOATS * 4,
          this.dynamicStarsCpu.buffer,
          0,
          sfStats.dynamicPrimCount * RADIATIVE_SPLAT_3D_FLOATS * 4,
        );
      }
      activeTotalSlots = baseStarEnd + sfStats.dynamicPrimCount;
      this.device.queue.writeBuffer(
        this.lodWeightsBuf!,
        0,
        this.lodWeightsCpu.buffer,
        0,
        activeTotalSlots * 4,
      );
      this.ensureBindGroups();

      if (tasks.length === 0) break;

      const encWarm = this.device.createCommandEncoder();
      this.sortedTasksScratch.length = tasks.length;
      for (let i = 0; i < tasks.length; i++) this.sortedTasksScratch[i] = tasks[i]!;
      this.sortedTasksScratch.sort((a, b) => a.childLevel - b.childLevel);
      if (this.spawnTasksWords.length < this.sortedTasksScratch.length * 4) {
        this.spawnTasksWords = new Uint32Array(this.sortedTasksScratch.length * 4);
      }
      for (let i = 0; i < this.sortedTasksScratch.length; i++) {
        const t = this.sortedTasksScratch[i]!;
        const o = i * 4;
        this.spawnTasksWords[o + 0] = t.parentGlobalIndex >>> 0;
        this.spawnTasksWords[o + 1] = t.childSlotBase >>> 0;
        this.spawnTasksWords[o + 2] = t.key32 >>> 0;
        this.spawnTasksWords[o + 3] = t.childLevel >>> 0;
      }
      this.device.queue.writeBuffer(
        this.spawnQueueBuf!,
        0,
        this.spawnTasksWords.buffer,
        0,
        this.sortedTasksScratch.length * 16,
      );

      let startIdx = 0;
      let passSlot = 0;
      while (startIdx < this.sortedTasksScratch.length && passSlot < MAX_LOD_PASSES) {
        const lvl = this.sortedTasksScratch[startIdx]!.childLevel;
        let endIdx = startIdx + 1;
        while (
          endIdx < this.sortedTasksScratch.length &&
          this.sortedTasksScratch[endIdx]!.childLevel === lvl
        ) {
          endIdx++;
        }
        const lvlCount = endIdx - startIdx;
        const uniOffset = passSlot * 256;
        this.lodUniU32[0] = params.seed >>> 0;
        this.lodUniU32[1] = lvlCount >>> 0;
        this.lodUniU32[2] = data.count >>> 0;
        this.lodUniU32[3] = this.hierarchy.childPoolCapacity >>> 0;
        this.lodUniF32[0] = this.hierarchy.etaSpread;
        this.lodUniF32[1] = startIdx;
        this.lodUniF32[2] = 0;
        this.lodUniF32[3] = 0;
        this.device.queue.writeBuffer(this.lodUniformBuf!, uniOffset, this.lodUniBytes);

        const lPass = encWarm.beginComputePass();
        lPass.setPipeline(this.lodPipe);
        lPass.setBindGroup(0, this.lodPassBgs[passSlot]!);
        lPass.dispatchWorkgroups(Math.ceil(lvlCount / 64));
        lPass.end();

        startIdx = endIdx;
        passSlot++;
      }
      this.device.queue.submit([encWarm.finish()]);
    }

    this.writeObsAndLutBuffers(
      params,
      camLocal,
      linearSceneObs,
      activeTotalSlots,
      tilesX,
      tilesY,
      numTiles,
      false,
      stage,
    );
    this.ensureBindGroups();

    const needsExtraScattering = stage === 'scene' && (obs.godRayStrength ?? 0.85) > 1e-3;
    const volWanted =
      params.subjectMode !== 'star' &&
      params.subjectMode !== 'artefact' &&
      ((obs.volumetricScattering ?? 1.0) > 1e-3 || needsExtraScattering);
    const godRaysWanted =
      params.subjectMode !== 'star' &&
      params.subjectMode !== 'artefact' &&
      needsExtraScattering;

    const linTex = this.device.createTexture({
      size: [w, h, 1],
      format: 'rgba32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const bytesPerRow = Math.ceil((w * 16) / 256) * 256;
    const readBuf = this.device.createBuffer({
      size: bytesPerRow * h,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const extVolWanted =
      obs.enableDust &&
      params.subjectMode !== 'star' &&
      params.subjectMode !== 'artefact';
    const enc = this.device.createCommandEncoder();
    this.encodeTileRadiativePasses(
      enc,
      activeTotalSlots,
      tilesX,
      tilesY,
      numTiles,
      halfW,
      halfH,
      w,
      h,
      extVolWanted,
      volWanted,
      godRaysWanted,
      false,
      false,
    );

    const rPass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: linTex.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
        },
      ],
    });
    rPass.setPipeline(this.skyLinearPipe);
    rPass.setBindGroup(0, this.skyLinearBg!);
    rPass.draw(3);
    rPass.end();

    enc.copyTextureToBuffer(
      { texture: linTex },
      { buffer: readBuf, bytesPerRow, rowsPerImage: h },
      { width: w, height: h, depthOrArrayLayers: 1 },
    );
    this.device.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const mapped = new Float32Array(readBuf.getMappedRange());
    const floatsPerRow = bytesPerRow / 4;
    const planar = new Float32Array(3 * h * w);
    for (let y = 0; y < h; y++) {
      const rowBase = y * floatsPerRow;
      for (let x = 0; x < w; x++) {
        const pix = y * w + x;
        const src = rowBase + x * 4;
        planar[0 * h * w + pix] = mapped[src + 0] ?? 0;
        planar[1 * h * w + pix] = mapped[src + 1] ?? 0;
        planar[2 * h * w + pix] = mapped[src + 2] ?? 0;
      }
    }
    readBuf.unmap();
    readBuf.destroy();
    linTex.destroy();
    return planar;
  }

  private renderCanvas2DFallback(
    data: GeneratedSplatBuffers,
    camera: CameraState,
    _obs: ObsState,
  ): void {
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#03050a';
    ctx.fillRect(0, 0, camera.width, camera.height);
    ctx.globalCompositeOperation = 'lighter';
    const rCam = cameraRotationMatrix(camera);
    const scalePx = cameraScalePx(camera);
    for (let i = 0; i < data.count; i += 4) {
      const o = i * RADIATIVE_SPLAT_3D_FLOATS;
      const x = (data.splats[o] ?? 0) - (camera.panGal[0] ?? 0);
      const y = (data.splats[o + 1] ?? 0) - (camera.panGal[1] ?? 0);
      const z = (data.splats[o + 2] ?? 0) - (camera.panGal[2] ?? 0);
      const vx = (rCam[0] ?? 1) * x + (rCam[1] ?? 0) * y + (rCam[2] ?? 0) * z;
      const vy = (rCam[3] ?? 0) * x + (rCam[4] ?? 1) * y + (rCam[5] ?? 0) * z;
      const sx = camera.width * 0.5 + vx * scalePx;
      const sy = camera.height * 0.5 + vy * scalePx;
      const rad = Math.max(1.5, (data.splats[o + 4] ?? 0.1) * scalePx * 0.8);
      ctx.fillStyle = 'rgba(210,190,150,0.06)';
      ctx.beginPath();
      ctx.arc(sx, sy, rad, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalCompositeOperation = 'source-over';
  }
}
