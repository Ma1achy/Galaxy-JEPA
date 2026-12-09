import rngWgsl from '../rosse-core/rng.wgsl?raw';
import noiseWgsl from '../rosse-core/noise.wgsl?raw';
import splatTypesWgsl from '../shaders/photometric/splat-types.wgsl?raw';
import splatLodWgsl from '../shaders/photometric/splat-lod.wgsl?raw';
import tileCullCountWgsl from '../shaders/photometric/tile-cull-count.wgsl?raw';
import tilePrefixScatterWgsl from '../shaders/photometric/tile-prefix-scatter.wgsl?raw';
import tileSortWgsl from '../shaders/photometric/tile-sort.wgsl?raw';
import tileRadiativeRasterWgsl from '../shaders/photometric/tile-radiative-raster.wgsl?raw';
import skyAndLensingWgsl from '../shaders/photometric/sky-and-lensing.wgsl?raw';
import defaultsRaw from './procedural_defaults.json';
import {
  cameraFocalPx,
  cameraRefOrigin,
  cameraRotationMatrix,
  cameraScalePx,
  type CameraState,
} from '../rosse-core/camera';
import { compileLensAndSkyUniforms } from './lensing';
import {
  FourArySplatHierarchy,
  type HierarchyDebugSnapshot,
  type HierarchyStats,
} from './lod-cache';
import { generateProceduralSplats, type GeneratedSplatBuffers } from './procedural';
import { BAND_LUT_TOTAL_VEC4S, compileBandLut } from './spectra';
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

function resolveShaderImports(src: string): string {
  const noiseResolved = noiseWgsl.replace(/^\/\/\s*#import\s+\.\/rng\.wgsl\s*$/gm, rngWgsl);
  return src
    .replace(/^\/\/\s*#import\s+\.\/splat-types\.wgsl\s*$/gm, splatTypesWgsl)
    .replace(/^\/\/\s*#import\s+\.\.\/\.\.\/rosse-core\/rng\.wgsl\s*$/gm, rngWgsl)
    .replace(/^\/\/\s*#import\s+\.\.\/\.\.\/rosse-core\/noise\.wgsl\s*$/gm, noiseResolved);
}

const TILE_SIZE_PX = 16;
const MAX_TILE_PAIRS = 12582912; // 12.58M sorted (depth_u32, prim_idx_u32) pairs = 96 MB (< 128 MB WebGPU baseline limit)
const MAX_LOD_PASSES = 4; // 4 x 256-byte-aligned uniform slots for causal per-level L1 -> L2 -> L3 dispatch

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
}

export class PhotometricGalaxyRenderer {
  private canvas: HTMLCanvasElement;
  private device: GPUDevice | null = null;
  private context: GPUCanvasContext | null = null;
  private format: GPUTextureFormat = 'bgra8unorm';
  private hasFloat32Blendable = false;

  // Compute & presentation pipelines
  private lodPipe: GPUComputePipeline | null = null;
  private clearTilesPipe: GPUComputePipeline | null = null;
  private cullCountPipe: GPUComputePipeline | null = null;
  private prefixTilesPipe: GPUComputePipeline | null = null;
  private scatterTilesPipe: GPUComputePipeline | null = null;
  private sortTilesPipe: GPUComputePipeline | null = null;
  private rasterTilesPipe: GPUComputePipeline | null = null;
  private skyDisplayPipe: GPURenderPipeline | null = null;
  private skyLinearPipe: GPURenderPipeline | null = null;

  // Persistent GPU uniform & LUT buffers
  private obsBuf: GPUBuffer | null = null;
  private skyExtraBuf: GPUBuffer | null = null;
  private bandLutBuf: GPUBuffer | null = null;
  private lodUniformBuf: GPUBuffer | null = null;
  private spawnQueueBuf: GPUBuffer | null = null;

  // Persistent GPU primitive & tile buffers
  private splatsBuf: GPUBuffer | null = null;
  private residualsBuf: GPUBuffer | null = null;
  private lodWeightsBuf: GPUBuffer | null = null;
  private projPrimsBuf: GPUBuffer | null = null;
  private tileBoundsBuf: GPUBuffer | null = null;
  private allocatedSplatSlots = 0;

  private tileCountsBuf: GPUBuffer | null = null;
  private tileOffsetsBuf: GPUBuffer | null = null;
  private tileCapsBuf: GPUBuffer | null = null;
  private tileCursorsBuf: GPUBuffer | null = null;
  private tileEntriesBuf: GPUBuffer | null = null;
  private allocatedTiles = 0;

  private fgEmissionBuf: GPUBuffer | null = null;
  private fgTransBuf: GPUBuffer | null = null;
  private allocatedPixels = 0;

  private readonly hierarchy: FourArySplatHierarchy;
  private readonly starfield: CameraStarfieldRefiner;
  private lodWeightsCpu = new Float32Array(0);
  private dynamicStarsCpu = new Float32Array(0);
  private spawnTasksWords = new Uint32Array(0);

  private lastModelKey = '';
  private lastLutKey = '';
  private currentData: GeneratedSplatBuffers | null = null;
  private currentBaseStarCount = 0;
  private currentDynamicCap = 0;
  private modelRebuilds = 0;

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
  }

  get splatBuffers(): GeneratedSplatBuffers | null {
    return this.currentData;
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

    const canUse32kWg = adapter.limits.maxComputeWorkgroupStorageSize >= 32768;
    const device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits: canUse32kWg ? { maxComputeWorkgroupStorageSize: 32768 } : undefined,
    });
    const adaptWgCap = (wgslCode: string): string =>
      canUse32kWg
        ? wgslCode
        : wgslCode
            .replace('const MAX_PRIMS_PER_TILE: u32 = 4096u;', 'const MAX_PRIMS_PER_TILE: u32 = 2048u;')
            .replace('array<u32, 4096>', 'array<u32, 2048>')
            .replace('array<u32, 4096>', 'array<u32, 2048>');
    this.device = device;
    device.lost.then(() => {
      this.device = null;
    });

    const ctx = this.canvas.getContext('webgpu');
    if (!ctx) return 'canvas2d-fallback';
    this.context = ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format: this.format, alphaMode: 'opaque' });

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

    const prefixScatterMod = device.createShaderModule({
      code: adaptWgCap(resolveShaderImports(tilePrefixScatterWgsl)),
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

    this.sortTilesPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: adaptWgCap(resolveShaderImports(tileSortWgsl)) }),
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

    const skyMod = device.createShaderModule({ code: resolveShaderImports(skyAndLensingWgsl) });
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

    this.obsBuf = device.createBuffer({
      size: 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.skyExtraBuf = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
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
      size: MAX_TILE_PAIRS * 8,
      usage: GPUBufferUsage.STORAGE,
    });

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
    this.lodWeightsCpu = new Float32Array(new ArrayBuffer(cap * 4));
    this.allocatedSplatSlots = cap;
  }

  private ensureViewportBuffers(width: number, height: number): {
    tilesX: number;
    tilesY: number;
    numTiles: number;
  } {
    const tilesX = Math.max(1, Math.ceil(width / TILE_SIZE_PX));
    const tilesY = Math.max(1, Math.ceil(height / TILE_SIZE_PX));
    const numTiles = tilesX * tilesY;
    const numPixels = width * height;

    if (this.device) {
      if (!this.tileCountsBuf || this.allocatedTiles < numTiles) {
        const capTiles = Math.max(numTiles, 1024);
        this.tileCountsBuf?.destroy();
        this.tileOffsetsBuf?.destroy();
        this.tileCapsBuf?.destroy();
        this.tileCursorsBuf?.destroy();

        this.tileCountsBuf = this.device.createBuffer({
          size: capTiles * 4,
          usage: GPUBufferUsage.STORAGE,
        });
        this.tileOffsetsBuf = this.device.createBuffer({
          size: capTiles * 4,
          usage: GPUBufferUsage.STORAGE,
        });
        this.tileCapsBuf = this.device.createBuffer({
          size: capTiles * 4,
          usage: GPUBufferUsage.STORAGE,
        });
        this.tileCursorsBuf = this.device.createBuffer({
          size: capTiles * 4,
          usage: GPUBufferUsage.STORAGE,
        });
        this.allocatedTiles = capTiles;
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
          usage: GPUBufferUsage.STORAGE,
        });
        this.allocatedPixels = capPix;
      }
    }

    return { tilesX, tilesY, numTiles };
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
  ): void {
    if (!this.device || !this.obsBuf || !this.bandLutBuf || !this.skyExtraBuf) return;

    const lutKey = `${obs.surveyPreset}:${obs.bandIds.join(',')}:${obs.bandWavelengthsUm.join(',')}:${obs.distanceMpc}:${obs.redshiftZ}:${obs.halphaNarrowbandWeight ?? ''}`;
    const compiledLut = compileBandLut(obs);
    if (lutKey !== this.lastLutKey) {
      this.device.queue.writeBuffer(this.bandLutBuf, 0, compiledLut.lut);
      this.lastLutKey = lutKey;
    }

    const lensSky = compileLensAndSkyUniforms(params, camera, obs, showCritCaustics);
    this.device.queue.writeBuffer(this.skyExtraBuf, 0, lensSky.extraUniformF32);

    const rCam = cameraRotationMatrix(camera);
    const scalePx = cameraScalePx(camera);
    const focalPx = cameraFocalPx(camera);
    const refOrig = cameraRefOrigin(camera);
    const isFly = camera.mode === 'fly';
    const nearClip = Math.max(camera.nearClip ?? 0.02, 0.012);

    const obsBytes = new ArrayBuffer(256);
    const f32 = new Float32Array(obsBytes);
    const u32 = new Uint32Array(obsBytes);

    f32.set([rCam[0] ?? 1, rCam[1] ?? 0, rCam[2] ?? 0, camera.width * 0.5], 0);
    f32.set([rCam[3] ?? 0, rCam[4] ?? 1, rCam[5] ?? 0, camera.height * 0.5], 4);
    f32.set([rCam[6] ?? 0, rCam[7] ?? 0, rCam[8] ?? 1, scalePx], 8);

    f32.set([rCam[0] ?? 1, rCam[3] ?? 0, rCam[6] ?? 0, refOrig[0] ?? 0], 12);
    f32.set([rCam[1] ?? 0, rCam[4] ?? 1, rCam[7] ?? 0, refOrig[1] ?? 0], 16);
    f32.set([rCam[2] ?? 0, rCam[5] ?? 0, rCam[8] ?? 1, refOrig[2] ?? 0], 20);

    f32.set([camera.width, camera.height, camera.persp, obs.displayPsfSigmaPx], 24);
    // flux_cfg: x = base_scale_256, y = flux_cut_eps, z = min_scale_3d, w = enable_dust
    f32.set([camera.baseScale256, 1e-3, 0.008, obs.enableDust ? 1.0 : 0.0], 28);
    // tile_cfg: x = tiles_x, y = tiles_y, z = num_tiles, w = max_tile_pairs
    f32.set([tilesX, tilesY, numTiles, MAX_TILE_PAIRS], 32);
    // k_ext_flags
    f32.set([compiledLut.kExt[0], compiledLut.kExt[1], compiledLut.kExt[2], obs.provenanceFilter], 36);
    // lens_cfg0
    f32.set(lensSky.lensCfg0, 40);
    // display_weights
    f32.set(
      [
        compiledLut.displayWeightsRgb[0],
        compiledLut.displayWeightsRgb[1],
        compiledLut.displayWeightsRgb[2],
        compiledLut.displayGain,
      ],
      44,
    );
    // reserved0: x = proj_mode, y = focal_px, z = near_clip, w = exposure_scale
    f32.set([isFly ? 1.0 : 0.0, focalPx, nearClip, obs.exposureScale], 48);
    // lens_cfg1
    f32.set(lensSky.lensCfg1, 52);
    // sky_cfg
    f32.set(lensSky.skyCfg, 56);
    // counts_pad: x = num_splats, y = galaxy_seed, z = present_mode, w = debug_mode
    const dbgMode = obs.presentMode === 1 ? (obs.shaderDebugMode ?? 0) : 0;
    u32.set([activeSlots >>> 0, params.seed >>> 0, obs.presentMode, dbgMode], 60);

    this.device.queue.writeBuffer(this.obsBuf, 0, obsBytes);
  }

  private rebuildModelIfNeeded(params: ProceduralGalaxyParams): void {
    const key = JSON.stringify(params);
    if (key === this.lastModelKey && this.currentData) return;

    const data = generateProceduralSplats(params);
    this.currentData = data;
    this.lastModelKey = key;
    this.modelRebuilds++;

    const { baseStars, baseCount } = this.starfield.setModel(
      key,
      data.structureCtx,
      data.resolvedStarLum1e6LsunR,
    );
    this.currentBaseStarCount = baseCount;
    const budgets = tierBudgets(params.qualityTier);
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

    // Zero entire splat & residual pools on rebuild so unoccupied child LOD slots never retain stale presets
    const zeroSplats = new Float32Array(new ArrayBuffer(totalSlots * RADIATIVE_SPLAT_3D_FLOATS * 4));
    zeroSplats.set(data.splats, 0);
    if (baseCount > 0) {
      zeroSplats.set(baseStars, macroAndLodSlots * RADIATIVE_SPLAT_3D_FLOATS);
    }
    const zeroRes = new Float32Array(new ArrayBuffer(totalSlots * SPLAT_RESIDUAL_FLOATS * 4));
    zeroRes.set(data.residuals, 0);
    this.device.queue.writeBuffer(this.splatsBuf!, 0, zeroSplats);
    this.device.queue.writeBuffer(this.residualsBuf!, 0, zeroRes);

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

  private encodeTileRadiativePasses(
    enc: GPUCommandEncoder,
    activeSlots: number,
    tilesX: number,
    tilesY: number,
    numTiles: number,
  ): void {
    const dev = this.device!;

    // Pass 1a: Clear tile counts & cursors
    const clearPass = enc.beginComputePass();
    clearPass.setPipeline(this.clearTilesPipe!);
    clearPass.setBindGroup(
      0,
      dev.createBindGroup({
        layout: this.clearTilesPipe!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf! } },
          { binding: 2, resource: { buffer: this.tileCountsBuf! } },
          { binding: 4, resource: { buffer: this.tileCapsBuf! } },
          { binding: 5, resource: { buffer: this.tileCursorsBuf! } },
        ],
      }),
    );
    clearPass.dispatchWorkgroups(Math.ceil(numTiles / 256));
    clearPass.end();

    // Pass 1b: 3DGRT ellipsoid setup, BandLutBuffer eval, frustum cull, and per-tile counting
    const cullPass = enc.beginComputePass();
    cullPass.setPipeline(this.cullCountPipe!);
    cullPass.setBindGroup(
      0,
      dev.createBindGroup({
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
        ],
      }),
    );
    cullPass.dispatchWorkgroups(Math.ceil(Math.max(activeSlots, 1) / 64));
    cullPass.end();

    // Pass 2: Single-workgroup exclusive prefix sum across tiles
    const prefPass = enc.beginComputePass();
    prefPass.setPipeline(this.prefixTilesPipe!);
    prefPass.setBindGroup(
      0,
      dev.createBindGroup({
        layout: this.prefixTilesPipe!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf! } },
          { binding: 2, resource: { buffer: this.tileCountsBuf! } },
          { binding: 3, resource: { buffer: this.tileOffsetsBuf! } },
          { binding: 4, resource: { buffer: this.tileCapsBuf! } },
          { binding: 5, resource: { buffer: this.tileCursorsBuf! } },
        ],
      }),
    );
    prefPass.dispatchWorkgroups(1);
    prefPass.end();

    // Pass 3: Atomic scatter into contiguous per-tile slices
    const scatPass = enc.beginComputePass();
    scatPass.setPipeline(this.scatterTilesPipe!);
    scatPass.setBindGroup(
      0,
      dev.createBindGroup({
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
      }),
    );
    scatPass.dispatchWorkgroups(Math.ceil(Math.max(activeSlots, 1) / 64));
    scatPass.end();

    // Pass 4: Deterministic workgroup-local Bitonic Sort per 16x16 tile
    const sortPass = enc.beginComputePass();
    sortPass.setPipeline(this.sortTilesPipe!);
    sortPass.setBindGroup(
      0,
      dev.createBindGroup({
        layout: this.sortTilesPipe!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf! } },
          { binding: 1, resource: { buffer: this.tileOffsetsBuf! } },
          { binding: 2, resource: { buffer: this.tileCursorsBuf! } },
          { binding: 3, resource: { buffer: this.tileCapsBuf! } },
          { binding: 4, resource: { buffer: this.tileEntriesBuf! } },
        ],
      }),
    );
    sortPass.dispatchWorkgroups(numTiles);
    sortPass.end();

    // Pass 5: 16x16 shared-memory front-to-back f32 3DGRT radiative integrator
    const rastPass = enc.beginComputePass();
    rastPass.setPipeline(this.rasterTilesPipe!);
    rastPass.setBindGroup(
      0,
      dev.createBindGroup({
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
        ],
      }),
    );
    rastPass.dispatchWorkgroups(tilesX, tilesY, 1);
    rastPass.end();
  }

  render(
    params: ProceduralGalaxyParams,
    camera: CameraState,
    obs: ObsState,
    collectDebug = false,
    showCritCaustics = false,
  ): FrameTelemetry {
    const t0 = performance.now();
    const w = Math.max(64, Math.floor(camera.width));
    const h = Math.max(64, Math.floor(camera.height));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    this.rebuildModelIfNeeded(params);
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
      };
    }

    const { tilesX, tilesY, numTiles } = this.ensureViewportBuffers(w, h);

    // 1. Evaluate L0 -> L2 4-ary macro hierarchy weights
    const tCpu0 = performance.now();
    const macroAndLodSlots = data.count + this.hierarchy.childPoolCapacity;
    const { tasks, stats } = this.hierarchy.update(camera, this.lodWeightsCpu, collectDebug);

    // 2. Enable persistent Level-0 galaxy resolved stars + update dynamic Level 1..5 camera octree
    const baseStarEnd = macroAndLodSlots + this.currentBaseStarCount;
    if (this.currentBaseStarCount > 0) {
      this.lodWeightsCpu.fill(1.0, macroAndLodSlots, baseStarEnd);
    }
    const sfStats = this.starfield.updateDynamicOctree(
      camera,
      this.dynamicStarsCpu,
      this.lodWeightsCpu,
      baseStarEnd,
      this.currentDynamicCap,
      collectDebug,
    );
    if (sfStats.dynamicPrimCount > 0) {
      this.device.queue.writeBuffer(
        this.splatsBuf!,
        baseStarEnd * RADIATIVE_SPLAT_3D_FLOATS * 4,
        this.dynamicStarsCpu.buffer,
        0,
        sfStats.dynamicPrimCount * RADIATIVE_SPLAT_3D_FLOATS * 4,
      );
    }

    const activeTotalSlots = baseStarEnd + sfStats.dynamicPrimCount;
    this.device.queue.writeBuffer(
      this.lodWeightsBuf!,
      0,
      this.lodWeightsCpu.buffer,
      0,
      activeTotalSlots * 4,
    );

    this.writeObsAndLutBuffers(
      params,
      camera,
      obs,
      activeTotalSlots,
      tilesX,
      tilesY,
      numTiles,
      showCritCaustics,
    );

    const enc = this.device.createCommandEncoder();

    // Pass 0: Synthesise newly split L1 -> L2 -> L3 tetrahedral children in causal level order
    // (separate compute pass per level guarantees L1 writes finish before L2 reads parent slots!)
    if (tasks.length > 0) {
      const sortedTasks = [...tasks].sort((a, b) => a.childLevel - b.childLevel);
      for (let i = 0; i < sortedTasks.length; i++) {
        const t = sortedTasks[i]!;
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
        sortedTasks.length * 16,
      );

      let startIdx = 0;
      let passSlot = 0;
      while (startIdx < sortedTasks.length && passSlot < MAX_LOD_PASSES) {
        const lvl = sortedTasks[startIdx]!.childLevel;
        let endIdx = startIdx + 1;
        while (endIdx < sortedTasks.length && sortedTasks[endIdx]!.childLevel === lvl) {
          endIdx++;
        }
        const lvlCount = endIdx - startIdx;
        const uniOffset = passSlot * 256;

        const lodUniBytes = new ArrayBuffer(32);
        new Uint32Array(lodUniBytes, 0, 4).set([
          params.seed >>> 0,
          lvlCount >>> 0,
          data.count >>> 0,
          this.hierarchy.childPoolCapacity >>> 0,
        ]);
        new Float32Array(lodUniBytes, 16, 4).set([this.hierarchy.etaSpread, startIdx, 0, 0]);
        this.device.queue.writeBuffer(this.lodUniformBuf!, uniOffset, lodUniBytes);

        const lPass = enc.beginComputePass();
        lPass.setPipeline(this.lodPipe);
        lPass.setBindGroup(
          0,
          this.device.createBindGroup({
            layout: this.lodPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.lodUniformBuf!, offset: uniOffset, size: 32 } },
              { binding: 1, resource: { buffer: this.spawnQueueBuf! } },
              { binding: 2, resource: { buffer: this.splatsBuf! } },
            ],
          }),
        );
        lPass.dispatchWorkgroups(Math.ceil(lvlCount / 64));
        lPass.end();

        startIdx = endIdx;
        passSlot++;
      }
    }

    const cpuMs = performance.now() - tCpu0;

    // Passes 1..5: Tile-binned, Bitonic-sorted, 16x16 shared-memory front-to-back f32 3DGRT rasteriser
    this.encodeTileRadiativePasses(enc, activeTotalSlots, tilesX, tilesY, numTiles);

    // Pass 6: Keeton NIE Lensing + 4-pi Cosmological Deep Field + MW Diffraction Spikes + Lupton HDR
    const cPass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    cPass.setPipeline(this.skyDisplayPipe);
    cPass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.skyDisplayPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf! } },
          { binding: 1, resource: { buffer: this.skyExtraBuf! } },
          { binding: 2, resource: { buffer: this.fgEmissionBuf! } },
          { binding: 3, resource: { buffer: this.fgTransBuf! } },
        ],
      }),
    );
    cPass.draw(3);
    cPass.end();

    this.device.queue.submit([enc.finish()]);

    const macroActive = stats.activeL0 + stats.activeL1 + stats.activeL2 + (stats.activeL3 ?? 0);
    return {
      backend: 'webgpu',
      baseSplatCount: data.count + this.currentBaseStarCount,
      activeSplatCount: macroActive + this.currentBaseStarCount + sfStats.dynamicPrimCount,
      hierarchy: stats,
      starfield: sfStats,
      modelRebuilds: this.modelRebuilds,
      cpuMs,
      frameMs: performance.now() - t0,
      hasFloat32Blendable: this.hasFloat32Blendable,
    };
  }

  /**
   * Canonical linear offscreen render + float32 GPU readback (`present_mode = 0`, pure `f32`
   * foreground radiative integration) for headless Playwright WebGPU <-> PyTorch parity tests.
   * Returns planar `(3, H, W)` float32 linear flux in `nMgy / px`.
   */
  async renderFixtureLinearReadback(fix: ParityFixtureInput, seed = 7): Promise<Float32Array> {
    if (!this.device || !this.cullCountPipe || !this.rasterTilesPipe || !this.skyLinearPipe) {
      throw new Error('WebGPU device not initialised for linear parity readback');
    }
    this.lastModelKey = '';
    this.lastLutKey = '';
    const w = Math.floor(fix.camera.width);
    const h = Math.floor(fix.camera.height);
    const { tilesX, tilesY, numTiles } = this.ensureViewportBuffers(w, h);
    this.ensureSplatBuffers(fix.numSplats);

    const splatCopy = new Uint8Array(new ArrayBuffer(fix.splatsBytes.byteLength));
    splatCopy.set(fix.splatsBytes);
    const resCopy = new Uint8Array(new ArrayBuffer(fix.residualsBytes.byteLength));
    resCopy.set(fix.residualsBytes);

    this.device.queue.writeBuffer(this.splatsBuf!, 0, splatCopy);
    this.device.queue.writeBuffer(this.residualsBuf!, 0, resCopy);
    const ones = new Float32Array(new ArrayBuffer(fix.numSplats * 4));
    ones.fill(1.0);
    this.device.queue.writeBuffer(this.lodWeightsBuf!, 0, ones);

    const dummyParams = { seed } as ProceduralGalaxyParams;
    const linearObs: ObsState = {
      ...fix.obs,
      presentMode: 0,
      displayPsfSigmaPx: 0,
      enableDeepField: false,
      enableMilkyWayStars: false,
      enableLensing: false,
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
    this.encodeTileRadiativePasses(enc, fix.numSplats, tilesX, tilesY, numTiles);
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
