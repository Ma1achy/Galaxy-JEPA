import rngWgsl from '../rosse-core/rng.wgsl?raw';
import noiseWgsl from '../rosse-core/noise.wgsl?raw';
import splatTypesWgsl from '../shaders/photometric/splat-types.wgsl?raw';
import dustVolumeWgsl from '../shaders/photometric/dust-volume.wgsl?raw';
import splatLodWgsl from '../shaders/photometric/splat-lod.wgsl?raw';
import splatProjectWgsl from '../shaders/photometric/splat-project.wgsl?raw';
import splatDrawWgsl from '../shaders/photometric/splat-draw.wgsl?raw';
import radiativeComposeWgsl from '../shaders/photometric/radiative-compose.wgsl?raw';
import defaultsRaw from './procedural_defaults.json';
import {
  cameraFocalPx,
  cameraRefOrigin,
  cameraRotationMatrix,
  cameraScalePx,
  computeSharedViewDepthSlabs,
  type CameraState,
} from '../rosse-core/camera';
import {
  FourArySplatHierarchy,
  type HierarchyDebugSnapshot,
  type HierarchyStats,
} from './lod-cache';
import { generateProceduralSplats, type GeneratedSplatBuffers } from './procedural';
import { BAND_LUT_TOTAL_VEC4S, compileBandLut } from './spectra';
import {
  PROJECTED_SPLAT_2D_FLOATS,
  RADIATIVE_SPLAT_3D_FLOATS,
  SPLAT_RESIDUAL_FLOATS,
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

export interface FrameTelemetry {
  backend: 'webgpu' | 'canvas2d-fallback';
  baseSplatCount: number;
  activeSplatCount: number;
  hierarchy: HierarchyStats;
  modelRebuilds: number;
  cpuMs: number;
  frameMs: number;
  hasFloat32Blendable: boolean;
}

export interface ParityFixtureInput {
  splatsBytes: Uint8Array;
  residualsBytes: Uint8Array;
  dustPackedF16Bytes: Uint8Array; // (nz/4, ny, nx, 4) uint16 f16 raw bytes
  dustNx: number;
  dustNy: number;
  dustNz: number;
  dustBoundsXy: number;
  dustBoundsZ: number;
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

  // Compute & render pipelines
  private dustPipe: GPUComputePipeline | null = null;
  private lodPipe: GPUComputePipeline | null = null;
  private projPipe: GPUComputePipeline | null = null;
  private drawPipe: GPURenderPipeline | null = null;
  private composeDisplayPipe: GPURenderPipeline | null = null;
  private composeLinearPipe: GPURenderPipeline | null = null;

  // Persistent GPU buffers & textures
  private dustTex: GPUTexture | null = null;
  private dustTexDims = '';
  private dustSampler: GPUSampler | null = null;
  private slabTexs: GPUTexture[] = [];
  private slabSizeKey = '';

  private obsBuf: GPUBuffer | null = null;
  private dustUniformBuf: GPUBuffer | null = null;
  private bandLutBuf: GPUBuffer | null = null;
  private lodUniformBuf: GPUBuffer | null = null;
  private spawnQueueBuf: GPUBuffer | null = null;

  private splatsBuf: GPUBuffer | null = null;
  private residualsBuf: GPUBuffer | null = null;
  private lodWeightsBuf: GPUBuffer | null = null;
  private projBuf: GPUBuffer | null = null;
  private allocatedSplatSlots = 0;

  private readonly hierarchy: FourArySplatHierarchy;
  private lodWeightsCpu = new Float32Array(0);
  private spawnTasksWords = new Uint32Array(0);

  private lastModelKey = '';
  private currentData: GeneratedSplatBuffers | null = null;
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

    const device = await adapter.requestDevice({ requiredFeatures });
    this.device = device;
    device.lost.then(() => {
      this.device = null;
    });

    const ctx = this.canvas.getContext('webgpu');
    if (!ctx) return 'canvas2d-fallback';
    this.context = ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format: this.format, alphaMode: 'opaque' });

    this.dustPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: resolveShaderImports(dustVolumeWgsl) }),
        entryPoint: 'main',
      },
    });
    this.lodPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: resolveShaderImports(splatLodWgsl) }),
        entryPoint: 'main',
      },
    });
    this.projPipe = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: resolveShaderImports(splatProjectWgsl) }),
        entryPoint: 'main',
      },
    });

    const drawMod = device.createShaderModule({ code: resolveShaderImports(splatDrawWgsl) });
    const additiveTarget: GPUColorTargetState = {
      format: 'rgba16float',
      blend: {
        color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
      },
    };
    this.drawPipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: drawMod, entryPoint: 'vs_main' },
      fragment: {
        module: drawMod,
        entryPoint: 'fs_main',
        // 4 x rgba16float = 32 bytes/sample (Core WebGPU baseline limit)
        targets: [additiveTarget, additiveTarget, additiveTarget, additiveTarget],
      },
      primitive: { topology: 'triangle-strip' },
    });

    const compMod = device.createShaderModule({ code: resolveShaderImports(radiativeComposeWgsl) });
    this.composeDisplayPipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: compMod, entryPoint: 'vs_main' },
      fragment: { module: compMod, entryPoint: 'fs_main', targets: [{ format: this.format }] },
    });
    this.composeLinearPipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: compMod, entryPoint: 'vs_main' },
      fragment: { module: compMod, entryPoint: 'fs_main', targets: [{ format: 'rgba32float' }] },
    });

    this.dustSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });

    this.obsBuf = device.createBuffer({
      size: 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.dustUniformBuf = device.createBuffer({
      size: 80, // 5 x vec4<f32>
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.bandLutBuf = device.createBuffer({
      size: BAND_LUT_TOTAL_VEC4S * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.lodUniformBuf = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.spawnQueueBuf = device.createBuffer({
      size: Math.max(1024, this.hierarchy.maxSpawnsPerFrame) * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.ensureDustTexture(128, 128, 32);
    return 'webgpu';
  }

  private ensureDustTexture(nx: number, ny: number, nz: number): void {
    if (!this.device) return;
    const key = `${nx}x${ny}x${nz}`;
    if (this.dustTex && this.dustTexDims === key) return;
    this.dustTex?.destroy();
    this.dustTex = this.device.createTexture({
      size: [nx, ny, nz >> 2],
      dimension: '3d',
      format: 'rgba16float',
      usage:
        GPUTextureUsage.STORAGE_BINDING |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST,
    });
    this.dustTexDims = key;
  }

  private ensureSlabTextures(width: number, height: number): void {
    if (!this.device) return;
    const key = `${width}x${height}`;
    if (this.slabTexs.length === 4 && this.slabSizeKey === key) return;
    for (const t of this.slabTexs) t.destroy();
    this.slabTexs = [];
    for (let m = 0; m < 4; m++) {
      this.slabTexs.push(
        this.device.createTexture({
          size: [width, height],
          format: 'rgba16float',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        }),
      );
    }
    this.slabSizeKey = key;
  }

  private ensureSplatBuffers(totalSlots: number): void {
    if (!this.device) return;
    if (this.splatsBuf && this.allocatedSplatSlots >= totalSlots) return;
    const cap = Math.max(totalSlots, 2048);
    this.splatsBuf?.destroy();
    this.residualsBuf?.destroy();
    this.lodWeightsBuf?.destroy();
    this.projBuf?.destroy();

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
    this.projBuf = this.device.createBuffer({
      size: cap * PROJECTED_SPLAT_2D_FLOATS * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.lodWeightsCpu = new Float32Array(new ArrayBuffer(cap * 4));
    this.allocatedSplatSlots = cap;
  }

  private writeObsAndLutBuffers(
    camera: CameraState,
    obs: ObsState,
    activeSlots: number,
    dustBoundsXy: number,
    dustBoundsZ: number,
    dustNx: number,
    dustNz: number,
  ): void {
    if (!this.device || !this.obsBuf || !this.bandLutBuf) return;

    const compiledLut = compileBandLut(obs);
    this.device.queue.writeBuffer(this.bandLutBuf, 0, compiledLut.lut);

    const rCam = cameraRotationMatrix(camera);
    const scalePx = cameraScalePx(camera);
    const focalPx = cameraFocalPx(camera);
    const refOrig = cameraRefOrigin(camera);
    const isFly = camera.mode === 'fly';
    const nearClip = Math.max(camera.nearClip ?? 0.035, 0.02);
    const slabs = computeSharedViewDepthSlabs(camera, dustBoundsXy, dustBoundsZ);

    const obsBytes = new ArrayBuffer(256);
    const f32 = new Float32Array(obsBytes);
    const u32 = new Uint32Array(obsBytes);

    // cam_r0..2
    f32.set([rCam[0] ?? 1, rCam[1] ?? 0, rCam[2] ?? 0, camera.width * 0.5], 0);
    f32.set([rCam[3] ?? 0, rCam[4] ?? 1, rCam[5] ?? 0, camera.height * 0.5], 4);
    f32.set([rCam[6] ?? 0, rCam[7] ?? 0, rCam[8] ?? 1, scalePx], 8);
    // inv_cam_r0..2 = R_cam^T + ref_origin.xyz (panGal in Orbit, flyPos in Fly)
    f32.set([rCam[0] ?? 1, rCam[3] ?? 0, rCam[6] ?? 0, refOrig[0] ?? 0], 12);
    f32.set([rCam[1] ?? 0, rCam[4] ?? 1, rCam[7] ?? 0, refOrig[1] ?? 0], 16);
    f32.set([rCam[2] ?? 0, rCam[5] ?? 0, rCam[8] ?? 1, refOrig[2] ?? 0], 20);
    // screen_cfg
    f32.set([camera.width, camera.height, camera.persp, obs.displayPsfSigmaPx], 24);
    // flux_cfg
    f32.set([obs.exposureScale, 1e-3, 0.008, obs.enableDust ? 1.0 : 0.0], 28);
    // dust_bounds
    f32.set([dustBoundsXy, dustBoundsZ, dustNx, dustNz], 32);
    // k_ext_flags
    f32.set([compiledLut.kExt[0], compiledLut.kExt[1], compiledLut.kExt[2], obs.provenanceFilter], 36);
    // slab_z_bounds
    f32.set(slabs, 40);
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
    // reserved0: x = proj_mode (0=orbit, 1=pinhole_fly), y = focal_px, z = near_clip, w = 0
    f32.set([isFly ? 1.0 : 0.0, focalPx, nearClip, 0.0], 48);
    // counts_pad at offset 60 u32s (byte 240..255)
    const stepsPerSlab = Math.min(Math.max(Math.round(obs.dustStepsPerSlab ?? 10), 4), 24);
    const dbgMode = obs.presentMode === 1 ? (obs.shaderDebugMode ?? 0) : 0;
    u32.set([activeSlots >>> 0, stepsPerSlab, obs.presentMode, dbgMode], 60);

    this.device.queue.writeBuffer(this.obsBuf, 0, obsBytes);
  }

  private rebuildModelIfNeeded(params: ProceduralGalaxyParams): void {
    const key = JSON.stringify(params);
    if (key === this.lastModelKey && this.currentData) return;

    const data = generateProceduralSplats(params);
    this.currentData = data;
    this.lastModelKey = key;
    this.modelRebuilds++;

    if (!this.device) return;
    this.ensureDustTexture(128, 128, 32);
    const totalSlots = data.count + this.hierarchy.childPoolCapacity;
    this.ensureSplatBuffers(totalSlots);

    // Zero child residual slots once on resize/rebuild, upload base L0 splats & residuals
    const zeroRes = new Float32Array(new ArrayBuffer(totalSlots * SPLAT_RESIDUAL_FLOATS * 4));
    zeroRes.set(data.residuals, 0);
    this.device.queue.writeBuffer(this.splatsBuf!, 0, data.splats);
    this.device.queue.writeBuffer(this.residualsBuf!, 0, zeroRes);

    this.hierarchy.setBaseScene(
      data.splats,
      data.count,
      params.seed,
      defaultsRaw.hierarchy.brick_size,
    );

    // Dispatch 128 x 128 x 8 rgba16float 3D dust density grid build once on model change
    const armsEff = params.unrestricted ? params.arms : Math.min(params.arms, 6);
    const du = new Float32Array([
      params.dust,
      data.hRDust,
      data.hZDust,
      params.armStrength,
      armsEff,
      params.pitchDeg,
      params.bar,
      params.barLen,
      (params.barAngleDeg * Math.PI) / 180,
      0.45,
      params.scaffoldOnly ? 1.0 : 0.0,
      params.seed >>> 0,
      4.5,
      0.6,
      128.0,
      32.0,
      params.ring,
      data.ringREff,
      0.0,
      0.0,
    ]);
    this.device.queue.writeBuffer(this.dustUniformBuf!, 0, du);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.dustPipe!);
    pass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.dustPipe!.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.dustUniformBuf! } },
          { binding: 1, resource: this.dustTex!.createView() },
        ],
      }),
    );
    pass.dispatchWorkgroups(16, 16, 8);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  getHierarchy(): FourArySplatHierarchy {
    return this.hierarchy;
  }

  getDebugSnapshot(): HierarchyDebugSnapshot | null {
    return this.hierarchy.getDebugSnapshot();
  }

  render(
    params: ProceduralGalaxyParams,
    camera: CameraState,
    obs: ObsState,
    collectDebug = false,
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
      !this.projPipe ||
      !this.drawPipe ||
      !this.composeDisplayPipe
    ) {
      this.renderCanvas2DFallback(data, camera, obs);
      const dt = performance.now() - t0;
      return {
        backend: 'canvas2d-fallback',
        baseSplatCount: data.count,
        activeSplatCount: data.count,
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
        modelRebuilds: this.modelRebuilds,
        cpuMs: dt,
        frameMs: dt,
        hasFloat32Blendable: false,
      };
    }

    this.ensureSlabTextures(w, h);

    // Evaluate L0 -> L2/L3 4-ary hierarchy weights & newly spawned child blocks
    const tCpu0 = performance.now();
    const { tasks, activeTotalSlots, stats } = this.hierarchy.update(
      camera,
      this.lodWeightsCpu,
      collectDebug,
    );
    this.device.queue.writeBuffer(
      this.lodWeightsBuf!,
      0,
      this.lodWeightsCpu.buffer,
      0,
      activeTotalSlots * 4,
    );

    this.writeObsAndLutBuffers(camera, obs, activeTotalSlots, 4.5, 0.6, 128, 32);

    const enc = this.device.createCommandEncoder();

    // Optional Pass 0: Synthesise newly split L1/L2 tetrahedral children into unified splatsBuf
    if (tasks.length > 0) {
      for (let i = 0; i < tasks.length; i++) {
        const t = tasks[i]!;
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
        tasks.length * 16,
      );

      const lodUniBytes = new ArrayBuffer(32);
      new Uint32Array(lodUniBytes, 0, 4).set([
        params.seed >>> 0,
        tasks.length >>> 0,
        data.count >>> 0,
        this.hierarchy.childPoolCapacity >>> 0,
      ]);
      new Float32Array(lodUniBytes, 16, 4).set([this.hierarchy.etaSpread, 0, 0, 0]);
      this.device.queue.writeBuffer(this.lodUniformBuf!, 0, lodUniBytes);

      const lPass = enc.beginComputePass();
      lPass.setPipeline(this.lodPipe);
      lPass.setBindGroup(
        0,
        this.device.createBindGroup({
          layout: this.lodPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.lodUniformBuf! } },
            { binding: 1, resource: { buffer: this.spawnQueueBuf! } },
            { binding: 2, resource: { buffer: this.splatsBuf! } },
          ],
        }),
      );
      lPass.dispatchWorkgroups(Math.ceil(tasks.length / 64));
      lPass.end();
    }

    const cpuMs = performance.now() - tCpu0;

    // Pass 1: Project active L0..L2 splats + 4-slab view-depth erf weights
    const pPass = enc.beginComputePass();
    pPass.setPipeline(this.projPipe);
    pPass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.projPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf! } },
          { binding: 1, resource: { buffer: this.splatsBuf! } },
          { binding: 2, resource: { buffer: this.residualsBuf! } },
          { binding: 3, resource: { buffer: this.bandLutBuf! } },
          { binding: 4, resource: { buffer: this.lodWeightsBuf! } },
          { binding: 5, resource: { buffer: this.projBuf! } },
        ],
      }),
    );
    pPass.dispatchWorkgroups(Math.ceil(Math.max(activeTotalSlots, 1) / 64));
    pPass.end();

    // Pass 2: Single-pass 4-attachment rgba16float MRT additive splat rasterisation
    const dPass = enc.beginRenderPass({
      colorAttachments: this.slabTexs.map((tex) => ({
        view: tex.createView(),
        loadOp: 'clear' as const,
        storeOp: 'store' as const,
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      })),
    });
    dPass.setPipeline(this.drawPipe);
    dPass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.drawPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf! } },
          { binding: 1, resource: { buffer: this.projBuf! } },
        ],
      }),
    );
    dPass.draw(4, activeTotalSlots);
    dPass.end();

    // Pass 3: Per-pixel 3D dust raymarch + 4-slab homogeneous radiative transfer + presentation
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
    cPass.setPipeline(this.composeDisplayPipe);
    cPass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.composeDisplayPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf! } },
          { binding: 1, resource: this.slabTexs[0]!.createView() },
          { binding: 2, resource: this.slabTexs[1]!.createView() },
          { binding: 3, resource: this.slabTexs[2]!.createView() },
          { binding: 4, resource: this.slabTexs[3]!.createView() },
          { binding: 5, resource: this.dustTex!.createView() },
          { binding: 6, resource: this.dustSampler! },
        ],
      }),
    );
    cPass.draw(3);
    cPass.end();

    this.device.queue.submit([enc.finish()]);
    return {
      backend: 'webgpu',
      baseSplatCount: data.count,
      activeSplatCount: stats.activeL0 + stats.activeL1 + stats.activeL2 + (stats.activeL3 ?? 0),
      hierarchy: stats,
      modelRebuilds: this.modelRebuilds,
      cpuMs,
      frameMs: performance.now() - t0,
      hasFloat32Blendable: this.hasFloat32Blendable,
    };
  }

  /**
   * Canonical linear offscreen render + float32 GPU readback (`present_mode = 0`, `rgba32float`
   * output, `L0` weights = `1.0`) for automated headless Playwright WebGPU <-> PyTorch parity tests.
   * Returns planar `(3, H, W)` float32 linear flux in `nMgy / px`.
   */
  async renderFixtureLinearReadback(fix: ParityFixtureInput): Promise<Float32Array> {
    if (!this.device || !this.projPipe || !this.drawPipe || !this.composeLinearPipe) {
      throw new Error('WebGPU device not initialised for linear parity readback');
    }
    this.lastModelKey = ''; // invalidate interactive model cache after fixture upload
    const w = Math.floor(fix.camera.width);
    const h = Math.floor(fix.camera.height);
    this.ensureSlabTextures(w, h);
    this.ensureDustTexture(fix.dustNx, fix.dustNy, fix.dustNz);
    this.ensureSplatBuffers(fix.numSplats);

    const splatCopy = new Uint8Array(new ArrayBuffer(fix.splatsBytes.byteLength));
    splatCopy.set(fix.splatsBytes);
    const resCopy = new Uint8Array(new ArrayBuffer(fix.residualsBytes.byteLength));
    resCopy.set(fix.residualsBytes);
    const dustCopy = new Uint8Array(new ArrayBuffer(fix.dustPackedF16Bytes.byteLength));
    dustCopy.set(fix.dustPackedF16Bytes);

    this.device.queue.writeBuffer(this.splatsBuf!, 0, splatCopy);
    this.device.queue.writeBuffer(this.residualsBuf!, 0, resCopy);
    const ones = new Float32Array(new ArrayBuffer(fix.numSplats * 4));
    ones.fill(1.0);
    this.device.queue.writeBuffer(this.lodWeightsBuf!, 0, ones);

    this.device.queue.writeTexture(
      { texture: this.dustTex! },
      dustCopy,
      { bytesPerRow: fix.dustNx * 8, rowsPerImage: fix.dustNy },
      [fix.dustNx, fix.dustNy, fix.dustNz >> 2],
    );

    const linearObs: ObsState = { ...fix.obs, presentMode: 0, displayPsfSigmaPx: 0 };
    this.writeObsAndLutBuffers(
      fix.camera,
      linearObs,
      fix.numSplats,
      fix.dustBoundsXy,
      fix.dustBoundsZ,
      fix.dustNx,
      fix.dustNz,
    );

    const outTex = this.device.createTexture({
      size: [w, h],
      format: 'rgba32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const bytesPerRow = Math.ceil((w * 16) / 256) * 256;
    const readBuf = this.device.createBuffer({
      size: bytesPerRow * h,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const enc = this.device.createCommandEncoder();

    const pPass = enc.beginComputePass();
    pPass.setPipeline(this.projPipe);
    pPass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.projPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf! } },
          { binding: 1, resource: { buffer: this.splatsBuf! } },
          { binding: 2, resource: { buffer: this.residualsBuf! } },
          { binding: 3, resource: { buffer: this.bandLutBuf! } },
          { binding: 4, resource: { buffer: this.lodWeightsBuf! } },
          { binding: 5, resource: { buffer: this.projBuf! } },
        ],
      }),
    );
    pPass.dispatchWorkgroups(Math.ceil(Math.max(fix.numSplats, 1) / 64));
    pPass.end();

    const dPass = enc.beginRenderPass({
      colorAttachments: this.slabTexs.map((tex) => ({
        view: tex.createView(),
        loadOp: 'clear' as const,
        storeOp: 'store' as const,
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      })),
    });
    dPass.setPipeline(this.drawPipe);
    dPass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.drawPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf! } },
          { binding: 1, resource: { buffer: this.projBuf! } },
        ],
      }),
    );
    dPass.draw(4, fix.numSplats);
    dPass.end();

    const cPass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: outTex.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    cPass.setPipeline(this.composeLinearPipe);
    cPass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.composeLinearPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf! } },
          { binding: 1, resource: this.slabTexs[0]!.createView() },
          { binding: 2, resource: this.slabTexs[1]!.createView() },
          { binding: 3, resource: this.slabTexs[2]!.createView() },
          { binding: 4, resource: this.slabTexs[3]!.createView() },
          { binding: 5, resource: this.dustTex!.createView() },
          { binding: 6, resource: this.dustSampler! },
        ],
      }),
    );
    cPass.draw(3);
    cPass.end();

    enc.copyTextureToBuffer({ texture: outTex }, { buffer: readBuf, bytesPerRow, rowsPerImage: h }, [
      w,
      h,
      1,
    ]);
    this.device.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const mapped = new Float32Array(readBuf.getMappedRange());
    const planar = new Float32Array(3 * h * w);
    const floatsPerRow = bytesPerRow / 4;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const srcOff = y * floatsPerRow + x * 4;
        const dstIdx = y * w + x;
        planar[0 * h * w + dstIdx] = mapped[srcOff + 0] ?? 0;
        planar[1 * h * w + dstIdx] = mapped[srcOff + 1] ?? 0;
        planar[2 * h * w + dstIdx] = mapped[srcOff + 2] ?? 0;
      }
    }
    readBuf.unmap();
    readBuf.destroy();
    outTex.destroy();
    return planar;
  }

  private renderCanvas2DFallback(data: GeneratedSplatBuffers, camera: CameraState, _obs: ObsState): void {
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#03050a';
    ctx.fillRect(0, 0, camera.width, camera.height);
    ctx.globalCompositeOperation = 'lighter';
    const rCam = cameraRotationMatrix(camera);
    const scalePx = cameraScalePx(camera);
    for (let i = 0; i < data.count; i += 2) {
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
