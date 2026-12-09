import splatTypesWgsl from '../shaders/photometric/splat-types.wgsl?raw';
import dustVolumeWgsl from '../shaders/photometric/dust-volume.wgsl?raw';
import splatProjectWgsl from '../shaders/photometric/splat-project.wgsl?raw';
import splatDrawWgsl from '../shaders/photometric/splat-draw.wgsl?raw';
import sdssTonemapWgsl from '../shaders/photometric/sdss-tonemap.wgsl?raw';
import { cameraRotationMatrix, cameraScalePx, type CameraState } from '../rosse-core/camera';
import { generateProceduralSplats, type GeneratedSplatBuffers } from './procedural';
import { compileObsSpectralMatrices } from './spectra';
import {
  PROJECTED_SPLAT_2D_FLOATS,
  RADIATIVE_SPLAT_3D_FLOATS,
  type ObsState,
  type ProceduralGalaxyParams,
} from './types';

function inlineTypes(src: string): string {
  return src.replace(/^\/\/\s*#import\s+\.\/splat-types\.wgsl\s*$/gm, splatTypesWgsl);
}

export interface FrameTelemetry {
  backend: 'webgpu' | 'canvas2d-fallback';
  splatCount: number;
  modelRebuilds: number;
  frameMs: number;
  hasFloat32Blendable: boolean;
}

export class PhotometricGalaxyRenderer {
  private canvas: HTMLCanvasElement;
  private device: GPUDevice | null = null;
  private context: GPUCanvasContext | null = null;
  private format: GPUTextureFormat = 'bgra8unorm';
  private hasFloat32Blendable = false;

  // Pipelines
  private dustPipe: GPUComputePipeline | null = null;
  private projPipe: GPUComputePipeline | null = null;
  private drawPipe: GPURenderPipeline | null = null;
  private tonePipe: GPURenderPipeline | null = null;

  // Persistent GPU resources (3-tier cache: model vs view vs present)
  private dustTex: GPUTexture | null = null;
  private dustSampler: GPUSampler | null = null;
  private hdrTex: GPUTexture | null = null;
  private hdrSampler: GPUSampler | null = null;
  private obsBuf: GPUBuffer | null = null;
  private dustUniformBuf: GPUBuffer | null = null;
  private splatsBuf: GPUBuffer | null = null;
  private residualsBuf: GPUBuffer | null = null;
  private projBuf: GPUBuffer | null = null;

  private lastModelKey = '';
  private currentData: GeneratedSplatBuffers | null = null;
  private modelRebuilds = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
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
      compute: { module: device.createShaderModule({ code: dustVolumeWgsl }), entryPoint: 'main' },
    });
    this.projPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: inlineTypes(splatProjectWgsl) }), entryPoint: 'main' },
    });

    const drawMod = device.createShaderModule({ code: inlineTypes(splatDrawWgsl) });
    this.drawPipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: drawMod, entryPoint: 'vs_main' },
      fragment: {
        module: drawMod,
        entryPoint: 'fs_main',
        targets: [
          {
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-strip' },
    });

    const toneMod = device.createShaderModule({ code: inlineTypes(sdssTonemapWgsl) });
    this.tonePipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: toneMod, entryPoint: 'vs_main' },
      fragment: { module: toneMod, entryPoint: 'fs_main', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
    });

    // 1 MB Core-WebGPU 128 x 128 x 8 rgba16float 4-Z-packed 3D dust volume
    this.dustTex = device.createTexture({
      size: [128, 128, 8],
      dimension: '3d',
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.dustSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.hdrSampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.obsBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.dustUniformBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.ensureHdrTarget(this.canvas.width, this.canvas.height);

    return 'webgpu';
  }

  private ensureHdrTarget(width: number, height: number): void {
    if (!this.device) return;
    if (this.hdrTex && this.hdrTex.width === width && this.hdrTex.height === height) return;
    this.hdrTex?.destroy();
    this.hdrTex = this.device.createTexture({
      size: [Math.max(1, width), Math.max(1, height)],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
  }

  private rebuildModelIfDirty(params: ProceduralGalaxyParams): void {
    const key = JSON.stringify(params);
    if (key === this.lastModelKey && this.currentData) return;
    this.lastModelKey = key;
    this.currentData = generateProceduralSplats(params);
    this.modelRebuilds++;

    const device = this.device;
    if (!device || !this.dustPipe || !this.dustTex || !this.dustUniformBuf) return;

    this.splatsBuf?.destroy();
    this.residualsBuf?.destroy();
    this.projBuf?.destroy();

    const n = this.currentData.count;
    this.splatsBuf = device.createBuffer({
      size: Math.max(64, n * RADIATIVE_SPLAT_3D_FLOATS * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.residualsBuf = device.createBuffer({
      size: Math.max(64, n * RADIATIVE_SPLAT_3D_FLOATS * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.projBuf = device.createBuffer({
      size: Math.max(48, n * PROJECTED_SPLAT_2D_FLOATS * 4),
      usage: GPUBufferUsage.STORAGE,
    });

    device.queue.writeBuffer(this.splatsBuf, 0, this.currentData.splats.buffer);
    device.queue.writeBuffer(this.residualsBuf, 0, this.currentData.residuals.buffer);

    // Rebuild 1 MB 4-Z-packed 3D dust density volume once on model edit
    const dustU = new Float32Array([
      params.dust,
      1.4,
      Math.max(0.04, 0.45 * params.thick),
      params.armStrength,
      params.unrestricted ? params.arms : Math.min(params.arms, 6),
      params.pitchDeg,
      params.bar,
      params.barLen,
      (params.barAngleDeg * Math.PI) / 180,
      0.25,
      params.scaffoldOnly ? 1 : 0,
      0,
      4.5,
      0.6,
      128,
      32,
    ]);
    device.queue.writeBuffer(this.dustUniformBuf, 0, dustU.buffer);

    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.dustPipe);
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: this.dustPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.dustUniformBuf } },
          { binding: 1, resource: this.dustTex.createView() },
        ],
      }),
    );
    pass.dispatchWorkgroups(128 / 8, 128 / 8, 8);
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  render(params: ProceduralGalaxyParams, camera: CameraState, obs: ObsState): FrameTelemetry {
    const t0 = performance.now();
    this.rebuildModelIfDirty(params);
    const data = this.currentData!;

    if (!this.device || !this.context || !this.projPipe || !this.drawPipe || !this.tonePipe || !this.obsBuf || !this.splatsBuf || !this.residualsBuf || !this.projBuf || !this.dustTex || !this.dustSampler || !this.hdrSampler) {
      this.renderCanvas2DFallback(data, camera, obs);
      return {
        backend: 'canvas2d-fallback',
        splatCount: data.count,
        modelRebuilds: this.modelRebuilds,
        frameMs: performance.now() - t0,
        hasFloat32Blendable: false,
      };
    }

    this.ensureHdrTarget(camera.width, camera.height);
    const rCam = cameraRotationMatrix(camera);
    const spec = compileObsSpectralMatrices(obs);
    const obsBytes = new ArrayBuffer(256);
    const f32 = new Float32Array(obsBytes);
    const u32 = new Uint32Array(obsBytes);

    f32.set([rCam[0] ?? 1, rCam[1] ?? 0, rCam[2] ?? 0, camera.width * 0.5], 0);
    f32.set([rCam[3] ?? 0, rCam[4] ?? 1, rCam[5] ?? 0, camera.height * 0.5], 4);
    f32.set([rCam[6] ?? 0, rCam[7] ?? 0, rCam[8] ?? 1, cameraScalePx(camera)], 8);
    f32.set([camera.width, camera.height, camera.persp, obs.psfSigmaPx], 12);
    f32.set([obs.exposureScale, 1e-3, 0.008, obs.enableDust ? 1 : 0], 16);
    f32.set([4.5, 0.6, 128, 32], 20);
    f32.set([spec.kExt[0], spec.kExt[1], spec.kExt[2], obs.provenanceFilter], 24);
    f32.set([spec.starMeanRgb[0], spec.starMeanRgb[1], spec.starMeanRgb[2], 0], 28);
    f32.set(spec.starPcaR, 32);
    f32.set(spec.starPcaG, 36);
    f32.set(spec.starPcaB, 40);
    f32.set([spec.nebRgb[0], spec.nebRgb[1], spec.nebRgb[2], 0], 44);
    f32.set(spec.dustMatR, 48);
    f32.set(spec.dustMatG, 52);
    f32.set(spec.dustMatB, 56);
    u32.set([data.count, 32, 0, obs.spikeMode], 60);

    this.device.queue.writeBuffer(this.obsBuf, 0, obsBytes);

    const enc = this.device.createCommandEncoder();

    // Pass 1: Project 3D Gaussians + AABB-clipped 3D dust raymarch
    const pPass = enc.beginComputePass();
    pPass.setPipeline(this.projPipe);
    pPass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.projPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf } },
          { binding: 1, resource: { buffer: this.splatsBuf } },
          { binding: 2, resource: { buffer: this.residualsBuf } },
          { binding: 3, resource: { buffer: this.projBuf } },
          { binding: 4, resource: this.dustTex.createView() },
          { binding: 5, resource: this.dustSampler },
        ],
      }),
    );
    pPass.dispatchWorkgroups(Math.ceil(data.count / 64));
    pPass.end();

    // Pass 2: Hardware additive Gaussian splat rasterisation into rgba16float HDR target
    const dPass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.hdrTex!.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    dPass.setPipeline(this.drawPipe);
    dPass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.drawPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf } },
          { binding: 1, resource: { buffer: this.projBuf } },
        ],
      }),
    );
    dPass.draw(4, data.count);
    dPass.end();

    // Pass 3: FP32 un-scale + calibrated Lupton asinh(4 F_c) tone-map + optional diffraction spikes
    const tPass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    tPass.setPipeline(this.tonePipe);
    tPass.setBindGroup(
      0,
      this.device.createBindGroup({
        layout: this.tonePipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.obsBuf } },
          { binding: 1, resource: this.hdrTex!.createView() },
          { binding: 2, resource: this.hdrSampler },
        ],
      }),
    );
    tPass.draw(3);
    tPass.end();

    this.device.queue.submit([enc.finish()]);
    return {
      backend: 'webgpu',
      splatCount: data.count,
      modelRebuilds: this.modelRebuilds,
      frameMs: performance.now() - t0,
      hasFloat32Blendable: this.hasFloat32Blendable,
    };
  }

  /** Lightweight procedural Canvas2D fallback for browsers without WebGPU. */
  private renderCanvas2DFallback(data: GeneratedSplatBuffers, camera: CameraState, obs: ObsState): void {
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#03050a';
    ctx.fillRect(0, 0, camera.width, camera.height);
    ctx.globalCompositeOperation = 'lighter';
    const rCam = cameraRotationMatrix(camera);
    const scalePx = cameraScalePx(camera);
    const spec = compileObsSpectralMatrices(obs);
    for (let i = 0; i < data.count; i += 2) {
      const o = i * RADIATIVE_SPLAT_3D_FLOATS;
      const x = data.splats[o] ?? 0;
      const y = data.splats[o + 1] ?? 0;
      const z = data.splats[o + 2] ?? 0;
      const vx = (rCam[0] ?? 1) * x + (rCam[1] ?? 0) * y + (rCam[2] ?? 0) * z;
      const vy = (rCam[3] ?? 0) * x + (rCam[4] ?? 1) * y + (rCam[5] ?? 0) * z;
      const sx = camera.width * 0.5 + vx * scalePx;
      const sy = camera.height * 0.5 + vy * scalePx;
      const rad = Math.max(1.5, (data.splats[o + 4] ?? 0.1) * scalePx * 0.8);
      const r = Math.min(255, Math.round(spec.starMeanRgb[0] * 180 + 40));
      const g = Math.min(255, Math.round(spec.starMeanRgb[1] * 180 + 40));
      const b = Math.min(255, Math.round(spec.starMeanRgb[2] * 180 + 40));
      ctx.fillStyle = `rgba(${r},${g},${b},0.06)`;
      ctx.beginPath();
      ctx.arc(sx, sy, rad, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalCompositeOperation = 'source-over';
  }
}
