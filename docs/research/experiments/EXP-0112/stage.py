"""Attach the archived-renderer private selected-owner debit experiment."""
from pathlib import Path

root=Path(__file__).resolve().parent/'probe/web/src'
def replace(file,old,new):
    path=root/file
    text=path.read_text()
    assert text.count(old)==1,(file,old)
    path.write_text(text.replace(old,new))

renderer='photometric/renderer.ts'
raster='shaders/photometric/tile-radiative-raster.wgsl'
replace(renderer,'  private rasterBg: GPUBindGroup | null = null;',
        '''  private rasterBg: GPUBindGroup | null = null;
  private exp0112DebitBuf: GPUBuffer | null = null;
  private exp0112DebitPipeline: GPUComputePipeline | null = null;''')
replace(renderer,'    this.skyExtraBuf = device.createBuffer({',
        '''    this.exp0112DebitBuf = device.createBuffer({
      size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.skyExtraBuf = device.createBuffer({''')
replace(renderer,"    const needsExtraScattering = stage === 'scene' && (obs.godRayStrength ?? 0.85) > 1e-3;",
        """    const experiment = (globalThis as typeof globalThis & {
      __exp0112Configuration?: { mode: number; slot: number; expectedFade: number };
    }).__exp0112Configuration;
    const debitBytes = new ArrayBuffer(64);
    const debitWords = new Uint32Array(debitBytes);
    const debitFloats = new Float32Array(debitBytes);
    debitWords.fill(0xffffffff, 4, 12);
    if (stage === 'raster' && experiment) {
      const { mode, slot, expectedFade } = experiment;
      const stride = RADIATIVE_SPLAT_3D_FLOATS;
      const origin = slot * stride;
      const pos = data.splats.subarray(origin, origin + 3);
      const hits = data.structureCtx.anchors.flatMap((anc, i) =>
        anc.kind === 1 && anc.x === pos[0] && anc.y === pos[1] && anc.z === pos[2] ? [i] : []);
      if (hits.length !== 1 || ![3364, 3892].includes(slot) || this.lodWeightsCpu[slot] !== 1 ||
          data.splats[origin + 7] !== 0 || data.residuals.some(x => x !== 0)) {
        throw new Error('EXP-0112 requires a single unmodified continuum-only donor');
      }
      const dynStart = macroAndLodSlots + this.currentBaseStarCount;
      const dynCount = activeTotalSlots - dynStart;
      if (dynCount < 1) throw new Error('Missing scheduled near-view prefix');
      const sourceOwners = this.starfield.auditOwners;
      const continuum = (logAmp: number) => Math.log1p(Math.exp(logAmp));
      const parentBudget = continuum(data.splats[origin+12]!);
      const ownedChildren: Array<{ id: number; index: number; weight: number; logAmp: number;
        luminosity: number; populationWord: number; seedId: number }> = [];
      for (let i = 0; i < dynCount; i++) {
        const w = this.lodWeightsCpu[dynStart+i]!;
        if (sourceOwners[i] !== hits[0] || w <= 1e-6) continue;
        const logAmp = this.dynamicStarsCpu[stride*i+12]!;
        const raw = new Uint32Array(this.dynamicStarsCpu.buffer, this.dynamicStarsCpu.byteOffset + stride*i*4, stride);
        if (((raw[3]! >>> 20) & 7) !== 4 || this.dynamicStarsCpu[stride*i+7] !== 0) {
          throw new Error('Non-continuum or non-point child cannot use this selected-source witness');
        }
        ownedChildren.push({ id: dynStart+i, index: i, weight: w, logAmp,
          luminosity: w*continuum(logAmp), populationWord: raw[3]!, seedId: raw[15]! });
      }
      if (ownedChildren.length > 8) throw new Error('Too many selected children for EXP-0112');
      const childrenBudget = ownedChildren.reduce((sum, child) => sum+child.luminosity, 0);
      const debit = Math.min(childrenBudget, (1-expectedFade)*parentBudget);
      const testedDebit = mode === 5 ? .5*debit : debit;
      const parentScale = mode === 1 ? 0 : mode === 2 ? expectedFade : mode === 3 ? 1 :
        1-testedDebit/parentBudget;
      const childScale = mode <= 3 ? 0 : childrenBudget > 0 ? testedDebit/childrenBudget : 0;
      debitWords[0] = mode;
      debitWords[1] = slot;
      for (let i = 0; i < ownedChildren.length; i++) debitWords[4+i] = ownedChildren[i]!.id;
      debitFloats[12] = mode === 2 ? 1 : parentScale / expectedFade;
      debitFloats[13] = childScale;
      Object.assign(globalThis, { __exp0112Witness: {
        mode, slot, expectedFade, parentBudget, childrenBudget, debit: testedDebit,
        ownerAnchor: hits[0], dynStart, dynCount, ownedChildren,
        gpuParentScale: mode === 2 ? expectedFade : debitFloats[12]! * expectedFade,
        gpuProjectedParentMultiplier: debitFloats[12], gpuChildScale: debitFloats[13],
      } });
    }
    this.device.queue.writeBuffer(this.exp0112DebitBuf!,0,debitBytes);
    const needsExtraScattering = stage === 'scene' && (obs.godRayStrength ?? 0.85) > 1e-3;""")
replace(renderer, '    this.rasterTilesPipe = device.createComputePipeline({',
        '''    this.exp0112DebitPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { entryPoint: 'main', module: device.createShaderModule({
        code: `
struct OwnerDebitWitness {
  ctrl: vec4<u32>,
  children_a: vec4<u32>,
  children_b: vec4<u32>,
  weights: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u_debit: OwnerDebitWitness;
@group(0) @binding(1) var<storage, read_write> pr: array<vec4<u32>>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i > 8u) { return; }
  var id = u_debit.ctrl.y;
  var factor = u_debit.weights.x;
  if (i > 0u) {
    if (i <= 4u) { id = u_debit.children_a[i-1u]; }
    else { id = u_debit.children_b[i-5u]; }
    factor = u_debit.weights.y;
  }
  if (id == 0xffffffffu || factor == 1.0) { return; }
  let at = id * 5u + 4u;
  let packed = pr[at];
  pr[at] = vec4<u32>(bitcast<vec3<u32>>(bitcast<vec3<f32>>(packed.xyz) * factor), packed.w);
}
        `,
      }) },
    });
    this.rasterTilesPipe = device.createComputePipeline({''')
replace(renderer, '''    runAutoExposure = false,
    recordTimestamps = false,
  ): number {''',
        '''    runAutoExposure = false,
    recordTimestamps = false,
    runDebit = false,
  ): number {''')
replace(renderer, '    // Pass 5 (slot 12): 16x16 shared-memory front-to-back f32 3DGRT volumetric radiative integrator',
        '''    if (runDebit) {
      const pass = enc.beginComputePass();
      const pipe = this.exp0112DebitPipeline!;
      pass.setPipeline(pipe);
      pass.setBindGroup(0, this.device!.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.exp0112DebitBuf! } },
          { binding: 1, resource: { buffer: this.projPrimsBuf! } },
        ],
      }));
      pass.dispatchWorkgroups(1);
      pass.end();
    }

    // Pass 5 (slot 12): 16x16 shared-memory front-to-back f32 3DGRT volumetric radiative integrator''')
replace(renderer, '''      godRaysWanted,
      false,
      false,
    );''',
        '''      godRaysWanted,
      false,
      false,
      false,
      stage === 'raster' && Boolean(experiment?.mode),
    );''')
for field in ('splatsBuf','lodWeightsBuf','projPrimsBuf','tileBoundsBuf'):
    path=root/renderer
    data=path.read_text()
    start=data.index('this.'+field+' = ')
    end=data.index('});',start)
    block=data[start:end]
    old='usage: GPUBufferUsage.STORAGE'
    assert block.count(old)==1,field
    path.write_text(data[:start]+block.replace(old,old+' | GPUBufferUsage.COPY_SRC')+data[end:])
