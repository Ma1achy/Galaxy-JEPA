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
  private exp0112DebitBuf: GPUBuffer | null = null;''')
replace(renderer,'    this.skyExtraBuf = device.createBuffer({',
        '''    this.exp0112DebitBuf = device.createBuffer({
      size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.skyExtraBuf = device.createBuffer({''')
replace(renderer,'        { binding: 11, resource: { buffer: this.splatLightCacheBuf! } },',
        '''        { binding: 11, resource: { buffer: this.splatLightCacheBuf! } },
        { binding: 12, resource: { buffer: this.exp0112DebitBuf! } },''')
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
      debitFloats[12] = parentScale;
      debitFloats[13] = childScale;
      Object.assign(globalThis, { __exp0112Witness: {
        mode, slot, expectedFade, parentBudget, childrenBudget, debit: testedDebit,
        ownerAnchor: hits[0], dynStart, dynCount, ownedChildren,
        gpuParentScale: debitFloats[12], gpuChildScale: debitFloats[13],
      } });
    }
    this.device.queue.writeBuffer(this.exp0112DebitBuf!,0,debitBytes);
    const needsExtraScattering = stage === 'scene' && (obs.godRayStrength ?? 0.85) > 1e-3;""")
replace(raster,'const CHUNK_SIZE: u32 = 64u;',
        '''struct OwnerDebitWitness {
  ctrl: vec4<u32>,
  children_a: vec4<u32>,
  children_b: vec4<u32>,
  weights: vec4<f32>,
}

@group(0) @binding(12) var<uniform> u_debit: OwnerDebitWitness;

const CHUNK_SIZE: u32 = 64u;''')
replace(raster,'              accum_rgb = accum_rgb + trans_rgb * (fq_s.xyz * (env_s * s_mult));',
        '''              let debit_id = sh_kd_seed_idx[k].z;
              if (present_mode == 2u && u_debit.ctrl.x > 0u &&
                  (any(u_debit.children_a == vec4<u32>(debit_id)) ||
                   any(u_debit.children_b == vec4<u32>(debit_id)))) {
                accum_rgb = accum_rgb + trans_rgb * (fq_s.xyz * (env_s * s_mult)) * u_debit.weights.y;
              } else {
                accum_rgb = accum_rgb + trans_rgb * (fq_s.xyz * (env_s * s_mult));
              }''')
replace(raster,'              unres_fade = 1.0 - 0.94 * smoothstep(3.6, 5.8, log2_diam_px);',
        '''              unres_fade = select(1.0 - 0.94 * smoothstep(3.6, 5.8, log2_diam_px), u_debit.weights.x,
                present_mode == 2u && u_debit.ctrl.x > 0u && u_debit.ctrl.x != 2u && ksi.z == u_debit.ctrl.y);''')
for field in ('splatsBuf','lodWeightsBuf','projPrimsBuf','tileBoundsBuf'):
    path=root/renderer
    data=path.read_text()
    start=data.index('this.'+field+' = ')
    end=data.index('});',start)
    block=data[start:end]
    old='usage: GPUBufferUsage.STORAGE'
    assert block.count(old)==1,field
    path.write_text(data[:start]+block.replace(old,old+' | GPUBufferUsage.COPY_SRC')+data[end:])
