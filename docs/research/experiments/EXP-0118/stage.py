"""Enable per-frame owners and stage an after-sort band witness without editing stock shaders."""
from pathlib import Path

root=Path(__file__).resolve().parent/'probe/web/src'
file=root/'photometric/renderer.ts'
text=file.read_text()
def patch(before,after):
    global text
    assert text.count(before)==1,before
    text=text.replace(before,after)

patch('this.starfield = new CameraStarfieldRefiner();','this.starfield = new CameraStarfieldRefiner(true);')
patch('  private rasterBg: GPUBindGroup | null = null;',
      '''  private rasterBg: GPUBindGroup | null = null;
  private exp0118Params: GPUBuffer | null = null;
  private exp0118Pipeline: GPUComputePipeline | null = null;''')
patch('    this.skyExtraBuf = device.createBuffer({',
      '''    this.exp0118Params = device.createBuffer({
      size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.skyExtraBuf = device.createBuffer({''')
patch('''    let activeTotalSlots = macroAndLodSlots;
    for (let warm = 0; warm < 3; warm++) {''',
      '''    let activeTotalSlots = macroAndLodSlots;
    const exp0118Owners = new Int32Array(this.currentDynamicCap).fill(-1);
    for (let warm = 0; warm < 3; warm++) {''')
patch('''        this.currentDynamicCap,
        false,
      );
      if (sfStats.dynamicPrimCount > 0''',
      '''        this.currentDynamicCap,
        false,
        0,
        exp0118Owners,
      );
      if (sfStats.dynamicPrimCount > 0''')
patch("    const needsExtraScattering = stage === 'scene' && (obs.godRayStrength ?? 0.85) > 1e-3;",
      """    const config = (globalThis as typeof globalThis & {
      __exp0118Configuration?: { mode: number; root: number; expectedFade: number };
    }).__exp0118Configuration;
    const scratch = new ArrayBuffer(64);
    const words = new Uint32Array(scratch);
    const floats = new Float32Array(scratch);
    words.fill(0xffffffff,4,12);
    if (stage === 'raster' && config) {
      const { mode, root, expectedFade } = config;
      const stride = RADIATIVE_SPLAT_3D_FLOATS;
      const start = root*stride;
      const owner = data.structureCtx.anchors.findIndex(a => a.kind === 1 && a.macroRootSlot === root);
      const anchor = data.structureCtx.anchors[owner];
      const sameCentre = anchor && [anchor.x,anchor.y,anchor.z].every((x,i)=>data.splats[start+i]===x);
      if (root !== 3418 || !sameCentre || owner < 0 || this.lodWeightsCpu[root] !== 1 ||
          data.splats[start+7]! <= 0 || data.residuals.some(x=>x!==0)) {
        throw new Error('EXP-0118 requires the linked nebular root with unit LOD and zero source residuals');
      }
      const dynStart = macroAndLodSlots + this.currentBaseStarCount;
      const dynCount = activeTotalSlots - dynStart;
      const dynamicWords = new Uint32Array(this.dynamicStarsCpu.buffer,this.dynamicStarsCpu.byteOffset);
      const amp = (x: number) => Math.log1p(Math.exp(x));
      const parentLr = amp(data.splats[start+12]!);
      const children: Array<{ index: number; slot: number; weight: number; Lr: number;
        populationWord: number; seedId: number }> = [];
      for (let i=0;i<dynCount;i++) {
        const weight=this.lodWeightsCpu[dynStart+i]!;
        if (exp0118Owners[i] !== owner || weight<=1e-6) continue;
        const j=i*stride;
        if ((dynamicWords[j+3]!>>>20&7)!==4 || this.dynamicStarsCpu[j+7]!==0) {
          throw new Error('Selected owner has an invalid active child');
        }
        children.push({index:i,slot:dynStart+i,weight,Lr:weight*amp(this.dynamicStarsCpu[j+12]!),
          populationWord:dynamicWords[j+3]!,seedId:dynamicWords[j+15]!});
      }
      if (children.length>8 || dynCount===0) throw new Error('Missing or excessive near dynamic prefix');
      const C = children.reduce((s,x)=>s+x.Lr,0);
      const D = Math.min(C,(1.-expectedFade)*parentLr);
      words[0]=mode;
      words[1]=root;
      for(let i=0;i<children.length;i++)words[4+i]=children[i]!.slot;
      floats[12]= mode===5 ? 1/expectedFade : (1-D/parentLr)/expectedFade;
      floats[13]=C>0 ? D/C : 0;
      floats[14]=1/expectedFade;
      Object.assign(globalThis,{__exp0118Witness:{
        owner,root,mode,dynStart,dynCount,parentLr,ownedLr:C,debit:D,children,
        fNeb:data.splats[start+7],expectedFade,projectedContinuumMultiplier:floats[12],
        projectedNebularMultiplier:floats[14],childMultiplier:floats[13],
        rootBytes:new Uint8Array(data.splats.buffer,data.splats.byteOffset,data.splats.byteLength),
        ownersBytes:new Uint8Array(exp0118Owners.buffer,0,dynCount*4),
      }});
    }
    this.device.queue.writeBuffer(this.exp0118Params!,0,scratch);
    const needsExtraScattering = stage === 'scene' && (obs.godRayStrength ?? 0.85) > 1e-3;""")
cull=(root/'shaders/photometric/tile-cull-count.wgsl').read_text()
header=cull[cull.index('const BAND_LUT_HEADER_VEC4S'):cull.index('fn eval_band_lut(')]
stellar=cull[cull.index('  let ia = find_interval(u_vec.x, 5u, 22u);'):cull.index('  return amp * (sc + f_neb * sn);')]
compute='''
struct ProbeParameters {
  control: vec4<u32>,
  kids_a: vec4<u32>,
  kids_b: vec4<u32>,
  factors: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u: ProbeParameters;
@group(0) @binding(1) var<storage, read_write> projected: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> packed: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> band_lut: array<vec4<f32>>;
'''+header+'''
struct SpectralTerms { continuum: vec3<f32>, nebular: vec3<f32>, }
fn terms(u_vec: vec2<f32>, dust_or_neb:f32) -> SpectralTerms {
'''+stellar+'''
  return SpectralTerms(sc, f_neb*sn);
}
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x;
  let mode=u.control.x;
  if(i>8u || mode==0u){return;}
  var id=u.control.y;
  var factor=vec3<f32>(1.0);
  if(i==0u){
    if(mode==1u){factor=vec3<f32>(0.0);}
    if(mode==3u || mode==4u || mode==6u){
      let scores=unpack2x16float(bitcast<u32>(packed[id*4u+3u].y));
      let spectrum=terms(scores,packed[id*4u+1u].w);
      let total=spectrum.continuum+spectrum.nebular;
      if(mode==3u){factor.y=spectrum.continuum.y/total.y;}
      if(mode==4u){factor.y=spectrum.nebular.y/total.y;}
      if(mode==6u){
        factor=(u.factors.x*spectrum.continuum+u.factors.z*spectrum.nebular)/total;
      }
    }
    if(mode==5u || mode==7u){factor=vec3<f32>(u.factors.x);}
  }else{
    if(i<=4u){id=u.kids_a[i-1u];}else{id=u.kids_b[i-5u];}
    if(id==0xffffffffu){return;}
    factor=vec3<f32>(select(0.0,u.factors.y,mode>=6u));
  }
  let addr=id*5u+4u;
  let old=projected[addr];
  projected[addr]=vec4<u32>(bitcast<vec3<u32>>(bitcast<vec3<f32>>(old.xyz)*factor),old.w);
}
'''
patch('    this.rasterTilesPipe = device.createComputePipeline({',
      '''    this.exp0118Pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { entryPoint: 'main', module: device.createShaderModule({code: `'''+compute+'''`}) },
    });
    this.rasterTilesPipe = device.createComputePipeline({''')
patch('''    runAutoExposure = false,
    recordTimestamps = false,
  ): number {''',
      '''    runAutoExposure = false,
    recordTimestamps = false,
    runBandWitness = false,
  ): number {''')
patch('    // Pass 5 (slot 12): 16x16 shared-memory front-to-back f32 3DGRT volumetric radiative integrator',
      '''    if (runBandWitness) {
      const prep=enc.beginComputePass();
      const pipe=this.exp0118Pipeline!;
      prep.setPipeline(pipe);
      prep.setBindGroup(0,this.device!.createBindGroup({
        layout:pipe.getBindGroupLayout(0),
        entries:[
          {binding:0,resource:{buffer:this.exp0118Params!}},
          {binding:1,resource:{buffer:this.projPrimsBuf!}},
          {binding:2,resource:{buffer:this.splatsBuf!}},
          {binding:3,resource:{buffer:this.bandLutBuf!}},
        ],
      }));
      prep.dispatchWorkgroups(1);
      prep.end();
    }

    // Pass 5 (slot 12): 16x16 shared-memory front-to-back f32 3DGRT volumetric radiative integrator''')
patch('''      godRaysWanted,
      false,
      false,
    );''',
      '''      godRaysWanted,
      false,
      false,
      false,
      stage === 'raster' && Boolean(config?.mode),
    );''')
for name in ('splatsBuf','lodWeightsBuf','projPrimsBuf','tileBoundsBuf','bandLutBuf'):
    start=text.index('this.'+name+' = ')
    end=text.index('});',start)
    block=text[start:end]
    assert 'usage: GPUBufferUsage.STORAGE' in block,name
    text=text[:start]+block.replace('usage: GPUBufferUsage.STORAGE','usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC')+text[end:]
file.write_text(text)
