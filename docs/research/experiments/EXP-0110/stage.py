"""Create a local-only parent unresolved-fade witness from the stock EXP-0067 raster."""
from pathlib import Path

root=Path(__file__).resolve().parent/'probe/web/src'
def replace(file,old,new):
    path=root/file
    text=path.read_text()
    assert text.count(old)==1,(file,old)
    path.write_text(text.replace(old,new))

renderer='photometric/renderer.ts'
raster='shaders/photometric/tile-radiative-raster.wgsl'
sky='shaders/photometric/sky-and-lensing.wgsl'
replace(renderer, "    u32[63] = obs.presentMode === 2 && linearStage === 'raster' ? 1 : dbgMode >>> 0;",
        """    const exp0110Mode =
      (globalThis as typeof globalThis & { __exp0110Mode?: number }).__exp0110Mode ?? 0;
    u32[63] = obs.presentMode === 2 && linearStage === 'raster' ? 1 | exp0110Mode : dbgMode >>> 0;""")
replace(sky,'if (obs.counts_pad.z == 2u && obs.counts_pad.w == 1u)',
             'if (obs.counts_pad.z == 2u && (obs.counts_pad.w & 1u) == 1u)')
replace(raster,'  var accum_rgb = vec3<f32>(0.0);',
        '''  var accum_rgb = vec3<f32>(0.0);
  let probe_mode = select(0u, obs.counts_pad.w & 6u, present_mode == 2u);
  let probe_slot = select(0u, obs.counts_pad.w >> 4u, present_mode == 2u);''')
replace(raster,'          let ksi = sh_kd_seed_idx[k];',
        '''          let ksi = sh_kd_seed_idx[k];
          let probe_parent = arch == ARCHETYPE_STAR_CLUSTER && ksi.z == probe_slot
            && ksi.z >= 3350u && ksi.z < 4351u;''')
replace(raster,'              unres_fade = 1.0 - 0.94 * smoothstep(3.6, 5.8, log2_diam_px);',
        '''              unres_fade = select(1.0 - 0.94 * smoothstep(3.6, 5.8, log2_diam_px), 1.0,
                probe_parent && (probe_mode & 4u) != 0u);''')
replace(raster,
        'let emit_rgb = select(flux_k * (chord_emit * env_emit), vec3<f32>(0.0), is_scatter_debug);',
        'let emit_rgb = select(flux_k * (chord_emit * env_emit), vec3<f32>(0.0), is_scatter_debug || (probe_parent && (probe_mode & 2u) != 0u));')

for field in ('projPrimsBuf','tileBoundsBuf','tileOffsetsBuf','tileEntriesBuf'):
    path=root/renderer
    data=path.read_text()
    start=data.index('this.'+field+' = ')
    end=data.index('});',start)
    block=data[start:end]
    assert block.count('usage: GPUBufferUsage.STORAGE,')==1,field
    path.write_text(data[:start]+block.replace('usage: GPUBufferUsage.STORAGE,',
                       'usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,')+data[end:])
