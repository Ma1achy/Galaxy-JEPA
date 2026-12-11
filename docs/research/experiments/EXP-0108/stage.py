"""Stage EXP-0108 instrumentation on the verified private EXP-0067 source."""
from pathlib import Path

root = Path(__file__).resolve().parent / 'probe/web/src'

def replace(file, marker, updated):
    path = root / file
    data = path.read_text()
    assert data.count(marker) == 1, (file,marker)
    path.write_text(data.replace(marker, updated))

renderer = 'photometric/renderer.ts'
sky = 'shaders/photometric/sky-and-lensing.wgsl'
raster = 'shaders/photometric/tile-radiative-raster.wgsl'
replace(renderer, "    u32[63] = obs.presentMode === 2 && linearStage === 'raster' ? 1 : dbgMode >>> 0;",
        """    const exp0108Mode =
      (globalThis as typeof globalThis & { __exp0108Mode?: number }).__exp0108Mode ?? 0;
    u32[63] = obs.presentMode === 2 && linearStage === 'raster' ? 1 | exp0108Mode : dbgMode >>> 0;""")
replace(renderer, "    const needsExtraScattering = stage === 'scene' && (obs.godRayStrength ?? 0.85) > 1e-3;",
        """    if (stage === 'raster') {
      if (data.count !== 8951 || this.currentBaseStarCount !== 26000 ||
          activeTotalSlots !== macroAndLodSlots + this.currentBaseStarCount) {
        throw new Error('EXP-0108 requires the archived root and base allocations and zero dynamic points');
      }
      Object.assign(globalThis, { __exp0108Witness: {
        slots: { macro: data.count, macroAndLodSlots, base: this.currentBaseStarCount, activeTotalSlots },
        // Preserve all float payload bits, including packed metadata, for the Node-side archive hash.
        rootValues: new Uint8Array(data.splats.buffer, data.splats.byteOffset, data.splats.byteLength),
      } });
    }
    const needsExtraScattering = stage === 'scene' && (obs.godRayStrength ?? 0.85) > 1e-3;""")
replace(sky, 'if (obs.counts_pad.z == 2u && obs.counts_pad.w == 1u)',
             'if (obs.counts_pad.z == 2u && (obs.counts_pad.w & 1u) == 1u)')
replace(raster, '  var accum_rgb = vec3<f32>(0.0);',
        '''  var accum_rgb = vec3<f32>(0.0);
  let probe_mode = select(0u, obs.counts_pad.w & 14u, present_mode == 2u);
  let base_first = obs.counts_pad.x - 26000u;
  let restore_young_slot = select(0u, (obs.counts_pad.w >> 4u) & 16383u, present_mode == 2u);
  let profile_factors = select(0u, obs.counts_pad.w >> 18u, present_mode == 2u);''')
replace(raster, '              accum_rgb = accum_rgb + trans_rgb * (fq_s.xyz * (env_s * s_mult));',
        '''              if ((probe_mode & 2u) == 0u || sh_kd_seed_idx[k].z < base_first) {
                accum_rgb = accum_rgb + trans_rgb * (fq_s.xyz * (env_s * s_mult));
              }''')
replace(raster, '          let ksi = sh_kd_seed_idx[k];',
        '''          let ksi = sh_kd_seed_idx[k];
          // Audited root intervals. This stock macro LOD policy cannot split either archetype.
          let omit_hii = (probe_mode & 8u) != 0u && arch == ARCHETYPE_HII_NEBULA
            && ksi.z >= 2646u && ksi.z < 3350u;
          let omit_young = (probe_mode & 4u) != 0u && arch == ARCHETYPE_STAR_CLUSTER
            && ksi.z >= 3350u && ksi.z < 4351u && ksi.z != restore_young_slot;
          let is_probe_root = ksi.z == restore_young_slot && arch == ARCHETYPE_STAR_CLUSTER;''')
replace(raster,
        'let cloud_emit_rgb = select(flux_k * acc_emit_tint * (chord_emit * g_perp), vec3<f32>(0.0), is_scatter_debug);',
        'let cloud_emit_rgb = select(flux_k * acc_emit_tint * (chord_emit * g_perp), vec3<f32>(0.0), is_scatter_debug || omit_hii);')
replace(raster,
        'let emit_rgb = select(flux_k * (chord_emit * env_emit), vec3<f32>(0.0), is_scatter_debug);',
        'let emit_rgb = select(flux_k * (chord_emit * env_emit), vec3<f32>(0.0), is_scatter_debug || omit_young);')

replace(renderer,
        '''      size: cap * TILE_PROJECTED_PRIM_FLOATS * 4,
      usage: GPUBufferUsage.STORAGE,''',
        '''      size: cap * TILE_PROJECTED_PRIM_FLOATS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,''')

replace(raster, '            env_emit = king * gran;',
        '            env_emit = king * select(gran, 1.0, is_probe_root && (profile_factors & 2u) != 0u);')
replace(raster, '            accum_rgb = accum_rgb + trans_rgb * emit_rgb;',
        '            accum_rgb = accum_rgb + select(trans_rgb, vec3<f32>(1.0), is_probe_root && (profile_factors & 1u) != 0u) * emit_rgb;')
