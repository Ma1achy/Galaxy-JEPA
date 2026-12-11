from pathlib import Path
exp = Path(__file__).parent
root = exp / 'probe/web/src'
def replace(file, marker, updated):
    path = root / file
    data = path.read_text()
    assert data.count(marker) == 1, (file,marker)
    path.write_text(data.replace(marker, updated))
replace('photometric/renderer.ts',
        "    u32[63] = obs.presentMode === 2 && linearStage === 'raster' ? 1 : dbgMode >>> 0;",
        """    const exp0098Mode =
      (globalThis as typeof globalThis & { __exp0098Mode?: number }).__exp0098Mode ?? 0;
    u32[63] = obs.presentMode === 2 && linearStage === 'raster' ? 1 | exp0098Mode : dbgMode >>> 0;""")
replace('photometric/renderer.ts',
        """    const needsExtraScattering = stage === 'scene' && (obs.godRayStrength ?? 0.85) > 1e-3;""",
        """    const exp0098Mode =
      (globalThis as typeof globalThis & { __exp0098Mode?: number }).__exp0098Mode ?? 0;
    if (stage === 'raster' && exp0098Mode !== 0) {
      if (this.currentBaseStarCount !== 26000 ||
          activeTotalSlots !== macroAndLodSlots + this.currentBaseStarCount ||
          ![2, 4].includes(exp0098Mode)) {
        throw new Error('EXP-0098 requires the archived 26000 base points and no dynamic sources');
      }
    }
    Object.assign(globalThis, {__exp0098Slots: {
      macro: data.count, macroAndLodSlots, base: this.currentBaseStarCount, activeTotalSlots,
    }});
    const needsExtraScattering = stage === 'scene' && (obs.godRayStrength ?? 0.85) > 1e-3;""")
replace('shaders/photometric/sky-and-lensing.wgsl',
        'if (obs.counts_pad.z == 2u && obs.counts_pad.w == 1u)',
        'if (obs.counts_pad.z == 2u && (obs.counts_pad.w & 1u) == 1u)')
replace('shaders/photometric/tile-radiative-raster.wgsl',
        '  var accum_rgb = vec3<f32>(0.0);',
        '''  var accum_rgb = vec3<f32>(0.0);
  var exp0098_base_rgb = vec3<f32>(0.0);
  let exp0098_mode = select(0u, obs.counts_pad.w & 6u, present_mode == 2u);
  let exp0098_base_first = obs.counts_pad.x - 26000u;''')
replace('shaders/photometric/tile-radiative-raster.wgsl',
        '              accum_rgb = accum_rgb + trans_rgb * (fq_s.xyz * (env_s * s_mult));',
        '''              let exp0098_selected = exp0098_mode != 0u && sh_kd_seed_idx[k].z >= exp0098_base_first;
              if (!(exp0098_mode == 2u && exp0098_selected)) {
                accum_rgb = accum_rgb + trans_rgb * (fq_s.xyz * (env_s * s_mult));
              }
              if (exp0098_mode == 4u && exp0098_selected) {
                exp0098_base_rgb = exp0098_base_rgb + trans_rgb * (fq_s.xyz * (env_s * s_mult));
              }''')
replace('shaders/photometric/tile-radiative-raster.wgsl',
        'fg_emission[pix_idx] = vec4<f32>(accum_rgb, accum_tau_v);',
        'fg_emission[pix_idx] = vec4<f32>(select(accum_rgb, exp0098_base_rgb, exp0098_mode == 4u), accum_tau_v);')
