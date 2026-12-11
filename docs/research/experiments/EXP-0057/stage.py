"""Stage EXP-0057 on the two isolated source copies."""
from pathlib import Path

base = Path(__file__).parent


def once(s, before, after):
    assert s.count(before) == 1, before
    return s.replace(before, after)


for variant in ['control', 'probe']:
    prefix = base / variant / 'web'
    p = prefix / 'src/main.ts'
    s = p.read_text()
    p.write_text(once(s,'  syncModeUi();\n  updateDebugLegend();\n\n  let lastFrameTime', '''  Object.assign(window.__galaxyViewer!, {
    async pauseNativeRafForDiagnostics(): Promise<void> {
      scriptedRafActive = true;
      await renderer.waitForGpuIdle();
    },
  });

  syncModeUi();
  updateDebugLegend();

  let lastFrameTime'''))
    p = prefix / 'vite.config.ts'
    s = p.read_text()
    p.write_text(once(s,'  server: {','  cacheDir: ".vite-exp0057-cache",\n  server: {'))

prefix = base / 'probe/web'
p = prefix / 'src/photometric/renderer.ts'
s = p.read_text()
p.write_text(once(s,'''        this.fgTransBuf = this.device.createBuffer({
          size: capPix * 16,''','''        this.fgTransBuf = this.device.createBuffer({
          // EXP-0057 fixed-viewport diagnostic tail only.
          size: capPix * 16 + numTiles * 5 * 16,'''))

p = prefix / 'src/shaders/photometric/tile-radiative-raster.wgsl'
s = p.read_text()
s = once(s,'var<workgroup> sh_alive_flag: u32;','''var<workgroup> sh_alive_flag: u32;
var<workgroup> exp_stage_totals: array<atomic<u32>, 20>;''')
s = once(s,'  var overdraw: f32 = 0.0;','  var overdraw: f32 = 0.0;\n'+''.join(f'  var exp_counts_{j} = vec4<u32>(0u);\n' for j in range(5)).rstrip())


def before(needle, counter, delta='1u'):
    global s
    indent = needle[:len(needle)-len(needle.lstrip())]
    suffix = 'xyzw'[counter%4]
    s = once(s,needle,f'{indent}exp_counts_{counter//4}.{suffix} += {delta};\n'+needle)


before('    if (tid < batch_len) {',19,'select(0u, batch_len, tid == 0u)')
s = once(s,'    if (pixel_alive) {\n      for (var k:', '    if (pixel_alive) {\n      exp_counts_0.x += batch_len;\n      for (var k:')
s = once(s,'        if (is_full_scene && max(trans_rgb.x, max(trans_rgb.y, trans_rgb.z)) < opaque_thresh) {\n          break;',
         '        if (is_full_scene && max(trans_rgb.x, max(trans_rgb.y, trans_rgb.z)) < opaque_thresh) {\n          exp_counts_4.z += 1u;\n          break;')
before('        let meta_k = sh_aabb_arch[k];',1)
before('          if (!is_scatter_debug) {\n            let mu_s',2)
before('              let k_sig = mu_s.z;',3)
before('        var u_loc = vec3<f32>(0.0);',4)
before('          let is_single_tile = (arch_word',5)
before('          let ht_mult = select(1.0, tile_mult.y, is_single_tile);',6)
before('            if (!is_scatter_debug && max_tr * max_flux_k * chord_emit',7)
before('              let g_s = exp(-0.5 * q_perp)',8)
before('            let taper_in = select(0.74',9)
before('            let phase = phase_from_seed_u32(seed_k);\n            // Keep full',10)
before('              let u_turb = vec3<f32>',11)
before('              let hii_v = eval_hii_shell_3d_tex',12)
before('              let u_agn = u_loc',13)
for light in (0,1):
    before(f'                    inscatter_rgb = inscatter_rgb + eval_lean_cloud_inscatter_rgb(\n                      one_minus_tr, dtau_v, lc.l{light}_dir',14)
before('          let q_3d = q_perp;',15)
before('              let c_exp = clamp(detail',16)
before('              let tau_rgb = dtau_v * k_ext;',17)
assert s.rstrip().endswith('}')
tail = '''  // EXP-0057. Aggregate only after all production pixel work has finished.
'''
for i in range(20):
    ref=f'exp_counts_{i//4}.{"xyzw"[i%4]}'
    tail+=f'  if ({ref} > 0u) {{ atomicAdd(&exp_stage_totals[{i}u], {ref}); }}\n'
tail+='''  workgroupBarrier();
  if (tid == 0u) {
    let tail_base = w_u * h_u + tile_id * 5u;
    for (var k = 0u; k < 5u; k += 1u) {
      let i = k * 4u;
      fg_trans[tail_base + k] = vec4<f32>(
        f32(atomicLoad(&exp_stage_totals[i])),
        f32(atomicLoad(&exp_stage_totals[i + 1u])),
        f32(atomicLoad(&exp_stage_totals[i + 2u])),
        f32(atomicLoad(&exp_stage_totals[i + 3u])),
      );
    }
  }
'''
p.write_text(s.rstrip()[:-1]+tail+'}\n')
