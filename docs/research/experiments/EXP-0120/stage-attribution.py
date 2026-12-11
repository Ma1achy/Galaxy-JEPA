"""Stage a selected-ray H II sign witness in a private EXP-0118 probe copy."""
import json
from pathlib import Path

base = Path(__file__).resolve().parent
src = base / "probe/web/src"

def edit(path, pairs):
    source = path.read_text()
    for old, new in pairs:
        assert source.count(old) == 1, (path, old)
        source = source.replace(old, new)
    path.write_text(source)

points = sorted({pixel for pixels in json.loads((base / 'trace-pixels.json').read_text()).values() for pixel in pixels})
pixel_expr = " || ".join(f"trace_pix == {pixel}u" for pixel in points)

edit(src / "shaders/photometric/splat-types.wgsl", [
    ("  log2_diam_px: f32,\n) -> vec3<f32> {\n  if (detail <= 1e-4)",
     "  log2_diam_px: f32,\n  max_emit_blend: f32,\n) -> vec3<f32> {\n  if (detail <= 1e-4)"),
    ("let emit_mult = mix(1.0, struct_env * wisp_mult, clamp(detail, 0.0, 1.35));",
     "let emit_mult = mix(1.0, struct_env * wisp_mult, clamp(detail, 0.0, max_emit_blend));"),
])

edit(src / "shaders/photometric/tile-radiative-raster.wgsl", [
    ("  var accum_rgb = vec3<f32>(0.0);", f"""  // EXP-0120: narrowband H II emission audit at selected pixels.
  let trace_pix = py * w_u + px;
  let is_scene_raster = present_mode == 2u && obs.counts_pad.w == 1u;
  let trace_hii = is_scene_raster && obs.reserved0.w == -991.0 && ({pixel_expr});
  let max_emit_blend = select(1.35, 1.0, is_scene_raster && obs.reserved0.w == -992.0);
  var negative_hii_sum = 0.0;
  var strongest_hii = 0.0;
  var strongest_id_plus_one = 0u;
  var accum_rgb = vec3<f32>(0.0);"""),
    ("eval_hii_shell_3d_tex(t_turb3d, s_turb3d, u_loc, q_perp, phase, detail, eff_log2_diam)",
     "eval_hii_shell_3d_tex(t_turb3d, s_turb3d, u_loc, q_perp, phase, detail, eff_log2_diam, max_emit_blend)"),
    ("              accum_rgb = accum_rgb + trans_rgb * (cloud_emit_rgb * phi + inscatter_rgb);",
     """              if (trace_hii && arch == ARCHETYPE_HII_NEBULA) {
                let direct_y = trans_rgb.y * cloud_emit_rgb.y * phi.y;
                if (direct_y < 0.0) {
                  negative_hii_sum += direct_y;
                  if (direct_y < strongest_hii) {
                    strongest_hii = direct_y;
                    strongest_id_plus_one = ksi.z + 1u;
                  }
                }
              }
              accum_rgb = accum_rgb + trans_rgb * (cloud_emit_rgb * phi + inscatter_rgb);"""),
    ("              accum_rgb = accum_rgb + trans_rgb * cloud_emit_rgb;",
     """              if (trace_hii && arch == ARCHETYPE_HII_NEBULA) {
                let direct_y = trans_rgb.y * cloud_emit_rgb.y;
                if (direct_y < 0.0) {
                  negative_hii_sum += direct_y;
                  if (direct_y < strongest_hii) {
                    strongest_hii = direct_y;
                    strongest_id_plus_one = ksi.z + 1u;
                  }
                }
              }
              accum_rgb = accum_rgb + trans_rgb * cloud_emit_rgb;"""),
    ("    fg_emission[pix_idx] = vec4<f32>(accum_rgb, accum_tau_v);\n    fg_trans[pix_idx] = vec4<f32>(trans_rgb, overdraw);",
     """    fg_emission[pix_idx] = vec4<f32>(accum_rgb, select(accum_tau_v, negative_hii_sum, trace_hii));
    fg_trans[pix_idx] = vec4<f32>(trans_rgb, select(overdraw, f32(strongest_id_plus_one), trace_hii));"""),
])

edit(src / "photometric/renderer.ts", [
    ("    this.device.queue.writeBuffer(this.obsBuf, 0, this.obsBytes);",
     """    if (obs.presentMode === 2 && linearStage === 'raster') {
      const diagnostic = (globalThis as typeof globalThis & { __exp0120Diagnostic?: number }).__exp0120Diagnostic;
      if (diagnostic === 1 || diagnostic === 2) f32[51] = -990 - diagnostic;
    }
    this.device.queue.writeBuffer(this.obsBuf, 0, this.obsBytes);"""),
])
