"""Extend the private EXP-0120 source probe with floor and ray-count diagnostics."""
from pathlib import Path

root = Path(__file__).resolve().parent / 'probe/web/src'

def edit(path, replacements):
    text = path.read_text()
    for old, new in replacements:
        assert text.count(old) == 1, (path, old)
        text = text.replace(old, new)
    path.write_text(text)

edit(root / 'shaders/photometric/splat-types.wgsl', [
    ('  max_emit_blend: f32,\n) -> vec3<f32>',
     '  max_emit_blend: f32,\n  floor_negative_emission: bool,\n) -> vec3<f32>'),
    ('  return vec3<f32>(emit_mult, pdr_tau, zone_raw * res_shell);',
     '  return vec3<f32>(select(emit_mult, max(emit_mult, 0.0), floor_negative_emission), pdr_tau, zone_raw * res_shell);'),
])
edit(root / 'shaders/photometric/tile-radiative-raster.wgsl', [
    ('  let trace_hii = is_scene_raster && obs.reserved0.w == -991.0 && (',
     '  let count_hii = is_scene_raster && obs.reserved0.w == -994.0;\n  let floor_hii = is_scene_raster && obs.reserved0.w == -993.0;\n  let trace_hii = is_scene_raster && (obs.reserved0.w == -991.0 || count_hii) && ('),
    ('  var strongest_id_plus_one = 0u;',
     '  var strongest_id_plus_one = 0u;\n  var total_hii_samples = 0u;\n  var negative_hii_samples = 0u;'),
    ('eff_log2_diam, max_emit_blend)', 'eff_log2_diam, max_emit_blend, floor_hii)'),
    ('                let direct_y = trans_rgb.y * cloud_emit_rgb.y * phi.y;\n                if (direct_y < 0.0) {',
     '                total_hii_samples += 1u;\n                let direct_y = trans_rgb.y * cloud_emit_rgb.y * phi.y;\n                if (direct_y < 0.0) {\n                  negative_hii_samples += 1u;'),
    ('                let direct_y = trans_rgb.y * cloud_emit_rgb.y;\n                if (direct_y < 0.0) {',
     '                total_hii_samples += 1u;\n                let direct_y = trans_rgb.y * cloud_emit_rgb.y;\n                if (direct_y < 0.0) {\n                  negative_hii_samples += 1u;'),
    ('select(accum_tau_v, negative_hii_sum, trace_hii)',
     'select(accum_tau_v, select(negative_hii_sum, f32(negative_hii_samples), count_hii), trace_hii)'),
    ('select(overdraw, f32(strongest_id_plus_one), trace_hii)',
     'select(overdraw, f32(select(strongest_id_plus_one, total_hii_samples, count_hii)), trace_hii)'),
])
edit(root / 'photometric/renderer.ts', [
    ('if (diagnostic === 1 || diagnostic === 2) f32[51] = -990 - diagnostic;',
     'if (diagnostic === 1 || diagnostic === 2 || diagnostic === 3 || diagnostic === 4) f32[51] = -990 - diagnostic;'),
])
