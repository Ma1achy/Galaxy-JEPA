import json
from pathlib import Path
r=Path(__file__).parent
f=r/'probe/web/src/shaders/photometric/tile-radiative-raster.wgsl'
t=r/'probe/web/src/photometric/renderer.ts'
cal=json.loads((r/'calibration-3106.json').read_text())['runs']
assert all(p['pass_1_percent_held_nominal'] and p['pass_1_percent_held_legacy'] for p in cal)
s=f.read_text()
old='              let hii_v = eval_hii_shell_3d_tex(t_turb3d, s_turb3d, u_loc, q_perp, phase, detail, eff_log2_diam, max_emit_blend, floor_hii);'
assert s.count(old)==1
s=s.replace(old,'''              let selected_hii = is_scene_raster && ksi.z == 3106u && seed_k == 3373310306u && detail == 1.3203125;
              let selected_floor = selected_hii && (obs.reserved0.w == -996.0 || obs.reserved0.w == -997.0);
              let hii_v = eval_hii_shell_3d_tex(t_turb3d, s_turb3d, u_loc, q_perp, phase, detail, eff_log2_diam, max_emit_blend, floor_hii || selected_floor);''')
def w(p):
 a,b=p['phase_relative_budget_scale_signed_compatibility']
 return f'vec3<f32>({a:.12f}, {a:.12f}, {b:.12f})'
main,fallback=cal
profile=json.loads((r/'profile-readout.json').read_text())['cases']['48']['slot']
assert profile['id']==3106 and profile['projectedPhaseSeed']==3373310306
assert main['fixed_dimensionless_profile']==profile['mainProfileLog2']
assert fallback['fixed_dimensionless_profile']==profile['fallbackProfileLog2']
main_value=f"{profile['mainProfileLog2']:.10f}"

old='              acc_emit_tint = emit_tint * hii_v.x;'
assert s.count(old)==1
s=s.replace(old,'''              acc_emit_tint = emit_tint * hii_v.x;
              if (selected_hii && obs.reserved0.w == -995.0) {
                acc_emit_tint = vec3<f32>(0.0);
              } else if (selected_hii && obs.reserved0.w == -997.0) {
                acc_emit_tint *= select('''+w(fallback)+', '+w(main)+''', eff_log2_diam == '''+main_value+''');
              }''')
f.write_text(s)
old='if (diagnostic === 1 || diagnostic === 2 || diagnostic === 3 || diagnostic === 4) f32[51] = -990 - diagnostic;'
src=t.read_text()
assert src.count(old)==1
t.write_text(src.replace(old,'if (Number.isInteger(diagnostic) && diagnostic !== undefined && diagnostic >= 1 && diagnostic <= 7) f32[51] = -990 - diagnostic;'))
