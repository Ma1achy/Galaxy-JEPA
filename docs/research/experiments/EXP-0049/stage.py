from pathlib import Path
import json

base = Path(__file__).parent
shader = base / "wall/web/src/shaders/photometric"
shader_types = shader / "splat-types.wgsl"
types = shader_types.read_text()

def replace_once(before, after, source):
    if source.count(before) != 1:
        raise ValueError(f"Ambiguous target {before!r}")
    return source.replace(before, after)

types = replace_once('fn eval_hii_shell_3d_tex(', (base / "wall_helpers.wgsl").read_text()
                     + 'fn eval_hii_shell_3d_tex(', types)
types = replace_once('''  log2_diam_px: f32,
) -> vec3<f32> {
  if (detail <= 1e-4) {
    return vec3<f32>(1.0, 0.32, 0.0);''', '''  log2_diam_px: f32,
  d_hat: vec3<f32>,
  ray_cut: f32,
  ray_front: f32,
) -> vec3<f32> {
  if (detail <= 1e-4) {
    return vec3<f32>(1.0, 0.32, 0.0);''', types)
types = replace_once('''  let blister_struct = max(
    0.80 + 1.02 * if_ridge''', '''  // Isolated mechanism: midpoint textures, analytic emission wall. The
  // original local ridge still drives the existing spectral-zone and PDR paths.
  var wall_emit = if_ridge;
  if (res_shell > 1e-3) {
    wall_emit = hii_wall_ray_mean(s_wall, 0.42 * (tap0.w - 0.5), dot(d_hat, n_blist), ray_cut, ray_front);
  }
  let blister_struct = max(
    0.80 + 1.02 * wall_emit''', types)
shader_types.write_text(types)

shader_raster = shader / "tile-radiative-raster.wgsl"
raster = shader_raster.read_text()
raster = replace_once('''        var t_star = 0.0;
        if (is_ortho) {''', '''        var t_star = 0.0;
        var d_hat = vec3<f32>(0.0);
        if (is_ortho) {''', raster)
raster = replace_once('''          chord_len = dc.w;
        } else {''', '''          chord_len = dc.w;
          d_hat = dc.xyz;
        } else {''', raster)
raster = replace_once('''          chord_len = sqrt_d_v_norm2 * inv_dt_norm;
        }''', '''          chord_len = sqrt_d_v_norm2 * inv_dt_norm;
          d_hat = d_tilde * inv_dt_norm;
        }''', raster)
raster = replace_once('''          if (is_pinhole && is_full_scene) {
            let erf_arg''', '''          var ray_cut = -12.0;
          var ray_front = 1.0;
          if (is_pinhole && is_full_scene) {
            let erf_arg''', raster)
raster = replace_once('''              chord_len = chord_len * front_frac;
            }''', '''              ray_cut = erf_arg * 1.4142135623730951;
              ray_front = front_frac;
              chord_len = chord_len * front_frac;
            }''', raster)
raster = replace_once('''              let hii_v = eval_hii_shell_3d_tex(t_turb3d, s_turb3d, u_loc, q_perp, phase, detail, eff_log2_diam);''',
'''              let hii_v = eval_hii_shell_3d_tex(
                t_turb3d, s_turb3d, u_loc, q_perp, phase, detail, eff_log2_diam, d_hat, ray_cut, ray_front,
              );''', raster)
shader_raster.write_text(raster)

ids = {
    "S4": ["s4_hii_starforming_complex", "s4_concave_dust_filament"],
    "S5": ["s5_inside_arm_nebula_pillars"],
}
cfg = json.loads(Path("configs/realism_checkpoints_s1_s6.json").read_text())
for label, port in (("control", 5234), ("wall", 5235)):
    jobs = [{"seed": 628, "camera": view["camera"], "view": view["id"],
             "pngOutPath": str(base / label / (view["id"] + ".png"))}
            for level, view_ids in ids.items()
            for view in cfg["checkpoints"][level]["views"] if view["id"] in view_ids]
    (base / (label + ".json")).write_text(json.dumps({"url": f"http://127.0.0.1:{port}/", "jobs": jobs}, indent=2))
