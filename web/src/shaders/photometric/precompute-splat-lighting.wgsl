// #import ./splat-types.wgsl

// Pass 1e: Per-Splat 3D Incident Light & Shadow Precomputation (`1` thread per active splat slot).
// Evaluates the 24-light search and two 4-tap Dual-Cascade 96x96x64 3D extinction shadow marches
// ONCE per active volumetric cloud splat (`FRACTAL_DUST`, `HII_NEBULA`, `AGN_OUTFLOW`) at its 3D
// galaxy-frame centre, eliminating ~2.6 billion redundant per-pixel 3D texture shadow taps in Pass 5
// while keeping exact per-pixel Draine (2003) Henyey-Greenstein phase evaluation in the rasterizer!

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<uniform> u_vol: VolumetricUniform;
@group(0) @binding(2) var<storage, read> base_splats: array<RadiativeSplat3D>;
@group(0) @binding(3) var<storage, read> residuals: array<SplatResidual>;
@group(0) @binding(4) var<storage, read> lod_weights: array<f32>;
@group(0) @binding(5) var<storage, read> proj_prims: array<TileProjectedPrim>;
@group(0) @binding(6) var<storage, read> tile_bounds: array<vec4<u32>>;
@group(0) @binding(7) var t_ext3d: texture_3d<f32>;
@group(0) @binding(8) var s_ext3d: sampler;
@group(0) @binding(9) var<storage, read_write> splat_lights: array<SplatLightCache>;

var<workgroup> sh_lights: array<VolumetricLightSource, 24>;

fn march_splat_shadow_4tap(p_gal: vec3<f32>, light_pos: vec3<f32>, r_soft2: f32, t_skip: f32) -> f32 {
  let to_l = light_pos - p_gal;
  let dist = length(to_l);
  if (dist <= t_skip + 1e-3) {
    return 0.0;
  }
  let l_dir = to_l / dist;
  let span = dist - t_skip;
  let r_soft = sqrt(max(r_soft2, 1e-4));
  let fracs = array<f32, 4>(0.08, 0.28, 0.58, 0.88);
  let weights = array<f32, 4>(0.16, 0.24, 0.30, 0.30);

  var tau_acc = 0.0;
  for (var s: u32 = 0u; s < 4u; s = s + 1u) {
    let t_s = t_skip + span * fracs[s];
    let p_s = p_gal + l_dir * t_s;
    let cone_blur = clamp((t_s * r_soft) / max(dist * 0.16, 1e-3), 0.0, 1.0);
    let kv = sample_ext3d_dual(
      t_ext3d, s_ext3d, p_s,
      u_vol.casc0_center, u_vol.casc1_center, u_vol.casc_z_cfg, cone_blur,
    );
    tau_acc = tau_acc + kv * (span * weights[s]);
  }
  return min(tau_acc, 22.0);
}

@compute @workgroup_size(64)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  if (tid < MAX_VOL_LIGHTS) {
    sh_lights[tid] = u_vol.lights[tid];
  }
  workgroupBarrier();

  let idx = gid.x;
  if (idx >= obs.counts_pad.x) {
    return;
  }

  let empty_cache = SplatLightCache(
    vec4<f32>(0.0, 0.0, 0.0, -1.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
  );

  // Skip culled splats (`tile_bounds.w & 3u == 0u`) or zero-weight splats immediately
  let tb = tile_bounds[idx];
  if ((tb.w & 3u) == 0u || lod_weights[idx] <= 1e-6) {
    splat_lights[idx] = empty_cache;
    return;
  }

  let present_mode = obs.counts_pad.z;
  let is_full_scene = present_mode >= 1u;
  let debug_mode = select(0u, obs.counts_pad.w, present_mode == 1u);
  let is_scatter_debug = debug_mode == 6u;
  let vol_scat_str = select(0.0, u_vol.cfg0.x, is_full_scene && (debug_mode == 0u || is_scatter_debug));
  let albedo_rgb = u_vol.albedo_g.xyz;
  let max_albedo = max(albedo_rgb.x, max(albedo_rgb.y, albedo_rgb.z));
  let n_vol_lights = min(u32(round(u_vol.hg_g_cnt.w)), MAX_VOL_LIGHTS);

  if (vol_scat_str <= 1e-3 || max_albedo <= 1e-3 || n_vol_lights == 0u) {
    splat_lights[idx] = empty_cache;
    return;
  }

  let p = proj_prims[idx];
  let arch = bitcast<u32>(p.flux_arch.w) & 0x7u;
  let is_vol_cloud =
    arch == ARCHETYPE_FRACTAL_DUST ||
    arch == ARCHETYPE_HII_NEBULA ||
    arch == ARCHETYPE_AGN_OUTFLOW;
  let kappa_v = unpack2x16float(bitcast<u32>(p.a_row0.w)).x;

  if (!is_vol_cloud || kappa_v <= 1e-5) {
    splat_lights[idx] = empty_cache;
    return;
  }

  let sp = base_splats[idx];
  let res = residuals[idx];
  let p_gal_c = sp.pos_pop.xyz + res.dpos_da.xyz;
  let scale_raw = sp.scale_dust.xyz * exp(clamp(res.dscale_dtau.xyz, vec3<f32>(-4.0), vec3<f32>(4.0)));
  let s_mean = 0.333333 * (scale_raw.x + scale_raw.y + scale_raw.z);
  let t_skip = max(s_mean * 1.65, u_vol.casc_z_cfg.w * 0.85);

  var has_light = false;
  var l0_hat = vec3<f32>(0.0, 0.0, 1.0);
  var l0_irr = vec3<f32>(0.0);
  var l0_tau_sh = 0.0;
  var u_light_step = vec3<f32>(0.0);

  // Light 0: Extended 3D Galactic Bulge / AGN Bicone
  let lp0 = sh_lights[0];
  let r_soft0 = sqrt(max(lp0.pos_rad.w, 1e-4));
  let z_hemi0 = clamp(p_gal_c.z * 3.5, -1.0, 1.0) * r_soft0 * 0.85;
  let l0_pos_eff = lp0.pos_rad.xyz + vec3<f32>(0.0, 0.0, z_hemi0);
  let to_0 = l0_pos_eff - p_gal_c;
  let d2_0 = dot(to_0, to_0);
  l0_hat = to_0 * inverseSqrt(max(d2_0, 1e-6));
  let c0_fac = eval_agn_bicone_factor(-l0_hat, u_vol.agn_cone, lp0.flux_cone.w);
  l0_irr = lp0.flux_cone.xyz * (c0_fac * vol_scat_str / (d2_0 + lp0.pos_rad.w));
  if (max(l0_irr.x, max(l0_irr.y, l0_irr.z)) > 1e-6) {
    l0_tau_sh = march_splat_shadow_4tap(p_gal_c, l0_pos_eff, lp0.pos_rad.w, t_skip) * 0.72;
    has_light = true;

    let lv0 = vec3<f32>(
      dot(obs.cam_r0.xyz, l0_hat),
      dot(obs.cam_r1.xyz, l0_hat),
      dot(obs.cam_r2.xyz, l0_hat),
    );
    let lu0 = vec3<f32>(dot(p.a_row0.xyz, lv0), dot(p.a_row1.xyz, lv0), dot(p.a_row2.xyz, lv0));
    let lu0_len = length(lu0);
    if (lu0_len > 1e-5) {
      u_light_step = (lu0 / lu0_len) * 0.42;
    }
  }

  // Light 1: Highest-irradiance local OB Super-Star Cluster / H II Hub / Companion Core
  var best_li: u32 = 0u;
  var best_irr_s = 0.0;
  for (var li: u32 = 1u; li < n_vol_lights; li = li + 1u) {
    let lpi = sh_lights[li];
    let dli = lpi.pos_rad.xyz - p_gal_c;
    let d2i = dot(dli, dli) + lpi.pos_rad.w;
    let est = (lpi.flux_cone.x + lpi.flux_cone.y + lpi.flux_cone.z) / max(d2i, 1e-4);
    if (est > best_irr_s) {
      best_irr_s = est;
      best_li = li;
    }
  }

  var l1_hat = vec3<f32>(0.0, 0.0, 1.0);
  var l1_irr = vec3<f32>(0.0);
  var l1_tau_sh = 0.0;
  if (best_li > 0u) {
    let lp1 = sh_lights[best_li];
    let to_1 = lp1.pos_rad.xyz - p_gal_c;
    let d2_1 = dot(to_1, to_1);
    l1_hat = to_1 * inverseSqrt(max(d2_1, 1e-6));
    l1_irr = lp1.flux_cone.xyz * (vol_scat_str / (d2_1 + lp1.pos_rad.w));
    if (max(l1_irr.x, max(l1_irr.y, l1_irr.z)) > 1e-6) {
      l1_tau_sh = march_splat_shadow_4tap(p_gal_c, lp1.pos_rad.xyz, lp1.pos_rad.w, t_skip);
      has_light = true;
    }
  }

  if (!has_light) {
    splat_lights[idx] = empty_cache;
    return;
  }

  let ustep_xy = bitcast<f32>(pack2x16float(u_light_step.xy));
  let ustep_z = bitcast<f32>(pack2x16float(vec2<f32>(u_light_step.z, f32(best_li))));

  splat_lights[idx] = SplatLightCache(
    vec4<f32>(l0_hat, l0_tau_sh),
    vec4<f32>(l0_irr, ustep_xy),
    vec4<f32>(l1_hat, l1_tau_sh),
    vec4<f32>(l1_irr, ustep_z),
  );
}
