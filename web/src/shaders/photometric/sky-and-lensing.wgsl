// #import ./splat-types.wgsl

// Pass 6: Calibrated Multi-Mode Keeton (2001) Strong Gravitational Lensing (4-Tap RGSS + Tolman AB
// Surface-Brightness Conservation + Sparkler Clumps across Einstein Rings, Einstein Cross Quasars
// with Fermat Time-Delay Flares, Multi-Subhalo Galaxy Clusters & Compound Double Rings), Zero-Floor
// [0..2.5] 4-Pi Multi-Shell 3D Cosmological Deep Field (conservative half-cell voxel pruning + 3D
// turbulence texture), Subtle Kroupa-IMF 3D Milky Way Stars, 64x64 Tile-Masked Dynamic Near-Field
// Star Diffraction Spikes, SBF Grain, Detector Artefacts, and Chromaticity-Preserving Lupton HDR.

struct SkyLensExtraUniform {
  // vec4 0: x = lens_cx_px, y = lens_cy_px, z = comp_enable, w = comp_einstein_px
  lens_centre: vec4<f32>,
  // vec4 1: x = comp_cx_px, y = comp_cy_px, z = enable_lensed_source, w = source_scale_rad
  comp_and_src: vec4<f32>,
  // vec4 2: xyz = lensed_source_dir_world, w = source_redshift_z
  source_dir_z: vec4<f32>,
  // vec4 3: x = band_mid_lambda_um, y = deep_field_density, z = show_crit_caustics, w = zoom_level
  wave_and_flags: vec4<f32>,
  // vec4 4: xyz = (lambda_r_um, lambda_g_um, lambda_b_um), w = lens_mode_id (0=single,1=quasar,2=cluster,3=double)
  band_lambdas_mode: vec4<f32>,
  // vec4 5: x = eta_z_primary, y = eta_inner_ratio, z = m_time_epoch, w = s_lens_px
  lens_cosmo_time: vec4<f32>,
  // vec4 6: x = sbf_strength, y = cirrus_strength, z = star_rings, w = ccd_bleed
  sky_fx_cfg: vec4<f32>,
  // vec4 7: x = artefact_mode_id, y = lens_flux_calib_nmgy_px, z = galaxy_is_ellip, w = seed_mod
  artefact_cfg: vec4<f32>,
}

struct CameraOpticsUniform {
  // x = use_fourier_psf (0/1), y = full_well_norm, z = enable_ccd_bleed (1 only for CCD), w = tonemap_mode (0=lupton, 1=filmic_aces)
  opt0: vec4<f32>,
  // x = enable_cam_noise (0/1), y = sky_noise_sigma_nmgy, z = inv_shot_gain_nmgy, w = cam_exposure_gain_mult
  opt1: vec4<f32>,
  // x = motion_blur_dx_px, y = motion_blur_dy_px, z = excess_focal_psf_sigma_px, w = is_hdr_canvas
  opt2: vec4<f32>,
  // x = aureole_boost, y = is_human_eye, z = psf_inner_half_px (32), w = psf_outer_half_px (192)
  opt3: vec4<f32>,
}

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<uniform> u_sky: SkyLensExtraUniform;
@group(0) @binding(2) var<storage, read> fg_emission: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> fg_trans: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> prepped_spikes_ro: array<PreppedSpike>;
@group(0) @binding(5) var<storage, read> spike_tile_masks_ro: array<u32>;
@group(0) @binding(6) var t_turb3d: texture_3d<f32>;
@group(0) @binding(7) var s_turb3d: sampler;
@group(0) @binding(8) var<uniform> u_vol: VolumetricUniform;
@group(0) @binding(9) var t_godray_half: texture_2d<f32>;
@group(0) @binding(10) var t_ext3d: texture_3d<f32>;
@group(0) @binding(11) var s_ext3d: sampler;
@group(0) @binding(12) var t_psf_sprite: texture_2d<f32>;
@group(0) @binding(13) var s_psf_sprite: sampler;
@group(0) @binding(14) var<storage, read> auto_exp_ro: array<f32>;
@group(0) @binding(15) var<uniform> u_cam_opt: CameraOpticsUniform;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
  let x = f32((vi << 1u) & 2u);
  let y = f32(vi & 2u);
  var out: VsOut;
  out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  out.uv = vec2<f32>(x, y);
  return out;
}

fn pcg3d_sky(a_in: u32, b_in: u32, c_in: u32) -> vec3<u32> {
  var x = a_in * 1664525u + 1013904223u;
  var y = b_in * 1664525u + 1013904223u;
  var z = c_in * 1664525u + 1013904223u;
  x = x + y * z;
  y = y + z * x;
  z = z + x * y;
  x = x ^ (x >> 16u);
  y = y ^ (y >> 16u);
  z = z ^ (z >> 16u);
  x = x + y * z;
  y = y + z * x;
  z = z + x * y;
  return vec3<u32>(x, y, z);
}

fn u32_to_u01(v: u32) -> f32 {
  return f32(v >> 8u) * (1.0 / 16777216.0);
}

fn pcg3d_voxel(ix: i32, iy: i32, iz: i32, salt: u32) -> vec3<u32> {
  let ux = bitcast<u32>(ix) ^ salt;
  let uy = bitcast<u32>(iy) ^ (salt * 0x9e3779b9u);
  let uz = bitcast<u32>(iz) ^ (salt * 0x85ebca6bu);
  return pcg3d_sky(ux, uy, uz);
}

fn seed_offset_uvw(seed: u32) -> vec3<f32> {
  let h = pcg3d_sky(seed, seed ^ 0x9e3779b9u, seed ^ 0x85ebca6bu);
  return vec3<f32>(u32_to_u01(h.x), u32_to_u01(h.y), u32_to_u01(h.z));
}

fn sky_focal_and_pan_px() -> vec3<f32> {
  let is_pinhole = obs.reserved0.x > 0.5;
  if (is_pinhole) {
    return vec3<f32>(max(obs.reserved0.y, 128.0), 0.0, 0.0);
  }
  let s_px = max(obs.cam_r2.w, 1e-4);
  let f_eq = max(s_px * 14.0, 128.0);
  let pan_gal = vec3<f32>(obs.inv_cam_r0.w, obs.inv_cam_r1.w, obs.inv_cam_r2.w);
  let pan_vx = dot(obs.cam_r0.xyz, pan_gal) * s_px;
  let pan_vy = dot(obs.cam_r1.xyz, pan_gal) * s_px;
  return vec3<f32>(f_eq, pan_vx, pan_vy);
}

struct ShellHit3D {
  u_dir: vec3<f32>,
  eye_eff: vec3<f32>,
  persp_scale: f32,
  t_hit: f32,
}

fn intersect_world_shell_3d_ex(
  eye_world: vec3<f32>,
  ray_dir: vec3<f32>,
  r_shell: f32,
  use_near_root: bool,
) -> ShellHit3D {
  if (r_shell >= 1e5) {
    return ShellHit3D(ray_dir, vec3<f32>(0.0), 1.0, 1e6);
  }
  if (use_near_root) {
    let e2_true = dot(eye_world, eye_world);
    let r_pad = r_shell + 0.35;
    if (e2_true <= r_pad * r_pad) {
      return ShellHit3D(ray_dir, eye_world, 1.0, -1.0);
    }
    let b_n = dot(eye_world, ray_dir);
    let c_n = e2_true - r_shell * r_shell;
    let disc = b_n * b_n - c_n;
    if (disc <= 1e-5) {
      return ShellHit3D(ray_dir, eye_world, 1.0, -1.0);
    }
    let t_near = -b_n - sqrt(disc);
    if (t_near <= 0.25) {
      return ShellHit3D(ray_dir, eye_world, 1.0, -1.0);
    }
    let u_near = normalize(eye_world + t_near * ray_dir);
    let persp_near = clamp(r_shell / max(t_near, 0.28 * r_shell), 0.62, 2.55);
    return ShellHit3D(u_near, eye_world, persp_near, t_near);
  }
  let max_e = 0.45 * r_shell;
  let e2 = dot(eye_world, eye_world);
  let eye_eff = eye_world * inverseSqrt(1.0 + e2 / max(max_e * max_e, 1e-4));
  let b = dot(eye_eff, ray_dir);
  let c = dot(eye_eff, eye_eff) - r_shell * r_shell;
  let t_hit = -b + sqrt(max(b * b - c, 1e-4));
  let u_dir = normalize(eye_eff + t_hit * ray_dir);
  let persp_scale = clamp(r_shell / max(t_hit, 0.28 * r_shell), 0.58, 2.55);
  return ShellHit3D(u_dir, eye_eff, persp_scale, t_hit);
}

fn intersect_world_shell_3d(eye_world: vec3<f32>, ray_dir: vec3<f32>, r_shell: f32) -> ShellHit3D {
  return intersect_world_shell_3d_ex(eye_world, ray_dir, r_shell, false);
}

// Exact 3D line-of-sight dust transmittance T_star(eye -> star_pos) for Milky Way & background shell stars:
//   1. t_star <= t_box_enter (true foreground star in front of galaxy): 0 taps -> T = 1.0
//   2. t_star >= t_box_exit (star behind galaxy): 1 full-res read of `fg_trans` at `star_px` (the star's own
//      projected pixel, NOT `p_px`!), preserving razor-sharp 1080p dark Bok globule voids & stopping behind-dust
//      stars from poking phantom spikes out into adjacent clear gaps!
//   3. t_box_enter < t_star < t_box_exit (camera inside S5 disc): 4-point Gauss-Legendre `t_ext3d` integral!
fn star_los_transmittance_world(
  eye_world: vec3<f32>,
  star_ray: vec3<f32>,
  t_star: f32,
  star_px: vec2<f32>,
  w_u: u32,
  h_u: u32,
) -> vec3<f32> {
  if (obs.flux_cfg.w < 0.5 || u_vol.casc0_center.w <= 1e-5 || t_star <= 1e-4) {
    return vec3<f32>(1.0);
  }
  let e0_xy = 1.0 / max(u_vol.casc0_center.w, 1e-5);
  let e0_z = 1.0 / max(u_vol.casc_z_cfg.x, 1e-5);
  let b_min = u_vol.casc0_center.xyz - vec3<f32>(e0_xy, e0_xy, e0_z);
  let b_max = u_vol.casc0_center.xyz + vec3<f32>(e0_xy, e0_xy, e0_z);

  let inv_d = vec3<f32>(
    1.0 / select(min(star_ray.x, -1e-6), max(star_ray.x, 1e-6), star_ray.x >= 0.0),
    1.0 / select(min(star_ray.y, -1e-6), max(star_ray.y, 1e-6), star_ray.y >= 0.0),
    1.0 / select(min(star_ray.z, -1e-6), max(star_ray.z, 1e-6), star_ray.z >= 0.0),
  );
  let tb0 = (b_min - eye_world) * inv_d;
  let tb1 = (b_max - eye_world) * inv_d;
  let t_enter_raw = max(min(tb0.x, tb1.x), max(min(tb0.y, tb1.y), min(tb0.z, tb1.z)));
  let t_exit_raw = min(max(tb0.x, tb1.x), min(max(tb0.y, tb1.y), max(tb0.z, tb1.z)));

  if (t_exit_raw <= max(t_enter_raw, 0.0) + 1e-4 || t_star <= max(t_enter_raw, 0.0) + 1e-4) {
    return vec3<f32>(1.0);
  }

  let sx_i = i32(floor(star_px.x));
  let sy_i = i32(floor(star_px.y));
  let in_screen = sx_i >= 0 && sx_i < i32(w_u) && sy_i >= 0 && sy_i < i32(h_u);
  if (t_star >= t_exit_raw && in_screen) {
    let tr_s = fg_trans[u32(sy_i) * w_u + u32(sx_i)].xyz;
    return clamp(tr_s, vec3<f32>(0.0), vec3<f32>(1.0));
  }

  let t0 = max(t_enter_raw, 0.0);
  let t1 = min(t_star, t_exit_raw);
  let span = max(t1 - t0, 0.0);
  if (span <= 1e-4) {
    return vec3<f32>(1.0);
  }
  let mp_u = array<f32, 5>(0.10, 0.30, 0.50, 0.70, 0.90);
  var tau_v = 0.0;
  for (var s: u32 = 0u; s < 5u; s = s + 1u) {
    let p_s = eye_world + star_ray * (t0 + span * mp_u[s]);
    let kv = sample_ext3d_dual(
      t_ext3d,
      s_ext3d,
      p_s,
      u_vol.casc0_center,
      u_vol.casc1_center,
      u_vol.casc_z_cfg,
      0.0,
    );
    tau_v = tau_v + kv * 0.20;
  }
  return exp(-min((tau_v * span) * obs.k_ext_flags.xyz, vec3<f32>(28.0)));
}

fn pixel_to_world_dir(p_px: vec2<f32>) -> vec3<f32> {
  let cx = obs.cam_r0.w;
  let cy = obs.cam_r1.w;
  let fp = sky_focal_and_pan_px();
  let dv = normalize(vec3<f32>((p_px.x - cx + fp.y) / fp.x, (p_px.y - cy + fp.z) / fp.x, -1.0));
  return normalize(
    vec3<f32>(
      dot(obs.inv_cam_r0.xyz, dv),
      dot(obs.inv_cam_r1.xyz, dv),
      dot(obs.inv_cam_r2.xyz, dv),
    ),
  );
}

fn world_dir_to_pixel(s_dir: vec3<f32>) -> vec3<f32> {
  let sv = vec3<f32>(
    dot(obs.cam_r0.xyz, s_dir),
    dot(obs.cam_r1.xyz, s_dir),
    dot(obs.cam_r2.xyz, s_dir),
  );
  if (sv.z >= -0.04) {
    return vec3<f32>(-1e6, -1e6, -1.0);
  }
  let fp = sky_focal_and_pan_px();
  let inv_z = 1.0 / (-sv.z);
  return vec3<f32>(
    obs.cam_r0.w - fp.y + fp.x * sv.x * inv_z,
    obs.cam_r1.w - fp.z + fp.x * sv.y * inv_z,
    -sv.z,
  );
}

// Keeton (2001, Eqs. 23-25) Non-Singular Isothermal Ellipsoid deflection (px)
fn nie_deflection_px(
  dtheta: vec2<f32>,
  theta_e: f32,
  q_in: f32,
  s_c: f32,
  cos_pa: f32,
  sin_pa: f32,
) -> vec2<f32> {
  if (theta_e <= 1e-3) {
    return vec2<f32>(0.0);
  }
  let q = clamp(q_in, 0.15, 0.9999);
  let t1 = cos_pa * dtheta.x + sin_pa * dtheta.y;
  let t2 = -sin_pa * dtheta.x + cos_pa * dtheta.y;

  var a1 = 0.0;
  var a2 = 0.0;
  if (q > 0.998) {
    let r2 = t1 * t1 + t2 * t2;
    let fac = theta_e * (sqrt(r2 + s_c * s_c) - s_c) / max(r2, 1e-4);
    a1 = fac * t1;
    a2 = fac * t2;
  } else {
    let e = sqrt(max(1.0 - q * q, 1e-6));
    let psi = sqrt(q * q * (s_c * s_c + t1 * t1) + t2 * t2);
    let denom1 = max(q * q * s_c + psi, 1e-5);
    let denom2 = max(s_c + psi, 1e-5);
    let pref = (theta_e * sqrt(q)) / e;
    a1 = pref * atan(e * t1 / denom1);
    let arg_h = clamp((e * t2) / denom2, -0.9995, 0.9995);
    a2 = pref * 0.5 * log((1.0 + arg_h) / (1.0 - arg_h));
  }
  return vec2<f32>(cos_pa * a1 - sin_pa * a2, sin_pa * a1 + cos_pa * a2);
}

fn cluster_subhalo_params(k: u32, seed: u32) -> vec4<f32> {
  let h = pcg3d_sky(seed + 71u, k * 37u + 11u, k * 97u + 23u);
  let r_hr = 0.62 + 1.68 * u32_to_u01(h.x);
  let ang = 6.2831853 * (f32(k) / 7.0 + 0.12 * (u32_to_u01(h.y) - 0.5));
  let s_px = max(u_sky.lens_cosmo_time.w, 16.0);
  let lx = r_hr * cos(ang) * s_px;
  let ly = r_hr * sin(ang) * s_px * 0.76;
  let c_pa = obs.lens_cfg1.x;
  let s_pa = obs.lens_cfg1.y;
  let dx = c_pa * lx - s_pa * ly;
  let dy = s_pa * lx + c_pa * ly;
  let mass_w = 0.16 + 0.22 * u32_to_u01(h.z);
  let te_sub = obs.lens_cfg0.y * mass_w;
  let re_px = max(0.11 * (0.7 + 0.8 * u32_to_u01(h.z)) * s_px, 2.5);
  return vec4<f32>(dx, dy, te_sub, re_px);
}

fn total_lens_deflection_px(p_px: vec2<f32>) -> vec2<f32> {
  if (obs.lens_cfg0.x < 0.5) {
    return vec2<f32>(0.0);
  }
  let dt = p_px - u_sky.lens_centre.xy;
  var alpha = nie_deflection_px(
    dt,
    obs.lens_cfg0.y,
    obs.lens_cfg0.z,
    obs.lens_cfg0.w,
    obs.lens_cfg1.x,
    obs.lens_cfg1.y,
  );
  let g1 = obs.lens_cfg1.z;
  let g2 = obs.lens_cfg1.w;
  alpha = alpha + vec2<f32>(g1 * dt.x + g2 * dt.y, g2 * dt.x - g1 * dt.y);

  if (u_sky.lens_centre.z > 0.5) {
    let dt2 = p_px - u_sky.comp_and_src.xy;
    alpha = alpha + nie_deflection_px(dt2, u_sky.lens_centre.w, 0.85, obs.lens_cfg0.w * 0.7, 1.0, 0.0);
  }

  let lens_mode = u32(round(u_sky.band_lambdas_mode.w));
  if (lens_mode == 2u) {
    let seed = obs.counts_pad.y;
    for (var k: u32 = 0u; k < 7u; k = k + 1u) {
      let sh = cluster_subhalo_params(k, seed);
      let dts = dt - sh.xy;
      alpha = alpha + nie_deflection_px(dts, sh.z, 0.82, max(obs.lens_cfg0.w, 0.8), 1.0, 0.0);
    }
  }
  return alpha;
}

// Madau (1995) / Inoue et al. (2014) intergalactic neutral hydrogen Lyman-series & Lyman-limit transmission
fn madau_igm_transmission(lam_obs_um: f32, z_gal: f32) -> f32 {
  if (z_gal <= 0.05) {
    return 1.0;
  }
  let lam_rest = lam_obs_um / (1.0 + z_gal);
  if (lam_rest >= 0.1216) {
    return 1.0;
  }
  var tau_igm = 0.0;
  // Lyman-alpha forest blanketing (912 A < lam_rest < 1216 A)
  let zp1_lya = max(lam_obs_um / 0.121567, 1.0);
  tau_igm = tau_igm + 0.0036 * pow(zp1_lya, 3.46);
  if (lam_rest < 0.10257) {
    let zp1_lyb = max(lam_obs_um / 0.102572, 1.0);
    tau_igm = tau_igm + 0.0017 * pow(zp1_lyb, 3.46);
  }
  // Photoelectric Lyman-limit continuum break (lam_rest < 912 A -> Lyman-break dropout!)
  if (lam_rest < 0.09118) {
    let xc = max(lam_obs_um / 0.091175, 1.0);
    let xm = 1.0 + z_gal;
    tau_igm = tau_igm + 0.25 * pow(xc, 3.0) * (pow(xm, 0.46) - pow(xc, 0.46)) + 1.85 * pow(xm / 2.5, 2.2);
  }
  return exp(-min(tau_igm, 18.0));
}

fn eval_galaxy_sed_at_band(z_gal: f32, sed_kind: u32, lam_obs_um: f32) -> f32 {
  let lam_rest = lam_obs_um / max(1.0 + z_gal, 1.0);
  let igm = madau_igm_transmission(lam_obs_um, z_gal);
  if (igm <= 1e-5 || lam_rest < 0.075) {
    return 0.0;
  }
  var f_sed = 0.0;
  if (sed_kind == 0u) {
    // Passive early-type / elliptical (10 Gyr SSP: steep 4000 A break & NUV - r ~ 5.8 mag -> ~0.004x in UV!)
    if (lam_rest < 0.37) {
      let uv_t = clamp((lam_rest - 0.16) / 0.21, 0.0, 1.0);
      f_sed = 0.0018 + 0.042 * pow(uv_t, 2.6);
    } else if (lam_rest < 0.46) {
      f_sed = mix(0.044, 0.58, smoothstep(0.37, 0.45, lam_rest));
    } else if (lam_rest < 1.30) {
      f_sed = 0.58 + 0.82 * smoothstep(0.46, 1.15, lam_rest);
    } else {
      f_sed = 1.40 * pow(1.30 / max(lam_rest, 1.30), 1.45);
    }
  } else if (sed_kind == 1u) {
    // Intermediate dust-reddened spiral (Calzetti-attenuated UV, warm-white optical, DL07 PAH MIR)
    if (lam_rest < 0.37) {
      f_sed = 0.22 + 0.34 * smoothstep(0.13, 0.36, lam_rest);
    } else if (lam_rest < 1.4) {
      f_sed = 0.62 + 0.46 * smoothstep(0.37, 0.85, lam_rest);
    } else if (lam_rest < 4.5) {
      f_sed = 1.05 * pow(1.4 / lam_rest, 1.15);
    } else {
      let pah_peak = 0.85 * exp(-pow((lam_rest - 8.5) / 3.2, 2.0));
      f_sed = 0.34 + pah_peak + 0.35 * smoothstep(12.0, 24.0, lam_rest);
    }
  } else {
    // Star-forming late-type / dwarf (strong UV continuum + moderate Balmer/[O III], Calzetti E(B-V)~0.15)
    if (lam_rest < 0.42) {
      f_sed = 0.68 + 0.24 * smoothstep(0.14, 0.38, lam_rest);
    } else if (lam_rest < 2.5) {
      let ha_boost = 0.26 * exp(-pow((lam_rest - 0.656) / 0.055, 2.0));
      let oiii_boost = 0.22 * exp(-pow((lam_rest - 0.501) / 0.042, 2.0));
      f_sed = 0.78 * pow(0.42 / lam_rest, 0.62) + ha_boost + oiii_boost;
    } else {
      f_sed = 0.38 + 0.95 * smoothstep(4.5, 16.0, lam_rest);
    }
  }
  return f_sed * igm;
}

fn k_corrected_3band_rgb(z_gal: f32, sed_kind: u32) -> vec3<f32> {
  let lams = u_sky.band_lambdas_mode.xyz;
  return vec3<f32>(
    eval_galaxy_sed_at_band(z_gal, sed_kind, max(lams.x, 0.11)),
    eval_galaxy_sed_at_band(z_gal, sed_kind, max(lams.y, 0.11)),
    eval_galaxy_sed_at_band(z_gal, sed_kind, max(lams.z, 0.11)),
  );
}

// Fast 1-tap hardware-trilinear cosmic-web filament modulation (replaces 5x analytical vnoise3_f32!)
fn eval_cosmic_web_3d(u_dir: vec3<f32>, seed: u32) -> f32 {
  let off = seed_offset_uvw(seed);
  let tap = textureSampleLevel(t_turb3d, s_turb3d, u_dir * 0.42 + off, 0.0);
  let ridge = clamp(0.5 + 0.85 * (tap.x - 0.5) + 0.45 * (tap.z - 0.5), 0.0, 1.0);
  return pow(ridge, 2.15);
}

// Fast 2-tap hardware-trilinear Galactic Integrated Flux Nebula (IFN) dust cirrus
fn eval_galactic_cirrus_3d(u_dir: vec3<f32>, persp_scale: f32, lam_um: f32, seed: u32, strength: f32) -> vec4<f32> {
  if (strength <= 1e-3) {
    return vec4<f32>(0.0);
  }
  let gal_n = normalize(vec3<f32>(0.28, -0.46, 0.84));
  let lat_env = 0.35 + 0.65 * exp(-abs(dot(u_dir, gal_n)) * 2.2);
  let off = seed_offset_uvw(seed ^ 0x7f4a7c15u);
  let t0 = textureSampleLevel(t_turb3d, s_turb3d, u_dir * 0.38 + off, 0.0);
  let t1 = textureSampleLevel(t_turb3d, s_turb3d, u_dir * 1.12 + off * 1.73 + vec3<f32>(t0.w * 0.08), 0.0);
  let fbm = 0.62 * t0.w + 0.38 * t1.z;
  let wisp = pow(smoothstep(0.45, 0.84, fbm), 1.75) * lat_env * strength;
  if (wisp <= 1e-4) {
    return vec4<f32>(0.0);
  }
  let col_opt = vec3<f32>(0.32, 0.38, 0.52);
  let col_mir = vec3<f32>(0.95, 0.48, 0.22);
  let col = select(col_opt, col_mir, lam_um > 4.5);
  let amp = select(0.012, 0.026, lam_um > 4.5) * clamp(persp_scale, 0.75, 1.4);
  let tau = select(0.18, 0.03, lam_um > 2.0) * wisp;
  return vec4<f32>(col * (wisp * amp), tau);
}

fn eval_deep_field_shell_3d(
  eye_world: vec3<f32>,
  dir_bg: vec3<f32>,
  r_shell: f32,
  px_per_rad: f32,
  grid_res: f32,
  spawn_prob: f32,
  size_cells: f32,
  flux_scale: f32,
  z_min: f32,
  z_max: f32,
  pre_web: f32,
  seed_salt: u32,
  lam_um: f32,
) -> vec4<f32> {
  if (spawn_prob <= 1e-5) {
    return vec4<f32>(0.0);
  }
  let hit = intersect_world_shell_3d(eye_world, dir_bg, r_shell);
  let dir_s = hit.u_dir;
  let p3 = dir_s * grid_res;
  let fl_p3 = floor(p3);
  let base_c = vec3<i32>(fl_p3);
  let fr = p3 - fl_p3;
  let p_size = clamp(hit.persp_scale, 0.62, 1.45);
  let ang_scale = max((size_cells * p_size) / grid_res, 1e-5);
  let max_ang = ang_scale * 1.25;
  let max_chord = 4.1833 * max_ang;
  let max_chord2 = max_chord * max_chord;

  // Conservative half-cell reach pruning: accounts for both angular footprint AND |q_norm - grid_res| <= 0.5 radial band!
  let reach_v = 0.505 * abs(dir_s) + vec3<f32>(max_chord * grid_res + 0.02);
  let dx_lo = select(0, -1, fr.x <= reach_v.x);
  let dx_hi = select(0,  1, fr.x >= 1.0 - reach_v.x);
  let dy_lo = select(0, -1, fr.y <= reach_v.y);
  let dy_hi = select(0,  1, fr.y >= 1.0 - reach_v.y);
  let dz_lo = select(0, -1, fr.z <= reach_v.z);
  let dz_hi = select(0,  1, fr.z >= 1.0 - reach_v.z);

  let eff_spawn_thresh = min(spawn_prob * mix(0.14, 1.65, pre_web), 0.68);
  let flux_persp = pow(clamp(hit.persp_scale, 0.65, 2.0), 1.3);

  var acc_rgb = vec3<f32>(0.0);
  var acc_tau = 0.0;

  for (var dz: i32 = dz_lo; dz <= dz_hi; dz = dz + 1) {
    for (var dy: i32 = dy_lo; dy <= dy_hi; dy = dy + 1) {
      for (var dx: i32 = dx_lo; dx <= dx_hi; dx = dx + 1) {
        let cx = base_c.x + dx;
        let cy = base_c.y + dy;
        let cz = base_c.z + dz;
        let h0 = pcg3d_voxel(cx, cy, cz, seed_salt);
        let u_spawn = u32_to_u01(h0.x);
        if (u_spawn > eff_spawn_thresh) {
          continue;
        }
        let h1 = pcg3d_sky(h0.y, bitcast<u32>(cx) + 17u, bitcast<u32>(cy) + 31u);

        let q = vec3<f32>(
          f32(cx) + u32_to_u01(h0.y),
          f32(cy) + u32_to_u01(h0.z),
          f32(cz) + u32_to_u01(h1.x),
        );
        let q_norm = length(q);
        if (q_norm < grid_res - 0.5 || q_norm >= grid_res + 0.5) {
          continue;
        }
        let s_dir = q / max(q_norm, 1e-6);
        let diff = dir_s - s_dir;
        if (dot(diff, diff) > max_chord2) {
          continue;
        }
        let h2 = pcg3d_sky(h0.z, bitcast<u32>(cz) + 47u, h1.x);

        let rv = vec3<f32>(
          u32_to_u01(h1.y) * 2.0 - 1.0,
          u32_to_u01(h1.z) * 2.0 - 1.0,
          u32_to_u01(h2.x) * 2.0 - 1.0 + 0.0013,
        );
        var t1 = cross(s_dir, rv);
        if (dot(t1, t1) < 1e-5) {
          t1 = cross(
            s_dir,
            select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(s_dir.x) > 0.8),
          );
        }
        t1 = normalize(t1);
        let t2 = cross(s_dir, t1);

        let size_jit = 0.42 + 0.86 * pow(u32_to_u01(h1.y ^ h2.z), 1.65);
        let gal_ang_rad = ang_scale * size_jit;
        let rel = vec2<f32>(dot(diff, t1), dot(diff, t2)) / gal_ang_rad;
        let r2_rel = dot(rel, rel);
        if (r2_rel > 16.5) {
          continue;
        }

        let outer_taper = smoothstep(16.5, 9.0, r2_rel);
        // Uniform random 3D disc inclination -> broad distribution from thin edge-on streaks (q=0.14) to face-on ellipses!
        let q_ax = 0.14 + 0.84 * u32_to_u01(h2.y);
        let u_g = rel.x;
        let v_disc = rel.y / q_ax;
        let r_disc = sqrt(u_g * u_g + v_disc * v_disc + 0.025);
        let q_bulge = mix(0.65, 1.0, q_ax);
        let r_bulge = sqrt(u_g * u_g + (rel.y / q_bulge) * (rel.y / q_bulge) + 0.018);

        let z_gal = mix(z_min, z_max, pow(u32_to_u01(h2.z), 0.78));
        let early_thresh = mix(0.30, 0.60, pre_web);
        let is_early = u32_to_u01(h0.z) < early_thresh;
        let is_clumpy_irr = !is_early && (u32_to_u01(h1.z ^ h0.y) > 0.72);
        // Steep Schechter + group-brightest luminosity draw
        let u_lum_g = u32_to_u01(h0.x ^ h2.y);
        let lum_draw = 0.18 + 3.10 * pow(u_lum_g, 2.7) + select(0.0, 4.2 * pow((u_lum_g - 0.90) / 0.10, 2.2), u_lum_g > 0.90);
        // Cosmological AB f_nu Tolman dimming (1+z)^-3 combined with van der Wel+14 / Madau-Dickinson+14
        // cosmic-noon size-luminosity surface-brightness evolution (1 + min(z, 3.0))^1.95 so HUDF/JADES z=1..5 galaxies remain genuinely visible!
        let cosmic_sb_evol = pow(1.0 + min(z_gal, 3.0), 1.95);
        let tolman = cosmic_sb_evol / pow(1.0 + z_gal, 3.0);

        // Sub-pixel Nyquist anti-aliasing gate only below 2 px radius (keeps Mode A HST/JWST deep-field sharp!)
        let r_gal_px = gal_ang_rad * px_per_rad;
        let res_arm_gate = smoothstep(2.0, 4.5, r_gal_px);
        let res_knot_gate = smoothstep(3.2, 7.8, r_gal_px);

        var bulge_i = select(1.45, 0.42, is_clumpy_irr) * exp(-2.35 * pow(r_bulge, 0.66));
        var disc_i = exp(-1.28 * r_disc);
        var hii_i = 0.0;
        var gal_tau = 0.0;

        if (!is_early) {
          if (is_clumpy_irr && res_arm_gate > 1e-3) {
            // High-z / Cosmic-Noon clumpy chain & tadpole irregulars (HST UDF / JWST JADES morphology!)
            let cl_w = max(sin(u_g * 5.4 + 1.7 * cos(v_disc * 4.3)) * cos(v_disc * 4.9 - 1.4 * sin(u_g * 4.1)), 0.0);
            disc_i = disc_i * (0.62 + 1.25 * res_arm_gate * cl_w);
            hii_i = 1.15 * res_arm_gate * exp(-1.05 * r_disc) * pow(cl_w, 2.1);
          } else if (res_arm_gate > 1e-3) {
            let theta = atan2(v_disc, u_g);
            let wind = select(-1.0, 1.0, (h1.x & 256u) == 0u);
            let m_arms = select(2.0, 3.0, (h1.z & 7u) == 0u);
            let arm_phase = m_arms * (theta - wind * 2.45 * log(r_disc + 0.26));
            let arm_wave = max(cos(arm_phase), -0.45);
            disc_i = disc_i * (1.0 + 0.55 * res_arm_gate * smoothstep(0.18, 0.82, r_disc) * arm_wave);

            if (z_gal < 1.35 && res_knot_gate > 1e-3) {
              let knot_wave = max(
                sin(u_g * 7.5 + cos(v_disc * 6.8)) * cos(v_disc * 7.1 - sin(u_g * 6.3)),
                0.0,
              );
              hii_i =
                0.85 *
                res_knot_gate *
                exp(-1.15 * r_disc) *
                smoothstep(0.25, 0.85, r_disc) *
                max(arm_wave, 0.0) *
                pow(knot_wave, 2.6);
            }
          }

          let incl_sin = sqrt(max(1.0 - q_ax * q_ax, 0.0));
          if (incl_sin > 0.52 && lam_um < 3.5 && r_gal_px > 4.0) {
            let near_sign = select(-1.0, 1.0, (h2.x & 512u) == 0u);
            let lane_offset = near_sign * 0.14 * incl_sin * (1.0 - q_ax);
            let dy_lane = (rel.y - lane_offset) / max(0.065 + 0.14 * q_ax, 0.05);
            let lane_profile = exp(-dy_lane * dy_lane) * exp(-0.65 * abs(u_g));
            let dust_strength = clamp((incl_sin - 0.52) * 2.05, 0.0, 0.88) * smoothstep(4.0, 9.0, r_gal_px);
            let near_mask = smoothstep(-0.08, 0.16, rel.y * near_sign + 0.06);
            bulge_i = bulge_i * (1.0 - 0.84 * dust_strength * lane_profile * near_mask);
            disc_i = disc_i * (1.0 - 0.66 * dust_strength * lane_profile);
            gal_tau = 0.55 * dust_strength * lane_profile * outer_taper;
          } else {
            gal_tau = 0.12 * exp(-1.25 * r_disc) * outer_taper;
          }
        } else {
          disc_i = 0.34 * exp(-1.02 * r_bulge);
          gal_tau = 0.05 * exp(-1.6 * r_bulge) * outer_taper;
        }

        let col_disc = k_corrected_3band_rgb(z_gal, select(1u, 0u, is_early));
        let col_bulge = k_corrected_3band_rgb(min(z_gal + 0.35, 4.5), 0u);
        let col_hii = k_corrected_3band_rgb(z_gal, 2u);
        let scale_f = flux_scale * flux_persp * lum_draw * tolman * outer_taper;
        let gal_rgb =
          (col_bulge * bulge_i * 0.58 + col_disc * disc_i * 0.88 + col_hii * hii_i * 0.38) * scale_f;
        acc_rgb = acc_rgb + gal_rgb;
        acc_tau = acc_tau + gal_tau;
      }
    }
  }
  return vec4<f32>(acc_rgb, min(acc_tau, 3.2));
}

// Evaluate a calibrated background source galaxy with high-contrast JWST "Sparkler" star-forming knots!
fn eval_source_galaxy_at_dir(
  dir_bg: vec3<f32>,
  center_dir: vec3<f32>,
  ang_scale: f32,
  z_src: f32,
  q_incl: f32,
  rot_rad: f32,
  is_early: bool,
  flux_calib: f32,
) -> vec3<f32> {
  if (dot(dir_bg, center_dir) < 0.86) {
    return vec3<f32>(0.0);
  }
  let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(center_dir.z) > 0.9);
  let t_x = normalize(cross(up_ref, center_dir));
  let t_y = cross(center_dir, t_x);

  let dx = dot(dir_bg - center_dir, t_x) / max(ang_scale, 1e-4);
  let dy = dot(dir_bg - center_dir, t_y) / max(ang_scale, 1e-4);
  let cr = cos(rot_rad);
  let sr = sin(rot_rad);
  let u = cr * dx + sr * dy;
  let v = (-sr * dx + cr * dy) / max(q_incl, 0.25);
  let r2 = u * u + v * v;
  if (r2 > 14.5) {
    return vec3<f32>(0.0);
  }
  let env_outer = smoothstep(14.5, 3.8, r2);
  let r = sqrt(r2 + 0.014);

  if (is_early) {
    let col_e = k_corrected_3band_rgb(z_src, 0u);
    let prof = 1.65 * exp(-2.55 * pow(r, 0.58));
    return col_e * (prof * env_outer * flux_calib);
  }

  let th = atan2(v, u);
  let arm = 0.5 + 0.5 * cos(2.0 * (th - 2.55 * log(r + 0.24)));
  let clumps = pow(max(sin(u * 6.2 + cos(v * 6.8)) * cos(v * 5.9 - sin(u * 5.5)), 0.0), 2.8);
  // Crisp sub-arcsecond JWST "Sparkler" star-cluster beads embedded along the magnified tangential arc!
  let sparkler = pow(max(sin(u * 13.7 - cos(v * 11.9)) * cos(v * 12.8 + sin(u * 10.7)), 0.0), 7.0);
  let c_core = k_corrected_3band_rgb(z_src + 0.25, 0u);
  let c_arm = k_corrected_3band_rgb(z_src, 1u);
  let c_hii = k_corrected_3band_rgb(z_src, 2u);

  let core = 1.15 * exp(-2.9 * pow(r, 0.68));
  let disc = 0.72 * exp(-1.18 * r) * (0.46 + 0.96 * arm);
  let hii = exp(-1.02 * r) * (0.68 * arm * clumps + 1.55 * smoothstep(0.22, 0.85, arm) * sparkler);
  return (c_core * core + c_arm * disc + c_hii * hii) * (env_outer * flux_calib);
}

fn eval_calibrated_lensed_sources_rgss(p_px: vec2<f32>, alpha_center: vec2<f32>) -> vec3<f32> {
  if (obs.lens_cfg0.x < 0.5 || u_sky.comp_and_src.z < 0.5) {
    return vec3<f32>(0.0);
  }
  let dt_c = p_px - u_sky.lens_centre.xy;
  let max_lens_reach = max(obs.lens_cfg0.y * 4.4, 240.0);
  if (dot(dt_c, dt_c) > max_lens_reach * max_lens_reach) {
    return vec3<f32>(0.0);
  }

  let lens_mode = u32(round(u_sky.band_lambdas_mode.w));
  let src_dir = normalize(u_sky.source_dir_z.xyz);
  let z_src = u_sky.source_dir_z.w;
  let ang_scale = max(u_sky.comp_and_src.w, 1e-4);
  let flux_calib = max(u_sky.artefact_cfg.y, 1e-5);
  let m_time = u_sky.lens_cosmo_time.z;

  let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(src_dir.z) > 0.9);
  let t_x = normalize(cross(up_ref, src_dir));
  let t_y = cross(src_dir, t_x);

  let rgss = array<vec2<f32>, 4>(
    vec2<f32>(-0.375, -0.125),
    vec2<f32>(0.125, -0.375),
    vec2<f32>(0.375, 0.125),
    vec2<f32>(-0.125, 0.375),
  );

  let z_ratio = clamp(z_src / 1.85, 0.35, 2.4);
  var acc = vec3<f32>(0.0);
  for (var tap: u32 = 0u; tap < 4u; tap = tap + 1u) {
    let p_sub = p_px + rgss[tap];
    let alpha_sub = select(total_lens_deflection_px(p_sub), alpha_center, tap == 0u && lens_mode == 0u);

    if (lens_mode == 0u) {
      let dir_s = pixel_to_world_dir(p_sub - alpha_sub);
      acc = acc + eval_source_galaxy_at_dir(dir_s, src_dir, ang_scale, z_src, 0.68, 0.35, false, flux_calib);
    } else if (lens_mode == 1u) {
      let dir_s = pixel_to_world_dir(p_sub - alpha_sub);
      var tap_rgb = eval_source_galaxy_at_dir(
        dir_s, src_dir, ang_scale * 1.45, z_src, 0.75, 0.5, false, flux_calib * 0.42,
      );
      if (dot(dir_s, src_dir) > 0.94) {
        let qu = dot(dir_s - src_dir, t_x) / max(ang_scale * 0.24, 1e-4);
        let qv = dot(dir_s - src_dir, t_y) / max(ang_scale * 0.24, 1e-4);
        let qr2 = qu * qu + qv * qv;
        if (qr2 < 10.0) {
          let theta_norm = (p_sub - u_sky.lens_centre.xy) / max(obs.lens_cfg0.y, 8.0);
          let fermat_delay = 0.5 * dot(theta_norm, theta_norm) - length(theta_norm);
          let flare = 1.0 + 0.55 * sin(m_time * 0.85 - fermat_delay * 4.2);
          let qso_col = k_corrected_3band_rgb(z_src * 0.4, 2u) * vec3<f32>(0.78, 0.96, 1.38);
          let qso_prof = 6.5 * exp(-2.8 * qr2);
          tap_rgb = tap_rgb + qso_col * (qso_prof * flux_calib * flare);
        }
      }
      acc = acc + tap_rgb;
    } else if (lens_mode == 2u) {
      let dir1 = pixel_to_world_dir(p_sub - alpha_sub * 0.86);
      let dir2 = pixel_to_world_dir(p_sub - alpha_sub * 1.02);
      let dir3 = pixel_to_world_dir(p_sub - alpha_sub * 1.14);
      let c1 = normalize(src_dir + t_x * (ang_scale * 0.95) - t_y * (ang_scale * 0.45));
      let c2 = normalize(src_dir - t_x * (ang_scale * 0.55) + t_y * (ang_scale * 0.82));
      let c3 = normalize(src_dir + t_x * (ang_scale * 0.25) + t_y * (ang_scale * 0.35));
      acc = acc +
        eval_source_galaxy_at_dir(dir1, c1, ang_scale * 0.92, 1.35 * z_ratio, 0.55, 0.9, false, flux_calib * 1.08) +
        eval_source_galaxy_at_dir(dir2, c2, ang_scale * 0.78, 2.25 * z_ratio, 0.65, -0.5, false, flux_calib * 0.88) +
        eval_source_galaxy_at_dir(dir3, c3, ang_scale * 0.65, 3.35 * z_ratio, 0.78, 0.2, true, flux_calib * 0.75);
    } else {
      let eta_in = clamp(u_sky.lens_cosmo_time.y, 0.48, 0.82);
      let p_in_img = p_sub - alpha_sub * eta_in;
      let dir_in = pixel_to_world_dir(p_in_img);
      let c_in = normalize(src_dir + t_x * (ang_scale * 0.12));
      var tap_rgb = eval_source_galaxy_at_dir(
        dir_in, c_in, ang_scale * 0.85, 0.61, 0.82, 0.2, true, flux_calib * 1.18,
      );
      let inner_proj = world_dir_to_pixel(c_in);
      var alpha_compound = alpha_sub;
      if (inner_proj.z > 0.0) {
        let dt_in = p_in_img - inner_proj.xy;
        alpha_compound = alpha_compound + nie_deflection_px(dt_in, obs.lens_cfg0.y * 0.22, 0.86, 1.5, 1.0, 0.0);
      }
      let dir_out = pixel_to_world_dir(p_sub - alpha_compound * 1.08);
      let c_out = normalize(src_dir - t_y * (ang_scale * 0.16));
      let z_outer = max(0.95 + 0.58 * z_src, 1.25);
      tap_rgb = tap_rgb + eval_source_galaxy_at_dir(
        dir_out, c_out, ang_scale * 0.95, z_outer, 0.62, -0.7, false, flux_calib * 0.92,
      );
      acc = acc + tap_rgb;
    }
  }
  var out_lens = acc * 0.25;

  // Image-plane Newton-solved Einstein-Cross Quasar images -> straight, camera-aligned Fraunhofer `|FFT(pupil(lambda))|^2`
  // diffraction spikes, optical rings & CCD bleed on ALL 4 lensed quasar images (attenuated downstream by foreground lens dust `t_fg`!)
  if (lens_mode == 1u && obs.counts_pad.z == 1u && obs.lens_cfg0.y > 4.0) {
    let src_proj = world_dir_to_pixel(src_dir);
    if (src_proj.z > 0.0) {
      let beta_px = src_proj.xy;
      let r_e = obs.lens_cfg0.y;
      let e_maj = vec2<f32>(obs.lens_cfg1.x, obs.lens_cfg1.y);
      let e_min = vec2<f32>(-obs.lens_cfg1.y, obs.lens_cfg1.x);
      let seeds = array<vec2<f32>, 4>(
        u_sky.lens_centre.xy + e_maj * (r_e * 1.14),
        u_sky.lens_centre.xy - e_maj * (r_e * 1.14),
        u_sky.lens_centre.xy + e_min * (r_e * 0.86),
        u_sky.lens_centre.xy - e_min * (r_e * 0.86),
      );
      let qso_col = k_corrected_3band_rgb(z_src * 0.4, 2u) * vec3<f32>(0.82, 0.98, 1.36);
      let q_sp_mode = u32(round(obs.sky_cfg.z));
      let q_sp_str = obs.sky_cfg.w;
      var roots = array<vec2<f32>, 4>(vec2<f32>(-1e6), vec2<f32>(-1e6), vec2<f32>(-1e6), vec2<f32>(-1e6));
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        var th = seeds[k];
        var det_j = 1.0;
        for (var it: u32 = 0u; it < 5u; it = it + 1u) {
          let a_c = total_lens_deflection_px(th);
          let f_err = th - a_c - beta_px;
          let ax = (total_lens_deflection_px(th + vec2<f32>(0.75, 0.0)) - a_c) * (1.0 / 0.75);
          let ay = (total_lens_deflection_px(th + vec2<f32>(0.0, 0.75)) - a_c) * (1.0 / 0.75);
          let j00 = 1.0 - ax.x;
          let j01 = -ay.x;
          let j10 = -ax.y;
          let j11 = 1.0 - ay.y;
          det_j = j00 * j11 - j01 * j10;
          if (abs(det_j) < 1e-4) {
            break;
          }
          let inv_d = 1.0 / det_j;
          let step = vec2<f32>(j11 * f_err.x - j01 * f_err.y, -j10 * f_err.x + j00 * f_err.y) * inv_d;
          th = th - clamp(step, vec2<f32>(-r_e * 0.55), vec2<f32>(r_e * 0.55));
        }
        let res_err = th - total_lens_deflection_px(th) - beta_px;
        var dup = false;
        for (var prev: u32 = 0u; prev < k; prev = prev + 1u) {
          let dp_r = th - roots[prev];
          if (dot(dp_r, dp_r) < 49.0) {
            dup = true;
          }
        }
        if (!dup && dot(res_err, res_err) < 9.0) {
          roots[k] = th;
          let d_qso = p_px - th;
          if (abs(d_qso.x) < 118.0 && abs(d_qso.y) < 118.0) {
            let theta_n = (th - u_sky.lens_centre.xy) / max(r_e, 8.0);
            let fermat_d = 0.5 * dot(theta_n, theta_n) - length(theta_n);
            let flare_k = 1.0 + 0.55 * sin(m_time * 0.85 - fermat_d * 4.2);
            let mag_k = clamp(1.0 / max(abs(det_j), 0.14), 0.6, 8.5);
            let qso_lum = flux_calib * flare_k * mag_k * 24.0;
            out_lens = out_lens + eval_diffraction_psf_ex(
              d_qso, qso_col, qso_lum, q_sp_mode, q_sp_str, 112.0, true, u_sky.sky_fx_cfg.z, u_sky.sky_fx_cfg.w,
            );
          }
        }
      }
    }
  }
  return out_lens;
}

fn eval_cluster_member_galaxies(p_px: vec2<f32>) -> vec3<f32> {
  if (obs.lens_cfg0.x < 0.5 || u32(round(u_sky.band_lambdas_mode.w)) != 2u) {
    return vec3<f32>(0.0);
  }
  let dt = p_px - u_sky.lens_centre.xy;
  let seed = obs.counts_pad.y;
  let col_mem = k_corrected_3band_rgb(0.24, 0u);
  let calib = max(u_sky.artefact_cfg.y, 1e-5) * 1.35;
  var acc = vec3<f32>(0.0);
  for (var k: u32 = 0u; k < 7u; k = k + 1u) {
    let sh = cluster_subhalo_params(k, seed);
    let h = pcg3d_sky(seed + 199u, k + 3u, k * 17u);
    let ang = u32_to_u01(h.x) * 3.14159;
    let q_m = 0.58 + 0.38 * u32_to_u01(h.y);
    let rel = dt - sh.xy;
    let u = (cos(ang) * rel.x + sin(ang) * rel.y) / sh.w;
    let v = (-sin(ang) * rel.x + cos(ang) * rel.y) / (sh.w * q_m);
    let r = sqrt(u * u + v * v + 0.008);
    if (r < 7.5) {
      let prof = exp(-2.65 * pow(r, 0.52)) * smoothstep(7.5, 3.5, r);
      acc = acc + col_mem * (prof * calib * (0.65 + 0.55 * u32_to_u01(h.z)));
    }
  }
  return acc;
}

// Planck B_nu(T_eff, lambda) + Kurucz Fe II / Mg II UV metal line-blanketing normalised at V = 0.55 um
fn planck_fnu_norm_v(teff_k: f32, lam_um: f32) -> f32 {
  let lam = clamp(lam_um, 0.09, 500.0);
  let x = clamp(14387.77 / (lam * teff_k), 0.02, 42.0);
  let xv = clamp(14387.77 / (0.55 * teff_k), 0.02, 42.0);
  let b_lam = pow(0.55 / lam, 3.0) * (exp(xv) - 1.0) / max(exp(x) - 1.0, 1e-12);
  // Kurucz UV metal line blanketing below 0.36 um for cool/solar stars (T_eff < 8500 K)
  var uv_blanket = 1.0;
  if (lam < 0.34 && teff_k < 9500.0) {
    let t_ratio = clamp(5800.0 / max(teff_k, 2800.0), 0.3, 2.5);
    let dl = (0.34 - lam) / 0.14;
    let tau_bl = 0.78 * dl * dl * pow(t_ratio, 3.2);
    uv_blanket = exp(-min(tau_bl, 18.0));
  }
  return b_lam * uv_blanket;
}

// High-Galactic-latitude Milky Way field star 3-band flux ratios (55% M/K, 35% G/F, 8.8% A, 1.2% faint hot WD/BHB)
fn star_teff_rgb_3band(u_imf: f32) -> vec4<f32> {
  var teff = 5600.0;
  var lum_mod = 1.0;
  if (u_imf < 0.55) {
    // Cool M & K dwarfs / K giants (3400 - 4650 K: golden-orange in optical, 10^-5..10^-4 in GALEX UV!)
    teff = mix(3400.0, 4650.0, u_imf / 0.55);
    lum_mod = 0.92;
  } else if (u_imf < 0.90) {
    // Solar G & F turnoff stars (5050 - 6500 K: warm ivory-yellow/white in optical, faint in NUV, ~0 in FUV)
    teff = mix(5050.0, 6500.0, (u_imf - 0.55) / 0.35);
    lum_mod = 1.08;
  } else if (u_imf < 0.988) {
    // Warm-white A / late-B stars (7100 - 9400 K)
    teff = mix(7100.0, 9400.0, (u_imf - 0.90) / 0.088);
    lum_mod = 0.95;
  } else {
    // Rare hot White Dwarfs / BHB halo stars (14500 - 23000 K: intrinsically faint in optical, visible in FUV/NUV!)
    teff = mix(14500.0, 23000.0, clamp((u_imf - 0.988) / 0.012, 0.0, 1.0));
    lum_mod = 0.18;
  }
  let lams = u_sky.band_lambdas_mode.xyz;
  let rgb = vec3<f32>(
    planck_fnu_norm_v(teff, max(lams.x, 0.11)),
    planck_fnu_norm_v(teff, max(lams.y, 0.11)),
    planck_fnu_norm_v(teff, max(lams.z, 0.11)),
  );
  return vec4<f32>(rgb, lum_mod);
}

// Evaluate polychromatic Fraunhofer Fourier-Optics PSF Sprite (`t_psf_sprite`: 512x256 Dual-Scale Atlas
// storing exact |FFT(pupil(lambda))|^2 + Racine/Sandin wide-angle scattering glare wing) + physical full-well
// detector saturation and CCD-only vertical charge bleeding, strictly scaled by post-extinction observed flux!
fn eval_diffraction_psf_ex(
  d_px: vec2<f32>,
  star_rgb: vec3<f32>,
  lum: f32,
  spike_mode: u32,
  spike_str: f32,
  max_r_px: f32,
  include_core: bool,
  star_rings: f32,
  ccd_bleed: f32,
) -> vec3<f32> {
  let max_c = max(star_rgb.x, max(star_rgb.y, star_rgb.z));
  let obs_lum = lum * max_c;
  if (obs_lum <= 1e-5) {
    return vec3<f32>(0.0);
  }
  let col_unit = star_rgb / max(max_c, 1e-6);

  let r2 = dot(d_px, d_px);
  let full_well_norm = max(u_cam_opt.opt0.y, 0.85);
  // Only render vertical CCD full-well bleed columns when `ccd_bleed` is explicitly enabled (never forced onto clean Mode A renders!)
  let eff_bleed_str = ccd_bleed;
  let has_bleed = eff_bleed_str > 0.01 && obs_lum > full_well_norm;
  if (!has_bleed && r2 > max_r_px * max_r_px) {
    return vec3<f32>(0.0);
  }
  let r_px = sqrt(r2);
  let outer_fade = smoothstep(max_r_px, max_r_px * 0.45, r_px);

  var out_rgb = vec3<f32>(0.0);
  let use_fourier = u_cam_opt.opt0.x > 0.5 && spike_mode != 3u && spike_str > 1e-3;

  if (use_fourier && r_px <= max_r_px) {
    let inner_half = max(u_cam_opt.opt3.z, 16.0);
    let outer_half = max(u_cam_opt.opt3.w, 64.0);
    var psf_samp = vec4<f32>(0.0);

    if (max(abs(d_px.x), abs(d_px.y)) < inner_half * 0.96) {
      let uv_in = vec2<f32>(
        0.25 + (d_px.x / (2.0 * inner_half)) * 0.492,
        0.5 + (d_px.y / (2.0 * inner_half)) * 0.984,
      );
      psf_samp = textureSampleLevel(t_psf_sprite, s_psf_sprite, uv_in, 0.0);
    }
    if (r_px > inner_half * 0.52) {
      let uv_out = vec2<f32>(
        0.75 + clamp(d_px.x / (2.0 * outer_half), -0.495, 0.495) * 0.984 * 0.5,
        0.5 + clamp(d_px.y / (2.0 * outer_half), -0.495, 0.495) * 0.984,
      );
      let psf_wide = textureSampleLevel(t_psf_sprite, s_psf_sprite, uv_out, 0.0);
      let w_wide = smoothstep(inner_half * 0.52, inner_half * 0.88, r_px);
      psf_samp = mix(psf_samp, psf_wide, w_wide);
    }

    // Undo fp16 subnormal guard factor (`1 / 64.0 = 0.015625`) to recover physical `I_psf(dx_px, dy_px)` (`px^-2`)!
    let psf_phys = psf_samp * 0.015625;
    let f_tot_star = select(obs_lum * 380.0, obs_lum, !include_core);
    let opt_gain = clamp(spike_str, 0.0, 1.6);

    // The point raster already deposited a pixel-integrated core. Apply the pupil PSF wings
    // outside that core with the post-extinction flux, including the atlas's optical aureole.
    let core_wing_handoff = select(1.0, smoothstep(0.55, 1.85, r_px), !include_core);
    let psf_wing_rgb = psf_phys.xyz * (opt_gain * core_wing_handoff);

    let r_sat = clamp(0.095 * pow(max(f_tot_star, 1.0), 0.34), 1.05, 10.5);
    let survey_detector = u32(round(u_sky.artefact_cfg.w)) != 0u;
    let bloom_gate = select(0.0, smoothstep(90.0, 440.0, f_tot_star), survey_detector);
    let bloom_col = mix(col_unit, vec3<f32>(1.0, 0.99, 0.97), smoothstep(260.0, 2800.0, f_tot_star) * 0.72);
    // Continuous two-component Moffat + exponential HDR optical glow on genuinely bright stars (keeps S3/S4 moderate stars razor-sharp!):
    let inner_bloom = min(f_tot_star * 0.0095, 18.0) * bloom_gate * opt_gain / pow(1.0 + (r2 / max(r_sat * r_sat * 1.15, 1.35)), 1.95);
    let wide_glow = min(f_tot_star * 0.00070, 0.85) * bloom_gate * opt_gain * exp(-r_px / max(r_sat * 2.45, 5.5)) / (1.0 + r2 * 0.012);

    if (!include_core) {
      out_rgb = out_rgb + (bloom_col * inner_bloom + col_unit * wide_glow) * outer_fade;
    } else {
      let shell_core = obs_lum * 1.85 * exp(-0.82 * r2) + inner_bloom + wide_glow;
      out_rgb = out_rgb + mix(col_unit, bloom_col, 0.55) * (shell_core * outer_fade);
    }
    out_rgb = out_rgb + (col_unit * psf_wing_rgb) * (f_tot_star * outer_fade);
  } else if (include_core && r_px <= max_r_px) {
    // Crisp 1.1-px diffraction-limited space-telescope point star core
    let core = obs_lum * (1.82 * exp(-0.96 * r2) + 0.042 / pow(1.0 + r2 * 0.36, 2.0)) * outer_fade;
    out_rgb = out_rgb + col_unit * core;
  }

  let eff_lum_norm = select(obs_lum, obs_lum * 0.008, !include_core);

  // Optional subtle dichroic filter ghost (strictly opt-in via `star_rings`, soft & translucent — never an opaque peach disc!)
  if (star_rings > 0.01 && eff_lum_norm > 6.5 && r_px <= max_r_px) {
    let over_gate = smoothstep(6.5, 18.0, eff_lum_norm);
    let r_pupil = clamp(7.0 * pow(eff_lum_norm, 0.32), 14.0, max_r_px * 0.36);
    let outer_edge = smoothstep(r_pupil * 1.14, r_pupil * 0.72, r_px);
    let inner_obst = smoothstep(r_pupil * 0.24, r_pupil * 0.44, r_px);
    let pupil_ghost = outer_edge * inner_obst;
    let ring_chroma = vec3<f32>(0.84, 0.94, 1.14);
    out_rgb = out_rgb + col_unit * ring_chroma * (min(eff_lum_norm, 18.0) * over_gate * star_rings * 0.0018 * pupil_ghost * outer_fade);
  }

  // Physical CCD vertical full-well charge bleed column (strictly post-extinction & CCD-only!)
  if (eff_bleed_str > 0.01 && eff_lum_norm > full_well_norm) {
    let excess_lum = max(eff_lum_norm - full_well_norm, 0.0);
    let bleed_len = min(34.0 * sqrt(excess_lum) * eff_bleed_str, 280.0);
    if (bleed_len > 1.5 && abs(d_px.x) < 2.1 && abs(d_px.y) < bleed_len) {
      let bx = exp(-d_px.x * d_px.x * 1.45);
      let by = smoothstep(bleed_len, bleed_len * 0.22, abs(d_px.y));
      let sat_col = mix(col_unit, vec3<f32>(1.0), 0.72);
      out_rgb = out_rgb + sat_col * (min(excess_lum, 18.0) * eff_bleed_str * 0.38 * bx * by);
    }
  }

  return out_rgb;
}

fn eval_stellar_shell_3d(
  eye_world: vec3<f32>,
  dir_world: vec3<f32>,
  r_shell: f32,
  use_near_root: bool,
  apply_gal_dust: bool,
  plane_lat_k: f32,
  p_px: vec2<f32>,
  px_per_rad: f32,
  grid_res: f32,
  spawn_prob: f32,
  lum_scale: f32,
  spike_mode: u32,
  spike_str: f32,
  star_rings: f32,
  ccd_bleed: f32,
  lam_um: f32,
  w_u: u32,
  h_u: u32,
  seed_salt: u32,
) -> vec3<f32> {
  if (spawn_prob <= 1e-5 || lum_scale <= 1e-5) {
    return vec3<f32>(0.0);
  }
  // Always enclose the camera across 4*pi steradians (never `use_near_root = true`, which created a finite 3D ball
  // silhouette that sliced & foreshortened star diffraction spikes/halos onto a curved 3D sphere at grazing angles!).
  let _unused_near = use_near_root;
  let hit = intersect_world_shell_3d_ex(eye_world, dir_world, r_shell, false);
  if (hit.t_hit < 0.0) {
    return vec3<f32>(0.0);
  }
  let dir_s = hit.u_dir;
  let p3 = dir_s * grid_res;
  let fl_p3 = floor(p3);
  let base_c = vec3<i32>(fl_p3);
  let fr = p3 - fl_p3;
  let max_ang_rad = 0.84 / grid_res;
  // Exact upper bound on world-sphere chord per camera radian: `||du_sphere / dd_cam|| <= (t_hit / r_shell) / cos(gamma)`
  // plus off-axis flat-sensor tangent factor `1 + r_scr^2 / f^2`, guaranteeing 100% pure 2D camera-facing screen-space
  // billboarding with ZERO oblique 3D sphere-surface clipping or foreshortening!
  let cos_gamma = select(max(dot(dir_s, dir_world), 0.65), 1.0, r_shell >= 1e5);
  let t_over_r = select(hit.t_hit / max(r_shell, 1e-3), 1.0, r_shell >= 1e5);
  let cam_to_sphere_jac = clamp(t_over_r / cos_gamma, 0.45, 2.25);
  let safe_px_bound = (max_ang_rad / cam_to_sphere_jac) * px_per_rad * 0.92;
  let has_wide_psf = (spike_str > 1e-3 && spike_mode != 3u) || star_rings > 0.01;
  let wide_r = select(min(144.0, safe_px_bound), min(116.0, safe_px_bound), spike_mode == 2u && u_cam_opt.opt0.x < 0.5);
  let max_r_px = select(min(7.5, safe_px_bound), wide_r, has_wide_psf);
  let has_bleed_shell = (ccd_bleed > 0.01 || u_cam_opt.opt0.z > 0.5) && lum_scale >= 0.8;
  let eff_reach_px = select(max_r_px, max(max_r_px, 280.0), has_bleed_shell);
  let eff_ang_rad = min(max_ang_rad, ((eff_reach_px + 4.0) / max(px_per_rad, 64.0)) * cam_to_sphere_jac * 1.15);
  let broad_chord2 = (eff_ang_rad * 1.18) * (eff_ang_rad * 1.18);
  let faint_ang_rad = min(max_ang_rad, (11.0 / max(px_per_rad, 64.0)) * cam_to_sphere_jac * 1.18);
  let faint_chord2 = faint_ang_rad * faint_ang_rad;

  let reach_v = 0.505 * abs(dir_s) + vec3<f32>(eff_ang_rad * grid_res + 0.035);
  let dx_lo = select(0, -1, fr.x <= reach_v.x);
  let dx_hi = select(0,  1, fr.x >= 1.0 - reach_v.x);
  let dy_lo = select(0, -1, fr.y <= reach_v.y);
  let dy_hi = select(0,  1, fr.y >= 1.0 - reach_v.y);
  let dz_lo = select(0, -1, fr.z <= reach_v.z);
  let dz_hi = select(0,  1, fr.z >= 1.0 - reach_v.z);

  let lum_persp = pow(clamp(hit.persp_scale, 0.62, 2.15), 1.35);
  var acc = vec3<f32>(0.0);

  for (var dz: i32 = dz_lo; dz <= dz_hi; dz = dz + 1) {
    for (var dy: i32 = dy_lo; dy <= dy_hi; dy = dy + 1) {
      for (var dx: i32 = dx_lo; dx <= dx_hi; dx = dx + 1) {
        let cx = base_c.x + dx;
        let cy = base_c.y + dy;
        let cz = base_c.z + dz;
        let h = pcg3d_voxel(cx, cy, cz, seed_salt);
        let q = vec3<f32>(
          f32(cx) + u32_to_u01(h.y),
          f32(cy) + u32_to_u01(h.z),
          f32(cz) + u32_to_u01(h.x ^ (h.y >> 3u)),
        );
        let q_norm = length(q);
        if (q_norm < grid_res - 0.5 || q_norm >= grid_res + 0.5) {
          continue;
        }
        let s_dir = q / max(q_norm, 1e-6);
        let lat_mod = select(1.0, 0.42 + 0.58 * exp(-abs(s_dir.z) * plane_lat_k), plane_lat_k > 0.01);
        if (u32_to_u01(h.x) > spawn_prob * lat_mod) {
          continue;
        }
        let h2 = pcg3d_sky(h.y, bitcast<u32>(cx) + 59u, bitcast<u32>(cy) + 83u);
        let u_bright = u32_to_u01(h2.x);
        let is_spiky_cand = has_wide_psf && u_bright > 0.72;
        let diff = dir_s - s_dir;
        // Conservative broad-phase only (generously padded by `cam_to_sphere_jac * 1.18`); exact PSF footprint
        // clipping happens strictly in 2D camera screen space `d_px` below so every star always faces the camera!
        let req_chord2 = select(faint_chord2, broad_chord2, is_spiky_cand);
        if (dot(diff, diff) > req_chord2) {
          continue;
        }
        let star_pos_w = s_dir * r_shell;
        let star_vec = star_pos_w - hit.eye_eff;
        let t_star_dist = select(length(star_vec), 1e6, r_shell >= 1e5);
        let star_ray = select(star_vec / max(t_star_dist, 1e-5), s_dir, r_shell >= 1e5);
        let star_proj = world_dir_to_pixel(star_ray);
        if (star_proj.z <= 0.0) {
          continue;
        }
        let min_wh_s = max(min(obs.screen_cfg.x, obs.screen_cfg.y), 1.0);
        let d_px_scale = select(1.0, 256.0 / min_wh_s, obs.counts_pad.z == 2u);
        let d_px = (p_px - star_proj.xy) * d_px_scale;
        if (!is_spiky_cand && dot(d_px, d_px) > 56.25) {
          continue;
        }

        // Foreground Milky Way observer stars (`apply_gal_dust == false`) sit at 50 pc - 3 kpc inside OUR Milky Way
        // (10^5x closer than an external 100-Mpc target galaxy -> T_los = 1.0, never occluded by external galaxy dust!),
        // whereas Target-Galaxy 3D disc/halo stars (`apply_gal_dust == true`) march exact 3D `t_ext3d` / `fg_trans`!
        var t_los_s = vec3<f32>(1.0);
        if (apply_gal_dust) {
          let los_vec = star_pos_w - eye_world;
          let t_los_dist = select(length(los_vec), 1e6, r_shell >= 1e5);
          let los_ray = select(los_vec / max(t_los_dist, 1e-5), s_dir, r_shell >= 1e5);
          t_los_s = star_los_transmittance_world(eye_world, los_ray, t_los_dist, star_proj.xy, w_u, h_u);
          if (max(t_los_s.x, max(t_los_s.y, t_los_s.z)) <= 1e-4) {
            continue;
          }
        }

        let s_spec = star_teff_rgb_3band(u32_to_u01(h2.y));
        // Steep Euclidean N(>F) ~ F^(-3/2) bright-star power-law on spiky shell candidates (`has_wide_psf && u_bright > 0.72`)
        // so genuinely bright foreground stars saturate their core and project long 80-140 px Fraunhofer spikes!
        let bright_tail = select(
          0.0,
          42.0 * pow((u_bright - 0.72) / 0.28, 2.35),
          is_spiky_cand,
        );
        let lum_int = lum_scale * lum_persp * s_spec.w * (0.085 + 2.4 * pow(u_bright, 4.5) + bright_tail);
        let s_rgb_obs = s_spec.xyz * t_los_s;
        let star_sp_str = select(0.0, spike_str * smoothstep(0.72, 0.86, u_bright), is_spiky_cand);
        let eff_rings = select(0.0, star_rings, is_spiky_cand && u_bright > 0.85);
        let eff_bleed = select(0.0, ccd_bleed, is_spiky_cand && u_bright > 0.85);
        let obs_peak = lum_int * max(s_rgb_obs.x, max(s_rgb_obs.y, s_rgb_obs.z));
        let star_r_lim = select(
          min(7.5, max_r_px),
          min(max_r_px, clamp(34.0 * sqrt(max(obs_peak, 0.25)), 42.0, max_r_px)),
          star_sp_str > 1e-3,
        );
        acc = acc + eval_diffraction_psf_ex(
          d_px, s_rgb_obs, lum_int, spike_mode, star_sp_str, star_r_lim, true, eff_rings, eff_bleed,
        );
      }
    }
  }
  return acc;
}

fn eval_detector_artefacts(p_px: vec2<f32>, screen_wh: vec2<f32>, seed: u32, mode_id: u32) -> vec3<f32> {
  if (mode_id == 0u) {
    return vec3<f32>(0.0);
  }
  let h0 = pcg3d_sky(seed + 401u, 19u, 73u);
  if (mode_id == 1u) {
    let ang = 0.42 + 0.75 * u32_to_u01(h0.x);
    let n_perp = vec2<f32>(-sin(ang), cos(ang));
    let t_dir = vec2<f32>(cos(ang), sin(ang));
    let anchor = screen_wh * vec2<f32>(0.5 + 0.22 * (u32_to_u01(h0.y) - 0.5), 0.5 + 0.22 * (u32_to_u01(h0.z) - 0.5));
    let d_perp = dot(p_px - anchor, n_perp);
    if (abs(d_perp) > 7.0) {
      return vec3<f32>(0.0);
    }
    let s_along = dot(p_px - anchor, t_dir);
    let glint = 0.65 + 0.55 * pow(0.5 + 0.5 * sin(s_along * 0.032 + u32_to_u01(h0.z) * 6.28), 3.0);
    let prof = exp(-d_perp * d_perp * 0.72) + 0.14 * exp(-d_perp * d_perp * 0.09);
    return vec3<f32>(0.96, 0.98, 1.05) * (prof * glint * 1.45);
  }
  if (mode_id == 2u) {
    let r_ghost = min(screen_wh.x, screen_wh.y) * (0.14 + 0.06 * u32_to_u01(h0.x));
    let g_ctr = screen_wh * vec2<f32>(0.34 + 0.32 * u32_to_u01(h0.y), 0.34 + 0.32 * u32_to_u01(h0.z));
    let dg = p_px - g_ctr;
    let rg = length(dg);
    if (rg > r_ghost * 1.25) {
      return vec3<f32>(0.0);
    }
    let outer_edge = smoothstep(r_ghost * 1.04, r_ghost * 0.92, rg);
    let inner_hole = smoothstep(r_ghost * 0.30, r_ghost * 0.40, rg);
    let rim_bright = 1.0 + 1.35 * exp(-pow((rg - r_ghost * 0.94) / max(r_ghost * 0.05, 1.5), 2.0));
    let spider_cut = 1.0 - 0.55 * max(
      exp(-pow((dg.x + dg.y) * 0.35, 2.0)),
      exp(-pow((dg.x - dg.y) * 0.35, 2.0)),
    );
    let pupil = outer_edge * inner_hole * rim_bright * spider_cut;
    return vec3<f32>(0.36, 0.52, 0.78) * (pupil * 0.22);
  }
  var cr_acc = vec3<f32>(0.0);
  for (var k: u32 = 0u; k < 7u; k = k + 1u) {
    let hc = pcg3d_sky(seed + 887u, k * 53u + 7u, k * 131u + 29u);
    let c0 = screen_wh * vec2<f32>(0.12 + 0.76 * u32_to_u01(hc.x), 0.12 + 0.76 * u32_to_u01(hc.y));
    let c_ang = u32_to_u01(hc.z) * 6.2831853;
    let c_len = 8.0 + 34.0 * u32_to_u01(hc.x ^ hc.z);
    let dir_c = vec2<f32>(cos(c_ang), sin(c_ang));
    let rel = p_px - c0;
    let t_seg = clamp(dot(rel, dir_c), 0.0, c_len);
    let dist2 = dot(rel - dir_c * t_seg, rel - dir_c * t_seg);
    if (dist2 < 4.5) {
      let bead = 0.75 + 0.45 * sin(t_seg * 1.9);
      cr_acc = cr_acc + vec3<f32>(0.95, 1.05, 0.88) * (exp(-dist2 * 1.65) * bead * 2.6);
    }
  }
  return cr_acc;
}

fn colormap_inferno(t_in: f32) -> vec3<f32> {
  let t = clamp(t_in, 0.0, 1.0);
  let c0 = vec3<f32>(0.02, 0.01, 0.08);
  let c1 = vec3<f32>(0.42, 0.08, 0.48);
  let c2 = vec3<f32>(0.88, 0.34, 0.16);
  let c3 = vec3<f32>(0.99, 0.94, 0.48);
  if (t < 0.35) { return mix(c0, c1, t / 0.35); }
  if (t < 0.72) { return mix(c1, c2, (t - 0.35) / 0.37); }
  return mix(c2, c3, (t - 0.72) / 0.28);
}

fn colormap_turbo(t_in: f32) -> vec3<f32> {
  let t = clamp(t_in, 0.0, 1.0);
  return clamp(
    vec3<f32>(
      0.1357 + t * (4.6153 + t * (-42.6603 + t * (132.1311 + t * (-152.9423 + t * 59.2864)))),
      0.0914 + t * (2.1942 + t * (4.8430 + t * (-14.1850 + t * (4.2773 + t * 2.8296)))),
      0.1067 + t * (12.6419 + t * (-60.5820 + t * (110.3628 + t * (-89.9031 + t * 27.3482)))),
    ),
    vec3<f32>(0.0),
    vec3<f32>(1.0),
  );
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let w_u = u32(obs.screen_cfg.x);
  let h_u = u32(obs.screen_cfg.y);
  let px = min(u32(floor(in.pos.x)), w_u - 1u);
  let py = min(u32(floor(in.pos.y)), h_u - 1u);
  let pix_idx = py * w_u + px;

  let em = fg_emission[pix_idx];
  let tr = fg_trans[pix_idx];
  var i_fg = max(em.xyz, vec3<f32>(0.0));
  let tau_v = em.w;
  let t_fg = clamp(tr.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let overdraw = tr.w;

  if (obs.counts_pad.z == 0u) {
    return vec4<f32>(i_fg, 1.0);
  }

  if (obs.counts_pad.z == 2u && obs.counts_pad.w == 1u) {
    let min_wh = max(min(obs.screen_cfg.x, obs.screen_cfg.y), 1.0);
    let px_area_scale = (256.0 / min_wh) * (256.0 / min_wh);
    return vec4<f32>(i_fg * px_area_scale, tau_v);
  }

  let debug_mode = obs.counts_pad.w;
  if (debug_mode == 1u) {
    return vec4<f32>(colormap_inferno(1.0 - exp(-tau_v * 0.55)), 1.0);
  }
  if (debug_mode == 2u) {
    return vec4<f32>(t_fg, 1.0);
  }
  if (debug_mode == 5u) {
    return vec4<f32>(colormap_turbo(clamp(overdraw / 240.0, 0.0, 1.0)), 1.0);
  }

  let p_px = vec2<f32>(in.pos.x, in.pos.y);
  let seed = obs.counts_pad.y;

  // 4-Tap Optical-Depth-Guided Bilateral Upsample of Half-Res 3D Crepuscular God-Rays + Sub-Voxel Dust Silhouettes!
  let godray_str = u_vol.cfg0.y;
  if ((debug_mode == 0u || debug_mode == 6u) && godray_str > 1e-3) {
    let gr_dims = textureDimensions(t_godray_half);
    let max_gr = vec2<i32>(i32(gr_dims.x) - 1, i32(gr_dims.y) - 1);
    let gr_f = p_px * 0.5 - vec2<f32>(0.5);
    let gr_i0 = vec2<i32>(floor(gr_f));
    let gr_fr = clamp(gr_f - floor(gr_f), vec2<f32>(0.0), vec2<f32>(1.0));

    let c00 = clamp(gr_i0, vec2<i32>(0), max_gr);
    let c10 = clamp(gr_i0 + vec2<i32>(1, 0), vec2<i32>(0), max_gr);
    let c01 = clamp(gr_i0 + vec2<i32>(0, 1), vec2<i32>(0), max_gr);
    let c11 = clamp(gr_i0 + vec2<i32>(1, 1), vec2<i32>(0), max_gr);

    let g00 = textureLoad(t_godray_half, c00, 0);
    let g10 = textureLoad(t_godray_half, c10, 0);
    let g01 = textureLoad(t_godray_half, c01, 0);
    let g11 = textureLoad(t_godray_half, c11, 0);

    let w00 = (1.0 - gr_fr.x) * (1.0 - gr_fr.y) * exp(-abs(g00.w - tau_v) * 1.45);
    let w10 = gr_fr.x * (1.0 - gr_fr.y) * exp(-abs(g10.w - tau_v) * 1.45);
    let w01 = (1.0 - gr_fr.x) * gr_fr.y * exp(-abs(g01.w - tau_v) * 1.45);
    let w11 = gr_fr.x * gr_fr.y * exp(-abs(g11.w - tau_v) * 1.45);
    let w_sum = w00 + w10 + w01 + w11;

    var gr_samp = vec4<f32>(0.0);
    if (w_sum > 1e-5) {
      gr_samp = (g00 * w00 + g10 * w10 + g01 * w01 + g11 * w11) / w_sum;
    } else {
      gr_samp = mix(mix(g00, g10, gr_fr.x), mix(g01, g11, gr_fr.x), gr_fr.y);
    }

    // Sub-voxel full-res dust silhouette preservation (stamps crisp 1440x900 turbulent pillar silhouettes onto shafts!)
    let t_grid_est = exp(-min(gr_samp.w * obs.k_ext_flags.xyz, vec3<f32>(20.0)));
    let m_sil = clamp(t_fg / max(t_grid_est, vec3<f32>(0.14)), vec3<f32>(0.22), vec3<f32>(1.05));
    i_fg = i_fg + gr_samp.xyz * m_sil * godray_str;
  }

  // Global Focal-Plane Camera Core PSF (`opt2.z = excess_focal_psf_sigma_px`):
  // Convolves ALL foreground light emitters when aperture D is reduced, in JWST MIRI mid-IR (7.7-21 um),
  // ground seeing (SDSS 2.5m / DECam), GALEX UV MCP optics, or Human Eye (7 mm); 0.0 px at nominal space-telescope Mode A!
  let excess_psf_sig = u_cam_opt.opt2.z;
  if (debug_mode == 0u && obs.counts_pad.z == 1u && excess_psf_sig > 0.16) {
    let r1 = clamp(excess_psf_sig * 0.95, 0.45, 3.8);
    let r2_k = r1 * 1.41421356;
    let w_c = 0.34;
    let w_a = 0.115;
    let w_d = 0.05;
    let load_fg = vec2<i32>(i32(px), i32(py));
    let max_xy = vec2<i32>(i32(w_u) - 1, i32(h_u) - 1);
    let o_ax = i32(round(r1));
    let o_dg = max(1, i32(round(r2_k * 0.7071)));
    let p_n = clamp(load_fg + vec2<i32>(0, -o_ax), vec2<i32>(0), max_xy);
    let p_s = clamp(load_fg + vec2<i32>(0,  o_ax), vec2<i32>(0), max_xy);
    let p_e = clamp(load_fg + vec2<i32>( o_ax, 0), vec2<i32>(0), max_xy);
    let p_w = clamp(load_fg + vec2<i32>(-o_ax, 0), vec2<i32>(0), max_xy);
    let p_ne = clamp(load_fg + vec2<i32>( o_dg, -o_dg), vec2<i32>(0), max_xy);
    let p_nw = clamp(load_fg + vec2<i32>(-o_dg, -o_dg), vec2<i32>(0), max_xy);
    let p_se = clamp(load_fg + vec2<i32>( o_dg,  o_dg), vec2<i32>(0), max_xy);
    let p_sw = clamp(load_fg + vec2<i32>(-o_dg,  o_dg), vec2<i32>(0), max_xy);
    i_fg = i_fg * w_c +
      (max(fg_emission[u32(p_n.y) * w_u + u32(p_n.x)].xyz, vec3<f32>(0.0)) +
       max(fg_emission[u32(p_s.y) * w_u + u32(p_s.x)].xyz, vec3<f32>(0.0)) +
       max(fg_emission[u32(p_e.y) * w_u + u32(p_e.x)].xyz, vec3<f32>(0.0)) +
       max(fg_emission[u32(p_w.y) * w_u + u32(p_w.x)].xyz, vec3<f32>(0.0))) * w_a +
      (max(fg_emission[u32(p_ne.y) * w_u + u32(p_ne.x)].xyz, vec3<f32>(0.0)) +
       max(fg_emission[u32(p_nw.y) * w_u + u32(p_nw.x)].xyz, vec3<f32>(0.0)) +
       max(fg_emission[u32(p_se.y) * w_u + u32(p_se.x)].xyz, vec3<f32>(0.0)) +
       max(fg_emission[u32(p_sw.y) * w_u + u32(p_sw.x)].xyz, vec3<f32>(0.0))) * w_d;
  }

  // Global Extended-Source Telescope Optical Glare (`t_psf_sprite` Fraunhofer inner halo/vane glow across bright
  // extended galactic cores, bars & blazing H II complexes):
  // Uses a 3-radius continuous monotonic tap ladder (4.0, 8.5, 14.0 px) on EXTENDED surface brightness
  // (`min(src_c, src_adj)` filters out 1-px `POINT_STAR` impulses which already render exact `prepped_spikes`!)
  // and applies uniformly across the viewport (zero `local_fg_peak > 0.022` galaxy-disc silhouette clipping!).
  if (debug_mode == 0u && obs.counts_pad.z == 1u && u_cam_opt.opt0.x > 0.5 && obs.sky_cfg.w > 1e-3 && u32(round(obs.sky_cfg.z)) != 3u) {
    let inner_h = max(u_cam_opt.opt3.z, 16.0);
    let dirs4 = array<vec2<f32>, 4>(
      vec2<f32>(0.70710678, 0.70710678), vec2<f32>(-0.70710678, 0.70710678),
      vec2<f32>(0.70710678, -0.70710678), vec2<f32>(-0.70710678, -0.70710678),
    );
    let dirs6 = array<vec2<f32>, 6>(
      vec2<f32>(0.0, 1.0), vec2<f32>(0.0, -1.0),
      vec2<f32>(0.8660254, 0.5), vec2<f32>(-0.8660254, -0.5),
      vec2<f32>(0.8660254, -0.5), vec2<f32>(-0.8660254, 0.5),
    );
    let radii3 = array<f32, 3>(4.5, 9.0, 15.0);
    let r_weights3 = array<f32, 3>(0.52, 0.31, 0.17);
    let sp_m = u32(round(obs.sky_cfg.z));
    let is_hex_like = sp_m == 0u || sp_m == 4u || sp_m == 5u;
    let n_dirs = select(4u, 6u, is_hex_like);
    var glare_acc = vec3<f32>(0.0);
    let max_xy_g = vec2<i32>(i32(w_u) - 1, i32(h_u) - 1);
    let w_disp_peak = max(obs.display_weights.w, 1e-4);
    // Cheap 18-px bounding probe: only evaluate 3-radius directional taps if a bright extended core/bar is nearby!
    let p_pr0 = clamp(vec2<i32>(i32(px) + 9, i32(py)), vec2<i32>(0), max_xy_g);
    let p_pr1 = clamp(vec2<i32>(i32(px) - 9, i32(py)), vec2<i32>(0), max_xy_g);
    let p_pr2 = clamp(vec2<i32>(i32(px), i32(py) + 9), vec2<i32>(0), max_xy_g);
    let p_pr3 = clamp(vec2<i32>(i32(px), i32(py) - 9), vec2<i32>(0), max_xy_g);
    let near_peak = max(
      max(i_fg.x, max(i_fg.y, i_fg.z)),
      max(
        max(fg_emission[u32(p_pr0.y) * w_u + u32(p_pr0.x)].y, fg_emission[u32(p_pr1.y) * w_u + u32(p_pr1.x)].y),
        max(fg_emission[u32(p_pr2.y) * w_u + u32(p_pr2.x)].y, fg_emission[u32(p_pr3.y) * w_u + u32(p_pr3.x)].y),
      ),
    ) * w_disp_peak;
    if (near_peak > 1.45) {
      for (var d_i: u32 = 0u; d_i < n_dirs; d_i = d_i + 1u) {
        let dir_g = select(dirs4[min(d_i, 3u)], dirs6[d_i], is_hex_like);
        for (var r_i: u32 = 0u; r_i < 3u; r_i = r_i + 1u) {
          let d_off = dir_g * radii3[r_i];
          let s_xy = clamp(vec2<i32>(i32(round(p_px.x - d_off.x)), i32(round(p_px.y - d_off.y))), vec2<i32>(0), max_xy_g);
          let s_adj = clamp(s_xy + vec2<i32>(select(-2, 2, s_xy.x < 4), 0), vec2<i32>(0), max_xy_g);
          // Extended-emitter guard (`min(src_c, src_adj)`): rejects 1-px `POINT_STAR` cores so stars never get detached 15-px ghost dots!
          let src_e = min(
            max(fg_emission[u32(s_xy.y) * w_u + u32(s_xy.x)].xyz, vec3<f32>(0.0)),
            max(fg_emission[u32(s_adj.y) * w_u + u32(s_adj.x)].xyz, vec3<f32>(0.0)) * 1.35,
          );
          let src_disp = max(src_e.x, max(src_e.y, src_e.z)) * w_disp_peak;
          if (src_disp > 1.95) {
            let uv_g = vec2<f32>(
              0.25 + (d_off.x / (2.0 * inner_h)) * 0.492,
              0.5 + (d_off.y / (2.0 * inner_h)) * 0.984,
            );
            let psf_g = textureSampleLevel(t_psf_sprite, s_psf_sprite, uv_g, 0.0).xyz * 0.015625;
            let excess_w = smoothstep(1.95, 6.2, src_disp) * r_weights3[r_i];
            glare_acc = glare_acc + src_e * psf_g * (26.0 * excess_w * clamp(obs.sky_cfg.w, 0.0, 1.5));
          }
        }
      }
      i_fg = i_fg + glare_acc * 0.36;
    }
  }

  // Optional camera-velocity flight motion blur on linear foreground radiance (OFF by default: mb_v == (0, 0))
  if (debug_mode == 0u && obs.counts_pad.z == 1u) {
    let mb_v = u_cam_opt.opt2.xy;
    if (dot(mb_v, mb_v) > 0.35) {
      var mb_acc = i_fg * 0.36;
      let taps = array<f32, 4>(-1.0, -0.45, 0.45, 1.0);
      let ws = array<f32, 4>(0.12, 0.20, 0.20, 0.12);
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let sx_m = u32(clamp(i32(round(p_px.x + mb_v.x * taps[k])), 0, i32(w_u) - 1));
        let sy_m = u32(clamp(i32(round(p_px.y + mb_v.y * taps[k])), 0, i32(h_u) - 1));
        mb_acc = mb_acc + max(fg_emission[sy_m * w_u + sx_m].xyz, vec3<f32>(0.0)) * ws[k];
      }
      i_fg = mb_acc;
    }
  }

  // World-Locked 3D Tonry & Schneider (1988) Poisson SBF micro-star granulation on old spheroids & S5 nuclear bulges!
  // Silhouetted cleanly behind foreground dark dust (`t_fg`), giving S5 Galactic Centre views (`roman_30`) rich micro-star texture!
  let sbf_str = u_sky.sky_fx_cfg.x;
  if (debug_mode == 0u && obs.counts_pad.z == 1u && sbf_str > 0.01) {
    let fg_sum = i_fg.x + i_fg.y + i_fg.z;
    if (fg_sum > 2e-4) {
      let ellip_w = u_sky.artefact_cfg.z;
      // Warm stellar bulge gate (active on warm golden-amber bulge light in S2..S5 without adding noise to blue H II nebulae)
      let warm_gate = clamp((i_fg.x / max(i_fg.z * 1.05 + 1e-4, 1e-4)) - 0.62, 0.0, 1.0);
      let sbf_gate = max(ellip_w, warm_gate * 0.65 * clamp(0.35 + 0.65 * t_fg.x, 0.0, 1.0));
      if (sbf_gate > 0.02) {
        let dir_sbf = pixel_to_world_dir(p_px);
        let sbf_off = seed_offset_uvw(seed ^ 0x31415926u);
        let n_sbf1 = textureSampleLevel(t_turb3d, s_turb3d, dir_sbf * 14.5 + sbf_off, 0.0).w - 0.5;
        let n_sbf2 = textureSampleLevel(t_turb3d, s_turb3d, dir_sbf * 41.0 + sbf_off * 1.63, 0.0).z - 0.5;
        let zoom_fade = smoothstep(0.7, 2.5, u_sky.wave_and_flags.w);
        let grain = (0.55 * n_sbf1 + 0.45 * n_sbf2) * sbf_str * sbf_gate * (0.048 + 0.095 * zoom_fade);
        let sqrt_i = sqrt(max(i_fg, vec3<f32>(1e-6)));
        i_fg = max(i_fg + sqrt_i * vec3<f32>(1.16, 0.97, 0.74) * grain, vec3<f32>(0.0));
      }
    }
  }

  var i_total = i_fg;
  var extra_disp_rgb = vec3<f32>(0.0);

  if (debug_mode == 0u) {
    let fp = sky_focal_and_pan_px();
    let px_per_rad = fp.x;
    let eye_3d = camera_eye_world_3d(obs);
    let alpha_px = total_lens_deflection_px(p_px);
    let has_lens = dot(alpha_px, alpha_px) > 1e-6;
    let dir_unlens = pixel_to_world_dir(p_px);
    let lam_um = u_sky.wave_and_flags.x;
    let dens_raw = clamp(u_sky.wave_and_flags.y, 0.0, 2.5);
    let bg_visible = max(t_fg.x, max(t_fg.y, t_fg.z)) > 1.5e-3;

    var i_bg = vec3<f32>(0.0);

    // Zero-floor continuous deep-field density: dens_raw == 0 => 100% pitch-black sky!
    // Skip occluded background sky shells behind opaque foreground dust (`max(t_fg) <= 1.5e-3`).
    if (bg_visible && obs.sky_cfg.x > 0.5 && dens_raw > 1e-4) {
      let dens = select(dens_raw, dens_raw * (dens_raw / 0.35), dens_raw < 0.35);
      var dir_bg_inf = dir_unlens;
      var dir_bg_deep = dir_unlens;
      var dir_bg_mid = dir_unlens;
      var dir_bg_near = dir_unlens;
      if (has_lens) {
        dir_bg_inf = pixel_to_world_dir(p_px - alpha_px);
        dir_bg_deep = pixel_to_world_dir(p_px - alpha_px * 0.88);
        dir_bg_mid = pixel_to_world_dir(p_px - alpha_px * 0.65);
        dir_bg_near = pixel_to_world_dir(p_px - alpha_px * 0.30);
      }

      let web_inf = eval_cosmic_web_3d(dir_bg_inf, seed ^ 0x10203040u);
      let hit_web_mid = intersect_world_shell_3d(eye_3d, dir_bg_mid, 152.0);
      let web_mid = eval_cosmic_web_3d(hit_web_mid.u_dir, seed ^ 0x50607080u);

      let void_sky = vec3<f32>(0.00004, 0.00004, 0.00005) * min(dens, 0.45);
      let web_col = k_corrected_3band_rgb(0.85, 0u) * 0.00065;
      // Linearly responsive deep-field density with smooth C1 ramp near 0 (dens_raw == 0 => exact 0.000 pitch-black!)
      let dens_eff = dens_raw * smoothstep(0.0, 0.06, dens_raw);
      i_bg = void_sky + web_col * (pow(0.45 * web_inf + 0.55 * web_mid, 1.65) * min(dens_eff, 1.35));

      // Layer 1 (Farthest: z = 0.04 .. 5.5 Cosmological Deep Field, strictly BEHIND target galaxy & lens!)
      // D4: High-z Early Universe / JADES / HUDF compact galaxies (z = 1.8 .. 5.5, soft 0.9-2.4 px knots, zero star spikes!)
      let sh4 = eval_deep_field_shell_3d(
        eye_3d, dir_bg_inf, 1e6, px_per_rad, 158.0, min(0.52 * dens_eff, 0.66), 0.115, 0.072, 1.80, 5.50, web_inf, seed ^ 0x9e3779b9u, lam_um,
      );
      i_bg = i_bg + sh4.xyz;

      i_bg = i_bg + eval_calibrated_lensed_sources_rgss(p_px, alpha_px);

      // D3: Cosmic Noon field & filament galaxy groups (z = 0.75 .. 2.10, 1.8-5.0 px discs, irregulars & red spheroids)
      let sh3 = eval_deep_field_shell_3d(
        eye_3d, dir_bg_deep, 390.0, px_per_rad, 98.0, min(0.42 * dens_eff, 0.58), 0.105, 0.102, 0.75, 2.10, web_inf, seed ^ 0x3c6ef372u, lam_um,
      );
      i_bg = i_bg * exp(-sh3.w) + sh3.xyz;

      // D2: Intermediate-z extragalactic field (z = 0.22 .. 0.85, 3.5-10 px inclined spirals, edge-on needles & ellipticals)
      let sh2 = eval_deep_field_shell_3d(
        eye_3d, dir_bg_mid, 152.0, px_per_rad, 54.0, min(0.30 * dens_eff, 0.48), 0.088, 0.138, 0.22, 0.85, web_mid, seed ^ 0x517cc1b7u, lam_um,
      );
      i_bg = i_bg * exp(-sh2.w) + sh2.xyz;

      // D1: Nearby background supercluster volume (z = 0.05 .. 0.24, 9-24 px resolved background spirals & lenticulars)
      let sh1 = eval_deep_field_shell_3d(
        eye_3d, dir_bg_near, 64.0, px_per_rad, 22.0, min(0.12 * dens_eff, 0.28), 0.078, 0.165, 0.05, 0.24, 0.5 * (web_inf + web_mid), seed ^ 0xbb67ae85u, lam_um,
      );
      i_bg = i_bg * exp(-sh1.w) + sh1.xyz;

      // D0: Local Galaxy Group / Cluster 3D Environment (`R = 26 h_R`, strong 3D parallax as you orbit/fly around
      // the target galaxy so the galaxy genuinely lives inside a 3D galaxy group rather than an infinite static skybox!)
      let sh0_group = eval_deep_field_shell_3d(
        eye_3d, dir_unlens, 26.0, px_per_rad, 11.5, min(0.065 * dens_eff, 0.16), 0.068, 0.195, 0.012, 0.055, 0.65, seed ^ 0x6a09e667u, lam_um,
      );
      i_bg = i_bg * exp(-sh0_group.w) + sh0_group.xyz;
    } else if (bg_visible) {
      i_bg = eval_calibrated_lensed_sources_rgss(p_px, alpha_px);
    }

    var i_cluster_members = vec3<f32>(0.0);
    if (bg_visible) {
      i_cluster_members = eval_cluster_member_galaxies(p_px);
    }

    let spike_mode = u32(round(obs.sky_cfg.z));
    let spike_str = select(obs.sky_cfg.w, 0.0, obs.counts_pad.z == 2u);
    let cirrus_str = u_sky.sky_fx_cfg.y;
    let star_rings = select(u_sky.sky_fx_cfg.z, 0.0, obs.counts_pad.z == 2u);
    let ccd_bleed = select(u_sky.sky_fx_cfg.w, 0.0, obs.counts_pad.z == 2u);
    let mode_b_active = u32(round(u_sky.artefact_cfg.w)) > 0u;

    let eye_r = length(eye_3d);
    // Physically grounded 3D observer location:
    // - Outside the galaxy (`eye_r > 3.2 h_R` or high above the disc `|eye_z| > 0.85 h_R`), the camera is in 3D
    //   intergalactic/intragroup space: NO giant Milky Way spiky foreground stars float around the galaxy in 3D!
    //   Instead, subtle 3D outer-halo / intragroup pinpoint stars (`R = 16 & 34 h_R`) + 3D Local-Group galaxies (`sh0_group`)
    //   provide rich multi-depth 3D parallax around the galaxy!
    // - ONLY when the camera physically enters the galaxy's stellar disc/bulge (`in_disc_w -> 1`, e.g. S5 Milky-Way-like
    //   views inside the plane!), nearby 3D in-galaxy stars surround the camera with bright near-field diffraction spikes!
    // - When `mode_b_active` is enabled ("View as SDSS / DECaLS / HST / JWST / Euclid / Roman"), the telescope observes
    //   from Earth/L2 through our Milky Way foreground, enabling the foreground Milky Way star & IFN cirrus layers!
    let r_cyl_eye = length(eye_3d.xy);
    let z_eff_eye = mix(abs(eye_3d.z), eye_r * 0.30, clamp(u_sky.artefact_cfg.z, 0.0, 1.0));
    let u_in_r = 1.0 - smoothstep(1.90, 3.35, r_cyl_eye);
    let u_in_z = 1.0 - smoothstep(0.28, 0.88, z_eff_eye);
    let in_disc_t = clamp(u_in_r * u_in_z, 0.0, 1.0);
    // C^2 quintic smooth transition into the stellar disc -> zero popping on S6 fly-throughs!
    let in_disc_w = in_disc_t * in_disc_t * in_disc_t * (in_disc_t * (in_disc_t * 6.0 - 15.0) + 10.0);

    // Mode A Extragalactic Skybox (`i_bg + i_cluster_members`):
    // Contains ONLY Cosmological Deep-Field galaxies (`z = 0.05..5.5`) and 3D neighboring group/cluster galaxies —
    // ZERO spherical skybox star shells! Every star in Mode A is a true 3D `ARCHETYPE_POINT_STAR` splat living
    // physically inside the 3D galaxy disc, spiral arms, bar, bulge, and 3D octree cells (`camera-starfield.ts`).
    var i_scene = i_fg + t_fg * (i_bg + i_cluster_members);

    // Layer 3 & 4 (Milky Way Observer Foreground — ONLY active when emulating an Earth/L2 survey cutout in Mode B!):
    let mw_obs_w = select(0.0, 1.0 - in_disc_w, mode_b_active);
    if (cirrus_str > 1e-3 && (mode_b_active || cirrus_str > 0.35) && (obs.sky_cfg.x > 0.5 || obs.sky_cfg.y > 0.5)) {
      let eye_mw_local = eye_3d * 0.035;
      let hit_cirrus = intersect_world_shell_3d(eye_mw_local, dir_unlens, 40.0);
      let cirrus = eval_galactic_cirrus_3d(
        hit_cirrus.u_dir,
        hit_cirrus.persp_scale,
        lam_um,
        seed,
        cirrus_str * (1.0 - in_disc_w),
      );
      i_scene = i_scene * exp(-cirrus.w) + cirrus.xyz;
    }

    var i_mw_fg_stars = vec3<f32>(0.0);
    if (obs.sky_cfg.y > 0.5 && mw_obs_w > 1e-3) {
      let eye_mw_fg = eye_3d * 0.045;
      let mode_b_bleed = select(ccd_bleed, max(ccd_bleed, 0.45), u_cam_opt.opt0.z > 0.5);
      i_mw_fg_stars = i_mw_fg_stars + mw_obs_w * eval_stellar_shell_3d(
        eye_mw_fg, dir_unlens, 120.0, false, false, 0.0, p_px, px_per_rad, 25.0, 0.042, 0.34, 3u, 0.0, 0.0, 0.0, lam_um, w_u, h_u, seed ^ 0x3c6ef372u,
      );
      i_mw_fg_stars = i_mw_fg_stars + mw_obs_w * eval_stellar_shell_3d(
        eye_mw_fg, dir_unlens, 48.0, false, false, 0.0, p_px, px_per_rad, 4.8, 0.165, 1.45, spike_mode, spike_str, star_rings, mode_b_bleed, lam_um, w_u, h_u, seed ^ 0xd1b54a35u,
      );
    }

    i_total = i_scene + i_mw_fg_stars;

    // presentMode == 2u: Canonical full-scene Mode A linear flux readback in resolution-invariant nMgy/px
    if (obs.counts_pad.z == 2u) {
      let min_wh = max(min(obs.screen_cfg.x, obs.screen_cfg.y), 1.0);
      let px_area_scale = (256.0 / min_wh) * (256.0 / min_wh);
      return vec4<f32>(max(i_total, vec3<f32>(0.0)) * px_area_scale, tau_v);
    }

    // 64x64 Tile-Masked Dynamic Near-Field & Placed Foreground Star Diffraction Spikes (>85% pixels do 0 iterations!)
    let mtx_cnt = (w_u + SPIKE_MACRO_TILE_PX - 1u) / SPIKE_MACRO_TILE_PX;
    let mt_base = ((py / SPIKE_MACRO_TILE_PX) * mtx_cnt + (px / SPIKE_MACRO_TILE_PX)) * 8u;
    for (var mw: u32 = 0u; mw < 8u; mw = mw + 1u) {
      var mask = spike_tile_masks_ro[mt_base + mw];
      while (mask != 0u) {
        let bit = firstTrailingBit(mask);
        mask = mask & (mask - 1u);
        let s = (mw << 5u) + bit;
        let sp = prepped_spikes_ro[s];
        let lum_eff = sp.col_lum.w;
        if (lum_eff <= 1e-4) {
          continue;
        }
        let d_px = p_px - sp.pos_rad.xy;
        if (abs(d_px.x) > sp.pos_rad.z || abs(d_px.y) > sp.pos_rad.w) {
          continue;
        }
        extra_disp_rgb = extra_disp_rgb + eval_diffraction_psf_ex(
          d_px, sp.col_lum.xyz, lum_eff, spike_mode, spike_str, sp.pos_rad.z, false, star_rings, ccd_bleed,
        );
      }
    }

    let art_mode = u32(round(u_sky.artefact_cfg.x));
    if (art_mode > 0u) {
      extra_disp_rgb = extra_disp_rgb + eval_detector_artefacts(p_px, obs.screen_cfg.xy, seed, art_mode);
    }

    if (obs.lens_cfg0.x > 0.5 && u_sky.wave_and_flags.z > 0.5) {
      let ax1 = total_lens_deflection_px(p_px + vec2<f32>(1.0, 0.0));
      let ax0 = total_lens_deflection_px(p_px - vec2<f32>(1.0, 0.0));
      let ay1 = total_lens_deflection_px(p_px + vec2<f32>(0.0, 1.0));
      let ay0 = total_lens_deflection_px(p_px - vec2<f32>(0.0, 1.0));
      let da_dx = (ax1 - ax0) * 0.5;
      let da_dy = (ay1 - ay0) * 0.5;
      let det_j = (1.0 - da_dx.x) * (1.0 - da_dy.y) - da_dx.y * da_dy.x;
      let crit_line = exp(-abs(det_j) * 28.0);
      extra_disp_rgb = extra_disp_rgb + vec3<f32>(0.08, 1.8, 2.2) * clamp(crit_line * 0.85, 0.0, 1.0);
    }
  }

  // Optional Live Mode B Survey Post-Process ("View as SDSS / DECaLS / HST / JWST / Euclid / Roman / GALEX")
  // Non-destructive screen-space post-process: OFF by default (mode_b_id == 0 => pure Mode A).
  let mode_b_id = u32(round(u_sky.artefact_cfg.w));
  if (debug_mode == 0u && mode_b_id > 0u) {
    // Survey pixel block & empirical correlated sky noise (calibrated to DEV survey cutouts)
    var block_px = 1.0;
    var sky_sig = vec3<f32>(0.0);
    var corr_mix = 0.0;
    if (mode_b_id == 1u) {
      // SDSS DR17 (0.396"/px, uncorrelated single-epoch drift-scan sky noise)
      block_px = 2.0;
      sky_sig = vec3<f32>(0.044, 0.026, 0.016);
      corr_mix = 0.04;
    } else if (mode_b_id == 2u) {
      // DESI Legacy Surveys DR10 (0.262"/px, ~10x deeper Lanczos-3 correlated coadd sky)
      block_px = 1.5;
      sky_sig = vec3<f32>(0.0059, 0.0021, 0.0012);
      corr_mix = 0.55;
    } else if (mode_b_id == 3u) {
      // HST WFC3/ACS drizzled (0.04-0.05"/px)
      block_px = 1.0;
      sky_sig = vec3<f32>(0.0022, 0.0016, 0.0018);
      corr_mix = 0.48;
    } else if (mode_b_id == 4u) {
      // JWST NIRCam/MIRI drizzled (0.031-0.063"/px)
      block_px = 1.0;
      sky_sig = vec3<f32>(0.0014, 0.0011, 0.0013);
      corr_mix = 0.46;
    } else if (mode_b_id == 5u) {
      // ESA Euclid VIS + NISP (0.10"/px VIS, correlated stack)
      block_px = 1.0;
      sky_sig = vec3<f32>(0.0026, 0.0020, 0.0014);
      corr_mix = 0.52;
    } else if (mode_b_id == 6u) {
      // Nancy Grace Roman WFI (0.11"/px IMCOM coadd)
      block_px = 1.0;
      sky_sig = vec3<f32>(0.0018, 0.0015, 0.0015);
      corr_mix = 0.40;
    } else if (mode_b_id == 7u) {
      // GALEX FUV/NUV (1.5"/px coarse UV photon-counted sky)
      block_px = 4.0;
      sky_sig = vec3<f32>(0.0045, 0.0032, 0.0018);
      corr_mix = 0.39;
    }
    let q_cell = floor(p_px / block_px);
    let qx_u = u32(max(q_cell.x, 0.0));
    let qy_u = u32(max(q_cell.y, 0.0));
    let qxm_u = u32(max(q_cell.x - 1.0, 0.0));
    let qym_u = u32(max(q_cell.y - 1.0, 0.0));
    let h0 = pcg3d_sky(qx_u, qy_u, seed ^ 0x4d4f4442u);
    let h1 = pcg3d_sky(qxm_u, qy_u, seed ^ 0x4d4f4442u);
    let h2 = pcg3d_sky(qx_u, qym_u, seed ^ 0x4d4f4442u);
    let u0 = vec3<f32>(u32_to_u01(h0.x), u32_to_u01(h0.y), u32_to_u01(h0.z));
    let u1 = vec3<f32>(u32_to_u01(h1.x), u32_to_u01(h1.y), u32_to_u01(h1.z));
    let u2 = vec3<f32>(u32_to_u01(h2.x), u32_to_u01(h2.y), u32_to_u01(h2.z));
    // Approximate zero-mean unit-variance Gaussian via centered Irwin-Hall / Box-Muller-free sum
    let g0 = (u0 - vec3<f32>(0.5)) * 3.4641016;
    let g_nb = ((u1 + u2) * 0.5 - vec3<f32>(0.5)) * 4.8989795;
    let g_corr = normalize(vec2<f32>(1.0 - corr_mix, corr_mix)).x * g0 + normalize(vec2<f32>(1.0 - corr_mix, corr_mix)).y * g_nb;
    // Combine sky variance and source Poisson shot variance in quadrature (never linear sigma_sky + sigma_shot!)
    let total_sig = sqrt(sky_sig * sky_sig + max(i_total, vec3<f32>(0.0)) * 0.0015);
    i_total = max(i_total + g_corr * total_sig, vec3<f32>(0.0));
  } else if (debug_mode == 0u && u_cam_opt.opt1.x > 0.5) {
    // Optional Mode A physical detector noise toggle (from PhysicalCameraConfig exposureTimeSec, stackCount, QE, readNoise, skyMag)
    let h0 = pcg3d_sky(px, py, seed ^ 0x43414d4eu);
    let u0 = vec3<f32>(u32_to_u01(h0.x), u32_to_u01(h0.y), u32_to_u01(h0.z));
    let g_det = (u0 - vec3<f32>(0.5)) * 3.4641016;
    let sky_s = vec3<f32>(u_cam_opt.opt1.y);
    let inv_g = max(u_cam_opt.opt1.z, 0.0);
    let det_sig = sqrt(sky_s * sky_s + max(i_total, vec3<f32>(0.0)) * inv_g);
    i_total = max(i_total + g_det * det_sig, vec3<f32>(0.0));
  }

  // HDR Exposure (incorporating GPU log2-luminance histogram auto-exposure & physical aperture/exposure radiometry!)
  let w_rgb = obs.display_weights.xyz;
  let ae_mult = clamp(auto_exp_ro[0], 0.02, 24.0);
  let cam_gain_mult = max(u_cam_opt.opt1.w, 1e-4);
  let gain = max(obs.display_weights.w, 1e-4) * ae_mult * cam_gain_mult;
  var c_lin = max(i_total * w_rgb * gain + extra_disp_rgb * ae_mult, vec3<f32>(0.0));

  // Optional human-eye scotopic/mesopic Purkinje rod desaturation on faint nebulae/outer arms
  if (u_cam_opt.opt3.y > 0.5) {
    let y_rod = 0.14 * c_lin.x + 0.56 * c_lin.y + 0.30 * c_lin.z;
    let scotopic_w = 1.0 - smoothstep(0.03, 0.45, y_rod);
    c_lin = mix(c_lin, vec3<f32>(0.82, 0.96, 1.14) * y_rod, 0.78 * scotopic_w);
  }

  // Extended-range float16 HDR swapchain path (`rgba16float` canvas with `toneMapping: { mode: 'extended' }`):
  if (u_cam_opt.opt2.w > 0.5) {
    let lum_hdr = max(0.28 * c_lin.x + 0.44 * c_lin.y + 0.28 * c_lin.z, 1e-7);
    let q_hdr = select(5.5, obs.reserved0.w, obs.reserved0.w > 0.5);
    let norm_hdr = log(q_hdr + sqrt(1.0 + q_hdr * q_hdr)) * 0.95;
    // Preserve up to 8x SDR peak white (>1.0 linear) for blazing star cores & galactic nuclei on Apple XDR displays!
    let f_hdr = log(q_hdr * lum_hdr + sqrt(1.0 + q_hdr * q_hdr * lum_hdr * lum_hdr)) / (norm_hdr * lum_hdr);
    return vec4<f32>(clamp(c_lin * f_hdr, vec3<f32>(0.0), vec3<f32>(8.0)), 1.0);
  }

  let lum_i = max(0.28 * c_lin.x + 0.44 * c_lin.y + 0.28 * c_lin.z, 1e-7);
  var rgb = vec3<f32>(0.0);
  let tonemap_mode = u32(round(u_cam_opt.opt0.w));

  if (tonemap_mode == 1u) {
    // Chromaticity-preserving Filmic / ACES-fitted HDR curve (preserves calibrated astronomical colour ratios!)
    let x_a = lum_i * 1.35;
    let lum_aces = clamp((x_a * (2.51 * x_a + 0.03)) / (x_a * (2.43 * x_a + 0.59) + 0.14), 0.0, 1.0);
    rgb = c_lin * (lum_aces / lum_i);
  } else {
    // Chromaticity-Preserving Lupton et al. (2004, PASP 116, 133) Asinh HDR Tonemap!
    let q_asinh = select(5.5, obs.reserved0.w, obs.reserved0.w > 0.5);
    let norm_denom = log(q_asinh + sqrt(1.0 + q_asinh * q_asinh)) * 0.95;
    let f_stretch = log(q_asinh * lum_i + sqrt(1.0 + q_asinh * q_asinh * lum_i * lum_i)) / (norm_denom * lum_i);
    rgb = c_lin * f_stretch;
  }

  // Smooth C^infinity L^2.4-norm highlight shoulder (zero circular plateau on Sersic n=4 ellipticals
  // while keeping spiral cores & PAH rings richly chromatic!)
  let peak_c = max(rgb.x, max(rgb.y, rgb.z));
  if (peak_c > 1e-5) {
    let p24 = pow(peak_c, 2.4);
    let mapped = peak_c * pow(1.0 + p24, -1.0 / 2.4);
    rgb = rgb * (mapped / peak_c);
    if (peak_c > 2.2) {
      let sat_core = clamp((peak_c - 2.2) / (peak_c + 3.8), 0.0, 0.62);
      rgb = mix(rgb, vec3<f32>(1.0, 0.99, 0.96), sat_core);
    }
  }

  let srgb = pow(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(srgb, 1.0);
}
