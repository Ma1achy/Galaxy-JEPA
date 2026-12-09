// #import ./splat-types.wgsl

// Pass 6: Keeton (2001) Non-Singular Isothermal Ellipsoid (NIE) + External Shear Strong/Weak
// Gravitational Lensing, Persistent 4-Pi Celestial Sphere Cosmological Deep Field (multi-z
// structured background galaxies + optional lensed source), Milky Way Field Stars with
// JWST 6+2 / HST 4-Vane / Moffat Aperture Diffraction Spikes, and Lupton (2004) HDR Presentation.

struct SkyLensExtraUniform {
  // x = lens_cx_px, y = lens_cy_px, z = comp_enable, w = comp_einstein_px
  lens_centre: vec4<f32>,
  // x = comp_cx_px, y = comp_cy_px, z = enable_lensed_source, w = source_scale_px
  comp_and_src: vec4<f32>,
  // xyz = lensed_source_dir_world (unit vector on 4-pi sphere), w = source_redshift_z
  source_dir_z: vec4<f32>,
  // x = band_mid_lambda_um, y = deep_field_density, z = show_crit_caustics, w = zoom_level
  wave_and_flags: vec4<f32>,
}

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<uniform> u_sky: SkyLensExtraUniform;
@group(0) @binding(2) var<storage, read> fg_emission: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> fg_trans: array<vec4<f32>>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
  // Fullscreen triangle covering [-1, 1]^2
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

// Map 3D unit sphere direction d -> (face_id 0..5, u in [-1, 1], v in [-1, 1])
fn dir_to_cubemap(d: vec3<f32>) -> vec3<f32> {
  let ad = abs(d);
  if (ad.x >= ad.y && ad.x >= ad.z) {
    let inv = 1.0 / max(ad.x, 1e-6);
    if (d.x > 0.0) { return vec3<f32>(0.0, -d.z * inv, -d.y * inv); }
    return vec3<f32>(1.0, d.z * inv, -d.y * inv);
  }
  if (ad.y >= ad.x && ad.y >= ad.z) {
    let inv = 1.0 / max(ad.y, 1e-6);
    if (d.y > 0.0) { return vec3<f32>(2.0, d.x * inv, d.z * inv); }
    return vec3<f32>(3.0, d.x * inv, -d.z * inv);
  }
  let inv = 1.0 / max(ad.z, 1e-6);
  if (d.z > 0.0) { return vec3<f32>(4.0, d.x * inv, -d.y * inv); }
  return vec3<f32>(5.0, -d.x * inv, -d.y * inv);
}

// Keeton (2001, astro-ph/0102341 Eqs. 23-25) Non-Singular Isothermal Ellipsoid deflection (px)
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
  // External tidal shear
  let g1 = obs.lens_cfg1.z;
  let g2 = obs.lens_cfg1.w;
  alpha = alpha + vec2<f32>(g1 * dt.x + g2 * dt.y, g2 * dt.x - g1 * dt.y);

  // Optional secondary companion halo deflection during mergers
  if (u_sky.lens_centre.z > 0.5) {
    let dt2 = p_px - u_sky.comp_and_src.xy;
    alpha = alpha + nie_deflection_px(dt2, u_sky.lens_centre.w, 0.85, obs.lens_cfg0.w * 0.7, 1.0, 0.0);
  }
  return alpha;
}

// K-corrected multi-band RGB colour of a background galaxy at redshift z_gal observed at band_mid_um
fn k_corrected_bg_color(z_gal: f32, is_early_type: bool, lam_um: f32) -> vec3<f32> {
  // Lyman-break dropout in UV when (1 + z) * 0.0912 um > lam_um
  if (lam_um < 0.35 && (1.0 + z_gal) * 0.105 > lam_um) {
    return vec3<f32>(0.04, 0.02, 0.01);
  }
  if (lam_um > 5.0) {
    // Mid-IR / Far-IR warm PAH & cold dust background galaxies
    return select(vec3<f32>(1.15, 0.85, 0.62), vec3<f32>(0.55, 0.45, 0.38), is_early_type);
  }
  let z_norm = clamp(z_gal / 3.2, 0.0, 1.0);
  let early_lowz = vec3<f32>(1.35, 0.88, 0.46);
  let early_hiz = vec3<f32>(1.65, 0.52, 0.16);
  let late_lowz = vec3<f32>(0.68, 0.96, 1.42);
  let late_hiz = vec3<f32>(1.42, 0.74, 0.32);
  let base = select(mix(late_lowz, late_hiz, z_norm), mix(early_lowz, early_hiz, z_norm), is_early_type);
  if (lam_um > 1.0) {
    // JWST NIRCam / Roman WFI shifts high-z stellar peak prominently into Red/Green
    return base * vec3<f32>(1.22, 1.04, 0.86);
  }
  return base;
}

// Evaluate one procedural Voronoi-grid deep-field galaxy layer on cube face
fn eval_deep_field_layer(
  face_u: u32,
  uv_face: vec2<f32>,
  grid_res: f32,
  spawn_prob: f32,
  size_scale: f32,
  flux_scale: f32,
  z_min: f32,
  z_max: f32,
  seed_salt: u32,
  lam_um: f32,
) -> vec3<f32> {
  let g_pos = (uv_face * 0.5 + 0.5) * grid_res;
  let base_cell = vec2<i32>(floor(g_pos));
  var acc = vec3<f32>(0.0);

  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let cx = base_cell.x + dx;
      let cy = base_cell.y + dy;
      if (cx < 0 || cy < 0 || cx >= i32(grid_res) || cy >= i32(grid_res)) {
        continue;
      }
      let h0 = pcg3d_sky(seed_salt ^ face_u, u32(cx), u32(cy));
      if (u32_to_u01(h0.x) > spawn_prob) {
        continue;
      }
      let h1 = pcg3d_sky(h0.y, u32(cx) + 17u, u32(cy) + 31u);
      let centre = vec2<f32>(f32(cx) + 0.18 + 0.64 * u32_to_u01(h0.y), f32(cy) + 0.18 + 0.64 * u32_to_u01(h0.z));
      let rel = (g_pos - centre) / max(size_scale, 1e-4);
      if (dot(rel, rel) > 18.0) {
        continue;
      }

      let pa = u32_to_u01(h1.x) * 6.2831853;
      let c_pa = cos(pa);
      let s_pa = sin(pa);
      let q_ax = 0.16 + 0.82 * u32_to_u01(h1.y);
      let u_g = c_pa * rel.x + s_pa * rel.y;
      let v_g = (-s_pa * rel.x + c_pa * rel.y) / q_ax;
      let r_g = sqrt(u_g * u_g + v_g * v_g + 0.015);

      let z_gal = mix(z_min, z_max, pow(u32_to_u01(h1.z), 0.75));
      let is_early = ((h0.z >> 10u) & 3u) == 0u;
      let lum_draw = 0.25 + 1.85 * pow(u32_to_u01(h0.x ^ h1.y), 2.2);
      // Cosmological Tolman dimming
      let tolman = 1.0 / pow(1.0 + z_gal * 0.55, 2.4);

      let bulge_i = 1.45 * exp(-2.35 * pow(r_g, 0.65));
      var disc_i = exp(-1.25 * r_g);
      if (!is_early) {
        let theta = atan2(v_g, u_g);
        let wind = select(-1.0, 1.0, (h1.x & 256u) == 0u);
        let arm_phase = 2.0 * (theta - wind * 2.35 * log(r_g + 0.28));
        let arm_boost = 1.0 + 0.68 * smoothstep(0.18, 0.75, r_g) * max(cos(arm_phase), -0.4);
        disc_i = disc_i * arm_boost;
        // Edge-on midplane dust lane when q_ax < 0.28
        if (q_ax < 0.28) {
          let lane = 1.0 - 0.72 * exp(-abs(rel.y * c_pa - rel.x * s_pa) * 5.5) * exp(-abs(u_g) * 0.9);
          disc_i = disc_i * lane;
        }
      }

      let col_disc = k_corrected_bg_color(z_gal, is_early, lam_um);
      let col_bulge = k_corrected_bg_color(min(z_gal + 0.35, 4.5), true, lam_um);
      let gal_rgb = (col_bulge * bulge_i * 0.55 + col_disc * disc_i) * (flux_scale * lum_draw * tolman);
      acc = acc + gal_rgb;
    }
  }
  return acc;
}

// High-detail background source galaxy behind the lens (produces Cosmic Horseshoe / SMACS 0723 arcs!)
fn eval_dedicated_lensed_source(dir_bg: vec3<f32>, lam_um: f32) -> vec3<f32> {
  if (u_sky.comp_and_src.z < 0.5) {
    return vec3<f32>(0.0);
  }
  let src_dir = normalize(u_sky.source_dir_z.xyz);
  if (dot(dir_bg, src_dir) < 0.85) {
    return vec3<f32>(0.0);
  }
  // Orthonormal tangent plane around src_dir
  let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(src_dir.z) > 0.9);
  let t_x = normalize(cross(up_ref, src_dir));
  let t_y = cross(src_dir, t_x);

  let ang_scale = max(u_sky.comp_and_src.w, 1e-4);
  let u = dot(dir_bg - src_dir, t_x) / ang_scale;
  let v = dot(dir_bg - src_dir, t_y) / (ang_scale * 0.68);
  let r2 = u * u + v * v;
  if (r2 > 16.0) {
    return vec3<f32>(0.0);
  }
  let env_outer = smoothstep(15.5, 4.2, r2);
  let r = sqrt(r2 + 0.01);
  let th = atan2(v, u);
  let arm = 0.5 + 0.5 * cos(2.0 * (th - 2.6 * log(r + 0.22)));
  let clumps = pow(max(sin(u * 6.5 + cos(v * 7.1)) * cos(v * 6.2 - sin(u * 5.8)), 0.0), 3.0);

  let z_src = u_sky.source_dir_z.w;
  let c_arm = k_corrected_bg_color(z_src * 0.35, false, lam_um) * vec3<f32>(0.62, 0.98, 1.68);
  let c_core = k_corrected_bg_color(z_src * 0.5 + 0.3, true, lam_um);
  let c_hii = vec3<f32>(1.65, 0.48, 0.88);

  let core = 3.1 * exp(-3.4 * pow(r, 0.7));
  let disc = 1.65 * exp(-1.25 * r) * (0.50 + 1.25 * arm);
  let hii = 1.95 * exp(-1.10 * r) * arm * clumps;
  return (c_core * core + c_arm * disc + c_hii * hii) * env_outer;
}

// Stellar blackbody-like colour from uniform random draw u_teff in [0, 1)
fn star_teff_rgb(u_teff: f32) -> vec3<f32> {
  if (u_teff < 0.18) { return vec3<f32>(1.48, 0.76, 0.42); } // K/M warm orange-gold
  if (u_teff < 0.58) { return vec3<f32>(1.15, 1.04, 0.90); } // F/G creamy solar white
  if (u_teff < 0.85) { return vec3<f32>(0.88, 1.02, 1.28); } // A crisp white-blue
  return vec3<f32>(0.68, 0.90, 1.52);                        // O/B sapphire blue
}

// Telescope aperture diffraction spikes around a bright star at pixel offset d_px
fn eval_diffraction_psf(d_px: vec2<f32>, star_rgb: vec3<f32>, lum: f32, spike_mode: u32, spike_str: f32) -> vec3<f32> {
  let r2 = dot(d_px, d_px);
  // Crisp Moffat-like star core + seeing halo
  let core = lum * (1.45 * exp(-0.78 * r2) + 0.14 / pow(1.0 + r2 * 0.18, 1.8));
  var out_rgb = star_rgb * core;

  if (spike_mode == 3u || spike_str <= 1e-3 || lum < 0.25 || r2 > 16000.0) {
    return out_rgb;
  }
  if (spike_mode == 2u) {
    // Ground Moffat atmospheric halo only
    return out_rgb + star_rgb * (lum * spike_str * 0.18 / pow(1.0 + r2 * 0.05, 1.35));
  }

  var spike_sum = vec3<f32>(0.0);
  if (spike_mode == 0u) {
    // JWST 6+2 hexagonal primary mirror + horizontal secondary strut diffraction spikes!
    // 3 primary axes at 30, 90, 150 deg -> 6 prominent rays + 1 fainter horizontal axis at 0 deg -> 2 rays
    let axes = array<vec2<f32>, 4>(
      vec2<f32>(0.8660254, 0.5),
      vec2<f32>(0.0, 1.0),
      vec2<f32>(-0.8660254, 0.5),
      vec2<f32>(1.0, 0.0),
    );
    for (var a: u32 = 0u; a < 4u; a = a + 1u) {
      let ax = axes[a];
      let along = abs(dot(d_px, ax));
      let perp = abs(d_px.x * ax.y - d_px.y * ax.x);
      let w_ax = select(1.0, 0.34, a == 3u);
      let profile = exp(-perp * perp * 0.72) / (1.0 + 0.055 * along + 0.0022 * along * along);
      // Subtle wavelength-dependent diffraction modulation along spike arm
      let chroma = vec3<f32>(
        0.88 + 0.24 * cos(along * 0.21),
        0.88 + 0.24 * cos(along * 0.26),
        0.88 + 0.24 * cos(along * 0.32),
      );
      spike_sum = spike_sum + star_rgb * chroma * (w_ax * profile);
    }
  } else {
    // HST 4-Vane orthogonal cross spider spikes (45 & 135 deg)
    let axes2 = array<vec2<f32>, 2>(
      vec2<f32>(0.70710678, 0.70710678),
      vec2<f32>(-0.70710678, 0.70710678),
    );
    for (var a: u32 = 0u; a < 2u; a = a + 1u) {
      let ax = axes2[a];
      let along = abs(dot(d_px, ax));
      let perp = abs(d_px.x * ax.y - d_px.y * ax.x);
      let profile = exp(-perp * perp * 0.82) / (1.0 + 0.048 * along + 0.0019 * along * along);
      spike_sum = spike_sum + star_rgb * profile;
    }
  }

  return out_rgb + spike_sum * (lum * spike_str * 0.34);
}

// Milky Way stars on the 4-pi sphere (projected back to pixel space for crisp isotropic spikes!)
fn eval_milky_way_stars(
  dir_world: vec3<f32>,
  p_px: vec2<f32>,
  px_per_rad: f32,
  grid_res: f32,
  spawn_prob: f32,
  lum_scale: f32,
  spike_mode: u32,
  spike_str: f32,
  seed_salt: u32,
) -> vec3<f32> {
  let cm = dir_to_cubemap(dir_world);
  let face_u = u32(cm.x);
  let g_pos = (cm.yz * 0.5 + 0.5) * grid_res;
  let base_cell = vec2<i32>(floor(g_pos));
  let cell_px = max((2.0 / grid_res) * px_per_rad, 1.0);
  var acc = vec3<f32>(0.0);

  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let cx = base_cell.x + dx;
      let cy = base_cell.y + dy;
      if (cx < 0 || cy < 0 || cx >= i32(grid_res) || cy >= i32(grid_res)) {
        continue;
      }
      let h = pcg3d_sky(seed_salt ^ face_u, u32(cx), u32(cy));
      if (u32_to_u01(h.x) > spawn_prob) {
        continue;
      }
      let h2 = pcg3d_sky(h.y, u32(cx) + 59u, u32(cy) + 83u);
      let star_cell = vec2<f32>(f32(cx) + 0.15 + 0.70 * u32_to_u01(h.y), f32(cy) + 0.15 + 0.70 * u32_to_u01(h.z));
      let d_px = (g_pos - star_cell) * cell_px;
      let lum = lum_scale * (0.18 + 3.8 * pow(u32_to_u01(h2.x), 3.4));
      let s_rgb = star_teff_rgb(u32_to_u01(h2.y));
      acc = acc + eval_diffraction_psf(d_px, s_rgb, lum, spike_mode, spike_str);
      let _unused = p_px.x;
    }
  }
  return acc;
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

// Convert screen pixel coordinates p_px to 3D celestial world ray direction
fn pixel_to_world_dir(p_px: vec2<f32>) -> vec3<f32> {
  let cx = obs.cam_r0.w;
  let cy = obs.cam_r1.w;
  let is_pinhole = obs.reserved0.x > 0.5;
  var f_eq = max(obs.reserved0.y, 256.0);
  if (!is_pinhole) {
    // Equivalent telescope focal length for Orbit mode (scales proportionally with zoom!)
    f_eq = max(obs.cam_r2.w * 14.0, 128.0);
  }
  let dv = normalize(vec3<f32>((p_px.x - cx) / f_eq, (p_px.y - cy) / f_eq, -1.0));
  return normalize(
    vec3<f32>(
      dot(obs.inv_cam_r0.xyz, dv),
      dot(obs.inv_cam_r1.xyz, dv),
      dot(obs.inv_cam_r2.xyz, dv),
    ),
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
  let i_fg = max(em.xyz, vec3<f32>(0.0));
  let tau_v = em.w;
  let t_fg = clamp(tr.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let overdraw = tr.w;

  // Canonical linear forward-model mode (present_mode == 0): pure unweighted nMgy/px
  if (obs.counts_pad.z == 0u) {
    return vec4<f32>(i_fg, 1.0);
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
  var i_total = i_fg;

  // Background Cosmological Deep Field + Keeton (2001) NIE Gravitational Lensing + Milky Way Stars
  if (debug_mode == 0u) {
    let is_pinhole = obs.reserved0.x > 0.5;
    let px_per_rad = select(max(obs.cam_r2.w * 14.0, 128.0), max(obs.reserved0.y, 256.0), is_pinhole);
    let alpha_px = total_lens_deflection_px(p_px);
    let beta_px = p_px - alpha_px;
    let dir_bg = pixel_to_world_dir(beta_px);
    let dir_unlens = pixel_to_world_dir(p_px);
    let seed = obs.counts_pad.y;
    let lam_um = u_sky.wave_and_flags.x;

    var i_bg = vec3<f32>(0.0);
    if (obs.sky_cfg.x > 0.5) {
      let cm = dir_to_cubemap(dir_bg);
      let face_u = u32(cm.x);
      let dens = clamp(u_sky.wave_and_flags.y, 0.2, 2.5);
      // True deep-space astronomical sky background (#020308)
      i_bg = vec3<f32>(0.0014, 0.0018, 0.0030) * dens;
      // Layer A: Crisp distant z ~ 0.2-1.1 spirals, edge-on dusty discs, and golden ellipticals (5-14 px at 1x)
      i_bg = i_bg + eval_deep_field_layer(
        face_u, cm.yz, 114.0, min(0.28 * dens, 0.86), 0.115, 0.34, 0.20, 1.10, seed ^ 0x517cc1b7u, lam_um,
      );
      // Layer B: Rich high-z (z ~ 1.0-4.2) SMACS-0723 / HUDF jewel-like deep-field galaxies
      i_bg = i_bg + eval_deep_field_layer(
        face_u, cm.yz, 240.0, min(0.46 * dens, 0.92), 0.135, 0.22, 1.00, 4.20, seed ^ 0x9e3779b9u, lam_um,
      );
    }

    // Dedicated lensed background source galaxy behind the foreground galaxy
    i_bg = i_bg + eval_dedicated_lensed_source(dir_bg, lam_um);

    let spike_mode = u32(obs.sky_cfg.z);
    let spike_str = obs.sky_cfg.w;
    var i_mw_fg = vec3<f32>(0.0);
    if (obs.sky_cfg.y > 0.5) {
      // Faint background Milky Way field stars (behind galaxy dust, unlensed since inside Milky Way!)
      i_bg = i_bg + eval_milky_way_stars(
        dir_unlens, p_px, px_per_rad, 185.0, 0.26, 0.26, 3u, 0.0, seed ^ 0x27d4eb2du,
      );
      // Sparse prominent foreground Milky Way stars (1-3 in 1x FOV) with JWST 6+2 / HST 4-Vane spikes!
      i_mw_fg = eval_milky_way_stars(
        dir_unlens, p_px, px_per_rad, 26.0, 0.095, 2.05, spike_mode, spike_str, seed ^ 0x85ebca6bu,
      );
    }

    // Physical radiative composition: foreground galaxy + foreground dust-attenuated lensed sky + MW foreground
    i_total = i_fg + t_fg * i_bg + i_mw_fg;

    // Optional numerical Jacobian magnification / tangential & radial critical-curve debug highlight
    if (obs.lens_cfg0.x > 0.5 && u_sky.wave_and_flags.z > 0.5) {
      let ax1 = total_lens_deflection_px(p_px + vec2<f32>(1.0, 0.0));
      let ax0 = total_lens_deflection_px(p_px - vec2<f32>(1.0, 0.0));
      let ay1 = total_lens_deflection_px(p_px + vec2<f32>(0.0, 1.0));
      let ay0 = total_lens_deflection_px(p_px - vec2<f32>(0.0, 1.0));
      let da_dx = (ax1 - ax0) * 0.5;
      let da_dy = (ay1 - ay0) * 0.5;
      let det_j = (1.0 - da_dx.x) * (1.0 - da_dy.y) - da_dx.y * da_dy.x;
      let crit_line = exp(-abs(det_j) * 28.0);
      i_total = mix(i_total, vec3<f32>(0.1, 2.8, 3.2), clamp(crit_line * 0.75, 0.0, 0.85));
    }
  }

  // Lupton et al. (2004) colour-preserving asinh HDR stretch + natural highlight core desaturation
  let w_rgb = obs.display_weights.xyz;
  let gain = max(obs.display_weights.w, 1e-4);
  let c_lin = max(i_total * w_rgb * gain, vec3<f32>(0.0));
  let lum_i = max((c_lin.x + c_lin.y + c_lin.z) * 0.33333334, 1e-7);
  let q_asinh = 5.2;
  let f_stretch = log(q_asinh * lum_i + sqrt(1.0 + q_asinh * q_asinh * lum_i * lum_i)) / (3.15 * lum_i);
  var rgb = c_lin * f_stretch;

  // Smooth highlight roll-off toward warm-white core when peak exceeds 1.0 (zero harsh channel clipping!)
  let peak_c = max(rgb.x, max(rgb.y, rgb.z));
  if (peak_c > 0.92) {
    let white_mix = clamp((peak_c - 0.92) / (peak_c + 0.85), 0.0, 0.82);
    let mean_c = (rgb.x + rgb.y + rgb.z) * 0.33333334;
    rgb = mix(rgb, vec3<f32>(mean_c * 1.15), white_mix);
  }
  rgb = rgb / (vec3<f32>(1.0) + rgb * 0.14);
  // Display sRGB gamma encoding
  let srgb = pow(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(srgb, 1.0);
}
