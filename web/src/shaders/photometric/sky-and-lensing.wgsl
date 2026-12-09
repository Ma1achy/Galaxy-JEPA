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

// Bijective 3D signed-integer voxel hash for SO(3)-invariant 3D spherical-shell sky sampling
fn pcg3d_voxel(ix: i32, iy: i32, iz: i32, salt: u32) -> vec3<u32> {
  let ux = bitcast<u32>(ix) ^ salt;
  let uy = bitcast<u32>(iy) ^ (salt * 0x9e3779b9u);
  let uz = bitcast<u32>(iz) ^ (salt * 0x85ebca6bu);
  return pcg3d_sky(ux, uy, uz);
}

// Equivalent telescope focal length (px / rad) and pan-locked view-space ray origin shift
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

// Continuous 3D observer position in galaxy scale-length units (h_R), seamless across Orbit <-> 6-DOF Fly ('F' key)
fn camera_eye_world_3d() -> vec3<f32> {
  let ref_orig = vec3<f32>(obs.inv_cam_r0.w, obs.inv_cam_r1.w, obs.inv_cam_r2.w);
  if (obs.reserved0.x > 0.5) {
    return ref_orig;
  }
  // Matches enterFlyFromOrbit() in camera.ts (55 deg reference eyepiece: 0.5 / tan(27.5 deg) = 0.960491)
  let focal_55 = 0.960491 * obs.screen_cfg.y;
  let d_eye = focal_55 / max(obs.cam_r2.w, 1e-3);
  return ref_orig + d_eye * obs.cam_r2.xyz;
}

struct ShellHit3D {
  u_dir: vec3<f32>,
  eye_eff: vec3<f32>,
  persp_scale: f32,
  t_hit: f32,
}

// Ray-intersect a concentric 3D world-space sphere ||X|| = r_shell from 3D camera eye for true 3D parallax & perspective
fn intersect_world_shell_3d(eye_world: vec3<f32>, ray_dir: vec3<f32>, r_shell: f32) -> ShellHit3D {
  if (r_shell >= 1e5) {
    return ShellHit3D(ray_dir, vec3<f32>(0.0), 1.0, 1e6);
  }
  // Smoothly compress extreme excursions (> 0.64 * r_shell) so the camera never punctures or clips a shell
  let max_e = 0.64 * r_shell;
  let e2 = dot(eye_world, eye_world);
  let eye_eff = eye_world * inverseSqrt(1.0 + e2 / max(max_e * max_e, 1e-4));
  let b = dot(eye_eff, ray_dir);
  let c = dot(eye_eff, eye_eff) - r_shell * r_shell;
  let t_hit = -b + sqrt(max(b * b - c, 1e-4));
  let u_dir = normalize(eye_eff + t_hit * ray_dir);
  let persp_scale = clamp(r_shell / max(t_hit, 0.28 * r_shell), 0.58, 2.55);
  return ShellHit3D(u_dir, eye_eff, persp_scale, t_hit);
}

// Convert screen pixel coordinates p_px to 3D unit sphere world direction on S^2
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

// Project a 3D unit sphere world direction s_dir onto exact screen pixel coordinates (.xy) and front depth (.z = -sv.z)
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

// 3D Cosmic Web filament & cluster node density on S^2 in [0, 1] (dark 3D voids vs luminous filament ridges)
fn eval_cosmic_web_3d(u_dir: vec3<f32>, seed: u32) -> f32 {
  let warp = vec3<f32>(
    vnoise3_f32(u_dir * 2.1 + vec3<f32>(3.1, 1.7, 5.3), seed ^ 0x13579bdfu),
    vnoise3_f32(u_dir * 2.1 + vec3<f32>(8.4, 2.9, 1.2), seed ^ 0x2468ace0u),
    vnoise3_f32(u_dir * 2.1 + vec3<f32>(1.9, 7.6, 4.8), seed ^ 0x369cf258u),
  ) - vec3<f32>(0.5);
  let p = u_dir * 3.35 + warp * 0.68;
  let r0 = 1.0 - abs(2.0 * vnoise3_f32(p, seed ^ 0x9e3779b9u) - 1.0);
  let r1 = 1.0 - abs(2.0 * vnoise3_f32(p * 2.15, seed ^ 0x517cc1b7u) - 1.0);
  return pow(clamp(0.64 * r0 + 0.36 * r1, 0.0, 1.0), 2.35);
}

// Foreground 3D Integrated Flux Nebula (IFN) / galactic dust cirrus wisps at finite 3D shell radius (rgb + tau)
fn eval_galactic_cirrus_3d(u_dir: vec3<f32>, persp_scale: f32, lam_um: f32, seed: u32) -> vec4<f32> {
  // Gently concentrate cirrus along an inclined outer galactic plane while keeping delicate high-latitude 3D wisps
  let gal_n = normalize(vec3<f32>(0.28, -0.46, 0.84));
  let lat_env = 0.38 + 0.62 * exp(-abs(dot(u_dir, gal_n)) * 2.1);
  let w0 = vnoise3_f32(u_dir * 2.6 + vec3<f32>(4.2, 1.5, 6.7), seed ^ 0x7f4a7c15u);
  let w1 = vnoise3_f32(u_dir * 5.9 + vec3<f32>(w0 * 1.45), seed ^ 0x6c8e9cf5u);
  let w2 = vnoise3_f32(u_dir * 12.8 - vec3<f32>(w1 * 0.90), seed ^ 0x1b56c4e9u);
  let fbm = 0.52 * w0 + 0.32 * w1 + 0.16 * w2;
  let wisp = pow(smoothstep(0.42, 0.84, fbm), 1.65) * lat_env;
  if (wisp <= 1e-4) {
    return vec4<f32>(0.0);
  }
  let col_opt = vec3<f32>(0.34, 0.48, 0.76); // Scattered starlight off high-latitude 3D galactic dust (IFN)
  let col_mir = vec3<f32>(0.94, 0.54, 0.30); // JWST MIRI warm PAH cirrus filaments
  let col = select(col_opt, col_mir, lam_um > 4.5);
  let amp = select(0.017, 0.028, lam_um > 4.5) * clamp(persp_scale, 0.75, 1.45);
  let tau = select(0.24, 0.04, lam_um > 2.0) * wisp;
  return vec4<f32>(col * (wisp * amp), tau);
}

// Evaluate one 3D spherical-shell galaxy layer at world radius r_shell (with 3D parallax, protruding 3D bulges,
// near-side 3D dust-lane silhouettes, per-object Cosmic-Web clustering at s_dir, and back-to-front occlusion tau in .w).
fn eval_deep_field_shell_3d(
  eye_world: vec3<f32>,
  dir_bg: vec3<f32>,
  r_shell: f32,
  grid_res: f32,
  spawn_prob: f32,
  size_cells: f32,
  flux_scale: f32,
  z_min: f32,
  z_max: f32,
  web_seed: u32,
  seed_salt: u32,
  lam_um: f32,
) -> vec4<f32> {
  let hit = intersect_world_shell_3d(eye_world, dir_bg, r_shell);
  let dir_s = hit.u_dir;
  let p3 = dir_s * grid_res;
  let base_c = vec3<i32>(floor(p3));
  // Bound perspective scale inside [0.62, 1.45] so max_chord2 strictly satisfies the 3x3x3 Pythagorean shell bound < 0.80/R!
  let p_size = clamp(hit.persp_scale, 0.62, 1.45);
  let ang_scale = max((size_cells * p_size) / grid_res, 1e-5);
  let max_ang = ang_scale * 1.25;
  let max_chord2 = 17.5 * max_ang * max_ang;
  // Constant per-voxel pre-filter upper bound (never depends on pixel dir_s, preventing mid-galaxy contour slicing!)
  let max_voxel_spawn = min(spawn_prob * 1.75, 0.96);
  let flux_persp = pow(clamp(hit.persp_scale, 0.65, 2.1), 1.35);

  var acc_rgb = vec3<f32>(0.0);
  var acc_tau = 0.0;

  for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
      for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
        let cx = base_c.x + dx;
        let cy = base_c.y + dy;
        let cz = base_c.z + dz;
        let h0 = pcg3d_voxel(cx, cy, cz, seed_salt);
        let u_spawn = u32_to_u01(h0.x);
        if (u_spawn > max_voxel_spawn) {
          continue;
        }
        let h1 = pcg3d_sky(h0.y, bitcast<u32>(cx) + 17u, bitcast<u32>(cy) + 31u);
        let h2 = pcg3d_sky(h0.z, bitcast<u32>(cz) + 47u, h1.x);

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

        // Evaluate 3D Cosmic Web filament density at the galaxy's OWN fixed 3D position s_dir (100% pixel-invariant!)
        let gal_web = eval_cosmic_web_3d(s_dir, web_seed);
        if (u_spawn > spawn_prob * mix(0.28, 1.75, gal_web)) {
          continue;
        }

        // Pole-free random orthonormal tangent frame (t1, t2) on S^2 at s_dir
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

        // Individual galaxy size draw (nearby group & cluster cD galaxies vary naturally in 3D scale)
        let size_jit = 0.62 + 0.62 * u32_to_u01(h1.y ^ h2.z);
        let rel = vec2<f32>(dot(diff, t1), dot(diff, t2)) / (ang_scale * size_jit);
        let r2_rel = dot(rel, rel);
        if (r2_rel > 17.5) {
          continue;
        }

        let outer_taper = smoothstep(17.5, 10.2, r2_rel);
        let q_ax = 0.16 + 0.82 * u32_to_u01(h2.y);
        let u_g = rel.x;
        let v_disc = rel.y / q_ax;
        let r_disc = sqrt(u_g * u_g + v_disc * v_disc + 0.014);

        // True 3D protruding spheroidal bulge (remains round/prolate even when the 3D spiral disc is edge-on!)
        let q_bulge = mix(0.68, 1.0, q_ax);
        let r_bulge = sqrt(u_g * u_g + (rel.y / q_bulge) * (rel.y / q_bulge) + 0.010);

        let z_gal = mix(z_min, z_max, pow(u32_to_u01(h2.z), 0.78));
        // Richer early-type fraction inside dense 3D cosmic-web cluster cores (Dressler morphology-density relation!)
        let early_thresh = mix(0.22, 0.50, gal_web);
        let is_early = u32_to_u01(h0.z) < early_thresh;
        let lum_draw = 0.28 + 1.95 * pow(u32_to_u01(h0.x ^ h2.y), 2.15);
        let tolman = 1.0 / pow(1.0 + z_gal * 0.52, 2.35);

        var bulge_i = 1.62 * exp(-2.35 * pow(r_bulge, 0.64));
        var disc_i = exp(-1.22 * r_disc);
        var hii_i = 0.0;
        var gal_tau = 0.0;

        if (!is_early) {
          let theta = atan2(v_disc, u_g);
          let wind = select(-1.0, 1.0, (h1.x & 256u) == 0u);
          let m_arms = select(2.0, 3.0, (h1.z & 7u) == 0u);
          let arm_phase = m_arms * (theta - wind * 2.45 * log(r_disc + 0.26));
          let arm_wave = max(cos(arm_phase), -0.45);
          let arm_boost = 1.0 + 0.78 * smoothstep(0.16, 0.78, r_disc) * arm_wave;
          disc_i = disc_i * arm_boost;

          // Star-forming H II knots along 3D spiral arms on nearby & intermediate shells
          if (z_gal < 1.35) {
            let knot_wave = max(sin(u_g * 7.5 + cos(v_disc * 6.8)) * cos(v_disc * 7.1 - sin(u_g * 6.3)), 0.0);
            hii_i = 1.35 * exp(-1.05 * r_disc) * smoothstep(0.25, 0.85, r_disc) * max(arm_wave, 0.0) * pow(knot_wave, 2.4);
          }

          // 3D near-side vs far-side inclined dust-lane silhouette across the protruding 3D golden bulge!
          let incl_sin = sqrt(max(1.0 - q_ax * q_ax, 0.0));
          if (incl_sin > 0.52 && lam_um < 3.5) {
            let near_sign = select(-1.0, 1.0, (h2.x & 512u) == 0u);
            let lane_offset = near_sign * 0.14 * incl_sin * (1.0 - q_ax);
            let dy_lane = (rel.y - lane_offset) / max(0.065 + 0.14 * q_ax, 0.05);
            let lane_profile = exp(-dy_lane * dy_lane) * exp(-0.65 * abs(u_g));
            let dust_strength = clamp((incl_sin - 0.52) * 2.05, 0.0, 0.88);
            // Near half of the tilted 3D disc silhouettes strongly in front of the 3D bulge
            let near_mask = smoothstep(-0.08, 0.16, rel.y * near_sign + 0.06);
            bulge_i = bulge_i * (1.0 - 0.84 * dust_strength * lane_profile * near_mask);
            disc_i = disc_i * (1.0 - 0.66 * dust_strength * lane_profile);
            gal_tau = 0.95 * dust_strength * lane_profile * outer_taper;
          } else {
            gal_tau = 0.24 * exp(-1.1 * r_disc) * outer_taper;
          }
        } else {
          // 3D Giant Elliptical / cD cluster halo envelope
          disc_i = 0.42 * exp(-0.92 * r_bulge);
          gal_tau = 0.10 * exp(-1.6 * r_bulge) * outer_taper;
        }

        let col_disc = k_corrected_bg_color(z_gal, is_early, lam_um);
        let col_bulge = k_corrected_bg_color(min(z_gal + 0.38, 4.5), true, lam_um);
        let col_hii = select(vec3<f32>(0.85, 0.92, 1.65), vec3<f32>(1.55, 0.52, 0.92), lam_um > 0.55);
        let scale_f = flux_scale * flux_persp * lum_draw * tolman * outer_taper;
        let gal_rgb = (col_bulge * bulge_i * 0.58 + col_disc * disc_i + col_hii * hii_i * 0.45) * scale_f;
        acc_rgb = acc_rgb + gal_rgb;
        acc_tau = acc_tau + gal_tau;
      }
    }
  }
  return vec4<f32>(acc_rgb, min(acc_tau, 3.5));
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

// Telescope aperture diffraction spikes around a bright star at exact screen pixel offset d_px
fn eval_diffraction_psf(
  d_px: vec2<f32>,
  star_rgb: vec3<f32>,
  lum: f32,
  spike_mode: u32,
  spike_str: f32,
  max_r_px: f32,
) -> vec3<f32> {
  let r2 = dot(d_px, d_px);
  if (r2 > max_r_px * max_r_px) {
    return vec3<f32>(0.0);
  }
  let r_px = sqrt(r2);
  let outer_fade = smoothstep(max_r_px, max_r_px * 0.62, r_px);
  // Crisp Moffat-like star core + seeing halo
  let core = lum * (1.45 * exp(-0.78 * r2) + 0.14 / pow(1.0 + r2 * 0.18, 1.8)) * outer_fade;
  var out_rgb = star_rgb * core;

  if (spike_mode == 3u || spike_str <= 1e-3 || lum < 0.25) {
    return out_rgb;
  }
  if (spike_mode == 2u) {
    // Ground Moffat atmospheric halo only
    return out_rgb + star_rgb * (lum * spike_str * 0.18 * outer_fade / pow(1.0 + r2 * 0.05, 1.35));
  }

  var spike_sum = vec3<f32>(0.0);
  if (spike_mode == 0u) {
    // JWST 6+2 hexagonal primary mirror + horizontal secondary strut diffraction spikes!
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

  return out_rgb + spike_sum * (lum * spike_str * 0.34 * outer_fade);
}

// 3D Milky Way / Outer Halo stars on a world-space 3D spherical shell r_shell, projected from 3D camera eye to screen pixels!
fn eval_milky_way_stars_shell_3d(
  eye_world: vec3<f32>,
  dir_world: vec3<f32>,
  r_shell: f32,
  p_px: vec2<f32>,
  px_per_rad: f32,
  grid_res: f32,
  spawn_prob: f32,
  lum_scale: f32,
  spike_mode: u32,
  spike_str: f32,
  seed_salt: u32,
) -> vec3<f32> {
  let hit = intersect_world_shell_3d(eye_world, dir_world, r_shell);
  let dir_s = hit.u_dir;
  let p3 = dir_s * grid_res;
  let base_c = vec3<i32>(floor(p3));
  // Pythagorean shell bound with 3D obliquity factor cos(gamma) >= 0.768 (||eye_eff|| <= 0.64 * r_shell): zero 3x3x3 clipping!
  let max_ang_rad = 0.80 / grid_res;
  let safe_px_bound = max_ang_rad * px_per_rad * min(0.75 * hit.persp_scale, 1.0);
  let max_r_px = select(min(116.0, safe_px_bound), min(9.5, safe_px_bound), spike_mode == 3u);
  let max_chord2 = max_ang_rad * max_ang_rad;
  let lum_persp = pow(clamp(hit.persp_scale, 0.62, 2.15), 1.35);
  var acc = vec3<f32>(0.0);

  for (var dz: i32 = -1; dz <= 1; dz = dz + 1) {
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
      for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
        let cx = base_c.x + dx;
        let cy = base_c.y + dy;
        let cz = base_c.z + dz;
        let h = pcg3d_voxel(cx, cy, cz, seed_salt);
        if (u32_to_u01(h.x) > spawn_prob) {
          continue;
        }
        let h2 = pcg3d_sky(h.y, bitcast<u32>(cx) + 59u, bitcast<u32>(cy) + 83u);
        let q = vec3<f32>(
          f32(cx) + u32_to_u01(h.y),
          f32(cy) + u32_to_u01(h.z),
          f32(cz) + u32_to_u01(h2.z),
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
        let star_ray = select(normalize(s_dir * r_shell - hit.eye_eff), s_dir, r_shell >= 1e5);
        let star_proj = world_dir_to_pixel(star_ray);
        if (star_proj.z <= 0.0) {
          continue;
        }
        let d_px = p_px - star_proj.xy;
        let lum = lum_scale * lum_persp * (0.18 + 3.8 * pow(u32_to_u01(h2.x), 3.4));
        let s_rgb = star_teff_rgb(u32_to_u01(h2.y));
        acc = acc + eval_diffraction_psf(d_px, s_rgb, lum, spike_mode, spike_str, max_r_px);
      }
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

// Remove duplicate pixel_to_world_dir (defined above with world_dir_to_pixel)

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

  // Volumetric 3D Multi-Shell Universe: 4 concentric 3D galaxy shells + 3D Cosmic Web + 3D IFN Cirrus + 3-tier 3D Starfield
  if (debug_mode == 0u) {
    let fp = sky_focal_and_pan_px();
    let px_per_rad = fp.x;
    let eye_3d = camera_eye_world_3d();
    let alpha_px = total_lens_deflection_px(p_px);
    let dir_bg_inf = pixel_to_world_dir(p_px - alpha_px);
    let dir_bg_deep = pixel_to_world_dir(p_px - alpha_px * 0.88);
    let dir_bg_mid = pixel_to_world_dir(p_px - alpha_px * 0.65);
    let dir_bg_near = pixel_to_world_dir(p_px - alpha_px * 0.30);
    let dir_unlens = pixel_to_world_dir(p_px);
    let seed = obs.counts_pad.y;
    let lam_um = u_sky.wave_and_flags.x;

    var i_bg = vec3<f32>(0.0);
    if (obs.sky_cfg.x > 0.5) {
      let dens = clamp(u_sky.wave_and_flags.y, 0.2, 2.5);
      // 3D Cosmic Web filament density at asymptotic horizon & mid-cluster shell
      let web_inf = eval_cosmic_web_3d(dir_bg_inf, seed ^ 0x10203040u);
      let hit_web_mid = intersect_world_shell_3d(eye_3d, dir_bg_mid, 152.0);
      let web_mid = eval_cosmic_web_3d(hit_web_mid.u_dir, seed ^ 0x50607080u);

      // Deep cosmic void baseline (#010206) + subtle unresolved Intra-Cluster Light (ICL) tracing 3D Cosmic Web ridges
      let void_sky = vec3<f32>(0.0008, 0.0011, 0.0020) * dens;
      let web_glow_col = select(vec3<f32>(0.0052, 0.0046, 0.0070), vec3<f32>(0.0080, 0.0054, 0.0036), lam_um > 1.2);
      i_bg = void_sky + web_glow_col * ((0.45 * web_inf + 0.55 * web_mid) * dens);

      // Shell 4 (R = inf, z ~ 1.8-4.5): Ultra-deep JWST/HUDF horizon galaxies clustered along distant Cosmic Web
      let sh4 = eval_deep_field_shell_3d(
        eye_3d, dir_bg_inf, 1e6, 152.0, min(0.42 * dens, 0.92), 0.102, 0.22, 1.80, 4.50, seed ^ 0x10203040u, seed ^ 0x9e3779b9u, lam_um,
      );
      i_bg = i_bg + sh4.xyz;

      // Dedicated high-z lensed background source galaxy behind the foreground lens
      i_bg = i_bg + eval_dedicated_lensed_source(dir_bg_inf, lam_um);

      // Shell 3 (R = 390 h_R, z ~ 0.75-2.0): Deep redshift galaxies with subtle 3D parallax & back-to-front occlusion
      let sh3 = eval_deep_field_shell_3d(
        eye_3d, dir_bg_deep, 390.0, 96.0, min(0.32 * dens, 0.88), 0.102, 0.28, 0.75, 2.00, seed ^ 0x10203040u, seed ^ 0x3c6ef372u, lam_um,
      );
      i_bg = i_bg * exp(-sh3.w) + sh3.xyz;

      // Shell 2 (R = 152 h_R, z ~ 0.22-0.85): Mid-range 3D Galaxy Clusters & Cosmic-Web Filaments (3D bulges + dust lanes!)
      let sh2 = eval_deep_field_shell_3d(
        eye_3d, dir_bg_mid, 152.0, 54.0, min(0.24 * dens, 0.82), 0.103, 0.34, 0.22, 0.85, seed ^ 0x50607080u, seed ^ 0x517cc1b7u, lam_um,
      );
      i_bg = i_bg * exp(-sh2.w) + sh2.xyz;

      // Shell 1 (R = 56 h_R, z ~ 0.04-0.25): Nearby Local-Volume / Group Neighbour Galaxies (strong 3D parallax & occlusion!)
      let sh1 = eval_deep_field_shell_3d(
        eye_3d, dir_bg_near, 56.0, 21.0, min(0.085 * dens, 0.45), 0.103, 0.38, 0.04, 0.25, seed ^ 0xa5a55a5au, seed ^ 0xbb67ae85u, lam_um,
      );
      i_bg = i_bg * exp(-sh1.w) + sh1.xyz;
    } else {
      i_bg = eval_dedicated_lensed_source(dir_bg_inf, lam_um);
    }

    let spike_mode = u32(obs.sky_cfg.z);
    let spike_str = obs.sky_cfg.w;
    var i_mw_fg = vec3<f32>(0.0);
    if (obs.sky_cfg.y > 0.5) {
      // Far 3D Milky Way star curtain (R = 240 h_R, subtle 3D parallax, clean Moffat pinpoints behind galaxy dust)
      i_bg = i_bg + eval_milky_way_stars_shell_3d(
        eye_3d, dir_unlens, 240.0, p_px, px_per_rad, 98.0, 0.20, 0.22, 3u, 0.0, seed ^ 0x27d4eb2du,
      );
      // Mid-volume 3D Milky Way field stars (R = 88 h_R, medium 3D parallax, crisp chromatic Airy/Moffat halos without mini-snowflakes!)
      i_bg = i_bg + eval_milky_way_stars_shell_3d(
        eye_3d, dir_unlens, 88.0, p_px, px_per_rad, 52.0, 0.16, 0.36, 2u, 0.55, seed ^ 0x6a09e667u,
      );
      // Mid-bright 3D halo stars (R = 64 h_R, medium-strong 3D parallax + full-radius telescope diffraction spikes!)
      i_bg = i_bg + eval_milky_way_stars_shell_3d(
        eye_3d, dir_unlens, 64.0, p_px, px_per_rad, 9.5, 0.18, 1.15, spike_mode, spike_str * 0.72, seed ^ 0x3c6ef372u,
      );
      // Foreground 3D Integrated Flux Nebula (IFN) galactic dust cirrus wisps at R = 40 h_R (glides over cosmic web!)
      if (obs.sky_cfg.x > 0.5) {
        let hit_cirrus = intersect_world_shell_3d(eye_3d, dir_unlens, 40.0);
        let cirrus = eval_galactic_cirrus_3d(hit_cirrus.u_dir, hit_cirrus.persp_scale, lam_um, seed);
        i_bg = i_bg * exp(-cirrus.w) + cirrus.xyz;
      }
      // Near 3D halo / foreground stars (R = 28 h_R, strong 3D flight/orbit parallax + crisp screen JWST 6+2 / HST spikes!)
      i_mw_fg = eval_milky_way_stars_shell_3d(
        eye_3d, dir_unlens, 28.0, p_px, px_per_rad, 5.8, 0.19, 2.05, spike_mode, spike_str, seed ^ 0x85ebca6bu,
      );
    }

    // Physical radiative composition: foreground galaxy + foreground dust-attenuated 3D lensed universe + near 3D stars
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
