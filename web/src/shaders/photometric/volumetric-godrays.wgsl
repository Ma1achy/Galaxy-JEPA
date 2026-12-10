// #import ./splat-types.wgsl

// Pass 5c: Half-Resolution (ceil(W/2) x ceil(H/2)) True 3D Volumetric Crepuscular God-Ray &
// Ionization Shadow-Shaft Ray-Marcher (~1.1 ms on Apple Silicon).
//   - Works across ALL 3 camera modes (Pinhole 6-DOF Fly, Weak-Perspective Orbit, and Orthographic Orbit!)
//   - Marches 16 spatial-IGN-jittered 3D steps through the Dual-Cascade 96x96x64 3D extinction volume
//     + tenuous extra-planar/cavity halo scattering medium, casting true 3D crepuscular light shafts
//     and bipolar AGN / starburst cones through gaps in spiral dust lanes, Parker chimneys & pillars!

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<uniform> u_vol: VolumetricUniform;
@group(0) @binding(2) var t_ext3d: texture_3d<f32>;
@group(0) @binding(3) var s_ext3d: sampler;
@group(0) @binding(4) var t_turb3d: texture_3d<f32>;
@group(0) @binding(5) var s_turb3d: sampler;
@group(0) @binding(6) var godray_out: texture_storage_2d<rgba16float, write>;

// Jimenez (2014) deterministic spatial Interleaved Gradient Noise in [0, 1) (zero temporal flicker when idle!)
fn spatial_ign(px: u32, py: u32) -> f32 {
  let magic = vec3<f32>(0.06711056, 0.00583715, 52.9829189);
  return fract(magic.z * fract(f32(px) * magic.x + f32(py) * magic.y));
}

// 5-tap geometric-progression cone-traced 3D shadow optical depth from `p_gal` toward `light_pos`
fn march_shadow_tau_5tap(p_gal: vec3<f32>, light_pos: vec3<f32>, r_soft2: f32) -> f32 {
  let to_l = light_pos - p_gal;
  let dist = length(to_l);
  if (dist <= 1e-3) {
    return 0.0;
  }
  let l_dir = to_l / dist;
  let r_soft = sqrt(max(r_soft2, 1e-4));
  let step_fracs = array<f32, 5>(0.06, 0.18, 0.38, 0.65, 0.92);
  let step_weights = array<f32, 5>(0.10, 0.15, 0.23, 0.27, 0.25);

  var tau_acc = 0.0;
  for (var s: u32 = 0u; s < 5u; s = s + 1u) {
    let t_s = dist * step_fracs[s];
    let p_s = p_gal + l_dir * t_s;
    let cone_blur = clamp((t_s * r_soft) / max(dist * 0.16, 1e-3), 0.0, 1.0);
    let kv = sample_ext3d_dual(
      t_ext3d, s_ext3d, p_s,
      u_vol.casc0_center, u_vol.casc1_center, u_vol.casc_z_cfg, cone_blur,
    );
    tau_acc = tau_acc + kv * (dist * step_weights[s]);
  }
  return min(tau_acc, 22.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(godray_out);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  let n_lights = min(u32(round(u_vol.hg_g_cnt.w)), MAX_VOL_LIGHTS);
  let dust_param = max(u_vol.cfg0.w, 0.0);
  let agn_str = u_vol.ambient_cfg.w;
  if (u_vol.cfg0.y <= 1e-3 || n_lights == 0u || (dust_param <= 1e-4 && agn_str <= 1e-3)) {
    textureStore(godray_out, vec2<i32>(gid.xy), vec4<f32>(0.0));
    return;
  }

  // Full-resolution pixel centre corresponding to this half-res texel
  let xp = (f32(gid.x) + 0.5) * 2.0;
  let yp = (f32(gid.y) + 0.5) * 2.0;
  let cx = obs.cam_r0.w;
  let cy = obs.cam_r1.w;
  let is_pinhole = obs.reserved0.x > 0.5;
  let persp = obs.screen_cfg.z;

  var o_ray_v = vec3<f32>(0.0);
  var d_v = vec3<f32>(0.0, 0.0, -1.0);
  var t_cam_min = -1e5;
  if (is_pinhole) {
    let f = max(obs.reserved0.y, 16.0);
    o_ray_v = vec3<f32>(0.0);
    d_v = normalize(vec3<f32>((xp - cx) / f, (yp - cy) / f, -1.0));
    t_cam_min = max(obs.reserved0.z, 0.015);
  } else if (persp != 0.0) {
    let p_abs = abs(persp);
    let s_px = max(obs.cam_r2.w, 1e-4);
    o_ray_v = vec3<f32>(0.0, 0.0, 1.0 / p_abs);
    let dv_raw = vec3<f32>(((xp - cx) / s_px) * p_abs, ((yp - cy) / s_px) * p_abs, -1.0);
    let dv_len = length(dv_raw);
    d_v = dv_raw / max(dv_len, 1e-6);
    t_cam_min = (0.08 / p_abs) * dv_len;
  } else {
    // Orthographic Orbit: o_ray_v lies on z_v = 0 midplane, so t < 0 is the front half of the galaxy!
    let s_px = max(obs.cam_r2.w, 1e-4);
    o_ray_v = vec3<f32>((xp - cx) / s_px, (yp - cy) / s_px, 0.0);
    d_v = vec3<f32>(0.0, 0.0, -1.0);
    t_cam_min = -1e5;
  }

  let pan_gal = vec3<f32>(obs.inv_cam_r0.w, obs.inv_cam_r1.w, obs.inv_cam_r2.w);
  let o_gal = pan_gal + vec3<f32>(
    dot(obs.inv_cam_r0.xyz, o_ray_v),
    dot(obs.inv_cam_r1.xyz, o_ray_v),
    dot(obs.inv_cam_r2.xyz, o_ray_v),
  );
  let d_gal = normalize(vec3<f32>(
    dot(obs.inv_cam_r0.xyz, d_v),
    dot(obs.inv_cam_r1.xyz, d_v),
    dot(obs.inv_cam_r2.xyz, d_v),
  ));

  // Analytical ray intersection with galaxy halo volumetric bounding ellipsoid (bound_xy, bound_xy, 2.25 h_R)
  let b_xy = max(u_vol.hii_if_tint.w, 4.8);
  let inv_ell = vec3<f32>(1.0 / b_xy, 1.0 / b_xy, 1.0 / 2.25);
  let ro_e = (o_gal - u_vol.ambient_cfg.xyz) * inv_ell;
  let rd_e = d_gal * inv_ell;
  let qa = max(dot(rd_e, rd_e), 1e-8);
  let qb = dot(ro_e, rd_e);
  let qc = dot(ro_e, ro_e) - 1.0;
  let disc = qb * qb - qa * qc;
  if (disc <= 1e-5) {
    textureStore(godray_out, vec2<i32>(gid.xy), vec4<f32>(0.0));
    return;
  }
  let sq_d = sqrt(disc);
  var t_enter = max((-qb - sq_d) / qa, t_cam_min);
  var t_exit = (-qb + sq_d) / qa;
  if (t_exit <= t_enter + 1e-3) {
    textureStore(godray_out, vec2<i32>(gid.xy), vec4<f32>(0.0));
    return;
  }

  // In close-range Fly mode, focus high sample density on the local 3.5 * R_loc neighbourhood around camera
  if (is_pinhole) {
    let max_span = max(u_vol.casc_z_cfg.z * 5.5, 4.8);
    t_exit = min(t_exit, t_enter + max_span);
  }

  let n_steps: u32 = 16u;
  let dt = (t_exit - t_enter) / f32(n_steps);
  let ign = spatial_ign(gid.x, gid.y);

  let k_ext = obs.k_ext_flags.xyz;
  let albedo_rgb = u_vol.albedo_g.xyz;
  let g_mean = u_vol.albedo_g.w;
  let halo_c = u_vol.ambient_cfg.xyz;

  var accum_shaft = vec3<f32>(0.0);
  var trans_view = vec3<f32>(1.0);
  var tau_view_grid = 0.0;

  for (var m: u32 = 0u; m < n_steps; m = m + 1u) {
    if (max(trans_view.x, max(trans_view.y, trans_view.z)) < 4e-3) {
      break;
    }
    let t_m = t_enter + (f32(m) + ign) * dt;
    let p_m = o_gal + d_gal * t_m;

    let kv_grid = sample_ext3d_dual(
      t_ext3d, s_ext3d, p_m,
      u_vol.casc0_center, u_vol.casc1_center, u_vol.casc_z_cfg, 0.25,
    );

    // Tenuous extra-planar & cavity dust scattering halo (illuminated when light streams through midplane dust gaps!)
    let rel_h = p_m - halo_c;
    let r_cyl = length(rel_h.xy);
    let r_sph = max(length(rel_h), 1e-3);
    let turb_wisp = 0.58 + 0.84 * textureSampleLevel(t_turb3d, s_turb3d, p_m * 0.34, 0.0).w;
    var kv_amb = dust_param * 0.135 * exp(-r_cyl / 1.95) * exp(-abs(rel_h.z) / 0.78) * turb_wisp;
    if (agn_str > 0.02) {
      let c_cone = abs(dot(rel_h / r_sph, u_vol.agn_cone.xyz));
      let cone_env = smoothstep(u_vol.agn_cone.w - 0.12, min(u_vol.agn_cone.w + 0.08, 0.995), c_cone);
      kv_amb = kv_amb + agn_str * 0.24 * cone_env * exp(-r_sph / 2.4) * turb_wisp;
    }

    // Effective shaft scattering density combines tenuous ambient medium + fine splatted dust rims
    let kv_scat = kv_amb + 0.42 * min(kv_grid, 2.6);
    let dtau_grid = kv_grid * dt;
    let dtau_scat = kv_scat * dt;

    if (dtau_scat > 1e-5) {
      // Pick Slot 0 (Primary Bulge / AGN) + best secondary local light (OB cluster / companion core) at p_m
      var best_sec: u32 = 0u;
      var best_sec_irr = 0.0;
      for (var li: u32 = 1u; li < n_lights; li = li + 1u) {
        let lp = u_vol.lights[li];
        let dl = lp.pos_rad.xyz - p_m;
        let d2 = dot(dl, dl) + lp.pos_rad.w;
        let irr_est = (lp.flux_cone.x + lp.flux_cone.y + lp.flux_cone.z) / max(d2, 1e-4);
        if (irr_est > best_sec_irr) {
          best_sec_irr = irr_est;
          best_sec = li;
        }
      }

      var step_inscatter = vec3<f32>(0.0);
      for (var pick: u32 = 0u; pick < 2u; pick = pick + 1u) {
        if (pick == 1u && best_sec == 0u) {
          break;
        }
        let li = select(0u, best_sec, pick == 1u);
        let lp = u_vol.lights[li];
        let r_soft_l = sqrt(max(lp.pos_rad.w, 1e-4));
        let z_hemi_l = select(0.0, clamp(rel_h.z * 2.8, -1.0, 1.0) * r_soft_l * 0.85, li == 0u);
        let l_pos_eff = lp.pos_rad.xyz + vec3<f32>(0.0, 0.0, z_hemi_l);
        let to_l = l_pos_eff - p_m;
        let d2_raw = dot(to_l, to_l);
        let inv_d = inverseSqrt(max(d2_raw, 1e-6));
        let l_hat = to_l * inv_d; // cloud -> light
        let cone_fac = eval_agn_bicone_factor(-l_hat, u_vol.agn_cone, lp.flux_cone.w);
        let irr_rgb = lp.flux_cone.xyz * (cone_fac / (d2_raw + lp.pos_rad.w));
        if (max(irr_rgb.x, max(irr_rgb.y, irr_rgb.z)) <= 1e-6) {
          continue;
        }

        let tau_sh = march_shadow_tau_5tap(p_m, l_pos_eff, lp.pos_rad.w) * 1.35;
        // Forward scattering when backlit: camera -> cloud `d_gal` aligns with cloud -> light `l_hat`?
        // Wait: photon travels from light -> cloud along `-l_hat`, and scatters along `d_gal`? NO!
        // Photon travels from light -> cloud (`-l_hat`), then from cloud -> camera (`-d_gal`)!
        // Scattering deflection cosine is `dot(-l_hat, -d_gal) = dot(l_hat, d_gal)` (+1 when light is behind cloud!).
        let cos_th = dot(l_hat, d_gal);
        let ph = phase_draine_hg(cos_th, g_mean);
        let shadow_rgb = exp(-min(tau_sh * k_ext, vec3<f32>(22.0)));
        step_inscatter = step_inscatter + (dtau_scat * k_ext) * albedo_rgb * shadow_rgb * irr_rgb * ph;
      }

      let step_phi = self_atten_phi(dtau_grid * k_ext);
      accum_shaft = accum_shaft + trans_view * step_inscatter * step_phi;
    }

    if (dtau_grid > 1e-5) {
      trans_view = trans_view * exp(-min(dtau_grid * k_ext, vec3<f32>(24.0)));
      tau_view_grid = tau_view_grid + dtau_grid;
    }
  }

  textureStore(godray_out, vec2<i32>(gid.xy), vec4<f32>(accum_shaft, tau_view_grid));
}
