// #import ./splat-types.wgsl

// Pass 5: 16x16 Shared-Memory Front-to-Back f32 3DGRT Volumetric Radiative Integrator.
//   - Fast 14-FLOP 2D screen-space Moffat path for resolved point stars (`ARCHETYPE_POINT_STAR`)
//   - Flux-conserving 3-Point Gauss-Hermite front-to-back ray-chord quadrature along [t_* - dt, t_* + dt]
//     for resolved volumetric molecular dust, Stromgren H II nebulae, and AGN outflows (`log2_diam_px > 3.8`)
//   - Multi-phase ionized gas spectral stratification (inner [O III] 5007 A cavity -> outer Ha/[N II]/[S II] wall & caps)
//   - Tier-A 3D Volumetric Dust & PDR In-Scattering: 4-tap Dual-Cascade 96x96x64 3D shadow march + intra-cloud
//     directional turbulence self-shadow + Draine (2003) 3-band albedo + Wrenninge 3-octave HG + Nubis2 powder rim!

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> proj_prims: array<TileProjectedPrim>;
@group(0) @binding(2) var<storage, read> tile_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> tile_caps: array<u32>;
@group(0) @binding(4) var<storage, read> tile_entries: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> fg_emission: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> fg_trans: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> tile_counts_ro: array<u32>;
@group(0) @binding(8) var t_turb3d: texture_3d<f32>;
@group(0) @binding(9) var s_turb3d: sampler;
@group(0) @binding(10) var<uniform> u_vol: VolumetricUniform;
@group(0) @binding(11) var t_ext3d: texture_3d<f32>;
@group(0) @binding(12) var s_ext3d: sampler;

const CHUNK_SIZE: u32 = 64u;

var<workgroup> sh_prims: array<TileProjectedPrim, 64>;
var<workgroup> sh_lights: array<VolumetricLightSource, 24>;
var<workgroup> sh_tile_meta: vec2<u32>;
var<workgroup> sh_tile_mult: vec2<f32>;

// 4-tap cone-traced 3D shadow optical depth from `p_gal` toward `light_pos`, skipping self-voxel radius `t_skip`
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

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.y * 16u + lid.x;
  let tiles_x = u32(obs.tile_cfg.x);
  let num_tiles = u32(obs.tile_cfg.z);
  let tile_id = wid.y * tiles_x + wid.x;

  let n_vol_lights = min(u32(round(u_vol.hg_g_cnt.w)), MAX_VOL_LIGHTS);
  if (tid < MAX_VOL_LIGHTS) {
    sh_lights[tid] = u_vol.lights[tid];
  }

  if (tid == 0u) {
    if (tile_id < num_tiles) {
      let multi_cnt = tile_counts_ro[2u * tile_id];
      let single_cnt = tile_counts_ro[2u * tile_id + 1u];
      let cap_orig = min(multi_cnt + single_cnt, MAX_PRIMS_PER_TILE);
      let budgets = compute_tile_budgets(cap_orig, multi_cnt, single_cnt);
      // CRITICAL SEAM-FREE INVARIANT: Multi-tile splats NEVER multiply by a tile-varying constant (`m_mult === 1.0`)!
      // Only strictly single-tile splats (identically 0.0000 on all 4 tile borders) receive Horvitz-Thompson `s_mult`.
      let s_mult = select(
        1.0,
        min(f32(single_cnt) / f32(max(budgets.y, 1u)), 8.0),
        single_cnt > budgets.y && budgets.y > 0u,
      );
      sh_tile_meta = vec2<u32>(tile_offsets[tile_id], tile_caps[tile_id]);
      sh_tile_mult = vec2<f32>(1.0, s_mult);
    } else {
      sh_tile_meta = vec2<u32>(0u, 0u);
      sh_tile_mult = vec2<f32>(1.0, 1.0);
    }
  }

  let tile_info = workgroupUniformLoad(&sh_tile_meta);
  let tile_mult = workgroupUniformLoad(&sh_tile_mult);
  let tile_off = tile_info.x;
  let tile_cnt = tile_info.y;

  let w_u = u32(obs.screen_cfg.x);
  let h_u = u32(obs.screen_cfg.y);
  let px = wid.x * 16u + lid.x;
  let py = wid.y * 16u + lid.y;
  let inside = (px < w_u) && (py < h_u);

  let xp = f32(px) + 0.5;
  let yp = f32(py) + 0.5;
  let cx = obs.cam_r0.w;
  let cy = obs.cam_r1.w;
  let is_pinhole = obs.reserved0.x > 0.5;
  let persp = obs.screen_cfg.z;

  var o_ray = vec3<f32>(0.0);
  var d_v = vec3<f32>(0.0, 0.0, -1.0);
  if (is_pinhole) {
    let f = max(obs.reserved0.y, 16.0);
    o_ray = vec3<f32>(0.0, 0.0, 0.0);
    d_v = vec3<f32>((xp - cx) / f, (yp - cy) / f, -1.0);
  } else if (persp != 0.0) {
    let p_abs = abs(persp);
    let s_px = max(obs.cam_r2.w, 1e-4);
    o_ray = vec3<f32>(0.0, 0.0, 1.0 / p_abs);
    d_v = vec3<f32>(((xp - cx) / s_px) * p_abs, ((yp - cy) / s_px) * p_abs, -1.0);
  } else {
    let s_px = max(obs.cam_r2.w, 1e-4);
    o_ray = vec3<f32>((xp - cx) / s_px, (yp - cy) / s_px, 0.0);
    d_v = vec3<f32>(0.0, 0.0, -1.0);
  }
  let d_v_norm2 = dot(d_v, d_v);
  let d_v_hat = d_v * inverseSqrt(max(d_v_norm2, 1e-12));
  let pan_gal = vec3<f32>(obs.inv_cam_r0.w, obs.inv_cam_r1.w, obs.inv_cam_r2.w);
  let d_gal_hat = normalize(vec3<f32>(
    dot(obs.inv_cam_r0.xyz, d_v_hat),
    dot(obs.inv_cam_r1.xyz, d_v_hat),
    dot(obs.inv_cam_r2.xyz, d_v_hat),
  ));

  let k_ext = obs.k_ext_flags.xyz;
  let present_mode = obs.counts_pad.z;
  let is_full_scene = present_mode >= 1u;
  let debug_mode = select(0u, obs.counts_pad.w, present_mode == 1u);
  let is_scatter_debug = debug_mode == 6u;
  let near_clip = max(obs.reserved0.z, 0.012);

  let vol_scat_str = select(0.0, u_vol.cfg0.x, is_full_scene && (debug_mode == 0u || is_scatter_debug));
  let albedo_rgb = u_vol.albedo_g.xyz;
  let g_rgb = u_vol.hg_g_cnt.xyz;
  let ms_boost = u_vol.cfg0.z;
  let max_albedo = max(albedo_rgb.x, max(albedo_rgb.y, albedo_rgb.z));
  let enable_inscatter = (vol_scat_str > 1e-3) && (max_albedo > 1e-3) && (n_vol_lights > 0u);

  let hii_oiii = u_vol.hii_oiii_tint.xyz;
  let hii_if = u_vol.hii_if_tint.xyz;
  let hii_strat = u_vol.hii_oiii_tint.w;

  var accum_rgb = vec3<f32>(0.0);
  var trans_rgb = vec3<f32>(1.0);
  var accum_tau_v: f32 = 0.0;
  var overdraw: f32 = 0.0;

  var base: u32 = 0u;
  while (base < tile_cnt) {
    let batch_len = min(CHUNK_SIZE, tile_cnt - base);
    if (tid < batch_len) {
      let prim_idx = tile_entries[tile_off + base + tid].y;
      sh_prims[tid] = proj_prims[prim_idx];
    }
    workgroupBarrier();

    if (inside && max(trans_rgb.x, max(trans_rgb.y, trans_rgb.z)) > 1e-3) {
      for (var k: u32 = 0u; k < batch_len; k = k + 1u) {
        if (is_full_scene && max(trans_rgb.x, max(trans_rgb.y, trans_rgb.z)) < 1.5e-3) {
          break;
        }
        let p = sh_prims[k];
        let arch_word = bitcast<u32>(p.flux_arch.w);
        let arch = arch_word & 0xffu;

        // Fast 2D screen-space Moffat point-star path in Mode A display & linear readback (~14 FLOPs)
        // Note: Only splats emitted as 2D Moffat (`p.a_row0 == 0` & `arch == ARCHETYPE_POINT_STAR`) take this branch.
        if (is_full_scene && arch == ARCHETYPE_POINT_STAR && dot(p.a_row0.xyz, p.a_row0.xyz) < 1e-10) {
          if (!is_scatter_debug) {
            let dx_s = xp - p.mu_qmax.x;
            let dy_s = yp - p.mu_qmax.y;
            let q_2d = (dx_s * dx_s + dy_s * dy_s) * p.mu_qmax.z;
            if (q_2d <= p.mu_qmax.w) {
              let is_single_s = (arch_word & (1u << 23u)) != 0u;
              let s_mult = select(1.0, tile_mult.y, is_single_s);
              let env_s = 0.88 * 1.50 * exp(-0.75 * q_2d) + 0.12 * 0.36 * exp(-0.18 * q_2d);
              accum_rgb = accum_rgb + trans_rgb * (p.flux_arch.xyz * (env_s * s_mult));
              overdraw = overdraw + 1.0;
            }
          }
          continue;
        }

        let do_v = o_ray - p.mu_qmax.xyz;
        let o_tilde = vec3<f32>(
          dot(p.a_row0.xyz, do_v),
          dot(p.a_row1.xyz, do_v),
          dot(p.a_row2.xyz, do_v),
        );
        let d_tilde = vec3<f32>(
          dot(p.a_row0.xyz, d_v),
          dot(p.a_row1.xyz, d_v),
          dot(p.a_row2.xyz, d_v),
        );
        let dt_norm2 = max(dot(d_tilde, d_tilde), 1e-12);
        let inv_dt_norm = inverseSqrt(dt_norm2);
        let t_star = -dot(o_tilde, d_tilde) / dt_norm2;
        let u_loc = o_tilde + t_star * d_tilde;
        let q_perp = dot(u_loc, u_loc);

        if (q_perp <= p.mu_qmax.w) {
          let is_single_tile = (arch_word & (1u << 23u)) != 0u;
          let log2_diam_px = f32((arch_word >> 24u) & 0xffu) * 0.0625;

          var chord_len = sqrt(d_v_norm2) * inv_dt_norm;
          if (is_pinhole && is_full_scene) {
            let erf_arg = (near_clip - t_star) * sqrt(0.5 * dt_norm2);
            let front_frac = 0.5 * (1.0 - erf_approx_f32(erf_arg));
            if (front_frac <= 1e-4) {
              continue;
            }
            chord_len = chord_len * front_frac;
          }

          let ht_mult = select(1.0, tile_mult.y, is_single_tile && is_full_scene);
          let chord_emit = chord_len * ht_mult;
          let chord_tau = chord_len * ht_mult;

          overdraw = overdraw + 1.0;
          let detail = p.a_row1.w;
          let kappa_v = p.a_row0.w;

          // =========================================================================
          // Resolved Volumetric Gas & Dust Branch (`is_full_scene` on Dust / H II / AGN):
          //   - Smooth 1->3 point Gauss-Hermite front-to-back ray-chord quadrature (`log2_diam_px > 3.8`)
          //   - Multi-phase H II [O III] -> Ha/[N II] spectral stratification
          //   - Hillaire (2015) closed-form 3D Draine (2003) multi-scattering!
          // =========================================================================
          let is_vol_cloud =
            is_full_scene &&
            (arch == ARCHETYPE_FRACTAL_DUST || arch == ARCHETYPE_HII_NEBULA || arch == ARCHETYPE_AGN_OUTFLOW);

          if (is_vol_cloud) {
            let phase = phase_from_seed_u32(bitcast<u32>(p.a_row2.w));
            let q_taper_vol = smoothstep(p.mu_qmax.w, p.mu_qmax.w * 0.74, q_perp);
            let g_perp = exp(-0.5 * q_perp) * q_taper_vol;

            // Evaluate 3D incident light field once per hit cloud (Bulge/AGN + strongest local OB/H II hub)
            var has_cloud_light = false;
            var l0_irr = vec3<f32>(0.0);
            var l0_tau_sh = 0.0;
            var l0_cos = 0.0;
            var l1_irr = vec3<f32>(0.0);
            var l1_tau_sh = 0.0;
            var l1_cos = 0.0;
            var u_light_step = vec3<f32>(0.0);

            if (enable_inscatter && kappa_v * chord_tau * g_perp > 2e-3) {
              let p_view_c = o_ray + t_star * d_v;
              let p_gal_c = pan_gal + vec3<f32>(
                dot(obs.inv_cam_r0.xyz, p_view_c),
                dot(obs.inv_cam_r1.xyz, p_view_c),
                dot(obs.inv_cam_r2.xyz, p_view_c),
              );
              let t_skip = max(chord_len * 0.95, u_vol.casc_z_cfg.w * 0.85);

              // Light 0: Extended 3D Galactic Bulge (visible upper/lower hemisphere offset) / AGN Bicone
              let lp0 = sh_lights[0];
              let r_soft0 = sqrt(max(lp0.pos_rad.w, 1e-4));
              let z_hemi0 = clamp(p_gal_c.z * 3.5, -1.0, 1.0) * r_soft0 * 0.85;
              let l0_pos_eff = lp0.pos_rad.xyz + vec3<f32>(0.0, 0.0, z_hemi0);
              let to_0 = l0_pos_eff - p_gal_c;
              let d2_0 = dot(to_0, to_0);
              let l0_hat = to_0 * inverseSqrt(max(d2_0, 1e-6));
              let c0_fac = eval_agn_bicone_factor(-l0_hat, u_vol.agn_cone, lp0.flux_cone.w);
              l0_irr = lp0.flux_cone.xyz * (c0_fac * vol_scat_str / (d2_0 + lp0.pos_rad.w));
              if (max(l0_irr.x, max(l0_irr.y, l0_irr.z)) > 1e-6) {
                l0_tau_sh = march_splat_shadow_4tap(p_gal_c, l0_pos_eff, lp0.pos_rad.w, t_skip) * 0.72;
                l0_cos = dot(l0_hat, d_gal_hat);
                has_cloud_light = true;

                // Map primary light direction into local whitened ellipsoid space for 1-tap directional intra-cloud self-shadow!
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
              if (best_li > 0u) {
                let lp1 = sh_lights[best_li];
                let to_1 = lp1.pos_rad.xyz - p_gal_c;
                let d2_1 = dot(to_1, to_1);
                let l1_hat = to_1 * inverseSqrt(max(d2_1, 1e-6));
                l1_irr = lp1.flux_cone.xyz * (vol_scat_str / (d2_1 + lp1.pos_rad.w));
                if (max(l1_irr.x, max(l1_irr.y, l1_irr.z)) > 1e-6) {
                  l1_tau_sh = march_splat_shadow_4tap(p_gal_c, lp1.pos_rad.xyz, lp1.pos_rad.w, t_skip);
                  l1_cos = dot(l1_hat, d_gal_hat);
                  has_cloud_light = true;
                }
              }
            }

            // C1 resolution-gated 3-point Gauss-Hermite ray-chord quadrature (w_-1 + w_0 + w_+1 === 1.0000!)
            let w_quad = smoothstep(3.8, 5.2, log2_diam_px);
            let use_3pt = w_quad > 1e-3;
            let n_sub = select(1u, 3u, use_3pt);
            let w_side = (1.0 / 6.0) * w_quad;
            let w_mid_q = 1.0 - 2.0 * w_side;
            let ds_chord = 1.15 * sqrt(max(1.0 - (q_perp / max(p.mu_qmax.w, 4.0)) * 0.65, 0.18));
            let d_tilde_hat = d_tilde * inv_dt_norm;

            for (var sub: u32 = 0u; sub < n_sub; sub = sub + 1u) {
              var s_off = 0.0;
              var w_sub = 1.0;
              if (use_3pt) {
                if (sub == 0u) {
                  s_off = -ds_chord;
                  w_sub = w_side;
                } else if (sub == 1u) {
                  s_off = 0.0;
                  w_sub = w_mid_q;
                } else {
                  s_off = ds_chord;
                  w_sub = w_side;
                }
              }

              let u_sub = u_loc + s_off * d_tilde_hat;
              let q_sub = q_perp + s_off * s_off;

              var m_emit = 1.0;
              var m_tau = 1.0;
              var emit_tint = vec3<f32>(1.0);

              if (arch == ARCHETYPE_FRACTAL_DUST) {
                let fil = eval_dust_filament_3d_tex(t_turb3d, s_turb3d, u_sub, phase, detail, log2_diam_px);
                m_emit = fil;
                m_tau = fil;
              } else if (arch == ARCHETYPE_HII_NEBULA) {
                let hii_v = eval_hii_shell_3d_tex(t_turb3d, s_turb3d, u_sub, q_sub, phase, detail, log2_diam_px);
                m_emit = hii_v.x;
                m_tau = hii_v.y;
                let z_t = hii_v.z * hii_strat;
                if (z_t < 0.0) {
                  emit_tint = mix(vec3<f32>(1.0), hii_oiii, min(-z_t, 1.0));
                } else if (z_t > 0.0) {
                  emit_tint = mix(vec3<f32>(1.0), hii_if, min(z_t, 1.0));
                }
              } else {
                let u_agn = u_sub * vec3<f32>(1.8, 1.8, 0.65);
                let fil_agn = eval_dust_filament_3d_tex(t_turb3d, s_turb3d, u_agn, phase, detail, log2_diam_px);
                m_emit = fil_agn;
                m_tau = fil_agn;
              }

              let env_e_sub = w_sub * g_perp * m_emit;
              let env_t_sub = w_sub * g_perp * m_tau;

              let sub_emit_rgb = select(p.flux_arch.xyz * emit_tint * (chord_emit * env_e_sub), vec3<f32>(0.0), is_scatter_debug);
              let dtau_v = clamp(kappa_v * chord_tau * env_t_sub, 0.0, 18.0);
              var inscatter_rgb = vec3<f32>(0.0);

              if (has_cloud_light && dtau_v > 1e-5) {
                // Directional intra-cloud self-shadowing: sample turbulent ridge slightly toward Light 0!
                var tau_intra = 0.35 * dtau_v * (f32(sub) * 0.65 + 0.35);
                if (dot(u_light_step, u_light_step) > 1e-4) {
                  let uvw_sh = vec3<f32>(
                    (u_sub.x + u_light_step.x) * 0.24,
                    (u_sub.y + u_light_step.y) * 0.44,
                    (u_sub.z + u_light_step.z) * 0.52,
                  ) + phase * 0.318309886;
                  let sh_ridge = clamp(0.5 + (textureSampleLevel(t_turb3d, s_turb3d, uvw_sh, 0.0).x - 0.5) * 1.8, 0.15, 2.2);
                  tau_intra = tau_intra + 0.42 * kappa_v * chord_tau * g_perp * sh_ridge * 0.33;
                }

                if (max(l0_irr.x, max(l0_irr.y, l0_irr.z)) > 1e-6) {
                  inscatter_rgb = inscatter_rgb + eval_volumetric_inscatter_rgb(
                    dtau_v, l0_tau_sh + tau_intra, l0_cos, l0_irr, k_ext, albedo_rgb, g_rgb, ms_boost,
                  );
                }
                if (max(l1_irr.x, max(l1_irr.y, l1_irr.z)) > 1e-6) {
                  inscatter_rgb = inscatter_rgb + eval_volumetric_inscatter_rgb(
                    dtau_v, l1_tau_sh + tau_intra * 0.65, l1_cos, l1_irr, k_ext, albedo_rgb, g_rgb, ms_boost,
                  );
                }
              }

              if (dtau_v > 1e-5) {
                let tau_rgb = dtau_v * k_ext;
                let phi = self_atten_phi(tau_rgb);
                // `inscatter_rgb` already incorporates Hillaire's `(1 - exp(-tau_rgb))` exact slab integral!
                accum_rgb = accum_rgb + trans_rgb * (sub_emit_rgb * phi + inscatter_rgb);
                trans_rgb = trans_rgb * exp(-min(tau_rgb, vec3<f32>(30.0)));
                accum_tau_v = accum_tau_v + dtau_v;
              } else {
                accum_rgb = accum_rgb + trans_rgb * sub_emit_rgb;
              }
            }
            continue;
          }

          // =========================================================================
          // Smooth Stellar / Cluster / Linear Parity (`present_mode == 0u`) Single-Chord Path
          // =========================================================================
          let q_3d = q_perp;
          var env_emit: f32 = 0.0;
          var env_tau: f32 = 0.0;

          if (arch == ARCHETYPE_DIFFUSE_STELLAR) {
            let q_taper_s = select(1.0, smoothstep(p.mu_qmax.w, p.mu_qmax.w * 0.72, q_3d), is_full_scene);
            if (is_full_scene && detail > 1.2) {
              let c_exp = clamp(detail, 1.60, 2.55);
              let q_gen = pow(
                pow(abs(u_loc.x) + 1e-5, c_exp) +
                pow(abs(u_loc.y) + 1e-5, c_exp) +
                pow(abs(u_loc.z) + 1e-5, c_exp),
                2.0 / c_exp,
              );
              let g = exp(-0.5 * q_gen) * (1.0 - 0.14 * (c_exp - 2.0)) * q_taper_s;
              env_emit = g;
              env_tau = g;
            } else {
              let g = exp(-0.5 * q_3d) * q_taper_s;
              env_emit = g;
              env_tau = g;
            }
          } else if (arch == ARCHETYPE_FRACTAL_DUST) {
            // Reached only in canonical linear mode (`present_mode == 0u`)
            let phase = phase_from_seed_u32(bitcast<u32>(p.a_row2.w));
            let g = exp(-0.5 * q_3d) * eval_dust_filament_3d(u_loc, phase, detail);
            env_emit = g;
            env_tau = g;
          } else if (arch == ARCHETYPE_HII_NEBULA) {
            // Reached only in canonical linear mode (`present_mode == 0u`)
            let phase = phase_from_seed_u32(bitcast<u32>(p.a_row2.w));
            let g = exp(-0.5 * q_3d);
            env_emit = g * eval_hii_shell_3d(u_loc, q_3d, phase, detail);
            let r_u = sqrt(max(q_3d, 0.0));
            env_tau = g * smoothstep(0.45, 1.35, r_u) * 1.25;
          } else if (arch == ARCHETYPE_STAR_CLUSTER) {
            var core_transfer = 1.0;
            if (is_full_scene) {
              core_transfer = 1.0 - 0.48 * smoothstep(5.8, 8.2, log2_diam_px);
            }
            let king = (0.62 * 2.2 * exp(-1.1 * q_3d) * core_transfer) + 0.38 * 0.65 * exp(-0.325 * q_3d);
            var gran = 1.0;
            if (detail > 1e-4) {
              let phase = phase_from_seed_u32(bitcast<u32>(p.a_row2.w));
              var ng = 0.5;
              if (is_full_scene) {
                ng = textureSampleLevel(t_turb3d, s_turb3d, u_loc * 0.62 + phase * 0.318309886, 0.0).w;
              } else {
                ng = vnoise3_f32(u_loc * 3.4 + phase * 6.13, 0x165667b1u);
              }
              gran = mix(1.0, clamp(0.58 + 1.15 * ng * ng, 0.38, 1.85), clamp(detail, 0.0, 1.0));
            }
            env_emit = king * gran;
            env_tau = 0.0;
          } else if (arch == ARCHETYPE_POINT_STAR) {
            let q_taper_pt = select(1.0, smoothstep(p.mu_qmax.w, p.mu_qmax.w * 0.72, q_3d), is_full_scene);
            env_emit = select(
              0.84 * 1.35 * exp(-0.675 * q_3d) + 0.16 * 0.32 * exp(-0.16 * q_3d),
              exp(-0.5 * q_3d) * q_taper_pt,
              is_full_scene,
            );
            env_tau = 0.0;
          } else {
            let phase = phase_from_seed_u32(bitcast<u32>(p.a_row2.w));
            let g = exp(-0.5 * q_3d) * eval_dust_filament_3d(u_loc * vec3<f32>(1.8, 1.8, 0.65), phase, detail);
            env_emit = g;
            env_tau = g;
          }

          let emit_rgb = select(p.flux_arch.xyz * (chord_emit * env_emit), vec3<f32>(0.0), is_scatter_debug);
          let tau_v = clamp(kappa_v * chord_tau * env_tau, 0.0, 18.0);
          if (tau_v > 1e-5) {
            let tau_rgb = tau_v * k_ext;
            let phi = self_atten_phi(tau_rgb);
            accum_rgb = accum_rgb + trans_rgb * emit_rgb * phi;
            trans_rgb = trans_rgb * exp(-min(tau_rgb, vec3<f32>(30.0)));
            accum_tau_v = accum_tau_v + tau_v;
          } else {
            accum_rgb = accum_rgb + trans_rgb * emit_rgb;
          }
        }
      }
    }
    workgroupBarrier();
    base = base + CHUNK_SIZE;
  }

  if (inside) {
    let pix_idx = py * w_u + px;
    fg_emission[pix_idx] = vec4<f32>(accum_rgb, accum_tau_v);
    fg_trans[pix_idx] = vec4<f32>(trans_rgb, overdraw);
  }
}
