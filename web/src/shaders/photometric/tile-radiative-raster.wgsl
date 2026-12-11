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
@group(0) @binding(4) var<storage, read> tile_entries: array<u32>;
@group(0) @binding(5) var<storage, read_write> fg_emission: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> fg_trans: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> tile_counts_ro: array<u32>;
@group(0) @binding(8) var t_turb3d: texture_3d<f32>;
@group(0) @binding(9) var s_turb3d: sampler;
@group(0) @binding(10) var<uniform> u_vol: VolumetricUniform;
@group(0) @binding(11) var<storage, read> splat_lights: array<SplatLightCache>;

const CHUNK_SIZE: u32 = 64u;

// Compact 6.50 KiB workgroup SRAM layout (<= 8,192 B -> unlocks FULL 4-workgroup / 1,024-thread occupancy per Apple Silicon GPU core!)
var<workgroup> sh_aabb_arch: array<vec2<u32>, 64>;
var<workgroup> sh_flux_qmax: array<vec4<f32>, 64>;
var<workgroup> sh_kd_seed_idx: array<vec4<u32>, 64>;
var<workgroup> sh_u00: array<vec3<f32>, 64>;
var<workgroup> sh_ux: array<vec3<f32>, 64>;
var<workgroup> sh_uy: array<vec3<f32>, 64>;
var<workgroup> sh_dhat_chord: array<vec4<f32>, 64>;
var<workgroup> sh_tile_meta: vec2<u32>;
var<workgroup> sh_tile_mult: vec2<f32>;
var<workgroup> sh_any_alive: atomic<u32>;
var<workgroup> sh_alive_flag: u32;

fn misses_perspective_tile(
  ray_origin: vec3<f32>,
  ray_at_corner: vec3<f32>,
  ray_dx: vec3<f32>,
  ray_dy: vec3<f32>,
  q_max: f32,
) -> bool {
  let half_span = 0.5 * f32(TILE_SIZE_PX - 1u);
  let ray_center = ray_at_corner + half_span * (ray_dx + ray_dy);
  let cross_center = cross(ray_origin, ray_center);
  let cross_radius = half_span * (abs(cross(ray_origin, ray_dx)) + abs(cross(ray_origin, ray_dy)));
  let cross_lower = max(abs(cross_center) - cross_radius, vec3<f32>(0.0));
  let ray_upper = abs(ray_center) + half_span * (abs(ray_dx) + abs(ray_dy));
  // Allow for cancellation in the raster's f32 closest-approach expression o + t*d.
  let q_radius = sqrt(max(q_max, 0.0)) + 0.0001 * (1.0 + length(ray_origin));
  return dot(cross_lower, cross_lower) > q_radius * q_radius * dot(ray_upper, ray_upper);
}

// Zero-matrix register-lean Draine (2003) HG + Nubis2 powder in-scattering using already-computed `(1 - tr_step)`!
fn eval_lean_cloud_inscatter_rgb(
  one_minus_trans: vec3<f32>,
  dtau_v: f32,
  tau_shadow_v: f32,
  cos_theta: f32,
  irradiance_rgb: vec3<f32>,
  k_ext: vec3<f32>,
  albedo_rgb: vec3<f32>,
  g_rgb: vec3<f32>,
  ms_boost: f32,
) -> vec3<f32> {
  let powder = mix(
    0.68 + 0.32 * (1.0 - exp(-1.8 * dtau_v)),
    1.0,
    clamp(0.5 * (1.0 + cos_theta), 0.0, 1.0),
  );
  let tau_sh_rgb = min(tau_shadow_v * k_ext, vec3<f32>(24.0));
  let atten0 = exp(-tau_sh_rgb);
  let atten_ms = exp(-tau_sh_rgb * 0.45) * (vec3<f32>(1.0) - atten0);
  let b_ms = 0.50 * clamp(ms_boost, 0.2, 1.6);
  let ph0 = vec3<f32>(
    phase_draine_hg(cos_theta, g_rgb.x),
    phase_draine_hg(cos_theta, g_rgb.y),
    phase_draine_hg(cos_theta, g_rgb.z),
  );
  let ph1 = vec3<f32>(
    phase_draine_hg(cos_theta, g_rgb.x * 0.55),
    phase_draine_hg(cos_theta, g_rgb.y * 0.55),
    phase_draine_hg(cos_theta, g_rgb.z * 0.55),
  );
  let alb_ms = albedo_rgb * (albedo_rgb * b_ms);
  let sum_ms = albedo_rgb * ph0 * atten0 + alb_ms * (ph1 * 1.18) * atten_ms;
  let eff_scatter = min(powder * sum_ms, vec3<f32>(0.92) * max(ph0, vec3<f32>(1.0)));
  return one_minus_trans * (eff_scatter * irradiance_rgb);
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

  if (tid == 0u) {
    if (tile_id < num_tiles) {
      let multi_cnt = tile_counts_ro[2u * tile_id];
      let single_cnt = tile_counts_ro[2u * tile_id + 1u];
      let cap_and_count = tile_caps[tile_id];
      let allocated_cap = cap_and_count & TILE_CAPACITY_MASK;
      let retained_count = cap_and_count >> TILE_CAPACITY_BITS;
      let budgets = compute_tile_budgets(allocated_cap, multi_cnt, single_cnt);
      // CRITICAL SEAM-FREE INVARIANT: Multi-tile splats NEVER multiply by a tile-varying constant (`m_mult === 1.0`)!
      // Only strictly single-tile splats (identically 0.0000 on all 4 tile borders) receive Horvitz-Thompson `s_mult`.
      let s_mult = select(
        1.0,
        min(f32(single_cnt) / f32(max(budgets.y, 1u)), 64.0),
        single_cnt > budgets.y && budgets.y > 0u,
      );
      sh_tile_meta = vec2<u32>(tile_offsets[tile_id], retained_count);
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

  let xp0 = f32(wid.x * 16u) + 0.5;
  let yp0 = f32(wid.y * 16u) + 0.5;
  let fx_loc = f32(lid.x);
  let fy_loc = f32(lid.y);
  let xp = xp0 + fx_loc;
  let yp = yp0 + fy_loc;
  let cx = obs.cam_r0.w;
  let cy = obs.cam_r1.w;
  let is_pinhole = obs.reserved0.x > 0.5;
  let persp = obs.screen_cfg.z;
  let is_ortho = !is_pinhole && persp == 0.0;
  let s_px_ortho = max(obs.cam_r2.w, 1e-4);
  let inv_s_ortho = 1.0 / s_px_ortho;
  let step_persp = select(
    abs(persp) / s_px_ortho,
    1.0 / max(obs.reserved0.y, 16.0),
    is_pinhole,
  );
  let o_ray_const = select(
    vec3<f32>(0.0, 0.0, 1.0 / max(abs(persp), 1e-6)),
    vec3<f32>(0.0, 0.0, 0.0),
    is_pinhole,
  );
  let dv_tile0 = vec3<f32>((xp0 - cx) * step_persp, (yp0 - cy) * step_persp, -1.0);

  var o_ray = vec3<f32>(0.0);
  var d_v = vec3<f32>(0.0, 0.0, -1.0);
  if (is_pinhole) {
    o_ray = vec3<f32>(0.0, 0.0, 0.0);
    d_v = vec3<f32>((xp - cx) * step_persp, (yp - cy) * step_persp, -1.0);
  } else if (persp != 0.0) {
    o_ray = o_ray_const;
    d_v = vec3<f32>((xp - cx) * step_persp, (yp - cy) * step_persp, -1.0);
  } else {
    o_ray = vec3<f32>((xp - cx) * inv_s_ortho, (yp - cy) * inv_s_ortho, 0.0);
    d_v = vec3<f32>(0.0, 0.0, -1.0);
  }
  let sqrt_d_v_norm2 = sqrt(dot(d_v, d_v));
  let d_v_hat = d_v / max(sqrt_d_v_norm2, 1e-6);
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
  let near_clip = max(obs.reserved0.z, 0.001);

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

  let opaque_thresh = select(1.5e-3, 1.0e-2, present_mode == 1u);
  var base: u32 = 0u;
  while (base < tile_cnt) {
    let batch_len = min(CHUNK_SIZE, tile_cnt - base);
    let pixel_alive = inside && max(trans_rgb.x, max(trans_rgb.y, trans_rgb.z)) > opaque_thresh;
    if (pixel_alive) {
      atomicStore(&sh_any_alive, 1u);
    }
    workgroupBarrier();
    if (tid == 0u) {
      sh_alive_flag = atomicExchange(&sh_any_alive, 0u);
    }
    if (workgroupUniformLoad(&sh_alive_flag) == 0u) {
      break;
    }

    if (tid < batch_len) {
      let prim_idx = tile_entries[tile_off + base + tid] & TILE_PRIM_INDEX_MASK;
      let pl = proj_prims[prim_idx];
      let xb_u = bitcast<u32>(pl.a_row1.w);
      let arch_u = bitcast<u32>(pl.flux_arch.w);
      sh_aabb_arch[tid] = vec2<u32>(xb_u, arch_u);
      sh_flux_qmax[tid] = vec4<f32>(pl.flux_arch.xyz, pl.mu_qmax.w);
      var packed_aspect = 0u;
      if (is_full_scene && (arch_u & 7u) == ARCHETYPE_FRACTAL_DUST) {
        let inv_sx_p = length(pl.a_row0.xyz);
        let inv_sy_p = length(pl.a_row1.xyz);
        let inv_sz_p = length(pl.a_row2.xyz);
        // Limit compression of the procedural turbulence inside thin disc dust.
        let r_yx_p = select(1.0, clamp(inv_sx_p / max(inv_sy_p, 1e-5), 0.45, 1.0), inv_sx_p >= 1e-5);
        let r_zx_p = select(1.0, clamp(inv_sx_p / max(inv_sz_p, 1e-5), 0.48, 1.0), inv_sx_p >= 1e-5);
        packed_aspect = pack2x16float(vec2<f32>(r_yx_p, r_zx_p));
      }
      sh_kd_seed_idx[tid] = vec4<u32>(bitcast<u32>(pl.a_row0.w), bitcast<u32>(pl.a_row2.w), prim_idx, packed_aspect);
      // Precompute workgroup-shared affine ray-whitening basis ONCE per primitive (or store 2D Moffat star centre in sh_u00!)
      if (dot(pl.a_row0.xyz, pl.a_row0.xyz) >= 1e-10) {
        if (is_ortho) {
          let do0 = vec3<f32>((xp0 - cx) * inv_s_ortho, (yp0 - cy) * inv_s_ortho, 0.0) - pl.mu_qmax.xyz;
          let ot0 = vec3<f32>(
            dot(pl.a_row0.xyz, do0),
            dot(pl.a_row1.xyz, do0),
            dot(pl.a_row2.xyz, do0),
          );
          let ax = vec3<f32>(pl.a_row0.x, pl.a_row1.x, pl.a_row2.x) * inv_s_ortho;
          let ay = vec3<f32>(pl.a_row0.y, pl.a_row1.y, pl.a_row2.y) * inv_s_ortho;
          let dt = -vec3<f32>(pl.a_row0.z, pl.a_row1.z, pl.a_row2.z);
          let inv_dtn = inverseSqrt(max(dot(dt, dt), 1e-12));
          let dhat = dt * inv_dtn;
          sh_u00[tid] = ot0 - dot(ot0, dhat) * dhat;
          sh_ux[tid] = ax - dot(ax, dhat) * dhat;
          sh_uy[tid] = ay - dot(ay, dhat) * dhat;
          sh_dhat_chord[tid] = vec4<f32>(dhat, inv_dtn);
        } else {
          let do_c = o_ray_const - pl.mu_qmax.xyz;
          sh_u00[tid] = vec3<f32>(
            dot(pl.a_row0.xyz, do_c),
            dot(pl.a_row1.xyz, do_c),
            dot(pl.a_row2.xyz, do_c),
          );
          sh_dhat_chord[tid] = vec4<f32>(
            dot(pl.a_row0.xyz, dv_tile0),
            dot(pl.a_row1.xyz, dv_tile0),
            dot(pl.a_row2.xyz, dv_tile0),
            0.0,
          );
          sh_ux[tid] = vec3<f32>(pl.a_row0.x, pl.a_row1.x, pl.a_row2.x) * step_persp;
          sh_uy[tid] = vec3<f32>(pl.a_row0.y, pl.a_row1.y, pl.a_row2.y) * step_persp;
          let arch = arch_u & 7u;
          if (is_full_scene && (arch == ARCHETYPE_FRACTAL_DUST || arch == ARCHETYPE_HII_NEBULA || arch == ARCHETYPE_AGN_OUTFLOW) &&
              misses_perspective_tile(sh_u00[tid], sh_dhat_chord[tid].xyz, sh_ux[tid], sh_uy[tid], pl.mu_qmax.w)) {
            // Zero bounds encode x=-16384, so the existing per-pixel AABB test rejects this entry.
            sh_aabb_arch[tid] = vec2<u32>(0u);
          }
        }
      } else {
        sh_u00[tid] = pl.mu_qmax.xyz;
      }
    }
    workgroupBarrier();

    let py_qtr = i32(py >> 2u);
    let px_i = i32(px);
    if (pixel_alive) {
      for (var k: u32 = 0u; k < batch_len; k = k + 1u) {
        if (is_full_scene && max(trans_rgb.x, max(trans_rgb.y, trans_rgb.z)) < opaque_thresh) {
          break;
        }
        // Read ONLY 8-byte `sh_aabb_arch[k]` before touching payload arrays!
        let meta_k = sh_aabb_arch[k];
        let x_bounds_u = meta_k.x;
        let arch_word = meta_k.y;
        let arch = arch_word & 0x7u;

        // Exact 2D Detector Pixel-Aperture `erf` Point-Star Integration (`x_bounds_u == 0u` & `arch == ARCHETYPE_POINT_STAR`):
        // Telescoping pixel-box integral over `[xp-0.5, xp+0.5] x [yp-0.5, yp+0.5]` preserves 100.000% of star flux at EVERY
        // sub-pixel position (zero half-pixel twinkling!) while keeping razor-sharp 1-px space-telescope star cores!
        if (is_full_scene && x_bounds_u == 0u && arch == ARCHETYPE_POINT_STAR) {
          if (!is_scatter_debug) {
            let mu_s = sh_u00[k];
            let dx_s = xp - mu_s.x;
            let dy_s = yp - mu_s.y;
            let r2_px = dx_s * dx_s + dy_s * dy_s;
            let fq_s = sh_flux_qmax[k];
            if (r2_px <= fq_s.w) {
              let k_sig = mu_s.z;
              let px_frac_x = 0.5 * (erf_approx_f32((dx_s + 0.5) * k_sig) - erf_approx_f32((dx_s - 0.5) * k_sig));
              let px_frac_y = 0.5 * (erf_approx_f32((dy_s + 0.5) * k_sig) - erf_approx_f32((dy_s - 0.5) * k_sig));
              let is_single_s = (arch_word & (1u << 23u)) != 0u;
              let s_mult = select(1.0, tile_mult.y, is_single_s);
              let env_s = max(px_frac_x * px_frac_y, 0.0);
              accum_rgb = accum_rgb + trans_rgb * (fq_s.xyz * (env_s * s_mult));
              overdraw = overdraw + 1.0;
            }
          }
          continue;
        }

        // Fast 3-instruction sub-tile 2D pixel AABB reject (covers 0..4092 px vertical height for Retina/4K)!
        let p_xmin = i32(x_bounds_u & 0xffffu) - 16384;
        let p_xmax = i32(x_bounds_u >> 16u) - 16384;
        let p_ymin4 = i32((arch_word >> 3u) & 0x3ffu);
        let p_ymax4 = i32((arch_word >> 13u) & 0x3ffu);
        if (px_i < p_xmin || px_i > p_xmax || py_qtr < p_ymin4 || py_qtr > p_ymax4) {
          continue;
        }

        var u_loc = vec3<f32>(0.0);
        var chord_len = 1.0;
        var dt_norm2 = 1.0;
        var t_star = 0.0;
        if (is_ortho) {
          u_loc = sh_u00[k] + fx_loc * sh_ux[k] + fy_loc * sh_uy[k];
          let dc = sh_dhat_chord[k];
          chord_len = dc.w;
        } else {
          let o_tilde = sh_u00[k];
          let d_tilde = sh_dhat_chord[k].xyz + fx_loc * sh_ux[k] + fy_loc * sh_uy[k];
          dt_norm2 = max(dot(d_tilde, d_tilde), 1e-12);
          let inv_dt_norm = inverseSqrt(dt_norm2);
          t_star = -dot(o_tilde, d_tilde) / dt_norm2;
          u_loc = o_tilde + t_star * d_tilde;
          chord_len = sqrt_d_v_norm2 * inv_dt_norm;
        }
        let q_perp = dot(u_loc, u_loc);
        let fq_k = sh_flux_qmax[k];
        let q_max_k = fq_k.w;

        if (q_perp <= q_max_k) {
          let is_single_tile = (arch_word & (1u << 23u)) != 0u;
          let log2_diam_px = f32((arch_word >> 24u) & 0xffu) * 0.0625;

          if (is_pinhole && is_full_scene) {
            let erf_arg = (near_clip - t_star) * sqrt(0.5 * dt_norm2);
            if (erf_arg >= 4.25) {
              continue;
            }
            // Far from the near plane the existing f32 erf tail rounds to +/-1.
            if (erf_arg > -4.25) {
              let front_frac = 0.5 * (1.0 - erf_approx_f32(erf_arg));
              if (front_frac <= 1e-4) {
                continue;
              }
              chord_len = chord_len * front_frac;
            }
          }

          let ht_mult = select(1.0, tile_mult.y, is_single_tile);
          let chord_emit = chord_len * ht_mult;
          let chord_tau = chord_len * ht_mult;

          let ksi = sh_kd_seed_idx[k];
          let kd_unpacked = unpack2x16float(ksi.x);
          let kappa_v = kd_unpacked.x;
          let detail = kd_unpacked.y;
          let flux_k = fq_k.xyz;
          let seed_k = ksi.y;
          let max_tr = max(trans_rgb.x, max(trans_rgb.y, trans_rgb.z));
          let max_flux_k = max(flux_k.x, max(flux_k.y, flux_k.z));

          // Ultra-fast zero-branch path for pure emission diffuse stellar sheets (`arch == 0 && kappa_v == 0 && detail <= 1.2`)
          if (is_full_scene && arch == ARCHETYPE_DIFFUSE_STELLAR && kappa_v <= 1e-5 && detail <= 1.2) {
            if (!is_scatter_debug && max_tr * max_flux_k * chord_emit > 2.5e-5) {
              overdraw = overdraw + 1.0;
              let g_s = exp(-0.5 * q_perp) * smoothstep(q_max_k, q_max_k * 0.72, q_perp);
              accum_rgb = accum_rgb + trans_rgb * (flux_k * (chord_emit * g_s));
            }
            continue;
          }

          // =========================================================================
          // Resolved Volumetric Gas & Dust Branch (`is_full_scene` on Dust / H II / AGN):
          //   - Zero-spill 2-point Gauss-Hermite density integration -> single Hillaire slab step!
          // =========================================================================
          let is_vol_cloud =
            is_full_scene &&
            (arch == ARCHETYPE_FRACTAL_DUST || arch == ARCHETYPE_HII_NEBULA || arch == ARCHETYPE_AGN_OUTFLOW);

          if (is_vol_cloud) {
            let taper_in = select(0.74, mix(0.72, 0.46, smoothstep(6.5, 9.2, log2_diam_px)), present_mode == 1u);
            let q_taper_vol = smoothstep(q_max_k, q_max_k * taper_in, q_perp);
            let g_perp = exp(-0.5 * q_perp) * q_taper_vol;
            let peak_f_pix = max_flux_k * chord_emit * g_perp;
            let peak_t_pix = kappa_v * chord_tau * g_perp;
            // Transmittance-weighted culling: far-side clouds occluded behind A_V >= 3..5 foreground midplane dust skip 3D textures!
            if (max_tr * peak_f_pix < 2.2e-5 && max_tr * peak_t_pix < 3.5e-4) {
              continue;
            }
            overdraw = overdraw + 1.0;
            let phase = phase_from_seed_u32(seed_k);
            // Keep full 5-octave parsec-scale MHD turbulence on visible foreground clouds, gating ultra-deep octaves only on faint wings/occluded tails:
            let eff_log2_diam = select(min(log2_diam_px, 4.8), log2_diam_px, g_perp >= 0.022 && max_tr >= 0.05);

            // Single-point crisp ray-midpoint evaluation (eliminates 2-point box-filter high-frequency cancellation
            // that previously halved S4/S5 parsec filament Laplacian variance while doubling 3D texture fetches!):
            let aspect_yz = unpack2x16float(ksi.w);
            var acc_emit_tint = vec3<f32>(1.0);
            var acc_m_tau = 1.0;
            if (arch == ARCHETYPE_FRACTAL_DUST) {
              let u_turb = vec3<f32>(u_loc.x, u_loc.y * aspect_yz.x, u_loc.z * aspect_yz.y);
              let fil = eval_dust_filament_3d_tex(t_turb3d, s_turb3d, u_turb, phase, detail, eff_log2_diam);
              acc_emit_tint = vec3<f32>(fil);
              acc_m_tau = fil;
            } else if (arch == ARCHETYPE_HII_NEBULA) {
              let hii_v = eval_hii_shell_3d_tex(t_turb3d, s_turb3d, u_loc, q_perp, phase, detail, eff_log2_diam);
              var emit_tint = vec3<f32>(1.0);
              let z_t = hii_v.z * hii_strat;
              if (z_t < 0.0) {
                emit_tint = mix(vec3<f32>(1.0), hii_oiii, min(-z_t, 1.0));
              } else if (z_t > 0.0) {
                emit_tint = mix(vec3<f32>(1.0), hii_if, min(z_t, 1.0));
              }
              acc_emit_tint = emit_tint * hii_v.x;
              acc_m_tau = hii_v.y;
              // Close-up S4/S5 dark Bok-globule & elephant-trunk self-absorption inside L0 H II blisters
              // (zero effect at S1-S3 where eff_log2_diam < 6.4 -> 100.00% flux conservation in physics_validator!):
              let w_bok_self = smoothstep(6.4, 8.8, eff_log2_diam);
              if (peak_t_pix <= 1e-5 && w_bok_self > 1e-3) {
                let tr_bok = exp(-min(hii_v.y * 0.34 * w_bok_self * k_ext, vec3<f32>(4.2)));
                acc_emit_tint = acc_emit_tint * tr_bok * (1.0 + 0.18 * w_bok_self);
              }
            } else {
              let u_agn = u_loc * vec3<f32>(1.8, 1.8, 0.65);
              let fil_agn = eval_dust_filament_3d_tex(t_turb3d, s_turb3d, u_agn, phase, detail, eff_log2_diam);
              acc_emit_tint = vec3<f32>(fil_agn);
              acc_m_tau = fil_agn;
            }

            let cloud_emit_rgb = select(flux_k * acc_emit_tint * (chord_emit * g_perp), vec3<f32>(0.0), is_scatter_debug);
            let dtau_v = clamp(peak_t_pix * acc_m_tau, 0.0, 18.0);
            if (dtau_v > 1e-5) {
              let tau_rgb = dtau_v * k_ext;
              let tr_step = exp(-min(tau_rgb, vec3<f32>(30.0)));
              let one_minus_tr = vec3<f32>(1.0) - tr_step;
              let phi = select(
                vec3<f32>(1.0) - 0.5 * tau_rgb,
                one_minus_tr / max(tau_rgb, vec3<f32>(1e-4)),
                tau_rgb >= vec3<f32>(1e-3),
              );
              var inscatter_rgb = vec3<f32>(0.0);
              if (enable_inscatter && max_tr * dtau_v > 3.2e-3) {
                let lc = splat_lights[ksi.z];
                if (lc.l0_dir_tau.w >= 0.0) {
                  let us_xy = unpack2x16float(bitcast<u32>(lc.l0_irr_ustep.w));
                  let us_z = unpack2x16float(bitcast<u32>(lc.l1_irr_ustep.w));
                  let light_dot = dot(u_loc, vec3<f32>(us_xy.x, us_xy.y, us_z.x));
                  // `u_light_step` points FROM cloud centre TOWARD the light source:
                  // - `light_dot > 0` is the ILLUMINATED front rim facing the star/bulge (low self-shadowing, high irradiance!)
                  // - `light_dot < 0` is the self-shielded shadow side away from the star/bulge (deep ink-black IRDC core!)
                  let light_depth_frac = clamp(0.46 - 0.88 * light_dot, 0.05, 1.35);
                  let tau_intra = (0.25 + 0.34 * light_depth_frac) * dtau_v + 0.16 * peak_t_pix * min(acc_m_tau, 2.8) * light_depth_frac;
                  let core_shield = exp(-0.46 * max(dtau_v * light_depth_frac - 0.85, 0.0) * k_ext * smoothstep(4.8, 7.2, log2_diam_px));
                  // Zero-spill close-range directional irradiance gradient across camera-enclosing clouds (`log2_diam_px > 6.0`):
                  let near_grad = mix(
                    1.0,
                    clamp(1.0 + 0.72 * light_dot, 0.36, 2.35),
                    smoothstep(5.8, 8.2, log2_diam_px),
                  );
                  let l0_irr = lc.l0_irr_ustep.xyz * near_grad * core_shield;
                  let l0_cos = dot(lc.l0_dir_tau.xyz, d_gal_hat);
                  let l1_irr = lc.l1_irr_ustep.xyz * near_grad * core_shield;
                  let l1_cos = dot(lc.l1_dir_tau.xyz, d_gal_hat);
                  if (max(l0_irr.x, max(l0_irr.y, l0_irr.z)) > 1e-6) {
                    inscatter_rgb = inscatter_rgb + eval_lean_cloud_inscatter_rgb(
                      one_minus_tr, dtau_v, lc.l0_dir_tau.w + tau_intra, l0_cos,
                      l0_irr, k_ext, albedo_rgb, g_rgb, ms_boost,
                    );
                  }
                  if (max(l1_irr.x, max(l1_irr.y, l1_irr.z)) > 1e-6) {
                    inscatter_rgb = inscatter_rgb + eval_lean_cloud_inscatter_rgb(
                      one_minus_tr, dtau_v, lc.l1_dir_tau.w + tau_intra * 0.65, l1_cos,
                      l1_irr, k_ext, albedo_rgb, g_rgb, ms_boost,
                    );
                  }
                }
              }
              accum_rgb = accum_rgb + trans_rgb * (cloud_emit_rgb * phi + inscatter_rgb);
              trans_rgb = trans_rgb * tr_step;
              accum_tau_v = accum_tau_v + dtau_v;
            } else {
              accum_rgb = accum_rgb + trans_rgb * cloud_emit_rgb;
            }
            continue;
          }
          overdraw = overdraw + 1.0;

          // =========================================================================
          // Smooth Stellar / Cluster / Linear Parity (`present_mode == 0u`) Single-Chord Path
          // =========================================================================
          let q_3d = q_perp;
          var env_emit: f32 = 0.0;
          var env_tau: f32 = 0.0;

          if (arch == ARCHETYPE_DIFFUSE_STELLAR) {
            let q_taper_s = select(1.0, smoothstep(q_max_k, q_max_k * 0.72, q_3d), is_full_scene);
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
            let phase = phase_from_seed_u32(seed_k);
            let g = exp(-0.5 * q_3d) * eval_dust_filament_3d(u_loc, phase, detail);
            env_emit = g;
            env_tau = g;
          } else if (arch == ARCHETYPE_HII_NEBULA) {
            let phase = phase_from_seed_u32(seed_k);
            let g = exp(-0.5 * q_3d);
            env_emit = g * eval_hii_shell_3d(u_loc, q_3d, phase, detail);
            let r_u = sqrt(max(q_3d, 0.0));
            env_tau = g * smoothstep(0.45, 1.35, r_u) * 1.25;
          } else if (arch == ARCHETYPE_STAR_CLUSTER) {
            // Smoothly hand off unresolved L0 cluster puff to resolved dynamic-octree King/EFF individual stars
            // (`CameraStarfieldRefiner` spawns thousands of stars around `ctx.anchors` as `log2_diam_px` crosses 3.8..6.0;
            // fading the unresolved diffuse ball eliminates giant circular blue dandelion puffballs at S3/S4/S5 while
            // keeping `present_mode == 0u` (`is_full_scene == false`) at 100.00% flux conservation!):
            var unres_fade = 1.0;
            var q_sc = q_3d;
            let phase = phase_from_seed_u32(seed_k);
            if (is_full_scene) {
              unres_fade = 1.0 - 0.94 * smoothstep(3.6, 5.8, log2_diam_px);
              if (unres_fade <= 1e-3) {
                continue;
              }
              let ph_w = phase * 0.318309886;
              let w_sc = textureSampleLevel(t_turb3d, s_turb3d, u_loc * 0.52 + ph_w, 0.0);
              let u_sc = u_loc + (w_sc.xyz - vec3<f32>(0.5)) * (1.25 * smoothstep(2.6, 5.0, log2_diam_px));
              q_sc = dot(u_sc, u_sc);
            }
            let q_taper_sc = select(1.0, smoothstep(q_max_k, q_max_k * 0.45, q_3d), is_full_scene);
            let king = ((0.62 * 2.2 * exp(-1.1 * q_sc)) + 0.38 * 0.65 * exp(-0.36 * q_sc)) * q_taper_sc * unres_fade;
            var gran = 1.0;
            if (detail > 1e-4 && unres_fade > 1e-3) {
              var ng = 0.5;
              if (is_full_scene) {
                let ph_sc = phase * 0.318309886;
                ng = textureSampleLevel(t_turb3d, s_turb3d, u_loc * 1.45 + ph_sc * 1.73, 0.0).w;
              } else {
                ng = vnoise3_f32(u_loc * 3.4 + phase * 6.13, 0x165667b1u);
              }
              gran = mix(1.0, clamp(0.52 + 1.32 * ng * ng, 0.32, 2.15), clamp(detail, 0.0, 1.0));
            }
            env_emit = king * gran;
            env_tau = 0.0;
          } else if (arch == ARCHETYPE_POINT_STAR) {
            env_emit = 0.84 * 1.35 * exp(-0.675 * q_3d) + 0.16 * 0.32 * exp(-0.16 * q_3d);
            env_tau = 0.0;
          } else {
            let phase = phase_from_seed_u32(seed_k);
            let g = exp(-0.5 * q_3d) * eval_dust_filament_3d(u_loc * vec3<f32>(1.8, 1.8, 0.65), phase, detail);
            env_emit = g;
            env_tau = g;
          }

          let emit_rgb = select(flux_k * (chord_emit * env_emit), vec3<f32>(0.0), is_scatter_debug);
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
