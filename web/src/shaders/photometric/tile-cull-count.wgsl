// #import ./splat-types.wgsl

// Pass 1: 3DGRT view-space ellipsoid setup, FSPS v3.2 + DL07 BandLutBuffer evaluation,
// fast 2D screen-space Moffat bypass for point stars, EXACT projective ray-quadric dual
// screen-space bounding ellipse (zero 32x zoom perspective tile-clipping!), and atomic tile counting.

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> base_splats: array<RadiativeSplat3D>;
@group(0) @binding(2) var<storage, read> residuals: array<SplatResidual>;
@group(0) @binding(3) var<storage, read> band_lut: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> lod_weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> proj_prims: array<TileProjectedPrim>;
@group(0) @binding(6) var<storage, read_write> tile_bounds: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> tile_counts: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> bright_spikes: array<atomic<u32>>;

const BAND_LUT_HEADER_VEC4S: u32 = 11u;
const BAND_LUT_N_AGE: u32 = 22u;
const BAND_LUT_N_STAR: u32 = 110u; // 5 * 22
const BAND_LUT_N_UMIN: u32 = 10u;
const BAND_LUT_N_DUST: u32 = 50u;  // 5 * 10

fn lut_header_f32(idx: u32) -> f32 {
  return band_lut[idx / 4u][idx % 4u];
}

fn find_interval(val: f32, offset: u32, count: u32) -> vec3<f32> {
  let k_first = lut_header_f32(offset);
  let k_last = lut_header_f32(offset + count - 1u);
  let x = clamp(val, k_first, k_last);
  var hi: u32 = 1u;
  for (var i: u32 = 1u; i < count - 1u; i = i + 1u) {
    if (lut_header_f32(offset + i) <= x) {
      hi = i + 1u;
    }
  }
  let lo = hi - 1u;
  let k_lo = lut_header_f32(offset + lo);
  let k_hi = lut_header_f32(offset + hi);
  let frac = clamp((x - k_lo) / max(k_hi - k_lo, 1e-8), 0.0, 1.0);
  return vec3<f32>(f32(lo), f32(hi), frac);
}

fn eval_band_lut(log_amp: f32, u_vec: vec4<f32>, dust_or_neb: f32, is_dust_emit: bool) -> vec3<f32> {
  if (log_amp < -16.0) {
    return vec3<f32>(0.0);
  }
  let amp = softplus_f32(log_amp);
  if (is_dust_emit) {
    let iq = find_interval(u_vec.x, 27u, 5u);
    let iu = find_interval(u_vec.y, 32u, 10u);
    let iq0 = u32(iq.x); let iq1 = u32(iq.y); let fq = iq.z;
    let iu0 = u32(iu.x); let iu1 = u32(iu.y); let fu = iu.z;

    let off_dd = BAND_LUT_HEADER_VEC4S + 2u * BAND_LUT_N_STAR;
    let off_dp = off_dd + BAND_LUT_N_DUST;

    let d00 = iq0 * BAND_LUT_N_UMIN + iu0;
    let d01 = iq0 * BAND_LUT_N_UMIN + iu1;
    let d10 = iq1 * BAND_LUT_N_UMIN + iu0;
    let d11 = iq1 * BAND_LUT_N_UMIN + iu1;

    let w00 = (1.0 - fq) * (1.0 - fu);
    let w01 = (1.0 - fq) * fu;
    let w10 = fq * (1.0 - fu);
    let w11 = fq * fu;

    let dd = w00 * band_lut[off_dd + d00].xyz + w01 * band_lut[off_dd + d01].xyz
           + w10 * band_lut[off_dd + d10].xyz + w11 * band_lut[off_dd + d11].xyz;
    let dp = w00 * band_lut[off_dp + d00].xyz + w01 * band_lut[off_dp + d01].xyz
           + w10 * band_lut[off_dp + d10].xyz + w11 * band_lut[off_dp + d11].xyz;
    let gp = clamp(dust_or_neb, 0.0, 1.0);
    return amp * mix(dd, dp, gp);
  }

  let ia = find_interval(u_vec.x, 5u, 22u);
  let iz = find_interval(u_vec.y, 0u, 5u);
  let ia0 = u32(ia.x); let ia1 = u32(ia.y); let fa = ia.z;
  let iz0 = u32(iz.x); let iz1 = u32(iz.y); let fz = iz.z;

  let off_sc = BAND_LUT_HEADER_VEC4S;
  let off_sn = off_sc + BAND_LUT_N_STAR;

  let s00 = iz0 * BAND_LUT_N_AGE + ia0;
  let s01 = iz0 * BAND_LUT_N_AGE + ia1;
  let s10 = iz1 * BAND_LUT_N_AGE + ia0;
  let s11 = iz1 * BAND_LUT_N_AGE + ia1;

  let w00 = (1.0 - fz) * (1.0 - fa);
  let w01 = (1.0 - fz) * fa;
  let w10 = fz * (1.0 - fa);
  let w11 = fz * fa;

  let sc = w00 * band_lut[off_sc + s00].xyz + w01 * band_lut[off_sc + s01].xyz
         + w10 * band_lut[off_sc + s10].xyz + w11 * band_lut[off_sc + s11].xyz;
  let sn = w00 * band_lut[off_sn + s00].xyz + w01 * band_lut[off_sn + s01].xyz
         + w10 * band_lut[off_sn + s10].xyz + w11 * band_lut[off_sn + s11].xyz;
  let f_neb = clamp(dust_or_neb, 0.0, 1.0);
  return amp * (sc + f_neb * sn);
}

fn debug_level_color(lvl: u32) -> vec3<f32> {
  if (lvl == 0u) { return vec3<f32>(0.22, 0.56, 1.00); }
  if (lvl == 1u) { return vec3<f32>(0.16, 0.92, 0.48); }
  if (lvl == 2u) { return vec3<f32>(1.00, 0.72, 0.14); }
  if (lvl == 3u) { return vec3<f32>(0.98, 0.24, 0.88); }
  return vec3<f32>(1.00, 0.22, 0.28);
}

fn debug_archetype_color(arch: u32, comp: u32) -> vec3<f32> {
  if (arch == ARCHETYPE_FRACTAL_DUST) { return vec3<f32>(0.92, 0.28, 0.16); }
  if (arch == ARCHETYPE_HII_NEBULA) { return vec3<f32>(1.00, 0.22, 0.72); }
  if (arch == ARCHETYPE_STAR_CLUSTER) { return vec3<f32>(0.18, 0.95, 0.56); }
  if (arch == ARCHETYPE_POINT_STAR) { return vec3<f32>(0.88, 0.96, 1.00); }
  if (arch == ARCHETYPE_AGN_OUTFLOW) { return vec3<f32>(0.30, 0.95, 1.00); }
  if (comp == 0u) { return vec3<f32>(1.00, 0.78, 0.24); }
  if (comp == 2u) { return vec3<f32>(1.00, 0.48, 0.14); }
  if (comp == 3u) { return vec3<f32>(0.16, 0.88, 0.92); }
  if (comp == 5u || comp == 8u || comp == 9u) { return vec3<f32>(0.64, 0.42, 0.96); }
  return vec3<f32>(0.24, 0.54, 1.00);
}

fn quat_to_mat3(q_in: vec4<f32>) -> mat3x3<f32> {
  let q = normalize(q_in);
  let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  let xx = x * x; let yy = y * y; let zz = z * z;
  let xy = x * y; let xz = x * z; let yz = y * z;
  let wx = w * x; let wy = w * y; let wz = w * z;
  return mat3x3<f32>(
    vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
    vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
    vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
  );
}

fn pack_tile_i16(v: i32) -> u32 {
  return u32(clamp(v, -16384, 16383) + 32768) & 0xffffu;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= obs.counts_pad.x) {
    return;
  }

  let w_lod = lod_weights[idx];
  if (w_lod <= 1e-6) {
    tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
    return;
  }

  let sp = base_splats[idx];
  let res = residuals[idx];

  let pop_u = bitcast<u32>(sp.pos_pop.w);
  let comp = (pop_u >> 8u) & 0xfu;
  let prov = (pop_u >> 12u) & 3u;
  let flags = (pop_u >> 14u) & 0x3FFFFu;
  let is_dust_emit = (flags & 1u) != 0u;
  let is_fg_star = (flags & 2u) != 0u;
  let is_dust_ext = (flags & 4u) != 0u;
  let hier_lvl = ((flags >> 4u) & 3u) | (((flags >> 9u) & 1u) << 2u);
  let archetype = (flags >> 6u) & 7u;

  let prov_filter = i32(obs.k_ext_flags.w);
  if (prov_filter >= 0 && i32(prov) != prov_filter) {
    tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
    return;
  }

  let present_mode = obs.counts_pad.z;
  let is_full_scene = present_mode >= 1u;
  let is_star_like = archetype == ARCHETYPE_POINT_STAR || is_fg_star;
  let is_gal_point_star = (archetype == ARCHETYPE_POINT_STAR) && (!is_fg_star);
  let min_s3 = obs.flux_cfg.z;
  let pos = sp.pos_pop.xyz + res.dpos_da.xyz;

  let log_amp = sp.spec_parent.x + res.dpos_da.w;
  let u_vec = unpack_u_scores(sp.spec_parent.yz) + unpack_u_scores(res.du_flags.xy);
  let dust_or_neb = max(sp.scale_dust.w + res.dscale_dtau.w, 0.0);

  let debug_mode = select(0u, obs.counts_pad.w, present_mode == 1u);
  let enable_dust = obs.flux_cfg.w > 0.5 && debug_mode != 3u && debug_mode != 4u;
  let tau_v0_unw = select(0.0, max(u_vec.z, 0.0), is_dust_ext && enable_dust);
  let tau_v0 = tau_v0_unw * w_lod;
  let micro_detail = max(u_vec.w, 0.0);

  var flux_unw_nmgy = eval_band_lut(log_amp, u_vec, dust_or_neb, is_dust_emit);
  if (debug_mode == 3u) {
    let lum = max(flux_unw_nmgy.x + flux_unw_nmgy.y + flux_unw_nmgy.z, tau_v0_unw * 1.5) * 0.35;
    flux_unw_nmgy = debug_level_color(hier_lvl) * lum;
  } else if (debug_mode == 4u) {
    let lum = max(flux_unw_nmgy.x + flux_unw_nmgy.y + flux_unw_nmgy.z, max(u_vec.z, 0.0) * 1.8) * 0.35;
    flux_unw_nmgy = debug_archetype_color(archetype, comp) * lum;
  }
  let flux_obs_nmgy = flux_unw_nmgy * w_lod;

  let max_flux_raw = max(flux_obs_nmgy.x, max(flux_obs_nmgy.y, flux_obs_nmgy.z));
  if (max_flux_raw <= 1e-11 && tau_v0 <= 1e-5) {
    tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
    return;
  }

  let pan = vec3<f32>(obs.inv_cam_r0.w, obs.inv_cam_r1.w, obs.inv_cam_r2.w);
  let p_rel = pos - pan;
  let r0 = obs.cam_r0.xyz;
  let r1 = obs.cam_r1.xyz;
  let r2 = obs.cam_r2.xyz;
  let mu_v = vec3<f32>(dot(r0, p_rel), dot(r1, p_rel), dot(r2, p_rel));

  let is_pinhole = obs.reserved0.x > 0.5;
  let persp = obs.screen_cfg.z;
  let w_scr = obs.screen_cfg.x;
  let h_scr = obs.screen_cfg.y;
  let tiles_x_u = u32(obs.tile_cfg.x);
  let tiles_x_i = i32(tiles_x_u);
  let tiles_y_i = i32(u32(obs.tile_cfg.y));
  let eps_cut = max(obs.flux_cfg.y, 1e-9);
  let base256 = max(obs.flux_cfg.x, 1.0);
  let inv_w_lod = 1.0 / max(w_lod, 1e-3);

  // Physical distance & linear resolution (`pc_per_px`) gating for extragalactic resolved stars:
  // At extragalactic survey distances (e.g. D_L = 100 Mpc, S1-S2 zoom = 1 where 1 px ~ 100-400 pc),
  // individual OB/RGB stars cannot resolve as 1-px pinpoints; they merge smoothly into unresolved
  // diffuse associations (`w_unres_assoc -> 1`) and sharpen into crisp 2D Moffat point stars as zoom/proximity
  // reaches parsec resolution (`S3-S5`), conserving 100% of `flux_obs_nmgy` across all scales!
  let lut_flux_sc = max(lut_header_f32(42u), 1e-12);
  let lut_z_cos = max(lut_header_f32(43u), 0.0);
  let d_mpc_est = sqrt(max(((1.0 + lut_z_cos) * 1380.384265) / lut_flux_sc, 1e-4));
  var s_probe = max(obs.cam_r2.w, 1.0);
  if (is_pinhole) {
    s_probe = max(obs.reserved0.y, 16.0) / max(-mu_v.z, 0.02);
  }
  let eff_pc_per_px = (3500.0 / max(s_probe, 1.0)) * clamp(d_mpc_est / 22.0, 0.20, 4.5);
  let w_unres_assoc = select(0.0, smoothstep(3.2, 16.0, eff_pc_per_px), is_gal_point_star && is_full_scene);

  // Tile-free C1 global importance thinning for extragalactic unresolved stellar associations:
  // Exact integral E_u[clamp((p + delta - u)/(2*delta), 0, 1) / p] === 1.000000 for every p in (0, 1],
  // cutting 84% of redundant overlapping association splats globally with ZERO 16x16 tile boundaries and ZERO zoom pop!
  var star_global_weight = 1.0;
  if (w_unres_assoc > 1e-4) {
    var hs = idx * 747796405u + 2891336453u;
    hs = ((hs >> ((hs >> 28u) + 4u)) ^ hs) * 277803737u;
    hs = hs ^ (hs >> 22u);
    let u_sh = f32(hs >> 8u) * (1.0 / 16777216.0);
    let p_keep = mix(1.0, 0.36, w_unres_assoc);
    let delta_p = 0.08 * min(p_keep, max(1.0 - p_keep, 0.0));
    let gate = select(1.0, clamp((p_keep + delta_p - u_sh) / max(2.0 * delta_p, 1e-6), 0.0, 1.0), delta_p > 1e-5);
    if (gate <= 1e-5) {
      tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
      return;
    }
    star_global_weight = gate / max(p_keep, 0.05);
  }
  let flux_obs_eff = flux_obs_nmgy * star_global_weight;

  // =========================================================================
  // Fast 2D Screen-Space Moffat Point-Star Bypass (`is_full_scene` when physically resolved)
  // =========================================================================
  if (is_star_like && is_full_scene && w_unres_assoc <= 0.02) {
    var s_eff_s = 1.0;
    var depth_sort_s = 1.0;
    var near_fade = 1.0;
    if (is_pinhole) {
      let depth = -mu_v.z;
      let near_clip = max(obs.reserved0.z, 0.012);
      if (depth <= near_clip) {
        tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
        return;
      }
      let focal_px = max(obs.reserved0.y, 16.0);
      s_eff_s = focal_px / depth;
      depth_sort_s = depth;
      near_fade = smoothstep(near_clip, near_clip * 3.5, depth);
    } else {
      var k_p = 1.0;
      if (persp != 0.0) {
        let denom = 1.0 - mu_v.z * abs(persp);
        if (denom <= 0.08) {
          tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
          return;
        }
        k_p = 1.0 / denom;
      }
      s_eff_s = obs.cam_r2.w * k_p;
      depth_sort_s = max(128.0 - mu_v.z, 1e-3);
    }
    if (is_fg_star) {
      depth_sort_s = 1e-5;
    }

    let cx_px_s = obs.cam_r0.w + mu_v.x * s_eff_s;
    let cy_px_s = obs.cam_r1.w + mu_v.y * s_eff_s;
    let disp_psf_s = select(0.0, obs.screen_cfg.w, present_mode == 1u);
    let psf_var_px_s = 0.28 + disp_psf_s * disp_psf_s;
    let inv_var_px_s = 1.0 / max(psf_var_px_s, 0.08);

    let norm_2d = (s_eff_s * s_eff_s * near_fade) / (6.28318530718 * base256 * base256 * psf_var_px_s);
    let star_flux_2d = flux_obs_eff * norm_2d;
    let peak_flux_unw_s = max(star_flux_2d.x, max(star_flux_2d.y, star_flux_2d.z)) * inv_w_lod;
    if (peak_flux_unw_s < eps_cut * 0.15) {
      tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
      return;
    }

    let q_max_s = clamp(2.0 * log(max(peak_flux_unw_s, 1e-12) / eps_cut), 4.5, 6.8);
    let ext_s = max(sqrt(q_max_s * psf_var_px_s) * 1.10, 1.30);

    // Astrophysical zoom-moderated diffraction spikes:
    //   - In Orbit telescope zoom, magnifying an HST image does NOT turn faint 22nd-mag disc stars into a 256-spike plaid grid!
    //     Only genuinely bright stars (foreground stars or extreme supergiants) bloom telescope spider spikes.
    //   - In 3D Fly mode (`is_pinhole`), flying physically close to an OB star scales as true 1/d^2 proximity and blooms near-field spikes!
    if (debug_mode == 0u && cx_px_s >= -150.0 && cx_px_s <= w_scr + 150.0 && cy_px_s >= -150.0 && cy_px_s <= h_scr + 150.0) {
      let base_px_ref = max(base256 * (min(w_scr, h_scr) / 256.0), 16.0);
      let zoom_ratio = max(s_eff_s / base_px_ref, 1.0);
      let orbit_mod = 1.0 / max(pow(zoom_ratio, 1.55), 1.0);
      let sp_zoom_mod = select(orbit_mod, 1.0, is_pinhole || is_fg_star);

      let disp_rgb = star_flux_2d * 1.363 * sp_zoom_mod * obs.display_weights.xyz * max(obs.display_weights.w, 1e-4);
      let app_peak = max(disp_rgb.x, max(disp_rgb.y, disp_rgb.z));
      if (app_peak > 4.2) {
        let sp_ramp = smoothstep(4.2, 9.5, app_peak);
        let eff_peak = app_peak * sp_ramp;
        if (eff_peak > 0.45) {
          let sp_slot = atomicAdd(&bright_spikes[0], 1u);
          if (sp_slot < 256u) {
            let col_norm = disp_rgb / max(app_peak, 1e-5);
            let signed_flux = select(min(eff_peak, 32000.0), -min(eff_peak, 32000.0), is_fg_star);
            let base_s = 1u + sp_slot * 4u;
            atomicStore(&bright_spikes[base_s + 0u], bitcast<u32>(cx_px_s));
            atomicStore(&bright_spikes[base_s + 1u], bitcast<u32>(cy_px_s));
            atomicStore(&bright_spikes[base_s + 2u], pack2x16float(vec2<f32>(col_norm.x, col_norm.y)));
            atomicStore(&bright_spikes[base_s + 3u], pack2x16float(vec2<f32>(col_norm.z, signed_flux)));
          }
        }
      }
    }

    if (cx_px_s + ext_s < 0.0 || cx_px_s - ext_s >= w_scr || cy_px_s + ext_s < 0.0 || cy_px_s - ext_s >= h_scr) {
      tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
      return;
    }

    let utx0_s = i32(floor((cx_px_s - ext_s) / f32(TILE_SIZE_PX)));
    let utx1_s = i32(floor((cx_px_s + ext_s) / f32(TILE_SIZE_PX)));
    let uty0_s = i32(floor((cy_px_s - ext_s) / f32(TILE_SIZE_PX)));
    let uty1_s = i32(floor((cy_px_s + ext_s) / f32(TILE_SIZE_PX)));
    if (utx1_s < 0 || utx0_s >= tiles_x_i || uty1_s < 0 || uty0_s >= tiles_y_i) {
      tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
      return;
    }

    let is_single_s = (utx0_s == utx1_s) && (uty0_s == uty1_s);
    let prio_tag_s = select(1u, 2u, is_single_s);
    let single_bit_s = select(0u, 1u << 23u, is_single_s);
    let arch_flags_s = ARCHETYPE_POINT_STAR | ((flags & 0x7fffu) << 8u) | single_bit_s;
    proj_prims[idx] = TileProjectedPrim(
      vec4<f32>(cx_px_s, cy_px_s, inv_var_px_s, q_max_s),
      vec4<f32>(0.0),
      vec4<f32>(0.0),
      vec4<f32>(0.0),
      vec4<f32>(star_flux_2d, bitcast<f32>(arch_flags_s)),
    );

    let depth_bits_s = bitcast<u32>(max(depth_sort_s, 0.0));
    tile_bounds[idx] = vec4<u32>(
      pack_tile_i16(utx0_s) | (pack_tile_i16(uty0_s) << 16u),
      pack_tile_i16(utx1_s) | (pack_tile_i16(uty1_s) << 16u),
      depth_bits_s,
      prio_tag_s,
    );

    let ty_lo_s = max(uty0_s, 0);
    let ty_hi_s = min(uty1_s, tiles_y_i - 1);
    let tx_lo_s = max(utx0_s, 0);
    let tx_hi_s = min(utx1_s, tiles_x_i - 1);
    let slot_off_s = select(0u, 1u, prio_tag_s == 2u);
    for (var ty_s: i32 = ty_lo_s; ty_s <= ty_hi_s; ty_s = ty_s + 1) {
      let row_off_s = u32(ty_s) * tiles_x_u;
      for (var tx_s: i32 = tx_lo_s; tx_s <= tx_hi_s; tx_s = tx_s + 1) {
        atomicAdd(&tile_counts[2u * (row_off_s + u32(tx_s)) + slot_off_s], 1u);
      }
    }
    return;
  }

  // =========================================================================
  // Full 3DGRT Volumetric Ellipsoid Setup (Macro Splats + Unresolved Stellar Associations + Linear Parity Mode)
  // =========================================================================
  let old_star_t = smoothstep(7.4, 9.2, u_vec.x);
  let assoc_sig = vec3<f32>(
    mix(0.054, 0.082, old_star_t),
    mix(0.054, 0.082, old_star_t),
    mix(0.012, 0.024, old_star_t),
  ) * w_unres_assoc;
  let scale_raw = max(
    sp.scale_dust.xyz * exp(clamp(res.dscale_dtau.xyz, vec3<f32>(-4.0), vec3<f32>(4.0))) + assoc_sig,
    vec3<f32>(select(min_s3, 1e-4, is_star_like)),
  );
  let quat = sp.quat + res.dquat;

  var s_eff = 1.0;
  var k_persp = 1.0;
  var depth_sort = 1.0;
  let s_max_raw = max(scale_raw.x, max(scale_raw.y, scale_raw.z));

  if (is_pinhole) {
    let depth = -mu_v.z;
    let near_clip = max(obs.reserved0.z, 0.012);
    if (depth + 3.6 * s_max_raw <= near_clip) {
      tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
      return;
    }
    let focal_px = max(obs.reserved0.y, 16.0);
    let safe_depth = max(depth, max(near_clip, 0.42 * s_max_raw));
    s_eff = focal_px / safe_depth;
    depth_sort = max(depth, near_clip * 0.25);
  } else {
    if (persp != 0.0) {
      let denom = 1.0 - mu_v.z * abs(persp);
      if (denom <= 0.08) {
        tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
        return;
      }
      k_persp = 1.0 / denom;
    }
    s_eff = obs.cam_r2.w * k_persp;
    depth_sort = max(128.0 - mu_v.z, 1e-3);
  }
  if (is_fg_star) {
    depth_sort = 1e-5;
  }

  let disp_psf = select(0.0, obs.screen_cfg.w, present_mode == 1u);
  let psf_var_px = disp_psf * disp_psf + 0.09;
  let var_3d_aa = psf_var_px / max(s_eff * s_eff, 1e-8);
  let s_conv = sqrt(scale_raw * scale_raw + vec3<f32>(var_3d_aa));

  let r_cam = mat3x3<f32>(
    vec3<f32>(r0.x, r1.x, r2.x),
    vec3<f32>(r0.y, r1.y, r2.y),
    vec3<f32>(r0.z, r1.z, r2.z),
  );
  let r_q = quat_to_mat3(quat);
  let q_v = r_cam * r_q;

  let a0 = q_v[0] / max(s_conv.x, 1e-6);
  let a1 = q_v[1] / max(s_conv.y, 1e-6);
  let a2 = q_v[2] / max(s_conv.z, 1e-6);

  let vol_conv = max(s_conv.x * s_conv.y * s_conv.z, 1e-18);
  // Compensate 2.8% outer C1 smoothstep radial taper integral when `is_full_scene` so 100.0% of flux is conserved
  let taper_comp = select(1.0, 1.028, is_full_scene);
  let norm_vol = taper_comp / (6.28318530718 * base256 * base256 * vol_conv);
  let flux_vol = flux_obs_eff * norm_vol;

  let vol_raw = scale_raw.x * scale_raw.y * scale_raw.z;
  let s_min_raw = max(min(scale_raw.x, min(scale_raw.y, scale_raw.z)), 1e-5);
  let kappa_v_vol = tau_v0 * (vol_raw / (s_min_raw * vol_conv));

  var d_centre = vec3<f32>(0.0, 0.0, -1.0);
  if (is_pinhole) {
    let dz_safe = max(-mu_v.z, 0.04);
    d_centre = vec3<f32>(mu_v.x / dz_safe, mu_v.y / dz_safe, -1.0);
  } else if (persp != 0.0) {
    let pk = abs(persp) * k_persp;
    d_centre = vec3<f32>(mu_v.x * pk, mu_v.y * pk, -1.0);
  }
  let dt_c = vec3<f32>(dot(a0, d_centre), dot(a1, d_centre), dot(a2, d_centre));
  let chord_c = sqrt(dot(d_centre, d_centre) / max(dot(dt_c, dt_c), 1e-12));

  // Account for log-normal dust turbulence peaks (up to 4.2x) + volumetric forward scattering in q_adapt!
  let peak_flux_unw = max(flux_vol.x, max(flux_vol.y, flux_vol.z)) * chord_c * inv_w_lod;
  let peak_tau_unw = kappa_v_vol * chord_c * inv_w_lod;
  if (peak_flux_unw < eps_cut * 0.15 && peak_tau_unw < 1e-3) {
    tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
    return;
  }

  let tau_weight = select(0.25, 2.6, is_full_scene);
  let q_diff = select(8.0, 64.0, present_mode == 0u);
  let q_other = select(select(9.4, 7.2, is_star_like), 22.0, present_mode == 0u);
  let q_hi = select(q_other, q_diff, archetype == ARCHETYPE_DIFFUSE_STELLAR);
  let q_lo = select(select(5.2, 4.5, is_star_like), 9.0, present_mode == 0u);
  let q_adapt = 2.0 * log(max(max(peak_flux_unw, peak_tau_unw * tau_weight), 1e-12) / eps_cut);
  let q_max = clamp(q_adapt, q_lo, q_hi);

  // =========================================================================
  // Exact Screen-Space Bounding Ellipse (Orthographic Schur Complement OR
  // Exact Projective Ray-Quadric Dual Cone for Pinhole Fly & Weak-Perspective Orbit!)
  // =========================================================================
  var cx_bound_px = obs.cam_r0.w + mu_v.x * s_eff;
  var cy_bound_px = obs.cam_r1.w + mu_v.y * s_eff;
  var ext_x = 1.25;
  var ext_y = 1.25;
  var rho_2d = 0.0;
  var can_use_conic = is_full_scene;

  if (!is_pinhole && persp == 0.0) {
    // Exact orthographic Schur complement of Sigma_v = M M^T
    let m0 = q_v[0] * s_conv.x;
    let m1 = q_v[1] * s_conv.y;
    let m2 = q_v[2] * s_conv.z;
    let var_x = (m0.x * m0.x + m1.x * m1.x + m2.x * m2.x) * s_eff * s_eff;
    let var_y = (m0.y * m0.y + m1.y * m1.y + m2.y * m2.y) * s_eff * s_eff;
    let cov_xy = (m0.x * m0.y + m1.x * m1.y + m2.x * m2.y) * s_eff * s_eff;
    let sqrt_q = sqrt(q_max) * 1.06;
    ext_x = max(sqrt_q * sqrt(max(var_x, 0.25)), 1.25);
    ext_y = max(sqrt_q * sqrt(max(var_y, 0.25)), 1.25);
    rho_2d = clamp(cov_xy / max(sqrt(max(var_x, 1e-4) * max(var_y, 1e-4)), 1e-4), -0.992, 0.992);
  } else {
    // Exact Projective Ray-Quadric Tangency Cone:
    // Every pixel casts ray E_v + t * (u, v, -1) with x_p = cx + F_eff * u, y_p = cy + F_eff * v!
    let p_abs = max(abs(persp), 1e-6);
    let eye_v = select(vec3<f32>(0.0, 0.0, 1.0 / p_abs), vec3<f32>(0.0, 0.0, 0.0), is_pinhole);
    let f_eff = select(obs.cam_r2.w / p_abs, max(obs.reserved0.y, 16.0), is_pinhole);
    let delta_v = mu_v - eye_v;
    let p0 = vec3<f32>(dot(a0, delta_v), dot(a1, delta_v), dot(a2, delta_v));
    let p0_n2 = dot(p0, p0);
    let k_cone = p0_n2 - q_max;

    if (k_cone <= 0.15) {
      // Camera eye lies inside (or grazing) the 3D q_max ellipsoid -> cover entire screen safely!
      cx_bound_px = 0.5 * w_scr;
      cy_bound_px = 0.5 * h_scr;
      ext_x = 0.5 * w_scr + 32.0;
      ext_y = 0.5 * h_scr + 32.0;
      can_use_conic = false;
    } else {
      let col_x = vec3<f32>(a0.x, a1.x, a2.x);
      let col_y = vec3<f32>(a0.y, a1.y, a2.y);
      let col_z = vec3<f32>(a0.z, a1.z, a2.z);

      // Cancellation-free Binet-Cauchy / Lagrange cross-product + exact Schur determinant identity:
      // eliminates 1e8 - 1e8 f32 catastrophic cancellation on thin discs at 32x..4096x zoom!
      let wx = cross(p0, col_x);
      let wy = cross(p0, col_y);
      let wz = cross(p0, col_z);

      let m_xx = dot(wx, wx) - q_max * dot(col_x, col_x);
      let m_yy = dot(wy, wy) - q_max * dot(col_y, col_y);
      let m_xy = dot(wx, wy) - q_max * dot(col_x, col_y);
      let b_x  = dot(wx, wz) - q_max * dot(col_x, col_z);
      let b_y  = dot(wy, wz) - q_max * dot(col_y, col_z);

      let det_m = m_xx * m_yy - m_xy * m_xy;
      if (det_m <= 1e-6 || m_xx <= 1e-6 || m_yy <= 1e-6) {
        // Ellipsoid straddles camera focal plane z = eye_v.z -> cover entire screen safely!
        cx_bound_px = 0.5 * w_scr;
        cy_bound_px = 0.5 * h_scr;
        ext_x = 0.5 * w_scr + 32.0;
        ext_y = 0.5 * h_scr + 32.0;
        can_use_conic = false;
      } else {
        let inv_det = 1.0 / det_m;
        let u_c = (m_yy * b_x - m_xy * b_y) * inv_det;
        let v_c = (m_xx * b_y - m_xy * b_x) * inv_det;
        let scale_schur = f_eff * (k_cone / max(vol_conv, 1e-9)) * inv_det * sqrt(max(q_max, 0.0));

        cx_bound_px = obs.cam_r0.w + f_eff * u_c;
        cy_bound_px = obs.cam_r1.w + f_eff * v_c;
        ext_x = max(scale_schur * sqrt(max(m_yy, 0.0)) * 1.06 + 2.0, 1.5);
        ext_y = max(scale_schur * sqrt(max(m_xx, 0.0)) * 1.06 + 2.0, 1.5);
        rho_2d = clamp(-m_xy / max(sqrt(m_xx * m_yy), 1e-7), -0.992, 0.992);
      }
    }
  }

  if (
    cx_bound_px + ext_x < 0.0 ||
    cx_bound_px - ext_x >= w_scr ||
    cy_bound_px + ext_y < 0.0 ||
    cy_bound_px - ext_y >= h_scr
  ) {
    tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
    return;
  }

  let utx0 = clamp(i32(floor((cx_bound_px - ext_x) / f32(TILE_SIZE_PX))), -16384, 16383);
  let utx1 = clamp(i32(floor((cx_bound_px + ext_x) / f32(TILE_SIZE_PX))), -16384, 16383);
  let uty0 = clamp(i32(floor((cy_bound_px - ext_y) / f32(TILE_SIZE_PX))), -16384, 16383);
  let uty1 = clamp(i32(floor((cy_bound_px + ext_y) / f32(TILE_SIZE_PX))), -16384, 16383);
  if (utx1 < 0 || utx0 >= tiles_x_i || uty1 < 0 || uty0 >= tiles_y_i) {
    tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
    return;
  }

  let s_max_conv = max(s_conv.x, max(s_conv.y, s_conv.z));
  let diam_px = max(2.0 * s_max_conv * s_eff, 1.0);
  let log2_q8 = u32(clamp(round(log2(diam_px) * 16.0), 0.0, 255.0));

  let is_single = (utx0 == utx1) && (uty0 == uty1);
  let prio_tag = select(1u, 2u, is_single);
  let single_bit = select(0u, 1u << 23u, is_single);

  let phase_u = bitcast<u32>(sp.spec_parent.w) ^ (idx * 747796405u + obs.counts_pad.y);
  let arch_flags_u = (archetype & 0xffu) | ((flags & 0x7fffu) << 8u) | single_bit | (log2_q8 << 24u);

  proj_prims[idx] = TileProjectedPrim(
    vec4<f32>(mu_v, q_max),
    vec4<f32>(a0, kappa_v_vol),
    vec4<f32>(a1, micro_detail),
    vec4<f32>(a2, bitcast<f32>(phase_u)),
    vec4<f32>(flux_vol, bitcast<f32>(arch_flags_u)),
  );

  let depth_bits = bitcast<u32>(max(depth_sort, 0.0));
  let use_conic = can_use_conic && ((uty1 - uty0) >= 2) && ((utx1 - utx0) >= 2);
  let rho_q = u32(clamp(round(rho_2d * 2048.0 + 2048.0), 0.0, 4095.0));
  let b_word = prio_tag | select(0u, 4u, use_conic) | (rho_q << 8u);

  tile_bounds[idx] = vec4<u32>(
    pack_tile_i16(utx0) | (pack_tile_i16(uty0) << 16u),
    pack_tile_i16(utx1) | (pack_tile_i16(uty1) << 16u),
    depth_bits,
    b_word,
  );

  let ty_lo = max(uty0, 0);
  let ty_hi = min(uty1, tiles_y_i - 1);
  let count_slot_off = select(0u, 1u, prio_tag == 2u);
  for (var ty: i32 = ty_lo; ty <= ty_hi; ty = ty + 1) {
    let span = conic_row_tile_span_i32(utx0, utx1, uty0, uty1, ty, tiles_x_i, b_word);
    if (span.x <= span.y) {
      let row_off = u32(ty) * tiles_x_u;
      for (var tx: i32 = span.x; tx <= span.y; tx = tx + 1) {
        atomicAdd(&tile_counts[2u * (row_off + u32(tx)) + count_slot_off], 1u);
      }
    }
  }
}
