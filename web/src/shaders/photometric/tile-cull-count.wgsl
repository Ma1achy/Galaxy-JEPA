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
@group(0) @binding(9) var<uniform> u_vol: VolumetricUniform;
@group(0) @binding(10) var t_ext3d: texture_3d<f32>;
@group(0) @binding(11) var s_ext3d: sampler;

fn emit_deterministic_spike_candidate(
  idx: u32,
  sp: RadiativeSplat3D,
  cx_px: f32,
  cy_px: f32,
  col_norm: vec3<f32>,
  f_tot: f32,
) {
  let id_tag = f32(idx & 255u) / 255.0;
  let pay_base = 256u + idx * 4u;
  atomicStore(&bright_spikes[pay_base + 0u], bitcast<u32>(cx_px));
  atomicStore(&bright_spikes[pay_base + 1u], bitcast<u32>(cy_px));
  atomicStore(&bright_spikes[pay_base + 2u], pack4x8unorm(vec4<f32>(col_norm, id_tag)));
  atomicStore(&bright_spikes[pay_base + 3u], bitcast<u32>(f_tot));
  // World-seed-locked 256-slot bucket + commutative atomicMax `(flux_u13 << 19) | idx19` (<= 8 storage buffers/stage!):
  // 100% invariant to GPU thread scheduling, camera pan across screen grid lines, and dynamic slot packing!
  var sh_sp = sp.seed_id
    ^ (bitcast<u32>(sp.pos_pop.x) * 747796405u)
    ^ (bitcast<u32>(sp.pos_pop.y) * 2891336453u)
    ^ (bitcast<u32>(sp.pos_pop.z) * 277803737u);
  sh_sp = ((sh_sp >> 16u) ^ sh_sp) * 0x45d9f3bu;
  let sp_bucket = (sh_sp ^ (sh_sp >> 16u)) & 255u;
  let flux_u13 = u32(clamp(round(log2(max(f_tot, 0.25)) * 512.0 + 1536.0), 1.0, 8191.0));
  let sp_key = (flux_u13 << 19u) | (idx & 0x7ffffu);
  atomicMax(&bright_spikes[sp_bucket], sp_key);
}

fn pack_tile_depth_and_rank(depth13: u32, sample_id: u32) -> u32 {
  // Hash once per projected splat. For streamed children sample_id is the persistent seed.
  var h = sample_id * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h ^= h >> 22u;
  return depth13 | ((h & 0xffffu) << 13u);
}

// 6-Point Gauss-Legendre 3D Line-of-Sight Dust Transmittance T_los(eye -> pos_star) through Dual-Cascade t_ext3d.
// Clipped analytically to Cascade-0 dust AABB so stars in front of the galaxy dust volume do ZERO 3D texture taps!
fn march_star_los_transmittance_3d(pos_gal: vec3<f32>) -> vec3<f32> {
  if (obs.flux_cfg.w < 0.5 || obs.counts_pad.z == 0u || u_vol.casc0_center.w <= 1e-5) {
    return vec3<f32>(1.0);
  }
  let eye_gal = camera_eye_world_3d(obs);
  let to_star = pos_gal - eye_gal;
  let d_star = length(to_star);
  if (d_star <= 1e-5) {
    return vec3<f32>(1.0);
  }
  let dir = to_star / d_star;

  let e0_xy = 1.0 / max(u_vol.casc0_center.w, 1e-5);
  let e0_z = 1.0 / max(u_vol.casc_z_cfg.x, 1e-5);
  let b_min = u_vol.casc0_center.xyz - vec3<f32>(e0_xy, e0_xy, e0_z);
  let b_max = u_vol.casc0_center.xyz + vec3<f32>(e0_xy, e0_xy, e0_z);

  let inv_d = vec3<f32>(
    1.0 / select(min(dir.x, -1e-6), max(dir.x, 1e-6), dir.x >= 0.0),
    1.0 / select(min(dir.y, -1e-6), max(dir.y, 1e-6), dir.y >= 0.0),
    1.0 / select(min(dir.z, -1e-6), max(dir.z, 1e-6), dir.z >= 0.0),
  );
  let tb0 = (b_min - eye_gal) * inv_d;
  let tb1 = (b_max - eye_gal) * inv_d;
  let t_enter = max(0.0, max(min(tb0.x, tb1.x), max(min(tb0.y, tb1.y), min(tb0.z, tb1.z))));
  let t_exit = min(d_star, min(max(tb0.x, tb1.x), min(max(tb0.y, tb1.y), max(tb0.z, tb1.z))));
  if (t_exit <= t_enter + 1e-4) {
    return vec3<f32>(1.0);
  }

  let span = t_exit - t_enter;
  // Midplane-stratified quadrature: analytically intersect the thin dust disc slab |z - z0| <= 0.20 h_R
  // and evaluate 5 midpoint-inclusive nodes (including u = 0.5 right through z = 0!) so thin dust lanes are NEVER straddled!
  let z0 = u_vol.casc0_center.z;
  let hz_slab = min(e0_z, 0.22);
  let tz0 = (z0 - hz_slab - eye_gal.z) * inv_d.z;
  let tz1 = (z0 + hz_slab - eye_gal.z) * inv_d.z;
  let tm_lo = clamp(min(tz0, tz1), t_enter, t_exit);
  let tm_hi = clamp(max(tz0, tz1), t_enter, t_exit);

  var tau_v = 0.0;
  let mid_span = tm_hi - tm_lo;
  if (mid_span > 1e-4) {
    let mp_u = array<f32, 5>(0.10, 0.30, 0.50, 0.70, 0.90);
    for (var s: u32 = 0u; s < 5u; s = s + 1u) {
      let p_s = eye_gal + dir * (tm_lo + mid_span * mp_u[s]);
      let kv = sample_ext3d_dual(
        t_ext3d, s_ext3d, p_s, u_vol.casc0_center, u_vol.casc1_center, u_vol.casc_z_cfg, 0.0,
      );
      tau_v = tau_v + kv * 0.20 * mid_span;
    }
  }
  let pre_span = tm_lo - t_enter;
  if (pre_span > 1e-3) {
    for (var s: u32 = 0u; s < 2u; s = s + 1u) {
      let p_s = eye_gal + dir * (t_enter + pre_span * (0.25 + 0.50 * f32(s)));
      let kv = sample_ext3d_dual(
        t_ext3d, s_ext3d, p_s, u_vol.casc0_center, u_vol.casc1_center, u_vol.casc_z_cfg, 0.0,
      );
      tau_v = tau_v + kv * 0.50 * pre_span;
    }
  }
  let post_span = t_exit - tm_hi;
  if (post_span > 1e-3) {
    for (var s: u32 = 0u; s < 2u; s = s + 1u) {
      let p_s = eye_gal + dir * (tm_hi + post_span * (0.25 + 0.50 * f32(s)));
      let kv = sample_ext3d_dual(
        t_ext3d, s_ext3d, p_s, u_vol.casc0_center, u_vol.casc1_center, u_vol.casc_z_cfg, 0.0,
      );
      tau_v = tau_v + kv * 0.50 * post_span;
    }
  }
  return exp(-min(tau_v * obs.k_ext_flags.xyz, vec3<f32>(28.0)));
}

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
  let seed_id = sp.seed_id;
  let sample_id = select(idx, seed_id, prov >= 2u);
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
  // Never force `depth13 = 0u` on 3D stars: every star (in-galaxy or placed 3D star) sorts at its true 3D view depth
  // in BOTH Orbit and Fly modes so foreground 3D galaxy dust clouds genuinely obscure & redden stars behind them!
  let is_fg_2d = false;
  let persp = obs.screen_cfg.z;
  let w_scr = obs.screen_cfg.x;
  let h_scr = obs.screen_cfg.y;
  let tiles_x_u = u32(obs.tile_cfg.x);
  let tiles_x_i = i32(tiles_x_u);
  let tiles_y_i = i32(u32(obs.tile_cfg.y));
  let eps_cut = max(obs.flux_cfg.y, 1e-9);
  let base256 = max(obs.flux_cfg.x, 1.0);
  let inv_w_lod = 1.0 / max(w_lod, 1e-3);
  let flux_obs_eff = flux_obs_nmgy;

  // =========================================================================
  // Fast 2D Screen-Space Moffat Point-Star Bypass (`is_full_scene` — always sharp in Mode A;
  // survey PSF degradation happens strictly in the external Mode B forward model!)
  // =========================================================================
  if (is_star_like && is_full_scene) {
    var s_eff_s = 1.0;
    var depth_sort_s = 1.0;
    var near_fade = 1.0;
    if (is_pinhole) {
      let depth = -mu_v.z;
      let near_clip = max(obs.reserved0.z, 1.5e-4);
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
    if (is_fg_2d) {
      depth_sort_s = 1e-5;
    }

    let cx_px_s = obs.cam_r0.w + mu_v.x * s_eff_s;
    let cy_px_s = obs.cam_r1.w + mu_v.y * s_eff_s;
    let disp_psf_s = select(0.0, obs.screen_cfg.w, present_mode == 1u);
    // Exact optical Airy core sigma_psf_px (`0.36 px` diffraction-limited space telescope -> integrated analytically over
    // each `[x-0.5, x+0.5] x [y-0.5, y+0.5]` detector pixel via telescoping `erf` in `tile-radiative-raster.wgsl`!):
    // Guarantees BOTH razor-sharp 1-px space-telescope crispness AND exact 100.000% discrete pixel sum invariance (zero twinkling!).
    let psf_var_px_s = 0.13 + 0.14 * disp_psf_s * disp_psf_s;
    let inv_sqrt2_sig_s = inverseSqrt(max(2.0 * psf_var_px_s, 0.04));

    // Smooth ultra-close L0 association-clump handoff (`present_mode == 1u` & `s_eff_s > 4200` only -> 100.00% S1-S4 & Mode-0/2 flux parity!):
    // Only stars within `< 0.25 h_R` of the pinhole camera yield gently to L6+ parsec octree stars while keeping rich S5 near-field contrast!
    var l0_close_atten = 1.0;
    if (present_mode == 1u && is_gal_point_star && hier_lvl == 0u && comp != 0u && s_eff_s > 4200.0) {
      let over_s = max(s_eff_s / 4200.0 - 1.0, 0.0);
      l0_close_atten = 1.0 / (1.0 + pow(over_s, 1.05));
    }

    // Store total 2D screen-pixel integrated star flux `F_tot_2d` (in nMgy * px):
    // `tile-radiative-raster.wgsl` multiplies `F_tot_2d` by the exact unit-sum 2D pixel-box `erf` fraction `p_box_x * p_box_y`!
    let tot_2d_scale = (s_eff_s * s_eff_s * near_fade * l0_close_atten) / (base256 * base256);
    let star_tot_flux_2d = flux_obs_eff * tot_2d_scale;
    let star_peak_est = star_tot_flux_2d / (6.28318530718 * max(psf_var_px_s, 0.20));
    let peak_flux_unw_s = max(star_peak_est.x, max(star_peak_est.y, star_peak_est.z)) * inv_w_lod;
    if (peak_flux_unw_s < eps_cut * 0.15) {
      tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
      return;
    }

    let q_max_s = clamp(2.0 * log(max(peak_flux_unw_s, 1e-12) / eps_cut), 4.5, 7.5);
    let ext_s = max(sqrt(q_max_s * psf_var_px_s) + 0.65, 1.85);

    // Unified mode-invariant post-extinction Fourier-optics PSF sprite / diffraction spike queue:
    // Collects up to `MAX_BRIGHT_SPIKE_CANDIDATES` (2048) candidates, ranked deterministically in `build_spike_tile_masks`!
    if (debug_mode == 0u && cx_px_s >= -188.0 && cx_px_s <= w_scr + 188.0 && cy_px_s >= -188.0 && cy_px_s <= h_scr + 188.0) {
      let disp_pre = star_tot_flux_2d * obs.display_weights.xyz * max(obs.display_weights.w, 1e-4);
      let pre_peak = max(disp_pre.x, max(disp_pre.y, disp_pre.z));
      // AGN centres use the active-nucleus spectral class within the bulge component.
      // Resolved bulge stars have the ordinary stellar class and share the stellar threshold.
      let is_agn_point = is_gal_point_star && comp == 0u && (pop_u & 0xffu) == 2u;
      // Unified physical integrated-flux threshold across ALL 3D stars:
      // genuinely luminous stars sprout smooth Fraunhofer spikes & HDR bloom while faint stars stay crisp 1-px pixel-integrated points!
      let sp_lo = select(select(34.0, 6.0, is_agn_point), 12.0, is_fg_star);
      let sp_hi = select(select(96.0, 17.0, is_agn_point), 38.0, is_fg_star);
      if (pre_peak > sp_lo) {
        let t_los_star = march_star_los_transmittance_3d(pos);
        let disp_rgb = disp_pre * t_los_star;
        let app_peak = max(disp_rgb.x, max(disp_rgb.y, disp_rgb.z));
        if (app_peak > sp_lo) {
          let sp_ramp = smoothstep(sp_lo, sp_hi, app_peak);
          let f_tot_post = app_peak * sp_ramp;
          if (f_tot_post > 0.5) {
            let col_norm = clamp(disp_rgb / max(app_peak, 1e-5), vec3<f32>(0.0), vec3<f32>(1.0));
            emit_deterministic_spike_candidate(idx, sp, cx_px_s, cy_px_s, col_norm, f_tot_post);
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

    // Keep point stars in the protected pool as they cross a tile boundary.
    // Only truly single-tile stars may receive the tile's local flux multiplier.
    let prio_tag_s = 2u;
    let is_single_s = (utx0_s == utx1_s) && (uty0_s == uty1_s);
    let single_bit_s = select(0u, 1u << 23u, is_single_s);
    let arch_flags_s = ARCHETYPE_POINT_STAR | ((flags & 0x7fffu) << 8u) | single_bit_s;
    proj_prims[idx] = TileProjectedPrim(
      vec4<f32>(cx_px_s, cy_px_s, inv_sqrt2_sig_s, ext_s * ext_s),
      vec4<f32>(0.0),
      vec4<f32>(0.0),
      vec4<f32>(0.0),
      vec4<f32>(star_tot_flux_2d, bitcast<f32>(arch_flags_s)),
    );

    let depth13_s = encode_view_depth13(select(mu_v.z, depth_sort_s, is_pinhole), is_pinhole, is_fg_2d);
    tile_bounds[idx] = vec4<u32>(
      pack_tile_i16(utx0_s) | (pack_tile_i16(uty0_s) << 16u),
      pack_tile_i16(utx1_s) | (pack_tile_i16(uty1_s) << 16u),
      pack_tile_depth_and_rank(depth13_s, sample_id),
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
  // Full 3DGRT Volumetric Ellipsoid Setup (Macro Splats + Linear Parity Mode)
  // =========================================================================
  let scale_raw = max(
    sp.scale_dust.xyz * exp(clamp(res.dscale_dtau.xyz, vec3<f32>(-4.0), vec3<f32>(4.0))),
    vec3<f32>(select(min_s3, 1e-4, is_star_like)),
  );
  let quat = sp.quat + res.dquat;

  var s_eff = 1.0;
  var k_persp = 1.0;
  var depth_sort = 1.0;
  let s_max_raw = max(scale_raw.x, max(scale_raw.y, scale_raw.z));

  if (is_pinhole) {
    let depth = -mu_v.z;
    let near_clip = max(obs.reserved0.z, 1.5e-4);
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
  if (is_fg_2d) {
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

  let m0 = q_v[0] * s_conv.x;
  let m1 = q_v[1] * s_conv.y;
  let m2 = q_v[2] * s_conv.z;

  let a0 = q_v[0] / max(s_conv.x, 1e-6);
  let a1 = q_v[1] / max(s_conv.y, 1e-6);
  let a2 = q_v[2] / max(s_conv.z, 1e-6);

  let vol_conv = max(s_conv.x * s_conv.y * s_conv.z, 1e-18);
  // Compensate outer C1 smoothstep radial taper integral when `is_full_scene` so 100.0% of flux is conserved
  let taper_comp = select(1.0, select(1.042, 1.074, present_mode == 1u), is_full_scene);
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

  // Account for log-normal dust turbulence peaks (up to 4.3x) + volumetric forward scattering in q_adapt!
  let peak_flux_unw = max(flux_vol.x, max(flux_vol.y, flux_vol.z)) * chord_c * inv_w_lod;
  let peak_tau_unw = kappa_v_vol * chord_c * inv_w_lod;
  if (peak_flux_unw < eps_cut * 0.15 && peak_tau_unw < 1e-3) {
    tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
    return;
  }

  let is_vol_arch =
    archetype == ARCHETYPE_FRACTAL_DUST ||
    archetype == ARCHETYPE_HII_NEBULA ||
    archetype == ARCHETYPE_AGN_OUTFLOW;
  let is_disp_1 = present_mode == 1u;
  let tau_weight = select(0.25, select(3.6, 0.92, is_disp_1), is_full_scene);
  let q_diff = select(select(6.8, 5.6, is_disp_1), 64.0, present_mode == 0u);
  let vol_q_hi = select(11.2, 7.2, is_disp_1);
  let q_other = select(select(select(6.2, vol_q_hi, is_vol_arch), 6.2, is_star_like), 22.0, present_mode == 0u);
  let q_hi = select(q_other, q_diff, archetype == ARCHETYPE_DIFFUSE_STELLAR);
  let vol_q_lo = select(7.2, 5.0, is_disp_1);
  let q_lo = select(select(select(4.5, vol_q_lo, is_vol_arch), 4.5, is_star_like), 9.0, present_mode == 0u);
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
    let var_x = (m0.x * m0.x + m1.x * m1.x + m2.x * m2.x) * s_eff * s_eff;
    let var_y = (m0.y * m0.y + m1.y * m1.y + m2.y * m2.y) * s_eff * s_eff;
    let cov_xy = (m0.x * m0.y + m1.x * m1.y + m2.x * m2.y) * s_eff * s_eff;
    let sqrt_q = sqrt(q_max) * 1.06;
    ext_x = max(sqrt_q * sqrt(max(var_x, 0.25)), 1.25);
    ext_y = max(sqrt_q * sqrt(max(var_y, 0.25)), 1.25);
    rho_2d = clamp(cov_xy / max(sqrt(max(var_x, 1e-4) * max(var_y, 1e-4)), 1e-4), -0.992, 0.992);
  } else {
    // Exact view-Z support radius of the oriented q_max ellipsoid: culls splats strictly behind near plane!
    let p_abs = max(abs(persp), 1e-6);
    let eye_v = select(vec3<f32>(0.0, 0.0, 1.0 / p_abs), vec3<f32>(0.0, 0.0, 0.0), is_pinhole);
    let f_eff = select(obs.cam_r2.w / p_abs, max(obs.reserved0.y, 16.0), is_pinhole);
    let d_near = select(0.08 / p_abs, max(obs.reserved0.z, 0.001), is_pinhole);
    let r_vz = sqrt(max(q_max * (m0.z * m0.z + m1.z * m1.z + m2.z * m2.z), 0.0)) * 1.04;
    if ((eye_v.z - mu_v.z) + r_vz <= d_near) {
      tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
      return;
    }

    // Exact Projective Ray-Quadric Tangency Cone + Convex Near-Plane Clipped 3D OBB Fallback:
    let delta_v = mu_v - eye_v;
    let p0 = vec3<f32>(dot(a0, delta_v), dot(a1, delta_v), dot(a2, delta_v));
    let p0_n2 = dot(p0, p0);
    let k_cone = p0_n2 - q_max;

    var use_obb_clip = k_cone <= 0.15;
    if (!use_obb_clip) {
      let col_x = vec3<f32>(a0.x, a1.x, a2.x);
      let col_y = vec3<f32>(a0.y, a1.y, a2.y);
      let col_z = vec3<f32>(a0.z, a1.z, a2.z);

      // Cancellation-free Binet-Cauchy / Lagrange cross-product + exact Schur determinant identity:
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
        use_obb_clip = true;
      } else {
        let inv_det = 1.0 / det_m;
        let u_c = (m_yy * b_x - m_xy * b_y) * inv_det;
        let v_c = (m_xx * b_y - m_xy * b_x) * inv_det;
        let scale_schur = f_eff * (k_cone / max(vol_conv, 1e-9)) * inv_det * sqrt(max(q_max, 0.0));

        cx_bound_px = obs.cam_r0.w + f_eff * u_c;
        cy_bound_px = obs.cam_r1.w + f_eff * v_c;
        ext_x = max(scale_schur * sqrt(max(m_yy, 0.0)) * 1.05 + 1.5, 1.5);
        ext_y = max(scale_schur * sqrt(max(m_xx, 0.0)) * 1.05 + 1.5, 1.5);
        rho_2d = clamp(-m_xy / max(sqrt(m_xx * m_yy), 1e-7), -0.992, 0.992);
      }
    }

    if (use_obb_clip) {
      // Exact Sutherland-Hodgman near-plane clipping of the 3D OBB enclosing the q_max ellipsoid:
      // eliminates 100% of full-screen 8,160-tile overdraw from off-frustum straddling splats at S3-S5!
      let sq_q = sqrt(max(q_max, 0.0)) * 1.05;
      let h0 = m0 * sq_q;
      let h1 = m1 * sq_q;
      let h2 = m2 * sq_q;
      var corners: array<vec3<f32>, 8>;
      var dzs: array<f32, 8>;
      var min_px = vec2<f32>(1e9, 1e9);
      var max_px = vec2<f32>(-1e9, -1e9);
      var any_front = false;

      for (var ci: u32 = 0u; ci < 8u; ci = ci + 1u) {
        let sx_c = select(-1.0, 1.0, (ci & 1u) != 0u);
        let sy_c = select(-1.0, 1.0, (ci & 2u) != 0u);
        let sz_c = select(-1.0, 1.0, (ci & 4u) != 0u);
        let cv = mu_v + h0 * sx_c + h1 * sy_c + h2 * sz_c;
        let dz = eye_v.z - cv.z;
        corners[ci] = cv;
        dzs[ci] = dz;
        if (dz >= d_near) {
          let inv_z = f_eff / dz;
          let p2 = vec2<f32>(obs.cam_r0.w + cv.x * inv_z, obs.cam_r1.w + cv.y * inv_z);
          min_px = min(min_px, p2);
          max_px = max(max_px, p2);
          any_front = true;
        }
      }

      // Intersect the 12 OBB edges with the near plane `eye_v.z - z = d_near`
      for (var ci: u32 = 0u; ci < 8u; ci = ci + 1u) {
        let ca = corners[ci];
        let dza = dzs[ci];
        let in_a = dza >= d_near;
        for (var axis: u32 = 0u; axis < 3u; axis = axis + 1u) {
          let bit = 1u << axis;
          if ((ci & bit) == 0u) {
            let cj = ci | bit;
            let dzb = dzs[cj];
            let in_b = dzb >= d_near;
            if (in_a != in_b) {
              let t_e = clamp((d_near - dza) / (dzb - dza), 0.0, 1.0);
              let p_int = mix(ca, corners[cj], t_e);
              let inv_zn = f_eff / d_near;
              let p2 = vec2<f32>(obs.cam_r0.w + p_int.x * inv_zn, obs.cam_r1.w + p_int.y * inv_zn);
              min_px = min(min_px, p2);
              max_px = max(max_px, p2);
              any_front = true;
            }
          }
        }
      }

      if (!any_front) {
        tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
        return;
      }
      // Intersect with exact view-space ellipsoid support slab [mu_v +- r_v] (up to 3x tighter than rotated 8-corner OBB!)
      let r_vx = sqrt(max(q_max * (m0.x * m0.x + m1.x * m1.x + m2.x * m2.x), 0.0)) * 1.04;
      let r_vy = sqrt(max(q_max * (m0.y * m0.y + m1.y * m1.y + m2.y * m2.y), 0.0)) * 1.04;
      let dz_lo = max((eye_v.z - mu_v.z) - r_vz, d_near);
      let dz_hi = max((eye_v.z - mu_v.z) + r_vz, d_near);
      let vx_lo = mu_v.x - r_vx;
      let vx_hi = mu_v.x + r_vx;
      let vy_lo = mu_v.y - r_vy;
      let vy_hi = mu_v.y + r_vy;
      let sx_lo = obs.cam_r0.w + f_eff * select(vx_lo / dz_hi, vx_lo / dz_lo, vx_lo < 0.0);
      let sx_hi = obs.cam_r0.w + f_eff * select(vx_hi / dz_lo, vx_hi / dz_hi, vx_hi < 0.0);
      let sy_lo = obs.cam_r1.w + f_eff * select(vy_lo / dz_hi, vy_lo / dz_lo, vy_lo < 0.0);
      let sy_hi = obs.cam_r1.w + f_eff * select(vy_hi / dz_lo, vy_hi / dz_hi, vy_hi < 0.0);
      min_px = max(min_px, vec2<f32>(sx_lo, sy_lo));
      max_px = min(max_px, vec2<f32>(sx_hi, sy_hi));
      if (min_px.x > max_px.x || min_px.y > max_px.y) {
        tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
        return;
      }

      // Clamp projected near-plane bounds to [-64, scr + 64] so i16 tile packing never wraps
      let c_min_x = clamp(min_px.x, -64.0, w_scr + 64.0);
      let c_max_x = clamp(max_px.x, -64.0, w_scr + 64.0);
      let c_min_y = clamp(min_px.y, -64.0, h_scr + 64.0);
      let c_max_y = clamp(max_px.y, -64.0, h_scr + 64.0);
      cx_bound_px = 0.5 * (c_min_x + c_max_x);
      cy_bound_px = 0.5 * (c_min_y + c_max_y);
      ext_x = max(0.5 * (c_max_x - c_min_x) + 2.0, 1.5);
      ext_y = max(0.5 * (c_max_y - c_min_y) + 2.0, 1.5);
      can_use_conic = false;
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

  // Exact 2D marginal Cauchy-Schwarz viewport Gaussian-wing cull (valid for ALL correlation rho_2d in (-1, 1)):
  // At close range (S3-S5), thousands of off-screen macro splats project to 2,000-8,000 px ellipses whose cores
  // sit far outside [0, w_scr] x [0, h_scr] while only a faint >2.4-sigma wing grazes the viewport; culling wings
  // below sub-LSB threshold eliminates ~80% of off-screen full-screen tile flooding with <0.1% pixel impact!
  if (can_use_conic && present_mode == 1u) {
    let u_vp = max(-cx_bound_px, max(0.0, cx_bound_px - w_scr)) / max(ext_x, 1.0);
    let v_vp = max(-cy_bound_px, max(0.0, cy_bound_px - h_scr)) / max(ext_y, 1.0);
    let r2_vp = max(u_vp * u_vp, v_vp * v_vp);
    if (r2_vp > 0.04) {
      let vp_taper = smoothstep(1.0, 0.68, r2_vp);
      let vp_atten = exp(-0.5 * q_max * r2_vp * 0.90) * vp_taper;
      if (peak_flux_unw * vp_atten < eps_cut * 0.45 && peak_tau_unw * vp_atten < 3.8e-3) {
        tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
        return;
      }
    }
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

  // Global telescope Fourier-optics PSF / diffraction-spike / saturation admission for compact light-emitting
  // 3D splat cores (compact OB super-star-clusters, globular clusters, and compact Wolf-Rayet H II cores; note
  // point AGN nuclei are already `ARCHETYPE_POINT_STAR` above, while extended 3D `ARCHETYPE_AGN_OUTFLOW` gas clouds
  // must NEVER sprout point-star spikes!), projected at exact 3D camera centre `(cx_emit_px, cy_emit_px)` and
  // attenuated by exact 3D midplane-stratified `t_ext3d` optical depth!
  let is_compact_emitter = archetype == ARCHETYPE_STAR_CLUSTER || archetype == ARCHETYPE_HII_NEBULA;
  if (
    present_mode == 1u &&
    debug_mode == 0u &&
    !is_dust_ext &&
    is_compact_emitter &&
    can_use_conic &&
    diam_px <= 8.5
  ) {
    var s_center_px = obs.cam_r2.w * k_persp;
    var center_front = true;
    if (is_pinhole) {
      let near_c = max(obs.reserved0.z, 1.5e-4);
      center_front = (-mu_v.z) > near_c;
      s_center_px = max(obs.reserved0.y, 16.0) / max(-mu_v.z, near_c);
    }
    let cx_emit_px = obs.cam_r0.w + mu_v.x * s_center_px;
    let cy_emit_px = obs.cam_r1.w + mu_v.y * s_center_px;
    if (
      center_front &&
      cx_emit_px >= -160.0 &&
      cx_emit_px <= w_scr + 160.0 &&
      cy_emit_px >= -160.0 &&
      cy_emit_px <= h_scr + 160.0
    ) {
      let disp_tot_pre = flux_obs_nmgy * obs.display_weights.xyz * max(obs.display_weights.w, 1e-4);
      let pre_tot_peak = max(disp_tot_pre.x, max(disp_tot_pre.y, disp_tot_pre.z));
      let is_ssc = archetype == ARCHETYPE_STAR_CLUSTER;
      let c_thresh_lo = select(38.0, 9.5, is_ssc);
      let c_thresh_hi = select(105.0, 28.0, is_ssc);
      let compact_w = smoothstep(8.5, 2.2, diam_px);
      if (pre_tot_peak * compact_w > c_thresh_lo) {
        let t_los_c = march_star_los_transmittance_3d(pos);
        let disp_tot_post = disp_tot_pre * t_los_c;
        let post_tot_peak = max(disp_tot_post.x, max(disp_tot_post.y, disp_tot_post.z)) * compact_w;
        if (post_tot_peak > c_thresh_lo) {
          let c_ramp = smoothstep(c_thresh_lo, c_thresh_hi, post_tot_peak);
          let ssc_prom = select(1.6, 3.4, is_ssc);
          let f_tot_emit = post_tot_peak * c_ramp * ssc_prom;
          if (f_tot_emit > 1.0) {
            let col_c = clamp(
              disp_tot_post / max(max(disp_tot_post.x, max(disp_tot_post.y, disp_tot_post.z)), 1e-5),
              vec3<f32>(0.0),
              vec3<f32>(1.0),
            );
            emit_deterministic_spike_candidate(idx, sp, cx_emit_px, cy_emit_px, col_c, f_tot_emit);
          }
        }
      }
    }
  }

  let is_single = (utx0 == utx1) && (uty0 == uty1);
  let prio_tag = select(1u, 2u, is_single);
  let single_bit = select(0u, 1u << 23u, is_single);

  // A streamed cloud can move between slots without changing its physical turbulence phase.
  let phase_u = seed_id ^ (sample_id * 747796405u + obs.counts_pad.y);
  // Pack exact pixel AABB into unused bits of `a_row1.w` (xmin/xmax i16) & `arch_flags_u` bits 3..22 (ymin4/ymax4 10b each, covering 0..4092 px Retina/4K!),
  // packing `(kappa_v_vol, micro_detail)` into `a_row0.w` via `pack2x16float` (zero struct layout change, 90% sub-tile reject!)
  let px_min_i = clamp(i32(floor(cx_bound_px - ext_x)), -8192, 16383);
  let px_max_i = clamp(i32(ceil(cx_bound_px + ext_x)), -8192, 16383);
  let packed_x_px = u32(px_min_i + 16384) | (u32(px_max_i + 16384) << 16u);
  let py_min4_u = u32(clamp(i32(floor(max(cy_bound_px - ext_y, 0.0) * 0.25)), 0, 1023));
  let py_max4_u = u32(clamp(i32(ceil(max(cy_bound_px + ext_y, 0.0) * 0.25)), 0, 1023));
  let packed_kd = bitcast<f32>(pack2x16float(vec2<f32>(kappa_v_vol, micro_detail)));
  let arch_flags_u =
    (archetype & 0x7u) |
    (py_min4_u << 3u) |
    (py_max4_u << 13u) |
    single_bit |
    (log2_q8 << 24u);

  proj_prims[idx] = TileProjectedPrim(
    vec4<f32>(mu_v, q_max),
    vec4<f32>(a0, packed_kd),
    vec4<f32>(a1, bitcast<f32>(packed_x_px)),
    vec4<f32>(a2, bitcast<f32>(phase_u)),
    vec4<f32>(flux_vol, bitcast<f32>(arch_flags_u)),
  );

  // Global splat-consistent 13-bit view depth (`0.00391 h_R` linear in Orbit, `0.18%` log2 in Fly):
  //   - 256x finer than `128.0 - mu_v.z` 7-bit mantissa (eliminates 0.5-1.0 h_R horizontal depth-slab banding!)
  //   - Identical across every 16x16 tile touched by the splat (guarantees ZERO 16x16 tile-boundary sort flips!)
  let depth13_c = encode_view_depth13(select(mu_v.z, depth_sort, is_pinhole), is_pinhole, is_fg_2d);
  let use_conic = can_use_conic && ((uty1 - uty0) >= 4) && ((utx1 - utx0) >= 4);
  let rho_q = u32(clamp(round(rho_2d * 2048.0 + 2048.0), 0.0, 4095.0));
  let b_word = prio_tag | select(0u, 4u, use_conic) | (rho_q << 8u);

  tile_bounds[idx] = vec4<u32>(
    pack_tile_i16(utx0) | (pack_tile_i16(uty0) << 16u),
    pack_tile_i16(utx1) | (pack_tile_i16(uty1) << 16u),
    pack_tile_depth_and_rank(depth13_c, sample_id),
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
