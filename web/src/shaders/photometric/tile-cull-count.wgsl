// #import ./splat-types.wgsl

// Pass 1: 3DGRT view-space ellipsoid setup, FSPS v3.2 + DL07 BandLutBuffer evaluation,
// Liouville surface-brightness / inverse-square star flux scaling, frustum + adaptive q_max
// screen tile bounding, and per-tile atomic primitive counting.

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> base_splats: array<RadiativeSplat3D>;
@group(0) @binding(2) var<storage, read> residuals: array<SplatResidual>;
@group(0) @binding(3) var<storage, read> band_lut: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> lod_weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> proj_prims: array<TileProjectedPrim>;
@group(0) @binding(6) var<storage, read_write> tile_bounds: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> tile_counts: array<atomic<u32>>;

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
  return vec3<f32>(0.98, 0.24, 0.88);
}

fn debug_archetype_color(arch: u32, comp: u32) -> vec3<f32> {
  if (arch == ARCHETYPE_FRACTAL_DUST) { return vec3<f32>(0.92, 0.28, 0.16); }
  if (arch == ARCHETYPE_HII_NEBULA) { return vec3<f32>(1.00, 0.22, 0.72); }
  if (arch == ARCHETYPE_STAR_CLUSTER) { return vec3<f32>(0.18, 0.95, 0.56); }
  if (arch == ARCHETYPE_POINT_STAR) { return vec3<f32>(0.88, 0.96, 1.00); }
  if (arch == ARCHETYPE_AGN_OUTFLOW) { return vec3<f32>(0.30, 0.95, 1.00); }
  if (comp == 0u) { return vec3<f32>(1.00, 0.78, 0.24); } // Bulge
  if (comp == 2u) { return vec3<f32>(1.00, 0.48, 0.14); } // Bar
  if (comp == 3u) { return vec3<f32>(0.16, 0.88, 0.92); } // Ring
  if (comp == 5u || comp == 8u || comp == 9u) { return vec3<f32>(0.64, 0.42, 0.96); } // Tidal/Shell/Stream
  return vec3<f32>(0.24, 0.54, 1.00); // Disc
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
  let hier_lvl = (flags >> 4u) & 3u;
  let archetype = (flags >> 6u) & 7u;

  let prov_filter = i32(obs.k_ext_flags.w);
  if (prov_filter >= 0 && i32(prov) != prov_filter) {
    tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
    return;
  }

  let min_s3 = obs.flux_cfg.z;
  let pos = sp.pos_pop.xyz + res.dpos_da.xyz;
  let scale_raw = max(
    sp.scale_dust.xyz * exp(clamp(res.dscale_dtau.xyz, vec3<f32>(-4.0), vec3<f32>(4.0))),
    vec3<f32>(select(min_s3, 1e-4, archetype == ARCHETYPE_POINT_STAR || is_fg_star)),
  );
  let quat = sp.quat + res.dquat;
  let log_amp = sp.spec_parent.x + res.dpos_da.w;
  let u_vec = unpack_u_scores(sp.spec_parent.yz) + unpack_u_scores(res.du_flags.xy);
  let dust_or_neb = max(sp.scale_dust.w + res.dscale_dtau.w, 0.0);

  let present_mode = obs.counts_pad.z;
  let debug_mode = select(0u, obs.counts_pad.w, present_mode == 1u);
  let enable_dust = obs.flux_cfg.w > 0.5 && debug_mode != 3u && debug_mode != 4u;
  let tau_v0 = select(0.0, max(u_vec.z, 0.0) * w_lod, is_dust_ext && enable_dust);
  let micro_detail = max(u_vec.w, 0.0);

  var flux_obs_nmgy = eval_band_lut(log_amp, u_vec, dust_or_neb, is_dust_emit) * w_lod;
  if (debug_mode == 3u) {
    let lum = max(flux_obs_nmgy.x + flux_obs_nmgy.y + flux_obs_nmgy.z, tau_v0 * 1.5) * 0.35;
    flux_obs_nmgy = debug_level_color(hier_lvl) * lum;
  } else if (debug_mode == 4u) {
    let lum = max(flux_obs_nmgy.x + flux_obs_nmgy.y + flux_obs_nmgy.z, max(u_vec.z, 0.0) * 1.8) * 0.35;
    flux_obs_nmgy = debug_archetype_color(archetype, comp) * lum;
  }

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
  var s_eff = 1.0;
  var k_persp = 1.0;
  var depth_sort = 1.0;

  if (is_pinhole) {
    let depth = -mu_v.z;
    let near_clip = max(obs.reserved0.z, 0.015);
    if (depth <= near_clip) {
      tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
      return;
    }
    let focal_px = max(obs.reserved0.y, 16.0);
    s_eff = focal_px / depth;
    depth_sort = depth;
  } else {
    if (persp != 0.0) {
      let denom = 1.0 - mu_v.z * abs(persp);
      if (denom <= 0.12) {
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

  let cx_px = obs.cam_r0.w + mu_v.x * s_eff;
  let cy_px = obs.cam_r1.w + mu_v.y * s_eff;

  // 3D-convolved anti-aliasing kernel variance (Mip-Splatting / 3DGRT exact equivalence)
  let disp_psf = select(0.0, obs.screen_cfg.w, present_mode == 1u);
  let is_star_like = archetype == ARCHETYPE_POINT_STAR || is_fg_star;
  var psf_var_px = disp_psf * disp_psf + 0.09;
  if (is_star_like && present_mode == 1u) {
    psf_var_px = max(0.36, 0.34 * disp_psf * disp_psf + 0.22);
  }
  let var_3d_aa = psf_var_px / max(s_eff * s_eff, 1e-8);
  let s_conv = sqrt(scale_raw * scale_raw + vec3<f32>(var_3d_aa));

  // Columns of R_cam * R_q in view space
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

  // Exact 3DGRT volumetric flux & beam-filling optical depth densities
  let base256 = max(obs.flux_cfg.x, 1.0);
  let vol_conv = max(s_conv.x * s_conv.y * s_conv.z, 1e-18);
  let norm_vol = 1.0 / (6.28318530718 * base256 * base256 * vol_conv);
  let flux_vol = flux_obs_nmgy * norm_vol;

  let vol_raw = scale_raw.x * scale_raw.y * scale_raw.z;
  let s_min_raw = max(min(scale_raw.x, min(scale_raw.y, scale_raw.z)), 1e-5);
  let kappa_v_vol = tau_v0 * (vol_raw / (s_min_raw * vol_conv));

  // Estimate ray chord at primitive centre to compute adaptive Mahalanobis cutoff q_max
  var d_centre = vec3<f32>(0.0, 0.0, -1.0);
  if (is_pinhole) {
    d_centre = vec3<f32>(mu_v.x / max(-mu_v.z, 1e-3), mu_v.y / max(-mu_v.z, 1e-3), -1.0);
  } else if (persp != 0.0) {
    let pk = abs(persp) * k_persp;
    d_centre = vec3<f32>(mu_v.x * pk, mu_v.y * pk, -1.0);
  }
  let dt_c = vec3<f32>(dot(a0, d_centre), dot(a1, d_centre), dot(a2, d_centre));
  let chord_c = sqrt(dot(d_centre, d_centre) / max(dot(dt_c, dt_c), 1e-12));

  let peak_flux = max(flux_vol.x, max(flux_vol.y, flux_vol.z)) * chord_c;
  let peak_tau = kappa_v_vol * chord_c;
  let eps_cut = max(obs.flux_cfg.y, 1e-9);
  // Keep wide 8-sigma (q=64) support in canonical linear parity mode (present_mode == 0);
  // use compact 3.1-sigma / 2.5-sigma support in interactive display mode so 96k-180k splats never overflow tiles.
  let is_gal_point_star = (archetype == ARCHETYPE_POINT_STAR) && (!is_fg_star);
  let q_diff = select(9.6, 64.0, present_mode == 0u);
  let q_other = select(select(14.0, 6.25, is_gal_point_star), 22.0, present_mode == 0u);
  let q_hi = select(q_other, q_diff, archetype == ARCHETYPE_DIFFUSE_STELLAR);
  let q_lo = select(select(8.0, 4.5, is_gal_point_star), 9.0, present_mode == 0u);
  let q_adapt = 2.0 * log(max(max(peak_flux, peak_tau * 0.25), 1e-12) / eps_cut);
  if (peak_flux < eps_cut * 0.15 && peak_tau < 1e-3) {
    tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
    return;
  }
  let q_max = clamp(q_adapt, q_lo, q_hi);

  // Screen-space 2D bounding box enclosing the 3DGRT ellipsoid intersection
  let m0 = q_v[0] * s_conv.x;
  let m1 = q_v[1] * s_conv.y;
  let m2 = q_v[2] * s_conv.z;
  let sig_v = mat3x3<f32>(m0, m1, m2) * transpose(mat3x3<f32>(m0, m1, m2));

  var var_x = sig_v[0][0] * s_eff * s_eff;
  var var_y = sig_v[1][1] * s_eff * s_eff;
  if (is_pinhole || persp != 0.0) {
    let pk = select(abs(persp) * k_persp, 1.0 / max(-mu_v.z, 1e-3), is_pinhole);
    let j02 = s_eff * pk * mu_v.x;
    let j12 = s_eff * pk * mu_v.y;
    var_x = var_x + 2.0 * s_eff * j02 * sig_v[0][2] + j02 * j02 * sig_v[2][2];
    var_y = var_y + 2.0 * s_eff * j12 * sig_v[1][2] + j12 * j12 * sig_v[2][2];
  }

  let margin = select(1.06, 1.18, is_pinhole || persp != 0.0);
  let sqrt_q = sqrt(q_max) * margin;
  let ext_x = max(sqrt_q * sqrt(max(var_x, 0.25)), 1.25);
  let ext_y = max(sqrt_q * sqrt(max(var_y, 0.25)), 1.25);

  let w_scr = obs.screen_cfg.x;
  let h_scr = obs.screen_cfg.y;
  if (cx_px + ext_x < 0.0 || cx_px - ext_x >= w_scr || cy_px + ext_y < 0.0 || cy_px - ext_y >= h_scr) {
    tile_bounds[idx] = vec4<u32>(0u, 0u, 0u, 0u);
    return;
  }

  let tiles_x = u32(obs.tile_cfg.x);
  let tiles_y = u32(obs.tile_cfg.y);
  let tx0 = u32(clamp(i32(floor((cx_px - ext_x) / f32(TILE_SIZE_PX))), 0, i32(tiles_x) - 1));
  let tx1 = u32(clamp(i32(floor((cx_px + ext_x) / f32(TILE_SIZE_PX))), 0, i32(tiles_x) - 1));
  let ty0 = u32(clamp(i32(floor((cy_px - ext_y) / f32(TILE_SIZE_PX))), 0, i32(tiles_y) - 1));
  let ty1 = u32(clamp(i32(floor((cy_px + ext_y) / f32(TILE_SIZE_PX))), 0, i32(tiles_y) - 1));

  let phase_u = bitcast<u32>(sp.spec_parent.w) ^ (idx * 747796405u + obs.counts_pad.y);
  let arch_flags_u = (archetype & 0xffu) | ((flags & 0xffffu) << 8u);

  proj_prims[idx] = TileProjectedPrim(
    vec4<f32>(mu_v, q_max),
    vec4<f32>(a0, kappa_v_vol),
    vec4<f32>(a1, micro_detail),
    vec4<f32>(a2, bitcast<f32>(phase_u)),
    vec4<f32>(flux_vol, bitcast<f32>(arch_flags_u)),
  );

  let depth_bits = bitcast<u32>(max(depth_sort, 0.0));
  // Pack priority class: 1u = macro galaxy splat (never dropped before point stars!), 2u = resolved galaxy point star
  let prio_tag = select(1u, 2u, is_gal_point_star && (present_mode == 1u));
  let count_inc = select(1u, 65536u, prio_tag == 2u);
  tile_bounds[idx] = vec4<u32>(
    (tx0 & 0xffffu) | ((ty0 & 0xffffu) << 16u),
    (tx1 & 0xffffu) | ((ty1 & 0xffffu) << 16u),
    depth_bits,
    prio_tag,
  );

  for (var ty: u32 = ty0; ty <= ty1; ty = ty + 1u) {
    let row_off = ty * tiles_x;
    for (var tx: u32 = tx0; tx <= tx1; tx = tx + 1u) {
      atomicAdd(&tile_counts[row_off + tx], count_inc);
    }
  }
}
