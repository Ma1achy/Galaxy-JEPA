// #import ./splat-types.wgsl

// Projects 3D radiative Gaussians into screen-space 2D ellipses, evaluates physical
// FSPS v3.2 / Draine & Li (2007) observed band fluxes from the shared 2D bilinear
// BandLutBuffer, applies L0-L3 hierarchy cross-fade weights, supports both Orbit and
// 6-DOF Pinhole Fly cameras, and partitions line-of-sight profiles across 4 shared depth slabs.

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> base_splats: array<RadiativeSplat3D>;
@group(0) @binding(2) var<storage, read> residuals: array<SplatResidual>;
@group(0) @binding(3) var<storage, read> band_lut: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> lod_weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> projected: array<ProjectedSplat2D>;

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
  if (lvl == 0u) { return vec3<f32>(0.22, 0.56, 1.00); } // L0 Royal Blue
  if (lvl == 1u) { return vec3<f32>(0.16, 0.92, 0.48); } // L1 Emerald Green
  if (lvl == 2u) { return vec3<f32>(1.00, 0.72, 0.14); } // L2 Amber Gold
  return vec3<f32>(0.98, 0.24, 0.88);                    // L3 Vivid Magenta
}

fn debug_component_color(comp: u32, is_fg: bool, is_dust: bool) -> vec3<f32> {
  if (is_fg) { return vec3<f32>(1.0, 1.0, 1.0); }
  if (is_dust || comp == 7u) { return vec3<f32>(0.95, 0.22, 0.20); } // Dust Emit Crimson
  if (comp == 1u) { return vec3<f32>(1.00, 0.78, 0.24); } // Bulge Gold
  if (comp == 2u) { return vec3<f32>(1.00, 0.46, 0.14); } // Bar Coral Orange
  if (comp == 3u) { return vec3<f32>(0.16, 0.90, 0.92); } // Ring Cyan
  if (comp == 4u) { return vec3<f32>(0.24, 0.54, 1.00); } // Disc Sapphire Blue
  if (comp == 5u) { return vec3<f32>(0.56, 0.42, 0.92); } // Halo Violet
  if (comp == 6u) { return vec3<f32>(0.98, 0.25, 0.78); } // SF Clump Magenta
  return vec3<f32>(0.65, 0.70, 0.78);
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

fn upper_tail_gauss(plane_z: f32, mu_z: f32, sigma_z: f32) -> f32 {
  let u = (plane_z - mu_z) / (1.41421356 * max(sigma_z, 1e-4));
  return 0.5 * (1.0 - erf_approx_f32(u));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= obs.counts_pad.x) {
    return;
  }

  let w_lod = lod_weights[idx];
  if (w_lod <= 1e-6) {
    projected[idx] = ProjectedSplat2D(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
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
  let hier_lvl = select(0u, max((flags >> 4u) & 3u, 1u), prov == 2u);

  let prov_filter = i32(obs.k_ext_flags.w);
  if (prov_filter >= 0 && i32(prov) != prov_filter) {
    projected[idx] = ProjectedSplat2D(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    return;
  }

  let min_s3 = obs.flux_cfg.z;
  let pos = sp.pos_pop.xyz + res.dpos_da.xyz;
  let scale = max(sp.scale_dust.xyz * exp(clamp(res.dscale_dtau.xyz, vec3<f32>(-4.0), vec3<f32>(4.0))), vec3<f32>(min_s3));
  let quat = sp.quat + res.dquat;
  let log_amp = sp.spec_parent.x + res.dpos_da.w;
  let u_vec = unpack_u_scores(sp.spec_parent.yz) + unpack_u_scores(res.du_flags.xy);
  let dust_or_neb = max(sp.scale_dust.w + res.dscale_dtau.w, 0.0);

  let present_mode = obs.counts_pad.z;
  let debug_mode = select(0u, obs.counts_pad.w, present_mode == 1u);

  var flux_obs_nmgy = eval_band_lut(log_amp, u_vec, dust_or_neb, is_dust_emit) * w_lod;
  let lum_scalar = max(flux_obs_nmgy.x + flux_obs_nmgy.y + flux_obs_nmgy.z, 1e-5) * 0.35;
  if (debug_mode == 3u) {
    flux_obs_nmgy = debug_level_color(hier_lvl) * lum_scalar;
  } else if (debug_mode == 4u) {
    let base_lum = select(lum_scalar, max(lum_scalar, 0.45 * w_lod), is_dust_emit);
    flux_obs_nmgy = debug_component_color(comp, is_fg_star, is_dust_emit) * base_lum;
  }

  let pan = vec3<f32>(obs.inv_cam_r0.w, obs.inv_cam_r1.w, obs.inv_cam_r2.w);
  let p_rel = pos - pan;
  let r0 = obs.cam_r0.xyz;
  let r1 = obs.cam_r1.xyz;
  let r2 = obs.cam_r2.xyz;
  let p_view = vec3<f32>(dot(r0, p_rel), dot(r1, p_rel), dot(r2, p_rel));

  let is_pinhole = obs.reserved0.x > 0.5;
  var s_eff = 1.0;
  var k_persp = 1.0;
  let persp = obs.screen_cfg.z;

  if (is_pinhole) {
    let depth = -p_view.z;
    let near_clip = max(obs.reserved0.z, 0.02);
    if (depth <= near_clip) {
      projected[idx] = ProjectedSplat2D(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
      return;
    }
    let focal_px = max(obs.reserved0.y, 16.0);
    s_eff = focal_px / depth;
  } else {
    if (persp != 0.0) {
      k_persp = 1.0 / max(1.0 - p_view.z * abs(persp), 0.25);
    }
    s_eff = obs.cam_r2.w * k_persp;
  }

  let cx = obs.cam_r0.w + p_view.x * s_eff;
  let cy = obs.cam_r1.w + p_view.y * s_eff;

  let r_cam = mat3x3<f32>(
    vec3<f32>(r0.x, r1.x, r2.x),
    vec3<f32>(r0.y, r1.y, r2.y),
    vec3<f32>(r0.z, r1.z, r2.z),
  );
  let r_q = quat_to_mat3(quat);
  let m = r_cam * r_q * mat3x3<f32>(
    vec3<f32>(scale.x, 0.0, 0.0),
    vec3<f32>(0.0, scale.y, 0.0),
    vec3<f32>(0.0, 0.0, scale.z),
  );
  let sig = m * transpose(m);
  let sigma_z = max(sqrt(max(sig[2][2], 1e-8)), 1e-4);

  var cov00 = 0.0;
  var cov01 = 0.0;
  var cov11 = 0.0;
  if (is_pinhole) {
    let inv_depth = 1.0 / max(-p_view.z, 0.02);
    let j02 = s_eff * p_view.x * inv_depth;
    let j12 = s_eff * p_view.y * inv_depth;
    let v00 = s_eff * sig[0][0] + j02 * sig[2][0];
    let v01 = s_eff * sig[0][1] + j02 * sig[2][1];
    let v02 = s_eff * sig[0][2] + j02 * sig[2][2];
    let v10 = s_eff * sig[1][0] + j12 * sig[2][0];
    let v11 = s_eff * sig[1][1] + j12 * sig[2][1];
    let v12 = s_eff * sig[1][2] + j12 * sig[2][2];
    cov00 = v00 * s_eff + v02 * j02;
    cov01 = v01 * s_eff + v02 * j12;
    cov11 = v11 * s_eff + v12 * j12;
  } else if (persp == 0.0) {
    let s2 = s_eff * s_eff;
    cov00 = sig[0][0] * s2;
    cov01 = sig[0][1] * s2;
    cov11 = sig[1][1] * s2;
  } else {
    let pk = abs(persp) * k_persp;
    let j02 = s_eff * pk * p_view.x;
    let j12 = s_eff * pk * p_view.y;
    let v00 = s_eff * sig[0][0] + j02 * sig[2][0];
    let v01 = s_eff * sig[0][1] + j02 * sig[2][1];
    let v02 = s_eff * sig[0][2] + j02 * sig[2][2];
    let v10 = s_eff * sig[1][0] + j12 * sig[2][0];
    let v11 = s_eff * sig[1][1] + j12 * sig[2][1];
    let v12 = s_eff * sig[1][2] + j12 * sig[2][2];
    cov00 = v00 * s_eff + v02 * j02;
    cov01 = v01 * s_eff + v02 * j12;
    cov11 = v11 * s_eff + v12 * j12;
  }

  let disp_psf = select(0.0, obs.screen_cfg.w, present_mode == 1u);
  let psf_var = disp_psf * disp_psf + 0.09;
  let a = cov00 + psf_var;
  let b = cov01;
  let c_val = cov11 + psf_var;

  let det = max(a * c_val - b * b, 1e-8);
  let inv_det = 1.0 / det;
  let inv_xx = c_val * inv_det;
  let inv_xy = -b * inv_det;
  let inv_yy = a * inv_det;

  let res_ratio = min(obs.screen_cfg.x, obs.screen_cfg.y) / 256.0;
  var norm_coeff = (res_ratio * res_ratio) / (6.28318530718 * sqrt(det));

  let peak_f = max(max(flux_obs_nmgy.x, max(flux_obs_nmgy.y, flux_obs_nmgy.z)) * norm_coeff, 1e-12);
  let q_adapt = 2.0 * log(peak_f / max(obs.flux_cfg.y, 1e-12));
  var q_max = clamp(q_adapt, 9.0, 64.0);
  if (debug_mode == 5u) {
    // Splat footprint / overdraw mode: each splat contributes ~1 inside its 2.2-sigma ellipse
    norm_coeff = 1.0;
    flux_obs_nmgy = vec3<f32>(w_lod);
    q_max = 4.84;
  }

  let sq = sqrt(q_max);
  var ext_x = max(sq * sqrt(max(a, 1e-6)), 1.0);
  var ext_y = max(sq * sqrt(max(c_val, 1e-6)), 1.0);
  if (is_pinhole) {
    let max_ext = max(obs.screen_cfg.x, obs.screen_cfg.y) * 0.75;
    ext_x = min(ext_x, max_ext);
    ext_y = min(ext_y, max_ext);
  }

  // Cull splats completely off-screen
  if (cx + ext_x < 0.0 || cx - ext_x > obs.screen_cfg.x || cy + ext_y < 0.0 || cy - ext_y > obs.screen_cfg.y) {
    projected[idx] = ProjectedSplat2D(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    return;
  }

  let s0 = obs.slab_z_bounds.x;
  let dz = obs.slab_z_bounds.z;
  let s1 = s0 - dz;
  let s2 = s0 - 2.0 * dz;
  let s3 = s0 - 3.0 * dz;

  let c1 = upper_tail_gauss(s1, p_view.z, sigma_z);
  let c2 = upper_tail_gauss(s2, p_view.z, sigma_z);
  let c3 = upper_tail_gauss(s3, p_view.z, sigma_z);
  let slab_w = select(
    vec4<f32>(max(c1, 0.0), max(c2 - c1, 0.0), max(c3 - c2, 0.0), max(1.0 - c3, 0.0)),
    vec4<f32>(0.0),
    is_fg_star,
  );

  let s_exp = obs.flux_cfg.x;
  let q_signed = select(q_max, -q_max, is_fg_star);
  projected[idx] = ProjectedSplat2D(
    vec4<f32>(cx, cy, ext_x, ext_y),
    vec4<f32>(inv_xx, inv_xy, inv_yy, norm_coeff),
    vec4<f32>(flux_obs_nmgy * s_exp, q_signed),
    slab_w,
  );
}
