// #import ./splat-types.wgsl

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> base_splats: array<RadiativeSplat3D>;
@group(0) @binding(2) var<storage, read> residuals: array<SplatResidual>;
@group(0) @binding(3) var<storage, read_write> projected: array<ProjectedSplat2D>;
@group(0) @binding(4) var dust_tex: texture_3d<f32>;
@group(0) @binding(5) var dust_sampler: sampler;

fn quat_to_mat3(q_in: vec4<f32>) -> mat3x3<f32> {
  let q = normalize(q_in);
  let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  let xx = x * x; let yy = y * y; let zz = z * z;
  let xy = x * y; let xz = x * z; let yz = y * z;
  let wx = w * x; let wy = w * y; let wz = w * z;
  // WGSL mat3x3 columns
  return mat3x3<f32>(
    vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
    vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
    vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
  );
}

// Sample the 128 x 128 x 8 rgba16float 4-Z-packed dust volume with exact trilinear Z interpolation
fn sample_dust_3d(pos: vec3<f32>) -> f32 {
  let bxy = obs.dust_bounds.x;
  let bz = obs.dust_bounds.y;
  let nz = obs.dust_bounds.w;
  let u = (pos.x / bxy) * 0.5 + 0.5;
  let v = (pos.y / bxy) * 0.5 + 0.5;
  if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 || abs(pos.z) > bz) {
    return 0.0;
  }
  let zf = ((pos.z / bz) * 0.5 + 0.5) * (nz - 1.0);
  let z0 = clamp(u32(floor(zf)), 0u, u32(nz) - 1u);
  let z1 = min(z0 + 1u, u32(nz) - 1u);
  let tz = fract(zf);

  let nz_packed = nz * 0.25;
  let s0 = textureSampleLevel(dust_tex, dust_sampler, vec3<f32>(u, v, (f32(z0 / 4u) + 0.5) / nz_packed), 0.0);
  let s1 = textureSampleLevel(dust_tex, dust_sampler, vec3<f32>(u, v, (f32(z1 / 4u) + 0.5) / nz_packed), 0.0);
  return mix(s0[z0 % 4u], s1[z1 % 4u], tz);
}

// AABB-clipped adaptive 24-48 step raymarch towards the observer (+z in view frame)
fn raymarch_dust(pos: vec3<f32>) -> f32 {
  let bxy = obs.dust_bounds.x;
  let bz = obs.dust_bounds.y;
  let b_min = vec3<f32>(-bxy, -bxy, -bz);
  let b_max = vec3<f32>(bxy, bxy, bz);
  let ray_dir = normalize(obs.cam_r2.xyz);

  let safe_d = vec3<f32>(
    select(1e-7, ray_dir.x, abs(ray_dir.x) > 1e-7),
    select(1e-7, ray_dir.y, abs(ray_dir.y) > 1e-7),
    select(1e-7, ray_dir.z, abs(ray_dir.z) > 1e-7),
  );
  let inv_d = 1.0 / safe_d;
  let t1 = (b_min - pos) * inv_d;
  let t2 = (b_max - pos) * inv_d;
  let t_near = max(max(min(t1.x, t2.x), min(t1.y, t2.y)), min(t1.z, t2.z));
  let t_far = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));

  let t_start = max(t_near, 0.0);
  let t_end = max(t_far, 0.0);
  let ray_len = max(t_end - t_start, 0.0);
  if (ray_len <= 1e-5) {
    return 0.0;
  }

  let steps = clamp(obs.counts_pad.y, 24u, 48u);
  let dt = ray_len / f32(steps);
  var tau = 0.0;
  for (var s: u32 = 0u; s < steps; s = s + 1u) {
    let t = t_start + (f32(s) + 0.5) * dt;
    tau += sample_dust_3d(pos + ray_dir * t);
  }
  return max(tau * dt, 0.0);
}

fn eval_band_flux(log_amp: f32, u_vec: vec4<f32>, dust_or_neb: f32, is_dust_emit: bool) -> vec3<f32> {
  let amp = softplus_f32(log_amp);
  if (is_dust_emit) {
    // 4-component softmax [PAH, warm VSG, 45K warm MBB, 22K cold MBB] -> active 3 bands
    let m = max(max(u_vec.x, u_vec.y), max(u_vec.z, u_vec.w));
    let ex = exp(u_vec - vec4<f32>(m));
    let w = ex / (ex.x + ex.y + ex.z + ex.w);
    return amp * vec3<f32>(
      dot(w, obs.dust_mat_r),
      dot(w, obs.dust_mat_g),
      dot(w, obs.dust_mat_b),
    );
  }
  // Bounded tanh PCA stellar emission + 1-param nebular blend
  let tu = tanh(u_vec);
  let star_rgb = max(
    obs.star_mean_rgb.xyz + vec3<f32>(
      dot(tu, obs.star_pca_r),
      dot(tu, obs.star_pca_g),
      dot(tu, obs.star_pca_b),
    ),
    vec3<f32>(1e-5),
  );
  let wn = clamp(dust_or_neb, 0.0, 0.65);
  return amp * mix(star_rgb, obs.neb_rgb.xyz, wn);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= obs.counts_pad.x) {
    return;
  }

  let sp = base_splats[idx];
  let res = residuals[idx];

  let pop_u = bitcast<u32>(sp.pos_pop.w);
  let prov = (pop_u >> 12u) & 3u;
  let flags = (pop_u >> 14u) & 0x3FFFFu;
  let is_dust_emit = (flags & 1u) != 0u;

  // Optional provenance filter for 4-panel provenance inspector (-1 = render all)
  if (obs.k_ext_flags.w >= 0.0 && i32(prov) != i32(obs.k_ext_flags.w)) {
    projected[idx] = ProjectedSplat2D(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    return;
  }

  let pos = sp.pos_pop.xyz + res.dpos_da.xyz;
  let min_s = obs.flux_cfg.z;
  let scale = max(sp.scale_dust.xyz * exp(clamp(res.dscale_dtau.xyz, vec3<f32>(-4.0), vec3<f32>(4.0))), vec3<f32>(min_s));
  let quat = sp.quat + res.dquat;
  let log_amp = sp.spec_parent.x + res.dpos_da.w;
  let u_vec = unpack_u_scores(sp.spec_parent.yz) + unpack_u_scores(res.du_flags.xy);
  let dn = max(sp.scale_dust.w + res.dscale_dtau.w, 0.0);

  // 1. Multi-wavelength intrinsic band flux
  var flux = eval_band_flux(log_amp, u_vec, dn, is_dust_emit);

  // 2. 3D Dust extinction (attenuates G_star only; G_dust is optically thin in MIR/FIR)
  if (obs.flux_cfg.w > 0.5 && !is_dust_emit) {
    let tau_v = raymarch_dust(pos);
    flux *= exp(-vec3<f32>(tau_v) * obs.k_ext_flags.xyz);
  }

  // 3. Camera projection (R_cam rows stored in cam_r0..r2)
  let r_cam = transpose(mat3x3<f32>(obs.cam_r0.xyz, obs.cam_r1.xyz, obs.cam_r2.xyz));
  let p_view = r_cam * pos;
  let persp = obs.screen_cfg.z;
  var k_persp = 1.0;
  if (persp != 0.0) {
    k_persp = 1.0 / max(1.0 - p_view.z * abs(persp), 0.25);
  }
  let s_eff = obs.cam_r2.w * k_persp;
  let centre = vec2<f32>(obs.cam_r0.w + p_view.x * s_eff, obs.cam_r1.w + p_view.y * s_eff);

  // 4. 3D -> 2D Covariance projection + Mip/PSF convolution
  let rq = quat_to_mat3(quat);
  let m0 = (r_cam * rq[0]) * scale.x;
  let m1 = (r_cam * rq[1]) * scale.y;
  let m2 = (r_cam * rq[2]) * scale.z;

  // Sigma_view = M * M^T
  let sv00 = m0.x * m0.x + m1.x * m1.x + m2.x * m2.x;
  let sv01 = m0.x * m0.y + m1.x * m1.y + m2.x * m2.y;
  let sv11 = m0.y * m0.y + m1.y * m1.y + m2.y * m2.y;

  var cov00 = sv00 * s_eff * s_eff;
  var cov01 = sv01 * s_eff * s_eff;
  var cov11 = sv11 * s_eff * s_eff;

  if (persp != 0.0) {
    let sv02 = m0.x * m0.z + m1.x * m1.z + m2.x * m2.z;
    let sv12 = m0.y * m0.z + m1.y * m1.z + m2.y * m2.z;
    let sv22 = m0.z * m0.z + m1.z * m1.z + m2.z * m2.z;
    let pk = abs(persp) * k_persp;
    let j02 = s_eff * pk * p_view.x;
    let j12 = s_eff * pk * p_view.y;
    cov00 += 2.0 * s_eff * j02 * sv02 + j02 * j02 * sv22;
    cov01 += s_eff * (j12 * sv02 + j02 * sv12) + j02 * j12 * sv22;
    cov11 += 2.0 * s_eff * j12 * sv12 + j12 * j12 * sv22;
  }

  let psf_var = obs.screen_cfg.w * obs.screen_cfg.w + 0.09;
  let a = cov00 + psf_var;
  let b = cov01;
  let c = cov11 + psf_var;
  let det = max(a * c - b * b, 1e-8);
  let inv_det = 1.0 / det;
  let inv_cov = vec3<f32>(c * inv_det, -b * inv_det, a * inv_det);

  let res_ratio = obs.screen_cfg.x / 256.0;
  let norm_coeff = (res_ratio * res_ratio) / (6.28318530718 * sqrt(det));

  // Flux-adaptive cutoff q_max,k (eliminates 3-sigma core rings!)
  let peak_flux = max(max(flux.x, max(flux.y, flux.z)) * norm_coeff, 1e-12);
  let q_max = clamp(2.0 * log(peak_flux / max(obs.flux_cfg.y, 1e-12)), 9.0, 64.0);
  let sqrt_q = sqrt(q_max);
  let extent = vec2<f32>(max(sqrt_q * sqrt(max(a, 1e-6)), 1.0), max(sqrt_q * sqrt(max(c, 1e-6)), 1.0));

  let s_exp = obs.flux_cfg.x;
  projected[idx] = ProjectedSplat2D(
    vec4<f32>(centre.x, centre.y, extent.x, extent.y),
    vec4<f32>(inv_cov.x, inv_cov.y, inv_cov.z, norm_coeff),
    vec4<f32>(flux.x * s_exp, flux.y * s_exp, flux.z * s_exp, q_max),
  );
}
