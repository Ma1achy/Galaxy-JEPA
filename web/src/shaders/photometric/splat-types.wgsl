// Canonical vec4-packed photometric 3DGS structs — byte-identical to Python
// galaxy_jepa/splats/structs.py (zero implicit vec3 padding).

// 64 bytes — Core 3D radiative Gaussian primitive
struct RadiativeSplat3D {
  pos_pop: vec4<f32>,     // xyz = 3D galaxy-frame pos; w = bitcast<f32>(cls_8 | comp_4 | prov_2 | flags)
  scale_dust: vec4<f32>,  // xyz = 3D semi-axes; w = w_neb (G_star) or tau_V (G_dust)
  quat: vec4<f32>,        // unit quaternion (x, y, z, w)
  spec_parent: vec4<f32>, // x = log_amp a_k; yz = pack2x16float(u0..u3); w = bitcast<f32>(parent_id)
}

// 64 bytes — Optional learned residual hook (bound to zeros in S0; populated by Mode A/B in S2)
struct SplatResidual {
  dpos_da: vec4<f32>,     // xyz = dpos; w = dlog_amp
  dscale_dtau: vec4<f32>, // xyz = dlog_scale; w = ddust_or_neb
  dquat: vec4<f32>,       // dquat (re-normalised)
  du_flags: vec4<f32>,    // xy = pack2x16float(du0..du3); z = 0; w = confidence
}

// 48 bytes — Projected screen-space 2D Gaussian (zero-sort additive within each depth slab)
struct ProjectedSplat2D {
  centre_extent: vec4<f32>, // xy = centre (px); zw = adaptive sqrt(q_max) half-extents (px)
  inv_cov_norm: vec4<f32>,  // xyz = (inv_xx, inv_xy, inv_yy); w = r^2 / (2*pi*sqrt(det))
  flux_qmax: vec4<f32>,     // xyz = S_exp * L_att (3 active bands); w = q_max
}

// 256 bytes — Camera, PSF, exposure pre-scale, and active 3-band spectral projection matrices
struct ObsUniform {
  // Rows of R_cam = R_pa * rot_fwd (xyz = row, w = screen param)
  cam_r0: vec4<f32>,        // xyz = R[0,*]; w = cx (px)
  cam_r1: vec4<f32>,        // xyz = R[1,*]; w = cy (px)
  cam_r2: vec4<f32>,        // xyz = R[2,*]; w = scale_px
  screen_cfg: vec4<f32>,    // x = width, y = height, z = persp (0=ortho), w = psf_sigma_px
  flux_cfg: vec4<f32>,      // x = exposure_scale S_exp, y = flux_cut_eps, z = min_scale_3d, w = enable_dust
  dust_bounds: vec4<f32>,   // x = bounds_xy, y = bounds_z, z = nx, w = nz
  k_ext_flags: vec4<f32>,   // xyz = k(lambda) for 3 active bands; w = provenance_filter (-1=all)
  // Compact 3-band spectral projection coefficients uploaded on CPU (< 0.1 ms per band switch):
  // For G_star: base RGB mean + 3x4 linearised PCA-to-band weights + nebular band RGB
  star_mean_rgb: vec4<f32>, // xyz = mean stellar RGB in active 3 bands; w = unused
  star_pca_r: vec4<f32>,    // band-0 sensitivity to u0..u3
  star_pca_g: vec4<f32>,    // band-1 sensitivity to u0..u3
  star_pca_b: vec4<f32>,    // band-2 sensitivity to u0..u3
  neb_rgb: vec4<f32>,       // xyz = nebular H-alpha/[O III]/Pa-alpha RGB in active 3 bands
  // For G_dust: 3x4 matrix mapping softmax(u_dust) [PAH, VSG, warmMBB, coldMBB] -> active 3 bands
  dust_mat_r: vec4<f32>,
  dust_mat_g: vec4<f32>,
  dust_mat_b: vec4<f32>,
  counts_pad: vec4<u32>,    // x = num_splats, y = dust_steps_max, z = tonemap_mode, w = spike_mode
}

fn unpack_u_scores(yz: vec2<f32>) -> vec4<f32> {
  let lo = unpack2x16float(bitcast<u32>(yz.x));
  let hi = unpack2x16float(bitcast<u32>(yz.y));
  return vec4<f32>(lo.x, lo.y, hi.x, hi.y);
}

fn softplus_f32(x: f32) -> f32 {
  if (x > 20.0) {
    return x;
  }
  return log(1.0 + exp(x));
}
