// Canonical vec4-packed photometric 3DGS structs — byte-identical to Python
// galaxy_jepa/splats/structs.py (measured via wgsl_reflect: 64B / 64B / 64B / 256B).

// 64 bytes — Core 3D radiative Gaussian primitive
struct RadiativeSplat3D {
  pos_pop: vec4<f32>,     // xyz = 3D galaxy-frame pos; w = bitcast<f32>(cls_8 | comp_4 | prov_2 | flags_18)
  scale_dust: vec4<f32>,  // xyz = 3D semi-axes; w = f_neb (G_star) or gamma_pdr (G_dust)
  quat: vec4<f32>,        // unit quaternion (x, y, z, w)
  spec_parent: vec4<f32>, // x = log_amp; yz = pack2x16float([log_age, log_Z] or [q_pah, log_Umin]); w = parent_id
}

// 64 bytes — Optional learned residual hook (bound to zeros in S0; populated in S2)
struct SplatResidual {
  dpos_da: vec4<f32>,     // xyz = dpos; w = dlog_amp
  dscale_dtau: vec4<f32>, // xyz = dlog_scale; w = ddust_or_neb
  dquat: vec4<f32>,       // dquat (re-normalised)
  du_flags: vec4<f32>,    // xy = pack2x16float(du0..du3); z = 0; w = confidence
}

// 64 bytes — Projected screen-space 2D Gaussian + shared-view-depth 4-slab weights
struct ProjectedSplat2D {
  centre_extent: vec4<f32>, // xy = centre (px); zw = adaptive sqrt(q_max) half-extents (px)
  inv_cov_norm: vec4<f32>,  // xyz = (inv_xx, inv_xy, inv_yy); w = r^2 / (2*pi*sqrt(det))
  flux_qmax: vec4<f32>,     // xyz = S_exp * F_obs_unatt (nMgy); w = q_max (<0 flags foreground star!)
  slab_weights: vec4<f32>,  // xyzw = w_0..w_3 across shared per-view camera-depth slabs (sum = 1)
}

// 256 bytes (16 x vec4) — Camera, shared slab bounds, dust geometry, and display configuration
struct ObsUniform {
  // Rows of R_cam = R_pa * rot_fwd (xyz = row, w = screen param)
  cam_r0: vec4<f32>,          // xyz = R[0,*]; w = cx (px)
  cam_r1: vec4<f32>,          // xyz = R[1,*]; w = cy (px)
  cam_r2: vec4<f32>,          // xyz = R[2,*]; w = scale_px
  // Rows of R_cam^T mapping view coords back to galaxy coords
  inv_cam_r0: vec4<f32>,      // xyz = R^T[0,*]; w = pan_gal.x
  inv_cam_r1: vec4<f32>,      // xyz = R^T[1,*]; w = pan_gal.y
  inv_cam_r2: vec4<f32>,      // xyz = R^T[2,*]; w = pan_gal.z
  screen_cfg: vec4<f32>,      // x = width, y = height, z = persp (0=ortho), w = display_psf_sigma_px
  flux_cfg: vec4<f32>,        // x = exposure_scale S_exp, y = flux_cut_eps, z = min_scale_3d, w = enable_dust
  dust_bounds: vec4<f32>,     // x = bounds_xy, y = bounds_z, z = nx, w = nz
  k_ext_flags: vec4<f32>,     // xyz = k(lambda) for 3 active bands; w = provenance_filter (-1=all)
  slab_z_bounds: vec4<f32>,   // x = s0 (front z_view), y = s4 (back z_view), z = dz_slab, w = inv_dz_slab
  display_weights: vec4<f32>, // xyz = presentation RGB weights [w_R, w_G, w_B]; w = display_gain
  reserved0: vec4<f32>,       // x = proj_mode (0=orbit, 1=pinhole_fly), y = focal_px, z = near_clip, w = overdraw_scale
  reserved1: vec4<f32>,
  reserved2: vec4<f32>,
  counts_pad: vec4<u32>,      // x = num_splats, y = dust_steps_per_slab, z = present_mode (0=lin, 1=disp), w = debug_mode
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

// Abramowitz & Stegun 7.1.26 odd-symmetric float32 erf approximation (shared with Python structs.py)
fn erf_approx_f32(x: f32) -> f32 {
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  let y = 1.0 - poly * exp(-min(ax * ax, 80.0));
  return select(-y, y, x >= 0.0);
}
