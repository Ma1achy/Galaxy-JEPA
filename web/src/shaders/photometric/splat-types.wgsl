// Canonical vec4-packed photometric 3DGS + 3DGRT structs — byte-identical to Python
// galaxy_jepa/splats/structs.py (measured via wgsl_reflect: 64B / 64B / 64B / 256B).

const ARCHETYPE_DIFFUSE_STELLAR: u32 = 0u;
const ARCHETYPE_FRACTAL_DUST: u32 = 1u;
const ARCHETYPE_HII_NEBULA: u32 = 2u;
const ARCHETYPE_STAR_CLUSTER: u32 = 3u;
const ARCHETYPE_POINT_STAR: u32 = 4u;
const ARCHETYPE_AGN_OUTFLOW: u32 = 5u;

const TILE_SIZE_PX: u32 = 16u;
const MAX_PRIMS_PER_TILE: u32 = 4096u;

// 64 bytes — Core 3D radiative Gaussian / 3DGRT volumetric primitive
struct RadiativeSplat3D {
  pos_pop: vec4<f32>,     // xyz = 3D galaxy-frame pos; w = bitcast<f32>(cls_8 | comp_4 | prov_2 | flags_18)
  scale_dust: vec4<f32>,  // xyz = 3D semi-axes; w = f_neb (G_star) or gamma_pdr (G_dust)
  quat: vec4<f32>,        // unit quaternion (x, y, z, w)
  spec_parent: vec4<f32>, // x = log_amp; yz = pack2x16float([u0, u1, tau_v0, micro_detail]); w = seed_or_parent_id
}

// 64 bytes — Optional learned residual hook (bound to zeros in S0; populated in S2)
struct SplatResidual {
  dpos_da: vec4<f32>,     // xyz = dpos; w = dlog_amp
  dscale_dtau: vec4<f32>, // xyz = dlog_scale; w = ddust_or_neb
  dquat: vec4<f32>,       // dquat (re-normalised)
  du_flags: vec4<f32>,    // xy = pack2x16float(du0..du3); z = 0; w = confidence
}

// 64 bytes — Kept for binary ABI compatibility
struct ProjectedSplat2D {
  centre_extent: vec4<f32>,
  inv_cov_norm: vec4<f32>,
  flux_qmax: vec4<f32>,
  slab_weights: vec4<f32>,
}

// 80 bytes (5 x vec4<f32>) — 3DGRT view-space ellipsoid + physical radiative payload
struct TileProjectedPrim {
  mu_qmax: vec4<f32>,   // xyz = mu_view; w = q_max
  a_row0: vec4<f32>,    // xyz = A_i row 0 (1/sx' * q0_view); w = kappa_v_vol
  a_row1: vec4<f32>,    // xyz = A_i row 1 (1/sy' * q1_view); w = micro_detail
  a_row2: vec4<f32>,    // xyz = A_i row 2 (1/sz' * q2_view); w = bitcast<f32>(phase_seed_u32)
  flux_arch: vec4<f32>, // xyz = F_obs_nmgy / (2*pi*base256^2*sx'*sy'*sz'); w = bitcast<f32>(arch | (flags << 8))
}

// 256 bytes (16 x vec4) — Camera, tile grid, extinction, lensing, sky, and display configuration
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
  flux_cfg: vec4<f32>,        // x = base_scale_256, y = flux_cut_eps, z = min_scale_3d, w = enable_dust
  tile_cfg: vec4<f32>,        // x = tiles_x, y = tiles_y, z = num_tiles, w = max_tile_pairs
  k_ext_flags: vec4<f32>,     // xyz = k(lambda) for 3 active bands; w = provenance_filter (-1=all)
  lens_cfg0: vec4<f32>,       // x = enable_lensing, y = einstein_r_px, z = lens_q, w = lens_core_px
  display_weights: vec4<f32>, // xyz = presentation RGB weights [w_R, w_G, w_B]; w = display_gain
  reserved0: vec4<f32>,       // x = proj_mode (0=orbit, 1=pinhole_fly), y = focal_px, z = near_clip, w = exposure_scale
  lens_cfg1: vec4<f32>,       // x = cos_lens_pa, y = sin_lens_pa, z = shear_g1, w = shear_g2
  sky_cfg: vec4<f32>,         // x = enable_deep_field, y = enable_mw_stars, z = spike_mode, w = spike_strength
  counts_pad: vec4<u32>,      // x = num_splats, y = galaxy_seed, z = present_mode (0=lin, 1=disp), w = debug_mode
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

// Self-attenuation factor phi(tau) = (1 - exp(-tau)) / tau for homogeneous optical depth tau
fn self_atten_phi(tau: vec3<f32>) -> vec3<f32> {
  let small = vec3<f32>(1.0) - 0.5 * tau + (tau * tau) * 0.16666667;
  let safe_t = max(tau, vec3<f32>(1e-4));
  let exact = (vec3<f32>(1.0) - exp(-min(safe_t, vec3<f32>(60.0)))) / safe_t;
  return select(exact, small, tau < vec3<f32>(1e-3));
}

// Deterministic 3D phase vector in [-pi, pi]^3 from integer primitive ID
fn phase_from_seed_u32(seed_u: u32) -> vec3<f32> {
  var h1 = (seed_u ^ 0x9e3779b9u) * 1664525u + 1013904223u;
  h1 = h1 ^ (h1 >> 16u);
  var h2 = (h1 ^ 0x85ebca6bu) * 1664525u + 1013904223u;
  h2 = h2 ^ (h2 >> 16u);
  var h3 = (h2 ^ 0xc2b2ae35u) * 1664525u + 1013904223u;
  h3 = h3 ^ (h3 >> 16u);
  let k = 6.28318530718 / 16777216.0;
  return vec3<f32>(
    f32(h1 >> 8u) * k - 3.14159265,
    f32(h2 >> 8u) * k - 3.14159265,
    f32(h3 >> 8u) * k - 3.14159265,
  );
}

// Aperiodic 32-bit integer lattice hash in [0, 1) (bit-identical to Python renderer.py)
fn hash3_u01(x: u32, y: u32, z: u32, salt: u32) -> f32 {
  var h = x * 374761393u + y * 668265263u + z * 2246822519u + salt * 3266489917u;
  h = (h ^ (h >> 15u)) * 2246822519u;
  h = (h ^ (h >> 13u)) * 3266489917u;
  h = h ^ (h >> 16u);
  return f32(h >> 8u) * (1.0 / 16777216.0);
}

// Aperiodic 3D trilinear smooth value noise in [0, 1) (zero periodic sine/corduroy moiré; shared with Python)
fn vnoise3_f32(p: vec3<f32>, salt: u32) -> f32 {
  let ps = max(p + vec3<f32>(128.0), vec3<f32>(0.0));
  let ip = floor(ps);
  let f = ps - ip;
  let w = f * f * (vec3<f32>(3.0) - 2.0 * f);
  let ix = u32(ip.x);
  let iy = u32(ip.y);
  let iz = u32(ip.z);

  let c000 = hash3_u01(ix,      iy,      iz,      salt);
  let c100 = hash3_u01(ix + 1u, iy,      iz,      salt);
  let c010 = hash3_u01(ix,      iy + 1u, iz,      salt);
  let c110 = hash3_u01(ix + 1u, iy + 1u, iz,      salt);
  let c001 = hash3_u01(ix,      iy,      iz + 1u, salt);
  let c101 = hash3_u01(ix + 1u, iy,      iz + 1u, salt);
  let c011 = hash3_u01(ix,      iy + 1u, iz + 1u, salt);
  let c111 = hash3_u01(ix + 1u, iy + 1u, iz + 1u, salt);

  let cx00 = mix(c000, c100, w.x);
  let cx10 = mix(c010, c110, w.x);
  let cx01 = mix(c001, c101, w.x);
  let cx11 = mix(c011, c111, w.x);
  let cy0 = mix(cx00, cx10, w.y);
  let cy1 = mix(cx01, cx11, w.y);
  return mix(cy0, cy1, w.z);
}

// 3DGRT galaxy-locked aperiodic domain-warped molecular dust turbulence (shared with Python renderer.py)
fn eval_dust_filament_3d(u_loc: vec3<f32>, phase: vec3<f32>, detail: f32) -> f32 {
  if (detail <= 1e-4) {
    return 1.0;
  }
  let q1 = vec3<f32>(u_loc.x * 1.15, u_loc.y * 2.85, u_loc.z * 3.20) + phase * 6.73;
  let n1 = vnoise3_f32(q1, 0x9e3779b9u);
  let q2 = q1 * 2.15 + vec3<f32>(n1 * 1.35, -n1 * 1.15, n1 * 0.95) + vec3<f32>(11.3, -7.7, 5.1);
  let n2 = vnoise3_f32(q2, 0x85ebca6bu);
  let r1 = 1.0 - abs(2.0 * n1 - 1.0);
  let r2 = 1.0 - abs(2.0 * n2 - 1.0);
  let ridge = 0.64 * r1 + 0.36 * r2;
  let fil = clamp(pow(max(ridge, 0.02), 1.65) * 1.95, 0.06, 3.2);
  return mix(1.0, fil, clamp(detail, 0.0, 1.4));
}

// 3DGRT frothy wind-blown hollow Stromgren H II shell & ionization pillars (shared with Python renderer.py)
fn eval_hii_shell_3d(u_loc: vec3<f32>, q_3d: f32, phase: vec3<f32>, detail: f32) -> f32 {
  if (detail <= 1e-4) {
    return 1.0;
  }
  let r_u = sqrt(max(q_3d, 0.0));
  let shell = 0.48 + 1.08 * smoothstep(0.08, 0.90, r_u);
  let p1 = u_loc * 2.15 + phase * 5.87;
  let n1 = vnoise3_f32(p1, 0xc2b2ae35u);
  let n2 = vnoise3_f32(p1 * 2.25 + vec3<f32>(n1 * 1.1, -n1 * 0.9, 3.7), 0x27d4eb2du);
  let b1 = 1.0 - abs(2.0 * n1 - 1.0);
  let b2 = 1.0 - abs(2.0 * n2 - 1.0);
  let froth = clamp((0.64 * b1 + 0.36 * b2) * 1.52, 0.22, 2.45);
  return mix(1.0, shell * froth, clamp(detail, 0.0, 1.35));
}

// Abramowitz & Stegun 7.1.26 odd-symmetric float32 erf approximation (shared with Python structs.py)
fn erf_approx_f32(x: f32) -> f32 {
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  let y = 1.0 - poly * exp(-min(ax * ax, 80.0));
  return select(-y, y, x >= 0.0);
}
