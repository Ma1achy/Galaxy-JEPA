// Canonical vec4-packed photometric 3DGS + 3DGRT structs — byte-identical to Python
// galaxy_jepa/splats/structs.py (measured via wgsl_reflect: 64B / 64B / 64B / 256B).

const ARCHETYPE_DIFFUSE_STELLAR: u32 = 0u;
const ARCHETYPE_FRACTAL_DUST: u32 = 1u;
const ARCHETYPE_HII_NEBULA: u32 = 2u;
const ARCHETYPE_STAR_CLUSTER: u32 = 3u;
const ARCHETYPE_POINT_STAR: u32 = 4u;
const ARCHETYPE_AGN_OUTFLOW: u32 = 5u;

const TILE_SIZE_PX: u32 = 16u;
// 4,096 sorted primitives per 16x16 tile packed as 32-bit (depth13 << 19 | idx19) in 16,384 B shared SRAM!
const MAX_PRIMS_PER_TILE: u32 = 4096u;
// Sort stores both the allocated capacity and the retained count in the same tile word.
const TILE_CAPACITY_BITS: u32 = 13u;
const TILE_CAPACITY_MASK: u32 = (1u << TILE_CAPACITY_BITS) - 1u;
const TILE_PRIM_INDEX_BITS: u32 = 19u;
const TILE_PRIM_INDEX_MASK: u32 = (1u << TILE_PRIM_INDEX_BITS) - 1u;

fn pack_tile_entry(depth13: u32, prim_idx: u32) -> u32 {
  // Leave the all-ones word available as bitonic sort padding.
  return (min(depth13, 8190u) << TILE_PRIM_INDEX_BITS) | (prim_idx & TILE_PRIM_INDEX_MASK);
}
const SPIKE_MACRO_TILE_PX: u32 = 64u;

// Dual-Cascade 3D Extinction Volume dimensions (Cascade 0: z in [1..30]; Cascade 1: z in [33..62])
const EXT_VOL_NX: u32 = 96u;
const EXT_VOL_NY: u32 = 96u;
const EXT_VOL_NZ: u32 = 64u;
const MAX_VOL_LIGHTS: u32 = 24u;

// 64 bytes — Core 3D radiative Gaussian / 3DGRT volumetric primitive
struct RadiativeSplat3D {
  pos_pop: vec4<f32>,     // xyz = 3D galaxy-frame pos; w = bitcast<f32>(cls_8 | comp_4 | prov_2 | flags_18)
  scale_dust: vec4<f32>,  // xyz = 3D semi-axes; w = f_neb (G_star) or gamma_pdr (G_dust)
  quat: vec4<f32>,        // unit quaternion (x, y, z, w)
  spec_parent: vec3<f32>, // x = log_amp; yz = pack2x16float([u0, u1, tau_v0, micro_detail])
  seed_id: u32,          // raw integer at byte 60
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
  mu_qmax: vec4<f32>,   // xyz = mu_view (or cx_px, cy_px, inv_var_px for 2D point star); w = q_max
  a_row0: vec4<f32>,    // xyz = A_i row 0 (1/sx' * q0_view); w = kappa_v_vol
  a_row1: vec4<f32>,    // xyz = A_i row 1 (1/sy' * q1_view); w = micro_detail
  a_row2: vec4<f32>,    // xyz = A_i row 2 (1/sz' * q2_view); w = bitcast<f32>(phase_seed_u32)
  flux_arch: vec4<f32>, // xyz = F_obs_nmgy / (2*pi*base256^2*sx'*sy'*sz'); w = bitcast<f32>(arch | (flags << 8) | (log2_q8 << 24))
}

// 32 bytes — Precomputed bright-star diffraction spike descriptor for 64x64 tile-masked Pass 6
struct PreppedSpike {
  pos_rad: vec4<f32>, // x = cx_px, y = cy_px, z = r_dyn, w = y_reach
  col_lum: vec4<f32>, // xyz = dust-attenuated col_s, w = lum_eff (0.0 if inactive)
}

// 64 bytes — Precomputed per-splat 3D incident light & shadow descriptor (Pass 1e -> Pass 5)
struct SplatLightCache {
  l0_dir_tau: vec4<f32>,   // xyz = unit dir to Light 0 (galaxy frame); w = l0_tau_sh (< 0 if inactive)
  l0_irr_ustep: vec4<f32>, // xyz = Light 0 incident irradiance; w = bitcast<f32>(pack2x16float(u_light_step.xy))
  l1_dir_tau: vec4<f32>,   // xyz = unit dir to best local Light 1; w = l1_tau_sh
  l1_irr_ustep: vec4<f32>, // xyz = Light 1 incident irradiance; w = bitcast<f32>(pack2x16float(u_light_step.z, 1.0))
}

// 32 bytes — 3D Luminous Source for Tier-A Dust/PDR In-Scattering & Tier-B 3D Crepuscular God-Rays
struct VolumetricLightSource {
  pos_rad: vec4<f32>,   // xyz = galaxy-frame 3D pos (h_R); w = r_soft^2 (h_R^2)
  flux_cone: vec4<f32>, // xyz = F_obs_nmgy / (4 * pi * base256^2); w = cone_weight (>0: AGN bicone)
}

// 928 bytes (padded to 1024 B on host) — Draine (2003) 3D Volumetric Scattering & God-Ray Configuration
struct VolumetricUniform {
  cfg0: vec4<f32>,          // x = vol_scatter_str, y = god_ray_str, z = multi_scatter_boost, w = dust_param
  albedo_g: vec4<f32>,      // xyz = Draine(2003) 3-band albedo omega(lam_R,G,B); w = mean_hg_g
  hg_g_cnt: vec4<f32>,      // xyz = Draine(2003) 3-band g(lam_R,G,B); w = f32(num_lights)
  casc0_center: vec4<f32>,  // xyz = Cascade-0 centre; w = 1.0 / E0_xy
  casc1_center: vec4<f32>,  // xyz = Cascade-1 centre (camera focus); w = 1.0 / E1_xy
  casc_z_cfg: vec4<f32>,    // x = 1.0 / E0_z, y = 1.0 / E1_z, z = E1_xy, w = voxel_size_c1
  agn_cone: vec4<f32>,      // xyz = AGN bicone axis (galaxy frame); w = cos(cone_half_angle)
  hii_oiii_tint: vec4<f32>, // xyz = inner [O III] 5007A zone multiplier; w = strat_strength
  hii_if_tint: vec4<f32>,   // xyz = outer Ha/[N II]/[S II]/PAH IF multiplier; w = bound_xy
  ambient_cfg: vec4<f32>,   // xyz = halo centre; w = agn_strength
  lights: array<VolumetricLightSource, 24>,
}

// 256 bytes (16 x vec4) — Camera, tile grid, extinction, lensing, sky, and display configuration
struct ObsUniform {
  cam_r0: vec4<f32>,          // xyz = R[0,*]; w = cx (px)
  cam_r1: vec4<f32>,          // xyz = R[1,*]; w = cy (px)
  cam_r2: vec4<f32>,          // xyz = R[2,*]; w = scale_px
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
  counts_pad: vec4<u32>,      // active slots, seed, presentation mode, debug or readback stage
}

fn camera_eye_world_3d(obs: ObsUniform) -> vec3<f32> {
  let ref_orig = vec3<f32>(obs.inv_cam_r0.w, obs.inv_cam_r1.w, obs.inv_cam_r2.w);
  if (obs.reserved0.x > 0.5) {
    return ref_orig;
  }
  let focal_55 = 0.960491 * obs.screen_cfg.y;
  let d_eye = focal_55 / max(obs.cam_r2.w, 1e-3);
  return ref_orig + d_eye * obs.cam_r2.xyz;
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
  let e = exp(x);
  if (x < -8.0) {
    return e * (1.0 + e * (-0.5 + e / 3.0));
  }
  return log(1.0 + e);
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

// Aperiodic 3D trilinear smooth value noise in [0, 1) (zero periodic sine/corduroy moire; shared with Python)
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

// 3DGRT galaxy-locked aperiodic domain-warped molecular dust turbulence (shared with Python renderer.py for present_mode == 0)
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

// Fast 2-tap hardware-trilinear 3D texture log-normal MHD dust turbulence (Federrath+08; E[M] == 1 across zoom)
fn eval_dust_filament_3d_tex(
  t_turb: texture_3d<f32>,
  s_turb: sampler,
  u_loc: vec3<f32>,
  phase: vec3<f32>,
  detail: f32,
  log2_diam_px: f32,
) -> f32 {
  if (detail <= 1e-4) {
    return 1.0;
  }
  let uvw0 = vec3<f32>(u_loc.x * 0.34, u_loc.y * 0.38, u_loc.z * 0.40) + phase * 0.318309886;
  let tap0 = textureSampleLevel(t_turb, s_turb, uvw0, 0.0);
  let f_macro = (tap0.x - 0.5) * 6.25;
  let w_mid = smoothstep(2.4, 5.0, log2_diam_px);
  let w_hi = smoothstep(4.2, 6.8, log2_diam_px);
  let w_ultra = smoothstep(5.0, 7.4, log2_diam_px);

  var f_comb = f_macro;
  var var_sum = 1.0;
  var ridge_mult = 1.0;
  if (w_mid > 1e-3) {
    let f_mid = (tap0.y - 0.5) * 6.25;
    f_comb = f_comb + (0.62 * w_mid) * f_mid;
    var_sum = var_sum + (0.62 * w_mid) * (0.62 * w_mid);
    // Mean-preserving (`E == 1.0`) cellular superbubble-froth void factor at S2.5-S5 (breaks smooth taupe sheets into turbulent webs!)
    let cell_void = clamp(0.24 + 1.52 * smoothstep(0.18, 0.82, tap0.z), 0.14, 1.86);
    ridge_mult = ridge_mult * mix(1.0, cell_void, 0.52 * w_mid * clamp(detail, 0.0, 1.35));
  }
  if (w_hi > 1e-3) {
    let uvw1 = vec3<f32>(
      uvw0.y * 2.63 - uvw0.z * 0.87,
      uvw0.z * 2.57 + uvw0.x * 0.91,
      uvw0.x * 2.71 - uvw0.y * 0.83,
    ) + vec3<f32>(0.37, 0.61, 0.19) + tap0.w * 0.14;
    let tap1 = textureSampleLevel(t_turb, s_turb, uvw1, 0.0);
    let f_hi = ((tap1.x - 0.5) * 0.58 + (tap1.y - 0.5) * 0.42) * 6.25;
    f_comb = f_comb + (0.46 * w_hi) * f_hi;
    var_sum = var_sum + (0.46 * w_hi) * (0.46 * w_hi);
    if (w_ultra > 1e-3) {
      let uvw2 = vec3<f32>(
        uvw1.z * 2.51 + uvw1.x * 0.79,
        uvw1.x * 2.47 - uvw1.y * 0.81,
        uvw1.y * 2.59 + uvw1.z * 0.77,
      ) + vec3<f32>(0.71, 0.23, 0.53) + tap1.w * 0.12;
      let tap2 = textureSampleLevel(t_turb, s_turb, uvw2, 0.0);
      let f_ultra = ((tap2.z - 0.5) * 0.64 + (tap2.x - 0.5) * 0.36) * 6.25;
      f_comb = f_comb + (0.38 * w_ultra) * f_ultra;
      var_sum = var_sum + (0.38 * w_ultra) * (0.38 * w_ultra);
      // Shock-compressed MHD ridge filament crease (`E[r_crease] == 1.0`, sharp dark Bok globules & wisps at S3-S5!):
      let r_u1 = 1.0 - abs(2.0 * tap2.y - 1.0);
      let crease1 = clamp(pow(max(r_u1, 0.02), 1.65) * 1.96, 0.08, 3.10);
      ridge_mult = mix(1.0, crease1, 0.66 * w_ultra * clamp(detail, 0.0, 1.35));

      let w_parsec = smoothstep(5.8, 8.2, log2_diam_px);
      if (w_parsec > 1e-3) {
        let uvw3 = vec3<f32>(
          uvw2.y * 3.13 - uvw2.x * 1.07,
          uvw2.z * 3.07 + uvw2.y * 1.11,
          uvw2.x * 3.19 - uvw2.z * 1.03,
        ) + vec3<f32>(0.29, 0.83, 0.41) + tap2.w * 0.16;
        let tap3 = textureSampleLevel(t_turb, s_turb, uvw3, 0.0);
        let r_p1 = 1.0 - abs(2.0 * tap3.x - 1.0);
        let r_p2 = 1.0 - abs(2.0 * tap3.z - 1.0);
        // Mean-preserving (`E == 1.0`) dual-scale parsec shock filaments without diluting macro variance (`var_sum`)!
        let crease2 = clamp(pow(max(0.62 * r_p1 + 0.38 * r_p2, 0.02), 1.80) * 2.04, 0.08, 3.35);
        ridge_mult = ridge_mult * mix(1.0, crease2, 0.82 * w_parsec * clamp(detail, 0.0, 1.35));
      }
    }
  }

  let f_norm = f_comb * inverseSqrt(var_sum);
  // Exact log-normal mean-preserving (`E[exp(sig*Z - 0.5*sig^2)] === 1.0`) close-range Mach-number contrast boost
  // (Federrath+08 supersonic molecular filaments at S4/S5 close zoom; 0 change at S1-S2 where log2_diam_px < 5.3!)
  let close_mach = 1.0 + 0.58 * smoothstep(5.3, 7.6, log2_diam_px) + 0.24 * smoothstep(7.2, 9.2, log2_diam_px);
  let sig = 0.82 * close_mach * clamp(detail, 0.0, 1.38);
  return clamp(exp(sig * f_norm - 0.5 * sig * sig) * ridge_mult, 0.02, 6.0);
}

// 3DGRT frothy wind-blown hollow Stromgren H II shell & ionization pillars (shared with Python renderer.py for present_mode == 0)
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

// Fast hardware-trilinear Tenorio-Tagle (1979) / PHANGS-JWST Champagne-Blister H II / Carina / Pillars / SNR evaluator:
// Eliminates closed 360-deg pink "Cheerio/donut" rings by domain-warping 3D coordinates and forming one-sided
// compressed ionization-front blister arcs (`90-190 deg`), off-center ionizing cores, asymmetric blowout cavities,
// and filamentary wisps while preserving analytical Gaussian expectation `E_G[emit_mult] ~ 1.00` across S1-S5!
// Returns vec3<f32>(emit_mult, pdr_tau, zone_t):
//   - zone_t < 0: inner high-excitation [O III] 5007A wind-blown blowout / core
//   - zone_t > 0: compressed Ha / [N II] / [S II] blister ionization-front wall & photoevaporative pillar caps!
fn eval_hii_shell_3d_tex(
  t_turb: texture_3d<f32>,
  s_turb: sampler,
  u_loc: vec3<f32>,
  q_3d: f32,
  phase: vec3<f32>,
  detail: f32,
  log2_diam_px: f32,
) -> vec3<f32> {
  if (detail <= 1e-4) {
    return vec3<f32>(1.0, 0.32, 0.0);
  }
  let ph_uv = phase * 0.318309886;
  let res_shell = smoothstep(3.8, 6.0, log2_diam_px);

  // 1. Multi-scale 3D turbulent coordinate domain-warp (destroys circular symmetry before any evaluation!)
  let tap0 = textureSampleLevel(t_turb, s_turb, u_loc * 0.44 + ph_uv, 0.0);
  let tap1 = textureSampleLevel(
    t_turb,
    s_turb,
    u_loc * 1.12 + vec3<f32>(0.37, 0.61, 0.19) - ph_uv * 1.71,
    0.0,
  );
  let warp = vec3<f32>(tap0.x - 0.5, tap0.y - 0.5, tap1.x - 0.5) * 1.45
           + vec3<f32>(tap1.y - 0.5, tap0.w - 0.5, tap1.w - 0.5) * 0.68;
  let u_w = u_loc + warp * (0.44 + 0.38 * res_shell);

  let az_b = phase.x;
  let el_b = phase.y * 0.30;
  let n_blist = vec3<f32>(cos(el_b) * cos(az_b), cos(el_b) * sin(az_b), sin(el_b));

  if (detail > 1.6) {
    // Domain-warped bilateral barrel-broken SNR shock arcs (Cygnus Loop / Veil filaments, zero closed circle!)
    let r_w = max(length(u_w), 1e-3);
    let u_wh = u_w / r_w;
    let barrel_arc = 0.24 + 1.32 * abs(dot(u_wh, vec3<f32>(-n_blist.y, n_blist.x, 0.25)));
    let xi_snr = r_w / max(0.86 + 0.28 * (tap0.w - 0.5), 0.38);
    let limb = barrel_arc * (2.35 * exp(-((xi_snr - 0.94) * (xi_snr - 0.94)) / (2.0 * 0.11 * 0.11)) + 0.14);
    let shock_web = clamp(0.42 + 1.85 * pow(tap0.z, 1.55), 0.16, 2.85);
    let snr_zone = clamp((xi_snr - 0.84) * 3.4, -0.85, 0.85);
    return vec3<f32>(limb * shock_web, 0.08 * shock_web, snr_zone);
  }

  // 2. One-sided compressed blister ionization-front bar/arc (`s_wall > 0`) + open champagne blowout (`s_wall < 0`)
  let s_wall = dot(u_w, n_blist);
  let wall_arc = smoothstep(-0.20, 0.52, s_wall + 0.42 * (tap0.w - 0.5));
  let if_ridge = wall_arc * exp(-((s_wall - 0.50) * (s_wall - 0.50)) / (2.0 * 0.21 * 0.21));

  // Off-center bright ionizing core knot + 2 asymmetric wind-carved blowout sub-cavities (30 Dor / Orion / NGC 604)
  let c_core = 0.18 * n_blist + vec3<f32>(tap0.w - 0.5, tap1.w - 0.5, 0.0) * 0.30;
  let d_core = u_w - c_core;
  let core_knot = exp(-dot(d_core, d_core) / 0.21);

  let n_perp = vec3<f32>(-n_blist.y, n_blist.x, 0.14);
  let c_cav1 = -0.46 * n_blist + n_perp * (0.28 * sin(phase.z));
  let c_cav2 = n_perp * (0.44 * cos(phase.y)) - 0.15 * n_blist;
  let d_cav1 = u_w - c_cav1;
  let d_cav2 = u_w - c_cav2;
  let multi_cav = 0.56 * exp(-dot(d_cav1, d_cav1) / 0.24) + 0.44 * exp(-dot(d_cav2, d_cav2) / 0.19);

  // Swept-back photoevaporative pillar cap pointing from the blister wall toward the ionizing core
  let s_perp = dot(u_w, n_perp);
  let pillar_mask = wall_arc * smoothstep(0.56, 0.84, tap1.z) * exp(-(s_perp * s_perp) / 0.18);
  let pillar_cap = pillar_mask * exp(-((s_wall - 0.26) * (s_wall - 0.26)) / (2.0 * 0.12 * 0.12)) * res_shell;
  let pillar_trunk = pillar_mask * smoothstep(0.24, 0.62, s_wall) * res_shell;

  // 3. Mean-1 log-normal + ridge filamentary wisps across S2-S5 (`E[wisp_mult] == 1.00`)
  let w_fine = smoothstep(4.0, 6.6, log2_diam_px);
  let w_parsec_hii = smoothstep(5.4, 8.0, log2_diam_px);
  let w_interior_hii = smoothstep(6.6, 9.0, log2_diam_px);

  let z_turb = ((tap0.x - 0.5) * 0.65 + (tap1.y - 0.5) * 0.76) * 6.25;
  let sig_h = (0.48 + 0.30 * w_fine) * clamp(detail, 0.0, 1.35);
  var wisp_mult = clamp(exp(sig_h * z_turb - 0.5 * sig_h * sig_h), 0.14, 3.4);
  var trunk_globule = 0.0;

  if (w_fine > 1e-3) {
    let fine_tap = textureSampleLevel(t_turb, s_turb, u_w * 0.92 + ph_uv * 2.13, 0.0);
    let fine_ridge = 1.0 - abs(2.0 * fine_tap.z - 1.0);
    let fine_crease = clamp(pow(max(fine_ridge, 0.04), 1.35) * 1.72, 0.22, 2.75);
    wisp_mult = wisp_mult * mix(1.0, fine_crease, 0.58 * w_fine);
    if (w_parsec_hii > 1e-3) {
      let micro_tap = textureSampleLevel(
        t_turb,
        s_turb,
        u_w * 1.85 + ph_uv * 3.41 + fine_tap.w * 0.14,
        0.0,
      );
      let micro_ridge = 1.0 - abs(2.0 * micro_tap.y - 1.0);
      let micro_crease = clamp(pow(max(micro_ridge, 0.05), 1.45) * 1.82, 0.24, 2.95);
      // Transonic 10^4 K H II gas forms sweeping luminous silk curtains (`0.42` weight), while sharp sub-parsec
      // contrast comes from cold Mach-15 dark Bok globules (`trunk_globule`) & bright photoevaporative rims!
      wisp_mult = wisp_mult * mix(1.0, micro_crease, 0.42 * w_parsec_hii);
      let glob_mask = smoothstep(0.56, 0.84, micro_tap.x) * (0.38 + 0.62 * fine_ridge);
      trunk_globule = glob_mask * w_interior_hii;
    }
  }

  let blister_struct = max(
    0.80 + 1.02 * if_ridge + 0.58 * core_knot + 0.85 * pillar_cap - 0.58 * multi_cav,
    0.12,
  );
  let struct_env = mix(1.0, blister_struct, res_shell) * (1.0 + 0.22 * trunk_globule);
  let emit_mult = mix(1.0, struct_env * wisp_mult, clamp(detail, 0.0, 1.35));
  let pdr_tau =
    (wall_arc * smoothstep(0.32, 0.95, s_wall) * 1.05 + pillar_trunk * 2.25 + trunk_globule * 4.15) *
    min(wisp_mult, 2.2) *
    0.72;
  let zone_raw = clamp(
    0.92 * if_ridge + 0.85 * pillar_cap - 0.76 * (core_knot + 0.45 * multi_cav) + 0.38 * s_wall,
    -0.92,
    0.95,
  );
  return vec3<f32>(emit_mult, pdr_tau, zone_raw * res_shell);
}

// Hardware-trilinear lookup into Dual-Cascade 96x96x64 rgba16float 3D Extinction Volume (zero large-struct copy!)
fn sample_ext3d_dual(
  t_ext: texture_3d<f32>,
  s_ext: sampler,
  p_gal: vec3<f32>,
  casc0_center: vec4<f32>,
  casc1_center: vec4<f32>,
  casc_z_cfg: vec4<f32>,
  cone_blur: f32,
) -> f32 {
  // Additive multi-scale partition of unity: Cascade 0 holds macro dust seamlessly across the entire galaxy
  // (zero Cascade-1 box boundary!), while Cascade 1 additively layers fine camera-local parsec-scale globules & pillars!
  var k_c1 = 0.0;
  let d1 = (p_gal - casc1_center.xyz) * vec3<f32>(casc1_center.w, casc1_center.w, casc_z_cfg.y);
  let m1 = max(abs(d1.x), max(abs(d1.y), abs(d1.z)));
  let w_c1 = 1.0 - smoothstep(0.76, 0.96, m1);
  if (w_c1 > 1e-3) {
    let uv1 = vec3<f32>(
      clamp(d1.x * 0.5 + 0.5, 0.0053, 0.9947),
      clamp(d1.y * 0.5 + 0.5, 0.0053, 0.9947),
      (clamp(d1.z * 0.5 + 0.5, 0.0, 1.0) * 29.0 + 33.5) * (1.0 / 64.0),
    );
    let t1 = textureSampleLevel(t_ext, s_ext, uv1, 0.0);
    k_c1 = mix(t1.x, t1.y, cone_blur) * w_c1;
  }

  var k_c0 = 0.0;
  let d0 = (p_gal - casc0_center.xyz) * vec3<f32>(casc0_center.w, casc0_center.w, casc_z_cfg.x);
  let m0 = max(abs(d0.x), max(abs(d0.y), abs(d0.z)));
  if (m0 < 1.0) {
    let uv0 = vec3<f32>(
      clamp(d0.x * 0.5 + 0.5, 0.0053, 0.9947),
      clamp(d0.y * 0.5 + 0.5, 0.0053, 0.9947),
      (clamp(d0.z * 0.5 + 0.5, 0.0, 1.0) * 29.0 + 1.5) * (1.0 / 64.0),
    );
    let t0 = textureSampleLevel(t_ext, s_ext, uv0, 0.0);
    let w_c0 = 1.0 - smoothstep(0.88, 1.0, m0);
    k_c0 = mix(t0.x, t0.y, cone_blur) * w_c0;
  }
  return k_c0 + k_c1;
}

// Bipolar AGN / Nuclear Starburst ionization cone directional factor (1.0 when cone_w <= 0)
fn eval_agn_bicone_factor(l_dir_from_light: vec3<f32>, agn_cone: vec4<f32>, cone_w: f32) -> f32 {
  if (cone_w <= 1e-3) {
    return 1.0;
  }
  let c_ax = abs(dot(l_dir_from_light, agn_cone.xyz));
  let bicone = 3.15 * smoothstep(agn_cone.w - 0.14, min(agn_cone.w + 0.10, 0.995), c_ax);
  return mix(1.0, 0.18 + bicone, clamp(cone_w, 0.0, 1.0));
}

// Normalized 4*pi-free Dual-Lobe Draine (2003) / Henyey-Greenstein phase multiplier (mean over 4*pi == 1.0)
fn phase_draine_hg(cos_theta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let d_fwd = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-3);
  let p_fwd = (1.0 - g2) / (d_fwd * sqrt(d_fwd));
  let gb = -0.25 * g;
  let gb2 = gb * gb;
  let d_bck = max(1.0 + gb2 - 2.0 * gb * cos_theta, 1e-3);
  let p_bck = (1.0 - gb2) / (d_bck * sqrt(d_bck));
  return 0.86 * p_fwd + 0.14 * p_bck;
}

// Hillaire (2015) closed-form step-integrated 3-octave multi-scattering + Draine (2003) 3-band albedo & g(lambda)
fn eval_volumetric_inscatter_rgb(
  dtau_v: f32,
  tau_shadow_v: f32,
  cos_theta: f32,
  irradiance_rgb: vec3<f32>,
  k_ext: vec3<f32>,
  albedo_rgb: vec3<f32>,
  g_rgb: vec3<f32>,
  ms_boost: f32,
) -> vec3<f32> {
  let tau_step_rgb = min(dtau_v * k_ext, vec3<f32>(30.0));
  let one_minus_trans = vec3<f32>(1.0) - exp(-tau_step_rgb);
  // Bounded dark-edge self-occlusion factor in [0.68, 1.0] (never exceeds 1.0 or violates energy conservation)
  let powder = mix(
    0.68 + 0.32 * (1.0 - exp(-1.8 * dtau_v)),
    1.0,
    clamp(0.5 * (1.0 + cos_theta), 0.0, 1.0),
  );
  let tau_sh_rgb = min(tau_shadow_v * k_ext, vec3<f32>(24.0));
  let ms_occ_gate = vec3<f32>(1.0) - exp(-tau_sh_rgb);
  let b_ms = 0.50 * clamp(ms_boost, 0.2, 1.6);

  var sum_ms = vec3<f32>(0.0);
  var a_n = 1.0;
  var c_n = 1.0;
  var w_oct = albedo_rgb;
  var ph0 = vec3<f32>(1.0);
  for (var n: u32 = 0u; n < 3u; n = n + 1u) {
    let atten = exp(-min(tau_shadow_v * a_n * k_ext, vec3<f32>(24.0)));
    let ph = vec3<f32>(
      phase_draine_hg(cos_theta, g_rgb.x * c_n),
      phase_draine_hg(cos_theta, g_rgb.y * c_n),
      phase_draine_hg(cos_theta, g_rgb.z * c_n),
    );
    if (n == 0u) {
      ph0 = ph;
      sum_ms = sum_ms + w_oct * atten * ph;
    } else {
      sum_ms = sum_ms + (w_oct * ms_occ_gate) * atten * ph;
    }
    a_n = a_n * 0.52;
    c_n = c_n * 0.55;
    w_oct = w_oct * (albedo_rgb * b_ms);
  }
  let eff_scatter = min(powder * sum_ms, vec3<f32>(0.92) * max(ph0, vec3<f32>(1.0)));
  return one_minus_trans * (eff_scatter * irradiance_rgb);
}

// Monotonic 13-bit depth encoder [0..8190] eliminating 7-bit mantissa horizontal slab banding (`128.0 - mu_v.z` 0.5-1.0 h_R steps!):
//   - Foreground Milky Way stars: 0u (always closest)
//   - Orbit mode (`!is_pinhole`, input = view-space `z_hit` where +Z is toward camera):
//     uniform 0.00391 h_R (~13.7 pc) linear resolution across z_hit in [-16, +16] h_R (256x finer, zero float exponent jump!)
//   - Pinhole Fly mode (`is_pinhole`, input = positive ray distance `depth > 0`):
//     smooth 0.18% continuous log2 depth resolution across 6.5 decades (6e-5 .. 180 h_R = 0.2 pc .. 630 kpc)!
fn encode_view_depth13(z_or_depth: f32, is_pinhole: bool, is_fg: bool) -> u32 {
  if (is_fg) {
    return 0u;
  }
  if (is_pinhole) {
    let lg = clamp(log2(max(z_or_depth, 6e-5)), -14.0, 7.5);
    return clamp(u32(round((lg + 14.0) * 380.8)), 1u, 8189u);
  }
  let t_orb = clamp(16.0 - z_or_depth, 0.0, 32.0);
  return clamp(u32(round(t_orb * 255.8)), 1u, 8189u);
}

// Unpack signed 16-bit tile coordinate biased by +32768
fn unpack_tile_i16(word16: u32) -> i32 {
  return i32(word16 & 0xffffu) - 32768;
}

// Exact analytical oriented-ellipse horizontal tile scanline span [c0, c1] on TRUE un-clamped ellipse bounds
fn conic_row_tile_span_i32(
  utx0: i32,
  utx1: i32,
  uty0: i32,
  uty1: i32,
  ty: i32,
  tiles_x_i: i32,
  b_word: u32,
) -> vec2<i32> {
  let lo_clamp = max(utx0, 0);
  let hi_clamp = min(utx1, tiles_x_i - 1);
  if (lo_clamp > hi_clamp) {
    return vec2<i32>(1, 0);
  }
  let has_conic = (b_word & 4u) != 0u;
  if (!has_conic || (uty1 - uty0) < 4 || (utx1 - utx0) < 4) {
    return vec2<i32>(lo_clamp, hi_clamp);
  }
  let rho_q = (b_word >> 8u) & 0xfffu;
  let rho = clamp((f32(rho_q) - 2048.0) / 2048.0, -0.992, 0.992);
  let cy_t = 0.5 * f32(uty0 + uty1 + 1);
  let ey_t = max(0.5 * f32(uty1 - uty0 + 1), 0.5);
  let cx_t = 0.5 * f32(utx0 + utx1 + 1);
  let ex_t = max(0.5 * f32(utx1 - utx0 + 1), 0.5);

  // Include +-0.42 tile vertical `floor` quantization margin so high-aspect tilted disc/dust splats never clip on a 16-px row!
  let yh0 = clamp((f32(ty) - 0.42 - cy_t) / ey_t, -1.0, 1.0);
  let yh1 = clamp((f32(ty + 1) + 0.42 - cy_t) / ey_t, -1.0, 1.0);
  let om_r2 = max(1.0 - rho * rho, 0.0);

  let yh_lo = clamp(-rho, yh0, yh1);
  let yh_hi = clamp(rho, yh0, yh1);
  let xh_lo = rho * yh_lo - sqrt(max(om_r2 * (1.0 - yh_lo * yh_lo), 0.0));
  let xh_hi = rho * yh_hi + sqrt(max(om_r2 * (1.0 - yh_hi * yh_hi), 0.0));

  let pad_t = 0.85;
  let r0 = i32(floor(cx_t + xh_lo * ex_t - pad_t));
  let r1 = i32(floor(cx_t + xh_hi * ex_t + pad_t));
  let c0 = max(r0, lo_clamp);
  let c1 = min(max(r1, r0), hi_clamp);
  return vec2<i32>(c0, c1);
}

// Slot 0 (`multi_cnt`): splats crossing >= 1 tile border (NEVER thinned per-tile, multiplier === 1.0 -> zero 16x16 seams!).
// Slot 1 (`single_cnt`): compact stars & sub-tile primitives (guaranteed 1024-star reserve -> zero in-disc star flicker!).
const MAX_SINGLE_TILE_PRIMS: u32 = 1024u;
const MAX_BRIGHT_SPIKE_CANDIDATES: u32 = 512u;

fn compute_tile_budgets(cap: u32, multi_cnt: u32, single_cnt: u32) -> vec2<u32> {
  if (cap == 0u) {
    return vec2<u32>(0u, 0u);
  }
  let star_reserve = min(single_cnt, min(MAX_SINGLE_TILE_PRIMS, cap >> 1u));
  let multi_keep = min(multi_cnt, cap - star_reserve);
  let single_keep = min(single_cnt, min(cap - multi_keep, MAX_SINGLE_TILE_PRIMS));
  return vec2<u32>(multi_keep, single_keep);
}

fn erf_approx_f32(x: f32) -> f32 {
  let ax = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * ax);
  let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  let y = 1.0 - poly * exp(-min(ax * ax, 80.0));
  return select(-y, y, x >= 0.0);
}


@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> tile_bounds: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> tile_counts: array<u32>;
@group(0) @binding(3) var<storage, read> tile_caps: array<u32>;
@group(0) @binding(4) var<storage, read> base_splats: array<RadiativeSplat3D>;
// x/y = the two tile IDs. z = reverse slot traversal. w = records per tile.
@group(0) @binding(5) var<uniform> settings: vec4<u32>;
@group(0) @binding(6) var<storage, read_write> collected: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> cursors: array<atomic<u32>>;

fn emit_record(tile: u32, idx: u32, depth: u32, rank: u32, tag: u32) {
  let i = atomicAdd(&cursors[tile], 1u);
  if (i >= settings.w) {
    atomicAdd(&cursors[tile + 2u], 1u);
    return;
  }
  let sp = base_splats[idx];
  let population = bitcast<u32>(sp.pos_pop.w);
  let provenance = (population >> 12u) & 3u;
  let sample_id = select(idx, sp.seed_id, provenance >= 2u);
  collected[tile * settings.w + i] = vec4<u32>(
    pack_tile_entry(depth, idx), rank, sample_id, select(1u, 0u, tag == 1u),
  );
}

@compute @workgroup_size(64)
fn collect_stock_traversal(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= obs.counts_pad.x) {
    return;
  }
  let idx = select(gid.x, obs.counts_pad.x - 1u - gid.x, settings.z != 0u);
  let b = tile_bounds[idx];
  let b_word = b.w;
  let prio_tag = b_word & 3u;
  if (prio_tag == 0u) {
    return;
  }

  let utx0 = unpack_tile_i16(b.x);
  let uty0 = unpack_tile_i16(b.x >> 16u);
  let utx1 = unpack_tile_i16(b.y);
  let uty1 = unpack_tile_i16(b.y >> 16u);
  let fixed_depth13 = b.z & 0x1fffu;

  let tiles_x_u = u32(obs.tile_cfg.x);
  let tiles_x_i = i32(tiles_x_u);
  let tiles_y_i = i32(u32(obs.tile_cfg.y));

  // The cull pass stores a persistent rank so the same splat stays consistent across tiles
  // and carries its rank when the camera octree repacks its slots.
  let q16_unif = (b.z >> 13u) & 0xffffu;

  let ty_lo = max(uty0, 0);
  let ty_hi = min(uty1, tiles_y_i - 1);
  for (var ty: i32 = ty_lo; ty <= ty_hi; ty = ty + 1) {
    let span = conic_row_tile_span_i32(utx0, utx1, uty0, uty1, ty, tiles_x_i, b_word);
    if (span.x > span.y) {
      continue;
    }
    let row_off = u32(ty) * tiles_x_u;
    for (var tx: i32 = span.x; tx <= span.y; tx = tx + 1) {
      let t = row_off + u32(tx);
      let out_tile = select(select(2u, 1u, t == settings.y), 0u, t == settings.x);
      if (out_tile > 1u) {
        continue;
      }
      // The stock sort has already packed retained count into the high bits.
      let cap = tile_caps[t] & TILE_CAPACITY_MASK;
      if (cap == 0u) {
        continue;
      }
      let multi_cnt = tile_counts[2u * t];
      let single_cnt = tile_counts[2u * t + 1u];
      let budgets = compute_tile_budgets(cap, multi_cnt, single_cnt);

      if (prio_tag == 1u) {
        if (multi_cnt > budgets.x) {
          let cnt_m = min(multi_cnt, 65535u);
          let keep_m = min(budgets.x, cnt_m);
          if (keep_m == 0u || (q16_unif * cnt_m >= keep_m * 65536u)) {
            continue;
          }
        }
      } else {
        if (single_cnt > budgets.y) {
          let cnt_s = min(single_cnt, 65535u);
          let keep_s = min(budgets.y, cnt_s);
          if (keep_s == 0u || (q16_unif * cnt_s >= keep_s * 65536u)) {
            continue;
          }
        }
      }
      emit_record(out_tile, idx, fixed_depth13, q16_unif, prio_tag);
    }
  }
}


@compute @workgroup_size(64)
fn collect_inverse(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total = obs.counts_pad.x;
  if (gid.x >= total || gid.y >= 2u) {
    return;
  }
  let i = select(gid.x, total - 1u - gid.x, settings.z != 0u);
  let wanted_tile = select(settings.x, settings.y, gid.y == 1u);
  let b = tile_bounds[i];
  let tag = b.w & 3u;
  if (tag == 0u) {
    return;
  }
  let tiles_x = u32(obs.tile_cfg.x);
  let want_x = i32(wanted_tile % tiles_x);
  let want_y = i32(wanted_tile / tiles_x);
  let y0 = unpack_tile_i16(b.x >> 16u);
  let y1 = unpack_tile_i16(b.y >> 16u);
  if (want_y < y0 || want_y > y1 || want_y >= i32(obs.tile_cfg.y)) {
    return;
  }
  let span = conic_row_tile_span_i32(
    unpack_tile_i16(b.x), unpack_tile_i16(b.y), y0, y1, want_y, i32(tiles_x), b.w,
  );
  if (want_x < span.x || want_x > span.y) {
    return;
  }
  let cap = tile_caps[wanted_tile] & TILE_CAPACITY_MASK;
  if (cap == 0u) {
    return;
  }
  let raw_m = tile_counts[2u * wanted_tile];
  let raw_s = tile_counts[2u * wanted_tile + 1u];
  let allowances = compute_tile_budgets(cap, raw_m, raw_s);
  let group_multi = tag == 1u;
  let raw = select(raw_s, raw_m, group_multi);
  let keep = select(allowances.y, allowances.x, group_multi);
  let q = (b.z >> 13u) & 65535u;
  if (raw > keep) {
    let clamped_count = min(raw, 65535u);
    let admitted = min(keep, clamped_count);
    if (admitted == 0u || q * clamped_count >= admitted * 65536u) {
      return;
    }
  }
  emit_record(gid.y, i, b.z & 8191u, q, tag);
}
