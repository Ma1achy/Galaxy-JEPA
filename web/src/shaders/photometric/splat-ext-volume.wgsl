// #import ./splat-types.wgsl

// Pass 1c: Race-free fixed-point atomic 3D splatting of dust & H II PDR extinction kappa_V(x, y, z)
// into the Dual-Cascade 96x96x64 3D Extinction Volume (`ext_accum`, fixed-point scale 4096.0):
//   - Cascade 0 (`z in [1..30]`): Macro galaxy kpc-scale spiral dust lanes, bar shocks, Cen A torus & chimneys
//   - Cascade 1 (`z in [33..62]`): Camera-local zoom-adaptive parsec-scale Bok globules & elephant-trunk pillars

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<uniform> u_vol: VolumetricUniform;
@group(0) @binding(2) var<storage, read> base_splats: array<RadiativeSplat3D>;
@group(0) @binding(3) var<storage, read> residuals: array<SplatResidual>;
@group(0) @binding(4) var<storage, read> lod_weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> ext_accum: array<atomic<u32>>;

fn quat_to_mat3_ext(q_in: vec4<f32>) -> mat3x3<f32> {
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

fn splat_into_cascade(
  pos: vec3<f32>,
  ax0: vec3<f32>,
  ax1: vec3<f32>,
  ax2: vec3<f32>,
  s_raw: vec3<f32>,
  tau_v0: f32,
  casc_center: vec3<f32>,
  inv_e_xy: f32,
  inv_e_z: f32,
  z_slice_base: i32,
  max_h_xy: i32,
  max_h_z: i32,
) {
  let e_xy = 1.0 / max(inv_e_xy, 1e-5);
  let e_z = 1.0 / max(inv_e_z, 1e-5);
  let vox_xy = (2.0 * e_xy) / f32(EXT_VOL_NX);
  let vox_z = (2.0 * e_z) / 30.0;

  let rel_c = pos - casc_center;
  if (abs(rel_c.x) > e_xy * 1.12 || abs(rel_c.y) > e_xy * 1.12 || abs(rel_c.z) > e_z * 1.18) {
    return;
  }

  // Convolve 3D splat semi-axes with cascade voxel footprint so sub-voxel dust clouds preserve exact optical cross-section!
  let vox_sig = vec3<f32>(vox_xy * 0.55, vox_xy * 0.55, vox_z * 0.55);
  let s_eff = sqrt(s_raw * s_raw + vox_sig * vox_sig);
  let vol_raw = s_raw.x * s_raw.y * s_raw.z;
  let vol_eff = max(s_eff.x * s_eff.y * s_eff.z, 1e-12);
  let s_min_raw = max(min(s_raw.x, min(s_raw.y, s_raw.z)), 1e-4);
  // 1 / sqrt(2 * pi) = 0.39894228 normalises the 1D Gaussian line integral int exp(-0.5*(z/s)^2) dz == sqrt(2*pi)*s to tau_v0
  let kappa_peak = 0.39894228 * tau_v0 * (vol_raw / (s_min_raw * vol_eff));
  if (kappa_peak <= 2e-4) {
    return;
  }

  let inv_a0 = ax0 / s_eff.x;
  let inv_a1 = ax1 / s_eff.y;
  let inv_a2 = ax2 / s_eff.z;

  // World-space bounding extents (2.25 sigma)
  let rx = 2.25 * sqrt(ax0.x * ax0.x * s_eff.x * s_eff.x + ax1.x * ax1.x * s_eff.y * s_eff.y + ax2.x * ax2.x * s_eff.z * s_eff.z);
  let ry = 2.25 * sqrt(ax0.y * ax0.y * s_eff.x * s_eff.x + ax1.y * ax1.y * s_eff.y * s_eff.y + ax2.y * ax2.y * s_eff.z * s_eff.z);
  let rz = 2.25 * sqrt(ax0.z * ax0.z * s_eff.x * s_eff.x + ax1.z * ax1.z * s_eff.y * s_eff.y + ax2.z * ax2.z * s_eff.z * s_eff.z);

  let fx_c = ((rel_c.x * inv_e_xy) * 0.5 + 0.5) * f32(EXT_VOL_NX);
  let fy_c = ((rel_c.y * inv_e_xy) * 0.5 + 0.5) * f32(EXT_VOL_NY);
  let fz_c = ((rel_c.z * inv_e_z) * 0.5 + 0.5) * 30.0;

  let icx = i32(floor(fx_c));
  let icy = i32(floor(fy_c));
  let icz = i32(floor(fz_c));

  let hx = min(max(i32(ceil(rx / vox_xy)), 1), max_h_xy);
  let hy = min(max(i32(ceil(ry / vox_xy)), 1), max_h_xy);
  let hz = min(max(i32(ceil(rz / vox_z)), 1), max_h_z);

  let x0 = max(icx - hx, 0);
  let x1 = min(icx + hx, i32(EXT_VOL_NX) - 1);
  let y0 = max(icy - hy, 0);
  let y1 = min(icy + hy, i32(EXT_VOL_NY) - 1);
  let z0 = max(icz - hz, 0);
  let z1 = min(icz + hz, 29);

  for (var iz: i32 = z0; iz <= z1; iz = iz + 1) {
    let wz = casc_center.z + ((f32(iz) + 0.5) / 30.0 * 2.0 - 1.0) * e_z;
    let slice_off = u32(z_slice_base + iz) * EXT_VOL_NX * EXT_VOL_NY;
    for (var iy: i32 = y0; iy <= y1; iy = iy + 1) {
      let wy = casc_center.y + ((f32(iy) + 0.5) / f32(EXT_VOL_NY) * 2.0 - 1.0) * e_xy;
      let row_off = slice_off + u32(iy) * EXT_VOL_NX;
      for (var ix: i32 = x0; ix <= x1; ix = ix + 1) {
        let wx = casc_center.x + ((f32(ix) + 0.5) / f32(EXT_VOL_NX) * 2.0 - 1.0) * e_xy;
        let dp = vec3<f32>(wx, wy, wz) - pos;
        let u = vec3<f32>(dot(inv_a0, dp), dot(inv_a1, dp), dot(inv_a2, dp));
        let q2 = dot(u, u);
        if (q2 < 5.5) {
          let kv = kappa_peak * exp(-0.5 * q2);
          let q_fixed = u32(clamp(round(kv * 4096.0), 0.0, 262144.0));
          if (q_fixed > 0u) {
            atomicAdd(&ext_accum[row_off + u32(ix)], q_fixed);
          }
        }
      }
    }
  }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= obs.counts_pad.x || obs.flux_cfg.w < 0.5) {
    return;
  }
  let w_lod = lod_weights[idx];
  if (w_lod <= 1e-4) {
    return;
  }
  let sp = base_splats[idx];
  let pop_u = bitcast<u32>(sp.pos_pop.w);
  let flags = (pop_u >> 14u) & 0x3FFFFu;
  let is_dust_ext = (flags & 4u) != 0u;
  if (!is_dust_ext) {
    return;
  }

  let res = residuals[idx];
  let u_vec = unpack_u_scores(sp.spec_parent.yz) + unpack_u_scores(res.du_flags.xy);
  let tau_v0 = max(u_vec.z, 0.0) * w_lod;
  if (tau_v0 <= 1e-4) {
    return;
  }

  let pos = sp.pos_pop.xyz + res.dpos_da.xyz;
  let s_raw = max(
    sp.scale_dust.xyz * exp(clamp(res.dscale_dtau.xyz, vec3<f32>(-4.0), vec3<f32>(4.0))),
    vec3<f32>(obs.flux_cfg.z),
  );
  let rq = quat_to_mat3_ext(sp.quat + res.dquat);

  // Multi-scale additive partition of unity:
  //   - Macro dust clouds (s_max >= 1.15 * vox0_xy) live 100% in Cascade 0 (+-5 voxels, zero box seam!)
  //   - Fine camera-local parsec-scale globules & pillars split smoothly into Cascade 1 (+-3 voxels)!
  let vox0_xy = 2.0 / (max(u_vol.casc0_center.w, 1e-5) * f32(EXT_VOL_NX));
  let s_max = max(s_raw.x, max(s_raw.y, s_raw.z));
  let w_fine = 1.0 - smoothstep(vox0_xy * 0.58, vox0_xy * 1.12, s_max);

  let d1_pos = (pos - u_vol.casc1_center.xyz) * vec3<f32>(
    u_vol.casc1_center.w,
    u_vol.casc1_center.w,
    u_vol.casc_z_cfg.y,
  );
  let m1_pos = max(abs(d1_pos.x), max(abs(d1_pos.y), abs(d1_pos.z)));
  let w_c1_pos = 1.0 - smoothstep(0.76, 0.96, m1_pos);

  let tau_c0 = tau_v0 * (1.0 - w_fine * w_c1_pos);
  if (tau_c0 > 1e-4) {
    // Splat into Cascade 0 (Macro Galaxy, z_tex in [1..30], +-5 XY voxels = +-0.48 h_R full support!)
    splat_into_cascade(
      pos, rq[0], rq[1], rq[2], s_raw, tau_c0,
      u_vol.casc0_center.xyz, u_vol.casc0_center.w, u_vol.casc_z_cfg.x, 1, 5, 3,
    );
  }

  let tau_c1 = tau_v0 * w_fine;
  if (tau_c1 > 1e-4 && w_c1_pos > 1e-3) {
    // Splat into Cascade 1 (Camera-Local Parsec Detail, z_tex in [33..62])
    splat_into_cascade(
      pos, rq[0], rq[1], rq[2], s_raw, tau_c1,
      u_vol.casc1_center.xyz, u_vol.casc1_center.w, u_vol.casc_z_cfg.y, 33, 3, 2,
    );
  }
}
