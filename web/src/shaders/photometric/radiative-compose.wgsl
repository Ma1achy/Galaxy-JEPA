// #import ./splat-types.wgsl

// Per-pixel 4-slab homogeneous radiative transfer composer + scientific debug inspection pass.
// - present_mode == 0: canonical pre-tonemap linear flux (nMgy/px), zero cosmetic PSF or white-balance.
// - present_mode == 1: presentation Lupton et al. (2004) asinh OR false-colour debug modes 1..5.

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var slab0_tex: texture_2d<f32>;
@group(0) @binding(2) var slab1_tex: texture_2d<f32>;
@group(0) @binding(3) var slab2_tex: texture_2d<f32>;
@group(0) @binding(4) var slab3_tex: texture_2d<f32>;
@group(0) @binding(5) var dust_tex: texture_3d<f32>;
@group(0) @binding(6) var dust_sampler: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  let x = select(-1.0, 3.0, vid == 1u);
  let y = select(-1.0, 3.0, vid == 2u);
  var out: VsOut;
  out.pos = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

fn sample_dust_3d(pos: vec3<f32>) -> f32 {
  let bxy = obs.dust_bounds.x;
  let bz = obs.dust_bounds.y;
  if (abs(pos.x) > bxy || abs(pos.y) > bxy || abs(pos.z) > bz) {
    return 0.0;
  }
  let nx = obs.dust_bounds.z;
  let nz = obs.dust_bounds.w;
  let tx = (pos.x / bxy) * 0.5 + 0.5;
  let ty = (pos.y / bxy) * 0.5 + 0.5;
  let u = (0.5 + tx * (nx - 1.0)) / nx;
  let v = (0.5 + ty * (nx - 1.0)) / nx;

  let zf = ((pos.z / bz) * 0.5 + 0.5) * (nz - 1.0);
  let z0 = clamp(u32(floor(zf)), 0u, u32(nz) - 1u);
  let z1 = min(z0 + 1u, u32(nz) - 1u);
  let tz = fract(zf);

  let nz_packed = nz * 0.25;
  let s0 = textureSampleLevel(dust_tex, dust_sampler, vec3<f32>(u, v, (f32(z0 / 4u) + 0.5) / nz_packed), 0.0);
  let s1 = textureSampleLevel(dust_tex, dust_sampler, vec3<f32>(u, v, (f32(z1 / 4u) + 0.5) / nz_packed), 0.0);
  return mix(s0[z0 % 4u], s1[z1 % 4u], tz);
}

fn slab_self_atten(tau: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    select((1.0 - exp(-tau.x)) / tau.x, 1.0 - 0.5 * tau.x + (tau.x * tau.x) / 6.0, tau.x < 1e-3),
    select((1.0 - exp(-tau.y)) / tau.y, 1.0 - 0.5 * tau.y + (tau.y * tau.y) / 6.0, tau.y < 1e-3),
    select((1.0 - exp(-tau.z)) / tau.z, 1.0 - 0.5 * tau.z + (tau.z * tau.z) / 6.0, tau.z < 1e-3),
  );
}

fn asinh_f32(x: f32) -> f32 {
  return log(x + sqrt(x * x + 1.0));
}

fn lupton_present_weights(flux_rgb: vec3<f32>, w_rgb: vec3<f32>, gain: f32) -> vec3<f32> {
  let q = 4.0;
  let f = max(flux_rgb * w_rgb, vec3<f32>(0.0)) * gain;
  let lum = max((f.r + f.g + f.b) / 3.0, 1e-6);
  let stretched_lum = asinh_f32(q * lum) / asinh_f32(q * 12.0);
  let rgb = f * (stretched_lum / lum);
  let shoulder = rgb / (vec3<f32>(1.0) + 0.14 * rgb);
  return pow(clamp(shoulder, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

fn inferno_colormap(t_in: f32) -> vec3<f32> {
  let t = clamp(t_in, 0.0, 1.0);
  let c0 = vec3<f32>(0.01, 0.01, 0.05);
  let c1 = vec3<f32>(0.32, 0.06, 0.43);
  let c2 = vec3<f32>(0.73, 0.21, 0.33);
  let c3 = vec3<f32>(0.98, 0.55, 0.06);
  let c4 = vec3<f32>(0.99, 0.98, 0.64);
  if (t < 0.25) { return mix(c0, c1, t * 4.0); }
  if (t < 0.50) { return mix(c1, c2, (t - 0.25) * 4.0); }
  if (t < 0.75) { return mix(c2, c3, (t - 0.50) * 4.0); }
  return mix(c3, c4, (t - 0.75) * 4.0);
}

fn turbo_colormap(t_in: f32) -> vec3<f32> {
  let t = clamp(t_in, 0.0, 1.0);
  let c0 = vec3<f32>(0.06, 0.09, 0.24);
  let c1 = vec3<f32>(0.12, 0.56, 0.92);
  let c2 = vec3<f32>(0.18, 0.90, 0.52);
  let c3 = vec3<f32>(0.96, 0.78, 0.15);
  let c4 = vec3<f32>(0.94, 0.20, 0.14);
  if (t < 0.25) { return mix(c0, c1, t * 4.0); }
  if (t < 0.50) { return mix(c1, c2, (t - 0.25) * 4.0); }
  if (t < 0.75) { return mix(c2, c3, (t - 0.50) * 4.0); }
  return mix(c3, c4, (t - 0.75) * 4.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let px_coord = vec2<i32>(i32(floor(in.pos.x)), i32(floor(in.pos.y)));
  let s_exp = max(obs.flux_cfg.x, 1e-12);

  let raw0 = textureLoad(slab0_tex, px_coord, 0);
  let raw1 = textureLoad(slab1_tex, px_coord, 0);
  let raw2 = textureLoad(slab2_tex, px_coord, 0);
  let raw3 = textureLoad(slab3_tex, px_coord, 0);

  let e0 = max(raw0.rgb / s_exp, vec3<f32>(0.0));
  let e1 = max(raw1.rgb / s_exp, vec3<f32>(0.0));
  let e2 = max(raw2.rgb / s_exp, vec3<f32>(0.0));
  let e3 = max(raw3.rgb / s_exp, vec3<f32>(0.0));
  let fg_rgb = max(vec3<f32>(raw0.a, raw1.a, raw2.a) / s_exp, vec3<f32>(0.0));

  let present_mode = obs.counts_pad.z;
  let debug_mode = select(0u, obs.counts_pad.w, present_mode == 1u);

  var dtau_v = vec4<f32>(0.0);
  if (obs.flux_cfg.w > 0.5 || debug_mode == 1u) {
    let dx_scr = in.pos.x - obs.cam_r0.w;
    let dy_scr = in.pos.y - obs.cam_r1.w;
    let is_pinhole = obs.reserved0.x > 0.5;

    var orig_v = vec3<f32>(0.0);
    var dir_v = vec3<f32>(0.0, 0.0, 1.0);
    if (is_pinhole) {
      let focal_px = max(obs.reserved0.y, 16.0);
      dir_v = vec3<f32>(-(dx_scr / focal_px), -(dy_scr / focal_px), 1.0);
    } else {
      let scale_px = max(obs.cam_r2.w, 1e-6);
      let persp_abs = abs(obs.screen_cfg.z);
      let xv0 = dx_scr / scale_px;
      let yv0 = dy_scr / scale_px;
      orig_v = vec3<f32>(xv0, yv0, 0.0);
      dir_v = vec3<f32>(-persp_abs * xv0, -persp_abs * yv0, 1.0);
    }
    let dl_fac = sqrt(1.0 + dir_v.x * dir_v.x + dir_v.y * dir_v.y);

    let ir0 = obs.inv_cam_r0.xyz;
    let ir1 = obs.inv_cam_r1.xyz;
    let ir2 = obs.inv_cam_r2.xyz;
    let pan = vec3<f32>(obs.inv_cam_r0.w, obs.inv_cam_r1.w, obs.inv_cam_r2.w);

    let orig_gal = pan + vec3<f32>(dot(ir0, orig_v), dot(ir1, orig_v), dot(ir2, orig_v));
    let dir_gal = vec3<f32>(dot(ir0, dir_v), dot(ir1, dir_v), dot(ir2, dir_v));

    let s0 = obs.slab_z_bounds.x;
    let s4 = obs.slab_z_bounds.y;
    let dz_slab = obs.slab_z_bounds.z;
    let steps = clamp(obs.counts_pad.y, 4u, 24u);

    // Kay-Kajiya ray-AABB clipping against [-bxy, bxy]^2 x [-bz, bz] matching Python dust_volume.py
    var t_min = s4;
    var t_max = select(s0, min(s0, -max(obs.reserved0.z, 0.02)), is_pinhole);
    let b_lim = vec3<f32>(obs.dust_bounds.x, obs.dust_bounds.x, obs.dust_bounds.y);

    for (var ax: u32 = 0u; ax < 3u; ax = ax + 1u) {
      let o_ax = orig_gal[ax];
      let d_ax = dir_gal[ax];
      let lim = b_lim[ax];
      if (abs(d_ax) < 1e-7) {
        if (abs(o_ax) > lim) {
          t_max = t_min - 1.0;
        }
      } else {
        let inv_d = 1.0 / d_ax;
        let t1 = (-lim - o_ax) * inv_d;
        let t2 = (lim - o_ax) * inv_d;
        t_min = max(t_min, min(t1, t2));
        t_max = min(t_max, max(t1, t2));
      }
    }

    if (t_max > t_min + 1e-7) {
      for (var m: u32 = 0u; m < 4u; m = m + 1u) {
        let z_top = s0 - f32(m) * dz_slab;
        let z_bot = z_top - dz_slab;
        let seg_lo = max(t_min, z_bot);
        let seg_hi = min(t_max, z_top);
        let seg_len = seg_hi - seg_lo;
        if (seg_len > 1e-7) {
          let dz_sub = seg_len / f32(steps);
          var acc = 0.0;
          for (var q: u32 = 0u; q < steps; q = q + 1u) {
            let zv = seg_hi - (f32(q) + 0.5) * dz_sub;
            let p_gal = orig_gal + zv * dir_gal;
            acc += sample_dust_3d(p_gal) * (dz_sub * dl_fac);
          }
          dtau_v[m] = max(acc, 0.0);
        }
      }
    }
  }

  let k = select(obs.k_ext_flags.xyz, vec3<f32>(0.0), debug_mode >= 2u);
  let t0 = k * dtau_v.x;
  let t1 = k * dtau_v.y;
  let t2 = k * dtau_v.z;
  let t3 = k * dtau_v.w;

  let tr0 = vec3<f32>(1.0);
  let tr1 = exp(-t0);
  let tr2 = exp(-(t0 + t1));
  let tr3 = exp(-(t0 + t1 + t2));

  let i_lin = tr0 * e0 * slab_self_atten(t0)
            + tr1 * e1 * slab_self_atten(t1)
            + tr2 * e2 * slab_self_atten(t2)
            + tr3 * e3 * slab_self_atten(t3)
            + fg_rgb;

  if (present_mode == 0u) {
    return vec4<f32>(i_lin, 1.0);
  }

  if (debug_mode == 1u) {
    // Dust V-band optical depth tau_V heatmap
    let tau_tot = dtau_v.x + dtau_v.y + dtau_v.z + dtau_v.w;
    let t_norm = log(1.0 + 2.2 * tau_tot) / log(1.0 + 2.2 * 3.5);
    return vec4<f32>(inferno_colormap(t_norm), 1.0);
  }
  if (debug_mode == 2u) {
    // Shared 4-slab camera view-depth slice false-colour map
    let s_lum0 = (e0.r + e0.g + e0.b) * 0.3333;
    let s_lum1 = (e1.r + e1.g + e1.b) * 0.3333;
    let s_lum2 = (e2.r + e2.g + e2.b) * 0.3333;
    let s_lum3 = (e3.r + e3.g + e3.b) * 0.3333;
    let fg_lum = (fg_rgb.r + fg_rgb.g + fg_rgb.b) * 0.3333;
    let col = s_lum0 * vec3<f32>(0.15, 0.92, 0.98)
            + s_lum1 * vec3<f32>(0.20, 0.92, 0.38)
            + s_lum2 * vec3<f32>(1.00, 0.72, 0.14)
            + s_lum3 * vec3<f32>(0.95, 0.22, 0.55)
            + fg_lum * vec3<f32>(1.00, 1.00, 1.00);
    return vec4<f32>(lupton_present_weights(col, vec3<f32>(1.0), obs.display_weights.w), 1.0);
  }
  if (debug_mode == 3u || debug_mode == 4u) {
    // Un-tinted tone curve for Hierarchy Level & Astrophysical Component false-colour modes
    return vec4<f32>(lupton_present_weights(i_lin, vec3<f32>(1.0), obs.display_weights.w), 1.0);
  }
  if (debug_mode == 5u) {
    // Splat footprint overdraw heatmap (0 -> ~96 overlapping splats)
    let count_est = e0.r + e1.r + e2.r + e3.r + fg_rgb.r;
    if (count_est <= 0.01) {
      return vec4<f32>(0.02, 0.03, 0.06, 1.0);
    }
    let t_od = clamp(log2(1.0 + count_est) / 7.0, 0.0, 1.0);
    return vec4<f32>(turbo_colormap(t_od), 1.0);
  }

  return vec4<f32>(lupton_present_weights(i_lin, obs.display_weights.xyz, obs.display_weights.w), 1.0);
}
