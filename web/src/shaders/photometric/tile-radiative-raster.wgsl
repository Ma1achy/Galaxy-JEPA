// #import ./splat-types.wgsl

// Pass 5: 16x16 Shared-Memory Front-to-Back f32 3DGRT Radiative Integrator.
// Evaluates exact ray-ellipsoid peak-response 3D local coordinates u_loc in R^3,
// compositional micro-kernels (smooth stellar, curdled/filamentary molecular dust,
// frothy Stromgren H II shells, King/Plummer star clusters, and crisp Moffat point stars),
// and exact 3-band differential extinction & reddening without voxel grids or depth slabs.

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> proj_prims: array<TileProjectedPrim>;
@group(0) @binding(2) var<storage, read> tile_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> tile_caps: array<u32>;
@group(0) @binding(4) var<storage, read> tile_entries: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> fg_emission: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> fg_trans: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> tile_counts_ro: array<u32>;

const CHUNK_SIZE: u32 = 64u;

var<workgroup> sh_prims: array<TileProjectedPrim, 64>;
var<workgroup> sh_tile_meta: vec3<u32>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.y * 16u + lid.x;
  let tiles_x = u32(obs.tile_cfg.x);
  let num_tiles = u32(obs.tile_cfg.z);
  let tile_id = wid.y * tiles_x + wid.x;

  if (tid == 0u) {
    if (tile_id < num_tiles) {
      let macro_cnt = tile_counts_ro[tile_id] & 0xffffu;
      sh_tile_meta = vec3<u32>(tile_offsets[tile_id], tile_caps[tile_id], macro_cnt);
    } else {
      sh_tile_meta = vec3<u32>(0u, 0u, 0u);
    }
  }

  let tile_info = workgroupUniformLoad(&sh_tile_meta);
  let tile_off = tile_info.x;
  let tile_cnt = tile_info.y;

  let w_u = u32(obs.screen_cfg.x);
  let h_u = u32(obs.screen_cfg.y);
  let px = wid.x * 16u + lid.x;
  let py = wid.y * 16u + lid.y;
  let inside = (px < w_u) && (py < h_u);

  let xp = f32(px) + 0.5;
  let yp = f32(py) + 0.5;
  let cx = obs.cam_r0.w;
  let cy = obs.cam_r1.w;
  let is_pinhole = obs.reserved0.x > 0.5;
  let persp = obs.screen_cfg.z;

  var o_ray = vec3<f32>(0.0);
  var d_v = vec3<f32>(0.0, 0.0, -1.0);
  if (is_pinhole) {
    let f = max(obs.reserved0.y, 16.0);
    o_ray = vec3<f32>(0.0, 0.0, 0.0);
    d_v = vec3<f32>((xp - cx) / f, (yp - cy) / f, -1.0);
  } else if (persp != 0.0) {
    let p_abs = abs(persp);
    let s_px = max(obs.cam_r2.w, 1e-4);
    o_ray = vec3<f32>(0.0, 0.0, 1.0 / p_abs);
    d_v = vec3<f32>(((xp - cx) / s_px) * p_abs, ((yp - cy) / s_px) * p_abs, -1.0);
  } else {
    let s_px = max(obs.cam_r2.w, 1e-4);
    o_ray = vec3<f32>((xp - cx) / s_px, (yp - cy) / s_px, 0.0);
    d_v = vec3<f32>(0.0, 0.0, -1.0);
  }
  let d_v_norm2 = dot(d_v, d_v);
  let k_ext = obs.k_ext_flags.xyz;

  var accum_rgb = vec3<f32>(0.0);
  var trans_rgb = vec3<f32>(1.0);
  var accum_tau_v: f32 = 0.0;
  var overdraw: f32 = 0.0;

  var base: u32 = 0u;
  while (base < tile_cnt) {
    let batch_len = min(CHUNK_SIZE, tile_cnt - base);
    if (tid < batch_len) {
      let prim_idx = tile_entries[tile_off + base + tid].y;
      sh_prims[tid] = proj_prims[prim_idx];
    }
    workgroupBarrier();

    if (inside && max(trans_rgb.x, max(trans_rgb.y, trans_rgb.z)) > 1e-4) {
      for (var k: u32 = 0u; k < batch_len; k = k + 1u) {
        let p = sh_prims[k];
        let do_v = o_ray - p.mu_qmax.xyz;
        let o_tilde = vec3<f32>(
          dot(p.a_row0.xyz, do_v),
          dot(p.a_row1.xyz, do_v),
          dot(p.a_row2.xyz, do_v),
        );
        let d_tilde = vec3<f32>(
          dot(p.a_row0.xyz, d_v),
          dot(p.a_row1.xyz, d_v),
          dot(p.a_row2.xyz, d_v),
        );
        let dt_norm2 = max(dot(d_tilde, d_tilde), 1e-12);
        let t_star = -dot(o_tilde, d_tilde) / dt_norm2;
        let u_loc = o_tilde + t_star * d_tilde;
        let q_3d = dot(u_loc, u_loc);

        if (q_3d <= p.mu_qmax.w) {
          overdraw = overdraw + 1.0;
          let chord_len = sqrt(d_v_norm2 / dt_norm2);
          let arch = bitcast<u32>(p.flux_arch.w) & 0xffu;
          let detail = p.a_row1.w;
          let phase = phase_from_seed_u32(bitcast<u32>(p.a_row2.w));

          var env_emit: f32 = 0.0;
          var env_tau: f32 = 0.0;

          if (arch == ARCHETYPE_DIFFUSE_STELLAR) {
            let g = exp(-0.5 * q_3d);
            env_emit = g;
            env_tau = g;
          } else if (arch == ARCHETYPE_FRACTAL_DUST) {
            let fil = eval_dust_filament_3d(u_loc, phase, detail);
            let g = exp(-0.5 * q_3d) * fil;
            env_emit = g;
            env_tau = g;
          } else if (arch == ARCHETYPE_HII_NEBULA) {
            let g = exp(-0.5 * q_3d);
            env_emit = g * eval_hii_shell_3d(u_loc, q_3d, phase, detail);
            let r_u = sqrt(max(q_3d, 0.0));
            env_tau = g * smoothstep(0.45, 1.35, r_u) * 1.25;
          } else if (arch == ARCHETYPE_STAR_CLUSTER) {
            let king = 0.62 * 2.2 * exp(-1.1 * q_3d) + 0.38 * 0.65 * exp(-0.325 * q_3d);
            var gran = 1.0;
            if (detail > 1e-4) {
              let pg = u_loc * 3.4 + phase * 6.13;
              let ng = vnoise3_f32(pg, 0x165667b1u);
              gran = mix(1.0, clamp(0.58 + 1.15 * ng * ng, 0.38, 1.85), clamp(detail, 0.0, 1.0));
            }
            env_emit = king * gran;
            env_tau = 0.0;
          } else if (arch == ARCHETYPE_POINT_STAR) {
            env_emit = 0.84 * 1.35 * exp(-0.675 * q_3d) + 0.16 * 0.32 * exp(-0.16 * q_3d);
            env_tau = 0.0;
          } else {
            let fil_agn = eval_dust_filament_3d(u_loc * vec3<f32>(1.8, 1.8, 0.65), phase, detail);
            let g = exp(-0.5 * q_3d) * fil_agn;
            env_emit = g;
            env_tau = g;
          }

          let emit_rgb = p.flux_arch.xyz * (chord_len * env_emit);
          let tau_v = clamp(p.a_row0.w * chord_len * env_tau, 0.0, 18.0);
          if (tau_v > 1e-5) {
            let tau_rgb = tau_v * k_ext;
            let phi = self_atten_phi(tau_rgb);
            accum_rgb = accum_rgb + trans_rgb * emit_rgb * phi;
            trans_rgb = trans_rgb * exp(-min(tau_rgb, vec3<f32>(30.0)));
            accum_tau_v = accum_tau_v + tau_v;
          } else {
            accum_rgb = accum_rgb + trans_rgb * emit_rgb;
          }
        }
      }
    }
    workgroupBarrier();
    base = base + CHUNK_SIZE;
  }

  if (inside) {
    let pix_idx = py * w_u + px;
    fg_emission[pix_idx] = vec4<f32>(accum_rgb, accum_tau_v);
    fg_trans[pix_idx] = vec4<f32>(trans_rgb, overdraw);
  }
}
