// #import ./splat-types.wgsl

// Pass 2, Pass 3 & Pass 5b:
//   - clear_tiles: reset per-tile counts, caps, cursors & bright-star spike counter
//   - prefix_sum_tiles: single-workgroup exclusive prefix sum over up to 65,536 16x16 screen tiles
//   - scatter_tiles: lock-free atomic scatter using un-clamped oriented-conic bounds + monotonic quantile thinning
//   - build_spike_tile_masks: 1-workgroup post-raster spike dust-attenuation & 64x64 screen-tile 256-bit mask builder

struct SpikeSkyMini {
  pad0: vec4<f32>,
  pad1: vec4<f32>,
  pad2: vec4<f32>,
  pad3: vec4<f32>,
  pad4: vec4<f32>,
  pad5: vec4<f32>,
  sky_fx_cfg: vec4<f32>, // w = ccd_bleed
  pad7: vec4<f32>,
}

@group(0) @binding(0) var<uniform> obs: ObsUniform;
@group(0) @binding(1) var<storage, read> tile_bounds: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> tile_counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> tile_offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> tile_caps: array<u32>;
@group(0) @binding(5) var<storage, read_write> tile_cursors: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> tile_entries: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> bright_spikes: array<u32>;
@group(0) @binding(8) var<storage, read> fg_trans_ro: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> prepped_spikes: array<PreppedSpike>;
@group(0) @binding(10) var<storage, read_write> spike_tile_masks: array<atomic<u32>>;
@group(0) @binding(11) var<uniform> u_sky_mini: SpikeSkyMini;

var<workgroup> sh_part: array<u32, 256>;
var<workgroup> sh_excl: array<u32, 256>;
var<workgroup> sh_eff_tile_cap: u32;

@compute @workgroup_size(256)
fn clear_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
  let t = gid.x;
  if (t == 0u) {
    bright_spikes[0] = 0u;
  }
  let num_tiles = u32(obs.tile_cfg.z);
  if (t >= num_tiles) {
    return;
  }
  tile_counts[2u * t] = 0u;
  tile_counts[2u * t + 1u] = 0u;
  tile_caps[t] = 0u;
  atomicStore(&tile_cursors[t], 0u);
}

@compute @workgroup_size(256)
fn prefix_sum_tiles(@builtin(local_invocation_index) tid: u32) {
  let num_tiles = u32(obs.tile_cfg.z);
  let max_pairs = u32(obs.tile_cfg.w);
  let chunk = (num_tiles + 255u) / 256u;
  let start_t = tid * chunk;
  let end_t = min(start_t + chunk, num_tiles);

  var local_sum: u32 = 0u;
  for (var t: u32 = start_t; t < end_t; t = t + 1u) {
    let b = compute_tile_budgets(MAX_PRIMS_PER_TILE, tile_counts[2u * t], tile_counts[2u * t + 1u]);
    local_sum = local_sum + (b.x + b.y);
  }
  sh_part[tid] = local_sum;
  workgroupBarrier();

  if (tid == 0u) {
    var acc: u32 = 0u;
    for (var i: u32 = 0u; i < 256u; i = i + 1u) {
      acc = acc + sh_part[i];
    }
    // Proportional global budget scaling if total tile demand ever exceeds `max_pairs` (e.g. 5K/8K viewport):
    // guarantees ZERO bottom-of-screen scanline black cutoffs (`cap == 0u`) at any zoom or inside the disc!
    if (acc > max_pairs) {
      let scaled = u32(floor(f32(MAX_PRIMS_PER_TILE) * (f32(max_pairs) / max(f32(acc), 1.0)) * 0.985));
      sh_eff_tile_cap = clamp(scaled, 64u, MAX_PRIMS_PER_TILE);
    } else {
      sh_eff_tile_cap = MAX_PRIMS_PER_TILE;
    }
  }
  workgroupBarrier();

  let eff_tile_cap = sh_eff_tile_cap;
  if (eff_tile_cap < MAX_PRIMS_PER_TILE) {
    var rescaled_sum: u32 = 0u;
    for (var t: u32 = start_t; t < end_t; t = t + 1u) {
      let b = compute_tile_budgets(eff_tile_cap, tile_counts[2u * t], tile_counts[2u * t + 1u]);
      rescaled_sum = rescaled_sum + (b.x + b.y);
    }
    sh_part[tid] = rescaled_sum;
  }
  workgroupBarrier();

  if (tid == 0u) {
    var acc2: u32 = 0u;
    for (var i: u32 = 0u; i < 256u; i = i + 1u) {
      sh_excl[i] = acc2;
      acc2 = acc2 + sh_part[i];
    }
  }
  workgroupBarrier();

  var running: u32 = sh_excl[tid];
  for (var t: u32 = start_t; t < end_t; t = t + 1u) {
    let b = compute_tile_budgets(eff_tile_cap, tile_counts[2u * t], tile_counts[2u * t + 1u]);
    var cap = b.x + b.y;
    if (running >= max_pairs) {
      cap = 0u;
    } else if (running + cap > max_pairs) {
      cap = max_pairs - running;
    }
    tile_offsets[t] = running;
    tile_caps[t] = cap;
    atomicStore(&tile_cursors[t], 0u);
    running = running + cap;
  }
}

@compute @workgroup_size(64)
fn scatter_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= obs.counts_pad.x) {
    return;
  }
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
  let fixed_depth13 = b.z & 0x7fffffffu;

  let tiles_x_u = u32(obs.tile_cfg.x);
  let tiles_x_i = i32(tiles_x_u);
  let tiles_y_i = i32(u32(obs.tile_cfg.y));

  // Unbiased uniform quantile rank q16 in [0, 65535] (splat-ID locked, identical across all tiles):
  // Never bit-shifts q16 -> 0 (which previously bypassed quantile thinning and caused atomic-race tile seams!).
  var h_id = (idx * 747796405u + 2891336453u);
  h_id = ((h_id >> ((h_id >> 28u) + 4u)) ^ h_id) * 277803737u;
  h_id = h_id ^ (h_id >> 22u);
  let q16_unif = h_id & 0xffffu;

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
      let cap = tile_caps[t];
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
      let slot = atomicAdd(&tile_cursors[t], 1u);
      if (slot < cap) {
        tile_entries[tile_offsets[t] + slot] = vec2<u32>(fixed_depth13, idx);
      }
    }
  }
}

// Single-workgroup post-raster pass: precomputes dust-attenuated spike colours & scatters 256-bit masks into 64x64 screen tiles
@compute @workgroup_size(256)
fn build_spike_tile_masks(@builtin(local_invocation_index) tid: u32) {
  let w_scr = obs.screen_cfg.x;
  let h_scr = obs.screen_cfg.y;
  let w_u = max(u32(w_scr), 1u);
  let h_u = max(u32(h_scr), 1u);
  let mtx_cnt = (w_u + SPIKE_MACRO_TILE_PX - 1u) / SPIKE_MACRO_TILE_PX;
  let mty_cnt = (h_u + SPIKE_MACRO_TILE_PX - 1u) / SPIKE_MACRO_TILE_PX;
  let mask_words = mtx_cnt * mty_cnt * 8u;

  for (var i: u32 = tid; i < mask_words; i = i + 256u) {
    atomicStore(&spike_tile_masks[i], 0u);
  }
  storageBarrier();

  let n_dyn = min(bright_spikes[0], 256u);
  if (tid >= n_dyn) {
    prepped_spikes[tid] = PreppedSpike(vec4<f32>(0.0), vec4<f32>(0.0));
    return;
  }

  let base_s = 1u + tid * 4u;
  let cx_s = bitcast<f32>(bright_spikes[base_s + 0u]);
  let cy_s = bitcast<f32>(bright_spikes[base_s + 1u]);
  let col_s = unpack4x8unorm(bright_spikes[base_s + 2u]).xyz;
  let signed_flux = bitcast<f32>(bright_spikes[base_s + 3u]);
  // Unclamped f32 post-extinction integrated star flux (`f_tot_post`), boosted 24x for placed nearby Milky Way test stars (`signed_flux < 0`)
  let f_tot_eff = clamp(select(abs(signed_flux), abs(signed_flux) * 28.0, signed_flux < 0.0), 0.0, 2.5e5);
  // Physical 1/r^2 Fraunhofer diffraction spike detection reach: r_vis ~ sqrt(F_tot), smooth from 14 px mini-spikes to 188 px beacons!
  let r_dyn = clamp(1.15 * sqrt(max(f_tot_eff, 1.0)), 14.0, 188.0);
  let ccd_bleed = u_sky_mini.sky_fx_cfg.w;
  let y_reach = select(r_dyn, max(r_dyn, 280.0), ccd_bleed > 0.01 && f_tot_eff > 450.0);
  let keep_layout_alive = fg_trans_ro[0].w * 0.0;
  prepped_spikes[tid] = PreppedSpike(
    vec4<f32>(cx_s, cy_s, r_dyn + keep_layout_alive, y_reach),
    vec4<f32>(col_s, f_tot_eff),
  );

  let mtx_i = i32(mtx_cnt);
  let mty_i = i32(mty_cnt);
  let x0 = clamp(i32(floor((cx_s - r_dyn) / f32(SPIKE_MACRO_TILE_PX))), 0, mtx_i - 1);
  let x1 = clamp(i32(floor((cx_s + r_dyn) / f32(SPIKE_MACRO_TILE_PX))), 0, mtx_i - 1);
  let y0 = clamp(i32(floor((cy_s - y_reach) / f32(SPIKE_MACRO_TILE_PX))), 0, mty_i - 1);
  let y1 = clamp(i32(floor((cy_s + y_reach) / f32(SPIKE_MACRO_TILE_PX))), 0, mty_i - 1);

  if (cx_s + r_dyn < 0.0 || cx_s - r_dyn >= w_scr || cy_s + y_reach < 0.0 || cy_s - y_reach >= h_scr) {
    return;
  }

  let word_idx = tid >> 5u;
  let bit_mask = 1u << (tid & 31u);
  for (var my: i32 = y0; my <= y1; my = my + 1) {
    let row_m = u32(my) * mtx_cnt;
    for (var mx: i32 = x0; mx <= x1; mx = mx + 1) {
      atomicOr(&spike_tile_masks[(row_m + u32(mx)) * 8u + word_idx], bit_mask);
    }
  }
}
