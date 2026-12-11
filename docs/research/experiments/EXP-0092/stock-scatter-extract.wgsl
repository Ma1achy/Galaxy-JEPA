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
        tile_entries[tile_offsets[t] + slot] = pack_tile_entry(fixed_depth13, idx);
      }
    }
  }
}
