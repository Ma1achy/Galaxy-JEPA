"""Derive a readonly stock traversal trace and its independent inverse replay."""
from pathlib import Path
import hashlib
import json

base=Path(__file__).parent
directory=base/'control/web/src/shaders/photometric'
common=(directory/'splat-types.wgsl').read_text()
stock=(directory/'tile-prefix-scatter.wgsl').read_text()
cull=(directory/'tile-cull-count.wgsl').read_text()
assert 'let sample_id = select(idx, seed_id, prov >= 2u);' in cull
assert 'let prov = (pop_u >> 12u) & 3u;' in cull
start=stock.index('@compute @workgroup_size(64)\nfn scatter_tiles(')
end=stock.index('// Single-workgroup post-raster pass',start)
original=stock[start:end]
literal=original


def change(s,b,a):
    assert s.count(b)==1,b
    return s.replace(b,a)


literal=change(literal,'fn scatter_tiles(','fn collect_stock_traversal(')
literal=change(literal,'''  let idx = gid.x;
  if (idx >= obs.counts_pad.x) {
    return;
  }''','''  if (gid.x >= obs.counts_pad.x) {
    return;
  }
  let idx = select(gid.x, obs.counts_pad.x - 1u - gid.x, settings.z != 0u);''')
literal=change(literal,'      let cap = tile_caps[t];','''      let out_tile = select(select(2u, 1u, t == settings.y), 0u, t == settings.x);
      if (out_tile > 1u) {
        continue;
      }
      // The stock sort has already packed retained count into the high bits.
      let cap = tile_caps[t] & TILE_CAPACITY_MASK;''')
literal=change(literal,'''      let slot = atomicAdd(&tile_cursors[t], 1u);
      if (slot < cap) {
        tile_entries[tile_offsets[t] + slot] = pack_tile_entry(fixed_depth13, idx);
      }''','''      emit_record(out_tile, idx, fixed_depth13, q16_unif, prio_tag);''')

declarations='''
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

'''

inverse='''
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
'''
shader=common+'\n'+declarations+literal+inverse
(base/'collector.wgsl').write_text(shader)
(base/'stock-scatter-extract.wgsl').write_text(original)
(base/'provenance.json').write_text(json.dumps({
    'stock_scatter_sha256':hashlib.sha256(stock.encode()).hexdigest(),
    'stock_cull_sha256':hashlib.sha256(cull.encode()).hexdigest(),
    'common_shader_sha256':hashlib.sha256(common.encode()).hexdigest(),
    'collector_sha256':hashlib.sha256(shader.encode()).hexdigest(),
    'target_frame':9,'target_tiles':[4020,4019],'max_records_per_tile':4096,
    'readonly_stock_buffers':['obs','tile_bounds','tile_counts','tile_caps','base_splats'],
},indent=2)+'\n')
