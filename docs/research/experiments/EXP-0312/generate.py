"""Generate a pinned, reversible detached derivative of Galaxy Splat Pass 5."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = {
    "tile-radiative-raster.wgsl": "b2d4a21147137717f3df9416d964140032adc8959d32caa01838d65c8e6f99c8",
    "splat-types.wgsl": "e70a290985207f02cb26e76b3d16cf1891cae45eae6dba408182acc51e7d24c7",
}


def checked(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PINS[path.name]:
        raise ValueError(f"Pinned shader hash mismatch: {path}")
    return raw.decode("utf-8")


def edits(helper):
    return [
        (
            "@group(0) @binding(6) var<storage, read_write> fg_trans: array<vec4<f32>>;",
            "@group(0) @binding(6) var<storage, read_write> fg_trans: array<WitnessEvent>;\n\n" + helper.strip(),
        ),
        (
            "  @builtin(workgroup_id) wid: vec3<u32>,",
            "  @builtin(workgroup_id) dispatch_wid: vec3<u32>,",
        ),
        (
            """  let tid = lid.y * 16u + lid.x;
  let tiles_x =""",
            """  let tid = lid.y * 16u + lid.x;
  if (tid == 0u) {
    witness_valid = select(0u, 1u, validate_witness());
  }
  if (workgroupUniformLoad(&witness_valid) == 0u ||
      dispatch_wid.x >= witness.grid.z || dispatch_wid.y != 0u || dispatch_wid.z != 0u) {
    return;
  }
  let dispatch_tile = witness.tiles[dispatch_wid.x * 2u];
  let wid = vec3<u32>(dispatch_tile.xy, 0u);
  var witness_ray_index = WITNESS_NONE;
  for (var r=dispatch_tile.z; r<dispatch_tile.z+dispatch_tile.w; r++) {
    if (witness.rays[r].x == tid) {
      witness_ray_index = r;
    }
  }
  let tiles_x =""",
        ),
        (
            """              accum_rgb = accum_rgb + trans_rgb * (fq_s.xyz * (env_s * s_mult));
              overdraw = overdraw + 1.0;
            }""",
            """              accum_rgb = accum_rgb + trans_rgb * (fq_s.xyz * (env_s * s_mult));
              let witness_source = fq_s.xyz * (env_s * s_mult);
              witness_event(witness_ray_index, base+k, WITNESS_POINT, r2_px, fq_s.w, 0.0,
                witness_source, witness_source, trans_rgb*witness_source, trans_rgb);
              overdraw = overdraw + 1.0;
            } else {
              witness_reject(witness_ray_index, base+k, WITNESS_POINT_REJECT, r2_px, fq_s.w, trans_rgb);
            }""",
        ),
        (
            """        if (px_i < p_xmin || px_i > p_xmax || py_qtr < p_ymin4 || py_qtr > p_ymax4) {
          continue;""",
            """        if (px_i < p_xmin || px_i > p_xmax || py_qtr < p_ymin4 || py_qtr > p_ymax4) {
          witness_reject(witness_ray_index, base+k, WITNESS_AABB_REJECT, 0.0, 0.0, trans_rgb);
          continue;""",
        ),
        (
            """              accum_rgb = accum_rgb + trans_rgb * (flux_k * (chord_emit * g_s));
            }
            continue;""",
            """              accum_rgb = accum_rgb + trans_rgb * (flux_k * (chord_emit * g_s));
              let witness_source = flux_k * (chord_emit * g_s);
              witness_event(witness_ray_index, base+k, WITNESS_FAST, q_perp, q_max_k, 0.0,
                witness_source, witness_source, trans_rgb*witness_source, trans_rgb);
            } else {
              let clear_gate = select(0u, WITNESS_CLEAR_GATE, max_flux_k*chord_emit > 2.5e-5);
              witness_reject(witness_ray_index, base+k, WITNESS_FAST_REJECT|clear_gate,
                q_perp, q_max_k, trans_rgb);
            }
            continue;""",
        ),
        (
            """            if (max_tr * peak_f_pix < 2.2e-5 && max_tr * peak_t_pix < 3.5e-4) {
              continue;""",
            """            if (max_tr * peak_f_pix < 2.2e-5 && max_tr * peak_t_pix < 3.5e-4) {
              let clear_gate = select(0u, WITNESS_CLEAR_GATE, !(peak_f_pix < 2.2e-5 && peak_t_pix < 3.5e-4));
              witness_reject(witness_ray_index, base+k, WITNESS_VOLUME_REJECT|clear_gate,
                q_perp, q_max_k, trans_rgb);
              continue;""",
        ),
        (
            "            var acc_emit_tint = vec3<f32>(1.0);",
            "            var witness_untreated_tint = vec3<f32>(1.0);\n            var acc_emit_tint = vec3<f32>(1.0);",
        ),
        (
            """              acc_emit_tint = vec3<f32>(fil);
              acc_m_tau = fil;""",
            """              acc_emit_tint = vec3<f32>(fil);
              witness_untreated_tint = acc_emit_tint;
              acc_m_tau = fil;""",
        ),
        (
            """              acc_emit_tint = emit_tint * hii_v.x;
              acc_m_tau = hii_v.y;""",
            """              acc_emit_tint = emit_tint * hii_v.x;
              witness_untreated_tint = acc_emit_tint;
              acc_m_tau = hii_v.y;""",
        ),
        (
            """              acc_emit_tint = vec3<f32>(fil_agn);
              acc_m_tau = fil_agn;""",
            """              acc_emit_tint = vec3<f32>(fil_agn);
              witness_untreated_tint = acc_emit_tint;
              acc_m_tau = fil_agn;""",
        ),
        (
            """            let dtau_v = clamp(peak_t_pix * acc_m_tau, 0.0, 18.0);""",
            """            let witness_source = select(flux_k * witness_untreated_tint * (chord_emit * g_perp),
              vec3<f32>(0.0), is_scatter_debug);
            let dtau_v = clamp(peak_t_pix * acc_m_tau, 0.0, 18.0);""",
        ),
        (
            """              accum_rgb = accum_rgb + trans_rgb * (cloud_emit_rgb * phi + inscatter_rgb);
              trans_rgb = trans_rgb * tr_step;""",
            """              accum_rgb = accum_rgb + trans_rgb * (cloud_emit_rgb * phi + inscatter_rgb);
              witness_event(witness_ray_index, base+k, WITNESS_VOLUME, q_perp, q_max_k, dtau_v,
                witness_source, cloud_emit_rgb*phi,
                trans_rgb * (cloud_emit_rgb * phi + inscatter_rgb), trans_rgb);
              trans_rgb = trans_rgb * tr_step;""",
        ),
        (
            """              accum_rgb = accum_rgb + trans_rgb * cloud_emit_rgb;
            }""",
            """              accum_rgb = accum_rgb + trans_rgb * cloud_emit_rgb;
              witness_event(witness_ray_index, base+k, WITNESS_VOLUME, q_perp, q_max_k, 0.0,
                witness_source, cloud_emit_rgb, trans_rgb*cloud_emit_rgb, trans_rgb);
            }""",
        ),
        (
            """              if (unres_fade <= 1e-3) {
                continue;""",
            """              if (unres_fade <= 1e-3) {
                witness_reject(witness_ray_index, base+k, WITNESS_CLUSTER_REJECT, q_perp, q_max_k, trans_rgb);
                continue;""",
        ),
        (
            """            accum_rgb = accum_rgb + trans_rgb * emit_rgb * phi;
            trans_rgb = trans_rgb * exp(-min(tau_rgb, vec3<f32>(30.0)));""",
            """            accum_rgb = accum_rgb + trans_rgb * emit_rgb * phi;
            witness_event(witness_ray_index, base+k, WITNESS_GENERIC, q_perp, q_max_k, tau_v,
              emit_rgb, emit_rgb*phi, trans_rgb * emit_rgb * phi, trans_rgb);
            trans_rgb = trans_rgb * exp(-min(tau_rgb, vec3<f32>(30.0)));""",
        ),
        (
            """            accum_rgb = accum_rgb + trans_rgb * emit_rgb;
          }
        }
      }
    }
    workgroupBarrier();""",
            """            accum_rgb = accum_rgb + trans_rgb * emit_rgb;
            witness_event(witness_ray_index, base+k, WITNESS_GENERIC, q_perp, q_max_k, 0.0,
              emit_rgb, emit_rgb, trans_rgb*emit_rgb, trans_rgb);
          }
        } else {
          witness_reject(witness_ray_index, base+k, WITNESS_Q_REJECT, q_perp, q_max_k, trans_rgb);
        }
      }
    }
    workgroupBarrier();""",
        ),
        (
            """  if (inside) {
    let pix_idx = py * w_u + px;
    fg_emission[pix_idx] = vec4<f32>(accum_rgb, accum_tau_v);
    fg_trans[pix_idx] = vec4<f32>(trans_rgb, overdraw);
  }""",
            """  if (inside && witness_ray_index != WITNESS_NONE) {
    fg_emission[2u*witness_ray_index] = vec4<f32>(accum_rgb, accum_tau_v);
    fg_emission[2u*witness_ray_index+1u] = vec4<f32>(trans_rgb, overdraw);
  }""",
        ),
    ]


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Nonunique or missing source anchor: {old[:120]}")
    return text.replace(old, new, 1)


def generate(source):
    raster = checked(source / "tile-radiative-raster.wgsl")
    library = checked(source / "splat-types.wgsl")
    helper = (HERE / "witness.wgsl").read_text()
    operations = edits(helper)
    result = raster
    for old, new in operations:
        result = replace_once(result, old, new)
    reverse = result
    for old, new in reversed(operations):
        reverse = replace_once(reverse, new, old)
    if reverse != raster:
        raise ArithmeticError("The detached derivative cannot restore its exact original")
    return replace_once(result, "// #import ./splat-types.wgsl", library.rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned directory containing original two WGSL sources")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(generate(args.source))


if __name__ == "__main__":
    main()
