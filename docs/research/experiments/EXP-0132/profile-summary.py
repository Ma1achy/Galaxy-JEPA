"""Read broad and refined diagnostics and emit compact archival statistics."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
first=json.loads((root/'first-sweep.json').read_text())
refined=json.loads((root/'report.json').read_text())
s={}
for k in refined["cases"][0]["formats"]:
    by_root=[x["formats"][k] for x in refined["cases"]]
    views=[y for x in by_root for y in x["views"]]
    def max_val(group,key):
        return max(abs(v) for a in views for v in a[group][key])
    s[k]={
      "worst_map_l1":max_val("candidate_map","map_l1"),
      "worst_map_gradient_l1":max_val("candidate_map","map_gradient_l1"),
      "worst_single_pixel_blurred_map_l1":max_val("candidate_map","map_1_pixel_smoothed_l1"),
      "worst_map_band_flux_bias":max_val("candidate_map","band_flux_bias"),
      "worst_pencil_ray_l1":max_val("candidate_ray","ray_l1"),
      "worst_pencil_band_flux_bias":max_val("candidate_ray","band_flux_bias"),
      "worst_integrated_subpixel_resample_l1":max(max((x["subpixel_8_to_16"] or x["subpixel_4_to_8"])["map_l1"]) for x in views),
      "p95_crossed_cells_worst":max(x["cell_accesses"]["p95"] for x in views),
      "minimum_mean_crossed_cells":min(x["cell_accesses"]["mean"] for x in views),
      "maximum_mean_crossed_cells":max(x["cell_accesses"]["mean"] for x in views),
      "maximum_mean_nonempty_cells":max(x["cell_accesses"]["mean_nonempty"] for x in views),
      "worst_sparse_8_cube_bytes_including_32bit_index":max(x["volume"]["sparse_8_cube_bytes_including_32bit_index"] for x in by_root),
      "dense_rg16_bytes":by_root[0]["volume"]["dense_rg16_bytes"],
      "worst_raw_cell_integral_fraction_before_normalization":max(abs(v) for x in by_root for v in x["volume"]["raw_intrinsic_flux_error"]),
      "min_det_subpixel_count":min(x["final_subpixels_per_side"] for x in views),
      "max_det_subpixel_count":max(x["final_subpixels_per_side"] for x in views),
    }
raw={}
for name in ('quick.json','first-sweep.json','first-maps.npz','report.json','refined-maps.npz'):
    path=root/name
    raw[name]={'sha256':sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
out={
    "pinned_head":first["source_head"],"scenes": [(x["source_seed"], x["dimensionless_scale"]) for x in first["cases"]],
    "directions": [x["direction"] for x in refined["cases"][0]["formats"]["64_s8"]["views"]],
    "first_volume_scramble_power":first["map_sobol_volume_sample_power_per_scramble"],
    "initial_reference_map_split_l1":max(x for c in first["cases"] for row in c["reference_map_scramble_comparison"] for x in row["map_l1"]),
    "refined_volume_scramble_power":refined["reference_qmc_power"],
    "refined_reference_map_split_l1":max(x for c in refined["cases"] for row in c["reference_map_split"] for x in row["map_l1"]),
    "reference_pencil_ray_max_l1":max(x for c in first["cases"] for row in c["reference_ray_convergence"] for x in row["ray_l1"]),
    "reference_pencil_ray_max_abs_flux_bias":max(abs(x) for c in first["cases"] for row in c["reference_ray_convergence"] for x in row["band_flux_bias"]),
    "initial_low_subpixel_grid":first["format_summary"],
    "refined_cell_averages":s,
    "raw_artifacts":raw,
}
print(json.dumps(out,indent=2,allow_nan=False))
