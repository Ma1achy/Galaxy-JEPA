"""Build compact accuracy, coverage, and layout summaries from the fixed cases."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
data=json.loads((root/'report.json').read_text())
cs=data["cases"]
def range_of(values):
    return [float(min(values)),float(max(values))]
keys=cs[0]["adaptive"]
summary={}
for mode in keys:
    rows=[c["adaptive"][mode] for c in cs]
    views=[v for r in rows for v in r["views"]]
    def worst(target,metric):
        return max(abs(x) for v in views for x in v[target][metric])
    sizes=[r["layout"]["encoded_bytes"] for r in rows]
    spare=[c["original_0132_sparse_layout"]["sparse_8_cube_bytes_including_32bit_index"] for c in cs]
    counts=[v["mean_actual_leaf_visits"] for v in views]
    baseline=[v["mean_fine_cells_crossed"] for c in cs for v in c["finest"]]
    only_zero=[v["mean_actual_leaf_visits"] for c in cs for v in c["adaptive"]["zero_only"]["views"]]
    summary[mode]={
        "storage_bytes_by_root":sizes,"reference_sparse_brick_bytes_by_root":spare,
        "encoded_storage_fraction_of_sparse_bricks_by_root":[a/b for a,b in zip(sizes,spare)],
        "mean_leaf_visits_range":range_of(counts),
        "mean_payload_loads_range":range_of([v["mean_nonzero_payload_loads"] for v in views]),
        "mean_visits_fraction_vs_dense":range_of([a/b for a,b in zip(counts,baseline)]),
        "mean_visits_fraction_vs_lossless":range_of([a/b for a,b in zip(counts,only_zero)]),
        "p95_actual_leaf_visits_worst":max(v["p95_actual_leaf_visits"] for v in views),
        "worst_map_l1":worst("map","map_l1"),
        "worst_gradient_l1":worst("map","map_gradient_l1"),
        "worst_pencil_l1":worst("ray","ray_l1"),
        "worst_pencil_flux_bias":worst("ray","band_flux_bias"),
        "worst_map_l1_vs_finest":worst("map_vs_finest","map_l1"),
        "worst_pencil_l1_vs_finest":worst("ray_vs_finest","ray_l1"),
        "passes_10_percent_both_original_screens":worst("map","map_l1")<0.10 and worst("ray","ray_l1")<0.10,
        "max_exact_trace_discrepancy":max(v["trace_dense_expansion_max_error"] for v in views),
        "max_subpixel_change":max((y for v in views for y in (v["subpixel"] or {"map_l1":[0]})["map_l1"])),
        "allocated_error_budget":rows[0]["coarsening"]["allocated_error_budget"],
        "local_relative_l1_cap":rows[0]["coarsening"]["local_relative_l1_cap"],
        "realized_replacement_integral_l1_range":range_of([x for r in rows for x in r["coarsening"]["actual_band_integral_l1_after_f16"]]),
        "positive_leaves_by_root":[r["layout"]["nonzero_leaves"] for r in rows],
        "mixed_nodes_by_root":[r["layout"]["nonempty_internal_nodes"] for r in rows],
    }
print(json.dumps({"head":data["source_head"],"refs_replayed_exactly":all(x["original_0132_exact_replay"] for x in cs),
                  "seeds":[x["seed"] for x in cs], "screen":summary,
                  "raw_artifact_hashes":{f:sha256((root/f).read_bytes()).hexdigest()
                                         for f in ("exp0132-reference.json","report.json","maps.npz")}},
                 indent=2,allow_nan=False))
