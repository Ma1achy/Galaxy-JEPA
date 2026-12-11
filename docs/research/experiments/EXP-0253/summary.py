"""Compact quality, byte and traversal witness tables."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
j=json.loads((root/"report.json").read_text())
rows=j["witness_rows"]
scenes={}
formats=list(rows[0]["layouts"])
for case in dict.fromkeys(r["case"] for r in rows):
    local=[r for r in rows if r["case"]==case]
    cases={}
    for fmt in formats:
        data=[q["layouts"][fmt] for q in local]
        query=[t["query_operations"] for t in data]
        cases[fmt]={"max_error_pct_exact160":100*max(r["quality"][fmt]["to_exact160"] for r in local),
                    "max_error_pct_exact5":100*max(r["quality"][fmt]["to_exact5"] for r in local),
                    "max_bytes":max(t["serialized_bytes_total"] for t in data),
                    "max_resident_tiles":max(t["resident_tiles"] for t in data),
                    "max_fallback_tiles":max(t["fallback_tiles"] for t in data),
                    "max_build_owner_evaluations":max(t["prefix_build_finite_owner_node_evaluations"] for t in data),
                    "max_bound_owner_evaluations":max(t["owner_tile_bound_evaluations"] for t in data),
                    "max_fallback_owner_evaluations":max(t["exact_fallback_owner_evaluations"] for t in query),
                    "max_prefix_u32_reads":max(t["f32_or_paired_half_prefix_word_reads"] for t in query),
                    "max_binary_comparisons_shared":max(t["shared_depth_search_comparisons"] for t in query)}
    scenes[case]={"reference_five_max_error_pct":100*max(r["quality"]["exact_five"]["to_exact160"] for r in local),
                  "direct_exact_five_owner_operations":local[0]["full_direct_five_owner_evaluations"],
                  "active_native_sky_pixels":local[0]["illuminated_pixels"],"formats":cases}
print(json.dumps({"held_geometric_configurations":len(rows),
                  "held_passing_exact160_by_format":{fmt:sum(r["quality"][fmt]["to_exact160"]<.01 for r in rows) for fmt in formats},
                  "f32_half_max_relative_L1":{f:max(q["f32_half_storage_differences"][f] for q in rows)
                                               for f in rows[0]["f32_half_storage_differences"]},
                  "max_dropped_tau_bound":max(t["maximum_conservative_dropped_tau"] for r in rows for t in r["layouts"].values()),
                  "max_96_160_roi_L1":max(r["exact96_to_exact160_roi_L1"] for r in rows),"cases":scenes},indent=2))
