"""Compact frozen-threshold held results for audit."""
import json
from pathlib import Path

import numpy as np

base=Path(__file__).resolve().parent
j=json.loads((base/"report.json").read_text())
held=j["held"]

def evidence(errors,work=None):
    result={"median_pct":100*float(np.median(errors)),"worst_pct":100*max(errors),
            "within_1pct":sum(x<=.01 for x in errors),"held_total":len(errors)}
    if work is not None:
        result["owner_node_operation_ratio_min_median_max"]=[min(work),float(np.median(work)),max(work)]
    return result

sparse={}
for k in held[0]["sparse"]:
    sparse[k]=evidence([r["sparse"][k]["roi_l1"] for r in held],
                        [r["sparse"][k]["conditional_pair_pixel_nodes"]/r["direct_full_five_conditional_pair_pixel_nodes"] for r in held])
prefix={}
for k in held[0]["coarse_shared_prefix"]:
    prefix[k]=evidence([r["coarse_shared_prefix"][k]["roi_l1"] for r in held],
                       [r["coarse_shared_prefix"][k]["atlas_screen_column_evaluations"]/r["direct_full_five_conditional_pair_pixel_nodes"] for r in held])
print(json.dumps({"calibration_choice":j["frozen_new_score"],"calibration_scores":j["calibration_worst_score_L1_at_same_cap"],
                  "paired_held_scenes":len(set(r["case"] for r in held)),
                  "held_owner_cardinalities":sorted(set(r["opacity_owners"] for r in held)),
                  "calibration_without_held_fitting":True,"sparse":sparse,
                  "prefix":prefix,"centre":evidence([r["centre_roi_l1"] for r in held]),
                  "direct_full_five":evidence([r["direct_full_five_roi_l1"] for r in held]),
                  "maximum_relative_oracle_convergence":max(r["oracle_relative_L1_96_to_160"] for r in held),
                  "max_abs_covariance_column_check":max(r["finite_column_crosscheck_abs_error"] for r in held)},indent=2))
