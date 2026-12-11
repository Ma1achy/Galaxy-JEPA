"""Check fixed held-out decision and control bookkeeping for EXP-0199."""
from pathlib import Path
import json

p=Path.cwd()
r=json.loads((p/"report.json").read_text())
m=json.loads((p/"patch-manifest.json").read_text())
s=json.loads((p/"outcomes-by-split.json").read_text())
assert len(r["rows"]) == 30*sum(map(len,m["selected"].values()))
assert r["maximum_pre_psf_column_flux_error_before_explicit_compact_addition"] < 1e-12
for split,patch_count in (("development_patch",3),("held_out_patch",3)):
    for key,counts in s[split].items():
        assert sum(counts.values()) == 30*patch_count, (split,key)
held=s["held_out_patch"]
g,l=held["global"],held["local"]
pass_gate=(l.get("true_positive",0)>g.get("true_positive",0)
           and l.get("false_attachment",0)<=g.get("false_attachment",0)
           and l.get("correct_abstention",0)>=g.get("correct_abstention",0))
out={"disposition":"supported" if pass_gate else "rejected",
     "held_out_local_advantage":pass_gate, "paired_trials":len(r["rows"]),
     "development_spatial_patches":3,"reserved_spatial_patches":3}
(p/"decision.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out))
