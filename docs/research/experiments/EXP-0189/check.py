"""Apply the frozen EXP-0189 criteria to the full report."""
from pathlib import Path
import json
import sys

root=Path(__file__).resolve().parent
data=json.loads((root/"report.json").read_text())
gates={}
failures=[]
for beam in (200,220):
    summary=data[str(beam)]["summary"]
    status={}
    for case,modes in summary.items():
        clean,noisy=modes["clean"],modes["noisy"]
        if case in ("left","right"):
            status[case]=(clean["attached"]==1 and noisy["attached"]>=.9*noisy["total"])
        elif case in ("primary","reversal","bright_knots"):
            status[case]=(clean["primary_traced"]==1 and noisy["primary_traced"]>=.9*noisy["total"])
        elif case in ("detached","knot_chain","shoulder"):
            status[case]=(clean["attached"]==0 and noisy["attached"]<=.05*noisy["total"])
        elif case == "child_mask":
            status[case]=all(r["child_traced"]==0 and r["primary_traced"]==r["total"]
                             for r in modes.values())
        elif case == "primary_mask":
            status[case]=all(r["primary_traced"]==0 for r in modes.values())
        if case in ("left","right","primary","reversal","bright_knots"):
            positive_morphology_errors = (v for r in modes.values() for k,v in r.items()
                if k.startswith("maximum_") and v is not None)
            status[f"{case}_path_error"]=all(v<=.75 for v in positive_morphology_errors)
    gates[str(beam)]=status
    failures.extend((beam,name) for name,valid in status.items() if not valid)
answer={"verdict":"failed" if failures else "passed","gates":gates,"failures":failures}
(root/"gates.json").write_text(json.dumps(answer,indent=2)+"\n")
print(json.dumps(answer,indent=2))
sys.exit(bool(failures))
