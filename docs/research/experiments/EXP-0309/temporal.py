"""Extend EXP-0301's identical geometry analysis with stepwise persistence metrics."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from measure_exp0301 import measure


def persistence(series, predicate):
    first=None
    persistent=None
    for i,row in enumerate(series):
        if predicate(row["fraction"]):
            if first is None:
                first=row
            if all(predicate(q["fraction"]) for q in series[i:]):
                persistent={"at":row,"preceding":series[i-1] if i else None}
                break
    return {"first":first,"persistent":persistent}


def guards(row, select):
    selected=[p["tracer"] for p in row["packed"] if select(row["gasState"][p["tracer"]][0])]
    tuples=[row["guardState"][i] for i in selected]
    keys=("shock_ge_0p16","seglen_ge_limit","stretch_ge_1p5","tidal_dwarf")
    patterns=Counter("+".join(k for k,t in zip(keys,flags) if t) or "none" for flags in tuples)
    return {"selected":len(selected),
            "any_disabled":sum(any(t) for t in tuples),
            "by_parent_guard":{k:sum(t[i] for t in tuples) for i,k in enumerate(keys)},
            "overlap_patterns":dict(patterns)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("capture",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    design=json.loads(Path("design.json").read_text())
    pinned=json.loads(Path("evidence/exp0301-measurements.json").read_text())
    earlier={(a["seed"],a["stored_step"]):a for a in pinned
              if a["seed"] in (design["wet"]["seed"],design["dry"]["seed"])}
    series={"wet":[],"dry":[]}
    with args.capture.open() as src:
        for line in src:
            raw=json.loads(line)
            result=measure(raw)
            endpoint=(result["seed"],result["stored_step"])
            if endpoint in earlier and result!=earlier[endpoint]:
                raise AssertionError("Archived EXP-0301 geometry measurement mismatch")
            row={"measurement":result,"stored_time_residual":raw["storedTimeResidual"],
                 "max_core_roundoff":raw["maxCoreRoundoff"],
                 "guards":{"all":guards(raw,lambda _host:True),
                           "hosts":[guards(raw,lambda host,g=g:host==g) for g in (0,1)]}}
            c=result["counts"]
            if c["gasFed"]:
                assert row["guards"]["all"]["any_disabled"] <= c["gasFed"]-c["moved"]
            series["wet" if raw["seed"]==design["wet"]["seed"] else "dry"].append(row)
    for group in ("wet","dry"):
        observed=[r["measurement"]["stored_step"] for r in series[group]]
        assert observed==design[group]["steps"],observed
    wet=[r["measurement"] for r in series["wet"]]
    whole=[dict(step=r["stored_step"],time=r["time"],count=r["counts"]["moved"],
                denominator=r["counts"]["gasFed"],fraction=r["counts"]["moved"]/r["counts"]["gasFed"])
           for r in wet]
    sequences={"whole":whole}
    for host in (0,1):
        for name in ("all","inner_two","innermost"):
            tracks=[]
            for r in wet:
                section=r["hosts"][host][name]
                n=section["n"]
                moved=section["moved"]
                tracks.append(dict(step=r["stored_step"],time=r["time"],count=moved,denominator=n,fraction=moved/n))
            sequences[f"host{host}_{name}"]=tracks
    features={name:{"persistent_small":persistence(q,lambda u:u<design["threshold"]),
                    "persistent_exact_no_op":persistence(q,lambda u:u==0)} for name,q in sequences.items()}
    out={"series":series,"cessation":features,
         "summary":{"wet_rows":len(wet),"dry_rows":len(series["dry"]),
                    "nonzero_reconstruction_residuals":[{"stored_step":r["measurement"]["stored_step"],
                    "absolute_residual":abs(r["stored_time_residual"])}
                    for r in series["wet"] if r["stored_time_residual"]],
                    "max_core_roundoff":max(r["max_core_roundoff"] for r in series["wet"])}}
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
