import argparse
from collections import Counter
import ctypes
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import struct
import sys

p=argparse.ArgumentParser()
p.add_argument("packet",type=Path)
p.add_argument("failed_capture",type=Path)
args=p.parse_args()
sys.path.insert(0,str(args.packet))
from abi import TERMINAL, parse_observation, parse_plan

fmaf=ctypes.CDLL(None).fmaf
fmaf.restype=ctypes.c_float
fmaf.argtypes=[ctypes.c_float]*3
f32=lambda x:struct.unpack("<f",struct.pack("<f",x))[0]
word=lambda x:struct.unpack("<I",struct.pack("<f",x))[0]
digest=lambda x:sha256(x).hexdigest()

report=json.loads((args.failed_capture/"result.json").read_text())
assert not report["runnerComplete"] and not report["errors"]
coarse,=report["contexts"]
assert coarse["side"]==448
data={}
for phase,info in coarse["phases"].items():
    data[phase]={}
    for key,record in info["files"].items():
        body=(args.failed_capture/record["file"]).read_bytes()
        assert len(body)==record["bytes"] and digest(body)==record["sha256"]
        data[phase][key]=body

stock=data["before"]["stockTerminal"]
observed=data["first"]["terminal"]
assert stock!=observed
plan=parse_plan((args.packet/"plans/plan-448.u32").read_bytes(),data["before"]["census"])
position=0
native={}
for tile in plan.tiles:
    native[tile.index]=data["before"]["membership"][position:position+4*tile.count]
    position+=4*tile.count
assert position==len(data["before"]["membership"])
try:
    parse_observation(plan,data["first"]["events"],observed,stock,native)
except ValueError as e:
    strict_gate=str(e)
else:
    raise AssertionError("Strict gate unexpectedly passes")
parsed=parse_observation(plan,data["first"]["events"],observed,observed,native)

rays=[]
sums=Counter()
variants={name:{comparison:Counter() for comparison in ("stock","detached")}
          for name in ("sums_of_delivered_words_f32","fmaf_of_incoming_and_local_words","real_sum_of_delivered_words")}
for index,(ray,entries) in enumerate(zip(plan.rays,parsed)):
    stock_row=TERMINAL.unpack_from(stock,32*index)
    trace_row=TERMINAL.unpack_from(observed,32*index)
    deltas=[word(h)-word(l) for l,h in zip(stock_row,trace_row)]
    sums.update(abs(x) for x in deltas[:3] if x)
    values={key:[] for key in variants}
    for band in range(3):
        accumulator=0.
        fused=0.
        for _,event in entries:
            accumulator=f32(accumulator+event.delivered[band])
            fused=fmaf(event.incoming[band],event.interior[band],fused)
        values["sums_of_delivered_words_f32"].append(accumulator)
        values["fmaf_of_incoming_and_local_words"].append(fused)
        values["real_sum_of_delivered_words"].append(f32(fsum(e.delivered[band] for _,e in entries)))
        for key,stats in variants.items():
            computed=word(values[key][band])
            for comparison,target in (("stock",stock_row[band]),("detached",trace_row[band])):
                stats[comparison][abs(computed-word(target))]+=1
    rays.append({"xy":[ray.x,ray.y],"stock_terminal":stock_row,"detached_terminal":trace_row,
        "detached_minus_stock_words":deltas,"state_counts":dict(Counter(e.flags&15 for _,e in entries)),
        "visited_rows":len(entries),"terminated_suffix_rows":ray.count-len(entries),
        "f32_replays":values})
out={"source_receipt_sha256":digest((args.failed_capture/"result.json").read_bytes()),
     "strict_gate_error":strict_gate,"native_acceptance":False,"detached_self_closure_rays":len(parsed),
     "before_after_sha256_equal":{key:data["before"][key]==body for key,body in data["after"].items()},
     "turbulence_sha256_equal":coarse["phases"]["before"]["receipt"]["noiseSha256"]==coarse["phases"]["after"]["noiseSha256"],
     "repeat_identical":{key:body==data["second"][key] for key,body in data["first"].items()},
     "canary_bytes_unchanged":{key:body==bytes([0xa5])*len(body) for key,body in data["canary"].items()},
     "changed_rays":sum(any(row["detached_minus_stock_words"]) for row in rays),
     "rgb_ulp_differences":dict(sums),"non_rgb_equal_words":sum(x==0 for row in rays for x in row["detached_minus_stock_words"][3:]),
     "max_abs_rgb":max(abs(t-s) for row in rays for t,s in zip(row["detached_terminal"][:3],row["stock_terminal"][:3])),
     "max_rel_rgb":max(abs(t-s)/abs(s) for row in rays for t,s in zip(row["detached_terminal"][:3],row["stock_terminal"][:3])),
     "cpu_accumulation_delta_ulp_histograms":variants,
     "rays":rays}
# Look for a single whole-cohort branch-specific contraction model.
branches=lambda e: (e.flags&15,e.delta_tau>0)
axes=sorted({branches(e) for entries in parsed for _,e in entries if any(e.delivered)})
models=[]
for mask in range(1<<len(axes)):
    fused_cases={key for bit,key in enumerate(axes) if mask&(1<<bit)}
    cases=Counter()
    for i,entries in enumerate(parsed):
        target=TERMINAL.unpack_from(stock,32*i)
        a=[0.,0.,0.]
        for _,e in entries:
            if branches(e) in fused_cases:
                for j in range(3):
                    a[j]=fmaf(e.incoming[j],e.interior[j],a[j])
            else:
                for j in range(3):
                    a[j]=f32(a[j]+e.delivered[j])
        for j in range(3):
            cases[abs(word(a[j])-word(target[j]))]+=1
    models.append((sum(k*v for k,v in cases.items()),-cases[0],sorted(fused_cases),dict(cases)))
out["branch_contraction_fit"]={"tested_models":len(models),"axes":axes,"best_five":sorted(models)[:5]}
# Reconstruct a scalar for rank terms whose published shader formula is flux * scalar.
# Only accept an exact re-multiplication of all three event RGB words.
projection_ids=struct.iter_unpack("<I",data["before"]["projectedSlots"])
flux={slot:struct.unpack_from("<3f",data["before"]["projected"],i*80+64)
      for i,(slot,) in enumerate(projection_ids)}
def candidates(event,rgb):
    if not any(event.interior):
        return ()
    center=word(event.interior[max(range(3),key=lambda j:abs(rgb[j]))] / max(rgb,key=abs))
    values=(struct.unpack("<f",struct.pack("<I",u))[0] for u in range(max(0,center-3),center+4))
    return tuple(v for v in values if all(word(f32(flux*v))==word(target)
            for flux,target in zip(rgb,event.interior)))
modes=(lambda tr,fl,sv,a:fmaf(f32(tr*fl),sv,a),
       lambda tr,fl,sv,a:fmaf(fl,f32(tr*sv),a),
       lambda tr,fl,sv,a:fmaf(tr,f32(fl*sv),a))
recovered=[[(e.flags&15, e, flux[w&0x7ffff], candidates(e,flux[w&0x7ffff]) if (e.flags&15) in (6,7) else ())
    for w,e in entries] for entries in parsed]
fits=[]
for model0 in (-1,0,1,2):
    for model1 in (-1,0,1,2):
        for side in (0,-1):
            counts=Counter()
            for i,entries in enumerate(recovered):
                a=[0.,0.,0.]
                for state,e,fl,sv in entries:
                    mode=model0 if state==6 else model1
                    for b in range(3):
                        if mode>=0 and sv:
                            a[b]=modes[mode](e.incoming[b],fl[b],sv[side],a[b])
                        else:
                            a[b]=f32(a[b]+e.delivered[b])
                target=TERMINAL.unpack_from(stock,32*i)
                counts.update(abs(word(target[b])-word(a[b])) for b in range(3))
            fits.append((sum(k*v for k,v in counts.items()),-counts[0],model0,model1,side,dict(counts)))
out["scalar_contraction_fit"]={
    "modes":["fma(rounded_incoming_times_flux, scalar, accumulator)",
             "fma(flux, rounded_incoming_times_scalar, accumulator)",
             "fma(incoming, rounded_flux_times_scalar, accumulator)"],
    "exact_candidate_counts":[(state,dict(Counter(len(sv) for row in recovered for tag,e,fl,sv in row
       if tag==state and any(e.interior)))) for state in (6,7)],
    "best_five":sorted(fits)[:5]}
out["event_arithmetic_summary"]={
    "total_rows":plan.event_count,
    "visited_rows":sum(len(row) for row in parsed),
    "positive_tau_events":sum(e.delta_tau>0 for row in parsed for _,e in row),
    "positive_tau_and_nonzero_delivery":sum(e.delta_tau>0 and any(e.delivered) for row in parsed for _,e in row),
    "negative_delivery_words":sum(x<0 for row in parsed for _,e in row for x in e.delivered),
}
out["global_signed_residual_over_absolute"]={}
for key,terminal_buf in (("stock",stock),("detached",observed)):
    out["global_signed_residual_over_absolute"][key]=[
        fsum(abs(fsum(e.delivered[b] for _,e in row)-TERMINAL.unpack_from(terminal_buf,i*32)[b])
             for i,row in enumerate(parsed))/fsum(abs(e.delivered[b]) for row in parsed for _,e in row)
        for b in range(3)]
print(json.dumps(out,indent=2,allow_nan=False))
