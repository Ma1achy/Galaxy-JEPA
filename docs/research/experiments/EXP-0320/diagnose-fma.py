"""Offline adjudication of the stopped original and one-line FMA captures."""
import argparse
from collections import Counter, defaultdict
import ctypes
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import struct
import sys

FIELDS=("F814W","F657N","F555W","tau","T_F814W","T_F657N","T_F555W","overdraw")
fmaf=ctypes.CDLL(None).fmaf
fmaf.restype=ctypes.c_float
fmaf.argtypes=[ctypes.c_float]*3
f32=lambda v:struct.unpack("<f",struct.pack("<f",v))[0]
word=lambda v:struct.unpack("<I",struct.pack("<f",v))[0]
floating=lambda v:struct.unpack("<f",struct.pack("<I",v))[0]
digest=lambda x:sha256(x).hexdigest()


def load(capture,packet):
    result=capture/"result.json"
    receipt=json.loads(result.read_bytes())
    output={}
    for ctx in receipt["contexts"]:
        side=ctx["side"]
        data={}
        for phase,info in ctx["phases"].items():
            data[phase]={}
            for name,item in info["files"].items():
                body=(capture/item["file"]).read_bytes()
                assert len(body)==item["bytes"] and digest(body)==item["sha256"], (side,phase,name)
                data[phase][name]=body
        plan=parse_plan((packet/f"plans/plan-{side}.u32").read_bytes(),data["before"]["census"])
        output[side]=(ctx,data,plan)
    return digest(result.read_bytes()),receipt,output


def audit(ctx,data,plan):
    stock=data["before"]["stockTerminal"]
    observed=data["first"]["terminal"]
    pairs=[TERMINAL.unpack_from(stock,32*i) for i in range(len(plan.rays))]
    detached=[TERMINAL.unpack_from(observed,32*i) for i in range(len(plan.rays))]
    changes=[]
    for index,(ray,s,d) in enumerate(zip(plan.rays,pairs,detached)):
        for field,(a,b) in enumerate(zip(s,d)):
            if word(a)==word(b):
                continue
            changes.append({"plan_index":index,"xy":[ray.x,ray.y],"field":FIELDS[field],"abs_ulp":abs(word(b)-word(a)),
                "detached_minus_stock_ulp":word(b)-word(a),"stock":a,"detached":b,"detached_minus_stock":b-a,
                "stock_u32":word(a),"detached_u32":word(b)})
    native={}
    offset=0
    for tile in plan.tiles:
        native[tile.index]=data["before"]["membership"][offset:offset+4*tile.count]
        offset+=4*tile.count
    assert offset==len(data["before"]["membership"])
    strict={}
    try:
        parse_observation(plan,data["first"]["events"],observed,stock,native)
        strict={"accepted":True,"failure":None}
    except ValueError as e:
        strict={"accepted":False,"failure":str(e)}
    parsed=parse_observation(plan,data["first"]["events"],observed,observed,native)
    result={"rays":len(plan.rays),"chromium_gates":ctx["checks"],"signed_parser_against_stock":strict,
        "diagnostic_signed_parser_against_observed":len(parsed),
        "before_after_equal":{k:data["before"][k]==v for k,v in data["after"].items()},
        "noise_equal":ctx["phases"]["before"]["receipt"]["noiseSha256"]==ctx["phases"]["after"]["noiseSha256"],
        "repeat_equal":{k:v==data["second"][k] for k,v in data["first"].items()},
        "canary_intact":{k:v==bytes([0xa5])*len(v) for k,v in data["canary"].items()},
        "word_changes":changes,"changed_rays":len({tuple(c["xy"]) for c in changes}),
        "changed_words_by_class":dict(Counter(c["field"] for c in changes)),
        "total_rgb_words":3*len(plan.rays),"total_non_rgb_words":5*len(plan.rays),
        "max_absolute_error":max((abs(c["detached_minus_stock"]) for c in changes),default=0.0),
        "max_relative_error":max((abs(c["detached_minus_stock"]/c["stock"]) for c in changes if c["stock"]),default=0.0),
        "event_state_counts":dict(sorted(Counter(e.flags&15 for es in parsed for _,e in es).items())),
        "positive_tau_with_delivery":sum(e.delta_tau>0 and any(e.delivered) for es in parsed for _,e in es)}
    return result,pairs,detached,parsed


def exact_scalars(event,flux):
    if not any(event.interior):
        return ()
    idx=max(range(3),key=lambda j:abs(flux[j]))
    if flux[idx]==0:
        return ()
    center=word(event.interior[idx]/flux[idx])
    return tuple(v for v in (floating(u) for u in range(max(0,center-3),min(0xffffffff,center+4)))
        if all(word(f32(f*v))==word(t) for f,t in zip(flux,event.interior)))


def replay_fit(data, pairs, detached, parsed, changes):
    ref_flux={slot:struct.unpack_from("<3f",data["before"]["projected"],i*80+64)
        for i,(slot,) in enumerate(struct.iter_unpack("<I",data["before"]["projectedSlots"]))}
    replay=[]
    stats=Counter()
    for entries in parsed:
        row=[]
        for packed,event in entries:
            if not any(event.delivered):
                continue
            state=event.flags&15
            flux=ref_flux[packed&0x7ffff]
            candidates=exact_scalars(event,flux) if state in (6,7,9) else ()
            stats[(state,len(candidates))]+=1
            row.append((state,event,flux,candidates))
        replay.append(row)

    def compute(names,target):
        band_values=[]
        for idx,row in enumerate(replay):
            actual=[0.0]*3
            for state,e,fl,cs in row:
                mode=names.get(state,"sum")
                for band in range(3):
                    value=actual[band]
                    t=e.incoming[band]
                    f=fl[band]
                    s=cs[-1] if mode.endswith("_hi") and cs else cs[0] if cs else 0
                    if mode.startswith("Tflux") and cs:
                        actual[band]=fmaf(f32(t*f),s,value)
                    elif mode.startswith("fluxTs") and cs:
                        actual[band]=fmaf(f,f32(t*s),value)
                    elif mode=="Tlocal":
                        actual[band]=fmaf(t,e.interior[band],value)
                    else:
                        actual[band]=f32(value+e.delivered[band])
            band_values.append([word(a)-word(b) for a,b in zip(actual,target[idx])])
        return band_values

    def summary(values):
        return {"ulp_histogram":dict(sorted(Counter(abs(n) for row in values for n in row).items())),
            "mismatch_indices":[[i,FIELDS[j],n] for i,row in enumerate(values) for j,n in enumerate(row) if n]}

    baseline={7:"Tflux"}
    results={"recorded_delivered_sum_vs_stock":summary(compute({},pairs)),
        "registered_fast_FMA_vs_stock":summary(compute(baseline,pairs)),
        "registered_fast_FMA_vs_native":summary(compute(baseline,detached)),
        "registered_fast_FMA_high_scalar_vs_stock":summary(compute({7:"Tflux_hi"},pairs)),
        "registered_fast_FMA_high_scalar_vs_native":summary(compute({7:"Tflux_hi"},detached)),
        "register_fast_FMA_plus_one_nonfast_branch_vs_stock":{}}
    for tag in (6,8,9):
        for mode in ("Tlocal","Tflux","fluxTs"):
            if tag==8 and mode!="Tlocal":
                continue
            values=compute(baseline|{tag:mode},pairs)
            results["register_fast_FMA_plus_one_nonfast_branch_vs_stock"][f"{tag}:{mode}"]=summary(values)

    combined={7:"Tflux",6:"Tflux",8:"Tlocal"}
    baseline_against_stock=compute(baseline,pairs)
    combined_against_stock=compute(combined,pairs)
    results["point_and_volume_joint_FMA_vs_stock"]=summary(combined_against_stock)
    # Compare only the predicted influence of the two branches to the observed
    # stock-minus-native delta. Do not generate or replace a native result.
    native_against_stock=[[word(a)-word(b) for a,b in zip(after,before)]
        for after,before in zip(detached,pairs)]
    residual_after_predicted_delta=[[native[j]+after[j]-before[j] for j in range(3)]
        for native,after,before in zip(native_against_stock,combined_against_stock,baseline_against_stock)]
    results["point_and_volume_joint_predicted_ulp_change_residual"]=summary(residual_after_predicted_delta)
    # Try all interval endpoints only on affected rays, one band at a time.
    # Propagating exact attainable f32 words avoids an arbitrary estimate of unknown scalar.
    # Other event arithmetic remains the registered implementation.
    interval=[]
    for ch in changes:
        i=ch["plan_index"]; j=FIELDS.index(ch["field"])
        if j>=3:
            continue
        possible={0.0}
        ambiguous=0
        for state,event,flux,scalars in replay[i]:
            if state==7 and scalars:
                tflux=f32(event.incoming[j]*flux[j])
                possible={fmaf(tflux,s,a) for a in possible for s in scalars}
                ambiguous+=len(scalars)>1
            else:
                possible={f32(a+event.delivered[j]) for a in possible}
        interval.append({"xy":ch["xy"],"field":ch["field"],"ambiguous_scalar_events":ambiguous,
            "possible_terminal_u32":sorted(map(word,possible)),
            "stock_reachable":word(pairs[i][j]) in set(map(word,possible)),
            "detached_reachable":word(detached[i][j]) in set(map(word,possible))})
    return {"candidate_scalars_by_state":{str(key):n for key,n in sorted(stats.items())},
        "replay_variants":results,"remaining_mismatch_scalar_reachability":interval}


def main():
    command=argparse.ArgumentParser(description=__doc__)
    command.add_argument("packet",type=Path)
    command.add_argument("original_capture",type=Path)
    command.add_argument("followup_capture",type=Path)
    args=command.parse_args()
    sys.path.insert(0,str(args.packet))
    global parse_plan,parse_observation,TERMINAL
    from abi import parse_plan,parse_observation,TERMINAL
    original_hash,original_receipt,original=load(args.original_capture,args.packet)
    follow_hash,follow_receipt,followup=load(args.followup_capture,args.packet)
    original_result,*_=audit(*original[448])
    success={}
    for side,(context,data,plan) in followup.items():
        result,stock,detached,trace=audit(context,data,plan)
        result["cpu_reconstruction"]=replay_fit(data,stock,detached,trace,result["word_changes"])
        success[str(side)]=result
    prior=original[448][1]
    fresh=followup[448][1]
    cross={"stock":{key:prior["before"][key]==data for key,data in fresh["before"].items()},
        "observer_event_bytes_equal":prior["first"]["events"]==fresh["first"]["events"]}
    print(json.dumps({"original_receipt_sha256":original_hash,"followup_receipt_sha256":follow_hash,
        "followup_complete":follow_receipt["runnerComplete"],"followup_fatal":follow_receipt["fatal"],
        "original_448":original_result,"followup":success,"coarse_cross_capture":cross},indent=2,allow_nan=False))

if __name__=="__main__":
    main()
