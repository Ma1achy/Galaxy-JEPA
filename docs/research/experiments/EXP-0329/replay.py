"""Replay admitted depth updates in native order from accepted EXP-0320 artifacts."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import exp, fsum, isclose
from pathlib import Path
import struct
import sys
import capture_audit

ZERO=(0.,0.,0.)
THRESHOLD=0.0015
NAMES=("coarse","both_positive_only","one_positive_only","fine")


def band_average(rows, weights=None):
    if weights is None:
        weights=[1/len(rows)]*len(rows)
    return tuple(fsum(row[band]*weight for row,weight in zip(rows,weights)) for band in range(3))


def replay(depth, emission, k_ext):
    light=[[],[],[]]
    trans=[1.,1.,1.]
    for tau, source in zip(depth,emission,strict=True):
        for band in range(3):
            light[band].append(source[band]*trans[band])
            trans[band]*=exp(-min(tau*k_ext[band],30.))
    return tuple(fsum(vals) for vals in light),tuple(trans),fsum(depth)


def make_profiles(low,high):
    assert len(low)==len(high)
    both=tuple(b if a>0 and b>0 else a for a,b in zip(low,high))
    single=tuple(b if (a>0)!=(b>0) else a for a,b in zip(low,high))
    return dict(zip(NAMES,(low,both,single,high)))


def update_reasons(order,coarse,fine,classes):
    _,low_slots,low_events=coarse
    _,high_slots,high_events=fine
    total=defaultdict(list)
    for slot in order:
        low=low_events.get(slot)
        high=high_events.get(slot)
        v0=low.delta_tau if low else 0.
        v1=high.delta_tau if high else 0.
        if v0==v1:
            continue
        assert classes[slot]=="dust"
        if v0>0 and v1>0:
            state="positive_on_both"
        elif v1>0:
            state="fine_positive_only/"+(f"coarse_state_{low.flags&15}" if low else
                "coarse_opaque_suffix" if slot in low_slots else "coarse_absent_from_tile")
        else:
            state="coarse_positive_only/"+(f"fine_state_{high.flags&15}" if high else
                "fine_opaque_suffix" if slot in high_slots else "fine_absent_from_tile")
        total[state].append(v1-v0)
    return {k:fsum(vals) for k,vals in sorted(total.items())}


def terms(ray,order):
    _,_,events=ray
    depth=[]
    emission=[]
    for slot in order:
        event=events.get(slot)
        tau=event.delta_tau if event else 0.
        source=event.interior if event else ZERO
        if tau>0 and any(source):
            raise ValueError("Held fixture mixed local emission and depth at one rank")
        depth.append(tau)
        emission.append(source)
    return tuple(depth),tuple(emission)


def agrees(replayed,native):
    rgb,trans,tau=replayed
    return (all(isclose(a,b,rel_tol=3e-6,abs_tol=1e-7) for a,b in zip((*rgb,*trans),(*native[:3],*native[4:7])))
        and isclose(tau,native[3],rel_tol=3e-6,abs_tol=1e-7))


def ratio(a,b):
    return tuple((x-y)/abs(y) if y else None for x,y in zip(a,b))


def fdelta(profiles):
    p00,p10,p01,p11=(profiles[key] for key in NAMES)
    return {
        "total_exchange":tuple(b-a for a,b in zip(p00,p11)),
        "post_acceptance_depth":tuple(.5*((b-a)+(d-c)) for a,b,c,d in zip(p00,p10,p01,p11)),
        "accepted_update_support":tuple(.5*((c-a)+(d-b)) for a,b,c,d in zip(p00,p10,p01,p11)),
    }


def add_counterfactual(region,xy,coarse,children,k_ext,labels):
    enrolled={"region":region,"coarse_xy":xy}
    term_lo,slots_lo,events_lo=coarse
    largest_trans=min(max(ray[0][4:7]) for ray in [coarse,*children])
    complete=len(slots_lo)==len(events_lo) and all(len(slots)==len(events) for _,slots,events in children)
    enrolled.update({"all_native_prefixes_complete":complete,"minimum_max_terminal_transmission":largest_trans})
    if not complete or largest_trans<0.01:
        return enrolled|{"excluded":"native opaque or without complete observed rank terms"}
    order=tuple(slots_lo)
    tau_lo,src_lo=terms(coarse,order)
    baseline=replay(tau_lo,src_lo,k_ext)
    assert agrees(baseline,term_lo), ("coarse endpoint check",xy,baseline,term_lo)
    rows=[]
    for child in children:
        term_hi,slots_hi,_=child
        assert tuple(s for s in order if s in slots_hi)==tuple(slots_hi)
        assert all(slots_lo[s]==value for s,value in slots_hi.items())
        tau_hi,src_hi=terms(child,order)
        endpoint=replay(tau_hi,src_hi,k_ext)
        assert agrees(endpoint,term_hi),("fine endpoint check",xy,endpoint,term_hi)
        profiles=make_profiles(tau_lo,tau_hi)
        variants={}
        for control,src in (("coarse_emitter",src_lo),("fine_emitter",src_hi)):
            variants[control]={}
            for name,profile in profiles.items():
                light,reached_trans,tau=replay(profile,src,k_ext)
                assert max(reached_trans)>THRESHOLD, ("hybrid opacity violated cutoff",xy,control,name,reached_trans)
                variants[control][name]=light
        rows.append({"controls":variants,"native_fine_mean_tau_element":term_hi[3],
                     "update_reasons":update_reasons(order,coarse,child,labels)})
    all_averages={key:{name:band_average([r["controls"][key][name] for r in rows]) for name in NAMES}
        for key in ("coarse_emitter","fine_emitter")}
    gate_delta={key:fsum(r["update_reasons"].get(key,0.) for r in rows)/9
        for key in sorted({key for row in rows for key in row["update_reasons"]})}
    fine_tau=[r["native_fine_mean_tau_element"] for r in rows]
    coarse_fixed=[row["controls"]["coarse_emitter"]["fine"] for row in rows]
    stencil_indices=(4,0,2,6,8)
    one=baseline[0]
    five=band_average([coarse_fixed[i] for i in stencil_indices],(1/9,2/9,2/9,2/9,2/9))
    nine=all_averages["coarse_emitter"]["fine"]
    dust_eligible=term_lo[3]>=.25
    five_tau=max(fine_tau[i] for i in stencil_indices)-min(fine_tau[i] for i in stencil_indices)
    five_screen_correction=max(abs(v) for v in ratio(five,one) if v is not None)
    do_nine=dust_eligible and (five_screen_correction>.01 or five_tau>.1)
    selected=nine if do_nine else five if dust_eligible else one
    return enrolled|{"coarse_tau":term_lo[3],"fine_mean_tau":fsum(fine_tau)/9,
        "mean_tau_exchange_by_actual_gate_state":gate_delta,
        "equal_area_profiles":all_averages,
        "factorial_flux_deltas":{key:fdelta(vals) for key,vals in all_averages.items()},
        "actual_fine_native_minus_coarse_rgb":tuple(fsum(row[0][i] for row in children)/9-term_lo[i] for i in range(3)),
        "stencil":{"controls":"fixed coarse recorded emitter",
            "coarse_center":one,"five_sample":five,"nine_sample":nine,
            "five_screen_tau_range":five_tau,"max_band_relative_five_minus_coarse":five_screen_correction,
            "dust_threshold_eligible":dust_eligible,"escalated_to_nine":do_nine,
            "selected_samples":9 if do_nine else 5 if dust_eligible else 1,
            "relative_selected_error_vs_nine":ratio(selected,nine),"relative_always_five_error_vs_nine":ratio(five,nine),
            "relative_always_coarse_error_vs_nine":ratio(one,nine)}}


def grouped(rows):
    fields=("total_exchange","post_acceptance_depth","accepted_update_support")
    regions={}
    for region in sorted({r["region"] for r in rows if "excluded" not in r}):
        experiments=[r for r in rows if r["region"]==region and "excluded" not in r]
        means={}
        for control in ("coarse_emitter","fine_emitter"):
            baseline=tuple(fsum(r["equal_area_profiles"][control]["coarse"][b] for r in experiments) for b in range(3))
            means[control]={
                key:tuple(fsum(r["factorial_flux_deltas"][control][key][b] for r in experiments)/abs(baseline[b])
                          for b in range(3)) for key in fields}
        regions[region]={"footprints":len(experiments),"flux_deltas_relative_to_coarse_depth_with_same_emitter":means}
    return regions


def audit_parser(main_packet,capture):
    sys.path.insert(0,str(main_packet))
    from abi import parse_plan,parse_observation,TERMINAL
    capture_audit.parse_plan=parse_plan
    capture_audit.parse_observation=parse_observation
    capture_audit.TERMINAL=TERMINAL
    receipt=json.loads((capture/"result.json").read_bytes())
    assert receipt["runnerComplete"] and not receipt["errors"]
    stock=[capture_audit.probe(capture,main_packet,c) for c in receipt["contexts"]]
    assert len(stock)==2
    names=[c["phases"]["before"]["files"]["authority"]["file"] for c in receipt["contexts"]]
    ext=[struct.unpack_from("<3f",(capture/name).read_bytes(),144) for name in names]
    assert ext[0]==ext[1]
    return stock,ext[0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet",type=Path)
    parser.add_argument("capture",type=Path)
    args=parser.parse_args()
    (coarse,fine),k_ext=audit_parser(args.packet,args.capture)
    labels=coarse[1]|fine[1]
    rows=[]
    failures=[]
    for item in json.loads((args.packet/"evidence/preflight.json").read_bytes())["cohort"]:
        region=item["region"]
        xy=item["low_xy"]
        kids=[(3*xy[0]+dx,3*xy[1]+dy) for dy in range(3) for dx in range(3)]
        assert kids==[tuple(d["xy"]) for d in item["fine"]]
        try:
            output=add_counterfactual(region,xy,coarse[0][tuple(xy)],[fine[0][kid] for kid in kids],k_ext,labels)
            rows.append(output)
        except (ValueError,AssertionError) as error:
            failures.append({"region":region,"coarse_xy":xy,"failure":str(error)})
    valid=[r["stencil"] for r in rows if "excluded" not in r]
    eligible=[s for s in valid if s["dust_threshold_eligible"]]
    errors=[max(abs(v) for v in s["relative_selected_error_vs_nine"] if v is not None) for s in eligible]
    print(json.dumps({"capture_receipt_sha256":sha256((args.capture/"result.json").read_bytes()).hexdigest(),
        "k_ext":k_ext,"endpoint_and_hybrid_failures":failures,"footprints":rows,"regions":grouped(rows),
        "stencil_pilot":{"primary_footprints":len(valid),"dust_eligible":len(eligible),
            "sample_histogram":dict(sorted(Counter(s["selected_samples"] for s in valid).items())),
            "fails_relative_error_gt_1pct":any(e>.01 for e in errors),
            "all_dust_eligible_escalated":bool(eligible) and all(s["escalated_to_nine"] for s in eligible)}},
        indent=2,allow_nan=False))

if __name__=="__main__":
    main()
