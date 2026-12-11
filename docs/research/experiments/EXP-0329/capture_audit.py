"""Verify the accepted detached capture and independently attribute its held rays."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import struct
import sys

ARCHS=("diffuse","dust","HII","cluster","point","AGN")
STOCK_NAMES=("census","stockTerminal","membership","authority","projected","projectedSlots")


def digest(data):
    return sha256(data).hexdigest()


def probe(capture,packet,context):
    native={}
    side=context["side"]
    for phase,desc in context["phases"].items():
        native[phase]={}
        for key,item in desc["files"].items():
            body=(capture / item["file"]).read_bytes()
            assert len(body)==item["bytes"] and digest(body)==item["sha256"], (side,phase,key)
            native[phase][key]=body
    assert all(native["before"][key]==native["after"][key] for key in STOCK_NAMES)
    assert native["first"]==native["second"]
    assert all(body==b"\xa5"*len(body) for body in native["canary"].values())
    terminal=native["before"]["stockTerminal"]
    assert native["first"]["terminal"]==terminal
    archive=json.loads((packet/f"evidence/{side}/result.json").read_bytes())
    off=next(x for x in archive["frames"] if x["tag"]=="off")
    assert context["phases"]["before"]["receipt"]["noiseSha256"]==context["phases"]["after"]["noiseSha256"]
    assert native["before"]["census"]==(packet/f"evidence/{side}/off.u32").read_bytes()
    assert digest(native["before"]["census"])==off["metaHash"]
    components={}
    pos=0
    for name,length in [('obs',256),('vol',1024),('macro',13563*64),('base',26000*64),
            ('residual',13563*64),('base_resid',26000*64),('weights',72331*4),('lut',1324*4)]:
        components[name]=native["before"]["authority"][pos:pos+length]
        pos+=length
        if name not in ('vol','base_resid'):
            assert digest(components[name])==off[name+"Hash"], (side,name)
    assert pos==len(native["before"]["authority"])
    assert all(c==0 for c in components["base_resid"])
    initial_rgb=(packet/f"evidence/{side}/off.f32").read_bytes()
    assert digest(initial_rgb)==off["rasterSha256"]
    final_rgb=native["before"]["rgb"]
    excluded=set(t for frame in archive["frames"] for t in frame["pressure"])
    rows_checked=0
    stride=side//16
    for tile in range(stride**2):
        if tile in excluded:
            continue
        x=(tile%stride)*16
        y=(tile//stride)*16
        for band in range(3):
            for row in range(y,y+16):
                a=4*(band*side**2+row*side+x)
                assert final_rgb[a:a+64]==initial_rgb[a:a+64], (side,tile,band,row)
                rows_checked+=1
    plan=parse_plan((packet/f"plans/plan-{side}.u32").read_bytes(),native["before"]["census"])
    pos=0
    members={}
    for tile in plan.tiles:
        members[tile.index]=native["before"]["membership"][pos:pos+4*tile.count]
        pos+=4*tile.count
    assert pos==len(native["before"]["membership"])
    parsed=parse_observation(plan,native["first"]["events"],native["first"]["terminal"],terminal,members)
    label={}
    for i,(slot,) in enumerate(struct.iter_unpack("<I",native["before"]["projectedSlots"])):
        label[slot]=ARCHS[struct.unpack_from("<I",native["before"]["projected"],i*80+76)[0]&7]
    output={}
    for tile in plan.tiles:
        tile_ids={w&0x7ffff:w for (w,) in struct.iter_unpack("<I",members[tile.index])}
        for i in range(tile.first_ray,tile.first_ray+tile.ray_count):
            ray=plan.rays[i]
            data={word&0x7ffff:e for word,e in parsed[i]}
            output[(ray.x,ray.y)]=(TERMINAL.unpack_from(terminal,32*i),tile_ids,data)
    stats={"terminal_words_exact":len(plan.rays)*8,"event_rows":plan.event_count,
        "rows_rgb_exact_outside_pressure_tile_union":rows_checked,"pressure_tile_union":len(excluded),
        "full_input_and_terminal_custody":True,"repeat_and_alias_canary":True,
        "observed_optical_depth_events":sum(e.delta_tau>0 for row in parsed for w,e in row),
        "event_depth_and_nonzero_local_emission":sum(e.delta_tau>0 and any(e.interior) for row in parsed for w,e in row),
        "native_event_hash":digest(native["first"]["events"]),"native_terminal_hash":digest(terminal)}
    return output,label,stats


def append(bins,key,values):
    for band,value in enumerate(values):
        bins[key][band].append(value)


def close_groups(bins):
    return {k:[fsum(b) for b in v] for k,v in sorted(bins.items())}


def footprint(coarse,fine,labels):
    term_c,slots_c,events_c=coarse
    area=(256/1344)**2
    projected_c=set(events_c)
    buckets=defaultdict(lambda:[[],[],[]])
    counts=Counter()
    totals=defaultdict(lambda:[[],[],[]])
    depth_counts=Counter()
    opacity_by_class=defaultdict(list)
    opacity_by_update_state=defaultdict(list)
    for term_h,slots_h,events_h in fine:
        common=slots_c.keys() & slots_h.keys()
        depth_counts["shared_slot_pairs"]+=len(common)
        depth_counts["same_packed_key_pairs"]+=sum(slots_c[slot]==slots_h[slot] for slot in common)
        coarse_order=[slot for slot in slots_c if slot in common]
        fine_order=[slot for slot in slots_h if slot in common]
        depth_counts["same_shared_sort_order_children"]+=coarse_order==fine_order
        for slot in projected_c|events_h.keys():
            l=events_c.get(slot)
            h=events_h.get(slot)
            cls=labels[slot]
            depth_difference=(h.delta_tau if h else 0.)-(l.delta_tau if l else 0.)
            if depth_difference:
                opacity_by_class[cls].append(depth_difference/9)
                positive_l=bool(l and l.delta_tau>0)
                positive_h=bool(h and h.delta_tau>0)
                if positive_l and positive_h:
                    gate="positive_on_both"
                else:
                    rejected=l if positive_h else h
                    other_membership=slot in (slots_c if positive_h else slots_h)
                    side_key="fine_positive_only" if positive_h else "coarse_positive_only"
                    if rejected:
                        reason="other_state_"+str(rejected.flags&15)
                    else:
                        reason="other_opaque_suffix" if other_membership else "other_absent_from_tile"
                    gate=side_key+"/"+reason
                opacity_by_update_state[gate].append(depth_difference/9)
            output_l=l.delivered if l else (0.,0.,0.)
            output_h=h.delivered if h else (0.,0.,0.)
            local_l=l.interior if l else (0.,0.,0.)
            local_h=h.interior if h else (0.,0.,0.)
            source_l=l.source if l else (0.,0.,0.)
            source_h=h.source if h else (0.,0.,0.)
            membership="common" if slot in slots_c and slot in slots_h else "fine_only" if slot in slots_h else "coarse_only"
            observed=[area*(a-b) for a,b in zip(output_h,output_l)]
            append(buckets,cls+"/"+membership+"/observed",observed)
            append(buckets,cls+"/"+membership+"/source",[area*(a-b) for a,b in zip(source_h,source_l)])
            append(buckets,cls+"/"+membership+"/foreground",[area*((o_h-j_h)-(o_l-j_l)) for o_h,j_h,o_l,j_l in
                zip(output_h,local_h,output_l,local_l)])
            append(totals,"observed",observed)
            append(totals,"self_change",[area*((j_h-e_h)-(j_l-e_l)) for j_h,e_h,j_l,e_l in
                zip(local_h,source_h,local_l,source_l)])
            if h and l:
                pre_l=l.incoming
                pre_h=h.incoming
                append(totals,"matched_local",
                    [area*.5*(t0+t1)*(j1-j0) for j0,j1,t0,t1 in zip(local_l,local_h,pre_l,pre_h)])
                append(totals,"matched_transmission",
                    [area*.5*(j0+j1)*(t1-t0) for j0,j1,t0,t1 in zip(local_l,local_h,pre_l,pre_h)])
                counts["matched_rows"]+=1
            else:
                name="unmatched_common_opaque_suffix" if membership=="common" else "unmatched_tile_membership"
                append(totals,name,observed)
                counts[name]+=1
    terminal=[area*(fsum(child[0][b] for child in fine)-9*term_c[b]) for b in range(3)]
    return {"terminal_delta":terminal,"counts":counts,"paired":close_groups(totals),"groups":close_groups(buckets),
         "coarse_terminal":[9*area*term_c[b] for b in range(3)],
         "coarse_optical_depth":term_c[3],
         "fine_mean_optical_depth":fsum(child[0][3] for child in fine)/9,
         "depth_and_order":dict(depth_counts),"opacity_delta_by_class":{k:fsum(v) for k,v in sorted(opacity_by_class.items())},
         "opacity_delta_by_update_state":{k:fsum(v) for k,v in sorted(opacity_by_update_state.items())}}


def aggregate(rows):
    out={"footprints":len(rows)}
    for set_name in ("paired","groups"):
        totals=defaultdict(lambda:[[],[],[]])
        for row in rows:
            for key,vals in row[set_name].items():
                append(totals,key,vals)
        out[set_name]=close_groups(totals)
    depths=Counter()
    for row in rows:
        depths.update(row["depth_and_order"])
    out["depth_and_order"]=dict(depths)
    out["coarse_optical_depth"]=fsum(row["coarse_optical_depth"] for row in rows)/len(rows)
    out["fine_mean_optical_depth"]=fsum(row["fine_mean_optical_depth"] for row in rows)/len(rows)
    out["mean_optical_depth_delta_by_class"]={key:fsum(row["opacity_delta_by_class"].get(key,0.) for row in rows)/len(rows)
        for key in sorted({k for row in rows for k in row["opacity_delta_by_class"]})}
    out["mean_optical_depth_delta_by_update_state"]={key:fsum(row["opacity_delta_by_update_state"].get(key,0.) for row in rows)/len(rows)
        for key in sorted({k for row in rows for k in row["opacity_delta_by_update_state"]})}
    out["coarse_terminal"]=[fsum(row["coarse_terminal"][band] for row in rows) for band in range(3)]
    out["terminal_delta"]=[fsum(row["terminal_delta"][band] for row in rows) for band in range(3)]
    out["terminal_delta_pct"]=[100*d/l for d,l in zip(out["terminal_delta"],out["coarse_terminal"])]
    out["observed_closure"]=[a-b for a,b in zip(out["paired"]["observed"],out["terminal_delta"])]
    terms=("matched_local","matched_transmission","unmatched_common_opaque_suffix","unmatched_tile_membership")
    out["symmetric_closure_difference"]=[fsum(out["paired"].get(k,(0.,0.,0.))[b] for k in terms)-observed
        for b,observed in enumerate(out["paired"]["observed"])]
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet",type=Path)
    parser.add_argument("capture",type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(args.packet))
    global parse_plan,parse_observation,TERMINAL
    from abi import parse_plan,parse_observation,TERMINAL
    file=args.capture/"result.json"
    receipt=json.loads(file.read_bytes())
    assert receipt["runnerComplete"] and receipt["errors"]==[]
    coarse,fine=[probe(args.capture,args.packet,context) for context in receipt["contexts"]]
    assert all(coarse[1][slot]==fine[1][slot] for slot in coarse[1].keys()&fine[1].keys())
    classes=coarse[1]|fine[1]
    areas=defaultdict(list)
    matched=json.loads((args.packet/"evidence/preflight.json").read_bytes())["cohort"]
    for item in matched:
        c=coarse[0][tuple(item["low_xy"])]
        children=[fine[0][tuple(child["xy"])] for child in item["fine"]]
        areas[item["region"]].append(footprint(c,children,classes))
    regions={region:aggregate(rows) for region,rows in areas.items()}
    out={"receipt_sha256":digest(file.read_bytes()),"bands":receipt["bands"],
        "independent_native_checks":{"448":coarse[2],"1344":fine[2]},
        "regions":regions,"total":aggregate([row for rows in areas.values() for row in rows])}
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
