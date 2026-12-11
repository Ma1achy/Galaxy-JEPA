from hashlib import sha256
import json
from pathlib import Path

read=lambda f:json.loads(Path(f).read_text())
r=read('report.json')
assert sha256(Path('states.json').read_bytes()).hexdigest()==r['state_sha256']
states=r['rows']; wet=[i for i in states if i['particles']]; dry=[i for i in states if not i['particles']]
assert len(wet)==12 and len(dry)==3
for row in dry:
    assert not any(g for g in row['site_pairs'].values())
    assert all(not v['pair_count'] and not v['accelerated_particles'] for d in row['forces'].values() for v in d.values())
for r0 in wet:
    for tag,a in r0['forces'].items():
        assert a['short']['pair_count']<=a['reference']['pair_count']<=a['wide']['pair_count']
    if r0['phase']=='first':assert r0['forces']['fixed_initial_outer']==r0['forces']['present_host_outer']
range_of=lambda xs:[min(xs),max(xs)]
joint={}
for tag in ('all','fixed_initial_outer','present_host_outer'):
    joint[tag]={}
    for key in ('short','wide'):
        pairs=[]
        for row in wet:
            base=row['forces'][tag]['reference']
            k=row['forces'][tag][key]
            g=row['gradient'][tag]['both_tail']['laws'][key]
            assert row['gradient'][tag]['both_tail']['pairs_both_endpoints_selected']==row['site_pairs']['both_tail']
            assert g['baseline_significant_pairs']>0
            pairs.append(dict(seed=row['seed'],phase=row['phase'],baseline_pair_count=base['pair_count'],
               changed_pair_count=k['pair_count'],pair_change_fraction=k['pair_count']/base['pair_count']-1.,
               **{name:g[name] for name in ('pairs','baseline_rms','arm_rms','delta_rms_over_baseline','rms_ratio',
                                          'sign_flip_fraction','below_half_fraction','above_twice_fraction')},
               transverse_rms_ratio=g['transverse']['rms_ratio']))
        requested=('pair_change_fraction','delta_rms_over_baseline','rms_ratio','sign_flip_fraction',
                   'below_half_fraction','above_twice_fraction','transverse_rms_ratio')
        joint[tag][key]=dict(ranges={metric:range_of([p[metric] for p in pairs]) for metric in requested},
            max_counterexamples={metric:max(pairs,key=lambda p:p[metric]) for metric in
                 ('delta_rms_over_baseline','sign_flip_fraction','below_half_fraction','above_twice_fraction')},rows=pairs)
shape_switch=[]
for row in wet:
    by={k:v['both_tail']['laws']['reference']['rms_ratio'] for k,v in row['gradient'].items()}
    assert all(x==1. for x in by.values())
    baselines={k:v['both_tail']['laws']['reference']['baseline_rms'] for k,v in row['gradient'].items()}
    shape_switch.append(dict(seed=row['seed'],phase=row['phase'],jaccard=row['fixed_to_current_jaccard'],
        baseline_fixed_relative_to_all=baselines['fixed_initial_outer']/baselines['all'],
        baseline_live_relative_to_all=baselines['present_host_outer']/baselines['all']))
measures=[law for r in states for tag in r['forces'].values() for law in tag.values()]
print(json.dumps(dict(controls=dict(wet=len(wet),dry=len(dry),max_abs_orientation=max(x['rotation_max_abs'] for x in measures),
       max_antisymmetric_oracle_diff=max(x['antisymmetric_max_abs'] for x in measures),
       max_net_force=max(x['net_force'] for x in measures),max_net_torque=max(x['net_torque'] for x in measures),
       main_site_pairs=range_of([r['site_pairs']['both_tail'] for r in wet])),
       results=joint,material_switch=shape_switch),indent=2))
