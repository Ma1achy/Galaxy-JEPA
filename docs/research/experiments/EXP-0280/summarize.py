from hashlib import sha256
import json
from pathlib import Path

states=json.loads(Path('states.json').read_text())
data=json.loads(Path('report.json').read_text())
assert sha256(Path('states.json').read_bytes()).hexdigest()==data['states_sha256']
assert len(states)==len(data['reference'])==12 and len(data['rows'])==192
summary={}
for variant in ('monopole','quadratic'):
    summary[variant]={}
    v=[r for r in data['rows'] if r['variant']==variant]
    for theta in (.18,.30):
        rows=[r for r in v if r['theta']==theta]
        assert len(rows)==48
        total=len(rows)
        def metric(k):return max(r['statistics'][k] for r in rows)
        worst=max(rows,key=lambda r:r['force_kernel_reduction'])
        cut=['name','seed','phase','pose','theta','origin','force_kernel_reduction','group_particle_updates','grouped','direct','replaced']
        sites={}
        for k in ('near','far_diffuse','far_compact'):
            rr=[r['sites'][k] for r in rows]
            nonempty=[r for r in rr if r['particles']]
            sites[k]=dict(
                nonemptyCases=len(nonempty), occupiedCases=sum(r['touched_particles']>0 for r in rr),
                maxForceL2=max((x['force_l2'] for x in nonempty),default=0),
                maxForcePairCoverage=max((x['represented_pair_endpoints']/x['exact_pair_endpoints']
                  for x in rr if x['exact_pair_endpoints']),default=0),
                maxHessianMatvecs=max(x['force_hessian_matvec_count'] for x in rr))
        summary[variant][theta]=dict(
            total=total,work_pass=sum(r['force_kernel_reduction']>=.20 for r in rows),
            joint_pass=sum(r['joint'] for r in rows),
            worstForce=metric('force_l2'),worstP95=metric('p95'),worstNet=metric('force_fraction'),worstTorque=metric('torque_fraction'),
            bestWork={k:worst[k] for k in cut},sites=sites)
for row in data['reference']:
    assert row['direct_reciprocal_dense_max_abs']<1e-12
print(json.dumps(dict(compact_direct_max_abs=max(r['direct_reciprocal_dense_max_abs'] for r in data['reference']),
    site_counts=[dict(seed=x['seed'],phase=x['phase'],**x['regime_counts']) for x in data['reference']],
    variants=summary),indent=2))
