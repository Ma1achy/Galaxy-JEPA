"""Change only the arm-peak angular search limit on fixed measured profiles."""
import argparse
import json
from pathlib import Path
import sys

parser=argparse.ArgumentParser(__doc__)
parser.add_argument('observed_estimator',type=Path)
parser.add_argument('data',type=Path)
parser.add_argument('provenance',type=Path)
parser.add_argument('synthetic_dir',type=Path)
parser.add_argument('out',type=Path)
args=parser.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
src=args.observed_estimator.read_text().split('\nnominal=2.5',1)[0]
src=src.replace('<=13)', '<=window_deg)')
assert '<=window_deg)' in src
sources={'M51':(src,args.observed_estimator,args.data,args.provenance)}
for seed in ('628','7','941'):
    synthetic=args.synthetic_dir/f'analysis-{seed}'
    script=synthetic/'measure.py'
    script_source=script.read_text().split('\nnominal=2.5',1)[0]
    changed=script_source.replace('<=13)', '<=window_deg)')
    assert changed != script_source
    sources[seed]=(changed,script,None,None)
measurements={}
for label,(script,path,data,provenance) in sources.items():
    out=args.out/label
    out.mkdir(exist_ok=True)
    if label!='M51':
        planes=path.parent/'planes.npz'
        script=script.replace("(out/'continuum_tracks.npz'",'(write_dir/\'continuum_tracks.npz\'')
    env={'__file__':str(path),'window_deg':13,'write_dir':out}
    sys.argv=[str(path),str(data),str(provenance),str(out)]
    exec(compile(script,str(path),'exec'),env)
    group,use=env['run'](2.5,1.6)
    row={}
    for window in (13,20):
        env['window_deg']=window
        results=[env['stratum'](group,use,lo,hi,500)[0] for lo,hi in env['strata']]
        row[str(window)]=[{
            'radial_band_arcsec':x['radial_band_arcsec'],
            'continuum_peak_deg':x['measurements']['I']['angular_peak_deg'],
            'line_peak_deg':x['measurements']['HA_SUB']['angular_peak_deg'],
            'line_minus_continuum_deg':x['measurements']['line_minus_continuum']['angular_peak_deg'],
            'paired_block_interval_deg':x['radial_block_bootstrap_median_ci_95pct']['line_minus_continuum']['angular_peak_deg'],
            'rows':x['n_per_arm'],
        } for x in results]
    measurements[label]=row
(args.out/'window-results.json').write_text(json.dumps(measurements,indent=2)+'\n')
