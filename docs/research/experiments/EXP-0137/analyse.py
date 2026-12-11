"""Verify byte parity and report timing effects per alternating pair."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
raw = (root / 'paired.json').read_bytes()
data = json.loads(raw)
assert data['exact']
assert len(data['pairs']) == 16
assert not data['errors']
snapshots = data['snapshots']
assert snapshots['stock-a'] == snapshots['stock-b'] == snapshots['candidate']
metrics = ('gpuSpanMs', 'composeMs', 'rasterMs', 'splatsCullSortMs', 'volumetricsMs')
pairs = {}
for case in data['pairs']:
    records = {key: value['offscreen']['frames'] for key,value in case['records'].items()}
    assert len(records['stock']) == len(records['candidate'])
    assert [x['activeSplatCount'] for x in records['stock']] == [x['activeSplatCount'] for x in records['candidate']]
    summary = {'order':case['order'],'frames':len(records['stock'])}
    for stat in metrics:
        a = median(x['gpu'][stat] for x in records['stock'])
        b = median(x['gpu'][stat] for x in records['candidate'])
        summary[stat] = {'stock':a,'candidate':b,'saved':a-b}
    report_gate = {key: x['canvasGate'] for key,x in case['records'].items()}
    if report_gate['stock']:
        summary['canvas'] = report_gate
    pairs.setdefault(case['label'], []).append(summary)
assert all(len(sample)==4 for sample in pairs.values())
print(json.dumps({
    'paired_sha256':sha256(raw).hexdigest(),
    'exact_snapshot_triples':len(snapshots['stock-a']),
    'pairs':pairs,
    'median_savings':{key:{
        s:median(pair[s]['saved'] for pair in group) for s in metrics
    } for key,group in pairs.items()},
}, indent=2))
