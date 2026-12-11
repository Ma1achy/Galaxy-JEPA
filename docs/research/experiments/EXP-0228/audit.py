from hashlib import sha256
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
local = Path(__file__).parent
def parse(path):
    return json.loads(path.read_text())
def digest(path):
    return sha256(path.read_bytes()).hexdigest()

older = parse(root / 'manifest.json')
plan = parse(local / 'native-plan.json')
fixtures = parse(local / 'fixtures.json')
native = parse(local / 'frame-manifest.json')
isolated = parse(local / 'isolated-manifest.json')
assert native['exact'] and isolated['exact']
fixtures_from = parse(root / 'plan.json')
both = tuple(native['cases'][f'normal-{mode}-valid'] for mode in ('wide','packed'))
old = older['cases']['a']
repaired = root / old['repairedLists']['path']
assert digest(repaired) == old['repairedLists']['sha256']
raw = repaired.read_bytes()
at = 0
digests = []
for tile in fixtures_from['target']:
    b = tile['retained'] * 8
    if tile['pressure']:
        digests.append(sha256(raw[at:at+b]).hexdigest())
    at += b
assert at == len(raw)
for row in both:
    assert row['acceptedRecordShas'] == digests
    assert row['accepted'] == old['repairHashes']
    assert row['outsideWords'] == 0
for row in native['cases'].values():
    assert row['stockHashes'] == row['restored']
for rows in isolated['cases'].values():
    for entry in rows.values():
        assert digest(local / entry['file']) == entry['sha256']
assert sum(isolated['cases']['wide']['mixed']['telemetry'][2::4])>0
reported = {}
for region,scope in plan['native'].items():
    r = scope['records']
    c = len(scope['targets'])
    retained = scope['retained']
    staged = 4 * retained
    common = c * (32+4+4+16+4) + 64 + 4 * (plan['camera']['width']//16) * (plan['camera']['height']//16)
    reported[region] = dict(tiles=c,eligible=r,retained=retained,recordBytes={'wide':20*r,'packed':8*r},
                            scratchBytes={'wide':20*r+staged+common,'packed':8*r+staged+common},
                            savedBytes=12*r)
print(json.dumps({'exactPressureMembershipVsEXP0209':len(digests),'native':reported,
                  'adapter':isolated['adapter'],'isolatedRows':sum(map(len,isolated['cases'].values())),
                  'nativeRows':len(native['cases'])},indent=2))
