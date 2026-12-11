"""Check exact fixture replay and the registered passbands used by EXP-0144."""
from hashlib import sha256
import json
from pathlib import Path

root = Path(__file__).resolve().parent
path = root / 'snapshot-parity.json'
raw = path.read_bytes()
result = json.loads(raw)
assert result['exact'] and not result['errors']
snapshots = result['snapshots']
assert snapshots['stock-a'] == snapshots['stock-b'] == snapshots['candidate']
equal = snapshots['stock-a']
assert len(equal) == 13
assert len({r['frames']['scene']['sha256'] for r in equal.values()}) == 13
assert len({r['frames']['display']['rgbaSha256'] for r in equal.values()}) == 13
bands = json.loads((root/'stock/web/src/photometric/default_sed_v2.json').read_text())['bands']
fixtures = {}
for label, record in equal.items():
    obs, camera = record['state']['obs'], record['state']['camera']
    filter_ids = obs['bandIds']
    assert all(name in bands for name in filter_ids)
    fixtures[label] = {
        'preset':obs['surveyPreset'], 'camera_profile_override':obs.get('cameraPreset'),
        'band_ids':filter_ids, 'wavelengths_um':obs['bandWavelengthsUm'],
        'camera_mode':camera['mode'], 'lensed':obs.get('enableLensing',False),
        'fingerprints':record['frames'],
    }
    if label.endswith('-lensed'):
        unlensed = equal[label.replace('-lensed','-orbit')]['frames']
        assert record['frames']['raster'] == unlensed['raster']
        assert record['frames']['scene'] != unlensed['scene']
        assert record['frames']['display'] != unlensed['display']
    if label.endswith('-interior'):
        assert camera['mode'] == 'fly' and sum(x*x for x in camera['flyPos']) < 2.4**2
print(json.dumps({
    'manifest_sha256':sha256(raw).hexdigest(),
    'fixtures':fixtures,
    'exact_fixture_count':len(fixtures),
    'exact_stage_count_per_stock_replay_and_candidate':len(fixtures)*3,
},indent=2))
