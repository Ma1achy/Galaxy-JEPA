"""Replay HEAD metadata against the frozen hypotheses. No scientific data are read."""
import json
import math
import re
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

root = Path(__file__).resolve().parent
predictions = json.loads((root / 'predictions.json').read_text())
receipts = json.loads((root / 'receipts.json').read_text())
assert receipts['science_bytes_read'] == 0
assert receipts['design_sha256'] == sha256((root / 'DESIGN.md').read_bytes()).hexdigest()
assert list(predictions['probes']) == list(receipts['metadata_probes'])
pattern = re.compile(r'bytes 0-2879/(\d+)')
models = {}
diagnostics = {}
cap = 40 * 1024**2
for name, probe in predictions['probes'].items():
    entry = receipts['metadata_probes'][name]
    query = [['ID', predictions['exact_publisher_id']], ['CIRCLE', predictions['exact_CIRCLE']],
             ['BAND', probe['BAND_m']]]
    assert entry['method'] == 'HEAD' and entry['bytes_read'] == 0
    assert entry['range'] == 'bytes=0-2879' and entry['ordered_query'] == query
    if 'url' in entry:
        url = urlsplit(entry['url'])
        assert url._replace(query='').geturl() == 'https://dataportal.eso.org/dataPortal/soda/sync'
        assert [list(row) for row in parse_qsl(url.query)] == query
    headers = entry.get('headers', {})
    match = pattern.fullmatch(headers.get('content-range', ''))
    total = int(match[1]) if match else None
    qualified = (
        entry.get('status') == 206 and total and total % 2880 == 0 and total <= cap
        and headers.get('content-length') == '2880'
        and headers.get('content-encoding', 'identity') == 'identity'
        and 'transfer-encoding' not in headers and 'location' not in headers
        and headers.get('content-disposition') ==
        'attachment; filename="ADP.2017-06-13T09:14:28.967_cut0.fits"'
    )
    counts = {}
    for count in sorted(set(probe['predicted_counts'].values())):
        counts[count] = 120960 + 2 * 2880 * math.ceil(200 * 200 * 4 * count / 2880)
    matches = [count for count, n in counts.items() if qualified and abs(total - n) <= 12 * 2880]
    guess = matches[0] if len(matches) == 1 else None
    supported = [model for model, count in probe['predicted_counts'].items() if guess == count]
    for model in supported:
        models.setdefault(model, []).append(name)
    diagnostics[name] = {
        'status': entry.get('status'),
        'error_class': entry.get('error_class'),
        'qualifying_transport': bool(qualified),
        'reported_total_bytes': total,
        'per_count_template_bytes': counts,
        'compatible_diagnostic_count': guess,
        'compatible_hypotheses': supported,
    }
joint = sorted(model for model, probes in models.items() if len(probes) == len(diagnostics))
frame_rule_groups = sorted(set(
    (model.split('/', 1)[0],
     'outward' if model.endswith('/inclusive-outward') else 'other') for model in joint
))
consistent_prior_controls = [
    model for model, pair in predictions['old_blue_selection_predicted_half_open'].items()
    if pair == predictions['old_blue_selection_observed_experiment_identity_failed_half_open']
]
print(json.dumps({
    'probes': diagnostics,
    'joint_compatible_models': joint,
    'joint_compatible_frames_and_boundaries': frame_rule_groups,
    'prior_diagnostic_control_agreement': [model for model in joint if model in consistent_prior_controls],
    'only_one_frame_and_rule_family_under_frozen_proxy': len(frame_rule_groups) == 1,
    'exact_channels_admitted': False,
    'zip_did_not_supply_wcs_or_member_evidence': True,
    'science_bytes_read': 0,
}, indent=2))
