"""Frozen geometry and predictions for body-free sub-band edge probes."""
import json
import math
from pathlib import Path

from plan import get_cards, sha

ROOT = Path(__file__).resolve().parent
plan = json.loads((ROOT / 'plan.json').read_text())
ref = json.loads((ROOT / 'metadata-comparison.json').read_text())
assert sha(ROOT / 'arp256-south-combined-hdr.html') == plan[
    'source_public_header_receipts_sha256']['arp256-south-combined-hdr.html']
primary, data, stat = get_cards(ROOT / 'arp256-south-combined-hdr.html')
assert primary['ARCFILE'] == plan['source'] + '.fits'
axis_cards = ('NAXIS3', 'CTYPE3', 'CUNIT3', 'CRVAL3', 'CRPIX3', 'CD3_3')
assert all(data[key] == stat[key] for key in axis_cards)
assert data['CTYPE3'] == 'AWAV' and data['CUNIT3'] == 'Angstrom'
assert primary['SPECSYS'] == 'BARYCENT'
step = data['CD3_3']
origin = data['CRVAL3'] + (1 - data['CRPIX3']) * step
assert step == 1.25

def index_to_air(index):
    return origin + index * step

def vacuum_to_air(vacuum):
    inv_sq = (10000 / vacuum) ** 2
    return vacuum / (
        1 + 0.0000834254 + 0.02406147 / (130 - inv_sq) + 0.00015998 / (38.9 - inv_sq)
    )

def air_to_vacuum(air):
    vacuum = air
    for _ in range(8):
        vacuum += air - vacuum_to_air(vacuum)
    assert abs(vacuum_to_air(vacuum) - air) < 1e-9
    return vacuum

def grid_index(wavelength):
    value = (wavelength - origin) / step
    return round(value, 9)

def indexed_selection(query_angstrom, frame, rule):
    native = query_angstrom if frame == 'numeric-air' else list(map(vacuum_to_air, query_angstrom))
    low, high = map(grid_index, native)
    if rule == 'inclusive-outward':
        return [math.floor(low), math.ceil(high) + 1]
    if rule == 'centres-within':
        return [math.ceil(low), math.floor(high) + 1]
    if rule == 'inclusive-bin-overlap':
        return [math.ceil(low - .5), math.floor(high + .5) + 1]
    return [round(low), round(high) + 1]

frames = ('numeric-air', 'vacuum-converted-to-native-air')
rules = ('inclusive-outward', 'centres-within', 'inclusive-bin-overlap', 'nearest-even')
models = [(frame, rule) for frame in frames for rule in rules]
window = {name: row['channel_half_open'] for name, row in plan['windows'].items()}

def predict(values):
    return {f'{frame}/{rule}': indexed_selection(values, frame, rule) for frame, rule in models}

def span_size(pair):
    return pair[1] - pair[0]

def metre_string(values):
    return ' '.join(f'{value * 1e-10:.16e}' for value in values)

probes = {}
for name in ('blue', 'red'):
    low, high = window[name]
    for label, a, b in [('lower-wide', .18, .83), ('upper-wide', .83, .18)]:
        nominal_axes = [low + 4 + a, low + 12 + b]
        wavelengths = list(map(index_to_air, nominal_axes))
        prediction = predict(wavelengths)
        assert min(x[0] for x in prediction.values()) >= low
        assert max(x[1] for x in prediction.values()) <= high
        probes[f'{name}-{label}'] = {
            'numeric_index_endpoints': nominal_axes,
            'BAND_m': metre_string(wavelengths),
            'predicted_indices_half_open': prediction,
            'predicted_counts': {key: span_size(v) for key, v in prediction.items()},
        }
for name in ('blue', 'red'):
    left = probes[f'{name}-lower-wide']['predicted_counts']
    right = probes[f'{name}-upper-wide']['predicted_counts']
    assert [left['numeric-air/inclusive-outward'], right['numeric-air/inclusive-outward']] == [10, 10]
    assert [left['vacuum-converted-to-native-air/inclusive-outward'],
            right['vacuum-converted-to-native-air/inclusive-outward']] == [11, 9]

# Diagnostic control only. EXP-0272 did not certify cross-response linkage.
blue_old_m = plan['windows']['blue']['BAND_observed_air_m']
prior_prediction = predict([m * 1e10 for m in blue_old_m])
candidates = {}
for frame in frames:
    for kind in ('outward', 'other'):
        selected_rules = ('inclusive-outward',) if kind == 'outward' else rules[1:]
        choose = index_to_air if frame == 'numeric-air' else lambda z: air_to_vacuum(index_to_air(z))
        candidate = {}
        for band in ('red', 'line', 'blue'):
            low, high = window[band]
            start, end = (low + .25, high - 1.25) if kind == 'outward' else (low - .25, high - .75)
            bounds = [choose(start), choose(end)]
            matching = {rule: indexed_selection(bounds, frame, rule) for rule in selected_rules}
            assert all(indices == window[band] for indices in matching.values())
            candidate[band] = {'BAND_m': metre_string(bounds), 'local_model_predictions': matching}
        candidates[f'{frame}/{kind}'] = candidate

result = {
    'source_product': plan['source'],
    'exact_publisher_id': plan['archive_publisher_did'],
    'exact_CIRCLE': ' '.join(map(str, plan['circle_icrs_deg'])),
    'parent_spectral_cards': {key: data[key] for key in axis_cards},
    'parent_spectral_reference': primary['SPECSYS'],
    'old_blue_selection_observed_experiment_identity_failed_half_open':
        ref['products']['soda_blue_HEAD']['observed_native_band_half_open'],
    'old_blue_selection_predicted_half_open': prior_prediction,
    'probes': probes,
    'full_window_candidates_for_future_metadata_only': candidates,
    'science_bytes_read': 0,
}
if __name__ == '__main__':
    print(json.dumps(result, indent=2))
