"""Verify locked native scope from archived metadata only."""
import json
import math
from pathlib import Path
from xml.etree import ElementTree

import scope

root = Path(__file__).resolve().parent
plan = scope.plan
bounds = (90, 131, 296, 337)
guard = (50, 50, 341, 339)
desired = {'red': [1649, 1673], 'line': [1565, 1624], 'blue': [1517, 1542]}
assert plan['future_circle_bbox_plus_2pix_xy_half_open'] == list(bounds)
assert plan['guarded_south_xy_half_open'] == list(guard)
assert all(bounds[i] >= guard[i] and bounds[i + 2] <= guard[i + 2] for i in (0, 1))
assert scope.window == desired and not plan['approved_science_data_access_granted']
geometry = json.loads((root / 'arp-geometry-report.json').read_text())
verification = geometry['cube_metadata']['arp256-south-combined']['protected_clearance']
assert len(verification) == 2 and all(row['above_120_arcsec'] for row in verification.values())
assert not any(row['HOLDOUT_alias_count'] for row in verification.values())
assert sum(row['DEV_alias_count'] for row in verification.values()) == 1
data_link = ElementTree.parse(root / 'arp256-south-datalink.xml')
metadata = {node.get('name'): node.get('value') for node in data_link.findall('.//{*}PARAM')}
assert metadata['ID'] == plan['archive_publisher_did']
assert metadata['accessURL'] == 'https://dataportal.eso.org/dataPortal/soda/sync'
assert metadata['standardID'] == 'ivo://ivoa.net/std/SODA#sync-1.0'
old = json.loads((root / 'identity-evidence.json').read_text())
assert old['science_bytes'] == 0 and (
    old['first_byte_zero_receipt']['sha256'] != old['failed_repeat_byte_zero_receipt']['sha256']
)
outcome = json.loads((root / 'interpretation.json').read_text())
models = outcome['joint_compatible_models']
assert models == ['numeric-air/inclusive-bin-overlap', 'numeric-air/nearest-even']
candidates = scope.candidates['numeric-air/other']
channel_counts = {}
query = [('ID', metadata['ID']), ('CIRCLE', ' '.join(map(str, plan['circle_icrs_deg'])))]
for band, pair in desired.items():
    band_m = candidates[band]['BAND_m']
    for model in models:
        frame, policy = model.split('/')
        air_a = [float(value) * 1e10 for value in band_m.split()]
        assert scope.indexed_selection(air_a, frame, policy) == pair
    first, last = pair
    channel_counts[band] = last - first
    query.append(('BAND', band_m))
channels = set().union(*(range(*pair) for pair in desired.values()))
assert len(channels) == sum(channel_counts.values()) == 108
area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
raw_upper = area * len(channels) * 2 * 4
assert raw_upper == plan['predicted_upper_float32_DATA_STAT_sample_bytes'] < 40 * 1024**2
prior = json.loads((root / 'report.json').read_text())
observed_blue_area = prior['observed_blue_footprint_npix_only']
assert observed_blue_area == 40000
prior_overhead = prior['head_replies']['red-line-blue']['difference_from_sum_of_three_preexisting_lengths']
assert prior_overhead == 6005
def estimate_bytes(count, area):
    return 42 * 2880 + 2 * 2880 * math.ceil(area * 4 * count / 2880)
member_est = {band: estimate_bytes(count, observed_blue_area) for band, count in channel_counts.items()}
zip_est = sum(member_est.values()) + prior_overhead
assert zip_est < 40 * 1024**2
guarded_zip_est = sum(estimate_bytes(count, area) for count in channel_counts.values()) + prior_overhead
result = {
    'endpoint': metadata['accessURL'],
    'ordered_query': query,
    'expected_zip_disposition': 'attachment; filename="ADP.2017-06-13T09:14:28.967.zip"',
    'ranges_half_open_model_predictions': desired,
    'channel_counts': channel_counts,
    'total_channels': len(channels),
    'geometry_guard': guard,
    'preapproved_metadata_footprint': bounds,
    'held_aliases_in_exact_parent_snapshot': 0,
    'source_split_metadata_reused_without_reclassification': True,
    'model_member_bytes_if_200x200': member_est,
    'model_total_zip_bytes_if_200x200_add_6005': zip_est,
    'model_total_zip_bytes_if_206x206_add_6005': guarded_zip_est,
    'locked_raw_sample_ceiling': raw_upper,
    'absolute_40_MiB_cap': plan['frozen_upper_sample_bytes'],
    'science_acquisition_admitted': False,
}
if __name__ == '__main__':
    print(json.dumps(result, indent=2))
