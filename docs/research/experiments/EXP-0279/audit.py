"""Replay scope, size and HEAD metadata without opening the network."""
import json
import re
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit
from xml.etree import ElementTree

root = Path(__file__).resolve().parent

def read(name):
    return json.loads((root / name).read_text())

plan = read('plan.json')
receipt = read('multiplicity-head.json')
assert receipt['design_sha256'] == sha256((root / 'DESIGN.md').read_bytes()).hexdigest()
assert receipt['science_bytes_read'] == 0 and not plan['approved_science_data_access_granted']
ref = read('soda-bands-HEAD-report.json')
identity = read('identity-evidence.json')
assert identity['science_bytes'] == 0
assert identity['first_byte_zero_receipt']['sha256'] != identity['failed_repeat_byte_zero_receipt']['sha256']
prior_geometry = read('metadata-comparison.json')
assert not prior_geometry['scientific_pixel_access_granted']
geometry = prior_geometry['products']['soda_blue_HEAD']
assert geometry['inside_frozen_bbox'] and geometry['inside_parent_guard']
votable = ElementTree.parse(root / 'arp256-south-datalink.xml')
params = {node.get('name'): node.get('value') for node in votable.findall('.//{*}PARAM')}
assert params['accessURL'] == plan['archive_soda_sync_url']
assert params['standardID'] == 'ivo://ivoa.net/std/SODA#sync-1.0'
assert params['ID'] == plan['archive_publisher_did']

windows = {label: band['channel_half_open'] for label, band in plan['windows'].items()}
channels = sum(high - low for low, high in windows.values())
envelope = max(high for _, high in windows.values()) - min(low for low, _ in windows.values())
plane_bytes = 2 * 4
x0, y0, x1, y1 = geometry['native_footprint_xy_half_open']
blue_bbox_npix = (x1 - x0) * (y1 - y0)
x0, y0, x1, y1 = plan['future_circle_bbox_plus_2pix_xy_half_open']
bound_npix = (x1 - x0) * (y1 - y0)
assert bound_npix * channels * plane_bytes == plan['predicted_upper_float32_DATA_STAT_sample_bytes']
assert blue_bbox_npix * envelope * plane_bytes > plan['frozen_upper_sample_bytes']
byte_range = re.compile(r'bytes 0-2879/(\d+)')
nominal_sizes = {
    label: int(byte_range.fullmatch(ref[f'soda_{label}_HEAD']['headers']['content-range'])[1])
    for label in windows
}
allowed_orders = [('blue', 'line', 'red'), ('red', 'line', 'blue')]
assert list(receipt['requests']) == ['-'.join(order) for order in allowed_orders]
replies = {}
for order in allowed_orders:
    label = '-'.join(order)
    data = receipt['requests'][label]
    query = [('ID', params['ID']), (
        'CIRCLE', ' '.join(map(str, plan['circle_icrs_deg']))
    )] + [('BAND', ' '.join(map(str, plan['windows'][color]['BAND_observed_air_m'])))
          for color in order]
    assert data['method'] == 'HEAD' and data['range'] == 'bytes=0-2879'
    assert data['bytes_read'] == 0 and data['ordered_query'] == [list(item) for item in query]
    headers = data.get('headers', {})
    match = byte_range.fullmatch(headers.get('content-range', ''))
    filenames = {
        'attachment; filename="ADP.2017-06-13T09:14:28.967_cut0.fits"': 'single-fits-label',
        'attachment; filename="ADP.2017-06-13T09:14:28.967.zip"': 'zip-label',
    }
    filename_type = filenames.get(headers.get('content-disposition'))
    transport = (
        data.get('status') == 206 and match is not None and headers.get('content-length') == '2880'
        and headers.get('content-encoding', 'identity') == 'identity'
        and 'transfer-encoding' not in headers and 'location' not in headers
        and filename_type is not None
    )
    if 'url' in data:
        url = urlsplit(data['url'])
        assert url._replace(query='').geturl() == params['accessURL']
        assert parse_qsl(url.query) == query
    total = int(match[1]) if transport else None
    replies[label] = {
        'strict_http_metadata': transport,
        'status': data.get('status'),
        'error_class': data.get('error_class'),
        'filename_type_from_http_only': filename_type,
        'total_bytes': total,
        'matching_preexisting_single_band': [key for key, size in nominal_sizes.items() if size == total],
        'insufficient_for_all_exact_windows_at_prior_spatial_shape': None if total is None else (
            total < blue_bbox_npix * channels * plane_bytes),
        'difference_from_sum_of_three_preexisting_lengths': None if total is None else (
            total - sum(nominal_sizes.values())),
    }
print(json.dumps({
    'public_archive_publisher_id': params['ID'],
    'native_windows_half_open': windows,
    'admitted_native_channels_if_future_scope_checks_clear': channels,
    'contiguous_envelope_channels': envelope,
    'outside_windows_in_envelope': envelope - channels,
    'observed_blue_footprint_npix_only': blue_bbox_npix,
    'xy_bound_npix': bound_npix,
    'raw_expected_bytes_two_planes_if_same_xy_as_prior_blue': blue_bbox_npix * channels * plane_bytes,
    'locked_raw_sample_ceiling': plan['predicted_upper_float32_DATA_STAT_sample_bytes'],
    'frozen_absolute_upper_sample_bytes': plan['frozen_upper_sample_bytes'],
    'raw_envelope_bytes_at_prior_blue_xy': blue_bbox_npix * envelope * plane_bytes,
    'raw_envelope_bytes_at_guarded_rectangle_xy': bound_npix * envelope * plane_bytes,
    'sum_of_three_previous_head_bytes': sum(nominal_sizes.values()),
    'head_replies': replies,
    'single_response_zip_advertised': any(
        row['strict_http_metadata'] and row['filename_type_from_http_only'] == 'zip-label'
        for row in replies.values()
    ),
    'exact_requested_zip_qualified': False,
    'science_access_allowed_by_this_design': False,
    'science_bytes_read': 0,
}, indent=2))
