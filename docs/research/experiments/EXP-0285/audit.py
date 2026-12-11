"""Offline comparison of the frozen ESO HEAD receipt to its scope."""
import json
import re
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

root = Path(__file__).resolve().parent
plan = json.loads((root / 'preflight.json').read_text())
receipt = json.loads((root / 'head-receipt.json').read_text())
assert receipt['design_sha256'] == sha256((root / 'DESIGN.md').read_bytes()).hexdigest()
assert receipt['method'] == 'HEAD' and receipt['range'] == 'bytes=0-2879'
assert receipt['bytes_read'] == 0 and not receipt['science_acquisition_admitted']
assert receipt['ordered_query'] == plan['ordered_query']
query_match = False
if 'url' in receipt:
    url = urlsplit(receipt['url'])
    query_match = (
        url._replace(query='').geturl() == plan['endpoint']
        and [list(pair) for pair in parse_qsl(url.query)] == plan['ordered_query']
    )
headers = receipt.get('headers', {})
range_match = re.fullmatch(r'bytes 0-2879/(\d+)', headers.get('content-range', ''))
total = int(range_match[1]) if range_match else None
checks = {
    'exact_https_query_identity': query_match,
    'partial_metadata_status_206': receipt.get('status') == 206,
    'range_and_length_consistent': range_match is not None and headers.get('content-length') == '2880',
    'exact_product_zip_label': headers.get('content-disposition') == plan['expected_zip_disposition'],
    'identity_encoding_no_redirect': query_match and headers.get('content-encoding', 'identity') == 'identity'
                                     and 'transfer-encoding' not in headers and 'location' not in headers,
    'wire_under_cap': total is not None and 2880 <= total <= plan['absolute_40_MiB_cap'],
}
prior_zip = json.loads((root / 'report.json').read_text())['head_replies']['red-line-blue']['total_bytes']
calculated_zip = plan['model_total_zip_bytes_if_200x200_add_6005']
print(json.dumps({
    'metadata_checks': checks,
    'qualifies_under_metadata_only_protocol': all(checks.values()),
    'reported_total_bytes': total,
    'prior_zip_reported_bytes': prior_zip,
    'template_zip_at_200_square_bytes': calculated_zip,
    'reported_minus_template_bytes': total - calculated_zip if total is not None else None,
    'reported_minus_prior_nominal_bytes': total - prior_zip if total is not None else None,
    'etag': headers.get('etag'),
    'last_modified': headers.get('last-modified'),
    'science_bytes_read': 0,
    'exact_member_wcs_verified': False,
    'science_acquisition_admitted': False,
}, indent=2))
