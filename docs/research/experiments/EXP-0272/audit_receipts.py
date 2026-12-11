#!/usr/bin/env python3
"""Audit only saved headers and official DataLink metadata."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

root = Path(__file__).resolve().parent
evidence = json.loads((root / 'soda_blue_HEAD-ranges.json').read_text())
total = evidence['head_soda_content_length']
events = evidence['events']
primary = (root / 'soda_blue_HEAD-PRIMARY.header').read_bytes()
first, repeated = events[0], events[-1]
for hdu in evidence['hdu_headers']:
    header = (root / f"soda_blue_HEAD-{hdu['role']}.header").read_bytes()
    low, high = hdu['header_offset_half_open']
    assert len(header) == high - low
    assert hashlib.sha256(header).hexdigest() == hdu['header_sha256']
    ranges = [receipt for receipt in events if receipt['kind'] == hdu['role']]
    assert [item['range'] for item in ranges] == [
        [start, start + 2879] for start in range(low, high, 2880)
    ]
    for receipt in ranges:
        begin, end = receipt['range']
        assert hashlib.sha256(header[begin - low:end - low + 1]).hexdigest() == receipt['sha256']
for receipt in events:
    begin, end = receipt['range']
    headers = receipt['headers']
    assert receipt['status'] == 206 and receipt['bytes_read'] == 2880
    assert headers['content-range'] == f'bytes {begin}-{end}/{total}'
    assert headers['content-length'] == '2880' and headers.get('content-encoding', 'identity') == 'identity'
    assert 'etag' not in headers and 'last-modified' not in headers
    for hdu in evidence['hdu_headers']:
        skip_start = hdu['header_offset_half_open'][1]
        skip_end = hdu['skipped_data_and_padding_end']
        assert skip_start == skip_end or begin >= skip_end or end < skip_start
assert first['range'] == repeated['range'] == [0, 2879]
assert first['headers'] == repeated['headers']
assert first['sha256'] != repeated['sha256']
assert evidence['disposition'] == 'stopped_before_science'
first_cards = {
    primary[i:i + 8].decode().strip(): primary[i:i + 80].decode().rstrip()
    for i in range(0, 2880, 80)
}
votable = ElementTree.parse(root / 'arp256-south-datalink.xml')
fields = [node.get('name') for node in votable.findall('.//{*}FIELD')]
links = [
    dict(zip(fields, [item.text for item in row.findall('{*}TD')], strict=True))
    for row in votable.findall('.//{*}TR')
]
main = [link for link in links if link['semantics'] == '#this']
cutout = [link for link in links if link['semantics'] == '#cutout']
assert len(main) == len(cutout) == 1
assert cutout[0]['access_url'] is None and cutout[0]['service_def']
assert not any(link['semantics'] == '#derivation' for link in links)
params = {node.get('name'): node.get('value') for node in votable.findall('.//{*}PARAM')}
assert params['standardID'] == 'ivo://ivoa.net/std/SODA#sync-1.0'
result = {
    'metadata_bytes': sum(item['bytes_read'] for item in events),
    'science_bytes': evidence['bytes_of_science_payload_read'],
    'counts': dict(Counter(item['kind'] for item in events)),
    'first_byte_zero_receipt': first,
    'failed_repeat_byte_zero_receipt': repeated,
    'first_byte_zero_card_samples': {
        key: first_cards[key]
        for key in ('DATE', 'CHECKSUM', 'DATASUM', 'DATE-OBS', 'ARCFILE', 'DATAMD5')
    },
    'failed_repeat_raw_preserved': False,
    'identified_differing_cards': None,
    'cutout_generation_cards_explain_diff': 'untested hypothesis',
    'datalink_main': main[0],
    'datalink_cutout': cutout[0],
    'cutout_endpoint': params['accessURL'],
    'cutout_standard': params['standardID'],
    'datalink_related_categories': dict(Counter(
        item['eso_category'] for item in links if item['eso_category']
    )),
}
print(json.dumps(result, indent=2))
