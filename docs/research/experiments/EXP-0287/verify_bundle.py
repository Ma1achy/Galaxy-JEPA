"""Verify a quarantined object with FITS cards and byte checksums; never decode voxels."""
import hashlib
import json
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile
import warnings
import zipfile
import zlib

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import FITSFixedWarning, WCS

from plan import get_cards, sha

ROOT = Path(__file__).resolve().parent
PREFLIGHT = json.loads((ROOT / 'preflight.json').read_text())
PLAN = json.loads((ROOT / 'plan.json').read_text())
HEAD = json.loads((ROOT / 'verified-receipt.json').read_text())
NAME = PLAN['source']
BODY_CAP = PREFLIGHT['absolute_40_MiB_cap']
RAW_CAP = PREFLIGHT['locked_raw_sample_ceiling']
FITS_BLOCK = 2880
EPSILON = 1e-5
WINDOWS = {tuple(value): name for name, value in PREFLIGHT['ranges_half_open_model_predictions'].items()}
PROVENANCE_KEYS = (
    'ARCFILE', 'ORIGFILE', 'PROG_ID', 'DATE-OBS', 'MJD-OBS', 'MJD-END',
    'EXPTIME', 'TEXPTIME', 'NCOMBINE', 'SPECSYS', 'TELESCOP', 'INSTRUME',
    'ESO PRO REC1 PIPE ID', 'ESO PRO REC1 DRS ID', *(f'PROV{i}' for i in range(1, 7)),
)

def require(condition, reason):
    if not condition:
        raise ValueError(reason)

def checksum(data, running=0):
    """FITS ones-complement checksum of opaque bytes read in aligned chunks."""
    require(len(data) % 4 == 0, 'unaligned checksum buffer')
    total = int(np.frombuffer(data, dtype='>u4').sum(dtype=np.uint64)) + running
    while total >> 32:
        total = (total & 0xffffffff) + (total >> 32)
    return total

def raw_read(handle, size):
    block = handle.read(size)
    require(len(block) == size, 'truncated serialized record')
    return block

def read_fits_header(handle):
    blocks = []
    for _ in range(96):
        block = raw_read(handle, FITS_BLOCK)
        blocks.append(block)
        for offset in range(0, FITS_BLOCK, 80):
            if block[offset:offset + 8] == b'END     ':
                require(block[offset:] == b'END' + b' ' * (FITS_BLOCK - offset - 3),
                        'unrecognized header data after END')
                raw = b''.join(blocks)
                header = Header.fromstring(raw.decode('ascii'))
                significant = [item for item in header.keys() if item not in ('COMMENT', 'HISTORY', '')]
                require(len(significant) == len(set(significant)), 'duplicate FITS card')
                return header, raw
    raise ValueError('FITS header exceeded block cap')

def padding(count):
    return -count % FITS_BLOCK

def finish_fits_hdu(handle, header, raw_header, size):
    expected = header.get('DATASUM')
    require(re.fullmatch(r'[0-9]+', str(expected)) is not None, 'missing DATASUM')
    require(re.fullmatch(r'[0-9A-Za-z]{16}', str(header.get('CHECKSUM'))) is not None,
            'missing CHECKSUM')
    remaining = size
    data_sum = 0
    while remaining:
        block = raw_read(handle, min(remaining, 1024 * 1024))
        data_sum = checksum(block, data_sum)
        remaining -= len(block)
    pad = raw_read(handle, padding(size))
    require(not any(pad), 'nonzero FITS payload padding')
    require(data_sum == int(expected), 'FITS DATASUM mismatch')
    require(checksum(raw_header, data_sum) == 0xffffffff, 'FITS CHECKSUM mismatch')

def validate_zip_structure(path, archive):
    """Confirm precisely three consecutive local records and the bounded central directory."""
    names = {f'{NAME}_cut{index}.fits' for index in range(3)}
    wire_size = path.stat().st_size
    info = sorted(archive.infolist(), key=lambda entry: entry.header_offset)
    require(len(info) == 3 and {entry.filename for entry in info} == names,
            'unexpected, missing, or duplicate ZIP science member')
    require(sum(entry.file_size for entry in info) <= BODY_CAP, 'uncompressed byte cap exceeded')
    require(not archive.comment, 'unexpected archive comment')
    parts = []
    with path.open('rb') as handle:
        handle.seek(-22, 2)
        signature, disk, cd_disk, n_disk, n_total, cd_size, cd_offset, comment_len = struct.unpack(
            '<4s4H2IH', raw_read(handle, 22)
        )
        require(signature == b'PK\x05\x06' and disk == cd_disk == comment_len == 0
                and n_disk == n_total == 3 and cd_offset + cd_size + 22 == wire_size,
                'ZIP trailer, layout or length invalid')
        cursor = 0
        handle.seek(cursor)
        for index, entry in enumerate(info):
            require(entry.header_offset == cursor and entry.file_size > 0 and entry.compress_size > 0,
                    'ZIP member overlaps, skipped bytes or empty records')
            flags = entry.flag_bits
            require(flags & ~(8 | 2048) == 0 and entry.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                    'unsupported ZIP flags or compression')
            mode = stat.S_IFMT(entry.external_attr >> 16)
            require(mode in (0, stat.S_IFREG), 'ZIP non-regular member')
            header = struct.unpack('<4s5H3I2H', raw_read(handle, 30))
            marker, _, local_flags, method, _, _, crc, compressed, uncompressed, n_name, n_extra = header
            name = raw_read(handle, n_name).decode('ascii')
            raw_read(handle, n_extra)
            require(marker == b'PK\x03\x04' and flags == local_flags and method == entry.compress_type
                    and name == entry.filename, 'contradictory ZIP local metadata')
            payload_start = handle.tell()
            data_end = payload_start + entry.compress_size
            parts.append((entry, payload_start))
            if entry.compress_type == zipfile.ZIP_STORED:
                require(entry.compress_size == entry.file_size, 'stored ZIP entry sizes differ')
            next_offset = info[index + 1].header_offset if index < 2 else cd_offset
            require(data_end <= next_offset, 'ZIP member crosses next record')
            handle.seek(data_end)
            expected = (entry.CRC, entry.compress_size, entry.file_size)
            if flags & 8:
                require((crc, compressed, uncompressed) in ((0, 0, 0), expected),
                        'ZIP descriptor contradiction')
                descriptor_length = next_offset - data_end
                require(descriptor_length in (12, 16), 'unexpected ZIP descriptor bytes')
                if descriptor_length == 16:
                    require(raw_read(handle, 4) == b'PK\x07\x08', 'wrong ZIP descriptor signature')
                require(struct.unpack('<3I', raw_read(handle, 12)) == expected, 'wrong ZIP descriptor')
            else:
                require((crc, compressed, uncompressed) == expected, 'wrong ZIP local sizes or CRC')
            require(handle.tell() == next_offset, 'unlinked ZIP member bytes')
            cursor = next_offset
        for entry in info:
            record = struct.unpack('<4s6H3I5H2I', raw_read(handle, 46))
            signature, _, _, flags, method, _, _, crc, compressed, uncompressed, name_len, extra_len, remark_len, disk, _, _, local_offset = record
            name = raw_read(handle, name_len).decode('ascii')
            raw_read(handle, extra_len)
            raw_read(handle, remark_len)
            require(signature == b'PK\x01\x02' and disk == 0 and name == entry.filename
                    and flags == entry.flag_bits and method == entry.compress_type and crc == entry.CRC
                    and compressed == entry.compress_size and uncompressed == entry.file_size
                    and local_offset == entry.header_offset, 'ZIP central directory mismatch')
        require(handle.tell() == wire_size - 22, 'unlinked ZIP central bytes')
    return parts

def strict_wcs(header):
    require(header['CTYPE3'] == 'AWAV' and header['CUNIT3'] == 'Angstrom', 'unsupported axis units')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FITSFixedWarning)
        model = WCS(header)
    correlation = model.axis_correlation_matrix
    require(model.pixel_n_dim == model.world_n_dim == 3 and correlation.shape == (3, 3)
            and correlation[2, 2] and not correlation[2, :2].any()
            and not correlation[:2, 2].any(), 'spatial/spectral coordinates coupled')
    return model

def air_wave(header, channels):
    scale = header['CD3_3'] if 'CD3_3' in header else header['CDELT3'] * header.get('PC3_3', 1)
    require(scale > 0, 'nonpositive spectral increment')
    return header['CRVAL3'] + (channels + 1 - header['CRPIX3']) * scale

def validate_grid(header, reference, reference_wcs, circle_bounds):
    nx, ny, nz = [header[f'NAXIS{i}'] for i in range(1, 4)]
    model = strict_wcs(header)
    yy, xx = np.indices((ny, nx))
    x, y = reference_wcs.celestial.world_to_pixel(model.celestial.pixel_to_world(xx, yy))
    x_shift = int(np.rint(np.median(x - xx)))
    y_shift = int(np.rint(np.median(y - yy)))
    spatial_error = float(max(np.max(np.abs(x - xx - x_shift)), np.max(np.abs(y - yy - y_shift))))
    require(spatial_error < EPSILON, 'spatial grid is not an exact native translation')
    footprint = (x_shift, y_shift, x_shift + nx, y_shift + ny)
    for allowed in (PREFLIGHT['preapproved_metadata_footprint'], PREFLIGHT['geometry_guard']):
        require(all(footprint[i] >= allowed[i] and footprint[i+2] <= allowed[i+2] for i in (0, 1)),
                'spatial rectangle exceeds guarded admission')
    require(all(footprint[i] <= circle_bounds[i] and footprint[i+2] >= circle_bounds[i+2] for i in (0, 1)),
            'member does not cover all intended circle pixel centres')
    scale = float(air_wave(reference, 1) - air_wave(reference, 0))
    source_channels = (air_wave(header, np.arange(nz)) - air_wave(reference, 0)) / scale
    signed = (model.spectral.pixel_to_world_values(np.arange(nz)) -
              reference_wcs.spectral.pixel_to_world_values(0)) / (
              reference_wcs.spectral.pixel_to_world_values(1) -
              reference_wcs.spectral.pixel_to_world_values(0))
    require(np.max(np.abs(signed - source_channels)) < EPSILON, 'signed WCS disagrees with spectral cards')
    channels = np.rint(source_channels).astype(int)
    require(np.max(np.abs(channels - source_channels)) < EPSILON and np.all(np.diff(channels) == 1),
            'spectral grid is not exactly native')
    interval = (int(channels[0]), int(channels[-1]) + 1)
    require(interval in WINDOWS, 'native channels outside exact admitted windows')
    return {'xy_half_open': footprint, 'channels_half_open': interval,
            'spatial_error_px': spatial_error, 'spectral_error_px': float(np.max(np.abs(channels - source_channels)))}

def verify_fits(path, digest, source):
    original, data, stat_h, base_wcs, circle_bounds = source
    report = {'sha256': digest, 'size_bytes': path.stat().st_size}
    grids = []
    grids_headers = []
    data_bytes = 0
    with path.open('rb') as handle:
        for role, reference in (('PRIMARY', original), ('DATA', data), ('STAT', stat_h)):
            header, raw = read_fits_header(handle)
            header_sha = hashlib.sha256(raw).hexdigest()
            if role == 'PRIMARY':
                require(header.get('SIMPLE') is True and header['NAXIS'] == 0 and not header.get('GROUPS'),
                        'primary header is not empty')
                require(all(header.get(key) == original.get(key) and key in header for key in PROVENANCE_KEYS),
                        'FITS parent provenance mismatch')
                report['verified_parent_provenance'] = {key: header[key] for key in PROVENANCE_KEYS}
                size = 0
            else:
                require(header.get('XTENSION') == 'IMAGE' and header.get('EXTNAME') == role
                        and header['NAXIS'] == 3 and header['BITPIX'] == -32
                        and header.get('PCOUNT') == 0 and header.get('GCOUNT') == 1
                        and 'ZIMAGE' not in header and 'BLANK' not in header
                        and header.get('BSCALE', 1) == 1 and header.get('BZERO', 0) == 0
                        and header['BUNIT'] == reference['BUNIT'], 'invalid calibrated image member')
                dimensions = [header[f'NAXIS{i}'] for i in (1, 2, 3)]
                require(all(isinstance(item, int) and 0 < item <= limit
                            for item, limit in zip(dimensions, (206, 206, 59), strict=True)),
                        'member shape exceeds locked band or rectangle')
                size = 4 * math_prod(dimensions)
                grids.append(validate_grid(header, data, base_wcs, circle_bounds))
                grids_headers.append(header)
                data_bytes += size
            require(handle.tell() + size + padding(size) <= path.stat().st_size, 'declared FITS section exceeds member')
            finish_fits_hdu(handle, header, raw, size)
            report[role] = {'raw_header_sha256': header_sha, 'data_storage_bytes': size,
                            'checksum': header['CHECKSUM'], 'datasum': header['DATASUM']}
        require(handle.tell() == path.stat().st_size, 'trailing bytes or undeclared HDUs')
    first, second = grids
    axis_names = (
        'NAXIS', 'WCSAXES', 'RADESYS', 'RADECSYS', 'EQUINOX', 'SPECSYS', 'SSYSOBS',
        *(f'{kind}{i}' for kind in ('NAXIS', 'CTYPE', 'CUNIT', 'CRPIX', 'CRVAL', 'CDELT', 'CROTA')
          for i in range(1, 4)),
        *(f'{matrix}{i}_{j}' for matrix in ('CD', 'PC') for i in range(1, 4) for j in range(1, 4)),
    )
    require(all(grids_headers[0].get(key) == grids_headers[1].get(key) for key in axis_names),
            'DATA/STAT WCS cards differ')
    require(first['xy_half_open'] == second['xy_half_open'] and
            first['channels_half_open'] == second['channels_half_open'], 'DATA and STAT differ')
    report.update(first, raw_data_stat_bytes=data_bytes)
    return report

def math_prod(values):
    return values[0] * values[1] * values[2]

def setup_source():
    html = ROOT / 'arp256-south-combined-hdr.html'
    require(sha(html) == PLAN['source_public_header_receipts_sha256'][html.name], 'parent header digest mismatch')
    original, data, variance = get_cards(html)
    for key in PROVENANCE_KEYS:
        require(key in original, f'parent provenance absent: {key}')
    model = strict_wcs(data)
    yy, xx = np.indices((data['NAXIS2'], data['NAXIS1']))
    ra, dec, rad = PLAN['circle_icrs_deg']
    centre = SkyCoord(ra, dec, unit='deg', frame='icrs')
    in_circle = centre.separation(model.celestial.pixel_to_world(xx, yy)).deg <= rad
    ys, xs = np.nonzero(in_circle)
    circle_bounds = (int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1))
    return original, data, variance, model, circle_bounds

def bounded_expansion(path, info, offset, member):
    digest = hashlib.sha256()
    size = 0
    crc = 0
    decoder = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    with path.open('rb') as compressed, member.open('xb') as output:
        compressed.seek(offset)
        remaining = info.compress_size
        while remaining:
            raw = raw_read(compressed, min(remaining, 32 * 1024))
            remaining -= len(raw)
            if decoder is None:
                chunk = raw
            else:
                chunk = decoder.decompress(raw, info.file_size - size + 1)
                require(not decoder.unconsumed_tail and not decoder.unused_data
                        and (not decoder.eof or remaining == 0), 'ZIP deflate has extra or oversized bytes')
            size += len(chunk)
            require(size <= info.file_size, 'ZIP expanded beyond declared bound')
            crc = zlib.crc32(chunk, crc)
            digest.update(chunk)
            output.write(chunk)
    require((decoder is None or decoder.eof) and size == info.file_size and crc == info.CRC,
            'ZIP member expansion length, end marker, or CRC mismatch')
    return digest.hexdigest()

def verify_archive(path, scratch, expected_wire):
    require(path.stat().st_size == expected_wire <= BODY_CAP, 'unexpected ZIP wire length')
    source = setup_source()
    reports = {}
    with zipfile.ZipFile(path) as archive:
        entries = validate_zip_structure(path, archive)
    for info, offset in entries:
        with tempfile.TemporaryDirectory(dir=scratch) as work:
            member = Path(work) / 'member.fits'
            digest = bounded_expansion(path, info, offset, member)
            reports[info.filename] = verify_fits(member, digest, source)
    require({item['channels_half_open'] for item in reports.values()} == set(WINDOWS),
            'bundle lacks one-to-one exact band membership')
    require(len({item['xy_half_open'] for item in reports.values()}) == 1, 'member footprints differ')
    require(sum(item['raw_data_stat_bytes'] for item in reports.values()) <= RAW_CAP, 'total sample cap exceeded')
    require(sum(item['size_bytes'] for item in reports.values()) <= BODY_CAP, 'unique expanded cap exceeded')
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    return {'archive_sha256': digest, 'wire_bytes': path.stat().st_size, 'members': reports,
            'interpreted_science_samples': 0, 'science_analysis_admitted': False}

if __name__ == '__main__':
    target = Path(sys.argv[1]).resolve(strict=True)
    require(target == (ROOT / 'quarantine' / 'archive.zip').resolve(), 'outside local experiment quarantine')
    receipt = json.loads((target.parent / 'staging-receipt.json').read_text())
    require(receipt['disposition'] == 'complete_quarantine_only', 'staging receipt failed')
    verified = verify_archive(target, target.parent, HEAD['reported_total_bytes'])
    require(receipt['archive_sha256'] == verified['archive_sha256']
            and receipt['bytes_staged'] == verified['wire_bytes'], 'staged archive digest or count changed')
    print(json.dumps(verified, indent=2))
