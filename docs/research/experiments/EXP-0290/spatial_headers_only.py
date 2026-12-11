"""Localize the already observed extent rejection using PRIMARY and DATA header bytes only."""
import hashlib
import json
from pathlib import Path
import zlib
import zipfile

import numpy as np
from astropy.coordinates import SkyCoord

from verify_bundle import PLAN, EPSILON, read_fits_header, require, setup_source, strict_wcs, validate_zip_structure

ROOT = Path(__file__).resolve().parent

class HeaderBytes:
    """Stop raw deflate output exactly at the client's requested FITS header boundary."""
    def __init__(self, handle, offset, count):
        self.handle = handle
        self.handle.seek(offset)
        self.remaining = count
        self.decoder = zlib.decompressobj(-15)
        self.saved_compressed = b''
        self.decoded_bytes = 0

    def read(self, size):
        result = bytearray()
        while len(result) < size:
            if self.saved_compressed:
                piece = self.saved_compressed
            else:
                require(self.remaining > 0, 'compressed member ended before headers')
                piece = self.handle.read(1)
                require(len(piece) == 1, 'short raw member')
                self.remaining -= 1
            result.extend(self.decoder.decompress(piece, size - len(result)))
            self.saved_compressed = self.decoder.unconsumed_tail
        self.decoded_bytes += len(result)
        return bytes(result)

def main():
    path = ROOT / 'quarantine/archive.zip'
    receipt = json.loads((path.parent / 'staging-receipt.json').read_text())
    require(receipt['disposition'] == 'complete_quarantine_only', 'staging receipt failed')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    require(digest == receipt['archive_sha256'] and path.stat().st_size == receipt['bytes_staged'],
            'archive no longer matches receipt')
    _, parent, _, parent_wcs, expected_bounds = setup_source()
    ys, xs = np.indices((parent['NAXIS2'], parent['NAXIS1']))
    ra, dec, radius = PLAN['circle_icrs_deg']
    circle = SkyCoord(ra, dec, unit='deg', frame='icrs').separation(
        parent_wcs.celestial.pixel_to_world(xs, ys)).deg <= radius
    with zipfile.ZipFile(path) as archive:
        members = validate_zip_structure(path, archive)
    results = {}
    for member, offset in members:
        require(member.compress_type == zipfile.ZIP_DEFLATED, 'only exact observed deflate identities admitted')
        with path.open('rb') as compressed:
            stream = HeaderBytes(compressed, offset, member.compress_size)
            primary, primary_raw = read_fits_header(stream)
            require(primary.get('NAXIS') == 0 and not primary.get('GROUPS'), 'primary not empty')
            require(primary.get('ARCFILE') == PLAN['source'] + '.fits', 'wrong parent')
            data, data_raw = read_fits_header(stream)
            require(data['EXTNAME'] == 'DATA' and data['XTENSION'] == 'IMAGE', 'wrong first image header')
            require(stream.decoded_bytes == len(primary_raw) + len(data_raw), 'decoded beyond exact headers')
        ny, nx = data['NAXIS2'], data['NAXIS1']
        yy, xx = np.indices((ny, nx))
        member_wcs = strict_wcs(data)
        px, py = parent_wcs.celestial.world_to_pixel(member_wcs.celestial.pixel_to_world(xx, yy))
        dx, dy = int(np.rint(np.median(px - xx))), int(np.rint(np.median(py - yy)))
        error = float(max(np.max(abs(px - xx - dx)), np.max(abs(py - yy - dy))))
        require(error < EPSILON, 'spatial axes are not native')
        bbox = (dx, dy, dx + nx, dy + ny)
        mask = circle & ((xs < bbox[0]) | (ys < bbox[1]) | (xs >= bbox[2]) | (ys >= bbox[3]))
        coords_y, coords_x = np.nonzero(mask)
        results[member.filename] = {
            'data_native_xy_bbox_half_open': bbox,
            'spatial_native_alignment_max_error_px': error,
            'missing_intended_circle_centres': len(coords_y),
            'missing_y_native_range_inclusive': [int(coords_y.min()), int(coords_y.max())] if len(coords_y) else None,
            'missing_y_distinct_rows': len(set(coords_y.tolist())),
            'inside_predeclared_transport_xy': all(
                bbox[i] >= PLAN['future_circle_bbox_plus_2pix_xy_half_open'][i]
                and bbox[i + 2] <= PLAN['future_circle_bbox_plus_2pix_xy_half_open'][i + 2]
                for i in (0, 1)
            ),
            'missing_x_native_range_inclusive': [int(coords_x.min()), int(coords_x.max())] if len(coords_x) else None,
            'primary_data_header_bytes_inflated': stream.decoded_bytes,
            'primary_header_sha256': hashlib.sha256(primary_raw).hexdigest(),
            'data_header_sha256': hashlib.sha256(data_raw).hexdigest(),
        }
    print(json.dumps({
        'archive_sha256': digest,
        'intended_circle_centres': int(circle.sum()),
        'intended_circle_native_xy_bbox_half_open': expected_bounds,
        'members': results,
        'extent_gate_failed': any(row['missing_intended_circle_centres'] for row in results.values()),
        'science_payload_bytes_decompressed_by_this_diagnostic': 0,
        'science_samples_interpreted': 0,
        'spectral_variance_and_parent_checks_not_claimed': True,
    }, indent=2))

if __name__ == '__main__':
    main()
