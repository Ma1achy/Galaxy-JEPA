"""Offline manufactured byte and geometry witnesses. No observation samples."""
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from astropy.io import fits

import verify_bundle as check

def fixture(path, y_origin=134, duplicate=False, corrupt=False, off_band=False, variance_shift=False, compression=zipfile.ZIP_STORED):
    parent, data, stat, _, _ = check.setup_source()
    primary = fits.PrimaryHDU(header=parent)
    names = (f'{check.NAME}_cut{n}.fits' for n in range(3))
    windows = list(check.WINDOWS)
    if duplicate:
        windows[-1] = windows[0]
    with zipfile.ZipFile(path, 'w', compression=compression) as members:
        for count, ((lower, upper), name) in enumerate(zip(windows, names, strict=True)):
            hdu_list = [primary.copy()]
            for idx, ref in enumerate((data, stat)):
                header = ref.copy()
                header['CRPIX1'] -= 93
                header['CRPIX2'] -= y_origin
                header['CRPIX3'] -= lower + int((off_band and count == 0) or
                                               (variance_shift and count == 0 and idx == 1))
                samples = np.full((upper - lower, 200, 200), 1.0, dtype='float32')
                hdu_list.append(fits.ImageHDU(data=samples, header=header, name=ref['EXTNAME']))
            temporary = path.parent / 'synthetic.fits'
            fits.HDUList(hdu_list).writeto(temporary, checksum=True, overwrite=True)
            contents = bytearray(temporary.read_bytes())
            if corrupt and count == 0:
                contents[-4000] ^= 1
            members.writestr(name, contents)

with tempfile.TemporaryDirectory() as scratch:
    root = Path(scratch)
    path = root / 'mock.zip'
    fixture(path)
    result = check.verify_archive(path, root, path.stat().st_size)
    assert result['science_analysis_admitted'] is False
    assert result['interpreted_science_samples'] == 0 and len(result['members']) == 3
    print('valid_complete_circle_and_channels: PASS')
    cases = [
        ({'y_origin': 133}, 'does not cover all intended'),
        ({'duplicate': True}, 'one-to-one'),
        ({'off_band': True}, 'outside exact'),
        ({'variance_shift': True}, 'outside exact'),
        ({'corrupt': True}, 'DATASUM mismatch'),
    ]
    for changes, message in cases:
        fixture(path, **changes)
        try:
            check.verify_archive(path, root, path.stat().st_size)
        except ValueError as failure:
            assert message in str(failure), str(failure)
            print(f'{next(iter(changes))}: rejected as expected')
        else:
            raise AssertionError('malformed fixture accepted')

    fixture(path, compression=zipfile.ZIP_DEFLATED)
    assert len(check.verify_archive(path, root, path.stat().st_size)['members']) == 3
    print('valid_deflated_snapshot: PASS')
    with path.open('ab') as output:
        output.write(b'unknown')
    try:
        check.verify_archive(path, root, path.stat().st_size)
    except ValueError as failure:
        assert 'trailer' in str(failure), str(failure)
        print('trailing_unlinked_bytes: rejected as expected')
    else:
        raise AssertionError('trailing bytes accepted')
