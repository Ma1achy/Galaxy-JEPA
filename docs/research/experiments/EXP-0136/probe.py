"""Retrieve native FITS header blocks without decompressing image bytes."""
import json
from hashlib import sha256
from pathlib import Path
import re
import sys
import zlib

from astropy.io.fits import Header
import requests

IRAM = 'https://www.iram.fr/ILPA/LP003/30M%2BPDBI/1ARCSEC/'
NAMES = {
    'moment': 'paws-pdbi%2B30m-12co10-1as-mom0.fits.gz',
    'cube': 'paws-pdbi%2B30m-12co10-1as-cube.fits.gz',
}
RETAIN = ('SIMPLE', 'NAXIS', 'NAXIS1', 'NAXIS2', 'NAXIS3', 'NAXIS4', 'BITPIX', 'BUNIT',
          'BMAJ', 'BMIN', 'BPA', 'OBJECT', 'RADESYS', 'EQUINOX', 'CTYPE1', 'CTYPE2', 'CTYPE3',
          'CTYPE4', 'CRVAL1', 'CRVAL2', 'CRVAL3', 'CRVAL4', 'CRPIX1', 'CRPIX2', 'CRPIX3',
          'CRPIX4', 'CDELT1', 'CDELT2', 'CDELT3', 'CDELT4', 'CROTA1', 'CROTA2',
          'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2', 'PC1_1', 'PC1_2', 'PC2_1', 'PC2_2',
          'RESTFRQ', 'SPECSYS', 'VELREF', 'DATAMIN', 'DATAMAX')


def native_header(product, folder):
    decoder = zlib.decompressobj(31)
    previous = b''
    header = b''
    url = IRAM + NAMES[product]
    response_end = 0
    with requests.Session() as session:
        for block in range(24):
            while len(previous) < 2880:
                raw = decoder.unconsumed_tail
                if not raw:
                    start = response_end
                    end = start + 127
                    with session.get(url, headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},
                                     stream=True, timeout=12) as response:
                        content_range = response.headers.get('Content-Range', '')
                        if response.status_code != 206 or not re.fullmatch(rf'bytes {start}-{end}/\d+', content_range):
                            return {'status':'refused safe exact range, body unopened','http_status':response.status_code,
                                    'content_range':content_range, 'url':url}
                        raw = response.raw.read(128)
                        assert len(raw) == 128
                        response_end = end + 1
                previous += decoder.decompress(raw, 2880-len(previous))
            header += previous
            if any(previous[i:i+8] == b'END     ' for i in range(0,2880,80)):
                fits = Header.fromstring(header.decode('ascii'))
                assert fits['SIMPLE'] and fits['NAXIS1'] == 935 and fits['NAXIS2'] == 601
                (folder/f'{product}.header').write_bytes(header)
                return {'status':'native FITS header only', 'url':url,
                        'compressed_prefix_bytes_requested':response_end,
                        'clean_header_sha256':sha256(header).hexdigest(),
                        'header_bytes':len(header), 'compressed_object_size_bytes':int(content_range.split('/')[-1]),
                        'file_header':{key:fits[key] for key in RETAIN if key in fits}}
            previous = b''
    raise ValueError(f'No primary FITS END found in 24 blocks for {product}')


def main():
    output = Path(sys.argv[1])
    record = {product:native_header(product, output) for product in NAMES}
    (output/'native_probe.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
