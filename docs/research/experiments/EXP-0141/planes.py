"""Read MAST ancillary headers by skipping complete FITS data arrays."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from astropy.io.fits import Header
import numpy as np
import requests


def planes(band, record, directory):
    url=record['url']
    image_header=Header.fromstring((directory/f'{band}-hdu1.header').read_text('ascii'))
    def array_bytes(header):
        size=int(np.prod([header[f'NAXIS{i+1}'] for i in range(header['NAXIS'])],dtype=np.int64))
        return (size*abs(header['BITPIX'])//8+header['PCOUNT'])*header['GCOUNT']
    def padded(size):
        return ((size+2879)//2880)*2880
    index=record['header_bytes_consumed_before_science']+padded(array_bytes(image_header))
    results={}
    with requests.Session() as session:
        while index<record['size_bytes']:
            start=index
            raw=b''
            while True:
                stop=index+2879
                with session.get(url,headers={'Range':f'bytes={index}-{stop}','Accept-Encoding':'identity'},
                                 stream=True,timeout=12) as response:
                    wanted=rf'bytes {index}-{stop}/{record["size_bytes"]}'
                    assert response.status_code==206 and re.fullmatch(wanted,response.headers.get('Content-Range',''))
                    block=response.raw.read(2880)
                assert len(block)==2880
                index=stop+1
                raw+=block
                if any(block[i:i+8]==b'END     ' for i in range(0,2880,80)):
                    break
            h=Header.fromstring(raw.decode('ascii'))
            name=h['EXTNAME']
            (directory/f'{band}-{name}.header').write_bytes(raw)
            results[name]={'header_start':start,'data_start':index,'header_sha256':sha256(raw).hexdigest(),
                           'BITPIX':h['BITPIX'],'NAXIS':h['NAXIS'],
                           'shape_xy_planes':[h[f'NAXIS{i+1}'] for i in range(h['NAXIS'])],
                           'BUNIT':h.get('BUNIT'),'data_bytes':array_bytes(h)}
            index+=padded(array_bytes(h))
    assert index==record['size_bytes']
    return band,results


def main():
    directory=Path(sys.argv[1])
    source=json.loads((directory/'headers.json').read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=dict(pool.map(lambda kv:planes(*kv,directory),source.items()))
    (directory/'planes.json').write_text(json.dumps(results,indent=2)+'\n')
    print({band:list(p) for band,p in results.items()})


if __name__=='__main__':
    main()
