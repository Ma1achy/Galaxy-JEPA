"""Probe official DR17 frame and psField metadata without opening arrays."""
from bz2 import BZ2Decompressor
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from astropy.io.fits import Header
import requests

out=Path(sys.argv[1])
pre=json.loads((out/'preflight.json').read_text())
ranks=sorted(pre['tested'],key=lambda x:x['minimum_corpus_angular_clearance_arcsec'],reverse=True)
selected=ranks[:3]
KEYS=('NAXIS','NAXIS1','NAXIS2','BITPIX','FILTER','RUN','RERUN','CAMCOL','FRAME','FIELD','ORIGIN',
      'NMGY','BUNIT','EQUINOX','RADESYS','RADECSYS','CTYPE1','CTYPE2','CRVAL1','CRVAL2','CRPIX1','CRPIX2',
      'CDELT1','CDELT2','CD1_1','CD1_2','CD2_1','CD2_2','DATE-OBS')


def probe(url, product, label):
    compressed=product=='frame'
    main=url
    history=[]
    for url in (main,main.replace('data.sdss.org','dr17.sdss.org')):
        raw=b''
        chunk=b''
        offset=0
        if compressed:
            decoder=BZ2Decompressor()
        with requests.Session() as s:
            for i in range(48):
                while len(chunk)<2880:
                    size=65536 if compressed else 2880
                    if not compressed or decoder.needs_input:
                        start=offset
                        end=start+size-1
                        try:
                            with s.get(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=10) as r:
                                content_range=r.headers.get('Content-Range','')
                                if r.status_code!=206 or not re.fullmatch(rf'bytes {start}-{end}/\d+',content_range):
                                    history.append({'url':url,'status':r.status_code,'content_range':content_range,'body_opened':False})
                                    break
                                payload=r.raw.read(size)
                                assert len(payload)==size
                        except (requests.RequestException,ValueError,OSError) as exc:
                            history.append({'url':url,'error':str(exc)});break
                        offset=end+1
                    else:
                        payload=b''
                    chunk+=decoder.decompress(payload,max_length=2880-len(chunk)) if compressed else payload
                    if offset>3_000_000:
                        raise ValueError('Compressed metadata read ceiling reached')
                if len(chunk)!=2880:
                    break
                raw+=chunk
                if any(chunk[j:j+8]==b'END     ' for j in range(0,2880,80)):
                    h=Header.fromstring(raw.decode('ascii'))
                    (out/f'{label}-{product}.header').write_bytes(raw)
                    return {'url':url,'header_sha256':sha256(raw).hexdigest(),'header_bytes':len(raw),
                            'file_size':int(content_range.split('/')[-1]),'prefix_bytes_requested':offset,
                            'no_pixel_or_coefficient_array_decoded':True,'headers':{k:h[k] for k in KEYS if k in h},'prior_attempts':history}
                chunk=b''
    return {'blocked':'No exact-range FITS metadata from public URLs','attempts':history}


def job(row):
    run,cam,field,rerun=[row[key] for key in ('run','camcol','field','rerun')]
    begin='https://data.sdss.org/sas/dr17/eboss/'
    links={'frame':f'{begin}photoObj/frames/{rerun}/{run}/{cam}/frame-r-{run:06d}-{cam}-{field:04d}.fits.bz2',
           'psfield':f'{begin}photo/redux/{rerun}/{run}/objcs/{cam}/psField-{run:06d}-{cam}-{field:04d}.fit'}
    oid=row['object_id']
    return oid,{p:probe(uri,p,oid) for p,uri in links.items()}

with ThreadPoolExecutor(max_workers=3) as pool:
    result=dict(pool.map(job,selected))
(out/'native_headers.json').write_text(json.dumps(result,indent=2)+'\n')
for key,v in result.items():
    print(key,{name:[r.get('header_bytes'),r.get('blocked'),r.get('attempts')] for name,r in v.items()})
