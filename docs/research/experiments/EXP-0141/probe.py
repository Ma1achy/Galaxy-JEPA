"""Read uncompressed JWST primary and SCI FITS metadata blocks only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlencode

from astropy.io.fits import Header
import requests

BASE='https://mast.stsci.edu/api/v0.1/Download/file?'
S3='https://stpubdata.s3.amazonaws.com/jwst/public/jw01783/L3/t/'
KEYS=('NAXIS','NAXIS1','NAXIS2','XTENSION','EXTNAME','BITPIX','PCOUNT','GCOUNT','SCI','BUNIT','PHOTMJSR',
      'PIXAR_SR','PIXAR_A2','FILTER','PUPIL','CAL_VER','CRDS_VER','CRDS_CTX','DATE','TARGNAME','EXPTIME',
      'RA_REF','DEC_REF','V2_REF','V3_REF','ROLL_REF','RADESYS','EQUINOX','CTYPE1','CTYPE2','CRVAL1','CRVAL2',
      'CRPIX1','CRPIX2','CDELT1','CDELT2','PC1_1','PC1_2','PC2_1','PC2_2','WCSAXES','S_REGION')


def header_probe(url):
    bytes_read=0
    hdus=[]
    raw=b''
    with requests.Session() as session:
        for j in range(64):
            start=j*2880
            end=start+2879
            with session.get(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},
                             stream=True,timeout=12) as response:
                accepted=response.headers.get('Content-Range','')
                if response.status_code != 206 or not re.fullmatch(rf'bytes {start}-{end}/\d+',accepted):
                    return {'url':url,'status':'Range exact response required, body unopened for failed request',
                            'http_status':response.status_code,'content_range':accepted}
                content=response.raw.read(2880)
                assert len(content)==2880
                raw+=content
                bytes_read+=len(content)
            if not any(content[i:i+8]==b'END     ' for i in range(0,2880,80)):
                continue
            h=Header.fromstring(raw.decode('ascii'))
            hdus.append((h,raw))
            if len(hdus)==1:
                assert h['SIMPLE'] and h['NAXIS']==0
                raw=b''
            else:
                assert h['EXTNAME']=='SCI' and h['NAXIS']==2
                return {'url':url,'status':'primary and SCI header blocks only',
                        'size_bytes':int(accepted.split('/')[-1]),'header_bytes_consumed_before_science':bytes_read,
                        'metadata':[{k:h[k] for k in KEYS if k in h} for h,_ in hdus]},hdus
    raise ValueError(f'FITS header boundary could not be identified {url}')


def main():
    folder=Path(sys.argv[1])
    rows=json.loads((folder/'records.json').read_text())['observations']
    def one(row):
        name=row['filters']
        attempts=[]
        for url in (S3+row['dataURL'].rsplit('/',1)[-1], BASE+urlencode({'uri':row['dataURL']})):
            try:
                result=header_probe(url)
                if isinstance(result,tuple):
                    record,hdus=result
                    record['prior_attempts']=attempts
                    for i,(_,raw) in enumerate(hdus):
                        (folder/f'{name}-hdu{i}.header').write_bytes(raw)
                        record[f'hdu{i}_sha256']=sha256(raw).hexdigest()
                    return name,record
                attempts.append(result)
            except (ValueError,requests.RequestException) as exc:
                attempts.append({'url':url,'error':str(exc)})
        return name,{'status':'no matching header Range source','attempts':attempts}
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=dict(pool.map(one,rows))
    (folder/'headers.json').write_text(json.dumps(results,indent=2)+'\n')
    print({k:[v['status'],v.get('size_bytes'),v.get('attempts')] for k,v in results.items()})


if __name__=='__main__':
    main()
