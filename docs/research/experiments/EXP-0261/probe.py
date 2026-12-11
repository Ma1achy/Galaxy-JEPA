"""Exact FITS header byte-range metadata only. Never follow any request to a scientific payload."""
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from astropy.io.fits import Header
import requests

OUT=Path(__file__).resolve().parent
BLOCK=2880
CAP=96
HEADERS={'Accept-Encoding':'identity','User-Agent':'Rosse astronomical FITS metadata-only audit'}
ENDPOINTS={'s3.data.aip.de','dataportal.eso.org'}
class BadProduct(Exception):pass


def same_identity(old,new):
    return old is None or old==new


def block(session,url,start,prior):
    stop=start+BLOCK-1
    request_headers={**HEADERS,'Range':f'bytes={start}-{stop}'}
    with session.get(url,headers=request_headers,timeout=(12,15),stream=True,allow_redirects=False) as response:
        h={k.lower():v for k,v in response.headers.items()}
        length=h.get('content-length')
        matching=re.fullmatch(r'bytes ([0-9]+)-([0-9]+)/([0-9]+)',h.get('content-range',''))
        if response.status_code!=206 or not matching or int(matching.group(1))!=start or int(matching.group(2))!=stop:
            raise BadProduct({'status':response.status_code,'range':request_headers['Range'],
                  'content_range':h.get('content-range'),'length':length,'location':h.get('location'),
                  'bytes_read':0,'reason':'no exact 206; response body left unopened'})
        expected=(int(matching.group(3)),h.get('etag'),h.get('last-modified'))
        if not same_identity(prior,expected) or h.get('content-encoding','identity')!='identity' or (length and int(length)!=BLOCK):
            raise BadProduct({'status':response.status_code,'range':request_headers['Range'],'bytes_read':0,
                   'reason':'nonidentity transfer encoding, length, or source validation mismatch'})
        payload=response.raw.read(BLOCK,decode_content=False)
        if len(payload)!=BLOCK:
            raise BadProduct({'status':response.status_code,'range':request_headers['Range'],
                   'bytes_read':len(payload),'reason':'short range read'})
    return payload,expected


def capture(session,url):
    parsed=urlsplit(url)
    if parsed.scheme!='https' or parsed.hostname not in ENDPOINTS:
        raise BadProduct({'reason':'URL outside preregistered official asset hosts'})
    counts=0
    collected=[]
    prior=None
    while len(collected)<2:
        start=counts*BLOCK
        data=b''
        while counts<CAP:
            buffer,prior=block(session,url,counts*BLOCK,prior)
            counts+=1
            data+=buffer
            if any(buffer[i:i+80]==b'END'+b' '*77 for i in range(0,BLOCK,80)):
                break
        else:
            raise BadProduct({'bytes_read':counts*BLOCK,'reason':'no FITS END within header cap'})
        line0=data[:8].strip()
        if line0!=(b'SIMPLE' if not collected else b'XTENSION'):
            raise BadProduct({'bytes_read':counts*BLOCK,'reason':'unexpected FITS header identity'})
        h=Header.fromstring(data.decode('ascii'),sep='')
        collected.append((start,data,h))
        if not(len(collected)==1 and h.get('NAXIS')==0 and h.get('EXTEND') is True):
            break
    return collected,prior


def main():
    if not all(sha256((OUT/n).read_bytes()).hexdigest()==v for v,n in
               (l.split(maxsplit=1) for l in (OUT/'design.sha256').read_text().splitlines())):
        raise SystemExit('The design and URL list must match their freeze digests.')
    candidates=json.loads((OUT/'products.json').read_text())
    candidates.pop('goal')
    keys=('NAXIS','NAXIS1','NAXIS2','NAXIS3','BITPIX','XTENSION','BUNIT','OBJECT','TARGET','EXTNAME',
          'DATE-OBS','INSTRUME','PROG_ID','WCSAXES','RADESYS','EQUINOX','CTYPE1','CTYPE2','CTYPE3',
          'CUNIT1','CUNIT2','CUNIT3','CRVAL1','CRVAL2','CRVAL3','CRPIX1','CRPIX2','CRPIX3','CDELT1',
          'CDELT2','CDELT3','CD1_1','CD1_2','CD2_1','CD2_2','CD3_3','PC1_1','PC1_2','PC2_1','PC2_2',
          'BMAJ','BMIN','BPA','PSF_FWHM','SPEC_RES','S_REGION','ORIGIN','DATAMIN','DATAMAX')
    with requests.Session() as session:
        result={}
        for name,url in candidates.items():
            try:
                headers,identity=capture(session,url)
                result[name]={'url':url,'source_bytes':identity[0],'etag':identity[1],'last_modified':identity[2],
                              'headers':[],'uncompressed_header_bytes':sum(len(h[1]) for h in headers),
                              'science_payload_bytes_read':0}
                for num,(start,data,h) in enumerate(headers):
                    (OUT/f'{name}-hdu{num}.header').write_bytes(data)
                    result[name]['headers'].append({'byte_start':start,'byte_end_inclusive':start+len(data)-1,
                        'sha256':sha256(data).hexdigest(),'values':{key:h[key] for key in keys if key in h}})
                print(name,'exact header',result[name]['uncompressed_header_bytes'],flush=True)
            except (BadProduct,requests.RequestException,ValueError) as error:
                result[name]={'url':url,'blocked':error.args[0] if isinstance(error,BadProduct) else str(error),
                              'science_payload_bytes_read':0}
                print(name,'blocked',result[name]['blocked'],flush=True)
            (OUT/'probe-report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
