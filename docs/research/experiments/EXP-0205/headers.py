"""Metadata-only JWST image FITS boundary walk for the three frozen Orion Bar products."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlencode

from astropy.io.fits import Header
import requests

root = Path(__file__).resolve().parent
workspace, prior, prereg = map(Path,sys.argv[1:4])
subprocess.run(['sh',str(prereg/'replay.sh'),str(workspace),str(prior)],check=True)
records = json.loads((root/'products.json').read_text())
m = json.loads((prior/'mast.json').read_text())
assert all(v['dataRights']=='PUBLIC' and v in m['records'] for v in records.values())
bands = ('F212N','F210M','F770W')
headers = root/'fits-headers'
headers.mkdir(exist_ok=True)
blocksize = 2880
prefix = 'https://stpubdata.s3.amazonaws.com/jwst/public/jw01288/L3/t/'
mast = 'https://mast.stsci.edu/api/v0.1/Download/file?'
keys = ('TELESCOP','INSTRUME','EXP_TYPE','PROGRAM','OBSERVTN','TARGNAME','FILENAME','GRATING','FILTER',
        'PIXAR_SR','PIXAR_A2','PHOTMJSR','TUNIT1','CAL_VER','CRDS_CTX','CRDS_VER','SDP_VER','DATAMODL','S_WAVCOR','S_CUBEBL','S_RESAMP','S_REGION',
        'EXTNAME','XTENSION','NAXIS','NAXIS1','NAXIS2','NAXIS3','BITPIX','BSCALE','BZERO','BUNIT',
        'PCOUNT','GCOUNT','WCSAXES','RADESYS','EQUINOX','CTYPE1','CTYPE2','CTYPE3',
        'CUNIT1','CUNIT2','CUNIT3','CRVAL1','CRVAL2','CRVAL3','CRPIX1','CRPIX2','CRPIX3',
        'CDELT1','CDELT2','CDELT3','PC1_1','PC1_2','PC1_3','PC2_1','PC2_2','PC2_3','PC3_1','PC3_2','PC3_3',
        'PS3_0','PS3_1','PV3_1','PV3_2','TFIELDS','TTYPE1','TFORM1')


def probe(url,band,expected_name):
    result = {'url':url,'header_bytes':0,'hdus':[]}
    raw_headers={}
    offset=0
    length=None
    etag=None
    with requests.Session() as session:
        for index in range(18):
            first=offset
            raw=bytearray()
            for _ in range(48):
                stop=offset+blocksize-1
                with session.get(url,headers={'Range':f'bytes={offset}-{stop}','Accept-Encoding':'identity'},
                                 allow_redirects=False,stream=True, timeout=18) as response:
                    accepted=response.headers.get('Content-Range','')
                    fmt=re.fullmatch(rf'bytes {offset}-{stop}/([0-9]+)',accepted)
                    if response.status_code != 206 or not fmt or response.url!=url:
                        return {**result,'state':'exact range refused; response body unopened',
                                'http':response.status_code,'content_range':accepted,'attempted_offset':offset},{}
                    current_length=int(fmt[1])
                    current_tag=response.headers.get('ETag')
                    if length is not None and (length!=current_length or etag!=current_tag):
                        raise ValueError('FITS object changed between header requests')
                    length=current_length
                    etag=current_tag
                    data=response.raw.read(blocksize)
                    if len(data)!=blocksize:
                        raise ValueError('Truncated FITS header')
                result['header_bytes']+=len(data)
                raw.extend(data)
                offset+=blocksize
                if any(data[i:i+8]==b'END     ' for i in range(0,blocksize,80)):
                    break
            else:
                raise ValueError('FITS header exceeds allowed block count')
            h=Header.fromstring(bytes(raw).decode('ascii'))
            if index==0:
                if not h.get('SIMPLE') or h.get('NAXIS')!=0 or h.get('PROGRAM') not in ('01288','1288',1288):
                    raise ValueError('Wrong public programme or unexpected primary FITS storage')
                instrument='MIRI' if band=='F770W' else 'NIRCAM'
                if h['INSTRUME']!=instrument or h['FILTER']!=band or h.get('FILENAME')!=expected_name:
                    raise ValueError('Unexpected JWST imaging data product identity')
            if h.get('ZIMAGE',False):
                raise ValueError('Unexpected compressed FITS image; no science accessed')
            n=h['NAXIS']
            count=math.prod(h[f'NAXIS{i}'] for i in range(1,n+1)) if n else 0
            g=h.get('GCOUNT',1)
            p=h.get('PCOUNT',0)
            bitpix=h['BITPIX']
            if g!=1 or bitpix not in (8,16,32,64,-32,-64):
                raise ValueError('Unsupported FITS storage')
            size=(count+p)*abs(bitpix)//8
            next_offset=offset+((size+blocksize-1)//blocksize)*blocksize
            if next_offset>length:
                raise ValueError('Header-described HDU exceeds FITS bytes')
            ext=h.get('EXTNAME','PRIMARY')
            raw_headers[f'{band}-{index:02}-{ext}.header']=bytes(raw)
            result['hdus'].append({'header_start':first,'data_start':offset,'data_bytes':size,'next_header':next_offset,
                                   'sha256':sha256(raw).hexdigest(),'keywords':{k:h[k] for k in keys if k in h}})
            if next_offset==length:
                result.update({'state':'complete header read only','file_bytes':length,'etag':etag})
                return result,raw_headers
            offset=next_offset
    raise ValueError('Too many FITS HDUs')


def one(band):
    rec=records[band]
    filename=rec['dataURL'].rsplit('/',1)[-1]
    assert filename.startswith(('jw01288-o001_t011_nircam_','jw01288-o015_t012_miri_')) and filename.endswith('_i2d.fits')
    candidates=(prefix+filename,mast+urlencode({'uri':rec['dataURL']}))
    attempts=[]
    for url in candidates:
        try:
            value, data=probe(url,band,filename)
            if value['state']=='complete header read only':
                for name,h in data.items():
                    assert re.fullmatch(r'[A-Z0-9_-]+\.header',name)
                    (headers/name).write_bytes(h)
                return band,{**value,'prior_attempts':attempts}
            attempts.append({k:x for k,x in value.items() if k!='hdus'})
        except (requests.RequestException, ValueError, KeyError) as error:
            attempts.append({'url':url,'state':'rejected','reason':str(error)})
    return band,{'state':'unavailable','attempts':attempts}


with ThreadPoolExecutor(max_workers=3) as pool:
    result = dict(pool.map(one,bands))
(root/'headers.json').write_text(json.dumps(result,indent=2)+'\n')
for band,record in result.items():
    print(band,record['state'],record.get('file_bytes'),record.get('attempts'))
