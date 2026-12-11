"""Fetch FITS primary header blocks only, refusing servers that ignore Range."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re

from astropy.io.fits import Header
import requests

p=Path(__file__).parent
sings='https://irsa.ipac.caltech.edu/data/SPITZER/SINGS/galaxies/ngc5194/Ancillary/'
heritage='https://archive.stsci.edu/pub/hlsp/m51/version1/'
urls={f'sings_{n}':sings+f'ngc5194_{n}_dr4.fits' for n in ('HA_SUB','R','I')}
urls.update({f'hst_{n}':heritage+f'h_m51_{n}_s05_drz_{t}.fits' for n,t in [('v','sci'),('h','sci'),('i','sci')]})
keys='NAXIS NAXIS1 NAXIS2 BITPIX BUNIT OBJECT FILTER FILTER1 FILTER2 DATE-OBS EXPTIME TELESCOPE INSTRUME ORIENTAT PHOTFLAM PHOTBW PHOTPLAM MAGZP EPOCH RADESYS CTYPE1 CTYPE2 CRPIX1 CRPIX2 CRVAL1 CRVAL2 CDELT1 CDELT2 CD1_1 CD1_2 CD2_1 CD2_2 CROTA2 EQUINOX'.split()

def read(item):
 name,url=item
 raw=b''
 for i in range(96):
  start=2880*i; stop=start+2879
  with requests.get(url,headers={'Range':f'bytes={start}-{stop}','Accept-Encoding':'identity'},stream=True,timeout=16) as response:
   content=response.headers.get('Content-Range','')
   if response.status_code != 206 or not re.match(rf'bytes {start}-{stop}/\d+$',content):
    return name,dict(url=url,status=response.status_code,range=content,result='range refused or response mismatch, body unopened')
   raw+=response.content
  if any(raw[j:j+8].strip()==b'END' for j in range(0,len(raw),80)):
   header=Header.fromstring(raw.decode('ascii'))
   (p/f'{name}.header').write_bytes(raw)
   return name,dict(url=url,total_bytes=int(content.split('/')[-1]),header_sha256=hashlib.sha256(raw).hexdigest(),header_blocks=i+1,header={k:header[k] for k in keys if k in header},status=206)
 (p/f'{name}.partial_header').write_bytes(raw)
 return name,dict(url=url,result='no FITS END within header limit', bytes=len(raw))

def guarded(item):
 try: return read(item)
 except Exception as e: return item[0],dict(url=item[1],error=str(e))

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
 result=dict(pool.map(guarded,urls.items()))
(p/'header_probe.json').write_text(json.dumps(result,indent=2)+'\n')
for n,row in result.items(): print(n,row)
