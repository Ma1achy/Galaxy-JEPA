"""Discover official M51 LEGUS resources without accessing catalogue rows or image pixels."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.parse import urljoin

from astropy.io.fits import Header
from bs4 import BeautifulSoup
import requests

out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
image_index='https://archive.stsci.edu/prepds/legus/dataproducts-public.html'
cat_index='https://archive.stsci.edu/prepds/legus/cluster_catalogs/ngc5194-ngc5195-mosaic.html'


def page(url):
    h=requests.get(url,timeout=12)
    h.raise_for_status()
    return BeautifulSoup(h.text,'html.parser')


def image_links(soup):
    matched={}
    for a in soup.find_all('a',href=True):
        href=str(a['href'])
        title=a.get_text(strip=True)
        if '/mosaics/ngc5194_ngc5195/' in href and re.fullmatch(r'F\d{3}W mosaic',title):
            matched[title.split()[0]]=urljoin(image_index,href)
    assert set(matched)=={'F275W','F336W','F435W','F555W','F814W'}, matched
    return matched


def catalogue_links(soup):
    options=[urljoin(cat_index,a['href']) for a in soup.find_all('a',href=True) if 'padagb-mwext-avgapcor' in a['href']]
    return {'table':next(x for x in options if x.endswith('.tab')),
            'readme':next(x for x in options if x.endswith('.readme'))}


def header_probe(band,url):
    raw=b''
    with requests.Session() as s:
        for i in range(96):
            start=i*2880;stop=start+2879
            with s.get(url,headers={'Range':f'bytes={start}-{stop}','Accept-Encoding':'identity'},stream=True,timeout=14) as r:
                actual=r.headers.get('Content-Range','')
                if r.status_code!=206 or not re.fullmatch(rf'bytes {start}-{stop}/\d+',actual):
                    return band,{'url':url,'response':r.status_code,'content_range':actual,'result':'nonexact Range; body unopened'}
                block=r.raw.read(2880)
                assert len(block)==2880
            raw+=block
            if any(block[j:j+8]==b'END     ' for j in range(0,len(block),80)):
                h=Header.fromstring(raw.decode('ascii'))
                assert h['NAXIS']==2, 'Expected a science primary image; no extension requested'
                (out/f'{band}.header').write_bytes(raw)
                k=('BITPIX','NAXIS','NAXIS1','NAXIS2','TELESCOP','INSTRUME','DETECTOR','FILTER','FILTER1','FILTER2','DATE-OBS',
                   'CTYPE1','CTYPE2','CRPIX1','CRPIX2','CRVAL1','CRVAL2','CD1_1','CD1_2','CD2_1','CD2_2','CDELT1','CDELT2','RADESYS',
                   'WCSNAME','BUNIT','PHOTFLAM','PHOTPLAM','EXPTIME','D001DATA','S_REGION','ORIENTAT','EQUINOX')
                return band,{'url':url,'header_sha256':sha256(raw).hexdigest(),'result':'exact header only',
                             'file_bytes':int(actual.split('/')[-1]),'header_bytes':len(raw),
                             'values':{key:h[key] for key in k if key in h}}
    return band,{'url':url,'result':'header exceeded bound'}


def probe(item):
    band,url=item
    try:
        return header_probe(band,url)
    except (requests.RequestException,ValueError,AssertionError) as e:
        return band,{'url':url,'result':'metadata unavailable','reason':str(e)}


def main():
    cat=catalogue_links(page(cat_index))
    images=image_links(page(image_index))
    info={'mosaic_index':image_index,'catalogue_index':cat_index,'catalogue':cat,'mosaics':images}
    r=requests.head(cat['table'],timeout=12,allow_redirects=True)
    info['catalogue_table_head']={k:r.headers.get(k) for k in ('Content-Length','Last-Modified','Accept-Ranges','Content-Type')}
    info['catalogue_table_head']['status']=r.status_code
    response=requests.get(cat['readme'],timeout=12)
    response.raise_for_status()
    (out/'legus.readme').write_bytes(response.content)
    info['catalogue_readme_sha256']=sha256(response.content).hexdigest()
    with ThreadPoolExecutor(max_workers=5) as pool:
        info['headers']=dict(pool.map(probe,images.items()))
    (out/'archive.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))


if __name__=='__main__': main()
