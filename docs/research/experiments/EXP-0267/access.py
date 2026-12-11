"""HTTP response metadata before science. Single known FITS-header block at most."""
from hashlib import sha256
import json
from pathlib import Path
import re

import requests

OUT=Path(__file__).resolve().parent
PROTOCOL='99b9c25e50dff690fc1518d87ef248863690ed3a33dbf7864a94adfe6cdbfdcc'
FULL='https://dataportal.eso.org/dataPortal/file/ADP.2017-06-13T09:14:28.967'
SODA='https://dataportal.eso.org/dataPortal/soda/sync'
BLOCK=2880
STABLE=('allow','content-type','content-range','content-length','content-encoding','accept-ranges',
        'content-disposition','location','www-authenticate','etag')


def probe(session,method,url,params=None,use_range=False):
    headers={'Accept-Encoding':'identity','User-Agent':'Rosse bounded header-only product metadata check'}
    if use_range:
        headers['Range']='bytes=0-2879'
    info={'request_method':method,'request_url':url,'query_params':params,'requested_range':headers.get('Range'),
          'bytes_read':0,'science_pixels_read':False,'permission_status_for_science':'unverified'}
    try:
        with session.request(method,url,params=params,headers=headers,stream=True,allow_redirects=False,timeout=(10,15)) as response:
            meta={k.lower():v for k,v in response.headers.items()}
            info['status']=response.status_code
            info['headers']={k:meta[k] for k in STABLE if k in meta}
            if method=='GET' and use_range:
                assert url==FULL and params is None
                if (response.status_code==206 and re.fullmatch(r'bytes 0-2879/\d+',meta.get('content-range','')) and
                    meta.get('content-encoding','identity')=='identity' and meta.get('content-length','2880')=='2880'):
                    raw=response.raw.read(BLOCK,decode_content=False)
                    info['bytes_read']=len(raw)
                    assert len(raw)==BLOCK and raw.startswith(b'SIMPLE  =')
                    info['referenced_primary_header_block_sha256']=sha256(raw).hexdigest()
                    (OUT/'raw-primary-first-2880.header').write_bytes(raw)
                else:
                    info['blocker']='direct FITS response did not satisfy the exact uncompressed primary-header range guard'
            else:
                info['response_body_policy']='leave body unopened; never GET a SODA cutout'
    except requests.RequestException as exc:
        info['transport_error']=str(exc)
    return info


def main():
    assert sha256((OUT/'DESIGN.md').read_bytes()).hexdigest()==PROTOCOL
    plan=json.loads((OUT/'plan.json').read_text())
    assert plan['archive_soda_sync_url']==SODA
    assert plan['archive_publisher_did']=='ivo://eso.org/ID?ADP.2017-06-13T09:14:28.967'
    assert not plan['approved_science_data_access_granted']
    params={'ID':plan['archive_publisher_did'],'CIRCLE':' '.join(map(str,plan['circle_icrs_deg'])),
            'BAND':' '.join(map(str,plan['windows']['blue']['BAND_observed_air_m']))}
    with requests.Session() as session:
        result={'direct_HEAD':probe(session,'HEAD',FULL),'direct_known_header_RANGE':probe(session,'GET',FULL,use_range=True),
                'soda_OPTIONS':probe(session,'OPTIONS',SODA), 'soda_planned_request_HEAD':probe(session,'HEAD',SODA,params,use_range=True)}
    (OUT/'access-report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
