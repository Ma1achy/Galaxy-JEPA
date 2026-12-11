"""Fetch fixed Arp SODA FITS headers only. All payload spans are skipped in HTTP offsets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit

from astropy.io.fits import Header
import requests

OUT=Path(__file__).resolve().parent
BLOCK=2880
MAX_BLOCKS=96
ROOT_URL='https://dataportal.eso.org/dataPortal/soda/sync'
PARENT='ADP.2017-06-13T09:14:28.967'
ASSET=f'{PARENT}_cut0.fits'
KEYS=('naxis1','naxis2','naxis3','ctype1','ctype2','ctype3','cunit1','cunit2','cunit3',
      'crpix1','crpix2','crpix3','crval1','crval2','crval3','cd1_1','cd2_2','cd3_3','cdelt3',
      'bunit','specsys','radesys','extname','bitpix','arcfile','origfile','checksum','datasum')


class Refused(Exception):pass


def fingerprint(headers):
    return (headers.get('etag'),headers.get('last-modified'),headers.get('content-disposition'))


def guard(condition,message):
    if not condition:raise Refused(message)


def end_found(block):
    return any(block[i:i+80]==b'END'+b' '*77 for i in range(0,BLOCK,80))


def parse_data_span(header):
    bitpix=header['BITPIX'];dim=header['NAXIS']
    guard(header.get('ZIMAGE') is not True and header.get('ZCMPTYPE') is None,'tile compression')
    if dim==0:
        guard(header.get('PCOUNT',0)==0 and header.get('GCOUNT',1)==1,'random groups not allowed')
        return 0,0
    guard(dim==3 and bitpix==-32 and header.get('PCOUNT')==0 and header.get('GCOUNT')==1,'only three-dimensional float32 IMAGE admitted')
    x,y,l=(header[f'NAXIS{i}'] for i in (1,2,3))
    guard(all(isinstance(v,int) and v>0 for v in (x,y,l)) and x<=212 and y<=212 and l<=64,'returned geometry outside conservative data budget')
    data=x*y*l*4
    padded=((data+BLOCK-1)//BLOCK)*BLOCK
    return data,padded


def prior_receipt(variant):
    for record in (OUT/'input.sha256').read_text().splitlines():
        check,name=record.split(maxsplit=1)
        guard(sha256((OUT/name).read_bytes()).hexdigest()==check,'pinned metadata digest changed')
    head=json.loads((OUT/'soda-bands-HEAD-report.json').read_text())[variant]
    plan=json.loads((OUT/'plan.json').read_text())
    params=head['query_params']
    head_limit=re.fullmatch(r'bytes 0-2879/(\d+)',head['headers']['content-range'])
    guard(head['status']==206 and head_limit and head['headers']['content-length']=='2880','missing qualified preceding HEAD')
    limit=int(head_limit.group(1));guard(0<limit<32*1024**2,'preceding HEAD source exceeded budget')
    guard(params['ID']==plan['archive_publisher_did'] and head['request_url']==ROOT_URL,'archive credential identity changed')
    guard(list(map(float,params['CIRCLE'].split()))==plan['circle_icrs_deg'],'spatial request mismatch')
    guard(head['headers']['content-disposition']==f'attachment; filename="{ASSET}"','HEAD filename mismatch')
    return params,limit,head['headers']


class HeaderOnly:
    def __init__(self,session,params,limit,head_headers):
        self.session=session;self.params=params;self.limit=limit;self.expected=fingerprint(head_headers)
        self.events=[];self.raw_blocks={};self.header_spans=[];self.payload_spans=[]
    def block(self,start,kind,repeat=False):
        guard(len(self.events)<MAX_BLOCKS,'header request count limit exceeded')
        stop=start+BLOCK-1
        guard(start%BLOCK==0 and 0<=start and stop<self.limit,'unaligned header range outside source')
        guard(not any(start<end and stop>=offset for offset,end in self.payload_spans),'attempt addressed to payload or padding')
        event={'kind':kind,'range':[start,stop],'bytes_read':0,'header_attempt':True}
        self.events.append(event)
        requested={'Range':f'bytes={start}-{stop}','Accept-Encoding':'identity','User-Agent':'Rosse exact FITS header metadata probe'}
        with self.session.get(ROOT_URL,params=self.params,headers=requested,stream=True,allow_redirects=False,timeout=(15,25)) as reply:
            final=urlsplit(reply.url)
            guard(final.scheme=='https' and final.netloc=='dataportal.eso.org' and final.path=='/dataPortal/soda/sync' and
                  parse_qs(final.query)=={k:[v] for k,v in self.params.items()},'response origin or query changed')
            h={k.lower():v for k,v in reply.headers.items()}
            event['status']=reply.status_code
            event['headers']={k:h[k] for k in ('content-range','content-disposition','content-encoding','content-length','content-type','etag','last-modified') if k in h}
            guard(reply.status_code==206 and h.get('content-range')==f'bytes {start}-{stop}/{self.limit}' and
                  h.get('content-length')==str(BLOCK) and h.get('content-encoding','identity')=='identity' and
                  fingerprint(h)==self.expected,'exact range size, identity transfer or filename not verified')
            raw=reply.raw.read(BLOCK,decode_content=False)
            event['bytes_read']=len(raw);event['sha256']=sha256(raw).hexdigest()
            guard(len(raw)==BLOCK,'short data on qualified header interval')
            guard(all(32<=q<127 for q in raw),'binary content on expected header block')
            if repeat:guard(raw==self.raw_blocks[start],'repeated first block changed')
            else:self.raw_blocks[start]=raw
        return raw
    def hdu(self,start,role):
        parts=[];o=start
        while len(parts)<MAX_BLOCKS:
            chunk=self.block(o,role)
            if not parts:
                lead=b'SIMPLE  = ' if role=='PRIMARY' else b'XTENSION= '
                guard(chunk.startswith(lead),'unexpected header signature')
            o+=BLOCK;parts.append(chunk)
            if end_found(chunk):break
        else:raise Refused('missing FITS END within header cap')
        raw=b''.join(parts)
        header=Header.fromstring(raw.decode('ascii'))
        if role=='PRIMARY':
            guard(header.get('SIMPLE') is True and header.get('NAXIS')==0 and header.get('EXTEND') is True,'expected empty simple primary')
            guard(PARENT in str(header.get('ARCFILE','')) or PARENT in str(header.get('ORIGFILE','')) or
                  'Arp 256 NED01' in str(header.get('OBJECT','')),'primary target provenance absent')
        else:
            guard(header.get('XTENSION')=='IMAGE' and header.get('EXTNAME')==role,'unexpected extension role')
        data,padded=parse_data_span(header)
        self.header_spans.append((role,start,o,len(raw),sha256(raw).hexdigest()))
        if padded:self.payload_spans.append((o,o+padded))
        guard(o+padded<=self.limit,'declared payload span outside delivered file')
        selected={k.upper():header[k] for k in KEYS if k in header}
        return o+padded,raw,{'role':role,'header_offset_half_open':[start,o],'header_sha256':sha256(raw).hexdigest(),
                   'skipped_data_bytes':data,'skipped_data_and_padding_end':o+padded,'cards':selected}


def run_variant(variant):
    params,limit,head_headers=prior_receipt(variant)
    snapshots=[]
    with requests.Session() as session:
        reader=HeaderOnly(session,params,limit,head_headers)
        results={'variant':variant,'query':params,'head_soda_content_length':limit,'bytes_of_science_payload_read':0}
        try:
            start=0
            for role in ('PRIMARY','DATA','STAT'):
                start,raw,view=reader.hdu(start,role)
                (OUT/f'{variant}-{role}.header').write_bytes(raw)
                snapshots.append(view)
            guard(start==limit,'declared final padded STAT position does not equal HEAD length')
            reader.block(0,'PRIMARY repeat',repeat=True)
            results.update({'disposition':'headers_verified_no_payload','stable_repeat_first_header_in_this_run':True})
        except (Refused,requests.RequestException,ValueError,KeyError) as reason:
            results.update({'disposition':'stopped_before_science','obstruction':str(reason)})
        results.update({'hdu_headers':snapshots,'events':reader.events,'verified_skipped_payload_spans':reader.payload_spans,
                   'exact_header_blocks_actually_read':sum(e['bytes_read'] for e in reader.events)//BLOCK,
                   'ETag_and_last_modified_advertised':list(reader.expected[:2])})
    (OUT/f'{variant}-ranges.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(variant,results['disposition'],results.get('obstruction'),results['exact_header_blocks_actually_read'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('variant',choices=['soda_blue_HEAD','soda_line_HEAD','soda_red_HEAD','soda_blue_vacuum_candidate_HEAD'])
    run_variant(parser.parse_args().variant)
