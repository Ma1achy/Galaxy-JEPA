"""Range-extract predetermined JWST target squares and reject payload mismatches."""
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from threading import Event

from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS
import numpy as np
import requests

from gate import digest, offsets, region_points, signed_to_polygon


EXTENSIONS=('SCI','ERR','WHT')
BATCH_ROWS=64


def describe(package, previous, worktree):
    grid=json.loads((package/'gate.json').read_text())
    for filename,row in grid['previous_split_replayed'].items():
        assert digest(worktree/'datasets/splat_realism_bench'/filename)==row['sha256']
        assert row['approved_object_rows']>0 and row['minimum_new_clearance_bound_arcsec']>120.
    manifest_line=(package/'design.sha256').read_text().split()[0]
    assert digest(package/'DESIGN.md')==manifest_line
    assert digest(previous)==json.loads((package/'gate.json').read_text())['exp0133_report_sha256']
    record=json.loads((package/'records.json').read_text())
    prior=json.loads(previous.read_text())
    pivots={row['start_pc']:SkyCoord(*row['centre_icrs_deg'],unit='deg')
            for row in prior['arms']['1']['cases']['125']['cells'] if row['start_pc'] in (4625.,4875.,5125.)}
    headers=json.loads((package/'headers.json').read_text())
    plane_records=json.loads((package/'planes.json').read_text())
    header_fields={}
    meta={}
    for row in record['observations']:
        band=row['filters']
        header=package/f'{band}-hdu1.header'
        archive=headers[band]
        assert digest(header)==archive['hdu1_sha256']
        meta[band]=Header.fromstring(header.read_text('ascii'))
        assert meta[band]['BITPIX']==-32 and meta[band].get('BSCALE',1)==1 and meta[band].get('BZERO',0)==0
        header_fields[band]=(archive,row)
    output={'frozen_design_sha256':manifest_line,'windows':{},'prior_report_sha256':digest(previous)}
    for start,centre in pivots.items():
        from astropy.coordinates import SkyOffsetFrame
        offsets_window=np.linspace(-5,5,161)
        x=np.r_[offsets_window,offsets_window,np.full(161,-5.),np.full(161,5.)]
        y=np.r_[np.full(161,-5.),np.full(161,5.),offsets_window,offsets_window]
        region=SkyCoord(lon=x,lat=y,frame=SkyOffsetFrame(origin=centre),unit='arcsec').icrs
        all_boundaries=[region_points(h['S_REGION'],centre) for h in meta.values()]
        all_boundaries.extend(region_points(row['s_region'],centre) for a,row in header_fields.values())
        info={'centre_icrs_deg':[centre.ra.deg,centre.dec.deg], 'bands':{}}
        for band,header in meta.items():
            wcs=WCS(header)
            px,py=wcs.world_to_pixel(region)
            x0,x1=int(np.floor(px.min())),int(np.ceil(px.max()))
            y0,y1=int(np.floor(py.min())),int(np.ceil(py.max()))
            nx,ny=header['NAXIS1'],header['NAXIS2']
            assert 1<=x0<x1<nx-1 and 1<=y0<y1<ny-1
            xs=np.linspace(x0-.5,x1+.5,321)
            ys=np.linspace(y0-.5,y1+.5,321)
            edge=wcs.pixel_to_world(np.r_[xs,xs,np.full(321,x0-.5),np.full(321,x1+.5)],
                                    np.r_[np.full(321,y0-.5),np.full(321,y1+.5),ys,ys])
            required=np.asarray(offsets(edge,centre))
            margin=float(min(signed_to_polygon(required,p).min() for p in all_boundaries))
            assert margin>.3, (start,band,margin)
            native_marg=(.0312*min(x1-x0,y1-y0))/2-4.
            assert native_marg>.3
            archive,_=header_fields[band]
            desc={'url':archive['url'],'size_bytes':archive['size_bytes'],'bounds':[[x0,y0],[x1,y1]],
                  'native_shape_xy':[nx,ny], 'rectangular_edge_distance_to_common_polygon_arcsec':margin,
                  'planes':{'SCI':archive['header_bytes_consumed_before_science']}}
            for ext in EXTENSIONS[1:]:
                plane=plane_records[band][ext]
                raw=package/f'{band}-{ext}.header'
                assert digest(raw)==plane['header_sha256']
                a=Header.fromstring(raw.read_text('ascii'))
                assert plane['BITPIX']==-32 and plane['shape_xy_planes']==[nx,ny]
                assert a.get('BSCALE',1)==1 and a.get('BZERO',0)==0
                desc['planes'][ext]=plane['data_start']
            for offset in desc['planes'].values():
                assert offset+4*((y1*nx)+x1)+3 < archive['size_bytes']
            info['bands'][band]=desc
        output['windows'][str(start)]=info
    assert len(output['windows'])==3
    return output


def safe_batch(session,url,size,ranges,stop):
    if stop.is_set():
        raise RuntimeError('Peer range failed; request aborted')
    header='bytes='+','.join(f'{start}-{end}' for start,end in ranges)
    with session.get(url,headers={'Range':header,'Accept-Encoding':'identity'},stream=True,timeout=22) as r:
        assert r.status_code==206, ('refused before reading body',r.status_code)
        identity=r.headers.get('Content-Encoding','identity')
        assert identity=='identity', ('unexpected encoding',identity)
        totalsize=sum(end-start+1 for start,end in ranges)
        if len(ranges)==1:
            start,end=ranges[0]
            assert r.headers.get('Content-Range')==f'bytes {start}-{end}/{size}'
            assert int(r.headers['Content-Length'])==totalsize
            raw=r.raw.read(totalsize)
            assert len(raw)==totalsize
            return {start:raw}
        message=Message()
        message['Content-Type']=r.headers['Content-Type']
        assert message.get_content_type()=='multipart/byteranges'
        boundary=message.get_boundary().encode('ascii')
        assert 4<=len(boundary)<=80
        assert totalsize<=int(r.headers['Content-Length'])<=totalsize+1024*len(ranges)+128
        expected=dict(ranges)
        parsed={}
        for _ in ranges:
            mark=r.raw.readline(1024)
            if mark==b'\r\n':
                mark=r.raw.readline(1024)
            assert mark==b'--'+boundary+b'\r\n', mark[:120]
            part_headers={}
            for j in range(12):
                field=r.raw.readline(1024)
                if field==b'\r\n':
                    break
                key,value=field.decode('ascii').split(':',1)
                part_headers[key.lower()]=value.strip()
            else:
                raise ValueError('too many byte-range headers')
            area=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',part_headers.get('content-range',''))
            assert area, 'missing part content-range; payload unread'
            start,end,total=map(int,area.groups())
            assert start not in parsed and expected.get(start)==end and total==size, ('unexpected part; payload unread',start,end,total)
            payload=r.raw.read(end-start+1)
            assert len(payload)==end-start+1
            parsed[start]=payload
        assert r.raw.readline(1024)==b'\r\n'
        assert r.raw.readline(1024)==b'--'+boundary+b'--\r\n'
        return parsed


def download(package,plan):
    raw=package/'local-raw'
    raw.mkdir(exist_ok=True)
    stops=Event()
    def job(task):
        label,band,ext,record=task
        try:
            x0,y0=record['bounds'][0]
            x1,y1=record['bounds'][1]
            nx=record['native_shape_xy'][0]
            offset=record['planes'][ext]
            ranges=[(offset+4*(row*nx+x0),offset+4*(row*nx+x1)+3) for row in range(y0,y1+1)]
            data={}
            with requests.Session() as s:
                for j in range(0,len(ranges),BATCH_ROWS):
                    data.update(safe_batch(s,record['url'],record['size_bytes'],ranges[j:j+BATCH_ROWS],stops))
            assert len(data)==len(ranges)
            plane=np.stack([np.frombuffer(data[start],dtype='>f4') for start,end in ranges])
            target=raw/f'{label}-{band}-{ext}.npy'
            np.save(target,plane,allow_pickle=False)
            return target.name,{'file_sha256':digest(target),'shape_yx':list(plane.shape),
                                'packet_count':int(np.ceil(len(ranges)/BATCH_ROWS)),
                                'bounded_science_bytes':int(plane.nbytes)}
        except BaseException:
            stops.set()
            raise
    tasks=[(label,band,ext,row) for label,cut in plan['windows'].items() for band,row in cut['bands'].items() for ext in EXTENSIONS]
    with ThreadPoolExecutor(max_workers=6) as pool:
        saved=dict(pool.map(job,tasks))
    (package/'extraction.json').write_text(json.dumps({'plan_sha256':digest(package/'cutout_plan.json'),'products':saved},indent=2)+'\n')
    print(f'{len(saved)} bounded arrays, {sum(p["bounded_science_bytes"] for p in saved.values())} science bytes')


def main():
    package=Path(sys.argv[1]); previous=Path(sys.argv[2]); worktree=Path(sys.argv[3]);
    plan=describe(package,previous,worktree)
    (package/'cutout_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    if '--fetch' in sys.argv[4:]:
        download(package,plan)


if __name__=='__main__':
    main()
