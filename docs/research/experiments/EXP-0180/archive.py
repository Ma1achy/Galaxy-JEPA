"""Retrieve only Orion Bar product metadata and anonymous source support counts."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import re
import subprocess
import sys

import requests

root = Path(__file__).resolve().parent
gate_bytes = (root/'gate.json').read_bytes()
assert subprocess.check_output([sys.executable,str(root/'gate.py'),sys.argv[1]])==gate_bytes
gate = json.loads(gate_bytes)
cones = gate['cones']
tap_url = 'https://dc.g-vo.org/tap/sync'
mast_url = 'https://mast.stsci.edu/api/v0/invoke'
keep_columns = ('obsid','obs_id','target_name','proposal_id','calib_level','filters','instrument_name',
                's_ra','s_dec','s_region','t_exptime','dataRights','dataURL','dataproduct_type')


def csv_counts(sql):
    args = {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','MAXREC':'1','QUERY':sql}
    with requests.get(tap_url,params=args,headers={'Accept-Encoding':'identity'},stream=True,allow_redirects=False,timeout=22) as r:
        r.raise_for_status()
        assert r.status_code==200 and 'csv' in r.headers.get('Content-Type','').lower()
        body=r.raw.read(256).decode('ascii')
    assert re.fullmatch(r'[a-z0-9_,]+\r?\n\d+(?:,\d+)*\r?\n?',body),repr(body)
    return {k:int(v) for k,v in next(csv.DictReader(io.StringIO(body))).items()}


def count(item):
    label,cone = item
    ra,dec=cone['center_icrs_deg']
    r=cone['cap_arcsec']/3600
    where = f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},{r}))"
    quality = 'parallax_error > 0 AND parallax > 10 * parallax_error AND ruwe < 1.4'
    columns = [
        'COUNT(*) AS n_all',
        f'SUM(CASE WHEN {quality} THEN 1 ELSE 0 END) AS n_quality',
        f'SUM(CASE WHEN {quality} AND parallax-2*parallax_error > 2.941176470588235 THEN 1 ELSE 0 END) AS n_foreground',
        f'SUM(CASE WHEN {quality} AND parallax+2*parallax_error < 2.247191011235955 THEN 1 ELSE 0 END) AS n_background',
    ]
    # COALESCE preserves well-formed counts even for empty six-arcsecond cones.
    columns = [f'COALESCE({x.split(" AS ")[0]},0) AS {x.split(" AS ")[1]}' if x.startswith('SUM') else x for x in columns]
    gaia = f"SELECT {','.join(columns)} FROM gaia.dr3lite WHERE {where}"
    xp = f"SELECT COUNT(*) AS n_all FROM xpparams2.main WHERE {where}"
    return label,{'gaia_dr3lite':{'query':gaia,'counts':csv_counts(gaia)},
                  'xpparams2_main':{'query':xp,'counts':csv_counts(xp)}}


def mast():
    request = {'service':'Mast.Caom.Filtered','params':{'columns':'*','filters':[
        {'paramName':'proposal_id','values':['1288']},
        {'paramName':'obs_collection','values':['JWST']},
        {'paramName':'s_ra','values':[{'min':83.75,'max':83.92}]},
        {'paramName':'s_dec','values':[{'min':-5.53,'max':-5.32}]},
    ]},'format':'json','pagesize':500,'page':1}
    response=requests.post(mast_url,data={'request':json.dumps(request)},timeout=25)
    response.raise_for_status()
    status=response.json()
    if status.get('status')!='COMPLETE':
        return {'request':request,'state':status.get('status'),'message':status.get('msg')}
    applicable=[]
    for row in status['data']:
        if row.get('calib_level')==3 and row.get('dataRights')=='PUBLIC':
            applicable.append({k:row[k] for k in keep_columns if k in row})
    return {'request':request,'page_count':len(status['data']),'records':applicable}


if __name__=='__main__':
    if sys.argv[2]=='counts':
        with ThreadPoolExecutor(max_workers=3) as pool:
            results=dict(pool.map(count,cones.items()))
        (root/'counts.json').write_text(json.dumps({'tap':tap_url,'results':results},indent=2)+'\n')
    elif sys.argv[2]=='products':
        (root/'mast.json').write_text(json.dumps(mast(),indent=2)+'\n')
