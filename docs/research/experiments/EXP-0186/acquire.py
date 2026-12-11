"""Run only the frozen Orion Bar TAP requests and verify each response."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from xml.etree import ElementTree

from astropy import units as u
from astropy.io.votable import parse
import numpy as np
import requests

root = Path(__file__).resolve().parent
design = json.loads((root/'design.json').read_text())
url = design['tap']
private = root/'local-raw'
private.mkdir(exist_ok=True)
expected_units = dict(Wave=u.um, HIIwavefit=u.um, DF3wavefit=u.um,
                      HIIInt=u.mW/u.m**2/u.sr, DF3Int=u.mW/u.m**2/u.sr,
                      **{'HII-SB':u.MJy/u.sr,'DF3-SB':u.MJy/u.sr})


def parse_response(body, fields, limit, statement):
    doc = ElementTree.fromstring(body)
    statuses = [x.attrib.get('value') for x in doc.iter() if x.tag.split('}')[-1]=='INFO'
                and x.attrib.get('name','').upper()=='QUERY_STATUS']
    if not statuses or any(value!='OK' for value in statuses):
        raise ValueError(f'TAP QUERY_STATUS {statuses!r}')
    tables = list(parse(BytesIO(body), verify='warn').iter_tables())
    if len(tables)!=1:
        raise ValueError('Expected a single TAP table')
    table = tables[0]
    actual = [f.name for f in table.fields]
    if list(fields)!=actual:
        raise ValueError(f'Unexpected fields: {actual!r}')
    if not 0<=len(table.array)<=limit:
        raise ValueError('VOTable row cap exceeded')
    for field in table.fields:
        unit = expected_units.get(field.name)
        if unit is not None and (field.unit is None or u.Unit(field.unit)!=unit):
            raise ValueError(f'Unexpected {field.name} unit {field.unit!r}')
    waves = np.asarray(table.to_table(use_names_over_ids=True)['Wave'],dtype=float)
    bounds = [(float(a),float(b)) for a,b in re.findall(r'Wave BETWEEN ([0-9.]+) AND ([0-9.]+)',statement)]
    if not bounds or not np.all(np.isfinite(waves)) or not np.all(np.logical_or.reduce([(waves>=a)&(waves<=b) for a,b in bounds])):
        raise ValueError('Wave data failed the frozen request bounds')
    if 'ORDER BY Wave' in statement and not np.all(np.diff(waves)>0):
        raise ValueError('Spectrum wavelength order or uniqueness failed')
    return {'query_status':statuses,'rows':len(waves),'columns':actual,
            'units':{f.name:str(f.unit) for f in table.fields},
            'wave_range_um':[float(waves.min()),float(waves.max())] if len(waves) else None}


def run(spec):
    tag, statement, fields, limit = spec
    args = {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'votable','MAXREC':limit,'QUERY':statement}
    metadata = {'request':args}
    for attempt in range(1,3):
        try:
            with requests.post(url,data=args,stream=True,allow_redirects=False,timeout=22) as response:
                metadata['http_status'] = response.status_code
                if response.status_code!=200 or response.url!=url:
                    raise ValueError('Non-matching TAP result endpoint or status')
                ctype = response.headers.get('Content-Type','')
                if 'xml' not in ctype.lower() and 'votable' not in ctype.lower():
                    raise ValueError('Unexpected TAP response type')
                body = bytearray()
                for chunk in response.iter_content(8192):
                    body.extend(chunk)
                    if len(body)>262144:
                        raise ValueError('TAP response exceeds byte cap')
            details = parse_response(bytes(body),fields,limit,statement)
            (private/f'{tag}.xml').write_bytes(body)
            return tag,{**metadata,**details,'sha256':sha256(body).hexdigest(),'bytes':len(body),
                        'attempts':attempt,'state':'accepted'}
        except (requests.Timeout,requests.ConnectionError) as error:
            if attempt==2:
                return tag,{**metadata,'attempts':attempt,'state':'unavailable','reason':type(error).__name__}
            time.sleep(1)
        except (requests.RequestException,ElementTree.ParseError,ValueError) as error:
            return tag,{**metadata,'attempts':attempt,'state':'rejected','reason':str(error)}


if __name__=='__main__':
    subprocess.run(['sh',str(root/'replay.sh'),sys.argv[1],sys.argv[2]],check=True)
    tasks = [('inventory',design['line_inventory_query'],design['line_inventory_fields'],design['line_inventory_max_rows'])]
    tasks.extend((f'window-{idx}',target['spectrum_query'],design['spectrum_fields'],
                  design['spectrum_max_rows_per_window']) for idx,target in enumerate(design['targets']))
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = dict(pool.map(run,tasks))
    (root/'acquisition.json').write_text(json.dumps({'endpoint':url,'checks':result},indent=2)+'\n')
    for tag, r in result.items():
        print(tag,r['state'],r.get('rows'),r.get('reason'))
