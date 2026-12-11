"""Bounded UKIDSS catalogue replay. The count subcommand opens no source records."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import subprocess
import time

import requests

root = Path(__file__).resolve().parent
gate_bytes = (root/'gate.json').read_bytes()
gate = json.loads(gate_bytes)
assert sha256((root/'DESIGN.md').read_bytes()).hexdigest() == (root/'design.sha256').read_text().split()[0]
assert gate['native_border_clearance_arcsec'] > 19 and gate['ukidss_enclosing_cap_arcsec'] < 100
assert all(v['min_protected_clearance_arcsec'] > 120 for v in gate['frozen'].values())

url = 'https://datalab.noirlab.edu/tap/sync'
table = 'ukidss_dr11plus.gpssource'
box = 'ra BETWEEN 281.502142 AND 281.541142 AND dec BETWEEN -2.628642 AND -2.589642'
assert gate['ukidss_rectangle_icrs_deg'] == {'ra':[281.502142,281.541142],'dec':[-2.628642,-2.589642]}
seam = '(priorsec = 0 OR priorsec = framesetid)'
k1 = 'mergedclass IN (-1,-2) AND k_1apermag3 BETWEEN 9 AND 17 AND k_1apermag3err > 0 AND k_1apermag3err < 0.15 AND k_1pperrbits BETWEEN 0 AND 255'
h = 'hapermag3 BETWEEN 9 AND 20 AND hapermag3err > 0 AND hapermag3err < 0.15 AND hpperrbits BETWEEN 0 AND 255'
j = 'japermag3 BETWEEN 9 AND 20 AND japermag3err > 0 AND japermag3err < 0.15 AND jpperrbits BETWEEN 0 AND 255'
strict = 'mergedclass = -1 AND japermag3err < 0.05 AND hapermag3err < 0.05 AND k_1apermag3err < 0.05'
tiers = {'raw':(), 'primary':(seam,), 'k1':(seam,k1), 'hk1':(seam,k1,h),
         'jhk1':(seam,k1,h,j), 'strict':(seam,k1,h,j,strict)}
columns = ('sourceid','ra','dec','epoch','priorsec','framesetid','mergedclass',
           'japermag3','japermag3err','jpperrbits','hapermag3','hapermag3err','hpperrbits',
           'k_1apermag3','k_1apermag3err','k_1pperrbits')


def sql(tier, fields):
    return f'SELECT {fields} FROM {table} WHERE ' + ' AND '.join([box,*tiers[tier]])


def query(adql,maxrec,byte_limit):
    args = {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','MAXREC':maxrec,'QUERY':adql}
    for attempt in range(2):
        try:
            with requests.get(url,params=args,stream=True,allow_redirects=False,timeout=27) as response:
                response.raise_for_status()
                if response.status_code != 200:
                    raise ValueError('Unexpected HTTP status')
                body = bytearray()
                for chunk in response.iter_content(16384):
                    body.extend(chunk)
                    if len(body) > byte_limit:
                        raise ValueError('Response exceeds bound')
            return bytes(body)
        except (requests.Timeout, requests.ConnectionError):
            if attempt:
                raise
            time.sleep(1)


if __name__=='__main__':
    worktree = Path(sys.argv[2])
    current = subprocess.check_output([sys.executable, str(root.parent/'EXP-0170'/'gate.py'), str(worktree)])
    assert current == gate_bytes, 'Frozen gate changed'
    if sys.argv[1]=='counts':
        fields = ['COUNT(*) AS n_raw']
        for name, masks in list(tiers.items())[1:]:
            fields.append(f"SUM(CASE WHEN {' AND '.join(masks)} THEN 1 ELSE 0 END) AS n_{name}")
        statement = sql('raw', ','.join(fields))
        body = query(statement,1,4096)
        response = list(csv.DictReader(io.StringIO(body.decode())))
        if len(response)!=1 or set(response[0])!={f'n_{name}' for name in tiers}:
            (root/'counts-error.txt').write_bytes(body)
            raise ValueError('Archive did not return the requested aggregate schema')
        ns = [int(response[0][f'n_{name}']) for name in tiers]
        assert ns==sorted(ns,reverse=True) and ns[0]==2698
        tier_counts = {name:{'n':n} for name,n in zip(tiers,ns)}
        (root/'counts.json').write_text(json.dumps({'tap':url,'query':statement,'counts':tier_counts}, indent=2)+'\n')
    elif sys.argv[1]=='fetch':
        counts = json.loads((root/'counts.json').read_text())['counts']
        expected = counts['k1']['n']
        assert 0 < expected < 3000
        adql = sql('k1',','.join(columns)) + ' ORDER BY sourceid'
        body = query(adql,3000,1_048_576)
        reader = csv.DictReader(io.StringIO(body.decode()))
        assert tuple(reader.fieldnames or [])==columns
        rows = list(reader)
        assert len(rows)==expected and len({r['sourceid'] for r in rows})==expected
        bounds = gate['ukidss_rectangle_icrs_deg']
        assert all(all(bounds[key][0] <= float(r[key]) <= bounds[key][1] for key in ('ra','dec')) for r in rows)
        raw = root/'local-raw'
        raw.mkdir(exist_ok=True)
        (raw/'sources.csv').write_bytes(body)
        (root/'acquisition.json').write_text(json.dumps({'tap':url,'query':adql,'rows':expected,
                                                        'bytes':len(body),'sha256':sha256(body).hexdigest()},indent=2)+'\n')
    else:
        raise SystemExit('Run with counts WORKTREE or fetch WORKTREE')
