"""Get Field and admitted-object metadata from the official SDSS DR17 CAS."""
import json
from pathlib import Path
import sys
import requests

out=Path(sys.argv[1])
pre=json.loads((out/'preflight.json').read_text())
fields=pre['tested']
where=' OR '.join(f"(run={r['run']} AND rerun={r['rerun']} AND camcol={r['camcol']} AND field={r['field']})" for r in fields)
ids=','.join(r['object_id'] for r in fields)
queries={'field':f'SELECT * FROM Field WHERE {where}',
         'identities':f'SELECT objID,run,rerun,camcol,field,ra,dec,rowc_r,colc_r FROM PhotoObjAll WHERE objID IN ({ids})'}
url='https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch'
result={}
for key,q in queries.items():
    try:
        resp=requests.get(url,params={'cmd':q,'format':'json'},timeout=15)
        row={'request_url':resp.url,'status':resp.status_code,'content_type':resp.headers.get('Content-Type')}
        try:
            row['data']=resp.json()
        except ValueError:
            row['detail']=resp.text[:400]
        result[key]=row
    except requests.RequestException as error:
        result[key]={'query':q,'error':str(error)}
(out/'cas.json').write_text(json.dumps(result,indent=2)+'\n')
for key,row in result.items():
    data=row.get('data',[])
    if isinstance(data,list) and data and 'Rows' in data[0]:
        print(key,len(data[0]['Rows']),list(data[0]['Rows'][0]) if data[0]['Rows'] else [])
    else:
        print(key,row.get('status'),str(data or row.get('detail',row.get('error')))[:360])
