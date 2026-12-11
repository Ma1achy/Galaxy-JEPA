"""Fetch only the immutable exact Orion complete-plane plan into private scratch."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import requests

root=Path(__file__).resolve().parent
workspace,obs,design,cache,plan_dir=map(Path,sys.argv[1:6])
subprocess.run(['sh',str(plan_dir/'replay.sh'),*map(str,(workspace,obs,design,cache))],check=True)
plan_bytes=(plan_dir/'plan.json').read_bytes()
plan=json.loads(plan_bytes)
ranges=plan['complete_plane_requests']
assert len(ranges)==16 and sum(r['payload_bytes'] for r in ranges)==97_553_904
assert all(r['etag']==r['if_match'] for r in ranges)
assert len({(r['url'],r['start'],r['end_inclusive']) for r in ranges})==16
private=root/'local-raw'
private.mkdir(exist_ok=True)


def download(item):
    index, span = item
    tag=f'{index:02}-{span["grating"]}-{span["extension"]}'
    output=private/f'{tag}.bin'
    staged=private/f'{tag}.part'
    outcome={'index':index,'tag':tag,'line':span['line'],'requested_bytes':span['payload_bytes']}
    total=0
    try:
        with requests.get(span['url'],headers={'Range':span['http_range'],'If-Match':span['if_match'],
                          'Accept-Encoding':'identity'},allow_redirects=False,stream=True,timeout=45) as r:
            observed={'http_status':r.status_code,'etag':r.headers.get('ETag'),
                      'content_range':r.headers.get('Content-Range'),'content_length':r.headers.get('Content-Length')}
            outcome['response']=observed
            if (
                r.url!=span['url'] or observed['http_status']!=206 or observed['etag']!=span['if_match']
                or observed['content_range']!=span['expected_content_range']
                or observed['content_length']!=str(span['payload_bytes'])
                or r.headers.get('Content-Encoding','identity').lower()!='identity'
            ):
                return {**outcome,'state':'rejected before body read'}
            sha=sha256()
            with staged.open('wb') as stream:
                for block in r.iter_content(65536):
                    total+=len(block)
                    if total>span['payload_bytes']:
                        raise ValueError('Response exceeds exact authorized span')
                    sha.update(block)
                    stream.write(block)
            if total!=span['payload_bytes']:
                raise ValueError('Response body shorter than accepted Content-Length')
            staged.replace(output)
        return {**outcome,'state':'accepted','bytes':total,'sha256':sha.hexdigest()}
    except (requests.RequestException, ValueError) as error:
        return {**outcome,'state':'unavailable','reason':str(error),'bytes_read':total}
    finally:
        staged.unlink(missing_ok=True)

records=[]
# Dispatch separate four-extension sets. If any range fails validation, no later line is requested.
with ThreadPoolExecutor(max_workers=4) as pool:
    for start in range(0,len(ranges),4):
        group=list(pool.map(download,enumerate(ranges[start:start+4],start)))
        records.extend(group)
        if not all(r['state']=='accepted' for r in group):
            break
total=sum(r.get('bytes',0) for r in records)
assert total<=97_553_904
result={'plan_sha256':sha256(plan_bytes).hexdigest(),'authorized_ranges':len(ranges),'authorized_payload_bytes':97_553_904,
        'result':'all exact ranges accepted' if len(records)==16 and total==97_553_904 else 'stopped on rejected or unavailable range',
        'accepted_payload_bytes':total,'ranges':records}
(root/'acquisition.json').write_text(json.dumps(result,indent=2)+'\n')
print(result['result'],total,len(records))
