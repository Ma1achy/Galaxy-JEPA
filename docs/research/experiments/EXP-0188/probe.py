"""Metadata-only official Harvard mirror controls. Never requests Orion science rows."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import requests
from bs4 import BeautifulSoup

root=Path(__file__).resolve().parent
mirror=sys.argv[1] if len(sys.argv)>1 else 'cfa'
host={'cfa':'https://vizier.cfa.harvard.edu','idia':'https://vizier.idia.ac.za','naoj':'https://vizier.nao.ac.jp','china':'https://vizier.china-vo.org'}[mirror]
max_bytes=524288
numeric_union='12..14|20..22'
base={'-source':'METAtab','catid':'0','-out':'tabid,name','-sort':'tabid'}
controls={
    'range_complete':dict(base,tabid='12..14',**{'-out.max':'8'}),
    'union_complete':dict(base,tabid=numeric_union,**{'-out.max':'8'}),
    'union_exact_cap':dict(base,tabid=numeric_union,**{'-out.max':'6'}),
    'union_overflow':dict(base,tabid=numeric_union,**{'-out.max':'2'}),
    'empty':dict(base,tabid='90000000',**{'-out.max':'8'}),
    'wrong_column':dict(base,tabid='12..14',**{'-out':'tabid,absentprobe188','-out.max':'8'}),
    'wrong_constraint':dict(base,absentprobe188='99999',tabid='12..14',**{'-out.max':'8'}),
    'wrong_syntax':dict(base,tabid='12..x',**{'-out.max':'2'}),
    'catalogue_identity':{'-source':'METAcat','catid':'36850074','-out':'catid,name,title','-out.max':'2'},
    'table_identity':{'-source':'METAtab','catid':'36850074','-out':'catid,tabid,name,nrows','-out.max':'16','-sort':'tabid'},
}
orion_tables=('tableb1','t-g140h','t-g235h','t-g395h')
prefix='J/A+A/685/A74/'


def local(tag):
    return tag.rsplit('}',1)[-1]


def get(path,params):
    try:
        return checked_get(path,params)
    except requests.RequestException as err:
        return {'http':None,'error':type(err).__name__,'path':path,'params':params},None


def checked_get(path,params):
    target=host+path
    with requests.get(target,params=params,allow_redirects=False,stream=True,timeout=18) as response:
        outcome={'http':response.status_code,'request_url':response.url,'mime':response.headers.get('Content-Type','')}
        if response.status_code!=200 or not response.url.startswith(target+'?'):
            return outcome,None
        body=bytearray()
        for chunk in response.iter_content(8192):
            body.extend(chunk)
            if len(body)>max_bytes:
                raise ValueError('Metadata response exceeds bound')
    return outcome,bytes(body)


def xml_probe(item):
    label,params=item
    assert params['-source'] in ('METAtab','METAcat')
    result,body=get('/viz-bin/votable',params)
    if not body:
        return label,result
    try:
        doc=ET.fromstring(body)
    except ET.ParseError:
        return label,{**result,'error':'non-XML response; no metadata accepted'}
    table_list=[el for el in doc.iter() if local(el.tag)=='TABLE']
    result['body_sha256']=sha256(body).hexdigest()
    result['info']=[{'name':el.get('name'),'value':el.get('value'),'text':(el.text or '').strip()}
                    for el in doc.iter() if local(el.tag)=='INFO' and el.get('name') in ('QUERY_STATUS','Error','Warning','MaxTuples','service_protocol','-source')]
    result['resources']=[{k:el.get(k) for k in ('ID','name','type')} for el in doc.iter() if local(el.tag)=='RESOURCE']
    result['tables']=[]
    for table in table_list:
        vals=[[(e.text or '').strip() for e in tuple(tr)] for tr in table.iter() if local(tr.tag)=='TR']
        result['tables'].append({'name':table.get('name'),'ID':table.get('ID'),'nrows_attribute':table.get('nrows'),
                                 'fields':[e.get('name') for e in tuple(table) if local(e.tag)=='FIELD'],
                                 'rows':vals})
    return label,result


def form_schema(table):
    assert table in orion_tables
    result,body=get('/viz-bin/VizieR-3',{'-source':prefix+table})
    if not body:
        return table,result
    html=BeautifulSoup(body,'html.parser')
    scopes=[e.get('value') for e in html.find_all('input',attrs={'name':'-source'})]
    discovered={}
    for t in html.find_all('tr'):
        inp=t.find('input',attrs={'name':'-out'})
        if inp:
            name=inp.get('value')
            cols=[col.get_text(' ', strip=True) for col in t.find_all('td',recursive=False)]
            discovered[name]=cols
    keep=['Wave','Line','HIIInt','DF3Int','HIIwavefit','DF3wavefit','HII-SB','DF3-SB']
    result.update({'scopes':scopes,'fields':{k:discovered[k] for k in keep if k in discovered}})
    return table,result


if __name__=='__main__':
    if '--sample' in sys.argv:
        wanted={'range_complete','union_overflow','catalogue_identity'}
        controls={k:v for k,v in controls.items() if k in wanted}
    with ThreadPoolExecutor(max_workers=4) as pool:
        probes=dict(pool.map(xml_probe,controls.items()))
        schemas=dict(pool.map(form_schema,orion_tables))
    (root/f'{mirror}-controls.json').write_text(json.dumps({'metadata_controls':probes,'orion_schema_forms':schemas},indent=2)+'\n')
