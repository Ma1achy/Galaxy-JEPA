"""Discover M51 FEAST product metadata without accessing FITS or catalogue rows."""
import json
from pathlib import Path
import sys

from bs4 import BeautifulSoup
import requests

out = Path(sys.argv[1])
session = requests.Session()


def mast(service,params,pagesize=200,page=1):
    request = dict(service=service,params=params,format='json',pagesize=pagesize,page=page)
    response = session.post('https://mast.stsci.edu/api/v0/invoke',
                            data={'request':json.dumps(request)},timeout=22)
    response.raise_for_status()
    result = response.json()
    if result.get('status') == 'ERROR':
        raise RuntimeError(result)
    return request,result


def main():
    h = session.get('https://feast-survey.github.io/catalogues/',timeout=15)
    h.raise_for_status()
    doc = BeautifulSoup(h.text,'html.parser')
    heading = next(el for el in doc.select('h2,h3,h4') if el.get_text(strip=True) == 'M51')
    links=[]
    for el in heading.next_elements:
        if getattr(el,'name',None) in ['h2','h3','h4']:
            break
        if getattr(el,'name',None) == 'a' and el.get_text(strip=True) == 'Download':
            links.append(el.get('href'))
    mosaic = session.get('https://feast-survey.github.io/data_release_post/',timeout=15)
    result = {'feast_catalogue_links_M51_in_order_eYSCI_eYSCII_optical':links,
              'mosaic_release_status':mosaic.status_code,
              'mosaic_coming_soon': 'released soon' in BeautifulSoup(mosaic.text,'html.parser').get_text()}
    request, response = mast('Mast.Caom.Filtered',{'columns':'*','filters':[
        {'paramName':'proposal_id','values':['1783']},{'paramName':'obs_collection','values':['JWST']},
        {'paramName':'target_name','values':['NGC5194-NIRCAM']},
    ]})
    result['query']=request
    cols = ('obsid','obs_id','target_name','proposal_id','calib_level','filters','instrument_name','productType',
            's_ra','s_dec','s_region','t_exptime','dataRights','dataURL','obs_collection','dataproduct_type')
    selected=[{k:row[k] for k in cols if k in row} for row in response['data']
              if row.get('calib_level')==3 and row.get('filters') in ('F150W','F187N','F200W')]
    result['observations']=selected
    result['query_status']=response.get('status')
    result['row_total_this_page']=len(response['data'])
    (out/'records.json').write_text(json.dumps(result,indent=2)+'\n')
    if selected and '--products' in sys.argv:
        request, response = mast('Mast.Caom.Products',{'obsid':','.join(str(row['obsid']) for row in selected)})
        keep = ('obsID','obs_id','parent_obsid','productFilename','dataURI','size','calib_level','productSubGroupDescription','description','dataRights')
        result['products_query']=request
        result['products']=[{k:row[k] for k in keep if k in row} for row in response['data']
                            if row.get('productSubGroupDescription')=='I2D']
    (out/'records.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
