"""Repeat HEAD receipt checks for three exact planned bands. No data bodies."""
from hashlib import sha256
import json

import requests

from access import OUT, PROTOCOL, SODA, probe

def main():
    assert sha256((OUT/'DESIGN.md').read_bytes()).hexdigest()==PROTOCOL
    plan=json.loads((OUT/'plan.json').read_text())
    assert plan['archive_soda_sync_url']==SODA
    assert plan['archive_publisher_did']=='ivo://eso.org/ID?ADP.2017-06-13T09:14:28.967'
    assert not plan['approved_science_data_access_granted']
    shared={'ID':plan['archive_publisher_did'],'CIRCLE':' '.join(map(str,plan['circle_icrs_deg']))}
    def vac(m):
        inv_micron_squared=(1e-6/m)**2
        return m*(1.+.0000834254+.02406147/(130.-inv_micron_squared)+.00015998/(38.9-inv_micron_squared))
    bands={k:dict(shared,BAND=' '.join(map(str,v['BAND_observed_air_m']))) for k,v in plan['windows'].items()}
    bands['blue_vacuum_candidate']=dict(shared,BAND=' '.join(str(vac(m)) for m in plan['windows']['blue']['BAND_observed_air_m']))
    with requests.Session() as session:
        result={f'soda_{name}_HEAD':probe(session,'HEAD',SODA,params,use_range=True) for name,params in bands.items()}
    (OUT/'soda-bands-HEAD-report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
