"""Keep compact EXP-0127 results and checksums without committing raw sweeps."""
import hashlib
import json
from pathlib import Path
import sys

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
main=json.loads((root/'report.json').read_text())
first=json.loads((root/'corrected-2048-4096.json').read_text())
pilot=json.loads((root/'quick-corrected.json').read_text())
assert main['reference_limits']['passes']
assert main['reference_refined_case_count']==1
local_artifacts={}
for path in sorted(root.glob('*.json')):
    if path.name.startswith(('invalid-','corrected-','quick-corrected')) or path.name=='report.json':
        local_artifacts[path.name]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size,
                                    'invalid_omitted_transverse_gaussian':path.name.startswith('invalid-')}
print(json.dumps({
    **{k:v for k,v in main.items() if k!='cases'},
    'coarse_reference_pilot':pilot['reference_limits'],
    'unrefined_primary_reference':first['reference_limits'],
    'one_refined_case':[{k:v for k,v in x.items() if k!='methods'} for x in main['cases'] if 'superseded_reference_gate' in x],
    'local_artifacts':local_artifacts,
},indent=2,allow_nan=False))
