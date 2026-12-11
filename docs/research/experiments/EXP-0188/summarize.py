"""Summarize mirror metadata controls without promoting a different science endpoint."""
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parent
results = {}
all_metadata = {}
for p in sorted(root.glob('*-controls.json')):
    mirror = p.stem.removesuffix('-controls')
    raw = json.loads(p.read_text())
    metadata,forms=raw['metadata_controls'],raw['orion_schema_forms']
    tests={}
    for name,result in metadata.items():
        assert re.search(r'(?:METAcat|METAtab)',result.get('request_url','') or str(result.get('params',{})))
        info = result.get('info',[])
        statuses=[entry['value'] for entry in info if entry['name']=='QUERY_STATUS']
        error=next((entry['value'] for entry in info if entry['name']=='Error' and entry['value'].strip()),None)
        tests[name]={'http':result['http'],'query_status':statuses,'error':result.get('error',error),
                     'table_count':len(result.get('tables',[])),'total_rows':sum(len(t['rows']) for t in result.get('tables',[]))}
    results[mirror]={'metadata_test_results':tests,
                     'valid_scoped_schema_forms':[key for key,value in forms.items()
                                                  if value.get('scopes')==['J/A+A/685/A74/'+key] and value.get('fields')],
                     'full_controls_executed':all(key in tests for key in ('union_complete','union_exact_cap','wrong_syntax')),
                     'science_rows_requested':0}
    all_metadata[mirror]=metadata

# Deterministic derivation for this observed outage. New successful controls require
# a separate substantive gate review rather than automatic promotion.
assert all(not any(result.get('tables') for result in metadata.values()) for metadata in all_metadata.values())
summary={'state':'unavailable: equivalent live mirror contract not demonstrated',
         'truncation_observed':False,'numeric_selector_success_observed':False,
         'verified_mirror_for_science_rows':None,'mirrors':results}
print(json.dumps(summary,indent=2))
