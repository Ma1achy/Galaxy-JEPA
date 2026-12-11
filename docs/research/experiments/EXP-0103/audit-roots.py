"""Validate the macro slot-family witness against the published EXP-0072 audit."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

packed, independent = map(Path,sys.argv[1:])
audit = json.loads(independent.read_bytes())
metadata = json.loads((packed/'inputs.json').read_bytes())
records = {}
for seed,item in metadata['seeds'].items():
    path = item['paths']['roots']
    content = (packed/path['file']).read_bytes()
    prior = next(case for case in audit['cases']
                 if str(case['seed']) == seed and case['variant'] == 'baseline')
    digest = sha256(content).hexdigest()
    assert digest == path['sha256'] == prior['macro']['sha256']
    root = np.frombuffer(content,'<u4').reshape(-1,metadata['stride'])
    assert root.shape == (8951,16)
    packed_population = root[:,3]
    component = (packed_population >> 8) & 15
    flags = packed_population >> 14
    archetype = (flags >> 6) & 7
    np.testing.assert_array_equal(np.flatnonzero(archetype == 2),np.arange(2646,3350))
    np.testing.assert_array_equal(np.flatnonzero(archetype == 3),np.arange(3350,4351))
    assert (component[3350:4351] == 6).all()
    assert ((flags[2646:4351] & 7) == 0).all()
    records[seed] = digest
print(json.dumps({'independent_audit_sha256':sha256(independent.read_bytes()).hexdigest(),
                  'expected_root_sha256_by_seed':records,
                  'families':{'hii':[2646,3350],'young_clump':[3350,4351]}},indent=2))
