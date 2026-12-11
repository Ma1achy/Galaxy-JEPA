"""Verify prior experiment boundaries and emit a compact bridge record."""
from hashlib import sha256
import json
from pathlib import Path
import sys

p0224,p0227 = map(Path,sys.argv[1:3])
def check(directory,label):
    raw = (directory/label).read_bytes()
    checksum = sha256(raw).hexdigest()
    assert f"{checksum}  {label}" in (directory/"manifest.sha256").read_text().splitlines()
    return json.loads(raw),checksum

previous,old_hash = check(p0224,"decision.json")
manufactured,new_hash = check(p0227,"context.json")
assert previous["decision"]=="unsupported: DF2 does not have two valid single-ridge cuts"
assert manufactured["observed_result_or_gate_reopened"] is False
print(json.dumps({"observed_width_and_offset_gate_unchanged":True,
                  "exp0224_decision_sha256":old_hash,
                  "exp0227_context_sha256":new_hash,
                  "observed_profiles_read_or_fit_in_exp0231":False,
                  "observed_decision":previous["decision"]},indent=2))
