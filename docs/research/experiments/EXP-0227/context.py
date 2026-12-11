"""Reads only existing vetted EXP-0224 decisions; no observed model fitting."""
from hashlib import sha256
import json
from pathlib import Path
import sys

previous = Path(sys.argv[1])
manifest = (previous/"manifest.sha256").read_text().splitlines()
blob = (previous/"decision.json").read_bytes()
digest = sha256(blob).hexdigest()
assert f"{digest}  decision.json" in manifest
doc = json.loads(blob)
assert doc["decision"] == "unsupported: DF2 does not have two valid single-ridge cuts"
print(json.dumps({"source_decision_sha256":digest,
                  "observed_study_decision":doc["decision"],
                  "observed_profile_treated_as":"unassigned projected emission ridges",
                  "fixed_observed_competing_cut_arcsec":0.5,
                  "observed_nominal_profile_peaks":doc["cut_evidence"]["0.5"]["nominal_sampled_peaks"],
                  "persistence_of_observed_signed_ridge_conflict":doc["cut_evidence"]["0.5"]["status_over_frozen_grid"]["signed_contrast"],
                  "observed_profile_was_fit_in_EXP0227":False,
                  "observed_result_or_gate_reopened":False},indent=2))
