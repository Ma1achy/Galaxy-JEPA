"""Explain the frozen two-cut stop rule with explicit candidate peaks."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

base = Path(__file__).resolve().parent
doc = json.loads((base/"report.json").read_text())
assert doc["native_inputs_valid_all_kernels"]
diagnostics = doc["all_frozen_variant_profile_diagnostics"]
records = {}
for cut in (0.,.5):
    sub = [r for r in diagnostics if r["x_arcsec"]==cut]
    assert len(sub)==162
    counts = {name:dict(Counter(r["fits"][name]["status"] for r in sub))
              for name in ("F212N","F210M","signed_contrast","F770W")}
    nominal, = [r for r in doc["raw_profile_points_mjy_sr"] if r["target"]==.30 and r["x_arcsec"]==cut]
    peaks = {}
    for name in ("signed_difference","matched_F770W"):
        y = np.array(nominal["y_arcsec"])
        values = np.array(nominal[name])
        side = np.abs(y)>=1.-1e-8
        residual = values-np.polyval(np.polyfit(y[side],values[side],1),y)
        pos = find_peaks(residual)[0]
        peaks[name] = [{"sampled_y_arcsec":float(y[i]),"sideband_residual_mjy_sr":float(residual[i]),
                        "relative_sampled_peak_amplitude":float(residual[i]/residual.max())}
                       for i in pos if np.abs(y[i])<1.]
    records[str(cut)] = {"status_over_frozen_grid":counts,"nominal_sampled_peaks":peaks}
assert records["0.5"]["status_over_frozen_grid"]["signed_contrast"] == {"multiple comparable ridges":162}
print(json.dumps({"decision":"unsupported: DF2 does not have two valid single-ridge cuts",
                  "cause":"fixed x=+0.5 arcsec signed profile has multiple comparable ridges across every frozen condition",
                  "computed_width_or_offset_scope":"unqualified diagnostic only on x=0; no aggregate nor physical offset",
                  "uncertainty_scope":"formal conditional interval stage stops on deterministic ambiguity; nominal independent-native ERR screen is a diagnostic only",
                  "cut_evidence":records},indent=2))
