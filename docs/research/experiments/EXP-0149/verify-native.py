"""Verify the narrow selector scope without rerendering."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
old_dir=Path("/tmp/rosse-exp0098-latest").read_text().strip()
new_dir=Path("/tmp/rosse-exp0147-latest").read_text().strip()
before=json.loads((root/"exp0098-reference.json").read_text())
phase=json.loads((root/"exp0080-reference.json").read_text())
after=json.loads((root/"exp0147-reference.json").read_text())["capture_manifest"]
for k in ("side","camera","scenePixelArcsec","sceneArcsecPerHr"):
    assert before[k]==phase[k]==after[k]
assert phase["filters"]==after["filters"]==["hst.acs.f814w"]*3
assert before["filters"][2]=="hst.acs.f814w"
out={}
for seed in ("7","628","941"):
    a=(Path(old_dir)/f"only-{seed}.f32").read_bytes()
    b=(Path(new_dir)/"point"/f"{seed}.f32").read_bytes()
    assert sha256(a).hexdigest()==before["captures"][seed]["only"]["sha256"]
    assert sha256(b).hexdigest()==after["captures"]["point"][seed]
    x,y=(np.frombuffer(raw,"<f4").reshape(3,before["side"],before["side"]) for raw in (a,b))
    assert x[2].tobytes()==y[1].tobytes()
    out[seed]={"common_F814W_plane_sha256":sha256(x[2].tobytes()).hexdigest(),
               "source_slots":before["captures"][seed]["only"]["slots"]}
print(json.dumps(out,indent=2))
