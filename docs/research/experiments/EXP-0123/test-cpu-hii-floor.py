"""Replay old and corrected CPU H II functions on a fixed synthetic sample."""
import ast
import hashlib
import json
from pathlib import Path

import torch
from galaxy_jepa.splats import renderer

root = Path(__file__).resolve().parent
stock = ast.parse((root / 'stock/renderer.py').read_text())
name = '_eval_hii_shell_3d_torch'
function = next(n for n in stock.body if isinstance(n, ast.FunctionDef) and n.name == name)
space = vars(renderer).copy()
exec(compile(ast.Module(body=[function], type_ignores=[]), 'stock/renderer.py', 'exec'), space)
before = space[name]
after = getattr(renderer,name)
torch.set_num_threads(1)
torch.manual_seed(628)
xyz = (2 * torch.rand((8192,3)) - 1) * 0.9
q = xyz.square().sum(dim=-1)
salt = torch.rand((8, 3)) * 6.283185307
rows = []
for detail in (0., 0.8, 1., 1.3203125, 1.35):
    stock_values = torch.stack([before(xyz,q,phase,detail) for phase in salt])
    fixed_values = torch.stack([after(xyz,q,phase,detail) for phase in salt])
    negative = stock_values < 0
    assert torch.equal(stock_values[~negative],fixed_values[~negative])
    assert torch.equal(fixed_values[negative],torch.zeros_like(fixed_values[negative]))
    rows.append({
        'detail':detail, 'samples':stock_values.numel(),
        'negatives':int(negative.sum()),
        'stock_minimum':float(stock_values.min()),
        'candidate_minimum':float(fixed_values.min()),
        'stock_values_sha256':hashlib.sha256(stock_values.numpy().tobytes()).hexdigest(),
        'candidate_values_sha256':hashlib.sha256(fixed_values.numpy().tobytes()).hexdigest(),
    })
assert rows[3]['negatives']>0
print(json.dumps(rows,indent=2))
