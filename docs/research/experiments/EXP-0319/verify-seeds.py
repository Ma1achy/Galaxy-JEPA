"""Replay three exact authored DEV seed expressions without importing dataset or GPU paths."""
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys


def source_terms(file):
    m=ast.parse(Path(file).read_text())
    defs={d.name:d for d in m.body if isinstance(d,ast.FunctionDef)}
    values={target.id:d.value for d in m.body if isinstance(d,ast.Assign)
            for target in d.targets if isinstance(target,ast.Name)}
    categories=ast.literal_eval(next(d.value for d in m.body if isinstance(d,ast.AnnAssign) and
                                       d.target.id=="CATEGORY_RENDER_RECIPES"))
    runner=defs["measure_dev_category_baselines"]
    terms={"scene":next(d.value for d in ast.walk(runner) if isinstance(d,ast.Assign) and
                        any(isinstance(t,ast.Name) and t.id=="seed_val" for t in d.targets))}
    for name,func,argument in (("detector","apply_mode_b_forward_model","rng"),
                               ("cnn","train_and_eval_real_vs_fake_cnn","seed")):
        call=next(d for d in ast.walk(runner) if isinstance(d,ast.Call) and isinstance(d.func,ast.Name)
                  and d.func.id==func)
        terms[name]=next(k.value for k in call.keywords if k.arg==argument)
    env={"sha256":sha256}
    if "_dev_category_seed" in defs:
        env["DEV_CATEGORY_SEED_SCHEME"]=ast.literal_eval(values["DEV_CATEGORY_SEED_SCHEME"])
        exec(compile(ast.Module(body=[defs["_dev_category_seed"]],type_ignores=[]),file,"exec"),env)
    seeds={}
    count=next(d.value.value for d in ast.walk(runner) if isinstance(d,ast.Assign) and
               any(isinstance(t,ast.Name) and t.id=="n_renders_per_cat" for t in d.targets))
    for rec in categories:
        category=rec["category"]
        row={}
        for stage,expression in terms.items():
            code=compile(ast.Expression(expression),file,"eval")
            row[stage]=[eval(code,env,{"cat":category,"k":k}) for k in range(1 if stage=="cnn" else count)]
        seeds[category]=row
    return {"scheme":env.get("DEV_CATEGORY_SEED_SCHEME"),"seeds":seeds}


if len(sys.argv)>1:
    print(json.dumps(source_terms(sys.argv[1])))
else:
    def under(file,key):
        return json.loads(subprocess.check_output([sys.executable,__file__,file],env=dict(os.environ,PYTHONHASHSEED=key)))
    older={str(key):under("accepted.py",str(key)) for key in (1,2)}
    newer={str(key):under("candidate.py",str(key)) for key in (1,2,19)}
    assert list(older["1"]["seeds"])==list(newer["1"]["seeds"])
    assert older["1"]!=older["2"]
    assert newer["1"]==newer["2"]==newer["19"]
    declared=newer["1"]["scheme"]
    for cat,actual in newer["1"]["seeds"].items():
        for stage,entries in actual.items():
            expected=[int.from_bytes(sha256(chr(0).join([declared,stage,cat,str(k)]).encode()).digest()[:4],"big")
                      for k in range(1 if stage=="cnn" else 12)]
            assert entries==expected
    def counts(table):
        return {stage:len({seed for row in table["seeds"].values() for seed in row[stage]})
                for stage in ("scene","detector","cnn")}
    assert counts(newer["1"])=={"scene":108,"detector":108,"cnn":9}
    print(json.dumps({"hash_seed_inputs":[1,2,19],
        "old_pair_changes_by_stage":{stage:sum(x!=y
            for cat,row in older["1"]["seeds"].items()
            for x,y in zip(row[stage],older["2"]["seeds"][cat][stage],strict=True))
            for stage in ("scene","detector","cnn")},
        "patched_unique_seed_counts":counts(newer["1"]),
        "patched_counts":{"scene":108,"detector":108,"cnn":9},
        "spirals_first_old_seed_1":{k:v[0] for k,v in older["1"]["seeds"]["spirals"].items()},
        "spirals_first_old_seed_2":{k:v[0] for k,v in older["2"]["seeds"]["spirals"].items()},
        "spirals_first_versioned":{k:v[0] for k,v in newer["1"]["seeds"]["spirals"].items()},
        "scheme":declared},indent=2))
