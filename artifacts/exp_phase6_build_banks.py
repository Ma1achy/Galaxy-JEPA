"""Build PR #4-compliant full and conditional K=30 untrained banks in a single pass per seed.

Each seed extracts the untrained ViT-S/16 embedding matrix ONCE on MPS and scores all 37
Scheme 1 features on BOTH ``population='full'`` and ``population='conditional'`` before
flushing both JSON records to ``runs/exp_v1/phase6_ladder/shared/``. Resumable after every
seed; leaves ``runs/ladder_v2/shared/p1_untrained_bank.json`` untouched.

Usage:
    GJ_CONFIG=configs/pretrain_v2.yaml F0_CACHE_BASE="/Volumes/X10 Pro/galaxy-jepa/runs/m_v2/cache" \
      F0_NORM_PREFIX=246d8de6ba9a LADDER_SPLIT=identical \
      .venv/bin/python artifacts/exp_phase6_build_banks.py --seeds 30
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from j4_spread_controls import _release, prepare  # noqa: E402

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402
from galaxy_jepa.probing import controls as ctl  # noqa: E402
from galaxy_jepa.probing.extract import feature_embeddings  # noqa: E402
from galaxy_jepa.probing.ladder import untrained_split_key  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs" / "exp_v1" / "phase6_ladder" / "shared"
MAX_TRAIN = 40_000


def _key(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _load_or_init(path: Path, *, population: str, model_key: str, split_key: str, pixels_key: str) -> dict:
    if not path.exists():
        return {
            "population": population,
            "model_key": model_key,
            "split_key": split_key,
            "pixels_key": pixels_key,
            "max_train": MAX_TRAIN,
            "seeds": {},
        }
    rec = json.loads(path.read_text())
    for k, want in (("population", population), ("model_key", model_key), ("split_key", split_key), ("pixels_key", pixels_key)):
        if rec.get(k) != want:
            raise SystemExit(f"Bank {path} mismatch on {k}: got {rec.get(k)!r}, want {want!r}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--checkpoint", default="runs/exp_v1/c4_lejepa_d4/encoder.pt")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup = prepare(args.checkpoint, MAX_TRAIN, label="P1-PHASE6", sources=1)
    pc, device = setup.pc, setup.device
    labels_full = setup.labels
    labels_cond = labels_full.with_population("conditional")
    train_ids, test_ids, ds = setup.train_ids, setup.test_ids, setup.ds
    features = list(labels_full.features)

    frozen = load_frozen_encoder(setup.ckpt)
    model_key = _key(dict(frozen.config))
    pixels_key = setup.cfg.normalisation.content_hash
    sk_full = untrained_split_key(train_ids, test_ids, population="full")
    sk_cond = untrained_split_key(train_ids, test_ids, population="conditional")

    p_full = OUT_DIR / "p1_untrained_bank_full.json"
    p_cond = OUT_DIR / "p1_untrained_bank_conditional.json"
    rec_full = _load_or_init(p_full, population="full", model_key=model_key, split_key=sk_full, pixels_key=pixels_key)
    rec_cond = _load_or_init(p_cond, population="conditional", model_key=model_key, split_key=sk_cond, pixels_key=pixels_key)

    todo = [s for s in range(args.seeds) if str(s) not in rec_full["seeds"] or str(s) not in rec_cond["seeds"]]
    print(f"P1-PHASE6: {len(train_ids):,} train + {len(test_ids):,} test | full={sk_full} cond={sk_cond}", file=sys.stderr)
    print(f"P1-PHASE6: {args.seeds - len(todo)}/{args.seeds} seeds done, {len(todo)} to build", file=sys.stderr)

    for idx, seed in enumerate(todo, start=1):
        t0 = time.perf_counter()
        _release(device)
        mat = ctl.untrained_encoder_matrix(frozen.config, ds, device=device, seed=seed)
        t_ex = time.perf_counter() - t0
        aucs_full: dict[str, float] = {}
        aucs_cond: dict[str, float] = {}
        for feat in features:
            tr_f = feature_embeddings(mat, labels_full, feat, train_ids)
            te_f = feature_embeddings(mat, labels_full, feat, test_ids)
            aucs_full[feat] = float(ctl._safe_auc(tr_f, te_f, c=pc.c))
            tr_c = feature_embeddings(mat, labels_cond, feat, train_ids)
            te_c = feature_embeddings(mat, labels_cond, feat, test_ids)
            aucs_cond[feat] = float(ctl._safe_auc(tr_c, te_c, c=pc.c))
        del mat
        _release(device)
        rec_full["seeds"][str(seed)] = aucs_full
        rec_cond["seeds"][str(seed)] = aucs_cond
        p_full.write_text(json.dumps(rec_full, indent=1))
        p_cond.write_text(json.dumps(rec_cond, indent=1))
        dt = time.perf_counter() - t0
        left_h = (len(todo) - idx) * dt / 3600.0
        print(
            f"  seed {seed:2d}: {dt:5.0f}s (extract {t_ex:.0f}s, 2x37 fits {dt - t_ex:.0f}s)  "
            f"{idx}/{len(todo)} done, ~{left_h:.1f} h left",
            file=sys.stderr,
        )

    print(f"P1-PHASE6: complete K={len(rec_full['seeds'])} full + K={len(rec_cond['seeds'])} conditional", file=sys.stderr)
    if len(rec_full["seeds"]) >= 2:
        med_f = float(np.median([np.mean([rec_full["seeds"][s][f] for s in rec_full["seeds"]]) for f in features]))
        med_c = float(np.median([np.mean([rec_cond["seeds"][s][f] for s in rec_cond["seeds"]]) for f in features]))
        print(f"P1-PHASE6: median bar mean — full={med_f:.4f}  conditional={med_c:.4f}", file=sys.stderr)


if __name__ == "__main__":
    main()
