"""Phase 5 / PR #8: Unconfounded 4-family SSL comparison on pretrain_v2 + D4 + hygiene.

Trains four matched ViT-S/16 SSL families from identical seed_init, identical data order,
identical 871-outlier exclusion, identical 4.0-epoch (101,200-step) completed cosine schedule,
identical ``grad_clip = 1.0``, and MPS ``bf16`` autocast:

  * ``c1_ijepa_d4``  — Corrected I-JEPA (β = 0.0, λ = 0.0) + deterministic per-step D4
  * ``c4_lejepa_d4`` — True LeJEPA (NO EMA, NO predictor, 2 global + 2 local D4 views + SIGReg)
  * ``c2_moco_d4``   — Matched MoCo v2/v3 + deterministic per-step D4
  * ``c3_mae_d4``    — Matched MAE (75% mask, norm-pix) + deterministic per-step D4

Each arm is segmented every 0.5 epoch and probed in an isolated subprocess (reusing
``exp_ijepa_redo.py --probe-ckpt``) on both ``mean_b11`` and ``gmask15_b11`` plus final
``attentive_b11``. Zero historical artefacts are modified.

Usage:
    .venv/bin/python artifacts/exp_phase5_ssl.py --arm c4_lejepa_d4 --plan
    .venv/bin/python artifacts/exp_phase5_ssl.py --arm c1_ijepa_d4
    .venv/bin/python artifacts/exp_phase5_ssl.py --arm c4_lejepa_d4
    .venv/bin/python artifacts/exp_phase5_ssl.py --arm c2_moco_d4
    .venv/bin/python artifacts/exp_phase5_ssl.py --arm c3_mae_d4
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

# Pin pretrain_v2 / probe_v2 canonical environment BEFORE importing f0_preconditions or almagest
os.environ.setdefault("GJ_CONFIG", "configs/pretrain_v2.yaml")
os.environ.setdefault("F0_CACHE_BASE", "/Volumes/X10 Pro/galaxy-jepa/runs/m_v2/cache")
os.environ.setdefault("F0_NORM_PREFIX", "246d8de6ba9a")
V2_NORM_PREFIX = "246d8de6ba9a"

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "artifacts") not in sys.path:
    sys.path.insert(0, str(REPO / "artifacts"))

from exp_ijepa_redo import (  # noqa: E402
    EXP_DOC_ROOT,
    EXP_RUN_ROOT,
    GRAD_CLIP,
    MONITOR_BATCH,
    TRIM_FRAC,
    _atomic_write_json,
    _get_or_compute_outliers,
    _merge_traces,
    _probe_checkpoint_subprocess,
    _sanitise,
)

from galaxy_jepa.callbacks.checkpoint import TrainCheckpointer  # noqa: E402
from galaxy_jepa.core.config import config_hash  # noqa: E402
from galaxy_jepa.data.augment import d4_batch_transform  # noqa: E402
from galaxy_jepa.data.dataset import ResumableShuffle, StampDataset  # noqa: E402
from galaxy_jepa.harness import build_objective, seed_init  # noqa: E402
from galaxy_jepa.masking.blocks import MaskConfig  # noqa: E402
from galaxy_jepa.models.vit import save_encoder  # noqa: E402
from galaxy_jepa.objectives.jepa import JepaConfig  # noqa: E402
from galaxy_jepa.objectives.lejepa import Lejepa, LejepaConfig  # noqa: E402
from galaxy_jepa.objectives.loop import learning_rate, train_objective  # noqa: E402
from galaxy_jepa.objectives.mae import MaeConfig  # noqa: E402
from galaxy_jepa.objectives.moco import MocoConfig  # noqa: E402

BATCH_SIZE = 32
WARMUP_STEPS = 1250


@dataclasses.dataclass(frozen=True)
class Phase5Arm:
    name: str
    family: str  # "jepa" | "lejepa" | "moco" | "mae"
    epochs: float = 4.0
    seed: int = 0
    grad_clip: float = GRAD_CLIP
    probe_every_ep: float = 0.5
    batch_d4: bool = True


ARMS: dict[str, Phase5Arm] = {
    "c1_ijepa_d4": Phase5Arm("c1_ijepa_d4", family="jepa", batch_d4=True),
    "c4_lejepa_d4": Phase5Arm("c4_lejepa_d4", family="lejepa", batch_d4=False),
    "c2_moco_d4": Phase5Arm("c2_moco_d4", family="moco", batch_d4=True),
    "c3_mae_d4": Phase5Arm("c3_mae_d4", family="mae", batch_d4=True),
}


def _build_arm_objective(
    arm: Phase5Arm,
    *,
    total_steps: int,
    ckpt_every: int,
    img_size: int,
    model_kwargs: dict[str, Any],
) -> tuple[Any, Any, dict[str, Any]]:
    """Construct ``(objective, obj_config, schedule_dict)`` for a Phase 5 arm."""
    encoder = seed_init(arm.seed, img_size, model_kwargs)
    if arm.family == "jepa":
        ocfg: Any = JepaConfig(
            steps=total_steps,
            batch_size=BATCH_SIZE,
            lr=1.25e-4,
            lr_final=1.25e-7,
            weight_decay=0.04,
            warmup_steps=WARMUP_STEPS,
            ema_start=0.996,
            ema_end=1.0,
            pred_dim=192,
            pred_depth=6,
            pred_heads=6,
            mask=MaskConfig(beta=0.0),
            petro_k=2.5,
            global_box_frac=0.40,
            sigreg_lambda=0.0,
            monitor_every=100,
            checkpoint_every=ckpt_every,
            seed=arm.seed,
        )
        obj: Any = build_objective(ocfg, encoder)
        sched: dict[str, Any] = {
            "steps": total_steps,
            "lr": ocfg.lr,
            "lr_final": ocfg.lr_final,
            "warmup_steps": WARMUP_STEPS,
            "ema_start": ocfg.ema_start,
            "ema_end": ocfg.ema_end,
        }
        return obj, ocfg, sched

    if arm.family == "lejepa":
        ocfg = LejepaConfig(
            steps=total_steps,
            batch_size=BATCH_SIZE,
            lr=1.25e-4,
            lr_final=1.25e-7,
            weight_decay=0.05,
            warmup_steps=WARMUP_STEPS,
            proj_hidden=2048,
            proj_dim=256,
            n_global_views=2,
            n_local_views=2,
            view_d4=True,
            sigreg_lambda=0.05,
            monitor_every=100,
            checkpoint_every=ckpt_every,
            seed=arm.seed,
        )
        obj = Lejepa(encoder, ocfg)
        sched = {
            "steps": total_steps,
            "lr": ocfg.lr,
            "lr_final": ocfg.lr_final,
            "warmup_steps": WARMUP_STEPS,
            "sigreg_lambda": ocfg.sigreg_lambda,
        }
        return obj, ocfg, sched

    if arm.family == "moco":
        ocfg = MocoConfig(
            steps=total_steps,
            batch_size=BATCH_SIZE,
            lr=1.875e-5,
            lr_final=1.875e-8,
            weight_decay=0.1,
            warmup_steps=WARMUP_STEPS,
            queue=65_536,
            momentum=0.999,
            tau=0.2,
            monitor_every=100,
            checkpoint_every=ckpt_every,
            seed=arm.seed,
        )
        obj = build_objective(ocfg, encoder)
        sched = {
            "steps": total_steps,
            "lr": ocfg.lr,
            "lr_final": ocfg.lr_final,
            "warmup_steps": WARMUP_STEPS,
            "momentum": ocfg.momentum,
        }
        return obj, ocfg, sched

    if arm.family == "mae":
        ocfg = MaeConfig(
            steps=total_steps,
            batch_size=BATCH_SIZE,
            lr=1.875e-5,
            lr_final=1.875e-8,
            weight_decay=0.05,
            warmup_steps=WARMUP_STEPS,
            mask_ratio=0.75,
            norm_pix=True,
            monitor_every=100,
            checkpoint_every=ckpt_every,
            seed=arm.seed,
        )
        obj = build_objective(ocfg, encoder)
        sched = {
            "steps": total_steps,
            "lr": ocfg.lr,
            "lr_final": ocfg.lr_final,
            "warmup_steps": WARMUP_STEPS,
            "mask_ratio": ocfg.mask_ratio,
        }
        return obj, ocfg, sched

    raise ValueError(f"unknown family {arm.family!r}")


def run_arm(arm: Phase5Arm, *, plan: bool = False, smoke_steps: int | None = None) -> None:
    from f0_preconditions import check
    from i2_sigreg_run import _split_ids

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
        force=True,
    )
    cfg, cache = check(verbose=False)
    assert cfg.normalisation is not None and cfg.normalisation.content_hash.startswith(
        V2_NORM_PREFIX
    ), f"expected pretrain_v2 norm {V2_NORM_PREFIX}, got {cfg.normalisation}"
    train_ids, monitor_ids, _ = _split_ids(cfg)
    outliers = _get_or_compute_outliers(cache)

    ds_train = StampDataset(cache, {}, train_ids, scalars=cache.scalars, exclude_ids=outliers)
    n_excluded = len([i for i in train_ids if int(i) in cache]) - len(ds_train)
    steps_per_epoch = len(ds_train) // BATCH_SIZE
    total_steps = int(round(arm.epochs * steps_per_epoch))
    n_segs = max(1, int(round(arm.epochs / arm.probe_every_ep)))
    probe_points = sorted(
        {
            min(total_steps, int(round((k * arm.probe_every_ep) * steps_per_epoch)))
            for k in range(1, n_segs + 1)
        }
    )
    ckpt_every = max(1, steps_per_epoch // 4)
    keep = (total_steps // ckpt_every) + len(probe_points) + 4

    out_dir = EXP_RUN_ROOT / arm.name
    doc_path = EXP_DOC_ROOT / f"{arm.name}_trajectory.json"
    _, ocfg, sched = _build_arm_objective(
        arm,
        total_steps=total_steps,
        ckpt_every=ckpt_every,
        img_size=cache.index.height,
        model_kwargs=cfg.model.model_kwargs(),
    )

    plan_rec = {
        "arm": dataclasses.asdict(arm),
        "objective_config": dataclasses.asdict(ocfg),
        "n_train_raw": len(train_ids),
        "n_train_excluded_outliers": n_excluded,
        "n_train_clean": len(ds_train),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "probe_points": [
            {
                "step": s,
                "epoch": round(s / steps_per_epoch, 2),
                "lr_at_step": round(learning_rate(s - 1, ocfg), 9),
            }
            for s in probe_points
        ],
        "out_dir": str(out_dir),
        "doc_path": str(doc_path),
    }
    print(json.dumps(plan_rec, indent=2), file=sys.stderr, flush=True)
    if plan:
        return

    device = cfg.runtime.resolved_device()
    ac_dtype = torch.bfloat16 if (device.startswith("mps") or device.startswith("cuda")) else None
    mon_ds = StampDataset(cache, {}, monitor_ids[:MONITOR_BATCH], scalars=cache.scalars)
    monitor_batch = next(iter(DataLoader(mon_ds, batch_size=len(mon_ds), shuffle=False)))
    b_xform = d4_batch_transform if arm.batch_d4 else None

    if smoke_steps is not None:
        t0 = time.perf_counter()
        obj, _, _ = _build_arm_objective(
            arm,
            total_steps=total_steps,
            ckpt_every=ckpt_every,
            img_size=cache.index.height,
            model_kwargs=cfg.model.model_kwargs(),
        )
        sampler = ResumableShuffle(len(ds_train), seed=arm.seed)
        loader = DataLoader(ds_train, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True)
        res = train_objective(
            obj,
            loader,
            device=device,
            monitor_batch=monitor_batch,
            autocast_dtype=ac_dtype,
            collapse_floor=cfg.collapse_floor,
            stop_after=smoke_steps,
            grad_clip=arm.grad_clip,
            batch_transform=b_xform,
        )
        dt = time.perf_counter() - t0
        print(
            json.dumps(
                {
                    "smoke_arm": arm.name,
                    "steps": res.steps_completed,
                    "sec_per_step": round(dt / max(1, res.steps_completed), 3),
                    "first_loss": round(res.losses[0], 4) if res.losses else None,
                    "last_loss": round(res.losses[-1], 4) if res.losses else None,
                    "last_pred": round(res.prediction_losses[-1], 4)
                    if res.prediction_losses
                    else None,
                    "last_sigreg": round(res.sigreg_losses[-1], 4)
                    if res.sigreg_losses and math.isfinite(res.sigreg_losses[-1])
                    else None,
                    "erank": res.collapse_trace.get("effective_rank"),
                    "halted": res.halted,
                },
                indent=2,
            ),
            file=sys.stderr,
            flush=True,
        )
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    recipe_dict = {
        "arm": dataclasses.asdict(arm),
        "objective_config": dataclasses.asdict(ocfg),
        "model": cfg.model.model_kwargs(),
        "autocast": "bf16" if ac_dtype == torch.bfloat16 else None,
        "trim_frac": TRIM_FRAC,
        "n_train_clean": len(ds_train),
        "normalisation_hash": cfg.normalisation.content_hash,
    }
    ch = config_hash(recipe_dict)
    checkpointer = TrainCheckpointer(
        out_dir / "checkpoints",
        every=ckpt_every,
        keep=keep,
        config_hash=ch,
        normalisation_hash=cfg.normalisation.content_hash,
        schedule=sched,
    )

    traj_path = out_dir / "trajectory.json"
    traj: dict[str, Any] = (
        json.loads(traj_path.read_text())
        if traj_path.is_file()
        else {
            "plan": plan_rec,
            "config_hash": ch,
            "segments": [],
            "losses_summary": [],
        }
    )
    probed_steps = {int(seg["step"]) for seg in traj["segments"]}
    traces_path = out_dir / "traces.json"
    traces: dict[str, Any] = (
        json.loads(traces_path.read_text())
        if traces_path.is_file()
        else {"losses": [], "collapse_trace": {}}
    )

    for target_step in probe_points:
        latest = checkpointer.latest()
        done_so_far = int(latest["step"]) if latest is not None else 0
        ep_num = target_step / steps_per_epoch
        ep_tag = f"ep{ep_num:.1f}"
        enc_ckpt = out_dir / f"encoder_{ep_tag}.pt"
        probe_out = out_dir / f"probe_{ep_tag}.json"
        is_final = target_step == probe_points[-1]

        if done_so_far < target_step:
            delta = target_step - done_so_far
            print(
                f"\n=== [{arm.name}] Training segment {done_so_far:,} -> {target_step:,} "
                f"(+{delta:,} steps, {ep_num:.2f}/{arm.epochs:.1f} ep) ===",
                file=sys.stderr,
                flush=True,
            )
            t0 = time.perf_counter()
            sampler = ResumableShuffle(len(ds_train), seed=arm.seed)
            loader = DataLoader(ds_train, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True)
            obj, _, _ = _build_arm_objective(
                arm,
                total_steps=total_steps,
                ckpt_every=ckpt_every,
                img_size=cache.index.height,
                model_kwargs=cfg.model.model_kwargs(),
            )
            res = train_objective(
                obj,
                loader,
                device=device,
                monitor_batch=monitor_batch,
                checkpoint_path=enc_ckpt,
                autocast_dtype=ac_dtype,
                checkpointer=checkpointer,
                sampler=sampler,
                collapse_floor=cfg.collapse_floor,
                resume=True,
                stop_after=delta,
                grad_clip=arm.grad_clip,
                batch_transform=b_xform,
            )
            dt_seg = time.perf_counter() - t0
            traces["losses"] = _merge_traces(traces["losses"], res.losses)
            traces["collapse_trace"] = res.collapse_trace
            _atomic_write_json(traces_path, _sanitise(traces))

            if is_final and not res.halted:
                save_encoder(
                    obj.encoder,
                    out_dir / "encoder.pt",
                    extra={"arm": arm.name, "step": res.steps_completed, "config_hash": ch},
                )

            halted = res.halted
            steps_done = res.steps_completed
            last_loss = float(np.nanmean(res.losses[-200:])) if res.losses else float("nan")
            last_pred = (
                float(np.nanmean(res.prediction_losses[-200:]))
                if res.prediction_losses
                else float("nan")
            )
            sig_tail = [v for v in res.sigreg_losses[-200:] if math.isfinite(v)]
            last_sigreg = float(np.mean(sig_tail)) if sig_tail else None
            last_erank = (
                float(res.collapse_trace["effective_rank"][-1])
                if res.collapse_trace.get("effective_rank")
                else float("nan")
            )
            del obj, loader, sampler, res
            gc.collect()
            if device.startswith("mps"):
                torch.mps.empty_cache()

            print(
                f"=== [{arm.name}] Segment done in {dt_seg / 60:.1f} min | "
                f"step={steps_done:,} loss_200={last_loss:.4f} erank={last_erank:.2f} "
                f"halted={halted} ===",
                file=sys.stderr,
                flush=True,
            )
            if halted:
                traj["halted_at_step"] = steps_done
                _atomic_write_json(traj_path, _sanitise(traj))
                _atomic_write_json(doc_path, _sanitise(traj))
                raise SystemExit(f"{arm.name} halted at step {steps_done}")
            rec: dict[str, Any] = {
                "step": steps_done,
                "epoch": round(ep_num, 2),
                "mean_loss_last_200": last_loss,
                "mean_pred_loss_last_200": last_pred,
                "effective_rank": last_erank,
                "segment_seconds": round(dt_seg, 1),
            }
            if last_sigreg is not None:
                rec["mean_sigreg_loss_last_200"] = last_sigreg
            traj["losses_summary"].append(rec)
            _atomic_write_json(traj_path, _sanitise(traj))
        else:
            if not enc_ckpt.is_file():
                obj, _, _ = _build_arm_objective(
                    arm,
                    total_steps=total_steps,
                    ckpt_every=ckpt_every,
                    img_size=cache.index.height,
                    model_kwargs=cfg.model.model_kwargs(),
                )
                opt = obj.make_optimiser()
                checkpointer.restore(objective=obj, optimiser=opt, map_location="cpu")
                save_encoder(
                    obj.encoder,
                    enc_ckpt,
                    extra={"arm": arm.name, "step": done_so_far, "config_hash": ch},
                )
                del obj, opt
                gc.collect()

        if target_step not in probed_steps:
            probe_rec = _probe_checkpoint_subprocess(enc_ckpt, probe_out, with_attentive=is_final)
            traj["segments"].append(
                {
                    "step": target_step,
                    "epoch": round(ep_num, 2),
                    "probe": probe_rec,
                }
            )
            probed_steps.add(target_step)
            _atomic_write_json(traj_path, _sanitise(traj))
            _atomic_write_json(doc_path, _sanitise(traj))


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5 matched 4-family SSL suite (+ D4 + hygiene).")
    ap.add_argument("--arm", choices=sorted(ARMS), required=True, help="Named Phase 5 arm")
    ap.add_argument("--plan", action="store_true", help="Print plan JSON and exit")
    ap.add_argument(
        "--smoke-steps",
        type=int,
        default=None,
        help="Run N quick diagnostic steps on MPS without writing checkpoints",
    )
    args = ap.parse_args()
    run_arm(ARMS[args.arm], plan=args.plan, smoke_steps=args.smoke_steps)


if __name__ == "__main__":
    main()
