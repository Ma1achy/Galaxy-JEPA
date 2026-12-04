"""Phase 4 / PR #7 (& PR #8): Clean from-scratch corrected ViT-S/16 I-JEPA pretraining runner.

Trains corrected independent-block I-JEPA (PR #4 objective + unbiased square context + uniform
batch context subsampling + equal-block MSE) on ``pretrain_v2`` with our Phase-3 hygiene fixes:
  * Completed cosine LR + EMA schedule matching the actual run horizon (no stopping at 65.5% LR)
  * Gradient norm clipping (``grad_clip = 1.0``)
  * Deterministic exclusion of the top-0.1% bad-imaging-run extreme-energy outlier stamps
  * Strictly opt-in deterministic per-step $D_4$ augmentation (OFF in PR #7 B1/B2; ON in PR #8 C1)
  * Segmented 0.5-epoch checkpoints probed in an isolated subprocess with BOTH ``mean_b11`` (for
    historical comparison against A1) AND ``gmask15_b11`` (PR #6's fast zero-param galaxy readout),
    plus ``attentive_b11`` at the final epoch.

Zero historical artefacts are modified. Checkpoints live in ``runs/exp_v1/<arm>/`` (gitignored)
and compact trajectory JSONs land in ``docs/exp_v1/<arm>_trajectory.json``.

Usage:
    .venv/bin/python artifacts/exp_ijepa_redo.py --arm b1_beta0 --plan
    .venv/bin/python artifacts/exp_ijepa_redo.py --arm b1_beta0
    .venv/bin/python artifacts/exp_ijepa_redo.py --arm b2_beta05
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

# Pin pretrain_v2 / probe_v2 canonical environment BEFORE importing f0_preconditions or almagest
os.environ.setdefault("GJ_CONFIG", "configs/pretrain_v2.yaml")
os.environ.setdefault("F0_CACHE_BASE", "/Volumes/X10 Pro/galaxy-jepa/runs/m_v2/cache")
os.environ.setdefault("F0_NORM_PREFIX", "246d8de6ba9a")
V2_NORM_PREFIX = "246d8de6ba9a"

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "artifacts") not in sys.path:
    sys.path.insert(0, str(REPO / "artifacts"))

from galaxy_jepa.callbacks.checkpoint import TrainCheckpointer  # noqa: E402
from galaxy_jepa.core.config import config_hash  # noqa: E402
from galaxy_jepa.data.augment import d4_batch_transform, extreme_energy_outlier_ids  # noqa: E402
from galaxy_jepa.data.dataset import ResumableShuffle, StampDataset  # noqa: E402
from galaxy_jepa.harness import build_objective, seed_init  # noqa: E402
from galaxy_jepa.masking.blocks import MaskConfig  # noqa: E402
from galaxy_jepa.models.vit import load_frozen_encoder, save_encoder  # noqa: E402
from galaxy_jepa.objectives.jepa import JepaConfig, learning_rate  # noqa: E402
from galaxy_jepa.objectives.loop import train_objective  # noqa: E402

EXP_RUN_ROOT = REPO / "runs" / "exp_v1"
EXP_DOC_ROOT = REPO / "docs" / "exp_v1"
OUTLIER_CACHE = EXP_RUN_ROOT / "outlier_ids_pretrain_v2.json"

MONITOR_BATCH = 64
BATCH_SIZE = 32
LR_PEAK = 1.25e-4
LR_FINAL = 1.25e-7
WARMUP_STEPS = 1250
WEIGHT_DECAY = 0.04
EMA_START = 0.996
EMA_END = 1.0
GRAD_CLIP = 1.0
TRIM_FRAC = 0.001


@dataclasses.dataclass(frozen=True)
class ArmSpec:
    name: str
    beta: float
    epochs: float
    augment_d4: bool
    seed: int = 0
    grad_clip: float = GRAD_CLIP
    probe_every_ep: float = 0.5
    sigreg_lambda: float = 0.0


ARMS: dict[str, ArmSpec] = {
    "b1_beta0": ArmSpec("b1_beta0", beta=0.0, epochs=4.0, augment_d4=False, seed=0),
    "b2_beta05": ArmSpec("b2_beta05", beta=0.5, epochs=4.0, augment_d4=False, seed=0),
    "b3_sigreg": ArmSpec(
        "b3_sigreg", beta=0.0, epochs=4.0, augment_d4=False, seed=0, sigreg_lambda=0.05
    ),
    "b1_beta0_8ep": ArmSpec("b1_beta0_8ep", beta=0.0, epochs=8.0, augment_d4=False, seed=0),
    "b2_beta05_8ep": ArmSpec("b2_beta05_8ep", beta=0.5, epochs=8.0, augment_d4=False, seed=0),
    "c1_beta0_d4": ArmSpec("c1_beta0_d4", beta=0.0, epochs=4.0, augment_d4=True, seed=0),
    "c1_beta05_d4": ArmSpec("c1_beta05_d4", beta=0.5, epochs=4.0, augment_d4=True, seed=0),
}


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _sanitise(obj: object) -> object:
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitise(v) for v in obj]
    return obj


def _merge_traces(into: list[float], new: list[float]) -> list[float]:
    if len(new) > len(into):
        into = into + [math.nan] * (len(new) - len(into))
    for i, v in enumerate(new):
        if not math.isnan(v):
            into[i] = v
    return into


def _get_or_compute_outliers(cache: Any) -> list[int]:
    """Load or compute the deterministic top-0.1% extreme-energy outlier IDs on the baked cache."""
    if OUTLIER_CACHE.is_file():
        rec = json.loads(OUTLIER_CACHE.read_text())
        if (
            rec.get("normalisation_hash") == cache.index.normalisation_hash
            and rec.get("trim_frac") == TRIM_FRAC
        ):
            return [int(i) for i in rec["outlier_ids"]]
    t0 = time.perf_counter()
    print(
        f"Scanning {len(cache):,} cached stamps for top-{100 * TRIM_FRAC:.2f}% energy outliers...",
        file=sys.stderr,
        flush=True,
    )
    outliers, thresh = extreme_energy_outlier_ids(
        cache, trim_frac=TRIM_FRAC, chunk=512, progress_every=100_000
    )
    dt = time.perf_counter() - t0
    _atomic_write_json(
        OUTLIER_CACHE,
        {
            "normalisation_hash": cache.index.normalisation_hash,
            "trim_frac": TRIM_FRAC,
            "n_cache": len(cache),
            "n_outliers": len(outliers),
            "energy_threshold": thresh,
            "seconds": round(dt, 1),
            "outlier_ids": outliers,
        },
    )
    print(
        f"Cached {len(outliers):,} outlier IDs (threshold={thresh:.1f}) in {dt:.0f}s",
        file=sys.stderr,
        flush=True,
    )
    return outliers


def _probe_checkpoint_subprocess(
    ckpt_path: Path, out_json: Path, *, with_attentive: bool = False
) -> dict[str, Any]:
    """Run checkpoint evaluation in a clean subprocess so MPS memory never fragments training."""
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--probe-ckpt",
        str(ckpt_path),
        "--probe-out",
        str(out_json),
    ]
    if with_attentive:
        cmd.append("--with-attentive")
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text())


def run_probe_ckpt(ckpt_path: Path, out_json: Path, *, with_attentive: bool = False) -> None:
    """Evaluate a frozen encoder on PR #6's 14-target panel (`mean_b11` & `gmask15_b11`)."""
    import exp_pooling_baselines as epb

    t0 = time.perf_counter()
    # Load canonical panel BEFORE importing axes_b / j4_spread_controls so almagest_spiral
    # sets LADDER_OUT=runs/almagest/a1 prior to r_nonlinear binding its bank paths.
    panel = epb.load_canonical_panel()
    import axes_b
    import j4_spread_controls as J

    d = panel["d"]
    st = d.setup
    ids = panel["ids"]
    n = len(ids)
    device = st.device

    mask15 = np.stack([epb.galaxy_token_mask(float(p), k=1.5) for p in panel["petro"]])
    ds = type(st.ds)(J.check(verbose=False)[1], st.rows, [int(i) for i in ids])
    assert np.array_equal(np.asarray(ds.object_ids, dtype=np.int64), ids)
    loader = DataLoader(ds, batch_size=64)

    model = load_frozen_encoder(ckpt_path, map_location="cpu").to(device).eval()
    mean_b11 = np.empty((n, 384), dtype=np.float32)
    gmask15_b11 = np.empty((n, 384), dtype=np.float32)
    tok_path = Path("/tmp/galaxy_jepa_phase4_probe_tokens_b11.npy")
    tok_mm = (
        np.lib.format.open_memmap(tok_path, mode="w+", dtype=np.float16, shape=(n, 256, 384))
        if with_attentive
        else None
    )

    try:
        i0 = 0
        with torch.inference_mode():
            for batch in loader:
                x = batch["image"].float().to(device)
                b11 = model.encode_tokens(x)  # (B, 256, 384)
                k = len(x)
                m15 = torch.from_numpy(mask15[i0 : i0 + k]).to(device)
                mean_b11[i0 : i0 + k] = b11.mean(dim=1).float().cpu().numpy()
                gmask15_b11[i0 : i0 + k] = epb.pool_tokens_masked(b11, m15).float().cpu().numpy()
                if tok_mm is not None:
                    tok_mm[i0 : i0 + k] = b11.half().cpu().numpy()
                i0 += k
        if tok_mm is not None:
            tok_mm.flush()

        del model
        if device.startswith("mps"):
            torch.mps.empty_cache()

        nuis = panel["nuisance_N"]
        readout_res: dict[str, Any] = {}
        for ro_name, x_mat in (("mean_b11", mean_b11), ("gmask15_b11", gmask15_b11)):
            x64 = x_mat.astype(np.float64)
            ro_bin: dict[str, dict[str, float]] = {}
            for feat in epb.BINARY_TARGETS:
                bd = panel["binary"][feat]
                rows, y, is_tr = bd["rows"], bd["y"], bd["is_tr"]
                sc = epb.fit_logistic_probe(x64[rows[is_tr]], y[is_tr], x64[rows[~is_tr]], c=1.0)
                ro_bin[feat] = {"auc": float(roc_auc_score(y[~is_tr], sc))}
            ro_phys: dict[str, dict[str, float]] = {}
            for pname in epb.PHYSICAL_TARGETS:
                pd_ = panel["physical"][pname]
                tr_r, te_r, y = pd_["tr"], pd_["te"], pd_["y"]
                preds, alpha = epb.fit_ridge_probe(x64[tr_r], y[tr_r], x64[te_r])
                ro_phys[pname] = {
                    "spearman": epb.spearman_fast(preds, y[te_r]),
                    "partial_spearman": float(axes_b.partial(preds, y[te_r], nuis[te_r])),
                    "alpha": alpha,
                }
            readout_res[ro_name] = {
                "headline_featured_auc": ro_bin[epb.BINARY_TARGETS[0]]["auc"],
                "median_binary_auc": float(np.median([v["auc"] for v in ro_bin.values()])),
                "median_physical_spearman": float(
                    np.median([v["spearman"] for v in ro_phys.values()])
                ),
                "median_physical_partial": float(
                    np.median([v["partial_spearman"] for v in ro_phys.values()])
                ),
                "binary": ro_bin,
                "physical": ro_phys,
            }

        if tok_mm is not None:
            attn = epb._train_attentive_for_encoder(ckpt_path.stem, tok_mm, panel, device)
            readout_res["attentive_b11"] = {
                "headline_featured_auc": attn["binary"][epb.BINARY_TARGETS[0]]["auc"],
                "median_binary_auc": float(np.median([v["auc"] for v in attn["binary"].values()])),
                "median_physical_spearman": float(
                    np.median([v["spearman"] for v in attn["physical"].values()])
                ),
                "median_physical_partial": float(
                    np.median([v["partial_spearman"] for v in attn["physical"].values()])
                ),
                **attn,
            }
    finally:
        if tok_mm is not None:
            del tok_mm
            tok_path.unlink(missing_ok=True)
        if device.startswith("mps"):
            torch.mps.empty_cache()

    dt = time.perf_counter() - t0
    payload = {"checkpoint": str(ckpt_path), "seconds": round(dt, 1), "readouts": readout_res}
    _atomic_write_json(out_json, _sanitise(payload))
    m_auc = readout_res["mean_b11"]["median_binary_auc"]
    g_auc = readout_res["gmask15_b11"]["median_binary_auc"]
    g_t01 = readout_res["gmask15_b11"]["headline_featured_auc"]
    print(
        f"  [probe] {ckpt_path.name}: mean_b11 med={m_auc:.4f} | "
        f"gmask15_b11 med={g_auc:.4f} (t01={g_t01:.4f}) in {dt:.0f}s",
        file=sys.stderr,
        flush=True,
    )


def run_arm(arm: ArmSpec, *, plan: bool = False) -> None:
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
    jcfg = JepaConfig(
        steps=total_steps,
        batch_size=BATCH_SIZE,
        lr=LR_PEAK,
        lr_final=LR_FINAL,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_STEPS,
        ema_start=EMA_START,
        ema_end=EMA_END,
        pred_dim=192,
        pred_depth=6,
        pred_heads=6,
        mask=MaskConfig(beta=arm.beta),
        petro_k=2.5,
        global_box_frac=0.40,
        sigreg_lambda=arm.sigreg_lambda,
        monitor_every=100,
        checkpoint_every=ckpt_every,
        seed=arm.seed,
    )

    plan_rec = {
        "arm": dataclasses.asdict(arm),
        "n_train_raw": len(train_ids),
        "n_train_excluded_outliers": n_excluded,
        "n_train_clean": len(ds_train),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "est_hours_mps": round(total_steps / 1.515 / 3600.0, 2),
        "probe_points": [
            {
                "step": s,
                "epoch": round(s / steps_per_epoch, 2),
                "lr_at_step": round(learning_rate(s - 1, jcfg), 9),
            }
            for s in probe_points
        ],
        "out_dir": str(out_dir),
        "doc_path": str(doc_path),
    }
    print(json.dumps(plan_rec, indent=2), file=sys.stderr, flush=True)
    if plan:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    device = cfg.runtime.resolved_device()
    ac_dtype = torch.bfloat16 if (device.startswith("mps") or device.startswith("cuda")) else None
    recipe_dict = {
        "arm": dataclasses.asdict(arm),
        "model": cfg.model.model_kwargs(),
        "autocast": "bf16" if ac_dtype == torch.bfloat16 else None,
        "total_steps": total_steps,
        "batch_size": BATCH_SIZE,
        "lr": LR_PEAK,
        "lr_final": LR_FINAL,
        "warmup_steps": WARMUP_STEPS,
        "weight_decay": WEIGHT_DECAY,
        "ema_start": EMA_START,
        "ema_end": EMA_END,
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
        schedule={
            "steps": total_steps,
            "lr": LR_PEAK,
            "lr_final": LR_FINAL,
            "warmup_steps": WARMUP_STEPS,
            "ema_start": EMA_START,
            "ema_end": EMA_END,
        },
    )

    # Fixed held-out monitor batch for CollapseMonitor
    mon_ds = StampDataset(cache, {}, monitor_ids[:MONITOR_BATCH], scalars=cache.scalars)
    monitor_batch = next(iter(DataLoader(mon_ds, batch_size=len(mon_ds), shuffle=False)))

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
    b_xform = d4_batch_transform if arm.augment_d4 else None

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
            jepa = build_objective(
                jcfg, seed_init(arm.seed, cache.index.height, cfg.model.model_kwargs())
            )
            res = train_objective(
                jepa,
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
                    jepa.encoder,
                    out_dir / "encoder.pt",
                    extra={"arm": arm.name, "step": res.steps_completed, "config_hash": ch},
                )

            # Release training tensors before subprocess probe
            halted = res.halted
            steps_done = res.steps_completed
            last_loss = float(np.nanmean(res.losses[-200:])) if res.losses else float("nan")
            last_pred_loss = (
                float(np.nanmean(res.prediction_losses[-200:]))
                if res.prediction_losses
                else float("nan")
            )
            last_sigreg_loss = (
                float(np.nanmean(res.sigreg_losses[-200:]))
                if arm.sigreg_lambda > 0.0 and res.sigreg_losses
                else None
            )
            last_erank = (
                float(res.collapse_trace["effective_rank"][-1])
                if res.collapse_trace.get("effective_rank")
                else float("nan")
            )
            del jepa, loader, sampler, res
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
            seg_loss_rec: dict[str, Any] = {
                "step": steps_done,
                "epoch": round(ep_num, 2),
                "mean_loss_last_200": last_loss,
                "mean_pred_loss_last_200": last_pred_loss,
                "effective_rank": last_erank,
                "segment_seconds": round(dt_seg, 1),
            }
            if last_sigreg_loss is not None:
                seg_loss_rec["mean_sigreg_loss_last_200"] = last_sigreg_loss
            traj["losses_summary"].append(seg_loss_rec)
            _atomic_write_json(traj_path, _sanitise(traj))
        else:
            # Ensure frozen encoder exists for this checkpoint if resuming before probe
            if not enc_ckpt.is_file():
                jepa = build_objective(
                    jcfg, seed_init(arm.seed, cache.index.height, cfg.model.model_kwargs())
                )
                opt = jepa.make_optimiser()
                checkpointer.restore(objective=jepa, optimiser=opt, map_location="cpu")
                save_encoder(
                    jepa.encoder,
                    enc_ckpt,
                    extra={"arm": arm.name, "step": done_so_far, "config_hash": ch},
                )
                del jepa, opt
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
    ap = argparse.ArgumentParser(
        description="Clean corrected I-JEPA pretraining & trajectory runner."
    )
    ap.add_argument("--arm", choices=sorted(ARMS), help="Named experimental arm preset")
    ap.add_argument("--plan", action="store_true", help="Print plan and exit without training")
    ap.add_argument("--probe-ckpt", type=Path, default=None, help="Internal subprocess probe mode")
    ap.add_argument("--probe-out", type=Path, default=None, help="Output JSON for --probe-ckpt")
    ap.add_argument("--with-attentive", action="store_true", help="Also train attentive_b11 probe")
    args = ap.parse_args()

    if args.probe_ckpt is not None:
        if args.probe_out is None:
            raise SystemExit("--probe-out is required with --probe-ckpt")
        run_probe_ckpt(args.probe_ckpt, args.probe_out, with_attentive=args.with_attentive)
        return
    if args.arm is None:
        raise SystemExit("specify --arm <name> (or --probe-ckpt)")
    run_arm(ARMS[args.arm], plan=args.plan)


if __name__ == "__main__":
    main()
