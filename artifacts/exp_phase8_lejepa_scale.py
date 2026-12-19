"""Phase 8 — Scaled-up True LeJEPA (12-epoch horizon, 3x c4_lejepa_d4) on pretrain_v2.

Reuses the exact pretrain_v2 hygiene, 871-outlier trim, MPS bf16 autocast, and isolated
subprocess probing from ``exp_phase5_ssl.py``, extending the completed cosine schedule
from 4.0 epochs (101,200 steps) to 12.0 epochs (303,600 steps) with probes every 1.0 epoch
to test whether label-free True LeJEPA surpasses the Supervised ViT-S/16 ceiling (0.8807).

Usage:
    .venv/bin/python artifacts/exp_phase8_lejepa_scale.py --plan
    .venv/bin/python artifacts/exp_phase8_lejepa_scale.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "artifacts") not in sys.path:
    sys.path.insert(0, str(REPO / "artifacts"))

import exp_phase5_ssl as P5  # noqa: E402

SCALE_ARM = P5.Phase5Arm(
    name="d1_lejepa_12ep",
    family="lejepa",
    epochs=12.0,
    seed=0,
    grad_clip=P5.GRAD_CLIP,
    probe_every_ep=1.0,
    batch_d4=False,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8: 12-epoch True LeJEPA scale-up")
    parser.add_argument("--plan", action="store_true", help="Print plan and exit without training")
    parser.add_argument("--smoke-steps", type=int, default=None, help="Optional N-step smoke check")
    args = parser.parse_args()
    P5.ARMS[SCALE_ARM.name] = SCALE_ARM
    P5.run_arm(SCALE_ARM, plan=args.plan, smoke_steps=args.smoke_steps)


if __name__ == "__main__":
    main()
