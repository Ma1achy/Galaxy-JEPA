"""Phase 6 / PR #9: Full Ladder v2 (E0–E26) manifest for clean exp_v1 encoders → docs/exp_v1/phase6_ladder_manifest.yaml.

    .venv/bin/python artifacts/exp_phase6_ladder_manifest.py
    .venv/bin/python artifacts/ladder_v2_run.py --manifest docs/exp_v1/phase6_ladder_manifest.yaml --plan
    .venv/bin/python artifacts/_detach.py runs/exp_v1/phase6_ladder/logs/runner.log \
        --name phase6_ladder --stage '=== \\d+/\\d+ (\\S+)' -- \
        .venv/bin/python artifacts/ladder_v2_run.py --manifest docs/exp_v1/phase6_ladder_manifest.yaml

Runs strictly into ``runs/exp_v1/phase6_ladder/<enc>/`` (leaving ``runs/ladder_v2/``, ``runs/m_v2*``,
and ``artifacts/out/`` completely untouched) and reuses the pinned architecture-only shared banks
built by Ladder v2:
  * E4 K=30 untrained bank: ``runs/ladder_v2/shared/p1_untrained_bank.json``
  * E7 untrained seeds 1–2 bank: ``runs/ladder_v2/a1/r_untrained_seeds.npz``
  * E24 untrained DD SAEs: ``runs/ladder_v2/a1/dd/sae/untrained_*``

Scope:
  * ``c4_lejepa_d4`` (True LeJEPA, 0.8765 AUC breakout winner): FULL E1–E26 ladder + DD SAEs & circuits + Almagest plate.
  * ``b1_beta0``, ``c1_ijepa_d4``, ``c2_moco_d4``, ``c3_mae_d4``: matched existence + entanglement + geometry + label-efficiency
    + DD SAE core (E3, E5, E6, E7 r0, E12, E14, E15, E20, E24) for unconfounded 4-family comparison.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ladder_v2_manifest as M  # noqa: E402

ROOT = "runs/exp_v1/phase6_ladder"
OUT_DEFAULT = M.REPO / "docs/exp_v1/phase6_ladder_manifest.yaml"

EXP_V1_ENCODERS: dict[str, str] = {
    "c4_lejepa_d4": "runs/exp_v1/c4_lejepa_d4/encoder.pt",
    "b1_beta0": "runs/exp_v1/b1_beta0/encoder.pt",
    "c1_ijepa_d4": "runs/exp_v1/c1_ijepa_d4/encoder.pt",
    "c2_moco_d4": "runs/exp_v1/c2_moco_d4/encoder.pt",
    "c3_mae_d4": "runs/exp_v1/c3_mae_d4/encoder.pt",
}

SHARED_PINS = {
    "E4_full": "runs/exp_v1/phase6_ladder/shared/p1_untrained_bank_full.json",
    "E4_cond": "runs/exp_v1/phase6_ladder/shared/p1_untrained_bank_conditional.json",
    "E7": "runs/ladder_v2/a1/r_untrained_seeds.npz",
}


class Phase6Builder(M.Builder):
    def _pin_shared(self, start_idx: int) -> None:
        pins = {p: self._pin(p) for p in SHARED_PINS.values()}
        for e in self.entries[start_idx:]:
            e["pins"].update(pins)

    def _dd_with_shared_untrained(self, enc: str, base: list[str]) -> None:
        a, E = self.add, enc.upper()
        dd = f"{self.out(enc)}/dd"
        env = {
            "DD_TAG": E,
            "DD_ENCODER": M.ENCODERS[enc],
            "DD_OUT": dd,
            "DD_BANK": f"{self.out(enc)}/o1_embeddings.npz",
            "DD_LOCAL": "runs/dd_local_v2",
        }
        prev = list(base)
        # Reuse Ladder v2's architecture-only untrained SAEs & tokens from A1 (identical ViT-S/16 + probe_v2)
        src_dd = "runs/ladder_v2/a1/dd"
        if (M.REPO / src_dd / "sae").exists():
            prev.append(
                a(
                    f"E24.dd_untrained_link.{enc}",
                    exp="E24",
                    enc=enc,
                    inputs=list(base),
                    link={
                        "glob": [
                            f"{src_dd}/sae_tokens/untrained_*",
                            f"{src_dd}/sae/untrained_*.pt",
                            f"{src_dd}/sae/untrained_*.log.json",
                        ],
                        "dst_dir": {"sae_tokens/": "dd/sae_tokens", "sae/": "dd/sae"},
                    },
                )
            )
            encs_train = [E]
        else:
            encs_train = [E, "untrained"]

        def step(name: str, args: list[str], script: str, heavy: str = "cpu", est: float = 0.2, expect=()) -> None:
            prev.append(
                a(
                    f"E24.dd_{name}.{enc}",
                    exp="E24",
                    enc=enc,
                    script=script,
                    args=args,
                    env=env,
                    inputs=[*base, prev[-1]] if len(prev) > len(base) else list(base),
                    heavy=heavy,
                    est_h=est,
                    expect=[f"dd/{x}" for x in expect],
                )
            )

        step("sae_plants", ["plants"], "dd_sae_score.py", est=0.2)
        step("extract", ["extract"], "dd_sae.py", heavy="mps", est=0.2)
        for e_tag in encs_train:
            for la in (11, 6):
                for mu in (8, 16):
                    tag = "untrained" if e_tag == "untrained" else "trained"
                    step(
                        f"train_{tag}_{la}_{mu}",
                        ["train", e_tag, str(la), str(mu)],
                        "dd_sae.py",
                        heavy="mps",
                        est=0.45,
                        expect=[f"sae/{e_tag}_b{la}_x{mu}.pt"],
                    )
        for e_tag in (E, "untrained"):
            for la in (11, 6):
                for mu in (8, 16):
                    tag = "untrained" if e_tag == "untrained" else "trained"
                    step(
                        f"eval_{tag}_{la}_{mu}",
                        ["evaluate", e_tag, str(la), str(mu)],
                        "dd_sae.py",
                        heavy="mps",
                        est=0.12,
                    )
        step("score", ["score"], "dd_sae_score.py", est=0.3, expect=["sae/score.json"])
        for s in ("flags", "stats", "pools", "plants", "run"):
            step(f"4b_{s}", [s], "dd_part4b.py", est=0.15)
        step("v3_maps", ["v3"], "dd_part1.py", heavy="mps", est=1.5)
        for s in ("direct", "plants", "v3"):
            step(f"v3b_{s}", [s], "dd_part1b.py", est=0.2)

    def add_full_encoder(self, enc: str) -> None:
        start = len(self.entries)
        a = self.add
        r = ["--checkpoint", M.ENCODERS[enc]]
        ext = a(f"setup.ext.{enc}", exp="setup", enc=enc, link={"src": "artifacts/out/ext", "dst": "ext"})
        e1 = a(
            f"E1.c2_bank.{enc}",
            exp="E1",
            enc=enc,
            script="ladder_v2_c2.py",
            args=[enc],
            heavy="mps",
            est_h=0.5,
            expect=[f"c2_{enc}_embeddings.npz"],
        )
        a(
            f"E2.answers.{enc}",
            exp="E2",
            enc=enc,
            script="ladder_v2_e2.py",
            args=[enc],
            inputs=[e1],
            est_h=0.6,
            expect=["e2_answers.json"],
        )
        e3 = a(
            f"E3.o1_matched.{enc}",
            exp="E3",
            enc=enc,
            script="o1_matched.py",
            args=[*r, "--tag", "o1"],
            heavy="mps",
            est_h=0.6,
            expect=["o1_embeddings.npz", "o1_matched.json"],
        )
        e7b = a(
            f"E7.r_bank_link.{enc}",
            exp="E7",
            enc=enc,
            inputs=[e3],
            link={"src": SHARED_PINS["E7"], "dst": "r_untrained_seeds.npz"},
        )
        base = [e3, e7b]
        p2 = a(
            f"E5.p2_ladder.{enc}",
            exp="E5",
            enc=enc,
            script="p2_ladder.py",
            args=r,
            inputs=base,
            heavy="mps",
            est_h=3.0,
            expect=["p2_ladder.json"],
        )
        r0 = a(
            f"E7.r0.{enc}",
            exp="E7",
            enc=enc,
            script="r_nonlinear.py",
            args=[*r, "--stages", "r0"],
            inputs=[*base, p2],
            est_h=0.5,
            expect=["r_r0.json"],
        )
        s2 = a(
            f"E5.s2_verify.{enc}",
            exp="E5",
            enc=enc,
            script="s2_verify.py",
            inputs=[*base, p2, r0],
            heavy="mps",
            est_h=3.0,
            expect=["s2_ladder.json", "s2_noise.npz"],
        )
        t1 = a(
            f"E5.t1_ladder.{enc}",
            exp="E5",
            enc=enc,
            script="t1_ladder.py",
            inputs=[*base, p2, s2],
            est_h=4.0,
            expect=["t1_ladder.json"],
        )
        r3 = a(
            f"E7.r3.{enc}",
            exp="E7",
            enc=enc,
            script="r_nonlinear.py",
            args=[*r, "--stages", "r3"],
            inputs=[*base, r0],
            est_h=0.8,
            expect=["r_r3.json", "r3_orientation.npz"],
        )
        r2 = a(
            f"E7.r2.{enc}",
            exp="E7",
            enc=enc,
            script="r_nonlinear.py",
            args=[*r, "--stages", "r2"],
            inputs=[*base, r0, r3],
            est_h=1.5,
            expect=["r_r2.json"],
        )
        a(
            f"E7.r1.{enc}",
            exp="E7",
            enc=enc,
            script="r_nonlinear.py",
            args=[*r, "--stages", "r1"],
            inputs=[*base, r0],
            est_h=3.0,
            expect=["r_r1.json"],
        )
        a(
            f"E7.r2_reach_split.{enc}",
            exp="E7",
            enc=enc,
            script="r2_reach_split.py",
            inputs=[*base, r2],
            est_h=0.3,
            expect=["r2_reach_split.json"],
        )
        s1 = a(
            f"E8.s1_spiral_inclination.{enc}",
            exp="E8",
            enc=enc,
            script="s1_spiral_inclination.py",
            inputs=[*base, r2],
            est_h=0.3,
            expect=["s1_spiral_inclination.json"],
        )
        a(
            f"E10.u1_bar_winding.{enc}",
            exp="E10",
            enc=enc,
            script="u1_bar_winding.py",
            inputs=[*base, t1],
            est_h=0.1,
            expect=["u1_bar_winding.json"],
        )
        u2c = a(
            f"E11.u2_counts.{enc}",
            exp="E11",
            enc=enc,
            script="u2_uncertainty.py",
            args=["--counts"],
            inputs=[*base, t1],
            est_h=0.1,
            expect=["u2_counts.json"],
        )
        u2 = a(
            f"E11.u2_uncertainty.{enc}",
            exp="E11",
            enc=enc,
            script="u2_uncertainty.py",
            inputs=[*base, t1, r2, s1, u2c],
            est_h=2.0,
            expect=["u2_uncertainty.json"],
        )
        u3 = a(
            f"E12.u3_graded.{enc}",
            exp="E12",
            enc=enc,
            script="u3_graded.py",
            inputs=[*base, t1],
            est_h=0.5,
            expect=["u3_graded.json"],
        )
        v2 = a(
            f"E14.v2_independent.{enc}",
            exp="E14",
            enc=enc,
            script="v2_independent.py",
            inputs=[*base, ext, t1, u2],
            est_h=0.5,
            expect=["v2_independent.json"],
        )
        v3 = a(
            f"E15.v3_own_directions.{enc}",
            exp="E15",
            enc=enc,
            script="v3_own_directions.py",
            inputs=[*base, t1, r3],
            est_h=1.0,
            expect=["v3_own_directions.json"],
        )
        w2 = [
            a(
                f"E16.w2_{m}.{enc}",
                exp="E16",
                enc=enc,
                script="w2_name_pcs.py",
                args=[f"--{m}"],
                inputs=[*base, ext, v3],
                heavy="cpu",
                est_h=0.2,
                expect=[x],
            )
            for m, x in (
                ("measure", "w2_stamp_axes.npz"),
                ("planted", "w2_planted.json"),
                ("run", "w2_name_pcs.json"),
            )
        ]
        x1 = [
            a(
                f"E17.x1_{m}.{enc}",
                exp="E17",
                enc=enc,
                script="x1_handedness.py",
                args=[f"--{m}"],
                inputs=[*base, ext, *w2],
                heavy=h,
                est_h=t,
                expect=[x],
            )
            for m, h, t, x in (
                ("bank", "mps", 0.2, "x1_transform_bank.npz"),
                ("planted", "cpu", 0.1, "x1_planted.json"),
                ("run", "cpu", 0.2, "x1_handedness.json"),
            )
        ]
        y3 = [
            a(
                f"E18.y3_{m}.{enc}",
                exp="E18",
                enc=enc,
                script="y3_science.py",
                args=[f"--{m}"],
                inputs=[*base, ext, u3, v2, *x1],
                heavy=h,
                est_h=t,
                expect=[x],
            )
            for m, h, t, x in (
                ("bank", "mps", 0.2, "y3_extra_bank.npz"),
                ("planted3", "cpu", 0.2, "y3_planted.json"),
                ("y3", "cpu", 0.3, "y3_pitch.json"),
            )
        ]
        for m, x in (("planted", "z3_planted.json"), ("z3", "z3_bt.json")):
            a(
                f"E19.z3_{m}.{enc}",
                exp="E19",
                enc=enc,
                script="z3_bt.py",
                args=[f"--{m}"],
                inputs=[*base, ext, *y3],
                est_h=0.2,
                expect=[x],
            )
        for m, x in (("planted", "aa1_planted.json"), ("aa1", "aa1_label_efficiency.json")):
            a(
                f"E20.aa1_{m}.{enc}",
                exp="E20",
                enc=enc,
                script="aa1_label_efficiency.py",
                args=[f"--{m}"],
                inputs=base,
                est_h=0.3 if m == "planted" else 1.5,
                expect=[x],
            )
        aa3a = [
            a(
                f"E22.aa3a_{m}.{enc}",
                exp="E22",
                enc=enc,
                script="aa3a_pose.py",
                args=[f"--{m}"],
                inputs=[*base, *x1],
                heavy="mps",
                est_h=0.3,
                expect=[x],
            )
            for m, x in (("planted", "aa3a_planted.json"), ("aa3a", "aa3a_pose.json"))
        ]
        for m, h, t, x in (
            ("bank", "mps", 1.6, "aa3b_d4_progress.json"),
            ("planted", "cpu", 0.3, "aa3b_planted.json"),
            ("aa3b", "cpu", 0.5, "aa3b_pose_average.json"),
        ):
            a(
                f"E23.aa3b_{m}.{enc}",
                exp="E23",
                enc=enc,
                script="aa3b_pose_average.py",
                args=[f"--{m}"],
                inputs=[*base, v3, *x1, *y3, *aa3a],
                heavy=h,
                est_h=t,
                expect=[x],
                keep=["aa3b_d4_*"] if m == "bank" else (),
            )
        self._dd_with_shared_untrained(enc, [e3])
        for m, t, x in (
            ("subset", 0.3, "plate/plate_subset.npz"),
            ("export", 0.4, "plate/plate.bin"),
            ("sanity", 0.05, "plate/plate.bin"),
        ):
            a(
                f"E26.plate_{m}.{enc}",
                exp="E26",
                enc=enc,
                script="plate_export.py",
                args=[m],
                inputs=[e1],
                est_h=t,
                expect=[x],
            )
        self._pin_shared(start)

    def add_core_encoder(self, enc: str) -> None:
        """Existence + entanglement + Scheme 2 + label-efficiency + DD SAEs for cross-family comparison."""
        start = len(self.entries)
        a = self.add
        r = ["--checkpoint", M.ENCODERS[enc]]
        a(f"setup.ext.{enc}", exp="setup", enc=enc, link={"src": "artifacts/out/ext", "dst": "ext"})
        e3 = a(
            f"E3.o1_matched.{enc}",
            exp="E3",
            enc=enc,
            script="o1_matched.py",
            args=[*r, "--tag", "o1"],
            heavy="mps",
            est_h=0.6,
            expect=["o1_embeddings.npz", "o1_matched.json"],
        )
        e7b = a(
            f"E7.r_bank_link.{enc}",
            exp="E7",
            enc=enc,
            inputs=[e3],
            link={"src": SHARED_PINS["E7"], "dst": "r_untrained_seeds.npz"},
        )
        base = [e3, e7b]
        p2 = a(
            f"E5.p2_ladder.{enc}",
            exp="E5",
            enc=enc,
            script="p2_ladder.py",
            args=r,
            inputs=base,
            heavy="mps",
            est_h=3.0,
            expect=["p2_ladder.json"],
        )
        r0 = a(
            f"E7.r0.{enc}",
            exp="E7",
            enc=enc,
            script="r_nonlinear.py",
            args=[*r, "--stages", "r0"],
            inputs=[*base, p2],
            est_h=0.5,
            expect=["r_r0.json"],
        )
        s2 = a(
            f"E5.s2_verify.{enc}",
            exp="E5",
            enc=enc,
            script="s2_verify.py",
            inputs=[*base, p2, r0],
            heavy="mps",
            est_h=3.0,
            expect=["s2_ladder.json", "s2_noise.npz"],
        )
        t1 = a(
            f"E5.t1_ladder.{enc}",
            exp="E5",
            enc=enc,
            script="t1_ladder.py",
            inputs=[*base, p2, s2],
            est_h=4.0,
            expect=["t1_ladder.json"],
        )
        a(
            f"E12.u3_graded.{enc}",
            exp="E12",
            enc=enc,
            script="u3_graded.py",
            inputs=[*base, t1],
            est_h=0.5,
            expect=["u3_graded.json"],
        )
        for m, x in (("planted", "aa1_planted.json"), ("aa1", "aa1_label_efficiency.json")):
            a(
                f"E20.aa1_{m}.{enc}",
                exp="E20",
                enc=enc,
                script="aa1_label_efficiency.py",
                args=[f"--{m}"],
                inputs=base,
                est_h=0.3 if m == "planted" else 1.5,
                expect=[x],
            )
        self._dd_with_shared_untrained(enc, [e3])
        self._pin_shared(start)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--root", default=ROOT)
    ap.add_argument(
        "--full-encoders",
        default="c4_lejepa_d4",
        help="Comma-separated encoders receiving the full E1–E26 ladder",
    )
    ap.add_argument(
        "--core-encoders",
        default="b1_beta0,c1_ijepa_d4,c2_moco_d4,c3_mae_d4",
        help="Comma-separated encoders receiving the matched existence + DD SAE core",
    )
    args = ap.parse_args()

    M.ENCODERS.clear()
    M.ENCODERS.update(EXP_V1_ENCODERS)
    M.COMMON_ENV["LADDER_UNTRAINED_BANK"] = SHARED_PINS["E4_full"]
    M.COMMON_ENV["LADDER_CONDITIONAL_UNTRAINED_BANK"] = SHARED_PINS["E4_cond"]
    M.COMMON_ENV["LADDER_WORKERS"] = "4"

    b = Phase6Builder(args.root)
    full_encs = [x.strip() for x in args.full_encoders.split(",") if x.strip()]
    core_encs = [x.strip() for x in args.core_encoders.split(",") if x.strip()]
    for enc in full_encs:
        b.add_full_encoder(enc)
    for enc in core_encs:
        b.add_core_encoder(enc)

    ids = [e["id"] for e in b.entries]
    assert len(set(ids)) == len(ids), "duplicate entry ids"
    for e in b.entries:
        missing = [i for i in e["inputs"] if i not in ids[: ids.index(e["id"])]]
        if missing:
            raise SystemExit(f"phase6 manifest: {e['id']} reads {missing}, which do not run before it")

    doc = {
        "version": 1,
        "root": args.root,
        "common_env": M.COMMON_ENV,
        "scope": "Phase 6 (PR #9): full E1–E26 ladder on True LeJEPA (c4_lejepa_d4) + matched core & DD SAEs on B1/C1/C2/C3",
        "shared_pinned": SHARED_PINS,
        "excluded": M.EXCLUDED,
        "not_implemented": M.NOT_IMPLEMENTED,
        "entries": b.entries,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        "# Generated by artifacts/exp_phase6_ladder_manifest.py — do not edit by hand.\n"
        + yaml.safe_dump(doc, sort_keys=False, width=110, allow_unicode=True)
    )
    tot_h = sum(e["est_h"] for e in b.entries)
    print(f"phase6 manifest: {len(b.entries)} entries (~{tot_h:.1f} h est) → {out_p}", file=sys.stderr)


if __name__ == "__main__":
    main()
