"""The ladder — the gated cascade that assigns each feature its rung (design §2).

The per-feature R1/R2/R3/R4 classification is the core scientific output. The controls (3)
make each rung credible; this module is the structure that assigns them — a *gated cascade*
where each rung-up tests a *named* alternative hypothesis and is itself gated, and the rung is
a **deterministic function of the gate tree**, never a human read (the keystone of 3A).

Run-level phases (ordering forced by data dependencies):

0. Caller extracts the embeddings once and builds the control sources (``run.py``).
1. Per feature: linear probe + direction; assemble the 3C battery (``controls.py``).
2. Family-corrected existence verdict vs the chance-calibrated null max + the effect floor
   (``nulls.py``; the sky/noise control is a diagnostic and not in that max — D19).
3. Global entanglement geometry over the existence-passing directions (``entanglement.py``).
4. Existence-passing features → entanglement R1/R2 + nuisance gate (+ triggered matching).
5. Existence-failing features → MLP capacity ladder → R3 / R4 (``mlp.py``).

Per feature the rung is emitted with its ``GateResult`` tree (so ``render()`` is the stamped,
pre-registered audit trail) and a named ``mechanism``.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from galaxy_jepa.core.gates import GateResult
from galaxy_jepa.core.gates import all as gate_all
from galaxy_jepa.probing import controls as ctl
from galaxy_jepa.probing import entanglement as ent
from galaxy_jepa.probing import matching as match
from galaxy_jepa.probing import mlp as mlp_mod
from galaxy_jepa.probing import nulls as nulls_mod
from galaxy_jepa.probing.config import ProbingConfig
from galaxy_jepa.probing.extract import (
    EmbeddingMatrix,
    LabelProvider,
    feature_embeddings,
    feature_ids,
)
from galaxy_jepa.probing.floor import (
    EffectFloorRecord,
    FloorBypass,
    assert_reportable,
    effect_floor_gate,
    resolve_effect_floor,
)
from galaxy_jepa.probing.gates import EXISTENCE_METRIC_FLOOR, build_gates
from galaxy_jepa.probing.logistic import (
    ConceptDirection,
    Embeddings,
    probe_auc_ci_se,
    probe_direction,
)

__all__ = ["RungVerdict", "LadderResult", "run_ladder"]


@dataclasses.dataclass(frozen=True)
class RungVerdict:
    """One feature's place on the ladder, with the deterministic gate tree that produced it."""

    feature: str
    rung: str  # R1 | R2 | R3 | R4
    mechanism: str
    metrics: dict[str, float]
    gate_tree: GateResult
    nuisance_aucs: Mapping[str, float] = dataclasses.field(default_factory=dict)
    matched: match.MatchedVerdict | None = None
    sweep: list[mlp_mod.SweepRow] | None = None
    ceiling: int | None = None
    #: Power, per bucket. An R4 on 160 positives and an R4 on 9,019 are different findings, and
    #: nothing downstream could tell them apart without these. ``underpowered`` means the rung
    #: reads "cannot resolve at this N", NEVER "absent".
    n_train: int = 0
    positives_train: int = 0
    n_test: int = 0
    positives_test: int = 0
    real_se: float = 0.0
    resolvable_margin: float = 0.0
    underpowered: bool = False


@dataclasses.dataclass
class LadderResult:
    """The full ladder output: per-feature verdicts + the global entanglement geometry."""

    verdicts: dict[str, RungVerdict]
    existence: dict[str, nulls_mod.ExistenceVerdict]
    entanglement: ent.EntanglementGeometry | None
    feature_controls: dict[str, ctl.FeatureControls]
    directions: dict[str, ConceptDirection]
    #: The 2A pair adjudications behind every entangled flag, kept so a reader can see WHY a
    #: feature was marked — which of the four measures agreed, and which did not.
    pair_verdicts: list[ent.PairVerdict] = dataclasses.field(default_factory=list)
    #: The floor ``clean`` was judged at. A bypass (or no floor at all) makes every verdict here
    #: unreportable — :meth:`assert_reportable` is what a reader calls before quoting one.
    floor: EffectFloorRecord | FloorBypass | None = None

    @property
    def floor_bypassed(self) -> bool:
        return not isinstance(self.floor, EffectFloorRecord)

    def assert_reportable(self, what: str) -> None:
        assert_reportable(self.floor, what)


def untrained_split_key(
    train_ids: Sequence[int], test_ids: Sequence[int], *, population: str = "full"
) -> str:
    """The split and population an untrained bank was built against — hashes full sorted
    train and test ID membership plus ``population`` so different splits or populations cannot
    silently share a bar."""
    payload = {
        "population": population,
        "train": sorted(int(i) for i in train_ids),
        "test": sorted(int(i) for i in test_ids),
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()[:16]


def _load_untrained_bank(
    config: ProbingConfig,
    features: Sequence[str],
    split_key: str | None = None,
    *,
    population: str = "full",
) -> dict[str, np.ndarray] | None:
    """The K-seed untrained bar for D23's existence test, or ``None`` under the empirical method.

    Raises rather than falling back. A missing bank under ``existence_method='untrained_z'`` is a
    configuration error, and silently reverting to the point-mass estimator would produce a
    plausible-looking catalogue computed by a test the config said not to use.

    With ``split_key`` (:func:`untrained_split_key` of the ladder's own split and population) the
    bank must have been built on that exact split and population.
    """
    if config.existence_method != nulls_mod.EXISTENCE_UNTRAINED_Z:
        return None
    cond_bank = config.conditional_untrained_bank_path or os.environ.get(
        "LADDER_CONDITIONAL_UNTRAINED_BANK"
    )
    bank_path_str = (
        cond_bank
        if population == "conditional" and cond_bank
        else config.untrained_bank_path
    )
    if not bank_path_str:
        raise ValueError(
            "existence_method='untrained_z' needs ProbingConfig.untrained_bank_path "
            "(and conditional_untrained_bank_path for conditional-population ladders). "
            "Build it with `uv run python artifacts/p1_untrained_bank.py`."
        )
    path = Path(bank_path_str)
    if not path.exists():
        raise FileNotFoundError(f"untrained bank not found at {path}")
    rec = json.loads(path.read_text())
    bank_pop = rec.get("population", "full")
    if bank_pop != population:
        raise ValueError(
            f"untrained bank at {path} was built for population={bank_pop!r}, but this ladder "
            f"is running population={population!r}; refusing to test against the wrong population."
        )
    if split_key is not None and rec.get("split_key") != split_key:
        raise ValueError(
            f"untrained bank at {path} was built on split {rec.get('split_key')!r}; this "
            f"ladder's split is {split_key!r}. Its bar describes other galaxies — build the bank "
            "on this split."
        )
    seeds = rec.get("seeds", {})
    if not seeds:
        raise ValueError(f"untrained bank at {path} is empty")
    bank: dict[str, np.ndarray] = {}
    for feature in features:
        vals = [s[feature] for s in seeds.values() if feature in s]
        if len(vals) != len(seeds):
            raise ValueError(
                f"untrained bank at {path} covers {len(vals)} of {len(seeds)} seeds for "
                f"{feature!r} — an uneven bank would give features different-sized denominators"
            )
        bank[feature] = np.asarray(vals, dtype=np.float64)
    return bank


def _linear_probe(
    feature: str,
    controls: ctl.ControlEmbeddings,
    labels: LabelProvider,
    train_ids: Sequence[int],
    test_ids: Sequence[int],
    *,
    c: float,
    seed: int = 0,
    n_boot: int = 2000,
) -> tuple[float, float, ConceptDirection | None, Embeddings, Embeddings]:
    """Stage-1 canonical linear probe: ROC-AUC, its bootstrap SE, and the concept direction.

    The SE arrived with D23: the ``untrained_z`` existence test needs the real AUC's sampling
    uncertainty on one side of the comparison, and the power rule needs it again to say what
    margin a bucket could have resolved. ``direction`` is ``None`` on a single-class split.
    """
    train = feature_embeddings(controls.real, labels, feature, train_ids)
    test = feature_embeddings(controls.real, labels, feature, test_ids)
    try:
        auc, _lo, _hi, se = probe_auc_ci_se(train, test, c=c, seed=seed, n_boot=n_boot)
        direction = probe_direction(train, name=feature, c=c)
    except ValueError:  # a single-class train split — not linearly fittable
        return 0.5, 0.0, None, train, test
    return auc, se, direction, train, test


def _entangled_map(
    geometry: ent.EntanglementGeometry | None,
    directions: Mapping[str, ConceptDirection],
    controls: ctl.ControlEmbeddings,
    labels: LabelProvider,
    train_ids: Sequence[int],
    test_ids: Sequence[int],
    *,
    real_aucs: Mapping[str, float],
    bars: Mapping[str, float],
    established: Mapping[str, bool],
    config: ProbingConfig,
) -> tuple[dict[str, bool], list[ent.PairVerdict]]:
    """Per-feature entangled (R2) flag + the pair adjudications that produced it (2A).

    **The MP null is now a gate input.** The spec requires the R1/R2 verdict to clear the
    eigen-quantification *and*, for flagged pairs, the conditional test to attribute the
    entanglement representationally. `mp.significant` was computed and then never consulted, so
    the flag turned on the matched cross-check alone — half the evidence the design specifies.
    The decision now goes through `ent.adjudicate_pair`, the one pre-registered mapping from
    (eigen, cosine, CAV, conditional) to a verdict.

    **The conditional leg judges retention, not the effect floor (D25).** It asked whether A's
    matched AUC still reached 0.7267, so every pair whose A sat below the floor unmatched was called
    world-correlation by arithmetic — nine of Brief P's eighteen. It now applies D24's rule to A
    matched on B's vote fraction: SURVIVES → survived; COLLAPSES → vanished; PARTIAL and
    UNRESOLVED → the leg did not attribute (``None``, which ``adjudicate_pair`` never reads as
    either). Only existence-passing directions reach a pair, so A's margin is established by
    construction; that is asserted rather than assumed.

    A pair is entangled only on ``representational_entanglement``. ``world_correlation`` — the
    direction vanishing when the partner is held constant — is a *clean finding* about the sky,
    not a mark against the feature, and D13's bar+arms case is exactly that shape.
    """
    entangled: dict[str, bool] = {}
    pair_verdicts: list[ent.PairVerdict] = []
    if geometry is None:
        return entangled, pair_verdicts
    index = {name: i for i, name in enumerate(geometry.names)}
    for a, b in geometry.entangled_pairs:
        if not established.get(a, False) or not established.get(b, False):
            raise ValueError(
                f"2A pair ({a}, {b}): both features must have established margins (D25)"
            )
        # Restrict to sorted jointly eligible galaxies for BOTH a and b so unreached partner 0.0s
        # never enter the match strata and (a, b) <-> (b, a) see identical row ordering.
        a_tr_set = set(feature_ids(controls.real, labels, a, train_ids))
        a_te_set = set(feature_ids(controls.real, labels, a, test_ids))
        b_tr_set = set(feature_ids(controls.real, labels, b, train_ids))
        b_te_set = set(feature_ids(controls.real, labels, b, test_ids))
        joint_tr = sorted(a_tr_set & b_tr_set)
        joint_te = sorted(a_te_set & b_te_set)

        orig_cos = float(geometry.cosine[index[a], index[b]])
        state = match.UNRESOLVED
        survived: bool | None = None
        retained_ratio: float | None = None
        matched_auc_val: float | None = None
        bar_matched_val: float | None = None
        n_matched_te = 0

        if joint_tr and joint_te:
            emb_a_tr = feature_embeddings(controls.real, labels, a, joint_tr)
            emb_b_tr = feature_embeddings(controls.real, labels, b, joint_tr)
            emb_a_te = feature_embeddings(controls.real, labels, a, joint_te)
            emb_b_te = feature_embeddings(controls.real, labels, b, joint_te)

            def _rows_for(
                feat: str,
                tr_ids: Sequence[int] = joint_tr,
                te_ids: Sequence[int] = joint_te,
            ) -> Callable[[EmbeddingMatrix], tuple[Embeddings, Embeddings]]:
                return lambda mat: (
                    feature_embeddings(mat, labels, feat, tr_ids),
                    feature_embeddings(mat, labels, feat, te_ids),
                )

            # Symmetric D24 retention on jointly eligible rows: evaluate both (a | b) and (b | a)
            # with the identical seed so swapping (a, b) <-> (b, a) is strictly order-invariant.
            # Unmatched baselines (real_aucs, bars) come from each feature's full eligible
            # population (D24/D25), so the 10% coverage gate must also use each feature's original
            # eligible test count (len(a_te_set), len(b_te_set)) — matching _nuisance_clearance.
            mv_a = _retained(
                _rows_for(a),
                emb_b_tr.fraction,
                emb_b_te.fraction,
                controls,
                a=real_aucs[a],
                bar=bars[a],
                n_test=len(a_te_set),
                margin_established=True,
                config=config,
            )
            mv_b = _retained(
                _rows_for(b),
                emb_a_tr.fraction,
                emb_a_te.fraction,
                controls,
                a=real_aucs[b],
                bar=bars[b],
                n_test=len(b_te_set),
                margin_established=True,
                config=config,
            )
            ra, rb = mv_a.retention, mv_b.retention
            va = ra.verdict if ra is not None else match.UNRESOLVED
            vb = rb.verdict if rb is not None else match.UNRESOLVED
            n_matched_te = min(mv_a.n_matched_test, mv_b.n_matched_test)
            if va == match.SURVIVES and vb == match.SURVIVES:
                state, survived = match.SURVIVES, True
            elif va == match.COLLAPSES and vb == match.COLLAPSES:
                state, survived = match.COLLAPSES, False
            elif va == match.UNRESOLVED or vb == match.UNRESOLVED:
                state, survived = match.UNRESOLVED, None
            else:
                state, survived = match.PARTIAL, None

            if not mv_a.degenerate and not mv_b.degenerate:
                matched_auc_val = float(min(mv_a.matched_auc, mv_b.matched_auc))
            if mv_a.bar_matched is not None and mv_b.bar_matched is not None:
                bar_matched_val = float(0.5 * (mv_a.bar_matched + mv_b.bar_matched))
            if (
                ra is not None
                and rb is not None
                and ra.retained is not None
                and rb.retained is not None
            ):
                retained_ratio = float(min(ra.retained, rb.retained))

        pv = ent.adjudicate_pair(
            a,
            b,
            cosine=orig_cos,
            mp_significant=bool(geometry.mp.significant),
            cav_disagreement=geometry.cav_disagreement,
            survived_matching=survived,
        )
        pv = dataclasses.replace(
            pv,
            retention=state,
            retained=retained_ratio,
            matched_auc=matched_auc_val,
            bar_matched=bar_matched_val,
            n_matched_test=n_matched_te,
        )
        pair_verdicts.append(pv)
        if pv.verdict == ent.REPRESENTATIONAL:
            entangled[a] = True
            entangled[b] = True
    return entangled, pair_verdicts


@dataclasses.dataclass(frozen=True)
class MatchedRows:
    """The rows a feature's matched re-probe runs over, before stratification.

    The feature's eligible rows, minus those whose ``nuisance`` measurement is unusable, plus that
    nuisance's values. Stratification (:func:`matching.matched_indices`) then depends only on these
    values, the labels and a seed — never on an embedding — so any matrix co-indexed with the real
    one can be scored on exactly the same galaxies. That is what the untrained bar re-measured on
    the matched rows (O1's ``C_m``) and the matched MLP both need.
    """

    nuisance: str
    keep_train: np.ndarray
    keep_test: np.ndarray
    values_train: np.ndarray
    values_test: np.ndarray

    def embeddings(
        self,
        matrix: EmbeddingMatrix,
        labels: LabelProvider,
        feature: str,
        train_ids: Sequence[int],
        test_ids: Sequence[int],
    ) -> tuple[Embeddings, Embeddings]:
        """``matrix``'s rows for this feature, restricted to the usable-nuisance rows."""
        full_tr = feature_embeddings(matrix, labels, feature, train_ids)
        full_te = feature_embeddings(matrix, labels, feature, test_ids)
        kt, ke = self.keep_train, self.keep_test
        return (
            Embeddings(full_tr.x[kt], full_tr.y[kt], full_tr.fraction[kt]),
            Embeddings(full_te.x[ke], full_te.y[ke], full_te.fraction[ke]),
        )


def matched_rows(
    nuisance_aucs: Mapping[str, float],
    real: EmbeddingMatrix,
    labels: LabelProvider,
    feature: str,
    train_ids: Sequence[int],
    test_ids: Sequence[int],
) -> MatchedRows:
    """The worst nuisance and the rows it can be matched over.

    The worst nuisance whether or not it cleared the competitive margin: with nothing competitive
    there is still a strongest one, and matching against it is the honest check.
    """
    worst = max(nuisance_aucs, key=lambda n: nuisance_aucs[n])
    present_tr = feature_ids(real, labels, feature, train_ids)
    present_te = feature_ids(real, labels, feature, test_ids)
    keep_tr = np.asarray(labels.nuisance_valid(worst, present_tr), dtype=bool)
    keep_te = np.asarray(labels.nuisance_valid(worst, present_te), dtype=bool)
    ids_tr = [o for o, k in zip(present_tr, keep_tr, strict=True) if k]
    ids_te = [o for o, k in zip(present_te, keep_te, strict=True) if k]
    return MatchedRows(
        nuisance=worst,
        keep_train=keep_tr,
        keep_test=keep_te,
        values_train=labels.nuisance_value(worst, ids_tr),
        values_test=labels.nuisance_value(worst, ids_te),
    )


def _feature_rows(
    matrix: EmbeddingMatrix,
    *,
    labels: LabelProvider,
    feature: str,
    train_ids: Sequence[int],
    test_ids: Sequence[int],
) -> tuple[Embeddings, Embeddings]:
    """``matrix``'s train and test rows for ``feature`` — all eligible rows, nothing masked."""
    return (
        feature_embeddings(matrix, labels, feature, train_ids),
        feature_embeddings(matrix, labels, feature, test_ids),
    )


def _untrained_bar(
    controls: ctl.ControlEmbeddings,
    labels: LabelProvider,
    feature: str,
    train_ids: Sequence[int],
    test_ids: Sequence[int],
    *,
    config: ProbingConfig,
) -> float:
    """``C``: the feature's untrained-encoder AUC on its full rows, the mean over the D24 draws.

    Both matched legs judge retention against it, so it is computed once per feature and shared.
    """
    seeds = controls.untrained_seeds
    if len(seeds) != match.RETENTION_SEEDS:
        raise ValueError(
            f"matched survival needs {match.RETENTION_SEEDS} untrained draws for C and C_m (D24), "
            f"got {len(seeds)}: pass ControlEmbeddings(untrained_extra=...)"
        )
    return float(
        np.mean(
            [
                ctl._safe_auc(
                    feature_embeddings(u, labels, feature, train_ids),
                    feature_embeddings(u, labels, feature, test_ids),
                    c=config.c,
                )
                for u in seeds
            ]
        )
    )


def _retained(
    rows_of: Callable[[EmbeddingMatrix], tuple[Embeddings, Embeddings]],
    values_train: np.ndarray,
    values_test: np.ndarray,
    controls: ctl.ControlEmbeddings,
    *,
    a: float,
    bar: float,
    n_test: int,
    margin_established: bool,
    config: ProbingConfig,
) -> match.MatchedVerdict:
    """D24's retention judgement, shared by both matched legs (nuisance clearance and 2A).

    ``rows_of`` gives any co-indexed matrix's rows for the question being matched, so the real
    re-probe and every untrained draw's ``C_m`` are scored on exactly the rows stratification kept
    — which depend only on ``values_*``, the labels and the seed. ``survived`` is SURVIVES and
    nothing else; where the unmatched margin is not established the verdict is UNRESOLVED.
    """
    train, test = rows_of(controls.real)
    i_tr, i_te = match.matched_indices(
        values_train, train.y, values_test, test.y, n_strata=5, seed=config.seed
    )

    def sub(e: Embeddings, i: np.ndarray) -> Embeddings:
        return Embeddings(e.x[i], e.y[i], e.fraction[i])

    mtr, mte = sub(train, i_tr), sub(test, i_te)
    degenerate = mte.y.size == 0 or len(np.unique(mtr.y)) < 2 or len(np.unique(mte.y)) < 2
    m = m_lo = bar_m = None
    if not degenerate:
        m, m_lo, _, _ = probe_auc_ci_se(
            mtr, mte, c=config.c, n_boot=config.n_boot, seed=config.seed
        )
        bar_m_draws = []
        for u in controls.untrained_seeds:
            utr, ute = rows_of(u)
            bar_m_draws.append(ctl._safe_auc(sub(utr, i_tr), sub(ute, i_te), c=config.c))
        bar_m = float(np.mean(bar_m_draws))
    retention = match.retention_verdict(
        a, bar, m, m_lo, bar_m, n_matched_test=int(mte.y.size), n_test=n_test
    )
    if not margin_established and retention.verdict != match.UNRESOLVED:
        retention = dataclasses.replace(retention, verdict=match.UNRESOLVED)
    return match.MatchedVerdict(
        matched_auc=0.5 if m is None else m,
        survived=retention.verdict == match.SURVIVES,
        n_matched_train=int(mtr.y.size),
        n_matched_test=int(mte.y.size),
        n_train=int(train.y.size),
        n_test=int(test.y.size),
        degenerate=degenerate,
        retention=retention,
        matched_auc_lo=m_lo,
        bar_unmatched=bar,
        bar_matched=bar_m,
        k_bar=len(controls.untrained_seeds),
        margin_established=margin_established,
    )


def _nuisance_clearance(
    feature: str,
    fc: ctl.FeatureControls,
    controls: ctl.ControlEmbeddings,
    labels: LabelProvider,
    train_ids: Sequence[int],
    test_ids: Sequence[int],
    *,
    margin_established: bool,
    config: ProbingConfig,
    bar: float | None = None,
) -> tuple[bool, match.MatchedVerdict | None]:
    """Nuisance gate (3D-ii): clear iff no nuisance is competitive, or the worst one's effect is
    RETAINED under matched evaluation (the nuisance held constant within the matched set).

    **Survival is retention, not the effect floor (D24).** This gate judged "survived matching" as
    *matched AUC ≥ effect floor*, so an answer already below the floor unmatched failed whatever
    matching did — 21 of Brief P's 22 "confounded" answers. It now applies O1's pre-registered rule
    (:func:`matching.retention_verdict`): does the margin over the untrained bar survive, measured
    on the same matched rows with the bar re-measured there? ``C`` and ``C_m`` average
    :data:`matching.RETENTION_SEEDS` untrained draws — Brief R0's construction, reproduced exactly.
    The effect floor is an absolute clean-vs-marginal threshold and never tests anything relative.

    **The margin floor reuses a gate rather than adding a parameter.** Retention is a ratio of
    margins, and where the unmatched margin is not itself established the ratio divides noise by
    noise (Brief R: ``t10 winding: medium``, margin 0.003 against a 0.006 bar spread, read COLLAPSES
    linearly and SURVIVES with an MLP). So retention is judged only where the unmatched margin has
    passed D23's existence test; otherwise the verdict is UNRESOLVED — a statement about the
    evidence, not the nuisance.

    **Matching runs unconditionally**, and competitiveness is recorded alongside rather than
    deciding whether to look: a trigger that always fires is not a trigger. **The `nuisance_valid`
    filter is applied**, so the panel and the matched re-probe are taken over the same rows.
    """
    competitive = [
        n
        for n, auc in fc.nuisance_aucs.items()
        if match.nuisance_competitive(fc.real_auc, auc, margin=config.nuisance_competitive_margin)
    ]
    if not fc.nuisance_aucs:
        return True, None
    rows = matched_rows(fc.nuisance_aucs, controls.real, labels, feature, train_ids, test_ids)
    verdict = _retained(
        lambda m: rows.embeddings(m, labels, feature, train_ids, test_ids),
        rows.values_train,
        rows.values_test,
        controls,
        a=fc.real_auc,
        bar=_untrained_bar(controls, labels, feature, train_ids, test_ids, config=config)
        if bar is None
        else bar,
        n_test=len(feature_ids(controls.real, labels, feature, test_ids)),
        margin_established=margin_established,
        config=config,
    )
    survived = verdict.survived
    # Nothing competitive is still a clearance — the matched verdict is then a measurement carried
    # for the record, not a gate that can fail the feature.
    return (True if not competitive else survived), verdict


def _passing_rung(
    feature: str,
    existence: nulls_mod.ExistenceVerdict,
    fc: ctl.FeatureControls,
    entangled: bool,
    nuisance_cleared: bool,
    matched: match.MatchedVerdict | None,
    *,
    config: ProbingConfig,
) -> RungVerdict:
    """Assign R1/R2 to an existence-passing feature via the control gate tree (3A)."""
    gates = build_gates(config)
    nuisance_max = max(fc.nuisance_aucs.values(), default=0.5)
    metrics = {
        "auc": fc.real_auc,
        "exceeds_null": 1.0 if existence.exceeds_null else 0.0,
        "selectivity": fc.selectivity,
        "nuisance_cleared": 1.0 if nuisance_cleared else 0.0,
        "entangled": 1.0 if entangled else 0.0,
        "nuisance_auc_max": nuisance_max,
    }
    tree = gate_all(*gates.rung_inputs()).evaluate(metrics)
    clean_linear = (
        existence.exceeds_null
        and existence.clean
        and metrics["selectivity"] >= config.selectivity_floor
        and nuisance_cleared
        and not entangled
    )
    # The mechanism names the gate that actually failed. It used to call every cleared-but-not-clean
    # answer "entangled", which — once matching stopped failing below-floor answers by arithmetic
    # (D24) — would have relabelled twenty of them with a second wrong reason.
    if clean_linear:
        rung, mechanism = "R1", "clean linear direction"
    elif not nuisance_cleared:
        worst = max(fc.nuisance_aucs, key=lambda n: fc.nuisance_aucs[n], default="?")
        state = None if matched is None or matched.retention is None else matched.retention.verdict
        if state == match.UNRESOLVED:
            mechanism = f"nuisance clearance unresolved ({worst})"
        elif state == match.PARTIAL:
            mechanism = f"confounded by {worst} (partial retention under matching)"
        else:
            mechanism = f"confounded by {worst} (collapsed under matching)"
        rung = "R2"
    elif entangled:
        rung, mechanism = "R2", "entangled linear (present, not orthogonal)"
    elif not existence.clean:
        rung, mechanism = "R2", "present, below the effect floor"
    else:
        rung, mechanism = "R2", "present, not selective"
    return RungVerdict(
        feature=feature,
        rung=rung,
        mechanism=mechanism,
        metrics=metrics,
        gate_tree=tree,
        nuisance_aucs=fc.nuisance_aucs,
        matched=matched,
    )


def _failing_rung(
    feature: str,
    fc: ctl.FeatureControls,
    controls: ctl.ControlEmbeddings,
    labels: LabelProvider,
    train_ids: Sequence[int],
    test_ids: Sequence[int],
    nuisance_cleared: bool,
    matched: match.MatchedVerdict | None = None,
    *,
    config: ProbingConfig,
) -> RungVerdict:
    """Linear-failure → MLP bounded-capacity ladder → R3 (recoverable nonlinearly) / R4 (2D/2F).

    ``matched`` is carried onto the verdict so a failing feature's clearance is on the record too:
    under D24 it is UNRESOLVED by construction (no established margin), and a record that omits it
    cannot show that.
    """
    train = feature_embeddings(controls.real, labels, feature, train_ids)
    test = feature_embeddings(controls.real, labels, feature, test_ids)
    rng = np.random.default_rng(config.seed)
    ctrl_train = Embeddings(train.x, rng.permutation(train.y), train.fraction)
    ctrl_test = Embeddings(test.x, test.y, test.fraction)  # real test labels keep AUC defined
    sweep = mlp_mod.capacity_sweep(
        train,
        test,
        ctrl_train,
        ctrl_test,
        widths=config.mlp_widths,
        depth=config.mlp_depth,
        weight_decay=config.mlp_weight_decay,
        epochs=config.mlp_epochs,
        lr=config.mlp_lr,
        seed=config.seed,
    )
    # FLAGGED ceiling null threshold: the chance band for this probe — placeholder is the
    # configured quantile of the shuffled-label null (the linear control), floored at 0.5.
    null_threshold = (
        max(0.5, float(np.quantile(fc.shuffled_nulls, config.ceiling_null_quantile)))
        if fc.shuffled_nulls.size > 0
        else 0.5
    )
    ceiling = mlp_mod.selectivity_ceiling(sweep, null_threshold=null_threshold)
    # "The MLP decodes it" is NOT adjudicated (D25). It was `MLP AUC >= effect floor`: an absolute
    # clean-vs-marginal threshold testing a relative question, which a feature that failed linear
    # existence could almost never clear whatever the MLP added. The replacement is an existence-
    # style test against an untrained-MLP bar, and that bar needs K >= nulls.K_MIN untrained MLP
    # fits per feature that do not exist yet — so the rung is not assigned on a stand-in. The
    # sweep and ceiling stay on the record for when the bar arrives.
    rung = "R4"
    metrics = {
        "auc": fc.real_auc,
        "exceeds_null": 0.0,
        "mlp_decode_adjudicated": 0.0,
        "nuisance_cleared": 1.0 if nuisance_cleared else 0.0,
        "ceiling_width": float(ceiling) if ceiling is not None else float("nan"),
    }
    tree = gate_all(
        mlp_mod_gate("mlp_decode_adjudicated"),
        mlp_mod_gate("nuisance_cleared"),
    ).evaluate(metrics)
    # the resolution ablation (2E) is a cross-run diff of two encoders — out of a single ladder
    # run; this verdict is R4 *pending* that check (surfaced in the plan) and the MLP bar.
    mechanism = (
        "not recoverable linearly; MLP decode unadjudicated (no untrained-MLP bar, D25; "
        "pending 8×8 resolution ablation)"
    )
    return RungVerdict(
        feature=feature,
        rung=rung,
        mechanism=mechanism,
        metrics=metrics,
        gate_tree=tree,
        nuisance_aucs=fc.nuisance_aucs,
        sweep=sweep,
        ceiling=ceiling,
        matched=matched,
    )


def mlp_mod_gate(metric: str):
    """A 0/1-indicator gate (passes at ≥ 0.5) for the MLP branch's gate tree."""
    from galaxy_jepa.core.gates import MetricGate

    return MetricGate(metric, gte=EXISTENCE_METRIC_FLOOR)


def run_ladder(
    controls: ctl.ControlEmbeddings,
    labels: LabelProvider,
    train_ids: Sequence[int],
    test_ids: Sequence[int],
    *,
    config: ProbingConfig,
    sky_label_col: str,
) -> LadderResult:
    """Run the full gated cascade over every feature, returning per-feature rung verdicts.

    Uses the full labelled probe set (not the extremes filter) for the existence/entanglement
    tests — the nulls calibrate the bar; the extremes filter is the uncertainty geometry's job
    (``uncertainty.py``), which fits on extremes and tests the middle.
    """
    # Before any fit: a run with no intact floor record refuses here, not after an hour of
    # controls — unless it is a smoke, whose floor object then marks every verdict bypassed.
    config = resolve_effect_floor(config)
    floor = effect_floor_gate(config)
    features = labels.features
    n_tests = config.n_primary_tests if config.n_primary_tests is not None else len(features)

    workers = max(1, int(os.environ.get("LADDER_WORKERS", "1")))

    # Phase 1: per-feature linear probe + direction + the 3C battery.
    def _phase1_one(item: tuple[int, str]) -> tuple[
        str,
        float,
        float,
        tuple[int, int, int, int],
        ConceptDirection | None,
        ctl.FeatureControls,
    ]:
        i, feature = item
        auc, se, direction, tr_emb, te_emb = _linear_probe(
            feature,
            controls,
            labels,
            train_ids,
            test_ids,
            c=config.c,
            seed=config.seed,
            n_boot=config.n_boot,
        )
        cnt = (
            int(len(tr_emb.y)),
            int(tr_emb.y.sum()),
            int(len(te_emb.y)),
            int(te_emb.y.sum()),
        )
        fc = ctl.build_feature_controls(
            feature,
            real_auc=auc,
            train_ids=train_ids,
            test_ids=test_ids,
            controls=controls,
            labels=labels,
            sky_label_col=sky_label_col,
            c=config.c,
            n_draws=config.n_null_draws,
            seed=config.seed + i,
        )
        return feature, auc, se, cnt, direction, fc

    items = list(enumerate(features))
    if workers > 1 and len(items) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            p1_results = list(pool.map(_phase1_one, items))
    else:
        p1_results = [_phase1_one(it) for it in items]

    directions: dict[str, ConceptDirection] = {}
    real_aucs: dict[str, float] = {}
    real_ses: dict[str, float] = {}
    counts: dict[str, tuple[int, int, int, int]] = {}
    feature_controls: dict[str, ctl.FeatureControls] = {}
    for feature, auc, se, cnt, direction, fc in p1_results:
        real_aucs[feature] = auc
        real_ses[feature] = se
        counts[feature] = cnt
        if direction is not None:
            directions[feature] = direction
        feature_controls[feature] = fc

    # Phase 2: family-corrected existence verdict (3B/2B) — the gate input.
    population = getattr(labels, "population", "full")
    bank = _load_untrained_bank(
        config,
        features,
        untrained_split_key(train_ids, test_ids, population=population),
        population=population,
    )
    # Keep exploratory features (e.g. Scheme 2's t08_* set) out of the primary BY step-up family
    # so they cannot occupy primary ranks or push len(pvalues) past n_tests.
    scheme = getattr(labels, "scheme", None)
    primary_names = {s.name for s in scheme.primary()} if scheme is not None else set(features)
    primary_controls = {f: fc for f, fc in feature_controls.items() if f in primary_names}
    exploratory_controls = {f: fc for f, fc in feature_controls.items() if f not in primary_names}
    existence = nulls_mod.existence_verdicts(
        primary_controls,
        alpha=config.alpha,
        method=config.multiplicity,
        floor=floor,
        n_tests=max(n_tests, len(primary_controls)),
        existence_method=config.existence_method,
        untrained_bank={f: bank[f] for f in primary_controls} if bank is not None else None,
        real_se={f: real_ses[f] for f in primary_controls} if bank is not None else None,
    )
    if exploratory_controls:
        exp_existence = nulls_mod.existence_verdicts(
            exploratory_controls,
            alpha=config.alpha,
            method=config.multiplicity,
            floor=floor,
            n_tests=len(exploratory_controls),
            existence_method=config.existence_method,
            untrained_bank={f: bank[f] for f in exploratory_controls} if bank is not None else None,
            real_se={f: real_ses[f] for f in exploratory_controls} if bank is not None else None,
        )
        existence = {f: existence[f] if f in existence else exp_existence[f] for f in features}

    # Phase 3: global entanglement geometry over the primary existence-passing directions (2A).
    # Keep exploratory features out of the primary Gram so they do not alter primary mp_edge.
    passing = [
        f for f in features if f in primary_names and existence[f].exceeds_null and f in directions
    ]
    geometry: ent.EntanglementGeometry | None = None
    if len(passing) >= 2:
        # The logistic-vs-CAV cross-check. It has existed in `entanglement.py` since 2A was
        # built and was never called from the ladder, so the verdict logic had only the eigen
        # half of its evidence. It is genuinely independent of the Gram: a different
        # *definition* of the concept axis, not a different statistic on the same one.
        cav_disagreement: dict[str, float] = {}
        for f in passing:
            tr = feature_embeddings(controls.real, labels, f, train_ids)
            if len(np.unique(tr.y)) < 2:
                continue
            cav_disagreement[f] = ent.logistic_cav_disagreement(
                directions[f].w_unit, ent.cav_direction(tr)
            )
        geometry = ent.entanglement_geometry(
            [directions[f] for f in passing],
            controls.real.x,
            mp_method=config.mp_method,
            pair_quantile=config.entangled_pair_quantile,
            cav_disagreement=cav_disagreement,
        )
    # C for every feature, once: both matched legs judge retention against it (D24, D25).
    def _bar_one(f: str) -> tuple[str, float]:
        return f, _untrained_bar(controls, labels, f, train_ids, test_ids, config=config)

    if workers > 1 and len(features) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            bars = dict(pool.map(_bar_one, features))
    else:
        bars = dict(_bar_one(f) for f in features)
    entangled, pair_verdicts = _entangled_map(
        geometry,
        directions,
        controls,
        labels,
        train_ids,
        test_ids,
        real_aucs=real_aucs,
        bars=bars,
        established={f: existence[f].exceeds_null for f in features},
        config=config,
    )

    # Phases 4 & 5: per-feature rung.
    def _phase45_one(feature: str) -> tuple[str, RungVerdict]:
        fc = feature_controls[feature]
        cleared, matched = _nuisance_clearance(
            feature,
            fc,
            controls,
            labels,
            train_ids,
            test_ids,
            margin_established=existence[feature].exceeds_null,
            config=config,
            bar=bars[feature],
        )
        if existence[feature].exceeds_null and feature in directions:
            v = _passing_rung(
                feature,
                existence[feature],
                fc,
                entangled.get(feature, False),
                cleared,
                matched,
                config=config,
            )
        else:
            v = _failing_rung(
                feature, fc, controls, labels, train_ids, test_ids, cleared, matched, config=config
            )

        # Power annotation, attached to every verdict rather than only the failures: a feature
        # that passed is entitled to say how thin a margin it could have resolved, and a reader
        # comparing R1s across buckets needs it as much as a reader of an R4.
        n_tr, pos_tr, n_te, pos_te = counts[feature]
        sd_bar = float(np.std(bank[feature], ddof=1)) if bank is not None else 0.0
        feat_n_tests = (
            max(n_tests, len(primary_controls))
            if feature in primary_names
            else len(exploratory_controls)
        )
        margin = nulls_mod.resolvable_margin(
            real_ses[feature],
            sd_bar=sd_bar,
            alpha=config.alpha,
            method=config.multiplicity,
            n_tests=feat_n_tests,
            df=(len(bank[feature]) - 1) if bank is not None else None,
        )
        return feature, dataclasses.replace(
            v,
            n_train=n_tr,
            positives_train=pos_tr,
            n_test=n_te,
            positives_test=pos_te,
            real_se=real_ses[feature],
            resolvable_margin=margin,
            underpowered=nulls_mod.is_underpowered(margin),
        )

    if workers > 1 and len(features) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            verdicts = dict(pool.map(_phase45_one, features))
    else:
        verdicts = dict(_phase45_one(f) for f in features)

    return LadderResult(
        verdicts=verdicts,
        existence=existence,
        entanglement=geometry,
        feature_controls=feature_controls,
        directions=directions,
        pair_verdicts=pair_verdicts,
        floor=floor,
    )
