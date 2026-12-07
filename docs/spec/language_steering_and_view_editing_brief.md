# Galaxy-JEPA: language-controlled generation, steering-field editing and novel-view synthesis

**Research proposal and implementation specification**  
**Date:** 6 December 2026  
**Status:** Proposed design; no language-controller implementation or performance claims are implied.  
**Audience:** Coding/research agents working on [Galaxy-JEPA](https://github.com/Ma1achy/Galaxy-JEPA).  
**Scope:** Natural-language generation, source-preserving image editing, adaptive steering fields, inclination and viewing-geometry control using Galaxy-JEPA’s frozen `c4_lejepa_d4` (`mean_b11`, `384`-d) morphology representation and the embedding-conditioned one-/few-step native-`256²` pixel flow-map generator specified in [`docs/spec/generator_brief.md`](generator_brief.md). Both documents share identical conventions: **noise at $t = 1$, data at $t = 0$**, native SDSS DR17 `256 × 256` (`0.396″/px`, `(g, r, i)` nanomaggies / `stamps.f16` `asinh(q=4.0)` `246d8de6ba9a`), zero-leakage splits, and non-circular evaluators (`supervised_vit_s16.pt` + `statmorph 0.7.3`).

## 0. Executive summary

**Reading map:** Sections 1–7 specify the language parser, repo-grounded ontology, dual-mode (`Realistic` vs `Explore / Extreme`) latent controller, and generator interface. Sections 8–9 develop source-preserving `stamps.f16` editing, adaptive fields, inclination and viewing-geometry control. Sections 10–14 cover unified browser deployment, evaluation gates, milestones (sequenced after PR #10 / `generator_brief.md`) and literature.

Build a very small, domain-specific language model that translates natural-language descriptions and conversational edits into **typed, scientifically grounded morphology constraints** — supporting **both** calibrated realistic SDSS-like galaxies (`Realistic` mode) **and** intentional out-of-distribution / extreme / absurd counterfactual galaxies (`Explore / Extreme` mode, e.g. cranking sliders or prompts well past observed SDSS percentiles with live extrapolation telemetry). Do not build a miniature general-purpose chatbot or a conventional text-conditioned diffusion model as the first implementation.

The user's language controls the same frozen `384`-d `c4_lejepa_d4` `mean_b11` latent space already exposed by numerical probes and sliders in `generator_brief.md`. A deterministic compiler validates requested attributes against the repository’s real GZ2 + physical registry, a `384`-d shrinkage-whitened latent controller finds or edits an embedding (enforcing manifold support in `Realistic` mode or allowing bounded-finite extrapolation in `Explore / Extreme` mode), and the conditional flow-map generator renders a native `256 × 256` stamp using a fixed or newly sampled noise seed. All runtime components run locally in a browser (`~17–30 MB` total FP16/INT8 bundle); no hosted inference is required.

**Extended research direction:** add a source-conditioned editor in `stamps.f16` space, adaptive morphology steering, and camera-pose control. Start with exact rotation/zoom and multi-step edit baselines; distil only validated edits into a compact one-step network with spatial skips. TNG50-SKIRT DR2 provides a paired multi-view benchmark (`1,154` galaxies) for testing plausible novel-view synthesis.

**Recommended default:** **L2 (~2.2M parameters, `~4.4 MB` FP16 / `~2.2 MB` INT8)** — a 4-layer bidirectional transformer with **per-field learned query cross-attention pooling** and parallel attribute/operation heads over a small subword vocabulary — with **L3 (~7.2M)** as the capacity ablation and a compact encoder-decoder (**L4 ~8.4M**) only if compound ordered edits require autoregressive decoding. Train on synthetic natural-language requests generated from the versioned morphology ontology, supplemented by curated human-written challenges and optionally larger-model paraphrases. Compare against a deterministic rules baseline (**L0**) before committing.

**Research hypothesis:** a semantically bottlenecked text-to-image system can provide strong compositional controllability, traceable single- and multi-axis edits, clean separation between calibrated realistic synthesis and extreme counterfactual exploration, and a tiny browser footprint compared with a general-purpose text-to-image model. These are hypotheses, not established Galaxy-JEPA results.

### Agent instructions (read before implementing)

1. Inspect the actual repository, data manifests, probe reports, generator interfaces and test conventions first. All paths, APIs, dimensions and hyperparameters in this document are proposed unless verified against the repository. Record the commit SHA and checkpoint identifiers.
2. Do not retrain or modify the working LeJEPA encoder or the image generator as a side effect of implementing language control. Build adapters around frozen, versioned checkpoints.
3. Implement the ontology, typed DSL, validator and rule parser first. Implement the controller against real held-out embeddings before training a neural language model. The UI must also work with structured controls alone.
4. Preserve clean train/validation/test splits; never tune against the final image or text test sets. Never report synthetic-caption accuracy as equivalent to real-user accuracy.
5. Make every change reproducible: configuration, seeds, dataset generation script, manifests, evaluation tables, negative tests and checkpoint metadata.
6. Do not treat proposed latency or accuracy targets as measured results. If a gate fails, report it and investigate rather than quietly widening tolerances or substituting a weaker metric.
7. Do not fabricate catalogue columns, probe names, model dimensions, or results. Disable unsupported fields rather than inventing a semantics mapping.
8. Prefer the simplest model that passes the evaluation gates. Keep the text frontend replaceable and the structured representation canonical.

---

## 1. Why a tiny model is appropriate

The image generation task and language understanding task are different problems. For ordinary text-to-image systems, the text encoder must represent an enormous semantic universe, while the generator must learn how language corresponds to image content. Here the domain is restricted: observable galaxy morphology and a small set of optional photometric or structural attributes. Galaxy-JEPA supplies a candidate visual representation with independently testable semantic probes.

The parser need only learn synonymy, paraphrase, negation, degree, simple composition, relative edits, context references and abstention. It need not know cosmology in general, answer arbitrary questions, or produce prose. A full decoder-only model is therefore not necessarily the most efficient architecture.

Examples of supported interactions (grounded in Tier-1 verified `c4_lejepa_d4` probes):

- “A face-on barred spiral with a small bulge and blue disc.” (`edge_on=no`, `inclination_deg` low, `bar=present`, `spiral=present`, `bulge_to_total` low, `g_minus_r` low)
- “Make the bulge more prominent, but leave the bar and colour alone.”
- “Try another one with the same morphology.” (`resample` noise seed / latent)
- “Tilt the disc 20 degrees more edge-on.” (using C4’s verified `Simard disc inclination` axis, partial $\rho = 0.9156$)
- “Something similar, but much bluer and more concentrated.” (`g_minus_r` + `concentration`)
- “Push the bar and bulge way past realistic limits — make it absurdly extreme.” (explicitly engages **`Explore / Extreme`** extrapolation mode with live OOD distance telemetry!)
- “Undo that.” (deterministic application command, not a generative operation)

Examples requiring clarification or explicit unsupported reporting (or opt-in `Explore / Extreme` mode for rare/counterfactual combos): “a galaxy with dark matter but no baryons”; “a precisely 10-billion-year-old galaxy”; “a red bulge and blue disc” without a component-colour probe; “give it exactly three arms” (deferred until C4’s full-37 audit clears `t11_arms_number`’s noise/proxy bars); “a galaxy exactly like M51” without a reference-image or catalogue feature. In `Realistic` mode, the system explains *what it can control* and flags unsupported/OOD requests; in `Explore / Extreme` mode, users can intentionally push supported axes far past SDSS quantiles or combine unusual constraints while seeing an explicit extrapolation badge.

## 2. System architecture

```mermaid
flowchart TD
    A[User text + compact current state] --> B[Tiny text parser]
    B --> C[Typed morphology program]
    S[Sliders / structured UI] --> C
    C --> D[Deterministic schema + semantic validator]
    D -->|valid| E[Latent controller]
    D -->|ambiguous / unsupported| R[Clarification or supported alternatives]
    P[Frozen calibrated morphology probes] --> E
    Q[Empirical latent prior / conditional retrieval index] --> E
    U[Current embedding and seed] --> E
    E -->|accepted embedding| G[Conditional one-/few-step flow map]
    E -->|infeasible / out of support| R
    N[Noise seed / cached initial noise] --> G
    G --> I[Generated image / GPU texture]
    I --> V[Optional verification / re-encoding]
    V --> H[State, evidence, UI controls]
```

Formalise the decomposition (reserving $q_{\rm text}$ for utterance, $\tau_{\rm edit}$ for edit-strength, and $(t, s)$ exclusively for two-time flow maps matching `generator_brief.md` §4) as:

$$P_\phi:(q_{\rm text},h)\mapsto a,\quad C:(a,z_0,\mathcal P,\mathcal D,\text{mode})\mapsto z^*,\quad G_\theta:(e,z^*;N)\mapsto\hat{x}.$$

Here $q_{\rm text}$ is the utterance, $h$ is typed dialogue state, $a$ the canonical program, $\mathcal P$ the calibrated probe collection, $\mathcal D$ the empirical `384`-d `c4_lejepa_d4` `mean_b11` embedding distribution, $\text{mode} \in \{\text{realistic}, \text{extreme}\}$, $z_0$ the optional starting embedding, $e \sim \mathcal N(0, I)$ the generator's stochastic noise at $t = 1$, and $\hat{x}$ the resulting native `256 × 256` stamp at $t = 0$. The LM never emits raw latent coordinates in the default design.

### 2.1 Why not direct text-to-embedding?

A direct text encoder $T(s)$ trained against JEPA vectors is a useful ablation, but an incomplete caption does not uniquely specify a galaxy. Regression to an individual vector can average away morphology; contrastive objectives identify matching semantics but do not themselves give a calibrated conditional sampler. Direct latent prediction also makes it harder to enforce exact arm count, preserve an untouched attribute, or explain a rejected request.

The typed bottleneck creates explicit, testable semantics. This is a deliberate trade-off: fewer open-ended concepts in exchange for inspectability and small models. A later hybrid can learn a residual conditioning vector for validated attributes outside the initial ontology, provided it does not undermine hard constraints.

### 2.2 Runtime separation

- Text understanding executes only on a submitted prompt. Slider adjustments bypass it entirely.
- The validator is authoritative; neural predictions cannot override it.
- Latent sampling and editing are small numerical problems, suitable for a CPU/WASM implementation initially.
- Image synthesis is the main GPU workload; one-step means one network evaluation, not one WGSL dispatch.
- Re-encoding and image verification are optional asynchronous *application operations* performed in the running browser, not a requirement for every slider frame.
- Use a deterministic text response renderer; a second generative language model is not needed to explain what happened.

---

## 3. Scientific ontology and repo-grounded data mapping

### 3.1 Galaxy Zoo 2 schema & empirical controllability tiers (grounded in `metadata.py` & `c4_lejepa_d4`)

The canonical GZ2 schema in Galaxy-JEPA lives in **`src/galaxy_jepa/data/metadata.py`** (`GZ2_TREE`, `GZ2_CONDITIONS`, `GZ2_GRADED_QUESTIONS`, `vote_column`) and **`src/galaxy_jepa/probing/schemes.py`** (`FeatureSpec`, `full_tree_scheme()`, `eligible_ids()`). Galaxy Zoo 2 is a conditional DAG with 11 tasks and 37 answers (`t01_smooth_or_features_a01_smooth` … `t11_arms_number_a37_cant_tell`; note `a35` does not exist and `a11_just_noticeable`, `a16_completely_round`, `a17_in_between`, `a18_cigar_shaped`, `a36_more_than_4`, `a38_dust_lane` are the exact catalogue stems).

**Empirical controllability tiers** (grounded in `docs/exp_v1/c4_lejepa_d4_trajectory.json` ep 4.0 `mean_b11` on `34,828` `probe_test` galaxies, plus Almagest structural findings in `docs/almagest/a1_axes_table.md`, `docs/axes/a_report.md`, and `docs/axes/b_report.md`):

| Tier & v1 Policy | Internal field(s) & exact probe family | Grounded evidence (`c4_lejepa_d4` `mean_b11` & Almagest) |
|---|---|---|
| **Tier 1 — Enabled in v1** (high-signal verified on C4) | `appearance` (`t01`, binary), `edge_on` (`t02`, binary), `roundness` (`t07`, 1-D cumulative-logit ordinal), `odd_feature` (`t06`, binary), `spiral` (`t04`, binary), `bar` (`t03`, binary); physical (`measures.npz`, Ridge): `inclination_deg` (`Simard disc inclination`, gated $(B/T)_r \le 0.9$), `concentration` (`R90/R50`), `g_minus_r` (`k-corrected z=0`), `bulge_to_total` (`Simard B/T r`), `gini` (`statmorph gini`) | C4 `mean_b11` test scores: `t01 = 0.9409`, `t02 = 0.9487`, `t07 = 0.9575` (`MOSTLY ONE AXIS` `0.834` cleaned, 10/10 deciles), `t06 = 0.9016`, `t04 = 0.8515`, `t03 = 0.8039`; partial $\rho$: `inclination = 0.9156`, `R90/R50 = 0.9131`, `g-r = 0.9043`, `B/T r = 0.8599`, `gini = 0.8555` |
| **Tier 2 — M0-gated** (moderate or multi-dimensional) | `bulge_prominence` (`t05`, **multinomial softmax — NOT 1-D ordinal**), `arm_winding` (`t10`, 1-D ordinal gated to resolved spirals), `merger` (`t08_a24_merger`, binary), plus SDSS `expAB_r`/`deVAB_r`/`fracDeV_r`/`log sSFR` | `axes_a_ordinal.py` found `t05` is `SEVERAL` (`0.668` cleaned; `dominant − obvious` correlates `-0.19` with ordinal score & `0.06` with `B/T`, so route continuous bulge edits to `Simard B/T r`); C4 `t10_a28 = 0.6873` (`MOSTLY ONE AXIS` `0.902`, visibility deciles 6, 8–10); C4 `t08_a24_merger = 0.7296` |
| **Tier 3 — Disabled / deferred in v1** (noise / proxy / low power) | `arm_count` (`t11`, **multinomial only if ever enabled**), `edge_on_bulge_shape` (`t09`), other `odd_type` subtypes (`t08` ring/lens/disturbed/irregular/dust_lane), `statmorph asymmetry`, `log M*`, `Simard Re/Rd/n` | On A1: `t11` `a33_3` & `a36_>4` = `NOISE`, `a31_1` & `a34_4` = `PROXY` (68% votes = `2`, `a37_cant_tell` confound, cleaned contrasts `|r| ≤ 0.20`); `t09_a26_boxy` = `NOISE`; C4 `statmorph asymmetry` partial $\rho = 0.5840$; `log M*`/`Re`/`Rd`/`n` cleaned $R^2$ `0.03–0.06`. Keep disabled in v1 until C4’s full-37 audit clears noise/proxy bars |
| **Observation nuisances (`S.NUIS`)** | `petroRad_r`, `modelMag_r`, `snr_r`, `psfWidth_r`, `specz` | Cleaned via `almagest_spiral.py`’s 20-column rank/normal-score ridge `S.Cleaner`; kept strictly separate from morphology targets and soft-preserved (`J_nuis Δz ≈ 0`) during edits |

Important semantics:

- `appearance=smooth` is not an exact physical elliptical class. Treat “elliptical” as a conservative synonym for smooth-looking, and explain the approximation; similarly, do not equate non-spiral features with an S0 galaxy without additional data.
- `edge_on=no` is not equivalent to face-on; use C4’s Tier-1 `Simard disc inclination` (`0.9156` partial $\rho$) to distinguish face-on from moderately inclined discs.
- A bar can physically exist in an edge-on system but cannot be reliably constrained by the GZ2 visible-bar branch. “Edge-on and barred” is therefore an observability conflict in `Realistic` mode (though selectable as a counterfactual target in `Explore / Extreme` mode).
- `bulge_prominence` (`t05`) is empirically multi-dimensional (use multinomial softmax for categories and `Simard B/T r` for continuous bulge sliders). `arm_count` (`t11`) is deferred in v1 and must never be extrapolated as a 1-D ordinal axis to 5, 6, or 7 arms.
- An `odd_type` such as merger is a visual label, not proof of a dynamical interaction.
- Displayed RGB colour depends on the fixed-scale Lupton/asinh rendering of calibrated `(g, r, i)` nanomaggies (`generator_brief.md` §5); calibrate and disclose the mapping from rest-frame `g_minus_r` ($z = 0$) to rendered display appearance.

### 3.2 Registry specification for measured properties

Enable each Tier-1/Tier-2 property from `runs/almagest/axes_phys/b/measures.npz` (`artifacts/axes_b.py`) via a single versioned registry entry containing: `id`, `probe_family` (`binary_logit`, `ordinal_cumlogit`, `multinomial_softmax`, `ridge_continuous`), `units`, `allowed_values` or empirical quantile range (plus extended extrapolation range for `Explore / Extreme` mode), applicability conditions (e.g. `(B/T)_r ≤ 0.9` for `Simard disc inclination`), synonyms, encoder/probe checkpoint hashes, `S.Cleaner` nuisance transform ID, calibration metrics, valid split size, availability flag, and version. Do not infer redshift, stellar mass, metallicity, star-formation rate, or separate component colours solely from the language model.

### 3.3 Raw-only vote invariant, reach gating, and uncertainty

- **Raw-only structural invariant (`metadata.py:157-188`, `_DISQUALIFIED_VOTE_VARIANTS`):** In Galaxy-JEPA, **`_debiased` and `_flag` GZ2 columns are structurally banned** because redshift debiasing injects `specz` into the target and corrupts nuisance-controlled geometry. `probe_v2` stores ONLY raw `_fraction`, `_weighted_fraction`, and `_count` for all 11 tasks / 37 answers.
- **Reach-gating hazard (`schemes.py:131-146`):** GZ2 encodes unreached branch questions as **literal `0.0`** (e.g. `51.6%` of `probe_v2` has `t09_..._fraction = 0.0` meaning unasked). Reach filtering **must** sum all answer counts for the question (`spec.reach_count_cols()`), never a single answer’s `count_col` (which silently discards `72.6%–87.2%` of valid negatives).
- **Per-task reach thresholds (grounded in `probe_v2` vote distributions):** Median question vote counts in `probe_v2` are only **`4`** (`t10`, `t11`) and **`6`** (`t05`) versus **`32`** (`t07`) (`docs/axes/a_report.md`), and `a1_spiral_report.md` documents the R2 reach mixture (`reach < 6` diverges from `reach ≥ 6`). A flat `≥ 10` vote threshold discards >50% of `t05`/`t10`/`t11`; use **per-task reach floors** calibrated on `probe_train` + `is_val` and stratify reporting by reach.

Use a masked, weighted objective for conditional morphology probes:

$$L_{\text{probe}}=\frac{\sum_{ij}m_{ij}w_{ij}\,\mathrm{CE}(q_{ij},p_j(z_i))}{\sum_{ij}m_{ij}w_{ij}+\varepsilon}.$$

Here $m_{ij}$ denotes eligible and reach-verified tasks (`spec.reach_count_cols() >= min_reach_j`), and $w_{ij}$ is a bounded reliability weight. Do not confuse the product of conditional path probabilities with a conditional attribute probability. Calibrate probe predictions (temperature scaling / isotonic or Platt) on the independent validation slice (`probe_train:is_val`) [8]. Ambiguous examples train abstention and probabilistic targets rather than being forced into definite claims.

---

## 4. Canonical morphology programming language (DSL)

### 4.1 Design principles

Use JSON as the interchange format and integer-coded tensors internally. The parser should output intent, requested constraints and ambiguity/unsupported flags; the deterministic layer resolves dependencies, numeric units, current-state references and feasibility. An absent field means unspecified. An inapplicable field is determined by the semantic validator. An unknown field means insufficient evidence. These states are distinct from a requested negative value (`bar=absent`).

A typed proposal (implement as JSON Schema + runtime checks in Python and TypeScript):

```ts
type Intent = 'generate' | 'edit' | 'resample' | 'undo' | 'redo' | 'clarify' | 'unsupported';
type Op = 'set' | 'increase' | 'decrease' | 'multiply' | 'preserve' | 'allow' | 'unset';
type Strength = 'slight' | 'normal' | 'strong' | 'extreme' | 'absurd';
type PriorRegime = 'realistic' | 'extrapolative' | 'unrestricted';
type Field = string; // compile to registry enum; never accept arbitrary executable strings
interface Constraint {
  field: Field;
  op: Op;
  value?: string | number;  // required for set; optional signed target/delta for numeric increase/decrease
  delta?: number;           // explicit signed numeric step (e.g. +15 deg, +0.2 B/T, ×10 scale)
  unit?: string;            // only for registered numeric units (deg, ratio, mag, factor, count)
  amount?: Strength;        // relative operations when no explicit numeric delta is given
  priority?: 'required' | 'preferred';
  extrapolative?: boolean;  // true when value/amount intentionally exceeds observed SDSS quantiles
}
interface MorphologyProgram {
  schema_version: '1.1';
  intent: Intent;
  constraints: Constraint[];
  prior_strength?: number;  // continuous λ >= 0 (maps smoothly across realistic -> extrapolative -> unrestricted)
  prior_regime?: PriorRegime;
  preservation_strength?: number; // independent β >= 0; unrestricted prior does NOT disable preservation
  noise_policy: 'keep' | 'resample' | 'default';
  context_id?: string;      // validated by runtime; not generated arbitrary state identifier
  issues: Array<{
    code:
      | 'observationally_unusual'
      | 'physically_implausible'
      | 'unsupported_operation'
      | 'incompatible_constraints'
      | 'numerically_unsafe'
      | string;
    field?: Field;
    span?: string;
  }>;
}
```

For the concrete implementation, generate the allowed field/value and op combinations from the registry and use `additionalProperties: false`, binding every field to its exact `c4_lejepa_d4` probe family (`binary_logit`, `ordinal_cumlogit`, `multinomial_softmax`, `ridge_continuous`), `S.Cleaner` nuisance transform ID, and quantile table. Limit prompt length (initially 96 tokens, fail gracefully if exceeded), array length (initially 16 constraints), issue length and hard numerical safety bounds. **Crucially, do not silently clamp extrapolative instructions** (*“give this galaxy twelve spiral arms”*, *“make the central bulge ten times larger”*, *“make the arms ridiculously tightly wound”*, *“give it three concentric rings”*, *“halfway between an elliptical and a spiral”*, *“bar extending beyond the disc”*) down to observational Galaxy Zoo ranges. Instead, classify every non-standard request cleanly into five distinct categories:
1. **`observationally_unusual`** (rare in SDSS, allowed with warning in `Realistic`, unrestricted in `Extrapolative`/`Unrestricted`);
2. **`physically_implausible`** (allowed whenever the representation or procedural/hybrid backend can render it — **physical implausibility alone never blocks generation!**);
3. **`unsupported_operation`** (no probe, procedural parameter, or renderer mechanism exists yet — disclose honestly rather than fabricating a mapping);
4. **`incompatible_constraints`** (logical/mathematical contradiction such as simultaneously `bar=present` and `bar=absent`);
5. **`numerically_unsafe`** (non-finite / overflow / negative-variance request — always rejected safely).

Separate **hard-preserved** constraints (user-explicit `preserve` or `set`) from **soft-preserved** carry-over attributes (`preferred`) across multi-turn edits so sequential edits do not over-constrain the solver into infeasibility. Support deterministic self-corrections (*“two — no, three”*) and explicit `preserve` independently of the prior knob $\lambda$ — a user must be able to make one feature completely absurd ($\lambda \to 0$) while preserving everything else ($\beta > 0$). No arbitrary code or shader generation, tool calls or shell instructions are accepted through the DSL.

### 4.2 Example programs

Input: *“A barred spiral with two tightly wound arms and a small central bulge.”*

```json
{
  "schema_version": "1.0",
  "intent": "generate",
  "constraints": [
    {"field": "bar", "op": "set", "value": "present"},
    {"field": "spiral", "op": "set", "value": "present"},
    {"field": "arm_count", "op": "set", "value": "2"},
    {"field": "arm_winding", "op": "set", "value": "tight"},
    {"field": "bulge_prominence", "op": "set", "value": "noticeable"}
  ],
  "noise_policy": "default",
  "issues": []
}
```

The compiler adds `appearance=features` and `edge_on=no` as **inferred applicability constraints**. It must expose inferred constraints separately from the user's explicit statements. Do not have the neural parser silently inject them.

Input: *“Make the arms looser but keep the bar unchanged.”*

```json
{
  "schema_version": "1.0",
  "intent": "edit",
  "constraints": [
    {"field": "arm_winding", "op": "increase", "amount": "normal"},
    {"field": "bar", "op": "preserve"}
  ],
  "noise_policy": "keep",
  "issues": []
}
```

`arm_winding` order is tight → medium → loose; “tighter” decreases in this ordering. This is a **visible morphology convention**, not a physical measurement of pitch angle. If a physical pitch-angle field is later added, its ordering and units require separate validation.

Input: *“Exactly six arms, viewed edge-on.”* → flag both exact count outside the ontology and visibility conflict; do not silently map six to `5_plus` or force a face-on image. Offer “more than four visible arms, not edge-on” as an explicit alternative. Input: *“another like this”* → `resample` with no target changes, retain explicit constraints, sample a new compatible embedding/noise depending on application policy. Distinguish `resample_noise` from resampling the latent in the UI if needed.

### 4.3 Compilation phases

1. Parse input and extract structured intent; attach calibrated per-field confidence and source spans if supported. Reject low-confidence critical fields.
2. Validate schema, types, units and cardinality. Normalise synonyms through the registry.
3. Resolve relative operations against the current state. If no state exists, ask for an absolute target rather than guess. For numeric fields propose quantile-space shifts 0.1 / 0.2 / 0.35 for slight / normal / strong, then calibrate on held-out edits; for ordinal fields move one category by default, bounded at the endpoints.
4. Apply applicability closure using the GZ2 branch DAG. Distinguish implied, contradicted, unobserved and merely unspecified fields. Do not override explicit conflicting user constraints silently.
5. For `generate`, unspecified applicable attributes remain stochastic. For `edit`, default to preserving other applicable, trustworthy attributes and noise unless the user opts out. If a parent change invalidates a child, drop child preservation with an explicit explanation; do not keep spiral arm count when the user removes the spiral.
6. Return a resolved program with status `ok`, `clarification_required`, `unsupported` or `infeasible`. Execute only validated `ok` programs. Latent infeasibility can still be discovered later.
7. Maintain history as structured state snapshots, not raw dialogue transcripts. Undo restores the embedding, seed and constraint state rather than solving an inverse edit.

---
## 5. Training the language controller

### 5.1 Baseline ladder

| ID | Model | Role |
|---|---|---|
| L0 | Deterministic grammar, regex, synonym lexicon | Establish how far rules alone go; exact numeric/unit parsing (`+15 deg`, `×10`, `12 arms`) and reliable simple commands |
| L1 | Word/subword embedding + pooled MLP or small recurrent model | Cheap learned intent and attribute extraction baseline |
| **L2** | **4-layer encoder, width 192, 4 heads, FFN 768, vocab 2048 + per-field query cross-attention** | **~2.2M parameters (`~4.4 MB` FP16 / `~2.2 MB` INT8); recommended default browser candidate** |
| L3 | 6-layer encoder, width 288, 6 heads, FFN 1152, vocab 4096 | ~7.2M backbone parameters plus heads; capacity ablation |
| L4 | 4-layer encoder + 4-layer decoder, width 256, vocab 4096, tied output embedding | ~8.4M parameters; constrained program decoding if ordered compound edits require it |
| L5 | Quantised/fine-tuned small pretrained LM (e.g. SmolLM2-135M) | Upper-capacity language generalisation comparator; not default runtime |

Parameter estimates use dense Transformer blocks, learned token embeddings, shared embedding/output weights for L4, and omit small biases, normalisation and task heads. For an encoder layer with width $d$ and FFN width $4d$, the dominant count is $4d^2+8d^2=12d^2$. L3 therefore has $6\cdot12\cdot288^2 +4096\cdot288=7,151,616$ dominant weights. Positional embeddings and heads make the exact model somewhat larger. For L4, each decoder block adds approximately $4d^2$ cross-attention weights; the total with tied token weights is approximately $4\cdot12d^2+4\cdot16d^2+4096d=8,388,608$. Print the actual trainable/total counts at startup.

L2/L3 are not autoregressive text generators. They are specialised **non-autoregressive** language-understanding models, which 2024–2026 structured-generation literature strongly validates as the right browser architecture:
- **Constrained decoding’s scale-dependent semantic gap:** Modern grammar engines such as **XGrammar** [35] and **XGrammar-2** [36] (splitting context-independent prechecked tokens from context-dependent runtime masks for `<6%` overhead) drive JSON schema validity to `100%` on tiny LLMs (`0.6B–4B`), **but Chavan (2026) [37] shows constrained decoding only rescues formatting/type errors ("CD-rescuable") while failing on instruction-semantic errors ("CD-resistant")** — forcing an under-powered decoder through a grammar still outputs *syntactically valid garbage*.
- **In-browser WebGPU token-loop penalty:** Song et al. (2026) [38] show that autoregressive in-browser LLM inference suffers severe per-token CPU↔GPU IPC and synchronous readback bottlenecks unless the entire loop stays GPU-resident (`3.5–8.6×` speedup over baseline WebLLM). A **single-forward-pass non-AR `L2` (~2.2M) encoder** avoids the token loop and KV cache altogether (one dispatch, zero per-token readback)!
- Reserve **L4** (with XGrammar-style precomputed context-independent masks [35] and a GPU-resident decoding loop [38]) strictly as an ablation if ordered compound programs require sequence decoding, and always judge it by **semantic exact-match** (catching CD-resistant errors), never schema validity alone. PICARD [5] remains historical precedent for incremental constrained decoding.

A pretrained baseline is useful to distinguish data limitations from capacity limitations; TinyStories [3] establishes that restricted-domain synthetic language can support very small LMs, not that those models automatically understand astronomy. SmolLM2 [4] is useful as a compact general-purpose family, with different training objectives and substantially larger capacity. Distillation is optional [11].

### 5.2 Recommended encoder implementation

- Train a deterministic 2k–4k subword vocabulary on training prompts only. Reserve `[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`, `[STATE]`, field/state markers and explicit numeric boundaries. Preserve case-insensitive units and digit spans via a deterministic preprocessing layer. Test British and American spelling, punctuation, hyphens, plural forms and typos.
- Input sequence: `[CLS] [TEXT] <prompt> [SEP] [STATE] <compact structured previous state>`. Do not serialize the high-dimensional embedding into text. Bound state and input independently; do not truncate a constraint silently. For the first model use absolute and relative positional representations only if the export backend supports them; learned positions are simplest.
- Six pre-norm Transformer blocks, six attention heads of dimension 48, GELU, optional dropout 0.1 during training, learned positions up to 128 total tokens. Use explicit padding masks. No causal masking is required for the encoder.
- **Use per-field learned query cross-attention pooling over token states as the default in L2/L3** (not merely an optional fallback): attending per field over token states is critical for compound negation scope (*“not a barred spiral”*), multi-attribute binding, and extrapolative modifiers (*“ridiculously tightly wound”*, *“ten times larger bulge”*). Parallel heads: global intent, prior regime / extrapolation flag, noise policy, field presence, per-field operation, per-field value distribution, degree (`slight`/`normal`/`strong`/`extreme`/`absurd`), priority, and the 5-way issue classifier. Use a deterministic numeric/unit extractor for explicit quantities (`12 arms`, `10×`, `+20 deg`, `halfway between`).
- Use deterministic extraction of typed state IDs and target spans. The model predicts `undo`/`redo` intent but application state restoration is not neural.
- If multiple simultaneous operations on a field are essential, use an explicit ambiguity output in v1; do not hide conflict by choosing whichever classifier logit is larger. A later sequence decoder can express ordered compound operations.

Training objective (mask missing operations and values):

$$L = \lambda_I L_I+\lambda_N L_N+\lambda_F L_F+\lambda_O L_O+\lambda_V L_V+\lambda_S L_S+\lambda_A L_A.$$

Intent and categorical heads use cross-entropy; presence can use BCE or categorical none/present; ordinal strength uses CE or ordinal loss; ambiguity/unsupported uses calibrated BCE/CE. Normalise each component by the number of applicable targets. Starting weights can all be 1, adjusted based on validation errors and rare-class coverage. Do not let abundant absent attributes dominate supervision. Include negative examples whose correct output is to decline or clarify, not a partially fabricated program.

Proposed starting hyperparameters: AdamW, LR $3\times10^{-4}$, weight decay 0.01, batch size 128–512 depending on hardware, gradient clipping 1.0, 5% warmup, cosine decay, 5–20 epochs with validation-based early stopping. Report actual tokens, updates and compute, not just epochs. Evaluate at least three seeds for the selected neural model. Tune only on validation. Use mixed precision if supported; export stable FP32 and quantised variants after selection.

For a decoder experiment, use compact canonical field/operation tokens rather than verbose JSON. Mask invalid next tokens according to a finite-state grammar or typed parser; generate a short program, then serialize with deterministic code. The neural decoder still cannot guarantee semantic consistency; use the same post-validator. Count every decoding step and measure latency including tokenization.

### 5.3 Generate the dataset from programs, not from unconstrained captions

Construct two distinct corpora:

**A. Language-only semantic parsing.** Sample valid or deliberately invalid DSL programs from the ontology; generate multiple natural utterances with those exact meanings. These need no paired image. Include rare combinations independently of image frequency so parser correctness is not confounded with morphology distribution.

**B. Grounded morphology descriptions.** For real image/embedding rows, sample only adequately supported properties and produce partial descriptions; store object ID, image hash, source labels, reliability, program, utterance, template family and split. These support end-to-end grounding and sampler training. The existing project may contain many pretraining images but only a subset has appropriate GZ2 labels; do not assume all images have reliable labels or equate reported dataset sizes with the official GZ2 catalogue count.

Suggested staged corpus sizes (engineering proposal, not a required scale):

| Corpus | Initial scale | Purpose |
|---|---:|---|
| Grammar/template generation | 100k–300k unique utterances | Core compositional syntax |
| Filtered teacher paraphrases | 25k–100k | Linguistic diversity, unusual syntax |
| Edit/context examples | 50k–150k | Relative edits, state references, preservation |
| Invalid/ambiguous examples | 15–25% of total | Negation/conflict/unsupported/abstention |
| Handwritten challenge prompts | 500–1500 | Independent human-language evaluation |

Start at the lower end, measure learning curves, scale only if generalisation improves. Synthetic example counts are not an estimate of independently observed astronomical samples.

Example generator:

```python
program = sample_program(registry, split_policy, rng)
state = sample_context(program, rng)  # valid or deliberately invalid
text = render_program(program, state, template_family, rng)
expected = canonicalise(program, state, registry)
assert validate_expected(expected)
write_example(text, state, expected, provenance={...})
```

Diversity dimensions: synonym substitution; reordering of clauses; conjunction; negation scope (“not barred”, “not too tightly wound”); optional hedges (“perhaps”, “roughly”); relative commands; implicit state references; explicit preservation; correction (“two — no, three arms”); short telegraphic queries; misspellings; deliberate out-of-domain prompts; logical contradictions; unsupported precise measurements.

Teacher paraphrase workflow, inspired by Self-Instruct [6]: provide the canonical program and allowed vocabulary, instruct the teacher to preserve the semantics exactly, produce several paraphrases with different syntax, and forbid adding any new morphology. Check the output independently with rule-based checks where possible, a separate semantic validator or teacher pass for difficult cases, and human spot audits stratified by operation. Keep the original program as ground truth; never relabel a teacher-added attribute as though it were an observed catalogue fact. Record model version, prompt template, filtering reasons and data licence/terms before distributing generated corpora. Do not use test utterances as examples for teachers.

### 5.4 Example training records

```jsonl
{"text":"a two-armed spiral without a bar","state":null,"target":{"intent":"generate","constraints":[{"field":"spiral","op":"set","value":"present"},{"field":"arm_count","op":"set","value":"2"},{"field":"bar","op":"set","value":"absent"}],"noise_policy":"default"},"source":"template:negation_01"}
{"text":"make its arms a little tighter, leave the bulge alone","state":{"arm_winding":"loose","bulge_prominence":"obvious","spiral":"present"},"target":{"intent":"edit","constraints":[{"field":"arm_winding","op":"decrease","amount":"slight"},{"field":"bulge_prominence","op":"preserve"}],"noise_policy":"keep"},"source":"template:edit_07"}
{"text":"a blue galaxy with a red bulge and an exact stellar mass","state":null,"target":{"intent":"unsupported","issues":[{"code":"unsupported_component_colour"},{"code":"unsupported_stellar_mass"}]},"source":"template:unsupported_03"}
```

These are abbreviated storage examples, not full validated runtime programs; the loader adds the schema version and canonical empty fields. In the third record, blue colour is not executed as a partial generation without user approval. For unsupported or partially supported prompts, the renderer may ask whether to proceed with only supported clauses.

### 5.5 Split discipline and leakage

Maintain independent split axes:

1. **Astronomical objects**: split by stable physical object ID before augmentation, captions or embedding export; group overlapping/repeated images and near duplicates. Respect the existing held-out test set. For a strictly unseen-object test, ensure the encoder pretraining exposure is documented; SSL exposure and supervised label exposure are distinct.
2. **Language templates**: hold out entire template families, paraphrase styles and common combinations, not merely strings. Near-duplicate detection across splits must happen before training. Reserve independent human-written prompts untouched by synthetic teacher generation.
3. **Combinations**: reserve a compositional test suite of supported multi-attribute combinations absent from parsing training but plausible in the image distribution. Separate logically valid combinations from rare or out-of-distribution cases.
4. **Controller/index/probes**: fit probe calibration, priors, covariance, retrieval index, projection dimensions and tuning on permitted train/calibration data. Do not include test vectors in a deployment retrieval bank used for evaluation.
5. **End-to-end**: freeze versions and select checkpoints on validation before running the final text and image evaluation. All comparisons use the same data and preprocessing contracts.

If existing checkpoints violate one of these boundaries, disclose that limitation rather than claim a clean held-out evaluation. Never silently alter the original split to make a new result look better.

---

## 6. Mapping the program into the Galaxy-JEPA latent space

### 6.1 Freeze and version the representation (pinned to `c4_lejepa_d4`)

Freeze **`runs/exp_v1/c4_lejepa_d4/encoder.pt`** (`config_hash = 395b5e8c075dc8e1...`) and extract **`mean_b11`** via **`model.encode(x) = model.layer_tokens(x)[-2].mean(dim=1)`** (unweighted mean of all `256` tokens from 0-indexed block 10 / 1-indexed block 11, **pre-`model.norm`**, **`384`-d float32** — identical to `generator_brief.md` §2 & §5). Do **not** tap `model.run_tokens()` (block 12 post-`norm`) or the `256`-d SIGReg projector. Export embeddings with object IDs, split, encoder SHA-256, and normalisation hash (`246d8de6ba9a`).

LeJEPA regularises its `256`-d projector output towards an isotropic Gaussian via SIGReg [2]. That does **not** certify that the `384`-d pre-norm `mean_b11` space is isotropic, Gaussian, or globally extrapolative. Estimate full `384 × 384` covariance, singular spectrum, marginal tails, and branch-conditional $k$-NN distances empirically on `probe_train` (`39,997` objects).

### 6.2 Calibrated probe model

Match each field’s probe head to its verified geometry (`artifacts/axes_a_ordinal.py`, `artifacts/axes_b.py`):
- **Binary GZ2 tasks** (`t01`, `t02`, `t03`, `t04`, `t06`, `t08_a24`): calibrated logistic `sigmoid((w·z + b) / T)`
- **Verified 1-D ordinal GZ2 tasks** (`t07_rounded`, `t10_arms_winding` gated to resolved spirals): calibrated cumulative-logit ordinal model
- **Multi-dimensional categorical GZ2 tasks** (`t05_bulge_prominence`, and `t11_arms_number` if ever enabled): calibrated multinomial softmax `softmax((W z + b) / T)`
- **Continuous physical targets** (`Simard disc inclination`, `Simard B/T r`, `concentration R90/R50`, `g-r k-corrected z=0`, `statmorph gini`): `RidgeCV` with held-out residual uncertainty and quantile calibration.

Fit temperature $T_j$ and calibration curves on `probe_train:is_val`. Good AUC measures ranking, not calibration or out-of-distribution monotonicity — **never assume extrapolating a categorical probe’s logits linearly equals extrapolating a physical quantity** (especially beyond labelled GZ2 categories).

### 6.3 Full `384`-d covariance-aware geometry (no lossy PCA truncation)

In `384`-d, **do not truncate embeddings via PCA in the default controller**: Almagest (`docs/almagest/a1_axes_table.md`) showed that even an 80-D PCA basis retains `94–100%` of $\Sigma w$ while losing up to **`43%` of discriminative filter $w$** (`0.57–0.92` retention). Instead, estimate the full `384 × 384` train mean $\mu$ and shrinkage covariance $\Sigma_\lambda = (1-\lambda_s)\Sigma + \lambda_s\tau I$ ($\tau = \operatorname{tr}(\Sigma)/384$, only **`590 KB` FP32**!) and work in full `384`-d whitened coordinates:

$$u = \Sigma_\lambda^{-1/2}(z - \mu),\qquad z = \mu + \Sigma_\lambda^{1/2} u.$$

Notice a clean geometric unification with `generator_brief.md` §6: a minimum-norm step in whitened coordinates $u$ along a probe gradient maps back to $\Delta z \propto \Sigma_\lambda w$ — the **exact Haufe forward pattern $\Sigma w$** proven on-manifold in `artifacts/almagest_spiral.py` (`cos(chord, Σw) = 0.992` vs `cos(chord, w) = 0.058`)! (Keep PCA strictly as an optional compression ablation for the browser prototype bank, never as silent truncation of $z$.)

Use $R_{\rm mahal}(z) = \|u\|_2^2$ together with branch-conditional $k$-NN distance $R_{\rm knn}(z)$ as a **soft, adjustable plausibility prior** $R(z)$ and live telemetry score — never a hidden hard wall when the user requests extrapolation.

### 6.4 New generation: retrieval before fancy latent modelling

Baseline G0: retrieve compatible training embeddings (`probe_train` or stratified `pretrain_v2` prototype bank; `10k × 384` FP16 = **`7.68 MB`**), then sample one from the candidate set. Check image novelty and disclose retrieval seeding.

Baseline G1: retrieve a seed (or blend two anchors for class-interpolation requests like *“halfway between an elliptical and a spiral”*), then optimise or perturb in whitened coordinates under the user’s chosen prior strength $\lambda$.

Research G2: fit a conditional sampler $q_\eta(z \mid a, m)$ (mixture density network, conditional GMM, or tiny flow-map sampler in `384`-d) trained with random attribute masks on `probe_train`, ensuring unspecified attributes remain genuinely stochastic across seeds.

### 6.5 Editing & unrestricted exploration: adjustable-prior constrained inverse problem

For source embedding $z_0$, target set $S$, preservation set $P$ (splitting **hard-preserved** explicit attributes from **soft-preserved** carry-over attributes, plus the **`S.Cleaner` 5-nuisance subspace** $J_{\rm nuis}\Delta z \approx 0$ so edits do not cheat via size/magnitude/PSF shifts), solve in full `384`-d whitened coordinates $u$:

$$\min_{u}\;\underbrace{\sum_{j\in S} w_j \ell_j(p_j(z(u)), y_j)}_{\mathcal L_{\rm target}(z)}
+ \beta \underbrace{\sum_{j\in P} v_j d_j(p_j(z(u)), p_j(z_0))}_{\mathcal L_{\rm preserve}(z)}
+ \lambda\, R(z(u))
+ \rho \|u - u_0\|_2^2,$$

where the **empirical prior weight $\lambda \ge 0$** and the **source-preservation weight $\beta \ge 0$** are **independent, continuously user-controllable parameters**:

- **Realistic regime (high $\lambda$, default for observational benchmarks):** strong empirical prior $R(z)$ + tight trust radius $\|u - u_0\| \le \delta_{\rm real}$, favouring SDSS-like galaxies inside local $k$-NN support.
- **Extrapolative regime (moderate $\lambda$):** relaxed prior + wider trust radius, allowing rare morphologies, unusual multi-attribute combinations, and extended semantic traversal (`1σ → 3σ`).
- **Unrestricted regime ($\lambda \to 0$, minimal empirical prior):** disables hard $k$-NN clamping and allows deliberately absurd or physically implausible configurations (`±6σ`, extreme multi-attribute pushes, counterfactual combos) bounded only by a numerical safety cap ($\|u\| \le R_{\max}$, finite values). Crucially, **reducing $\lambda \to 0$ never automatically reduces $\beta$**: a user can make one attribute completely absurd while keeping $\beta$ high to preserve everything else!

For linear probes with $m \ll 384$ active constraints, the dual-space quadratic solve is an **$m \times m$ Cholesky** (microseconds in JS/WASM, no explicit inverse!):

$$\Delta u = A^\top (A A^\top + \rho W^{-1})^{-1} b \quad\Longrightarrow\quad \Delta z = \Sigma_\lambda^{1/2} \Delta u.$$

For multinomial tasks (`t05_bulge_prominence`), use calibrated softmax NLL + KL preservation via convex projected Newton/L-BFGS (or gauge-fixed log-odds rows $(w_y - w_k)^\top \Delta z$). Follow with 10–30 bounded projected-gradient steps when nonlinear probes or soft $k$-NN regularisation are active. Report singular values, residual constraint violations, preservation trade-offs, $k$-NN distance percentile, and Mahalanobis radius explicitly.

### 6.6 Acceptance, extrapolation telemetry, and reporting

- **In `Realistic` mode:** require categorical confidence thresholds, target tolerances, preservation tolerances, and calibrated local $k$-NN support before accepting; if infeasible, keep the previous state and offer supported alternatives or switching to `Extrapolative` / `Unrestricted` mode.
- **In `Extrapolative` / `Unrestricted` mode:** accept any numerically finite state that progresses toward the requested edit, clearly displaying live telemetry (`prior_regime`, $\lambda$, $\beta$, $k$-NN distance percentile, Mahalanobis radius, `"EXTRAPOLATION / EXTREME"` badge, before/after probe readings, and saturation warnings when classifier logits saturate!).

### 6.7 Research track: systematic latent extrapolation audit

Before assuming that `c4_lejepa_d4` can extrapolate beyond its SDSS training range (e.g. whether an arm-count or winding axis learned from `1–5` arms yields coherent `10`- or `20`-arm galaxies, or breaks down into ring/noise artefacts), run a dedicated extrapolation study comparing:
1. Linear semantic vector extrapolation (`w` vs Haufe `Σw` vs `S.Cleaner`-cleaned `Σw`) from `0σ → 1σ → 2σ → 4σ → 6σ`;
2. Adaptive state-dependent steering fields (§8.3) and nonlinear Almagest `γ(d)` trajectories;
3. Continuous class interpolation (e.g. smooth elliptical $\leftrightarrow$ barred spiral);
4. Simultaneous combinations of independently extreme attributes (`z_0 + Σ α_i q_i`);
5. Monotonicity breakdown curves: measure where independent `statmorph` / `supervised_vit_s16` / visual coherence metrics remain monotonic vs where they saturate, entangle, or collapse — establishing empirically which extreme controls pure LeJEPA latent traversal handles and which require the **procedural / hybrid representations in §9A**.

---

## 7. Image generator integration and verification

The language system depends only on the stable native-`256²` conditional generator interface pinned in [`docs/spec/generator_brief.md`](generator_brief.md) (§4 & §8):

$$\hat{x}=G_\theta(e,z;N),\qquad N \in \{1, 2, 4\}.$$

**Canonical time convention (matching `generator_brief.md` §4):** **noise at $t = 1$, data at $t = 0$** ($y_t = (1-t)x + t e$, $d = e - x$). For a SoFlow-style solution flow map $f_\theta(y, t, s, z) = y + (s - t) U_\theta(y, t, s, z)$, one-step generation corresponds to $\hat{x} = f_\theta(e, 1, 0, z) = e - U_\theta(e, 1, 0, z)$ (unclamped velocity step in `stamps.f16` space); 2-NFE and 4-NFE compose maps through intermediate times $1 \to \dots \to 0$. MeanFlow [9] and Improved MeanFlow [24] learn average velocity; SoFlow [10] combines diagonal flow matching and guarded finite-difference solution consistency. Follow `generator_brief.md`’s exact time convention everywhere and apply the appropriate sign flip when adapting papers written with $t = 0$ noise.

### 7.1 Fixed-noise editing

Store initial noise $e$ or an exact reproducible noise seed and algorithm version. Generate $x_0 = G(e, z_0)$ and edit $x_1 = G(e, z_1)$ using the same noise $e$. Because `c4_lejepa_d4` is trained with per-view $D_4$ invariance (`view_d4=True`), $e$ also breaks rotational symmetry and pins orientation during fixed-seed sweeps. Keeping $e$ fixed reduces stochastic drift but does not guarantee pixel identity or preservation of companions, spiral phase, or fine structure; validate actual image changes. Separate new latent sampling and noise resampling as explicit UI controls.

For an existing real image, $E_\psi(x)$ (`384`-d `mean_b11`) is globally pooled and $D_4$-invariant, so conditioning a random-noise generator on $E_\psi(x)$ yields a morphologically similar galaxy rather than an exact edit of the original. True reference-image editing requires spatial source conditioning (Track B, §8.4) or tested inversion. Label the UI accordingly.

### 7.2 Independent evaluation of generated morphology (non-circular repo evaluators)

Optional cycle diagnostic $E_\psi(G_\theta(e, z)) \approx z$ is useful but circular if used alone. Anchor independent evaluation in the repository’s existing non-circular evaluators (`generator_brief.md` §7):
- **`runs/exp_v1/phase2_pooling/supervised_vit_s16.pt`** (`0.8807` median binary GZ2 AUC, `0.9091` physical partial $\rho$; `384`-d `gmask25_b11` for named **Galaxy-FD / Galaxy-KID**), scoring both *paired anchor `m25`* and *size-free / image-measured `rpetro_circ`* masks;
- **`statmorph 0.7.3`** (`artifacts/axes_b_statmorph.py`) on inverted linear $r$-band nanomaggies ($F_r$, `0.396″/px`, `gain = 900 e-/nMgy`), directly comparable to the `20,000` real `probe_test` measurements in `runs/almagest/axes_phys/b/statmorph.jsonl`;
- **`axes_b.partial`** nuisance-controlled correlations (`S.NUIS` 5 covariates) plus `diffusion_smoke.md`’s outer-ring sky diagnostics.

**Crucial rule for extreme/extrapolated regimes:** Never evaluate intentional out-of-distribution (`Extrapolative` / `Unrestricted`) generations solely via Galaxy-FD/FID against real SDSS stamps — that penalises successfully synthesising extreme morphologies! Evaluate structural coherence, requested attribute monotonicity, preservation of unrelated attributes, numerical stability, and visual quality separately from observational realism.

---
## 8. Source-preserving editing and adaptive steering fields

### 8.1 Three different problems, not one

A generator conditioned on a new embedding can produce a galaxy with the requested properties, but this is not necessarily an edit of the same galaxy. Build and report three distinct operations:

| Mode | Inputs | Purpose | Expected preservation |
|---|---|---|---|
| Generation | seed, target z | Sample new galaxy | none |
| Seed-locked regeneration | old seed, edited z | Rapid exploration of generated examples | empirical only |
| Reference edit | original image, source/target attributes, edit strength | Alter existing generated or uploaded image | explicit objective and measured preservation |

A reference edit can still involve a complete neural forward pass. What matters is preservation of image identity and unchanged pixels/features, not whether a shader writes every output pixel. It may be faster to use local residual prediction for spatially local edits, but do not assume that bulge changes are always confined to a fixed mask.

### 8.2 Research precedents and boundaries

- **Steering Fields** (Facchiano, Lenssen, Schiele, Stammer, Galasso & Fischer, Sep 2026) [12] dynamically re-estimates steering directions at every noisy state along a flow trajectory (supporting simultaneous multi-concept induction/inhibition and mask-free, inversion-free structure-preserving editing). Direct motivation for an adaptive morphology-specific field, **not evidence that it is one-step or works on heavy-tailed astronomical stamps** — reproduce carefully and benchmark against our convex QP and FlowEdit baselines.
- **FlowEdit** (Kulikov et al., ICCV Best Student Paper) [13] constructs a direct, inversion-free, optimisation-free source-to-target ODE between distributions using a pretrained flow model. Adapt conditioning from text to `c4_lejepa_d4` embeddings; run as an offline multi-step teacher first.
- **FlowChef** (Patel et al., 2024) [39] provides **training-free, inversion-free, gradient-free** vector-field steering for Rectified Flows — handling classifier/probe guidance, linear inverse problems (directly relevant to our PSF/downscale consistency!), and editing without expensive backpropagation through the U-Net.
- **RF-Solver / RF-Edit** (Wang et al., 2024) [40] (high-order Taylor ODE solver + self-attention feature sharing) and **RF-Inversion** (Rout et al., 2024) [41] (LQR optimal-control stochastic rectified SDE) provide high-precision inversion-based reference baselines to compare against inversion-free FlowEdit/FlowChef on real SDSS galaxies.
- **Unsupervised internal bottleneck steering (`Asyrp` / `NoiseCLR` / `FluxSpace`):** **Asyrp** [42] proves frozen U-Net bottlenecks (`h-space`) form a linear semantic editing space; **NoiseCLR** [43] and **FluxSpace** [44] extend this via contrastive unsupervised discovery of orthogonal semantic directions in diffusion/rectified-flow transformers *without* labels. Directly valuable for our **unrestricted/extreme morphology sandbox** — discovering clean morphological sliders inside our generator’s `16 × 16` bottleneck *beyond* GZ2’s labelled taxonomy!
- **SDEdit** (Meng et al., 2021) [14] and **InstructPix2Pix** (Brooks et al., 2022/2023) [15] remain our partial-noise and paired-instruction student baselines. Keep structured edit codes and controlled counterfactual pairs (never unconstrained synthetic captions).

### 8.3 Track A: adaptive fields in the morphology embedding

A fixed probe direction is only a baseline. Define a regularised, state-dependent field for an edit target $a$ along edit-strength coordinate $\tau_{\rm edit}$ (distinct from flow-map times $(t, s)$):

$$\frac{dz}{d\tau_{\rm edit}}=F_\eta(z,z_0,a,\tau_{\rm edit},\lambda,\beta),\qquad z(0)=z_0.$$

Note an explicit complexity gate: in `384`-d with linear probes and global shrinkage covariance $\Sigma_\lambda$, the one-shot whitened QP in §6.5 is already strictly convex. Track A is adopted only if local branch-conditional covariance $\Sigma(z)$, nonlinear probes, or curved Almagest $\gamma(d)$ trajectories measurably improve the edit-success / preservation frontier (or extreme-extrapolation monotonicity) over the one-shot QP! Integrate with 4–16 bounded steps on CPU as an offline reference, then optionally distil into a finite-strength map $H(u_0, a, \tau_{\rm edit}, \lambda, \beta)$.

### 8.4 Track B: source-to-target transport in native `stamps.f16` space

Let $x_{\rm src}$ be the selected native `256 × 256` `stamps.f16` source image and $z_{\rm src}, z_{\rm tgt}$ the source and target `384`-d `c4_lejepa_d4` embeddings. An editor implements:

$$x_e = H_\omega(x_{\rm src}, z_{\rm src}, z_{\rm tgt}, a, \alpha, \xi),$$

where $\alpha$ is edit strength and $\xi$ is optional seeded randomness. Because `c4_lejepa_d4` is $D_4$-invariant and globally pooled, $z_{\rm src}$ cannot preserve position angle, spiral phase, or field stars — so **any source-preserving editor MUST retain spatial features/skips directly from $x_{\rm src}$**. Start in native `256 × 256` `stamps.f16` pixel space (matching `generator_brief.md` §5; never display RGB, and never a lossy VAE unless pixel bandwidth misses latency targets).

**Astronomical `stamps.f16` hazards for FlowEdit / SDEdit / Steering Fields:**
1. **Unified time convention (`t = 1` noise, `t = 0` data):** Adapt FlowEdit [13], SDEdit [14], and Steering Fields [12] to `generator_brief.md`’s instantaneous velocity model $v_\theta(y, t; z)$ with $y_t = (1-t)x + t e$ and velocity $d = e - x$ (applying the exact sign flip relative to $t = 0$-noise formulations). At paired noisy states $y_{\rm src}(t), y_{\rm tgt}(t)$, the conceptual contrast is $\Delta v_t = v_\theta(y_{\rm tgt}(t), t; z_{\rm tgt}) - v_\theta(y_{\rm src}(t), t; z_{\rm src})$.
2. **Core-vs-sky SNR mismatch:** Isotropic noise $\mathcal N(0, I)$ at intermediate $t$ overwhelms the `0.05`-level sky offset and `x ≈ 1` faint spiral arms well before perturbing `+30` bright galaxy cores. Monitor `diffusion_smoke.md`’s outer-ring sky metrics (mean, IQR, MAD noise, `%>1σ` offset) and keep updates unclamped.
3. **Frame-edge padding mask (`13.8%` of SDSS stamps):** Always exclude `~validity_mask(x_src)` (`src/galaxy_jepa/data/validity.py`) from FlowEdit contrasts, edit masks, and student pixel losses.
4. **Physically grounded soft masks:** For local edits (e.g. bulge prominence / `B/T`), ground soft central masks $M(x_{\rm src}, a)$ in image-measured `rpetro_circ` and `second_moment_orientation` ellipses (`src/galaxy_jepa/probing/orientation.py`); never apply hard masks (which create seams on arms) or central masks on global edits (e.g. inclination or extended bars). For zero strength, return exact $x_{\rm src}$ via deterministic bypass; for undo, restore cached $x_{\rm src}$.

### 8.5 Obtain paired supervision: the major research blocker

Real GZ2 images are not paired with their hypothetical edited versions. There is no directly observed same galaxy with a larger bulge and every other feature fixed. Use a tiered data strategy and track source of each target:

1. **Analytic controls:** construct mock multi-band galaxies (Sérsic bulge, exponential disc, spiral/bar features, PSF/noise). Vary bulge luminosity or scale radius separately while keeping all other generative factors fixed. These are well-defined interventions on synthetic models, not literal interventions on galaxy evolution.
2. **Rendered simulation controls:** for viewing geometry use the same simulated galaxy rendered at multiple orientations (see §9). For structural edits use controlled component models where possible; simulation snapshots at different times are not single-attribute counterfactuals.
3. **Generator-native pairs:** fixed-seed generated source and target embeddings, filtered for preservation and target success. Use only as weak labels; they can propagate identity errors. Keep an unfiltered audit set and quantify selection bias.
4. **Teacher edits:** adapt FlowEdit, partial-noise editing, or Steering Fields to the trained conditional baseline. Generate candidate edits offline, filter against independent morphology and preservation criteria, retain failures and reasons. Use a train/validation/test split by original source object/seed before creating pairs. Do not use the same probe as sole filter and sole evaluator.
5. **Expert judgement:** blinded review of edited real observations for visual credibility and target success; cannot reveal the unobserved ground-truth counterfactual. Report realism separately from scientific physical validity.

Distinguish bulge-to-total luminosity B/T, bulge radius R_e, central concentration and subjective prominence. “Make bulge bigger” defaults to a documented visible prominence operation only when ambiguity is acceptable to the user; expose radius and B/T as separate controls where measurements exist. Preserve total flux or disc flux only when explicitly specified, because increasing B/T and total flux independently may be incompatible with preservation of both components. Include a photometric-conservation mode with stated assumptions.

### 8.6 Distil a one-step editor, not just a one-step generator

First demonstrate that the multi-step reference editor works. Then train a compact image-conditioned finite edit map H to mimic the teacher's endpoints, using source image or encoded latent, source spatial skips, z_s, z_t, edit code and alpha. A residual U-Net with FiLM/adaptive normalisation is the initial candidate; an optional shared generator backbone with small source-conditioned adapter can reduce weight duplication. Maintain a separate generation-only pathway and ablate sharing. Test 1, 2, 4 and teacher-budget NFE; one-step generation does not make a new editing procedure automatically one-step. If CFG requires two passes, count both. Decoder and source encoder cost separately.

Proposed student loss for paired sources x_s and targets x_T:

$$\begin{aligned}
L &= \lambda_d\|H(x_s,a)-x_T\|_1 +\lambda_f L_{\rm feature}(H,x_T)\\
&+\lambda_a L_{\rm target}(Q(H),a)+\lambda_p L_{\rm preserve}(Q(H),Q(x_s))\\
&+\lambda_o\|(1-M)\odot(H-x_s)\|_1+\lambda_0L_{\rm identity}.
\end{aligned}$$

Q is a frozen training-time measurement model; independent evaluation models are required. The outside-mask term applies only when a meaningful region exists, and the preservation loss uses explicitly applicable unedited attributes. Do not optimise all terms from day one: start paired reconstruction + identity, then add target/preservation terms in ablation. Keep weights and normalisation in versioned configs. A teacher imitation loss can lock in bad teachers; evaluate student against independent edit success, not only teacher distance. For genuine multimodality include seed xi and evaluate diversity, or use a conditional flow-map objective with paired source conditioning and train time intervals consistently. Do not use a deterministic MSE regressor where multiple plausible edits average into a blurry image without measuring that failure.

One useful alternative is learning an edit flow-map Psi(y_s, s0, s1, a) along the edit-strength axis. If supervised teacher trajectories are available, enforce selected compositions Psi(Psi(y,s0,s1,a),s1,s2,a) approximately equal to Psi(y,s0,s2,a). This is a research objective, not the SoFlow objective verbatim; same edit target must remain defined throughout, and composition may fail for discontinuous structural changes. Use held-out strength interpolation/extrapolation tests.

## 9. Viewing geometry: inclination, rotation, zoom and physical redshifting

The strong inclination probe suggests a promising direction. It does not demonstrate that the encoder knows the full 3D light or dust distribution. Distinguish the following features:

| User utterance | Resolved control | Feasibility |
|---|---|---|
| Rotate it 30 degrees clockwise | image-plane position angle | exact geometric transform (subject to interpolation/cropping) |
| Zoom in 2x | display scale | deterministic image resampling |
| Tilt the disc towards edge-on | inclination angle | approximate projection or learned novel view |
| View from the other side | camera orientation | inherently underdetermined from one observation |
| Move it twice as far away | observation distance / redshift | physically modelled only with calibrated metadata; otherwise apparent-size edit |
| Show more detail close up | higher-resolution rendering or plausible super-resolution | cannot recover unobserved true details |

Extend the DSL registry with a `view` namespace. `view.position_angle_deg`, `view.display_zoom`, `view.inclination_deg`, `view.azimuth_deg`, `view.apparent_scale` and optionally `observation.redshift` are **different** fields. A change in viewing angle does not intrinsically change arm count, bulge mass or disc structure; observed vote fractions, apparent concentration and colour can change due to projection and dust. Preserve intrinsic properties when available, not necessarily their appearance proxies. Keep view edits and structural edits distinct in state. If GZ2 only supplies edge-on classification, do not expose degrees as an observed label without calibrated continuous targets.

### 9.1 Geometric baselines

For an ideal oblate axisymmetric disc with intrinsic minor-to-major ratio q0, observed axis ratio q satisfies

$$q^2=\cos^2 i+q_0^2\sin^2 i,\qquad i=\arccos\sqrt{\frac{q^2-q_0^2}{1-q_0^2}}.$$

This approximate relation is documented e.g. in the SAMI study [16]. i=0 is face-on, i=90 degrees edge-on; the physical q0 depends on the population. Validate q in [q0,1] with uncertainty; clipping noisy values is not proof of physical validity. Axis ratio of a mixed bulge+disc, bar or triaxial object is not an exact disc inclination measurement. Prefer component fits and calibrated catalogue inclination when possible. Treat nearly face-on angle/line-of-nodes as weakly identifiable. The line of nodes and position angle have 180-degree ambiguity; near/far side and rotation sign usually require more evidence. For random orientations cos(i) is uniform over [0,1], not i; observed sample selection biases may alter this.

For a geometrically thin disc, align to its projected major axis and map the minor-axis coordinate by cos(i_t)/cos(i_s). For finite thickness use an approximate axis ratio ratio q_t/q_s. In general coordinates use the affine transform with rotation matrices that undo the old PA, rescale along minor axis and apply new PA. Work in centred coordinates and use inverse sampling. Near edge-on, inversion is ill-conditioned; do not promise recovered spiral features. A spherical bulge should not be compressed identically with a thin disc: segment or fit components and warp only the disc, combine light carefully. Dust lanes, occlusion, vertical thickness, projected spiral structure and surface brightness change with inclination; affine warps are a baseline only. Keep flux treatment explicit (surface brightness preserving versus integrated flux preserving) and test known mocks. Do not train a model solely on affine warps and call it physically realistic novel-view synthesis.

### 9.2 Multi-view supervision: a concrete route to real novel-view learning

**High priority resource:** TNG50-SKIRT Atlas DR2 [17,18] (`1,154` simulated $z = 0$ galaxies × 5 random viewing directions + dedicated face-on and edge-on projections = `~8k` multi-view renders). Scope realistically: `~8k` renders is an ideal **paired multi-view benchmark and lightweight adapter fine-tuning set**, not a large pretraining corpus. Build a paired multi-view dataset grouped strictly by underlying simulation galaxy ID, passed through an explicit **SDSS DR17 forward observation model** (convolve with sampled `psfWidth_r`, sample to `0.396″/px`, inject calibrated SDSS sky noise `sky_sigma`, apply `AsinhStretch(q=4.0)` + `246d8de6ba9a` norm) while preserving raw linear bands for physical evaluation. Quantify the sim-to-real gap (missing field stars/blends, smooth SKIRT ISM, mass selection) via `supervised_vit_s16.pt` Galaxy-FD, and verify the exact TNG50-SKIRT DR2 release URLs/DOI and camera metadata in M0 before downloading.

### 9.3 Pose-conditioned image editor and optional 3D track

Ground pose handling in the repository’s verified measurements (`src/galaxy_jepa/probing/orientation.py::second_moment_orientation`, `artifacts/x1_handedness.py` documenting SDSS DR17 `det(CD) < 0` parity and log-polar chirality $\chi$, and `c4_lejepa_d4`’s `view_d4=True` PA/chirality invariance):
- Do **not** probe `c4_lejepa_d4` `mean_b11` for absolute PA or chirality (it was explicitly trained for $D_4$ invariance!). Reuse `x1_handedness.py` for Stage-0 $D_4$ auditing.
- When rotating stamps in `stamps.f16` space, use **sky-noise-matched corner padding** (never literal `0.0` padding, which triggers `validity.py`’s frame-edge detector!).
- Leverage C4’s verified Tier-1 **`Simard disc inclination` (`0.9156` partial $\rho$)** for coarse inclination control, and build a source-conditioned novel-view adapter $\hat{x}_t = V_\nu(x_{\rm src}, E(x_{\rm src}), c_{\rm src}, c_{\rm tgt}, \xi)$ (using unit-vector / 6D rotation + $(\cos 2\mathrm{PA}, \sin 2\mathrm{PA})$ to avoid Euler discontinuities) benchmarked against analytic bulge+disc warps on held-out TNG50-SKIRT galaxies.
- Longer-term 3D rendering ($I_\lambda(\mathbf r_\perp) = \int j_\lambda(\mathbf r_\perp, l)\exp[-\tau_\lambda(l)]\,dl$) remains a separate, explicitly gated research track, always labelled as a hypothetical posterior reconstruction.

### 9.4 Apparent distance, display zoom and observation simulation

Implement display zoom/pan/PA rotation first as deterministic rendering transforms over the cached original. For physically calibrated redshifting ($z_{\rm tgt} > z_{\rm src}$), ground FERENGI-style forward degradation [19] directly in the repository’s existing exact **`stamps.f16 → F_c` nanomaggy bijection** (`transforms.py`), **`kcorrect 5.1.9`** (`artifacts/b2b_kcorrect.py`), `0.396″/px`, `psfWidth_r`, `specz`, and `gain = 900 e-/nMgy` — never apply inverse-square scaling to display RGB!

---

## 9A. Procedural galaxy rendering, counterfactual editing & hybrid neural-procedural representations

A generator trained solely on SDSS DR17 observations cannot reliably invent structures completely absent from its training distribution (e.g. `12` coherent spiral arms, `3` concentric rings, or a bar extending beyond the disc). To support **unrestricted morphological exploration** alongside observational fidelity — and to solve the paired counterfactual editing bottleneck (§8.5) — add a complementary GPU-accelerated procedural and hybrid research track (clearly separated by provenance tags: `observational`, `physical_simulation`, `procedural_realistic`, `procedural_extreme`):

### 9A.1 GPU-accelerated procedural galaxy renderer $\mathcal{R}(p, c, h)$ & `Ma1achy/Rosse` integration

*(For the complete WGSL struct layout, 5 non-breaking Rosse upgrades, Layer-2 learned null-space SR, and Layer-3 `GalaxyGS`/`Flash3D`/`SRGS` radiative 3DGS blueprint, see [`docs/spec/rosse_3dgs_sr_bridge.md`](rosse_3dgs_sr_bridge.md).)*

Build a differentiable / PyTorch-accelerated offline parametric galaxy renderer (drawing on GalSim [25], ProFit, and GPU-native AstroPhot [26]) **paired with [`Ma1achy/Rosse`](https://github.com/Ma1achy/Rosse) [34] as the primary browser-native WebGPU/WGSL 3D procedural geometry candidate**:

- **Why reuse `Ma1achy/Rosse` directly:** Rosse already implements and tests a complete WebGPU/WGSL 3D compute pipeline (`src/shaders/compute/*.wgsl`) with a bit-matched TypeScript CPU worker fallback (`src/fallback/kernels/*.ts`), counter-based deterministic RNG (`src/core/rng.ts`, keying `(seed, stream, index)` so camera orbits never re-roll marks — matching our persistent `h` state), deprojected 3D Sérsic + boxy-peanut bulges (`ADR 0076`), thin 3D discs with dust-layer occlusion (`ADR 0075, 0083, 0086, 0087`), 3D spiral arms/bars/rings/jets/clumps/stellar populations (`ADR 0082, 0089–0091`), 3D spheroidal ellipticals (`ADR 0094`), live N-body mergers + tidal tails + shells (`ADR 0093, 0095–0100`), GPU gravitational lensing (`ADR 0008, 0097`), and GZ2 `fromVotes` mapping (`src/extras/from-votes.ts`).
- **Clean photometric decoupling (scientific hygiene):** Rosse’s 3D world-space compute passes are cleanly decoupled from its scanned fineliner-pen present pass (`src/shaders/render/{sprite,ribbon,composite}.wgsl`). For scientific/photometric training data and neural conditioning, add a **linear-flux `(g, r, i)` photometric / anisotropic Gaussian-splat render pass** on top of Rosse’s 3D scene buffers feeding the exact SDSS DR17 forward observation model (PSF convolution + `0.396″/px` sampling + Poisson/sky noise + `AsinhStretch(q=4.0)` + `246d8de6ba9a` norm) — never feed scanned ink strokes as photometric ground truth! Keep Rosse’s original Paper/Chalkboard ink pass as (a) an optional artistic render toggle over the exact same 3D galaxy state, and (b) an optional creative *hand-drawn sketch → photometric galaxy* ControlNet input mode.

Supported unbounded structural parameters $p$:
- Arbitrary spiral arm count $m \in \{0, 1, 2, \dots, 50+\}$, pitch angle & winding functions, arm width/length/asymmetry;
- Sérsic bulge profile ($n, R_e$, bulge-to-disc ratio $B/T$, boxy-peanut bar bulge, central concentration);
- Central bar length (including bars extending beyond $R_{\rm disc}$), width, ellipticity, and PA;
- Multiple concentric rings (count, radii, widths, contrast), mergers/tidal tails/shells, and gravitational lensing (Einstein rings/arcs/quads);
- Disc thickness, inclination, ellipticity, radial/vertical colour gradients, dust lanes & extinction, star-forming clumps, and deliberately nonphysical parameter combinations.

### 9A.2 Exact synthetic counterfactual pairs for source-preserving editing

Holding the stochastic texture/clump/noise realisation $\epsilon$ fixed while intervening on a single parameter vector delta $\Delta p$ yields exact ground-truth counterfactual pairs:

$$x_0 = \mathcal{R}(p, \epsilon),\qquad x_1 = \mathcal{R}(p + \Delta p, \epsilon).$$

These pairs provide direct, zero-identity-drift supervision for **both realistic and extreme interventions** — enabling controlled training and exact pixel/structural benchmarking of adaptive steering fields (§8.3), source-conditioned residual editors (§8.4), finite-time edit maps (§8.6), and morphology-preserving novel-view renderers (§9.3). Always audit synthetic-to-real transfer on held-out SDSS galaxies so procedural supervision complements rather than degrades observational realism.

### 9A.3 Hybrid neural-procedural architecture & persistent state $\mathcal G = (z, p, c, h)$

Rather than representing a galaxy solely as a rendered image or a single `384`-d vector, model every active object in the sandbox as a **persistent, serialisable hybrid state** supporting non-destructive editing, undo/redo, and branching:

$$\mathcal G = (z,\, p,\, c,\, h),$$

where:
- **$z \in \mathbb R^{384}$**: frozen `c4_lejepa_d4` `mean_b11` learned morphology & appearance embedding;
- **$p$**: explicit, unbounded procedural structural parameters (arm count, pitch/winding, concentric rings, Sérsic bulge, bar geometry, disc thickness/ellipticity, asymmetry, dust, clumps, colour gradients);
- **$c$**: camera and astronomical observation parameters (inclination, PA, azimuth, viewing scale, distance, FoV, PSF/seeing, noise/exposure, bandpass/tone-map);
- **$h$**: immutable reference image $x_0$, persistent stochastic realisation/seed $e$, cached source spatial features, and cumulative edit state (so repeated edits re-apply cleanly against $(x_0, z_0, p_0, c_0, h_0)$ instead of recursively degrading the latest output!).

Where §6.7’s latent extrapolation audit shows pure `c4_lejepa_d4` embeddings saturating or entangling (e.g. `> 4` spiral arms, concentric rings, extreme bar-to-disc ratios), let the procedural renderer emit spatial conditioning maps $m = \mathcal R(p, c, h)$ and compare **three** neural–procedural rendering heads experimentally:
1. **Direct flow-map generation from pure noise conditioned on $(z, m, c, h)$:** $x = G_\theta(e, z, m, c, h)$ (testing channel concatenation, ControlNet-style [27] spatial injection, cross-attention, and FiLM modulation, with conditional dropout on $m$ for realistic SDSS stamps and on $z$ for extreme procedural stamps so the neural renderer does not ignore extreme $m$ and collapse back to ordinary 2-arm spirals).
2. **Procedural-anchored bridge / rectified flow (strongest guard against condition collapse):** define the flow interpolant starting directly from the procedural flux image plus controlled texture noise $\sigma_0 e$,
   $$y_t = (1 - t)\,x_{\rm target} + t\,\big(\mathcal R_{\rm flux}(p, c, h) + \sigma_0 e\big),$$
   so at $t = 1$ the state already carries the exact 12-arm / 3-ring / extended-bar geometry and the 1-step neural map only translates procedural flux into realistic astronomical texture/ISM/noise — giving exact visual continuity with the `5–16 ms` procedural drag preview!
3. **Direct residual neural refinement:** $x = \mathcal R_{\rm flux}(p, c, h) + \Delta_\theta(z, m, c, h)$ in `stamps.f16` space (deterministic or noise-seeded $\Delta_\theta$).

**Unified shared-backbone option (cutting multi-model ceiling by ~2–3×):** Rather than shipping separate `40M` generator/editor and `20M` novel-view networks, benchmark a **single shared native-`256²` U-Net backbone** with zero-initialised extra input channels `[y_t (3), x_src_or_zero (3), m_proc_or_zero (C_m), valid_and_edit_mask (2)]` plus lightweight task-mode FiLM / LoRA adapters (`mode ∈ {generate, edit, novel_view}`). Sharing >95% of weights cuts download size, GPU memory, and WebGPU shader compilation overhead dramatically while keeping one compiled inference pipeline.

**Astrophysics-native 3D option & null-space-consistent learned super-resolution (Phase 10):** Rather than faking high-resolution detail with ad-hoc procedural noise or letting 3D lifting drift away from the native `256 × 256` SDSS image $I_{256}$, combine **learned high-res detail**, **exact downscale/PSF consistency**, and **Rosse-initialised optically-thin 3D Gaussian splats**:
1. **Exact flux-conserving degradation operator in linear nanomaggies (before `asinh` stretch):** Define the differentiable forward operator $\mathcal D_{\rm PSF}(x_{\rm HR}) = \mathrm{Downsample}_{256}(\mathrm{PSF}_{\rm match} * x_{\rm HR})$, matching high-res seeing up to SDSS seeing (`~1.4″`) and area-averaging to `256 × 256` so total photon flux is strictly conserved.
2. **Learned `256² → 512²/1024²` super-resolution with guaranteed `256²` downscale match:** Train a conservative pixel-space conditional flow-matching SR model (following FluxFlow [33], with inverse-variance / source-region weighting) from three progressively sharper sources: (a) **zero-extra-data scale transfer inside SDSS** (nearby low-$z$ galaxies are `3–5×` better resolved in physical kpc/px, giving real `64/128 → 256` sub-kpc clump/dust supervision), (b) **paired cross-survey ground-to-space/sharp-ground data** (`SDSS ↔ HSC-SSP` at `0.168″/px` & `~0.6″` seeing, `DECaLS` at `0.262″/px`, `HST` at `0.05″/px`, or `FluxFlow`’s co-registered DESI–HST pairs [33]), and (c) **TNG50-SKIRT DR2** high-res multi-view renders. At inference, apply **range–null-space decomposition** (DDNM / DDNM+ [32]) or Wiener-regularised test-time correction [33],
   $$x_{\rm HR} = \mathcal D_{\rm PSF}^\dagger I_{256} + (I - \mathcal D_{\rm PSF}^\dagger \mathcal D_{\rm PSF})\,x_{\rm HR},$$
   so the learned network synthesises *only* the orthogonal high-frequency null space (H II knots, dust filaments, spiral spurs) while downscaling $x_{\rm HR}$ back to `256 × 256` recovers $I_{256}$ to PSF/numerical precision by construction.
3. **Rosse-initialised Radiative 3D Gaussian Splats (`GalaxyGS`-style, `2k–10k` anisotropic Gaussians):** Anchor the astrophysical 3DGS formulation directly in **GalaxyGS** (Wu, Zhu, Yılmaz, Kawata & Wang, Nov 2026) [45], which solves multi-band galaxy novel-view synthesis on **TNG50** and **Auriga** by replacing opaque RGB spherical harmonics [31] with **decoupled radiative Gaussian fields** — **(i) stellar emission**, **(ii) dust attenuation ($\tau$)**, and **(iii) optional dust thermal emission** — under staged physically-constrained optimisation. Initialise the stellar and dust Gaussian fields directly from **Rosse’s 3D disc + bulge + arm + dust + clump geometry** [34] (preventing single-view billboard collapse). In optical SDSS `(g, r, i)` bands, optically-thin stellar splats render **order-independently in WebGPU with zero sorting**, require only a coarse front-to-back pass for dust-attenuation splats, and support **exact analytic 2D PSF convolution** ($\Sigma_{\rm obs} = \Sigma_{\rm proj} + \sigma_{\rm PSF}^2 I$). Optimise or predict the 3D splats under a joint objective locking: (i) **exact native `256²` flux anchor** $\|\mathcal D_{\rm PSF}(R_{\rm splat}(G, c_0)) - I_{256}\|$, (ii) **learned high-res detail** $\|R_{\rm splat}(G, c_0) - x_{\rm HR}\|$ at `512²/1024²`, and (iii) **3D/novel-view consistency** (TNG50-SKIRT DR2 [17] multi-view flow prior + Rosse 3D thickness/dust prior). When the user zooms *past* the SR network’s resolution (`> 1024px` nucleus/star dives, or extreme 12-arm morphologies outside HSC/HST’s support), Rosse’s procedural star/clump layers can populate the ultra-fine null space while remaining constrained under $\mathcal D_{\rm PSF}$ so downscaling back to `256 × 256` never drifts. Benchmark this radiative 3DGS path against Zero-1-to-3-style [30] 2D pose-conditioned flow models on held-out TNG50-SKIRT DR2 before shipping.

Maintain three cleanly grouped training data streams with zero cross-split object/seed leakage: **(1) Observational SDSS DR17** (`pretrain_v2`/`probe_v2`, texture & realistic prior), **(2) GPU Procedural synthetic** ($\mathcal R(p, \epsilon)$, exact structural labels, extreme combinations, counterfactual pairs $(x_0, x_1)$), and **(3) Physically motivated multi-view simulations** (TNG50-SKIRT DR2, inclination, dust/occlusion, novel-view consistency, and optional future volumetric density/emission fields $\rho_\theta(\mathbf r; z, p, h),\, j_\theta(\mathbf r, \lambda; z, p, h)$).

### 9A.4 Dual-path interactive rendering & browser-native deployment tiers

Make **browser-native local execution (WebGPU + WebAssembly, static weight hosting, zero inference server)** a first-class engineering constraint using a **dual-path interactive loop** so dragging sliders feels instantaneous without requiring 60 FPS neural inference:
1. **Immediate interactive path (`1–16 ms` target):** on every slider drag, update $\mathcal G = (z, p, c, h)$ in CPU/WASM and render an immediate **WGSL procedural preview** (or deterministic screen-space rotation/zoom when only $c_{\rm viewport}$ changes — zero neural inference!).
2. **Debounced neural refinement path (`33–500 ms` target depending on model/NFE):** once controls settle (or on explicit render), coalesce superseded requests via monotonic IDs and run one-/few-step WebGPU neural generation, source-conditioned editing, or novel-view synthesis on GPU-resident buffers, followed by optional async verification.
3. **Runtime & empirical WebGPU engineering guardrails (2025–2026 ORT Web findings):** Prototype browser inference first with **ONNX Runtime Web (WebGPU EP)** (`https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html`; ref. Web Stable Diffusion `https://github.com/mlc-ai/web-stable-diffusion`), introducing custom WGSL compute kernels where profiling proves a meaningful gain (`GN+FiLM+SiLU` fusion, NHWC `vec4`, procedural compute shaders). Enforce three non-negotiable ORT Web practices:
   - **Static shapes & GPU-resident IO binding (`keepTensorDataOnGPU`):** dynamic shapes break WebGPU graph capture, and JS↔GPU readbacks destroy interactive budgets.
   - **Device-verified FP16 vs INT4 (`MatMulNBits`) selection:** WebGPU inference is predominantly memory-bandwidth bound (FP16 yields ~3–5× speedups over FP32 on desktop), while `MatMulNBits` INT4 can suffer severe driver fallback slowdowns on certain mobile GPUs; run a tiny startup micro-benchmark and cache the fastest verified precision per device.
   - **Explicit FP32 layer whitelisting:** keep GroupNorm reductions (2-pass FP32), state updates, edit masks, and `sinh` tone-mapping in FP32 so masked pixel-to-pixel editing never suffers FP16 PSNR/banding regressions.
   Use lazy loading, IndexedDB/Cache-API persistent local weight caching, and adaptive hardware capability tiers (testing on available **M5 Max** and **RTX 2080 Super** dev hardware, plus integrated/mobile/procedural-only fallback when WebGPU is unavailable).

**Reconciled browser parameter & weight-storage budgets (two deployment tiers; raw weights only, excluding activations/workspaces):**

| Deployment tier | Components included | Params | FP16 weights | Mixed / Quantised (INT8/INT4 LM & encoder, FP16 gen) |
|---|---|---:|---:|---:|
| **Core Sandbox (PR #10–#11a, default eager load)** | `2.41–3.43M` pixel U-Net (`generator_brief.md`), `2.2M` L2 parser, `384`-d controller + `10k × 384` bank (`7.68 MB`), WGSL procedural shader | **~4.6–5.6M** | **~17–19 MB** *(incl. bank)* | **~15–17 MB** |
| **Full Multi-Model Ceiling (PR #11b–c, lazy-loaded & cached)** | Optional frozen ViT-S/16 (`~21.7M`, `43.4 MB` FP16, for user image import / async verify) + `7.5M` L3 parser (`15 MB`) + `2M` steering (`4 MB`) + up to `40M` shared generator/editor (`80 MB`) + up to `20M` novel-view (`40 MB`) | **≤ ~91.2M** | **≤ ~182 MB** | **≤ ~91 MB (INT8) / ~46 MB (INT4)** |

Test mixed precision empirically (aggressive INT8/INT4 quantisation for the parser, weight-only quantisation for optional ViT-S/16, FP16 convs with mandatory FP32 GroupNorm/state/`sinh` boundaries for generation) rather than forcing uniform precision across all modules.

**Key unresolved technical risks & experimental gates:** (1) avoiding condition collapse where the neural renderer ignores extreme procedural maps $m$; (2) preventing cumulative identity degradation across repeated edits (mitigated by immutable $(x_0, z_0, p_0, c_0, h_0)$ + cumulative deltas); (3) quantifying synthetic-to-real domain shift between procedural/SKIRT renders and SDSS DR17; (4) verifying whether a single compact shared backbone can serve generation, editing, and novel-view synthesis without degrading any single task; and (5) measuring real cold-start, shader-compile, warm GPU/CPU latency, and mobile thermal throttling rather than trusting theoretical FLOP estimates.

## 10. Application state, APIs and deployment

Proposed state (adapt to actual repo conventions; do not overwrite existing code):

```ts
interface GalaxyState {
  id: string; parentId?: string;
  imageRef: string; sourceImageRef?: string;
  embedding: Float32Array; sourceEmbedding?: Float32Array;
  encoderHash: string; generatorHash: string; editorHash?: string;
  seed: string; rngVersion: string; constraints: ResolvedConstraint[];
  attributes: Record<string, MeasuredAttribute>;
  pose?: {inclinationDeg?: number; positionAngleDeg?: number; azimuthDeg?: number};
  viewport: {zoom: number; panX: number; panY: number; rollDeg: number};
  mode: 'generated' | 'reference_edit' | 'synthetic_view';
}
interface ExecutionResult {
  status: 'ok' | 'unsupported' | 'clarify' | 'infeasible' | 'failed';
  nextState?: GalaxyState; applied: ResolvedConstraint[];
  warnings: string[]; evidence: Record<string, number | string | boolean>;
}
```

Expose `parse(text, context)`, `validate(program, registry)`, `resolve(program, state)`, `sampleLatent(...)`, `editLatent(...)`, `generate(...)`, `editImage(...)`, `renderView(...)`, `verify(...)`, `commit(...)` as independently testable functions. Context contains only compact typed current attributes, pending correction and reference IDs; do not feed an unbounded dialogue. Use versioned, immutable edit history and cache the last accepted GPU texture or compressed snapshot. Always retain the user-selected original; make “start from original” and “undo” reliable. If the backend fails, don't mutate state. In UI, display measured/estimated attributes, actual parsed action, strength and change summary, with explicit distinction between exact display transform, generative reference edit and plausible novel view. Offer compare slider and edit mask preview where appropriate. A rapid stream of slider requests should coalesce to latest state; discard stale results using monotonic request IDs. Maintain consistent fixed-noise choice, source snapshot and target state across preview updates; only commit after validation. Never overwrite the previous image on a failed edit.

### 10.1 Browser implementation plan (unified with `generator_brief.md` §8)

- **Exact verified footprint (`384`-d `c4_lejepa_d4` + compact `256²` U-Net):**
  - **L2 parser (`~2.2M` params):** `~4.4 MB` FP16 / `~2.2 MB` INT8 (L3 `~7.2M` ablation: `~14.4 MB` FP16 / `~7.2 MB` INT8), running in CPU/WASM or WebGPU with parallel heads (no KV cache).
  - **Controller (`384`-d JS/WASM, FP32/FP64):** full `384 × 384` shrinkage covariance $\Sigma_\lambda$ (`590 KB` FP32) + stratified **`10k × 384` FP16 prototype bank (`7.68 MB`)** (never the full `809,620 × 384` = `621.8 MB` bank).
  - **Generator (`generator_brief.md` §5 & §8):** 4-stage pixel U-Net **`2.41M` (`4.82 MB` FP16)** or iso-FLOP 5-stage + `16×16` attention **`3.43M` (`6.86 MB` FP16)** → **total core browser bundle `~17–30 MB`**!
- **Shared WebGPU numerical & hardware guards (`generator_brief.md` §8):** mandatory **`f32` 2-pass GroupNorm reduction** at `256²`/`128²` (preventing stage-0 `262,144`-element FP16 overflow > `65,504`), **`f32` state/step update/`sinh` Lupton tone-map**, `≤ 5–6` storage bindings (`maxStorageBuffersPerShaderStage = 8`, 256-B offset alignment), NHWC `vec4` channel packing, and fused `GN+FiLM+SiLU`.
- **Reconciled latency budgets (proposed targets):** on-submit parser + `384`-d controller warm p95 **`≤ 50 ms`** desktop / `≤ 200 ms` mobile; interactive native-`256²` 1-NFE generation warm p95 **`≤ 33 ms`** (30 Hz, matching `generator_brief.md` §8; `16.7 ms` stretch); reserve `≤ 500 ms` for optional multi-step (`4`-NFE) or source-conditioned reference-edit passes. Expose continuous **prior strength ($\lambda$)** and **preservation strength ($\beta$)** sliders directly in the UI alongside live extrapolation telemetry (`$k$-NN` percentile, Mahalanobis radius, `"REALISTIC" / "EXTRAPOLATIVE" / "UNRESTRICTED"` badge).

### 10.2 Repository layout (matching existing Galaxy-JEPA conventions)

Follow the existing `src/galaxy_jepa/` package tree rather than creating a parallel top-level directory hierarchy:
- `src/galaxy_jepa/generator/` *(from PR #10 / `generator_brief.md`)* — FiLM U-Net, FM/SoFlow/iMF trainers, `stamps.f16` transforms, export;
- `src/galaxy_jepa/language/` — ontology registry (single source generating Python + TypeScript schemas), DSL compiler/validator, L0/L2/L3 parsers;
- `src/galaxy_jepa/control/` — `384`-d calibrated probes, shrinkage covariance $\Sigma_\lambda$, dual-space QP & adjustable-prior $(\lambda, \beta)$ controller, retrieval bank;
- `src/galaxy_jepa/editing/` — FlowEdit/SDEdit/Steering Fields teachers in `stamps.f16`, spatial-skip residual student, procedural renderer $\mathcal{R}(p, \epsilon)$ & hybrid conditioning;
- `src/galaxy_jepa/view/` — deterministic PA/zoom, analytic disc warps, TNG50-SKIRT DR2 adapter, `kcorrect`/nanomaggy redshifting;
- `artifacts/` (CLI drivers & reports), `configs/`, `tests/`, `docs/`, and `web/` (TypeScript/WGSL/WASM runtime).

## 11. Evaluation, experimental controls and acceptance gates

Define thresholds before looking at held-out final tests. Bootstrap CIs clustered by source galaxy or prompt family; report seeds, counts, and failure rates. **Explicitly separate observational realism from extreme-generation quality** — never use real-SDSS Galaxy-FD/FID alone to judge intentional `Extrapolative` / `Unrestricted` generations!

| Layer | Primary tests | Proposed gate / decision |
|---|---|---|
| Schema & compiler | branch closure, 5-way issue classification (never silently clamping extreme prompts), exact numeric deltas, undo | 100% deterministic fixtures; numerically unsafe or invalid programs never execute |
| Parser | intent/slot/op F1, exact program match, negation scope, extreme/extrapolative prompts, abstention | ≥95% exact on clean validation; ≥85% on independent human prompts (including extreme requests); no silent clamping |
| Controller | target success, protected drift (at high $\beta$ even when $\lambda \to 0$), condition number, $k$-NN telemetry | ≥90% feasible `Realistic` targets on Tier-1 attributes; clean continuous trade-off as $\lambda$ sweeps Realistic → Unrestricted |
| Extreme extrapolation & hybrid | `1σ → 6σ` monotonicity, multi-attribute extremes, structural coherence, reversibility, pure-JEPA vs procedural vs hybrid | Quantify where pure LeJEPA saturates vs where procedural/hybrid preserves coherent structure (e.g. `12` arms, `3` rings) |
| Reference editor | target shift, non-target preservation (incl. extreme edits at high $\beta$, low $\lambda$), counterfactual mock pairs, no-op bypass | Exact no-op bypass; Pareto dominance over seed-locked regeneration at matched target shift |
| View editor | pose error, held-out TNG50-SKIRT target SSIM/LPIPS, intrinsic consistency, novel-view stability of extreme galaxies | Beat analytic warp on held-out simulated objects; quantify sim-to-real gap via `supervised_vit_s16` |
| Browser | numerical parity (`fp32`/`fp16`), `256²` GroupNorm stability, parser+controller & generator latency/memory | Zero non-finite outputs, parse/validator parity, measured warm p95 latency on named hardware |

## 12. Agent implementation milestones (sequenced cleanly after PR #10 / `generator_brief.md`)

Do not duplicate Stage 0–4 generator work from `generator_brief.md` (PR #10). Sequence this track cleanly as **PR #11+** after PR #8 (matched SSL) → PR #9 (full ladders & circuits) → PR #10 (native `256²` FM/SoFlow generator + WebGPU):

- **M0 — C4 full-37, ordinal, physical & $D_4$ pose audit:** Run `almagest_axes.py`, `axes_a_ordinal.py`, `axes_b.py`, and `x1_handedness.py` on frozen `c4_lejepa_d4` `mean_b11` to lock the exact Tier-1/Tier-2/Tier-3 registry, `S.Cleaner` transform, and $D_4$ invariance score; verify 2026 external URLs/revisions before downloading external datasets.
- **M1 — Deterministic language interface & dual-regime compiler:** Registry, schema v1.1 (supporting continuous $\lambda$, independent $\beta$, explicit numeric deltas, extreme modifiers, and 5-way issue classification), L0 rules parser, unit tests, and CLI.
- **M2 — Compact semantic parser (`L2` 2.2M default, `L3` ablation):** Synthetic + extreme + human-challenge corpus, per-field query cross-attention encoder, baseline comparison against L0.
- **M3 — `384`-d adjustable-prior latent controller & extrapolation audit:** Calibrated probes, full `384 × 384` $\Sigma_\lambda$ dual-space QP with independent $(\lambda, \beta)$ and `S.Cleaner` nuisance protection, plus §6.7 `1σ → 6σ` extrapolation study. *(M1–M3 can run in parallel with PR #10 Stages 1–2.)*
- **M4 — Generator integration:** Connect M3 directly to PR #10’s already-validated native `256²` FM/SoFlow generator; run realistic + extreme/counterfactual evaluation with `supervised_vit_s16.pt` and `statmorph 0.7.3`.
- **M5 — Procedural renderer $\mathcal{R}(p,c,h)$ (`Ma1achy/Rosse` photometric backend), counterfactual editing & hybrid track:** Add a linear-flux `(g,r,i)` SDSS-forward photometric pass over `Ma1achy/Rosse`’s 3D WGSL/CPU geometry (paired with offline differentiable AstroPhot/PyTorch rendering), generate exact $(x_0, x_1)$ counterfactual pairs, benchmark `stamps.f16` FlowEdit/SDEdit teachers vs 1-step spatial-skip residual student, and ablate pure LeJEPA vs procedural-anchored bridge vs ControlNet-style hybrid conditioning on extreme morphologies (plus optional ink-sketch → photo mode).
- **M6 — Viewing geometry, null-space SR & optional 3DGS lifting:** Deterministic PA/zoom (sky-matched padding), analytic bulge+disc warps, TNG50-SKIRT DR2 paired novel-view pilot, `kcorrect`/nanomaggy redshifting, plus the gated Phase-10 track: conservative `256² → 512²/1024²` conditional flow-matching SR locked to $I_{256}$ via DDNM/Wiener $\mathcal D_{\rm PSF}$ consistency (scale-transfer SDSS → HSC/DESI–HST/TNG50-SKIRT) and Rosse-initialised optically-thin 3D Gaussian splats.
- **M7–M8 — Unified WebGPU browser runtime & final report:** Integrate parser (`~2.2–4.4 MB`), `384`-d controller (`~8 MB` prototype bank), and PR #10’s `256²` WebGPU generator (`~5–7 MB`) with continuous $(\lambda, \beta)$ sliders, live extrapolation telemetry, compare/undo, and full reproducible report/demo.

## 13. Related work and primary sources

The following bibliography is a verified primary-source research map (as of 7 December 2026). Claims in this brief are restricted to the methods/data described by the sources.

1. Willett, K.W. et al. (2013) ‘Galaxy Zoo 2: detailed morphological classifications for 304 122 galaxies from the Sloan Digital Sky Survey’, *MNRAS*, 435, 2835–2860. https://doi.org/10.1093/mnras/stt1458 *(Note: Galaxy-JEPA uses raw vote counts/fractions only and bans `_debiased` columns via `_DISQUALIFIED_VOTE_VARIANTS` in `metadata.py` to avoid `specz` leakage.)*
2. Balestriero, R. and LeCun, Y. (2025) ‘LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics’. https://arxiv.org/abs/2511.08544
3. Eldan, R. and Li, Y. (2023) ‘TinyStories: How Small Can Language Models Be and Still Speak Coherent English?’ https://arxiv.org/abs/2305.07759
4. SmolLM2 compact general-purpose model family: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
5. Scholak, T., Schucher, N. and Bahdanau, D. (2021) ‘PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models’. https://arxiv.org/abs/2109.05093
6. Wang, Y. et al. (2022) ‘Self-Instruct: Aligning Language Models with Self-Generated Instructions’. https://arxiv.org/abs/2212.10560
7. Vaswani, A. et al. (2017) ‘Attention Is All You Need’. https://arxiv.org/abs/1706.03762
8. Guo, C. et al. (2017) ‘On Calibration of Modern Neural Networks’. https://arxiv.org/abs/1706.04599
9. Geng, Z. et al. (2025) ‘Mean Flows for One-step Generative Modeling’. https://arxiv.org/abs/2505.13447
10. Luo, T., Yuan, H. and Liu, Z. (2025) ‘SoFlow: Solution Flow Models for One-Step Generative Modeling’. https://arxiv.org/abs/2512.15657
11. Hinton, G., Vinyals, O. and Dean, J. (2015) ‘Distilling the Knowledge in a Neural Network’. https://arxiv.org/abs/1503.02531
12. Facchiano, S., Lenssen, J.E., Schiele, B., Stammer, W., Galasso, F. and Fischer, J. (2026) ‘Steering Fields: Adaptive Vector Fields for Safe Image Generation and Beyond’. https://arxiv.org/abs/2609.39573
13. Kulikov, V. et al. (2024/2025) ‘FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models’ (ICCV Best Student Paper). https://arxiv.org/abs/2412.08629
14. Meng, C. et al. (2021) ‘SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations’. https://arxiv.org/abs/2108.01073
15. Brooks, T., Holynski, A. and Efros, A.A. (2022/2023) ‘InstructPix2Pix: Learning to Follow Image Editing Instructions’. https://arxiv.org/abs/2211.09800
16. Cortese, L. et al. (2016) ‘The SAMI Galaxy Survey: the link between angular momentum and optical morphology’, *MNRAS*. https://doi.org/10.1093/MNRAS/STW1891
17. Baes, M. et al. (2026) ‘The TNG50-SKIRT Atlas: Spatially resolved synthetic galaxies from the ultraviolet to the submillimetre (DR2)’. https://arxiv.org/abs/2608.01908
18. IllustrisTNG public data specifications and TNG50-SKIRT Atlas: https://www.tng-project.org/data/docs/specifications/
19. Barden, M., Jahnke, K. and Häußler, B. (2008/2009) ‘FERENGI: Redshifting galaxies from SDSS to GEMS, STAGES and COSMOS’. https://arxiv.org/abs/0812.1022
20. W3C, *WebGPU Shading Language (WGSL)*: https://www.w3.org/TR/WGSL/ ; WebGPU API: https://www.w3.org/TR/webgpu/
21. Lipman, Y. et al. (2022) ‘Flow Matching for Generative Modeling’. https://arxiv.org/abs/2210.02747
22. Song, Y. et al. (2023) ‘Consistency Models’. https://arxiv.org/abs/2303.01469
23. Boffi, N.M., Albergo, M.S. and Vanden-Eijnden, E. (2025) ‘How to build a consistency model: Learning flow maps via self-distillation’. https://arxiv.org/abs/2505.18825
24. Geng, Z. et al. (2025/2026) ‘Improved Mean Flows: On the Challenges of Fastforward Generative Models’. https://arxiv.org/abs/2512.02012
25. Rowe, B. et al. (2015) ‘GalSim: The modular galaxy image simulation toolkit’. https://arxiv.org/abs/1407.7676 *(parametric forward-rendering with PSF/WCS/noise)*
26. Stone, C.J. et al. (2023) ‘AstroPhot: Fitting Everything Everywhere All at Once in Astronomical Images’. https://arxiv.org/abs/2308.01957 *(GPU-accelerated PyTorch/JAX differentiable parametric galaxy modelling)*
27. Zhang, L., Rao, A. and Agrawala, M. (2023) ‘Adding Conditional Control to Text-to-Image Diffusion Models’ (ControlNet). https://arxiv.org/abs/2302.05543 *(spatial structural conditioning alongside a frozen generative backbone)*
28. Gandikota, R. et al. (2023) ‘Concept Sliders: LoRA Adaptors for Precise Control in Diffusion Models’. https://arxiv.org/abs/2311.12092 *(continuous attribute sliders & semantic steering)*
29. Shen, Y. et al. (2020) ‘InterFaceGAN: Interpreting the Disentangled Face Representation Learned by GANs’. https://arxiv.org/abs/1911.09267 *(linear semantic subspaces, conditional projection & latent extrapolation)*
30. Liu, R. et al. (2023) ‘Zero-1-to-3: Zero-shot One Image to 3D Object’. https://arxiv.org/abs/2303.11328 *(relative camera-pose conditioning for novel-view synthesis)*
31. Kerbl, B. et al. (2023) ‘3D Gaussian Splatting for Real-Time Radiance Field Rendering’. https://arxiv.org/abs/2308.04079 *(anisotropic 3D Gaussian primitives; optically-thin emission simplifies to order-independent splatting with exact analytic 2D PSF convolution)*
32. Wang, Y., Yu, J. and Zhang, J. (2023) ‘Zero-Shot Image Restoration Using Denoising Diffusion Null-Space Model’ (DDNM / DDNM+, ICLR 2023). https://arxiv.org/abs/2212.00490 *(range–null-space decomposition guaranteeing exact linear degradation / downscale-PSF consistency while a generative prior synthesises orthogonal high-frequency detail)*
33. Liu, S. et al. (2026) ‘FluxFlow: Conservative Flow-Matching for Astronomical Image Super-Resolution’. https://arxiv.org/abs/2605.03749 *(pixel-space conservative flow matching for ground-to-space astronomical SR with inverse-variance/source weighting, training-free Wiener-regularised test-time consistency, and 19.5k DESI–HST pairs)*
34. Rosse — browser-native WebGPU/WGSL 3D galaxy-drawing & simulation engine (with bit-matched CPU worker twin, counter-based deterministic RNG, Sérsic/boxy-peanut bulges, 3D dust occlusion, live N-body mergers/shells, GPU gravitational lensing, and GZ2 `fromVotes` mapping): https://github.com/Ma1achy/Rosse
35. Dong, Y., Ruan, C.F., Cai, Y., Lai, R., Xu, Z., Zhao, Y. and Chen, T. (2024) ‘XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models’. https://arxiv.org/abs/2411.15100
36. Li, et al. (2026) ‘XGrammar-2: Dynamic Agentic Structured Generation’. https://arxiv.org/abs/2601.04426
37. Chavan, A. (2026) ‘Constrained Decoding Eliminates Structural Failures in Small LLMs but Reveals a Scale-Dependent Semantic Gap’. https://arxiv.org/abs/2609.23742
38. Song, W. et al. (2026) ‘GPU-Resident Speculative Decoding for In-Browser Inference with WebGPU’. https://arxiv.org/abs/2610.39761
39. Patel, M., Wen, S., Metaxas, D.N. and Yang, Y. (2024) ‘FlowChef: Steering of Rectified Flow Models for Controlled Generations’. https://arxiv.org/abs/2412.00100
40. Wang, J., Pu, J., Qi, Z. et al. (2024) ‘Taming Rectified Flow for Inversion and Editing’ (RF-Solver & RF-Edit). https://arxiv.org/abs/2411.04746
41. Rout, L., Chen, Y., Ruiz, N., Caramanis, C., Shakkottai, S. and Chu, W.-S. (2024) ‘Semantic Image Inversion and Editing using Rectified Stochastic Differential Equations’ (RF-Inversion). https://arxiv.org/abs/2410.10792
42. Kwon, M., Jeong, J. and Uh, Y. (2023) ‘Diffusion Models already have a Semantic Latent Space’ (Asyrp / `h-space`, ICLR 2023). https://arxiv.org/abs/2210.10960
43. Dalva, Y. and Yanardag, P. (2024) ‘NoiseCLR: A Contrastive Learning Approach for Unsupervised Discovery of Interpretable Directions in Diffusion Models’ (CVPR 2024 Oral). https://arxiv.org/abs/2312.05390
44. Dalva, Y., Venkatesh, K. and Yanardag, P. (2024) ‘FluxSpace: Disentangled Semantic Editing in Rectified Flow Transformers’. https://arxiv.org/abs/2412.09611
45. Wu, Y., Zhu, J., Yılmaz, D., Kawata, D. and Wang, H. (2026) ‘Multi-Band Galaxy Novel-View Synthesis with Radiative Gaussian Fields’ (GalaxyGS). https://arxiv.org/abs/2611.24723 *(decoupled stellar-emission, dust-attenuation, and dust-emission 3D Gaussian fields validated on TNG50 and Auriga)*

## 14. Final design decision

The smallest credible complete system is **a tiny L2 semantic parser (~2.2M) + explicit dual-regime morphology compiler + `384`-d shrinkage-whitened controller with continuous adjustable prior ($\lambda$) and independent preservation ($\beta$) + native-`256²` conditional flow-map generator + source-conditioned `stamps.f16` editor + deterministic viewport transforms**, with **GPU procedural rendering $\mathcal{R}(p, \epsilon)$, counterfactual pairs, hybrid neural-procedural conditioning, and TNG50-SKIRT novel-view synthesis** as cleanly gated research extensions.

**The ultimate objective is not merely to reproduce the distribution of real galaxies — it is to learn a sufficiently general, controllable representation of galactic structure that users can explore both the observed universe and hypothetical, extreme, or deliberately absurd morphologies far beyond it, all locally in the browser with honest provenance and live extrapolation telemetry.**
