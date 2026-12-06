# Galaxy-JEPA
## Embedding-conditioned one- and few-step galaxy image generation

Research and implementation brief · 6 December 2026  
Audience: the agent or researcher implementing and evaluating the generator.

### 1. Objective and first implementation decision

Build a generator that takes a frozen Galaxy-JEPA morphology embedding and a seed and synthesises a galaxy postage stamp on the original survey product’s released pixel grid. Match the survey cutout dimensions, angular pixel scale and footprint, and preserve the effective angular resolution of the source imagery within measured tolerances. For the current SDSS DR17 corpus (`pretrain_v2` / `probe_v2`), the released native cutout grid (`256 × 256` at `0.396″/px`, `(g, r, i)` nanomaggies, zero rebinning) already matches the encoder’s `256 × 256` input grid; for any future survey or release, keep encoder and generator geometry independently versioned. Keep the seed fixed while moving the embedding along one or more measured morphology directions (`z = z₀ + Σ αᵢvᵢ`). Expose one, two and four generator evaluations so the browser can trade quality against interaction latency.

Start with a pixel-space, embedding-conditioned compact U-Net. Train a conventional conditional flow-matching baseline and a SoFlow-style two-time map using the same backbone and data. Use small tensors for smoke tests, then train and select a deployment model at the source survey resolution (`256 × 256`). Use the conventional flow as a quality control and, if useful, a frozen teacher. Compare a 4-stage conv-only U-Net against an iso-FLOP 5-stage U-Net with `16 × 16` bottleneck self-attention (and a 2×2 pixel-unshuffle stem if `256²` bandwidth dominates), and benchmark a small spatial-latent model with its decoder included if pixel models still miss the quality–latency target. Improved MeanFlow is the first from-scratch challenger once the reference pipeline is stable.

**Evidence.** The project has a strong frozen representation (`c4_lejepa_d4`, `mean_b11` median binary AUC `0.8765`) and the literature demonstrates finite-interval sampling on other datasets. **Hypotheses.** The embedding supports diverse conditional synthesis, fixed-seed single- and multi-axis edits preserve unrelated visible properties, and one or two evaluations meet the browser target. Each needs its own measurement. This brief specifies experiments and interfaces. It contains no trained generator, browser timing results or validated physical simulation.

### 2. Project context and provenance

Run **C4 / `c4_lejepa_d4`** (`runs/exp_v1/c4_lejepa_d4/encoder.pt`, `config_hash = 395b5e8c075dc8e12fde685eedf6d3651eb397aae758cb4ed3ec4ad0a955998e`, trajectory archived in `docs/exp_v1/c4_lejepa_d4_trajectory.json`) trains **ViT-S/16 at `256²`** on **`pretrain_v2`** (`809,620` clean train stamps after excluding `871` top-0.1% bad-run outliers from `runs/exp_v1/outlier_ids_pretrain_v2.json`, normalisation hash `246d8de6ba9a`) for four epochs (`101,200` steps at batch 32), using `2` global (`10..14` token window) plus `2` central-biased local (`6..8` token window) views with independent per-view $D_4$ symmetries (`view_d4=True`) and MoCo’s sky-calibrated photometric/blur/noise jitter (`src/galaxy_jepa/objectives/lejepa.py`), no EMA and no predictor, and SIGReg (`λ = 0.05`, `1024` slices, `17` quadrature points) in `256`-d projector space (`384 → 2048 → 256`).

**Exact `mean_b11` condition tap (pinned from code).** In `src/galaxy_jepa/models/vit.py` (`DEFAULT_LAYER = -2` in `core/encoder.py`) and `artifacts/exp_ijepa_redo.py`, `mean_b11` is **`model.encode(x) = model.encode_tokens(x).mean(dim=1) = model.layer_tokens(x)[-2].mean(dim=1)`**: the unweighted mean across all `256` spatial tokens (`16 × 16` grid, no CLS token) of **0-indexed block 10 (1-indexed block 11 of 12), pre-`model.norm`**, yielding a **`384`-d float32** vector. **Do not** call `model.run_tokens()` for conditioning — that taps block 12 *post*-`model.norm` (used only internally for `Lejepa`’s projector). The logged effective rank of **`34.11`** (`34.1076` at step `101,200`) is `exp(entropy(singular_values))` of centred `mean_b11` vectors on the fixed `N = 64` `pretrain-monitor` batch (`CollapseMonitor`, upper-bounded by `63`, not `384`) and cannot supply an embedding dimension or PCA cutoff.

Unlike I-JEPA (`b1_beta0`: `mean_b11 = 0.7777` vs `gmask15_b11 = 0.8210` vs `attentive_b11 = 0.8231`, where `83.6%` sky-token dilution hurt global averaging), on **`c4_lejepa_d4`** plain **`mean_b11` (`0.8765`, `t01 = 0.9409`) outperforms both `gmask15_b11` (`0.8730`, `t01 = 0.9390`) and `attentive_b11` (`0.8707`, `t01 = 0.9359`)** on binary morphology, making `mean_b11` a strong, zero-mask-overhead initial condition.

| Verified result (`probe_v2` canonical union, `34,828` test) | C4 frozen `mean_b11` | Comparator |
|---|---:|---:|
| Median binary morphology AUC (8 GZ2 targets) | `0.8765` | `0.7777` clean I-JEPA `b1_beta0` `mean_b11` (`0.8231` best `attentive_b11`), 4 ep, no $D_4$ |
| Median binary morphology AUC (8 GZ2 targets) | `0.8765` | `0.8807` end-to-end supervised ViT-S/16 (`gmask25_b11_e2e`, best val ep 7/12) |
| Headline `t01_featured` AUC | `0.9409` | `0.9447` supervised `gmask25_b11_e2e` |
| Rest-frame $g - r$, partial $\rho$ | `0.9043` | `0.8892` supervised `gmask25_b11_e2e` |
| Simard disc inclination, partial $\rho$ | `0.9156` | `0.9290` supervised `gmask25_b11_e2e` |
| Concentration $R_{90}/R_{50}$, partial $\rho$ | `0.9131` (`0.9203` `gmask15`) | `0.9374` supervised `gmask25_b11_e2e` |
| Simard $r$-band $B/T$, partial $\rho$ | `0.8599` (`0.8639` `attn`) | `0.8710` supervised `gmask25_b11_e2e` |
| Median physical partial $\rho$ (all 6 incl. `statmorph`) | `0.8821` (`0.9059` `attn`, 4 non-`statmorph`) | `0.9091` supervised `gmask25_b11_e2e` |

**Important provenance notes.** The `+9.88 pp` figure is specifically `mean_b11` vs `b1_beta0` `mean_b11` (`+5.35 pp` vs `b1_beta0`’s best `attentive_b11 = 0.8231`), and `supervised_vit_s16` uses **`gmask25_b11_e2e`** (a Petrosian-masked linear head trained end-to-end, not an attentive probe; `docs/exp_v1/phase2_pooling_baselines.json`). Several design changes differ across runs, 4 vs 12 epochs does not equalise compute, and matched-$D_4$ controls (`c1_ijepa_d4`, `c2_moco_d4`, `c3_mae_d4`) are tracked separately in Phase 5. **Exact probe definitions** (`artifacts/exp_pooling_baselines.py`, `artifacts/axes_b.py`, `artifacts/almagest_spiral.py`): binary probes evaluate the full eligible population (`vote_count >= 1`, binarised at `v >= 0.5`, L2 `LogisticRegression(C=1.0)`); physical probes use `RidgeCV(alphas=10^{-2..4})` winsorised at train `[0.5, 99.5]` percentiles (Simard inclination gated to $(B/T)_r \le 0.9$, `statmorph` on a fixed 50/50 split of `20,000` `probe_test` galaxies with `flag == 0`); partial correlations (`axes_b.partial`) rank-transform prediction and target and OLS-residualise both against the **11-column quadratic-rank design** `[1, z_j, z_j^2]` of the **5 nuisance covariates (`S.NUIS`)**: `petroRad_r`, `modelMag_r`, `snr_r`, `psfWidth_r`, and `specz`. Because `probe_v2`’s `74,825`-object canonical union informed encoder comparisons, final generation evaluation includes an untouched zero-exposure audit slice from `probe_v2 \ canonical_union` (`~155,533` galaxies).

Representation follow-up runs independently in Phases 5–6. Keep `c4_lejepa_d4` fixed for generator comparisons; any later encoder checkpoint gets a new embedding dataset and a matched generation run. Frozen-probe AUC measures predictability from real images. Synthesis, control specificity, and out-of-distribution validity require the tests below.

### 3. Primary literature and citation audit

Here, **NFE** counts effective generator-network evaluations per image. A solver step can require multiple evaluations. A batch containing both conditional and unconditional branches performs two branches of model work even if it is one host call. A decoder, reference encoder and rendering cost are reported separately. FID values below describe the authors' tasks and configurations.

| Source | Verified result or method | Implication for Galaxy-JEPA |
|---|---|---|
| Balestriero & LeCun, *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics* (first posted November 2025) | Predictive representation learning with Sketched Isotropic Gaussian Regularization (SIGReg). The authors analyse representation statistics under their assumptions and encourage Gaussianity with projected one-dimensional tests. | Projector regularisation does not certify an isotropic mean_b11 population, editable axes or a Gaussian prior for sampling conditions. Use empirical support checks. [Primary paper](https://arxiv.org/abs/2511.08544) |
| Lipman et al., *Flow Matching for Generative Modeling* (first posted October 2022, ICLR 2023) | Simulation-free velocity regression during training for chosen probability paths. The learned ODE is ordinarily solved during sampling. | Use it as both the controlled baseline and optional teacher. Compare against a converged solver and at matched NFE. [Primary paper](https://arxiv.org/abs/2210.02747) |
| Boffi, Albergo & Vanden-Eijnden, *Flow map matching with stochastic interpolants: A mathematical framework for consistency models* (June 2024 preprint, TMLR 2025) | Learns a two-time map using direct training or velocity-field distillation. The revised paper reports comparable quality with a 10–20× generation-time reduction in its CIFAR-10 and ImageNet-32 experiments. | This is the mathematical reference for interval composition and teacher controls. The earlier short title refers to the same arXiv record. [Revised paper](https://arxiv.org/abs/2406.07507v2), [TMLR record](https://openreview.net/forum?id=cqDH0e6ak2) |
| Song et al., *Consistency Models* (2023), and Frans et al., *One Step Diffusion via Shortcut Models* (2024 preprint) | Consistency models learn an endpoint map along a trajectory, with distinct distillation and standalone training routes. Shortcut Models condition on step size and bootstrap a larger jump with smaller ones. | Useful comparisons for endpoint-only learning versus a reusable interval map. An endpoint-only student cannot be composed as a two-time map. [Consistency Models](https://arxiv.org/abs/2303.01469), [Shortcut Models](https://arxiv.org/abs/2410.12557v3) |
| Geng, Deng, Bai, Kolter & He, *Mean Flows for One-step Generative Modeling* (May 2025 preprint, NeurIPS 2025) | Learns interval-average velocity using a derivative identity. Reports 3.43 FID on class-conditional ImageNet-256 at 1 NFE, with the generator trained without distillation or pretrained flow weights. | Use the identity as the derivative-based control. The benchmark uses a pretrained image tokenizer/decoder and guidance in the recipe. [Primary paper](https://arxiv.org/abs/2505.13447), [NeurIPS paper](https://papers.nips.cc/paper_files/paper/2025/file/6d13e085b79d454da5910e4ca82a3d9d-Paper-Conference.pdf) |
| Luo, Yuan & Liu, *SoFlow: Solution Flow Models for One-Step Generative Modeling* (17 Dec 2025 first preprint, ICLR 2026) | Bi-time solution map, with a flow-matching diagonal and finite-difference solution consistency, without a training JVP in the consistency term. The paper compares SoFlow and original MeanFlow using matched DiT sizes and epoch counts. XL/2 gives 2.96 versus 3.43 at 1 NFE on ImageNet-256 in the reported settings. | Strong match to the earlier recollection and the first candidate here. This comparison is to original MeanFlow, and it establishes neither a win over iMF nor a general advantage over converged flow matching. [Primary paper, §4–5](https://arxiv.org/html/2512.15657v2), [author code](https://github.com/zlab-princeton/SoFlow) |
| Geng, Lu, Wu, Shechtman, Kolter & He, *Improved Mean Flows: On the Challenges of Fastforward Generative Models* (1 Dec 2025 first report, May 2026 revision) | Recasts the regression on instantaneous velocity, using predicted average velocity and a JVP with a learned marginal-velocity tangent. Adds flexible guidance and in-context conditioning. Reports 1.72 FID at 1 NFE and 1.54 at 2 NFE on ImageNet-256. The 1.72 XL/2 generator is 610M parameters, before decoding. | Generator training from scratch is compatible with an external pretrained image codec. A compact FiLM U-Net and continuous embeddings are adaptations. Preserve the distinction between original MeanFlow and iMF when testing. [Primary paper, §4–5 and Appendix A](https://arxiv.org/abs/2512.02012v2) |
| Boffi, Albergo & Vanden-Eijnden, *How to build a consistency model: Learning flow maps via self-distillation* (NeurIPS 2025) | Distinct follow-up to FMM with Eulerian, Lagrangian and Progressive formulations. Lagrangian self-distillation removes the need for a pretrained teacher and avoids spatial derivatives and small-step bootstrapping in the authors' formulation. | Scratch-training alternative if SoFlow's schedule is brittle. Prefer the paper's tested algorithm over a new hybrid. [Primary paper](https://arxiv.org/abs/2505.18825v2), [author code](https://github.com/nmboffi/flow-maps) |
| Sabour, Fidler & Kreis, *Align Your Flow: Scaling Continuous-Time Flow Map Distillation* (2025, NeurIPS) | Distils a pretrained flow or diffusion model with continuous-time flow-map objectives. Includes guidance and optional adversarial refinement. | Relevant if a strong teacher is already available. Track teacher training as part of total cost. [Conference record](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d79ac139911df25d27f14bbf008deaee-Abstract-Conference.html), [author project](https://research.nvidia.com/labs/toronto-ai/AlignYourFlow/) |
| Han, Li, Guo, Xu, Ermon & Candès, *One-Step Generative Modeling via Wasserstein Gradient Flows* (12 May 2026 first preprint) | Sinkhorn-driven evolution of the training distribution compressed into a static one-evaluation generator. Reports 1.29 FID at XL/2 on class-conditional ImageNet-256, and roughly 100× faster sampling in its comparison with similarly scoring multistep diffusion models. Mode-coverage evidence includes a controlled FFHQ imbalance experiment. | A research alternative with a different distributional objective. It does not supply native two-time composition. The published recipe uses feature-space machinery, guidance and an image decoder. The reported speed ratio does not establish browser latency. Continuous high-dimensional conditions make within-condition distribution matching a separate research problem. [Primary paper, Table 3 and §§4.2–4.3](https://arxiv.org/html/2605.11755v2) |
| Shou, *ODE-free Neural Flow Matching for One-Step Generative Modeling* (7 Apr 2026 preprint) | OT-NFM learns a static map with transport pairings to address mean collapse under naive random pair regression. Demonstrations include MNIST and CIFAR-10. | A useful coupling ablation, with new work required to respect continuous embedding conditions. An unconditional minibatch OT pairing need not preserve the intended conditional distribution. [Primary paper](https://arxiv.org/abs/2604.06413) |
| Goldstein, Uppal, Singhal, Puli & Ranganath, *Flow Map Learning via Nongradient Vector Flow* (ICLR 2026, arXiv posted 29 July 2026) | SGFlow uses stop-gradient learning dynamics and trains a map with implied velocity. The arXiv report identifies its best relative FID at ten CIFAR sampling steps and says no method wins at every tested count. | July is the arXiv posting date. The paper's stationary-point result under its assumptions cannot predict a 1-NFE galaxy win. [Conference paper](https://openreview.net/forum?id=C1bkDPqvDW), [arXiv](https://arxiv.org/abs/2607.26398) |
| Zhou, Ermon & Song, *Inductive Moment Matching* (2025) | Single-stage distribution-level method. Its abstract reports 1.99 FID at eight sampling steps on ImageNet-256 and 1.98 at two on CIFAR-10. | A useful reminder to read step counts together with guidance and the number of evaluations. [Primary paper](https://arxiv.org/abs/2503.07565) |

SoFlow is an especially close match to the earlier description. The exact lost paper remains unidentified. Comparisons across the table mix tokenizers, architectures, compute, FID protocols and guidance. Use these reports to choose experiments and report Galaxy-JEPA results in a separate table with local measurement conditions.

**Astronomy precedent.** Galaxy Zoo 2 documents branching morphology questions and volunteer votes. Galaxy Zoo DECaLS and DESI illustrate how survey depth, labels and imaging selection change the morphology distribution. Ravanbakhsh et al. generate conditionally with VAEs and GANs. Lanusse et al. include a physical PSF and noise observation model for science-oriented simulation. Ma et al. use Galaxy Zoo morphology conditions with diffusion. These precedents motivate label-conditioned and observation-aware controls. The combination tested here is frozen LeJEPA embedding conditioning, finite-interval inference and fixed-seed browser traversal. This brief makes no priority claim for any individual component. [Galaxy Zoo 2](https://arxiv.org/abs/1308.3496), [Galaxy Zoo DECaLS](https://arxiv.org/abs/2102.08414), [Galaxy Zoo DESI](https://arxiv.org/abs/2309.11425), [Ravanbakhsh et al.](https://arxiv.org/abs/1609.05796), [Lanusse et al.](https://arxiv.org/abs/2008.03833), [Ma et al.](https://arxiv.org/abs/2506.16233)


#### What the LeJEPA objective supplies

In the paper's implementation, let $h_{iv}$ be the projected embedding of view $v$ of object $i$, and $g_i$ the mean over its global views. The predictive term averages $\|h_{iv}-g_i\|_2^2$ across objects and views. It is combined with per-view SIGReg, which compares projections across objects to a standard normal. For a unit projection vector $a$, the empirical characteristic function $\frac{1}{B}\sum_i \exp(\mathrm{i}\omega a^\top h_{iv})$ is compared with $\exp(-\omega^2/2)$ over frequencies, then the test is aggregated over projections. This is a compact description of the objective. Use the checked-in implementation to reproduce projection sampling and quadrature. The paper separately reports Galaxy10 **classification** after in-domain pretraining versus general-domain transfer (including DINOv2/v3). The C4 probe screenshot describes a separate project experiment. Neither establishes how a frozen feature behaves as a generator condition. [LeJEPA v3, §§4–5 and §6.3](https://arxiv.org/html/2511.08544v3)

### 4. Mathematical specification

Use **noise at t = 1, data at t = 0** in code, training, export and browser. Let $x$ be a training image tensor or a frozen codec latent, $c$ its fixed condition, and $e\sim\mathcal N(0,I)$ independently sampled at the same shape as $x$. Use $y$ to denote a noisy state. The desired endpoint sampler pushes the noise distribution towards the conditional image distribution.

#### 4.1 Conditional flow matching baseline

$$
y_t=(1-t)x+t e,\qquad d=e-x,\qquad
v^\star(y,t,c)=\mathbb E[d\mid y_t=y,t,c].
$$

$$
\mathcal L_{\rm FM}=\mathbb E\big[\operatorname{mean}\!\left((v_\theta(y_t,t,c)-d)^{\odot 2}\right)\big],\qquad
\frac{dY_t}{dt}=v_\theta(Y_t,t,c),\quad Y_1=e.
$$

In the loss, take the mean of the squared elementwise error. The training line segment supplies a regression sample. Its endpoint $x$ is generally different from the endpoint obtained by integrating the marginal velocity from that particular $e$. Euler goes from $t$ to $s$ with $Y_s=Y_t+(s-t)v_\theta(Y_t,t,c)$. Heun evaluates both ends of an interval and costs two evaluations per interval unless the implementation explicitly changes the endpoint rule. Count actual calls. Use a tight-solver or step-doubling reference and check that the evaluation metrics and teacher targets stabilise. Cache the actual tolerance and NFE distribution.

A pixel-regression student trained directly on independent $(e,x)$ pairs conditioned on $c$ has MSE optimum $\mathbb E[x\mid c]$. Use the pair to construct $y_t$ and $d$, or use a **coupled** target such as the teacher trajectory for that exact seed. This distinction is critical to seed diversity.

#### 4.2 Two-time map and SoFlow-style training

Let $\Phi_{t\rightarrow s}(y;c)$ be the state at $s\le t$ starting from $y$ at $t$, with $c$ held constant. The true map obeys the boundary and composition laws and the source-time transport equation, when the field is sufficiently regular.

$$
\begin{aligned}
\Phi_{t\to t}(y;c)&=y,\\
\Phi_{t\to s}(y;c)&=\Phi_{\ell\to s}(\Phi_{t\to\ell}(y;c);c),\quad s\le\ell\le t,\\
\partial_t\Phi_{t\to s}(y;c)+D_y\Phi_{t\to s}(y;c)\,v^\star(y,t,c)&=0 .
\end{aligned}
$$

The last line means $\partial_t\Phi + D_y\Phi\,v^\star = 0$ at fixed destination $s$ and condition $c$. The first law is exact in the proposed parameterisation. Composition is a test for a learned map.

$$
f_\theta(y,t,s,c)=y+(s-t)U_\theta(y,t,s,c).
$$

For a linear path and unweighted loss, the diagonal $U_\theta(y_t,t,t,c)$ regresses to $d$. For a finite interval with $s<\ell<t$, construct the detached target by moving the training state to $\ell$ with the pair velocity, then evaluating the same map from $\ell$ to $s$.

$$
y_\ell'=y_t+(\ell-t)d,\qquad
\mathcal L_{\rm SC}
=\mathbb E\,\frac{w}{n}\left\| f_\theta(y_t,t,s,c)
      -\operatorname{sg}\!\left[f_\theta(y_\ell',\ell,s,c)\right]\right\|^2.
$$

Here $n$ is the number of state components and $\operatorname{sg}$ denotes stop-gradient. The update with $d$ equals the paired interpolant at $\ell$ for this linear schedule. It approximates the conditional velocity signal and does not turn that paired path into the learned ODE. Mix a diagonal fraction $\lambda$ and a consistency fraction $1-\lambda$. Pin the sampler, proximity schedule and loss weighting to the source for the paper-faithful comparator. In the paper's linear-map version, $|b(t,s)|=t-s$ and the weight has base $1/[(t-\ell)(t-s)]$ and adaptive factor $(\mathrm{MSE}/(t-\ell)^2+\epsilon)^{-p}$.

**Numerical guards and boundary sampling (critical under `bf16` and heavy-tailed astro stamps):**
- **Singularity guard as $\ell \to t$:** Under `bf16` autocast, rounding noise $\eta$ in $U(y_t,t,s) - U(y_\ell',\ell,s)$ scales the weighted consistency loss as $\frac{t-s}{t-\ell}\eta^2$, which diverges as $\ell \to t$. Compute `prediction`, `target`, `mse`, and `weight` strictly in **float32**, enforce minimum interval widths $t - \ell \ge \delta_{\min}$ (`1e-3` in FP32, `5e-3` under `bf16` autocast) and $t - s \ge 2\delta_{\min}$, and cap the effective weight $w \le w_{\max}$ (or enable adaptive $p \in \{0.5, 1.0\}$ once the curriculum narrows $t - \ell$; uncapped $p = 0$ with a shrinking curriculum risks gradient spikes on bright-core galaxies). For the first smoke test use a 3:1 diagonal-to-consistency split with $p = 0$, a guarded base weight, and logged effective weight quantiles.
- **Explicit endpoint mass:** Continuous ordered sampling on $0 \le s < \ell < t \le 1$ assigns zero probability to the 1-NFE inference point $(t=1, s=0)$ and to $s = 0$ generally. Allocate explicit endpoint mass (e.g. `p_endpoint = 0.10–0.25` placing $s = 0$, including a slice at $(t=1, s=0)$) in the base recipe.
- **Exact micro-batch stratification & FM warmup:** Rather than random per-sample Bernoulli splitting (which can drop to `0–1` interval items in a small micro-batch), stratify every micro-batch deterministically (`B_fm = round(lambda_fm * B)`, `B_sc = B - B_fm`, requiring `B_sc >= 4`), and optionally run a short 100% FM warmup (first 5–10% of updates) so the detached consistency target is not pure random noise at step 0. A separate EMA copy for evaluation is an optional generator choice, distinct from both the detached target and the C4 encoder setup. [SoFlow §4.2, Appendix A and training pseudocode](https://arxiv.org/html/2512.15657v2)

```text
training_minibatch(x, c, config):
    e = gaussian_like(x)
    d = e - x
    # Exact per-microbatch stratification (requiring B_sc >= 4)
    B_fm = round(config.lambda_fm * batch_size)
    diag_idx, sc_idx = slice(0, B_fm), slice(B_fm, batch_size)
    # Diagonal flow-matching subset (float32 loss)
    t = sample_diagonal_time(config, len(diag_idx))
    y = (1 - t) * x[diag_idx] + t * e[diag_idx]
    loss_diag = mean(square(U(y, t, t, c[diag_idx]).float() - d[diag_idx].float()))
    # Interval solution-consistency subset (with explicit s=0 endpoint mass & delta_min guard)
    t, s, ell = sample_ordered_times_guarded(config, len(sc_idx), update_index)
    y = (1 - t) * x[sc_idx] + t * e[sc_idx]
    moved = y + (ell - t) * d[sc_idx]
    prediction = y.float() + (s - t) * U(y, t, s, c[sc_idx]).float()
    target = stop_gradient(moved.float() + (s - ell) * U(moved, ell, s, c[sc_idx]).float())
    mse = reduce_mean_over_state(square(prediction - target))
    loss_interval = mean(capped_weight(mse, t, s, ell, config) * mse)
    update with lambda_fm * loss_diag + (1 - lambda_fm) * loss_interval

generate(c, seed, N):
    state = gaussian_for_seed(seed, state_shape)  # float32
    for j = 0 .. N-1:
        t = 1 - j / N
        s = 1 - (j+1) / N
        state = state + (s - t) * U(state, t, s, c).float()  # unclamped velocity step
    return codec_decode_or_identity(state)
```

Use per-example broadcast time tensors. In reproduction mode, implement the exact paper weighting and time schedule and pin the reference code revision. For one NFE the endpoint is $e-U_\theta(e,1,0,c)$. Measure all three schedules from the same $e$. A constant-field test must yield $e-v$ on every schedule and exact diagonal identity. For a stronger analytic test, use $v(y)=a y+b$ with real $a\neq0$; the map is $\exp(a(s-t))(y+b/a)-b/a$. Test sign, composition, time-input order, JVP direction and export with this field. Also train on a synthetic conditional mixture with two modes per condition. Check coverage and condition swaps so the smoke test catches collapse and ignored conditions.

#### 4.3 MeanFlow and improved MeanFlow

Define the forward-time average along the trajectory terminating at $Y_t=y$, even though sampling runs backward.

$$
u(y,t,s,c)=\frac{1}{t-s}\int_s^t v^\star(Y_\tau,\tau,c)\,d\tau,\qquad
\Phi_{t\to s}(y;c)=y-(t-s)u(y,t,s,c).
$$

$$
v^\star(y,t,c)=u(y,t,s,c)+(t-s)\,[\partial_t u + D_yu\,v^\star(y,t,c)].
$$

Differentiate along the trajectory at fixed $s,c$. At $s=t$ the continuous extension gives $u=v^\star$. In original MeanFlow use the sampled pair velocity $d$ as the JVP tangent's state component, and train $U_\theta$ against the detached $d-(t-s)J_\theta$. In the simplest iMF variant use the model's diagonal $U_\theta(y,t,t,c)$ as the tangent's state component. With input order $(y,t,s,c)$, the tangent is $(v_\theta,1,0,0)$. Train $V_\theta=U_\theta+(t-s)\operatorname{sg}(J_\theta)$ against $d$. This gives an instantaneous velocity regression with a model-based tangent. The paper also tests a training-only velocity head and guidance conditioning. Use autodiff JVP in the training runtime and check it against finite differences on smooth toy functions. Export only the average-velocity head. The inference sampler is the same signed interval update as above. [MeanFlow](https://arxiv.org/abs/2505.13447), [iMF Algorithm 1 and §4](https://arxiv.org/html/2512.02012v2)

#### 4.4 Optional supervised map distillation

Train the conditional FM teacher first and freeze its weights. For sampled $(y_t,c,t,s)$, solve the teacher ODE to $s$ with the same condition. Use endpoint-seeded intervals starting at $t=1$ and interior intervals. For interior intervals, measure the effect of drawing $y_t$ from the training interpolant versus teacher rollouts, including states visited by the student if rollout drift becomes a problem.

$$
\mathcal L_{\rm distill}=\mathbb E\left[\frac{1}{n}
 \| f_\theta(y_t,t,s,c)-\operatorname{sg}\!\left[\operatorname{Solve}(v_T,y_t,t,s,c)\right]\|_2^2\right].
$$

For very short intervals either use a separate velocity loss or apply a guarded residual target. Cache teacher solutions only with full keys for sample or seed, condition, times, checkpoint hash and solver. An endpoint-only version trains exactly $f_\theta(e,1,0,c)$ and cannot act as the multi-interval student. This simple supervised map objective is a project baseline. It does not implement all of Align Your Flow or Lagrangian Self-Distillation.

### 5. Data and model contract

**Native-grid SDSS DR17 cutouts (verified in codebase).** The `pretrain_v2` / `probe_v2` corpora (`src/galaxy_jepa/data/sources.py`, `docs/spec/data.md`, `configs/pretrain_v2.yaml`) are already cut directly from SDSS DR17 calibrated frame FITS (`frame-{band}-{run:06d}-{camcol}-{field:04d}.fits.bz2`, 3 bands **`(g, r, i)`** in calibrated **nanomaggies**) via `astropy.nddata.Cutout2D(..., size=256, mode="partial", fill_value=0.0)` at the **native `0.396″/px` camera scale with zero rebinning** (footprint **`101.376″ × 101.376″`**, holding `2.5·R_petro` unclipped for `98.62%` of galaxies, white sky lag-1 autocorrelation `0.026`). Therefore C4’s `256 × 256` input and the native survey target already share the exact same pixel grid. For any future survey or release, keep encoder and generator geometry independently versioned, store cutout `H × W`, WCS scale/orientation, footprint, band recipe, and PSF/seeing metadata, and exclude unverified resized assets from native-resolution validation.

**Target representation, exact inversion, and heavy-tailed astronomical dynamic range.** The baked `TensorCache` (`stamps.f16`, `normalisation_hash = 246d8de6ba9a...`, `AsinhStretch(q=4.0, flux_scale=(1,1,1))` → `Normalise` in `src/galaxy_jepa/data/transforms.py`) defines a closed-form bijection with calibrated nanomaggies $F_c$:

$$
x_c = \frac{\operatorname{arcsinh}(4 F_c)/\operatorname{arcsinh}(4) - \mu_c}{\sigma_c},\qquad
F_c = \frac{1}{4}\sinh\!\big(\operatorname{arcsinh}(4)\cdot(\sigma_c x_c + \mu_c)\big),
$$

with $\mu = (0.00945965,\, 0.01631342,\, 0.02315848)$, $\sigma = (0.08040294,\, 0.11002027,\, 0.14313120)$, and $\operatorname{arcsinh}(4) \approx 2.09471255$. Training directly in `stamps.f16` space (or a smooth, variance-matched bijective rescaling of it) gives zero-mismatch differentiable re-encoding through C4 and `supervised_vit_s16`, exact inversion to linear nanomaggies $F_c$ for `statmorph` ($r$-band `c = 1`, `gain = 900 e-/nMgy`), and **fixed-scale deterministic RGB tone-mapping** on $F_c$ (Lupton/asinh with frozen stretch constants — **never** per-image `[p2, p98]` percentile clipping, which causes contrast flicker during slider drags).

Incorporate four hard-won findings from the repository’s earlier astronomical diffusion pilot (`docs/almagest/diffusion_checks.md`, `diffusion_smoke.md`):
1. **Heavy-tailed dynamic range & unit variance:** Unlike `[0, 1] → [-1, 1]` natural RGB, `stamps.f16` has sky near `x ≈ [-0.12, -0.15, -0.16]` (native noise $\sigma_{\text{sky}} \approx (0.395, 0.466, 0.598)$) and bright galaxy cores reaching `+15` to `+50+`. Keep channel variance matched to `~1.0` (shrinking to $\sigma = 0.44$ shifts log-SNR by `-1.6` and drowns sky-level structure).
2. **No asymmetric $x_0$ clamping during sampling:** Asymmetric clamping caused `+1.2σ` brightness bias and `77%` colour-cast offsets in the repo’s diffusion smoke run, whereas unclamped velocity steps dropped offsets to `0%` and mean bias to `-0.04`. Keep flow/SoFlow updates unclamped.
3. **Core-vs-arm MSE dominance:** Bright core pixels (`x ≈ 30`) carry ~1000× the unweighted squared-error gradient of faint spiral arms (`x ≈ 1`), while `83.6%` of pixels are sky. Pre-register an explicit target-space / loss ablation: **(a)** raw `stamps.f16` vs unit-variance secondary `asinh(x/s)` core compression, and **(b)** Pseudo-Huber / adaptive-$p$ weighting on FM as well as SC.
4. **Data hygiene — frame padding & bad-run outliers:** Exclude the **`871` extreme-energy bad-run outlier IDs** (`runs/exp_v1/outlier_ids_pretrain_v2.json`, SDSS runs `1000/2194/5181`). Crucially, **`13.8%` (`114,370`) of `pretrain_v2` stamps carry SDSS frame-boundary `0.0`-flux edge padding** (`src/galaxy_jepa/data/validity.py`, `docs/spec/data.md`, median `11.8%` of frame). Generator training **must** either exclude edge-padded stamps (`~698k` full-frame stamps) or mask `~validity_mask(x)` out of pixel losses so the generator never learns to synthesise black frame borders. Also monitor the `2.4%` real stamps with outer-ring sky shifts `> 0.3` and log per-band outer-ring sky mean, SD, IQR, MAD noise, and `% > 1σ` offset every 10k steps (flagging IQR `> 3× real`, `> 25%` offset, or `|mean| > 0.2`).

**Treat sampling and angular resolution as separate checks.** Matching the array shape and `0.396″/px` scale establishes the sampling grid. Effective resolution also depends on the band and PSF or seeing (`psfWidth_r`). When PSF metadata vary substantially and are known, condition on them or evaluate in matched strata. For synthetic outputs with no point sources, test the effect of the observed PSF using appropriate model diagnostics and population-level comparisons, and report any limit on estimating a PSF from generated galaxies. For synthetic anchors without an observational coordinate, store the grid scale and orientation without assigning the output a real sky position. [Galaxy simulation precedent](https://arxiv.org/abs/2008.03833)

1. **Exact zero-leakage splits (`src/galaxy_jepa/data/splits.py`, `artifacts/exp_pooling_baselines.py`):** Cross-corpus disjointness on 64-bit `objID` (`assert_no_cross_corpus_leak`) is already enforced structurally (`pretrain_v2` ∩ `probe_v2` = ∅).
   - *Generator train:* `pretrain_v2` train split (`809,620` clean stamps after `871` outlier exclusion; `~698k` if also excluding `13.8%` edge-padded stamps).
   - *Validation / checkpoint selection / support-threshold calibration:* `pretrain_monitor` (`~16,477` galaxies minus the 64 `CollapseMonitor` IDs, never trained on by C4) for unlabelled fidelity + `probe_train`'s `is_val` slice (`~6,000` labelled GZ2 galaxies) for morphology validation.
   - *Final held-out evaluation (dual-tier):* **(a)** canonical union `probe_test` (`34,828` galaxies, including `20,000` with precomputed `statmorph` in `runs/almagest/axes_phys/b/statmorph.jsonl` and Simard/SDSS/kcorrect in `measures.npz`, unseen by C4, `supervised_vit_s16.pt`, and traversal fits), and **(b)** a **zero-selection-exposure audit slice** (e.g. `2,000` stratified anchors) from **`probe_v2 \ canonical_union`** (`~155,533` GZ2 galaxies never touched by any encoder selection or probe run).
2. Freeze `runs/exp_v1/c4_lejepa_d4/encoder.pt` and run deterministic eval-mode caching using `model.encode(x)` (`mean_b11`, 384-d float32). Store feature extraction configuration, encoder SHA-256, object IDs, normalisation hash (`246d8de6ba9a`), split, and sample metadata. Recompute a random sample online and assert exact parity (`max|Δ| < 1e-5`) with the cache.
3. **Stage-0 $D_4$ invariance audit & pose policy:** Because `c4_lejepa_d4` was trained with per-view $D_4$ (`view_d4=True`), first measure exact $D_4$ invariance (`mean cos(E(x), E(g·x))` over all 8 $g \in D_4$). If `mean cos >= 0.99`, applying random $D_4$ to target stamps $x$ while holding $c = E(x_{\text{orig}})$ fixed gives an exact 8× data multiplier and removes residual pose leakage, leaving the noise tensor $e$ to break rotational symmetry and pin orientation during fixed-seed sweeps. A reflected spiral changes apparent handedness; do not claim control of absolute position angle or chirality from a $D_4$-invariant representation. If pose drifts during sweeps, test explicit pose conditioning via $(\cos 2\mathrm{PA}, \sin 2\mathrm{PA})$ and a separate handedness field.
4. Estimate feature means and per-dimension scales on training data only and apply a variance floor. Pin them in the condition bundle. Use standardisation as the default and separate PCA or shrinkage whitening experiments. Preserve a transform ID on every cached embedding, traversal direction and anchor. Collect distributions of norms, distances and variance explained by candidate PCA ranks. Start with full 384-d features and let held-out conditioning and runtime determine compression.
5. Define condition sources in advance. Reference mode uses a deterministic feature from a real anchor. Atlas mode samples anchors from a versioned empirical bank of authorised embeddings or train-derived prototypes. For unrestricted seeds across the population, sample anchors via a documented survey or morphology prior. Distribution tests use held-out conditions. Evaluate pretraining and access constraints before publishing reference images or embedding banks.

**Initial network design & pre-registered iso-FLOP ablations.** Start with a 3-channel pixel U-Net with four stages at $H,H/2,H/4,H/8$ (`256 → 128 → 64 → 32`), widths $[32,64,96,128]$, one residual block per encoder and decoder stage and two bottleneck blocks (**`2.41 M` params, `9.64 MB` FP32 / `4.82 MB` FP16, `10.72 GMACs` / `21.4 GFLOPs` per NFE**). Begin with 3×3 convolutions, stride-2 downsample, nearest upsample plus convolution, 1×1 skip projections where required, additive projected skips, GroupNorm (`G = 8`), SiLU, and a linear output with the same shape as the input state.

**Receptive-field & bandwidth analysis at `256 × 256`:**
- The 4-stage conv-only bottleneck receptive field is **`141 px` (`55.8″`)** — smaller than the p95 `2.5·R_petro` galaxy diameter (**`177 px` / `70.1″`**, `docs/spec/data.md`) — which may limit global spiral-arm symmetry and consistent sky background across the `101.4″` stamp.
- Adding a 5th stage to `H/16 = 16 × 16` (`[32, 64, 96, 128, 128]`) plus **1 bottleneck self-attention block at `16 × 16`** (`4` heads, `D = 128`, matching ViT-S/16’s exact `16 × 16` spatial grid) increases parameters modestly to **`3.43 M` (`6.86 MB` FP16)** while being **slightly cheaper in compute (`10.64 GMACs`, `−0.7%`)** because moving the two bottleneck ResBlocks from `32²` to `16²` saves more MACs than the extra stage and `16²` attention cost — and gives a **global `256 × 256` receptive field**.
- Because **`68.7%` of MACs and `76%` of activation traffic** sit in the top two stages (`256²` and `128²`), pre-register two clean architectural ablations alongside the 4-stage baseline: **(a)** iso-FLOP **5-stage + `16 × 16` bottleneck attention**, and **(b)** a **2×2 pixel-unshuffle stem** (`128 × 128 × 12` → `256 × 256 × 3` pixel-shuffle output, cutting total MACs by **~3.5×** without a lossy VAE codec) as the first WebGPU speed fallback before training a spatial-latent codec.

Use small MLPs for embedding and time, projecting to width 128, followed by per-block affine modulation. For the map, embed both endpoints and their difference. Run convolutions over the native height and width. Where the U-Net needs multiples of eight, use reversible internal padding and crop the prediction back to the exact native shape before evaluation and export. Using the same components, the FM baseline can use the diagonal time pair. Normalisation and a channelwise affine supply a simple shared injection path.

$$
h'=\mathrm{GN}(h)\odot[1+\gamma(c,t,s)]+\beta(c,t,s).
$$

A conditional dropout experiment must use a distinct null embedding or explicit mask and log the fraction. Begin guidance-free. Test condition sensitivity before adding guidance. If guidance improves quality and is necessary at one NFE, train the guided map to represent the chosen guided field and, for variable guidance, include the scale at training. Blending two finite-interval outputs gives no general guarantee of recovering that field's solution. Evaluate quality and diversity versus scale and count two-branch CFG honestly. Estimate and report actual per-model parameters, operations and peak liveness before comparing. If context or spatial structure is inadequate, trial bottleneck attention or a compact DiT as a separate, export-profiled variant. [DiT primary paper](https://arxiv.org/abs/2212.09748)

**Latent alternative.** Train or validate a galaxy-domain convolutional codec at 4× or 8× downsampling with a small spatial latent (e.g. 4–8 channels). Freeze the encoder and decoder for the flow comparison. Cache scaled latents, export the inverse scaling, and use a fixed codec encoding convention such as posterior mean if using a VAE. Decode to the exact native cutout grid. Measure the reconstruction ceiling first by evaluating the same faint arms, bars, bulge structure, background metrics and spatial-frequency content on native-grid real images and their reconstructions. A smaller flow with a costly decoder can lose its latency advantage. Track generator NFE, decoder calls and total milliseconds. Use identical render and timing protocols for pixel and latent versions. [Latent Diffusion primary paper](https://arxiv.org/abs/2112.10752)

**Training defaults for a pilot.** Implement in the project's reference framework. If no implementation exists, use PyTorch. Start with AdamW at $2\times10^{-4}$, warmup then cosine decay, effective batch 64 via accumulation as needed, and gradient-norm clipping at 1. Treat these as pilot settings. Report learning rate, updates, images seen, gradient accumulation, precision, hardware-hours and sampler cost. Prefer bf16 where available for heavy operators, and float32 for losses, interval divisions and sensitive reductions. Compare equal images seen and also equal wall-clock compute where practical. Store optimiser, schedule, scaler, RNG states, sampler progress, EMA if used, and data manifest with resumable checkpoints. Store generated grids for common conditions/seeds, interval-binned loss and drift, and independent morphology scores. Use validation for selection and report the selection rule before opening the final test set.

### 6. Fixed-noise morphology traversal

Reserve the terms **condition** $c$, **noise** $e$, and **codec latent** $x$ for distinct tensors. Store an anchor $(c_0,e)$ and one or more validated condition directions $\{q_i\}$ in a named coordinate system. Compute each single-axis or simultaneous multi-axis slider point (`z = z_0 + Σ α_i v_i`) directly from the same anchor and the same Gaussian tensor:

$$
c_{\boldsymbol\alpha}=c_0+\sum_i \alpha_i q_i,\quad
\hat x_{\boldsymbol\alpha}=\operatorname{Decode}\!\left(f_\theta(e,1,0,c_{\boldsymbol\alpha})\right),
\quad
\hat c_{\boldsymbol\alpha}=T(E(\hat x_{\boldsymbol\alpha})).
$$

Decode is identity for the pixel model, apart from canonical inverse preprocessing for the encoder and display. For few-step generation, compose maps at a fixed $c_{\boldsymbol\alpha}$ during each generation. Keep weights, noise, inference schedule and rendering transform fixed across a given sweep. A drag that returns to the same position must return the same output to backend tolerance. This defines a common-noise coupling across conditions. Multiple equally plausible couplings exist and the conditional training objective alone does not identify which attributes will remain stable.

**Learn and qualify directions.**

1. Fit ridge or logistic probes using training embeddings (`probe_train`) with survey-appropriate eligibility masks and vote counts. Begin with bar strength, bulge prominence, winding among eligible spirals, and rest-frame colour ($g - r$). Treat arm count as ordinal or categorical as appropriate. Report uncertainty and define the physical orientation of the direction. Validate each attribute singly before testing multi-axis compositions $\sum_i \alpha_i q_i$.
2. **Primary on-manifold direction ($\Sigma w$ vs $w$, grounded in `artifacts/almagest_spiral.py` & `almagest_axes.py`):** In correlated `384`-d embeddings, the discriminative probe filter $w$ (covector) points off-manifold, whereas the **Haufe forward pattern** $q = \Sigma w / (w^\top \Sigma w)$ follows the conditional mean $\mathbb E[z \mid d]$ inside the real data manifold while preserving exact predictor-unit scaling ($w^\top q = 1$). Fit $\Sigma w$ on `c4_lejepa_d4` `mean_b11` embeddings after the repository’s 20-column `S.Cleaner` rank/normal-score nuisance removal (`petroRad_r`, `modelMag_r`, `snr_r`, `psfWidth_r`, `specz`), and compare against naive filter $w / (w^\top w)$ and the Almagest piecewise spline $\gamma(d)$ on $k$-NN support distance, independent target slope, and off-target nuisance drift. Quantile-calibrate $\alpha_i$ on supported real examples, and repeat fits after any embedding transform change. Probe-orthogonality in feature space leaves nonlinear and image-level entanglement possible.
3. **Continuous adjustable morphological prior ($\lambda$) — Realistic → Extrapolative → Unrestricted:** Calibrate a local support test with held-out real points using the distance to the $k$-th training neighbour in fixed standardised coordinates, with thresholds estimated by survey and morphology strata where counts permit. Log $k$-NN distance percentile, Mahalanobis radius, and anchor-to-edit displacement — especially under **multi-slider combinations** $\sum_i \alpha_i q_i$. Rather than hard-blocking all out-of-distribution edits, treat the empirical distribution as a **continuous, user-adjustable soft prior $\lambda$** (independent of source-preservation weight $\beta$) spanning three regimes:
   - **`Realistic` (high $\lambda$, default for observational benchmarks):** keeps samples within calibrated local $k$-NN support and bounded quantile sweeps.
   - **`Extrapolative` (moderate $\lambda$):** permits rare morphologies, unusual combinations, and extended traversal along learned axes (`1σ → 3σ`).
   - **`Unrestricted` (minimal $\lambda \to 0$):** unlocks deliberately extreme, exaggerated, or physically implausible sweeps (e.g. `±6σ`, counterfactual combinations) while keeping strict numerical safety guards (finite checks, no `NaN`/`Inf` blow-ups) and showing a live extrapolation badge ($k$-NN distance / Mahalanobis radius).
   - **Evaluation in extreme regimes:** Do **not** evaluate intentional extrapolation solely via FID/Galaxy-FD against real SDSS galaxies (which penalises successfully producing out-of-distribution morphologies!). Evaluate structural coherence, requested attribute monotonicity, preservation of unrelated attributes, numerical stability, and visual quality separately from observational realism. See [`docs/spec/language_steering_and_view_editing_brief.md`](language_steering_and_view_editing_brief.md) §6.7 & §9A for full unrestricted exploration, procedural counterfactuals, and hybrid neural-procedural extensions. Global norm alone misses holes in the embedding distribution.
4. Evaluate full sweeps across held-out anchors and repeated seeds. Plot the intended response, neighbouring feature scores and independent measured properties. For winding and count, require spiral visibility and track dropouts separately. Compare fixed-noise, resampled-noise and random-direction sweeps matched in displacement. Check continuous image changes, target monotonicity and nuisance drift at a similar achieved target effect. Allow coherent changes in coupled properties when scientifically expected and report them. Do not label a slider a physical intervention from a visually smooth sweep alone.
5. An edited condition may remain near the real embedding bank while its generated image falls outside the observational population. Apply image-level quality tests too. Distinguish the resulting synthetic variant from reproduction of the anchor object.

**Optional consistency regulariser.** Start with weight zero. Later, on an endpoint branch with independent Gaussian noise and real in-support conditions, apply $\mathcal L_{\rm emb}=\mathbb E[\|T(E(\hat x))-c\|_2^2/m]$ for $m=\dim c$, or use a restricted feature subspace. Freeze $E$'s parameters but allow gradients through its input and the decoder. Compute in a differentiable canonical image pipeline. Compare with matched initialisation, model and data budget at zero auxiliary weight. Require independent observer agreement and diversity checks, since a generator can exploit evaluator features or collapse towards one image per condition. Keep classifier scores from that same encoder as diagnostics.

### 7. Evaluation and experiment matrix

Use the same held-out anchor set, seed table, image transforms and native survey profile across samplers. Compare every generated stamp with real controls at matching grid, angular footprint, band configuration and seeing stratum. Report metrics separately by survey product before pooling. Fix a small validation panel early. Use a larger preregistered final panel, with its object count and confidence intervals reported. A practical pilot is 1,000 anchors × 4 seeds if available, with a smaller repeated subset for full sweeps and enlarged stratified slices for rare features. If the pilot is smaller, carry intervals and measurement counts through every comparison. Keep final ranking on data unseen during model selection. Cluster bootstrap over anchors for nested seed replicates, and report training-seed variation separately.

| Experiment | Question | Required controls |
|---|---|---|
| FM at Euler 1/2/4 NFE and high-NFE solver | Does a learned short jump help at equal NFE, and what is the local quality ceiling? | Same state space, width, condition and reference seeds. Add Heun at matched even NFE where appropriate. Report solver convergence. |
| SoFlow-style 1/2/4 NFE | Does the interval objective improve the quality–latency curve? | Exactly the same checkpoint across its three schedules. Compare adjacent split composition on seeds and interior states. |
| Conditional vs shuffled/null vs votes | Is the generator using the embedding, and what does it add over explicit morphology labels? | Match shuffled conditions within comparable survey strata. Train a null or unconditional baseline and a vote/fraction-conditioned baseline with valid-task masks and comparable data. |
| Real-condition resampling | Does the seed contribute valid variation at fixed embedding? | Multiple seeds per anchor, plus matched real-neighbour variation as context. Include train-nearest-neighbour and anchor-similarity checks. |
| Fixed-seed versus resampled traversal | Does fixed noise improve specificity or visual continuity? | Same $\alpha$ range and support. Real-neighbour, random-direction and seed-only controls. Analyse distance to support, drift and intended scores together. |
| Pixel versus latent codec | Which has better time at comparable quality? | Include real-image codec round trips, decoder latency and download size. |
| iMF or teacher student | Can another objective improve the deployment frontier? | Same architecture and frozen features where possible. Account for JVP cost or the teacher's train and target costs. |
| Optional conditioning ablations | What changes when pooling, PCA, D4 policy, guidance or consistency loss changes? | Change one factor per small controlled run. Repeat promising configurations across independent training seeds. |

**Image fidelity and coverage.** Compare marginal fidelity, stratified conditional fidelity and rare-mode recall. As the primary named domain feature space for **Galaxy-FD** and **Galaxy-KID** (avoiding mislabelling as ImageNet FID), use the frozen `384`-d `gmask25_b11` representation of our already-trained, independent **`runs/exp_v1/phase2_pooling/supervised_vit_s16.pt`** (zero shared training weights or pretraining data with C4), applied identically to real and synthetic samples. Natural-image FID/KID can serve as supplementary diagnostics when sample size and preprocessing are disclosed. Fit no metric using test labels. Inspect the closest train images with multiple representations and pixel-space checks. Include real-vs-real split values, confidence intervals and a precision/coverage assessment, so a narrow sharp-looking generator does not pass on appearance alone. [FID primary paper](https://arxiv.org/abs/1706.08500), [KID primary paper](https://arxiv.org/abs/1801.01401)

**Morphology and survey fidelity (non-circular repo evaluators).**
- **Independent GZ2 & physical classifier (`runs/exp_v1/phase2_pooling/supervised_vit_s16.pt`):** Scores held-out anchors and synthetic stamps on 8 GZ2 morphology tasks (`0.8807` median real AUC) and 4 physical targets (`0.9091` partial $\rho$). **Masking contract:** because `supervised_vit_s16.pt` pools block-11 tokens via `m25 = galaxy_token_mask(petroRad_r, k=2.5)` and synthetic stamps have no catalogue `petroRad_r`, report **both** (a) *paired anchor aperture* (anchor’s `m25` applied to both real and synthetic stamps) and (b) *size-free / sweep aperture* (recomputing `m25` from image-measured `statmorph` `rpetro_circ * 0.396`, or evaluating identically with the fixed `global_box_frac = 0.40` mask) so size drift during edits cannot hide behind a frozen mask.
- **Independent physical morphology (`statmorph 0.7.3` via `artifacts/axes_b_statmorph.py`):** Invert generated `stamps.f16` outputs back to linear $r$-band nanomaggies ($F_r$, `0.396″/px`, `gain = 900 e-/nMgy`, matched Gaussian PSF from `psfWidth_r`) and measure `gini`, `m20`, `concentration`, `asymmetry`, `smoothness`, `sersic_n`, `sersic_rhalf`, `sersic_ellip`, `rpetro_circ`, `sn_per_pixel`, outer-ring sky noise, spatial power spectra, and segmentation/Sérsic failure rates (`flag > 0`, `flag_sersic > 0`), compared directly against the `20,000` real `probe_test` measurements in `runs/almagest/axes_phys/b/statmorph.jsonl`. Report calibration and eligibility per branch, stratify by apparent size, magnitude, redshift, seeing, or S/N, and evaluate sweep responses under both raw Spearman and `axes_b.partial` controlling for image-measured size/flux/S/N and anchor seeing/redshift. Note that $R_{90}/R_{50}$ and `statmorph` $5\log_{10}(r_{80}/r_{20})$ measure distinct concentration proxies and must keep distinct names. [statmorph methodology](https://arxiv.org/abs/1809.08239), [Simard et al. catalogue](https://arxiv.org/abs/1107.1518)

**Traversal metrics.** Quantify sign agreement and slope for the intended attribute, monotonicity by Spearman correlation or adjacent-sign fraction, and effects relative to noise-only variation and held-out real spread. Report an attribute-by-direction response matrix and off-target effects with paired intervals. Audit image differences after common centring and inspect for image swaps, changes in pose, background jumps, altered colour, vanishing spiral structure, temporal flicker and tilt or crop artefacts. Compute a second response matrix with independent image measurements. Re-encoding agreement, $\cos(\hat c,c)$, supports a consistency diagnosis. A separate evaluator supplies the evidence for morphology control.

**Native-resolution acceptance.** Require exact output dimensions, metadata agreement with the reference grid, and angular footprint agreement within the precision of the recorded geometry. Add odd-size and non-square fixtures to catch padding and axis errors. Compare real and synthetic radial profiles and high-frequency power on scales supported by the same pixel sampling and seeing. Where the data permit it, compare PSF-sensitive measurements within matched seeing and signal-to-noise strata. Track cutoff or loss of fine structure across pixel, codec, and precision variants. Report geometry and resolution fidelity alongside morphology and reject a native-sized output if it loses survey-resolved structure beyond the validation margins.

**Model selection and reporting.** At each native survey profile, publish a Pareto table with generator NFE, effective CFG branches, decoder calls, training compute, domain fidelity/coverage, control metrics, weight bytes and p50/p95 interaction latency. Select the lowest-latency configuration whose held-out fidelity and control meet margins agreed on the validation set, with independent metrics and confidence intervals. Default to at least better conditioning than the shuffled baseline, no obvious mode collapse, and a fixed-noise specificity gain over the matched resampled control. Set acceptable fidelity degradation relative to high-NFE FM after measuring real-vs-real variability and before using the final holdout. If one NFE fails and two or four pass, ship the measured passing profile. If no model passes, report which requirements fail and retain the reproducible reference run.

### 8. WebGPU and WGSL delivery

**External contract.** Ship a reference sampler, a versioned model manifest plus binary weights and test fixtures, and a browser runtime with batch size one. First release can load an anchor-vector bank and a fixed-noise tensor, so the ViT can stay outside the interactive path. If importing an image is supported later, run the ViT on anchor selection and cache the result. Treat the anchor-encoding time separately when reporting it.

```text
generate({anchorId | condition, conditionTransformId, surveyProfileId, seed, steps, precision})
  -> {sampleId, syntheticTexture, timingSummary}
steps: 1 | 2 | 4
fixture keys: modelVersion, conditionId, seedId, scheduleId, precision
manifest: schema, sampler and time order, condition dimension/transform,
          tensor shapes/dtypes/strides/offsets, op graph and activation parameters,
          survey/release, reference grid and PSF metadata, native H×W,
          angular pixel scale and footprint, padding/crop/colour transforms,
          codec and scaling, per-blob checksums
```

Use a versioned finite seed-to-noise algorithm. First ship fixtures with precomputed float32 Gaussian tensors so parity tests isolate the model. Then implement the same specified integer PRNG and normal transform in the reference and browser, with seed width and endianness in the manifest. Generate once per seed or cache the buffer. Transcendental implementations can differ, so golden noise tensors are the strict reference. Promise same-backend repeatability to tolerance, with cross-device tolerance measured independently.

**Execution.** Start with float32 WGSL parity and an explicit operator graph. Pack weights once, retain them and pre-create bind groups and pipelines. Document reference NCHW versus your runtime layout. Benchmark NHWC channels packed in groups of four. Pad 3-channel input/output lanes and make group reductions, convolutions and final colour handling respect logical channels. Record alignment, tail handling and weight transpose metadata. Build dispatches for conditioning MLP and modulation, conv, reduction/normalisation, activation, resize, interval update, optional decoder and output conversion. A model evaluation comprises many dispatches. Batch the graph and any 1/2/4 evaluations into one submission where feasible, keeping state and skip buffers GPU-resident. Use liveness-based activation reuse and ping-pong state buffers for interval updates. Any convolution or resize that can read neighbouring outputs must use appropriate distinct input and output buffers. Direct output to an intermediate sampleable texture for a render pass to the canvas.

A minimal float32 interval-update kernel can serve as the first export test. Here input and output are tightly packed scalar arrays. Adapt the logical count and physical stride together for a packed runtime. Bind distinct input and output storage regions.

```wgsl
struct StepParams {
  count: u32,
  dt: f32,
  padding: vec2<u32>,
}

@group(0) @binding(0) var<storage, read> state: array<f32>;
@group(0) @binding(1) var<storage, read> velocity: array<f32>;
@group(0) @binding(2) var<storage, read_write> next_state: array<f32>;
@group(0) @binding(3) var<uniform> step: StepParams;

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= step.count) { return; }
  next_state[i] = state[i] + step.dt * velocity[i];
}
```

Bind each interval's parameters via a separate uniform slot or an aligned per-dispatch offset. Rewriting one uniform location before a single submission can cause every interval to read the same parameters. Dispatch $\lceil\text{count}/64\rceil$ workgroups when within device limits. For one step set $\Delta t=-1$. Reuse the kernel for Euler and for the bi-time map with the correct network output passed in.

**Feature detection, precision, and hardware limits (astronomical & WebGPU constraints).** Check the adapter and shader/device limits for buffer size, storage bindings, alignment, workgroup size/memory and dispatch dimensions. Request optional features only when advertised.
- **Mandatory `f32` GroupNorm accumulation & 2-pass reductions:** At stage 0 (`256 × 256`, `C = 32`, `G = 8`), each GroupNorm group spans **`262,144` elements** (`256 × 256 × 4`) — even unit-variance activations sum to `~262,144 > 65,504` (FP16 max), causing **guaranteed `+Inf`/`NaN` overflow** if accumulated in `f16`. Mandate `f32` accumulation with shifted/two-pass or Welford variance (preventing cancellation on flat sky). Because single-workgroup-per-group reductions spawn only `8` workgroups at `256²` and `128²`, use a **2-pass tree reduction** (per-tile partial `(sum, sumsq)` → final group stats → **fused GroupNorm-apply + FiLM + SiLU**) at `256²`/`128²`, reserving single-workgroup reductions for `64²` and below.
- **Keep state, step updates, and `sinh` tone-mapping in `f32`:** A single `3 × 256 × 256` FP32 state buffer is only `768 KB`. Keeping `state`, `next_state`, `StepParams`, FiLM/GroupNorm boundaries, and the final `stamps.f16 → nanomaggy (sinh) → fixed-scale Lupton/asinh RGB` pass in `f32` prevents FP16 step-quantisation banding in faint spiral arms (`~0.05–0.2` above sky) and prevents exponential amplification of FP16 mantissa error through `sinh()` at bright cores (`x ≈ 20–40`). Use `f16` (`shader-f16` + `enable f16`) for heavy internal `3 × 3` conv weights and activations with `f32` accumulation.
- **Baseline WebGPU binding & alignment limits:** Respect baseline `maxStorageBuffersPerShaderStage = 8` and `minStorageBufferOffsetAlignment = 256` bytes by concatenating `(gamma, beta)` per block, packing model weights into a single 256-B-aligned slab with manifest byte offsets, and keeping every compute pass to **≤ 5–6 storage bindings**.
- **Bandwidth vs compute reality check:** At `256²`, the 4-stage U-Net is only `~21.4 GFLOPs` (~1–3 ms compute-bound on Apple M-series GPUs, `~15–20 MB` FP16 peak live activations), so **unfused `256²` memory traffic dominates latency**. Prioritise NHWC `vec4` channel packing (padding 3-channel I/O to 4 lanes) and **fusing GroupNorm-apply + FiLM + SiLU** before tuning lower-resolution stages. Prefer float32 fallback, a smaller validated model outputting the same native grid, or a clear unavailable state when WebGPU setup fails, and handle device loss cleanly without leaking resources. [WebGPU specification](https://www.w3.org/TR/webgpu/), [WGSL specification](https://www.w3.org/TR/WGSL/)

**Correctness before optimisation.** Use tiny odd-shape operator fixtures, padded channel tests, and then end-to-end fixtures at every deployed schedule. Compare intermediate tensors and final raw outputs with Python, before colour conversion. Use per-op tolerances calibrated from reference accumulation order (initial FP32 unit-test trial atol $10^{-5}$, rtol $10^{-4}$). Record maximum absolute error and aggregate error, nonfinite counts and morphology disagreement. Check crop, channel order, GroupNorm eps, time sign, pack lanes and colour transfer before relaxing tolerances. Threshold FP16 end-to-end degradation separately on held-out rendered images and metrics. Exact cross-device equality is unnecessary. Ensure repeated slider positions reliably return their corresponding sample and the displayed colour conversion matches the fixture.

**Interaction budget.** Report cold fetch, checksum, upload and compile times, plus warm GPU compute, CPU submission, GPU completion, decode and input-to-visible latency separately. When `timestamp-query` is supported, request it at device creation and use compute-pass `timestampWrites` with query resolution and asynchronous readback outside the interactive path. Otherwise report completion-based timings as end-to-end estimates and keep them separate from GPU-only timings. Use observed render/presentation instrumentation or disclose the proxy when the browser exposes no direct input-to-photon signal. Warm up (e.g. 20–50 updates), then measure a sequence of at least 200 slider updates on named adapters and browser versions. Disclose resolution, browser, power profile, precision, step mode, missed updates, and cold versus warm metrics. From an interactive baseline of 30 Hz, a practical initial target is warm p95 input-to-visible at or below 33 ms on the named target. Treat 16.7 ms at 60 Hz as a stretch budget that also includes rendering. These are proposed acceptance targets.

**Scheduling.** Coalesce slider events to the latest desired state. Bound work to one generation in flight initially and associate each submission with a monotonically increasing request ID. Discard superseded results for presentation without trying to cancel submitted GPU commands. Keep the generated output on the source survey grid. Try fewer evaluations, a smaller validated model, or a lower update cadence if full-grid generation is too slow for drag. The canvas may display a scaled view of the native texture independently of generation and export. Refine on release with the same seed and condition. Measure output discontinuity when switching quality levels. Keep GPU images on device for presentation and enable CPU readback for fixtures, export and diagnostics only.

### 9. Staged implementation and gates

| Stage | Build and measure | Gate to proceed |
|---|---|---|
| 0 · Repository and data audit | Locate C4 weights and probe code, feature extraction, split IDs, native survey images and their grid/PSF metadata, label definitions and target hardware. Review trajectory and matched-D4 runs if available. Create versioned manifests and a small fixture. | Same object never straddles splits. Cached feature reproduces reference extraction. Verify the native survey geometry against source cutouts and identify any resized input products. Record actual embedding dimension, shape, preprocessing, checkpoint hash and exposure audit. |
| 1 · Reference FM and smoke tests | Synthetic mixture and analytic tests, followed by conditional pixel FM. Small tensors can debug the pipeline. Run a native-grid reference on a small object subset before scaling. Reference solver and held-out metric plumbing. Publish image grids, real-vs-real yardsticks and conditioning swap check. | Stable high-NFE samples with detectable embedding control and adequate seed diversity. If it fails, debug conditions, targets or encoder alignment first. |
| 2 · Interval model | Implement unguided SoFlow-style map, with analytic identity/composition tests. Compare 1/2/4 NFE against equal-NFE Euler and converged FM. Repeat the controlled comparison on survey-grid cutouts before choosing a deployment configuration. Optional teacher student or iMF only after diagnosing the first map. | Measurable quality–NFE advantage and acceptable control relative to FM, with repeatable metrics. If fixed-noise effects are weak, diagnose axis quality and condition use before adding regularisers. |
| 3 · Traversal and device prototype | Use real anchors and validated directions with the native-grid checkpoint. Deliver float32 browser parity, several successful swipes, paired sweep plots and timing traces. | No stale-frame regressions. Demonstrated target response on independent measurements with quantified off-target drift and plausible diversity. |
| 4 · Native survey resolution selection | Train or scale the pixel model on the original survey grid for each supported profile. Profile the full-grid path. Compare small codec if needed and verify codec reconstruction. Validate FP16/fallback and its latency and fidelity. | Require the native-resolution acceptance checks. Select the lowest-latency passing model on agreed deployment devices and publish the full quality–latency table. |
| 5 · Final reporting and demo | Archive resolved configs, dataset and model cards, seed bank or fixtures, evaluation, browser artifacts and reproduction commands. | Frozen final test set run, repeatable reference/browser outputs, known limitations and model version shown with generated examples. |

### 10. Handoff instructions for the implementing agent

1. **Inventory before changing training.** Follow the repository conventions and confirm the data, native cutout provenance and WCS metadata, checkpoint, embedding tap, label schema and target browser. Use the identifiers in §2 to find evidence. Cite paths, revisions and artifact hashes in your first report. Reuse established loaders, split and probe code. Preserve the current encoder and probe baselines.
2. **Deliver an executable thin slice.** Prefer four entry points in the existing project style for embedding extraction, training, evaluation and model export. Provide one command example for each after implementation. Commit a deterministic smoke config, synthetic toy data or fixtures, and commands that can run without private stamps. Keep the reference math shared between training and evaluation where possible. Unit-test the signed update, diagonal, conditional mixture, cached transforms and output format.
3. **Build the controlled comparison.** Implement the FM baseline, then the simplest unguided SoFlow-style map. Pin cited reference versions. Treat differences in operator choice, time sampler, endpoint treatment, weighting and architecture as explicit configuration choices. Compare matched budgets and one/two/four evaluations before adding attention, guidance, auxiliary losses or a second training objective.
4. **Keep the scientific claim auditable.** Save paired examples and independent-judge metrics for the complete sweep, including failures and unsupported edits. Use the same noise for a sweep and across sampler comparisons. Keep real-vs-real and codec reconstruction controls. Label synthetic outputs, units, seed, model and anchor lineage in experiment data. Record whether a feature is a human vote fraction, a probe prediction or a physically measured quantity.
5. **Export and verify.** Freeze manifest and golden fixtures before tuning WGSL. Document native and browser parity, adapter compatibility and steady-state versus cold latency. Report actual NFE, decoder, precision and quality for each mode. Avoid interchangeable use of a display frame, a compute dispatch and a network forward pass.
6. **Stop at a failed gate and return an actionable diagnosis.** For absent data or weights, use synthetic fixtures and avoid inventing project metrics. For ignored conditioning, verify condition permutations, cached pairing and modulation gradients, and check whether data with similar conditions have irreducible variation. For poor one-step quality, choose a measured two/four-step fallback or compare the frozen teacher student. For high runtime cost, profile activation traffic and convolution before moving to a codec. For entangled traversal, reduce the supported range or re-fit axes on matched observed examples. Record the intervention and repeat the same controlled test.

The first milestone is a reproducible conditional FM versus interval-map comparison on a shared image subset, with a fixed-seed sweep and quantitative morphology checks. A successful browser demo adds measured latency and parity on named hardware. A scientific simulator is a later scope requiring a calibrated image domain and validation against the observation and selection process.
