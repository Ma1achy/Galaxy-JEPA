/**
 * Phase15And16SynthesisFigures.js
 * Rich inline interactive mini-labs, galaxy specimen strips, live SVG geometry toys,
 * and Phase 15 + Phase 16 research studios interleaved between paragraphs across the
 * unified Galaxy-JEPA essay (`site/index.html`).
 */

import { openGalaxySpecimenModal, driveWidget } from './GalaxySpecimenModal.js';

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function spriteStyle(gi, sz = 76) {
  const idx = Math.max(0, Math.min(1023, Number(gi) || 0));
  const col = idx % 32;
  const row = Math.floor(idx / 32);
  return `width:${sz}px;height:${sz}px;border-radius:8px;flex-shrink:0;border:1px solid var(--line-strong);background-color:#0b0d12;background-image:url('/figures/plate_sprites.webp');background-size:${32 * sz}px ${32 * sz}px;background-position:-${col * sz}px -${row * sz}px;`;
}

/* ========================================================================== */
/* 0A. PROLOGUE STUDIO: 2024 DISSERTATION FORENSICS & 18-ARCHITECTURE ATLAS   */
/* ========================================================================== */
export function mountPrologueDissertationExplorer(container, p17) {
  if (!container) return;
  let tab = 'forensics';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">The 2024 dissertation post-mortem: Keras tutorial wiring traps, the 0.5-binarised vote ceiling &amp; the 18-architecture pool</h3>
          <p class="fig-sub">
            Replicating my May 2024 undergraduate dissertation code (<code>Diss-ViT</code>, <code>CCT</code>, <code>CvT</code>, <code>ResNet-50</code>, <code>MobileNetV3</code>) in PyTorch on canonical SDSS FITS stamps &mdash; separating my first-attempt Keras wiring bugs from the real volunteer-label zero-collapse ceiling, and assembling the unified 18-architecture cohort tested across Chapters 1&ndash;11.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-p17t="forensics">1. The 2024 Keras wiring post-mortem</button>
          <button class="seg-btn" data-p17t="collapse">2. Why repaired v1 models still zero-collapse</button>
          <button class="seg-btn" data-p17t="roster18">3. The unified 18-architecture roster</button>
        </div>
      </div>

      <div id="p17Pane_forensics" class="stage-panel"></div>
      <div id="p17Pane_collapse" class="stage-panel" style="display:none;"></div>
      <div id="p17Pane_roster18" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="p17Takeaway"></div>
    </div>
  `;

  const panes = {
    forensics: container.querySelector('#p17Pane_forensics'),
    collapse: container.querySelector('#p17Pane_collapse'),
    roster18: container.querySelector('#p17Pane_roster18'),
  };
  const takeaway = container.querySelector('#p17Takeaway');

  function updateTakeaway() {
    if (!p17) {
      takeaway.innerHTML = `Pure-PyTorch ports of the 2024 dissertation architectures (<code>CCT</code>, <code>CvT</code>, <code>Diss-ViT</code>, <code>ResNet-50</code>, <code>MobileNetV3</code>) benchmarked alongside our canonical encoders across all 10,000 canonical galaxies.`;
      return;
    }
    if (tab === 'forensics') {
      takeaway.innerHTML = `<strong>Puzzle 2 solved down to exact line numbers:</strong> In 2024, official Keras tutorials used an inconsistent API &mdash; <code>ViT</code>&rsquo;s <code>PatchEncoder</code> added positions internally (<code>transformer.py:131</code>), whereas <code>CCT</code>&rsquo;s <code>PositionEmbedding</code> (<code>CTT.py:63</code>) returned <em>only</em> broadcast coordinate weights while touching <code>ops.shape(inputs)</code>, so <code>encoded_patches = PositionEmbedding(...)(encoded_patches)</code> (<code>network.py:202</code>) silently severed the image tokens without raising a Keras disconnected-graph error, while <code>CvT</code> omitted residual skip connections (<code>network.py:147&ndash;174</code>).`;
    } else if (tab === 'collapse') {
      takeaway.innerHTML = `<strong>The unexpected twist (Puzzle 1):</strong> Repairing <code>+=</code> and skip connections in PyTorch makes <code>CCT</code> and <code>CvT</code> surge immediately alongside <code>ResNet-50</code> on high-consensus questions (<code>Q0&ndash;Q3</code>) &mdash; <em>yet under 0.5-binarised cross-entropy every supervised model still collapses to predicting literal zeros on low-agreement branches (<code>Q4, Q6, Q8, Q9</code>)</em>. Taking human votes out of training entirely via label-free <code>LeJEPA + SIGReg</code> rescues <code>CCT-JEPA</code> and <code>CvT-JEPA</code> across all 30 tasks.`;
    } else {
      takeaway.innerHTML = `All <strong>${p17.n_models_in_pool || 18} architectures</strong> &mdash; five self-supervised ViTs, two rescued label-free hybrids (<code>CCT-JEPA</code>, <code>CvT-JEPA</code>), five 2024 supervised dissertation models, three multi-survey <code>Zoobot</code> backbones, and three natural-image encoders (<code>DINOv2</code>, <code>ResNet-50/18</code>) &mdash; are evaluated on the exact same 5,000/5,000 canonical galaxy split throughout every interactive studio from Chapter 1 to Chapter 11.`;
    }
  }

  function renderForensics() {
    const abls = p17?.v1_dissertation_zero_collapse_replication || [];
    panes.forensics.innerHTML = `
      <svg viewBox="0 0 900 148" style="width:100%;height:auto;display:block;margin-bottom:14px;">
        <rect x="14" y="14" width="276" height="120" rx="8" fill="var(--warm-bg)" stroke="var(--warm)" stroke-width="1.4"/>
        <text x="28" y="36" font-size="10.8" font-weight="700" fill="var(--warm)">1. 2024 Tutorial API Trap (As-Written)</text>
        <text x="28" y="57" font-size="10.1" font-family="JetBrains Mono, monospace" fill="var(--ink)">&bull; network.py:202 &amp; CTT.py:63</text>
        <text x="28" y="73" font-size="9.7" fill="var(--ink-body)">  patches = PosEmbed(patches) (&lsquo;=&rsquo; severed input)</text>
        <text x="28" y="92" font-size="10.1" font-family="JetBrains Mono, monospace" fill="var(--ink)">&bull; network.py:147&ndash;174 (CvT blocks)</text>
        <text x="28" y="108" font-size="9.7" fill="var(--ink-body)">  Sequential() with 0 skip connections + 1D conv</text>
        <text x="28" y="124" font-size="9.7" fill="var(--ink-body)">&bull; network.py:127: ViT Flatten() over 84% sky</text>

        <text x="306" y="78" font-size="16" font-weight="700" text-anchor="middle" fill="var(--muted)">&rarr;</text>

        <rect x="322" y="14" width="274" height="120" rx="8" fill="var(--stage)" stroke="var(--accent)" stroke-width="1.4"/>
        <text x="336" y="36" font-size="10.8" font-weight="700" fill="var(--accent)">2. Repaired PyTorch v1 Supervised</text>
        <text x="336" y="57" font-size="10.2" fill="var(--ink-body)">&bull; Restoring += PosEmbed &amp; 2D SepConv skips</text>
        <text x="336" y="73" font-size="10.2" fill="var(--ink-body)">  lifts CCT &amp; CvT to ~0.93 featured AUC.</text>
        <text x="336" y="94" font-size="10.2" fill="var(--ink-body)">&bull; Yet 0.5-binarised BCE still punishes</text>
        <text x="336" y="110" font-size="10.2" font-weight="600" fill="var(--warm)">  split-vote branches into literal all-zeros</text>
        <text x="336" y="125" font-size="9.8" fill="var(--muted)">  on Q4 (bulge), Q8 (winding), and Q9 (arms).</text>

        <text x="612" y="78" font-size="16" font-weight="700" text-anchor="middle" fill="var(--muted)">&rarr;</text>

        <rect x="628" y="14" width="258" height="120" rx="8" fill="var(--emerald-bg)" stroke="#186a46" stroke-width="1.5"/>
        <text x="642" y="36" font-size="10.8" font-weight="700" fill="#186a46">3. v2 Label-Free Read-Out Paradigm</text>
        <text x="642" y="57" font-size="10.2" fill="var(--ink-body)">&bull; Train CCT-JEPA, CvT-JEPA &amp; ViT-S/16</text>
        <text x="642" y="73" font-size="10.2" fill="var(--ink-body)">  purely on raw FITS (zero human votes).</text>
        <text x="642" y="94" font-size="10.2" fill="var(--ink-body)">&bull; Freeze weights; bring human votes in</text>
        <text x="642" y="110" font-size="10.2" font-weight="600" fill="#186a46">  afterwards strictly as a read-out key</text>
        <text x="642" y="125" font-size="9.8" fill="var(--muted)">  across all 18 architectures (Ch. 1&ndash;11).</text>
      </svg>

      <div style="display:grid;gap:6px;">
        ${abls
          .map(
            (r) => `
          <div style="padding:7px 10px;border:1px solid ${r.key.startsWith('as_written') ? 'var(--warm)' : 'var(--line)'};border-radius:7px;display:grid;grid-template-columns:1.35fr 1fr;gap:12px;align-items:center;" class="ap-grid">
            <strong style="font-size:11.6px;color:var(--ink);">${esc(r.label)}</strong>
            <div style="font-family:var(--mono);font-size:10.6px;text-align:right;color:var(--ink-body);">
              Q0 <strong>${r.q0_smooth_auc.toFixed(3)}</strong> &middot;
              Reduced <strong>${r.reduced_set_mean_auc.toFixed(3)}</strong> (Acc ${(r.reduced_set_binary_acc * 100).toFixed(1)}%) &middot;
              All-21 F1 <strong>${r.all_features_macro_f1.toFixed(3)}</strong> &middot;
              <span style="color:var(--warm);">Zero-collapsed: ${esc(r.confused_tasks_predicting_all_zero)}</span>
            </div>
          </div>`
          )
          .join('')}
      </div>
    `;
  }

  function renderCollapse() {
    const zc = p17?.v1_zero_collapse_5k || {};
    const mc = p17?.mechanistic_pooling_and_causal_surgery || {};
    const v1Rows = [
      ['diss_vit_v1_sup', 'Diss-ViT (Flatten + 0.5-Binarised BCE)'],
      ['diss_cct_v1_sup', 'Bug-Fixed PyTorch CCT (0.5-Binarised BCE)'],
      ['diss_cvt_v1_sup', 'Bug-Fixed PyTorch CvT (0.5-Binarised BCE)'],
      ['diss_resnet50_v1_sup', '2024 Winner ResNet-50 (0.5-Binarised BCE)'],
      ['diss_mobilenetv3_v1_sup', 'MobileNetV3-Large (0.5-Binarised BCE)'],
    ].filter(([k]) => Boolean(zc[k]));

    const renderHeat8 = (title, obj) => {
      if (!obj?.pooling_heatmap_8x8) return '';
      let g = '';
      obj.pooling_heatmap_8x8.forEach((row, r) => {
        row.forEach((val, c) => {
          const isCore = r >= 2 && r <= 5 && c >= 2 && c <= 5;
          g += `<rect x="${c * 14}" y="${r * 14}" width="12.6" height="12.6" rx="1.6" fill="rgba(24,106,70,${(0.1 + 0.88 * val).toFixed(2)})" stroke="${isCore ? 'var(--warm)' : 'none'}" stroke-width="0.7"/>`;
        });
      });
      return `
        <div style="padding:8px 10px;border:1px solid var(--line);border-radius:8px;">
          <div style="font-size:11.2px;font-weight:600;color:var(--ink);margin-bottom:4px;">${esc(title)}</div>
          <div style="display:flex;gap:10px;align-items:center;">
            <svg viewBox="0 0 112 112" style="width:74px;height:74px;flex-shrink:0;">${g}</svg>
            <div style="font-family:var(--mono);font-size:10.3px;line-height:1.55;color:var(--ink-body);">
              Centre 4&times;4 starlight weight: <strong>${obj.central_4x4_attention_mass_pct}%</strong><br/>
              <span style="color:var(--muted);">(Uniform grid share = 25.0%)</span>
            </div>
          </div>
        </div>`;
    };

    panes.collapse.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:20px;align-items:start;">
        <div>
          <div style="font-size:12.3px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Positive-prediction rate on 5,000 test galaxies: high-agreement Hubble (<code>Q0&ndash;Q3</code>) vs. split-vote branches (<code>Q4, Q6, Q8, Q9</code>)
          </div>
          <p style="font-size:11.6px;color:var(--muted);margin:0 0 10px;line-height:1.5;">
            When volunteer lead drops to 0.59&ndash;0.73, winner-takes-all <code>&ge; 0.5</code> binarisation labels most true intermediate galaxies as <code>0</code>, so cross-entropy minimises loss by predicting literal zero everywhere:
          </p>
          <div style="display:grid;gap:7px;">
            ${
              v1Rows.length
                ? v1Rows
                    .map(([k, lbl]) => {
                      const d = zc[k];
                      return `
                    <div style="padding:7px 10px;border:1px solid var(--line);border-radius:7px;font-size:11.3px;">
                      <div style="font-weight:600;color:var(--ink);margin-bottom:3px;">${esc(lbl)}</div>
                      <div style="font-family:var(--mono);font-size:10.6px;display:flex;justify-content:space-between;color:var(--ink-body);">
                        <span>Clean Q0&ndash;Q3 pos rate: <strong style="color:var(--emerald);">${d.clean_pos_rate_pct}%</strong></span>
                        <span>Confused Q4/6/8/9: <strong style="color:var(--warm);">${d.confused_pos_rate_pct}%</strong> (${d.zero_collapsed_confused_count}/${d.n_confused_questions} all-zero)</span>
                      </div>
                    </div>`;
                    })
                    .join('')
                : `<div style="font-size:11.5px;color:var(--muted);">See Tab 1 for zero-collapsed branch counts across all supervised v1 models.</div>`
            }
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:16px;display:grid;gap:8px;">
          <div style="font-size:12.2px;font-weight:600;color:var(--ink);">
            Why <code>Flatten()</code> hurt Diss-ViT while <code>SequencePooling</code> rescued <code>CCT-JEPA</code>
          </div>
          ${renderHeat8('Diss-ViT Flatten() Weights (sky patches leak in)', mc.diss_vit_v1_sup)}
          ${renderHeat8('CCT-JEPA Learned SequencePooling (locks onto starlight)', mc.diss_cct_v2_lejepa)}
          ${renderHeat8('CvT-JEPA Stage-3 SeparableConv Gate', mc.diss_cvt_v2_lejepa)}
        </div>
      </div>
    `;
  }

  function renderRoster18() {
    const rows = p17?.cohort_18_models || [];
    panes.roster18.innerHTML = `
      <div style="font-size:11.8px;color:var(--muted);margin-bottom:8px;">
        All 18 architectures below are frozen on the locked 5,000 discovery / 5,000 test split and carried through <em>The Plate</em>, 3-D manifolds, Plato&rsquo;s Key, Varimax consensus factors, neuron radial wheels, Fourier dreams, whitening curves, and fibre spectroscopy:
      </div>
      <div style="display:grid;gap:5px;max-height:375px;overflow-y:auto;">
        <div style="display:grid;grid-template-columns:215px 155px 75px 1fr;gap:10px;padding:4px 8px;font-size:10.5px;font-weight:700;text-transform:uppercase;color:var(--muted);border-bottom:1px solid var(--line-strong);" class="ap-grid">
          <span>Encoder Architecture</span>
          <span>Training Paradigm</span>
          <span>Width D</span>
          <span style="text-align:right;">30-Task Median &middot; Featured &middot; Bar &middot; Spiral AUC</span>
        </div>
        ${rows
          .map(
            (r) => `
          <div style="display:grid;grid-template-columns:215px 155px 75px 1fr;gap:10px;padding:5.5px 8px;border-bottom:1px solid var(--line);font-size:11.2px;align-items:center;" class="ap-grid">
            <div>
              <strong style="color:${r.key.includes('v2_lejepa') ? '#186a46' : r.key.startsWith('diss_') ? 'var(--accent)' : 'var(--ink)'};">${esc(r.label)}</strong>
            </div>
            <div style="font-size:10.7px;color:var(--muted);">${esc(r.family)}</div>
            <div class="num" style="font-size:10.7px;">${r.dim ?? '—'}D</div>
            <div class="num" style="text-align:right;font-size:10.7px;">
              Med <strong>${r.median_30task_auc.toFixed(3)}</strong> &middot;
              Feat ${r.featured_auc.toFixed(3)} &middot;
              Bar ${(r.bar_auc ?? 0).toFixed(2)} &middot;
              Spiral ${(r.spiral_auc ?? 0).toFixed(2)}
            </div>
          </div>`
          )
          .join('')}
      </div>
    `;
  }

  function setTab(t) {
    tab = panes[t] ? t : 'forensics';
    container.querySelectorAll('[data-p17t]').forEach((b) => b.classList.toggle('active', b.dataset.p17t === tab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === tab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-p17t]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.p17t)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'p17diss' && action === 'tab') setTab(arg);
  });

  renderForensics();
  renderCollapse();
  renderRoster18();
  updateTakeaway();
}

/* ========================================================================== */
/* 0. INTRO: THREE-CONVERGENCE INTERACTIVE ROADMAP & REAL GALAXY SPECIMENS    */
/* ========================================================================== */
export function mountIntroThreeConvergenceRoadmap(container, plateMeta) {
  if (!container) return;
  let activePillar = 'physical';

  const pillars = {
    physical: {
      kicker: 'Pillar I · Chapters 1–5',
      title: 'Global Macroscopic & Survey Universality (RG Base ⊕ Local Fibre)',
      eq: 'E(ℓ) ≅ B_global ⊕ F_local(ℓ)   :   d_int ≈ 4.7–7.5 per stratum  →  ~14–18D global RG base',
      summary:
        'At individual-star scales every galaxy is unique, yet integrating out sub-kiloparsec star-forming clumps via Renormalisation-Group (RG) coarse-graining leaves a universal global macroscopic base manifold B_global — verified across 2.5-m SDSS, 4.0-m Blanco DECaLS, 8.2-m Subaru HSC (0.58″), GALEX UV, WISE 3.4 μm IR, and 10.5 Gyr of IllustrisTNG Cosmic Noon evolution.',
      jump: '#ch-5',
      jumpLbl: 'Jump to Ch. 5 Effective & RG Theory →',
      specimens: [
        { gi: 14, tag: 'Smooth Elliptical (4.7-D)', note: 'Virialised spheroid on the 2-D Fundamental Plane (R² = 0.960 from Core-16 + z).' },
        { gi: 88, tag: 'Edge-On Spindle (4.8-D)', note: '90° viewing projection hides azimuthal m = 2 bars & spiral pitch along the line of sight.' },
        { gi: 204, tag: 'Barred Grand Spiral (7.5-D)', note: 'Opens m = 2 inner bar quadrupole, logarithmic spiral pitch, and radial colour gradient.' },
        { gi: 412, tag: 'Tidal Merger (+PCs 17–64)', note: 'Non-equilibrium interaction activating lopsided m = 1 dipole and outer tidal tail modes.' },
      ],
    },
    geometric: {
      kicker: 'Pillar II · Chapters 4–5',
      title: 'Symmetry-Quotient Geometry & Zero-Parameter Neuron Cleanliness',
      eq: 'M_learned(s, G)  ≈  Π_{SNR_s ≳ 1}( M_macro(ℓ_eff) )  /  G_objective',
      summary:
        'Different architectures and training objectives carve predictable quotients of that physical state space: contrastive MoCo-v3 retains sky orientation harmonics (10 V₀ ⊕ V₁ ⊕ 2 V₂ = 16), whereas D₄-invariant LeJEPA quotients out absolute sky angle and reflection chirality. Because 96.5–97.5% of variance concentrates inside that aligned low-rank pancake, native neurons, Haar rotations, TopK SAEs, CIFAR-100 vision backbones, and GPT-2 language neurons obey an explicit zero-parameter spectral-semantic cleanliness law.',
      jump: '#ch-5',
      jumpLbl: 'Jump to Ch. 5 Cleanliness Law →',
      specimens: [
        { gi: 33, tag: 'Neuron #19 Peak (Edge-On)', note: '0.918-AUC spindle unit whose apparent "ambiguous floor" resolves 99.1% into FITS pixel geometry.' },
        { gi: 129, tag: 'Two-Galaxy Geometric Pun', note: 'Two round cores 30 px apart match the second-moment quadrupole tensor of one tilted disc.' },
        { gi: 311, tag: 'Chiral S-Wise Spiral', note: 'Parity-odd Spin-0⁻ handedness erased by D₄/O(2) mirror flips, retained by unflipped Zoobot.' },
        { gi: 519, tag: 'Core-16 Plato Anchor', note: '256–512 unlabelled anchors rotate LeJEPA onto Zoobot & terrestrial DINOv2 (0.955 featured AUC).' },
      ],
    },
    computational: {
      kicker: 'Pillar III · Chapters 6–10',
      title: 'Computational Operators, Coordinate Priors & Minimal 52K Funnels',
      eq: 'Same objective: J_Δ cos = 0.74–0.86   ·   Cross-objective: J_Δ cos ≈ 0.05  →  Δ_{5→11} cos = 0.55–0.64',
      summary:
        'Representational convergence does not imply identical local block operators. Two independent LeJEPA seeds build 1-to-1 isomorphic 72-head circuits, whereas LeJEPA and MoCo-v3 implement different single-block updates J_Δ (74% orthogonal tail churn) whose multi-block trajectories compose onto the same 16-D core — allowing zero-shot Frankenstein stitching. Circuit forensics also catches a 6-line WCS coordinate convention and motivates a 52K-parameter (64 tokens × 16 channels) Spatial-Semantic Funnel.',
      jump: '#ch-10',
      jumpLbl: 'Jump to Ch. 10 Minimal Funnels →',
      specimens: [
        { gi: 67, tag: 'Block-6 Causal Donor', note: 'Transplanting Core-16 tokens flips downstream frozen Blocks 7–10 to donor morphology.' },
        { gi: 175, tag: 'MaNGA 2-D IFU Rotator', note: 'Spatial patch tokens recover V_rot / σ_{1Re} at R² = 0.743 and D_n(4000) at R² = 0.751.' },
        { gi: 290, tag: '+32 px Shifted Specimen', note: 'Zeroing pos_embed at inference lifts +32 px off-centre recognition from 0.567 to 0.800 AUC (r = 0.974).' },
        { gi: 610, tag: '64×16 Funnel Foreground', note: 'Pruning 192 empty-sky tokens after a wide local 3×3 stem compresses global attention 415×.' },
      ],
    },
  };

  container.innerHTML = `
    <div class="concept-card" style="margin:28px 0 10px;">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Interactive Monograph Map &middot; Three Forms of Convergence</div>
          <h4 class="concept-title">Explore the three scientific pillars — and click any specimen cutout to inspect it</h4>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-pil="physical">1. Physical State Space</button>
          <button class="seg-btn" data-pil="geometric">2. Symmetry &amp; Cleanliness</button>
          <button class="seg-btn" data-pil="computational">3. Operators &amp; Minimal Nets</button>
        </div>
      </div>
      <div id="introPillarBody" style="margin-top:10px;"></div>
    </div>
  `;

  const body = container.querySelector('#introPillarBody');

  function render() {
    const p = pillars[activePillar];
    body.innerHTML = `
      <div style="padding:10px 14px;background:var(--stage);border-radius:8px;border-left:3px solid var(--accent);margin-bottom:12px;">
        <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:4px;">
          <span style="font-size:11px;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:var(--accent);">${esc(p.kicker)} &middot; ${esc(p.title)}</span>
          <a href="${p.jump}" style="font-size:11.8px;font-weight:600;color:var(--accent);text-decoration:none;">${esc(p.jumpLbl)}</a>
        </div>
        <div style="font-family:var(--mono);font-size:11.6px;color:var(--ink);margin-bottom:6px;">${esc(p.eq)}</div>
        <p style="font-family:var(--sans);font-size:12.8px;line-height:1.58;color:var(--ink-body);margin:0;">${esc(p.summary)}</p>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit, minmax(215px, 1fr));gap:10px;">
        ${p.specimens
          .map(
            (sp) => `
          <button class="intro-spec-btn" data-gi="${sp.gi}" data-tag="${esc(sp.tag)}" data-note="${esc(sp.note)}" style="display:flex;gap:10px;align-items:center;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--surface);cursor:pointer;text-align:left;font-family:var(--sans);transition:border-color 0.15s;">
            <div style="${spriteStyle(sp.gi, 58)}"></div>
            <div style="min-width:0;">
              <div style="font-size:11.6px;font-weight:600;color:var(--ink);margin-bottom:2px;">${esc(sp.tag)}</div>
              <div style="font-size:10.8px;line-height:1.4;color:var(--muted);">${esc(sp.note)}</div>
            </div>
          </button>`
          )
          .join('')}
      </div>
    `;

    body.querySelectorAll('.intro-spec-btn').forEach((btn) =>
      btn.addEventListener('click', () => {
        const gi = Number(btn.dataset.gi);
        openGalaxySpecimenModal({
          gi,
          kicker: p.kicker,
          title: btn.dataset.tag,
          prose: btn.dataset.note,
          metrics: [
            { label: 'Held-out Plate Specimen Index', value: `#${gi}` },
            { label: 'Cutout Footprint', value: '256×256 px (±2.5 R_petro, SDSS gri)' },
          ],
        });
      })
    );
  }

  container.querySelectorAll('[data-pil]').forEach((b) =>
    b.addEventListener('click', () => {
      activePillar = b.dataset.pil;
      container.querySelectorAll('[data-pil]').forEach((x) => x.classList.toggle('active', x.dataset.pil === activePillar));
      render();
    })
  );
  render();
}

/* ========================================================================== */
/* 1. CH 1 INLINE: SINGLE-EXPOSURE SPATIAL TOKEN NOISE DECORRELATION LAB      */
/* ========================================================================== */
export function mountCh1SingleExposureNoiseToy(container, p15a) {
  if (!container) return;
  const pn = p15a?.p15a4_frankenstein_and_scaling_laws?.photon_noise_view_decorrelation;
  const coreR = pn?.same_exposure_rotated_shifted_core_noise_r ?? -0.0008;
  let rotDeg = 90;
  let shiftPatch = 2;

  container.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Inline Visual Forensics &middot; One CCD Exposure, Two Augmented Views</div>
          <h4 class="concept-title">Why pixel shot noise cancels across views even though both views slice the same 53.9-second SDSS FITS frame</h4>
        </div>
        <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:11.5px;">
          <label>View-2 <em>D</em><sub>4</sub> rotation:
            <select id="ch1RotSel" class="chip" style="font-size:11px;padding:2px 7px;">
              <option value="0">0&deg; (unrotated)</option>
              <option value="90" selected>90&deg; rotation</option>
              <option value="180">180&deg; rotation</option>
              <option value="270">270&deg; + flip</option>
            </select>
          </label>
          <label>Crop offset:
            <input id="ch1ShiftRng" type="range" min="0" max="3" step="1" value="2" style="vertical-align:middle;width:78px;"/>
            <span id="ch1ShiftLbl" class="num">2 patches (32 px)</span>
          </label>
        </div>
      </div>
      <svg id="ch1NoiseSvg" viewBox="0 0 880 182" style="width:100%;height:auto;display:block;margin-top:8px;"></svg>
      <div class="concept-foot" id="ch1NoiseFoot"></div>
    </div>
  `;

  const svg = container.querySelector('#ch1NoiseSvg');
  const foot = container.querySelector('#ch1NoiseFoot');

  function draw() {
    const identical = rotDeg === 0 && shiftPatch === 0;
    const measR = identical ? 1.0 : rotDeg === 0 ? 0.04 : coreR;
    let cells1 = '',
      cells2 = '';
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 6; c++) {
        const isCore = r >= 2 && r <= 3 && c >= 2 && c <= 3;
        const seed1 = (r * 13 + c * 7) % 11;
        const rr2 = rotDeg === 90 ? c : rotDeg === 180 ? 5 - r : rotDeg === 270 ? 5 - c : r;
        const cc2 = rotDeg === 90 ? 5 - r : rotDeg === 180 ? 5 - c : rotDeg === 270 ? r : c;
        const seed2 = ((rr2 + shiftPatch) * 13 + (cc2 + shiftPatch) * 7) % 11;
        const f1 = isCore ? 'rgba(30,77,123,0.78)' : `rgba(180,68,30,${(0.08 + 0.03 * seed1).toFixed(2)})`;
        const f2 = isCore ? 'rgba(24,106,70,0.78)' : `rgba(180,68,30,${(0.08 + 0.03 * seed2).toFixed(2)})`;
        cells1 += `<rect x="${26 + c * 22}" y="${34 + r * 22}" width="20" height="20" rx="2.5" fill="${f1}" stroke="var(--line-strong)" stroke-width="0.7"/>`;
        cells2 += `<rect x="${234 + c * 22}" y="${34 + r * 22}" width="20" height="20" rx="2.5" fill="${f2}" stroke="var(--line-strong)" stroke-width="0.7"/>`;
      }
    }

    svg.innerHTML = `
      <text x="92" y="22" font-size="11.2" font-weight="600" text-anchor="middle" fill="var(--ink)">View 1 Sub-Crop Grid</text>
      ${cells1}
      <text x="198" y="104" font-size="16" font-weight="700" text-anchor="middle" fill="var(--muted)">&harr;</text>
      <text x="300" y="22" font-size="11.2" font-weight="600" text-anchor="middle" fill="var(--ink)">View 2 (${rotDeg}&deg;, +${shiftPatch * 16} px)</text>
      ${cells2}
      <rect x="410" y="30" width="446" height="136" rx="9" fill="var(--stage)" stroke="var(--line-strong)"/>
      <text x="430" y="56" font-size="12" font-weight="600" fill="var(--ink)">Measured High-Pass CCD Shot-Noise Correlation Across Views:</text>
      <text x="430" y="84" font-size="12" font-family="JetBrains Mono, monospace" fill="${identical ? 'var(--warm)' : 'var(--emerald)'}">
        Matched token-grid pixel noise r = ${measR >= 0 ? '+' : ''}${measR.toFixed(4)} ${identical ? '(identical crop — noise memorised)' : '(decorrelated across token slots)'}
      </text>
      <text x="430" y="112" font-size="11.4" fill="var(--ink-body)">&bull; Central galaxy morphology (r &le; 1.5 R_petro) stays coherent under D₄ + sub-crop pooling.</text>
      <text x="430" y="133" font-size="11.4" fill="var(--ink-body)">&bull; Outer sky patches (83.6% of stamp) land on disjoint CCD pixels &rarr; zero cross-view covariance.</text>
      <text x="430" y="153" font-size="10.8" fill="var(--muted)">Empirical audit on 40 real SDSS r-band FITS stamps (&sigma;_HP = 1.6 px): core high-pass r = ${coreR.toFixed(4)}.</text>
    `;
    foot.innerHTML = `<strong>Precision nuance:</strong> Two augmented views of one galaxy are not two separate telescope exposures — they share the same underlying CCD frame. What cancels sky grain is <em>spatial token-slot decorrelation</em>: rotating by 90&deg;/180&deg; and offsetting sub-crop windows maps token slot <code>(r, c)</code> onto completely different background sky pixels (<span class="num">r = ${coreR.toFixed(4)}</span>), whereas coherent galaxy structure spans the pooled aperture.`;
  }

  container.querySelector('#ch1RotSel').addEventListener('change', (e) => {
    rotDeg = Number(e.target.value);
    draw();
  });
  container.querySelector('#ch1ShiftRng').addEventListener('input', (e) => {
    shiftPatch = Number(e.target.value);
    container.querySelector('#ch1ShiftLbl').textContent = `${shiftPatch} patches (${shiftPatch * 16} px)`;
    draw();
  });
  draw();
}

/* ========================================================================== */
/* 2. CH 3 INLINE: INTERACTIVE 2-D CLASSIFIER w vs HAUFE PATTERN Sigma*w TOY  */
/* ========================================================================== */
export function mountCh3HaufeVectorGeometryToy(container) {
  if (!container) return;
  let corr = 0.48;
  let tailRatio = 0.04;

  container.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Interactive Geometric Derivation &middot; Discriminative Filter <em>w</em> vs. Generative Pattern &Sigma;<em>w</em></div>
          <h4 class="concept-title">Why stepping along a classifier weight vector <em>w</em> walks 85&deg; off the galaxy manifold</h4>
        </div>
        <div style="display:flex;gap:14px;align-items:center;flex-wrap:wrap;font-size:11.4px;">
          <label>Natural bar&ndash;disc co-occurrence:
            <input id="hfCorr" type="range" min="0.0" max="0.82" step="0.02" value="0.48" style="vertical-align:middle;width:82px;"/>
            <span id="hfCorrVal" class="num">r = +0.48</span>
          </label>
          <label>Quiet-axis variance &lambda;<sub>&perp;</sub>/&lambda;<sub>1</sub>:
            <input id="hfTail" type="range" min="0.01" max="0.35" step="0.01" value="0.04" style="vertical-align:middle;width:82px;"/>
            <span id="hfTailVal" class="num">0.04</span>
          </label>
        </div>
      </div>
      <svg id="hfToySvg" viewBox="0 0 880 228" style="width:100%;height:auto;display:block;margin-top:8px;"></svg>
      <div class="concept-foot" id="hfToyFoot"></div>
    </div>
  `;

  const svg = container.querySelector('#hfToySvg');
  const foot = container.querySelector('#hfToyFoot');

  function draw() {
    // 2D ellipse: major axis (disc+bar shared variance = 1.0) tilted slightly, minor axis variance = tailRatio
    // Generative bar direction a_bar = (cos theta_b, sin theta_b) where cos theta_b = corr!
    const sinB = Math.sqrt(Math.max(0.02, 1 - corr * corr)) * 0.35;
    const ax = corr,
      ay = sinB;
    // Covariance Sigma = diag(1.0, tailRatio) -> Classifier weight w ~ Sigma^{-1} a_bar = (ax / 1.0, ay / tailRatio)!
    const wxRaw = ax / 1.0;
    const wyRaw = ay / Math.max(0.008, tailRatio);
    const wNorm = Math.hypot(wxRaw, wyRaw) + 1e-9;
    const wx = wxRaw / wNorm,
      wy = wyRaw / wNorm;

    const aNorm = Math.hypot(ax, ay) + 1e-9;
    const hx = ax / aNorm,
      hy = ay / aNorm;
    const cosAng = Math.max(-1, Math.min(1, wx * hx + wy * hy));
    const deg = (Math.acos(cosAng) * 180) / Math.PI;
    // Tail weight energy share ||w_perp||^2 / ||w||^2:
    const tailWeightPct = ((wy * wy) * 100).toFixed(1);

    const cx = 235,
      cy = 118;
    const rx = 165,
      ry = Math.max(11, 165 * Math.sqrt(tailRatio));

    svg.innerHTML = `
      <defs>
        <marker id="arrHw" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#b4441e"/></marker>
        <marker id="arrHh" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#186a46"/></marker>
      </defs>
      <ellipse cx="${cx}" cy="${cy}" rx="${rx}" ry="${ry}" fill="rgba(30,77,123,0.10)" stroke="var(--accent)" stroke-width="1.6" stroke-dasharray="4,3"/>
      <text x="${cx - rx + 8}" y="${cy + ry + 16}" font-size="10.4" fill="var(--accent)">Low-rank galaxy pancake (&lambda;₁ = 1.0, &lambda;_&perp; = ${tailRatio.toFixed(2)})</text>

      <!-- Haufe Generative Direction Sigma w -->
      <line x1="${cx}" y1="${cy}" x2="${(cx + hx * 138).toFixed(1)}" y2="${(cy - hy * 138).toFixed(1)}" stroke="#186a46" stroke-width="2.8" marker-end="url(#arrHh)"/>
      <text x="${(cx + hx * 144).toFixed(1)}" y="${(cy - hy * 144 + 4).toFixed(1)}" font-size="11.4" font-weight="700" fill="#186a46">Haufe pattern &Sigma;w (on-manifold)</text>

      <!-- Raw Classifier Weight Vector w -->
      <line x1="${cx}" y1="${cy}" x2="${(cx + wx * 96).toFixed(1)}" y2="${(cy - wy * 96).toFixed(1)}" stroke="#b4441e" stroke-width="2.6" marker-end="url(#arrHw)"/>
      <text x="${(cx + wx * 98 + 8).toFixed(1)}" y="${Math.max(20, cy - wy * 98).toFixed(1)}" font-size="11.4" font-weight="700" fill="#b4441e">Classifier filter w = &Sigma;⁻¹a (leaves cloud)</text>

      <rect x="448" y="24" width="408" height="178" rx="9" fill="var(--stage)" stroke="var(--line-strong)"/>
      <text x="468" y="52" font-size="12.2" font-weight="600" fill="var(--ink)">Live 2-D Analytical Diagnostic (mirrors R³⁸⁴ geometry):</text>
      <text x="468" y="78" font-size="11.6" font-family="JetBrains Mono, monospace" fill="var(--ink)">Angle between filter w and pattern &Sigma;w:  ${deg.toFixed(1)}&deg;  (cos = ${cosAng.toFixed(3)})</text>
      <text x="468" y="102" font-size="11.6" font-family="JetBrains Mono, monospace" fill="#b4441e">Classifier weight energy in quiet axis:  ${tailWeightPct}%</text>
      <text x="468" y="128" font-size="11.2" fill="var(--ink-body)">&bull; In R³⁸⁴ Zoobot/LeJEPA, cos(w, &Sigma;w) = 0.04&ndash;0.10 (84&deg;&ndash;88&deg; tilt) and 99.4%</text>
      <text x="468" y="146" font-size="11.2" fill="var(--ink-body)">  of ‖w_B‖² sits in PCs 17&ndash;384 because &Sigma;⁻¹ divides by tiny tail &lambda;_k.</text>
      <text x="468" y="168" font-size="11.2" fill="var(--emerald)">&bull; Consequence 1: Latent counterfactual walks must step along &Sigma;w (or local &Sigma;_loc w).</text>
      <text x="468" y="186" font-size="11.2" fill="var(--accent)">&bull; Consequence 2: Explains Plato's Key truncation (proved in Chapter 4 below).</text>
    `;
    foot.innerHTML = `Drag <strong>quiet-axis variance &lambda;<sub>&perp;</sub>/&lambda;<sub>1</sub> down toward 0.01</strong>: because optimal linear discrimination solves <span class="num">w &propto; &Sigma;<sup>&minus;1</sup>(&mu;<sub>+</sub> &minus; &mu;<sub>&minus;</sub>)</span>, dividing by tiny residual eigenvalues swings <span class="num">w</span> nearly perpendicular to the pancake so it can cancel correlated disc variance &mdash; which simultaneously explains why walking along <span class="num">w</span> exits the galaxy manifold (Mahalanobis 20.8 &rarr; 72.8) <em>and</em> why full-rank Procrustes fails unless tail weights are silenced.`;
  }

  container.querySelector('#hfCorr').addEventListener('input', (e) => {
    corr = Number(e.target.value);
    container.querySelector('#hfCorrVal').textContent = `r = +${corr.toFixed(2)}`;
    draw();
  });
  container.querySelector('#hfTail').addEventListener('input', (e) => {
    tailRatio = Number(e.target.value);
    container.querySelector('#hfTailVal').textContent = tailRatio.toFixed(2);
    draw();
  });
  draw();
}

/* ========================================================================== */
/* 3. CH 4 STUDIO A: PROCRUSTES 2x2 PROOF, 20-REGIME PARITY & 6-GROUP LADDER  */
/* ========================================================================== */
export function mountPhase15ParityAndSymmetryExplorer(container, p15a, p15c, p15d) {
  if (!container || (!p15a && !p15c && !p15d)) return;
  let tab = p15d ? 'parity20' : p15c ? 'sym6' : 'haufe_proof';
  let parityMetric = 'pca95';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Confirmatory 20-regime Fisher-vs-neural parity, 6-group symmetry ladder &amp; exact Procrustes tail-gain proof</h3>
          <p class="fig-sub">
            Testing physical dimensionality predictions across 20 observational configurations (varying PSF, noise, bands, and pixel resolution), six controlled training symmetry groups (<em>G</em> &isin; {{<em>e</em>}, <em>C</em><sub>4</sub>, <em>D</em><sub>4</sub>, <em>SO</em>(2), <em>O</em>(2), <em>O</em>(2)-Equiv}), and the 2&times;2 Haufe tail-weight mechanism behind Plato's Key.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn ${tab === 'parity20' ? 'active' : ''}" data-p15t="parity20">20-regime Fisher parity (<em>y = x</em>)</button>
          <button class="seg-btn ${tab === 'sym6' ? 'active' : ''}" data-p15t="sym6">6-group symmetry quotient ladder</button>
          <button class="seg-btn ${tab === 'haufe_proof' ? 'active' : ''}" data-p15t="haufe_proof">Procrustes 2&times;2 proof &amp; matched dims</button>
        </div>
      </div>

      <div id="p15Pane_parity20" class="stage-panel" style="display:${tab === 'parity20' ? 'block' : 'none'};"></div>
      <div id="p15Pane_sym6" class="stage-panel" style="display:${tab === 'sym6' ? 'block' : 'none'};"></div>
      <div id="p15Pane_haufe_proof" class="stage-panel" style="display:${tab === 'haufe_proof' ? 'block' : 'none'};"></div>
      <div class="fig-takeaway" id="p15Takeaway"></div>
    </div>
  `;

  const panes = {
    parity20: container.querySelector('#p15Pane_parity20'),
    sym6: container.querySelector('#p15Pane_sym6'),
    haufe_proof: container.querySelector('#p15Pane_haufe_proof'),
  };
  const takeaway = container.querySelector('#p15Takeaway');

  function updateTakeaway() {
    if (tab === 'parity20' && p15d) {
      const ps = p15d.parity_summary || {};
      takeaway.innerHTML = `Across <strong>20 observational configurations</strong> (varying PSF 0.8&Prime;&ndash;3.6&Prime;, noise, 1&ndash;3 bands, and 16&ndash;128 px resolution), pretrained 809k LeJEPA's 95% PCA rank expands step-for-step with physical information from <strong>8D</strong> (noisy 16 px 1-band) to <strong>9&ndash;10D</strong> (monochrome SDSS <em>r</em>/<em>g</em>) to <strong>13D</strong> (2-band <em>gr</em>) to <strong>14D</strong> (3-band <em>gri</em>), while independently retrained from-scratch encoders correlate with radiative Fisher <em>d</em><sub>eff</sub>(&#119978;) at <strong><em>r</em> = ${ps.fisher_vs_scratch_converged_pearson_r} (&rho; = ${ps.fisher_vs_scratch_converged_spearman_rho})</strong> &mdash; saturating once synthetic regimes ask for sharper seeing (&lt;1.4&Prime;) than native SDSS FITS stamps physically contain.`;
    } else if (tab === 'sym6' && p15c) {
      const lad = p15c.symmetry_ladder || [];
      const e0 = lad[0];
      const o2 = lad[4];
      takeaway.innerHTML = `Training six otherwise identical circular-aperture encoders confirms the quotient law <strong>&#119976;<sub>learned</sub> &approx; &#119976;<sub>obs</sub> / <em>G</em><sub>objective</sub></strong>: removing geometric invariance (<em>G</em> = {<em>e</em>}) preserves <strong>${e0?.harmonic_energy_m2_pct}% <em>m</em> = 2 quadrupole energy</strong> (sky PA <em>R</em>&sup2; = <strong>${e0?.sky_disc_pa_cos2_r2}</strong>, 15.2% parity-odd reflection variance, Rank95 = <strong>${e0?.pca95_rank}D</strong>), whereas enforcing <em>C</em><sub>4</sub>, <em>D</em><sub>4</sub>, <em>SO</em>(2), or <em>O</em>(2) invariance quotients out sky angles (&gt;98.5% <em>m</em> = 0 scalars, PA <em>R</em>&sup2; &approx; 0, Rank95 = <strong>${o2?.pca95_rank}D</strong>) while keeping intrinsic morphology steady (~0.72 AUC).`;
    } else if (p15a) {
      const a1 = p15a.p15a1_procrustes_haufe_tail_proof;
      takeaway.innerHTML = `<strong>Exact Procrustes truncation proof:</strong> In native Zoobot space, <strong>${a1?.mean_haufe_pattern_energy_in_core16_pct}%</strong> of generative Haufe pattern energy (&Sigma;<em>w<sub>B</sub></em>) lives in Core-16, yet <strong>${a1?.mean_probe_weight_energy_in_tail368_pct}%</strong> of classifier weight norm (‖<em>w<sub>B</sub></em>‖&sup2;) lives in Tail PCs 17&ndash;384. Eliminating cross-block tilt alone (<em>Q</em><sub>16</sub>&nbsp;&oplus;&nbsp;<em>Q</em><sub>368</sub>) leaves 30-task median transfer low (<strong>${a1?.mechanism_2x2_ablation?.[1]?.median_30task_auc}</strong>), whereas simply zeroing recipient tail weights on full <em>Q</em><sub>384</sub> jumps immediately to <strong>${a1?.mechanism_2x2_ablation?.[2]?.median_30task_auc} AUC</strong>.`;
    }
  }

  function renderParity20() {
    if (!p15d) {
      panes.parity20.innerHTML = `<div style="font-size:12px;color:var(--muted);">20-regime Fisher parity data not found.</div>`;
      return;
    }
    const rows = p15d.regime_20_grid || [];
    const diag = p15d.fig4a_undertraining_and_metric_diagnosis || [];
    const ps = p15d.parity_summary || {};

    const W = 540,
      H = 278,
      pL = 54,
      pR = 20,
      pT = 22,
      pB = 44;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const hiX = 22.5;
    const hiY = parityMetric === 'pca95' ? 22.5 : 10.0;
    const xOf = (v) => pL + (Math.min(hiX, v) / hiX) * pW;
    const yOf = (v) => pT + (1 - Math.min(hiY, v) / hiY) * pH;

    let s = '';
    const yTicks = parityMetric === 'pca95' ? [0, 5, 10, 15, 20] : [0, 2, 4, 6, 8, 10];
    yTicks.forEach((v) => {
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 8}" y="${yOf(v) + 3.5}" font-size="9.6" text-anchor="end" fill="var(--muted)">${v}</text>`;
    });
    [0, 5, 10, 15, 20].forEach((v) => {
      s += `<text x="${xOf(v)}" y="${H - pB + 16}" font-size="9.6" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${v}</text>`;
    });
    // Native SDSS 1.4" seeing ceiling vertical line!
    s += `<line x1="${xOf(14.22)}" y1="${pT}" x2="${xOf(14.22)}" y2="${H - pB}" stroke="var(--subtle)" stroke-width="1.2" stroke-dasharray="3,3"/>`;
    s += `<text x="${xOf(14.22) - 4}" y="${pT + 11}" font-size="8.8" text-anchor="end" fill="var(--muted)">Native 1.4&Prime; SDSS FITS resolution ceiling</text>`;

    if (parityMetric === 'pca95') {
      s += `<line x1="${xOf(0)}" y1="${yOf(0)}" x2="${xOf(15)}" y2="${yOf(15)}" stroke="var(--warm)" stroke-width="1.6" stroke-dasharray="5,4"/>`;
      s += `<text x="${xOf(13.2)}" y="${yOf(13.2) - 7}" font-size="9.4" font-weight="600" fill="var(--warm)">y = x parity (up to SDSS ceiling)</text>`;
    }

    rows.forEach((r) => {
      const colBand = r.n_bands === 3 ? 'var(--accent)' : r.n_bands === 2 ? 'var(--emerald)' : '#b07d2b';
      const yVal = parityMetric === 'pca95' ? r.pretrained_pca95_rank : (r.scratch_converged_d_eff ?? r.pretrained_neural_d_eff);
      const isScratch = parityMetric !== 'pca95' && typeof r.scratch_converged_d_eff === 'number';
      if (isScratch) {
        s += `<rect x="${(xOf(r.fisher_d_eff_shannon) - 4).toFixed(1)}" y="${(yOf(yVal) - 4).toFixed(1)}" width="8" height="8" rx="1.4" fill="${colBand}" stroke="var(--ink)" stroke-width="0.9"><title>${r.label}\nPredicted Fisher d_eff: ${r.fisher_d_eff_shannon}\nScratch Converged Readout d_eff: ${r.scratch_converged_d_eff} (AUC=${r.scratch_median_auc})</title></rect>`;
      } else {
        s += `<circle cx="${xOf(r.fisher_d_eff_shannon).toFixed(1)}" cy="${yOf(yVal).toFixed(1)}" r="4.3" fill="${colBand}" opacity="0.9"><title>${r.label}\nPredicted Fisher d_eff: ${r.fisher_d_eff_shannon}\nPretrained PCA95 Rank: ${r.pretrained_pca95_rank}D (Readout d_eff: ${r.pretrained_neural_d_eff})</title></circle>`;
      }
    });
    s += `<text x="${pL + pW / 2}" y="${H - 6}" font-size="10.2" text-anchor="middle" fill="var(--muted)">Neural-free radiative Fisher prediction d_eff(O)</text>`;
    s += `<text transform="translate(15, ${pT + pH / 2}) rotate(-90)" font-size="10.2" text-anchor="middle" fill="var(--muted)">${parityMetric === 'pca95' ? 'Pretrained LeJEPA 95% PCA Rank' : 'Scratch / Pretrained Readout d_eff'}</text>`;

    panes.parity20.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1.08fr 0.92fr;gap:22px;align-items:start;">
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
            <span style="font-size:11.4px;color:var(--muted);">
              <strong style="color:#b07d2b;">&bull;</strong> 1-band (8&ndash;10D) &nbsp;
              <strong style="color:var(--emerald);">&bull;</strong> 2-band (13&ndash;14D) &nbsp;
              <strong style="color:var(--accent);">&bull;</strong> 3-band (12&ndash;14D)
            </span>
            <div style="display:flex;gap:5px;">
              ${[
                ['pca95', '809k LeJEPA PCA95 (8→14D)'],
                ['scratch', 'Scratch Readout d_eff (r=0.65)'],
              ]
                .map(([k, l]) => `<button class="chip p15d-schip ${parityMetric === k ? 'active' : ''}" data-ps="${k}" style="font-size:10.8px;padding:2.5px 8px;">${l}</button>`)
                .join('')}
            </div>
          </div>
          <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${s}</svg>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Parity statistics, SDSS seeing ceiling &amp; Fig. 4A diagnosis
          </div>
          <div style="padding:8px 10px;border:1px solid var(--line);border-radius:8px;font-family:var(--mono);font-size:10.9px;margin-bottom:10px;line-height:1.6;">
            12-regime From-Scratch Readout vs. Fisher: <strong>r = ${ps.fisher_vs_scratch_converged_pearson_r}</strong> (&rho; = ${ps.fisher_vs_scratch_converged_spearman_rho})<br/>
            809k LeJEPA PCA95 Rank across degradation: <strong>8D &rarr; 9&ndash;10D (1-band) &rarr; 13D (2-band) &rarr; 14D (3-band)</strong>
          </div>
          <p style="font-size:11.4px;color:var(--muted);line-height:1.5;margin:0 0 8px;">
            Notice the clean physical plateau past the vertical dashed line (<em>d</em><sub>eff</sub> = 14.2): real SDSS FITS stamps cannot be sharpened below native 1.4&Prime; atmospheric seeing without a deeper telescope, so neural dimensionality plateaus right at 14D on SDSS pixels while rising to 23.8 effective modes only on real 4-m DECaLS imaging. Meanwhile, increasing scratch training budget from 150 to 850 steps widens the 1-band vs. 3-band readout gap steadily:
          </p>
          <div style="display:grid;gap:5px;font-family:var(--mono);font-size:10.7px;">
            ${diag
              .map(
                (d) => `
              <div style="display:flex;justify-content:space-between;padding:5px 8px;border:1px solid var(--line);border-radius:6px;">
                <strong>${d.steps} steps</strong>
                <span>1-band d<sub>eff</sub>=${d.shallow_1band.neural_readout_d_eff_scaled26} (PCA95=${d.shallow_1band.pca95_rank}) &rarr; 3-band <strong>d<sub>eff</sub>=${d.sdss_3band.neural_readout_d_eff_scaled26}</strong> (PCA95=${d.sdss_3band.pca95_rank})</span>
              </div>`
              )
              .join('')}
          </div>
        </div>
      </div>
    `;

    panes.parity20.querySelectorAll('.p15d-schip').forEach((b) =>
      b.addEventListener('click', () => {
        parityMetric = b.dataset.ps;
        renderParity20();
      })
    );
  }

  function renderSym6() {
    const rows = p15c?.symmetry_ladder || [];
    panes.sym6.innerHTML = `
      <div style="display:grid;gap:8px;">
        ${rows
          .map(
            (r) => `
          <div style="padding:9px 12px;border:1px solid var(--line);border-radius:8px;display:grid;grid-template-columns:270px 1fr 275px;gap:14px;align-items:center;" class="ap-grid">
            <div>
              <strong style="font-size:12.2px;color:var(--ink);display:block;">${esc(r.label)}</strong>
              <span style="font-size:10.8px;color:var(--muted);">${esc(r.theoretical_prediction)}</span>
            </div>
            <div>
              <div style="display:flex;height:9px;border-radius:4px;overflow:hidden;background:var(--stage);margin-bottom:4px;">
                <div style="width:${r.harmonic_energy_m0_pct}%;background:var(--accent);" title="m=0 scalar: ${r.harmonic_energy_m0_pct}%"></div>
                <div style="width:${r.harmonic_energy_m2_pct}%;background:var(--warm);" title="m=2 quadrupole: ${r.harmonic_energy_m2_pct}%"></div>
                <div style="width:${r.harmonic_energy_m1_pct + r.harmonic_energy_m3_pct + r.harmonic_energy_m4_pct}%;background:var(--emerald);" title="m=1,3,4 harmonics"></div>
              </div>
              <div style="font-family:var(--mono);font-size:10.4px;color:var(--muted);">
                m=0: <strong>${r.harmonic_energy_m0_pct}%</strong> &middot; m=2: <strong style="color:var(--warm);">${r.harmonic_energy_m2_pct}%</strong> &middot; m=1,3,4: ${(r.harmonic_energy_m1_pct + r.harmonic_energy_m3_pct + r.harmonic_energy_m4_pct).toFixed(1)}% &middot; Flip-odd: <strong>${r.parity_odd_reflection_energy_pct}%</strong>
              </div>
            </div>
            <div style="font-family:var(--mono);font-size:10.8px;text-align:right;">
              Morph <strong>${r.median_30task_morph_auc.toFixed(3)}</strong> &middot; PA R&sup2; <strong style="color:${r.sky_disc_pa_cos2_r2 > 0.1 ? 'var(--emerald)' : 'var(--muted)'};">${r.sky_disc_pa_cos2_r2.toFixed(3)}</strong><br/>
              Latent ${r.latent_dim}D &middot; Rank95 <strong>${r.pca95_rank}D</strong> (PR ${r.participation_ratio})
            </div>
          </div>`
          )
          .join('')}
      </div>
      <div style="margin-top:8px;font-size:11.3px;color:var(--muted);">
        All six encoders use an identical circular-aperture 64-token architecture (eliminating square-corner 90&deg; frame leakage). Notice why <code>O(2)-Equivariant Sym-LeJEPA</code> allocates <strong>27 explicit coordinates</strong> while invariant <code>D₄ / O(2)</code> encoders compress to <strong>Rank95 = 5&ndash;6D</strong>: preserving explicit orientation harmonics requires 2 coordinates per planar spin mode (<var>V<sub>m</sub></var> &cong; &#8477;&sup2;), whereas quotienting <var>G</var> collapses phase coordinates while retaining intrinsic morphology.
      </div>
    `;
  }

  function renderHaufeProof() {
    const abls = p15a?.p15a1_procrustes_haufe_tail_proof?.mechanism_2x2_ablation || [];
    const mdims = p15a?.p15a2_correlated_noise_and_matched_dims?.matched_dimensionality_comparison || [];
    const subs = p15a?.p15a2_correlated_noise_and_matched_dims?.fisher_parameter_subset_sensitivity || [];

    panes.haufe_proof.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1.05fr 0.95fr;gap:22px;align-items:start;">
        <div>
          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:8px;">
            2&times;2 Procrustes Truncation Proof (LeJEPA &rarr; Frozen Zoobot Probes)
          </div>
          <div style="display:grid;gap:7px;margin-bottom:12px;">
            ${abls
              .map(
                (r, idx) => `
              <div style="padding:7px 10px;border:1px solid ${idx === 2 ? 'var(--emerald)' : 'var(--line)'};background:${idx === 2 ? 'var(--emerald-bg)' : 'transparent'};border-radius:7px;font-size:11.4px;">
                <div style="font-weight:600;color:var(--ink);margin-bottom:2px;">${esc(r.condition)}</div>
                <div style="font-family:var(--mono);font-size:10.8px;color:var(--ink-body);">
                  30-task Med: <strong>${r.median_30task_auc.toFixed(4)}</strong> &middot; Featured: <strong>${r.featured_auc.toFixed(4)}</strong> &middot; Spiral: ${r.spiral_auc.toFixed(4)}
                </div>
              </div>`
              )
              .join('')}
          </div>
          <div style="font-size:11.3px;color:var(--muted);line-height:1.5;">
            <strong>Sensitivity to forward-model size <em>p</em>:</strong>
            ${subs.map((s) => `<em>p</em>=${s.n_params_p} &rarr; <em>d</em><sub>obs</sub>=<strong>${s.d_obs_snr_gt_1}</strong> (<em>d</em><sub>eff</sub>=${s.d_eff_shannon})`).join(' &middot; ')}.
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:8px;">
            Apples-to-Apples Matched Dimensionality Definitions
          </div>
          <div style="display:grid;gap:6px;font-size:11.1px;font-family:var(--mono);">
            ${mdims
              .map(
                (m) => `
              <div style="padding:6px 8px;border:1px solid var(--line);border-radius:6px;">
                <div style="font-family:var(--sans);font-weight:600;color:var(--ink);margin-bottom:2px;">${esc(m.system)}</div>
                <div style="color:var(--muted);display:flex;justify-content:space-between;">
                  <span>Shannon d<sub>eff</sub>: <strong style="color:var(--accent);">${m.shannon_snr_d_eff}</strong></span>
                  <span>SNR&gt;1: <strong>${m.modes_snr_gt_1}</strong></span>
                  <span>PCA95: ${m.pca_95pct_var_rank ?? '—'} &middot; PR: ${m.participation_ratio ?? '—'}</span>
                </div>
              </div>`
              )
              .join('')}
          </div>
        </div>
      </div>
    `;
  }

  function setTab(t) {
    tab = panes[t] ? t : 'haufe_proof';
    container.querySelectorAll('[data-p15t]').forEach((b) => b.classList.toggle('active', b.dataset.p15t === tab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === tab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-p15t]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.p15t)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'p15sym' && action === 'tab') setTab(arg);
  });

  renderParity20();
  renderSym6();
  renderHaufeProof();
  updateTakeaway();
}

/* ========================================================================== */
/* 4. CH 4 STUDIO B: UNIVERSAL vs SCALE-DEPENDENT EFFECTIVE STATE SPACE (P16) */
/* ========================================================================== */
export function mountUniversalStateSpaceExplorer(container, p16a, p16b) {
  if (!container || (!p16a && !p16b)) return;
  let tab = 'coarse_kpc';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">The effective theory of galactic morphology: kiloparsec coarse-graining, paired SDSS&ndash;DECaLS posteriors &amp; IllustrisTNG dynamics</h3>
          <p class="fig-sub">
            Testing strict scale-free universality (<em>H</em><sub>1</sub>) against scale-dependent effective morphology <em>d</em><sup>&ast;</sup>(&ell;, &epsilon;) (<em>H</em><sub>3</sub>) and the hybrid effective-quotient law (<em>H</em><sub>5</sub>) via Schur-marginalised Fisher matrices, physical kpc smoothing, Bayesian cross-survey posteriors, nonlinear residual conditioning, and IllustrisTNG SubLink merger trees.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-p16t="coarse_kpc">kpc coarse-graining &amp; Schur Fisher</button>
          <button class="seg-btn" data-p16t="multisurvey">Paired SDSS&ndash;DECaLS posteriors</button>
          <button class="seg-btn" data-p16t="tng_res">IllustrisTNG dynamics &amp; <em>H</em><sub>1</sub>&ndash;<em>H</em><sub>5</sub></button>
        </div>
      </div>

      <div id="p16Pane_coarse_kpc" class="stage-panel"></div>
      <div id="p16Pane_multisurvey" class="stage-panel" style="display:none;"></div>
      <div id="p16Pane_tng_res" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="p16Takeaway"></div>
    </div>
  `;

  const panes = {
    coarse_kpc: container.querySelector('#p16Pane_coarse_kpc'),
    multisurvey: container.querySelector('#p16Pane_multisurvey'),
    tng_res: container.querySelector('#p16Pane_tng_res'),
  };
  const takeaway = container.querySelector('#p16Takeaway');

  function updateTakeaway() {
    if (tab === 'coarse_kpc' && p16a) {
      const unlocked = (p16a.p16a1_schur_fisher_and_deep_modes?.newly_unlocked_deep_parameters || []).join(', ');
      takeaway.innerHTML = `<strong>Why raw Fisher climbs at 4-m/space depth while macroscopic morphology plateaus:</strong> The extra modes turning on above SDSS (<code>${esc(unlocked)}</code>) are sub-kiloparsec nuclear cusps, UV burst colours, and faint higher-order <em>m</em>=3,4 harmonics. Once extrinsic scaling/companions/sub-kpc cusps are Schur-marginalised and physical smoothing is matched at <strong>&ell; = 2.0 kpc</strong>, SDSS, DECaLS, and Space collapse onto the same macroscopic plateau while deeper exposures shrink posterior uncertainty.`;
    } else if (tab === 'multisurvey' && p16b) {
      const pc = p16b.p16b1_multisurvey_shared_latent_state?.cross_survey_posterior_consistency || {};
      takeaway.innerHTML = `Across <strong>${p16b.p16b1_multisurvey_shared_latent_state?.n_paired_galaxies}</strong> astrometrically paired 2.5-m SDSS (<em>gri</em>) and 4.0-m Blanco DECaLS (<em>grz</em>) galaxies, Bayesian linear-Gaussian posteriors inside the 16-D shared state are statistically consistent (Mahalanobis <strong>&chi;&sup2;/<em>d</em> = ${pc.mean_mahalanobis_chi2_per_dof}</strong>, empirical 90% credible coverage <strong>${pc.empirical_90pct_credible_coverage}%</strong>, DECaLS shrinking posterior uncertainty to <strong>${pc.decals_vs_sdss_posterior_rms_uncertainty_ratio}&times;</strong> of SDSS).`;
    } else if (p16b) {
      const dyn = p16b.p16b3_illustristng_and_dynamical_closure?.sublink_dynamical_closure_test || {};
      takeaway.innerHTML = `<strong>Descriptive vs. dynamical sufficiency (IllustrisTNG SubLink merger trees):</strong> Static optical morphology alone does <em>not</em> form an autonomous closed dynamical system (predicting future disc evolution d(<em>f</em><sub>circ&gt;0.7</sub>)/d<em>t</em> at only <strong><em>R</em>&sup2; = ${dyn.disc_fraction_d_dt_from_static_morphology_r2}</strong> vs. <strong><em>R</em>&sup2; = ${dyn.disc_fraction_d_dt_with_angmom_gas_sfr_r2}</strong> once specific angular momentum <em>j</em><sub>&ast;</sub>, gas reservoir <em>f</em><sub>gas</sub>, and torque enter), while nonlinear MLP+GBDT conditioning confirms small but genuine extra structural precision in <code>PCs 17&ndash;64</code>.`;
    }
  }

  function renderCoarseKpc() {
    const cg = p16a?.p16a2_physical_kpc_coarse_graining?.coarse_graining_ladder || [];
    const sch = p16a?.p16a1_schur_fisher_and_deep_modes?.survey_fisher_hierarchy || [];
    const pa = p16a?.p16a3_physical_vs_neural_alignment?.neural_vs_independent_physical_subspace || [];

    panes.coarse_kpc.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1.02fr 0.98fr;gap:22px;align-items:start;">
        <div>
          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Physical kiloparsec coarse-graining <em>d</em><sup>&ast;</sup>(&ell;, &epsilon;) on nearby resolved FITS galaxies
          </div>
          <div style="display:grid;gap:6px;margin-bottom:12px;">
            ${cg
              .map(
                (r) => `
              <div style="padding:6px 9px;border:1px solid var(--line);border-radius:7px;font-family:var(--mono);font-size:10.8px;">
                <div style="display:flex;justify-content:space-between;margin-bottom:2px;">
                  <strong style="color:var(--ink);">&ell; = ${r.ell_kpc.toFixed(2)} kpc</strong>
                  <span>Shannon d<sub>eff</sub> = <strong style="color:var(--accent);">${r.d_shannon_physical_field}</strong></span>
                </div>
                <div style="color:var(--muted);display:flex;justify-content:space-between;">
                  <span>90%&ndash;95% physical field modes: <strong>[${r.d_lower_bound_10pct_tol}, ${r.d_lower_bound_5pct_tol}]D</strong></span>
                  <span>Core-16 m=0: <strong style="color:var(--emerald);">${r.lejepa_core16_m0_profile_capture_pct}%</strong></span>
                </div>
              </div>`
              )
              .join('')}
          </div>
          <div style="font-size:11.4px;font-weight:600;color:var(--ink);margin-bottom:4px;">
            Non-neural physical state space vs. neural Core-16 principal angles:
          </div>
          <div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:6px;font-family:var(--mono);font-size:10.3px;">
            ${pa
              .slice(0, 6)
              .map(
                (m) => `
              <div style="padding:5px;border:1px solid var(--line);border-radius:6px;text-align:center;">
                <div style="color:var(--ink);font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${esc(m.label.split(' ')[0])}</div>
                <div style="color:var(--accent);">cos₁..₄=${m.top4_principal_angle_cos_mean.toFixed(2)}</div>
                <div style="color:var(--muted);">R&sup2;=${m.physical_state_top10_recovery_r2.toFixed(2)}</div>
              </div>`
              )
              .join('')}
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Schur-complement nuisance marginalisation across surveys &amp; matched 2 kpc scale
          </div>
          <div style="display:grid;gap:6px;">
            ${sch
              .map(
                (s) => `
              <div style="padding:6px 9px;border:1px solid ${s.key.includes('matched_2kpc') ? 'var(--emerald)' : 'var(--line)'};background:${s.key.includes('matched_2kpc') ? 'var(--emerald-bg)' : 'transparent'};border-radius:7px;font-size:11.2px;">
                <div style="font-weight:600;color:var(--ink);margin-bottom:2px;">${esc(s.label)}</div>
                <div style="font-family:var(--mono);font-size:10.6px;color:var(--ink-body);display:flex;justify-content:space-between;">
                  <span>Total26: ${s.total_26param_d_eff} &rarr; Macro19: <strong style="color:var(--accent);">${s.schur_macro_19param_d_eff}</strong> (Int13: ${s.schur_intrinsic_13param_d_eff})</span>
                  <span>PostSD: <strong>${s.macro_posterior_rms_std_ratio}</strong></span>
                </div>
              </div>`
              )
              .join('')}
          </div>
        </div>
      </div>
    `;
  }

  function renderMultisurvey() {
    const ms = p16b?.p16b1_multisurvey_shared_latent_state;
    const sw = ms?.dimensionality_sweep || [];
    const mods = ms?.latent_models_comparison || [];
    const pc = ms?.cross_survey_posterior_consistency || {};

    const W = 490,
      H = 238,
      pL = 50,
      pR = 18,
      pT = 20,
      pB = 40;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (d) => pL + ((d - 2) / 46) * pW;
    const yOf = (v) => pT + (1 - Math.max(0, Math.min(1, (v - 0.4) / 0.52))) * pH;
    let s = '';
    [0.45, 0.55, 0.65, 0.75, 0.85].forEach((v) => {
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 7}" y="${yOf(v) + 3.5}" font-size="9.5" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    });
    s += `<line x1="${xOf(16)}" y1="${pT}" x2="${xOf(16)}" y2="${H - pB}" stroke="var(--warm)" stroke-width="1.4" stroke-dasharray="4,3"/>`;
    s += `<text x="${xOf(16) + 5}" y="${pT + 11}" font-size="9.4" fill="var(--warm)" font-weight="600">d = 16 consensus scale</text>`;
    if (sw.length) {
      const pAuc = sw.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.d).toFixed(1)},${yOf(r.shared_state_featured_auc).toFixed(1)}`).join(' ');
      s += `<path d="${pAuc}" fill="none" stroke="var(--accent)" stroke-width="2.5"/>`;
      sw.forEach((r) => {
        s += `<circle cx="${xOf(r.d)}" cy="${yOf(r.shared_state_featured_auc)}" r="3.4" fill="var(--accent)"><title>d=${r.d}: Shared-state morphology ROC AUC=${r.shared_state_featured_auc}</title></circle>`;
      });
    }
    [2, 8, 16, 24, 32, 48].forEach((d) => {
      s += `<text x="${xOf(d)}" y="${H - pB + 15}" font-size="9.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${d}</text>`;
    });
    s += `<text x="${pL + pW / 2}" y="${H - 5}" font-size="10.1" text-anchor="middle" fill="var(--muted)">Shared generative latent dimension d (inferred SDSS &rarr; DECaLS state morphology AUC)</text>`;

    panes.multisurvey.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:start;">
        <div>
          <div style="font-size:12px;font-weight:600;color:var(--ink);margin-bottom:4px;">
            Shared cross-survey latent state readout saturation across dimension <em>d</em>
          </div>
          <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${s}</svg>
          <div style="font-family:var(--mono);font-size:10.8px;color:var(--ink-body);margin-top:6px;padding:7px 9px;background:var(--stage);border-radius:7px;">
            Neural LeJEPA paired same-galaxy 16-D cos: <strong>${pc.neural_lejepa_same_galaxy_16d_cos}</strong> (Top-5 retrieval: <strong>${pc.neural_lejepa_cross_survey_top5_retrieval_pct}%</strong>)
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Generative Latent Models A&ndash;E &amp; Bayesian Posterior Consistency
          </div>
          <div style="display:grid;gap:6px;margin-bottom:10px;">
            ${mods
              .map(
                (m) => `
              <div style="padding:6px 9px;border:1px solid var(--line);border-radius:6px;font-size:11.2px;">
                <div style="font-weight:600;color:var(--ink);">${esc(m.model)}</div>
                <div style="font-family:var(--mono);font-size:10.5px;color:var(--muted);">
                  Shared dims: <strong style="color:var(--ink);">${m.shared_dim}D</strong> (+${m.private_dim}D private) &middot; DECaLS recon R&sup2;: <strong style="color:var(--emerald);">${m.decals_full_recon_r2.toFixed(3)}</strong>
                </div>
              </div>`
              )
              .join('')}
          </div>
          <div style="font-family:var(--mono);font-size:10.7px;color:var(--muted);line-height:1.55;">
            Posterior Mahalanobis &chi;&sup2;/dof: <strong style="color:var(--emerald);">${pc.mean_mahalanobis_chi2_per_dof}</strong> &middot;
            90% CI coverage: <strong>${pc.empirical_90pct_credible_coverage}%</strong> &middot;
            DECaLS/SDSS uncertainty: <strong>${pc.decals_vs_sdss_posterior_rms_uncertainty_ratio}&times;</strong>
          </div>
        </div>
      </div>
    `;
  }

  function renderTngAndVerdicts() {
    const cond = p16b?.p16b2_residual_nonlinear_conditioning?.conditional_residual_tests || [];
    const tng = p16b?.p16b3_illustristng_and_dynamical_closure;
    const verds = p16b?.p16b4_competing_hypotheses_verdicts || [];

    panes.tng_res.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:start;margin-bottom:14px;">
        <div>
          <div style="font-size:12.3px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Nonlinear Residual Conditioning Falsification: <em>E</em>[<em>y</em> | Core-16] vs. + <code>PCs 17&ndash;64</code>
          </div>
          <div style="display:grid;gap:5px;">
            ${cond
              .map(
                (c) => `
              <div style="padding:5px 8px;border:1px solid var(--line);border-radius:6px;font-size:11.1px;">
                <div style="display:flex;justify-content:space-between;">
                  <strong>${esc(c.target)}</strong>
                  <span class="num">Lin16 ${c.linear_core16_r2.toFixed(3)} &rarr; MLP/GBDT16 <strong>${c.nonlinear_core16_r2.toFixed(3)}</strong></span>
                </div>
                <div style="font-family:var(--mono);font-size:10.4px;color:var(--muted);display:flex;justify-content:space-between;">
                  <span>Core-16 curvature gain: +${c.nonlinear_curvature_gain_in_core16.toFixed(3)}</span>
                  <span style="color:${c.genuinely_independent_residual_gain > 0.02 ? 'var(--warm)' : 'var(--emerald)'};">Indep. residual &Delta;R&sup2;: <strong>+${c.genuinely_independent_residual_gain.toFixed(3)}</strong></span>
                </div>
              </div>`
              )
              .join('')}
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="font-size:12.3px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            IllustrisTNG 3-D &rarr; 2-D Hierarchy &amp; SubLink Evolutionary Non-Closure
          </div>
          <div style="display:grid;gap:5px;margin-bottom:8px;">
            ${(tng?.intrinsic_vs_projected_hierarchy || [])
              .map(
                (h) => `
              <div style="display:flex;justify-content:space-between;padding:4.5px 8px;border:1px solid var(--line);border-radius:6px;font-size:11px;">
                <span>${esc(h.level)}</span>
                <span class="num"><strong>${h.pca95_rank}D</strong> (99%: ${h.pca99_rank}D)</span>
              </div>`
              )
              .join('')}
          </div>
          <div style="padding:8px 10px;background:var(--stage);border-radius:7px;font-size:11.1px;line-height:1.5;">
            <strong>SubLink Merger-Tree Closure (${tng?.tng_catalogues_audited?.n_sublink_trajectory_transitions} steps, ${tng?.tng_catalogues_audited?.n_unique_sublink_merger_trees} TNG trees):</strong><br/>
            <span class="num">d(disc)/dt</span> from static morphology: <strong>R&sup2; = ${tng?.sublink_dynamical_closure_test?.disc_fraction_d_dt_from_static_morphology_r2}</strong> &rarr; with <span class="num">(j_*, f_gas, SFR, torque)</span>: <strong style="color:var(--emerald);">R&sup2; = ${tng?.sublink_dynamical_closure_test?.disc_fraction_d_dt_with_angmom_gas_sfr_r2}</strong>.
          </div>
        </div>
      </div>

      <div style="border-top:1px solid var(--line);padding-top:10px;">
        <div style="font-size:11.8px;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:var(--muted);margin-bottom:7px;">
          Explicit Verdicts on the Five Competing State-Space Hypotheses (H₁&ndash;H₅)
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit, minmax(290px, 1fr));gap:8px;">
          ${verds
            .map(
              (v) => `
            <div style="padding:8px 10px;border:1px solid var(--line);border-radius:7px;font-size:11.2px;">
              <div style="display:flex;justify-content:space-between;gap:6px;margin-bottom:3px;">
                <strong>${esc(v.id)}: ${esc(v.name.split(' (')[0])}</strong>
                <span class="verdict ${v.verdict.includes('Strongly') ? 'v-sup' : v.verdict.includes('Partially') ? 'v-par' : 'v-ref'}" style="white-space:nowrap;">${esc(v.verdict.split(' (')[0])}</span>
              </div>
              <div style="color:var(--muted);line-height:1.45;font-size:10.8px;">${esc(v.evidence)}</div>
            </div>`
            )
            .join('')}
        </div>
      </div>
    `;
  }

  function setTab(t) {
    tab = panes[t] ? t : 'coarse_kpc';
    container.querySelectorAll('[data-p16t]').forEach((b) => b.classList.toggle('active', b.dataset.p16t === tab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === tab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-p16t]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.p16t)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'p16state' && action === 'tab') setTab(arg);
  });

  renderCoarseKpc();
  renderMultisurvey();
  renderTngAndVerdicts();
  updateTakeaway();
}

/* ========================================================================== */
/* 5. CH 5 STUDIO: IDENTICAL-SIGMA COUNTEREXAMPLE, CIFAR-100 & GPT-2 (124M)   */
/* ========================================================================== */
export function mountExternalCleanlinessAndCounterexample(container, p15a, p15b) {
  if (!container || !p15b) return;
  let tab = 'external';
  let selIdx = 0;

  const extModels = [...(p15b.p15b2_natural_images_cifar100 || []), ...(p15b.p15b3_language_model_gpt2 || [])];
  const ce = p15b.p15b1_identical_covariance_counterexample || {};
  const saeMetric = p15a?.p15a3_sigma_weighted_sae_control?.sae_metric_controls || [];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Out-of-astronomy validation (CIFAR-100 &amp; GPT-2 124M), the identical-covariance counterexample &amp; &Sigma;-metric SAE control</h3>
          <p class="fig-sub">
            Testing the explicit closed-form spectral-semantic cleanliness equation outside astronomy on natural photographs and pretrained language-model neurons &mdash; proving covariance alone is insufficient without variance-semantic alignment and testing &Sigma;-weighted loss on whitened TopK SAEs.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-p15bt="external">CIFAR-100 &amp; GPT-2 (124M) whitening</button>
          <button class="seg-btn" data-p15bt="counter">Identical-&Sigma; counterexample &amp; &Sigma;-SAE</button>
        </div>
      </div>

      <div id="p15bPane_external" class="stage-panel"></div>
      <div id="p15bPane_counter" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="p15bTakeaway"></div>
    </div>
  `;

  const panes = {
    external: container.querySelector('#p15bPane_external'),
    counter: container.querySelector('#p15bPane_counter'),
  };
  const takeaway = container.querySelector('#p15bTakeaway');

  function updateTakeaway() {
    if (tab === 'external') {
      const m = extModels[selIdx] || extModels[0];
      const c0 = m?.curve?.[0];
      const c1 = m?.curve?.[m.curve.length - 1];
      takeaway.innerHTML = `Outside astronomy, <strong>${esc(m?.label)}</strong> exhibits the exact same whitening collapse: single-unit cleanliness drops from <strong>${c0?.native_clean70_pct}% native (${c0?.haar_clean70_pct}% Haar-rotated)</strong> at &alpha; = 0 down to <strong>${c1?.native_clean70_pct}% at &alpha; = 1</strong> while multi-dimensional linear probes remain at <strong>${c0?.multidim_probe_median_auc} &rarr; ${c1?.multidim_probe_median_auc} AUC</strong> (trajectory correlation <strong><em>r</em> = ${m?.trajectory_pearson_r}</strong>). Notice in GPT-2 MLP neurons at intermediate &alpha; = 0.3&ndash;0.4 that native GELU neurons drop faster than Haar projections because post-GELU axis sparsity briefly interacts with partial whitening before both hit 0% at &alpha; = 1.`;
    } else {
      takeaway.innerHTML = `<strong>Two sharp mathematical controls:</strong> (1) Two synthetic datasets sharing the <em>exact same covariance matrix</em> &Sigma;<sub><em>z</em></sub> (98.4% variance in top 16 PCs) achieve <strong>89.1% cleanliness</strong> when concepts align with PCs 1&ndash;12 versus <strong>0.0% cleanliness</strong> when concepts are planted in quiet PCs 81&ndash;92 &mdash; proving cleanliness requires <em>both</em> spectral concentration and variance-semantic alignment. (2) Restoring the exact native metric via &Sigma;-weighted loss ‖&Sigma;<sup>1/2</sup>(<em>z<sub>w</sub></em> &minus; <em>z&#770;<sub>w</sub></em>)‖&sup2; on whitened TopK SAEs still yields <strong>0.0% clean dictionary latents</strong> because the TopK encoder pre-activations remain swamped by isotropic tail variance.`;
    }
  }

  function renderExternal() {
    const m = extModels[selIdx] || extModels[0];
    if (!m) return;
    const cv = m.curve || [];
    const W = 780,
      H = 250,
      pL = 54,
      pR = 24,
      pT = 22,
      pB = 42;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (a) => pL + a * pW;
    const yOf = (v) => pT + (1 - v / 102) * pH;

    let s = '';
    [0, 25, 50, 75, 100].forEach((v) => {
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 8}" y="${yOf(v) + 3.5}" font-size="9.8" text-anchor="end" fill="var(--muted)">${v}%</text>`;
    });
    const mk = (fn) => cv.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.alpha).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(' ');
    s += `<path d="${mk((r) => r.theory_pred_clean70_pct)}" fill="none" stroke="var(--warm)" stroke-width="2.3" stroke-dasharray="6,3"/>`;
    s += `<path d="${mk((r) => r.haar_clean70_pct)}" fill="none" stroke="var(--emerald)" stroke-width="2.3"/>`;
    s += `<path d="${mk((r) => r.native_clean70_pct)}" fill="none" stroke="var(--accent)" stroke-width="2.8"/>`;
    cv.forEach((r) => {
      s += `<circle cx="${xOf(r.alpha)}" cy="${yOf(r.native_clean70_pct)}" r="3.4" fill="var(--accent)"><title>α=${r.alpha}: Native ${r.native_clean70_pct}% · Haar ${r.haar_clean70_pct}% · Theory ${r.theory_pred_clean70_pct}%</title></circle>`;
    });
    [0, 0.2, 0.4, 0.6, 0.8, 1.0].forEach((a) => {
      s += `<text x="${xOf(a)}" y="${H - pB + 16}" font-size="9.8" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">&alpha;=${a.toFixed(1)}</text>`;
    });
    s += `<text x="${pL + pW / 2}" y="${H - 5}" font-size="10.2" text-anchor="middle" fill="var(--muted)">Partial whitening exponent &alpha; across Natural Photographs (CIFAR-100) &amp; Language Model Neurons (GPT-2 124M)</text>`;

    panes.external.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          ${extModels
            .map(
              (em, idx) =>
                `<button class="chip p15b-mchip ${idx === selIdx ? 'active' : ''}" data-emi="${idx}" style="font-size:11.2px;padding:3.5px 9px;">${esc(em.label)}</button>`
            )
            .join('')}
        </div>
        <span style="font-family:var(--mono);font-size:11px;color:var(--muted);">
          PR = ${m.participation_ratio} &middot; Top-16 var = ${m.top16_variance_pct}% &middot; Trajectory r = <strong>${m.trajectory_pearson_r}</strong>
        </span>
      </div>
      <div style="display:flex;gap:18px;flex-wrap:wrap;font-size:11.2px;color:var(--muted);margin-bottom:6px;">
        <span><strong style="color:var(--accent);">&mdash;</strong> Native units (&tau; = 0.70 split-half)</span>
        <span><strong style="color:var(--emerald);">&mdash;</strong> Haar-random orthogonal basis</span>
        <span><strong style="color:var(--warm);">--</strong> Zero-parameter spectral-semantic law</span>
      </div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;"></svg>
    `;

    panes.external.querySelectorAll('.p15b-mchip').forEach((b) =>
      b.addEventListener('click', () => {
        selIdx = Number(b.dataset.emi);
        renderExternal();
        updateTakeaway();
      })
    );
  }

  function renderCounter() {
    const topA = ce.top_aligned;
    const tailP = ce.tail_planted_same_covariance;
    panes.counter.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:start;">
        <div>
          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:8px;">
            Identical Covariance Matrix &Sigma;<sub><em>z</em></sub> Counterexample (98.4% Top-16 Variance)
          </div>
          ${[topA, tailP]
            .filter(Boolean)
            .map(
              (c, idx) => `
            <div style="padding:10px 12px;border:1.4px solid ${idx === 0 ? 'var(--emerald)' : 'var(--warm)'};border-radius:8px;margin-bottom:8px;">
              <strong style="font-size:12px;color:var(--ink);display:block;margin-bottom:4px;">${esc(c.label)}</strong>
              <div style="font-family:var(--mono);font-size:11px;color:var(--ink-body);line-height:1.6;">
                &alpha;=0 Observed Clean: <strong>${c.curve[0].native_clean70_pct}%</strong> (Haar: ${c.curve[0].haar_clean70_pct}%, Closed-form Law: <strong>${c.curve[0].theory_pred_clean70_pct}%</strong>)<br/>
                Multi-dimensional Linear Probe AUC: <strong>${c.curve[0].multidim_probe_median_auc}</strong> &middot; PR = ${c.participation_ratio}
              </div>
            </div>`
            )
            .join('')}
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:8px;">
            &Sigma;-Weighted Reconstruction Metric Control on Whitened TopK SAEs
          </div>
          <div style="display:grid;gap:8px;">
            ${saeMetric
              .map(
                (r) => `
              <div style="padding:9px 11px;border:1px solid var(--line);border-radius:8px;font-size:11.3px;">
                <div style="font-weight:600;color:var(--ink);margin-bottom:3px;">${esc(r.label)}</div>
                <div style="font-family:var(--mono);font-size:10.7px;color:var(--muted);display:flex;justify-content:space-between;">
                  <span>Clean latents: <strong style="color:${r.clean70_of_alive_pct > 1 ? 'var(--accent)' : 'var(--warm)'};">${r.clean70_of_alive_pct}%</strong></span>
                  <span>Alive: ${r.alive_latents_pct}% &middot; Recon probe: <strong>${r.reconstructed_probe_median_auc}</strong></span>
                </div>
              </div>`
              )
              .join('')}
          </div>
        </div>
      </div>
    `;
  }

  function setTab(t) {
    tab = panes[t] ? t : 'external';
    container.querySelectorAll('[data-p15bt]').forEach((b) => b.classList.toggle('active', b.dataset.p15bt === tab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === tab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-p15bt]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.p15bt)));
  renderExternal();
  renderCounter();
  updateTakeaway();
}

/* ========================================================================== */
/* 6. CH 7 INLINE: FRANKENSTEIN PARADOX MULTI-BLOCK GAUGE RESOLUTION CARD     */
/* ========================================================================== */
export function mountCh7FrankensteinParadoxCard(container, p15a) {
  if (!container || !p15a) return;
  const rows = p15a.p15a4_frankenstein_and_scaling_laws?.frankenstein_paradox_resolution || [];
  if (!rows.length) return;

  container.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Resolving the Frankenstein Paradox &middot; Single-Block <em>J</em><sub>&Delta;</sub> vs. Multi-Block Integrated Flow &Delta;<sub>5&rarr;11</sub></div>
          <h4 class="concept-title">How can LeJEPA and MoCo-v3 stitch zero-shot at 98.8% accuracy when their single-block residual Jacobians <em>J</em><sub>&Delta;</sub> have ~0.05 cosine?</h4>
        </div>
      </div>
      <div class="ap-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:10px;">
        ${rows
          .map(
            (r, idx) => `
          <div style="padding:11px 14px;border:1.4px solid ${idx === 0 ? 'var(--emerald)' : 'var(--accent)'};border-radius:8px;background:var(--stage);">
            <strong style="font-size:12.2px;color:var(--ink);display:block;margin-bottom:6px;">${esc(r.pair)}</strong>
            <div style="font-family:var(--mono);font-size:11px;line-height:1.68;color:var(--ink-body);">
              Block-6 Raw 384-D <em>J</em><sub>&Delta;</sub> cosine: <strong>${r.block6_raw384_jdelta_cos.toFixed(3)}</strong> (Tail-368 churn: <strong>${r.block6_jdelta_tail368_churn_pct}%</strong>)<br/>
              Block-6 Core-16 Projected <em>P</em><sub>16</sub><em>J</em><sub>&Delta;</sub>: <strong>${r.block6_core16_projected_jdelta_cos.toFixed(3)}</strong><br/>
              Single-step net displacement (b5 &rarr; b6): <strong>${r.single_block_5to6_net_update_cos.toFixed(3)}</strong><br/>
              Multi-block integrated update &Delta;<sub>5&rarr;11</sub> (Core-16): <strong style="color:var(--emerald);">${r.multiblock_5to11_integrated_update_cos_core16.toFixed(3)}</strong> (&Delta;<sub>0&rarr;11</sub>: <strong>${r.multiblock_0to11_integrated_update_cos_core16.toFixed(3)}</strong>)
            </div>
          </div>`
          )
          .join('')}
      </div>
      <div class="concept-foot">
        <strong>Two facts resolve the paradox cleanly:</strong> First, <strong>74.4%</strong> of MoCo-v3's single-block differential update energy at Block 6 churns inside the 368-D orthogonal complement of Core-16 (which frozen Core-16 readouts ignore). Second, while LeJEPA and MoCo-v3 distribute nonlinear semantic refinement differently across individual layers (so instantaneous Block-6 derivatives differ, <em>J</em><sub>&Delta;</sub> &approx; 0.05), their <em>integrated multi-block trajectory displacement</em> &Delta;<sub>5&rarr;11</sub> = <em>z</em><sub>11</sub> &minus; <em>z</em><sub>5</sub> aligns at <strong>0.551 cosine</strong> (and <strong>0.639</strong> across Blocks 0&ndash;11) — carrying the stitched state vector onto the same 16-D endpoint manifold.
      </div>
    </div>
  `;
}

/* ========================================================================== */
/* 7. CH 8 INLINE: ELLIPTICAL FUNDAMENTAL PLANE CARD                          */
/* ========================================================================== */
export function mountCh8FundamentalPlaneCard(container, p15a) {
  if (!container || !p15a) return;
  const fp = p15a.p15a4_frankenstein_and_scaling_laws?.elliptical_fundamental_plane;
  if (!fp) return;

  container.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Classical Astrophysical Scaling Law &middot; Djorgovski &amp; Davis (1987) / Dressler et al. (1987)</div>
          <h4 class="concept-title">Recovering the Elliptical Fundamental Plane log <em>R<sub>e</sub></em> [kpc] from uncalibrated Core-16 image geometry + redshift (zero spectrum)</h4>
        </div>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:10px;" class="ap-grid">
        <div style="padding:10px 14px;border:1px solid var(--line-strong);border-radius:8px;background:var(--stage);">
          <div style="font-size:11.5px;color:var(--muted);margin-bottom:3px;">Classical Spectroscopic Fundamental Plane (log &sigma;<sub><em>v</em></sub>, &mu;<sub><em>e</em></sub>)</div>
          <div style="font-family:var(--mono);font-size:20px;font-weight:700;color:var(--ink);">R&sup2; = ${fp.spectroscopic_fundamental_plane_r2.toFixed(3)}</div>
          <div style="font-size:11px;color:var(--muted);margin-top:2px;">Requires 3&Prime; SDSS fibre velocity dispersion &sigma;<sub><em>v</em></sub> + calibrated surface brightness (<em>n</em> = ${fp.n_test_ellipticals} smooth ellipticals).</div>
        </div>
        <div style="padding:10px 14px;border:1.5px solid var(--emerald);border-radius:8px;background:var(--emerald-bg);">
          <div style="font-size:11.5px;color:var(--emerald);font-weight:600;margin-bottom:3px;">Uncalibrated LeJEPA Core-16 + Redshift <em>z</em> (Zero Fibre Spectrum)</div>
          <div style="font-family:var(--mono);font-size:20px;font-weight:700;color:var(--emerald);">R&sup2; = ${fp.uncalibrated_core16_plus_redshift_r2.toFixed(3)}</div>
          <div style="font-size:11px;color:var(--ink-body);margin-top:2px;">Exceeds the 2-parameter spectroscopic plane because Core-16 encodes Sérsic profile curvature <em>n<sub>b</sub></em>, colour <em>M</em><sub>&ast;</sub>/<em>L</em> gradients, and ellipticity simultaneously.</div>
        </div>
      </div>
    </div>
  `;
}

/* ========================================================================== */
/* 8. CH 10 STUDIO: 64x16 SPATIAL-SEMANTIC FUNNEL & EQUAL-EXPOSURE SEPARATION */
/* ========================================================================== */
export function mountSpatialFunnelAndCapacityExplorer(container, p15e) {
  if (!container || !p15e) return;
  const rows = p15e.equal_exposure_benchmark || [];
  const curve = p15e.funnel_data_scaling_curve || [];
  let activeStage = 2;

  const stages = [
    {
      name: '1. 256×256×3 FITS',
      detail: '196,608 raw g, r, i pixel values (±2.5 R_petro; 83.6% empty sky background).',
    },
    {
      name: '2. Wide 3×3 Local Stem',
      detail: 'Shallow D=64 convolutional stem extracts oriented sub-patch ridges, bar ends, dust lanes, and spiral pitch locally before token bottlenecks.',
    },
    {
      name: '3. Top-64 Starlight Selector',
      detail: 'Selects the 64 informative foreground patches by local starlight energy — discarding 192 noisy empty-sky patches before global self-attention.',
    },
    {
      name: '4. Hard 64×16 Bottleneck',
      detail: 'Compresses 64 foreground patches from 64 → 16 channels (1,024 total scalars; 96× smaller than ViT-S/16 residual state, zero skip bypass).',
    },
    {
      name: '5. Narrow 2D-RoPE → 16-D',
      detail: '4 narrow 16-channel 2D-RoPE relational attention blocks + flux-weighted pooling → 16-D shared morphological representation (~52K params, 415× smaller).',
    },
  ];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Separating architectural capacity from data exposure &amp; the 52K-parameter <code>64&times;16</code> Spatial-Semantic Funnel</h3>
          <p class="fig-sub">
            Controlling for training exposure via a matched-data wide ViT (<em>D</em> = 160, 1,600 stamps), resolving the <em>D</em> = 8 vs. Strict <em>D</em> = 16 hyperparameter anomaly, and testing wide local feature extraction followed by narrow 16-channel relational attention.
          </p>
        </div>
      </div>

      <div class="stage-panel">
        <div style="font-size:11.6px;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:var(--accent);margin-bottom:8px;">
          Interactive Architecture Schematic &middot; Click any stage of the 52K-parameter Spatial-Semantic Funnel
        </div>
        <div style="display:grid;grid-template-columns:repeat(5, 1fr);gap:8px;margin-bottom:10px;" class="ap-grid">
          ${stages
            .map(
              (st, idx) => `
            <button class="fn-st-btn" data-fsi="${idx}" style="padding:9px 10px;border-radius:8px;border:${idx === activeStage ? '1.8px solid var(--accent)' : '1px solid var(--line-strong)'};background:${idx === activeStage ? 'var(--accent-bg)' : 'var(--surface)'};cursor:pointer;text-align:left;font-family:var(--sans);">
              <div style="font-size:11.4px;font-weight:700;color:var(--ink);">${esc(st.name)}</div>
            </button>`
            )
            .join('')}
        </div>
        <div id="fnStageNote" style="padding:9px 12px;background:var(--surface);border:1px solid var(--line);border-radius:7px;font-size:12.2px;color:var(--ink-body);margin-bottom:16px;"></div>

        <div class="ap-grid" style="display:grid;grid-template-columns:1.22fr 0.78fr;gap:22px;align-items:start;">
          <div>
            <div style="font-size:12.3px;font-weight:600;color:var(--ink);margin-bottom:7px;">
              Controlled Equal-Exposure Capacity Benchmark (identical 1,600 stamps, schedule &amp; width-scaled LR)
            </div>
            <div style="display:grid;gap:6px;">
              ${rows
                .map((r) => {
                  const isFunnel = r.key === 'spatial_semantic_funnel_64x16';
                  const isWide = r.key === 'equal_exposure_wide_d160';
                  return `
                  <div style="padding:6px 9px;border:1px solid ${isFunnel ? 'var(--emerald)' : isWide ? 'var(--accent)' : 'var(--line)'};background:${isFunnel ? 'var(--emerald-bg)' : 'transparent'};border-radius:7px;font-size:11.3px;">
                    <div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:2px;">
                      <strong style="color:var(--ink);">${esc(r.label)}</strong>
                      <span class="num" style="white-space:nowrap;">${r.params_k.toFixed(1)}K (${r.param_reduction_x}&times;)</span>
                    </div>
                    <div style="font-family:var(--mono);font-size:10.6px;color:var(--ink-body);display:flex;justify-content:space-between;">
                      <span>Med: <strong>${r.median_30task_auc.toFixed(4)}</strong> (&Delta; vs Equal-Wide: ${r.gap_below_equal_exposure_wide >= 0 ? '+' : ''}${r.gap_below_equal_exposure_wide.toFixed(4)})</span>
                      <span>Shift32: <strong>${r.shifted_32px_featured_auc.toFixed(3)}</strong> &middot; Cons: ${r.consensus16_cos.toFixed(3)}</span>
                    </div>
                  </div>`;
                })
                .join('')}
            </div>
          </div>

          <div style="border-left:1px solid var(--line);padding-left:18px;">
            <div style="font-size:12.3px;font-weight:600;color:var(--ink);margin-bottom:7px;">
              Spatial-Semantic Funnel Data-Exposure Scaling
            </div>
            <div style="display:grid;gap:7px;margin-bottom:12px;">
              ${curve
                .map(
                  (c) => `
                <div style="padding:7px 9px;border:1px solid var(--line);border-radius:7px;font-family:var(--mono);font-size:10.8px;">
                  <div style="font-weight:700;color:var(--ink);">N = ${c.n_unlabelled_galaxies.toLocaleString()} unlabelled galaxies</div>
                  <div style="color:var(--muted);">Med AUC: <strong style="color:var(--emerald);">${c.median_30task_auc.toFixed(4)}</strong> &middot; Shift32: ${c.shifted_32px_featured_auc.toFixed(3)}</div>
                </div>`
                )
                .join('')}
            </div>
            <div style="padding:9px 11px;background:var(--surface);border:1px solid var(--line);border-radius:7px;font-size:11.3px;line-height:1.52;color:var(--muted);">
              <strong style="color:var(--ink);">Full-809k MPS Queue Ready:</strong><br/>
              Streaming 809,620-galaxy MPS training mode (<code>--full-809k-mps</code>) is implemented and staged to launch once the 12-epoch <code>ViT-S/16</code> scaling run finishes on MPS.
            </div>
          </div>
        </div>
      </div>
    </div>
  `;

  const noteEl = container.querySelector('#fnStageNote');
  function renderNote() {
    noteEl.innerHTML = `<strong>${esc(stages[activeStage].name)}:</strong> ${esc(stages[activeStage].detail)}`;
    container.querySelectorAll('.fn-st-btn').forEach((b, idx) => {
      b.style.border = idx === activeStage ? '1.8px solid var(--accent)' : '1px solid var(--line-strong)';
      b.style.background = idx === activeStage ? 'var(--accent-bg)' : 'var(--surface)';
    });
  }
  container.querySelectorAll('.fn-st-btn').forEach((b) =>
    b.addEventListener('click', () => {
      activeStage = Number(b.dataset.fsi);
      renderNote();
    })
  );
  renderNote();
}

/* ========================================================================== */
/* 9. CH 12 STUDIO: GRAND SYNTHESIS MATRIX, HYPOTHESIS LEDGER & RUBIN OUTLOOK */
/* ========================================================================== */
export function mountGrandSynthesisMatrix(container, p17, p16b, extB) {
  if (!container) return;
  let tab = 'convergence';
  let famFilter = 'all';

  const rows18 = p17?.cohort_18_models || [];
  const ps18 = p17?.plato_18x18_summary || {};
  const whitFit = extB?.b1_continuous_whitening?.zero_parameter_theory_fit || {};

  const HYPOTHESIS_LEDGER = [
    {
      domain: 'Prologue · 2024 Puzzles',
      claim: 'Binarised volunteer votes — not transformer induction bias — cause zero-collapse on uncertain branches.',
      verdict: 'Supported',
      cls: 'v-sup',
      evidence:
        'Fixing the 2024 Keras `=` PosEmbed (`network.py:202`) and missing CvT skip bugs lifts CCT & CvT to 0.932–0.943 featured AUC, yet 0.5-binarised BCE still induces all-zero collapse on Q4/Q6/Q8/Q9 until label-free CCT-JEPA & CvT-JEPA remove human votes.',
      jump: '#ch-0',
    },
    {
      domain: 'Part I · Representation vs. Baselines',
      claim: 'Fixed multi-scale mathematical operators (e.g. 2-D Morlet wavelet scattering) already match self-supervised ViTs.',
      verdict: 'Refuted',
      cls: 'v-ref',
      evidence:
        'Across 10 non-neural feature families, 2-layer Morlet wavelet scattering peaks at 0.748 median AUC (0.666 bars) because complex modulus pooling discards cross-bulge collinear phase; LeJEPA Core-16 reaches 0.795 (0.771 bars, 0.877 on full split).',
      jump: '#ch-2',
    },
    {
      domain: 'Part II · Naive Microscopic vs. Global Universality (H₁ → RG Base)',
      claim: 'Universality applies to the global macroscopic base B_global (RG fixed point), whereas sub-kpc local fibres F_local(ℓ) expand with resolution and dynamics require (j_*, f_gas).',
      verdict: 'Supported as RG Base · Refuted Microscopically',
      cls: 'v-par',
      evidence:
        'Global Base-16 persists across RG coarse-graining (0.75 → 6 kpc), 2.5-m SDSS → 8.2-m Subaru HSC (0.58″), WISE 3.4 μm IR, and IllustrisTNG z = 0 → 2 Cosmic Noon, while sub-kpc clump fibres decay under RG flow (β > 1) and SubLink evolutionary closure requires hidden (j_*, f_gas, halo torque).',
      jump: '#ch-5',
    },
    {
      domain: 'Part II · Global & Survey Effective-Quotient Law (H₃ + H₅)',
      claim: 'Learned geometry approximates M_learned ≈ Π_{SNR>1}(B_global ⊕ F_local(ℓ)) / G_objective across telescopes, wavelengths, and symmetry groups.',
      verdict: 'Strongly Supported',
      cls: 'v-sup',
      evidence:
        'Confirmed across 18 architectures (306 pairs), 20 Fisher regimes, the 6-group symmetry ladder, 8.2-m Subaru HSC additive fibre decomposition, paired SDSS–DECaLS Bayesian posteriors (0.571× uncertainty ratio), and physical-scale RG-JEPA cross-resolution pretraining.',
      jump: '#ch-5',
    },
    {
      domain: 'Part II · Universal Spectral-Semantic Cleanliness',
      claim: 'Single-neuron and TopK-SAE monosemanticity is governed by spectral concentration + variance-semantic alignment (zero free parameters).',
      verdict: 'Strongly Supported',
      cls: 'v-sup',
      evidence:
        'Closed-form equation predicts cleanliness across all 18 galaxy encoders (234 partially whitened states), CIFAR-100 vision models, and GPT-2 (124M) Layer-9 residual & MLP units; proven sharp by the identical-Σ_z tail-planted counterexample (89.1% vs. 0.0%) and Σ-metric whitened TopK SAE collapse (0.0%).',
      jump: '#ch-6',
    },
    {
      domain: 'Part III · Cross-Objective Operator Equivalence',
      claim: 'Independently trained objectives (e.g. LeJEPA vs. MoCo-v3) implement identical single-block computational operators.',
      verdict: 'Refuted Locally · Supported Globally',
      cls: 'v-par',
      evidence:
        'Same-objective seeds achieve 1-to-1 72-head isomorphism (0.956) and J_Δ cos = 0.74–0.86, whereas cross-objective single-block J_Δ drops near 0.02 (74.4% tail gauge churn) yet composes over multi-block trajectories (Δ_{5→11} Core-16 cos = 0.551) to allow 98.8% zero-shot Frankenstein stitching.',
      jump: '#ch-8',
    },
    {
      domain: 'Part III · Minimal Foreground Computation',
      claim: 'Computing the 16-D morphological state requires wide 22M-parameter backbones rather than compact foreground relational capacity.',
      verdict: 'Refuted',
      cls: 'v-ref',
      evidence:
        'Under matched data exposure, 70.9K-parameter ViT-Narrow (D=32) matches a 1.58M-parameter wide ViT (0.700 vs. 0.693 AUC), Block-3 pruning to 64×16 tokens retains 0.791 AUC (96× smaller state), and 32K–61K foreground students/funnels compress parameter count by 356×–672×.',
      jump: '#ch-11',
    },
  ];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Synthesis ledger: three tiers of convergence, falsified hypotheses &amp; 18-architecture cross-check</h3>
          <p class="fig-sub">
            Compare what converges &mdash; and precisely where equivalence breaks &mdash; across physical galaxy structure, representation geometry, and internal block computation, or audit every hypothesis verdict and all 18 architectures side by side.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-syn="convergence">Three levels of convergence</button>
          <button class="seg-btn" data-syn="ledger">Hypothesis &amp; falsification ledger</button>
          <button class="seg-btn" data-syn="atlas18">18-architecture synthesis table</button>
        </div>
      </div>

      <div id="synPane_convergence" class="stage-panel"></div>
      <div id="synPane_ledger" class="stage-panel" style="display:none;"></div>
      <div id="synPane_atlas18" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="synTakeaway"></div>
    </div>
  `;

  const panes = {
    convergence: container.querySelector('#synPane_convergence'),
    ledger: container.querySelector('#synPane_ledger'),
    atlas18: container.querySelector('#synPane_atlas18'),
  };
  const takeaway = container.querySelector('#synTakeaway');

  function updateTakeaway() {
    if (tab === 'convergence') {
      takeaway.innerHTML = `<strong>The hierarchy of convergence:</strong> Independently trained networks agree most strongly on the <em>macroscopic physical state space</em> (0.946 principal-angle cosine to non-neural galaxy physics), diverge predictably by <em>symmetry group and SNR</em> outside the shared quotient, and differ completely in <em>single-block differential micro-steps</em> (<em>J</em><sub>&Delta;</sub> &approx; 0.02 across objectives) while integrating onto the same multi-block morphological endpoint (&Delta;<sub>5&rarr;11</sub> cos = 0.551).`;
    } else if (tab === 'ledger') {
      takeaway.innerHTML = `Every headline claim in this monograph was paired with an explicit attempt to break it: separating <strong>Global Macroscopic &amp; Survey Universality</strong> (&#x1D49D;<sub>global</sub> &oplus; &#x1D4A1;<sub>local</sub>(&ell;)) from sub-kiloparsec clump fluctuations and dynamical phase-space closure, disproving pure covariance cleanliness without semantic alignment, catching single-block cross-objective operator divergence, and curing centered coordinate shortcuts.`;
    } else {
      takeaway.innerHTML = `Across all <strong>${rows18.length || 18} architectures</strong> (${p17?.n_ordered_plato_pairs || 306} ordered Plato&rsquo;s Key pairs, mean Rank-16 featured transfer <strong>${ps18.mean_offdiag_rank16_featured_auc ?? '0.833'}</strong> vs. Rank-64 <strong>${ps18.mean_offdiag_rank64_featured_auc ?? '0.811'}</strong>; ${whitFit.n_states_evaluated ?? 234}-state zero-parameter cleanliness fit <strong><em>r</em> = ${whitFit.pearson_r ?? '0.95+'}</strong>), rescued label-free hybrids (<code>CCT-JEPA</code>, <code>CvT-JEPA</code>), SSL ViTs, supervised CNNs, and terrestrial foundation models lock into one shared physical dictionary.`;
    }
  }

  function renderConvergence() {
    panes.convergence.innerHTML = `
      <svg viewBox="0 0 920 218" style="width:100%;height:auto;display:block;margin-bottom:12px;">
        <!-- Tier 1: Physical -->
        <rect x="12" y="14" width="286" height="190" rx="9" fill="var(--surface)" stroke="var(--accent)" stroke-width="1.6"/>
        <text x="26" y="36" font-size="10.2" font-weight="700" fill="var(--accent)" letter-spacing="0.06em">LEVEL I · PHYSICAL STATE SPACE</text>
        <text x="26" y="56" font-size="13" font-weight="700" fill="var(--ink)">What the Universe Supplies</text>
        <text x="26" y="76" font-size="10.2" font-family="JetBrains Mono, monospace" fill="var(--accent)">M_macro(ℓ) : d_int ≈ 4.7–7.5 → ~14–18D</text>
        <text x="26" y="98" font-size="10.3" fill="var(--ink-body)">&bull; Converges: Jeans/virial equilibrium +</text>
        <text x="26" y="114" font-size="10.3" fill="var(--ink-body)">  Kalnajs m=0..4 collective disc modes</text>
        <text x="26" y="130" font-size="10.3" fill="var(--ink-body)">  at ℓ ≈ 1–3 kpc (0.946 non-neural cos).</text>
        <text x="26" y="152" font-size="10.3" font-weight="600" fill="var(--warm)">&bull; Breaks: Not scale-free (d*(ℓ) climbs at</text>
        <text x="26" y="168" font-size="10.3" fill="var(--ink-body)">  sub-kpc scales) &amp; not dynamically closed</text>
        <text x="26" y="184" font-size="10.3" fill="var(--ink-body)">  without hidden (j_*, f_gas, halo torque).</text>

        <text x="311" y="112" font-size="17" font-weight="700" text-anchor="middle" fill="var(--muted)">&rarr;</text>

        <!-- Tier 2: Geometric -->
        <rect x="324" y="14" width="286" height="190" rx="9" fill="var(--surface)" stroke="#186a46" stroke-width="1.6"/>
        <text x="338" y="36" font-size="10.2" font-weight="700" fill="#186a46" letter-spacing="0.06em">LEVEL II · QUOTIENT GEOMETRY</text>
        <text x="338" y="56" font-size="13" font-weight="700" fill="var(--ink)">What Encoders Represent</text>
        <text x="338" y="76" font-size="10.2" font-family="JetBrains Mono, monospace" fill="#186a46">Π_{SNR&gt;1}(M_macro) / G_objective</text>
        <text x="338" y="98" font-size="10.3" fill="var(--ink-body)">&bull; Converges: All 18 models align in Core-16</text>
        <text x="338" y="114" font-size="10.3" fill="var(--ink-body)">  with zero labels; single units obey the</text>
        <text x="338" y="130" font-size="10.3" fill="var(--ink-body)">  0-param spectral-semantic cleanliness law.</text>
        <text x="338" y="152" font-size="10.3" font-weight="600" fill="var(--warm)">&bull; Breaks: Symmetries quotient spin modes</text>
        <text x="338" y="168" font-size="10.3" fill="var(--ink-body)">  differently (16-D MoCo vs 27-D Sym-LeJEPA)</text>
        <text x="338" y="184" font-size="10.3" fill="var(--ink-body)">  &amp; whitening (α=1) erases unit cleanliness.</text>

        <text x="623" y="112" font-size="17" font-weight="700" text-anchor="middle" fill="var(--muted)">&rarr;</text>

        <!-- Tier 3: Computational -->
        <rect x="636" y="14" width="272" height="190" rx="9" fill="var(--surface)" stroke="var(--warm)" stroke-width="1.6"/>
        <text x="650" y="36" font-size="10.2" font-weight="700" fill="var(--warm)" letter-spacing="0.06em">LEVEL III · CIRCUIT OPERATORS</text>
        <text x="650" y="56" font-size="13" font-weight="700" fill="var(--ink)">How Layers Compute It</text>
        <text x="650" y="76" font-size="10.2" font-family="JetBrains Mono, monospace" fill="var(--warm)">J_Δ ≈ 0.02 (1-blk) → Δ_{5→11} = 0.551</text>
        <text x="650" y="98" font-size="10.3" fill="var(--ink-body)">&bull; Converges: Same-objective seeds build</text>
        <text x="650" y="114" font-size="10.3" fill="var(--ink-body)">  1-to-1 72-head circuits; multi-block flows</text>
        <text x="650" y="130" font-size="10.3" fill="var(--ink-body)">  stitch zero-shot &amp; distil into 32K–71K.</text>
        <text x="650" y="152" font-size="10.3" font-weight="600" fill="var(--warm)">&bull; Breaks: Cross-objective single-block J_Δ</text>
        <text x="650" y="168" font-size="10.3" fill="var(--ink-body)">  diverges (74% tail churn + depth warp) &amp;</text>
        <text x="650" y="184" font-size="10.3" fill="var(--ink-body)">  stamp-grid tags induce WCS centre lock.</text>
      </svg>
    `;
  }

  function renderLedger() {
    panes.ledger.innerHTML = `
      <div style="display:grid;gap:8px;">
        ${HYPOTHESIS_LEDGER.map(
          (h) => `
          <div style="padding:10px 12px;border:1px solid var(--line);border-radius:8px;background:var(--surface);">
            <div style="display:flex;justify-content:space-between;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:4px;">
              <div>
                <span style="font-family:var(--mono);font-size:10.3px;font-weight:700;color:var(--accent);text-transform:uppercase;">${esc(h.domain)}</span>
                <strong style="font-size:12.5px;color:var(--ink);display:block;margin-top:1px;">${esc(h.claim)}</strong>
              </div>
              <div style="display:flex;align-items:center;gap:8px;">
                <span class="verdict ${h.cls}">${esc(h.verdict)}</span>
                <a href="${h.jump}" style="font-size:11px;font-family:var(--mono);color:var(--accent);text-decoration:none;">Section &rarr;</a>
              </div>
            </div>
            <div style="font-size:11.6px;line-height:1.52;color:var(--muted);">${esc(h.evidence)}</div>
          </div>`
        ).join('')}
      </div>
    `;
  }

  function renderAtlas18() {
    const fams = ['all', ...Array.from(new Set(rows18.map((r) => r.family)))];
    const filtered = famFilter === 'all' ? rows18 : rows18.filter((r) => r.family === famFilter);

    panes.atlas18.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <div style="display:flex;gap:5px;flex-wrap:wrap;">
          ${fams
            .map(
              (f) =>
                `<button class="chip syn-fchip ${f === famFilter ? 'active' : ''}" data-sf="${esc(f)}" style="font-size:11px;padding:3px 9px;">${f === 'all' ? `All (${rows18.length})` : esc(f)}</button>`
            )
            .join('')}
        </div>
        <span style="font-size:11px;font-family:var(--mono);color:var(--muted);">
          Locked 5,000 discovery / 5,000 confirmation split &middot; 0 sky overlap &lt;3&Prime;
        </span>
      </div>
      <div style="display:grid;gap:4.5px;max-height:410px;overflow-y:auto;">
        <div style="display:grid;grid-template-columns:185px 128px 115px 1fr 150px;gap:10px;padding:5px 8px;font-size:10.2px;font-weight:700;text-transform:uppercase;color:var(--muted);border-bottom:1px solid var(--line-strong);" class="ap-grid">
          <span>Architecture</span>
          <span>Family &middot; Width</span>
          <span>30-Task / Feat</span>
          <span>Cleanliness (Nat / Haar / Whit / 0-Param Law)</span>
          <span style="text-align:right;">Top-16 Var &middot; Cons18</span>
        </div>
        ${filtered
          .map(
            (r) => `
          <div style="display:grid;grid-template-columns:185px 128px 115px 1fr 150px;gap:10px;padding:5.5px 8px;border-bottom:1px solid var(--line);font-size:11.1px;align-items:center;" class="ap-grid">
            <strong style="color:${r.key.includes('v2_lejepa') ? '#186a46' : r.key.startsWith('diss_') ? 'var(--accent)' : 'var(--ink)'};">${esc(r.label)}</strong>
            <span style="font-size:10.4px;color:var(--muted);">${esc(r.family)} &middot; ${r.dim}D</span>
            <span class="num"><strong>${r.median_30task_auc.toFixed(3)}</strong> / ${r.featured_auc.toFixed(2)}</span>
            <span class="num" style="font-size:10.4px;">
              Nat <strong>${r.native_clean70_pct.toFixed(1)}%</strong> &middot;
              Haar <strong style="color:var(--emerald);">${r.haar_clean70_pct.toFixed(1)}%</strong> &middot;
              Whit <span style="color:var(--warm);">${r.whitened_clean70_pct.toFixed(1)}%</span> &middot;
              Law <strong>${r.theory_clean70_pct.toFixed(1)}%</strong>
            </span>
            <span class="num" style="text-align:right;font-size:10.5px;">
              ${r.top16_variance_pct}% &middot; <strong>${r.consensus_18model_cos?.toFixed(3) ?? '—'}</strong>
            </span>
          </div>`
          )
          .join('')}
      </div>
    `;

    panes.atlas18.querySelectorAll('.syn-fchip').forEach((b) =>
      b.addEventListener('click', () => {
        famFilter = b.dataset.sf;
        renderAtlas18();
      })
    );
  }

  function setTab(t) {
    tab = panes[t] ? t : 'convergence';
    container.querySelectorAll('[data-syn]').forEach((b) => b.classList.toggle('active', b.dataset.syn === tab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === tab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-syn]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.syn)));
  renderConvergence();
  renderLedger();
  renderAtlas18();
  updateTakeaway();
}

/* ========================================================================== */
/* 10. CH 5B STUDIO: GLOBAL MACROSCOPIC & SURVEY UNIVERSALITY (PHASE 18)      */
/* ========================================================================== */
export function mountGlobalAndSurveyUniversalityStudio(container, p18) {
  if (!container || !p18) return;
  let tab = 'rg_fibre';
  let selSpecIdx = 0;

  const rg = p18.p18_1_rg_fibre_bundle || {};
  const surv = p18.p18_2_survey_resolution_ladder || {};
  const em = p18.p18_3_electromagnetic_universality || {};
  const epoch = p18.p18_4_cosmic_epoch_universality || {};
  const rgJepa = p18.p18_5_rg_jepa || {};

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Global Macroscopic &amp; Survey Universality: RG fibre-bundle flow, 8.2-m Subaru HSC &amp; HST, UV&ndash;IR windows, Cosmic Noon &amp; <code>RG-JEPA</code></h3>
          <p class="fig-sub">
            Testing whether higher spatial resolution, different electromagnetic windows, and earlier cosmic epochs scramble the global galaxy state space &mdash; or factor cleanly into one universal global base manifold &#x1D49D;<sub>global</sub> bundled with a scale- and wavelength-specific local fibre &#x1D4A1;<sub>local</sub>(&ell;).
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-p18t="rg_fibre">1. RG Flow (&#x1D49D;<sub>global</sub> &oplus; &#x1D4A1;<sub>local</sub>)</button>
          <button class="seg-btn" data-p18t="hsc_hst">2. 2.5m &rarr; 8.2m Subaru HSC &amp; HST</button>
          <button class="seg-btn" data-p18t="uv_ir_epoch">3. UV&ndash;IR &amp; Cosmic Noon (z=0&rarr;2)</button>
          <button class="seg-btn" data-p18t="rg_jepa">4. Physical-Scale RG-JEPA</button>
        </div>
      </div>

      <div id="p18Pane_rg_fibre" class="stage-panel"></div>
      <div id="p18Pane_hsc_hst" class="stage-panel" style="display:none;"></div>
      <div id="p18Pane_uv_ir_epoch" class="stage-panel" style="display:none;"></div>
      <div id="p18Pane_rg_jepa" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="p18Takeaway"></div>
    </div>
  `;

  const panes = {
    rg_fibre: container.querySelector('#p18Pane_rg_fibre'),
    hsc_hst: container.querySelector('#p18Pane_hsc_hst'),
    uv_ir_epoch: container.querySelector('#p18Pane_uv_ir_epoch'),
    rg_jepa: container.querySelector('#p18Pane_rg_jepa'),
  };
  const takeaway = container.querySelector('#p18Takeaway');

  function updateTakeaway() {
    if (tab === 'rg_fibre') {
      const r22 = (rg.rg_flow_by_scale || [])[3] || {};
      takeaway.innerHTML = `<strong>Renormalisation-Group (RG) Macroeconomics:</strong> Across ${rg.n_resolved_galaxies || 180} nearby well-resolved FITS galaxies (native PSF ${rg.median_native_psf_kpc || 0.77} kpc), coarse-graining to <strong>&ell; = 2.2 kpc</strong> preserves Global Base-16 state at <strong>${r22.per_galaxy_base16_state_cos ?? '0.89'} cosine</strong> (Hubble disc AUC <strong>${r22.base16_hubble_featured_auc ?? '0.93'}</strong>), whereas sub-kiloparsec star-forming clumps and local texture fibres (<code>PCs 17&ndash;64</code>) wash out as RG-irrelevant micro-fluctuations.`;
    } else if (tab === 'hsc_hst') {
      const af = surv.additive_fibre_test || {};
      takeaway.innerHTML = `<strong>Additive Fibre Expansion Confirmed on 8.2-m Subaru HSC (0.58&Prime; seeing):</strong> Aligning 8.2-m HSC onto 2.5-m SDSS via zero-label <strong>Rank-16 Plato&rsquo;s Key reaches ${af.subaru_hsc_zero_label_rank16_auc ?? '0.880'} AUC</strong> &mdash; a <strong>+0.199 jump</strong> over untruncated Rank-64 (${af.subaru_hsc_zero_label_rank64_auc ?? '0.681'}), because HSC resolves a sub-kiloparsec local fibre absent in SDSS. Global axis ratio <em>b/a</em> lives purely in &#x1D49D;<sub>global</sub> (R&sup2; = ${af.global_axis_ratio_r2_from_base16 ?? 0.759} vs. <strong>0.000</strong> in the orthogonal HSC fibre), whereas the orthogonal HSC fibre nearly doubles sub-kpc clump-excess recovery (R&sup2; ${af.subkpc_clump_excess_r2_base16_only ?? 0.196} &rarr; <strong>${af.subkpc_clump_excess_r2_with_hsc_fibre ?? 0.342}</strong>).`;
    } else if (tab === 'uv_ir_epoch') {
      const ep2 = (epoch.illustristng_epochs || []).slice(-1)[0] || {};
      takeaway.innerHTML = `<strong>Wavelength &amp; Cosmic-Time Universality:</strong> Space Far-UV/Near-UV (GALEX) aligns zero-shot onto optical SDSS Core-16 at <strong>${em.galex_uv_to_sdss_zero_label_plato12_auc ?? '0.851'} AUC</strong> (predicting 0.58&Prime; HSC star-forming clumpiness at R&sup2; = 0.550), while 6.1&Prime;-beam WISE 3.4&nbsp;&mu;m IR transfers global concentration/disc state at ${em.wise_3p4um_to_sdss_zero_label_plato16_auc ?? '0.647'} AUC. Across <strong>3,465 IllustrisTNG galaxies from z = 0 to Cosmic Noon (z = 2.0, 10.5 Gyr ago)</strong>, <strong>${ep2.variance_captured_by_z0_basis_pct ?? '98.9'}%</strong> of Cosmic Noon variance stays inside the z = 0 macroscopic basis (<strong>${ep2.subspace_cos_to_z0_base ?? '0.823'}</strong> subspace cosine; 0.948 at z = 1.0) as gas-rich discs (f_gas = ${ep2.median_gas_fraction_fgas ?? '0.705'}) settle onto modern Hubble strata.`;
    } else {
      const a0 = (rgJepa.arms || [])[0] || {};
      const a1 = (rgJepa.arms || [])[1] || {};
      takeaway.innerHTML = `<strong>Turning RG Universality into a Training Objective (<code>RG-JEPA</code>):</strong> Pairing sharp views against physically coarse-grained (&#8475;<sub>&ell;</sub>) views cuts cross-resolution embedding drift more than 2.2&times; (per-galaxy cross-resolution cosine climbing from <strong>${a0.cross_resolution_galaxy_cos ?? '0.952'} to ${a1.cross_resolution_galaxy_cos ?? '0.978'}</strong>), expands active Shannon rank (${a0.shannon_erank ?? 2.16} &rarr; <strong>${a1.shannon_erank ?? 3.11}</strong>), and maintains ${a1.teacher_core16_canonical_r ?? '0.759'} canonical correlation with 809k ViT-S/16 Core-16.`;
    }
  }

  function renderRgFibre() {
    const rows = rg.rg_flow_by_scale || [];
    const ops = rg.rg_operator_exponents || [];
    const strips = rg.specimen_rg_strips || [];

    const W = 490,
      H = 226,
      pL = 48,
      pR = 20,
      pT = 20,
      pB = 38;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (ell) => pL + ((Math.log(ell) - Math.log(0.75)) / (Math.log(10.0) - Math.log(0.75))) * pW;
    const yOf = (v) => pT + (1 - Math.max(0, Math.min(1.05, v)) / 1.05) * pH;
    let s = '';
    [0.0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 7}" y="${yOf(v) + 3.5}" font-size="9.3" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    });
    if (rows.length) {
      const mkPath = (fn) => rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.ell_kpc).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(' ');
      s += `<path d="${mkPath((r) => r.per_galaxy_base16_state_cos)}" fill="none" stroke="var(--accent)" stroke-width="2.6"/>`;
      s += `<path d="${mkPath((r) => r.global_base16_subspace_cos)}" fill="none" stroke="#186a46" stroke-width="2.1" stroke-dasharray="5,3"/>`;
      s += `<path d="${mkPath((r) => Math.min(r.local_fibre48_variance_retention, Math.pow(Math.max(0, r.per_galaxy_fibre48_state_cos), 2)))}" fill="none" stroke="var(--warm)" stroke-width="2.4"/>`;
      rows.forEach((r) => {
        s += `<circle cx="${xOf(r.ell_kpc)}" cy="${yOf(r.per_galaxy_base16_state_cos)}" r="3.3" fill="var(--accent)"><title>ℓ=${r.ell_kpc} kpc: Global Base-16 state cos = ${r.per_galaxy_base16_state_cos}</title></circle>`;
      });
    }
    [0.75, 1.1, 1.6, 2.2, 3.5, 6.0, 10.0].forEach((ell) => {
      s += `<text x="${xOf(ell)}" y="${H - pB + 15}" font-size="9.2" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${ell}</text>`;
    });
    s += `<text x="${pL + pW / 2}" y="${H - 4}" font-size="9.9" text-anchor="middle" fill="var(--muted)">Physical coarse-graining scale &ell; (kiloparsecs, log scale)</text>`;

    panes.rg_fibre.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1.05fr 0.95fr;gap:20px;align-items:start;">
        <div>
          <div style="display:flex;gap:14px;flex-wrap:wrap;font-size:10.9px;color:var(--muted);margin-bottom:4px;">
            <span><strong style="color:var(--accent);">&mdash;</strong> &#x1D49D;<sub>global</sub> per-galaxy state cos</span>
            <span><strong style="color:#186a46;">--</strong> &#x1D49D;<sub>global</sub> subspace cos</span>
            <span><strong style="color:var(--warm);">&mdash;</strong> &#x1D4A1;<sub>local</sub> sub-kpc fibre power</span>
          </div>
          <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${s}</svg>
          ${
            strips.length
              ? `
            <div style="margin-top:8px;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--surface);">
              <div style="font-size:10.8px;font-weight:600;color:var(--ink);margin-bottom:6px;">
                Real Nearby Resolved SDSS Galaxy Under Physical-kpc RG Flow (z = ${strips[0].z}, PSF = ${strips[0].native_psf_kpc} kpc)
              </div>
              <div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;">
                ${Object.entries(strips[0].frames)
                  .map(
                    ([k, b64]) => `
                  <div style="text-align:center;">
                    <img src="data:image/webp;base64,${b64}" alt="${esc(k)}" style="width:72px;height:72px;border-radius:6px;border:1px solid var(--line-strong);display:block;"/>
                    <span class="num" style="font-size:10px;color:var(--muted);">&ell; = ${esc(k)}</span>
                  </div>`
                  )
                  .join('')}
                <div style="flex:1;min-width:140px;font-size:10.8px;color:var(--muted);line-height:1.45;">
                  Sub-kpc star-forming knots wash out by 2&ndash;6 kpc, while global disc tilt, bulge ratio, bar quadrupole, and colour persist in &#x1D49D;<sub>global</sub>.
                </div>
              </div>
            </div>`
              : ''
          }
        </div>

        <div style="border-left:1px solid var(--line);padding-left:16px;">
          <div style="font-size:12.1px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            RG Operator Classification: Relevant Global Order Parameters vs. Irrelevant Micro-Modes
          </div>
          <div style="display:grid;gap:6px;">
            ${ops
              .map((o) => {
                const isRel = o.rg_classification.includes('Relevant');
                return `
                <div style="padding:6.5px 9px;border:1px solid ${isRel ? 'var(--line-strong)' : 'var(--warm)'};border-radius:7px;font-size:11.1px;">
                  <div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:2px;">
                    <strong style="color:var(--ink);">${esc(o.observable)}</strong>
                    <span class="verdict ${isRel ? 'v-sup' : 'v-par'}" style="font-size:9.6px;padding:1px 6px;">&beta; = ${o.rg_decay_exponent_beta}</span>
                  </div>
                  <div style="font-family:var(--mono);font-size:10.3px;color:var(--muted);display:flex;justify-content:space-between;">
                    <span>${isRel ? 'RG-Relevant Global' : 'RG-Irrelevant Local'}</span>
                    <span>0.75kpc: <strong>${o.r2_at_0p75kpc}</strong> &rarr; 2.2kpc: <strong>${o.r2_at_2p20kpc}</strong> &rarr; 6kpc: <strong>${o.r2_at_6p00kpc}</strong></span>
                  </div>
                </div>`;
              })
              .join('')}
          </div>
        </div>
      </div>
    `;
  }

  function renderHscHst() {
    const sv = surv.surveys || [];
    const af = surv.additive_fibre_test || {};
    const hst = surv.hst_0p05arcsec_cosmos_specimen;

    panes.hsc_hst.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1.1fr 0.9fr;gap:20px;align-items:start;">
        <div>
          <div style="font-size:12.2px;font-weight:600;color:var(--ink);margin-bottom:7px;">
            Matched Equatorial Galaxies (<em>N</em> = ${surv.n_matched_triplets || 0}) Across 2.5-m SDSS, 4.0-m Blanco &amp; 8.2-m Subaru HSC-DR3
          </div>
          <div style="display:grid;gap:7px;margin-bottom:12px;">
            ${sv
              .map(
                (r, idx) => `
              <div style="padding:8px 11px;border:1.3px solid ${idx === 2 ? '#186a46' : 'var(--line)'};background:${idx === 2 ? 'var(--emerald-bg)' : 'var(--surface)'};border-radius:8px;font-size:11.3px;">
                <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                  <strong>${esc(r.label)}</strong>
                  <span class="num" style="font-weight:700;color:var(--accent);">0-Label &rarr; SDSS Core-16 AUC: ${r.zero_label_sdss_core16_hubble_auc}</span>
                </div>
                <div style="font-family:var(--mono);font-size:10.4px;color:var(--ink-body);display:flex;justify-content:space-between;">
                  <span>Brightness-field erank: <strong>${r.field_erank}</strong> (PCA95: ${r.field_pca95}D)</span>
                  <span>Neural erank: <strong>${r.neural_erank}</strong> (PCA95: ${r.neural_pca95}D)</span>
                </div>
              </div>`
              )
              .join('')}
          </div>

          <div style="padding:9px 12px;border:1px solid var(--line-strong);border-radius:8px;background:var(--stage);font-size:11.2px;line-height:1.58;">
            <strong style="color:var(--ink);display:block;margin-bottom:4px;">Direct Test of Additive Fibre Decomposition (&#x1D49D;<sub>global</sub> &oplus; &#x1D4A1;<sub>HSC&perp;</sub>):</strong>
            <div style="font-family:var(--mono);font-size:10.6px;color:var(--ink-body);">
              &bull; Top-4 canonical correlation (2.5-m SDSS &harr; 8.2-m Subaru HSC): <strong>r = ${af.sdss_to_subaru_hsc_top4_canonical_r}</strong><br/>
              &bull; Zero-label HSC &rarr; SDSS transfer: Rank-16 <strong style="color:#186a46;">${af.subaru_hsc_zero_label_rank16_auc} AUC</strong> vs. untruncated Rank-64 <strong style="color:var(--warm);">${af.subaru_hsc_zero_label_rank64_auc}</strong><br/>
              &bull; Global disc axis ratio <em>b/a</em> R&sup2;: Base-16 <strong>${af.global_axis_ratio_r2_from_base16}</strong> vs. orthogonal HSC fibre <strong>${af.global_axis_ratio_r2_from_orthogonal_hsc_fibre}</strong><br/>
              &bull; Sub-kpc HSC clump excess R&sup2;: Base-16 only <strong>${af.subkpc_clump_excess_r2_base16_only}</strong> &rarr; + HSC fibre <strong style="color:#186a46;">${af.subkpc_clump_excess_r2_with_hsc_fibre}</strong><br/>
              &bull; Faint outer tidal shell R&sup2;: Base-16 only <strong>${af.outer_tidal_shell_r2_base16_only}</strong> &rarr; + HSC fibre <strong style="color:#186a46;">${af.outer_tidal_shell_r2_with_hsc_fibre}</strong>
            </div>
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:16px;">
          ${
            hst
              ? `
            <div style="font-size:12px;font-weight:600;color:var(--ink);margin-bottom:6px;">
              28&times; Resolution Jump: Real COSMOS Specimen Across 2.5-m SDSS (1.4&Prime;) &rarr; 8.2-m Subaru HSC (0.58&Prime;) &rarr; 2.4-m Hubble Space Telescope (0.05&Prime;)
            </div>
            <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:10px;text-align:center;">
              <div>
                <img src="data:image/webp;base64,${hst.sdss_2p5m_webp}" alt="SDSS 2.5m" style="width:100%;max-width:102px;aspect-ratio:1;border-radius:7px;border:1px solid var(--line-strong);"/>
                <div style="font-size:10.3px;font-weight:600;margin-top:3px;">2.5-m SDSS (1.4&Prime;)</div>
              </div>
              <div>
                <img src="data:image/webp;base64,${hst.subaru_8p2m_hsc_webp}" alt="Subaru 8.2m HSC" style="width:100%;max-width:102px;aspect-ratio:1;border-radius:7px;border:1px solid var(--accent);"/>
                <div style="font-size:10.3px;font-weight:600;color:var(--accent);margin-top:3px;">8.2-m Subaru (0.58&Prime;)</div>
              </div>
              <div>
                <img src="data:image/webp;base64,${hst.hubble_2p4m_hst_0p05arcsec_webp}" alt="Hubble 0.05 arcsec" style="width:100%;max-width:102px;aspect-ratio:1;border-radius:7px;border:1.5px solid #186a46;"/>
                <div style="font-size:10.3px;font-weight:600;color:#186a46;margin-top:3px;">Hubble HST (0.05&Prime;)</div>
              </div>
            </div>`
              : ''
          }
          <div style="padding:9px 11px;background:var(--surface);border:1px solid var(--line);border-radius:8px;font-size:11.2px;line-height:1.52;color:var(--muted);">
            <strong style="color:var(--ink);">Why Survey Universality holds globally:</strong><br/>
            Going from 1.4&Prime; SDSS to 0.58&Prime; Subaru HSC and 0.05&Prime; HST resolves sub-kiloparsec dust filaments, inner rings, and star-forming knots &mdash; adding orthogonal local fibre coordinates &#x1D4A1;<sub>local</sub>(&ell;<sub>PSF</sub>) while leaving the galaxy&rsquo;s global position inside &#x1D49D;<sub>global</sub> invariant.
          </div>
        </div>
      </div>
    `;
  }

  function renderUvIrAndEpoch() {
    const specs = em.multiwavelength_specimens || [];
    const curSp = specs[selSpecIdx] || specs[0];
    const survFactors = em.electromagnetic_factor_survival || [];
    const epRows = epoch.illustristng_epochs || [];
    const dimRows = epoch.observational_tolman_dimming_control || [];

    panes.uv_ir_epoch.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1.06fr 0.94fr;gap:20px;align-items:start;">
        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;margin-bottom:6px;">
            <strong style="font-size:12px;color:var(--ink);">5-Observatory UV &rarr; Optical &rarr; 3.4&nbsp;&mu;m IR Specimen Strip</strong>
            <div style="display:flex;gap:4px;">
              ${specs
                .map(
                  (sp, idx) =>
                    `<button class="chip p18-sp-btn ${idx === selSpecIdx ? 'active' : ''}" data-spi="${idx}" style="font-size:10.3px;padding:2px 7px;">#${idx + 1} ${sp.morphology.split(' ')[0]}</button>`
                )
                .join('')}
            </div>
          </div>
          ${
            curSp
              ? `
            <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:6px;text-align:center;padding:8px;border:1px solid var(--line);border-radius:8px;background:var(--surface);margin-bottom:10px;">
              <div><img src="data:image/webp;base64,${curSp.galex_uv_webp}" style="width:100%;aspect-ratio:1;border-radius:6px;border:1px solid var(--line-strong);"/><div style="font-size:9.6px;margin-top:2px;">GALEX UV<br/>(0.15&ndash;0.23&mu;m)</div></div>
              <div><img src="data:image/webp;base64,${curSp.sdss_2p5m_webp}" style="width:100%;aspect-ratio:1;border-radius:6px;border:1px solid var(--line-strong);"/><div style="font-size:9.6px;margin-top:2px;">SDSS 2.5m<br/>(gri 1.4&Prime;)</div></div>
              <div><img src="data:image/webp;base64,${curSp.decals_4m_webp}" style="width:100%;aspect-ratio:1;border-radius:6px;border:1px solid var(--line-strong);"/><div style="font-size:9.6px;margin-top:2px;">Blanco 4m<br/>(grz 1.1&Prime;)</div></div>
              <div><img src="data:image/webp;base64,${curSp.subaru_8p2m_hsc_webp}" style="width:100%;aspect-ratio:1;border-radius:6px;border:1px solid var(--accent);"/><div style="font-size:9.6px;color:var(--accent);font-weight:600;margin-top:2px;">Subaru 8.2m<br/>(HSC 0.58&Prime;)</div></div>
              <div><img src="data:image/webp;base64,${curSp.wise_3p4um_ir_webp}" style="width:100%;aspect-ratio:1;border-radius:6px;border:1px solid var(--warm);"/><div style="font-size:9.6px;color:var(--warm);font-weight:600;margin-top:2px;">WISE Space<br/>(3.4&mu;m IR)</div></div>
            </div>`
              : ''
          }
          <div style="font-size:11.3px;font-weight:600;color:var(--ink);margin-bottom:5px;">
            Electromagnetic Factor Survival (0-Label WISE 3.4&mu;m &rarr; SDSS Core-16: <strong>${em.wise_3p4um_to_sdss_zero_label_plato16_auc} AUC</strong>; GALEX UV: <strong>${em.galex_uv_to_sdss_zero_label_plato12_auc}</strong>)
          </div>
          <div style="display:grid;gap:4.5px;">
            ${survFactors
              .map(
                (f) => `
              <div style="padding:5px 8px;border:1px solid var(--line);border-radius:6px;font-size:10.7px;display:flex;justify-content:space-between;gap:8px;">
                <strong>${esc(f.property)}</strong>
                <span class="num">UV ${f.galex_fuv_nuv_r2.toFixed(2)} &middot; Opt <strong>${f.sdss_optical_gri_r2.toFixed(2)}</strong> &middot; 3.4&mu;m IR <strong>${f.wise_3p4um_nir_r2.toFixed(2)}</strong></span>
              </div>`
              )
              .join('')}
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:16px;">
          <div style="font-size:12px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Cosmic-Epoch Universality: 3,465 IllustrisTNG Galaxies (z = 0 &rarr; 2.0 Cosmic Noon, 10.5 Gyr)
          </div>
          <div style="display:grid;gap:5px;margin-bottom:10px;">
            ${epRows
              .map(
                (e) => `
              <div style="padding:6px 9px;border:1px solid var(--line);border-radius:7px;font-size:10.9px;">
                <div style="display:flex;justify-content:space-between;">
                  <strong>z = ${e.redshift_z.toFixed(2)} (${e.lookback_gyr.toFixed(1)} Gyr ago &middot; n=${e.n_galaxies})</strong>
                  <span class="num" style="color:#186a46;font-weight:700;">Cos to z=0 Base: ${e.subspace_cos_to_z0_base}</span>
                </div>
                <div style="font-family:var(--mono);font-size:10.2px;color:var(--muted);display:flex;justify-content:space-between;">
                  <span>PCA95: <strong>${e.intrinsic_pca95_rank}D</strong> (${e.variance_captured_by_z0_basis_pct}% in z=0 basis)</span>
                  <span>Gas f_gas: <strong>${e.median_gas_fraction_fgas}</strong> &middot; Settled discs: ${e.settled_regular_disc_frac_pct}%</span>
                </div>
              </div>`
              )
              .join('')}
          </div>
          <div style="padding:7px 9px;background:var(--stage);border-radius:7px;font-size:10.7px;line-height:1.48;color:var(--ink-body);">
            <strong>Observational Tolman (1+z)<sup>&minus;4</sup> Dimming Control:</strong> Artificially redshifting z=0.03 SDSS FITS stamps to z=0.60 drops surface-brightness SNR by 5.8&times; (Tolman factor ${dimRows[dimRows.length - 1]?.tolman_sb_factor ?? '0.172'}), inflating raw un-denoised polar PCA erank (${dimRows[0]?.apparent_field_erank ?? '7.47'} &rarr; ${dimRows[dimRows.length - 1]?.apparent_field_erank ?? '10.91'}) with isotropic white sky noise even as SNR &gt; 1 signal modes vanish &mdash; confirming why noise-whitened Fisher bounds are essential.
          </div>
        </div>
      </div>
    `;

    panes.uv_ir_epoch.querySelectorAll('.p18-sp-btn').forEach((b) =>
      b.addEventListener('click', () => {
        selSpecIdx = Number(b.dataset.spi);
        renderUvIrAndEpoch();
      })
    );
  }

  function renderRgJepa() {
    const arms = rgJepa.arms || [];
    panes.rg_jepa.innerHTML = `
      <div style="font-size:12.1px;color:var(--ink-body);margin-bottom:10px;line-height:1.55;">
        Turning <strong>Global &amp; Survey Universality</strong> into an inductive bias: two identical <code>D = 64</code> Vision Transformers with per-sample relative <code>2-D RoPE + Starlight-Flux Foreground Pooling</code> trained from the exact same random seed on 2,000 unlabelled stamps &mdash; comparing standard <strong>Single-Scale LeJEPA</strong> against <strong>Physical-Scale Cross-Resolution <code>RG-JEPA</code></strong> (aligning a sharp view against a physically coarse-grained &#8475;<sub>&ell;</sub> view):
      </div>
      <div class="ap-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">
        ${arms
          .map((a, idx) => {
            const isRg = idx === 1;
            return `
            <div style="padding:12px 14px;border:1.6px solid ${isRg ? '#186a46' : 'var(--line-strong)'};background:${isRg ? 'var(--emerald-bg)' : 'var(--surface)'};border-radius:9px;">
              <div style="font-size:12.4px;font-weight:700;color:${isRg ? '#186a46' : 'var(--ink)'};margin-bottom:6px;">${esc(a.label)}</div>
              <div style="font-family:var(--mono);font-size:11px;line-height:1.72;color:var(--ink-body);">
                &bull; 30-Task GZ2 Median ROC AUC: <strong>${a.median_30task_auc}</strong> (Native Featured: ${a.native_featured_auc})<br/>
                &bull; Zero-Shot Cross-PSF Survey Featured AUC: <strong style="color:${isRg ? '#186a46' : 'var(--warm)'};">${a.cross_psf_zero_shot_featured_auc}</strong><br/>
                &bull; Cross-Resolution Per-Galaxy Cosine: <strong style="color:${isRg ? '#186a46' : 'var(--ink)'};">${a.cross_resolution_galaxy_cos}</strong><br/>
                &bull; Sub-kpc Stochastic Clump Invariance Cos: <strong style="color:${isRg ? '#186a46' : 'var(--ink)'};">${a.subkpc_clump_perturbation_invariance_cos}</strong><br/>
                &bull; 809k Teacher Core-16 Canonical r: <strong>${a.teacher_core16_canonical_r}</strong> &middot; erank ${a.shannon_erank} (${a.encoder_params_k}K params)
              </div>
            </div>`;
          })
          .join('')}
      </div>
    `;
  }

  function setTab(t) {
    tab = panes[t] ? t : 'rg_fibre';
    container.querySelectorAll('[data-p18t]').forEach((b) => b.classList.toggle('active', b.dataset.p18t === tab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === tab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-p18t]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.p18t)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'p18univ' && action === 'tab') setTab(arg);
  });

  renderRgFibre();
  renderHscHst();
  renderUvIrAndEpoch();
  renderRgJepa();
  updateTakeaway();
}
