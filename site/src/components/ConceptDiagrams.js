/**
 * ConceptDiagrams.js — Seven Pedagogical Inline SVG Concept Schematics (One Per Chapter).
 * Explains the core mathematical, astronomical, and mechanistic concept of each chapter visually
 * before the reader interacts with the empirical data figures.
 */

export function mountConceptDiagrams() {
  const mounts = [
    ['diagCh1', renderDiagCh1],
    ['diagCh2', renderDiagCh2],
    ['diagCh3', renderDiagCh3],
    ['diagCh4', renderDiagCh4],
    ['diagCh5', renderDiagCh5],
    ['diagCh6', renderDiagCh6],
    ['diagCh7', renderDiagCh7],
    ['diagCh8', renderDiagCh8],
  ];
  for (const [id, fn] of mounts) {
    const el = document.getElementById(id);
    if (el) {
      try {
        fn(el);
      } catch (e) {
        console.error(`[ConceptDiagrams] Failed ${id}:`, e);
      }
    }
  }
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 1: Sky-Token Dilution & Four Self-Supervised Learning Families     */
/* -------------------------------------------------------------------------- */
function renderDiagCh1(el) {
  let activeFam = 'lejepa';
  const fams = {
    mae: {
      title: 'MAE (Masked Autoencoder)',
      tag: 'Pixel-Space Reconstruction',
      color: '#8b5fbf',
      eq: 'L = || x_masked − Decoder(Encoder(x_vis)) ||²',
      desc: 'Masks 75% of patches and forces a pixel decoder to predict raw g,r,i pixel intensities on hidden patches. Because 83.6% of patches are empty sky noise, the encoder spends ~79% of its active variance memorising background noise levels and star speckle.',
      skyBehaviour: 'Encodes sky noise amplitude on all 214 sky tokens → drowns central 42 galaxy tokens under global mean pooling.',
    },
    ijepa: {
      title: 'I-JEPA (Image-JEPA)',
      tag: 'Masked Latent Patch Prediction',
      color: '#c86d3b',
      eq: 'L = || Predictor(z_context) − sg(EMA_Target(x_target)) ||²',
      desc: 'Replaces pixel reconstruction with latent-space block prediction using an Exponential Moving Average (EMA) target teacher. Eliminates high-frequency pixel speckle, yet predicting empty sky blocks from central context still pollutes outer sky tokens.',
      skyBehaviour: 'Central galaxy patches are clean (0.819 AUC when masked to 1.5 R_petro), but outer sky tokens still dilute global mean pooling (0.768).',
    },
    moco: {
      title: 'MoCo-v3 (Momentum Contrastive)',
      tag: 'Instance Discrimination (InfoNCE)',
      color: '#186a46',
      eq: 'L = −log [ exp(q·k⁺ / τ) / Σ_i exp(q·k_i / τ) ]',
      desc: 'Pulls two augmented views of the same galaxy together while pushing thousands of other galaxies apart. Contrastive repulsion naturally suppresses uninformative background sky, while encouraging spatial object tracking across crops.',
      skyBehaviour: 'Suppresses sky variance well, though instance repulsion spreads capacity across unique star configurations as well as morphology.',
    },
    lejepa: {
      title: 'True LeJEPA (Multi-View + SIGReg)',
      tag: 'Collapse-Free Invariance + Covariance Regularisation',
      color: '#1e4d7b',
      eq: 'L = || z(v₁) − z(v₂) ||²  +  β · SIGReg(Cov(Z))',
      desc: 'No pixel decoder, no predictor network, no negative pairs, and no EMA teacher. Trains a single encoder so rotated/cropped views of a galaxy map to the same representation while SIGReg (Sketch-Isotropic Gaussian Regularisation) keeps covariance well-conditioned.',
      skyBehaviour: 'Because independent Poisson sky noise is uncorrelated across views while galaxy morphology is invariant, empty sky patches self-cancel (0.8765 AUC natively).',
    },
  };

  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Concept Schematic 1 &middot; Astronomical Tokenisation &amp; SSL Objectives</div>
          <h4 class="concept-title">Why 214 Sky Tokens Drown 42 Galaxy Tokens — and How Four SSL Families Respond</h4>
        </div>
        <div class="seg-group" id="d1Tabs">
          <button class="seg-btn" data-f="mae">MAE</button>
          <button class="seg-btn" data-f="ijepa">I-JEPA</button>
          <button class="seg-btn" data-f="moco">MoCo-v3</button>
          <button class="seg-btn active" data-f="lejepa">True LeJEPA</button>
        </div>
      </div>

      <svg id="d1Svg" viewBox="0 0 920 245" style="width:100%;height:auto;display:block;margin-top:8px;"></svg>
      <div id="d1Foot" class="concept-foot"></div>
    </div>
  `;

  const svg = el.querySelector('#d1Svg');
  const foot = el.querySelector('#d1Foot');

  function draw() {
    const f = fams[activeFam];
    let grid = '';
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const d = Math.hypot(c - 3.5, r - 3.5);
        const isGal = d < 1.85;
        const x = 36 + c * 20;
        const y = 44 + r * 20;
        const fill = isGal
          ? f.color
          : activeFam === 'mae' || activeFam === 'ijepa'
            ? 'rgba(180,68,30,0.22)'
            : 'rgba(120,120,120,0.08)';
        const op = isGal ? 0.85 : 1;
        grid += `<rect x="${x}" y="${y}" width="18" height="18" rx="2" fill="${fill}" fill-opacity="${op}" stroke="var(--line-strong)" stroke-width="0.8"/>`;
      }
    }

    let arch = '';
    if (activeFam === 'mae') {
      arch = `
        <rect x="330" y="62" width="145" height="116" rx="10" fill="var(--surface)" stroke="#8b5fbf" stroke-width="2"/>
        <text x="402" y="108" font-size="13" font-weight="700" text-anchor="middle" fill="var(--ink)">ViT Encoder</text>
        <text x="402" y="128" font-size="11" text-anchor="middle" fill="var(--muted)">25% visible tokens</text>
        <line x1="475" y1="120" x2="535" y2="120" stroke="#8b5fbf" stroke-width="2.2" marker-end="url(#arr1)"/>
        <rect x="540" y="62" width="145" height="116" rx="10" fill="var(--surface)" stroke="#8b5fbf" stroke-width="2" stroke-dasharray="5,3"/>
        <text x="612" y="108" font-size="13" font-weight="700" text-anchor="middle" fill="var(--ink)">Pixel Decoder</text>
        <text x="612" y="128" font-size="11" text-anchor="middle" fill="var(--muted)">Reconstructs g,r,i sky</text>
        <line x1="685" y1="120" x2="735" y2="120" stroke="#8b5fbf" stroke-width="2.2"/>
        <rect x="740" y="72" width="150" height="96" rx="10" fill="var(--warm-bg)" stroke="var(--warm)" stroke-width="1.6"/>
        <text x="815" y="108" font-size="12" font-weight="700" text-anchor="middle" fill="var(--warm)">78.9% Noise Span</text>
        <text x="815" y="128" font-size="11" text-anchor="middle" fill="var(--ink-body)">21.1% Morph Span</text>
        <text x="815" y="146" font-size="10.5" text-anchor="middle" fill="var(--muted)">Sky drowns mean pool</text>
      `;
    } else if (activeFam === 'ijepa') {
      arch = `
        <rect x="330" y="46" width="145" height="62" rx="9" fill="var(--surface)" stroke="#c86d3b" stroke-width="2"/>
        <text x="402" y="74" font-size="12.5" font-weight="700" text-anchor="middle" fill="var(--ink)">Context Encoder</text>
        <text x="402" y="92" font-size="10.5" text-anchor="middle" fill="var(--muted)">+ Latent Predictor</text>
        <rect x="330" y="130" width="145" height="62" rx="9" fill="var(--surface)" stroke="var(--muted)" stroke-width="1.6" stroke-dasharray="4,3"/>
        <text x="402" y="158" font-size="12.5" font-weight="700" text-anchor="middle" fill="var(--ink)">EMA Teacher</text>
        <text x="402" y="176" font-size="10.5" text-anchor="middle" fill="var(--muted)">Stop-grad target blocks</text>
        <line x1="475" y1="77" x2="565" y2="115" stroke="#c86d3b" stroke-width="2"/>
        <line x1="475" y1="161" x2="565" y2="125" stroke="var(--muted)" stroke-width="1.8" stroke-dasharray="4,3"/>
        <rect x="570" y="84" width="135" height="72" rx="9" fill="var(--surface)" stroke="#c86d3b" stroke-width="2"/>
        <text x="637" y="116" font-size="12" font-weight="700" text-anchor="middle" fill="var(--ink)">Latent L2 Loss</text>
        <text x="637" y="134" font-size="10.5" text-anchor="middle" fill="var(--muted)">On masked blocks</text>
        <line x1="705" y1="120" x2="740" y2="120" stroke="#c86d3b" stroke-width="2"/>
        <rect x="740" y="72" width="150" height="96" rx="10" fill="var(--stage)" stroke="#c86d3b" stroke-width="1.6"/>
        <text x="815" y="108" font-size="12" font-weight="700" text-anchor="middle" fill="#c86d3b">33.4% Morph Span</text>
        <text x="815" y="128" font-size="11" text-anchor="middle" fill="var(--ink-body)">Needs 1.5 R_petro mask</text>
        <text x="815" y="146" font-size="10.5" text-anchor="middle" fill="var(--muted)">0.768 &rarr; 0.819 AUC</text>
      `;
    } else if (activeFam === 'moco') {
      arch = `
        <rect x="330" y="46" width="145" height="62" rx="9" fill="var(--surface)" stroke="#186a46" stroke-width="2"/>
        <text x="402" y="74" font-size="12.5" font-weight="700" text-anchor="middle" fill="var(--ink)">Query ViT (v₁)</text>
        <text x="402" y="92" font-size="10.5" text-anchor="middle" fill="var(--muted)">Random crop + rot</text>
        <rect x="330" y="130" width="145" height="62" rx="9" fill="var(--surface)" stroke="#186a46" stroke-width="1.6" stroke-dasharray="4,3"/>
        <text x="402" y="158" font-size="12.5" font-weight="700" text-anchor="middle" fill="var(--ink)">Momentum Key (v₂)</text>
        <text x="402" y="176" font-size="10.5" text-anchor="middle" fill="var(--muted)">EMA key encoder</text>
        <line x1="475" y1="77" x2="555" y2="114" stroke="#186a46" stroke-width="2"/>
        <line x1="475" y1="161" x2="555" y2="126" stroke="#186a46" stroke-width="1.8"/>
        <rect x="558" y="78" width="148" height="84" rx="9" fill="var(--emerald-bg)" stroke="#186a46" stroke-width="2"/>
        <text x="632" y="112" font-size="12" font-weight="700" text-anchor="middle" fill="#186a46">InfoNCE Contrast</text>
        <text x="632" y="130" font-size="10.5" text-anchor="middle" fill="var(--ink-body)">Pull v₁,v₂ &middot; Push N−1</text>
        <text x="632" y="146" font-size="10" text-anchor="middle" fill="var(--muted)">Tracks shifted objects!</text>
        <line x1="706" y1="120" x2="740" y2="120" stroke="#186a46" stroke-width="2"/>
        <rect x="740" y="72" width="150" height="96" rx="10" fill="var(--emerald-bg)" stroke="#186a46" stroke-width="1.6"/>
        <text x="815" y="108" font-size="12" font-weight="700" text-anchor="middle" fill="#186a46">51.2% Morph Span</text>
        <text x="815" y="128" font-size="11" text-anchor="middle" fill="var(--ink-body)">Tracks object (&alpha;=0.53)</text>
        <text x="815" y="146" font-size="10.5" text-anchor="middle" fill="var(--muted)">Sparse-SAE friendly</text>
      `;
    } else {
      arch = `
        <rect x="330" y="46" width="150" height="62" rx="9" fill="var(--surface)" stroke="#1e4d7b" stroke-width="2.2"/>
        <text x="405" y="74" font-size="12.5" font-weight="700" text-anchor="middle" fill="var(--ink)">Shared ViT (View 1)</text>
        <text x="405" y="92" font-size="10.5" text-anchor="middle" fill="var(--muted)">No EMA &middot; No Predictor</text>
        <rect x="330" y="130" width="150" height="62" rx="9" fill="var(--surface)" stroke="#1e4d7b" stroke-width="2.2"/>
        <text x="405" y="158" font-size="12.5" font-weight="700" text-anchor="middle" fill="var(--ink)">Shared ViT (View 2)</text>
        <text x="405" y="176" font-size="10.5" text-anchor="middle" fill="var(--muted)">Rotated + multi-crop</text>
        <line x1="480" y1="77" x2="555" y2="112" stroke="#1e4d7b" stroke-width="2.2"/>
        <line x1="480" y1="161" x2="555" y2="128" stroke="#1e4d7b" stroke-width="2.2"/>
        <rect x="558" y="70" width="150" height="100" rx="10" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="2.2"/>
        <text x="633" y="103" font-size="12.5" font-weight="700" text-anchor="middle" fill="#1e4d7b">View Invariance</text>
        <text x="633" y="122" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--ink)">+ SIGReg Covariance</text>
        <text x="633" y="142" font-size="10" text-anchor="middle" fill="var(--muted)">Prevents collapse without</text>
        <text x="633" y="156" font-size="10" text-anchor="middle" fill="var(--muted)">negatives or stop-grad</text>
        <line x1="708" y1="120" x2="740" y2="120" stroke="#1e4d7b" stroke-width="2.2"/>
        <rect x="740" y="72" width="150" height="96" rx="10" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="2"/>
        <text x="815" y="106" font-size="12.5" font-weight="700" text-anchor="middle" fill="#1e4d7b">60.6% Morph Span</text>
        <text x="815" y="126" font-size="11" text-anchor="middle" fill="var(--ink)">0.8765 AUC (0 labels)</text>
        <text x="815" y="146" font-size="10.5" text-anchor="middle" fill="var(--muted)">Sky noise self-cancels</text>
      `;
    }

    svg.innerHTML = `
      <defs>
        <marker id="arr1" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">
          <path d="M0,0 L8,4 L0,8 Z" fill="var(--muted)"/>
        </marker>
      </defs>
      <text x="116" y="28" font-size="11.5" font-weight="700" text-anchor="middle" fill="var(--ink)">256&times;256 Stamp &rarr; 16&times;16 Tokens</text>
      ${grid}
      <circle cx="116" cy="124" r="39" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="4,3"/>
      <text x="116" y="222" font-size="11" text-anchor="middle" fill="var(--ink-body)"><tspan font-weight="700">42</tspan> galaxy &middot; <tspan font-weight="700" fill="var(--warm)">214 (83.6%)</tspan> sky</text>
      <line x1="212" y1="120" x2="318" y2="120" stroke="var(--muted)" stroke-width="2" marker-end="url(#arr1)"/>
      <text x="265" y="108" font-size="10.5" text-anchor="middle" fill="var(--muted)">256 patches</text>
      ${arch}
    `;

    foot.innerHTML = `
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:4px;">
        <strong style="color:${f.color};">${f.title} — ${f.tag}</strong>
        <code style="font-size:11.5px;">${f.eq}</code>
      </div>
      <div>${f.desc}</div>
      <div style="margin-top:4px;color:var(--ink);"><strong>Effect on the 214 empty-sky patches:</strong> ${f.skyBehaviour}</div>
    `;
  }

  el.querySelectorAll('[data-f]').forEach((btn) => {
    btn.addEventListener('click', () => {
      el.querySelectorAll('[data-f]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      activeFam = btn.dataset.f;
      draw();
    });
  });
  draw();
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 2: Capacity Allocation, Labels as Read-Out Key & DECaLS Referee    */
/* -------------------------------------------------------------------------- */
function renderDiagCh2(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Concept Schematic 2 &middot; Capacity Allocation &amp; Deeper-Imaging Referee</div>
          <h4 class="concept-title">What "Labels as a Read-Out Key" Means Geometrically — and How DECaLS Arbitrates Human Ambiguity</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 235" style="width:100%;height:auto;display:block;margin-top:6px;">
        <!-- Panel A: MAE isotropic noise sphere -->
        <rect x="16" y="16" width="280" height="202" rx="10" fill="var(--surface)" stroke="var(--line-strong)"/>
        <text x="156" y="40" font-size="12.5" font-weight="700" text-anchor="middle" fill="#8b5fbf">A. Low Morph Span (MAE: 21.1%)</text>
        <circle cx="156" cy="118" r="56" fill="rgba(139,95,191,0.10)" stroke="#8b5fbf" stroke-width="1.6" stroke-dasharray="4,3"/>
        <ellipse cx="156" cy="118" rx="54" ry="13" transform="rotate(-22 156 118)" fill="rgba(139,95,191,0.28)" stroke="#8b5fbf" stroke-width="2"/>
        <text x="156" y="192" font-size="11" text-anchor="middle" fill="var(--ink-body)">79% of variance is sky/noise speckle</text>
        <text x="156" y="207" font-size="10.5" text-anchor="middle" fill="var(--muted)">Needs ~12,800 labels to filter nuisance axes</text>

        <!-- Panel B: LeJEPA concentrated morphological manifold -->
        <rect x="318" y="16" width="284" height="202" rx="10" fill="var(--surface)" stroke="#1e4d7b" stroke-width="1.6"/>
        <text x="460" y="40" font-size="12.5" font-weight="700" text-anchor="middle" fill="#1e4d7b">B. High Morph Span (LeJEPA: 60.6%)</text>
        <ellipse cx="460" cy="118" rx="74" ry="18" transform="rotate(-18 460 118)" fill="rgba(30,77,123,0.22)" stroke="#1e4d7b" stroke-width="2.4"/>
        <line x1="388" y1="141" x2="532" y2="95" stroke="var(--warm)" stroke-width="2.2"/>
        <circle cx="515" cy="100" r="4" fill="var(--warm)"/>
        <text x="492" y="83" font-size="10.5" font-weight="700" fill="var(--warm)">Read-out key w</text>
        <text x="460" y="192" font-size="11" text-anchor="middle" fill="var(--ink-body)">Variance already aligned with physics</text>
        <text x="460" y="207" font-size="10.5" text-anchor="middle" fill="var(--muted)">~310 labels (40&times; fewer) rotate the key</text>

        <!-- Panel C: SDSS vs DECaLS referee -->
        <rect x="624" y="16" width="280" height="202" rx="10" fill="var(--surface)" stroke="#186a46" stroke-width="1.6"/>
        <text x="764" y="40" font-size="12.5" font-weight="700" text-anchor="middle" fill="#186a46">C. DECaLS Deeper-Imaging Referee</text>
        <circle cx="702" cy="114" r="34" fill="#161922"/>
        <circle cx="702" cy="114" r="11" fill="#e6dec8" fill-opacity="0.85"/>
        <circle cx="702" cy="114" r="24" fill="none" stroke="#e6dec8" stroke-opacity="0.22" stroke-width="4" stroke-dasharray="6,6"/>
        <text x="702" y="164" font-size="10.5" font-weight="600" text-anchor="middle" fill="var(--ink)">SDSS (54s shallow)</text>
        <text x="702" y="178" font-size="10" text-anchor="middle" fill="var(--muted)">Humans split 50 / 50</text>
        <text x="764" y="118" font-size="16" font-weight="700" text-anchor="middle" fill="var(--muted)">&rarr;</text>
        <circle cx="826" cy="114" r="34" fill="#161922"/>
        <circle cx="826" cy="114" r="11" fill="#f3ebd3"/>
        <path d="M826,92 C844,92 852,110 842,128 C834,140 816,142 806,132" fill="none" stroke="#73b7f7" stroke-width="3.2" stroke-linecap="round"/>
        <path d="M826,136 C808,136 800,118 810,100 C818,88 836,86 846,96" fill="none" stroke="#73b7f7" stroke-width="3.2" stroke-linecap="round"/>
        <text x="826" y="164" font-size="10.5" font-weight="600" text-anchor="middle" fill="#186a46">DECaLS (Deep)</text>
        <text x="826" y="178" font-size="10" text-anchor="middle" fill="var(--muted)">Faint spiral revealed!</text>
        <text x="764" y="205" font-size="10.5" text-anchor="middle" fill="var(--ink-body)">LeJEPA predicts DECaLS truth at <tspan font-weight="700">0.843 AUC</tspan></text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 3: Direction Geometry (Lines, Arcs, Bands, Folds & Cosine Tilt)    */
/* -------------------------------------------------------------------------- */
function renderDiagCh3(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Concept Schematic 3 &middot; Geometric Shapes of Morphological Concepts</div>
          <h4 class="concept-title">Not Every Concept Is a Straight Line: Rulers, Curved Arcs, Middle Slabs, Folded Loops, and Non-Orthogonal Axes</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 225" style="width:100%;height:auto;display:block;margin-top:6px;">
        <!-- 1. Straight 1D Axis -->
        <rect x="14" y="14" width="212" height="196" rx="10" fill="var(--surface)" stroke="var(--line-strong)"/>
        <text x="120" y="38" font-size="12" font-weight="700" text-anchor="middle" fill="#1e4d7b">1. Straight 1D Ruler</text>
        <text x="120" y="54" font-size="10.5" text-anchor="middle" fill="var(--muted)">Straightness = ||c₇−c₁|| / Σ||Δc|| &approx; 0.86</text>
        <line x1="42" y1="146" x2="198" y2="86" stroke="#1e4d7b" stroke-width="3"/>
        ${[0, 1, 2, 3, 4, 5, 6]
          .map((i) => `<circle cx="${42 + i * 26}" cy="${146 - i * 10}" r="4.5" fill="#1e4d7b"/>`)
          .join('')}
        <text x="120" y="180" font-size="11" text-anchor="middle" fill="var(--ink-body)">Inclination, Smooth&rarr;Featured</text>
        <text x="120" y="196" font-size="10" text-anchor="middle" fill="var(--muted)">Single linear vector reads it cleanly</text>

        <!-- 2. Curved Arc / Conditional Branch -->
        <rect x="240" y="14" width="212" height="196" rx="10" fill="var(--surface)" stroke="var(--line-strong)"/>
        <text x="346" y="38" font-size="12" font-weight="700" text-anchor="middle" fill="#186a46">2. Curved Arc / Branch</text>
        <text x="346" y="54" font-size="10.5" text-anchor="middle" fill="var(--muted)">Straightness &approx; 0.55–0.70</text>
        <path d="M268,148 Q346,62 424,136" fill="none" stroke="#186a46" stroke-width="3"/>
        <line x1="268" y1="148" x2="424" y2="136" stroke="var(--muted)" stroke-width="1.3" stroke-dasharray="4,3"/>
        <text x="346" y="180" font-size="11" text-anchor="middle" fill="var(--ink-body)">Spiral Winding &amp; Bars (in SSL)</text>
        <text x="346" y="196" font-size="10" text-anchor="middle" fill="var(--muted)">Only defined inside face-on discs</text>

        <!-- 3. Middle Slab & Folded Loop -->
        <rect x="466" y="14" width="212" height="196" rx="10" fill="var(--surface)" stroke="var(--line-strong)"/>
        <text x="572" y="38" font-size="12" font-weight="700" text-anchor="middle" fill="#c86d3b">3. Middle Slab / Folded Loop</text>
        <text x="572" y="54" font-size="10.5" text-anchor="middle" fill="var(--muted)">Two-sided boundary or str &lt; 0.35</text>
        <rect x="536" y="76" width="72" height="78" fill="rgba(200,109,59,0.18)" stroke="#c86d3b" stroke-dasharray="3,2"/>
        <line x1="488" y1="115" x2="656" y2="115" stroke="var(--ink)" stroke-width="2"/>
        <circle cx="505" cy="115" r="4.5" fill="var(--muted)"/>
        <circle cx="572" cy="115" r="5.5" fill="#c86d3b"/>
        <circle cx="639" cy="115" r="4.5" fill="var(--muted)"/>
        <text x="572" y="180" font-size="11" text-anchor="middle" fill="var(--ink-body)">"In-Between Round" = a &lt; u·z &lt; b</text>
        <text x="572" y="196" font-size="10" text-anchor="middle" fill="var(--muted)">Not a pole — a slice of the ellipticity axis!</text>

        <!-- 4. Why the red line tilts on The Plate -->
        <rect x="692" y="14" width="214" height="196" rx="10" fill="#efe9dc" stroke="rgba(29,27,25,0.28)"/>
        <text x="799" y="38" font-size="12" font-weight="700" text-anchor="middle" fill="#1d1b19">4. Non-Orthogonal Plate Tilt</text>
        <text x="799" y="54" font-size="10.5" text-anchor="middle" fill="#524d44">Slope = cos(u_x, u_y) = u_x &middot; u_y</text>
        <line x1="722" y1="150" x2="876" y2="150" stroke="#7d7668" stroke-width="1.2"/>
        <line x1="736" y1="74" x2="736" y2="162" stroke="#7d7668" stroke-width="1.2"/>
        <line x1="726" y1="142" x2="868" y2="88" stroke="#9e1b12" stroke-width="2.6"/>
        <circle cx="798" cy="115" r="5" fill="none" stroke="#9e1b12" stroke-width="2"/>
        <text x="799" y="180" font-size="11" text-anchor="middle" fill="#1d1b19">Walking along X shifts Y by cos &theta;</text>
        <text x="799" y="196" font-size="10" text-anchor="middle" fill="#524d44">Reveals real geometric entanglement</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 4: Plato's Key (Rank-k Orthogonal Procrustes Alignment)            */
/* -------------------------------------------------------------------------- */
function renderDiagCh4(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Concept Schematic 4 &middot; Zero-Label Cross-Model Translation ("Plato's Key")</div>
          <h4 class="concept-title">How Unlabelled Orthogonal Procrustes Aligns Two Independent Models — and Why 368 Tail Dimensions Sabotage It</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 220" style="width:100%;height:auto;display:block;margin-top:6px;">
        <!-- Model A -->
        <rect x="18" y="24" width="245" height="172" rx="10" fill="var(--surface)" stroke="#1e4d7b" stroke-width="1.8"/>
        <text x="140" y="48" font-size="12.5" font-weight="700" text-anchor="middle" fill="#1e4d7b">Model A: True LeJEPA (0 Labels)</text>
        <ellipse cx="140" cy="112" rx="68" ry="22" transform="rotate(-26 140 112)" fill="rgba(30,77,123,0.18)" stroke="#1e4d7b" stroke-width="2.2"/>
        <text x="140" y="168" font-size="11" text-anchor="middle" fill="var(--ink-body)">Top 16 PCs = <tspan font-weight="700">96.5%</tspan> of variance</text>
        <text x="140" y="184" font-size="10" text-anchor="middle" fill="var(--muted)">Tail 368 PCs = 3.5% isotropic jitter</text>

        <!-- Rank-16 Gate + Orthogonal Q -->
        <line x1="263" y1="110" x2="328" y2="110" stroke="#1e4d7b" stroke-width="2.4"/>
        <rect x="330" y="24" width="260" height="172" rx="10" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="2"/>
        <text x="460" y="48" font-size="12.5" font-weight="700" text-anchor="middle" fill="#1e4d7b">Plato's Key (Unlabelled Anchors)</text>
        <text x="460" y="74" font-size="10.6" font-family="JetBrains Mono, monospace" text-anchor="middle" fill="var(--ink)">min_{QᵀQ=I} || Z_A U_k Q − Z_B V_k ||_F</text>
        <rect x="354" y="92" width="212" height="44" rx="7" fill="var(--surface)" stroke="var(--line-strong)"/>
        <text x="460" y="111" font-size="11" font-weight="600" text-anchor="middle" fill="#186a46">At k = 12–16: Pure Geometry &rarr; 0.955 AUC</text>
        <text x="460" y="127" font-size="10.5" text-anchor="middle" fill="var(--warm)">At k = 384: Fits 368 noise axes &rarr; 0.822 AUC</text>
        <text x="460" y="168" font-size="10.5" text-anchor="middle" fill="var(--ink-body)">Fitted on 500–5,000 unlabelled galaxies</text>
        <text x="460" y="184" font-size="10" text-anchor="middle" fill="var(--muted)">Zero human labels used in alignment!</text>

        <!-- Model B -->
        <line x1="590" y1="110" x2="655" y2="110" stroke="#186a46" stroke-width="2.4"/>
        <rect x="657" y="24" width="245" height="172" rx="10" fill="var(--surface)" stroke="#186a46" stroke-width="1.8"/>
        <text x="779" y="48" font-size="12.5" font-weight="700" text-anchor="middle" fill="#186a46">Model B: Supervised Zoobot</text>
        <ellipse cx="779" cy="112" rx="68" ry="22" transform="rotate(19 779 112)" fill="rgba(24,106,70,0.18)" stroke="#186a46" stroke-width="2.2"/>
        <line x1="716" y1="90" x2="842" y2="134" stroke="var(--warm)" stroke-width="2"/>
        <text x="779" y="168" font-size="11" text-anchor="middle" fill="var(--ink-body)">Frozen Zoobot linear classifiers</text>
        <text x="779" y="184" font-size="10" text-anchor="middle" fill="var(--muted)">Read translated LeJEPA vectors directly!</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 5: Resolved Radial Firing Wheels (No Artificial Floor) + Pancake   */
/* -------------------------------------------------------------------------- */
function renderDiagCh5(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Concept Schematic 5 &middot; Resolved Radial Firing Wheels, Eliminating the Artificial "Floor" &amp; the 16-D Pancake</div>
          <h4 class="concept-title">Why Coarse Human Labels Created an Artificial "Floor" — and Why a 16-D Variance Pancake Makes Random Axes Equally Clean</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 278" style="width:100%;height:auto;display:block;margin-top:6px;">
        <!-- LEFT: Resolved Physical + FITS-Pixel Radial Wheel (99.1% Physical Geometry) -->
        <rect x="14" y="14" width="448" height="250" rx="10" fill="var(--surface)" stroke="var(--line-strong)"/>
        <text x="238" y="38" font-size="12.5" font-weight="700" text-anchor="middle" fill="var(--ink)">A. Resolved Physical + Pixel Firing Wheel (99.1% Named Geometry)</text>

        <!-- Concentric rings -->
        <circle cx="136" cy="148" r="86" fill="var(--bg)" stroke="var(--line-strong)" stroke-width="1.3"/>
        <circle cx="136" cy="148" r="65" fill="none" stroke="var(--line-strong)" stroke-dasharray="3,3"/>
        <circle cx="136" cy="148" r="44" fill="none" stroke="var(--line-strong)" stroke-dasharray="3,3"/>
        <circle cx="136" cy="148" r="22" fill="rgba(140,45,25,0.22)" stroke="#8c2d19" stroke-width="1.6"/>
        <circle cx="136" cy="148" r="5" fill="#8c2d19"/>

        <!-- Named Physical + FITS Pixel Wedges (replacing the former grey floor!) -->
        <path d="M136,148 L136,62 A86,86 0 0,1 215,114 Z" fill="rgba(140,45,25,0.22)"/>
        <path d="M136,148 L215,114 A86,86 0 0,1 206,198 Z" fill="rgba(200,109,59,0.22)"/>
        <path d="M136,148 L206,198 A86,86 0 0,1 112,230 Z" fill="rgba(30,77,123,0.20)"/>
        <path d="M136,148 L112,230 A86,86 0 0,1 53,168 Z" fill="rgba(47,133,90,0.22)"/>
        <path d="M136,148 L53,168 A86,86 0 0,1 124,63 Z" fill="rgba(124,82,149,0.22)"/>
        <!-- Tiny <1% true low-SNR noise sliver -->
        <path d="M136,148 L124,63 A86,86 0 0,1 136,62 Z" fill="rgba(148,163,184,0.45)"/>
        <text x="116" y="54" font-size="9.5" font-weight="700" text-anchor="end" fill="#64748b">&lt;1% true noise</text>

        <!-- Ring labels -->
        <text x="136" y="151" font-size="8" font-weight="700" text-anchor="middle" fill="#fff">MAX</text>
        <text x="160" y="146" font-size="8.5" fill="var(--ink)">50%</text>
        <text x="182" y="146" font-size="8.5" fill="var(--muted)">20%</text>
        <text x="205" y="146" font-size="8.5" fill="var(--muted)">5%</text>

        <!-- Callout explanations on right half of box A -->
        <text x="236" y="70" font-size="11" font-weight="700" fill="#8c2d19">&bull; Bullseye (50–100% of max):</text>
        <text x="244" y="85" font-size="10.3" fill="var(--ink-body)">Strict prototype (e.g. b/a &lt; 0.26 needle).</text>

        <text x="236" y="109" font-size="11" font-weight="700" fill="#1e4d7b">&bull; Continuum Rings (5–50% of max):</text>
        <text x="244" y="124" font-size="10.3" fill="var(--ink-body)">Spindles &rarr; inclined discs &rarr; mild ovals.</text>

        <text x="236" y="148" font-size="11" font-weight="700" fill="#2f855a">&bull; Former "Floor" Reclassified (99.1%):</text>
        <text x="244" y="163" font-size="10.3" fill="var(--ink-body)">FITS pixels reveal <tspan font-weight="700">inner pixel bars</tspan>,</text>
        <text x="244" y="177" font-size="10.3" fill="var(--ink-body)"><tspan font-weight="700">2-source companion dipoles</tspan> &amp; ovals</text>
        <text x="244" y="191" font-size="10.3" fill="var(--ink-body)">missed by single-ellipse catalogues!</text>

        <text x="236" y="215" font-size="11" font-weight="700" fill="#7c5295">&bull; Below 5% = 16-D Vector Cancellation:</text>
        <text x="244" y="230" font-size="10.3" fill="var(--ink-body)">Opposing Core-16 axes cancel (&lt;0.8% noise).</text>

        <!-- RIGHT: Why Low-Rank Pancake Makes Arbitrary Vectors Clean -->
        <rect x="476" y="14" width="430" height="250" rx="10" fill="var(--surface)" stroke="var(--line-strong)"/>
        <text x="691" y="38" font-size="12.5" font-weight="700" text-anchor="middle" fill="var(--ink)">B. Why Random Directions Are Equally Clean (r = 0.998)</text>

        <!-- Raw 16-D pancake -->
        <ellipse cx="595" cy="126" rx="88" ry="18" transform="rotate(-14 595 126)" fill="rgba(30,77,123,0.22)" stroke="#1e4d7b" stroke-width="2.2"/>
        <line x1="538" y1="176" x2="652" y2="76" stroke="var(--warm)" stroke-width="2.2" stroke-dasharray="5,3"/>
        <text x="615" y="72" font-size="10.5" font-weight="700" fill="var(--warm)">Random axis w</text>
        <text x="595" y="186" font-size="11" font-weight="600" text-anchor="middle" fill="#1e4d7b">Raw Embedding (96.5% in 16-D)</text>
        <text x="595" y="202" font-size="10" text-anchor="middle" fill="var(--ink-body)">Signal/Noise = (16 &times; 6.0) / 368 &approx; 26&times;</text>
        <text x="595" y="218" font-size="10" text-anchor="middle" fill="#186a46"><tspan font-weight="700">87.4% clean</tspan> (native &amp; random!)</text>

        <!-- Arrow to Whitened -->
        <text x="712" y="128" font-size="16" font-weight="700" text-anchor="middle" fill="var(--muted)">&rarr;</text>

        <!-- Whitened 384-D sphere -->
        <circle cx="810" cy="124" r="52" fill="rgba(180,68,30,0.14)" stroke="var(--warm)" stroke-width="1.8" stroke-dasharray="4,3"/>
        <line x1="768" y1="162" x2="852" y2="86" stroke="var(--warm)" stroke-width="2.2"/>
        <text x="810" y="192" font-size="11" font-weight="600" text-anchor="middle" fill="var(--warm)">PCA-Whitened (&Sigma; = I₃₈₄)</text>
        <text x="810" y="208" font-size="10" text-anchor="middle" fill="var(--ink-body)">368 noise axes inflated to unit var</text>
        <text x="810" y="224" font-size="10" text-anchor="middle" fill="var(--warm)"><tspan font-weight="700">0.8% clean</tspan> (drowned by tail noise)</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 6: Passive Probing vs Surgical Block-6 Subspace Intervention       */
/* -------------------------------------------------------------------------- */
function renderDiagCh6(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Concept Schematic 6 &middot; Causal Mechanistic Interventions vs. Correlational Probing</div>
          <h4 class="concept-title">Surgical Mid-Flight Subspace Removal &amp; Donor–Recipient Interchange at Block 6</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 215" style="width:100%;height:auto;display:block;margin-top:6px;">
        <!-- Blocks 0..5 -->
        <rect x="20" y="64" width="165" height="86" rx="10" fill="var(--surface)" stroke="var(--ink)" stroke-width="1.6"/>
        <text x="102" y="102" font-size="12.5" font-weight="700" text-anchor="middle" fill="var(--ink)">Frozen Blocks 0–5</text>
        <text x="102" y="122" font-size="10.5" text-anchor="middle" fill="var(--muted)">256 spatial tokens &times; 384-D</text>

        <line x1="185" y1="107" x2="238" y2="107" stroke="var(--ink)" stroke-width="2.2"/>

        <!-- Surgical Block 6 decomposition -->
        <rect x="240" y="22" width="410" height="170" rx="12" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="2"/>
        <text x="445" y="45" font-size="12.5" font-weight="700" text-anchor="middle" fill="#1e4d7b">Block-6 Token Decomposition: z = P₁₆ z + (I − P₁₆) z</text>

        <rect x="264" y="62" width="172" height="52" rx="8" fill="var(--surface)" stroke="#1e4d7b" stroke-width="1.8"/>
        <text x="350" y="85" font-size="11.5" font-weight="700" text-anchor="middle" fill="#1e4d7b">Core-16: P₁₆ z</text>
        <text x="350" y="102" font-size="10" text-anchor="middle" fill="var(--ink-body)">Remove &rarr; AUC drops to 0.708</text>

        <rect x="454" y="62" width="172" height="52" rx="8" fill="var(--surface)" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="4,3"/>
        <text x="540" y="85" font-size="11.5" font-weight="700" text-anchor="middle" fill="var(--ink)">Residual-368: (I−P₁₆)z</text>
        <text x="540" y="102" font-size="10" text-anchor="middle" fill="var(--muted)">Remove &rarr; AUC stays 0.856</text>

        <rect x="256" y="126" width="378" height="50" rx="8" fill="var(--surface)" stroke="#186a46" stroke-width="1.6"/>
        <text x="445" y="148" font-size="11.5" font-weight="700" text-anchor="middle" fill="#186a46">Donor–Recipient Interchange: z'_A = (I − P_c) z_A + P_c z_B</text>
        <text x="445" y="164" font-size="9.6" text-anchor="middle" fill="var(--ink-body)">Transplants Donor galaxy B's target concept into Recipient A mid-computation</text>

        <line x1="650" y1="107" x2="704" y2="107" stroke="#1e4d7b" stroke-width="2.2"/>

        <!-- Blocks 7..10 + Readout -->
        <rect x="706" y="64" width="194" height="86" rx="10" fill="var(--surface)" stroke="var(--ink)" stroke-width="1.6"/>
        <text x="803" y="98" font-size="12.5" font-weight="700" text-anchor="middle" fill="var(--ink)">Frozen Blocks 7–10</text>
        <text x="803" y="116" font-size="10.5" text-anchor="middle" fill="var(--ink-body)">Tests if downstream circuit</text>
        <text x="803" y="131" font-size="10.5" text-anchor="middle" fill="var(--muted)">actually <tspan font-style="italic">uses</tspan> the subspace!</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 7: Block-to-Block Commutative Square & +32 px Displaced Galaxy     */
/* -------------------------------------------------------------------------- */
function renderDiagCh7(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Concept Schematic 7 &middot; Computational Commutation &amp; Spatial Falsification</div>
          <h4 class="concept-title">Testing If Two Networks Run Equivalent Layer Transformations — and Falsifying Object-Centric Attention</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 230" style="width:100%;height:auto;display:block;margin-top:6px;">
        <!-- LEFT: Commutative Diagram -->
        <rect x="16" y="14" width="465" height="200" rx="10" fill="var(--surface)" stroke="var(--line-strong)"/>
        <text x="248" y="38" font-size="12.5" font-weight="700" text-anchor="middle" fill="var(--ink)">A. Block-to-Block Computational Commutation Square</text>

        <rect x="52" y="58" width="130" height="44" rx="8" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="1.8"/>
        <text x="117" y="85" font-size="12" font-weight="700" text-anchor="middle" fill="#1e4d7b">LeJEPA z_ℓ</text>

        <rect x="308" y="58" width="136" height="44" rx="8" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="1.8"/>
        <text x="376" y="85" font-size="12" font-weight="700" text-anchor="middle" fill="#1e4d7b">LeJEPA F_A(z_ℓ)</text>

        <rect x="52" y="144" width="130" height="44" rx="8" fill="var(--emerald-bg)" stroke="#186a46" stroke-width="1.8"/>
        <text x="117" y="171" font-size="12" font-weight="700" text-anchor="middle" fill="#186a46">MoCo Q_ℓ z_ℓ</text>

        <rect x="308" y="144" width="136" height="44" rx="8" fill="var(--emerald-bg)" stroke="#186a46" stroke-width="1.8"/>
        <text x="376" y="171" font-size="12" font-weight="700" text-anchor="middle" fill="#186a46">Q_{ℓ+1}F_A &approx; F_B Q_ℓ</text>

        <!-- Arrows -->
        <line x1="182" y1="80" x2="304" y2="80" stroke="#1e4d7b" stroke-width="2.2"/>
        <text x="243" y="72" font-size="10.5" font-weight="600" text-anchor="middle" fill="#1e4d7b">Block F_A^ℓ</text>

        <line x1="117" y1="102" x2="117" y2="140" stroke="var(--ink)" stroke-width="2"/>
        <text x="98" y="126" font-size="10.5" font-weight="600" text-anchor="end" fill="var(--ink)">Align Q_ℓ</text>

        <line x1="376" y1="102" x2="376" y2="140" stroke="var(--ink)" stroke-width="2"/>
        <text x="394" y="126" font-size="10.5" font-weight="600" text-anchor="start" fill="var(--ink)">Align Q_{ℓ+1}</text>

        <line x1="182" y1="166" x2="304" y2="166" stroke="#186a46" stroke-width="2.2"/>
        <text x="243" y="182" font-size="10.5" font-weight="600" text-anchor="middle" fill="#186a46">Block F_B^ℓ</text>

        <text x="248" y="204" font-size="10.5" text-anchor="middle" fill="var(--ink-body)">Core-16 commutes (<tspan font-weight="700">cos 0.88–0.99</tspan>) &middot; Residual-368 diverges!</text>

        <!-- RIGHT: Displaced Galaxy Falsification -->
        <rect x="498" y="14" width="406" height="200" rx="10" fill="var(--surface)" stroke="var(--line-strong)"/>
        <text x="701" y="38" font-size="12.5" font-weight="700" text-anchor="middle" fill="var(--ink)">B. +32 px Displaced-Galaxy Falsification Test</text>

        <!-- Centred stamp -->
        <rect x="528" y="60" width="112" height="112" rx="8" fill="#141821" stroke="var(--line-strong)"/>
        <ellipse cx="584" cy="116" rx="28" ry="9" transform="rotate(-28 584 116)" fill="#e8dfc8"/>
        <rect x="564" y="96" width="40" height="40" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="3,2"/>
        <text x="584" y="188" font-size="10.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Centred Stamp</text>
        <text x="584" y="202" font-size="10" text-anchor="middle" fill="var(--muted)">Galaxy inside centre 4&times;4</text>

        <text x="668" y="120" font-size="14" font-weight="700" text-anchor="middle" fill="var(--muted)">+32 px &rarr;</text>

        <!-- Shifted stamp -->
        <rect x="698" y="60" width="112" height="112" rx="8" fill="#141821" stroke="var(--line-strong)"/>
        <ellipse cx="776" cy="136" rx="26" ry="8.5" transform="rotate(-28 776 136)" fill="#e8dfc8"/>
        <!-- LeJEPA fixed center box -->
        <rect x="734" y="96" width="40" height="40" fill="none" stroke="var(--warm)" stroke-width="1.8" stroke-dasharray="3,2"/>
        <!-- MoCo tracking circle -->
        <circle cx="776" cy="136" r="22" fill="none" stroke="#57c993" stroke-width="1.8"/>
        <text x="754" y="188" font-size="10.5" font-weight="600" text-anchor="middle" fill="var(--warm)">LeJEPA stares at centre (&alpha;=0.10)</text>
        <text x="754" y="202" font-size="10" text-anchor="middle" fill="#186a46">MoCo tracks galaxy (&alpha;=0.53, r=0.85)</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 8: Cross-Telescope Universality, Anomaly Engine & Shortcut Repair  */
/* -------------------------------------------------------------------------- */
function renderDiagCh8(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Concept Schematic 8 &middot; Cross-Telescope Universality, Artefact-Orthogonal Anomalies &amp; Architectural Repair</div>
          <h4 class="concept-title">Extending Plato's Key Across Telescopes, Filtering Telescope Artefacts Out of PCs 17–64, and Fixing the Positional Shortcut</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 228" style="width:100%;height:auto;display:block;margin-top:6px;">
        <!-- Panel A: Cross-Telescope Plato's Key -->
        <rect x="14" y="14" width="286" height="200" rx="10" fill="var(--surface)" stroke="#1e4d7b" stroke-width="1.6"/>
        <text x="157" y="38" font-size="12" font-weight="700" text-anchor="middle" fill="#1e4d7b">A. Cross-Telescope Plato's Key</text>
        <rect x="30" y="58" width="96" height="68" rx="7" fill="#141821" stroke="var(--line-strong)"/>
        <text x="78" y="88" font-size="10.5" font-weight="700" text-anchor="middle" fill="#e6dec8">SDSS 2.5m</text>
        <text x="78" y="104" font-size="9.5" text-anchor="middle" fill="#94a3b8">gri &middot; LeJEPA</text>
        <text x="157" y="96" font-size="12" font-weight="700" text-anchor="middle" fill="#1e4d7b">&harr; Q₁₆ &harr;</text>
        <rect x="188" y="58" width="96" height="68" rx="7" fill="#141821" stroke="#186a46" stroke-width="1.5"/>
        <text x="236" y="88" font-size="10.5" font-weight="700" text-anchor="middle" fill="#7ee2b8">DECaLS 4m</text>
        <text x="236" y="104" font-size="9.5" text-anchor="middle" fill="#94a3b8">grz &middot; Zoobot/DINO</text>
        <text x="157" y="156" font-size="10.5" text-anchor="middle" fill="var(--ink-body)">Different mirrors, PSFs &amp; filters</text>
        <text x="157" y="173" font-size="10" text-anchor="middle" fill="var(--muted)">16-D Procrustes aligns across surveys</text>
        <text x="157" y="191" font-size="10" font-weight="600" text-anchor="middle" fill="#1e4d7b">&Delta;z_depth tracks faint revealed arms</text>

        <!-- Panel B: Artefact-Orthogonal Anomaly Engine -->
        <rect x="316" y="14" width="288" height="200" rx="10" fill="var(--surface)" stroke="#186a46" stroke-width="1.6"/>
        <text x="460" y="38" font-size="12" font-weight="700" text-anchor="middle" fill="#186a46">B. Artefact-Orthogonal Discovery</text>
        <rect x="334" y="58" width="252" height="30" rx="6" fill="var(--stage)" stroke="var(--line-strong)"/>
        <text x="460" y="77" font-size="10.2" font-family="JetBrains Mono, monospace" text-anchor="middle" fill="var(--ink)">z_clean = (I &minus; P_core16 &minus; P_art6) z</text>
        <rect x="334" y="100" width="118" height="44" rx="6" fill="rgba(180,68,30,0.12)" stroke="var(--warm)"/>
        <text x="393" y="119" font-size="10" font-weight="700" text-anchor="middle" fill="var(--warm)">Remove P_art6</text>
        <text x="393" y="134" font-size="9.3" text-anchor="middle" fill="var(--muted)">Stars, ghosts, bleeds</text>
        <rect x="468" y="100" width="118" height="44" rx="6" fill="rgba(24,106,70,0.14)" stroke="#186a46"/>
        <text x="527" y="119" font-size="10" font-weight="700" text-anchor="middle" fill="#186a46">Score PCs 17–64</text>
        <text x="527" y="134" font-size="9.3" text-anchor="middle" fill="var(--muted)">Mergers, rings, arcs</text>
        <text x="460" y="173" font-size="10.5" text-anchor="middle" fill="var(--ink-body)">Eliminates star/ghost hijack of top</text>
        <text x="460" y="190" font-size="10" font-weight="600" text-anchor="middle" fill="#186a46">outliers using 0 human labels</text>

        <!-- Panel C: Fixing the +32 px Positional Shortcut -->
        <rect x="620" y="14" width="286" height="200" rx="10" fill="var(--surface)" stroke="#c86d3b" stroke-width="1.6"/>
        <text x="763" y="38" font-size="12" font-weight="700" text-anchor="middle" fill="#c86d3b">C. Fixing the Positional Shortcut</text>
        <rect x="636" y="58" width="254" height="42" rx="6" fill="rgba(180,68,30,0.10)" stroke="var(--warm)" stroke-dasharray="3,2"/>
        <text x="763" y="75" font-size="10" font-weight="700" text-anchor="middle" fill="var(--warm)">Old: patch_embed(x) &rarr; gather(idx)</text>
        <text x="763" y="90" font-size="9.3" text-anchor="middle" fill="var(--ink-body)">Galaxy always tagged with (6..9, 6..9) pos_embed!</text>
        <rect x="636" y="110" width="254" height="44" rx="6" fill="rgba(30,77,123,0.12)" stroke="#1e4d7b"/>
        <text x="763" y="128" font-size="10" font-weight="700" text-anchor="middle" fill="#1e4d7b">Fix: shift_px(x, &pm;56) &rarr; patch_embed</text>
        <text x="763" y="143" font-size="9.3" text-anchor="middle" fill="var(--ink-body)">Image-space shifted views + SIGReg + norm pool</text>
        <text x="763" y="175" font-size="10.5" text-anchor="middle" fill="var(--ink-body)">Restores off-centre tracking while</text>
        <text x="763" y="191" font-size="10" font-weight="600" text-anchor="middle" fill="#1e4d7b">preserving 0.0% Darcet sky registers</text>
      </svg>
    </div>
  `;
}
