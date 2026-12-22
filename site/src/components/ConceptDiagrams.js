/**
 * ConceptDiagrams.js — Clean paper-first inline SVG pedagogical diagrams.
 */

export function mountConceptDiagrams() {
  const mounts = [
    ['diagCh0Prologue', renderDiagCh0Prologue],
    ['diagCh1', renderDiagCh1],
    ['diagCh2', renderDiagCh2],
    ['diagCh2Wavelet', renderDiagCh2Wavelet],
    ['diagCh3', renderDiagCh3],
    ['diagCh3Projection', renderDiagCh3Projection],
    ['diagCh4', renderDiagCh4],
    ['diagCh4Strata', renderDiagCh4Strata],
    ['diagCh4Quotient', renderDiagCh4Quotient],
    ['diagCh5', renderDiagCh5],
    ['diagCh6', renderDiagCh6],
    ['diagCh6Assembly', renderDiagCh6Assembly],
    ['diagCh7', renderDiagCh7],
    ['diagCh8', renderDiagCh8],
    ['diagCh9', renderDiagCh9],
    ['diagCh10', renderDiagCh10],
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
/* PROLOGUE: Vote Decisiveness vs Supervised Coupling vs Frozen Read-Out Key  */
/* -------------------------------------------------------------------------- */
function renderDiagCh0Prologue(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">From v1 Supervised Vote-Fitting (2024) to v2 Frozen Measurement</div>
          <h4 class="concept-title">Why supervised classifiers inherit volunteer hesitation &mdash; and how relocating labels to a frozen read-out key separates sky physics from human ambiguity</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 198" style="width:100%;height:auto;display:block;margin-top:4px;">
        <!-- Left: Volunteer Vote Decisiveness Funnel -->
        <rect x="14" y="14" width="286" height="172" rx="8" fill="var(--stage)" stroke="var(--line-strong)"/>
        <text x="28" y="36" font-size="11.2" font-weight="700" fill="var(--ink)">1. Volunteer Vote Decisiveness (GZ2)</text>
        <text x="28" y="54" font-size="9.8" fill="var(--muted)">Median leading-answer share per question:</text>

        <text x="28" y="75" font-size="10.1" fill="var(--ink-body)">Edge-on disc</text>
        <rect x="116" y="65" width="136" height="11" rx="3" fill="#186a46"/>
        <text x="258" y="75" font-size="9.8" font-family="JetBrains Mono, monospace" font-weight="700" fill="#186a46">0.97</text>

        <text x="28" y="95" font-size="10.1" fill="var(--ink-body)">Stellar bar</text>
        <rect x="116" y="85" width="123" height="11" rx="3" fill="#186a46" opacity="0.88"/>
        <text x="258" y="95" font-size="9.8" font-family="JetBrains Mono, monospace" font-weight="700" fill="#186a46">0.88</text>

        <text x="28" y="115" font-size="10.1" fill="var(--ink-body)">Spiral arms</text>
        <rect x="116" y="105" width="116" height="11" rx="3" fill="#1e4d7b" opacity="0.88"/>
        <text x="258" y="115" font-size="9.8" font-family="JetBrains Mono, monospace" font-weight="700" fill="#1e4d7b">0.83</text>

        <text x="28" y="137" font-size="10.1" fill="var(--ink-body)">Bulge shape</text>
        <rect x="116" y="127" width="102" height="11" rx="3" fill="#b07d2b"/>
        <text x="258" y="137" font-size="9.8" font-family="JetBrains Mono, monospace" font-weight="700" fill="#b07d2b">0.73</text>

        <text x="28" y="157" font-size="10.1" fill="var(--ink-body)">Arm count</text>
        <rect x="116" y="147" width="89" height="11" rx="3" fill="var(--warm)" opacity="0.86"/>
        <text x="258" y="157" font-size="9.8" font-family="JetBrains Mono, monospace" font-weight="700" fill="var(--warm)">0.64</text>

        <text x="28" y="175" font-size="10.1" fill="var(--ink-body)">Arm winding</text>
        <rect x="116" y="165" width="82" height="11" rx="3" fill="var(--warm)"/>
        <text x="258" y="175" font-size="9.8" font-family="JetBrains Mono, monospace" font-weight="700" fill="var(--warm)">0.59</text>

        <!-- Middle: v1 Coupled Supervised Training -->
        <rect x="318" y="14" width="282" height="172" rx="8" fill="var(--warm-bg)" stroke="var(--warm)" stroke-width="1.4"/>
        <text x="332" y="36" font-size="11.2" font-weight="700" fill="var(--warm)">2. v1 Supervised Coupling (2024)</text>
        <text x="332" y="57" font-size="10.2" font-family="JetBrains Mono, monospace" fill="var(--ink)">Images &rarr; Encoder &rarr; BCE(0.5 votes)</text>
        <line x1="518" y1="64" x2="395" y2="64" stroke="var(--warm)" stroke-width="1.5" stroke-dasharray="3,2"/>
        <text x="332" y="80" font-size="9.8" fill="var(--warm)" font-weight="600">&larr; Noisy gradients reshape encoder weights</text>
        <text x="332" y="103" font-size="10.2" fill="var(--ink-body)">&bull; Couples seeing galaxies with fitting votes.</text>
        <text x="332" y="122" font-size="10.2" fill="var(--ink-body)">&bull; Binarised 0.5 threshold punishes 50/50</text>
        <text x="332" y="137" font-size="10.2" fill="var(--ink-body)">  branches &rarr; predicts all-zeros on Q4/Q8/Q9.</text>
        <text x="332" y="158" font-size="10.1" fill="var(--muted)">&bull; Cannot tell missing sky signal apart</text>
        <text x="332" y="173" font-size="10.1" fill="var(--muted)">  from discrete human label confusion.</text>

        <!-- Right: v2 Decoupled Label-Free Geometry -->
        <rect x="618" y="14" width="288" height="172" rx="8" fill="var(--emerald-bg)" stroke="#186a46" stroke-width="1.5"/>
        <text x="632" y="36" font-size="11.2" font-weight="700" fill="#186a46">3. v2 Galaxy-JEPA: Frozen Read-Out Key</text>
        <text x="632" y="57" font-size="10.2" font-family="JetBrains Mono, monospace" fill="var(--ink)">Stage 1: 809k FITS &rarr; Encoder [FROZEN]</text>
        <text x="632" y="75" font-size="10.2" font-family="JetBrains Mono, monospace" fill="#186a46">Stage 2: Frozen z &rarr; Linear Read-Out Key</text>
        <text x="632" y="101" font-size="10.2" fill="var(--ink-body)">&bull; Zero human votes ever touch the encoder.</text>
        <text x="632" y="120" font-size="10.2" fill="var(--ink-body)">&bull; Continuous winding, ovals &amp; bars survive</text>
        <text x="632" y="135" font-size="10.2" fill="var(--ink-body)">  as clean directions &amp; curved manifolds.</text>
        <text x="632" y="156" font-size="10.1" font-weight="600" fill="#186a46">&bull; Relocates label noise into an inspectable</text>
        <text x="632" y="171" font-size="10.1" font-weight="600" fill="#186a46">  measurement stage across 18 architectures.</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 1: Sky-Token Dilution & Four Self-Supervised Learning Families     */
/* -------------------------------------------------------------------------- */
function renderDiagCh1(el) {
  let activeFam = 'lejepa';
  const fams = {
    mae: {
      title: 'MAE (Masked Autoencoder)',
      tag: 'Pixel-space reconstruction',
      color: '#8b5fbf',
      eq: 'L = ‖ x_masked − Decoder(Encoder(x_vis)) ‖²',
      desc: 'Hides 75% of patches and grades a pixel decoder on reconstructing raw g, r, i pixel values. Because 83.6% of patches are empty night sky, ~79% of active encoder variance goes to background sky grain and star speckle.',
      skyBehaviour: 'Preserves sky noise across all 214 outer tokens, diluting the 42 central galaxy tokens five-to-one under global mean pooling.',
    },
    ijepa: {
      title: 'I-JEPA (Image-JEPA)',
      tag: 'Masked latent patch prediction',
      color: '#c86d3b',
      eq: 'L = ‖ Predictor(z_context) − sg(EMA(x_target)) ‖²',
      desc: 'Replaces pixel reconstruction with latent block prediction against an Exponential Moving Average teacher. Drops pixel speckle, yet predicting outer sky blocks from central context still leaves background variance on outer tokens.',
      skyBehaviour: 'Central galaxy patches are clean (0.819 AUC when masked to 1.5 R_petro), while unmasked global pooling drops to 0.768.',
    },
    moco: {
      title: 'MoCo-v3 (Momentum Contrastive)',
      tag: 'Instance discrimination (InfoNCE)',
      color: '#186a46',
      eq: 'L = −log [ exp(q · k⁺ / τ) / Σ_i exp(q · k_i / τ) ]',
      desc: 'Pulls two randomly cropped views of one galaxy together while pushing thousands of other galaxies apart. Contrastive repulsion suppresses uninformative sky while encouraging spatial object tracking across crops.',
      skyBehaviour: 'Suppresses sky grain well and tracks displaced galaxies across the frame (α = 0.53).',
    },
    lejepa: {
      title: 'LeJEPA (Multi-View + SIGReg)',
      tag: 'View invariance + spherical covariance regularisation',
      color: '#1e4d7b',
      eq: 'L = ‖ z(v₁) − z(v₂) ‖² + β · SIGReg(Cov(Z))',
      desc: 'Uses one shared encoder — no pixel decoder, no predictor head, no negative queue, and no momentum teacher. Rotated and cropped views of a galaxy map to the same point while SIGReg keeps batch covariance evenly conditioned.',
      skyBehaviour: 'Because independent photon sky noise never correlates across views, sky variance cancels out automatically (0.877 AUC natively).',
    },
  };

  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Token Geometry &amp; Pretraining Objectives</div>
          <h4 class="concept-title">How four self-supervised families handle 214 empty-sky patches around 42 galaxy patches</h4>
        </div>
        <div class="seg-group" id="d1Tabs">
          <button class="seg-btn" data-f="mae">MAE</button>
          <button class="seg-btn" data-f="ijepa">I-JEPA</button>
          <button class="seg-btn" data-f="moco">MoCo-v3</button>
          <button class="seg-btn active" data-f="lejepa">LeJEPA</button>
        </div>
      </div>

      <svg id="d1Svg" viewBox="0 0 920 236" style="width:100%;height:auto;display:block;margin-top:6px;"></svg>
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
        const y = 40 + r * 20;
        const fill = isGal
          ? f.color
          : activeFam === 'mae' || activeFam === 'ijepa'
            ? 'rgba(180,68,30,0.20)'
            : 'rgba(120,120,120,0.07)';
        const op = isGal ? 0.86 : 1;
        grid += `<rect x="${x}" y="${y}" width="18" height="18" rx="2" fill="${fill}" fill-opacity="${op}" stroke="var(--line-strong)" stroke-width="0.8"/>`;
      }
    }

    let arch = '';
    if (activeFam === 'mae') {
      arch = `
        <rect x="328" y="58" width="146" height="112" rx="9" fill="var(--surface)" stroke="#8b5fbf" stroke-width="1.8"/>
        <text x="401" y="104" font-size="13" font-weight="600" text-anchor="middle" fill="var(--ink)">ViT Encoder</text>
        <text x="401" y="124" font-size="11" text-anchor="middle" fill="var(--muted)">25% visible tokens</text>
        <line x1="474" y1="114" x2="532" y2="114" stroke="#8b5fbf" stroke-width="1.8" marker-end="url(#arr1p)"/>
        <rect x="538" y="58" width="146" height="112" rx="9" fill="var(--surface)" stroke="#8b5fbf" stroke-width="1.8" stroke-dasharray="5,3"/>
        <text x="611" y="104" font-size="13" font-weight="600" text-anchor="middle" fill="var(--ink)">Pixel Decoder</text>
        <text x="611" y="124" font-size="11" text-anchor="middle" fill="var(--muted)">Reconstructs g, r, i sky</text>
        <line x1="684" y1="114" x2="734" y2="114" stroke="#8b5fbf" stroke-width="1.8" marker-end="url(#arr1p)"/>
        <rect x="740" y="68" width="154" height="92" rx="9" fill="var(--warm-bg)" stroke="var(--warm)" stroke-width="1.4"/>
        <text x="817" y="103" font-size="12" font-weight="600" text-anchor="middle" fill="var(--warm)">78.9% Noise Span</text>
        <text x="817" y="122" font-size="11" text-anchor="middle" fill="var(--ink-body)">21.1% Morphology Span</text>
        <text x="817" y="140" font-size="10.5" text-anchor="middle" fill="var(--muted)">Sky dilutes mean pool</text>
      `;
    } else if (activeFam === 'ijepa') {
      arch = `
        <rect x="328" y="42" width="146" height="60" rx="8" fill="var(--surface)" stroke="#c86d3b" stroke-width="1.8"/>
        <text x="401" y="69" font-size="12.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Context Encoder</text>
        <text x="401" y="87" font-size="10.5" text-anchor="middle" fill="var(--muted)">+ Latent predictor</text>
        <rect x="328" y="126" width="146" height="60" rx="8" fill="var(--surface)" stroke="var(--muted)" stroke-width="1.4" stroke-dasharray="4,3"/>
        <text x="401" y="153" font-size="12.5" font-weight="600" text-anchor="middle" fill="var(--ink)">EMA Teacher</text>
        <text x="401" y="171" font-size="10.5" text-anchor="middle" fill="var(--muted)">Stop-grad target blocks</text>
        <line x1="474" y1="72" x2="562" y2="108" stroke="#c86d3b" stroke-width="1.8" marker-end="url(#arr1o)"/>
        <line x1="474" y1="156" x2="562" y2="120" stroke="var(--muted)" stroke-width="1.6" stroke-dasharray="4,3" marker-end="url(#arr1)"/>
        <rect x="568" y="78" width="136" height="72" rx="8" fill="var(--surface)" stroke="#c86d3b" stroke-width="1.8"/>
        <text x="636" y="110" font-size="12" font-weight="600" text-anchor="middle" fill="var(--ink)">Latent L2 Loss</text>
        <text x="636" y="128" font-size="10.5" text-anchor="middle" fill="var(--muted)">On masked blocks</text>
        <line x1="704" y1="114" x2="734" y2="114" stroke="#c86d3b" stroke-width="1.8" marker-end="url(#arr1o)"/>
        <rect x="740" y="68" width="154" height="92" rx="9" fill="var(--stage)" stroke="#c86d3b" stroke-width="1.4"/>
        <text x="817" y="103" font-size="12" font-weight="600" text-anchor="middle" fill="#c86d3b">33.4% Morph Span</text>
        <text x="817" y="122" font-size="11" text-anchor="middle" fill="var(--ink-body)">Needs 1.5 R<tspan dy="3" font-size="8">petro</tspan><tspan dy="-3"> mask</tspan></text>
        <text x="817" y="140" font-size="10.5" text-anchor="middle" fill="var(--muted)">0.768 &rarr; 0.819 AUC</text>
      `;
    } else if (activeFam === 'moco') {
      arch = `
        <rect x="328" y="42" width="146" height="60" rx="8" fill="var(--surface)" stroke="#186a46" stroke-width="1.8"/>
        <text x="401" y="69" font-size="12.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Query ViT (v<tspan dy="3" font-size="8.5">1</tspan><tspan dy="-3">)</tspan></text>
        <text x="401" y="87" font-size="10.5" text-anchor="middle" fill="var(--muted)">Random crop + rotation</text>
        <rect x="328" y="126" width="146" height="60" rx="8" fill="var(--surface)" stroke="#186a46" stroke-width="1.4" stroke-dasharray="4,3"/>
        <text x="401" y="153" font-size="12.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Momentum Key (v<tspan dy="3" font-size="8.5">2</tspan><tspan dy="-3">)</tspan></text>
        <text x="401" y="171" font-size="10.5" text-anchor="middle" fill="var(--muted)">EMA key encoder</text>
        <line x1="474" y1="72" x2="552" y2="108" stroke="#186a46" stroke-width="1.8" marker-end="url(#arr1g)"/>
        <line x1="474" y1="156" x2="552" y2="120" stroke="#186a46" stroke-width="1.6" marker-end="url(#arr1g)"/>
        <rect x="558" y="74" width="148" height="80" rx="8" fill="var(--emerald-bg)" stroke="#186a46" stroke-width="1.8"/>
        <text x="632" y="106" font-size="12" font-weight="600" text-anchor="middle" fill="#186a46">InfoNCE Contrast</text>
        <text x="632" y="124" font-size="10.5" text-anchor="middle" fill="var(--ink-body)">Pull v<tspan dy="3" font-size="8">1</tspan><tspan dy="-3">, v</tspan><tspan dy="3" font-size="8">2</tspan><tspan dy="-3"> &middot; Push N−1</tspan></text>
        <text x="632" y="140" font-size="10" text-anchor="middle" fill="var(--muted)">Tracks shifted galaxies</text>
        <line x1="706" y1="114" x2="734" y2="114" stroke="#186a46" stroke-width="1.8" marker-end="url(#arr1g)"/>
        <rect x="740" y="68" width="154" height="92" rx="9" fill="var(--emerald-bg)" stroke="#186a46" stroke-width="1.4"/>
        <text x="817" y="103" font-size="12" font-weight="600" text-anchor="middle" fill="#186a46">51.2% Morph Span</text>
        <text x="817" y="122" font-size="11" text-anchor="middle" fill="var(--ink-body)">Tracks object (&alpha; = 0.53)</text>
        <text x="817" y="140" font-size="10.5" text-anchor="middle" fill="var(--muted)">0.858 AUC natively</text>
      `;
    } else {
      arch = `
        <rect x="328" y="42" width="150" height="60" rx="8" fill="var(--surface)" stroke="#1e4d7b" stroke-width="2"/>
        <text x="403" y="69" font-size="12.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Shared ViT (View 1)</text>
        <text x="403" y="87" font-size="10.5" text-anchor="middle" fill="var(--muted)">No EMA &middot; No predictor</text>
        <rect x="328" y="126" width="150" height="60" rx="8" fill="var(--surface)" stroke="#1e4d7b" stroke-width="2"/>
        <text x="403" y="153" font-size="12.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Shared ViT (View 2)</text>
        <text x="403" y="171" font-size="10.5" text-anchor="middle" fill="var(--muted)">Rotated + multi-crop</text>
        <line x1="478" y1="72" x2="552" y2="106" stroke="#1e4d7b" stroke-width="2" marker-end="url(#arr1b)"/>
        <line x1="478" y1="156" x2="552" y2="122" stroke="#1e4d7b" stroke-width="2" marker-end="url(#arr1b)"/>
        <rect x="558" y="66" width="148" height="96" rx="9" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="2"/>
        <text x="632" y="98" font-size="12.5" font-weight="600" text-anchor="middle" fill="#1e4d7b">View Invariance</text>
        <text x="632" y="117" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--ink)">+ SIGReg Covariance</text>
        <text x="632" y="137" font-size="10" text-anchor="middle" fill="var(--muted)">Isotropic conditioning</text>
        <text x="632" y="151" font-size="10" text-anchor="middle" fill="var(--muted)">without negatives</text>
        <line x1="706" y1="114" x2="734" y2="114" stroke="#1e4d7b" stroke-width="2" marker-end="url(#arr1b)"/>
        <rect x="740" y="68" width="154" height="92" rx="9" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="1.8"/>
        <text x="817" y="103" font-size="12.5" font-weight="600" text-anchor="middle" fill="#1e4d7b">60.6% Morph Span</text>
        <text x="817" y="122" font-size="11" text-anchor="middle" fill="var(--ink)">0.877 AUC (0 labels)</text>
        <text x="817" y="140" font-size="10.5" text-anchor="middle" fill="var(--muted)">Sky noise self-cancels</text>
      `;
    }

    svg.innerHTML = `
      <defs>
        <marker id="arr1" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="var(--muted)"/></marker>
        <marker id="arr1b" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#1e4d7b"/></marker>
        <marker id="arr1p" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#8b5fbf"/></marker>
        <marker id="arr1o" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#c86d3b"/></marker>
        <marker id="arr1g" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#186a46"/></marker>
      </defs>
      <text x="116" y="25" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--ink)">256&times;256 Stamp &rarr; 16&times;16 Grid</text>
      ${grid}
      <circle cx="116" cy="120" r="39" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="4,3"/>
      <text x="116" y="218" font-size="11" text-anchor="middle" fill="var(--ink-body)"><tspan font-weight="600">42</tspan> galaxy &middot; <tspan font-weight="600" fill="var(--warm)">214 (83.6%)</tspan> sky</text>
      <line x1="212" y1="114" x2="316" y2="114" stroke="var(--muted)" stroke-width="1.8" marker-end="url(#arr1)"/>
      <text x="264" y="103" font-size="10.5" text-anchor="middle" fill="var(--muted)">256 patches</text>
      ${arch}
    `;

    foot.innerHTML = `
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:3px;">
        <strong style="color:${f.color};">${f.title} &mdash; ${f.tag}</strong>
        <code style="font-size:11px;">${f.eq}</code>
      </div>
      <div>${f.desc} <strong style="color:var(--ink);">On empty sky:</strong> ${f.skyBehaviour}</div>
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
          <div class="concept-kicker">Variance Allocation &amp; Deeper-Telescope Ground Truth</div>
          <h4 class="concept-title">Why aligning active variance with galaxy shape cuts human label budgets fortyfold</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 220" style="width:100%;height:auto;display:block;margin-top:4px;">
        <!-- Hairline column dividers (paper-first, no double boxes) -->
        <line x1="304" y1="18" x2="304" y2="204" stroke="var(--line)"/>
        <line x1="616" y1="18" x2="616" y2="204" stroke="var(--line)"/>

        <!-- Panel A -->
        <text x="152" y="34" font-size="12.5" font-weight="600" text-anchor="middle" fill="#8b5fbf">A. Sky-Dominated Cloud (MAE: 21.1%)</text>
        <circle cx="152" cy="110" r="54" fill="rgba(139,95,191,0.09)" stroke="#8b5fbf" stroke-width="1.5" stroke-dasharray="4,3"/>
        <ellipse cx="152" cy="110" rx="52" ry="13" transform="rotate(-22 152 110)" fill="rgba(139,95,191,0.24)" stroke="#8b5fbf" stroke-width="1.8"/>
        <text x="152" y="184" font-size="11" text-anchor="middle" fill="var(--ink-body)">79% of active directions encode sky speckle</text>
        <text x="152" y="200" font-size="10.5" text-anchor="middle" fill="var(--muted)">Needs ~12,800 labels to project out noise</text>

        <!-- Panel B -->
        <text x="460" y="34" font-size="12.5" font-weight="600" text-anchor="middle" fill="#1e4d7b">B. Physics-Aligned Manifold (LeJEPA: 60.6%)</text>
        <ellipse cx="460" cy="110" rx="74" ry="18" transform="rotate(-18 460 110)" fill="rgba(30,77,123,0.18)" stroke="#1e4d7b" stroke-width="2.2"/>
        <line x1="388" y1="133" x2="532" y2="87" stroke="var(--warm)" stroke-width="2"/>
        <circle cx="515" cy="92" r="3.8" fill="var(--warm)"/>
        <text x="492" y="76" font-size="10.5" font-weight="600" fill="var(--warm)">Read-out key w</text>
        <text x="460" y="184" font-size="11" text-anchor="middle" fill="var(--ink-body)">Active variance already tracks morphology</text>
        <text x="460" y="200" font-size="10.5" text-anchor="middle" fill="var(--muted)">310 labels (40&times; fewer) orient the key</text>

        <!-- Panel C -->
        <text x="768" y="34" font-size="12.5" font-weight="600" text-anchor="middle" fill="#186a46">C. Deeper Blanco 4-m Referee</text>
        <circle cx="706" cy="108" r="33" fill="#141720"/>
        <circle cx="706" cy="108" r="10.5" fill="#e6dec8" fill-opacity="0.86"/>
        <circle cx="706" cy="108" r="23" fill="none" stroke="#e6dec8" stroke-opacity="0.20" stroke-width="3.6" stroke-dasharray="6,6"/>
        <text x="706" y="158" font-size="10.5" font-weight="600" text-anchor="middle" fill="var(--ink)">SDSS 2.5m (54s)</text>
        <text x="706" y="172" font-size="10" text-anchor="middle" fill="var(--muted)">Volunteers split 50/50</text>
        <text x="768" y="112" font-size="15" font-weight="600" text-anchor="middle" fill="var(--muted)">&rarr;</text>
        <circle cx="830" cy="108" r="33" fill="#141720"/>
        <circle cx="830" cy="108" r="10.5" fill="#f3ebd3"/>
        <path d="M830,86 C848,86 856,104 846,122 C838,134 820,136 810,126" fill="none" stroke="#73b7f7" stroke-width="3" stroke-linecap="round"/>
        <path d="M830,130 C812,130 804,112 814,94 C822,82 840,80 850,90" fill="none" stroke="#73b7f7" stroke-width="3" stroke-linecap="round"/>
        <text x="830" y="158" font-size="10.5" font-weight="600" text-anchor="middle" fill="#186a46">DECaLS 4m</text>
        <text x="830" y="172" font-size="10" text-anchor="middle" fill="var(--muted)">Faint spiral resolved</text>
        <text x="768" y="200" font-size="10.5" text-anchor="middle" fill="var(--ink-body)">LeJEPA predicts 4-m truth at <tspan font-weight="600">0.84 AUC</tspan></text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 3: Direction Geometry (Lines, Arcs, Slabs & Haufe Tilt)            */
/* -------------------------------------------------------------------------- */
function renderDiagCh3(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Shapes of Morphological Concepts</div>
          <h4 class="concept-title">Straight 1-D rulers, curved conditional branches, middle slabs, and tilted Haufe paths</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 212" style="width:100%;height:auto;display:block;margin-top:4px;">
        <line x1="230" y1="16" x2="230" y2="198" stroke="var(--line)"/>
        <line x1="460" y1="16" x2="460" y2="198" stroke="var(--line)"/>
        <line x1="690" y1="16" x2="690" y2="198" stroke="var(--line)"/>

        <!-- 1. Straight 1D Axis -->
        <text x="115" y="32" font-size="12" font-weight="600" text-anchor="middle" fill="#1e4d7b">1. Straight 1-D Ruler</text>
        <text x="115" y="48" font-size="10.5" text-anchor="middle" fill="var(--muted)">Straightness = ‖c<tspan dy="3" font-size="8">7</tspan><tspan dy="-3"> &minus; c</tspan><tspan dy="3" font-size="8">1</tspan><tspan dy="-3">‖ / &Sigma;‖&Delta;c‖ &approx; 0.86</tspan></text>
        <line x1="38" y1="138" x2="192" y2="80" stroke="#1e4d7b" stroke-width="2.6"/>
        ${[0, 1, 2, 3, 4, 5, 6]
          .map((i) => `<circle cx="${38 + i * 25.6}" cy="${138 - i * 9.6}" r="4.2" fill="#1e4d7b"/>`)
          .join('')}
        <text x="115" y="172" font-size="11" text-anchor="middle" fill="var(--ink-body)">Disc tilt, Smooth &rarr; Featured</text>
        <text x="115" y="188" font-size="10" text-anchor="middle" fill="var(--muted)">Single linear vector reads it cleanly</text>

        <!-- 2. Curved Arc / Conditional Branch -->
        <text x="345" y="32" font-size="12" font-weight="600" text-anchor="middle" fill="#186a46">2. Curved Conditional Branch</text>
        <text x="345" y="48" font-size="10.5" text-anchor="middle" fill="var(--muted)">Straightness &approx; 0.55&ndash;0.70</text>
        <path d="M268,140 Q345,58 422,130" fill="none" stroke="#186a46" stroke-width="2.6"/>
        <line x1="268" y1="140" x2="422" y2="130" stroke="var(--muted)" stroke-width="1.2" stroke-dasharray="4,3"/>
        <text x="345" y="172" font-size="11" text-anchor="middle" fill="var(--ink-body)">Spiral winding &amp; bars (in SSL)</text>
        <text x="345" y="188" font-size="10" text-anchor="middle" fill="var(--muted)">Defined inside face-on discs</text>

        <!-- 3. Middle Slab -->
        <text x="575" y="32" font-size="12" font-weight="600" text-anchor="middle" fill="#c86d3b">3. Bounded Middle Slab</text>
        <text x="575" y="48" font-size="10.5" text-anchor="middle" fill="var(--muted)">a &lt; w &middot; z &lt; b between two poles</text>
        <rect x="539" y="72" width="72" height="72" fill="rgba(200,109,59,0.16)" stroke="#c86d3b" stroke-dasharray="3,2"/>
        <line x1="492" y1="108" x2="658" y2="108" stroke="var(--ink)" stroke-width="1.8"/>
        <circle cx="508" cy="108" r="4.2" fill="var(--muted)"/>
        <circle cx="575" cy="108" r="5.2" fill="#c86d3b"/>
        <circle cx="642" cy="108" r="4.2" fill="var(--muted)"/>
        <text x="575" y="172" font-size="11" text-anchor="middle" fill="var(--ink-body)">"In-between oval" / "Medium winding"</text>
        <text x="575" y="188" font-size="10" text-anchor="middle" fill="var(--muted)">A slice along one continuous axis</text>

        <!-- 4. Haufe Walk Tilt -->
        <rect x="704" y="12" width="204" height="188" rx="8" fill="#f1ece1" stroke="rgba(29,27,25,0.16)"/>
        <text x="806" y="32" font-size="12" font-weight="600" text-anchor="middle" fill="#1d1b19">4. Haufe Walk (&Sigma;w) Tilt</text>
        <text x="806" y="48" font-size="10.5" text-anchor="middle" fill="#524d44">Slope reflects physical co-variation</text>
        <line x1="730" y1="142" x2="880" y2="142" stroke="#8c8577" stroke-width="1.1"/>
        <line x1="744" y1="70" x2="744" y2="154" stroke="#8c8577" stroke-width="1.1"/>
        <line x1="734" y1="134" x2="872" y2="82" stroke="#9e1b12" stroke-width="2.4" stroke-dasharray="5,3"/>
        <circle cx="804" cy="108" r="4.6" fill="none" stroke="#9e1b12" stroke-width="1.8"/>
        <text x="806" y="172" font-size="11" text-anchor="middle" fill="#1d1b19">Natural path along &Sigma;w tilts Y</text>
        <text x="806" y="188" font-size="10" text-anchor="middle" fill="#524d44">Stays inside the real galaxy cloud</text>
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
          <div class="concept-kicker">Zero-Label Cross-Model Rotation ("Plato's Key")</div>
          <h4 class="concept-title">Why keeping 16 principal axes aligns independent models cleanly — while 368 quiet tail axes twist the rotation</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 204" style="width:100%;height:auto;display:block;margin-top:4px;">
        <defs>
          <marker id="arr4b" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#1e4d7b"/></marker>
          <marker id="arr4g" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#186a46"/></marker>
        </defs>

        <!-- Model A -->
        <rect x="16" y="18" width="246" height="166" rx="9" fill="var(--surface)" stroke="var(--line-strong)"/>
        <text x="139" y="42" font-size="12.5" font-weight="600" text-anchor="middle" fill="#1e4d7b">Model A: LeJEPA (0 Labels)</text>
        <ellipse cx="139" cy="104" rx="66" ry="20" transform="rotate(-25 139 104)" fill="rgba(30,77,123,0.16)" stroke="#1e4d7b" stroke-width="2"/>
        <text x="139" y="156" font-size="11" text-anchor="middle" fill="var(--ink-body)">Top 16 PCs hold <tspan font-weight="600">96.5%</tspan> of variance</text>
        <text x="139" y="172" font-size="10" text-anchor="middle" fill="var(--muted)">Tail 368 PCs hold 3.5% residual jitter</text>

        <line x1="262" y1="102" x2="324" y2="102" stroke="#1e4d7b" stroke-width="2" marker-end="url(#arr4b)"/>

        <!-- Rank-k rotation -->
        <rect x="330" y="18" width="260" height="166" rx="9" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="1.6"/>
        <text x="460" y="42" font-size="12.5" font-weight="600" text-anchor="middle" fill="#1e4d7b">Unlabelled Orthogonal Rotation Q</text>
        <text x="460" y="68" font-size="11.5" text-anchor="middle" fill="var(--ink)">min <tspan font-size="9" dy="3">Q&#7488;Q=I</tspan><tspan dy="-3"> ‖ Z</tspan><tspan dy="3" font-size="8.5">A</tspan><tspan dy="-3">U</tspan><tspan dy="3" font-size="8.5">k</tspan><tspan dy="-3">Q &minus; Z</tspan><tspan dy="3" font-size="8.5">B</tspan><tspan dy="-3">V</tspan><tspan dy="3" font-size="8.5">k</tspan><tspan dy="-3"> ‖</tspan><tspan dy="3" font-size="8.5">F</tspan></text>
        <text x="460" y="102" font-size="11.5" font-weight="600" text-anchor="middle" fill="#186a46">Rank k = 12&ndash;16 &rarr; 0.955 AUC</text>
        <text x="460" y="122" font-size="11" text-anchor="middle" fill="var(--warm)">Full k = 384 &rarr; 0.822 AUC (fits tail noise)</text>
        <text x="460" y="156" font-size="10.5" text-anchor="middle" fill="var(--ink-body)">Locks in with 256&ndash;512 unlabelled anchors</text>
        <text x="460" y="172" font-size="10" text-anchor="middle" fill="var(--muted)">Zero human labels used in alignment</text>

        <line x1="590" y1="102" x2="652" y2="102" stroke="#186a46" stroke-width="2" marker-end="url(#arr4g)"/>

        <!-- Model B -->
        <rect x="658" y="18" width="246" height="166" rx="9" fill="var(--surface)" stroke="var(--line-strong)"/>
        <text x="781" y="42" font-size="12.5" font-weight="600" text-anchor="middle" fill="#186a46">Model B: Supervised Zoobot</text>
        <ellipse cx="781" cy="104" rx="66" ry="20" transform="rotate(19 781 104)" fill="rgba(24,106,70,0.16)" stroke="#186a46" stroke-width="2"/>
        <line x1="720" y1="84" x2="842" y2="124" stroke="var(--warm)" stroke-width="1.8"/>
        <text x="781" y="156" font-size="11" text-anchor="middle" fill="var(--ink-body)">Frozen Zoobot classifiers</text>
        <text x="781" y="172" font-size="10" text-anchor="middle" fill="var(--muted)">Read rotated LeJEPA vectors directly</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 5: Resolved Radial Firing Wheels + 16-D Variance Pancake           */
/* -------------------------------------------------------------------------- */
function renderDiagCh5(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Low-Rank Geometry &amp; Single-Neuron Cleanliness</div>
          <h4 class="concept-title">Why any random slice through a 16-D variance pancake looks clean — until whitening inflates the 368 quiet axes</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 256" style="width:100%;height:auto;display:block;margin-top:4px;">
        <defs>
          <marker id="arr5" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="var(--muted)"/></marker>
        </defs>
        <line x1="472" y1="14" x2="472" y2="244" stroke="var(--line)"/>

        <!-- LEFT: Resolved Physical + FITS-Pixel Radial Wheel -->
        <text x="234" y="30" font-size="12.5" font-weight="600" text-anchor="middle" fill="var(--ink)">A. Resolved Radial Firing Map (99.1% Physical &amp; Pixel Geometry)</text>

        <circle cx="122" cy="144" r="84" fill="var(--bg)" stroke="var(--line-strong)" stroke-width="1.2"/>
        <circle cx="122" cy="144" r="63" fill="none" stroke="var(--line-strong)" stroke-dasharray="3,3"/>
        <circle cx="122" cy="144" r="42" fill="none" stroke="var(--line-strong)" stroke-dasharray="3,3"/>
        <circle cx="122" cy="144" r="22" fill="rgba(140,45,25,0.16)" stroke="#8c2d19" stroke-width="1.4"/>

        <!-- Wedges leaving clean 12-o'clock label corridor -->
        <path d="M122,144 L132,61 A84,84 0 0,1 199,110 Z" fill="rgba(140,45,25,0.22)"/>
        <path d="M122,144 L199,110 A84,84 0 0,1 190,193 Z" fill="rgba(200,109,59,0.22)"/>
        <path d="M122,144 L190,193 A84,84 0 0,1 98,224 Z" fill="rgba(30,77,123,0.20)"/>
        <path d="M122,144 L98,224 A84,84 0 0,1 41,164 Z" fill="rgba(47,133,90,0.22)"/>
        <path d="M122,144 L41,164 A84,84 0 0,1 110,61 Z" fill="rgba(124,82,149,0.22)"/>

        <!-- Solid dark bullseye + vertical 12-o'clock ring labels -->
        <circle cx="122" cy="144" r="11" fill="#8c2d19"/>
        <text x="122" y="147" font-size="7.5" font-weight="700" text-anchor="middle" fill="#fff">MAX</text>
        <text x="122" y="119" font-size="8" text-anchor="middle" fill="var(--ink)">50%</text>
        <text x="122" y="99" font-size="8" text-anchor="middle" fill="var(--muted)">20%</text>
        <text x="122" y="77" font-size="8" text-anchor="middle" fill="var(--muted)">5%</text>

        <!-- Right-side callouts (strictly < x=464) -->
        <text x="224" y="68" font-size="11" font-weight="600" fill="#8c2d19">Centre (50&ndash;100% of max)</text>
        <text x="224" y="83" font-size="10.2" fill="var(--muted)">Strict shape prototype (e.g. b/a &lt; 0.26 needle)</text>

        <text x="224" y="109" font-size="11" font-weight="600" fill="#1e4d7b">Middle rings (5&ndash;50% of max)</text>
        <text x="224" y="124" font-size="10.2" fill="var(--muted)">Smooth continuum from spindles to mild ovals</text>

        <text x="224" y="150" font-size="11" font-weight="600" fill="#2f855a">FITS-pixel resolution (99.1%)</text>
        <text x="224" y="165" font-size="10.2" fill="var(--muted)">Inner pixel bars &amp; two-source companion dipoles</text>
        <text x="224" y="179" font-size="10.2" fill="var(--muted)">missed by single-ellipse catalogue fits</text>

        <text x="220" y="205" font-size="11" font-weight="600" fill="#7c5295">Below 5% = Core-16 cancellation</text>
        <text x="220" y="220" font-size="9.8" fill="var(--muted)">Opposing Core-16 traits cancel (&lt;0.8% noise)</text>

        <!-- RIGHT: 16-D Pancake vs Whitened Sphere -->
        <text x="696" y="30" font-size="12.5" font-weight="600" text-anchor="middle" fill="var(--ink)">B. Native &amp; Random Axes (r = 0.998) vs. Whitened Space</text>

        <ellipse cx="586" cy="122" rx="82" ry="17" transform="rotate(-14 586 122)" fill="rgba(30,77,123,0.20)" stroke="#1e4d7b" stroke-width="2"/>
        <line x1="532" y1="168" x2="640" y2="76" stroke="var(--warm)" stroke-width="2" stroke-dasharray="5,3"/>
        <text x="606" y="70" font-size="10.5" font-weight="600" fill="var(--warm)">Any random vector w</text>
        <text x="586" y="184" font-size="11" font-weight="600" text-anchor="middle" fill="#1e4d7b">Raw 16-D Pancake (96.5% var)</text>
        <text x="586" y="200" font-size="10" text-anchor="middle" fill="var(--muted)">Signal power ~660&times; per core axis</text>
        <text x="586" y="216" font-size="10.5" font-weight="600" text-anchor="middle" fill="#186a46">87.4% native &middot; 88.3% random</text>

        <line x1="684" y1="122" x2="730" y2="122" stroke="var(--muted)" stroke-width="1.8" marker-end="url(#arr5)"/>
        <text x="707" y="111" font-size="9.5" text-anchor="middle" fill="var(--muted)">whiten</text>

        <circle cx="812" cy="122" r="48" fill="rgba(180,68,30,0.12)" stroke="var(--warm)" stroke-width="1.6" stroke-dasharray="4,3"/>
        <line x1="772" y1="158" x2="852" y2="86" stroke="var(--warm)" stroke-width="2"/>
        <text x="812" y="184" font-size="11" font-weight="600" text-anchor="middle" fill="var(--warm)">Whitened (&Sigma; = I<tspan dy="3" font-size="8">384</tspan><tspan dy="-3">)</tspan></text>
        <text x="812" y="200" font-size="10" text-anchor="middle" fill="var(--muted)">368 tail axes inflated to unit var</text>
        <text x="812" y="216" font-size="10.5" font-weight="600" text-anchor="middle" fill="var(--warm)">0.8% clean single units</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 6: Surgical Block-6 Subspace Intervention                          */
/* -------------------------------------------------------------------------- */
function renderDiagCh6(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Mid-Layer Causal Surgery</div>
          <h4 class="concept-title">Opening the transformer at Block 6 to test whether frozen Blocks 7&ndash;10 actually compute through the 16-D core</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 198" style="width:100%;height:auto;display:block;margin-top:4px;">
        <defs>
          <marker id="arr6" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="var(--ink)"/></marker>
          <marker id="arr6b" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#1e4d7b"/></marker>
        </defs>

        <rect x="18" y="56" width="166" height="84" rx="9" fill="var(--surface)" stroke="var(--line-strong)" stroke-width="1.5"/>
        <text x="101" y="93" font-size="12.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Frozen Blocks 0&ndash;5</text>
        <text x="101" y="113" font-size="10.5" text-anchor="middle" fill="var(--muted)">256 spatial tokens &times; 384-D</text>

        <line x1="184" y1="98" x2="234" y2="98" stroke="var(--ink)" stroke-width="1.8" marker-end="url(#arr6)"/>

        <rect x="240" y="16" width="412" height="164" rx="10" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="1.6"/>
        <text x="446" y="39" font-size="12" font-weight="600" text-anchor="middle" fill="#1e4d7b">Block-6 Decomposition: z = P<tspan dy="3" font-size="8.5">16</tspan><tspan dy="-3">z + (I &minus; P</tspan><tspan dy="3" font-size="8.5">16</tspan><tspan dy="-3">)z</tspan></text>

        <rect x="262" y="54" width="176" height="50" rx="7" fill="var(--surface)" stroke="#1e4d7b" stroke-width="1.5"/>
        <text x="350" y="76" font-size="11.5" font-weight="600" text-anchor="middle" fill="#1e4d7b">Core-16: P<tspan dy="3" font-size="8.5">16</tspan><tspan dy="-3">z</tspan></text>
        <text x="350" y="93" font-size="10" text-anchor="middle" fill="var(--ink-body)">Erase &rarr; AUC drops to 0.708</text>

        <rect x="454" y="54" width="176" height="50" rx="7" fill="var(--surface)" stroke="var(--line-strong)" stroke-dasharray="4,3"/>
        <text x="542" y="76" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Residual-368: (I &minus; P<tspan dy="3" font-size="8.5">16</tspan><tspan dy="-3">)z</tspan></text>
        <text x="542" y="93" font-size="10" text-anchor="middle" fill="var(--muted)">Erase &rarr; AUC holds at 0.856</text>

        <rect x="262" y="116" width="368" height="48" rx="7" fill="var(--surface)" stroke="#186a46" stroke-width="1.4"/>
        <text x="446" y="137" font-size="11.5" font-weight="600" text-anchor="middle" fill="#186a46">Donor Swap: z&prime;<tspan dy="3" font-size="8.5">A</tspan><tspan dy="-3"> = (I &minus; P</tspan><tspan dy="3" font-size="8.5">c</tspan><tspan dy="-3">)z</tspan><tspan dy="3" font-size="8.5">A</tspan><tspan dy="-3"> + P</tspan><tspan dy="3" font-size="8.5">c</tspan><tspan dy="-3">z</tspan><tspan dy="3" font-size="8.5">B</tspan></text>
        <text x="446" y="153" font-size="9.8" text-anchor="middle" fill="var(--muted)">Transplants Donor B&rsquo;s physical concept into Recipient A mid-flight</text>

        <line x1="652" y1="98" x2="702" y2="98" stroke="#1e4d7b" stroke-width="1.8" marker-end="url(#arr6b)"/>

        <rect x="708" y="56" width="194" height="84" rx="9" fill="var(--surface)" stroke="var(--line-strong)" stroke-width="1.5"/>
        <text x="805" y="90" font-size="12.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Frozen Blocks 7&ndash;10</text>
        <text x="805" y="109" font-size="10.5" text-anchor="middle" fill="var(--muted)">Tests causal reliance of</text>
        <text x="805" y="124" font-size="10.5" text-anchor="middle" fill="var(--muted)">downstream computation</text>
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
          <div class="concept-kicker">Step-by-Step Commutation &amp; Off-Centre Stress Test</div>
          <h4 class="concept-title">Testing whether two encoders execute equivalent block updates — and sliding galaxies 32 pixels aside</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 218" style="width:100%;height:auto;display:block;margin-top:4px;">
        <defs>
          <marker id="arr7b" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#1e4d7b"/></marker>
          <marker id="arr7g" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="#186a46"/></marker>
          <marker id="arr7k" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="var(--ink)"/></marker>
        </defs>
        <line x1="478" y1="14" x2="478" y2="206" stroke="var(--line)"/>

        <!-- LEFT: Commutative Diagram with true arrowheads & proper subscripts -->
        <text x="238" y="30" font-size="12.5" font-weight="600" text-anchor="middle" fill="var(--ink)">A. Block-to-Block Commutative Square</text>

        <rect x="44" y="52" width="132" height="42" rx="7" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="1.6"/>
        <text x="110" y="77" font-size="12" font-weight="600" text-anchor="middle" fill="#1e4d7b">LeJEPA z<tspan dy="3" font-size="8.5">&ell;</tspan></text>

        <rect x="298" y="52" width="142" height="42" rx="7" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="1.6"/>
        <text x="369" y="77" font-size="12" font-weight="600" text-anchor="middle" fill="#1e4d7b">LeJEPA F<tspan dy="3" font-size="8.5">A</tspan><tspan dy="-3">(z</tspan><tspan dy="3" font-size="8.5">&ell;</tspan><tspan dy="-3">)</tspan></text>

        <rect x="44" y="138" width="132" height="42" rx="7" fill="var(--emerald-bg)" stroke="#186a46" stroke-width="1.6"/>
        <text x="110" y="163" font-size="12" font-weight="600" text-anchor="middle" fill="#186a46">MoCo Q<tspan dy="3" font-size="8.5">&ell;</tspan><tspan dy="-3">z</tspan><tspan dy="3" font-size="8.5">&ell;</tspan></text>

        <rect x="298" y="138" width="142" height="42" rx="7" fill="var(--emerald-bg)" stroke="#186a46" stroke-width="1.6"/>
        <text x="369" y="163" font-size="12" font-weight="600" text-anchor="middle" fill="#186a46">Q<tspan dy="3" font-size="8.5">&ell;+1</tspan><tspan dy="-3">F</tspan><tspan dy="3" font-size="8.5">A</tspan><tspan dy="-3"> &approx; F</tspan><tspan dy="3" font-size="8.5">B</tspan><tspan dy="-3">Q</tspan><tspan dy="3" font-size="8.5">&ell;</tspan></text>

        <line x1="176" y1="73" x2="292" y2="73" stroke="#1e4d7b" stroke-width="1.8" marker-end="url(#arr7b)"/>
        <text x="234" y="65" font-size="10.5" font-weight="600" text-anchor="middle" fill="#1e4d7b">Block F<tspan dy="3" font-size="8">A</tspan><tspan dy="-7" font-size="8">&ell;</tspan></text>

        <line x1="110" y1="94" x2="110" y2="132" stroke="var(--ink)" stroke-width="1.6" marker-end="url(#arr7k)"/>
        <text x="96" y="118" font-size="10.5" font-weight="500" text-anchor="end" fill="var(--ink)">Rotate Q<tspan dy="3" font-size="8">&ell;</tspan></text>

        <line x1="369" y1="94" x2="369" y2="132" stroke="var(--ink)" stroke-width="1.6" marker-end="url(#arr7k)"/>
        <text x="383" y="118" font-size="10.5" font-weight="500" text-anchor="start" fill="var(--ink)">Rotate Q<tspan dy="3" font-size="8">&ell;+1</tspan></text>

        <line x1="176" y1="159" x2="292" y2="159" stroke="#186a46" stroke-width="1.8" marker-end="url(#arr7g)"/>
        <text x="234" y="151" font-size="10.5" font-weight="600" text-anchor="middle" fill="#186a46">Block F<tspan dy="3" font-size="8">B</tspan><tspan dy="-7" font-size="8">&ell;</tspan></text>

        <text x="238" y="201" font-size="10.5" text-anchor="middle" fill="var(--muted)">Core-16 commutes (<tspan font-weight="600" fill="var(--ink)">cos 0.88&ndash;0.99</tspan>) &middot; Residual-368 diverges</text>

        <!-- RIGHT: +32 px Displaced-Galaxy Falsification (clean 86px gap!) -->
        <text x="700" y="30" font-size="12.5" font-weight="600" text-anchor="middle" fill="var(--ink)">B. Off-Centre Translation Stress Test</text>

        <rect x="514" y="54" width="104" height="104" rx="8" fill="#12151d"/>
        <rect x="540" y="80" width="52" height="52" fill="none" stroke="#f59e0b" stroke-width="1.3" stroke-dasharray="3,2"/>
        <ellipse cx="566" cy="106" rx="25" ry="9" transform="rotate(-30 566 106)" fill="#efe4c8"/>
        <text x="566" y="175" font-size="10.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Centred Cutout</text>
        <text x="566" y="190" font-size="9.8" text-anchor="middle" fill="var(--muted)">Galaxy inside centre 4&times;4</text>

        <text x="661" y="110" font-size="12" font-weight="600" text-anchor="middle" fill="var(--muted)">+32 px &rarr;</text>

        <rect x="704" y="54" width="104" height="104" rx="8" fill="#12151d"/>
        <rect x="730" y="80" width="52" height="52" fill="none" stroke="#ef4444" stroke-width="1.3" stroke-dasharray="3,2"/>
        <ellipse cx="778" cy="126" rx="25" ry="9" transform="rotate(-30 778 126)" fill="#efe4c8"/>
        <circle cx="778" cy="126" r="19" fill="none" stroke="#34d399" stroke-width="1.6"/>
        <text x="756" y="175" font-size="10.2" font-weight="600" text-anchor="middle" fill="var(--warm)">LeJEPA stares at centre (r = 0.12)</text>
        <text x="756" y="190" font-size="10.2" font-weight="600" text-anchor="middle" fill="#186a46">MoCo follows starlight (r = 0.85)</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 2B: Wavelet Scattering vs Phase-Coherent Stellar Bars & Dust Lanes */
/* -------------------------------------------------------------------------- */
function renderDiagCh2Wavelet(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Visual Intuition &middot; Fixed Harmonic / Wavelet Filters vs. Learned Relational Phase</div>
          <h4 class="concept-title">Why 2-D Morlet wavelet scattering (0.748 AUC) captures texture scale, yet misses phase-coherent bars and dust lanes (0.795&ndash;0.801 in LeJEPA)</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 196" style="width:100%;height:auto;display:block;margin-top:4px;">
        <line x1="458" y1="16" x2="458" y2="184" stroke="var(--line)"/>
        <!-- Left: Morlet Scattering Modulus Pooling -->
        <text x="226" y="28" font-size="12.2" font-weight="600" text-anchor="middle" fill="var(--ink)">A. 2-D Morlet Scattering: |x &#8727; &psi;<tspan dy="3" font-size="8.5">j,&theta;</tspan><tspan dy="-3">| Modulus Pooling</tspan></text>
        <rect x="28" y="48" width="96" height="96" rx="8" fill="#10131a"/>
        <circle cx="76" cy="96" r="32" fill="none" stroke="rgba(239,228,200,0.35)" stroke-width="1.2"/>
        <line x1="52" y1="112" x2="100" y2="80" stroke="#f2d59b" stroke-width="5" stroke-linecap="round"/>
        <text x="76" y="160" font-size="10.2" text-anchor="middle" fill="var(--ink)">Coherent stellar bar</text>

        <text x="142" y="99" font-size="12" font-weight="700" text-anchor="middle" fill="var(--muted)">vs.</text>

        <rect x="160" y="48" width="96" height="96" rx="8" fill="#10131a"/>
        <line x1="176" y1="74" x2="196" y2="61" stroke="#f2d59b" stroke-width="4" stroke-linecap="round"/>
        <line x1="214" y1="125" x2="236" y2="110" stroke="#f2d59b" stroke-width="4" stroke-linecap="round"/>
        <line x1="184" y1="120" x2="202" y2="108" stroke="#f2d59b" stroke-width="4" stroke-linecap="round"/>
        <text x="208" y="160" font-size="10.2" text-anchor="middle" fill="var(--muted)">Scattered clumps (same |&psi;|)</text>

        <rect x="274" y="54" width="166" height="86" rx="8" fill="var(--warm-bg)" stroke="var(--warm)" stroke-width="1.3"/>
        <text x="357" y="80" font-size="11.2" font-weight="600" text-anchor="middle" fill="var(--warm)">Spatial Phase Discarded</text>
        <text x="357" y="99" font-size="10.2" text-anchor="middle" fill="var(--ink-body)">Complex modulus |&middot;| pools</text>
        <text x="357" y="114" font-size="10.2" text-anchor="middle" fill="var(--ink-body)">oriented energy over image</text>
        <text x="357" y="130" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="middle" fill="var(--warm)">Bar AUC: 0.666 &middot; Dust: 0.576</text>

        <!-- Right: Multi-Block Self-Attention -->
        <text x="690" y="28" font-size="12.2" font-weight="600" text-anchor="middle" fill="var(--ink)">B. Self-Attention Across Azimuth: Collinear Phase Binding</text>
        <rect x="484" y="48" width="96" height="96" rx="8" fill="#10131a"/>
        <circle cx="532" cy="96" r="33" fill="none" stroke="rgba(115,183,247,0.35)" stroke-width="1.2" stroke-dasharray="3,2"/>
        <line x1="507" y1="113" x2="557" y2="79" stroke="#f2d59b" stroke-width="5" stroke-linecap="round"/>
        <circle cx="511" cy="110" r="6" fill="none" stroke="#34d399" stroke-width="1.6"/>
        <circle cx="532" cy="96" r="6" fill="none" stroke="#73b7f7" stroke-width="1.6"/>
        <circle cx="553" cy="82" r="6" fill="none" stroke="#34d399" stroke-width="1.6"/>
        <text x="532" y="160" font-size="10.2" text-anchor="middle" fill="var(--ink)">3 collinear patches through nucleus</text>

        <rect x="602" y="54" width="296" height="86" rx="8" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="1.5"/>
        <text x="750" y="79" font-size="11.4" font-weight="600" text-anchor="middle" fill="#1e4d7b">Cross-Patch Relative Phase Preserved</text>
        <text x="750" y="98" font-size="10.3" text-anchor="middle" fill="var(--ink-body)">Block 5 attention verifies opposite bar ends align</text>
        <text x="750" y="113" font-size="10.3" text-anchor="middle" fill="var(--ink-body)">collinearly (&Delta;&phi; = 180&deg;) across the bulge centroid</text>
        <text x="750" y="130" font-size="10.2" font-family="JetBrains Mono, monospace" text-anchor="middle" fill="#186a46">LeJEPA Bar AUC: 0.771 &middot; Dust: 0.688</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 3B: Lie-Bracket 90-Degree Edge-On Projection Singularity           */
/* -------------------------------------------------------------------------- */
function renderDiagCh3Projection(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Differential Geometry of 2-D Sky Projection &middot; Fibre-Bundle Singularity</div>
          <h4 class="concept-title">Why intrinsic traits commute ([v<tspan dy="2" font-size="9">bulge</tspan><tspan dy="-2">, v</tspan><tspan dy="2" font-size="9">colour</tspan><tspan dy="-2">] &approx; 0.10), while [v</tspan><tspan dy="2" font-size="9">bar</tspan><tspan dy="-2">, v</tspan><tspan dy="2" font-size="9">tilt</tspan><tspan dy="-2">] twists 1.73&times; approaching edge-on (i &rarr; 90&deg;)</tspan></h4>
        </div>
      </div>
      <svg viewBox="0 0 920 188" style="width:100%;height:auto;display:block;margin-top:4px;">
        <!-- Face-on -->
        <rect x="28" y="32" width="256" height="128" rx="9" fill="var(--stage)" stroke="var(--line-strong)"/>
        <circle cx="92" cy="96" r="40" fill="rgba(30,77,123,0.14)" stroke="#1e4d7b" stroke-width="1.5"/>
        <line x1="66" y1="112" x2="118" y2="80" stroke="#b4441e" stroke-width="4.5" stroke-linecap="round"/>
        <text x="196" y="72" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Face-On (i &approx; 15&deg;)</text>
        <text x="196" y="92" font-size="10.3" text-anchor="middle" fill="var(--ink-body)">b/a &gt; 0.72</text>
        <text x="196" y="110" font-size="10.3" text-anchor="middle" fill="#186a46">Bar &amp; spiral pitch open</text>
        <text x="196" y="128" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="middle" fill="var(--muted)">‖[v_bar, v_tilt]‖ = 0.149</text>

        <text x="307" y="99" font-size="16" font-weight="700" text-anchor="middle" fill="var(--muted)">&rarr;</text>

        <!-- Moderate tilt -->
        <rect x="330" y="32" width="256" height="128" rx="9" fill="var(--stage)" stroke="var(--line-strong)"/>
        <ellipse cx="394" cy="96" rx="42" ry="22" fill="rgba(30,77,123,0.16)" stroke="#1e4d7b" stroke-width="1.5"/>
        <line x1="370" y1="104" x2="418" y2="88" stroke="#b4441e" stroke-width="4" stroke-linecap="round"/>
        <text x="502" y="72" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Inclined (i &approx; 55&deg;)</text>
        <text x="502" y="92" font-size="10.3" text-anchor="middle" fill="var(--ink-body)">0.48 &le; b/a &le; 0.72</text>
        <text x="502" y="110" font-size="10.3" text-anchor="middle" fill="var(--accent)">Foreshortened cos(i)</text>
        <text x="502" y="128" font-size="10" font-family="JetBrains Mono, monospace" text-anchor="middle" fill="var(--muted)">‖[v_bar, v_tilt]‖ = 0.194</text>

        <text x="609" y="99" font-size="16" font-weight="700" text-anchor="middle" fill="var(--muted)">&rarr;</text>

        <!-- Edge-on singularity -->
        <rect x="632" y="32" width="262" height="128" rx="9" fill="var(--warm-bg)" stroke="var(--warm)"/>
        <ellipse cx="696" cy="96" rx="45" ry="7" fill="rgba(180,68,30,0.28)" stroke="#b4441e" stroke-width="1.7"/>
        <line x1="653" y1="96" x2="739" y2="96" stroke="#161615" stroke-width="2.2"/>
        <text x="808" y="70" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--warm)">Edge-On (i &rarr; 90&deg;)</text>
        <text x="808" y="90" font-size="10.3" text-anchor="middle" fill="var(--ink-body)">Azimuthal plane collapses!</text>
        <text x="808" y="108" font-size="10.3" text-anchor="middle" fill="var(--ink-body)">d_int: 7.5D &rarr; 4.8D spindle</text>
        <text x="808" y="128" font-size="10.2" font-family="JetBrains Mono, monospace" font-weight="700" text-anchor="middle" fill="var(--warm)">‖[v_bar, v_tilt]‖ = 0.258</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 4B: Stratified Union of Subspaces (4.7-7.5D Local -> 16D Span)     */
/* -------------------------------------------------------------------------- */
function renderDiagCh4Strata(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Stratified Manifold Geometry &middot; Local Intrinsic Dimension vs. Global Linear Hull</div>
          <h4 class="concept-title">How 4.7-D to 7.5-D morphological families combine into a ~16-dimensional global linear subspace</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 202" style="width:100%;height:auto;display:block;margin-top:4px;">
        <!-- 4 Strata Cards -->
        <rect x="20" y="26" width="144" height="68" rx="7" fill="var(--surface)" stroke="#1e4d7b" stroke-width="1.5"/>
        <text x="92" y="48" font-size="11.2" font-weight="600" text-anchor="middle" fill="#1e4d7b">Smooth Ellipticals</text>
        <text x="92" y="65" font-size="10.2" font-family="JetBrains Mono, monospace" text-anchor="middle" fill="var(--ink)">d_int = 4.7D</text>
        <text x="92" y="81" font-size="9.6" text-anchor="middle" fill="var(--muted)">Mass, R_e, n_b, colour, b/a</text>

        <rect x="20" y="108" width="144" height="68" rx="7" fill="var(--surface)" stroke="#b07d2b" stroke-width="1.5"/>
        <text x="92" y="130" font-size="11.2" font-weight="600" text-anchor="middle" fill="#b07d2b">Edge-On Spindles</text>
        <text x="92" y="147" font-size="10.2" font-family="JetBrains Mono, monospace" text-anchor="middle" fill="var(--ink)">d_int = 4.8D</text>
        <text x="92" y="163" font-size="9.6" text-anchor="middle" fill="var(--muted)">+ Dust lane z_d &amp; 2-D PA</text>

        <rect x="180" y="26" width="156" height="68" rx="7" fill="var(--surface)" stroke="#186a46" stroke-width="1.5"/>
        <text x="258" y="48" font-size="11.2" font-weight="600" text-anchor="middle" fill="#186a46">Barred Grand Spirals</text>
        <text x="258" y="65" font-size="10.2" font-family="JetBrains Mono, monospace" text-anchor="middle" fill="var(--ink)">d_int = 5.4&ndash;7.5D</text>
        <text x="258" y="81" font-size="9.6" text-anchor="middle" fill="var(--muted)">+ Bar V₂, spiral V₂, pitch, clumps</text>

        <rect x="180" y="108" width="156" height="68" rx="7" fill="var(--surface)" stroke="#7c5295" stroke-width="1.5"/>
        <text x="258" y="130" font-size="11.2" font-weight="600" text-anchor="middle" fill="#7c5295">Interacting / Lopsided</text>
        <text x="258" y="147" font-size="10.2" font-family="JetBrains Mono, monospace" text-anchor="middle" fill="var(--ink)">d_int = 6.2&ndash;7.8D</text>
        <text x="258" y="163" font-size="9.6" text-anchor="middle" fill="var(--muted)">+ Dipole V₁ (&Delta;x, &Delta;y), tidal arc</text>

        <text x="364" y="105" font-size="18" font-weight="700" text-anchor="middle" fill="var(--muted)">&rArr;</text>

        <!-- Union Linear Span Accounting -->
        <rect x="394" y="24" width="504" height="154" rx="10" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="1.7"/>
        <text x="646" y="49" font-size="12.4" font-weight="700" text-anchor="middle" fill="#1e4d7b">Global Linear Hull: span(&cup; Strata) &cong; 8&ndash;10 Scalars &oplus; Planar Harmonics &approx; 14&ndash;18D</text>
        <text x="414" y="74" font-size="11" fill="var(--ink-body)">&bull; <tspan font-weight="600">Shared axisymmetric base (5 scalars):</tspan> Scale R_e, concentration n_b, bulge B/T, colour (g&minus;i), &nabla;(g&minus;i).</text>
        <text x="414" y="96" font-size="11" fill="var(--ink-body)">&bull; <tspan font-weight="600">Stratum-activated scalars (3&ndash;5 scalars):</tspan> Clumpiness S, dust &tau;_V / lane, spiral pitch cot(&psi;), bar strength.</text>
        <text x="414" y="118" font-size="11" fill="var(--ink-body)">&bull; <tspan font-weight="600">2-D planar harmonics (6&ndash;8 coords):</tspan> Companion V₁ (2D), disc tilt V₂ (2D), bar V₂ (2D), spiral/m=4 phase (2D).</text>
        <text x="414" y="142" font-size="10.6" font-family="JetBrains Mono, monospace" fill="#186a46">Singularities: When A_bar = 0 (ellipticals), bar angle &phi;_bar vanishes &rarr; local dim drops without shrinking global hull!</text>
        <text x="414" y="162" font-size="10.4" fill="var(--muted)">Explains why d_int = 4.7&ndash;7.5 locally and d_lin = 14&ndash;18 globally are mathematically complementary, never contradictory.</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 4C: Effective Theory Conceptual Chain (Microscopic -> Neural)      */
/* -------------------------------------------------------------------------- */
function renderDiagCh4Quotient(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">The Hybrid Effective-Quotient Law (Hypothesis H₅)</div>
          <h4 class="concept-title">From 10¹¹ microscopic particles to shared neural geometry: &#119976;<sub>learned</sub> &approx; &Pi;<sub>SNR&gt;1</sub>(&#119976;<sub>macro</sub>(&ell;)) / <em>G</em><sub>objective</sub></h4>
        </div>
      </div>
      <svg viewBox="0 0 920 132" style="width:100%;height:auto;display:block;margin-top:4px;">
        <defs>
          <marker id="arrQ" markerWidth="7" markerHeight="7" refX="5.5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 Z" fill="var(--accent)"/></marker>
        </defs>
        ${[
          [14, '1. Microscopic Phase Space', '~10¹¹ stars + gas + DM', 'CBE + Poisson + feedback', 'var(--surface)', 'var(--line-strong)'],
          [198, '2. Coarse Collective State', 'M_macro(ℓ ≈ 1–3 kpc)', 'Virial + Kalnajs m=0..4 (~13D)', 'var(--accent-bg)', '#1e4d7b'],
          [382, '3. 2-D Sky & Radiative Map', '+ Viewing S² + SED/Dust', 'Global linear span ~16–18D', 'var(--surface)', '#1e4d7b'],
          [566, '4. Telescope PSF & Noise', 'Π_{SNR_s ≳ 1} Filter', 'SDSS: 16–17 · 1-band: 10–12', 'var(--warm-bg)', 'var(--warm)'],
          [748, '5. Objective Quotient', '/ G_augmentation', 'MoCo: O(2) harmonics · LeJEPA: /D₄', 'var(--emerald-bg)', '#186a46'],
        ]
          .map(
            ([x, t1, t2, t3, bg, st], i) => `
          <rect x="${x}" y="18" width="160" height="94" rx="8" fill="${bg}" stroke="${st}" stroke-width="1.5"/>
          <text x="${x + 80}" y="43" font-size="10.8" font-weight="700" text-anchor="middle" fill="var(--ink)">${t1}</text>
          <text x="${x + 80}" y="66" font-size="10.2" font-family="JetBrains Mono, monospace" font-weight="600" text-anchor="middle" fill="var(--accent)">${t2}</text>
          <text x="${x + 80}" y="87" font-size="9.6" text-anchor="middle" fill="var(--muted)">${t3}</text>
          ${i < 4 ? `<line x1="${x + 162}" y1="65" x2="${x + 180}" y2="65" stroke="var(--accent)" stroke-width="1.7" marker-end="url(#arrQ)"/>` : ''}
        `
          )
          .join('')}
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 6B: Four-Tier Spatial Patch-to-Core Assembly Schematic             */
/* -------------------------------------------------------------------------- */
function renderDiagCh6Assembly(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Spatial-to-Semantic Hierarchy Across Transformer Depth</div>
          <h4 class="concept-title">How 256 disconnected 16&times;16 pixel squares assemble into a global 16-D coordinate vector</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 144" style="width:100%;height:auto;display:block;margin-top:4px;">
        ${[
          [16, 'Tier 1 · Blocks 0–2', 'Local Patch Primitives', 'Oriented inner ridge (8,8), blue spiral arc (8,11), sky background std', '#6b7280'],
          [244, 'Tier 2 · Blocks 3–5', 'Azimuthal Multipole Binding', 'Attention compares core vs. ring → m=2 bar quadrupole vs. spiral pitch', '#1e4d7b'],
          [472, 'Tier 3 · Blocks 6–8', 'Contextual Veto & Frame', 'Binds bar to face-on disc frame; inhibits smooth-elliptical readouts', '#186a46'],
          [700, 'Tier 4 · Blocks 9–10', 'Spatial Residual Damping', 'Damps patch-grid variance to 1.9%; concentrates 97.5% var into Core-16', '#b4441e'],
        ]
          .map(
            ([x, k, t, d, col], idx) => `
          <rect x="${x}" y="16" width="204" height="112" rx="8" fill="var(--stage)" stroke="${col}" stroke-width="1.6"/>
          <text x="${x + 14}" y="38" font-size="10.2" font-family="JetBrains Mono, monospace" font-weight="700" fill="${col}">${k}</text>
          <text x="${x + 14}" y="58" font-size="11.8" font-weight="600" fill="var(--ink)">${t}</text>
          <foreignObject x="${x + 14}" y="66" width="176" height="56">
            <div xmlns="http://www.w3.org/1999/xhtml" style="font-family:var(--sans);font-size:10.3px;line-height:1.4;color:var(--muted);">${d}</div>
          </foreignObject>
          ${idx < 3 ? `<text x="${x + 216}" y="76" font-size="15" font-weight="700" text-anchor="middle" fill="var(--muted)">&rarr;</text>` : ''}
        `
          )
          .join('')}
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 8: 3" Central SDSS Fibre vs MaNGA 2-D IFU Hexagonal Bundle         */
/* -------------------------------------------------------------------------- */
function renderDiagCh8(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Observational Astrophysics &middot; 1-D Nuclear Fibre vs. 2-D Integral-Field Spectroscopy</div>
          <h4 class="concept-title">How frozen image tokens bridge 3&Prime; nuclear SDSS DR16 fibres (<em>N</em> = 3,525) and 2-D MaNGA IFU velocity fields (<em>N</em> = 2,347)</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 176" style="width:100%;height:auto;display:block;margin-top:4px;">
        <line x1="458" y1="14" x2="458" y2="164" stroke="var(--line)"/>
        <!-- Left: 3-arcsec central fibre -->
        <rect x="30" y="28" width="116" height="116" rx="8" fill="#10131a"/>
        <ellipse cx="88" cy="86" rx="42" ry="24" transform="rotate(-22 88 86)" fill="rgba(239,228,200,0.22)" stroke="rgba(239,228,200,0.5)"/>
        <circle cx="88" cy="86" r="11" fill="rgba(240,138,101,0.35)" stroke="#b4441e" stroke-width="2"/>
        <text x="166" y="54" font-size="12" font-weight="600" fill="var(--ink)">SDSS DR16 / MPA-JHU 3&Prime; Fibre</text>
        <text x="166" y="74" font-size="10.8" fill="var(--ink-body)">&bull; Samples only central nuclear bulge</text>
        <text x="166" y="93" font-size="10.8" fill="var(--ink-body)">&bull; Direct virial &sigma;_v: <tspan font-family="JetBrains Mono, monospace" font-weight="600">R&sup2; = 0.745</tspan> (0.830 + GBDT)</text>
        <text x="166" y="112" font-size="10.8" fill="var(--ink-body)">&bull; 4000 &Aring; age break D_n(4000): <tspan font-family="JetBrains Mono, monospace" font-weight="600">R&sup2; = 0.782</tspan></text>
        <text x="166" y="131" font-size="10.8" fill="var(--ink-body)">&bull; BPT optical AGN / LINER: <tspan font-family="JetBrains Mono, monospace" font-weight="600">0.885 AUC</tspan></text>

        <!-- Right: MaNGA 2-D IFU Hexagonal Bundle -->
        <rect x="484" y="28" width="116" height="116" rx="8" fill="#10131a"/>
        <ellipse cx="542" cy="86" rx="42" ry="24" transform="rotate(-22 542 86)" fill="rgba(115,183,247,0.18)"/>
        <polygon points="542,50 574,68 574,104 542,122 510,104 510,68" fill="rgba(52,211,153,0.16)" stroke="#186a46" stroke-width="1.8"/>
        <line x1="514" y1="98" x2="570" y2="74" stroke="#73b7f7" stroke-width="2" stroke-dasharray="3,2"/>
        <text x="618" y="54" font-size="12" font-weight="600" fill="var(--ink)">SDSS-IV MaNGA 2-D IFU (19&ndash;127 fibres)</text>
        <text x="618" y="74" font-size="10.8" fill="var(--ink-body)">&bull; Spatially maps rotation V_rot(x,y) out to 1.5 R_e</text>
        <text x="618" y="93" font-size="10.8" fill="var(--ink-body)">&bull; Ordered rotation log(V_rot/&sigma;): <tspan font-family="JetBrains Mono, monospace" font-weight="600" fill="#186a46">R&sup2; = 0.743</tspan></text>
        <text x="618" y="112" font-size="10.8" fill="var(--ink-body)">&bull; 16&times;16 patch tokens D_n(4000)_1Re: <tspan font-family="JetBrains Mono, monospace" font-weight="600" fill="#1e4d7b">R&sup2; = 0.751</tspan></text>
        <text x="618" y="131" font-size="10.5" fill="var(--warm)">&bull; Sky-North cos(2 PA_kin): R&sup2; = &minus;0.196 (D₄ quotient check)</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 9: The Six-Line WCS Fixed-Grid Gather vs Image-Space Crop          */
/* -------------------------------------------------------------------------- */
function renderDiagCh9(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Code-Level Mechanistic Diagnosis &middot; Six Lines in the View Generator</div>
          <h4 class="concept-title">Stamping <code>pos_embed</code> before sub-crop <code>torch.gather</code> vs. cropping pixels before patch embedding</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 178" style="width:100%;height:auto;display:block;margin-top:4px;">
        <line x1="458" y1="14" x2="458" y2="164" stroke="var(--line)"/>
        <!-- Left: Stamp-first pos_embed -->
        <text x="228" y="28" font-size="12" font-weight="600" text-anchor="middle" fill="#1e4d7b">A. Stamp-Grid Gather (WCS Survey Prior &rarr; 0.880 Centred AUC)</text>
        <rect x="26" y="44" width="404" height="114" rx="8" fill="var(--accent-bg)" stroke="#1e4d7b" stroke-width="1.4"/>
        <text x="42" y="68" font-size="10.8" font-family="JetBrains Mono, monospace" fill="var(--ink)">1. tokens = patch_embed(stamp_256) + pos_embed_16x16</text>
        <text x="42" y="89" font-size="10.8" font-family="JetBrains Mono, monospace" fill="var(--warm)">2. view_crop = torch.gather(tokens, window_idx)</text>
        <text x="42" y="114" font-size="10.8" fill="var(--ink-body)">&bull; Galaxy core always arrives wearing tags (rows 6..9, cols 6..9).</text>
        <text x="42" y="133" font-size="10.8" fill="var(--ink-body)">&bull; Rejects off-centre foreground stars &amp; neighbours automatically.</text>
        <text x="42" y="150" font-size="10.5" font-weight="600" fill="#186a46">&bull; Setting pos_embed = 0 at test time unlocks +32 px (0.800 AUC, r = 0.974).</text>

        <!-- Right: Image-crop first / 2D-RoPE -->
        <text x="690" y="28" font-size="12" font-weight="600" text-anchor="middle" fill="#186a46">B. Image-Space Crop / 2D-RoPE + Flux Pool (Wide-Field Tracking)</text>
        <rect x="486" y="44" width="408" height="114" rx="8" fill="var(--emerald-bg)" stroke="#186a46" stroke-width="1.4"/>
        <text x="502" y="68" font-size="10.8" font-family="JetBrains Mono, monospace" fill="var(--ink)">1. img_crop = crop_and_shift_pixels(stamp_256, &plusmn;56 px)</text>
        <text x="502" y="89" font-size="10.8" font-family="JetBrains Mono, monospace" fill="#186a46">2. tokens = patch_embed(img_crop) + 2D_RoPE_relative</text>
        <text x="502" y="114" font-size="10.8" fill="var(--ink-body)">&bull; Galaxy starlight arrives at varying grid indices across views.</text>
        <text x="502" y="133" font-size="10.8" fill="var(--ink-body)">&bull; Attention actively tracks displaced galaxies (&alpha; = 0.593, 0% sky outliers).</text>
        <text x="502" y="150" font-size="10.5" font-weight="600" fill="var(--accent)">&bull; Ideal for uncentred wide-field mosaics (Euclid / Rubin LSST).</text>
      </svg>
    </div>
  `;
}

/* -------------------------------------------------------------------------- */
/* CHAPTER 10: Output Dimension vs Spatial Scratchpad vs Parameter Budget     */
/* -------------------------------------------------------------------------- */
function renderDiagCh10(el) {
  el.innerHTML = `
    <div class="concept-card">
      <div class="concept-head">
        <div>
          <div class="concept-kicker">Architectural Separation &middot; Four Notions of Dimensionality</div>
          <h4 class="concept-title">Why computing a 16-D galaxy state benefits from wide local spatial extraction followed by narrow 16-channel relational attention</h4>
        </div>
      </div>
      <svg viewBox="0 0 920 156" style="width:100%;height:auto;display:block;margin-top:4px;">
        ${[
          [18, 'Early Global 16-D Collapse', '256 patches → 1×16 vector at b0', '0.547 AUC (Fails)', 'Destroys spatial bar/arm geometry before comparison', 'var(--warm-bg)', 'var(--warm)'],
          [244, 'Strict Narrow Stream D=16', '256 patches × 16 ch (4,096 scalars)', '0.630 → Tuned+Stem higher', 'Linear 16×16×3→16 patch projection bottlenecks sub-patch edges', 'var(--stage)', 'var(--line-strong)'],
          [470, 'Spatial-Semantic Funnel', 'Wide 3×3 Stem → 64 tok × 16 ch', '~52K params (415× smaller)', 'Rich local stem + prunes 192 sky tokens + 16-ch 2D-RoPE attention', 'var(--emerald-bg)', '#186a46'],
          [696, 'Rank-32 SVD Operators', 'Frozen ViT-S/16 W ≈ A₃₂ B₃₂', '0.793 AUC (98.5% of full)', 'Proves heavy 384×1536 MLP matrices act as low-rank operators', 'var(--accent-bg)', '#1e4d7b'],
        ]
          .map(
            ([x, t, s1, s2, d, bg, st]) => `
          <rect x="${x}" y="14" width="208" height="128" rx="8" fill="${bg}" stroke="${st}" stroke-width="1.5"/>
          <text x="${x + 12}" y="36" font-size="11.3" font-weight="700" fill="var(--ink)">${t}</text>
          <text x="${x + 12}" y="55" font-size="9.8" font-family="JetBrains Mono, monospace" fill="var(--muted)">${s1}</text>
          <text x="${x + 12}" y="74" font-size="10.8" font-family="JetBrains Mono, monospace" font-weight="700" fill="${st === 'var(--line-strong)' ? 'var(--accent)' : st}">${s2}</text>
          <foreignObject x="${x + 12}" y="82" width="184" height="54">
            <div xmlns="http://www.w3.org/1999/xhtml" style="font-family:var(--sans);font-size:10.1px;line-height:1.38;color:var(--ink-body);">${d}</div>
          </foreignObject>
        `
          )
          .join('')}
      </svg>
    </div>
  `;
}
