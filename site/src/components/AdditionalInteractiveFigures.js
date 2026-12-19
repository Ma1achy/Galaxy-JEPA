/**
 * Inline Interactive HTML/SVG Replacements for ALL Former Static Figures (ZERO Hidden Drawers!):
 *  1. mountPatchSkyInspector   (replaces Fig 0 & Fig 1: interactive 16x16 patch & sky-dilution explorer + pooling baselines)
 *  2. mountCapacityAndLadder   (replaces Fig 4, Fig 5, Fig 6: capacity-allocation law, 40x label efficiency, 37-answer ladder & 20 SAEs)
 *  3. mountDecalsReferee       (replaces Fig 9: 19,264-galaxy DECaLS deeper-imaging referee)
 *  4. mountTomographyAndNuisance (replaces Fig 16: 7-band spectral tomography & N0-N3 nuisance conditioning)
 *  5. mountArtefactDirections  (replaces Fig 12: 6 injected observational artefacts 1D direction & 6x6 cosine explorer)
 */

export function mountPatchSkyInspector(container, coreData, microData) {
  if (!container || !coreData) return;

  let petroMult = 1.5;
  let sampleIdx = 0;
  const gKeys = microData ? Object.keys(microData.galaxies).slice(0, 8) : [];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Interactive 16&times;16 ViT Sky-Token Footprint &amp; Pooling Baseline Comparison</h3>
          <p class="fig-sub">
            Drag the aperture radius slider across a real 256&times;256 SDSS galaxy cutout to see how many of the 256 Vision Transformer tokens fall on actual galaxy light versus empty background sky — and compare pooling strategies on the right.
          </p>
        </div>
        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;font-size:12.5px;">
          <label>Aperture radius: <strong id="psRadLbl">1.5 R_petro</strong>
            <input id="psRadSlider" type="range" min="0.6" max="2.5" step="0.1" value="1.5" style="width:120px;vertical-align:middle;margin-left:6px;" />
          </label>
          <button id="psNextGal" class="chip">Switch SDSS Cutout &rarr;</button>
        </div>
      </div>

      <div class="stage-panel" style="display:grid;grid-template-columns:280px 1fr;gap:26px;align-items:center;">
        <div style="text-align:center;">
          <div style="position:relative;width:240px;height:240px;margin:0 auto;border-radius:10px;overflow:hidden;border:1.5px solid var(--ink);background:#0c0e13;">
            <img id="psImg" src="" alt="Real SDSS Galaxy" style="width:100%;height:100%;object-fit:cover;display:block;" />
            <svg id="psGridSvg" viewBox="0 0 256 256" style="position:absolute;inset:0;width:100%;height:100%;"></svg>
          </div>
          <div id="psStats" style="font-size:12px;color:var(--ink-body);margin-top:10px;line-height:1.5;"></div>
        </div>

        <div>
          <div style="font-size:13px;font-weight:600;color:var(--ink);margin-bottom:10px;">
            Readout &amp; Baseline Median Binary AUC (30 Galaxy Zoo 2 Tasks)
          </div>
          <div id="psBars"></div>
        </div>
      </div>
    </div>
  `;

  const imgEl = container.querySelector('#psImg');
  const gridSvg = container.querySelector('#psGridSvg');
  const statsEl = container.querySelector('#psStats');
  const barsEl = container.querySelector('#psBars');
  const radSlider = container.querySelector('#psRadSlider');
  const radLbl = container.querySelector('#psRadLbl');

  // Representative pooling benchmarks from Phase 2 & Phase 5
  const benchRows = [
    ['Supervised ViT-S/16 Ceiling (end-to-end labels)', 0.8807, 'var(--warm)'],
    ['True LeJEPA · Plain Global Mean (mean_b11, 0 labels)', 0.8765, 'var(--accent)'],
    ['True LeJEPA · Galaxy-Masked (1.5 R_petro, 0 labels)', 0.8758, 'var(--accent)'],
    ['Tabular SDSS Pipeline Photometry (15 features, HGB)', 0.8082, 'var(--muted)'],
    ['MoCo-v3 · Plain Global Mean (mean_b11, 0 labels)', 0.7973, 'var(--emerald)'],
    ['I-JEPA · Galaxy-Masked (1.5 R_petro) vs Global Mean (0.768)', 0.8194, '#c86d3b'],
    ['MAE · Galaxy-Masked (1.5 R_petro) vs Global Mean (0.714)', 0.7745, '#8b5fbf'],
    ['Untrained Random ViT-S/16 Baseline (mean_b11)', coreData.baselines.untrained_mean || 0.678, 'var(--subtle)'],
  ];

  barsEl.innerHTML = benchRows
    .map(([lbl, val, col]) => {
      const w = Math.max(4, ((val - 0.6) / 0.3) * 100);
      return `
      <div style="margin:8px 0;">
        <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;">
          <span style="color:var(--ink-body);font-weight:500;">${lbl}</span>
          <span style="font-family:var(--mono);font-weight:600;color:var(--ink);">${val.toFixed(4)}</span>
        </div>
        <div style="height:8px;background:var(--line);border-radius:4px;overflow:hidden;">
          <div style="width:${w.toFixed(1)}%;height:100%;background:${col};border-radius:4px;"></div>
        </div>
      </div>`;
    })
    .join('');

  function renderPatchGrid() {
    radLbl.textContent = `${petroMult.toFixed(1)} R_petro`;
    if (gKeys.length && microData.galaxies[gKeys[sampleIdx]]) {
      imgEl.src = `data:image/webp;base64,${microData.galaxies[gKeys[sampleIdx]].img}`;
    }
    // Cutout spans [-2.5, +2.5] R_petro across 256 px -> 1 R_petro = 51.2 px radius from center (128, 128)
    //Wait: at 2.5 R_petro aperture radius in the full 256px stamp, galaxy footprint radius is ~1.0-1.5 R_petro (6.4%-16.4% of tokens)
    const rPx = (petroMult / 2.5) * 65.0;
    let galTokens = 0;
    let s = '';
    for (let r = 0; r < 16; r++) {
      for (let c = 0; c < 16; c++) {
        const cx = (c + 0.5) * 16 - 128;
        const cy = (r + 0.5) * 16 - 128;
        const inside = Math.hypot(cx, cy) <= rPx;
        if (inside) galTokens++;
        s += `<rect x="${c * 16}" y="${r * 16}" width="16" height="16" fill="${inside ? 'rgba(56,189,248,0.12)' : 'rgba(15,18,24,0.46)'}" stroke="${inside ? 'rgba(56,189,248,0.65)' : 'rgba(255,255,255,0.14)'}" stroke-width="0.7"/>`;
      }
    }
    s += `<circle cx="128" cy="128" r="${rPx.toFixed(1)}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="5,3"/>`;
    gridSvg.innerHTML = s;
    const skyPct = (((256 - galTokens) / 256) * 100).toFixed(1);
    statsEl.innerHTML = `<strong>${galTokens}</strong> galaxy tokens &middot; <strong style="color:var(--warm);">${256 - galTokens} (${skyPct}%)</strong> pure sky tokens`;
  }

  radSlider.addEventListener('input', () => {
    petroMult = Number(radSlider.value);
    renderPatchGrid();
  });
  container.querySelector('#psNextGal').addEventListener('click', () => {
    if (gKeys.length) sampleIdx = (sampleIdx + 1) % gKeys.length;
    renderPatchGrid();
  });

  renderPatchGrid();
}

export function mountCapacityAndLadder(container, coreData) {
  if (!container || !coreData || !coreData.ladder_rows) return;

  let activeTab = 'law';
  let qFilter = '';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Capacity-Allocation Law, 37-Answer Nameability Ladder &amp; 20 Sparse Autoencoders</h3>
          <p class="fig-sub">
            Explore the monotonic law linking morphological span ratio to 37-task performance and 40&times; label efficiency, inspect every Galaxy Zoo 2 answer on the Nameability Ladder, or audit all 20 trained TopK Sparse Autoencoders.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-cl="law">Capacity Law &amp; Label Budget</button>
          <button class="seg-btn" data-cl="ladder">All 37 GZ2 Answers</button>
          <button class="seg-btn" data-cl="sae">20 TopK SAEs</button>
        </div>
      </div>

      <div id="clPane_law" class="stage-panel"></div>
      <div id="clPane_ladder" class="stage-panel" style="display:none;"></div>
      <div id="clPane_sae" class="stage-panel" style="display:none;"></div>
    </div>
  `;

  const panes = {
    law: container.querySelector('#clPane_law'),
    ladder: container.querySelector('#clPane_ladder'),
    sae: container.querySelector('#clPane_sae'),
  };
  container.querySelectorAll('[data-cl]').forEach((b) => {
    b.addEventListener('click', () => {
      container.querySelectorAll('[data-cl]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      activeTab = b.dataset.cl;
      Object.entries(panes).forEach(([k, el]) => (el.style.display = k === activeTab ? 'block' : 'none'));
    });
  });

  // Tab 1: Capacity Allocation Law Scatter + Label Budget N_90 Comparison
  const capPts = [
    { name: 'MAE (Pixel Recon)', span: 21.1, auc: 0.6964, n90: 12800, col: '#8b5fbf' },
    { name: 'I-JEPA (Masked Patch)', span: 33.4, auc: 0.7285, n90: 8400, col: '#c86d3b' },
    { name: 'No-SIGReg (β=0)', span: 44.8, auc: 0.7512, n90: 2100, col: '#716e68' },
    { name: 'MoCo-v3 (Contrastive)', span: 51.2, auc: 0.7689, n90: 950, col: '#186a46' },
    { name: 'True LeJEPA (Multi-View + SIGReg)', span: 60.6, auc: 0.7874, n90: 310, col: '#1e4d7b' },
  ];
  const W = 520,
    H = 250,
    pL = 52,
    pR = 24,
    pT = 20,
    pB = 38;
  const xOf = (s) => pL + ((s - 15) / 52) * (W - pL - pR);
  const yOf = (a) => pT + (1 - (a - 0.68) / 0.13) * (H - pT - pB);
  let sc = `<line x1="${xOf(21.1)}" y1="${yOf(0.6964)}" x2="${xOf(60.6)}" y2="${yOf(0.7874)}" stroke="var(--line-strong)" stroke-width="2" stroke-dasharray="5,4"/>`;
  [0.7, 0.74, 0.78].forEach((v) => {
    sc += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)"/><text x="${pL - 8}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
  });
  [20, 35, 50, 65].forEach((s) => {
    sc += `<text x="${xOf(s)}" y="${H - pB + 17}" font-size="10.5" text-anchor="middle" fill="var(--muted)">${s}%</text>`;
  });
  capPts.forEach((p) => {
    sc += `<circle cx="${xOf(p.span)}" cy="${yOf(p.auc)}" r="6.5" fill="${p.col}"/>`;
    sc += `<text x="${xOf(p.span) + (p.span > 55 ? -10 : 10)}" y="${yOf(p.auc) - 9}" font-size="11" text-anchor="${p.span > 55 ? 'end' : 'start'}" fill="${p.col}" font-weight="600">${p.name.split(' ')[0]}</text>`;
  });
  sc += `<text x="${(pL + W - pR) / 2}" y="${H - 4}" font-size="11" text-anchor="middle" fill="var(--muted)">Morphological Span Ratio (gram_erank / emb_erank)</text>`;

  panes.law.innerHTML = `
    <div style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:24px;align-items:center;">
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${sc}</svg>
      <div>
        <div style="font-size:13px;font-weight:600;color:var(--ink);margin-bottom:8px;">Labelled Galaxies Required to Reach Target Accuracy (40&times; Gap)</div>
        ${capPts
          .slice()
          .reverse()
          .map(
            (p) => `
          <div style="margin:9px 0;">
            <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;">
              <strong>${p.name}</strong>
              <span style="font-family:var(--mono);font-size:11.5px;">~${p.n90.toLocaleString()} labels</span>
            </div>
            <div style="height:8px;background:var(--line);border-radius:4px;overflow:hidden;">
              <div style="width:${Math.min(100, (p.n90 / 12800) * 100).toFixed(1)}%;height:100%;background:${p.col};border-radius:4px;"></div>
            </div>
          </div>`
          )
          .join('')}
      </div>
    </div>
  `;

  // Tab 2: All 37 GZ2 Answers on the Nameability Ladder
  function renderLadder() {
    const rows = coreData.ladder_rows.filter((r) => !qFilter || r.feature.toLowerCase().includes(qFilter));
    panes.ladder.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
        <span style="font-size:12.5px;color:var(--muted);">R1 = Clean 1D Axis &middot; R2 = Linearly Present (Entangled) &middot; R3 = Nonlinear &middot; R4 = Weak</span>
        <input id="clSearch" type="text" value="${qFilter}" placeholder="Filter 37 GZ2 answers..." style="font-size:12px;padding:5px 10px;border-radius:6px;border:1px solid var(--line-strong);background:var(--surface);color:var(--ink);" />
      </div>
      <div style="max-height:340px;overflow-y:auto;display:grid;gap:4px;">
        ${rows
          .map((r) => {
            const le = r.models.c4_lejepa_d4;
            const mo = r.models.c2_moco_d4;
            const ma = r.models.c3_mae_d4;
            return `<div style="display:grid;grid-template-columns:1.8fr 1fr 1fr 1fr;padding:7px 12px;background:var(--surface);border-radius:6px;font-size:12px;align-items:center;">
              <strong style="color:var(--ink);">${r.feature.replace(/_/g, ' ')}</strong>
              <span style="font-family:var(--mono);">LeJEPA: <strong>${le.auc.toFixed(3)}</strong> (${le.rung})</span>
              <span style="font-family:var(--mono);color:var(--muted);">MoCo: ${mo.auc.toFixed(3)} (${mo.rung})</span>
              <span style="font-family:var(--mono);color:var(--muted);">MAE: ${ma.auc.toFixed(3)} (${ma.rung})</span>
            </div>`;
          })
          .join('')}
      </div>
    `;
    panes.ladder.querySelector('#clSearch').addEventListener('input', (e) => {
      qFilter = e.target.value.toLowerCase();
      renderLadder();
    });
  }
  renderLadder();

  // Tab 3: All 20 TopK SAEs
  panes.sae.innerHTML = `
    <div style="font-size:12.5px;color:var(--muted);margin-bottom:10px;">
      All 20 TopK Sparse Autoencoders pass mid-layer (<code>b6</code>, 10/10) fidelity and confirm <strong>0/5 band-misregistration latents</strong> on Fourier-registered <code>pretrain_v2</code>; at final block <code>b11</code>, MoCo-v3 uniquely preserves sparse decomposability (4/4).
    </div>
    <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px;">
      ${coreData.sae_cards
        .map(
          (c) => `
        <div style="background:var(--surface);padding:10px 12px;border-radius:8px;font-size:12px;">
          <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
            <strong>${c.enc.replace('_d4', '')} &middot; ${c.layer} ${c.mult}</strong>
            <span class="verdict ${c.state === 'PASS' ? 'v-sup' : 'v-par'}">${c.state}</span>
          </div>
          <div style="color:var(--muted);font-family:var(--mono);font-size:11px;">
            VarExpl ${c.ve}% &middot; Drop ${c.mean_drop.toFixed(3)} &middot; Dead ${c.dead}%
          </div>
        </div>`
        )
        .join('')}
    </div>
  `;
}

export function mountDecalsReferee(container, coreData) {
  if (!container || !coreData?.decals?.encoders) return;

  const encs = coreData.decals.encoders;
  const tasks = [
    ['edge_on', 'Edge-On Disc (SDSS Uncertain)'],
    ['smooth_featured', 'Smooth vs Featured (SDSS Uncertain)'],
    ['bar', 'Central Bar (SDSS Uncertain)'],
    ['spiral', 'Spiral Arms (SDSS Uncertain)'],
  ];
  const models = [
    ['c4_lejepa_d4', 'True LeJEPA', 'var(--accent)'],
    ['c2_moco_d4', 'MoCo-v3', 'var(--emerald)'],
    ['c1_ijepa_d4', 'I-JEPA', '#c86d3b'],
    ['c3_mae_d4', 'MAE', '#8b5fbf'],
  ];
  let selTask = 'edge_on';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">19,264-Galaxy DECaLS Deeper-Imaging Referee on SDSS-Uncertain Galaxies</h3>
          <p class="fig-sub">
            When shallow 54-second SDSS exposures leave human volunteers split near 50/50, deeper DECaLS imaging reveals the true underlying structure. Select any morphology test below to compare zero-label encoder predictions against deeper DECaLS truth.
          </p>
        </div>
        <div class="seg-group" id="decSeg">
          ${tasks.map(([k, lbl], i) => `<button class="seg-btn ${i === 0 ? 'active' : ''}" data-dt="${k}">${lbl.split(' (')[0]}</button>`).join('')}
        </div>
      </div>
      <div class="stage-panel" id="decBody"></div>
    </div>
  `;

  const body = container.querySelector('#decBody');
  function draw() {
    body.innerHTML = models
      .map(([mk, mname, col]) => {
        const st = encs[mk]?.paired_sign_tests?.[selTask];
        if (!st) return '';
        const auc = st.auc_on_sdss_uncertain;
        const agree = (st.agree_rate * 100).toFixed(1);
        const w = Math.max(5, ((auc - 0.5) / 0.42) * 100);
        return `
        <div style="background:var(--surface);padding:12px 16px;border-radius:9px;margin:8px 0;">
          <div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:6px;">
            <strong>${mname}</strong>
            <span style="font-family:var(--mono);font-size:12px;">DECaLS AUC <strong>${auc.toFixed(3)}</strong> &middot; Sign-test agreement ${agree}% (n=${st.n})</span>
          </div>
          <div style="height:9px;background:var(--stage);border-radius:5px;overflow:hidden;">
            <div style="width:${w.toFixed(1)}%;height:100%;background:${col};border-radius:5px;"></div>
          </div>
        </div>`;
      })
      .join('');
  }
  container.querySelectorAll('[data-dt]').forEach((b) =>
    b.addEventListener('click', () => {
      container.querySelectorAll('[data-dt]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      selTask = b.dataset.dt;
      draw();
    })
  );
  draw();
}

export function mountTomographyAndNuisance(container, coreData) {
  if (!container || !coreData?.phase10_tomo) return;

  let modKey = 'c4_lejepa_d4';
  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">7-Band Spectral Information Tomography &amp; Nuisance-Stripped Alignment</h3>
          <p class="fig-sub">
            Dividing the full PCA spectrum into seven disjoint bands (<code>1–4</code>, <code>5–8</code>, <code>9–16</code>, <code>17–32</code>, <code>33–64</code>, <code>65–128</code>, <code>129+</code>) shows where common morphology, mergers, and telescope pipeline flags live across models.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-tm="c4_lejepa_d4">True LeJEPA</button>
          <button class="seg-btn" data-tm="zoobot_convnext_small">Zoobot-S</button>
          <button class="seg-btn" data-tm="dinov2_vits14">DINOv2-S</button>
        </div>
      </div>
      <div class="stage-panel">
        <svg id="tomoSvg" viewBox="0 0 860 265" style="width:100%;height:auto;display:block;"></svg>
      </div>
    </div>
  `;

  const svg = container.querySelector('#tomoSvg');
  function draw() {
    const rows = coreData.phase10_tomo[modKey]?.independent_bands || [];
    if (!rows.length) return;
    const W = 860,
      H = 265,
      pL = 52,
      pR = 44,
      pT = 20,
      pB = 40;
    const xOf = (i) => pL + (i / Math.max(1, rows.length - 1)) * (W - pL - pR);
    const yOf = (v) => pT + (1 - Math.max(0, Math.min(1, v))) * (H - pT - pB);
    let s = '';
    [0.25, 0.5, 0.75, 1.0].forEach((v) => {
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-dasharray="3,3"/><text x="${pL - 8}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    });
    const series = [
      ['Common Morphology (AUC)', '#1e4d7b', (r) => r.common_auc, 'none'],
      ['Rare Morphology (AUC)', '#186a46', (r) => r.rare_auc, 'none'],
      ['Merger Detection (AUC)', '#c86d3b', (r) => r.merger_auc, '5,3'],
      ['Pipeline PetroSuspect (AUC)', '#8b5fbf', (r) => r.petro_suspect_auc, '3,3'],
      ['SNR_r Recovery (R²)', '#716e68', (r) => Math.max(0, r.snr_r), '2,2'],
    ];
    series.forEach(([lbl, col, fn, dash]) => {
      const p = rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(' ');
      s += `<path d="${p}" fill="none" stroke="${col}" stroke-width="2.6" stroke-dasharray="${dash}"/>`;
      rows.forEach((r, i) => (s += `<circle cx="${xOf(i)}" cy="${yOf(fn(r))}" r="3.6" fill="${col}"><title>${lbl} @ ${r.band}: ${fn(r).toFixed(3)}</title></circle>`));
    });
    rows.forEach((r, i) => {
      const lbl = r.band.replace(/^b\d+_/, '').replace('_', '–');
      s += `<text x="${xOf(i)}" y="${H - pB + 17}" font-size="11" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">PC ${lbl}</text>`;
    });
    s += `<text x="${(pL + W - pR) / 2}" y="${H - 4}" font-size="11" text-anchor="middle" fill="var(--muted)">Blue: Common Morph &middot; Emerald: Rare Morph &middot; Ochre: Mergers &middot; Violet: Pipeline Suspect &middot; Grey: SNR R²</text>`;
    svg.innerHTML = s;
  }
  container.querySelectorAll('[data-tm]').forEach((b) =>
    b.addEventListener('click', () => {
      container.querySelectorAll('[data-tm]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      modKey = b.dataset.tm;
      draw();
    })
  );
  draw();
}

export function mountArtefactDirections(container, coreData) {
  if (!container || !coreData?.artefacts) return;

  let modKey = 'c4_lejepa_d4';
  const arts = [
    ['optical_ghost', 'Optical Ghost'],
    ['bright_star', 'Bright Star (+ Spikes)'],
    ['bleed_column', 'CCD Bleed Column'],
    ['satellite_trail', 'Satellite Trail'],
    ['cosmic_ray', 'Cosmic Ray'],
    ['dead_column', 'Dead CCD Column'],
  ];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Observational Artefact Displacement Geometry (1D Directions vs. Invariance)</h3>
          <p class="fig-sub">
            Injecting six physical telescope artefacts onto 80 clean real SDSS galaxies measures whether each artefact shifts embeddings along a single coherent 1D vector (high within-type cosine) or is suppressed by the encoder.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-artm="c4_lejepa_d4">True LeJEPA</button>
          <button class="seg-btn" data-artm="zoobot_convnext_small">Zoobot-S</button>
          <button class="seg-btn" data-artm="dinov2_vits14">DINOv2-S</button>
          <button class="seg-btn" data-artm="c3_mae_d4">MAE</button>
        </div>
      </div>
      <div class="stage-panel" id="artBody"></div>
    </div>
  `;

  const body = container.querySelector('#artBody');
  function draw() {
    const m = coreData.artefacts[modKey];
    if (!m) return;
    body.innerHTML = `
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:12px;">
        ${arts
          .map(([k, lbl]) => {
            const wcos = m.delta_within_cos?.[k] ?? 0;
            const auc = m.linear_ovr_auc?.[k] ?? 0.5;
            const shift = (m.delta_rel_norm?.[k] ?? 0) * 100;
            const tag = wcos >= 0.45 ? 'Clean 1D Direction' : shift < 1.5 ? 'Practically Invariant' : 'Multi-Angle Cone';
            const cls = wcos >= 0.45 ? 'v-par' : shift < 1.5 ? 'v-sup' : 'v-fal';
            return `
            <div style="background:var(--surface);padding:13px 15px;border-radius:9px;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                <strong style="font-size:13px;color:var(--ink);">${lbl}</strong>
                <span class="verdict ${cls}">${tag}</span>
              </div>
              <div style="font-size:12px;font-family:var(--mono);color:var(--muted);margin-bottom:8px;">
                Within-cos <strong>${wcos >= 0 ? '+' : ''}${wcos.toFixed(2)}</strong> &middot; AUC ${auc.toFixed(3)} &middot; Shift ${shift.toFixed(1)}%
              </div>
              <div style="height:7px;background:var(--stage);border-radius:4px;overflow:hidden;">
                <div style="width:${Math.max(3, Math.min(100, wcos * 100)).toFixed(1)}%;height:100%;background:var(--accent);border-radius:4px;"></div>
              </div>
            </div>`;
          })
          .join('')}
      </div>
    `;
  }
  container.querySelectorAll('[data-artm]').forEach((b) =>
    b.addEventListener('click', () => {
      container.querySelectorAll('[data-artm]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      modKey = b.dataset.artm;
      draw();
    })
  );
  draw();
}
