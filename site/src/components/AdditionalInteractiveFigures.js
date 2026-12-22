/**
 * Paper-first interactive figures for Chapters 1, 2, 4, and 5:
 *  1. mountPatchSkyInspector     (Ch 1A: 16x16 sky-token aperture sweep)
 *  2. mountCapacityAndLadder     (Ch 2A: capacity-allocation law & 37-task nameability ladder)
 *  3. mountDecalsReferee         (Ch 2C: Blanco 4-m DECaLS referee on 50/50 volunteer splits)
 *  4. mountTomographyAndNuisance (Ch 4B: 7-band spectral tomography & nuisance-stripped alignment)
 *  5. mountArtefactDirections    (Ch 5D: 6 physical telescope artefacts & 20 TopK SAEs)
 */

const HUMAN_GZ_NAMES = {
  t01_smooth_or_features_a01_smooth: 'Smooth galaxy (Q1)',
  t01_smooth_or_features_a02_features_or_disk: 'Featured or disc (Q1)',
  t01_smooth_or_features_a03_star_or_artifact: 'Star or artefact (Q1)',
  t02_edgeon_a04_yes: 'Edge-on disc (Q2)',
  t02_edgeon_a05_no: 'Not edge-on (Q2)',
  t03_bar_a06_bar: 'Stellar bar present (Q3)',
  t03_bar_a07_no_bar: 'No stellar bar (Q3)',
  t04_spiral_a08_spiral: 'Spiral arms visible (Q4)',
  t04_spiral_a09_no_spiral: 'No spiral arms (Q4)',
  t05_bulge_prominence_a10_no_bulge: 'No central bulge (Q5)',
  t05_bulge_prominence_a11_just_noticeable: 'Just-noticeable bulge (Q5)',
  t05_bulge_prominence_a12_obvious: 'Obvious central bulge (Q5)',
  t05_bulge_prominence_a13_dominant: 'Dominant central bulge (Q5)',
  t06_odd_a14_yes: 'Something odd / disturbed (Q6)',
  t06_odd_a15_no: 'Nothing odd (Q6)',
  t07_rounded_a16_completely_round: 'Completely round smooth (Q7)',
  t07_rounded_a17_in_between: 'In-between oval smooth (Q7)',
  t07_rounded_a18_cigar_shaped: 'Cigar-shaped smooth (Q7)',
  t08_odd_feature_a19_ring: 'Ring structure (Q8)',
  t08_odd_feature_a20_lens_or_arc: 'Lens or arc (Q8)',
  t08_odd_feature_a21_disturbed: 'Asymmetric / disturbed (Q8)',
  t08_odd_feature_a22_irregular: 'Irregular galaxy (Q8)',
  t08_odd_feature_a23_other: 'Other odd feature (Q8)',
  t08_odd_feature_a24_merger: 'Tidal merger pair (Q8)',
  t08_odd_feature_a38_dust_lane: 'Dust lane (Q8)',
  t09_bulge_shape_a25_rounded: 'Rounded edge-on bulge (Q9)',
  t09_bulge_shape_a26_boxy: 'Boxy / peanut bulge (Q9)',
  t09_bulge_shape_a27_no_bulge: 'Bulge-less flat edge-on (Q9)',
  t10_arms_winding_a28_tight: 'Tightly wound arms (Q10)',
  t10_arms_winding_a29_medium: 'Medium arm winding (Q10)',
  t10_arms_winding_a30_loose: 'Loosely wound arms (Q10)',
  t11_arms_number_a31_1: 'One spiral arm (Q11)',
  t11_arms_number_a32_2: 'Two grand-design arms (Q11)',
  t11_arms_number_a33_3: 'Three spiral arms (Q11)',
  t11_arms_number_a34_4: 'Four spiral arms (Q11)',
  t11_arms_number_a36_more_than_4: 'Flocculent >4 arms (Q11)',
  t11_arms_number_a37_cant_tell: 'Arm count uncertain (Q11)',
};

function cleanEncLabel(k) {
  return (
    {
      c4_lejepa_d4: 'LeJEPA',
      c2_moco_d4: 'MoCo-v3',
      b1_beta0: 'No-SIGReg',
      c1_ijepa_d4: 'I-JEPA',
      c3_mae_d4: 'MAE',
      zoobot_convnext_small: 'Zoobot ConvNeXt-S',
      dinov2_vits14: 'DINOv2-S',
    }[k] || k
  );
}

export function mountPatchSkyInspector(container, coreData, microData, apertureData) {
  if (!container || !coreData) return;

  let petroMult = 1.4;
  let sampleIdx = 0;
  const gKeys = microData ? Object.keys(microData.galaxies).slice(0, 8) : [];

  const radii = apertureData?.radii || [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.25, 2.5];
  const curves = apertureData?.curves || null;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Pooling starlight vs. empty sky</h3>
          <p class="fig-sub">
            Sweep the pooling circle from the bright central core (0.4 <em>R</em><sub>petro</sub>) out to the full 256&times;256 cutout (2.5 <em>R</em><sub>petro</sub>). Only highlighted patches inside the dashed circle enter the token average.
          </p>
        </div>
        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;font-size:12.5px;">
          <label>Aperture: <strong id="psRadLbl" style="color:var(--accent);font-family:var(--mono);">1.4 R_petro</strong>
            <input id="psRadSlider" type="range" min="0.4" max="2.5" step="0.1" value="1.4" style="width:136px;vertical-align:middle;margin-left:6px;" />
          </label>
          <button id="psNextGal" class="chip">Reference stamp (1/${Math.max(1, gKeys.length)}) &rarr;</button>
        </div>
      </div>

      <div class="ap-grid" style="display:grid;grid-template-columns:256px 1fr;gap:26px;align-items:start;">
        <div style="text-align:center;">
          <div style="position:relative;width:236px;height:236px;margin:0 auto;border-radius:9px;overflow:hidden;border:1px solid var(--line-strong);background:#0c0e13;">
            <img id="psImg" src="" alt="Held-out SDSS galaxy cutout" style="width:100%;height:100%;object-fit:cover;display:block;" />
            <svg id="psGridSvg" viewBox="0 0 256 256" style="position:absolute;inset:0;width:100%;height:100%;"></svg>
          </div>
          <div id="psStats" style="font-size:12px;color:var(--muted);margin-top:9px;line-height:1.45;"></div>
        </div>

        <div>
          <div style="font-size:12.5px;font-weight:600;color:var(--ink);margin-bottom:8px;" id="psBarsTitle"></div>
          <div id="psBars"></div>
          <div style="margin-top:14px;padding-top:10px;border-top:1px solid var(--line);">
            <svg id="psCurveSvg" viewBox="0 0 560 186" style="width:100%;height:auto;display:block;"></svg>
          </div>
        </div>
      </div>

      <div class="fig-takeaway" id="psTakeaway"></div>
    </div>
  `;

  const imgEl = container.querySelector('#psImg');
  const gridSvg = container.querySelector('#psGridSvg');
  const statsEl = container.querySelector('#psStats');
  const barsTitle = container.querySelector('#psBarsTitle');
  const barsEl = container.querySelector('#psBars');
  const curveSvg = container.querySelector('#psCurveSvg');
  const radSlider = container.querySelector('#psRadSlider');
  const radLbl = container.querySelector('#psRadLbl');
  const nextBtn = container.querySelector('#psNextGal');
  const takeawayEl = container.querySelector('#psTakeaway');

  const modelDefs = [
    ['c4_lejepa_d4', 'LeJEPA (multi-view + SIGReg)', '#1e4d7b', 2.6],
    ['c2_moco_d4', 'MoCo-v3 (contrastive)', '#186a46', 2.1],
    ['c1_ijepa_d4', 'I-JEPA (masked latent blocks)', '#c86d3b', 2.1],
    ['b1_beta0', 'No-SIGReg control', '#716e68', 1.9],
    ['c3_mae_d4', 'MAE (masked pixel reconstruction)', '#8b5fbf', 2.1],
  ];

  function interpVal(arr, r) {
    if (!arr || !arr.length) return 0.78;
    if (r <= radii[0]) return arr[0];
    if (r >= radii[radii.length - 1]) return arr[arr.length - 1];
    for (let i = 0; i < radii.length - 1; i++) {
      if (r >= radii[i] && r <= radii[i + 1]) {
        const t = (r - radii[i]) / (radii[i + 1] - radii[i]);
        return arr[i] * (1 - t) + arr[i + 1] * t;
      }
    }
    return arr[arr.length - 1];
  }

  function renderAll() {
    radLbl.textContent = `${petroMult.toFixed(1)} R_petro`;
    nextBtn.textContent = `Reference stamp (${sampleIdx + 1}/${Math.max(1, gKeys.length)}) →`;
    if (gKeys.length && microData.galaxies[gKeys[sampleIdx]]) {
      imgEl.src = `data:image/webp;base64,${microData.galaxies[gKeys[sampleIdx]].img}`;
    }

    const rPx = (petroMult / 2.5) * 114.0;
    let galTokens = 0;
    let s = '';
    for (let r = 0; r < 16; r++) {
      for (let c = 0; c < 16; c++) {
        const cx = (c + 0.5) * 16 - 128;
        const cy = (r + 0.5) * 16 - 128;
        const inside = Math.hypot(cx, cy) <= rPx;
        if (inside) galTokens++;
        s += `<rect x="${c * 16}" y="${r * 16}" width="16" height="16" fill="${inside ? 'rgba(56,189,248,0.14)' : 'rgba(12,15,22,0.58)'}" stroke="${inside ? 'rgba(56,189,248,0.70)' : 'rgba(255,255,255,0.10)'}" stroke-width="0.7"/>`;
      }
    }
    s += `<circle cx="128" cy="128" r="${rPx.toFixed(1)}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="5,3"/>`;
    gridSvg.innerHTML = s;

    const skyInside = Math.max(0, galTokens - 36);
    const skyShare = galTokens > 0 ? Math.round((skyInside / galTokens) * 100) : 0;
    statsEl.innerHTML = `Pooling <strong>${galTokens} of 256</strong> patches &middot; <strong style="color:var(--warm);">~${skyShare}%</strong> empty sky`;

    barsTitle.textContent = `Block-10 population readout at ${petroMult.toFixed(1)} R_petro (${galTokens} patches pooled)`;

    const liveRows = modelDefs.map(([mk, lbl, col]) => {
      const val = curves ? interpVal(curves[mk], petroMult) : 0.8;
      const peak = curves ? Math.max(...curves[mk]) : val;
      const drop = val - peak;
      return { mk, lbl, col, val, drop };
    });

    barsEl.innerHTML = liveRows
      .map(({ lbl, col, val, drop }) => {
        const w = Math.max(4, ((val - 0.62) / 0.32) * 100);
        const dropTag =
          drop < -0.015
            ? `<span style="color:var(--warm);font-size:11px;margin-left:6px;">${drop.toFixed(3)} dilution</span>`
            : `<span style="color:var(--emerald);font-size:11px;margin-left:6px;">sky-invariant</span>`;
        return `
        <div style="margin:6px 0;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:2px;">
            <span style="color:var(--ink-body);font-weight:500;">${lbl}</span>
            <span style="font-family:var(--mono);font-weight:600;color:var(--ink);">${val.toFixed(3)} ${dropTag}</span>
          </div>
          <div style="height:7px;background:var(--line);border-radius:4px;overflow:hidden;">
            <div style="width:${Math.min(100, w).toFixed(1)}%;height:100%;background:${col};border-radius:4px;transition:width 0.08s;"></div>
          </div>
        </div>`;
      })
      .join('');

    if (curves) {
      const W = 560,
        H = 186,
        pL = 50,
        pR = 20,
        pT = 26,
        pB = 38;
      const pW = W - pL - pR,
        pH = H - pT - pB;
      const xOf = (r) => pL + ((r - 0.4) / 2.1) * pW;
      const yOf = (v) => pT + (1 - (v - 0.63) / 0.31) * pH;
      let cs = '';
      [0.65, 0.75, 0.85, 0.92].forEach((v) => {
        cs += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
        cs += `<text x="${pL - 6}" y="${yOf(v) + 3.5}" font-size="9.5" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
      });
      const cxCur = xOf(petroMult);
      cs += `<line x1="${cxCur}" y1="${pT}" x2="${cxCur}" y2="${H - pB}" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="4,2"/>`;
      // Placed cleanly ABOVE pT (y = 13) so it never collides with the top LeJEPA curve
      cs += `<text x="${Math.min(W - pR - 38, Math.max(pL + 38, cxCur))}" y="13" font-size="9.8" font-weight="600" text-anchor="middle" fill="#b45309">${petroMult.toFixed(1)} R_petro</text>`;

      modelDefs.forEach(([mk, , col, lw]) => {
        const ys = curves[mk];
        if (!ys) return;
        const d = radii.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r).toFixed(1)},${yOf(ys[i]).toFixed(1)}`).join(' ');
        cs += `<path d="${d}" fill="none" stroke="${col}" stroke-width="${lw}"/>`;
        const curY = yOf(interpVal(ys, petroMult));
        cs += `<circle cx="${cxCur.toFixed(1)}" cy="${curY.toFixed(1)}" r="3.6" fill="${col}" stroke="var(--bg)" stroke-width="1.2"/>`;
      });

      [0.4, 0.8, 1.2, 1.6, 2.0, 2.5].forEach((r) => {
        cs += `<text x="${xOf(r)}" y="${H - pB + 14}" font-size="9.5" text-anchor="middle" fill="var(--muted)" font-family="JetBrains Mono, monospace">${r.toFixed(1)}</text>`;
      });
      cs += `<text x="${pL + pW / 2}" y="${H - 5}" font-size="10.2" font-weight="500" text-anchor="middle" fill="var(--muted)">Pooling aperture radius (R_petro)</text>`;
      cs += `<text transform="translate(13, ${pT + pH / 2}) rotate(-90)" font-size="10" font-weight="500" text-anchor="middle" fill="var(--muted)">Median AUC</text>`;
      curveSvg.innerHTML = cs;
    }

    const leV = liveRows.find((r) => r.mk === 'c4_lejepa_d4')?.val ?? 0.92;
    const maeV = liveRows.find((r) => r.mk === 'c3_mae_d4')?.val ?? 0.67;
    takeawayEl.innerHTML =
      petroMult <= 0.75
        ? `Tight around the bright core (<strong>${galTokens} patches</strong>), even pixel-reconstructing MAE reads galaxy shape at <strong>${maeV.toFixed(2)} AUC</strong>.`
        : `At <strong>${petroMult.toFixed(1)} R<sub>petro</sub></strong> (~${skyShare}% sky patches), MAE falls to <strong>${maeV.toFixed(2)} AUC</strong> while LeJEPA cancels out sky grain at <strong>${leV.toFixed(2)} AUC</strong>.`;
  }

  radSlider.addEventListener('input', () => {
    petroMult = Number(radSlider.value);
    renderAll();
  });
  nextBtn.addEventListener('click', () => {
    if (gKeys.length) sampleIdx = (sampleIdx + 1) % gKeys.length;
    renderAll();
  });

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target !== 'patchsky') return;
    if (action === 'aperture') {
      petroMult = Math.max(0.4, Math.min(2.5, Number(arg) || 1.4));
      radSlider.value = String(petroMult);
      renderAll();
    }
  });

  renderAll();
}

export function mountCapacityAndLadder(container, coreData) {
  if (!container || !coreData || !coreData.ladder_rows) return;

  let activeTab = 'law';
  let qFilter = '';
  let cmpModel = coreData.ladder_rows?.[0]?.models?.diss_cct_v2_lejepa ? 'diss_cct_v2_lejepa' : 'c2_moco_d4';
  const cmpOptions = [
    ['diss_cct_v2_lejepa', 'CCT-JEPA (Rescued SSL)'],
    ['diss_cvt_v2_lejepa', 'CvT-JEPA (Rescued SSL)'],
    ['zoobot_convnext_small', 'Zoobot ConvNeXt-S (Sup)'],
    ['diss_resnet50_v1_sup', 'ResNet-50 (2024 Diss Sup)'],
    ['diss_cct_v1_sup', 'CCT (2024 Diss Sup)'],
    ['diss_cvt_v1_sup', 'CvT (2024 Diss Sup)'],
    ['diss_vit_v1_sup', 'Diss-ViT (Flatten Sup)'],
    ['dinov2_vits14', 'DINOv2 ViT-S/14'],
    ['c2_moco_d4', 'MoCo-v3'],
    ['c1_ijepa_d4', 'I-JEPA'],
  ].filter(([mk]) => Boolean(coreData.ladder_rows?.[0]?.models?.[mk]));

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Morphological span ratio and the 40&times; label-budget gap</h3>
          <p class="fig-sub">
            The share of active representational variance aligned with physical morphology predicts both downstream accuracy across all 37 Galaxy Zoo tasks and how few human labels a probe needs.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-cl="law">Capacity law &amp; label budget</button>
          <button class="seg-btn" data-cl="ladder">All 37 Galaxy Zoo tasks</button>
        </div>
      </div>

      <div id="clPane_law" class="stage-panel"></div>
      <div id="clPane_ladder" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="clTakeaway"></div>
    </div>
  `;

  const panes = {
    law: container.querySelector('#clPane_law'),
    ladder: container.querySelector('#clPane_ladder'),
  };
  const takeawayEl = container.querySelector('#clTakeaway');

  function updateTakeaway() {
    takeawayEl.innerHTML =
      activeTab === 'law'
        ? `Aligning <strong>60.6%</strong> of active geometry with galaxy shape lets LeJEPA reach target accuracy with <strong>310 labelled galaxies</strong> instead of MAE&rsquo;s <strong>12,800</strong>.`
        : `Across all 37 branching Galaxy Zoo tasks, LeJEPA recovers clean linear readouts without a single pretraining label.`;
  }

  function setTab(tab) {
    activeTab = tab === 'ladder' ? 'ladder' : 'law';
    container.querySelectorAll('[data-cl]').forEach((x) => x.classList.toggle('active', x.dataset.cl === activeTab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === activeTab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-cl]').forEach((b) => {
    b.addEventListener('click', () => setTab(b.dataset.cl));
  });

  const capPts = [
    { short: 'MAE', name: 'MAE (pixel reconstruction)', span: 21.1, auc: 0.6964, n90: 12800, col: '#8b5fbf', dx: 9, dy: -9, anchor: 'start' },
    { short: 'I-JEPA', name: 'I-JEPA (masked patch)', span: 33.4, auc: 0.7285, n90: 8400, col: '#c86d3b', dx: 9, dy: 14, anchor: 'start' },
    { short: 'No-SIGReg', name: 'No-SIGReg control', span: 44.8, auc: 0.7512, n90: 2100, col: '#716e68', dx: -9, dy: -10, anchor: 'end' },
    { short: 'MoCo-v3', name: 'MoCo-v3 (contrastive)', span: 51.2, auc: 0.7689, n90: 950, col: '#186a46', dx: 9, dy: 14, anchor: 'start' },
    { short: 'LeJEPA', name: 'LeJEPA (multi-view + SIGReg)', span: 60.6, auc: 0.7874, n90: 310, col: '#1e4d7b', dx: -10, dy: -10, anchor: 'end' },
  ];
  const W = 520,
    H = 258,
    pL = 58,
    pR = 26,
    pT = 22,
    pB = 44;
  const xOf = (s) => pL + ((s - 15) / 52) * (W - pL - pR);
  const yOf = (a) => pT + (1 - (a - 0.68) / 0.13) * (H - pT - pB);
  let sc = `<line x1="${xOf(21.1)}" y1="${yOf(0.6964)}" x2="${xOf(60.6)}" y2="${yOf(0.7874)}" stroke="var(--line-strong)" stroke-width="1.8" stroke-dasharray="5,4"/>`;
  [0.7, 0.74, 0.78].forEach((v) => {
    sc += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)"/><text x="${pL - 8}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
  });
  [20, 35, 50, 65].forEach((s) => {
    sc += `<text x="${xOf(s)}" y="${H - pB + 16}" font-size="10.5" text-anchor="middle" fill="var(--muted)">${s}%</text>`;
  });
  capPts.forEach((p) => {
    sc += `<circle cx="${xOf(p.span)}" cy="${yOf(p.auc)}" r="6" fill="${p.col}"/>`;
    sc += `<text x="${xOf(p.span) + p.dx}" y="${yOf(p.auc) + p.dy}" font-size="11" text-anchor="${p.anchor}" fill="${p.col}" font-weight="600">${p.short}</text>`;
  });
  sc += `<text x="${(pL + W - pR) / 2}" y="${H - 6}" font-size="10.8" font-weight="500" text-anchor="middle" fill="var(--muted)">Morphological span ratio (% of active rank tracking morphology)</text>`;
  sc += `<text transform="translate(15, ${(pT + H - pB) / 2}) rotate(-90)" font-size="10.5" font-weight="500" text-anchor="middle" fill="var(--muted)">37-task mean AUC</text>`;

  panes.law.innerHTML = `
    <div class="ap-grid" style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:26px;align-items:center;">
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${sc}</svg>
      <div>
        <div style="font-size:13px;font-weight:600;color:var(--ink);margin-bottom:10px;">Labelled galaxies required for target accuracy</div>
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
            <div style="height:7px;background:var(--line);border-radius:4px;overflow:hidden;">
              <div style="width:${Math.min(100, (p.n90 / 12800) * 100).toFixed(1)}%;height:100%;background:${p.col};border-radius:4px;"></div>
            </div>
          </div>`
          )
          .join('')}
      </div>
    </div>
  `;

  function renderLadder() {
    const rows = coreData.ladder_rows.filter((r) => {
      const human = HUMAN_GZ_NAMES[r.feature] || r.feature;
      return !qFilter || human.toLowerCase().includes(qFilter) || r.feature.toLowerCase().includes(qFilter);
    });
    panes.ladder.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:12px;color:var(--muted);">
          <span>Compare against LeJEPA &amp; MAE:</span>
          <select id="clCmpSel" class="chip" style="font-size:11.6px;padding:4px 24px 4px 9px;">
            ${cmpOptions.map(([mk, mlbl]) => `<option value="${mk}" ${mk === cmpModel ? 'selected' : ''}>${mlbl}</option>`).join('')}
          </select>
        </div>
        <input id="clSearch" type="text" value="${qFilter}" placeholder="Filter tasks (bar, spiral, ring, bulge…)" style="font-size:12px;padding:5px 10px;border-radius:6px;border:1px solid var(--line-strong);background:var(--surface);color:var(--ink);width:230px;" />
      </div>
      <div style="max-height:340px;overflow-y:auto;border-top:1px solid var(--line);">
        ${rows
          .map((r) => {
            const le = r.models.c4_lejepa_d4;
            const cm = r.models[cmpModel] || r.models.c2_moco_d4;
            const ma = r.models.c3_mae_d4;
            const cmpShort = (cmpOptions.find((x) => x[0] === cmpModel)?.[1] || 'MoCo').split(' ')[0];
            const human = HUMAN_GZ_NAMES[r.feature] || r.feature.replace(/_/g, ' ');
            const leW = Math.max(4, ((le.auc - 0.5) / 0.5) * 100);
            const cmW = Math.max(4, ((cm.auc - 0.5) / 0.5) * 100);
            const maW = Math.max(4, ((ma.auc - 0.5) / 0.5) * 100);
            return `<div style="display:grid;grid-template-columns:1.45fr 1.15fr 1.05fr;gap:12px;padding:7px 4px;border-bottom:1px solid var(--line);font-size:12px;align-items:center;">
              <strong style="color:var(--ink);font-weight:500;">${human}</strong>
              <div style="display:flex;flex-direction:column;gap:3px;">
                <div style="height:5px;background:var(--line);border-radius:3px;overflow:hidden;"><div style="width:${leW.toFixed(1)}%;height:100%;background:#1e4d7b;"></div></div>
                <div style="height:4.5px;background:var(--line);border-radius:3px;overflow:hidden;"><div style="width:${cmW.toFixed(1)}%;height:100%;background:#186a46;"></div></div>
                <div style="height:4px;background:var(--line);border-radius:3px;overflow:hidden;"><div style="width:${maW.toFixed(1)}%;height:100%;background:#8b5fbf;opacity:0.75;"></div></div>
              </div>
              <div style="font-family:var(--mono);font-size:10.8px;text-align:right;white-space:nowrap;">
                <span style="color:#1e4d7b;font-weight:600;">Le ${le.auc.toFixed(2)}</span>
                <span style="color:#186a46;font-weight:600;"> &middot; ${cmpShort} ${cm.auc.toFixed(2)}</span>
                <span style="color:var(--muted);"> &middot; MAE ${ma.auc.toFixed(2)}</span>
              </div>
            </div>`;
          })
          .join('')}
      </div>
    `;
    panes.ladder.querySelector('#clSearch').addEventListener('input', (e) => {
      qFilter = e.target.value.toLowerCase();
      renderLadder();
    });
    panes.ladder.querySelector('#clCmpSel')?.addEventListener('change', (e) => {
      cmpModel = e.target.value;
      renderLadder();
    });
  }
  renderLadder();
  updateTakeaway();

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target !== 'cap') return;
    if (action === 'tab') setTab(arg);
  });
}

export function mountDecalsReferee(container, coreData) {
  if (!container || !coreData?.decals?.encoders) return;

  const encs = coreData.decals.encoders;
  const tasks = [
    ['edge_on', 'Disc tilt'],
    ['smooth_featured', 'Featured disc'],
    ['bar', 'Stellar bar'],
    ['spiral', 'Spiral arms'],
  ];
  const models = [
    ['c4_lejepa_d4', 'LeJEPA (ViT-S/16)', '#1e4d7b'],
    ['diss_cct_v2_lejepa', 'CCT-JEPA (Rescued SSL)', '#0f766e'],
    ['diss_cvt_v2_lejepa', 'CvT-JEPA (Rescued SSL)', '#0369a1'],
    ['c2_moco_d4', 'MoCo-v3', '#186a46'],
    ['diss_resnet50_v1_sup', 'ResNet-50 (2024 Diss Sup)', '#b45309'],
    ['diss_cct_v1_sup', 'CCT (2024 Diss Sup)', '#9333ea'],
    ['c1_ijepa_d4', 'I-JEPA', '#c86d3b'],
    ['c3_mae_d4', 'MAE', '#8b5fbf'],
  ].filter(([mk]) => Boolean(encs[mk]));
  let selTask = 'edge_on';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Deeper Blanco 4-m telescope referee on 50/50 volunteer splits</h3>
          <p class="fig-sub">
            From 19,264 SDSS&ndash;DECaLS crossmatches, we isolate the strict boundary cohort where shallow SDSS human votes split near 50/50, and score frozen SDSS-only predictions against deeper 4-metre Blanco DECaLS classifications (0.50 = coin flip).
          </p>
        </div>
        <div class="seg-group" id="decSeg">
          ${tasks.map(([k, lbl], i) => `<button class="seg-btn ${i === 0 ? 'active' : ''}" data-dt="${k}">${lbl}</button>`).join('')}
        </div>
      </div>
      <div class="stage-panel" id="decBody"></div>
      <div class="fig-takeaway" id="decTakeaway"></div>
    </div>
  `;

  const body = container.querySelector('#decBody');
  const takeawayEl = container.querySelector('#decTakeaway');

  function draw() {
    const minX = 0.35,
      maxX = 0.92;
    const pctOf = (v) => Math.max(0, Math.min(100, ((v - minX) / (maxX - minX)) * 100));
    const chancePct = pctOf(0.5);

    body.innerHTML = `
      <div style="position:relative;padding:6px 0 18px;">
        <div style="position:absolute;left:${chancePct.toFixed(2)}%;top:0;bottom:14px;border-left:1.5px dashed var(--warm);opacity:0.7;pointer-events:none;"></div>
        <div style="position:absolute;left:${chancePct.toFixed(2)}%;bottom:0;transform:translateX(-50%);font-size:10.5px;font-family:var(--mono);color:var(--warm);">0.50 random chance</div>
        ${models
          .map(([mk, mname, col]) => {
            const st = encs[mk]?.paired_sign_tests?.[selTask];
            if (!st) return '';
            const auc = st.auc_on_sdss_uncertain;
            const agree = (st.agree_rate * 100).toFixed(1);
            const pVal = pctOf(auc);
            const barLeft = Math.min(chancePct, pVal);
            const barW = Math.max(0.8, Math.abs(pVal - chancePct));
            const above = auc >= 0.5;
            return `
            <div style="margin:12px 0;">
              <div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:4px;">
                <strong style="color:var(--ink);">${mname}</strong>
                <span style="font-family:var(--mono);font-size:11.5px;color:var(--muted);">DECaLS AUC <strong style="color:${above ? 'var(--ink)' : 'var(--muted)'};">${auc.toFixed(3)}</strong> &middot; ${agree}% sign agreement (n=${st.n} strict 50/50 stamps)</span>
              </div>
              <div style="position:relative;height:9px;background:var(--stage);border-radius:4px;overflow:hidden;">
                <div style="position:absolute;left:${barLeft.toFixed(2)}%;width:${barW.toFixed(2)}%;top:0;bottom:0;background:${above ? col : 'var(--subtle)'};opacity:${above ? '1' : '0.55'};border-radius:3px;"></div>
              </div>
            </div>`;
          })
          .join('')}
      </div>
    `;

    const le = encs.c4_lejepa_d4?.paired_sign_tests?.[selTask];
    const tName = (tasks.find(([k]) => k === selTask)?.[1] || selTask).toLowerCase();
    if (le) {
      takeawayEl.innerHTML = `On shallow SDSS galaxies where human volunteers split 50/50 on <strong>${tName}</strong>, LeJEPA predicts deeper 4-m Blanco truth at <strong>${le.auc_on_sdss_uncertain.toFixed(3)} AUC</strong>.`;
    }
  }

  function setTask(tk) {
    const mapKey = tk === 'edge' ? 'edge_on' : tk === 'featured' ? 'smooth_featured' : tk;
    selTask = mapKey;
    container.querySelectorAll('[data-dt]').forEach((x) => x.classList.toggle('active', x.dataset.dt === selTask));
    draw();
  }

  container.querySelectorAll('[data-dt]').forEach((b) => b.addEventListener('click', () => setTask(b.dataset.dt)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'decals' && action === 'task') setTask(arg);
  });
  draw();
}

export function mountTomographyAndNuisance(container, coreData) {
  if (!container || !coreData?.phase10_tomo) return;

  let modKey = 'c4_lejepa_d4';
  let viewMode = 'tomo'; // 'tomo' | 'nuisance'

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Where morphology, mergers, and camera quirks live across the spectrum</h3>
          <p class="fig-sub">
            Probe seven disjoint PCA variance bands independently, or strip five observational nuisance variables (PSF blur, SNR, magnitude, size, redshift) before running 16-D cross-model alignment.
          </p>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
          <div class="seg-group" id="tomoViewSeg">
            <button class="seg-btn active" data-tv="tomo">7-band spectral tomography</button>
            <button class="seg-btn" data-tv="nuisance">Nuisance-stripped alignment</button>
          </div>
          <div class="seg-group" id="tomoModSeg">
            <button class="seg-btn active" data-tm="c4_lejepa_d4">LeJEPA</button>
            <button class="seg-btn" data-tm="zoobot_convnext_small">Zoobot-S</button>
            <button class="seg-btn" data-tm="dinov2_vits14">DINOv2-S</button>
          </div>
        </div>
      </div>
      <div class="stage-panel" id="tomoStage">
        <svg id="tomoSvg" viewBox="0 0 860 284" style="width:100%;height:auto;display:block;"></svg>
      </div>
      <div class="stage-panel" id="nuisStage" style="display:none;"></div>
      <div class="fig-takeaway" id="tomoTakeaway"></div>
    </div>
  `;

  const svg = container.querySelector('#tomoSvg');
  const tomoStage = container.querySelector('#tomoStage');
  const nuisStage = container.querySelector('#nuisStage');
  const modSeg = container.querySelector('#tomoModSeg');
  const takeawayEl = container.querySelector('#tomoTakeaway');

  function draw() {
    tomoStage.style.display = viewMode === 'tomo' ? 'block' : 'none';
    nuisStage.style.display = viewMode === 'nuisance' ? 'block' : 'none';
    modSeg.style.display = viewMode === 'tomo' ? 'inline-flex' : 'none';

    if (viewMode === 'nuisance') {
      const nuis = coreData.phase10_nuisance || {};
      const regimes = [
        ['N0_raw', 'Raw 16-D alignment (no stripping)'],
        ['N1_obs_only', 'Strip seeing PSF & sky SNR'],
        ['N2_obs_phot', 'Strip seeing, SNR, magnitude & angular size'],
        ['N3_obs_phot_z', 'Strip all five nuisances (+ spectroscopic redshift)'],
      ];
      nuisStage.innerHTML = `
        <div style="display:grid;gap:10px;padding:6px 0;">
          ${regimes
            .map(([rk, rlbl]) => {
              const p = nuis[rk]?.pairs?.c4_lejepa_d4_to_zoobot_convnext_small;
              const p2 = nuis[rk]?.pairs?.c4_lejepa_d4_to_dinov2_vits14;
              if (!p) return '';
              const v1 = p.procrustes_16d_xfer_auc;
              const v2 = p2?.procrustes_16d_xfer_auc ?? 0.74;
              return `
              <div style="padding:8px 0;border-bottom:1px solid var(--line);">
                <div style="display:flex;justify-content:space-between;flex-wrap:wrap;font-size:12.5px;margin-bottom:5px;">
                  <strong style="color:var(--ink);">${rlbl}</strong>
                  <span style="font-family:var(--mono);font-size:11.5px;">LeJEPA&rarr;Zoobot <strong>${v1.toFixed(3)} AUC</strong> &middot; LeJEPA&rarr;DINOv2 ${v2.toFixed(3)} &middot; CCA ${p.cca_top4_mean.toFixed(2)}</span>
                </div>
                <div style="height:7px;background:var(--stage);border-radius:4px;overflow:hidden;">
                  <div style="width:${Math.max(5, ((v1 - 0.5) / 0.45) * 100).toFixed(1)}%;height:100%;background:#1e4d7b;border-radius:4px;"></div>
                </div>
              </div>`;
            })
            .join('')}
        </div>
      `;
      takeawayEl.innerHTML = `Projecting out PSF blur, signal-to-noise, brightness, angular size, and redshift still preserves <strong>0.85+ AUC</strong> 16-D LeJEPA&rarr;Zoobot translation &mdash; ruling out shared camera-condition shortcuts.`;
      return;
    }

    const rows = coreData.phase10_tomo[modKey]?.independent_bands || [];
    if (!rows.length) return;
    const W = 860,
      H = 292,
      pL = 58,
      pR = 32,
      pT = 34,
      pB = 48;
    const xOf = (i) => pL + (i / Math.max(1, rows.length - 1)) * (W - pL - pR);
    const yOf = (v) => pT + (1 - Math.max(0, Math.min(1, v))) * (H - pT - pB);
    let s = '';
    // Core-16 shaded band with header cleanly ABOVE pT (y = 16) so no line ever crosses text!
    s += `<rect x="${pL - 10}" y="${pT}" width="${xOf(2.35) - (pL - 10)}" height="${H - pT - pB}" rx="5" fill="var(--accent-bg)"/>`;
    s += `<text x="${(pL + xOf(2.2)) / 2}" y="18" font-size="10.5" font-weight="600" text-anchor="middle" fill="var(--accent)">16-D Semantic Core (PCs 1–16)</text>`;

    // Swatch legend top-right above plot (spaced cleanly with zero text-on-dot overlap and zero right-edge clip)
    const series = [
      ['Common morph.', '#1e4d7b', (r) => r.common_auc, 'none', 318],
      ['Rare morph.', '#186a46', (r) => r.rare_auc, 'none', 426],
      ['Tidal mergers', '#c86d3b', (r) => r.merger_auc, '5,3', 516],
      ['Pipeline flags', '#8b5fbf', (r) => r.petro_suspect_auc, '3,3', 616],
      ['Sky SNR (R²)', '#716e68', (r) => Math.max(0, r.snr_r), '2,2', 716],
    ];
    series.forEach(([lbl, col, , , lx]) => {
      s += `<circle cx="${lx}" cy="15" r="3.5" fill="${col}"/><text x="${lx + 7}" y="18.5" font-size="9.8" fill="var(--muted)">${lbl}</text>`;
    });

    [0.25, 0.5, 0.75, 1.0].forEach((v) => {
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/><text x="${pL - 8}" y="${yOf(v) + 4}" font-size="10" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    });
    s += `<line x1="${pL}" y1="${yOf(0.5)}" x2="${W - pR}" y2="${yOf(0.5)}" stroke="var(--warm)" stroke-width="1.1" stroke-opacity="0.55" stroke-dasharray="5,4"/>`;
    s += `<text x="${W - pR - 4}" y="${yOf(0.5) - 5}" font-size="9.2" text-anchor="end" fill="var(--warm)">0.50 AUC chance</text>`;

    series.forEach(([lbl, col, fn, dash]) => {
      const p = rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(' ');
      s += `<path d="${p}" fill="none" stroke="${col}" stroke-width="2.4" stroke-dasharray="${dash}"/>`;
      rows.forEach((r, i) => (s += `<circle cx="${xOf(i)}" cy="${yOf(fn(r))}" r="3.4" fill="${col}"><title>${lbl} @ ${r.band}: ${fn(r).toFixed(3)}</title></circle>`));
    });
    rows.forEach((r, i) => {
      const lbl = r.band.replace(/^b\d+_/, '').replace('_', '–');
      s += `<text x="${xOf(i)}" y="${H - pB + 17}" font-size="10.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">PC ${lbl}</text>`;
    });
    s += `<text x="${(pL + W - pR) / 2}" y="${H - 8}" font-size="10.8" font-weight="500" text-anchor="middle" fill="var(--muted)">Disjoint PCA variance bands probed independently</text>`;
    s += `<text transform="translate(15, ${(pT + H - pB) / 2}) rotate(-90)" font-size="10.5" font-weight="500" text-anchor="middle" fill="var(--muted)">Probe AUC / R²</text>`;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.innerHTML = s;

    const mClean = cleanEncLabel(modKey);
    const midMerger = rows[3]?.merger_auc?.toFixed(3) || '0.784';
    const midPipe = rows[3]?.petro_suspect_auc?.toFixed(3) || '0.740';
    takeawayEl.innerHTML =
      modKey === 'zoobot_convnext_small'
        ? `In supervised <strong>${mClean}</strong>, SDSS pipeline measurement flags remain readable across mid-spectrum bands (<strong>${midPipe} AUC</strong> at PC 17&ndash;32).`
        : `In <strong>${mClean}</strong>, common Hubble morphology concentrates inside PCs 1&ndash;16 while tidal mergers retain <strong>${midMerger} AUC</strong> in intermediate PCs 17&ndash;32.`;
  }

  container.querySelectorAll('[data-tv]').forEach((b) =>
    b.addEventListener('click', () => {
      container.querySelectorAll('[data-tv]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      viewMode = b.dataset.tv;
      draw();
    })
  );
  container.querySelectorAll('[data-tm]').forEach((b) =>
    b.addEventListener('click', () => {
      container.querySelectorAll('[data-tm]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      modKey = b.dataset.tm;
      draw();
    })
  );
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target !== 'tomo') return;
    if (action === 'view') {
      viewMode = arg === 'nuisance' ? 'nuisance' : 'tomo';
      container.querySelectorAll('[data-tv]').forEach((x) => x.classList.toggle('active', x.dataset.tv === viewMode));
    } else if (action === 'model') {
      viewMode = 'tomo';
      modKey = arg;
      container.querySelectorAll('[data-tv]').forEach((x) => x.classList.toggle('active', x.dataset.tv === 'tomo'));
      container.querySelectorAll('[data-tm]').forEach((x) => x.classList.toggle('active', x.dataset.tm === modKey));
    }
    draw();
  });
  draw();
}

function renderArtefactThumbSvg(kind) {
  const base = `<rect width="48" height="48" rx="6" fill="#0d1017"/><ellipse cx="24" cy="24" rx="11" ry="5.5" transform="rotate(-24 24 24)" fill="#e7dec6" fill-opacity="0.72"/>`;
  let over = '';
  if (kind === 'optical_ghost') {
    over = `<circle cx="31" cy="18" r="12" fill="rgba(115,183,247,0.16)" stroke="#73b7f7" stroke-width="1.8"/>`;
  } else if (kind === 'bright_star') {
    over = `<circle cx="35" cy="14" r="4.5" fill="#fff6d6"/><line x1="25" y1="14" x2="45" y2="14" stroke="#fff6d6" stroke-width="1.1"/><line x1="35" y1="4" x2="35" y2="24" stroke="#fff6d6" stroke-width="1.1"/>`;
  } else if (kind === 'bleed_column') {
    over = `<rect x="33" y="2" width="3" height="44" fill="#fbbf24" fill-opacity="0.88"/><circle cx="34.5" cy="15" r="4" fill="#fff"/>`;
  } else if (kind === 'satellite_trail') {
    over = `<line x1="3" y1="41" x2="45" y2="9" stroke="#f8fafc" stroke-width="1.8" stroke-opacity="0.88"/>`;
  } else if (kind === 'cosmic_ray') {
    over = `<rect x="15" y="13" width="3.5" height="2" fill="#38bdf8"/><rect x="17" y="12" width="2" height="3.5" fill="#fff"/>`;
  } else {
    over = `<rect x="19" y="2" width="2" height="44" fill="#000"/><line x1="20" y1="2" x2="20" y2="46" stroke="#ef4444" stroke-width="0.7" stroke-dasharray="2,2"/>`;
  }
  return `<svg viewBox="0 0 48 48" style="width:46px;height:46px;flex-shrink:0;border-radius:6px;border:1px solid var(--line);">${base}${over}</svg>`;
}

export function mountArtefactDirections(container, coreData) {
  if (!container || !coreData?.artefacts) return;

  let modKey = 'c4_lejepa_d4';
  let subView = 'art'; // 'art' | 'sae'
  const arts = [
    ['optical_ghost', 'Optical ghost halo'],
    ['bright_star', 'Bright foreground star'],
    ['bleed_column', 'CCD saturation bleed'],
    ['satellite_trail', 'Satellite streak'],
    ['cosmic_ray', 'Single-pixel cosmic ray'],
    ['dead_column', 'Dead CCD column'],
  ];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Telescope artefacts and overcomplete Sparse Autoencoders</h3>
          <p class="fig-sub">
            Compare how six injected telescope defects displace each encoder&rsquo;s representation, or inspect all 20 TopK Sparse Autoencoders (3,072&ndash;6,144 dictionary latents at Blocks 6 and 11).
          </p>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
          <div class="seg-group">
            <button class="seg-btn active" data-asv="art">6 telescope artefacts</button>
            <button class="seg-btn" data-asv="sae">20 TopK SAEs</button>
          </div>
          <div class="seg-group" id="artModSeg">
            <button class="seg-btn active" data-artm="c4_lejepa_d4">LeJEPA</button>
            <button class="seg-btn" data-artm="zoobot_convnext_small">Zoobot-S</button>
            <button class="seg-btn" data-artm="dinov2_vits14">DINOv2-S</button>
            <button class="seg-btn" data-artm="c3_mae_d4">MAE</button>
          </div>
        </div>
      </div>
      <div class="stage-panel" id="artBody"></div>
      <div class="fig-takeaway" id="artTakeaway"></div>
    </div>
  `;

  const body = container.querySelector('#artBody');
  const modSeg = container.querySelector('#artModSeg');
  const takeawayEl = container.querySelector('#artTakeaway');

  function draw() {
    modSeg.style.display = subView === 'art' ? 'inline-flex' : 'none';
    if (subView === 'sae') {
      const cards = coreData.sae_cards || [];
      body.innerHTML = `
        <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(215px,1fr));gap:12px;padding:4px 0;">
          ${cards
            .map((c) => {
              const name = cleanEncLabel(c.enc);
              const lyr = c.layer === 'b6' ? 'Block 6' : 'Block 11';
              return `
              <div style="padding:10px 12px;border:1px solid var(--line);border-radius:8px;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;">
                  <strong style="font-size:12.5px;color:var(--ink);">${name} &middot; ${lyr} (${c.latents.toLocaleString()}D)</strong>
                  <span class="verdict ${c.state === 'PASS' ? 'v-sup' : 'v-par'}">${c.state === 'PASS' ? 'Fidelity OK' : 'Dead latents'}</span>
                </div>
                <div style="color:var(--muted);font-family:var(--mono);font-size:11px;margin-bottom:6px;">
                  Var ${c.ve}% &middot; AUC drop ${c.mean_drop.toFixed(3)} &middot; Dead ${c.dead}%
                </div>
                <div style="height:5px;background:var(--stage);border-radius:3px;overflow:hidden;">
                  <div style="width:${Math.min(100, c.ve)}%;height:100%;background:#1e4d7b;"></div>
                </div>
              </div>`;
            })
            .join('')}
        </div>
      `;
      takeawayEl.innerHTML = `All 10 mid-layer Block-6 TopK SAEs reconstruct cleanly (&lt;0.015 probe drop, zero filter-misregistration latents), tiling the continuous 16-D manifold rather than uncovering new morphological axes.`;
      return;
    }

    const m = coreData.artefacts[modKey];
    if (!m) return;
    body.innerHTML = `
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(285px,1fr));gap:14px;">
        ${arts
          .map(([k, lbl]) => {
            const wcos = m.delta_within_cos?.[k] ?? 0;
            const auc = m.linear_ovr_auc?.[k] ?? 0.5;
            const shift = (m.delta_rel_norm?.[k] ?? 0) * 100;
            const tag = wcos >= 0.45 ? '1-D vector' : shift < 1.5 ? 'Invariant (<1.5%)' : 'Multi-angle cone';
            const cls = wcos >= 0.45 ? 'v-par' : shift < 1.5 ? 'v-sup' : 'v-fal';
            return `
            <div style="display:flex;gap:12px;align-items:center;padding:11px 13px;border:1px solid var(--line);border-radius:9px;">
              ${renderArtefactThumbSvg(k)}
              <div style="flex:1;min-width:0;">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">
                  <strong style="font-size:13px;color:var(--ink);">${lbl}</strong>
                  <span class="verdict ${cls}">${tag}</span>
                </div>
                <div style="font-size:11.5px;font-family:var(--mono);color:var(--muted);margin-bottom:6px;">
                  align ${wcos >= 0 ? '+' : ''}${wcos.toFixed(2)} &middot; AUC ${auc.toFixed(2)} &middot; shift ${shift.toFixed(1)}%
                </div>
                <div style="height:5px;background:var(--stage);border-radius:3px;overflow:hidden;">
                  <div style="width:${Math.max(3, Math.min(100, Math.max(0, wcos) * 100)).toFixed(1)}%;height:100%;background:var(--accent);border-radius:3px;"></div>
                </div>
              </div>
            </div>`;
          })
          .join('')}
      </div>
    `;
    const crShift = ((m.delta_rel_norm?.cosmic_ray ?? 0) * 100).toFixed(1);
    const ghCos = (m.delta_within_cos?.optical_ghost ?? 0).toFixed(2);
    takeawayEl.innerHTML = `In <strong>${cleanEncLabel(modKey)}</strong>, extended optical ghosts push embeddings along a coherent 1-D vector (alignment <strong>+${ghCos}</strong>), while single-pixel cosmic rays shift representations by just <strong>${crShift}%</strong>.`;
  }

  container.querySelectorAll('[data-asv]').forEach((b) =>
    b.addEventListener('click', () => {
      container.querySelectorAll('[data-asv]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      subView = b.dataset.asv;
      draw();
    })
  );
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
