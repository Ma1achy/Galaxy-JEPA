/**
 * Phase 12 — Visual Computational Equivalence Studio (SVG charts, visual heatmaps & verdict cards).
 */

export function mountPhase12(container, p12a, p12b) {
  if (!container) return;

  const hasAtlas = Boolean(p12a?.p12_1_cross_layer_atlas);
  const hasAsym = Boolean(p12a?.p12_2_asymmetry_diagnostics);
  const hasComm = Boolean(p12b?.p12_3_commutation);

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Phase 12 — Computational Equivalence, Asymmetry &amp; Falsifications</h3>
          <p class="fig-sub">
            Evaluated on an untouched confirmation split (zero overlap with Phases 7–11). Switch views to inspect where independently trained models implement identical Core-16 transformations — and where spatial shortcuts diverge.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-p12="comm">Commutation</button>
          <button class="seg-btn" data-p12="displaced">Displaced Galaxy</button>
          <button class="seg-btn" data-p12="atlas">6&times;6 Layer Atlas</button>
          <button class="seg-btn" data-p12="asym">Asymmetry</button>
          <button class="seg-btn" data-p12="verdicts">Verdicts</button>
        </div>
      </div>

      <div id="p12Pane_comm" class="stage-panel"></div>
      <div id="p12Pane_displaced" class="stage-panel" style="display:none;"></div>
      <div id="p12Pane_atlas" class="stage-panel" style="display:none;"></div>
      <div id="p12Pane_asym" class="stage-panel" style="display:none;"></div>
      <div id="p12Pane_verdicts" class="stage-panel" style="display:none;"></div>
    </div>
  `;

  const panes = {
    comm: container.querySelector('#p12Pane_comm'),
    displaced: container.querySelector('#p12Pane_displaced'),
    atlas: container.querySelector('#p12Pane_atlas'),
    asym: container.querySelector('#p12Pane_asym'),
    verdicts: container.querySelector('#p12Pane_verdicts'),
  };
  container.querySelectorAll('[data-p12]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-p12]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      Object.entries(panes).forEach(([k, el]) => {
        el.style.display = k === btn.dataset.p12 ? 'block' : 'none';
      });
    });
  });

  // 1. Computational Commutation SVG Curve (Core-16 vs Res-368 vs Random Null)
  if (hasComm) {
    const rows = p12b.p12_3_commutation.per_layer;
    const W = 840,
      H = 285,
      padL = 66,
      padR = 24,
      padT = 20,
      padB = 52;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (i) => padL + (i / 10) * pW;
    const yOf = (v) => padT + (1 - Math.min(2.5, v) / 2.5) * pH;
    let s = '';
    [0, 0.5, 1.0, 1.5, 2.0].forEach((v) => {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 8}" y="${yOf(v) + 4}" font-size="11" text-anchor="end" fill="var(--muted)">${v.toFixed(1)}</text>`;
    });
    const mk = (fn) => rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(' ');
    s += `<path d="${mk((r) => r.e_random_null16)}" fill="none" stroke="var(--subtle)" stroke-width="2" stroke-dasharray="4,4"/>`;
    s += `<path d="${mk((r) => r.e_res368)}" fill="none" stroke="var(--warm)" stroke-width="2.5" stroke-dasharray="6,4"/>`;
    s += `<path d="${mk((r) => r.e_core16_proc)}" fill="none" stroke="var(--accent)" stroke-width="3.2"/>`;
    s += `<path d="${mk((r) => r.e_core16_ridge)}" fill="none" stroke="var(--emerald)" stroke-width="2.4"/>`;
    rows.forEach((r, i) => {
      s += `<circle cx="${xOf(i)}" cy="${yOf(r.e_core16_proc)}" r="3.8" fill="var(--accent)"><title>b${r.block}→b${r.block + 1}: Core16 E=${r.e_core16_proc} (cos=${r.core16_path_cos}), Res368 E=${r.e_res368}</title></circle>`;
      s += `<text x="${xOf(i)}" y="${H - padB + 17}" font-size="10.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">b${i}&rarr;${i + 1}</text>`;
    });
    s += `<text x="${padL + pW / 2}" y="${H - 18}" font-size="11.2" font-weight="600" text-anchor="middle" fill="var(--ink)">X-Axis: Transformer Layer Transition (&ell; &rarr; &ell;+1 across all 12 blocks)</text>`;
    s += `<text x="${padL + pW / 2}" y="${H - 4}" font-size="10.6" text-anchor="middle" fill="var(--muted)">Blue: Core-16 Procrustes &middot; Emerald: Core-16 Ridge &middot; Dashed Terracotta: Residual-368 &middot; Dotted Grey: Random Null</text>`;
    s += `<text transform="translate(16, ${padT + pH / 2}) rotate(-90)" font-size="11" font-weight="600" text-anchor="middle" fill="var(--ink)">Y: Commutation Error E_&ell; (0=exact)</text>`;
    panes.comm.innerHTML = `
      <div style="font-size:13.5px;color:var(--ink-body);margin-bottom:12px;">
        <strong>Block-to-Block Computational Commutation (H12.3 Supported):</strong> Inside the 16-D semantic core, True LeJEPA and MoCo-v3 commute closely across all 11 transitions (path cosine <span class="num">0.88–0.99</span>, discrepancy <span class="num">0.02–0.28</span>), while their 368-D residuals diverge (<span class="num">0.26–0.99</span>).
      </div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${s}</svg>
    `;
  }

  // 2. Displaced Galaxy Visual Bars
  const dRows = [
    { name: 'MoCo-v3 (Contrastive)', alpha: 0.531, shiftR: 0.845, rotR: 0.738, col: 'var(--emerald)' },
    { name: 'True LeJEPA (Multi-View + SIGReg)', alpha: 0.100, shiftR: 0.118, rotR: 0.976, col: 'var(--warm)' },
    { name: 'No-SIGReg Control (β = 0)', alpha: 0.007, shiftR: 0.653, rotR: 0.768, col: 'var(--muted)' },
  ];
  panes.displaced.innerHTML = `
    <div style="font-size:13.5px;color:var(--ink-body);margin-bottom:16px;">
      <strong>Displaced Galaxy Falsification (H12.5):</strong> Shifting galaxies off-centre by +32 px reveals that True LeJEPA's 98% central attention relies ~90% on a <strong>centre-position prior</strong> (<span class="num">&alpha; = 0.100</span>, shifted prediction <span class="num">r = 0.118</span>), whereas MoCo-v3 tracks the displaced galaxy <strong>5.3&times; better</strong> (<span class="num">&alpha; = 0.531</span>, <span class="num">r = 0.845</span>).
    </div>
    <div style="display:grid;gap:14px;">
      ${dRows
        .map(
          (r) => `
        <div style="background:var(--surface);padding:14px 16px;border-radius:9px;">
          <div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:8px;">
            <strong>${r.name}</strong>
            <span style="font-family:var(--mono);font-size:12px;color:var(--muted);">Object-tracking &alpha; = <strong style="color:var(--ink);">${r.alpha.toFixed(3)}</strong> &middot; +32px r = ${r.shiftR.toFixed(3)} &middot; 90&deg; rot r = ${r.rotR.toFixed(3)}</span>
          </div>
          <div style="height:10px;background:var(--stage);border-radius:5px;overflow:hidden;">
            <div style="width:${Math.max(2, r.alpha * 100).toFixed(1)}%;height:100%;background:${r.col};border-radius:5px;"></div>
          </div>
        </div>`
        )
        .join('')}
    </div>
  `;

  // 3. Visual SVG 6x6 Cross-Layer Transplantation Atlas
  if (hasAtlas) {
    const atl = p12a.p12_1_cross_layer_atlas;
    let dirKey = 'c4_lejepa_d4_to_c2_moco_d4';
    let conKey = 'edge_on';
    panes.atlas.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <div class="seg-group" id="atlDirSeg">
            <button class="seg-btn active" data-ad="c4_lejepa_d4_to_c2_moco_d4">LeJEPA &rarr; MoCo-v3</button>
            <button class="seg-btn" data-ad="c2_moco_d4_to_c4_lejepa_d4">MoCo-v3 &rarr; LeJEPA</button>
          </div>
          <div class="seg-group" id="atlConSeg">
            <button class="seg-btn active" data-ac="edge_on">Edge-On</button>
            <button class="seg-btn" data-ac="round">Round</button>
          </div>
        </div>
        <div id="atlReadout" style="font-size:12.5px;font-family:var(--mono);color:var(--muted);"></div>
      </div>
      <div style="display:flex;justify-content:center;">
        <svg id="atlSvg" viewBox="0 0 460 310" style="width:100%;max-width:480px;height:auto;"></svg>
      </div>
    `;
    const atlSvg = panes.atlas.querySelector('#atlSvg');
    const atlRead = panes.atlas.querySelector('#atlReadout');
    function drawAtl() {
      const cellObj = atl[dirKey][conKey];
      const ls = cellObj.grid_layers;
      atlRead.textContent = `Peak b${cellObj.best_pair[0]}→b${cellObj.best_pair[1]}: ${Math.round(cellObj.best_gap_frac * 100)}% gap bridged`;
      const cs = 42,
        ox = 95,
        oy = 32;
      let s = `<text x="${ox + 3 * cs}" y="15" font-size="11" text-anchor="middle" fill="var(--muted)" font-weight="600">Recipient Layer</text>`;
      ls.forEach((l, i) => {
        s += `<text x="${ox - 10}" y="${oy + i * cs + 25}" font-size="11.5" text-anchor="end" fill="var(--ink)" font-weight="500">Src b${l}</text>`;
        s += `<text x="${ox + i * cs + 21}" y="${oy + 6 * cs + 18}" font-size="11.5" text-anchor="middle" fill="var(--ink)" font-weight="500">b${l}</text>`;
      });
      cellObj.mat_gap_frac.forEach((row, ri) => {
        row.forEach((v, ci) => {
          const pct = Math.round(v * 100);
          const mag = Math.min(1, Math.abs(v) / 1.15);
          const fill = v >= 0 ? `rgba(30, 77, 123, ${(0.07 + 0.82 * mag).toFixed(2)})` : `rgba(180, 68, 30, ${(0.07 + 0.82 * mag).toFixed(2)})`;
          const col = mag > 0.52 ? '#fff' : 'var(--ink)';
          const x = ox + ci * cs,
            y = oy + ri * cs;
          s += `<g><rect x="${x + 2}" y="${y + 2}" width="${cs - 4}" height="${cs - 4}" rx="5" fill="${fill}"/><text x="${x + 21}" y="${y + 25}" font-size="10.5" text-anchor="middle" fill="${col}" font-family="JetBrains Mono, monospace">${pct}%</text></g>`;
        });
      });
      atlSvg.innerHTML = s;
    }
    panes.atlas.querySelectorAll('[data-ad]').forEach((b) =>
      b.addEventListener('click', () => {
        panes.atlas.querySelectorAll('[data-ad]').forEach((x) => x.classList.remove('active'));
        b.classList.add('active');
        dirKey = b.dataset.ad;
        drawAtl();
      })
    );
    panes.atlas.querySelectorAll('[data-ac]').forEach((b) =>
      b.addEventListener('click', () => {
        panes.atlas.querySelectorAll('[data-ac]').forEach((x) => x.classList.remove('active'));
        b.classList.add('active');
        conKey = b.dataset.ac;
        drawAtl();
      })
    );
    drawAtl();
  }

  // 4. Asymmetry Strength Sweep
  if (hasAsym) {
    const a = p12a.p12_2_asymmetry_diagnostics;
    const lm = a.LeJEPA_to_MoCo,
      ml = a.MoCo_to_LeJEPA;
    const W = 780,
      H = 264,
      padL = 66,
      padR = 24,
      padT = 20,
      padB = 50;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (al) => padL + ((al + 2) / 10) * pW;
    const yOf = (v) => padT + (1 - (v + 0.5) / 2.2) * pH;
    let s = '';
    [0, 0.5, 1.0, 1.5].forEach((v) => {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-dasharray="${v === 0 ? 'none' : '3,3'}"/>`;
      s += `<text x="${padL - 8}" y="${yOf(v) + 4}" font-size="11" text-anchor="end" fill="var(--muted)">${Math.round(v * 100)}%</text>`;
    });
    const mk = (arr) => arr.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.alpha).toFixed(1)},${yOf(r.gap_frac).toFixed(1)}`).join(' ');
    s += `<path d="${mk(lm.strength_sweep)}" fill="none" stroke="var(--accent)" stroke-width="3.2"/>`;
    s += `<path d="${mk(ml.strength_sweep)}" fill="none" stroke="var(--warm)" stroke-width="2.6" stroke-dasharray="5,3"/>`;
    [-2, 0, 1, 2, 4, 8].forEach((al) => (s += `<text x="${xOf(al)}" y="${H - padB + 17}" font-size="11" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">&alpha;=${al}</text>`));
    s += `<text x="${padL + pW / 2}" y="${H - 18}" font-size="11.2" font-weight="600" text-anchor="middle" fill="var(--ink)">X-Axis: Transplanted Concept Multiplier &alpha; (injected at Block 6)</text>`;
    s += `<text x="${padL + pW / 2}" y="${H - 4}" font-size="10.6" text-anchor="middle" fill="var(--muted)">Solid Blue: LeJEPA &rarr; MoCo-v3 &middot; Dashed Terracotta: MoCo-v3 &rarr; LeJEPA</text>`;
    s += `<text transform="translate(16, ${padT + pH / 2}) rotate(-90)" font-size="11" font-weight="600" text-anchor="middle" fill="var(--ink)">Y: Donor–Recipient Gap Bridged (%)</text>`;
    panes.asym.innerHTML = `
      <div style="font-size:13.5px;color:var(--ink-body);margin-bottom:12px;">
        <strong>Asymmetry Explained (H12.2):</strong> Both directions survive propagation to Block 10 identically (<span class="num">1.16&times;</span> vs <span class="num">1.17&times;</span>), ruling out nonlinear suppression. Instead, MoCo's mid-layer token concept delta is <strong>7.0&times; smaller</strong> (<span class="num">0.021</span> vs <span class="num">0.146</span>) and fails to align with LeJEPA's downstream readout even at <span class="num">&alpha; = 4–8</span>.
      </div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${s}</svg>
    `;
  }

  // 5. Visual Verdict Cards (no clunky spreadsheet!)
  const verdicts = [
    ['H12.1', 'Non-identical functional layer depths', 'v-sup', 'Supported', 'Off-diagonal peak (LeJEPA b7 → MoCo b10 bridges 173% of gap on round vs 77% diagonal mean).'],
    ['H12.2', 'Asymmetry arises from identifiable mechanisms', 'v-sup', 'Supported', '7.0× smaller MoCo token-delta norm (0.021 vs 0.146) + readout misalignment despite identical 1.17× survival.'],
    ['H12.3', 'Equivalent block-to-block Core-16 transformations', 'v-sup', 'Supported', 'Core-16 commutation path cosine 0.88–0.99 (E = 0.02–0.28) vs Random Null 1.29–2.43 and Res-368 0.26–0.99.'],
    ['H12.4', 'Causal computation compresses with depth', 'v-par', 'Model-Specific', 'Supported in LeJEPA (d_causal 48 → 24 → 16), opposite in MoCo-v3 (expands 16 → 128).'],
    ['H12.5', 'Attention tracks objects rather than centre prior', 'v-fal', 'Falsified (LeJEPA)', 'LeJEPA α = 0.100 (+32px shift r = 0.118) uses a centre shortcut; MoCo-v3 tracks objects 5.3× better (α = 0.531).'],
    ['H12.8', 'Subspaces are stabler than individual neurons', 'v-sup', 'Supported', '16D subspace overlap reaches 0.957 by epoch 2.0 vs 77.3% exact neuron job retention (0.630 vs 33.3% at ep 0.5).'],
    ['H12.9', 'Native neuron cleanliness predicted by geometry', 'v-sup', 'Supported', 'Across all 9 models, Haar-random geometry predicts native cleanliness at r = 0.9982 (MAE = 1.17%).'],
  ];
  panes.verdicts.innerHTML = `
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px;">
      ${verdicts
        .map(
          ([id, title, cls, lbl, desc]) => `
        <div style="background:var(--surface);padding:14px 16px;border-radius:10px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <strong style="font-size:13px;font-family:var(--mono);">${id}</strong>
            <span class="verdict ${cls}">${lbl}</span>
          </div>
          <div style="font-size:13px;font-weight:600;color:var(--ink);margin-bottom:4px;">${title}</div>
          <div style="font-size:12px;color:var(--muted);line-height:1.5;">${desc}</div>
        </div>`
        )
        .join('')}
    </div>
  `;
}
