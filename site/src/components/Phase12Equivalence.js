/**
 * Chapter 7 — Step-by-Step Computational Equivalence, Asymmetry & Off-Centre Stress Test.
 */

export function mountPhase12(container, p12a, p12b) {
  if (!container) return;

  const hasAtlas = Boolean(p12a?.p12_1_cross_layer_atlas);
  const hasAsym = Boolean(p12a?.p12_2_asymmetry_diagnostics);
  const hasComm = Boolean(p12b?.p12_3_commutation);
  let activeTab = 'comm';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Step-by-step equivalence &mdash; and where it breaks</h3>
          <p class="fig-sub">
            Evaluated on a locked confirmation split of fresh held-out galaxies. Compare layer-by-layer commutation inside the 16-D core against mid-layer transplant asymmetry and the +32 px off-centre translation stress test.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-p12="comm">Block commutation</button>
          <button class="seg-btn" data-p12="displaced">+32 px shifted galaxy</button>
          <button class="seg-btn" data-p12="atlas">6&times;6 layer atlas</button>
          <button class="seg-btn" data-p12="asym">Amplitude asymmetry</button>
          <button class="seg-btn" data-p12="verdicts">Summary</button>
        </div>
      </div>

      <div id="p12Pane_comm" class="stage-panel"></div>
      <div id="p12Pane_displaced" class="stage-panel" style="display:none;"></div>
      <div id="p12Pane_atlas" class="stage-panel" style="display:none;"></div>
      <div id="p12Pane_asym" class="stage-panel" style="display:none;"></div>
      <div id="p12Pane_verdicts" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="p12Takeaway"></div>
    </div>
  `;

  const panes = {
    comm: container.querySelector('#p12Pane_comm'),
    displaced: container.querySelector('#p12Pane_displaced'),
    atlas: container.querySelector('#p12Pane_atlas'),
    asym: container.querySelector('#p12Pane_asym'),
    verdicts: container.querySelector('#p12Pane_verdicts'),
  };
  const takeawayEl = container.querySelector('#p12Takeaway');

  function updateTakeaway() {
    if (activeTab === 'comm') {
      takeawayEl.innerHTML = `Inside the 16-D core, LeJEPA and MoCo-v3 step in lockstep across all eleven block transitions (path cosine <strong>0.88&ndash;0.99</strong>), while their 368-D residuals diverge.`;
    } else if (activeTab === 'displaced') {
      takeawayEl.innerHTML = `Sliding a galaxy 32 pixels aside reveals a hidden positional shortcut: MoCo-v3 tracks the starlight (<em>r</em> = <strong>0.845</strong>), whereas LeJEPA stares at the empty centre (<em>r</em> = <strong>0.118</strong>).`;
    } else if (activeTab === 'atlas') {
      takeawayEl.innerHTML = `Functional correspondence peaks slightly off-diagonal: LeJEPA&rsquo;s Block 7 maps most cleanly into MoCo-v3&rsquo;s Block 10.`;
    } else if (activeTab === 'asym') {
      takeawayEl.innerHTML = `Both models preserve injected signals across depth (1.17&times;), yet MoCo-v3 writes mid-layer token updates at <strong>7&times; smaller amplitude</strong> than LeJEPA.`;
    } else {
      takeawayEl.innerHTML = `Independent objectives share step-by-step Core-16 dynamics while differing sharply in residual scaling and spatial crop priors.`;
    }
  }

  function setTab(k) {
    const mapKey = k === 'disp' ? 'displaced' : k;
    activeTab = panes[mapKey] ? mapKey : 'comm';
    container.querySelectorAll('[data-p12]').forEach((b) => b.classList.toggle('active', b.dataset.p12 === activeTab));
    Object.entries(panes).forEach(([pk, el]) => {
      el.style.display = pk === activeTab ? 'block' : 'none';
    });
    updateTakeaway();
  }

  container.querySelectorAll('[data-p12]').forEach((btn) => {
    btn.addEventListener('click', () => setTab(btn.dataset.p12));
  });

  // 1. Computational Commutation SVG Curve
  if (hasComm) {
    const rows = p12b.p12_3_commutation.per_layer;
    const W = 840,
      H = 282,
      padL = 56,
      padR = 24,
      padT = 30,
      padB = 46;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (i) => padL + (i / 10) * pW;
    const yOf = (v) => padT + (1 - Math.min(2.5, v) / 2.5) * pH;
    let s = '';
    // Swatch legend above plot
    s += `<line x1="${padL}" y1="13" x2="${padL + 18}" y2="13" stroke="var(--accent)" stroke-width="2.8"/><text x="${padL + 23}" y="16.5" font-size="10" fill="var(--muted)">Core-16 Procrustes</text>`;
    s += `<line x1="${padL + 145}" y1="13" x2="${padL + 163}" y2="13" stroke="var(--emerald)" stroke-width="2.2"/><text x="${padL + 168}" y="16.5" font-size="10" fill="var(--muted)">Core-16 Ridge</text>`;
    s += `<line x1="${padL + 270}" y1="13" x2="${padL + 288}" y2="13" stroke="var(--warm)" stroke-width="2.2" stroke-dasharray="5,3"/><text x="${padL + 293}" y="16.5" font-size="10" fill="var(--muted)">Residual-368</text>`;
    s += `<line x1="${padL + 390}" y1="13" x2="${padL + 408}" y2="13" stroke="var(--subtle)" stroke-width="1.8" stroke-dasharray="3,3"/><text x="${padL + 413}" y="16.5" font-size="10" fill="var(--muted)">Random 16-D null</text>`;

    [0, 0.5, 1.0, 1.5, 2.0].forEach((v) => {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 8}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v.toFixed(1)}</text>`;
    });
    const mk = (fn) => rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(' ');
    s += `<path d="${mk((r) => r.e_random_null16)}" fill="none" stroke="var(--subtle)" stroke-width="1.8" stroke-dasharray="4,4"/>`;
    s += `<path d="${mk((r) => r.e_res368)}" fill="none" stroke="var(--warm)" stroke-width="2.3" stroke-dasharray="6,4"/>`;
    s += `<path d="${mk((r) => r.e_core16_proc)}" fill="none" stroke="var(--accent)" stroke-width="3"/>`;
    s += `<path d="${mk((r) => r.e_core16_ridge)}" fill="none" stroke="var(--emerald)" stroke-width="2.2"/>`;
    rows.forEach((r, i) => {
      s += `<circle cx="${xOf(i)}" cy="${yOf(r.e_core16_proc)}" r="3.6" fill="var(--accent)"><title>b${r.block}→b${r.block + 1}: Core16 E=${r.e_core16_proc} (cos=${r.core16_path_cos}), Res368 E=${r.e_res368}</title></circle>`;
      s += `<text x="${xOf(i)}" y="${H - padB + 17}" font-size="10.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">b${i}&rarr;${i + 1}</text>`;
    });
    s += `<text x="${padL + pW / 2}" y="${H - 7}" font-size="10.8" font-weight="500" text-anchor="middle" fill="var(--muted)">Transformer block transition (&ell; &rarr; &ell;+1)</text>`;
    s += `<text transform="translate(15, ${padT + pH / 2}) rotate(-90)" font-size="10.5" font-weight="500" text-anchor="middle" fill="var(--muted)">Commutation discrepancy (0 = exact)</text>`;
    panes.comm.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${s}</svg>`;
  }

  // 2. Displaced Galaxy Visual Attention Footprint + Bars
  const dRows = [
    { name: 'MoCo-v3 (random spatial crops)', alpha: 0.531, shiftR: 0.845, rotR: 0.738, col: 'var(--emerald)' },
    { name: 'LeJEPA (fixed-grid token crops)', alpha: 0.100, shiftR: 0.118, rotR: 0.976, col: 'var(--warm)' },
    { name: 'No-SIGReg control', alpha: 0.007, shiftR: 0.653, rotR: 0.768, col: 'var(--muted)' },
  ];
  panes.displaced.innerHTML = `
    <div class="ap-grid" style="display:grid;grid-template-columns:250px 1fr;gap:24px;align-items:center;">
      <svg viewBox="0 0 240 140" style="width:100%;height:auto;display:block;">
        <rect x="6" y="10" width="102" height="102" rx="8" fill="#11141c"/>
        <ellipse cx="57" cy="61" rx="26" ry="9" transform="rotate(-28 57 61)" fill="#efe4c8"/>
        <rect x="33" y="37" width="48" height="48" fill="none" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="3,2"/>
        <text x="57" y="128" font-size="10" text-anchor="middle" fill="var(--muted)">Centred (128, 128)</text>

        <rect x="130" y="10" width="102" height="102" rx="8" fill="#11141c"/>
        <ellipse cx="201" cy="82" rx="26" ry="9" transform="rotate(-28 201 82)" fill="#efe4c8"/>
        <rect x="157" y="37" width="48" height="48" fill="rgba(239,68,68,0.16)" stroke="#ef4444" stroke-width="1.5" stroke-dasharray="3,2"/>
        <circle cx="201" cy="82" r="18" fill="none" stroke="#34d399" stroke-width="1.8"/>
        <text x="181" y="128" font-size="10" text-anchor="middle" fill="var(--muted)">Shifted +32 px</text>
      </svg>

      <div style="display:grid;gap:12px;">
        ${dRows
          .map(
            (r) => `
          <div style="padding:8px 0;border-bottom:1px solid var(--line);">
            <div style="display:flex;justify-content:space-between;flex-wrap:wrap;font-size:12.5px;margin-bottom:6px;">
              <strong>${r.name}</strong>
              <span style="font-family:var(--mono);font-size:11.5px;color:var(--muted);">tracking &alpha; = <strong style="color:var(--ink);">${r.alpha.toFixed(3)}</strong> &middot; +32px <em>r</em> = <strong style="color:var(--ink);">${r.shiftR.toFixed(3)}</strong> &middot; 90&deg; rot <em>r</em> = ${r.rotR.toFixed(3)}</span>
            </div>
            <div style="height:8px;background:var(--stage);border-radius:4px;overflow:hidden;">
              <div style="width:${Math.max(2, r.shiftR * 100).toFixed(1)}%;height:100%;background:${r.col};border-radius:4px;"></div>
            </div>
          </div>`
          )
          .join('')}
      </div>
    </div>
  `;

  // 3. 6x6 Cross-Layer Transplantation Atlas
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
            <button class="seg-btn active" data-ac="edge_on">Disc tilt</button>
            <button class="seg-btn" data-ac="round">Roundness</button>
          </div>
        </div>
        <div id="atlReadout" style="font-size:12px;font-family:var(--mono);color:var(--muted);"></div>
      </div>
      <div style="display:flex;justify-content:center;">
        <svg id="atlSvg" viewBox="0 0 460 308" style="width:100%;max-width:480px;height:auto;"></svg>
      </div>
    `;
    const atlSvg = panes.atlas.querySelector('#atlSvg');
    const atlRead = panes.atlas.querySelector('#atlReadout');
    function drawAtl() {
      const cellObj = atl[dirKey][conKey];
      const ls = cellObj.grid_layers;
      atlRead.textContent = `Peak b${cellObj.best_pair[0]} → b${cellObj.best_pair[1]}: ${Math.round(cellObj.best_gap_frac * 100)}% gap bridged`;
      const cs = 42,
        ox = 95,
        oy = 30;
      let s = `<text x="${ox + 3 * cs}" y="15" font-size="11" text-anchor="middle" fill="var(--muted)" font-weight="600">Recipient block</text>`;
      ls.forEach((l, i) => {
        s += `<text x="${ox - 10}" y="${oy + i * cs + 25}" font-size="11" text-anchor="end" fill="var(--ink)" font-weight="500">Donor b${l}</text>`;
        s += `<text x="${ox + i * cs + 21}" y="${oy + 6 * cs + 18}" font-size="11" text-anchor="middle" fill="var(--ink)" font-weight="500">b${l}</text>`;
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
      padL = 58,
      padR = 24,
      padT = 30,
      padB = 46;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (al) => padL + ((al + 2) / 10) * pW;
    const yOf = (v) => padT + (1 - (v + 0.5) / 2.2) * pH;
    let s = '';
    s += `<line x1="${padL}" y1="13" x2="${padL + 20}" y2="13" stroke="var(--accent)" stroke-width="2.8"/><text x="${padL + 26}" y="16.5" font-size="10" fill="var(--muted)">LeJEPA &rarr; MoCo-v3</text>`;
    s += `<line x1="${padL + 165}" y1="13" x2="${padL + 185}" y2="13" stroke="var(--warm)" stroke-width="2.3" stroke-dasharray="5,3"/><text x="${padL + 191}" y="16.5" font-size="10" fill="var(--muted)">MoCo-v3 &rarr; LeJEPA (7&times; smaller token amplitude)</text>`;
    [0, 0.5, 1.0, 1.5].forEach((v) => {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="${v === 0 ? 'none' : '3,3'}"/>`;
      s += `<text x="${padL - 8}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${Math.round(v * 100)}%</text>`;
    });
    const mk = (arr) => arr.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.alpha).toFixed(1)},${yOf(r.gap_frac).toFixed(1)}`).join(' ');
    s += `<path d="${mk(lm.strength_sweep)}" fill="none" stroke="var(--accent)" stroke-width="3"/>`;
    s += `<path d="${mk(ml.strength_sweep)}" fill="none" stroke="var(--warm)" stroke-width="2.4" stroke-dasharray="5,3"/>`;
    [-2, 0, 1, 2, 4, 8].forEach((al) => (s += `<text x="${xOf(al)}" y="${H - padB + 17}" font-size="10.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">&alpha;=${al}</text>`));
    s += `<text x="${padL + pW / 2}" y="${H - 7}" font-size="10.8" font-weight="500" text-anchor="middle" fill="var(--muted)">Injected concept multiplier &alpha; at Block 6</text>`;
    s += `<text transform="translate(15, ${padT + pH / 2}) rotate(-90)" font-size="10.5" font-weight="500" text-anchor="middle" fill="var(--muted)">Donor&ndash;recipient gap bridged</text>`;
    panes.asym.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${s}</svg>`;
  }

  // 5. Clean Human Hypothesis Summary Cards (zero H12.x notebook codes!)
  const verdicts = [
    ['Core-16 commutation', 'v-sup', 'Supported', 'Block-to-block Core-16 path cosine reaches 0.88–0.99 (discrepancy 0.02–0.28 vs. 1.29–2.43 random null).'],
    ['Layer depth alignment', 'v-sup', 'Supported', 'Functional correspondence peaks slightly off-diagonal (LeJEPA Block 7 → MoCo-v3 Block 10 bridges 173% of gap on roundness).'],
    ['Transplant amplitude gap', 'v-sup', 'Supported', 'MoCo-v3 writes mid-layer token concept updates at 7× lower amplitude (0.021 vs. 0.146), explaining one-way asymmetry.'],
    ['Depth compression', 'v-par', 'Objective-specific', 'LeJEPA compresses causal dimensionality with depth (48 → 24 → 16), whereas contrastive MoCo-v3 expands residual instance fingerprints.'],
    ['Off-centre object tracking', 'v-fal', 'Falsified on raw LeJEPA', 'Shifting stamps +32 px drops LeJEPA correlation to r = 0.12 due to fixed-grid coordinate tags — pinpointed and repaired in Chapter 9.'],
    ['Subspace vs. neuron stability', 'v-sup', 'Supported', 'The 16-D subspace locks in by Epoch 2.0 (0.957 overlap) while individual neuron coordinate assignments continue rotating.'],
  ];
  panes.verdicts.innerHTML = `
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;">
      ${verdicts
        .map(
          ([title, cls, lbl, desc]) => `
        <div style="padding:12px 14px;border:1px solid var(--line);border-radius:9px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:5px;">
            <strong style="font-size:13px;color:var(--ink);">${title}</strong>
            <span class="verdict ${cls}">${lbl}</span>
          </div>
          <div style="font-size:12px;color:var(--muted);line-height:1.52;">${desc}</div>
        </div>`
        )
        .join('')}
    </div>
  `;

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'p12' && action === 'tab') setTab(arg);
  });

  updateTakeaway();
}
