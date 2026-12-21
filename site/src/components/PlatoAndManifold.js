/**
 * Cross-Model Alignment & Subspace Compression Explorer ("Plato's Key"):
 *  - View 1: Subspace Rank Sweep (k = 1 -> 384) with Procrustes peak at k=12-16 vs Regularised Ridge & Native Ceiling
 *  - View 2: Interactive 9x9 Plato's Key & Linear CKA Heatmap (clicking cells updates/spotlights pairs)
 */

export function mountSubspaceExplorer(container, coreData) {
  if (!container || !coreData) return;

  const pairs = Object.keys(coreData.phase9_sweep || {});
  let activePair = pairs.find((k) => k === 'c4_lejepa_d4_to_zoobot_convnext_small') || pairs[0];
  let mxMetric = 'xfer8';

  const nicePair = (k) =>
    k
      .replace('c4_lejepa_d4', 'LeJEPA')
      .replace('zoobot_convnext_small', 'Zoobot-S')
      .replace('c2_moco_d4', 'MoCo-v3')
      .replace('dinov2_vits14', 'DINOv2-S')
      .replace('_to_', ' → ');

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Plato&rsquo;s Key: throwing away 368 dimensions boosts zero-label translation</h3>
          <p class="fig-sub">
            Sweeping retained PCA dimensions from <em>k</em> = 1 to 384 before fitting an unlabelled orthogonal rotation. Notice how unregularised Procrustes peaks sharply at <strong><em>k</em> = 12&ndash;16</strong> and degrades as 368 quiet tail axes enter.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-stab="rank">Rank sweep (k = 1 &rarr; 384)</button>
          <button class="seg-btn" data-stab="matrix">9&times;9 cross-model matrix</button>
        </div>
      </div>

      <div id="subPaneRank">
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px;">
          ${pairs.map((k) => `<button class="chip rk-pchip ${k === activePair ? 'active' : ''}" data-pk="${k}">${nicePair(k)}</button>`).join('')}
        </div>
        <div class="stage-panel">
          <svg id="rkSvg" viewBox="0 0 880 296" style="width:100%;height:auto;display:block;"></svg>
        </div>
      </div>

      <div id="subPaneMatrix" style="display:none;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
          <div class="seg-group">
            <button class="seg-btn active" data-mm="xfer8">Zero-label transfer (8 core tasks, AUC)</button>
            <button class="seg-btn" data-mm="cka">Linear CKA similarity</button>
          </div>
          <div id="mxHoverReadout" style="font-size:12.5px;font-family:var(--mono);color:var(--ink);">Hover or click any cell</div>
        </div>
        <div class="stage-panel" style="display:flex;justify-content:center;">
          <svg id="mxSvg" viewBox="0 0 680 486" style="width:100%;max-width:680px;height:auto;display:block;"></svg>
        </div>
      </div>

      <div class="fig-takeaway" id="subTakeaway"></div>
    </div>
  `;

  const paneRank = container.querySelector('#subPaneRank');
  const paneMatrix = container.querySelector('#subPaneMatrix');
  const rkSvg = container.querySelector('#rkSvg');
  const mxSvg = container.querySelector('#mxSvg');
  const mxReadout = container.querySelector('#mxHoverReadout');
  const takeawayEl = container.querySelector('#subTakeaway');

  function setTab(isRank) {
    container.querySelectorAll('[data-stab]').forEach((b) => b.classList.toggle('active', (b.dataset.stab === 'rank') === isRank));
    paneRank.style.display = isRank ? 'block' : 'none';
    paneMatrix.style.display = isRank ? 'none' : 'block';
  }

  container.querySelectorAll('[data-stab]').forEach((btn) => {
    btn.addEventListener('click', () => setTab(btn.dataset.stab === 'rank'));
  });

  function drawRank() {
    const rows = coreData.phase9_sweep?.[activePair];
    if (!Array.isArray(rows) || !rows.length) return;
    const ks = rows.map((r) => r.k);
    const proc = rows.map((r) => r.procrustes_xfer_auc);
    const nat = rows.map((r) => r.native_auc);
    const maxK = Math.max(...ks);

    const W = 880,
      H = 296,
      padL = 58,
      padR = 26,
      padT = 32,
      padB = 46;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (k) => padL + (Math.log2(k) / Math.log2(maxK)) * pW;
    const yOf = (v) => padT + (1 - (v - 0.62) / 0.36) * pH;

    let s = `<rect x="${xOf(10)}" y="${padT}" width="${xOf(18) - xOf(10)}" height="${pH}" rx="4" fill="var(--accent-bg)"/>`;
    s += `<text x="${(xOf(10) + xOf(18)) / 2}" y="18" font-size="10.8" text-anchor="middle" fill="var(--accent)" font-weight="600">Shared 16-D core (k = 12–16)</text>`;

    // Legend swatches top-right
    s += `<line x1="${W - 395}" y1="15" x2="${W - 375}" y2="15" stroke="var(--accent)" stroke-width="2.8"/><text x="${W - 370}" y="18.5" font-size="10" fill="var(--muted)">Orthogonal Procrustes</text>`;
    s += `<line x1="${W - 245}" y1="15" x2="${W - 225}" y2="15" stroke="var(--warm)" stroke-width="2.2" stroke-dasharray="5,3"/><text x="${W - 220}" y="18.5" font-size="10" fill="var(--muted)">Regularised Ridge</text>`;
    s += `<line x1="${W - 115}" y1="15" x2="${W - 95}" y2="15" stroke="var(--emerald)" stroke-width="2" stroke-dasharray="3,3"/><text x="${W - 90}" y="18.5" font-size="10" fill="var(--muted)">Native ceiling</text>`;

    [0.65, 0.75, 0.85, 0.95].forEach((v) => {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 8}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    });

    const mkPath = (pts) => pts.map(([k, v], i) => `${i === 0 ? 'M' : 'L'}${xOf(k).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
    s += `<path d="${mkPath(rows.map((r) => [r.k, r.native_auc]))}" fill="none" stroke="var(--emerald)" stroke-width="2" stroke-dasharray="3,3"/>`;
    const ridgePts = rows.filter((r) => typeof r.ridge_xfer_auc === 'number').map((r) => [r.k, r.ridge_xfer_auc]);
    if (ridgePts.length > 1) {
      s += `<path d="${mkPath(ridgePts)}" fill="none" stroke="var(--warm)" stroke-width="2.2" stroke-dasharray="6,4"/>`;
    }
    s += `<path d="${mkPath(rows.map((r) => [r.k, r.procrustes_xfer_auc]))}" fill="none" stroke="var(--accent)" stroke-width="3"/>`;

    rows.forEach((r) => {
      s += `<circle cx="${xOf(r.k)}" cy="${yOf(r.procrustes_xfer_auc)}" r="3.2" fill="var(--accent)"><title>k=${r.k} · Procrustes ${r.procrustes_xfer_auc} · Ridge ${r.ridge_xfer_auc ?? '—'}</title></circle>`;
    });

    const peakRow = rows.reduce((best, r) => (r.procrustes_xfer_auc > best.procrustes_xfer_auc ? r : best), rows[0]);
    const fullRow = rows[rows.length - 1];
    s += `<circle cx="${xOf(peakRow.k)}" cy="${yOf(peakRow.procrustes_xfer_auc)}" r="5.5" fill="none" stroke="var(--accent)" stroke-width="2"/>`;
    s += `<text x="${xOf(peakRow.k) + 10}" y="${yOf(peakRow.procrustes_xfer_auc) - 7}" font-size="10.5" font-weight="600" fill="var(--accent)">Peak ${peakRow.procrustes_xfer_auc.toFixed(3)} (k=${peakRow.k})</text>`;
    s += `<text x="${xOf(fullRow.k) - 6}" y="${yOf(fullRow.procrustes_xfer_auc) + 16}" font-size="10.2" font-weight="600" text-anchor="end" fill="var(--warm)">Full k=${fullRow.k}: ${fullRow.procrustes_xfer_auc.toFixed(3)}</text>`;

    [1, 2, 4, 8, 16, 32, 64, 128, maxK].forEach((k) => {
      if (k <= maxK) s += `<text x="${xOf(k)}" y="${H - padB + 17}" font-size="10.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${k}D</text>`;
    });
    s += `<text x="${padL + pW / 2}" y="${H - 7}" font-size="10.8" font-weight="500" text-anchor="middle" fill="var(--muted)">Dimensions kept before unlabelled Procrustes rotation (k, log₂ scale &middot; 30-task Ridge probe sweep)</text>`;
    s += `<text transform="translate(15, ${padT + pH / 2}) rotate(-90)" font-size="10.5" font-weight="500" text-anchor="middle" fill="var(--muted)">Cross-model transfer AUC</text>`;
    rkSvg.innerHTML = s;

    const core8Note =
      activePair === 'c4_lejepa_d4_to_zoobot_convnext_small'
        ? ' on the 30-task median (and <strong>0.822 &rarr; 0.955 AUC</strong> on featured-vs-smooth classification)'
        : ' across all 30 tasks';
    takeawayEl.innerHTML = `For <strong>${nicePair(activePair)}</strong>, keeping only <strong>${peakRow.k} dimensions</strong> reaches <strong>${peakRow.procrustes_xfer_auc.toFixed(3)} AUC</strong>${core8Note} &mdash; whereas keeping all ${fullRow.k} dimensions drops Procrustes to <strong>${fullRow.procrustes_xfer_auc.toFixed(3)}</strong> as recipient tail weights amplify low-variance singular-vector mixing.`;
  }

  function selectPair(pk) {
    if (!coreData.phase9_sweep?.[pk]) return;
    activePair = pk;
    container.querySelectorAll('.rk-pchip').forEach((b) => b.classList.toggle('active', b.dataset.pk === activePair));
    setTab(true);
    drawRank();
  }

  container.querySelectorAll('.rk-pchip').forEach((btn) => {
    btn.addEventListener('click', () => selectPair(btn.dataset.pk));
  });

  function drawMatrix() {
    const p7 = coreData.phase7;
    if (!p7) return;
    const nice = {
      c4_lejepa_d4: 'LeJEPA',
      c2_moco_d4: 'MoCo-v3',
      b1_beta0: 'No-SIGReg',
      c1_ijepa_d4: 'I-JEPA',
      c3_mae_d4: 'MAE',
      zoobot_convnext_nano: 'Zoobot-Nano',
      zoobot_convnext_small: 'Zoobot-Small',
      zoobot_maxvit_small: 'Zoobot-MaxViT',
      dinov2_vits14: 'DINOv2-S/14',
    };
    const mods = p7.models;
    const mat = p7[mxMetric];
    const cell = 44;
    const ox = 132,
      oy = 32;
    let s = '';
    mods.forEach((m, i) => {
      s += `<text x="${ox - 10}" y="${oy + i * cell + 26}" font-size="11.2" text-anchor="end" fill="var(--ink)" font-weight="500">${nice[m] || m}</text>`;
      s += `<text transform="translate(${ox + i * cell + 22},${oy + 9 * cell + 14}) rotate(35)" font-size="10.8" text-anchor="start" fill="var(--muted)">${nice[m] || m}</text>`;
    });
    mods.forEach((r, ri) => {
      mods.forEach((c, ci) => {
        const v = mat?.[r]?.[c];
        const num = typeof v === 'number' ? v : 0;
        const norm = mxMetric === 'cka' ? Math.min(1, num / 0.72) : Math.max(0, Math.min(1, (num - 0.72) / 0.23));
        const fill = r === c ? 'var(--line)' : `rgba(30, 77, 123, ${(0.08 + 0.82 * norm).toFixed(2)})`;
        const txtCol = norm > 0.54 && r !== c ? '#ffffff' : 'var(--ink)';
        const x = ox + ci * cell,
          y = oy + ri * cell;
        const pairKey = `${r}_to_${c}`;
        const hasSweep = Boolean(coreData.phase9_sweep?.[pairKey]);
        s += `<g class="mx-cell" data-pk="${hasSweep ? pairKey : ''}" data-r="${nice[r] || r}" data-c="${nice[c] || c}" data-v="${typeof v === 'number' ? v.toFixed(3) : '—'}" style="cursor:pointer;">
          <rect x="${x + 2}" y="${y + 2}" width="${cell - 4}" height="${cell - 4}" rx="5" fill="${fill}"/>
          <text x="${x + cell / 2}" y="${y + 26}" font-size="10.5" text-anchor="middle" fill="${txtCol}" font-family="JetBrains Mono, monospace">${typeof v === 'number' ? v.toFixed(2) : '—'}</text>
        </g>`;
      });
    });
    mxSvg.innerHTML = s;
    mxSvg.querySelectorAll('.mx-cell').forEach((g) => {
      g.addEventListener('mouseenter', () => {
        const hint = g.dataset.pk ? ' (click for rank sweep →)' : '';
        mxReadout.textContent = `${g.dataset.r} → ${g.dataset.c}: ${g.dataset.v}${hint}`;
      });
      g.addEventListener('click', () => {
        if (g.dataset.pk) {
          selectPair(g.dataset.pk);
        } else {
          takeawayEl.innerHTML = `Zero-label translation from <strong>${g.dataset.r}</strong> into <strong>${g.dataset.c}</strong> scores <strong>${g.dataset.v}</strong> (${mxMetric === 'cka' ? 'Linear CKA' : '8-task ROC AUC'}).`;
        }
      });
    });
  }

  container.querySelectorAll('[data-mm]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-mm]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      mxMetric = btn.dataset.mm;
      drawMatrix();
    });
  });

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'sub' && action === 'pair') selectPair(arg);
  });

  drawRank();
  drawMatrix();
}
