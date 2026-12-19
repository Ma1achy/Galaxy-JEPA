/**
 * Almagest · The Plate — Real SDSS Galaxies Across All Nine Models & All 24 Found Directions.
 * Inspired directly by `almagest-the-plate-v6.html`, upgraded to 100% real SDSS DR7 FITS galaxies,
 * real Galaxy Zoo 2 volunteer vote fractions, and real learned directions across all 9 architectures:
 *  - True LeJEPA, MoCo-v3, No-SIGReg, I-JEPA, MAE
 *  - Zoobot ConvNeXt-S, Zoobot ConvNeXt-N, Zoobot MaxViT-S
 *  - DINOv2 ViT-S/14
 */

export function mountAlmagestPlate(container, plateData) {
  if (!container || !plateData || !plateData.models) return;

  const dirs = plateData.directions;
  const gals = plateData.galaxies;
  const votes = plateData.votes;
  const sp = plateData.sprite;
  const N = plateData.n_galaxies;

  let modelKey = 'c4_lejepa_d4';
  let xIdx = dirs.findIndex((d) => d.key === 'bar');
  let yIdx = dirs.findIndex((d) => d.key === 'no_spiral');
  if (xIdx < 0) xIdx = 4;
  if (yIdx < 0) yIdx = 7;

  // Pick a compelling barred galaxy by default
  let selGal = 0;
  let bestBar = -1;
  for (let i = 0; i < N; i++) {
    const sc = (votes.bar?.[i] || 0) + 0.3 * (votes.spiral?.[i] || 0);
    if (sc > bestBar) {
      bestBar = sc;
      selGal = i;
    }
  }
  let handleOffsetSD = 0.0; // offset along u_x from selected galaxy (-2.4 to +2.4 SD)

  // Warm cream Almagest paper styling scoped cleanly inside `.almagest-plate-wrap`
  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Almagest &middot; The Plate — Real Galaxies Along Found Directions Across All Nine Models</h3>
          <p class="fig-sub">
            Every speck on the plate is one of <strong>${N} real held-out SDSS galaxies</strong>, placed directly along two learned directions in the chosen encoder's native space. Choose <strong>any of the 9 models</strong>, set <strong>any of the 24 found directions</strong> as the X or Y axis, click any galaxy, or drag the ruler handle below to walk along that direction through real embedding space.
          </p>
        </div>
      </div>

      <!-- 9-Model Switcher -->
      <div id="apModels" style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:14px;"></div>

      <!-- Warm Almagest Plate Stage -->
      <div style="background:#efe9dc;color:#1d1b19;border:1px solid rgba(29,27,25,0.22);border-radius:12px;padding:20px 22px;font-family:var(--sans);box-shadow:inset 0 0 0 1px rgba(255,255,255,0.35);">
        <div style="display:grid;grid-template-columns:minmax(0,1fr) 275px;gap:22px;align-items:start;" class="ap-grid">
          <!-- Left: Plate Canvas + Axis Controls + Ruler + 7-Polaroid Filmstrip -->
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
              <div id="apTitle" style="font-size:15px;font-weight:700;letter-spacing:0.04em;text-transform:uppercase;color:#1d1b19;"></div>
              <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:12px;">
                <label>X axis: <select id="apXSel" style="font-family:inherit;font-size:12.5px;font-weight:600;background:#e2d9c6;color:#1d1b19;border:1px solid rgba(29,27,25,0.35);border-radius:5px;padding:3px 7px;cursor:pointer;"></select></label>
                <label>Y axis: <select id="apYSel" style="font-family:inherit;font-size:12.5px;font-weight:600;background:#e2d9c6;color:#1d1b19;border:1px solid rgba(29,27,25,0.35);border-radius:5px;padding:3px 7px;cursor:pointer;"></select></label>
              </div>
            </div>

            <div style="position:relative;background:#e2d9c6;border:1px solid rgba(29,27,25,0.28);border-radius:6px;overflow:hidden;">
              <canvas id="apCanvas" width="700" height="450" style="width:100%;height:auto;display:block;cursor:crosshair;"></canvas>
            </div>

            <div id="apEntangleNote" style="font-size:12px;font-style:italic;color:#3d3a34;margin-top:7px;line-height:1.45;"></div>

            <!-- 1D Ruler Histogram & Interactive Slider -->
            <div style="margin-top:14px;padding-top:10px;border-top:1px solid rgba(29,27,25,0.18);">
              <div style="display:flex;justify-content:space-between;align-items:baseline;font-size:11.5px;color:#3d3a34;margin-bottom:4px;">
                <span id="apRulerLeft"></span>
                <span id="apRulerMid" style="color:#9e1b12;font-weight:600;"></span>
                <span id="apRulerRight"></span>
              </div>
              <svg id="apHistSvg" viewBox="0 0 680 54" style="width:100%;height:auto;display:block;"></svg>
              <div style="display:flex;align-items:center;gap:10px;margin-top:4px;">
                <span style="font-size:11px;color:#3d3a34;white-space:nowrap;">Walk direction:</span>
                <input id="apWalkSlider" type="range" min="-2.2" max="2.2" step="0.1" value="0" style="flex:1;accent-color:#9e1b12;cursor:pointer;" />
                <button id="apWalkReset" style="font-size:11px;background:transparent;border:1px solid rgba(29,27,25,0.35);border-radius:4px;padding:2px 8px;color:#1d1b19;cursor:pointer;">Pin at Selected (0 SD)</button>
              </div>
            </div>

            <!-- 7-Polaroid Real SDSS Filmstrip Along the Red Line -->
            <div id="apFilm" style="display:grid;grid-template-columns:repeat(7,1fr);gap:8px;margin-top:12px;"></div>
          </div>

          <!-- Right: Selected Specimen Card + 6 Nearest Neighbours in This Encoder -->
          <div id="apSideCard" style="padding-left:4px;"></div>
        </div>
      </div>
    </div>
  `;

  const modelsEl = container.querySelector('#apModels');
  const titleEl = container.querySelector('#apTitle');
  const xSel = container.querySelector('#apXSel');
  const ySel = container.querySelector('#apYSel');
  const canvas = container.querySelector('#apCanvas');
  const entNote = container.querySelector('#apEntangleNote');
  const rLeft = container.querySelector('#apRulerLeft');
  const rMid = container.querySelector('#apRulerMid');
  const rRight = container.querySelector('#apRulerRight');
  const histSvg = container.querySelector('#apHistSvg');
  const walkSlider = container.querySelector('#apWalkSlider');
  const walkReset = container.querySelector('#apWalkReset');
  const filmEl = container.querySelector('#apFilm');
  const sideCard = container.querySelector('#apSideCard');

  // Populate X & Y direction selectors grouped by question
  dirs.forEach((d, i) => {
    const ox = document.createElement('option');
    ox.value = i;
    ox.textContent = `[${d.group}] More "${d.name}"`;
    xSel.appendChild(ox);
    const oy = ox.cloneNode(true);
    ySel.appendChild(oy);
  });
  xSel.value = xIdx;
  ySel.value = yIdx;

  function spriteDivHtml(slot, sizePx, borderCol = 'rgba(29,27,25,0.35)') {
    const bgW = sp.cols * sizePx;
    const bgH = sp.rows * sizePx;
    const bgX = -(slot % sp.cols) * sizePx;
    const bgY = -Math.floor(slot / sp.cols) * sizePx;
    return `<div style="width:${sizePx}px;height:${sizePx}px;margin:0 auto;border-radius:2px;border:1px solid ${borderCol};background-color:#0b0b10;background-image:url('${sp.url}');background-size:${bgW}px ${bgH}px;background-position:${bgX}px ${bgY}px;"></div>`;
  }

  function renderModelButtons() {
    modelsEl.innerHTML = Object.entries(plateData.models)
      .map(
        ([mk, m]) =>
          `<button class="chip ap-mbtn ${mk === modelKey ? 'active' : ''}" data-mk="${mk}">${m.name}</button>`
      )
      .join('');
    modelsEl.querySelectorAll('.ap-mbtn').forEach((b) => {
      b.addEventListener('click', () => {
        modelKey = b.dataset.mk;
        handleOffsetSD = 0;
        walkSlider.value = 0;
        renderModelButtons();
        renderAll();
      });
    });
  }

  // Screen coordinates cache for click picking
  let screenPts = [];

  function renderPlateCanvas() {
    const m = plateData.models[modelKey];
    const xs = m.scores[xIdx];
    const ys = m.scores[yIdx];
    const dx = dirs[xIdx];
    const dy = dirs[yIdx];
    const vCol = votes[dx.key];
    const nns = new Set(m.nn6[selGal] || []);
    const cosXY = m.cos[xIdx][yIdx];

    const ctx = canvas.getContext('2d');
    const W = canvas.width,
      H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const padL = 56,
      padR = 26,
      padT = 24,
      padB = 46;
    const pW = W - padL - padR,
      pH = H - padT - padB;

    // Robust [-2.8, +2.8] SD coordinate framing
    const lim = 2.85;
    const toX = (v) => padL + ((Math.max(-lim, Math.min(lim, v)) + lim) / (2 * lim)) * pW;
    const toY = (v) => padT + (1 - (Math.max(-lim, Math.min(lim, v)) + lim) / (2 * lim)) * pH;

    // Fine L-shaped Almagest ink axes with arrowheads
    ctx.strokeStyle = '#1d1b19';
    ctx.lineWidth = 1.15;
    ctx.beginPath();
    ctx.moveTo(padL, padT + 4);
    ctx.lineTo(padL, H - padB);
    ctx.lineTo(W - padR - 4, H - padB);
    ctx.stroke();

    // Arrowheads
    ctx.fillStyle = '#1d1b19';
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL - 3.5, padT + 7);
    ctx.lineTo(padL + 3.5, padT + 7);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(W - padR, H - padB);
    ctx.lineTo(W - padR - 7, H - padB - 3.5);
    ctx.lineTo(W - padR - 7, H - padB + 3.5);
    ctx.fill();

    // Axis labels
    ctx.fillStyle = '#1d1b19';
    ctx.font = '600 13px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(`More "${dx.name}"  (r = ${m.r[xIdx].toFixed(2)}, AUC ${m.auc[xIdx].toFixed(2)})`, padL + pW / 2, H - 14);
    ctx.save();
    ctx.translate(19, padT + pH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(`More "${dy.name}"  (r = ${m.r[yIdx].toFixed(2)})`, 0, 0);
    ctx.restore();

    // Tilted Red-Pencil Line passing through selected galaxy with exact slope = cos(u_x, u_y)!
    const sx0 = xs[selGal],
      sy0 = ys[selGal];
    ctx.save();
    ctx.strokeStyle = '#9e1b12';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(toX(sx0 - 3.2), toY(sy0 - 3.2 * cosXY));
    ctx.lineTo(toX(sx0 + 3.2), toY(sy0 + 3.2 * cosXY));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#9e1b12';
    ctx.font = 'italic 11.5px Inter, sans-serif';
    const lblX = Math.min(W - padR - 55, toX(sx0 + 1.55));
    const lblY = Math.max(padT + 14, Math.min(H - padB - 10, toY(sy0 + 1.55 * cosXY) - 6));
    ctx.fillText(`walk "${dx.name}"`, lblX, lblY);
    ctx.restore();

    // Plot all 720 real galaxies (PuBu cream-slate -> deep cerulean volunteer vote colour ramp)
    screenPts = new Array(N);
    for (let i = 0; i < N; i++) {
      const px = toX(xs[i]);
      const py = toY(ys[i]);
      screenPts[i] = [px, py];
      if (i === selGal || nns.has(i)) continue;
      const v = vCol[i] ?? 0;
      const r = Math.round(196 - v * 170);
      const g = Math.round(204 - v * 102);
      const b = Math.round(218 - v * 46);
      ctx.fillStyle = `rgba(${r},${g},${b},${(0.45 + 0.48 * v).toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(px, py, 3.3, 0, Math.PI * 2);
      ctx.fill();
    }

    // Highlight 6 Nearest Neighbours in encoder space (numbered 2..7 in forest green!)
    const nnArr = m.nn6[selGal] || [];
    nnArr.forEach((ni, idx) => {
      const [px, py] = screenPts[ni];
      ctx.fillStyle = '#1b6b3a';
      ctx.strokeStyle = '#efe9dc';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(px, py, 6.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#1b6b3a';
      ctx.font = '700 11.5px Inter, sans-serif';
      ctx.fillText(String(idx + 2), px + 8, py - 5);
    });

    // Highlight walk handle position along red line
    const hx = toX(sx0 + handleOffsetSD);
    const hy = toY(sy0 + handleOffsetSD * cosXY);
    if (Math.abs(handleOffsetSD) > 0.05) {
      ctx.strokeStyle = '#9e1b12';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(hx, hy, 7.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Highlight Selected Galaxy #1 in terracotta red
    const [spx, spy] = screenPts[selGal];
    ctx.fillStyle = '#b8321a';
    ctx.strokeStyle = '#efe9dc';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(spx, spy, 7.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#9e1b12';
    ctx.font = '700 13px Inter, sans-serif';
    ctx.fillText('1', spx + 9, spy - 6);

    titleEl.textContent = `"${dx.name}" against "${dy.name}" — in ${m.name}`;
    const tiltWord =
      Math.abs(cosXY) < 0.08
        ? `are nearly orthogonal (cos ${cosXY >= 0 ? '+' : ''}${cosXY.toFixed(2)}), so walking towards "${dx.name}" stays horizontal without changing "${dy.name}".`
        : `overlap in ${m.name} (cos ${cosXY >= 0 ? '+' : ''}${cosXY.toFixed(2)}), so walking towards "${dx.name}" also ${cosXY > 0 ? 'climbs' : 'descends'} along "${dy.name}": that is why the dashed red line tilts.`;
    entNote.textContent = `* "${dx.name}" and "${dy.name}" ${tiltWord}`;
  }

  function renderHistogramAndFilm() {
    const m = plateData.models[modelKey];
    const xs = m.scores[xIdx];
    const dx = dirs[xIdx];
    const vCol = votes[dx.key];

    rLeft.textContent = `Less "${dx.name}"`;
    rRight.textContent = `More "${dx.name}"`;
    rMid.textContent =
      Math.abs(handleOffsetSD) < 0.05
        ? `Centred on Galaxy ${gals[selGal].oid} (drag slider to walk along red line)`
        : `Walking ${handleOffsetSD >= 0 ? '+' : ''}${handleOffsetSD.toFixed(1)} SD along "${dx.name}" from Galaxy ${gals[selGal].oid}`;

    // 28-bin stacked histogram of projections along xIdx (split into <50% vote grey vs >=50% vote ochre)
    const nBins = 28,
      lo = -2.8,
      hi = 2.8;
    const bLow = new Array(nBins).fill(0);
    const bHigh = new Array(nBins).fill(0);
    for (let i = 0; i < N; i++) {
      const b = Math.min(nBins - 1, Math.max(0, Math.floor(((xs[i] - lo) / (hi - lo)) * nBins)));
      if ((vCol[i] ?? 0) >= 0.5) bHigh[b]++;
      else bLow[b]++;
    }
    const maxB = Math.max(1, ...bLow.map((v, i) => v + bHigh[i]));
    const W = 680,
      H = 54,
      bw = W / nBins;
    let hs = `<line x1="0" y1="${H - 4}" x2="${W}" y2="${H - 4}" stroke="#1d1b19" stroke-width="1"/>`;
    for (let b = 0; b < nBins; b++) {
      const hLo = (bLow[b] / maxB) * (H - 12);
      const hHi = (bHigh[b] / maxB) * (H - 12);
      const x = b * bw + 1;
      hs += `<rect x="${x}" y="${H - 4 - hLo}" width="${bw - 2}" height="${hLo}" fill="rgba(29,27,25,0.22)"/>`;
      hs += `<rect x="${x}" y="${H - 4 - hLo - hHi}" width="${bw - 2}" height="${hHi}" fill="rgba(184,92,38,0.68)"/>`;
    }
    const curS = xs[selGal] + handleOffsetSD;
    const curX = Math.max(4, Math.min(W - 4, ((curS - lo) / (hi - lo)) * W));
    hs += `<line x1="${curX}" y1="2" x2="${curX}" y2="${H - 1}" stroke="#9e1b12" stroke-width="2.4"/>`;
    histSvg.innerHTML = hs;

    // 7-Polaroid real SDSS filmstrip walking along z16[selGal] + ds * u16[xIdx]
    const z0 = m.z16[selGal];
    const u = m.u16[xIdx];
    const steps = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
    const used = new Set();
    const sortedScores = [...xs].sort((a, b) => a - b);

    const cardsHtml = steps
      .map((st, si) => {
        const ds = handleOffsetSD + st;
        let pick = -1;
        if (Math.abs(ds) < 0.04 && !used.has(selGal)) {
          pick = selGal;
        } else {
          // Find real galaxy closest to z0 + ds * 2.2 * u in 16-D core!
          let bestD = Infinity;
          for (let g = 0; g < N; g++) {
            if (used.has(g)) continue;
            const zg = m.z16[g];
            let dist = 0;
            for (let d = 0; d < 16; d++) {
              const diff = zg[d] - (z0[d] + ds * 2.1 * u[d]);
              dist += diff * diff;
            }
            if (dist < bestD) {
              bestD = dist;
              pick = g;
            }
          }
        }
        used.add(pick);
        const isCenter = si === 3;
        const pctRank = Math.round(
          (sortedScores.filter((v) => v <= xs[pick]).length / N) * 100
        );
        const votePct = Math.round((vCol[pick] ?? 0) * 100);
        const rot = ((pick * 7) % 5) - 2;
        return `
        <div class="ap-fcard" data-gid="${pick}" style="background:#faf6ec;padding:6px 6px 8px;border-radius:3px;box-shadow:0 2px 6px rgba(0,0,0,0.16);border:${isCenter ? '2px solid #9e1b12' : '1px solid rgba(29,27,25,0.15)'};transform:rotate(${isCenter ? 0 : rot * 0.6}deg);cursor:pointer;text-align:center;">
          ${spriteDivHtml(pick, 72)}
          <div style="font-size:10.5px;font-weight:600;color:#1d1b19;margin-top:5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">#${pick}</div>
          <div style="font-size:9.5px;color:#555046;font-family:var(--mono);">P${pctRank} &middot; ${votePct}%</div>
        </div>`;
      })
      .join('');

    filmEl.innerHTML = cardsHtml;
    filmEl.querySelectorAll('.ap-fcard').forEach((card) => {
      card.addEventListener('click', () => {
        selGal = Number(card.dataset.gid);
        handleOffsetSD = 0;
        walkSlider.value = 0;
        renderAll();
      });
    });
  }

  function renderSideSpecimen() {
    const m = plateData.models[modelKey];
    const g = gals[selGal];
    const dx = dirs[xIdx];
    const dy = dirs[yIdx];
    const vx = Math.round((votes[dx.key]?.[selGal] ?? 0) * 100);
    const vy = Math.round((votes[dy.key]?.[selGal] ?? 0) * 100);
    const sx = m.scores[xIdx][selGal];
    const sy = m.scores[yIdx][selGal];

    const nnCards = (m.nn6[selGal] || [])
      .map(
        (ni, idx) => `
        <div class="ap-nncard" data-gid="${ni}" style="background:#faf6ec;padding:5px 5px 6px;border-radius:3px;box-shadow:0 1px 4px rgba(0,0,0,0.14);cursor:pointer;text-align:center;">
          ${spriteDivHtml(ni, 66)}
          <div style="font-size:10.5px;font-weight:700;color:#1b6b3a;margin-top:3px;">${idx + 2} &middot; #${ni}</div>
        </div>`
      )
      .join('');

    sideCard.innerHTML = `
      <div style="font-size:21px;font-weight:700;color:#1d1b19;letter-spacing:-0.02em;">Galaxy #${selGal}</div>
      <div style="font-size:11px;font-family:var(--mono);color:#555046;margin-bottom:10px;">SDSS ${g.oid} &middot; r=${g.mag} &middot; R=${g.rad}" &middot; b/a=${g.ba}</div>
      <div style="background:#faf6ec;padding:10px 10px 12px;border-radius:4px;box-shadow:0 3px 10px rgba(0,0,0,0.16);display:inline-block;margin-bottom:10px;">
        ${spriteDivHtml(selGal, 140)}
        <div style="font-size:11px;text-align:center;color:#3d3a34;margin-top:6px;font-style:italic;">Real SDSS DR7 gri cutout</div>
      </div>
      <div style="font-size:12.5px;line-height:1.52;color:#1d1b19;margin-bottom:12px;">
        <strong>Volunteers vs ${m.name}:</strong><br/>
        &bull; <strong>${dx.name}:</strong> Volunteers <strong>${vx}%</strong> &middot; Encoder <span style="font-family:var(--mono);">${sx >= 0 ? '+' : ''}${sx.toFixed(2)} SD</span><br/>
        &bull; <strong>${dy.name}:</strong> Volunteers <strong>${vy}%</strong> &middot; Encoder <span style="font-family:var(--mono);">${sy >= 0 ? '+' : ''}${sy.toFixed(2)} SD</span><br/>
        &bull; Smooth <strong>${Math.round((votes.smooth?.[selGal] ?? 0) * 100)}%</strong> &middot; Spiral <strong>${Math.round((votes.spiral?.[selGal] ?? 0) * 100)}%</strong> &middot; Bar <strong>${Math.round((votes.bar?.[selGal] ?? 0) * 100)}%</strong>
      </div>
      <div style="font-size:12.5px;font-weight:700;color:#1d1b19;margin-bottom:6px;">Nearest in ${m.name} (2–7)</div>
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:7px;">${nnCards}</div>
    `;

    sideCard.querySelectorAll('.ap-nncard').forEach((c) => {
      c.addEventListener('click', () => {
        selGal = Number(c.dataset.gid);
        handleOffsetSD = 0;
        walkSlider.value = 0;
        renderAll();
      });
    });
  }

  function renderAll() {
    renderPlateCanvas();
    renderHistogramAndFilm();
    renderSideSpecimen();
  }

  // Click any speck on the Plate canvas to select that galaxy!
  canvas.addEventListener('click', (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const my = ((e.clientY - rect.top) / rect.height) * canvas.height;
    let best = -1,
      bestD = 400; // within 20px
    for (let i = 0; i < screenPts.length; i++) {
      const dx = screenPts[i][0] - mx,
        dy = screenPts[i][1] - my;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD) {
        bestD = d2;
        best = i;
      }
    }
    if (best >= 0) {
      selGal = best;
      handleOffsetSD = 0;
      walkSlider.value = 0;
      renderAll();
    }
  });

  xSel.addEventListener('change', () => {
    xIdx = Number(xSel.value);
    handleOffsetSD = 0;
    walkSlider.value = 0;
    renderAll();
  });
  ySel.addEventListener('change', () => {
    yIdx = Number(ySel.value);
    renderAll();
  });
  walkSlider.addEventListener('input', () => {
    handleOffsetSD = Number(walkSlider.value);
    renderPlateCanvas();
    renderHistogramAndFilm();
  });
  walkReset.addEventListener('click', () => {
    handleOffsetSD = 0;
    walkSlider.value = 0;
    renderAll();
  });

  renderModelButtons();
  renderAll();
}
