/**
 * GoodfireRadialWheel.js —
 *  1. mountGoodfireWheels: True Goodfire-Parity Radial Neuron Firing Maps with THREE live colouring modes:
 *       - "1. Neuron's Catalogue Geometry" (data-discovered SDSS geometric wedges)
 *       - "2. Unmask The Floor (FITS Pixels + Subspace)" (reclaims 93–100% of the former grey floor wedge
 *         into Hidden Inner Pixel Bars/Spindles, Uncatalogued Companion Dipoles, Sub-Threshold Continuum,
 *         and Orthogonal Core-16 Cross-Talk!)
 *       - "3. Human Galaxy Zoo Class" (shows why human categories look artificially messy/high-floor)
 *  2. mountFloorForensicsExplorer: Dedicated Interactive Forensics Studio decomposing 'The Floor' across
 *     all 384 neurons (from 100% bullseye down to 0–2% near-zero vector cancellation) + real annotated
 *     SDSS cutout evidence gallery of unmasked floor galaxies.
 */

export function mountGoodfireWheels(container, geomData) {
  if (!container || !geomData || !geomData.neurons) return;

  const neurons = geomData.neurons;
  const gz2Stories = geomData.gz2_stories;
  const forensicCats = geomData.forensic_categories || [];
  const galaxies = geomData.galaxies;
  const sp = geomData.sprite;
  const hasForensic = forensicCats.length >= 6 && neurons[0]?.points?.[0]?.length >= 7;

  let activeIdx = 0;
  let colorMode = 'geom'; // 'geom' | 'forensic' | 'gz2'
  let isolatedIdx = null;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">What Individual Neurons Actually Detect: Geometric Primitives, Human Labels &amp; Unmasking "The Floor"</h3>
          <p class="fig-sub">
            Each neuron below has its <strong>own data-discovered geometric hierarchy</strong> across ${geomData.n_corpus.toLocaleString()} held-out galaxies (centre = 100% max; rings = 50%, 20%, 10%, 5%). Switch between <strong>Catalogue Geometry</strong>, <strong>Unmask "The Floor" (Pixel + Subspace Forensics)</strong>, and <strong>Human Galaxy Zoo Class</strong>.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-cmode="geom">1. Catalogue Geometry</button>
          ${hasForensic ? `<button class="seg-btn" data-cmode="forensic">2. Unmask "The Floor" (Pixels)</button>` : ''}
          <button class="seg-btn" data-cmode="gz2">3. Galaxy Zoo Class</button>
        </div>
      </div>

      <!-- 5-Neuron Goodfire Comparison Strip -->
      <div class="wheel-strip" id="gfStrip"></div>

      <!-- All 8 Showcase Neurons Chip Selector -->
      <div id="gfChips" style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:16px;"></div>

      <!-- Main Wheel Stage -->
      <div class="wheel-stage" style="grid-template-columns:1.22fr 0.78fr;">
        <div>
          <svg id="gfBigSvg" viewBox="-1.68 -1.34 3.36 2.68" style="width:100%;height:auto;display:block;margin:0 auto;"></svg>
          <div id="gfPills" style="display:flex;flex-wrap:wrap;gap:6px;justify-content:center;margin-top:8px;"></div>
        </div>

        <div>
          <div id="gfNeuronSummary" style="margin-bottom:14px;padding-bottom:12px;border-bottom:1px solid var(--line);"></div>

          <!-- Instant 100%-Coverage Spritesheet Galaxy Preview -->
          <div class="hover-galaxy-box" id="gfHoverBox"></div>

          <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px;">
            <strong style="font-size:12.5px;color:var(--ink);">Firing-Spectrum Broadening (100% &rarr; 5%)</strong>
            <span style="font-size:11px;color:var(--muted);">Shannon entropy (bits)</span>
          </div>
          <div id="gfSpectrum"></div>
        </div>
      </div>
    </div>
  `;

  const stripEl = container.querySelector('#gfStrip');
  const chipsEl = container.querySelector('#gfChips');
  const bigSvg = container.querySelector('#gfBigSvg');
  const pillsEl = container.querySelector('#gfPills');
  const sumEl = container.querySelector('#gfNeuronSummary');
  const hoverBox = container.querySelector('#gfHoverBox');
  const specEl = container.querySelector('#gfSpectrum');

  function getActivePalette(n) {
    if (colorMode === 'forensic' && hasForensic) return forensicCats;
    if (colorMode === 'gz2') return gz2Stories;
    return n.wedges;
  }

  function getPointCatIdx(pt) {
    if (colorMode === 'forensic' && hasForensic) return pt[6] ?? 0;
    if (colorMode === 'gz2') return pt[3];
    return pt[2];
  }

  function polarArcPath(r, a1, a2) {
    const x1 = r * Math.cos(a1),
      y1 = -r * Math.sin(a1);
    const x2 = r * Math.cos(a2),
      y2 = -r * Math.sin(a2);
    const large = Math.abs(a1 - a2) > Math.PI ? 1 : 0;
    return `M ${x1.toFixed(3)} ${y1.toFixed(3)} A ${r} ${r} 0 ${large} 1 ${x2.toFixed(3)} ${y2.toFixed(3)}`;
  }

  function renderMiniSvg(n) {
    const pal = getActivePalette(n);
    let s = `<circle cx="0" cy="0" r="1.02" fill="var(--surface)" stroke="var(--line)" stroke-width="0.015"/>`;
    [0.23, 0.54, 0.77].forEach((r) => {
      s += `<circle cx="0" cy="0" r="${r}" fill="none" stroke="var(--line)" stroke-width="0.01" stroke-dasharray="0.03,0.03"/>`;
    });
    n.arcs.forEach((arc) => {
      const col = colorMode === 'forensic' && arc.wi === 7 ? '#c25e28' : n.wedges[arc.wi].color;
      s += `<path d="${polarArcPath(1.055, arc.a1, arc.a2)}" fill="none" stroke="${col}" stroke-width="0.032" stroke-linecap="round"/>`;
    });
    n.points.forEach((pt) => {
      const [x, y, , , f] = pt;
      const cIdx = getPointCatIdx(pt);
      const col = pal[cIdx]?.color || '#94a3b8';
      const op = colorMode === 'forensic' && cIdx === 0 ? 0.22 : 0.48 + 0.5 * f;
      s += `<circle cx="${x}" cy="${-y}" r="${(0.014 + 0.013 * f).toFixed(3)}" fill="${col}" fill-opacity="${op.toFixed(2)}"/>`;
    });
    return `<svg viewBox="-1.12 -1.12 2.24 2.24" style="width:100%;display:block;">${s}</svg>`;
  }

  function renderControls() {
    stripEl.innerHTML = neurons
      .slice(0, 5)
      .map(
        (n, i) => `
        <div class="mini-wheel-card ${i === activeIdx ? 'active' : ''}" data-idx="${i}">
          ${renderMiniSvg(n)}
          <div class="mini-wheel-title">
            <span>${n.title.replace(' Detector', '')}</span>
            <span style="font-size:11px;color:var(--muted);font-family:var(--mono);">#${n.neuron}</span>
          </div>
          <div class="mini-wheel-sub">
            Geom AUC <span class="num">${n.geom_auc.toFixed(3)}</span> &middot; GZ2 <span class="num">${n.gz2_auc.toFixed(3)}</span>
          </div>
        </div>`
      )
      .join('');
    stripEl.querySelectorAll('.mini-wheel-card').forEach((c) => {
      c.addEventListener('click', () => {
        activeIdx = Number(c.dataset.idx);
        isolatedIdx = null;
        renderControls();
        renderActive();
      });
    });

    chipsEl.innerHTML = neurons
      .map(
        (n, i) =>
          `<button class="chip gf-nchip ${i === activeIdx ? 'active' : ''}" data-idx="${i}" style="font-size:11.5px;padding:4px 10px;">#${n.neuron} · ${n.title.replace(' Detector', '')}</button>`
      )
      .join('');
    chipsEl.querySelectorAll('.gf-nchip').forEach((b) => {
      b.addEventListener('click', () => {
        activeIdx = Number(b.dataset.idx);
        isolatedIdx = null;
        renderControls();
        renderActive();
      });
    });
  }

  function showDotGalaxy(n, pt) {
    const [, , wi, zi, frac, gIdx] = pt;
    const fIdx = pt[6] ?? 0;
    const g = galaxies[String(gIdx)];
    const wObj = n.wedges[wi];
    const zObj = gz2Stories[zi];
    const fObj = hasForensic ? forensicCats[fIdx] : null;
    if (!g) return;
    const [slot, oid, ba, rad, mag, edge, spiral, smooth, bar, ba_in, comp_pk, m2_amp] = g;
    const dispSize = 88;
    const bgW = sp.cols * dispSize;
    const bgH = sp.rows * dispSize;
    const bgX = -(slot % sp.cols) * dispSize;
    const bgY = -Math.floor(slot / sp.cols) * dispSize;
    const pal = getActivePalette(n);
    const activeCol = pal[getPointCatIdx(pt)]?.color || wObj.color;

    const headline =
      colorMode === 'forensic' && fObj
        ? fObj.name
        : wi === 7 && fObj && fIdx > 0
          ? `${wObj.name} → Unmasked: ${fObj.name}`
          : wObj.name;

    const pixLine =
      ba_in !== undefined
        ? `<div style="font-family:var(--mono);font-size:10.5px;color:var(--accent);margin-top:2px;">
            FITS pixels: inner b/a=${ba_in} &middot; m=2=${m2_amp} &middot; companion=${Math.round(comp_pk * 100)}%
          </div>`
        : '';

    hoverBox.innerHTML = `
      <div style="width:${dispSize}px;height:${dispSize}px;border-radius:8px;border:2px solid ${activeCol};flex-shrink:0;background-image:url('${sp.url}');background-size:${bgW}px ${bgH}px;background-position:${bgX}px ${bgY}px;"></div>
      <div style="font-size:12px;line-height:1.48;min-width:0;">
        <div style="font-weight:600;color:var(--ink);font-size:12.5px;">${headline}</div>
        <div style="color:var(--muted);margin-bottom:3px;">
          GZ2: <strong style="color:${zObj.color};">${zObj.name}</strong> &middot; <span class="num">${(frac * 100).toFixed(1)}%</span> of max
        </div>
        <div style="font-family:var(--mono);font-size:11px;color:var(--ink-body);">
          Outer b/a=${ba} &middot; R=${rad}" &middot; r=${mag}m &middot; ID ${oid}
        </div>
        ${pixLine}
      </div>
    `;
  }

  function renderActive() {
    const n = neurons[activeIdx];
    const activePalette = getActivePalette(n);

    const unmaskedBanner =
      colorMode === 'forensic' && n.floor_unmasked_pct
        ? `<div style="margin-top:6px;padding:6px 10px;border-radius:6px;background:var(--accent-bg);font-size:11.5px;color:var(--ink-body);">
            <strong>Former "Floor" Wedge Unmasked:</strong> ${n.floor_unmasked_pct[0]}% Hidden Inner Bar/Spindle &middot; ${n.floor_unmasked_pct[1]}% Companion Dipole &middot; ${n.floor_unmasked_pct[2]}% Mild Continuum &middot; ${n.floor_unmasked_pct[3]}% Ortho Core-16 &middot; only <strong>${n.floor_unmasked_pct[4]}%</strong> True Residual/Low-SNR!
          </div>`
        : '';

    sumEl.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px;">
        <strong style="font-size:15px;color:var(--ink);">Neuron #${n.neuron} (${n.sign > 0 ? '+' : '−'}) &mdash; ${n.title}</strong>
        <span style="font-size:11.5px;font-family:var(--mono);color:var(--muted);">Geom AUC ${n.geom_auc}</span>
      </div>
      <div style="font-size:12.5px;color:var(--muted);line-height:1.55;">${n.explain}</div>
      ${unmaskedBanner}
    `;

    const rings = [
      [0.23, 'half of max'],
      [0.54, '20%'],
      [0.77, '10%'],
      [1.0, '5%'],
    ];
    let s = `<circle cx="0" cy="0" r="1.015" fill="var(--stage)" stroke="var(--line)" stroke-width="0.007"/>`;
    rings.forEach(([r, lbl]) => {
      s += `<circle cx="0" cy="0" r="${r}" fill="none" stroke="var(--line-strong)" stroke-width="0.006" stroke-dasharray="${r === 1 ? 'none' : '0.018,0.018'}"/>`;
      s += `<text x="0.02" y="${-r + 0.04}" font-size="0.05" fill="var(--muted)" font-family="Inter, sans-serif">${lbl}</text>`;
    });
    s += `<text x="0" y="0.018" font-size="0.052" text-anchor="middle" fill="var(--muted)" font-family="Inter, sans-serif" font-weight="600">max</text>`;

    // Outer Goodfire perimeter arcs + radial wedge labels!
    n.arcs.forEach((arc) => {
      const w = n.wedges[arc.wi];
      const isFloorWedge = arc.wi === 7;
      const dim = colorMode === 'geom' && isolatedIdx !== null && isolatedIdx !== arc.wi;
      const arcCol =
        colorMode === 'geom'
          ? w.color
          : colorMode === 'forensic'
            ? isFloorWedge
              ? '#c25e28'
              : 'var(--line-strong)'
            : 'var(--line-strong)';
      s += `<path d="${polarArcPath(1.055, arc.a1, arc.a2)}" fill="none" stroke="${arcCol}" stroke-width="${colorMode === 'forensic' && isFloorWedge ? '0.032' : '0.022'}" stroke-linecap="round" stroke-opacity="${dim ? 0.2 : 0.95}"/>`;

      const lx = 1.12 * Math.cos(arc.amid);
      const ly = -1.12 * Math.sin(arc.amid);
      const anchor = Math.cos(arc.amid) > 0.2 ? 'start' : Math.cos(arc.amid) < -0.2 ? 'end' : 'middle';
      const rawName = colorMode === 'forensic' && isFloorWedge ? 'Unmasked Floor!' : w.name.split('(')[0].trim();
      const words = rawName.split(/\s+/);
      const line1 = words.length > 2 ? words.slice(0, 2).join(' ') : words.join(' ');
      const line2 = words.length > 2 ? words.slice(2).join(' ') : '';
      s += `<text class="gf-wlbl" data-wi="${arc.wi}" x="${lx.toFixed(3)}" y="${(ly - (line2 ? 0.015 : -0.016)).toFixed(3)}" font-size="0.048" text-anchor="${anchor}" fill="${dim ? 'var(--subtle)' : colorMode === 'forensic' && isFloorWedge ? '#c25e28' : 'var(--ink)'}" font-family="Inter, sans-serif" font-weight="600" style="cursor:pointer;">
        <tspan x="${lx.toFixed(3)}">${line1}</tspan>${line2 ? `<tspan x="${lx.toFixed(3)}" dy="0.058">${line2}</tspan>` : ''}
      </text>`;
    });

    // All points
    n.points.forEach((pt, pi) => {
      const [x, y, , , f] = pt;
      const catIdx = getPointCatIdx(pt);
      const col = activePalette[catIdx]?.color || '#94a3b8';
      const dim =
        isolatedIdx !== null
          ? isolatedIdx !== catIdx
          : colorMode === 'forensic' && catIdx === 0; // In Forensic mode, spotlight the unmasked floor dots brightly!
      const rad = dim ? 0.010 : colorMode === 'forensic' && catIdx > 0 ? 0.019 + 0.013 * f : 0.013 + 0.014 * f;
      const op = dim ? (colorMode === 'forensic' && isolatedIdx === null ? 0.22 : 0.08) : 0.55 + 0.43 * f;
      s += `<circle class="wf-dot" data-pi="${pi}" cx="${x}" cy="${-y}" r="${rad.toFixed(3)}" fill="${col}" fill-opacity="${op.toFixed(2)}" style="cursor:pointer;"/>`;
    });

    bigSvg.innerHTML = s;

    bigSvg.querySelectorAll('.wf-dot').forEach((dot) => {
      dot.addEventListener('mouseenter', () => {
        showDotGalaxy(n, n.points[Number(dot.dataset.pi)]);
      });
    });
    bigSvg.querySelectorAll('.gf-wlbl').forEach((lbl) => {
      lbl.addEventListener('click', () => {
        if (colorMode !== 'geom') return;
        const wi = Number(lbl.dataset.wi);
        isolatedIdx = isolatedIdx === wi ? null : wi;
        renderActive();
      });
    });

    // Default preview: in forensic mode, show the strongest unmasked-floor dot; otherwise strongest overall dot
    if (n.points.length) {
      let bestPt = n.points[0];
      const pool = colorMode === 'forensic' ? n.points.filter((p) => (p[6] ?? 0) > 0) : n.points;
      const arr = pool.length ? pool : n.points;
      for (const pt of arr) if (pt[4] > bestPt[4] || bestPt === n.points[0]) bestPt = pt;
      showDotGalaxy(n, bestPt);
    }

    // Interactive category filter pills
    pillsEl.innerHTML = activePalette
      .map((cat, idx) => {
        const active = isolatedIdx === idx;
        return `<button class="chip gf-cpill" data-cidx="${idx}" style="border-color:${active ? cat.color : 'var(--line-strong)'};background:${active ? cat.color : 'var(--surface)'};color:${active ? '#fff' : 'var(--ink-body)'};font-size:11px;padding:3px 9px;">
          <span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${active ? '#fff' : cat.color};margin-right:5px;"></span>${cat.name.split('(')[0].trim()}
        </button>`;
      })
      .join('');
    pillsEl.querySelectorAll('.gf-cpill').forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.dataset.cidx);
        isolatedIdx = isolatedIdx === idx ? null : idx;
        renderActive();
      });
    });

    // Firing spectrum stacked bars
    const specRows =
      colorMode === 'forensic' && n.spec_forensic
        ? n.spec_forensic
        : colorMode === 'geom'
          ? n.spec_geom
          : n.spec_gz2;
    specEl.innerHTML = specRows
      .map((b, bi) => {
        const ent = n.spec_geom[bi]?.entropy ?? '';
        const segs = b.pcts
          .map((pct, ci) =>
            pct > 0.5
              ? `<div style="width:${pct}%;background:${activePalette[ci]?.color || '#94a3b8'};" title="${activePalette[ci]?.name}: ${pct}%"></div>`
              : ''
          )
          .join('');
        return `
        <div class="spec-row">
          <span style="color:var(--ink-body);font-weight:500;">${b.band}</span>
          <div class="spec-bar">${segs}</div>
          <span style="color:var(--muted);text-align:right;font-family:var(--mono);font-size:11px;">${ent ? ent + 'b' : ''}</span>
        </div>`;
      })
      .join('');
  }

  container.querySelectorAll('[data-cmode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-cmode]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      colorMode = btn.dataset.cmode;
      isolatedIdx = null;
      renderControls();
      renderActive();
    });
  });

  renderControls();
  renderActive();
}

/* ========================================================================== */
/* INTERACTIVE FLOOR FORENSICS & SUB-5% VECTOR CANCELLATION EXPLORER          */
/* ========================================================================== */
export function mountFloorForensicsExplorer(container, floorData) {
  if (!container || !floorData || !floorData.global_384_subspace_bands) return;

  let scope = 'all384'; // 'all384' or neuron index 0..7
  let metricMode = 'dom'; // 'dom' (% of galaxies where each subspace is dominant) | 'signed' (shows sub-5% destructive vector cancellation!)
  let activeMech = 1; // 1..5 exemplar tabs

  const cats = floorData.forensic_categories || [];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Why We Reclassified the Former "Floor": FITS-Pixel Geometry (&ge;5%) vs. 16-D Vector Cancellation (&lt;5%)</h3>
          <p class="fig-sub">
            Inspecting raw 256&times;256 FITS pixels proved that <strong>99.1%</strong> of galaxies previously left unmatched above 5% by single-ellipse SDSS catalogue rules are genuine physical geometry (now classified directly into named wedges in the Observatory above). Below 5% of max, weak activations arise from <strong>16-D vector cancellation</strong> rather than tail noise (&lt;0.8%).
          </p>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;" id="ffScopeChips">
          <button class="chip active" data-sc="all384">All 384 Neurons (Mean)</button>
          ${floorData.neurons
            .map((n, i) => `<button class="chip" data-sc="${i}">#${n.neuron}</button>`)
            .join('')}
        </div>
      </div>

      <div class="stage-panel">
        <div style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:22px;align-items:start;" class="ap-grid">
          <!-- LEFT: 6-Ring Subspace Attribution (50-100% down to 0-2%) -->
          <div style="background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
              <strong style="font-size:13px;color:var(--ink);" id="ffLeftTitle">Where Positive Firings Come From Across Activation Rings</strong>
              <div class="seg-group" id="ffMetricSeg">
                <button class="seg-btn active" data-mm="dom" style="font-size:11px;padding:4px 9px;">Dominant Driver %</button>
                <button class="seg-btn" data-mm="signed" style="font-size:11px;padding:4px 9px;">Signed Vector Cancellation</button>
              </div>
            </div>
            <div id="ffBandsChart"></div>
            <div style="display:flex;flex-wrap:wrap;gap:12px;font-size:11px;color:var(--ink-body);margin-top:10px;padding-top:8px;border-top:1px solid var(--line);">
              <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:#1e4d7b;margin-right:4px;"></span><strong>Primary Prototype</strong> (Core-16)</span>
              <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:#d97706;margin-right:4px;"></span><strong>Orthogonal Core-16</strong> (Cross-talk)</span>
              <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:#7c4dff;margin-right:4px;"></span><strong>Residual PCs 17–64</strong></span>
              <span><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:#94a3b8;margin-right:4px;"></span><strong>Tail Noise PCs 65–384</strong> (&lt;1%!)</span>
            </div>
          </div>

          <!-- RIGHT: Reclassified Physical/Pixel Categories -->
          <div style="background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px;">
            <strong style="font-size:13px;color:var(--ink);display:block;margin-bottom:4px;" id="ffRightTitle">Reclassified Physical &amp; FITS-Pixel Categories (&ge;5% Ring)</strong>
            <div style="font-size:11.5px;color:var(--muted);margin-bottom:10px;">
              Direct FITS pixel &amp; Core-16 decomposition of galaxies missed by single-ellipse SDSS catalogue cuts:
            </div>
            <div id="ffUnmaskedBars"></div>
          </div>
        </div>

        <!-- BOTTOM: Real Annotated SDSS Cutouts of Each Reclassified Physical Mechanism -->
        <div style="margin-top:18px;padding-top:16px;border-top:1px solid var(--line);">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
            <strong style="font-size:13px;color:var(--ink);">Real SDSS Cutout Evidence: Inspect Reclassified Galaxies by Physical/Pixel Category</strong>
            <div id="ffMechTabs" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
          </div>
          <div id="ffMechDesc" style="font-size:12.5px;color:var(--muted);margin-bottom:10px;"></div>
          <div id="ffExemplarGrid" style="display:grid;grid-template-columns:repeat(6, minmax(0,1fr));gap:10px;"></div>
        </div>
      </div>
    </div>
  `;

  const bandsEl = container.querySelector('#ffBandsChart');
  const unmaskedEl = container.querySelector('#ffUnmaskedBars');
  const leftTitle = container.querySelector('#ffLeftTitle');
  const rightTitle = container.querySelector('#ffRightTitle');
  const mechTabs = container.querySelector('#ffMechTabs');
  const mechDesc = container.querySelector('#ffMechDesc');
  const exGrid = container.querySelector('#ffExemplarGrid');

  function render() {
    const isAll = scope === 'all384';
    const nObj = isAll ? null : floorData.neurons[Number(scope)];
    const bandRows = isAll ? floorData.global_384_subspace_bands : nObj.subspace_bands;

    leftTitle.textContent = isAll
      ? 'All 384 Neurons: Subspace Driver Across Rings (100% → 0.1%)'
      : `Neuron #${nObj.neuron} (${nObj.title.replace(' Detector', '')}): Subspace Driver Across Rings`;

    const subColors = ['#1e4d7b', '#d97706', '#7c4dff', '#94a3b8'];
    const subNames = ['Primary Prototype', 'Ortho Core-16', 'Residual 17–64', 'Tail Noise 65–384'];

    if (metricMode === 'dom') {
      bandsEl.innerHTML = bandRows
        .map((r) => {
          const segs = r.dom_pct
            .map((p, i) =>
              p > 0.3
                ? `<div style="width:${p}%;background:${subColors[i]};" title="${subNames[i]}: ${p}%"></div>`
                : ''
            )
            .join('');
          return `
            <div style="display:grid;grid-template-columns:138px 1fr 94px;gap:10px;align-items:center;margin:8px 0;font-size:11.5px;">
              <span style="font-weight:600;color:var(--ink);">${r.band}</span>
              <div style="height:15px;border-radius:4px;overflow:hidden;display:flex;background:var(--stage);">${segs}</div>
              <span style="font-family:var(--mono);font-size:10.5px;text-align:right;color:var(--muted);">Proto ${r.dom_pct[0]}%</span>
            </div>`;
        })
        .join('');
    } else {
      bandsEl.innerHTML =
        `<div style="font-size:11.5px;color:var(--muted);margin-bottom:8px;">Below 5% of max, galaxies are <strong>negative</strong> on the primary prototype (blue) and only cross zero because secondary Core-16 loadings (amber) slightly outweigh it:</div>` +
        bandRows
          .map((r) => {
            const [pr, or, r6, tl] = r.signed_pct;
            return `
              <div style="display:grid;grid-template-columns:138px repeat(4, 1fr);gap:6px;align-items:center;padding:5px 8px;border-radius:6px;background:var(--stage);margin:5px 0;font-size:11px;">
                <strong style="color:var(--ink);">${r.band}</strong>
                <span style="font-family:var(--mono);color:${pr < 0 ? 'var(--warm)' : '#1e4d7b'};">Proto ${pr > 0 ? '+' : ''}${pr}%</span>
                <span style="font-family:var(--mono);color:#b45309;">Ortho ${or > 0 ? '+' : ''}${or}%</span>
                <span style="font-family:var(--mono);color:#6d28d9;">Res64 ${r6 > 0 ? '+' : ''}${r6}%</span>
                <span style="font-family:var(--mono);color:var(--muted);">Noise ${tl > 0 ? '+' : ''}${tl}%</span>
              </div>`;
          })
          .join('');
    }

    // Right panel: Unmasked breakdown of the former grey floor wedge
    const unmasked = isAll
      ? [0, 1, 2, 3, 4].map((k) =>
          Number(
            (
              floorData.neurons.reduce((acc, n) => acc + (n.unmasked_pct[k] || 0), 0) /
              Math.max(1, floorData.neurons.length)
            ).toFixed(1)
          )
        )
      : nObj.unmasked_pct;

    rightTitle.textContent = isAll
      ? 'Reclassified Physical & Pixel Categories (99.1% Resolved)'
      : `Neuron #${nObj.neuron}: Reclassified Physical & Pixel Categories`;

    unmaskedEl.innerHTML = cats
      .map(
        (c, i) => `
        <div style="margin:9px 0;cursor:pointer;" class="ff-bar-pick" data-mi="${i + 1}">
          <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:3px;">
            <strong style="color:var(--ink);">${c.name}</strong>
            <span style="font-family:var(--mono);font-weight:700;color:${c.color};">${unmasked[i]}%</span>
          </div>
          <div style="height:8px;background:var(--stage);border-radius:4px;overflow:hidden;">
            <div style="width:${Math.max(2, unmasked[i])}%;height:100%;background:${c.color};border-radius:4px;"></div>
          </div>
        </div>`
      )
      .join('');
    unmaskedEl.querySelectorAll('.ff-bar-pick').forEach((el) => {
      el.addEventListener('click', () => {
        activeMech = Number(el.dataset.mi);
        renderExemplars();
      });
    });

    renderExemplars();
  }

  function renderExemplars() {
    mechTabs.innerHTML = cats
      .map(
        (c, i) => `
        <button class="chip ${activeMech === i + 1 ? 'active' : ''}" data-mi="${i + 1}" style="font-size:11px;padding:4px 10px;">
          <span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${activeMech === i + 1 ? '#fff' : c.color};margin-right:5px;"></span>${c.name}
        </button>`
      )
      .join('');
    mechTabs.querySelectorAll('[data-mi]').forEach((b) => {
      b.addEventListener('click', () => {
        activeMech = Number(b.dataset.mi);
        renderExemplars();
      });
    });

    const catObj = cats[activeMech - 1];
    mechDesc.innerHTML = `<strong style="color:${catObj?.color || 'var(--ink)'};">${catObj?.name}:</strong> ${catObj?.desc || ''}`;

    const exList = floorData.exemplars?.[String(activeMech)] || [];
    exGrid.innerHTML = exList
      .map(
        (ex) => `
        <div style="background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:8px;">
          <img src="data:image/webp;base64,${ex.img}" alt="SDSS ${ex.oid}" style="width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px;display:block;border:1.5px solid ${catObj?.color || 'var(--ink)'};margin-bottom:6px;" />
          <div style="font-size:11px;font-weight:700;color:var(--ink);white-space:nowrap;">
            #${ex.neuron} &middot; <span style="font-family:var(--mono);color:var(--accent);">${ex.frac_pct}% max</span>
          </div>
          <div style="font-size:10.5px;color:var(--muted);line-height:1.35;margin-top:3px;">${ex.note}</div>
        </div>`
      )
      .join('');
  }

  container.querySelectorAll('[data-sc]').forEach((b) => {
    b.addEventListener('click', () => {
      container.querySelectorAll('[data-sc]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      scope = b.dataset.sc;
      render();
    });
  });

  container.querySelectorAll('[data-mm]').forEach((b) => {
    b.addEventListener('click', () => {
      container.querySelectorAll('[data-mm]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      metricMode = b.dataset.mm;
      render();
    });
  });

  render();
}
