/**
 * True Goodfire-Parity Radial Neuron Firing Maps:
 *  - Per-neuron data-discovered geometric wedge hierarchy (every neuron has its OWN geometric primitives!)
 *  - Toggle: "Color by Neuron's Geometry" vs "Color by Galaxy Zoo Class" (showing how a single clean
 *    geometric detector like b/a < 0.26 cuts across multiple human GZ2 classes!)
 *  - Curved coloured outer perimeter arcs + direct radial outer wedge labels around the circle
 *  - 100% live SDSS galaxy cutout preview on EVERY SINGLE DOT via wheel_sprites.webp!
 */

export function mountGoodfireWheels(container, geomData) {
  if (!container || !geomData || !geomData.neurons) return;

  const neurons = geomData.neurons;
  const gz2Stories = geomData.gz2_stories;
  const galaxies = geomData.galaxies;
  const sp = geomData.sprite;

  let activeIdx = 0;
  let colorMode = 'geom'; // 'geom' | 'gz2'
  let isolatedIdx = null;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">What Individual Neurons Actually Detect: Geometric Primitives vs. Human Labels</h3>
          <p class="fig-sub">
            Each neuron below has its <strong>own data-discovered geometric hierarchy</strong> across ${geomData.n_corpus.toLocaleString()} held-out galaxies (centre = 100% max; rings = 50%, 20%, 10%, 5%). Flip between <strong>Neuron's Geometry</strong> and <strong>Human Galaxy Zoo Class</strong> to see how one clean geometric detector (such as a razor-thin <em>b/a &lt; 0.26</em> spindle) spans multiple human categories.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-cmode="geom">Colour by Neuron's Geometry</button>
          <button class="seg-btn" data-cmode="gz2">Colour by Galaxy Zoo Class</button>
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

  function polarArcPath(r, a1, a2) {
    // SVG y is inverted relative to math y: (r cos a, -r sin a)
    // Going clockwise from a1 to a2 (a1 > a2) corresponds to sweep-flag = 1 in SVG!
    const x1 = r * Math.cos(a1),
      y1 = -r * Math.sin(a1);
    const x2 = r * Math.cos(a2),
      y2 = -r * Math.sin(a2);
    const large = Math.abs(a1 - a2) > Math.PI ? 1 : 0;
    return `M ${x1.toFixed(3)} ${y1.toFixed(3)} A ${r} ${r} 0 ${large} 1 ${x2.toFixed(3)} ${y2.toFixed(3)}`;
  }

  function renderMiniSvg(n) {
    let s = `<circle cx="0" cy="0" r="1.02" fill="var(--surface)" stroke="var(--line)" stroke-width="0.015"/>`;
    [0.23, 0.54, 0.77].forEach((r) => {
      s += `<circle cx="0" cy="0" r="${r}" fill="none" stroke="var(--line)" stroke-width="0.01" stroke-dasharray="0.03,0.03"/>`;
    });
    n.arcs.forEach((arc) => {
      const col = n.wedges[arc.wi].color;
      s += `<path d="${polarArcPath(1.055, arc.a1, arc.a2)}" fill="none" stroke="${col}" stroke-width="0.032" stroke-linecap="round"/>`;
    });
    n.points.forEach(([x, y, wi, zi, f]) => {
      const col = colorMode === 'geom' ? n.wedges[wi].color : gz2Stories[zi].color;
      s += `<circle cx="${x}" cy="${-y}" r="${(0.014 + 0.013 * f).toFixed(3)}" fill="${col}" fill-opacity="${(0.45 + 0.52 * f).toFixed(2)}"/>`;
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
    const g = galaxies[String(gIdx)];
    const wObj = n.wedges[wi];
    const zObj = gz2Stories[zi];
    if (!g) return;
    const [slot, oid, ba, rad, mag, edge, spiral, smooth, bar] = g;
    const dispSize = 88;
    const scale = dispSize / sp.tile;
    const bgW = sp.cols * dispSize;
    const bgH = sp.rows * dispSize;
    const bgX = -(slot % sp.cols) * dispSize;
    const bgY = -Math.floor(slot / sp.cols) * dispSize;
    const activeCol = colorMode === 'geom' ? wObj.color : zObj.color;

    hoverBox.innerHTML = `
      <div style="width:${dispSize}px;height:${dispSize}px;border-radius:8px;border:2px solid ${activeCol};flex-shrink:0;background-image:url('${sp.url}');background-size:${bgW}px ${bgH}px;background-position:${bgX}px ${bgY}px;"></div>
      <div style="font-size:12px;line-height:1.52;min-width:0;">
        <div style="font-weight:600;color:var(--ink);font-size:12.5px;">${wObj.name}</div>
        <div style="color:var(--muted);margin-bottom:4px;">
          GZ2 class: <strong style="color:${zObj.color};">${zObj.name}</strong> &middot; <span class="num">${(frac * 100).toFixed(1)}%</span> of max
        </div>
        <div style="font-family:var(--mono);font-size:11px;color:var(--ink-body);">
          b/a=${ba} &middot; R=${rad}" &middot; r=${mag}m &middot; ID ${oid}
        </div>
        <div style="font-size:11px;color:var(--muted);margin-top:2px;">
          Edge ${Math.round(edge * 100)}% &middot; Spiral ${Math.round(spiral * 100)}% &middot; Smooth ${Math.round(smooth * 100)}% &middot; Bar ${Math.round(bar * 100)}%
        </div>
      </div>
    `;
  }

  function renderActive() {
    const n = neurons[activeIdx];
    const activePalette = colorMode === 'geom' ? n.wedges : gz2Stories;

    sumEl.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px;">
        <strong style="font-size:15px;color:var(--ink);">Neuron #${n.neuron} (${n.sign > 0 ? '+' : '−'}) &mdash; ${n.title}</strong>
        <span style="font-size:11.5px;font-family:var(--mono);color:var(--muted);">Geom AUC ${n.geom_auc}</span>
      </div>
      <div style="font-size:12.5px;color:var(--muted);line-height:1.55;">${n.explain}</div>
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
      const dim = colorMode === 'geom' && isolatedIdx !== null && isolatedIdx !== arc.wi;
      const arcCol = colorMode === 'geom' ? w.color : 'var(--line-strong)';
      s += `<path d="${polarArcPath(1.055, arc.a1, arc.a2)}" fill="none" stroke="${arcCol}" stroke-width="0.022" stroke-linecap="round" stroke-opacity="${dim ? 0.2 : 0.95}"/>`;

      // Outer label around perimeter (wrapped cleanly onto 2 lines like Goodfire!)
      const lx = 1.12 * Math.cos(arc.amid);
      const ly = -1.12 * Math.sin(arc.amid);
      const anchor = Math.cos(arc.amid) > 0.2 ? 'start' : Math.cos(arc.amid) < -0.2 ? 'end' : 'middle';
      const words = w.name.split('(')[0].trim().split(/\s+/);
      const line1 = words.length > 2 ? words.slice(0, 2).join(' ') : words.join(' ');
      const line2 = words.length > 2 ? words.slice(2).join(' ') : '';
      s += `<text class="gf-wlbl" data-wi="${arc.wi}" x="${lx.toFixed(3)}" y="${(ly - (line2 ? 0.015 : -0.016)).toFixed(3)}" font-size="0.048" text-anchor="${anchor}" fill="${dim ? 'var(--subtle)' : 'var(--ink)'}" font-family="Inter, sans-serif" font-weight="600" style="cursor:pointer;">
        <tspan x="${lx.toFixed(3)}">${line1}</tspan>${line2 ? `<tspan x="${lx.toFixed(3)}" dy="0.058">${line2}</tspan>` : ''}
      </text>`;
    });

    // All points (every single point has a real spritesheet cutout!)
    n.points.forEach((pt, pi) => {
      const [x, y, wi, zi, f] = pt;
      const catIdx = colorMode === 'geom' ? wi : zi;
      const col = activePalette[catIdx].color;
      const dim = isolatedIdx !== null && isolatedIdx !== catIdx;
      const rad = dim ? 0.009 : 0.013 + 0.014 * f;
      const op = dim ? 0.08 : 0.48 + 0.5 * f;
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

    // Default preview: highest-firing dot on the wheel
    if (n.points.length) {
      let bestPt = n.points[0];
      for (const pt of n.points) if (pt[4] > bestPt[4]) bestPt = pt;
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

    // 5-band firing spectrum stacked bars (switches dynamically between Neuron Geometry & GZ2!)
    const specRows = colorMode === 'geom' ? n.spec_geom : n.spec_gz2;
    specEl.innerHTML = specRows
      .map((b, bi) => {
        const ent = n.spec_geom[bi].entropy;
        const segs = b.pcts
          .map((pct, ci) =>
            pct > 0.5 ? `<div style="width:${pct}%;background:${activePalette[ci].color};" title="${activePalette[ci].name}: ${pct}%"></div>` : ''
          )
          .join('');
        return `
        <div class="spec-row">
          <span style="color:var(--ink-body);font-weight:500;">${b.band}</span>
          <div class="spec-bar">${segs}</div>
          <span style="color:var(--muted);text-align:right;font-family:var(--mono);font-size:11px;">${ent}b</span>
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
