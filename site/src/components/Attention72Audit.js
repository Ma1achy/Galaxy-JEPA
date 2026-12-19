/**
 * Attention72Audit.js —
 *  Tab 1: Per-Morphology Multi-Head Attention, Rollout & Causal Patch Importance Studio
 *         (7 real SDSS morphology archetypes x 6 individual heads across depths & models,
 *         rendered directly over the real astronomical cutout + live causal occlusion comparison!)
 *  Tab 2: Complete 12-Block x 6-Head = 72-Head Matrix & Darcet Register-Token Norm Profile.
 */

function renderHeatmapOverlaySvg(map16, opacity = 0.66, scheme = 'fire') {
  if (!map16 || !map16.length) return '';
  let rects = '';
  for (let r = 0; r < 16; r++) {
    for (let c = 0; c < 16; c++) {
      const v = Math.max(0, Math.min(1, map16[r]?.[c] ?? 0));
      if (v < 0.06) continue;
      let rgb = '245,158,11';
      if (scheme === 'fire') {
        // Deep violet -> amber -> white-gold
        const R = Math.round(90 + 165 * Math.pow(v, 0.55));
        const G = Math.round(25 + 205 * Math.pow(v, 1.35));
        const B = Math.round(140 * (1 - v) + 75 * Math.pow(v, 2.5));
        rgb = `${R},${G},${B}`;
      } else {
        // Emerald-cyan causal importance palette
        const R = Math.round(20 + 90 * Math.pow(v, 1.8));
        const G = Math.round(110 + 140 * Math.pow(v, 0.7));
        const B = Math.round(150 + 100 * v);
        rgb = `${R},${G},${B}`;
      }
      const alpha = (opacity * Math.pow(v, 0.78)).toFixed(2);
      rects += `<rect x="${c * 16}" y="${r * 16}" width="16" height="16" fill="rgba(${rgb},${alpha})"/>`;
    }
  }
  // Subtle 4x4 core and 8x8 ring reference guides
  rects += `<rect x="64" y="64" width="128" height="128" fill="none" stroke="rgba(255,255,255,0.28)" stroke-width="1" stroke-dasharray="3,3"/>`;
  rects += `<rect x="96" y="96" width="64" height="64" fill="none" stroke="rgba(56,189,248,0.45)" stroke-width="1.1"/>`;
  return `<svg viewBox="0 0 256 256" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;">${rects}</svg>`;
}

export function mountAttention72(container, deepData, p12eData) {
  if (!container || !deepData || !deepData.attention_72_heads) return;

  const hasPerMorph = Boolean(p12eData && p12eData.attention && p12eData.specimens);
  let activeTab = hasPerMorph ? 'morph' : 'matrix';
  let specIdx = 0;          // 0..6 morphology archetypes
  let layerChoice = 'le_10'; // le_0, le_3, le_6, le_8, le_10, le_11, mo_10, ma_10
  let overlayAlpha = 0.68;
  let matrixModel = 'lejepa';

  const aData = deepData.attention_72_heads;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">What Self-Attention Heads Look At Across Galaxy Morphologies (72-Head &amp; Causal Map Studio)</h3>
          <p class="fig-sub">
            Inspect what each of the <strong>6 individual attention heads</strong> attends to on real spirals, edge-on spindles, bars, smooth ellipticals, tidal mergers, and star-contaminated stamps — and compare raw attention against <strong>attention rollout</strong>, <strong>causal patch importance</strong>, and the <strong>Darcet register-sink audit</strong>.
          </p>
        </div>
        <div class="seg-group" id="a72Tabs">
          ${hasPerMorph ? `<button class="seg-btn active" data-at="morph">1. Per-Morphology Head Maps</button>` : ''}
          <button class="seg-btn ${hasPerMorph ? '' : 'active'}" data-at="matrix">2. All 72 Heads &amp; Darcet Registers</button>
        </div>
      </div>

      <!-- TAB 1: Per-Morphology Real-Image 6-Head + Rollout + Causal Patch Studio -->
      <div id="a72Pane_morph" class="stage-panel" style="display:${hasPerMorph ? 'block' : 'none'};">
        <!-- 7 Morphology Specimen Strip -->
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:8px;">
          <span style="font-size:12px;font-weight:600;color:var(--ink);">Choose Morphology Archetype:</span>
          <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
            <label style="font-size:11.5px;color:var(--muted);">Heatmap opacity:
              <input id="a72Alpha" type="range" min="0.2" max="0.92" step="0.04" value="0.68" style="width:90px;vertical-align:middle;margin-left:4px;" />
            </label>
          </div>
        </div>
        <div id="a72MorphStrip" style="display:grid;grid-template-columns:repeat(7, minmax(0,1fr));gap:8px;margin-bottom:14px;"></div>

        <!-- Model & Depth Selector -->
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:14px;">
          <span style="font-size:12px;font-weight:600;color:var(--ink);">Encoder &amp; Transformer Block Depth:</span>
          <div class="seg-group" id="a72LayerSeg">
            <button class="seg-btn" data-lc="le_0">LeJEPA b0</button>
            <button class="seg-btn" data-lc="le_3">b3</button>
            <button class="seg-btn" data-lc="le_6">b6</button>
            <button class="seg-btn" data-lc="le_8">b8</button>
            <button class="seg-btn active" data-lc="le_10">LeJEPA b10 (Readout)</button>
            <button class="seg-btn" data-lc="le_11">b11</button>
            <button class="seg-btn" data-lc="mo_10">MoCo-v3 b10</button>
            <button class="seg-btn" data-lc="ma_10">MAE b10</button>
          </div>
        </div>

        <!-- 6 Individual Attention Heads Overlaid Directly on the Real Galaxy Cutout -->
        <div id="a72HeadsGrid" style="display:grid;grid-template-columns:repeat(6, minmax(0,1fr));gap:10px;margin-bottom:16px;"></div>

        <!-- Bottom Comparison Row: Clean Photo vs Multi-Block Attention Rollout vs Measured Causal 2x2 Occlusion Map -->
        <div id="a72CompareRow" style="display:grid;grid-template-columns:160px 160px 160px minmax(0,1fr);gap:14px;align-items:center;padding-top:14px;border-top:1px solid var(--line);" class="ap-grid"></div>
      </div>

      <!-- TAB 2: Complete 12x6 = 72-Head Matrix & Darcet Register Norm Ratio -->
      <div id="a72Pane_matrix" class="stage-panel" style="display:${hasPerMorph ? 'none' : 'block'};">
        <div style="display:flex;justify-content:flex-end;margin-bottom:10px;">
          <div class="seg-group">
            <button class="seg-btn active" data-amod="lejepa">True LeJEPA</button>
            <button class="seg-btn" data-amod="moco">MoCo-v3</button>
          </div>
        </div>
        <div style="display:grid;grid-template-columns:1.1fr 0.9fr;gap:24px;align-items:center;" class="ap-grid">
          <div>
            <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">
              <strong style="font-size:12.5px;color:var(--ink);">12 Blocks &times; 6 Heads Central 8&times;8 Attention Mass</strong>
              <span id="a72Hover" style="font-size:11.5px;font-family:var(--mono);color:var(--muted);">Hover any head</span>
            </div>
            <svg id="a72HeatSvg" viewBox="0 0 380 340" style="width:100%;height:auto;display:block;"></svg>
          </div>
          <div>
            <strong style="font-size:12.5px;color:var(--ink);display:block;margin-bottom:8px;">Darcet Max / Median Token Norm Ratio</strong>
            <svg id="a72NormSvg" viewBox="0 0 380 265" style="width:100%;height:auto;display:block;"></svg>
            <div id="a72Summary" style="font-size:12.5px;color:var(--muted);margin-top:10px;line-height:1.55;"></div>
          </div>
        </div>
      </div>
    </div>
  `;

  const paneMorph = container.querySelector('#a72Pane_morph');
  const paneMatrix = container.querySelector('#a72Pane_matrix');

  container.querySelectorAll('[data-at]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-at]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      activeTab = btn.dataset.at;
      paneMorph.style.display = activeTab === 'morph' ? 'block' : 'none';
      paneMatrix.style.display = activeTab === 'matrix' ? 'block' : 'none';
    });
  });

  // Render Tab 1: Per-Morphology Multi-Head Overlays + Rollout + Causal Patch Importance
  function renderPerMorph() {
    if (!hasPerMorph) return;
    const specs = p12eData.specimens;
    const att = p12eData.attention;
    const sp = specs[specIdx];

    const strip = container.querySelector('#a72MorphStrip');
    strip.innerHTML = specs
      .map(
        (s, i) => `
        <button class="a72-sp-btn" data-si="${i}" style="text-align:left;padding:6px;border-radius:8px;border:${i === specIdx ? '2px solid var(--ink)' : '1px solid var(--line-strong)'};background:${i === specIdx ? 'var(--surface)' : 'transparent'};cursor:pointer;font-family:var(--sans);">
          <img src="data:image/webp;base64,${s.imgs.full}" alt="${s.name}" style="width:100%;aspect-ratio:1;object-fit:cover;border-radius:5px;display:block;margin-bottom:4px;" />
          <div style="font-size:11px;font-weight:600;color:var(--ink);line-height:1.25;">${s.name}</div>
        </button>`
      )
      .join('');
    strip.querySelectorAll('.a72-sp-btn').forEach((b) => {
      b.addEventListener('click', () => {
        specIdx = Number(b.dataset.si);
        renderPerMorph();
      });
    });

    let heads6 = [];
    let rollMap = att.rollout_lejepa[specIdx];
    let modelLabel = 'True LeJEPA · Block 10';
    if (layerChoice.startsWith('le_')) {
      const bNum = layerChoice.split('_')[1];
      heads6 = att.lejepa_blocks[bNum][specIdx];
      rollMap = att.rollout_lejepa[specIdx];
      modelLabel = `True LeJEPA · Block ${bNum}`;
    } else if (layerChoice === 'mo_10') {
      heads6 = att.moco_b10[specIdx];
      rollMap = att.rollout_moco[specIdx];
      modelLabel = 'MoCo-v3 · Block 10';
    } else {
      heads6 = att.mae_b10[specIdx];
      rollMap = att.rollout_mae[specIdx];
      modelLabel = 'MAE · Block 10';
    }

    const headsGrid = container.querySelector('#a72HeadsGrid');
    headsGrid.innerHTML = heads6
      .map((h, hi) => {
        const role =
          h.c4_pct >= 50
            ? 'Core Bulge Lock'
            : h.ring_pct >= 32
              ? 'Extended Arm/Disc'
              : h.sky_pct >= 35
                ? 'Wide Field / Sky'
                : 'Balanced Galaxy';
        return `
        <div style="background:var(--surface);border:1px solid var(--line);border-radius:9px;padding:8px;">
          <div style="margin-bottom:6px;line-height:1.25;">
            <div style="font-size:12px;font-weight:700;color:var(--ink);">Head ${hi}</div>
            <div style="font-size:10px;color:var(--accent);font-weight:600;margin-top:1px;">${role}</div>
          </div>
          <div style="position:relative;width:100%;aspect-ratio:1;border-radius:6px;overflow:hidden;border:1px solid var(--ink);background:#0c0f16;">
            <img src="data:image/webp;base64,${sp.imgs.full}" alt="Head ${hi}" style="width:100%;height:100%;object-fit:cover;display:block;" />
            ${renderHeatmapOverlaySvg(h.map, overlayAlpha, 'fire')}
          </div>
          <div style="font-size:10px;font-family:var(--mono);color:var(--muted);margin-top:6px;line-height:1.4;">
            <div>4&times;4 Core: <strong style="color:var(--ink);">${h.c4_pct}%</strong></div>
            <div>48 Ring : <strong style="color:var(--ink);">${h.ring_pct}%</strong></div>
            <div>192 Sky : <span>${h.sky_pct}%</span></div>
          </div>
        </div>`;
      })
      .join('');

    const causalMap = att.causal_patch_lejepa[specIdx];
    const avgSky = (heads6.reduce((s, h) => s + h.sky_pct, 0) / 6).toFixed(1);
    const maxRingHead = heads6.reduce((best, h, idx) => (h.ring_pct > best.val ? { idx, val: h.ring_pct } : best), { idx: 0, val: -1 });

    const cmpRow = container.querySelector('#a72CompareRow');
    cmpRow.innerHTML = `
      <div>
        <div style="font-size:11px;font-weight:700;color:var(--ink);margin-bottom:4px;">1. Raw SDSS Cutout</div>
        <div style="position:relative;width:148px;height:148px;border-radius:8px;overflow:hidden;border:1.5px solid var(--line-strong);">
          <img src="data:image/webp;base64,${sp.imgs.full}" alt="${sp.name}" style="width:100%;height:100%;object-fit:cover;display:block;" />
        </div>
      </div>
      <div>
        <div style="font-size:11px;font-weight:700;color:var(--ink);margin-bottom:4px;">2. Rollout (b0&rarr;b10)</div>
        <div style="position:relative;width:148px;height:148px;border-radius:8px;overflow:hidden;border:1.5px solid var(--ink);">
          <img src="data:image/webp;base64,${sp.imgs.full}" alt="Rollout" style="width:100%;height:100%;object-fit:cover;display:block;" />
          ${renderHeatmapOverlaySvg(rollMap, overlayAlpha, 'fire')}
        </div>
      </div>
      <div>
        <div style="font-size:11px;font-weight:700;color:var(--emerald);margin-bottom:4px;">3. Causal 2&times;2 Patch Map</div>
        <div style="position:relative;width:148px;height:148px;border-radius:8px;overflow:hidden;border:1.5px solid var(--emerald);">
          <img src="data:image/webp;base64,${sp.imgs.full}" alt="Causal Patch Map" style="width:100%;height:100%;object-fit:cover;display:block;" />
          ${renderHeatmapOverlaySvg(causalMap, overlayAlpha, 'causal')}
        </div>
      </div>
      <div style="background:var(--surface);border:1px solid var(--line);border-radius:9px;padding:12px 14px;font-size:12.5px;line-height:1.58;color:var(--ink-body);">
        <div style="font-weight:700;color:var(--ink);margin-bottom:4px;">${modelLabel} on ${sp.name}</div>
        <div>
          Across the 6 heads shown above, mean outer-sky attention is <strong class="num">${avgSky}%</strong> (even though sky covers 75% of the image), while <strong>Head ${maxRingHead.idx}</strong> allocates <strong class="num">${maxRingHead.val}%</strong> of its weight to the 48 outer-disc/arm ring tokens. Compare <em>Attention Rollout</em> (gold) with the <em>Measured Causal 2&times;2 Occlusion Map</em> (emerald): on elongated spindles and barred spirals, causal sensitivity elongates directly along the galaxy's stellar ridge, whereas in <strong>MAE b10</strong> attention scatters broadly across all 192 sky patches!
        </div>
      </div>
    `;
  }

  if (hasPerMorph) {
    container.querySelector('#a72Alpha').addEventListener('input', (e) => {
      overlayAlpha = Number(e.target.value);
      renderPerMorph();
    });
    container.querySelectorAll('[data-lc]').forEach((b) => {
      b.addEventListener('click', () => {
        container.querySelectorAll('[data-lc]').forEach((x) => x.classList.remove('active'));
        b.classList.add('active');
        layerChoice = b.dataset.lc;
        renderPerMorph();
      });
    });
    renderPerMorph();
  }

  // Render Tab 2: 72-Head Matrix + Darcet Norm Profile
  const heatSvg = container.querySelector('#a72HeatSvg');
  const hoverEl = container.querySelector('#a72Hover');
  const normSvg = container.querySelector('#a72NormSvg');
  const sumEl = container.querySelector('#a72Summary');

  function renderMatrix() {
    const m = aData[matrixModel];
    const cw = 48,
      ch = 24,
      ox = 52,
      oy = 26;
    let hs = '';
    [0, 1, 2, 3, 4, 5].forEach((hi) => {
      hs += `<text x="${ox + hi * cw + cw / 2}" y="16" font-size="11" text-anchor="middle" fill="var(--muted)" font-weight="600">H${hi}</text>`;
    });
    m.head_central_mass.forEach((row, bi) => {
      hs += `<text x="${ox - 10}" y="${oy + bi * ch + 16}" font-size="11" text-anchor="end" fill="var(--ink)" font-weight="500">b${bi}</text>`;
      row.forEach((v, hi) => {
        const pct = Math.round(v * 100);
        const norm = Math.min(1, Math.max(0, (v - 0.18) / 0.82));
        const fill = `rgba(30, 77, 123, ${(0.08 + 0.84 * norm).toFixed(2)})`;
        const col = norm > 0.52 ? '#fff' : 'var(--ink)';
        const ent = m.head_entropy[bi][hi];
        const x = ox + hi * cw,
          y = oy + bi * ch;
        hs += `<g class="a72-cell" data-b="${bi}" data-h="${hi}" data-pct="${pct}" data-ent="${ent}" style="cursor:pointer;">
          <rect x="${x + 2}" y="${y + 2}" width="${cw - 4}" height="${ch - 4}" rx="4" fill="${fill}"/>
          <text x="${x + cw / 2}" y="${y + 16}" font-size="10.5" text-anchor="middle" fill="${col}" font-family="JetBrains Mono, monospace">${pct}%</text>
        </g>`;
      });
    });
    heatSvg.innerHTML = hs;
    heatSvg.querySelectorAll('.a72-cell').forEach((g) => {
      g.addEventListener('mouseenter', () => {
        hoverEl.textContent = `Block ${g.dataset.b} · Head ${g.dataset.h}: ${g.dataset.pct}% galaxy mass · H=${g.dataset.ent}`;
      });
    });

    const leR = aData.lejepa.darcet_max_over_median_norm;
    const moR = aData.moco.darcet_max_over_median_norm;
    const maxY = Math.max(3.5, ...leR, ...moR) * 1.15;
    const W = 380,
      H = 265,
      padL = 42,
      padR = 16,
      padT = 18,
      padB = 34;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (b) => padL + (b / 11) * pW;
    const yOf = (v) => padT + (1 - v / maxY) * pH;
    let s = '';
    const step = maxY > 8 ? 3 : 1;
    for (let v = step; v <= Math.floor(maxY); v += step) {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 6}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v}&times;</text>`;
    }
    const mkP = (arr) => arr.map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
    s += `<path d="${mkP(leR)}" fill="none" stroke="var(--accent)" stroke-width="2.8"/>`;
    s += `<path d="${mkP(moR)}" fill="none" stroke="var(--emerald)" stroke-width="2.4" stroke-dasharray="5,3"/>`;
    leR.forEach((v, i) => (s += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="3.4" fill="var(--accent)"/>`));
    moR.forEach((v, i) => (s += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="3.2" fill="var(--emerald)"/>`));
    [0, 3, 6, 9, 11].forEach((b) => (s += `<text x="${xOf(b)}" y="${H - padB + 16}" font-size="10.5" text-anchor="middle" fill="var(--muted)">b${b}</text>`));
    s += `<text x="${padL + pW / 2}" y="${H - 4}" font-size="10.5" text-anchor="middle" fill="var(--muted)">Blue: True LeJEPA &middot; Emerald dashed: MoCo-v3</text>`;
    normSvg.innerHTML = s;

    sumEl.innerHTML = `Unlike DINOv2 (which develops 10–50&times; outlier register sinks on background patches), <strong>True LeJEPA stays flat at ${leR[10]}&times;</strong> with <strong>0.0% sky outliers</strong> at Block 10 (vs. ${moR[10]}&times; in MoCo-v3).`;
  }

  container.querySelectorAll('[data-amod]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-amod]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      matrixModel = btn.dataset.amod;
      renderMatrix();
    });
  });

  renderMatrix();
}
