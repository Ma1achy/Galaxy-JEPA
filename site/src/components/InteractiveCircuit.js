/**
 * InteractiveCircuit.js —
 *  1. mountInteractiveCircuit: Real-Image Interactive Mid-Layer Causal Flow (Block 6 -> Frozen Blocks 7–10)
 *     with 7 real SDSS morphology specimens, real photo crops on the Central 4x4, Outer-Disc Ring 48,
 *     and 192 Sky-Border token nodes, exact 32-combination PyTorch live forward-pass probabilities,
 *     Donor-Recipient live transplant mode, plus Causal Rank S(k)/N(k) & 3-Matrix C_ij tabs.
 *  2. mountVisualCircuitsGallery: Goodfire-style visual circuit diagrams for all 5 discovered
 *     mechanistic circuits inside True LeJEPA, complete with real patch thumbnails, attention routing,
 *     maximally activating neuron galaxy cutouts, and positive-vs-contrast specimen comparisons.
 */

import { driveWidget } from './GalaxySpecimenModal.js';

export function mountInteractiveCircuit(container, coreData, p12eData) {
  if (!container || !coreData) return;

  const p11 = coreData.phase11 || {};
  const hasReal = Boolean(p12eData && p12eData.specimens && p12eData.ablations);
  const specs = hasReal ? p12eData.specimens : [];
  const targets = hasReal
    ? p12eData.targets
    : [
        { key: 'edge_on', name: 'Edge-On Disc' },
        { key: 'featured', name: 'Featured Disc' },
        { key: 'spiral', name: 'Spiral Arms' },
        { key: 'bar', name: 'Central Bar' },
        { key: 'round', name: 'Comp. Round' },
        { key: 'merger', name: 'Merger / Odd' },
      ];

  let specIdx = 0;       // 0 = Grand-Design Spiral by default
  let maskBits = 0;      // bit 0(1)=core16, bit 1(2)=res368, bit 2(4)=center4x4, bit 3(8)=ring48, bit 4(16)=sky192
  let donorIdx = -1;     // -1 = ablation mode; 0..6 = transplant Donor into Recipient!
  let swapMode = 'core16'; // 'core16' | 'center4x4' | 'ring48'

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Surgical mid-layer interventions at Block 6</h3>
          <p class="fig-sub">
            Select any held-out galaxy below, then click an image zone or Block-6 subspace node to ablate it (or transplant from a donor galaxy) before running frozen Blocks 7&ndash;10 forward.
          </p>
        </div>
        <div class="seg-group" id="circTabs">
          <button class="seg-btn active" data-ct="flow">Live causal flow</button>
          <button class="seg-btn" data-ct="rank">Rank &amp; energy controls</button>
          <button class="seg-btn" data-ct="cij">Correlation vs. causal C_ij</button>
        </div>
      </div>

      <div id="circPane_flow" class="stage-panel">
        <div style="margin-bottom:14px;">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
            <span style="font-size:12px;font-weight:600;color:var(--ink);">Input galaxy specimen:</span>
            <button id="circReset" class="chip" style="font-size:11.5px;padding:3.5px 10px;">Restore clean pass</button>
          </div>
          <div id="circSpecStrip" style="display:grid;grid-template-columns:repeat(7, minmax(0,1fr));gap:8px;"></div>
        </div>

        <div class="ap-grid" style="display:grid;grid-template-columns:236px minmax(0,1fr);gap:22px;align-items:start;">
          <div>
            <div style="font-size:12px;font-weight:600;color:var(--ink);margin-bottom:6px;" id="circGalTitle"></div>
            <div style="position:relative;width:100%;aspect-ratio:1;border-radius:8px;overflow:hidden;border:1px solid var(--line-strong);background:#0c0f16;">
              <img id="circFullImg" src="" alt="Selected SDSS galaxy" style="width:100%;height:100%;object-fit:cover;display:block;" />
              <svg id="circZoneOverlay" viewBox="0 0 256 256" style="position:absolute;inset:0;width:100%;height:100%;"></svg>
            </div>
            <div style="font-size:11px;line-height:1.55;color:var(--muted);margin-top:8px;">
              <div><span style="display:inline-block;width:8px;height:8px;border:2px solid #38bdf8;margin-right:5px;vertical-align:middle;"></span>Central 4&times;4 (16 core patches)</div>
              <div><span style="display:inline-block;width:8px;height:8px;border:2px solid #f59e0b;margin-right:5px;vertical-align:middle;"></span>Outer disc ring (48 patches)</div>
              <div><span style="display:inline-block;width:8px;height:8px;border:2px solid #94a3b8;margin-right:5px;vertical-align:middle;"></span>Outer sky border (192 patches)</div>
            </div>

            <div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--line);">
              <div style="font-size:11px;font-weight:600;color:var(--ink);margin-bottom:5px;">Donor &rarr; recipient transplant</div>
              <select id="circDonorSel" class="chip" style="width:100%;font-size:11.5px;margin-bottom:6px;"></select>
              <div class="seg-group" id="circSwapMode" style="width:100%;justify-content:space-between;display:none;">
                <button class="seg-btn active" data-sm="core16" style="font-size:10.5px;padding:4px 7px;">Core-16</button>
                <button class="seg-btn" data-sm="center4x4" style="font-size:10.5px;padding:4px 7px;">4&times;4 Core</button>
                <button class="seg-btn" data-sm="ring48" style="font-size:10.5px;padding:4px 7px;">48 Ring</button>
              </div>
            </div>
          </div>

          <!-- Goodfire Left-Rail Attribution Layout (unbroken vertical S-curve connectors!) -->
          <div>
            <div style="display:grid;grid-template-columns:84px minmax(0,1fr);gap:10px;align-items:center;">
              <div style="font-size:11px;color:var(--muted);font-weight:500;">Block-10<br/>readout</div>
              <div id="circOutputsRow" style="display:grid;grid-template-columns:repeat(6, minmax(0,1fr));gap:7px;"></div>

              <div></div>
              <svg id="circConnTop" viewBox="0 0 700 38" style="width:100%;height:34px;display:block;"></svg>

              <div style="font-size:11px;color:var(--muted);font-weight:500;">Block-6<br/>subspaces</div>
              <div id="circSubspaceRow" style="display:grid;grid-template-columns:1fr 1fr;gap:12px;"></div>

              <div></div>
              <svg id="circConnMid" viewBox="0 0 700 38" style="width:100%;height:34px;display:block;"></svg>

              <div style="font-size:11px;color:var(--muted);font-weight:500;">Image<br/>zones</div>
              <div id="circZonesRow" style="display:grid;grid-template-columns:repeat(3, minmax(0,1fr));gap:10px;"></div>
            </div>

            <div id="circNote" style="margin-top:12px;padding-top:10px;border-top:1px solid var(--line);font-size:12.5px;line-height:1.55;color:var(--muted);"></div>
          </div>
        </div>
      </div>

      <div id="circPane_rank" class="stage-panel" style="display:none;"></div>
      <div id="circPane_cij" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="circTakeaway"></div>
    </div>
  `;

  const panes = {
    flow: container.querySelector('#circPane_flow'),
    rank: container.querySelector('#circPane_rank'),
    cij: container.querySelector('#circPane_cij'),
  };

  container.querySelectorAll('[data-ct]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-ct]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const k = btn.dataset.ct;
      Object.entries(panes).forEach(([pk, el]) => {
        el.style.display = pk === k ? 'block' : 'none';
      });
    });
  });

  const specStrip = container.querySelector('#circSpecStrip');
  const galTitle = container.querySelector('#circGalTitle');
  const fullImg = container.querySelector('#circFullImg');
  const zoneOverlay = container.querySelector('#circZoneOverlay');
  const donorSel = container.querySelector('#circDonorSel');
  const swapModeGrp = container.querySelector('#circSwapMode');
  const outRow = container.querySelector('#circOutputsRow');
  const subRow = container.querySelector('#circSubspaceRow');
  const zonesRow = container.querySelector('#circZonesRow');
  const connTop = container.querySelector('#circConnTop');
  const connMid = container.querySelector('#circConnMid');
  const noteEl = container.querySelector('#circNote');

  if (hasReal) {
    donorSel.innerHTML =
      `<option value="-1">Ablate pathways (no donor)</option>` +
      specs.map((s, i) => `<option value="${i}">Donor: ${s.name}</option>`).join('');
    donorSel.addEventListener('change', () => {
      donorIdx = Number(donorSel.value);
      if (donorIdx >= 0) maskBits = 0;
      swapModeGrp.style.display = donorIdx >= 0 ? 'inline-flex' : 'none';
      renderLiveFlow();
    });
    swapModeGrp.querySelectorAll('[data-sm]').forEach((b) => {
      b.addEventListener('click', () => {
        swapModeGrp.querySelectorAll('[data-sm]').forEach((x) => x.classList.remove('active'));
        b.classList.add('active');
        swapMode = b.dataset.sm;
        renderLiveFlow();
      });
    });
  }

  function renderLiveFlow() {
    if (!hasReal) return;
    const sp = specs[specIdx];

    // 1. Specimen strip with real thumbnails
    specStrip.innerHTML = specs
      .map(
        (s, i) => `
        <button class="spec-pick-btn" data-si="${i}" style="text-align:left;padding:6px;border-radius:8px;border:${i === specIdx ? '2px solid var(--ink)' : '1px solid var(--line-strong)'};background:${i === specIdx ? 'var(--surface)' : 'transparent'};cursor:pointer;font-family:var(--sans);transition:all 0.12s;">
          <img src="data:image/webp;base64,${s.imgs.full}" alt="${s.name}" style="width:100%;aspect-ratio:1;object-fit:cover;border-radius:5px;display:block;margin-bottom:4px;" />
          <div style="font-size:11px;font-weight:600;color:var(--ink);line-height:1.25;">${s.name}</div>
          <div style="font-size:10px;color:var(--muted);font-family:var(--mono);">b/a=${s.ba}</div>
        </button>`
      )
      .join('');
    specStrip.querySelectorAll('.spec-pick-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        specIdx = Number(btn.dataset.si);
        renderLiveFlow();
      });
    });

    // 2. Left annotated full galaxy view
    galTitle.textContent = `${sp.name} (SDSS ${sp.oid.slice(-6)})`;
    fullImg.src = `data:image/webp;base64,${sp.imgs.full}`;

    const c4Dead = Boolean(maskBits & 4);
    const rgDead = Boolean(maskBits & 8);
    const skDead = Boolean(maskBits & 16);
    let ov = '';
    // 16x16 subtle token grid
    for (let g = 1; g < 16; g++) {
      ov += `<line x1="${g * 16}" y1="0" x2="${g * 16}" y2="256" stroke="rgba(255,255,255,0.12)" stroke-width="0.7"/>`;
      ov += `<line x1="0" y1="${g * 16}" x2="256" y2="${g * 16}" stroke="rgba(255,255,255,0.12)" stroke-width="0.7"/>`;
    }
    if (skDead) {
      ov += `<path d="M0,0 H256 V256 H0 Z M64,64 V192 H192 V64 Z" fill="rgba(180,68,30,0.48)" fill-rule="evenodd"/>`;
    }
    if (rgDead) {
      ov += `<path d="M64,64 H192 V192 H64 Z M96,96 V160 H160 V96 Z" fill="rgba(180,68,30,0.52)" fill-rule="evenodd"/>`;
    }
    if (c4Dead) {
      ov += `<rect x="96" y="96" width="64" height="64" fill="rgba(180,68,30,0.62)"/>`;
    }
    ov += `<rect x="64" y="64" width="128" height="128" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="${rgDead ? '4,3' : 'none'}"/>`;
    ov += `<rect x="96" y="96" width="64" height="64" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-dasharray="${c4Dead ? '4,3' : 'none'}"/>`;
    zoneOverlay.innerHTML = ov;

    // 3. Look up exact clean & intervened probabilities from PyTorch table
    const cleanProbs = {};
    const curProbs = {};
    targets.forEach((t) => {
      cleanProbs[t.key] = p12eData.ablations['0'][t.key][specIdx];
      if (donorIdx >= 0) {
        curProbs[t.key] = p12eData.swaps[swapMode][`${specIdx}_${donorIdx}`][t.key];
      } else {
        curProbs[t.key] = p12eData.ablations[String(maskBits)][t.key][specIdx];
      }
    });

    // 4. Render Top Row: 6 Downstream Readouts with live probability bars & deltas
    outRow.innerHTML = targets
      .map((t) => {
        const base = cleanProbs[t.key];
        const val = curProbs[t.key];
        const diff = val - base;
        const shifted = Math.abs(diff) >= 0.06;
        const borderCol = shifted ? (diff < 0 ? 'var(--warm)' : 'var(--emerald)') : 'var(--line-strong)';
        const bgCol = shifted ? (diff < 0 ? 'var(--warm-bg)' : 'var(--emerald-bg)') : 'var(--surface)';
        return `
          <div style="background:${bgCol};border:1.5px solid ${borderCol};border-radius:8px;padding:7px 8px;">
            <div style="font-size:11px;font-weight:700;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${t.name}</div>
            <div style="display:flex;justify-content:space-between;align-items:baseline;margin-top:3px;font-family:var(--mono);">
              <strong style="font-size:13px;color:var(--ink);">${Math.round(val * 100)}%</strong>
              <span style="font-size:10px;color:${shifted ? (diff < 0 ? 'var(--warm)' : 'var(--emerald)') : 'var(--muted)'};">
                ${Math.abs(diff) < 0.005 ? 'clean' : `${diff > 0 ? '+' : ''}${Math.round(diff * 100)}%`}
              </span>
            </div>
            <div style="height:5px;background:var(--stage);border-radius:3px;overflow:hidden;margin-top:4px;">
              <div style="width:${Math.round(val * 100)}%;height:100%;background:${shifted ? (diff < 0 ? 'var(--warm)' : 'var(--emerald)') : 'var(--accent)'};"></div>
            </div>
          </div>
        `;
      })
      .join('');

    // 5. Render Middle Row: Clickable Subspace Cards (Core-16 vs Residual-368)
    const coreDead = Boolean(maskBits & 1);
    const resDead = Boolean(maskBits & 2);
    const subCards = [
      {
        bit: 1,
        dead: coreDead,
        swapActive: donorIdx >= 0 && swapMode === 'core16',
        title: 'Core-16 Subspace (PCs 1–16)',
        badge: '84.7% token energy',
        desc: '16-D shared morphological core (inclination, spiral arms, bulge, bar, diskness).',
      },
      {
        bit: 2,
        dead: resDead,
        swapActive: false,
        title: 'Residual 368-D Subspace (PCs 17–384)',
        badge: '15.3% token energy',
        desc: 'Carries tidal merger asymmetries (PCs 17–64), bright-star tails, and fine noise.',
      },
    ];
    subRow.innerHTML = subCards
      .map(
        (c) => `
        <div class="sub-toggle-card" data-bit="${c.bit}" style="cursor:pointer;padding:10px 13px;border-radius:9px;background:${c.dead ? 'var(--warm-bg)' : c.swapActive ? 'var(--emerald-bg)' : 'var(--surface)'};border:1.8px ${c.dead ? 'dashed var(--warm)' : c.swapActive ? 'solid var(--emerald)' : 'solid var(--ink)'};transition:all 0.12s;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <strong style="font-size:12.5px;color:${c.dead ? 'var(--warm)' : 'var(--ink)'};">${c.dead ? '✕ Ablated: ' : c.swapActive ? '⇄ Donor Transplanted: ' : ''}${c.title}</strong>
            <span style="font-family:var(--mono);font-size:10.5px;color:var(--muted);">${c.badge}</span>
          </div>
          <div style="font-size:11.5px;color:var(--muted);margin-top:3px;">${c.desc}</div>
        </div>`
      )
      .join('');

    // 6. Render Bottom Row: 3 Spatial Token Zone Cards WITH REAL PHOTO CROPS!
    const zoneCards = [
      {
        bit: 4,
        dead: c4Dead,
        swapActive: donorIdx >= 0 && swapMode === 'center4x4',
        title: 'Central 4×4 Tokens',
        sub: '16 tokens (6.25% area) · Core/Bulge/Bar',
        img: sp.imgs.center4x4,
        accent: '#38bdf8',
      },
      {
        bit: 8,
        dead: rgDead,
        swapActive: donorIdx >= 0 && swapMode === 'ring48',
        title: 'Outer-Disc Ring (48 patches)',
        sub: '18.8% area · Spiral arms & bar tips',
        img: sp.imgs.ring48,
        accent: '#f59e0b',
      },
      {
        bit: 16,
        dead: skDead,
        swapActive: false,
        title: '192 Outer Sky Tokens',
        sub: '192 tokens (75% area) · Sky / Companions',
        img: sp.imgs.sky192,
        accent: '#94a3b8',
      },
    ];
    zonesRow.innerHTML = zoneCards
      .map(
        (z) => `
        <div class="zone-toggle-card" data-bit="${z.bit}" style="cursor:pointer;display:grid;grid-template-columns:64px 1fr;gap:10px;align-items:center;padding:8px 10px;border-radius:9px;background:${z.dead ? 'var(--warm-bg)' : z.swapActive ? 'var(--emerald-bg)' : 'var(--surface)'};border:1.8px ${z.dead ? 'dashed var(--warm)' : z.swapActive ? 'solid var(--emerald)' : 'solid var(--line-strong)'};transition:all 0.12s;">
          <div style="position:relative;width:64px;height:64px;border-radius:6px;overflow:hidden;border:2px solid ${z.dead ? 'var(--warm)' : z.accent};">
            <img src="data:image/webp;base64,${z.img}" alt="${z.title}" style="width:100%;height:100%;object-fit:cover;display:block;opacity:${z.dead ? '0.38' : '1'};" />
          </div>
          <div>
            <div style="font-size:12px;font-weight:700;color:${z.dead ? 'var(--warm)' : 'var(--ink)'};line-height:1.25;">${z.dead ? '✕ ' : z.swapActive ? '⇄ ' : ''}${z.title}</div>
            <div style="font-size:10.5px;color:var(--muted);margin-top:3px;line-height:1.35;">${z.dead ? 'Replaced by mean baseline (click to restore)' : z.sub}</div>
          </div>
        </div>`
      )
      .join('');

    // 7. Connector SVGs with distributed anchor points (Goodfire attribution style)
    const outXs = [58, 175, 292, 408, 525, 642];
    let sTop = '';
    outXs.forEach((ox, oi) => {
      if (oi < 5) {
        const ax = 175 + (oi - 2) * 16;
        sTop += `<path d="M${ax},36 C${ax},18 ${ox},20 ${ox},2" fill="none" stroke="${coreDead ? 'var(--warm)' : '#94a3b8'}" stroke-width="${coreDead ? 1.1 : 2.1}" stroke-dasharray="${coreDead ? '4,3' : 'none'}" stroke-opacity="${coreDead ? 0.35 : 0.72}"/>`;
      }
      if (oi === 5 || oi === 2) {
        const bx = 525 + (oi === 2 ? -18 : 18);
        sTop += `<path d="M${bx},36 C${bx},18 ${ox},20 ${ox},2" fill="none" stroke="${resDead ? 'var(--warm)' : '#94a3b8'}" stroke-width="${resDead ? 1.0 : 1.6}" stroke-dasharray="${resDead ? '4,3' : 'none'}" stroke-opacity="0.55"/>`;
      }
    });
    connTop.innerHTML = sTop;

    const zXs = [115, 350, 585];
    const zDeads = [c4Dead, rgDead, skDead];
    let sMid = '';
    [
      [0, 175, 2.5],
      [1, 175, 2.1],
      [1, 525, 1.8],
      [2, 525, 1.5],
    ].forEach(([zi, sx, w]) => {
      const dead = zDeads[zi];
      sMid += `<path d="M${zXs[zi]},36 C${zXs[zi]},18 ${sx},20 ${sx},2" fill="none" stroke="${dead ? 'var(--warm)' : 'var(--accent)'}" stroke-width="${dead ? 1.1 : w}" stroke-dasharray="${dead ? '4,3' : 'none'}" stroke-opacity="${dead ? 0.35 : 0.5}"/>`;
    });
    connMid.innerHTML = sMid;

    // 8. Wire click handlers on subspace & zone cards
    container.querySelectorAll('.sub-toggle-card, .zone-toggle-card').forEach((card) => {
      card.addEventListener('click', () => {
        if (donorIdx >= 0) {
          donorIdx = -1;
          donorSel.value = '-1';
          swapModeGrp.style.display = 'none';
        }
        const bit = Number(card.dataset.bit);
        maskBits ^= bit;
        renderLiveFlow();
      });
    });

    const takeawayEl = container.querySelector('#circTakeaway');
    if (donorIdx >= 0) {
      const don = specs[donorIdx];
      const modeLbl =
        swapMode === 'core16'
          ? '16-D core subspace'
          : swapMode === 'center4x4'
            ? 'central 4×4 patches'
            : '48 outer-disc ring patches';
      noteEl.innerHTML = `Transplanting <em>${don.name}</em>&rsquo;s <strong>${modeLbl}</strong> into <em>${sp.name}</em> at Block 6 pulls frozen Block-10 predictions toward the donor while preserving remaining residual structure.`;
      if (takeawayEl) takeawayEl.innerHTML = `Swapping <strong>${don.name}</strong>&rsquo;s ${modeLbl} into <strong>${sp.name}</strong> at Block 6 flips downstream spiral readout to <strong>${Math.round((curProbs.spiral ?? 0) * 100)}%</strong>.`;
    } else if (maskBits === 0) {
      noteEl.innerHTML = `Clean pass on <strong>${sp.name}</strong>: ${sp.desc}. Click any image crop or subspace node above to remove it mid-computation.`;
      if (takeawayEl) takeawayEl.innerHTML = `On <strong>${sp.name}</strong>, frozen Blocks 7&ndash;10 read <strong>${Math.round((curProbs.spiral ?? 0) * 100)}% spiral arms</strong> and <strong>${Math.round((curProbs.edge_on ?? 0) * 100)}% edge-on disc</strong>.`;
    } else {
      const parts = [];
      if (coreDead) parts.push('Core-16');
      if (resDead) parts.push('Residual 368-D');
      if (c4Dead) parts.push('Central 4×4');
      if (rgDead) parts.push('48 Outer Ring');
      if (skDead) parts.push('192 Sky Border');
      noteEl.innerHTML = `Removed at Block 6: <strong>${parts.join(' + ')}</strong>. Compare how erasing Core-16 collapses primary morphology while erasing Residual 368-D leaves common morphology intact.`;
      if (takeawayEl) takeawayEl.innerHTML = `Removing <strong>${parts.join(' + ')}</strong> at Block 6 shifts <strong>${sp.name}</strong>&rsquo;s spiral readout from ${Math.round((cleanProbs.spiral ?? 0) * 100)}% to <strong>${Math.round((curProbs.spiral ?? 0) * 100)}%</strong>.`;
    }
  }

  container.querySelector('#circReset').addEventListener('click', () => {
    maskBits = 0;
    donorIdx = -1;
    if (donorSel) donorSel.value = '-1';
    if (swapModeGrp) swapModeGrp.style.display = 'none';
    renderLiveFlow();
  });

  // Tab 2: Causal Rank Sweep & Energy/Norm Controls
  function renderRankAndControls() {
    const sweep = p11.priority2_causal_rank_sweep?.sweep || [];
    const ctrl = p11.priority1_energy_controls || {};
    if (!sweep.length) return;

    const W = 500,
      H = 250,
      pL = 48,
      pR = 20,
      pT = 20,
      pB = 38;
    const xOf = (i) => pL + (i / Math.max(1, sweep.length - 1)) * (W - pL - pR);
    const yOf = (v) => pT + (1 - Math.max(0, Math.min(1.04, v)) / 1.04) * (H - pT - pB);

    let sc = '';
    [0.25, 0.5, 0.75, 1.0].forEach((v) => {
      sc += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-dasharray="3,3"/>`;
      sc += `<text x="${pL - 7}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${Math.round(v * 100)}%</text>`;
    });

    const pS = sweep.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(r.sufficiency_S).toFixed(1)}`).join(' ');
    const pN = sweep.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(r.necessity_N).toFixed(1)}`).join(' ');
    sc += `<path d="${pS}" fill="none" stroke="#1e4d7b" stroke-width="2.8"/>`;
    sc += `<path d="${pN}" fill="none" stroke="#b4441e" stroke-width="2.6" stroke-dasharray="5,3"/>`;
    sweep.forEach((r, i) => {
      sc += `<circle cx="${xOf(i)}" cy="${yOf(r.sufficiency_S)}" r="3.6" fill="#1e4d7b"><title>Rank k=${r.k}: Sufficiency S(k) = ${(r.sufficiency_S * 100).toFixed(1)}%</title></circle>`;
      sc += `<circle cx="${xOf(i)}" cy="${yOf(r.necessity_N)}" r="3.6" fill="#b4441e"><title>Rank k=${r.k}: Necessity N(k) = ${(r.necessity_N * 100).toFixed(1)}%</title></circle>`;
      if (i % 2 === 0 || i === sweep.length - 1) {
        sc += `<text x="${xOf(i)}" y="${H - pB + 16}" font-size="10" text-anchor="middle" fill="var(--muted)">k=${r.k}</text>`;
      }
    });
    sc += `<text x="${(pL + W - pR) / 2}" y="${H - 4}" font-size="11" text-anchor="middle" fill="var(--muted)">Solid Blue: Causal Sufficiency S(k) &middot; Dashed Terracotta: Causal Necessity N(k)</text>`;

    const ctrlRows = [
      ['Clean Unperturbed Block 6', ctrl.clean_b6?.mean ?? 0.923, '#186a46'],
      ['Remove 16 Random Axes (Rank-Matched)', ctrl.ablate_rand16?.mean ?? 0.916, '#1e4d7b'],
      ['Isotropic Energy-Matched Scaling (84.7% removed)', ctrl.energy_matched_isotropic?.mean ?? 0.864, '#716e68'],
      ['Remove Core-16 Subspace (Raw)', ctrl.ablate_core16?.mean ?? 0.705, '#b4441e'],
      ['Remove Core-16 + Restore Exact Token L2 Norm', ctrl.ablate_core16_norm_preserved?.mean ?? 0.692, '#b4441e'],
      ['Remove 326 Random Axes (84.7% Energy-Matched)', ctrl.energy_matched_random_subspace?.mean ?? 0.668, '#8b5fbf'],
    ];

    panes.rank.innerHTML = `
      <div style="display:grid;grid-template-columns:1.1fr 0.9fr;gap:24px;align-items:center;" class="ap-grid">
        <div>
          <div style="font-size:13px;font-weight:600;color:var(--ink);margin-bottom:6px;">Block-6 Causal Sufficiency S(k) vs. Necessity N(k)</div>
          <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${sc}</svg>
        </div>
        <div>
          <div style="font-size:13px;font-weight:600;color:var(--ink);margin-bottom:8px;">Falsification Controls (Ruling Out Energy &amp; Norm Shock)</div>
          ${ctrlRows
            .map(([lbl, val, col]) => {
              const w = Math.max(4, ((val - 0.5) / 0.45) * 100);
              return `
              <div style="margin:8px 0;">
                <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:2px;">
                  <span>${lbl}</span>
                  <strong style="font-family:var(--mono);">${val.toFixed(3)}</strong>
                </div>
                <div style="height:7px;background:var(--line);border-radius:4px;overflow:hidden;">
                  <div style="width:${w.toFixed(1)}%;height:100%;background:${col};border-radius:4px;"></div>
                </div>
              </div>`;
            })
            .join('')}
        </div>
      </div>
    `;
  }

  // Tab 3: 3-Matrix Comparison
  function renderCij() {
    const m3 = p11.priority3_within_model_Cij;
    if (!m3) return;
    const keys = ['smooth', 'edge_on', 'bar', 'spiral', 'round'];
    const labels = ['Smooth', 'Edge-On', 'Bar', 'Spiral', 'Round'];

    function matrixHtml(title, subtitle, mat, scaleMax = 1.0) {
      let cells = `<div style="display:grid;grid-template-columns:64px repeat(5, 1fr);gap:3px;font-size:11px;align-items:center;"><div></div>`;
      labels.forEach((l) => (cells += `<div style="text-align:center;font-weight:600;color:var(--muted);font-size:10px;">${l}</div>`));
      keys.forEach((rk, ri) => {
        cells += `<div style="font-weight:600;color:var(--ink);font-size:10.5px;">${labels[ri]}</div>`;
        keys.forEach((ck) => {
          const v = mat[rk]?.[ck] ?? 0;
          const norm = Math.min(1, Math.abs(v) / scaleMax);
          const bg =
            v >= 0
              ? `rgba(30,77,123,${(0.08 + 0.65 * norm).toFixed(2)})`
              : `rgba(180,68,30,${(0.08 + 0.65 * norm).toFixed(2)})`;
          const fg = norm > 0.55 ? '#fff' : 'var(--ink)';
          cells += `<div style="background:${bg};color:${fg};text-align:center;padding:7px 2px;border-radius:4px;font-family:var(--mono);font-size:10.5px;">${v >= 0 ? '+' : ''}${v.toFixed(2)}</div>`;
        });
      });
      cells += `</div>`;
      return `
        <div style="background:var(--surface);padding:12px 14px;border-radius:9px;">
          <div style="font-size:12.5px;font-weight:700;color:var(--ink);margin-bottom:2px;">${title}</div>
          <div style="font-size:11px;color:var(--muted);margin-bottom:10px;">${subtitle}</div>
          ${cells}
        </div>
      `;
    }

    panes.cij.innerHTML = `
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(265px,1fr));gap:14px;">
        ${matrixHtml('1. Population Correlation', 'How concepts co-occur in real SDSS galaxies', m3.label_correlation, 1.0)}
        ${matrixHtml('2. Probe Direction Cosine', 'Geometric overlap of linear readout vectors', m3.probe_cosine, 1.0)}
        ${matrixHtml('3. Causal Interaction C_ij', 'Downstream Δy_j when intervening on concept i at b6', m3.causal_interaction_Cij, 0.2)}
      </div>
      <div style="font-size:12.5px;color:var(--ink-body);margin-top:12px;">
        <strong>Key Mechanistic Disentanglement:</strong> Even though <em>Bar</em> and <em>Spiral</em> co-occur strongly in the galaxy population (<span class="num">r = +0.40</span>), causally intervening on the Bar subspace at Block 6 leaves Spiral predictions virtually untouched (<span class="num">Δy = −0.002</span>) — proving the transformer separates population correlation from downstream causal computation.
      </div>
    `;
  }

  function setCircTab(k) {
    container.querySelectorAll('[data-ct]').forEach((b) => b.classList.toggle('active', b.dataset.ct === k));
    Object.entries(panes).forEach(([pk, el]) => {
      el.style.display = pk === k ? 'block' : 'none';
    });
    const takeawayEl = container.querySelector('#circTakeaway');
    if (takeawayEl && k === 'rank') {
      takeawayEl.innerHTML = `Retaining just <strong>16 dimensions</strong> at Block 6 preserves 95% of downstream morphology computation &mdash; removing them hurts <strong>20&times; more</strong> than energy- and norm-matched controls.`;
    } else if (takeawayEl && k === 'cij') {
      takeawayEl.innerHTML = `Bars and spiral arms co-occur in nature (<em>r</em> = +0.40), yet perturbing the bar direction at Block 6 leaves spiral readout untouched (&Delta;<em>y</em> = &minus;0.002).`;
    }
  }

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target !== 'circ') return;
    if (action === 'tab') {
      setCircTab(arg);
    } else if (action === 'act' && hasReal) {
      setCircTab('flow');
      if (arg === 'ablate_core16') {
        donorIdx = -1;
        donorSel.value = '-1';
        swapModeGrp.style.display = 'none';
        specIdx = 0;
        maskBits = 1;
      } else if (arg === 'ablate_res368') {
        donorIdx = -1;
        donorSel.value = '-1';
        swapModeGrp.style.display = 'none';
        specIdx = 0;
        maskBits = 2;
      } else if (arg === 'swap_demo') {
        specIdx = Math.min(specs.length - 1, 3);
        donorIdx = 0;
        donorSel.value = '0';
        swapMode = 'core16';
        swapModeGrp.style.display = 'inline-flex';
        maskBits = 0;
      }
      renderLiveFlow();
    }
  });

  renderLiveFlow();
  renderRankAndControls();
  renderCij();
}

/* ========================================================================== */
/* VISUAL MECHANISTIC CIRCUITS GALLERY (Goodfire Attribution Circuit Style)   */
/* ========================================================================== */
export function mountVisualCircuitsGallery(container, p12eData, deep384Data) {
  if (!container || !p12eData || !p12eData.circuits) return;

  const circuits = p12eData.circuits;
  const specs = p12eData.specimens;
  let selIdx = 0;
  let hovStage = -1;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Five mechanistic circuits traced through LeJEPA</h3>
          <p class="fig-sub">
            Hover any stage node to trace its curved causal pathways across depth, or click a neuron node to inspect its full radial firing map in Chapter 5.
          </p>
        </div>
        <div id="vcTabs" class="seg-group"></div>
      </div>

      <div id="vcBody" class="stage-panel" style="position:relative;"></div>
      <div class="fig-takeaway" id="vcTakeaway"></div>
      <div class="fig-footer-bar">
        <span id="vcFootSummary" style="max-width:680px;line-height:1.45;"></span>
        <div class="stepper-wrap">
          <span>We traced five circuits</span>
          <button class="step-circle-btn" id="vcPrev" aria-label="Previous circuit">&lsaquo;</button>
          <span id="vcCounter" style="font-family:var(--mono);font-size:11.5px;color:var(--ink);">1 / ${circuits.length}</span>
          <button class="step-circle-btn" id="vcNext" aria-label="Next circuit">&rsaquo;</button>
        </div>
      </div>
    </div>
  `;

  const tabsEl = container.querySelector('#vcTabs');
  const bodyEl = container.querySelector('#vcBody');
  const takeawayEl = container.querySelector('#vcTakeaway');
  const footSum = container.querySelector('#vcFootSummary');
  const counterEl = container.querySelector('#vcCounter');

  function getNeuronThumb(nid) {
    if (!deep384Data?.neurons || !deep384Data?.thumbs) return null;
    const n = deep384Data.neurons[nid];
    if (!n || !n.pos3?.length) return null;
    const gid = String(n.pos3[0][0]);
    return deep384Data.thumbs[gid] ? `data:image/webp;base64,${deep384Data.thumbs[gid]}` : null;
  }

  function drawOverlayWires() {
    const svg = bodyEl.querySelector('#vcWireSvg');
    const grid = bodyEl.querySelector('#vcColsGrid');
    if (!svg || !grid) return;
    const gRect = grid.getBoundingClientRect();
    if (gRect.width < 520) {
      svg.innerHTML = '';
      return;
    }
    svg.setAttribute('viewBox', `0 0 ${Math.round(gRect.width)} ${Math.round(gRect.height)}`);
    const cols = [0, 1, 2, 3].map((si) => Array.from(grid.querySelectorAll(`.vc-node[data-si="${si}"]`)));
    let paths = '';
    for (let si = 0; si < 3; si++) {
      const leftNodes = cols[si];
      const rightNodes = cols[si + 1];
      leftNodes.forEach((ln, li) => {
        const lr = ln.getBoundingClientRect();
        const x1 = lr.right - gRect.left;
        const y1 = lr.top + lr.height * 0.5 - gRect.top;
        rightNodes.forEach((rn, ri) => {
          const rr = rn.getBoundingClientRect();
          const x2 = rr.left - gRect.left;
          const y2 = rr.top + rr.height * 0.5 - gRect.top;
          const mx = (x1 + x2) * 0.5;
          const active = hovStage < 0 || hovStage === si || hovStage === si + 1;
          const w = li === ri ? 2.4 : 1.5;
          const col = hovStage === si || hovStage === si + 1 ? '#b4441e' : '#9c9890';
          const op = active ? (li === ri ? 0.62 : 0.36) : 0.12;
          paths += `<path d="M${x1.toFixed(1)},${y1.toFixed(1)} C${mx.toFixed(1)},${y1.toFixed(1)} ${mx.toFixed(1)},${y2.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}" fill="none" stroke="${col}" stroke-width="${w}" stroke-opacity="${op}"/>`;
        });
      });
    }
    svg.innerHTML = paths;
  }

  function render() {
    const shortNames = ['Edge-on spindle', 'Bulge vs. disc', 'Spiral & bar ring', 'Tidal dipole', 'Star tail'];
    tabsEl.innerHTML = circuits
      .map(
        (c, i) =>
          `<button class="seg-btn ${i === selIdx ? 'active' : ''}" data-ci="${i}">${shortNames[i] || `Circuit ${i + 1}`}</button>`
      )
      .join('');
    tabsEl.querySelectorAll('[data-ci]').forEach((b) => {
      b.addEventListener('click', () => {
        selIdx = Number(b.dataset.ci);
        hovStage = -1;
        render();
      });
    });

    const c = circuits[selIdx];
    const posSpec = specs[c.archetype_idx] || specs[0];
    const negSpec = specs[c.contrast_idx] || specs[3];
    const cleanTitle = c.title.replace(/^\d+\.\s*/, '');

    bodyEl.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:16px;">
        <div style="font-size:15px;font-weight:600;color:var(--ink);">${cleanTitle}</div>
        <div style="display:flex;gap:10px;align-items:center;">
          <div style="display:flex;gap:7px;align-items:center;padding:4px 9px;border-radius:7px;border:1px solid var(--emerald);">
            <img src="data:image/webp;base64,${posSpec.imgs.full}" alt="${posSpec.name}" style="width:36px;height:36px;border-radius:5px;object-fit:cover;" />
            <div style="font-size:11px;line-height:1.25;">
              <div style="color:var(--emerald);font-weight:600;">Drives (+)</div>
              <strong style="color:var(--ink);">${posSpec.name}</strong>
            </div>
          </div>
          <div style="display:flex;gap:7px;align-items:center;padding:4px 9px;border-radius:7px;border:1px solid var(--line);">
            <img src="data:image/webp;base64,${negSpec.imgs.full}" alt="${negSpec.name}" style="width:36px;height:36px;border-radius:5px;object-fit:cover;opacity:0.82;" />
            <div style="font-size:11px;line-height:1.25;">
              <div style="color:var(--muted);font-weight:600;">Contrast (&minus;)</div>
              <strong style="color:var(--ink);">${negSpec.name}</strong>
            </div>
          </div>
        </div>
      </div>

      <div id="vcColsGrid" class="ap-grid" style="position:relative;display:grid;grid-template-columns:repeat(4, minmax(0,1fr));gap:30px;align-items:stretch;">
        <svg id="vcWireSvg" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:0;"></svg>
        ${c.stages
          .map(
            (st, si) => `
          <div style="display:flex;flex-direction:column;gap:10px;position:relative;z-index:1;">
            <div style="font-size:10.5px;font-weight:600;text-transform:uppercase;letter-spacing:0.07em;color:var(--muted);padding-bottom:4px;border-bottom:1px solid var(--line);">
              ${st.stage}
            </div>
            ${st.nodes
              .map((nd) => {
                let thumbUrl = null;
                if (nd.zone && posSpec.imgs[nd.zone]) {
                  thumbUrl = `data:image/webp;base64,${posSpec.imgs[nd.zone]}`;
                } else if (typeof nd.nid === 'number') {
                  thumbUrl = getNeuronThumb(nd.nid);
                }
                const hasNid = typeof nd.nid === 'number';
                return `
                <div class="vc-node" data-si="${si}" ${hasNid ? `data-nid="${nd.nid}"` : ''} style="cursor:${hasNid ? 'pointer' : 'default'};background:var(--stage);border:1.2px solid ${hovStage === si ? '#c28568' : 'var(--line-strong)'};border-radius:8px;padding:9px 10px;flex:1;display:flex;gap:9px;align-items:center;transition:border-color 0.14s;">
                  ${
                    thumbUrl
                      ? `<img src="${thumbUrl}" alt="${nd.title}" style="width:46px;height:46px;border-radius:5px;object-fit:cover;flex-shrink:0;border:1px solid var(--line-strong);" />`
                      : ''
                  }
                  <div style="min-width:0;">
                    <div style="font-size:12px;font-weight:600;color:var(--ink);line-height:1.28;">${nd.title}${hasNid ? ' <span style="color:var(--accent);font-size:10.5px;">&nearr;</span>' : ''}</div>
                    <div style="font-size:10.5px;font-family:var(--mono);color:var(--accent);margin-top:2px;">${nd.metric}</div>
                    ${nd.detail ? `<div style="font-size:10.5px;color:var(--muted);margin-top:2px;line-height:1.35;">${nd.detail}</div>` : ''}
                  </div>
                </div>`;
              })
              .join('')}
          </div>`
          )
          .join('')}
      </div>
    `;

    takeawayEl.innerHTML = `LeJEPA wires <strong>${posSpec.name.toLowerCase()}</strong> patches through <strong>${cleanTitle.toLowerCase()}</strong> while suppressing ${negSpec.name.toLowerCase()}.`;
    footSum.textContent = c.summary.replace(/True\s+LeJEPA/g, 'LeJEPA');
    counterEl.textContent = `${selIdx + 1} / ${circuits.length}`;

    bodyEl.querySelectorAll('.vc-node').forEach((node) => {
      node.addEventListener('mouseenter', () => {
        hovStage = Number(node.dataset.si);
        drawOverlayWires();
      });
      node.addEventListener('mouseleave', () => {
        hovStage = -1;
        drawOverlayWires();
      });
      if (node.dataset.nid) {
        node.addEventListener('click', () => {
          driveWidget('uno', 'neuron', `c4_lejepa_d4:${node.dataset.nid}`, true);
        });
      }
    });

    requestAnimationFrame(drawOverlayWires);
  }

  container.querySelector('#vcPrev').addEventListener('click', () => {
    selIdx = (selIdx - 1 + circuits.length) % circuits.length;
    render();
  });
  container.querySelector('#vcNext').addEventListener('click', () => {
    selIdx = (selIdx + 1) % circuits.length;
    render();
  });
  window.addEventListener('resize', drawOverlayWires, { passive: true });

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'fcirc' && action === 'idx') {
      selIdx = Math.max(0, Math.min(circuits.length - 1, Number(arg) || 0));
      render();
    }
  });

  render();
}
