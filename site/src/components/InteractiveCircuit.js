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
          <h3 class="fig-title">Interactive Mid-Layer Causal Flow (Block 6 &rarr; Frozen Blocks 7–10)</h3>
          <p class="fig-sub">
            Pick <strong>any real galaxy archetype</strong> below to see what its <strong>Central 4&times;4</strong>, <strong>48 Outer-Disc Ring</strong>, and <strong>192 Outer Sky</strong> tokens actually look like — then <strong>click any token zone or Block-6 subspace node</strong> to surgically ablate it (or transplant from a Donor galaxy) and watch frozen Blocks 7–10 recompute morphology live.
          </p>
        </div>
        <div class="seg-group" id="circTabs">
          <button class="seg-btn active" data-ct="flow">1. Per-Galaxy Live Causal Flow</button>
          <button class="seg-btn" data-ct="rank">2. Population Rank &amp; Energy Controls</button>
          <button class="seg-btn" data-ct="cij">3. Correlation vs. Causal C_ij</button>
        </div>
      </div>

      <!-- TAB 1: Per-Galaxy Real-Image Interactive Causal Flow -->
      <div id="circPane_flow" class="stage-panel">
        <!-- 7-Archetype Real Photo Picker -->
        <div style="margin-bottom:14px;">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
            <span style="font-size:12px;font-weight:600;color:var(--ink);">1. Choose Input Galaxy Specimen (7 Held-Out SDSS Morphology Archetypes):</span>
            <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
              <button id="circReset" class="chip">Restore Clean Forward Pass</button>
            </div>
          </div>
          <div id="circSpecStrip" style="display:grid;grid-template-columns:repeat(7, minmax(0,1fr));gap:8px;"></div>
        </div>

        <!-- Main Visual Causal Flow Stage: Left = Annotated 16x16 Token Footprint + Swap Controls; Right = Clickable Visual Circuit with Real Crops -->
        <div style="display:grid;grid-template-columns:245px minmax(0,1fr);gap:18px;align-items:start;" class="ap-grid">
          <!-- Left: Annotated Full Stamp showing the 3 Spatial Token Zones -->
          <div style="background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px;">
            <div style="font-size:12px;font-weight:700;color:var(--ink);margin-bottom:6px;" id="circGalTitle"></div>
            <div style="position:relative;width:100%;aspect-ratio:1;border-radius:8px;overflow:hidden;border:1.5px solid var(--ink);background:#0c0f16;">
              <img id="circFullImg" src="" alt="Selected SDSS Galaxy" style="width:100%;height:100%;object-fit:cover;display:block;" />
              <svg id="circZoneOverlay" viewBox="0 0 256 256" style="position:absolute;inset:0;width:100%;height:100%;"></svg>
            </div>
            <div style="font-size:11px;line-height:1.5;color:var(--muted);margin-top:8px;">
              <div><span style="display:inline-block;width:9px;height:9px;border:2px solid #38bdf8;margin-right:5px;vertical-align:middle;"></span><strong>Central 4&times;4</strong> (16 core tokens, 6.25%)</div>
              <div><span style="display:inline-block;width:9px;height:9px;border:2px solid #f59e0b;margin-right:5px;vertical-align:middle;"></span><strong>Outer Ring 8&times;8 &minus; 4&times;4</strong> (48 arm/disc tokens)</div>
              <div><span style="display:inline-block;width:9px;height:9px;border:2px solid #94a3b8;margin-right:5px;vertical-align:middle;"></span><strong>Outer Sky Border</strong> (192 sky tokens, 75%)</div>
            </div>

            <!-- Optional Live Donor -> Recipient Transplant Controls -->
            <div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--line);">
              <div style="font-size:11px;font-weight:700;color:var(--ink);margin-bottom:5px;">Optional: Donor &rarr; Recipient Swap</div>
              <select id="circDonorSel" style="width:100%;font-family:var(--sans);font-size:11.5px;padding:5px 7px;border-radius:6px;border:1px solid var(--line-strong);background:var(--stage);color:var(--ink);margin-bottom:6px;"></select>
              <div class="seg-group" id="circSwapMode" style="width:100%;justify-content:space-between;display:none;">
                <button class="seg-btn active" data-sm="core16" style="font-size:10.5px;padding:4px 7px;">Core-16</button>
                <button class="seg-btn" data-sm="center4x4" style="font-size:10.5px;padding:4px 7px;">4&times;4 Core</button>
                <button class="seg-btn" data-sm="ring48" style="font-size:10.5px;padding:4px 7px;">48 Ring</button>
              </div>
            </div>
          </div>

          <!-- Right: Interactive Visual Graph with Real Cutout Thumbnails Inside the Nodes! -->
          <div>
            <!-- Top Row: 6 Frozen Block-10 Downstream Readouts -->
            <div style="font-size:10.5px;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:var(--subtle);margin-bottom:6px;">
              Downstream Frozen Readout Predictions (After Running Frozen Blocks 7–10)
            </div>
            <div id="circOutputsRow" style="display:grid;grid-template-columns:repeat(6, minmax(0,1fr));gap:7px;"></div>

            <!-- Flow Connector SVG (Subspaces -> Outputs) -->
            <svg id="circConnTop" viewBox="0 0 700 38" style="width:100%;height:34px;display:block;"></svg>

            <!-- Middle Row: Clickable Block-6 Subspace Nodes (Core-16 vs Residual-368) -->
            <div style="font-size:10.5px;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:var(--subtle);margin-bottom:5px;">
              Block-6 Representational Subspaces (Click Either Subspace to Surgically Remove It)
            </div>
            <div id="circSubspaceRow" style="display:grid;grid-template-columns:1fr 1fr;gap:12px;"></div>

            <!-- Flow Connector SVG (Token Zones -> Subspaces) -->
            <svg id="circConnMid" viewBox="0 0 700 38" style="width:100%;height:34px;display:block;"></svg>

            <!-- Bottom Row: Clickable Spatial Token Zone Cards WITH ACTUAL GALAXY CROP PHOTOS! -->
            <div style="font-size:10.5px;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:var(--subtle);margin-bottom:6px;">
              Block-6 Spatial Token Zones — Real Crops From This Galaxy (Click Any Zone to Mean-Ablate Those Tokens)
            </div>
            <div id="circZonesRow" style="display:grid;grid-template-columns:repeat(3, minmax(0,1fr));gap:10px;"></div>

            <!-- Live Mechanistic Explanation Banner -->
            <div id="circNote" style="margin-top:12px;padding:11px 14px;background:var(--surface);border:1px solid var(--line);border-radius:8px;font-size:12.5px;line-height:1.55;color:var(--ink-body);"></div>
          </div>
        </div>
      </div>

      <!-- TAB 2: Causal Rank Sweep & Energy/Norm Controls -->
      <div id="circPane_rank" class="stage-panel" style="display:none;"></div>

      <!-- TAB 3: Label Correlation vs Probe Cosine vs Causal Interaction C_ij -->
      <div id="circPane_cij" class="stage-panel" style="display:none;"></div>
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
      `<option value="-1">Mode: Ablate pathways (no Donor)</option>` +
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
        title: 'Outer-Disc Ring (8×8\\4×4)',
        sub: '48 tokens (18.75% area) · Arms & Tips',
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

    // 7. Connector SVGs
    const outXs = [58, 175, 292, 408, 525, 642];
    let sTop = '';
    outXs.forEach((ox, oi) => {
      // Core-16 drives first 5 morphological readouts; Res-368 feeds Merger/Odd + Spiral nuance
      if (oi < 5) {
        sTop += `<path d="M175,36 C175,18 ${ox},20 ${ox},2" fill="none" stroke="${coreDead ? 'var(--warm)' : 'var(--accent)'}" stroke-width="${coreDead ? 1.1 : 2.1}" stroke-dasharray="${coreDead ? '4,3' : 'none'}" stroke-opacity="${coreDead ? 0.35 : 0.55}"/>`;
      }
      if (oi === 5 || oi === 2) {
        sTop += `<path d="M525,36 C525,18 ${ox},20 ${ox},2" fill="none" stroke="${resDead ? 'var(--warm)' : 'var(--muted)'}" stroke-width="${resDead ? 1.0 : 1.7}" stroke-dasharray="${resDead ? '4,3' : 'none'}" stroke-opacity="0.48"/>`;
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

    // 9. Explain exactly what happened on this specific galaxy!
    if (donorIdx >= 0) {
      const don = specs[donorIdx];
      const modeLbl =
        swapMode === 'core16'
          ? '16-D Core Subspace'
          : swapMode === 'center4x4'
            ? 'Central 4×4 Core Tokens'
            : '48 Outer-Disc Ring Tokens';
      noteEl.innerHTML = `<strong>Live Block-6 Transplant (${don.name} &rarr; ${sp.name}):</strong> Replacing <em>${sp.name}</em>'s <strong>${modeLbl}</strong> with <em>${don.name}</em>'s activations at Block 6 shifts downstream frozen Block-10 predictions directly toward the Donor's morphology while leaving the remaining representation untouched.`;
    } else if (maskBits === 0) {
      noteEl.innerHTML = `<strong>Clean Forward Pass on ${sp.name}:</strong> ${sp.desc}. Volunteer votes: Edge-On <span class="num">${Math.round(sp.votes.edge_on * 100)}%</span>, Spiral <span class="num">${Math.round(sp.votes.spiral * 100)}%</span>, Bar <span class="num">${Math.round(sp.votes.bar * 100)}%</span>, Round <span class="num">${Math.round(sp.votes.round * 100)}%</span>, Merger/Odd <span class="num">${Math.round(sp.votes.merger * 100)}%</span>. Click any token crop or subspace above to test what breaks!`;
    } else {
      const parts = [];
      if (coreDead) parts.push('Core-16 Subspace');
      if (resDead) parts.push('Residual 368-D');
      if (c4Dead) parts.push('Central 4×4 Tokens');
      if (rgDead) parts.push('48 Outer-Disc Ring Tokens');
      if (skDead) parts.push('192 Outer Sky Tokens');
      noteEl.innerHTML = `<strong>Surgical Block-6 Ablation on ${sp.name} (Removed: ${parts.join(' + ')}):</strong> Notice how ablating <em>Core-16</em> or the <em>Central 4&times;4</em> tokens collapses primary disc/bulge/inclination readouts (e.g. Edge-On Spindle drops <span class="num">99.9% &rarr; 0.0%</span> when its central 4&times;4 tokens are removed), whereas on the <em>Tidal Merger Pair</em> ablating the outer ring and sky border drops Merger probability (<span class="num">89% &rarr; 48%</span>) because the companion lives in the outer zones!`;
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

  renderLiveFlow();
  renderRankAndControls();
  renderCij();
}

/* ========================================================================== */
/* VISUAL MECHANISTIC CIRCUITS GALLERY (5 Discovered Circuits Inside LeJEPA)  */
/* ========================================================================== */
export function mountVisualCircuitsGallery(container, p12eData, deep384Data) {
  if (!container || !p12eData || !p12eData.circuits) return;

  const circuits = p12eData.circuits;
  const specs = p12eData.specimens;
  let selIdx = 0;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Atlas of Five Mechanistic Circuits Discovered Inside True LeJEPA</h3>
          <p class="fig-sub">
            Select each circuit below to trace how spatial image patches, mid-layer self-attention heads, primitive-selective MLP neurons, and readout subspaces cooperate — complete with real SDSS patch crops and maximally activating neuron exemplars.
          </p>
        </div>
      </div>

      <div id="vcTabs" style="display:flex;gap:7px;flex-wrap:wrap;margin-bottom:14px;"></div>
      <div id="vcBody" class="stage-panel"></div>
    </div>
  `;

  const tabsEl = container.querySelector('#vcTabs');
  const bodyEl = container.querySelector('#vcBody');

  function getNeuronThumb(nid) {
    if (!deep384Data?.neurons || !deep384Data?.thumbs) return null;
    const n = deep384Data.neurons[nid];
    if (!n || !n.pos3?.length) return null;
    const gid = String(n.pos3[0][0]);
    return deep384Data.thumbs[gid] ? `data:image/webp;base64,${deep384Data.thumbs[gid]}` : null;
  }

  function render() {
    tabsEl.innerHTML = circuits
      .map(
        (c, i) =>
          `<button class="chip ${i === selIdx ? 'active' : ''}" data-ci="${i}">${c.title.replace(/^\d+\.\s*The\s*/, `${i + 1}. `)}</button>`
      )
      .join('');
    tabsEl.querySelectorAll('[data-ci]').forEach((b) => {
      b.addEventListener('click', () => {
        selIdx = Number(b.dataset.ci);
        render();
      });
    });

    const c = circuits[selIdx];
    const posSpec = specs[c.archetype_idx] || specs[0];
    const negSpec = specs[c.contrast_idx] || specs[3];

    bodyEl.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:18px;flex-wrap:wrap;margin-bottom:16px;padding-bottom:14px;border-bottom:1px solid var(--line);">
        <div style="max-width:650px;">
          <div style="font-size:16px;font-weight:700;color:var(--ink);margin-bottom:4px;">${c.title}</div>
          <div style="font-size:13.5px;color:var(--ink-body);line-height:1.55;">${c.summary}</div>
        </div>
        <div style="display:flex;gap:12px;align-items:center;">
          <div style="display:flex;gap:8px;align-items:center;background:var(--surface);padding:6px 10px;border-radius:8px;border:1.5px solid var(--emerald);">
            <img src="data:image/webp;base64,${posSpec.imgs.full}" alt="${posSpec.name}" style="width:44px;height:44px;border-radius:6px;object-fit:cover;" />
            <div style="font-size:11px;line-height:1.3;">
              <div style="color:var(--emerald);font-weight:700;">Drives (+)</div>
              <strong style="color:var(--ink);">${posSpec.name}</strong>
            </div>
          </div>
          <div style="display:flex;gap:8px;align-items:center;background:var(--surface);padding:6px 10px;border-radius:8px;border:1px solid var(--line-strong);">
            <img src="data:image/webp;base64,${negSpec.imgs.full}" alt="${negSpec.name}" style="width:44px;height:44px;border-radius:6px;object-fit:cover;opacity:0.82;" />
            <div style="font-size:11px;line-height:1.3;">
              <div style="color:var(--muted);font-weight:700;">Contrast (&minus;)</div>
              <strong style="color:var(--ink);">${negSpec.name}</strong>
            </div>
          </div>
        </div>
      </div>

      <!-- 4-Column Goodfire-Style Visual Computational Graph -->
      <div style="display:grid;grid-template-columns:repeat(4, minmax(0,1fr));gap:14px;align-items:stretch;" class="ap-grid">
        ${c.stages
          .map(
            (st, si) => `
          <div style="display:flex;flex-direction:column;gap:10px;position:relative;">
            <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:var(--accent);border-bottom:1.5px solid var(--line-strong);padding-bottom:5px;">
              Stage ${si + 1} &middot; ${st.stage}
            </div>
            ${st.nodes
              .map((nd) => {
                let thumbUrl = null;
                if (nd.zone && posSpec.imgs[nd.zone]) {
                  thumbUrl = `data:image/webp;base64,${posSpec.imgs[nd.zone]}`;
                } else if (typeof nd.nid === 'number') {
                  thumbUrl = getNeuronThumb(nd.nid);
                }
                return `
                <div style="background:var(--surface);border:1px solid var(--line-strong);border-radius:9px;padding:10px 11px;flex:1;display:flex;gap:10px;align-items:center;">
                  ${
                    thumbUrl
                      ? `<img src="${thumbUrl}" alt="${nd.title}" style="width:52px;height:52px;border-radius:6px;object-fit:cover;flex-shrink:0;border:1.5px solid var(--ink);" />`
                      : ''
                  }
                  <div style="min-width:0;">
                    <div style="font-size:12.5px;font-weight:700;color:var(--ink);line-height:1.3;">${nd.title}</div>
                    <div style="font-size:11px;font-family:var(--mono);color:var(--accent);margin-top:3px;">${nd.metric}</div>
                    ${nd.detail ? `<div style="font-size:11px;color:var(--muted);margin-top:3px;line-height:1.35;">${nd.detail}</div>` : ''}
                  </div>
                </div>`;
              })
              .join('')}
          </div>`
          )
          .join('')}
      </div>
    `;
  }

  render();
}
