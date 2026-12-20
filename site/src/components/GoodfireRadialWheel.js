/**
 * Sub-5% Vector Cancellation & FITS-Pixel Reclassification Forensics (Chapter 5B).
 */

import { driveWidget, openGalaxySpecimenModal } from './GalaxySpecimenModal.js';

export function mountFloorForensicsExplorer(container, floorData) {
  if (!container || !floorData || !floorData.global_384_subspace_bands) return;

  let scope = 'all384';
  let metricMode = 'dom'; // 'dom' | 'signed'
  let activeMech = 1;

  const cats = floorData.forensic_categories || [];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">What drives weak activations: pixel geometry above 5%, Core-16 cancellation below 5%</h3>
          <p class="fig-sub">
            High-frequency tail noise (PCs 65&ndash;384) accounts for under 0.8% of activation variance even near zero. Toggle <strong>Signed vector cancellation</strong> to inspect how primary Core-16 inhibition balances secondary Core-16 traits below 5% of max.
          </p>
        </div>
        <div style="display:flex;gap:5px;flex-wrap:wrap;" id="ffScopeChips">
          <button class="chip active" data-sc="all384">All 384 neurons</button>
          ${floorData.neurons
            .map((n, i) => `<button class="chip" data-sc="${i}">#${n.neuron}</button>`)
            .join('')}
        </div>
      </div>

      <div class="stage-panel">
        <div class="ap-grid" style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:26px;align-items:start;">
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
              <strong style="font-size:13px;color:var(--ink);" id="ffLeftTitle">Subspace drivers across activation rings</strong>
              <div class="seg-group" id="ffMetricSeg">
                <button class="seg-btn active" data-mm="dom">Dominant subspace %</button>
                <button class="seg-btn" data-mm="signed">Signed vector cancellation</button>
              </div>
            </div>
            <div id="ffBandsChart"></div>
            <div style="display:flex;flex-wrap:wrap;gap:12px;font-size:11px;color:var(--muted);margin-top:10px;padding-top:8px;border-top:1px solid var(--line);">
              <span><span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:#1e4d7b;margin-right:4px;"></span>Primary shape axis (Core-16)</span>
              <span><span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:#d97706;margin-right:4px;"></span>Secondary Core-16 traits</span>
              <span><span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:#7c4dff;margin-right:4px;"></span>Residual PCs 17&ndash;64</span>
              <span><span style="display:inline-block;width:8px;height:8px;border-radius:2px;background:#94a3b8;margin-right:4px;"></span>Tail PCs 65&ndash;384 (&lt;0.8%)</span>
            </div>
          </div>

          <div>
            <strong style="font-size:13px;color:var(--ink);display:block;margin-bottom:4px;" id="ffRightTitle">Resolved FITS-pixel &amp; continuum breakdown (&ge;5% max)</strong>
            <div style="font-size:11.5px;color:var(--muted);margin-bottom:10px;">
              Click any category bar to inspect real SDSS stamps missed by single-ellipse catalogue fits:
            </div>
            <div id="ffUnmaskedBars"></div>
          </div>
        </div>

        <div style="margin-top:20px;padding-top:16px;border-top:1px solid var(--line);">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:10px;">
            <strong style="font-size:13px;color:var(--ink);">Real SDSS cutouts by resolved physical / pixel mechanism</strong>
            <div id="ffMechTabs" style="display:flex;gap:5px;flex-wrap:wrap;"></div>
          </div>
          <div id="ffMechDesc" style="font-size:12.5px;color:var(--muted);margin-bottom:10px;"></div>
          <div id="ffExemplarGrid" style="display:grid;grid-template-columns:repeat(6, minmax(0,1fr));gap:10px;"></div>
        </div>
      </div>

      <div class="fig-takeaway" id="ffTakeaway"></div>
    </div>
  `;

  const bandsEl = container.querySelector('#ffBandsChart');
  const unmaskedEl = container.querySelector('#ffUnmaskedBars');
  const leftTitle = container.querySelector('#ffLeftTitle');
  const rightTitle = container.querySelector('#ffRightTitle');
  const mechTabs = container.querySelector('#ffMechTabs');
  const mechDesc = container.querySelector('#ffMechDesc');
  const exGrid = container.querySelector('#ffExemplarGrid');
  const takeawayEl = container.querySelector('#ffTakeaway');

  function render() {
    const isAll = scope === 'all384';
    const nObj = isAll ? null : floorData.neurons[Number(scope)];
    const bandRows = isAll ? floorData.global_384_subspace_bands : nObj.subspace_bands;

    leftTitle.textContent = isAll
      ? 'All 384 neurons: subspace drivers (100% → 0.1%)'
      : `Neuron #${nObj.neuron} (${nObj.title.replace(' Detector', '')})`;

    const subColors = ['#1e4d7b', '#d97706', '#7c4dff', '#94a3b8'];
    const subNames = ['Primary Core-16', 'Secondary Core-16', 'Residual 17–64', 'Tail 65–384'];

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
            <div style="display:grid;grid-template-columns:132px 1fr 86px;gap:10px;align-items:center;margin:8px 0;font-size:11.5px;">
              <span style="font-weight:500;color:var(--ink);">${r.band}</span>
              <div style="height:13px;border-radius:3px;overflow:hidden;display:flex;background:var(--stage);">${segs}</div>
              <span style="font-family:var(--mono);font-size:10.5px;text-align:right;color:var(--muted);">Core ${ (r.dom_pct[0] + r.dom_pct[1]).toFixed(0) }%</span>
            </div>`;
        })
        .join('');
    } else {
      bandsEl.innerHTML =
        `<div style="font-size:11.5px;color:var(--muted);margin-bottom:8px;">Signed share of net activation (below 5%, primary inhibition opposes secondary Core-16 lift):</div>` +
        bandRows
          .map((r) => {
            const [pr, or, r6, tl] = r.signed_pct;
            const fmtRatio = (v) => `${v > 0 ? '+' : ''}${(v / 100).toFixed(2)}×`;
            return `
              <div style="display:grid;grid-template-columns:126px repeat(4, 1fr);gap:6px;align-items:center;padding:5px 8px;border-bottom:1px solid var(--line);font-size:11px;">
                <strong style="color:var(--ink);font-weight:500;">${r.band}</strong>
                <span style="font-family:var(--mono);color:${pr < 0 ? 'var(--warm)' : '#1e4d7b'};">Prim ${fmtRatio(pr)}</span>
                <span style="font-family:var(--mono);color:#b45309;">Sec ${fmtRatio(or)}</span>
                <span style="font-family:var(--mono);color:#6d28d9;">Res ${fmtRatio(r6)}</span>
                <span style="font-family:var(--mono);color:var(--muted);">Tail ${fmtRatio(tl)}</span>
              </div>`;
          })
          .join('');
    }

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
      ? 'Resolved physical & pixel breakdown (99.1% classified)'
      : `Neuron #${nObj.neuron}: resolved physical & pixel breakdown`;

    unmaskedEl.innerHTML = cats
      .map(
        (c, i) => `
        <div style="margin:9px 0;cursor:pointer;" class="ff-bar-pick" data-mi="${i + 1}">
          <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:3px;">
            <strong style="color:var(--ink);font-weight:500;">${c.name}</strong>
            <span style="font-family:var(--mono);font-weight:600;color:${c.color};">${unmasked[i]}%</span>
          </div>
          <div style="height:6px;background:var(--stage);border-radius:3px;overflow:hidden;">
            <div style="width:${Math.max(2, unmasked[i])}%;height:100%;background:${c.color};border-radius:3px;"></div>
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

    takeawayEl.innerHTML =
      metricMode === 'signed'
        ? `Below 5% of maximum, neurons are actively <strong>inhibited by opposing primary shapes</strong> while secondary 16-D traits nudge the dot product just above zero.`
        : `Across all 384 LeJEPA neurons, <strong>99.1%</strong> of previously unmatched &ge;5% firings resolve to continuum ovals, companion dipoles, and inner FITS-pixel bars.`;

    renderExemplars();
  }

  function renderExemplars() {
    mechTabs.innerHTML = cats
      .map(
        (c, i) => `
        <button class="chip ${activeMech === i + 1 ? 'active' : ''}" data-mi="${i + 1}" style="font-size:11px;padding:3.5px 9px;">
          <span style="display:inline-block;width:6.5px;height:6.5px;border-radius:50%;background:${activeMech === i + 1 ? '#fff' : c.color};margin-right:5px;"></span>${c.name}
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
        (ex, idx) => `
        <div class="ff-excard" data-idx="${idx}" style="cursor:pointer;padding:4px;border-radius:7px;transition:transform 0.12s;">
          <img src="data:image/webp;base64,${ex.img}" alt="SDSS ${ex.oid}" style="width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px;display:block;border:1.5px solid ${catObj?.color || 'var(--ink)'};margin-bottom:5px;" />
          <div style="font-size:11px;font-weight:600;color:var(--ink);white-space:nowrap;">
            <span class="ff-njump" data-nid="${ex.neuron}" style="text-decoration:underline;text-underline-offset:2px;">#${ex.neuron}</span> &middot; <span style="font-family:var(--mono);color:var(--accent);">${ex.frac_pct}%</span>
          </div>
          <div style="font-size:10.2px;color:var(--muted);line-height:1.35;margin-top:2px;">${ex.note}</div>
        </div>`
      )
      .join('');

    exGrid.querySelectorAll('.ff-excard').forEach((card) => {
      card.addEventListener('click', (e) => {
        const nj = e.target.closest('.ff-njump');
        const ex = exList[Number(card.dataset.idx)];
        if (!ex) return;
        if (nj) {
          driveWidget('uno', 'neuron', `c4_lejepa_d4:${ex.neuron}`, true);
          return;
        }
        openGalaxySpecimenModal({
          oid: ex.oid,
          imgSrc: `data:image/webp;base64,${ex.img}`,
          kicker: `${catObj?.name || 'Reclassified Geometry'} · Neuron #${ex.neuron}`,
          title: `SDSS …${String(ex.oid).slice(-7)} (${ex.frac_pct}% of max)`,
          prose: ex.note,
          neuronIdx: Number(ex.neuron),
          modelKey: 'c4_lejepa_d4',
        });
      });
    });
  }

  container.querySelectorAll('[data-sc]').forEach((b) => {
    b.addEventListener('click', () => {
      container.querySelectorAll('[data-sc]').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      scope = b.dataset.sc;
      render();
    });
  });

  function setMetric(mm) {
    metricMode = mm === 'signed' ? 'signed' : 'dom';
    container.querySelectorAll('[data-mm]').forEach((x) => x.classList.toggle('active', x.dataset.mm === metricMode));
    render();
  }

  container.querySelectorAll('[data-mm]').forEach((b) => {
    b.addEventListener('click', () => setMetric(b.dataset.mm));
  });

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'floor' && action === 'tab') {
      setMetric(arg === 'cancel' ? 'signed' : 'dom');
    }
  });

  render();
}
