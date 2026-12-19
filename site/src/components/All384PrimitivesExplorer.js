/**
 * Complete 384-Neuron Primitive & Firing-Spectrum Explorer — Goodfire editorial styling.
 */

export function mountAll384Primitives(container, deepData) {
  if (!container || !deepData || !deepData.neurons) return;

  let activePrim = 'ALL';
  let starOnly = false;
  let query = '';
  let selectedNeuron = deepData.neurons[19] || deepData.neurons[0];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">All 384 Native Neurons — Basic Geometric Primitives &amp; 34k Exemplars</h3>
          <p class="fig-sub">
            Click any of the <strong>12 synthetic astrophysical shape primitives</strong> below to filter all 384 neurons by their strongest geometric building block, or click any neuron row to view its real SDSS exemplars.
          </p>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <input id="p384Search" type="text" placeholder="Search #id or primitive..." style="font-family:var(--sans);font-size:12.5px;padding:6px 11px;border-radius:8px;border:1px solid var(--line-strong);background:var(--surface);color:var(--ink);width:185px;" />
          <button id="p384StarBtn" class="chip">★ Star-Hijacked (${deepData.n_star_hijack})</button>
          <button id="p384ResetBtn" class="chip active">All 384</button>
        </div>
      </div>

      <div id="p384PrimStrip" style="display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:18px;"></div>

      <div style="display:grid;grid-template-columns:1.1fr 0.9fr;gap:20px;align-items:start;">
        <div style="background:var(--stage);border-radius:12px;overflow:hidden;">
          <div style="display:grid;grid-template-columns:54px 1fr 1fr 68px;padding:10px 14px;font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:0.05em;border-bottom:1px solid var(--line);">
            <span>ID</span><span>#1 Primitive</span><span>34k Story</span><span style="text-align:right;">AUC</span>
          </div>
          <div id="p384List" style="max-height:410px;overflow-y:auto;"></div>
        </div>

        <div id="p384Detail" class="stage-panel"></div>
      </div>
    </div>
  `;

  const primStrip = container.querySelector('#p384PrimStrip');
  const listEl = container.querySelector('#p384List');
  const detEl = container.querySelector('#p384Detail');
  const searchEl = container.querySelector('#p384Search');
  const starBtn = container.querySelector('#p384StarBtn');
  const resetBtn = container.querySelector('#p384ResetBtn');

  function renderPrims() {
    primStrip.innerHTML = deepData.primitives
      .map((p) => {
        const cnt = deepData.prim_counts[p.name] || 0;
        const active = activePrim === p.name;
        return `
        <div class="p384-pcard" data-pname="${p.name}" style="padding:8px;border-radius:10px;cursor:pointer;border:1.5px solid ${active ? 'var(--ink)' : 'transparent'};background:${active ? 'var(--surface)' : 'var(--stage)'};transition:all 0.14s;">
          <img src="data:image/webp;base64,${p.img}" alt="${p.name}" style="width:100%;aspect-ratio:1;border-radius:6px;display:block;" />
          <div style="font-size:11.5px;font-weight:600;color:var(--ink);margin-top:6px;line-height:1.25;">${p.name}</div>
          <div style="font-size:11px;color:var(--muted);margin-top:2px;">${cnt} neurons</div>
        </div>`;
      })
      .join('');
    primStrip.querySelectorAll('.p384-pcard').forEach((card) => {
      card.addEventListener('click', () => {
        activePrim = activePrim === card.dataset.pname ? 'ALL' : card.dataset.pname;
        resetBtn.classList.toggle('active', activePrim === 'ALL' && !starOnly);
        renderPrims();
        renderList();
      });
    });
  }

  function renderDetail(n) {
    selectedNeuron = n;
    const makeRow = (arr, title) => {
      const cards = arr
        .map(([g, z]) => {
          const b64 = deepData.thumbs[String(g)];
          if (!b64) return '';
          return `<div style="text-align:center;">
            <img src="data:image/webp;base64,${b64}" style="width:82px;height:82px;border-radius:7px;border:1px solid var(--line-strong);display:block;" />
            <span style="font-size:11px;color:var(--muted);font-family:var(--mono);">z=${z >= 0 ? '+' : ''}${z}</span>
          </div>`;
        })
        .join('');
      return `<div style="margin-top:14px;"><div style="font-size:11.5px;font-weight:600;color:var(--ink);margin-bottom:6px;">${title}</div><div style="display:flex;gap:10px;flex-wrap:wrap;">${cards}</div></div>`;
    };

    const starBadge = n.star_hijack
      ? `<span class="verdict v-fal">★ Star-Hijacked Top-1</span>`
      : `<span class="verdict v-sup">Clean Top-1</span>`;

    detEl.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <strong style="font-size:16px;color:var(--ink);">Neuron #${n.n} (${n.sgn > 0 ? '+' : '−'})</strong>
        ${starBadge}
      </div>
      <div style="font-size:13px;color:var(--muted);margin-bottom:12px;">
        34k Story: <strong style="color:var(--ink);">${n.story}</strong> &middot; AUC <span class="num">${n.auc.toFixed(4)}</span>
      </div>
      <div style="background:var(--surface);border-radius:8px;padding:12px 14px;font-size:12.5px;line-height:1.6;">
        <div><strong>#1 Shape Primitive:</strong> ${n.prims[0].prim} (<span class="num">&Delta;z = ${n.prims[0].dz >= 0 ? '+' : ''}${n.prims[0].dz}</span>)</div>
        <div><strong>#2 Shape Primitive:</strong> ${n.prims[1].prim} (<span class="num">&Delta;z = ${n.prims[1].dz >= 0 ? '+' : ''}${n.prims[1].dz}</span>)</div>
        <div><strong>Suppressed by:</strong> ${n.neg_prim.prim} (<span class="num">&Delta;z = ${n.neg_prim.dz}</span>)</div>
        <div style="margin-top:8px;padding-top:8px;border-top:1px solid var(--line);">
          <strong>Core (50–100%):</strong> ${n.dom_core} &middot; H=<span class="num">${n.h_core}b</span><br/>
          <strong>Broad (5–10%):</strong> ${n.dom_broad} &middot; H=<span class="num">${n.h_broad}b</span>
        </div>
      </div>
      ${makeRow(n.pos3, 'Positive Pole (+ Top 3 Clean SDSS Galaxies)')}
      ${makeRow(n.neg3, 'Negative Pole (− Top 3 Clean SDSS Galaxies)')}
    `;
  }

  function renderList() {
    const q = query.trim().toLowerCase();
    const filt = deepData.neurons
      .filter((n) => {
        if (activePrim !== 'ALL' && n.prims[0].prim !== activePrim) return false;
        if (starOnly && !n.star_hijack) return false;
        if (!q) return true;
        return `#${n.n} ${n.story} ${n.prims[0].prim} ${n.prims[1].prim}`.toLowerCase().includes(q);
      })
      .sort((a, b) => b.auc - a.auc);

    listEl.innerHTML = filt
      .map((n) => {
        const isSel = selectedNeuron && selectedNeuron.n === n.n;
        return `<div class="p384-row" data-nid="${n.n}" style="display:grid;grid-template-columns:54px 1fr 1fr 68px;padding:8px 14px;font-size:12.5px;border-bottom:1px solid var(--line);cursor:pointer;background:${isSel ? 'var(--surface)' : 'transparent'};font-weight:${isSel ? '600' : '400'};">
          <span style="font-family:var(--mono);">#${n.n}</span>
          <span style="color:var(--ink-body);">${n.prims[0].prim}${n.star_hijack ? ' ★' : ''}</span>
          <span style="color:var(--muted);">${n.story}</span>
          <span style="text-align:right;font-family:var(--mono);">${n.auc.toFixed(3)}</span>
        </div>`;
      })
      .join('');

    listEl.querySelectorAll('.p384-row').forEach((row) => {
      row.addEventListener('click', () => {
        const found = deepData.neurons.find((x) => x.n === Number(row.dataset.nid));
        if (found) {
          renderDetail(found);
          renderList();
        }
      });
    });
  }

  searchEl.addEventListener('input', () => {
    query = searchEl.value;
    renderList();
  });
  starBtn.addEventListener('click', () => {
    starOnly = !starOnly;
    starBtn.classList.toggle('active', starOnly);
    resetBtn.classList.toggle('active', activePrim === 'ALL' && !starOnly);
    renderList();
  });
  resetBtn.addEventListener('click', () => {
    activePrim = 'ALL';
    starOnly = false;
    query = '';
    searchEl.value = '';
    starBtn.classList.remove('active');
    resetBtn.classList.add('active');
    renderPrims();
    renderList();
  });

  renderPrims();
  renderDetail(selectedNeuron);
  renderList();
}
