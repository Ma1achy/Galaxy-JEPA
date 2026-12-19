/**
 * Complete 384-Neuron Deep Dive:
 *  - All 12 synthetic astrophysical shape primitives (clickable visual filter cards!)
 *  - Searchable, filterable table of ALL 384 native neurons in True LeJEPA
 *  - Every neuron displays:
 *      * Top-2 basic geometric shape primitives (delta-z above blank sky) + opposite primitive
 *      * True 34,828-galaxy firing-spectrum recursive generalisation (Core -> Near -> Broad entropy & story)
 *      * Top-3 clean Maximally Activating (+ pole) & Minimally Activating (- pole) real SDSS galaxies
 *      * Star-hijack flag (whether a foreground star dominates its raw extreme tail)
 */

export function mountAll384Primitives(container, deepData) {
  if (!container || !deepData || !deepData.neurons) return;

  let activePrim = 'ALL';
  let starOnly = false;
  let query = '';
  let selectedNeuron = deepData.neurons[19] || deepData.neurons[0];

  container.innerHTML = `
    <div class="ic-head">
      <div>
        <div class="ic-title">Complete 384-Neuron Atlas: Basic Shape Primitives &amp; Firing-Spectrum Generalisation</div>
        <p class="ic-sub">
          Inspired by Goodfire's primitive decomposition: every single one of True LeJEPA's <strong>384 native neurons</strong> was probed with <strong>12 controlled astrophysical shape primitives</strong> and searched across all <strong>${deepData.n_corpus.toLocaleString()}</strong> held-out SDSS galaxies. Click any primitive below to filter all neurons driven by that building block, or click any neuron row to inspect its real SDSS exemplars.
        </p>
      </div>
      <div class="ic-controls">
        <input id="p384Search" type="text" placeholder="Filter #id, story, or primitive..." style="font-family:var(--sans);font-size:13px;padding:6px 10px;border-radius:8px;border:1px solid var(--border-strong);background:var(--surface);color:var(--ink);width:210px;" />
        <button id="p384StarBtn" class="pill-btn">Star-Hijacked Only (${deepData.n_star_hijack}/384)</button>
        <button id="p384ResetBtn" class="pill-btn">All 384</button>
      </div>
    </div>

    <div id="p384PrimStrip" style="display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin-bottom:16px;"></div>

    <div style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:18px;align-items:start;">
      <div style="border:1px solid var(--border);border-radius:10px;overflow:hidden;">
        <div style="display:grid;grid-template-columns:56px 1fr 1fr 74px;padding:8px 12px;background:var(--surface-alt);font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:0.04em;border-bottom:1px solid var(--border);">
          <span>Neuron</span><span>#1 Shape Primitive</span><span>34k Galaxy Story</span><span style="text-align:right;">AUC</span>
        </div>
        <div id="p384List" style="max-height:390px;overflow-y:auto;"></div>
      </div>

      <div id="p384Detail" style="background:var(--surface-alt);border:1px solid var(--border);border-radius:10px;padding:16px;"></div>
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
        <div class="gal-tile p384-pcard" data-pname="${p.name}" style="padding:6px;border-color:${active ? 'var(--accent)' : 'var(--border)'};background:${active ? 'var(--accent-soft)' : 'var(--surface-alt)'};">
          <img src="data:image/webp;base64,${p.img}" alt="${p.name}" style="width:100%;aspect-ratio:1;border-radius:5px;" />
          <div style="font-size:11px;font-weight:700;color:var(--ink);margin-top:4px;line-height:1.2;">${p.name}</div>
          <div style="font-size:10.5px;color:var(--muted);">${cnt} neurons</div>
        </div>`;
      })
      .join('');
    primStrip.querySelectorAll('.p384-pcard').forEach((card) => {
      card.addEventListener('click', () => {
        activePrim = activePrim === card.dataset.pname ? 'ALL' : card.dataset.pname;
        renderPrims();
        renderList();
      });
    });
  }

  function renderDetail(n) {
    selectedNeuron = n;
    const makeRow = (arr, col, title) => {
      const cards = arr
        .map(([g, z]) => {
          const b64 = deepData.thumbs[String(g)];
          if (!b64) return '';
          return `<div style="text-align:center;">
            <img src="data:image/webp;base64,${b64}" style="width:76px;height:76px;border-radius:6px;border:2px solid ${col};display:block;" />
            <span style="font-size:10.5px;color:var(--muted);font-family:var(--mono);">z=${z >= 0 ? '+' : ''}${z}</span>
          </div>`;
        })
        .join('');
      return `<div style="margin-top:12px;"><div style="font-size:11.5px;font-weight:700;color:${col};margin-bottom:5px;">${title}</div><div style="display:flex;gap:8px;flex-wrap:wrap;">${cards}</div></div>`;
    };

    const starBadge = n.star_hijack
      ? `<span class="verdict v-fal" style="margin-left:6px;">★ Raw Top-1 Star Hijack</span>`
      : `<span class="verdict v-sup" style="margin-left:6px;">Clean Top-1</span>`;

    detEl.innerHTML = `
      <div style="display:flex;align-items:center;flex-wrap:wrap;gap:4px;margin-bottom:6px;">
        <strong style="font-size:16px;color:var(--accent);">Neuron #${n.n} (${n.sgn > 0 ? '+' : '−'})</strong>
        ${starBadge}
      </div>
      <div style="font-size:13px;margin-bottom:10px;">
        <strong>Primary 34k Galaxy Story:</strong> ${n.story} (<code>AUC ${n.auc.toFixed(4)}</code>)
      </div>
      <div style="padding:10px 12px;background:var(--surface);border:1px solid var(--border);border-radius:8px;font-size:12.5px;line-height:1.55;">
        <div><strong>Basic Building Blocks (Synthetic Primitives):</strong></div>
        <div>&bull; <strong>#1 Driver:</strong> ${n.prims[0].prim} (<code>&Delta;z = ${n.prims[0].dz >= 0 ? '+' : ''}${n.prims[0].dz}</code>)</div>
        <div>&bull; <strong>#2 Driver:</strong> ${n.prims[1].prim} (<code>&Delta;z = ${n.prims[1].dz >= 0 ? '+' : ''}${n.prims[1].dz}</code>)</div>
        <div>&bull; <strong>Most Suppressed:</strong> ${n.neg_prim.prim} (<code>&Delta;z = ${n.neg_prim.dz}</code>)</div>
      </div>
      <div style="margin-top:10px;padding:10px 12px;background:var(--surface);border:1px solid var(--border);border-radius:8px;font-size:12.5px;line-height:1.55;">
        <div><strong>Firing-Spectrum Recursive Generalisation:</strong></div>
        <div>&bull; <strong>Core (50–100%):</strong> ${n.dom_core} &middot; H=<code>${n.h_core}b</code> &middot; floor <code>${n.fl_core}%</code></div>
        <div>&bull; <strong>Broad (5–10%):</strong> ${n.dom_broad} &middot; H=<code>${n.h_broad}b</code> &middot; floor <code>${n.fl_broad}%</code></div>
      </div>
      ${makeRow(n.pos3, 'var(--accent)', '+ Pole Top-3 Real SDSS Galaxies (out of 34,828)')}
      ${makeRow(n.neg3, 'var(--warm)', '− Pole Top-3 Real SDSS Galaxies (out of 34,828)')}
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
        return `<div class="p384-row" data-nid="${n.n}" style="display:grid;grid-template-columns:56px 1fr 1fr 74px;padding:7px 12px;font-size:12.5px;border-bottom:1px solid var(--border);cursor:pointer;background:${isSel ? 'var(--accent-soft)' : 'transparent'};">
          <strong>#${n.n}</strong>
          <span style="color:var(--ink-soft);">${n.prims[0].prim}${n.star_hijack ? ' ★' : ''}</span>
          <span>${n.story}</span>
          <span style="text-align:right;font-family:var(--mono);font-weight:600;">${n.auc.toFixed(3)}</span>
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
    renderList();
  });
  resetBtn.addEventListener('click', () => {
    activePrim = 'ALL';
    starOnly = false;
    query = '';
    searchEl.value = '';
    starBtn.classList.remove('active');
    renderPrims();
    renderList();
  });

  renderPrims();
  renderDetail(selectedNeuron);
  renderList();
}
