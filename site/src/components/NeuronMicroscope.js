/**
 * True 34,828-Galaxy Neuron Microscope.
 * Fixes the 512-galaxy sampling flaw & explicitly lets readers toggle:
 *   - "Clean Galaxies Only" (star_or_artifact < 0.15)
 *   - "All Images (incl. Stars & Artefacts)" — exposing how bright stars hijack the z > +3.5 tail!
 * Also lets readers step through the neuron's firing-spectrum bands (50-100%, 20-50%, 10-20%, 5-10%)
 * and click ANY galaxy to open the full SDSS + GZ2 Galaxy Inspector modal.
 */

export function mountNeuronMicroscope(container, data, onOpenGalaxy) {
  if (!container || !data || !data.neurons) return;
  const stories = data.stories;
  const galaxies = data.galaxies;
  let activeIdx = 0;
  let includeArtefacts = false;

  container.innerHTML = `
    <div class="ic-head">
      <div>
        <div class="ic-title">34,828-Galaxy Neuron Microscope — Extremal Poles &amp; Firing-Band Strips</div>
        <p class="ic-sub">
          Inspect the true maximally activating (<code>+</code>) and minimally activating (<code>&minus;</code>) real SDSS galaxies across the entire held-out test set, plus mid-firing bands. Toggle <strong>Include Stars &amp; Artefacts</strong> to see how bright foreground stars hijack global-pooled tails (e.g., try Neuron #307 or #176).
        </p>
      </div>
      <div class="ic-controls">
        <select id="nmSelect" class="clean-select"></select>
        <button id="nmCleanBtn" class="pill-btn active">Clean Galaxies Only</button>
        <button id="nmAllBtn" class="pill-btn">Include Stars &amp; Artefacts</button>
      </div>
    </div>
    <div id="nmBody"></div>
  `;

  const sel = container.querySelector('#nmSelect');
  const cleanBtn = container.querySelector('#nmCleanBtn');
  const allBtn = container.querySelector('#nmAllBtn');
  const body = container.querySelector('#nmBody');

  data.neurons.forEach((n, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    opt.textContent = `Neuron #${n.neuron} · ${n.primary_story} (34k AUC ${n.primary_auc_34k.toFixed(3)})`;
    sel.appendChild(opt);
  });

  function renderStripHtml(title, badgeColor, items) {
    const tiles = items
      .map(([gIdx, zVal]) => {
        const g = galaxies[String(gIdx)];
        if (!g) return '';
        const st = stories[g.story];
        const artWarn = g.star_art >= 0.25 ? `<span style="color:var(--warm);font-weight:700;">★ star/art ${Math.round(g.star_art * 100)}%</span>` : st.name;
        return `
        <div class="gal-tile" data-gidx="${gIdx}" title="Click to inspect SDSS ${g.oid}">
          <img src="data:image/webp;base64,${g.img}" alt="SDSS ${g.oid}" />
          <div class="gal-tile-meta">
            <strong style="color:var(--ink);">z = ${zVal >= 0 ? '+' : ''}${zVal}</strong><br/>
            <span>${artWarn}</span>
          </div>
        </div>`;
      })
      .join('');
    return `
      <div style="margin-top:18px;">
        <div style="font-size:13px;font-weight:700;color:${badgeColor};">${title}</div>
        <div class="gal-grid">${tiles}</div>
      </div>`;
  }

  function render() {
    const n = data.neurons[activeIdx];
    const pos = includeArtefacts ? n.top_pos_all : n.top_pos_clean;
    const neg = includeArtefacts ? n.top_neg_all : n.top_neg_clean;
    const mid20 = (n.band_exemplars['20–50% (Near)'] || []).map(([g, z]) => [g, z]);
    const mid10 = (n.band_exemplars['10–20% (Mid)'] || []).map(([g, z]) => [g, z]);

    body.innerHTML =
      renderStripHtml(
        `+ Pole · Top-6 Maximally Activating (${includeArtefacts ? 'All 34,828 images' : 'Clean galaxies only'}) — ${n.primary_story}`,
        'var(--accent)',
        pos
      ) +
      renderStripHtml(
        `Mid-Firing Band (20–50% of max) — Semantic Broadening`,
        'var(--ink-soft)',
        mid20.concat(mid10.slice(0, 2))
      ) +
      renderStripHtml(
        `− Pole · Top-6 Minimally Activating (${includeArtefacts ? 'All 34,828 images' : 'Clean galaxies only'})`,
        'var(--warm)',
        neg
      );

    body.querySelectorAll('.gal-tile').forEach((tile) => {
      tile.addEventListener('click', () => {
        if (onOpenGalaxy) onOpenGalaxy(Number(tile.dataset.gidx));
      });
    });
  }

  sel.addEventListener('change', () => {
    activeIdx = Number(sel.value);
    render();
  });
  cleanBtn.addEventListener('click', () => {
    includeArtefacts = false;
    cleanBtn.classList.add('active');
    allBtn.classList.remove('active');
    render();
  });
  allBtn.addEventListener('click', () => {
    includeArtefacts = true;
    allBtn.classList.add('active');
    cleanBtn.classList.remove('active');
    render();
  });

  render();
}
