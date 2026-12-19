/**
 * 34,828-Galaxy Neuron Microscope — Tactile Chips & Clean vs Star-Hijack Toggle.
 */

export function mountNeuronMicroscope(container, data, onOpenGalaxy) {
  if (!container || !data || !data.neurons) return;
  const stories = data.stories;
  const galaxies = data.galaxies;
  let activeIdx = 0;
  let includeArtefacts = false;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">34,828-Galaxy Neuron Microscope — Extremal Poles &amp; Firing Bands</h3>
          <p class="fig-sub">
            Click any neuron chip below to inspect its true maximally activating (+), mid-band (20–50%), and minimally activating (&minus;) real SDSS galaxies. Toggle <strong>Include Stars &amp; Artefacts</strong> on Neuron #307 or #176 to see foreground-star tail hijacking.
          </p>
        </div>
        <div class="seg-group">
          <button id="nmCleanBtn" class="seg-btn active">Clean Galaxies</button>
          <button id="nmAllBtn" class="seg-btn">Include Stars &amp; Artefacts</button>
        </div>
      </div>
      <div id="nmChips" style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px;"></div>
      <div id="nmBody"></div>
    </div>
  `;

  const chipsEl = container.querySelector('#nmChips');
  const cleanBtn = container.querySelector('#nmCleanBtn');
  const allBtn = container.querySelector('#nmAllBtn');
  const body = container.querySelector('#nmBody');

  function renderChips() {
    chipsEl.innerHTML = data.neurons
      .map(
        (n, i) =>
          `<button class="chip nm-chip ${i === activeIdx ? 'active' : ''}" data-idx="${i}">#${n.neuron} · ${n.primary_story}</button>`
      )
      .join('');
    chipsEl.querySelectorAll('.nm-chip').forEach((btn) => {
      btn.addEventListener('click', () => {
        activeIdx = Number(btn.dataset.idx);
        renderChips();
        render();
      });
    });
  }

  function renderStripHtml(title, items) {
    const tiles = items
      .map(([gIdx, zVal]) => {
        const g = galaxies[String(gIdx)];
        if (!g) return '';
        const st = stories[g.story];
        const label =
          g.star_art >= 0.25
            ? `<span style="color:var(--warm);font-weight:600;">★ Star/Artefact ${Math.round(g.star_art * 100)}%</span>`
            : st.name;
        return `
        <div class="gal-tile" data-gidx="${gIdx}" title="Click to inspect SDSS ${g.oid}">
          <img src="data:image/webp;base64,${g.img}" alt="SDSS ${g.oid}" />
          <div class="gal-tile-meta">
            <span style="font-family:var(--mono);color:var(--ink);font-weight:600;">z = ${zVal >= 0 ? '+' : ''}${zVal}</span><br/>
            <span>${label}</span>
          </div>
        </div>`;
      })
      .join('');
    return `
      <div style="margin-top:20px;">
        <div style="font-size:12.5px;font-weight:600;color:var(--ink);">${title}</div>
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
        `Positive Pole (+ Top 6 across 34,828 images · ${includeArtefacts ? 'Unfiltered' : 'Clean Galaxies'}) — ${n.primary_story}`,
        pos
      ) +
      renderStripHtml(`Mid-Firing Band (20–50% of max) — Semantic Broadening`, mid20.concat(mid10.slice(0, 2))) +
      renderStripHtml(`Negative Pole (− Top 6 across 34,828 images)`, neg);

    body.querySelectorAll('.gal-tile').forEach((tile) => {
      tile.addEventListener('click', () => {
        if (onOpenGalaxy) onOpenGalaxy(Number(tile.dataset.gidx));
      });
    });
  }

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

  renderChips();
  render();
}
