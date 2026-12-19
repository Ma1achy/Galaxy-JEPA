/**
 * Goodfire-style Interactive Radial Neuron Firing Maps & True Firing-Spectrum Recursive Generalisation.
 * Features:
 *  1. 5-neuron comparative strip ("Five neurons in True LeJEPA") — click any wheel to open it.
 *  2. Full interactive polar wheel: center = 100% max, rings = 50% / 20% / 10% / 5%.
 *  3. Hover ANY dot to inspect its morphology story & firing % — and for encoded exemplars,
 *     immediately preview the real SDSS galaxy image & GZ2 vote fractions!
 *  4. Hover or click any morphology story pill to isolate that wedge.
 *  5. Live 5-band firing-spectrum stacked bar chart measuring semantic broadening (entropy in bits)
 *     from Core (50-100%) down to Broad (5-10%) and Floor (<5%).
 */

export function mountGoodfireWheels(container, data, onOpenGalaxy) {
  if (!container || !data || !data.neurons) return;
  const stories = data.stories;
  const galaxies = data.galaxies;
  const topFive = data.neurons.slice(0, 5);
  let activeIdx = 0;
  let isolatedStory = null;

  container.innerHTML = `
    <div class="ic-head">
      <div>
        <div class="ic-title">Five neurons in True LeJEPA — and how each generalises down to 5% of its max</div>
        <p class="ic-sub">
          Searched across all <strong>${data.n_corpus_searched.toLocaleString()}</strong> held-out SDSS galaxies.
          The centre of each wheel is the neuron's maximum firing; concentric rings mark 50%, 20%, 10%, and 5% of max;
          each coloured wedge is a mutually exclusive galaxy morphology story. Click any wheel to inspect it below.
        </p>
      </div>
      <div class="ic-controls">
        <select id="gfNeuronSelect" class="clean-select"></select>
      </div>
    </div>
    <div class="wheel-strip" id="gfStrip"></div>
    <div class="wheel-stage" id="gfStage">
      <div>
        <svg id="gfBigSvg" viewBox="-1.16 -1.16 2.32 2.32" style="width:100%;max-width:460px;display:block;margin:0 auto;"></svg>
        <div id="gfPills" style="display:flex;flex-wrap:wrap;gap:6px;justify-content:center;margin-top:12px;"></div>
      </div>
      <div>
        <div class="hover-galaxy-box" id="gfHoverBox">
          <div style="font-size:13px;color:var(--muted);line-height:1.5;">
            <strong>Hover any dot on the wheel</strong> to see why this neuron fired on that galaxy, or click a galaxy exemplar below to inspect its full SDSS photometry &amp; GZ2 votes.
          </div>
        </div>
        <div style="font-size:13px;font-weight:700;margin-bottom:6px;">
          True Firing-Spectrum Recursive Generalisation (50–100% &rarr; 5–10%)
        </div>
        <div style="font-size:12px;color:var(--muted);margin-bottom:10px;" id="gfCliffNote"></div>
        <div id="gfSpectrum"></div>
      </div>
    </div>
  `;

  const sel = container.querySelector('#gfNeuronSelect');
  const strip = container.querySelector('#gfStrip');
  const bigSvg = container.querySelector('#gfBigSvg');
  const pillsEl = container.querySelector('#gfPills');
  const hoverBox = container.querySelector('#gfHoverBox');
  const cliffEl = container.querySelector('#gfCliffNote');
  const specEl = container.querySelector('#gfSpectrum');

  data.neurons.forEach((n, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    opt.textContent = `Neuron #${n.neuron} (${n.sign > 0 ? '+' : '−'}) · ${n.primary_story} (AUC ${n.primary_auc_34k.toFixed(3)})`;
    sel.appendChild(opt);
  });

  function renderMiniSvg(n) {
    let s = `<circle cx="0" cy="0" r="1.02" fill="var(--surface)" stroke="var(--border)" stroke-width="0.015"/>`;
    [0.23, 0.54, 0.77].forEach((r) => {
      s += `<circle cx="0" cy="0" r="${r}" fill="none" stroke="var(--border)" stroke-width="0.01" stroke-dasharray="0.03,0.03"/>`;
    });
    // Subsample for snappy mini-wheel rendering
    for (let i = 0; i < n.wheel_points.length; i += 2) {
      const [x, y, si, f] = n.wheel_points[i];
      s += `<circle cx="${x}" cy="${-y}" r="${(0.014 + 0.014 * f).toFixed(3)}" fill="${stories[si].color}" fill-opacity="${(0.38 + 0.58 * f).toFixed(2)}"/>`;
    }
    return `<svg viewBox="-1.08 -1.08 2.16 2.16" style="width:100%;display:block;">${s}</svg>`;
  }

  function renderStrip() {
    strip.innerHTML = topFive
      .map((n, i) => {
        const core = n.spectrum[0];
        return `
        <div class="mini-wheel-card ${i === activeIdx ? 'active' : ''}" data-idx="${i}">
          ${renderMiniSvg(n)}
          <div class="mini-wheel-title">
            <span>${n.primary_story.split(' ')[0]}</span>
            <span style="font-size:11.5px;color:var(--accent);font-weight:600;">#${n.neuron} &rarr;</span>
          </div>
          <div class="mini-wheel-sub">
            Core: <strong>${core.dominant_pct}%</strong> ${core.dominant_story}<br/>
            34k AUC: <code>${n.primary_auc_34k.toFixed(3)}</code>
          </div>
          <div class="mini-wheel-cliff">
            H: ${n.spectrum[0].entropy_bits} &rarr; ${n.spectrum[3].entropy_bits} bits
          </div>
        </div>`;
      })
      .join('');
    strip.querySelectorAll('.mini-wheel-card').forEach((card) => {
      card.addEventListener('click', () => {
        activeIdx = Number(card.dataset.idx);
        sel.value = activeIdx;
        isolatedStory = null;
        renderStrip();
        renderActive();
      });
    });
  }

  function showGalaxyPreview(gIdx, si, frac) {
    const g = galaxies[String(gIdx)];
    const st = stories[si];
    if (g) {
      hoverBox.innerHTML = `
        <img src="data:image/webp;base64,${g.img}" alt="SDSS ${g.oid}" style="border-color:${st.color};cursor:pointer;" id="gfPreviewImg" />
        <div style="font-size:12.5px;line-height:1.5;">
          <div style="font-weight:700;color:${st.color};">${st.name} &middot; ${(frac * 100).toFixed(1)}% of max</div>
          <div style="color:var(--muted);font-size:11.5px;margin-bottom:4px;">SDSS ID <code>${g.oid}</code> &middot; r=${g.mag_r} mag &middot; b/a=${g.expAB_r}</div>
          <div>Edge-on <b>${Math.round(g.edge_on * 100)}%</b> &middot; Spiral <b>${Math.round(g.spiral * 100)}%</b> &middot; Smooth <b>${Math.round(g.smooth * 100)}%</b> &middot; Bar <b>${Math.round(g.bar * 100)}%</b></div>
        </div>
      `;
      const imgEl = hoverBox.querySelector('#gfPreviewImg');
      if (imgEl && onOpenGalaxy) imgEl.addEventListener('click', () => onOpenGalaxy(gIdx));
    } else {
      hoverBox.innerHTML = `
        <div style="font-size:13px;line-height:1.5;">
          <div style="font-weight:700;color:${st.color};">${st.name} &middot; ${(frac * 100).toFixed(1)}% of max</div>
          <div style="color:var(--muted);margin-top:4px;">Held-out SDSS galaxy #${gIdx} in the 34,828-galaxy corpus. Hover the bright inner dots (or click any exemplar in the Microscope below) to view full high-res FITS imagery.</div>
        </div>
      `;
    }
  }

  function renderActive() {
    const n = data.neurons[activeIdx];
    const rings = [
      [0.23, '50%'],
      [0.54, '20%'],
      [0.77, '10%'],
      [1.0, '5%'],
    ];
    let s = `<circle cx="0" cy="0" r="1.03" fill="var(--surface)" stroke="var(--border)" stroke-width="0.008"/>`;
    rings.forEach(([r, lbl]) => {
      s += `<circle cx="0" cy="0" r="${r}" fill="none" stroke="var(--border)" stroke-width="0.007" stroke-dasharray="${r === 1 ? 'none' : '0.02,0.02'}"/>`;
      s += `<text x="0.025" y="${-r + 0.042}" font-size="0.062" fill="var(--muted)" font-family="sans-serif">${lbl}</text>`;
    });
    s += `<text x="0" y="0.02" font-size="0.064" text-anchor="middle" fill="var(--muted)" font-family="sans-serif" font-weight="700">max</text>`;

    n.wheel_points.forEach(([x, y, si, f, gIdx], pi) => {
      const dim = isolatedStory !== null && isolatedStory !== si;
      const hasThumb = Boolean(galaxies[String(gIdx)]);
      const rad = dim ? 0.009 : hasThumb ? 0.022 : 0.011 + 0.014 * f;
      const op = dim ? 0.07 : 0.38 + 0.6 * f;
      const stroke = hasThumb && !dim ? ` stroke="var(--surface)" stroke-width="0.006"` : '';
      s += `<circle class="wf-dot" data-pi="${pi}" cx="${x}" cy="${-y}" r="${rad.toFixed(3)}" fill="${stories[si].color}" fill-opacity="${op.toFixed(2)}"${stroke} style="cursor:pointer;"/>`;
    });
    bigSvg.innerHTML = s;

    bigSvg.querySelectorAll('.wf-dot').forEach((dot) => {
      dot.addEventListener('mouseenter', () => {
        const [, , si, f, gIdx] = n.wheel_points[Number(dot.dataset.pi)];
        showGalaxyPreview(gIdx, si, f);
      });
      dot.addEventListener('click', () => {
        const [, , , , gIdx] = n.wheel_points[Number(dot.dataset.pi)];
        if (galaxies[String(gIdx)] && onOpenGalaxy) onOpenGalaxy(gIdx);
      });
    });

    // Show top core clean exemplar by default in hover box
    if (n.top_pos_clean && n.top_pos_clean.length) {
      const [g0] = n.top_pos_clean[0];
      const gObj = galaxies[String(g0)];
      if (gObj) showGalaxyPreview(g0, gObj.story, 1.0);
    }

    // Story isolation pills
    pillsEl.innerHTML = stories
      .map((st, si) => {
        const active = isolatedStory === si;
        return `<button class="pill-btn gf-spill" data-si="${si}" style="border-color:${st.color};background:${active ? st.color : 'var(--surface)'};color:${active ? '#fff' : 'var(--ink)'};font-size:11.5px;padding:4px 10px;">${st.name}</button>`;
      })
      .join('');
    pillsEl.querySelectorAll('.gf-spill').forEach((btn) => {
      const si = Number(btn.dataset.si);
      btn.addEventListener('click', () => {
        isolatedStory = isolatedStory === si ? null : si;
        renderActive();
      });
    });

    // Firing-spectrum stacked bars
    cliffEl.textContent = n.cliff_note;
    specEl.innerHTML = n.spectrum
      .map((b) => {
        const segs = b.story_pcts
          .map((pct, si) =>
            pct > 0.5
              ? `<div style="width:${pct}%;background:${stories[si].color};" title="${stories[si].name}: ${pct}%"></div>`
              : ''
          )
          .join('');
        return `
        <div class="spec-row">
          <span style="color:var(--ink-soft);font-weight:500;">${b.band}</span>
          <div class="spec-bar">${segs}</div>
          <span style="color:var(--muted);text-align:right;">H=${b.entropy_bits}b</span>
        </div>`;
      })
      .join('');
  }

  sel.addEventListener('change', () => {
    activeIdx = Number(sel.value);
    isolatedStory = null;
    renderStrip();
    renderActive();
  });

  renderStrip();
  renderActive();
}
