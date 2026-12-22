/**
 * Phase14DeepDives.js
 * Goodfire-style interactive investigations expanding the Galaxy-JEPA manuscript:
 *   1. 16-D Consensus Physical Field Guide (Varimax vs. PCA) & Stratified Hubble Dimensionality (Ch 4)
 *   2. Human Ambiguity Forensics (SDSS 2.5m vs Blanco 4m) & Compositional / Lie-Bracket Geometry (Ch 3)
 *   3. Olah-Style Fourier Feature Visualisations — "What Four Architectures Dream Of" (Ch 5)
 *   4. Goodfire Side-by-Side Circuit: TopK SAE Features vs. Native MLP Neurons + 16x16 Patch Trace (Ch 6)
 *   5. Full 12x12 Cross-Layer Depth-Warping & Transplantation Matrix + Three-Clock Emergence (Ch 7)
 *   6. SDSS DR16 / MPA-JHU Fibre Spectroscopy Grounding across 3,525 Galaxies (Ch 8)
 */

function cleanName(s) {
  return String(s || '')
    .replace(/True LeJEPA/g, 'LeJEPA')
    .replace(/c4_lejepa_d4/g, 'LeJEPA');
}

function formatSpecTitleHtml(s) {
  return String(s || '')
    .replace(/^Harmonic quadrature \((.+)\)$/, 'Quadrature: $1')
    .replace('σ_v', '&sigma;<sub>v</sub>')
    .replace('D_n(4000)', '<em>D<sub>n</sub></em>(4000)')
    .replace('R_hlr', '<em>R</em><sub>hlr</sub>')
    .replace('μ_r', '&mu;<sub>r</sub>')
    .replace('(B/T)r', '(<em>B/T</em>)<sub>r</sub>');
}

function splitBalancedTwoLines(label, maxSingle = 13) {
  const s = String(label || '').trim();
  if (s.length <= maxSingle) return [s, ''];
  const words = s.split(/\s+/);
  if (words.length === 1) return [s, ''];
  let bestSplit = 1;
  let bestDiff = 999;
  for (let i = 1; i < words.length; i++) {
    const a = words.slice(0, i).join(' ');
    const b = words.slice(i).join(' ');
    const diff = Math.abs(a.length - b.length);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestSplit = i;
    }
  }
  return [words.slice(0, bestSplit).join(' '), words.slice(bestSplit).join(' ')];
}

/* ========================================================================== */
/* 1. CH 4: 16-D CONSENSUS PHYSICAL FIELD GUIDE & STRATIFIED DIMENSIONALITY   */
/* ========================================================================== */
export function mountConsensus16BasisExplorer(container, p14a) {
  if (!container || !p14a) return;
  const cb = p14a.p14_1_consensus_basis;
  const st = p14a.p14_2_stratified_id;

  let activeTab = 'basis';
  let basisKind = 'varimax'; // 'varimax' | 'pca'
  let selAxis = 0;
  let stratModel = 'c4_lejepa_d4';

  const nConsensusModels = cb.n_models || Object.keys(st.models || {}).length || 18;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Inside the 16-D consensus space: physical factors &amp; stratified Hubble dimensionality across ${nConsensusModels} architectures</h3>
          <p class="fig-sub">
            Rotate the ${nConsensusModels}-architecture consensus space from variance-ordered PCA into disentangled Varimax physical factors, or measure how local intrinsic dimensionality expands along the Hubble tuning fork across every model family.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-b14="basis">16-axis physical dictionary</button>
          <button class="seg-btn" data-b14="strat">Stratified Hubble dimensionality</button>
        </div>
      </div>

      <div id="p14aPane_basis" class="stage-panel"></div>
      <div id="p14aPane_strat" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="p14aTakeaway"></div>
    </div>
  `;

  const panes = {
    basis: container.querySelector('#p14aPane_basis'),
    strat: container.querySelector('#p14aPane_strat'),
  };
  const takeawayEl = container.querySelector('#p14aTakeaway');

  function normVarShares(axes) {
    const rawSum = axes.reduce((acc, a) => acc + (Number(a.var_share_pct) || 0), 0);
    const scale = rawSum > 105 ? 100.0 / rawSum : 1.0;
    return axes.map((a) => (Number(a.var_share_pct) || 0) * scale);
  }

  function updateTakeaway() {
    if (activeTab === 'basis') {
      const axes = basisKind === 'varimax' ? cb.varimax_axes : cb.pca_axes;
      const shares = normVarShares(axes);
      const ax = axes[selAxis] || axes[0];
      const sh = shares[selAxis] ?? ax.var_share_pct;
      const top0 = ax?.top_observables?.[0];
      const spVm = Number(cb.basis_comparison?.varimax?.hoyer_sparsity ?? 0.47).toFixed(3);
      const spPca = Number(cb.basis_comparison?.pca?.hoyer_sparsity ?? 0.311).toFixed(3);
      const meanR = Number(ax.mean_18model_r ?? ax.mean_9model_r ?? 0).toFixed(3);
      takeawayEl.innerHTML =
        basisKind === 'varimax'
          ? `Orthogonal Varimax raises physical factor sparsity from <strong>${spPca}</strong> to <strong>${spVm}</strong>: axis <strong>${ax.code}</strong> (${sh.toFixed(1)}% of Core-16 variance) isolates <strong>${formatSpecTitleHtml(ax.title).toLowerCase()}</strong> (&rho; = <strong>${Number(top0?.rho ?? 0).toFixed(3)}</strong>, ${nConsensusModels}-model <em>r</em> = <strong>${meanR}</strong>).`
          : `Raw variance-ordered <strong>${ax.code}</strong> (${sh.toFixed(1)}% of Core-16 variance) mixes <strong>${formatSpecTitleHtml(ax.top_observables[0]?.name).toLowerCase()}</strong> (&rho; = ${Number(ax.top_observables[0]?.rho ?? 0).toFixed(3)}) with <strong>${formatSpecTitleHtml(ax.top_observables[1]?.name).toLowerCase()}</strong> (&rho; = ${Number(ax.top_observables[1]?.rho ?? 0).toFixed(3)}) &mdash; switch to Varimax to untangle them.`;
    } else {
      const mObj = st.models[stratModel] || st.models.c4_lejepa_d4;
      const sm = mObj.regimes.find((r) => r.key === 'smooth_round');
      const sp = mObj.regimes.find((r) => r.key === 'barred_spiral');
      takeawayEl.innerHTML = `In <strong>${cleanName(mObj.label)}</strong>, smooth round ellipticals occupy a compact <strong>${Number(sm?.mle_id ?? 4.7).toFixed(1)}-D</strong> local sub-manifold (PR ${Number(sm?.local_pr ?? 3.7).toFixed(1)}), whereas barred grand-design spirals expand to <strong>${Number(sp?.mle_id ?? 5.4).toFixed(1)}-D</strong> (TwoNN <strong>${Number(sp?.twonn_id ?? 7.5).toFixed(1)}-D</strong>).`;
    }
  }

  function renderBasis() {
    const axes = basisKind === 'varimax' ? cb.varimax_axes : cb.pca_axes;
    const shares = normVarShares(axes);
    const ax = axes[selAxis] || axes[0];
    const axShare = shares[selAxis] ?? ax.var_share_pct;
    const lomo = cb.leave_one_model_out || {};

    const modelLabels = [
      ['c4_lejepa_d4', 'LeJEPA'],
      ['c2_moco_d4', 'MoCo-v3'],
      ['diss_cct_v2_lejepa', 'CCT-JEPA'],
      ['diss_cvt_v2_lejepa', 'CvT-JEPA'],
      ['zoobot_convnext_small', 'Zoobot-S'],
      ['zoobot_maxvit_small', 'MaxViT-S'],
      ['diss_resnet50_v1_sup', 'ResNet50 (v1)'],
      ['diss_mobilenetv3_v1_sup', 'MobileNetV3'],
      ['diss_cct_v1_sup', 'CCT (v1)'],
      ['dinov2_vits14', 'DINOv2'],
      ['diss_resnet50_imgnet', 'ResNet50 (IN)'],
      ['c1_ijepa_d4', 'I-JEPA'],
      ['c3_mae_d4', 'MAE'],
    ].filter(([mk]) => ax.model_r?.[mk] !== undefined);

    panes.basis.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
        <div class="seg-group">
          <button class="seg-btn ${basisKind === 'varimax' ? 'active' : ''}" data-bk="varimax">Varimax physical factors (F1&ndash;F16)</button>
          <button class="seg-btn ${basisKind === 'pca' ? 'active' : ''}" data-bk="pca">Raw variance PCA (PC1&ndash;PC16)</button>
        </div>
        <div style="font-size:11.8px;color:var(--muted);">
          Leave-one-model-out 16-D generalisation:
          without LeJEPA <strong class="num">${Number(lomo.c4_lejepa_d4?.heldout_9th_to_consensus_cos ?? 0.634).toFixed(3)}</strong> &middot;
          without Zoobot <strong class="num">${Number(lomo.zoobot_convnext_small?.heldout_9th_to_consensus_cos ?? 0.581).toFixed(3)}</strong> &middot;
          without DINOv2 <strong class="num">${Number(lomo.dinov2_vits14?.heldout_9th_to_consensus_cos ?? 0.586).toFixed(3)}</strong>
        </div>
      </div>

      <div class="ap-grid" style="display:grid;grid-template-columns:0.94fr 1.06fr;gap:22px;align-items:start;">
        <!-- Left: 16-Axis Dictionary List -->
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
          ${axes
            .map((a, idx) => {
              const isSel = idx === selAxis;
              const peakRho = Math.abs(a.top_observables[0]?.rho ?? 0);
              return `
                <button class="ax16-row" data-ai="${idx}" style="text-align:left;cursor:pointer;padding:7px 9px;border-radius:8px;border:${isSel ? '1.6px solid var(--accent)' : '1px solid var(--line)'};background:${isSel ? 'var(--accent-bg)' : 'transparent'};font-family:var(--sans);transition:border-color 0.12s;">
                  <div style="display:flex;justify-content:space-between;align-items:baseline;gap:4px;">
                    <span style="font-family:var(--mono);font-size:11px;font-weight:700;color:${isSel ? 'var(--accent)' : 'var(--ink)'};">${a.code}</span>
                    <span style="font-family:var(--mono);font-size:10.1px;color:var(--muted);">|&rho;|=${peakRho.toFixed(2)} &middot; ${shares[idx].toFixed(1)}%</span>
                  </div>
                  <div style="font-size:11.4px;font-weight:600;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:2px;">
                    ${formatSpecTitleHtml(a.title)}
                  </div>
                </button>`;
            })
            .join('')}
        </div>

        <!-- Right: Selected Axis Real FITS Strip + Loadings + 9-Model Consensus -->
        <div style="border-left:1px solid var(--line);padding-left:20px;">
          <div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:8px;">
            <div>
              <span style="font-family:var(--mono);font-size:12px;font-weight:700;color:var(--accent);">${ax.code}</span>
              <strong style="font-size:15px;color:var(--ink);margin-left:6px;">${formatSpecTitleHtml(ax.title)}</strong>
            </div>
            <span style="font-size:11.5px;color:var(--muted);">${axShare.toFixed(1)}% of Core-16 var</span>
          </div>

          <div style="font-size:11.5px;color:var(--muted);margin-bottom:6px;">
            Held-out SDSS galaxies sampled along <strong>${ax.code}</strong> (&minus;2&sigma; &rarr; +2&sigma;, orthogonal coordinates held moderate):
          </div>
          <div style="display:grid;grid-template-columns:repeat(5, minmax(0, 1fr));gap:8px;margin-bottom:14px;">
            ${(ax.strip || [])
              .map(
                (c) => `
              <div style="text-align:center;">
                <img src="data:image/webp;base64,${c.webp}" alt="SDSS ${c.oid}" style="width:100%;aspect-ratio:1;border-radius:6px;border:1px solid var(--line-strong);display:block;background:#0c0f16;" />
                <div style="font-family:var(--mono);font-size:10.5px;font-weight:600;color:${c.z >= 0 ? 'var(--accent)' : 'var(--warm)'};margin-top:3px;">
                  ${c.z >= 0 ? '+' : ''}${c.z.toFixed(1)}&sigma;
                </div>
              </div>`
              )
              .join('')}
          </div>

          <div style="font-size:11.5px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Strongest physical &amp; sky-plane correlations (Spearman &rho; on locked test set)
          </div>
          ${ax.top_observables
            .map((o) => {
              const w = Math.min(100, Math.abs(o.rho) * 100);
              const col = o.rho >= 0 ? 'var(--accent)' : 'var(--warm)';
              return `
              <div style="margin:5px 0;">
                <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:2px;">
                  <span style="color:var(--ink-body);">${formatSpecTitleHtml(o.name)}</span>
                  <span class="num" style="font-weight:600;color:${col};">${o.rho >= 0 ? '+' : ''}${o.rho.toFixed(3)}</span>
                </div>
                <div style="height:5px;background:var(--stage);border-radius:3px;overflow:hidden;">
                  <div style="width:${Math.max(3, w).toFixed(1)}%;height:100%;background:${col};border-radius:3px;"></div>
                </div>
              </div>`;
            })
            .join('')}

          <div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--line);">
            <div style="display:flex;justify-content:space-between;font-size:11.2px;color:var(--muted);margin-bottom:5px;">
              <span>Cross-architecture agreement along ${ax.code}</span>
              <span>${nConsensusModels}-model mean <em>r</em> = <strong class="num" style="color:var(--ink);">${Number(ax.mean_18model_r ?? ax.mean_9model_r).toFixed(3)}</strong></span>
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              ${modelLabels
                .map(([mk, mlbl]) => {
                  const rv = ax.model_r?.[mk] ?? 0;
                  return `<span style="font-size:10.5px;padding:2px 7px;border-radius:999px;background:var(--stage);color:var(--ink-body);font-family:var(--mono);">${mlbl} <strong>${rv.toFixed(2)}</strong></span>`;
                })
                .join('')}
            </div>
          </div>
        </div>
      </div>
    `;

    panes.basis.querySelectorAll('[data-bk]').forEach((b) =>
      b.addEventListener('click', () => {
        basisKind = b.dataset.bk;
        selAxis = 0;
        renderBasis();
        updateTakeaway();
      })
    );
    panes.basis.querySelectorAll('.ax16-row').forEach((b) =>
      b.addEventListener('click', () => {
        selAxis = Number(b.dataset.ai);
        renderBasis();
        updateTakeaway();
      })
    );
  }

  function renderStrat() {
    const mKeys = Object.keys(st.models || {});
    const mObj = st.models[stratModel] || st.models[mKeys[0]];
    const rows = mObj?.regimes || [];
    const maxDim = Math.max(15, ...rows.map((r) => Math.max(r.mle_id, r.twonn_id)));

    panes.strat.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          ${mKeys
            .map(
              (mk) =>
                `<button class="chip st14-mchip ${mk === stratModel ? 'active' : ''}" data-smk="${mk}" style="font-size:11.5px;padding:3.5px 10px;">${cleanName(st.models[mk].label)}</button>`
            )
            .join('')}
        </div>
        <span style="font-size:11.5px;color:var(--muted);">
          Controlled sample cap <em>n</em> = ${st.sample_cap_controlled} per population &middot; SNR &ge; 12
        </span>
      </div>

      <div style="display:grid;gap:9px;">
        ${rows
          .map((r) => {
            const wMle = Math.min(100, (r.mle_id / maxDim) * 100);
            const wTwo = Math.min(98.5, (r.twonn_id / maxDim) * 100);
            const isSpecial = r.key === 'tidal_merger' || r.key === 'barred_spiral';
            return `
            <div style="display:grid;grid-template-columns:225px 1fr 225px;gap:14px;align-items:center;padding:7px 0;border-bottom:1px solid var(--line);" class="ap-grid">
              <div>
                <div style="font-size:12.8px;font-weight:600;color:var(--ink);">${r.label}</div>
                <div style="font-size:11px;color:var(--muted);">${r.note}</div>
              </div>
              <div style="position:relative;height:20px;display:flex;align-items:center;">
                <div style="width:100%;height:7px;background:var(--stage);border-radius:4px;overflow:hidden;">
                  <div style="width:${wMle.toFixed(1)}%;height:100%;background:${isSpecial ? 'var(--warm)' : 'var(--accent)'};border-radius:4px;"></div>
                </div>
                <span title="TwoNN ID: ${r.twonn_id}D" style="position:absolute;left:calc(${wTwo.toFixed(1)}% - 4px);width:8px;height:8px;border-radius:50%;background:var(--bg);border:2px solid var(--emerald);"></span>
              </div>
              <div style="font-family:var(--mono);font-size:11px;color:var(--ink-body);text-align:right;white-space:nowrap;">
                MLE <strong>${r.mle_id.toFixed(1)}D</strong> &middot;
                <span style="color:var(--emerald);">TwoNN ${r.twonn_id.toFixed(1)}D</span> &middot;
                tail ${r.pc17_64_energy_pct.toFixed(1)}%
              </div>
            </div>`;
          })
          .join('')}
      </div>
      <div style="margin-top:10px;font-size:11.5px;color:var(--muted);display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;">
        <span>Filled bar: Levina&ndash;Bickel Maximum Likelihood local dimension &middot; Green circle: TwoNN local dimension</span>
        <span>Global random-${st.sample_cap_controlled} baseline: MLE <strong class="num">${Number(mObj.global_matched260_mle).toFixed(1)}D</strong>, TwoNN <strong class="num">${Number(mObj.global_matched260_twonn).toFixed(1)}D</strong></span>
      </div>
    `;

    panes.strat.querySelectorAll('.st14-mchip').forEach((b) =>
      b.addEventListener('click', () => {
        stratModel = b.dataset.smk;
        renderStrat();
        updateTakeaway();
      })
    );
  }

  function setTab(t) {
    activeTab = t === 'strat' ? 'strat' : 'basis';
    container.querySelectorAll('[data-b14]').forEach((b) => b.classList.toggle('active', b.dataset.b14 === activeTab));
    panes.basis.style.display = activeTab === 'basis' ? 'block' : 'none';
    panes.strat.style.display = activeTab === 'strat' ? 'block' : 'none';
    updateTakeaway();
  }

  container.querySelectorAll('[data-b14]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.b14)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target !== 'p14a') return;
    if (action === 'tab') setTab(arg);
    if (action === 'basis') {
      setTab('basis');
      basisKind = arg === 'pca' ? 'pca' : 'varimax';
      renderBasis();
      updateTakeaway();
    }
  });

  renderBasis();
  renderStrat();
  updateTakeaway();
}

/* ========================================================================== */
/* 2. CH 3: HUMAN AMBIGUITY FORENSICS & COMPOSITIONAL LIE GEOMETRY            */
/* ========================================================================== */
export function mountAmbiguityAndCompositional(container, p14b) {
  if (!container || !p14b) return;
  const amb = p14b.p14_4_ambiguity_forensics;
  const cmp = p14b.p14_5_compositional_lie;

  let activeTab = 'ambig';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Why volunteers hesitate — and how morphological coordinates compose</h3>
          <p class="fig-sub">
            Re-observe 631 hesitant SDSS galaxies through the deeper 4-m Blanco DECaLS mirror to separate true physical transitionals from seeing blur, or test withheld-quadrant compositional generalisation and local Lie brackets.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-ac14="ambig">Human hesitation forensics</button>
          <button class="seg-btn" data-ac14="comp">Compositional quadrants &amp; Lie brackets</button>
        </div>
      </div>

      <div id="p14bPane_ambig" class="stage-panel"></div>
      <div id="p14bPane_comp" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="p14bAmbTakeaway"></div>
    </div>
  `;

  const panes = {
    ambig: container.querySelector('#p14bPane_ambig'),
    comp: container.querySelector('#p14bPane_comp'),
  };
  const takeawayEl = container.querySelector('#p14bAmbTakeaway');

  function updateTakeaway() {
    takeawayEl.innerHTML =
      activeTab === 'ambig'
        ? `When SDSS citizen scientists split near 50/50, <strong>${Number(amb.fractions_pct.true_physical_intermediates).toFixed(1)}%</strong> remain genuinely intermediate even through a 4-m mirror (lenticular S0 transitionals), while <strong>${Number(amb.fractions_pct.seeing_blur_discs).toFixed(1)}%</strong> resolve into faint spiral discs blurred by 2.5-m seeing.`
        : `Linear probes in Core-16 retain <strong>91.6%&ndash;99.9%</strong> of their accuracy on completely withheld physical quadrants, while the local Lie bracket <code>[v_bar, v_tilt]</code> peaks at <strong>${Number(cmp.lie_brackets[0]?.by_inclination_bin?.[2] ?? 0.258).toFixed(2)}</strong> (${cmp.lie_brackets[0]?.edge_to_face_ratio ?? 1.73}&times; face-on) approaching the 90&deg; edge-on limit.`;
  }

  const fr = amb.fractions_pct;
  const mp = amb.mean_lejepa_prob_by_fate;
  const renderPairCard = (c, colVar, kindLbl) => `
    <div style="border:1px solid var(--line);border-radius:8px;padding:8px;">
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:6px;">
        <div>
          <img src="data:image/webp;base64,${c.sdss_webp}" alt="SDSS ${c.oid}" style="width:100%;aspect-ratio:1;border-radius:5px;display:block;background:#0c0f16;" />
          <div style="font-size:9.8px;color:var(--muted);margin-top:2px;">SDSS 2.5m (${c.sdss_feat_pct}%)</div>
        </div>
        <div>
          <img src="data:image/webp;base64,${c.decals_webp}" alt="DECaLS ${c.oid}" style="width:100%;aspect-ratio:1;border-radius:5px;display:block;background:#0c0f16;" />
          <div style="font-size:9.8px;font-weight:600;color:${colVar};margin-top:2px;">4m DECaLS (${c.decals_feat_pct}%)</div>
        </div>
      </div>
      <div style="font-family:var(--mono);font-size:10px;color:var(--ink-body);display:flex;justify-content:space-between;">
        <span>${kindLbl}</span>
        <span>LeJEPA ${c.lejepa_prob_pct}%</span>
      </div>
    </div>
  `;

  panes.ambig.innerHTML = `
    <div style="margin-bottom:14px;">
      <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:6px;flex-wrap:wrap;gap:6px;">
        <strong>Fate of ${amb.n_ambiguous_matched} hesitant SDSS galaxies (30%&ndash;68% votes) under 4.0-m Blanco DECaLS imaging</strong>
        <span style="color:var(--muted);">Mean LeJEPA SDSS disc score: blur discs <strong class="num">${mp.seeing_blur_discs}%</strong> vs. smooths <strong class="num">${mp.noise_fooled_smooths}%</strong></span>
      </div>
      <div style="display:flex;height:14px;border-radius:7px;overflow:hidden;margin-bottom:7px;">
        <div style="width:${fr.true_physical_intermediates}%;background:var(--accent);" title="True physical intermediates: ${Number(fr.true_physical_intermediates).toFixed(1)}%"></div>
        <div style="width:${fr.seeing_blur_discs}%;background:var(--emerald);" title="Seeing-blur hidden spirals: ${Number(fr.seeing_blur_discs).toFixed(1)}%"></div>
        <div style="width:${fr.noise_fooled_smooths}%;background:var(--warm);" title="Noise-fooled smooth ellipticals: ${Number(fr.noise_fooled_smooths).toFixed(1)}%"></div>
      </div>
      <div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:11.3px;color:var(--ink-body);">
        <span><strong style="color:var(--accent);">&bull; ${Number(fr.true_physical_intermediates).toFixed(1)}%</strong> True intermediates (32%&ndash;70% at 4m)</span>
        <span><strong style="color:var(--emerald);">&bull; ${Number(fr.seeing_blur_discs).toFixed(1)}%</strong> Blur-hidden discs (&ge; 70% at 4m)</span>
        <span><strong style="color:var(--warm);">&bull; ${Number(fr.noise_fooled_smooths).toFixed(1)}%</strong> Smooth ellipticals (&le; 32% at 4m)</span>
      </div>
    </div>

    <div class="ap-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:18px;padding-top:10px;border-top:1px solid var(--line);">
      <div>
        <div style="font-size:12px;font-weight:600;color:var(--emerald);margin-bottom:8px;">Seeing-blur victims: hidden spiral arms revealed by 4-m optics</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
          ${(amb.blur_resolved_cards || []).slice(0, 4).map((c) => renderPairCard(c, 'var(--emerald)', 'Blur spiral')).join('')}
        </div>
      </div>
      <div>
        <div style="font-size:12px;font-weight:600;color:var(--accent);margin-bottom:8px;">True physical intermediates: lenticular S0 discs ambiguous in both telescopes</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
          ${(amb.true_intermediate_cards || []).slice(0, 4).map((c) => renderPairCard(c, 'var(--accent)', 'True S0')).join('')}
        </div>
      </div>
    </div>
  `;

  const bins = cmp.inclination_bin_labels || ['Face-on', 'Moderate tilt', 'Near edge-on'];
  const W = 440,
    H = 228,
    pL = 46,
    pR = 20,
    pT = 22,
    pB = 42;
  const pW = W - pL - pR,
    pH = H - pT - pB;
  const xOf = (i) => pL + (i / 2) * pW;
  const yOf = (v) => pT + (1 - Math.min(0.30, Math.max(0, v)) / 0.30) * pH;
  const lieColors = ['var(--warm)', 'var(--accent)', 'var(--emerald)', 'var(--muted)'];

  let svgLie = '';
  [0.0, 0.1, 0.2, 0.3].forEach((v) => {
    svgLie += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
    svgLie += `<text x="${pL - 6}" y="${yOf(v) + 3.5}" font-size="9.5" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
  });
  (cmp.lie_brackets || []).forEach((row, idx) => {
    const col = lieColors[idx % lieColors.length];
    const dash = idx >= 2 ? '4,3' : 'none';
    const pts = row.by_inclination_bin.map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
    svgLie += `<path d="${pts}" fill="none" stroke="${col}" stroke-width="2.4" stroke-dasharray="${dash}"/>`;
    row.by_inclination_bin.forEach((v, i) => {
      svgLie += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="3.4" fill="${col}"><title>${row.pair} @ ${bins[i]}: ${v}</title></circle>`;
    });
  });
  bins.forEach((bl, i) => {
    const anchor = i === 0 ? 'start' : i === 2 ? 'end' : 'middle';
    svgLie += `<text x="${xOf(i)}" y="${H - pB + 16}" font-size="9.5" text-anchor="${anchor}" fill="var(--ink)">${bl.split(' (')[0]}</text>`;
  });
  svgLie += `<text x="${pL + pW / 2}" y="${H - 6}" font-size="9.8" text-anchor="middle" fill="var(--muted)">Disc viewing tilt regime &rarr; 90&deg; projection boundary</text>`;
  svgLie += `<text transform="translate(13, ${pT + pH / 2}) rotate(-90)" font-size="9.5" text-anchor="middle" fill="var(--muted)">Lie bracket ||[v_a, v_b]||</text>`;

  panes.comp.innerHTML = `
    <div class="ap-grid" style="display:grid;grid-template-columns:1.08fr 0.92fr;gap:22px;align-items:start;">
      <div>
        <strong style="font-size:13px;color:var(--ink);display:block;margin-bottom:4px;">Zero-shot generalisation to withheld physical combinations</strong>
        <div style="font-size:11.8px;color:var(--muted);margin-bottom:10px;">
          An entire attribute combination is excluded from linear probe training, then tested out-of-distribution on that exact unseen combination:
        </div>
        ${(cmp.compositional_quadrants || [])
          .map(
            (q) => `
          <div style="margin:9px 0;padding-bottom:8px;border-bottom:1px solid var(--line);">
            <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:2px;">
              <strong style="color:var(--ink);">${q.task}</strong>
              <span class="num" style="font-weight:600;color:var(--emerald);">${q.retention_pct}% retained</span>
            </div>
            <div style="font-size:11px;color:var(--muted);margin-bottom:5px;">${q.withheld_quadrant} (<em>n</em> = ${q.n_test_regime})</div>
            <div style="display:flex;gap:12px;font-family:var(--mono);font-size:10.8px;color:var(--ink-body);flex-wrap:wrap;">
              <span>In-dist: <strong>${q.id_core16_auc}</strong></span>
              <span style="color:var(--accent);">OOD Core-16: <strong>${q.ood_core16_auc}</strong></span>
              <span>Full-384: <strong>${q.ood_full384_auc}</strong></span>
              <span>MLP: <strong>${q.ood_nonlinear_mlp_auc}</strong></span>
            </div>
          </div>`
          )
          .join('')}
      </div>

      <div>
        <strong style="font-size:13px;color:var(--ink);display:block;margin-bottom:4px;">Local vector-field non-commutativity near edge-on tilt</strong>
        <div style="font-size:11.5px;color:var(--muted);margin-bottom:8px;">
          Intrinsic bulge &times; colour fields stay quiet across viewing angles, whereas bar &amp; winding fields surge near 90&deg; edge-on projection:
        </div>
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;margin-bottom:8px;">${svgLie}</svg>
        <div style="display:grid;gap:4px;font-size:11px;">
          ${(cmp.lie_brackets || [])
            .map(
              (r, idx) =>
                `<div style="display:flex;justify-content:space-between;gap:8px;">
                  <span style="color:${lieColors[idx]};font-weight:600;">&bull; ${r.pair.split(' [')[0]}</span>
                  <span class="num" style="color:var(--muted);white-space:nowrap;">mean ${Number(r.mean_overall).toFixed(2)} &middot; 90&deg; peak <strong>${Number(r.by_inclination_bin?.[2] ?? 0).toFixed(2)}</strong></span>
                </div>`
            )
            .join('')}
        </div>
      </div>
    </div>
  `;

  function setTab(t) {
    activeTab = t === 'comp' ? 'comp' : 'ambig';
    container.querySelectorAll('[data-ac14]').forEach((b) => b.classList.toggle('active', b.dataset.ac14 === activeTab));
    panes.ambig.style.display = activeTab === 'ambig' ? 'block' : 'none';
    panes.comp.style.display = activeTab === 'comp' ? 'block' : 'none';
    updateTakeaway();
  }

  container.querySelectorAll('[data-ac14]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.ac14)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'p14b_amb' && action === 'tab') setTab(arg);
  });
  updateTakeaway();
}

/* ========================================================================== */
/* 3. CH 5: OLAH-STYLE FOURIER FEATURE VISUALISATIONS ("WHAT NEURONS DREAM")  */
/* ========================================================================== */
export function mountFourierDreamsExplorer(container, p14c) {
  const concepts = p14c?.p14_8_fourier_dreams?.concepts;
  if (!container || !concepts?.length) return;

  let selIdx = 0;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">What diverse architectures dream of: Fourier activation maximisation</h3>
          <p class="fig-sub">
            Starting from pure 2-D Gaussian Fourier noise with no galaxy pixels, gradient ascent maximises each model&rsquo;s matched physical concept axis alongside its top real SDSS galaxy.
          </p>
        </div>
        <div id="fdChips" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
      </div>
      <div id="fdStage" class="stage-panel"></div>
      <div class="fig-takeaway" id="fdTakeaway"></div>
    </div>
  `;

  const chipsEl = container.querySelector('#fdChips');
  const stageEl = container.querySelector('#fdStage');
  const takeawayEl = container.querySelector('#fdTakeaway');

  function render() {
    const c = concepts[selIdx] || concepts[0];
    chipsEl.innerHTML = concepts
      .map(
        (item, idx) =>
          `<button class="chip fd-chip ${idx === selIdx ? 'active' : ''}" data-fdi="${idx}" style="font-size:11.5px;padding:3.5px 10px;">${item.title.replace(' detector', '')}</button>`
      )
      .join('');
    chipsEl.querySelectorAll('.fd-chip').forEach((b) =>
      b.addEventListener('click', () => {
        selIdx = Number(b.dataset.fdi);
        render();
      })
    );

    const modelOrder = [
      ['c4_lejepa_d4', 'LeJEPA', 'Label-free SSL ViT-S/16'],
      ['c2_moco_d4', 'MoCo-v3', 'Contrastive SSL ViT-S/16'],
      ['diss_cct_v2_lejepa', 'CCT-JEPA', 'Rescued label-free SSL hybrid'],
      ['diss_cvt_v2_lejepa', 'CvT-JEPA', 'Rescued 3-stage SepConv hybrid'],
      ['zoobot_convnext_small', 'Zoobot ConvNeXt-S', 'Supervised on multi-survey GZ'],
      ['diss_resnet50_v1_sup', 'ResNet-50 (v1)', '2024 dissertation GZ2 winner'],
      ['dinov2_vits14', 'DINOv2 ViT-S/14', 'Pretrained on ImageNet photos'],
    ].filter(([mk]) => Boolean(c.dreams?.[mk]));

    stageEl.innerHTML = `
      <div style="display:grid;grid-template-columns:repeat(auto-fit, minmax(128px, 1fr));gap:13px;align-items:start;">
        <div style="padding-right:10px;border-right:1px solid var(--line);">
          <div style="font-size:10.2px;font-weight:700;text-transform:uppercase;letter-spacing:0.07em;color:var(--warm);margin-bottom:6px;">Real SDSS galaxy</div>
          <img src="data:image/webp;base64,${c.real_exemplar.webp}" alt="Real SDSS ${c.real_exemplar.oid}" style="width:100%;aspect-ratio:1;border-radius:8px;border:1.5px solid var(--warm);display:block;background:#0c0f16;margin-bottom:6px;" />
          <div style="font-size:11.6px;font-weight:600;color:var(--ink);">SDSS &hellip;${c.real_exemplar.oid.slice(-7)}</div>
          <div style="font-size:10.6px;color:var(--muted);">${c.unit_tag} &middot; ${c.real_exemplar.vote_pct}% votes</div>
        </div>

        ${modelOrder
          .map(([mk, mTitle, mSub]) => {
            const dr = c.dreams[mk];
            return `
            <div>
              <div style="font-size:10.2px;font-weight:700;text-transform:uppercase;letter-spacing:0.07em;color:var(--muted);margin-bottom:6px;">Fourier dream</div>
              <img src="data:image/webp;base64,${dr.webp}" alt="${mTitle} Fourier dream" style="width:100%;aspect-ratio:1;border-radius:8px;border:1px solid var(--line-strong);display:block;background:#0c0f16;margin-bottom:6px;" />
              <div style="font-size:11.6px;font-weight:600;color:var(--ink);">${mTitle}</div>
              <div style="font-size:10.6px;color:var(--muted);line-height:1.35;">${mSub}</div>
            </div>`;
          })
          .join('')}
      </div>
    `;

    const cleanAxis = c.title.replace(' detector', '').toLowerCase();
    takeawayEl.innerHTML = `Optimising pure Fourier noise along the <strong>${cleanAxis}</strong> axis reconstructs radially coherent astronomical geometry across <strong>LeJEPA</strong>, our rescued <strong>CCT-JEPA</strong> &amp; <strong>CvT-JEPA</strong> hybrids, and supervised <strong>Zoobot / ResNet-50</strong>, whereas terrestrial <strong>DINOv2</strong> synthesises high-frequency ImageNet textures aligned to that same low-rank direction.`;
  }

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'dreams' && action === 'concept') {
      const found = concepts.findIndex((x) => x.key === arg);
      if (found >= 0) {
        selIdx = found;
        render();
      }
    }
  });

  render();
}

/* ========================================================================== */
/* 4. CH 6: GOODFIRE SIDE-BY-SIDE CIRCUIT: SAE FEATURES vs. NATIVE NEURONS    */
/* ========================================================================== */
export function mountSaeVsNativeCircuitComparison(container, p14c) {
  const cases = p14c?.p14_6_sae_vs_native_circuits?.cases;
  if (!container || !cases?.length) return;

  let caseIdx = 0;
  let traceMode = false;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">The same circuit, in dictionary features and in native neurons</h3>
          <p class="fig-sub">
            Hover any feature or neuron group (or any connecting wire) to light up the exact 16&times;16 galaxy patches passing signal along that pathway.
          </p>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <button id="saeTraceBtn" class="chip" style="font-size:11.5px;padding:4px 11px;">Trace patches between groups</button>
        </div>
      </div>

      <div id="saeSideStage" class="stage-panel"></div>

      <div class="fig-takeaway" id="saeTakeaway"></div>
      <div class="fig-footer-bar">
        <span id="saeFootNote">We&rsquo;ve added four galaxy archetypes so you can compare sparse dictionary circuits against native MLP neurons across morphologies.</span>
        <div class="stepper-wrap">
          <button class="step-circle-btn" id="saePrev" aria-label="Previous galaxy circuit">&lsaquo;</button>
          <span id="saeCounter" style="font-family:var(--mono);font-size:11.5px;color:var(--ink);">1 / ${cases.length}</span>
          <button class="step-circle-btn" id="saeNext" aria-label="Next galaxy circuit">&rsaquo;</button>
        </div>
      </div>
    </div>
  `;

  const stageEl = container.querySelector('#saeSideStage');
  const takeawayEl = container.querySelector('#saeTakeaway');
  const counterEl = container.querySelector('#saeCounter');
  const traceBtn = container.querySelector('#saeTraceBtn');

  function renderGraphSvg(sideObj, c, isNative, includeLeftTierRail = false) {
    // When includeLeftTierRail is true (left column), reserve 72px on the left of the SVG so tier labels align 1-to-1 with row Y!
    const railW = includeLeftTierRail ? 74 : 0;
    const gW = 436;
    const W = railW + gW;
    const H = 328;
    const yAnswer = 26;
    const tierYs = [270, 202, 134, 68]; // 0-indexed Blocks 1, 5, 8, 10 -> bottom to top
    const tierRowLabels = ['Block 1', 'Block 5', 'Block 8', 'Block 10'];
    const nodePos = {};

    let railSvg = '';
    if (includeLeftTierRail) {
      railSvg += `<text x="2" y="${yAnswer + 3}" font-size="9.5" font-weight="600" fill="var(--muted)">Answer</text>`;
      tierYs.forEach((cy, ti) => {
        railSvg += `<text x="2" y="${cy + 3}" font-size="9.5" font-weight="500" fill="var(--muted)">${tierRowLabels[ti]}</text>`;
      });
    }

    let boxesHtml = '';
    sideObj.tiers.forEach((tNodes, ti) => {
      const n = tNodes.length;
      const gap = 7;
      const boxW = Math.min(104, (gW - 12 - gap * (n - 1)) / n);
      const totalW = n * boxW + (n - 1) * gap;
      const startX = railW + (gW - totalW) / 2;
      const cy = tierYs[ti];

      tNodes.forEach((nd, gi) => {
        const bx = startX + gi * (boxW + gap);
        const by = cy - 19;
        nodePos[nd.id] = { x: bx + boxW / 2, y: cy, top: by, bot: by + 38, ti, gi };
        const stroke = nd.is_veto ? 'var(--warm)' : 'var(--line-strong)';
        const fill = nd.is_veto ? 'var(--warm-bg)' : 'var(--surface)';
        const [l1, l2] = splitBalancedTwoLines(nd.label, 13);
        boxesHtml += `
          <g class="sae-gnode" data-side="${isNative ? 'native' : 'sae'}" data-ti="${ti}" data-gi="${gi}" data-lbl="${nd.label}" style="cursor:pointer;">
            <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${boxW.toFixed(1)}" height="38" rx="5" fill="${fill}" stroke="${stroke}" stroke-width="${isNative ? '1.35' : '1.1'}"/>
            <text x="${(bx + boxW - 4.5).toFixed(1)}" y="${(by + 9.5).toFixed(1)}" font-size="7.8" text-anchor="end" fill="var(--muted)" font-family="JetBrains Mono, monospace">${nd.count}</text>
            <text x="${(bx + boxW / 2).toFixed(1)}" y="${(by + (l2 ? 18.5 : 23)).toFixed(1)}" font-size="8.7" font-weight="500" text-anchor="middle" fill="var(--ink)">${l1}</text>
            ${l2 ? `<text x="${(bx + boxW / 2).toFixed(1)}" y="${(by + 29.5).toFixed(1)}" font-size="8.6" font-weight="500" text-anchor="middle" fill="var(--ink)">${l2}</text>` : ''}
          </g>`;
      });
    });

    const ansPosX = railW + gW / 2 - 96;
    const ansNegX = railW + gW / 2 + 8;
    boxesHtml += `
      <g>
        <rect x="${ansPosX}" y="${yAnswer - 18}" width="88" height="34" rx="5" fill="var(--surface)" stroke="var(--ink)" stroke-width="1.6"/>
        <text x="${ansPosX + 44}" y="${yAnswer - 3}" font-size="9.5" font-weight="700" text-anchor="middle" fill="var(--ink)">${c.answer_pos.label}</text>
        <text x="${ansPosX + 44}" y="${yAnswer + 10}" font-size="8.6" text-anchor="middle" fill="var(--muted)" font-family="JetBrains Mono, monospace">${c.answer_pos.prob.toFixed(2)}</text>

        <rect x="${ansNegX}" y="${yAnswer - 18}" width="88" height="34" rx="5" fill="var(--surface)" stroke="var(--line-strong)" stroke-width="1.1"/>
        <text x="${ansNegX + 44}" y="${yAnswer - 3}" font-size="9.3" font-weight="500" text-anchor="middle" fill="var(--muted)">${c.answer_neg.label}</text>
        <text x="${ansNegX + 44}" y="${yAnswer + 10}" font-size="8.6" text-anchor="middle" fill="var(--muted)" font-family="JetBrains Mono, monospace">${c.answer_neg.prob.toFixed(2)}</text>
      </g>
    `;

    let wiresHtml = '';
    sideObj.edges.forEach((ed, ei) => {
      const p1 = nodePos[ed.source];
      const p2 = nodePos[ed.target];
      if (!p1 || !p2) return;
      const y1 = p1.top;
      const y2 = p2.bot;
      const midY = (y1 + y2) * 0.5;
      const sw = (0.9 + ed.weight * 2.4).toFixed(2);
      const col = ed.inhibitory ? 'rgba(200, 109, 59, 0.52)' : 'rgba(100, 116, 139, 0.52)';
      wiresHtml += `<path class="sae-gwire" data-side="${isNative ? 'native' : 'sae'}" data-ei="${ei}" d="M${p1.x.toFixed(1)},${y1.toFixed(1)} C${p1.x.toFixed(1)},${midY.toFixed(1)} ${p2.x.toFixed(1)},${midY.toFixed(1)} ${p2.x.toFixed(1)},${y2.toFixed(1)}" fill="none" stroke="${col}" stroke-width="${sw}" style="cursor:pointer;"/>`;
    });

    const topTier = sideObj.tiers[3] || [];
    topTier.forEach((nd) => {
      const p1 = nodePos[nd.id];
      if (!p1) return;
      const dstX = nd.is_veto ? ansNegX + 44 : ansPosX + 44;
      const y1 = p1.top;
      const y2 = yAnswer + 16;
      const midY = (y1 + y2) * 0.5;
      wiresHtml += `<path d="M${p1.x.toFixed(1)},${y1.toFixed(1)} C${p1.x.toFixed(1)},${midY.toFixed(1)} ${dstX},${midY.toFixed(1)} ${dstX},${y2}" fill="none" stroke="${nd.is_veto ? 'rgba(200,109,59,0.5)' : 'rgba(30,77,123,0.65)'}" stroke-width="${nd.is_veto ? '1.4' : '2.3'}"/>`;
    });

    return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${railSvg}${wiresHtml}${boxesHtml}</svg>`;
  }

  function renderPatchOverlaySvg(map16) {
    if (!map16) return '';
    let rects = '';
    for (let r = 0; r < 16; r++) {
      for (let col = 0; col < 16; col++) {
        const v = map16[r]?.[col] ?? 0;
        if (v < 0.24) continue;
        rects += `<rect x="${col * 10}" y="${r * 10}" width="10" height="10" fill="rgba(255, 148, 48, ${(v * 0.62).toFixed(2)})" stroke="rgba(255,235,155,${(v * 0.7).toFixed(2)})" stroke-width="0.6"/>`;
      }
    }
    return rects;
  }

  function render() {
    const c = cases[caseIdx] || cases[0];
    counterEl.textContent = `${caseIdx + 1} / ${cases.length}`;
    traceBtn.classList.toggle('active', traceMode);

    const defaultMap = traceMode ? c.native.patch_maps?.[1]?.[0] : null;
    const defaultLbl = traceMode
      ? `Tracing: ${c.native.tiers?.[1]?.[0]?.label} (16×16 patch attribution)`
      : 'Hover any group box or connecting wire below to highlight its active 16×16 galaxy patches.';

    stageEl.innerHTML = `
      <!-- Top Specimen & Live 16x16 Patch Trace Strip -->
      <div style="display:flex;align-items:center;gap:14px;padding-bottom:12px;margin-bottom:12px;border-bottom:1px solid var(--line);">
        <div style="position:relative;width:82px;height:82px;border-radius:8px;overflow:hidden;border:1.5px solid var(--line-strong);background:#0c0f16;flex-shrink:0;">
          <img src="data:image/webp;base64,${c.webp}" alt="SDSS ${c.oid}" style="width:100%;height:100%;display:block;" />
          <svg id="saePatchOverlay" viewBox="0 0 160 160" style="position:absolute;inset:0;width:100%;height:100%;">${renderPatchOverlaySvg(defaultMap)}</svg>
        </div>
        <div style="min-width:0;">
          <div style="font-size:13.5px;font-weight:600;color:var(--ink);">${c.title} <span style="font-weight:400;font-size:12px;color:var(--muted);">&middot; SDSS &hellip;${c.oid.slice(-7)}</span></div>
          <div id="saeTraceReadout" style="font-size:12px;color:var(--accent);margin-top:3px;">${defaultLbl}</div>
        </div>
      </div>

      <!-- Goodfire 2-Column Side-by-Side Circuit Comparison with Pixel-Exact SVG Left Row Rail -->
      <div style="display:grid;grid-template-columns:1.15fr 1fr;gap:18px;align-items:start;" class="ap-grid">
        <div>
          <div style="font-size:12.5px;margin-bottom:6px;padding-left:64px;">
            <strong style="color:var(--ink);">TopK SAE</strong> <span style="color:var(--muted);">&middot; 1,024 dictionary features (<em>k</em> = 16)</span>
          </div>
          ${renderGraphSvg(c.sae, c, false, true)}
        </div>

        <div>
          <div style="font-size:12.5px;margin-bottom:6px;">
            <strong style="color:var(--ink);">Native ViT</strong> <span style="color:var(--muted);">&middot; LeJEPA raw MLP neurons (zero dictionary)</span>
          </div>
          ${renderGraphSvg(c.native, c, true, false)}
        </div>
      </div>
    `;

    const overlaySvg = stageEl.querySelector('#saePatchOverlay');
    const readoutEl = stageEl.querySelector('#saeTraceReadout');
    const resetHover = () => {
      if (!overlaySvg || !readoutEl) return;
      overlaySvg.innerHTML = renderPatchOverlaySvg(defaultMap);
      readoutEl.textContent = defaultLbl;
    };

    stageEl.querySelectorAll('.sae-gnode').forEach((nd) => {
      nd.addEventListener('mouseenter', () => {
        const side = nd.dataset.side === 'native' ? c.native : c.sae;
        const ti = Number(nd.dataset.ti);
        const gi = Number(nd.dataset.gi);
        const mp = side.patch_maps?.[ti]?.[gi];
        if (mp && overlaySvg) {
          overlaySvg.innerHTML = renderPatchOverlaySvg(mp);
          readoutEl.textContent = `${nd.dataset.side === 'native' ? 'Native MLP neurons' : 'TopK SAE features'}: ${nd.dataset.lbl}`;
        }
      });
      nd.addEventListener('mouseleave', resetHover);
    });

    stageEl.querySelectorAll('.sae-gwire').forEach((wr) => {
      wr.addEventListener('mouseenter', () => {
        const side = wr.dataset.side === 'native' ? c.native : c.sae;
        const ed = side.edges?.[Number(wr.dataset.ei)];
        if (ed?.patch_trace_16x16 && overlaySvg) {
          overlaySvg.innerHTML = renderPatchOverlaySvg(ed.patch_trace_16x16);
          readoutEl.textContent = `Shared patch pathway (${wr.dataset.side === 'native' ? 'Native' : 'SAE'} attribution weight ${ed.weight})`;
        }
      });
      wr.addEventListener('mouseleave', resetHover);
    });

    takeawayEl.innerHTML = `On <strong>${c.title.toLowerCase()}</strong>, raw native MLP neurons trace the same spatial attribution pathway as a 1,024-latent TopK sparse autoencoder (<strong><em>r</em> = ${c.sae_vs_native_spatial_r}</strong> across 16&times;16 patch maps), classifying <strong>${c.answer_pos.label.toLowerCase()} (${c.answer_pos.prob.toFixed(2)})</strong> without needing a learned dictionary.`;
  }

  traceBtn.addEventListener('click', () => {
    traceMode = !traceMode;
    render();
  });
  container.querySelector('#saePrev').addEventListener('click', () => {
    caseIdx = (caseIdx - 1 + cases.length) % cases.length;
    render();
  });
  container.querySelector('#saeNext').addEventListener('click', () => {
    caseIdx = (caseIdx + 1) % cases.length;
    render();
  });
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'saecirc' && action === 'case') {
      const idx = cases.findIndex((x) => x.key === arg);
      if (idx >= 0) {
        caseIdx = idx;
        traceMode = true;
        render();
      }
    }
  });

  render();
}

/* ========================================================================== */
/* 5. CH 7: 12x12 CROSS-LAYER DEPTH WARPING & THREE-CLOCK EMERGENCE           */
/* ========================================================================== */
export function mountCrossLayer12x12AndClocks(container, p14c) {
  if (!container || !p14c) return;
  const xl = p14c.p14_7_cross_layer_12x12;
  const tc = p14c.p14_9_three_clocks;
  if (!xl?.pairs) return;

  let activeTab = 'matrix';
  const pairKeys = Object.keys(xl.pairs);
  let selPair = pairKeys[0];
  let matMode = 'align'; // 'align' | 'inclination' | 'featured_spiral' | 'round_bulge'
  let selCell = [6, 6]; // 0-indexed Block 6 -> Block 6

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">12&times;12 cross-layer depth correspondence &amp; the three clocks of semantic emergence</h3>
          <p class="fig-sub">
            Compare all 144 source-block &times; recipient-block combinations (<code>b0&ndash;b11</code>) across ViT objectives, or track the three clocks of emergence across training epochs.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-xl14="matrix">12&times;12 cross-layer atlas</button>
          <button class="seg-btn" data-xl14="clocks">Three clocks of emergence</button>
        </div>
      </div>

      <div id="p14cPane_matrix" class="stage-panel"></div>
      <div id="p14cPane_clocks" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="p14cTakeaway"></div>
    </div>
  `;

  const panes = {
    matrix: container.querySelector('#p14cPane_matrix'),
    clocks: container.querySelector('#p14cPane_clocks'),
  };
  const takeawayEl = container.querySelector('#p14cTakeaway');

  function updateTakeaway() {
    if (activeTab === 'matrix') {
      const pObj = xl.pairs[selPair];
      const [rs, rt] = selCell;
      if (matMode === 'align') {
        const val = pObj.alignment_12x12_cos[rs][rt];
        const bestLt0 = pObj.best_recipient_layer_1idx[rs] - 1;
        takeawayEl.innerHTML = `In <strong>${pObj.label}</strong>, source block <code>b${rs}</code> aligns most strongly with recipient block <strong><code>b${bestLt0}</code></strong> (selected <code>b${rs}&rarr;b${rt}</code> held-out 16-D cosine = <strong>${val.toFixed(3)}</strong>).`;
      } else {
        const trObj = pObj.transplantation?.[matMode];
        const val = trObj?.matrix_12x12_pct?.[rs]?.[rt] ?? 0;
        takeawayEl.innerHTML = `Transplanting a single rank-1 <strong>${trObj?.label.toLowerCase() ?? matMode}</strong> vector from source <code>b${rs}</code> into recipient <code>b${rt}</code> (${pObj.label}) bridges <strong>${val.toFixed(1)}%</strong> of the downstream donor&ndash;recipient prediction gap.`;
      }
    } else {
      const rows = tc?.three_clocks || [];
      const r15 = rows.find((r) => r.epoch === 1.5) || rows[1] || rows[0];
      const first = rows[0];
      const last = rows[rows.length - 1];
      takeawayEl.innerHTML = `By <strong>Epoch 1.5</strong>, the 16-D subspace already reaches <strong>${((r15?.subspace_overlap_cos ?? 0.93) * 100).toFixed(1)}%</strong> principal-angle overlap with final Epoch 4.0 and transfers at <strong>${r15?.plato_zoobot_auc ?? 0.846} AUC</strong> into supervised Zoobot, while subtle stellar bars keep sharpening across epochs (<strong>${first?.fine_bar_auc ?? 0.539} &rarr; ${last?.fine_bar_auc ?? 0.64}</strong>).`;
    }
  }

  function renderMatrix() {
    const pObj = xl.pairs[selPair];
    const isAlign = matMode === 'align';
    const grid = isAlign ? pObj.alignment_12x12_cos : pObj.transplantation?.[matMode]?.matrix_12x12_pct || pObj.alignment_12x12_cos;

    const cell = 24;
    const padL = 62,
      padT = 24,
      padR = 20,
      padB = 46;
    const W = padL + 12 * cell + padR;
    const H = padT + 12 * cell + padB;

    let s = '';
    for (let ls = 0; ls < 12; ls++) {
      for (let lt = 0; lt < 12; lt++) {
        const v = grid[ls][lt];
        const norm = isAlign ? Math.max(0, Math.min(1, (v - 0.15) / 0.75)) : Math.max(0, Math.min(1, v / 110));
        const r = Math.round(244 - norm * 214);
        const g = Math.round(242 - norm * 165);
        const b = Math.round(236 - norm * 113);
        const isSel = selCell[0] === ls && selCell[1] === lt;
        const isBest = pObj.best_recipient_layer_1idx[ls] - 1 === lt;
        const x = padL + lt * cell;
        const y = padT + ls * cell;
        s += `<rect class="xl12-cell" data-ls="${ls}" data-lt="${lt}" x="${x}" y="${y}" width="${cell - 1.5}" height="${cell - 1.5}" rx="3" fill="rgb(${r},${g},${b})" stroke="${isSel ? 'var(--warm)' : isBest && isAlign ? 'var(--accent)' : 'none'}" stroke-width="${isSel ? '2.2' : '1.3'}" style="cursor:pointer;"><title>Source b${ls} → Recipient b${lt}: ${isAlign ? v.toFixed(3) : v.toFixed(1) + '%'}</title></rect>`;
        if (isBest && isAlign) {
          s += `<circle cx="${x + (cell - 1.5) / 2}" cy="${y + (cell - 1.5) / 2}" r="2.3" fill="${norm > 0.55 ? '#ffffff' : '#1e4d7b'}" pointer-events="none"/>`;
        }
      }
      s += `<text x="${padL - 7}" y="${padT + ls * cell + 15}" font-size="9.6" text-anchor="end" fill="var(--muted)" font-family="JetBrains Mono, monospace">b${ls}</text>`;
      s += `<text x="${padL + ls * cell + 11}" y="${padT + 12 * cell + 15}" font-size="9.6" text-anchor="middle" fill="var(--muted)" font-family="JetBrains Mono, monospace">b${ls}</text>`;
    }
    s += `<text x="${padL + 6 * cell}" y="${H - 8}" font-size="10.2" font-weight="600" text-anchor="middle" fill="var(--ink)">Recipient transformer block (${pObj.label.split(' → ')[1]})</text>`;
    s += `<text transform="translate(14, ${padT + 6 * cell}) rotate(-90)" font-size="10.2" font-weight="600" text-anchor="middle" fill="var(--ink)">Source block (${pObj.label.split(' → ')[0]})</text>`;

    const [rs, rt] = selCell;
    const selVal = grid[rs][rt];

    panes.matrix.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          ${pairKeys
            .map(
              (pk) =>
                `<button class="chip xl-pchip ${pk === selPair ? 'active' : ''}" data-xpk="${pk}" style="font-size:11.5px;padding:3.5px 10px;">${xl.pairs[pk].label}</button>`
            )
            .join('')}
        </div>
        <div class="seg-group">
          <button class="seg-btn ${matMode === 'align' ? 'active' : ''}" data-xmm="align">16-D subspace cosine</button>
          <button class="seg-btn ${matMode === 'inclination' ? 'active' : ''}" data-xmm="inclination">Transplant: tilt</button>
          <button class="seg-btn ${matMode === 'featured_spiral' ? 'active' : ''}" data-xmm="featured_spiral">Transplant: spiral</button>
          <button class="seg-btn ${matMode === 'round_bulge' ? 'active' : ''}" data-xmm="round_bulge">Transplant: round</button>
        </div>
      </div>

      <div class="ap-grid" style="display:grid;grid-template-columns:390px 1fr;gap:24px;align-items:center;">
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:390px;height:auto;display:block;">${s}</svg>

        <div style="font-size:12.8px;line-height:1.6;color:var(--ink-body);">
          <div style="font-family:var(--mono);font-size:11.5px;color:var(--accent);font-weight:700;margin-bottom:4px;">
            Selected cell &middot; Source Block b${rs} &rarr; Recipient Block b${rt}
          </div>
          <div style="font-size:22px;font-family:var(--serif);color:var(--ink);margin-bottom:8px;">
            ${isAlign ? `${selVal.toFixed(3)} held-out 16-D cosine` : `${selVal.toFixed(1)}% of donor–recipient gap bridged`}
          </div>
          <p style="margin:0 0 10px;color:var(--muted);font-size:12.3px;">
            ${
              selPair.includes('c3_mae_d4') || selPair.includes('c1_ijepa_d4')
                ? 'Follow the best-matching recipient block dots down each row: whereas first-layer patch projections (b0) share high generic filter overlap across every ViT, masked encoders stall mid-network (b4 in I-JEPA, b6 in MAE) and bend backward toward b3 at the end (b10–b11) where final weights specialise for local patch prediction.'
                : 'Follow the best-matching recipient block dots down each row: between view-invariant LeJEPA and contrastive MoCo-v3, best-matching recipient depth advances monotonically from b2 all the way to b11 (b11→b11 cosine 0.683), confirming that both objectives refine the 16-D core across full depth.'
            }
          </p>
          <div style="font-size:11.5px;color:var(--muted);padding-top:8px;border-top:1px solid var(--line);">
            Dots mark the best-matching recipient block &ell;<sub>t</sub><sup>*</sup>(&ell;<sub>s</sub>) for each source row (0-indexed <code>b0&ndash;b11</code>). Click any cell in the 12&times;12 grid to inspect its score.
          </div>
        </div>
      </div>
    `;

    panes.matrix.querySelectorAll('.xl-pchip').forEach((b) =>
      b.addEventListener('click', () => {
        selPair = b.dataset.xpk;
        renderMatrix();
        updateTakeaway();
      })
    );
    panes.matrix.querySelectorAll('[data-xmm]').forEach((b) =>
      b.addEventListener('click', () => {
        matMode = b.dataset.xmm;
        renderMatrix();
        updateTakeaway();
      })
    );
    panes.matrix.querySelectorAll('.xl12-cell').forEach((cellEl) =>
      cellEl.addEventListener('click', () => {
        selCell = [Number(cellEl.dataset.ls), Number(cellEl.dataset.lt)];
        renderMatrix();
        updateTakeaway();
      })
    );
  }

  function renderClocks() {
    const rows = tc?.three_clocks || [];
    if (!rows.length) return;
    const W = 840,
      H = 268,
      pL = 54,
      pR = 30,
      pT = 32,
      pB = 46;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (ep) => pL + ((ep - 0.5) / 3.5) * pW;
    const yOf = (v) => pT + (1 - Math.max(0, Math.min(1, (v - 0.5) / 0.5))) * pH;

    const series = [
      ['16-D subspace overlap (Clock 1)', '#1e4d7b', (r) => r.subspace_overlap_cos, 'none', 54],
      ['Zero-label → Zoobot AUC (Clock 2)', '#186a46', (r) => r.plato_zoobot_auc, 'none', 252],
      ['Frozen ep0.5 probe + Procrustes', '#8b5fbf', (r) => r.frozen_ep05_aligned_auc, '5,3', 462],
      ['Fine stellar bar AUC (Clock 3)', '#c86d3b', (r) => r.fine_bar_auc, '2,2', 648],
    ];

    let s = '';
    series.forEach(([lbl, col, , , lx]) => {
      s += `<circle cx="${lx}" cy="14" r="3.5" fill="${col}"/><text x="${lx + 7}" y="17.5" font-size="9.6" fill="var(--muted)">${lbl}</text>`;
    });

    [0.5, 0.65, 0.8, 0.95].forEach((v) => {
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 8}" y="${yOf(v) + 3.5}" font-size="10" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    });

    series.forEach(([lbl, col, fn, dash]) => {
      const d = rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.epoch).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(' ');
      s += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.4" stroke-dasharray="${dash}"/>`;
      rows.forEach((r) => {
        s += `<circle cx="${xOf(r.epoch)}" cy="${yOf(fn(r))}" r="3.4" fill="${col}"><title>${lbl} @ ${r.epoch} ep: ${fn(r)}</title></circle>`;
      });
    });

    rows.forEach((r) => {
      s += `<text x="${xOf(r.epoch)}" y="${H - pB + 17}" font-size="10" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${r.epoch.toFixed(1)}ep</text>`;
    });
    s += `<text x="${pL + pW / 2}" y="${H - 7}" font-size="10.5" text-anchor="middle" fill="var(--muted)">Pretraining checkpoints across 809,620 galaxies</text>`;
    s += `<text transform="translate(15, ${pT + pH / 2}) rotate(-90)" font-size="10.2" text-anchor="middle" fill="var(--muted)">Cosine overlap / ROC AUC</text>`;

    const d1Segs = tc?.d1_12ep_live_segments || [];
    panes.clocks.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;margin-bottom:8px;">${s}</svg>
      ${
        d1Segs.length >= 2
          ? `<div style="padding-top:10px;border-top:1px solid var(--line);font-size:11.8px;color:var(--muted);display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;">
              <span><strong>12-epoch scaling trajectory (Epoch ${d1Segs[d1Segs.length - 1].epoch}):</strong> featured AUC <strong class="num" style="color:var(--ink);">${d1Segs[d1Segs.length - 1].featured_auc}</strong> &middot; 30-task median AUC <strong class="num" style="color:var(--ink);">${d1Segs[d1Segs.length - 1].median_binary_auc}</strong></span>
              <span>Frozen Epoch-0.5 readout stays accurate through Epoch 4.0 once rotated via unlabelled Procrustes</span>
            </div>`
          : `<div style="font-size:11.5px;color:var(--muted);padding-top:6px;">Notice how the dashed violet curve (a linear probe frozen at Epoch 0.5 and transported purely via unlabelled 16-D Procrustes) tracks freshly trained probes almost identically through Epoch 4.0.</div>`
      }
    `;
  }

  function setTab(t) {
    activeTab = t === 'clocks' ? 'clocks' : 'matrix';
    container.querySelectorAll('[data-xl14]').forEach((b) => b.classList.toggle('active', b.dataset.xl14 === activeTab));
    panes.matrix.style.display = activeTab === 'matrix' ? 'block' : 'none';
    panes.clocks.style.display = activeTab === 'clocks' ? 'block' : 'none';
    updateTakeaway();
  }

  container.querySelectorAll('[data-xl14]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.xl14)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target !== 'p14c_xl') return;
    if (action === 'tab') setTab(arg);
    if (action === 'pair') {
      setTab('matrix');
      if (xl.pairs[arg]) {
        selPair = arg;
        renderMatrix();
        updateTakeaway();
      }
    }
  });

  renderMatrix();
  renderClocks();
  updateTakeaway();
}

/* ========================================================================== */
/* 6. CH 8: SDSS DR16 / MPA-JHU FIBRE SPECTROSCOPY GROUNDING                  */
/* ========================================================================== */
export function mountSpectroscopicAstrophysics(container, p14b) {
  const sp = p14b?.p14_3_spectroscopy;
  if (!container || !sp?.targets?.length) return;

  let selModel = 'c4_lejepa_d4';
  const availSpecModels = sp.targets?.[0]?.models || {};
  const modelList = [
    ['c4_lejepa_d4', 'LeJEPA'],
    ['c2_moco_d4', 'MoCo-v3'],
    ['diss_cct_v2_lejepa', 'CCT-JEPA'],
    ['diss_cvt_v2_lejepa', 'CvT-JEPA'],
    ['zoobot_convnext_small', 'Zoobot ConvNeXt-S'],
    ['zoobot_maxvit_small', 'Zoobot MaxViT-S'],
    ['diss_resnet50_v1_sup', 'ResNet-50 (v1 Sup)'],
    ['diss_mobilenetv3_v1_sup', 'MobileNetV3-L (v1)'],
    ['diss_cct_v1_sup', 'CCT (v1 Sup)'],
    ['diss_cvt_v1_sup', 'CvT (v1 Sup)'],
    ['dinov2_vits14', 'DINOv2 ViT-S/14'],
    ['diss_resnet50_imgnet', 'ResNet-50 (ImageNet)'],
    ['c1_ijepa_d4', 'I-JEPA'],
    ['c3_mae_d4', 'MAE'],
  ].filter(([mk]) => Boolean(availSpecModels[mk]));

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Predicting fibre spectroscopy from three-colour images alone</h3>
          <p class="fig-sub">
            Crossmatched against ${sp.n_matched_total.toLocaleString()} SDSS DR16 &amp; MPA-JHU fibre spectra &mdash; comparing 6-feature calibrated optical photometry against the label-free 16-D core and full embeddings.
          </p>
        </div>
        <div id="sp14Models" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
      </div>

      <div id="sp14Stage" class="stage-panel"></div>
      <div class="fig-takeaway" id="sp14Takeaway"></div>
    </div>
  `;

  const mBar = container.querySelector('#sp14Models');
  const stageEl = container.querySelector('#sp14Stage');
  const takeawayEl = container.querySelector('#sp14Takeaway');

  function render() {
    mBar.innerHTML = modelList
      .map(
        ([mk, mlbl]) =>
          `<button class="chip sp14-mchip ${mk === selModel ? 'active' : ''}" data-spmk="${mk}" style="font-size:11.5px;padding:3.5px 10px;">${mlbl}</button>`
      )
      .join('');
    mBar.querySelectorAll('.sp14-mchip').forEach((b) =>
      b.addEventListener('click', () => {
        selModel = b.dataset.spmk;
        render();
      })
    );

    const mLabel = modelList.find((x) => x[0] === selModel)?.[1] || 'LeJEPA';

    stageEl.innerHTML = `
      <div style="display:grid;gap:11px;">
        ${sp.targets
          .map((t) => {
            const ms = t.models[selModel] || t.models.c4_lejepa_d4;
            const pVal = t.phot_baseline;
            const cVal = ms.core16_r2;
            const fVal = ms.full_r2;
            const metricHtml = t.metric === 'R²' ? '<em>R</em><sup>2</sup>' : t.metric;
            const isSps = t.key === 'ssfr' || t.key === 'sfr';
            const typeBadge = isSps
              ? `<span style="font-size:9.8px;padding:1px 6px;border-radius:999px;background:var(--stage);color:var(--muted);margin-left:6px;font-weight:500;">SPS model fit</span>`
              : `<span style="font-size:9.8px;padding:1px 6px;border-radius:999px;background:var(--emerald-bg);color:var(--emerald);margin-left:6px;font-weight:600;">Direct spectrum</span>`;
            return `
            <div style="display:grid;grid-template-columns:275px 1fr 270px;gap:14px;align-items:center;padding:7px 0;border-bottom:1px solid var(--line);" class="ap-grid">
              <div>
                <div style="font-size:13px;font-weight:600;color:var(--ink);">${formatSpecTitleHtml(t.label)}${typeBadge}</div>
                <div style="font-size:11px;color:var(--muted);">${t.desc} (<em>n</em>&nbsp;=&nbsp;${t.n_test})</div>
              </div>
              <div style="position:relative;height:22px;display:flex;align-items:center;">
                <div style="width:100%;height:8px;background:var(--stage);border-radius:4px;position:relative;">
                  <div style="position:absolute;left:0;top:0;height:100%;width:${Math.min(100, fVal * 100).toFixed(1)}%;background:rgba(30,77,123,0.28);border-radius:4px;"></div>
                  <div style="position:absolute;left:0;top:0;height:100%;width:${Math.min(100, cVal * 100).toFixed(1)}%;background:var(--accent);border-radius:4px;"></div>
                  <span title="6-feature photometry baseline: ${pVal}" style="position:absolute;left:${Math.min(99, pVal * 100).toFixed(1)}%;top:-4px;width:2.5px;height:16px;background:var(--warm);border-radius:1px;"></span>
                </div>
              </div>
              <div style="font-family:var(--mono);font-size:11px;text-align:right;color:var(--ink-body);white-space:nowrap;">
                <span style="color:var(--warm);">Phot ${pVal.toFixed(3)}</span> &middot;
                <span style="color:var(--accent);font-weight:600;">16D ${cVal.toFixed(3)}</span> &middot;
                <strong>Full ${fVal.toFixed(3)}</strong> <span style="color:var(--muted);">${metricHtml}</span>
              </div>
            </div>`;
          })
          .join('')}
      </div>
      <div style="margin-top:10px;font-size:11.5px;color:var(--muted);display:flex;gap:18px;flex-wrap:wrap;">
        <span><strong style="color:var(--warm);">|</strong> Terracotta tick: 6-feature calibrated photometry (<em>g, r, i, g&minus;i, R<sub>petro</sub>, b/a</em>)</span>
        <span><strong style="color:var(--accent);">&blacksquare;</strong> Solid blue: 16-D core alone</span>
        <span><strong style="opacity:0.55;color:var(--accent);">&blacksquare;</strong> Pale blue extension: Full embedding (Core + Residual)</span>
      </div>
    `;

    const vd = sp.targets.find((x) => x.key === 'veldisp')?.models[selModel];
    const d4 = sp.targets.find((x) => x.key === 'd4000')?.models[selModel];
    const agn = sp.targets.find((x) => x.key === 'bpt_agn')?.models[selModel];
    takeawayEl.innerHTML = `From uncalibrated three-colour cutouts alone, <strong>${mLabel}</strong> recovers central stellar velocity dispersion &sigma;<sub>v</sub> at <strong><em>R</em><sup>2</sup> = ${vd?.full_r2 ?? 0.745}</strong> (Core-16: ${vd?.core16_r2 ?? 0.653}), 4000 &Aring; stellar-age break at <strong><em>R</em><sup>2</sup> = ${d4?.full_r2 ?? 0.782}</strong>, and BPT optical AGN activity at <strong>${agn?.full_r2 ?? 0.885} AUC</strong>.`;
  }

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'spec14' && action === 'model') {
      if (modelList.some((x) => x[0] === arg)) {
        selModel = arg;
        render();
      }
    }
  });

  render();
}
