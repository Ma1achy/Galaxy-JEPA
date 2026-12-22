/**
 * ExtendedProgrammeFigures.js
 * Paper-first Goodfire/Distill interactive research studios for the unified Galaxy-JEPA essay:
 *   1. mountClassicalAndCompressionExplorer (Ch 2: 10 classical & Morlet wavelet scattering baselines,
 *      task-specific minimum sufficient ranks k_95%, and 8-band dual-penalty tomography + CCA)
 *   2. mountObservableDimensionalityExplorer (Ch 4: 26-param neural-free radiative Fisher law across
 *      5 surveys, non-neural FITS Petrosian polar harmonics, O(2) spin multiplicities & spiral chirality,
 *      Marchenko–Pastur noise-debiased catalogue bounds, and asymmetric (k_A, k_B) Stiefel mechanics)
 *   3. mountWhiteningTheoryAndSaeCrucible (Ch 5: continuous partial whitening alpha in [0, 1] across all
 *      9 architectures with zero-parameter theoretical curves r = 0.982, 2-D synthetic phase diagram,
 *      and the alpha = 1 whitened TopK SAE crucible + statistical/semantic/causal triad)
 *   4. mountJacobianAndFrankensteinExplorer (Ch 7: zero-shot Frankenstein stitched networks & 3-stage
 *      alternating sandwiches, identity-subtracted residual-update JVP Jacobians, and developmental k_95%)
 *   5. mountMangaAndInferenceExplorer (Ch 8: 18-feature nonlinear GBDT/MLP spectroscopy baselines,
 *      SDSS-IV DR17 MaNGA spatially resolved IFU patch tokens + Doppler sign physical negative control,
 *      3-D comoving Sigma_5 environment, and real-galaxy k-NN Haufe walk validation + rare discovery)
 *   6. mountMinimalNetworksAndSymExplorer (Ch 10: architecture compression Pareto frontier, 42K/212K
 *      zero-label Consensus-SSL-5 vs Consensus-All-9 students, 2D-RoPE + starlight-flux foreground
 *      pooling, dense d = 2..32 hard output bottlenecks & SIGReg folding trap, intermediate cuts,
 *      theory-derived equivariant Sym-LeJEPA, and 4 retrained observational universes)
 */

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function fmtHtmlMath(s) {
  return esc(s)
    .replace(/σ_v/g, '&sigma;<sub>v</sub>')
    .replace(/σ_\*/g, '&sigma;<sub>*</sub>')
    .replace(/σ_1Re/g, '&sigma;<sub>1R<sub>e</sub></sub>')
    .replace(/D_n\(4000\)/g, '<em>D<sub>n</sub></em>(4000)')
    .replace(/\(B\/T\)_r/g, '(<em>B/T</em>)<sub>r</sub>')
    .replace(/\(B\/T\)r/g, '(<em>B/T</em>)<sub>r</sub>')
    .replace(/R_e/g, '<em>R<sub>e</sub></em>')
    .replace(/R_p/g, '<em>R<sub>p</sub></em>')
    .replace(/Hα/g, 'H&alpha;')
    .replace(/τ_V/g, '&tau;<sub>V</sub>')
    .replace(/M\*/g, '<em>M</em><sub>*</sub>')
    .replace(/R²/g, '<em>R</em><sup>2</sup>');
}

/* ========================================================================== */
/* 1. CH 2: CLASSICAL & WAVELET SCATTERING vs TASK-SPECIFIC SUFFICIENT RANKS  */
/* ========================================================================== */
export function mountClassicalAndCompressionExplorer(container, extA) {
  if (!container || !extA) return;
  const a2 = extA.a2_frozen_compression;
  const a3 = extA.a3_classical_and_scattering;
  const a4 = extA.a4_spectral_tomography;

  let activeTab = 'scattering';
  let baseMetric = 'median_30task_auc';
  let compTask = 'pca_median_auc';

  const metricSpecs = [
    ['median_30task_auc', '30-task GZ2 median (AUC)', 0.5, 0.88],
    ['bar_auc', 'Stellar bar (phase-coherent, AUC)', 0.48, 0.90],
    ['winding_tight_auc', 'Spiral winding tightness (AUC)', 0.45, 0.78],
    ['dustlane_auc', 'Edge-on dust lane (AUC)', 0.44, 0.78],
    ['plato_to_zoobot_median_auc', 'Zero-label Plato transfer to Zoobot (AUC)', 0.50, 0.88],
    ['simard_bt_r2', 'Simard radiative (B/T)_r (R²)', 0.15, 0.86],
  ];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Classical astronomy &amp; wavelet scattering baselines vs. task-specific sufficient rank</h3>
          <p class="fig-sub">
            Benchmarking ten non-learned astronomical, harmonic, shapelet, and 2-D Morlet wavelet scattering descriptors against frozen neural geometry on identical FITS cutouts &mdash; alongside minimum sufficient rank <em>k</em><sub>95%</sub>(<em>t</em>) and dual-penalty 8-band tomography.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-exta="scattering">10 non-neural baselines</button>
          <button class="seg-btn" data-exta="ranks">Sufficient rank <em>k</em><sub>95%</sub>(<em>t</em>)</button>
          <button class="seg-btn" data-exta="dual_tomo">8-band conditional &Delta;<em>R</em>&sup2; &amp; CCA</button>
        </div>
      </div>

      <div id="extAPane_scattering" class="stage-panel"></div>
      <div id="extAPane_ranks" class="stage-panel" style="display:none;"></div>
      <div id="extAPane_dual_tomo" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="extATakeaway"></div>
    </div>
  `;

  const panes = {
    scattering: container.querySelector('#extAPane_scattering'),
    ranks: container.querySelector('#extAPane_ranks'),
    dual_tomo: container.querySelector('#extAPane_dual_tomo'),
  };
  const takeawayEl = container.querySelector('#extATakeaway');

  function updateTakeaway() {
    if (activeTab === 'scattering') {
      const ws = (a3?.baselines || []).find((b) => b.key === 'wavelet_scattering');
      const le16 = (a3?.baselines || []).find((b) => b.key === 'lejepa_core16');
      const leF = (a3?.baselines || []).find((b) => b.key === 'lejepa_full384');
      takeawayEl.innerHTML = `2-D Morlet wavelet scattering (<em>S</em><sub>0</sub>&nbsp;+&nbsp;<em>S</em><sub>1</sub>&nbsp;+&nbsp;<em>S</em><sub>2</sub>) is the strongest non-learned baseline (<strong>${ws?.median_30task_auc.toFixed(3)}</strong> median AUC), yet falls well behind label-free LeJEPA Core-16 (<strong>${le16?.median_30task_auc.toFixed(3)}</strong>) and Full-384 (<strong>${leF?.median_30task_auc.toFixed(3)}</strong>) on phase-coherent stellar bars (<strong>${ws?.bar_auc.toFixed(3)} vs. ${leF?.bar_auc.toFixed(3)}</strong>) and zero-label Plato alignment (<strong>${ws?.plato_to_zoobot_median_auc.toFixed(3)} vs. ${le16?.plato_to_zoobot_median_auc.toFixed(3)}</strong>).`;
    } else if (activeTab === 'ranks') {
      takeawayEl.innerHTML = `Core-16 is not a one-size-fits-all ceiling: broad disc inclination (<em>k</em><sub>95%</sub>&nbsp;=&nbsp;<strong>8</strong>), spiral presence (<strong>8</strong>), <em>D<sub>n</sub></em>(4000) age (<strong>8</strong>), and the 30-task median (<strong>16</strong>, 96.2% retained) compress into &le;16 axes, whereas resonance rings require <strong>32</strong>, Simard (<em>B/T</em>)<sub><em>r</em></sub> requires <strong>48</strong>, tidal mergers require <strong>96</strong>, and stellar bars gain up to <strong>256</strong> dimensions.`;
    } else {
      takeawayEl.innerHTML = `Separately regularised dual-penalty Ridge confirms statistically significant residual gains beyond Core-16 on (<em>B/T</em>)<sub><em>r</em></sub> (<strong>+&Delta;<em>R</em>&sup2; = 0.104</strong>), stellar mass (<strong>+0.094</strong>), and virial &sigma;<sub><em>v</em></sub> (<strong>+0.051</strong>), while cross-model CCA shows intermediate <code>PCs 17&ndash;64</code> encode shared fine astrophysics (<strong>0.566</strong> LeJEPA&ndash;MoCo CCA; <strong>0.000</strong> PSF seeing contamination).`;
    }
  }

  function renderScattering() {
    const rows = a3?.baselines || [];
    const mSpec = metricSpecs.find((m) => m[0] === baseMetric) || metricSpecs[0];
    const [, mLabel, lo, hi] = mSpec;

    panes.scattering.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:14px;">
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          ${metricSpecs
            .map(
              ([mk, mlbl]) =>
                `<button class="chip exta-mchip ${mk === baseMetric ? 'active' : ''}" data-amk="${mk}" style="font-size:11.3px;padding:3.5px 9px;">${fmtHtmlMath(mlbl)}</button>`
            )
            .join('')}
        </div>
        <span style="font-size:11.5px;color:var(--muted);">Identical FITS split (<em>n</em> = ${a3?.n_discovery_fits} fit / ${a3?.n_eval_fits} locked test)</span>
      </div>

      <div style="display:grid;gap:7px;">
        ${rows
          .map((r) => {
            const val = Number(r[baseMetric] ?? 0);
            const isNeural = r.key.startsWith('lejepa') || r.key.startsWith('zoobot');
            const isScat = r.key === 'wavelet_scattering';
            const col = r.key === 'lejepa_core16' || r.key === 'lejepa_full384'
              ? 'var(--accent)'
              : r.key === 'zoobot_convnext_s'
                ? 'var(--emerald)'
                : isScat
                  ? 'var(--warm)'
                  : 'var(--subtle)';
            const pct = Math.max(2, Math.min(100, ((val - lo) / Math.max(0.05, hi - lo)) * 100));
            return `
            <div style="display:grid;grid-template-columns:285px 1fr 185px;gap:12px;align-items:center;padding:5px 0;border-bottom:1px solid var(--line);" class="ap-grid">
              <div style="font-size:12.3px;font-weight:${isNeural || isScat ? '600' : '400'};color:${isNeural ? 'var(--ink)' : 'var(--ink-body)'};">
                ${esc(r.label)}
              </div>
              <div style="height:8px;background:var(--stage);border-radius:4px;overflow:hidden;">
                <div style="width:${pct.toFixed(1)}%;height:100%;background:${col};border-radius:4px;"></div>
              </div>
              <div style="font-family:var(--mono);font-size:11px;text-align:right;color:var(--ink-body);">
                <strong style="color:${isNeural || isScat ? 'var(--ink)' : 'var(--muted)'};">${val.toFixed(3)}</strong>
                <span style="color:var(--muted);">&middot; ${r.dim}D &middot; PR ${r.participation_ratio.toFixed(1)}</span>
              </div>
            </div>`;
          })
          .join('')}
      </div>
      <div style="margin-top:9px;font-size:11.3px;color:var(--muted);">
        Selected metric: <strong>${fmtHtmlMath(mLabel)}</strong> &middot; Terracotta highlights 2-D Morlet wavelet scattering (zero learned weights); blue highlights label-free LeJEPA; green highlights human-supervised Zoobot.
      </div>
    `;

    panes.scattering.querySelectorAll('.exta-mchip').forEach((b) =>
      b.addEventListener('click', () => {
        baseMetric = b.dataset.amk;
        renderScattering();
      })
    );
  }

  function renderRanks() {
    const curves = a2?.lejepa_compression_curves || [];
    const ranksTbl = a2?.task_minimum_sufficient_ranks || [];
    if (!curves.length) return;

    const W = 500,
      H = 264,
      pL = 52,
      pR = 20,
      pT = 24,
      pB = 44;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (k) => pL + (Math.log2(Math.max(1, k)) / Math.log2(384)) * pW;
    const vals = curves.map((c) => Number(c[compTask] ?? 0.5));
    const yMin = Math.max(0.0, Math.min(...vals) - 0.04);
    const yMax = Math.min(1.0, Math.max(...vals) + 0.03);
    const yOf = (v) => pT + (1 - (v - yMin) / Math.max(0.08, yMax - yMin)) * pH;

    let s = `<rect x="${xOf(8)}" y="${pT}" width="${xOf(16) - xOf(8)}" height="${pH}" rx="3" fill="var(--accent-bg)"/>`;
    for (let ti = 0; ti <= 4; ti++) {
      const v = yMin + (ti / 4) * (yMax - yMin);
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 7}" y="${yOf(v) + 3.5}" font-size="9.8" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    }
    const dMain = curves.map((c, i) => `${i === 0 ? 'M' : 'L'}${xOf(c.k).toFixed(1)},${yOf(Number(c[compTask] ?? 0.5)).toFixed(1)}`).join(' ');
    s += `<path d="${dMain}" fill="none" stroke="var(--accent)" stroke-width="2.7"/>`;
    if (compTask === 'pca_median_auc') {
      const dRnd = curves.map((c, i) => `${i === 0 ? 'M' : 'L'}${xOf(c.k).toFixed(1)},${yOf(c.random_ortho_median_auc).toFixed(1)}`).join(' ');
      const gpaPts = curves.filter((c) => typeof c.consensus_gpa_median_auc === 'number');
      const dGpa = gpaPts.map((c, i) => `${i === 0 ? 'M' : 'L'}${xOf(c.k).toFixed(1)},${yOf(c.consensus_gpa_median_auc).toFixed(1)}`).join(' ');
      s += `<path d="${dRnd}" fill="none" stroke="var(--subtle)" stroke-width="1.8" stroke-dasharray="4,3"/>`;
      s += `<path d="${dGpa}" fill="none" stroke="var(--emerald)" stroke-width="2.2"/>`;
    }
    curves.forEach((c) => {
      const v = Number(c[compTask] ?? 0.5);
      s += `<circle cx="${xOf(c.k)}" cy="${yOf(v)}" r="3.3" fill="var(--accent)"><title>k=${c.k}: ${v.toFixed(4)}</title></circle>`;
    });
    [1, 2, 4, 8, 16, 32, 64, 128, 384].forEach((k) => {
      s += `<text x="${xOf(k)}" y="${H - pB + 16}" font-size="9.6" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${k}</text>`;
    });
    s += `<text x="${pL + pW / 2}" y="${H - 6}" font-size="10.2" text-anchor="middle" fill="var(--muted)">Compressed subspace rank k (log₂ scale; shaded: 8&ndash;16D)</text>`;

    panes.ranks.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:0.96fr 1.04fr;gap:22px;align-items:start;">
        <div>
          <div style="font-size:12px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Frozen compression trajectory (click any task on the right to plot)
          </div>
          <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;"></svg>
          <div style="font-size:11.2px;color:var(--muted);margin-top:4px;">
            ${compTask === 'pca_median_auc' ? 'Solid blue: PCA truncation &middot; Green: 9-model consensus GPA basis &middot; Dashed grey: random orthogonal projection.' : 'Click "30-task Galaxy Zoo 2 median" to overlay PCA, 9-model consensus GPA, and random projections.'}
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="display:flex;justify-content:space-between;font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
            <span>Task / Physical Target</span>
            <span>k=16 &rarr; Full &middot; k<sub>95%</sub></span>
          </div>
          <div style="display:grid;gap:5px;">
            ${ranksTbl
              .map((t) => {
                const isSel = t.metric_key === compTask;
                const needsMore = t.k_95pct > 16;
                return `
                <button class="rk-task-row" data-rtk="${t.metric_key}" style="display:flex;justify-content:space-between;align-items:center;padding:5.5px 8px;border-radius:6px;border:${isSel ? '1.5px solid var(--accent)' : '1px solid var(--line)'};background:${isSel ? 'var(--accent-bg)' : 'transparent'};cursor:pointer;font-family:var(--sans);text-align:left;">
                  <span style="font-size:11.8px;font-weight:${isSel ? '600' : '500'};color:var(--ink);">${fmtHtmlMath(t.label)}</span>
                  <span style="font-family:var(--mono);font-size:10.8px;color:var(--ink-body);white-space:nowrap;">
                    ${t.val_k16.toFixed(3)}&rarr;${t.val_full384.toFixed(3)} &middot;
                    <strong style="color:${needsMore ? 'var(--warm)' : 'var(--emerald)'};">k<sub>95</sub>=${t.k_95pct}</strong>
                  </span>
                </button>`;
              })
              .join('')}
          </div>
        </div>
      </div>
    `;
    panes.ranks.querySelector('svg').innerHTML = s;
    panes.ranks.querySelectorAll('.rk-task-row').forEach((b) =>
      b.addEventListener('click', () => {
        compTask = b.dataset.rtk;
        renderRanks();
      })
    );
  }

  function renderDualTomo() {
    const dp = a4?.dual_penalty_conditional_ridge || [];
    const cca = a4?.cross_model_band_cca || [];

    panes.dual_tomo.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1.1fr 0.9fr;gap:24px;align-items:start;">
        <div>
          <div style="font-size:12.5px;font-weight:600;color:var(--ink);margin-bottom:8px;">
            Dual-penalty nested-CV Ridge: incremental residual signal beyond Core-16
          </div>
          <div style="display:grid;gap:6px;">
            ${dp
              .map((r) => {
                const c16 = Math.max(0, r.core16_r2);
                const jnt = Math.max(0, r.joint_dual_r2);
                return `
                <div style="padding:5px 0;border-bottom:1px solid var(--line);">
                  <div style="display:flex;justify-content:space-between;font-size:11.6px;margin-bottom:3px;">
                    <span><strong>${fmtHtmlMath(r.target)}</strong> <span style="color:var(--muted);font-size:10.6px;">[${esc(r.category)}]</span></span>
                    <span style="font-family:var(--mono);font-size:10.8px;">
                      16D ${r.core16_r2.toFixed(3)} &rarr; Joint <strong>${r.joint_dual_r2.toFixed(3)}</strong>
                      <span style="color:var(--emerald);">(${r.delta_r2 >= 0 ? '+' : ''}${r.delta_r2.toFixed(3)})</span>
                    </span>
                  </div>
                  <div style="position:relative;height:7px;background:var(--stage);border-radius:4px;overflow:hidden;">
                    <div style="position:absolute;left:0;top:0;bottom:0;width:${Math.min(100, jnt * 100).toFixed(1)}%;background:rgba(24,106,70,0.32);"></div>
                    <div style="position:absolute;left:0;top:0;bottom:0;width:${Math.min(100, c16 * 100).toFixed(1)}%;background:var(--accent);"></div>
                  </div>
                </div>`;
              })
              .join('')}
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:20px;">
          <div style="font-size:12.5px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Shared vs. private variance bands (cross-model canonical correlation)
          </div>
          <p style="font-size:11.8px;color:var(--muted);margin:0 0 10px;line-height:1.5;">
            High canonical correlation inside <code>PCs 17&ndash;64</code> confirms that intermediate residual modes carry reproducible fine astrophysics shared across architectures rather than private seed noise; genuine unshared tail noise dominates only past <code>PC 129</code>:
          </p>
          <div style="display:grid;gap:7px;">
            ${cca
              .map(
                (b) => `
              <div>
                <div style="display:flex;justify-content:space-between;font-size:11.3px;font-family:var(--mono);margin-bottom:2px;">
                  <strong style="color:var(--ink);">${esc(b.band)}</strong>
                  <span>MoCo <strong>${b.c2_moco_d4.toFixed(2)}</strong> &middot; Zoobot <strong>${b.zoobot_convnext_small.toFixed(2)}</strong> &middot; DINOv2 ${b.dinov2_vits14.toFixed(2)}</span>
                </div>
                <div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:4px;height:6px;">
                  <div style="background:var(--stage);border-radius:3px;overflow:hidden;"><div style="width:${(b.c2_moco_d4 * 100).toFixed(0)}%;height:100%;background:var(--accent);"></div></div>
                  <div style="background:var(--stage);border-radius:3px;overflow:hidden;"><div style="width:${(b.zoobot_convnext_small * 100).toFixed(0)}%;height:100%;background:var(--emerald);"></div></div>
                  <div style="background:var(--stage);border-radius:3px;overflow:hidden;"><div style="width:${(b.dinov2_vits14 * 100).toFixed(0)}%;height:100%;background:var(--warm);"></div></div>
                </div>
              </div>`
              )
              .join('')}
          </div>
        </div>
      </div>
    `;
  }

  function setTab(t) {
    activeTab = panes[t] ? t : 'scattering';
    container.querySelectorAll('[data-exta]').forEach((b) => b.classList.toggle('active', b.dataset.exta === activeTab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === activeTab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-exta]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.exta)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'exta' && action === 'tab') setTab(arg);
  });

  renderScattering();
  renderRanks();
  renderDualTomo();
  updateTakeaway();
}

/* ========================================================================== */
/* 2. CH 4: THE OBSERVABLE DIMENSIONALITY OF GALAXIES (THEORY & FITS BOUNDS)  */
/* ========================================================================== */
export function mountObservableDimensionalityExplorer(container, extG, extH, extC) {
  if (!container || !extG) return;
  const g1 = extG.g1_fisher_information_law;
  const g2 = extG.g2_so2_irrep_multiplicities;
  const g5 = extG.g5_six_way_convergence;

  let activeTab = 'fisher';
  let selSurvey = 'sdss_3band_gri';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">The observable dimensionality of galaxies: radiative Fisher bounds, FITS harmonics &amp; <em>O</em>(2) symmetries</h3>
          <p class="fig-sub">
            Deriving the effective dimensionality of optical galaxy observations directly from forward radiative transfer, telescope PSF/noise Fisher matrices, and scale-normalised FITS polar harmonics &mdash; without looking at neural embeddings.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-obsd="fisher">26-param radiative Fisher law</button>
          <button class="seg-btn" data-obsd="harmonics">FITS harmonics &amp; <em>O</em>(2) spins</button>
          <button class="seg-btn" data-obsd="mechanics">6-way convergence &amp; Stiefel mechanics</button>
        </div>
      </div>

      <div id="obsdPane_fisher" class="stage-panel"></div>
      <div id="obsdPane_harmonics" class="stage-panel" style="display:none;"></div>
      <div id="obsdPane_mechanics" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="obsdTakeaway"></div>
    </div>
  `;

  const panes = {
    fisher: container.querySelector('#obsdPane_fisher'),
    harmonics: container.querySelector('#obsdPane_harmonics'),
    mechanics: container.querySelector('#obsdPane_mechanics'),
  };
  const takeawayEl = container.querySelector('#obsdTakeaway');

  function updateTakeaway() {
    if (activeTab === 'fisher') {
      const sv = (g1?.surveys || []).find((s) => s.key === selSurvey) || g1?.surveys?.[2];
      takeawayEl.innerHTML = `Calibrated purely to telescope PSF, wavelength bands, and sky photon noise (zero neural weights), <strong>${esc(sv?.label)}</strong> resolves <strong><em>d</em><sub>obs</sub>(&lambda;&nbsp;&gt;&nbsp;1) = ${sv?.d_obs_snr_gt_1}</strong> identifiable physical modes (Shannon effective dimension <strong>${sv?.d_effective_shannon}</strong>) &mdash; scaling from <strong>4 modes</strong> in shallow 1-band imaging to <strong>17 modes</strong> in SDSS <em>gri</em> and <strong>23.8&ndash;25.6 effective modes</strong> at 4-m/space depth.`;
    } else if (activeTab === 'harmonics') {
      const h1 = extH?.h1_fits_polar_harmonics;
      const dCoh = h1?.d_harmonic_coherent_galaxy;
      takeawayEl.innerHTML = dCoh
        ? `Separating radially coherent galaxy modes from point-star shot power directly on raw FITS polar harmonics recovers <strong><em>d</em><sub>harmonic</sub> = ${dCoh}</strong> real coordinates, while contrastive MoCo-v3 decomposes under 16-angle rotations as <strong>10 <em>V</em><sub>0</sub> &oplus; 1 <em>V</em><sub>1</sub> &oplus; 2 <em>V</em><sub>2</sub> = 16</strong> and view-invariant LeJEPA converts relative inter-component phases into <em>D</em><sub>4</sub>-invariant bispectrum scalars.`
        : `Under continuous 16-angle planar rotations, contrastive MoCo-v3 decomposes into <strong>10 <em>V</em><sub>0</sub> &oplus; 1 <em>V</em><sub>1</sub> &oplus; 2 <em>V</em><sub>2</sub> = 16</strong> real coordinates while LeJEPA converts relative multipole phases into invariant scalars.`;
    } else {
      takeawayEl.innerHTML = `Across six independent methods &mdash; two completely neural-free physical bounds (<strong>17</strong> Fisher modes, <strong>17</strong> noise-debiased catalogue/FITS modes) and four neural measurements (<strong>14&ndash;16</strong>) &mdash; observable SDSS galaxy geometry converges on <strong>14 to 17 dimensions</strong>, while asymmetric Stiefel alignment confirms full-rank Procrustes degrades because recipient classifier weights amplify tail singular-vector mixing.`;
    }
  }

  function renderFisher() {
    const surveys = g1?.surveys || [];
    const sv = surveys.find((s) => s.key === selSurvey) || surveys[2] || surveys[0];
    if (!sv) return;

    const eigs = sv.eigenvalues || [];
    const W = 520,
      H = 248,
      pL = 52,
      pR = 18,
      pT = 22,
      pB = 42;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (i) => pL + (i / Math.max(1, eigs.length - 1)) * pW;
    const yOf = (lam) => {
      const lg = Math.log10(Math.max(1e-3, lam));
      return pT + (1 - (lg + 3) / 7.5) * pH;
    };

    let s = '';
    [-2, 0, 2, 4].forEach((lg) => {
      const y = pT + (1 - (lg + 3) / 7.5) * pH;
      s += `<line x1="${pL}" y1="${y}" x2="${W - pR}" y2="${y}" stroke="${lg === 0 ? 'var(--warm)' : 'var(--line)'}" stroke-width="${lg === 0 ? '1.5' : '1'}" stroke-dasharray="${lg === 0 ? '5,3' : '3,3'}"/>`;
      s += `<text x="${pL - 7}" y="${y + 3.5}" font-size="9.5" text-anchor="end" fill="${lg === 0 ? 'var(--warm)' : 'var(--muted)'}">10^${lg}</text>`;
    });
    s += `<text x="${W - pR - 4}" y="${yOf(1.0) - 5}" font-size="9.5" font-weight="600" text-anchor="end" fill="var(--warm)">Identifiability floor (&lambda; = 1, SNR = 1)</text>`;

    surveys.forEach((other) => {
      const isCur = other.key === sv.key;
      const d = (other.eigenvalues || []).map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
      s += `<path d="${d}" fill="none" stroke="${isCur ? 'var(--accent)' : 'var(--line-strong)'}" stroke-width="${isCur ? '2.8' : '1.3'}" opacity="${isCur ? '1' : '0.65'}"/>`;
    });
    eigs.forEach((v, i) => {
      s += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="${v >= 1.0 ? 3.5 : 2.5}" fill="${v >= 1.0 ? 'var(--accent)' : 'var(--subtle)'}"><title>Mode ${i + 1}: λ = ${v.toFixed(3)}</title></circle>`;
    });
    [1, 5, 10, 15, 17, 20, 26].forEach((m) => {
      s += `<text x="${xOf(m - 1)}" y="${H - pB + 15}" font-size="9.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${m}</text>`;
    });
    s += `<text x="${pL + pW / 2}" y="${H - 5}" font-size="10.2" text-anchor="middle" fill="var(--muted)">Prior-whitened radiative Fisher eigenmode index k (1 &rarr; 26)</text>`;

    const incRows = extH?.h3_inclination_and_36angle_orbits?.inclination_fisher_vs_neural || [];
    const retRows = extH?.h4_fisher_information_retention?.retention_by_parameter || [];

    panes.fisher.innerHTML = `
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:14px;">
        ${surveys
          .map(
            (x) =>
              `<button class="chip obsd-schip ${x.key === sv.key ? 'active' : ''}" data-osk="${x.key}" style="font-size:11.2px;padding:3.5px 9px;">${esc(x.label.split(' (')[0])} (d<sub>obs</sub>=${x.d_obs_snr_gt_1})</button>`
          )
          .join('')}
      </div>

      <div class="ap-grid" style="display:grid;grid-template-columns:1.05fr 0.95fr;gap:22px;align-items:start;">
        <div>
          <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;"></svg>
          ${
            incRows.length
              ? `<div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--line);font-size:11.5px;">
                  <strong style="color:var(--ink);">Oblate-disc viewing inclination projection collapse (<em>q</em><sub>0</sub> = 0.20):</strong>
                  <div style="display:grid;grid-template-columns:repeat(${incRows.length}, 1fr);gap:6px;margin-top:6px;">
                    ${incRows
                      .map(
                        (r) => `
                      <div style="padding:5px;border:1px solid var(--line);border-radius:6px;text-align:center;font-family:var(--mono);font-size:10.3px;">
                        <div style="color:var(--muted);">${esc(r.bin_label)}</div>
                        <div style="color:var(--accent);font-weight:700;">F=${r.fisher_d_eff}</div>
                        <div style="color:var(--emerald);">MLE=${r.neural_lejepa_local_mle_d ?? '—'}</div>
                      </div>`
                      )
                      .join('')}
                  </div>
                </div>`
              : ''
          }
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">
            <strong style="font-size:12.5px;color:var(--ink);">Identifiable modes &amp; Data-Processing retention &eta;(<em>v</em>)</strong>
            <span style="font-family:var(--mono);font-size:11px;color:var(--accent);">I = ${sv.mutual_info_bits} bits</span>
          </div>
          <div style="display:grid;gap:5px;max-height:285px;overflow-y:auto;">
            ${
              retRows.length
                ? retRows
                    .map(
                      (r) => `
                  <div style="padding:5px 0;border-bottom:1px solid var(--line);font-size:11.4px;">
                    <div style="display:flex;justify-content:space-between;margin-bottom:2px;">
                      <strong style="color:var(--ink);">${fmtHtmlMath(r.parameter)}</strong>
                      <span style="font-family:var(--mono);font-size:10.6px;">
                        Core16 <strong style="color:var(--accent);">${(r.lejepa_core16_eta * 100).toFixed(0)}%</strong> &middot;
                        Full ${(r.lejepa_full384_eta * 100).toFixed(0)}% &middot;
                        MAE ${(r.mae_full384_eta * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div style="position:relative;height:6px;background:var(--stage);border-radius:3px;overflow:hidden;">
                      <div style="position:absolute;left:0;top:0;bottom:0;width:${(r.lejepa_full384_eta * 100).toFixed(0)}%;background:rgba(30,77,123,0.32);"></div>
                      <div style="position:absolute;left:0;top:0;bottom:0;width:${(r.lejepa_core16_eta * 100).toFixed(0)}%;background:var(--accent);"></div>
                    </div>
                  </div>`
                    )
                    .join('')
                : (sv.eigenmodes_summary || [])
                    .slice(0, 14)
                    .map(
                      (m) => `
                  <div style="display:flex;justify-content:space-between;font-size:11.4px;padding:4px 0;border-bottom:1px solid var(--line);">
                    <span><strong class="num">#${m.mode}</strong> ${fmtHtmlMath(m.dominant_param)}</span>
                    <span class="num" style="color:${m.eigenvalue >= 1 ? 'var(--accent)' : 'var(--muted)'};">&lambda;=${m.eigenvalue.toFixed(2)} (${esc(m.irrep)})</span>
                  </div>`
                    )
                    .join('')
            }
          </div>
        </div>
      </div>
    `;

    panes.fisher.querySelectorAll('.obsd-schip').forEach((b) =>
      b.addEventListener('click', () => {
        selSurvey = b.dataset.osk;
        renderFisher();
        updateTakeaway();
      })
    );
  }

  function renderHarmonics() {
    const h1 = extH?.h1_fits_polar_harmonics;
    const decomps = g2?.decompositions || [];
    const chRows = extC?.c4_symmetry_irreps_and_chirality?.spiral_chirality_probes || [];

    panes.harmonics.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:start;">
        <div>
          <div style="font-size:12.5px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            16-angle <em>SO</em>(2) irreducible representation decomposition (Core-16)
          </div>
          <div style="display:grid;gap:8px;">
            ${decomps
              .map(
                (d) => `
              <div style="padding:8px 10px;border:1px solid var(--line);border-radius:8px;">
                <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px;">
                  <strong style="font-size:12.2px;color:var(--ink);">${esc(d.label)}</strong>
                  <span style="font-family:var(--mono);font-size:11px;color:var(--accent);font-weight:600;">${esc(d.irrep_formula)}</span>
                </div>
                <div style="font-size:11px;font-family:var(--mono);color:var(--muted);display:flex;justify-content:space-between;">
                  <span>m=0: ${d.dim_m0.toFixed(1)} &middot; m=1: ${d.dim_m1.toFixed(1)} &middot; m=2: ${d.dim_m2.toFixed(1)} &middot; m=4: ${d.dim_m4.toFixed(1)}</span>
                  <span>Equiv R&sup2;=${d.equivariance_16d_r2.toFixed(3)}</span>
                </div>
              </div>`
              )
              .join('')}
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          ${
            h1?.angular_modes
              ? `<div style="font-size:12.5px;font-weight:600;color:var(--ink);margin-bottom:6px;">
                  Neural-free FITS Petrosian polar harmonics (<em>S</em><sub><em>m</em>,sig</sub><em>v</em> = &lambda;<em>N<sub>m</sub>v</em>)
                </div>
                <div style="font-size:11.5px;color:var(--muted);margin-bottom:8px;">
                  Raw sky-SNR modes (<strong>${h1.d_raw_pixel_detectable}</strong>, inflated by point stars) collapse to <strong><em>d</em><sub>harmonic</sub> = ${h1.d_harmonic_coherent_galaxy}</strong> radially coherent galaxy coordinates:
                </div>
                <div style="display:grid;grid-template-columns:repeat(4, 1fr);gap:6px;margin-bottom:14px;">
                  ${h1.angular_modes
                    .slice(0, 8)
                    .map(
                      (m) => `
                    <div style="padding:6px;border:1px solid var(--line);border-radius:6px;font-family:var(--mono);font-size:10.5px;text-align:center;">
                      <div style="color:var(--muted);">m = ${m.m}</div>
                      <div style="font-size:13px;font-weight:700;color:var(--ink);">${m.coherent_galaxy_multiplicity}</div>
                      <div style="color:var(--subtle);font-size:9.6px;">raw ${m.raw_pixel_detectable_modes}</div>
                    </div>`
                    )
                    .join('')}
                </div>`
              : ''
          }

          ${
            chRows.length
              ? `<div style="font-size:12.3px;font-weight:600;color:var(--ink);margin-bottom:6px;">
                  Mirror-odd spiral chirality (<em>O</em>(2) pseudoscalar Spin-0<sup>&minus;</sup>: S-wise vs. Z-wise)
                </div>
                <div style="display:grid;gap:5px;">
                  ${chRows
                    .slice(0, 6)
                    .map(
                      (c) => `
                    <div style="display:flex;justify-content:space-between;font-size:11.3px;padding:3px 0;border-bottom:1px solid var(--line);">
                      <strong>${esc(c.label)}</strong>
                      <span class="num">Core-16 <strong>${c.core16_chirality_auc.toFixed(3)}</strong> &middot; Full <strong>${c.full_chirality_auc.toFixed(3)}</strong> AUC</span>
                    </div>`
                    )
                    .join('')}
                </div>`
              : ''
          }
        </div>
      </div>
    `;
  }

  function renderMechanics() {
    const conv = g5?.convergence_table || [];
    const h2 = extH?.h2_noise_aware_catalogue_rank;
    const c3 = extC?.c3_alignment_mechanics;

    panes.mechanics.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1.05fr 0.95fr;gap:22px;align-items:start;">
        <div>
          <div style="font-size:12.5px;font-weight:600;color:var(--ink);margin-bottom:8px;">
            Six-way convergence on SDSS observable dimensionality
          </div>
          <div style="display:grid;gap:7px;">
            ${conv
              .map(
                (r) => `
              <div style="padding:7px 10px;border:1px solid var(--line);border-radius:8px;">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:3px;">
                  <strong style="font-size:11.8px;color:var(--ink);">${esc(r.method)}</strong>
                  <span class="verdict ${r.neural_free ? 'v-sup' : 'v-par'}" style="white-space:nowrap;">${r.neural_free ? 'Neural-free' : 'Neural'}: <strong>${r.estimate}D</strong></span>
                </div>
                <div style="font-size:11px;color:var(--muted);line-height:1.45;">${esc(r.note)}</div>
              </div>`
              )
              .join('')}
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          ${
            h2
              ? `<div style="margin-bottom:14px;padding-bottom:12px;border-bottom:1px solid var(--line);">
                  <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:4px;">
                    De-duplicated Marchenko&ndash;Pastur catalogue rank (<em>P</em> = ${h2.n_deduplicated_observables})
                  </div>
                  <div style="font-size:11.5px;color:var(--muted);line-height:1.5;">
                    Modes above MP noise edge (${h2.marchenko_pastur_edge}): <strong class="num" style="color:var(--ink);">${h2.modes_above_mp_noise}</strong> &middot;
                    Signal SNR &gt; 2: <strong class="num" style="color:var(--ink);">${h2.modes_signal_snr_gt_2}</strong> &middot;
                    Eckart&ndash;Young 95%/98% rank: <strong class="num" style="color:var(--accent);">${h2.eckart_young_95pct_rank}D / ${h2.eckart_young_98pct_rank}D</strong>.
                  </div>
                </div>`
              : ''
          }
          ${
            c3?.alignment_method_comparison
              ? `<div>
                  <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:6px;">
                    Why <em>k</em> = 384 Procrustes degrades: alignment &amp; anchor mechanics
                  </div>
                  <div style="display:grid;gap:5px;font-size:11.2px;font-family:var(--mono);">
                    ${c3.alignment_method_comparison
                      .map(
                        (m) => `
                      <div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid var(--line);">
                        <strong>k = ${m.k}</strong>
                        <span>Orth ${m.standard_procrustes_featured.toFixed(3)} &middot; Whitened ${m.whitened_procrustes_featured.toFixed(3)} &middot; Ridge ${m.unlabelled_ridge_featured.toFixed(3)}</span>
                      </div>`
                      )
                      .join('')}
                  </div>
                  <div style="margin-top:8px;font-size:11.2px;color:var(--muted);">
                    Anchor sample efficiency at <em>k</em> = 16: 64 anchors (<strong class="num">${c3.anchor_efficiency_curve?.find((x) => x.n_anchors === 64)?.k16_median_mean ?? '—'}</strong>) &rarr; 256 anchors (<strong class="num">${c3.anchor_efficiency_curve?.find((x) => x.n_anchors === 256)?.k16_median_mean ?? '—'}</strong>) &rarr; 5,000 anchors (<strong class="num">${c3.anchor_efficiency_curve?.find((x) => x.n_anchors === 5000)?.k16_median_mean ?? '—'}</strong>).
                  </div>
                </div>`
              : ''
          }
        </div>
      </div>
    `;
  }

  function setTab(t) {
    activeTab = panes[t] ? t : 'fisher';
    container.querySelectorAll('[data-obsd]').forEach((b) => b.classList.toggle('active', b.dataset.obsd === activeTab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === activeTab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-obsd]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.obsd)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'obsd' && action === 'tab') setTab(arg);
  });

  renderFisher();
  renderHarmonics();
  renderMechanics();
  updateTakeaway();
}

/* ========================================================================== */
/* 3. CH 5: PREDICTIVE WHITENING THEORY & THE ALPHA=1 WHITENED SAE CRUCIBLE   */
/* ========================================================================== */
export function mountWhiteningTheoryAndSaeCrucible(container, extB) {
  if (!container || !extB) return;
  const b1 = extB.b1_continuous_whitening;
  const b2 = extB.b2_phase_diagram;
  const b3 = extB.b3_sae_and_causal_triad;

  let activeTab = 'whitening';
  let selModel = 'c4_lejepa_d4';

  const nWhitModels = Object.keys(b1?.models || {}).length || 9;
  const nWhitStates = b1?.zero_parameter_theory_fit?.n_states_evaluated || 117;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Zero-parameter predictive theory of neuron cleanliness &amp; the &alpha; = 1 whitened SAE crucible</h3>
          <p class="fig-sub">
            Sweeping continuous partial whitening <em>z</em><sub>&alpha;</sub> = <em>U</em>(&Lambda;&nbsp;+&nbsp;&epsilon;<em>I</em>)<sup>&minus;&alpha;/2</sup><em>U</em><sup>&#7488;</sup>(<em>z</em>&nbsp;&minus;&nbsp;&mu;) from &alpha;&nbsp;=&nbsp;0 to 1 across all ${nWhitModels} encoders (${nWhitStates} states, zero free parameters: <em>r</em> = ${b1?.zero_parameter_theory_fit?.pearson_r}) and training TopK SAEs directly on whitened activations.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-extb="whitening">Continuous whitening (&alpha; &isin; [0, 1])</button>
          <button class="seg-btn" data-extb="phase">2-D (<em>r</em>, SNR) phase diagram</button>
          <button class="seg-btn" data-extb="crucible">&alpha; = 1 SAE crucible &amp; causal triad</button>
        </div>
      </div>

      <div id="extBPane_whitening" class="stage-panel"></div>
      <div id="extBPane_phase" class="stage-panel" style="display:none;"></div>
      <div id="extBPane_crucible" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="extBTakeaway"></div>
    </div>
  `;

  const panes = {
    whitening: container.querySelector('#extBPane_whitening'),
    phase: container.querySelector('#extBPane_phase'),
    crucible: container.querySelector('#extBPane_crucible'),
  };
  const takeawayEl = container.querySelector('#extBTakeaway');

  function updateTakeaway() {
    if (activeTab === 'whitening') {
      const m = b1?.models?.[selModel];
      const c0 = m?.curve?.[0];
      const c1 = m?.curve?.[m.curve.length - 1];
      takeawayEl.innerHTML = `With <strong>zero fitted parameters</strong>, the closed-form covariance spectrum predicts <strong>${esc(m?.label)}</strong> cleanliness at <strong>${c0?.theory_pred_clean70_pct.toFixed(1)}%</strong> vs. <strong>${c0?.native_clean70_pct.toFixed(1)}%</strong> observed (Haar-random: <strong>${c0?.haar_clean70_pct.toFixed(1)}%</strong>), collapsing across the analytical cliff &alpha;<sup>&ast;</sup> = <strong>${m?.analytic_alpha_star}</strong> to <strong>0.0%</strong> at &alpha; = 1 while multi-dimensional linear probes retain <strong>${c1?.multidim_probe_median_auc} AUC</strong>.`;
    } else if (activeTab === 'phase') {
      takeawayEl.innerHTML = `Plotting all ${nWhitModels} galaxy architectures onto the synthetic <em>z</em> = <em>As</em> + &epsilon; phase plane confirms that single-unit interpretability is governed jointly by core-to-tail variance SNR (&Gamma;<sub>SNR</sub>) and intra-core participation ratio (PR<sub>16</sub>).`;
    } else {
      takeawayEl.innerHTML = `Training an identical TopK Sparse Autoencoder after full whitening (&alpha; = 1, &Sigma; = <em>I</em>) collapses clean dictionary features from <strong>19.4% to 0.0%</strong> (while linear probe information stays at <strong>0.773 AUC</strong>) &mdash; showing that SAE monosemanticity in these vision encoders likewise relies on the low-rank covariance pancake.`;
    }
  }

  function renderWhitening() {
    const mKeys = Object.keys(b1?.models || {});
    const m = b1?.models?.[selModel] || b1?.models?.c4_lejepa_d4;
    if (!m) return;
    const cv = m.curve;

    const W = 820,
      H = 272,
      pL = 56,
      pR = 26,
      pT = 30,
      pB = 44;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (a) => pL + a * pW;
    const yOf = (pct) => pT + (1 - pct / 102) * pH;

    let s = '';
    [0, 25, 50, 75, 100].forEach((v) => {
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 8}" y="${yOf(v) + 3.5}" font-size="10" text-anchor="end" fill="var(--muted)">${v}%</text>`;
    });

    const xStar = xOf(m.analytic_alpha_star);
    s += `<line x1="${xStar}" y1="${pT}" x2="${xStar}" y2="${H - pB}" stroke="var(--warm)" stroke-width="1.5" stroke-dasharray="4,3"/>`;
    s += `<text x="${xStar + 6}" y="${pT + 12}" font-size="9.8" font-weight="600" fill="var(--warm)">Analytic tail-swamp cliff &alpha;* = ${m.analytic_alpha_star}</text>`;

    const mk = (fn) => cv.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.alpha).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(' ');
    s += `<path d="${mk((r) => r.theory_pred_clean70_pct)}" fill="none" stroke="var(--warm)" stroke-width="2.4" stroke-dasharray="6,3"/>`;
    s += `<path d="${mk((r) => r.haar_clean70_pct)}" fill="none" stroke="var(--emerald)" stroke-width="2.3"/>`;
    s += `<path d="${mk((r) => r.native_clean70_pct)}" fill="none" stroke="var(--accent)" stroke-width="2.9"/>`;

    const probePts = cv.filter((r) => typeof r.multidim_probe_median_auc === 'number');
    if (probePts.length >= 2) {
      const dPr = probePts.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.alpha).toFixed(1)},${yOf((r.multidim_probe_median_auc - 0.5) * 200).toFixed(1)}`).join(' ');
      s += `<path d="${dPr}" fill="none" stroke="var(--subtle)" stroke-width="2.0" stroke-dasharray="2,3"/>`;
    }

    cv.forEach((r) => {
      s += `<circle cx="${xOf(r.alpha)}" cy="${yOf(r.native_clean70_pct)}" r="3.4" fill="var(--accent)"><title>α=${r.alpha}: Native ${r.native_clean70_pct}% · Haar ${r.haar_clean70_pct}% · Theory ${r.theory_pred_clean70_pct}%</title></circle>`;
    });

    [0.0, 0.2, 0.4, 0.6, 0.8, 1.0].forEach((a) => {
      s += `<text x="${xOf(a)}" y="${H - pB + 16}" font-size="10" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">&alpha;=${a.toFixed(1)}</text>`;
    });
    s += `<text x="${pL + pW / 2}" y="${H - 6}" font-size="10.4" text-anchor="middle" fill="var(--muted)">Partial whitening exponent &alpha; (&alpha; = 0 natural representation &rarr; &alpha; = 1 isotropic &Sigma; = I)</text>`;

    panes.whitening.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px;">
        <div style="display:flex;gap:5px;flex-wrap:wrap;">
          ${mKeys
            .map(
              (mk) =>
                `<button class="chip extb-mchip ${mk === selModel ? 'active' : ''}" data-bmk="${mk}" style="font-size:11.2px;padding:3.5px 9px;">${esc(b1.models[mk].label)}</button>`
            )
            .join('')}
        </div>
        <span style="font-size:11.3px;font-family:var(--mono);color:var(--muted);">
          ${nWhitStates}-state zero-param theory: <strong>r = ${b1.zero_parameter_theory_fit.pearson_r}</strong> (R&sup2; = ${b1.zero_parameter_theory_fit.r2_zero_free_params})
        </span>
      </div>
      <div style="display:flex;gap:18px;flex-wrap:wrap;font-size:11.3px;color:var(--muted);margin-bottom:6px;">
        <span><strong style="color:var(--accent);">&mdash;</strong> Native neurons (split-half &tau;=0.70)</span>
        <span><strong style="color:var(--emerald);">&mdash;</strong> Haar-random orthogonal basis</span>
        <span><strong style="color:var(--warm);">--</strong> Zero-parameter eigenvalue theory</span>
        <span><strong style="color:var(--subtle);">&middot;&middot;&middot;</strong> Multi-dim linear probe (2&times;(AUC&minus;0.5))</span>
      </div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;"></svg>
    `;

    panes.whitening.querySelectorAll('.extb-mchip').forEach((b) =>
      b.addEventListener('click', () => {
        selModel = b.dataset.bmk;
        renderWhitening();
        updateTakeaway();
      })
    );
  }

  function renderPhase() {
    const grid = b2?.phase_grid || [];
    const ranks = b2?.ranks || [];
    const snrs = b2?.snrs || [];
    const abls = b2?.controlled_r16_ablations || [];

    const cellW = 42,
      cellH = 25,
      ox = 66,
      oy = 26;
    let hs = '';
    snrs.forEach((sn, ci) => {
      hs += `<text x="${ox + ci * cellW + cellW / 2}" y="16" font-size="9.5" text-anchor="middle" fill="var(--muted)" font-family="JetBrains Mono, monospace">${sn}</text>`;
    });
    grid.forEach((row, ri) => {
      hs += `<text x="${ox - 8}" y="${oy + ri * cellH + 16}" font-size="9.8" text-anchor="end" fill="var(--ink)" font-family="JetBrains Mono, monospace">r=${ranks[ri]}</text>`;
      row.forEach((cell, ci) => {
        const v = cell.native_clean70;
        const norm = Math.min(1, v / 100);
        const fill = `rgba(30, 77, 123, ${(0.06 + 0.86 * norm).toFixed(2)})`;
        const col = norm > 0.52 ? '#fff' : 'var(--ink)';
        hs += `<g><rect x="${ox + ci * cellW + 1.5}" y="${oy + ri * cellH + 1.5}" width="${cellW - 3}" height="${cellH - 3}" rx="3" fill="${fill}"/><text x="${ox + ci * cellW + cellW / 2}" y="${oy + ri * cellH + 16}" font-size="9.2" text-anchor="middle" fill="${col}" font-family="JetBrains Mono, monospace">${Math.round(v)}</text></g>`;
      });
    });

    panes.phase.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1.05fr 0.95fr;gap:22px;align-items:start;">
        <div>
          <div style="font-size:12.3px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Synthetic cleanliness phase plane (% units &ge; 0.70 AUC across rank <em>r</em> &times; variance SNR)
          </div>
          <svg viewBox="0 0 ${ox + snrs.length * cellW + 12} ${oy + ranks.length * cellH + 18}" style="width:100%;height:auto;display:block;">${hs}</svg>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="font-size:12.3px;font-weight:600;color:var(--ink);margin-bottom:8px;">
            Controlled <em>r</em> = 16 distribution &amp; curvature ablations (SNR = 27.6)
          </div>
          <div style="display:grid;gap:7px;">
            ${abls
              .map(
                (a) => `
              <div style="padding:6px 8px;border:1px solid var(--line);border-radius:7px;font-size:11.4px;">
                <div style="font-weight:600;color:var(--ink);margin-bottom:2px;">${esc(a.condition)}</div>
                <div style="font-family:var(--mono);font-size:10.8px;color:var(--muted);">
                  Native <strong style="color:var(--ink);">${a.native_clean70.toFixed(1)}%</strong> &middot;
                  Haar <strong style="color:var(--ink);">${a.haar_clean70.toFixed(1)}%</strong> &middot;
                  PR = ${a.pr}
                </div>
              </div>`
              )
              .join('')}
          </div>
        </div>
      </div>
    `;
  }

  function renderCrucible() {
    const saeRows = b3?.sae_whitening_crucible || [];
    const triad = b3?.interpretability_triad || [];

    panes.crucible.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:start;">
        <div>
          <div style="font-size:12.5px;font-weight:600;color:var(--ink);margin-bottom:8px;">
            The &alpha; = 1 Whitened TopK SAE Crucible (1,536 latents, <em>k</em> = 16)
          </div>
          <div style="display:grid;gap:8px;">
            ${saeRows
              .map((r) => {
                const isZero = r.clean70_of_alive_pct < 0.5;
                return `
                <div style="padding:8px 10px;border:1px solid ${r.key === 'sae_alpha_10' ? 'var(--warm)' : 'var(--line)'};border-radius:8px;">
                  <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px;">
                    <strong style="font-size:11.8px;color:var(--ink);">${esc(r.label)}</strong>
                    <span class="num" style="font-weight:700;color:${isZero ? 'var(--warm)' : 'var(--accent)'};">${r.clean70_of_alive_pct.toFixed(1)}% clean</span>
                  </div>
                  <div style="font-family:var(--mono);font-size:10.6px;color:var(--muted);display:flex;justify-content:space-between;">
                    <span>Linear probe: <strong>${r.probe_median_auc.toFixed(3)}</strong> AUC</span>
                    <span>Recon R&sup2;: ${r.recon_r2.toFixed(3)} &middot; Alive: ${r.alive_latents_pct}%</span>
                  </div>
                </div>`;
              })
              .join('')}
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="font-size:12.5px;font-weight:600;color:var(--ink);margin-bottom:8px;">
            Statistical vs. semantic-pole vs. Block-6 causal selectivity triad
          </div>
          <div style="display:grid;gap:7px;">
            ${triad
              .map(
                (t) => `
              <div style="padding:7px 9px;border:1px solid var(--line);border-radius:8px;font-size:11.4px;">
                <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
                  <strong style="color:var(--ink);">${esc(t.label)}</strong>
                  <span class="num" style="color:var(--emerald);font-weight:600;">Causal ${t.causal_selectivity_ratio.toFixed(2)}&times;</span>
                </div>
                <div style="font-family:var(--mono);font-size:10.6px;color:var(--muted);display:flex;justify-content:space-between;">
                  <span>Stat clean: <strong>${t.statistical_clean70_pct.toFixed(1)}%</strong> (AUC ${t.statistical_mean_auc.toFixed(3)})</span>
                  <span>Pole &Delta;: +${t.semantic_pole_enrichment.toFixed(3)}</span>
                </div>
              </div>`
              )
              .join('')}
          </div>
        </div>
      </div>
    `;
  }

  function setTab(t) {
    activeTab = panes[t] ? t : 'whitening';
    container.querySelectorAll('[data-extb]').forEach((b) => b.classList.toggle('active', b.dataset.extb === activeTab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === activeTab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-extb]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.extb)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'extb' && action === 'tab') setTab(arg);
  });

  renderWhitening();
  renderPhase();
  renderCrucible();
  updateTakeaway();
}

/* ========================================================================== */
/* 4. CH 7: RESIDUAL-UPDATE JACOBIANS & ZERO-SHOT FRANKENSTEIN NETWORKS       */
/* ========================================================================== */
export function mountJacobianAndFrankensteinExplorer(container, extD) {
  if (!container || !extD) return;
  const d1 = extD.d1_local_jacobians;
  const d2 = extD.d2_frankenstein_networks;
  const d3 = extD.d3_developmental_emergence;

  let activeTab = 'frankenstein';
  let selHybrid = 0;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Zero-shot Frankenstein stitched networks &amp; identity-subtracted residual Jacobians</h3>
          <p class="fig-sub">
            Splicing early transformer blocks of one frozen architecture directly onto late blocks of another via unlabelled scalar-scaled Procrustes &mdash; and separating pure residual updates <em>J</em><sub>&Delta;</sub> from identity skip connections via <code>torch.func.jvp</code>.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-extd="frankenstein">Zero-shot Frankenstein hybrids</button>
          <button class="seg-btn" data-extd="jvp">Residual Jacobians (<em>J</em><sub>&Delta;</sub> vs. <em>J<sub>F</sub></em>)</button>
          <button class="seg-btn" data-extd="emergence">Compressibility across epochs</button>
        </div>
      </div>

      <div id="extDPane_frankenstein" class="stage-panel"></div>
      <div id="extDPane_jvp" class="stage-panel" style="display:none;"></div>
      <div id="extDPane_emergence" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="extDTakeaway"></div>
    </div>
  `;

  const panes = {
    frankenstein: container.querySelector('#extDPane_frankenstein'),
    jvp: container.querySelector('#extDPane_jvp'),
    emergence: container.querySelector('#extDPane_emergence'),
  };
  const takeawayEl = container.querySelector('#extDTakeaway');

  function updateTakeaway() {
    if (activeTab === 'frankenstein') {
      const hyb = d2?.hybrids?.[selHybrid] || d2?.hybrids?.[0];
      const sw = d2?.three_stage_sandwich_lejepa_moco_lejepa;
      takeawayEl.innerHTML = hyb
        ? `Splicing <strong>${esc(hyb.label)}</strong> with zero probe or backbone retraining recovers <strong>${hyb.methods.full384_scaled_procrustes.median_30task_auc.toFixed(3)}</strong> median AUC once skip-stream norms are scalar-matched (${hyb.scale_ratio_rec_over_src}&times;), and even a 3-stage alternating <code>LeJEPA[0&ndash;3]&rarr;MoCo[4&ndash;7]&rarr;LeJEPA[8&ndash;10]</code> sandwich scores <strong>${sw?.median_30task_auc.toFixed(3)} AUC</strong>.`
        : `Zero-shot scalar-scaled Procrustes stitching preserves downstream readout across independently trained ViT backbones.`;
    } else if (activeTab === 'jvp') {
      takeawayEl.innerHTML = `Subtracting the identity skip stream (<em>J</em><sub>&Delta;</sub> = &part;(<em>F</em>(<em>z</em>)&nbsp;&minus;&nbsp;<em>z</em>)/&part;<em>z</em>) removes skip-connection inflation and reveals genuine local derivative alignment along Core-16 directions relative to residual and random-rotation nulls.`;
    } else {
      takeawayEl.innerHTML = `Across both the 4-epoch and 12-epoch training schedules, Core-16 subspace orientation locks in rapidly while minimum 95%-sufficient rank <em>k</em><sub>95%</sub> stays compact throughout pretraining.`;
    }
  }

  function renderFrankenstein() {
    const hybrids = d2?.hybrids || [];
    const hyb = hybrids[selHybrid] || hybrids[0];
    if (!hyb) return;
    const intactRec = d2?.intact_baselines?.[`${hyb.recipient}_intact`]?.median_30task_auc ?? 0.85;

    const methodLabels = [
      ['identity', 'Direct raw splice (no alignment)', 'var(--subtle)'],
      ['random_scaled', 'Random orthogonal rotation (norm-matched null)', 'var(--subtle)'],
      ['unscaled_procrustes', 'Unscaled Procrustes Q (skip-norm mismatch)', 'var(--warm)'],
      ['rank16_scaled_procrustes', 'Rank-16 bottlenecked scaled Procrustes', 'var(--accent)'],
      ['rank64_scaled_procrustes', 'Rank-64 scaled Procrustes', 'var(--accent)'],
      ['full384_scaled_procrustes', 'Full-384 scalar-scaled Procrustes (0 labels)', 'var(--emerald)'],
      ['unlabelled_ridge_stitch', 'Unlabelled Ridge linear stitch (0 labels)', 'var(--emerald)'],
    ];

    panes.frankenstein.innerHTML = `
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:14px;">
        ${hybrids
          .map(
            (h, i) =>
              `<button class="chip extd-hchip ${i === selHybrid ? 'active' : ''}" data-dhi="${i}" style="font-size:11.2px;padding:3.5px 9px;">${esc(h.label)}</button>`
          )
          .join('')}
      </div>

      <div style="display:grid;gap:8px;">
        ${methodLabels
          .map(([mk, mlbl, col]) => {
            const sc = hyb.methods?.[mk];
            if (!sc) return '';
            const v = sc.median_30task_auc;
            const w = Math.max(3, Math.min(100, ((v - 0.48) / 0.42) * 100));
            return `
            <div style="display:grid;grid-template-columns:310px 1fr 210px;gap:12px;align-items:center;padding:5px 0;border-bottom:1px solid var(--line);" class="ap-grid">
              <div style="font-size:12.2px;font-weight:500;color:var(--ink);">${esc(mlbl)}</div>
              <div style="position:relative;height:8px;background:var(--stage);border-radius:4px;overflow:hidden;">
                <div style="width:${w.toFixed(1)}%;height:100%;background:${col};border-radius:4px;"></div>
              </div>
              <div style="font-family:var(--mono);font-size:11px;text-align:right;">
                <strong>${v.toFixed(3)}</strong> med &middot; Feat ${sc.featured_auc.toFixed(3)}
              </div>
            </div>`;
          })
          .join('')}
      </div>
      <div style="margin-top:10px;font-size:11.4px;color:var(--muted);display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;">
        <span>Intact recipient ceiling on identical sample: <strong class="num" style="color:var(--ink);">${intactRec.toFixed(3)} AUC</strong> &middot; Recipient/source stream norm ratio: <strong class="num">${hyb.scale_ratio_rec_over_src}&times;</strong></span>
        <span>3-stage sandwich <code>LeJEPA[0&ndash;3]&rarr;MoCo[4&ndash;7]&rarr;LeJEPA[8&ndash;10]</code>: <strong class="num" style="color:var(--emerald);">${d2.three_stage_sandwich_lejepa_moco_lejepa?.median_30task_auc.toFixed(3)} AUC</strong></span>
      </div>
    `;

    panes.frankenstein.querySelectorAll('.extd-hchip').forEach((b) =>
      b.addEventListener('click', () => {
        selHybrid = Number(b.dataset.dhi);
        renderFrankenstein();
        updateTakeaway();
      })
    );
  }

  function renderJvp() {
    const pairs = d1?.pairs || [];
    panes.jvp.innerHTML = `
      <div style="display:grid;gap:10px;">
        ${pairs
          .map((p) => {
            const meanFull = (p.layers.reduce((a, r) => a + r.full_block_jvp_cos_core16, 0) / p.layers.length).toFixed(3);
            const meanDelta = (p.layers.reduce((a, r) => a + r.residual_update_jvp_cos_core16, 0) / p.layers.length).toFixed(3);
            const meanRes = (p.layers.reduce((a, r) => a + r.residual_update_jvp_cos_res, 0) / p.layers.length).toFixed(3);
            return `
            <div style="padding:10px 12px;border:1px solid var(--line);border-radius:8px;">
              <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
                <strong style="font-size:12.5px;color:var(--ink);">${esc(p.label)}</strong>
                <span style="font-family:var(--mono);font-size:11px;">
                  Full <em>J<sub>F</sub></em> cos: <span style="color:var(--muted);">${meanFull}</span> &middot;
                  Pure update <em>J</em><sub>&Delta;</sub> (Core-16): <strong style="color:var(--accent);">${meanDelta}</strong> &middot;
                  Residual: ${meanRes}
                </span>
              </div>
              <div style="display:grid;grid-template-columns:repeat(${p.layers.length}, 1fr);gap:6px;">
                ${p.layers
                  .map(
                    (l) => `
                  <div style="padding:5px;background:var(--stage);border-radius:5px;text-align:center;font-family:var(--mono);font-size:10.3px;">
                    <div style="color:var(--muted);">Block b${l.block}</div>
                    <div style="color:var(--accent);font-weight:700;">J<sub>&Delta;</sub>=${l.residual_update_jvp_cos_core16.toFixed(2)}</div>
                    <div style="color:var(--subtle);">J<sub>F</sub>=${l.full_block_jvp_cos_core16.toFixed(2)}</div>
                  </div>`
                  )
                  .join('')}
              </div>
            </div>`;
          })
          .join('')}
      </div>
    `;
  }

  function renderEmergence() {
    const tl4 = d3?.lejepa_4ep_timeline || [];
    const tl12 = d3?.lejepa_12ep_scaling_timeline || [];
    const renderTbl = (title, rows) => `
      <div>
        <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:6px;">${esc(title)}</div>
        <div style="display:grid;gap:5px;font-family:var(--mono);font-size:10.8px;">
          ${rows
            .map(
              (r) => `
            <div style="display:flex;justify-content:space-between;padding:5px 8px;border:1px solid var(--line);border-radius:6px;">
              <strong>ep ${r.epoch}</strong>
              <span>AUC ${r.fresh_median_auc.toFixed(3)} &middot; Overlap ${(r.subspace_overlap_with_final * 100).toFixed(1)}% &middot; PR ${r.participation_ratio} &middot; <strong style="color:var(--accent);">k<sub>95</sub>=${r.k_95pct_sufficient_rank}</strong></span>
            </div>`
            )
            .join('')}
        </div>
      </div>`;

    panes.emergence.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:20px;">
        ${renderTbl('4-Epoch Cosine Run (c4_lejepa_d4)', tl4)}
        ${renderTbl('12-Epoch Scaling Run Checkpoints', tl12)}
      </div>
    `;
  }

  function setTab(t) {
    activeTab = panes[t] ? t : 'frankenstein';
    container.querySelectorAll('[data-extd]').forEach((b) => b.classList.toggle('active', b.dataset.extd === activeTab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === activeTab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-extd]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.extd)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'extd' && action === 'tab') setTab(arg);
  });

  renderFrankenstein();
  renderJvp();
  renderEmergence();
  updateTakeaway();
}

/* ========================================================================== */
/* 5. CH 8: 18-FEATURE GBDT SPECTROSCOPY, MANGA IFU & SIGMA_5 ENVIRONMENT     */
/* ========================================================================== */
export function mountMangaAndInferenceExplorer(container, extF) {
  if (!container || !extF) return;
  const f1 = extF.f1_strong_spectroscopic_baselines;
  const f2 = extF.f2_manga_ifu_spatial;
  const f3 = extF.f3_galaxy_environment;
  const f4 = extF.f4_haufe_and_anomalies;

  let activeTab = 'spec18';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">18-feature nonlinear baselines, SDSS-IV MaNGA IFU kinematics &amp; 3-D environment</h3>
          <p class="fig-sub">
            Testing whether uncalibrated image embeddings add genuine predictive signal beyond 18-feature gradient-boosted trees (<em>ugriz</em> + spec-<em>z</em> + GIM2D fits), probing spatially resolved 16&times;16 patch tokens against MaNGA IFU cubes, and auditing Dressler &Sigma;<sub>5</sub> conditional independence.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-extf="spec18">18-feature GBDT &amp; MLP spectroscopy</button>
          <button class="seg-btn" data-extf="manga">MaNGA IFU &amp; Doppler negative control</button>
          <button class="seg-btn" data-extf="env_anom">&Sigma;<sub>5</sub> environment, <em>k</em>-NN walks &amp; rare galaxies</button>
        </div>
      </div>

      <div id="extFPane_spec18" class="stage-panel"></div>
      <div id="extFPane_manga" class="stage-panel" style="display:none;"></div>
      <div id="extFPane_env_anom" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="extFTakeaway"></div>
    </div>
  `;

  const panes = {
    spec18: container.querySelector('#extFPane_spec18'),
    manga: container.querySelector('#extFPane_manga'),
    env_anom: container.querySelector('#extFPane_env_anom'),
  };
  const takeawayEl = container.querySelector('#extFTakeaway');

  function updateTakeaway() {
    if (activeTab === 'spec18') {
      const vd = (f1?.targets || []).find((t) => t.key === 'veldisp');
      takeawayEl.innerHTML = vd
        ? `Even against an 18-feature nonlinear GBDT combining 5-band <em>ugriz</em> photometry, spectroscopic redshift, and Simard GIM2D fits (<strong>${vd.astro18_gbdt_r2.toFixed(3)} R&sup2;</strong> on &sigma;<sub><em>v</em></sub>), adding frozen uncalibrated LeJEPA embeddings lifts held-out accuracy to <strong>${vd.combined_astro18_plus_lejepa_r2.toFixed(3)} R&sup2;</strong> (<strong>&Delta; = +${vd.delta_over_best_nonlinear_astro18.toFixed(3)}</strong>, 95% CI [${vd.delta_ci95[0]}, ${vd.delta_ci95[1]}]).`
        : `Adding frozen uncalibrated LeJEPA features improves over 18-feature nonlinear GBDT and MLP baselines with tight bootstrap confidence intervals.`;
    } else if (activeTab === 'manga') {
      takeawayEl.innerHTML = `Crossmatched against <strong>${f2?.n_crossmatched_probe_v2 ?? '2,347'}</strong> SDSS-IV DR17 MaNGA IFU cubes, Core-16 and 16&times;16 spatial patch tokens beat photometry + S&eacute;rsic on 2-D rotational support log(<em>V</em><sub>rot</sub>/&sigma;<sub>1<em>R<sub>e</sub></em></sub>) (<strong>0.743 vs. 0.696 R&sup2;</strong>), integrated <em>D<sub>n</sub></em>(4000) at 1&nbsp;<em>R<sub>e</sub></em> (<strong>0.751 vs. 0.587</strong>), and H&alpha; EW (<strong>0.672 vs. 0.558</strong>), while yielding zero/negative <em>R</em>&sup2; (&minus;0.196) on absolute sky-North kinematic angle cos(2&nbsp;PA<sub>kin</sub>) because <em>D</em><sub>4</sub>-invariant pretraining quotients out sky orientation.`;
    } else {
      takeawayEl.innerHTML = `Once stellar mass, redshift, optical colour, and Core-16 morphology are controlled for, residual tokens add near-zero extra comoving &Sigma;<sub>5</sub> environment signal (<strong>&Delta;<em>R</em>&sup2; = ${f3?.mass_z_colour_core16_controlled_residual_test?.delta_r2 ?? 0.0}</strong>, supporting Dressler morphological mediation), while local tangent Haufe steering stays closest to real held-out galaxies.`;
    }
  }

  function renderSpec18() {
    const rows = f1?.targets || [];
    panes.spec18.innerHTML = `
      <div style="display:grid;gap:10px;">
        ${rows
          .map(
            (r) => `
          <div style="padding:10px 12px;border:1px solid var(--line);border-radius:8px;">
            <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
              <div>
                <strong style="font-size:12.8px;color:var(--ink);">${fmtHtmlMath(r.label)}</strong>
                <span class="verdict ${r.measurement_type === 'Direct Measurement' ? 'v-sup' : 'v-par'}" style="margin-left:6px;">${esc(r.measurement_type)}</span>
              </div>
              <span style="font-family:var(--mono);font-size:11px;">
                6-feat ${r.phot6_ridge_r2.toFixed(3)} &middot;
                18-feat GBDT <strong>${r.astro18_gbdt_r2.toFixed(3)}</strong> &middot;
                LeJEPA-only ${r.lejepa_uncalibrated_only_r2.toFixed(3)} &rarr;
                <strong style="color:var(--emerald);">Combined ${r.combined_astro18_plus_lejepa_r2.toFixed(3)} (&Delta;=${r.delta_over_best_nonlinear_astro18 >= 0 ? '+' : ''}${r.delta_over_best_nonlinear_astro18.toFixed(3)})</strong>
              </span>
            </div>
            <div style="position:relative;height:8px;background:var(--stage);border-radius:4px;overflow:hidden;">
              <div style="position:absolute;left:0;top:0;bottom:0;width:${Math.min(100, Math.max(0, r.combined_astro18_plus_lejepa_r2) * 100).toFixed(1)}%;background:var(--emerald);border-radius:4px;"></div>
              <div style="position:absolute;left:0;top:0;bottom:0;width:${Math.min(100, Math.max(0, r.astro18_gbdt_r2) * 100).toFixed(1)}%;background:var(--accent);border-radius:4px;"></div>
              <span style="position:absolute;left:${Math.min(99, Math.max(0, r.phot6_ridge_r2) * 100).toFixed(1)}%;top:0;bottom:0;width:2.5px;background:var(--warm);"></span>
            </div>
          </div>`
          )
          .join('')}
      </div>
      <div style="margin-top:8px;font-size:11.3px;color:var(--muted);">
        Terracotta tick: 6-feature photometry &middot; Solid blue: 18-feature nonlinear GBDT (<em>ugriz</em> + spec-<em>z</em> + Simard fits) &middot; Green extension: 18-feature + frozen LeJEPA.
      </div>
    `;
  }

  function renderManga() {
    const targs = f2?.ifu_targets || [];
    const dop = f2?.physical_impossibility_negative_control_doppler_sign_auc || {};

    panes.manga.innerHTML = `
      <div style="display:grid;gap:9px;margin-bottom:12px;">
        ${targs
          .map(
            (t) => `
          <div style="padding:9px 12px;border:1px solid var(--line);border-radius:8px;">
            <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;">
              <div>
                <strong style="font-size:12.4px;color:var(--ink);">${fmtHtmlMath(t.target)}</strong>
                <span style="font-size:11px;color:var(--muted);margin-left:6px;">[${esc(t.category)} &middot; n=${t.n_eval}]</span>
              </div>
              <span style="font-family:var(--mono);font-size:11px;">
                Phot+S&eacute;rsic ${t.phot_sersic_baseline_r2.toFixed(3)} &middot;
                Core16 ${t.pooled_core16_r2.toFixed(3)} &middot;
                Full384 ${t.pooled_full384_r2.toFixed(3)} &middot;
                <strong style="color:var(--accent);">16&times;16 Patch Tokens ${t.spatial_patch_tokens_r2.toFixed(3)} R&sup2;</strong>
              </span>
            </div>
          </div>`
          )
          .join('')}
      </div>
      <div style="padding:10px 14px;border-left:2.5px solid var(--warm);background:var(--stage);font-size:12px;line-height:1.55;">
        <strong>Symmetry consistency check &middot; Absolute sky-North kinematic angle cos(2&nbsp;PA<sub>kin</sub>):</strong>
        Because LeJEPA is trained with <em>D</em><sub>4</sub> view-invariance (83.2% <em>m</em>&nbsp;=&nbsp;0 scalars, 0.04% <em>m</em>&nbsp;=&nbsp;2 variance), intrinsic 2-D dynamical support log(<em>V</em><sub>rot</sub>/&sigma;<sub>1<em>R<sub>e</sub></em></sub>) and radial stellar-population profiles are strongly recovered while absolute sky-North angle cos(2&nbsp;PA<sub>kin</sub>) yields negative out-of-sample <em>R</em>&sup2; (&minus;0.196 Core-16), confirming orientation invariance directly on IFU kinematics.
      </div>
    `;
  }

  function renderEnvAnom() {
    const walks = f4?.steering_walk_knn_validation || [];
    const anoms = f4?.rare_anomaly_discovery_benchmark || [];

    panes.env_anom.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:start;">
        <div>
          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Real-galaxy <em>k</em>-NN validation of +2&sigma; stellar-bar latent walks
          </div>
          <div style="display:grid;gap:6px;margin-bottom:14px;">
            ${walks
              .map(
                (w) => `
              <div style="padding:6px 9px;border:1px solid var(--line);border-radius:7px;font-size:11.3px;">
                <div style="display:flex;justify-content:space-between;">
                  <strong>${esc(w.label)}</strong>
                  <span class="num" style="color:${w.mahalanobis_at_2sigma > 40 ? 'var(--warm)' : 'var(--emerald)'};">d<sub>M</sub> = ${w.mahalanobis_at_2sigma}</span>
                </div>
                <div style="font-family:var(--mono);font-size:10.5px;color:var(--muted);">
                  k-NN dist ${w.nearest_real_galaxy_dist} &middot; Real bar &Delta; +${w.real_knn_target_bar_gain.toFixed(3)} &middot; Off-target drift ${w.real_knn_offtarget_drift.toFixed(3)}
                </div>
              </div>`
              )
              .join('')}
          </div>
          ${
            f3
              ? `<div style="font-size:11.6px;color:var(--muted);padding-top:8px;border-top:1px solid var(--line);line-height:1.5;">
                  <strong style="color:var(--ink);">3-D Comoving Environment (&Sigma;<sub>5</sub>, <em>n</em> = ${f3.n_eval_galaxies}):</strong>
                  Raw Core-16 R&sup2; = <strong class="num">${f3.raw_sigma5_dual_ridge?.core16_r2}</strong>; controlling for (<em>M</em><sub>*</sub>, <em>z</em>, <em>g&minus;i</em>, Core-16), residual &Delta;R&sup2; = <strong class="num">${f3.mass_z_colour_core16_controlled_residual_test?.delta_r2}</strong> (central/satellite AUC = <strong class="num">${f3.central_vs_satellite_mass_controlled_auc}</strong>).
                </div>`
              : ''
          }
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Top-100 rare-galaxy discovery vs. foreground-star false-positive audit
          </div>
          <div style="display:grid;gap:7px;">
            ${anoms
              .map(
                (a) => `
              <div style="padding:7px 9px;border:1px solid ${a.key === 'artefact_cleaned_residual' ? 'var(--accent)' : 'var(--line)'};border-radius:7px;font-size:11.3px;">
                <div style="display:flex;justify-content:space-between;margin-bottom:2px;">
                  <strong>${esc(a.label)}</strong>
                  <span class="num">AUC ${a.rare_astro_roc_auc.toFixed(3)}</span>
                </div>
                <div style="font-family:var(--mono);font-size:10.6px;display:flex;justify-content:space-between;">
                  <span style="color:var(--emerald);">True rare in Top-100: <strong>${a.top100_true_rare_galaxies}</strong> (base ${a.base_rate_per_100})</span>
                  <span style="color:var(--warm);">Star FPs: <strong>${a.top100_star_artefact_false_positives}</strong></span>
                </div>
              </div>`
              )
              .join('')}
          </div>
        </div>
      </div>
    `;
  }

  function setTab(t) {
    activeTab = panes[t] ? t : 'spec18';
    container.querySelectorAll('[data-extf]').forEach((b) => b.classList.toggle('active', b.dataset.extf === activeTab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === activeTab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-extf]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.extf)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'extf' && action === 'tab') setTab(arg);
  });

  renderSpec18();
  renderManga();
  renderEnvAnom();
  updateTakeaway();
}

/* ========================================================================== */
/* 6. CH 10: MINIMAL NEURAL COMPUTATION, SYM-LEJEPA & CONSENSUS STUDENTS      */
/* ========================================================================== */
export function mountMinimalNetworksAndSymExplorer(container, extE, extH) {
  if (!container || !extE) return;
  const fullRef = extE.full_vit_reference;
  const e1 = extE.e1_hard_output_bottlenecks || [];
  const e2 = extE.e2_intermediate_bottlenecks || [];
  const e3 = extE.e3_narrow_and_progressive_architectures || [];
  const e4 = extE.e4_low_rank_operators || [];
  const e5 = extE.e5_consensus_distillation || [];
  const h5 = extH?.h5_sym_lejepa_and_universes;

  let activeTab = 'pareto';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Minimal neural computation: narrow streams, 2D-RoPE, <code>Sym-LeJEPA</code> &amp; 158&ndash;672&times; smaller consensus students</h3>
          <p class="fig-sub">
            Testing whether computing galaxy morphology requires a 21.7M-parameter 384-channel Vision Transformer &mdash; comparing native narrow streams, progressive funnels, <code>2D-RoPE + Starlight-Flux Pooling</code>, zero-label <code>Consensus-SSL-5</code> distillation, and theory-derived equivariant <code>Sym-LeJEPA</code>.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-exte="pareto">Pareto frontier &amp; Consensus students</button>
          <button class="seg-btn" data-exte="bottlenecks">Hard bottlenecks &amp; SIGReg folding</button>
          <button class="seg-btn" data-exte="sym_universes"><code>Sym-LeJEPA</code> &amp; 4 universes</button>
        </div>
      </div>

      <div id="extEPane_pareto" class="stage-panel"></div>
      <div id="extEPane_bottlenecks" class="stage-panel" style="display:none;"></div>
      <div id="extEPane_sym_universes" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="extETakeaway"></div>
    </div>
  `;

  const panes = {
    pareto: container.querySelector('#extEPane_pareto'),
    bottlenecks: container.querySelector('#extEPane_bottlenecks'),
    sym_universes: container.querySelector('#extEPane_sym_universes'),
  };
  const takeawayEl = container.querySelector('#extETakeaway');

  function updateTakeaway() {
    if (activeTab === 'pareto') {
      const stuSsl = e5.find((s) => s.key === 'micro_consensus_ssl5') || e5[0];
      const stuNano = e5.find((s) => s.key === 'nano_consensus_ssl5');
      const rope = e3.find((s) => s.key === 'vit_d48_2drope_flux');
      takeawayEl.innerHTML = `Distilling the zero-label 5-SSL consensus space into a <strong>${stuSsl?.params_k}K-parameter</strong> micro-encoder (<strong>${stuSsl?.param_reduction_x}&times; smaller</strong> than ViT-S/16) reaches <strong>${stuSsl?.median_30task_auc.toFixed(3)}</strong> median AUC (and <strong>${stuNano?.median_30task_auc.toFixed(3)}</strong> at just <strong>${stuNano?.params_k}K params, ${stuNano?.param_reduction_x}&times; smaller</strong>), while <code>2D-RoPE + Starlight-Flux Pooling</code> maintains both centred accuracy and <strong>${rope?.shifted_32px_featured_auc.toFixed(3)}</strong> +32&nbsp;px shifted AUC.`;
    } else if (activeTab === 'bottlenecks') {
      takeawayEl.innerHTML = `Shrinking a hard output bottleneck from 32D down to 2D sheds fine bars and colour gradients before coarse tilt and scale, while pairing a 16-D encoder bottleneck with a 256-D SIGReg projector induces nonlinear space-filling folding that matched projector dimensions avoid.`;
    } else {
      const sym = h5?.sym_lejepa_vs_unstructured;
      takeawayEl.innerHTML = sym
        ? `Built directly from non-neural FITS harmonic multiplicities (<strong>${esc(sym.derived_irrep_structure)}</strong> = ${sym.derived_latent_dim}D), equivariant <code>Sym-LeJEPA</code> lifts sky position-angle readout cos(2&nbsp;PA) from <strong>${sym.unstructured_hard_bottleneck.orientation_cos2pa_r2} to ${sym.sym_lejepa.orientation_cos2pa_r2} R&sup2;</strong> (${sym.sym_lejepa.equivariance_90deg_r2} equivariance R&sup2;) while four from-scratch encoders retrained across degraded-to-clean universes expand their learned rank monotonically alongside predicted physical Fisher <em>d</em><sub>obs</sub>.`
        : `Equivariant symmetry-structured bottlenecks preserve sky-plane orientation and sample efficiency while retrained encoders track the physical observable dimensionality of their telescope regime.`;
    }
  }

  function renderPareto() {
    const allModels = [
      ...(fullRef ? [{ ...fullRef, label: fullRef.name, category: 'reference_teacher' }] : []),
      ...e5,
      ...e3,
    ];
    if (!allModels.length) return;

    const W = 820,
      H = 262,
      pL = 56,
      pR = 24,
      pT = 24,
      pB = 44;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (pk) => {
      const lg = Math.log10(Math.max(5, pk));
      return pL + ((lg - 0.7) / 3.8) * pW;
    };
    const aucs = allModels.map((m) => m.median_30task_auc);
    const yMin = Math.max(0.55, Math.min(...aucs) - 0.025);
    const yMax = Math.min(0.92, Math.max(...aucs) + 0.02);
    const yOf = (v) => pT + (1 - (v - yMin) / Math.max(0.08, yMax - yMin)) * pH;

    let s = '';
    for (let ti = 0; ti <= 4; ti++) {
      const v = yMin + (ti / 4) * (yMax - yMin);
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 8}" y="${yOf(v) + 3.5}" font-size="9.8" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    }
    [10, 42, 100, 212, 1000, 5000, 21670].forEach((pk) => {
      const lbl = pk >= 1000 ? `${(pk / 1000).toFixed(pk === 21670 ? 1 : 0)}M` : `${pk}K`;
      s += `<text x="${xOf(pk)}" y="${H - pB + 16}" font-size="9.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${lbl}</text>`;
    });

    allModels.forEach((m) => {
      const isRef = m.category === 'reference_teacher';
      const isCons = String(m.category).includes('consensus');
      const isRope = m.category === 'coordinate_breaker';
      const col = isRef ? 'var(--warm)' : isCons ? 'var(--emerald)' : isRope ? '#7c5295' : 'var(--accent)';
      const rad = isRef || isCons || isRope ? 5.2 : 3.7;
      s += `<circle cx="${xOf(m.params_k)}" cy="${yOf(m.median_30task_auc)}" r="${rad}" fill="${col}" stroke="var(--bg)" stroke-width="1.1"><title>${m.label}: ${m.params_k}K params (${m.mflops} MFLOPs) · Med AUC ${m.median_30task_auc} · Shift32 ${m.shifted_32px_featured_auc}</title></circle>`;
    });
    s += `<text x="${pL + pW / 2}" y="${H - 6}" font-size="10.3" text-anchor="middle" fill="var(--muted)">Trainable encoder parameters (log₁₀ scale &middot; Green: Consensus-distilled students &middot; Violet: 2D-RoPE + Flux Pool &middot; Blue: Scratch narrow/funnels &middot; Terracotta: 21.7M ViT-S/16)</text>`;

    const highlightRows = [
      ...(fullRef ? [{ ...fullRef, label: fullRef.name, param_reduction_x: 1.0 }] : []),
      ...e5.filter((x) => ['micro_consensus_ssl5', 'micro_consensus_all9', 'nano_consensus_ssl5', 'convpico_consensus_ssl5'].includes(x.key)),
      ...e3.filter((x) => ['vit_d48_2drope_flux', 'vit_d16_l6_strict_r1', 'vit_d16_stem_qk32', 'funnel_128_to_16', 'vit_d48_pruned64', 'convnext_pico'].includes(x.key)),
    ];

    panes.pareto.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;margin-bottom:14px;">${s}</svg>
      <div style="display:grid;gap:6px;max-height:310px;overflow-y:auto;border-top:1px solid var(--line);padding-top:10px;">
        ${highlightRows
          .map(
            (r) => `
          <div style="display:grid;grid-template-columns:285px 1fr 275px;gap:10px;align-items:center;padding:5px 0;border-bottom:1px solid var(--line);font-size:11.6px;" class="ap-grid">
            <strong style="color:var(--ink);">${esc(r.label)}</strong>
            <span style="font-family:var(--mono);font-size:10.7px;color:var(--muted);">
              ${r.params_k}K params (${r.param_reduction_x}&times; smaller) &middot; ${r.mflops} MFLOPs &middot; ${r.cpu_latency_ms} ms
            </span>
            <span style="font-family:var(--mono);font-size:10.9px;text-align:right;">
              Med <strong>${r.median_30task_auc.toFixed(3)}</strong> &middot;
              Shift32 <strong style="color:var(--emerald);">${r.shifted_32px_featured_auc.toFixed(3)}</strong> &middot;
              Cons ${r.consensus16_alignment_cos.toFixed(2)}
            </span>
          </div>`
          )
          .join('')}
      </div>
    `;
  }

  function renderBottlenecks() {
    panes.bottlenecks.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1.05fr 0.95fr;gap:22px;align-items:start;">
        <div>
          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Dense hard output bottlenecks (<em>d</em> = 2 &rarr; 32) &amp; physical drop-out ladder
          </div>
          <div style="display:grid;gap:5px;max-height:290px;overflow-y:auto;">
            ${e1
              .map((r) => {
                const m = r.matched_proj;
                const f = r.expanded_proj256;
                return `
                <div style="padding:5px 8px;border:1px solid var(--line);border-radius:6px;font-size:11.1px;font-family:var(--mono);">
                  <div style="display:flex;justify-content:space-between;">
                    <strong style="color:var(--ink);">d = ${r.k}</strong>
                    <span>Med <strong>${m.median_30task_auc.toFixed(3)}</strong> &middot; Tilt ${m.edgeon_auc.toFixed(2)} &middot; Col R&sup2; ${m.colour_gi_r2.toFixed(2)} &middot; Bar ${m.bar_auc.toFixed(2)}</span>
                  </div>
                  ${
                    f
                      ? `<div style="font-size:10.2px;color:var(--warm);margin-top:2px;">
                          SIGReg 2&times;2 folding check: matched proj MLP&minus;Lin = ${m.nonlinear_minus_linear_gap >= 0 ? '+' : ''}${m.nonlinear_minus_linear_gap.toFixed(3)} vs. proj=256 Med ${f.median_30task_auc.toFixed(3)} (MLP&minus;Lin ${f.nonlinear_minus_linear_gap >= 0 ? '+' : ''}${f.nonlinear_minus_linear_gap.toFixed(3)})
                        </div>`
                      : ''
                  }
                </div>`;
              })
              .join('')}
          </div>
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Intermediate 16-D bottlenecks across transformer depth (zero skip bypass)
          </div>
          <div style="display:grid;gap:6px;margin-bottom:14px;">
            ${e2
              .map(
                (r) => `
              <div style="padding:6px 8px;border:1px solid var(--line);border-radius:6px;font-family:var(--mono);font-size:10.7px;">
                <strong style="color:var(--ink);">${esc(r.depth_key)}</strong>:
                384&rarr;16&rarr;384 <strong>${r.mode_a_compress_expand_384.toFixed(3)}</strong> &middot;
                Stay-16ch <strong>${r.mode_b_stay_narrow_16ch.toFixed(3)}</strong> &middot;
                64tok&times;16ch <strong style="color:var(--emerald);">${r.mode_e_foreground_64tok_x_16ch.toFixed(3)}</strong>
              </div>`
              )
              .join('')}
          </div>

          <div style="font-size:12.4px;font-weight:600;color:var(--ink);margin-bottom:6px;">
            Low-rank SVD operators <em>W</em> = <em>AB</em> (operator rank vs. residual activation rank)
          </div>
          <div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:6px;">
            ${e4
              .slice(0, 6)
              .map(
                (r) => `
              <div style="padding:5px;border:1px solid var(--line);border-radius:6px;font-family:var(--mono);font-size:10.3px;text-align:center;">
                <div style="color:var(--muted);">rank k=${r.operator_rank_k}</div>
                <div style="font-weight:700;color:var(--ink);">AUC ${r.svd_posthoc_median_auc.toFixed(3)}</div>
                <div style="color:var(--accent);">PR<sub>out</sub>=${r.output_activation_pr}</div>
              </div>`
              )
              .join('')}
          </div>
        </div>
      </div>
    `;
  }

  function renderSymUniverses() {
    const sym = h5?.sym_lejepa_vs_unstructured;
    const univs = h5?.retrained_observational_universes || [];

    panes.sym_universes.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:start;">
        <div>
          <div style="font-size:12.5px;font-weight:600;color:var(--ink);margin-bottom:8px;">
            Theory-derived equivariant <code>Sym-LeJEPA</code> vs. unstructured bottleneck
          </div>
          ${
            sym
              ? `<div style="font-size:11.6px;color:var(--muted);margin-bottom:10px;">
                  Latent space structured directly from neural-free FITS polar multiplicities:
                  <strong class="num" style="color:var(--ink);">${esc(sym.derived_irrep_structure)}</strong> (${sym.derived_latent_dim}D total)
                </div>
                <div style="display:grid;gap:8px;">
                  ${[
                    ['Sym-LeJEPA (pullback O(2) + radial-RMS)', sym.sym_lejepa, 'var(--emerald)'],
                    ['Unstructured Hard-Bottleneck LeJEPA (matched dim & steps)', sym.unstructured_hard_bottleneck, 'var(--accent)'],
                  ]
                    .map(
                      ([lbl, obj, col]) => `
                    <div style="padding:10px 12px;border:1.4px solid ${col};border-radius:8px;">
                      <strong style="font-size:12.2px;color:var(--ink);display:block;margin-bottom:5px;">${esc(lbl)}</strong>
                      <div style="font-family:var(--mono);font-size:11px;line-height:1.6;">
                        30-task median AUC: <strong>${obj.median_30task_auc.toFixed(3)}</strong> (60-label regime: <strong>${obj.low_60label_median_auc.toFixed(3)}</strong>)<br/>
                        Sky orientation cos(2&nbsp;PA) R&sup2;: <strong style="color:${col};">${obj.orientation_cos2pa_r2.toFixed(3)}</strong> &middot;
                        90&deg; equivariance R&sup2;: <strong>${obj.equivariance_90deg_r2.toFixed(3)}</strong>
                      </div>
                    </div>`
                    )
                    .join('')}
                </div>`
              : `<div style="font-size:12px;color:var(--muted);">Awaiting Workstream H completion&hellip;</div>`
          }
        </div>

        <div style="border-left:1px solid var(--line);padding-left:18px;">
          <div style="font-size:12.5px;font-weight:600;color:var(--ink);margin-bottom:8px;">
            From-scratch retraining across four observational universes
          </div>
          <p style="font-size:11.6px;color:var(--muted);margin:0 0 10px;line-height:1.5;">
            Testing whether independently trained encoders expand their learned representation rank <em>d</em><sub>neural</sub> to match frozen physical Fisher predictions <em>d</em><sub>obs</sub> as instrument PSF, wavelength bands, and SNR improve:
          </p>
          <div style="display:grid;gap:7px;">
            ${univs
              .map(
                (u) => `
              <div style="padding:8px 10px;border:1px solid var(--line);border-radius:8px;font-size:11.5px;">
                <div style="font-weight:600;color:var(--ink);margin-bottom:3px;">${esc(u.label)}</div>
                <div style="font-family:var(--mono);font-size:10.8px;color:var(--muted);display:flex;justify-content:space-between;">
                  <span>Predicted Fisher d<sub>eff</sub> = <strong style="color:var(--warm);">${u.frozen_fisher_pred_d_eff}</strong></span>
                  <span>Neural Rank95 = <strong style="color:var(--accent);">${u.retrained_neural_pca95_rank}D</strong> (PR ${u.retrained_neural_pr}, MLE ${u.retrained_neural_mle_id})</span>
                </div>
              </div>`
              )
              .join('')}
          </div>
        </div>
      </div>
    `;
  }

  function setTab(t) {
    activeTab = panes[t] ? t : 'pareto';
    container.querySelectorAll('[data-exte]').forEach((b) => b.classList.toggle('active', b.dataset.exte === activeTab));
    Object.entries(panes).forEach(([k, el]) => (el.style.display = k === activeTab ? 'block' : 'none'));
    updateTakeaway();
  }

  container.querySelectorAll('[data-exte]').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.exte)));
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'exte' && action === 'tab') setTab(arg);
  });

  renderPareto();
  renderBottlenecks();
  renderSymUniverses();
  updateTakeaway();
}
