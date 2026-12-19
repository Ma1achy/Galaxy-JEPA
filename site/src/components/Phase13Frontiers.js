/**
 * Phase13Frontiers.js — Interactive Chapter 8 Research Studios:
 *   1. mountCrossTelescopeAndPhysics:
 *        - Tab 1: Cross-Telescope Plato's Key (SDSS 2.5m gri <-> Blanco 4.0m DECaLS DR9 grz) + Paired Cutout Gallery
 *        - Tab 2: Quantitative Astrophysical, Radiative & Non-Parametric Grounding (Simard+11, ugriz M_*, SpArcFiRe, Gini-M20/CAS)
 *        - Tab 3: Artefact-Orthogonal PCs 17–64 Astrophysical Anomaly Discovery Engine (with paired SDSS + DECaLS photos)
 *   2. mountCounterfactualsAnd3DFibre:
 *        - Tab 1: Frozen-Latent Counterfactual Image Decoder (Core-16 vs Residual-368 Swaps + Filter w vs Haufe Sigma w Walks)
 *        - Tab 2: 3-D Radiative Viewing-Angle Fibre (Dust-Free vs Edge-On Dust Bending) & Tidal Merger-Stage Clock
 *        - Tab 3: Contrastive Expansion vs LeJEPA Compression Forensics (Block-by-Block Twin Instance-Fingerprint ID)
 *   3. mountTranslationRepairAndMultiSeed:
 *        - Tab 1: Mechanistic Root-Cause & Architectural Repair of the +32 px Positional Shortcut (Image-Space Views + SIGReg)
 *        - Tab 2: Multi-Run 72-Head Circuit Isomorphism, Symmetric LeJEPA<->LeJEPA Transplantation & Training Phase Transitions
 */

/* ========================================================================== */
/* WIDGET 8A: CROSS-TELESCOPE PLATO'S KEY, PHYSICS GROUNDING & ANOMALY ENGINE */
/* ========================================================================== */
export function mountCrossTelescopeAndPhysics(container, p13a) {
  if (!container || !p13a) return;

  const ct = p13a.p13_1_cross_telescope_platos_key;
  const pg = p13a.p13_2_physical_grounding;
  const ad = p13a.p13_3_anomaly_discovery;

  let activeTab = 'xtel';
  const sweepKeys = Object.keys(ct?.sweeps || {});
  let selPair = sweepKeys[0] || 'lejepa_sdss_to_zoobot_decals';
  let showDecalsInAnom = false;
  let physMetric = 'r2';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Cross-Telescope Universality, Quantitative Astrophysics &amp; Zero-Label Anomaly Discovery</h3>
          <p class="fig-sub">
            Testing whether the 16-D Platonic subspace survives <strong>across different telescopes and filter bands</strong> (2.5m SDSS <em>gri</em> &harr; 4.0m Blanco DECaLS <em>grz</em>), recovers quantitative radiative &amp; stellar-mass physics beyond integrated photometry, and isolates genuine rare mergers/rings from telescope artefacts.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-p13a="xtel">1. Cross-Telescope Plato's Key</button>
          <button class="seg-btn" data-p13a="phys">2. Radiative &amp; Stellar Physics</button>
          <button class="seg-btn" data-p13a="anom">3. PCs 17–64 Anomaly Engine</button>
        </div>
      </div>

      <div id="p13aPane_xtel" class="stage-panel"></div>
      <div id="p13aPane_phys" class="stage-panel" style="display:none;"></div>
      <div id="p13aPane_anom" class="stage-panel" style="display:none;"></div>
    </div>
  `;

  const panes = {
    xtel: container.querySelector('#p13aPane_xtel'),
    phys: container.querySelector('#p13aPane_phys'),
    anom: container.querySelector('#p13aPane_anom'),
  };

  container.querySelectorAll('[data-p13a]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-p13a]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      activeTab = btn.dataset.p13a;
      Object.entries(panes).forEach(([k, el]) => {
        el.style.display = k === activeTab ? 'block' : 'none';
      });
    });
  });

  // ---- TAB 1: CROSS-TELESCOPE PLATO'S KEY ----
  function renderXTel() {
    if (!ct) return;
    const sw = ct.sweeps[selPair];
    const rows = sw?.curve || [];
    const maxK = rows.length ? Math.max(...rows.map((r) => r.k)) : 159;

    const W = 860,
      H = 285,
      pL = 66,
      pR = 28,
      pT = 22,
      pB = 52;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (k) => pL + (Math.log2(Math.max(1, k)) / Math.log2(maxK)) * pW;
    const allV = rows.flatMap((r) => [r.procrustes_auc, r.ridge_auc, r.recipient_native_auc]);
    const yMin = Math.max(0.48, Math.min(...allV) - 0.04);
    const yMax = Math.min(1.0, Math.max(...allV) + 0.03);
    const yOf = (v) => pT + (1 - (v - yMin) / Math.max(0.08, yMax - yMin)) * pH;

    let s = `<rect x="${xOf(8)}" y="${pT}" width="${xOf(20) - xOf(8)}" height="${pH}" rx="4" fill="var(--accent-bg)"/>`;
    s += `<text x="${(xOf(8) + xOf(20)) / 2}" y="${pT + 15}" font-size="10.5" font-weight="700" text-anchor="middle" fill="var(--accent)">Cross-Telescope Core (k = 10–16)</text>`;

    for (let ti = 0; ti <= 4; ti++) {
      const v = yMin + (ti / 4) * (yMax - yMin);
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-opacity="0.55" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 8}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    }

    const mk = (fn) => rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.k).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(' ');
    s += `<path d="${mk((r) => r.recipient_native_auc)}" fill="none" stroke="var(--emerald)" stroke-width="2.0" stroke-dasharray="3,3"/>`;
    s += `<path d="${mk((r) => r.ridge_auc)}" fill="none" stroke="var(--warm)" stroke-width="2.3" stroke-dasharray="6,4"/>`;
    s += `<path d="${mk((r) => r.procrustes_auc)}" fill="none" stroke="var(--accent)" stroke-width="3.2"/>`;
    rows.forEach((r) => {
      s += `<circle cx="${xOf(r.k)}" cy="${yOf(r.procrustes_auc)}" r="3.6" fill="var(--accent)"><title>k=${r.k}: Cross-Telescope Procrustes AUC=${r.procrustes_auc}, Cosine=${r.eval_cosine}</title></circle>`;
    });

    if (rows.length) {
      const pk = rows.reduce((b, r) => (r.procrustes_auc > b.procrustes_auc ? r : b), rows[0]);
      const fl = rows[rows.length - 1];
      s += `<circle cx="${xOf(pk.k)}" cy="${yOf(pk.procrustes_auc)}" r="5.5" fill="none" stroke="var(--accent)" stroke-width="2"/>`;
      s += `<text x="${Math.min(W - pR - 95, xOf(pk.k) + 10)}" y="${yOf(pk.procrustes_auc) - 6}" font-size="10.5" font-weight="700" fill="var(--accent)">Peak ${pk.procrustes_auc.toFixed(3)} (k=${pk.k})</text>`;
      s += `<text x="${xOf(fl.k) - 6}" y="${yOf(fl.procrustes_auc) + 15}" font-size="10.2" font-weight="600" text-anchor="end" fill="var(--warm)">High rank k=${fl.k}: ${fl.procrustes_auc.toFixed(3)}</text>`;
    }

    [1, 2, 4, 8, 16, 32, 64, 128, maxK].forEach((k) => {
      if (k <= maxK) {
        s += `<text x="${xOf(k)}" y="${H - pB + 17}" font-size="10.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${k}D</text>`;
      }
    });
    s += `<text x="${pL + pW / 2}" y="${H - 18}" font-size="11.2" font-weight="600" text-anchor="middle" fill="var(--ink)">X-Axis: Retained Subspace Rank k Fitted Across Telescopes (${ct.n_unlabelled_anchors} unlabelled SDSS&harr;DECaLS anchor pairs, log₂ scale)</text>`;
    s += `<text x="${pL + pW / 2}" y="${H - 4}" font-size="10.5" text-anchor="middle" fill="var(--muted)">Solid Blue: Zero-Label Cross-Telescope Procrustes &middot; Dashed Terracotta: Ridge &middot; Dotted Emerald: Deeper DECaLS Recipient Ceiling</text>`;
    s += `<text transform="translate(16, ${pT + pH / 2}) rotate(-90)" font-size="11" font-weight="600" text-anchor="middle" fill="var(--ink)">Y: Deeper DECaLS Truth AUC</text>`;

    panes.xtel.innerHTML = `
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px;">
        ${sweepKeys
          .map(
            (k) =>
              `<button class="chip xt-pchip ${k === selPair ? 'active' : ''}" data-xk="${k}" style="font-size:11.5px;padding:4px 10px;">${ct.sweeps[k].label}</button>`
          )
          .join('')}
      </div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;margin-bottom:14px;">${s}</svg>

      <div style="padding-top:12px;border-top:1px solid var(--line);">
        <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
          <strong style="font-size:13px;color:var(--ink);">Real Paired Cutouts: Shallow 2.5m SDSS (<em>gri</em>, 54s) vs. Deeper 4.0m Blanco DECaLS (<em>grz</em>)</strong>
          <span style="font-size:11.5px;color:var(--muted);font-family:var(--mono);">
            Cross-telescope shift vs low-SNR &rho; = ${ct.depth_shift_correlations.spearman_faint_low_snr}
          </span>
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fill, minmax(195px, 1fr));gap:10px;">
          ${(ct.paired_gallery || [])
            .slice(0, 8)
            .map(
              (g) => `
            <div style="background:var(--surface);border:1px solid var(--line);border-radius:9px;padding:8px;">
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:6px;">
                <div>
                  <img src="data:image/webp;base64,${g.sdss_webp}" alt="SDSS ${g.oid}" style="width:100%;aspect-ratio:1;border-radius:6px;display:block;border:1px solid var(--line-strong);" />
                  <div style="font-size:9.8px;color:var(--muted);text-align:center;margin-top:2px;">SDSS 2.5m (sp ${g.sdss_spiral_pct}%)</div>
                </div>
                <div>
                  <img src="data:image/webp;base64,${g.decals_webp}" alt="DECaLS ${g.oid}" style="width:100%;aspect-ratio:1;border-radius:6px;display:block;border:1.5px solid var(--accent);" />
                  <div style="font-size:9.8px;color:var(--accent);font-weight:600;text-align:center;margin-top:2px;">DECaLS 4m (sp ${g.decals_spiral_pct}%)</div>
                </div>
              </div>
              <div style="font-size:10.8px;font-family:var(--mono);color:var(--ink-body);display:flex;justify-content:space-between;">
                <span>16D cos <strong>${g.cos16_cross_telescope}</strong></span>
                <span>r=${g.mag_r}m</span>
              </div>
            </div>`
            )
            .join('')}
        </div>
      </div>
    `;

    panes.xtel.querySelectorAll('.xt-pchip').forEach((btn) => {
      btn.addEventListener('click', () => {
        selPair = btn.dataset.xk;
        renderXTel();
      });
    });
  }

  // ---- TAB 2: QUANTITATIVE ASTROPHYSICAL & RADIATIVE GROUNDING ----
  function renderPhys() {
    if (!pg?.targets) return;
    panes.phys.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
        <div style="font-size:12.5px;color:var(--ink-body);max-width:640px;">
          Comparing <strong>5-Feature Integrated <em>gri</em> Photometry</strong> (grey) against <strong>True LeJEPA 16-D Core</strong> (blue), <strong>Full 384-D</strong> (cyan outline), and <strong>Supervised Zoobot-S Core-16</strong> (emerald) across 12 independent astrophysical quantities:
        </div>
        <div class="seg-group">
          <button class="seg-btn ${physMetric === 'r2' ? 'active' : ''}" data-pm="r2">Explained Variance (R&sup2;)</button>
          <button class="seg-btn ${physMetric === 'rho' ? 'active' : ''}" data-pm="rho">Rank Correlation (|&rho;|)</button>
        </div>
      </div>
      <div style="display:grid;gap:8px;">
        ${pg.targets
          .map((t) => {
            const getV = (fk) => {
              const raw = t.scores[fk]?.[physMetric] ?? 0;
              return physMetric === 'rho' ? Math.abs(raw) : Math.max(0, raw);
            };
            const vPhot = getV('tabular_phot');
            const vLe16 = getV('c4_lejepa_d4_core16');
            const vLeFull = getV('c4_lejepa_d4_full');
            const vZb16 = getV('zoobot_convnext_small_core16');
            const vMae16 = getV('c3_mae_d4_core16');
            return `
            <div style="background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:10px 14px;">
              <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
                <div>
                  <strong style="font-size:12.8px;color:var(--ink);">${t.label}</strong>
                  <span style="font-size:11px;color:var(--muted);margin-left:6px;">[${t.source} &middot; n=${t.n_test}]</span>
                </div>
                <div style="font-family:var(--mono);font-size:11.5px;">
                  Phot <span style="color:var(--muted);">${vPhot.toFixed(3)}</span> &rarr;
                  <strong style="color:#1e4d7b;">LeJEPA-16D ${vLe16.toFixed(3)}</strong>
                  <span style="color:var(--muted);">(384D ${vLeFull.toFixed(3)})</span> &middot;
                  <span style="color:#186a46;">Zoobot-16D ${vZb16.toFixed(3)}</span> &middot;
                  <span style="color:#8b5fbf;">MAE ${vMae16.toFixed(3)}</span>
                </div>
              </div>
              <div style="position:relative;height:9px;background:var(--stage);border-radius:5px;overflow:hidden;">
                <div style="position:absolute;left:0;top:0;bottom:0;width:${Math.min(100, vPhot * 100).toFixed(1)}%;background:rgba(113,110,104,0.38);border-radius:5px;" title="Tabular Photometry: ${vPhot.toFixed(3)}"></div>
                <div style="position:absolute;left:0;top:1px;bottom:1px;width:${Math.min(100, vLe16 * 100).toFixed(1)}%;background:#1e4d7b;border-radius:4px;opacity:0.88;" title="True LeJEPA Core-16: ${vLe16.toFixed(3)}"></div>
                <div style="position:absolute;left:${Math.min(99, vZb16 * 100).toFixed(1)}%;top:0;bottom:0;width:2.5px;background:#186a46;" title="Zoobot Core-16: ${vZb16.toFixed(3)}"></div>
              </div>
            </div>`;
          })
          .join('')}
      </div>
    `;
    panes.phys.querySelectorAll('[data-pm]').forEach((b) => {
      b.addEventListener('click', () => {
        physMetric = b.dataset.pm;
        renderPhys();
      });
    });
  }

  // ---- TAB 3: ARTEFACT-ORTHOGONAL PCs 17-64 ANOMALY DISCOVERY ENGINE ----
  function renderAnom() {
    if (!ad) return;
    panes.anom.innerHTML = `
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px;" class="ap-grid">
        ${ad.methods
          .map(
            (m) => `
          <div style="background:var(--surface);border:1.5px solid ${m.key === 'artefact_ortho_pc17_64' ? 'var(--accent)' : 'var(--line)'};border-radius:9px;padding:12px 14px;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
              <strong style="font-size:12.8px;color:var(--ink);">${m.label}</strong>
              <span class="verdict ${m.key === 'artefact_ortho_pc17_64' ? 'v-sup' : 'v-par'}">${m.enrichment_lift_50}&times; lift</span>
            </div>
            <div style="font-size:11.5px;font-family:var(--mono);margin-bottom:4px;display:flex;justify-content:space-between;">
              <span style="color:#186a46;">True Astro P@50: <strong>${m.precision_at_50_pct}%</strong> (P@100: ${m.precision_at_100_pct}%)</span>
              <span style="color:var(--warm);">Star/Artefact Hijack: <strong>${m.artefact_hijack_at_50_pct}%</strong></span>
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:6px;">
              <div style="height:7px;background:var(--stage);border-radius:4px;overflow:hidden;" title="Astrophysical Precision@50">
                <div style="width:${m.precision_at_50_pct}%;height:100%;background:#186a46;"></div>
              </div>
              <div style="height:7px;background:var(--stage);border-radius:4px;overflow:hidden;" title="Star/Artefact Contamination@50">
                <div style="width:${m.artefact_hijack_at_50_pct}%;height:100%;background:var(--warm);"></div>
              </div>
            </div>
          </div>`
          )
          .join('')}
      </div>

      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;padding-top:10px;border-top:1px solid var(--line);">
        <strong style="font-size:13px;color:var(--ink);">Top-6 Raw Mahalanobis Outliers vs. Top-6 Artefact-Orthogonal PCs 17–64 Discoveries</strong>
        <button id="anomToggleSurvey" class="chip ${showDecalsInAnom ? 'active' : ''}" style="font-size:11.5px;padding:4px 10px;">
          Showing: ${showDecalsInAnom ? 'Deeper Blanco 4m DECaLS (grz)' : 'Original SDSS 2.5m (gri)'} &middot; Click to Switch
        </button>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;" class="ap-grid">
        <div>
          <div style="font-size:11.5px;font-weight:700;color:var(--warm);text-transform:uppercase;letter-spacing:0.04em;margin-bottom:8px;">
            Baseline: Full-Space Mahalanobis Top-6
          </div>
          <div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:8px;">
            ${(ad.top_mahalanobis_cards || [])
              .map((c) => {
                const src = showDecalsInAnom && c.decals_webp ? c.decals_webp : c.sdss_webp;
                return `
                <div style="background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:6px;">
                  <img src="data:image/webp;base64,${src}" alt="${c.oid}" style="width:100%;aspect-ratio:1;border-radius:6px;display:block;border:1.5px solid ${c.is_true_astro ? '#186a46' : 'var(--warm)'};margin-bottom:4px;" />
                  <div style="font-size:10.2px;font-weight:700;color:${c.is_true_astro ? '#186a46' : 'var(--warm)'};line-height:1.25;">${c.tag}</div>
                  <div style="font-size:9.8px;color:var(--muted);font-family:var(--mono);">Odd ${c.odd_pct}% &middot; Star ${c.star_pct}%</div>
                </div>`;
              })
              .join('')}
          </div>
        </div>

        <div>
          <div style="font-size:11.5px;font-weight:700;color:#186a46;text-transform:uppercase;letter-spacing:0.04em;margin-bottom:8px;">
            Ours: Artefact-Orthogonal PCs 17–64 + Plato's Key Top-6
          </div>
          <div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:8px;">
            ${(ad.top_ours_cards || [])
              .map((c) => {
                const src = showDecalsInAnom && c.decals_webp ? c.decals_webp : c.sdss_webp;
                return `
                <div style="background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:6px;">
                  <img src="data:image/webp;base64,${src}" alt="${c.oid}" style="width:100%;aspect-ratio:1;border-radius:6px;display:block;border:1.5px solid ${c.is_true_astro ? '#186a46' : 'var(--warm)'};margin-bottom:4px;" />
                  <div style="font-size:10.2px;font-weight:700;color:${c.is_true_astro ? '#186a46' : 'var(--warm)'};line-height:1.25;">${c.tag}</div>
                  <div style="font-size:9.8px;color:var(--muted);font-family:var(--mono);">Odd ${c.odd_pct}% &middot; Merger ${c.merger_pct}%</div>
                </div>`;
              })
              .join('')}
          </div>
        </div>
      </div>
    `;
    panes.anom.querySelector('#anomToggleSurvey')?.addEventListener('click', () => {
      showDecalsInAnom = !showDecalsInAnom;
      renderAnom();
    });
  }

  renderXTel();
  renderPhys();
  renderAnom();
}

/* ========================================================================== */
/* WIDGET 8B: COUNTERFACTUAL DECODER, 3D VIEWING FIBRE & CONTRASTIVE DEPTH    */
/* ========================================================================== */
export function mountCounterfactualsAnd3DFibre(container, p13b) {
  if (!container || !p13b) return;

  const cd = p13b.p13_5_counterfactual_decoder;
  const fb = p13b.p13_6_3d_fibre_and_merger_clock;
  const df = p13b.p13_4_depth_expansion_forensics;

  let activeTab = 'dec';
  let swapIdx = 0;
  let walkIdx = 0;
  let showDustyFrames = true;
  let depthMetric = 'twin_fingerprint_id_pct_by_block';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Visual Counterfactual Decoding, 3-D Viewing-Angle Fibres &amp; Contrastive Depth Expansion</h3>
          <p class="fig-sub">
            Visualising what frozen <code>Core-16</code> vs <code>Residual-368</code> swaps and <strong>Filter (<em>w</em>) vs. Haufe (&Sigma;<em>w</em>)</strong> walks look like when decoded back into FITS pixel space, testing 3-D radiative inclination fibres &amp; tidal merger clocks, and explaining why MoCo-v3 expands dimensionality in late blocks.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-p13b="dec">1. Counterfactual Image Decoder</button>
          <button class="seg-btn" data-p13b="fibre">2. 3-D Viewing Fibre &amp; Merger Clock</button>
          <button class="seg-btn" data-p13b="depth">3. Contrastive Twin-Fingerprint ID</button>
        </div>
      </div>

      <div id="p13bPane_dec" class="stage-panel"></div>
      <div id="p13bPane_fibre" class="stage-panel" style="display:none;"></div>
      <div id="p13bPane_depth" class="stage-panel" style="display:none;"></div>
    </div>
  `;

  const panes = {
    dec: container.querySelector('#p13bPane_dec'),
    fibre: container.querySelector('#p13bPane_fibre'),
    depth: container.querySelector('#p13bPane_depth'),
  };

  container.querySelectorAll('[data-p13b]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-p13b]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      activeTab = btn.dataset.p13b;
      Object.entries(panes).forEach(([k, el]) => {
        el.style.display = k === activeTab ? 'block' : 'none';
      });
    });
  });

  // ---- TAB 1: COUNTERFACTUAL DECODER ----
  function renderDec() {
    if (!cd) return;
    const sw = cd.swaps[swapIdx] || cd.swaps[0];
    const wk = cd.walks[walkIdx] || cd.walks[0];

    const swapStages = [
      ['Real Galaxy A', sw.real_a, 'var(--ink)'],
      ['Decoded A (CoreA+ResA)', sw.dec_a, 'var(--muted)'],
      ['Core-16 from B + Res from A', sw.coreB_resA, '#1e4d7b'],
      ['Core-16 from A + Res from B', sw.coreA_resB, '#186a46'],
      ['Decoded B (CoreB+ResB)', sw.dec_b, 'var(--muted)'],
      ['Real Galaxy B', sw.real_b, 'var(--ink)'],
    ];

    panes.dec.innerHTML = `
      <div style="margin-bottom:16px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
          <strong style="font-size:13.5px;color:var(--ink);">A. Frozen-Latent Core-16 vs. Residual-368 Visual Interchange</strong>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${cd.swaps
              .map(
                (s, idx) =>
                  `<button class="chip cd-schip ${idx === swapIdx ? 'active' : ''}" data-si="${idx}" style="font-size:11px;padding:3px 9px;">Pair ${idx + 1}: ${s.title}</button>`
              )
              .join('')}
          </div>
        </div>
        <div style="display:grid;grid-template-columns:repeat(6, minmax(0, 1fr));gap:10px;">
          ${swapStages
            .map(
              ([lbl, b64, col]) => `
            <div style="background:var(--surface);border:1.5px solid ${col};border-radius:8px;padding:7px;text-align:center;">
              <img src="data:image/webp;base64,${b64}" alt="${lbl}" style="width:100%;aspect-ratio:1;border-radius:6px;display:block;margin-bottom:5px;" />
              <div style="font-size:10.5px;font-weight:700;color:${col};line-height:1.25;">${lbl}</div>
            </div>`
            )
            .join('')}
        </div>
      </div>

      <div style="padding-top:14px;border-top:1px solid var(--line);">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
          <div>
            <strong style="font-size:13.5px;color:var(--ink);">B. Visualising Raw Probe Filter Walk (<em>w</em>) vs. Haufe Generative Pattern Walk (&Sigma;<em>w</em>)</strong>
            <div style="font-size:11.5px;color:var(--muted);">
              <code>cos(w, &Sigma;w) = ${wk.cos_filter_haufe}</code> &middot; Notice how walking along <em>w</em> explodes off-manifold (Mahalanobis <strong>${wk.mahal_filter[4]}</strong>), whereas walking along &Sigma;<em>w</em> stays inside the real galaxy cloud (Mahalanobis <strong>${wk.mahal_haufe[4]}</strong>)!
            </div>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${cd.walks
              .map(
                (w, idx) =>
                  `<button class="chip cd-wchip ${idx === walkIdx ? 'active' : ''}" data-wi="${idx}" style="font-size:11px;padding:3px 9px;">${w.label.split(' (')[0]}</button>`
              )
              .join('')}
          </div>
        </div>

        <div style="display:grid;grid-template-columns:165px repeat(5, minmax(0, 1fr));gap:8px;align-items:center;margin-bottom:8px;">
          <div style="font-size:11.5px;font-weight:700;color:var(--warm);">Raw Filter Walk (<em>z</em>₀ + &alpha;<em>w</em>)<br/><span style="font-weight:400;color:var(--muted);">Leaves 16-D manifold</span></div>
          ${wk.frames_filter
            .map(
              (b64, i) => `
            <div style="text-align:center;background:var(--surface);padding:5px;border-radius:7px;border:1px solid var(--line);">
              <img src="data:image/webp;base64,${b64}" style="width:100%;aspect-ratio:1;border-radius:5px;display:block;" />
              <div style="font-size:10px;font-family:var(--mono);color:var(--warm);margin-top:3px;">${wk.alphas[i] >= 0 ? '+' : ''}${wk.alphas[i]}&sigma; (d_M=${wk.mahal_filter[i]})</div>
            </div>`
            )
            .join('')}
        </div>

        <div style="display:grid;grid-template-columns:165px repeat(5, minmax(0, 1fr));gap:8px;align-items:center;">
          <div style="font-size:11.5px;font-weight:700;color:#186a46;">Haufe Pattern Walk (<em>z</em>₀ + &alpha;&Sigma;<em>w</em>)<br/><span style="font-weight:400;color:var(--muted);">On-manifold physical walk</span></div>
          ${wk.frames_haufe
            .map(
              (b64, i) => `
            <div style="text-align:center;background:var(--surface);padding:5px;border-radius:7px;border:1.5px solid #186a46;">
              <img src="data:image/webp;base64,${b64}" style="width:100%;aspect-ratio:1;border-radius:5px;display:block;" />
              <div style="font-size:10px;font-family:var(--mono);color:#186a46;margin-top:3px;">${wk.alphas[i] >= 0 ? '+' : ''}${wk.alphas[i]}&sigma; (d_M=${wk.mahal_haufe[i]})</div>
            </div>`
            )
            .join('')}
        </div>
      </div>
    `;

    panes.dec.querySelectorAll('.cd-schip').forEach((b) =>
      b.addEventListener('click', () => {
        swapIdx = Number(b.dataset.si);
        renderDec();
      })
    );
    panes.dec.querySelectorAll('.cd-wchip').forEach((b) =>
      b.addEventListener('click', () => {
        walkIdx = Number(b.dataset.wi);
        renderDec();
      })
    );
  }

  // ---- TAB 2: 3D RADIATIVE VIEWING-ANGLE FIBRE & TIDAL MERGER CLOCK ----
  function renderFibre() {
    if (!fb) return;
    const fClean = fb.lejepa_2d_fibre?.fibre_2d_clean || [];
    const fDusty = fb.lejepa_2d_fibre?.fibre_2d_dusty || [];
    const incs = fb.inclinations_deg || [];
    const dts = fb.merger_epochs_myr || [];
    const leStats = fb.models?.c4_lejepa_d4;

    // Left SVG: 2D Fibre Bend under Edge-On Dust Lane
    let sF = '';
    if (fClean.length && fDusty.length) {
      const xs = [...fClean.map((p) => p[0]), ...fDusty.map((p) => p[0])];
      const ys = [...fClean.map((p) => p[1]), ...fDusty.map((p) => p[1])];
      const xMin = Math.min(...xs) - 0.5,
        xMax = Math.max(...xs) + 0.6;
      const yMin = Math.min(...ys) - 0.5,
        yMax = Math.max(...ys) + 0.6;
      const W1 = 410,
        H1 = 230,
        pL = 50,
        pR = 24,
        pT = 20,
        pB = 44;
      const xOf = (v) => pL + ((v - xMin) / Math.max(0.1, xMax - xMin)) * (W1 - pL - pR);
      const yOf = (v) => pT + (1 - (v - yMin) / Math.max(0.1, yMax - yMin)) * (H1 - pT - pB);

      const mkP = (pts) => pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(p[0]).toFixed(1)},${yOf(p[1]).toFixed(1)}`).join(' ');
      sF += `<path d="${mkP(fClean)}" fill="none" stroke="#1e4d7b" stroke-width="2.6" stroke-dasharray="5,3"/>`;
      sF += `<path d="${mkP(fDusty)}" fill="none" stroke="#c86d3b" stroke-width="3.0"/>`;
      fClean.forEach((p, i) => {
        sF += `<circle cx="${xOf(p[0])}" cy="${yOf(p[1])}" r="3.2" fill="#1e4d7b"/>`;
        sF += `<circle cx="${xOf(fDusty[i][0])}" cy="${yOf(fDusty[i][1])}" r="3.6" fill="#c86d3b"/>`;
        if (i === 0 || i === 6 || i === fClean.length - 1) {
          sF += `<text x="${xOf(fDusty[i][0]) + 6}" y="${yOf(fDusty[i][1]) - 5}" font-size="9.5" font-weight="700" fill="var(--ink)">${incs[i]}&deg;</text>`;
        }
      });
      sF += `<text x="${(pL + W1 - pR) / 2}" y="${H1 - 16}" font-size="10.2" font-weight="600" text-anchor="middle" fill="var(--ink)">X-Axis: Primary 3-D Inclination Fibre Coordinate (Core-16)</text>`;
      sF += `<text x="${(pL + W1 - pR) / 2}" y="${H1 - 3}" font-size="9.6" text-anchor="middle" fill="var(--muted)">Dashed Blue: Dust-Free (&tau;_V=0) &middot; Solid Terracotta: Edge-On Dust Lane (&tau;_V=2.2)</text>`;
      sF += `<text transform="translate(14, ${(pT + H1 - pB) / 2}) rotate(-90)" font-size="10" font-weight="600" text-anchor="middle" fill="var(--ink)">Y: Dust Extinction Deflection</text>`;
      sF = `<svg viewBox="0 0 ${W1} ${H1}" style="width:100%;height:auto;display:block;">${sF}</svg>`;
    }

    // Right SVG: Tidal Merger Clock (PCs 17-64 vs Core-16 Relative Energy across -300 -> +450 Myr)
    let sM = '';
    if (leStats) {
      const c16 = leStats.merger_core16_rel_energy;
      const r48 = leStats.merger_pc17_64_rel_energy;
      const W2 = 410,
        H2 = 230,
        pL = 52,
        pR = 20,
        pT = 20,
        pB = 44;
      const yMax = Math.max(...c16, ...r48, 1.4) + 0.15;
      const yMin = Math.min(...c16, ...r48, 0.85) - 0.08;
      const xOf = (dt) => pL + ((dt + 300) / 750) * (W2 - pL - pR);
      const yOf = (v) => pT + (1 - (v - yMin) / (yMax - yMin)) * (H2 - pT - pB);

      [1.0, 1.5, 2.0, 2.5].forEach((v) => {
        if (v >= yMin && v <= yMax) {
          sM += `<line x1="${pL}" y1="${yOf(v)}" x2="${W2 - pR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-dasharray="3,3"/>`;
          sM += `<text x="${pL - 6}" y="${yOf(v) + 3.5}" font-size="9.5" text-anchor="end" fill="var(--muted)">${v.toFixed(1)}&times;</text>`;
        }
      });
      const mkT = (arr) => arr.map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(dts[i]).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
      sM += `<path d="${mkT(c16)}" fill="none" stroke="#1e4d7b" stroke-width="2.4" stroke-dasharray="4,3"/>`;
      sM += `<path d="${mkT(r48)}" fill="none" stroke="#c86d3b" stroke-width="3.1"/>`;
      r48.forEach((v, i) => {
        sM += `<circle cx="${xOf(dts[i])}" cy="${yOf(v)}" r="3.4" fill="#c86d3b"/>`;
      });
      [-300, -120, 45, 195, 325, 450].forEach((dt) => {
        sM += `<text x="${xOf(dt)}" y="${H2 - pB + 15}" font-size="9.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${dt > 0 ? '+' : ''}${dt}</text>`;
      });
      sM += `<text x="${(pL + W2 - pR) / 2}" y="${H2 - 16}" font-size="10.2" font-weight="600" text-anchor="middle" fill="var(--ink)">X-Axis: Dynamical Encounter Time &Delta;t (Myr from 1st Pericentre)</text>`;
      sM += `<text x="${(pL + W2 - pR) / 2}" y="${H2 - 3}" font-size="9.6" text-anchor="middle" fill="var(--muted)">Solid Terracotta: Residual PCs 17–64 &middot; Dashed Blue: Common Core-16</text>`;
      sM += `<text transform="translate(14, ${(pT + H2 - pB) / 2}) rotate(-90)" font-size="10" font-weight="600" text-anchor="middle" fill="var(--ink)">Y: Subspace Energy vs t₀</text>`;
      sM = `<svg viewBox="0 0 ${W2} ${H2}" style="width:100%;height:auto;display:block;">${sM}</svg>`;
    }

    panes.fibre.innerHTML = `
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:14px;" class="ap-grid">
        <div style="background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
            <strong style="font-size:12.5px;color:var(--ink);">3-D Viewing-Angle Fibre (|cos(inc, B/T)| = ${leStats?.inc_bt_abs_cos})</strong>
            <button id="fbDustBtn" class="chip active" style="font-size:10.5px;padding:2px 8px;">${showDustyFrames ? 'Dusty (τ_V=2.2)' : 'Dust-Free (τ_V=0)'}</button>
          </div>
          ${sF}
          <div style="display:grid;grid-template-columns:repeat(6, 1fr);gap:5px;margin-top:8px;">
            ${(fb.fibre_frames || [])
              .map(
                (fr) => `
              <div style="text-align:center;">
                <img src="data:image/webp;base64,${showDustyFrames ? fr.dusty_webp : fr.clean_webp}" style="width:100%;aspect-ratio:1;border-radius:5px;display:block;" />
                <div style="font-size:9.5px;font-family:var(--mono);color:var(--muted);margin-top:2px;">${fr.inc_deg}&deg;</div>
              </div>`
              )
              .join('')}
          </div>
        </div>

        <div style="background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:12px;">
          <div style="margin-bottom:6px;">
            <strong style="font-size:12.5px;color:var(--ink);">Dynamical Tidal Merger Clock in Residual PCs 17–64</strong>
          </div>
          ${sM}
          <div style="display:grid;grid-template-columns:repeat(6, 1fr);gap:5px;margin-top:8px;">
            ${(fb.merger_frames || [])
              .map(
                (fr) => `
              <div style="text-align:center;">
                <img src="data:image/webp;base64,${fr.webp}" style="width:100%;aspect-ratio:1;border-radius:5px;display:block;" />
                <div style="font-size:9px;font-family:var(--mono);color:var(--muted);margin-top:2px;">${fr.dt_myr > 0 ? '+' : ''}${fr.dt_myr}Myr</div>
              </div>`
              )
              .join('')}
          </div>
        </div>
      </div>
    `;
    panes.fibre.querySelector('#fbDustBtn')?.addEventListener('click', () => {
      showDustyFrames = !showDustyFrames;
      renderFibre();
    });
  }

  // ---- TAB 3: CONTRASTIVE DEPTH EXPANSION FORENSICS ----
  function renderDepth() {
    if (!df?.models) return;
    const mDefs = [
      ['c4_lejepa_d4', 'True LeJEPA', '#1e4d7b', 3.1],
      ['c2_moco_d4', 'MoCo-v3 (Contrastive)', '#186a46', 2.8],
      ['b1_beta0', 'No-SIGReg (β=0)', '#716e68', 2.0],
      ['c1_ijepa_d4', 'I-JEPA', '#c86d3b', 2.2],
      ['c3_mae_d4', 'MAE', '#8b5fbf', 2.2],
    ];
    const yLabels = {
      twin_fingerprint_id_pct_by_block: 'Y: Twin-Fingerprint Retrieval Top-1 (%)',
      erank_by_block: 'Y: Effective Rank erank(Z_ℓ)',
      res368_var_pct_by_block: 'Y: Variance Outside Core-16 (%)',
    };

    const allVals = mDefs.flatMap(([k]) => df.models[k]?.[depthMetric] || []);
    const yMin = 0;
    const yMax = Math.max(...allVals, 10) * 1.08;
    const W = 840,
      H = 275,
      pL = 66,
      pR = 148,
      pT = 20,
      pB = 50;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (b) => pL + (b / 11) * pW;
    const yOf = (v) => pT + (1 - (v - yMin) / (yMax - yMin)) * pH;

    let s = '';
    for (let ti = 0; ti <= 4; ti++) {
      const v = yMin + (ti / 4) * (yMax - yMin);
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 8}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v.toFixed(0)}</text>`;
    }
    if (depthMetric === 'twin_fingerprint_id_pct_by_block') {
      s += `<line x1="${pL}" y1="${yOf(4.8)}" x2="${W - pR}" y2="${yOf(4.8)}" stroke="var(--warm)" stroke-width="1.4" stroke-dasharray="5,3"/>`;
      s += `<text x="${pL + 8}" y="${yOf(4.8) - 5}" font-size="10" fill="var(--warm)" font-weight="600">Random chance among 21 morphological twins (4.8%)</text>`;
    }

    const endLbls = [];
    mDefs.forEach(([k, lbl, col, lw]) => {
      const ys = df.models[k]?.[depthMetric];
      if (!ys) return;
      const d = ys.map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
      s += `<path d="${d}" fill="none" stroke="${col}" stroke-width="${lw}"/>`;
      ys.forEach((v, i) => {
        s += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="3.4" fill="${col}"><title>${lbl} @ b${i}: ${v}</title></circle>`;
      });
      endLbls.push({ lbl: lbl.split(' (')[0], col, y: yOf(ys[11]), val: ys[11] });
    });
    endLbls.sort((a, b) => a.y - b.y);
    for (let i = 1; i < endLbls.length; i++) {
      if (endLbls[i].y - endLbls[i - 1].y < 14) endLbls[i].y = endLbls[i - 1].y + 14;
    }
    endLbls.forEach((e) => {
      s += `<text x="${W - pR + 10}" y="${e.y + 4}" font-size="11" font-weight="700" fill="${e.col}">${e.lbl} (${e.val})</text>`;
    });
    for (let b = 0; b <= 11; b++) {
      s += `<text x="${xOf(b)}" y="${H - pB + 17}" font-size="10.8" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">b${b}</text>`;
    }
    s += `<text x="${pL + pW / 2}" y="${H - 12}" font-size="11.2" font-weight="600" text-anchor="middle" fill="var(--ink)">X-Axis: Vision Transformer Block Depth (b0 &rarr; b11)</text>`;
    s += `<text transform="translate(16, ${pT + pH / 2}) rotate(-90)" font-size="11" font-weight="600" text-anchor="middle" fill="var(--ink)">${yLabels[depthMetric]}</text>`;

    panes.depth.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
        <div style="font-size:12.5px;color:var(--ink-body);max-width:560px;">
          Testing whether residual dimensions (<code>PCs 17–384</code>) act as per-galaxy <strong>instance fingerprints</strong> distinguishing an augmented view of galaxy <em>i</em> from its 20 closest morphological twins:
        </div>
        <div class="seg-group">
          <button class="seg-btn ${depthMetric === 'twin_fingerprint_id_pct_by_block' ? 'active' : ''}" data-dm="twin_fingerprint_id_pct_by_block">Twin-Fingerprint ID (%)</button>
          <button class="seg-btn ${depthMetric === 'erank_by_block' ? 'active' : ''}" data-dm="erank_by_block">Effective Rank (erank)</button>
          <button class="seg-btn ${depthMetric === 'res368_var_pct_by_block' ? 'active' : ''}" data-dm="res368_var_pct_by_block">Residual Variance (%)</button>
        </div>
      </div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${s}</svg>
    `;
    panes.depth.querySelectorAll('[data-dm]').forEach((b) =>
      b.addEventListener('click', () => {
        depthMetric = b.dataset.dm;
        renderDepth();
      })
    );
  }

  renderDec();
  renderFibre();
  renderDepth();
}

/* ========================================================================== */
/* WIDGET 8C: TRANSLATION-SHORTCUT REPAIR & MULTI-SEED CIRCUIT ISOMORPHISM    */
/* ========================================================================== */
export function mountTranslationRepairAndMultiSeed(container, p13c) {
  if (!container || !p13c) return;

  const tr = p13c.p13_7_translation_repair;
  const ms = p13c.p13_8_multirun_and_transitions;

  let activeTab = 'repair';

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Fixing the +32 px Positional Shortcut &amp; Multi-Seed Circuit Emergence</h3>
          <p class="fig-sub">
            Tracing True LeJEPA's centre-position shortcut (<code>&alpha; = 0.100</code>) to its exact 6-line token-gather root cause, testing an <strong>Image-Space Off-Centre Translation + SIGReg repair</strong>, and auditing 72-head circuit isomorphism &amp; symmetric transplantation across independent LeJEPA training runs.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-p13c="repair">1. Translation-Equivariant Repair</button>
          <button class="seg-btn" data-p13c="multiseed">2. Multi-Run Circuits &amp; Phase Transitions</button>
        </div>
      </div>

      <div id="p13cPane_repair" class="stage-panel"></div>
      <div id="p13cPane_multiseed" class="stage-panel" style="display:none;"></div>
    </div>
  `;

  const panes = {
    repair: container.querySelector('#p13cPane_repair'),
    multiseed: container.querySelector('#p13cPane_multiseed'),
  };

  container.querySelectorAll('[data-p13c]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-p13c]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      activeTab = btn.dataset.p13c;
      Object.entries(panes).forEach(([k, el]) => {
        el.style.display = k === activeTab ? 'block' : 'none';
      });
    });
  });

  // ---- TAB 1: TRANSLATION REPAIR ----
  if (tr?.arms) {
    panes.repair.innerHTML = `
      <div style="padding:10px 14px;border-radius:8px;background:var(--accent-bg);border-left:3px solid var(--accent);font-size:12.5px;line-height:1.55;color:var(--ink-body);margin-bottom:14px;">
        <strong>Root-Cause Identified (<code>${tr.root_cause_code_ref}</code>):</strong> Original LeJEPA added fixed 2-D sin-cos positional embeddings on the unshifted full frame <em>before</em> slicing sub-window views, so galaxy starlight always carried central coordinates <code>(6..9, 6..9)</code>. Translating views by <code>&pm;56 px</code> in image space <em>before</em> patch embedding (learned positional gate <code>${tr.learned_pos_embed_gate}</code>) restores off-centre stability while keeping 0% Darcet sky registers:
      </div>
      <div style="display:grid;gap:12px;">
        ${tr.arms
          .map((a) => {
            const isRep = a.key === 'repaired_lejepa';
            const col = isRep ? '#1e4d7b' : a.key === 'moco_v3' ? '#186a46' : 'var(--warm)';
            return `
            <div style="background:var(--surface);border:${isRep ? '2px solid #1e4d7b' : '1px solid var(--line)'};border-radius:9px;padding:13px 16px;">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
                <strong style="font-size:13.5px;color:var(--ink);">${a.label}</strong>
                <span style="font-family:var(--mono);font-size:12px;color:var(--ink-body);">
                  Centred AUC <strong>${a.centred_auc.toFixed(3)}</strong> &middot;
                  +32px AUC <strong>${a.shifted_32px_auc.toFixed(3)}</strong> (r=<strong>${a.shifted_32px_r.toFixed(3)}</strong>) &middot;
                  +48px r=<strong>${a.shifted_48px_r.toFixed(3)}</strong> &middot;
                  Tracking &alpha;=<strong>${a.object_tracking_alpha.toFixed(3)}</strong> &middot;
                  Sky Reg <strong>${a.darcet_sky_outlier_pct}%</strong>
                </span>
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
                <div>
                  <div style="font-size:10.8px;color:var(--muted);margin-bottom:3px;">+32 px Displaced Prediction Stability (Pearson r)</div>
                  <div style="height:8px;background:var(--stage);border-radius:4px;overflow:hidden;">
                    <div style="width:${Math.max(3, Math.min(100, a.shifted_32px_r * 100)).toFixed(1)}%;height:100%;background:${col};"></div>
                  </div>
                </div>
                <div>
                  <div style="font-size:10.8px;color:var(--muted);margin-bottom:3px;">Attention Centroid Object-Tracking (&alpha;)</div>
                  <div style="height:8px;background:var(--stage);border-radius:4px;overflow:hidden;">
                    <div style="width:${Math.max(3, Math.min(100, Math.max(0, a.object_tracking_alpha) * 100)).toFixed(1)}%;height:100%;background:${col};"></div>
                  </div>
                </div>
              </div>
            </div>`;
          })
          .join('')}
      </div>
    `;
  }

  // ---- TAB 2: MULTI-SEED CIRCUITS & PHASE TRANSITIONS ----
  if (ms) {
    const tl = ms.phase_transition_timeline || [];
    const W = 500,
      H = 245,
      pL = 54,
      pR = 20,
      pT = 20,
      pB = 46;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (ep) => pL + ((ep - 0.25) / 3.75) * pW;
    const yOf = (v) => pT + (1 - Math.max(0, Math.min(1, v))) * pH;

    let s = '';
    [0.2, 0.4, 0.6, 0.8, 1.0].forEach((v) => {
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 6}" y="${yOf(v) + 3.5}" font-size="9.5" text-anchor="end" fill="var(--muted)">${v.toFixed(1)}</text>`;
    });

    if (tl.length) {
      const mk = (fn) => tl.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.epoch).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(' ');
      s += `<path d="${mk((r) => r.straightness_inclination)}" fill="none" stroke="#1e4d7b" stroke-width="2.8"/>`;
      s += `<path d="${mk((r) => r.merger_pc17_48_auc)}" fill="none" stroke="#186a46" stroke-width="2.4"/>`;
      s += `<path d="${mk((r) => r.straightness_bar)}" fill="none" stroke="#c86d3b" stroke-width="2.3" stroke-dasharray="5,3"/>`;
      s += `<path d="${mk((r) => Math.max(0, r.object_tracking_alpha))}" fill="none" stroke="#8b5fbf" stroke-width="2.2" stroke-dasharray="2,2"/>`;
      tl.forEach((r) => {
        s += `<circle cx="${xOf(r.epoch)}" cy="${yOf(r.straightness_inclination)}" r="3.2" fill="#1e4d7b"/>`;
      });
      [0.25, 1.0, 2.0, 3.0, 4.0].forEach((ep) => {
        s += `<text x="${xOf(ep)}" y="${H - pB + 15}" font-size="9.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${ep}ep</text>`;
      });
    }
    s += `<text x="${pL + pW / 2}" y="${H - 16}" font-size="10.2" font-weight="600" text-anchor="middle" fill="var(--ink)">X-Axis: Pretraining Checkpoint (0.25 &rarr; 4.0 Epochs)</text>`;
    s += `<text x="${pL + pW / 2}" y="${H - 3}" font-size="9.3" text-anchor="middle" fill="var(--muted)">Blue: Inclination Straightness &middot; Emerald: PC17–48 Merger AUC &middot; Dashed: Bar Str &middot; Dotted: Tracking &alpha;</text>`;
    s += `<text transform="translate(14, ${pT + pH / 2}) rotate(-90)" font-size="10" font-weight="600" text-anchor="middle" fill="var(--ink)">Y: Metric Score (0 &rarr; 1)</text>`;

    const st = ms.symmetric_transplantation_pct;
    const hi = ms.head_circuit_isomorphism;
    panes.multiseed.innerHTML = `
      <div style="display:grid;grid-template-columns:0.92fr 1.08fr;gap:18px;align-items:start;" class="ap-grid">
        <div style="background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px;">
          <strong style="font-size:13px;color:var(--ink);display:block;margin-bottom:8px;">Symmetric Same-Objective vs. Asymmetric Cross-Objective Transplantation</strong>
          <div style="font-size:12px;color:var(--muted);margin-bottom:10px;">
            Between two independent True LeJEPA runs (<code>c4_lejepa_d4</code> &harr; <code>d1_lejepa_12ep</code>), Block-6 concept transplantation succeeds <strong>symmetrically in both directions</strong>, whereas cross-objective <code>MoCo-v3</code> &amp; collapsed Phase-4 <code>b3</code> fail in reverse:
          </div>
          ${[
            ['True LeJEPA (Run c4) → True LeJEPA (Run d1)', st.lejepa_c4_to_lejepa_d1 ?? st.lejepa_c4_to_lejepa_b3, '#1e4d7b'],
            ['True LeJEPA (Run d1) → True LeJEPA (Run c4)', st.lejepa_d1_to_lejepa_c4 ?? st.lejepa_b3_to_lejepa_c4, '#1e4d7b'],
            ['True LeJEPA (Run c4) → MoCo-v3 (Contrastive)', st.lejepa_c4_to_moco_v3, '#186a46'],
            ['MoCo-v3 (Contrastive) → True LeJEPA (Run c4)', st.moco_v3_to_lejepa_c4, 'var(--warm)'],
          ]
            .map(
              ([lbl, pct, col]) => `
            <div style="margin:8px 0;">
              <div style="display:flex;justify-content:space-between;font-size:11.8px;margin-bottom:2px;">
                <span>${lbl}</span>
                <strong style="font-family:var(--mono);color:${col};">${pct}% gap bridged</strong>
              </div>
              <div style="height:7px;background:var(--stage);border-radius:4px;overflow:hidden;">
                <div style="width:${Math.max(3, Math.min(100, Math.max(0, pct)))}%;height:100%;background:${col};"></div>
              </div>
            </div>`
            )
            .join('')}

          <div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--line);font-size:11.8px;line-height:1.55;">
            <strong>72-Head Hungarian Circuit Isomorphism:</strong><br/>
            &bull; Independent True LeJEPA Runs (<code>c4</code> vs <code>d1</code>): <strong class="num">${hi.lejepa_c4_vs_d1_layerwise ?? hi.lejepa_c4_vs_lejepa_b3_layerwise}</strong> (72-head global <span class="num">${hi.lejepa_c4_vs_d1_global72 ?? hi.lejepa_c4_vs_lejepa_b3_global72}</span>)<br/>
            &bull; True LeJEPA vs Contrastive MoCo-v3: <strong class="num">${hi.lejepa_c4_vs_moco_layerwise}</strong><br/>
            &bull; True LeJEPA vs Masked Pixel MAE: <strong class="num">${hi.lejepa_c4_vs_mae_layerwise}</strong>
          </div>
        </div>

        <div style="background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px;">
          <strong style="font-size:13px;color:var(--ink);display:block;margin-bottom:6px;">Geometric Phase Transitions Across Pretraining (0.25 &rarr; 4.0 Epochs)</strong>
          <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${s}</svg>
        </div>
      </div>
    `;
  }
}
