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

import { openGalaxySpecimenModal } from './GalaxySpecimenModal.js';

function cleanLabel(s) {
  return String(s || '').replace(/True\s+LeJEPA/g, 'LeJEPA');
}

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
          <h3 class="fig-title">Across telescopes, radiative physics, and artefact-cleaned anomalies</h3>
          <p class="fig-sub">
            Zero-label low-rank translation between shallow 2.5-m SDSS (<em>gri</em>) and deeper 4.0-m Blanco DECaLS (<em>grz</em>), physical recovery against 9,817 radiative bulge+disc decompositions, and artefact-orthogonal anomaly discovery.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-p13a="xtel">Cross-telescope Plato&rsquo;s Key</button>
          <button class="seg-btn" data-p13a="phys">Radiative &amp; stellar physics</button>
          <button class="seg-btn" data-p13a="anom">PCs 17&ndash;64 anomaly engine</button>
        </div>
      </div>

      <div id="p13aPane_xtel" class="stage-panel"></div>
      <div id="p13aPane_phys" class="stage-panel" style="display:none;"></div>
      <div id="p13aPane_anom" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="p13aTakeaway"></div>
    </div>
  `;

  const panes = {
    xtel: container.querySelector('#p13aPane_xtel'),
    phys: container.querySelector('#p13aPane_phys'),
    anom: container.querySelector('#p13aPane_anom'),
  };
  const takeawayEl = container.querySelector('#p13aTakeaway');

  function updateTakeawayA() {
    if (activeTab === 'xtel') {
      const sw = ct?.sweeps?.[selPair];
      const pk = (sw?.curve || []).reduce((b, r) => (r.procrustes_auc > (b?.procrustes_auc ?? -1) ? r : b), null);
      takeawayEl.innerHTML = pk
        ? `Across two different mirrors and filter bands, <strong>${cleanLabel(sw.label)}</strong> reaches <strong>${pk.procrustes_auc.toFixed(3)} AUC</strong> using 110 unlabelled galaxy pairs.`
        : `Zero-label rotation bridges shallow SDSS and deeper Blanco DECaLS representations cleanly.`;
    } else if (activeTab === 'phys') {
      takeawayEl.innerHTML = `LeJEPA&rsquo;s 16-D core lifts radiative bulge-to-total ratio <em>(B/T)<sub>r</sub></em> from <strong>0.507</strong> (integrated photometry) to <strong>0.707 R&sup2;</strong> (<strong>0.809</strong> in full 384-D).`;
    } else {
      takeawayEl.innerHTML = `Projecting out six telescope-artefact directions cuts bright-star hijacking of Top-50 outliers from <strong>58% down to 24%</strong> while doubling real merger and ring recovery.`;
    }
  }

  function setTabA(t) {
    const mapKey = t === 'plato' ? 'xtel' : t;
    activeTab = panes[mapKey] ? mapKey : 'xtel';
    container.querySelectorAll('[data-p13a]').forEach((b) => b.classList.toggle('active', b.dataset.p13a === activeTab));
    Object.entries(panes).forEach(([k, el]) => {
      el.style.display = k === activeTab ? 'block' : 'none';
    });
    updateTakeawayA();
  }

  container.querySelectorAll('[data-p13a]').forEach((btn) => {
    btn.addEventListener('click', () => setTabA(btn.dataset.p13a));
  });

  // ---- TAB 1: CROSS-TELESCOPE PLATO'S KEY ----
  function renderXTel() {
    if (!ct) return;
    const sw = ct.sweeps[selPair];
    const rows = sw?.curve || [];
    const maxK = rows.length ? Math.max(...rows.map((r) => r.k)) : 159;

    const W = 860,
      H = 302,
      pL = 58,
      pR = 26,
      pT = 44,
      pB = 46;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (k) => pL + (Math.log2(Math.max(1, k)) / Math.log2(maxK)) * pW;
    const allV = rows.flatMap((r) => [r.procrustes_auc, r.ridge_auc, r.recipient_native_auc]);
    const yMin = Math.max(0.48, Math.min(...allV) - 0.04);
    const yMax = Math.min(1.0, Math.max(...allV) + 0.035);
    const yOf = (v) => pT + (1 - (v - yMin) / Math.max(0.08, yMax - yMin)) * pH;

    let s = `<rect x="${xOf(4)}" y="${pT}" width="${xOf(18) - xOf(4)}" height="${pH}" rx="4" fill="var(--accent-bg)"/>`;
    // Swatch legend on top row (y = 14) and shaded-band label on second tier (y = 33) — zero overlap at any maxK
    s += `<line x1="${W - 375}" y1="13" x2="${W - 355}" y2="13" stroke="var(--accent)" stroke-width="2.8"/><text x="${W - 349}" y="16.5" font-size="10" fill="var(--muted)">Procrustes</text>`;
    s += `<line x1="${W - 276}" y1="13" x2="${W - 256}" y2="13" stroke="var(--warm)" stroke-width="2.2" stroke-dasharray="5,3"/><text x="${W - 250}" y="16.5" font-size="10" fill="var(--muted)">Ridge</text>`;
    s += `<line x1="${W - 204}" y1="13" x2="${W - 184}" y2="13" stroke="var(--emerald)" stroke-width="2" stroke-dasharray="3,3"/><text x="${W - 178}" y="16.5" font-size="10" fill="var(--muted)">DECaLS recipient ceiling</text>`;
    s += `<text x="${(xOf(4) + xOf(18)) / 2}" y="34" font-size="10.2" font-weight="600" text-anchor="middle" fill="var(--accent)">Shared core (k = 4–16)</text>`;

    for (let ti = 0; ti <= 4; ti++) {
      const v = yMin + (ti / 4) * (yMax - yMin);
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 8}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    }

    const mk = (fn) => rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.k).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(' ');
    s += `<path d="${mk((r) => r.recipient_native_auc)}" fill="none" stroke="var(--emerald)" stroke-width="2.0" stroke-dasharray="3,3"/>`;
    s += `<path d="${mk((r) => r.ridge_auc)}" fill="none" stroke="var(--warm)" stroke-width="2.2" stroke-dasharray="6,4"/>`;
    s += `<path d="${mk((r) => r.procrustes_auc)}" fill="none" stroke="var(--accent)" stroke-width="3.0"/>`;
    rows.forEach((r) => {
      s += `<circle cx="${xOf(r.k)}" cy="${yOf(r.procrustes_auc)}" r="3.4" fill="var(--accent)"><title>k=${r.k}: Cross-Telescope Procrustes AUC=${r.procrustes_auc}, Cosine=${r.eval_cosine}</title></circle>`;
    });

    if (rows.length) {
      const pk = rows.reduce((b, r) => (r.procrustes_auc > b.procrustes_auc ? r : b), rows[0]);
      const fl = rows[rows.length - 1];
      const pkY = Math.max(pT + 12, yOf(pk.procrustes_auc) - 10);
      const pkX = Math.min(W - pR - 60, Math.max(pL + 50, xOf(pk.k)));
      s += `<circle cx="${xOf(pk.k)}" cy="${yOf(pk.procrustes_auc)}" r="5.5" fill="none" stroke="var(--accent)" stroke-width="2"/>`;
      s += `<text x="${pkX}" y="${pkY}" font-size="10.5" font-weight="600" text-anchor="middle" fill="var(--accent)" style="paint-order:stroke;stroke:var(--bg);stroke-width:3.5px;">Peak ${pk.procrustes_auc.toFixed(3)} (k=${pk.k})</text>`;
      s += `<text x="${xOf(fl.k) - 6}" y="${yOf(fl.procrustes_auc) + 16}" font-size="10.2" font-weight="600" text-anchor="end" fill="var(--warm)" style="paint-order:stroke;stroke:var(--bg);stroke-width:3px;">k=${fl.k}: ${fl.procrustes_auc.toFixed(3)}</text>`;
    }

    [1, 2, 4, 8, 16, 32, 64, 128, maxK].forEach((k) => {
      if (k <= maxK) {
        s += `<text x="${xOf(k)}" y="${H - pB + 17}" font-size="10.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${k}D</text>`;
      }
    });
    s += `<text x="${pL + pW / 2}" y="${H - 7}" font-size="10.8" font-weight="500" text-anchor="middle" fill="var(--muted)">Dimensions kept across telescopes (${ct.n_unlabelled_anchors} unlabelled SDSS&harr;DECaLS anchor pairs, log₂ scale)</text>`;
    s += `<text transform="translate(15, ${pT + pH / 2}) rotate(-90)" font-size="10.5" font-weight="500" text-anchor="middle" fill="var(--muted)">DECaLS 4-m truth AUC</text>`;

    panes.xtel.innerHTML = `
      <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:12px;">
        ${sweepKeys
          .map(
            (k) =>
              `<button class="chip xt-pchip ${k === selPair ? 'active' : ''}" data-xk="${k}" style="font-size:11.5px;padding:3.5px 9px;">${cleanLabel(ct.sweeps[k].label)}</button>`
          )
          .join('')}
      </div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;margin-bottom:14px;">${s}</svg>

      <div style="padding-top:12px;border-top:1px solid var(--line);">
        <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
          <strong style="font-size:13px;color:var(--ink);">Paired telescope cutouts: shallow 2.5-m SDSS (<em>gri</em>) vs. deeper 4.0-m Blanco DECaLS (<em>grz</em>)</strong>
          <span style="font-size:11.5px;color:var(--muted);">Click any pair to inspect side-by-side</span>
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fill, minmax(195px, 1fr));gap:10px;">
          ${(ct.paired_gallery || [])
            .slice(0, 8)
            .map(
              (g, gi) => `
            <div class="xt-pair-card" data-gi="${gi}" style="cursor:pointer;border:1px solid var(--line);border-radius:8px;padding:8px;transition:transform 0.12s;">
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:6px;">
                <div>
                  <img src="data:image/webp;base64,${g.sdss_webp}" alt="SDSS ${g.oid}" style="width:100%;aspect-ratio:1;border-radius:5px;display:block;border:1px solid var(--line-strong);" />
                  <div style="font-size:9.8px;color:var(--muted);text-align:center;margin-top:2px;">SDSS (sp ${g.sdss_spiral_pct}%)</div>
                </div>
                <div>
                  <img src="data:image/webp;base64,${g.decals_webp}" alt="DECaLS ${g.oid}" style="width:100%;aspect-ratio:1;border-radius:5px;display:block;border:1.5px solid var(--accent);" />
                  <div style="font-size:9.8px;color:var(--accent);font-weight:600;text-align:center;margin-top:2px;">DECaLS ${g.decals_spiral_pct > 0 ? `(sp ${g.decals_spiral_pct}%)` : '4m grz'}</div>
                </div>
              </div>
              <div style="font-size:10.5px;font-family:var(--mono);color:var(--muted);display:flex;justify-content:space-between;">
                <span>16D cos <strong style="color:var(--ink);">${g.cos16_cross_telescope}</strong></span>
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
        updateTakeawayA();
      });
    });
    panes.xtel.querySelectorAll('.xt-pair-card').forEach((card) => {
      card.addEventListener('click', () => {
        const g = (ct.paired_gallery || [])[Number(card.dataset.gi)];
        if (!g) return;
        openGalaxySpecimenModal({
          oid: g.oid,
          imgSrc: `data:image/webp;base64,${g.sdss_webp}`,
          decalsSrc: `data:image/webp;base64,${g.decals_webp}`,
          kicker: 'Cross-Telescope Paired Observation (SDSS 2.5m ↔ Blanco 4m DECaLS)',
          title: `SDSS …${String(g.oid).slice(-7)}`,
          prose: `16-D cross-telescope Procrustes cosine similarity = ${g.cos16_cross_telescope}.`,
          metrics: [
            { label: 'Apparent r-band magnitude', value: `${g.mag_r} mag` },
            { label: 'Shallow SDSS spiral vote', value: `${g.sdss_spiral_pct}%` },
            { label: 'Deeper 4-m DECaLS spiral vote', value: g.decals_spiral_pct > 0 ? `${g.decals_spiral_pct}%` : 'Unlabelled branch' },
          ],
        });
      });
    });
  }

  // ---- TAB 2: QUANTITATIVE ASTROPHYSICAL & RADIATIVE GROUNDING ----
  function renderPhys() {
    if (!pg?.targets) return;
    panes.phys.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
        <div style="font-size:12.5px;color:var(--ink-body);max-width:640px;">
          Comparing <strong>5-feature integrated <em>gri</em> photometry</strong> (grey) against <strong>LeJEPA 16-D core</strong> (solid blue), <strong>LeJEPA full 384-D</strong> (cyan marker), and <strong>supervised Zoobot-S 16-D</strong> (emerald marker):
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
                <div style="position:absolute;left:0;top:0;bottom:0;width:${Math.min(100, vPhot * 100).toFixed(1)}%;background:rgba(113,110,104,0.34);border-radius:5px;" title="Tabular Photometry: ${vPhot.toFixed(3)}"></div>
                <div style="position:absolute;left:0;top:1px;bottom:1px;width:${Math.min(100, vLe16 * 100).toFixed(1)}%;background:#1e4d7b;border-radius:4px;opacity:0.9;" title="LeJEPA Core-16: ${vLe16.toFixed(3)}"></div>
                <div style="position:absolute;left:${Math.min(99, vLeFull * 100).toFixed(1)}%;top:0;bottom:0;width:2.5px;background:#0ea5e9;" title="LeJEPA Full 384-D: ${vLeFull.toFixed(3)}"></div>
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

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'xtel' && action === 'tab') setTabA(arg);
  });

  renderXTel();
  renderPhys();
  renderAnom();
  updateTakeawayA();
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
          <h3 class="fig-title">Decoding the 16-D space back into pixels</h3>
          <p class="fig-sub">
            Compare frozen-latent <code>Core-16</code> vs. <code>Residual-368</code> swaps and off-manifold filter walks (<em>w</em>) vs. on-manifold Haufe walks (&Sigma;<em>w</em>), alongside 3-D radiative inclination fibres and layerwise residual compression.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-p13b="dec">Counterfactual decoder</button>
          <button class="seg-btn" data-p13b="fibre">3-D viewing fibre &amp; merger clock</button>
          <button class="seg-btn" data-p13b="depth">Twin-fingerprint compression</button>
        </div>
      </div>

      <div id="p13bPane_dec" class="stage-panel"></div>
      <div id="p13bPane_fibre" class="stage-panel" style="display:none;"></div>
      <div id="p13bPane_depth" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="p13bTakeaway"></div>
    </div>
  `;

  const panes = {
    dec: container.querySelector('#p13bPane_dec'),
    fibre: container.querySelector('#p13bPane_fibre'),
    depth: container.querySelector('#p13bPane_depth'),
  };
  const takeawayB = container.querySelector('#p13bTakeaway');

  function updateTakeawayB() {
    if (activeTab === 'dec') {
      const wk = cd?.walks?.[walkIdx] || cd?.walks?.[0];
      takeawayB.innerHTML = wk
        ? `Stepping +2.2&sigma; along raw filter <em>w</em> jumps 3.7&times; off-manifold (Mahalanobis <strong>${wk.mahal_filter[4]}</strong>), whereas walking along &Sigma;<em>w</em> stays inside the real galaxy cloud (<strong>${wk.mahal_haufe[4]}</strong>) and smoothly transforms the image.`
        : `Walking along the Haufe pattern vector transforms galaxy morphology smoothly on-manifold.`;
    } else if (activeTab === 'fibre') {
      takeawayB.innerHTML = `Tilting a 3-D disc traces a straight 1-D viewing fibre in Core-16, while dynamical tidal collisions ignite a <strong>2.6&times; energy surge</strong> specifically in intermediate PCs 17&ndash;64.`;
    } else {
      takeawayB.innerHTML = `LeJEPA compresses residual variance outside Core-16 to <strong>1.9%</strong> across depth while contrastive MoCo-v3 retains <strong>5.9%</strong> across crop-jittered channels.`;
    }
  }

  function setTabB(t) {
    const mapKey = t === 'decoder' ? 'dec' : t;
    activeTab = panes[mapKey] ? mapKey : 'dec';
    container.querySelectorAll('[data-p13b]').forEach((b) => b.classList.toggle('active', b.dataset.p13b === activeTab));
    Object.entries(panes).forEach(([k, el]) => {
      el.style.display = k === activeTab ? 'block' : 'none';
    });
    updateTakeawayB();
  }

  container.querySelectorAll('[data-p13b]').forEach((btn) => {
    btn.addEventListener('click', () => setTabB(btn.dataset.p13b));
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
            <strong style="font-size:13.5px;color:var(--ink);">B. Visualising Raw Probe Filter Walk (<em>w</em>) vs. Linear Forward Haufe Walk (&Sigma;<em>w</em>)</strong>
            <div style="font-size:11.5px;color:var(--muted);">
              <code>cos(w, &Sigma;w) = ${wk.cos_filter_haufe}</code> &middot; Walking along <em>w</em> explodes off-manifold (Mahalanobis <strong>${wk.mahal_filter[4]}</strong> on this walk; 72.8&ndash;78.7 across walks), whereas the linear forward Haufe pattern &Sigma;<em>w</em> stays inside the real galaxy cloud (<strong>${wk.mahal_haufe[4]}</strong>).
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
      sF += `<text x="${(pL + W1 - pR) / 2}" y="${H1 - 16}" font-size="10.2" font-weight="500" text-anchor="middle" fill="var(--muted)">Primary 3-D inclination fibre coordinate (Core-16)</text>`;
      sF += `<text x="${(pL + W1 - pR) / 2}" y="${H1 - 3}" font-size="9.6" text-anchor="middle" fill="var(--muted)">Dashed blue: dust-free (&tau;_V=0) &middot; Solid terracotta: dust lane (&tau;_V=2.2)</text>`;
      sF += `<text transform="translate(14, ${(pT + H1 - pB) / 2}) rotate(-90)" font-size="10" font-weight="500" text-anchor="middle" fill="var(--muted)">Dust extinction deflection</text>`;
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
      sM += `<text x="${(pL + W2 - pR) / 2}" y="${H2 - 16}" font-size="10.2" font-weight="500" text-anchor="middle" fill="var(--muted)">Encounter time &Delta;t (Myr from first pericentre)</text>`;
      sM += `<text x="${(pL + W2 - pR) / 2}" y="${H2 - 3}" font-size="9.6" text-anchor="middle" fill="var(--muted)">Solid terracotta: PCs 17&ndash;64 &middot; Dashed blue: Core-16</text>`;
      sM += `<text transform="translate(14, ${(pT + H2 - pB) / 2}) rotate(-90)" font-size="10" font-weight="500" text-anchor="middle" fill="var(--muted)">Subspace energy vs. t₀</text>`;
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
      ['c4_lejepa_d4', 'LeJEPA', '#1e4d7b', 3.0],
      ['c2_moco_d4', 'MoCo-v3 (contrastive)', '#186a46', 2.6],
      ['b1_beta0', 'No-SIGReg', '#716e68', 2.0],
      ['c1_ijepa_d4', 'I-JEPA', '#c86d3b', 2.1],
      ['c3_mae_d4', 'MAE', '#8b5fbf', 2.1],
    ];
    const yLabels = {
      twin_fingerprint_id_pct_by_block: 'Twin-fingerprint retrieval (%)',
      erank_by_block: 'Effective rank erank(Z_ℓ)',
      res368_var_pct_by_block: 'Variance outside Core-16 (%)',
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
    s += `<text x="${pL + pW / 2}" y="${H - 10}" font-size="10.8" font-weight="500" text-anchor="middle" fill="var(--muted)">Transformer block depth (b0 &rarr; b11)</text>`;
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

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'cf' && action === 'tab') setTabB(arg);
  });

  renderDec();
  renderFibre();
  renderDepth();
  updateTakeawayB();
}

/* ========================================================================== */
/* WIDGET 9A: TRANSLATION-SHORTCUT REPAIR & MULTI-SEED CIRCUIT ISOMORPHISM    */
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
          <h3 class="fig-title">Centred-survey specificity vs. off-centre translation &amp; multi-seed circuit isomorphism</h3>
          <p class="fig-sub">
            Compare fixed-grid centre coordinates (0.880 centred AUC), zero-shot deletion of positional tags at inference (0.800 shifted AUC, <em>r</em> = 0.974), and image-space translation adaptation (&pm;56 px shifts), or inspect checkpoint dynamics and 72-head circuit isomorphism.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-p13c="repair">Coordinate trade-off &amp; zero-shot switch</button>
          <button class="seg-btn" data-p13c="multiseed">Checkpoint dynamics &amp; seed isomorphism</button>
        </div>
      </div>

      <div id="p13cPane_repair" class="stage-panel"></div>
      <div id="p13cPane_multiseed" class="stage-panel" style="display:none;"></div>
      <div class="fig-takeaway" id="p13cTakeaway"></div>
    </div>
  `;

  const panes = {
    repair: container.querySelector('#p13cPane_repair'),
    multiseed: container.querySelector('#p13cPane_multiseed'),
  };
  const takeawayC = container.querySelector('#p13cTakeaway');

  function updateTakeawayC() {
    takeawayC.innerHTML =
      activeTab === 'repair'
        ? `Fixed stamp-grid tags boost WCS-centred specificity (<strong>0.880 AUC</strong>); zeroing <code>pos_embed</code> unlocks +32 px invariance with zero retraining (<strong>0.567 &rarr; 0.800 AUC</strong>, <em>r</em> = <strong>0.974</strong>, trading 0.081 centred AUC as outer sky re-enters uniform pooling), while pixel-shifted views restore active tracking (&alpha; = <strong>0.593</strong>).`
        : `At <strong>Epoch 0.25</strong>, LeJEPA tracked displaced galaxies by starlight (&alpha; = <strong>0.619</strong>) before settling onto the centre coordinate prior after Epoch 1.5 &mdash; and independent seeds reach <strong>0.942</strong> 72-head circuit isomorphism.`;
  }

  function setTabC(t) {
    const mapKey = t === 'iso' ? 'multiseed' : 'repair';
    activeTab = panes[mapKey] ? mapKey : 'repair';
    container.querySelectorAll('[data-p13c]').forEach((b) => b.classList.toggle('active', b.dataset.p13c === activeTab));
    Object.entries(panes).forEach(([k, el]) => {
      el.style.display = k === activeTab ? 'block' : 'none';
    });
    updateTakeawayC();
  }

  container.querySelectorAll('[data-p13c]').forEach((btn) => {
    btn.addEventListener('click', () => setTabC(btn.dataset.p13c));
  });

  if (tr?.arms) {
    panes.repair.innerHTML = `
      <div style="font-size:12.5px;color:var(--muted);margin-bottom:12px;">
        Fixed stamp-grid coordinates maximise WCS-centred cutout accuracy by ignoring off-centre neighbours; zeroing <code>pos_embed</code> at test time unlocks translation consistency with zero retraining, while &pm;56 px image-space shifts restore active attention tracking:
      </div>
      <div style="display:grid;gap:12px;">
        ${tr.arms
          .map((a) => {
            const isRep = a.key === 'repaired_lejepa';
            const col = isRep ? '#1e4d7b' : a.key === 'moco_v3' ? '#186a46' : 'var(--warm)';
            return `
            <div style="border:${isRep ? '1.8px solid #1e4d7b' : '1px solid var(--line)'};border-radius:9px;padding:12px 15px;">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
                <strong style="font-size:13.2px;color:var(--ink);">${cleanLabel(a.label)}</strong>
                <span style="font-family:var(--mono);font-size:11.5px;color:var(--ink-body);">
                  Centred <strong>${a.centred_auc.toFixed(3)}</strong> &middot;
                  +32px <strong>${a.shifted_32px_auc.toFixed(3)}</strong> (<em>r</em>=<strong>${a.shifted_32px_r.toFixed(3)}</strong>) &middot;
                  +48px <em>r</em>=<strong>${a.shifted_48px_r.toFixed(3)}</strong> &middot;
                  tracking &alpha;=<strong>${a.object_tracking_alpha.toFixed(3)}</strong> &middot;
                  sky reg <strong>${a.darcet_sky_outlier_pct}%</strong>
                </span>
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
                <div>
                  <div style="font-size:10.5px;color:var(--muted);margin-bottom:3px;">+32 px shifted prediction stability (Pearson <em>r</em>)</div>
                  <div style="height:7px;background:var(--stage);border-radius:4px;overflow:hidden;">
                    <div style="width:${Math.max(3, Math.min(100, a.shifted_32px_r * 100)).toFixed(1)}%;height:100%;background:${col};"></div>
                  </div>
                </div>
                <div>
                  <div style="font-size:10.5px;color:var(--muted);margin-bottom:3px;">Attention centroid object-tracking (&alpha;)</div>
                  <div style="height:7px;background:var(--stage);border-radius:4px;overflow:hidden;">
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

  if (ms) {
    const tl = ms.phase_transition_timeline || [];
    const W = 500,
      H = 248,
      pL = 48,
      pR = 18,
      pT = 22,
      pB = 46;
    const pW = W - pL - pR,
      pH = H - pT - pB;
    const xOf = (ep) => pL + ((ep - 0.25) / 3.75) * pW;
    const yOf = (v) => pT + (1 - Math.max(0, Math.min(1, v))) * pH;

    let s = '';
    [0.2, 0.4, 0.6, 0.8, 1.0].forEach((v) => {
      s += `<line x1="${pL}" y1="${yOf(v)}" x2="${W - pR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${pL - 6}" y="${yOf(v) + 3.5}" font-size="9.5" text-anchor="end" fill="var(--muted)">${v.toFixed(1)}</text>`;
    });

    if (tl.length) {
      const mk = (fn) => tl.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.epoch).toFixed(1)},${yOf(fn(r)).toFixed(1)}`).join(' ');
      s += `<path d="${mk((r) => r.straightness_inclination)}" fill="none" stroke="#1e4d7b" stroke-width="2.6"/>`;
      s += `<path d="${mk((r) => r.merger_pc17_48_auc)}" fill="none" stroke="#186a46" stroke-width="2.2"/>`;
      s += `<path d="${mk((r) => r.straightness_bar)}" fill="none" stroke="#c86d3b" stroke-width="2.1" stroke-dasharray="5,3"/>`;
      s += `<path d="${mk((r) => Math.max(0, r.object_tracking_alpha))}" fill="none" stroke="#8b5fbf" stroke-width="2.2" stroke-dasharray="2,2"/>`;
      tl.forEach((r) => {
        s += `<circle cx="${xOf(r.epoch)}" cy="${yOf(r.straightness_inclination)}" r="3.0" fill="#1e4d7b"/>`;
        s += `<circle cx="${xOf(r.epoch)}" cy="${yOf(Math.max(0, r.object_tracking_alpha))}" r="3.0" fill="#8b5fbf"/>`;
      });
      [0.25, 1.0, 2.0, 3.0, 4.0].forEach((ep) => {
        s += `<text x="${xOf(ep)}" y="${H - pB + 15}" font-size="9.5" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${ep}ep</text>`;
      });
    }
    s += `<text x="${pL + pW / 2}" y="${H - 16}" font-size="10.2" font-weight="500" text-anchor="middle" fill="var(--muted)">Pretraining checkpoint (0.25 &rarr; 4.0 epochs)</text>`;
    s += `<text x="${pL + pW / 2}" y="${H - 3}" font-size="9.2" text-anchor="middle" fill="var(--muted)">Blue: tilt straightness &middot; Emerald: merger AUC &middot; Dashed: bar &middot; Dotted violet: tracking &alpha;</text>`;
    s += `<text transform="translate(13, ${pT + pH / 2}) rotate(-90)" font-size="9.8" font-weight="500" text-anchor="middle" fill="var(--muted)">Metric score (0 &rarr; 1)</text>`;

    const st = ms.symmetric_transplantation_pct;
    const hi = ms.head_circuit_isomorphism;
    panes.multiseed.innerHTML = `
      <div class="ap-grid" style="display:grid;grid-template-columns:0.92fr 1.08fr;gap:22px;align-items:start;">
        <div>
          <strong style="font-size:13px;color:var(--ink);display:block;margin-bottom:6px;">Symmetric same-objective vs. asymmetric cross-objective transplantation</strong>
          <div style="font-size:12px;color:var(--muted);margin-bottom:10px;">
            Between two independently trained LeJEPA trajectories, mid-layer Block-6 concept transplantation succeeds symmetrically in both directions:
          </div>
          ${[
            ['LeJEPA (Trajectory 1) → LeJEPA (Trajectory 2)', st.lejepa_c4_to_lejepa_d1 ?? st.lejepa_c4_to_lejepa_b3, '#1e4d7b'],
            ['LeJEPA (Trajectory 2) → LeJEPA (Trajectory 1)', st.lejepa_d1_to_lejepa_c4 ?? st.lejepa_b3_to_lejepa_c4, '#1e4d7b'],
            ['LeJEPA → MoCo-v3 (contrastive)', st.lejepa_c4_to_moco_v3, '#186a46'],
            ['MoCo-v3 (contrastive) → LeJEPA', st.moco_v3_to_lejepa_c4, 'var(--warm)'],
          ]
            .map(
              ([lbl, pct, col]) => `
            <div style="margin:8px 0;">
              <div style="display:flex;justify-content:space-between;font-size:11.8px;margin-bottom:2px;">
                <span>${lbl}</span>
                <strong style="font-family:var(--mono);color:${col};">${pct}% gap bridged</strong>
              </div>
              <div style="height:6px;background:var(--stage);border-radius:3px;overflow:hidden;">
                <div style="width:${Math.max(3, Math.min(100, Math.max(0, pct)))}%;height:100%;background:${col};"></div>
              </div>
            </div>`
            )
            .join('')}

          <div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--line);font-size:11.8px;line-height:1.6;">
            <strong>72-head Hungarian circuit isomorphism:</strong><br/>
            Independent LeJEPA trajectories: <strong class="num">${hi.lejepa_c4_vs_d1_layerwise ?? hi.lejepa_c4_vs_lejepa_b3_layerwise}</strong> layerwise (<span class="num">${hi.lejepa_c4_vs_d1_global72 ?? hi.lejepa_c4_vs_lejepa_b3_global72}</span> global)<br/>
            LeJEPA vs. contrastive MoCo-v3: <strong class="num">${hi.lejepa_c4_vs_moco_layerwise}</strong><br/>
            LeJEPA vs. pixel-reconstructing MAE: <strong class="num">${hi.lejepa_c4_vs_mae_layerwise}</strong>
          </div>
        </div>

        <div>
          <strong style="font-size:13px;color:var(--ink);display:block;margin-bottom:6px;">Learning dynamics across checkpoints (0.25 &rarr; 4.0 epochs)</strong>
          <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${s}</svg>
        </div>
      </div>
    `;
  }

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'rep' && action === 'tab') setTabC(arg);
  });

  updateTakeawayC();
}
