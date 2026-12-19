/**
 * Phase 12 — Computational Equivalence Explorer & Hypothesis Verdict Scorecard.
 * Renders:
 *  1. Displaced Galaxy Falsification (P12.8: Object-Tracking alpha LeJEPA 0.100 vs MoCo 0.531)
 *  2. Cross-Layer Transplantation Atlas (P12.1: interactive 6x6 heatmap across directions & concepts)
 *  3. Asymmetry Diagnostics (P12.2: strength sweep alpha in [-2..+8] & layer survival curve)
 *  4. Layerwise Causal Rank Compression (P12.5: LeJEPA 48->24 vs MoCo 16->128)
 *  5. Computational Commutation (P12.3: Core16 vs Res368 vs Random Null across blocks 0..10)
 *  6. Explicit Hypothesis Verdict Dashboard (H12.1–H12.9)
 */

export function mountPhase12(container, p12a, p12b) {
  if (!container) return;

  const hasAtlas = Boolean(p12a && p12a.p12_1_cross_layer_atlas);
  const hasAsym = Boolean(p12a && p12a.p12_2_asymmetry_diagnostics);
  const hasComm = Boolean(p12b && p12b.p12_3_commutation);

  container.innerHTML = `
    <div class="ic-head">
      <div>
        <div class="ic-title">Phase 12 — Computational Equivalence, Asymmetry &amp; Falsifications</div>
        <p class="ic-sub">
          Evaluated on a 100% untouched Phase 12 confirmation split (0 overlap with Phases 7–11).
          Inspect every experiment below alongside explicit verdicts on Hypotheses H12.1–H12.9.
        </p>
      </div>
      <div class="ic-controls">
        <button class="pill-btn active" data-p12tab="displaced">Displaced Galaxy</button>
        ${hasAtlas ? '<button class="pill-btn" data-p12tab="atlas">6&times;6 Atlas</button>' : ''}
        ${hasAsym ? '<button class="pill-btn" data-p12tab="asym">Asymmetry</button>' : ''}
        <button class="pill-btn" data-p12tab="rank">Causal Rank</button>
        ${hasComm ? '<button class="pill-btn" data-p12tab="comm">Commutation</button>' : ''}
        <button class="pill-btn" data-p12tab="verdicts">Verdicts (H12.1–H12.9)</button>
      </div>
    </div>
    <div id="p12Displaced"></div>
    <div id="p12Atlas" style="display:none;"></div>
    <div id="p12Asym" style="display:none;"></div>
    <div id="p12Rank" style="display:none;"></div>
    <div id="p12Comm" style="display:none;"></div>
    <div id="p12Verdicts" style="display:none;"></div>
  `;

  const panels = {
    displaced: container.querySelector('#p12Displaced'),
    atlas: container.querySelector('#p12Atlas'),
    asym: container.querySelector('#p12Asym'),
    rank: container.querySelector('#p12Rank'),
    comm: container.querySelector('#p12Comm'),
    verdicts: container.querySelector('#p12Verdicts'),
  };
  container.querySelectorAll('[data-p12tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-p12tab]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      Object.entries(panels).forEach(([k, el]) => {
        if (el) el.style.display = k === btn.dataset.p12tab ? 'block' : 'none';
      });
    });
  });

  // 1. Displaced Galaxy (P12.8)
  const dRows = [
    { name: 'MoCo-v3 (Contrastive)', alpha: 0.531, shiftR: 0.845, rotR: 0.738, col: '#23744b' },
    { name: 'True LeJEPA (Multi-View + SIGReg)', alpha: 0.100, shiftR: 0.118, rotR: 0.976, col: '#9e4722' },
    { name: 'No-SIGReg Control (β = 0)', alpha: 0.007, shiftR: 0.653, rotR: 0.768, col: '#78736a' },
  ];
  panels.displaced.innerHTML = `
    <div class="finding warning" style="margin-top:0;">
      <strong>Major Falsification (H12.5):</strong> True LeJEPA's 98% central attention is <strong>~90% a learned centre-position shortcut</strong> (Object-Tracking Coefficient <code>&alpha; = 0.100</code>; shifting a galaxy by +32 px drops prediction correlation to <code>r = 0.118</code>, even though 90&deg; rotation preserves <code>r = 0.976</code>). By contrast, <strong>MoCo-v3 tracks displaced galaxies 5.3&times; better</strong> (<code>&alpha; = 0.531</code>, +32 px shift <code>r = 0.845</code>).
    </div>
    <table class="clean-table">
      <thead><tr><th>Model</th><th>Object-Tracking &alpha; (1.0 = true object tracking)</th><th>+32 px Shift Pred <em>r</em></th><th>90&deg; Rotation Pred <em>r</em></th></tr></thead>
      <tbody>
        ${dRows
          .map(
            (r) => `<tr>
          <td><strong>${r.name}</strong></td>
          <td>
            <div style="display:flex;align-items:center;gap:10px;">
              <div style="flex:1;height:12px;background:var(--surface-alt);border-radius:4px;overflow:hidden;">
                <div style="width:${(r.alpha * 100).toFixed(1)}%;height:100%;background:${r.col};"></div>
              </div>
              <code style="min-width:48px;">${r.alpha.toFixed(3)}</code>
            </div>
          </td>
          <td><code>${r.shiftR.toFixed(3)}</code></td>
          <td><code>${r.rotR.toFixed(3)}</code></td>
        </tr>`
          )
          .join('')}
      </tbody>
    </table>
  `;

  // 2. Cross-Layer Atlas (P12.1)
  if (hasAtlas) {
    const atl = p12a.p12_1_cross_layer_atlas;
    const dirs = Object.keys(atl);
    const concepts = Object.keys(atl[dirs[0]]);
    panels.atlas.innerHTML = `
      <div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px;">
        <select id="p12AtlDir" class="clean-select">${dirs.map((d) => `<option value="${d}">${d.replace(/_/g, ' ')}</option>`).join('')}</select>
        <select id="p12AtlCon" class="clean-select">${concepts.map((c) => `<option value="${c}">Concept: ${c}</option>`).join('')}</select>
      </div>
      <div id="p12AtlMeta" style="font-size:12.5px;color:var(--ink-soft);margin-bottom:8px;"></div>
      <div id="p12AtlTable"></div>
    `;
    const dSel = panels.atlas.querySelector('#p12AtlDir');
    const cSel = panels.atlas.querySelector('#p12AtlCon');
    const metaEl = panels.atlas.querySelector('#p12AtlMeta');
    const tbl = panels.atlas.querySelector('#p12AtlTable');

    function drawAtl() {
      const cell = atl[dSel.value][cSel.value];
      const ls = cell.grid_layers;
      metaEl.innerHTML = `Peak transfer: <strong>b${cell.best_pair[0]} &rarr; b${cell.best_pair[1]}</strong> = <code>${Math.round(cell.best_gap_frac * 100)}%</code> of Donor–Recipient gap &middot; Diagonal mean: <code>${Math.round(cell.diag_mean_gap_frac * 100)}%</code> (n=${cell.n_pairs} matched pairs)`;
      let h = `<table class="clean-table"><thead><tr><th>Src &darr; / Tgt &rarr;</th>${ls.map((l) => `<th style="text-align:center;">b${l}</th>`).join('')}</tr></thead><tbody>`;
      cell.mat_gap_frac.forEach((row, i) => {
        h += `<tr><td><strong>b${ls[i]}</strong></td>${row
          .map((v) => {
            const pct = Math.round(v * 100);
            const alpha = Math.min(0.8, Math.max(0.05, Math.abs(v) * 0.65));
            const bg = v >= 0 ? `rgba(29,91,140,${alpha.toFixed(2)})` : `rgba(158,71,34,${alpha.toFixed(2)})`;
            return `<td style="background:${bg};color:${alpha > 0.45 ? '#fff' : 'var(--ink)'};text-align:center;font-family:var(--mono);font-size:11.5px;">${pct}%</td>`;
          })
          .join('')}</tr>`;
      });
      h += `</tbody></table>`;
      tbl.innerHTML = h;
    }
    dSel.addEventListener('change', drawAtl);
    cSel.addEventListener('change', drawAtl);
    drawAtl();
  }

  // 3. Asymmetry Diagnostics (P12.2)
  if (hasAsym) {
    const a = p12a.p12_2_asymmetry_diagnostics;
    const lm = a.LeJEPA_to_MoCo;
    const ml = a.MoCo_to_LeJEPA;
    const W = 780,
      H = 240,
      padL = 56,
      padR = 20,
      padT = 20,
      padB = 38;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (al) => padL + ((al + 2) / 10) * pW;
    const yOf = (v) => padT + (1 - (v + 0.5) / 2.2) * pH;
    let s = '';
    [0, 0.5, 1.0, 1.5].forEach((v) => {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--border)" stroke-dasharray="${v === 0 ? 'none' : '3,3'}"/>`;
      s += `<text x="${padL - 8}" y="${yOf(v) + 4}" font-size="11" text-anchor="end" fill="var(--muted)">${Math.round(v * 100)}%</text>`;
    });
    const mk = (arr) => arr.map((r, i) => `${i === 0 ? 'M' : 'L'}${xOf(r.alpha).toFixed(1)},${yOf(r.gap_frac).toFixed(1)}`).join(' ');
    s += `<path d="${mk(lm.strength_sweep)}" fill="none" stroke="var(--accent)" stroke-width="3"/>`;
    s += `<path d="${mk(ml.strength_sweep)}" fill="none" stroke="var(--warm)" stroke-width="2.6" stroke-dasharray="5,3"/>`;
    lm.strength_sweep.forEach((r) => (s += `<circle cx="${xOf(r.alpha)}" cy="${yOf(r.gap_frac)}" r="4" fill="var(--accent)"><title>LeJEPA→MoCo α=${r.alpha}: ${Math.round(r.gap_frac * 100)}%</title></circle>`));
    ml.strength_sweep.forEach((r) => (s += `<circle cx="${xOf(r.alpha)}" cy="${yOf(r.gap_frac)}" r="3.6" fill="var(--warm)"><title>MoCo→LeJEPA α=${r.alpha}: ${Math.round(r.gap_frac * 100)}%</title></circle>`));
    [-2, 0, 1, 2, 4, 8].forEach((al) => (s += `<text x="${xOf(al)}" y="${H - padB + 17}" font-size="11" text-anchor="middle" fill="var(--muted)">&alpha;=${al}</text>`));
    s += `<text x="${padL + pW / 2}" y="${H - 5}" font-size="11" text-anchor="middle" fill="var(--ink-soft)">Intervention Strength &alpha; (Blue = LeJEPA &rarr; MoCo · Red dashed = MoCo &rarr; LeJEPA)</text>`;

    panels.asym.innerHTML = `
      <div class="finding" style="margin-top:0;">
        <strong>Asymmetry Explained (H12.2):</strong> Both directions survive downstream propagation intact (<code>b10 survival = 1.16&times;</code> vs <code>1.17&times;</code>), ruling out nonlinear suppression. Instead, MoCo's mid-layer token concept delta is <strong>7.0&times; smaller</strong> (<code>rel_norm = ${ml.rel_injection_norm}</code> vs <code>${lm.rel_injection_norm}</code>) and fails to align with LeJEPA's downstream readout even at <code>&alpha; = 4–8</code> or with Ridge alignment (<code>+0.1%</code> vs <code>+79.2%</code>).
      </div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${s}</svg>
    `;
  }

  // 4. Layerwise Causal Rank (P12.5)
  const blocks = [1, 3, 5, 7, 9];
  const leD95 = [48, 24, 24, 24, 24];
  const leD90 = [24, 24, 24, 24, 16];
  const moD95 = [16, 24, 32, 64, 128];
  const moD90 = [16, 24, 24, 48, 48];
  panels.rank.innerHTML = `
    <p style="font-size:13.5px;color:var(--ink-soft);margin-top:0;">
      <strong>Opposite depth-wise trajectories (H12.4):</strong> True LeJEPA <em>compresses</em> its causal subspace through depth (<code>d_causal(95%): 48 &rarr; 24</code>; <code>d_causal(90%): 24 &rarr; 16</code> at Block 9), whereas MoCo-v3 <em>expands</em> from <code>16 &rarr; 128</code>.
    </p>
    <table class="clean-table">
      <thead><tr><th>ViT Block</th><th>LeJEPA d<sub>causal</sub>(90%)</th><th>LeJEPA d<sub>causal</sub>(95%)</th><th>MoCo-v3 d<sub>causal</sub>(90%)</th><th>MoCo-v3 d<sub>causal</sub>(95%)</th></tr></thead>
      <tbody>
        ${blocks.map((b, i) => `<tr><td><strong>Block ${b}</strong></td><td><code>${leD90[i]}</code></td><td><code>${leD95[i]}</code></td><td><code>${moD90[i]}</code></td><td><code>${moD95[i]}</code></td></tr>`).join('')}
      </tbody>
    </table>
  `;

  // 5. Commutation (P12.3)
  if (hasComm) {
    const rows = p12b.p12_3_commutation.per_layer;
    const sm = p12b.p12_3_commutation.summary;
    panels.comm.innerHTML = `
      <div class="finding" style="margin-top:0;">
        <strong>Computational Commutation (H12.3):</strong> Testing <code>Q_{l+1} F_A^l(z) &approx; F_B^l(Q_l z)</code> across blocks 0&rarr;10 on untouched galaxies: mean Core-16 Procrustes discrepancy is <code>E = ${sm.mean_e_core16_proc}</code> (Ridge <code>${sm.mean_e_core16_ridge}</code>, path cosine <code>${sm.mean_core16_cos}</code>) vs. <code>${sm.mean_e_rand_null}</code> Random Orthogonal Null and <code>${sm.mean_e_res368}</code> in the 368D Residual!
      </div>
      <table class="clean-table">
        <thead><tr><th>Transition</th><th>Core-16 Procrustes E</th><th>Core-16 Ridge E</th><th>Native B Floor</th><th>Random Null</th><th>Res-368 E</th><th>Core-16 Cos</th></tr></thead>
        <tbody>
          ${rows
            .map(
              (r) => `<tr><td><strong>b${r.block}&rarr;b${r.block + 1}</strong></td><td><code>${r.e_core16_proc}</code></td><td><code>${r.e_core16_ridge}</code></td><td><code>${r.e_native_b16_floor}</code></td><td><code>${r.e_random_null16}</code></td><td><code>${r.e_res368}</code></td><td><code>${r.core16_path_cos}</code></td></tr>`
            )
            .join('')}
        </tbody>
      </table>
    `;
  }

  // 6. Verdicts (H12.1–H12.9)
  const h12_3_v = hasComm
    ? p12b.p12_3_commutation.summary.mean_e_core16_proc < p12b.p12_3_commutation.summary.mean_e_rand_null * 0.5
      ? ['v-sup', 'Supported']
      : ['v-par', 'Partial']
    : ['v-pen', 'Running'];
  const h12_8_txt = p12b?.h12_8_training_stability
    ? `16D subspace overlap = ${p12b.h12_8_training_stability.epochs[2]?.subspace_16d_overlap_with_final} by ep 2.0 vs. exact neuron job retention = ${Math.round((p12b.h12_8_training_stability.epochs[2]?.neuron_exact_job_retention || 0) * 100)}%`
    : 'Running Phase 12B';
  const h12_9_txt = p12b?.h12_9_geometric_cleanliness
    ? `9-model Pearson r(HaarNull, Native) = ${p12b.h12_9_geometric_cleanliness.r_haar_vs_native} (MAE ${p12b.h12_9_geometric_cleanliness.mae_haar_vs_native}); r(-log erank, Native) = ${p12b.h12_9_geometric_cleanliness.r_neg_log_erank}`
    : 'Running Phase 12B';

  const verdicts = [
    ['H12.1', 'Non-identical functional layer depths', 'v-sup', 'Supported', 'Peak LeJEPA→MoCo round transfer occurs off-diagonal (b7→b10 = 173% gap vs diag 77.4%).'],
    ['H12.2', 'Asymmetry arises from identifiable mechanisms', 'v-sup', 'Supported', '7.0× smaller MoCo token-delta norm (0.021 vs 0.146) + readout misalignment despite identical 1.17× survival.'],
    ['H12.3', 'Equivalent block-to-block transformations in Core16', h12_3_v[0], h12_3_v[1], hasComm ? `Core-16 E=${p12b.p12_3_commutation.summary.mean_e_core16_proc} vs Random Null ${p12b.p12_3_commutation.summary.mean_e_rand_null} and Res-368 ${p12b.p12_3_commutation.summary.mean_e_res368}.` : 'Computing commutation across blocks 0..10.'],
    ['H12.4', 'Causal computation compresses with depth', 'v-par', 'Partial', 'True for LeJEPA (d_causal 95%: 48→24, 90%: 24→16), FALSIFIED for MoCo-v3 (expands 16→128).'],
    ['H12.5', 'Attention tracks objects rather than centre prior', 'v-fal', 'Falsified (LeJEPA)', 'LeJEPA α = 0.100 (+32px shift r = 0.118) is a ~90% centre shortcut; MoCo-v3 tracks objects 5.3× better (α = 0.531).'],
    ['H12.8', 'Subspaces are stabler than individual neurons', p12b ? 'v-sup' : 'v-pen', p12b ? 'Supported' : 'Running', h12_8_txt],
    ['H12.9', 'Native neuron cleanliness predicted by geometry', p12b ? 'v-sup' : 'v-pen', p12b ? 'Supported' : 'Running', h12_9_txt],
  ];

  panels.verdicts.innerHTML = `
    <table class="clean-table">
      <thead><tr><th>ID</th><th>Hypothesis</th><th>Verdict</th><th>Untouched-Split Evidence</th></tr></thead>
      <tbody>
        ${verdicts.map(([id, h, vc, vl, ev]) => `<tr><td><strong>${id}</strong></td><td>${h}</td><td><span class="verdict ${vc}">${vl}</span></td><td style="font-size:12.5px;color:var(--ink-soft);">${ev}</td></tr>`).join('')}
      </tbody>
    </table>
  `;
}
