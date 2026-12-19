import './styles/main.css';
import { mountConceptDiagrams } from './components/ConceptDiagrams.js';
import {
  mountPatchSkyInspector,
  mountCapacityAndLadder,
  mountDecalsReferee,
  mountTomographyAndNuisance,
  mountArtefactDirections,
} from './components/AdditionalInteractiveFigures.js';
import { mountAlmagestPlate } from './components/AlmagestPlateStudio.js';
import { mountAll9ManifoldsStudio } from './components/All9ManifoldsStudio.js';
import { mountSubspaceExplorer } from './components/PlatoAndManifold.js';
import { mountUnifiedNeuronObservatory } from './components/UnifiedNeuronObservatory.js';
import { mountFloorForensicsExplorer } from './components/GoodfireRadialWheel.js';
import { mountLowRankToy } from './components/LowRankToyModel.js';
import { mountInteractiveCircuit, mountVisualCircuitsGallery } from './components/InteractiveCircuit.js';
import { mountAttention72 } from './components/Attention72Audit.js';
import { mountPhase12 } from './components/Phase12Equivalence.js';
import {
  mountCrossTelescopeAndPhysics,
  mountCounterfactualsAnd3DFibre,
  mountTranslationRepairAndMultiSeed,
} from './components/Phase13Frontiers.js';

async function loadJson(path, optional = false) {
  try {
    const res = await fetch(path);
    if (!res.ok) {
      if (optional) return null;
      throw new Error(`HTTP ${res.status} loading ${path}`);
    }
    return await res.json();
  } catch (err) {
    if (optional) return null;
    console.error(err);
    return null;
  }
}

async function loadBinary(path, optional = false) {
  try {
    const res = await fetch(path);
    if (!res.ok) {
      if (optional) return null;
      throw new Error(`HTTP ${res.status} loading ${path}`);
    }
    return await res.arrayBuffer();
  } catch (err) {
    if (optional) return null;
    console.error(err);
    return null;
  }
}

function safeMount(label, fn) {
  try {
    fn();
  } catch (err) {
    console.error(`[Galaxy-JEPA] Error mounting ${label}:`, err);
  }
}

function setupTheme() {
  const btn = document.getElementById('themeToggle');
  if (!btn) return;
  let dark = false;
  btn.addEventListener('click', () => {
    dark = !dark;
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
    btn.textContent = dark ? 'Light Paper' : 'Dark Theme';
  });
}

function setupScrollSpy() {
  const links = Array.from(document.querySelectorAll('.toc-links a'));
  const sections = links.map((a) => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  if (!sections.length) return;
  const onScroll = () => {
    let activeId = sections[0].id;
    for (const sec of sections) {
      if (sec.getBoundingClientRect().top <= 140) activeId = sec.id;
    }
    links.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === `#${activeId}`));
  };
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();
}

function mountTrajectoriesChart(container, coreData) {
  if (!container || !coreData) return;
  let readout = 'mean_b11';
  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Pretraining Trajectories Across Five Self-Supervised ViT Runs (0.5 &rarr; 4.0 Epochs)</h3>
          <p class="fig-sub">
            Toggle between <strong>Global Average Pooling</strong> (averaging all 256 tokens, 83.6% empty sky) and <strong>Galaxy-Masked Pooling (1.5 R_petro)</strong>. Watch I-JEPA and MAE jump upward when outer sky tokens are masked out, while True LeJEPA already sits within <span class="num">0.0042 AUC</span> of the supervised ViT ceiling with zero masking.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-ro="mean_b11">Global Average Pooling (All 256 Tokens)</button>
          <button class="seg-btn" data-ro="gmask15_b11">Galaxy-Masked (1.5 R_petro)</button>
        </div>
      </div>
      <div class="stage-panel">
        <svg id="trajSvg" viewBox="0 0 900 305" style="width:100%;height:auto;display:block;"></svg>
      </div>
    </div>
  `;

  const svg = container.querySelector('#trajSvg');
  const arms = [
    ['c4_lejepa_d4', 'True LeJEPA', '#1e4d7b', 3.2],
    ['c2_moco_d4', 'MoCo-v3', '#186a46', 2.4],
    ['c1_ijepa_d4', 'I-JEPA', '#c86d3b', 2.4],
    ['b1_beta0', 'No-SIGReg (β=0)', '#716e68', 2.0],
    ['c3_mae_d4', 'MAE', '#8b5fbf', 2.2],
  ];

  function draw() {
    const W = 900,
      H = 305,
      padL = 68,
      padR = 148,
      padT = 24,
      padB = 52;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (ep) => padL + ((ep - 0.5) / 3.5) * pW;
    const yOf = (v) => padT + (1 - (v - 0.65) / 0.25) * pH;
    let s = '';

    [0.65, 0.7, 0.75, 0.8, 0.85, 0.9].forEach((v) => {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-opacity="0.55" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 9}" y="${yOf(v) + 4}" font-size="11" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    });

    const sup = coreData.baselines.supervised_vit;
    s += `<line x1="${padL}" y1="${yOf(sup)}" x2="${W - padR}" y2="${yOf(sup)}" stroke="var(--warm)" stroke-width="1.7" stroke-dasharray="6,4"/>`;
    s += `<text x="${padL + 8}" y="${yOf(sup) - 6}" font-size="11" text-anchor="start" fill="var(--warm)" font-weight="700">Supervised ViT-S/16 ceiling (${sup.toFixed(4)} AUC, trained with human labels)</text>`;

    // De-collide right-hand endpoint labels so they never overlap
    const endLabels = [];
    arms.forEach(([key, label, col, width]) => {
      const tr = coreData.trajectories[key];
      if (!tr) return;
      const ys = tr[readout];
      const path = tr.epochs.map((ep, i) => `${i === 0 ? 'M' : 'L'}${xOf(ep).toFixed(1)},${yOf(ys[i]).toFixed(1)}`).join(' ');
      s += `<path d="${path}" fill="none" stroke="${col}" stroke-width="${width}"/>`;
      tr.epochs.forEach((ep, i) => {
        s += `<circle cx="${xOf(ep)}" cy="${yOf(ys[i])}" r="3.8" fill="${col}"><title>${label} @ epoch ${ep}: ${ys[i]} AUC</title></circle>`;
      });
      const lastVal = ys[ys.length - 1];
      endLabels.push({ label, col, y: yOf(lastVal), val: lastVal });
    });

    endLabels.sort((a, b) => a.y - b.y);
    for (let i = 1; i < endLabels.length; i++) {
      if (endLabels[i].y - endLabels[i - 1].y < 14) {
        endLabels[i].y = endLabels[i - 1].y + 14;
      }
    }
    endLabels.forEach((el) => {
      s += `<text x="${W - padR + 10}" y="${el.y + 4}" font-size="11" font-weight="700" fill="${el.col}">${el.label} (${el.val.toFixed(3)})</text>`;
    });

    [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0].forEach((ep) => {
      s += `<text x="${xOf(ep)}" y="${H - padB + 18}" font-size="11" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${ep.toFixed(1)} ep</text>`;
    });
    s += `<text x="${padL + pW / 2}" y="${H - 14}" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--ink)">X-Axis: Self-Supervised Pretraining Duration (Epochs over 809,620 Unlabelled SDSS FITS Galaxies)</text>`;
    s += `<text transform="translate(17, ${padT + pH / 2}) rotate(-90)" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--ink)">Y-Axis: Held-Out 30-Task Median ROC AUC</text>`;
    svg.innerHTML = s;
  }

  container.querySelectorAll('[data-ro]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-ro]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      readout = btn.dataset.ro;
      draw();
    });
  });
  draw();
}

function mountDepthEmergence(container, coreData) {
  if (!container || !coreData || !coreData.depth_medians) return;
  let kind = 'binary';
  let singleTargetKey = '';
  let selBlock = 10;
  const targetEntries = Object.entries(coreData.depth_targets || {});

  const BLOCK_NOTES = {
    0: '<strong>Block 0 (Patchify + First Layer):</strong> Raw 16&times;16 patch projections barely exceed an untrained random ViT; tokens only know local brightness and <em>g&minus;r&minus;i</em> colour contrast.',
    1: '<strong>Block 1 (Early Edge Separation):</strong> True LeJEPA already separates cleanly above the shaded random-projection zone by suppressing independent sky-patch jitter.',
    2: '<strong>Block 2 (Local Isophote Gradients):</strong> Oriented ridge and inner surface-brightness gradients begin linking adjacent galaxy patches.',
    3: '<strong>Block 3 (Inner Core vs. Disc Contrast):</strong> Bulge concentration and overall disc ellipticity rise sharply in True LeJEPA and MoCo-v3 while MAE remains near the random bound.',
    4: '<strong>Block 4 (Multi-Patch Coupling):</strong> Attention heads start bridging central 4&times;4 core patches with the surrounding 48-token outer-disc annulus.',
    5: '<strong>Block 5 (Pre-Core Compression):</strong> High-frequency pixel speckle is progressively damped out of view-invariant encoders.',
    6: '<strong>Block 6 (Mid-Layer 16-D Semantic Bottleneck):</strong> Halfway through the network, global disc inclination, smoothness, and spiral presence are already strongly established inside the 16-D causal core.',
    7: '<strong>Block 7 (Fine Structural Disentanglement):</strong> Conditional sub-features — stellar bars, spiral arm winding, and ring parity — sharpen rapidly across Blocks 7–9.',
    8: '<strong>Block 8 (Global Symmetry Integration):</strong> Opposing spiral arcs and tidal asymmetries across distant quadrants combine into global morphological descriptors.',
    9: '<strong>Block 9 (High-Rank Readout Maturity):</strong> Expert out-of-distribution Hubble-stage ordering (EFIGI &tau;) approaches its peak linear separability.',
    10: '<strong>Block 10 (Penultimate Peak Readout Layer):</strong> Maximum linear separability across all 30 binary GZ2 tasks, 4 ordinal tasks, and 7 EFIGI expert OOD benchmarks before the final SSL output layer.',
    11: '<strong>Block 11 (Final SSL Objective Interface):</strong> Slight dip in masked/unregularised models where final-block weights specialise for patch prediction rather than pure linear morphology.',
  };

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Layer-by-Layer Morphological Emergence Explorer (Blocks b0 &rarr; b11 vs. Untrained Bound)</h3>
          <p class="fig-sub">
            How deep inside a Vision Transformer do spiral arms, bars, and expert Hubble types become linearly readable? The shaded terracotta floor shows what an <strong>untrained random ViT</strong> already achieves from raw patch statistics; height above that shaded floor is <strong>genuine learned morphological representation</strong>. Click any block milestone (<code>b0..b11</code>) on the chart or pills below to inspect that layer.
          </p>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <div class="seg-group">
            <button class="seg-btn active" data-dk="binary">30 GZ2 Binary (ROC AUC)</button>
            <button class="seg-btn" data-dk="ordinal">4 GZ2 Ordinal (Kendall &tau;)</button>
            <button class="seg-btn" data-dk="efigi">7 EFIGI Expert OOD (&tau;)</button>
          </div>
          ${
            targetEntries.length
              ? `<select id="depTargetSel" style="font-family:var(--sans);font-size:12px;padding:6px 8px;border-radius:7px;border:1px solid var(--line-strong);background:var(--surface);color:var(--ink);max-width:230px;">
                  <option value="">Category Medians (37 GZ2 + 7 EFIGI)</option>
                  ${targetEntries
                    .map(([tk, tv]) => `<option value="${tk}">${tk.replace(/_/g, ' ')} (${tv.kind === 'binary' ? 'AUC' : 'τ'})</option>`)
                    .join('')}
                </select>`
              : ''
          }
        </div>
      </div>

      <!-- Clickable Layer Milestone Bar -->
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:10px;font-size:11.5px;">
        <span style="font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:0.04em;">Inspect layer milestone:</span>
        ${[
          [0, 'b0 · Raw Patches'],
          [3, 'b3 · Local Gradients'],
          [6, 'b6 · 16-D Core Bottleneck'],
          [10, 'b10 · Peak Readout'],
          [11, 'b11 · Final Output'],
        ]
          .map(
            ([b, lbl]) =>
              `<button class="chip dep-bchip ${b === selBlock ? 'active' : ''}" data-b="${b}" style="font-size:11px;padding:3px 9px;">${lbl}</button>`
          )
          .join('')}
      </div>

      <div class="stage-panel" style="display:grid;grid-template-columns:1.36fr 0.64fr;gap:18px;align-items:center;" class="ap-grid">
        <div>
          <svg id="depSvg" viewBox="0 0 640 295" style="width:100%;height:auto;display:block;"></svg>
        </div>
        <div id="depInspector" style="background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:13px 15px;"></div>
      </div>
    </div>
  `;

  const svg = container.querySelector('#depSvg');
  const inspector = container.querySelector('#depInspector');
  const selEl = container.querySelector('#depTargetSel');
  const series = [
    ['c4_lejepa_d4', 'True LeJEPA', '#1e4d7b', 3.1, 'none'],
    ['c2_moco_d4', 'MoCo-v3', '#186a46', 2.4, 'none'],
    ['b1_beta0', 'No-SIGReg', '#716e68', 2.0, 'none'],
    ['c1_ijepa_d4', 'I-JEPA', '#c86d3b', 2.3, 'none'],
    ['c3_mae_d4', 'MAE', '#8b5fbf', 2.2, 'none'],
    ['untrained_max', 'Untrained Random ViT', '#b4441e', 2.0, '5,4'],
  ];

  function draw() {
    let curves = null;
    let isAuc = kind === 'binary';
    let metricName = isAuc ? 'Linear Probe ROC AUC (0.50 = chance)' : 'Kendall Rank Correlation τ (0 = chance)';
    if (singleTargetKey && coreData.depth_targets?.[singleTargetKey]) {
      const tObj = coreData.depth_targets[singleTargetKey];
      isAuc = tObj.kind === 'binary';
      metricName = isAuc ? 'Single-Task ROC AUC' : 'Single-Task Kendall τ';
      curves = {
        ...tObj.metric_by_block,
        untrained_max: tObj.untrained_max_by_block,
      };
    } else {
      curves = coreData.depth_medians[kind];
    }
    if (!curves) return;

    const allVals = [];
    series.forEach(([k]) => {
      (curves[k] || []).forEach((v) => {
        if (Number.isFinite(v)) allVals.push(v);
      });
    });
    const yMin = Math.max(0.0, Math.min(...allVals) - 0.025);
    const yMax = Math.min(1.0, Math.max(...allVals) + 0.025);

    const W = 640,
      H = 295,
      padL = 62,
      padR = 22,
      padT = 20,
      padB = 50;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (b) => padL + (b / 11) * pW;
    const yOf = (v) => padT + (1 - (v - yMin) / Math.max(0.05, yMax - yMin)) * pH;

    let s = '';

    // Shaded Untrained Random-Projection Zone below dashed untrained curve!
    if (curves.untrained_max?.length === 12) {
      const areaPts =
        `M ${xOf(0).toFixed(1)},${(H - padB).toFixed(1)} ` +
        curves.untrained_max.map((v, i) => `L ${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ') +
        ` L ${xOf(11).toFixed(1)},${(H - padB).toFixed(1)} Z`;
      s += `<path d="${areaPts}" fill="rgba(180, 68, 30, 0.10)"/>`;
      s += `<text x="${xOf(5.5)}" y="${H - padB - 7}" font-size="9.8" font-weight="600" text-anchor="middle" fill="#b4441e">Shaded floor: Untrained Random-Weight ViT Baseline</text>`;
    }

    // Active selected block vertical cursor highlight
    s += `<rect x="${xOf(selBlock) - 11}" y="${padT}" width="22" height="${pH}" rx="4" fill="var(--accent-bg)"/>`;
    s += `<line x1="${xOf(selBlock)}" y1="${padT}" x2="${xOf(selBlock)}" y2="${H - padB}" stroke="var(--accent)" stroke-width="1.6" stroke-dasharray="3,2"/>`;

    for (let ti = 0; ti <= 4; ti++) {
      const v = yMin + (ti / 4) * (yMax - yMin);
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-opacity="0.55" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 8}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    }

    series.forEach(([k, lbl, col, w, dash]) => {
      const ys = curves[k];
      if (!ys) return;
      const p = ys.map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
      s += `<path d="${p}" fill="none" stroke="${col}" stroke-width="${w}" stroke-dasharray="${dash}"/>`;
      ys.forEach((v, i) => {
        const isSel = i === selBlock;
        s += `<circle class="dep-pt" data-b="${i}" cx="${xOf(i)}" cy="${yOf(v)}" r="${isSel ? 5.2 : 3.5}" fill="${col}" stroke="${isSel ? '#fff' : 'none'}" stroke-width="1.4" style="cursor:pointer;"><title>${lbl} @ Block b${i}: ${v.toFixed(4)}</title></circle>`;
      });
    });

    for (let b = 0; b <= 11; b++) {
      const isSel = b === selBlock;
      s += `<text class="dep-pt" data-b="${b}" x="${xOf(b)}" y="${H - padB + 17}" font-size="10.8" font-weight="${isSel ? '700' : '500'}" text-anchor="middle" fill="${isSel ? 'var(--accent)' : 'var(--ink)'}" font-family="JetBrains Mono, monospace" style="cursor:pointer;">b${b}</text>`;
    }

    s += `<text x="${padL + pW / 2}" y="${H - 9}" font-size="10.8" font-weight="600" text-anchor="middle" fill="var(--ink)">X-Axis: Transformer Layer Depth (b0 Patch Input &rarr; b6 Mid-Layer Core &rarr; b11 Final Block)</text>`;
    s += `<text transform="translate(15, ${padT + pH / 2}) rotate(-90)" font-size="10.8" font-weight="600" text-anchor="middle" fill="var(--ink)">Y-Axis: ${metricName}</text>`;
    svg.innerHTML = s;

    svg.querySelectorAll('.dep-pt').forEach((el) => {
      el.addEventListener('click', () => {
        selBlock = Number(el.dataset.b);
        syncBlockChips();
        draw();
      });
    });

    // Populate Right-Hand Layer Milestone Inspector
    const untVal = curves.untrained_max?.[selBlock] ?? yMin;
    inspector.innerHTML = `
      <div style="font-size:12px;line-height:1.5;color:var(--ink-body);margin-bottom:10px;padding-bottom:9px;border-bottom:1px solid var(--line);">
        ${BLOCK_NOTES[selBlock] || ''}
      </div>
      <div style="display:flex;justify-content:space-between;font-size:11px;font-weight:700;color:var(--muted);margin-bottom:6px;text-transform:uppercase;letter-spacing:0.04em;">
        <span>Score at Block b${selBlock}</span>
        <span>Gain vs. Untrained</span>
      </div>
      ${series
        .slice(0, 5)
        .map(([k, lbl, col]) => {
          const val = curves[k]?.[selBlock] ?? 0;
          const gain = val - untVal;
          const pctW = Math.max(4, ((val - yMin) / Math.max(0.05, yMax - yMin)) * 100);
          return `
          <div style="margin:6px 0;">
            <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:2px;">
              <strong style="color:${col};">${lbl}</strong>
              <span style="font-family:var(--mono);font-size:11px;"><strong>${val.toFixed(3)}</strong> <span style="color:${gain >= 0.02 ? 'var(--emerald)' : 'var(--muted)'};">(${gain >= 0 ? '+' : ''}${gain.toFixed(3)})</span></span>
            </div>
            <div style="height:6px;background:var(--line);border-radius:3px;overflow:hidden;">
              <div style="width:${Math.min(100, pctW).toFixed(1)}%;height:100%;background:${col};border-radius:3px;"></div>
            </div>
          </div>`;
        })
        .join('')}
      <div style="margin-top:8px;font-size:11px;font-family:var(--mono);color:#b4441e;">
        Untrained Random Bound @ b${selBlock}: ${untVal.toFixed(3)}
      </div>
    `;
  }

  function syncBlockChips() {
    container.querySelectorAll('.dep-bchip').forEach((b) => {
      b.classList.toggle('active', Number(b.dataset.b) === selBlock);
    });
  }

  container.querySelectorAll('.dep-bchip').forEach((btn) => {
    btn.addEventListener('click', () => {
      selBlock = Number(btn.dataset.b);
      syncBlockChips();
      draw();
    });
  });

  container.querySelectorAll('[data-dk]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-dk]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      kind = btn.dataset.dk;
      singleTargetKey = '';
      if (selEl) selEl.value = '';
      draw();
    });
  });
  if (selEl) {
    selEl.addEventListener('change', () => {
      singleTargetKey = selEl.value;
      draw();
    });
  }
  draw();
}

async function init() {
  setupTheme();
  setupScrollSpy();
  safeMount('ConceptDiagrams', () => mountConceptDiagrams());

  const [
    coreData,
    microData,
    apertureData,
    floorData,
    deep384,
    m9Data,
    p12a,
    p12b,
    plateMeta,
    plateBin,
    neuronMeta,
    neuronBin,
    p12eData,
    p13aData,
    p13bData,
    p13cData,
  ] = await Promise.all([
    loadJson('./data/core.json'),
    loadJson('./data/phase11f_goodfire_microscope.json'),
    loadJson('./data/aperture_live_sweep.json', true),
    loadJson('./data/phase11i_floor_forensics.json', true),
    loadJson('./data/phase11g_full384_deep_dive.json', true),
    loadJson('./data/phase12c_all9_manifolds.json', true),
    loadJson('./data/phase12a_computational_equiv.json', true),
    loadJson('./data/phase12b_commutation_and_dynamics.json', true),
    loadJson('./data/almagest_9models_meta.json', true),
    loadBinary('./data/almagest_9models.bin', true),
    loadJson('./data/neurons_9models_meta.json', true),
    loadBinary('./data/neurons_9models.bin', true),
    loadJson('./data/phase12e_circuits_and_attention.json', true),
    loadJson('./data/phase13a_cross_telescope_physics_anomalies.json', true),
    loadJson('./data/phase13b_depth_decoder_and_3dfibre.json', true),
    loadJson('./data/phase13c_translation_repair_and_multiseed.json', true),
  ]);

  // Chapter 1
  safeMount('PatchSkyInspector', () =>
    mountPatchSkyInspector(document.getElementById('widgetPatchSky'), coreData, microData, apertureData)
  );
  safeMount('Trajectories', () => mountTrajectoriesChart(document.getElementById('widgetTrajectories'), coreData));

  // Chapter 2
  safeMount('CapacityAndLadder', () => mountCapacityAndLadder(document.getElementById('widgetCapacityLadder'), coreData));
  safeMount('DepthEmergence', () => mountDepthEmergence(document.getElementById('widgetEmergence'), coreData));
  safeMount('DecalsReferee', () => mountDecalsReferee(document.getElementById('widgetDecals'), coreData));

  // Chapter 3
  safeMount('AlmagestPlate', () => mountAlmagestPlate(document.getElementById('widgetAlmagestPlate'), plateMeta, plateBin));
  safeMount('All9Manifolds', () => mountAll9ManifoldsStudio(document.getElementById('widgetAll9Manifolds'), m9Data));

  // Chapter 4
  safeMount('Subspace', () => mountSubspaceExplorer(document.getElementById('widgetSubspace'), coreData));
  safeMount('TomographyAndNuisance', () => mountTomographyAndNuisance(document.getElementById('widgetTomography'), coreData));

  // Chapter 5 — Unified All-9-Model 3D Architecture, Receptive Field, Exemplar & Radial Wheel Observatory
  safeMount('UnifiedNeuronObservatory', () =>
    mountUnifiedNeuronObservatory(
      document.getElementById('widgetUnifiedNeurons'),
      neuronMeta,
      neuronBin,
      plateMeta,
      plateBin,
      deep384
    )
  );
  safeMount('FloorForensics', () => mountFloorForensicsExplorer(document.getElementById('widgetFloorForensics'), floorData));
  safeMount('LowRankToy', () => mountLowRankToy(document.getElementById('widgetLowRankToy')));
  safeMount('ArtefactDirections', () => mountArtefactDirections(document.getElementById('widgetArtefacts'), coreData));

  // Chapter 6
  safeMount('InteractiveCircuit', () => mountInteractiveCircuit(document.getElementById('widgetCircuit'), coreData, p12eData));
  safeMount('VisualCircuitsGallery', () => mountVisualCircuitsGallery(document.getElementById('widgetFoundCircuits'), p12eData, deep384));
  safeMount('Attention72', () => mountAttention72(document.getElementById('widgetAttention72'), deep384, p12eData));

  // Chapter 7
  safeMount('Phase12', () => mountPhase12(document.getElementById('widgetPhase12'), p12a, p12b));

  // Chapter 8 — Phase 13 Frontiers (Cross-Telescope, Physics Grounding, Counterfactuals & Shortcut Repair)
  safeMount('CrossTelescopeAndPhysics', () =>
    mountCrossTelescopeAndPhysics(document.getElementById('widgetCrossTelescope'), p13aData)
  );
  safeMount('CounterfactualsAnd3DFibre', () =>
    mountCounterfactualsAnd3DFibre(document.getElementById('widgetCounterfactuals'), p13bData)
  );
  safeMount('TranslationRepairAndMultiSeed', () =>
    mountTranslationRepairAndMultiSeed(document.getElementById('widgetTranslationRepair'), p13cData)
  );
}

init();
