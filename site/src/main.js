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
import {
  mountConsensus16BasisExplorer,
  mountAmbiguityAndCompositional,
  mountFourierDreamsExplorer,
  mountSaeVsNativeCircuitComparison,
  mountCrossLayer12x12AndClocks,
  mountSpectroscopicAstrophysics,
} from './components/Phase14DeepDives.js';
import {
  mountClassicalAndCompressionExplorer,
  mountObservableDimensionalityExplorer,
  mountWhiteningTheoryAndSaeCrucible,
  mountJacobianAndFrankensteinExplorer,
  mountMangaAndInferenceExplorer,
  mountMinimalNetworksAndSymExplorer,
} from './components/ExtendedProgrammeFigures.js';
import {
  mountPrologueDissertationExplorer,
  mountIntroThreeConvergenceRoadmap,
  mountCh1SingleExposureNoiseToy,
  mountCh3HaufeVectorGeometryToy,
  mountPhase15ParityAndSymmetryExplorer,
  mountUniversalStateSpaceExplorer,
  mountExternalCleanlinessAndCounterexample,
  mountCh7FrankensteinParadoxCard,
  mountCh8FundamentalPlaneCard,
  mountSpatialFunnelAndCapacityExplorer,
  mountGrandSynthesisMatrix,
  mountGlobalAndSurveyUniversalityStudio,
} from './components/Phase15And16SynthesisFigures.js';
import { bindGlobalProseDrivers } from './components/GalaxySpecimenModal.js';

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

function mountTrajectoriesChart(container, coreData, d1Traj) {
  if (!container || !coreData) return;
  let readout = 'mean_b11';
  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Pretraining trajectories across 809,620 galaxies (4-epoch ladder + 12-epoch scaling run)</h3>
          <p class="fig-sub">
            Compare plain unmasked pooling (all 256 patches) against masking out the outer sky ring at test time (1.5 <em>R</em><sub>petro</sub>) &mdash; including our extended 12-epoch LeJEPA run reaching 0.880 AUC by Epoch 5.0.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-ro="mean_b11">Unmasked (all 256 patches)</button>
          <button class="seg-btn" data-ro="gmask15_b11">Sky-masked (1.5 R_petro)</button>
        </div>
      </div>
      <div class="stage-panel">
        <svg id="trajSvg" viewBox="0 0 900 296" style="width:100%;height:auto;display:block;"></svg>
      </div>
      <div class="fig-takeaway" id="trajTakeaway"></div>
    </div>
  `;

  const svg = container.querySelector('#trajSvg');
  const takeawayEl = container.querySelector('#trajTakeaway');
  const arms = [
    ['c4_lejepa_d4', 'LeJEPA (4 ep)', '#1e4d7b', 2.8],
    ['c2_moco_d4', 'MoCo-v3', '#186a46', 2.3],
    ['c1_ijepa_d4', 'I-JEPA', '#c86d3b', 2.3],
    ['b1_beta0', 'No-SIGReg', '#716e68', 1.9],
    ['c3_mae_d4', 'MAE', '#8b5fbf', 2.1],
  ];

  function draw() {
    const segs12 = (d1Traj?.segments || []).filter((sg) => sg?.probe?.readouts?.[readout]);
    const maxEp = segs12.length ? Math.max(4.0, ...segs12.map((sg) => sg.epoch)) : 4.0;
    const W = 900,
      H = 296,
      padL = 58,
      padR = 162,
      padT = 24,
      padB = 46;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (ep) => padL + ((ep - 0.5) / (maxEp - 0.5)) * pW;
    const yOf = (v) => padT + (1 - (v - 0.65) / 0.25) * pH;
    let s = '';

    [0.65, 0.7, 0.75, 0.8, 0.85, 0.9].forEach((v) => {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 9}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    });

    const sup = coreData.baselines.supervised_vit;
    s += `<line x1="${padL}" y1="${yOf(sup)}" x2="${W - padR}" y2="${yOf(sup)}" stroke="var(--warm)" stroke-width="1.6" stroke-dasharray="6,4"/>`;
    s += `<text x="${padL + 8}" y="${yOf(sup) - 6}" font-size="10.5" text-anchor="start" fill="var(--warm)" font-weight="600">Matched supervised ViT-S/16 reference (${sup.toFixed(3)} AUC)</text>`;

    const endLabels = [];
    arms.forEach(([key, label, col, width]) => {
      const tr = coreData.trajectories[key];
      if (!tr) return;
      const ys = tr[readout];
      const path = tr.epochs.map((ep, i) => `${i === 0 ? 'M' : 'L'}${xOf(ep).toFixed(1)},${yOf(ys[i]).toFixed(1)}`).join(' ');
      s += `<path d="${path}" fill="none" stroke="${col}" stroke-width="${width}"/>`;
      tr.epochs.forEach((ep, i) => {
        s += `<circle cx="${xOf(ep)}" cy="${yOf(ys[i])}" r="3.4" fill="${col}"><title>${label} @ epoch ${ep}: ${ys[i]} AUC</title></circle>`;
      });
      const lastEp = tr.epochs[tr.epochs.length - 1];
      const lastVal = ys[ys.length - 1];
      endLabels.push({ label, col, x: xOf(lastEp), y: yOf(lastVal), val: lastVal });
    });

    if (segs12.length) {
      const p12 = segs12
        .map((sg, i) => `${i === 0 ? 'M' : 'L'}${xOf(sg.epoch).toFixed(1)},${yOf(sg.probe.readouts[readout].median_binary_auc).toFixed(1)}`)
        .join(' ');
      s += `<path d="${p12}" fill="none" stroke="#b4441e" stroke-width="2.5" stroke-dasharray="5,3"/>`;
      segs12.forEach((sg) => {
        const val = sg.probe.readouts[readout].median_binary_auc;
        s += `<rect x="${(xOf(sg.epoch) - 3.3).toFixed(1)}" y="${(yOf(val) - 3.3).toFixed(1)}" width="6.6" height="6.6" rx="1.2" fill="#b4441e"><title>LeJEPA (12-ep run) @ epoch ${sg.epoch}: ${val.toFixed(4)} AUC</title></rect>`;
      });
      const lastSg = segs12[segs12.length - 1];
      const lastV12 = lastSg.probe.readouts[readout].median_binary_auc;
      endLabels.push({ label: 'LeJEPA (12-ep @ 5.0)', col: '#b4441e', x: W - padR, y: yOf(lastV12), val: lastV12 });
    }

    endLabels.sort((a, b) => a.y - b.y);
    for (let i = 1; i < endLabels.length; i++) {
      if (endLabels[i].y - endLabels[i - 1].y < 14) {
        endLabels[i].y = endLabels[i - 1].y + 14;
      }
    }
    endLabels.forEach((el) => {
      s += `<text x="${W - padR + 10}" y="${el.y + 4}" font-size="10.8" font-weight="600" fill="${el.col}">${el.label} (${el.val.toFixed(3)})</text>`;
    });

    const tickEps = maxEp >= 5.0 ? [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0] : [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
    tickEps.forEach((ep) => {
      s += `<text x="${xOf(ep)}" y="${H - padB + 18}" font-size="10.2" text-anchor="middle" fill="var(--ink)" font-family="JetBrains Mono, monospace">${ep.toFixed(1)}</text>`;
    });
    s += `<text x="${padL + pW / 2}" y="${H - 8}" font-size="10.8" font-weight="500" text-anchor="middle" fill="var(--muted)">Pretraining epochs over 809,620 unlabelled SDSS galaxies</text>`;
    s += `<text transform="translate(15, ${padT + pH / 2}) rotate(-90)" font-size="10.5" font-weight="500" text-anchor="middle" fill="var(--muted)">30-task median ROC AUC</text>`;
    svg.innerHTML = s;

    const leLast = segs12.length
      ? segs12[segs12.length - 1].probe.readouts[readout].median_binary_auc
      : (coreData.trajectories.c4_lejepa_d4?.[readout]?.slice(-1)[0] ?? 0.877);
    const maeLast = coreData.trajectories.c3_mae_d4?.[readout]?.slice(-1)[0] ?? 0.692;
    takeawayEl.innerHTML =
      readout === 'gmask15_b11'
        ? `Masking out outer sky tokens at test time rescues MAE to <strong>${maeLast.toFixed(3)} AUC</strong>, confirming its central patches learned real structure that empty sky had drowned out.`
        : `Averaging all 256 patches with zero masking, LeJEPA reaches <strong>0.877 AUC</strong> in 4 epochs and <strong>${leLast.toFixed(3)} AUC</strong> by Epoch 5.0 of our 12-epoch scaling run &mdash; virtually matching the supervised ViT-S/16 ceiling (0.881).`;
  }

  function setPool(ro) {
    readout = ro === 'gmask15_b11' ? 'gmask15_b11' : 'mean_b11';
    container.querySelectorAll('[data-ro]').forEach((b) => b.classList.toggle('active', b.dataset.ro === readout));
    draw();
  }

  container.querySelectorAll('[data-ro]').forEach((btn) => {
    btn.addEventListener('click', () => setPool(btn.dataset.ro));
  });
  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target === 'traj' && action === 'pool') setPool(arg);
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
    0: '<strong>Block 0 (Patchify):</strong> First-layer patch projections barely exceed an untrained random ViT; tokens reflect local brightness and optical colour.',
    1: '<strong>Block 1:</strong> LeJEPA already separates above the untrained baseline by cancelling independent sky-patch fluctuations.',
    2: '<strong>Block 2:</strong> Local oriented ridge and inner surface-brightness gradients link neighbouring galaxy patches.',
    3: '<strong>Block 3:</strong> Bulge concentration and disc ellipticity climb in LeJEPA and MoCo-v3 while MAE hugs the untrained floor.',
    4: '<strong>Block 4:</strong> Self-attention begins coupling central core patches with the surrounding outer-disc ring.',
    5: '<strong>Block 5:</strong> High-frequency pixel grain is progressively damped out of view-invariant encoders.',
    6: '<strong>Block 6:</strong> Global disc tilt, smoothness, and spiral presence are strongly established halfway through the transformer.',
    7: '<strong>Block 7:</strong> Conditional sub-structures &mdash; stellar bars, arm winding, and rings &mdash; sharpen across Blocks 7&ndash;9.',
    8: '<strong>Block 8:</strong> Opposing spiral arcs and tidal asymmetries combine across quadrants into global descriptors.',
    9: '<strong>Block 9:</strong> Professional astronomer Hubble-stage ordering (EFIGI &tau;) approaches peak linear separability.',
    10: '<strong>Block 10 (Peak readout):</strong> Maximum linear separability across binary GZ2 tasks, ordinal tasks, and professional EFIGI grades.',
    11: '<strong>Block 11 (Final block):</strong> Slight dip in masked encoders where final weights specialise for patch prediction.',
  };

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Where galaxy structure emerges across depth</h3>
          <p class="fig-sub">
            Height above the shaded terracotta floor (an untrained random-weight ViT probed on the same 10,000-galaxy layer-probe split) measures genuine learned morphology from Block 0 to Block 11.
          </p>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <div class="seg-group">
            <button class="seg-btn active" data-dk="binary">30 GZ2 binary (AUC)</button>
            <button class="seg-btn" data-dk="ordinal">4 ordinal (&tau;)</button>
            <button class="seg-btn" data-dk="efigi">7 EFIGI expert (&tau;)</button>
          </div>
          ${
            targetEntries.length
              ? `<select id="depTargetSel" class="chip" style="font-size:11.5px;">
                  <option value="">All tasks (category median)</option>
                  ${targetEntries
                    .map(([tk, tv]) => `<option value="${tk}">${tk.replace(/_/g, ' ')} (${tv.kind === 'binary' ? 'AUC' : 'τ'})</option>`)
                    .join('')}
                </select>`
              : ''
          }
        </div>
      </div>

      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:10px;font-size:11.5px;">
        <span style="font-weight:600;color:var(--muted);">Layer milestones:</span>
        ${[
          [0, 'b0 · Raw patches'],
          [1, 'b1 · Early separation'],
          [3, 'b3 · Core vs. disc'],
          [6, 'b6 · Mid-layer'],
          [10, 'b10 · Peak readout'],
          [11, 'b11 · Final block'],
        ]
          .map(
            ([b, lbl]) =>
              `<button class="chip dep-bchip ${b === selBlock ? 'active' : ''}" data-b="${b}" style="font-size:11px;padding:3px 9px;">${lbl}</button>`
          )
          .join('')}
      </div>

      <div class="ap-grid" style="display:grid;grid-template-columns:1.36fr 0.64fr;gap:22px;align-items:center;">
        <div>
          <svg id="depSvg" viewBox="0 0 640 296" style="width:100%;height:auto;display:block;"></svg>
        </div>
        <div id="depInspector" style="padding:8px 0 8px 18px;border-left:1px solid var(--line);"></div>
      </div>

      <div class="fig-takeaway" id="depTakeaway"></div>
    </div>
  `;

  const svg = container.querySelector('#depSvg');
  const inspector = container.querySelector('#depInspector');
  const selEl = container.querySelector('#depTargetSel');
  const takeawayEl = container.querySelector('#depTakeaway');
  const series = [
    ['c4_lejepa_d4', 'LeJEPA', '#1e4d7b', 3.0, 'none'],
    ['c2_moco_d4', 'MoCo-v3', '#186a46', 2.3, 'none'],
    ['b1_beta0', 'No-SIGReg', '#716e68', 1.9, 'none'],
    ['c1_ijepa_d4', 'I-JEPA', '#c86d3b', 2.2, 'none'],
    ['c3_mae_d4', 'MAE', '#8b5fbf', 2.1, 'none'],
    ['untrained_max', 'Untrained random ViT', '#b4441e', 1.9, '5,4'],
  ];

  function draw() {
    let curves = null;
    let isAuc = kind === 'binary';
    let metricName = isAuc ? 'Probe ROC AUC' : 'Kendall rank τ';
    if (singleTargetKey && coreData.depth_targets?.[singleTargetKey]) {
      const tObj = coreData.depth_targets[singleTargetKey];
      isAuc = tObj.kind === 'binary';
      metricName = isAuc ? 'Task ROC AUC' : 'Task Kendall τ';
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
      H = 296,
      padL = 56,
      padR = 20,
      padT = 20,
      padB = 46;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (b) => padL + (b / 11) * pW;
    const yOf = (v) => padT + (1 - (v - yMin) / Math.max(0.05, yMax - yMin)) * pH;

    let s = '';

    if (curves.untrained_max?.length === 12) {
      const areaPts =
        `M ${xOf(0).toFixed(1)},${(H - padB).toFixed(1)} ` +
        curves.untrained_max.map((v, i) => `L ${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ') +
        ` L ${xOf(11).toFixed(1)},${(H - padB).toFixed(1)} Z`;
      s += `<path d="${areaPts}" fill="rgba(180, 68, 30, 0.09)"/>`;
      s += `<text x="${xOf(5.5)}" y="${H - padB - 7}" font-size="9.6" font-weight="600" text-anchor="middle" fill="#b4441e">Untrained random-weight ViT baseline</text>`;
    }

    s += `<rect x="${xOf(selBlock) - 11}" y="${padT}" width="22" height="${pH}" rx="4" fill="var(--accent-bg)"/>`;
    s += `<line x1="${xOf(selBlock)}" y1="${padT}" x2="${xOf(selBlock)}" y2="${H - padB}" stroke="var(--accent)" stroke-width="1.5" stroke-dasharray="3,2"/>`;

    for (let ti = 0; ti <= 4; ti++) {
      const v = yMin + (ti / 4) * (yMax - yMin);
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line)" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 8}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    }

    series.forEach(([k, lbl, col, w, dash]) => {
      const ys = curves[k];
      if (!ys) return;
      const p = ys.map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
      s += `<path d="${p}" fill="none" stroke="${col}" stroke-width="${w}" stroke-dasharray="${dash}"/>`;
      ys.forEach((v, i) => {
        const isSel = i === selBlock;
        s += `<circle class="dep-pt" data-b="${i}" cx="${xOf(i)}" cy="${yOf(v)}" r="${isSel ? 5.0 : 3.4}" fill="${col}" stroke="${isSel ? 'var(--bg)' : 'none'}" stroke-width="1.4" style="cursor:pointer;"><title>${lbl} @ Block b${i}: ${v.toFixed(4)}</title></circle>`;
      });
    });

    for (let b = 0; b <= 11; b++) {
      const isSel = b === selBlock;
      s += `<text class="dep-pt" data-b="${b}" x="${xOf(b)}" y="${H - padB + 17}" font-size="10.5" font-weight="${isSel ? '700' : '500'}" text-anchor="middle" fill="${isSel ? 'var(--accent)' : 'var(--ink)'}" font-family="JetBrains Mono, monospace" style="cursor:pointer;">b${b}</text>`;
    }

    s += `<text x="${padL + pW / 2}" y="${H - 7}" font-size="10.8" font-weight="500" text-anchor="middle" fill="var(--muted)">Transformer block depth (b0 &rarr; b11)</text>`;
    s += `<text transform="translate(15, ${padT + pH / 2}) rotate(-90)" font-size="10.5" font-weight="500" text-anchor="middle" fill="var(--muted)">${metricName}</text>`;
    svg.innerHTML = s;

    svg.querySelectorAll('.dep-pt').forEach((el) => {
      el.addEventListener('click', () => {
        selBlock = Number(el.dataset.b);
        syncBlockChips();
        draw();
      });
    });

    const untVal = curves.untrained_max?.[selBlock] ?? yMin;
    const leVal = curves.c4_lejepa_d4?.[selBlock] ?? 0;
    inspector.innerHTML = `
      <div style="font-size:12px;line-height:1.5;color:var(--ink-body);margin-bottom:10px;padding-bottom:9px;border-bottom:1px solid var(--line);">
        ${BLOCK_NOTES[selBlock] || ''}
      </div>
      <div style="display:flex;justify-content:space-between;font-size:10.5px;font-weight:600;color:var(--muted);margin-bottom:6px;text-transform:uppercase;letter-spacing:0.05em;">
        <span>Block b${selBlock}</span>
        <span>Gain over untrained</span>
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
            <div style="height:5px;background:var(--line);border-radius:3px;overflow:hidden;">
              <div style="width:${Math.min(100, pctW).toFixed(1)}%;height:100%;background:${col};border-radius:3px;"></div>
            </div>
          </div>`;
        })
        .join('')}
      <div style="margin-top:8px;font-size:11px;font-family:var(--mono);color:#b4441e;">
        Untrained bound @ b${selBlock}: ${untVal.toFixed(3)}
      </div>
    `;

    takeawayEl.innerHTML = `At <strong>Block b${selBlock}</strong>, LeJEPA scores <strong>${leVal.toFixed(3)}</strong> (${leVal - untVal >= 0 ? '+' : ''}${(leVal - untVal).toFixed(3)} above an untrained random ViT).`;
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

  function setKind(dk) {
    kind = ['binary', 'ordinal', 'efigi'].includes(dk) ? dk : 'binary';
    singleTargetKey = '';
    if (selEl) selEl.value = '';
    container.querySelectorAll('[data-dk]').forEach((b) => b.classList.toggle('active', b.dataset.dk === kind));
    draw();
  }

  container.querySelectorAll('[data-dk]').forEach((btn) => {
    btn.addEventListener('click', () => setKind(btn.dataset.dk));
  });
  if (selEl) {
    selEl.addEventListener('change', () => {
      singleTargetKey = selEl.value;
      draw();
    });
  }

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target !== 'emerg') return;
    if (action === 'block') {
      selBlock = Math.max(0, Math.min(11, Number(arg) || 10));
      syncBlockChips();
      draw();
    } else if (action === 'cat') {
      setKind(arg);
    }
  });

  draw();
}

async function init() {
  setupTheme();
  setupScrollSpy();
  bindGlobalProseDrivers();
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
    p14aData,
    p14bData,
    p14cData,
    extAData,
    extBData,
    extCData,
    extDData,
    extEData,
    extFData,
    extGData,
    extHData,
    p15aData,
    p15bData,
    p15cData,
    p15dData,
    p15eData,
    p16aData,
    p16bData,
    p17Data,
    p18Data,
    d1TrajData,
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
    loadJson('./data/phase14a_basis_and_stratified_id.json', true),
    loadJson('./data/phase14b_spectroscopy_ambiguity_compositional.json', true),
    loadJson('./data/phase14c_circuits_depth12x12_dreams.json', true),
    loadJson('./data/ext_workstream_a.json', true),
    loadJson('./data/ext_workstream_b.json', true),
    loadJson('./data/ext_workstream_c.json', true),
    loadJson('./data/ext_workstream_d.json', true),
    loadJson('./data/ext_workstream_e.json', true),
    loadJson('./data/ext_workstream_f.json', true),
    loadJson('./data/ext_workstream_g.json', true),
    loadJson('./data/ext_workstream_h.json', true),
    loadJson('./data/ext_p15a_math_rigour.json', true),
    loadJson('./data/ext_p15b_cleanliness_external.json', true),
    loadJson('./data/ext_p15c_symmetry_ladder.json', true),
    loadJson('./data/ext_p15d_fisher_neural_grid.json', true),
    loadJson('./data/ext_p15e_spatial_funnel.json', true),
    loadJson('./data/ext_p16a_universal_state_coarse_graining.json', true),
    loadJson('./data/ext_p16b_multisurvey_and_tng_dynamics.json', true),
    loadJson('./data/ext_p17_dissertation_18models.json', true),
    loadJson('./data/ext_p18_global_survey_universality.json', true),
    loadJson('./data/d1_lejepa_12ep_trajectory.json', true),
  ]);

  // Prologue & Intro Roadmap
  safeMount('PrologueDissertation', () =>
    mountPrologueDissertationExplorer(document.getElementById('widgetPrologueDissertation'), p17Data)
  );

  // Intro Roadmap
  safeMount('IntroThreeConvergence', () =>
    mountIntroThreeConvergenceRoadmap(document.getElementById('widgetIntroRoadmap'), plateMeta)
  );

  // Chapter 1
  safeMount('PatchSkyInspector', () =>
    mountPatchSkyInspector(document.getElementById('widgetPatchSky'), coreData, microData, apertureData)
  );
  safeMount('Ch1SingleExposureNoise', () =>
    mountCh1SingleExposureNoiseToy(document.getElementById('widgetCh1NoiseToy'), p15aData)
  );
  safeMount('Trajectories', () => mountTrajectoriesChart(document.getElementById('widgetTrajectories'), coreData, d1TrajData));

  // Chapter 2
  safeMount('CapacityAndLadder', () => mountCapacityAndLadder(document.getElementById('widgetCapacityLadder'), coreData));
  safeMount('ClassicalScattering', () =>
    mountClassicalAndCompressionExplorer(document.getElementById('widgetClassicalScattering'), extAData)
  );
  safeMount('DepthEmergence', () => mountDepthEmergence(document.getElementById('widgetEmergence'), coreData));
  safeMount('DecalsReferee', () => mountDecalsReferee(document.getElementById('widgetDecals'), coreData));

  // Chapter 3
  safeMount('Ch3HaufeVectorToy', () => mountCh3HaufeVectorGeometryToy(document.getElementById('widgetHaufeToy')));
  safeMount('AlmagestPlate', () => mountAlmagestPlate(document.getElementById('widgetAlmagestPlate'), plateMeta, plateBin));
  safeMount('All9Manifolds', () => mountAll9ManifoldsStudio(document.getElementById('widgetAll9Manifolds'), m9Data));
  safeMount('AmbiguityAndCompositional', () =>
    mountAmbiguityAndCompositional(document.getElementById('widgetAmbiguityCompositional'), p14bData)
  );

  // Chapter 4
  safeMount('Subspace', () => mountSubspaceExplorer(document.getElementById('widgetSubspace'), coreData));
  safeMount('Consensus16Basis', () =>
    mountConsensus16BasisExplorer(document.getElementById('widgetConsensus16Basis'), p14aData)
  );
  safeMount('ObservableDimensionality', () =>
    mountObservableDimensionalityExplorer(
      document.getElementById('widgetObservableDimensionality'),
      extGData,
      extHData,
      extCData
    )
  );
  safeMount('Phase15ParityAndSymmetry', () =>
    mountPhase15ParityAndSymmetryExplorer(
      document.getElementById('widgetPhase15ParitySymmetry'),
      p15aData,
      p15cData,
      p15dData
    )
  );
  safeMount('UniversalStateSpace', () =>
    mountUniversalStateSpaceExplorer(document.getElementById('widgetUniversalStateSpace'), p16aData, p16bData)
  );
  safeMount('GlobalSurveyUniversality', () =>
    mountGlobalAndSurveyUniversalityStudio(document.getElementById('widgetGlobalSurveyUniversality'), p18Data)
  );
  safeMount('TomographyAndNuisance', () => mountTomographyAndNuisance(document.getElementById('widgetTomography'), coreData));

  // Chapter 5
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
  safeMount('FourierDreams', () => mountFourierDreamsExplorer(document.getElementById('widgetFourierDreams'), p14cData));
  safeMount('FloorForensics', () => mountFloorForensicsExplorer(document.getElementById('widgetFloorForensics'), floorData));
  safeMount('LowRankToy', () => mountLowRankToy(document.getElementById('widgetLowRankToy')));
  safeMount('WhiteningCrucible', () =>
    mountWhiteningTheoryAndSaeCrucible(document.getElementById('widgetWhiteningCrucible'), extBData)
  );
  safeMount('ExternalCleanliness', () =>
    mountExternalCleanlinessAndCounterexample(
      document.getElementById('widgetExternalCleanliness'),
      p15aData,
      p15bData
    )
  );
  safeMount('ArtefactDirections', () => mountArtefactDirections(document.getElementById('widgetArtefacts'), coreData));

  // Chapter 6
  safeMount('InteractiveCircuit', () => mountInteractiveCircuit(document.getElementById('widgetCircuit'), coreData, p12eData));
  safeMount('SaeVsNativeCircuit', () =>
    mountSaeVsNativeCircuitComparison(document.getElementById('widgetSaeVsNativeCircuit'), p14cData)
  );
  safeMount('VisualCircuitsGallery', () => mountVisualCircuitsGallery(document.getElementById('widgetFoundCircuits'), p12eData, deep384));
  safeMount('Attention72', () => mountAttention72(document.getElementById('widgetAttention72'), deep384, p12eData));

  // Chapter 7
  safeMount('Phase12', () => mountPhase12(document.getElementById('widgetPhase12'), p12a, p12b));
  safeMount('CrossLayer12x12', () =>
    mountCrossLayer12x12AndClocks(document.getElementById('widgetCrossLayer12x12'), p14cData)
  );
  safeMount('JacobianAndFrankenstein', () =>
    mountJacobianAndFrankensteinExplorer(document.getElementById('widgetFrankenstein'), extDData)
  );
  safeMount('Ch7FrankensteinParadox', () =>
    mountCh7FrankensteinParadoxCard(document.getElementById('widgetFrankensteinParadox'), p15aData)
  );

  // Chapter 8
  safeMount('CrossTelescopeAndPhysics', () =>
    mountCrossTelescopeAndPhysics(document.getElementById('widgetCrossTelescope'), p13aData)
  );
  safeMount('Ch8FundamentalPlane', () =>
    mountCh8FundamentalPlaneCard(document.getElementById('widgetFundamentalPlane'), p15aData)
  );
  safeMount('SpectroscopicAstrophysics', () =>
    mountSpectroscopicAstrophysics(document.getElementById('widgetSpectroscopy'), p14bData)
  );
  safeMount('MangaAndInference', () =>
    mountMangaAndInferenceExplorer(document.getElementById('widgetMangaInference'), extFData)
  );
  safeMount('CounterfactualsAnd3DFibre', () =>
    mountCounterfactualsAnd3DFibre(document.getElementById('widgetCounterfactuals'), p13bData)
  );

  // Chapter 9
  safeMount('TranslationRepairAndMultiSeed', () =>
    mountTranslationRepairAndMultiSeed(document.getElementById('widgetTranslationRepair'), p13cData)
  );

  // Chapter 10
  safeMount('MinimalNetworksAndSym', () =>
    mountMinimalNetworksAndSymExplorer(document.getElementById('widgetMinimalNetworks'), extEData, extHData)
  );
  safeMount('SpatialFunnelAndCapacity', () =>
    mountSpatialFunnelAndCapacityExplorer(document.getElementById('widgetSpatialFunnel'), p15eData)
  );
  safeMount('GrandSynthesisMatrix', () =>
    mountGrandSynthesisMatrix(document.getElementById('widgetGrandSynthesis'), p17Data, p16bData, extBData)
  );
}

init();
