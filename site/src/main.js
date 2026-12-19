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
import { mountGoodfireWheels, mountFloorForensicsExplorer } from './components/GoodfireRadialWheel.js';
import { mountViT3DLayerExplorer } from './components/ViT3DLayerExplorer.js';
import { mountNeuronMicroscope } from './components/NeuronMicroscope.js';
import { mountAll384Primitives } from './components/All384PrimitivesExplorer.js';
import { mountLowRankToy } from './components/LowRankToyModel.js';
import { mountInteractiveCircuit, mountVisualCircuitsGallery } from './components/InteractiveCircuit.js';
import { mountAttention72 } from './components/Attention72Audit.js';
import { mountPhase12 } from './components/Phase12Equivalence.js';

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

function setupGalaxyModal(microData) {
  const modal = document.getElementById('galaxyModal');
  const closeBtn = document.getElementById('gmClose');
  const titleEl = document.getElementById('gmTitle');
  const imgEl = document.getElementById('gmImg');
  const metaEl = document.getElementById('gmMeta');
  const votesEl = document.getElementById('gmVotes');
  if (!modal || !microData) return () => {};

  const close = () => modal.classList.remove('open');
  closeBtn.addEventListener('click', close);
  modal.addEventListener('click', (e) => {
    if (e.target === modal) close();
  });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') close();
  });

  return (gIdx) => {
    const g = microData.galaxies[String(gIdx)];
    if (!g) return;
    const st = microData.stories[g.story];
    titleEl.textContent = `SDSS Galaxy ${g.oid}`;
    imgEl.src = `data:image/webp;base64,${g.img}`;
    imgEl.style.borderColor = st.color;
    metaEl.innerHTML = `
      <div style="font-weight:600;color:var(--ink);margin-bottom:6px;"><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${st.color};margin-right:6px;"></span>${st.name}</div>
      <div>r-band mag: <span class="num">${g.mag_r}</span></div>
      <div>Petrosian radius: <span class="num">${g.petro_r}"</span></div>
      <div>Axis ratio (b/a): <span class="num">${g.expAB_r}</span></div>
      <div>Star / Artefact vote: <span class="num">${Math.round(g.star_art * 100)}%</span></div>
    `;
    const bars = [
      ['Smooth', g.smooth],
      ['Edge-On', g.edge_on],
      ['Spiral Arms', g.spiral],
      ['Central Bar', g.bar],
      ['Comp. Round', g.round],
      ['Merger', g.merger],
    ];
    votesEl.innerHTML =
      `<div style="font-size:11.5px;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;margin-bottom:8px;color:var(--muted);">Raw Galaxy Zoo 2 Votes</div>` +
      bars
        .map(
          ([lbl, v]) => `
        <div class="vote-bar-row">
          <span>${lbl}</span>
          <div class="vote-bar-track"><div class="vote-bar-fill" style="width:${Math.round(v * 100)}%;"></div></div>
          <span style="text-align:right;font-family:var(--mono);font-size:11.5px;">${Math.round(v * 100)}%</span>
        </div>`
        )
        .join('');
    modal.classList.add('open');
  };
}

function mountTrajectoriesChart(container, coreData) {
  if (!container || !coreData) return;
  let readout = 'mean_b11';
  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Pretraining Trajectories Across Four Self-Supervised Families (0.5 &rarr; 4.0 Epochs)</h3>
          <p class="fig-sub">
            Switch between plain global average pooling (where 83.6% of patches are empty sky) and galaxy-masked pooling (1.5 Petrosian radii). True LeJEPA eliminates sky-token dilution natively without needing an aperture mask.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-ro="mean_b11">Global Average Pooling</button>
          <button class="seg-btn" data-ro="gmask15_b11">Galaxy-Masked (1.5 R_petro)</button>
        </div>
      </div>
      <div class="stage-panel">
        <svg id="trajSvg" viewBox="0 0 880 270" style="width:100%;height:auto;display:block;"></svg>
        <div id="trajLeg" style="display:flex;flex-wrap:wrap;gap:16px;margin-top:12px;font-size:12px;color:var(--ink-body);"></div>
      </div>
    </div>
  `;

  const svg = container.querySelector('#trajSvg');
  const leg = container.querySelector('#trajLeg');
  const arms = [
    ['c4_lejepa_d4', 'True LeJEPA', '#1e4d7b', 3.2],
    ['c2_moco_d4', 'MoCo-v3', '#186a46', 2.4],
    ['b1_beta0', 'No-SIGReg', '#716e68', 2.0],
    ['c1_ijepa_d4', 'I-JEPA', '#c86d3b', 2.4],
    ['c3_mae_d4', 'MAE', '#8b5fbf', 2.2],
  ];

  function draw() {
    const W = 880,
      H = 270,
      padL = 50,
      padR = 24,
      padT = 20,
      padB = 36;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (ep) => padL + ((ep - 0.5) / 3.5) * pW;
    const yOf = (v) => padT + (1 - (v - 0.65) / 0.25) * pH;
    let s = '';
    [0.7, 0.75, 0.8, 0.85, 0.9].forEach((v) => {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-opacity="0.55" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 8}" y="${yOf(v) + 4}" font-size="11" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    });
    const sup = coreData.baselines.supervised_vit;
    s += `<line x1="${padL}" y1="${yOf(sup)}" x2="${W - padR}" y2="${yOf(sup)}" stroke="var(--warm)" stroke-width="1.6" stroke-dasharray="6,4"/>`;
    s += `<text x="${W - padR - 4}" y="${yOf(sup) - 6}" font-size="11" text-anchor="end" fill="var(--warm)" font-weight="600">Supervised ViT-S/16 ceiling (${sup})</text>`;

    arms.forEach(([key, label, col, width]) => {
      const tr = coreData.trajectories[key];
      if (!tr) return;
      const ys = tr[readout];
      const path = tr.epochs.map((ep, i) => `${i === 0 ? 'M' : 'L'}${xOf(ep).toFixed(1)},${yOf(ys[i]).toFixed(1)}`).join(' ');
      s += `<path d="${path}" fill="none" stroke="${col}" stroke-width="${width}"/>`;
      tr.epochs.forEach((ep, i) => {
        s += `<circle cx="${xOf(ep)}" cy="${yOf(ys[i])}" r="3.8" fill="${col}"><title>${label} @ ep ${ep}: ${ys[i]}</title></circle>`;
      });
    });
    [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0].forEach((ep) => {
      s += `<text x="${xOf(ep)}" y="${H - padB + 17}" font-size="11" text-anchor="middle" fill="var(--muted)">${ep.toFixed(1)} ep</text>`;
    });
    svg.innerHTML = s;
    leg.innerHTML = arms
      .map(
        ([k, lbl, col]) =>
          `<span><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${col};margin-right:6px;"></span><strong>${lbl}</strong> <span class="num">${coreData.trajectories[k]?.[readout]?.slice(-1)[0]}</span></span>`
      )
      .join('');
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
  const targetEntries = Object.entries(coreData.depth_targets || {});

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Block-by-Block Emergence Across Depth (30 Binary, 4 Ordinal, 7 EFIGI OOD &amp; All 41 Individual Targets)</h3>
          <p class="fig-sub">
            Track when morphological linear separability emerges above the untrained random-projection bound across Vision Transformer blocks <code>b0</code> through <code>b11</code> — as a category median or for any individual target.
          </p>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <div class="seg-group">
            <button class="seg-btn active" data-dk="binary">30 GZ2 Binary (AUC)</button>
            <button class="seg-btn" data-dk="ordinal">4 GZ2 Ordinal (&tau;)</button>
            <button class="seg-btn" data-dk="efigi">7 EFIGI Expert OOD (&tau;)</button>
          </div>
          ${
            targetEntries.length
              ? `<select id="depTargetSel" style="font-family:var(--sans);font-size:12px;padding:6px 8px;border-radius:7px;border:1px solid var(--line-strong);background:var(--surface);color:var(--ink);max-width:225px;">
                  <option value="">Summary Medians (Above)</option>
                  ${targetEntries
                    .map(([tk, tv]) => `<option value="${tk}">${tk.replace(/_/g, ' ')} (${tv.kind})</option>`)
                    .join('')}
                </select>`
              : ''
          }
        </div>
      </div>
      <div class="stage-panel">
        <svg id="depSvg" viewBox="0 0 880 270" style="width:100%;height:auto;display:block;"></svg>
        <div id="depLeg" style="display:flex;flex-wrap:wrap;gap:16px;margin-top:12px;font-size:12px;color:var(--ink-body);"></div>
      </div>
    </div>
  `;

  const svg = container.querySelector('#depSvg');
  const leg = container.querySelector('#depLeg');
  const selEl = container.querySelector('#depTargetSel');
  const series = [
    ['c4_lejepa_d4', 'True LeJEPA', '#1e4d7b', 3.2, 'none'],
    ['c2_moco_d4', 'MoCo-v3', '#186a46', 2.4, 'none'],
    ['b1_beta0', 'No-SIGReg', '#716e68', 2.0, 'none'],
    ['c1_ijepa_d4', 'I-JEPA', '#c86d3b', 2.4, 'none'],
    ['c3_mae_d4', 'MAE', '#8b5fbf', 2.2, 'none'],
    ['untrained_max', 'Untrained Bound', '#b4441e', 2.0, '5,4'],
  ];

  function draw() {
    let curves = null;
    let isAuc = kind === 'binary';
    if (singleTargetKey && coreData.depth_targets?.[singleTargetKey]) {
      const tObj = coreData.depth_targets[singleTargetKey];
      isAuc = tObj.kind === 'binary';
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
    const yMin = Math.max(0.0, Math.min(...allVals) - 0.03);
    const yMax = Math.min(1.0, Math.max(...allVals) + 0.03);

    const W = 880,
      H = 270,
      padL = 50,
      padR = 24,
      padT = 20,
      padB = 36;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (b) => padL + (b / 11) * pW;
    const yOf = (v) => padT + (1 - (v - yMin) / Math.max(0.05, yMax - yMin)) * pH;

    let s = '';
    for (let ti = 0; ti <= 4; ti++) {
      const v = yMin + (ti / 4) * (yMax - yMin);
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-opacity="0.55" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 8}" y="${yOf(v) + 4}" font-size="11" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    }
    series.forEach(([k, lbl, col, w, dash]) => {
      const ys = curves[k];
      if (!ys) return;
      const p = ys.map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
      s += `<path d="${p}" fill="none" stroke="${col}" stroke-width="${w}" stroke-dasharray="${dash}"/>`;
      ys.forEach((v, i) => {
        s += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="3.5" fill="${col}"><title>${lbl} @ b${i}: ${v.toFixed(4)}</title></circle>`;
      });
    });
    for (let b = 0; b <= 11; b++) {
      s += `<text x="${xOf(b)}" y="${H - padB + 17}" font-size="11" text-anchor="middle" fill="var(--muted)">b${b}</text>`;
    }
    svg.innerHTML = s;
    leg.innerHTML = series
      .map(
        ([k, lbl, col]) =>
          `<span><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${col};margin-right:6px;"></span><strong>${lbl}</strong> <span class="num">${curves[k]?.[10]?.toFixed(3) ?? '—'} (b10)</span></span>`
      )
      .join('');
  }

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
    geomWheels,
    floorData,
    deep384,
    m9Data,
    p12a,
    p12b,
    plateData,
    vit3dData,
    p12eData,
  ] = await Promise.all([
    loadJson('./data/core.json'),
    loadJson('./data/phase11f_goodfire_microscope.json'),
    loadJson('./data/phase11h_geometric_wheels.json', true),
    loadJson('./data/phase11i_floor_forensics.json', true),
    loadJson('./data/phase11g_full384_deep_dive.json', true),
    loadJson('./data/phase12c_all9_manifolds.json', true),
    loadJson('./data/phase12a_computational_equiv.json', true),
    loadJson('./data/phase12b_commutation_and_dynamics.json', true),
    loadJson('./data/almagest_plate_9models.json', true),
    loadJson('./data/vit3d_layers.json', true),
    loadJson('./data/phase12e_circuits_and_attention.json', true),
  ]);

  const openGalaxy = setupGalaxyModal(microData);

  // Chapter 1
  safeMount('PatchSkyInspector', () => mountPatchSkyInspector(document.getElementById('widgetPatchSky'), coreData, microData));
  safeMount('Trajectories', () => mountTrajectoriesChart(document.getElementById('widgetTrajectories'), coreData));

  // Chapter 2
  safeMount('CapacityAndLadder', () => mountCapacityAndLadder(document.getElementById('widgetCapacityLadder'), coreData));
  safeMount('DepthEmergence', () => mountDepthEmergence(document.getElementById('widgetEmergence'), coreData));
  safeMount('DecalsReferee', () => mountDecalsReferee(document.getElementById('widgetDecals'), coreData));

  // Chapter 3
  safeMount('AlmagestPlate', () => mountAlmagestPlate(document.getElementById('widgetAlmagestPlate'), plateData));
  safeMount('All9Manifolds', () => mountAll9ManifoldsStudio(document.getElementById('widgetAll9Manifolds'), m9Data));

  // Chapter 4
  safeMount('Subspace', () => mountSubspaceExplorer(document.getElementById('widgetSubspace'), coreData));
  safeMount('TomographyAndNuisance', () => mountTomographyAndNuisance(document.getElementById('widgetTomography'), coreData));

  // Chapter 5
  safeMount('GoodfireWheels', () => mountGoodfireWheels(document.getElementById('widgetWheels'), geomWheels));
  safeMount('FloorForensics', () => mountFloorForensicsExplorer(document.getElementById('widgetFloorForensics'), floorData));
  safeMount('ViT3DLayerExplorer', () => mountViT3DLayerExplorer(document.getElementById('widgetViT3D'), vit3dData, deep384, plateData));
  safeMount('NeuronMicroscope', () => mountNeuronMicroscope(document.getElementById('widgetMicroscope'), microData, openGalaxy));
  safeMount('All384Primitives', () => mountAll384Primitives(document.getElementById('widgetAll384'), deep384));
  safeMount('LowRankToy', () => mountLowRankToy(document.getElementById('widgetLowRankToy')));
  safeMount('ArtefactDirections', () => mountArtefactDirections(document.getElementById('widgetArtefacts'), coreData));

  // Chapter 6
  safeMount('InteractiveCircuit', () => mountInteractiveCircuit(document.getElementById('widgetCircuit'), coreData, p12eData));
  safeMount('VisualCircuitsGallery', () => mountVisualCircuitsGallery(document.getElementById('widgetFoundCircuits'), p12eData, deep384));
  safeMount('Attention72', () => mountAttention72(document.getElementById('widgetAttention72'), deep384, p12eData));

  // Chapter 7
  safeMount('Phase12', () => mountPhase12(document.getElementById('widgetPhase12'), p12a, p12b));
}

init();
