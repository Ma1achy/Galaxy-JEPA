import './styles/main.css';
import { mountGoodfireWheels } from './components/GoodfireRadialWheel.js';
import { mountNeuronMicroscope } from './components/NeuronMicroscope.js';
import { mountInteractiveCircuit } from './components/InteractiveCircuit.js';
import { mountLowRankToy } from './components/LowRankToyModel.js';
import { mountSubspaceExplorer } from './components/PlatoAndManifold.js';
import { mountPhase12 } from './components/Phase12Equivalence.js';
import { mountAll384Primitives } from './components/All384PrimitivesExplorer.js';
import { mountAttention72 } from './components/Attention72Audit.js';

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

function setupTheme() {
  const btn = document.getElementById('themeToggle');
  if (!btn) return;
  let dark = false;
  btn.addEventListener('click', () => {
    dark = !dark;
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
    btn.textContent = dark ? 'Light Paper' : 'Dark Mode';
  });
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
      <div style="font-weight:700;color:${st.color};margin-bottom:6px;">${st.name}</div>
      <div><strong>r-band mag:</strong> <code>${g.mag_r}</code></div>
      <div><strong>Petrosian radius:</strong> <code>${g.petro_r}"</code></div>
      <div><strong>Axis ratio (b/a):</strong> <code>${g.expAB_r}</code></div>
      <div><strong>Star / Artefact vote:</strong> <code>${Math.round(g.star_art * 100)}%</code></div>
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
      `<div style="font-size:12px;font-weight:700;margin-bottom:6px;color:var(--ink-soft);">Raw Galaxy Zoo 2 Vote Fractions</div>` +
      bars
        .map(
          ([lbl, v]) => `
        <div class="vote-bar-row">
          <span>${lbl}</span>
          <div class="vote-bar-track"><div class="vote-bar-fill" style="width:${Math.round(v * 100)}%;"></div></div>
          <span style="text-align:right;font-family:var(--mono);">${Math.round(v * 100)}%</span>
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
    <div class="ic-head">
      <div>
        <div class="ic-title">Four Self-Supervised Families on Identical Native SDSS FITS Data (0.5 &rarr; 4.0 Epochs)</div>
        <p class="ic-sub">
          Compare global average pooling (<code>mean_b11</code>, where 83.6% of patches are empty sky) against galaxy-masked pooling (<code>gmask15_b11</code>). True LeJEPA eliminates sky-token dilution natively.
        </p>
      </div>
      <div class="ic-controls">
        <button class="pill-btn active" data-ro="mean_b11">Global Mean Pooling</button>
        <button class="pill-btn" data-ro="gmask15_b11">Galaxy-Masked (1.5 R_petro)</button>
      </div>
    </div>
    <svg id="trajSvg" viewBox="0 0 880 290" style="width:100%;height:auto;display:block;"></svg>
    <div id="trajLeg" style="display:flex;flex-wrap:wrap;gap:14px;margin-top:10px;font-size:12px;"></div>
  `;

  const svg = container.querySelector('#trajSvg');
  const leg = container.querySelector('#trajLeg');
  const arms = [
    ['c4_lejepa_d4', 'True LeJEPA (Multi-View + SIGReg)', '#1d5b8c', 3.2],
    ['c2_moco_d4', 'MoCo-v3 (Contrastive)', '#23744b', 2.4],
    ['b1_beta0', 'No-SIGReg Control', '#78736a', 2.0],
    ['c1_ijepa_d4', 'I-JEPA (Masked Prediction)', '#c86d3b', 2.4],
    ['c3_mae_d4', 'MAE (Pixel Reconstruction)', '#8b5fbf', 2.2],
  ];

  function draw() {
    const W = 880,
      H = 290,
      padL = 56,
      padR = 24,
      padT = 22,
      padB = 40;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (ep) => padL + ((ep - 0.5) / 3.5) * pW;
    const yOf = (v) => padT + (1 - (v - 0.65) / 0.25) * pH;
    let s = '';
    [0.7, 0.75, 0.8, 0.85, 0.9].forEach((v) => {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--border)" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 8}" y="${yOf(v) + 4}" font-size="11" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
    });
    // Supervised ViT ceiling line
    const sup = coreData.baselines.supervised_vit;
    s += `<line x1="${padL}" y1="${yOf(sup)}" x2="${W - padR}" y2="${yOf(sup)}" stroke="var(--warm)" stroke-width="1.6" stroke-dasharray="6,4"/>`;
    s += `<text x="${W - padR - 4}" y="${yOf(sup) - 6}" font-size="11" text-anchor="end" fill="var(--warm)" font-weight="700">Supervised ViT-S/16 ceiling (${sup})</text>`;

    arms.forEach(([key, label, col, width]) => {
      const tr = coreData.trajectories[key];
      if (!tr) return;
      const ys = tr[readout];
      const path = tr.epochs.map((ep, i) => `${i === 0 ? 'M' : 'L'}${xOf(ep).toFixed(1)},${yOf(ys[i]).toFixed(1)}`).join(' ');
      s += `<path d="${path}" fill="none" stroke="${col}" stroke-width="${width}"/>`;
      tr.epochs.forEach((ep, i) => {
        s += `<circle cx="${xOf(ep)}" cy="${yOf(ys[i])}" r="4.2" fill="${col}"><title>${label} @ ep ${ep}: AUC ${ys[i]}</title></circle>`;
      });
    });
    [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0].forEach((ep) => {
      s += `<text x="${xOf(ep)}" y="${H - padB + 18}" font-size="11" text-anchor="middle" fill="var(--muted)">${ep.toFixed(1)}</text>`;
    });
    s += `<text x="${padL + pW / 2}" y="${H - 6}" font-size="11.5" text-anchor="middle" fill="var(--ink-soft)">Pretraining Epochs (809,620 Native SDSS DR7 FITS Galaxies)</text>`;
    svg.innerHTML = s;
    leg.innerHTML = arms
      .map(
        ([k, lbl, col]) =>
          `<span><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${col};margin-right:5px;"></span>${lbl}: <code>${coreData.trajectories[k]?.[readout]?.slice(-1)[0]}</code></span>`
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

async function init() {
  setupTheme();
  const [coreData, microData, deep384, p12a, p12b] = await Promise.all([
    loadJson('./data/core.json'),
    loadJson('./data/phase11f_goodfire_microscope.json'),
    loadJson('./data/phase11g_full384_deep_dive.json', true),
    loadJson('./data/phase12a_computational_equiv.json', true),
    loadJson('./data/phase12b_commutation_and_dynamics.json', true),
  ]);

  const openGalaxy = setupGalaxyModal(microData);
  mountTrajectoriesChart(document.getElementById('widgetTrajectories'), coreData);
  mountSubspaceExplorer(document.getElementById('widgetSubspace'), coreData);
  mountGoodfireWheels(document.getElementById('widgetWheels'), microData, openGalaxy);
  mountNeuronMicroscope(document.getElementById('widgetMicroscope'), microData, openGalaxy);
  mountAll384Primitives(document.getElementById('widgetAll384'), deep384);
  mountLowRankToy(document.getElementById('widgetLowRankToy'));
  mountInteractiveCircuit(document.getElementById('widgetCircuit'), coreData);
  mountAttention72(document.getElementById('widgetAttention72'), deep384);
  mountPhase12(document.getElementById('widgetPhase12'), p12a, p12b);
}

init();
