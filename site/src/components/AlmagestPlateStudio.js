/**
 * AlmagestPlateStudio.js — Faithful Real-Data Reconstruction of 'Almagest · The Plate'
 * (`almagest-the-plate-v6.html` + `artifacts/plate_data_format.md`), extended across ALL 9 MODELS
 * and ALL 37 GALAXY ZOO 2 ANSWERS on 1,024 real held-out SDSS DR7 galaxies.
 */

const CMAPS = {
  PuBu: { stops: ['#fff7fb', '#ece7f2', '#d0d1e6', '#a6bddb', '#74a9cf', '#3690c0', '#0570b0', '#045a8d', '#023858'], lo: 0.22, ends: ['0%', '100%'] },
  Purples: { stops: ['#fcfbfd', '#efedf5', '#dadaeb', '#bcbddc', '#9e9ac8', '#807dba', '#6a51a3', '#54278f', '#3f007d'], lo: 0.22, ends: ['all agree', '50/50 split'] },
  RdPu: { stops: ['#fff7f3', '#fde0dd', '#fcc5c0', '#fa9fb5', '#f768a1', '#dd3497', '#ae017e', '#7a0177', '#49006a'], lo: 0.22, ends: ['agrees', 'disagrees'] },
  cividis: { stops: ['#00224e', '#123570', '#3b496c', '#575d6d', '#707173', '#8a8779', '#a69d75', '#c4b56c', '#fee838'], lo: 0.0, hi: 0.86, ends: ['crowded', 'lonely'] },
  cool: { stops: ['#00d8d8', '#20c0e0', '#40a8e6', '#6090ea', '#8078ec', '#a060ea', '#c048e2', '#d830d4', '#e820c0'], lo: 0.0, ends: ['faint', 'clear'] },
};

const CMAP_FOR = {
  votes: 'PuBu',
  model: 'PuBu',
  doubt: 'Purples',
  split: 'RdPu',
  lonely: 'cividis',
  vis: 'cool',
};

const COLOUR_MODES = [
  ['votes', 'Volunteers', 'share of volunteers answering'],
  ['model', 'Model', 'the encoder’s calibrated read-out for'],
  ['doubt', 'Where they split', 'binary entropy of volunteer votes on'],
  ['split', 'Model vs volunteers', 'disagreement between model and volunteers on'],
  ['lonely', 'Loneliness', 'mean 8-NN distance in full native space'],
  ['vis', 'Visibility', 'observational clarity (SNR, flux & size)'],
];

function hexRgb(h) {
  return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function rampColor(t, mode) {
  if (!(t >= 0)) return '#c2b9a5';
  const cm = CMAPS[CMAP_FOR[mode] || 'PuBu'];
  const st = cm.stops.map(hexRgb);
  const u = cm.lo + ((cm.hi || 1) - cm.lo) * clamp(t, 0, 1);
  const x = u * (st.length - 1);
  const i = Math.min(st.length - 2, Math.floor(x));
  const f = x - i;
  const a = st[i],
    b = st[i + 1];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * f)},${Math.round(a[1] + (b[1] - a[1]) * f)},${Math.round(a[2] + (b[2] - a[2]) * f)})`;
}

function binEntropy(p) {
  if (!(p > 0.001 && p < 0.999)) return 0;
  return -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p));
}

function sigmoid(d) {
  return 1 / (1 + Math.exp(-clamp(d, -18, 18)));
}

function rankIn(sorted, v) {
  let lo = 0,
    hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  return lo / Math.max(1, sorted.length);
}

export function decodeAlmagestBinary(meta, buf) {
  const u8 = new Uint8Array(buf);
  const S = {};
  for (const sec of meta.sections) {
    const o = sec.offset;
    const len = sec.bytes;
    if (sec.dtype === 'uint8') S[sec.name] = u8.subarray(o, o + len);
    else if (sec.dtype === 'int8') S[sec.name] = new Int8Array(buf, o, len);
    else if (sec.dtype === 'uint16') S[sec.name] = new Uint16Array(buf, o, len / 2);
    else if (sec.dtype === 'uint32') S[sec.name] = new Uint32Array(buf, o, len / 4);
    else if (sec.dtype === 'float32') S[sec.name] = new Float32Array(buf, o, len / 4);
  }
  return S;
}

export function mountAlmagestPlate(container, meta, binBuf) {
  if (!container || !meta || !binBuf) return;

  if (!document.getElementById('almagestFonts')) {
    const lk = document.createElement('link');
    lk.id = 'almagestFonts';
    lk.rel = 'stylesheet';
    lk.href = 'https://fonts.googleapis.com/css2?family=Caveat:wght@500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap';
    document.head.appendChild(lk);
  }

  const B = decodeAlmagestBinary(meta, binBuf);
  const N = meta.n_galaxies;
  const ANS = meta.answers;
  const QUES = meta.questions;
  const MODELS = meta.models;
  const GALS = meta.galaxies;
  const sp = meta.sprite;

  const AID = {};
  ANS.forEach((a, idx) => {
    AID[a.id] = idx;
  });

  const Q_ANS = Array.from({ length: 11 }, () => []);
  ANS.forEach((a, idx) => Q_ANS[a.q].push(idx));

  const SHAPES = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    const vSmooth = B.votes[0 * N + i],
      vFeat = B.votes[1 * N + i],
      vStar = B.votes[2 * N + i];
    if (vStar >= vSmooth && vStar >= vFeat && vStar > 90) SHAPES[i] = 5;
    else if (vSmooth >= vFeat) SHAPES[i] = 0;
    else if (B.votes[3 * N + i] >= B.votes[4 * N + i]) SHAPES[i] = 4;
    else if (B.votes[7 * N + i] >= B.votes[8 * N + i]) {
      SHAPES[i] = B.votes[5 * N + i] >= B.votes[6 * N + i] ? 3 : 2;
    } else SHAPES[i] = 1;
  }

  const St = {
    mi: 0,
    view: 'axes',
    xAns: AID.t03_yes ?? 5,
    yAns: AID.t04_no ?? 8,
    rulerOnY: false,
    colour: 'votes',
    contours: true,
    sliceWin: false,
    filmMarks: false,
    hand: 'pan',
    customSlice: null,
    sel: null,
    deepSurvey: false,
    sideTab: 'galaxy',
    treeTarget: 'x',
    handleS: null,
    xf: null,
    fitS: 1,
    tourIdx: 0,
  };

  function cleanMName(nm) {
    return String(nm || '').replace(/^True\s+/i, '');
  }

  let bestScore = -1;
  for (let i = 0; i < N; i++) {
    const s = B.votes[5 * N + i] + 0.45 * B.votes[7 * N + i] - B.votes[3 * N + i];
    if (s > bestScore) {
      bestScore = s;
      St.sel = i;
    }
  }

  const TOURS = [
    {
      label: 'Bar vs. No Spiral (Tilted Haufe Walk)',
      apply: () => {
        St.mi = 0;
        St.view = 'axes';
        St.xAns = AID.t03_yes;
        St.yAns = AID.t04_no;
        St.colour = 'votes';
        St.customSlice = null;
      },
      note: 'X is LeJEPA’s calibrated bar score and Y is “no spiral arms”. Because barred galaxies in nature are usually face-on spirals, walking along the real galaxy cloud (Σw, dashed red line) tilts downward.',
    },
    {
      label: 'Where Volunteers Split (50/50 Boundary)',
      apply: () => {
        St.mi = 0;
        St.view = 'axes';
        St.xAns = AID.t01_feat;
        St.yAns = AID.t02_yes;
        St.colour = 'doubt';
        St.customSlice = null;
      },
      note: 'Colouring by “Where they split” highlights ambiguous transition galaxies directly above the orange histogram peak on the bottom ruler (“volunteers split here”).',
    },
    {
      label: 'Compare MAE vs. LeJEPA on Bars',
      apply: () => {
        St.mi = 4;
        St.view = 'axes';
        St.xAns = AID.t03_yes;
        St.yAns = AID.t04_yes;
        St.colour = 'votes';
        St.customSlice = null;
      },
      note: 'In pixel-reconstructing MAE, barred diamonds (◆) and unbarred triangles (▲) tangle together. Switch to LeJEPA or Zoobot above and watch all 1,024 galaxies glide into order.',
    },
    {
      label: '2-D Cosine Neighbourhood Map + Loneliness',
      apply: () => {
        St.mi = 0;
        St.view = 'map';
        St.xAns = AID.t08_merger;
        St.colour = 'lonely';
        St.customSlice = null;
      },
      note: 'Flattening the native space via 2-D cosine UMAP and colouring by 8-NN loneliness packs common ellipticals and spirals in the core while pushing tidal mergers and bright-star artefacts to the lonely rim.',
    },
  ];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Almagest &middot; The Plate</h3>
          <p class="fig-sub">
            ${N.toLocaleString()} held-out SDSS galaxies across all <strong>${MODELS.length} architectures</strong> and all 37 Galaxy Zoo answers. Click the X or Y axis titles directly on the chart (or open <strong>Question tree</strong> on the right) to change axes.
          </p>
        </div>
        <div id="apModelBar" style="display:flex;gap:5px;flex-wrap:wrap;"></div>
      </div>

      <div class="alm-root" style="background:#efe9dc;color:#1d1b19;border:1px solid rgba(29,27,25,0.24);border-radius:10px;padding:16px 18px;font-family:var(--sans);position:relative;">
        <div class="ap-grid" style="display:grid;grid-template-columns:minmax(0,1fr) 310px;gap:18px;align-items:start;">

          <div style="min-width:0;">
            <div id="apPlateBox" style="position:relative;background:#e2d9c6;box-shadow:inset 0 0 0 1px rgba(29,27,25,0.22);height:530px;user-select:none;overflow:hidden;">
              <canvas id="apCanvas" tabindex="0" style="position:absolute;inset:0;width:100%;height:100%;display:block;outline:none;"></canvas>
              <div id="apPlotTitle" style="position:absolute;top:7px;left:54px;right:24px;text-align:center;pointer-events:none;z-index:2;"></div>
              <div id="apTools" style="position:absolute;left:8px;top:46px;z-index:3;display:flex;flex-direction:column;gap:4px;"></div>
              <div id="apPicker" style="display:none;position:absolute;left:54px;top:42px;right:20px;bottom:118px;z-index:12;background:#efe9dc;box-shadow:0 12px 32px rgba(0,0,0,0.28),inset 0 0 0 1.5px #1d1b19;padding:12px 14px;overflow-y:auto;"></div>
            </div>

            <!-- Horizontal Legend Dock Below Plot (gives full 100% width back to the scatter canvas!) -->
            <div id="apLegend" style="background:#e9e1cf;box-shadow:inset 1px 0 0 rgba(29,27,25,0.22),inset -1px 0 0 rgba(29,27,25,0.22),inset 0 -1px 0 rgba(29,27,25,0.14);padding:7px 12px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px 16px;"></div>

            <div style="background:#e2d9c6;box-shadow:inset 1px 0 0 rgba(29,27,25,0.22),inset -1px -1px 0 rgba(29,27,25,0.22);padding:8px 12px 10px;">
              <div id="apFilm" style="display:grid;grid-template-columns:repeat(7, minmax(0,1fr));gap:9px;align-items:start;"></div>
              <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;font-size:11.5px;color:#3d3a34;flex-wrap:wrap;gap:8px;">
                <span style="font-family:'Caveat',cursive;font-size:15.5px;">Click any Polaroid to pin it &middot; drag the pen marker on the ruler above</span>
                <div style="display:flex;gap:14px;align-items:center;">
                  <button id="apHomeBtn" style="background:none;border:0;border-bottom:1px solid rgba(29,27,25,0.4);font:600 11.5px inherit;color:#1d1b19;cursor:pointer;padding:2px 0;">&#8962; Home (refit)</button>
                  <button id="apSweepBtn" style="background:none;border:0;border-bottom:1px solid #1d1b19;font:700 11.5px inherit;color:#9e1b12;cursor:pointer;padding:2px 0;">Sweep the ruler &#9656;</button>
                </div>
              </div>
            </div>
          </div>

          <aside style="min-width:0;max-height:745px;overflow-y:auto;padding-right:2px;">
            <div style="display:flex;gap:18px;border-bottom:1px solid rgba(29,27,25,0.16);margin-bottom:10px;">
              <button id="apTabGal" style="background:none;border:0;border-bottom:2px solid #1d1b19;padding:6px 0;font:700 10.5px var(--sans);letter-spacing:0.12em;text-transform:uppercase;color:#1d1b19;cursor:pointer;">Galaxy</button>
              <button id="apTabTree" style="background:none;border:0;border-bottom:2px solid transparent;padding:6px 0;font:600 10.5px var(--sans);letter-spacing:0.12em;text-transform:uppercase;color:#4a463f;cursor:pointer;">Question tree (37)</button>
            </div>
            <div id="apCardPane"></div>
            <div id="apTreePane" style="display:none;"></div>
          </aside>

        </div>
      </div>

      <div class="fig-takeaway" id="apTakeaway"></div>
      <div class="fig-footer-bar">
        <span id="apTourNote" style="max-width:680px;line-height:1.45;"></span>
        <div class="stepper-wrap">
          <span>Plate views</span>
          <button class="step-circle-btn" id="apTourPrev" aria-label="Previous plate view">&lsaquo;</button>
          <span id="apTourCounter" style="font-family:var(--mono);font-size:11.5px;color:var(--ink);">1 / ${TOURS.length}</span>
          <button class="step-circle-btn" id="apTourNext" aria-label="Next plate view">&rsaquo;</button>
        </div>
      </div>
    </div>
  `;

  const plateBox = container.querySelector('#apPlateBox');
  const cv = container.querySelector('#apCanvas');
  const ctx = cv.getContext('2d');
  const titleEl = container.querySelector('#apPlotTitle');
  const toolsEl = container.querySelector('#apTools');
  const legendEl = container.querySelector('#apLegend');
  const pickerEl = container.querySelector('#apPicker');
  const filmEl = container.querySelector('#apFilm');
  const cardPane = container.querySelector('#apCardPane');
  const treePane = container.querySelector('#apTreePane');
  const tourNoteEl = container.querySelector('#apTourNote');
  const modelBarEl = container.querySelector('#apModelBar');
  const tabGalBtn = container.querySelector('#apTabGal');
  const tabTreeBtn = container.querySelector('#apTabTree');
  const homeBtn = container.querySelector('#apHomeBtn');
  const sweepBtn = container.querySelector('#apSweepBtn');

  tourNoteEl.textContent = TOURS[0].note;

  function voteFrac(ai, gi) {
    return B.votes[ai * N + gi] / 255.0;
  }
  function qCount(qi, gi) {
    return B.counts[qi * N + gi];
  }
  function reached(ai, gi) {
    return qCount(ANS[ai].q, gi) >= 5;
  }
  function decision(mi, ai, gi) {
    const m = MODELS[mi];
    const lo = m.lo[ai],
      hi = m.hi[ai];
    const u = B.readout[(mi * 37 + ai) * N + gi];
    return lo + (u / 255.0) * (hi - lo);
  }
  function modelProb(mi, ai, gi) {
    return sigmoid(decision(mi, ai, gi));
  }
  function coord24(mi, k, gi) {
    return B.coords24[(mi * 24 + k) * N + gi] * MODELS[mi].c24_scale[k];
  }
  function knnOf(mi, gi) {
    const out = [];
    for (let k = 0; k < 6; k++) out.push(B.knn6[(mi * 6 + k) * N + gi]);
    return out;
  }

  const dirCache = new Map();
  function getDir(mi, ai) {
    const key = `${mi}|${ai}`;
    if (dirCache.has(key)) return dirCache.get(key);
    const sc = new Float32Array(N);
    let mu = 0;
    for (let i = 0; i < N; i++) {
      const d = decision(mi, ai, i);
      sc[i] = d;
      mu += d / N;
    }
    let vr = 0;
    for (let i = 0; i < N; i++) vr += ((sc[i] - mu) * (sc[i] - mu)) / N;
    const sd = Math.sqrt(vr) || 1;
    const sorted = Float32Array.from(sc).sort();
    const m = MODELS[mi];
    const obj = {
      ai,
      ans: ANS[ai],
      sc,
      sorted,
      sd,
      r: m.r[ai],
      auc: m.auc[ai],
      rung: m.rung[ai],
      walk: m.rung[ai] !== 'lost',
      fw24: m.fw24[ai],
      pu24: m.pu24[ai],
    };
    dirCache.set(key, obj);
    return obj;
  }

  function activeRulerDir() {
    if (St.customSlice) return St.customSlice.dir;
    return getDir(St.mi, St.rulerOnY && St.view === 'axes' ? St.yAns : St.xAns);
  }

  function getPositions() {
    const xs = new Float32Array(N);
    const ys = new Float32Array(N);
    if (St.view === 'map') {
      const base0 = (St.mi * 2 + 0) * N;
      const base1 = (St.mi * 2 + 1) * N;
      for (let i = 0; i < N; i++) {
        xs[i] = B.umap[base0 + i];
        ys[i] = B.umap[base1 + i];
      }
    } else {
      const dx = getDir(St.mi, St.xAns).sc;
      const dy = getDir(St.mi, St.yAns).sc;
      for (let i = 0; i < N; i++) {
        xs[i] = dx[i];
        ys[i] = dy[i];
      }
    }
    return [xs, ys];
  }

  function colorVal(gi) {
    const ai = St.rulerOnY && St.view === 'axes' ? St.yAns : St.xAns;
    if (St.colour === 'vis') return GALS[gi][6];
    if (St.colour === 'lonely') return B.lonely[St.mi * N + gi] / 255.0;
    if (St.colour === 'model') return modelProb(St.mi, ai, gi);
    if (!reached(ai, gi)) return NaN;
    const vf = voteFrac(ai, gi);
    if (St.colour === 'votes') return vf;
    if (St.colour === 'doubt') return binEntropy(vf);
    if (St.colour === 'split') return Math.min(1, 2 * Math.abs(modelProb(St.mi, ai, gi) - vf));
    return vf;
  }

  let contCache = { key: '', segs: [] };
  function getContours(xs, ys, key) {
    if (contCache.key === key) return contCache.segs;
    const G2 = 72;
    let x0 = Infinity,
      x1 = -Infinity,
      y0 = Infinity,
      y1 = -Infinity;
    for (let i = 0; i < N; i++) {
      if (xs[i] < x0) x0 = xs[i];
      if (xs[i] > x1) x1 = xs[i];
      if (ys[i] < y0) y0 = ys[i];
      if (ys[i] > y1) y1 = ys[i];
    }
    const px = (x1 - x0) * 0.08 || 0.1,
      py = (y1 - y0) * 0.08 || 0.1;
    x0 -= px;
    x1 += px;
    y0 -= py;
    y1 += py;
    const gx = (x1 - x0) / (G2 - 1),
      gy = (y1 - y0) / (G2 - 1);
    const g = new Float32Array(G2 * G2);
    for (let i = 0; i < N; i++) {
      const ci = Math.round((xs[i] - x0) / gx);
      const cj = Math.round((ys[i] - y0) / gy);
      if (ci >= 0 && ci < G2 && cj >= 0 && cj < G2) g[cj * G2 + ci] += 1;
    }
    const ker = [0.06, 0.24, 0.4, 0.24, 0.06];
    const tmp = new Float32Array(G2 * G2);
    for (let pass = 0; pass < 2; pass++) {
      for (let r = 0; r < G2; r++) {
        for (let c = 0; c < G2; c++) {
          let s = 0;
          for (let a = -2; a <= 2; a++) s += g[r * G2 + clamp(c + a, 0, G2 - 1)] * ker[a + 2];
          tmp[r * G2 + c] = s;
        }
      }
      for (let r = 0; r < G2; r++) {
        for (let c = 0; c < G2; c++) {
          let s = 0;
          for (let b = -2; b <= 2; b++) s += tmp[clamp(r + b, 0, G2 - 1) * G2 + c] * ker[b + 2];
          g[r * G2 + c] = s;
        }
      }
    }
    let mx = 0;
    for (let i = 0; i < g.length; i++) if (g[i] > mx) mx = g[i];
    const segs = [];
    const TAB = {
      1: [[3, 0]], 2: [[0, 1]], 3: [[3, 1]], 4: [[1, 2]], 5: [[3, 0], [1, 2]],
      6: [[0, 2]], 7: [[3, 2]], 8: [[2, 3]], 9: [[0, 2]], 10: [[0, 1], [2, 3]],
      11: [[1, 2]], 12: [[1, 3]], 13: [[0, 1]], 14: [[0, 3]],
    };
    [0.08, 0.22, 0.48].forEach((f) => {
      const lv = mx * f;
      for (let r = 0; r < G2 - 1; r++) {
        for (let c = 0; c < G2 - 1; c++) {
          const v0 = g[r * G2 + c],
            v1 = g[r * G2 + c + 1],
            v2 = g[(r + 1) * G2 + c + 1],
            v3 = g[(r + 1) * G2 + c];
          const code = (v0 > lv ? 1 : 0) | (v1 > lv ? 2 : 0) | (v2 > lv ? 4 : 0) | (v3 > lv ? 8 : 0);
          if (!TAB[code]) continue;
          const ip = (ax, ay, bx, by, va, vb) => {
            const tt = (lv - va) / (vb - va || 1e-9);
            return [ax + (bx - ax) * tt, ay + (by - ay) * tt];
          };
          const P0 = [x0 + c * gx, y0 + r * gy],
            P1 = [x0 + (c + 1) * gx, y0 + r * gy],
            P2 = [x0 + (c + 1) * gx, y0 + (r + 1) * gy],
            P3 = [x0 + c * gx, y0 + (r + 1) * gy];
          const e = [
            ip(P0[0], P0[1], P1[0], P1[1], v0, v1),
            ip(P1[0], P1[1], P2[0], P2[1], v1, v2),
            ip(P2[0], P2[1], P3[0], P3[1], v2, v3),
            ip(P3[0], P3[1], P0[0], P0[1], v3, v0),
          ];
          TAB[code].forEach(([ia, ib]) => segs.push([e[ia][0], e[ia][1], e[ib][0], e[ib][1]]));
        }
      }
    });
    contCache = { key, segs };
    return segs;
  }

  let W = 740,
    H = 530;
  const PM = { l: 74, r: 28, t: 44, b: 58 };
  const RH = 104;
  let POS = getPositions();
  let anim = { key: '', lastSCR: null, fromSCR: null, t0: 0 };
  let axisBoxes = { x: null, y: null, hover: null };
  let filmSlotGals = [];
  let filmHoverSlot = null;
  let sweepId = 0;

  function fitTransform() {
    const [xs, ys] = POS;
    let x0 = Infinity,
      x1 = -Infinity,
      y0 = Infinity,
      y1 = -Infinity;
    for (let i = 0; i < N; i++) {
      if (xs[i] < x0) x0 = xs[i];
      if (xs[i] > x1) x1 = xs[i];
      if (ys[i] < y0) y0 = ys[i];
      if (ys[i] > y1) y1 = ys[i];
    }
    const ch = H - RH;
    const iw = Math.max(120, W - PM.l - PM.r - 28);
    const ih = Math.max(120, ch - PM.t - PM.b - 24);
    const sx = iw / (x1 - x0 || 1);
    const sy = ih / (y1 - y0 || 1);
    if (St.view === 'map') {
      const s = Math.min(sx, sy);
      St.fitS = s;
      St.xf = { sx: s, sy: s, tx: PM.l + 14 + iw / 2 - (s * (x0 + x1)) / 2, ty: PM.t + 12 + ih / 2 + (s * (y0 + y1)) / 2 };
    } else {
      St.fitS = Math.sqrt(sx * sy);
      St.xf = { sx, sy, tx: PM.l + 14 + iw / 2 - (sx * (x0 + x1)) / 2, ty: PM.t + 12 + ih / 2 + (sy * (y0 + y1)) / 2 };
    }
  }

  function toScreen(x, y) {
    return [St.xf.tx + St.xf.sx * x, St.xf.ty - St.xf.sy * y];
  }
  function toData(px, py) {
    return [(px - St.xf.tx) / St.xf.sx, (St.xf.ty - py) / St.xf.sy];
  }

  function rulerGeom() {
    const d = activeRulerDir();
    const lo = d.sorted[Math.floor(0.01 * N)];
    const hi = d.sorted[Math.floor(0.99 * N)];
    const ext = 0.25 * (hi - lo || 1);
    const a = lo - ext,
      b = hi + ext;
    const x0 = 72,
      x1 = W - 72;
    const y = H - 28;
    return {
      d,
      lo,
      hi,
      a,
      b,
      x0,
      x1,
      y,
      sx: (s) => x0 + ((s - a) / (b - a || 1)) * (x1 - x0),
      is: (px) => a + ((px - x0) / (x1 - x0 || 1)) * (b - a),
    };
  }

  function drawShape(x, y, r, sh, fill, stroke) {
    ctx.beginPath();
    if (sh === 0) ctx.arc(x, y, r, 0, Math.PI * 2);
    else if (sh === 1) ctx.rect(x - r * 0.88, y - r * 0.88, r * 1.76, r * 1.76);
    else if (sh === 2) {
      ctx.moveTo(x, y - r * 1.25);
      ctx.lineTo(x + r * 1.15, y + r * 0.85);
      ctx.lineTo(x - r * 1.15, y + r * 0.85);
      ctx.closePath();
    } else if (sh === 3) {
      ctx.moveTo(x, y - r * 1.32);
      ctx.lineTo(x + r * 1.1, y);
      ctx.lineTo(x, y + r * 1.32);
      ctx.lineTo(x - r * 1.1, y);
      ctx.closePath();
    } else if (sh === 4) ctx.rect(x - r * 1.4, y - r * 0.46, r * 2.8, r * 0.92);
    else {
      ctx.moveTo(x - r, y - r);
      ctx.lineTo(x + r, y + r);
      ctx.moveTo(x + r, y - r);
      ctx.lineTo(x - r, y + r);
    }
    if (sh === 5) {
      ctx.strokeStyle = fill;
      ctx.lineWidth = Math.max(1.2, r * 0.55);
      ctx.stroke();
    } else {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 0.85;
      ctx.stroke();
    }
  }

  function nearestOnHaufeLine(d, targetS, exclude) {
    if (St.sel == null || d.isSlice) return loupeGalaxy(d, targetS, exclude);
    const s0 = d.sc[St.sel];
    let gain = 0;
    for (let k = 0; k < 24; k++) gain += d.fw24[k] * d.pu24[k];
    const stepScale = Math.abs(gain) > 0.08 ? (targetS - s0) / gain : (targetS - s0) * 0.5;
    const targetZ = new Float32Array(24);
    for (let k = 0; k < 24; k++) targetZ[k] = coord24(St.mi, k, St.sel) + stepScale * d.pu24[k];

    let best = -1,
      bestDist = Infinity;
    for (let i = 0; i < N; i++) {
      if (exclude.includes(i)) continue;
      let dist2 = 0;
      for (let k = 0; k < 24; k++) {
        const diff = coord24(St.mi, k, i) - targetZ[k];
        dist2 += diff * diff;
      }
      const sDiff = (d.sc[i] - targetS) / (d.sd || 1);
      const score = dist2 + 1.8 * sDiff * sDiff;
      if (score < bestDist) {
        bestDist = score;
        best = i;
      }
    }
    return best >= 0 ? best : 0;
  }

  function loupeGalaxy(d, targetS, exclude) {
    let best = -1,
      bd = Infinity;
    for (let i = 0; i < N; i++) {
      if (exclude && exclude.includes(i)) continue;
      const dist = Math.abs(d.sc[i] - targetS) - 0.025 * GALS[i][6] * d.sd + (d.offDist ? 1.4 * d.offDist[i] : 0);
      if (dist < bd) {
        bd = dist;
        best = i;
      }
    }
    return best >= 0 ? best : 0;
  }

  function spriteStyle(gi, px, extraBorder = '') {
    const bgW = sp.cols * px,
      bgH = sp.rows * px;
    const bgX = -(gi % sp.cols) * px;
    const bgY = -Math.floor(gi / sp.cols) * px;
    return `width:${px}px;height:${px}px;background-image:url('${sp.url}');background-size:${bgW}px ${bgH}px;background-position:${bgX}px ${bgY}px;background-repeat:no-repeat;${extraBorder}`;
  }

  let rafPending = false;
  function reqDraw() {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => {
      rafPending = false;
      drawCanvas();
    });
  }

  let sliceDraw = null;

  function drawCanvas() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = plateBox.getBoundingClientRect();
    if (rect.width > 40 && (Math.abs(rect.width - W) > 1 || Math.abs(rect.height - H) > 1 || cv.width !== Math.round(rect.width * dpr))) {
      W = rect.width;
      H = rect.height;
      PM.r = W < 640 ? 22 : 216;
      cv.width = Math.round(W * dpr);
      cv.height = Math.round(H * dpr);
      St.xf = null;
    }

    POS = getPositions();
    if (!St.xf) fitTransform();

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const [xs, ys] = POS;
    const d = activeRulerDir();
    const R = rulerGeom();
    if (St.handleS === null || !Number.isFinite(St.handleS)) {
      St.handleS = St.sel != null && !d.isSlice ? d.sc[St.sel] : d.sorted[N >> 1];
    }
    const hs = St.handleS;
    const pRank = rankIn(d.sorted, hs);
    const winLo = d.sorted[Math.max(0, Math.floor((pRank - 0.035) * N))];
    const winHi = d.sorted[Math.min(N - 1, Math.floor((pRank + 0.035) * N))];
    const useWin = St.sliceWin && d.walk;

    const tkey = `${St.mi}|${St.view}|${St.xAns}|${St.yAns}`;
    const now = performance.now();
    if (anim.key !== tkey) {
      if (anim.lastSCR && anim.key) {
        anim.fromSCR = Float32Array.from(anim.lastSCR);
        anim.t0 = now;
      }
      anim.key = tkey;
    }
    let ease = 1;
    if (anim.fromSCR) {
      const tt = Math.min(1, (now - anim.t0) / 520);
      ease = tt < 1 ? tt * tt * (3 - 2 * tt) : 1;
      if (tt >= 1) anim.fromSCR = null;
    }

    const SCR = new Float32Array(N * 2);
    for (let i = 0; i < N; i++) {
      let [px, py] = toScreen(xs[i], ys[i]);
      if (anim.fromSCR) {
        px = anim.fromSCR[i * 2] + (px - anim.fromSCR[i * 2]) * ease;
        py = anim.fromSCR[i * 2 + 1] + (py - anim.fromSCR[i * 2 + 1]) * ease;
      }
      SCR[i * 2] = px;
      SCR[i * 2 + 1] = py;
    }
    anim.lastSCR = SCR;
    if (anim.fromSCR) reqDraw();

    const plotBottom = H - RH - PM.b;
    const plotRight = W - PM.r;

    ctx.save();
    ctx.beginPath();
    ctx.rect(PM.l, PM.t, plotRight - PM.l, plotBottom - PM.t);
    ctx.clip();

    if (St.contours && !anim.fromSCR) {
      const segs = getContours(xs, ys, tkey);
      ctx.strokeStyle = 'rgba(29,27,25,0.19)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const sg of segs) {
        const a = toScreen(sg[0], sg[1]),
          b = toScreen(sg[2], sg[3]);
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
      }
      ctx.stroke();
    }

    const nbs = St.sel != null ? knnOf(St.mi, St.sel) : [];
    const nbSet = new Set(nbs);

    ctx.globalAlpha = useWin ? 0.30 : 0.88;
    for (let i = 0; i < N; i++) {
      if (i === St.sel || nbSet.has(i)) continue;
      const inW = useWin && d.sc[i] >= winLo && d.sc[i] <= winHi;
      if (inW) continue;
      drawShape(SCR[i * 2], SCR[i * 2 + 1], 2.5, SHAPES[i], rampColor(colorVal(i), St.colour), null);
    }

    if (useWin) {
      ctx.globalAlpha = 1.0;
      for (let i = 0; i < N; i++) {
        if (i === St.sel || nbSet.has(i)) continue;
        if (d.sc[i] < winLo || d.sc[i] > winHi) continue;
        drawShape(SCR[i * 2], SCR[i * 2 + 1], 3.3, SHAPES[i], rampColor(colorVal(i), St.colour), 'rgba(29,27,25,0.82)');
      }
    }

    if (sliceDraw) {
      ctx.strokeStyle = '#1f6e36';
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(sliceDraw.start[0], sliceDraw.start[1]);
      ctx.lineTo(sliceDraw.end[0], sliceDraw.end[1]);
      ctx.stroke();
      ctx.setLineDash([]);
    } else if (St.customSlice) {
      const a = toScreen(St.customSlice.p0[0], St.customSlice.p0[1]);
      const b = toScreen(St.customSlice.p1[0], St.customSlice.p1[1]);
      ctx.strokeStyle = '#1f6e36';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
    }

    if (St.sel != null && St.view === 'axes' && !St.customSlice && d.walk) {
      const dxDir = getDir(St.mi, St.xAns);
      const dyDir = getDir(St.mi, St.yAns);
      const walkD = St.rulerOnY ? dyDir : dxDir;
      let dLogitX = 0,
        dLogitY = 0;
      for (let k = 0; k < 24; k++) {
        dLogitX += dxDir.fw24[k] * walkD.pu24[k];
        dLogitY += dyDir.fw24[k] * walkD.pu24[k];
      }
      const p0 = [SCR[St.sel * 2], SCR[St.sel * 2 + 1]];
      const p1 = toScreen(xs[St.sel] + dLogitX, ys[St.sel] + dLogitY);
      let vx = p1[0] - p0[0],
        vy = p1[1] - p0[1];
      const L = Math.hypot(vx, vy);
      if (L > 1e-4) {
        vx /= L;
        vy /= L;
        ctx.save();
        ctx.strokeStyle = 'rgba(158, 27, 18, 0.62)';
        ctx.lineWidth = 1.4;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(p0[0] - vx * 900, p0[1] - vy * 900);
        ctx.lineTo(p0[0] + vx * 900, p0[1] + vy * 900);
        ctx.stroke();
        ctx.setLineDash([]);
        const ax = p0[0] + vx * 58,
          ay = p0[1] + vy * 58,
          ang = Math.atan2(vy, vx);
        ctx.fillStyle = 'rgba(158, 27, 18, 0.85)';
        ctx.beginPath();
        ctx.moveTo(ax + Math.cos(ang) * 9, ay + Math.sin(ang) * 9);
        ctx.lineTo(ax + Math.cos(ang + 2.5) * 7, ay + Math.sin(ang + 2.5) * 7);
        ctx.lineTo(ax + Math.cos(ang - 2.5) * 7, ay + Math.sin(ang - 2.5) * 7);
        ctx.closePath();
        ctx.fill();
        ctx.font = '11px "IBM Plex Mono", monospace';
        const wTxt = `more “${walkD.ans.short}”`;
        const tw = ctx.measureText(wTxt).width;
        const rawLx = ax + vx * 12 + (vx >= 0 ? 4 : -tw - 4);
        const clampedLx = clamp(rawLx, PM.l + 8, plotRight - tw - 8);
        const clampedLy = clamp(ay + vy * 12 - 5, PM.t + 14, plotBottom - 8);
        ctx.textAlign = 'left';
        ctx.fillText(wTxt, clampedLx, clampedLy);
        ctx.restore();
      }
    }

    ctx.globalAlpha = 1.0;
    nbs.forEach((ni, k) => {
      const px = SCR[ni * 2],
        py = SCR[ni * 2 + 1];
      drawShape(px, py, 4.0, SHAPES[ni], '#23803f', '#efe9dc');
      ctx.font = '600 16px "Caveat", cursive';
      ctx.fillStyle = '#23803f';
      ctx.fillText(String(k + 2), px + 7, py - 5);
    });
    if (St.sel != null) {
      const px = SCR[St.sel * 2],
        py = SCR[St.sel * 2 + 1];
      drawShape(px, py, 4.8, SHAPES[St.sel], '#cc4514', '#1d1b19');
      ctx.font = '700 21px "Caveat", cursive';
      ctx.fillStyle = '#cc4514';
      ctx.fillText('1', px + 10, py - 8);
    }

    if (St.filmMarks) {
      filmSlotGals.forEach((gi, si) => {
        if (gi == null) return;
        const px = SCR[gi * 2],
          py = SCR[gi * 2 + 1];
        const hov = filmHoverSlot === si;
        ctx.strokeStyle = hov ? '#1d1b19' : 'rgba(29,27,25,0.62)';
        ctx.lineWidth = hov ? 2.3 : 1.3;
        ctx.beginPath();
        ctx.arc(px, py, hov ? 10 : si === 3 ? 8.5 : 6, 0, Math.PI * 2);
        ctx.stroke();
        ctx.font = '700 10px "IBM Plex Mono", monospace';
        ctx.fillStyle = '#1d1b19';
        ctx.fillText(String(si + 1), px + 8, py - 6);
      });
    }

    ctx.restore();

    // Axes & Clickable X/Y Labels
    const ax0 = PM.l,
      ay0 = plotBottom,
      ax1 = plotRight,
      ay1 = PM.t;
    ctx.strokeStyle = 'rgba(29,27,25,0.78)';
    ctx.fillStyle = 'rgba(29,27,25,0.78)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(ax0, ay1);
    ctx.lineTo(ax0, ay0);
    ctx.lineTo(ax1, ay0);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(ax1, ay0);
    ctx.lineTo(ax1 - 7, ay0 - 3.5);
    ctx.lineTo(ax1 - 7, ay0 + 3.5);
    ctx.closePath();
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(ax0, ay1);
    ctx.lineTo(ax0 - 3.5, ay1 + 7);
    ctx.lineTo(ax0 + 3.5, ay1 + 7);
    ctx.closePath();
    ctx.fill();

    const dxObj = getDir(St.mi, St.xAns);
    const dyObj = getDir(St.mi, St.yAns);
    let patCos = 0;
    for (let k = 0; k < 24; k++) patCos += dxObj.pu24[k] * dyObj.pu24[k];

    const isAxes = St.view === 'axes';
    const xLbl = isAxes ? `more “${dxObj.ans.short}” ▾` : 'UMAP · first native manifold axis';
    const yLbl = isAxes
      ? `more “${dyObj.ans.short}”${Math.abs(patCos) >= 0.22 ? '*' : ''} ▾`
      : 'UMAP · second native manifold axis';

    const xc = (ax0 + ax1) / 2,
      xy = ay0 + 22;
    ctx.font = '600 19px "Caveat", cursive';
    ctx.textAlign = 'center';
    ctx.fillStyle = axisBoxes.hover === 'x' ? '#cc4514' : '#1d1b19';
    ctx.fillText(xLbl, xc, xy);
    const xw = ctx.measureText(xLbl).width;
    if (isAxes) {
      ctx.strokeStyle = axisBoxes.hover === 'x' ? '#cc4514' : 'rgba(29,27,25,0.32)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(xc - xw / 2, xy + 4);
      ctx.lineTo(xc + xw / 2, xy + 4);
      ctx.stroke();
      axisBoxes.x = { x0: xc - xw / 2 - 8, x1: xc + xw / 2 + 8, y0: xy - 18, y1: xy + 8 };
      const rgGlyph = dxObj.rung === 'clean' ? '● clean direction' : dxObj.rung === 'tangled' ? '◐ present, entangled' : '○ weakly recovered';
      ctx.font = '11px "IBM Plex Mono", monospace';
      ctx.fillStyle = '#575249';
      ctx.fillText(`${rgGlyph} · r=${dxObj.r.toFixed(2)} · AUC ${dxObj.auc.toFixed(2)}`, xc, xy + 16);
      if (Math.abs(patCos) >= 0.22) {
        ctx.font = '14px "Caveat", cursive';
        ctx.fillStyle = '#6f6a5f';
        ctx.fillText(
          `* “${dxObj.ans.short}” & “${dyObj.ans.short}” overlap (pattern cos ${patCos >= 0 ? '+' : ''}${patCos.toFixed(2)}), tilting the red walk line`,
          xc,
          xy + 31
        );
      }
    } else {
      axisBoxes.x = null;
    }

    const yc = (ay0 + ay1) / 2,
      yx = ax0 - 18;
    ctx.save();
    ctx.translate(yx, yc);
    ctx.rotate(-Math.PI / 2);
    ctx.font = '600 19px "Caveat", cursive';
    ctx.textAlign = 'center';
    ctx.fillStyle = axisBoxes.hover === 'y' ? '#cc4514' : '#1d1b19';
    ctx.fillText(yLbl, 0, 0);
    const yw = ctx.measureText(yLbl).width;
    if (isAxes) {
      ctx.strokeStyle = axisBoxes.hover === 'y' ? '#cc4514' : 'rgba(29,27,25,0.32)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(-yw / 2, 4);
      ctx.lineTo(yw / 2, 4);
      ctx.stroke();
      axisBoxes.y = { x0: yx - 16, x1: yx + 12, y0: yc - yw / 2 - 8, y1: yc + yw / 2 + 8 };
    } else {
      axisBoxes.y = null;
    }
    ctx.restore();
    ctx.textAlign = 'left';

    // Integrated Bottom Ruler
    const ry = R.y;
    if (!d.walk) {
      ctx.strokeStyle = 'rgba(29,27,25,0.35)';
      ctx.setLineDash([2, 5]);
      ctx.beginPath();
      ctx.moveTo(R.x0, ry);
      ctx.lineTo(R.x1, ry);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = '600 19px "Caveat", cursive';
      ctx.fillStyle = '#9e1b12';
      ctx.textAlign = 'center';
      ctx.fillText(`can’t walk “${d.ans.short}”: weakly recovered in ${cleanMName(MODELS[St.mi].name)} (AUC ${d.auc.toFixed(2)})`, W / 2, ry + 5);
      ctx.textAlign = 'left';
      renderFilmstrip(d, R, hs);
      return;
    }

    const NBINS = 32;
    const cHist = new Float32Array(NBINS);
    const eHist = new Float32Array(NBINS);
    for (let i = 0; i < N; i++) {
      const s = d.sc[i];
      if (s < R.lo || s > R.hi) continue;
      const b = Math.min(NBINS - 1, Math.max(0, Math.floor(((s - R.lo) / (R.hi - R.lo || 1)) * NBINS)));
      cHist[b]++;
      if (!d.isSlice && reached(d.ai, i)) eHist[b] += binEntropy(voteFrac(d.ai, i));
    }
    let cMax = 0,
      eMax = 0,
      ePeakBin = 0;
    for (let b = 0; b < NBINS; b++) {
      if (cHist[b] > 0) eHist[b] /= cHist[b];
      if (cHist[b] > cMax) cMax = cHist[b];
      if (eHist[b] > eMax) {
        eMax = eHist[b];
        ePeakBin = b;
      }
    }

    const hx0 = R.sx(R.lo),
      hx1 = R.sx(R.hi),
      bw = (hx1 - hx0) / NBINS,
      hbase = ry - 5;

    function drawSteppedHist(vals, vmax, maxH, fillCol, strokeCol) {
      if (!(vmax > 0)) return;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(hx0, hbase);
      for (let b = 0; b < NBINS; b++) {
        const hh = (vals[b] / vmax) * maxH;
        ctx.lineTo(hx0 + b * bw, hbase - hh);
        ctx.lineTo(hx0 + (b + 1) * bw, hbase - hh);
      }
      ctx.lineTo(hx1, hbase);
      ctx.closePath();
      ctx.fillStyle = fillCol;
      ctx.fill();
      ctx.strokeStyle = strokeCol;
      ctx.lineWidth = 1.15;
      ctx.stroke();
      ctx.restore();
    }

    drawSteppedHist(cHist, cMax, 25, 'rgba(29,27,25,0.13)', 'rgba(29,27,25,0.45)');
    drawSteppedHist(eHist, eMax, 29, 'rgba(217,130,43,0.34)', 'rgba(176,92,18,0.92)');

    if (eMax > 0.15) {
      const pkX = hx0 + (ePeakBin + 0.5) * bw;
      if (Math.abs(pkX - R.sx(hs)) > 85) {
        ctx.font = '600 16px "Caveat", cursive';
        ctx.fillStyle = '#8a4007';
        ctx.textAlign = 'center';
        ctx.fillText('volunteers split here', pkX, ry - 36);
      }
    }

    ctx.strokeStyle = '#1d1b19';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(hx0, ry);
    ctx.lineTo(hx1, ry);
    ctx.stroke();

    ctx.strokeStyle = '#9e1b12';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(R.x0, ry);
    ctx.lineTo(hx0, ry);
    ctx.moveTo(hx1, ry);
    ctx.lineTo(R.x1, ry);
    ctx.stroke();
    ctx.setLineDash([]);

    [0.1, 0.25, 0.5, 0.75, 0.9].forEach((q) => {
      const tx = R.sx(d.sorted[Math.floor(q * (N - 1))]);
      ctx.strokeStyle = '#1d1b19';
      ctx.beginPath();
      ctx.moveTo(tx, ry);
      ctx.lineTo(tx, ry + (q === 0.5 ? 7 : 4));
      ctx.stroke();
    });

    const sName = d.isSlice ? 'slice' : d.ans.short;
    ctx.font = '600 15px "Caveat", cursive';
    ctx.fillStyle = '#1d1b19';
    ctx.textAlign = 'right';
    ctx.fillText('less', R.x0 - 8, ry - 2);
    ctx.fillText(`“${sName.slice(0, 12)}”`, R.x0 - 8, ry + 12);
    ctx.textAlign = 'left';
    ctx.fillText('more', R.x1 + 8, ry - 2);
    ctx.fillText(`“${sName.slice(0, 12)}”`, R.x1 + 8, ry + 12);

    if (St.sel != null && !d.isSlice) {
      const sxSel = R.sx(d.sc[St.sel]);
      ctx.fillStyle = '#cc4514';
      ctx.strokeStyle = '#1d1b19';
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.arc(sxSel, ry, 4.3, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    const hx = clamp(R.sx(hs), R.x0, R.x1);
    const inside = hs >= R.lo && hs <= R.hi;
    ctx.strokeStyle = inside ? '#1d1b19' : '#9e1b12';
    ctx.lineWidth = 2.6;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(hx, ry + 14);
    ctx.lineTo(hx, ry - 38);
    ctx.stroke();
    ctx.fillStyle = inside ? '#1d1b19' : '#9e1b12';
    ctx.beginPath();
    ctx.arc(hx, ry - 38, 3.8, 0, Math.PI * 2);
    ctx.fill();

    renderFilmstrip(d, R, hs);
  }

  let lastFilmSig = '';
  function renderFilmstrip(d, R, hs) {
    if (!d.walk) {
      filmEl.innerHTML = `<div style="grid-column:1/-1;text-align:center;font-family:'Caveat',cursive;font-size:18px;color:#9e1b12;padding:18px 0;">This concept is not linearly recovered by ${cleanMName(MODELS[St.mi].name)} — switch encoder above to compare.</div>`;
      filmSlotGals = [];
      return;
    }
    const step = 0.36 * d.sd;
    const used = [];
    const slots = [];
    for (let k = -3; k <= 3; k++) {
      const sVal = hs + k * step;
      const inside = sVal >= R.lo && sVal <= R.hi;
      const gi = nearestOnHaufeLine(d, clamp(sVal, R.lo, R.hi), used);
      used.push(gi);
      slots.push({ gi, sVal, inside, isMid: k === 0 });
    }
    filmSlotGals = slots.map((s) => s.gi);

    const sig = `${St.mi}|${d.ai ?? 'sl'}|${St.sel}|${slots.map((s) => `${s.gi}_${s.inside ? 1 : 0}`).join(',')}|${St.filmMarks}`;
    if (sig === lastFilmSig) return;
    lastFilmSig = sig;

    filmEl.innerHTML = slots
      .map((sl, idx) => {
        const rot = (((Math.sin((sl.gi + idx * 7) * 12.9898) * 43758.5453) % 1) - 0.5) * 2.6;
        const isSel = sl.gi === St.sel;
        const pctRank = Math.round(rankIn(d.sorted, d.sc[sl.gi]) * 100);
        const vStr = !d.isSlice && reached(d.ai, sl.gi) ? ` · ${Math.round(voteFrac(d.ai, sl.gi) * 100)}%` : '';
        const borderCol = !sl.inside ? '#9e1b12' : sl.isMid ? '#1d1b19' : 'rgba(29,27,25,0.22)';
        return `
          <div class="ap-film-fr" data-gi="${sl.gi}" data-si="${idx}" style="cursor:pointer;display:flex;flex-direction:column;align-items:center;">
            <div style="height:14px;font-size:12px;line-height:14px;color:#1d1b19;">${sl.isMid ? '&#9662;' : St.filmMarks ? `<span style="font-family:'IBM Plex Mono',monospace;font-weight:700;font-size:10px;">#${idx + 1}</span>` : ''}</div>
            <div style="position:relative;background:#faf7f0;padding:5px 5px 6px;box-shadow:0 2px 7px rgba(0,0,0,0.16),inset 0 0 0 ${sl.isMid || !sl.inside ? '1.8px' : '1px'} ${borderCol};transform:rotate(${isSel ? '0' : rot.toFixed(2)}deg);transition:transform 0.14s;width:100%;max-width:94px;">
              ${isSel ? `<span style="position:absolute;left:50%;top:-5px;width:10px;height:10px;margin-left:-5px;border-radius:50%;background:radial-gradient(circle at 35% 35%,#f07a4a,#cc4514 60%,#8f2c08);box-shadow:0 1px 3px rgba(0,0,0,0.35);"></span>` : ''}
              <div style="width:100%;aspect-ratio:1;background:#0b0d12;overflow:hidden;display:flex;align-items:center;justify-content:center;">
                <div style="${spriteStyle(sl.gi, 78)}"></div>
              </div>
              <div style="margin-top:4px;text-align:center;font-family:'Caveat',cursive;line-height:1.05;">
                <div style="font-size:12.5px;color:${sl.inside ? '#2a2926' : '#9e1b12'};white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                  ${sl.inside ? `galaxy ${sl.gi}` : 'edge extrap.'}
                </div>
                <div style="font-size:11px;color:${sl.inside ? '#6f6a5f' : '#9e1b12'};white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">P${pctRank}${vStr}</div>
              </div>
            </div>
          </div>`;
      })
      .join('');

    filmEl.querySelectorAll('.ap-film-fr').forEach((el) => {
      el.addEventListener('click', () => {
        St.sel = Number(el.dataset.gi);
        renderCard();
        if (St.sideTab === 'tree') renderQuestionTree();
        reqDraw();
      });
      el.addEventListener('mouseenter', () => {
        filmHoverSlot = Number(el.dataset.si);
        reqDraw();
      });
      el.addEventListener('mouseleave', () => {
        filmHoverSlot = null;
        reqDraw();
      });
    });
  }

  function gzDecisionPath(gi) {
    const out = [];
    const pickQ = (qi) => {
      if (qCount(qi, gi) < 1) return null;
      let best = Q_ANS[qi][0],
        bv = -1;
      for (const ai of Q_ANS[qi]) {
        const v = voteFrac(ai, gi);
        if (v > bv) {
          bv = v;
          best = ai;
        }
      }
      out.push(best);
      return ANS[best].id;
    };
    const a1 = pickQ(0);
    if (a1 === 't01_star') return out;
    if (a1 === 't01_smooth') pickQ(6);
    else {
      const e2 = pickQ(1);
      if (e2 === 't02_yes') pickQ(8);
      else if (e2) {
        pickQ(2);
        if (pickQ(3) === 't04_yes') {
          pickQ(9);
          pickQ(10);
        }
        pickQ(4);
      }
    }
    if (pickQ(5) === 't06_yes') pickQ(7);
    return out;
  }

  function describeGalaxy(gi) {
    const topOf = (qi) => {
      let best = Q_ANS[qi][0],
        bv = -1;
      for (const ai of Q_ANS[qi]) {
        const v = voteFrac(ai, gi);
        if (v > bv) {
          bv = v;
          best = ai;
        }
      }
      return { ai: best, v: bv };
    };
    const hedge = (x) => (x >= 0.8 ? '' : x >= 0.6 ? 'probably ' : x >= 0.45 ? 'perhaps ' : 'possibly ');
    const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
    const out = [];
    const t1 = topOf(0);
    const id1 = ANS[t1.ai].id;

    if (id1 === 't01_star') {
      out.push(cap(`${hedge(t1.v)}a foreground star or imaging artefact rather than a galaxy.`));
    } else if (id1 === 't01_smooth') {
      const r7 = ANS[topOf(6).ai].id;
      const rWord = { t07_round: 'completely round', t07_between: 'in-between oval', t07_cigar: 'cigar-shaped' }[r7] || 'smooth';
      out.push(`${cap(hedge(t1.v))}${t1.v >= 0.8 ? 'A' : 'a'} smooth, ${rWord} galaxy.`);
    } else {
      const e2 = topOf(1);
      const hz = hedge(Math.min(t1.v, e2.v));
      if (ANS[e2.ai].id === 't02_yes') {
        const b9 = ANS[topOf(8).ai].id;
        const bWord = { t09_rounded: ', with a rounded bulge.', t09_boxy: ', with a boxy bulge.', t09_none: ', with no visible bulge.' }[b9] || '.';
        out.push(cap(`${hz}a disc galaxy seen edge-on${bWord}`));
      } else {
        const barred = ANS[topOf(2).ai].id === 't03_yes';
        const hasSp = ANS[topOf(3).ai].id === 't04_yes';
        const bl5 = ANS[topOf(4).ai].id;
        const blWord = { t05_none: 'no bulge', t05_notice: 'a just-noticeable bulge', t05_obvious: 'an obvious bulge', t05_dominant: 'a dominant bulge' }[bl5] || 'a bulge';
        if (hasSp) {
          const w10 = { t10_tight: 'tightly wound', t10_medium: 'moderately wound', t10_loose: 'loosely wound' }[ANS[topOf(9).ai].id] || 'spiral';
          const c11 = { t11_1: 'one arm', t11_2: 'two arms', t11_3: 'three arms', t11_4: 'four arms', t11_more: 'more than four arms' }[ANS[topOf(10).ai].id];
          out.push(cap(`${hz}a ${barred ? 'barred ' : ''}spiral with ${w10} arms${c11 ? ` (${c11})` : ''} and ${blWord}.`));
        } else {
          out.push(cap(`${hz}a ${barred ? 'barred ' : ''}disc galaxy with no spiral arms and ${blWord}.`));
        }
      }
    }

    const oddFrac = voteFrac(AID.t06_yes, gi);
    if (oddFrac >= 0.32) {
      const o8 = ANS[topOf(7).ai].short;
      out.push(`Volunteers flagged something odd (${Math.round(oddFrac * 100)}%, most often ${o8}).`);
    }

    const path = gzDecisionPath(gi);
    let worst = null,
      wd = 0.28;
    for (const ai of path) {
      if (!reached(ai, gi)) continue;
      const vf = voteFrac(ai, gi),
        mp = modelProb(St.mi, ai, gi);
      if (Math.abs(mp - vf) > wd) {
        wd = Math.abs(mp - vf);
        worst = { ans: ANS[ai], mp, vf };
      }
    }
    if (worst) {
      out.push(`${cleanMName(MODELS[St.mi].name)} reads “${worst.ans.short}” at ${Math.round(worst.mp * 100)}% vs. ${Math.round(worst.vf * 100)}% of volunteers.`);
    }
    return out.join(' ');
  }

  function renderCard() {
    if (St.sel == null) {
      cardPane.innerHTML = `<div style="font-size:13px;font-style:italic;color:#4a463f;padding:14px 0;">Click any galaxy speck on the plate (or any Polaroid below) to inspect its volunteer votes, ${cleanMName(MODELS[St.mi].name)} read-outs, and 6 nearest neighbours.</div>`;
      return;
    }
    const gi = St.sel;
    const [oid, ra, dec, mag, , ba, , ba_in] = GALS[gi];
    const path = gzDecisionPath(gi);
    const nbs = knnOf(St.mi, gi);
    const deeperUrl = `https://www.legacysurvey.org/viewer/cutout.jpg?ra=${ra}&dec=${dec}&layer=ls-dr9&pixscale=0.262&size=192`;

    cardPane.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:baseline;">
        <span style="font:500 10px 'IBM Plex Mono',monospace;letter-spacing:0.18em;color:#4a463f;">SPECIMEN #1 &middot; SDSS ${oid.slice(-6)}</span>
        <button id="apDesel" style="background:none;border:0;font-size:14px;cursor:pointer;color:#4a463f;" title="Deselect">&times;</button>
      </div>
      <h4 style="margin:1px 0 4px;font-size:21px;font-weight:700;letter-spacing:-0.02em;color:#1d1b19;">Galaxy ${gi}</h4>
      <p style="font-size:12.2px;line-height:1.46;color:#1d1b19;margin:0 0 7px;">${describeGalaxy(gi)}</p>

      <div style="background:#faf7f0;padding:6px 6px 7px;box-shadow:0 3px 10px rgba(0,0,0,0.16),inset 0 0 0 1px rgba(29,27,25,0.2);max-width:186px;margin:0 auto 6px;">
        <div style="width:100%;aspect-ratio:1;background:#0b0d12;overflow:hidden;display:flex;align-items:center;justify-content:center;">
          ${
            St.deepSurvey
              ? `<img src="${deeperUrl}" alt="DECaLS DR9 Galaxy ${gi}" style="width:100%;height:100%;object-fit:cover;display:block;" />`
              : `<div style="${spriteStyle(gi, 174)}"></div>`
          }
        </div>
        <div style="margin-top:4px;text-align:center;font-family:'Caveat',cursive;font-size:13.5px;line-height:1.15;color:#2a2926;">
          ${St.deepSurvey ? 'DECaLS DR9 deeper 4-m survey' : `SDSS gri · r=${mag}m · b/a=${ba} (in ${ba_in})`}
        </div>
      </div>

      <div style="display:flex;justify-content:center;gap:14px;margin-bottom:8px;">
        <button id="apToggleDeep" style="background:none;border:0;border-bottom:1px solid #1d1b19;font:600 11.2px inherit;color:#1d1b19;cursor:pointer;padding:1px 0;">
          ${St.deepSurvey ? 'Back to SDSS stamp' : 'Compare Blanco 4-m DECaLS ↗'}
        </button>
      </div>

      <div style="display:flex;justify-content:space-between;align-items:baseline;margin:6px 0 4px;">
        <span style="font-size:12.5px;font-weight:700;color:#1d1b19;">Volunteer split vs. model</span>
        <span style="font-size:10px;color:#9e1b12;font-family:'IBM Plex Mono',monospace;">&#9662; model</span>
      </div>
      <div style="display:flex;flex-direction:column;gap:2.5px;">
        ${path
          .map((ai) => {
            const a = ANS[ai];
            const vf = voteFrac(ai, gi);
            const mp = modelProb(St.mi, ai, gi);
            const isCur = St.xAns === ai;
            return `
              <button class="ap-step-btn" data-ai="${ai}" style="display:block;width:100%;background:${isCur ? 'rgba(29,27,25,0.08)' : 'none'};border:0;padding:2px 4px 3.5px;font:inherit;font-size:11.3px;color:#1d1b19;cursor:pointer;text-align:left;border-radius:3px;">
                <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:2px;">
                  <span style="${isCur ? 'font-weight:700;text-decoration:underline;' : ''}">${a.name}</span>
                  <span style="font-family:'IBM Plex Mono',monospace;font-size:10.5px;">${Math.round(vf * 100)}%</span>
                </div>
                <div style="position:relative;height:5px;background:rgba(29,27,25,0.12);border-radius:2px;">
                  <div style="height:100%;width:${Math.round(vf * 100)}%;background:#1d1b19;border-radius:2px;"></div>
                  <span title="${cleanMName(MODELS[St.mi].name)}: ${Math.round(mp * 100)}%" style="position:absolute;left:calc(${Math.round(mp * 100)}% - 4px);top:-5px;font-size:9px;color:#9e1b12;line-height:1;">&#9662;</span>
                </div>
              </button>`;
          })
          .join('')}
      </div>

      <div style="font-size:13px;font-weight:700;color:#1d1b19;margin:15px 0 8px;">Nearest in ${cleanMName(MODELS[St.mi].name)}</div>
      <div style="display:grid;grid-template-columns:repeat(3, 1fr);gap:8px;">
        ${nbs
          .map(
            (ni, k) => `
          <button class="ap-nb-btn" data-gi="${ni}" style="background:#faf7f0;border:0;padding:4px 4px 5px;box-shadow:0 2px 6px rgba(0,0,0,0.14),inset 0 0 0 1px rgba(29,27,25,0.2);cursor:pointer;transform:rotate(${(((k % 3) - 1) * 1.2).toFixed(1)}deg);">
            <div style="width:100%;aspect-ratio:1;background:#0b0d12;overflow:hidden;display:flex;align-items:center;justify-content:center;">
              <div style="${spriteStyle(ni, 82)}"></div>
            </div>
            <div style="margin-top:3px;text-align:center;font-family:'Caveat',cursive;font-size:12.5px;line-height:1.05;color:#23803f;font-weight:700;">
              #${k + 2} &middot; gal ${ni}
            </div>
          </button>`
          )
          .join('')}
      </div>
    `;

    cardPane.querySelector('#apDesel')?.addEventListener('click', () => {
      St.sel = null;
      renderCard();
      reqDraw();
    });
    cardPane.querySelector('#apToggleDeep')?.addEventListener('click', () => {
      St.deepSurvey = !St.deepSurvey;
      renderCard();
    });
    cardPane.querySelectorAll('.ap-step-btn').forEach((b) => {
      b.addEventListener('click', () => {
        St.xAns = Number(b.dataset.ai);
        St.customSlice = null;
        St.handleS = St.sel != null ? getDir(St.mi, St.xAns).sc[St.sel] : null;
        St.xf = null;
        refreshUI();
      });
    });
    cardPane.querySelectorAll('.ap-nb-btn').forEach((b) => {
      b.addEventListener('click', () => {
        St.sel = Number(b.dataset.gi);
        St.deepSurvey = false;
        renderCard();
        reqDraw();
      });
    });
  }

  const TREE_LAYOUT = [
    ['q', 0, { t01_smooth: [['q', 6]], t01_feat: [['q', 1, { t02_yes: [['q', 8]], t02_no: [['q', 2], ['q', 3, { t04_yes: [['q', 9], ['q', 10]] }], ['q', 4]] }]] }],
    ['note', 'and every galaxy is then asked'],
    ['q', 5, { t06_yes: [['q', 7]] }],
  ];

  function renderQuestionTree() {
    const gi = St.sel != null ? St.sel : filmSlotGals[3] ?? 0;
    const winSet = new Set(gzDecisionPath(gi));
    const m = MODELS[St.mi];

    function renderNode(nd) {
      if (nd[0] === 'note') {
        return `<div style="font-size:10px;letter-spacing:0.08em;text-transform:uppercase;color:#575249;text-align:center;margin:10px 0 6px;">&mdash; ${nd[1]} &mdash;</div>`;
      }
      const qi = nd[1];
      const qObj = QUES[qi];
      const cnt = qCount(qi, gi);
      const tot = Math.max(1, qCount(0, gi));
      const reachPct = Math.min(100, Math.round((cnt / tot) * 100));
      let html = `
        <div style="margin-bottom:9px;opacity:${cnt < 5 ? '0.48' : '1'};">
          <div style="display:flex;justify-content:space-between;font-size:10px;text-transform:uppercase;letter-spacing:0.06em;color:#4a463f;border-bottom:1px solid rgba(29,27,25,0.16);padding-bottom:2px;margin-bottom:3px;">
            <span>${qObj.q}</span>
            <span style="font-family:'IBM Plex Mono',monospace;text-transform:none;">${cnt >= 5 ? `${reachPct}% asked` : 'unreached'}</span>
          </div>`;
      for (const ai of Q_ANS[qi]) {
        const a = ANS[ai];
        const vf = voteFrac(ai, gi);
        const rg = m.rung[ai];
        const glyph = rg === 'clean' ? '●' : rg === 'tangled' ? '◐' : '○';
        const isX = St.xAns === ai;
        const isY = St.view === 'axes' && St.yAns === ai;
        const onPath = winSet.has(ai);
        html += `
          <button class="ap-tree-ans" data-ai="${ai}" style="display:block;width:100%;background:none;border:0;padding:3px 0 4px;text-align:left;font:inherit;font-size:12px;color:${onPath ? '#1d1b19' : 'rgba(29,27,25,0.65)'};font-weight:${onPath ? '600' : '400'};cursor:pointer;">
            <div style="display:flex;align-items:baseline;gap:5px;">
              <span style="${(St.treeTarget === 'x' ? isX : isY) ? 'text-decoration:underline;font-weight:700;' : ''}">${a.name}</span>
              ${isX ? `<span style="font:700 9px 'IBM Plex Mono',monospace;background:#1d1b19;color:#efe9dc;padding:0 4px;border-radius:2px;">x</span>` : ''}
              ${isY ? `<span style="font:700 9px 'IBM Plex Mono',monospace;background:#9e1b12;color:#efe9dc;padding:0 4px;border-radius:2px;">y</span>` : ''}
              <span style="flex:1;border-bottom:1px dotted rgba(29,27,25,0.22);"></span>
              <span style="font:10.5px 'IBM Plex Mono',monospace;">${cnt >= 5 ? `${Math.round(vf * 100)}%` : '—'}</span>
              <span style="font-size:10px;opacity:0.75;" title="${rg} (AUC ${m.auc[ai]})">${glyph}</span>
            </div>
            <div style="height:2px;background:rgba(29,27,25,0.09);margin-top:2px;">
              <div style="height:100%;width:${cnt >= 5 ? Math.round(vf * 100) : 0}%;background:${onPath ? '#1d1b19' : 'rgba(29,27,25,0.35)'};"></div>
            </div>
          </button>`;
        const kids = nd[2]?.[a.id];
        if (kids) {
          html += `<div style="margin:2px 0 5px 5px;padding-left:10px;border-left:1px solid rgba(29,27,25,0.22);">${kids.map(renderNode).join('')}</div>`;
        }
      }
      html += `</div>`;
      return html;
    }

    treePane.innerHTML = `
      <div style="margin-bottom:10px;">
        <div style="display:flex;gap:10px;align-items:center;font-size:11.5px;margin-bottom:5px;">
          <span style="font-size:10px;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;color:#4a463f;">Choosing:</span>
          <button class="ap-tt-btn" data-tt="x" style="background:none;border:0;border-bottom:${St.treeTarget === 'x' ? '1.5px solid #1d1b19' : '0'};font-weight:${St.treeTarget === 'x' ? '700' : '400'};cursor:pointer;color:#1d1b19;padding:1px 0;">X axis &amp; ruler</button>
          <button class="ap-tt-btn" data-tt="y" style="background:none;border:0;border-bottom:${St.treeTarget === 'y' ? '1.5px solid #9e1b12' : '0'};font-weight:${St.treeTarget === 'y' ? '700' : '400'};cursor:pointer;color:#1d1b19;padding:1px 0;">Y axis</button>
        </div>
        <div style="font-size:11px;font-style:italic;color:#4a463f;line-height:1.4;">
          Galaxy ${gi}’s volunteer bars in <strong>${cleanMName(m.name)}</strong>. ● clean &middot; ◐ entangled &middot; ○ weak.
        </div>
      </div>
      ${TREE_LAYOUT.map(renderNode).join('')}
    `;

    treePane.querySelectorAll('.ap-tt-btn').forEach((b) => {
      b.addEventListener('click', () => {
        St.treeTarget = b.dataset.tt;
        if (St.treeTarget === 'y') St.view = 'axes';
        renderQuestionTree();
      });
    });
    treePane.querySelectorAll('.ap-tree-ans').forEach((b) => {
      b.addEventListener('click', () => {
        const ai = Number(b.dataset.ai);
        St.customSlice = null;
        if (St.treeTarget === 'y') {
          St.view = 'axes';
          St.yAns = ai;
        } else {
          St.xAns = ai;
          St.handleS = St.sel != null ? getDir(St.mi, ai).sc[St.sel] : null;
        }
        St.xf = null;
        refreshUI();
      });
    });
  }

  function openOnPlatePicker(target) {
    const m = MODELS[St.mi];
    const curAi = target === 'y' ? St.yAns : St.xAns;
    pickerEl.style.display = 'block';
    pickerEl.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <strong style="font-size:13px;text-transform:uppercase;letter-spacing:0.08em;">Choose ${target === 'y' ? 'Vertical Y Axis' : 'Horizontal X Axis & Ruler'} (37 Answers in ${cleanMName(m.name)})</strong>
        <button id="apPickClose" style="background:none;border:0;font-size:16px;cursor:pointer;color:#1d1b19;">&times;</button>
      </div>
      <input id="apPickSearch" type="text" placeholder="Search 37 answers: bar, tight, spiral, ring, cigar, merger, dust…" style="width:100%;padding:6px 9px;border:1px solid rgba(29,27,25,0.35);background:#faf7f0;color:#1d1b19;font:12.5px inherit;margin-bottom:10px;border-radius:4px;" />
      <div id="apPickRows">
        ${QUES.map((qObj, qi) => `
          <div class="ap-pk-qrow" style="margin-bottom:8px;">
            <div style="font-size:11px;font-weight:700;color:#3d3a34;margin-bottom:3px;">${qObj.q} <span style="font-weight:400;font-style:italic;color:#6f6a5f;">(${qObj.note})</span></div>
            <div style="display:flex;flex-wrap:wrap;gap:5px;">
              ${Q_ANS[qi]
                .map((ai) => {
                  const a = ANS[ai];
                  const rg = m.rung[ai];
                  const gl = rg === 'clean' ? '●' : rg === 'tangled' ? '◐' : '○';
                  return `<button class="ap-pk-chip" data-ai="${ai}" data-s="${(a.name + ' ' + a.short + ' ' + qObj.q).toLowerCase()}" style="background:${ai === curAi ? '#1d1b19' : '#faf7f0'};color:${ai === curAi ? '#efe9dc' : '#1d1b19'};border:1px ${rg === 'lost' ? 'dashed' : 'solid'} rgba(29,27,25,0.45);padding:3px 8px;font:11.5px inherit;cursor:pointer;border-radius:3px;">
                    <span>${gl}</span> ${a.short} <span style="opacity:0.68;font-family:'IBM Plex Mono',monospace;font-size:10px;">${m.auc[ai].toFixed(2)}</span>
                  </button>`;
                })
                .join('')}
            </div>
          </div>
        `).join('')}
      </div>
    `;
    pickerEl.querySelector('#apPickClose').addEventListener('click', () => {
      pickerEl.style.display = 'none';
    });
    const sq = pickerEl.querySelector('#apPickSearch');
    sq.focus({ preventScroll: true });
    sq.addEventListener('input', () => {
      const v = sq.value.trim().toLowerCase();
      pickerEl.querySelectorAll('.ap-pk-qrow').forEach((row) => {
        let any = false;
        row.querySelectorAll('.ap-pk-chip').forEach((ch) => {
          const ok = !v || ch.dataset.s.includes(v);
          ch.style.display = ok ? '' : 'none';
          if (ok) any = true;
        });
        row.style.display = any ? '' : 'none';
      });
    });
    pickerEl.querySelectorAll('.ap-pk-chip').forEach((ch) => {
      ch.addEventListener('click', () => {
        const ai = Number(ch.dataset.ai);
        pickerEl.style.display = 'none';
        St.customSlice = null;
        if (target === 'y') St.yAns = ai;
        else {
          St.xAns = ai;
          St.handleS = St.sel != null ? getDir(St.mi, ai).sc[St.sel] : null;
        }
        St.xf = null;
        refreshUI();
      });
    });
  }

  function refreshUI() {
    modelBarEl.innerHTML = MODELS.map(
      (m, i) => `
      <button class="chip ap-mod-btn ${i === St.mi ? 'active' : ''}" data-mi="${i}" style="font-size:11.5px;padding:3.5px 9px;">
        ${cleanMName(m.name)}
      </button>`
    ).join('');
    modelBarEl.querySelectorAll('.ap-mod-btn').forEach((b) => {
      b.addEventListener('click', () => {
        St.mi = Number(b.dataset.mi);
        St.customSlice = null;
        St.handleS = St.sel != null ? activeRulerDir().sc[St.sel] : null;
        St.xf = null;
        lastFilmSig = '';
        refreshUI();
      });
    });

    const m = MODELS[St.mi];
    const mClean = cleanMName(m.name);
    const xA = ANS[St.xAns],
      yA = ANS[St.yAns];
    const mainTitle = St.customSlice
      ? `Along your drawn slice (${mClean})`
      : St.view === 'map'
        ? `The Map: ${mClean} (${m.dim}-D flattened via UMAP)`
        : `“${xA.name}” against “${yA.name}”`;
    titleEl.innerHTML = `
      <div style="font-family:'Caveat',cursive;font-size:22px;letter-spacing:0.03em;text-transform:uppercase;color:#1d1b19;line-height:1.08;">${mainTitle}</div>
      <div style="font:10px 'IBM Plex Mono',monospace;color:#4a463f;">encoder: ${mClean} &middot; click axis labels to change</div>
    `;

    const toolBtn = (id, glyph, title, on) =>
      `<button data-tool="${id}" title="${title}" style="width:28px;height:28px;display:flex;align-items:center;justify-content:center;background:${on ? '#1d1b19' : 'rgba(239,233,220,0.88)'};color:${on ? '#efe9dc' : '#1d1b19'};border:1px solid rgba(29,27,25,0.28);border-radius:3px;font:600 12px 'IBM Plex Mono',monospace;cursor:pointer;padding:0;">${glyph}</button>`;

    toolsEl.innerHTML = [
      toolBtn('pan', '✥', 'Pan and scroll-wheel zoom (double-click chart to refit)', St.hand === 'pan'),
      toolBtn('sline', '╱', 'Draw a custom slice line across the chart', St.hand === 'sline'),
      St.customSlice ? toolBtn('clearslice', '✕', 'Clear custom slice', false) : '',
      `<span style="height:1px;width:16px;background:rgba(29,27,25,0.25);margin:2px auto;"></span>`,
      toolBtn('view', St.view === 'map' ? '2D' : 'XY', St.view === 'map' ? 'View: 2D UMAP Map (click for Across & Up axes)' : 'View: Across & Up concept axes (click for 2D UMAP Map)', St.view === 'map'),
      St.view === 'axes' ? toolBtn('swap', '⇄', 'Swap X and Y answers', false) : '',
      St.view === 'axes' ? toolBtn('rulery', St.rulerOnY ? 'Ry' : 'Rx', 'Toggle whether the bottom ruler walks X or Y', St.rulerOnY) : '',
      `<span style="height:1px;width:16px;background:rgba(29,27,25,0.25);margin:2px auto;"></span>`,
      toolBtn('win', '▮', 'Highlight active ruler slice window on chart', St.sliceWin),
      toolBtn('cont', '◎', 'Toggle marching-squares kernel density contours', St.contours),
      toolBtn('marks', '1-7', 'Number the 7 filmstrip galaxies on the chart', St.filmMarks),
    ].join('');

    toolsEl.querySelectorAll('[data-tool]').forEach((b) => {
      b.addEventListener('click', () => {
        const t = b.dataset.tool;
        if (t === 'pan' || t === 'sline') St.hand = t;
        else if (t === 'clearslice') {
          St.customSlice = null;
          St.hand = 'pan';
          St.handleS = null;
        } else if (t === 'view') {
          St.view = St.view === 'map' ? 'axes' : 'map';
          St.customSlice = null;
          St.xf = null;
        } else if (t === 'swap') {
          const tmp = St.xAns;
          St.xAns = St.yAns;
          St.yAns = tmp;
          St.handleS = null;
          St.xf = null;
        } else if (t === 'rulery') {
          St.rulerOnY = !St.rulerOnY;
          St.handleS = null;
        } else if (t === 'win') St.sliceWin = !St.sliceWin;
        else if (t === 'cont') St.contours = !St.contours;
        else if (t === 'marks') St.filmMarks = !St.filmMarks;
        refreshUI();
      });
    });

    const cmInfo = COLOUR_MODES.find((c) => c[0] === St.colour) || COLOUR_MODES[0];
    const cmObj = CMAPS[CMAP_FOR[St.colour]];
    const actAns = ANS[St.rulerOnY && St.view === 'axes' ? St.yAns : St.xAns];
    const descTxt = St.colour === 'lonely' || St.colour === 'vis' ? cmInfo[2] : `${cmInfo[2]} “${actAns.short}”`;
    const stopsCss = cmObj.stops.join(',');

    legendEl.innerHTML = `
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <div style="position:relative;display:inline-flex;align-items:baseline;gap:4px;font-family:'Caveat',cursive;font-size:16.5px;font-weight:700;color:#1d1b19;cursor:pointer;">
          <span>Colour: ${cmInfo[1]}</span><span style="font-size:12px;">▾</span>
          <select id="apColSel" aria-label="Colour by" style="position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;">
            ${COLOUR_MODES.map(([k, lbl]) => `<option value="${k}" ${k === St.colour ? 'selected' : ''}>${lbl}</option>`).join('')}
          </select>
        </div>
        <span style="font-size:11px;color:#4a463f;">${cmObj.ends[0]}</span>
        <div style="width:94px;height:8px;background:linear-gradient(90deg, ${stopsCss});border:1px solid rgba(29,27,25,0.22);"></div>
        <span style="font-size:11px;color:#4a463f;">${cmObj.ends[1]}</span>
      </div>
      <div style="display:flex;gap:9px;align-items:center;flex-wrap:wrap;font-size:11px;color:#2a2926;">
        <span><span style="display:inline-block;width:7px;height:7px;background:#cc4514;margin-right:3px;"></span>#1 selected</span>
        <span><span style="display:inline-block;width:7px;height:7px;background:#23803f;margin-right:3px;"></span>6 neighbours</span>
        <span>&middot; ● smooth</span><span>■ disc</span><span>▲ spiral</span><span>◆ barred</span><span>▬ edge-on</span>
      </div>
    `;
    legendEl.querySelector('#apColSel').addEventListener('change', (e) => {
      St.colour = e.target.value;
      refreshUI();
    });

    const takeawayEl = container.querySelector('#apTakeaway');
    if (takeawayEl) {
      takeawayEl.innerHTML =
        St.view === 'map'
          ? `In <strong>${mClean}</strong>&rsquo;s 2-D neighbourhood map, common discs and ellipticals pack the core while rare tidal mergers sit along the outer rim.`
          : `In <strong>${mClean}</strong>, <em>&ldquo;${xA.short}&rdquo;</em> reads at <strong>${m.auc[St.xAns].toFixed(3)} AUC</strong> while the dashed red Haufe walk follows how galaxies actually co-vary across <em>&ldquo;${yA.short}&rdquo;</em>.`;
    }
    const cntEl = container.querySelector('#apTourCounter');
    if (cntEl) cntEl.textContent = `${St.tourIdx + 1} / ${TOURS.length}`;
    tourNoteEl.textContent = TOURS[St.tourIdx]?.note || TOURS[0].note;

    renderCard();
    if (St.sideTab === 'tree') renderQuestionTree();
    reqDraw();
  }

  let dragState = null;
  let rulerDrag = false;

  function localXY(e) {
    const r = cv.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  function inBox(q, b) {
    return b && q[0] >= b.x0 && q[0] <= b.x1 && q[1] >= b.y0 && q[1] <= b.y1;
  }

  cv.addEventListener('pointerdown', (e) => {
    cv.setPointerCapture(e.pointerId);
    cv.focus({ preventScroll: true });
    const q = localXY(e);
    if (pickerEl.style.display === 'block') pickerEl.style.display = 'none';

    if (inBox(q, axisBoxes.x)) {
      openOnPlatePicker('x');
      return;
    }
    if (inBox(q, axisBoxes.y)) {
      openOnPlatePicker('y');
      return;
    }

    if (q[1] > H - RH) {
      sweepId = 0;
      sweepBtn.textContent = 'Sweep the ruler ▸';
      const R = rulerGeom();
      if (R.d.walk) {
        rulerDrag = true;
        St.handleS = clamp(R.is(q[0]), R.a, R.b);
        reqDraw();
      }
      return;
    }

    if (St.hand === 'sline') {
      sliceDraw = { start: q, end: q };
      return;
    }

    dragState = { x0: e.clientX, y0: e.clientY, tx: St.xf.tx, ty: St.xf.ty, moved: false, q };
  });

  cv.addEventListener('pointermove', (e) => {
    const q = localXY(e);
    if (rulerDrag) {
      const R = rulerGeom();
      St.handleS = clamp(R.is(q[0]), R.a, R.b);
      reqDraw();
      return;
    }
    if (sliceDraw) {
      sliceDraw.end = q;
      reqDraw();
      return;
    }
    if (dragState) {
      const dx = e.clientX - dragState.x0,
        dy = e.clientY - dragState.y0;
      if (Math.abs(dx) + Math.abs(dy) > 3) dragState.moved = true;
      St.xf.tx = dragState.tx + dx;
      St.xf.ty = dragState.ty + dy;
      reqDraw();
      return;
    }
    const hv = inBox(q, axisBoxes.x) ? 'x' : inBox(q, axisBoxes.y) ? 'y' : null;
    if (hv !== axisBoxes.hover) {
      axisBoxes.hover = hv;
      reqDraw();
    }
    cv.style.cursor = hv ? 'pointer' : q[1] > H - RH ? 'ew-resize' : St.hand === 'sline' ? 'crosshair' : 'grab';
  });

  cv.addEventListener('pointerup', () => {
    if (rulerDrag) {
      rulerDrag = false;
      return;
    }
    if (sliceDraw) {
      const a = sliceDraw.start,
        b = sliceDraw.end;
      sliceDraw = null;
      if (Math.hypot(b[0] - a[0], b[1] - a[1]) > 24) {
        const p0 = toData(a[0], a[1]),
          p1 = toData(b[0], b[1]);
        const vx = p1[0] - p0[0],
          vy = p1[1] - p0[1];
        const L = Math.hypot(vx, vy) || 1;
        const ux = vx / L,
          uy = vy / L;
        const sc = new Float32Array(N);
        const offDist = new Float32Array(N);
        for (let i = 0; i < N; i++) {
          const rx = POS[0][i] - p0[0],
            ry = POS[1][i] - p0[1];
          sc[i] = rx * ux + ry * uy;
          offDist[i] = Math.abs(-rx * uy + ry * ux);
        }
        const sorted = Float32Array.from(sc).sort();
        St.customSlice = {
          p0,
          p1,
          dir: { isSlice: true, ans: { short: 'slice', name: 'Your slice' }, sc, sorted, sd: L / 3 || 1, walk: true, offDist },
        };
        St.hand = 'pan';
        St.handleS = L / 2;
        refreshUI();
      }
      return;
    }
    if (dragState && !dragState.moved) {
      const [qx, qy] = dragState.q;
      let best = -1,
        bd = 160;
      const scr = anim.lastSCR;
      if (scr) {
        for (let i = 0; i < N; i++) {
          const dd = (scr[i * 2] - qx) ** 2 + (scr[i * 2 + 1] - qy) ** 2;
          if (dd < bd) {
            bd = dd;
            best = i;
          }
        }
      }
      if (best >= 0) {
        St.sel = best;
        St.deepSurvey = false;
        St.handleS = activeRulerDir().sc[best];
        renderCard();
        if (St.sideTab === 'tree') renderQuestionTree();
        reqDraw();
      }
    }
    dragState = null;
  });

  cv.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      const q = localXY(e);
      if (q[1] > H - RH) {
        const R = rulerGeom();
        if (!R.d.walk) return;
        St.handleS = clamp(St.handleS + ((e.deltaY + e.deltaX) * (R.b - R.a)) / 1400, R.a, R.b);
        reqDraw();
        return;
      }
      const f = clamp(Math.exp(-e.deltaY * 0.0014), 0.75, 1.35);
      St.xf.tx = q[0] - (q[0] - St.xf.tx) * f;
      St.xf.ty = q[1] - (q[1] - St.xf.ty) * f;
      St.xf.sx *= f;
      St.xf.sy *= f;
      reqDraw();
    },
    { passive: false }
  );

  cv.addEventListener('dblclick', () => {
    St.xf = null;
    reqDraw();
  });

  cv.addEventListener('keydown', (e) => {
    const R = rulerGeom();
    if (!R.d.walk) return;
    const step = (R.b - R.a) / 55;
    if (e.key === 'ArrowRight') {
      St.handleS = clamp(St.handleS + step, R.a, R.b);
      reqDraw();
      e.preventDefault();
    } else if (e.key === 'ArrowLeft') {
      St.handleS = clamp(St.handleS - step, R.a, R.b);
      reqDraw();
      e.preventDefault();
    }
  });

  tabGalBtn.addEventListener('click', () => {
    St.sideTab = 'galaxy';
    tabGalBtn.style.borderBottomColor = '#1d1b19';
    tabGalBtn.style.color = '#1d1b19';
    tabTreeBtn.style.borderBottomColor = 'transparent';
    tabTreeBtn.style.color = '#4a463f';
    cardPane.style.display = 'block';
    treePane.style.display = 'none';
    renderCard();
  });
  tabTreeBtn.addEventListener('click', () => {
    St.sideTab = 'tree';
    tabTreeBtn.style.borderBottomColor = '#1d1b19';
    tabTreeBtn.style.color = '#1d1b19';
    tabGalBtn.style.borderBottomColor = 'transparent';
    tabGalBtn.style.color = '#4a463f';
    cardPane.style.display = 'none';
    treePane.style.display = 'block';
    renderQuestionTree();
  });

  homeBtn.addEventListener('click', () => {
    sweepId = 0;
    sweepBtn.textContent = 'Sweep the ruler ▸';
    St.xf = null;
    St.handleS = activeRulerDir().sorted[N >> 1];
    reqDraw();
  });

  sweepBtn.addEventListener('click', () => {
    if (sweepId) {
      sweepId = 0;
      sweepBtn.textContent = 'Sweep the ruler ▸';
      return;
    }
    const R = rulerGeom();
    if (!R.d.walk) return;
    const myId = ++sweepId;
    const t0 = performance.now();
    const dur = 11000;
    sweepBtn.textContent = 'Stop ■';
    function step() {
      if (sweepId !== myId) return;
      const t = (performance.now() - t0) / dur;
      if (t >= 1) {
        sweepId = 0;
        sweepBtn.textContent = 'Sweep the ruler ▸';
        return;
      }
      const R2 = rulerGeom();
      St.handleS = R2.lo + (R2.hi - R2.lo) * t;
      reqDraw();
      requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  });

  function applyTour(ti) {
    St.tourIdx = (ti + TOURS.length) % TOURS.length;
    TOURS[St.tourIdx].apply();
    St.handleS = null;
    St.xf = null;
    refreshUI();
  }
  container.querySelector('#apTourPrev')?.addEventListener('click', () => applyTour(St.tourIdx - 1));
  container.querySelector('#apTourNext')?.addEventListener('click', () => applyTour(St.tourIdx + 1));

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target !== 'plate') return;
    if (action === 'tour') {
      applyTour(Number(arg) || 0);
    } else if (action === 'mode') {
      St.view = arg === 'umap' ? 'map' : 'axes';
      St.customSlice = null;
      St.xf = null;
      refreshUI();
    } else if (action === 'sweep') {
      if (!sweepId) sweepBtn.click();
    } else if (action === 'select') {
      const gi = Number(arg);
      if (Number.isFinite(gi) && gi >= 0 && gi < N) {
        St.sel = gi;
        St.deepSurvey = false;
        St.sideTab = 'galaxy';
        tabGalBtn.click();
        St.handleS = !activeRulerDir().isSlice ? activeRulerDir().sc[gi] : St.handleS;
        refreshUI();
      }
    }
  });

  window.addEventListener('resize', () => reqDraw(), { passive: true });
  refreshUI();
}
