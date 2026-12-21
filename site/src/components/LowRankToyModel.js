/**
 * Interactive Low-Rank Anisotropy Simulator — Goodfire paper-first styling.
 */

export function mountLowRankToy(container) {
  if (!container) return;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Why random directions look clean: the low-rank pancake simulator</h3>
          <p class="fig-sub">
            Slide ambient dimension <em>D</em>, morphological core rank <em>r</em>, and core variance share &mdash; then toggle <strong>PCA whitened</strong> to watch single-unit cleanliness drop when tail axes are inflated to unit variance.
          </p>
        </div>
        <div class="seg-group">
          <button id="lrAnisoBtn" class="seg-btn active">Natural 16-D pancake</button>
          <button id="lrWhitenBtn" class="seg-btn">PCA whitened (&Sigma; = I)</button>
        </div>
      </div>

      <div style="display:flex;gap:22px;flex-wrap:wrap;margin-bottom:14px;font-size:12.5px;color:var(--muted);">
        <label>Ambient dim <em>D</em> = <strong id="lrDVal" style="color:var(--ink);font-family:var(--mono);">384</strong> <input type="range" id="lrD" min="32" max="768" step="32" value="384" style="width:104px;vertical-align:middle;margin-left:6px;"></label>
        <label>Core rank <em>r</em> = <strong id="lrRVal" style="color:var(--ink);font-family:var(--mono);">16</strong> <input type="range" id="lrR" min="2" max="64" step="2" value="16" style="width:104px;vertical-align:middle;margin-left:6px;"></label>
        <label>Core variance = <strong id="lrVVal" style="color:var(--ink);font-family:var(--mono);">96%</strong> <input type="range" id="lrV" min="10" max="99" step="1" value="96" style="width:104px;vertical-align:middle;margin-left:6px;"></label>
      </div>

      <div class="ap-grid" style="display:grid;grid-template-columns:1.7fr 1fr;gap:26px;align-items:center;">
        <svg id="lrSvg" viewBox="0 0 580 215" style="width:100%;height:auto;display:block;"></svg>
        <div id="lrStats" style="padding:10px 0 10px 18px;border-left:1px solid var(--line);font-size:13px;line-height:1.6;"></div>
      </div>

      <div class="fig-takeaway" id="lrTakeaway"></div>
    </div>
  `;

  const dEl = container.querySelector('#lrD');
  const rEl = container.querySelector('#lrR');
  const vEl = container.querySelector('#lrV');
  const anisoBtn = container.querySelector('#lrAnisoBtn');
  const wBtn = container.querySelector('#lrWhitenBtn');
  const svg = container.querySelector('#lrSvg');
  const stats = container.querySelector('#lrStats');
  const takeawayEl = container.querySelector('#lrTakeaway');
  let whiten = false;

  function gauss(st) {
    st.s = (st.s * 1664525 + 1013904223) >>> 0;
    const u1 = Math.max(1e-7, st.s / 4294967296);
    st.s = (st.s * 1664525 + 1013904223) >>> 0;
    const u2 = st.s / 4294967296;
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  function update() {
    const D = Number(dEl.value);
    const r = Math.min(D - 1, Number(rEl.value));
    const cv = Number(vEl.value) / 100;
    container.querySelector('#lrDVal').textContent = D;
    container.querySelector('#lrRVal').textContent = r;
    container.querySelector('#lrVVal').textContent = Math.round(cv * 100) + '%';

    const sigCore = whiten ? 1 / D : cv / r;
    const sigNoise = whiten ? 1 / D : (1 - cv) / Math.max(1, D - r);
    const rng = { s: 421337 };
    const nDraws = 450;
    const aucs = [];
    let clean = 0;

    for (let i = 0; i < nDraws; i++) {
      let maxG = 0,
        coreSq = 0;
      for (let j = 0; j < r; j++) {
        const g = gauss(rng);
        coreSq += g * g;
        if (Math.abs(g) > maxG) maxG = Math.abs(g);
      }
      const k = Math.max(1, D - r);
      const z = gauss(rng);
      const noiseSq = Math.max(0.1, k * Math.pow(1 - 2 / (9 * k) + z * Math.sqrt(2 / (9 * k)), 3));
      const tot = sigCore * coreSq + sigNoise * noiseSq;
      const bestR = Math.sqrt((sigCore * maxG * maxG) / Math.max(1e-9, tot));
      const snr = (bestR / Math.sqrt(Math.max(1e-4, 1 - bestR * bestR))) * 1.15;
      const erf = Math.tanh(0.79788456 * (snr + 0.044715 * snr * snr * snr));
      const auc = 0.5 + 0.5 * erf;
      aucs.push(auc);
      if (auc >= 0.65) clean++;
    }

    const pct = (100 * clean) / nDraws;
    const mean = aucs.reduce((a, b) => a + b, 0) / nDraws;
    const nBins = 20;
    const bins = new Array(nBins).fill(0);
    aucs.forEach((a) => bins[Math.min(nBins - 1, Math.max(0, Math.floor(((a - 0.5) / 0.5) * nBins)))]++);
    const maxB = Math.max(1, ...bins);

    const W = 580,
      H = 215,
      padL = 36,
      padR = 14,
      padT = 16,
      padB = 34;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (v) => padL + ((v - 0.5) / 0.5) * pW;
    const x65 = xOf(0.65);

    let s = `<line x1="${x65}" y1="${padT}" x2="${x65}" y2="${H - padB}" stroke="var(--warm)" stroke-width="1.5" stroke-dasharray="4,3"/>`;
    s += `<text x="${x65 + 6}" y="${padT + 12}" font-size="10.2" fill="var(--warm)" font-weight="600">Clean pole threshold (0.65)</text>`;

    const bw = pW / nBins;
    bins.forEach((cnt, i) => {
      const bh = (cnt / maxB) * (pH - 14);
      const mid = 0.5 + (i + 0.5) * (0.5 / nBins);
      const col = mid >= 0.65 ? (whiten ? 'var(--warm)' : 'var(--accent)') : 'var(--line-strong)';
      s += `<rect x="${padL + i * bw + 1.5}" y="${H - padB - bh}" width="${Math.max(2, bw - 3)}" height="${bh}" rx="2.5" fill="${col}"/>`;
    });
    s += `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--line-strong)" stroke-width="1.2"/>`;
    [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach((t) => {
      s += `<text x="${xOf(t)}" y="${H - padB + 16}" font-size="10.5" text-anchor="middle" fill="var(--muted)">${t.toFixed(1)}</text>`;
    });
    s += `<text x="${padL + pW / 2}" y="${H - 4}" font-size="10.8" text-anchor="middle" fill="var(--muted)">Best physical-pole ROC AUC of an arbitrary random unit vector</text>`;
    svg.innerHTML = s;

    stats.innerHTML = `
      <div style="font-size:10.5px;color:var(--muted);text-transform:uppercase;letter-spacing:0.07em;font-weight:600;">Random-axis clean rate</div>
      <div style="font-size:30px;font-weight:600;color:${pct > 50 ? 'var(--ink)' : 'var(--warm)'};letter-spacing:-0.02em;margin:2px 0;">${pct.toFixed(1)}%</div>
      <div style="font-size:12.5px;color:var(--muted);">Mean random-axis AUC: <span class="num">${mean.toFixed(3)}</span></div>
      <div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--line);font-size:12px;color:var(--muted);">
        <strong style="color:var(--ink);">Split-half confirmation (&tau;=0.70):</strong><br/>
        LeJEPA: <span class="num">78.9%</span> native (<span class="num">84.8%</span> Haar) &rarr; <span class="num">0.0%</span> whitened<br/>
        Zoobot-S: <span class="num">98.4%</span> native &rarr; <span class="num">0.0%</span> whitened<br/>
        <span style="font-size:11px;">Core/tail variance SNR &Gamma; = <span class="num">38.9</span> &middot; Intra-core PR<sub>16</sub> = <span class="num">6.69</span></span>
      </div>
    `;

    takeawayEl.innerHTML = whiten
      ? `After whitening all <strong>${D} axes</strong> to equal variance, only <strong>${pct.toFixed(1)}%</strong> of random directions look clean &mdash; linear probes still work, while individual axes drown in tail dimensions.`
      : `With <strong>${Math.round(cv * 100)}%</strong> of variance concentrated in <strong>${r} of ${D} dimensions</strong>, <strong>${pct.toFixed(1)}%</strong> of completely random directions automatically act as clean physical detectors.`;
  }

  function setWhiten(val) {
    whiten = Boolean(val);
    anisoBtn.classList.toggle('active', !whiten);
    wBtn.classList.toggle('active', whiten);
    update();
  }

  [dEl, rEl, vEl].forEach((el) => el.addEventListener('input', update));
  anisoBtn.addEventListener('click', () => setWhiten(false));
  wBtn.addEventListener('click', () => setWhiten(true));

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target !== 'toy') return;
    if (action === 'mode') setWhiten(arg === 'whiten');
  });

  update();
}
