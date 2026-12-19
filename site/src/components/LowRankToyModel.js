/**
 * Interactive Low-Rank Anisotropy Toy Model (Hypothesis H4).
 * Demonstrates live in the browser why ~87–98% of arbitrary rotated axes appear "already clean"
 * when 96% of variance is concentrated inside a 16-D semantic subspace — and why PCA whitening
 * collapses cleanliness to ~1%.
 */

export function mountLowRankToy(container) {
  if (!container) return;

  container.innerHTML = `
    <div class="ic-head">
      <div>
        <div class="ic-title">Why arbitrary directions look "already clean": Interactive Low-Rank Toy Model</div>
        <p class="ic-sub">
          Adjust Ambient Dimension <em>D</em>, Semantic Subspace Rank <em>r</em>, and Core Variance Fraction — then toggle <strong>PCA Whitening</strong> to watch single-axis cleanliness collapse from ~90% to ~1%, reproducing our empirical True LeJEPA &amp; Zoobot results.
        </p>
      </div>
      <div class="ic-controls">
        <label style="font-size:12.5px;">D=<b id="lrDVal">384</b> <input type="range" id="lrD" min="32" max="768" step="32" value="384" style="width:82px;vertical-align:middle;"></label>
        <label style="font-size:12.5px;">r=<b id="lrRVal">16</b> <input type="range" id="lrR" min="2" max="64" step="2" value="16" style="width:82px;vertical-align:middle;"></label>
        <label style="font-size:12.5px;">Core Var=<b id="lrVVal">96%</b> <input type="range" id="lrV" min="10" max="99" step="1" value="96" style="width:82px;vertical-align:middle;"></label>
        <button id="lrWhitenBtn" class="pill-btn">PCA Whiten: OFF</button>
      </div>
    </div>
    <div style="display:grid;grid-template-columns:1.75fr 1fr;gap:20px;align-items:center;">
      <svg id="lrSvg" viewBox="0 0 580 215" style="width:100%;height:auto;"></svg>
      <div id="lrStats" style="background:var(--surface-alt);border:1px solid var(--border);border-radius:10px;padding:14px 16px;font-size:13px;line-height:1.6;"></div>
    </div>
  `;

  const dEl = container.querySelector('#lrD');
  const rEl = container.querySelector('#lrR');
  const vEl = container.querySelector('#lrV');
  const wBtn = container.querySelector('#lrWhitenBtn');
  const svg = container.querySelector('#lrSvg');
  const stats = container.querySelector('#lrStats');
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

    let s = `<rect x="${x65}" y="${padT}" width="${W - padR - x65}" height="${pH}" fill="${whiten ? 'rgba(158,71,34,0.08)' : 'rgba(29,91,140,0.08)'}"/>`;
    s += `<line x1="${x65}" y1="${padT}" x2="${x65}" y2="${H - padB}" stroke="var(--warm)" stroke-width="1.6" stroke-dasharray="4,3"/>`;
    s += `<text x="${x65 + 5}" y="${padT + 12}" font-size="10.5" fill="var(--warm)" font-weight="700">Clean threshold (0.65)</text>`;

    const bw = pW / nBins;
    bins.forEach((cnt, i) => {
      const bh = (cnt / maxB) * (pH - 12);
      const mid = 0.5 + (i + 0.5) * (0.5 / nBins);
      const col = mid >= 0.65 ? (whiten ? 'var(--warm)' : 'var(--accent)') : 'var(--border-strong)';
      s += `<rect x="${padL + i * bw + 1.5}" y="${H - padB - bh}" width="${Math.max(2, bw - 3)}" height="${bh}" rx="2" fill="${col}"/>`;
    });
    s += `<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--ink-soft)" stroke-width="1.2"/>`;
    [0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach((t) => {
      s += `<text x="${xOf(t)}" y="${H - padB + 15}" font-size="10.5" text-anchor="middle" fill="var(--muted)">${t.toFixed(1)}</text>`;
    });
    s += `<text x="${padL + pW / 2}" y="${H - 4}" font-size="11" text-anchor="middle" fill="var(--ink-soft)">Best Semantic Pole AUC of a Haar-Random Direction</text>`;
    svg.innerHTML = s;

    stats.innerHTML = `
      <div style="font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:0.04em;">Simulated Result</div>
      <div style="font-size:26px;font-weight:700;color:${pct > 50 ? 'var(--accent)' : 'var(--warm)'};margin:2px 0;">${pct.toFixed(1)}% <span style="font-size:13px;font-weight:500;color:var(--muted);">clean (&ge;0.65)</span></div>
      <div>Mean random-axis AUC: <code>${mean.toFixed(3)}</code></div>
      <div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border);font-size:12px;color:var(--ink-soft);">
        <strong>Empirical Locked Confirm:</strong><br/>
        True LeJEPA: <code>87.4%</code> native &rarr; <code>0.8%</code> whitened<br/>
        Zoobot-S: <code>98.2%</code> native &rarr; <code>1.5%</code> whitened
      </div>
    `;
  }

  [dEl, rEl, vEl].forEach((el) => el.addEventListener('input', update));
  wBtn.addEventListener('click', () => {
    whiten = !whiten;
    wBtn.textContent = whiten ? 'PCA Whiten: ON' : 'PCA Whiten: OFF';
    wBtn.classList.toggle('active', whiten);
    update();
  });
  update();
}
