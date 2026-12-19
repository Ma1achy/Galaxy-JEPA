/**
 * Visual SVG 72-Head Attention Heatmap & Darcet Register-Token Audit (zero HTML tables!).
 */

export function mountAttention72(container, deepData) {
  if (!container || !deepData || !deepData.attention_72_heads) return;

  let modelKey = 'lejepa';
  const aData = deepData.attention_72_heads;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">All 72 Attention Heads &amp; Darcet Register-Token Audit</h3>
          <p class="fig-sub">
            Central 8&times;8 galaxy attention mass across all 12 blocks &times; 6 heads (base area = 25%), paired with the <strong>Darcet et al.</strong> high-norm outlier token profile testing for empty-sky register sinks.
          </p>
        </div>
        <div class="seg-group">
          <button class="seg-btn active" data-amod="lejepa">True LeJEPA</button>
          <button class="seg-btn" data-amod="moco">MoCo-v3</button>
        </div>
      </div>

      <div class="stage-panel" style="display:grid;grid-template-columns:1.1fr 0.9fr;gap:24px;align-items:center;">
        <div>
          <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">
            <strong style="font-size:12.5px;color:var(--ink);">12 Blocks &times; 6 Heads Central Attention</strong>
            <span id="a72Hover" style="font-size:11.5px;font-family:var(--mono);color:var(--muted);">Hover any head</span>
          </div>
          <svg id="a72HeatSvg" viewBox="0 0 380 340" style="width:100%;height:auto;display:block;"></svg>
        </div>
        <div>
          <strong style="font-size:12.5px;color:var(--ink);display:block;margin-bottom:8px;">Darcet Max / Median Token Norm Ratio</strong>
          <svg id="a72NormSvg" viewBox="0 0 380 265" style="width:100%;height:auto;display:block;"></svg>
          <div id="a72Summary" style="font-size:12.5px;color:var(--muted);margin-top:10px;line-height:1.55;"></div>
        </div>
      </div>
    </div>
  `;

  const heatSvg = container.querySelector('#a72HeatSvg');
  const hoverEl = container.querySelector('#a72Hover');
  const normSvg = container.querySelector('#a72NormSvg');
  const sumEl = container.querySelector('#a72Summary');

  function render() {
    const m = aData[modelKey];
    const cw = 48,
      ch = 24,
      ox = 52,
      oy = 26;
    let hs = '';
    [0, 1, 2, 3, 4, 5].forEach((hi) => {
      hs += `<text x="${ox + hi * cw + cw / 2}" y="16" font-size="11" text-anchor="middle" fill="var(--muted)" font-weight="600">H${hi}</text>`;
    });
    m.head_central_mass.forEach((row, bi) => {
      hs += `<text x="${ox - 10}" y="${oy + bi * ch + 16}" font-size="11" text-anchor="end" fill="var(--ink)" font-weight="500">b${bi}</text>`;
      row.forEach((v, hi) => {
        const pct = Math.round(v * 100);
        const norm = Math.min(1, Math.max(0, (v - 0.18) / 0.82));
        const fill = `rgba(30, 77, 123, ${(0.08 + 0.84 * norm).toFixed(2)})`;
        const col = norm > 0.52 ? '#fff' : 'var(--ink)';
        const ent = m.head_entropy[bi][hi];
        const x = ox + hi * cw,
          y = oy + bi * ch;
        hs += `<g class="a72-cell" data-b="${bi}" data-h="${hi}" data-pct="${pct}" data-ent="${ent}" style="cursor:pointer;">
          <rect x="${x + 2}" y="${y + 2}" width="${cw - 4}" height="${ch - 4}" rx="4" fill="${fill}"/>
          <text x="${x + cw / 2}" y="${y + 16}" font-size="10.5" text-anchor="middle" fill="${col}" font-family="JetBrains Mono, monospace">${pct}%</text>
        </g>`;
      });
    });
    heatSvg.innerHTML = hs;
    heatSvg.querySelectorAll('.a72-cell').forEach((g) => {
      g.addEventListener('mouseenter', () => {
        hoverEl.textContent = `Block ${g.dataset.b} · Head ${g.dataset.h}: ${g.dataset.pct}% galaxy mass · H=${g.dataset.ent}`;
      });
    });

    // Darcet norm ratio curves
    const leR = aData.lejepa.darcet_max_over_median_norm;
    const moR = aData.moco.darcet_max_over_median_norm;
    const maxY = Math.max(3.5, ...leR, ...moR) * 1.15;
    const W = 380,
      H = 265,
      padL = 42,
      padR = 16,
      padT = 18,
      padB = 34;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (b) => padL + (b / 11) * pW;
    const yOf = (v) => padT + (1 - v / maxY) * pH;
    let s = '';
    const step = maxY > 8 ? 3 : 1;
    for (let v = step; v <= Math.floor(maxY); v += step) {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--line-strong)" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 6}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v}&times;</text>`;
    }
    const mkP = (arr) => arr.map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
    s += `<path d="${mkP(leR)}" fill="none" stroke="var(--accent)" stroke-width="2.8"/>`;
    s += `<path d="${mkP(moR)}" fill="none" stroke="var(--emerald)" stroke-width="2.4" stroke-dasharray="5,3"/>`;
    leR.forEach((v, i) => (s += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="3.4" fill="var(--accent)"/>`));
    moR.forEach((v, i) => (s += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="3.2" fill="var(--emerald)"/>`));
    [0, 3, 6, 9, 11].forEach((b) => (s += `<text x="${xOf(b)}" y="${H - padB + 16}" font-size="10.5" text-anchor="middle" fill="var(--muted)">b${b}</text>`));
    s += `<text x="${padL + pW / 2}" y="${H - 4}" font-size="10.5" text-anchor="middle" fill="var(--muted)">Blue: True LeJEPA &middot; Emerald dashed: MoCo-v3</text>`;
    normSvg.innerHTML = s;

    sumEl.innerHTML = `Unlike DINOv2 (which develops 10–50&times; outlier register sinks on background patches), <strong>True LeJEPA stays flat at ${leR[10]}&times;</strong> with <strong>0.0% sky outliers</strong> at Block 10 (vs. ${moR[10]}&times; in MoCo-v3).`;
  }

  container.querySelectorAll('[data-amod]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-amod]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      modelKey = btn.dataset.amod;
      render();
    });
  });

  render();
}
