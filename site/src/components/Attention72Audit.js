/**
 * Complete 72-Head Attention & Darcet et al. ("Vision Transformers Need Registers")
 * High-Norm Outlier Token Audit across all 12 blocks x 6 heads of True LeJEPA vs. MoCo-v3.
 */

export function mountAttention72(container, deepData) {
  if (!container || !deepData || !deepData.attention_72_heads) return;

  let modelKey = 'lejepa';
  const aData = deepData.attention_72_heads;

  container.innerHTML = `
    <div class="ic-head">
      <div>
        <div class="ic-title">All 72 Attention Heads &amp; Darcet Register-Token Audit (LeJEPA vs. MoCo-v3)</div>
        <p class="ic-sub">
          Inspect central-galaxy attention mass across every single block (0–11) and head (0–5), alongside the <strong>Darcet et al.</strong> high-norm outlier token ratio (<code>max / median ||t_i||_2</code>) testing whether galaxy ViTs form empty-sky register sinks.
        </p>
      </div>
      <div class="ic-controls">
        <button class="pill-btn active" data-amod="lejepa">True LeJEPA (72 heads)</button>
        <button class="pill-btn" data-amod="moco">MoCo-v3 (72 heads)</button>
      </div>
    </div>
    <div style="display:grid;grid-template-columns:1.15fr 0.85fr;gap:20px;align-items:start;">
      <div>
        <div style="font-size:12.5px;font-weight:700;margin-bottom:6px;">Central 8&times;8 Galaxy Attention Mass (Base Rate = 25%)</div>
        <div id="a72Grid"></div>
      </div>
      <div>
        <div style="font-size:12.5px;font-weight:700;margin-bottom:6px;">Darcet High-Norm Outlier Ratio (<code>max / median</code> token norm)</div>
        <svg id="a72NormSvg" viewBox="0 0 380 265" style="width:100%;height:auto;display:block;"></svg>
        <div id="a72Summary" style="font-size:12.5px;color:var(--ink-soft);margin-top:8px;line-height:1.5;"></div>
      </div>
    </div>
  `;

  const gridEl = container.querySelector('#a72Grid');
  const svgEl = container.querySelector('#a72NormSvg');
  const sumEl = container.querySelector('#a72Summary');

  function render() {
    const m = aData[modelKey];
    let h = `<table class="clean-table" style="font-size:11.5px;margin:0;"><thead><tr><th>Block</th>${[0, 1, 2, 3, 4, 5].map((i) => `<th style="text-align:center;">H${i}</th>`).join('')}</tr></thead><tbody>`;
    m.head_central_mass.forEach((row, bi) => {
      h += `<tr><td><strong>b${bi}</strong></td>`;
      row.forEach((v, hi) => {
        const pct = Math.round(v * 100);
        const intensity = Math.min(1, Math.max(0, (v - 0.15) / 0.85));
        const bg = `rgba(29, 91, 140, ${(0.07 + 0.72 * intensity).toFixed(2)})`;
        const col = intensity > 0.52 ? '#fff' : 'var(--ink)';
        const ent = m.head_entropy[bi][hi];
        h += `<td style="background:${bg};color:${col};text-align:center;font-family:var(--mono);padding:5px 6px;" title="Block ${bi} Head ${hi}: ${pct}% central mass, entropy=${ent}">${pct}%</td>`;
      });
      h += `</tr>`;
    });
    h += `</tbody></table>`;
    gridEl.innerHTML = h;

    // Render Darcet norm ratio curves (LeJEPA vs MoCo-v3 together!)
    const leR = aData.lejepa.darcet_max_over_median_norm;
    const moR = aData.moco.darcet_max_over_median_norm;
    const maxY = Math.max(4, ...leR, ...moR) * 1.12;
    const W = 380,
      H = 265,
      padL = 42,
      padR = 14,
      padT = 18,
      padB = 34;
    const pW = W - padL - padR,
      pH = H - padT - padB;
    const xOf = (b) => padL + (b / 11) * pW;
    const yOf = (v) => padT + (1 - v / maxY) * pH;
    let s = '';
    [1, Math.round(maxY / 2), Math.round(maxY)].forEach((v) => {
      s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--border)" stroke-dasharray="3,3"/>`;
      s += `<text x="${padL - 6}" y="${yOf(v) + 4}" font-size="10.5" text-anchor="end" fill="var(--muted)">${v}&times;</text>`;
    });
    const mkP = (arr) => arr.map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
    s += `<path d="${mkP(leR)}" fill="none" stroke="var(--accent)" stroke-width="2.8"/>`;
    s += `<path d="${mkP(moR)}" fill="none" stroke="var(--green)" stroke-width="2.4" stroke-dasharray="5,3"/>`;
    leR.forEach((v, i) => (s += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="3.4" fill="var(--accent)"><title>LeJEPA b${i}: ${v}x</title></circle>`));
    moR.forEach((v, i) => (s += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="3.2" fill="var(--green)"><title>MoCo-v3 b${i}: ${v}x</title></circle>`));
    [0, 3, 6, 9, 11].forEach((b) => (s += `<text x="${xOf(b)}" y="${H - padB + 15}" font-size="10.5" text-anchor="middle" fill="var(--muted)">b${b}</text>`));
    s += `<text x="${padL + pW / 2}" y="${H - 4}" font-size="10.5" text-anchor="middle" fill="var(--ink-soft)">Blue = True LeJEPA · Green dashed = MoCo-v3</text>`;
    svgEl.innerHTML = s;

    const leSky = (aData.lejepa.darcet_sky_outlier_frac[10] * 100).toFixed(2);
    const moSky = (aData.moco.darcet_sky_outlier_frac[10] * 100).toFixed(2);
    sumEl.innerHTML = `At <code>b10</code>, max/median token norm is <code>${leR[10]}&times;</code> in True LeJEPA (<code>${leSky}%</code> sky outliers) vs. <code>${moR[10]}&times;</code> in MoCo-v3 (<code>${moSky}%</code> sky outliers).`;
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
