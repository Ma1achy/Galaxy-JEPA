/**
 * Interactive 16-D Platonic Subspace Explorer:
 *  - Tab 1: Rotatable 3D Galaxy Manifold & Pure Physical Axis Trajectories (drag to spin!)
 *  - Tab 2: Subspace Rank Sweep (k = 1 -> 384) showing Procrustes peak at k=12-16 vs Ridge
 *  - Tab 3: 9x9 Plato's Key Cross-Model Alignment Matrix (Linear CKA & Zero-Shot Transfer)
 */

export function mountSubspaceExplorer(container, coreData) {
  if (!container || !coreData) return;

  container.innerHTML = `
    <div class="ic-head">
      <div>
        <div class="ic-title">The 16-Dimensional Platonic Galaxy Subspace</div>
        <p class="ic-sub">
          Switch between the rotatable 3D morphology manifold, the Procrustes rank sweep (peaking at <em>k</em> = 12–16), and the 9-model cross-architecture alignment matrix.
        </p>
      </div>
      <div class="ic-controls">
        <button class="pill-btn active" data-tab="3d">3D Manifold</button>
        <button class="pill-btn" data-tab="rank">Rank Sweep</button>
        <button class="pill-btn" data-tab="matrix">9&times;9 Plato's Key</button>
      </div>
    </div>
    <div id="subTab3d">
      <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:10px;font-size:12.5px;">
        <span>Drag to rotate 3D cloud &middot; Colour by:</span>
        <select id="m3dCol" class="clean-select">
          <option value="smooth">Smooth vs Featured</option>
          <option value="edge_on">Edge-On Disc</option>
          <option value="spiral">Spiral Arms</option>
          <option value="round">Completely Round</option>
        </select>
        <button id="m3dReset" class="pill-btn" style="padding:4px 10px;">Reset View</button>
      </div>
      <canvas id="m3dCanvas" width="960" height="400" style="width:100%;height:auto;border-radius:10px;background:var(--surface-alt);cursor:grab;display:block;"></canvas>
      <div id="m3dLegend" style="display:flex;flex-wrap:wrap;gap:12px;margin-top:10px;font-size:12px;color:var(--ink-soft);"></div>
    </div>
    <div id="subTabRank" style="display:none;">
      <div style="display:flex;gap:10px;align-items:center;margin-bottom:10px;font-size:12.5px;">
        <span>Transfer pair:</span>
        <select id="rkPair" class="clean-select"></select>
      </div>
      <svg id="rkSvg" viewBox="0 0 880 290" style="width:100%;height:auto;display:block;"></svg>
    </div>
    <div id="subTabMatrix" style="display:none;">
      <div style="display:flex;gap:10px;align-items:center;margin-bottom:12px;font-size:12.5px;">
        <span>Metric:</span>
        <select id="mxMetric" class="clean-select">
          <option value="xfer8">Plato's Key Zero-Shot Label Transfer (8-target AUC)</option>
          <option value="cka">Representational Similarity (Linear CKA)</option>
        </select>
      </div>
      <div id="mxGrid" style="overflow-x:auto;"></div>
    </div>
  `;

  // Tab switching
  const tabs = {
    '3d': container.querySelector('#subTab3d'),
    rank: container.querySelector('#subTabRank'),
    matrix: container.querySelector('#subTabMatrix'),
  };
  container.querySelectorAll('[data-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-tab]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      Object.entries(tabs).forEach(([k, el]) => {
        el.style.display = k === btn.dataset.tab ? 'block' : 'none';
      });
    });
  });

  // --- TAB 1: 3D Manifold ---
  const canvas = container.querySelector('#m3dCanvas');
  const ctx = canvas.getContext('2d');
  const colSel = container.querySelector('#m3dCol');
  const legEl = container.querySelector('#m3dLegend');
  const s3d = coreData.shapes3d;
  if (s3d) {
    let yaw = -0.72,
      pitch = 0.38,
      dragging = false,
      lx = 0,
      ly = 0;
    const palette = {
      edge_on: '#8c3b0c',
      spiral: '#1d5b8c',
      bar: '#3b6fd4',
      smooth: '#23744b',
      round: '#8b5fbf',
      dust_lane: '#c86d3b',
      bulge_pure: '#9e4722',
      winding_pure: '#17857c',
    };
    const project = (x, y, z) => {
      const cy = Math.cos(yaw),
        sy = Math.sin(yaw),
        cp = Math.cos(pitch),
        sp = Math.sin(pitch);
      const x1 = x * cy - z * sy;
      const z1 = x * sy + z * cy;
      const y2 = y * cp - z1 * sp;
      const z2 = y * sp + z1 * cp;
      const scale = 290 / (4.4 + z2);
      return [canvas.width / 2 + x1 * scale, canvas.height / 2 - y2 * scale, z2];
    };
    function draw3D() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const ck = colSel.value;
      const pts = s3d.cloud.map((p) => {
        const [px, py, pz] = project(p.x, p.y, p.z);
        return { px, py, pz, v: p[ck] ?? 0.5 };
      });
      pts.sort((a, b) => b.pz - a.pz);
      for (const p of pts) {
        const r = Math.round(48 + p.v * 182);
        const g = Math.round(118 - p.v * 50);
        const b = Math.round(205 - p.v * 165);
        ctx.fillStyle = `rgba(${r},${g},${b},0.34)`;
        ctx.beginPath();
        ctx.arc(p.px, p.py, 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
      const leg = [];
      Object.entries(s3d.curves).forEach(([k, info]) => {
        const col = palette[k] || '#333';
        const pp = info.pts_3d.map(([x, y, z]) => project(x, y, z));
        ctx.strokeStyle = col;
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        pp.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
        ctx.stroke();
        const end = pp[pp.length - 1];
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(end[0], end[1], 5.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = 'bold 12px -apple-system, sans-serif';
        ctx.fillText(info.label.split('(')[0].trim(), end[0] + 8, end[1] + 4);
        leg.push(`<span><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${col};margin-right:4px;"></span>${info.label} (straightness=${info.straightness})</span>`);
      });
      legEl.innerHTML = leg.join('');
    }
    canvas.addEventListener('mousedown', (e) => {
      dragging = true;
      lx = e.clientX;
      ly = e.clientY;
      canvas.style.cursor = 'grabbing';
    });
    window.addEventListener('mouseup', () => {
      dragging = false;
      canvas.style.cursor = 'grab';
    });
    window.addEventListener('mousemove', (e) => {
      if (!dragging) return;
      yaw += (e.clientX - lx) * 0.008;
      pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - ly) * 0.008));
      lx = e.clientX;
      ly = e.clientY;
      draw3D();
    });
    colSel.addEventListener('change', draw3D);
    container.querySelector('#m3dReset').addEventListener('click', () => {
      yaw = -0.72;
      pitch = 0.38;
      draw3D();
    });
    draw3D();
  }

  // --- TAB 2: Rank Sweep ---
  const rkSel = container.querySelector('#rkPair');
  const rkSvg = container.querySelector('#rkSvg');
  if (coreData.phase9_sweep) {
    Object.keys(coreData.phase9_sweep).forEach((k) => {
      const opt = document.createElement('option');
      opt.value = k;
      opt.textContent = k.replace('_to_', ' → ');
      rkSel.appendChild(opt);
    });
    function drawRank() {
      const sw = coreData.phase9_sweep[rkSel.value];
      if (!sw) return;
      const ks = sw.ranks;
      const proc = sw.procrustes_auc;
      const ridge = sw.ridge_auc;
      const W = 880,
        H = 290,
        padL = 56,
        padR = 24,
        padT = 20,
        padB = 40;
      const pW = W - padL - padR,
        pH = H - padT - padB;
      const xOf = (k) => padL + (Math.log2(k) / Math.log2(384)) * pW;
      const yOf = (v) => padT + (1 - (v - 0.55) / 0.4) * pH;
      let s = '';
      // Highlight k=12..16 sweet spot
      s += `<rect x="${xOf(12)}" y="${padT}" width="${xOf(16) - xOf(12)}" height="${pH}" fill="var(--accent-soft)"/>`;
      s += `<text x="${(xOf(12) + xOf(16)) / 2}" y="${padT + 14}" font-size="11" text-anchor="middle" fill="var(--accent)" font-weight="700">k=12–16</text>`;
      [0.6, 0.7, 0.8, 0.9].forEach((v) => {
        s += `<line x1="${padL}" y1="${yOf(v)}" x2="${W - padR}" y2="${yOf(v)}" stroke="var(--border)" stroke-dasharray="3,3"/>`;
        s += `<text x="${padL - 8}" y="${yOf(v) + 4}" font-size="11" text-anchor="end" fill="var(--muted)">${v.toFixed(2)}</text>`;
      });
      const mkPath = (vals) => vals.map((v, i) => `${i === 0 ? 'M' : 'L'}${xOf(ks[i]).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
      s += `<path d="${mkPath(proc)}" fill="none" stroke="var(--accent)" stroke-width="3"/>`;
      if (ridge) s += `<path d="${mkPath(ridge)}" fill="none" stroke="var(--warm)" stroke-width="2.2" stroke-dasharray="6,4"/>`;
      ks.forEach((k, i) => {
        s += `<circle cx="${xOf(k)}" cy="${yOf(proc[i])}" r="4" fill="var(--accent)"><title>k=${k}: Procrustes AUC=${proc[i].toFixed(4)}</title></circle>`;
      });
      [1, 2, 4, 8, 16, 32, 64, 128, 384].forEach((k) => {
        s += `<text x="${xOf(k)}" y="${H - padB + 18}" font-size="11" text-anchor="middle" fill="var(--muted)">${k}</text>`;
      });
      s += `<text x="${padL + pW / 2}" y="${H - 6}" font-size="11.5" text-anchor="middle" fill="var(--ink-soft)">PCA Subspace Rank k (log scale) · Solid = Orthogonal Procrustes, Dashed = Ridge</text>`;
      rkSvg.innerHTML = s;
    }
    rkSel.addEventListener('change', drawRank);
    drawRank();
  }

  // --- TAB 3: 9x9 Plato's Key Matrix ---
  const mxSel = container.querySelector('#mxMetric');
  const mxGrid = container.querySelector('#mxGrid');
  const p7 = coreData.phase7;
  if (p7) {
    const nice = {
      c4_lejepa_d4: 'True LeJEPA',
      c2_moco_d4: 'MoCo-v3',
      b1_beta0: 'No-SIGReg',
      c1_ijepa_d4: 'I-JEPA',
      c3_mae_d4: 'MAE',
      zoobot_convnext_small: 'Zoobot-S',
      zoobot_eva02_base: 'Zoobot-EVA',
      dinov2_vits14: 'DINOv2-S',
      astroclip_image: 'AstroCLIP',
    };
    function drawMatrix() {
      const m = p7[mxSel.value];
      const mods = p7.models;
      let html = `<table class="clean-table" style="font-size:12px;"><thead><tr><th>Source &darr; / Target &rarr;</th>${mods.map((x) => `<th>${nice[x] || x}</th>`).join('')}</tr></thead><tbody>`;
      mods.forEach((r) => {
        html += `<tr><td><strong>${nice[r] || r}</strong></td>`;
        mods.forEach((c) => {
          const v = m[r]?.[c];
          const num = typeof v === 'number' ? v : 0;
          const intensity = mxSel.value === 'cka' ? Math.min(1, num / 0.85) : Math.max(0, Math.min(1, (num - 0.65) / 0.28));
          const bg = r === c ? 'var(--surface-alt)' : `rgba(29, 91, 140, ${(0.08 + 0.55 * intensity).toFixed(2)})`;
          const col = intensity > 0.55 && r !== c ? '#fff' : 'var(--ink)';
          html += `<td style="background:${bg};color:${col};text-align:center;font-family:var(--mono);font-size:11.5px;">${typeof v === 'number' ? v.toFixed(3) : '—'}</td>`;
        });
        html += `</tr>`;
      });
      html += `</tbody></table>`;
      mxGrid.innerHTML = html;
    }
    mxSel.addEventListener('change', drawMatrix);
    drawMatrix();
  }
}
