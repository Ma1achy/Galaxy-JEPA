/**
 * All-9-Model Native Manifold & Direction-Shape Studio.
 * Explores EVERY model's OWN native representation geometry (not projected into a shared consensus space!):
 *  - Smooth 60fps cubic-eased morphing across all 9 models on the EXACT SAME 520 held-out SDSS galaxies
 *  - Optional Side-by-Side Split Compare Mode (spin 2 models simultaneously with synced 3D/2D camera!)
 *  - 8 physical & morphological trajectory curves in native space + click/hover spotlighting
 *  - Visual Straightness & Linear-vs-Quadratic R² bars + SVG 8x8 Direction Cosine Entanglement Heatmap
 */

export function mountAll9ManifoldsStudio(container, m9Data) {
  if (!container || !m9Data || !m9Data.models) return;

  const modelKeys = Object.keys(m9Data.models);
  let activeModel = 'c4_lejepa_d4';
  let compareModel = 'zoobot_convnext_small';
  let splitMode = false;
  let view2D = false;
  let colorAttr = 'f'; // f=featured, i=inclination, b=bar, w=winding, s=size, m=brightness
  let spotlightAxis = null;

  // Camera state
  let yaw = -0.68;
  let pitch = 0.36;
  let dragging = false;
  let lx = 0;
  let ly = 0;

  // Morph animation state for primary canvas
  let curCloud = m9Data.models[activeModel].cloud_3d.map((p) => [...p]);
  let fromCloud = curCloud.map((p) => [...p]);
  let toCloud = curCloud.map((p) => [...p]);

  let curAxes = JSON.parse(JSON.stringify(m9Data.models[activeModel].axes));
  let fromAxes = JSON.parse(JSON.stringify(curAxes));
  let toAxes = JSON.parse(JSON.stringify(curAxes));
  let animStart = 0;
  const ANIM_MS = 520;

  const families = [
    ['SSL ViT', ['c4_lejepa_d4', 'c2_moco_d4', 'b1_beta0', 'c1_ijepa_d4', 'c3_mae_d4']],
    ['Supervised Astro', ['zoobot_convnext_small', 'zoobot_convnext_nano', 'zoobot_maxvit_small']],
    ['Natural Image', ['dinov2_vits14']],
  ];

  const colorOpts = [
    ['f', 'Featured Disc'],
    ['i', 'Inclination'],
    ['b', 'Central Bar'],
    ['w', 'Spiral Winding'],
    ['s', 'Angular Size'],
    ['m', 'Brightness'],
  ];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Native Manifolds &amp; Direction Shapes Across All Nine Models</h3>
          <p class="fig-sub">
            Click any model below to morph the same 520 held-out SDSS galaxies into that model's <strong>own native embedding space</strong>. Drag the canvas to orbit in 3D, hover any physical direction on the right to spotlight its trajectory, or enable <strong>Split Compare</strong> to inspect two models side-by-side.
          </p>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <div class="seg-group">
            <button class="seg-btn active" data-vmode="3d">3D Orbit</button>
            <button class="seg-btn" data-vmode="2d">2D Plane</button>
          </div>
          <div class="seg-group">
            <button class="seg-btn active" data-smode="single">Single View</button>
            <button class="seg-btn" data-smode="split">Split Compare</button>
          </div>
        </div>
      </div>

      <!-- Guided Scientific Discovery Presets -->
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:8px;font-size:12px;color:var(--muted);">
        <strong style="color:var(--ink);">Guided tours:</strong>
        <button class="chip m9-preset" data-p="default">0. Overview: Reading Native Manifolds</button>
        <button class="chip m9-preset" data-p="mae">1. Why MAE folds morphology (LeJEPA vs MAE)</button>
        <button class="chip m9-preset" data-p="zoobot">2. What supervision straightens: Bars &amp; Winding (LeJEPA vs Zoobot)</button>
        <button class="chip m9-preset" data-p="dino">3. Astronomy vs Natural Images (LeJEPA vs DINOv2)</button>
      </div>
      <div id="m9TourNote" style="margin-bottom:12px;padding:10px 14px;border-radius:8px;background:var(--accent-bg);border-left:3px solid var(--accent);font-size:12.5px;line-height:1.55;color:var(--ink-body);">
        <strong>How to read this 3D manifold:</strong> Each dot is one of 520 real held-out SDSS galaxies projected onto the selected encoder's top 3 native principal axes (<code>PC1, PC2, PC3</code>). Thick coloured curves connect 7 quantile centroids along each physical property — when <strong>Straightness</strong> (<code>||c₇&minus;c₁|| / &Sigma;||&Delta;c||</code>, right panel) approaches <code>1.0</code>, the network encodes that property as a clean 1-D ruler; when it drops below <code>0.5</code>, the property curves or folds inside a sub-population.
      </div>

      <!-- 9-Model Family Switcher -->
      <div id="m9ModelBar" style="display:flex;flex-wrap:wrap;gap:12px 20px;align-items:center;padding:12px 16px;background:var(--stage);border-radius:10px;margin-bottom:14px;"></div>

      <!-- Optional Split-Compare secondary model selector -->
      <div id="m9CompareBar" style="display:none;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:14px;font-size:12.5px;color:var(--muted);">
        <span>Right-hand comparison model:</span>
        <div id="m9CompareChips" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
      </div>

      <!-- Colour-by bar -->
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:12px;color:var(--muted);">
          <span>Colour galaxies by:</span>
          ${colorOpts.map(([k, lbl]) => `<button class="chip m9-colchip ${k === colorAttr ? 'active' : ''}" data-ck="${k}" style="padding:3px 10px;font-size:11.5px;">${lbl}</button>`).join('')}
        </div>
        <div id="m9GeomBadges" style="font-size:12px;color:var(--muted);font-family:var(--mono);"></div>
      </div>

      <!-- Main Stage: Canvas(es) + Direction Straightness & Cosine Heatmap -->
      <div id="m9MainGrid" style="display:grid;grid-template-columns:1.32fr 0.68fr;gap:20px;align-items:start;">
        <div>
          <div id="m9CanvasWrap" style="display:grid;grid-template-columns:1fr;gap:12px;">
            <div style="position:relative;">
              <div id="m9LeftLabel" style="position:absolute;top:12px;left:14px;font-size:12.5px;font-weight:600;color:var(--ink);pointer-events:none;background:color-mix(in srgb,var(--bg) 82%,transparent);padding:3px 9px;border-radius:6px;"></div>
              <canvas id="m9CanvasA" width="680" height="460" style="width:100%;height:auto;border-radius:12px;background:var(--stage);cursor:grab;display:block;"></canvas>
            </div>
            <div id="m9RightPane" style="display:none;position:relative;">
              <div id="m9RightLabel" style="position:absolute;top:12px;left:14px;font-size:12.5px;font-weight:600;color:var(--ink);pointer-events:none;background:color-mix(in srgb,var(--bg) 82%,transparent);padding:3px 9px;border-radius:6px;"></div>
              <canvas id="m9CanvasB" width="680" height="460" style="width:100%;height:auto;border-radius:12px;background:var(--stage);cursor:grab;display:block;"></canvas>
            </div>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;font-size:11.5px;color:var(--muted);">
            <span>Drag anywhere on canvas to rotate &middot; Click a direction row on the right to lock spotlight</span>
            <button id="m9ResetCam" class="chip" style="padding:3px 10px;font-size:11px;">Reset Camera</button>
          </div>
        </div>

        <!-- Right column: 8 Physical Axis Straightness Bars + 8x8 Native Cosine Heatmap -->
        <div class="stage-panel" style="padding:16px 18px;">
          <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:10px;">
            <strong style="font-size:13px;color:var(--ink);">Direction Straightness &amp; Fit</strong>
            <span style="font-size:11px;color:var(--muted);">1.0 = straight 1D line</span>
          </div>
          <div id="m9AxisBars"></div>

          <div style="margin-top:16px;padding-top:14px;border-top:1px solid var(--line);">
            <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">
              <strong style="font-size:12.5px;color:var(--ink);">8&times;8 Direction Cosine Matrix</strong>
              <span id="m9CosTip" style="font-size:11px;color:var(--muted);font-family:var(--mono);">Hover cell</span>
            </div>
            <svg id="m9CosSvg" viewBox="0 0 260 225" style="width:100%;height:auto;display:block;"></svg>
          </div>
        </div>
      </div>
    </div>
  `;

  const modelBar = container.querySelector('#m9ModelBar');
  const compareBar = container.querySelector('#m9CompareBar');
  const compareChips = container.querySelector('#m9CompareChips');
  const geomBadges = container.querySelector('#m9GeomBadges');
  const canvasWrap = container.querySelector('#m9CanvasWrap');
  const rightPane = container.querySelector('#m9RightPane');
  const leftLbl = container.querySelector('#m9LeftLabel');
  const rightLbl = container.querySelector('#m9RightLabel');
  const canvasA = container.querySelector('#m9CanvasA');
  const canvasB = container.querySelector('#m9CanvasB');
  const axisBarsEl = container.querySelector('#m9AxisBars');
  const cosSvg = container.querySelector('#m9CosSvg');
  const cosTip = container.querySelector('#m9CosTip');

  function renderModelBar() {
    modelBar.innerHTML = families
      .map(
        ([fam, keys]) => `
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:var(--subtle);margin-right:2px;">${fam}</span>
          ${keys
            .map((k) => {
              const m = m9Data.models[k];
              return `<button class="chip m9-mchip ${k === activeModel ? 'active' : ''}" data-mk="${k}">${m.name}</button>`;
            })
            .join('')}
        </div>`
      )
      .join('');
    modelBar.querySelectorAll('.m9-mchip').forEach((btn) => {
      btn.addEventListener('click', () => switchToModel(btn.dataset.mk));
    });

    compareChips.innerHTML = modelKeys
      .map((k) => `<button class="chip m9-cchip ${k === compareModel ? 'active' : ''}" data-cmk="${k}" style="padding:3px 9px;font-size:11.5px;">${m9Data.models[k].name}</button>`)
      .join('');
    compareChips.querySelectorAll('.m9-cchip').forEach((btn) => {
      btn.addEventListener('click', () => {
        compareModel = btn.dataset.cmk;
        renderModelBar();
        drawAll();
      });
    });
  }

  function switchToModel(newKey) {
    if (newKey === activeModel) return;
    activeModel = newKey;
    fromCloud = curCloud.map((p) => [...p]);
    toCloud = m9Data.models[newKey].cloud_3d;
    fromAxes = JSON.parse(JSON.stringify(curAxes));
    toAxes = m9Data.models[newKey].axes;
    animStart = performance.now();
    renderModelBar();
    renderRightSide();
    requestAnimationFrame(stepAnim);
  }

  function stepAnim(now) {
    const t = Math.min(1, (now - animStart) / ANIM_MS);
    // Cubic ease-out
    const e = 1 - Math.pow(1 - t, 3);
    for (let i = 0; i < curCloud.length; i++) {
      curCloud[i][0] = fromCloud[i][0] + (toCloud[i][0] - fromCloud[i][0]) * e;
      curCloud[i][1] = fromCloud[i][1] + (toCloud[i][1] - fromCloud[i][1]) * e;
      curCloud[i][2] = fromCloud[i][2] + (toCloud[i][2] - fromCloud[i][2]) * e;
    }
    Object.keys(toAxes).forEach((ak) => {
      const fa = fromAxes[ak]?.pts_3d || toAxes[ak].pts_3d;
      const ta = toAxes[ak].pts_3d;
      const len = Math.min(fa.length, ta.length);
      curAxes[ak] = { ...toAxes[ak], pts_3d: [] };
      for (let j = 0; j < len; j++) {
        curAxes[ak].pts_3d.push([
          fa[j][0] + (ta[j][0] - fa[j][0]) * e,
          fa[j][1] + (ta[j][1] - fa[j][1]) * e,
          fa[j][2] + (ta[j][2] - fa[j][2]) * e,
        ]);
      }
    });
    drawAll();
    if (t < 1) requestAnimationFrame(stepAnim);
  }

  function projectPoint(x, y, z, w, h) {
    if (view2D) {
      const s = Math.min(w, h) * 0.42;
      return [w / 2 + x * s, h / 2 - y * s, 0];
    }
    const cy = Math.cos(yaw),
      sy = Math.sin(yaw),
      cp = Math.cos(pitch),
      sp = Math.sin(pitch);
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    // Points live in [-1.1, +1.1], so cameraDist = 3.4 guarantees positive depth [2.3..4.5]
    const scale = (Math.min(w, h) * 1.38) / (3.4 + z2);
    return [w / 2 + x1 * scale, h / 2 - y2 * scale, z2];
  }

  function drawSceneOnCanvas(canvas, cloud3d, axesObj) {
    const ctx = canvas.getContext('2d');
    const W = canvas.width,
      H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    // Subtle 3D axes crosshairs through origin
    [
      [[1.05, 0, 0], 'PC1'],
      [[0, 1.05, 0], 'PC2'],
      [[0, 0, 1.05], 'PC3'],
    ].forEach(([[ax, ay, az], lbl]) => {
      if (view2D && lbl === 'PC3') return;
      const [ox, oy] = projectPoint(-ax, -ay, -az, W, H);
      const [ex, ey] = projectPoint(ax, ay, az, W, H);
      ctx.strokeStyle = 'rgba(130, 125, 115, 0.22)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(120, 115, 106, 0.75)';
      ctx.font = '500 11px Inter, -apple-system, sans-serif';
      ctx.fillText(lbl, ex + 5, ey + 4);
    });

    // Depth-sorted 520 galaxies
    const attrs = m9Data.cloud_attrs;
    const pts = cloud3d.map(([x, y, z], idx) => {
      const [px, py, pz] = projectPoint(x, y, z, W, H);
      return { px, py, pz, v: attrs[idx][colorAttr] ?? 0.5 };
    });
    pts.sort((a, b) => b.pz - a.pz);

    const cloudAlpha = spotlightAxis ? 0.17 : 0.42;
    for (const p of pts) {
      // Perceptual cool-slate -> warm-amber ramp
      const r = Math.round(36 + p.v * 188);
      const g = Math.round(102 - p.v * 34);
      const b = Math.round(176 - p.v * 142);
      ctx.fillStyle = `rgba(${r},${g},${b},${cloudAlpha})`;
      ctx.beginPath();
      ctx.arc(p.px, p.py, 3.1, 0, Math.PI * 2);
      ctx.fill();
    }

    // Draw all 8 physical trajectories
    Object.entries(axesObj).forEach(([ak, info]) => {
      const isSpot = spotlightAxis === ak;
      const dimmed = spotlightAxis && !isSpot;
      const pp = info.pts_3d.map(([x, y, z]) => projectPoint(x, y, z, W, H));
      ctx.save();
      ctx.globalAlpha = dimmed ? 0.14 : 1.0;
      ctx.strokeStyle = info.color;
      ctx.lineWidth = isSpot ? 4.6 : 2.8;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      pp.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      ctx.stroke();

      pp.forEach(([px, py], i) => {
        const isEnd = i === pp.length - 1;
        ctx.fillStyle = info.color;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.arc(px, py, isEnd ? (isSpot ? 7 : 5.5) : 3.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      });

      if (!dimmed) {
        const end = pp[pp.length - 1];
        ctx.fillStyle = info.color;
        ctx.font = `${isSpot ? '700 12.5px' : '600 11px'} Inter, -apple-system, sans-serif`;
        const shortName = info.label.split('→')[1]?.trim() || info.label;
        ctx.fillText(shortName, end[0] + 8, end[1] + 4);
      }
      ctx.restore();
    });
  }

  function drawAll() {
    const mA = m9Data.models[activeModel];
    leftLbl.textContent = `${mA.name} · ${mA.desc}`;
    geomBadges.textContent = `D=${mA.dim} · erank=${mA.erank} · TwoNN=${mA.twonn_id} · Top3 PCA=${mA.top3_var_pct}% · straightness=${mA.mean_straightness}`;
    drawSceneOnCanvas(canvasA, curCloud, curAxes);

    if (splitMode) {
      const mB = m9Data.models[compareModel];
      rightLbl.textContent = `${mB.name} · ${mB.desc}`;
      drawSceneOnCanvas(canvasB, mB.cloud_3d, mB.axes);
    }
  }

  function renderRightSide() {
    const m = m9Data.models[activeModel];
    // 1. Straightness & R² visual bars
    axisBarsEl.innerHTML = m9Data.axes_order
      .map(({ key }) => {
        const a = m.axes[key];
        const locked = spotlightAxis === key;
        const pct = Math.round(a.straightness_full * 100);
        return `
        <div class="m9-axrow" data-ak="${key}" style="padding:6px 8px;margin:3px -8px;border-radius:7px;cursor:pointer;background:${locked ? 'var(--surface)' : 'transparent'};border:1px solid ${locked ? 'var(--line-strong)' : 'transparent'};">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px;">
            <span style="display:flex;align-items:center;gap:6px;font-weight:500;color:var(--ink);">
              <span style="width:8px;height:8px;border-radius:50%;background:${a.color};display:inline-block;"></span>
              ${a.label}
            </span>
            <span style="font-family:var(--mono);font-size:11px;color:var(--muted);">str ${a.straightness_full.toFixed(2)} · R² ${a.r2_quad.toFixed(2)}</span>
          </div>
          <div style="height:6px;background:var(--line);border-radius:3px;overflow:hidden;">
            <div style="width:${pct}%;height:100%;background:${a.color};border-radius:3px;"></div>
          </div>
        </div>`;
      })
      .join('');

    axisBarsEl.querySelectorAll('.m9-axrow').forEach((row) => {
      const ak = row.dataset.ak;
      row.addEventListener('mouseenter', () => {
        if (!row.dataset.locked) {
          spotlightAxis = ak;
          drawAll();
        }
      });
      row.addEventListener('mouseleave', () => {
        const lockedEl = axisBarsEl.querySelector('[data-locked="1"]');
        spotlightAxis = lockedEl ? lockedEl.dataset.ak : null;
        drawAll();
      });
      row.addEventListener('click', () => {
        const wasLocked = row.dataset.locked === '1';
        axisBarsEl.querySelectorAll('.m9-axrow').forEach((r) => delete r.dataset.locked);
        if (!wasLocked) {
          row.dataset.locked = '1';
          spotlightAxis = ak;
        } else {
          spotlightAxis = null;
        }
        renderRightSide();
        drawAll();
      });
    });

    // 2. Crisp SVG 8x8 Cosine Entanglement Heatmap
    const shortLbls = ['Feat', 'Incl', 'Bar', 'Bulge', 'Wind', 'Arms', 'Size', 'Flux'];
    const cell = 22;
    const ox = 42,
      oy = 18;
    let s = '';
    shortLbls.forEach((l, i) => {
      s += `<text x="${ox - 5}" y="${oy + i * cell + 15}" font-size="9.5" text-anchor="end" fill="var(--muted)">${l}</text>`;
      s += `<text x="${ox + i * cell + 11}" y="${oy + 8 * cell + 13}" font-size="9" text-anchor="middle" fill="var(--muted)">${l}</text>`;
    });
    m.cos_matrix.forEach((row, r) => {
      row.forEach((val, c) => {
        const mag = Math.min(1, Math.abs(val));
        const fill =
          r === c
            ? 'var(--line)'
            : val >= 0
              ? `rgba(30, 77, 123, ${(0.08 + 0.78 * mag).toFixed(2)})`
              : `rgba(180, 68, 30, ${(0.08 + 0.78 * mag).toFixed(2)})`;
        s += `<rect class="m9-coscell" data-r="${r}" data-c="${c}" data-v="${val}" x="${ox + c * cell + 1}" y="${oy + r * cell + 1}" width="${cell - 2}" height="${cell - 2}" rx="3" fill="${fill}" style="cursor:pointer;"/>`;
      });
    });
    cosSvg.innerHTML = s;
    cosSvg.querySelectorAll('.m9-coscell').forEach((rect) => {
      rect.addEventListener('mouseenter', () => {
        const r = Number(rect.dataset.r),
          c = Number(rect.dataset.c),
          v = Number(rect.dataset.v);
        cosTip.textContent = `${shortLbls[r]} × ${shortLbls[c]}: cos = ${v >= 0 ? '+' : ''}${v.toFixed(2)}`;
      });
    });
  }

  // Orbit drag interactions on BOTH canvases
  [canvasA, canvasB].forEach((cv) => {
    cv.addEventListener('mousedown', (e) => {
      dragging = true;
      lx = e.clientX;
      ly = e.clientY;
      cv.style.cursor = 'grabbing';
    });
  });
  window.addEventListener('mouseup', () => {
    dragging = false;
    canvasA.style.cursor = 'grab';
    canvasB.style.cursor = 'grab';
  });
  window.addEventListener('mousemove', (e) => {
    if (!dragging || view2D) return;
    yaw += (e.clientX - lx) * 0.0085;
    pitch = Math.max(-1.35, Math.min(1.35, pitch + (e.clientY - ly) * 0.0085));
    lx = e.clientX;
    ly = e.clientY;
    drawAll();
  });

  // View mode & Split mode buttons
  container.querySelectorAll('[data-vmode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-vmode]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      view2D = btn.dataset.vmode === '2d';
      drawAll();
    });
  });
  container.querySelectorAll('[data-smode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-smode]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      splitMode = btn.dataset.smode === 'split';
      compareBar.style.display = splitMode ? 'flex' : 'none';
      rightPane.style.display = splitMode ? 'block' : 'none';
      canvasWrap.style.gridTemplateColumns = splitMode ? '1fr 1fr' : '1fr';
      drawAll();
    });
  });
  container.querySelectorAll('.m9-colchip').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('.m9-colchip').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      colorAttr = btn.dataset.ck;
      drawAll();
    });
  });
  container.querySelector('#m9ResetCam').addEventListener('click', () => {
    yaw = -0.68;
    pitch = 0.36;
    spotlightAxis = null;
    renderRightSide();
    drawAll();
  });

  // Guided scientific comparison presets
  const tourNoteEl = container.querySelector('#m9TourNote');
  const PRESET_NOTES = {
    default:
      '<strong>How to read this 3D manifold:</strong> Each dot is one of 520 real held-out SDSS galaxies projected onto the selected encoder\'s top 3 native principal axes (<code>PC1, PC2, PC3</code>). Thick coloured curves connect 7 quantile centroids along each physical property — when <strong>Straightness</strong> (<code>||c₇&minus;c₁|| / &Sigma;||&Delta;c||</code>, right panel) approaches <code>1.0</code>, the network encodes that property as a clean 1-D ruler; when it drops below <code>0.5</code>, the property curves or folds inside a sub-population.',
    mae:
      '<strong>Guided Tour 1 — Why MAE Folds Morphology (Left: True LeJEPA vs. Right: MAE):</strong> In True LeJEPA, <em>Inclination</em> spans a long, straight 1-D spine across the galaxy cloud (straightness <code>0.86</code>). In pixel-reconstructing MAE (right), PC1–PC3 are dominated by background sky brightness and noise variance, crumpling the inclination trajectory into a folded loop!',
    zoobot:
      '<strong>Guided Tour 2 — What Supervision Straightens (Left: True LeJEPA vs. Right: Zoobot ConvNeXt-S):</strong> Self-supervised LeJEPA discovers global disc inclination and bulge prominence as straight lines, but leaves conditional sub-features like <em>Central Bar</em> and <em>Spiral Winding</em> curved inside the face-on disc branch. Supervised Zoobot (trained directly on Galaxy Zoo bar votes) pulls the bar trajectory out into an explicit linear axis!',
    dino:
      '<strong>Guided Tour 3 — Astronomical SSL vs. Terrestrial Natural Images (Left: True LeJEPA vs. Right: DINOv2):</strong> Even though DINOv2 never saw a telescope image during pretraining, its generic shape and curvature detectors still organise galaxies into a continuous manifold — though spiral winding and subtle bulge structure remain compressed compared to domain-native LeJEPA.',
  };

  container.querySelectorAll('.m9-preset').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = btn.dataset.p;
      container.querySelectorAll('.m9-preset').forEach((b) => b.classList.toggle('active', b === btn));
      if (tourNoteEl && PRESET_NOTES[p]) tourNoteEl.innerHTML = PRESET_NOTES[p];
      if (p === 'default') {
        splitMode = false;
        spotlightAxis = null;
        container.querySelectorAll('[data-smode]').forEach((b) => b.classList.toggle('active', b.dataset.smode === 'single'));
        compareBar.style.display = 'none';
        rightPane.style.display = 'none';
        canvasWrap.style.gridTemplateColumns = '1fr';
        renderModelBar();
        renderRightSide();
        drawAll();
        return;
      }
      splitMode = true;
      container.querySelectorAll('[data-smode]').forEach((b) => b.classList.toggle('active', b.dataset.smode === 'split'));
      compareBar.style.display = 'flex';
      rightPane.style.display = 'block';
      canvasWrap.style.gridTemplateColumns = '1fr 1fr';
      if (p === 'mae') {
        compareModel = 'c3_mae_d4';
        spotlightAxis = 'inclination';
        colorAttr = 'i';
      } else if (p === 'zoobot') {
        compareModel = 'zoobot_convnext_small';
        spotlightAxis = 'bar';
        colorAttr = 'b';
      } else if (p === 'dino') {
        compareModel = 'dinov2_vits14';
        spotlightAxis = 'winding';
        colorAttr = 'w';
      }
      container.querySelectorAll('.m9-colchip').forEach((b) => b.classList.toggle('active', b.dataset.ck === colorAttr));
      if (activeModel !== 'c4_lejepa_d4') switchToModel('c4_lejepa_d4');
      renderModelBar();
      renderRightSide();
      drawAll();
    });
  });

  renderModelBar();
  renderRightSide();
  drawAll();
}
