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

  // Dynamically group all available models (9 or 18) by family!
  const famMap = new Map();
  modelKeys.forEach((k) => {
    const f = m9Data.models[k]?.family || 'Models';
    if (!famMap.has(f)) famMap.set(f, []);
    famMap.get(f).push(k);
  });
  const families = Array.from(famMap.entries());

  const colorOpts = [
    ['f', 'Featured Disc'],
    ['i', 'Inclination'],
    ['b', 'Central Bar'],
    ['w', 'Spiral Winding'],
    ['s', 'Angular Size'],
    ['m', 'Brightness'],
  ];

  let tourIdx = 0;
  function cleanName(nm) {
    return String(nm || '').replace(/^True\s+/i, '');
  }

  const TOURS = [
    {
      key: 'default',
      note: 'Each dot is one of 520 held-out galaxies projected onto the encoder’s top three principal axes (PC1–PC3). Curves connect seven quantile centroids along each physical trait.',
    },
    {
      key: 'mae',
      note: 'In LeJEPA (left), disc inclination forms a straight 1-D spine (straightness 0.86). In pixel-reconstructing MAE (right), sky-noise variance folds inclination into a loop.',
    },
    {
      key: 'zoobot',
      note: 'Self-supervised LeJEPA straightens global tilt and bulges while leaving bars curved inside the face-on disc branch. Human supervision in Zoobot pulls bars out into a straight axis (0.71).',
    },
    {
      key: 'dino',
      note: 'Even without seeing a telescope during pretraining, DINOv2 (and ImageNet ResNet-50) organises galaxies smoothly — though spiral winding stays tighter and more compressed than in domain-native LeJEPA.',
    },
    {
      key: 'cct_jepa',
      note: 'Compare our rescued label-free hybrid CCT-JEPA against 2024 supervised CCT: removing 0.5-binarised human votes lets spiral winding and continuum ovals open smoothly instead of collapsing.',
    },
  ];

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Native 3-D manifolds across all ${modelKeys.length} architectures</h3>
          <p class="fig-sub">
            Click any model to morph the same 520 held-out galaxies into its native principal space. Drag to orbit, hover a galaxy dot or trait row, or switch to <strong>Split Compare</strong>.
          </p>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <div class="seg-group">
            <button class="seg-btn active" data-vmode="3d">3D Orbit</button>
            <button class="seg-btn" data-vmode="2d">2D Plane</button>
          </div>
          <div class="seg-group">
            <button class="seg-btn active" data-smode="single">Single</button>
            <button class="seg-btn" data-smode="split">Split Compare</button>
          </div>
        </div>
      </div>

      <!-- Compact 9-Model Switcher -->
      <div id="m9ModelBar" style="display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin-bottom:10px;"></div>

      <div id="m9CompareBar" style="display:none;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;font-size:12px;color:var(--muted);">
        <span>Comparison model:</span>
        <div id="m9CompareChips" style="display:flex;gap:5px;flex-wrap:wrap;"></div>
      </div>

      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
        <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;font-size:12px;color:var(--muted);">
          <span>Colour by:</span>
          ${colorOpts.map(([k, lbl]) => `<button class="chip m9-colchip ${k === colorAttr ? 'active' : ''}" data-ck="${k}" style="padding:3px 9px;font-size:11.5px;">${lbl}</button>`).join('')}
        </div>
        <div id="m9GeomBadges" style="font-size:11.5px;color:var(--muted);font-family:var(--mono);"></div>
      </div>

      <div id="m9MainGrid" class="ap-grid" style="display:grid;grid-template-columns:1.34fr 0.66fr;gap:22px;align-items:start;">
        <div>
          <div id="m9CanvasWrap" style="display:grid;grid-template-columns:1fr;gap:12px;">
            <div style="position:relative;">
              <div id="m9LeftLabel" style="position:absolute;top:10px;left:12px;font-size:12px;font-weight:600;color:var(--ink);pointer-events:none;background:color-mix(in srgb,var(--bg) 86%,transparent);padding:3px 9px;border-radius:6px;"></div>
              <div id="m9DotHud" style="display:none;position:absolute;bottom:10px;left:12px;font-size:11px;font-family:var(--mono);color:var(--ink);pointer-events:none;background:color-mix(in srgb,var(--bg) 90%,transparent);border:1px solid var(--line);padding:4px 8px;border-radius:6px;"></div>
              <canvas id="m9CanvasA" width="680" height="450" style="width:100%;height:auto;border-radius:10px;background:var(--stage);cursor:grab;display:block;"></canvas>
            </div>
            <div id="m9RightPane" style="display:none;position:relative;">
              <div id="m9RightLabel" style="position:absolute;top:10px;left:12px;font-size:12px;font-weight:600;color:var(--ink);pointer-events:none;background:color-mix(in srgb,var(--bg) 86%,transparent);padding:3px 9px;border-radius:6px;"></div>
              <canvas id="m9CanvasB" width="680" height="450" style="width:100%;height:auto;border-radius:10px;background:var(--stage);cursor:grab;display:block;"></canvas>
            </div>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;font-size:11.5px;color:var(--muted);">
            <span>Drag to orbit &middot; hover any dot or click a trait on the right to spotlight</span>
            <button id="m9ResetCam" class="chip" style="padding:3px 10px;font-size:11px;">Reset view</button>
          </div>
        </div>

        <div>
          <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">
            <strong style="font-size:13px;color:var(--ink);">Trajectory straightness</strong>
            <span style="font-size:11px;color:var(--muted);">1.0 = straight ruler</span>
          </div>
          <div id="m9AxisBars"></div>

          <div style="margin-top:16px;padding-top:14px;border-top:1px solid var(--line);">
            <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">
              <strong style="font-size:12.5px;color:var(--ink);">8&times;8 axis cosine overlap</strong>
              <span id="m9CosTip" style="font-size:11px;color:var(--muted);font-family:var(--mono);">Hover cell</span>
            </div>
            <svg id="m9CosSvg" viewBox="0 0 280 256" style="width:100%;height:auto;display:block;"></svg>
          </div>
        </div>
      </div>

      <div class="fig-takeaway" id="m9Takeaway"></div>
      <div class="fig-footer-bar">
        <span id="m9TourNote" style="max-width:680px;line-height:1.45;"></span>
        <div class="stepper-wrap">
          <span>Comparisons</span>
          <button class="step-circle-btn" id="m9TourPrev" aria-label="Previous comparison">&lsaquo;</button>
          <span id="m9TourCounter" style="font-family:var(--mono);font-size:11.5px;color:var(--ink);">1 / ${TOURS.length}</span>
          <button class="step-circle-btn" id="m9TourNext" aria-label="Next comparison">&rsaquo;</button>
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
        <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">
          <span style="font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;color:var(--subtle);margin-right:1px;">${fam}</span>
          ${keys
            .map((k) => {
              const m = m9Data.models[k];
              return `<button class="chip m9-mchip ${k === activeModel ? 'active' : ''}" data-mk="${k}" style="font-size:11.5px;padding:3.5px 9px;">${cleanName(m.name)}</button>`;
            })
            .join('')}
        </div>`
      )
      .join('');
    modelBar.querySelectorAll('.m9-mchip').forEach((btn) => {
      btn.addEventListener('click', () => switchToModel(btn.dataset.mk));
    });

    compareChips.innerHTML = modelKeys
      .map((k) => `<button class="chip m9-cchip ${k === compareModel ? 'active' : ''}" data-cmk="${k}" style="padding:3px 9px;font-size:11.5px;">${cleanName(m9Data.models[k].name)}</button>`)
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

    // Depth-sorted 520 galaxies (record hit coords for canvasA hover preview)
    const attrs = m9Data.cloud_attrs;
    const pts = cloud3d.map(([x, y, z], idx) => {
      const [px, py, pz] = projectPoint(x, y, z, W, H);
      return { idx, px, py, pz, v: attrs[idx][colorAttr] ?? 0.5 };
    });
    if (canvas === canvasA) canvasA._pts = pts;
    pts.sort((a, b) => b.pz - a.pz);

    const cloudAlpha = spotlightAxis ? 0.17 : 0.42;
    for (const p of pts) {
      const isHov = canvas === canvasA && hoveredDotIdx === p.idx;
      const r = Math.round(36 + p.v * 188);
      const g = Math.round(102 - p.v * 34);
      const b = Math.round(176 - p.v * 142);
      ctx.fillStyle = isHov ? '#161615' : `rgba(${r},${g},${b},${cloudAlpha})`;
      ctx.beginPath();
      ctx.arc(p.px, p.py, isHov ? 5.2 : 3.1, 0, Math.PI * 2);
      ctx.fill();
    }

    // Draw all 8 physical trajectories and collect endpoint labels for 2D vertical de-collision
    const pendingLabels = [];
    Object.entries(axesObj).forEach(([ak, info]) => {
      const isSpot = spotlightAxis === ak;
      const dimmed = spotlightAxis && !isSpot;
      const pp = info.pts_3d.map(([x, y, z]) => projectPoint(x, y, z, W, H));
      ctx.save();
      ctx.globalAlpha = dimmed ? 0.14 : 1.0;
      ctx.strokeStyle = info.color;
      ctx.lineWidth = isSpot ? 4.4 : 2.6;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      pp.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      ctx.stroke();

      pp.forEach(([px, py], i) => {
        const isEnd = i === pp.length - 1;
        ctx.fillStyle = info.color;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(px, py, isEnd ? (isSpot ? 6.8 : 5.2) : 3.0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      });

      if (!dimmed) {
        const end = pp[pp.length - 1];
        const shortName = info.label.split('→')[1]?.trim() || info.label;
        pendingLabels.push({
          ax: end[0],
          ay: end[1],
          side: end[0] >= W * 0.48 ? 1 : -1,
          y: end[1],
          text: shortName,
          color: info.color,
          isSpot,
        });
      }
      ctx.restore();
    });

    // De-collide labels separately on left and right halves (15px vertical spacing + leader ticks)
    for (const side of [-1, 1]) {
      const grp = pendingLabels.filter((l) => l.side === side).sort((a, b) => a.y - b.y);
      for (let i = 1; i < grp.length; i++) {
        if (grp[i].y - grp[i - 1].y < 15) grp[i].y = grp[i - 1].y + 15;
      }
      for (let i = grp.length - 2; i >= 0; i--) {
        if (grp[i + 1].y > H - 14) grp[i + 1].y = H - 14;
        if (grp[i + 1].y - grp[i].y < 15) grp[i].y = Math.max(18, grp[i + 1].y - 15);
      }
      for (const lbl of grp) {
        ctx.save();
        const tx = clampVal(lbl.ax + side * 12, 10, W - 10);
        if (Math.abs(lbl.y - lbl.ay) > 4) {
          ctx.strokeStyle = lbl.color;
          ctx.globalAlpha = 0.55;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(lbl.ax + side * 4, lbl.ay);
          ctx.lineTo(tx - side * 2, lbl.y);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
        ctx.font = `${lbl.isSpot ? '700 12px' : '600 10.8px'} Inter, -apple-system, sans-serif`;
        ctx.textAlign = side > 0 ? 'left' : 'right';
        ctx.lineWidth = 3.2;
        ctx.strokeStyle = 'rgba(247, 246, 242, 0.92)';
        ctx.strokeText(lbl.text, tx, lbl.y + 3.5);
        ctx.fillStyle = lbl.color;
        ctx.fillText(lbl.text, tx, lbl.y + 3.5);
        ctx.restore();
      }
    }
  }

  function clampVal(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }
  let hoveredDotIdx = -1;

  function drawAll() {
    const mA = m9Data.models[activeModel];
    const mAClean = cleanName(mA.name);
    leftLbl.textContent = `${mAClean} · ${mA.desc}`;
    geomBadges.textContent = `D=${mA.dim} · erank=${mA.erank} · TwoNN=${mA.twonn_id} · straightness=${mA.mean_straightness}`;
    drawSceneOnCanvas(canvasA, curCloud, curAxes);

    if (splitMode) {
      const mB = m9Data.models[compareModel];
      rightLbl.textContent = `${cleanName(mB.name)} · ${mB.desc}`;
      drawSceneOnCanvas(canvasB, mB.cloud_3d, mB.axes);
    }

    const takeawayEl = container.querySelector('#m9Takeaway');
    if (takeawayEl) {
      const incS = mA.axes.inclination?.straightness_full?.toFixed(2) || '—';
      const barS = mA.axes.bar?.straightness_full?.toFixed(2) || '—';
      takeawayEl.innerHTML = splitMode
        ? `Comparing <strong>${mAClean}</strong> against <strong>${cleanName(m9Data.models[compareModel].name)}</strong> on the same 520 galaxies (mean straightness <strong>${mA.mean_straightness}</strong> vs. <strong>${m9Data.models[compareModel].mean_straightness}</strong>).`
        : `In <strong>${mAClean}</strong>&rsquo;s native space, disc tilt spans a straightness of <strong>${incS}</strong> while stellar bars trace <strong>${barS}</strong>.`;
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

    // 2. Crisp SVG 8x8 Cosine Entanglement Heatmap (wider cells + rotated X labels so nothing collides)
    const shortLbls = ['Feat', 'Incl', 'Bar', 'Bulge', 'Wind', 'Arms', 'Size', 'Flux'];
    const cell = 25;
    const ox = 46,
      oy = 14;
    let s = '';
    shortLbls.forEach((l, i) => {
      s += `<text x="${ox - 6}" y="${oy + i * cell + 16}" font-size="9.5" text-anchor="end" fill="var(--muted)">${l}</text>`;
      const bx = ox + i * cell + 13;
      const by = oy + 8 * cell + 13;
      s += `<text x="${bx}" y="${by}" font-size="9.2" text-anchor="end" fill="var(--muted)" transform="rotate(-35 ${bx} ${by})">${l}</text>`;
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

  const dotHud = container.querySelector('#m9DotHud');
  canvasA.addEventListener('mousemove', (e) => {
    if (dragging || !canvasA._pts) return;
    const rect = canvasA.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * canvasA.width;
    const my = ((e.clientY - rect.top) / rect.height) * canvasA.height;
    let best = -1,
      bestD = 100;
    for (const p of canvasA._pts) {
      const d2 = (p.px - mx) ** 2 + (p.py - my) ** 2;
      if (d2 < bestD) {
        bestD = d2;
        best = p.idx;
      }
    }
    if (best !== hoveredDotIdx) {
      hoveredDotIdx = best;
      if (best >= 0 && dotHud) {
        const at = m9Data.cloud_attrs[best];
        dotHud.style.display = 'block';
        dotHud.textContent = `Galaxy #${best} · feat ${Math.round((at.f ?? 0) * 100)}% · tilt ${Math.round((at.i ?? 0) * 100)}% · bar ${Math.round((at.b ?? 0) * 100)}%`;
      } else if (dotHud) {
        dotHud.style.display = 'none';
      }
      drawAll();
    }
  });
  canvasA.addEventListener('mouseleave', () => {
    hoveredDotIdx = -1;
    if (dotHud) dotHud.style.display = 'none';
    drawAll();
  });

  const tourNoteEl = container.querySelector('#m9TourNote');
  const tourCounterEl = container.querySelector('#m9TourCounter');
  function applyPresetIdx(idx) {
    tourIdx = (idx + TOURS.length) % TOURS.length;
    const t = TOURS[tourIdx];
    const p = t.key;
    if (tourNoteEl) tourNoteEl.textContent = t.note;
    if (tourCounterEl) tourCounterEl.textContent = `${tourIdx + 1} / ${TOURS.length}`;
    if (p === 'default') {
      splitMode = false;
      spotlightAxis = null;
      container.querySelectorAll('[data-smode]').forEach((b) => b.classList.toggle('active', b.dataset.smode === 'single'));
      compareBar.style.display = 'none';
      rightPane.style.display = 'none';
      canvasWrap.style.gridTemplateColumns = '1fr';
      if (activeModel !== 'c4_lejepa_d4') switchToModel('c4_lejepa_d4');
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
    } else if (p === 'cct_jepa' && m9Data.models.diss_cct_v2_lejepa) {
      if (activeModel !== 'diss_cct_v2_lejepa') switchToModel('diss_cct_v2_lejepa');
      compareModel = m9Data.models.diss_cct_v1_sup ? 'diss_cct_v1_sup' : 'diss_resnet50_v1_sup';
      spotlightAxis = 'winding';
      colorAttr = 'w';
      container.querySelectorAll('.m9-colchip').forEach((b) => b.classList.toggle('active', b.dataset.ck === colorAttr));
      renderModelBar();
      renderRightSide();
      drawAll();
      return;
    }
    container.querySelectorAll('.m9-colchip').forEach((b) => b.classList.toggle('active', b.dataset.ck === colorAttr));
    if (activeModel !== 'c4_lejepa_d4') switchToModel('c4_lejepa_d4');
    renderModelBar();
    renderRightSide();
    drawAll();
  }

  if (tourNoteEl) tourNoteEl.textContent = TOURS[0].note;
  container.querySelector('#m9TourPrev')?.addEventListener('click', () => applyPresetIdx(tourIdx - 1));
  container.querySelector('#m9TourNext')?.addEventListener('click', () => applyPresetIdx(tourIdx + 1));

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target !== 'm9') return;
    if (action === 'tour') applyPresetIdx(Number(arg) || 0);
  });

  renderModelBar();
  renderRightSide();
  drawAll();
}
