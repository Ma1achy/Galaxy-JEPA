/**
 * Interactive 3D AlexNet / CNN-Explainer Style Vision Transformer Architecture & Neuron Explorer.
 * Renders True LeJEPA's complete 14-stage 3D architecture stack:
 *   [256x256 gri Input Galaxy] -> [16x16 Patch Tokens] -> [Blocks 0..11 (Attn + 1536-D GELU MLP)] -> [16x24 = 384-Neuron Matrix]
 *
 * Users can:
 *  - Drag to orbit the 3D neural network stack
 *  - Click ANY of the 384 neurons directly on the 3D output slab (or pick showcase / search #0..#383)
 *  - Click ANY intermediate Transformer Block slab (b0..b11)
 *  - Watch glowing 3D signal pathways trace from the active spatial patches on the input galaxy
 *    through the 12 transformer blocks (highlighting the Block-6 16-D Core!) straight into Neuron #j!
 */

export function mountViT3DLayerExplorer(container, vit3dData, deep384Data, plateData) {
  if (!container || !vit3dData || !deep384Data) return;

  let selNeuron = 19; // Elongation Spindle Detector
  let selBlock = 6;   // Block-6 Core-16 causal bottleneck
  let yaw = -0.56;
  let pitch = 0.28;
  let dragging = false;
  let lx = 0,
    ly = 0;

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Interactive 3D Vision Transformer Architecture &amp; Neuron Pathway Explorer</h3>
          <p class="fig-sub">
            An AlexNet-style 3D view inside True LeJEPA (<code>ViT-S/16</code>: 16&times;16 patch grid &rarr; 12 Transformer blocks with 6 attention heads and 1,536-D GELU MLPs &rarr; 384 output neurons). <strong>Click any neuron cell on the 3D output grid</strong> (rightmost slab), <strong>click any block slab</strong>, or drag to orbit the 3D model and trace live spatial patch activations into that neuron.
          </p>
        </div>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
          <span style="font-size:12px;color:var(--muted);">Jump to neuron:</span>
          ${[19, 307, 207, 173, 242, 339].map((nid) => `<button class="chip v3d-nchip ${nid === selNeuron ? 'active' : ''}" data-nid="${nid}">#${nid}</button>`).join('')}
          <input id="v3dInput" type="number" min="0" max="383" value="19" style="width:64px;font-family:var(--mono);font-size:12px;padding:4px 7px;border-radius:6px;border:1px solid var(--line-strong);background:var(--surface);color:var(--ink);" title="Enter any neuron 0..383" />
        </div>
      </div>

      <div style="display:grid;grid-template-columns:1.38fr 0.62fr;gap:20px;align-items:start;">
        <div>
          <div style="position:relative;">
            <canvas id="v3dCanvas" width="760" height="470" style="width:100%;height:auto;border-radius:12px;background:#12151b;cursor:grab;display:block;"></canvas>
            <div style="position:absolute;bottom:10px;left:14px;font-size:11px;color:rgba(235,238,245,0.68);pointer-events:none;">
              Drag to orbit 3D architecture &middot; Click any neuron cell on the rightmost 16&times;24 grid or any block slab (b0–b11)
            </div>
          </div>
        </div>

        <div id="v3dInspector" class="stage-panel" style="padding:16px 18px;"></div>
      </div>
    </div>
  `;

  const canvas = container.querySelector('#v3dCanvas');
  const ctx = canvas.getContext('2d');
  const inspector = container.querySelector('#v3dInspector');
  const numInput = container.querySelector('#v3dInput');

  // Hit targets populated each draw for clicking 3D neuron cells & block slabs!
  let neuronHitPts = []; // [{nid, px, py}]
  let blockHitPts = [];  // [{b, px, py}]

  function project3D(x, y, z, W, H) {
    const cy = Math.cos(yaw),
      sy = Math.sin(yaw),
      cp = Math.cos(pitch),
      sp = Math.sin(pitch);
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    const scale = 680 / (5.6 + z2);
    return [W / 2 + x1 * scale, H / 2 - y2 * scale, z2];
  }

  function drawSlabQuad(corners3D, fillStyle, strokeStyle, lineWidth = 1.2) {
    const W = canvas.width,
      H = canvas.height;
    const pts = corners3D.map(([x, y, z]) => project3D(x, y, z, W, H));
    ctx.fillStyle = fillStyle;
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    return pts;
  }

  function draw3DNetwork() {
    const W = canvas.width,
      H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const nMapObj = vit3dData.neurons[selNeuron];
    const map16 = nMapObj.map16; // 16x16 spatial activation map [0..1]

    // X positions along the architecture spine from -2.35 (input) to +2.35 (384-neuron output)
    const xInput = -2.35;
    const blockXs = Array.from({ length: 12 }, (_, b) => -1.72 + b * 0.285); // -1.72 .. +1.415
    const xOut = 2.18;

    // 1. Draw Input 16x16 Spatial Activation Slab at xInput
    const inHalf = 0.68;
    drawSlabQuad(
      [
        [xInput, -inHalf, -inHalf],
        [xInput, inHalf, -inHalf],
        [xInput, inHalf, inHalf],
        [xInput, -inHalf, inHalf],
      ],
      'rgba(24, 30, 42, 0.92)',
      'rgba(120, 175, 245, 0.75)',
      1.6
    );

    // Draw 16x16 glowing patch tiles on the Input Slab + collect top-6 hottest patches for 3D rays!
    const hotPatches = [];
    for (let r = 0; r < 16; r++) {
      for (let c = 0; c < 16; c++) {
        const val = map16[r][c];
        const py3 = inHalf - ((r + 0.5) / 16) * (2 * inHalf);
        const pz3 = -inHalf + ((c + 0.5) / 16) * (2 * inHalf);
        hotPatches.push({ val, y: py3, z: pz3 });
        if (val < 0.22) continue;
        const [sx, sy] = project3D(xInput, py3, pz3, W, H);
        const cr = Math.round(55 + val * 200);
        const cg = Math.round(125 + val * 95);
        const cb = Math.round(235 - val * 110);
        ctx.fillStyle = `rgba(${cr},${cg},${cb},${(0.28 + 0.7 * val).toFixed(2)})`;
        ctx.fillRect(sx - 2.6, sy - 2.6, 5.2, 5.2);
      }
    }
    hotPatches.sort((a, b) => b.val - a.val);
    const top6Patches = hotPatches.slice(0, 6);

    const [inLblX, inLblY] = project3D(xInput, -inHalf - 0.16, 0, W, H);
    ctx.fillStyle = '#9ec5fe';
    ctx.font = '600 11px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('16×16 Input Patches', inLblX, inLblY);

    // 2. Draw 12 Transformer Block Slabs (b0..b11), highlighting Block 6 (16-D Core) & selBlock!
    blockHitPts = [];
    blockXs.forEach((bx, b) => {
      const isCore6 = b === 6;
      const isSelB = b === selBlock;
      const bh = isCore6 ? 0.52 : 0.58; // slight bottleneck visual cue at Core-16 b6!
      const fill = isSelB
        ? 'rgba(56, 139, 253, 0.28)'
        : isCore6
          ? 'rgba(235, 138, 68, 0.22)'
          : 'rgba(45, 55, 72, 0.34)';
      const stroke = isSelB
        ? '#79c0ff'
        : isCore6
          ? '#f08a65'
          : 'rgba(139, 148, 158, 0.42)';
      drawSlabQuad(
        [
          [bx, -bh, -bh],
          [bx, bh, -bh],
          [bx, bh, bh],
          [bx, -bh, bh],
        ],
        fill,
        stroke,
        isSelB || isCore6 ? 1.8 : 1.0
      );

      // Draw block's 8x8 downsampled spatial energy inside the slab
      const sp16 = vit3dData.blocks[b].spatial16;
      for (let r = 0; r < 16; r += 2) {
        for (let c = 0; c < 16; c += 2) {
          const v = sp16[r][c];
          if (v < 0.42) continue;
          const y3 = bh * 0.85 - ((r + 1) / 16) * (2 * bh * 0.85);
          const z3 = -bh * 0.85 + ((c + 1) / 16) * (2 * bh * 0.85);
          const [px, py] = project3D(bx, y3, z3, W, H);
          ctx.fillStyle = isCore6 ? `rgba(245,168,105,${0.2 + 0.5 * v})` : `rgba(115,183,247,${0.15 + 0.4 * v})`;
          ctx.fillRect(px - 1.8, py - 1.8, 3.6, 3.6);
        }
      }

      const [blx, bly] = project3D(bx, -bh - 0.14, 0, W, H);
      blockHitPts.push({ b, px: blx, py: bly - 35 });
      if (b % 2 === 0 || b === 11 || isSelB) {
        ctx.fillStyle = isSelB ? '#ffffff' : isCore6 ? '#f08a65' : 'rgba(200,208,220,0.75)';
        ctx.font = `${isSelB || isCore6 ? '700' : '500'} 10px JetBrains Mono, monospace`;
        ctx.fillText(isCore6 ? 'b6 (Core16)' : `b${b}`, blx, bly);
      }
    });

    // 3. Draw Final 384-Neuron Matrix Slab (16 rows x 24 cols = 384 individual clickable neurons!)
    const outY = 0.64,
      outZ = 0.88;
    drawSlabQuad(
      [
        [xOut, -outY, -outZ],
        [xOut, outY, -outZ],
        [xOut, outY, outZ],
        [xOut, -outY, outZ],
      ],
      'rgba(22, 28, 38, 0.94)',
      'rgba(125, 211, 168, 0.78)',
      1.7
    );

    neuronHitPts = [];
    let target3D = [xOut, 0, 0];
    for (let nid = 0; nid < 384; nid++) {
      const r = Math.floor(nid / 24); // 0..15
      const c = nid % 24;             // 0..23
      const ny = outY * 0.9 - ((r + 0.5) / 16) * (2 * outY * 0.9);
      const nz = -outZ * 0.92 + ((c + 0.5) / 24) * (2 * outZ * 0.92);
      const [px, py] = project3D(xOut, ny, nz, W, H);
      neuronHitPts.push({ nid, px, py });

      const nInfo = deep384Data.neurons[nid];
      const aucStrength = Math.max(0, (nInfo.auc - 0.6) / 0.35);
      const isSel = nid === selNeuron;
      if (isSel) {
        target3D = [xOut, ny, nz];
      }
      ctx.fillStyle = isSel
        ? '#ff9b54'
        : nInfo.star_hijack
          ? `rgba(240, 110, 95, ${(0.35 + 0.55 * aucStrength).toFixed(2)})`
          : `rgba(87, 201, 147, ${(0.22 + 0.68 * aucStrength).toFixed(2)})`;
      const sz = isSel ? 7.5 : 3.4;
      ctx.beginPath();
      ctx.arc(px, py, sz / 2, 0, Math.PI * 2);
      ctx.fill();
      if (isSel) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }
    }

    const [outLx, outLy] = project3D(xOut, -outY - 0.16, 0, W, H);
    ctx.fillStyle = '#7ee2b8';
    ctx.font = '600 11px Inter, sans-serif';
    ctx.fillText(`384 Output Neurons (#${selNeuron} selected)`, outLx, outLy);

    // 4. Draw Glowing 3D Attribution Rays from Top-6 Hottest Input Patches -> Block-6 Core -> Selected Neuron #j!
    top6Patches.forEach((hp, idx) => {
      const [p0x, p0y] = project3D(xInput, hp.y, hp.z, W, H);
      const [p6x, p6y] = project3D(blockXs[6], hp.y * 0.42, hp.z * 0.42, W, H);
      const [pNx, pNy] = project3D(target3D[0], target3D[1], target3D[2], W, H);

      const alpha = (0.32 + 0.55 * (1 - idx / 6)).toFixed(2);
      ctx.strokeStyle = `rgba(255, 166, 87, ${alpha})`;
      ctx.lineWidth = idx === 0 ? 2.4 : 1.4;
      ctx.beginPath();
      ctx.moveTo(p0x, p0y);
      ctx.quadraticCurveTo(p6x, p6y, pNx, pNy);
      ctx.stroke();
    });
  }

  function renderInspector() {
    const nInfo = deep384Data.neurons[selNeuron];
    const nMap = vit3dData.neurons[selNeuron];
    const blkInfo = vit3dData.blocks[selBlock];

    // Render 16x16 spatial activation heatmap over the exemplary real SDSS galaxy
    let overlayCells = '';
    for (let r = 0; r < 16; r++) {
      for (let c = 0; c < 16; c++) {
        const v = nMap.map16[r][c];
        if (v < 0.25) continue;
        overlayCells += `<rect x="${c * 10}" y="${r * 10}" width="10" height="10" fill="rgba(255,148,54,${(v * 0.58).toFixed(2)})"/>`;
      }
    }

    // Use top-1 clean galaxy thumbnail from deep384Data
    const topGid = nInfo.pos3?.[0]?.[0];
    const topThumb = topGid != null ? deep384Data.thumbs[String(topGid)] : null;

    inspector.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <strong style="font-size:15px;color:var(--ink);">Output Neuron #${selNeuron} (${nInfo.sgn > 0 ? '+' : '−'})</strong>
        <span class="verdict ${nInfo.star_hijack ? 'v-fal' : 'v-sup'}">${nInfo.star_hijack ? '★ Star-Hijack Tail' : 'Clean Galaxy Unit'}</span>
      </div>
      <div style="font-size:12.5px;color:var(--muted);margin-bottom:12px;">
        Primary 34k Story: <strong style="color:var(--ink);">${nInfo.story}</strong> &middot; AUC <span class="num">${nInfo.auc.toFixed(4)}</span>
      </div>

      <div style="display:grid;grid-template-columns:116px 1fr;gap:12px;align-items:center;background:var(--surface);padding:10px;border-radius:9px;margin-bottom:12px;">
        <div style="position:relative;width:112px;height:112px;border-radius:7px;overflow:hidden;border:1px solid var(--line-strong);background:#0d1017;">
          ${topThumb ? `<img src="data:image/webp;base64,${topThumb}" style="width:100%;height:100%;display:block;" />` : ''}
          <svg viewBox="0 0 160 160" style="position:absolute;inset:0;width:100%;height:100%;">${overlayCells}</svg>
        </div>
        <div style="font-size:12px;line-height:1.55;">
          <div><strong>16&times;16 Patch Receptive Field</strong></div>
          <div style="color:var(--muted);margin-top:2px;">Orange glow shows which spatial ViT patches drive Neuron #${selNeuron} most strongly.</div>
          <div style="margin-top:6px;"><strong>#1 Primitive:</strong> ${nInfo.prims[0].prim} (<span class="num">&Delta;z=${nInfo.prims[0].dz >= 0 ? '+' : ''}${nInfo.prims[0].dz}</span>)</div>
          <div><strong>#2 Primitive:</strong> ${nInfo.prims[1].prim}</div>
        </div>
      </div>

      <div style="background:var(--surface);padding:10px 12px;border-radius:9px;font-size:12px;line-height:1.6;">
        <div><strong>Upstream Block-11 MLP Channels:</strong> <span class="num">${nMap.top_mlp11.map((m) => `m${m}`).join(', ')}</span> (out of 1,536 GELU units)</div>
        <div style="margin-top:4px;padding-top:4px;border-top:1px solid var(--line);">
          <strong>Inspected Slab b${selBlock}:</strong> Mean token norm <span class="num">${blkInfo.rms_norm}</span> &middot; GELU post-activation sparsity <span class="num">${blkInfo.mlp_zero_pct}%</span> zeros
        </div>
      </div>
    `;
  }

  function syncChips() {
    numInput.value = selNeuron;
    container.querySelectorAll('.v3d-nchip').forEach((b) => {
      b.classList.toggle('active', Number(b.dataset.nid) === selNeuron);
    });
  }

  // Orbit drag vs click picking on 3D canvas
  let downX = 0,
    downY = 0;
  canvas.addEventListener('mousedown', (e) => {
    dragging = true;
    lx = downX = e.clientX;
    ly = downY = e.clientY;
    canvas.style.cursor = 'grabbing';
  });
  window.addEventListener('mouseup', (e) => {
    if (!dragging) return;
    dragging = false;
    canvas.style.cursor = 'grab';
    if (Math.hypot(e.clientX - downX, e.clientY - downY) < 5) {
      const rect = canvas.getBoundingClientRect();
      const mx = ((e.clientX - rect.left) / rect.width) * canvas.width;
      const my = ((e.clientY - rect.top) / rect.height) * canvas.height;
      // Check neuron grid clicks first
      let bestN = -1,
        bestND = 144; // 12px radius
      for (const np of neuronHitPts) {
        const d2 = (np.px - mx) ** 2 + (np.py - my) ** 2;
        if (d2 < bestND) {
          bestND = d2;
          bestN = np.nid;
        }
      }
      if (bestN >= 0) {
        selNeuron = bestN;
        syncChips();
        draw3DNetwork();
        renderInspector();
        return;
      }
      // Check block slab clicks
      let bestB = -1,
        bestBD = 1600;
      for (const bp of blockHitPts) {
        const d2 = (bp.px - mx) ** 2 + (bp.py - my) ** 2;
        if (d2 < bestBD) {
          bestBD = d2;
          bestB = bp.b;
        }
      }
      if (bestB >= 0) {
        selBlock = bestB;
        draw3DNetwork();
        renderInspector();
      }
    }
  });
  window.addEventListener('mousemove', (e) => {
    if (!dragging) return;
    yaw += (e.clientX - lx) * 0.008;
    pitch = Math.max(-1.2, Math.min(1.2, pitch + (e.clientY - ly) * 0.008));
    lx = e.clientX;
    ly = e.clientY;
    draw3DNetwork();
  });

  container.querySelectorAll('.v3d-nchip').forEach((btn) => {
    btn.addEventListener('click', () => {
      selNeuron = Number(btn.dataset.nid);
      syncChips();
      draw3DNetwork();
      renderInspector();
    });
  });
  numInput.addEventListener('change', () => {
    const v = Math.max(0, Math.min(383, Number(numInput.value) || 0));
    selNeuron = v;
    syncChips();
    draw3DNetwork();
    renderInspector();
  });

  draw3DNetwork();
  renderInspector();
}
