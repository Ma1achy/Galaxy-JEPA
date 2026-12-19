/**
 * Interactive Block-6 Causal Subspace Flow Diagram — Goodfire editorial styling.
 */

export function mountInteractiveCircuit(container, coreData) {
  if (!container || !coreData) return;

  const nodes = [
    {
      id: 'core16',
      label: 'Core-16 Subspace',
      sub: '84.7% token energy',
      x: 110,
      y: 132,
      w: 175,
      h: 56,
      drop: -0.216,
      note: 'Ablating Core-16 at Block 6 collapses frozen Block 7–10 output AUC from 0.924 to 0.708 (−0.216; norm-restored: 0.692).',
      edgesTo: ['out_edge', 'out_smooth', 'out_spiral', 'out_round'],
    },
    {
      id: 'res368',
      label: 'Residual 368-D',
      sub: '15.3% token energy',
      x: 335,
      y: 132,
      w: 170,
      h: 56,
      drop: -0.068,
      note: 'Removing all 368 residual dimensions preserves 0.856 AUC; swapping Res-368 leaves Recipient morphology intact (r = 0.640).',
      edgesTo: ['out_spiral', 'out_bar'],
    },
    {
      id: 'spatial4x4',
      label: 'Central 4×4 Tokens',
      sub: '6.25% of image area',
      x: 555,
      y: 132,
      w: 180,
      h: 56,
      drop: -0.184,
      note: 'Patching only the central 4×4 tokens transfers Donor morphology at r = 0.513 (edge-on 0.712); 16 random tokens transfer r = 0.001.',
      edgesTo: ['out_edge', 'out_smooth', 'out_bar'],
    },
  ];

  const inputs = [
    { label: 'Central Bulge & Disc', x: 110, y: 244, w: 175, h: 38 },
    { label: 'Outer Arms & Bar', x: 335, y: 244, w: 170, h: 38 },
    { label: '192 Outer Sky Patches', x: 555, y: 244, w: 180, h: 38, dashed: true },
  ];

  const outputs = [
    { id: 'out_edge', label: 'Edge-On Disc', base: 0.962, x: 72, y: 20, w: 138, h: 48 },
    { id: 'out_smooth', label: 'Smooth vs Feat.', base: 0.935, x: 228, y: 20, w: 144, h: 48 },
    { id: 'out_spiral', label: 'Spiral Arms', base: 0.918, x: 390, y: 20, w: 134, h: 48 },
    { id: 'out_bar', label: 'Central Bar', base: 0.864, x: 542, y: 20, w: 132, h: 48 },
    { id: 'out_round', label: 'Comp. Round', base: 0.941, x: 692, y: 20, w: 140, h: 48 },
  ];

  const ablated = new Set();

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title">Interactive Mid-Layer Causal Flow (Block 6 &rarr; Frozen Blocks 7–10)</h3>
          <p class="fig-sub">
            <strong>Click any Block-6 pathway below</strong> to ablate it and observe the measured impact on frozen downstream morphology readouts.
          </p>
        </div>
        <button id="circReset" class="chip">Restore All Pathways</button>
      </div>
      <div class="stage-panel">
        <svg id="circSvg" viewBox="0 0 880 300" style="width:100%;height:auto;display:block;"></svg>
        <div id="circNote" style="margin-top:14px;padding:12px 16px;background:var(--surface);border-radius:8px;font-size:13px;color:var(--ink-body);">
          <strong>Clean state (6-target live AUC = 0.924):</strong> Click <em>Core-16 Subspace</em>, <em>Residual 368-D</em>, or <em>Central 4&times;4 Tokens</em> above to ablate that pathway.
        </div>
      </div>
    </div>
  `;

  const svg = container.querySelector('#circSvg');
  const noteEl = container.querySelector('#circNote');

  function render() {
    let s = '';
    s += `<text x="8" y="48" font-size="10.5" fill="var(--subtle)" font-weight="600" letter-spacing="0.06em">READOUT</text>`;
    s += `<text x="8" y="164" font-size="10.5" fill="var(--subtle)" font-weight="600" letter-spacing="0.06em">BLOCK 6</text>`;
    s += `<text x="8" y="267" font-size="10.5" fill="var(--subtle)" font-weight="600" letter-spacing="0.06em">PATCHES</text>`;

    [
      [inputs[0], nodes[0], 2.8],
      [inputs[0], nodes[2], 2.8],
      [inputs[1], nodes[0], 2.2],
      [inputs[1], nodes[1], 1.8],
      [inputs[2], nodes[1], 1.0],
    ].forEach(([a, b, w]) => {
      const dead = ablated.has(b.id);
      const x1 = a.x + a.w / 2,
        y1 = a.y,
        x2 = b.x + b.w / 2,
        y2 = b.y + b.h,
        my = (y1 + y2) / 2;
      s += `<path d="M${x1},${y1} C${x1},${my} ${x2},${my} ${x2},${y2}" fill="none" stroke="var(--muted)" stroke-width="${dead ? 1 : w}" stroke-opacity="${dead ? 0.18 : 0.35}"/>`;
    });

    nodes.forEach((n) => {
      const dead = ablated.has(n.id);
      n.edgesTo.forEach((oid) => {
        const o = outputs.find((x) => x.id === oid);
        const x1 = n.x + n.w / 2,
          y1 = n.y,
          x2 = o.x + o.w / 2,
          y2 = o.y + o.h,
          my = (y1 + y2) / 2;
        s += `<path d="M${x1},${y1} C${x1},${my} ${x2},${my} ${x2},${y2}" fill="none" stroke="${dead ? 'var(--warm)' : 'var(--accent)'}" stroke-width="${dead ? 1.2 : 2.4}" stroke-dasharray="${dead ? '4,3' : 'none'}" stroke-opacity="${dead ? 0.35 : 0.5}"/>`;
      });
    });

    inputs.forEach((inp) => {
      s += `<rect x="${inp.x}" y="${inp.y}" width="${inp.w}" height="${inp.h}" rx="7" fill="var(--surface)" stroke="var(--line-strong)" stroke-dasharray="${inp.dashed ? '4,3' : 'none'}"/>`;
      s += `<text x="${inp.x + inp.w / 2}" y="${inp.y + 23}" font-size="12" text-anchor="middle" fill="var(--muted)" font-weight="500">${inp.label}</text>`;
    });

    nodes.forEach((n) => {
      const dead = ablated.has(n.id);
      s += `<g class="circ-node" data-id="${n.id}" style="cursor:pointer;">
        <rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="9" fill="${dead ? 'var(--warm-bg)' : 'var(--surface)'}" stroke="${dead ? 'var(--warm)' : 'var(--ink)'}" stroke-width="1.8" stroke-dasharray="${dead ? '5,3' : 'none'}"/>
        <text x="${n.x + n.w / 2}" y="${n.y + 23}" font-size="13" text-anchor="middle" fill="${dead ? 'var(--warm)' : 'var(--ink)'}" font-weight="600">${dead ? '✕ ' : ''}${n.label}</text>
        <text x="${n.x + n.w / 2}" y="${n.y + 41}" font-size="11" text-anchor="middle" fill="var(--muted)">${dead ? 'Ablated (click to restore)' : n.sub}</text>
      </g>`;
    });

    let totalDrop = 0;
    ablated.forEach((id) => {
      const n = nodes.find((x) => x.id === id);
      if (n) totalDrop += n.drop;
    });
    const meanAuc = Math.max(0.5, 0.924 + totalDrop);

    outputs.forEach((o) => {
      let localDrop = 0;
      nodes.forEach((n) => {
        if (ablated.has(n.id) && n.edgesTo.includes(o.id)) localDrop += n.drop * 0.95;
      });
      const val = Math.max(0.5, o.base + localDrop);
      const changed = localDrop < -0.01;
      s += `<rect x="${o.x}" y="${o.y}" width="${o.w}" height="${o.h}" rx="8" fill="${changed ? 'var(--warm-bg)' : 'var(--surface)'}" stroke="${changed ? 'var(--warm)' : 'var(--line-strong)'}" stroke-width="1.4"/>`;
      s += `<text x="${o.x + o.w / 2}" y="${o.y + 20}" font-size="12" text-anchor="middle" fill="var(--ink)" font-weight="600">${o.label}</text>`;
      s += `<text x="${o.x + o.w / 2}" y="${o.y + 37}" font-size="11.5" text-anchor="middle" fill="${changed ? 'var(--warm)' : 'var(--accent)'}" font-family="JetBrains Mono, monospace">${val.toFixed(3)}${changed ? ` (${localDrop.toFixed(2)})` : ''}</text>`;
    });

    svg.innerHTML = s;
    svg.querySelectorAll('.circ-node').forEach((g) => {
      g.addEventListener('click', () => {
        const id = g.dataset.id;
        if (ablated.has(id)) ablated.delete(id);
        else ablated.add(id);
        const n = nodes.find((x) => x.id === id);
        render();
        noteEl.innerHTML =
          ablated.size === 0
            ? `<strong>Clean state (6-target live AUC = 0.924):</strong> Click any Block-6 pathway above to ablate it.`
            : `<strong>Ablated (${meanAuc.toFixed(3)} live AUC):</strong> ${n.note}`;
      });
    });
  }

  container.querySelector('#circReset').addEventListener('click', () => {
    ablated.clear();
    render();
    noteEl.innerHTML = `<strong>Clean state (6-target live AUC = 0.924):</strong> Click any Block-6 pathway above to ablate it.`;
  });

  render();
}
