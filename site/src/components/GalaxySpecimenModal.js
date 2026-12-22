/**
 * Shared Prose->Figure State Driver & Cross-Manuscript Galaxy Specimen Inspector Modal.
 * Connects inline `.prose-action[data-drive]` triggers, neuron badges, and clickable galaxy cutouts
 * across every figure in the essay.
 */

const TARGET_SELECTOR = {
  patchsky: '#widgetPatchSky',
  traj: '#widgetTrajectories',
  cap: '#widgetCapacityLadder',
  emerg: '#widgetEmergence',
  decals: '#widgetDecals',
  plate: '#widgetAlmagestPlate',
  m9: '#widgetAll9Manifolds',
  sub: '#widgetSubspace',
  tomo: '#widgetTomography',
  uno: '#widgetUnifiedNeurons',
  floor: '#widgetFloorForensics',
  toy: '#widgetLowRankToy',
  art: '#widgetArtefacts',
  circ: '#widgetCircuit',
  fcirc: '#widgetFoundCircuits',
  attn: '#widgetAttention72',
  p12: '#widgetPhase12',
  xtel: '#widgetCrossTelescope',
  cf: '#widgetCounterfactuals',
  rep: '#widgetTranslationRepair',
  p14b_amb: '#widgetAmbiguityCompositional',
  p14a: '#widgetConsensus16Basis',
  dreams: '#widgetFourierDreams',
  saecirc: '#widgetSaeVsNativeCircuit',
  p14c_xl: '#widgetCrossLayer12x12',
  spec14: '#widgetSpectroscopy',
  exta: '#widgetClassicalScattering',
  obsd: '#widgetObservableDimensionality',
  extb: '#widgetWhiteningCrucible',
  extd: '#widgetFrankenstein',
  extf: '#widgetMangaInference',
  exte: '#widgetMinimalNetworks',
  p15sym: '#widgetPhase15ParitySymmetry',
  p16state: '#widgetUniversalStateSpace',
};

export function driveWidget(target, action, arg = '', scroll = true) {
  const sel = TARGET_SELECTOR[target];
  if (scroll && sel) {
    const el = document.querySelector(sel);
    if (el) {
      const r = el.getBoundingClientRect();
      if (r.top < 56 || r.top > window.innerHeight * 0.68) {
        el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    }
  }
  window.dispatchEvent(
    new CustomEvent('gjepa:drive', {
      detail: { target, action, arg },
    })
  );
}

let modalEl = null;

function ensureSpecimenModal() {
  if (modalEl) return modalEl;
  modalEl = document.createElement('div');
  modalEl.className = 'modal-backdrop';
  modalEl.id = 'gjepaSpecimenModal';
  modalEl.innerHTML = `
    <div class="modal-card" role="dialog" aria-modal="true" aria-labelledby="gsmTitle">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:14px;">
        <div>
          <div id="gsmKicker" style="font-size:10.5px;font-weight:600;letter-spacing:0.08em;text-transform:uppercase;color:var(--muted);">Held-Out Galaxy Specimen</div>
          <div id="gsmTitle" style="font-size:17px;font-weight:600;color:var(--ink);margin-top:2px;">SDSS Galaxy</div>
        </div>
        <button class="step-circle-btn" id="gsmClose" aria-label="Close">&times;</button>
      </div>
      <div id="gsmBody"></div>
    </div>
  `;
  document.body.appendChild(modalEl);
  modalEl.querySelector('#gsmClose').addEventListener('click', () => modalEl.classList.remove('open'));
  modalEl.addEventListener('click', (e) => {
    if (e.target === modalEl) modalEl.classList.remove('open');
  });
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && modalEl.classList.contains('open')) {
      modalEl.classList.remove('open');
    }
  });
  return modalEl;
}

export function openGalaxySpecimenModal(spec) {
  const modal = ensureSpecimenModal();
  modal.querySelector('#gsmKicker').textContent = spec.kicker || 'Held-Out Galaxy Specimen';
  modal.querySelector('#gsmTitle').textContent = spec.title || (spec.oid ? `SDSS …${String(spec.oid).slice(-7)}` : 'Galaxy Specimen');

  let mediaHtml = '';
  if (spec.imgSrc && spec.decalsSrc) {
    mediaHtml = `
      <div style="display:flex;gap:10px;flex-shrink:0;">
        <div style="text-align:center;">
          <img src="${spec.imgSrc}" alt="SDSS 2.5m" style="width:108px;height:108px;border-radius:8px;object-fit:cover;background:#0b0d12;border:1px solid var(--line);display:block;"/>
          <div style="font-size:10.5px;color:var(--muted);margin-top:4px;">SDSS 2.5m (<em>gri</em>)</div>
        </div>
        <div style="text-align:center;">
          <img src="${spec.decalsSrc}" alt="Blanco 4m DECaLS" style="width:108px;height:108px;border-radius:8px;object-fit:cover;background:#0b0d12;border:1px solid var(--line);display:block;"/>
          <div style="font-size:10.5px;color:var(--accent);font-weight:600;margin-top:4px;">Blanco 4m (<em>grz</em>)</div>
        </div>
      </div>
    `;
  } else if (spec.imgSrc) {
    mediaHtml = `<img src="${spec.imgSrc}" alt="Galaxy cutout" style="width:118px;height:118px;border-radius:8px;object-fit:cover;background:#0b0d12;border:1px solid var(--line);flex-shrink:0;"/>`;
  } else if (typeof spec.gi === 'number') {
    const col = spec.gi % 32;
    const row = Math.floor(spec.gi / 32);
    const sz = 112;
    mediaHtml = `<div style="width:${sz}px;height:${sz}px;border-radius:8px;flex-shrink:0;border:1px solid var(--line);background-color:#0b0d12;background-image:url('/figures/plate_sprites.webp');background-size:${32 * sz}px ${32 * sz}px;background-position:-${col * sz}px -${row * sz}px;"></div>`;
  }

  const rowsHtml = (spec.metrics || [])
    .map(
      (m) => `
      <div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid var(--line);font-size:12px;">
        <span style="color:var(--muted);">${m.label}</span>
        <span style="font-family:var(--mono);color:var(--ink);font-weight:500;">${m.value}</span>
      </div>`
    )
    .join('');

  const votesHtml = (spec.votes || [])
    .map(
      (v) => `
      <div class="vote-bar-row">
        <span style="color:var(--ink-body);">${v.label}</span>
        <div class="vote-bar-track"><div class="vote-bar-fill" style="width:${Math.round(v.frac * 100)}%;background:${v.color || 'var(--ink)'};"></div></div>
        <span style="font-family:var(--mono);font-size:11.5px;text-align:right;color:var(--muted);">${Math.round(v.frac * 100)}%</span>
      </div>`
    )
    .join('');

  const actions = [];
  if (typeof spec.gi === 'number' && spec.gi >= 0 && spec.gi < 1024) {
    actions.push(`<button class="chip active" id="gsmOpenPlate">Inspect in Almagest &middot; The Plate &rarr;</button>`);
  }
  if (typeof spec.neuronIdx === 'number') {
    actions.push(`<button class="chip" id="gsmOpenNeuron">Open Neuron #${spec.neuronIdx} radial map &rarr;</button>`);
  }

  const body = modal.querySelector('#gsmBody');
  body.innerHTML = `
    <div style="display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap;">
      ${mediaHtml}
      <div style="flex:1;min-width:210px;">
        ${spec.prose ? `<p style="font-family:var(--serif);font-size:16px;line-height:1.5;color:var(--ink);margin:0 0 10px;">${spec.prose}</p>` : ''}
        ${rowsHtml ? `<div>${rowsHtml}</div>` : ''}
      </div>
    </div>
    ${votesHtml ? `<div style="margin-top:14px;padding-top:10px;border-top:1px solid var(--line);"><div style="font-size:10.5px;font-weight:600;letter-spacing:0.06em;text-transform:uppercase;color:var(--muted);margin-bottom:6px;">Citizen-Science Volunteer Votes</div>${votesHtml}</div>` : ''}
    ${actions.length ? `<div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:16px;padding-top:12px;border-top:1px solid var(--line);">${actions.join('')}</div>` : ''}
  `;

  const plateBtn = body.querySelector('#gsmOpenPlate');
  if (plateBtn) {
    plateBtn.addEventListener('click', () => {
      modal.classList.remove('open');
      driveWidget('plate', 'select', String(spec.gi), true);
    });
  }
  const neuronBtn = body.querySelector('#gsmOpenNeuron');
  if (neuronBtn) {
    neuronBtn.addEventListener('click', () => {
      modal.classList.remove('open');
      driveWidget('uno', 'neuron', `${spec.modelKey || 'c4_lejepa_d4'}:${spec.neuronIdx}`, true);
    });
  }

  modal.classList.add('open');
}

export function bindGlobalProseDrivers() {
  document.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-drive]');
    if (!btn) return;
    e.preventDefault();
    const raw = btn.getAttribute('data-drive') || '';
    const parts = raw.split(':');
    const target = parts[0];
    const action = parts[1] || '';
    const arg = parts.slice(2).join(':');
    driveWidget(target, action, arg, true);
  });
}
