/**
 * UnifiedNeuronObservatory.js — Flagship All-in-One 9-Model, 4,480-Neuron Observatory.
 *
 * Unifies into ONE cohesive instrument across ALL 9 MODELS and ALL 4,480 NEURONS:
 *   1. Architecture-Adaptive 3D Neural Network & Layer-Pathway Explorer:
 *        - ViT-S/16 (True LeJEPA, MoCo-v3, No-SIGReg, I-JEPA, MAE: 16x16 patches -> 12 blocks -> 384 neurons)
 *        - ViT-S/14 (DINOv2: 16x16 grid -> 12 SwiGLU blocks -> 384 neurons)
 *        - ConvNeXt 3D Spatial Pyramid (Zoobot ConvNeXt-S 768-D & ConvNeXt-N 640-D: 4 pyramid stages -> output slab)
 *        - MaxViT 3D Hybrid Pyramid (Zoobot MaxViT-S 768-D: Stem + 4 MBConv/Block-Attn/Grid-Attn stages -> 768 neurons)
 *   2. Live Spatial Receptive-Field Heatmap overlaid on the neuron's #1 Maximally Activating Real SDSS Galaxy
 *      + Plain-English Functional Explanation + Physical/Pixel Shape-Primitive Tuning Profile.
 *   3. Top-6 Maximally Activating (+ Pole) & Top-6 Opposing (- Pole) Real SDSS Galaxies (with Star-Filter toggle).
 *   4. Live Dynamic Goodfire Radial Firing-Spectrum Wheel (100% -> 50% -> 20% -> 10% -> 5%) for ANY clicked neuron,
 *      classifying former "floor" firings directly into their discovered FITS-pixel & continuum geometric categories
 *      (leaving < 1–2% true low-SNR noise residual), with an instant toggle to compare against Naive Human GZ2 Labels.
 */

import { decodeAlmagestBinary } from './AlmagestPlateStudio.js';
import { openGalaxySpecimenModal } from './GalaxySpecimenModal.js';

const WEDGE_PALETTE = [
  '#8c2d19', // 0: Bullseye primary physical prototype (deep brick)
  '#c86d3b', // 1: Close sibling geometry (terracotta)
  '#1e4d7b', // 2: Disc / structural axis (prussian blue)
  '#2f855a', // 3: Inner pixel / halo geometry (emerald)
  '#3b82a6', // 4: Continuum oval / spiral transition (cerulean)
  '#7c5295', // 5: Companion dipole / asymmetry (plum)
  '#b7791f', // 6: Optical colour / nuclear flux / scale (ochre)
  '#cbd5e1', // 7: True unresolved low-SNR noise (<2%)
];

const SHORT_PRIM_NAMES = [
  'Razor-thin needles (b/a < 0.26)',
  'High-elongation spindles (0.26–0.42)',
  'Moderately inclined discs (0.42–0.62)',
  'Mild continuum ovals (0.62–0.82)',
  'Isotropic round cores (b/a > 0.82)',
  'Inner pixel bar/spindle in round halo',
  'Two-source companion / star dipole',
  'Strong face-on stellar bar',
  'Open / loose spiral arms',
  'Tightly wound spiral / ring',
  'Faint continuum spiral / disc',
  'Bulge-less pure flat disc',
  'Prominent central bulge + disc',
  'Smooth concentrated elliptical',
  'Extended large angular halo',
  'Compact small angular source',
  'High-flux bright nucleus',
  'Blue star-forming optical colour',
  'Dust-reddened / high g−i gradient',
  'Asymmetric tidal / point spike',
];

const ARCH_STAGES = {
  vit16: {
    badge: '12-Block Vision Transformer (ViT-S/16 · 256 tokens × 384-D)',
    inLabel: '16×16 Input Patches',
    stages: Array.from({ length: 12 }, (_, b) => ({
      id: `b${b}`,
      short: b === 6 ? 'b6 (Core16)' : `b${b}`,
      title:
        b === 0
          ? 'Block 0 · Local Patch Edge & Contrast Bank'
          : b === 6
            ? 'Block 6 · 16-D Semantic Core Bottleneck (95% Causal Sufficiency)'
            : b === 10
              ? 'Block 10 · Peak Linear Morphology Readout Layer'
              : b === 11
                ? 'Block 11 · Final SSL Projector Interface (1,536-D GELU MLP)'
                : `Transformer Block ${b} · 6-Head Self-Attention + 1,536-D GELU MLP`,
      desc:
        b < 3
          ? 'Extracts local oriented pixel gradients, sky-background contrast, and g−i colour ratios across the 16×16 token grid.'
          : b <= 7
            ? 'Aggregates multi-patch galaxy geometry into the low-rank 16-D morphological subspace while suppressing empty-sky tokens.'
            : 'Refines global disc inclination, central bulge concentration, and spiral/bar parity into the 384 output neurons.',
      half: b === 6 ? 0.52 : 0.58,
      thick: 0.04,
      isCore: b === 6,
    })),
  },
  vit14: {
    badge: '12-Block Natural-Image ViT (DINOv2 ViT-S/14 · SwiGLU · 384-D)',
    inLabel: '14×14 Patch Grid',
    stages: Array.from({ length: 12 }, (_, b) => ({
      id: `b${b}`,
      short: b === 6 ? 'b6' : `b${b}`,
      title: `DINOv2 Block ${b} · 6-Head Attention + SwiGLU FFN`,
      desc:
        b < 4
          ? 'Pretrained on 142M terrestrial images (LVD-142M): detects generic Gabor edges, colour gradients, and high-contrast blobs.'
          : 'Transfers general visual symmetry, elongation, and texture curvature zero-shot onto astronomical cutouts.',
      half: 0.57,
      thick: 0.04,
      isCore: b === 6,
    })),
  },
  convnext: {
    badge: '4-Stage Hierarchical ConvNeXt Pyramid (7×7 Depthwise Conv)',
    inLabel: '256² gri Cutout',
    stages: [
      {
        id: 'stem',
        short: 'Stem 64²',
        title: 'Patchify Conv Stem (4×4 stride-4 · 64×64 spatial)',
        desc: 'Converts raw gri FITS pixels into high-resolution local stellar & dust gradient maps.',
        half: 0.66,
        thick: 0.06,
      },
      {
        id: 's1',
        short: 'Stage 1',
        title: 'ConvNeXt Stage 1 (64×64 spatial · 3× 7×7 Depthwise Blocks)',
        desc: 'Captures fine inner-core bars, dust lanes, and point-source diffraction spikes at full spatial resolution.',
        half: 0.60,
        thick: 0.09,
      },
      {
        id: 's2',
        short: 'Stage 2',
        title: 'ConvNeXt Stage 2 (32×32 spatial · Downsampled 2× Channels)',
        desc: 'Combines local spiral arm segments and inner bulge-to-disc contrast across intermediate scales.',
        half: 0.50,
        thick: 0.12,
      },
      {
        id: 's3',
        short: 'Stage 3 (Core)',
        title: 'ConvNeXt Stage 3 (16×16 spatial · Deepest 9/27-Block Semantic Stage)',
        desc: 'Primary morphological computation bank trained on Galaxy Zoo decision trees: separates bars, arm count, and winding.',
        half: 0.41,
        thick: 0.18,
        isCore: true,
      },
      {
        id: 's4',
        short: 'Stage 4',
        title: 'ConvNeXt Stage 4 (8×8 spatial · Global Morphological Representation)',
        desc: 'Integrates whole-galaxy symmetry, tidal disturbance, and ellipticity prior to global average pooling.',
        half: 0.32,
        thick: 0.22,
      },
    ],
  },
      maxvit: {
    badge: '4-Stage Hybrid Multi-Axis Vision Transformer (MBConv + Block + Grid Attention)',
    inLabel: '256² gri Cutout',
    stages: [
      {
        id: 'stem',
        short: 'Conv Stem',
        title: '2-Layer 3×3 Conv Stem (64×64 spatial)',
        desc: 'Extracts translation-equivariant local isophote edges before multi-axis attention stages.',
        half: 0.66,
        thick: 0.06,
      },
      {
        id: 'm1',
        short: 'MaxStage 1',
        title: 'MaxViT Stage 1 · MBConv + Local Window + Global Grid Attention',
        desc: 'Couples local 7×7 window attention with sparse global grid attention across the full galaxy stamp.',
        half: 0.58,
        thick: 0.10,
      },
      {
        id: 'm2',
        short: 'MaxStage 2',
        title: 'MaxViT Stage 2 · 28×28 Multi-Axis Spatial Mixing',
        desc: 'Links opposing spiral arm arcs and companion galaxies across distant quadrants of the cutout.',
        half: 0.49,
        thick: 0.13,
      },
      {
        id: 'm3',
        short: 'MaxStage 3',
        title: 'MaxViT Stage 3 · 14×14 Deep Hybrid Semantic Bank',
        desc: 'Deepest hybrid convolution + attention stage where bar, spiral, and merger features crystallise.',
        half: 0.40,
        thick: 0.18,
        isCore: true,
      },
      {
        id: 'm4',
        short: 'MaxStage 4',
        title: 'MaxViT Stage 4 · 7×7 Global Pooled Readout Stage (768-D)',
        desc: 'Final 768-dimensional morphological representation feeding the Dirichlet Galaxy Zoo tree head.',
        half: 0.32,
        thick: 0.22,
      },
    ],
  },
  cct: {
    badge: 'Compact Convolutional Transformer (2-Stage ConvTokeniser + 4 Blocks + SequencePooling · 128-D)',
    inLabel: '128² Galaxy Crop',
    stages: [
      {
        id: 'ctok',
        short: 'ConvTok',
        title: '2-Stage Convolutional Tokeniser (3×3 Conv + MaxPool → 8×8 = 64 Tokens)',
        desc: 'Replaces rigid 16×16 patch slicing with translation-equivariant local 3×3 convolutions and max-pooling.',
        half: 0.64,
        thick: 0.08,
      },
      {
        id: 'cb0',
        short: 'Block 0',
        title: 'CCT Transformer Block 0 · 4-Head Self-Attention + StochasticDepth',
        desc: 'Compares local convolutional ridge tokens across inner core and outer disc annuli.',
        half: 0.56,
        thick: 0.06,
      },
      {
        id: 'cb1',
        short: 'Block 1 (Core16)',
        title: 'CCT Transformer Block 1 · Mid-Layer 16-D Causal Core',
        desc: 'Primary morphological bottleneck: erasing Core-16 here collapses downstream featured readout to 0.56 AUC.',
        half: 0.50,
        thick: 0.09,
        isCore: true,
      },
      {
        id: 'cb2',
        short: 'Blocks 2–3',
        title: 'CCT Transformer Blocks 2–3 · Global Azimuthal & Bar Integration',
        desc: 'Couples inner bar quadrupoles with outer spiral winding and bulge prominence.',
        half: 0.46,
        thick: 0.10,
      },
      {
        id: 'spool',
        short: 'SeqPool',
        title: 'Learned SequencePooling Gate · softmax(Linear(1)(x))ᵀx → 128-D',
        desc: 'Automatically concentrates >92% of pooling weight onto central galaxy starlight tokens, silencing outer sky noise.',
        half: 0.36,
        thick: 0.14,
      },
    ],
  },
  cvt: {
    badge: '3-Stage Convolutional Vision Transformer (Depthwise-Separable Q/K/V Conv Attention · 128-D)',
    inLabel: '128² Galaxy Crop',
    stages: [
      {
        id: 'cvs1',
        short: 'Stage 1 (32²)',
        title: 'CvT Stage 1 · 7×7 ConvEmbed + 5×5 Depthwise-Separable Q/K/V Attention',
        desc: 'Builds local spatial translation equivariance directly into Q, K, and V convolutional projections at 32×32 resolution.',
        half: 0.64,
        thick: 0.08,
      },
      {
        id: 'cvs2',
        short: 'Stage 2 (Core16)',
        title: 'CvT Stage 2 · 16×16 Spatial Grid + Strided K/V SepConv Attention (64-ch)',
        desc: 'Mid-hierarchy 16-D semantic bottleneck where multi-scale spiral pitch and disc tilt emerge.',
        half: 0.51,
        thick: 0.13,
        isCore: true,
      },
      {
        id: 'cvs3',
        short: 'Stage 3 (8²)',
        title: 'CvT Stage 3 · 8×8 Token Pyramid + Full-Rank SepConv Self-Attention (128-ch)',
        desc: 'Integrates whole-galaxy m=2 bar/spiral symmetry and companion dipoles across all 64 spatial tokens.',
        half: 0.40,
        thick: 0.17,
      },
      {
        id: 'cvpool',
        short: 'Gate Pool',
        title: 'Foreground Attention Pooling Gate → 128-D Output',
        desc: 'Pools the 8×8 Stage-3 spatial hierarchy into the 128-dimensional galaxy representation.',
        half: 0.32,
        thick: 0.20,
      },
    ],
  },
  resnet: {
    badge: '4-Stage Residual Bottleneck CNN Pyramid (ResNet-18 / ResNet-50)',
    inLabel: '128² gri Cutout',
    stages: [
      {
        id: 'rstem',
        short: '7×7 Stem',
        title: '7×7 Stride-2 Conv Stem + 3×3 MaxPool',
        desc: 'Extracts oriented colour edges, nuclear flux peaks, and bright-star diffraction spikes.',
        half: 0.66,
        thick: 0.06,
      },
      {
        id: 'rl1',
        short: 'Layer 1–2',
        title: 'ResNet Residual Stages 1–2 (32×32 → 16×16 Bottlenecks)',
        desc: 'Assembles local dust lanes, inner bar ridges, and star-forming spiral arm clumps via skip connections.',
        half: 0.54,
        thick: 0.11,
      },
      {
        id: 'rl3',
        short: 'Layer 3 (Core)',
        title: 'ResNet Residual Stage 3 (8×8 Deep Bottleneck Bank)',
        desc: 'Deepest spatial bottleneck stack where global axis ratio, bulge prominence, and spiral arms separate.',
        half: 0.42,
        thick: 0.17,
        isCore: true,
      },
      {
        id: 'rl4',
        short: 'Layer 4 + Pool',
        title: 'ResNet Stage 4 + Global AvgPool / Dense Adapter',
        desc: 'Final translation-pooled residual representation (256-D fine-tuned GZ2 adapter or 512-D ImageNet trunk).',
        half: 0.32,
        thick: 0.22,
      },
    ],
  },
  mobilenet: {
    badge: 'Inverted-Residual & Squeeze-and-Excitation Pyramid (MobileNetV3-Large · 256-D)',
    inLabel: '128² gri Cutout',
    stages: [
      {
        id: 'mbs0',
        short: 'h-swish Stem',
        title: '3×3 Hard-Swish Conv Stem',
        desc: 'Lightweight depthwise edge and optical g−i colour extractor.',
        half: 0.64,
        thick: 0.06,
      },
      {
        id: 'mbs1',
        short: 'MBConv 1–2',
        title: 'Inverted Residual Blocks (3×3 & 5×5 Depthwise Separable)',
        desc: 'Expands local channel capacity inside each block while keeping inter-block residual streams compact.',
        half: 0.53,
        thick: 0.11,
      },
      {
        id: 'mbs2',
        short: 'SE Core Stage',
        title: 'Squeeze-and-Excitation Morphological Stage (5×5 Depthwise + Channel Gating)',
        desc: 'Global channel-excitation gates weight overall galaxy colour, concentration, and elongation.',
        half: 0.41,
        thick: 0.16,
        isCore: true,
      },
      {
        id: 'mbs3',
        short: 'Pool + Dense',
        title: 'Global Average Pool + 256-D Morphological Adapter',
        desc: 'Compact 256-dimensional output representation.',
        half: 0.32,
        thick: 0.20,
      },
    ],
  },
};

function decodeRf8To16(hex64) {
  const m8 = new Float32Array(64);
  for (let i = 0; i < 64; i++) {
    const v = parseInt(hex64[i] || '0', 16);
    m8[i] = (Number.isFinite(v) ? v : 0) / 15.0;
  }
  // Smooth bilinear upsampling from 8x8 to 16x16
  const m16 = Array.from({ length: 16 }, () => new Float32Array(16));
  for (let r = 0; r < 16; r++) {
    const gr = Math.min(7, Math.max(0, (r + 0.5) * 0.5 - 0.5));
    const r0 = Math.floor(gr),
      r1 = Math.min(7, r0 + 1),
      fr = gr - r0;
    for (let c = 0; c < 16; c++) {
      const gc = Math.min(7, Math.max(0, (c + 0.5) * 0.5 - 0.5));
      const c0 = Math.floor(gc),
        c1 = Math.min(7, c0 + 1),
        fc = gc - c0;
      const v00 = m8[r0 * 8 + c0],
        v01 = m8[r0 * 8 + c1],
        v10 = m8[r1 * 8 + c0],
        v11 = m8[r1 * 8 + c1];
      m16[r][c] = (1 - fr) * ((1 - fc) * v00 + fc * v01) + fr * ((1 - fc) * v10 + fc * v11);
    }
  }
  return m16;
}

function polarArcPath(r, a1, a2) {
  const x1 = r * Math.cos(a1),
    y1 = -r * Math.sin(a1);
  const x2 = r * Math.cos(a2),
    y2 = -r * Math.sin(a2);
  const large = Math.abs(a2 - a1) > Math.PI ? 1 : 0;
  // Clockwise on screen (a2 < a1 with y = -r*sin(a)) requires sweep-flag = 1
  return `M ${x1.toFixed(3)} ${y1.toFixed(3)} A ${r} ${r} 0 ${large} 1 ${x2.toFixed(3)} ${y2.toFixed(3)}`;
}

export function mountUnifiedNeuronObservatory(container, neuronMeta, neuronBinBuf, plateMeta, plateBinBuf, deep384Data) {
  if (!container || !neuronMeta || !neuronBinBuf || !plateMeta || !plateBinBuf) return;

  const Z_I8 = new Int8Array(neuronBinBuf);
  const B = decodeAlmagestBinary(plateMeta, plateBinBuf);
  const N = neuronMeta.n_galaxies; // 1024
  const MODELS = neuronMeta.models;
  const PRIMS = neuronMeta.geom_primitives || SHORT_PRIM_NAMES;
  const GZ2_CLS = neuronMeta.gz2_classes;
  const GALS = plateMeta.galaxies;
  const sp = plateMeta.sprite;

  // Precompute population counts of each of the 20 geometric primitives across the 1,024 galaxies
  const primCounts = new Int32Array(20);
  for (let gi = 0; gi < N; gi++) {
    const mask = B.geom_mask[gi];
    for (let p = 0; p < 20; p++) {
      if ((mask >>> p) & 1) primCounts[p]++;
    }
  }

  // Helper to find top neuron in a model for a given primitive index (or star hijack)
  function findBestNeuron(mi, targetPrim, wantStar = false) {
    const m = MODELS[mi];
    let bestId = 0,
      bestScore = -1;
    for (let j = 0; j < m.dim; j++) {
      const [pIdx, , auc, , star] = m.neurons[j];
      if (wantStar) {
        if (star && auc > bestScore) {
          bestScore = auc;
          bestId = j;
        }
      } else if (targetPrim === null || pIdx === targetPrim) {
        if (!star && auc > bestScore) {
          bestScore = auc;
          bestId = j;
        }
      }
    }
    return bestId;
  }

  // Curate 7 diverse showcase neurons per model so every model has instant 1-click landmarks!
  const modelShowcases = MODELS.map((m, mi) => {
    if (m.key === 'c4_lejepa_d4') {
      return [
        [19, 'Edge-On Needle (#19)'],
        [307, 'Compact Scale (#307)'],
        [207, 'Round Core (#207)'],
        [173, 'Blue Disc (#173)'],
        [242, 'Bright Nucleus (#242)'],
        [339, 'Dust / Inclined (#339)'],
        [findBestNeuron(mi, null, true), '★ Star-Hijack Tail'],
      ];
    }
    const used = new Set();
    const picks = [];
    const wantGroups = [
      [[0, 1], 'Elongation Spindle'],
      [[7, 5], 'Stellar Bar / Inner Bar'],
      [[8, 9, 10], 'Spiral Arms'],
      [[4, 13], 'Round / Elliptical'],
      [[17, 18], 'Optical Colour'],
      [[14, 16], 'Halo / Bright Core'],
    ];
    for (const [cands, tag] of wantGroups) {
      let bestJ = -1,
        bestA = -1;
      for (let j = 0; j < m.dim; j++) {
        const [pIdx, , auc, , star] = m.neurons[j];
        if (!star && !used.has(j) && cands.includes(pIdx) && auc > bestA) {
          bestA = auc;
          bestJ = j;
        }
      }
      if (bestJ >= 0) {
        used.add(bestJ);
        picks.push([bestJ, `${tag} (#${bestJ})`]);
      }
    }
    // Fill remaining with highest-AUC clean neurons
    while (picks.length < 6) {
      let bestJ = 0,
        bestA = -1;
      for (let j = 0; j < m.dim; j++) {
        if (!used.has(j) && !m.neurons[j][4] && m.neurons[j][2] > bestA) {
          bestA = m.neurons[j][2];
          bestJ = j;
        }
      }
      used.add(bestJ);
      picks.push([bestJ, `Top Unit (#${bestJ})`]);
    }
    const starJ = findBestNeuron(mi, null, true);
    if (!used.has(starJ) && m.neurons[starJ]?.[4]) {
      picks.push([starJ, `★ Star-Hijack (#${starJ})`]);
    }
    return picks;
  });

  // State
  let selMi = 0;
  let selNid = 19;
  let selStage = 6;
  let poleFlip = 1; // 1 = neuron's primary pole, -1 = opposite pole
  let filterStars = true;
  let showRfOverlay = true;
  let wheelMode = 'geom'; // 'geom' (Resolved Physical + FITS Pixel Geometry) | 'gz2' (Naive Human GZ2 Labels)
  let isolatedWedge = null;
  let primFilter = 'all';
  let activeTourIdx = 0;

  // 3D Orbit Camera State
  let yaw = -0.55;
  let pitch = 0.27;
  let dragging = false;
  let downX = 0,
    downY = 0,
    lx = 0,
    ly = 0;

  function findModelIdx(key, fallback = 0) {
    const idx = MODELS.findIndex((x) => x.key === key);
    return idx >= 0 ? idx : fallback;
  }

  const TOURS = [
    {
      label: 'Edge-on needle (#19 · LeJEPA)',
      apply: () => {
        selMi = findModelIdx('c4_lejepa_d4', 0);
        selNid = 19;
        selStage = 6;
        poleFlip = 1;
        wheelMode = 'geom';
      },
      explain:
        'Neuron #19 in LeJEPA concentrates its receptive field on central starlight patches, peaks on razor-thin edge-on needles, and broadens smoothly outward across tilted ovals with under 1% unresolved noise.',
    },
    {
      label: 'Rescued hybrid CCT-JEPA (label-free)',
      apply: () => {
        selMi = findModelIdx('diss_cct_v2_lejepa', 0);
        selNid = findBestNeuron(selMi, 0);
        selStage = 2;
        poleFlip = 1;
        wheelMode = 'geom';
      },
      explain:
        'Trained completely label-free with LeJEPA + SIGReg, our rescued 2024 Compact Convolutional Transformer (CCT-JEPA) focuses its SequencePooling gate onto central galaxy starlight and forms crisp monosemantic spindle and spiral units.',
    },
    {
      label: 'Rescued 3-stage CvT-JEPA vs. 2024 ResNet-50',
      apply: () => {
        selMi = findModelIdx('diss_cvt_v2_lejepa', 0);
        selNid = findBestNeuron(selMi, 8);
        selStage = 1;
        poleFlip = 1;
        wheelMode = 'geom';
      },
      explain:
        'CvT-JEPA builds depthwise-separable convolutions directly into Q/K/V attention across three spatial pyramid stages (32×32 → 16×16 → 8×8), discovering clean spiral and bar units without a single volunteer vote.',
    },
    {
      label: 'Stellar bar pyramid (Zoobot ConvNeXt)',
      apply: () => {
        selMi = findModelIdx('zoobot_convnext_small', 0);
        selNid = findBestNeuron(selMi, 7);
        selStage = 3;
        poleFlip = 1;
        wheelMode = 'geom';
      },
      explain:
        'Zoobot ConvNeXt-Small transforms the 3-D view into a four-stage spatial-channel pyramid (64×64 down to 8×8, expanding to 768 channels), isolating face-on stellar bars directly.',
    },
    {
      label: 'Terrestrial DINOv2 & ImageNet ResNet transfer',
      apply: () => {
        selMi = findModelIdx('dinov2_vits14', 0);
        selNid = findBestNeuron(selMi, 0);
        selStage = 6;
        poleFlip = 1;
        wheelMode = 'geom';
      },
      explain:
        'Trained solely on everyday terrestrial photographs, Meta’s DINOv2 (and frozen ImageNet ResNet-50/18) still transfers clean elongation and optical colour detectors onto telescope images.',
    },
    {
      label: 'Human votes vs. FITS pixel geometry (#207)',
      apply: () => {
        selMi = findModelIdx('c4_lejepa_d4', 0);
        selNid = 207;
        selStage = 6;
        poleFlip = 1;
        wheelMode = 'gz2';
      },
      explain:
        'Under coarse human Galaxy Zoo labels, hollow grey dots appear to form an ambiguous floor. Toggle the wheel to color by pixel geometry to watch >99% of them fill in as round cores, inner pixel bars, and two-source dipoles.',
    },
  ];

  // Dynamically group all available models (9 or 18) by family!
  const famMap = new Map();
  MODELS.forEach((m, mi) => {
    const f = m.family || 'Models';
    if (!famMap.has(f)) famMap.set(f, []);
    famMap.get(f).push(mi);
  });
  const FAMILIES = Array.from(famMap.entries());
  const totalNeuronsCount = MODELS.reduce((acc, m) => acc + (m.dim || 0), 0);

  container.innerHTML = `
    <div class="fig-shell">
      <div class="fig-header">
        <div>
          <h3 class="fig-title" id="unoMainTitle">Five neurons in LeJEPA</h3>
          <p class="fig-sub">
            Every strong firing across 1,024 held-out galaxies (<strong>${totalNeuronsCount.toLocaleString()} output neurons across all ${MODELS.length} architectures</strong>). The centre is each neuron&rsquo;s maximum, concentric rings mark fractions of it, and colour shows physical geometry. Click any of the five showcase wheels &mdash; or any neuron dot on the 3-D output layer &mdash; to inspect it.
          </p>
        </div>
        <div id="unoModelBar" style="display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center;"></div>
      </div>

      <!-- GOODFIRE SIGNATURE: Unboxed 5-Neuron Radial Small-Multiples Strip -->
      <div class="gf-5strip" id="unoFiveStrip"></div>

      <!-- LIVE RADIAL FIRING WHEEL STAGE (Directly visible above the fold of the observatory!) -->
      <div style="margin-bottom:28px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
          <div>
            <div style="display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;">
              <h4 style="margin:0;font-family:var(--serif);font-size:21px;font-weight:500;color:var(--ink);" id="unoWheelTitle">Edge-on needle neuron</h4>
              <span id="unoWheelMeta" style="font-size:12.5px;color:var(--muted);">LeJEPA &middot; neuron 19</span>
            </div>
          </div>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            <div class="seg-group">
              <button class="seg-btn active" data-wmode="geom">color by pixel geometry</button>
              <button class="seg-btn" data-wmode="gz2">color by human votes</button>
            </div>
            <button class="chip" id="unoOpenFullMap" style="font-size:11.5px;">Open full map &nearr;</button>
          </div>
        </div>

        <div style="display:grid;grid-template-columns:1.18fr 0.82fr;gap:24px;align-items:start;" class="ap-grid">
          <div>
            <svg id="unoWheelSvg" viewBox="-1.68 -1.28 3.36 2.56" style="width:100%;height:auto;display:block;margin:0 auto;"></svg>
            <div style="text-align:right;font-size:11.5px;color:var(--muted);margin-top:4px;">
              Hover a dot to inspect its galaxy &amp; FITS pixels &middot; hollow dots are unresolved by GZ2 &middot; click a label to isolate
            </div>
            <div id="unoWheelPills" style="display:none;"></div>
          </div>

          <div>
            <div class="hover-galaxy-box" id="unoHoverGalaxy" style="margin-bottom:14px;"></div>

            <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px;">
              <strong style="font-size:12.5px;color:var(--ink);">Broadening from centre to rim</strong>
              <span style="font-size:11px;color:var(--muted);">spread (bits)</span>
            </div>
            <div id="unoSpectrumBars"></div>
            <div id="unoWheelSummaryBox" style="margin-top:12px;padding-top:10px;border-top:1px solid var(--line);font-size:12.5px;line-height:1.56;color:var(--muted);"></div>
          </div>
        </div>
      </div>

      <!-- COMPACT NEURON NAVIGATION & 3D ARCHITECTURE PATHWAY -->
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;padding:10px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line);">
        <div id="unoShowcaseChips" style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;"></div>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
          <select id="unoPrimFilter" class="chip" style="font-size:11.5px;padding:4.5px 26px 4.5px 10px;">
            <option value="all">All detected shapes</option>
            ${PRIMS.map((p, pi) => `<option value="${pi}">${p.split('(')[0].trim()}</option>`).join('')}
            <option value="star">Star-hijacked units</option>
          </select>
          <button id="unoPrevN" class="step-circle-btn" title="Previous matching neuron">&lsaquo;</button>
          <label style="font-size:12px;font-family:var(--mono);color:var(--ink);">
            #<input id="unoNidInput" type="number" min="0" max="383" value="19" style="width:54px;font-family:var(--mono);font-size:12px;padding:3px 5px;margin-left:2px;border-radius:6px;border:1px solid var(--line-strong);background:var(--bg);color:var(--ink);" />
            <span id="unoDimMax" style="color:var(--muted);">/ 383</span>
          </label>
          <button id="unoNextN" class="step-circle-btn" title="Next matching neuron">&rsaquo;</button>
          <button id="unoFlipPole" class="chip" style="padding:4px 10px;font-size:11.5px;">Flip pole (+/&minus;)</button>
        </div>
      </div>

      <!-- STAGE 1: 3D Architecture & Pathway Canvas (Self-Contained Dark Card — Zero White Void!) + Receptive Field Card -->
      <div class="ap-grid" style="display:grid;grid-template-columns:1.25fr 0.75fr;gap:20px;align-items:start;margin-bottom:22px;">
        <div style="background:#11141c;border-radius:11px;overflow:hidden;border:1px solid rgba(255,255,255,0.08);">
          <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 13px;background:#171b24;color:#e2e8f0;font-size:11.5px;">
            <span id="unoArchBadge" style="font-weight:600;color:#9ec5fe;"></span>
            <button id="unoResetCam" style="background:rgba(255,255,255,0.09);color:#e2e8f0;border:1px solid rgba(255,255,255,0.18);border-radius:5px;padding:2px 9px;font-size:11px;cursor:pointer;">Reset 3D view</button>
          </div>
          <canvas id="uno3dCanvas" width="760" height="445" style="width:100%;height:auto;background:#11141c;cursor:grab;display:block;"></canvas>
          <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;padding:8px 13px;background:#151922;border-top:1px solid rgba(255,255,255,0.06);font-size:11px;color:rgba(226,232,240,0.78);">
            <span>Drag to orbit &middot; click any layer slab or output neuron dot</span>
            <span><span style="color:#57c993;">&bull;</span> Clean &nbsp;<span style="color:#f06e5f;">&bull;</span> Star tail &nbsp;<span style="color:#ff9b54;">&bull;</span> Active</span>
          </div>
        </div>

        <div id="unoIdentityCard" style="display:flex;flex-direction:column;justify-content:space-between;"></div>
      </div>

      <!-- STAGE 2: Maximally Activating (+ Pole) & Opposing (- Pole) Real SDSS Galaxies -->
      <div style="padding-top:14px;border-top:1px solid var(--line);">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:12px;">
          <div>
            <strong style="font-size:14px;color:var(--ink);" id="unoExTitle">Strongest positive &amp; opposing held-out galaxies</strong>
            <div style="font-size:12px;color:var(--muted);">Click any cutout to inspect its FITS pixel measurements or open it in <em>The Plate</em>.</div>
          </div>
          <div style="display:flex;gap:8px;align-items:center;">
            <button id="unoToggleRf" class="chip active" style="font-size:11.5px;padding:4px 10px;">Receptive field: ON</button>
            <button id="unoToggleStarFilter" class="chip active" style="font-size:11.5px;padding:4px 10px;">Star-filtered</button>
          </div>
        </div>
        <div class="ap-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:20px;">
          <div>
            <div id="unoPosHeader" style="font-size:11.5px;font-weight:600;color:#8c2d19;margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;"></div>
            <div id="unoPosGrid" style="display:grid;grid-template-columns:repeat(6, minmax(0,1fr));gap:8px;"></div>
          </div>
          <div>
            <div id="unoNegHeader" style="font-size:11.5px;font-weight:600;color:#1e4d7b;margin-bottom:8px;text-transform:uppercase;letter-spacing:0.05em;"></div>
            <div id="unoNegGrid" style="display:grid;grid-template-columns:repeat(6, minmax(0,1fr));gap:8px;"></div>
          </div>
        </div>
      </div>

      <!-- GOODFIRE SIGNATURE: Dynamic Serif Takeaway + Quiet Story Stepper -->
      <div class="fig-takeaway" id="unoTakeaway"></div>
      <div class="fig-footer-bar">
        <span id="unoTourNote" style="max-width:680px;line-height:1.45;"></span>
        <div class="stepper-wrap">
          <span style="color:var(--muted);">Guided neurons</span>
          <button class="step-circle-btn" id="unoTourPrev" aria-label="Previous tour">&lsaquo;</button>
          <span id="unoTourCounter" style="font-family:var(--mono);font-size:11.5px;color:var(--ink);">1 / ${TOURS.length}</span>
          <button class="step-circle-btn" id="unoTourNext" aria-label="Next tour">&rsaquo;</button>
        </div>
      </div>
    </div>
  `;

  const mainTitle = container.querySelector('#unoMainTitle');
  const fiveStrip = container.querySelector('#unoFiveStrip');
  const tourNote = container.querySelector('#unoTourNote');
  const tourCounter = container.querySelector('#unoTourCounter');
  const takeawayEl = container.querySelector('#unoTakeaway');
  const modelBar = container.querySelector('#unoModelBar');
  const showChips = container.querySelector('#unoShowcaseChips');
  const primSel = container.querySelector('#unoPrimFilter');
  const nidInput = container.querySelector('#unoNidInput');
  const dimMaxEl = container.querySelector('#unoDimMax');
  const archBadge = container.querySelector('#unoArchBadge');
  const canvas = container.querySelector('#uno3dCanvas');
  const ctx = canvas.getContext('2d');
  const idCard = container.querySelector('#unoIdentityCard');
  const posHeader = container.querySelector('#unoPosHeader');
  const negHeader = container.querySelector('#unoNegHeader');
  const posGrid = container.querySelector('#unoPosGrid');
  const negGrid = container.querySelector('#unoNegGrid');
  const wheelTitle = container.querySelector('#unoWheelTitle');
  const wheelMeta = container.querySelector('#unoWheelMeta');
  const wheelSvg = container.querySelector('#unoWheelSvg');
  const hoverBox = container.querySelector('#unoHoverGalaxy');
  const specBars = container.querySelector('#unoSpectrumBars');
  const wheelSumBox = container.querySelector('#unoWheelSummaryBox');
  const btnRf = container.querySelector('#unoToggleRf');
  const btnStar = container.querySelector('#unoToggleStarFilter');

  function cleanModelName(nm) {
    return String(nm || '').replace(/^True\s+/i, '');
  }

  // Hit testing arrays on 3D canvas
  let neuronHitPts = [];
  let stageHitPts = [];

  function spriteStyle(gIdx, sizePx) {
    const bgW = sp.cols * sizePx;
    const bgH = sp.rows * sizePx;
    const bgX = -(gIdx % sp.cols) * sizePx;
    const bgY = -Math.floor(gIdx / sp.cols) * sizePx;
    return `width:${sizePx}px;height:${sizePx}px;background-image:url('${sp.url}');background-size:${bgW}px ${bgH}px;background-position:${bgX}px ${bgY}px;`;
  }

  function getMatchingNeurons() {
    const m = MODELS[selMi];
    const list = [];
    for (let j = 0; j < m.dim; j++) {
      const [pIdx, , , , star] = m.neurons[j];
      if (primFilter === 'all') list.push(j);
      else if (primFilter === 'star') {
        if (star) list.push(j);
      } else if (pIdx === Number(primFilter)) list.push(j);
    }
    return list.length ? list : [0];
  }

  function computeLiveNeuronAnalysis(miArg = selMi, nidArg = selNid, flipArg = poleFlip, modeArg = wheelMode) {
    const m = MODELS[miArg];
    const nTuple = m.neurons[nidArg]; // [primIdx, sign, geomAuc, core16Pct, starHijack, scale, rfHex64]
    const [primIdx, baseSign, geomAuc, core16Pct, starHijack, scale, rfHex64] = nTuple;
    const effSign = baseSign * flipArg;
    const rowOff = (m.offset + nidArg) * N;

    // Signed activation vector in sigma units across all 1,024 galaxies
    const zSigned = new Float32Array(N);
    let maxPos = 1e-5;
    for (let gi = 0; gi < N; gi++) {
      const v = Z_I8[rowOff + gi] * scale * effSign;
      zSigned[gi] = v;
      const isStar = B.votes[2 * N + gi] >= 64; // t01_star >= 25%
      if ((!filterStars || !isStar) && v > maxPos) maxPos = v;
    }
    if (maxPos <= 1e-4) {
      for (let gi = 0; gi < N; gi++) if (zSigned[gi] > maxPos) maxPos = zSigned[gi];
    }

    // Sort indices for Top-6 Positive and Top-6 Opposing galaxies
    const order = Array.from({ length: N }, (_, i) => i).filter((gi) => !filterStars || B.votes[2 * N + gi] < 64);
    order.sort((a, b) => zSigned[b] - zSigned[a]);
    const top6Pos = order.slice(0, 6);
    const top6Neg = order.slice(-6).reverse();

    // Exact live Mann-Whitney ROC AUC across all 20 physical+pixel primitives for this pole
    const rankOrder = Array.from({ length: N }, (_, i) => i).sort((a, b) => zSigned[a] - zSigned[b]);
    const ranks = new Float32Array(N);
    for (let r = 0; r < N; r++) ranks[rankOrder[r]] = r;

    const primScores = [];
    for (let p = 0; p < 20; p++) {
      const n1 = primCounts[p];
      const n0 = N - n1;
      if (n1 < 12 || n0 < 12) continue;
      let rSum = 0;
      for (let gi = 0; gi < N; gi++) {
        if ((B.geom_mask[gi] >>> p) & 1) rSum += ranks[gi];
      }
      const auc = (rSum - (n1 * (n1 - 1)) / 2) / (n1 * n0);
      primScores.push({ p, name: PRIMS[p], auc });
    }
    primScores.sort((a, b) => b.auc - a.auc);
    const topPosPrims = primScores.slice(0, 7);
    const topNegPrim = primScores[primScores.length - 1];

    const chosenPrims = topPosPrims.map((x) => x.p);
    const fallbackContinuum = [5, 6, 3, 2, 10, 17, 18];
    for (const fb of fallbackContinuum) {
      if (!chosenPrims.includes(fb) && chosenPrims.length < 7) chosenPrims.push(fb);
    }

    const wedges = chosenPrims.slice(0, 7).map((pId, wi) => ({
      pId,
      name: PRIMS[pId],
      color: WEDGE_PALETTE[wi],
    }));
    wedges.push({
      pId: -1,
      name: 'Unresolved low-SNR residual',
      color: WEDGE_PALETTE[7],
    });

    const galWedge = new Uint8Array(N);
    for (let gi = 0; gi < N; gi++) {
      const mask = B.geom_mask[gi];
      let assigned = 7;
      for (let wi = 0; wi < 7; wi++) {
        if ((mask >>> wedges[wi].pId) & 1) {
          assigned = wi;
          break;
        }
      }
      if (assigned === 7 && mask !== 0) {
        if (GALS[gi][6] >= 0.22) assigned = 6;
      }
      galWedge[gi] = assigned;
    }

    const firing = [];
    const wedgeCounts = new Int32Array(8);
    const gz2Counts = new Int32Array(8);
    for (let gi = 0; gi < N; gi++) {
      const frac = zSigned[gi] / maxPos;
      if (frac >= 0.05) {
        const wi = galWedge[gi];
        const zi = B.gz2_cls[gi];
        wedgeCounts[wi]++;
        gz2Counts[zi]++;
        firing.push({ gi, frac: Math.min(1, frac), wi, zi, z: zSigned[gi] });
      }
    }

    // Reserve a clean 12-o'clock dot-free angular corridor (0.34 rad ~ 19.5 deg) for ring labels
    const counts = modeArg === 'geom' ? wedgeCounts : gz2Counts;
    const totalFiring = Math.max(1, firing.length);
    const activeCats = [];
    for (let ci = 0; ci < 8; ci++) {
      if (counts[ci] > 0) activeCats.push(ci);
    }
    const corridorRad = 0.42;
    const gapRad = 0.048;
    const availRad = Math.max(0.5, Math.PI * 2 - corridorRad - gapRad * activeCats.length);
    const rawSpans = activeCats.map((ci) => Math.max(0.10, (counts[ci] / totalFiring) * availRad));
    const spanScale = availRad / Math.max(1e-6, rawSpans.reduce((a, b) => a + b, 0));

    const arcs = [];
    const catSpan = {};
    let curAng = Math.PI * 0.5 - corridorRad * 0.5; // Right edge of 12-o'clock corridor, stepping clockwise
    activeCats.forEach((ci, idx) => {
      const span = rawSpans[idx] * spanScale;
      const a1 = curAng;
      const a2 = curAng - span;
      arcs.push({ ci, a1, a2, amid: (a1 + a2) * 0.5, count: counts[ci] });
      catSpan[ci] = [a1, a2];
      curAng = a2 - gapRad;
    });

    const catSeen = new Int32Array(8);
    const points = firing.map((f) => {
      const ci = modeArg === 'geom' ? f.wi : f.zi;
      const [a1, a2] = catSpan[ci] || [0, -0.2];
      const idxInCat = catSeen[ci]++;
      const totInCat = Math.max(1, counts[ci]);
      const u = clamp01((idxInCat + 0.5) / totInCat + (((f.gi * 2654435761) % 97) / 97 - 0.5) * (0.65 / Math.sqrt(totInCat)));
      const ang = a1 + (a2 - a1) * (0.06 + 0.88 * u);
      const r = f.frac >= 0.999 ? 0.0 : clamp01(Math.log(f.frac) / Math.log(0.05));
      const hollow = modeArg === 'gz2' ? f.zi === 7 : f.wi === 7;
      return {
        ...f,
        ci,
        hollow,
        x: r * Math.cos(ang),
        y: r * Math.sin(ang),
      };
    });

    const bandDefs = [
      ['50–100%', 0.5, 1.01],
      ['20–50%', 0.2, 0.5],
      ['10–20%', 0.1, 0.2],
      ['5–10%', 0.05, 0.1],
      ['below 5%', 0.0, 0.05],
    ];
    const spectrum = bandDefs.map(([label, lo, hi]) => {
      const bCounts = new Int32Array(8);
      let bTot = 0;
      for (let gi = 0; gi < N; gi++) {
        const frac = zSigned[gi] / maxPos;
        if (frac > lo && frac <= hi) {
          const ci = modeArg === 'geom' ? galWedge[gi] : B.gz2_cls[gi];
          bCounts[ci]++;
          bTot++;
        }
      }
      let ent = 0;
      const pcts = Array.from({ length: 8 }, (_, ci) => {
        if (!bTot || !bCounts[ci]) return 0;
        const p = bCounts[ci] / bTot;
        ent -= p * Math.log2(p);
        return Number((p * 100).toFixed(1));
      });
      return { label, pcts, entropy: ent.toFixed(2), n: bTot };
    });

    const resolvedPct = (((totalFiring - wedgeCounts[7]) / totalFiring) * 100).toFixed(1);
    const gz2AmbigPct = (((gz2Counts[7] || 0) / totalFiring) * 100).toFixed(1);

    return {
      m,
      primIdx,
      baseSign,
      effSign,
      geomAuc,
      core16Pct,
      starHijack,
      rf16: decodeRf8To16(rfHex64),
      zSigned,
      maxPos,
      top6Pos,
      top6Neg,
      topPosPrims,
      topNegPrim,
      wedges,
      arcs,
      points,
      spectrum,
      totalFiring,
      resolvedPct,
      gz2AmbigPct,
    };
  }

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function project3D(x, y, z, W, H) {
    const cy = Math.cos(yaw),
      sy = Math.sin(yaw),
      cp = Math.cos(pitch),
      sp3 = Math.sin(pitch);
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp3;
    const z2 = y * sp3 + z1 * cp;
    const scale = 665 / (5.65 + z2);
    return [W * 0.5 + x1 * scale, H * 0.5 - y2 * scale, z2];
  }

  function drawSlabQuad(corners3D, fillStyle, strokeStyle, lw = 1.2) {
    const W = canvas.width,
      H = canvas.height;
    const pts = corners3D.map(([x, y, z]) => project3D(x, y, z, W, H));
    ctx.fillStyle = fillStyle;
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lw;
    ctx.beginPath();
    pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    return pts;
  }

  function draw3DArchitecture(ana) {
    const W = canvas.width,
      H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const m = ana.m;
    const archSpec = ARCH_STAGES[m.arch] || ARCH_STAGES.vit16;
    archBadge.textContent = `${cleanModelName(m.name)} · ${archSpec.badge}`;

    const stages = archSpec.stages;
    if (selStage >= stages.length) selStage = Math.max(0, stages.length - 2);

    const xInput = -2.35;
    const xOut = 2.16;
    const inHalf = 0.68;

    // 1. Input Galaxy Spatial Receptive-Field Slab
    drawSlabQuad(
      [
        [xInput, -inHalf, -inHalf],
        [xInput, inHalf, -inHalf],
        [xInput, inHalf, inHalf],
        [xInput, -inHalf, inHalf],
      ],
      'rgba(22, 28, 40, 0.94)',
      'rgba(120, 175, 245, 0.78)',
      1.6
    );

    const hotPatches = [];
    for (let r = 0; r < 16; r++) {
      for (let c = 0; c < 16; c++) {
        const val = ana.rf16[r][c];
        const py3 = inHalf * 0.92 - ((r + 0.5) / 16) * (2 * inHalf * 0.92);
        const pz3 = -inHalf * 0.92 + ((c + 0.5) / 16) * (2 * inHalf * 0.92);
        hotPatches.push({ val, y: py3, z: pz3 });
        if (val < 0.2) continue;
        const [sx, sy] = project3D(xInput, py3, pz3, W, H);
        const cr = Math.round(55 + val * 200);
        const cg = Math.round(125 + val * 95);
        const cb = Math.round(235 - val * 115);
        ctx.fillStyle = `rgba(${cr},${cg},${cb},${(0.28 + 0.7 * val).toFixed(2)})`;
        ctx.fillRect(sx - 2.6, sy - 2.6, 5.2, 5.2);
      }
    }
    hotPatches.sort((a, b) => b.val - a.val);
    const top6Hot = hotPatches.slice(0, 6);

    const [inLx, inLy] = project3D(xInput, -inHalf - 0.16, 0, W, H);
    ctx.fillStyle = '#9ec5fe';
    ctx.font = '600 11px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(archSpec.inLabel, inLx, inLy);

    // 2. Intermediate Architecture Slabs (12 ViT blocks OR 5 ConvNeXt/MaxViT 3D Pyramid Volumes!)
    stageHitPts = [];
    let coreX = 0;
    const nSt = stages.length;
    stages.forEach((st, si) => {
      const bx = nSt === 12 ? -1.72 + si * 0.285 : -1.56 + si * 0.74;
      if (st.isCore) coreX = bx;
      const isSel = si === selStage;
      const bh = st.half;
      const bt = st.thick || 0.04;

      const fillFront = isSel
        ? 'rgba(56, 139, 253, 0.32)'
        : st.isCore
          ? 'rgba(235, 138, 68, 0.25)'
          : 'rgba(48, 59, 78, 0.36)';
      const strokeCol = isSel ? '#79c0ff' : st.isCore ? '#f08a65' : 'rgba(148, 163, 184, 0.45)';

      // If thick pyramid stage (ConvNeXt / MaxViT), render back face & connecting ribs for true 3D volume feel!
      if (bt > 0.05) {
        drawSlabQuad(
          [
            [bx - bt, -bh, -bh],
            [bx - bt, bh, -bh],
            [bx - bt, bh, bh],
            [bx - bt, -bh, bh],
          ],
          'rgba(26, 33, 46, 0.42)',
          strokeCol,
          0.9
        );
        // Top thickness face
        drawSlabQuad(
          [
            [bx - bt, bh, -bh],
            [bx + bt, bh, -bh],
            [bx + bt, bh, bh],
            [bx - bt, bh, bh],
          ],
          fillFront,
          strokeCol,
          0.9
        );
      }

      drawSlabQuad(
        [
          [bx + bt * 0.5, -bh, -bh],
          [bx + bt * 0.5, bh, -bh],
          [bx + bt * 0.5, bh, bh],
          [bx + bt * 0.5, -bh, bh],
        ],
        fillFront,
        strokeCol,
        isSel || st.isCore ? 1.9 : 1.05
      );

      // Internal receptive energy glow inside each stage
      for (let r = 0; r < 16; r += 2) {
        for (let c = 0; c < 16; c += 2) {
          const v = ana.rf16[r][c];
          if (v < 0.38) continue;
          const y3 = bh * 0.84 - ((r + 1) / 16) * (2 * bh * 0.84);
          const z3 = -bh * 0.84 + ((c + 1) / 16) * (2 * bh * 0.84);
          const [px, py] = project3D(bx + bt * 0.5, y3, z3, W, H);
          ctx.fillStyle = st.isCore ? `rgba(245,168,105,${(0.18 + 0.48 * v).toFixed(2)})` : `rgba(115,183,247,${(0.14 + 0.38 * v).toFixed(2)})`;
          ctx.fillRect(px - 1.8, py - 1.8, 3.6, 3.6);
        }
      }

      const [slx, sly] = project3D(bx, -bh - 0.15, 0, W, H);
      const [scx, scy] = project3D(bx, 0, 0, W, H);
      stageHitPts.push({ si, px: scx, py: scy });
      if (nSt < 10 || si % 2 === 0 || si === nSt - 1 || isSel || st.isCore) {
        ctx.fillStyle = isSel ? '#ffffff' : st.isCore ? '#f08a65' : 'rgba(206,214,226,0.78)';
        ctx.font = `${isSel || st.isCore ? '700' : '500'} 10px JetBrains Mono, monospace`;
        ctx.fillText(st.short, slx, sly);
      }
    });

    // 3. Output Neuron Matrix Slab (128 = 8x16, 256 = 16x16, 384 = 16x24, 512 = 16x32, 640 = 20x32, 768 = 24x32 — EVERY neuron clickable!)
    const cols = m.dim <= 128 ? 16 : m.dim <= 256 ? 16 : m.dim === 384 ? 24 : 32;
    const rows = Math.ceil(m.dim / cols);
    const outY = 0.66,
      outZ = 0.90;
    drawSlabQuad(
      [
        [xOut, -outY, -outZ],
        [xOut, outY, -outZ],
        [xOut, outY, outZ],
        [xOut, -outY, outZ],
      ],
      'rgba(20, 26, 36, 0.95)',
      'rgba(125, 211, 168, 0.82)',
      1.7
    );

    neuronHitPts = [];
    let target3D = [xOut, 0, 0];
    const dotBase = m.dim > 500 ? 2.6 : 3.4;
    for (let j = 0; j < m.dim; j++) {
      const r = Math.floor(j / cols);
      const c = j % cols;
      const ny = outY * 0.91 - ((r + 0.5) / rows) * (2 * outY * 0.91);
      const nz = -outZ * 0.92 + ((c + 0.5) / cols) * (2 * outZ * 0.92);
      const [px, py] = project3D(xOut, ny, nz, W, H);
      neuronHitPts.push({ nid: j, px, py });

      const [, , nAuc, , nStar] = m.neurons[j];
      const strength = clamp01((nAuc - 0.58) / 0.34);
      const isSel = j === selNid;
      const matchesFilter =
        primFilter === 'all' ||
        (primFilter === 'star' ? nStar === 1 : m.neurons[j][0] === Number(primFilter));

      if (isSel) target3D = [xOut, ny, nz];
      ctx.fillStyle = isSel
        ? '#ff9b54'
        : !matchesFilter
          ? 'rgba(100,116,139,0.16)'
          : nStar
            ? `rgba(240, 110, 95, ${(0.35 + 0.55 * strength).toFixed(2)})`
            : `rgba(87, 201, 147, ${(0.22 + 0.72 * strength).toFixed(2)})`;
      const rad = isSel ? 4.4 : dotBase * 0.5;
      ctx.beginPath();
      ctx.arc(px, py, rad, 0, Math.PI * 2);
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
    ctx.fillText(`${m.dim} Output Neurons (#${selNid} active)`, outLx, outLy);

    // 4. Glowing 3D Signal Pathways from Top-6 Hottest Receptive Patches -> Core Stage -> Selected Neuron #nid!
    top6Hot.forEach((hp, idx) => {
      const [p0x, p0y] = project3D(xInput, hp.y, hp.z, W, H);
      const [pCx, pCy] = project3D(coreX, hp.y * 0.44, hp.z * 0.44, W, H);
      const [pNx, pNy] = project3D(target3D[0], target3D[1], target3D[2], W, H);
      const alpha = (0.30 + 0.58 * (1 - idx / 6)).toFixed(2);
      ctx.strokeStyle = `rgba(255, 166, 87, ${alpha})`;
      ctx.lineWidth = idx === 0 ? 2.4 : 1.35;
      ctx.beginPath();
      ctx.moveTo(p0x, p0y);
      ctx.quadraticCurveTo(pCx, pCy, pNx, pNy);
      ctx.stroke();
    });
  }

  function renderIdentityAndReceptiveField(ana) {
    const m = ana.m;
    const archSpec = ARCH_STAGES[m.arch] || ARCH_STAGES.vit16;
    const stInfo = archSpec.stages[selStage] || archSpec.stages[0];
    const top1Gi = ana.top6Pos[0] ?? 0;
    const gTop = GALS[top1Gi]; // [oid, ra, dec, mag_r, rad_r, ba, vis, ba_in, comp_pk, m2_amp, gi]

    let rfSvgCells = '';
    if (showRfOverlay) {
      for (let r = 0; r < 16; r++) {
        for (let c = 0; c < 16; c++) {
          const v = ana.rf16[r][c];
          if (v < 0.28) continue;
          rfSvgCells += `<rect x="${c * 10}" y="${r * 10}" width="10" height="10" fill="rgba(255,146,48,${(v * 0.56).toFixed(2)})"/>`;
          if (v > 0.72) {
            rfSvgCells += `<rect x="${c * 10 + 0.5}" y="${r * 10 + 0.5}" width="9" height="9" fill="none" stroke="rgba(255,235,150,0.85)" stroke-width="0.9"/>`;
          }
        }
      }
    }

    const posName = ana.topPosPrims[0]?.name || PRIMS[ana.primIdx];
    const posAuc = (ana.topPosPrims[0]?.auc ?? ana.geomAuc).toFixed(3);
    const negName = ana.topNegPrim?.name || 'Opposing continuum geometry';
    const mClean = cleanModelName(m.name);

    // Sign-consistent synthetic stimulus verification when LeJEPA is selected
    let synthLine = '';
    if (m.key === 'c4_lejepa_d4' && deep384Data?.neurons?.[selNid]) {
      const dn = deep384Data.neurons[selNid];
      const dnSign = typeof dn.sgn === 'number' ? dn.sgn : 1;
      const p0 = dn.prims?.[0];
      if (p0 && Math.abs(p0.dz) >= 0.85 && ana.effSign === dnSign) {
        synthLine = `<div style="margin-top:5px;font-size:11.5px;color:var(--accent);"><strong>Synthetic shape probe:</strong> strongest response to <em>${p0.prim}</em> (<span class="num">&Delta;z = ${p0.dz >= 0 ? '+' : ''}${p0.dz}&sigma;</span>)</div>`;
      }
    }

    idCard.innerHTML = `
      <div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
          <strong style="font-size:15px;color:var(--ink);">${mClean} &middot; Neuron #${selNid} (${ana.effSign > 0 ? '+' : '&minus;'} pole)</strong>
          <span class="verdict ${ana.starHijack ? 'v-fal' : 'v-sup'}">${ana.starHijack ? 'Star-hijack tail' : 'Clean galaxy unit'}</span>
        </div>

        <div style="font-size:12.5px;line-height:1.54;color:var(--ink-body);margin-bottom:12px;">
          Responds to <strong style="color:#8c2d19;">${posName.toLowerCase()}</strong> (AUC <span class="num">${posAuc}</span>) and opposes <strong style="color:#1e4d7b;">${negName.toLowerCase()}</strong>. <strong class="num">${ana.core16Pct}%</strong> of its variance sits inside ${mClean}&rsquo;s 16-D core.
          ${synthLine}
        </div>

        <div id="unoPeakGalCard" style="cursor:pointer;display:grid;grid-template-columns:114px 1fr;gap:12px;align-items:center;padding:10px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line);margin-bottom:12px;">
          <div style="position:relative;width:110px;height:110px;border-radius:7px;overflow:hidden;border:1.5px solid #8c2d19;background:#0c0f16;flex-shrink:0;">
            <div style="${spriteStyle(top1Gi, 110)}"></div>
            <svg viewBox="0 0 160 160" style="position:absolute;inset:0;width:100%;height:100%;">${rfSvgCells}</svg>
          </div>
          <div style="font-size:11.8px;line-height:1.5;">
            <div style="font-weight:600;color:var(--ink);">Receptive field on #1 peak galaxy</div>
            <div style="color:var(--muted);margin-top:2px;">Orange patches drive Neuron #${selNid} on SDSS <span class="num">&hellip;${String(gTop[0]).slice(-7)}</span>.</div>
            <div style="font-family:var(--mono);font-size:11px;color:var(--ink-body);margin-top:5px;">
              <strong>+${ana.zSigned[top1Gi].toFixed(2)}&sigma;</strong> &middot; b/a ${gTop[5]} &middot; inner ${gTop[7]} &middot; m₂ ${gTop[9]}
            </div>
          </div>
        </div>

        <div style="margin-bottom:10px;">
          <div style="display:flex;justify-content:space-between;font-size:11.5px;font-weight:600;color:var(--ink);margin-bottom:5px;">
            <span>Top detected physical &amp; pixel shapes</span>
            <span style="font-family:var(--mono);color:var(--muted);">AUC</span>
          </div>
          ${ana.topPosPrims
            .slice(0, 4)
            .map((ps, idx) => {
              const w = clamp01((ps.auc - 0.5) / 0.46) * 100;
              return `
              <div style="margin:5px 0;">
                <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:2px;">
                  <span style="color:var(--ink-body);">${ps.name}</span>
                  <span class="num" style="font-weight:600;color:var(--ink);">${ps.auc.toFixed(3)}</span>
                </div>
                <div style="height:5px;background:var(--line);border-radius:3px;overflow:hidden;">
                  <div style="width:${Math.max(4, w).toFixed(1)}%;height:100%;background:${WEDGE_PALETTE[idx]};border-radius:3px;"></div>
                </div>
              </div>`;
            })
            .join('')}
        </div>
      </div>

      <div style="padding-top:8px;border-top:1px solid var(--line);font-size:11.5px;line-height:1.48;">
        <div style="font-weight:600;color:var(--ink);">${stInfo.title}</div>
        <div style="color:var(--muted);margin-top:2px;">${stInfo.desc}</div>
      </div>
    `;
    const peakCard = idCard.querySelector('#unoPeakGalCard');
    if (peakCard) {
      peakCard.addEventListener('click', () => openSpecimenForGi(ana, top1Gi));
    }
  }

  function openSpecimenForGi(ana, gi) {
    const g = GALS[gi];
    if (!g) return;
    const zVal = ana.zSigned[gi];
    const zCls = B.gz2_cls[gi];
    openGalaxySpecimenModal({
      gi,
      oid: g[0],
      kicker: `${cleanModelName(ana.m.name)} · Neuron #${selNid} (${zVal >= 0 ? '+' : ''}${zVal.toFixed(2)}σ)`,
      title: `SDSS …${String(g[0]).slice(-7)} · ${GZ2_CLS[zCls]?.[0] || 'Galaxy'}`,
      prose: `Fires at ${Math.max(0, (zVal / ana.maxPos) * 100).toFixed(1)}% of Neuron #${selNid}'s peak activation.`,
      metrics: [
        { label: 'Outer axis ratio (b/a)', value: String(g[5]) },
        { label: 'Inner 44×44 FITS pixel b/a', value: String(g[7]) },
        { label: 'Azimuthal m₂ bar Fourier power', value: String(g[9]) },
        { label: 'Off-centre companion dipole', value: `${Math.round(g[8] * 100)}%` },
        { label: 'Apparent r-band magnitude', value: `${g[3]} mag` },
        { label: 'Optical colour (g − i)', value: String(g[10]) },
      ],
      neuronIdx: selNid,
      modelKey: ana.m.key,
    });
  }

  function renderExemplarStrips(ana) {
    const posName = (ana.topPosPrims[0]?.name || PRIMS[ana.primIdx]).split('(')[0].trim();
    const negName = (ana.topNegPrim?.name || 'Opposing geometry').split('(')[0].trim();
    posHeader.textContent = `Strongest positive (+ pole · ${posName})`;
    negHeader.textContent = `Strongest opposing (− pole · ${negName})`;

    const renderCard = (gi, isPos) => {
      const g = GALS[gi];
      const zVal = ana.zSigned[gi];
      const borderCol = isPos ? '#8c2d19' : '#1e4d7b';
      return `
        <div class="uno-gcard" data-gi="${gi}" style="cursor:pointer;padding:4px;border-radius:7px;transition:transform 0.12s;">
          <div style="width:100%;aspect-ratio:1;border-radius:6px;overflow:hidden;border:1.5px solid ${borderCol};margin-bottom:4px;background:#0c0f16;">
            <div style="${spriteStyle(gi, 88)}width:100%;height:100%;background-size:${sp.cols * 100}% ${sp.rows * 100}%;background-position:${((gi % sp.cols) / (sp.cols - 1)) * 100}% ${(Math.floor(gi / sp.cols) / (sp.rows - 1)) * 100}%;"></div>
          </div>
          <div style="font-family:var(--mono);font-size:11px;font-weight:600;color:${borderCol};">
            ${zVal >= 0 ? '+' : ''}${zVal.toFixed(2)}&sigma;
          </div>
          <div style="font-size:10px;color:var(--muted);line-height:1.3;">
            b/a ${g[5]} &middot; in ${g[7]}
          </div>
        </div>`;
    };

    posGrid.innerHTML = ana.top6Pos.map((gi) => renderCard(gi, true)).join('');
    negGrid.innerHTML = ana.top6Neg.map((gi) => renderCard(gi, false)).join('');

    container.querySelectorAll('.uno-gcard').forEach((card) => {
      card.addEventListener('click', () => {
        const gi = Number(card.dataset.gi);
        showGalaxyInWheelBox(ana, gi);
        openSpecimenForGi(ana, gi);
      });
    });
  }

  function showGalaxyInWheelBox(ana, gi) {
    const g = GALS[gi];
    if (!g) return;
    const zVal = ana.zSigned[gi];
    const fracPct = Math.max(0, (zVal / ana.maxPos) * 100);
    let wIdx = 7;
    for (let wi = 0; wi < 7; wi++) {
      if ((B.geom_mask[gi] >>> ana.wedges[wi].pId) & 1) {
        wIdx = wi;
        break;
      }
    }
    const zCls = B.gz2_cls[gi];
    const wObj = ana.wedges[wIdx];
    const gzObj = GZ2_CLS[zCls];
    const activeCol = wheelMode === 'geom' ? wObj.color : gzObj[1];

    hoverBox.innerHTML = `
      <div id="unoHoverThumb" style="cursor:pointer;${spriteStyle(gi, 84)}border-radius:7px;border:1.5px solid ${activeCol};flex-shrink:0;" title="Click to inspect or open in The Plate"></div>
      <div style="font-size:12px;line-height:1.48;min-width:0;">
        <div style="font-weight:600;color:var(--ink);font-size:12.5px;">${wObj.name}</div>
        <div style="color:var(--muted);margin-bottom:2px;">
          GZ2: <strong style="color:${gzObj[1]};">${gzObj[0]}</strong> &middot; <span class="num">${zVal >= 0 ? '+' : ''}${zVal.toFixed(2)}&sigma;</span> (${fracPct.toFixed(1)}% of max)
        </div>
        <div style="font-family:var(--mono);font-size:10.5px;color:var(--ink-body);">
          b/a=${g[5]} &middot; in=${g[7]} &middot; m₂=${g[9]} &middot; comp=${Math.round(g[8] * 100)}% &middot; SDSS &hellip;${String(g[0]).slice(-7)}
        </div>
      </div>
    `;
    const thumb = hoverBox.querySelector('#unoHoverThumb');
    if (thumb) thumb.addEventListener('click', () => openSpecimenForGi(ana, gi));
  }

  function buildWheelSvgMarkup(ana, mode = wheelMode, mini = false, iso = isolatedWedge) {
    const palette =
      mode === 'geom'
        ? ana.wedges.map((w) => ({ name: w.name, color: w.color }))
        : GZ2_CLS.map(([name, color]) => ({ name, color }));

    const rings = [
      [0.23, 'half of max'],
      [0.54, '20%'],
      [0.77, '10%'],
      [1.0, '5%'],
    ];

    let s = `<circle cx="0" cy="0" r="1.015" fill="transparent" stroke="var(--line)" stroke-width="${mini ? '0.012' : '0.007'}"/>`;
    rings.forEach(([r, lbl]) => {
      s += `<circle cx="0" cy="0" r="${r}" fill="none" stroke="var(--line)" stroke-width="${mini ? '0.009' : '0.0055'}"/>`;
      if (!mini) {
        s += `<text x="0" y="${(-r + 0.016).toFixed(3)}" font-size="0.043" text-anchor="middle" fill="var(--muted)" font-family="Inter, sans-serif" style="paint-order:stroke;stroke:var(--bg);stroke-width:0.022px;">${lbl}</text>`;
      }
    });
    if (!mini) {
      s += `<text x="0" y="0.016" font-size="0.046" text-anchor="middle" fill="var(--muted)" font-family="Inter, sans-serif" font-weight="600" style="paint-order:stroke;stroke:var(--bg);stroke-width:0.022px;">max</text>`;
    }

    ana.arcs.forEach((arc) => {
      const cat = palette[arc.ci] || { name: 'Other', color: '#94a3b8' };
      const dim = !mini && iso !== null && iso !== arc.ci;
      s += `<path d="${polarArcPath(1.055, arc.a1, arc.a2)}" fill="none" stroke="${cat.color}" stroke-width="${mini ? '0.032' : '0.022'}" stroke-linecap="round" stroke-opacity="${dim ? 0.18 : 0.95}"/>`;

      if (!mini && Math.abs(arc.a1 - arc.a2) >= 0.17) {
        const lx = 1.135 * Math.cos(arc.amid);
        const ly = -1.135 * Math.sin(arc.amid);
        const anchor = Math.cos(arc.amid) > 0.22 ? 'start' : Math.cos(arc.amid) < -0.22 ? 'end' : 'middle';
        const cleanName = cat.name.split('(')[0].trim();
        const words = cleanName.split(/\s+/);
        const line1 = words.slice(0, 2).join(' ');
        const line2 = words.slice(2, 5).join(' ');
        s += `<text class="uno-wlbl" data-ci="${arc.ci}" x="${lx.toFixed(3)}" y="${(ly - (line2 ? 0.014 : -0.015)).toFixed(3)}" font-size="0.045" text-anchor="${anchor}" fill="${dim ? 'var(--subtle)' : 'var(--ink)'}" font-family="Inter, sans-serif" font-weight="600" style="cursor:pointer;">
          <tspan x="${lx.toFixed(3)}">${line1}</tspan>${line2 ? `<tspan x="${lx.toFixed(3)}" dy="0.054">${line2}</tspan>` : ''}
        </text>`;
      }
    });

    ana.points.forEach((pt) => {
      const cat = palette[pt.ci] || { color: '#94a3b8' };
      const dim = !mini && iso !== null && iso !== pt.ci;
      const rad = mini ? 0.017 + 0.014 * pt.frac : dim ? 0.009 : 0.012 + 0.013 * pt.frac;
      const op = dim ? 0.10 : 0.56 + 0.42 * pt.frac;
      if (pt.hollow && !mini) {
        s += `<circle class="uno-wdot" data-gi="${pt.gi}" cx="${pt.x.toFixed(3)}" cy="${(-pt.y).toFixed(3)}" r="${rad.toFixed(3)}" fill="var(--bg)" stroke="${cat.color}" stroke-width="0.0045" stroke-opacity="${op.toFixed(2)}" style="cursor:pointer;"/>`;
      } else {
        s += `<circle class="uno-wdot" data-gi="${pt.gi}" cx="${pt.x.toFixed(3)}" cy="${(-pt.y).toFixed(3)}" r="${rad.toFixed(3)}" fill="${cat.color}" fill-opacity="${op.toFixed(2)}" style="cursor:pointer;"/>`;
      }
    });

    if (ana.starHijack) {
      s += `<circle cx="0" cy="0" r="0.38" fill="none" stroke="var(--ink)" stroke-width="0.007" stroke-opacity="0.55"/>`;
    }
    return s;
  }

  function renderFiveStrip() {
    const m = MODELS[selMi];
    const mClean = cleanModelName(m.name);
    mainTitle.textContent = `Five neurons in ${mClean}`;
    const picks5 = modelShowcases[selMi].slice(0, 5);

    fiveStrip.innerHTML = picks5
      .map(([nid, rawLbl]) => {
        const subAna = computeLiveNeuronAnalysis(selMi, nid, 1, wheelMode);
        const palette =
          wheelMode === 'geom'
            ? subAna.wedges.map((w) => ({ name: w.name, color: w.color }))
            : GZ2_CLS.map(([name, color]) => ({ name, color }));
        const topArcs = [...subAna.arcs].sort((a, b) => b.count - a.count).slice(0, 3);
        const shortName = rawLbl.split('(')[0].replace(/^★\s*/, '').trim();
        const isActive = nid === selNid;
        return `
          <div class="gf-5item ${isActive ? 'active' : ''}" data-nid="${nid}">
            <svg viewBox="-1.12 -1.12 2.24 2.24" style="width:100%;height:auto;display:block;">${buildWheelSvgMarkup(subAna, wheelMode, true, null)}</svg>
            <div class="gf-5head">
              <span class="gf-5name">${shortName}</span>
              <span class="gf-5open" data-openmap="${nid}">Open map &rarr;</span>
            </div>
            <div class="gf-5bullets">
              ${topArcs
                .map((a) => {
                  const c = palette[a.ci] || { name: 'Other', color: '#94a3b8' };
                  return `<div class="gf-5bullet"><span style="width:6.5px;height:6.5px;border-radius:50%;background:${c.color};flex-shrink:0;"></span><span style="overflow:hidden;text-overflow:ellipsis;min-width:0;">${c.name.split('(')[0].trim()}</span></div>`;
                })
                .join('')}
            </div>
            <div class="gf-5cliff">
              <span>${subAna.starHijack ? '&#9676;' : '&#9675;'}</span>
              <span>${subAna.starHijack ? 'Star-spike cliff near 40% max' : 'No cliff down to 5% of max'}</span>
            </div>
          </div>
        `;
      })
      .join('');

    fiveStrip.querySelectorAll('.gf-5item').forEach((item) => {
      item.addEventListener('click', (e) => {
        const nid = Number(item.dataset.nid);
        const openTrigger = e.target.closest('[data-openmap]');
        selNid = nid;
        poleFlip = 1;
        isolatedWedge = null;
        updateAll();
        if (openTrigger) openFullWheelModal();
      });
    });
  }

  // Full-screen Goodfire zoomable radial map modal (+ / - / reset, < / > neuron stepper, hover isolation)
  let fullMapModal = null;
  let mapZoom = 1.0;
  function openFullWheelModal() {
    if (!fullMapModal) {
      fullMapModal = document.createElement('div');
      fullMapModal.className = 'modal-backdrop';
      fullMapModal.innerHTML = `
        <div class="modal-card modal-wide" style="position:relative;padding:24px 28px;">
          <div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:10px;">
            <div>
              <span id="fmTitle" style="font-family:var(--serif);font-size:21px;font-weight:500;color:var(--ink);"></span>
              <span id="fmMeta" style="font-size:12.5px;color:var(--muted);margin-left:10px;"></span>
            </div>
            <div style="display:flex;gap:6px;align-items:center;">
              <button class="step-circle-btn" id="fmZoomIn" title="Zoom in">+</button>
              <button class="step-circle-btn" id="fmZoomOut" title="Zoom out">&minus;</button>
              <button class="step-circle-btn" id="fmZoomReset" title="Reset zoom">&#8634;</button>
              <button class="step-circle-btn" id="fmClose" title="Close">&times;</button>
            </div>
          </div>
          <div style="display:grid;grid-template-columns:36px 1fr 36px;align-items:center;gap:8px;">
            <button class="step-circle-btn" id="fmPrevN" title="Previous neuron">&lsaquo;</button>
            <div style="overflow:hidden;max-height:66vh;display:flex;justify-content:center;align-items:center;">
              <svg id="fmSvg" viewBox="-1.68 -1.28 3.36 2.56" style="width:100%;max-width:760px;height:auto;transition:transform 0.14s ease;"></svg>
            </div>
            <button class="step-circle-btn" id="fmNextN" title="Next neuron">&rsaquo;</button>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-top:12px;padding-top:10px;border-top:1px solid var(--line);">
            <div class="seg-group">
              <button class="seg-btn" data-fmmode="geom">color by pixel geometry</button>
              <button class="seg-btn" data-fmmode="gz2">color by human votes</button>
            </div>
            <span id="fmHoverReadout" style="font-size:12px;color:var(--muted);">Hover a dot to read why it fired. Hollow dots are unresolved by GZ2. Click a label to isolate it.</span>
          </div>
        </div>
      `;
      document.body.appendChild(fullMapModal);
      fullMapModal.querySelector('#fmClose').addEventListener('click', () => fullMapModal.classList.remove('open'));
      fullMapModal.addEventListener('click', (e) => {
        if (e.target === fullMapModal) fullMapModal.classList.remove('open');
      });
      fullMapModal.querySelector('#fmZoomIn').addEventListener('click', () => {
        mapZoom = Math.min(2.6, mapZoom * 1.25);
        fullMapModal.querySelector('#fmSvg').style.transform = `scale(${mapZoom.toFixed(2)})`;
      });
      fullMapModal.querySelector('#fmZoomOut').addEventListener('click', () => {
        mapZoom = Math.max(0.8, mapZoom / 1.25);
        fullMapModal.querySelector('#fmSvg').style.transform = `scale(${mapZoom.toFixed(2)})`;
      });
      fullMapModal.querySelector('#fmZoomReset').addEventListener('click', () => {
        mapZoom = 1.0;
        fullMapModal.querySelector('#fmSvg').style.transform = 'scale(1)';
      });
      fullMapModal.querySelector('#fmPrevN').addEventListener('click', () => {
        const matches = getMatchingNeurons();
        const pos = matches.indexOf(selNid);
        selNid = matches[(pos - 1 + matches.length) % matches.length];
        isolatedWedge = null;
        updateAll();
        syncFullModal();
      });
      fullMapModal.querySelector('#fmNextN').addEventListener('click', () => {
        const matches = getMatchingNeurons();
        const pos = matches.indexOf(selNid);
        selNid = matches[(pos + 1) % matches.length];
        isolatedWedge = null;
        updateAll();
        syncFullModal();
      });
      fullMapModal.querySelectorAll('[data-fmmode]').forEach((b) => {
        b.addEventListener('click', () => {
          wheelMode = b.dataset.fmmode;
          isolatedWedge = null;
          container.querySelectorAll('[data-wmode]').forEach((wb) => wb.classList.toggle('active', wb.dataset.wmode === wheelMode));
          updateAll();
          syncFullModal();
        });
      });
    }
    mapZoom = 1.0;
    syncFullModal();
    fullMapModal.classList.add('open');
  }

  function syncFullModal() {
    if (!fullMapModal || !latestAna) return;
    const posClean = (latestAna.topPosPrims[0]?.name || PRIMS[latestAna.primIdx]).split('(')[0].trim();
    fullMapModal.querySelector('#fmTitle').textContent = `${posClean} neuron`;
    fullMapModal.querySelector('#fmMeta').textContent = `${cleanModelName(latestAna.m.name)} · neuron ${selNid} · ${latestAna.totalFiring} firings ≥ 5%`;
    fullMapModal.querySelectorAll('[data-fmmode]').forEach((b) => b.classList.toggle('active', b.dataset.fmmode === wheelMode));
    const fmSvg = fullMapModal.querySelector('#fmSvg');
    fmSvg.style.transform = `scale(${mapZoom.toFixed(2)})`;
    fmSvg.innerHTML = buildWheelSvgMarkup(latestAna, wheelMode, false, isolatedWedge);
    fmSvg.querySelectorAll('.uno-wlbl').forEach((lbl) => {
      lbl.addEventListener('click', () => {
        const ci = Number(lbl.dataset.ci);
        isolatedWedge = isolatedWedge === ci ? null : ci;
        renderLiveRadialWheel(latestAna);
        syncFullModal();
      });
    });
    fmSvg.querySelectorAll('.uno-wdot').forEach((dot) => {
      dot.addEventListener('mouseenter', () => {
        const gi = Number(dot.dataset.gi);
        const g = GALS[gi];
        if (!g) return;
        const zVal = latestAna.zSigned[gi];
        const fracPct = Math.max(0, (zVal / latestAna.maxPos) * 100).toFixed(1);
        fullMapModal.querySelector('#fmHoverReadout').textContent = `SDSS …${String(g[0]).slice(-7)} · ${fracPct}% of max (+${zVal.toFixed(2)}σ) · outer b/a=${g[5]}, inner FITS b/a=${g[7]}, m₂=${g[9]}`;
      });
      dot.addEventListener('click', () => {
        openSpecimenForGi(latestAna, Number(dot.dataset.gi));
      });
    });
  }

  function renderLiveRadialWheel(ana) {
    const posClean = (ana.topPosPrims[0]?.name || PRIMS[ana.primIdx]).split('(')[0].trim();
    const mClean = cleanModelName(ana.m.name);
    wheelTitle.textContent = `${posClean} neuron`;
    wheelMeta.textContent = `${mClean} · neuron ${selNid} (${ana.effSign > 0 ? '+' : '−'} pole · ${ana.totalFiring} galaxies ≥ 5% max)`;

    const palette =
      wheelMode === 'geom'
        ? ana.wedges.map((w) => ({ name: w.name, color: w.color }))
        : GZ2_CLS.map(([name, color]) => ({ name, color }));

    wheelSvg.innerHTML = buildWheelSvgMarkup(ana, wheelMode, false, isolatedWedge);

    wheelSvg.querySelectorAll('.uno-wdot').forEach((dot) => {
      dot.addEventListener('mouseenter', () => {
        showGalaxyInWheelBox(ana, Number(dot.dataset.gi));
      });
      dot.addEventListener('click', () => {
        openSpecimenForGi(ana, Number(dot.dataset.gi));
      });
    });
    wheelSvg.querySelectorAll('.uno-wlbl').forEach((lbl) => {
      lbl.addEventListener('click', () => {
        const ci = Number(lbl.dataset.ci);
        isolatedWedge = isolatedWedge === ci ? null : ci;
        renderLiveRadialWheel(ana);
      });
    });

    specBars.innerHTML = ana.spectrum
      .map((b) => {
        const segs = b.pcts
          .map((pct, ci) =>
            pct > 0.5
              ? `<div style="width:${pct}%;background:${palette[ci]?.color || '#94a3b8'};" title="${palette[ci]?.name}: ${pct}%"></div>`
              : ''
          )
          .join('');
        return `
        <div class="spec-row">
          <span style="color:var(--ink-body);font-weight:500;">${b.label}</span>
          <div class="spec-bar">${segs}</div>
          <span style="color:var(--muted);text-align:right;font-family:var(--mono);font-size:11px;">${b.entropy}</span>
        </div>`;
      })
      .join('');

    wheelSumBox.innerHTML =
      wheelMode === 'geom'
        ? `<strong>${ana.resolvedPct}%</strong> of firings above 5% of max belong to concrete physical or FITS-pixel geometry (including inner pixel bars, companion dipoles, and continuum ovals), leaving <strong>${(100 - Number(ana.resolvedPct)).toFixed(1)}%</strong> low-SNR residual.`
        : `Under coarse human Galaxy Zoo vote thresholds, <strong>${ana.gz2AmbigPct}%</strong> of firings appear as hollow grey dots because volunteers split 50/50 on intermediate ovals, inner bars, and uncatalogued neighbours.`;

    takeawayEl.innerHTML =
      wheelMode === 'geom'
        ? `${mClean} neuron #${selNid} locks onto <strong>${posClean.toLowerCase()}</strong>, broadening smoothly outward with <strong>${ana.resolvedPct}%</strong> of firings resolved to physical geometry.`
        : `Coloured by human volunteer votes, <strong>${ana.gz2AmbigPct}%</strong> of neuron #${selNid}&rsquo;s firings look ambiguous (hollow grey) &mdash; flip to pixel geometry to resolve them.`;

    if (ana.top6Pos.length) {
      showGalaxyInWheelBox(ana, ana.top6Pos[0]);
    }
  }

  function renderControls() {
    const m = MODELS[selMi];
    nidInput.max = String(m.dim - 1);
    nidInput.value = String(selNid);
    dimMaxEl.textContent = `/ ${m.dim - 1}`;

    tourNote.innerHTML = TOURS[activeTourIdx]?.explain || TOURS[0].explain;
    tourCounter.textContent = `${activeTourIdx + 1} / ${TOURS.length}`;

    modelBar.innerHTML = FAMILIES.map(
      ([fam, idxs]) => `
        <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">
          <span style="font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:0.06em;color:var(--subtle);margin-right:1px;">${fam}</span>
          ${idxs
            .map(
              (mi) =>
                `<button class="chip uno-mchip ${mi === selMi ? 'active' : ''}" data-mi="${mi}" style="font-size:11.5px;padding:3.5px 9px;">${cleanModelName(MODELS[mi].name)}</button>`
            )
            .join('')}
        </div>`
    ).join('');

    modelBar.querySelectorAll('.uno-mchip').forEach((btn) => {
      btn.addEventListener('click', () => {
        const nextMi = Number(btn.dataset.mi);
        if (nextMi === selMi) return;
        selMi = nextMi;
        selNid = modelShowcases[selMi][0][0];
        const nextStages = (ARCH_STAGES[MODELS[selMi].arch] || ARCH_STAGES.vit16).stages;
        selStage = Math.max(0, nextStages.findIndex((s) => s.isCore));
        isolatedWedge = null;
        poleFlip = 1;
        updateAll();
      });
    });

    showChips.innerHTML =
      `<span style="font-size:11px;font-weight:600;color:var(--muted);">Landmarks:</span>` +
      modelShowcases[selMi]
        .map(
          ([nid, lbl]) =>
            `<button class="chip uno-schip ${nid === selNid ? 'active' : ''}" data-nid="${nid}" style="font-size:11px;padding:3px 9px;">${lbl}</button>`
        )
        .join('');
    showChips.querySelectorAll('.uno-schip').forEach((btn) => {
      btn.addEventListener('click', () => {
        selNid = Number(btn.dataset.nid);
        poleFlip = 1;
        isolatedWedge = null;
        updateAll();
      });
    });
  }

  let latestAna = null;
  function updateAll() {
    const m = MODELS[selMi];
    if (selNid < 0 || selNid >= m.dim) selNid = 0;
    renderControls();
    renderFiveStrip();
    latestAna = computeLiveNeuronAnalysis();
    draw3DArchitecture(latestAna);
    renderIdentityAndReceptiveField(latestAna);
    renderExemplarStrips(latestAna);
    renderLiveRadialWheel(latestAna);
  }

  container.querySelector('#unoOpenFullMap').addEventListener('click', openFullWheelModal);
  container.querySelector('#unoTourPrev').addEventListener('click', () => {
    activeTourIdx = (activeTourIdx - 1 + TOURS.length) % TOURS.length;
    TOURS[activeTourIdx].apply();
    isolatedWedge = null;
    container.querySelectorAll('[data-wmode]').forEach((b) => b.classList.toggle('active', b.dataset.wmode === wheelMode));
    updateAll();
  });
  container.querySelector('#unoTourNext').addEventListener('click', () => {
    activeTourIdx = (activeTourIdx + 1) % TOURS.length;
    TOURS[activeTourIdx].apply();
    isolatedWedge = null;
    container.querySelectorAll('[data-wmode]').forEach((b) => b.classList.toggle('active', b.dataset.wmode === wheelMode));
    updateAll();
  });

  window.addEventListener('gjepa:drive', (ev) => {
    const { target, action, arg } = ev.detail || {};
    if (target !== 'uno') return;
    if (action === 'tour') {
      activeTourIdx = Math.max(0, Math.min(TOURS.length - 1, Number(arg) || 0));
      TOURS[activeTourIdx].apply();
    } else if (action === 'preset') {
      const [mKey, nidStr, modeStr] = String(arg).split(':');
      const foundMi = MODELS.findIndex((x) => x.key === mKey);
      if (foundMi >= 0) selMi = foundMi;
      selNid = Number(nidStr) || 0;
      if (modeStr === 'gz2' || modeStr === 'geom') wheelMode = modeStr;
      poleFlip = 1;
    } else if (action === 'neuron') {
      const [mKey, nidStr] = String(arg).split(':');
      const foundMi = MODELS.findIndex((x) => x.key === mKey);
      if (foundMi >= 0) selMi = foundMi;
      selNid = Number(nidStr) || 0;
      poleFlip = 1;
    }
    isolatedWedge = null;
    container.querySelectorAll('[data-wmode]').forEach((b) => b.classList.toggle('active', b.dataset.wmode === wheelMode));
    updateAll();
  });

  primSel.addEventListener('change', () => {
    primFilter = primSel.value;
    const matches = getMatchingNeurons();
    if (!matches.includes(selNid)) selNid = matches[0];
    isolatedWedge = null;
    updateAll();
  });

  container.querySelector('#unoPrevN').addEventListener('click', () => {
    const matches = getMatchingNeurons();
    const pos = matches.indexOf(selNid);
    selNid = matches[(pos - 1 + matches.length) % matches.length];
    isolatedWedge = null;
    updateAll();
  });

  container.querySelector('#unoNextN').addEventListener('click', () => {
    const matches = getMatchingNeurons();
    const pos = matches.indexOf(selNid);
    selNid = matches[(pos + 1) % matches.length];
    isolatedWedge = null;
    updateAll();
  });

  nidInput.addEventListener('change', () => {
    const m = MODELS[selMi];
    const v = Math.max(0, Math.min(m.dim - 1, Number(nidInput.value) || 0));
    selNid = v;
    isolatedWedge = null;
    updateAll();
  });

  container.querySelector('#unoFlipPole').addEventListener('click', () => {
    poleFlip *= -1;
    isolatedWedge = null;
    updateAll();
  });

  btnRf.addEventListener('click', () => {
    showRfOverlay = !showRfOverlay;
    btnRf.classList.toggle('active', showRfOverlay);
    btnRf.textContent = `Receptive Heatmap: ${showRfOverlay ? 'ON' : 'OFF'}`;
    if (latestAna) renderIdentityAndReceptiveField(latestAna);
  });

  btnStar.addEventListener('click', () => {
    filterStars = !filterStars;
    btnStar.classList.toggle('active', filterStars);
    btnStar.textContent = filterStars ? 'Clean Galaxies (Star-Filtered)' : 'Raw Peaks (Stars Included)';
    updateAll();
  });

  container.querySelectorAll('[data-wmode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('[data-wmode]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      wheelMode = btn.dataset.wmode;
      isolatedWedge = null;
      updateAll();
    });
  });

  container.querySelector('#unoResetCam').addEventListener('click', () => {
    yaw = -0.55;
    pitch = 0.27;
    if (latestAna) draw3DArchitecture(latestAna);
  });

  // 3D Orbit Drag & Direct Neuron/Stage Picking on Canvas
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

      let bestN = -1,
        bestND = 144;
      for (const np of neuronHitPts) {
        const d2 = (np.px - mx) ** 2 + (np.py - my) ** 2;
        if (d2 < bestND) {
          bestND = d2;
          bestN = np.nid;
        }
      }
      if (bestN >= 0) {
        selNid = bestN;
        isolatedWedge = null;
        updateAll();
        return;
      }

      let bestS = -1,
        bestSD = 1800;
      for (const spPt of stageHitPts) {
        const d2 = (spPt.px - mx) ** 2 + (spPt.py - my) ** 2;
        if (d2 < bestSD) {
          bestSD = d2;
          bestS = spPt.si;
        }
      }
      if (bestS >= 0 && latestAna) {
        selStage = bestS;
        draw3DArchitecture(latestAna);
        renderIdentityAndReceptiveField(latestAna);
      }
    }
  });

  window.addEventListener('mousemove', (e) => {
    if (!dragging || !latestAna) return;
    const dx = e.clientX - lx;
    const dy = e.clientY - ly;
    lx = e.clientX;
    ly = e.clientY;
    yaw = Math.max(-1.35, Math.min(1.35, yaw + dx * 0.0065));
    pitch = Math.max(-0.75, Math.min(0.85, pitch + dy * 0.0065));
    draw3DArchitecture(latestAna);
  });

  updateAll();
}
