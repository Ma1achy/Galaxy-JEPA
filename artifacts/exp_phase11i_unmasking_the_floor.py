"""Phase 11I — Unmasking 'The Floor': Direct FITS Pixel Forensics & 384-D Subspace Decomposition.

Investigates what actually drives the galaxies previously grouped into 'The floor' on Goodfire-style
radial neuron firing wheels:
  1. Full 384-Neuron Subspace Decomposition across 6 firing bands (50-100%, 20-50%, 10-20%,
     5-10%, 2-5%, 0-2% of max) into four orthogonal additive components:
       (a) Primary Bullseye Prototype Axis inside Core-16
       (b) Orthogonal Core-16 Cross-Talk (secondary tilt of neuron axis e_j across other Core-16 PCs)
       (c) Structured Residual Band (PCs 17-64: mergers, companions, star spikes, curvature)
       (d) High-Frequency Tail Noise (PCs 65-384: true Poisson sky / patch-boundary chatter)
  2. Direct FITS Pixel Computer-Vision Forensics across all 2,095 wheel galaxies in
     `phase11h_geometric_wheels.json`, unmasking why 93-100% of >=5%-max 'floor' galaxies fired:
       - Mechanism 1: Hidden Inner-Core Spindle / Bar (inner 44x44 pixel quadrupole b/a < 0.68 or
         azimuthal m=2 Fourier mode > 0.15 inside a rounder outer SDSS expAB_r halo)
       - Mechanism 2: Uncatalogued Companion / Neighbour-Star Dipole in the 256x256 stamp
         (secondary source peak > 0.36x central peak creating a 2-blob linear bridge or ring excess)
       - Mechanism 3: Mild Continuum / Sub-Threshold Continuation (mild ovals, medium discs, or
         faint 20-44% volunteer-vote spirals below hard catalogue thresholds)
       - Mechanism 4: Orthogonal Core-16 Cross-Talk & Vector Cancellation (primary feature <= 0,
         nudged weakly above zero by secondary scale/flux/colour loadings inside the 16-D pancake)
       - Mechanism 5: True Residual / Low-SNR Noise Floor (Residual PCs 17-384 / SNR < 18 smudges)
  3. Upgrades every point in `phase11h_geometric_wheels.json` with its unmasked forensic class +
     per-band unmasked spectrum, and exports `site/public/data/phase11i_floor_forensics.json`
     with real annotated SDSS cutouts of unmasked floor galaxies!

Strictly CPU-only (safe alongside active MPS training).
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits as astro_fits
from PIL import Image, ImageDraw
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "data/probe_v2"
WHEELS_DOC_JSON = ROOT / "docs/exp_v1/phase11h_geometric_wheels.json"
WHEELS_SITE_JSON = ROOT / "site/public/data/phase11h_geometric_wheels.json"
OUT_DOC_JSON = ROOT / "docs/exp_v1/phase11i_floor_forensics.json"
OUT_SITE_JSON = ROOT / "site/public/data/phase11i_floor_forensics.json"

FORENSIC_CATS = [
    ("Matched Primary/Sibling Geometry", "#1e4d7b", "Already matched by the neuron's primary & sibling geometric wedges."),
    ("Hidden Inner Bar / Pixel Spindle", "#c25e28", "Outer SDSS ellipse looks round, but direct central 44×44 FITS pixels reveal an elongated inner bar or oval spindle (b/a_in < 0.68 or m=2 > 0.15)."),
    ("Uncatalogued Companion / Star Dipole", "#7c4dff", "SDSS metadata only fits the central galaxy, but the stamp contains a bright neighbour galaxy or star creating a 2-source dipole / ring flux."),
    ("Sub-Threshold Continuum Continuation", "#186a46", "Smooth physical continuation (mild 0.58–0.84 ovals or faint 20–44% spirals) that fell between coarse boolean catalogue cutoffs."),
    ("Orthogonal Core-16 Cross-Talk", "#d97706", "Primary feature is neutral or negative, but the neuron's tilted slice through the 16-D pancake picks up secondary halo scale, flux, or colour."),
    ("True Residual / Low-SNR Floor", "#94a3b8", "Genuine irreducible tail: faint seeing-blurred low-SNR smudges or Residual-368 (PCs 17–384) fluctuations."),
]


def _lupton_u8(raw: np.ndarray) -> np.ndarray:
    g, r, i_b = raw[0], raw[1], raw[2]
    g, r, i_b = g - np.median(g), r - np.median(r), i_b - np.median(i_b)
    intensity = np.maximum((i_b + r + g) / 3.0, 0.0)
    scale = float(np.percentile(intensity, 99.4)) + 1e-6
    q = 8.0
    fi = np.arcsinh(q * intensity / scale) / (q * np.maximum(intensity, 1e-8) / scale)
    rgb = np.stack(
        [np.maximum(i_b, 0.0) * fi, np.maximum(r, 0.0) * fi, np.maximum(g, 0.0) * fi * 1.15],
        axis=-1,
    )
    rgb = np.clip(rgb / (float(np.percentile(rgb, 99.85)) + 1e-6), 0.0, 1.0)
    return (rgb[::-1] * 255.0).astype(np.uint8)


def _measure_fits_pixels(oid: int) -> dict:
    fp = PROBE_DIR / f"{int(oid)}.fits"
    with astro_fits.open(fp, memmap=False) as hdul:
        raw = np.asarray(hdul[0].data, dtype=np.float32)
    gb, rb, ib = raw[0] - np.median(raw[0]), raw[1] - np.median(raw[1]), raw[2] - np.median(raw[2])

    # 1. Inner 44x44 pixel quadrupole axis ratio & orientation angle
    in44 = np.maximum(rb[106:150, 106:150], 0.0)
    yy, xx = np.mgrid[-21.5:22.5, -21.5:22.5]
    w = in44 ** 1.5 + 1e-8
    ws = float(w.sum())
    mx = float((w * xx).sum() / ws)
    my = float((w * yy).sum() / ws)
    cxx = float((w * (xx - mx) ** 2).sum() / ws)
    cyy = float((w * (yy - my) ** 2).sum() / ws)
    cxy = float((w * (xx - mx) * (yy - my)).sum() / ws)
    tr = cxx + cyy
    det = max(0.0, cxx * cyy - cxy ** 2)
    disc = float(np.sqrt(max(0.0, tr ** 2 - 4.0 * det)))
    l1 = max(1e-6, 0.5 * (tr + disc))
    l2 = max(1e-6, 0.5 * (tr - disc))
    ba_in = float(np.sqrt(l2 / l1))
    ang_in = 0.5 * float(np.arctan2(2.0 * cxy, cxx - cyy))

    # 2. Wide 180x180 secondary companion / neighbour star peak location & ratio
    wide = np.maximum(rb[38:218, 38:218], 0.0)
    yy2, xx2 = np.mgrid[-89.5:90.5, -89.5:90.5]
    rr2 = np.hypot(xx2, yy2)
    ann = wide.copy()
    ann[rr2 < 24.0] = 0.0
    cpk = float(np.percentile(in44, 99.0)) + 1e-6
    comp_pk = float(np.percentile(ann, 99.85) / cpk)
    cy_pk, cx_pk = np.unravel_index(int(np.argmax(ann)), ann.shape)
    # Convert back to full 256x256 FITS coordinates
    pk_y_fits = int(38 + cy_pk)
    pk_x_fits = int(38 + cx_pk)

    # 3. Azimuthal m=2 spiral/bar Fourier amplitude in 12..48 px annulus
    ann_m = (rr2 >= 12.0) & (rr2 <= 48.0)
    th2 = np.arctan2(yy2, xx2)
    f0 = float(wide[ann_m].sum()) + 1e-6
    c2 = float((wide[ann_m] * np.cos(2.0 * th2[ann_m])).sum())
    s2 = float((wide[ann_m] * np.sin(2.0 * th2[ann_m])).sum())
    m2_amp = float(np.hypot(c2, s2) / f0)

    # 4. Central g - i optical colour index
    g_fl = float(np.maximum(gb[108:148, 108:148], 0.0).sum()) + 1e-5
    i_fl = float(np.maximum(ib[108:148, 108:148], 0.0).sum()) + 1e-5
    gi = float(np.log10(i_fl / g_fl))

    return {
        "ba_in": round(ba_in, 3),
        "ang_in": round(ang_in, 3),
        "comp_pk": round(comp_pk, 3),
        "pk_xy": (pk_x_fits, pk_y_fits),
        "m2_amp": round(m2_amp, 3),
        "gi": round(gi, 3),
        "raw": raw,
    }


def _encode_annotated_exemplar(raw: np.ndarray, mech_idx: int, pinfo: dict) -> str:
    """Create a crisp 112x112 WebP cutout (from central 180x180 region) with subtle forensic overlay."""
    u8 = _lupton_u8(raw)
    # Note: _lupton_u8 flipped vertically (rgb[::-1]), so FITS y -> 255 - y!
    crop = Image.fromarray(u8[38:218, 38:218]).resize((120, 120), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(crop)
    scale = 120.0 / 180.0
    if mech_idx == 1:
        # Highlight inner 44x44 bar/spindle region in warm amber
        c0 = int((90 - 24) * scale)
        c1 = int((90 + 24) * scale)
        draw.ellipse([c0, c0, c1, c1], outline=(245, 158, 11), width=2)
    elif mech_idx == 2:
        # Circle the uncatalogued off-centre companion / star peak in violet!
        px_fits, py_fits = pinfo["pk_xy"]
        py_disp = 255 - py_fits
        cx = int(np.clip((px_fits - 38) * scale, 10, 110))
        cy = int(np.clip((py_disp - 38) * scale, 10, 110))
        draw.ellipse([cx - 13, cy - 13, cx + 13, cy + 13], outline=(167, 139, 250), width=2)
        draw.line([60, 60, cx, cy], fill=(167, 139, 250), width=1)
    buf = io.BytesIO()
    crop.save(buf, format="WEBP", quality=84, method=4)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    t0 = time.time()
    print("[Phase 11I] Loading embeddings, metadata & existing radial wheel corpus...")
    wheels = json.loads(WHEELS_DOC_JSON.read_text())
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    te_ids = z["ids"][39997:]
    E_tr_raw = z["real"][:15000].astype(np.float32)
    E = z["real"][39997:].astype(np.float32)
    mu = E.mean(0, keepdims=True)
    sd = E.std(0, keepdims=True) + 1e-6
    Ez_tr = (E_tr_raw - mu) / sd
    Ez = (E - mu) / sd

    # 1. Full 384-D PCA decomposition
    pca = PCA(n_components=384, random_state=0).fit(Ez_tr)
    V = pca.components_  # (384, 384)
    S = Ez @ V.T         # (34828, 384)
    S16_med = np.median(S[:, :16], axis=0, keepdims=True)
    S16_c = S[:, :16] - S16_med

    Ez_c16 = S[:, :16] @ V[:16, :]
    Ez_r64 = S[:, 16:64] @ V[16:64, :]
    Ez_tail = S[:, 64:] @ V[64:, :]

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(te_ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    df = meta.loc[te_ids].copy()
    oids = df["object_id"].to_numpy() if "object_id" in df.columns else df.index.to_numpy()

    # 2. All-384-Neuron Subspace Decomposition across 6 rings (from 100% down to 0.1%!)
    bands_6 = [
        ("50–100% (Bullseye)", 0.50, 1.01),
        ("20–50% (Near)", 0.20, 0.50),
        ("10–20% (Mid)", 0.10, 0.20),
        ("5–10% (Outer Ring)", 0.05, 0.10),
        ("2–5% (Sub-5% Floor)", 0.02, 0.05),
        ("0–2% (Near-Zero)", 0.001, 0.02),
    ]

    def _subspace_profile_for_neuron(j: int, sgn: float) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        act = Ez[:, j] * sgn
        med = float(np.median(act))
        pos = np.maximum(act - med, 0.0)
        pmax = float(np.percentile(pos, 99.92)) + 1e-6
        frac = pos / pmax

        bull = frac >= 0.50
        if bull.sum() < 5:
            bull = frac >= np.percentile(frac, 99.5)
        proto_dir = S16_c[bull].mean(axis=0)
        proto_dir = proto_dir / (np.linalg.norm(proto_dir) + 1e-9)
        wj_16 = V[:16, j] * sgn

        c_proto = (S16_c @ proto_dir) * float(proto_dir @ wj_16)
        c_tot16 = (Ez_c16[:, j] * sgn) - float(np.median(Ez_c16[:, j] * sgn))
        c_ortho16 = c_tot16 - c_proto
        c_r64 = (Ez_r64[:, j] * sgn) - float(np.median(Ez_r64[:, j] * sgn))
        c_tail = (Ez_tail[:, j] * sgn) - float(np.median(Ez_tail[:, j] * sgn))

        rows = []
        for bname, lo, hi in bands_6:
            m = (frac >= lo) & (frac < hi)
            cnt = int(m.sum())
            if cnt < 10:
                continue
            denom = float(pos[m].mean()) + 1e-8
            # Signed mean shares (shows destructive cancellation < 5%!)
            s_pr = round(float(c_proto[m].mean()) / denom * 100.0, 1)
            s_or = round(float(c_ortho16[m].mean()) / denom * 100.0, 1)
            s_r6 = round(float(c_r64[m].mean()) / denom * 100.0, 1)
            s_tl = round(float(c_tail[m].mean()) / denom * 100.0, 1)
            # Dominant positive driver % among galaxies in this ring (always sums to 100%!)
            stack = np.stack([c_proto[m], c_ortho16[m], c_r64[m], c_tail[m]], axis=1)
            dom = np.argmax(stack, axis=1)
            d_pcts = [round(float((dom == k).mean() * 100.0), 1) for k in range(4)]
            rows.append(
                {
                    "band": bname,
                    "count": cnt,
                    "signed_pct": [s_pr, s_or, s_r6, s_tl],
                    "dom_pct": d_pcts,
                }
            )
        return rows, frac, c_proto, c_ortho16, c_r64, c_tail

    print("[Phase 11I] Computing subspace decomposition across all 384 neurons...")
    agg_signed = {b[0]: [] for b in bands_6}
    agg_dom = {b[0]: [] for b in bands_6}
    for j in range(384):
        skew = float(np.percentile(Ez[:, j], 99.5) + np.percentile(Ez[:, j], 0.5))
        sgn = 1.0 if skew >= 0 else -1.0
        rows, *_ = _subspace_profile_for_neuron(j, sgn)
        for r in rows:
            agg_signed[r["band"]].append(r["signed_pct"])
            agg_dom[r["band"]].append(r["dom_pct"])

    global_384_bands = []
    for bname, _, _ in bands_6:
        ms = np.mean(agg_signed[bname], axis=0)
        md = np.mean(agg_dom[bname], axis=0)
        global_384_bands.append(
            {
                "band": bname,
                "signed_pct": [round(float(x), 1) for x in ms],
                "dom_pct": [round(float(x), 1) for x in md],
            }
        )

    # 3. Direct FITS Pixel Forensics on ALL unique galaxies across the 8 radial wheels!
    unique_gids = sorted({int(k) for k in wheels["galaxies"].keys()})
    print(f"[Phase 11I] Running direct FITS pixel forensics across all {len(unique_gids)} wheel galaxies...")
    pix_cache: dict[int, dict] = {}
    for g in unique_gids:
        pix_cache[g] = _measure_fits_pixels(int(oids[g]))

    # Classify every plotted point on every showcase wheel (especially wi == 7 'The floor'!)
    # AND collect real annotated exemplar galaxies for each of the 4 unmasked floor mechanisms!
    mechanism_exemplars: dict[int, list[dict]] = {1: [], 2: [], 3: [], 4: [], 5: []}
    used_ex_oids: set[int] = set()
    neuron_forensics = []

    for n in wheels["neurons"]:
        nid = int(n["neuron"])
        sgn = float(n["sign"])
        rows, frac, c_proto, c_ortho16, c_r64, c_tail = _subspace_profile_for_neuron(nid, sgn)

        unmatched_counts = [0, 0, 0, 0, 0]  # mech 1..5 counts among wi == 7 points
        tot_unmatched = 0

        for pt in n["points"]:
            # pt is [x, y, wi, zi, f, gIdx] (or already 7 elements if re-run)
            wi, zi, f_val, g = int(pt[2]), int(pt[3]), float(pt[4]), int(pt[5])
            pinfo = pix_cache[g]
            row_df = df.iloc[g]
            exp_ba = float(row_df.get("expAB_r", 0.7))
            feat_v = float(row_df.get("t01_smooth_or_features_a02_features_or_disk_fraction", 0.0) or 0.0)
            snr_v = float(row_df.get("snr_r", 30.0) or 30.0)
            mag_v = float(row_df.get("modelMag_r", 16.5) or 16.5)

            if wi != 7:
                f_cat = 0  # Already matched by neuron's 7 catalogue wedges
            else:
                tot_unmatched += 1
                # Priority order grounded in direct FITS pixel & subspace evidence:
                if pinfo["comp_pk"] > 0.38:
                    f_cat = 2  # Uncatalogued Companion / Neighbour-Star Dipole in stamp!
                elif exp_ba >= 0.62 and (pinfo["ba_in"] < 0.67 or pinfo["m2_amp"] > 0.155):
                    f_cat = 1  # Hidden Inner Bar / Inner Pixel Spindle inside a ROUNDER outer halo (exp_ba >= 0.62)!
                elif exp_ba < 0.62 or (
                    c_proto[g] > 0.35 * max(c_proto[g] + c_ortho16[g], 1e-5)
                    and ((0.55 <= exp_ba <= 0.86) or (feat_v >= 0.20))
                ):
                    f_cat = 3  # Sub-threshold / Intermediate Continuum Continuation (e.g. 0.42 <= b/a < 0.62 spindles or mild ovals)!
                elif c_ortho16[g] > max(c_proto[g], c_r64[g] + c_tail[g]):
                    f_cat = 4  # Orthogonal Core-16 Cross-Talk (secondary tilt inside 16-D pancake)!
                elif snr_v < 20.0 or mag_v > 16.95 or (c_r64[g] + c_tail[g] >= c_proto[g]):
                    f_cat = 5  # True Residual / Low-SNR Noise Floor
                else:
                    f_cat = 3  # Mild geometric continuation

                unmatched_counts[f_cat - 1] += 1

                # Save top annotated real SDSS cutout exemplars of each unmasked mechanism!
                oid_int = int(oids[g])
                qualifies_ex = (f_cat != 1) or (exp_ba >= 0.66 and (pinfo["ba_in"] < 0.65 or pinfo["m2_amp"] > 0.17))
                if qualifies_ex and len(mechanism_exemplars[f_cat]) < 6 and oid_int not in used_ex_oids and f_val >= 0.08:
                    used_ex_oids.add(oid_int)
                    note = ""
                    if f_cat == 1:
                        note = f"Outer b/a={exp_ba:.2f} (round), yet inner 44×44 px b/a={pinfo['ba_in']:.2f}, m=2={pinfo['m2_amp']:.2f}"
                    elif f_cat == 2:
                        note = f"Off-centre companion/star peak = {int(pinfo['comp_pk']*100)}% of nucleus flux"
                    elif f_cat == 3:
                        note = f"Continuum spindle/oval (b/a={exp_ba:.2f}, feat={int(feat_v*100)}%, Proto +{c_proto[g]:.2f}σ)"
                    elif f_cat == 4:
                        note = f"Primary proto {c_proto[g]:+.2f}σ offset by Ortho-Core16 +{c_ortho16[g]:.2f}σ"
                    else:
                        note = f"Faint/residual tail (r={mag_v:.1f}m, SNR={snr_v:.0f}, Res +{c_r64[g]+c_tail[g]:.2f}σ)"
                    mechanism_exemplars[f_cat].append(
                        {
                            "neuron": nid,
                            "neuron_title": n["title"].replace(" Detector", ""),
                            "oid": str(oid_int),
                            "frac_pct": round(f_val * 100.0, 1),
                            "note": note,
                            "img": _encode_annotated_exemplar(pinfo["raw"], f_cat, pinfo),
                        }
                    )

            if len(pt) == 6:
                pt.append(int(f_cat))
            else:
                pt[6] = int(f_cat)

        # Also store pixel metrics compactly on wheels["galaxies"] for hover tooltips!
        denom_u = max(tot_unmatched, 1)
        breakdown_pct = [round(100.0 * c / denom_u, 1) for c in unmatched_counts]

        # Build forensic band spectrum for the sampled points across rings so the wheel can switch to Forensic Mode!
        f_bands = []
        for bname, lo, hi in [
            ("50–100% (Core)", 0.50, 1.01),
            ("20–50% (Near)", 0.20, 0.50),
            ("10–20% (Mid)", 0.10, 0.20),
            ("5–10% (Broad)", 0.05, 0.10),
        ]:
            b_pts = [p for p in n["points"] if lo <= p[4] < hi]
            bcnt = max(len(b_pts), 1)
            f_pcts = [round(100.0 * sum(1 for p in b_pts if p[6] == k) / bcnt, 1) for k in range(6)]
            f_bands.append({"band": bname, "pcts": f_pcts})

        n["spec_forensic"] = f_bands
        n["floor_unmasked_pct"] = breakdown_pct

        print(
            f"  Neuron #{nid:3d} ({n['title']:34s}) | Former floor unmasked -> "
            f"InnerBar/Spindle {breakdown_pct[0]:4.1f}% | CompanionDipole {breakdown_pct[1]:4.1f}% | "
            f"MildContinuum {breakdown_pct[2]:4.1f}% | OrthoCore16 {breakdown_pct[3]:4.1f}% | TrueNoiseFloor {breakdown_pct[4]:4.1f}%"
        )
        neuron_forensics.append(
            {
                "neuron": nid,
                "title": n["title"],
                "unmasked_pct": breakdown_pct,
                "subspace_bands": rows,
            }
        )

    # Save compact pixel tags into wheels["galaxies"] ([slot, oid, ba, rad, mag, edge, spiral, smooth, bar, ba_in, comp_pk, m2_amp])
    for gk, g_arr in wheels["galaxies"].items():
        pi = pix_cache[int(gk)]
        wheels["galaxies"][gk] = g_arr[:9] + [pi["ba_in"], pi["comp_pk"], pi["m2_amp"]]

    wheels["forensic_categories"] = [
        {"name": name, "color": col, "desc": desc} for name, col, desc in FORENSIC_CATS
    ]

    # Write upgraded wheels JSON to both docs/exp_v1 and site/public/data!
    w_bytes = json.dumps(wheels, separators=(",", ":"))
    WHEELS_DOC_JSON.write_text(w_bytes)
    WHEELS_SITE_JSON.write_text(w_bytes)

    forensics_out = {
        "forensic_categories": [
            {"name": name, "color": col, "desc": desc} for name, col, desc in FORENSIC_CATS[1:]
        ],
        "global_384_subspace_bands": global_384_bands,
        "neurons": neuron_forensics,
        "exemplars": {str(k): v for k, v in mechanism_exemplars.items()},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    f_bytes = json.dumps(forensics_out, separators=(",", ":"))
    OUT_DOC_JSON.write_text(f_bytes)
    OUT_SITE_JSON.write_text(f_bytes)
    print(f"[Phase 11I] Done in {forensics_out['elapsed_sec']}s -> {OUT_SITE_JSON} ({OUT_SITE_JSON.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
