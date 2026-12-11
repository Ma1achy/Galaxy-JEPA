"""Read only already admitted DEV artifacts. No native forward rendering."""
import ast
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve()
EXPERIMENTS = ROOT / 'docs/research/experiments'
DATA = ROOT / 'datasets/splat_realism_bench'
LOCAL = DATA / 'iteration16_takeover'
sys.path.insert(0, str(EXPERIMENTS / 'EXP-0090'))
from compact import KPC_PER_ARCSEC, PIX, load, mapped_image


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def q10_50_90(x):
    return np.quantile(x, [.1, .5, .9]).tolist() if len(x) else None


def existing_legus_selection():
    source = EXPERIMENTS / 'EXP-0160/measure.py'
    pkg = OUT / 'catalogue-links'
    pkg.mkdir(exist_ok=True)
    for name in ('gate.json', 'acquisition.json', 'DESIGN.md', 'F555W.header'):
        if not (pkg / name).exists():
            (pkg / name).symlink_to(EXPERIMENTS / 'EXP-0160' / name)
    if not (pkg / 'local-raw').exists():
        (pkg / 'local-raw').symlink_to(LOCAL / 'legus_m51_cluster_age_screen', target_is_directory=True)
    tree = ast.parse(source.read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    selection = next(i for i, stmt in enumerate(main.body) if isinstance(stmt, ast.Assign) and
                     any(isinstance(t, ast.Name) and t.id == 'choices' for t in stmt.targets))
    main.body[selection + 1:] = ast.parse('return choices, x, y, r, arm, signed, phot_valid, v, ci, age').body
    tree.body = [node for node in tree.body if not isinstance(node, ast.If)]
    ns = {}
    exec(compile(ast.fix_missing_locations(tree), str(source), 'exec'), ns)
    argv = sys.argv
    try:
        sys.argv = ['measure.py', str(pkg), str(LOCAL / 'm51_sings_dev/m51_sings_dev_common.fits'),
                    str(LOCAL / 'm51_arm_profiles/continuum_tracks.npz'), str(EXPERIMENTS / 'EXP-0133/contrast.json')]
        choices, x, y, rady, arm, signed, valid, mag, ci, age = ns['main']()
    finally:
        sys.argv = argv
    info = {}
    for name, selection in choices.items():
        if name not in ('primary_human_class12', 'human_association_class3_excluded_from_primary', 'ML_only_class12_sensitivity'):
            continue
        info[name] = []
        for arm_id, lo, hi in ((0,65,95),(0,95,125),(1,65,95),(1,95,125)):
            for age_lo, age_hi in ((1,200),(1,10)):
                elig = selection & (arm == arm_id) & (rady >= lo) & (rady < hi) & (age >= age_lo) & (age < age_hi)
                keep = elig & valid[:,4]
                m, concentration = mag[keep,4], ci[keep]
                flux = 10 ** (-.4 * m)
                projected = np.column_stack((x[keep], y[keep] * np.cos(np.deg2rad(22)))) * 1000 * KPC_PER_ARCSEC
                intervals = [104,208,416,832]
                pairs = np.histogram(pdist(projected), bins=intervals)[0]
                flux_weighted = np.histogram(pdist(projected), bins=intervals, weights=flux[np.triu_indices(len(flux),1)[0]] * flux[np.triu_indices(len(flux),1)[1]])[0]
                expected = (flux.sum() ** 2 - np.square(flux).sum()) / 2
                rho = float(spearmanr(-m,concentration).statistic) if len(m) >= 8 else None
                info[name].append({'arm': arm_id, 'radius_arcsec_half_open': [lo,hi], 'age_Myr_half_open': [age_lo,age_hi],
                   'count_eligible': int(elig.sum()), 'count_F814W_available': int(keep.sum()),
                   'F814W_Vega_mag_immutable_q10_q50_q90': q10_50_90(m), 'F555W_CI_q10_q50_q90': q10_50_90(concentration),
                   'rho_luminosity_vs_F555W_CI_descriptive': rho,'pair_distances_pc_intervals': intervals,
                   'pairs': pairs.tolist(),'fraction_of_all_pair_flux_products': (flux_weighted / expected).tolist() if expected > 0 else None})
    return {'selections': info, 'canonical_selection_program_sha256': sha(source)}


def main():
    phat = json.loads((DATA / 'manifest.json').read_text())
    targets = [e for e in phat['entries'] if e['split']=='DEV' and e['uid']=='modea_hst_m31_phat_dev_p0']
    assert len(targets) == 1
    entry = targets[0]
    assert entry['bands'][2] == 'hst.F814W'
    path = DATA / entry['npy_path']
    image = np.load(path, allow_pickle=False, mmap_mode='r')[2].astype(float)
    assert image.shape == (256,256) and np.isfinite(image).all()
    fig, ax = plt.subplots(figsize=(4.3,4.8))
    floor, maximum = np.quantile(image,[.05,.999])
    ax.imshow(np.arcsinh(np.maximum((image-floor) / (maximum-floor) * 12,0)), cmap='gray', origin='lower')
    ax.set_title('PHAT DEV p0 · nominal F814W\nHiPS cutout, display scaled', fontsize=10)
    ax.plot([15,95],[15,15],c='white',lw=2)
    ax.text(55,19,'4″',color='white',ha='center')
    ax.set(xticks=[],yticks=[])
    fig.tight_layout()
    fig.savefig(OUT / 'phat-native.png',dpi=150)
    plt.close(fig)
    frames, digests, _ = load(ROOT)
    prior = json.loads((EXPERIMENTS/'EXP-0090/report.json').read_text())
    assert {str(Path(k).relative_to(ROOT)): v for k,v in digests.items()} == prior['input_sha256']
    fig, axes = plt.subplots(2,5,figsize=(12,5.3),layout='constrained')
    for col,(name,frame) in enumerate(frames.items()):
        broad, mask = mapped_image(frame.base,frame.mask,2.5,6.)
        ix = np.flatnonzero(frame.rad == 105)[0]
        xy = frame.map(*frame.primary[1,ix],frame.center,PIX)
        x,y = map(lambda c:int(np.rint(c)),xy)
        cut = np.s_[y-48:y+49,x-48:x+49]
        valid = (frame.mask & mask)[cut]
        values = frame.base[cut]
        upper = np.percentile(values[valid],99.6)
        view = np.ma.masked_where(~valid,np.arcsinh(values*7/max(upper,frame.floor)))
        axes[0,col].imshow(view,cmap='gray',origin='lower')
        axes[0,col].set_title(name.replace('synthetic_','Rosse ').replace('_',' '))
        delta = ((frame.base - broad) / np.maximum(frame.floor,broad))[cut]
        axes[1,col].imshow(np.ma.masked_where(~valid,delta),cmap='RdBu_r',origin='lower',vmin=-.6,vmax=.6)
        for ax in axes[:,col]: ax.set(xticks=[],yticks=[])
    axes[0,0].set_ylabel('2.5″ matched linear signal\n(shown with per-panel stretch)')
    axes[1,0].set_ylabel('2.5″ vs 6″ contrast\n(same scale, −0.6 to +0.6)')
    fig.suptitle('One fixed primary-arm location at disk radius 105″ · DEV')
    fig.savefig(OUT / 'matched-structure.png',dpi=125)
    plt.close(fig)
    native = json.loads((EXPERIMENTS / 'EXP-0107/report.json').read_text())
    profiles=[]
    for p in native['profiles']:
        profiles.append({'slot':p['slot'], 'matched_F814W_margin':p['matched_native']['flux'],
            'matched_covariance_FWHM_pc':p['matched_native']['covariance_equivalent_FWHM_px']*PIX*1000*KPC_PER_ARCSEC,
            'native_covariance_FWHM_pc':p['native']['covariance_equivalent_FWHM_px']*PIX*1000*KPC_PER_ARCSEC,
            'native_half_light_diagnostic_pc':p['native']['half_light_parent_metric_equal_area_radius_px']*PIX*1000*KPC_PER_ARCSEC})
    result={'PHAT_DEV':{'entry':entry, 'sha256':sha(path), 'float_quantiles':q10_50_90(image.flatten()),
            'pixel_counts_distinct':len(np.unique(image)), 'zero_fraction':float(np.mean(image==0))},
            'verified_matched_input_sha256':prior['input_sha256'], 'LEGUS_DEV':existing_legus_selection(), 'native_profile_scales':profiles}
    (OUT / 'report.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
