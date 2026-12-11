"""Reproduce conditional UKIDSS source support and the fixed candidate colour comparison."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
raw = (root/'local-raw/sources.csv').read_bytes()
record = json.loads((root/'acquisition.json').read_text())
assert sha256(raw).hexdigest() == record['sha256'] and len(raw)==record['bytes']
rows = list(csv.DictReader(io.StringIO(raw.decode())))
assert len(rows)==record['rows'] and len({r['sourceid'] for r in rows})==len(rows)
gate = json.loads((root/'gate.json').read_text())
bounds = gate['ukidss_rectangle_icrs_deg']
counts = json.loads((root/'counts.json').read_text())['counts']
rng = np.random.default_rng(172)


def vector(key):
    return np.array([float(row[key]) if row[key].strip() else np.nan for row in rows])


def photometry(prefix, upper):
    mag, err, bits = [vector(prefix+suffix) for suffix in ('apermag3','apermag3err','pperrbits')]
    basic = (mag>=9) & (mag<=upper) & (err>0) & (err<.15) & (bits>=0) & (bits<256)
    return mag, err, basic


ra, de = vector('ra'), vector('dec')
assert np.all((ra>=bounds['ra'][0])&(ra<=bounds['ra'][1])&(de>=bounds['dec'][0])&(de<=bounds['dec'][1]))
seam, frames = np.array([r['priorsec'] for r in rows]), np.array([r['framesetid'] for r in rows])
assert np.all((seam=='0')|(seam==frames))
cls = vector('mergedclass')
k, ke, good_k = photometry('k_1',17)
j, je, good_j = photometry('j',20)
h, he, good_h = photometry('h',20)
assert np.all(good_k & np.isin(cls,[-1,-2]))
valid = good_j & good_h
strict = valid & (cls==-1) & (je<.05) & (he<.05) & (ke<.05)
assert int(good_k.sum())==counts['k1']['n']
assert int(good_h.sum())==counts['hk1']['n']
assert int(valid.sum())==counts['jhk1']['n']
assert int(strict.sum())==counts['strict']['n']
gal = SkyCoord(ra,de,unit='deg').galactic
lon_offset = (gal.l.deg-30.)*3600
lat = gal.b.arcsec
north = lat>=0
jk, jh, hk = j-k,j-h,h-k


def wilson(hits,total):
    if not total:
        return None
    p, z = hits/total, 1.959963984540054
    denom = 1+z*z/total
    center = (p+z*z/(2*total))/denom
    spread = z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/denom
    return [float(center-spread),float(center+spread)]


def candidate(selection,slope,width):
    return selection & (hk>=.12) & (np.abs(jh-.54-slope*(hk-.12))<=width)


candidates = {
    'nominal':candidate(valid,1.79,.20),
    'lower_slope':candidate(valid,1.60,.20),
    'higher_slope':candidate(valid,1.98,.20),
    'narrow_strip':candidate(valid,1.79,.15),
    'wide_strip':candidate(valid,1.79,.25),
    'strict':candidate(strict,1.79,.20),
}


def median_delta(which):
    if np.any(which & north) and np.any(which & ~north):
        return float(np.median(jk[which&north])-np.median(jk[which&~north]))
    return None


def contrast_interval(northern,southern):
    if not (len(northern) and len(southern)):
        return None
    deltas = np.median(rng.choice(northern,size=(5000,len(northern))),axis=1) - np.median(rng.choice(southern,size=(5000,len(southern))),axis=1)
    return np.quantile(deltas,[.00625,.99375]).tolist()


def half_support(mask):
    denom = int(mask.sum())
    keep = int((valid&mask).sum())
    return {'k':denom,'hk':int((mask&good_h).sum()),'jh_k':keep,
            'strict':int((strict&mask).sum()),'candidate':int((candidates['nominal']&mask).sum()),
            'retention': keep/denom if denom else None,'retention_ci95':wilson(keep,denom),
            'frame_sets':int(len(set(frames[mask])))}


bins = [(9,11),(11,13),(13,15),(15,17)]
profiles = []
for lo,hi in bins:
    bin_mask = (k>=lo)&((k<=hi) if hi==17 else (k<hi))
    s, n = half_support(bin_mask&~north), half_support(bin_mask&north)
    halves = (s,n)
    shared_frames = len(set(frames[bin_mask&north]) & set(frames[bin_mask&~north]))
    difference = median_delta(bin_mask&candidates['nominal'])
    interval = contrast_interval(jk[bin_mask&north&candidates['nominal']], jk[bin_mask&~north&candidates['nominal']])
    variants = {name:{'north':int((bin_mask&mask&north).sum()),'south':int((bin_mask&mask&~north).sum()),
                      'difference_mag':median_delta(bin_mask&mask)} for name,mask in candidates.items() if name!='nominal'}
    sensitivity_comparable = [name for name,v in variants.items() if min(v['north'],v['south'])>=10]
    checks = {'k_support':all(t['k']>=40 for t in halves), 'candidate_support':all(t['candidate']>=20 for t in halves),
              'retention_lower_bound':all(t['retention_ci95'] is not None and t['retention_ci95'][0]>=.60 for t in halves),
              'retention_gap':all(t['retention'] is not None for t in halves) and abs(s['retention']-n['retention'])<=.15,
              'shared_frame_set':bool(shared_frames),
              'sensitivity_sign':difference is not None and all(np.sign(variants[name]['difference_mag'])==np.sign(difference) for name in sensitivity_comparable),
              'interval_resolves_threshold':bool(interval and abs(interval[1]-interval[0])/2<=.20 and not (interval[0]<=0<=interval[1])),
              'minimum_effect':difference is not None and abs(difference)>=.20}
    checks = {key:bool(value) for key,value in checks.items()}
    profiles.append({'k_range':[lo,hi],'south':s,'north':n,'shared_frame_sets':shared_frames,
                     'north_minus_south_median_jk_mag':difference,'bootstrap_ci98_75_mag':interval,
                     'sensitivity':variants,'comparable_sensitivities':sensitivity_comparable,
                     'checks':checks,'detected':all(checks.values())})

epochs = vector('epoch')
report = {
    'rows':len(rows),
    'quality_sample':{name:value['n'] for name,value in counts.items()},
    'north':half_support(north),'south':half_support(~north),
    'position_epoch_range_years':[float(np.nanmin(epochs)),float(np.nanmax(epochs))] if np.isfinite(epochs).any() else None,
    'quadrants':{f'{vertical}_{horizontal}':half_support(vmask&hmask)
                 for vertical,vmask in [('north',north),('south',~north)]
                 for horizontal,hmask in [('east',lon_offset>=0),('west',lon_offset<0)]},
    'profiles':profiles,
    'detected_bin_count':sum(p['detected'] for p in profiles),
}
(root/'report.json').write_text(json.dumps(report,indent=2)+'\n')

fig,ax = plt.subplots(2,2, figsize=(11,9),layout='constrained')
colors = {'South':'tab:blue','North':'tab:orange'}
for label,side in [('South',~north),('North',north)]:
    color = colors[label]
    prim = side&valid
    clump = side&candidates['nominal']
    ax[0,0].scatter(lon_offset[side],lat[side], marker='.',s=6,alpha=.14,color=color)
    ax[0,0].scatter(lon_offset[prim],lat[prim], marker='.',s=11,alpha=.44,color=color,label=label)
    ax[0,1].scatter(jk[prim],k[prim],s=8,alpha=.25,color=color)
    ax[0,1].scatter(jk[clump],k[clump],s=11,alpha=.56,color=color,label=label)
    ax[1,0].scatter(hk[prim],jh[prim],s=8,alpha=.25,color=color)
    centers = np.array([sum(p['k_range'])/2 for p in profiles])
    values = [p[label.lower()]['retention'] for p in profiles]
    ci = [p[label.lower()]['retention_ci95'] for p in profiles]
    exists = np.array([v is not None for v in values])
    vals = np.array([v for v in values if v is not None])
    conf = np.array([v for v in ci if v is not None]).reshape(-1,2)
    ax[1,1].errorbar(centers[exists],vals,yerr=[np.maximum(vals-conf[:,0],0),np.maximum(conf[:,1]-vals,0)],
                     color=color,marker='o',capsize=3,label=label)
ax[0,0].set(xlabel='Galactic longitude from l = 30° (arcsec)',ylabel='Galactic latitude (arcsec)',
            title='Catalogue position and usable JHK')
ax[0,0].axhline(0,color='.4',lw=.7)
ax[0,0].set_aspect('equal')
ax[0,0].legend()
ax[0,1].set(xlabel='J − K₁ (mag)',ylabel='K₁ (mag)',title='Colour–magnitude diagram')
ax[0,1].invert_yaxis()
ax[0,1].legend(title='Colour strip highlighted')
x = np.array([.12,1.8])
middle = .54+1.79*(x-.12)
ax[1,0].fill_between(x,middle-.20,middle+.20,alpha=.10,color='black')
ax[1,0].set(xlabel='H − K₁ (mag)',ylabel='J − H (mag)',title='Fixed red-clump-colour candidate strip')
ax[1,1].set(xlabel='Observed K₁ bin centre (mag)',ylabel='JHK / selected K₁',title='Conditional retention and Wilson 95% intervals',ylim=(0,1.05))
ax[1,1].axhline(.60,color='.4',lw=.7,ls='--')
ax[1,1].legend()
fig.savefig(root/'cmd.png',dpi=140)
