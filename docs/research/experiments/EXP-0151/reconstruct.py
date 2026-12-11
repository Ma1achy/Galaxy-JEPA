"""Reconstruct the field-position-dependent SDSS KL response at native sampling."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from astropy.io import fits
import numpy as np

HASHES={3818:'3e28300ec10a8df7c0d68addbf307efed5b1c7a32956b1a638ee6eb5dcfec88b',
        5080:'ada9a2ee2c394455fa66bf2aef50b4cb31bb1160fc44fd68a71d69116a0cce7d'}


def native_psf(table,row,col):
    row_pow=.001*row
    col_pow=.001*col
    coeffs=[]
    for k in range(len(table)):
        nr=int(table[k]['nrow_b']);nc=int(table[k]['ncol_b'])
        matrix=table[k]['c'][:nc,:nr].T.astype(float)
        weight=np.polynomial.polynomial.polyval2d(row_pow,col_pow,matrix)
        coefficient_by_sum=sum(matrix[i,j]*row_pow**i*col_pow**j for i in range(nr) for j in range(nc))
        assert np.isclose(weight,coefficient_by_sum,atol=1e-11,rtol=1e-10)
        coeffs.append(weight)
    raw=np.asarray(table['rrows'].tolist(),dtype=float)
    ny,nx=int(table[0]['rnrow']),int(table[0]['rncol'])
    assert raw.shape==(len(table),nx*ny)
    assert np.all(table['rnrow']==ny) and np.all(table['rncol']==nx)
    native=np.asarray(coeffs)@raw
    native=native.reshape(ny,nx)
    assert np.all(np.isfinite(native)) and native.sum()>0
    return native/native.sum(), np.asarray(coeffs), raw


def diameter(p, axis, scale):
    line=p[p.shape[0]//2,:] if axis=='column' else p[:,p.shape[1]//2]
    c=len(line)//2
    threshold=.5*line[c]
    radii=[]
    for side in [line[c:],line[c::-1]]:
        i=int(np.flatnonzero(side<threshold)[0])
        radii.append(i-1+(side[i-1]-threshold)/(side[i-1]-side[i]))
    return float(sum(radii)*scale)


def shape_metrics(psf,scale):
    assert psf.shape==(51,51)
    u=(np.arange(psf.shape[0])-25)*scale
    r=np.hypot(u[:,None],u)
    volume=float(psf.sum())
    return {'native_FWHM_row_column_arcsec':[diameter(psf,a,scale) for a in ['row','column']],
            'sampled_central_pixel_fraction':float(psf[25,25]/volume),
            'negative_signed_integral_fraction':float(psf[psf<0].sum()/volume),
            'sampled_encircled_fraction':{str(radius):float(psf[r<=radius].sum()/volume) for radius in [1.19,2.38,3.96,7.92]},
            'integer_one_pixel_cardinal_mean_over_diagonal_at_different_radius':float(
                np.mean([psf[25,24],psf[25,26],psf[24,25],psf[26,25]])/
                np.mean([psf[24,24],psf[26,24],psf[24,26],psf[26,26]]))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('package',type=Path)
    a=p.parse_args()
    out=a.package
    gates=json.loads((out/'exact_gate.json').read_text())
    head=json.loads((out/'native_headers.json').read_text())
    prior=json.loads((out/'preflight.json').read_text())
    records={x['object_id']:x for x in prior['tested']}
    derived={};panels={}; local_kernels={}
    match=json.loads((out/'point_matches.json').read_text())
    secondary_observed=json.loads((out/'backup_points.json').read_text())[match['source_object_id']]['profile_candidates']
    for oid,row in gates['verified'].items():
        if not row['eligible']:
            continue
        run,camcol,field=[row['field'][key] for key in ('run','camcol','field')]
        raw=out/'local-raw'/f'psField-{run:06d}-{camcol}-{field:04d}.fit'
        payload=raw.read_bytes()
        h=sha256(payload).hexdigest()
        assert h==HASHES[run] and len(payload)==head[oid]['psfield']['file_size']
        assert sha256(payload[:2880]).hexdigest()==head[oid]['psfield']['header_sha256']
        with fits.open(raw) as f:
            header=f[0].header
            assert all(header[k]==row['field'][key] for k,key in [('RUN','run'),('CAMCOL','camcol'),('FIELD','field')])
            corners=[(350,350),(350,1695),(1140,350),(1140,1695)]
            y,x=row['PhotoObjAll_centroid_row_col_px']
            sites={'galaxy':(y,x),'field_centre':(744.5,1024.),**{f'inner_corner_{i}':site for i,site in enumerate(corners)}}
            qa = f[6].data[0]
            assert qa['field'] == field
            field_record={'sdss_field':row['field'],'psField_sha256':h,'bytes':len(payload),
                          'primary_header_r_filter_seeing_available':{k:header.get(k) for k in ('PSP_ID','V_ID','FILTER','PSF_WIDTH','PSF_SIG','RERUN') if k in header},
                          'CAS_field_r_psfWidth_arcsec':records[oid]['psfWidth_r'],
                          'psField_QA':{'psp_status':int(qa['psp_status']),'ugriz_status':qa['status'].tolist(),
                                       'ugriz_fit_star_counts':qa['psf_nstar'].tolist(),
                                       'ugriz_catalogue_PSF_width_arcsec':qa['psf_width'].tolist()},'positions':{}}
            assert abs(qa['psf_width'][2]-records[oid]['psfWidth_r'])<1e-6
            if oid==match['source_object_id']:
                checked=[]
                for point, result in zip(secondary_observed,match['point_matches'],strict=True):
                    assert point['xy_stamp_px_0_indexed']==result['xy_stamp_px_0_indexed']
                    primary=[v for v in result['matches'] if v['mode']==1 and v['separation_arcsec']<.5]
                    if len(primary)==1 and primary[0]['type']==6 and primary[0]['clean']==1:
                        star=primary[0]
                        response,_,_=native_psf(f[3].data,star['rowc_r'],star['colc_r'])
                        local_kernels[f'{oid}_r_matched_star']=response
                        metrics=shape_metrics(response,row['native_pixel_scale_arcsec'])
                        checked.append({'xy_stamp_px_0_indexed':point['xy_stamp_px_0_indexed'],
                                        'CAS_deblend_parent_in_matching_window':any(r['mode']==3 and r['nChild']>0 for r in result['matches']),
                                        'candidate_observed_Moffat_geom_FWHM_arcsec':point['r_geom_FWHM_arcsec'],
                                        'sampled_psField_at_star_r_axis_FWHM_arcsec':metrics['native_FWHM_row_column_arcsec'],
                                        'estimator_and_independence_limit':'Different width estimators, no proof the source was held apart from photo PSF training'})
                field_record['observed_Dev_point_crosscheck']=checked
            for band,index in [('g',2),('r',3),('i',4)]:
                part=f[index].data
                assert len(part)==4
                locations={}
                for name,(r,c) in sites.items():
                    psf,coef,raws=native_psf(part,r,c)
                    fewer=(coef[:3]@raws[:3]).reshape(psf.shape)
                    fewer/=fewer.sum()
                    stats=shape_metrics(psf,row['native_pixel_scale_arcsec'])
                    stats.update(Photo_centroid_row_column_px=[r,c],eigenvalue_mixture_coefficients=coef.tolist(),
                                 three_basis_vs_full_native_L1=float(np.abs(psf-fewer).sum()))
                    local_kernels[f'{oid}_{band}_{name}']=psf
                    if name=='galaxy':
                        panels[(oid,band)]=psf
                    locations[name]=stats
                field_record['positions'][band]=locations
        derived[oid]=field_record
    kernel_pack=out/'local-raw/reconstructed_psfs.npz'
    np.savez_compressed(kernel_pack,**local_kernels)
    (out/'reconstruction.json').write_text(json.dumps({'exact_gate_sha256':sha256((out/'exact_gate.json').read_bytes()).hexdigest(),
                                                       'no_frame_pixels_decoded':True,
                                                       'local_signed_kernel_npz_sha256':sha256(kernel_pack.read_bytes()).hexdigest(),
                                                       'local_signed_kernel_array_keys':list(local_kernels),'fields':derived},indent=2,allow_nan=False)+'\n')
    figure(out/'native_psfs.png',panels,records)


def figure(path,panels,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    ids=list(dict.fromkeys(key[0] for key in panels.keys()))
    fig,axs=plt.subplots(len(ids),3,figsize=(8.6,5.8),layout='constrained')
    for oid,panel in zip(ids,axs,strict=True):
        r=records[oid]
        for band,ax in zip('gri',panel,strict=True):
            p=panels[oid,band][16:35,16:35]
            ax.imshow(np.ma.masked_less_equal(p,0),origin='lower',interpolation='nearest',cmap='viridis', norm=LogNorm(1e-5,.15),extent=(-9.5,9.5,-9.5,9.5))
            ax.set_xticks([-8,-4,0,4,8]);ax.set_yticks([-8,-4,0,4,8])
            ax.set_title(f"{r['run']}-{r['camcol']}-{r['field']} · {band}",fontsize=10)
    fig.supxlabel('Native detector column offset (pixels)')
    fig.supylabel('Native detector row offset (pixels)')
    fig.suptitle('SDSS DR17 · Reconstructed PSF at admitted DEV target positions')
    fig.savefig(path,dpi=140)


if __name__=='__main__':
    main()
