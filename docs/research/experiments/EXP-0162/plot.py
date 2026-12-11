"""Plot matched ideal, model atlas and sampled atlas at nominal phase."""
from pathlib import Path
import json
from matplotlib import pyplot as plt

root = Path(__file__).resolve().parent
d = json.loads((root / 'report.json').read_text())
scenes = {
    'local-fine-only': 'Archived fine cloud',
    'broad-with-thin': 'Archived broad cloud + thin sheet',
    'broad-plus-fine-manufactured': 'Manufactured broad + fine clouds',
}
methods = {
    'analytic': ('Finite Gaussian', 'black', 'o'),
    'atlas_dense': ('Converged CPU atlas', '#2e6699', 's'),
    'atlas_5': ('Five atlas samples', '#cf551f', 'D'),
}
fig, grid = plt.subplots(2, 3, figsize=(11.5,6.2), sharex=True, sharey='row', layout='constrained')
fig.suptitle('Finite point-source transmission at the internal along-arm pose')
for ix, (scene, label) in enumerate(scenes.items()):
    anchors = [r for r in d['rows'] if r['scene'] == scene and r['section'] == 'fly-axis'
               and r['eye_translation_depth_cell'] == r['grid_phase_depth_cell'] == 0]
    x = [r['point_depth_ray_sigma'] for r in anchors]
    for iy, band in enumerate(('FUV', 'g')):
        ax = grid[iy, ix]
        for method, (legend,color,marker) in methods.items():
            y = [r['transmission'][method][iy] for r in anchors]
            ax.plot(x,y,label=legend,marker=marker,color=color)
        if iy == 0:
            ax.set_title(label)
        else:
            ax.set_xlabel('Emitter depth in cloud ray σ')
        if ix == 0:
            ax.set_ylabel(f'{band} transmission')
        ax.set_xticks([-1,0,1])
        ax.set_ylim(-.02,1.04)
        ax.grid(alpha=.2)
grid[0,0].legend(loc='lower left',fontsize=8)
fig.savefig(root / 'transmission.png', dpi=150)
