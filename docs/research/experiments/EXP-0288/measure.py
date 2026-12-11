import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

SIGMAS = (1, 2, 4)
BANDS = ('g', 'r', 'z')
IDS = ('decals_merger_arp244_antennae', 'decals_merger_arp256')
Y, X = np.indices((256, 256))
R2 = (Y - 127.5)**2 + (X - 127.5)**2
ANNULUS = (R2 >= 90**2) & (R2 < 115**2)
SEARCH = R2 <= 48**2


def measure(image):
    if image.shape != (3, 256, 256) or not np.isfinite(image).all():
        raise ValueError('Expected finite three-band 256 by 256 input')
    rows = []
    for band, plane in zip(BANDS, image):
        background = float(np.median(plane[ANNULUS]))
        for sigma in SIGMAS:
            smoothed = gaussian_filter(plane.astype(np.float64) - background, sigma=sigma)
            edge = smoothed[ANNULUS]
            median = float(np.median(edge))
            deviation = float(1.4826 * np.median(np.abs(edge - median)))
            if deviation <= 0:
                raise ValueError('Noise floor is undefined on the annulus')
            local = smoothed == maximum_filter(smoothed, size=5)
            coords = np.argwhere(SEARCH & local & (smoothed > median + 6 * deviation))
            order = sorted(map(tuple, coords), key=lambda point: (-smoothed[point], *point))
            peaks = []
            for y, x in order:
                if any((y - py)**2 + (x - px)**2 <= 13**2 for py, px, _ in peaks):
                    continue
                peaks.append((int(y), int(x), float(smoothed[y, x] - median)))
            row = dict(band=band, sigma=sigma, background=background, robust_deviation=deviation,
                       peaks=[{'y': y, 'x': x, 'signal': value} for y, x, value in peaks])
            if len(peaks) >= 2:
                primary, secondary = peaks[:2]
                row['separation_px'] = float(np.hypot(primary[0]-secondary[0], primary[1]-secondary[1]))
                row['relative_peak'] = secondary[2] / primary[2]
            rows.append(row)
    return rows


def controls():
    def spot(x, y, radius):
        return np.exp(-((X - x)**2 + (Y - y)**2) / (2 * radius**2))

    pri = spot(116, 123, 3.2)
    secondary = spot(143, 129, 3.8)
    knot = spot(142, 136, 2.8)
    generator = np.random.default_rng(288)
    cases = {'smooth': pri, 'double': pri + .7 * secondary, 'clumpy': pri + .7 * knot}
    result = {}
    for name, model in cases.items():
        panels = np.stack([factor * model for factor in (.8, 1., 1.2)])
        panels += generator.normal(0, .005, panels.shape)
        rows = measure(panels)
        expected = 1 if name == 'smooth' else 2
        assert all(len(row['peaks']) == expected for row in rows), (name, rows)
        result[name] = rows
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cutouts', type=Path)
    parser.add_argument('output', type=Path)
    options = parser.parse_args()
    result = {'controls': controls(), 'observations': {}}
    if options.cutouts:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout='constrained')
        for index, identifier in enumerate(IDS):
            path = options.cutouts / f'{identifier}.npy'
            image = np.load(path, allow_pickle=False)
            measurements = measure(image)
            result['observations'][identifier] = dict(
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), measurements=measurements)
            for col, (band, plane) in enumerate(zip(BANDS, image)):
                ax = axes[index, col]
                data = plane - np.median(plane[ANNULUS])
                limit = np.percentile(data[SEARCH], 99.5)
                if limit <= 0:
                    raise ValueError('Central display percentile must be positive')
                ax.imshow(np.arcsinh(data / (limit / 12)), vmin=0, vmax=np.arcsinh(12),
                          cmap='gray', origin='lower')
                row = measurements[col * len(SIGMAS) + 1]
                for i, peak in enumerate(row['peaks'][:2]):
                    ax.plot(peak['x'], peak['y'], marker='x', color=('cyan', 'orange')[i])
                ax.set(xlim=(71, 184), ylim=(71, 184), title=f'{identifier.split("_")[-1]} {band}')
        fig.savefig(options.output.with_suffix('.png'), dpi=150)
    options.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
