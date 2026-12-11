"""Render a derived geometry map from published coordinates and catalogue borders."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
from astropy import units as u
import numpy as np

from positions import parse_positions, project


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("exp0311", type=Path)
    args = cli.parse_args()
    here = Path(__file__).resolve().parent
    prior = json.loads((args.exp0311 / "preflight.json").read_text())
    record = json.loads((args.evidence / "coverage.json").read_text())
    row = next(c for c in prior["checked_caps"] if c["label"] == "AM 0644-741 ring")
    old = SkyCoord(row["ra_deg"], row["dec_deg"], unit=u.deg)
    coords = csv_rows(args.evidence / "coordinates.local.csv")
    sky = parse_positions(coords)
    xy = project(sky, old)
    outside = sky.separation(old).arcsec > 70
    sest = csv_rows(here / "sest-ring-pointings.csv")
    sest_xy = project(parse_positions(sest), old)
    nucleus = SkyCoord(["06:43:06.18"], ["-74:14:10.7"], unit=(u.hourangle,u.deg))
    nucleus_xy = project(nucleus, old)
    numbers = list(map(float, record["polygon"].split()[2:]))
    corners = SkyCoord(*np.reshape(numbers, (4, 2)).T, unit=u.deg)
    polygon = project(corners[[0,1,2,3,0]], old)
    cap = project(old.directional_offset_by(np.linspace(0, 360, 361)*u.deg, 70*u.arcsec), old)
    style = {"figure.dpi": 140, "font.size": 10, "svg.hashsalt": "EXP-0313"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 1, figsize=(8, 6.4), constrained_layout=True)
        axes.plot(*polygon.T, lw=1.6, c="#16365a", label="ESO catalogue polygon")
        axes.plot(*cap.T, lw=1.15, ls="--", c="#5a6170", label="EXP-0311 object circle")
        for use, label, color in [(~outside,"Published H II positions inside circle", "#156a6b"),
                                  (outside,"Published H II positions outside circle", "#bf4525")]:
            axes.scatter(*xy[use].T, s=17, linewidths=0, c=color, alpha=.78, label=label, zorder=3)
        axes.scatter(*sest_xy.T, s=37, marker="s", facecolors="none", edgecolors="#222222", linewidths=.7,
                     label="Independent SEST ring pointing centres", zorder=4)
        axes.scatter([0], [0], marker="+", s=75, c="#162031", label="EXP-0311 circle centre", zorder=5)
        axes.scatter(*nucleus_xy.T, marker="x", s=54, c="#222222", label="Higdon et al. nucleus", zorder=5)
        wr = next(i for i,c in enumerate(coords) if c["id"] == "39")
        axes.scatter(*xy[wr], s=83, facecolors="none", edgecolors="#bf4525", linewidths=1.4, zorder=6)
        axes.annotate("WR region 39", xy=xy[wr], xytext=(xy[wr,0]-15,xy[wr,1]-16), fontsize=8.5,
                      arrowprops=dict(arrowstyle="-", color="#914427"))
        axes.set_aspect("equal")
        axes.set_xlim(80,-80)
        axes.set_ylim(-122,73)
        axes.grid(alpha=.14)
        axes.set_xlabel("Tangent-plane east offset (arcsec)")
        axes.set_ylabel("Tangent-plane north offset (arcsec)")
        axes.set_title("AM 0644-741 published positions and nominal archive coverage")
        axes.legend(loc="upper left", frameon=True, fontsize=8, framealpha=.95)
        output = args.evidence / "published-ring-positions.svg"
        fig.savefig(output, metadata={"Date": None})
        output.write_text("".join(line.rstrip() + "\n" for line in output.read_text().splitlines()))


if __name__ == "__main__":
    main()
