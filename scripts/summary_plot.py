"""Compare the two Figure 4 interventions and a prespecified random control."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.transforms import Bbox

from src.plots import heat, plt
from src.stats import MONTHS


def label_months(ax, xy, names):
    renderer = ax.figure.canvas.get_renderer()
    occupied = [
        Bbox.from_bounds(x - 3, y - 3, 6, 6) for x, y in ax.transData.transform(xy)
    ]
    offsets = [
        (4, 4),
        (4, -9),
        (-17, 4),
        (-17, -9),
        (4, 13),
        (-17, 13),
        (6, -17),
        (-17, -17),
        (8, 21),
        (-17, 21),
    ]
    for point, name in zip(xy, names):
        label = ax.annotate(
            name,
            point,
            fontsize=7,
            textcoords="offset points",
            xytext=offsets[0],
            arrowprops=dict(arrowstyle="-", lw=0.45, color=".5", shrinkA=1, shrinkB=3),
        )
        for offset in offsets:
            label.set_position(offset)
            # Use the text extent alone; the leader terminates at its own point.
            label.update_positions(renderer)
            box = plt.Text.get_window_extent(label, renderer).expanded(1.08, 1.12)
            if (
                not any(box.overlaps(b) for b in occupied)
                and ax.bbox.contains(*box.min)
                and ax.bbox.contains(*box.max)
            ):
                break
        occupied.append(box)


def main():
    out = Path("results")
    with (out / "metrics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    specs = [
        ("vocab", "fixed", 1000, "Full vocabulary"),
        ("seasonal", "fixed", 22, "10 seasonal words"),
        ("random-number", "42", 22, "10 number words (seed 42)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5), layout="constrained")
    short = [w[:3].title() for w in MONTHS]
    panels = []
    for i, (scope, seed, d, title) in enumerate(specs):
        row = next(
            r
            for r in rows
            if r["source"] == "wiki-full"
            and r["scope"] == scope
            and r["seed"] == seed
            and int(r["dim"]) == d
            and r["ablated"] == "1"
        )
        with np.load(out / f"wiki-full_{scope}_{seed}_ablated.npz") as data:
            xy, gram = data["xy"], data["gram"]
        ax = axes[0, i]
        ax.scatter(*xy.T, c=np.arange(12), cmap="twilight_shifted", s=22)
        panels.append((ax, xy))
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.22)
        ax.set(xlabel="PC1", ylabel="PC2", title=title + f"  /  d = {d}")
        ax.tick_params(labelsize=7)
        heat(
            axes[1, i],
            gram,
            short,
            f"{row['adjacent_edges']}/12 calendar edges,  ρ = {float(row['rho_nearness']):.2f}",
        )
    fig.suptitle(
        "English Wikipedia  /  month–month associations removed before factorization"
    )
    fig.canvas.draw()
    for ax, xy in panels:
        label_months(ax, xy, short)
    fig.savefig(out / "figures" / "figure4_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
