import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.stats import MONTHS


def heat(ax, matrix, labels, title, limit=None):
    limit = np.max(np.abs(matrix)) if limit is None else limit
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6)
    ax.set_yticks(range(len(labels)), labels, fontsize=6)
    ax.set_title(title)
    ax.figure.colorbar(im, ax=ax, shrink=0.7)


def panel(path, title, matrix, labels, xy, gram, values):
    short = [w[:3].title() for w in MONTHS]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    heat(axes[0], matrix, labels, "Input M* (displayed block)", 2)
    ax = axes[1]
    ax.scatter(*xy.T, c=range(12), cmap="twilight", s=20)
    for (x, y), month in zip(xy, short):
        ax.annotate(
            month, (x, y), xytext=(2, 3), textcoords="offset points", fontsize=7
        )
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.2)
    ax.set(xlabel="PC1", ylabel="PC2", title="Month projections")
    heat(axes[2], gram, short, "Centered Gram")
    axes[3].scatter(np.arange(1, len(values) + 1), values, s=5)
    axes[3].axhline(0, color="gray", lw=0.7)
    axes[3].set(
        xlabel="Rank by magnitude",
        ylabel="Signed eigenvalue",
        title="Retained spectrum",
    )
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)
