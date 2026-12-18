import numpy as np
from scipy.stats import spearmanr

UPPER = np.triu_indices(12, 1)
gap = UPPER[1] - UPPER[0]
DISTANCE = np.minimum(gap, 12 - gap)


def factor(matrix, max_dim):
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(abs(values))[::-1][:max_dim]
    return vectors[:, order] * np.sqrt(abs(values[order])), values[order]


def project(rows, exclude_may=False):
    fit = np.delete(rows, 4, axis=0) if exclude_may else rows
    mean = fit.mean(axis=0)
    _, _, basis = np.linalg.svd(fit - mean, full_matrices=False)
    coords = (rows - mean) @ basis.T
    return coords[:, :2], coords @ coords.T


def gram_corr(a, b):
    return float(np.corrcoef(a[UPPER], b[UPPER])[0, 1])


def measure(xy, gram):
    angle_order = np.argsort(np.arctan2(xy[:, 1], xy[:, 0]))
    jumps = np.abs(angle_order - np.roll(angle_order, 1))
    return dict(
        adjacent_edges=int(np.isin(jumps, [1, 11]).sum()),
        rho_nearness=float(spearmanr(gram[UPPER], -DISTANCE).statistic),
    )
