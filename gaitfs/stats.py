"""Group-comparison statistics."""
import numpy as np
from scipy import stats


def bh_fdr(pvals):
    """Benjamini-Hochberg adjusted p values."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    adjusted = np.empty(n)
    running = 1.0
    for rank, idx in zip(range(n, 0, -1), order[::-1]):
        running = min(running, p[idx] * n / rank)
        adjusted[idx] = running
    return adjusted


def cliffs_delta(Y, g):
    """Cliff's delta of each column of Y, group 1 versus group 0."""
    Y = np.asarray(Y).reshape(len(g), -1)
    a, b = Y[g == 1], Y[g == 0]
    return np.array([np.sign(a[:, j][:, None] - b[:, j][None, :]).mean() for j in range(Y.shape[1])])


def rank_ancova(Y, g, Z):
    """Rank-based analysis of covariance (Conover and Iman 1982), one test per column of Y.

    Each column is replaced by its mid-ranks and regressed on [1, g, Z] by ordinary least squares
    with the classical standard error. 2*beta/n is the covariate-adjusted Cliff's delta (with g as
    the only predictor it equals Cliff's delta). Returns adjusted delta, its 95% CI and the p value.
    """
    Y = np.asarray(Y, dtype=float).reshape(len(g), -1)
    n = len(g)
    R = np.apply_along_axis(stats.rankdata, 0, Y)
    X = np.column_stack([np.ones(n), g, Z])
    XtXi = np.linalg.inv(X.T @ X)
    B = XtXi @ X.T @ R
    E = R - X @ B
    df = n - X.shape[1]
    se = np.sqrt((E ** 2).sum(axis=0) / df * XtXi[1, 1])
    tcrit = stats.t.ppf(0.975, df)
    p = 2 * stats.t.sf(np.abs(B[1] / se), df)
    k = 2 / n
    return k * B[1], k * (B[1] - tcrit * se), k * (B[1] + tcrit * se), p
