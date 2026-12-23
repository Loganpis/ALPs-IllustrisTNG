"""Cross-fitted finite-amplitude Gaussian predictions for normalized conversion."""

from model import *
from scipy.stats import qmc
import pandas as pd


def directions(seed, k):
    u, v, w = qmc.Sobol(3, scramble=True, seed=seed).random_base2(k).T
    return np.array(
        [
            np.sqrt(u) * np.cos(2 * np.pi * v),
            np.sqrt(u) * np.sin(2 * np.pi * v),
            np.sqrt(1 - u) * np.cos(2 * np.pi * w),
            np.sqrt(1 - u) * np.sin(2 * np.pi * w),
        ]
    )


D0 = directions(539, 14)
D1 = directions(42, 13)


def g4(vals, D=D0, levels=(5, 10)):
    """Gaussian survival for four correlated quadratures.

    Conditional on direction, solve the two boundary radii. The squared
    standard radius has a chi-square distribution with four degrees of freedom.
    """
    mu = vals.mean(axis=0)
    s, V = np.linalg.eigh((vals - mu).T @ (vals - mu) / len(vals))
    assert s.min() > 0
    U = (V * np.sqrt(s)) @ D
    b = (mu @ U)[:, None]
    a = (U**2).sum(0)[:, None]
    disc = b * b + a * (np.asarray(levels)[None, :] - mu @ mu)
    root = np.sqrt(np.maximum(disc, 0.0))
    lo = 0.5 * (np.maximum(0, -b - root) / a) ** 2
    hi = 0.5 * (np.maximum(0, -b + root) / a) ** 2
    return np.mean(
        np.where(
            disc <= 0, 1.0, 1.0 - (1.0 + lo) * np.exp(-lo) + (1.0 + hi) * np.exp(-hi)
        ),
        axis=0,
    )


def layout(x, y):
    """Use projected coordinates in physical kpc. All folds share the same cutout normalization."""
    t = (x * x + y * y) / 40000
    ring = np.minimum((5 * t).astype(int), 4)
    quadrant = 2 * (x >= 0).astype(int) + (y >= 0)
    fold = (np.floor(x / 50).astype(int) + 2 * np.floor(y / 50).astype(int)) % 4
    return fold, dict(
        full=ring * 0,
        r5=ring,
        r10=np.minimum((10 * t).astype(int), 9),
        sectors=ring * 4 + quadrant,
    )


def clusters(x, y, keys):
    fold, groups = layout(x, y)
    return {
        k: [
            (
                np.flatnonzero((groups[k] == r) & (fold != j)),
                np.mean((groups[k] == r) & (fold == j)),
            )
            for r in np.unique(groups[k])
            for j in range(4)
            if ((groups[k] == r) & (fold == j)).any()
        ]
        for k in keys
    }


def fit(A, groups, D=D0, levels=(5, 10)):
    b = np.column_stack([A.real, A.imag])
    b /= np.sqrt(np.mean(np.sum(b * b, axis=1)))
    u = (b * b).sum(axis=1)
    ans = dict(zip(["obs" + str(j) for j in levels], (u[:, None] > levels).mean(0)))
    for key, pairs in groups.items():
        expected = np.zeros(len(levels))
        for sel, w in pairs:
            assert len(sel) >= 20
            if b.shape[1] == 2:
                expected += w * gaussian_survival(
                    *gaussian_amplitude_fit(b[sel, 0] + 1j * b[sel, 1]), levels
                )
            else:
                expected += w * g4(b[sel], D, levels)
        ans.update({key + str(j): v for j, v in zip(levels, expected)})
    return ans
