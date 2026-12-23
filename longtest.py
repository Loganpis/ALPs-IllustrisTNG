"""Reproject the same 10,000 rays through 800 kpc, and retain matched 400 kpc spectral pairs privately."""

import numpy as np, pandas as pd, sys, time
from pathlib import Path
from scipy import fft
from scipy.spatial import cKDTree
from profiles import ROOT, eta, G_CONST, draw_impact_positions, cfg
from larger import cells
from grids import setup, noise
from fit import clusters, fit, D0


def sample(tree, values, x, y, z):
    v = np.empty((len(x), len(z), values.shape[1]), np.float32)
    for j in range(0, len(x), 250):
        s = slice(j, j + 250)
        q = np.empty((len(x[s]), len(z), 3))
        q[:, :, 0] = x[s, None]
        q[:, :, 1] = y[s, None]
        q[:, :, 2] = z
        d, ind = tree.query(q.reshape(-1, 3), k=8, workers=2)
        w = 1.0 / np.maximum(d, 1.0e-12) ** 2
        w /= w.sum(1, keepdims=True)
        for k in range(values.shape[1]):
            v[s, :, k] = np.sum(w * values[:, k][ind], axis=1).reshape(-1, len(z))
    return v


def weights(ne):
    step = eta * 2 * (1.0 - 36.9**2 * ne.astype(float))
    phase = np.cumsum(step, axis=1) - 0.5 * step
    return 2 * np.exp(-1j * phase) * np.sinc(0.5 * step / np.pi)


def build(i):
    _, pos, B, nh, ne, V = cells(i)
    radius = np.linalg.norm(pos, axis=1)
    edges = np.logspace(0.0, np.log10(400.0), 41)
    edges = np.r_[edges, 400.0 * 10.0 ** (np.arange(1, 4) * np.log10(400.0) / 40)]
    cent = (edges[:-1] + edges[1:]) * 0.5
    bins = np.digitize(radius, edges) - 1
    sel = (
        (bins >= 0)
        & (bins < len(cent))
        & (V > 0)
        & np.isfinite(B).all(1)
        & np.isfinite(ne)
    )
    ws = np.bincount(bins[sel], V[sel], minlength=len(cent))
    bv = np.bincount(bins[sel], (V * B[:, 1] ** 2)[sel], minlength=len(cent))
    env = np.sqrt(np.divide(bv, ws, out=np.full_like(ws, np.nan), where=ws > 0))
    valid = (env > 0) & np.isfinite(env)
    scale = np.interp(radius, cent[valid], env[valid], left=np.nan, right=np.nan)
    ref = np.interp(24.0, cent[valid], env[valid])
    ok = sel & np.isfinite(scale)
    vals = np.c_[B[ok] * ref / scale[ok, None], ne[ok], B[ok, :2]]
    tree = cKDTree(pos[ok])
    del pos, B, nh, ne, V, radius, scale
    x, y = draw_impact_positions(10000, cfg, np.random.default_rng([12345, i]))
    with np.load(f"sightlines/halo_{i:02}.npz") as f:
        p = f["geometry_P"][:, 1]
        ring = f["ring"]
        np.testing.assert_array_equal(x.astype("f"), f["u_kpc"])
        np.testing.assert_array_equal(y.astype("f"), f["v_kpc"])
    ids = np.flatnonzero(p > 10 * p.mean())
    if len(ids):
        rng = np.random.default_rng([731355, i])
        match = np.zeros_like(ids)
        for a in np.unique(ring[ids]):
            take = ring[ids] == a
            match[take] = rng.choice(
                np.flatnonzero((ring == a) & (p <= 10 * p.mean())),
                take.sum(),
                replace=False,
            )
        idx = np.r_[ids, match]
        v = sample(
            tree, vals[:, [4, 5, 3]], x[idx], y[idx], np.arange(-199.0, 200.0, 2.0)
        )
        A = np.einsum("ijk,ij->ik", v[:, :, :2], weights(v[:, :, 2]))
        np.testing.assert_allclose(
            (abs(A) ** 2).mean(1) * G_CONST, p[idx], rtol=1.0e-7, atol=1.0e-15
        )
        np.savez(
            f"long_profiles/tail{i}.npz",
            idx=idx,
            v=v,
            mean=p.mean(),
            ratio=p[idx] / p.mean(),
            ring=ring[idx],
        )
    z = np.r_[np.arange(-399.0, -200.0, 2.0), np.arange(201.0, 400.0, 2.0)]
    n = sample(tree, vals[:, 3:4], x, y, z)[:, :, 0]
    u = np.arange(-200.0, 201.0, 5.0)
    a, b = np.meshgrid(u, u, indexing="ij")
    g = sample(tree, vals[:, :3], a.ravel(), b.ravel(), z).reshape(81, 81, 200, 3)
    np.savez(f"long_profiles/ext{i}.npz", g=g, n=n)


def calc(i):
    start = time.monotonic()
    dst = Path(f"long_results/{i}.csv")
    if dst.exists():
        return
    ext = Path(f"long_profiles/ext{i}.npz")
    if not ext.exists():
        build(i)
    q = np.load(ext)
    g = q["g"].transpose(3, 0, 1, 2)
    n = q["n"]
    B, ne, x, y, rays = setup(i)
    B = np.ascontiguousarray(
        np.concatenate([g[:, :, :, :100], B, g[:, :, :, 100:]], axis=3)
    )
    ne = np.hstack([n[:, :100], ne, n[:, 100:]])
    W = weights(ne)
    G = clusters(x, y, ["r5"])
    out = []

    def analyze(Z, kind, seed):
        a = np.stack([np.einsum("ij,ij->i", W, rays(comp)) for comp in Z[:2]], 1)
        out.append(
            dict(halo=i, length=800, draw=seed, kind=kind, m=1, e=10, **fit(a, G, D0))
        )

    analyze(B, -1, -1)
    F = fft.rfftn(B, axes=(1, 2, 3))
    shape = B.shape[1:]
    h = fft.fftfreq(81, 5.0) ** 2
    k2 = (
        h[:, None, None] + h[None, :, None] + fft.rfftfreq(400, 2.0)[None, None, :] ** 2
    )

    def powfft(field):
        return fft.rfftn(np.einsum("ijkl,ijkl->jkl", field, field))

    def sm(P, s):
        return fft.irfftn(P * kernels[s], s=shape)

    scales = [10, 20]
    kernels = {s: np.exp(-2 * np.pi**2 * s**2 * k2).astype("f") for s in scales}
    pp = powfft(B)
    env = {s: sm(pp, s) for s in scales}
    assert all(w.min() > 0 for w in env.values())
    for seed in range(4):
        S = fft.irfftn(F * noise(shape, i, seed)[None], s=shape, axes=(1, 2, 3))
        analyze(S, 0, seed)
        ps = powfft(S)
        for s in scales:
            ss = sm(ps, s)
            assert ss.min() > 0
            Z = S * np.sqrt(env[s] / ss)[None]
            analyze(Z, s, seed)
    pd.DataFrame(out).to_csv(dst, index=False)
    print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    Path("long_profiles").mkdir(exist_ok=True)
    Path("long_results").mkdir(exist_ok=True)
    ids = pd.read_csv("tail_ids.csv").halo.unique().tolist()
    ordered = ids + [i for i in range(100) if i not in ids]
    for i in ordered[int(sys.argv[1]) :: int(sys.argv[2])]:
        calc(i)
