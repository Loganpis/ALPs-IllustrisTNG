"""Reproject full gas cutouts with a larger sphere. Keep the 400 kpc radial bins unchanged."""

from profiles import *
from fit import *
from scipy.spatial import cKDTree
from pathlib import Path
import time, os

root = Path(__file__).parent.resolve()
from larger import cells


def one(i):
    path = root / "geometry" / f"{i}.npz"
    if path.exists():
        return
    start = time.monotonic()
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
    vals = np.c_[B[ok, :2] * ref / scale[ok, None], B[ok, :2], ne[ok]]
    T = cKDTree(pos[ok])
    nout = np.count_nonzero((radius > 400) & ok)
    del pos, B, nh, ne, V, radius, scale
    f = np.load(ROOT / "data" / f"r{i}.npz")
    x, y = draw_impact_positions(10000, cfg, np.random.default_rng([12345, i]))
    gg = clusters(f["x"], f["y"], ["r5"])
    zz = np.arange(-399.0, 400.0, 2.0)
    v = np.empty((len(x), 400, 5), np.float32)
    maxd = 0.0
    for j in range(0, len(x), 250):
        s = slice(j, j + 250)
        q = np.empty((len(x[s]), 400, 3))
        q[:, :, 0] = x[s, None]
        q[:, :, 1] = y[s, None]
        q[:, :, 2] = zz
        d, ind = T.query(q.reshape(-1, 3), k=8, workers=2)
        maxd = max(maxd, d[:, -1].max())
        w = 1.0 / np.maximum(d, 1.0e-12) ** 2
        w /= w.sum(1, keepdims=True)
        for k in range(5):
            v[s, :, k] = np.sum(w * vals[:, k][ind], axis=1).reshape(-1, 400)
    out = []
    P = []
    for L in (400, 600, 800):
        vv = v[:, 200 - L // 4 : 200 + L // 4]
        step = eta * 2 * (1.0 - (3.69e-11 / 1e-12) ** 2 * vv[:, :, 4].astype(float))
        phase = np.cumsum(step, axis=1) - 0.5 * step
        W = 2 * np.exp(-1j * phase) * np.sinc(0.5 * step / np.pi)
        A = np.einsum("ijk,ij->ik", vv[:, :, :4], W)
        for k, label in [(0, "flat"), (2, "original")]:
            a = A[:, k : k + 2]
            p = np.mean(abs(a) ** 2, axis=1) * G_CONST
            if L == 400 and k == 0:
                np.testing.assert_allclose(a, f["P"][5], atol=2.0e-13, rtol=2.0e-6)
            P.append(p)
            out.append(
                dict(
                    halo=i,
                    length=L,
                    field=label,
                    meanP=p.mean(),
                    maxP=p.max(),
                    max8=maxd,
                    outer_cells=nout,
                    **fit(a, gg),
                )
            )
    ids = np.random.default_rng([731942, i]).permutation(len(x))[:25]
    pd.DataFrame(out).to_csv(path.with_suffix(".csv"), index=False)
    np.savez(path, raw=v[ids, 100:300], ids=ids, prob=np.stack(P))
    print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    for i in range(int(sys.argv[1]), 100, int(sys.argv[2])):
        one(i)
