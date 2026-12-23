"""Common Fourier phases and three local RMS scales on the 3D grid."""

import os, sys, time
from pathlib import Path
from profiles import plasma, ROOT
from fit import clusters, fit, D0
import pandas as pd, numpy as np
from scipy import fft

root = Path(__file__).parent.resolve()
levels = np.round(np.arange(0.0, 12.001, 0.1), 2)
settings = [(1, 10), (1, 5), (1, 2), (2, 10), (2, 5), (2, 2)]


def setup(i):
    f = np.load(ROOT / "data" / f"r{i}.npz")
    x, y = f["x"], f["y"]
    B = np.load(ROOT / "data" / f"g{i}.npy").transpose(3, 0, 1, 2).copy()
    ne = np.load(ROOT / "data" / f"n{i}.npy")
    xx, yy = (x + 200) / 5, (y + 200) / 5
    a, b = np.floor(xx).astype(int), np.floor(yy).astype(int)
    u, v = (xx - a).astype("f")[:, None], (yy - b).astype("f")[:, None]

    def rays(bf, ids=slice(None)):
        l, r, w, t = a[ids], b[ids], u[ids], v[ids]
        return (bf[l, r] * (1 - w) + bf[l + 1, r] * w) * (1 - t) + (
            bf[l, r + 1] * (1 - w) + bf[l + 1, r + 1] * w
        ) * t

    return B, ne, x, y, rays


def noise(shape, i, seed):
    rng = np.random.default_rng([20261223, i, seed])
    Z = fft.rfftn(rng.standard_normal(shape, dtype=np.float32))
    Q = Z / np.abs(Z)
    Q[0, 0, 0] = 1
    return Q


def one(i):
    path = root / "grids" / f"{i}.npz"
    if path.exists():
        return
    start = time.monotonic()
    B, ne, x, y, rays = setup(i)
    G = clusters(x, y, ["r5"])
    W = np.array([plasma(ne[:, :, None], m, e) for m, e in settings])
    F = fft.rfftn(B, axes=(1, 2, 3))
    shape = B.shape[1:]
    h = fft.fftfreq(81, 5.0) ** 2
    k2 = (
        h[:, None, None] + h[None, :, None] + fft.rfftfreq(200, 2.0)[None, None, :] ** 2
    )
    bins = np.geomspace(0.0024, 0.100001, 17)
    kval = np.sqrt(k2)
    weights = np.ones(k2.shape[-1]) * 2
    weights[0] = weights[-1] = 1.0
    ind = np.searchsorted(bins, kval.ravel(), side="right")

    def spectrum(ff):
        return (
            np.bincount(
                ind,
                weights=((np.abs(ff) ** 2).sum(0) * weights).ravel(),
                minlength=len(bins) + 1,
            )[1:-1]
            / np.prod(shape) ** 2
        )

    def powfft(field):
        return fft.rfftn(np.einsum("ijkl,ijkl->jkl", field, field))

    def sm(P, s):
        return fft.irfftn(P * kernels[s], s=shape)

    scales = (10, 20, 40)
    kernels = {s: np.exp(-2 * np.pi**2 * s**2 * k2).astype("f") for s in scales}
    pp = powfft(B)
    env = {s: sm(pp, s) for s in scales}
    assert all(w.min() > 0 for w in env.values())
    spec0 = spectrum(F)
    out = []
    val = []
    sp = []
    curves = []
    maps = []

    def analyze(Z, s, seed):
        bx, by = rays(Z[0]), rays(Z[1])
        for j, (m, e) in enumerate(settings if seed < 4 else settings[:1]):
            a = np.stack(
                (np.einsum("ij,ij->i", W[j], bx), np.einsum("ij,ij->i", W[j], by)), 1
            )
            if seed < 4:
                out.append(dict(halo=i, draw=seed, kind=s, m=m, e=e, **fit(a, G, D0)))
            if not j and s in (-1, 0, 20):
                y0 = (abs(a) ** 2).sum(axis=1)
                y0 /= y0.mean()
                curves.append(
                    [
                        s,
                        seed,
                        *(
                            (
                                len(y0)
                                - np.searchsorted(np.sort(y0), levels, side="right")
                            )
                            / len(y0)
                        ),
                    ]
                )

    analyze(B, -1, -1)
    sp.append([-1, -1, *spec0])
    for seed in range(32):
        S = fft.irfftn(F * noise(shape, i, seed)[None], s=shape, axes=(1, 2, 3))
        analyze(S, 0, seed)
        ps = powfft(S)
        if seed < 4:
            fs = fft.rfftn(S, axes=(1, 2, 3))
            spec = spectrum(fs)
            sp.append([0, seed, *spec])
            assert np.max(abs(spec / spec0 - 1)) < 5.0e-5
            del fs
        for s in scales if seed < 4 else [20]:
            ss = sm(ps, s)
            if ss.min() <= 0:
                raise ValueError((s, ss.min()))
            Z = S * np.sqrt(env[s] / ss)[None]
            analyze(Z, s, seed)
            if seed < 4:
                a0 = np.sqrt(env[s])
                a1 = np.sqrt(ss)
                a2 = np.sqrt(sm(powfft(Z), s))
                assert np.isfinite(a2).all()

                def err(a):
                    return float(
                        np.sqrt(
                            np.mean((a - a0) ** 2, dtype=float)
                            / np.mean(a0 * a0, dtype=float)
                        )
                    )

                val.append(
                    dict(halo=i, draw=seed, scale=s, before=err(a1), after=err(a2))
                )
                sp.append([s, seed, *spectrum(fft.rfftn(Z, axes=(1, 2, 3)))])
                if i == 0 and s == 20 and seed == 0:
                    maps = np.stack([a0.mean(2), a1.mean(2), a2.mean(2)])
    pd.DataFrame(out).to_csv(path.with_suffix(".csv"), index=False)
    pd.DataFrame(val).to_csv(path.with_suffix(".rms"), index=False)
    np.savez(path, sp=sp, bins=bins, curves=curves, levels=levels, maps=maps)
    print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    for i in range(int(sys.argv[1]), 100, int(sys.argv[2])):
        one(i)
