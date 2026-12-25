"""Unpolarized plasma case only. Extend the first four phase draws to 32."""

from fit import *
from profiles import plasma, eta, z, dz
from scipy import fft
import time, sys

ROOT = Path(__file__).parent


def smooth_power(B, F):
    v = np.einsum("ijkl,ijkl->jkl", B, B)
    return fft.irfftn(fft.rfftn(v) * F, s=v.shape)


def getone(i, n):
    path = ROOT / "more" / f"{i}.csv"
    if path.exists():
        return
    start = time.monotonic()
    f = np.load(ROOT / "data" / f"r{i}.npz")
    x, y = f["x"], f["y"]
    B = np.load(ROOT / "data" / f"g{i}.npy").transpose(3, 0, 1, 2).copy()
    ne = np.load(ROOT / "data" / f"n{i}.npy")
    G = clusters(x, y, ["r5"])
    F = fft.rfftn(B, axes=(1, 2, 3))
    shape = B.shape[1:]
    h = fft.fftfreq(81, 5.0) ** 2
    smooth = np.exp(
        -2
        * np.pi**2
        * 20**2
        * (
            h[:, None, None]
            + h[None, :, None]
            + fft.rfftfreq(200, 2.0)[None, None, :] ** 2
        )
    ).astype("f")
    env = smooth_power(B, smooth)
    assert env.min() > 0
    w = plasma(ne[:, :, None], 1, 10)
    vac = dz * np.exp(-1j * eta * z)
    xx, yy = (x + 200) / 5, (y + 200) / 5
    a, b = np.floor(xx).astype(int), np.floor(yy).astype(int)
    u, v = (xx - a).astype("f")[:, None], (yy - b).astype("f")[:, None]

    def rays(bf):
        return (bf[a, b] * (1 - u) + bf[a + 1, b] * u) * (1 - v) + (
            bf[a, b + 1] * (1 - u) + bf[a + 1, b + 1] * u
        ) * v

    out = []

    def analyze(Z, kind, seed):
        bx, by = rays(Z[0]), rays(Z[1])
        P = np.stack((np.einsum("ij,ij->i", w, bx), np.einsum("ij,ij->i", w, by)), 1)
        out.append(dict(halo=i, draw=seed, kind=kind, channel="P", **fit(P, G, D0)))

    for seed in range(4, n):
        rng = np.random.default_rng([20261223, i, seed])
        Z = fft.rfftn(rng.standard_normal(shape, dtype=np.float32))
        Q = Z / np.abs(Z)
        Q[0, 0, 0] = 1
        S = fft.irfftn(F * Q[None], s=shape, axes=(1, 2, 3))
        analyze(S, "phase", seed)
        Ss = smooth_power(S, smooth)
        assert Ss.min() > 0
        S *= np.sqrt(env / Ss)[None]
        analyze(S, "local", seed)
    pd.DataFrame(out).to_csv(path, index=False)
    print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    (ROOT / "more").mkdir(exist_ok=True)
    for i in [*range(31, -1, -1), *range(32, 100)]:
        if i % int(sys.argv[2]) != int(sys.argv[1]):
            continue
        for _ in range(600):
            if all(
                p.is_file() and p.stat().st_size > 10000
                for p in (
                    ROOT / "data" / f"{k}{i}.{s}"
                    for k, s in [("r", "npz"), ("n", "npy"), ("g", "npy")]
                )
            ):
                break
            time.sleep(1)
        getone(i, 32)
