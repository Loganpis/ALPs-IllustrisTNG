"""Circular Gaussian examples with uniform marginal variance on actual ray positions."""

from profiles import *
from fit import *
from scipy import fft
import time


def runs(Neff, replicates=20):
    # 512 kpc periodic square, 2 kpc spacing. The minimum distance to a periodic image is 112 kpc.
    if Neff:
        h = 200 / np.sqrt(Neff)
        d = (np.minimum(np.arange(256), 256 - np.arange(256)) * 2) ** 2
        K = np.exp(-np.log(2) * (d[:, None] + d[None, :]) / h**2)
        spectrum = fft.fftn(K).real
        assert spectrum.min() > -1.0e-10
        power = np.sqrt(np.maximum(0, spectrum))
        c = K[0, 1]
    for i in range(100):
        x, y = draw_impact_positions(10000, cfg, np.random.default_rng([12345, i]))
        x, y = x.astype("f").astype(float), y.astype("f").astype(float)
        G = clusters(x, y, ["full", "r5", "r10", "sectors"])
        X, Y = x / 2 + 128, y / 2 + 128
        a, b = X.astype(int), Y.astype(int)
        u, v = X - a, Y - b
        if Neff:
            sd = np.sqrt(
                (1 - 2 * u * (1 - u) * (1 - c)) * (1 - 2 * v * (1 - v) * (1 - c))
            )
        for j in range(replicates):
            rng = np.random.default_rng([20261223, 528, i, j, Neff])
            if Neff:
                z = fft.ifftn(
                    fft.fftn(
                        rng.standard_normal(K.shape) + 1j * rng.standard_normal(K.shape)
                    )
                    * power
                )
                A = (
                    (z[a, b] * (1 - u) + z[a + 1, b] * u) * (1 - v)
                    + (z[a, b + 1] * (1 - u) + z[a + 1, b + 1] * u) * v
                ) / sd
            else:
                A = rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x))
            C = A - A.mean()
            yield dict(
                halo=i,
                draw=j,
                neff=Neff,
                rho=abs(np.mean(C**2)) / np.mean(abs(C) ** 2),
                **fit(A, G),
            )


if __name__ == "__main__":
    for n in [84, 174, 0]:
        s = pd.DataFrame(runs(n))
        s.to_csv(ROOT / f"toy{n}.csv", index=False)
        print(n, s.rho.median(), flush=True)
