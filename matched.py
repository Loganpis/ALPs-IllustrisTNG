from profiles import ROOT, SETTINGS
from fit import layout
import numpy as np, pandas as pd


def run():
    rows = []
    for i in range(100):
        d = np.load(ROOT / "data" / f"r{i}.npz")
        x, y = d["x"], d["y"]
        ring = layout(x, y)[1]["r5"]
        n = np.load(ROOT / "data" / f"n{i}.npy")
        A = d["P"]
        for m in (1, 2):
            cr = np.any(np.diff(n >= (m / 36.9) ** 2, axis=1), axis=1)
            for e in [2, 5, 10]:
                p = (abs(A[SETTINGS.index((m, e))]) ** 2).sum(1)
                high = p > 10 * p.mean()
                tag = np.bincount(ring[high], minlength=5)
                out = ~high
                q = np.bincount(ring[out & cr], minlength=5) / np.bincount(
                    ring[out], minlength=5
                )
                rows.append([i, m, e, high.sum(), (high & cr).sum(), tag @ q])
    df = pd.DataFrame(rows, columns="halo m e tail both matched".split())
    df.to_csv("matched.csv", index=False)
    W = np.random.default_rng(20261223).multinomial(100, np.full(100, 0.01), size=2000)
    for k, v in df.groupby(["m", "e"]):
        a, b, c = v[["tail", "both", "matched"]].values.T
        print(
            k,
            b.sum() / a.sum(),
            c.sum() / a.sum(),
            np.quantile(W @ (b - c) / (W @ a), [0.025, 0.975]),
        )


if __name__ == "__main__":
    run()
