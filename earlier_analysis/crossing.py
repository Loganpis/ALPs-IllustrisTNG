"""Crossings and connected sets of sightlines in projected position, per halo."""

from profiles import ROOT, SETTINGS
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components


def run():
    rows = []
    events = []
    for i in range(100):
        d = np.load(ROOT / "data" / f"r{i}.npz")
        xy = np.c_[d["x"], d["y"]]
        ne = np.load(ROOT / "data" / f"n{i}.npy")
        A = d["P"]
        for m in (1, 2):
            change = np.diff(ne >= (m / 36.9) ** 2, axis=1).sum(axis=1)
            iscross = change > 0
            for e in [2, 5, 10]:
                p = (abs(A[SETTINGS.index((m, e))]) ** 2).sum(1)
                x = p / p.mean()
                high = x > 10
                q = dict(
                    halo=i,
                    m=m,
                    e=e,
                    N=len(x),
                    cross=int(iscross.sum()),
                    tail=int(high.sum()),
                    both=int(np.count_nonzero(high & iscross)),
                    changes=int(change.sum()),
                    tail_changes=int(change[high].sum()),
                )
                if (m, e) == (1, 10):
                    labels = {}
                    for radius in (10, 20, 30):
                        count = 0
                        if high.any():
                            T = cKDTree(xy[high])
                            M = T.sparse_distance_matrix(
                                T, radius, output_type="coo_matrix"
                            )
                            count, labels[radius] = connected_components(
                                M, directed=False
                            )
                        q["patches" + str(radius)] = count
                    for a, j in enumerate(np.flatnonzero(high)):
                        events.append(
                            dict(
                                halo=i,
                                sightline=j,
                                u=xy[j, 0],
                                v=xy[j, 1],
                                x=x[j],
                                crossings=int(change[j]),
                                **{f"patch{k}": w[a] for k, w in labels.items()},
                            )
                        )
                rows.append(q)
    a = pd.DataFrame(rows)
    a.to_csv("crossing.csv", index=False)
    ev = pd.DataFrame(events)
    ev.to_csv("extreme_events.csv", index=False)
    assert len(ev) == 228
    print(a.groupby(["m", "e"]).sum().to_string())
    print(ev.groupby("halo").size().sort_values().tail())
    print("largest patch", ev.groupby(["halo", "patch20"]).size().max())
    W = np.random.default_rng(20261223).multinomial(100, np.full(100, 0.01), size=2000)
    out = []
    for k, v in a.groupby(["m", "e"]):
        M = v[["N", "cross", "tail", "both"]].values

        def fractions(m):
            n, h, t, b = m.T
            return np.array([b / t, (h - b) / (n - t), b / t - (h - b) / (n - t)]).T

        fr = fractions(M.sum(0))
        ci = np.quantile(fractions(W @ M)[:, 2], [0.025, 0.975])
        out.append([*k, *fr, *ci])
    r = pd.DataFrame(out, columns="m e in_tail outside delta low high".split())
    r.to_csv("crossing_summary.csv", index=False)
    print(r)


if __name__ == "__main__":
    run()
