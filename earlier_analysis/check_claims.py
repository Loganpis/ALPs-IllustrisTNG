"""Audit the unbiased spectral subsample and enumerate extreme original-field rays."""

import pandas as pd, numpy as np
from pathlib import Path

src = Path("sightlines")
v = pd.read_csv("mock_spectra.csv", float_precision="round_trip")
m = v.query("coupling==1e-14").copy()
assert len(m) == len(m.drop_duplicates(["halo", "sightline"])) == 2500
allids = []
for i in range(100):
    with np.load(src / f"halo_{i:02}.npz") as f:
        g = f["geometry_P"]
        r = g / g.mean(0)
        for j in np.flatnonzero(r[:, 1] > 10):
            allids.append([i, j, f["ring"][j], r[j, 1], r[j, 0]])
        ids = m.loc[m.halo == i, "sightline"].values
        assert len(ids) == 25
        m.loc[m.halo == i, "x"] = r[ids, 1]
        m.loc[m.halo == i, "flat"] = r[ids, 0]
print(
    "Original and flattened x>10 in mock sample", (m.x > 10).sum(), (m.flat > 10).sum()
)
assert max(m.x) < 10 and max(m.flat) < 10
a = pd.DataFrame(allids, columns="halo sightline ring x flat".split())
assert len(a) == 147 and a.halo.nunique() == 16
print("Full sample", len(a), a.halo.nunique(), (a.flat > 10).sum())
a.to_csv("tail_ids.csv", index=False)
for k in ("test", "held", "p"):
    w = v.pivot(index=["halo", "sightline"], columns="coupling", values=k)
    print(
        k,
        "number differing from smallest coupling",
        (w.iloc[:, 1:].values != w.iloc[:, :1].values).sum(0),
    )
