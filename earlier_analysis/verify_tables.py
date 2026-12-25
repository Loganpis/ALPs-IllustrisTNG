"""Verify the public per-sightline tables without TNG credentials."""

from pathlib import Path
import numpy as np
import pandas as pd

paths = sorted(Path("sightlines").glob("halo_*.npz"))
assert len(paths) == 100
hits = []
geom = []
tail = []
controls = []
for i, p in enumerate(paths):
    with np.load(p, allow_pickle=False) as d:
        assert set(d.files) == set(
            "u_kpc v_kpc fold ring crossings P settings geometry_P".split()
        )
        a = d["P"]
        g = d["geometry_P"]
        assert a.shape == (10000, 12) and g.shape == (10000, 6)
        assert (
            np.isfinite(a).all()
            and np.isfinite(g).all()
            and a.min() >= 0
            and g.min() >= 0
        )
        assert np.array_equal(
            d["settings"], [(m, e) for m in (1, 2) for e in (1, 2, 3, 5, 7, 10)]
        )
        hits.append((a > 10 * a.mean(0)).sum(0))
        geom.append((g > 10 * g.mean(0)).sum(0))
        tail.append(
            ((a[:, 5] > 10 * a[:, 5].mean()) & (d["crossings"][:, 0] > 0)).sum()
        )
assert sum(tail) == 157
assert np.array_equal(np.sum(geom, 0), [228, 147, 126, 75, 81, 50])
h = np.sum(hits, 0)
a = pd.read_csv("summary.csv").query("tag=='plasma'").sort_values(["m", "e"])
np.testing.assert_equal(h, np.rint(a.TNG10.to_numpy() * 1e6))
assert h[5] == 228 and np.max(np.array(hits)[:, 5]) == 42
print(
    "100 halos, 1,000,000 sightlines. Verified event counts for 12 mass and energy pairs and six geometry tests."
)
