"""One row per line of sight. Export only derived quantities."""

import numpy as np
from pathlib import Path
from profiles import ROOT, SETTINGS, G_CONST
from fit import layout

out = Path("sightlines")
out.mkdir(exist_ok=True)
total = 0
for i in range(100):
    d = np.load(ROOT / "data" / f"r{i}.npz")
    x, y = d["x"], d["y"]
    ne = np.load(ROOT / "data" / f"n{i}.npy")
    fold, grp = layout(x, y)
    a = np.stack(
        [np.diff(ne >= (m / 36.9) ** 2, axis=1).sum(axis=1) for m in (1, 2)], axis=1
    )
    p = (abs(d["P"]) ** 2).mean(-1).T * G_CONST
    g = np.load(f"geometry/{i}.npz")["prob"].T
    np.testing.assert_allclose(p[:, 5], g[:, 0], rtol=2.0e-6, atol=1.0e-14)
    assert np.isfinite(p).all() and np.isfinite(g).all() and len(x) == 10000
    total += np.count_nonzero(p[:, 5] > 10 * p[:, 5].mean())
    np.savez_compressed(
        out / f"halo_{i:02}.npz",
        u_kpc=x.astype("f"),
        v_kpc=y.astype("f"),
        fold=fold.astype("u1"),
        ring=grp["r5"].astype("u1"),
        crossings=a.astype("u1"),
        P=p,
        settings=np.array(SETTINGS),
        geometry_P=g,
    )
assert total == 228
print("exported", total)
