"""Cross-check physical profiles, projection and data integrity."""

from profiles import *
from fit import *
from summarize import collect
from scipy.stats import chi2


def validate():
    threshold = (1.0e-12 / 3.69e-11) ** 2
    dirs = directions(539, 14)
    # Isotropic four-vector covariance with unit total mean power.
    q = np.r_[np.eye(4), -np.eye(4)]
    np.testing.assert_allclose(
        g4(q, dirs), chi2.sf(np.array([5, 10]) * 4, 4), rtol=1.0e-9
    )
    M = collect("main")
    V = collect("finer")
    F = collect("sf")
    tar = []
    for i in range(100):
        d = np.load(ROOT / "data" / f"r{i}.npz")
        n = np.load(ROOT / "data" / f"n{i}.npy", mmap_mode="r")
        assert n.shape == (10000, 200) and np.isfinite(n).all() and (n >= 0).all()
        G = np.load(ROOT / "data" / f"g{i}.npy", mmap_mode="r")
        assert G.shape == (81, 81, 200, 3) and np.isfinite(G).all()
        x, y = draw_impact_positions(10000, cfg, np.random.default_rng([12345, i]))
        for xx, xx0 in [(x, d["x"]), (y, d["y"])]:
            assert np.array_equal(xx.astype("f").astype(float), xx0)
        a = M[M.halo == i].query('tag=="fine"').iloc[0]
        b = V[V.halo == i].query("m==1 and e==10").iloc[0]
        keys = ["obs10", "obs5", "r55", "r510"]
        np.testing.assert_allclose(
            np.array(a[keys], float), np.array(b[keys], float), rtol=1.0e-10
        )
        tar.append([i, (n >= threshold).mean(), d["P"].shape[0]])
        if F is not None and F[F.halo == i].removed.iloc[0] == 0:
            a = M[M.halo == i].query('tag=="plasma" and m==1 and e==10').iloc[0]
            b = F[F.halo == i].iloc[0]
            np.testing.assert_allclose(
                np.array(a[keys], float), np.array(b[keys], float), rtol=1.0e-8
            )
    t = pd.DataFrame(tar, columns=["halo", "plasma_ge_mass", "settings"])
    print(t.mean())
    print("All checks passed, mask included:", F is not None)


if __name__ == "__main__":
    validate()
