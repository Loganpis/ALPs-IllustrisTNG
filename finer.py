"""Refit the unpolarized plasma case at 1 kpc for every energy and mass."""

from profiles import *
from fit import *


def finer(i):
    file = ROOT / "finer" / f"{i}.csv"
    if file.exists():
        return
    f = np.load(ROOT / "data" / f"r{i}.npz")
    _, pos, B, nh, ne, V = cells(i)
    T, vals, _ = fields(pos, B, nh, ne, V, False)
    x, y = draw_impact_positions(10000, cfg, np.random.default_rng([12345, i]))
    v = sample(T, vals, x, y, np.arange(-199.5, 200.0, 1.0))
    out = []
    G = clusters(f["x"], f["y"], ["r5"])
    for j, (m, e) in enumerate(SETTINGS):
        a = project(v, m, e)
        if (m, e) == (1, 10):
            np.testing.assert_allclose(a, f["Pf"], rtol=1.0e-6, atol=1.0e-13)
        prob = np.mean(abs(a) ** 2, axis=1) * G_CONST
        out.append(
            dict(halo=i, m=m, e=e, maxp=prob.max(), meanp=prob.mean(), **fit(a, G))
        )
    pd.DataFrame(out).to_csv(file, index=False)
    print(i, flush=True)


if __name__ == "__main__":
    (ROOT / "finer").mkdir(exist_ok=True)
    for i in range(int(sys.argv[1]), 100, int(sys.argv[2])):
        finer(i)
