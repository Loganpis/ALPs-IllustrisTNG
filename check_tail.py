"""Numerical and sampling checks for the 10 keV point."""

from profiles import *
from summarize import *


def check():
    d = pd.read_csv("curves.csv", float_precision="round_trip")
    h = pd.read_csv("main.csv", float_precision="round_trip")
    f = h.query('tag=="plasma" and m==1 and e==10').sort_values("halo")
    v = (
        pd.read_csv("reference.csv", float_precision="round_trip")
        .query("mass_eV==1e-12 and energy_keV==10")
        .sort_values("cutout")
    )
    for t in (5, 10):
        for key, source, p, q in [
            ("P", f, "obs" + str(t), "r5" + str(t)),
            ("Y", v, "TNG_raw_P_gt_" + str(t), "GRF_radial_heldout_P_gt_" + str(t)),
        ]:
            s = d[(d.channel == key) & (d.x == t)].sort_values("halo")
            np.testing.assert_allclose(s.obs, source[p], atol=1.0e-14)
            np.testing.assert_allclose(s.fit, source[q], rtol=1.0e-6)
    results = []
    for i in range(100):
        ram = np.load(ROOT / "data" / f"r{i}.npz")
        u = np.mean(abs(ram["P"][:6]) ** 2, axis=2)
        u /= u.mean(axis=1, keepdims=True)
        c = u[5]
        j = c > 10
        results.append(
            dict(
                halo=i,
                ngt10=int(j.sum()),
                sump=c[j].sum(),
                sumsq=((c[j] - 1) ** 2).sum(),
                varsum=((c - 1) ** 2).sum(),
                twice2=((u > 2).sum(0) >= 2).mean(),
                twice10=((u > 10).sum(0) >= 2).mean(),
            )
        )
    out = pd.DataFrame(results)
    print(
        "share x",
        out.sump.sum() / 1.0e6,
        "variance",
        out.sumsq.sum() / out.varsum.sum(),
    )
    for key in ["twice2", "twice10"]:
        print(key, est(out[key].mean(), B @ out[key] / 100))
    out.to_csv("joint_recurrence.csv", index=False)
    print("checks passed")


if __name__ == "__main__":
    check()
