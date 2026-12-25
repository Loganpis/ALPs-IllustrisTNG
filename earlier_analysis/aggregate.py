"""Summarize paired experiments. A halo and all its rays and draws form one bootstrap unit."""

import numpy as np, pandas as pd
from pathlib import Path

C = range(100)


def weights(seed=20261223, n=2000):
    return np.random.default_rng(seed).multinomial(100, np.full(100, 0.01), size=n)


W = weights()


def ci(v):
    return list(
        np.quantile(
            v, [0.025, 0.975], method="inverted_cdf" if np.isinf(v).any() else "linear"
        )
    )


def get(folder, ext="csv"):
    archived = {"geometry":"length_per_halo.csv", "mock":"mock_spectra.csv"}
    if folder in archived and not any(Path(folder).glob("*.csv")):
        return pd.read_csv(archived[folder], float_precision="round_trip")

    a = pd.concat([pd.read_csv(f"{folder}/{k}.{ext}") for k in C], ignore_index=True)
    assert a.halo.nunique() == 100 and not a.isna().any().any()
    return a


def rates(d, t):
    v = d.groupby("halo")[[f"obs{t}", f"r5{t}"]].mean().to_numpy()
    assert v.shape == (100, 2)
    y = np.vstack((v.sum(0), W @ v))
    return y[:, 0] / y[:, 1]


def write(name, rows, keys, pr=True):
    v = pd.DataFrame(rows, columns=keys.split())
    v.to_csv(name + ".csv", index=False)
    if pr:
        print(name, v.to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    return v


def gridrun():
    a = get("grids")
    assert len(a) == 10200
    a.to_csv("extended.csv", index=False)
    prev = pd.concat([pd.read_csv(k + ".csv") for k in ["phase", "more"]])
    prev = prev[prev.channel == "P"][
        ["halo", "kind", "draw", "obs5", "obs10", "r55", "r510"]
    ].copy()
    prev.kind = prev.kind.map({"grid": -1, "phase": 0, "local": 20})
    assert len(prev) == 6500 and not prev.isna().any().any()
    chk = a[(a.m == 1) & (a.e == 10) & (a.kind.isin([-1, 0, 20]))]
    z = chk.merge(prev, on=["halo", "kind", "draw"], validate="one_to_one")
    assert len(z) == 900
    for k in ["obs5", "obs10", "r55", "r510"]:
        print("maximum change", k, abs(z[k + "_x"] - z[k + "_y"]).max())
        if k.startswith("obs"):
            np.testing.assert_allclose(z[k + "_x"], z[k + "_y"], atol=1.0e-12)
    rows = []
    for g, v in list(a.groupby(["m", "e"])) + [((1, 10), prev)]:
        for t in (5, 10):
            r0 = rates(v[v.kind == -1], t)
            for k, b in v[v.kind != -1].groupby("kind"):
                rs = rates(b, t)
                with np.errstate(divide="ignore"):
                    q = r0 / rs
                rows.append(
                    [
                        *g,
                        t,
                        k,
                        len(b) // 100,
                        int(round(b["obs" + str(t)].sum() * 1e4)),
                        r0[0],
                        rs[0],
                        q[0],
                        *ci(q[1:]),
                        np.sum(rs[1:] == 0),
                    ]
                )
    write(
        "calibration",
        rows,
        "m e t scale draws events R_grid R_control ratio low high zero_replicates",
    )
    d = get("grids", "rms")
    d.to_csv("rms_per_draw.csv", index=False)
    print(
        d.groupby(["halo", "scale"])
        .mean()
        .groupby("scale")[["before", "after"]]
        .median()
    )
    curves = []
    powers = []
    for i in C:
        f = np.load(f"grids/{i}.npz")
        b = f["bins"]
        x = f["levels"]
        for target, key in [(curves, "curves"), (powers, "sp")]:
            for k in [-1, 0, 20] if key == "curves" else [-1, 0, 10, 20, 40]:
                m = f[key]
                v = m[m[:, 0] == k, 2:]
                assert len(v) == (1 if k == -1 else 32 if key == "curves" else 4)
                if key == "sp" and k == 0:
                    powers_max.append(abs(v / m[0, 2:] - 1).max())
                if key == "curves":
                    pr = prev.loc[(prev.halo == i) & (prev.kind == k)].sort_values(
                        "draw"
                    )
                    for t in (5, 10):
                        np.testing.assert_allclose(
                            v[:, 10 * t], pr["obs" + str(t)], atol=1e-12
                        )
                target.append(v.mean(0))
    print("power error", max(powers_max))
    a = np.array(curves).reshape(100, 3, -1)
    data = {"x": x}
    for j, k in enumerate(["grid", "phase", "rescaled"]):
        data[k] = a[:, j].mean(0)
        data[k + "_lo"], data[k + "_hi"] = np.quantile(
            W @ a[:, j] / 100, [0.025, 0.975], axis=0
        )
    pd.DataFrame(data).to_csv("empirical_survival.csv", index=False)
    p = np.array(powers).reshape(100, 5, -1).mean(0)
    data = {"f_lo": b[:-1], "f_hi": b[1:]}
    for j, k in enumerate(["grid", "phase", "s10", "s20", "s40"]):
        data[k] = p[j]
        print(k, "mean power range", min(p[j] / p[0]), max(p[j] / p[0]))
    pd.DataFrame(data).to_csv("shells.csv", index=False)
    np.save("example_rms.npy", np.load("grids/0.npz")["maps"])


powers_max = []


def georun():
    a = get("geometry")
    assert len(a) == 600
    a.to_csv("length_per_halo.csv", index=False)
    rows = []
    for (l, k), v in a.groupby(["length", "field"]):
        row = [l, k, v.meanP.mean(), v.maxP.max(), v.max8.max()]
        for t in (5, 10):
            q = rates(v, t)
            row += [int(round(v["obs" + str(t)].sum() * 10000)), q[0], *ci(q[1:])]
        rows.append(row)
    write("lengths", rows, "L field meanP maxP max8 N5 R5 lo5 hi5 N10 R10 lo10 hi10")


def mockrun():
    a = get("mock")
    assert len(a) == 10000
    a.to_csv("mock_spectra.csv", index=False)
    rows = []
    for g, v in a.groupby("coupling"):
        h = v.groupby("halo")[["test", "held"]].sum()
        assert len(v) == 2500 and len(h) == 100
        diff = (h.test - h.held / 5.0) * 4
        rows.append(
            [
                g,
                v.test.sum(),
                v.held.sum(),
                100 * v.test.mean(),
                20 * v.held.mean(),
                diff.mean(),
                *ci(weights(91827, 5000) @ diff / 100),
                v.rms.median(),
                v.ref_rms.median(),
                v.maxP.max(),
            ]
        )
    write(
        "spectral_rates",
        rows,
        "g n_tng n_control tng_pct control_pct diff_pp low high med_rms med_ref maxP",
    )


if __name__ == "__main__":
    import sys

    for cmd in sys.argv[1:] or ["geo", "grid", "mock"]:
        globals()[cmd + "run"]()
