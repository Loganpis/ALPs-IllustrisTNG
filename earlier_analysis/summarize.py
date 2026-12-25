"""Reproduce the tables using equal cutout weights, paired across controls."""

from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent
B = np.random.default_rng(20261223).multinomial(100, np.full(100, 0.01), size=2000)


def collect(k):
    target = ROOT / f"{k}.csv"
    if (ROOT / k).is_dir():
        if len(list((ROOT / k).glob("*.csv"))) != 100:
            return
        df = pd.concat(
            [
                pd.read_csv(ROOT / k / f"{i}.csv", float_precision="round_trip")
                for i in range(100)
            ],
            ignore_index=True,
        )
        df.to_csv(target, index=False)
    else:
        if not target.is_file():
            return
        df = pd.read_csv(target, float_precision="round_trip")
    assert set(df.halo.unique()) == set(range(100))
    return df


def rate(df, t, g):
    v = df.groupby("halo")[[f"obs{t}", g + str(t)]].mean().to_numpy()
    assert v.shape == (100, 2) and (v[:, 1] > 0).all() and (v >= 0).all()
    p, q = v.mean(0)
    a, b = (B @ v).T
    return (p, q, p / q, a / b)


def est(a, boot):
    return [a, *np.quantile(boot, [0.025, 0.975])]


def tab(df, g="r5"):
    return [
        a
        for t in (5, 10)
        for v, w, r, z in [rate(df, t, g)]
        for a in (v, w, *est(r, z))
    ]


cols = [k + str(j) for j in (5, 10) for k in ("TNG", "fit", "R", "lo", "hi")]


def report():
    m = collect("main")
    s = collect("sf")
    p = collect("phase")
    more = collect("more")
    fine = collect("finer")
    if m is not None:
        assert len(m) == 1400
        tables = [
            [
                *k,
                *tab(v),
                v.maxp.max(),
                v.meanp.mean(),
                v.legacy10.mean(),
                v.fine10.mean(),
            ]
            for k, v in m.groupby(["tag", "m", "e"])
        ]
        z = pd.DataFrame(
            tables,
            columns=["tag", "m", "e"] + cols + ["maxp", "meanp", "legacy10", "fine10"],
        )
        z.to_csv("summary.csv", index=False)
        print(z.round(7).to_string(index=False))
        j = m.query('tag=="plasma" and m==1 and e==10')
        print(
            "nonzero", sum(j.obs10 > 0), "max halo share", j.obs10.max() / j.obs10.sum()
        )
        for alt in [m[m.tag == "fine"], s]:
            if alt is None:
                continue
            for t in [5, 10]:
                _, _, r, boot = rate(j, t, "r5")
                _, _, r2, b2 = rate(alt, t, "r5")
                print(alt.tag.iloc[0], t, "delta R", est(r2 - r, b2 - boot))
    if s is not None:
        print(
            "SFR excluded",
            s.removed.sum(),
            "of",
            s.ncells.sum(),
            "in",
            (s.removed > 0).sum(),
            "halos",
        )
        t = pd.DataFrame([tab(s)], columns=cols)
        t.to_csv("mask_summary.csv", index=False)
        print(t.to_string(index=False))
    if m is not None and fine is not None:
        assert len(fine) == 1200
        tables = [[*k, *tab(v)] for k, v in fine.groupby(["m", "e"])]
        z1 = pd.DataFrame(tables, columns=["m", "e"] + cols)
        z2 = z[z.tag == "plasma"]
        dif = z1.merge(z2, on=["m", "e"], suffixes=("_1kpc", "_2kpc"))
        for t in (5, 10):
            dif[f"change{t}"] = dif[f"R{t}_1kpc"] / dif[f"R{t}_2kpc"] - 1
        dif.to_csv("resolution.csv", index=False)
        print(
            dif[["m", "e", "R5_1kpc", "R10_1kpc", "change5", "change10"]]
            .round(5)
            .to_string(index=False)
        )
    if p is not None and more is not None:
        assert len(p) == 1800 and len(more) == 5600
        p = pd.concat([p, more], ignore_index=True)
        assert not p.duplicated(["halo", "draw", "channel", "kind"]).any()
        results = []
        for ch, dd in p.groupby("channel"):
            grid = dd[dd.kind == "grid"]
            for key, d in dd.groupby("kind"):
                for g in ["r5"] if ch == "P" else ["full", "r5", "r10", "sectors"]:
                    for t in (5, 10):
                        u, v, r, bs = rate(d, t, g)
                        _, _, r0, z0 = rate(grid, t, g)
                        assert r > 0
                        if (bs == 0).any():
                            print("zero samples", ch, key, t, np.mean(bs == 0))
                        results.append(
                            [
                                ch,
                                key,
                                g,
                                t,
                                round(u * len(d) * 10000),
                                int(
                                    (d.groupby("halo")["obs" + str(t)].sum() > 0).sum()
                                ),
                                u,
                                v,
                                *est(r, bs),
                                *est(
                                    r0 / r,
                                    np.divide(
                                        z0,
                                        bs,
                                        out=np.full_like(z0, np.inf),
                                        where=bs > 0,
                                    ),
                                ),
                            ]
                        )
        h = pd.DataFrame(
            results,
            columns="channel kind model x hits nhalo obs fitted ratio low high relative rel_lo rel_hi".split(),
        )
        h.to_csv("surrogate_summary.csv", index=False)
        print(h.round(6).to_string(index=False))
    old = pd.read_csv(ROOT / "original.csv").rename(
        columns={"TNG": "obs10", "prediction": "r510", "cutout": "halo"}
    )
    controls = []
    for title, v in old.groupby("control"):
        a, b, r, z = rate(v, 10, "r5")
        controls.append([title, a, b, *est(r, z)])
    pd.DataFrame(controls, columns="model observed predicted R10 lo hi".split()).to_csv(
        "controls.csv", index=False
    )
    values = []
    for k in (0, 84, 174):
        d = pd.read_csv(ROOT / f"toy{k}.csv")
        assert len(d) == 2000
        for t in [5, 10]:
            values.append(
                [
                    k,
                    t,
                    d.rho.median(),
                    *[rate(d, t, g)[2] for g in ["full", "r5", "r10", "sectors"]],
                ]
            )
    a = pd.DataFrame(values, columns="N x rho full r5 r10 sectors".split())
    a.to_csv("toy_summary.csv", index=False)
    print(a.round(5).to_string(index=False))


if __name__ == "__main__":
    report()
