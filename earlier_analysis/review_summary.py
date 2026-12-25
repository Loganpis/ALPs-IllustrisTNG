"""Reproduce the targeted and length-dependent checks from per-ray and per-halo tables."""

import pandas as pd, numpy as np, sys
from pathlib import Path
from aggregate import weights, rates, ci, W


def table(file, rows, keys):
    out = pd.DataFrame(rows, columns=keys.split())
    out.to_csv(file + ".csv", index=False)
    print(file, out.to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    return out


def load(prefix, file):
    paths = sorted(Path(".").glob(prefix))
    if paths:
        a = pd.concat(
            [pd.read_csv(x, float_precision="round_trip") for x in paths],
            ignore_index=True,
        )
        a.to_csv(file + ".csv", index=False)
    else:
        a = pd.read_csv(file + ".csv", float_precision="round_trip")
    return a


def cross():
    d = pd.read_csv("matched.csv")
    rows = []
    for (m, e), v in d.groupby(["m", "e"]):
        a, b, c = v.sort_values("halo")[["tail", "both", "matched"]].values.T
        rows.append(
            [
                m,
                e,
                int(a.sum()),
                int(b.sum()),
                *(100 * np.array([b.sum(), c.sum(), (b - c).sum()]) / a.sum()),
                *ci(100 * (W @ (b - c)) / (W @ a)),
            ]
        )
    table(
        "matched_summary",
        rows,
        "mass energy N hits tail_pct matched_pct delta_pp low high",
    )


def smoothing():
    d = pd.read_csv("extended.csv", float_precision="round_trip")
    rows = []
    for (m, e), v in d.groupby(["m", "e"]):
        for t in (5, 10):
            grid = rates(v[v.kind == -1], t)
            r10 = rates(v[v.kind == 10], t)
            r20 = rates(v[v.kind == 20], t)
            with np.errstate(divide="ignore", invalid="ignore"):
                v10 = grid / r10
                v20 = grid / r20
                delta = v10 - v20
            rows.append(
                [
                    m,
                    e,
                    t,
                    v10[0],
                    *ci(v10[1:]),
                    v20[0],
                    *ci(v20[1:]),
                    delta[0],
                    *ci(delta[1:]),
                ]
            )
    table(
        "smoothing_differences",
        rows,
        "mass energy t ratio10 low10 high10 ratio20 low20 high20 delta low high",
    )


def length():
    d = load("long_results/*.csv", "long_per_halo")
    assert len(d) == 1300 and d.halo.nunique() == 100 and not d.isna().any().any()
    ref = pd.read_csv("extended.csv", float_precision="round_trip").query(
        "m==1 and e==10 and kind!=40"
    )
    assert len(ref) == len(d)
    rows = []
    for t in (5, 10):
        for k in (0, 10, 20):
            short = None
            for L, v in [(400, ref), (800, d)]:
                den = v[v.kind == k]
                r = rates(v[v.kind == -1], t)
                rc = rates(den, t)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = r / rc
                    if short is None:
                        short = ratio
                    diff = ratio / short if L == 800 else np.ones_like(ratio)
                assert np.isfinite(ratio[0])
                rows.append(
                    [
                        L,
                        t,
                        k,
                        int(round(den["obs" + str(t)].sum() * 1e4)),
                        r[0],
                        rc[0],
                        ratio[0],
                        *ci(ratio[1:]),
                        np.sum(rc[1:] == 0),
                        diff[0],
                        *(
                            ci(diff[1:])
                            if np.isfinite(diff).all()
                            else [np.nan, np.nan]
                        ),
                    ]
                )
    table(
        "path_calibration",
        rows,
        "L t width events R_grid R_control ratio low high zero_denominator relative_to_400 relative_low relative_high",
    )
    native = pd.read_csv("length_per_halo.csv", float_precision="round_trip")
    rows = []
    for k, v in native.groupby("field"):
        for t in [5, 10]:
            short = rates(v[v.length == 400], t)
            for L in (600, 800):
                q = rates(v[v.length == L], t)
                dist = q - short
                rows.append([k, L, t, short[0], q[0], dist[0], *ci(dist[1:])])
    table("path_differences", rows, "field L t R400 RL delta low high")


def targets():
    df = load("target_results/ordinary_*.csv", "tail_spectra")
    assert len(df) == 294 * 4 and df.halo.nunique() == 16
    alt = load("target_results/selected_*.csv", "selected_spectra")
    assert len(alt) == 147 * 4 and alt.halo.nunique() == 16
    assert not df.isna().any().any() and not alt.isna().any().any()
    assert np.array_equal(alt["tail"], np.ones(len(alt)))
    keys = ["halo", "sightline", "coupling"]
    a = df.query("tail==1").merge(alt, on=keys, validate="one_to_one")
    assert len(a) == 588
    for k in ["rms", "P10", "maxP"]:
        np.testing.assert_allclose(a[k + "_x"], a[k + "_y"], rtol=1.0e-9)
    sel = pd.read_csv("tail_ids.csv")
    assert len(sel) == 147
    assert len(a.merge(sel, on=["halo", "sightline"])) == 588
    x = df.query("tail==0").merge(
        df.query("tail==1"),
        on=["halo", "pair", "ring", "coupling"],
        validate="one_to_one",
    )
    assert len(x) == 588
    print("Tries", alt.attempts.describe().to_dict())
    wt = np.random.default_rng(20261224).multinomial(
        16, np.full(16, 1.0 / 16), size=5000
    )
    rows = []
    for label, v in [
        ("ordinary", df[df["tail"] == 0]),
        ("extreme", df[df["tail"] == 1]),
        ("selected", alt),
    ]:
        for g, s in v.groupby("coupling"):
            assert len(s) == 147 and s.halo.nunique() == 16
            h = s.groupby("halo").agg(
                {"test": "sum", "held": "sum", "sightline": "size"}
            )
            counts = h.sightline.to_numpy()
            dif = (h.test - h.held / 5.0).to_numpy()
            interval = ci((wt @ dif) * 100 / (wt @ counts))
            rows.append(
                [
                    label,
                    g,
                    len(s),
                    s.test.sum(),
                    s.held.sum(),
                    100 * s.test.mean(),
                    20 * s.held.mean(),
                    100 * dif.sum() / counts.sum(),
                    *interval,
                    s.rms.median(),
                    s.ref_rms.median(),
                    (s.rms / s.ref_rms).median(),
                    s[s.test > 0].halo.nunique(),
                ]
            )
    table(
        "tail_rates",
        rows,
        "sample coupling N hits control_hits rate_pct control_pct diff_pp low high median_rms median_ref_rms median_ratio n_halos_rejected",
    )
    rows = []
    for g, v in x.groupby("coupling"):
        h = v.groupby("halo").agg({"test_y": "sum", "test_x": "sum", "pair": "size"})
        diff = (h.test_y - h.test_x).to_numpy()
        q = v.rms_y / v.rms_x
        rows.append(
            [
                g,
                100 * diff.sum() / 147,
                *ci(100 * (wt @ diff) / (wt @ h["pair"].values)),
                q.median(),
                np.median(v.rms_y),
                np.median(v.rms_x),
            ]
        )
    table(
        "paired_spectra",
        rows,
        "coupling rejection_difference_pp low high median_pair_ratio median_tail_rms median_nontail_rms",
    )


if __name__ == "__main__":
    for key in sys.argv[1:] or ["cross", "length", "targets", "smoothing"]:
        globals()[key]()
