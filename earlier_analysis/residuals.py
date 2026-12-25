"""Fractional residuals on the selected and matched TNG rays. Refit below 8 keV separately."""

from pathlib import Path
import numpy as np, pandas as pd


def calculate():
    from spectra import simulation, energy, couplings

    files = sorted(Path("long_profiles").glob("tail*.npz"))
    assert len(files) == 16
    records = []
    for f in files:
        i = int(f.stem[4:])
        data = np.load(f)
        v = data["v"]
        ids = data["idx"]
        prob, err = simulation(v[:, :, :2], v[:, :, 2])
        for upper in (8, 10):
            take = energy <= upper
            x = np.log(energy[take])
            x -= x.mean()
            y = np.log1p(-prob[:, :, take])
            slope = (y * x).sum(2) / (x @ x)
            r = np.expm1(y - y.mean(2, keepdims=True) - x * slope[:, :, None])
            rms = np.sqrt((r * r).mean(2))
            n = len(ids) // 2
            for j in range(n):
                for k, g in enumerate(couplings):
                    records.append(
                        [
                            i,
                            ids[j],
                            ids[j + n],
                            g,
                            upper,
                            len(x),
                            rms[j, k],
                            rms[j + n, k],
                        ]
                    )
    df = pd.DataFrame(
        records,
        columns="halo extreme ordinary coupling upper bins high_rms low_rms".split(),
    )
    df.to_csv("spectral_pairs.csv", index=False)


def summarize():
    d = pd.read_csv("spectral_pairs.csv", float_precision="round_trip")
    source = pd.read_csv("tail_spectra.csv", float_precision="round_trip")
    for key in ["extreme", "ordinary"]:
        x = d[d.upper == 10].merge(
            source,
            left_on=["halo", key, "coupling"],
            right_on=["halo", "sightline", "coupling"],
            validate="one_to_one",
        )
        assert len(x) == 588
        np.testing.assert_allclose(
            x.rms,
            x["high_rms" if key == "extreme" else "low_rms"],
            atol=1.0e-14,
            rtol=1.0e-8,
        )
    w = np.random.default_rng(20261224).multinomial(
        16, np.full(16, 1.0 / 16), size=5000
    )
    rows = []
    for (g, upper), s in d.groupby(["coupling", "upper"]):
        assert len(s) == 147 and s.halo.nunique() == 16
        groups = [(v.high_rms / v.low_rms).values for _, v in s.groupby("halo")]
        values = np.concatenate(groups)
        multipliers = np.repeat(w, [len(q) for q in groups], axis=1)
        order = values.argsort()
        c = np.cumsum(multipliers[:, order], axis=1)
        quantiles = [
            values[order][np.argmax(c > pos[:, None], axis=1)]
            for pos in [(c[:, -1] - 1) // 2, c[:, -1] // 2]
        ]
        ci = np.quantile(np.mean(quantiles, 0), [0.025, 0.975])
        loo = [
            np.median(np.concatenate([g0 for j, g0 in enumerate(groups) if j != h]))
            for h in range(16)
        ]
        rows.append(
            [
                g,
                upper,
                int(s.bins.iloc[0]),
                np.median(values),
                *ci,
                min(loo),
                max(loo),
                np.sum(values > 1),
                np.median(s.high_rms),
                np.median(s.low_rms),
            ]
        )
    q = pd.DataFrame(
        rows,
        columns="coupling upper bins median_pair_ratio low high loo_low loo_high n_greater median_tail median_other".split(),
    )
    print(q.to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    q.to_csv("residual_summary.csv", index=False)


if __name__ == "__main__":
    if not Path("spectral_pairs.csv").exists():
        calculate()
    summarize()
