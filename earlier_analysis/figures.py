"""Vector figures. Run in the directory containing the summary tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import pandas as pd, numpy as np
from pathlib import Path

plt.rcParams.update(
    {
        "font.size": 10.4,
        "axes.titlesize": 11,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.fontsize": 9.2,
        "lines.linewidth": 1.65,
        "pdf.fonttype": 42,
        "axes.labelsize": 10.6,
        "xtick.labelsize": 9.4,
        "ytick.labelsize": 9.4,
        "legend.frameon": False,
        "mathtext.fontset": "dejavusans",
    }
)
blue, orange, green, gray, purple = (
    "#155e92",
    "#b14d17",
    "#14725e",
    "#656565",
    "#754482",
)


def save(fig, key):
    fig.savefig("gp_" + key + ".pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig("gp_" + key + ".png", dpi=112, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def legends(f, a, n=2, **kw):
    f.legend(
        *a.get_legend_handles_labels(),
        loc="lower center",
        ncol=n,
        columnspacing=1.6,
        **kw,
    )


def emp():
    d = pd.read_csv("empirical_survival.csv")
    f, ax = plt.subplots(figsize=(6.55, 3.54), layout="constrained")
    for col, c, ls, name in [
        ("grid", blue, "-", "TNG on grid"),
        ("phase", orange, "--", "Randomized"),
        ("rescaled", green, "-.", "RMS rescaled"),
    ]:
        ax.fill_between(d.x, d[col + "_lo"], d[col + "_hi"], color=c, alpha=0.12, lw=0)
        ax.plot(d.x, d[col], ls, color=c, label=name, lw=1.85)
    for t in (5, 10):
        ax.axvline(t, ls=":", color=gray, lw=1)
    ax.set(
        yscale="log",
        xlabel=r"Threshold $t$ in $x=P/\langle P\rangle$",
        ylabel=r"Survival probability $\Pr(x>t)$",
        xlim=(0, 12),
        ylim=(3e-7, 1.15),
        xticks=[0, 2, 4, 5, 6, 8, 10, 12],
    )
    ax.legend(loc="lower left", fontsize=10)
    save(f, "three_fields")


def validation():
    d = pd.read_csv("shells.csv")
    u = (
        pd.read_csv("rms_per_draw.csv")
        .groupby(["halo", "scale"])[["before", "after"]]
        .mean()
        .reset_index()
    )
    f, (a, b) = plt.subplots(
        1,
        2,
        figsize=(6.55, 2.77),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.18, 1]},
    )
    x = np.sqrt(d.f_hi * d.f_lo)
    for k, c, ls, s in [
        ("grid", blue, "-", "TNG"),
        ("phase", orange, "--", "Randomized"),
        ("s20", green, "-.", "RMS rescaled"),
    ]:
        a.plot(x, 1e12 * d[k], ls, color=c, label=s, lw=2.8 if k == "grid" else 1.65)
    a.set(
        xscale="log",
        yscale="log",
        xlabel=r"Spatial frequency [kpc$^{-1}$]",
        ylabel=r"Shell power [$\mu$G$^2$]",
    )
    a.legend(loc="best", fontsize=8.6, handlelength=2.6)
    for k, c, s, off in [
        ("before", orange, "Randomized", -0.07),
        ("after", green, "RMS rescaled", 0.07),
    ]:
        l, m, h = u.groupby("scale")[k].quantile([0.1, 0.5, 0.9]).unstack().values.T
        b.errorbar(
            np.arange(3) + off,
            m,
            yerr=[m - l, h - m],
            marker="o",
            ms=4,
            capsize=3,
            color=c,
            label=s,
        )
    b.set(
        xticks=[0, 1, 2],
        xticklabels=[10, 20, 40],
        ylim=(0, None),
        xlabel=r"Smoothing width $\sigma$ [kpc]",
        ylabel="Relative RMS discrepancy",
        xlim=(-0.35, 2.35),
    )
    save(f, "field_checks")


def validationP():
    d = pd.read_csv("alpro_paired_validation.csv")
    f, (a, b) = plt.subplots(1, 2, figsize=(6.55, 2.82), layout="constrained")
    for name, c, label in [
        ("TNG", blue, "TNG"),
        ("Finite covariance Gaussian", orange, "Gaussian"),
    ]:
        v = d[d.model == name]
        a.scatter(v.ALPro_P, v.weak_integrated_P, s=6, color=c, alpha=0.65, label=label)
        b.scatter(v.ALPro_P, v.integrated_relative_error, s=5, color=c, alpha=0.5)
    a.plot(
        [d.ALPro_P.min(), d.ALPro_P.max()],
        [d.ALPro_P.min(), d.ALPro_P.max()],
        ls="--",
        color="black",
        lw=1,
    )
    a.set(ylabel="Integrated weak probability")
    b.set(ylabel="Absolute relative error")
    for h in [a, b]:
        h.set(xscale="log", yscale="log", xlabel="ALPro probability")
    a.legend(loc="upper left", markerscale=2)
    save(f, "alpro_check")


def panels():
    d = pd.read_csv("survival_curves.csv")
    for k, nm, yl in [
        (0, "density_panels", r"$d\mathcal{P}/d\log_{10}x$"),
        (1, "survival_panels", r"$\Pr(x>t)$"),
        (2, "ratio_panels", r"TNG / Gaussian"),
    ]:
        f, ax = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(6.55, 4.87))
        f.subplots_adjust(
            left=0.12,
            right=0.99,
            top=0.94,
            bottom=0.233 if k < 2 else 0.19,
            hspace=0.32,
            wspace=0.14,
        )
        for a, e in zip(ax.ravel(), [10, 25, 50, 100]):
            v = d[d.energy_keV == e].sort_values("x")
            a.set_title(str(e) + " keV")
            if k == 2:
                v = v[
                    (v.tng > 5e-5)
                    & (v.radial_gaussian > 5e-7)
                    & (v.x >= 1)
                    & (v.x <= 16)
                ]
                a.axhline(1, color=gray, ls=":", lw=1)
                a.fill_between(
                    v.x,
                    v.radial_ci_low,
                    v.radial_ci_high,
                    color=orange,
                    alpha=0.16,
                    lw=0,
                )
            for key, col, ls, name in [
                ("tng", blue, "-", "TNG"),
                ("gaussian", green, "--", "One Gaussian"),
                ("radial_gaussian", orange, "-.", "Five-ring Gaussian"),
                ("exp", gray, ":", "Exponential"),
            ]:
                x = v.x.to_numpy()
                y = np.exp(-x) if key == "exp" else v[key].to_numpy()
                if k == 0:
                    edges = np.geomspace(0.01, 40, 66)
                    q = np.abs(x[None, :] - edges[:, None]).argmin(1)
                    np.testing.assert_allclose(x[q], edges, rtol=1.0e-10)
                    u = np.exp(-edges) if key == "exp" else y[q]
                    a.plot(
                        np.sqrt(edges[1:] * edges[:-1]),
                        -np.diff(u) / np.diff(np.log10(edges)),
                        ls,
                        color=col,
                        label=name,
                    )
                    a.set(xscale="log", xlim=(0.01, 40), ylim=(0, 0.91))
                elif k == 1:
                    a.plot(x, y, ls, color=col, label=name)
                    a.set(
                        yscale="log",
                        xlim=(0, 16),
                        ylim=(1e-5, 1.2),
                        xticks=[0, 4, 8, 12, 16],
                    )
                elif key not in ("exp", "tng"):
                    a.plot(x, v.tng / y, ls, color=col, label=name)
                    a.set(yscale="log", xlim=(1, 16), xticks=[1, 4, 8, 12, 16])
        for a in ax[:, 0]:
            a.set_ylabel(yl)
        for a in ax[1]:
            a.set_xlabel(r"Normalized conversion $x$" if k == 0 else r"Threshold $t$")
        legends(f, ax[0, 0])
        save(f, nm)


def single():
    d = pd.read_csv("reference.csv")
    a = pd.read_csv("single.csv")
    f, ax = plt.subplots(3, 2, sharex=True, sharey="row", figsize=(6.55, 6.6))
    f.subplots_adjust(
        left=0.12, right=0.99, top=0.955, bottom=0.172, hspace=0.15, wspace=0.105
    )
    for j in [0, 1]:
        sub = d[d.mass_eV == (j + 1) * 1.0e-12].groupby("energy_keV")
        val = a[a.m == j + 1].sort_values("e")
        x = val.e.to_numpy()
        h = ax[0, j]
        h.set_title(r"$m_a=" + str(j + 1) + r"\times10^{-12}$ eV")
        h.axhline(0.1, ls=":", color=gray, lw=1.2)
        h.fill_between(
            x,
            *[sub.rho_centered.quantile(t).values for t in [0.1, 0.9]],
            color=blue,
            alpha=0.16,
            lw=0,
        )
        h.plot(x, sub.rho_centered.median(), "o-", color=blue, ms=4)
        h.set(ylim=(0, 0.48), xlim=(0.53, 10.45), xticks=x)
        for l, t in enumerate(["5", "10"]):
            h = ax[l + 1, j]
            h.axhline(1, ls=":", color=gray, lw=1.2)
            h.set_yscale("log")
            h.plot(
                x,
                sub["TNG_raw_P_gt_" + t].mean() * np.exp(int(t)),
                "^--",
                color=purple,
                label="TNG / exponential",
                ms=4,
            )
            h.plot(
                x,
                sub["TNG_centered_P_gt_" + t].mean() / sub["eq7_P_gt_" + t].mean(),
                "s-",
                color=green,
                label="Centered TNG / Eq. (3.3)",
                ms=3.8,
            )
            h.fill_between(
                x, val["lo" + t], val["hi" + t], color=orange, alpha=0.16, lw=0
            )
            h.plot(
                x,
                val["R" + t],
                "o-",
                color=orange,
                label="TNG / five-ring Gaussian",
                ms=4,
            )
            if l == 0:
                h.set(ylim=(0.95, 4.5))
                h.yaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 4]))
                h.yaxis.set_major_formatter(FuncFormatter(lambda q, pos: f"{q:g}"))
                h.yaxis.set_minor_formatter(NullFormatter())
            else:
                h.set(ylim=(0.85, 105))
        if j:
            for h in ax[:, 1]:
                h.axvspan(0.53, 1.45, color=".93", zorder=-5)
        ax[2, j].set_xlabel("Energy [keV]")
    for h, y in zip(
        ax[:, 0], [r"Centered $\hat\rho$", r"Ratio at $t=5$", r"Ratio at $t=10$"]
    ):
        h.set_ylabel(y)
    legends(f, ax[1, 0], 2)
    save(f, "single_panels")


if __name__ == "__main__":
    validationP()
    panels()
    single()
    if Path("shells.csv").exists():
        emp()
        validation()
