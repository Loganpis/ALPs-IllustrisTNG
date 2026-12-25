"""Tail ratios from the two propagation prescriptions, normalized separately."""

from summarize import *
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter


def scan():
    a = pd.read_csv("reference.csv")
    a["halo"] = a.cutout
    a["m"] = np.rint(a.mass_eV * 1.0e12).astype(int)
    a["e"] = a.energy_keV
    for t in (5, 10):
        a["obs" + str(t)] = a["TNG_raw_P_gt_" + str(t)]
        a["r5" + str(t)] = a["GRF_radial_heldout_P_gt_" + str(t)]
    y = pd.DataFrame(
        [[*k, *tab(v)] for k, v in a.groupby(["m", "e"])], columns=["m", "e"] + cols
    )
    y.to_csv("single.csv", index=False)
    p = pd.read_csv("summary.csv").query("tag=='plasma'")
    y["channel"] = "Y"
    p = p.copy()
    p["channel"] = "P"
    mpl.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )
    fig, ax = plt.subplots(2, 2, figsize=(6.55, 4.35), sharex=True, sharey="row")
    for j in [0, 1]:
        ax[0, j].set_title(
            r"$m_a=" + ("" if not j else r"2\times") + r"10^{-12}\,\mathrm{eV}$",
            fontsize=11,
        )
        for k, t in enumerate(["5", "10"]):
            h = ax[k, j]
            if k == 1:
                h.set_yscale("log")
            h.set_xlim(0.55, 10.45)
            h.set_xticks([1, 2, 3, 5, 7, 10])
            h.set_ylim((0.76, 3.2) if k == 0 else (0.7, 30))
            h.set_yticks([1, 1.5, 2, 2.5, 3] if k == 0 else [1, 2, 5, 10, 20])
            h.yaxis.set_minor_locator(NullLocator())
            h.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
            if j == 1:
                h.axvspan(0.55, 1.45, color=".925")
            h.axhline(1, lw=0.95, color=".4", ls=":")
            for data, c, marker, os, name in [
                (p, "#155e92", "o", -0.085, "Unpolarized, with plasma"),
                (y, "#b14d17", "s", 0.085, "One polarization, no plasma"),
            ]:
                v = data[data.m == j + 1]
                u = v["R" + t]
                h.errorbar(
                    v.e + os,
                    u,
                    yerr=np.stack([u - v["lo" + t], v["hi" + t] - u]),
                    fmt=marker + "-",
                    color=c,
                    ms=4.2,
                    capthick=1,
                    capsize=2,
                    lw=1.15,
                    label=name,
                )
            if not j:
                h.set_ylabel(r"$R(" + t + ")$")
            if k:
                h.set_xlabel("Energy [keV]")
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(),
        loc="lower center",
        frameon=False,
        ncol=2,
        fontsize=9.7,
    )
    fig.subplots_adjust(
        left=0.095, right=0.988, hspace=0.12, wspace=0.07, bottom=0.2, top=0.93
    )
    fig.savefig("gp_tail_scan_joint.pdf", bbox_inches="tight", pad_inches=0.035)
    fig.savefig("scan.png", bbox_inches="tight", dpi=123)
    print(y[["m", "e", "R10", "lo10", "hi10"]].round(2))


if __name__ == "__main__":
    scan()
