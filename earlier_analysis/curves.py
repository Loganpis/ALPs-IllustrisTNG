from profiles import *
from fit import *
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt


def one(i):
    f = np.load(ROOT / "data" / f"r{i}.npz")
    X, Y = f["x"], f["y"]
    G = clusters(X, Y, ["r5"])
    grid = np.round(np.arange(0.0, 12.001, 0.25), 2)
    out = []
    for label, A in [("P", f["P"][5]), ("Y", f["A"][:, 5])]:
        v = fit(A, G, D0, grid)
        for t in grid:
            out.append(
                dict(
                    halo=i,
                    channel=label,
                    x=t,
                    obs=v["obs" + str(t)],
                    fit=v["r5" + str(t)],
                )
            )
    return out


def plot(d):
    colors = ["#155e92", "#b14d17"]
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
    fig, ax = plt.subplots(
        1, 2, figsize=(6.55, 2.77), sharex=True, sharey=True, layout="constrained"
    )
    for j, (tag, name) in enumerate(
        [("P", "Unpolarized, with plasma"), ("Y", "One polarization, no plasma")]
    ):
        a = ax[j]
        t = d[d.channel == tag].groupby("x")[["obs", "fit"]].mean()
        a.set_title(name, fontsize=10.4, pad=6)
        a.set_yscale("log")
        a.set_xlim(0, 12)
        a.set_xticks(np.arange(0, 13, 2))
        a.set_ylim(1e-6, 1.4)
        a.set_yticks([1, 1e-2, 1e-4, 1e-6])
        a.minorticks_off()
        a.set_xlabel(r"$x = P/\langle P\rangle_h$")
        a.grid(axis="y", color=".90", linewidth=0.65)
        for v in [5, 10]:
            a.axvline(v, color=".5", lw=0.8, ls=":")
        a.plot(t.index, t.obs, color=colors[0], label="TNG", lw=1.6)
        a.plot(
            t.index,
            t.fit,
            color=colors[1],
            ls="--",
            label="Five-ring Gaussian",
            lw=1.55,
        )
        a.scatter([5, 10], t.loc[[5, 10], "obs"], color=colors[0], s=15, zorder=3)
        a.legend(
            frameon=False,
            loc="lower left",
            fontsize=8.5,
            handlelength=2.2,
            borderaxespad=0.25,
        )
    ax[0].set_ylabel("Survival probability")
    fig.savefig("gp_survival_joint.pdf", bbox_inches="tight", pad_inches=0.035)
    fig.savefig("preview.png", dpi=134, bbox_inches="tight")


if __name__ == "__main__":
    if not Path("curves.csv").is_file():
        rows = []
        for i in range(100):
            p = ROOT / "data" / f"r{i}.npz"
            while not p.is_file() or p.stat().st_size < 10000:
                time.sleep(2)
            rows += one(i)
            if i % 10 == 0:
                print(i, flush=True)
        pd.DataFrame(rows).to_csv("curves.csv", index=False)
    plot(pd.read_csv("curves.csv"))
