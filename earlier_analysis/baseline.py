from profiles import *
from fit import *
from pathlib import Path
import pandas as pd


def evalone(i, mode="main"):
    f = np.load(ROOT / "data" / f"r{i}.npz")
    x, y = f["x"], f["y"]
    G = clusters(x, y, ["r5"])
    out = []

    def add(s, m, e, a, dk=D0):
        prob = np.mean(abs(a) ** 2, axis=1) * G_CONST
        out.append(
            dict(
                halo=i,
                tag=s,
                m=m,
                e=e,
                maxp=prob.max(),
                meanp=prob.mean(),
                **fit(a, G, dk),
            )
        )

    if mode == "sf":
        sf = np.load(ROOT / "data" / f"sf{i}.npz")
        add("starcut", 1, 10, sf["P"])
        out[-1].update(removed=int(sf["removed"]), ncells=int(sf["ncells"]))
        return out
    for j, (m, e) in enumerate(SETTINGS):
        add("plasma", m, e, f["P"][j])
        a = f["A"][:, j]
        af = f["Af"][:, j]
        aa = abs(a) ** 2
        bb = abs(af) ** 2
        out[-1].update(
            legacy10=np.mean(aa > 10 * aa.mean()),
            fine10=np.mean(bb > 10 * bb.mean()),
            legacy5=np.mean(aa > 5 * aa.mean()),
            fine5=np.mean(bb > 5 * bb.mean()),
        )
    add("fine", 1, 10, f["Pf"])
    add("sobol", 1, 10, f["P"][5], D1)
    return out


if __name__ == "__main__":
    tag = sys.argv[1]
    folder = ROOT / tag
    folder.mkdir(exist_ok=True)
    for _ in range(1500):
        for i in range(100):
            p = folder / f"{i}.csv"
            if p.is_file():
                continue
            inp = ROOT / "data" / f'{"sf" if tag=="sf" else "r"}{i}.npz'
            if (
                (ROOT / "data" / f"r{i}.npz").is_file()
                and (ROOT / "data" / f"r{i}.npz").stat().st_size > 10000
                and inp.is_file()
                and inp.stat().st_size > 10000
                and time.time() - inp.stat().st_mtime > 2
            ):
                pd.DataFrame(evalone(i, tag)).to_csv(p, index=False)
                print(tag, i, flush=True)
        if len(list(folder.glob("*.csv"))) == 100:
            break
        time.sleep(2)
