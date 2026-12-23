"""Recompute the joint masked result as matching SFR index lists become available."""

from baseline import *


def process(i):
    dst = ROOT / "sf" / f"{i}.csv"
    if dst.exists() or not (ROOT / "sfr" / f"gas_{i}.npy").is_file():
        return
    p = ROOT / "data" / f"sf{i}.npz"
    if not p.exists():
        generate(i, True)
    result = evalone(i, "sf")
    pd.DataFrame(result).to_csv(dst, index=False)
    print(i, result[0]["removed"], flush=True)


if __name__ == "__main__":
    (ROOT / "sf").mkdir(exist_ok=True)
    for j in range(1200):
        for i in range(100):
            process(i)
        if len(list((ROOT / "sf").glob("*.csv"))) == 100:
            break
        time.sleep(2)
    assert len(list((ROOT / "sf").glob("*.csv"))) == 100
