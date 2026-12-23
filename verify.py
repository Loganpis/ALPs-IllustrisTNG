from profiles import *
import pandas as pd


def check(i):
    ix = np.load(ROOT / "sfr" / f"gas_{i}.npy")
    with h5py.File(source / f"cutout_{i}.hdf5") as f:
        h = f["Header"].attrs
        gas = f["PartType0"]
        d = (
            gas["Density"][:].astype(float)
            * 1.0e10
            * h["HubbleParam"] ** 2
            * (1 + h["Redshift"]) ** 3
            * 0.76
            * MSUN_G
            / KPC_CM**3
            / MP_G
        )
        return dict(
            halo=i,
            ngas=len(d),
            positive=len(ix),
            min_nH=d[ix].min() if len(ix) else np.nan,
            frac_dense=np.mean(d > 0.1),
            frac_SFR_dense=np.mean(d[ix] > 0.1) if len(ix) else np.nan,
        )


if __name__ == "__main__":
    ans = [check(i) for i in range(100) if (ROOT / "sfr" / f"gas_{i}.npy").is_file()]
    assert len(ans) == 100
    assert all(r["min_nH"] > 0.1 or r["positive"] == 0 for r in ans)
    frame = pd.DataFrame(ans)
    frame.to_csv("order_check.csv", index=False)
    print(frame.describe().round(5))
    print(frame.nsmallest(3, "min_nH"))
