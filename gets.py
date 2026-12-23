from get_sfr import get
import concurrent.futures, time, sys, os
from pathlib import Path
import numpy as np, h5py


def download(i):
    p = Path("sfr") / f"gas_{i}.hdf5"
    fout = p.with_suffix(".npy")
    if fout.is_file():
        return
    for j in range(3):
        try:
            get(i)
            with h5py.File(p) as f:
                s = f["PartType0/StarFormationRate"][:]
                assert (s >= 0).all() and np.isfinite(s).all()
                np.save(fout, np.flatnonzero(s > 0).astype("i"))
            p.unlink()
            return
        except Exception as e:
            print("Failure", i, type(e).__name__, flush=True)
            time.sleep(2 + 4 * j)
    raise RuntimeError(i)


if __name__ == "__main__":
    Path("sfr").mkdir(exist_ok=True)

    def run_one(i):
        try:
            download(i)
            return True
        except Exception as e:
            print("Check download", i, type(e).__name__, flush=True)
            return False

    for retry in range(4):
        missing = [
            i for i in range(99, -1, -1) if not (Path("sfr") / f"gas_{i}.npy").is_file()
        ]
        if not missing:
            break
        print("Missing", len(missing), flush=True)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(run_one, missing))
        if not all((Path("sfr") / f"gas_{i}.npy").is_file() for i in range(100)):
            time.sleep(20)
    assert all((Path("sfr") / f"gas_{i}.npy").is_file() for i in range(100))
    print("SFR files complete", flush=True)
