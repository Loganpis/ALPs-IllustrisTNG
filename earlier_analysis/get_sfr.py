"""Optional TNG API fetch. Only send credentials to the official API. Fetch signed results separately without credentials."""

from pathlib import Path
import h5py, os, requests, sys, time, urllib.parse


def get(i):
    p = Path("sfr") / f"gas_{i}.hdf5"
    if p.is_file():
        raise RuntimeError(
            "Unexpected existing HDF5 download. Check the directory before proceeding."
        )
    url = f"https://www.tng-project.org/api/TNG300-1/snapshots/99/halos/{i}/cutout.hdf5"
    with requests.get(
        url,
        params={"gas": "StarFormationRate"},
        headers={"api-key": os.environ["TNG_API_KEY"]},
        stream=True,
        allow_redirects=False,
        timeout=60,
    ) as r:
        print(
            i,
            r.status_code,
            r.headers.get("Content-Type"),
            r.headers.get("Content-Length"),
            flush=True,
        )
        if r.status_code in (301, 302, 307, 308):
            loc = r.headers["Location"]
            d = urllib.parse.urlparse(loc)
            if d.scheme != "https" or not d.hostname.endswith(".tng-project.org"):
                raise RuntimeError("Unexpected host")
            r = requests.get(loc, stream=True, allow_redirects=False, timeout=180)
            print(
                i,
                "data",
                r.status_code,
                r.headers.get("Content-Type"),
                r.headers.get("Content-Length"),
                flush=True,
            )
        if r.status_code != 200:
            raise RuntimeError("No valid API response")
        with p.with_suffix(".part").open("wb") as f:
            for c in r.iter_content(2**20):
                f.write(c)
    with h5py.File(p.with_suffix(".part")) as q, h5py.File(
        Path(os.environ.get("TNG_CUTOUTS", Path.home() / "Documents"))
        / f"cutout_{i}.hdf5"
    ) as f:
        assert int(q["Header"].attrs["CutoutID"]) == i and len(
            q["PartType0/StarFormationRate"]
        ) == len(f["PartType0/Density"])
        print(
            "nonzero", int((q["PartType0/StarFormationRate"][:] > 0).sum()), flush=True
        )
    p.with_suffix(".part").rename(p)
