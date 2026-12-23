"""Partial sensitivity checks for the GroupPos single-energy comparison.
Run with the validated GroupPos project files. All offsets are physical kpc.
"""

from pathlib import Path
import math, json, csv, os, sys, time
import h5py
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
DATA = ROOT
CACHE = ROOT / "projections"
CACHE.mkdir(exist_ok=True)
from model import *

HALO_CAT = json.load(open(DATA / "halo_catalogue.json"))
source = Path(os.environ.get("TNG_CUTOUTS", Path.home() / "Documents"))
cfg = ProfileConfig()
z, dz = los_grid(cfg)
eta = 1e-24 / (2e4) * KPC_TO_EVINV
G_CONST = (0.5 * 1.0e-23 * GAUSS_TO_EV2 * KPC_TO_EVINV) ** 2
reference = {
    int(r["cutout"]): r
    for r in csv.DictReader(open(DATA / "reference.csv"))
    if float(r["mass_eV"]) == 1.0e-12 and int(r["energy_keV"]) == 10
}


def cells(i):
    path = source / f"cutout_{i}.hdf5"
    assert not (getattr(path.stat(), "st_flags", 0) & 0x40000000)
    with h5py.File(path) as f:
        hd = f["Header"].attrs
        validate_header(hd, i)
        gas = f["PartType0"]
        c = np.array(HALO_CAT[str(i)]["GroupPos"])
        box = float(hd["BoxSize"])
        h = float(hd["HubbleParam"])
        a = 1 / (1 + float(hd["Redshift"]))
        conv = (
            h
            / a**2
            * float(hd["UnitVelocity_in_cm_per_s"])
            * math.sqrt(float(hd["UnitMass_in_g"]))
            / float(hd["UnitLength_in_cm"]) ** 1.5
        )
        pos = []
        idx = []
        step = 600000
        for k in range(0, len(gas["Coordinates"]), step):
            d = gas["Coordinates"][k : k + step].astype(float) - c
            d -= box * np.round(d / box)
            d *= a / h
            take = np.flatnonzero(np.einsum("ij,ij->i", d, d) <= 630**2)
            idx.append(take + k)
            pos.append(d[take])
        pos = np.concatenate(pos)
        idx = np.concatenate(idx)

        def get(key):
            return gas[key][:][idx].astype(float)

        rho = get("Density") * 1e10 * h**2 / a**3
        nh = 0.76 * rho * MSUN_G / KPC_CM**3 / MP_G
        sfr = ROOT / "sfr" / f"gas_{i}.npy"
        sf = None
        if sfr.exists():
            sf = np.isin(idx, np.load(sfr))
        return (
            sf,
            pos,
            get("MagneticField") * conv,
            nh,
            nh * get("ElectronAbundance"),
            get("Masses") * 1e10 / h / rho,
        )
