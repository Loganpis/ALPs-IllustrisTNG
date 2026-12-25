"""Joint plasma and polarization analysis for GroupPos cutouts.
Run with the validated GroupPos project files. All offsets are physical kpc.
"""

from pathlib import Path
import math, json, csv, os, sys, time
import h5py
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
DATA = ROOT
CACHE = ROOT / "data"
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
            take = np.flatnonzero(np.einsum("ij,ij->i", d, d) <= 400**2)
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


def fields(pos, B, NH, ne, V, mask):
    r = np.linalg.norm(pos, axis=1)
    sel = NH < 0.1 if mask else np.ones(len(r), bool)
    by = B[:, 1]
    rr, env = rms_envelope(r[sel], by[sel], V[sel])
    scale = np.interp(r, rr, env, left=np.nan, right=np.nan)
    ok = (
        sel & np.isfinite(scale) & (scale > 0) & np.isfinite(ne) & np.isfinite(B).all(1)
    )
    ref = float(np.interp(R0_KPC, rr, env))
    val = np.c_[B[ok] * ref / scale[ok, None], ne[ok]]
    return cKDTree(pos[ok]), val, ok


ENERGIES = [1, 2, 3, 5, 7, 10]
SETTINGS = [(m, e) for m in [1, 2] for e in ENERGIES]


def sample(T, vals, x, y, grid, nf=4):
    v = np.empty((len(x), len(grid), nf), "f")
    kstep = 100000 // len(grid)
    for k in range(0, len(x), kstep):
        xx = x[k : k + kstep]
        yy = y[k : k + kstep]
        pts = np.empty((len(xx), len(grid), 3))
        pts[:, :, 0] = xx[:, None]
        pts[:, :, 1] = yy[:, None]
        pts[:, :, 2] = grid
        d, j = T.query(pts.reshape(-1, 3), k=8, workers=3)
        w = 1 / np.maximum(d, 1e-12) ** 2
        w /= w.sum(axis=1, keepdims=True)
        for b in range(nf):
            v[k : k + kstep, :, b] = np.sum(
                w * vals[:, [0, 1, 2, 3][b]][j], axis=1
            ).reshape(len(xx), -1)
    return v


def plasma(v, m, e):
    """Integrate each constant cell with a sinc factor and the cumulative midpoint phase."""
    dz = 400 / v.shape[1]
    step = (eta * 10 / e * dz) * (
        m * m - (3.69e-11 / 1e-12) ** 2 * v[:, :, -1].astype(float)
    )
    phase = np.cumsum(step, axis=1) - 0.5 * step
    return dz * np.exp(-1j * phase) * np.sinc(0.5 * step / np.pi)


def project(v, m, e):
    return np.einsum("ijk,ij->ik", v[:, :, :2], plasma(v, m, e))


def generate(i, onlysf=False):
    start = time.monotonic()
    file = ROOT / "data" / f"r{i}.npz"
    if file.exists() and not onlysf:
        return
    sf, pos, B, nh, ne, V = cells(i)
    x, y = draw_impact_positions(10000, cfg, np.random.default_rng([12345, i]))
    if onlysf:
        if sf is None:
            return
        T, vals, _ = fields(pos[~sf], B[~sf], nh[~sf], ne[~sf], V[~sf], False)
        v = sample(T, vals, x, y, z)
        np.savez(
            ROOT / "data" / f"sf{i}.npz",
            P=project(v, 1, 10),
            A=np.einsum("ijk,j->ik", v[:, :, :2], dz * np.exp(-1j * eta * z)),
            removed=sf.sum(),
            ncells=len(pos),
        )
        return
    T, vals, _ = fields(pos, B, nh, ne, V, False)
    del B, ne, V, nh, pos
    v = sample(T, vals, x, y, z)
    a = v[:, :, 1] @ (
        dz
        * np.exp(
            -1j * z[:, None] * np.array([eta * m * m * 10 / e for m, e in SETTINGS])
        )
    )
    r = reference[i]
    p = abs(a[:, 5]) ** 2
    np.testing.assert_allclose(p.mean() * G_CONST, float(r["mean_P_TNG"]), rtol=1.0e-7)
    np.testing.assert_allclose(
        (p > 10 * p.mean()).mean(), float(r["TNG_raw_P_gt_10"]), atol=1.0e-13
    )
    P = np.array([project(v, m, e) for m, e in SETTINGS])
    assert np.isfinite(P).all()
    u = np.arange(-200.0, 201.0, 5.0)
    xx, yy = np.meshgrid(u, u, indexing="ij")
    lattice = sample(T, vals, xx.ravel(), yy.ravel(), z).reshape(
        len(u), len(u), len(z), 4
    )
    # Keep the actual electron profile fixed on every ray in both surrogate ensembles.
    np.save(ROOT / "data" / f"g{i}.npy", lattice[:, :, :, :3].copy())
    np.save(ROOT / "data" / f"n{i}.npy", v[:, :, -1].copy())
    del v, lattice
    # Paired doubled-resolution projections.
    vf = sample(T, vals, x, y, np.arange(-199.5, 200.0, 1.0))
    af = vf[:, :, 1] @ np.exp(
        -1j
        * np.arange(-199.5, 200.0, 1.0)[:, None]
        * np.array([eta * m * m * 10 / e for m, e in SETTINGS])
    )
    pf = project(vf, 1, 10)
    np.savez(
        file,
        x=x.astype("f").astype(float),
        y=y.astype("f").astype(float),
        A=a,
        P=P,
        Af=af,
        Pf=pf,
    )
    print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    for i in range(99 - int(sys.argv[1]), -1, -int(sys.argv[2])):
        generate(i, "--sfr" in sys.argv)
