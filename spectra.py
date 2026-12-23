"""Exact three-state spectra with a shared Fourier rotation for each y and x mode."""

from pathlib import Path
import numpy as np, pandas as pd, ctypes, sys, time
from scipy.linalg import expm
from scipy.stats import anderson_ksamp
import warnings

folder = Path(__file__).parent.resolve()
cpp = ctypes.CDLL(str(folder / "transfer.so")).run
D = np.ctypeslib.ndpointer(dtype="float64", flags="C_CONTIGUOUS")
cpp.argtypes = [D, D, D, D] + [ctypes.c_int] * 5 + [D]
cpp.restype = ctypes.c_double
energy = np.linspace(1.0, 10.0, 360)
couplings = np.array([1.0e-14, 1.0e-13, 5.0e-13, 1.0e-12])


def simulation(fields, ne, es=energy, gs=couplings):
    n, nz, _ = fields.shape
    out = np.empty((n, len(gs), len(es)))
    err = cpp(
        np.ascontiguousarray(fields, float),
        np.ascontiguousarray(ne, float),
        es,
        gs,
        n,
        nz,
        len(es),
        len(gs),
        len(ne),
        out,
    )
    assert (
        err < 1.0e-9
        and np.isfinite(out).all()
        and out.max() <= 0.500000001
        and out.min() >= 0
    ), err
    return out, err


def ref(field, ne, e, g):
    U = np.eye(3, dtype=complex)
    for (bx, by), nn in zip(field, ne):
        a, b = np.array([bx, by], float) * 1.95e-2 * 1.5637e26 * g * 1.0e-9
        eta = 1.0e-24 * (1.0 - 36.9**2 * nn) * 1.5637e26 / (1000 * e)
        U = expm(-1j * np.array([[0, 0, a], [0, 0, b], [a, b, -eta]])) @ U
    return (abs(U[2, :2]) ** 2).mean()


def sim1(i, mode="original", nt=25, es=energy):
    f = np.load(folder / "geometry" / f"{i}.npz")
    raw = f["raw"][:nt]
    ids = f["ids"][:nt]
    field = raw[:, :, :2] if mode == "flat" else raw[:, :, 2:4]
    ne = raw[:, :, 4].astype(float)
    freq = np.fft.rfft(field.astype(float), axis=1)
    rng = np.random.default_rng([731942, i, 100])
    phases = np.exp(2j * np.pi * rng.random((126, nt, 101)))
    phases[:, :, 0] = 1
    phases[:, :, -1] = rng.choice([-1.0, 1.0], size=(126, nt))
    phases[0] = 1.0
    f2 = np.fft.irfft(phases[:, :, :, None] * freq[None, :, :, :], axis=2)
    np.testing.assert_allclose(f2[0], field, rtol=1.0e-9, atol=1.0e-17)
    if i == 0:
        U = np.fft.rfft(f2, axis=2)
        np.testing.assert_allclose(
            U[:, :, :, 0] * U[:, :, :, 1].conj(),
            np.broadcast_to(freq[:, :, 0] * freq[:, :, 1].conj(), U.shape[:-1]),
            rtol=1.0e-8,
            atol=1.0e-21,
        )
        del U
    p, err = simulation(f2.reshape(-1, 200, 2), ne, es)
    return p.reshape(126, nt, len(couplings), len(es)), err, ids, field, ne


if __name__ == "__main__" and sys.argv[1] == "bench":
    t = time.monotonic()
    p, err, ids, b, n = sim1(0, nt=1)
    print("one", time.monotonic() - t, err, flush=True)
    for j, g in enumerate(couplings):
        for k in [0, 113, 359]:
            q = ref(b[0], n[0], energy[k], g)
            print(q, p[0, 0, j, k], flush=True)
            np.testing.assert_allclose(p[0, 0, j, k], q, rtol=2.0e-8, atol=1.0e-14)
