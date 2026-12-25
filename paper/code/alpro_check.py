"""Exact ALPro propagation against the bin-integrated first-order probability on the most extreme sightlines.
Input: extreme_sightlines.npz (F: B_y in G, ne in cm^-3, halo, index; 200 cells of 2 kpc). Output: alpro_extreme.csv
Usage: python alpro_check.py PATH_TO_ALPRO extreme_sightlines.npz alpro_extreme.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
import alpro
from alpro.models import unit

q = np.load(sys.argv[2]); F = q['F'].astype(float); ne = q['ne'].astype(float); halo = q['halo']; index = q['index']
EK = np.array([1, 2, 3, 5, 7, 10.])
kpc = unit.kpc * unit.unit_length_natural; gauss = unit.unit_gauss_natural
s = alpro.Survival('custom'); s.cmb_qed_term = False; s.initialise_domain()
D = s.domain; D.deltaL = np.full(200, 2.)

def exact(B, n, m, g=1e-14):
    s.set_params(g * 1e-9, m * 1e-12); D.B = np.abs(B); D.phi = np.where(B < 0, np.pi, 0.); D.ne = n
    return s.propagate(D, EK * 1e3, pol='y')[0].copy()

def first_order(B, n, m, g=1e-14):
    eta = ((m * 1e-12)**2 - alpro.models.omega_p(n)[:, None]**2) / (2e3 * EK) * kpc * 2.
    phase = np.cumsum(eta, 0) - .5 * eta
    A = (B[:, None] * np.exp(-1j * phase) * np.sinc(.5 * eta / np.pi)).sum(0) * 2. * kpc * gauss
    return (g * 1e-9 / 2)**2 * np.abs(A)**2

rows = []; empty = np.full(200, 1e-20)
for j in range(len(F)):
    for m in (1, 2):
        for plasma, n in ((0, empty), (1, ne[j])):
            a, b = exact(F[j], n, m), first_order(F[j], n, m)
            rows += [(halo[j], index[j], m, e, plasma, a[k], b[k]) for k, e in enumerate((1, 2, 3, 5, 7, 10))]
E = pd.DataFrame(rows, columns='halo index m E plasma alpro first'.split()); E['err'] = abs(E['first'] / E.alpro - 1)
E.to_csv(sys.argv[3], index=False)
