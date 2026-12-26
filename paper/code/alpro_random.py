"""Exact ALPro propagation against the bin-integrated first-order probability on randomly drawn sightlines.
Clusters 0, 1 and 2, ten TNG and ten Gaussian sightlines each (written by tests9.py), both masses, nine energies from 1 to 100 keV, for the constant phase and the plasma phase.
Input: alpro_random_input.npz (tng_i, gauss_i: B_y in G, ne_i in cm^-3; 200 cells of 2 kpc). Output: alpro_random.csv
Usage: python alpro_random.py PATH_TO_ALPRO alpro_random_input.npz alpro_random.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
import alpro
from alpro.models import unit

q = np.load(sys.argv[2]); EK = np.array([1, 2, 3, 5, 7, 10., 25., 50., 100.])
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
for h in range(3):
    for field in ('tng', 'gauss'):
        for j, B in enumerate(q[f'{field}_{h}'].astype(float)):
            for m in (1, 2):
                for plasma, n in ((0, empty), (1, q[f'ne_{h}'][j].astype(float))):
                    a, b = exact(B, n, m), first_order(B, n, m); rows += [(h, field, j, m, e, plasma, a[k], b[k]) for k, e in enumerate(EK)]
E = pd.DataFrame(rows, columns='halo field sightline m E plasma alpro first'.split()); E['err'] = abs(E['first'] / E.alpro - 1)
E.to_csv(sys.argv[3], index=False)
for p in (0, 1): t = E[E.plasma == p]; w = t.loc[t.err.idxmax()]; print('plasma' if p else 'constant', len(t), 'largest difference', t.err.max(), 'at P', w.alpro, '| P>1e-6:', t[t.alpro > 1e-6].err.max(), '| P>1e-5:', t[t.alpro > 1e-5].err.max())
