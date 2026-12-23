"""Spectral comparison on extreme rays, matched ordinary rays, and endpoint-selected controls."""

from pathlib import Path
import numpy as np, pandas as pd, sys, time
from mocktest import stat
from spectra import couplings, energy, simulation
from longtest import weights, G_CONST


def rotations(rng, n):
    p = np.exp(2j * np.pi * rng.random((n, 101)))
    p[:, 0] = 1.0
    p[:, -1] = rng.choice([-1.0, 1.0], size=n)
    return p


def proposal(v, mean, rng, conditional=False, limit=250000):
    field = v[:, :2].astype(float)
    freq = np.fft.rfft(field, axis=0)
    phase = weights(v[None, :, 2])[0]
    u = np.fft.fft(phase) / len(phase)
    positive = u[(-np.arange(101)) % 200, None] * freq
    negative = np.zeros_like(positive)
    negative[1:100] = u[1:100, None] * np.conjugate(freq[1:100])
    # Negative frequencies 1..99, without duplicating DC or Nyquist.
    p0 = np.ones(101, dtype=complex)
    np.testing.assert_allclose(
        p0 @ positive + p0.conj() @ negative, phase @ field, rtol=1.0e-9, atol=1.0e-17
    )
    count = 0
    selected = []
    nsel = 0
    while nsel < 125 and count < limit:
        n = min(512 if count < 2048 else 4096, limit - count) if conditional else 125
        p = rotations(rng, n)
        a = p @ positive + p.conj() @ negative
        ratios = (abs(a) ** 2).mean(1) * G_CONST / mean
        take = np.flatnonzero(ratios > 10) if conditional else np.arange(n)
        if nsel + len(take) >= 125:
            count += int(take[124 - nsel]) + 1
        else:
            count += n
        nsel += len(take)
        if len(take):
            selected.append(p[take])
    if nsel < 125:
        return None, count, nsel
    b = np.fft.irfft(
        np.vstack([p0, np.vstack(selected)[:125]])[:, :, None] * freq[None, :, :],
        axis=1,
    )
    np.testing.assert_allclose(b[0], field, atol=1.0e-15)
    direct = (abs(np.einsum("ijk,j->ik", b, phase)) ** 2).mean(1) * G_CONST / mean
    selected_phases = np.vstack(selected)[:125]
    eval_freq = selected_phases @ positive + selected_phases.conj() @ negative
    np.testing.assert_allclose(
        direct[1:],
        (abs(eval_freq) ** 2).mean(1) * G_CONST / mean,
        atol=1.0e-10,
        rtol=1.0e-8,
    )
    if conditional:
        assert np.min(direct) > 10
    return b, count, 125


def one(i, conditional):
    tag = "selected" if conditional else "ordinary"
    folder = Path("target_results")
    folder.mkdir(exist_ok=True)
    dest = folder / f"{tag}_{i}.csv"
    if dest.exists():
        return
    start = time.monotonic()
    f = np.load(f"long_profiles/tail{i}.npz")
    batches = []
    ids = []
    ntry = []
    notes = []
    for j, s in enumerate(f["idx"]):
        if conditional and f["ratio"][j] <= 10:
            continue
        rng = np.random.default_rng([738143, i, int(s), int(conditional)])
        z, attempts, accepted = proposal(f["v"][j], float(f["mean"]), rng, conditional)
        if z is None:
            notes.append([i, int(s), attempts, accepted])
            continue
        batches.append(z)
        ids.append(j)
        ntry.append(attempts)
    if notes:
        pd.DataFrame(notes, columns="halo sightline attempts accepted".split()).to_csv(
            folder / f"skipped_{i}.csv", index=False
        )
    if not ids:
        print("Empty", i)
        return
    n = len(ids)
    ne = f["v"][ids, :, 2].astype(float)
    profiles = np.stack(batches, axis=1)
    P, err = simulation(profiles.reshape(-1, 200, 2), ne)
    P = P.reshape(126, n, len(couplings), len(energy))
    x = np.log(energy)
    x -= x.mean()
    y = np.log1p(-P)
    slope = np.einsum("ijkl,l->ijk", y, x) / np.dot(x, x)
    r = np.expm1(y - y.mean(3, keepdims=True) - x * slope[:, :, :, None])
    rms = (r**2).mean(-1) ** 0.5
    rows = []
    for k, g in enumerate(couplings):
        for b, j in enumerate(ids):
            pv, ad = stat(r[:, b, k], b == 0 and i == 4)
            rows.append(
                dict(
                    halo=i,
                    sightline=int(f["idx"][j]),
                    pair=int(j % (len(f["idx"]) // 2)),
                    ring=int(f["ring"][j]),
                    x10=float(f["ratio"][j]),
                    tail=int(f["ratio"][j] > 10),
                    selection=int(conditional),
                    attempts=ntry[b],
                    coupling=g,
                    p=pv[0],
                    test=int(pv[0] <= 0.05),
                    held=int((pv[1:] <= 0.05).sum()),
                    rms=rms[0, b, k],
                    ref_rms=np.median(rms[1:21, b, k]),
                    maxP=P[0, b, k].max(),
                    P10=P[0, b, k, -1],
                    ad=ad[0],
                    error=err,
                    **{f"hold{a}": p0 for a, p0 in enumerate(pv[1:])},
                )
            )
    pd.DataFrame(rows).to_csv(dest, index=False)
    print(
        i, tag, n, max(ntry), len(notes), round(time.monotonic() - start, 1), flush=True
    )


if __name__ == "__main__":
    for flag in [False, True]:
        for i in sorted(pd.read_csv("tail_ids.csv").halo.unique())[
            int(sys.argv[1]) :: int(sys.argv[2])
        ]:
            one(i, flag)
