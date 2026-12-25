from spectra import *

rankfn = ctypes.CDLL(str(folder / "transfer.so")).compare
rankfn.argtypes = [D, D, ctypes.c_int, ctypes.c_int, ctypes.c_int, D]
rankfn.restype = None


def stat(r, verify=False):
    ref = np.sort(r[1:21].ravel())
    q = np.sort(np.vstack((r[0], r[21:])), axis=1)
    ans = np.empty(106)
    rankfn(q, ref, len(q), q.shape[1], len(ref), ans)
    if verify:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            other = np.array(
                [anderson_ksamp([row, ref], midrank=False).statistic for row in q[:15]]
            )
            assert np.array_equal(other.argsort(), ans[:15].argsort())
            np.testing.assert_allclose(
                np.corrcoef(other, ans[:15])[0, 1], 1.0, atol=1.0e-10
            )
    pv = (1 + (ans[1:101, None] >= ans[[0, 101, 102, 103, 104, 105]]).sum(0)) / 101.0
    return pv, ans


def task(i):
    dst = folder / "mock" / f"{i}.csv"
    if dst.exists():
        return
    start = time.monotonic()
    p, err, ids, b, n = sim1(i)
    print("transfer", i, round(time.monotonic() - start, 1), err, flush=True)
    x = np.log(energy)
    x -= x.mean()
    # F(E) = E^-1.8(1-P). The E^-1.8 part is in the fitted design space.
    y = np.log1p(-p)
    slope = np.einsum("ijkl,l->ijk", y, x) / np.dot(x, x)
    r = np.expm1(y - y.mean(3, keepdims=True) - x * slope[:, :, :, None])
    assert np.isfinite(r).all()
    rms = (r**2).mean(-1) ** 0.5
    rows = []
    for j, g in enumerate(couplings):
        for s, a in enumerate(ids):
            pv, ad = stat(r[:, s, j], i == 0 and s == 0)
            rows.append(
                dict(
                    halo=i,
                    sightline=int(a),
                    coupling=g,
                    p=pv[0],
                    test=int(pv[0] <= 0.05),
                    held=int((pv[1:] <= 0.05).sum()),
                    rms=rms[0, s, j],
                    ref_rms=np.median(rms[1:21, s, j]),
                    maxP=p[0, s, j].max(),
                    ad=ad[0],
                    error=err,
                    **{f"hold{k}": p0 for k, p0 in enumerate(pv[1:])},
                )
            )
    if i == 0:
        np.savez(
            folder / "mock" / "example.npz",
            p=p[[0, 1], 0],
            r=r[[0, 1], 0],
            energy=energy,
            g=couplings,
        )
    pd.DataFrame(rows).to_csv(dst, index=False)
    print("done", i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    for i in range(int(sys.argv[1]), 100, int(sys.argv[2])):
        while not (folder / "geometry" / f"{i}.npz").exists():
            time.sleep(2)
        task(i)
