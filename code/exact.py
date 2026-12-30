"""Smallest value of the criterion of Theorem 2 for the planned results if their contributions were known.
usage: exact.py out.json study [study ...]

All records serve as the pilot sample, and no person is added. The minimum F of the convex problem is found
with ellipsoid(). lower_bound() certifies it: for every function h(z) with the mean zero in every cell, every
positive function nu(z) and lam I >= E[h h'/nu], the smallest value is at least 2 E[h'y]-E|h|^2-E[nu], which
is maximised over the scale of h and nu. Directions with less than 1/10,000 of the largest variance count as
unexplained in the value and are left out in the lower bound."""
import json, sys, time, numpy as np
from choice import project, ellipsoid, influence, centred, budget, smallest
from ptc import sums


def lower_bound(y, cell, ncell, lam, B, a):
    """Lower bound for the minimum of the problem of ellipsoid() with extra = 0, from the residuals h and the
    multipliers nu of the projections."""
    m = len(y)
    l, V = np.linalg.eigh(B@B.T)
    l = np.maximum(l, l[-1]*1e-14+1e-300)
    Z = (y-a[cell])@V
    X, nu = project(Z, l)
    k = np.flatnonzero(nu > 0)
    h, nu, c = (Z-X)[k], nu[k], cell[k]
    size = np.maximum(np.bincount(c, nu, ncell), 1e-300)
    h -= nu[:, None]*(sums(c, np.ones(len(k)), h, ncell)/size[:, None])[c]
    top = np.linalg.eigvalsh((h/nu[:, None]).T@h/m)[-1]
    return (h*(y@V)[k]).sum()**2/m/((h*h).sum()+nu.sum()*top/lam)


if __name__ == "__main__":
    import studies as st
    from methods import storage
    from ptc import noise_multiplier
    from run_main import DELTA
    out = {}
    for name in sys.argv[2:]:
        t0 = time.time()
        s = st.LOAD[name]()
        sg = noise_multiplier(1., DELTA)*2**.5
        S = np.arange(s.n)
        F0 = influence(s, S)
        base = storage("counts only", s, False)
        home = np.where(base.cell >= 0, base.cell, base.ncell)
        Y = centred(F0/np.sqrt((F0**2).mean(0)), S, base.cell, base.ncell)
        k2, lam = budget(s.n, sg, .1, 2.)
        l, U = np.linalg.eigh(Y.T@Y/s.n)
        l, U = l[::-1], U[:, ::-1]
        k = l > l[0]*1e-9
        l, U = l[k], U[:, k]
        q = int((l > l[0]*1e-4).sum())
        y = Y@U[:, :q]
        rest = l[q:].sum()
        v, B, a = ellipsoid(y, home, base.ncell+1, lam, 0., 2000, 1e-13)
        low = lower_bound(y, home, base.ncell+1, lam, B, a)
        e = np.linalg.eigvalsh(B@B.T)
        unit = s.n*k2/Y.shape[1]
        out[name] = dict(value=float(np.sqrt(unit*(v+rest))), lower=float(np.sqrt(unit*(low+rest))),
            relaxed=[float(x) for x in smallest(F0, base.cell, base.ncell, s.n, sg)],
            features=int((e > e[-1]*1e-7).sum()), directions=q, positive=len(l))
        print(name, out[name], f"{time.time()-t0:.0f}s", flush=True)
        json.dump(out, open(sys.argv[1], "w"), indent=1)
