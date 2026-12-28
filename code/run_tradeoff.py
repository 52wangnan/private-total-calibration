"""Theorem 1 in numbers: worst-case error for the mean of the original data when groups of k erased people
must be hidden.  usage: run_tradeoff.py out.npz

Two procedures per setting: the mean of the remaining records (exact erasure), with worst-case error
rho*gamma, and the centred total with Laplace noise scaled to groups of k erased people, with mean absolute
error k/(2 n eps). The second value is also simulated as a check."""
import sys, numpy as np
rho, gamma, eps = .1, .5, 1.
rng = np.random.default_rng(1)
out = []
L = np.abs(rng.laplace(size=400000)).mean()
for n in np.unique(np.round(np.logspace(2, 6, 17)).astype(int)):
    m = rho*n
    for nm, k in (("1", 1), ("10", 10), ("100", 100), ("all leavers", m)):
        if k > m:
            continue
        lo = max(min(rho*gamma, k/(n*eps))/20, rho*gamma*np.exp(-eps) if k >= 2*rho*gamma*n else 0)
        best = min(rho*gamma, k/(2*n*eps))
        out.append((n, k, nm, L*k/(2*eps)/n, rho*gamma, lo, best))
a = np.array([(x[0], x[1], x[3], x[4], x[5], x[6]) for x in out])
nm = np.array([x[2] for x in out])
np.savez(sys.argv[1], table=a, name=nm, rho=rho, gamma=gamma, eps=eps)
for g in ("1", "10", "100", "all leavers"):
    q = a[nm == g]
    print(g, " ".join(f"n={int(r[0])}: noise {r[2]:.2g}, attained {r[5]:.2g}, bound {r[4]:.2g}"
        for r in q[::4]))
