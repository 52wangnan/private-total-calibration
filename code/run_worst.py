"""Least favourable reasons: erasures that the totals of PTC cannot detect and that move a result as far as
the factor L allows. usage: run_worst.py out.npz study=survey factor=2 [share=.15] [reps=40] [seed=0] [each=1]
[first=0]

The totals are chosen once. Without unstored reasons, the odds of an erasure follow the model of PTC with the
expected totals of the 15% scenario. For every result (or every each-th one, starting with the number first),
the odds are then changed by factors between 1/factor and factor in such a way that all stored totals and the
remaining records keep their distribution, whereas the original result moves to the upper limit of its range
(Theorem 1). Original data are drawn from this changed population."""
import sys, time, warnings, numpy as np
import studies as st
from choice import Choice
from leaving import probabilities
from methods import weigh, deviation
from predict import limit_weights
from ptc import noise_multiplier, complete, limits, simple_error
from run_main import options, DELTA


def least_favourable(y, X, q, L, part=.05):
    """Changes x of the odds, times the probability to remain, with sum(x X) = 0 and -(1-1/L) q <= x <= (L-1)
    q for which sum(x y) is nearly as large as possible. They are the derivatives of a smoothed quantile
    regression of y on the columns of X at its minimum."""
    A, B = (L-1/L)/2, (L-1)**2/(2*L)
    solve = lambda v, u: np.linalg.solve((X*v[:, None]).T@X+1e-12*np.eye(X.shape[1])*v.sum(), X.T@u)
    r = y-X@solve(q, q*y)
    r = r-X@solve(q, q*r)
    scale = q@np.abs(r)/q.sum()
    if scale < 1e-7*(q@np.abs(y))/q.sum():
        return y*0., 0.
    for h in scale*np.array([1., .3, .1, part]):
        value = lambda r: q@(A*np.sqrt(r*r+h*h)+B*r)
        now = value(r)
        for _ in range(60):
            d = np.sqrt(r*r+h*h)
            g = q*(A*r/d+B)
            p = X@solve(q*A*h*h/d**3+1e-9*q, g)
            s = 1.
            slope = g@p
            if slope < 1e-14*abs(now):
                break
            while s > 1e-6 and value(r-s*p) > now-1e-4*s*slope:
                s /= 2
            r = r-s*p
            now = value(r)
    x = q*(A*r/np.sqrt(r*r+h*h)+B)
    return x, np.abs(X.T@x).max()/q.sum()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", factor=2., share=.15, reps=40, seed=0, each=1, first=0)
    s = st.LOAD[o["study"]]()
    n = s.n
    z = noise_multiplier(1., DELTA)
    L = o["factor"]
    C = Choice(s, (0, 77), n, z)
    a = C.best()
    sg = deviation(a, z)
    one = np.ones(n)
    t0 = time.time()
    k = np.flatnonzero(a.cell >= 0)
    X = np.c_[(a.cell[k][:, None] == np.arange(a.ncell))*1., a.G[k]]
    X = X[:, np.abs(X).sum(0) > 0]
    w = limit_weights(a, 1-probabilities(s, "strong", o["share"]), sg*sg)[0]
    keep = 1/w
    results = list(range(o["first"], len(s.F), o["each"]))
    T = np.full((o["reps"], len(results), 9), np.nan)
    shift = np.zeros((len(results), 3))
    for i, j in enumerate(results):
        f = s.F[j]
        e0, psi = f(s.R, one)
        mass = one
        for _ in range(2):
            x, miss = least_favourable(psi[k]/np.abs(psi[k]).max(), X, keep[k]*(w[k]-1), L)
            mass = one.copy()
            mass[k] += x
            e1, psi = f(s.R, mass)
        W = mass/keep
        shift[i] = (e1-e0)/simple_error(psi, one), miss, np.abs(mass@np.c_[np.ones(n), a.G]/n
            -np.c_[np.ones(n), a.G].mean(0)).max()
        for r in range(o["reps"]):
            rng = np.random.default_rng((o["seed"]+r, j, 5))
            I = rng.choice(n, n, p=mass/mass.sum())
            stay = rng.random(n) < 1/W[I]
            J = I[stay]
            left = st.take(s.R, J)
            e, p = f(st.take(s.R, I), one)
            se = simple_error(p, one)
            Y = weigh("PTC", a, I, stay, sg, (o["seed"]+r, j, 7), left)[0]
            e2, p = f(left, Y.w)
            c = complete(e2, p, Y.w, Y.fit, sg)
            lo, hi, sl, sh = limits(e2, p, Y.w, Y.fit, sg, L)
            T[r, i] = (c[0]-e)/se, c[2]/se, (lo-e)/se, (hi-e)/se, sl/se, sh/se, e, se, stay.mean()
    np.savez(out, T=T, shift=shift, results=results, names=np.array(list(s.analyses))[results],
        setting=str(o))
    d, sd, lo, hi, sl, sh = np.moveaxis(T[..., :6], -1, 0)
    print(
        f"{s.name} factor {L} ({time.time()-t0:.0f}s), remaining share {T[..., 8].mean():.3f}, violated totals {shift[:, 1:].max():.1e}")
    for i, j in enumerate(results):
        print(
            f"   {list(s.analyses)[j]:38s} shift of the original result {shift[i, 0]:5.2f} SE | deviation {d[:, i].mean():5.2f}, covered by the interval without a range {(np.abs(d[:, i]) <= 1.96*sd[:, i]+1e-4).mean():.2f}, with the range {((lo[:, i]-1.96*sl[:, i] <= 1e-4) & (hi[:, i]+1.96*sh[:, i] >= -1e-4)).mean():.3f}; upper limit minus original result {hi[:, i].mean():5.2f}, half width of the range {((hi-lo)[:, i]/2).mean():.2f}")
    print(
        f"   all results: covered without a range {(np.abs(d) <= 1.96*sd+1e-4).mean():.3f}, with the range {((lo-1.96*sl <= 1e-4) & (hi+1.96*sh >= -1e-4)).mean():.3f}, upper limit in standard errors: mean {(hi/sh)[:, shift[:, 0] > .01].mean():.2f} sd {(hi/sh)[:, shift[:, 0] > .01].std():.2f}")
