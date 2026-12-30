"""Interval of an existing method for the same totals: partial identification with bounded weights (Aronow and
Lee 2013) and known totals of the population (Tudball et al. 2023). usage: run_box.py out.npz study=survey
rule=strong share=.15 [reps=10] [seed=0] [each=1] [first=0]

The odds of an erasure may differ from their mean by at most a given factor for every person, and the weighted
totals must agree with the stored ones up to a tolerance that covers the random selection and the noise with a
probability of 97.5% for all totals together. Two factors are used: the smallest power of the square root of
two for which weights that agree with the totals exist (the narrowest interval that the method can give), and
the factor that contains the odds of 99% of the people (the factor that its assumption needs). The interval
joins the smallest and the largest weighted result, each with the quantile of 98.75%. The data, the totals and
the noise are those of PTC in run_totals.py for the same seeds, and the range of PTC is computed for the
factors 1, 1.5, 2, 3 and 4."""
import sys, time, warnings, numpy as np
import studies as st
from choice import Choice
from leaving import probabilities
from methods import store, adjust, stream, deviation
from predict import limit_weights
from ptc import noise_multiplier, complete, limits, simple_error, gram
from run_main import options, DELTA
from scipy.stats import norm
OURS = (1., 1.5, 2., 3., 4.)


def largest(y, X, lo, hi, goal, tol, steps=(1., .3, .1, .03, .01, .003)):
    """Largest value of sum(v y) for lo <= v <= hi and |X'v - goal| <= tol, from the smoothed dual problem and
    Newton steps. Returns an upper bound of this value (every a gives one), the numbers v, and the largest
    violation of a tolerance in multiples of it. The value is -inf if no v agrees with the totals."""
    A, B = (hi-lo)/2, (hi+lo)/2
    size = np.sqrt((X*X).mean(0))
    size = np.where(size > 0, size, 1.)
    X = X/size
    goal, tol = goal/size, tol/size
    least = np.minimum(y*lo, y*hi).sum()
    a = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y-X@a
    scale = np.abs(r).mean()+1e-12*np.abs(y).max()
    long = np.abs(a).mean()+1e-12
    for h in steps:
        h, k = h*scale, h*long
        value = lambda a, r: a@goal+tol@np.sqrt(a*a+k*k)+(A*np.sqrt(r*r+h*h)+B*r).sum()
        now = value(a, r)
        for _ in range(60):
            d, e = np.sqrt(r*r+h*h), np.sqrt(a*a+k*k)
            v = A*r/d+B
            g = goal+tol*a/e-X.T@v
            H = gram(X, A*(h*h/d**3+.3/d))
            H.flat[::len(H)+1] += tol*(k*k/e**3+.3/e)+1e-12
            p = np.linalg.solve(H, g)
            slope = g@p
            s = 1.
            Xp = X@p
            if slope < 1e-7*scale*(hi*len(y)):
                break
            while s > 1e-8 and value(a-s*p, r+s*Xp) > now-1e-4*s*slope:
                s /= 2
            a, r = a-s*p, r+s*Xp
            now = value(a, r)
            if a@goal+tol@np.abs(a)+np.where(r > 0, hi*r, lo*r).sum() < least:
                return -np.inf, None, np.inf
    v = A*r/np.sqrt(r*r+h*h)+B
    return a@goal+tol@np.abs(a)+np.where(r > 0, hi*r, lo*r).sum(), v, (np.abs(X.T@v-goal)/tol).max()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", rule="strong", share=.15, reps=10, seed=0, each=1, first=0)
    s = st.LOAD[o["study"]]()
    n = s.n
    z = noise_multiplier(1., DELTA)
    prob = probabilities(s, o["rule"], o["share"])
    one = np.ones(n)
    R = list(range(o["first"], len(s.F), o["each"]))
    # T: true factors of the odds, against their mean and against the weights of PTC (largest, 99% quantile),
    # mean odds, share
    B = np.full((o["reps"], len(R), 2, 5), np.nan)
    used = np.full((o["reps"], 2), np.nan)
    G = np.full((o["reps"], len(R), len(OURS), 4), np.nan)
    E = np.full((o["reps"], len(R), 3), np.nan)
    T = np.full((o["reps"], 6), np.nan)
    t0 = time.time()
    for r in range(o["reps"]):
        seed = (o["seed"]+r, 7)
        rng = np.random.default_rng(seed)
        I = rng.integers(0, n, n)
        stay = rng.random(n) >= prob[I]
        J = I[stay]
        left = st.take(s.R, J)
        full = st.take(s.R, I)
        C = Choice(s, (o["seed"]+r, 77), n, z)
        a = C.best()
        sg = deviation(a, z)
        M = store(a, I, sg, stream("PTC", *seed))
        w, fit = adjust(a, M, J, sg)
        N = w.sum()
        k = np.flatnonzero(a.cell[J] >= 0)
        X = np.c_[(a.cell[J][k][:, None] == np.arange(a.ncell))*1., a.G[J][k]]
        goal = np.r_[M.count, M.total.ravel()]-X.sum(0)
        odds = max(goal[:a.ncell].sum(), 1.)/len(k)
        q = X.shape[1]
        tol = norm.isf(.0125/q)*np.sqrt(sg*sg+odds*(1+odds)*(X*X).sum(0))
        alive = a.cell >= 0
        v = prob[alive]/(1-prob[alive])
        x = np.maximum(v/odds, odds/np.maximum(v, 1e-12))
        u = np.maximum(limit_weights(a, 1-prob, sg*sg)[0][alive]-1, 1e-9)
        y = np.maximum(v/u, u/np.maximum(v, 1e-12))
        T[r] = x.max(), np.quantile(x, .99), y.max(), np.quantile(y, .99), odds, 1-stay.mean()
        test = s.F[4](left, w)[1][k]
        test = test/np.abs(test).max()
        L = 2**.5
        while largest(test, X, odds/L, odds*L, goal, tol, (1., .1))[1] is None:
            L *= 2**.5
        used[r] = L, max(L, T[r, 1])
        for i, j in enumerate(R):
            f = s.F[j]
            e, p = f(full, one)
            se = simple_error(p, one)
            E[r, i, :2] = e, se
            e, p = f(left, w)
            E[r, i, 2] = complete(e, p, w, fit, sg)[0]
            for l, L in enumerate(OURS):
                G[r, i, l] = limits(e, p, w, fit, sg, L)
            y = p-(w@p)/N
            big = np.abs(y[k]).max()
            for l, L in enumerate(used[r]):
                for h, sign in enumerate((-1., 1.)):
                    top, v, miss = largest(sign*y[k]/big, X, odds/L, odds*L, goal, tol)
                    # no weights within the factor agree with the totals
                    if v is None:
                        continue
                    # value of the weights W; last: relative violation of a tolerance, or distance to the
                    # upper bound in standard errors
                    W = np.ones(len(J))
                    W[k] += v
                    m = (W@y)/W.sum()
                    B[r, i, l, h] = e+m
                    B[r, i, l, 2+h] = np.sqrt(((W*(W-1))*(y-m)**2).sum())/W.sum()
                    B[r, i, l, 4] = np.nanmax([B[r, i, l, 4], miss-1,
                        (y.sum()*sign+top*big-W@y*sign)/W.sum()/se])
    np.savez(out, B=B, G=G, E=E, T=T, factors=used, ours=OURS, results=R, names=np.array(list(s.analyses))[R],
        setting=str(o))
    e0, se = E[..., 0], E[..., 1]
    z2 = norm.isf(.0125)
    print(
        f"{s.name} {o['rule']} ({time.time()-t0:.0f}s): true factor of the odds against their mean: largest {T[:, 0].mean():.1f}, 99% quantile {T[:, 1].mean():.1f}; against the weights of PTC: {T[:, 2].mean():.1f}, {T[:, 3].mean():.1f}")
    for l, x in enumerate(("smallest possible factor", "factor for 99% of the people")):
        lo, hi, a, b = np.moveaxis(B[:, :, l, :4], -1, 0)
        there = ~np.isnan(lo+hi)
        inn = there & (lo-z2*a <= e0) & (e0 <= hi+z2*b)
        print(
            f"   bounded weights, {x} (mean {used[:, l].mean():.1f}): weights exist {there.mean():.2f}, original result covered {inn.mean():.3f}, half width of the range {np.nanmean((hi-lo)/2/se):.2f}, of the interval {np.nanmean((hi-lo+z2*(a+b))/2/se):.2f}; accuracy {np.nanmax(B[:, :, l, 4]) if there.any() else np.nan:.3f}")
    for l, L in enumerate(OURS):
        lo, hi, a, b = np.moveaxis(G[:, :, l], -1, 0)
        inn = (lo-1.96*a <= e0+1e-4*se) & (e0-1e-4*se <= hi+1.96*b)
        print(
            f"   PTC, factor {L:4.1f}: original result covered {inn.mean():.3f}, half width of the range {((hi-lo)/2/se).mean():.2f}, of the interval {((hi-lo+1.96*(a+b))/2/se).mean():.2f}")
