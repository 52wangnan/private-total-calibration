"""PTC for results that were not planned.  usage: run_unplanned.py out.npz study=survey rule=unstored share=.1
[general=0,.25] [factors=2] [reps=50] [seed=0] [each=1] [penalty=1]

Every result in turn is left out when the totals are chosen for the others, and is then computed with these
totals. general: weights of the general part, that is, of the totals of all recorded variables by block.
each=3: only every third result, starting with a different one in every replicate. penalty: multiple of the
variance of the noise that is used as penalty of the weights."""
import sys, time, warnings, numpy as np
import studies as st, methods
from choice import Choice
from leaving import probabilities
from methods import weigh, deviation
from ptc import noise_multiplier, complete, simple_error, limits
from run_main import options, DELTA
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", rule="unstored", share=.1, general="0,.25", factors="2",
        reps=50, seed=0, each=1, penalty=1.)
    methods.PENALTY = o["penalty"]
    s = st.LOAD[o["study"]]()
    n = s.n
    z = noise_multiplier(1., DELTA)
    prob = probabilities(s, o["rule"], o["share"])
    parts = [float(x) for x in o["general"].split(",")]
    fac = [float(x) for x in o["factors"].split(",")]
    Q = len(s.F)
    one = np.ones(n)
    E = np.full((o["reps"], len(parts)+1, Q, 3), np.nan)
    G = np.full((o["reps"], len(parts), Q, len(fac), 4), np.nan)
    K = np.full((o["reps"], len(parts)), np.nan)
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
        for j in range(Q):
            if (j+r) % o["each"]:
                continue
            f = s.F[j]
            e, p = f(full, one)
            E[r, 0, j] = e, simple_error(p, one), np.nan
            for i, g in enumerate(parts):
                a = C.best(np.delete(np.arange(Q), j), g)
                sg = deviation(a, z)
                W = weigh("PTC", a, I, stay, sg, seed, left)[0]
                e, p = f(left, W.w)
                E[r, 1+i, j] = complete(e, p, W.w, W.fit, sg)
                G[r, i, j] = [limits(e, p, W.w, W.fit, sg, L) for L in fac]
                K[r, i] = C.info["PTC"][0]
    np.savez(out, E=E, G=G, K=K, names=list(s.analyses), kinds=s.kinds, parts=parts, factors=fac,
        setting=str(o))
    d = np.abs(E[..., 0]-E[:, :1, :, 0])/E[:, :1, :, 1]
    v = np.sqrt(np.nanmean(d**2, 0))
    used = ~np.isnan(v[1])
    v = v[:, used]
    print(f"{s.name} {o} ({time.time()-t0:.0f}s)")
    for i, g in enumerate(parts):
        lo, hi, a, b = np.moveaxis(G[:, i, :, 0], -1, 0)
        e0, s0 = E[:, 0, :, 0], E[:, 0, :, 1]
        ok = ~np.isnan(e0)
        inn = ((lo-1.96*a <= e0+1e-4*s0) & (e0-1e-4*s0 <= hi+1.96*b))
        print(
            f"   general part {g}: mean {v[1+i].mean():.2f} largest {v[1+i].max():.2f} above 1 SE {(v[1+i] > 1).sum()}; range covers {inn[ok].mean():.3f}, half width of the interval {np.nanmean((hi-lo+1.96*(a+b))/2/s0):.2f}; totals {np.nanmean(K[:, i]):.0f}")
