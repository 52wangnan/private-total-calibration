"""Check totals: test of the weights and lower bound of the factor L.  usage: run_strength.py out.npz
study=survey rule=unstored share=.1 [strength=1] [least=2] [penalty=1] [reps=50] [seed=0]

The unexpected reason and a quarter of the other recorded variables are left out of the list for which PTC
chooses its totals. Their totals by treatment and outcome are stored as check totals, so that the noise grows
from sqrt(2) to sqrt(3). With rule=strong, the severity is never left out, so that the stored totals contain
all reasons for erasure. The range of every result uses the larger of the bound and the factor least."""
import sys, time, warnings, numpy as np
import methods
import studies as st
from choice import Choice, by_block, centred, cut
from leaving import probabilities
from methods import weigh
from predict import limit_weights
from ptc import noise_multiplier, complete, simple_error, limits, check_test, strength
from run_main import options, DELTA
# LENGTH: greatest length of the check features in root mean squares
UNEXPECTED = dict(survey="skilled", rand="costly", ppi="male", albumin="male", eicu="female")
SEVERITY = dict(survey="rate_marriage", rand="disea", ppi="sofa", albumin="sofa", eicu="risk")
LENGTH = 2.


def check_features(C, left_out):
    """Features of the check totals: the variables that were left out, by block, centred within the cells,
    with a length of at most one."""
    H = centred(by_block(C.V[:, [c in left_out for c in C.recorded]], C.block, C.nblock), C.S, C.base.cell,
        C.base.ncell)
    return cut(H/(LENGTH*np.sqrt((H[C.S]**2).sum(1).mean())))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", rule="unstored", share=.1, strength=1., least=2., penalty=1.,
        reps=50, seed=0)
    methods.PENALTY = o["penalty"]
    s = st.LOAD[o["study"]]()
    n = s.n
    z = noise_multiplier(1., DELTA)*1.5**.5
    sg = z*2**.5
    prob = probabilities(s, o["rule"], o["share"], o["strength"])
    Q = len(s.F)
    one = np.ones(n)
    # T: P-value of the test, lower bound of L, does the unexpected reason determine it?, factor used,
    # largest, 99% and 90% quantile of the true factor, number of totals, of check totals
    E = np.full((o["reps"], 2, Q, 3), np.nan)
    G = np.full((o["reps"], Q, 4), np.nan)
    T = np.full((o["reps"], 9), np.nan)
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
        u = UNEXPECTED[o["study"]]
        rest = [c for c in C.recorded if c != u and (o["rule"] != "strong" or c != SEVERITY[o["study"]])]
        left_out = [u, *np.random.default_rng((o["seed"]+r, 78)).choice(rest, max(len(rest)//4, 1),
            replace=False)]
        a = C.best(without=left_out)
        W = weigh("PTC", a, I, stay, sg, seed, left)[0]
        H = check_features(C, left_out)
        M2 = np.bincount(I, minlength=n)@H+np.random.default_rng([*seed, 5]).normal(size=H.shape[1])*sg
        low, which = strength(H[J], M2, W.w, W.fit, sg)
        L = max(o["least"], min(low, 32.))
        T[r, :4] = check_test(H[J], M2, W.w, W.fit, sg)[2], low, which >= 0 and [c for c in C.recorded
            if c in left_out][which % len(left_out)] == u, L
        k = a.cell >= 0
        w = limit_weights(a, 1-prob, sg*sg)[0]
        q = np.maximum(w[k]-1, 1e-9)
        v = prob[k]/(1-prob[k])
        x = np.maximum(v/q, q/np.maximum(v, 1e-12))
        T[r, 4:] = x.max(), np.quantile(x, .99), np.quantile(x, .9), a.G.shape[1], H.shape[1]
        for j, f in enumerate(s.F):
            e, p = f(full, one)
            E[r, 0, j] = e, simple_error(p, one), np.nan
            e, p = f(left, W.w)
            E[r, 1, j] = complete(e, p, W.w, W.fit, sg)
            G[r, j] = limits(e, p, W.w, W.fit, sg, L)
    np.savez(out, E=E, G=G, T=T, names=list(s.analyses), kinds=s.kinds, setting=str(o))
    e0, s0 = E[:, 0, :, 0], E[:, 0, :, 1]
    dev = np.sqrt((((E[:, 1, :, 0]-e0)/s0)**2).mean(0))
    cov = (np.abs(E[:, 1, :, 0]-e0) <= 1.96*E[:, 1, :, 2]+1e-4*s0).mean(0)
    lo, hi, a, b = np.moveaxis(G, -1, 0)
    inn = ((lo-1.96*a <= e0+1e-4*s0) & (e0-1e-4*s0 <= hi+1.96*b)).mean(0)
    print(
        f"{s.name} {o['rule']} {o['share']} strength {o['strength']} ({time.time()-t0:.0f}s): {T[0, 7]:.0f} totals, {T[0, 8]:.0f} check totals; test rejects {(T[:, 0] < .05).mean():.2f}; lower bound of L: median {np.median(T[:, 1]):.2f}, largest {T[:, 1].max():.2f}, above one {(T[:, 1] > 1).mean():.2f}, from the unexpected reason {T[:, 2].mean():.2f}; true factor: largest {T[:, 4].mean():.2f}, 99% quantile {T[:, 5].mean():.2f}, 90% {T[:, 6].mean():.2f}\n   deviation mean {dev.mean():.2f} largest {dev.max():.2f}; interval covers {cov.mean():.3f} (lowest {cov.min():.2f}); range covers {inn.mean():.3f} (lowest {inn.min():.2f}), half width of the interval {((hi-lo+1.96*(a+b))/2/s0).mean():.2f}")
