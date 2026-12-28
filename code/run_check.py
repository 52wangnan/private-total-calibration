"""Test of the weights with check totals, which are then added to the weights.  usage: run_check.py out.npz
study=survey rule=unstored share=.1 [strength=1] [reps=100] [seed=0]

The totals of one variable u per block are stored in addition, but only to check the weights: one record then
touches a count, a covariate total and a check total, and the noise grows by the factor sqrt(3/2). If the
weights do not reproduce the check totals, u is added to the calibration (addition of the check totals). The
logit of erasure without its constant is multiplied by strength."""
import sys, time, numpy as np
import studies as st
from leaving import probabilities
from ptc import noise_multiplier, calibrate, complete, simple_error, check_test, Totals
from run_main import options
from methods import storage, store, home, test_leaving
METHODS = ("original cohort", "remaining records", "PTC", "PTC after repair")
if __name__ == "__main__":
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", rule="unstored", share=.1, strength=1., reps=100, seed=0)
    s = st.LOAD[o["study"]]()
    sg = noise_multiplier(1., 1e-6)*3**.5
    prob = probabilities(s, o["rule"], o["share"], o["strength"])
    names = list(s.analyses)
    u = s.R["u"]
    truth = np.array([f(s.R, np.ones(s.n))[0] for f in s.F])
    E = np.full((o["reps"], len(METHODS), len(s.F), 3), np.nan)
    P = np.zeros((o["reps"], 3))
    t0 = time.time()
    q = s.G.shape[1]
    a = storage("PTC", s)
    more = a._replace(G=np.c_[s.G, u])
    B = home(a)
    for r in range(o["reps"]):
        rng = np.random.default_rng([o["seed"]+r, 29])
        I = rng.integers(0, s.n, s.n)
        J = I[rng.random(s.n) >= prob[I]]
        T = store(more, I, sg, rng)
        M = Totals(T.count, T.total[:, :q])
        here = np.flatnonzero(a.cell[J] >= 0)
        K = J[here]
        c, b = a.cell[K], a.block[K]
        w, fit = calibrate(c, b, a.G[K], M, sg, B)
        w2, fit2 = calibrate(c, b, more.G[K], T, sg, B)
        F2 = np.zeros((len(K), a.nblock))
        F2[np.arange(len(K)), b] = u[K]
        P[r] = test_leaving(a, J, M, sg)[2], check_test(F2, T.total[:, q], w, fit, sg,
            np.arange(a.nblock))[2], test_leaving(more, J, T, sg)[2]
        v, v2 = np.ones(len(J)), np.ones(len(J))
        v[here], v2[here] = w, w2
        # positions among all remaining records
        for f in fit+fit2:
            f.k = here[f.k]
        W = ((st.take(s.R, I), np.ones(s.n), None), (st.take(s.R, J), np.ones(len(J)), None),
            (st.take(s.R, J), v, fit), (st.take(s.R, J), v2, fit2))
        for i, (R, x, ft) in enumerate(W):
            for j, f in enumerate(s.F):
                e, psi = f(R, x)
                E[r, i, j] = (complete(e, psi, x, ft, sg) if ft is not None
                    else (e, simple_error(psi, x), np.nan))
    use = np.isin(names, s.uses)
    np.savez(out, E=E, truth=truth, p=P, names=names, kinds=s.kinds, uses=use, methods=METHODS,
        setting=str(o))
    rm = np.sqrt(((E[..., 0]-truth)**2).mean(0))
    rel = rm/rm[0]
    cov = (np.abs(E[..., 0]-truth) < 1.96*E[..., 1]).mean(0)
    print(
        f"{s.name} {o}: leaving test rejects {(P[:, 0] < .05).mean():.3f}, check totals reject {(P[:, 1] < .05).mean():.3f} ({time.time()-t0:.0f}s)")
    for lab, k in (("analyses with u", use), ("other analyses", ~use)):
        print("  ", lab, " | ".join(f"{m} {np.exp(np.log(rel[i, k]).mean()):.2f} cover {cov[i, k].mean():.2f}"
            for i, m in enumerate(METHODS)))
