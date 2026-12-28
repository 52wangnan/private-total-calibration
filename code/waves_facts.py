"""Two facts about the ten rounds of run_waves.py under the 15% scenario.  usage: waves_facts.py out.json
[reps=100]

bias: error of PTC in standard errors of the original result if there is neither noise nor sampling error.
Every record of the data set counts with its true probability of remaining after ten rounds, so that the error
comes from the form of the weights alone. whole: the same if all erasures together follow the scenario. few:
number of replicates in which a block keeps no more records than features after 2, 4, 6, 8 and 10 rounds, so
that a condition of Theorem 3(a) is not met; lost: number of replicates in which a cell keeps no record. The
draws are those of run_waves.py."""
import json, sys, numpy as np
import studies as st
from leaving import probabilities, in_waves
from methods import storage
from ptc import simple_error
from run_main import options


def exact_weights(a, stay):
    """Weights exp(cell + block'covariates) with which the records, counted with their probability of
    remaining, reproduce all totals of the data set."""
    w = np.ones(len(stay))
    for b in range(a.nblock):
        i = np.flatnonzero((a.cell >= 0) & (a.block == b))
        c = np.unique(a.cell[i], return_inverse=True)[1]
        G = a.G[i]
        G = G[:, G.std(0) > 1e-9]
        N = np.bincount(c)*1.
        goal = G.sum(0)
        l = np.zeros(G.shape[1])

        def weighted(l):
            e = stay[i]*np.exp(G@l-(G@l).max(initial=-np.inf))
            return e*(N/np.bincount(c, weights=e))[c]

        for _ in range(200):
            q = weighted(l)
            gap = goal-G.T@q
            if np.abs(gap).max(initial=0.) < 1e-7*len(i):
                break
            D = G-(np.stack([np.bincount(c, weights=q*g) for g in G.T], 1)/N[:, None])[c]
            step = np.linalg.solve((D*q[:, None]).T@D+1e-10*len(i)*np.eye(len(l)), gap)
            t = 1.
            while np.abs(goal-G.T@weighted(l+t*step)).sum() > np.abs(gap).sum() and t > 1e-6:
                t /= 2
            l = l+t*step
        w[i] = weighted(l)/stay[i]
    return w


if __name__ == "__main__":
    o = options(sys.argv[2:], reps=100)
    D = {}
    for k in ("survey", "rand", "ppi", "albumin", "eicu"):
        s = st.LOAD[k]()
        a = storage("PTC", s)
        one = np.ones(s.n)
        T = [f(s.R, one) for f in s.F]
        se = np.array([simple_error(psi, one) for _, psi in T])
        Q = in_waves(s, "strong", .03, 10)[::2]
        D[k] = dict(names=list(s.analyses), kinds=s.kinds.tolist())
        few, lost = np.zeros(5, int), np.zeros(5, int)
        for name, q in (("bias", Q[-1]), ("whole", probabilities(s, "strong", .3))):
            v = (1-q)*exact_weights(a, 1-q)
            D[k][name] = [float((f(s.R, v)[0]-e)/x) for f, (e, _), x in zip(s.F, T, se)]
        for r in range(o["reps"]):
            rng = np.random.default_rng((r, 17))
            I = rng.integers(0, s.n, s.n)
            U = rng.random(s.n)
            for j in range(5):
                J = I[U >= Q[j+1][I]]
                J = J[a.cell[J] >= 0]
                n = np.bincount(a.cell[J], minlength=a.ncell)
                m = np.bincount(a.block[J], minlength=a.nblock)
                home = np.zeros(a.ncell, int)
                home[a.cell[a.cell >= 0]] = a.block[a.cell >= 0]
                few[j] += (m <= np.bincount(home[n > 0], minlength=a.nblock)+a.G.shape[1]).any()
                lost[j] += (n == 0).any()
        D[k].update(reps=o["reps"], few=few.tolist(), lost=lost.tolist())
        print(k, "largest bias", max(D[k]["bias"], key=abs),
            D[k]["names"][int(np.argmax(np.abs(D[k]["bias"])))], "| as a whole", max(D[k]["whole"], key=abs),
            "| too few records", few, "| lost cells", lost, flush=True)
    json.dump(D, open(sys.argv[1], "w"), indent=1)
