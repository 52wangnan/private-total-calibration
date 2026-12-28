"""Facts about the data sets that the text and the tables quote.  usage: facts.py out.json

Cells, blocks and stored numbers are those of PTC. In the ICU data sets they cover the survivors, because the
others cannot request erasure."""
import sys, json, numpy as np
import studies as st
from leaving import probabilities
from methods import storage, weigh, deviation
from predict import limit_weights
from ptc import noise_multiplier, complete
SCENARIOS = (("moderate", "moderate", .05, 1.), ("strong", "strong", .15, 1.),
    ("stronger", "strong", .15, 1.5))


def missing_term(s, cohorts=4):
    """The standard error of PTC leaves out a cross term that the ridge penalty makes positive. By which share
    would the standard error of an analysis that needs the remaining records grow with it?   Average over the
    replicates in the 15% scenario, largest value of the analyses."""
    a = storage("PTC", s)
    sg = deviation(a, 1., noise_multiplier(1., 1e-6))
    prob = probabilities(s, "strong", .15)
    Q = []
    for r in range(cohorts):
        rng = np.random.default_rng((r, 7))
        I = rng.integers(0, s.n, s.n)
        stay = rng.random(s.n) >= prob[I]
        W = weigh("PTC", a, I, stay, sg, (r, 7), st.take(s.R, I[stay]))[0]
        N = W.w.sum()
        Q.append([])
        for j in np.flatnonzero(s.kinds == "unplanned"):
            e, psi = s.F[j](W.R, W.w)
            se, distance = complete(e, psi, W.w, W.fit, W.sigma)[1:]
            d = psi-(W.w@psi)/N
            Q[-1].append(np.sqrt(W.w@(d*d)/N**2+distance**2)/se-1)
    return float(np.mean(Q, 0).max())


def first_factor(s):
    """First factor of the bound in Theorem 3(b), the root mean square of s w* - 1 over the people who can
    request erasure, for both scenarios and for the 15% scenario with 1.5 times the strength of the
    influences; for comparison with equal weights instead of w*."""
    a = storage("PTC", s)
    can = s.R["alive"] > .5
    D = {}
    for name, rule, q, strength in SCENARIOS:
        stay = 1-probabilities(s, rule, q, strength)
        w = limit_weights(a, stay, 1e-6)[0]
        D[name] = dict(weights=float(np.sqrt(((stay*w-1)[can]**2).mean())),
            without=float(np.sqrt(((stay/stay[can].mean()-1)[can]**2).mean())))
    return D


if __name__ == "__main__":
    D = {}
    for k in st.LOAD:
        s = st.LOAD[k]()
        one = np.ones(s.n)
        p6 = storage("PTC", s)
        can = np.flatnonzero(p6.cell >= 0)
        N = np.bincount(p6.cell[can])
        rows = []
        o, t, a = s.R["o"] > .5, s.R["t"] > .5, s.R["alive"] > .5
        for (nm, (kind, f))in s.analyses.items():
            e, p = f(s.R, one)[:2]
            rows.append((nm, kind, float(e), float(np.sqrt((p**2).mean()/s.n))))
        leave = {}
        for name, rule, q, strength in SCENARIOS:
            p = probabilities(s, rule, q, strength)
            leave[name] = dict(all=p.mean(), living=p[a].mean(), both=p[o & t].mean(),
                others=p[a & ~(o & t)].mean(), largest=p.max(), outcome=p[o].mean(),
                no_outcome=p[a & ~o].mean())
        # share of the influence function that the stored features explain among the people who can request
        # erasure
        X = s.R["X"]
        fit = []
        for f in s.F:
            psi = f(s.R, one)[1]
            psi = psi-psi[can].mean()
            r = psi.copy()
            for b in range(p6.nblock):
                i = np.flatnonzero(p6.block == b)
                c = np.unique(p6.cell[i])
                A = np.concatenate([(p6.cell[i][:, None] == c[None, :])*1., s.G[i]], 1)
                r[i] = psi[i]-A@np.linalg.lstsq(A, psi[i], rcond=None)[0]
            # 1: the people who can request erasure all have the same influence value
            total = psi[can]@psi[can]
            fit.append(float(1-(r[can]@r[can])/total) if total > 1e-9*len(can) else 1.)
        D[k] = dict(name=s.name, n=s.n, cells=p6.ncell, blocks=p6.nblock,
            covariate_totals=int(p6.nblock*s.stored), finer=int(storage("finer noisy counts", s).ncell),
            smallest=int(N.min()), smallest_block=int(np.bincount(p6.block[can]).min()),
            covariates=X.shape[1]-1, treated=float(t.mean()), outcome=float(o.mean()),
            y=float(s.R["y"].mean()), alive=float(a.mean()), unstored=s.unstored,
            unstored_share=float(s.R["u"].mean()), rows=rows,
            leave={r: {a: float(v) for a, v in d.items()} for r, d in leave.items()}, explained=fit,
            groups=int(s.group.max()+1) if s.group is not None else None,
            left_early=int(s.left_early.sum()) if hasattr(s, "left_early") else None)
        D[k]["missing_term"] = missing_term(s)
        D[k]["factor"] = first_factor(s)
        print(k, {a: v for a, v in D[k].items() if a not in ("rows",)})
    json.dump(D, open(sys.argv[1], "w"))
