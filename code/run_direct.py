"""Direct release: every planned result is computed once with noise before the first erasure.   usage:
run_direct.py out.npz study=survey [reps=50] [seed=0] [pilot=1000]

The original data and the pilot samples are those of run_totals.py for the same seeds. The estimate of the
pilot sample is corrected by the noisy total of the contributions, whose features are the best ones for this
purpose: the part that they do not explain is estimated by the pilot sample, so that its weight in the
criterion is 1/pilot (share n/(n+pilot), L=1). Versions: the best features, one total per result, the pilot
sample weighted to the stored totals in place of the remaining records, the best features after a private fit
of the regression models, and the pilot sample weighted to these totals. The standard error of every result
refers to its deviation from the original result. It contains the noise and the part of the contributions that
the totals do not explain, which is estimated from the pilot sample."""
import sys, time, warnings, numpy as np
import analyses, studies as st
from choice import Choice, PENALTY, budget, by_block, influence, single
from methods import store, stream
from ptc import noise_multiplier, calibrate, complete, simple_error, sums
from run_main import options, DELTA
VERSIONS = ("direct release", "direct release (one total per result)",
    "direct release (weighted pilot sample)", "direct release (private fit)",
    "direct release (private fit, weighted pilot sample)")
# regression models of the planned results: kind, subgroup, covariates (Xt: with the treatment as last
# column), outcome
MODELS = dict(survey=[("logistic", None, "X", "y")],
    rand=[("poisson", None, "X", "y"), ("poisson", None, "Xt", "y")],
    ppi=[("logistic", None, "X", "t"), ("logistic", "male", "X", "t"), ("logistic", None, "X", "y")],
    eicu=[("logistic", None, "X1", "y"), ("logistic", None, "X", "y")])
MODELS["albumin"] = MODELS["ppi"]
GIVEN = {}  # model -> coefficients at which the model is evaluated in place of its fit to the pilot sample


def evaluated(kind, fit):
    """The regression fit, or the model with the coefficients in GIVEN; the second derivatives always come
    from the pilot sample."""

    def g(X, y, w, *more, **options):
        b = GIVEN.get((kind, X.shape, float(y.sum())))
        if b is None:
            return fit(X, y, w, *more, **options)
        z = X@b
        e = 1/(1+np.exp(-np.clip(z, -30, 30))) if kind == "logistic" else np.exp(np.clip(z, -20, 20))
        v = w*(e*(1-e) if kind == "logistic" else e)/w.sum()
        H = (X*v[:, None]).T@X
        H.flat[::len(H)+1] += PENALTY
        return b, (X*(y-e)[:, None])@np.linalg.inv(H), e

    return g


analyses._logistic, analyses.poisson = evaluated("logistic", analyses._logistic), evaluated("poisson",
    analyses.poisson)


def one_step(s, C, a, M, I, start, lam):
    """start: estimates of the pilot sample; M: stored totals of the features a. Returns the results of the
    direct release and their standard errors."""
    k = C.S[a.cell[C.S] >= 0]
    c = a.cell[k]
    one = np.ones(len(k))
    size = np.bincount(c, minlength=a.ncell)+1.
    mean = lambda X: (sums(c, one, X, a.ncell)+X.mean(0))/size[:, None]
    # coefficients of the features and constants of the cells; residuals; people for whom a person of the
    # pilot sample stands
    Y, g = C.Y[k], a.G[k]
    my, mg = mean(Y), mean(g)
    y, x = Y-my[c], g-mg[c]
    m = len(C.S)
    b = np.linalg.solve(x.T@x/m+lam*np.eye(x.shape[1]), x.T@y/m)
    d = my-mg@b
    r = y-x@b
    w = np.maximum(M.count, 0.)[c]/np.bincount(c, minlength=a.ncell)[c]
    left = np.bincount(I, minlength=s.n)*(a.cell < 0)
    N = M.count.sum()+left.sum()
    se = np.sqrt((w*(1+w))@(r*r)*m/max(m-a.ncell-x.shape[1], 1)+C.sigma**2*((b*b).sum(0)+(d*d).sum(0)))/N
    return start+(M.count@d+M.total[0]@b+left@C.Y)/N, se


def weighted_error(psi, w, fit, sigma):
    """Standard error of a result of the weighted pilot sample with the correction term of complete(). Its
    people do not belong to the original data, so that both groups contribute to the random error."""
    N = w.sum()
    y = psi-(w@psi)/N
    v = 0.
    for f in fit:
        x, rest, A = f.regress(y[f.k, None], sigma)
        v += (f.W*(1+f.W))@(rest[:, 0]**2)+sigma**2*(A*A).sum()
    return np.sqrt(v)/N


def models_in(R, models):
    """Kind, records, covariates and outcome of every regression model in the records R; the key identifies
    the model in GIVEN."""
    for kind, group, x, y in models:
        k = np.ones(len(R[y]), bool) if group is None else R[group] > .5
        X = np.c_[R["X"], R["t"]] if x == "Xt" else R[x]
        X, v = (X, R[y]) if group is None else (X[k], R[y][k])
        yield kind, k, X, v, (kind, X.shape, float(v.sum()))


def private_fit(s, models, C, I, z, share, seed):
    """Two rounds. First the coefficients of all regression models are corrected by noisy totals of their
    contributions, which is a Newton step from the pilot sample to the original data. Then the contributions
    of the planned results are computed with these coefficients, and their noisy totals correct the results.
    The counts and the totals of both rounds are three releases, so that the noise is z*sqrt(3). Returns the
    results of both versions: the estimates of the pilot sample with these corrections, and the results of the
    pilot sample weighted to the totals, with the corrected coefficients."""
    name, sg, n = VERSIONS[3], z*3**.5, s.n
    Q = len(s.F)
    w = np.bincount(C.S, minlength=n).astype(float)
    lam = budget(n, sg, share, 1.)[1]
    kept = C.Y, C.sigma
    C.sigma = sg
    first, part, keys = [], [], []
    analyses.PENALTY = PENALTY
    for kind, k, X, v, key in models_in(s.R, models):
        b, infl = (analyses.logistic if kind == "logistic" else analyses.poisson)(X, v, w[k])[:2]
        P = np.zeros((n, len(b)))
        P[k] = infl*w.sum()/w[k].sum()
        first.append(b)
        part.append(P)
        keys.append(key)
    C.Y = np.concatenate(part, 1)
    a = C.best(general=0., name=name+", coefficients")
    M = store(a, I, sg, stream(name+", coefficients", *seed))
    b = one_step(s, C, a, M, I, np.concatenate(first), lam)[0]
    at = 0
    for q, f in zip(keys, first):
        GIVEN[q] = b[at:at+len(f)]
        at += len(f)
    del analyses._recent[:]
    start = np.array([f(s.R, w)[0] for f in s.F])
    C.Y = influence(s, C.S, penalty=PENALTY)
    a = C.best(general=0., name=name)
    M = M._replace(total=store(a, I, sg, stream(name, *seed)).total)
    e = np.stack(one_step(s, C, a, M, I, start, lam), 1)
    fitted = list(GIVEN.values())
    GIVEN.clear()
    del analyses._recent[:]
    analyses.PENALTY = 0.
    C.Y, C.sigma = kept
    R, w, fit = weighted_pilot(s, C, a, M, I, sg)
    GIVEN.update({key: b for (*_, key), b in zip(models_in(R, models), fitted)})
    u = np.full((Q, 2), np.nan)
    for j, f in enumerate(s.F):
        x, p = f(R, w)
        u[j] = complete(x, p, w, fit, sg)[0], weighted_error(p, w, fit, sg)
    GIVEN.clear()
    del analyses._recent[:]
    return e, u


def weighted_pilot(s, C, a, M, I, sg):
    """The pilot sample with weights that reproduce the stored totals M of the features a, and the records of
    the people who cannot request erasure."""
    P = C.S[a.cell[C.S] >= 0]
    w, fit = calibrate(a.cell[P], np.zeros(len(P), int), a.G[P], M, sg, None, True, 0.)
    dead = I[a.cell[I] < 0]
    return st.take(s.R, np.r_[P, dead]), np.r_[w, np.ones(len(dead))], fit


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", reps=50, seed=0, pilot=1000)
    s = st.LOAD[o["study"]]()
    n, m = s.n, o["pilot"]
    z = noise_multiplier(1., DELTA)
    sg = z*2**.5
    E = np.full((o["reps"], 1+len(VERSIONS), len(s.F), 3), np.nan)
    info = np.full((o["reps"], 4), np.nan)
    t0 = time.time()
    one = np.ones(n)
    for r in range(o["reps"]):
        seed = (o["seed"]+r, 7)
        I = np.random.default_rng(seed).integers(0, n, n)
        full = st.take(s.R, I)
        C = Choice(s, (o["seed"]+r, 77), n, z, m, share=n/(n+m), L=1.)
        w = np.bincount(C.S, minlength=n).astype(float)
        lam = budget(n, sg, n/(n+m), 1.)[1]
        for j, f in enumerate(s.F):
            e, p = f(full, one)
            E[r, 0, j] = e, simple_error(p, one), np.nan
        analyses.PENALTY = PENALTY
        start = np.array([f(s.R, w)[0] for f in s.F])
        analyses.PENALTY = 0.
        for i, (name, rule) in enumerate((("direct release", None),
                ("direct release (one total per result)", single))):
            a = C.best(general=0., rule=rule, name=name) if rule else C.best(general=0., name=name)
            info[r, i] = C.info[name][0]
            M = store(a, I, sg, stream(name, *seed))
            E[r, 1+i, :, 0], E[r, 1+i, :, 2] = one_step(s, C, a, M, I, start, lam)
            if i == 0:
                best = a, M
        a, M = best
        both, w, fit = weighted_pilot(s, C, a, M, I, sg)
        for j, f in enumerate(s.F):
            try:
                e, p = f(both, w)
                E[r, 3, j, 0], E[r, 3, j, 2] = complete(e, p, w, fit, sg)[0], weighted_error(p, w, fit, sg)
            except Exception as ex:
                print("failed", list(s.analyses)[j], ex, file=sys.stderr)
        E[r, 4][:, [0, 2]], E[r, 5][:, [0, 2]] = private_fit(s, MODELS[o["study"]], C, I, z, n/(n+m), seed)
        info[r, 2:] = C.info[VERSIONS[3]+", coefficients"][0], C.info[VERSIONS[3]][0]
    np.savez(out, E=E, info=info, names=list(s.analyses), methods=("original cohort",)+VERSIONS,
        setting=str(o))
    d = np.sqrt(np.nanmean(((E[:, 1:, :, 0]-E[:, :1, :, 0])/E[:, :1, :, 1])**2, 0))
    print(f"{s.name} ({time.time()-t0:.0f}s, {o['reps']} replicates) totals {info.mean(0)}")
    c = np.nanmean(np.abs(E[:, 1:, :, 0]-E[:, :1, :, 0]) <= 1.96*E[:, 1:, :, 2]+1e-4*E[:, :1, :, 1], 0)
    h = np.nanmean(1.96*E[:, 1:, :, 2]/E[:, :1, :, 1], 0)
    for i, v in enumerate(VERSIONS):
        print(
            f"   {v:42s} mean {d[i].mean():.2f} largest {d[i].max():.2f} above 1 SE {(d[i] > 1).sum()}; interval covers {c[i].mean():.3f} (lowest {c[i].min():.2f}), half width {h[i].mean():.2f} |", " ".join(f"{x:.2f}" for x in d[i]))
