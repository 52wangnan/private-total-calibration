"""PTC with different totals.  usage: run_totals.py out.npz study=survey rule=strong share=.15 [methods=...]
[limits=...] [eps=1] [reps=50] [seed=0] [size=0] [strength=1] [pilot=1000] [shift=0] [predicted=0] [every=1]
[always=1] [penalty=1] [general=.25]

The original data and the erased people are those of run_main.py for the same seeds. In every replicate a
pilot sample is drawn from the same population, and the totals are chosen with it. limits: methods for which
the range of every result is computed, with the factors L, for example  limits=PTC:1.5/2/3,counts only:2
every=4: the ranges of all methods except PTC are computed in every fourth replicate only; always=2: those of
PTC in every second one. predicted: number of replicates in which the bounds of Theorems 1 and 2 are computed
for the chosen totals."""
import sys, time, warnings, numpy as np
import studies as st, methods
from choice import Choice, single, bounds, smallest
from leaving import probabilities
from methods import storage, weigh, deviation
from ptc import noise_multiplier, complete, simple_error, limits
from run_main import options, DELTA
METHODS = ("covariate weights", "exact counts", "counts only", "counts with severity classes",
    "expected covariates", "selected covariates", "one total per result", "planned results only", "PTC",
    "PTC without noise", "PTC without correction")


def stores(s, use, C, everyone=False, general=.25):
    """The stored totals of the methods, one after the other."""
    last = None
    for m in use:
        if m.startswith("PTC"):
            last = last or C.best(general=general)
            a = last._replace(sensitivity=0.) if m == "PTC without noise" else last
        else:
            a = (C.best(general=0., name=m) if m == "planned results only"
                else C.best(general=0., rule=single, name=m) if m == "one total per result"
                else C.covariates() if m == "selected covariates" else storage(m, s, everyone))
        yield m, a


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", rule="strong", share=.15, methods="PTC", limits="", eps=1.,
        reps=50, seed=0, size=0, strength=1., pilot=1000, shift=0., predicted=0, every=1, always=1, own=1.,
        penalty=1., general=.25)
    methods.OWN, methods.PENALTY = o["own"], o["penalty"]
    s = st.LOAD[o["study"]]()
    n = o["size"] or s.n
    z = noise_multiplier(o["eps"], DELTA)
    whole = o["rule"] == "groups"
    prob = np.zeros(s.n) if whole else probabilities(s, o["rule"], o["share"], o["strength"])
    use = tuple(o["methods"].split(","))
    one = np.ones(s.n)
    assert all(m in METHODS for m in use)
    lim = {x.split(":")[0]: [float(v) for v in x.split(":")[1].split("/")] for x in o["limits"].split(",")
        if x}
    fac = sorted(set(sum(lim.values(), [])))
    truth, F0 = [], []
    for f in s.F:
        e, p = f(s.R, one)
        truth.append(e)
        F0.append(p)
    F0 = np.column_stack(F0)
    base = storage("counts only", s)
    best = smallest(F0, base.cell, base.ncell, n, z*2**.5)
    E = np.full((o["reps"], 2+len(use), len(s.F), 3), np.nan)
    G = np.full((o["reps"], len(lim), len(s.F), len(fac), 4), np.nan)
    info = np.full((o["reps"], len(use), 3), np.nan)
    B = np.full((o["predicted"], len(use), len(s.F), 3), np.nan)
    t0 = time.time()
    for r in range(o["reps"]):
        seed = (o["seed"]+r, 7)
        rng = np.random.default_rng(seed)
        I = rng.integers(0, s.n, n)
        stay = rng.random(n) >= prob[I]
        if whole:
            stay = rng.random(s.group.max()+1)[s.group[I]] >= o["share"]
        J = I[stay]
        group = s.group[J] if whole else None
        left = st.take(s.R, J)
        full = st.take(s.R, I)
        C = Choice(s, (o["seed"]+r, 77), n, z, o["pilot"], shift=o["shift"], everyone=whole)
        some = r % o["every"] == 0
        for j, f in enumerate(s.F):
            e, p = f(full, np.ones(n))
            E[r, 0, j] = e, simple_error(p, np.ones(n)), np.nan
            e, p = f(left, np.ones(len(J)))
            E[r, 1, j] = e, simple_error(p, np.ones(len(J)), group, n), np.nan
        for i, (m, a) in enumerate(stores(s, use, C, whole, o["general"])):
            sg = deviation(a, z)
            info[r, i] = C.info.get(m, (np.nan,)*3)
            if r < o["predicted"] and a.sensitivity > 0:
                B[r, i] = np.stack(bounds(a, F0, n, sg), 1)
            x = weigh(m, a, I, stay, sg, seed, left, group)[0]
            for j, f in enumerate(s.F):
                try:
                    e, p = f(left, x.w)
                    E[r, 2+i, j] = complete(e, p, x.w, x.fit, x.sigma, group, m != "PTC without correction")
                except Exception as ex:
                    print("failed", list(s.analyses)[j], m, ex, file=sys.stderr)
                    continue
                if m in lim and (r % o["always"] == 0 if m == "PTC" else some):
                    for L in lim[m]:
                        G[r, list(lim).index(m), j, fac.index(L)] = limits(e, p, x.w, x.fit, x.sigma, L)
            del x
    np.savez(out, E=E, G=G, info=info, B=B, best=best, truth=np.array(truth), names=list(s.analyses),
        kinds=s.kinds, methods=("original cohort", "remaining records")+use, limits=list(lim), factors=fac,
        left=prob.mean(), n=n, setting=str(o), version=3)
    d = np.abs(E[..., 0]-E[:, :1, :, 0])/E[:, :1, :, 1]
    v = np.sqrt(np.nanmean(d**2, 0))
    cov = np.nanmean(np.abs(E[..., 0]-E[:, :1, :, 0]) < 1.96*E[..., 2]+1e-4*E[..., 1], 0)
    print(
        f"{s.name} {o['rule']} {o['share']} ({time.time()-t0:.0f}s) smallest bound {best[0]:.2f}, with c=2 {best[1]:.2f}, c=3 {best[2]:.2f}")
    for i, m in enumerate(("original cohort", "remaining records")+use):
        if i:
            print(
                f"   {m:22s} mean {v[i].mean():.2f} largest {v[i].max():.2f} above 1 SE {(v[i] > 1).sum()} | original result covered {cov[i].mean():.2f} (lowest {cov[i].min():.2f})"+(f" | totals {np.nanmean(info[:, i-2, 0]):.0f}, c {np.nanmean(info[:, i-2, 1]):.1f}, bound {np.sqrt(np.nanmean(B[:, i-2, :, 0]**2)):.2f}" if i > 1 else ""))
    for i, m in enumerate(lim):
        for k, L in enumerate(fac):
            if L in lim[m]:
                lo, hi, a, b = np.moveaxis(G[:, i, :, k], -1, 0)
                e0, s0 = E[:, 0, :, 0], E[:, 0, :, 1]
                inn = ((lo-1.96*a <= e0+1e-4*s0) & (e0-1e-4*s0 <= hi+1.96*b))[~np.isnan(lo[:, 0])].mean(0)
                print(
                    f"   range of {m} with L={L}: covers {inn.mean():.3f} (lowest {inn.min():.2f}), half width of the range {np.nanmean((hi-lo)/2/s0):.2f}, of the interval {np.nanmean((hi-lo+1.96*(a+b))/2/s0):.2f} (largest mean {np.nanmean((hi-lo+1.96*(a+b))/2/s0, 0).max():.2f})")
