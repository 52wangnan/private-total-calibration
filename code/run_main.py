"""Main comparison.  usage: run_main.py out.npz study=survey rule=moderate share=.05 [eps=1] [reps=50]
[seed=0] [methods=all] [size=0] [strength=1] [stored=2]

Every replicate draws original data from the data set with replacement, stores the noisy totals, erases
records, and repeats all analyses with each method. The truth is the analysis of all records of the data set;
the original results are kept as well. The original data and the erased people depend only on the seed, and
every method has its own random numbers, so that methods can be added without changing the others."""
import sys, time, warnings, numpy as np
import studies as st
from leaving import probabilities
from methods import storage, weigh, stream, deviation, test_leaving, Weighted, WEIGHTS, PARTS, LAPLACE
from mst import synthetic, star
from ptc import noise_multiplier, private_totals, calibrate, complete, simple_error
SYNTHETIC = ("synthetic records", "synthetic records (free tree)", "synthetic records (star)")
LIVING = tuple(m+" of the living" for m in SYNTHETIC+("artificial records",))
METHODS = (("original cohort", "remaining records")+WEIGHTS+PARTS+LAPLACE+SYNTHETIC+("artificial records",)
    +LIVING)
DELTA = 1e-6


def options(argv, **default):
    for a in argv:
        k, v = a.split("=")
        default[k] = type(default[k])(v)
    return default


def living_only(s, I):
    """The living and the dead of the original data I, and the columns and numbers of classes that the living
    need: nobody who lives has the status dead or has died in hospital or in the unit."""
    can = s.R["alive"][I] > .5
    keep = [j for j, c in enumerate(s.columns) if c not in s.death]
    return I[can], I[~can], keep, [2 if s.columns[j] == "status" else s.sizes[j] for j in keep]


def join(s, Z, keep, dead):
    """Records of the living that were generated in advance (class numbers Z of the columns keep), followed by
    the real records of the dead."""
    Q = np.zeros((len(Z), len(s.sizes)), int)
    Q[:, keep] = Z
    B = s.rebuild(Q)
    return B, {k: np.concatenate([B["R"][k], s.R[k][dead]]) for k in B["R"]}


def artificial(s, I, z, rng, number=200000, living=False):
    """Artificial records from the product of noisy one-way marginals (half of the budget), weighted to the
    noisy totals (the other half). living=True: only for the people who can request erasure, joined with the
    real records of the dead."""
    dead, keep, sizes = I[:0], list(range(len(s.sizes))), s.sizes
    if living:
        I, dead, keep, sizes = living_only(s, I)
    m = len(sizes)
    sb = np.sqrt(2*m)*z
    Q = np.zeros((number, m), int)
    for i, (j, k) in enumerate(zip(keep, sizes)):
        p = np.maximum(np.bincount(s.Z[I, j], minlength=k)+rng.normal(size=k)*sb, 0)
        Q[:, i] = rng.choice(k, number, p=p/p.sum())
    a = storage("PTC", s, not living)
    B, R = join(s, Q, keep, dead)
    sg = 2*z
    M = private_totals(a.cell[I], a.ncell, a.block[I], a.nblock, a.G[I], sg, rng)
    c, b = B["cell"], B["block"]
    if living:
        c, b = np.searchsorted(np.unique(s.cell[s.R["alive"] > .5]),
            c), np.searchsorted(np.unique(s.block[s.R["alive"] > .5]), b)
    w, fit = calibrate(c, b, st.unit(B["C"][:, :s.stored]), M, sg)
    return Weighted(R, np.r_[w, np.ones(len(dead))], fit, sg)


def synthesize(m, s, I, eps, rng):
    """Private synthetic records in three versions: MST with a forced link between treatment and outcome, MST
    with a free tree, star around the two. Each one exists for the original data as a whole and for the people
    who can request erasure, whose artificial records are joined with the real records of the dead."""
    dead, keep, sizes = I[:0], list(range(len(s.sizes))), s.sizes
    if "living" in m:
        I, dead, keep, sizes = living_only(s, I)
    root = tuple(keep.index(s.columns.index(c)) for c in ("t", "status" if "status" in s.columns else "y"))
    X = s.Z[I][:, keep]
    Z = (star(X, sizes, root, eps, DELTA, rng) if "star" in m
        else synthetic(X, sizes, eps, DELTA, rng, () if "free" in m else [root]))
    R = join(s, Z, keep, dead)[1]
    return Weighted(R, np.ones(len(R["t"])))


def evaluate(s, W, names):
    """Estimates, standard errors, and standard errors of the deviation from the original result, by method
    and analysis."""
    E = np.full((len(names), len(s.F), 3), np.nan)
    for i, m in enumerate(names):
        if m not in W:
            continue
        W_ = W[m]
        for j, f in enumerate(s.F):
            try:
                e, psi = f(W_.R, W_.w)
                E[i, j] = (complete(e, psi, W_.w, W_.fit, W_.sigma, W_.group, W_.misfit) if W_.fit is not None
                    else (e, simple_error(psi, W_.w, W_.group, len(W["original cohort"].w)), np.nan))
            except Exception as ex:
                print("failed", list(s.analyses)[j], m, ex, file=sys.stderr)
    return E


if __name__ == "__main__":
    warnings.filterwarnings("ignore", "Mean of empty slice")
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", rule="moderate", share=.05, eps=1., reps=50, seed=0,
        methods="all", size=0, strength=1., stored=2)
    s = st.LOAD[o["study"]]()
    s.stored = o["stored"]
    s.G = st.unit(s.C[:, :s.stored])
    n = o["size"] or s.n
    z = noise_multiplier(o["eps"], DELTA)
    prob = np.zeros(s.n) if o["rule"] == "groups" else probabilities(s, o["rule"], o["share"], o["strength"])
    use = (tuple(m for m in METHODS if m not in LIVING or s.death) if o["methods"] == "all"
        else ("original cohort", "remaining records")+tuple(o["methods"].split(",")))
    assert all(m in METHODS for m in use), use
    stores = {m: storage(m, s, o["rule"] == "groups") for m in WEIGHTS+PARTS+LAPLACE if m in use}
    truth = np.array([f(s.R, np.ones(s.n))[0] for f in s.F])
    E = np.full((o["reps"], len(use), len(s.F), 3), np.nan)
    pv = []
    t0 = time.time()
    for r in range(o["reps"]):
        seed = (o["seed"]+r, 7)
        rng = np.random.default_rng(seed)
        I = rng.integers(0, s.n, n)
        stay = rng.random(n) >= prob[I]
        # whole groups are erased with all records, also those of people who have died
        if o["rule"] == "groups":
            stay = rng.random(s.group.max()+1)[s.group[I]] >= o["share"]
        J = I[stay]
        left = st.take(s.R, J)
        W = {"original cohort": Weighted(st.take(s.R, I), np.ones(n)),
            "remaining records": Weighted(left, np.ones(len(J)),
            group=s.group[J] if o["rule"] == "groups" else None)}
        for m, a in stores.items():
            sg = deviation(a, o["eps"], z)
            W[m], T = weigh(m, a, I, stay, sg, seed, left, s.group[J] if o["rule"] == "groups" else None)
            if m == "PTC":
                pv.append(test_leaving(a, J, T, sg)[2])
        for m in SYNTHETIC+LIVING[:3]:
            if m in use:
                W[m] = synthesize(m, s, I, o["eps"], stream(m, *seed))
        for m in ("artificial records", LIVING[3]):
            if m in use:
                W[m] = artificial(s, I, z, stream(m, *seed), living="living" in m)
        E[r] = evaluate(s, W, use)
    np.savez(out, E=E, truth=truth, pv=np.array(pv), names=list(s.analyses), kinds=s.kinds, methods=use,
        left=prob.mean(), n=n, setting=str(o))
    rm = np.sqrt(np.nanmean((E[..., 0]-truth)**2, 0))
    rel = rm/rm[0]
    cov = np.nanmean(np.where(np.isnan(E[..., 0]), np.nan, np.abs(E[..., 0]-truth) < 1.96*E[..., 1]), 0)
    cod = np.nanmean(np.where(np.isnan(E[..., 2]), np.nan,
        np.abs(E[..., 0]-E[:, :1, :, 0]) < 1.96*E[..., 2]+1e-4*E[..., 1]), 0)
    print(f"{s.name} {o} test rejects {np.mean(np.array(pv) < .05):.2f} ({time.time()-t0:.0f}s)")
    for i, m in enumerate(use):
        print(f"   {m:30s}"
            +" | ".join(
            f"{k} {np.exp(np.nanmean(np.log(rel[i, s.kinds == k]))):.2f} max {np.nanmax(rel[i, s.kinds == k]):.2f} cover {np.nanmean(cov[i, s.kinds == k]):.2f} (lowest {np.nanmin(cov[i, s.kinds == k]):.2f}) original {np.nanmean(cod[i, s.kinds == k]):.2f}" for k in ("planned", "unplanned")))
