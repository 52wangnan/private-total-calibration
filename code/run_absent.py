"""PTC if the data holder did not think of the unexpected reason at all.   usage: run_absent.py out.npz
study=survey [limits=1/2] [reps=50] [seed=0]

The third scenario is that of run_totals.py for the same seeds. The results that contain the unexpected reason
are left out of the list of planned results and computed afterwards. Versions: PTC, whose totals of the
recorded variables still contain the reason; PTC if the reason had not been recorded when the totals were
stored; and two simpler rules in the latter case."""
import sys, time, warnings, numpy as np
import studies as st
from choice import Choice, single
from leaving import probabilities
from methods import weigh, deviation
from ptc import noise_multiplier, complete, simple_error, limits
from run_main import options, DELTA
from run_strength import UNEXPECTED
# results that contain the unexpected reason
CONTAIN = dict(survey=("difference, skilled occupation", "prevalence, skilled occupation",
    "log odds ratio, skilled occupation"), rand=("effect on high spending", "share with high spending"),
    ppi=("adjusted effect, men", "log odds ratio, male"),
    albumin=("adjusted effect, men", "log odds ratio, male"), eicu=("SMR, women", "log odds ratio, female"))
VERSIONS = ("PTC", "PTC, reason not recorded", "one total per result", "selected covariates")


def choose(C, version, planned, reason):
    """The stored totals of a version; planned: numbers of the planned results."""
    if version == "PTC":
        return C.best(planned)
    if version == "PTC, reason not recorded":
        return C.best(planned, without=(reason,), name=version)
    if version == "one total per result":
        return C.best(planned, general=0., rule=single, name=version)
    Y, V = C.Y, C.V
    C.Y, C.V = Y[:, planned], V[:, [c != reason for c in C.recorded]]
    a = C.covariates(version)
    C.Y, C.V = Y, V
    return a


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", limits="1/2", reps=50, seed=0)
    s = st.LOAD[o["study"]]()
    n = s.n
    z = noise_multiplier(1., DELTA)
    prob = probabilities(s, "strong and unstored", .15)
    fac = [float(x) for x in o["limits"].split("/")]
    Q = len(s.F)
    one = np.ones(n)
    names = list(s.analyses)
    own = np.isin(names, CONTAIN[o["study"]])
    assert own.sum() == len(CONTAIN[o["study"]])
    planned = np.flatnonzero(~own)
    E = np.full((o["reps"], 1+len(VERSIONS), Q, 3), np.nan)
    G = np.full((o["reps"], 2, Q, len(fac), 4), np.nan)
    K = np.full((o["reps"], len(VERSIONS)), np.nan)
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
        for j, f in enumerate(s.F):
            e, p = f(full, one)
            E[r, 0, j] = e, simple_error(p, one), np.nan
        del full
        for i, version in enumerate(VERSIONS):
            a = choose(C, version, planned, UNEXPECTED[o["study"]])
            K[r, i] = C.info[version][0]
            sg = deviation(a, z)
            W = weigh(version.split(",")[0], a, I, stay, sg, seed, left)[0]
            for j, f in enumerate(s.F):
                e, p = f(left, W.w)
                E[r, 1+i, j] = complete(e, p, W.w, W.fit, sg)
                if i < 2:
                    G[r, i, j] = [limits(e, p, W.w, W.fit, sg, L) for L in fac]
            del a, W
    np.savez(out, E=E, G=G, K=K, own=own, names=names, kinds=s.kinds, methods=("original cohort",)+VERSIONS,
        factors=fac, setting=str(o))
    d = np.sqrt((((E[:, 1:, :, 0]-E[:, :1, :, 0])/E[:, :1, :, 1])**2).mean(0))
    print(f"{s.name} ({time.time()-t0:.0f}s, {o['reps']} replicates)")
    for i, v in enumerate(VERSIONS):
        print(
            f"   {v:28s} totals {K[:, i].mean():.0f}; planned results: mean {d[i, ~own].mean():.2f} above 1 SE {(d[i, ~own] > 1).sum()}; results with the reason: mean {d[i, own].mean():.2f} above 1 SE {(d[i, own] > 1).sum()}")
    for i in range(2):
        for k, L in enumerate(fac):
            lo, hi, a, b = np.moveaxis(G[:, i, :, k], -1, 0)
            e0, s0 = E[:, 0, :, 0], E[:, 0, :, 1]
            inn = ((lo-1.96*a <= e0+1e-4*s0) & (e0-1e-4*s0 <= hi+1.96*b)).mean(0)
            h = ((hi-lo+1.96*(a+b))/2/s0).mean(0)
            print(
                f"   {VERSIONS[i]}, L={L}: covers {inn[~own].mean():.3f} (lowest {inn[~own].min():.2f}) and {inn[own].mean():.3f} (lowest {inn[own].min():.2f}); half width {h[~own].mean():.2f} and {h[own].mean():.2f}")
