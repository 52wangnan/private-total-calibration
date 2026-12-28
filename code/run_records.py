"""Records that are generated in advance, with fewer classes of the variables.
usage: run_records.py out.npz study=survey [classes=4] [eps=1] [reps=50] [seed=0] [methods=all]

Private synthetic and weighted artificial records depend on the number of classes into which the variables are
divided: few classes describe a variable coarsely, many classes spread the noise over small cells. The main
comparison uses the classes of studies.py (classes=0). Here the classes of every variable are joined to the
given number, for the visits in RAND and the predicted risk in the ICU benchmark to twice this number, because
they form the outcome and the severity. Limits that the cells and the subgroups need are kept. The other
limits make the variance within the classes as small as possible, and the value of a class is its mean. Both
are taken from the whole data set without noise, a choice in favour of these records. The original data and
the random numbers are those of run_main.py. In the ICU data sets the records are generated for the living
only."""
import sys, time, warnings, numpy as np
import studies as st
from methods import Weighted, stream
from ptc import noise_multiplier
from run_main import SYNTHETIC, LIVING, DELTA, artificial, evaluate, options, synthesize

KEEP = dict(survey=dict(religious=(2.5,)), rand=dict(y=(1, 3, 8), xage=(18,)), ppi=dict(age=(70,)),
    albumin=dict(age=(70,)), eicu=dict(risk=tuple(np.log(p/(1-p)) for p in st.RISK)))
FULL = ("status", "health")
DOUBLE = dict(rand="y", eicu="risk")


def limits(v, k, keep=(), most=400):
    """Limits of at most k classes of the values v with the smallest variance within the classes, among those
    that contain the limits keep."""
    u = np.unique(v)
    keep = np.asarray(keep, float)
    if len(u) > most:
        e = np.unique(np.r_[np.quantile(v, np.linspace(0, 1, most+1)[1:-1]), keep])
        g = np.digitize(v, e)
    else:
        g = np.searchsorted(u, v)
    n = np.bincount(g).astype(float)
    f = n > 0
    n = n[f]
    m = (np.bincount(g, v)[f])/n
    lo = np.array([v[g == a].min() for a in np.flatnonzero(f)])
    part = np.digitize(m, keep)
    q = len(m)
    A, B, C = (np.r_[0, np.cumsum(x)] for x in (n, n*m, n*m*m))
    i, j = np.triu_indices(q)
    cost = np.full((q, q), np.inf)
    w = A[j+1]-A[i]
    cost[i, j] = np.where(part[i] == part[j], C[j+1]-C[i]-(B[j+1]-B[i])**2/w, np.inf)
    # best[j]: smallest sum of squares of the groups 0 to j in a given number of classes
    best = cost[0].copy()
    back = []
    for _ in range(k-1):
        t = np.full((q, q), np.inf)
        t[1:] = best[:-1, None]+cost[1:]
        b = t.argmin(0)
        new = t[b, np.arange(q)]
        better = new < best-1e-12
        back.append(np.where(better, b, -1))
        best = np.where(better, new, best)
    out, j = [], q-1
    for b in back[::-1]:
        if b[j] > 0:
            out.append(b[j])
            j = b[j]-1
    out = sorted(out)
    return np.array([next((x for x in keep if m[a-1] < x <= lo[a]), lo[a]) for a in out])


def join_classes(s, study, k):
    """Divides the variables of the data set s into fewer classes."""
    K = dict(s.classes)
    Z = []
    for j, c in enumerate(s.columns):
        v = s.table[c].values.astype(float)
        q = 2*k if DOUBLE.get(study) == c else k
        if c in FULL or len(K[c]) <= q:
            Z.append(s.Z[:, j])
            continue
        e = limits(v, q, KEEP[study].get(c, ()))
        z = np.digitize(v, e)
        K[c] = tuple(float(v[z == a].mean()) for a in range(len(e)+1))
        Z.append(z)
    s.classes, s.Z, s.sizes = K, np.column_stack(Z), [len(K[c]) for c in s.columns]


if __name__ == "__main__":
    warnings.filterwarnings("ignore", "Mean of empty slice")
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", classes=4, eps=1., reps=50, seed=0, methods="all")
    s = st.LOAD[o["study"]]()
    z = noise_multiplier(o["eps"], DELTA)
    t0 = time.time()
    if o["classes"]:
        join_classes(s, o["study"], o["classes"])
    all_ = LIVING if s.death else SYNTHETIC+("artificial records",)
    use = ("original cohort",)+(all_ if o["methods"] == "all" else tuple(o["methods"].split(",")))
    assert set(use[1:]) <= set(all_), use
    truth = np.array([f(s.R, np.ones(s.n))[0] for f in s.F])
    E = np.full((o["reps"], len(use), len(s.F), 3), np.nan)
    for r in range(o["reps"]):
        seed = (o["seed"]+r, 7)
        rng = np.random.default_rng(seed)
        I = rng.integers(0, s.n, s.n)
        W = {"original cohort": Weighted(st.take(s.R, I), np.ones(s.n))}
        E[r, 0] = evaluate(s, W, use[:1])[0]
        # one method after the other, which needs less memory
        for i, m in enumerate(use[1:], 1):
            W[m] = (artificial(s, I, z, stream(m, *seed), living="living" in m) if "artificial" in m
                else synthesize(m, s, I, o["eps"], stream(m, *seed)))
            E[r, i] = evaluate(s, W, (m,))[0]
            del W[m]
    np.savez(out, E=E, truth=truth, pv=np.array([]), names=list(s.analyses), kinds=s.kinds, methods=use,
        left=0., n=s.n, sizes=s.sizes, setting=str(o))
    rm = np.sqrt(np.nanmean((E[..., 0]-truth)**2, 0))
    rel = rm/rm[0]
    g = lambda x: np.exp(np.nanmean(np.log(x)))
    p = s.kinds == "planned"
    print(f"{s.name} {o} ({time.time()-t0:.0f}s) classes {dict(zip(s.columns, s.sizes))}")
    for i, m in enumerate(use):
        print(
            f"   {m:50s} planned {g(rel[i, p]):.2f} unplanned {g(rel[i, ~p]):.2f} all {g(rel[i]):.2f} largest {np.nanmax(rel[i]):.2f}")
