"""Joins the chunks of the experiments and computes the measures that the tables, the figures and the text
use.

Deviation: root mean squared difference between a result and the original result over the replicates, divided
by the standard error of the original result. Coverage: share of the replicates in which an interval contains
the original result. Half width: mean half width of the intervals in standard errors of the original
result."""
import ast, functools, glob, json, os, sys, warnings, numpy as np
warnings.filterwarnings("ignore",
    "Mean of empty slice|All-NaN|invalid value|divide by zero|Degrees of freedom")
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.environ.get("RESULTS", os.path.join(HERE, "..", "results")), "")
STUDIES = ("survey", "rand", "ppi", "albumin", "eicu")
LABEL = dict(survey="Survey", rand="RAND", ppi="ICU drug", albumin="ICU albumin", eicu="ICU benchmark")
ICU = ("ppi", "albumin", "eicu")
SCENARIOS = ("moderate", "strong", "strong_and_unstored")
SCENARIO = dict(moderate="5\\% scenario", strong="15\\% scenario", strong_and_unstored="stress test")
NONE, COVARIATES, EXACT, COUNTS, CLASSES, EXPECTED, SELECTED, SINGLE, PLANNED, PTC, QUIET = (
    "remaining records", "covariate weights", "exact counts", "counts only", "counts with severity classes",
    "expected covariates", "selected covariates", "one total per result", "planned results only", "PTC",
    "PTC without noise")
TOL = 1e-4  # deviations of less than TOL standard errors count as zero (numerical errors)


# options that some runs do not mention because they were added later, with their default values
LATER = dict(penalty=1., general=.25)


def files(pattern):
    return [f for f in sorted(glob.glob(R+pattern)) if ".part" not in f]


def merge(pattern, along=("E", "G", "B", "T", "D", "K", "pv", "p", "factors_used", "info")):
    """Joins the chunks of one setting. They must agree in everything except the seed, and no replicate may
    occur twice."""
    F = files(pattern)
    if not F:
        return None
    Z = [np.load(f, allow_pickle=True) for f in F]
    out = {k: Z[0][k] for k in Z[0].files}
    O = [ast.literal_eval(str(z["setting"])) for z in Z]
    same = lambda o: {k: v for k, v in o.items() if k not in ("seed", "reps") and LATER.get(k) != v}
    assert all(same(o) == same(O[0]) for o in O), ("chunks do not belong together", pattern)
    for z in Z:
        assert all(np.array_equal(z[k], out[k]) for k in ("names", "methods", "kinds", "truth", "models")
            if k in out), ("chunks do not belong together", pattern)
    assert len(set().union(*[range(o["seed"], o["seed"]+o["reps"]) for o in O])) == sum(o["reps"]
        for o in O), ("a replicate occurs twice", pattern)
    order = np.argsort([o["seed"] for o in O])
    Z = [Z[i] for i in order]
    for k in along:
        if k in out and np.ndim(out[k]) and (k != "B" or out[k].shape[0]):
            out[k] = np.concatenate([z[k] for z in Z])
    out["reps"] = sum(o["reps"] for o in O)
    return out


def interval(G, e0, s0, L=None):
    """Coverage and half width of the intervals that include unstored reasons, and half width of the range
    alone.   G: (..., 4) lower limit, upper limit and their standard errors; e0, s0: original results and
    their standard errors"""
    lo, hi, a, b = np.moveaxis(G, -1, 0)
    there = np.isfinite(lo) & np.isfinite(hi)
    inn = (lo-1.96*a <= e0+TOL*s0) & (e0-TOL*s0 <= hi+1.96*b)
    f = lambda x: np.nanmean(np.where(there, x, np.nan), 0)
    return f(inn), f((hi-lo+1.96*(a+b))/2/s0), f((hi-lo)/2/s0)


class Run:
    """One setting of the comparison of methods for one data set. deviation[method], cover[method],
    half[method]: one value for each of the twelve results, the last two for the intervals without unstored
    reasons; range(method, L): coverage, half width of the interval and of the range for the factor L."""

    def __init__(self, z):
        self.z = z
        self.methods = [str(m) for m in z["methods"]]
        self.names = [str(a) for a in z["names"]]
        self.kinds = np.array(z["kinds"]).astype(str)
        self.E = z["E"]
        self.reps = len(self.E)
        self.e0, self.s0 = self.E[:, 0, :, 0], self.E[:, 0, :, 1]
        self.deviation, self.cover, self.half, self.bias, self.raw = {}, {}, {}, {}, {}
        for i, m in enumerate(self.methods[1:], 1):
            self.add(m, self.E[:, i])
        self.limits = [str(m) for m in z["limits"]] if "limits" in z else []
        self.factors = [float(x) for x in z["factors"]] if "factors" in z else []

    def add(self, m, E):
        d = (E[..., 0]-self.e0)/self.s0
        self.raw[m] = d
        self.deviation[m] = np.sqrt(np.nanmean(d**2, 0))
        self.bias[m] = np.nanmean(d, 0)
        sd = E[..., 2]/self.s0
        if np.isfinite(sd).any():
            self.cover[m] = np.nanmean(np.where(np.isfinite(sd), np.abs(d) <= 1.96*sd+TOL, np.nan), 0)
            self.half[m] = 1.96*np.nanmean(sd, 0)

    def range(self, m, L=2.):
        return interval(self.z["G"][:, self.limits.index(m), :, self.factors.index(L)], self.e0, self.s0)

    def has(self, m, L=2.):
        return (m in self.limits and L in self.factors
            and np.isfinite(self.z["G"][:, self.limits.index(m), :, self.factors.index(L)]).any())

    def bound(self, m):
        """Bound of Theorems 1 and 2 for the chosen totals: root mean square over the results."""
        B = self.z["B"][:, self.methods.index(m)-2, :, 0]
        return float(np.sqrt(np.nanmean(B**2)))

    def number(self, m):
        return float(np.nanmean(self.z["info"][:, self.methods.index(m)-2, 0]))

    def error(self, m):
        """Monte Carlo errors of the deviations (delta method)."""
        d2 = self.raw[m]**2
        return .5*np.nanstd(d2, 0, ddof=1)/np.sqrt(np.isfinite(d2).sum(0))/np.sqrt(np.nanmean(d2, 0))


@functools.lru_cache(None)
def run(kind, study, tag=""):
    z = merge(f"{kind}/{study}-{tag}-*.npz" if tag else f"{kind}/{study}-[0-9]*.npz")
    return Run(z) if z is not None else None


@functools.lru_cache(None)
def runs(rule):
    return [r for r in (run("main", s, rule) for s in STUDIES) if r is not None]


def pool(X, m, what="deviation"):
    return np.concatenate([getattr(x, what)[m] for x in X])


def pooled(X, m, L=2.):
    Y = [x.range(m, L) for x in X]
    return [np.concatenate([y[k] for y in Y]) for k in range(3)]


def above(d):
    return int((np.asarray(d) > 1).sum())


# ---------------------------------------------------------------- results that are computed before the first
# erasure (synthetic and artificial records, direct release)
CLASS_NUMBERS = (2, 3, 4, 6)
BASIC = {"synthetic records": ("synthetic records", "synthetic records (star)",
    "synthetic records (free tree)"), "artificial records": ("artificial records",),
    "direct release": ("direct release", "direct release (one total per result)",
    "direct release (weighted pilot sample)", "direct release (private fit)",
    "direct release (private fit, weighted pilot sample)")}


@functools.lru_cache(None)
def generated(study, rule="moderate"):
    """Deviations of all versions of the synthetic and artificial records and of the direct release from the
    original results: {method: {version: 12 values}}. They do not depend on the erasures, because they are
    computed before the first one. In the ICU data, the versions for the living also contain the records of
    the dead, which remain."""
    D = {m: {} for m in BASIC}
    for folder, tag, suffix in (("generated", rule, ""), ("generated_living", rule, ""),
            *[("generated_classes", k, f", {k} classes") for k in CLASS_NUMBERS]):
        z = merge(f"{folder}/{study}-{tag}-*.npz")
        if z is None:
            continue
        # the standard error of the original result from the replicates
        M = [str(m) for m in z["methods"]]
        o = z["E"][:, 0, :, 0]
        se = np.nanstd(o, 0, ddof=1)
        for m, V in BASIC.items():
            for v in V:
                for w in (v, v+" of the living"):
                    if w in M:
                        d = z["E"][:, M.index(w), :, 0]-o
                        D[m][w+suffix] = np.sqrt(np.nanmean(d**2, 0))/se
    z = merge(f"direct/{study}-*.npz")
    if z is not None:
        for i, v in enumerate(z["methods"][1:], 1):
            d = (z["E"][:, i, :, 0]-z["E"][:, 0, :, 0])/z["E"][:, 0, :, 1]
            D["direct release"][str(v)] = np.sqrt(np.nanmean(d**2, 0))
    return D


def best_generated(study, m):
    D = generated(study)[m]
    v = min(D, key=lambda k: D[k].mean())
    return v, D[v]


def direct_range(study, version):
    """Coverage and half width of the intervals of the direct release: estimate plus and minus 1.96 standard
    errors."""
    z = merge(f"direct/{study}-*.npz")
    i = [str(m) for m in z["methods"]].index(version)
    e0, s0 = z["E"][:, 0, :, 0], z["E"][:, 0, :, 1]
    e, sd = z["E"][:, i, :, 0], z["E"][:, i, :, 2]
    return np.nanmean(np.abs(e-e0) <= 1.96*sd+TOL*s0, 0), np.nanmean(1.96*sd/s0, 0)


PTC_BLIND, SELECTED_BLIND, SINGLE_BLIND = ("PTC, reason not recorded", "selected covariates",
    "one total per result")


@functools.lru_cache(None)
def absent_data(study):
    return merge(f"absent/{study}-*.npz")


def holds_reason(study):
    return absent_data(study)["own"].astype(bool)


def absent_run(study, version, what="deviation", L=2.):
    """Third scenario with the results that contain the unexpected reason left out of the list of planned
    results (run_absent.py): one value for every result."""
    z = absent_data(study)
    i = [str(m) for m in z["methods"]].index(version)
    e0, s0 = z["E"][:, 0, :, 0], z["E"][:, 0, :, 1]
    if what == "deviation":
        return np.sqrt(np.nanmean(((z["E"][:, i, :, 0]-e0)/s0)**2, 0))
    return interval(z["G"][:, i-1, :, list(z["factors"]).index(L)], e0, s0)[0 if what == "cover" else 1]


@functools.lru_cache(None)
def penalty_run(kind, study, factor, L=2.):
    """PTC with a penalty of the weights that is factor times the variance of the noise, for the same
    replicates of the stress test with every factor. kind: planned (all results are planned) or unplanned
    (every result was left out when the totals were chosen). Returns the deviation, the coverage without
    unstored reasons and, for unplanned results, coverage and half width for the factor L."""
    if factor != 1:
        z = merge(f"penalty_{kind}/{study}-{factor:g}-*.npz")
        E, G = z["E"][:, [0, 2 if kind == "planned" else 1]], z["G"][:, 0] if kind == "unplanned" else None
    elif kind == "planned":
        z = run("main", study, "strong_and_unstored")
        E, G = z.E[:len(merge(f"penalty_planned/{study}-0.1-*.npz")["E"]), [0, z.methods.index(PTC)]], None
    else:
        z = merge(f"unplanned/{study}-*.npz")
        E, G = z["E"][:, [0, 2]], z["G"][:, 1]
    e0, s0 = E[:, 0, :, 0], E[:, 0, :, 1]
    d = (E[:, 1, :, 0]-e0)/s0
    c = np.where(np.isfinite(d), np.abs(d) <= 1.96*E[:, 1, :, 2]/s0+TOL, np.nan)
    out = [np.sqrt(np.nanmean(d**2, 0)), np.nanmean(c, 0)]
    return out if G is None else out+list(interval(G[..., 0, :], e0, s0)[:2])


def penalty_distance(study, factor, model):
    """Distance of later models (model 0: logistic regression, 1: gradient boosting) to those of the original
    data, in percentage points."""
    z = merge(f"penalty_risk/{study}-{factor:g}-*.npz" if factor != 1 else f"risk/{study}-*.npz")
    return 100*z["D"][:, model, [str(m) for m in z["models"]].index(PTC), 4].mean()


def weight_run(kind, study, weight):
    """Deviations of PTC with another weight of the recorded variables in the choice of the totals, for the
    same replicates of the stress test with every weight. kind: planned or unplanned"""
    if kind == "planned":
        if weight in (0, .25):
            z = run("main", study, "strong_and_unstored")
            E = z.E[:len(merge(f"weight_planned/{study}-0.1-*.npz")["E"]),
                [0, z.methods.index(PTC if weight else PLANNED)]]
        else:
            E = merge(f"weight_planned/{study}-{weight:g}-*.npz")["E"][:, [0, 2]]
    else:
        z = merge(f"unplanned/{study}-*.npz" if weight in (0, .25) else f"weight_unplanned/{study}-*.npz")
        E = z["E"][:, [0, 1+int(np.flatnonzero(np.isclose(z["parts"].astype(float), weight))[0])]]
    return np.sqrt(np.nanmean(((E[:, 1, :, 0]-E[:, 0, :, 0])/E[:, 0, :, 1])**2, 0))


@functools.lru_cache(None)
def exact():
    """The smallest possible value of the criterion of Theorem 2 for every data set (exact.py)."""
    return json.load(open(R+"exact.json"))


@functools.lru_cache(None)
def facts():
    """Facts about the data sets, with the mean number of the feature totals of PTC in the 15% scenario."""
    D = json.load(open(R+"facts.json"))
    for s in D:
        if run("main", s, "strong"):
            D[s]["totals"] = run("main", s, "strong").number(PTC)
    return D
