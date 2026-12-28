"""Merges the chunks of the experiments and computes the summaries used in the tables and figures."""
import ast, glob, os, json, sys, warnings, numpy as np
warnings.filterwarnings("ignore", "Mean of empty slice|All-NaN|invalid value|divide by zero")
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.environ.get("RESULTS", os.path.join(HERE, "..", "results")), "")
STUDIES = ("survey", "rand", "ppi", "albumin", "eicu")
LABEL = dict(survey="Survey", rand="RAND", ppi="ICU drug", albumin="ICU albumin", eicu="ICU benchmark")
# deviations of less than TOL standard errors count as zero: without noise, results from the stored totals
# agree with the original ones up to numerical errors
SHARE = dict(moderate=.05, strong=.15)
TOL = 1e-3


def merge(pattern):
    """Joins the chunks of one setting. They must agree in everything except the seed, and no replicate may
    occur twice."""
    fs = [f for f in sorted(glob.glob(R+pattern)) if ".part" not in f]
    if not fs:
        return None
    Z = [np.load(f, allow_pickle=True) for f in fs]
    out = {k: Z[0][k] for k in Z[0].files}
    O = [ast.literal_eval(str(z["setting"])) for z in Z]
    for z, o in zip(Z, O):
        assert {**o, "seed": 0, "reps": 0} == {**O[0], "seed": 0,
            "reps": 0} and all(np.array_equal(z[k], out[k])
            for k in ("names", "methods", "kinds", "truth", "models")
            if k in out), ("chunks do not belong together", pattern)
    assert len(set().union(*[range(o["seed"], o["seed"]+o["reps"]) for o in O])) == sum(o["reps"]
        for o in O) == sum(len(z["E" if "E" in out else "D"])
        for z in Z), ("a replicate is missing or occurs twice", pattern)
    for k in ("E", "pv", "p", "D"):
        if k in out and np.ndim(out[k]):
            out[k] = np.concatenate([z[k] for z in Z])
    return out


def gm(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


class Run:
    """One setting of the main comparison. rel[method]: root mean squared error of every analysis relative to
    that of the original data; cover[method]: coverage of the 95% interval; original[method]: coverage of the
    original result; bias[method] and distance[method]: bias, and root mean squared deviation from the
    original result, in standard errors of the original result."""

    def __init__(self, z):
        self.methods = [str(m) for m in z["methods"]]
        self.names = [str(a) for a in z["names"]]
        self.kinds = np.array(z["kinds"]).astype(str)
        self.E, self.truth = z["E"], z["truth"]
        self.pv = z["pv"] if "pv" in z else None
        self.reps = len(self.E)
        D = self.E[..., 0]-self.truth
        self.D = D
        gaps = [m for i, m in enumerate(self.methods) if 0 < np.isnan(D[:, i]).mean() < 1]
        if gaps:
            print("WARNING: missing estimates of", gaps, file=sys.stderr)
        rm = np.sqrt(np.nanmean(D**2, 0))
        self.rel = {m: rm[i]/rm[0] for i, m in enumerate(self.methods) if np.isfinite(rm[i]).any()}
        ok = lambda a, b: np.where(np.isfinite(a) & np.isfinite(b), np.abs(a) < b, np.nan)
        self.cover = {m: np.nanmean(ok(D[:, i], 1.96*self.E[:, i, :, 1]), 0) for i,
            m in enumerate(self.methods) if m in self.rel}
        self.original = {m: np.nanmean(ok(self.E[:, i, :, 0]-self.E[:, 0, :, 0],
            1.96*self.E[:, i, :, 2]+TOL*self.E[:, 0, :, 1]), 0) for i,
            m in enumerate(self.methods) if m in self.rel}
        self.position = {m: i for i, m in enumerate(self.methods)}
        self.bias = {m: np.nanmean(D[:, i], 0)/np.nanstd(D[:, 0], 0) for i,
            m in enumerate(self.methods) if m in self.rel}
        self.distance = {m: np.sqrt(np.nanmean((self.E[:, i, :, 0]-self.E[:, 0, :, 0])**2, 0))/rm[0] for i,
            m in enumerate(self.methods) if m in self.rel}

    def join(self, other, suffix=""):
        """Takes over the methods of a run with the same original data; their names get the suffix. Both runs
        must agree in the original results."""
        if other is None:
            return self
        assert self.names == other.names and self.reps == other.reps and np.array_equal(self.E[:, 0],
            other.E[:, 0], equal_nan=True), "runs with different cohorts"
        for o in other.methods:
            m = o+suffix
            if o in ("original cohort", "remaining records") or m in self.rel or o not in other.rel:
                continue
            self.position[m] = self.E.shape[1]
            self.methods.append(m)
            self.E = np.concatenate([self.E, other.E[:, other.position[o]][:, None]], 1)
            self.D = np.concatenate([self.D, other.D[:, other.position[o]][:, None]], 1)
            for k in ("rel", "cover", "original", "bias", "distance"):
                getattr(self, k)[m] = getattr(other, k)[o]
        return self

    def sel(self, kind):
        return (self.kinds == kind if isinstance(kind, str) else np.isin(self.names, list(kind))
            if kind is not None else np.ones(len(self.names), bool))

    def g(self, m, kind=None):
        return gm(self.rel[m][self.sel(kind)]) if m in self.rel else np.nan

    def worst(self, m, kind=None):
        return float(np.nanmax(self.rel[m][self.sel(kind)])) if m in self.rel else np.nan

    def c(self, m, kind=None, low=False, original=False):
        v = (self.original if original else self.cover)[m][self.sel(kind)]
        return float(np.nanmin(v) if low else np.nanmean(v))

    def error(self, m, kind=None):
        """Monte Carlo error of the average relative error (delta method)."""
        k = self.sel(kind)
        A, O = self.D[:, self.methods.index(m)][:, k]**2, self.D[:, 0][:, k]**2
        u = .5*(A/np.nanmean(A, 0)-O/np.nanmean(O, 0)).mean(1)
        return self.g(m, kind)*float(np.nanstd(u, ddof=1))/self.reps**.5

    def ratios(self, m, other):
        """Errors of method m relative to another method, analysis by analysis, and the Monte Carlo errors of
        their logarithms (delta method)."""
        A, O = self.D[:, self.methods.index(m)]**2, self.D[:, self.methods.index(other)]**2
        a, o = np.nanmean(A, 0), np.nanmean(O, 0)
        return np.sqrt(a/o), .5*np.nanstd(A/a-O/o, 0, ddof=1)/self.reps**.5

    def against(self, m, other):
        """Numbers of analyses in which method m has a smaller and a larger error than the other method,
        beyond the 95% Monte Carlo interval."""
        q, e = self.ratios(m, other)
        return int((np.log(q)+1.96*e < 0).sum()), int((np.log(q)-1.96*e > 0).sum())


def run(kind, study, tag):
    z = merge(f"{kind}/{study}-{tag}-*.npz")
    return Run(z) if z is not None else None


def recorded():
    z = merge("recorded/rand-*.npz")
    return Run(z) if z is not None else None


def prediction():
    f = R+"prediction.json"
    return json.load(open(f)) if os.path.exists(f) else {}


def sweeps(study):
    f = R+f"sweeps_{study}.json"
    return json.load(open(f)) if os.path.exists(f) else None
