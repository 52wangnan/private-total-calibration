"""Quantities that the text quotes.   Every marker <<expression>> in the source files of the text is evaluated
with the functions of this file (fill.py)."""
import numpy as np
from collect import *
from registry import registry, registry_odds, women, women_noise
from tables import deviations
ALL5, SMALL4, ICU = STUDIES, ("survey", "rand", "ppi", "albumin"), ("ppi", "albumin", "eicu")
FIVE, FIFTEEN, UNEXPECTED = SCENARIOS
WORDS = "no one two three four five six seven eight nine ten eleven twelve".split()


def w(k):
    k = int(k)
    return WORDS[k] if 0 <= k < 13 else str(k)


def none(k):
    return "none" if int(k) == 0 else w(k)


def W_(k):
    s = w(k)
    return s[0].upper()+s[1:]


def f0(x):
    return f"{x:.0f}"


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def pc(x):
    return f"{100*x:.0f}"


def pc1(x):
    return f"{100*x:.1f}"


def n(x):
    return f"{int(round(x)):,}".replace(",", "{,}") if x >= 10000 or True else str(x)


def lo_hi(v, f=f2):
    a, b = f(min(v)), f(max(v))
    return a if a == b else f"{a} to {b}"


# main comparison
# ------------------------------------------------------------------------------------------------------------------------
DIRECT = "direct release"


def direct(s):
    return best_generated(s, DIRECT)


def direct_type(k, studies=ALL5):
    """Deviations of the direct release for one type of results, with the version that is most accurate for
    this type in each data set. k: 1 for regression coefficients and adjusted effects, 0 for the others."""
    out = []
    for s in studies:
        q = regression((s,)) == bool(k)
        out.append(min((d[q] for d in generated(s)[DIRECT].values()), key=lambda d: d.mean()))
    return np.concatenate(out)


def dev(rule, m, studies=ALL5):
    return np.concatenate([best_generated(s, m)[1] if m in BASIC else run("main", s, rule).deviation[m]
        for s in studies])


def mean(rule, m, studies=ALL5):
    return float(dev(rule, m, studies).mean())


def top(rule, m, studies=ALL5):
    return float(dev(rule, m, studies).max())


def over(rule, m, studies=ALL5):
    return above(dev(rule, m, studies))


def which(rule, m):
    return [(s, run("main", s, rule).names[j], float(run("main", s, rule).deviation[m][j])) for s in ALL5
        for j in range(12) if run("main", s, rule).deviation[m][j] > 1]


# regression coefficients and adjusted effects, as opposed to averages, differences and ratios
def regression(studies=ALL5):
    return np.array([("log " in k and " ratio" in k) or "slope" in k or "adjusted" in k for s in studies
        for k in run("main", s, FIFTEEN).names])


def one(s, rule, m, name):
    x = run("main", s, rule)
    return float(x.deviation[m][x.names.index(name)])


def cover(rule, m, L=1., studies=ALL5):
    X = [run("main", s, rule) for s in studies]
    return pool(X, m, "cover") if L == 1 else pooled(X, m, L)[0]


def half(rule, m, L=2., studies=ALL5):
    return pooled([run("main", s, rule) for s in studies], m, L)[1]


def width(rule, m, L=2., studies=ALL5):
    return pooled([run("main", s, rule) for s in studies], m, L)[2]


def bound(s, m):
    return run("main", s, FIFTEEN).bound(m)


@functools.lru_cache(None)
def person(s, factor):
    """Criterion of PTC if the contributions of the artificial person are factor times those of a random
    person of the pilot sample."""
    z = np.load(files(f"person/{s}.npz")[0], allow_pickle=True)
    return float(z["V"].mean(0)[list(z["factors"]).index(factor)])


def assumed(s):
    """Relative increase of the criterion if the features are chosen for a share of 5% or 20% or for the
    factor 1.5 or 3 instead of 10% and 2."""
    z = np.load(files(f"person/{s}.npz")[0], allow_pickle=True)
    return z["A"].mean(0)/person(s, 3)-1


# smallest possible value of the criterion
def least(s):
    return exact()[s]["value"]


# relative distance to the lower bound
def certified():
    return max(v["value"]/v["lower"]-1 for v in exact().values())


def unexplained(s, m=PTC, scale=1.):
    """Share of the variance of the contributions that the stored features leave unexplained, for every
    planned result."""
    x = run("main", s, FIFTEEN)
    return scale*np.nanmean(x.z["B"][:, x.methods.index(m)-2, :, 1], 0)


def number(s, m):
    return run("main", s, FIFTEEN).number(m)


def reps(s, kind="main", tag=FIFTEEN):
    return run(kind, s, tag).reps


def count(kind, s):
    return merge(f"{kind}/{s}-*.npz")["reps"]


# side experiments
# -----------------------------------------------------------------------------------------------------------------------
def side(kind, tag, m, studies=ALL5):
    return np.concatenate([run(kind, s, tag).deviation[m] for s in studies])


def side_range(kind, tag, m, L=2., studies=ALL5):
    return pooled([run(kind, s, tag) for s in studies], m, L)


@functools.lru_cache(None)
def strength(s, tag):
    return merge(f"strength/{s}-{tag}-*.npz")


@functools.lru_cache(None)
def worst(s):
    """Least favourable reasons: arrays (replicates, results, 9) and the shift of the original results in
    standard errors."""
    F = files(f"worst/{s}-*.npz")
    Z = [np.load(f, allow_pickle=True) for f in F]
    r = min(len(z["T"]) for z in Z)
    return np.concatenate([z["T"][:r] for z in Z], 1), np.concatenate([z["shift"] for z in Z])


@functools.lru_cache(None)
def box(s):
    Z = [np.load(f, allow_pickle=True) for f in files(f"box/{s}-*.npz")]
    return {k: np.concatenate([z[k] for z in Z]) for k in ("B", "G", "E", "T", "factors")}


@functools.lru_cache(None)
def unplanned(s):
    return merge(f"unplanned/{s}-*.npz")


@functools.lru_cache(None)
def waves(s, rule=""):
    return merge(f"waves/{s}{rule}-*.npz")


@functools.lru_cache(None)
def risk(s):
    return merge(f"risk/{s}-*.npz")


@functools.lru_cache(None)
def attack(s, eps=1.):
    """Shares of correct answers of an informed observer: {column: value}; 'largest' refers to the presence of
    one person."""
    z = np.load(files(f"attack/{s}.npz")[0], allow_pickle=True)
    row = z["rows"][[float(r[0]) for r in z["rows"]].index(float(eps))]
    out = {}
    for k, v in zip(z["columns"], row):
        out.setdefault(str(k), float(v))
    return out


def linear_women(L=2.):
    """Range of the difference among women by the influence function (without the terms of second order)."""
    from registry import N, ODDS, SHARE
    from scipy.optimize import linprog
    cell = np.repeat(np.arange(4), 2)
    female = np.tile([1., 0.], 4)
    p = np.repeat(N/N.sum(), 2)/2
    q = SHARE*ODDS/(ODDS@N/N.sum())
    left = p*(1-q[cell])
    v = (q/(1-q))[cell]
    new, sick = cell < 2, np.isin(cell, (0, 2))
    r1, r0 = N[0]/N[:2].sum(), N[2]/N[2:].sum()
    psi = female*np.where(new, (sick-r1)/(p*female*new).sum(), -(sick-r0)/(p*female*~new).sum())
    A = (cell == np.arange(4)[:, None])*left
    e = 100*(r1-r0)
    up = [-linprog(-s*left*psi, A_eq=A, b_eq=np.zeros(4), bounds=list(zip(-(1-1/L)*v, (L-1)*v))).fun
        for s in (1., -1.)]
    return e-100*up[1], e+100*up[0]


# choice of the totals (Section 5.3)
# --------------------------------------------------------------------------------------------------------
CHOICES = (COUNTS, EXPECTED, SELECTED, SINGLE, PTC)


# mean half width of the ranges (without random error)
def ranges(s, m, rule=FIFTEEN):
    return float(run("main", s, rule).range(m)[2].mean())


def agreement(s, rule=FIFTEEN):
    """Rank correlation between the criterion and the half width of the ranges over the five choices of the
    totals."""
    from scipy.stats import spearmanr
    return float(spearmanr([bound(s, m) for m in CHOICES], [ranges(s, m, rule) for m in CHOICES])[0])


def pilot_dev(kind, tag):
    return np.concatenate([(run("main", s, UNEXPECTED) if kind == "main"
        else run(kind, s, tag)).deviation[PTC] for s in ALL5])


def pilot_bound(kind, tag, s):
    return (run("main", s, UNEXPECTED) if kind == "main" else run(kind, s, tag)).bound(PTC)


def pilot_cover(kind, tag):
    return pooled([(run("main", s, UNEXPECTED) if kind == "main" else run(kind, s, tag)) for s in ALL5], PTC,
        2.)[0]


def spare(part, what="deviation", studies=ALL5):
    """Results that were not planned. part: 0 without, 1 with the recorded variables; what: deviation, cover
    or half; one value per result."""
    out = []
    for s in studies:
        z = unplanned(s)
        e0, s0 = z["E"][:, 0, :, 0], z["E"][:, 0, :, 1]
        if what == "deviation":
            out.append(np.sqrt(np.nanmean(((z["E"][:, 1+part, :, 0]-e0)/s0)**2, 0)))
        else:
            c, h, _ = interval(z["G"][:, part, :, 0], e0, s0)
            out.append(c if what == "cover" else h)
    return np.concatenate(out)


# the unexpected reason in the stress test (Section 5.3)
# ---------------------------------------------------------------------------------
# which of the results contain the unexpected reason itself?
def involved(studies=ALL5):
    return np.concatenate([holds_reason(s) for s in studies])


# which results follow from the counts alone?
def by_counts(studies=ALL5):
    return np.concatenate([unexplained(s, COUNTS) < 1e-9 for s in studies])


# which results follow from the stored totals of PTC?
def follows(studies=ALL5):
    return np.concatenate([run("main", s, FIFTEEN).range(PTC)[2] < 1e-9 for s in studies])


def absent(version, what="deviation", L=2., studies=ALL5):
    """Third scenario if the results that contain the unexpected reason were not planned. version: a method,
    or PTC_BLIND, SELECTED_BLIND, SINGLE_BLIND if the reason had not been recorded either; what: deviation,
    cover or half; one value per result."""
    return np.concatenate([absent_run(s, version, what, L) for s in studies])


# penalty of the weights (Section S5)
# -----------------------------------------------------------------------------------------------------------
def penalty(kind, factor, what=0, studies=ALL5):
    """PTC with a penalty of factor times the variance of the noise. kind: planned or unplanned; what: 0
    deviation, 1 coverage for L=1, 2 coverage and 3 half width for L=2 (unplanned results); one value per
    result."""
    return np.concatenate([penalty_run(kind, s, factor)[what] for s in studies])


# PTC with another weight of the recorded variables: deviations of the planned or unplanned results
def weighted(kind, weight, studies=ALL5):
    return np.concatenate([weight_run(kind, s, weight) for s in studies])


# lower bound of the factor L if the stored totals contain all reasons
def penalty_lhat(s, factor):
    return merge(f"penalty_strength/{s}-{factor}-*.npz")["T"][:, 1]


def penalty_risk(factor, model=0, studies=ALL5):
    return np.array([penalty_distance(s, factor, model) for s in studies])


# precision of the simulation
# --------------------------------------------------------------------------------------------------------------
def mc(rule, m, other=None, studies=ALL5):
    """Monte Carlo error of the mean deviation of the 60 results, or of the difference between two methods in
    the same replicates."""
    v = 0.
    for s in studies:
        x = run("main", s, rule)
        part = lambda k: (x.raw[k]**2/(2*x.deviation[k])).sum(1)
        d = part(m)-(part(other) if other else 0.)
        v += d.var(ddof=1)/len(d)
    return float(np.sqrt(v))/len(dev(rule, m, studies))


# largest Monte Carlo error of a mean deviation in the main comparison
def mc_max():
    return max(mc(r, m) for r in SCENARIOS for m in (NONE, COVARIATES, COUNTS, EXPECTED, SELECTED, SINGLE,
        PLANNED, PTC))


# intervals and strength (Section 5.4)
# -------------------------------------------------------------------------------------------------------
def hidden(s, L=2):
    """Least favourable reasons: coverage of the intervals without (L=1) and with (L=2) unstored reasons for
    every result that the reasons can move."""
    T, shift = worst(s)
    T = T[:, np.abs(shift[:, 0]) > .01]
    d, sd, lo, hi, a, b = np.moveaxis(T[..., :6], -1, 0)
    return ((np.abs(d) <= 1.96*sd+TOL) if L == 1 else (lo-1.96*a <= TOL) & (hi+1.96*b >= -TOL)).mean(0)


def direct_interval(k, what="cover"):
    """Direct release for one type of results (see direct_type): coverage or half width of its intervals, one
    value per result."""
    out = []
    for s in ALL5:
        q = regression((s,)) == bool(k)
        D = generated(s)[DIRECT]
        v = min(D, key=lambda v: D[v][q].mean())
        out.append(direct_range(s, v)[0 if what == "cover" else 1][q])
    return np.concatenate(out)


def hidden_shift(s):
    return np.abs(worst(s)[1][:, 0])


def lhat(s, tag="unstored-1"):
    return strength(s, tag)["T"][:, 1]


def test_rejects(s, tag="unstored-1"):
    return float((strength(s, tag)["T"][:, 0] < .05).mean())


def rule_cover(s, tag="unstored-1", rule=True):
    """Coverage of every result with the factor max(2, bound), or without unstored reasons."""
    z = strength(s, tag)
    e, sd = z["E"][:, 0, :, 0], z["E"][:, 0, :, 1]
    return (interval(z["G"], e, sd)[0] if rule else (np.abs(z["E"][:, 1, :, 0]-e) <= 1.96*z["E"][:, 1, :, 2]
        +TOL*sd).mean(0))


def rule_half(s, tag="unstored-1"):
    z = strength(s, tag)
    return interval(z["G"], z["E"][:, 0, :, 0], z["E"][:, 0, :, 1])[1]


def boxed(s, kind=0):
    """Bounded weights: half width of the intervals in standard errors (mean over the results), share of the
    cases with an interval that contains the original result, factor. kind: 0 smallest possible factor, 1
    factor of 99% of the people."""
    from scipy.stats import norm
    z = box(s)
    B, E = z["B"][:, :, kind], z["E"]
    lo, hi, a, b, _ = np.moveaxis(B, -1, 0)
    q = norm.isf(.0125)
    e0, se = E[..., 0], E[..., 1]
    return float(np.nanmean((hi-lo+q*(a+b))/2/se)), float(((lo-q*a <= e0) & (e0 <= hi+q*b)).mean()), float(
        z["factors"][:, kind].mean())


def ours(s, L=2.):
    """PTC in the same replicates: half width and coverage."""
    z = box(s)
    l = (1., 1.5, 2., 3., 4.).index(L)
    G, E = z["G"][:, :, l], z["E"]
    lo, hi, a, b = np.moveaxis(G, -1, 0)
    e0, se = E[..., 0], E[..., 1]
    return float(((hi-lo+1.96*(a+b))/2/se).mean()), float(
        ((lo-1.96*a <= e0+TOL*se) & (e0-TOL*se <= hi+1.96*b)).mean())


# settings (Section 5.5)
# ---------------------------------------------------------------------------------------------------------------------
ROUNDS = (0, 2, 4, 6, 8, 10)


def rounds(m):
    return [float(late(m, k).mean()) for k in range(len(ROUNDS))]


def setting(kind, v, m, studies=ALL5):
    X = [run("parts", s, "") if v == 1 else run(kind, s, f"{v:g}") for s in studies]
    return pool(X, m)


def late(m, k=-1, what="deviation"):
    """The 60 results after repeated rounds. k: index of the round (0, 2, 4, 6, 8, 10)."""
    out = []
    for s in ALL5:
        z = merge(f"waves/{s}-*.npz")
        E = z["E"]
        i = [str(x) for x in z["methods"]].index(m)
        e0, s0 = E[:, 0, 0, :, 0], E[:, 0, 0, :, 1]
        d = (E[:, k, i, :, 0]-e0)/s0
        out.append(np.sqrt(np.nanmean(d**2, 0)) if what == "deviation"
            else np.nanmean(np.abs(d) <= 1.96*E[:, k, i, :, 2]/s0+TOL, 0))
    return np.concatenate(out)


def noise(eps):
    """Standard deviation of the noise of PTC."""
    from ptc import noise_multiplier
    return 2**.5*noise_multiplier(eps, 1e-6)
REASON_TAGS = ("random", "age_and_sex", "severity", "extremes", "outcome", "treatment_and_outcome",
    "outcome_and_severity", "outcome_and_two_covariates", "unstored")


def single(tag, m, studies=ALL5):
    return np.concatenate([run("reasons", s, tag).deviation[m] for s in studies])


def single_over(m):
    return sum(above(single(t, m)) for t in REASON_TAGS)


def recorded(m):
    return run("recorded", "rand").deviation[m]


def recorded_close():
    """Share of the cases in which the corrected and the uncorrected result after the recorded departures
    differ by at most 1.96 standard errors of the corrected one."""
    z = run("recorded", "rand")
    E = z.z["E"]
    i, j = z.methods.index(NONE), z.methods.index(PTC)
    return float(np.nanmean(np.abs(E[:, i, :, 0]-E[:, j, :, 0]) <= 1.96*E[:, j, :, 2]+TOL*z.s0))


def risk_distance(m, model=0, studies=ALL5):
    """Root mean squared difference between the predicted risks and those of the model of the original data in
    percentage points. model: 0 logistic regression, 1 gradient boosting."""
    return np.array([100*risk(s)["D"][:, model, [str(a) for a in risk(s)["models"]].index(m), 4].mean()
        for s in studies])


def random_distance(model=0, studies=ALL5):
    """The same distance if the same share of the people requests erasure at random and the remaining records
    are weighted to the counts."""
    return np.array([100*(z := merge(f"risk_random/{s}-*.npz"))["D"][:, model,
        [str(a) for a in z["models"]].index(COUNTS), 4].mean() for s in studies])


def auc(m, model=0, studies=ALL5):
    return np.array([risk(s)["D"][:, model, [str(a) for a in risk(s)["models"]].index(m), 3].mean()
        for s in studies])


def risk_error(m, model=0, measure=0, studies=ALL5):
    """Absolute mean error of the predicted risk in percentage points. model: 0 logistic regression, 1
    gradient boosting; measure: 0 all people, 1 the tenth with the highest predictions."""
    return np.array(
        [100*abs(risk(s)["D"][:, model, [str(a) for a in risk(s)["models"]].index(m), measure].mean())
        for s in studies])
