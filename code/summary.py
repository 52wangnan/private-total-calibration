"""Sentences of the paper and of its supplement that quote numbers, filled in from the result files.  usage:
summary.py

Every function computes the numbers of one part of the text; in the sentences, @ stands for a number. What a
sentence states in words is checked by an assertion."""
import functools, json, sys, warnings, numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
from collect import *
from figures import rounds, simulated, theory
from leaving import RULES
from mst import zcdp
from ptc import noise_multiplier
from tables import all_results, checked, pick, registry, results, weaker, REASONS, VERSIONS
warnings.filterwarnings("ignore")

NONE, COUNTS, CLASSES, PTC, ADDED, WEIGHTS = ("remaining records", "noisy counts", "finer noisy counts",
    "PTC", "PTC after repair", "covariate weights")
FIVE, FIFTEEN = "moderate", "strong"
TOTALS, RECORDS = "planned", "unplanned"
ICU = ("ppi", "albumin", "eicu")
RATING, SLOPE = "log odds ratio, marriage rating", "slope of the predicted risk"
F = json.load(open(R+"facts.json"))
TAU = noise_multiplier(1., 1e-6)
SIGMA = 2**.5*TAU
SENTENCES, PARTS = [], []
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def part(f):
    PARTS.append(f)
    return f


def say(where, text, *values):
    """Adds a sentence of the file where; every @ is replaced by the next value."""
    p = text.split("@")
    assert len(p) == len(values)+1, text
    SENTENCES.append((where, "".join(a+b for a, b in zip(p, [*map(str, values), ""])), len(values)))


def n(x):
    return f"{x:,}".replace(",", "{,}")


def f0(x):
    return f"{x:.0f}"


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def pc(x):
    return f"{100*x:.0f}"


def span(v, f=f2):
    return f(min(v)), f(max(v))


def above(d):
    return int((d > 1).sum())


def word(k):
    return WORDS[k]


@functools.lru_cache(None)
def main(rule):
    return [run("main", s, rule) for s in STUDIES]


@functools.lru_cache(None)
def reason(r):
    return [run("reasons", s, r) for s in STUDIES]


def pool(X, m, what="distance"):
    return np.concatenate([getattr(x, what)[m] for x in X])


def kinds():
    return np.concatenate([x.kinds for x in main(FIFTEEN)])


def dev(rule, m, kind=None):
    d = all_results(rule, m)
    return d if kind is None else d[kinds() == kind]


def names(X, m):
    return [(s, x.names[j]) for s, x in zip(STUDIES, X) for j in range(12) if x.distance[m][j] > 1]


def one(x, m, name, what="distance"):
    return float(getattr(x, what)[m][x.names.index(name)])


# ---------------------------------------------------------------- the registry of Section 1 and the constants
# of Sections 3 and 4
def example(share, N=10000, p1=.10, p0=.08, odds=4.):
    """Expected values after an erasure of this share: probability of a request, risks, difference between the
    treatments."""
    q = share*2*N/(N*p1*odds+2*N-N*p1)
    a, b = N*p1*(1-odds*q), N*(1-p1)*(1-q)
    rho = (N*p1*odds*q+N*(1-p1)*q)/N
    risk = a/(a+b)
    return dict(q=q, kept=a, share=rho, risk=risk, erased=N*p1*odds*q/(N*rho), difference=risk-p0)


@part
def the_registry():
    e = example(.05)
    gap = e["erased"]-e["risk"]
    bias = e["share"]*gap
    se = (.1*.9/1e4+.08*.92/1e4)**.5
    noise = lambda s: s*((.9**2+.1**2)/1e8+(.92**2+.08**2)/1e8)**.5
    say("sec_intro",
        r"Complications occurred in @\% of the first group and in @\% of the second, a difference of @ percentage points.", 10, 8, f1(2.))
    say("sec_intro", r"four times as often as the others (@ compared with @\%)", f1(400*e["q"]),
        f1(100*e["q"]))
    say("sec_intro", r"the remaining records show a difference of @ instead of @ percentage points",
        f1(100*e["difference"]), f1(2.))
    say("sec_intro",
        r"@ of the 1{,}000 patients with a complication after the new treatment remain in the registry. Each of them receives a weight of about $1{,}000/@=@$ and every other patient one of about @, so that the difference between the treatments is again close to @ percentage points", f0(e["kept"]), f0(e["kept"]), f2(1000/e["kept"]), f2(1/(1-e["q"])), f1(2.))
    say("sec_method",
        r"@\% of the patients with the new treatment request erasure. The risk of a complication is @\% among them and @\% among those who remain, so that the remaining records understate this risk by $@\times@=@$ percentage points", f2(100*e["share"]), f1(100*e["erased"]), f1(100*e["risk"]), f"{e['share']:.4f}", f1(100*gap), f1(100*bias))
    say("sec_method",
        r"the unavoidable share is $e^{-1}=@\%$ of the largest possible bias $\rho\gamma$, however many records remain. For the risk under the new treatment in the registry, this is at least @ percentage points.", pc(np.exp(-1)), f2(np.floor(1e4*bias*np.exp(-1))/100))
    say("sec_method",
        r"a standard error of @ percentage points with the counts only and of @ points with covariate totals. By contrast, the sampling of the patients causes a standard error of @ points.", f2(100*noise(TAU)), f2(100*noise(SIGMA)), f2(100*se))


@part
def protection():
    say("sec_method", r"no event becomes more than $e=@$ times as probable", f1(np.e))
    z = np.load(R+"tradeoff.npz")
    q = z["table"][z["name"] == "1"]
    at = q[np.isclose(q[:, 0], 1e5)][0]
    rg = float(z["rho"]*z["gamma"])
    say("sec_method",
        r"With all erased records hidden as a group, it stays at @ for every number of people, and by part~(a) no method can reduce it below @. With every single person hidden, it falls in inverse proportion to this number and is @ among 100{,}000 people.", f2(rg), f"{np.floor(1000*rg*np.exp(-1)*(1-2e-6))/1000:.3f}", f"{at[5]:.6f}")
    say("sec_method", r"decreases with the square root of the number of people and is still @ there",
        f"{.5/1e5**.5*(2/np.pi)**.5:.4f}")
    say("sec_method",
        r"For $\varepsilon=1$ and $\delta=10^{-6}$ we have $\tau=@$ and $\sigma=@$. Thus, a count of 1{,}000 people is changed by about six, and so is a count of 100{,}000. With counts alone, one record changes a single number, and $\sigma=\tau=@$ is enough.", f2(TAU), f2(SIGMA), f2(TAU))
    say("sec_method",
        r"the decision is correct with a probability of at most @ for $\varepsilon=1$ and $\delta=10^{-6}$",
        f2(norm.cdf(1/(2*TAU))))
    say("proofs",
        r"is correct with a probability of at most $\Phi(1/\sigma)$ without check totals, which is @ for $\sigma=@$", f2(norm.cdf(1/SIGMA)), f2(SIGMA))
    say("sec_method", r"and for ten people, the probability of a correct decision can reach @.",
        f2(norm.cdf(10/(2*TAU))))
    say("sec_method", r"They raise the standard deviation of the noise further to @.", f2(3**.5*TAU))
    say("proofs", r"jointly satisfy Definition~\ref{def:erasure} with $\varepsilon=@$ and the same $\delta$",
        f2(np.ceil(100*brentq(lambda e: noise_multiplier(e, 1e-6)-TAU/2**.5, 1, 3))/100))
    say("sec_end", r"which is @ for $n_c=150$", f2((1+SIGMA**2/150)**.5))
    say("sec_end",
        r"with 150 people in the smallest cell, the noise raises the standard error of a risk by about @\%",
        pc((1+SIGMA**2/150)**.5-1))
    say("supplement",
        r"With PTC and $\varepsilon=1$, it is correct with a probability of at most @, whereas differential privacy with the same $\varepsilon$ permits up to @. For ten people whose records are erased together, the probability with PTC is @,", f2(norm.cdf(1/(2*TAU))), f2(1/(1+np.exp(-1))), f2(norm.cdf(10/(2*TAU))))
    say("supplement", r"which raises the standard deviation of the noise of all totals to @.", f2(3**.5*TAU))
    say("supplement", r"All totals carry noise with a standard deviation of @.", f2(3**.5*TAU))


@part
def observer():
    Z = [np.load(R+f"attack/{s}.npz", allow_pickle=True) for s in STUDIES]
    c = [str(x) for x in Z[0]["columns"]]
    A = {e: np.array([z["rows"][np.isclose(z["rows"][:, 0], e)][0] for z in Z]) for e in (.25, 1, 4)}
    p, p10, o, o10 = [c.index(x) for x in ("presence, one leaver", "presence, ten leavers",
        "outcome, one leaver", "outcome, ten leavers")]
    a = lambda e, i: span(A[e][:, i])
    assert len(set(a(1, p))) == len(set(a(.25, p))) == 1
    say("supplement",
        r"was correct with a probability of @ on average and of @ for the most unusual record. The decision on which of two outcomes a known person had was correct with a probability of @ to @ on average and of @ at most. For ten people with the same record, these means rise to between @ and @ and to between @ and @.", a(1, p)[0], f2(A[1][:, p+1].max()), *a(1, o), f2(A[1][:, o+1].max()), *a(1, p10), *a(1, o10))
    say("supplement", r"the mean probability is @ with $\varepsilon=0.25$ and @ to @ with $\varepsilon=4$",
        a(.25, p)[0], *a(4, p))
    ten = {(r, m): [gm(sweeps(s)["ten"][r][m]["rel"]) for s in STUDIES] for r in SHARE for m in (PTC, NONE)}
    less = lambda r: [a < b for a, b in zip(ten[r, PTC], ten[r, NONE])]
    assert less(FIFTEEN) == [True, False, True, True, True] and less(FIVE) == [False, False, True, False,
        True]
    say("supplement",
        r"then predicts mean relative errors between @ and @ in the 15\% scenario, which are smaller than those without a correction in all data sets except RAND", *span(ten[FIFTEEN, PTC]))


# ---------------------------------------------------------------- Section 5.1, Appendix B and Sections S2 to
# S4
@part
def data_sets():
    size = [F[s]["n"] for s in STUDIES]
    stored = [F[s]["cells"]+F[s]["covariate_totals"] for s in STUDIES]
    finer = [F[s]["finer"] for s in STUDIES]
    say("abstract",
        r"in five health and survey data sets (@ to @ people) and repeated twelve analyses in each",
        *span(size, "{:,}".format))
    assert all(len(F[s]["rows"]) == 12 for s in STUDIES)
    say("sec_exp", r"The first one is a survey of @ employed women", n(F["survey"]["n"]))
    say("sec_exp", r"compares the deaths in @ hospitals of the eICU database", F["eicu"]["groups"])
    say("sec_exp", r"together @ to @ totals", min(stored), max(stored))
    say("sec_exp", r"every stored total carries noise with a standard deviation of @.", f2(SIGMA))
    v = lambda o, t, x: np.exp(RULES[FIVE](o, t, x, 0, 0))
    assert np.isclose(v(1, 0, 0), v(0, 1, 0))
    say("sec_exp",
        r"each multiply the odds of a request by @, and every standard deviation of severity multiplies them by @", f1(v(1, 0, 0)), f2(v(0, 0, 1)))
    b = [100*F[s]["leave"][FIFTEEN]["both"] for s in STUDIES]
    say("sec_exp",
        r"with stronger influences, so that @ to @\% of the treated people with the outcome request erasure",
        *span(b, f0))
    reps = {k: [merge(f"{k}/{g}-*.npz") for g in sorted(
        {os.path.basename(f).rsplit("-", 1)[0] for f in glob.glob(R+k+"/*.npz") if ".part" not in f})]
        for k in ("main", "reasons", "histograms", "both", "standard", "eps", "size", "stored", "strength",
        "waves_each", "waves", "waves_true", "check", "weaker", "recorded", "extra", "living", "risk",
        "risk_random")}
    c = {k: sorted({len(z["E" if "E" in z else "D"]) for z in v}) for k, v in reps.items()}
    assert c["main"] == c["recorded"] == c["check"] == c["weaker"] == [500] and min(min(v)
        for v in c.values()) == 100, c
    say("sec_exp", r"The main scenarios have @ replicates and the other experiments at least @.", 500, 100)
    assert F["ppi"]["covariates"] == F["albumin"]["covariates"]
    say("app_exp", r"a logistic regression on @ covariates", F["ppi"]["covariates"])
    say("supplement", r"RAND contains the @ participants", n(F["rand"]["n"]))
    say("supplement", r"one stay of each of @ patients", n(F["eicu"]["n"]))
    empty = 4*F["rand"]["cells"]-F["rand"]["finer"]
    say("supplement",
        r"This gives @ to @ stored counts. The largest number belongs to RAND, where @ of the @ cells are empty.", *span(finer, f0), word(empty), 4*F["rand"]["cells"])
    assert max(finer) == F["rand"]["finer"]
    assert c["reasons"] == c["extra"] == c["living"] == [200] and c["risk"] == [100] and all(c[k]
        == [100, 200] for k in ("standard", "eps", "size", "stored", "waves_each")), c
    say("supplement",
        r"The main scenarios, the recorded departures and the experiments with check totals have @ replicates. The reasons for erasure and the further versions of the methods have @.", 500, 200)
    say("supplement",
        r"makes the odds of a request @ times as high in the upper half of the people as in the lower half",
        f1(np.exp(.3*2*(2/np.pi)**.5)))


@part
def weights_and_errors():
    W = json.load(open(R+"weights.json"))
    q = lambda r, k: [W[s][r][PTC][k] for s in STUDIES]
    assert min(q(FIVE, "effective")) > .99
    v = lambda r, k: [100*F[s]["factor"][r][k] for s in STUDIES]
    assert max(v(FIVE, "weights")) < .3
    say("supplement",
        r"The largest weight was on average @ to @ in the 5\% scenario and @ to @ in the 15\% scenario. The effective number of records, $(\sum w_i)^2/\sum w_i^2$, was more than 99\% and @ to @\% of the number of remaining records.", *span(q(FIVE, "largest"), f1), *span(q(FIFTEEN, "largest"), f1), *span(q(FIFTEEN, "effective"), pc))
    say("supplement",
        r"is at most 0.3\% in the 5\% scenario and between @ and @\% in the 15\% scenario, compared with @ to @\% and @ to @\% without weights", *span(v(FIFTEEN, "weights"), f1), *span(v(FIVE, "without"), f1), *span(v(FIFTEEN, "without"), f0))
    low = np.random.default_rng(1).binomial(500, .95, (20000, 60)).min(1)/500
    assert np.isin(np.round(100*low), (92, 93)).mean() > .7, "lowest coverage of 60 exact intervals"
    say("supplement",
        r"With 500 replicates, the lowest coverage among 60 results is usually 92 or 93\% even if all intervals are exact.")
    e = max(x.error(m, k)/x.g(m, k) for r in SHARE for x in main(r) for k in (TOTALS, RECORDS)
        for m in (WEIGHTS, "exact counts", "published tables", COUNTS, CLASSES, "single totals", PTC,
        "PTC without noise") if m in x.rel)
    assert e < .0205, e
    say("supplement",
        r"The Monte Carlo errors of the mean relative errors in the main scenarios are at most @\% of their values for all weighting methods, and those of a coverage of 95\% are 1 to 2 percentage points.", pc(e))
    assert [round(100*(.95*.05/k)**.5) for k in (500, 200, 100)] == [1, 2, 2]


@part
def generated_records():
    S = ("synthetic records", "synthetic records (free tree)", "synthetic records (star)")
    L = " of the living"
    A, B = results(FIVE)
    at = lambda i, m, k=None: next((r.g(m, k) for r in (A[i], B[i]) if r is not None and m in r.rel), None)
    have = lambda i, V: [v for v in V if at(i, v) is not None]
    rho = zcdp(1., 1e-6)
    say("supplement", r"which gives about @\% more noise than the exact calculation for a single release",
        f0(100*((1/(2*rho))**.5/TAU-1)))
    say("supplement", r"every version had a mean relative error of at least @ in every data set",
        f1(np.floor(10*min(at(i, m, RECORDS) for i in range(5) for V in VERSIONS.values()
        for m in have(i, V)))/10))
    V = VERSIONS["artificial records"]
    q = [min(at(i, v, TOTALS) for v in [u for u in have(i, V) if "classes" not in u]
        +[min((u for u in have(i, V) if "classes" in u), key=lambda u: at(i, u))]) for i in range(5)]
    say("supplement",
        r"with errors of @ to @ for their best version compared with @ to @ in the 15\% scenario", *span(q),
        *span([x.g(PTC, TOTALS) for x in main(FIFTEEN)]))
    w = [min(at(i, m) for m in S) for i in range(5)]
    l = [min(at(i, m+L) for m in S) for i in (2, 3, 4)]
    assert all(a < b for a, b in zip(l, w[2:]))
    say("supplement", r"for example @ instead of @ in the ICU benchmark", f2(l[2]), f2(w[4]))
    few = [min(at(i, v) for v in have(i, VERSIONS["synthetic records"]) if "classes" in v) for i in range(5)]
    o = [*w[:2], *l]
    assert few[4] > o[4]-.005
    say("supplement",
        r"Fewer classes reduced the smallest mean error of the synthetic records from @ to @ in the survey, from @ to @ in RAND, from @ to @ in the ICU drug data and from @ to @ in the ICU albumin data, but not in the ICU benchmark.", *[f2(x) for p in zip(o[:4], few[:4]) for x in p])
    best = [min(have(i, S+tuple(x+L for x in S)), key=lambda m: at(i, m)) for i in range(5)]
    assert len(set(best)) > 1

    def noise(i, m):
        e = run("classes", STUDIES[i], "eps50")
        r = next(r for r in (A[i], B[i]) if m in r.rel)
        c = e.reps
        assert c == 100 and np.array_equal(r.E[:c, 0], e.E[:, 0], equal_nan=True)
        h = lambda E, j: gm(np.sqrt(np.nanmean((E[:c, j, :, 0]-r.truth)**2, 0)
            /np.nanmean((E[:c, 0, :, 0]-r.truth)**2, 0))[r.kinds == RECORDS])
        return f2(h(r.E, r.position[m])), f2(h(e.E, e.position[m]))

    N = [noise(i, "synthetic records (star)"+(L if i > 1 else "")) for i in range(5)]
    a = min(float(noise(i, "artificial records"+(L if i > 1 else ""))[1]) for i in range(5))
    say("supplement",
        r"then fell from @ to @ in RAND and, with records for the survivors only, from @ to @ in the ICU albumin data", *N[1], *N[3])
    say("supplement",
        r"In the survey it fell only from @ to @, and the artificial records kept errors of at least @ in every data set", *N[0], f1(np.floor(10*a)/10))


@part
def laplace():
    Y = {r: results(r) for r in SHARE}
    q = lambda b, m, k: b.g(m+" (Laplace)", k)
    d = max(abs(q(b, CLASSES, k)-q(b, PTC, k)) for r in SHARE for b in Y[r][1] for k in (TOTALS, RECORDS))
    say("supplement", r"Its standard deviation is @ for counts.", f2(2**.5))
    say("supplement",
        r"and the standard deviation is @. With this noise, PTC and the counts by severity class differed by at most @ in every data set.", f2(2*2**.5), f2(d))
    first = lambda a, m, k: gm(np.sqrt(np.nanmean((a.E[:200, a.position[m], :, 0]-a.truth)**2, 0)
        /np.nanmean((a.E[:200, 0, :, 0]-a.truth)**2, 0))[a.kinds == k])
    c = [(s, abs(np.log(q(b, COUNTS, k)/first(a, COUNTS, k)))) for r in SHARE for s, a,
        b in zip(STUDIES, *Y[r]) for k in (TOTALS, RECORDS)]
    assert max(v for s, v in c if s != "rand") < .02 < .03 < max(v for s, v in c if s == "rand")
    say("supplement", r"The errors of the counts hardly changed except in RAND.")
    say("supplement",
        r"decides correctly with a probability of @ for $\varepsilon=1$, instead of @ with normal noise",
        f2(1-np.exp(-.5)/2), f2(norm.cdf(1/(2*TAU))))


# ---------------------------------------------------------------- Section 5.2 and Section S5
@part
def one_round():
    a, b = dev(FIVE, NONE), dev(FIFTEEN, NONE)
    y = main(FIFTEEN)
    i = int(np.argmax(b))
    assert i//12 == 4 and y[4].names[i%12] == "SMR" and int(np.argmax(a))//12 == 4
    assert dev(FIVE, PTC).max() < 1 and dev(FIFTEEN, PTC).max() < 1
    k = above(b)
    say("sec_exp",
        r"In the 5\% scenario, @ results deviated by more than one SE, and in the 15\% scenario @ did. In the ICU data, a part of the deviation arises because the dead cannot request erasure (Section~\ref{sec:reasons}). However, the survey and RAND are affected as well, with @ of their 24 results in the 5\% and @ in the 15\% scenario.", above(a), k, above(a[:24]), above(b[:24]))
    say("sec_exp",
        r"The largest deviations occurred in the ICU benchmark, where they reached @~SE for the SMR.",
        f0(b.max()))
    say("abstract",
        r"When 15\% of those who could request erasure did so, @ of 60 results typically deviated by more than their original standard error without correction, and none did with PTC", k)
    say("sec_end",
        r"Without a correction, @ of 60 results typically deviated by more than their original standard error, and with PTC none did.", k)
    say("cover_letter",
        r"@ of the 60 results typically deviated from the original ones by more than one standard error without a correction, @ with the noisy counts alone and none with PTC", k, above(dev(FIFTEEN, COUNTS)))
    say("sec_exp", r"contained the population value in @\% of the replicates of the 15\% scenario",
        pc(all_results(FIFTEEN, NONE, "cover").mean()))
    say("sec_exp",
        r"no result deviated by more than one SE in either scenario, and in the 15\% scenario the mean deviation was @~SE instead of @~SE", f2(dev(FIFTEEN, PTC).mean()), f2(b.mean()))
    assert dev(FIVE, COUNTS).max() < 1
    fail = names(y, COUNTS)
    assert sum(s == "eicu" for s, _ in fail) == 8 and {a for s, a in fail if s != "eicu"} == {RATING,
        "effect, physical limitation"}
    say("sec_exp", r"In the 15\% scenario, however, they left @ results above one SE.", word(len(fail)))
    say("sec_exp", r"deviated by @~SE with the counts only and by @~SE with PTC",
        f1(one(y[0], COUNTS, RATING)), f1(one(y[0], PTC, RATING)))
    say("sec_exp", r"They left @ result above one SE in the 5\% scenario and @ in the 15\% scenario.",
        word(above(dev(FIVE, WEIGHTS))), above(dev(FIFTEEN, WEIGHTS)))
    d = lambda m, k: f2(dev(FIFTEEN, m, k).mean())
    g = ("synthetic records", "artificial records")
    assert all(f2(dev(FIVE, m, TOTALS).mean()) == d(m, TOTALS) for m in (*g, PTC))
    say("sec_exp", r"both came close to PTC, with mean deviations of @ and @~SE compared with @~SE",
        *[d(m, TOTALS) for m in (*g, PTC)])
    say("sec_exp",
        r"their mean deviations were @ and @~SE for the 40 results that need the remaining records, compared with @~SE for PTC and @~SE for covariate weights in the 15\% scenario", *[d(m, RECORDS) for m in (*g, PTC, WEIGHTS)])
    assert dev(FIFTEEN, "PTC without noise", TOTALS).max() < 1e-3
    say("sec_exp", r"because their mean deviation of @~SE would still be @~SE without the noise",
        d(PTC, RECORDS), d("PTC without noise", RECORDS))
    say("supplement",
        r"More than 0.5~SE were reached by @ results without a correction, by @ with the counts only, by @ with counts by severity class and by @ with PTC.", *[int((dev(FIFTEEN, m) > .5).sum()) for m in (NONE, COUNTS, CLASSES, PTC)])
    say("supplement", r"Without noise, PTC had a mean deviation of @~SE instead of @~SE.",
        f2(dev(FIFTEEN, "PTC without noise").mean()), f2(dev(FIFTEEN, PTC).mean()))


@part
def intervals():
    o, c = [{r: all_results(r, PTC, w) for r in SHARE} for w in ("original", "cover")]
    y = main(FIFTEEN)
    e, a = y[4], y[3]
    j = [i for i, s in enumerate(a.names) if s.startswith("adjusted effect")]
    k = e.names.index(SLOPE)
    assert min(c[FIFTEEN]) >= .885 and int(np.argmin(o[FIFTEEN])) == 48+k
    say("sec_exp",
        r"Those for the original result contained it on average in @\% of the replicates in the 5\% scenario and in @\% in the 15\% scenario (Section~S5), and the wider ones for the population value had a coverage of @ and @\%", *[pc(v[r].mean()) for v in (o, c) for r in SHARE])
    say("sec_exp",
        r"one interval in the ICU benchmark contained the original result in only @\% of the replicates of the 15\% scenario", pc(o[FIFTEEN].min()))
    say("sec_exp", r"this result deviated by only @~SE", f1(e.distance[PTC][k]))
    say("sec_exp", r"none of the 60 had a coverage below @\%", pc(c[FIFTEEN].min()))
    wide = lambda r, k: 100*(
        gm([gm(x.E[:, x.position[PTC]][:, x.kinds == k, 1].mean(0)/x.E[:, 0][:, x.kinds == k, 1].mean(0))
        for x in main(r)])-1)
    assert f0(wide(FIVE, TOTALS)) == f0(wide(FIFTEEN, TOTALS))
    say("supplement",
        r"they were on average @\% wider for the results from the stored totals in both scenarios, and @ and @\% wider for the others. Their lowest coverage was @ and @\%.", f0(wide(FIVE, TOTALS)), *[f0(wide(r, RECORDS)) for r in SHARE], *[pc(c[r].min()) for r in SHARE])
    away = lambda x, i: abs(np.nanmean(x.E[:, x.position[PTC], i, 0]-x.E[:, 0, i, 0]))/np.nanstd(x.D[:, 0, i])
    say("supplement",
        r"with @\%, and for the adjusted effects of albumin, with @ to @\%. The mean difference from the original result was @ to @~SE in these cases.", pc(o[FIFTEEN].min()), *span(a.original[PTC][j], pc), *span([away(a, i) for i in j]+[away(e, k)], f1))
    say("supplement",
        r"They contained the original result in only @\% of the replicates for the results from the stored totals", pc(main(FIVE)[4].c(COUNTS, TOTALS, original=True)))


@part
def further_procedures():
    t = lambda m: [(s, r.names[j]) for s, a, b in zip(STUDIES, *results(FIFTEEN)) for r,
        v in [pick(a, b, m)] for j in range(12) if r.distance[v][j] > 1]
    assert t("exact counts") == t(COUNTS)
    say("supplement", r"exact counts left @ results above one SE, the same ones as noisy counts",
        word(len(t("exact counts"))))
    assert t("published tables") == [("survey", RATING), ("rand", "effect, physical limitation"),
        ("eicu", SLOPE)], t("published tables")
    say("supplement", r"Published tables left @, because", word(len(t("published tables"))))
    say("supplement",
        r"Histograms of all variables left @ results above one SE, because they describe every variable",
        word(len(t("single totals"))))
    q = lambda r, m, k: [x.g(m, k) for x in main(r)]
    v = q(FIVE, NONE, TOTALS)
    assert int(np.argmin(v)) == 1 and int(np.argmax(v)) == 4
    say("supplement",
        r"with @ and @ in the 5\% scenario. PTC had @ to @ for these results in both scenarios, and @ to @ and @ to @ for the others.", *span(v), *span(q(FIVE, PTC, TOTALS)+q(FIFTEEN, PTC, TOTALS)), *span(q(FIVE, PTC, RECORDS)), *span(q(FIFTEEN, PTC, RECORDS)))
    x = main(FIVE)
    assert all(x[1].g(NONE, k) < x[1].g(PTC, k) for k in (TOTALS, RECORDS))
    say("supplement", r"the smallest of which contains @ people", F["rand"]["smallest"])
    care = lambda i: f1(abs(one(x[i], WEIGHTS, "discharge to a care facility", "bias")))
    say("supplement",
        r"kept a bias of @~SE in the ICU drug data and of @~SE in the ICU albumin data even in the 5\% scenario", care(2), care(3))
    m = [(one(z, WEIGHTS, s, "rel"), abs(one(z, WEIGHTS, s, "bias"))) for r in SHARE for z in main(r)[2:]
        for s in z.names if s in ("difference in mortality", "mortality")]
    assert max(a for a, _ in m) < 1.015 and max(b for _, b in m) < .1
    g = {(r, s): gm(all_results(r, s, "rel")) for r in SHARE
        for s in (NONE, WEIGHTS, "synthetic records", "artificial records", COUNTS, CLASSES, PTC)}
    h = {(r, s): dev(r, s).mean() for r, s in g}
    rank = lambda z, r: sorted({s for _, s in z}, key=lambda s: z[r, s])
    a, b = rank(g, FIFTEEN), rank(h, FIFTEEN)
    swap = [s if s not in (WEIGHTS, "artificial records")
        else {WEIGHTS: "artificial records", "artificial records": WEIGHTS}[s] for s in a]
    assert rank(g, FIVE) == rank(h, FIVE) and swap == b, (a, b)
    say("supplement",
        r"By its mean, the methods of Table~\ref{tab:results} have the same order in both scenarios, except that covariate weights and artificial records change places in the 15\% scenario.")


@part
def theory_against_simulation():
    q = []
    for s in STUDIES:
        for r, d in prediction()[s]["rules"].items():
            x = (recorded() if r == "recorded" else run("main" if r in SHARE else "reasons", s,
                r.replace(" ", "_")))
            for m, v in d.items():
                if m in x.distance:
                    b = x.distance[m]
                    q += list((np.array(v["deviation"])/np.where(b > TOL, b, np.nan))[b > TOL])
    d = np.abs(np.log(q))
    within = lambda x: pc((d < np.log(x)).mean())
    say("sec_exp",
        r"In @\% of @ comparisons, such predictions differed from the simulated deviations by less than 20\%",
        within(1.2), n(len(q)))
    say("supplement",
        r"The theory covers @ combinations of setting, method and result in which the deviation is not zero. The two values differed by less than 10\% in @\% and by less than 20\% in @\% of them.", n(len(q)), within(1.1), within(1.2))
    g = []
    for v in ("size", "eps", "stored"):
        for m in (COUNTS, PTC):
            if v == "stored" and m == COUNTS:
                continue
            X, Y = theory(v, m)
            g += [1-y/simulated(v, x, m) for x, y in zip(X, Y) if np.isfinite(simulated(v, x, m))]
    say("supplement", r"the predicted mean deviations were @ to @\% smaller than the simulated ones",
        *span(g, pc))


@part
def two_parts():
    Y = {e: [run("eps", s, e) if e != "1" else run("standard", s, "all") for s in STUDIES]
        for e in ("0.25", "1")}
    E, M = "PTC without penalty", "PTC without misfit term"
    a = lambda e, m, k=None: gm(np.concatenate([x.rel[m][x.sel(k)] for x in Y[e]]))
    w = lambda m: f1(max(x.worst(m) for x in Y["0.25"]))
    c = lambda m: pc(np.mean([x.c(m) for x in Y["0.25"]]))
    assert max(abs(a("1", m, k)-a("1", PTC, k)) for m in (E, M) for k in (TOTALS, RECORDS)) < .02
    r = Y["0.25"][1]
    loss = sorted(((x.rel[M][j]/x.rel[PTC][j], x.names[j]) for x in Y["0.25"] for j in range(12)),
        reverse=True)
    assert {s for _, s in loss[:2]} == {RATING, SLOPE}
    say("supplement",
        r"the mean relative error of the results that need the remaining records rose from @ to @. Without the correction term, it rose to @, the largest error rose from @ to @, and the coverage fell from @ to @\%.", *[f2(a("0.25", m, RECORDS)) for m in (PTC, E, M)], w(PTC), w(M), c(PTC), c(M))
    say("supplement", r"the results from the stored totals had an error of @ without it and of @ with it",
        f2(r.g(M, TOTALS)), f2(r.g(PTC, TOTALS)))


# ---------------------------------------------------------------- Section 5.3, Section 5.4 and Section S6
@part
def reasons():
    D = {(r, m): pool(reason(r), m) for r, _ in REASONS for m in (NONE, COUNTS, CLASSES, PTC)}
    k = {q: above(v) for q, v in D.items()}
    TWO = "outcome_and_two_covariates"
    severity = [r for r, _ in REASONS if "severity" in r or r == "extremes"]
    assert max(D[r, COUNTS].max() for r in ("outcome", "treatment_and_outcome")) < 1
    assert all(k[r, m] == 0 for r in severity for m in (CLASSES, PTC)) and k[TWO, PTC] == 0
    assert {s for s, _ in names(reason("random"), NONE)} == set(ICU)
    say("sec_exp",
        r"the counts leave up to @ results above one SE, whereas counts by severity class and PTC leave none",
        word(max(k[r, COUNTS] for r in severity)))
    say("sec_exp", r"the classes of severity are no longer sufficient and leave @ results above one SE",
        word(k[TWO, CLASSES]))
    say("sec_exp",
        r"even random erasure moved @ results of the ICU data by more than one SE without a correction",
        k["random", NONE])
    v = {f1(D["age_and_sex", m].max()) for m in (COUNTS, CLASSES, PTC)}
    assert len(v) == 1 and all(k["age_and_sex", m] == 1 for m in (COUNTS, CLASSES, PTC))
    say("sec_exp",
        r"one result remained at @~SE after erasure by age and sex with every version of PTC in the table, because sex had not been stored", *v)
    say("sec_exp",
        r"the deviation of PTC reached @~SE when people with a very high or a very low severity requested erasure.", f1(D["extremes", PTC].max()))
    u = {m: names(reason("unstored"), m) for m in (COUNTS, CLASSES, PTC)}
    assert u[COUNTS] == u[CLASSES] == u[PTC]
    use = {s: checked(s, "unstored") for s in STUDIES}
    assert all(use[s].uses[use[s].names.index(a)] for s, a in u[PTC])
    say("sec_exp",
        r"With PTC, @ of the 60 results deviated by more than one SE, the most affected one by @~SE",
        word(len(u[PTC])), f1(D["unstored", PTC].max()))
    say("sec_exp", r"All @ are among the @ results that use the variable concerned", word(len(u[PTC])),
        word(int(sum(v.uses.sum() for v in use.values()))))
    x = reason("extremes")[0]
    z = reason(TWO)[0]
    assert f2(one(x, NONE, RATING)) == f2(one(x, COUNTS, RATING)) and f2(D[TWO, PTC].max()) == f2(
        one(z, PTC, RATING))
    say("supplement",
        r"The deviation of the odds ratio of the marriage rating was @~SE with PTC and @~SE both without a correction and with the counts only.", f2(one(x, PTC, RATING)), f2(one(x, NONE, RATING)))
    say("supplement", r"with @~SE, and only @\% of the intervals for the original result contained it there",
        f2(one(z, PTC, RATING)), pc(one(z, PTC, RATING, "original")))
    v = [above(y.distance[NONE]) for y in reason("random")]
    assert v[:2] == [0, 0]
    say("supplement",
        r"In the ICU drug data, the ICU albumin data and the ICU benchmark, however, @, @ and @ results did",
        *v[2:])
    say("supplement", r"deviated by @~SE with all versions of PTC in the table",
        f2(one(reason("age_and_sex")[4], PTC, "log odds ratio, female")))
    g = run("reasons", "eicu", "groups")
    d = g.distance
    say("supplement",
        r"@ of the twelve results of the ICU benchmark deviated by more than one SE without a correction, with a mean of @~SE, and @ did with PTC, with a mean of @~SE. The standard errors by hospital then gave a coverage of @\%.", word(above(d[NONE])), f2(d[NONE].mean()), word(above(d[PTC])), f2(d[PTC].mean()), pc(g.c(PTC)))
    h = np.concatenate([run("histograms", s, TWO).distance["single totals"] for s in STUDIES])
    say("supplement", r"and left @ results above one SE, with a largest deviation of @~SE", word(above(h)),
        f1(h.max()))
    C = [json.load(open(R+f"cells_{s}.json")) for s in STUDIES]
    Y = [run("both", s, TWO) for s in STUDIES]
    t = "cells of both covariates"
    d = pool(Y, t)
    b = np.concatenate([y.distance[min(y.methods[2:], key=y.g)] for y in Y])
    say("supplement",
        r"they need between @ and @ counts, and in RAND @ of the @ cells hold fewer than 20 people. @ of the 60 results then deviated by more than one SE, with a mean of @~SE. With the number of classes that is best in each data set but not known in advance, @ results did, with a mean of @~SE. PTC left none, with a mean of @~SE.", *span([c["cells"] for c in C], f0), C[1]["small"], C[1]["cells"], word(above(d)).capitalize(), f2(d.mean()), word(above(b)), f2(b.mean()), f2(D[TWO, PTC].mean()))


@part
def settings():
    say("sec_exp", r"The first covariate reduced the mean deviation from @ to @~SE",
        *[f2(simulated("stored", x, PTC)) for x in (0, 1)])
    say("sec_exp", r"left it at @~SE. Two more raised it slightly to @~SE",
        *[f2(simulated("stored", x, PTC)) for x in (2, 4)])
    say("sec_exp",
        r"With $\varepsilon=0.25$, the noise is @ times as large as with $\varepsilon=1$. As a result, the mean deviation of PTC rose to @~SE, and @ results deviated by more than one SE.", f1(noise_multiplier(.25, 1e-6)/TAU), f2(simulated("eps", .25, PTC)), word(above(pool([run("eps", s, "0.25") for s in STUDIES], PTC))))
    say("sec_exp", r"since the mean deviation was still @~SE with $\varepsilon=4$",
        f2(simulated("eps", 4, PTC)))
    X = {x: [run("standard", s, "all") if x == 1 else run("size", s, f"{x:g}") for s in STUDIES]
        for x in (.1, .2, .4, 1)}
    k = lambda x, m: above(pool(X[x], m))
    size = [F[s]["n"] for s in STUDIES]
    say("sec_exp",
        r"that is, with @ to @ people, the counts left @ results above one SE and PTC left @, @ of them in RAND", *span([int(.1*v) for v in size], n), k(.1, COUNTS), k(.1, PTC), word(above(X[.1][1].distance[PTC])))
    say("sec_exp", r"With 40\%, the counts left @ results and PTC left @.", k(.4, COUNTS), k(.4, PTC))
    assert all(above(r.distance[PTC]) == 0 for x in X for s,
        r in zip(STUDIES, X[x]) if x*F[s]["smallest_block"] > 101)
    say("sec_exp",
        r"In all settings of this experiment in which it contained more than about 100 people, PTC left no result above one SE.")
    d = X[.1][1].distance
    q = main(FIVE)[1].distance
    assert q[PTC].mean() > q[NONE].mean()
    say("sec_exp",
        r"PTC raised the mean deviation in RAND, the smallest data set, from @~SE without a correction to @~SE in the 5\% scenario, whereas the counts lowered it to @~SE.", f2(q[NONE].mean()), f2(q[PTC].mean()), f2(q[COUNTS].mean()))
    assert q[COUNTS].mean() < q[NONE].mean()
    say("sec_exp",
        r"There, the mean deviation of PTC was @~SE and thus larger than without a correction, where it was @~SE.", f2(d[PTC].mean()), f2(d[NONE].mean()))
    assert d[PTC].mean() > d[NONE].mean()


@part
def when_needed():
    def share(s, strength):
        P = sorted([d for d in sweeps(s)["plane"] if d["strength"] == strength], key=lambda d: d["share"])
        x = np.array([d["share"] for d in P])
        y = np.array([np.mean(d[NONE]["deviation"]) for d in P])
        assert x[-1] == .3
        return 100*float(np.exp(np.interp(0, np.log(y), np.log(x)))) if y.max() > 1 else np.nan

    a = {s: share(s, 1) for s in STUDIES}
    b = {s: share(s, 0) for s in STUDIES}
    rest = [s for s in STUDIES if s != "eicu"]
    assert np.isnan(b["survey"]) and np.isnan(b["rand"])
    say("sec_exp",
        r"the predicted mean deviation in the ICU benchmark reaches one SE when @\% of the people have requested erasure (Fig.~\ref{fig:sens}(a)). In the other four data sets, which contain at most @ people, this takes @ to @\%.", f1(a["eicu"]), n(max(F[s]["n"] for s in rest)), *span([a[s] for s in rest], f1))
    say("supplement",
        r"reaches one SE when @\% of the women in the survey, @\% of the participants of RAND and @, @ and @\% of the survivors in the ICU drug data, the ICU albumin data and the ICU benchmark have requested erasure", *[f1(a[s]) for s in STUDIES])
    say("supplement",
        r"it stays below one SE in the survey and in RAND up to a share of 30\%, whereas the ICU data reach it at @, @ and @\%", *[f1(b[s]) for s in ICU])


@part
def stronger_influences():
    """The 15% scenario with 0, 0.5 and 1.5 times its strength, compared with the runs of the scenario itself
    that have the same seeds."""
    X = {g: [run("standard", s, "all") if g == 1 else run("strength", s, f"{g:g}") for s in STUDIES]
        for g in (0, .5, 1, 1.5)}
    d = lambda m, g=1.5: pool(X[g], m)
    records = np.concatenate([x.kinds for x in X[1.5]]) == RECORDS

    def parts(g):
        """Mean squared deviation of PTC in squared standard errors, and the part of the bias in it, for the
        results that need the remaining records."""
        q = [((x.E[:, x.position[PTC], :, 0]-x.E[:, 0, :, 0])/np.sqrt((x.D[:, 0]**2).mean(0)))[:,
            x.kinds == RECORDS] for x in X[g]]
        return np.concatenate([(v**2).mean(0) for v in q]), np.concatenate(
            [np.maximum(v.mean(0)**2-v.var(0, ddof=1)/len(v), 0) for v in q])

    a, b = parts(1), parts(1.5)
    share = lambda p: pc((p[1]/p[0]).mean())
    means = [d(m).mean() for m in (PTC, CLASSES, COUNTS, NONE)]
    assert len(d(PTC)) == 60 and len(a[0]) == 40 and all(above(d(PTC, g)) == 0
        for g in (0, .5, 1)) and above(d(PTC)) == above(d(PTC)[records]) == 11 and means[0] == min(means)
    # mainly random error; the form of the weights fits less well
    assert (b[0]-b[1]).mean()-(a[0]-a[1]).mean() > b[1].mean()-a[1].mean() and all(
        F[s]["factor"]["stronger"]["weights"] > 1.5*F[s]["factor"][FIFTEEN]["weights"] for s in STUDIES)
    part_of = lambda k: span([100*F[s]["leave"][k]["both"] for s in STUDIES], f0)
    cover = lambda r, k: pc(np.concatenate([getattr(x, k)[PTC] for x in r]).mean())
    assert cover(X[1.5], "cover") == cover(main(FIFTEEN), "cover")
    say("supplement",
        r"With 1.5 times the strength, @ to @\% of the treated people with the outcome request erasure, instead of @ to @\%.", *part_of("stronger"), *part_of(FIFTEEN))
    say("supplement",
        r"PTC then left @ of the 60 results above one SE, compared with @ with the counts by severity class, @ with the counts only and @ without a correction.", *[above(d(m)) for m in (PTC, CLASSES, COUNTS, NONE)])
    say("supplement",
        r"Its mean deviation was still the smallest, with @~SE compared with @, @ and @~SE, and its largest deviation was @~SE.", *map(f2, means), f2(d(PTC).max()))
    say("supplement",
        r"On average over the 40 results that need the remaining records, bias made up @\% of the mean squared deviation, compared with @\% in the 15\% scenario.", share(b), share(a))
    say("supplement",
        r"contained it in @\% instead of @\% of the replicates on average over all 60 results, whereas those for the population value kept a coverage of @\%", cover(X[1.5], "original"), cover(main(FIFTEEN), "original"), cover(X[1.5], "cover"))


@part
def printed_as_one():
    """The only entries of the tables with all 60 results that are printed as 1.00: one is counted as above
    one standard error, the other is not."""
    x = [v for r in (FIVE, FIFTEEN) for m in (NONE, COUNTS, CLASSES, PTC) for v in dev(r, m) if f2(v)
        == "1.00"]
    assert len(x) == 2 and x[0] < 1 < x[1]
    say("app_exp", r"before rounding, the entries of 1.00 are @ and @.", *[f"{v:.3f}" for v in x])


@part
def check_totals():
    C = {(r, s): checked(s, r) for r in ("random", FIFTEEN, "unstored") for s in STUDIES}
    q = lambda r, m: np.concatenate([C[r, s].distance[m] for s in STUDIES])
    T = lambda i, *r: span([C[x, s].tests[i] for x in r for s in STUDIES], pc)
    assert all(C["unstored", s].tests[1] == 1 for s in STUDIES)
    assert q("unstored", ADDED).max() < 1 and above(q("unstored", PTC)) == 7
    say("sec_exp",
        r"The test then rejected the weights in every replicate. After the check totals had been added to the totals that the weights reproduce, no result deviated by more than one SE, instead of seven before.")
    say("sec_exp", r"it rejected in @ to @\% of the replicates, close to the intended 5\%",
        *T(1, "random", FIFTEEN))
    say("sec_exp",
        r"Check totals raise the noise of all stored totals by @\%. In the 15\% scenario, the mean deviation of PTC was then @~SE instead of @~SE, and no result exceeded one SE.", pc(1.5**.5-1), f2(q(FIFTEEN, PTC).mean()), f2(dev(FIFTEEN, PTC).mean()))
    assert q(FIFTEEN, PTC).max() < 1
    X = (.1, .2, .3, .5, .7, 1.)
    D = {(s, x): weaker(s, x) for s in STUDIES for x in X}
    d = D["rand", .5]
    assert all(v["reps"] == 500 for v in D.values())
    rest = [s for s in STUDIES if s != "rand"]
    say("sec_exp",
        r"the test still rejected in at least @\% of the replicates in four data sets, but in @\% in RAND",
        pc(min(D[s, .5]["reject"] for s in rest)), pc(d["reject"]))
    say("sec_exp",
        r"contained the population value in @\% of the replicates when the check totals were added only after a rejection, compared with @\% when they were used for the weights from the beginning.", pc(d["rule"][1]), pc(d["always"][1]))
    say("supplement",
        r"the test for selective erasure rejected in @ to @\% and the test of the weights in @ to @\% of the replicates", *T(0, "random"), *T(1, "random"))
    p = merge("check_long/survey-random-*.npz")["p"][:, :2]
    v = {pc(x) for x in (p < .05).mean(0)}
    assert len(v) == 1
    say("supplement",
        r"In a longer run with @ replicates in the survey, both rejected in @\%, the intended level.",
        n(len(p)), *v)
    say("supplement", r"the test for selective erasure rejected in @ to @\% of the replicates",
        *T(0, FIFTEEN, "unstored"))
    u = lambda r, m: [float(C[r, s].distance[m][C[r, s].uses].mean()) for s in STUDIES]
    c = lambda m: pc(np.mean([C["unstored", s].cover[m][C["unstored", s].uses].mean() for s in STUDIES]))
    say("supplement",
        r"The results that use this variable then deviated by @ to @~SE on average with PTC and by @ to @~SE after the check totals had been added. Their coverage rose from @ to @\% on average.", *span(u("unstored", PTC)), *span(u("unstored", ADDED)), c(PTC), c(ADDED))
    a, b = u("random", PTC), u("random", ADDED)
    say("supplement",
        r"it raised the mean deviation of the results that use the variable from @ to @~SE, whereas it changed this deviation by less than @~SE in the other data sets", f2(a[1]), f2(b[1]), f2(np.ceil(100*max(abs(x-y) for i, (x, y) in enumerate(zip(a, b)) if i != 1))/100))
    rule = set()
    for r in ("random", FIFTEEN, "unstored"):
        w = []
        for s in STUDIES:
            z = merge(f"check/{s}-{r}-*.npz")
            L = [str(m) for m in z["methods"]]
            k = C[r, s].uses
            E = np.where((z["p"][:, 1] < .05)[:, None, None], z["E"][:, L.index(ADDED)],
                z["E"][:, L.index(PTC)])[:, k]
            w.append((np.abs(E[..., 0]-z["truth"][k]) < 1.96*E[..., 1]).mean())
        rule.add(pc(np.mean(w)))
    assert len(rule) == 1
    say("supplement",
        r"With this rule, the intervals covered the population value in @\% of the replicates on average over the five data sets in each of the three settings", *rule)
    say("supplement",
        r"the test rejected in only @\% of the replicates if the influence was half as strong, and the coverage of the population value with the rule was then @\%. In the other data sets, it was at least @\% at every strength.", pc(d["reject"]), pc(d["rule"][1]), pc(min(D[s, x]["rule"][1] for s in rest for x in X)))
    say("supplement",
        r"in as few as @\% of the replicates in RAND and @\% in the other data sets, compared with at least @\% if the check totals were used for the weights from the beginning", pc(min(D["rand", x]["rule"][3] for x in X)), pc(min(D[s, x]["rule"][3] for s in rest for x in X)), pc(min(v["always"][3] for v in D.values())))


# ---------------------------------------------------------------- Section 5.5 and Sections S7 and S8
@part
def repeated():
    share, D = rounds(FIVE)
    y = {m: (d > 1).sum(1) for m, d in D.items()}
    share2, G = rounds(FIFTEEN)
    z = {m: (d > 1).sum(1) for m, d in G.items()}
    assert np.allclose(share, [0, .06, .12, .18, .24, .3]) and y[PTC].max() == 0 and z[PTC][:3].max() == 0
    c, left, low = {}, {}, []
    for r in SHARE:
        o = []
        for s in STUDIES:
            v = merge(f"waves_each/{s}-{r}-*.npz")
            L = [str(m) for m in v["methods"]]
            e = v["E"][:, :, L.index(PTC)]
            o.append((np.abs(e[..., 0]-v["E"][:, :, 0, :, 0]) < 1.96*e[..., 2]+TOL
                *v["E"][:, :, 0, :, 1]).mean((0, 2)))
            left[r, s] = v["left"].max(1)
        c[r] = np.mean(o, 0)
    say("sec_exp",
        r"this number rose from @ after two rounds to @ after ten rounds, when 30\% of the people had requested erasure. With PTC it was zero throughout, and the intervals for the original result kept a coverage of @ to @\%.", y[NONE][1], y[NONE][5], *span(c[FIVE][1:], pc))
    say("sec_exp",
        r"PTC left no result above one SE up to the fourth round, but @ after the sixth and @ after the tenth, compared with @ with the counts only and @ without a correction. Its mean deviation was still the smallest, with @~SE compared with @ and @~SE.", z[PTC][3], z[PTC][5], z[COUNTS][5], z[NONE][5], *[f2(G[m][5].mean()) for m in (PTC, COUNTS)], f1(G[NONE][5].mean()))
    assert G[PTC][5].mean() < min(G[m][5].mean() for m in (NONE, COUNTS, CLASSES))
    last = [left[FIFTEEN, s][5] for s in STUDIES]
    say("sec_exp", r"the most affected cell of each data set had lost @ to @\% of its people", pc(min(last)),
        f1(100*max(last)))
    say("sec_exp", r"with a mean coverage of @\% for the original result", pc(c[FIFTEEN][5]))
    for r, d in ((FIVE, D[PTC]), (FIFTEEN, G[PTC])):
        for i, s in enumerate(STUDIES):
            low += [d[t, 12*i:12*i+12].max() for t in range(6) if left[r, s][t] < .5]
    assert max(low) < 1
    say("sec_exp",
        r"Whenever less than half of the records of every cell of a data set had been erased, no result of this data set deviated by more than one SE with PTC.")
    half = {s: 2*int(np.argmax(left[FIFTEEN, s] >= .5)) for s in STUDIES}
    assert half["rand"] == half["albumin"] and half["survey"] == half["ppi"]
    say("supplement",
        r"The most affected cell had lost half of its people after @ rounds in the ICU benchmark, after @ in RAND and the ICU albumin data and after @ in the survey and the ICU drug data.", *[word(half[s]) for s in ("eicu", "rand", "survey")])
    _, H = rounds(FIFTEEN, "waves")
    a, b = H[PTC][-1], G[PTC][5]
    say("supplement",
        r"PTC left @ results above one SE, with a mean of @~SE and a largest value of @~SE. If every round had these reasons, @ results did, with a mean of @~SE and a largest value of @~SE.", above(a), f2(a.mean()), f2(a.max()), above(b), f2(b.mean()), f2(b.max()))


@part
def errors_of_rounds():
    A, plan, share = {}, {}, []
    W = json.load(open(R+"waves_facts.json"))
    true = []
    for s in STUDIES:
        z = merge(f"waves_each/{s}-{FIFTEEN}-*.npz")
        L = [str(m) for m in z["methods"]]
        E = z["E"]
        D = E[..., 0]-z["truth"]
        rm = np.sqrt((D**2).mean(0))
        k = z["kinds"] == RECORDS
        q = L.index(PTC)
        plan[s] = (rm[:, q]/rm[:, 0])[:, ~k]
        for m in (NONE, COUNTS, CLASSES, PTC):
            i = L.index(m)
            A[s, m] = (rm[:, i]/rm[:, 0])[:, k], (np.abs(D) < 1.96*E[..., 1]).mean(0)[:, i][:, k]
        d = D[:, 5, q][:, k]
        share += list(np.maximum(d.mean(0)**2-d.var(0, ddof=1)/len(d), 0)/(d**2).mean(0))
        v = merge(f"waves_true/{s}-{FIFTEEN}-*.npz")
        e = np.sqrt(((v["E"][..., 0]-v["truth"])**2).mean(0))
        true.append((e[:, 1]/e[:, 0])[5, k])
        if s == "survey":
            j = [str(x) for x in z["names"]].index(RATING)
            bias = -D[:, 5, q, j].mean()/rm[0, 0, j]
            alone = -W[s]["bias"][W[s]["names"].index(RATING)]
    g = lambda m, t: f2(gm(np.concatenate([A[s, m][0][t] for s in STUDIES])))
    h = lambda m, t: pc(np.concatenate([A[s, m][1][t] for s in STUDIES]).mean())
    v = [f2(gm(np.concatenate([plan[s][t] for s in STUDIES]))) for t in range(6)]
    assert len(set(v[:5])) == 1 and len(share) == 40
    few = W["eicu"]["few"][4]
    say("supplement",
        r"After four rounds, the mean relative error of PTC was @ and its coverage of the population value @\%. After ten rounds, they were @ and @\%, compared with @ and @\% without a correction. The counts had a mean error of @ after ten rounds, and the counts by severity class had @.", g(PTC, 2), h(PTC, 2), g(PTC, 5), h(PTC, 5), g(NONE, 5), h(NONE, 5), g(COUNTS, 5), g(CLASSES, 5))
    say("supplement",
        r"the error of PTC was @ up to the eighth round and @ after the tenth. This increase comes from @ of the 100 replicates in the ICU benchmark", v[4], v[5], few)
    say("supplement",
        r"The bias made up only @\% of the mean squared error of PTC on average over the 40 results after ten rounds.", pc(np.mean(share)))
    say("supplement",
        r"Even weights with the true probabilities, which no data holder knows, had a mean relative error of @. The largest bias was @~SE for the odds ratio of the marriage rating in the survey. About half of it, @~SE, arises", f2(gm(np.concatenate(true))), f1(bias), f1(alone))


@part
def recorded_departures():
    x = recorded()
    d = x.distance
    b = {m: np.nanmean(x.E[:, x.position[m], :, 0]-x.E[:, 0, :, 0], 0)/np.nanstd(x.D[:, 0], 0)
        for m in (NONE, PTC)}
    j, i = x.names.index("mean visits"), x.names.index("share with high spending")
    assert x.pv.max() < .05 and np.argmax(np.abs(b[PTC])) == i and np.abs(b[PTC]).max() < .3 and (
        np.abs(b[NONE]) > .3).sum() == 1 and d[PTC].max() < 1
    say("sec_exp", r"where @ of the @ participants (@\%) left the experiment before its end",
        F["rand"]["left_early"], n(F["rand"]["n"]), f1(100*F["rand"]["left_early"]/F["rand"]["n"]))
    say("sec_exp",
        r"all twelve results deviated by less than one SE, with a mean of @~SE and a largest value of @~SE",
        f2(d[NONE].mean()), f2(d[NONE].max()))
    say("sec_exp", r"its mean deviation was @~SE", f2(d[PTC].mean()))
    say("supplement",
        r"the mean difference from the original result exceeded 0.3~SE only for the mean number of visits, where it was @~SE, because people with few visits left more often. PTC reduced this mean difference to @~SE and kept it below 0.3~SE for all twelve results, but its noise raised the mean relative error from @ to @.", f2(b[NONE][j]), f2(b[PTC][j]), f2(x.g(NONE)), f2(x.g(PTC)))
    say("supplement",
        r"the interval for the original result contained it in only @\% of the replicates, compared with @\% on average over the twelve results", pc(x.original[PTC][i]), pc(x.original[PTC].mean()))


@part
def trained_models():
    D, G = {}, {}
    for s in STUDIES:
        for folder, d in (("risk", D), ("risk_random", G)):
            z = merge(f"{folder}/{s}-*.npz")
            v = z["D"].mean(0)
            d.update({(s, k, str(m)): v[k, i] for k in (0, 1) for i, m in enumerate(z["models"])})
    O = "original cohort"
    a = lambda s, m, j, k=0, d=D: 100*d[s, k, m][j]
    auc = lambda k: max(D[s, k, O][3]-D[s, k, NONE][3] for s in STUDIES)
    mean = [a(s, NONE, 0) for s in ICU]
    two = [f1(-a(s, NONE, 0)) for s in ("survey", "rand")]
    best = f1(max(abs(a(s, PTC, 0)) for s in STUDIES))
    sp = lambda m, j, k=0, S=STUDIES, d=D: span([a(s, m, j, k, d) for s in S], f1)
    say("sec_exp", r"was at most @ smaller", f"{auc(0):.3f}")
    say("sec_exp",
        r"they were @ and @ percentage points too low in the survey and in RAND and @ to @ points too high in the ICU data. With the weights of PTC, the mean error was at most @ points.", *two, *span(mean, f1), best)
    say("supplement",
        r"was at most @ smaller than for the model from the original data. Logistic regression underestimated the mean risk by @ and @ percentage points", f"{max(auc(0), auc(1)):.3f}", *two)
    say("supplement",
        r"it overestimated the mortality by @ to @ points. One reason is that the dead cannot request erasure, which causes an error of @ to @ points even if the same share is erased at random", *span(mean, f1), *sp(NONE, 0, 0, ICU, G))
    say("supplement",
        r"the error was @ to @ points in the ICU data, compared with @ to @ points for the model from the original data", *sp(NONE, 1, 0, ICU), *sp(O, 1, 0, ICU))
    say("supplement",
        r"The mean error of logistic regression was at most @ points, and the error in the highest tenth of the ICU data was @ to @ points. The difference from the predictions of the model from the original data was @ to @ points instead of @ to @ points.", best, *sp(PTC, 1, 0, ICU), *sp(PTC, 4), *sp(NONE, 4))
    say("supplement", r"were slightly more accurate, with a difference of @ to @ points", *sp(CLASSES, 4))
    half = [(a(s, COUNTS, 1, k)-a(s, O, 1, k))/(a(s, NONE, 1, k)-a(s, O, 1, k)) for k in (0, 1)
        for s in ("ppi", "albumin")]
    assert .45 < min(half) < .55 and .6 < max(half) < .7, half
    assert all(a(s, CLASSES, 4) <= a(s, PTC, 4)+.05 for s in STUDIES)
    say("supplement",
        r"the difference was @ to @ points with PTC instead of @ to @ points. Most of this difference comes from the loss of records itself, because it was already @ to @ points when 15\% of the people requested erasure at random. For logistic regression, this part was @ to @\%.", *sp(PTC, 4, 1), *sp(NONE, 4, 1), *sp(PTC, 4, 1, STUDIES, G), *span([a(s, PTC, 4, 0, G)/a(s, PTC, 4) for s in STUDIES], pc))
    assert all(a(s, PTC, 4, 1, G) > .5*a(s, PTC, 4, 1) for s in STUDIES)


def fill():
    """Computes all parts; a part that fails is named with its error."""
    failed = []
    for f in PARTS:
        try:
            f()
        except Exception as e:
            failed.append((f.__name__, repr(e)[:300]))
    return SENTENCES, failed


if __name__ == "__main__":
    S, failed = fill()
    last = None
    for where, text, _ in S:
        if where != last:
            print(f"\n[{where}]")
            last = where
        print(" ", text.replace("{,}", ",").replace("\\%", "%").replace("~", " "))
    print("\nparts that failed:", failed)
    sys.exit(bool(failed))
