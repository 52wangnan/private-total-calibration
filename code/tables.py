"""Tables of the paper and of its supplement, written as LaTeX files.  usage: tables.py output_folder [names]

The result files use short names for the methods and the kinds of analyses; NAME and KIND translate them into
the terms of the paper."""
import sys, os, json, functools, warnings, numpy as np
from collect import *
OUT = sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
NAME = {"original cohort": "Original data", "remaining records": "No correction",
    "covariate weights": "Covariate weights", "exact counts": "Exact counts",
    "noisy counts": "PTC, counts only", "finer noisy counts": "PTC, counts by severity class",
    "published tables": "Published tables", "single totals": "Histograms of all variables",
    "synthetic records": "Synthetic records", "artificial records": "Artificial records",
    "PTC": "\\textbf{PTC}", "PTC without noise": "PTC without noise"}
ORDER = ("remaining records", "covariate weights", "exact counts", "published tables", "synthetic records",
    "artificial records", "single totals", "noisy counts", "finer noisy counts", "PTC", "PTC without noise")
BY = (("moderate", "5\\% scenario"), ("strong", "15\\% scenario"))
# results that follow from the stored totals, results that need the remaining records
KIND = ("planned", "unplanned")
HEAD = ("totals", "records")


def bold(m, s):
    return "\\textbf{"+s+"}" if m == "PTC" else s


def num(x, k=2):
    return ("--" if not np.isfinite(x) else f"{x:.{k}f}" if x < 9.995 else f"{x:.1f}" if x < 99.5
        else f"{x:.0f}")


def pct(x):
    return "--" if not np.isfinite(x) else f"{100*x:.0f}"


def up(x):
    return x[0].upper()+x[1:]


def save(name, lines):
    open(f"{OUT}/{name}.tex", "w", encoding="utf-8").write("\n".join(lines)+"\n")
    print("written", name)


VERSIONS = {"synthetic records": ("synthetic records", "synthetic records (star)",
    "synthetic records (free tree)"), "artificial records": ("artificial records",)}
VERSIONS = {m: v+tuple(x+" of the living" for x in v) for m, v in VERSIONS.items()}
CLASSES = (2, 3, 4, 6)
FEW = lambda m: tuple(f"{m}, {k} classes" for k in CLASSES)
VERSIONS = {m: v+tuple(y for x in v for y in FEW(x)) for m, v in VERSIONS.items()}


@functools.lru_cache(None)
def results(rule):
    """Runs of the main comparison; further versions of the synthetic records, the artificial records and the
    Laplace noise come from a second set of runs. Records that are generated in advance do not depend on whose
    records are erased, so that those of the living and those with fewer classes of the variables were
    computed once for both scenarios."""
    A = [run("main", s, rule) for s in STUDIES]
    B = [run("extra", s, rule) for s in STUDIES]
    for s, b in zip(STUDIES, B):
        if b is not None:
            b.join(run("living", s, "moderate"))
            for k in CLASSES:
                b.join(run("classes", s, k), f", {k} classes")
    return A, B


def pick(a, b, m):
    """The run that holds method m and the name under which it is stored. Of the synthetic and artificial
    records the version with the smallest mean error is taken."""
    X = [(next(r for r in (a, b) if r is not None and v in r.rel), v) for v in VERSIONS.get(m, (m,))
        if any(r is not None and v in r.rel for r in (a, b))]
    return min(X, key=lambda x: x[0].g(x[1])) if X else (None, m)


def all_results(rule, m, what="distance"):
    """One value for each of the 60 results: the deviation from the original result, or the coverage (cover:
    population value, original: original result)."""
    return np.concatenate([getattr(r, what)[v] for r, v in (pick(a, b, m) for a, b in zip(*results(rule)))])


# ---------------------------------------------------------------- tables of the paper
def registry(seed=1):
    """The example of the paper: expected numbers of remaining records, one draw of the noise for the counts
    (epsilon 1), weights, and the difference between the treatments in percentage points."""
    from ptc import noise_multiplier
    N = np.array([1000., 9000., 800., 9200.])
    q = np.array([4., 1, 1, 1])
    stay = 1-.05*q/(q@N/N.sum())
    left = N*stay
    stored = N+np.random.default_rng(seed).normal(size=4)*noise_multiplier(1., 1e-6)
    d = lambda x: 100*(x[0]/(x[0]+x[1])-x[2]/(x[2]+x[3]))
    return N, stored, left, stored/left, d(N), d(stored), d(left)


def tab_registry():
    """Steps 1 and 2 of PTC for the registry."""
    N, S, L_, W, a, b, c = registry()
    G = ("New treatment, complication", "New treatment, no complication", "Usual treatment, complication",
        "Usual treatment, no complication")
    L = (["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule", " & Original & Stored & Remaining & \\\\",
        "Patients & count & count & count & Weight \\\\", "\\midrule"]
        +[f"{g} & {n:,.0f} & {s:,.0f} & {l:,.0f} & {w:.2f} \\\\" for g, n, s, l, w in zip(G, N, S, L_, W)])
    save("tab_registry",
        L+["\\midrule", f"Difference between the treatments (points) & {a:.1f} & {b:.1f} & {c:.1f} & \\\\",
        "\\bottomrule", "\\end{tabular}"])


def tab_studies():
    """The five data sets, their stored totals and the variables that influence erasure."""
    D = json.load(open(R+"facts.json"))
    T = [("Treatment (two groups)", ("without, with children", "free care, cost sharing",
        "two stress-ulcer drugs", "crystalloids, albumin", "other, teaching hospitals")),
        ("Outcome", ("affair (yes, no)", "visits per year (4 classes)", "status at 90 days (3 classes)",
        "status at 90 days (3 classes)", "status at discharge (3 classes)")),
        ("Subgroup", ("religious women", "children", "aged 70 and over", "aged 70 and over",
        "4 classes of predicted risk")), ("Severity", ("low marriage rating", "disease index", "SOFA score",
        "SOFA score", "predicted risk of death")), ("Second covariate",
        ("years married", "number of visits", "age", "age", "age")),
        ("Variable not stored", ("skilled occupation", "high spending", "male sex", "male sex",
        "female sex"))]
    col = lambda v: " & ".join(v)+" \\\\"
    L = [
        "\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{2.35cm}*{5}{>{\\raggedright\\arraybackslash}p{2.52cm}}@{}}", "\\toprule", " & "+col([LABEL[s] for s in STUDIES]), "\\midrule", "People & "+col([f"{D[s]['n']:,}" for s in STUDIES])]
    save("tab_studies", L+[h+" & "+col(v) for h, v in T]
        +["Stored counts & "+col([str(D[s]["cells"]) for s in STUDIES]),
        "Covariate totals & "+col([str(D[s]["covariate_totals"]) for s in STUDIES]),
        "Smallest cell & "+col([f"{D[s]['smallest']:,}" for s in STUDIES]),
        "Smallest block & "+col([f"{D[s]['smallest_block']:,}" for s in STUDIES]), "\\bottomrule",
        "\\end{tabular}"])


MAIN = ("remaining records", "covariate weights", "synthetic records", "artificial records", "noisy counts",
    "finer noisy counts", "PTC")


def tab_results():
    """Deviation of the 60 results from the original ones and coverage of the population value."""
    L = ["\\setlength{\\tabcolsep}{5pt}\\begin{tabular}{@{}l"+"cccc"*2+"@{}}", "\\toprule",
        " & "+" & ".join(f"\\multicolumn{{4}}{{c}}{{{h}}}" for _, h in BY)+" \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}", " & "
        +" & ".join(["Results & \\multicolumn{2}{c}{Deviation (SE)} & Coverage"]*2)+" \\\\",
        "Method & "+" & ".join(["above 1 SE & mean & largest & (\\%)"]*2)+" \\\\", "\\midrule"]
    for m in MAIN:
        row = []
        for rule, _ in BY:
            d = all_results(rule, m)
            row += [str(int((d > 1).sum())), num(d.mean()), num(d.max()),
                pct(all_results(rule, m, "cover").mean())]
        L.append(NAME[m]+" & "+" & ".join(bold(m, x) for x in row)+" \\\\")
    save("tab_results", L+["\\bottomrule", "\\end{tabular}"])


REASONS = (("random", "Nothing (random erasure)"), ("outcome", "Outcome"),
    ("treatment_and_outcome", "Treatment and outcome"), ("extremes", "Very high or very low severity"),
    ("severity", "Severity"), ("outcome_and_severity", "Outcome and severity"),
    ("outcome_and_two_covariates", "Outcome and two covariates"), ("age_and_sex", "Age and sex"),
    ("unstored", "A variable that was not stored"))
LEVELS = ("remaining records", "noisy counts", "finer noisy counts", "PTC")
above = lambda d: f"{int((d > 1).sum())} ({d.max():.1f})"


def tab_reasons():
    """Results above one standard error by the reason for erasure, with the largest deviation."""
    L = ["\\setlength{\\tabcolsep}{7pt}\\begin{tabular}{@{}l"+"c"*4+"@{}}", "\\toprule",
        " & No & PTC, & PTC, counts by & \\\\",
        "Erasure depends on & correction & counts only & severity class & \\textbf{PTC} \\\\", "\\midrule"]
    for r, head in REASONS:
        X = [run("reasons", s, r) for s in STUDIES]
        L.append(head+" & "+" & ".join(bold(m, above(np.concatenate([x.distance[m] for x in X])))
            for m in LEVELS)+" \\\\")
    d = np.concatenate([checked(s, "unstored").distance["PTC after repair"] for s in STUDIES])
    save("tab_reasons", L+[f"\\quad the same, check totals added & & & & \\textbf{{{above(d)}}} \\\\",
        "\\bottomrule", "\\end{tabular}"])


def analyses_table(name, studies):
    """All results with their values in the original data and their deviations in both scenarios."""
    D = json.load(open(R+"facts.json"))
    f = lambda e, v: ("$-$" if e < 0 else "")+f"{abs(e):.3f} ({v:.3f})"
    L = ["\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{@{}lr"+"cccc"*2+"@{}}", "\\toprule",
        " & & "+" & ".join(f"\\multicolumn{{4}}{{c}}{{{h}}}" for _, h in BY)+" \\\\",
        "\\cmidrule(lr){3-6}\\cmidrule(l){7-10}", "Analysis & Result (SE) & "
        +" & ".join(["none", "counts", "classes", "\\textbf{PTC}"]*2)+" \\\\"]
    for s in studies:
        A = [run("main", s, r) for r, _ in BY]
        L += ["\\midrule", f"\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{LABEL[s]}}}}} \\\\"]
        for j, (n, kind, e, v) in enumerate(D[s]["rows"]):
            L.append(
                f"{up(n).replace(', age 70', ', aged 70')}{'*' if kind == 'planned' else ''} & {f(e, v)} & "
                +" & ".join(bold(m, num(r.distance[m][j])) for r in A for m in LEVELS)+" \\\\")
    save(name, L+["\\bottomrule", "\\end{tabular}"])


def tab_analyses1():
    analyses_table("tab_analyses1", STUDIES[:2])


def tab_analyses2():
    analyses_table("tab_analyses2", STUDIES[2:])


# ---------------------------------------------------------------- tables of the supplement
def by_study(first, end="", width=3.4):
    return [f"\\setlength{{\\tabcolsep}}{{{width}pt}}\\begin{{tabular}}{{@{{}}l"+"cc"*5+"@{}}", "\\toprule",
        " & "+" & ".join(f"\\multicolumn{{2}}{{c}}{{{LABEL[s]}}}" for s in STUDIES)+" \\\\",
        "".join(f"\\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(5)),
        first+" & "+" & ".join(HEAD*5)+" \\\\"]


def tab_error():
    """Average relative error of every method in every data set, for both kinds of results."""
    L = by_study("Method")
    for rule, head in BY:
        L += ["\\midrule", f"\\multicolumn{{11}}{{@{{}}l}}{{{head}}} \\\\"]
        A, B = results(rule)
        for m in ORDER:
            row = []
            for a, b in zip(A, B):
                r, v = pick(a, b, m)
                row += [bold(m, num(r.g(v, k))) if r is not None else "--" for k in KIND]
            L.append(NAME[m]+" & "+" & ".join(row)+" \\\\")
    save("tab_error", L+["\\bottomrule", "\\end{tabular}"])


def tab_further():
    """Deviations with the comparators that are not part of the main table."""
    M = ("exact counts", "published tables", "single totals", "PTC without noise", "PTC")
    L = ["\\setlength{\\tabcolsep}{5pt}\\begin{tabular}{@{}l"+"cccc"*2+"@{}}", "\\toprule",
        " & "+" & ".join(f"\\multicolumn{{4}}{{c}}{{{h}}}" for _, h in BY)+" \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}", " & "
        +" & ".join(["Results & \\multicolumn{2}{c}{Deviation (SE)} & Coverage"]*2)+" \\\\",
        "Method & "+" & ".join(["above 1 SE & mean & largest & (\\%)"]*2)+" \\\\", "\\midrule"]
    for m in M:
        row = []
        for rule, _ in BY:
            d = all_results(rule, m)
            row += [str(int((d > 1).sum())), num(d.mean()), num(d.max()),
                pct(all_results(rule, m, "cover").mean())]
        L.append(NAME[m]+" & "+" & ".join(bold(m, x) for x in row)+" \\\\")
    save("tab_further", L+["\\bottomrule", "\\end{tabular}"])


def few_classes(b, m):
    """The version of the records m with fewer classes, in the ICU data sets for the living, that has the
    smallest mean error, and its number of classes."""
    X = [(v, k) for x in (m, m+" of the living") for v, k in zip(FEW(x), CLASSES) if v in b.rel]
    return min(X, key=lambda x: b.g(x[0]))


def tab_versions():
    """All versions of the synthetic and artificial records, and the levels of PTC with Laplace noise."""
    G = (("synthetic records", "Synthetic, tree with a fixed pair"),
        ("synthetic records (free tree)", "Synthetic, free tree"),
        ("synthetic records (star)", "Synthetic, tables by treatment and outcome"),
        ("artificial records", "Artificial records"))
    M = tuple((m+" (Laplace)", NAME[m]) for m in LEVELS[1:])
    L = by_study("Version", width=2.6)

    def rows(rule, methods):
        A, B = results(rule)
        for m, name in methods:
            X = [next((r for r in (a, b) if r is not None and m in r.rel), None) for a, b in zip(A, B)]
            L.append(name+" & "+" & ".join(bold(m.replace(" (Laplace)", ""), num(r.g(m, k))) if r is not None
                else "--" for r in X for k in KIND)+" \\\\")

    for end, head in (("", "Records generated in advance for all people, both scenarios"),
            (" of the living",
            "Records generated in advance for the survivors, with the real records of the dead, both scenarios")):
        L += ["\\midrule", f"\\multicolumn{{11}}{{@{{}}l}}{{{head}}} \\\\"]
        rows("moderate", [(m+end, n) for m, n in G])
    L += ["\\midrule",
        "\\multicolumn{11}{@{}l}{Records for the survivors with fewer classes, best number of classes in every data set, both scenarios} \\\\"]
    B = results("moderate")[1]
    for m, name in G:
        X = [few_classes(b, m)[0] for b in B]
        L.append(name+" & "+" & ".join(num(b.g(v, k)) for b, v in zip(B, X) for k in KIND)+" \\\\")
    for rule, head in BY:
        L += ["\\midrule", f"\\multicolumn{{11}}{{@{{}}l}}{{Laplace noise, {head}}} \\\\"]
        rows(rule, M)
    save("tab_versions", L+["\\bottomrule", "\\end{tabular}"])


def tab_inference():
    """Coverage of the population value and of the original result, and the largest relative errors."""
    M = ("remaining records", "covariate weights", "synthetic records", "artificial records", "exact counts",
        "published tables", "noisy counts", "finer noisy counts", "PTC", "PTC without noise")
    L = ["\\setlength{\\tabcolsep}{5pt}\\begin{tabular}{@{}l"+"cc"*3+"@{}}", "\\toprule",
        " & \\multicolumn{2}{c}{Coverage of the} & \\multicolumn{2}{c}{Coverage of the} & \\multicolumn{2}{c}{Largest} \\\\", " & \\multicolumn{2}{c}{population value (\\%)} & \\multicolumn{2}{c}{original result (\\%)} & \\multicolumn{2}{c}{relative error} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}", "Method & mean & lowest & mean & lowest & "+" & ".join(HEAD)+" \\\\"]
    for rule, head in BY:
        A, B = results(rule)
        L += ["\\midrule", f"\\multicolumn{{7}}{{@{{}}l}}{{{head}}} \\\\"]
        for m in M:
            X = [x for x in (pick(a, b, m) for a, b in zip(A, B)) if x[0] is not None]
            v = []
            for o in ("cover", "original"):
                c = np.concatenate([getattr(r, o)[n] for r, n in X])
                v += ["--"]*2 if m in ("remaining records", "synthetic records",
                    "artificial records") and o == "original" else [pct(c.mean()), pct(c.min())]
            L.append(NAME[m]+" & "+" & ".join(bold(m, x) for x in v
                +[num(max(r.worst(n, k) for r, n in X), 1) for k in KIND])+" \\\\")
    save("tab_inference", L+["\\bottomrule", "\\end{tabular}"])


def tab_recorded():
    """People who left the RAND experiment early: all results."""
    r = recorded()
    M = ("remaining records", "noisy counts", "PTC")
    L = ["\\setlength{\\tabcolsep}{3.5pt}\\begin{tabular}{@{}lr"+"c"*9+"@{}}", "\\toprule",
        " & & \\multicolumn{3}{c}{Deviation (SE)} & \\multicolumn{3}{c}{Relative error} & \\multicolumn{3}{c}{Coverage (\\%)} \\\\", "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}", "Analysis & Result & "+" & ".join(["none & counts & \\textbf{PTC}"]*3)+" \\\\"]
    for k in KIND:
        L.append("\\midrule")
        for j in np.flatnonzero(r.kinds == k):
            t = r.truth[j]
            L.append(up(r.names[j])+f" & {('$-$' if t < 0 else '')+format(abs(t), '.3f')} & "
                +" & ".join([bold(m, num(r.distance[m][j])) for m in M]+[bold(m, num(r.rel[m][j])) for m in M]
                +[bold(m, pct(r.cover[m][j])) for m in M])+" \\\\")
    save("tab_recorded", L+["\\bottomrule", "\\end{tabular}"])


def tab_reasons_error():
    """Relative errors and coverage by the reason for erasure, and whole hospitals that request erasure
    together."""
    H = " & ".join(("none", "counts", "classes", "\\textbf{PTC}"))
    L = ["\\setlength{\\tabcolsep}{3.1pt}\\begin{tabular}{@{}l"+"c"*12+"@{}}", "\\toprule",
        " & \\multicolumn{4}{c}{Average relative error} & \\multicolumn{4}{c}{Largest relative error} & \\multicolumn{4}{c}{Coverage (\\%)} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(l){10-13}", f"Erasure depends on & {H} & {H} & {H} \\\\", "\\midrule"]
    for r, head in REASONS+(("groups", "Whole hospitals"),):
        X = [x for x in (run("reasons", s, r) for s in STUDIES) if x is not None]
        V = {m: np.concatenate([x.rel[m] for x in X]) for m in LEVELS}
        L.append(head+" & "+" & ".join([bold(m, num(gm(V[m]))) for m in V]
            +[bold(m, num(V[m].max(), 1)) for m in V]+[bold(m,
            pct(np.mean(np.concatenate([x.cover[m] for x in X])))) for m in V])+" \\\\")
    save("tab_reasons_error", L+["\\bottomrule", "\\end{tabular}"])


def checked(s, rule):
    z = merge(f"check/{s}-{rule}-*.npz")
    if z is None:
        return None
    r = Run({**z, "pv": z["p"][:, 0]})
    r.uses = z["uses"].astype(bool)
    r.tests = (z["p"] < .05).mean(0)
    return r


def tab_check():
    """Tests, and results with the check totals added."""
    M = ("remaining records", "PTC", "PTC after repair")
    H = "none & \\textbf{PTC} & \\textbf{added}"
    L = ["\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{@{}llcccccccc@{}}", "\\toprule",
        " & & \\multicolumn{2}{c}{Tests reject (\\%)} & \\multicolumn{3}{c}{Mean deviation (SE)} & \\multicolumn{3}{c}{Coverage (\\%)} \\\\", "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}", f"Erasure depends on & Data set & erasure & weights & {H} & {H} \\\\"]
    for rule, head in (("random", "Nothing"), ("strong", "15\\% scenario"),
            ("unstored", "Variable not stored")):
        L.append("\\midrule")
        for i, s in enumerate(STUDIES):
            r = checked(s, rule)
            u = r.uses
            f = lambda m, x: "\\textbf{"+x+"}" if m != "remaining records" else x
            L.append(" & ".join([head if i == 0 else "", LABEL[s], pct(r.tests[0]), pct(r.tests[1])]
                +[f(m, num(r.distance[m][u].mean())) for m in M]+[f(m, pct(r.cover[m][u].mean())) for m in M])
                +" \\\\")
    save("tab_check", L+["\\bottomrule", "\\end{tabular}"])


def weaker(s, strength):
    """Test of the weights and addition of the check totals if the logit of the erasure depends on the
    unstored variable with a fraction of the usual strength: share of the replicates in which the test
    rejects, and for PTC, for the rule that adds the check totals after a rejection and for an addition in
    every replicate the average relative error, the average and the lowest coverage of the population value,
    and the average coverage of the original result by the interval for the deviation (analyses that use the
    variable)."""
    z = merge(f"weaker/{s}-{strength:g}-*.npz" if strength < 1 else f"check/{s}-unstored-*.npz")
    if z is None:
        return None
    L = [str(m) for m in z["methods"]]
    u = z["uses"].astype(bool)
    t = z["truth"][u]
    E = z["E"][:, :, u]
    reject = z["p"][:, 1] < .05
    P, Q = E[:, L.index("PTC")], E[:, L.index("PTC after repair")]
    first = E[:, L.index("original cohort"), :, 0]
    o = np.sqrt(((first-t)**2).mean(0))
    d = dict(reps=len(E), reject=reject.mean())
    for name, e in (("remaining", E[:, L.index("remaining records")]), ("PTC", P),
            ("rule", np.where(reject[:, None, None], Q, P)), ("always", Q)):
        c = (np.abs(e[..., 0]-t) < 1.96*e[..., 1]).mean(0)
        d[name] = gm(np.sqrt(((e[..., 0]-t)**2).mean(0))/o), c.mean(), c.min(), (np.abs(e[..., 0]-first)
            < 1.96*e[..., 2]).mean(0).mean()
    return d


def tab_weaker():
    """The same check if erasure depends more weakly on the unstored variable."""
    X = (.1, .2, .3, .5, .7, 1.)
    D = {(s, x): weaker(s, x) for s in STUDIES for x in X}
    L = ["\\setlength{\\tabcolsep}{6pt}\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
        " & & \\multicolumn{6}{c}{Strength of the influence} \\\\", "\\cmidrule(l){3-8}",
        "Share of the replicates (\\%) & Data set & "+" & ".join(f"{x:.1f}" for x in X)+" \\\\"]
    for head, f in (("Test of the weights rejects",),
            lambda d: pct(d["reject"])), (("Population value covered,", "added after a rejection"),
            lambda d: pct(d["rule"][1])), (("Population value covered,", "added always"),
            lambda d: pct(d["always"][1])), (("Original result covered,", "added after a rejection"),
            lambda d: pct(d["rule"][3])), (("Original result covered,", "added always"),
            lambda d: pct(d["always"][3])):
        L.append("\\midrule")
        for i, s in enumerate(STUDIES):
            L.append(" & ".join([head[i] if i < len(head) else "", LABEL[s]]
                +["--" if D[s, x] is None else f(D[s, x]) for x in X])+" \\\\")
    save("tab_weaker", L+["\\bottomrule", "\\end{tabular}"])


def tab_parts():
    """PTC without one of its two parts, for three levels of noise."""
    M = (("PTC", "\\textbf{PTC}"), ("PTC without penalty", "Totals reproduced exactly"),
        ("PTC without misfit term", "No correction term"))
    EPS = (("0.25", "eps", "0.25"), ("1", "standard", "all"), ("4", "eps", "4"))
    L = ["\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{@{}l"+"cccc"*3+"@{}}", "\\toprule",
        " & "+" & ".join(f"\\multicolumn{{4}}{{c}}{{$\\varepsilon={e}$}}" for e, _, _ in EPS)+" \\\\",
        "".join(f"\\cmidrule(lr){{{2+4*i}-{5+4*i}}}" for i in range(3)),
        "Version & "+" & ".join([*HEAD, "largest", "cover"]*3)+" \\\\", "\\midrule"]
    for m, name in M:
        row = []
        for _, v, x in EPS:
            X = [r for r in (run(v, s, x) for s in STUDIES) if r is not None and m in r.rel]
            q = lambda k: gm(np.concatenate([r.rel[m][r.kinds == k] for r in X]))
            row += [num(q("planned")), num(q("unplanned")), num(max(r.worst(m) for r in X)),
                pct(np.mean(np.concatenate([r.cover[m] for r in X])))]
        L.append(name+" & "+" & ".join(bold(m, c) for c in row)+" \\\\")
    save("tab_parts", L+["\\bottomrule", "\\end{tabular}"])


def tab_risk():
    """Risk models after erasure."""
    M = tuple((m, NAME[m]) for m in ("original cohort", *LEVELS))
    sg = lambda x: ("$-$" if x < -5e-4 else "")+f"{abs(100*x):.1f}"
    L = ["\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{@{}ll"+"cccc"*2+"@{}}", "\\toprule",
        " & & \\multicolumn{4}{c}{Logistic regression} & \\multicolumn{4}{c}{Gradient boosting} \\\\",
        "\\cmidrule(lr){3-6}\\cmidrule(l){7-10}",
        "Data set & Model from & error & high risk & difference & AUC & error & high risk & difference & AUC \\\\"]
    for s in STUDIES:
        z = merge(f"risk/{s}-*.npz")
        D = z["D"].mean(0)
        I = [str(m) for m in z["models"]]
        L.append("\\midrule")
        for i, (m, l) in enumerate(M):
            d = D[:, I.index(m)]
            L.append((LABEL[s] if i == 0 else "")+" & "+l+" & "
                +" & ".join(bold(m, x) for k in (0, 1) for x in (sg(d[k, 0]), sg(d[k, 1]),
                "--" if i == 0 else f"{100*d[k, 4]:.1f}", f"{d[k, 3]:.3f}"))+" \\\\")
    save("tab_risk", L+["\\bottomrule", "\\end{tabular}"])


if __name__ == "__main__":
    bad = 0
    for k in sys.argv[2:] or [k for k in dict(globals()) if k.startswith("tab_")]:
        # no table of an earlier run may survive a failure
        if os.path.exists(f"{OUT}/{k}.tex"):
            os.remove(f"{OUT}/{k}.tex")
        try:
            globals()[k]()
        except Exception as e:
            bad += 1
            print("FAILED:", k, repr(e)[:200])
    sys.exit(bad > 0)
