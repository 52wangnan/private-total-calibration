"""Tables of the paper and of its supplement as LaTeX files.   usage: tables.py output_folder [names]"""
import os, sys, numpy as np
from collect import *
OUT = sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else "."
NAME = {NONE: "No correction", COVARIATES: "Covariate totals without outcome", EXACT: "Exact counts",
    COUNTS: "Private counts", CLASSES: "Counts by severity class", EXPECTED: "Expected covariates",
    SELECTED: "Selected covariates", SINGLE: "One total per result", PLANNED: "PTC, planned results only",
    PTC: "PTC", "synthetic records": "Synthetic records", "artificial records": "Artificial records",
    "direct release": "Direct release"}


def num(x, k=2):
    return ("--" if not np.isfinite(x) else f"{x:.{k}f}" if x < 9.995 else f"{x:.1f}" if x < 99.5
        else f"{x:.0f}")


def pct(x):
    return "--" if not np.isfinite(x) else f"{100*x:.0f}"


def bold(m, s):
    return "\\textbf{"+s+"}" if m == PTC else s


def save(name, lines):
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/{name}.tex", "w", encoding="utf-8").write("\n".join(lines)+"\n")
    print("written", name)


def head(n, first="@{}l"):
    return "\\begin{tabular}{"+first+"r"*n+"@{}}"


# ---------------------------------------------------------------- tables of the paper
def tab_studies():
    """The five data sets."""
    D = facts()
    col = lambda v: " & ".join(v)+" \\\\"
    T = [("Treatment (two groups)", ("without, with children", "free care, cost sharing",
        "two drugs that prevent stress ulcers", "without, with albumin", "other, teaching hospitals")),
        ("Outcome", ("affair (yes, no)", "visits per year (four classes)",
        "status after 90 days (home, care facility, dead)",
        "status after 90 days (home, care facility, dead)",
        "status at discharge (home, care facility, dead)")),
        ("Subgroup in the cells", ("religious women", "children", "aged 70 and over", "aged 70 and over",
        "class of predicted risk")), ("Expected covariates",
        ("marriage rating, years married", "disease index, number of visits", "SOFA score, age",
        "SOFA score, age", "predicted risk, age")), ("Unexpected reason",
        ("skilled occupation", "high spending", "male sex", "male sex", "female sex"))]
    L = [
        "\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{2.55cm}*{5}{>{\\raggedright\\arraybackslash}p{2.45cm}}@{}}", "\\toprule", " & "+col([LABEL[s] for s in STUDIES]), "\\midrule", "People & "+col([f"{D[s]['n']:,}" for s in STUDIES])]
    save("tab_studies", L+[h+" & "+col(v) for h, v in T]
        +["Further recorded variables & "+col([str(D[s]["other"]) for s in STUDIES]),
        "Stored counts & "+col([str(D[s]["cells"]) for s in STUDIES]),
        "Feature totals of PTC & "+col([f"{D[s]['totals']:.0f}" for s in STUDIES]),
        "Smallest cell (people) & "+col([f"{D[s]['smallest']:,}" for s in STUDIES]), "\\bottomrule",
        "\\end{tabular}"])


MAIN = (NONE, COVARIATES, "synthetic records", "artificial records", "direct release", COUNTS, EXPECTED,
    SELECTED, SINGLE, PTC)


def deviations(rule, m):
    return (np.concatenate([best_generated(s, m)[1] for s in STUDIES if run("main", s, rule)]) if m in BASIC
        else pool(runs(rule), m))


def left_out():
    """Deviations of the 60 results if each of them is left out when the totals of PTC are chosen (scenario
    with the unexpected reason)."""
    out = []
    for s in STUDIES:
        E = merge(f"unplanned/{s}-*.npz")["E"]
        out.append(np.sqrt(np.nanmean(((E[:, 2, :, 0]-E[:, 0, :, 0])/E[:, 0, :, 1])**2, 0)))
    return np.concatenate(out)


def tab_results(M=MAIN, name="tab_results"):
    """Deviation of the 60 results from the original ones in the three scenarios."""
    L = ["\\setlength{\\tabcolsep}{3.1pt}"+head(9), "\\toprule",
        " & "+" & ".join(f"\\multicolumn{{3}}{{c}}{{{h}}}"
        for h in ("5\\% scenario", "15\\% scenario", "Stress test"))+" \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}",
        "Method"+" & Above 1 & Mean & Largest"*3+" \\\\", "\\midrule"]
    for m in M:
        row = []
        for rule in SCENARIOS:
            d = deviations(rule, m)
            row += [str(above(d)), num(d.mean()), num(d.max())]
        L.append(bold(m, NAME[m])+" & "+" & ".join(bold(m, x) for x in row)+" \\\\")
    if name == "tab_results":
        d = left_out()
        L.append(bold(PTC, "PTC, one result not planned")+" & "
            +" & ".join(["--"]*6+[bold(PTC, x) for x in (str(above(d)), num(d.mean()), num(d.max()))])
            +" \\\\")
    save(name, L+["\\bottomrule", "\\end{tabular}"])


RANGES = (COUNTS, EXPECTED, SELECTED, SINGLE, PTC)


def tab_intervals():
    """Coverage of the original results and width of the intervals."""
    L = ["\\setlength{\\tabcolsep}{5pt}"+head(10), "\\toprule",
        " & \\multicolumn{5}{c}{15\\% scenario} & \\multicolumn{5}{c}{Stress test} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(l){7-11}",
        " & \\multicolumn{2}{c}{$L=1$} & \\multicolumn{3}{c}{$L=2$} & \\multicolumn{2}{c}{$L=1$} & \\multicolumn{3}{c}{$L=2$} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(l){9-11}", " & & & & & Half"*2+" \\\\", "Stored totals"+" & Mean & Lowest & Mean & Lowest & width"*2+" \\\\", "\\midrule"]
    for m in RANGES:
        row = []
        for rule in SCENARIOS[1:]:
            X = runs(rule)
            c = pool(X, m, "cover")
            a, h, _ = pooled(X, m)
            row += [pct(c.mean()), pct(c.min()), pct(a.mean()), pct(a.min()), num(h.mean())]
        L.append(bold(m, NAME[m])+" & "+" & ".join(bold(m, x) for x in row)+" \\\\")
    save("tab_intervals", L+["\\bottomrule", "\\end{tabular}"])


def direct_values(s):
    """Direct release in the version with the smallest mean deviation: deviation, coverage and half width of
    the interval for the twelve results."""
    v, d = best_generated(s, "direct release")
    return d, *direct_range(s, v)


def tab_reason():
    """Third scenario: results that contain the unexpected reason and the others, also if the former had not
    been planned or the reason had not been recorded."""
    own = np.concatenate([holds_reason(s) for s in STUDIES])
    X = runs("strong_and_unstored")
    nan = np.full(60, np.nan)
    L = ["\\setlength{\\tabcolsep}{4.5pt}"+head(8), "\\toprule",
        f" & \\multicolumn{{4}}{{c}}{{{own.sum()} results on the reason}} & \\multicolumn{{4}}{{c}}{{{(~own).sum()} other results}} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}", " & \\multicolumn{2}{c}{Deviation} & \\multicolumn{2}{c}{Interval} & \\multicolumn{2}{c}{Deviation} & \\multicolumn{2}{c}{Interval} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}", " & & & & Half"*2+" \\\\", "Method"+" & Above 1 & Mean & Coverage & width"*2+" \\\\", "\\midrule"]

    def row(m, name, d, c, h):
        L.append(bold(m, name)+" & "+" & ".join(bold(m, x) for q in (own, ~own)
            for x in (str(above(d[q])), num(d[q].mean()), pct(c[q].mean()), num(h[q].mean())))+" \\\\")

    row(NONE, NAME[NONE], pool(X, NONE), nan, nan)
    row("direct release", NAME["direct release"], *[np.concatenate(v)
        for v in zip(*[direct_values(s) for s in STUDIES])])
    for m in RANGES:
        c, h, _ = pooled(X, m)
        row(m, NAME[m], pool(X, m), c, h)
    for v, name in ((PTC, "PTC, eleven results not planned"), (PTC_BLIND, "PTC, reason recorded later")):
        row(PTC, name, *[np.concatenate([absent_run(s, v, w) for s in STUDIES])
            for w in ("deviation", "cover", "half")])
    save("tab_reason", L+["\\bottomrule", "\\end{tabular}"])


# ---------------------------------------------------------------- check totals and least favourable reasons
# (paper)
def strengths(s, tag):
    return merge(f"strength/{s}-{tag}-*.npz")


def tab_strength():
    """Check totals: how often the lower bound of the factor L exceeds one without and with the unexpected
    reason, and coverage of the original results."""
    L = ["\\setlength{\\tabcolsep}{5pt}"+head(7), "\\toprule",
        " & \\multicolumn{3}{c}{Replicates with $\\hat L>1$ (\\%)} & \\multicolumn{2}{c}{Strength} & \\multicolumn{2}{c}{Coverage (\\%)} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-8}", " & Random & Stored & Unexpected & Median & Largest true & & \\\\", "Data set & erasure & reasons & reason & $\\hat L$ & factor & $L=1$ & $L=\\max(2,\\hat L)$ \\\\", "\\midrule"]
    for s in STUDIES:
        z = strengths(s, "unstored-1")
        T = z["T"]
        e0, s0 = z["E"][:, 0, :, 0], z["E"][:, 0, :, 1]
        c = interval(z["G"], e0, s0)[0]
        plain = np.abs(z["E"][:, 1, :, 0]-e0) <= 1.96*z["E"][:, 1, :, 2]+TOL*s0
        L.append(LABEL[s]+" & "+" & ".join([pct((strengths(s, tag)["T"][:, 1] > 1).mean())
            for tag in ("random-1", "strong-1")]+[pct((T[:, 1] > 1).mean()), num(np.median(T[:, 1])),
            num(T[:, 4].mean(), 1), pct(plain.mean()), pct(c.mean())])+" \\\\")
    save("tab_strength", L+["\\bottomrule", "\\end{tabular}"])


# ---------------------------------------------------------------- tables of the supplement
WORD = {"difference": "Difference", "SMR": "SMR"}


def label(x):
    x = x[0].upper()+x[1:]
    return x.replace("prior cancer", "previous cancer").replace("Log odds ratio, male",
        "Log odds ratio, male sex").replace("Log odds ratio, female",
        "Log odds ratio, female sex").replace("Log rate ratio, female", "Log rate ratio, female sex")


def value(e, s):
    k = 3 if s < .1 else 2
    return f"{e:.{k}f}".replace("-", "$-$")+f" ({s:.{k if s >= .0095 or k == 2 else 4}f})"


def analyses_table(name, S, rule="strong_and_unstored"):
    M = (NONE, COUNTS, EXPECTED, PTC)
    D = facts()
    L = ["\\setlength{\\tabcolsep}{5pt}\\begin{tabular}{@{}lrcccccc@{}}", "\\toprule",
        " & & \\multicolumn{4}{c}{Deviation} & \\multicolumn{2}{c}{Interval of PTC} \\\\",
        "\\cmidrule(lr){3-6}\\cmidrule(l){7-8}",
        "Analysis & Result (SE) & none & counts & covariates & \\textbf{PTC} & half width & coverage \\\\"]
    for s in S:
        x = run("main", s, rule)
        c, h, _ = x.range(PTC)
        L += ["\\midrule", f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{LABEL[s]}}}}} \\\\"]
        for j, (nm, e, se) in enumerate(D[s]["results"]):
            assert nm == x.names[j]
            L.append(label(nm)+" & "+value(e, se)+" & "+" & ".join(bold(m, num(x.deviation[m][j])) for m in M)
                +f" & {num(h[j])} & {pct(c[j])} \\\\")
    save(name, L+["\\bottomrule", "\\end{tabular}"])


def tab_analyses1():
    analyses_table("tab_analyses1", STUDIES[:2])


def tab_analyses2():
    analyses_table("tab_analyses2", STUDIES[2:])


FURTHER = (EXACT, COUNTS, CLASSES, PLANNED, PTC)


def tab_further():
    tab_results(FURTHER, "tab_further")


def tab_bydata():
    """Mean deviation in every data set."""
    L = ["\\setlength{\\tabcolsep}{6pt}"+head(5), "\\toprule",
        "Method & "+" & ".join(LABEL[s] for s in STUDIES)+" \\\\"]
    for rule, h in zip(SCENARIOS, ("5\\% scenario", "15\\% scenario", "Stress test")):
        L += ["\\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{h}}}}} \\\\"]
        for m in MAIN:
            L.append(bold(m, NAME[m])+" & "+" & ".join(bold(m,
                num((best_generated(s, m)[1] if m in BASIC else run("main", s, rule).deviation[m]).mean()))
                for s in STUDIES)+" \\\\")
    save("tab_bydata", L+["\\bottomrule", "\\end{tabular}"])


REASONS = (("random", "Nothing (random erasure)"), ("age_and_sex", "Age and sex"), ("severity", "Severity"),
    ("extremes", "Very high or very low severity"), ("outcome", "Outcome"),
    ("treatment_and_outcome", "Treatment and outcome"), ("outcome_and_severity", "Outcome and severity"),
    ("outcome_and_two_covariates", "Outcome and two covariates"), ("unstored", "Unexpected reason"))


def tab_reasons():
    """Results above one standard error by the reason for erasure, and coverage of the intervals of PTC."""
    M = (NONE, COUNTS, EXPECTED, PTC)
    L = ["\\setlength{\\tabcolsep}{5pt}"+head(6), "\\toprule",
        " & \\multicolumn{4}{c}{Above 1 (largest)} & \\multicolumn{2}{c}{Coverage of PTC} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(l){6-7}",
        "Reason & None & Counts & Covariates & \\textbf{PTC} & $L=1$ & $L=2$ \\\\", "\\midrule"]
    for tag, h in REASONS:
        X = [run("reasons", s, tag) for s in STUDIES]
        row = []
        for m in M:
            d = pool(X, m)
            row.append(bold(m, f"{above(d)} ({num(d.max(), 1)})"))
        L.append(h+" & "+" & ".join(row)
            +f" & {pct(pool(X, PTC, 'cover').mean())} & {pct(pooled(X, PTC)[0].mean())} \\\\")
    x = run("reasons", "eicu", "groups")
    L += ["\\midrule", "Whole hospitals (ICU benchmark) & "
        +" & ".join(bold(m, f"{above(x.deviation[m])} ({num(x.deviation[m].max(), 1)})") for m in M)
        +f" & {pct(x.cover[PTC].mean())} & -- \\\\"]
    save("tab_reasons", L+["\\bottomrule", "\\end{tabular}"])


def tab_recorded():
    """People who left the RAND experiment early."""
    z = merge("recorded/rand-*.npz")
    x = Run(z)
    M = (NONE, COUNTS, EXPECTED, PTC)
    c, h, _ = x.range(PTC)
    L = ["\\setlength{\\tabcolsep}{5pt}\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
        " & \\multicolumn{4}{c}{Deviation} & \\multicolumn{2}{c}{Interval of PTC} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(l){6-7}",
        "Analysis & none & counts & covariates & \\textbf{PTC} & half width & coverage \\\\", "\\midrule"]
    for j, nm in enumerate(x.names):
        L.append(label(nm)+" & "+" & ".join(bold(m, num(x.deviation[m][j])) for m in M)
            +f" & {num(h[j])} & {pct(c[j])} \\\\")
    save("tab_recorded", L+["\\bottomrule", "\\end{tabular}"])


def tab_risk():
    """Models that are trained on the weighted records: error of the mean risk, distance to the model of the
    original data and AUC."""
    MODEL = ("original cohort", "remaining records", "counts only", "expected covariates", "PTC")
    names = ("Original data", "No correction", "Private counts", "Expected covariates", "PTC")
    H = " & ".join(LABEL[s] if " " not in LABEL[s] else "\\shortstack[r]{"+LABEL[s].replace(" ", "\\\\")+"}"
        for s in STUDIES)
    L = ["\\setlength{\\tabcolsep}{4pt}"+head(10), "\\toprule",
        " & \\multicolumn{5}{c}{Logistic regression} & \\multicolumn{5}{c}{Gradient boosting} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(l){7-11}", "Model from & "+H+" & "+H+" \\\\"]
    for h, q, f in (("Error of the mean risk (percentage points)", 0,
            lambda x: f"{round(float(100*x), 1)+0:.1f}".replace("-", "$-$")),
            ("Distance to the model of the original data (percentage points)", 4, lambda x: f"{100*x:.1f}"),
            ("AUC", 3, lambda x: f"{x:.3f}")):
        L += ["\\midrule", f"\\multicolumn{{11}}{{@{{}}l}}{{\\textit{{{h}}}}} \\\\"]
        for m, nm in zip(MODEL, names):
            if q == 4 and m == MODEL[0]:
                continue
            row = []
            for k in (0, 1):
                for s in STUDIES:
                    z = merge(f"risk/{s}-*.npz")
                    row.append(f(z["D"][:, k, [str(a) for a in z["models"]].index(m), q].mean()))
            L.append(bold(m, nm)+" & "+" & ".join(bold(m, x) for x in row)+" \\\\")
    save("tab_risk", L+["\\bottomrule", "\\end{tabular}"])


def tab_penalty():
    """PTC with other penalties of the weights in the stress test."""
    L = ["\\setlength{\\tabcolsep}{5pt}"+head(8), "\\toprule",
        " & \\multicolumn{2}{c}{Planned results} & \\multicolumn{4}{c}{Unplanned results} & \\multicolumn{2}{c}{Distance of later models} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(l){8-9}", " & & Coverage & & \\multicolumn{2}{c}{Coverage} & Half width & Logistic & Gradient \\\\", "\\cmidrule(lr){5-6}", "Penalty & Deviation & $L=1$ & Deviation & $L=1$ & $L=2$ & $L=2$ & regression & boosting \\\\", "\\midrule"]
    for f, name in ((1, "$\\sigma^2$ (PTC)"), (.1, "$\\sigma^2/10$"), (.01, "$\\sigma^2/100$")):
        a, b = ([np.concatenate(v).mean() for v in zip(*[penalty_run(k, s, f) for s in STUDIES])]
            for k in ("planned", "unplanned"))
        L.append(name+" & "+" & ".join([num(a[0]), pct(a[1]), num(b[0]), pct(b[1]), pct(b[2]), num(b[3])]
            +[num(np.mean([penalty_distance(s, f, k) for s in STUDIES])) for k in (0, 1)])+" \\\\")
    save("tab_penalty", L+["\\bottomrule", "\\end{tabular}"])


if __name__ == "__main__":
    for k in sys.argv[2:] or [k for k in dict(globals()) if k.startswith("tab_")]:
        try:
            globals()[k]()
        except Exception as e:
            print("FAILED:", k, repr(e)[:300])
