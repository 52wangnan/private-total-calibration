"""Figures of the paper (fig1 to fig5) and of its supplement (figS1 to figS3).  usage: figures.py
output_folder [names]"""
import sys, os, warnings, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from collect import *
from tables import NAME as TABLE_NAME, registry
from ptc import noise_multiplier
from scipy.stats import norm
warnings.filterwarnings("ignore")
plt.rcParams.update({'font.family': ['Times New Roman', 'STIXGeneral'], 'mathtext.fontset': 'custom',
    'mathtext.rm': 'Times New Roman', 'mathtext.it': 'Times New Roman:italic',
    'mathtext.bf': 'Times New Roman:bold', 'mathtext.cal': 'Times New Roman:italic',
    'mathtext.sf': 'Times New Roman', 'mathtext.tt': 'Times New Roman', 'font.size': 9, 'axes.labelsize': 9,
    'axes.titlesize': 9, 'legend.fontsize': 8.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    'axes.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False, 'xtick.major.width': .6,
    'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.grid': True,
    'axes.grid.axis': 'y', 'grid.color': '#E3E3E3', 'grid.linewidth': .5, 'axes.axisbelow': True,
    'lines.linewidth': 1.3, 'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.dpi': 600})
BLUE, ORANGE, GREY, BLACK, LIGHT, DARK = '#1F5FA6', '#E07B00', '#8C8C8C', '#111111', '#C9D9EC', '#5A5A5A'
W = 6.76
OUT = sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
NAME = {**TABLE_NAME, "PTC": "PTC"}
STYLE = {"original cohort": dict(color=BLACK, ls="-", lw=.8),
    "remaining records": dict(color=ORANGE, ls="-", marker="s", ms=3.4),
    "noisy counts": dict(color=GREY, ls="--", marker="D", ms=2.8),
    "finer noisy counts": dict(color=DARK, ls="-.", marker="^", ms=3.2),
    "PTC": dict(color=BLUE, ls="-", marker="o", ms=3.6)}


def title(a, s):
    a.set_title(s, loc='left', fontweight='bold', pad=4)


def top_legend(fig, h, l, ncol, y=1.0, space=1.6):
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(.5, y), ncol=ncol, handlelength=2.1,
        columnspacing=space, handletextpad=.45)


def save(fig, n):
    fig.savefig(f"{OUT}/{n}.pdf")
    fig.savefig(f"{OUT}/{n}.png", dpi=300)
    plt.close(fig)


def line(m):
    return plt.Line2D([], [], **STYLE[m])


def log_ticks(a, t, lim):
    a.set_yscale("log")
    a.set_ylim(*lim)
    a.set_yticks(t)
    a.set_yticklabels([f"{x:g}" for x in t])
    a.minorticks_off()


# ---------------------------------------------------------------- figures of the paper
def fig1():
    """The steps of the method with the numbers of the registry."""
    N, S, L, w, d0, d1, d2 = registry()
    fig, a = plt.subplots(figsize=(W, 2.62))
    a.set(xlim=(-.3, 100.3), ylim=(0, 38.8))
    a.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    def box(x, y, w, h, head, text, ec=GREY, fc="white", hc=BLACK):
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.9", ec=ec, fc=fc,
            lw=.9))
        a.text(x+w/2, y+h-2.7, head, ha="center", va="center", fontweight="bold", color=hc)
        a.text(x+w/2, (y+y+h-4.4)/2, text, ha="center", va="center", linespacing=1.25, fontsize=8.5)

    def arrow(p, q, c=DARK, **k):
        a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=.9, color=c, shrinkA=0,
            shrinkB=0, **k))

    for x, s in ((13, "Before the first erasure"), (50, "After every round of erasures"),
            (87, "For every result")):
        a.text(x, 37, s, ha="center", va="center", color=DARK)
    box(0, 21, 26, 13, "Original data", f"{N.sum():,.0f} patients,\ndifference of {d0:.1f} points")
    box(37, 21, 26, 13, "Remaining records", f"{L.sum():,.0f} patients,\ntoo few with a complication")
    box(74, 21, 26, 13, "No correction", f"difference of {d2:.1f} points,\nselection bias", ORANGE, "#FDF3E7",
        ORANGE)
    box(0, 1, 26, 15.5, "Step 1: store",
        f"noisy totals, such as {S[0]:,.0f}\nwith a complication after\nthe new treatment", BLUE, "#EEF3FA",
        BLUE)
    box(37, 1, 26, 15.5, "Step 2: weight",
        f"{L[0]:,.0f} remaining patients of this\ngroup receive weights of {w[0]:.2f},\nthe others of about {w[1]:.2f}", BLUE, "#EEF3FA", BLUE)
    box(74, 1, 26, 15.5, "Step 3: check and report",
        f"test with check totals,\ndifference of {d1:.1f} points\nand its standard errors", BLUE, "#EEF3FA",
        BLUE)
    arrow((13, 21), (13, 16.5))
    arrow((26, 27.5), (37, 27.5))
    a.text(31.5, 29.1, "erasure", ha="center", fontsize=8.5)
    arrow((26, 8.75), (37, 8.75), BLUE)
    a.text(31.5, 10.35, "totals", ha="center", fontsize=8.5, color=BLUE)
    arrow((50, 21), (50, 16.5))
    arrow((63, 8.75), (74, 8.75), BLUE)
    a.text(68.5, 10.35, "weights", ha="center", fontsize=8.5, color=BLUE)
    arrow((63, 27.5), (74, 27.5), ORANGE)
    save(fig, "fig1")


def fig2():
    """Smallest possible deviation by the size of the data and the number of people who are hidden
    together."""
    z = np.load(R+"tradeoff.npz")
    T, nm = z["table"], z["name"]
    rg = float(z["rho"]*z["gamma"])
    fig, a = plt.subplots(figsize=(W*.72, 2.45))
    fig.subplots_adjust(left=.13, right=.70, top=.965, bottom=.165)
    n = T[nm == "all leavers"][:, 0]
    a.loglog(n, np.full(len(n), rg), color=ORANGE)
    a.loglog(n, .5/np.sqrt(n)*np.sqrt(2/np.pi), color=GREY, lw=1, ls=(0, (6, 2)))
    for g, ls in (("100", ":"), ("10", "--"), ("1", "-")):
        q = T[nm == g]
        a.loglog(q[:, 0], q[:, 5], ls, color=BLUE)
        a.text(1.25e6, q[-1, 5], {"1": "every single person hidden", "10": "groups of 10 hidden",
            "100": "groups of 100 hidden"}[g], color=BLUE, va="center", fontsize=8.5)
    a.text(1.25e6, rg, "all erased records hidden", color=ORANGE, va="center", fontsize=8.5)
    a.text(1.25e6, .5/1e3*np.sqrt(2/np.pi), "sampling error", color=DARK, va="center", fontsize=8.5)
    a.set(xlabel="Number of people in the original data, $n$", ylabel="Deviation from the original result",
        xlim=(100, 1e6), ylim=(2e-7, .15))
    a.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    a.minorticks_off()
    save(fig, "fig2")


def swarm(v, step=.085, width=.055):
    """Vertical offsets with which dots do not overlap on a logarithmic axis."""
    x = np.log10(v)
    y = np.zeros(len(v))
    placed = []
    for i in np.argsort(x):
        for k in range(60):
            c = step*((k+1)//2)*(1 if k % 2 else -1)
            if all(abs(x[i]-a) > width or abs(c-b) >= step*.99 for a, b in placed):
                break
        y[i] = c
        placed.append((x[i], c))
    return y


def fig3():
    """Deviation of the 60 results from the original ones in the two scenarios."""
    M = ("PTC", "noisy counts", "remaining records")
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.45), sharex=True, sharey=True,
        gridspec_kw=dict(wspace=.06, left=.15, right=.995, top=.90, bottom=.165))
    for a, rule, t in zip(ax, SHARE, ("(a) 5% scenario", "(b) 15% scenario")):
        X = [run("main", s, rule) for s in STUDIES]
        a.axvline(1, color=BLACK, lw=.8)
        a.grid(False)
        for r, m in enumerate(M):
            d = np.concatenate([x.distance[m] for x in X])
            v = np.maximum(d, .012)
            assert v.max() < 60
            a.plot(v, r+swarm(v), ls="", marker="o", ms=3, color=STYLE[m]["color"], mec="white", mew=.25)
            a.text(63, r+.31, f"{(d > 1).sum()} of 60 above 1", ha="right", va="bottom", fontsize=8.5,
                color=STYLE[m]["color"] if m != "noisy counts" else DARK)
        a.set_xscale("log")
        a.set_xlim(.01, 70)
        a.set_ylim(-.55, 2.72)
        a.set_xticks([.01, .1, 1, 10])
        a.set_xticklabels(["0.01", "0.1", "1", "10"])
        a.minorticks_off()
        a.set_yticks([0, 1, 2])
        a.set_yticklabels([NAME[m] for m in M], fontsize=9)
        a.tick_params(axis="y", length=0)
        title(a, t)
        a.set_xlabel("Deviation from the original result (standard errors)")
    save(fig, "fig3")


def rounds(rule, folder="waves_each"):
    """Deviations of all results after every second round of erasures: shares of the people who have gone, and
    {method: array (rounds, 60 results)}."""
    D = {}
    for s in STUDIES:
        z = merge(f"{folder}/{s}-{rule}-*.npz")
        L = [str(m) for m in z["methods"]]
        E = z["E"][..., 0]
        o = E[:, 0, L.index("original cohort")]
        sd = np.sqrt(((o-z["truth"])**2).mean(0))
        share = z["share"]
        for m in L[1:]:
            D.setdefault(m, []).append(np.sqrt(((E[:, :, L.index(m)]-o[:, None])**2).mean(0))/sd)
    return share, {m: np.concatenate(v, 1) for m, v in D.items()}


def fig5():
    """Results above one standard error after repeated rounds of erasures."""
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3), sharex=True, sharey=True,
        gridspec_kw=dict(wspace=.08, left=.075, right=.845, top=.90, bottom=.175))
    for a, rule, t in zip(ax, SHARE, ("(a) Reasons of the 5% scenario", "(b) Reasons of the 15% scenario")):
        x, D = rounds(rule)
        for m in ("remaining records", "noisy counts", "PTC"):
            y = (D[m] > 1).sum(1)
            a.plot(100*x, y, **STYLE[m], clip_on=False)
            a is ax[1] and a.text(31.5, y[-1]+{"PTC": 3, "noisy counts": -3}.get(m, 0), NAME[m],
                color=STYLE[m]["color"] if m != "noisy counts" else DARK, va="center", fontsize=8.5)
        a.set(xlim=(0, 30.5), ylim=(-1.5, 60), xlabel="Erased records (%)")
        a.set_xticks([0, 6, 12, 18, 24, 30])
        a.set_yticks([0, 15, 30, 45, 60])
        title(a, t)
    ax[0].set_ylabel("Results above 1 SE (of 60)")
    save(fig, "fig5")


REF = {"eps": 1, "strength": 1, "size": 1., "stored": 2}


def theory(v, m):
    """Mean deviation that the theory predicts along a grid. PTC without covariate totals equals the
    counts."""
    T = {s: sweeps(s) for s in STUDIES}
    X = (sorted(set.intersection(*[{d["x"] for d in T[s]["grid"][v]} for s in T])) if v != "stored"
        else [0, 1, 2, 4])
    at = lambda s, x: next(d for d in T[s]["grid"][v] if d["x"] == x)["noisy counts" if v == "stored" and x
        == 0 else m]["deviation"]
    return X, [np.concatenate([at(s, x) for s in T]).mean() for x in X]


def simulated(v, x, m):
    zero = v == "stored" and x == 0
    Q = [run("standard", s, "all") if x == REF[v] or zero else run(v, s, f"{x:g}") for s in STUDIES]
    return (np.nan if any(r is None for r in Q) else np.concatenate(
        [r.distance["noisy counts" if zero else m] for r in Q]).mean())


def fig4():
    """Share of erased records, number of covariates, privacy parameter and size of the data: theory (lines)
    and simulation (markers)."""
    fig, ax = plt.subplots(2, 2, figsize=(W, 3.95), gridspec_kw=dict(wspace=.24, hspace=.52, left=.075,
        right=.985, top=.865, bottom=.105))
    ax = ax.ravel()
    a = ax[0]
    n = {s: d["n"] for s, d in json.load(open(R+"facts.json")).items()}
    big = max(n, key=n.get)
    rest = [v for s, v in n.items() if s != big]
    for s in STUDIES:
        P = sorted([d for d in sweeps(s)["plane"] if d["strength"] == 1], key=lambda d: d["share"])
        a.plot([100*d["share"] for d in P], [np.mean(d["remaining records"]["deviation"]) for d in P],
            color=ORANGE, lw=1.3 if s == big else .8)
        # rounds in which all erasures together follow the 15% scenario
        z = merge(f"waves/{s}-strong-*.npz")
        E = z["E"][..., 0]
        o = E[:, 0, 0]
        sd = np.sqrt(((o-z["truth"])**2).mean(0))
        d = (np.sqrt(((E[:, :, 1]-o[:, None])**2).mean(0))/sd).mean(1)
        k = [1, 2, 5]
        a.plot(100*z["share"][k], d[k], ls="", marker="s", ms=3 if s == big else 2.4, color=ORANGE)
    a.axhline(1, color=BLACK, lw=.7)
    a.set_xscale("log")
    a.set_xlim(.1, 30)
    a.set_xticks([.1, .3, 1, 3, 10, 30])
    a.set_xticklabels(["0.1", "0.3", "1", "3", "10", "30"])
    log_ticks(a, [.1, .3, 1, 3, 10, 30], (.04, 40))
    a.set_xlabel("Erased records (%)")
    title(a, "(a) Share of erased records, no correction")
    a.text(.62, 3.6, f"{LABEL[big]}\n({n[big]:,} people)", ha="right", va="center", fontsize=8.5,
        linespacing=1.1, color=DARK)
    a.text(28, .24, f"other data sets\n({min(rest):,} to {max(rest):,} people)", ha="right", va="center",
        fontsize=8.5, linespacing=1.1, color=DARK)
    for a, v, xl, t in zip(ax[1:], ("stored", "eps", "size"),
            ("Covariates per block", "Privacy parameter, $\\varepsilon$", "Share of each data set used"),
            ("(b) Number of covariates", "(c) Privacy parameter", "(d) Size of the data")):
        for m in ("noisy counts", "PTC"):
            if v == "stored" and m != "PTC":
                continue
            X, Y = theory(v, m)
            a.plot(X, Y, color=STYLE[m]["color"], ls=STYLE[m]["ls"], lw=1.2)
            a.plot(X, [simulated(v, x, m) for x in X], ls="", marker=STYLE[m]["marker"], ms=3.6,
                color=STYLE[m]["color"])
        a.set(xlabel=xl, ylim=(0, 1.1))
        a.axhline(1, color=BLACK, lw=.7)
        title(a, t)
    ax[3].set_xscale("log")
    ax[3].set_xticks([.1, .2, .4, 1])
    ax[3].set_xticklabels(["0.1", "0.2", "0.4", "1"])
    ax[3].minorticks_off()
    ax[2].set_xscale("log", base=2)
    ax[2].set_xticks([.25, .5, 1, 2, 4])
    ax[2].set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax[1].set_xticks([0, 1, 2, 3, 4])
    for a in (ax[0], ax[2]):
        a.set_ylabel("Mean deviation (SE)")
    top_legend(fig, [line(m) for m in ("remaining records", "noisy counts", "PTC")]
        +[plt.Line2D([], [], color=DARK, lw=1.2), plt.Line2D([], [], color=DARK, ls="", marker="o", ms=3.6)],
        [NAME[m] for m in ("remaining records", "noisy counts", "PTC")]+["prediction", "simulation"], 5,
        y=1.003, space=1.5)
    save(fig, "fig4")


# ---------------------------------------------------------------- figures of the supplement
def figS1():
    """What an observer can learn about a person."""
    # the best decision between two neighbouring data sets
    fig, b = plt.subplots(figsize=(W*.62, 2.45))
    fig.subplots_adjust(left=.13, right=.98, top=.965, bottom=.165)
    e = np.geomspace(.25, 4, 41)
    q = np.array([noise_multiplier(x, 1e-6) for x in e])
    b.axhline(1, color=ORANGE)
    b.plot(e, 1/(1+np.exp(-e)), "--", color=GREY)
    for k in (10, 1):
        b.plot(e, norm.cdf(k/(2*q)), color=BLUE, lw=1.3 if k == 1 else 1, marker="o" if k == 1 else "s",
            ms=3.4, mfc=BLUE if k == 1 else "white", markevery=10)
    b.set_xscale("log", base=2)
    b.set(xlabel="Privacy parameter, $\\varepsilon$", ylabel="Correct decisions of the observer",
        ylim=(.45, 1.06), xlim=(.21, 4.8))
    b.set_xticks([.25, .5, 1, 2, 4])
    b.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    b.minorticks_off()
    for x, y, s, c, ha in ((.23, 1.015, "one person, exact totals", ORANGE, "left"),
            (.23, .80, "ten people,\nPTC", BLUE, "left"),
            (4.6, .745, "one person, limit of\ndifferential privacy", DARK, "right"),
            (4.6, .535, "one person, PTC", BLUE, "right")):
        b.text(x, y, s, color=c, fontsize=8.5, ha=ha, linespacing=1.1)
    save(fig, "figS1")


def figS2():
    """Rounds of erasures, every round as in the 15% scenario: relative error and coverage of the results that
    need the remaining records."""
    M = ("remaining records", "noisy counts", "finer noisy counts", "PTC")
    fig, ax = plt.subplots(2, 5, figsize=(W, 3.5), sharex=True, sharey="row",
        gridspec_kw=dict(wspace=.12, hspace=.16, left=.075, right=.99, top=.855, bottom=.115))
    for j, s in enumerate(STUDIES):
        z = merge(f"waves_each/{s}-strong-*.npz")
        a, b = ax[:, j]
        title(a, LABEL[s])
        D = z["E"][..., 0]-z["truth"]
        rm = np.sqrt(np.nanmean(D**2, 0))
        rel = rm/rm[:, :1]
        k = z["kinds"] == "unplanned"
        x = 100*z["share"]
        L = [str(m) for m in z["methods"]]
        C = 100*(np.abs(D) < 1.96*z["E"][..., 1]).mean(0)
        for m in M:
            q = L.index(m)
            a.plot(x, [gm(rel[t, q, k]) for t in range(len(x))], **STYLE[m])
            b.plot(x, C[:, q][:, k].mean(1), **STYLE[m])
        log_ticks(a, [1, 2, 5, 10, 20, 50], (.9, 60))
        b.axhline(95, color=BLACK, lw=.7)
        b.set(xlim=(0, 31), ylim=(0, 103))
        b.set_xticks([0, 10, 20, 30])
        b.set_yticks([0, 25, 50, 75, 95])
    ax[0, 0].set_ylabel("Relative error")
    ax[1, 0].set_ylabel("Coverage (%)")
    fig.supxlabel("Erased records (%)", fontsize=9, y=.012)
    top_legend(fig, [line(m) for m in M], [NAME[m] for m in M], 4)
    save(fig, "figS2")


def place(level, X, Y, Z):
    """Where the label of a contour line goes: on the line, at the first of some heights that it reaches.
    Lines at the edge get no label."""
    for y in (.6, .85, 1.3, 1.45):
        z = np.array([np.interp(y, Y, Z[:, i]) for i in range(len(X))])
        x = 100*float(np.exp(np.interp(level, z, np.log(X))))
        if z.max() > level and x < 20:
            return x, y


def figS3():
    """Where a correction is needed: predicted mean deviation without correction by the share of erased
    records and the strength of the selection."""
    fig, ax = plt.subplots(1, 5, figsize=(W, 2.3), sharey=True,
        gridspec_kw=dict(wspace=.14, left=.078, right=.992, top=.835, bottom=.185))
    size = json.load(open(R+"facts.json"))
    lev = [0, .25, .5, 1, 2, 5, 10, 100]
    col = ["#FFFFFF", "#FDF1E2", "#FBE0C2", "#F6C48F", "#EFA254", "#E07B00", "#A85B00"]
    for a, s in zip(ax, STUDIES):
        P = sweeps(s)["plane"]
        X, Y = sorted({d["share"] for d in P}), sorted({d["strength"] for d in P})
        Z = np.array(
            [
            [np.mean(next(d for d in P if d["share"] == x and d["strength"]
            == y)["remaining records"]["deviation"]) for x in X] for y in Y])
        a.grid(False)
        a.contourf(np.array(X)*100, Y, Z, levels=lev, colors=col)
        c = a.contour(np.array(X)*100, Y, Z, levels=lev[1:-1], colors=DARK, linewidths=.6)
        a.clabel(c, fmt="%g", fontsize=8, colors=[BLACK]*5+["white"],
            manual=[q for q in (place(v, X, Y, Z) for v in lev[1:-1] if (Z > v).any()) if q])
        a.set_xscale("log")
        a.set_xticks([.1, 1, 10])
        a.set_xticklabels(["0.1", "1", "10"])
        a.minorticks_off()
        a.plot(15, 1, marker="s", ms=3.6, color=BLACK)
        a.set_title(LABEL[s], loc="left", fontweight="bold", pad=14)
        a.text(0, 1.03, f"$n$ = {size[s]['n']:,}", transform=a.transAxes, fontsize=8.5, va="bottom")
    fig.supxlabel("Erased records (%)", fontsize=9, x=.535, y=.012)
    ax[0].set_ylabel("Strength of the influences")
    save(fig, "figS3")


if __name__ == "__main__":
    bad = False
    for k in sys.argv[2:] or [k for k in dict(globals()) if k.startswith("fig")
            and k[3:].lstrip("S").isdigit()]:
        try:
            globals()[k]()
            print("drawn", k)
        except Exception as e:
            print("FAILED:", k, repr(e)[:300])
            bad = True
    sys.exit(bad)
