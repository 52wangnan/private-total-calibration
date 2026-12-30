"""Figures of the paper (fig1 to fig4) and of its supplement (figS1 ...).   usage: figures.py output_folder
[names]"""
import os, sys, warnings, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from collect import *
from registry import all_noise, registry, women, women_noise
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
NAME = {NONE: "No correction", COUNTS: "Private counts", EXPECTED: "Expected covariates",
    SELECTED: "Selected covariates", SINGLE: "One total per result", PTC: "PTC"}
STYLE = {NONE: dict(color=ORANGE, ls="-", marker="s", ms=3.4),
    COUNTS: dict(color=GREY, ls="--", marker="D", ms=3.),
    EXPECTED: dict(color=DARK, ls="-.", marker="^", ms=3.8),
    SELECTED: dict(color=GREY, ls=":", marker="v", ms=3.8),
    SINGLE: dict(color="#7FA6D3", ls="-", marker="s", ms=3.2),
    PTC: dict(color=BLUE, ls="-", marker="o", ms=4.)}


def title(a, s):
    a.set_title(s, loc='left', fontweight='bold', pad=4)


def save(fig, n):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{n}.pdf")
    fig.savefig(f"{OUT}/{n}.png", dpi=300)
    plt.close(fig)


def line(m, **k):
    return plt.Line2D([], [], **{**STYLE[m], **k})


def log_ticks(a, t, lim, x=False):
    f = "x" if x else "y"
    getattr(a, f"set_{f}scale")("log")
    getattr(a, f"set_{f}lim")(*lim)
    getattr(a, f"set_{f}ticks")(t)
    getattr(a, f"set_{f}ticklabels")([f"{v:g}" for v in t])
    a.minorticks_off()


def top_legend(fig, h, l, ncol, y=1.0, space=1.6, length=2.1):
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(.5, y), ncol=ncol, handlelength=length,
        columnspacing=space, handletextpad=.45)


def fig1():
    """The steps of the method with the numbers of the registry."""
    N, S, L, w, d0, d1, d2 = registry()
    lo, hi, _ = women(2.)
    fig, a = plt.subplots(figsize=(W, 2.75))
    a.set(xlim=(-.3, 100.3), ylim=(0, 40.7))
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

    for x, s in ((13.5, "Before the first erasure"), (50, "After every round of erasures"),
            (86.5, "For every result")):
        a.text(x, 39, s, ha="center", va="center", color=DARK)
    box(0, 25, 27, 11.5, "Original data", f"{N.sum():,.0f} patients,\ndifference of {d0:.1f} points")
    box(36.5, 25, 27, 11.5, "Remaining records", f"{L.sum():,.0f} patients,\ntoo few with a complication")
    box(73, 25, 27, 11.5, "No correction", f"difference of {d2:.1f} points,\nselection bias", ORANGE,
        "#FDF3E7", ORANGE)
    box(0, 1, 27, 18.5, "Step 1: choose and store",
        f"four counts, for example {S[0]:,.0f}\npatients with a complication\nafter the new treatment, and\none sum for the women", BLUE, "#EEF3FA", BLUE)
    box(36.5, 1, 27, 18.5, "Step 2: weight",
        f"{L[0]:,.0f} remaining patients of\nthis group receive weights\nof {w[0]:.2f}, the others\nof about {w[1]:.2f}", BLUE, "#EEF3FA", BLUE)
    box(73, 1, 27, 18.5, "Step 3: state the range",
        f"all patients: {d1:.1f} \u00b1 {1.96*all_noise():.1f} points;\nwomen: {d0:.1f} \u00b1 {1.96*women_noise():.1f} points;\nwithout the sum for the women:\n{lo:.1f} to {hi:.1f} points", BLUE, "#EEF3FA", BLUE)
    arrow((13.5, 25), (13.5, 19.5))
    arrow((27, 30.75), (36.5, 30.75))
    a.text(31.75, 32.3, "erasure", ha="center", fontsize=8.5)
    arrow((27, 10.25), (36.5, 10.25), BLUE)
    a.text(31.75, 11.8, "totals", ha="center", fontsize=8.5, color=BLUE)
    arrow((50, 25), (50, 19.5))
    arrow((63.5, 10.25), (73, 10.25), BLUE)
    a.text(68.25, 11.8, "weights", ha="center", fontsize=8.5, color=BLUE)
    arrow((63.5, 30.75), (73, 30.75), ORANGE)
    save(fig, "fig1")


def fig2():
    """The best totals for two planned results in an artificial example: contributions of 1,000 people and the
    best ellipse (a), and the two parts of the criterion for ellipses of the same shape (b)."""
    from choice import budget, ellipsoid, project
    from ptc import noise_multiplier
    from matplotlib.patches import Ellipse
    n = 1000
    r = np.random.default_rng(8)
    y = r.normal(size=(n, 2))@np.linalg.cholesky([[1, .6], [.6, 1]]).T/np.sqrt(r.chisquare(6, n)/6)[:, None]
    y = (y-y.mean(0))/y.std(0)
    lam = budget(n, 2**.5*noise_multiplier(1., 1e-6), .1, 2.)[1]
    v, B, shift = ellipsoid(y, np.zeros(n, int), 1, lam, extra=0.)
    l, V = np.linalg.eigh(B@B.T)
    Z = (y-shift)@V
    X, nu = project(Z, l)
    near = X@V.T+shift
    out = nu > 0
    size = np.geomspace(.25, 4, 97)
    lost = np.array([((Z-project(Z, t*t*l)[0])**2).sum(1).mean() for t in size])
    noise = lam*size**2*l.sum()
    assert abs(size[(lost+noise).argmin()]-1) < .05 and abs((lost+noise).min()-v) < 1e-3
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.55), gridspec_kw=dict(wspace=.24, left=.062, right=.99, top=.9,
        bottom=.165, width_ratios=(1.12, 1)))
    a = ax[0]
    a.grid(False)
    a.plot(*y[~out].T, ls="", marker="o", ms=1.7, mew=0, color="#7FA6D3")
    for p, q in zip(y[out], near[out]):
        a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>,head_width=.13,head_length=.26", lw=.55,
            color=ORANGE, shrinkA=0, shrinkB=0))
    a.plot(*y[out].T, ls="", marker="o", ms=2.6, mew=0, color=ORANGE)
    a.add_patch(Ellipse(shift[0], 2*np.sqrt(l[1]), 2*np.sqrt(l[0]),
        angle=np.degrees(np.arctan2(V[1, 1], V[0, 1])), fc="none", ec=BLUE, lw=1.3))
    a.set(xlabel="Contribution to result 1", ylabel="Contribution to result 2", aspect="equal",
        xlim=(-5.7, 5.7), ylim=(-3.95, 3.95), xticks=range(-4, 5, 2), yticks=range(-2, 3, 2))
    assert (np.abs(y).max(0) < (5.7, 3.95)).all()
    title(a, "(a) Contributions and best ellipse")
    a = ax[1]
    a.plot(size, lost, color=ORANGE, ls="--", label="part that is cut off")
    a.plot(size, noise, color=GREY, ls="-.", label="noise of the totals")
    a.plot(size, lost+noise, color=BLUE, label="sum")
    a.plot(1, v, marker="o", color=BLUE, ms=4.5)
    a.set_xscale("log")
    a.set_xticks([.5, 1, 2])
    a.set_xticklabels(["0.5", "1", "2"])
    a.minorticks_off()
    a.set(xlabel="Size of the ellipse (best size = 1)", ylabel="Function $F$", xlim=(.36, 2.8), ylim=(0, .6),
        yticks=(0, .2, .4, .6))
    a.legend(loc="upper center", bbox_to_anchor=(.53, 1.02), handlelength=2.2, labelspacing=.25)
    title(a, "(b) Balance of the two errors")
    save(fig, "fig2")


def fig3():
    """Design error by Theorem 2 and half width of the observed ranges for five choices of the totals."""
    M = (COUNTS, EXPECTED, SELECTED, SINGLE, PTC)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw=dict(wspace=.2, left=.07, right=.995, top=.82,
        bottom=.15))
    shift = np.linspace(-.24, .24, len(M))
    for i, s in enumerate(STUDIES):
        x = run("main", s, "strong")
        ax[0].plot([i-.36, i+.36], [exact()[s]["value"]]*2, color=BLACK, lw=1.2)
        for d, m in zip(shift, M):
            ax[0].plot(i+d, x.bound(m), **STYLE[m])
            ax[1].plot(i+d, x.range(m)[2].mean(), **STYLE[m])
    for a, t in zip(ax, ("(a) Design error", "(b) Half width of the ranges")):
        a.set_xticks(range(len(STUDIES)))
        a.set_xticklabels([LABEL[s].replace(" ", "\n") for s in STUDIES], fontsize=8.5)
        a.set_xlim(-.55, len(STUDIES)-.45)
        a.tick_params(axis="x", length=0)
        title(a, t)
    log_ticks(ax[0], [.1, .3, 1, 3, 10], (.08, 14))
    log_ticks(ax[1], [.1, .3, 1, 3, 10], (.08, 14))
    ax[0].set_ylabel("Standard errors of the original result")
    top_legend(fig, [line(m, ls="") for m in M]+[plt.Line2D([], [], color=BLACK, lw=1.2)],
        [NAME[m] for m in M]+["Smallest possible"], 6, y=1.0, space=1.1, length=1.3)
    save(fig, "fig3")


ONE = {"eps": 1, "size": 1, "pilot": 1000}  # values of the main comparison


def mean_deviation(kind, v, m):
    """Mean deviation of the 60 results for one value of a setting. The value of the main comparison comes
    from the runs with the same seeds ("parts") or, for the pilot sample, from the main runs."""
    X = [run("parts", s, "") if kind != "pilot" and v == ONE[kind] else run("main", s, "strong_and_unstored")
        if kind == "pilot" and v == ONE[kind] else run(kind, s, f"{v:g}") for s in STUDIES]
    return pool(X, m).mean()
ROUNDS = (0, 2, 4, 6, 8, 10)


def rounds(m, L=None):
    """Mean deviation of the 60 results after 2, 4, ... rounds of erasures, or the mean coverage of the
    intervals for the factor L."""
    out = []
    for s in STUDIES:
        z = merge(f"waves/{s}-*.npz")
        E = z["E"]
        i = [str(x) for x in z["methods"]].index(m)
        e0, s0 = E[:, 0, 0, :, 0], E[:, 0, 0, :, 1]
        d = (E[:, :, i, :, 0]-e0[:, None])/s0[:, None]
        out.append(np.sqrt(np.nanmean(d**2, 0)))
    return np.mean([x.mean(1) for x in out], 0)


def distance(m, model):
    """Root mean squared difference between the predictions of a model trained after the erasures and those of
    the model of the original data in percentage points, per data set (as in run_risk.py)."""
    Z = [merge(f"risk/{s}-*.npz") for s in STUDIES]
    return np.array([100*z["D"][:, model, [str(x) for x in z["models"]].index(m), 4].mean() for z in Z])


def fig4():
    """Privacy parameter, size of the data, rounds of erasures and models trained after erasures."""
    fig, ax = plt.subplots(1, 4, figsize=(W, 2.3), gridspec_kw=dict(wspace=.3, left=.062, right=.995, top=.79,
        bottom=.18))
    M = (NONE, COUNTS, EXPECTED, PTC)
    for a, kind, V, xl, t in ((ax[0], "eps", (.25, .5, 1, 2, 4), "Privacy parameter $\\varepsilon$",
            "(a) Protection"), (ax[1], "size", (.1, .2, .4, 1), "Share of the data used",
            "(b) Size of the data")):
        for m in M:
            a.plot(V, [mean_deviation(kind, v, m) for v in V], **STYLE[m])
        a.set_xscale("log")
        a.set_xticks(V)
        a.set_xticklabels([f"{v:g}" for v in V])
        a.minorticks_off()
        a.set_xlabel(xl)
        title(a, t)
    for m in M:
        ax[2].plot(ROUNDS[1:], rounds(m)[1:], **STYLE[m])
    ax[2].set_xticks(ROUNDS[1:])
    ax[2].set_xlabel("Rounds of erasures")
    title(ax[2], "(c) Repeated erasures")
    ax[0].set_ylabel("Mean deviation (standard errors)")
    for a in ax[:3]:
        log_ticks(a, [.1, .3, 1, 3, 10, 30], (.2, 40))
    a = ax[3]
    p = a.get_position()
    a.set_position([p.x0+.035, p.y0, p.width-.035, p.height])
    a.set_xlim(-.55, 1.55)
    a.set_xticks((0, 1))
    a.set_xticklabels(("Logistic\nregression", "Gradient\nboosting"))
    a.tick_params(axis="x", length=0)
    a.set_ylabel("Distance (percentage points)", labelpad=2)
    title(a, "(d) Later models")
    for m, d in zip(M, (-.27, -.09, .09, .27)):
        for k in (0, 1):
            a.plot(k+d, distance(m, k).mean(), **{**STYLE[m], "ls": ""})
    a.set_ylim(0, None)
    top_legend(fig, [line(m) for m in M], [NAME[m] for m in M], 4)
    save(fig, "fig4")


def figS1():
    """An observer who knows everything but one bit."""
    from ptc import noise_multiplier
    from scipy.stats import norm
    fig, a = plt.subplots(figsize=(4.6, 2.5))
    fig.subplots_adjust(.105, .165, .70, .97)
    K = np.arange(1, 21)
    eps = np.geomspace(.1, 10, 200)
    for e, c, ls in ((.25, GREY, "--"), (1, BLUE, "-"), (4, ORANGE, "-.")):
        a.plot(K, 100*norm.cdf(K/(2*noise_multiplier(e, 1e-6))), color=c, ls=ls,
            marker="o" if e == 1 else "s" if e == 4 else "D", ms=3, label=f"PTC, $\\varepsilon={e:g}$")
    a.axhline(100, color=BLACK, lw=1, label="exact totals")
    a.axhline(50, color=GREY, lw=.8, ls=":", label="guess")
    a.set(xlabel="People whose records are erased together", ylabel="Correct decisions (%)", ylim=(45, 103),
        xticks=[1, 5, 10, 15, 20])
    a.legend(loc="center left", bbox_to_anchor=(1.02, .5), ncol=1)
    save(fig, "figS1")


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
