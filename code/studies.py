"""The five data sets.

A data set is built from a table of raw variables. build() turns the table into the arrays that the analyses
need and into the quantities whose totals are stored: the cell of every record (treatment by outcome by one
subgroup), in which people are counted, its block (treatment by outcome), in which covariate totals are taken,
and the candidate covariates, scaled to [-1, 1] with fixed centres and half ranges, so that the scaling does
not reveal anything about a record. Two covariates are stored unless stated otherwise. Analyses of the kind
"planned" are functions of the stored totals; those of the kind "unplanned" use further variables or
models."""
import os, numpy as np, pandas as pd
import analyses as an

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA", os.path.join(HERE, "..", "data", ""))
YES = (0., 1.)


def scale(D, spec):
    return np.column_stack([np.clip((D[c].values.astype(float)-m)/h, -1, 1) for c, (m, h) in spec.items()])


# rows of length at most 1
def unit(V):
    return V/np.sqrt(V.shape[1]) if V.shape[1] else V


class Records(dict):
    """The arrays R of the records S; an array is cut out when it is used for the first time."""

    def __init__(self, R, S):
        super().__init__()
        self.R, self.S = R, S

    def __missing__(self, k):
        self[k] = v = self.R[k][self.S]
        return v

    def __contains__(self, k):
        return k in self.R


def take(R, S):
    return Records(R, S)


def grid(lo, hi, k=8):
    e = np.linspace(lo, hi, k+1)
    return (e[:-1]+e[1:])/2


def effect(y):
    return lambda R, w: an.effect(R["t"], R[y], w)


def mean(y):
    return lambda R, w: an.mean(R[y], w)


def ratio(a, b):
    return lambda R, w: an.ratio(R[a], R[b], w)


def adjusted(y, start):
    return lambda R, w: an.ipw_effect(R["X"], R["t"], R[y], w, start=start)[:2]


def part(g, f):
    """The analysis f in the subgroup g."""

    def h(R, w):
        k = R[g] > .5
        e, p = f(take(R, k), w[k])
        psi = np.zeros(len(w))
        psi[k] = p*w.sum()/w[k].sum()
        return e, psi

    return h


def coefficient(j, fit, treated=False):
    """Coefficient j of a regression of the outcome on all covariates, with the treatment as last column if
    treated."""

    def h(R, w):
        X = np.c_[R["X"], R["t"]] if treated else R["X"]
        b, infl = fit(X, R["y"], w)[:2]
        return b[j], infl[:, j]

    return h


class Design:
    """Regression matrix with an intercept; the scaling constants are those of the whole data set."""

    def __init__(self, D, cols):
        V = D[cols].values.astype(float)
        self.cols, self.m, self.s = cols, V.mean(0), np.maximum(V.std(0), 1e-9)
        X = self(D)
        keep = np.abs(np.diag(np.linalg.qr(X)[1])) > 1e-6*len(X)**.5
        self.cols, self.m, self.s = [c for c, k in zip(cols, keep[1:])
            if k], self.m[keep[1:]], self.s[keep[1:]]
        self.at = {c: i+1 for i, c in enumerate(self.cols)}

    def __call__(self, D):
        return np.c_[np.ones(len(D)), np.clip((D[self.cols].values.astype(float)-self.m)/self.s, -4, 4)]


class Study:
    """build: table -> dict with R (arrays of the analyses, with alive: can the person still request erasure,
    o: the outcome on which erasure may depend, u: a variable that is not stored), cell, block, C (candidate
    covariates), Gx (baseline covariates and subgroup), table_cell and Gp (numbers and means that an article
    would print). in_cells: variables that the cells determine; classes: {variable: values of its public
    classes}, for private synthetic records, chosen so that no class crosses a limit of the cells; severity:
    the covariate on which erasure may depend, limits: its classes in the finer cells; second: column of C
    with a second covariate on which erasure may depend; group: people who may request erasure together.
    death: columns that say that somebody has died and are zero for everybody who can request erasure."""

    def __init__(self, name, table, build, sizes, analyses, unstored, uses, classes, in_cells, severity,
            limits, second=1, group=None, stored=2):
        self.name, self.table, self.build, self.analyses, self.unstored, self.uses, self.classes, self.in_cells, self.severity, self.group = name, table, build, analyses, unstored, uses, classes, in_cells, np.asarray(severity, float), group
        self.death = ()
        self.ncell, self.nblock, self.ntable = sizes
        self.n = len(table)
        self.kinds = np.array([k for k, _ in analyses.values()])
        self.F = [f for _, f in analyses.values()]
        B = build(table)
        self.R, self.cell, self.block, self.C, self.Gx, self.table_cell, self.Gp = (B[k]
            for k in ("R", "cell", "block", "C", "Gx", "table_cell", "Gp"))
        self.G = unit(self.C[:, :stored])
        self.stored = stored
        self.second = self.C[:, second]
        # where the cells carry classes of the severity already, finer classes replace them
        finer = ((self.cell if self.ncell > self.nblock else self.table_cell)*(len(limits)+1)
            +np.digitize(self.severity, limits))
        self.fine = np.unique(finer, return_inverse=True)[1]
        assert np.abs(self.C).max() <= 1 and np.linalg.norm(self.Gx,
            axis=1).max() <= 1+1e-9 and self.cell.max() < self.ncell and self.block.max(
            ) < self.nblock and all(len(np.unique(self.block[self.cell == c])) <= 1
            for c in range(self.ncell))
        self.columns = list(classes)
        self.sizes = [len(classes[c]) for c in self.columns]
        self.Z = np.column_stack([np.abs(table[c].values.astype(float)[:, None]
            -np.asarray(classes[c], float)[None, :]).argmin(1) for c in self.columns])

    def rebuild(self, Z):
        """The same arrays for artificial records, given as class numbers."""
        return self.build(pd.DataFrame({c: np.asarray(self.classes[c], float)[Z[:, j]] for j,
            c in enumerate(self.columns)}))


def survey():
    """Magazine survey of 6,366 married women on extramarital affairs (Fair 1978). Groups: women with and
    without children."""
    from statsmodels.datasets import fair
    D = fair.load_pandas().data.astype(float)
    D["t"] = (D.children > 0)*1.
    D["y"] = (D.affairs > 0)*1.
    D["often"] = (D.affairs >= 1)*1.
    D["skilled"] = (D.occupation >= 4)*1.
    D["husband"] = (D.occupation_husb >= 5)*1.
    D["more"] = (D.children > 1)*1.
    X = Design(D, ["rate_marriage", "yrs_married", "age", "religious", "educ", "skilled", "husband"])
    at, lg = X.at, an.logistic

    def build(D):
        sub = (D.religious.values >= 2.5)*1.
        C = scale(D, {"rate_marriage": (3, 2), "yrs_married": (12, 12), "age": (30, 13), "educ": (14, 6)})
        y, t = D.y.values*1., D.t.values*1.
        b = (2*t+y).astype(int)
        R = dict(t=t, y=y, X=X(D), devout=sub, other=1-sub, often=D.often.values*1.,
            skilled=D.skilled.values*1., more=D.more.values*1., alive=np.ones(len(D)), o=y,
            u=D.skilled.values*1.)
        return dict(R=R, cell=(2*b+sub).astype(int), block=b, C=C, Gx=unit(np.c_[C, sub]), table_cell=b,
            Gp=np.c_[C, sub])

    P = {"difference": ("planned", effect("y")), "difference, religious women": ("planned",
        part("devout", effect("y"))), "difference, other women": ("planned", part("other", effect("y"))),
        "prevalence": ("planned", mean("y")), "difference in frequent affairs": ("unplanned",
        effect("often")), "difference, skilled occupation": ("unplanned", part("skilled", effect("y"))),
        "prevalence, skilled occupation": ("unplanned", part("skilled", mean("y"))),
        "prevalence, two or more children": ("unplanned", part("more", mean("y"))),
        "log odds ratio, marriage rating": ("unplanned", coefficient(at["rate_marriage"], lg)),
        "log odds ratio, religiousness": ("unplanned", coefficient(at["religious"], lg)),
        "log odds ratio, years married": ("unplanned", coefficient(at["yrs_married"], lg)),
        "log odds ratio, skilled occupation": ("unplanned", coefficient(at["skilled"], lg))}
    K = dict(t=YES, y=YES, often=YES, rate_marriage=range(1, 6), yrs_married=(.5, 2.5, 6, 9, 13, 16.5, 23),
        age=(17.5, 22, 27, 32, 37, 42), religious=range(1, 5), educ=(9, 12, 14, 16, 17, 20), skilled=YES,
        husband=YES, more=YES)
    return Study("Survey", D, build, (8, 4, 4), P, "skilled occupation",
        ("difference, skilled occupation", "prevalence, skilled occupation",
        "log odds ratio, skilled occupation"), K, ("t", "y"), -D.rate_marriage, (-4.5, -3.5, -2.5))


CUT = 20.  # visits per year are cut at this value


def rand():
    """RAND health insurance experiment: 5,638 people who took part from the first year, cost sharing against
    free care, doctor visits per year. left_early marks people whose last recorded year is not the third or
    the fifth, the two agreed lengths of participation; the file does not contain the reasons, and departures
    of people with a five-year term after the third year are missed."""
    import statsmodels.datasets.randhie as m
    d = pd.read_csv(os.path.join(os.path.dirname(m.__file__), "src", "randhie.csv")).sort_values(
        ["zper", "year"])
    g = d.groupby("zper")
    D = g.first()
    last = g.year.max()
    D["y"] = np.minimum(g.mdvis.mean(), CUT)
    D["hospital"] = (g.totadm.sum() > 0)*1.
    D["costly"] = (g.meddol.mean() >= 300)*1.
    keep = D.year == 1
    D, last = D[keep], last[keep]
    D["t"] = 1.-((D.coins == 0) & (D.idp == 0))
    D["limited"] = (D.physlm == 1)*1.
    D["black"] = (D.black >= .5)*1.
    D["health"] = D.hlthg+2*D.hlthf+3*D.hlthp
    D["child"] = (D.xage < 18)*1.
    left = ~last.isin([3, 5]).values
    D = D.reset_index(drop=True)
    dummies = lambda D: D.assign(child=(D.xage < 18)*1.,
        **{c: (D.health == j+1)*1. for j, c in enumerate(("hlthg", "hlthf", "hlthp"))})
    X = Design(dummies(D), ["xage", "child", "female", "black", "income", "educdec", "num", "mhi", "disea",
        "limited", "hlthg", "hlthf", "hlthp"])
    at, po = X.at, an.poisson
    lo, hi = np.array([0, 1, 3, 8.]), np.array([1, 3, 8, CUT])

    def build(D):
        D = dummies(D)
        y, t, sub = D.y.values.astype(float), D.t.values*1., D.child.values
        k = np.digitize(y, lo[1:])
        pos = np.clip((y-((lo+hi)/2)[k])/((hi-lo)/2)[k], -1, 1)
        b = (4*t+k).astype(int)
        C = np.c_[pos, scale(D, {"disea": (11, 14), "income": (8000, 8000), "xage": (30, 30),
            "educdec": (12, 6), "mhi": (75, 25), "health": (1.5, 1.5)})]
        C = np.clip(C, -1, 1)
        R = dict(t=t, y=y, X=X(D), child=sub, adult=1-sub, frequent=(y >= 3)*1., female=D.female.values*1.,
            limited=D.limited.values*1., hospital=D.hospital.values*1., costly=D.costly.values*1.,
            alive=np.ones(len(D)), o=(y >= 3)*1., u=D.costly.values*1.)
        return dict(R=R, cell=(2*b+sub).astype(int), block=b, C=C, Gx=unit(np.c_[C[:, 1:], sub]),
            table_cell=b, Gp=np.c_[y/CUT, C[:, 1:], sub])

    P = {"effect": ("planned", effect("y")), "effect on frequent visits, children": ("planned",
        part("child", effect("frequent"))), "effect on frequent visits, adults": ("planned",
        part("adult", effect("frequent"))), "mean visits": ("planned", mean("y")),
        "effect, women and girls": ("unplanned", part("female", effect("y"))),
        "effect, physical limitation": ("unplanned", part("limited", effect("y"))),
        "effect on hospital stays": ("unplanned", effect("hospital")),
        "effect on high spending": ("unplanned", effect("costly")),
        "share with high spending": ("unplanned", mean("costly")),
        "log rate ratio, female": ("unplanned", coefficient(at["female"], po)),
        "log rate ratio, income": ("unplanned", coefficient(at["income"], po)),
        "log rate ratio, treatment": ("unplanned", coefficient(len(at)+1, po, True))}
    K = dict(t=YES, y=(0, .33, .74, 1.25, 1.75, 2.59, 3.4, 4.5, 6.49, 9.5, 13, 18), hospital=YES, costly=YES,
        xage=(2, 7, 12, 15.9, 20, 27, 35, 45, 57), female=YES, black=YES,
        income=(1000, 3500, 5500, 7500, 9500, 12000, 16000), educdec=(5, 8, 10, 12, 14, 16, 18),
        num=(1, 2, 3, 4, 5, 6, 8), mhi=(45, 60, 70, 77, 84, 92), disea=(2, 5, 8, 10.5, 13.5, 17, 22, 30, 45),
        limited=YES, health=range(4))
    s = Study("RAND", D, build, (16, 8, 8), P, "high spending",
        ("effect on high spending", "share with high spending"), K, ("t",), D.disea, (6, 11.7, 16), second=0)
    s.left_early = left
    return s


ICU = {"sofa": (5, 10), "age": (60, 30), "lactate_max": (2, 8), "prior_cci": (0, 8), "creatinine_max": (1, 4),
    "bun_max": (20, 60), "bicarbonate_min": (22, 12), "platelets_min": (200, 200), "mbp_mean": (80, 30),
    "heart_rate_mean": (85, 40), "resp_rate_mean": (18, 12), "vasopressor_base": (0, 1),
    "emergency_admission": (0, 1), "unit_micu": (0, 1)}
RANGES = {"age": (19.5, 99.5), "weight": (40, 160), "sofa": (0, 16), "lactate_max": (0, 12),
    "ph_min": (7, 7.6), "albumin_min": (1, 5), "albumin_recent": (1, 5), "creatinine_max": (0, 6),
    "bun_max": (0, 120), "bicarbonate_min": (8, 40), "platelets_min": (0, 500), "wbc_max": (0, 40),
    "hemoglobin_min": (4, 16), "bilirubin_max": (0, 12), "inr_max": (.8, 5), "mbp_mean": (50, 120),
    "mbp_min": (30, 100), "heart_rate_mean": (45, 135), "resp_rate_mean": (8, 36),
    "temperature_mean": (34, 40), "spo2_mean": (88, 100), "pre_icu_days": (0, 14),
    "crystalloid_ml_base": (0, 8000), "prior_adm_1y": (0, 8), "prior_hosp_days_1y": (0, 60),
    "prior_icu_any": (0, 6), "prior_cci": (0, 8)}


def mimic(cohort):
    """Intensive care data from MIMIC-IV: stress-ulcer drugs (ppi) or albumin in sepsis. Status after 90 days:
    at home, discharged to a care facility, or dead (within 90 days or in hospital). All outcomes are known at
    day 90, and only people who are alive then can request erasure."""
    d = pd.read_parquet(DATA+f"{cohort}_v5.parquet")
    drop = {"t", "death_hosp", "dead", "facility", "readmission"}
    cov = [c for c in d.columns if c not in drop]
    D = d[cov].astype(float)
    D = D.fillna(D.median())
    D = D.assign(t=d.t.astype(float).values, status=np.where(d.dead == 1, 2, d.facility).astype(float),
        hospital_death=d.death_hosp.astype(float).values, readmission=d.readmission.astype(float).values)
    X = Design(D, cov)
    at = X.at

    def build(D):
        old = (D.age.values >= 70)*1.
        y = (D.status.values == 2)*1.
        f = (D.status.values == 1)*1.
        C = scale(D, ICU)
        b = (3*D.t+D.status).values.astype(int)
        R = dict(t=D.t.values*1., y=y, facility=f, X=X(D), hospital_death=D.hospital_death.values*1.,
            readmission=D.readmission.values*1., old=old, male=(D.male.values == 1)*1.,
            cancer=(D.prior_cancer.values == 1)*1., alive=1-y, o=f, u=(D.male.values == 1)*1.)
        return dict(R=R, cell=(2*b+old).astype(int), block=b, C=C, Gx=unit(np.c_[C, old]), table_cell=b,
            Gp=np.c_[C, old])

    M, one = X(D), np.ones(len(D))
    e0 = an.logistic(M, D.t.values*1., one)[0]
    r0 = an.logistic(M, (D.status.values == 2)*1., one)[0]
    lg = lambda A, y, w: an.logistic(A, y, w, start=r0)
    P = {"difference in mortality": ("planned", effect("y")),
        "difference in mortality, age 70 and over": ("planned", part("old", effect("y"))),
        "mortality": ("planned", mean("y")), "discharge to a care facility": ("planned", mean("facility")),
        "adjusted effect": ("unplanned", adjusted("y", e0)),
        "adjusted effect, men": ("unplanned", part("male", adjusted("y", e0))),
        "adjusted effect on death in hospital": ("unplanned", adjusted("hospital_death", e0)),
        "adjusted effect on readmission": ("unplanned", adjusted("readmission", e0)),
        "mortality, prior cancer": ("unplanned", part("cancer", mean("y"))),
        "log odds ratio, haemoglobin": ("unplanned", coefficient(at["hemoglobin_min"], lg)),
        "log odds ratio, prior cancer": ("unplanned", coefficient(at["prior_cancer"], lg)),
        "log odds ratio, male": ("unplanned", coefficient(at["male"], lg))}
    K = dict(t=YES, status=range(3), hospital_death=YES, readmission=YES)
    K.update({c: grid(*RANGES[c]) if c in RANGES else YES for c in cov})
    s = Study("ICU "+dict(ppi="drug", albumin="albumin")[cohort], D, build, (12, 6, 6), P, "male sex",
        ("adjusted effect, men", "log odds ratio, male"), K, ("t", "status"), D.sofa, (2.5, 4.5, 7.5))
    s.death = ("hospital_death",)
    return s


# limits of the predicted risk in the cells and in the finer cells
RISK = (.05, .1, .25)
FINE = [np.log(p/(1-p)) for p in (.01, .025, .05, .075, .1, .16, .25, .35, .5, .65, .8)]


def eicu():
    """One intensive care stay of each of 116,326 patients in 190 hospitals of the eICU database (the earliest
    one with an APACHE IVa prediction by year and unit visit; the order of hospital stays within a year is not
    recorded): observed deaths against the predicted risk. Groups: teaching and other hospitals. Status:
    discharged home, discharged elsewhere, or dead. The subgroups of the cells are four classes of the
    predicted risk; covariates are stored per cell, the first one is the position of the risk within its
    class."""
    d = pd.read_parquet(DATA+"eicu_v4.parquet")
    age = pd.to_numeric(d.age.astype(str).str.replace("> 89", "90"), errors="coerce").fillna(65.)
    p = d.pred.clip(1e-3, .999)
    D = pd.DataFrame(dict(t=d.teach.astype(float), status=np.where(d.y == 1, 2., d.facility), icu=d.icu*1.,
        long=(d.los > 3)*1., risk=np.log(p/(1-p)), age=age, female=(d.gender == "Female")*1.,
        black=(d.ethnicity == "African American")*1., micu=(d.unittype == "MICU")*1.,
        cardiac=d.unittype.isin(["CCU-CTICU", "Cardiac ICU", "CTICU", "CSICU"])*1.,
        emergency=(d.src == "Emergency Department")*1.,
        surgery=d.src.isin(["Operating Room", "Recovery Room", "PACU"])*1., west=(d.region == "West")*1.,
        vent=(d.vent == 1)*1., cancer=(d.met == 1)*1., diabetes=(d.dm == 1)*1.))
    X = Design(D, ["risk", "age", "female", "black", "micu", "cardiac", "emergency", "surgery", "west",
        "vent", "cancer", "diabetes"])
    X1 = Design(D, ["risk"])
    at = X.at
    r = np.array(RISK)
    q = len(RISK)+1
    lim = np.log(r/(1-r))
    lo, hi = np.r_[0, r], np.r_[r, 1.]

    def build(D):
        p = 1/(1+np.exp(-D.risk.values))
        k = np.digitize(D.risk.values, lim)
        pos = np.clip((p-((lo+hi)/2)[k])/((hi-lo)/2)[k], -1, 1)
        y = (D.status.values == 2)*1.
        f = (D.status.values == 1)*1.
        C = np.c_[pos, scale(D, {"age": (60, 30), "vent": (0, 1), "surgery": (0, 1), "emergency": (0, 1)})]
        c = (D.t.values*3*q+D.status.values*q+k).astype(int)
        R = dict(t=D.t.values*1., y=y, facility=f, p=p, X=X(D), X1=X1(D), icu=D.icu.values*1.,
            long=D.long.values*1., teach=D.t.values*1., other=1.-D.t.values, female=D.female.values*1.,
            micu=D.micu.values*1., black=D.black.values*1., diabetes=D.diabetes.values*1., alive=1-y, o=f,
            u=D.female.values*1.)
        return dict(R=R, cell=c, block=c, C=C, Gx=unit(
            np.c_[C[:, 1:], np.clip(p/.25-1, -1, 1), np.clip(D.risk.values/5, -1, 1)]),
            table_cell=(3*D.t+D.status).values.astype(int), Gp=np.c_[p, C[:, 1:]])

    smr = ratio("y", "p")
    slope = lambda R, w: (lambda b: (b[0][1]/X1.s[0], b[1][:, 1]/X1.s[0]))(an.logistic(R["X1"], R["y"], w))
    lg = an.logistic
    P = {"SMR": ("planned", smr), "SMR, teaching hospitals": ("planned", part("teach", smr)),
        "SMR, other hospitals": ("planned", part("other", smr)), "mortality": ("planned", mean("y")),
        "SMR, women": ("unplanned", part("female", smr)),
        "SMR, medical units": ("unplanned", part("micu", smr)),
        "SMR, Black patients": ("unplanned", part("black", smr)),
        "SMR, diabetes": ("unplanned", part("diabetes", smr)), "unit mortality": ("unplanned", mean("icu")),
        "stay over three days": ("unplanned", mean("long")),
        "slope of the predicted risk": ("unplanned", slope),
        "log odds ratio, female": ("unplanned", coefficient(at["female"], lg))}
    K = {c: YES for c in D.columns}
    K.update(status=range(3), risk=np.sort(np.r_[-6, -5.2, -4.5, -3.9, -3.4, lim-.12, lim+.12, -2.57, -1.65,
        -.5, .2, 1., 2.]), age=grid(18, 90, 9))
    s = Study("ICU benchmark", D, build, (6*q, 6*q, 6), P, "female sex",
        ("SMR, women", "log odds ratio, female"), K, ("t", "status"), D.risk, FINE,
        group=np.unique(d.hospital.values, return_inverse=True)[1])
    s.death = ("icu",)
    return s


LOAD = {"survey": survey, "rand": rand, "ppi": lambda: mimic("ppi"), "albumin": lambda: mimic("albumin"),
    "eicu": eicu}
