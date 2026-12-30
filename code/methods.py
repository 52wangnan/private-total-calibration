"""The weighting methods that are compared. Each one is defined by the totals that it stores and by the noise
of these totals.

storage(method, study) returns the cell of every record (counts are stored per cell), the number of cells, the
block of every record (covariate totals are stored per block), the number of blocks, the covariates, and the
sensitivity of the stored vector (0: exact totals). Nothing is stored about people who cannot request erasure,
because all of their records remain. In the ICU data sets these are the patients who have died. Their records
belong to no cell (-1) and keep the weight one, with every method."""
import zlib, numpy as np
from collections import namedtuple
from ptc import private_totals, calibrate, erasure_test

# centred: the features have a mean of about zero in every cell
Storage = namedtuple("Storage", "cell ncell block nblock G sensitivity centred", defaults=(False,))
# records, weights, calibration, noise, is the correction term added?, groups that request erasure together
Weighted = namedtuple("Weighted", "R w fit sigma misfit group", defaults=(None, 0., True, None))
WEIGHTS = ("covariate weights", "exact counts", "counts only", "counts with severity classes",
    "published tables", "single totals", "expected covariates", "expected covariates without noise")


def stream(method, *seed):
    """Random numbers of one method in one replicate. They do not depend on the other methods in the
    comparison."""
    return np.random.default_rng([*seed, zlib.crc32(method.encode())])


def storage(m, s, everyone=False):
    """everyone=True: totals of all people of the data set, whether they can request erasure or not (needed
    for artificial records)."""
    t = s.R["t"].astype(int)
    none = np.zeros((s.n, 0))
    d = s.G.shape[1]
    k = s.fine.max()+1
    # baseline covariates by treatment, without the outcome
    if m == "covariate weights":
        a = Storage(t, 2, t, 2, s.Gx, 2**.5)
    elif m == "exact counts":
        a = Storage(s.cell, s.ncell, s.block, s.nblock, none, 0.)
    elif m == "counts only":
        a = Storage(s.cell, s.ncell, s.block, s.nblock, none, 1.)
    # the cells also carry classes of the severity
    elif m == "counts with severity classes":
        a = Storage(s.fine, k, s.fine, k, none, 1.)
    # as printed in an article: numbers by treatment and outcome, means by treatment
    elif m == "published tables":
        a = Storage(s.table_cell, s.ntable, t, 2, s.Gp, 0.)
    elif m == "single totals":
        a = Storage(s.cell, s.ncell, np.zeros(s.n, int), 1, single_features(s), 2**.5)
    # the covariates that are expected to influence erasure
    elif m == "expected covariates":
        a = Storage(s.cell, s.ncell, s.block, s.nblock, s.G, 2**.5 if d else 1.)
    elif m == "expected covariates without noise":
        a = Storage(s.cell, s.ncell, s.block, s.nblock, s.G, 0.)
    else:
        raise KeyError(m)
    can = s.R["alive"] > .5
    if everyone or can.all():
        return a
    C, B = np.unique(a.cell[can]), np.unique(a.block[can])
    number = lambda x, X: np.where(can, np.searchsorted(X, x), -1)
    return a._replace(cell=number(a.cell, C), ncell=len(C), block=number(a.block, B), nblock=len(B))


def deviation(a, z):
    """Standard deviation of the noise.   z: noise multiplier of the Gaussian mechanism for sensitivity 1."""
    return a.sensitivity*z


def home(a):
    """The block of every cell."""
    k = a.cell >= 0
    h = np.zeros(a.ncell, int)
    h[a.cell[k]] = a.block[k]
    return h


def single_features(s):
    """Indicators of the classes of every variable that is not part of the cells (without the first class),
    scaled so that every row has a length of at most one."""
    F = []
    k = 0
    for j, c in enumerate(s.columns):
        if c in s.in_cells:
            continue
        F += [(s.Z[:, j] == a)*1. for a in range(1, s.sizes[j])]
        k += 1
    return np.column_stack(F)/k**.5


def store(a, I, sigma, rng):
    """Noisy totals of the original data I (indices into the data set)."""
    k = a.cell >= 0
    return private_totals(np.where(k, a.cell, 0), a.ncell, a.block, a.nblock, a.G, sigma, rng,
        np.bincount(I, minlength=len(k))*k)


OWN = 1.  # 0: weights exp(a_c+l_b'g) instead of 1+exp(a_c+l_b'g), for a comparison
PENALTY = 1.  # multiple of the variance of the noise that is used as penalty of the weights


def adjust(a, M, J, penalty):
    """Weights of the remaining records J (indices into the data set) and the calibration."""
    here = np.flatnonzero(a.cell[J] >= 0)
    K = J[here]
    w = np.ones(len(J))
    w[here], fit = calibrate(a.cell[K], a.block[K], a.G[K], M, penalty, home(a), a.centred, OWN, True,
        PENALTY)
    # positions among all remaining records
    for f in fit:
        f.k = here[f.k]
    return w, fit


def weigh(m, a, I, stay, sigma, seed, left, group=None):
    """Stores the totals of the original data I and weights the remaining records (left)."""
    M = store(a, I, sigma, stream(m, *seed))
    w, fit = adjust(a, M, I[stay], sigma)
    return Weighted(left, w, fit, sigma, True, group), M


def test_leaving(a, J, M, sigma):
    """Did erasure depend on the stored features?   J: remaining records, M: stored totals."""
    K = J[a.cell[J] >= 0]
    return erasure_test(a.cell[K], a.block[K], a.G[K], M, sigma)
