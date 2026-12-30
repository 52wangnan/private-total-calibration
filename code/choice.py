"""Step 1 of PTC: which totals should be stored?

The results that matter are described by their influence values. influence() computes them for every record
with the estimates of a pilot sample, that is, of people who are not protected by the stored totals because
they do not belong to the data (or agreed to this use). optimal() returns the features whose totals keep the
sum of the squared deviations of all results as small as possible: projections of the influence values onto
the best ellipsoid (Theorem 2). forward() and single() are two simpler rules for comparison: covariates chosen
one after the other, and one total for every result."""
import numpy as np
from scipy.optimize import minimize
import analyses
from methods import Storage, storage
from ptc import sums, centre


def influence(s, S, F=None, penalty=0.):
    """Influence values of the results F (default: all analyses of the study s) for all records of the data
    set, with the estimates of the pilot sample S. penalty: additional ridge penalty of the regressions,
    because a pilot sample is small."""
    w = np.bincount(S, minlength=s.n).astype(float)
    analyses.PENALTY = penalty
    try:
        return np.column_stack([f(s.R, w)[1] for f in (s.F if F is None else F)])
    finally:
        analyses.PENALTY = 0.


def by_block(X, block, nblock):
    """The columns of X separately for every block; zero for people without a block."""
    return np.concatenate([np.where((block == b)[:, None], X, 0.) for b in range(nblock)], 1)


def centred(Y, S, cell, ncell):
    """Y minus its mean in the cell (of the pilot sample S; one person with the overall mean is added to every
    cell). Zero for people without a cell. Y is overwritten."""
    k = S[cell[S] >= 0]
    c = cell[k]
    size = np.bincount(c, minlength=ncell)+1.
    Yk = Y[k]
    m = (sums(c, np.ones(len(k)), Yk, ncell)+Yk.mean(0))/size[:, None]
    out = cell < 0
    centre(Y, m, cell)
    Y[out] = 0.
    return Y


def budget(n, sigma, share, L):
    """kappa^2: weight of the unexplained part of a result; and lambda = sigma^2/(n kappa)^2: noise in
    relation to it."""
    k2 = share**2*(L-1/L)**2/4+share/((1-share)*n)
    return k2, sigma**2/(n*n*k2)


def filling(l, t, lam):
    """Variances s_j of the components with the eigenvalues l (decreasing) that maximise sum(l s/(s+lam)) if
    the variances sum to t (Proposition S1)."""
    r = np.sqrt(np.maximum(l, 0.))
    a = (t+np.arange(1, len(l)+1)*lam)/np.cumsum(r)
    K = np.flatnonzero(a*r > lam).max()+1
    s = np.zeros(len(l))
    s[:K] = a[K-1]*r[:K]-lam
    return s


def cut(g):
    """Vectors that are longer than one are shortened to length one."""
    return g/np.maximum(np.linalg.norm(g, axis=1), 1.)[:, None]


def criterion(part, a, b, k2, lam, n, number):
    """Mean over the results of the bound for the squared deviation, in squared standard errors of the
    original results: n kappa^2 (unexplained part + noise). part: contributions of the pilot sample, used one
    by one; a: scale of the features; b: coefficients of the features."""
    left = part.copy()
    left[:, :len(a)] -= cut(part[:, :len(a)]*a)*b
    return n*k2*((left**2).sum()/len(part)+lam*(b@b))/number


def project(Z, l):
    """Projection of the rows of Z onto the ellipsoid with the squared half axes l > 0 (in the direction of
    the columns), and the multipliers nu: projection = l Z/(l+nu)."""
    X = Z.copy()
    nu = np.zeros(len(Z))
    k = np.flatnonzero((Z*Z)@(1/l) > 1)
    if len(k) == 0:
        return X, nu
    y2 = Z[k]**2*l
    v = np.zeros(len(k))
    # Newton steps for sum(l z^2/(l+nu)^2) = 1, which approach nu from below
    for _ in range(100):
        d = 1/(l+v[:, None])
        e = y2*d*d
        q = e.sum(1)
        step = q*(np.sqrt(q)-1)/(e*d).sum(1)
        v += np.maximum(step, 0.)
        if (step <= 1e-9*v).all():
            break
    nu[k] = v
    X[k] = Z[k]*(l/(l+v[:, None]))
    return X, nu


def ellipsoid(y, cell, ncell, lam, extra=3., steps=300, accuracy=1e-6):
    """The convex problem of Theorem 2: the matrix M = B B' and one shift per cell that minimise
    E|r-projection of r|^2+lam trace(M) for r = y-shift. Values: minimum, B, shifts.

    y: contributions in the directions of their principal components (rows: people), cell: numbers 0 to
    ncell-1. extra: one more person is added whose contributions are extra times those of a randomly drawn
    person of the sample, because large data contain people with larger contributions than any in a small
    sample (0: nobody is added). The start is the closed solution of the theorem for a mean squared length of
    1/4."""
    m, q = y.shape
    u = np.ones(m)/(m+(extra > 0))
    if extra:
        y, cell, u = np.r_[y, extra*y], np.r_[cell, cell], np.r_[u, u/m]
    l = u@(y*y)
    size = l.sum()

    def value(x):
        B = x[:q*q].reshape(q, q)
        a = x[q*q:].reshape(ncell, q)
        l, V = np.linalg.eigh(B@B.T)
        l = np.maximum(l, l[-1]*1e-14+1e-300)
        Z = (y-a[cell])@V
        X, nu = project(Z, l)
        r = Z-X
        H = X/l
        S = lam*np.eye(q)-V@((H*(nu*u)[:, None]).T@H)@V.T
        return ((u@(r*r)).sum()+lam*(B*B).sum())/size, np.concatenate(
            [(2*S@B).ravel(), (-2*sums(cell, u, r@V.T, ncell)).ravel()])/size

    s = np.zeros(q)
    o = np.argsort(-l)
    s[o] = np.maximum(filling(l[o], .25, lam), 1e-6)
    start = np.diag(np.sqrt(l*s)/(s+lam))
    r = minimize(value, np.concatenate([start.ravel(), np.zeros(ncell*q)]), jac=True, method="L-BFGS-B",
        options=dict(maxiter=steps, maxfun=2*steps, maxcor=20, ftol=accuracy, gtol=1e-9))
    return r.fun*size, r.x[:q*q].reshape(q, q), r.x[q*q:].reshape(ncell, q)


def optimal(Y, S, cell, ncell, n, sigma, share=.1, L=2., weight=None):
    """The best features (Theorem 2) for all records, their number, the root mean square of their length in
    the pilot sample, and the criterion.

    Y: influence values of the results (one column per result) for all records; S: pilot sample; n: number of
    people in the data; sigma: noise of the totals; share, L: assumed share of the erased records and strength
    of unstored reasons; weight: importance of the results. Directions that even the closed solution for a
    mean squared length of one would not store are left out at once. Y is overwritten."""
    d = np.maximum(np.sqrt((Y[S]**2).mean(0)), 1e-12)
    Y /= d if weight is None else d/np.sqrt(weight)
    Y = centred(Y, S, cell, ncell)
    k2, lam = budget(n, sigma, share, L)
    y = Y[S]
    l, U = np.linalg.eigh(y.T@y/len(S))
    l, U = l[::-1], U[:, ::-1]
    k = l > l[0]*1e-9
    l, U = l[k], U[:, k]
    q = int((filling(l, 1., lam) > 0).sum())
    home = np.where(cell >= 0, cell, ncell)
    v, B, a = ellipsoid(y@U[:, :q], home[S], ncell+1, lam)
    e, V = np.linalg.eigh(B@B.T)
    keep = e > e[-1]*1e-7
    e = np.maximum(e, e[-1]*1e-14)
    K = int(keep.sum())
    A, shift = U[:, :q]@V, a@V
    # in the memory of Y; cut() only guards against rounding
    for i in range(0, len(Y), 8192):
        Y[i:i+8192, :K] = cut((project(Y[i:i+8192]@A-shift[home[i:i+8192]], e)[0]/np.sqrt(e))[:, keep])
    Y[cell < 0] = 0.
    g = Y[:, :K]
    return g, K, float(np.sqrt((g[S]**2).sum(1).mean())), n*k2*(v+l[q:].sum())/(Y.shape[1] if weight is None
        else weight.sum())


LENGTHS = (1.5, 2., 2.5, 3., 4., 5., 7., 10., 14., 20.)


def single(Y, S, cell, ncell, n, sigma, share=.1, L=2., weight=None, lengths=LENGTHS):
    """One total for every result, all with the same relative precision: the contributions divided by c times
    their root mean square length, vectors longer than one are cut, and the ratio c gives the smallest
    criterion in the pilot sample. Values: features, their number, c and the criterion; Y is overwritten."""
    d = np.maximum(np.sqrt((Y[S]**2).mean(0)), 1e-12)
    Y /= d if weight is None else d/np.sqrt(weight)
    Y = centred(Y, S, cell, ncell)
    k2, lam = budget(n, sigma, share, L)
    v = (Y[S]**2).mean(0)
    k = v > 1e-9
    part = Y[S][:, k]
    v = v[k]
    best = None
    for c in lengths:
        s = np.full(len(v), 1/c**2/len(v))
        a = np.sqrt(s/v)
        x = criterion(part, a, np.sqrt(v*s)/(s+lam), k2, lam, n,
            Y.shape[1] if weight is None else weight.sum())
        if best is None or x < best[0]:
            best = (x, c, len(v), a)
    x, c, K, a = best
    return cut(Y[:, k]*a), K, c, x


def forward(X, Y, S, cell, ncell, block, nblock, highest=8, gain=.02):
    """Covariates X (scaled to [-1, 1]) that are chosen one after the other so that their totals by block
    explain as much as possible of the results in the pilot sample, up to the number highest or until the
    explained share rises by less than gain. The noise plays no role in this choice."""
    Y = Y/np.maximum(np.sqrt((Y[S]**2).mean(0)), 1e-12)
    k = S[cell[S] >= 0]
    m = len(k)
    C = (cell[k][:, None] == np.arange(ncell))*1.
    F = np.c_[C[:, C.sum(0) > 0], by_block(X[k], block[k], nblock)]
    C = (C.sum(0) > 0).sum()
    d = X.shape[1]
    y = Y[k]
    M, h, v = F.T@F/m, F.T@y/m, (y*y).mean()*y.shape[1]
    at = lambda sel: np.r_[np.arange(C), np.concatenate([C+np.arange(nblock)*d+j for j in sel]) if len(sel)
        else []].astype(int)

    def left(sel):
        i = at(sel)
        x = np.linalg.solve(M[np.ix_(i, i)]+1e-7*np.eye(len(i)), h[i])
        return (v-(h[i]*x).sum())/v*m/max(m-len(i), 1)

    sel, now = [], left([])
    while len(sel) < min(highest, d) and C+(len(sel)+1)*nblock < m/3:
        x, j = min((left(sel+[j]), j) for j in range(d) if j not in sel)
        if now-x < gain:
            break
        sel.append(j)
        now = x
    return sel, now


def bounds(a, F0, n, sigma, share=.1, L=2.):
    """Theorems 1 and 2 for the totals a of a population with the influence values F0 (one column per result,
    all records): for every result the bound of its deviation in standard errors of the original result (with
    free constants in the cells), the unexplained share of the variance of its influence values, and the
    squared length of its coefficients (in the same units)."""
    k = a.cell >= 0
    N = len(k)
    Y = F0[k]/np.sqrt((F0**2).mean(0))
    X = a.G[k] if a.nblock == 1 else by_block(a.G[k], a.block[k], a.nblock)
    c = a.cell[k]
    size = np.maximum(np.bincount(c, minlength=a.ncell), 1.)
    mean = lambda M: sums(c, np.ones(len(c)), M, a.ncell)/size[:, None]
    m = mean(X)
    Y = centre(Y, mean(Y), c)
    X = centre(X, m, c)
    k2, lam = budget(n, sigma, share, L)
    H = X.T@X/N
    b = np.linalg.solve(H+(lam+1e-12)*np.eye(len(H)), X.T@Y/N) if len(H) else np.zeros((0, Y.shape[1]))
    left = ((Y-X@b)**2).sum(0)/N if len(H) else (Y**2).sum(0)/N
    long = (b**2).sum(0)
    return np.sqrt(n*k2*(left+lam*long)), left, long


def smallest(F0, cell, ncell, n, sigma, share=.1, L=2.):
    """Lower bound of the root mean square of bounds() over the results for every choice of totals with a
    sensitivity of one, and the same for the best totals with a root mean square length of 1/c (c=2, 3)."""
    Y = centred(F0/np.sqrt((F0**2).mean(0)), np.arange(len(F0)), cell, ncell)
    k2, lam = budget(n, sigma, share, L)
    l = np.linalg.eigvalsh(Y.T@Y/len(Y))[::-1]
    l = l[l > l[0]*1e-9]
    out = []
    for t in (1., 1/4, 1/9):
        s = filling(l, t, lam)
        K = (s > 0).sum()
        out.append(np.sqrt(n*k2*(l[K:].sum()+lam*np.sqrt(l[:K]).sum()**2/(t+K*lam))/Y.shape[1]))
    return out


# size of the pilot sample, its ridge penalty, weight of the recorded variables
PILOT, PENALTY, GENERAL = 1000, .01, .25


class Choice:
    """The features that are chosen in one replicate with a pilot sample of the study s.   n: number of people
    in the original data, z: noise for a sensitivity of one

    PTC chooses them for the planned results (all twelve unless planned names some of them) and for the totals
    of all recorded variables by block. The latter together have the weight general relative to the planned
    results. shift: the pilot sample comes from another population, in which the severity is higher by about
    shift standard deviations."""

    def __init__(self, s, seed, n, z, pilot=PILOT, share=.1, L=2., shift=0., everyone=False):
        rng = np.random.default_rng(seed)
        p = np.exp(shift*np.clip((s.severity-s.severity.mean())/s.severity.std(), -2, 2)) if shift else None
        self.S = rng.integers(0, s.n, pilot) if p is None else rng.choice(s.n, pilot, p=p/p.sum())
        self.s, self.n, self.sigma, self.share, self.L = s, n, z*2**.5, share, L
        self.base, two = storage("counts only", s, everyone), storage("expected covariates", s, everyone)
        self.block, self.nblock, self.two = two.block, two.nblock, two.G
        self.Y = influence(s, self.S, penalty=PENALTY)
        self.info = {}
        # recorded variables that the cells do not contain
        V = np.column_stack([s.table[c].values.astype(float) for c in s.columns if c not in s.in_cells])
        self.recorded = [c for c in s.columns if c not in s.in_cells]
        m, d = V[self.S].mean(0), V[self.S].std(0)
        self.V = np.clip((V-m)/np.where(d > 0, d, 1.), -4, 4)*(d > 0)

    def store(self, g):
        return Storage(self.base.cell, self.base.ncell, np.where(self.base.cell >= 0, 0, -1), 1, g, 2**.5,
            True)

    def best(self, planned=None, general=GENERAL, rule=None, name="PTC", expected=False, without=()):
        """planned: numbers of the planned results; general: weight of the recorded variables; rule: another
        rule for the features; expected: add the expected covariates to the list; without: names of recorded
        variables that are left out"""
        q = np.arange(self.Y.shape[1]) if planned is None else np.asarray(planned)
        w = [np.ones(len(q))]
        more = []
        if expected:
            more.append(self.two)
            w.append(np.full(self.two.shape[1]*self.nblock, 1/self.nblock))
        if general:
            more.append(self.V[:, [c not in without for c in self.recorded]])
            d = more[-1].shape[1]*self.nblock
            w.append(np.full(d, general*len(q)/d))
        w = np.concatenate(w)
        P = np.zeros((len(self.Y), len(w)))
        P[:, :len(q)] = self.Y[:, q]
        at = len(q)
        # the columns of X separately for every block
        for X in more:
            for b in range(self.nblock):
                k = np.flatnonzero(self.block == b)
                P[k, at:at+X.shape[1]] = X[k]
                at += X.shape[1]
        g, K, c, v = (rule or optimal)(P, self.S, self.base.cell, self.base.ncell, self.n, self.sigma,
            self.share, self.L, w)
        self.info[name] = (K, c, v)
        return self.store(g)

    def covariates(self, name="selected covariates"):
        """Covariate totals by block, chosen one after the other for the planned results."""
        V = self.V
        lo, hi = np.quantile(V[self.S], (.01, .99), axis=0)
        X = np.c_[self.two*self.two.shape[1]**.5, np.clip(2*(V-lo)/np.where(hi > lo, hi-lo, 1.)-1, -1, 1)]
        sel, left = forward(X, self.Y, self.S, self.base.cell, self.base.ncell, self.block, self.nblock)
        self.info[name] = (len(sel), 0, left)
        return Storage(self.base.cell, self.base.ncell, self.block, self.nblock,
            X[:, sel]/max(len(sel), 1)**.5, 2**.5)
