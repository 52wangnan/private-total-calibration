"""Private-total calibration (PTC): valid analyses after selective erasure.

Step 1, before any erasure: private_totals() stores counts and covariate totals of the original data with
Gaussian noise. Step 2, after every round of erasures: calibrate() weights the remaining records so that they
reproduce the stored totals. Step 3, for every analysis: complete() corrects for the difference that remains
between stored and weighted totals and returns the standard errors of the result with respect to the
population and to the original data. Two tests show whether erasure depended on the stored features and
whether the weights reproduce further stored totals.

Every record belongs to one cell, whose people are counted, and to one block, in which covariate totals are
stored. A block is a union of cells. The covariate vector g of a record has a length of at most 1, so that one
record changes the stored vector by at most sqrt(2)."""
import numpy as np
from collections import namedtuple
from scipy.stats import norm, chi2

Totals = namedtuple("Totals", "count total")  # count: one number per cell; total: one row per block


def noise_multiplier(eps, delta):
    """Smallest standard deviation of Gaussian noise for sensitivity 1 (analytic Gaussian mechanism, Balle and
    Wang 2018)."""

    def excess(s):
        return norm.cdf(1/(2*s)-eps*s)-np.exp(eps)*norm.cdf(-1/(2*s)-eps*s)-delta

    lo, hi = 1e-4, 1e5
    for _ in range(200):
        mid = np.sqrt(lo*hi)
        lo, hi = (mid, hi) if excess(mid) > 0 else (lo, mid)
    return hi


def private_totals(cell, ncell, block, nblock, G, sigma, rng, noise="normal"):
    """Numbers of people per cell and covariate totals per block, plus normal or Laplace noise with standard
    deviation sigma."""
    N = np.bincount(cell, minlength=ncell).astype(float)
    T = np.zeros((nblock, G.shape[1]))
    for j in range(G.shape[1]):
        T[:, j] = np.bincount(block, weights=G[:, j], minlength=nblock)
    draw = rng.normal if noise == "normal" else lambda size: rng.laplace(size=size)/2**.5
    return Totals(N+draw(size=N.shape)*sigma, T+draw(size=T.shape)*sigma)


def newton(A, b, pen, l, s=1.):
    """min over l of sum(s exp(A l)) - l'b + l'diag(pen)l/2, a convex problem."""

    def value(m):
        return (s*np.exp(np.minimum(A@m, 30))).sum()-m@b+.5*(pen*m*m).sum()

    f = value(l)
    for _ in range(100):
        w = s*np.exp(np.minimum(A@l, 30))
        g = A.T@w-b+pen*l
        H = (A*w[:, None]).T@A
        H.flat[::len(l)+1] += pen+1e-9
        p = np.linalg.solve(H, g)
        dec = g@p
        if dec < 1e-10*max(1., abs(f)):
            break
        a = 1.
        while a > 1e-8:
            v = value(l-a*p)
            if v <= f-1e-4*a*dec:
                break
            a /= 2
        l, f = l-a*p, v
    return l


class Block:
    """One block of the calibration: its records k with their weights W, the cell c and the weighted size of
    every cell, the covariates g, centred within the cells, with their weighted means and second moments, the
    remaining difference of the covariate totals, and the ridge penalty of the weights. calibrate() adds the
    number b of the block and lost: did one of its cells lose all records?"""

    def __init__(self, k, c, G, W, miss, penalty):
        self.k, self.c, self.W, self.miss, self.penalty = k, c, W, miss, penalty
        self.size = np.bincount(c, weights=W)
        self.mean = self.means(G)
        self.g = G-self.mean[c]
        ev, self.U = np.linalg.eigh((self.g*W[:, None]).T@self.g)
        self.ev = ev
        self.keep = ev > max(ev.max(initial=0.), 1e-12)*1e-9

    # weighted means per cell
    def means(self, Y):
        return (np.stack([np.bincount(self.c, weights=self.W*y)/self.size for y in Y.T], 1) if Y.shape[1]
            else np.zeros((len(self.size), 0)))

    # coefficients of the covariates; h: weighted products with the covariates
    def slopes(self, h, penalty):
        return self.U@(np.where(self.keep, 1/np.where(self.keep, self.ev+penalty, 1.), 0.)*(self.U.T@h).T).T

    def regress(self, Y):
        """Weighted least squares of the columns of Y on the features: coefficients of the covariates and of
        the cells, and residuals."""
        m = self.means(Y)
        s = self.slopes(self.g.T@(Y*self.W[:, None]), 0.)
        return s, m-self.mean@s, Y-m[self.c]-self.g@s


def calibrate(cell, block, G, M, sigma, home=None):
    """Weights of the remaining records that are as even as possible and close to the stored totals.

    In every block the weights minimise  sum(w log w - w + 1) + |remaining difference of the covariate
    totals|^2/(2 sigma^2)  with matched counts. The solution is w = exp(a_c + l_b'g); its dual problem carries
    the ridge penalty sigma^2/2 |l_b|^2. sigma=0 asks for an exact match. A stored count below one is set to
    one; a cell without remaining records gets no weights. home gives the block of every cell. If a cell with
    a stored count above 2 sigma has lost all its records, the covariate totals of its block contain people
    whom no record represents, and the block is weighted by its counts alone."""
    w = np.zeros(len(cell))
    fit = []
    tau = max(sigma**2, 1e-6)
    for b in range(len(M.total)):
        k = np.flatnonzero(block == b)
        if len(k) == 0:
            continue
        c = np.unique(cell[k])
        X, t = G[k], M.total[b]
        lost = home is not None and (M.count[np.setdiff1d(np.flatnonzero(home == b), c)] > 2*sigma).any()
        if lost:
            X, t = X[:, :0], t[:0]
        A = np.concatenate([(cell[k][:, None] == c[None, :])*1., X], 1)
        goal = np.r_[np.maximum(M.count[c], 1.), t]
        pen = np.r_[np.zeros(len(c)), np.full(len(t), tau)]
        l = np.r_[np.log(goal[:len(c)]/A[:, :len(c)].sum(0)), np.zeros(len(t))]
        l = newton(A, goal, pen, l)
        w[k] = np.exp(np.minimum(A@l, 30))
        fit.append(Block(k, np.searchsorted(c, cell[k]), X, w[k], t-X.T@w[k], sigma**2))
        fit[-1].b, fit[-1].lost = b, lost
    return w, fit


def complete(e, psi, w, fit, sigma, group=None, misfit=True):
    """Result of a weighted analysis with its standard errors.   e: weighted estimate, psi: influence values,
    scaled so that the error is about sum(w*psi)/sum(w).

    Returns the estimate with the correction term b'm/N, its standard error, and the standard error of its
    deviation from the original result. m is the difference between the stored and the weighted totals. b
    holds the coefficients of the weighted regression of psi on the features; in every block its covariates
    have the ridge penalty sigma^2 (1-R^2), where R^2 is the share of the variance of psi that the features
    explain, corrected for the number of features; R^2 is set to zero if the block has no more records than
    features. The penalty is zero for analyses of the stored totals and unimportant in large blocks; in small
    blocks it keeps the error of the coefficients from multiplying the noise. a holds the coefficients with
    which the estimate depends on the stored totals (a = b without penalty). The standard errors use a. If
    whole groups request erasure together, group holds the group of every record, and the error that comes
    from erasure is summed within the groups; members who cannot request erasure need a group of their own.
    misfit=False leaves the correction term out."""
    N = w.sum()
    r = psi-(w@psi)/N
    fitted = np.zeros(len(w))
    a2 = shift = 0.
    for f in fit:
        y = r[f.k]
        v = f.W*y
        m = np.bincount(f.c, weights=v)/f.size
        h = f.g.T@v
        total = v@y-v.sum()**2/f.W.sum()
        left = f.W@(y-m[f.c])**2-h@f.slopes(h, 0.)
        free = len(y)-len(m)-f.keep.sum()
        share = 0. if total <= 0 else 1. if free <= 0 else min(max(left/free/(total/(len(y)-1)), 0.), 1.)
        b = f.slopes(h, sigma**2*share) if misfit else 0*h
        a = f.slopes(h+f.penalty*b, f.penalty)
        c = m-f.mean@a
        shift += b@f.miss
        a2 += a@a+c@c
        fitted[f.k] = c[f.c]+(f.g+f.mean[f.c])@a
    r = r-fitted
    noise = sigma**2*a2
    u = w*r*r
    if group is None:
        return e+shift/N, np.sqrt(w@u+w@(fitted*fitted)+noise)/N, np.sqrt(max((w-1)@u, 0.)+noise)/N
    total = lambda x: np.bincount(group, weights=x)
    d, v, mean = total((w-1)*r), total(r), total(w)/np.maximum(np.bincount(group), 1)
    left = max(d@d+(mean-1)@(v*v), 0.)
    return e+shift/N, np.sqrt(u.sum()+left+w@(fitted*fitted)+noise)/N, np.sqrt(left+noise)/N


def simple_error(psi, w, group=None, n=0):
    """Standard error of an analysis with fixed weights (all equal to one for the remaining records). If whole
    groups have been erased from data of n people, group holds the group of every remaining record, and the
    formula is that of complete() for equal weights."""
    N = w.sum()
    r = psi-(w@psi)/N
    if group is None:
        return np.sqrt((w*w*r*r).sum())/N
    q = len(psi)/n
    v = np.bincount(group, weights=r)
    return np.sqrt(q*(r@r)+(1-q)*(v@v))/len(psi)


def erasure_test(cell, block, G, M, sigma):
    """Chi-square test of the hypothesis that erasure does not depend on the stored features."""
    # totals and second moments
    n, d = G.shape
    C, B = len(M.count), len(M.total)
    p = C+B*d
    S = np.zeros(p)
    Q = np.zeros((p, p))
    goal = np.r_[M.count, M.total.ravel()]
    one = np.r_[np.ones(C), np.zeros(B*d)]
    for b in range(B):
        k = np.flatnonzero(block == b)
        if len(k) == 0:
            continue
        c = np.unique(cell[k])
        A = np.concatenate([(cell[k][:, None] == c[None, :])*1., G[k]], 1)
        j = np.r_[c, C+b*d+np.arange(d)]
        S[j] = A.sum(0)
        Q[np.ix_(j, j)] = A.T@A
    # q: inverse share of the remaining records
    q = one@goal/n
    D = goal-q*S
    P = np.eye(p)-np.outer(S/n, one)
    V = sigma**2*P@P.T+max(q-1, 0)*q*(Q-np.outer(S, S)/n)
    ev, U = np.linalg.eigh(V)
    keep = ev > ev.max()*1e-9
    z = U[:, keep].T@D
    T = (z*z/ev[keep]).sum()
    return T, int(keep.sum()), chi2.sf(T, keep.sum())


def check_test(F2, M2, w, fit, sigma, home=None):
    """Do the weights reproduce totals that were stored but not used?   F2: features of the remaining records,
    M2: their noisy totals. home: block of every check total. Check totals of a block that has lost a cell or
    all its records contain people whom no record represents and are left out. Returns the statistic, its
    degrees of freedom, the p-value, and the differences with their standard errors."""
    if home is not None:
        use = np.isin(home, [f.b for f in fit if not f.lost])
        F2, M2 = F2[:, use], M2[use]
    q = F2.shape[1]
    R2 = F2.astype(float).copy()
    BB = np.zeros((q, q))
    D = M2-w@F2
    for f in fit:
        S, C, R2[f.k] = f.regress(F2[f.k])
        BB += S.T@S+C.T@C
        D = D-f.miss@S
    V = (R2*(w*np.maximum(w-1, 0))[:, None]).T@R2+sigma**2*(np.eye(q)+BB)
    T = D@np.linalg.solve(V, D)
    return T, q, chi2.sf(T, q), D, np.sqrt(np.diag(V))
