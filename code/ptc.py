"""Private-total calibration (PTC): valid analyses after selective erasure.

Step 1, before any erasure: choice.py finds the features g whose totals the later results need, and
private_totals() stores the counts and the totals of these features with Gaussian noise. Step 2, after every
round of erasures: calibrate() weights the remaining records so that they reproduce the stored totals. Every
record stands for itself and for a number of erased people. Step 3, for every analysis: complete() corrects
for the difference that remains between stored and weighted totals and returns the standard errors of the
result with respect to the population and to the original data. limits() gives the range of the original
result if reasons that the totals do not cover changed the odds of an erasure by at most a factor L.
check_test() tests the weights with further stored totals, and strength() gives a lower bound of L from them.
erasure_test() shows whether erasure depended on the stored features.

Every record belongs to one cell, whose people are counted, and has a feature vector g with a length of at
most 1, so that one record changes the stored vector by at most sqrt(2). The totals of g can be stored for all
people together (one block) or separately in several blocks, that is, unions of cells; the paper uses one
block for the optimal features, and blocks by treatment and outcome for given covariates."""
import numpy as np
from collections import namedtuple
from scipy.sparse import csc_matrix
from scipy.stats import norm, chi2

Totals = namedtuple("Totals", "count total")  # count: one number per cell; total: one row per block


def sums(c, v, X, C):
    """Totals of the rows of X, multiplied by v, for each of the C cells c."""
    return csc_matrix((v, c, np.arange(len(c)+1)), shape=(C, len(c)))@X if X.shape[1] else np.zeros((C, 0))


def gram(X, v, part=8192):
    """X' diag(v) X, computed in parts, so that no weighted copy of X is needed."""
    S = np.zeros((X.shape[1], X.shape[1]))
    for i in range(0, len(X), part):
        A = X[i:i+part]
        S += (A*v[i:i+part, None]).T@A
    return S


def centre(X, m, c, part=8192):
    """Subtracts the row m[c] from every row of X, in place."""
    for i in range(0, len(X), part):
        X[i:i+part] -= m[c[i:i+part]]
    return X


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


def private_totals(cell, ncell, block, nblock, G, sigma, rng, times=None):
    """Numbers of people per cell and covariate totals per block, plus normal noise with standard deviation
    sigma.   times: how often every record belongs to the data (default: once)"""
    m = np.ones(len(cell)) if times is None else times.astype(float)
    N = np.bincount(cell, weights=m, minlength=ncell)
    T = np.stack([(m if nblock == 1 else m*(block == b))@G for b in range(nblock)])
    draw = rng.normal
    return Totals(N+draw(size=N.shape)*sigma, T+draw(size=T.shape)*sigma)


class Block:
    """One block of the calibration. k: its records; c: their cells; W: their weights; V = W-1: the number of
    erased people for whom every record stands; g: covariates, centred within the cells with the weights W;
    mean: these cell means; miss, short: remaining differences of the covariate totals and of the counts;
    penalty: ridge penalty of the weights. calibrate() adds the number b of the block and lost: did one of its
    cells lose all records?"""

    # G is overwritten
    def __init__(self, k, c, G, W, V, miss, short, penalty):
        self.k, self.c, self.W, self.V, self.miss, self.short, self.penalty = k, c, W, V, miss, short, penalty
        self.size, self.odds = np.bincount(c, weights=W), np.bincount(c, weights=V)
        self.mean = self.means(G, W, self.size)
        self.g = centre(G, self.mean, c)
        self.shift = self.means(self.g, V, self.odds)
        ev, self.U = np.linalg.eigh(gram(self.g, W))
        self.ev = ev
        self.keep = ev > max(ev.max(initial=0.), 1e-12)*1e-9
        self.S = gram(self.g, V)-self.shift.T@(self.shift*self.odds[:, None])
        self.S.flat[::len(self.S)+1] += penalty+1e-9*max(np.trace(self.S), 1e-9)/max(len(self.S), 1)

    # weighted means per cell
    def means(self, Y, W, size):
        return sums(self.c, W, Y, len(size))/size[:, None]

    def slopes(self, h, penalty):
        return self.U@(np.where(self.keep, 1/np.where(self.keep, self.ev+penalty, 1.), 0.)*(self.U.T@h).T).T

    def damping(self, reach):
        """Additional ridge penalty for the correction term. To remove the remaining differences of the
        totals, the weights would have to be multiplied by factors 1+t'g. The penalty is raised from zero
        until the root mean square of t'g is not larger than reach."""
        d = np.where(self.keep, self.U.T@self.miss, 0.)
        change = lambda p: np.sqrt((d*d*np.where(self.keep, self.ev, 0.)
            /np.where(self.keep, self.ev+p, 1.)**2).sum()/self.W.sum())
        if len(d) == 0 or change(0.) <= reach:
            return 0.
        lo, hi = 1e-12, 1e12
        for _ in range(100):
            mid = np.sqrt(lo*hi)
            lo, hi = (mid, hi) if change(mid) > reach else (lo, mid)
        return hi

    def regress(self, Y, sigma, misfit=True, reach=np.inf):
        """Regressions of the columns of Y on the features. Returns the correction for the remaining
        differences of the totals, the residuals, and the coefficients with which the corrected results depend
        on the stored totals.

        The coefficients b of the correction come from a regression with the weights W and the ridge penalty
        sigma^2 (1-R^2) of the covariates, where R^2 is the share of the variance that the features explain,
        corrected for the number of features. The penalty is zero for results that follow from the stored
        totals. The coefficients a state how the results change with the stored totals: they solve (S+sigma^2
        I) a = h+sigma^2 b with the moments S and h of the regression with the weights V. reach: see
        damping()."""
        c, n = self.c, len(Y)
        m = self.means(Y, self.W, self.size)
        Z = Y-m[c]
        B, A = np.zeros((2, self.g.shape[1], Y.shape[1]))
        C = m
        if self.g.shape[1]:
            h = self.g.T@(Z*self.W[:, None])
            total = (Y*Y*self.W[:, None]).sum(0)-(self.W@Y)**2/self.W.sum()
            left = (Z*Z*self.W[:, None]).sum(0)-(h*self.slopes(h, 0.)).sum(0)
            free = n-len(m)-self.keep.sum()
            more = self.damping(reach) if reach < np.inf else 0.
            for j in range(Y.shape[1]):
                share = (0. if total[j] <= 0 else 1. if free <= 0
                    else min(max(left[j]/free/(total[j]/(n-1)), 0.), 1.))
                B[:, j] = self.slopes(h[:, j], sigma**2*share+more)
        d = self.means(Z, self.V, self.odds)
        if self.g.shape[1]:
            A = np.linalg.solve(self.S, self.g.T@(Z*self.V[:, None])-self.shift.T@(d*self.odds[:, None])
                +self.penalty*B*misfit)
        shift = (B.T@self.miss+(m-self.mean@B).T@self.short)*misfit
        C = d-self.shift@A
        rest = Z-C[c]-self.g@A
        C = C+m-self.mean@A
        return shift, rest, np.concatenate([C, A])


def calibrate(cell, block, G, M, sigma, home=None, centred=False, own=1., overwrite=False, factor=1.):
    """Weights of the remaining records that are as even as possible and close to the stored totals.

    A remaining record has the weight w = 1+v: it stands for itself and for v erased people. In every block
    the numbers v minimise sum(v log v - v + 1) + |remaining difference of the covariate totals|^2/(2 sigma^2)
     with matched counts. The solution is v = exp(a_c + l_b'g), that is, the odds of an erasure follow a
    logistic regression on the stored features; the dual problem carries the ridge penalty sigma^2/2 |l_b|^2.
    sigma=0 asks for an exact match. If the stored count of a cell is not larger than the number of its
    remaining records (because of the noise), v sums to one half there. A cell without remaining records gets
    no weights. home gives the block of every cell. If a cell with a stored count above 2 sigma has lost all
    its records, the covariate totals of its block contain people whom no record represents, and the block is
    weighted by its counts alone. This is not necessary if the features have a mean of about zero in every
    cell (centred=True). own=0: the records do not belong to the original data (artificial records), so that w
    = v. overwrite=True: the memory of G may be used for the centred features. factor: changes the penalty
    sigma^2, for a comparison."""
    w = np.zeros(len(cell))
    fit = []
    tau = max(factor*sigma**2, 1e-6)
    least = .5 if sigma > 0 else 1e-6
    for b in range(len(M.total)):
        k = np.flatnonzero(block == b)
        if len(k) == 0:
            continue
        c = np.unique(cell[k])
        X, t = (G if overwrite else G.copy()) if len(k) == len(G) else G[k], M.total[b]
        place = np.searchsorted(c, cell[k])
        number = np.bincount(place).astype(float)
        lost = (not centred and home is not None and (M.count[np.setdiff1d(np.flatnonzero(home == b), c)] > 2
            *sigma).any())
        if lost:
            X, t = X[:, :0], t[:0]
        goal = np.r_[np.maximum(M.count[c]-own*number, least), t-own*X.sum(0)]
        l = np.r_[np.log(goal[:len(c)]/number), np.zeros(len(t))]
        v = odds(place, X, goal, tau, l)
        w[k] = own+v
        fit.append(Block(k, place, X, w[k], v, t-X.T@w[k], M.count[c]-np.bincount(place, weights=w[k]),
            factor*sigma**2))
        fit[-1].b, fit[-1].lost = b, lost
    return w, fit


def odds(c, X, goal, tau, l):
    """The numbers v = exp(a_c + l'x) that solve the dual problem of calibrate() with Newton steps.   goal:
    totals of v by cell and of v x"""
    C = len(goal)-X.shape[1]
    a, l = l[:C], l[C:]
    value = lambda a, l: np.exp(np.minimum(a[c]+X@l, 30)).sum()-a@goal[:C]-l@goal[C:]+.5*tau*l@l
    f = value(a, l)
    for _ in range(100):
        v = np.exp(np.minimum(a[c]+X@l, 30))
        size = np.bincount(c, weights=v, minlength=C)
        ga = size-goal[:C]
        gl = X.T@v-goal[C:]+tau*l
        if X.shape[1]:
            m = sums(c, v, X, C)
            H = gram(X, v)-m.T@(m/size[:, None])
            H.flat[::len(H)+1] += tau
            q = np.linalg.solve(H, gl-m.T@(ga/size))
            p = (ga-m@q)/size
        else:
            q = gl
            p = ga/size
        dec = ga@p+gl@q
        if dec < 1e-10*max(1., abs(f)):
            break
        s = 1.
        while s > 1e-8:
            new = value(a-s*p, l-s*q)
            if new <= f-1e-4*s*dec:
                break
            s /= 2
        a, l, f = a-s*p, l-s*q, new
    return np.exp(np.minimum(a[c]+X@l, 30))


def complete(e, psi, w, fit, sigma, group=None, misfit=True):
    """Result of a weighted analysis with its standard errors.   e: weighted estimate, psi: influence values,
    scaled so that the error is about sum(w*psi)/sum(w).

    Returns the estimate with the correction term, its standard error, and the standard error of its deviation
    from the original result (see Block.regress()). If whole groups request erasure together, group holds the
    group of every record, and the error that comes from erasure is summed within the groups; members who
    cannot request erasure need a group of their own. Whole groups can take almost all records with a certain
    property with them, so that the few that are left would have to stand for all of them in the correction
    term. In this case the term is therefore limited to a change of the weights by 100% on average
    (Block.damping()). misfit=False leaves the correction term out."""
    N = w.sum()
    y = psi-(w@psi)/N
    r = y.copy()
    fitted = np.zeros(len(w))
    a2 = shift = 0.
    people = N
    for f in fit:
        x, rest, A = f.regress(y[f.k, None], sigma, misfit, np.inf if group is None else 1.)
        shift += x[0]
        r[f.k] = rest[:, 0]
        fitted[f.k] = y[f.k]-rest[:, 0]
        a2 += (A*A).sum()
        people += f.short.sum()
    noise = sigma**2*a2
    u = w*r*r
    e = e+shift/people
    if group is None:
        return e, np.sqrt(max(w@(u+2*r*fitted+fitted*fitted), 0.)+noise)/N, np.sqrt(max((w-1)@u, 0.)+noise)/N
    total = lambda x: np.bincount(group, weights=x)
    d, v, mean = total((w-1)*r), total(r), total(w)/np.maximum(np.bincount(group), 1)
    left = max(d@d+(mean-1)@(v*v), 0.)
    return e, np.sqrt(max((u+w*(2*r*fitted+fitted*fitted)).sum()+left, 0.)+noise)/N, np.sqrt(left+noise)/N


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
        x, R2[f.k], A = f.regress(R2[f.k], sigma)
        BB += A.T@A
        D = D-x
    V = (R2*(w*np.maximum(w-1, 0))[:, None]).T@R2+sigma**2*(np.eye(q)+BB)
    T = D@np.linalg.solve(V, D)
    return T, q, chi2.sf(T, q), D, np.sqrt(np.diag(V))


def level(y, f, q, L, steps=((.3, 3), (.06, 3), (.012, 3)), most=5000):
    """Residuals y - a'x of a quantile regression of level L/(L+1) of y on the features x of the block f with
    the weights q, that is, a (nearly) minimises sum(q rho(y - a'x)) with rho(r) = (L-1) max(r, 0) + (1-1/L)
    max(-r, 0). |r| is replaced by (r^2+h^2)^(1/2) with a decreasing h, and Newton steps are used, in which
    the second derivatives are raised a little so that records with large residuals keep an influence. They
    are computed with single precision, and in large blocks from a fixed random part of every large cell, with
    at least most records and a fifth of the block in total. Every a gives a valid limit, so that a small
    remaining distance from the minimum only makes the range slightly wider."""
    A, B = (L-1/L)/2, (L-1)**2/(2*L)
    C = len(f.size)
    c, X = f.c, f.g
    Q = q.sum()
    if Q <= 0:
        return y*0.
    most = max(most, len(y)//5)
    part = None if len(y) <= most else np.minimum(1., most/C/np.maximum(np.bincount(c, minlength=C), 1))[c]
    # Xk: features with a mean square of one
    k = slice(None) if part is None else np.flatnonzero(np.random.default_rng(0).random(len(y)) < part)
    size = np.sqrt(np.einsum("ij,ij->j", X, X)/len(X))
    size = np.where(size > 0, size, 1.)
    ck, Xk, more = c[k], (X[k]/size).astype(np.float32), 1. if part is None else 1/part[k]

    # Newton step.   v: second derivatives, u: first derivatives
    def solve(v, u, ridge):
        s = np.bincount(c, weights=u, minlength=C)
        h = X.T@u/size
        e = v[k]*more
        S = np.bincount(ck, weights=e, minlength=C)
        S = np.where(S > 0, S, 1.)
        if not X.shape[1]:
            return s/S, h
        T = sums(ck, e, Xk, C)
        M = gram(Xk, e.astype(Xk.dtype))-T.T@(T/S[:, None])
        M.flat[::len(M)+1] += ridge*np.trace(M)/len(M)+1e-300
        b = np.linalg.solve(M, h-T.T@(s/S))
        return (s-T@b)/S, b/size

    m = np.bincount(c, weights=q, minlength=C)
    r = y-(np.bincount(c, weights=q*y, minlength=C)/np.where(m > 0, m, 1.))[c]
    whole = q@np.abs(r)/Q
    first = r
    for again in (False, True):
        # the random part does not represent a feature that is zero for almost all records: all records and
        # double precision
        if again:
            k, more, ck, Xk = slice(None), 1., c, X/size
        # least squares; the larger ridge penalty is needed if features are collinear among the remaining
        # records
        for ridge, number in ((1e-9, 3), (1e-5, 8)):
            r, square, down = first, q@(first*first), True
            for _ in range(number):
                u, x = solve(q, q*r, ridge)
                new = r-u[c]-X@x
                to = q@(new*new)
                down = to <= max(square*(1+1e-6), 1e-14*(q@(first*first)))
                if not down:
                    break
                r, square = new, to
            if down:
                break
        if down:
            break
    scale = q@np.abs(r)/Q
    # the features determine y
    if scale <= 1e-8*max(whole, 1e-12*np.abs(y).max(initial=0.), 1e-300):
        return r
    value = lambda r, h: q@(A*np.sqrt(r*r+h*h)+B*r)
    for relative, number in steps:
        h = relative*scale
        now = value(r, h)
        for _ in range(number):
            d = np.sqrt(r*r+h*h)
            u, x = solve(q*A*(h*h/d**3+.3/d), q*(A*r/d+B), ridge)
            p = u[c]+X@x
            s = 1.
            while s > 1e-3:
                new = value(r-s*p, h)
                if new < now:
                    break
                s /= 2
            if s <= 1e-3:
                break
            r = r-s*p
            done = now-new < 1e-6*abs(now)
            now = new
            if done:
                break
    return r


def limits(e, psi, w, fit, sigma, L, signs=(-1., 1.)):
    """Range of the original result if reasons that the totals do not cover changed the odds of an erasure by
    at most the factor L.

    The odds w-1 that the weights imply can be wrong by this factor, while the totals are still reproduced. e,
    psi, w, fit, sigma: as in complete(). Returns the lower and the upper limit and their standard errors with
    respect to the original result. For L=1 both limits are the corrected result of complete() with the
    standard error of its deviation, and the range for L>1 contains this result. signs=(1.,): only the upper
    limit and its standard error."""
    N = w.sum()
    people = N+sum(f.short.sum() for f in fit)
    y0 = psi-(w@psi)/N
    out = []
    middle = complete(e, psi, w, fit, sigma)[0] if L > 1 else 0.
    for sign in signs:
        # W: the weights that lead to the limit
        y = sign*y0
        loss = np.zeros(len(w))
        W = w.copy()
        for f in fit:
            q = np.maximum(f.W-1, 0.)
            # residuals of almost zero belong to the records on the fitted plane, which count as positive
            if L > 1:
                r = level(y[f.k], f, q, L)
                loss[f.k] = np.where(q > 0, np.where(r > 0, (L-1)*r, (1/L-1)*r), 0.)
                W[f.k] = np.where(q > 0, 1+q*np.where(r >= -.02*(q@np.abs(r))/max(q.sum(), 1e-300), L, 1/L),
                    f.W)
        bar = (w-1)@loss/people
        u = y+loss-bar
        r = u.copy()
        a2 = shift = 0.
        # A: change of N times the limit by each stored total
        for f in fit:
            x, rest, A = f.regress(u[f.k, None], sigma)
            shift += x[0]
            r[f.k] = rest[:, 0]
            a2 += (A*A).sum()
        v = r-loss
        se = np.sqrt(max(((w-1)**2*r*r+(W-1)*v*v).sum(), 0.)+sigma**2*a2)/N
        out.append((e+sign*(bar+shift/people), se))
    if L > 1:
        out = [(sign*max(sign*x, sign*middle), se) for sign, (x, se) in zip(signs, out)]
    return tuple(x for x, _ in out)+tuple(se for _, se in out)


def strength(F2, M2, w, fit, sigma, alpha=.05, highest=32.):
    """Lower bound of the factor L from check totals.   F2, M2: features of the remaining records and their
    stored noisy totals.

    Every check total is a result whose original value is known up to the noise. The bound is the smallest L
    for which the intervals of all check totals contain the stored values; with a probability of at least
    1-alpha (in large data) it does not exceed the true factor. Returns the bound and the number of the check
    total that determines it (-1 if all intervals contain the stored values already for L=1)."""
    N = w.sum()
    q = F2.shape[1]
    z = norm.isf(alpha/(2*q))
    L, which = 1., -1
    e = (w@F2)/N
    goal = M2/N

    # distance of the stored value from the limit
    def outside(j, L):
        x, se = limits(e[j], F2[:, j]-e[j], w, fit, sigma, L, (side[j],))
        return side[j]*(goal[j]-x)/np.hypot(se, sigma/N)

    side = np.ones(q)
    far = np.array([outside(j, 1.) for j in range(q)])
    side = np.where(far < 0, -1., 1.)
    far = np.abs(far)
    # the bound of one total often covers the others
    for j in np.argsort(-far):
        if far[j] <= z:
            break
        if outside(j, L) <= z:
            continue
        if outside(j, highest) > z:
            return np.inf, j
        lo, hi, which = L, highest, j
        for _ in range(8):
            m = np.sqrt(lo*hi)
            lo, hi = (lo, m) if outside(j, m) <= z else (m, hi)
        L = lo
    return L, which
