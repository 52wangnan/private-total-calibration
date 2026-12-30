"""Weighted analyses. Each returns the estimate and one influence value per record.

The influence values psi are scaled so that estimate(w) - truth is about sum(w*psi)/sum(w)."""
import numpy as np


def mean(y, w):
    m = (w@y)/w.sum()
    return m, y-m


def effect(t, y, w, g=None):
    """Difference in weighted means between the arms, in the subgroup g if one is given."""
    g = np.ones(len(y)) if g is None else np.asarray(g, float)
    a, b = w*g*t, w*g*(1-t)
    N = w.sum()
    A, B = a.sum(), b.sum()
    m1, m0 = (a@y)/A, (b@y)/B
    return m1-m0, N*(g*t*(y-m1)/A-g*(1-t)*(y-m0)/B)


PENALTY = 0.  # additional ridge penalty of all regressions, used in the pilot sample only (choice.py)
_recent = []  # the last fits; several analyses read different coefficients of the same model


def logistic(X, y, w, ridge=1e-6, start=None):
    """Weighted logistic regression (X holds the intercept). Returns coefficients, one influence vector per
    record, and fitted probabilities."""
    ridge = ridge+PENALTY
    for a, b, c, r, fit in _recent:
        if a is X and b is y and c is w and r == ridge:
            return fit
    fit = _logistic(X, y, w, ridge, start)
    _recent.append((X, y, w, ridge, fit))
    del _recent[:-3]
    return fit


def _logistic(X, y, w, ridge, start):
    p = X.shape[1]
    b = np.zeros(p) if start is None else start.copy()
    N = w.sum()

    def value(b):
        z = X@b
        return (w*(np.logaddexp(0, z)-y*z)).sum()/N+.5*ridge*(b@b)

    f = value(b)
    for _ in range(50):
        z = np.clip(X@b, -30, 30)
        e = 1/(1+np.exp(-z))
        g = X.T@(w*(e-y))/N+ridge*b
        B = X*np.sqrt(w*e*(1-e)/N)[:, None]
        H = B.T@B
        H.flat[::p+1] += ridge+1e-12
        s = np.linalg.solve(H, g)
        dec = g@s
        # after this last step the remaining error is far below a millionth of a standard error
        if dec < 1e-7:
            b = b-s
            break
        a = 1.
        while a > 1e-6:
            v = value(b-a*s)
            if v <= f-1e-4*a*dec:
                break
            a /= 2
        b, f = b-a*s, v
    e = 1/(1+np.exp(-np.clip(X@b, -30, 30)))
    return b, (X*(y-e)[:, None])@np.linalg.inv(H), e


def ipw_effect(X, t, y, w, clip=.02, start=None):
    """Inverse-probability-weighted difference in means with a logistic propensity model; the influence values
    include its estimation."""
    b, infl, e = logistic(X, t, w, 1e-6, start)
    N = w.sum()
    c = np.clip(e, clip, 1-clip)
    free = (e > clip) & (e < 1-clip)
    r1, r0 = t/c, (1-t)/(1-c)
    A, B = (w@r1)/N, (w@r0)/N
    m1, m0 = (w@(r1*y))/N/A, (w@(r0*y))/N/B
    u1, u0 = r1*(y-m1)/A, r0*(y-m0)/B
    # derivative of the estimate in the propensity coefficients
    d = -(X*(w*free*(u1*(1-c)+u0*c))[:, None]).sum(0)/N
    return m1-m0, u1-u0+infl@d, b


def linear(X, y, w):
    N = w.sum()
    H = (X*w[:, None]).T@X/N
    b = np.linalg.solve(H+1e-10*np.eye(len(H)), X.T@(w*y)/N)
    return b, (X*(y-X@b)[:, None])@np.linalg.inv(H+1e-10*np.eye(len(H)))


def poisson(X, y, w):
    """Weighted log-linear regression of a count or rate."""
    p = X.shape[1]
    b = np.zeros(p)
    b[0] = np.log((w@y)/w.sum()+1e-9)
    N = w.sum()
    for _ in range(60):
        m = np.exp(np.clip(X@b, -20, 20))
        g = X.T@(w*(m-y))/N
        B = X*np.sqrt(w*m/N)[:, None]
        H = B.T@B
        H.flat[::p+1] += 1e-10+PENALTY
        g = g+PENALTY*b*(np.arange(p) > 0)
        s = np.linalg.solve(H, g)
        k = min(1., 2/max(1e-12, np.abs(X@s).max()))
        b = b-k*s
        if g@s < 1e-12:
            break
    m = np.exp(np.clip(X@b, -20, 20))
    return b, (X*(y-m)[:, None])@np.linalg.inv(H)


def ratio(a, b, w):
    """Ratio of two weighted totals, for example observed over expected deaths."""
    B = w@b
    e = (w@a)/B
    return e, w.sum()*(a-e*b)/B
