"""The registry of the paper (Section 1): 10,000 patients per treatment, erasures of 5% of all patients, noisy
counts, weights, and the range of a result that the counts do not contain."""
import numpy as np
from scipy.optimize import linprog
# new treatment with and without a complication, usual treatment with and without one
N = np.array([1000., 9000., 800., 9200.])
ODDS = np.array([4., 1., 1., 1.])
SHARE = .05


def registry(seed=1):
    """Original, stored and remaining counts, weights, and the difference between the treatments in percentage
    points: original, corrected and uncorrected. One draw of the noise (epsilon 1, for four counts and one
    further total); expected numbers of remaining records."""
    from ptc import noise_multiplier
    stay = 1-SHARE*ODDS/(ODDS@N/N.sum())
    left = N*stay
    stored = N+np.random.default_rng(seed).normal(size=4)*2**.5*noise_multiplier(1., 1e-6)
    d = lambda x: 100*(x[0]/(x[0]+x[1])-x[2]/(x[2]+x[3]))
    return N, stored, left, stored/left, d(N), d(stored), d(left)


def registry_odds():
    """Odds of a request that follow from the four counts (expected numbers): patients with a complication
    after the new treatment, all others."""
    q = SHARE*ODDS/(ODDS@N/N.sum())
    v = q/(1-q)
    return float(v[0]), float(v[1])


def women(L=2.):
    """Smallest and largest difference among women (half of the patients of every group) that agrees with the
    four counts if unstored reasons change the odds of a request by at most the factor L: linear programme
    over the odds, evaluated without linearisation. Also the difference in the remaining records."""
    cell = np.repeat(np.arange(4), 2)
    female = np.tile([1., 0.], 4)
    p = np.repeat(N/N.sum(), 2)/2
    q = SHARE*ODDS/(ODDS@N/N.sum())
    left = p*(1-q[cell])
    v = (q/(1-q))[cell]
    new, sick = cell < 2, np.isin(cell, (0, 2))
    d = lambda w: 100*((w*female*new*sick).sum()/(w*female*new).sum()-(w*female*~new*sick).sum()
        /(w*female*~new).sum())
    r1, r0 = N[0]/N[:2].sum(), N[2]/N[2:].sum()
    psi = female*np.where(new, (sick-r1)/(p*female*new).sum(), -(sick-r0)/(p*female*~new).sum())
    A = (cell == np.arange(4)[:, None])*left
    out = []
    for sign in (1., -1.):
        x = linprog(sign*left*psi, A_eq=A, b_eq=np.zeros(4), bounds=list(zip(-(1-1/L)*v, (L-1)*v))).x
        out.append(d(left*(1+v+x)))
    return out[0], out[1], d(left)


def all_noise():
    """Standard error in percentage points that the noise of the four counts causes in the difference among
    all patients."""
    from ptc import noise_multiplier
    n1, n0 = N[:2].sum(), N[2:].sum()
    p1, p0 = N[0]/n1, N[2]/n0
    return float(2**.5*noise_multiplier(1., 1e-6)*100
        *np.sqrt(((1-p1)**2+p1**2)/n1**2+((1-p0)**2+p0**2)/n0**2))


def women_noise():
    """Standard error in percentage points that the noise causes in the difference among women if the sum of
    the contributions to this difference is stored with the four counts."""
    from ptc import noise_multiplier
    # y: mean contribution of a patient of every group; the contributions of women and men differ from it by
    # +y and -y
    p1, p0 = N[0]/N[:2].sum(), N[2]/N[2:].sum()
    y = (100*np.array([(1-p1)/(N[:2].sum()/2), -p1/(N[:2].sum()/2), -(1-p0)/(N[2:].sum()/2),
        p0/(N[2:].sum()/2)])/2)
    return float(2**.5*noise_multiplier(1., 1e-6)*np.sqrt((y*y).sum()+(y*y).max()))


if __name__ == "__main__":
    print(registry())
    print(women(2.), women(3.), women_noise(), all_noise())
