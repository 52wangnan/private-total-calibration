"""Private-total calibration (PTC) for the registry of Section 1 with artificial records.  No data are needed.

10,000 patients with a new treatment have a complication in 10% of the cases, 10,000 patients with the usual
treatment in 8%. Later 5% of all patients request the erasure of their records. The odds of a request are four
times as high for patients with a complication after the new treatment and, what the data holder did not
expect, twice as high again for the women among them. Three results are planned: the difference between the
treatments for all patients, for women and for patients aged 70 and over."""
import numpy as np
from choice import optimal
from ptc import noise_multiplier, private_totals, calibrate, complete, limits, simple_error

# the pilot sample: patients of an earlier study
rng = np.random.default_rng(5)
n, pilot = 20_000, 1_000
N = n+pilot
new = (rng.random(N) < .5).astype(int)
new[:n] = np.repeat([1, 0], n//2)
woman = rng.random(N) < .5
old = rng.random(N) < .3
complication = (rng.random(N) < np.where(new == 1, .10, .08)*np.where(old, 1.4, .83)).astype(int)
D, P = np.arange(n), np.arange(n, N)
GROUPS = {"all patients": np.ones(N, bool), "women": woman, "patients aged 70 and over": old}


def difference(k, w, who):
    """Difference in risk between the treatments for the records k with the weights w, and the contribution of
    every record (its influence value)."""
    a, b, y, total = who[k] & (new[k] == 1), who[k] & (new[k] == 0), complication[k], w.sum()
    p, q = w@(y*a)/(w@a), w@(y*b)/(w@b)
    return p-q, total*(a*(y-p)/(w@a)-b*(y-q)/(w@b))


def contributions(who):
    """Contributions of all people to a planned result, with the risks of the pilot sample."""
    a, b = who & (new == 1), who & (new == 0)
    pa, pb = a[P], b[P]
    y = complication[P]
    return a*(complication-y[pa].mean())/pa.mean()-b*(complication-y[pb].mean())/pb.mean()


# Step 1, before the first erasure: choose the features from the pilot sample and store the noisy totals
# one record changes the totals by at most sqrt(2)
cell = 2*new+complication
sigma = noise_multiplier(eps=1., delta=1e-6)*np.sqrt(2)
g, number, length, value = optimal(np.column_stack([contributions(who) for who in GROUPS.values()]), P, cell,
    4, n, sigma)
one_block = np.zeros(N, int)
stored = private_totals(cell[D], 4, one_block[D], 1, g[D], sigma, rng)
print("standard deviation of the noise:", round(sigma, 2))
print("stored counts:", np.round(stored.count, 1))
print("stored feature totals:", np.round(stored.total.ravel(), 1))

# the erasures
odds = (np.where((new == 1) & (complication == 1), 4., 1.)
    *np.where((new == 1) & (complication == 1) & woman, 2., 1.))
chance = odds[D]*.05/odds[D].mean()
erased = rng.random(n) < chance
R = np.flatnonzero(~erased)

# Step 2: weights of the remaining records
w, fit = calibrate(cell[R], one_block[R], g[R], stored, sigma, centred=True)


# Step 3: corrected results and intervals for unstored reasons that change the odds by at most a factor of two
# percentage points
def points(x):
    return f"{100*x+0:.2f}"
print(
    f"{erased.sum()} of {n} patients request erasure; difference between the treatments in percentage points (standard error or interval):")
for name, who in GROUPS.items():
    e0, p0 = difference(D, np.ones(n), who)
    e1, p1 = difference(R, np.ones(len(R)), who)
    e2, p2 = difference(R, w, who)
    e3, se, deviation = complete(e2, p2, w, fit, sigma)
    low, high, se_low, se_high = limits(e2, p2, w, fit, sigma, 2.)
    print(
        f"  {name}: original data {points(e0)} ({points(simple_error(p0, np.ones(n)))}), no correction {points(e1)}, PTC {points(e3)} ({points(deviation)}), interval {points(low-1.96*se_low)} to {points(high+1.96*se_high)}")
