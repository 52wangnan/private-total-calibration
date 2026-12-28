"""Private-total calibration (PTC) for the registry of Section 1 with artificial records.  No data are needed.

10,000 patients with a new treatment have a complication in 10% of the cases, 10,000 patients with the usual
treatment in 8%. Later 5% of all patients request the erasure of their records; those with a complication
after the new treatment do so four times as often as the others."""
import numpy as np
from ptc import noise_multiplier, private_totals, calibrate, complete, simple_error, erasure_test

rng = np.random.default_rng(7)
n = 20_000
new = np.repeat([1, 0], n//2)
age = rng.normal(62, 11, n)
woman = rng.random(n) < .5
risk = np.clip(np.where(new == 1, .10, .08)*np.exp(.02*(age-62)-.02), 0, 1)
complication = (rng.random(n) < risk).astype(int)

# Step 1, before the first erasure: numbers of patients by treatment and outcome, and the total of the scaled
# age in each of these groups
# one record changes the totals by at most sqrt(2)
cell = 2*new+complication
block = cell
g = np.clip((age-62)/33, -1, 1)[:, None]
sigma = noise_multiplier(eps=1., delta=1e-6)*np.sqrt(2)
stored = private_totals(cell, 4, block, 4, g, sigma, rng)
print("standard deviation of the noise:", round(sigma, 2))
print("stored counts:", np.round(stored.count, 1))
print("stored totals of the scaled age:", np.round(stored.total.ravel(), 1))

# the erasures
erased = rng.random(n) < .05*np.where((new == 1) & (complication == 1), 4, 1)/(1+3*.05)
R = np.flatnonzero(~erased)

# Step 2: weights of the remaining records
w, fit = calibrate(cell[R], block[R], g[R], stored, sigma)


# Step 3: report
def difference(t, y, w, who):
    """Difference in risk between the treatments with its influence values (scaled so that the error is about
    sum(w*psi)/sum(w))."""
    N = w.sum()
    a, b = who & (t == 1), who & (t == 0)
    p, q = (w@(y*a))/(w@a), (w@(y*b))/(w@b)
    return p-q, N*(a*(y-p)/(w@a)-b*(y-q)/(w@b))


print("P-value of the test for selective erasure:",
    f"{erasure_test(cell[R], block[R], g[R], stored, sigma)[2]:.1e}")
one, everybody = np.ones(n), np.ones(n, bool)


# percentage points
def points(x):
    return f"{round(100*x, 2)+0:.2f}"
for name, who in (("all patients (follows from the stored totals)", everybody),
        ("women (needs the remaining records)", woman)):
    e0, p0 = difference(new, complication, one, who)
    e1, p1 = difference(new[R], complication[R], one[R], who[R])
    e2, p2 = difference(new[R], complication[R], w, who[R])
    e3, se, se_deviation = complete(e2, p2, w, fit, sigma)
    print(f"difference between the treatments, {name}, in percentage points (standard error):")
    print(
        f"    original data {points(e0)} ({points(simple_error(p0, one))}), no correction {points(e1)} ({points(simple_error(p1, one[R]))}), PTC {points(e3)} ({points(se)}; for the deviation from the original result {points(se_deviation)})")
