"""What an informed observer learns about erased people.  usage: run_attack.py out.npz study=survey
[reps=20000]

The observer knows all other records and everything that is kept (the remaining records and the noisy totals),
considers two cases equally likely and must decide between them. Presence: was the erased person in the
original data or not? Outcome: did the erased person have the true record or the same record in the other
class of the outcome, that is, in another cell and another block? The likelihood-ratio test is the best
possible test, so that its share of correct answers is the largest that any observer can reach. With ten
erased people who share the same record the two cases lie ten times farther apart.

Limits for any method with the guarantee (eps, 0): e^eps/(1+e^eps) for presence and 1-e^(-eps)/2 for the
outcome, because the two candidate records are each one step away from the original data without the person.
The last column is the share of correct answers about presence if a count is stored with Laplace noise of
scale 1/eps."""
import sys, numpy as np
import studies as st
from scipy.stats import norm
from ptc import noise_multiplier
from run_main import options
from choice import Choice
COLUMNS = ["eps", "presence, one leaver", "largest", "simulated", "presence, ten leavers", "largest", "limit",
    "outcome, one leaver", "largest", "simulated", "outcome, ten leavers", "largest", "limit",
    "presence, Laplace count"]
if __name__ == "__main__":
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", reps=20000)
    s = st.LOAD[o["study"]]()
    rng = np.random.default_rng(3)
    I = rng.choice(np.flatnonzero(s.R["alive"] > .5), 2000, replace=False)
    G = Choice(s, (0, 77), s.n, noise_multiplier(1., 1e-6)).best().G
    g2 = (G[I]**2).sum(1)
    rows = []
    for eps in (.25, .5, 1, 2, 4):
        sg = noise_multiplier(eps, 1e-6)*2**.5
        row = [eps]
        # distance of the exact totals in the two cases
        for dist, limit in ((np.sqrt(1+g2), 1/(1+np.exp(-eps))), (np.sqrt(2+2*g2), 1-np.exp(-eps)/2)):
            # x: position of the stored totals between the two cases
            k = rng.integers(0, len(I), o["reps"])
            truth = rng.random(o["reps"]) < .5
            x = np.where(truth, 1, -1)*dist[k]/2+rng.normal(size=o["reps"])*sg
            one, ten = norm.cdf(dist/(2*sg)), norm.cdf(10*dist/(2*sg))
            row += [one.mean(), one.max(), ((x > 0) == truth).mean(), ten.mean(), ten.max(), limit]
        rows.append(row+[1-np.exp(-eps/2)/2])
    rows = np.array(rows)
    np.savez(out, rows=rows, name=s.name, columns=COLUMNS)
    print(s.name)
    for r in rows:
        print("   "+"; ".join(f"{c} {x:.3f}" for c, x in zip(COLUMNS, r)))
