"""Simulation for cells that are divided by classes of both covariates.  usage: run_both.py out.npz
study=survey [reps=50] [seed=5000]

Erasure depends on the outcome and two covariates. The original data, the erased people and the format of the
output are those of run_main.py for this rule, and the cells are those of predict_cells.py: four classes of
each covariate ("cells of both covariates") or fewer."""
import sys, time, numpy as np
import studies as st
from leaving import probabilities
from methods import weigh, deviation, Weighted
from predict_cells import versions
from run_main import options, evaluate, DELTA
from ptc import noise_multiplier

if __name__ == "__main__":
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", reps=50, seed=5000)
    s = st.LOAD[o["study"]]()
    z = noise_multiplier(1., DELTA)
    prob = probabilities(s, "outcome and two covariates", .1)
    both, size, A = versions(s, o["study"])
    A = {"cells of both covariates": both, **A}
    use = ("original cohort", "remaining records")+tuple(A)
    truth = np.array([f(s.R, np.ones(s.n))[0] for f in s.F])
    E = np.full((o["reps"], len(use), len(s.F), 3), np.nan)
    lost = np.zeros((o["reps"], len(A)))
    t0 = time.time()
    for r in range(o["reps"]):
        seed = (o["seed"]+r, 7)
        rng = np.random.default_rng(seed)
        I = rng.integers(0, s.n, s.n)
        stay = rng.random(s.n) >= prob[I]
        J = I[stay]
        left = st.take(s.R, J)
        W = {"original cohort": Weighted(st.take(s.R, I), np.ones(s.n)),
            "remaining records": Weighted(left, np.ones(len(J)))}
        for k, (m, a) in enumerate(A.items()):
            W[m] = weigh(m, a, I, stay, deviation(a, 1., z), seed, left)[0]
            lost[r, k] = a.ncell-len(np.unique(a.cell[J][a.cell[J] >= 0]))
        E[r] = evaluate(s, W, use)
    np.savez(out, E=E, truth=truth, names=list(s.analyses), kinds=s.kinds, methods=use,
        cells=[a.ncell for a in A.values()], empty=lost, setting=str(o))
    rm = np.sqrt(np.nanmean((E[..., 0]-truth)**2, 0))
    rel = rm/rm[0]
    print(f"{s.name} {o} ({time.time()-t0:.0f}s)")
    for i, m in enumerate(use):
        print(f"   {m:26s} average {np.exp(np.log(rel[i]).mean()):.3f} largest {rel[i].max():.2f}"
            +(f"   {A[m].ncell} cells, without a record on average {lost[:, i-2].mean():.1f}" if i > 1
            else ""))
