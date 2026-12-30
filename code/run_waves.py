"""Records are erased in ten rounds; the totals were stored once.  usage: run_waves.py out.npz study=survey
rule=strong step=.03 [each=1] [every=2] [true=0] [reps=50] [seed=0]

In every round a further share of the living requests erasure. With each=1 the rule holds in every round, and
with each=0 all erasures so far follow the rule. The analyses are repeated after every round (every=1) or
every second round with the same stored totals. left is the expected erased share of every cell, and highest
the highest probability of an erasure. With true=1 the remaining records are weighted with the true
probabilities of staying instead, which no data holder knows."""
import sys, time, numpy as np
import studies as st
from leaving import probabilities, in_waves
from methods import storage, stream, store, adjust, Weighted
from ptc import noise_multiplier
from run_main import options, evaluate
from choice import Choice
METHODS = ("original cohort", "remaining records", "counts only", "counts with severity classes",
    "expected covariates", "PTC")
if __name__ == "__main__":
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", rule="strong", step=.03, each=1, every=2, true=0, reps=50,
        seed=0)
    s = st.LOAD[o["study"]]()
    z = noise_multiplier(1., 1e-6)
    SH = np.arange(11)*o["step"]
    Q = (in_waves(s, o["rule"], o["step"], 10) if o["each"]
        else [probabilities(s, o["rule"], q) if q else np.zeros(s.n) for q in SH])
    SH, Q = SH[::o["every"]], Q[::o["every"]]
    c = storage("expected covariates", s).cell
    METHODS = METHODS if not o["true"] else ("original cohort", "true probabilities")
    stores = {m: storage(m, s) for m in METHODS[2:] if m != "PTC"}
    truth = np.array([f(s.R, np.ones(s.n))[0] for f in s.F])
    E = np.full((o["reps"], len(SH), len(METHODS), len(s.F), 3), np.nan)
    t0 = time.time()
    left = np.array([np.bincount(c[c >= 0], weights=q[c >= 0])/np.bincount(c[c >= 0]) for q in Q])
    for r in range(o["reps"]):
        seed = (o["seed"]+r, 17)
        rng = np.random.default_rng(seed)
        I = rng.integers(0, s.n, s.n)
        U = rng.random(s.n)
        stores.update({"PTC": Choice(s, (o["seed"]+r, 77), s.n, z).best()} if "PTC" in METHODS else {})
        T = {m: store(a, I, z*a.sensitivity, stream(m, *seed)) for m, a in stores.items()}
        E[r, :, 0] = evaluate(s, {"original cohort": Weighted(st.take(s.R, I), np.ones(s.n))}, METHODS)[0]
        for k in range(len(SH)):
            # the same U in all rounds: erased records stay erased
            J = I[U >= Q[k][I]]
            rest = st.take(s.R, J)
            W = {"original cohort": Weighted(None, np.ones(s.n)),
                "remaining records": Weighted(rest, np.ones(len(J))),
                "true probabilities": Weighted(rest, 1/(1-Q[k][J]))}
            for m, a in stores.items():
                sg = z*a.sensitivity
                W[m] = Weighted(rest, *adjust(a, T[m], J, sg), sg)
            E[r, k, 1:] = evaluate(s, W, METHODS[1:])
    np.savez(out, E=E, truth=truth, share=SH, left=left, highest=[q.max() for q in Q], names=list(s.analyses),
        kinds=s.kinds, methods=METHODS, setting=str(o))
    rm = np.sqrt(np.nanmean((E[..., 0]-truth)**2, 0))
    rel = rm/rm[:, :1]
    print(f"{s.name} {o} ({time.time()-t0:.0f}s)")
    for k in ("planned", "unplanned"):
        print("  ", k,
            " | ".join(f"{m} "+" ".join(f"{np.exp(np.log(rel[a, i, s.kinds == k]).mean()):.2f}"
            for a in range(len(SH))) for i, m in enumerate(METHODS)))
