"""Size of the weights in the main comparison.  usage: run_weights.py out.json [reps=40]

For every data set and both scenarios: the largest weight, the 99% quantile of the weights and the effective
number of the remaining records, (sum w)^2/sum w^2, divided by their number, over the people who can request
erasure; averages over the first replicates of run_main.py. The weights of the dead are one."""
import json, sys, numpy as np
import studies as st
from leaving import probabilities
from methods import storage, weigh, deviation
from ptc import noise_multiplier
from run_main import options

if __name__ == "__main__":
    o = options(sys.argv[2:], reps=40)
    z = noise_multiplier(1., 1e-6)
    D = {}
    for k in ("survey", "rand", "ppi", "albumin", "eicu"):
        s = st.LOAD[k]()
        D[k] = {}
        for rule, q in (("moderate", .05), ("strong", .15)):
            prob = probabilities(s, rule, q)
            D[k][rule] = {}
            for m in ("noisy counts", "finer noisy counts", "PTC"):
                a = storage(m, s)
                V = []
                for r in range(o["reps"]):
                    seed = (r, 7)
                    rng = np.random.default_rng(seed)
                    I = rng.integers(0, s.n, s.n)
                    stay = rng.random(s.n) >= prob[I]
                    J = I[stay]
                    w = weigh(m, a, I, stay, deviation(a, 1., z), seed, None)[0].w
                    w = w[s.R["alive"][J] > .5]
                    V.append((w.max(), np.quantile(w, .99), w.sum()**2/(w@w)/len(w)))
                D[k][rule][m] = dict(zip(("largest", "quantile", "effective"), np.mean(V, 0).tolist()))
                print(k, rule, m, np.round(np.mean(V, 0), 3), flush=True)
    json.dump(D, open(sys.argv[1], "w"), indent=1)
