"""Risk models after erasure.  usage: run_risk.py out.npz study=survey rule=strong share=.15 [reps=20]
[seed=0] [penalty=1]

Half of the data set is the original data; the other half is a test sample from the same population without
erasures. Models: logistic regression and gradient boosting. The model of the remaining records is the result
of exact unlearning."""
import sys, time, numpy as np, lightgbm as lgb
import studies as st, analyses as an, methods
from leaving import probabilities
from methods import storage, weigh
from ptc import noise_multiplier
from run_main import options
from choice import Choice
from sklearn.metrics import roc_auc_score
MODELS = ("original cohort", "remaining records", "counts only", "counts with severity classes",
    "expected covariates", "PTC")
LAM = 1e-3
MEASURES = ("mean prediction minus rate", "same in the highest tenth", "Brier score", "area under the curve",
    "distance to the model of the original cohort")


def logit(z):
    return 1/(1+np.exp(-np.clip(z, -30, 30)))


if __name__ == "__main__":
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", rule="strong", share=.15, reps=20, seed=0, penalty=1.)
    methods.PENALTY = o["penalty"]
    s = st.LOAD[o["study"]]()
    z = noise_multiplier(1., 1e-6)
    prob = probabilities(s, o["rule"], o["share"])
    X = s.R["X"]
    y = s.R["frequent" if "frequent" in s.R else "y"]
    stores = {m: storage(m, s) for m in MODELS[2:5]}
    D = np.full((o["reps"], 2, len(MODELS), len(MEASURES)), np.nan)
    t0 = time.time()
    par = dict(objective="binary", num_leaves=15, learning_rate=.05, min_child_samples=100, verbose=-1,
        num_threads=1, seed=0)
    for r in range(o["reps"]):
        seed = (o["seed"]+r, 23)
        rng = np.random.default_rng(seed)
        P = rng.permutation(s.n)
        A, B = P[:s.n//2], P[s.n//2:]
        stay = rng.random(len(A)) >= prob[A]
        R = A[stay]
        stores["PTC"] = Choice(s, (o["seed"]+r, 77), len(A), z).best()
        V = {"original cohort": (A, np.ones(len(A))), "remaining records": (R, np.ones(len(R)))}
        for m, a in stores.items():
            V[m] = (R, weigh(m, a, A, stay, z*a.sensitivity, seed, None)[0].w)
        logistic = {m: logit(X[B]@an.logistic(X[I], y[I], w, LAM)[0]) for m, (I, w) in V.items()}
        boosting = {m: lgb.train(par, lgb.Dataset(X[I, 1:], y[I], weight=w), 150).predict(X[B, 1:]) for m,
            (I, w) in V.items()}
        for k, p in enumerate((logistic, boosting)):
            for i, m in enumerate(MODELS):
                q = p[m]
                top = q >= np.quantile(q, .9)
                D[r, k, i] = q.mean()-y[B].mean(), q[top].mean()-y[B][top].mean(), ((q-y[B])**2).mean(
                    ), roc_auc_score(y[B], q), np.sqrt(((q-p["original cohort"])**2).mean())
    np.savez(out, D=D, models=MODELS, measures=MEASURES, kinds=("logistic regression", "gradient boosting"),
        setting=str(o))
    print(f"{s.name} {o} rate {y.mean():.3f} ({time.time()-t0:.0f}s)")
    for k, lab in enumerate(("logistic regression", "gradient boosting")):
        for i, m in enumerate(MODELS):
            print(f"   {lab:20s} {m:20s}"+" ".join(f"{x:8.4f}" for x in D[:, k, i].mean(0)))
