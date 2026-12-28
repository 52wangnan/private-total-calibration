"""Writes the list of experiment chunks, the most important ones first.  usage: jobs.py results_folder >
jobs.txt"""
import sys
R = sys.argv[1]
STUDIES = ("survey", "rand", "ppi", "albumin", "eicu")
SHARE = dict(moderate=.05, strong=.15)
J = []
FAST = "noisy counts,finer noisy counts,PTC"
MAIN = (
    "covariate weights,exact counts,noisy counts,finer noisy counts,published tables,single totals,PTC,PTC without noise,synthetic records")
PARTS = FAST+",PTC without penalty,PTC without misfit term"
EXTRA = (
    "synthetic records (free tree),synthetic records (star),artificial records,noisy counts (Laplace),finer noisy counts (Laplace),PTC (Laplace)")
LIVING = ",".join(m+" of the living" for m in ("synthetic records", "synthetic records (free tree)",
    "synthetic records (star)", "artificial records"))


def add(script, out, **a):
    J.append("\t".join([script, f"{R}/{out}.npz"]+[f"{k}={v}" for k, v in a.items()]))


def main(out, study, rule, share, reps, chunk=50, start=0, **a):
    for k in range(reps//chunk):
        add("run_main.py", f"{out}-{k}", study=study, rule=rule, share=share, reps=chunk, seed=start+k*chunk,
            **a)
REASONS = ("random", "age and sex", "severity", "outcome", "treatment and outcome", "outcome and severity",
    "outcome and two covariates", "extremes", "unstored")
u = lambda r: r.replace(" ", "_")
for s in STUDIES:
    add("run_attack.py", f"attack/{s}", study=s)
# main comparison
for s in STUDIES:
    for rule, q in SHARE.items():
        main(f"main/{s}-{rule}", s, rule, q, 500, methods=MAIN)
# people who really left the experiment early
main("recorded/rand", "rand", "recorded", 0., 500, methods=MAIN+",synthetic records (star)")
# reasons for erasure, 10% of the living
for s in STUDIES:
    for r in REASONS:
        main(f"reasons/{s}-{u(r)}", s, r, .1, 200, start=5000, methods=FAST)
# whole hospitals request erasure
main("reasons/eicu-groups", "eicu", "groups", .1, 200, start=5000, methods=FAST)
# histograms of all variables for two of the reasons, the same original data
for s in STUDIES:
    for r in ("unstored", "outcome and two covariates"):
        main(f"histograms/{s}-{u(r)}", s, r, .1, 200, start=5000, methods="single totals")
# test of the weights, and check totals added to the weights
for r in ("unstored", "random", "strong"):
    for s in STUDIES:
        for k in range(5):
            add("run_check.py", f"check/{s}-{r}-{k}", study=s, rule=r, share=.15 if r == "strong" else .1,
                reps=100, seed=100*k)
# longer run for the level of the two tests
for k in range(5):
    add("run_check.py", f"check_long/survey-random-{k}", study="survey", rule="random", share=.1, reps=1000,
        seed=1000*(k+1))
# the same if erasure depends more weakly on the unstored variable
for x in (.1, .2, .3, .5, .7):
    for s in STUDIES:
        for k in range(5):
            add("run_check.py", f"weaker/{s}-{x}-{k}", study=s, rule="unstored", share=.1, strength=x,
                reps=100, seed=100*k)
# rounds
for s in STUDIES:
    small = s in ("survey", "rand")
    # every round has the same reasons
    for r in ("strong", "moderate"):
        for k in range(4):
            add("run_waves.py", f"waves_each/{s}-{r}-{k}", study=s, rule=r, step=.03, each=1, every=2,
                reps=50 if small else 25, seed=(50 if small else 25)*k)
    # weights with the true probabilities
    for k in range(4):
        add("run_waves.py", f"waves_true/{s}-strong-{k}", study=s, rule="strong", step=.03, each=1, every=2,
            true=1, reps=50 if small else 25, seed=(50 if small else 25)*k)
    # all erasures so far follow the rule
    for k in range(4):
        add("run_waves.py", f"waves/{s}-strong-{k}", study=s, rule="strong", step=.03, each=0, every=1,
            reps=50, seed=50*k)
# sweeps, as a check of the predictions; the same seeds in all of them
for s in STUDIES:
    n = dict(survey=6366, rand=5638, ppi=17839, albumin=15881, eicu=116326)[s]
    reps = 200 if s in ("survey", "rand") else 100
    main(f"standard/{s}-all", s, "strong", .15, reps, start=10000, methods=PARTS)
    for e in (.25, .5, 2, 4):
        main(f"eps/{s}-{e}", s, "strong", .15, reps, start=10000, eps=e, methods=PARTS)
    for g in (0, .5, 1.5):
        main(f"strength/{s}-{g}", s, "strong", .15, reps, start=10000, strength=g, methods=FAST)
    for f in (.1, .2, .4):
        main(f"size/{s}-{f}", s, "strong", .15, reps, start=10000, size=int(f*n), methods=FAST)
    for d in dict(survey=(1, 4), rand=(1, 4, 7), ppi=(1, 4, 14), albumin=(1, 4, 14), eicu=(1, 4))[s]:
        main(f"stored/{s}-{d}", s, "strong", .15, reps, start=10000, stored=d, methods=FAST)
# risk models
for s in STUDIES:
    for k in range(5):
        add("run_risk.py", f"risk/{s}-{k}", study=s, rule="strong", share=.15, reps=20, seed=20*k)
# further versions of synthetic records, artificial records, Laplace noise
for s in STUDIES:
    for rule, q in SHARE.items():
        main(f"extra/{s}-{rule}", s, rule, q, 200, methods=EXTRA)
# records of the living only, joined with the real records of the dead; they do not depend on who requests
# erasure
for s in ("ppi", "albumin", "eicu"):
    main(f"living/{s}-moderate", s, "moderate", .05, 200, chunk=25, methods=LIVING)
# the same with fewer classes of the variables, and with little noise
for s in STUDIES:
    chunk = 50 if s in ("survey", "rand") else 20
    for c in (2, 3, 4, 6):
        for k in range(200//chunk):
            add("run_records.py", f"classes/{s}-{c}-{k}", study=s, classes=c, eps=1, reps=chunk, seed=k*chunk)
    for k in range(100//chunk):
        add("run_records.py", f"classes/{s}-eps50-{k}", study=s, classes=0, eps=50, reps=chunk, seed=k*chunk)
# cells that are divided by classes of both covariates
for s in STUDIES:
    for k in range(4):
        add("run_both.py", f"both/{s}-outcome_and_two_covariates-{k}", study=s, reps=50, seed=5000+50*k)
# risk models after random erasure
for s in STUDIES:
    for k in range(5):
        add("run_risk.py", f"risk_random/{s}-{k}", study=s, rule="random", share=.15, reps=20, seed=20*k)
print("\n".join(J))
