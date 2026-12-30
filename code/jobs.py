"""Writes the list of all experiments in chunks.   usage: jobs.py results_folder [small|large [group ...]] >
jobs.txt      (default: everything)

small: survey, RAND and the two data sets from MIMIC-IV (up to 0.6 GB of memory per process); large: the ICU
benchmark (1 GB per process). groups: main, direct, checks, unplanned, absent, pilot, settings, waves,
reasons, risk, sensitivity, person, generated"""
import sys
R, SIZES, GROUPS = sys.argv[1], sys.argv[2:3] or ["small", "large"], sys.argv[3:] or ["main", "direct",
    "checks", "unplanned", "absent", "pilot", "settings", "waves", "reasons", "risk", "sensitivity", "person",
    "generated"]
J = []
ALL = (
    "covariate weights,exact counts,counts only,counts with severity classes,expected covariates,selected covariates,one total per result,planned results only,PTC")
RULES = ("counts only", "expected covariates", "selected covariates", "one total per result",
    "planned results only")
FEW = "counts only,expected covariates,PTC"
SCENARIOS = (("strong and unstored", .15), ("strong", .15), ("moderate", .05))
REASONS = ("random", "age and sex", "severity", "outcome", "treatment and outcome", "outcome and severity",
    "outcome and two covariates", "extremes", "unstored")
u = lambda r: r.replace(" ", "_")
SIZE = dict(survey=6366, rand=5638, ppi=17839, albumin=15881, eicu=116326)
CHUNK = dict(survey=50, rand=50, ppi=10, albumin=10, eicu=4)
MAIN = dict(survey=200, rand=200, ppi=200, albumin=200, eicu=48)
SIDE = dict(survey=100, rand=50, ppi=50, albumin=50, eicu=20)


def add(script, out, **a):
    J.append("\t".join([script, f"{R}/{out}.npz"]+[f"{k}={v}" for k, v in a.items()]))


def chunks(script, out, study, reps, start=0, chunk=0, **a):
    c = min(chunk or CHUNK[study], reps)
    for k in range(reps//c):
        add(script, f"{out}-{k}", study=study, reps=c, seed=start+k*c, **a)
VERSIONS = ("synthetic records", "synthetic records (free tree)", "synthetic records (star)",
    "artificial records")
for LARGE in (x == "large" for x in SIZES):
    STUDIES = ("eicu",) if LARGE else ("survey", "rand", "albumin", "ppi")
    for g in GROUPS:
        for s in STUDIES:
            small = s in ("survey", "rand")
            T = "run_totals.py"
            side = dict(rule="strong and unstored", share=.15, methods=FEW)
            # main comparison
            if g == "main":
                for rule, q in SCENARIOS:
                    chunks(T, f"main/{s}-{u(rule)}", s, MAIN[s], rule=rule, share=q, methods=ALL,
                        limits=",".join(["PTC:1.5/2/3" if small else "PTC:2"]+[f"{m}:2" for m in RULES]),
                        predicted=1, every=5 if not LARGE else 4, always=1 if small or LARGE else 2)
            # planned results that are computed once with noise
            if g == "direct":
                chunks("run_direct.py", f"direct/{s}", s, 48 if LARGE else 200,
                    chunk=8 if LARGE else 50 if small else 25)
            # check totals, least favourable reasons, interval of an existing method
            if g == "checks":
                for rule, q, x in (("unstored", .1, 1), ("random", .1, 1), ("strong", .1, 1),
                        ("unstored", .1, .5), ("unstored", .1, 1.5))[:5 if small else 3]:
                    chunks("run_strength.py", f"strength/{s}-{u(rule)}-{x}", s, 12 if LARGE else SIDE[s],
                        rule=rule, share=q, strength=x)
                if small:
                    add("run_worst.py", f"worst/{s}-0", study=s, reps=100)
                else:
                    # one result per chunk; the others follow from the stored totals
                    [add("run_worst.py", f"worst/{s}-{k}", study=s, reps=20 if LARGE else 40, first=j,
                        each=12) for k, j in enumerate([*range(4, 12)]+[*range(3)]*LARGE)]
                chunks("run_box.py", f"box/{s}", s, dict(survey=20, rand=20, ppi=4, albumin=4, eicu=2)[s],
                    chunk=10 if small else 2 if not LARGE else 1, rule="strong and unstored", share=.15,
                    first=1 if small else 4, each=2 if not LARGE else 4)
            # results that were not planned
            if g == "unplanned":
                chunks("run_unplanned.py", f"unplanned/{s}", s, SIDE[s], rule="strong and unstored",
                    share=.15, each=1 if small else 3 if not LARGE else 4)
            # results that contain the unexpected reason not planned, or the reason not recorded
            if g == "absent":
                chunks("run_absent.py", f"absent/{s}", s, SIDE[s], chunk=10 if s == "rand" else 0)
            # size and origin of the pilot sample
            if g == "pilot":
                for x in (250, 4000):
                    chunks(T, f"pilot/{s}-{x}", s, SIDE[s], rule="strong and unstored", share=.15,
                        methods="PTC", predicted=1, pilot=x)
                chunks(T, f"shift/{s}-1", s, SIDE[s], rule="strong and unstored", share=.15, methods="PTC",
                    predicted=1, shift=1)
            # privacy parameter, size of the data
            if g == "settings":
                for e in (.25, .5, 2, 4):
                    chunks(T, f"eps/{s}-{e}", s, SIDE[s], 10000, eps=e, **side)
                for f in (.1, .2, .4):
                    chunks(T, f"size/{s}-{f}", s, SIDE[s], 10000, size=int(f*SIZE[s]), **side)
                chunks(T, f"parts/{s}", s, SIDE[s], 10000, **side)
            # several rounds of erasures
            if g == "waves":
                chunks("run_waves.py", f"waves/{s}", s, SIDE[s])
            # single reasons, 10% of the living
            if g == "reasons":
                for r in REASONS:
                    chunks(T, f"reasons/{s}-{u(r)}", s, SIDE[s], 5000, rule=r, share=.1, methods=FEW,
                        limits="PTC:2", always=5)
                # whole hospitals request erasure
                if s == "eicu":
                    chunks(T, "reasons/eicu-groups", s, SIDE[s], 5000, rule="groups", share=.1, methods=FEW)
                # people who really left the experiment early
                if s == "rand":
                    chunks(T, "recorded/rand", s, 200, rule="recorded", share=0., methods=ALL, limits="PTC:2")
            # artificial person in the pilot sample
            if g == "person":
                add("run_person.py", f"person/{s}", study=s, seeds=dict(ppi=3, albumin=3, eicu=2).get(s, 4))
            # risk models and an observer of the stored totals
            if g == "risk":
                chunks("run_risk.py", f"risk/{s}", s, SIDE[s], rule="strong and unstored")
                chunks("run_risk.py", f"risk_random/{s}", s, SIDE[s], rule="random", share=.15)
                add("run_attack.py", f"attack/{s}", study=s)
            # penalty of the weights, weight of the recorded variables in the choice of the totals
            if g == "sensitivity":
                third = dict(rule="strong and unstored", share=.15)
                some = 1 if small else 3 if not LARGE else 4
                for f in (.1, .01):
                    chunks("run_unplanned.py", f"penalty_unplanned/{s}-{f}", s, SIDE[s], **third, general=.25,
                        each=some, penalty=f)
                    chunks("run_risk.py", f"penalty_risk/{s}-{f}", s, SIDE[s], **third, penalty=f)
                    chunks(T, f"penalty_planned/{s}-{f}", s, SIDE[s], **third, methods="PTC", penalty=f)
                for f in (.1,):
                    chunks("run_strength.py", f"penalty_strength/{s}-{f}", s, 12 if LARGE else SIDE[s],
                        rule="strong", share=.1, strength=1, penalty=f)
                chunks("run_unplanned.py", f"weight_unplanned/{s}", s, SIDE[s], **third, general=".1,.5",
                    each=some)
                for w in (.1, .5):
                    chunks(T, f"weight_planned/{s}-{w}", s, SIDE[s], **third, methods="PTC", predicted=1,
                        general=w)
            # records that are generated before the first erasure
            if g == "generated":
                chunks("run_main.py", f"generated/{s}-moderate", s, 200, chunk=50, rule="moderate", share=.05,
                    methods=",".join(VERSIONS))
                if s in ("ppi", "albumin", "eicu"):
                    chunks("run_main.py", f"generated_living/{s}-moderate", s, 200, chunk=25, rule="moderate",
                        share=.05, methods=",".join(v+" of the living" for v in VERSIONS))
                for c in (2, 3, 4, 6):
                    chunks("run_records.py", f"generated_classes/{s}-{c}", s, 200, chunk=50 if small else 20,
                        classes=c, eps=1)
print("\n".join(J))
