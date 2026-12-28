"""Predicted errors if the cells are divided by classes of both covariates on which erasure can depend.
usage: predict_cells.py out.json study

The finer cells carry classes of the severity only. Here every one of them is also divided at the quartiles of
the second covariate. For comparison the blocks with their subgroup are divided into fewer classes, whose
limits are quantiles of the people who can request erasure: a classes of the severity times b classes of the
second covariate. In the ICU benchmark the twelve classes of the predicted risk are kept."""
import sys, json, numpy as np
import studies as st
from leaving import probabilities
from methods import storage
from predict import predict, gm, SHARE
FEWER = ((2, 2), (2, 3), (3, 2), (3, 3), (4, 2))


def classes(x, can, q):
    return np.digitize(x, np.unique(np.quantile(x[can], np.arange(1, q)/q)), right=True)


def divided(fine, old, can):
    """Storage of counts for the cells old, which are numbered again."""
    cell = np.full(len(old), -1)
    U, cell[can] = np.unique(old[can], return_inverse=True)
    return fine._replace(cell=cell, ncell=len(U), block=cell.copy(), nblock=len(U)), np.bincount(cell[can])


def versions(s, name):
    """The finer cells divided by four classes of the second covariate, with the numbers of people in these
    cells, and the cells with fewer classes."""
    fine = storage("finer noisy counts", s)
    can = s.R["alive"] > .5
    x = s.second
    both, size = divided(fine, s.fine*4+classes(x, can, 4), can)
    base = s.cell if s.ncell > s.nblock else s.table_cell
    A = {}
    for a, b in FEWER if name != "eicu" else ((12, 2), (12, 3)):
        A[f"{a}x{b}"] = divided(fine, (s.fine if name == "eicu" else base*20+classes(s.severity, can, a))*20
            +classes(x, can, b), can)[0]
    return both, size, A


if __name__ == "__main__":
    out, name = sys.argv[1:]
    s = st.LOAD[name]()
    fine, ptc = storage("finer noisy counts", s), storage("PTC", s)
    both, size, A = versions(s, name)
    D = dict(study=s.name, cells=both.ncell, smallest=int(size.min()), small=int((size < 20).sum()),
        kinds=s.kinds.tolist(), rules={}, fewer={})
    print(s.name, {k: D[k] for k in ("cells", "smallest", "small")}, flush=True)
    for rule in ("strong", "outcome and two covariates"):
        P = D["rules"][rule] = predict(s, probabilities(s, rule, SHARE[rule]),
            {"finer noisy counts": fine, "cells of both covariates": both, "PTC": ptc})
        print(f"   {rule:27s}"
            +" | ".join(
            f"{m} planned {gm(np.array(P[m]['rel'])[s.kinds == 'planned']):.3f} unplanned {gm(np.array(P[m]['rel'])[s.kinds == 'unplanned']):.3f} largest {max(P[m]['rel']):.2f}" for m in P), flush=True)
    P = predict(s, probabilities(s, rule, SHARE[rule]), A)
    D["fewer"] = {m: dict(cells=A[m].ncell, average=gm(P[m]["rel"]), largest=max(P[m]["rel"])) for m in A}
    print("   fewer classes:", " | ".join(f"{m} ({v['cells']}) {v['average']:.3f} largest {v['largest']:.2f}"
        for m, v in D["fewer"].items()))
    json.dump(D, open(out, "w"))
