"""Predicted errors over grids of the privacy parameter, the strength of the selection, the share of erased
people, the size of the original data and the number of stored covariates, and over the plane of share and
strength.  usage: predict_sweeps.py out.json study"""
import sys, json, numpy as np
import studies as st
from leaving import probabilities
from methods import storage
from predict import predict
GRID = dict(eps=(.25, .5, 1, 2, 4), strength=(0, .25, .5, .75, 1, 1.25, 1.5),
    share=(.01, .02, .05, .1, .15, .2, .25, .3), size=(.1, .2, .4, .7, 1.),
    stored=(0, 1, 2, 3, 4, 6, 8, 11, 14))
M = ("noisy counts", "finer noisy counts", "PTC")
PLANE = dict(share=(.001, .003, .01, .02, .03, .05, .07, .1, .15, .2, .3),
    strength=(0, .1, .2, .3, .4, .5, .75, 1, 1.25, 1.5))
if __name__ == "__main__":
    out, name = sys.argv[1:3]
    s = st.LOAD[name]()
    pack = lambda P: {m: {k: v for k, v in P[m].items() if k in ("rel", "bias", "deviation")} for m in P}
    D = dict(kinds=s.kinds.tolist(), names=list(s.analyses), grid={}, plane=[])
    stores = lambda: {"remaining records": None, **{m: storage(m, s) for m in M}}
    for v, xs in GRID.items():
        D["grid"][v] = []
        for x in xs:
            if v == "stored" and x > s.C.shape[1]:
                continue
            a = dict(eps=1., n=None)
            share, strength = .15, 1.
            s.G = st.unit(s.C[:, :2])
            if v == "eps":
                a["eps"] = x
            elif v == "size":
                a["n"] = int(x*s.n)
            elif v == "share":
                share = x
            elif v == "strength":
                strength = x
            else:
                s.G = st.unit(s.C[:, :x])
            D["grid"][v].append(
                dict(x=x, **pack(predict(s, probabilities(s, "strong", share, strength), stores(), **a))))
    s.G = st.unit(s.C[:, :2])
    A = stores()
    for q in PLANE["share"]:
        for g in PLANE["strength"]:
            D["plane"].append(dict(share=q, strength=g, **pack(
                predict(s, probabilities(s, "strong", q, g), A))))
    # ten times the noise, which hides groups of ten people
    D["ten"] = {r: pack(predict(s, probabilities(s, r, q, 1.),
        {"remaining records": None, "PTC": A["PTC"]._replace(sensitivity=10*A["PTC"].sensitivity)})) for r,
        q in (("moderate", .05), ("strong", .15))}
    json.dump(D, open(out, "w"))
    G = lambda r, k: float(np.exp(np.log(np.array(r)[s.kinds == k]).mean()))
    print(name,
        {v: [(d["x"], round(G(d["PTC"]["rel"], "planned"), 2), round(G(d["PTC"]["rel"], "unplanned"), 2))
        for d in D["grid"][v]] for v in GRID})
