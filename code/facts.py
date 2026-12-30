"""Facts about the data sets that the text and the tables quote.   usage: facts.py out.json     (uses the
results of the main comparison for the mean number of feature totals)"""
import sys, os, json, numpy as np
sys.path.insert(0, os.environ.get("CODE", os.path.dirname(os.path.abspath(__file__))))
import studies as st
from choice import Choice
from leaving import probabilities
from methods import storage
from ptc import noise_multiplier
D = {}
for k in sys.argv[2:] or st.LOAD:
    s = st.LOAD[k]()
    one = np.ones(s.n)
    a = storage("counts only", s)
    can = np.flatnonzero(a.cell >= 0)
    N = np.bincount(a.cell[can], minlength=a.ncell)
    o, t, alive = s.R["o"] > .5, s.R["t"] > .5, s.R["alive"] > .5
    C = Choice(s, (0, 77), s.n, noise_multiplier(1., 1e-6))
    C.best()
    Y = []
    for nm, f in zip(s.analyses, s.F):
        e, p = f(s.R, one)[:2]
        Y.append((nm, float(e), float(np.sqrt((p**2).mean()/s.n))))
    P = {f"{r} {q}": probabilities(s, r, q) for r, q in (("moderate", .05), ("strong", .15),
        ("strong and unstored", .15), ("unstored", .1))}
    D[k] = dict(n=s.n, cells=int(a.ncell), blocks=int(a.nblock), smallest=int(N[N > 0].min()),
        smallest_block=int(np.bincount(a.block[can]).min()), living=int(alive.sum()), other=len(C.recorded),
        columns=len(s.columns), names=[str(c) for c in C.recorded], in_cells=[str(c) for c in s.in_cells],
        results=Y, leave={r: dict(all=float(p.mean()), living=float(p[alive].mean()),
        both=float(p[o & t & alive].mean()), others=float(p[alive & ~(o & t)].mean()), largest=float(p.max()),
        with_reason=float(p[alive & (s.R["u"] > .5)].mean()),
        without_reason=float(p[alive & (s.R["u"] <= .5)].mean())) for r, p in P.items()},
        reason=float((s.R["u"][alive] > .5).mean()), one=int(C.info["PTC"][0]))
    print(k, {x: v for x, v in D[k].items() if x not in ("results", "names")}, flush=True)
json.dump(D, open(sys.argv[1], "w"), indent=1)
