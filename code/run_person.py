"""How much does the choice of the totals depend on its settings?   usage: run_person.py out.npz study=survey
seeds=4 [factors=0,2,3,4,6] [assumed=0.05/2,0.2/2,0.1/1.5,0.1/3]

V: criterion of PTC for the whole data set for every factor by which the contributions of the artificial
person exceed those of a random person of the pilot sample (0: nobody is added). A: the same criterion (for a
share of 10% and the factor L=2) if the features are chosen for another expected share of erased records or
another factor L (share/L)."""
import sys, numpy as np
import studies as st, choice
from ptc import noise_multiplier
from run_main import options, DELTA
if __name__ == "__main__":
    out = sys.argv[1]
    o = options(sys.argv[2:], study="survey", seeds=4, factors="0,2,3,4,6",
        assumed="0.05/2,0.2/2,0.1/1.5,0.1/3")
    s = st.LOAD[o["study"]]()
    z = noise_multiplier(1., DELTA)
    F0 = choice.influence(s, np.arange(s.n))
    solve = choice.ellipsoid
    fac = [float(x) for x in o["factors"].split(",")]
    assumed = [tuple(float(v) for v in x.split("/")) for x in o["assumed"].split(",")]
    V = np.zeros((o["seeds"], len(fac)))
    A = np.zeros((o["seeds"], len(assumed)))
    value = lambda C: np.sqrt((choice.bounds(C.best(), F0, s.n, z*2**.5)[0]**2).mean())
    for r in range(o["seeds"]):
        for i, (share, L) in enumerate(assumed):
            A[r, i] = value(choice.Choice(s, (r, 77), s.n, z, share=share, L=L))
        C = choice.Choice(s, (r, 77), s.n, z)
        for i, f in enumerate(fac):
            choice.ellipsoid = lambda y, c, k, lam: solve(y, c, k, lam, f)
            V[r, i] = value(C)
        choice.ellipsoid = solve
    np.savez(out, V=V, factors=fac, A=A, assumed=np.array(assumed), setting=str(o))
    print(o["study"], dict(zip(fac, V.mean(0).round(3))), dict(zip(assumed, A.mean(0).round(3))))
