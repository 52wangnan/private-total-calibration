"""Error predicted by the theory, without simulation.  usage: predict.py out.json study [study ...]

The data set is the population. For a rule of erasure the limit of the weights solves the calibration with
expected totals, the limit of an analysis is its value under these weights with the correction term added, and
the variance follows from the expansion of the estimate: sampling of the original data, erasure, noise of the
totals, and the product of this noise with the sampling error of the coefficients, which matters in small
blocks only."""
import sys, json, os, numpy as np
import studies as st
from leaving import probabilities
from ptc import noise_multiplier
from methods import storage, deviation


def newton(A, b, pen, l, s=1.):
    """min over l of sum(s exp(A l)) - l'b + l'diag(pen)l/2, a convex problem."""

    def value(m):
        return (s*np.exp(np.minimum(A@m, 30))).sum()-m@b+.5*(pen*m*m).sum()

    f = value(l)
    for _ in range(100):
        w = s*np.exp(np.minimum(A@l, 30))
        g = A.T@w-b+pen*l
        H = (A*w[:, None]).T@A
        H.flat[::len(l)+1] += pen+1e-9
        p = np.linalg.solve(H, g)
        dec = g@p
        if dec < 1e-10*max(1., abs(f)):
            break
        a = 1.
        while a > 1e-8:
            v = value(l-a*p)
            if v <= f-1e-4*a*dec:
                break
            a /= 2
        l, f = l-a*p, v
    return l


def limit_weights(a, stay, tau):
    """Weights in large data and, block by block, the records, their features, the second moments (with the
    odds) and the places of the covariates."""
    w = np.ones(len(stay))
    B = []
    for b in range(a.nblock):
        i = np.flatnonzero(a.block == b)
        if len(i) == 0:
            continue
        c = np.unique(a.cell[i])
        A = np.concatenate([(a.cell[i][:, None] == c[None, :])*1., a.G[i]], 1)
        goal = A.T@(1-stay[i])
        goal[:len(c)] = np.maximum(goal[:len(c)], 1e-6)
        l = np.zeros(A.shape[1])
        l[:len(c)] = np.log(goal[:len(c)]/np.maximum(A[:, :len(c)].T@stay[i], 1e-9))
        P = np.r_[np.zeros(len(c)), np.ones(a.G.shape[1])]
        l = newton(A, goal, P*max(tau, 1e-6), l, stay[i])
        v = np.exp(np.minimum(A@l, 30))
        w[i] = 1+v
        B.append((i, A, (A*(stay[i]*v)[:, None]).T@A, P))
    return w, B


def inverse(H):
    return np.linalg.pinv(H, rcond=1e-9, hermitian=True)


def predict(s, prob, stores, eps=1., n=None, delta=1e-6):
    """stores: {method: Storage, or None for the remaining records}. For every method and analysis: deviation
    from the original result (root mean square) and bias, both in standard errors of the original result, root
    mean squared error relative to the original data, and the part of the variance that comes from the
    noise."""
    N = s.n
    n = n or N
    z = noise_multiplier(eps, delta)
    stay = 1-prob
    one = np.ones(N)
    base = [f(s.R, one)[:2] for f in s.F]
    truth = np.array([b[0] for b in base])
    v0 = np.array([(b[1]**2).mean()/n for b in base])
    out = {}
    for m, a in stores.items():
        # tau: ridge penalty for a population of N people that stand for n
        sg = 0. if a is None else deviation(a, z)
        tau = sg*sg*N/n
        w, B = (one, []) if a is None else limit_weights(a, stay, tau)
        v = stay*w
        bias, var, noise, apart = [], [], [], []
        inv = [inverse(H+np.diag(tau*P)) for _, _, H, P in B]
        inv0 = [inverse(H) for _, _, H, _ in B]
        for j, f in enumerate(s.F):
            e, psi = f(s.R, v)[:2]
            if a is None:
                bias.append(e-truth[j])
                var.append((stay*psi*psi).sum()/stay.sum()**2*N/n)
                noise.append(0.)
                u = psi/stay.mean()
                y = base[j][1]
                apart.append(((stay*(u-y)**2+prob*y*y).mean()-(stay*u-y).mean()**2)/n)
                continue
            fitted = np.zeros(N)
            a2 = shift = 0.
            for (i, A, H, P), I1, I0 in zip(B, inv, inv0):
                # as in ptc.complete
                y = psi[i]
                u = v[i]*y
                h = A.T@u
                total = u@y-u.sum()**2/v[i].sum()
                left = v[i]@(y-A@(I0@h))**2
                Q = inverse(H+np.diag(tau*P*min(max(left/total, 0.), 1.) if total > 0 else 0*P))
                b = Q@h
                c = I1@(h+tau*P*b)
                fitted[i] = A@c
                shift += b@(A.sum(0)-A.T@v[i])
                K = I1@(np.eye(len(P))+tau*P[:, None]*Q)
                a2 += c@c+np.trace(K@((A*(stay[i]*(w[i]*(y-fitted[i]))**2)[:, None]).T@A)@K.T)*N/n
            # apart: variance of the difference to the original result without the noise
            r = psi-fitted
            x2 = (stay*w*w*r*r+2*stay*w*r*fitted+fitted*fitted).mean()
            x1 = (stay*w*r+fitted).mean()
            bias.append(e+shift/N-truth[j])
            var.append((x2-x1**2)/n)
            noise.append(sg*sg*a2/n**2)
            d = fitted-base[j][1]
            apart.append(((stay*(w*r+d)**2+prob*d*d).mean()-(stay*w*r+d).mean()**2)/n)
        bias, var, noise, apart = map(np.array, (bias, var, noise, apart))
        out[m] = dict(rel=np.sqrt((bias**2+var+noise)/v0).tolist(),
            deviation=np.sqrt(np.maximum(bias**2+apart+noise, 0)/v0).tolist(),
            bias=(bias/np.sqrt(v0)).tolist(), noise=(noise/v0).tolist(), var=(var/v0).tolist())
    return out


def gm(x):
    return float(np.exp(np.log(np.asarray(x)).mean()))
SHARE = {"moderate": .05, "strong": .15, **{r: .1 for r in ("random", "age and sex", "severity", "outcome",
    "treatment and outcome", "outcome and severity", "outcome and two covariates", "extremes", "unstored")}}
if __name__ == "__main__":
    out, names = sys.argv[1], sys.argv[2:]
    D = {}
    M = ("covariate weights", "exact counts", "counts only", "counts with severity classes",
        "published tables", "single totals", "expected covariates", "expected covariates without noise")
    for name in names:
        s = st.LOAD[name]()
        A = {"remaining records": None, **{m: storage(m, s) for m in M}}
        D[name] = dict(names=list(s.analyses), kinds=s.kinds.tolist(), rules={})
        # recorded: the people who left the experiment early
        for rule, q in {**SHARE, **({"recorded": 0.} if name == "rand" else {})}.items():
            P = D[name]["rules"][rule] = predict(s, probabilities(s, rule, q), A)
            print(f"{s.name:14s} {rule:27s}"
                +" | ".join(
                f"{m} {gm(np.array(P[m]['rel'])[s.kinds == 'planned']):.2f} {gm(np.array(P[m]['rel'])[s.kinds == 'unplanned']):.2f}" for m in A))
    json.dump(D, open(out, "w"))
