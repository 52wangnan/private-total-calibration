"""Private synthetic records from a tree of two-way marginals (MST, McKenna, Miklau and Sheldon 2021).

A third of the budget goes to the one-way marginals, a third to the choice of the tree, a third to the two-way
marginals of the tree. The noisy marginals are turned into one distribution by the maximum-entropy fit of
Private-PGM (mirror descent with exact marginals on the tree), from which the records are drawn with rounding,
as in the reference implementation."""
import numpy as np
from numba import njit
from ptc import noise_multiplier
from scipy.optimize import minimize_scalar


def delta_of(rho, eps):
    """Smallest delta for which rho-zCDP implies (eps, delta)-differential privacy (Canonne, Kamath and
    Steinke 2020)."""

    def f(l):
        a = 1+np.exp(l)
        return (a-1)*(a*rho-eps)-np.log(a-1)+a*np.log1p(-1/a)

    return np.exp(minimize_scalar(f, bounds=(-5, 12), method="bounded", options=dict(xatol=1e-10)).fun)


def zcdp(eps, delta):
    """Largest zCDP budget that implies (eps, delta)-differential privacy."""
    lo, hi = 1e-9, 100.
    for _ in range(80):
        mid = np.sqrt(lo*hi)
        lo, hi = (mid, hi) if delta_of(mid, eps) <= delta else (lo, mid)
    return lo


@njit(cache=True)
def _marginals(T, par, chi, size, m):
    """Marginals of the tree distribution proportional to exp(sum of the edge potentials T). Edges are ordered
    from the root."""
    E, S = len(par), T.shape[1]
    up = np.ones((m, S))
    K = np.zeros((E, S, S))
    msg = np.zeros((E, S))
    one = np.zeros((m, S))
    two = np.zeros((E, S, S))
    for e in range(E-1, -1, -1):
        p, c = par[e], chi[e]
        top = -1e300
        for a in range(size[p]):
            for b in range(size[c]):
                top = max(top, T[e, a, b])
        best = 0.
        for a in range(size[p]):
            s = 0.
            for b in range(size[c]):
                K[e, a, b] = np.exp(T[e, a, b]-top)
                s += K[e, a, b]*up[c, b]
            msg[e, a] = s
            best = max(best, up[p, a]*s)
        for a in range(size[p]):
            up[p, a] *= msg[e, a]/best
    r = par[0]
    one[r, :size[r]] = up[r, :size[r]]/up[r, :size[r]].sum()
    for e in range(E):
        p, c = par[e], chi[e]
        for a in range(size[p]):
            q = one[p, a]/msg[e, a] if msg[e, a] > 0 else 0.
            for b in range(size[c]):
                v = q*K[e, a, b]*up[c, b]
                two[e, a, b] = v
                one[c, b] += v
    return one, two


@njit(cache=True)
def _loss(one, two, y1, y2, N, v1, v2):
    return ((N*one-y1)**2).sum()/(2*v1)+((N*two-y2)**2).sum()/(2*v2)


@njit(cache=True)
def _fit(y1, y2, par, chi, size, N, v1, v2, steps):
    E, S = y2.shape[0], y2.shape[1]
    m = len(size)
    T = np.zeros((E, S, S))
    one, two = _marginals(T, par, chi, size, m)
    f = _loss(one, two, y1, y2, N, v1, v2)
    a = 1./(N*N/min(v1, v2))
    g = np.zeros((E, S, S))
    r = par[0]
    for it in range(steps):
        for e in range(E):
            p, c = par[e], chi[e]
            for i in range(size[p]):
                for j in range(size[c]):
                    g[e, i, j] = (N*(N*two[e, i, j]-y2[e, i, j])/v2+N*(N*one[c, j]-y1[c, j])/v1
                        +(N*(N*one[r, i]-y1[r, i])/v1 if e == 0 else 0.))
        a *= 2.
        ok = False
        for _ in range(40):
            T2 = T-a*g
            o2, t2 = _marginals(T2, par, chi, size, m)
            f2 = _loss(o2, t2, y1, y2, N, v1, v2)
            if f-f2 >= .5*(g*(two-t2)).sum():
                ok = True
                break
            a /= 2.
        if not ok:
            break
        gain = f-f2
        T, one, two, f = T2, o2, t2, f2
        if it > 50 and gain < 1e-7*max(1., f):
            break
    return one, two, f, it


def _allocate(n, p, rng):
    """n labels with shares p: whole parts are fixed, the remaining units are drawn at random."""
    q = n*p
    k = np.floor(q+1e-9).astype(int)
    rest = n-k.sum()
    if rest > 0:
        w = np.maximum(q-k, 0)+1e-12
        k[rng.choice(len(p), rest, replace=False, p=w/w.sum())] += 1
    return rng.permutation(np.repeat(np.arange(len(p)), k))


def synthetic(Z, sizes, eps, delta, rng, must=(), steps=6000):
    """Z: n by m array of class numbers, sizes: number of classes per column (public), must: edges that are
    always measured."""
    n, m = Z.shape
    sizes = np.asarray(sizes)
    rho = zcdp(eps, delta)
    s1 = np.sqrt(m/(2*rho/3))
    S = sizes.max()
    y1 = np.zeros((m, S))
    for j in range(m):
        y1[j, :sizes[j]] = np.bincount(Z[:, j], minlength=sizes[j])+rng.normal(size=sizes[j])*s1
    N = max((y1.sum(1)/sizes).sum()/(1/sizes).sum(), 1.)
    one = [np.maximum(y1[j, :sizes[j]], 1e-3*N/sizes[j]) for j in range(m)]
    one = [o/o.sum()*N for o in one]
    off = np.r_[0, np.cumsum(sizes)]
    H = np.zeros((n, off[-1]), np.float32)
    H[np.arange(n)[:, None], Z+off[:-1]] = 1
    C = (H.T@H).astype(float)
    W = np.zeros((m, m))
    for a in range(m):
        for b in range(a+1, m):
            W[a, b] = np.abs(C[off[a]:off[a+1], off[b]:off[b+1]]-np.outer(one[a], one[b])/N).sum()
    comp = list(range(m))
    edges = []

    def join(a, b):
        x, y = comp[a], comp[b]
        for i in range(m):
            if comp[i] == y:
                comp[i] = x
        edges.append((a, b))

    for a, b in must:
        join(a, b)
    # exponential mechanism, sensitivity 1
    k = m-1-len(edges)
    step = np.sqrt(8*(rho/3)/max(k, 1))
    for _ in range(k):
        ok = [(a, b) for a in range(m) for b in range(a+1, m) if comp[a] != comp[b]]
        v = np.array([W[a, b] for a, b in ok])
        join(*ok[int(np.argmax(step*v/2+rng.gumbel(size=len(v))))])
    s2 = np.sqrt((m-1)/(2*rho/3))
    order, seen = [], {edges[0][0]}
    todo = list(edges)
    # edges from the root outwards
    while todo:
        for e in todo:
            if (e[0] in seen) != (e[1] in seen):
                p, c = e if e[0] in seen else e[::-1]
                order.append((p, c))
                seen.add(c)
                todo.remove(e)
                break
    y2 = np.zeros((m-1, S, S))
    for i, (p, c) in enumerate(order):
        y2[i, :sizes[p], :sizes[c]] = (C[off[p]:off[p+1], off[c]:off[c+1]]
            +rng.normal(size=(sizes[p], sizes[c]))*s2)
    par, chi = np.array(order).T
    o, t, _, it = _fit(y1, y2, par, chi, sizes, N, s1**2, s2**2, steps)
    N0 = int(round(N))
    out = np.zeros((N0, m), int)
    r = par[0]
    out[:, r] = _allocate(N0, o[r, :sizes[r]]/o[r, :sizes[r]].sum(), rng)
    for i in range(m-1):
        for a in range(sizes[par[i]]):
            k = np.flatnonzero(out[:, par[i]] == a)
            if len(k):
                q = np.maximum(t[i, a, :sizes[chi[i]]], 0)+1e-12*o[chi[i], :sizes[chi[i]]]+1e-300
                out[k, chi[i]] = _allocate(len(k), q/q.sum(), rng)
    synthetic.steps = it
    return out


def star(Z, sizes, root, eps, delta, rng, steps=6000):
    """Synthetic records for analyses of a treatment and an outcome: the columns root=(t, y) form one
    variable, and its two-way table with every other column is measured with the whole budget; nothing is
    spent on the choice of a tree."""
    sizes = np.asarray(sizes)
    t, y = root
    rest = [j for j in range(len(sizes)) if j not in root]
    C = sizes[t]*sizes[y]
    m = len(rest)
    r = Z[:, t]*sizes[y]+Z[:, y]
    s2 = np.sqrt(m)*noise_multiplier(eps, delta)
    S = max(C, sizes[rest].max())
    y2 = np.zeros((m, S, S))
    N = V = 0.
    for i, j in enumerate(rest):
        y2[i, :C, :sizes[j]] = (np.bincount(r*sizes[j]+Z[:, j], minlength=C*sizes[j]).reshape(C, sizes[j])
            +rng.normal(size=(C, sizes[j]))*s2)
        N += y2[i].sum()/(C*sizes[j])
        V += 1/(C*sizes[j])
    N = max(N/V, 1.)
    o, p, _, _ = _fit(np.zeros((m+1, S)), y2, np.zeros(m, int), np.arange(1, m+1), np.r_[C, sizes[rest]], N,
        1e14, s2**2, steps)
    N0 = int(round(N))
    out = np.zeros((N0, len(sizes)), int)
    r = _allocate(N0, o[0, :C]/o[0, :C].sum(), rng)
    out[:, t], out[:, y] = r//sizes[y], r % sizes[y]
    for i, j in enumerate(rest):
        for a in range(C):
            k = np.flatnonzero(r == a)
            if len(k):
                q = np.maximum(p[i, a, :sizes[j]], 0)+1e-300
                out[k, j] = _allocate(len(k), q/q.sum(), rng)
    return out
