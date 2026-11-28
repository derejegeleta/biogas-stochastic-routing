"""Two-stage stochastic capacitated routing solved as a MIP with SciPy/HiGHS.

Stage 1 (here-and-now): choose routes x[i,j,k] (vehicle k travels i->j).
Stage 2 (recourse, per scenario s): demand d_s is revealed; load above vehicle
capacity Q on a route is served by an emergency delivery at `penalty` per unit:
    short[s,k] >= sum_i d[s,i] * visit[i,k] - Q
Objective:  min  sum dist*x  +  sum_s p_s * penalty * sum_k short[s,k]
Subtours are removed with Miller-Tucker-Zemlin constraints.
"""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

def solve(inst, demand_scen=None, prob=None, penalty=6.0, time_limit=90):
    n = len(inst["mean_d"]); K = inst["K"]; Q = inst["Q"]; D = inst["dist"]
    S_d = inst["scen"] if demand_scen is None else demand_scen
    p = inst["prob"] if prob is None else prob
    S = len(S_d); N = n + 1
    ix, c = {}, []
    for k in range(K):
        for i in range(N):
            for j in range(N):
                if i != j:
                    ix[("x", i, j, k)] = len(ix); c.append(D[i, j])
    for s in range(S):
        for k in range(K):
            ix[("sh", s, k)] = len(ix); c.append(p[s] * penalty)
    for k in range(K):
        for i in range(1, N):
            ix[("u", i, k)] = len(ix); c.append(0.0)
    nv = len(ix); c = np.array(c)
    integ = np.zeros(nv); lb = np.zeros(nv); ub = np.full(nv, np.inf)
    for key, v in ix.items():
        if key[0] == "x": integ[v] = 1; ub[v] = 1
        if key[0] == "u": lb[v] = 1; ub[v] = n
    rows, lo, hi = [], [], []
    def add(co, l, h): rows.append(co); lo.append(l); hi.append(h)
    inflow = lambda i, k: [ix[("x", j, i, k)] for j in range(N) if j != i]
    for i in range(1, N):                                   # visit each village once
        add({v: 1.0 for k in range(K) for v in inflow(i, k)}, 1, 1)
    for k in range(K):
        for i in range(1, N):                               # flow conservation
            co = {v: 1.0 for v in inflow(i, k)}
            for j in range(N):
                if j != i: co[ix[("x", i, j, k)]] = -1.0
            add(co, 0, 0)
        add({ix[("x", 0, j, k)]: 1.0 for j in range(1, N)}, 0, 1)
        for i in range(1, N):                               # MTZ
            for j in range(1, N):
                if i != j:
                    add({ix[("u", i, k)]: 1, ix[("u", j, k)]: -1, ix[("x", i, j, k)]: n}, -np.inf, n - 1)
    for s in range(S):                                      # recourse definition
        for k in range(K):
            co = {ix[("sh", s, k)]: -1.0}
            for i in range(1, N):
                for v in inflow(i, k): co[v] = co.get(v, 0) + S_d[s, i - 1]
            add(co, -np.inf, Q)
    A = lil_matrix((len(rows), nv))
    for r, co in enumerate(rows):
        for v, a in co.items(): A[r, v] = a
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=integ,
               bounds=Bounds(lb, ub), options=dict(time_limit=time_limit))
    if res.x is None: raise RuntimeError(res.message)
    x = res.x; routes = []
    for k in range(K):
        nxt = {i: j for i in range(N) for j in range(N)
               if i != j and x[ix[("x", i, j, k)]] > .5}
        r, cur = [0], nxt.get(0)
        while cur not in (None, 0): r.append(cur); cur = nxt.get(cur)
        if len(r) > 1: routes.append(r)
    return routes, res.fun

def evaluate(inst, routes, scen, penalty=6.0):
    """Expected total cost of FIXED routes on demand scenarios."""
    D = inst["dist"]; Q = inst["Q"]
    travel = sum(D[r[a], r[(a + 1) % len(r)]] for r in routes for a in range(len(r)))
    short = np.mean([sum(max(0, scen[s, [i - 1 for i in r[1:]]].sum() - Q) for r in routes)
                     for s in range(len(scen))])
    return travel + penalty * short, travel, short
