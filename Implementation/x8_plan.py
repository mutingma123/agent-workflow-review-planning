"""Estimation and planning for block X8 from training traces only.

Parameters estimated on the training instances:

  p[i, m]      share of instances in which model m releases a wrong output
               at node i when its inputs are correct
  q[k, m, m']  share of counterfactual reruns in which child i of handoff
               k = (j, i) on model m' turned from correct to wrong when fed
               model m's erroneous output of node j, pooled over the
               handoffs of one role pair; "pair" keeps the 4 x 4 matrix of
               model pairs and "same/diff" pools it into same-model and
               cross-model rates (the paper's structure)
  c[i, m]      mean compute seconds of model m on the role of node i
  h[i]         review minutes: the words a reviewer reads to check output i
               (its correct inputs, the document it cites and the output) at
               238 words per minute
  delta        1: a scheduled review replaces the output by the correct one

A planning scenario is one training instance: its own-error indicators
xi[s, i, m] are the recorded gold-input outcomes, and each handoff passes an
error when a uniform draw U[s, k] falls below q[k, m, m']. The program is the
paper's two-stage program with a pass probability for each handoff.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x8_tasks as xt  # noqa: E402

import gurobipy as gp  # noqa: E402
from gurobipy import GRB  # noqa: E402

RUNS = HERE.parent / "runs" / "X8"
WPM = 238.0
NODE_IX = {nd: i for i, nd in enumerate(xt.NODES)}
ARCS = [(NODE_IX[p], NODE_IX[c]) for (p, c) in xt.arcs()]
ROLEPAIR = [f"{xt.ROLE[p]}>{xt.ROLE[c]}" for (p, c) in xt.arcs()]


def load(seeds, folder=None):
    folder = Path(folder or RUNS / "instances")
    out = []
    for s in seeds:
        f = folder / f"inst_{s:04d}.json"
        if f.exists():
            out.append(json.loads(f.read_text()))
    return out


@dataclass
class Model:
    """Estimated parameters of the X8 workflow."""
    models: list
    p: np.ndarray                  # (n, M)
    c: np.ndarray                  # (n, M)
    h: np.ndarray                  # (n,)
    q_pair: np.ndarray             # (nA, M, M)
    q_sd: np.ndarray               # (nA, M, M) with same/diff structure per role pair
    counts: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(xt.NODES)

    @property
    def M(self):
        return len(self.models)


def _words(text):
    return len(str(text).split())


def estimate(train: list, prior: float = 1.0) -> Model:
    """Training estimates with an add-one prior toward the pooled rate of the
    same role pair for each sparse model-pair cell."""
    models = train[0]["models"]
    n, M = len(xt.NODES), len(models)
    wrong = np.zeros((n, M))
    secs = {}
    for r in train:
        for nd in xt.NODES:
            for mi, m in enumerate(models):
                o = r["own"][nd][m]
                wrong[NODE_IX[nd], mi] += not o["correct"]
                secs.setdefault((xt.ROLE[nd], m), []).append(o["compute_s"])
    p = wrong / len(train)
    c = np.array([[np.mean(secs[(xt.ROLE[nd], m)]) for m in models] for nd in xt.NODES])
    # review minutes from the gold-input prompt and output of the first training instance's layout
    import x8_agents as xa
    h = np.zeros(n)
    for r in train[:20]:
        inst = r["instance"]
        g = inst["gold"]
        for nd in xt.NODES:
            prm, _ = xa.prompt(nd, inst, {pp: g[pp] for pp in xt.PARENTS[nd]})
            extra = 0
            if xt.ROLE[nd] == "ret":
                extra = _words([d["text"] for d in inst["docs"] if d["id"] == g[nd]["document"]][0])
            h[NODE_IX[nd]] += (_words(prm) + _words(json.dumps(g[nd])) + extra) / WPM
    h /= min(20, len(train))
    # propagation by role pair and model pair
    rp_names = sorted(set(ROLEPAIR))
    num = {(rp, a, b): 0 for rp in rp_names for a in range(M) for b in range(M)}
    den = dict.fromkeys(num, 0)
    for r in train:
        for cfr in r["counterfactual"]:
            if not cfr["child_gold_correct"]:
                continue
            rp = f"{xt.ROLE[cfr['parent']]}>{xt.ROLE[cfr['child']]}"
            key = (rp, models.index(cfr["parent_model"]), models.index(cfr["child_model"]))
            num[key] += not cfr["child_correct"]
            den[key] += 1
    q_pair = np.zeros((len(ARCS), M, M))
    q_sd = np.zeros((len(ARCS), M, M))
    counts = {}
    for rp in rp_names:
        tot_n = sum(num[(rp, a, b)] for a in range(M) for b in range(M))
        tot_d = sum(den[(rp, a, b)] for a in range(M) for b in range(M))
        pooled = (tot_n + 0.5) / (tot_d + 1.0)
        s_n = sum(num[(rp, a, a)] for a in range(M))
        s_d = sum(den[(rp, a, a)] for a in range(M))
        d_n, d_d = tot_n - s_n, tot_d - s_d
        q_same = (s_n + prior * pooled) / (s_d + prior)
        q_diff = (d_n + prior * pooled) / (d_d + prior)
        counts[rp] = dict(same=[s_n, s_d], diff=[d_n, d_d], pooled=pooled, q_same=q_same, q_diff=q_diff,
                          pair=[[num[(rp, a, b)], den[(rp, a, b)]] for a in range(M) for b in range(M)])
        for k, rpk in enumerate(ROLEPAIR):
            if rpk != rp:
                continue
            for a in range(M):
                for b in range(M):
                    q_pair[k, a, b] = (num[(rp, a, b)] + prior * pooled) / (den[(rp, a, b)] + prior)
                    q_sd[k, a, b] = q_same if a == b else q_diff
    return Model(models=models, p=p, c=c, h=h, q_pair=q_pair, q_sd=q_sd, counts=counts)


@dataclass
class Instance:
    est: Model
    B: float
    H: float
    ell: np.ndarray
    e_sys: int
    q: np.ndarray                  # (nA, M, M) used by this planner

    @property
    def n(self):
        return self.est.n

    @property
    def M(self):
        return self.est.M


def instance(est: Model, tau: float, q: str = "sd", budget_share: float = 0.6, e_sys_share: float = 0.25):
    cmin, cmax = est.c.min(axis=1).sum(), est.c.max(axis=1).sum()
    return Instance(est=est, B=float(cmin + budget_share * (cmax - cmin)), H=float(tau * est.h.sum()),
                    ell=np.ones(est.n), e_sys=int(math.ceil(e_sys_share * est.n - 1e-9)),
                    q=est.q_sd if q == "sd" else est.q_pair)


# ---------------------------------------------------------------- scenarios
@dataclass
class Scenarios:
    xi: np.ndarray                 # (S, n, M) bool
    U: np.ndarray                  # (S, nA)

    @property
    def S(self):
        return self.xi.shape[0]


def scenarios(records: list, copies: int = 2, seed: int = 0) -> Scenarios:
    """Each record's recorded own errors, with `copies` independent handoff
    draws per record."""
    rng = np.random.default_rng(seed)
    models = records[0]["models"]
    xi = np.array([[[not r["own"][nd][m]["correct"] for m in models] for nd in xt.NODES] for r in records])
    xi = np.repeat(xi, copies, axis=0)
    return Scenarios(xi=xi, U=rng.random((xi.shape[0], len(ARCS))))


def propagate(inst: Instance, a, y, sc: Scenarios) -> np.ndarray:
    a = np.asarray(a, int)
    y = np.asarray(y).astype(bool)
    e = np.zeros((sc.S, inst.n), dtype=bool)
    ins = [[k for k, (j, i) in enumerate(ARCS) if i == t] for t in range(inst.n)]
    for i in range(inst.n):
        v = sc.xi[:, i, a[i]].copy()
        for k in ins[i]:
            j = ARCS[k][0]
            v |= e[:, j] & (sc.U[:, k] < inst.q[k, a[j], a[i]])
        if y[i]:
            v[:] = False
        e[:, i] = v
    return e


def cvar(loss, alpha):
    S = len(loss)
    srt = np.sort(loss)[::-1]
    k = (1.0 - alpha) * S
    full = int(np.floor(k + 1e-9))
    tot = srt[:full].sum() + ((k - full) * srt[full] if full < S and k - full > 1e-9 else 0.0)
    return float(tot / k)


def objective(inst, a, y, sc, lam, alpha):
    loss = propagate(inst, a, y, sc) @ inst.ell
    return (1 - lam) * float(loss.mean()) + (lam * cvar(loss, alpha) if lam > 0 else 0.0)


def predicted(inst, a, y, sc) -> dict:
    e = propagate(inst, a, y, sc)
    cnt = e.sum(axis=1)
    return dict(p_systemic=float(np.mean(cnt >= inst.e_sys)), wrong_per_run=float(cnt.mean()),
                cvar=cvar(cnt.astype(float), 0.9), p_clean=float(np.mean(cnt == 0)))


# ------------------------------------------------------------------ solvers
def _env(threads=2):
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.setParam("Threads", threads)
    env.start()
    return env


def _first_stage(m, inst, reviews=True, fix_a=None, fix_y=None):
    n, M = inst.n, inst.M
    x = m.addVars(n, M, vtype=GRB.BINARY, name="x")
    y = m.addVars(n, vtype=GRB.BINARY, name="y")
    m.addConstrs((x.sum(i, "*") == 1 for i in range(n)))
    m.addConstr(gp.quicksum(inst.est.c[i, k] * x[i, k] for i in range(n) for k in range(M)) <= inst.B)
    m.addConstr(gp.quicksum(inst.est.h[i] * y[i] for i in range(n)) <= inst.H)
    if not reviews:
        for i in range(n):
            y[i].UB = 0
    if fix_a is not None:
        for i in range(n):
            for k in range(M):
                x[i, k].LB = x[i, k].UB = float(int(fix_a[i]) == k)
    if fix_y is not None:
        for i in range(n):
            y[i].LB = y[i].UB = float(bool(fix_y[i]))
    w = m.addVars(len(ARCS), M, M, lb=0.0, ub=1.0, name="w")
    for k, (j, i) in enumerate(ARCS):
        for a in range(M):
            m.addConstr(w.sum(k, a, "*") <= x[j, a])
            m.addConstr(w.sum(k, "*", a) <= x[i, a])
        m.addConstr(w.sum(k, "*", "*") >= 1)
    return x, y, w


def _extract(inst, x, y):
    a = np.array([max(range(inst.M), key=lambda k: x[i, k].X) for i in range(inst.n)])
    return a, np.array([y[i].X > 0.5 for i in range(inst.n)])


def _start(inst, x, y, w, a0, y0):
    for i in range(inst.n):
        for k in range(inst.M):
            x[i, k].Start = float(a0[i] == k)
        y[i].Start = float(bool(y0[i]))
    for k, (j, i) in enumerate(ARCS):
        for a in range(inst.M):
            for b in range(inst.M):
                w[k, a, b].Start = float(a0[j] == a and a0[i] == b)


def solve_ef(inst, sc, lam, alpha, env, time_limit=300.0, gap=0.01, start=None, fix_a=None, fix_y=None):
    """Two-stage program on scenario sample sc; e[s, i] is output i released
    wrong in scenario s, with the least-solution rows of the paper."""
    n, M, S = inst.n, inst.M, sc.S
    m = gp.Model("x8ef", env=env)
    x, y, w = _first_stage(m, inst, fix_a=fix_a, fix_y=fix_y)
    e = m.addVars(S, n, lb=0.0, ub=1.0, name="e")
    for s in range(S):
        for i in range(n):
            own = gp.quicksum(x[i, k] for k in range(M) if sc.xi[s, i, k])
            m.addConstr(e[s, i] >= own - y[i])
        for k, (j, i) in enumerate(ARCS):
            passing = [(a, b) for a in range(M) for b in range(M) if sc.U[s, k] < inst.q[k, a, b]]
            if not passing:
                continue
            m.addConstr(e[s, i] >= e[s, j] - 1 + gp.quicksum(w[k, a, b] for a, b in passing) - y[i])
    loss = [gp.quicksum(inst.ell[i] * e[s, i] for i in range(n)) for s in range(S)]
    obj = (1 - lam) / S * gp.quicksum(loss)
    if lam > 0:
        eta = m.addVar(lb=0.0, ub=float(inst.ell.sum()))
        r = m.addVars(S, lb=0.0)
        m.addConstrs((r[s] >= loss[s] - eta for s in range(S)))
        obj += lam * (eta + gp.quicksum(r[s] for s in range(S)) / ((1 - alpha) * S))
    m.setObjective(obj, GRB.MINIMIZE)
    if start is not None:
        _start(inst, x, y, w, *start)
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = gap
    m.optimize()
    a, yy = _extract(inst, x, y)
    return a, yy, dict(status=int(m.Status), obj=float(m.ObjVal), bound=float(m.ObjBound), gap=float(m.MIPGap),
                       time=float(m.Runtime))


def solve_ev(inst, env, time_limit=60.0):
    """Deterministic plan: expected error levels with the estimated pass
    probability of each handoff and model pair."""
    n, M = inst.n, inst.M
    m = gp.Model("x8ev", env=env)
    x, y, w = _first_stage(m, inst)
    e = m.addVars(n, lb=0.0, ub=1.0)
    for i in range(n):
        m.addConstr(e[i] >= gp.quicksum(inst.est.p[i, k] * x[i, k] for k in range(M)) - y[i])
    for k, (j, i) in enumerate(ARCS):
        for a in range(M):
            for b in range(M):
                m.addConstr(e[i] >= inst.q[k, a, b] * e[j] - (1 - w[k, a, b]) - y[i])
    m.setObjective(gp.quicksum(inst.ell[i] * e[i] for i in range(n)), GRB.MINIMIZE)
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = 1e-4
    m.optimize()
    return _extract(inst, x, y)


def solve_route(inst, env):
    n, M = inst.n, inst.M
    m = gp.Model("route", env=env)
    x = m.addVars(n, M, vtype=GRB.BINARY)
    m.addConstrs(x.sum(i, "*") == 1 for i in range(n))
    cost = gp.quicksum(inst.est.c[i, k] * x[i, k] for i in range(n) for k in range(M))
    m.addConstr(cost <= inst.B)
    m.setObjective(gp.quicksum(inst.est.p[i, k] * x[i, k] for i in range(n) for k in range(M)) + 1e-6 * cost)
    m.optimize()
    a = np.array([max(range(M), key=lambda k: x[i, k].X) for i in range(n)])
    return a, spot_reviews(inst, a, env)


def _knapsack(inst, value, env):
    m = gp.Model("rev", env=env)
    y = m.addVars(inst.n, vtype=GRB.BINARY)
    m.addConstr(gp.quicksum(inst.est.h[i] * y[i] for i in range(inst.n)) <= inst.H)
    m.setObjective(gp.quicksum(float(value[i]) * y[i] for i in range(inst.n)), GRB.MAXIMIZE)
    m.optimize()
    return np.array([y[i].X > 0.5 for i in range(inst.n)])


def spot_reviews(inst, a, env):
    return _knapsack(inst, inst.est.p[np.arange(inst.n), a] * inst.ell, env)


def descendants():
    n = len(xt.NODES)
    ch = [[] for _ in range(n)]
    for (j, i) in ARCS:
        ch[j].append(i)
    desc = [set() for _ in range(n)]
    for j in range(n - 1, -1, -1):
        for i in ch[j]:
            desc[j] |= {i} | desc[i]
    return desc


def desc_count_reviews(inst, env):
    desc = descendants()
    return _knapsack(inst, np.array([inst.ell[i] + sum(inst.ell[k] for k in desc[i]) for i in range(inst.n)]), env)


def desc_impact_reviews(inst, a, sc, env):
    a = np.asarray(a, int)
    p_wrong = propagate(inst, a, np.zeros(inst.n, bool), sc).mean(axis=0)
    desc = descendants()
    R = np.zeros((inst.n, inst.n))
    for i in range(inst.n):
        e = np.zeros((sc.S, inst.n), dtype=bool)
        e[:, i] = True
        for t in range(i + 1, inst.n):
            v = np.zeros(sc.S, dtype=bool)
            for k, (j, tt) in enumerate(ARCS):
                if tt == t:
                    v |= e[:, j] & (sc.U[:, k] < inst.q[k, a[j], a[t]])
            e[:, t] = v
        R[i] = e.mean(axis=0)
    value = np.array([p_wrong[i] * (inst.ell[i] + sum(inst.ell[k] * R[i, k] for k in desc[i])) for i in range(inst.n)])
    return _knapsack(inst, value, env)


def diversity_assignment(inst, kappa, env):
    n, M = inst.n, inst.M
    m = gp.Model("div", env=env)
    x = m.addVars(n, M, vtype=GRB.BINARY)
    m.addConstrs(x.sum(i, "*") == 1 for i in range(n))
    cost = gp.quicksum(inst.est.c[i, k] * x[i, k] for i in range(n) for k in range(M))
    m.addConstr(cost <= inst.B)
    z = m.addVars(len(ARCS), lb=0.0, ub=1.0)
    for k, (j, i) in enumerate(ARCS):
        for b in range(M):
            m.addConstr(z[k] >= x[j, b] + x[i, b] - 1)
    m.setObjective(gp.quicksum(inst.est.p[i, k] * x[i, k] for i in range(n) for k in range(M))
                   + kappa * z.sum() + 1e-6 * cost)
    m.Params.MIPGap = 1e-4
    m.optimize()
    return np.array([max(range(M), key=lambda k: x[i, k].X) for i in range(n)])


def feasible(inst, a, y):
    a = np.asarray(a, int)
    y = np.asarray(y).astype(bool)
    return (inst.est.c[np.arange(inst.n), a].sum() <= inst.B + 1e-6) and (inst.est.h[y].sum() <= inst.H + 1e-6)
