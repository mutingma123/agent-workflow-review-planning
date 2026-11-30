"""Plan rules of the heuristic comparisons: graph-aware and diversity-aware
baselines, the routing review rule for any assignment, and the topology-aware
program with the assignment or the reviews held fixed.

The campaign modules beside this file are used unchanged: instances,
scenarios and propagation (kp_model), local search (kp_cuts) and the
solvers (kp_solve).

Rules, each meeting the spend budget and the review hours:

  desc_count_reviews   reviews maximize the loss weight of an output and all
                       of its descendants, from the graph alone
  desc_impact_reviews  reviews maximize P(e_i = 1) dbar_i (l_i + sum over
                       descendants k of l_k P(i reaches k)), with both
                       probabilities estimated on the training sample under
                       the given assignment
  diversity_assignment minimizes sum p_im x_im + kappa sum z_ji, the expected
                       task errors plus a penalty per same-model handoff
  spot_reviews         routing's review rule for any assignment: maximize the
                       expected own errors caught, p ell dbar, under the hours
  solve_ef_fixed       the extensive form with the assignment or the reviews
                       fixed, for review-only and assignment-only optimization
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE
sys.path.insert(0, str(CAMPAIGN))

import gurobipy as gp            # noqa: E402
from gurobipy import GRB         # noqa: E402

import kp_model as km            # noqa: E402
import kp_solve as ks            # noqa: E402


# ------------------------------------------------------------ graph helpers
def descendants(inst: km.Instance) -> list:
    """Descendant sets of a fixed workflow; task indices are topological."""
    out = [[] for _ in range(inst.n)]
    for (j, i) in inst.arcs:
        out[int(j)].append(int(i))
    desc = [set() for _ in range(inst.n)]
    for j in range(inst.n - 1, -1, -1):
        for i in out[j]:
            desc[j].add(i)
            desc[j] |= desc[i]
    return desc


def reach_probability(inst: km.Instance, a, sc: km.Scenarios) -> np.ndarray:
    """(n, n) estimate of P(i reaches k): the share of scenarios in which an
    error placed at output i alone passes the handoff draws to output k under
    assignment a, with no reviews and no other errors. Diagonal is 1."""
    a = np.asarray(a, int)
    n = inst.n
    R = np.zeros((n, n))
    for i in range(n):
        e = np.zeros((sc.S, n), dtype=bool)
        e[:, i] = True
        for k in range(i + 1, n):
            val = np.zeros(sc.S, dtype=bool)
            for arc in inst.in_arcs[k]:
                j = inst.arcs[arc, 0]
                if j < i:
                    continue
                val |= e[:, j] & (sc.U[:, arc] < sc.q[a[j], a[k]])
            e[:, k] = val
        R[i] = e.mean(axis=0)
    return R


# ------------------------------------------------------------- review rules
def _knapsack(inst: km.Instance, value: np.ndarray, env: gp.Env, threads: int = 2) -> np.ndarray:
    """Reviews maximizing sum value_i y_i under the review hours, with the
    solver's default tolerance, as in routing's own review step."""
    n = inst.n
    m = gp.Model("reviews", env=env)
    m.Params.Threads = threads
    y = m.addVars(n, vtype=GRB.BINARY)
    m.addConstr(gp.quicksum(inst.h[i] * y[i] for i in range(n)) <= inst.H)
    m.setObjective(gp.quicksum(float(value[i]) * y[i] for i in range(n)), GRB.MAXIMIZE)
    m.optimize()
    return np.array([y[i].X > 0.5 for i in range(n)])


def spot_reviews(inst, a, env, threads=2):
    a = np.asarray(a, int)
    return _knapsack(inst, inst.p[np.arange(inst.n), a] * inst.ell * inst.dbar, env, threads)


def desc_count_reviews(inst, env, threads=2):
    desc = descendants(inst)
    value = np.array([inst.ell[i] + sum(inst.ell[k] for k in desc[i]) for i in range(inst.n)])
    return _knapsack(inst, value, env, threads), value


def desc_impact_reviews(inst, a, train: km.Scenarios, env, threads=2):
    """The descendant-impact score, estimated on the training
    sample: P(e_i = 1) is the share of training scenarios in which output i
    is wrong before any review under assignment a."""
    a = np.asarray(a, int)
    e0 = km.propagate(inst, a, np.zeros(inst.n, bool), train)
    p_wrong = e0.mean(axis=0)
    R = reach_probability(inst, a, train)
    desc = descendants(inst)
    value = np.array([p_wrong[i] * inst.dbar[i] * (inst.ell[i] + sum(inst.ell[k] * R[i, k] for k in desc[i]))
                      for i in range(inst.n)])
    return _knapsack(inst, value, env, threads), value


# ---------------------------------------------------------- assignment rule
def diversity_assignment(inst: km.Instance, kappa: float, env: gp.Env, threads: int = 2,
                         time_limit: float = 60.0) -> np.ndarray:
    """min sum p_im x_im + kappa sum_(j,i) z_ji + 1e-6 spend under the budget,
    with z_ji >= x_jm + x_im - 1, so z_ji = 1 exactly on same-model handoffs.
    kappa = 0 is routing's assignment rule."""
    n, M = inst.n, inst.M
    m = gp.Model("diversity", env=env)
    m.Params.Threads = threads
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = 1e-4
    x = m.addVars(n, M, vtype=GRB.BINARY)
    m.addConstrs(x.sum(i, "*") == 1 for i in range(n))
    cost = gp.quicksum(inst.c[i, k] * x[i, k] for i in range(n) for k in range(M))
    m.addConstr(cost <= inst.B)
    z = m.addVars(inst.nA, lb=0.0, ub=1.0)
    for a_, (j, i) in enumerate(inst.arcs):
        for k in range(M):
            m.addConstr(z[a_] >= x[j, k] + x[i, k] - 1)
    m.setObjective(gp.quicksum(inst.p[i, k] * x[i, k] for i in range(n) for k in range(M))
                   + kappa * z.sum() + 1e-6 * cost)
    m.optimize()
    return np.array([max(range(M), key=lambda k: x[i, k].X) for i in range(n)])


# ---------------------------------------------- program with fixed decisions
def solve_ef_fixed(inst, sc, lam, alpha, env, opts, time_limit, start, fix_a=None, fix_y=None, label="EF"):
    """kp_solve.solve_ef with x fixed to assignment fix_a or y fixed to
    reviews fix_y. The first-stage builder is wrapped for the call only."""
    orig = ks.first_stage

    def first_stage(m, inst_, mode, reviews=True, use_fixed=None):
        x, y, u, pair = orig(m, inst_, mode, reviews, use_fixed)
        if fix_a is not None:
            for i in range(inst_.n):
                for k in range(inst_.M):
                    v = 1.0 if int(fix_a[i]) == k else 0.0
                    x[i, k].LB = v
                    x[i, k].UB = v
        if fix_y is not None:
            for i in range(inst_.n):
                v = float(bool(fix_y[i]))
                y[i].LB = v
                y[i].UB = v
        return x, y, u, pair

    ks.first_stage = first_stage
    try:
        return ks.solve_ef(inst, sc, lam, alpha, env, opts, time_limit, start=start, label=label)
    finally:
        ks.first_stage = orig


# ---------------------------------------------------------------- scoring
def loss_histogram(inst, a, y, sc) -> list:
    """Number of scenarios with exactly t outputs released wrong, t = 0..n."""
    e = km.propagate(inst, a, y, sc)
    return np.bincount(e.sum(axis=1), minlength=inst.n + 1).tolist()


def weighted_scores(inst, a, y, sc, ell, lam, alpha) -> dict:
    """Mean, CVaR and risk objective of the loss with weights ell."""
    e = km.propagate(inst, a, y, sc)
    loss = e @ np.asarray(ell, float)
    cv = km.cvar(loss, alpha)
    return dict(exp_loss=float(loss.mean()), cvar=cv, risk_obj=(1 - lam) * float(loss.mean()) + lam * cv)
