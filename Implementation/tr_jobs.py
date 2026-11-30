"""Blocks of the heuristic, sensitivity and X7 comparison runs on the
synthetic workflows of X1, X2 and X7. Records go to runs/round1.

    B   graph-aware, diversity-aware and sequential baselines and the four
        crossed variants, on every X1 job (41 replications x 9 settings)
    B2  the heuristics on the X2 settings, kappa allowed to be negative,
        against the stored TOPO-CVaR and TOPO-PAIR plans (replications 1-10)
    H3  propagation strength x review scarcity: weak (0.6, 0.3) and strong
        (0.98, 0.8) pass-through with tau 0.05 and 0.15, replications 1-20
    H3B TOPO-CVaR with lambda 0.5 and alpha 0.975 on the samples of H3 and,
        at review share 0.05, of the base setting
    LA  lambda x alpha grid at the base setting, replications 1-20
    LW  loss weights normalized to 40: deliverables only and stage-weighted,
        replications 1-20 (all outputs weighted 1 is X1)
    LC  learning curve: 100 to 3,200 training scenarios, four independent
        samples per size, replications 1-8 of the base setting
    LCS the graph and diversity heuristics refitted on each training sample
        of LC (GRAPH-IMPACT and SEQ-HEUR estimate their review scores on it)
    LCQ SEQ-OPT on the LC samples of 1,000 scenarios
    B2W block B2 with kappa down to -1, to test whether the edge of B2's
        signed grid (-0.1, chosen at the highest cross-model transmission) binds
    CS  small instances solved to proven optimality by EF and Benders
    CL  EF and Benders on 40 to 120 tasks and 200 to 3,200 scenarios

Seeds follow the campaign: workflow seed = replication, training sample
1000 + replication, test sample 900000 + replication; validation samples are
new, 500000 + replication. X7-style instances (CS, CL) use workflow seed
100 + replication and training sample 2000 + replication. Every plan is
scored on the test sample drawn with the true parameters.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

import tr_plans as tp
from tr_plans import km, ks

import kp_blocks as kb  # noqa: E402  (path set by tr_plans)
import kp_cuts as kc     # noqa: E402

HERE = Path(__file__).resolve().parent
X1_RUNS = tp.CAMPAIGN.parent / "runs" / "X1"

DEFAULTS = dict(
    time_limit=600.0, mip_gap=0.05, threads=2, val_S=10000, test_S=50000, train_S=200,
    kappas=[0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
    la_lambdas=[0.25, 0.5, 0.75, 1.0], la_alphas=[0.8, 0.9, 0.95, 0.975],
    h3_q={"weak": [0.6, 0.3], "strong": [0.98, 0.8]}, h3_taus=[0.05, 0.15],
    lc_S=[100, 200, 500, 1000, 2000, 3200], lc_samples=4, lc_reps=8, lcq_S=[1000],
    cs_sizes=[[4, 3], [4, 5]], cs_S=[50, 100, 200], cs_time_limit=3600.0,
    cl_sizes=[[8, 5], [10, 8], [12, 10]], cl_S=[200, 800, 3200], cl_time_limit=1800.0, cl_gap=0.01,
    c_reps=3, x1_reps=41, sub_reps=20, test_S_x7=20000,
    # B2: on X2, kappa may be negative, so the heuristic can prefer same-model handoffs
    kappas_signed=[-0.1, -0.05, -0.02, -0.01, -0.005, 0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
    kappas_wide=[-1.0, -0.5, -0.3, -0.2, -0.15, -0.1, -0.05, -0.02, -0.01, -0.005, 0.0, 0.001, 0.002, 0.005, 0.01,
                 0.02, 0.05, 0.1],
)
ALPHAS_REPORTED = (0.8, 0.9, 0.95, 0.975)


def config(overrides=None):
    c = kb.config(dict(time_limit=DEFAULTS["time_limit"], mip_gap=DEFAULTS["mip_gap"]))
    c.update(copy.deepcopy(DEFAULTS))
    c.update(overrides or {})
    return c


# ------------------------------------------------------------------- jobs
def _job(block, rep, cell, mem_gb=14.0, **kw):
    j = dict(block=block, rep=int(rep), cell=cell, mem_gb=mem_gb, **kw)
    j["id"] = f"{block}/rep_{rep:03d}/{cell}"
    return j


def jobs_for(block: str, c: dict) -> list:
    out = []
    if block == "B":
        for rep in range(1, c["x1_reps"] + 1):
            for rho in (0.0, 0.3, 0.6):
                for tau in (0.05, 0.15, 0.30):
                    out.append(_job("B", rep, f"rho{rho:.1f}_tau{tau:.2f}", rho=rho, tau=tau))
    elif block in ("B2", "B2W"):
        for rep in range(1, 11):
            for qd in (0.45, 0.70, 0.95):
                for cop in ("gaussian", "t"):
                    out.append(_job(block, rep, f"qdiff{qd:.2f}_{cop}", q_diff=qd, copula=cop, mem_gb=4.0 if block == "B2W" else 14.0))
    elif block == "H3":
        for rep in range(1, c["sub_reps"] + 1):
            for name, (qs, qd) in c["h3_q"].items():
                for tau in c["h3_taus"]:
                    out.append(_job("H3", rep, f"{name}_tau{tau:.2f}", q_same=qs, q_diff=qd, tau=tau, rho=0.3))
    elif block == "H3B":
        # alpha 0.975 in the propagation-strength cells, so that validation can choose alpha there too;
        # the base cell at tau 0.15 is in block LA
        for rep in range(1, c["sub_reps"] + 1):
            for name, (qs, qd) in dict(c["h3_q"], base=[c["q_same"], c["q_diff"]]).items():
                for tau in c["h3_taus"]:
                    if name == "base" and tau == 0.15:
                        continue
                    out.append(_job("H3B", rep, f"{name}_tau{tau:.2f}_a0.975", q_same=qs, q_diff=qd, tau=tau, rho=0.3,
                                    strength=name))
    elif block == "LA":
        for rep in range(1, c["sub_reps"] + 1):
            for lam in c["la_lambdas"]:
                for alpha in c["la_alphas"]:
                    out.append(_job("LA", rep, f"lam{lam:.2f}_alpha{alpha:.3f}", lam=lam, alpha=alpha))
    elif block == "LW":
        for rep in range(1, c["sub_reps"] + 1):
            for scheme in ("deliverables", "stage"):
                out.append(_job("LW", rep, f"weights_{scheme}", scheme=scheme))
    elif block == "LC":
        for rep in range(1, c["lc_reps"] + 1):
            for si, S in enumerate(c["lc_S"]):
                for b in range(1, c["lc_samples"] + 1):
                    mem = 14.0 if S <= 1000 else 20.0
                    out.append(_job("LC", rep, f"S{S:04d}_b{b}", S=S, sample=b, s_index=si, mem_gb=mem))
    elif block == "LCS":
        for rep in range(1, c["lc_reps"] + 1):
            for si, S in enumerate(c["lc_S"]):
                for b in range(1, c["lc_samples"] + 1):
                    out.append(_job("LCS", rep, f"S{S:04d}_b{b}", S=S, sample=b, s_index=si, mem_gb=4.0))
    elif block == "LCQ":
        for rep in range(1, c["lc_reps"] + 1):
            for S in c["lcq_S"]:
                for b in range(1, c["lc_samples"] + 1):
                    out.append(_job("LCQ", rep, f"S{S:04d}_b{b}", S=S, sample=b, s_index=c["lc_S"].index(S),
                                    mem_gb=14.0))
    elif block == "CS":
        for rep in range(1, c["c_reps"] + 1):
            for (L, W) in c["cs_sizes"]:
                for S in c["cs_S"]:
                    for meth in ("EF", "BD"):
                        out.append(_job("CS", rep, f"n{L * W:03d}_S{S:04d}_{meth}", L=L, W=W, S=S, method=meth))
    elif block == "CL":
        for rep in range(1, c["c_reps"] + 1):
            for (L, W) in c["cl_sizes"]:
                for S in c["cl_S"]:
                    for meth in ("EF", "BD"):
                        mem = 14.0 if L * W * S <= 80 * 800 else 24.0
                        out.append(_job("CL", rep, f"n{L * W:03d}_S{S:04d}_{meth}", L=L, W=W, S=S, method=meth,
                                        mem_gb=mem))
    else:
        raise ValueError(block)
    return out


BLOCK_ORDER = ["B", "LA", "H3", "LW", "CS", "CL", "LC", "B2", "H3B", "LCS", "LCQ", "B2W"]


def build_queue(c, blocks=None):
    q = []
    for b in (blocks or BLOCK_ORDER):
        q += jobs_for(b, c)
    return q


# ---------------------------------------------------------------- scoring
def score_plan(inst, a, y, test, val=None, train=None, lam=0.5, alpha=0.9, extra=None) -> dict:
    """Test metrics at the reporting objective (lambda 0.5, alpha 0.9), the
    histogram of wrong outputs on the test sample, and validation and
    training scores when those samples are given."""
    a = np.asarray(a, int)
    y = np.asarray(y).astype(bool)
    d = km.metrics(inst, a, y, test, lam, alpha)
    hist = tp.loss_histogram(inst, a, y, test)
    d["test_hist"] = hist
    if val is not None:
        e = km.propagate(inst, a, y, val)
        cnt = e.sum(axis=1)
        loss = e @ inst.ell
        d["val_p_systemic"] = float(np.mean(cnt >= inst.e_sys))
        d["val_wrong_per_run"] = float(cnt.mean())
        d["val_risk_obj"] = (1 - lam) * float(loss.mean()) + lam * km.cvar(loss, alpha)
    if train is not None:
        d["train_risk_obj"] = km.objective(inst, a, y, train, lam, alpha)
    d["a"], d["y"] = [int(v) for v in a], [int(v) for v in y]
    if extra:
        d.update(extra)
    return d


def _solver_extra(res: dict) -> dict:
    keep = ("status", "time", "obj", "bound", "gap", "nodes", "rows", "cols", "time_to_target", "start_from",
            "ls_seconds", "solve_sample_obj", "max_mem_gb", "time_limit")
    return {f"solver_{k}": res.get(k) for k in keep if k in res}


def _stored_x1(rep, cell):
    rec = json.loads((X1_RUNS / f"rep_{rep:03d}" / f"{cell}.json").read_text())
    return rec["result"]["plans"]


def _opts(c, log_file=None, gap=None):
    return dict(threads=c["threads"], mip_gap=c["mip_gap"] if gap is None else gap, log_file=log_file)


# --------------------------------------------------------------- block B
def _graph_and_diversity(inst, train, val, test, aROUTE, env, c, plans, kappas=None):
    """GRAPH-COUNT, GRAPH-IMPACT, DIVERSITY and SEQ-HEUR, with kappa chosen
    by validation systemic failure (ties: validation wrong outputs)."""
    yc, _ = tp.desc_count_reviews(inst, env, c["threads"])
    plans["GRAPH-COUNT"] = score_plan(inst, aROUTE, yc, test, val, train)
    yi, _ = tp.desc_impact_reviews(inst, aROUTE, train, env, c["threads"])
    plans["GRAPH-IMPACT"] = score_plan(inst, aROUTE, yi, test, val, train)
    grid = []
    for kappa in (kappas or c["kappas"]):
        aK = tp.diversity_assignment(inst, kappa, env, c["threads"])
        yK = tp.spot_reviews(inst, aK, env, c["threads"])
        yS, _ = tp.desc_impact_reviews(inst, aK, train, env, c["threads"])
        div = score_plan(inst, aK, yK, test, val, train)
        seq = score_plan(inst, aK, yS, test, val, train)
        grid.append(dict(kappa=kappa, div=div, seq=seq))
    for name, key in (("DIVERSITY", "div"), ("SEQ-HEUR", "seq")):
        best = min(grid, key=lambda g: (g[key]["val_p_systemic"], g[key]["val_wrong_per_run"]))
        plans[name] = dict(best[key], kappa=best["kappa"])
    summary = [dict(kappa=g["kappa"], **{f"{k}_{m}": g[k][m] for k in ("div", "seq")
               for m in ("val_p_systemic", "p_systemic", "eff_models", "same_model_arc_share")}) for g in grid]
    return summary


def _crossed(inst, train, val, test, P, env, c, plans, lam, alpha, log_file):
    """The four standardized variants. LOCAL is ROUTE and TOPO is RA; the two
    mixed variants recompute the other half for the given assignment, and
    SEQ-OPT optimizes the assignment without reviews, then the reviews."""
    aR, yR = np.array(P["ROUTE"]["a"]), np.array(P["ROUTE"]["y"], bool)
    aT = np.array(P["RA"]["a"])
    plans["TOPO-A+LOCAL-R"] = score_plan(inst, aT, tp.spot_reviews(inst, aT, env, c["threads"]), test, val, train)
    opts = _opts(c, log_file)
    res = tp.solve_ef_fixed(inst, train, lam, alpha, env, opts, c["time_limit"], start=(aR, yR), fix_a=aR,
                            label="LOCAL-A+TOPO-R")
    plans["LOCAL-A+TOPO-R"] = score_plan(inst, aR, res["y"], test, val, train, extra=_solver_extra(res))
    plans["SEQ-OPT"] = _seq_opt(inst, train, val, test, aR, env, c, lam, alpha, opts)


def _seq_opt(inst, train, val, test, aR, env, c, lam, alpha, opts):
    """The RA program without reviews for the assignment, started from
    ROUTE's assignment, then the RA program with that assignment fixed for
    the reviews, started from ROUTE's review rule on it."""
    zero = np.zeros(inst.n, bool)
    res1 = tp.solve_ef_fixed(inst, train, lam, alpha, env, opts, c["time_limit"], start=(aR, zero), fix_y=zero,
                             label="TOPO-A-ONLY")
    aS = np.asarray(res1["a"], int)
    res2 = tp.solve_ef_fixed(inst, train, lam, alpha, env, opts, c["time_limit"],
                             start=(aS, tp.spot_reviews(inst, aS, env, c["threads"])), fix_a=aS, label="SEQ-OPT")
    ex = _solver_extra(res2)
    ex.update({f"assign_{k}": v for k, v in _solver_extra(res1).items()})
    return score_plan(inst, aS, res2["y"], test, val, train, extra=ex)


def run_B(job, c, env, log_file=None):
    rep, rho, tau = job["rep"], job["rho"], job["tau"]
    inst = kb._layered(c, rep, tau=tau)
    q = kb._q(c)
    gam, lam, alpha = c["gamma"], c["lam"], c["alpha"]
    train = km.sample_scenarios(inst, c["train_S"], rho, gam, q, 1000 + rep)
    val = km.sample_scenarios(inst, c["val_S"], rho, gam, q, 500000 + rep)
    test = km.sample_scenarios(inst, c["test_S"], rho, gam, q, 900000 + rep)
    P = _stored_x1(rep, job["cell"])
    plans = {}
    for name, p in P.items():
        plans[name] = score_plan(inst, p["a"], p["y"], test, val, train)
        if abs(plans[name]["p_systemic"] - p["p_systemic"]) > 1e-12:
            raise RuntimeError(f"stored plan {name} does not reproduce: {plans[name]['p_systemic']} vs {p['p_systemic']}")
    kappa_grid = _graph_and_diversity(inst, train, val, test, np.array(P["ROUTE"]["a"]), env, c, plans)
    _crossed(inst, train, val, test, P, env, c, plans, lam, alpha, log_file)
    return dict(n=inst.n, nA=inst.nA, B=inst.B, H=inst.H, e_sys=inst.e_sys, plans=plans, kappa_grid=kappa_grid)


# -------------------------------------------------------------- block B2
def run_B2(job, c, env, log_file=None):
    """The heuristics on the X2 settings, where pass-through depends on the
    model pair; RA and RA-PAIR are the campaign's stored plans."""
    rep = job["rep"]
    inst = kb._layered(c, rep)
    q_true = km.q_matrix(c["x2_q_same"], job["q_diff"])
    cop = job["copula"]
    gam, rho = c["gamma"], c["rho"]
    train = km.sample_scenarios(inst, c["train_S"], rho, gam, q_true, 1000 + rep, copula=cop, nu=c["t_nu"])
    val = km.sample_scenarios(inst, c["val_S"], rho, gam, q_true, 500000 + rep, copula=cop, nu=c["t_nu"])
    test = km.sample_scenarios(inst, c["test_S"], rho, gam, q_true, 900000 + rep, copula=cop, nu=c["t_nu"])
    rec = json.loads((X1_RUNS.parent / "X2" / f"rep_{rep:03d}" / f"{job['cell']}.json").read_text())
    P = rec["result"]["plans"]
    plans = {}
    for name, p in P.items():
        plans[name] = score_plan(inst, p["a"], p["y"], test, val, train)
        if abs(plans[name]["p_systemic"] - p["p_systemic"]) > 1e-12:
            raise RuntimeError(f"stored plan {name} does not reproduce")
    grid = _graph_and_diversity(inst, train, val, test, np.array(P["ROUTE"]["a"]), env, c, plans,
                                kappas=c["kappas_signed"])
    return dict(n=inst.n, q=[c["x2_q_same"], job["q_diff"]], copula=cop, plans=plans, kappa_grid=grid)


def run_B2W(job, c, env, log_file=None):
    """Block B2 with the wider signed kappa grid."""
    return run_B2(job, dict(c, kappas_signed=c["kappas_wide"]), env, log_file)


# -------------------------------------------------------------- block H3
def run_H3(job, c, env, log_file=None):
    rep, tau, rho = job["rep"], job["tau"], job["rho"]
    inst = kb._layered(c, rep, tau=tau)
    q = km.q_matrix(job["q_same"], job["q_diff"])
    gam, lam = c["gamma"], c["lam"]
    train = km.sample_scenarios(inst, c["train_S"], rho, gam, q, 1000 + rep)
    val = km.sample_scenarios(inst, c["val_S"], rho, gam, q, 500000 + rep)
    test = km.sample_scenarios(inst, c["test_S"], rho, gam, q, 900000 + rep)
    P = kb.Planner(inst, train, test, c, env, log_file, None, dict(n_mip=2))
    P.route()
    P.ev(q)
    P.ef("RN", train, 0.0)
    P.ef("RA", train, lam)
    plans = {}
    for name, p in P.plans.items():
        extra = {k: v for k, v in p.items() if k.startswith("solver_") and k != "solver_trace"}
        plans[name] = score_plan(inst, p["a"], p["y"], test, val, train, extra=extra)
    kappa_grid = _graph_and_diversity(inst, train, val, test, np.array(plans["ROUTE"]["a"]), env, c, plans)
    return dict(n=inst.n, nA=inst.nA, e_sys=inst.e_sys, q=[job["q_same"], job["q_diff"]], plans=plans,
                kappa_grid=kappa_grid)


# ------------------------------------------------------------- block H3B
def run_H3B(job, c, env, log_file=None):
    """TOPO-CVaR with lambda 0.5 and alpha 0.975 on the samples of block H3
    (or of X1 for the base pass-through)."""
    rep, tau, rho = job["rep"], job["tau"], job["rho"]
    c2 = dict(c, alpha=0.975)
    inst = kb._layered(c2, rep, tau=tau)
    q = km.q_matrix(job["q_same"], job["q_diff"])
    train = km.sample_scenarios(inst, c["train_S"], rho, c["gamma"], q, 1000 + rep)
    val = km.sample_scenarios(inst, c["val_S"], rho, c["gamma"], q, 500000 + rep)
    test = km.sample_scenarios(inst, c["test_S"], rho, c["gamma"], q, 900000 + rep)
    P = kb.Planner(inst, train, test, c2, env, log_file, None, dict(n_mip=1))
    P.route()
    P.ev(q)
    P.ef("TOPO-CVaR", train, 0.5)
    p = P.plans["TOPO-CVaR"]
    extra = {k: v for k, v in p.items() if k.startswith("solver_") and k != "solver_trace"}
    extra.update(own_lam=0.5, own_alpha=0.975)
    return dict(n=inst.n, strength=job["strength"], q=[job["q_same"], job["q_diff"]],
                plans={"TOPO-CVaR": score_plan(inst, p["a"], p["y"], test, val, train, extra=extra)})


# -------------------------------------------------------------- block LA
def run_LA(job, c, env, log_file=None):
    rep, lam, alpha = job["rep"], job["lam"], job["alpha"]
    c2 = dict(c, alpha=alpha)
    inst = kb._layered(c2, rep, tau=0.15)
    q = kb._q(c2)
    train = km.sample_scenarios(inst, c["train_S"], 0.3, c["gamma"], q, 1000 + rep)
    val = km.sample_scenarios(inst, c["val_S"], 0.3, c["gamma"], q, 500000 + rep)
    test = km.sample_scenarios(inst, c["test_S"], 0.3, c["gamma"], q, 900000 + rep)
    P = kb.Planner(inst, train, test, c2, env, log_file, None, dict(n_mip=1))
    P.route()
    P.ev(q)
    stored = _stored_x1(rep, "rho0.3_tau0.15")
    P.pool.append(("RN", np.asarray(stored["RN"]["a"]), np.asarray(stored["RN"]["y"], bool)))
    P.ef("TOPO-CVaR", train, lam)
    p = P.plans["TOPO-CVaR"]
    extra = {k: v for k, v in p.items() if k.startswith("solver_") and k != "solver_trace"}
    extra.update(own_lam=lam, own_alpha=alpha, own_train_obj=p.get("solver_solve_sample_obj"))
    plan = score_plan(inst, p["a"], p["y"], test, val, train, extra=extra)
    plan["own_val_obj"] = km.objective(inst, p["a"], p["y"], val, lam, alpha)
    return dict(n=inst.n, e_sys=inst.e_sys, plans={"TOPO-CVaR": plan})


# -------------------------------------------------------------- block LW
def ell_scheme(inst, scheme: str) -> np.ndarray:
    """Loss weights with total weight n: every output 1; the deliverables
    only; or weights rising linearly with the stage toward release."""
    n = inst.n
    if scheme == "all":
        return np.ones(n)
    if scheme == "deliverables":
        ell = np.zeros(n)
        ell[inst.sinks] = n / len(inst.sinks)
        return ell
    if scheme == "stage":
        w = inst.layer.astype(float) + 1.0
        return w * n / w.sum()
    raise ValueError(scheme)


def run_LW(job, c, env, log_file=None):
    rep = job["rep"]
    base = kb._layered(c, rep, tau=0.15)
    inst = copy.deepcopy(base)
    inst.ell = ell_scheme(base, job["scheme"])
    q = kb._q(c)
    train = km.sample_scenarios(inst, c["train_S"], 0.3, c["gamma"], q, 1000 + rep)
    val = km.sample_scenarios(inst, c["val_S"], 0.3, c["gamma"], q, 500000 + rep)
    test = km.sample_scenarios(inst, c["test_S"], 0.3, c["gamma"], q, 900000 + rep)
    P = kb.Planner(inst, train, test, c, env, log_file, None, dict(n_mip=2))
    P.route()
    P.ev(q)
    P.ef("RN", train, 0.0)
    P.ef("RA", train, c["lam"])
    stored = _stored_x1(rep, "rho0.3_tau0.15")
    cand = dict(P.plans)
    for name in ("ROUTE", "EV", "RN", "RA"):              # the plans fitted with every output weighted 1
        cand[f"{name}(all)"] = stored[name]
    plans = {}
    for name, p in cand.items():
        extra = {k: v for k, v in p.items() if k.startswith("solver_") and k != "solver_trace"}
        d = score_plan(inst, p["a"], p["y"], test, val, train, extra=extra)
        for sch in ("all", "deliverables", "stage"):
            d[f"eval_{sch}"] = tp.weighted_scores(inst, p["a"], p["y"], test, ell_scheme(base, sch), 0.5, 0.9)
        plans[name] = d
    return dict(n=inst.n, scheme=job["scheme"], ell=inst.ell.tolist(), plans=plans)


# -------------------------------------------------------------- block LC
def run_LC(job, c, env, log_file=None):
    rep, S, b = job["rep"], job["S"], job["sample"]
    inst = kb._layered(c, rep, tau=0.15)
    q = kb._q(c)
    seed = 3_000_000 + 10_000 * b + 100 * job["s_index"] + rep
    train = km.sample_scenarios(inst, S, 0.3, c["gamma"], q, seed)
    val = km.sample_scenarios(inst, c["val_S"], 0.3, c["gamma"], q, 500000 + rep)
    test = km.sample_scenarios(inst, c["test_S"], 0.3, c["gamma"], q, 900000 + rep)
    P = kb.Planner(inst, train, test, c, env, log_file, None, dict(n_mip=2))
    P.route()
    P.ev(q)
    P.ef("RN", train, 0.0)
    P.ef("RA", train, c["lam"])
    plans = {}
    for name in ("RN", "RA"):
        p = P.plans[name]
        extra = {k: v for k, v in p.items() if k.startswith("solver_") and k != "solver_trace"}
        plans[name] = score_plan(inst, p["a"], p["y"], test, val, train, extra=extra)
    return dict(n=inst.n, S=S, sample=b, seed=seed, plans=plans)


def run_LCS(job, c, env, log_file=None):
    """GRAPH-COUNT, GRAPH-IMPACT, DIVERSITY and SEQ-HEUR on the training
    sample of the LC job with the same replication, size and sample index.
    GRAPH-COUNT and DIVERSITY do not read the training sample, so they repeat
    block B; LOCAL's assignment is the stored X1 plan, as in block B."""
    rep, S, b = job["rep"], job["S"], job["sample"]
    inst = kb._layered(c, rep, tau=0.15)
    q = kb._q(c)
    seed = 3_000_000 + 10_000 * b + 100 * job["s_index"] + rep
    train = km.sample_scenarios(inst, S, 0.3, c["gamma"], q, seed)
    val = km.sample_scenarios(inst, c["val_S"], 0.3, c["gamma"], q, 500000 + rep)
    test = km.sample_scenarios(inst, c["test_S"], 0.3, c["gamma"], q, 900000 + rep)
    P = _stored_x1(rep, "rho0.3_tau0.15")
    plans = {"ROUTE": score_plan(inst, P["ROUTE"]["a"], P["ROUTE"]["y"], test, val, train)}
    if abs(plans["ROUTE"]["p_systemic"] - P["ROUTE"]["p_systemic"]) > 1e-12:
        raise RuntimeError("stored ROUTE plan does not reproduce")
    kappa_grid = _graph_and_diversity(inst, train, val, test, np.array(P["ROUTE"]["a"]), env, c, plans)
    return dict(n=inst.n, S=S, sample=b, seed=seed, plans=plans, kappa_grid=kappa_grid)


def run_LCQ(job, c, env, log_file=None):
    """SEQ-OPT on the training sample of the LC job with the same
    replication, size and sample index, as in block B."""
    rep, S, b = job["rep"], job["S"], job["sample"]
    inst = kb._layered(c, rep, tau=0.15)
    q = kb._q(c)
    seed = 3_000_000 + 10_000 * b + 100 * job["s_index"] + rep
    train = km.sample_scenarios(inst, S, 0.3, c["gamma"], q, seed)
    val = km.sample_scenarios(inst, c["val_S"], 0.3, c["gamma"], q, 500000 + rep)
    test = km.sample_scenarios(inst, c["test_S"], 0.3, c["gamma"], q, 900000 + rep)
    P = _stored_x1(rep, "rho0.3_tau0.15")
    plans = {"SEQ-OPT": _seq_opt(inst, train, val, test, np.array(P["ROUTE"]["a"]), env, c, c["lam"], c["alpha"],
                                 _opts(c, log_file))}
    return dict(n=inst.n, S=S, sample=b, seed=seed, plans=plans)


# ---------------------------------------------------------- blocks CS, CL
class FineTracker(ks.Tracker):
    """The campaign's tracker, sampling the incumbent and bound every 2 s."""

    def __init__(self, target, label="", progress_path=None, every=2.0):
        super().__init__(target, label, progress_path, every=2.0)


_orig_result = ks._result


def _result_with_memory(m, *args, **kw):
    out = _orig_result(m, *args, **kw)
    try:
        out["max_mem_gb"] = float(m.MaxMemUsed)
    except Exception:
        out["max_mem_gb"] = None
    out["seed_param"] = int(m.Params.Seed)
    out["threads_param"] = int(m.Params.Threads)
    return out


def run_C(job, c, env, log_file=None):
    """One method on one X7-style instance from an identical start: ROUTE
    improved by at most three passes of seeded local search, with no time
    box, so EF and Benders begin from the same plan."""
    rep, L, W, S, meth = job["rep"], job["L"], job["W"], job["S"], job["method"]
    small = job["block"] == "CS"
    inst = km.make_instance(L, W, c["fan"], c["budget_share"], c["tau"], seed=100 + rep,
                            p_scale=c["p_scale"], e_sys_share=c["e_sys_share"])
    q = kb._q(c)
    sc = km.sample_scenarios(inst, S, c["rho"], c["gamma"], q, 2000 + rep)
    test = km.sample_scenarios(inst, c["test_S_x7"], c["rho"], c["gamma"], q, 900000 + rep)
    aR, yR = ks.solve_route(inst, env, threads=c["threads"])
    t0 = time.time()
    a0, y0, v0, st = kc.local_search(inst, sc, aR, yR, c["lam"], c["alpha"], seconds=1e9, seed=0, max_passes=3)
    start_seconds = time.time() - t0
    gap = 1e-9 if small else c["cl_gap"]
    T = c["cs_time_limit"] if small else c["cl_time_limit"]
    opts = dict(threads=c["threads"], mip_gap=gap, log_file=log_file, seed=0)
    # A fresh Gurobi session, so that its peak memory belongs to this solve
    # alone; the worker's session is the fallback if no session is free.
    try:
        env_c, own_env = ks.make_env(c["threads"]), True
    except Exception:
        env_c, own_env = env, False
    ks.Tracker, ks._result = FineTracker, _result_with_memory
    try:
        if meth == "BD":
            res = ks.solve_benders(inst, sc, c["lam"], c["alpha"], env_c, opts, T, start=(a0, y0), label="BD")
        else:
            res = ks.solve_ef(inst, sc, c["lam"], c["alpha"], env_c, opts, T, start=(a0, y0), label="EF")
    finally:
        ks.Tracker, ks._result = kc_tracker_orig, _orig_result
        if own_env:
            env_c.dispose()
    res["fresh_session"] = own_env
    plan = {}
    if "a" in res:
        plan = score_plan(inst, res["a"], res["y"], test, None, sc)
    solver = {k: v for k, v in res.items() if k not in ("a", "y")}
    if meth == "BD":
        solver["lazy_cuts"] = int(res.get("cuts", 0)) - int(res.get("warm_cuts", 0)) - int(res.get("node_cuts", 0))
        solver["user_cuts"] = int(res.get("node_cuts", 0))
    return dict(n=inst.n, nA=inst.nA, S=S, method=meth, start=dict(a=[int(v) for v in a0], y=[int(v) for v in y0],
                train_obj=v0, seconds=start_seconds, **{k: v for k, v in st.items() if k != "ls_seconds"}),
                solver=solver, plan=plan, gap_target=gap, time_limit=T)


kc_tracker_orig = ks.Tracker

RUNNERS = dict(B=run_B, B2=run_B2, H3=run_H3, H3B=run_H3B, LA=run_LA, LW=run_LW, LC=run_LC, LCS=run_LCS, LCQ=run_LCQ, B2W=run_B2W, CS=run_C, CL=run_C)


def run_job(job, c, env, log_file=None, progress=None):
    return RUNNERS[job["block"]](job, c, env, log_file)
