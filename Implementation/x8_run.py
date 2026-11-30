"""Planning, validation and held-out evaluation of block X8.

    python x8_run.py --tau 0.15            # after the collection of seeds 1-300

Instances 1-150 train, 151-200 validate and 201-300 test; the split is by
complete instance. Every parameter comes from the training traces. Kappa
(diversity), and lambda and alpha (tail-risk planning) are chosen by the
lowest systemic-failure rate in live executions on the validation instances
(ties: fewer wrong outputs), then every plan is frozen and executed live on
the test instances. The oracle plan is fitted on the test instances' own
traces and is reported as a reference, not a bound: it optimizes a sample
objective, not the failure rate that is reported.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x8_agents as xa  # noqa: E402
import x8_live as xl    # noqa: E402
import x8_plan as xp    # noqa: E402

OUT = HERE.parent / "runs" / "X8" / "results"
KAPPAS = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
LAMBDAS = [0.25, 0.5, 0.75, 1.0]
ALPHAS = [0.8, 0.9, 0.95, 0.975]


def _plan(a, y, **info):
    return dict(a=[int(v) for v in a], y=[int(bool(v)) for v in y], **info)


def fit_plans(inst, inst_pair, sc, sc_test, env, T):
    zeros = np.zeros(inst.n, bool)
    P = {}
    aR, yR = xp.solve_route(inst, env)
    P["LOCAL"] = _plan(aR, yR, family="local")
    P["GRAPH-COUNT"] = _plan(aR, xp.desc_count_reviews(inst, env), family="graph")
    P["GRAPH-IMPACT"] = _plan(aR, xp.desc_impact_reviews(inst, aR, sc, env), family="graph")
    for k in KAPPAS:
        aK = xp.diversity_assignment(inst, k, env)
        P[f"DIV@{k:g}"] = _plan(aK, xp.spot_reviews(inst, aK, env), family="div", kappa=k)
        P[f"SEQ@{k:g}"] = _plan(aK, xp.desc_impact_reviews(inst, aK, sc, env), family="seq", kappa=k)
    aE, yE = xp.solve_ev(inst, env)
    P["TOPO-EV"] = _plan(aE, yE, family="topo")

    def best_start(lam, alpha, need_zero=False):
        cands = [(np.array(p["a"]), zeros if need_zero else np.array(p["y"], bool)) for p in P.values()]
        cands = [c for c in cands if xp.feasible(inst, *c)]
        return min(cands, key=lambda c: xp.objective(inst, c[0], c[1], sc, lam, alpha))

    a, y, st = xp.solve_ef(inst, sc, 0.0, 0.9, env, T, start=best_start(0.0, 0.9))
    P["TOPO-RN"] = _plan(a, y, family="grid", lam=0.0, alpha=None, solver=st)
    for lam in LAMBDAS:
        for alpha in ALPHAS:
            a, y, st = xp.solve_ef(inst, sc, lam, alpha, env, T, start=best_start(lam, alpha))
            P[f"CVAR@{lam:g},{alpha:g}"] = _plan(a, y, family="grid", lam=lam, alpha=alpha, solver=st)
    P["TOPO-CVaR"] = dict(P["CVAR@0.5,0.9"], family="topo")
    a, y, st = xp.solve_ef(inst_pair, sc, 0.5, 0.9, env, T, start=best_start(0.5, 0.9))
    P["TOPO-CVaR-PAIR"] = _plan(a, y, family="topo", solver=st)
    aT = np.array(P["TOPO-CVaR"]["a"])
    P["TOPO-A+LOCAL-R"] = _plan(aT, xp.spot_reviews(inst, aT, env), family="crossed")
    a, y, st = xp.solve_ef(inst, sc, 0.5, 0.9, env, T, start=(aR, yR), fix_a=aR)
    P["LOCAL-A+TOPO-R"] = _plan(a, y, family="crossed", solver=st)
    aS, _, st1 = xp.solve_ef(inst, sc, 0.5, 0.9, env, T, start=(aR, zeros), fix_y=zeros)
    a, y, st2 = xp.solve_ef(inst, sc, 0.5, 0.9, env, T, start=(aS, xp.spot_reviews(inst, aS, env)), fix_a=aS)
    P["SEQ-OPT"] = _plan(a, y, family="crossed", solver=st2, assign_solver=st1)
    a, y, st = xp.solve_ef(inst, sc_test, 0.5, 0.9, env, T, start=best_start(0.5, 0.9))
    P["ORACLE-CVaR"] = _plan(a, y, family="oracle", solver=st)
    for name, p in P.items():
        assert xp.feasible(inst, p["a"], p["y"]), name
        p["train_obj"] = xp.objective(inst, p["a"], p["y"], sc, 0.5, 0.9)
        p["spend"] = float(inst.est.c[np.arange(inst.n), p["a"]].sum())
        p["review_min"] = float(inst.est.h[np.array(p["y"], bool)].sum())
        p["same_share"] = float(np.mean([p["a"][j] == p["a"][i] for (j, i) in xp.ARCS]))
        p["model_share"] = np.bincount(p["a"], minlength=inst.M).tolist()
    return P


def run_live(plans: dict, names, recs, cache, h, e_sys, workers=16):
    jobs = [(nm, r) for nm in names for r in recs]
    out = {nm: [] for nm in names}
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(xl.execute, r, plans[nm]["a"], plans[nm]["y"], cache, h, e_sys): (nm, r) for nm, r in jobs}
        for f in cf.as_completed(futs):
            nm, r = futs[f]
            res = f.result()
            res["observed_propagation"] = xl.observed_propagation(r, plans[nm]["a"], plans[nm]["y"], res["wrong_nodes"])
            out[nm].append(res)
    for nm in out:
        out[nm].sort(key=lambda d: d["seed"])
    return out


def select(summaries, names):
    return min(names, key=lambda nm: (summaries[nm]["p_systemic"], summaries[nm]["wrong_per_run"]))


def cf_propagation(recs, models):
    """Counterfactual propagation by role pair and same or different model."""
    tab = {}
    for r in recs:
        for c in r["counterfactual"]:
            if not c["child_gold_correct"]:
                continue
            key = (f"{xp.xt.ROLE[c['parent']]}>{xp.xt.ROLE[c['child']]}",
                   "same" if c["parent_model"] == c["child_model"] else "diff")
            t = tab.setdefault(key, [0, 0])
            t[0] += not c["child_correct"]
            t[1] += 1
    return {f"{k[0]}|{k[1]}": v for k, v in sorted(tab.items())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--time-limit", type=float, default=300.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--train", default="1-150")
    ap.add_argument("--val", default="151-200")
    ap.add_argument("--test", default="201-300")
    ap.add_argument("--folder", default=None)
    args = ap.parse_args(argv)
    rng_ = lambda s: range(int(s.split("-")[0]), int(s.split("-")[1]) + 1)
    train, val, test = (xp.load(rng_(s), args.folder) for s in (args.train, args.val, args.test))
    print(f"loaded {len(train)} train, {len(val)} validation, {len(test)} test", flush=True)
    t0 = time.time()
    est = xp.estimate(train)
    inst = xp.instance(est, args.tau, "sd")
    inst_pair = xp.instance(est, args.tau, "pair")
    sc = xp.scenarios(train, copies=2, seed=11)
    sc_test = xp.scenarios(test, copies=2, seed=12)
    env = xp._env(2)
    plans = fit_plans(inst, inst_pair, sc, sc_test, env, args.time_limit)
    print(f"fitted {len(plans)} plans in {time.time() - t0:.0f}s", flush=True)
    cache = xa.Cache(HERE.parent / "runs" / "X8" / "cache.sqlite")
    h, e_sys = est.h, inst.e_sys
    cand = [nm for nm in plans if nm.startswith(("DIV@", "SEQ@", "CVAR@")) or nm == "TOPO-RN"]
    val_runs = run_live(plans, cand, val, cache, h, e_sys, args.workers)
    val_sum = {nm: xl.summarize(v) for nm, v in val_runs.items()}
    pick = dict(DIVERSITY=select(val_sum, [n for n in cand if n.startswith("DIV@")]),
                **{"SEQ-HEUR": select(val_sum, [n for n in cand if n.startswith("SEQ@")])},
                **{"TOPO-CVaR(val)": select(val_sum, [n for n in cand if n.startswith("CVAR@") or n == "TOPO-RN"])})
    for new, old in pick.items():
        plans[new] = dict(plans[old], selected_from=old)
    print(f"validation done in {time.time() - t0:.0f}s: {pick}", flush=True)
    final = ["LOCAL", "GRAPH-COUNT", "GRAPH-IMPACT", "DIVERSITY", "SEQ-HEUR", "TOPO-EV", "TOPO-RN", "TOPO-CVaR",
             "TOPO-CVaR(val)", "TOPO-CVaR-PAIR", "TOPO-A+LOCAL-R", "LOCAL-A+TOPO-R", "SEQ-OPT", "ORACLE-CVaR"]
    test_runs = run_live(plans, final, test, cache, h, e_sys, args.workers)
    test_sum = {nm: xl.summarize(v) for nm, v in test_runs.items()}
    rng = np.random.default_rng(5)
    xi_tr = xp.scenarios(train, copies=1).xi
    big = xp.Scenarios(xi=xi_tr[rng.integers(0, len(train), 20000)], U=rng.random((20000, len(xp.ARCS))))
    pred, calib = {}, {}
    for nm in final:
        a, y = np.array(plans[nm]["a"]), np.array(plans[nm]["y"], bool)
        pred[nm] = xp.predicted(inst, a, y, big)
        rows = []
        for r, run in zip(test, test_runs[nm]):
            xi_s = xp.scenarios([r], copies=1).xi
            sc_s = xp.Scenarios(xi=np.repeat(xi_s, 400, axis=0), U=rng.random((400, len(xp.ARCS))))
            e = xp.propagate(inst, a, y, sc_s)
            rows.append([float(np.mean(e.sum(1) >= e_sys)), float(e.sum(1).mean()), bool(run["systemic"]),
                         int(run["wrong"])])
        calib[nm] = rows
    out = dict(tau=args.tau, B=inst.B, H=inst.H, e_sys=e_sys, models=est.models,
               estimates=dict(p=est.p.tolist(), c=est.c.tolist(), h=est.h.tolist(), counts=est.counts),
               plans=plans, validation=val_sum, selected=pick, test=test_sum, predicted=pred, calibration=calib,
               test_runs={nm: [{k: v for k, v in r.items() if k != "observed_propagation"} for r in runs]
                          for nm, runs in test_runs.items()},
               observed_live={nm: [p for r in runs for p in r["observed_propagation"]] for nm, runs in test_runs.items()},
               propagation_train=cf_propagation(train, est.models), propagation_test=cf_propagation(test, est.models),
               seconds=time.time() - t0)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"x8_tau{args.tau:.2f}.json"
    path.write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"wrote {path} in {time.time() - t0:.0f}s", flush=True)
    for nm in final:
        s = test_sum[nm]
        print(f"{nm:16s} sys={s['p_systemic']:.3f} wrong={s['wrong_per_run']:.2f} pred={pred[nm]['p_systemic']:.3f} "
              f"clean={s['p_clean']:.2f} own={s['own']:.2f} inh_same={s['inherited_same']:.2f} "
              f"inh_diff={s['inherited_diff']:.2f} cost={s['compute_s']:.0f}s rev={s['review_min']:.1f}m", flush=True)


if __name__ == "__main__":
    main()
