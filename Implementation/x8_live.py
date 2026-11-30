"""Live execution of a plan on one X8 instance.

Nodes run in topological order on the models the plan assigns. Each node
receives its parents' released outputs; an output equal to its ground truth
is passed in canonical form, so a node whose inputs are all correct reuses
its gold-input run. A scheduled review releases the correct output (review
success is taken as one; no human reviewer was available to measure it).

A released wrong output is an own error when the node's model errs on it
with correct inputs, as in the paper's classification; otherwise it is
inherited, within one model when a wrong parent ran on the same model and
across models otherwise.
"""
from __future__ import annotations

import numpy as np

import x8_agents as xa
import x8_tasks as xt
from x8_plan import NODE_IX


def execute(rec: dict, a, y, cache, h=None, e_sys: int = 8) -> dict:
    inst = rec["instance"]
    gold = inst["gold"]
    models = rec["models"]
    own = rec["own"]
    a = [int(v) for v in a]
    y = [bool(v) for v in y]
    released, wrong = {}, {}
    finish, kinds = {}, {}
    compute, new_calls, stopped = 0.0, 0, 0
    for nd in xt.NODES:
        i = NODE_IX[nd]
        m = models[a[i]]
        parents = xt.PARENTS[nd]
        if all(not wrong[p] for p in parents):
            o = own[nd][m]
            out, ok, sec = o["parsed"], o["correct"], o["compute_s"]
        else:
            res = xa.run(cache, m, nd, inst, {p: released[p] for p in parents})
            out, ok = res["parsed"], xt.correct(nd, res["parsed"], gold)
            sec = (res["prompt_s"] or 0) + (res["output_s"] or 0)
            new_calls += not res.get("cached", False)
        compute += sec
        finish[nd] = max([finish[p] for p in parents], default=0.0) + sec
        if y[i]:
            stopped += not ok
            released[nd], wrong[nd] = gold[nd], False
        else:
            released[nd], wrong[nd] = (gold[nd] if ok else out), (not ok)
        if wrong[nd]:
            if not own[nd][m]["correct"]:
                kinds[nd] = "own"
            elif any(wrong[p] and a[NODE_IX[p]] == a[i] for p in parents):
                kinds[nd] = "inherited_same"
            else:
                kinds[nd] = "inherited_diff"
    cnt = sum(wrong.values())
    return dict(seed=rec["seed"], wrong=cnt, systemic=cnt >= e_sys, clean=cnt == 0, deliverable_wrong=wrong["final"],
                own=sum(k == "own" for k in kinds.values()),
                inherited_same=sum(k == "inherited_same" for k in kinds.values()),
                inherited_diff=sum(k == "inherited_diff" for k in kinds.values()),
                stopped=stopped, compute_s=compute, latency_s=finish["final"],
                review_min=float(sum(h[i] for i in range(len(y)) if y[i])) if h is not None else None,
                new_calls=new_calls, wrong_nodes=[nd for nd in xt.NODES if wrong[nd]])


def observed_propagation(rec: dict, a, y, live_wrong_nodes) -> list:
    """(role pair, same model, child turned wrong) for every handoff whose
    parent was released wrong and whose child is correct with correct inputs,
    in one live execution."""
    models = rec["models"]
    wrong = set(live_wrong_nodes)
    out = []
    for (p, c) in xt.arcs():
        if p not in wrong or y[NODE_IX[c]]:
            continue
        mc = models[a[NODE_IX[c]]]
        if not rec["own"][c][mc]["correct"]:
            continue
        out.append((f"{xt.ROLE[p]}>{xt.ROLE[c]}", a[NODE_IX[p]] == a[NODE_IX[c]], c in wrong))
    return out


def summarize(runs: list) -> dict:
    n = len(runs)
    arr = lambda k: np.array([r[k] for r in runs], dtype=float)
    return dict(instances=n, p_systemic=float(arr("systemic").mean()), wrong_per_run=float(arr("wrong").mean()),
                p_clean=float(arr("clean").mean()), p_deliverable_wrong=float(arr("deliverable_wrong").mean()),
                own=float(arr("own").mean()), inherited_same=float(arr("inherited_same").mean()),
                inherited_diff=float(arr("inherited_diff").mean()), compute_s=float(arr("compute_s").mean()),
                latency_s=float(arr("latency_s").mean()),
                review_min=float(arr("review_min").mean()) if runs and runs[0]["review_min"] is not None else None,
                cvar90=float(np.sort(arr("wrong"))[::-1][:max(1, int(round(0.1 * n)))].mean()) if n else None)
