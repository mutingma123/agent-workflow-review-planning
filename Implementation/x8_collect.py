"""Trace collection of block X8.

For each instance and model, every node runs once with the correct outputs
of its parents (the gold-input run), which measures whether that model errs
on that task when its inputs are correct. For every parent output that a
model got wrong, each child node then runs again on every model with that
erroneous output in place of the correct one and every other input correct
(the counterfactual run). An inherited error is counted only when the child
is correct in its gold-input run and wrong in the counterfactual run.

    python x8_collect.py --seeds 1-300 --models llama3.1:8b,qwen2.5:7b,... --workers 24

Each instance writes runs/X8/instances/inst_<seed>.json; calls are cached in
runs/X8/cache.sqlite, so an interrupted collection resumes without new calls.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x8_agents as xa  # noqa: E402
import x8_tasks as xt   # noqa: E402

RUNS = HERE.parent / "runs" / "X8"
CHILDREN = {nd: [c for (p, c) in xt.arcs() if p == nd] for nd in xt.NODES}


def gold_inputs(inst, node):
    return {p: inst["gold"][p] for p in xt.PARENTS[node]}


def _rec(res, ok):
    return dict(correct=bool(ok), parsed=res["parsed"], prompt_tokens=res["prompt_tokens"],
                output_tokens=res["output_tokens"], compute_s=(res["prompt_s"] or 0) + (res["output_s"] or 0),
                wall_s=res["wall_s"], cached=res.get("cached", False))


def collect(inst, models, cache, pool, counterfactual=True):
    g = inst["gold"]
    futs = {}
    for node in xt.NODES:
        for m in models:
            futs[pool.submit(xa.run, cache, m, node, inst, gold_inputs(inst, node))] = (node, m)
    own = {nd: {} for nd in xt.NODES}
    for f in cf.as_completed(futs):
        node, m = futs[f]
        res = f.result()
        own[node][m] = _rec(res, xt.correct(node, res["parsed"], g))
    cfr = []
    if counterfactual:
        futs = {}
        for parent in xt.NODES:
            for m in models:
                if own[parent][m]["correct"]:
                    continue
                for child in CHILDREN[parent]:
                    for m2 in models:
                        inp = gold_inputs(inst, child)
                        inp[parent] = own[parent][m]["parsed"]
                        futs[pool.submit(xa.run, cache, m2, child, inst, inp)] = (parent, m, child, m2)
        for f in cf.as_completed(futs):
            parent, m, child, m2 = futs[f]
            res = f.result()
            ok = xt.correct(child, res["parsed"], g)
            cfr.append(dict(parent=parent, parent_model=m, child=child, child_model=m2,
                            child_gold_correct=own[child][m2]["correct"], child_correct=bool(ok),
                            parsed=res["parsed"], compute_s=(res["prompt_s"] or 0) + (res["output_s"] or 0)))
    return own, cfr


def parse_seeds(text):
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--no-cf", action="store_true")
    ap.add_argument("--out", default=str(RUNS / "instances"))
    args = ap.parse_args(argv)
    models = args.models.split(",")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = xa.Cache(RUNS / "cache.sqlite")
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seed in parse_seeds(args.seeds):
            path = out / f"inst_{seed:04d}.json"
            if path.exists():
                continue
            ti = time.time()
            inst = xt.make_instance(seed)
            own, cfr = collect(inst, models, cache, pool, counterfactual=not args.no_cf)
            rec = dict(seed=seed, models=models, instance={k: v for k, v in inst.items() if k != "world"},
                       world=inst["world"], own=own, counterfactual=cfr, seconds=time.time() - ti)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec))
            os.replace(tmp, path)
            wrong = sum(not own[n][m]["correct"] for n in xt.NODES for m in models)
            print(f"{time.strftime('%H:%M:%S')} seed {seed}: {wrong} wrong of {len(xt.NODES) * len(models)}, "
                  f"{len(cfr)} counterfactual calls, {time.time() - ti:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
