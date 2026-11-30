"""Scheduler of the heuristic, sensitivity and X7 comparison runs.

    python tr_campaign.py plan    [--blocks B,LA]
    python tr_campaign.py launch  [--workers 10] [--threads 2] [--blocks ...] [--detach]
    python tr_campaign.py status
    python tr_campaign.py stop
    python tr_campaign.py inline  [--threads 1] --blocks LCS

Each worker process holds one Gurobi environment and runs one job at a time.
A job starts only when free memory covers its allowance (mem_gb), which is
also the solver's soft memory limit. Every finished job writes
runs/round1/<block>/rep_<r>/<cell>.json atomically, so a relaunch skips
finished jobs and reruns failed ones; the folder keeps these records and
the scheduler's files apart from those of kp_campaign.py.
runs/round1/status.json is rewritten every 10 s, and runs/round1/STOPPED.json,
written by `stop`, makes the scheduler finish its running jobs and start no
new one. `launch --detach` reruns the launch in its own session, under
caffeinate -ims where it exists, so it outlives the shell that started it.
`inline` runs the queue in the calling process, one job at a time, and writes
the same records but none of the scheduler's files (campaign.json,
status.json, run.lock, CAMPAIGN_DONE.json), so a light block can run beside a
campaign.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue as queue_mod
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / "runs" / "round1"
sys.path.insert(0, str(HERE))

import tr_plans  # noqa: E402,F401  (sets the campaign path)
import kp_campaign as base  # noqa: E402


def rec_path(job):
    return RUNS / job["block"] / f"rep_{job['rep']:03d}" / f"{job['cell']}.json"


def log_path(job):
    return rec_path(job).with_suffix(".log")


def finished(job):
    rec = base.read_json(rec_path(job))
    return bool(rec) and rec.get("status") == "ok"


def _worker(wid, cfg, inbox, outbox):
    sys.path.insert(0, str(HERE))
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import tr_jobs
    import kp_solve as ks
    try:
        env = ks.make_env(cfg["threads"])
    except Exception as ex:
        outbox.put(dict(kind="env_error", wid=wid, error=repr(ex)))
        return
    outbox.put(dict(kind="ready", wid=wid, pid=os.getpid()))
    while True:
        job = inbox.get()
        if job is None:
            break
        rec = execute(job, cfg, env, wid)
        outbox.put(dict(kind="done", wid=wid, id=job["id"], status=rec["status"], wall=rec["wall"]))


def execute(job, cfg, env, wid):
    """Run one job and write its record atomically."""
    import tr_jobs
    path = rec_path(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rec = dict(job, started=base.now(), worker=wid, pid=os.getpid(), host=socket.gethostname())
    try:
        c = dict(cfg, soft_mem_gb=job.get("mem_gb"))
        rec["result"] = tr_jobs.run_job(job, c, env, log_file=str(log_path(job)))
        rec["status"] = "ok"
    except Exception as ex:
        rec["status"] = "failed"
        rec["error"] = repr(ex)
        rec["trace"] = traceback.format_exc()
    rec["wall"] = time.time() - t0
    rec["finished"] = base.now()
    base.write_json(path, rec)
    return rec


def inline(cfg, queue):
    import kp_solve as ks
    env = ks.make_env(cfg["threads"])
    counts = dict(ok=0, failed=0)
    for job in queue:
        if finished(job):
            continue
        rec = execute(job, cfg, env, -1)
        counts[rec["status"]] += 1
        print(f"{base.now()} {rec['status']:6s} {rec['wall']:8.1f}s {job['id']}", flush=True)
    print(json.dumps(dict(finished=base.now(), counts=counts)), flush=True)


def launch(cfg, queue, workers):
    RUNS.mkdir(parents=True, exist_ok=True)
    stop_file = RUNS / "STOPPED.json"
    if stop_file.exists():
        stop_file.unlink()
    todo = [j for j in queue if not finished(j)]
    base.write_json(RUNS / "campaign.json", dict(started=base.now(), workers=workers, threads=cfg["threads"],
                                                 machine=base.machine(), jobs=len(queue), todo=len(todo),
                                                 config={k: v for k, v in cfg.items() if not callable(v)}))
    (RUNS / "run.lock").write_text(str(os.getpid()))
    ctx = mp.get_context("spawn")
    outbox = ctx.Queue()
    procs, inboxes, busy = {}, {}, {}
    for w in range(workers):
        inboxes[w] = ctx.Queue()
        procs[w] = ctx.Process(target=_worker, args=(w, cfg, inboxes[w], outbox), daemon=False)
        procs[w].start()
    ready, counts, last = set(), dict(ok=0, failed=0), 0.0
    pending = list(todo)
    t_start = time.time()
    while True:
        try:
            msg = outbox.get(timeout=2.0)
        except queue_mod.Empty:
            msg = None
        if msg:
            if msg["kind"] == "ready":
                ready.add(msg["wid"])
            elif msg["kind"] == "env_error":
                print("worker env error", msg, flush=True)
            elif msg["kind"] == "done":
                busy.pop(msg["wid"], None)
                counts[msg["status"]] = counts.get(msg["status"], 0) + 1
                print(f"{base.now()} {msg['status']:6s} {msg['wall']:8.1f}s {msg['id']}", flush=True)
        stopping = stop_file.exists()
        for w in sorted(ready):
            if w in busy or not pending or stopping:
                continue
            job = pending[0]
            if base.available_gb() < float(job.get("mem_gb", 14.0)):
                break
            pending.pop(0)
            busy[w] = dict(id=job["id"], started=time.time())
            inboxes[w].put(job)
        if time.time() - last > 10:
            last = time.time()
            base.write_json(RUNS / "status.json", dict(
                written=base.now(), elapsed_h=round((time.time() - t_start) / 3600, 3), pending=len(pending),
                running=[dict(worker=w, id=b["id"], seconds=round(time.time() - b["started"])) for w, b in busy.items()],
                counts=counts, stopping=stopping, available_gb=round(base.available_gb(), 1)))
        if (not pending or stopping) and not busy and ready:
            break
        if not ready and all(not p.is_alive() for p in procs.values()):
            print("no worker started", flush=True)
            break
    for w in inboxes:
        inboxes[w].put(None)
    for p in procs.values():
        p.join(timeout=30)
    done = dict(finished=base.now(), counts=counts, pending=len(pending), stopped=stop_file.exists())
    base.write_json(RUNS / ("CAMPAIGN_DONE.json" if not pending else "LAST_EXIT.json"), done)
    try:
        (RUNS / "run.lock").unlink()
    except OSError:
        pass
    print(json.dumps(done), flush=True)


def main(argv=None):
    import tr_jobs
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "launch", "status", "stop", "inline"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--blocks", default="")
    ap.add_argument("--detach", action="store_true")
    args = ap.parse_args(argv)
    cfg = tr_jobs.config(dict(threads=args.threads))
    blocks = [b for b in args.blocks.split(",") if b] or None
    queue = tr_jobs.build_queue(cfg, blocks)
    if args.cmd == "plan":
        from collections import Counter
        by = Counter(j["block"] for j in queue)
        done = Counter(j["block"] for j in queue if finished(j))
        for b in by:
            print(f"{b:3s} {by[b]:5d} jobs, {done[b]:5d} finished")
        print("total", len(queue))
    elif args.cmd == "status":
        print((RUNS / "status.json").read_text() if (RUNS / "status.json").exists() else "no status")
    elif args.cmd == "stop":
        base.write_json(RUNS / "STOPPED.json", dict(at=base.now()))
        print("stop requested")
    elif args.cmd == "inline":
        inline(cfg, queue)
    elif args.detach:
        cmd = [sys.executable, str(Path(__file__).resolve()), "launch",
               "--workers", str(args.workers), "--threads", str(args.threads)]
        if args.blocks:
            cmd += ["--blocks", args.blocks]
        if shutil.which("caffeinate"):
            cmd = ["caffeinate", "-ims"] + cmd
        RUNS.mkdir(parents=True, exist_ok=True)
        with open(RUNS / "scheduler.out", "ab") as out:
            p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True, cwd=str(HERE))
        print("detached scheduler pid", p.pid)
    else:
        launch(cfg, queue, args.workers)


if __name__ == "__main__":
    main()
