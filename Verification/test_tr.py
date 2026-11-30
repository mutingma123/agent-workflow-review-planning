"""Checks of the plan rules in tr_plans.py, run before the campaign:

    python Verification/test_tr.py

1. Every new rule meets the spend budget and the review hours.
2. The diversity assignment with kappa = 0 has routing's expected task errors.
3. The estimated reach probability is 1 on the diagonal and 0 off the
   descendant sets.
4. Review-only optimization never scores worse in sample than routing's
   reviews for the same assignment.
5. EF and Benders prove the same optimum on a small instance.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Implementation"))
import tr_jobs   # noqa: E402
import tr_plans as tp  # noqa: E402
from tr_plans import km, ks  # noqa: E402
import kp_blocks as kb  # noqa: E402


def main():
    c = tr_jobs.config()
    env = ks.make_env(2)
    inst = kb._layered(c, 1, tau=0.15)
    q = kb._q(c)
    train = km.sample_scenarios(inst, 200, 0.3, c["gamma"], q, 1001)
    aR, yR = ks.solve_route(inst, env)
    checks = []

    yc, _ = tp.desc_count_reviews(inst, env)
    yi, _ = tp.desc_impact_reviews(inst, aR, train, env)
    a0 = tp.diversity_assignment(inst, 0.0, env)
    a5 = tp.diversity_assignment(inst, 0.005, env)
    ys = tp.spot_reviews(inst, a5, env)
    ok = all(km.feasible(inst, a, y) for a, y in ((aR, yc), (aR, yi), (a0, yR), (a5, ys)))
    checks.append(("new rules meet both budgets", ok))

    err = lambda a: float(inst.p[np.arange(inst.n), a].sum())
    checks.append(("kappa 0 has routing's expected task errors", abs(err(a0) - err(aR)) < 1e-6))

    R = tp.reach_probability(inst, aR, train)
    desc = tp.descendants(inst)
    off = all(R[i, k] == 0 for i in range(inst.n) for k in range(inst.n) if k != i and k not in desc[i])
    checks.append(("reach is 1 on the diagonal and 0 off descendants",
                   bool(np.all(np.diag(R) == 1.0)) and off and bool(np.all((R >= 0) & (R <= 1)))))

    res = tp.solve_ef_fixed(inst, train, 0.5, 0.9, env, dict(threads=2, mip_gap=1e-6), 120.0, start=(aR, yR),
                            fix_a=aR)
    same_a = bool(np.array_equal(np.asarray(res["a"]), aR))
    better = km.objective(inst, aR, res["y"], train, 0.5, 0.9) <= km.objective(inst, aR, yR, train, 0.5, 0.9) + 1e-9
    checks.append(("review-only optimization keeps the assignment and beats routing's reviews in sample",
                   same_a and better))

    cs = tr_jobs.config(dict(cs_time_limit=300.0))
    job_ef = [j for j in tr_jobs.jobs_for("CS", cs) if j["cell"] == "n012_S0100_EF" and j["rep"] == 1][0]
    job_bd = dict(job_ef, method="BD", cell="n012_S0100_BD")
    ef = tr_jobs.run_job(job_ef, cs, env)["solver"]
    bd = tr_jobs.run_job(job_bd, cs, env)["solver"]
    agree = ef["status"] == 2 and bd["status"] == 2 and abs(ef["obj"] - bd["obj"]) <= 1e-6 * max(1.0, abs(ef["obj"]))
    checks.append((f"EF and Benders prove the same optimum ({ef['obj']:.6f}, {bd['obj']:.6f})", agree))

    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
