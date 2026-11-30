"""Numbers, tables and plotted values of the heuristic, sensitivity and X7
comparison blocks, from their job records in runs/round1, and of block X8,
from its results in runs/X8/results.

Writes
  results/round1.json            every number the paper quotes from them
  ../Manuscript/tables/r1_*.tex  table bodies
  ../Manuscript/figures/data/r1_*.dat  plotted values

Paired differences are by replication with 95 percent t intervals, and p
values are adjusted by Holm's method within each family named in the code.

    python round1.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "round1"
X8 = HERE.parent / "runs" / "X8" / "results"
TAB = HERE.parent / "Manuscript" / "tables"
DAT = HERE.parent / "Manuscript" / "figures" / "data"
CELLS = [f"rho{r:.1f}_tau{t:.2f}" for r in (0.0, 0.3, 0.6) for t in (0.05, 0.15, 0.30)]
BASE = "rho0.3_tau0.15"
NAME = {"ROUTE": "LOCAL", "EV": "TOPO-EV", "RN": "TOPO-RN", "RA": "TOPO-CVaR", "IND": "TOPO-IND",
        "RA-PAIR": "TOPO-PAIR", "SEQ-HEUR": "SEQUENTIAL"}
OUT = {}


def nm(k):
    return NAME.get(k, k)


def records(block):
    out = []
    for f in sorted((RUNS / block).glob("rep_*/*.json")):
        r = json.loads(f.read_text())
        if r.get("status") == "ok":
            out.append(r)
    return out


def tint(x):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    h = float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    p = float(stats.ttest_1samp(x, 0.0).pvalue) if n > 1 and x.std() > 0 else (1.0 if n > 1 else float("nan"))
    return dict(mean=m, lo=m - h, hi=m + h, p=p, n=n, below=int((x < 0).sum()), above=int((x > 0).sum()))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def f2(x, d=2):
    return f"{x:.{d}f}"


def fp(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def ci(t, d=2, scale=100.0):
    """Mean and the half-width of its 95 percent t interval, which is
    symmetric about the mean, in math mode."""
    m, lo, hi = t["mean"] * scale, t["lo"] * scale, t["hi"] * scale
    h = (hi - lo) / 2
    if abs(m - (lo + hi) / 2) > 1e-9 * max(1.0, abs(m)):
        raise ValueError(f"interval not symmetric: {m}, {lo}, {hi}")
    return f"${m:+.{d}f}\\pm{h:.{d}f}$"


def thousands(n):
    """An integer with a TeX thousands separator, 3{,}200."""
    return f"{int(n):,}".replace(",", "{,}")


def cell_tex(c):
    rho, tau = c.split("_")
    return f"{rho[3:]} & {tau[3:]}"


# ------------------------------------------------------------------ block B
def block_b():
    recs = records("B")
    if not recs:
        return
    plans = ["ROUTE", "GRAPH-COUNT", "GRAPH-IMPACT", "DIVERSITY", "SEQ-HEUR", "EV", "RN", "IND", "RA",
             "TOPO-A+LOCAL-R", "LOCAL-A+TOPO-R", "SEQ-OPT"]
    by = {c: [r["result"]["plans"] for r in recs if r["cell"] == c] for c in CELLS}
    res = {}
    for c in CELLS:
        rows = by[c]
        res[c] = {nm(k): {m: float(np.mean([p[k][m] for p in rows if k in p])) for m in
                          ("p_systemic", "wrong_per_run", "cvar", "p_clean", "eff_models", "same_model_arc_share",
                           "n_reviews")} for k in plans if k in rows[0]}
        res[c]["n"] = len(rows)
    OUT["B_means"] = res
    # paired tests: TOPO-CVaR against every other plan, per cell, Holm within the block
    fam = []
    for c in CELLS:
        rows = by[c]
        for k in plans:
            if k == "RA" or k not in rows[0]:
                continue
            fam.append((c, nm(k), tint([p["RA"]["p_systemic"] - p[k]["p_systemic"] for p in rows])))
    adj = holm([t["p"] for _, _, t in fam])
    OUT["B_paired"] = {f"{c}|TOPO-CVaR-{k}": dict(t, p_holm=float(a)) for (c, k, t), a in zip(fam, adj)}
    # secondary outcomes at the base setting: TOPO-CVaR against the two sequential comparators
    rows = by[BASE]
    OUT["B_secondary"] = {f"TOPO-CVaR-{nm(k)}|{m}": tint([p["RA"][m] - p[k][m] for p in rows])
                          for k in ("SEQ-OPT", "SEQ-HEUR") for m in ("wrong_per_run", "p_clean", "risk_obj")}
    # decomposition along LOCAL, TOPO-EV, TOPO-RN, TOPO-CVaR
    dec = {}
    for c in CELLS:
        m = res[c]
        tot = m["LOCAL"]["p_systemic"] - m["TOPO-CVaR"]["p_systemic"]
        dec[c] = dict(ev=(m["LOCAL"]["p_systemic"] - m["TOPO-EV"]["p_systemic"]) / tot,
                      rn=(m["TOPO-EV"]["p_systemic"] - m["TOPO-RN"]["p_systemic"]) / tot,
                      ra=(m["TOPO-RN"]["p_systemic"] - m["TOPO-CVaR"]["p_systemic"]) / tot)
    OUT["B_decomposition"] = dec
    # kappa chosen
    OUT["B_kappa"] = {c: dict(div=[p["DIVERSITY"]["kappa"] for p in by[c]], seq=[p["SEQ-HEUR"]["kappa"] for p in by[c]])
                      for c in CELLS}
    # table: nine settings
    lines = []
    for c in CELLS:
        m = res[c]
        tl = OUT["B_paired"][f"{c}|TOPO-CVaR-LOCAL"]
        ts = OUT["B_paired"][f"{c}|TOPO-CVaR-SEQUENTIAL"]
        lines.append(f"{cell_tex(c)} & {100 * m['LOCAL']['p_systemic']:.2f} & {100 * m['TOPO-EV']['p_systemic']:.2f} & "
                     f"{100 * m['TOPO-RN']['p_systemic']:.2f} & {100 * m['TOPO-CVaR']['p_systemic']:.2f} & "
                     f"{100 * m['SEQUENTIAL']['p_systemic']:.2f} & {ci(tl)} & {ci(ts)} & {ts['below']}\\\\")
    (TAB / "r1_cells.tex").write_text("\n".join(lines) + "\n")
    # table: base setting, every plan
    lines = []
    for k in ["LOCAL", "GRAPH-COUNT", "GRAPH-IMPACT", "DIVERSITY", "SEQUENTIAL", "TOPO-EV", "TOPO-RN", "TOPO-IND",
              "TOPO-CVaR", "SEQ-OPT"]:
        m = res[BASE][k]
        t = OUT["B_paired"].get(f"{BASE}|TOPO-CVaR-{k}")
        lines.append(f"{k} & {100 * m['p_systemic']:.2f} & {m['wrong_per_run']:.2f} & {m['cvar']:.2f} & "
                     f"{100 * m['p_clean']:.1f} & {m['eff_models']:.2f} & {100 * m['same_model_arc_share']:.1f} & "
                     f"{m['n_reviews']:.1f} & " + (ci(t) if t else "") + "\\\\")
    (TAB / "r1_base.tex").write_text("\n".join(lines) + "\n")
    # table: crossed variants
    lines = []
    for c in CELLS:
        m = res[c]
        vals = [m[k]["p_systemic"] for k in ("LOCAL", "TOPO-A+LOCAL-R", "LOCAL-A+TOPO-R", "TOPO-CVaR", "SEQ-OPT")]
        lines.append(f"{cell_tex(c)} & " + " & ".join(f"{100 * v:.2f}" for v in vals) + "\\\\")
    (TAB / "r1_crossed.tex").write_text("\n".join(lines) + "\n")
    # exceedance curves and thresholds at the base setting
    n = 40
    ex = {}
    for k in ["ROUTE", "EV", "RN", "RA", "SEQ-HEUR", "GRAPH-IMPACT", "DIVERSITY"]:
        hs = np.array([p[k]["test_hist"] for p in by[BASE]], float)
        surv = np.array([[h[t:].sum() / h.sum() for t in range(n + 1)] for h in hs])
        ex[nm(k)] = surv.mean(axis=0)
    rows = ["t " + " ".join(k.replace("-", "") for k in ex)]
    for t in range(1, 25):
        rows.append(f"{t} " + " ".join(f"{max(ex[k][t], 1e-6):.6f}" for k in ex))
    (DAT / "r1_exceedance.dat").write_text("\n".join(rows) + "\n")
    thr = {}
    for share, t in ((0.10, 4), (0.20, 8), (0.25, 10), (0.40, 16)):
        thr[f"{share:.2f}"] = {k: float(ex[k][t]) for k in ex}
        diffs = []
        for p in by[BASE]:
            h_ra = np.array(p["RA"]["test_hist"], float)
            h_lo = np.array(p["ROUTE"]["test_hist"], float)
            h_sq = np.array(p["SEQ-HEUR"]["test_hist"], float)
            diffs.append((h_ra[t:].sum() / h_ra.sum() - h_lo[t:].sum() / h_lo.sum(),
                          h_ra[t:].sum() / h_ra.sum() - h_sq[t:].sum() / h_sq.sum()))
        d = np.array(diffs)
        thr[f"{share:.2f}"]["TOPO-CVaR-LOCAL"] = tint(d[:, 0])
        thr[f"{share:.2f}"]["TOPO-CVaR-SEQUENTIAL"] = tint(d[:, 1])
    OUT["thresholds"] = thr
    lines = []
    for share, t in ((0.10, 4), (0.20, 8), (0.25, 10), (0.40, 16)):
        th = thr[f"{share:.2f}"]
        lines.append(f"{int(share * 100)} & {t} & " + " & ".join(f"{100 * th[k]:.2f}" for k in
                     ("LOCAL", "TOPO-EV", "TOPO-RN", "TOPO-CVaR", "SEQUENTIAL"))
                     + f" & {ci(th['TOPO-CVaR-LOCAL'])} & {ci(th['TOPO-CVaR-SEQUENTIAL'])}\\\\")
    (TAB / "r1_thresholds.tex").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------- block B2
def block_b2():
    recs = records("B2")
    if not recs:
        return
    cells = [f"qdiff{q:.2f}_{c}" for c in ("gaussian", "t") for q in (0.45, 0.70, 0.95)]
    fam, res = [], {}
    for c in cells:
        rows = [r["result"]["plans"] for r in recs if r["cell"] == c]
        res[c] = {nm(k): float(np.mean([p[k]["p_systemic"] for p in rows])) for k in
                  ("ROUTE", "EV", "RA", "RA-PAIR", "GRAPH-IMPACT", "DIVERSITY", "SEQ-HEUR")}
        res[c]["kappa_seq"] = [p["SEQ-HEUR"]["kappa"] for p in rows]
        res[c]["same_share_pair"] = float(np.mean([p["RA-PAIR"]["same_model_arc_share"] for p in rows]))
        res[c]["same_share_seq"] = float(np.mean([p["SEQ-HEUR"]["same_model_arc_share"] for p in rows]))
        fam.append((c, "SEQUENTIAL", tint([p["RA-PAIR"]["p_systemic"] - p["SEQ-HEUR"]["p_systemic"] for p in rows])))
        fam.append((c, "TOPO-CVaR", tint([p["RA-PAIR"]["p_systemic"] - p["RA"]["p_systemic"] for p in rows])))
    adj = holm([t["p"] for _, _, t in fam])
    OUT["B2_means"] = res
    OUT["B2_paired"] = {f"{c}|TOPO-PAIR-{k}": dict(t, p_holm=float(a)) for (c, k, t), a in zip(fam, adj)}
    lines = []
    for c in cells:
        q, cop = c.split("_")
        m = res[c]
        t = OUT["B2_paired"][f"{c}|TOPO-PAIR-SEQUENTIAL"]
        lines.append(f"{'Gaussian' if cop == 'gaussian' else '$t$'} & {q[5:]} & {100 * m['LOCAL']:.2f} & "
                     f"{100 * m['TOPO-CVaR']:.2f} & {100 * m['SEQUENTIAL']:.2f} & {100 * m['TOPO-PAIR']:.2f} & "
                     f"{ci(t)} & {fp(t['p_holm'])} & ${np.median(m['kappa_seq']):+.3f}$\\\\")
    (TAB / "r1_pairs.tex").write_text("\n".join(lines) + "\n")



# ----------------------------------------------------------------- block LA
def block_la():
    recs = records("LA")
    if not recs:
        return
    b = {r["rep"]: r["result"]["plans"] for r in records("B") if r["cell"] == BASE}
    grid = {}
    for r in recs:
        p = r["result"]["plans"]["TOPO-CVaR"]
        grid.setdefault(r["rep"], {})[(r["lam"], r["alpha"])] = p
    reps = sorted(rep for rep, g in grid.items() if len(g) == 16 and rep in b)
    OUT["LA_reps"] = reps
    if not reps:
        return
    for rep in reps:
        rn = b[rep]["RN"]
        for a in (0.8, 0.9, 0.95, 0.975):
            grid[rep][(0.0, a)] = rn
    keys = sorted(grid[reps[0]])
    hist = lambda p: np.array(p["test_hist"], float)

    def cv(p, a):
        h = hist(p)
        loss = np.repeat(np.arange(len(h)), h.astype(int))
        k = (1 - a) * len(loss)
        srt = np.sort(loss)[::-1]
        full = int(np.floor(k + 1e-9))
        tot = srt[:full].sum() + ((k - full) * srt[full] if full < len(srt) else 0)
        return float(tot / k)

    heat = {}
    for key in keys:
        ps = [grid[rep][key] for rep in reps]
        heat[key] = dict(sys=float(np.mean([p["p_systemic"] for p in ps])),
                         wrong=float(np.mean([p["wrong_per_run"] for p in ps])),
                         cvar=float(np.mean([cv(p, 0.9) for p in ps])),
                         clean=float(np.mean([p["p_clean"] for p in ps])))
    OUT["LA_heat"] = {f"{k[0]:g},{k[1]:g}": v for k, v in heat.items()}
    rows = ["lam alpha li ai sys wrong cvar clean"]
    lams, alps = [0.0, 0.25, 0.5, 0.75, 1.0], [0.8, 0.9, 0.95, 0.975]
    for (lam, a), v in sorted(heat.items()):
        rows.append(f"{lam:g} {a:g} {lams.index(lam)} {alps.index(a)} {100 * v['sys']:.4f} {v['wrong']:.4f} "
                    f"{v['cvar']:.4f} {100 * v['clean']:.3f}")
    (DAT / "r1_heat.dat").write_text("\n".join(rows) + "\n")
    # Pareto: ordinary-run performance (clean runs) against tail failure (systemic failure)
    pts = [(k, v["clean"], v["sys"]) for k, v in heat.items()]
    front = [k for k, c, sy in pts if not any(c2 >= c and s2 <= sy and (c2 > c or s2 < sy) for _, c2, s2 in pts)]
    OUT["LA_front"] = [f"{k[0]:g},{k[1]:g}" for k in front]
    rows = ["lam alpha clean sys front"]
    for (k, c, sy) in sorted(pts, key=lambda t: t[1]):
        rows.append(f"{k[0]:g} {k[1]:g} {100 * c:.3f} {100 * sy:.4f} {int(k in front)}")
    (DAT / "r1_pareto.dat").write_text("\n".join(rows) + "\n")
    # validation choice per workflow, frozen, then scored on the test sample
    sel, chosen = [], []
    for rep in reps:
        k = min(keys, key=lambda kk: (grid[rep][kk].get("val_p_systemic", 9), grid[rep][kk].get("val_wrong_per_run", 9)))
        chosen.append(f"{k[0]:g},{k[1]:g}")
        sel.append((grid[rep][k]["p_systemic"], grid[rep][(0.5, 0.9)]["p_systemic"], b[rep]["RN"]["p_systemic"],
                    b[rep]["SEQ-HEUR"]["p_systemic"], b[rep]["ROUTE"]["p_systemic"]))
    a = np.array(sel)
    OUT["LA_selected"] = dict(chosen=chosen, mean=float(a[:, 0].mean()), fixed=float(a[:, 1].mean()),
                              rn=float(a[:, 2].mean()), seq=float(a[:, 3].mean()), local=float(a[:, 4].mean()),
                              vs_fixed=tint(a[:, 0] - a[:, 1]), vs_rn=tint(a[:, 0] - a[:, 2]),
                              vs_seq=tint(a[:, 0] - a[:, 3]), vs_local=tint(a[:, 0] - a[:, 4]))


# ----------------------------------------------------------------- block H3
def block_h3():
    recs = records("H3")
    if not recs:
        return
    b = [r for r in records("B") if r["cell"] in ("rho0.3_tau0.05", "rho0.3_tau0.15") and r["rep"] <= 20]
    rows_by = {}
    for r in recs:
        rows_by.setdefault(r["cell"], []).append(r["result"]["plans"])
    for r in b:
        rows_by.setdefault(f"base_tau{r['tau']:.2f}", []).append(r["result"]["plans"])
    cells = [f"{s}_tau{t:.2f}" for s in ("weak", "base", "strong") for t in (0.05, 0.15)]
    fam, res = [], {}
    for c in cells:
        rows = rows_by.get(c, [])
        if not rows:
            continue
        res[c] = {nm(k): float(np.mean([p[k]["p_systemic"] for p in rows])) for k in
                  ("ROUTE", "EV", "RN", "RA", "SEQ-HEUR", "DIVERSITY", "GRAPH-IMPACT")}
        res[c]["n"] = len(rows)
        fam.append((c, "TOPO-RN", tint([p["RA"]["p_systemic"] - p["RN"]["p_systemic"] for p in rows])))
        fam.append((c, "SEQUENTIAL", tint([p["RA"]["p_systemic"] - p["SEQ-HEUR"]["p_systemic"] for p in rows])))
    adj = holm([t["p"] for _, _, t in fam])
    OUT["H3_means"] = res
    OUT["H3_paired"] = {f"{c}|TOPO-CVaR-{k}": dict(t, p_holm=float(a)) for (c, k, t), a in zip(fam, adj)}
    lines = []
    for c in cells:
        if c not in res:
            continue
        sname, tau = c.split("_tau")
        q = {"weak": "0.6, 0.3", "base": "0.9, 0.5", "strong": "0.98, 0.8"}[sname]
        m = res[c]
        t1 = OUT["H3_paired"][f"{c}|TOPO-CVaR-TOPO-RN"]
        t2 = OUT["H3_paired"][f"{c}|TOPO-CVaR-SEQUENTIAL"]
        lines.append(f"{q} & {tau} & {100 * m['LOCAL']:.2f} & {100 * m['TOPO-RN']:.2f} & {100 * m['TOPO-CVaR']:.2f} & "
                     f"{100 * m['SEQUENTIAL']:.2f} & {ci(t1)} & {fp(t1['p_holm'])} & {ci(t2)}\\\\")
    (TAB / "r1_h3.tex").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------- block LW
def block_lw():
    recs = records("LW")
    if not recs:
        return
    res = {}
    for scheme in ("deliverables", "stage"):
        rows = [r["result"]["plans"] for r in recs if r["result"]["scheme"] == scheme]
        res[scheme] = {}
        for k in ("ROUTE", "EV", "RN", "RA", "ROUTE(all)", "EV(all)", "RN(all)", "RA(all)"):
            res[scheme][k] = dict(sys=float(np.mean([p[k]["p_systemic"] for p in rows])),
                                  wrong=float(np.mean([p[k]["wrong_per_run"] for p in rows])),
                                  **{f"loss_{e}": float(np.mean([p[k][f"eval_{e}"]["exp_loss"] for p in rows]))
                                     for e in ("all", "deliverables", "stage")},
                                  **{f"cvar_{e}": float(np.mean([p[k][f"eval_{e}"]["cvar"] for p in rows]))
                                     for e in ("all", "deliverables", "stage")})
        res[scheme]["n"] = len(rows)
        res[scheme]["RA_vs_RA(all)_sys"] = tint([p["RA"]["p_systemic"] - p["RA(all)"]["p_systemic"] for p in rows])
        res[scheme][f"RA_vs_RA(all)_loss"] = tint([p["RA"][f"eval_{scheme}"]["exp_loss"] - p["RA(all)"][f"eval_{scheme}"]["exp_loss"]
                                                  for p in rows])
    OUT["LW"] = res
    lines = []
    for scheme, label in (("deliverables", "Deliverables only"), ("stage", "Rising with stage")):
        for k, lab in (("ROUTE", "LOCAL"), ("RA", "TOPO-CVaR"), ("RA(all)", "TOPO-CVaR, unit weights")):
            m = res[scheme][k]
            lines.append(f"{label} & {lab} & {100 * m['sys']:.2f} & {m['wrong']:.2f} & {m['loss_' + scheme]:.2f} & "
                         f"{m['cvar_' + scheme]:.2f} & {m['loss_all']:.2f}\\\\")
    (TAB / "r1_weights.tex").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------- block LC
def block_lc():
    """Learning curve (block LC) and the heuristics refitted on the same
    training samples (block LCS). LOCAL and TOPO-EV do not read the
    training sample; their values on the LC workflows come from block B."""
    recs = records("LC")
    if not recs:
        return
    lcs = {(r["rep"], r["result"]["S"], r["result"]["sample"]): r["result"]["plans"] for r in records("LCS")}
    lcq = records("LCQ")
    base = {r["rep"]: r["result"]["plans"] for r in records("B") if r["cell"] == BASE}
    reps = sorted({r["rep"] for r in recs})
    L = float(np.mean([base[r]["ROUTE"]["p_systemic"] for r in reps]))
    E = float(np.mean([base[r]["EV"]["p_systemic"] for r in reps]))
    ref = dict(reps=reps, LOCAL=L, **{"TOPO-EV": E},
               **{nm(k): float(np.mean([base[r][k]["p_systemic"] for r in reps]))
                  for k in ("RN", "RA", "SEQ-HEUR", "GRAPH-IMPACT", "DIVERSITY")})
    # GRAPH-COUNT and DIVERSITY do not read the training sample: LCS must reproduce block B
    same = [abs(v[k]["p_systemic"] - base[key[0]][k]["p_systemic"]) <= 1e-12
            for key, v in lcs.items() for k in ("GRAPH-COUNT", "DIVERSITY", "ROUTE")]
    ref["LCS_reproduces_B"] = dict(checked=len(same), equal=int(sum(same)))
    res = {}
    for S in sorted({r["S"] for r in recs}):
        rs = sorted([r for r in recs if r["S"] == S], key=lambda r: (r["rep"], r["sample"]))
        out = {}
        for k in ("RN", "RA"):
            ps = [r["result"]["plans"][k] for r in rs]
            gaps = [p.get("solver_gap") for p in ps]
            out[nm(k)] = dict(train=float(np.mean([p["train_risk_obj"] for p in ps])),
                              val=float(np.mean([p["val_risk_obj"] for p in ps])),
                              test=float(np.mean([p["risk_obj"] for p in ps])),
                              sys=float(np.mean([p["p_systemic"] for p in ps])),
                              gap_proved=float(np.mean([g is not None and g <= 0.05 + 1e-12 for g in gaps])),
                              gap_median=float(np.median([g for g in gaps if g is not None])))
            # variability across independent samples of one workflow
            ham, jac = [], []
            for rep in reps:
                plans = [r["result"]["plans"][k] for r in rs if r["rep"] == rep]
                for i in range(len(plans)):
                    for j in range(i + 1, len(plans)):
                        a1, a2 = np.array(plans[i]["a"]), np.array(plans[j]["a"])
                        y1, y2 = np.array(plans[i]["y"], bool), np.array(plans[j]["y"], bool)
                        ham.append(float(np.mean(a1 != a2)))
                        u = (y1 | y2).sum()
                        jac.append(float(1 - (y1 & y2).sum() / u) if u else 0.0)
            # one-way split of the test objective: training samples within a workflow against workflows
            O = np.array([[r["result"]["plans"][k]["risk_obj"] for r in rs if r["rep"] == rep] for rep in reps])
            w = float(O.var(axis=1, ddof=1).mean())
            b = max(float(O.mean(axis=1).var(ddof=1)) - w / O.shape[1], 0.0)
            out[nm(k)].update(assign_diff=float(np.mean(ham)) if ham else None,
                              review_jaccard=float(np.mean(jac)) if jac else None,
                              var_within=w, var_between=b, sampling_share=w / (w + b) if w + b > 0 else None,
                              sd_within=float(O.std(axis=1, ddof=1).mean()))
        if all((r["rep"], S, r["sample"]) in lcs for r in rs):
            for k in ("GRAPH-IMPACT", "SEQ-HEUR"):
                ps = [lcs[(r["rep"], S, r["sample"])][k] for r in rs]
                out[nm(k)] = dict(train=float(np.mean([p["train_risk_obj"] for p in ps])),
                                  val=float(np.mean([p["val_risk_obj"] for p in ps])),
                                  test=float(np.mean([p["risk_obj"] for p in ps])),
                                  sys=float(np.mean([p["p_systemic"] for p in ps])))
            # paired by workflow: the mean over its four samples is the unit
            for k in ("SEQ-HEUR", "GRAPH-IMPACT"):
                d = [float(np.mean([r["result"]["plans"]["RA"]["p_systemic"] - lcs[(r["rep"], S, r["sample"])][k]["p_systemic"]
                                    for r in rs if r["rep"] == rep])) for rep in reps]
                out[f"TOPO-CVaR-{nm(k)}"] = tint(d)
            d = [float(np.mean([r["result"]["plans"]["RN"]["p_systemic"] - lcs[(r["rep"], S, r["sample"])]["SEQ-HEUR"]["p_systemic"]
                                for r in rs if r["rep"] == rep])) for rep in reps]
            out["TOPO-RN-SEQUENTIAL"] = tint(d)
        q = {(r["rep"], r["sample"]): r["result"]["plans"]["SEQ-OPT"] for r in lcq if r["result"]["S"] == S}
        if q and all((r["rep"], r["sample"]) in q for r in rs):
            ps = [q[(r["rep"], r["sample"])] for r in rs]
            out["SEQ-OPT"] = dict(train=float(np.mean([p["train_risk_obj"] for p in ps])),
                                  val=float(np.mean([p["val_risk_obj"] for p in ps])),
                                  test=float(np.mean([p["risk_obj"] for p in ps])),
                                  sys=float(np.mean([p["p_systemic"] for p in ps])))
            d = [float(np.mean([r["result"]["plans"]["RA"]["p_systemic"] - q[(r["rep"], r["sample"])]["p_systemic"]
                                for r in rs if r["rep"] == rep])) for rep in reps]
            out["TOPO-CVaR-SEQ-OPT"] = tint(d)
            for m in ("wrong_per_run", "risk_obj"):
                d = [float(np.mean([r["result"]["plans"]["RA"][m] - q[(r["rep"], r["sample"])][m]
                                    for r in rs if r["rep"] == rep])) for rep in reps]
                out[f"TOPO-CVaR-SEQ-OPT|{m}"] = tint(d)
        out["topology_share"] = (L - E) / (L - out["TOPO-CVaR"]["sys"])
        out["n"] = len(rs)
        res[S] = out
    OUT["LC"] = {str(S): v for S, v in res.items()}
    OUT["LC_reference"] = ref
    have_seq = all("SEQUENTIAL" in v for v in res.values())
    rows = ["S train val test sysRA sysRN sysSEQ local ev assign review"]
    for S, v in res.items():
        t, r_ = v["TOPO-CVaR"], v["TOPO-RN"]
        sq = 100 * v["SEQUENTIAL"]["sys"] if have_seq else float("nan")
        rows.append(f"{S} {t['train']:.4f} {t['val']:.4f} {t['test']:.4f} {100 * t['sys']:.4f} {100 * r_['sys']:.4f} "
                    f"{sq:.4f} {100 * L:.4f} {100 * E:.4f} {t['assign_diff'] or 0:.4f} {t['review_jaccard'] or 0:.4f}")
    (DAT / "r1_learning.dat").write_text("\n".join(rows) + "\n")
    lines = []
    for S, v in res.items():
        t = v["TOPO-CVaR"]
        lines.append(f"{thousands(S)} & {t['train']:.2f} & {t['val']:.2f} & {t['test']:.2f} & {100 * t['gap_proved']:.0f} & "
                     f"{100 * t['gap_median']:.1f} & {100 * t['assign_diff']:.1f} & {100 * t['review_jaccard']:.1f} & "
                     f"{100 * t['sampling_share']:.0f}\\\\")
    (TAB / "r1_learning.tex").write_text("\n".join(lines) + "\n")
    if have_seq:
        lines = []
        for S, v in res.items():
            dq = v["TOPO-CVaR-SEQUENTIAL"]
            lines.append(f"{thousands(S)} & {100 * v['TOPO-RN']['sys']:.2f} & {100 * v['TOPO-CVaR']['sys']:.2f} & "
                         f"{100 * v['GRAPH-IMPACT']['sys']:.2f} & {100 * v['SEQUENTIAL']['sys']:.2f} & {ci(dq)} & "
                         f"{dq['below']} of {dq['n']} & {100 * v['topology_share']:.1f}\\\\")
        (TAB / "r1_learning_plans.tex").write_text("\n".join(lines) + "\n")



# --------------------------------------------------------- blocks CS and CL
def _q(x, q):
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.quantile(x, q)) if x else float("nan")


def block_comp():
    cs, cl = records("CS"), records("CL")
    if cs:
        pairs = {}
        for r in cs:
            res = r["result"]
            pairs.setdefault((res["n"], res["S"], r["rep"]), {})[res["method"]] = res["solver"]
        check = []
        for key, d in sorted(pairs.items()):
            if "EF" in d and "BD" in d:
                ef, bd = d["EF"], d["BD"]
                both = ef["status"] == 2 and bd["status"] == 2
                check.append(dict(n=key[0], S=key[1], rep=key[2], ef_obj=ef["obj"], bd_obj=bd["obj"],
                                  ef_status=ef["status"], bd_status=bd["status"], ef_time=ef["time"], bd_time=bd["time"],
                                  agree=bool(both and abs(ef["obj"] - bd["obj"]) <= 1e-6 * max(1.0, abs(ef["obj"])))))
        OUT["CS"] = dict(pairs=check, both_optimal=sum(c["ef_status"] == 2 and c["bd_status"] == 2 for c in check),
                         agree=sum(c["agree"] for c in check), total=len(check))
    if not cl:
        return
    conf = {}
    for r in cl:
        res = r["result"]
        conf.setdefault((res["n"], res["S"]), {}).setdefault(res["method"], []).append((r["rep"], res))
    table, prof = {}, []
    for (n, S), d in sorted(conf.items()):
        row = {}
        for meth, lst in d.items():
            sv = [x["solver"] for _, x in lst]
            pl = [x["plan"] for _, x in lst]
            tot = [v["time"] + (v.get("build_time") or 0) for v in sv]
            row[meth] = dict(
                runs=len(lst), time_med=_q(tot, 0.5), time_q1=_q(tot, 0.25), time_q3=_q(tot, 0.75),
                obj_med=_q([v["obj"] for v in sv], 0.5), bound_med=_q([v["bound"] for v in sv], 0.5),
                gap_med=_q([v["gap"] for v in sv], 0.5), gap_q1=_q([v["gap"] for v in sv], 0.25),
                gap_q3=_q([v["gap"] for v in sv], 0.75), nodes_med=_q([v["nodes"] for v in sv], 0.5),
                lazy_med=_q([v.get("lazy_cuts") for v in sv], 0.5), user_med=_q([v.get("user_cuts") for v in sv], 0.5),
                mem_med=_q([v.get("max_mem_gb") for v in sv], 0.5), mem_max=max((v.get("max_mem_gb") or 0) for v in sv),
                optimal=sum(v["status"] == 2 for v in sv), time_limit=sum(v["status"] == 9 for v in sv),
                rows_med=_q([v["rows"] for v in sv], 0.5), cols_med=_q([v["cols"] for v in sv], 0.5),
                test_risk_med=_q([p_.get("risk_obj") for p_ in pl], 0.5),
                test_risk_mean=float(np.mean([p_.get("risk_obj") for p_ in pl])),
                fresh=all(v.get("fresh_session") for v in sv))
            for (rep, x) in lst:
                v = x["solver"]
                prof.append(dict(n=n, S=S, rep=rep, method=meth, gap=v["gap"], time=v["time"],
                                 t_gap={k: t for k, t in (v.get("time_to_gap") or {}).items()}))
        table[(n, S)] = row
    OUT["CL"] = {f"{n},{S}": v for (n, S), v in table.items()}
    lines = []
    for (n, S), row in table.items():
        if "EF" not in row or "BD" not in row:
            continue
        e, b = row["EF"], row["BD"]
        lines.append(f"{n} & {S:,} & {e['cols_med']:,.0f} & {e['rows_med']:,.0f} & "
                     f"{e['time_med']:.0f} & {b['time_med']:.0f} & {e['obj_med']:.2f} & {b['obj_med']:.2f} & "
                     f"{e['bound_med']:.2f} & {b['bound_med']:.2f} & {100 * e['gap_med']:.1f} & {100 * b['gap_med']:.1f} & "
                     f"{e['nodes_med']:,.0f} & {b['nodes_med']:,.0f} & {b['lazy_med']:,.0f} & {b['user_med']:,.0f} & "
                     f"{e['mem_med']:.2f} & {b['mem_med']:.2f} & {e['optimal']}/{e['time_limit']} & {b['optimal']}/{b['time_limit']} & "
                     f"{e['test_risk_med']:.2f} & {b['test_risk_med']:.2f}\\\\".replace(",", "{,}"))
    (TAB / "r1_comp.tex").write_text("\n".join(lines) + "\n")
    # performance profiles: share of instances with final gap at most g, and with a gap of 5 percent reached by t
    gaps = np.logspace(-3, 0, 31)
    rows = ["g " + " ".join(f"{m}" for m in ("EF", "BD"))]
    for g in gaps:
        vals = []
        for meth in ("EF", "BD"):
            lst = [x for x in prof if x["method"] == meth]
            vals.append(np.mean([x["gap"] <= g + 1e-12 for x in lst]) if lst else 0)
        rows.append(f"{g:.6f} " + " ".join(f"{v:.4f}" for v in vals))
    (DAT / "r1_profile_gap.dat").write_text("\n".join(rows) + "\n")

    # compact main table, full table for Online Resource 2, memory scaling
    main, full, mem = [], [], ["cols memEF memBD"]
    for (n, S), row in table.items():
        if "EF" not in row or "BD" not in row:
            continue
        e, b = row["EF"], row["BD"]
        main.append(f"{n} & {thousands(S)} & {e['cols_med'] / 1000:.1f} & {100 * e['gap_med']:.1f} & "
                    f"{100 * b['gap_med']:.1f} & {e['bound_med']:.2f} & {b['bound_med']:.2f} & {thousands(e['nodes_med'])} & "
                    f"{thousands(b['nodes_med'])} & {b['lazy_med'] / 1000:.1f}, {b['user_med'] / 1000:.1f} & "
                    f"{e['mem_med']:.2f} & {b['mem_med']:.2f} & {e['test_risk_med']:.2f} & {b['test_risk_med']:.2f}\\\\")
        for meth, v in (("EF", e), ("Benders", b)):
            full.append(f"{n} & {S:,} & {meth} & {v['time_med']:.0f} [{v['time_q1']:.0f}, {v['time_q3']:.0f}] & {v['obj_med']:.2f} & "
                        f"{v['bound_med']:.2f} & {100 * v['gap_med']:.1f} [{100 * v['gap_q1']:.1f}, {100 * v['gap_q3']:.1f}] & "
                        f"{v['nodes_med']:,.0f} & {('' if meth == 'EF' else f'{v[chr(108) + chr(97) + chr(122) + chr(121) + chr(95) + chr(109) + chr(101) + chr(100)]:,.0f}, {v[chr(117) + chr(115) + chr(101) + chr(114) + chr(95) + chr(109) + chr(101) + chr(100)]:,.0f}')} & "
                        f"{v['mem_med']:.2f} & {v['optimal']}, {v['time_limit']} & {v['test_risk_med']:.2f}\\\\".replace(",", "{,}").replace("{,} ", ", "))
        mem.append(f"{e['cols_med'] / 1000:.2f} {e['mem_med']:.4f} {b['mem_med']:.4f}")
    (TAB / "r1_comp_main.tex").write_text("\n".join(main) + "\n")
    (TAB / "esm_comp.tex").write_text("\n".join(full) + "\n")
    (DAT / "r1_mem.dat").write_text("\n".join(mem) + "\n")
    if "CS" in OUT:
        pr = OUT["CS"]["pairs"]
        OUT["CS"].update(ef_faster=sum(c["ef_time"] < c["bd_time"] for c in pr),
                         ef_time_med=float(np.median([c["ef_time"] for c in pr])),
                         bd_time_med=float(np.median([c["bd_time"] for c in pr])),
                         max_abs_diff=float(max(abs(c["ef_obj"] - c["bd_obj"]) for c in pr)))

    rows = ["t EF BD"]
    for t in (10, 30, 60, 120, 300, 600, 900, 1200, 1500, 1800):
        vals = []
        for meth in ("EF", "BD"):
            lst = [x for x in prof if x["method"] == meth]
            vals.append(np.mean([(x["t_gap"].get("0.1") is not None and x["t_gap"]["0.1"] <= t) for x in lst]) if lst else 0)
        rows.append(f"{t} " + " ".join(f"{v:.4f}" for v in vals))
    (DAT / "r1_profile_time.dat").write_text("\n".join(rows) + "\n")
    # convergence curves of one workflow at three sizes
    for (n, S), tag in (((40, 200), "small"), ((80, 800), "medium"), ((120, 3200), "large")):
        for meth in ("EF", "BD"):
            lst = [x for (rep, x) in conf.get((n, S), {}).get(meth, []) if rep == 1]
            if not lst:
                continue
            tr = [t for t in lst[0]["solver"]["trace"] if t[1] is not None and t[2] > -1e90]
            rows = ["t inc bound"] + [f"{t:.1f} {inc:.4f} {max(bd, 0):.4f}" for (t, inc, bd) in tr]
            (DAT / f"r1_conv_{tag}_{meth}.dat").write_text("\n".join(rows) + "\n")



# ----------------------------------------------------------------- block X8
ROLE_NAME = {"plan": "Plan", "ret": "Retrieve", "ext": "Extract", "ver": "Verify", "syn": "Synthesize",
             "final": "Brief"}
X8_PLANS = ["LOCAL", "GRAPH-COUNT", "GRAPH-IMPACT", "DIVERSITY", "SEQ-HEUR", "TOPO-EV", "TOPO-RN", "TOPO-CVaR",
            "TOPO-CVaR(val)", "TOPO-CVaR-PAIR", "TOPO-A+LOCAL-R", "LOCAL-A+TOPO-R", "SEQ-OPT", "ORACLE-CVaR"]


def block_x8(tau=0.15):
    f = X8 / f"x8_tau{tau:.2f}.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    out = dict(tau=tau, models=d["models"], selected=d["selected"], B=d["B"], H=d["H"])
    # propagation: training reruns, test reruns, and live test executions
    live = {}
    for nm_, obs in d["observed_live"].items():
        for rp, same, wrong in obs:
            t = live.setdefault(f"{rp}|{'same' if same else 'diff'}", [0, 0])
            t[0] += bool(wrong)
            t[1] += 1
    prop = {}
    for key in sorted(set(d["propagation_train"]) | set(d["propagation_test"])):
        tr, te, lv = d["propagation_train"].get(key, [0, 0]), d["propagation_test"].get(key, [0, 0]), live.get(key, [0, 0])
        prop[key] = dict(train=tr, test=te, live=lv)
    out["propagation"] = prop
    lines = []
    order = ["plan", "ret", "ext", "ver", "syn", "final"]
    for rp in sorted({k.split("|")[0] for k in prop}, key=lambda r: tuple(order.index(x) for x in r.split(">"))):
        cells = []
        for sd in ("same", "diff"):
            v = prop.get(f"{rp}|{sd}", dict(train=[0, 0], test=[0, 0], live=[0, 0]))
            for src in ("train", "test"):
                a, n = v[src]
                cells.append(f"{a / n:.2f} ({n})" if n else "--")
        a_, b_ = rp.split(">")
        lines.append(f"{ROLE_NAME[a_]} to {ROLE_NAME[b_].lower()} & " + " & ".join(cells) + "\\\\")
    (TAB / "r1_x8_prop.tex").write_text("\n".join(lines).replace("--", "n/a") + "\n")
    # held-out plans
    runs = d["test_runs"]
    base = {r["seed"]: r for r in runs["LOCAL"]}
    seq = {r["seed"]: r for r in runs["SEQ-HEUR"]}
    res = {}
    for k in X8_PLANS:
        if k not in runs:
            continue
        rs = runs[k]
        t = d["test"][k]
        diffs_l = [float(r["systemic"]) - float(base[r["seed"]]["systemic"]) for r in rs]
        diffs_s = [float(r["systemic"]) - float(seq[r["seed"]]["systemic"]) for r in rs]
        wl = [float(r["wrong"]) - float(base[r["seed"]]["wrong"]) for r in rs]
        ws = [float(r["wrong"]) - float(seq[r["seed"]]["wrong"]) for r in rs]
        res[k] = dict(t, predicted=d["predicted"][k]["p_systemic"], pred_wrong=d["predicted"][k]["wrong_per_run"],
                      vs_local=tint(diffs_l), vs_seq=tint(diffs_s), wrong_vs_local=tint(wl), wrong_vs_seq=tint(ws),
                      spend=d["plans"][k]["spend"], review_plan_min=d["plans"][k]["review_min"],
                      same_share=d["plans"][k]["same_share"], model_share=d["plans"][k]["model_share"],
                      reviews=int(sum(d["plans"][k]["y"])))
    out["plans"] = res
    lines = []
    for k in X8_PLANS:
        if k not in res:
            continue
        m = res[k]
        lab = {"SEQ-HEUR": "SEQUENTIAL", "TOPO-CVaR-PAIR": "TOPO-PAIR", "ORACLE-CVaR": "TOPO-CVaR fitted on test"}.get(k, k)
        vl = ci(m["vs_local"], 1) if k != "LOCAL" else ""
        lines.append(f"{lab} & {100 * m['p_systemic']:.0f} & {100 * m['predicted']:.1f} & {m['wrong_per_run']:.2f} & "
                     f"{100 * m['p_clean']:.0f} & {m['own']:.2f} & {m['inherited_same']:.2f} & {m['inherited_diff']:.2f} & "
                     f"{m['compute_s']:.0f} & {m['latency_s']:.0f} & {m['review_min']:.1f} & {vl}\\\\")
    (TAB / "r1_x8_plans.tex").write_text("\n".join(lines) + "\n")
    # calibration of instance-level predictions, pooled over the frozen plans
    pts = [row for k in X8_PLANS if k in d["calibration"] for row in d["calibration"][k]]
    pr = np.array([p_[0] for p_ in pts])
    ob = np.array([float(p_[2]) for p_ in pts])
    bins = [0, 0.05, 0.15, 0.35, 0.65, 1.0001]
    cal = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (pr >= lo) & (pr < hi)
        if sel.sum():
            cal.append(dict(lo=lo, hi=min(hi, 1.0), n=int(sel.sum()), pred=float(pr[sel].mean()), obs=float(ob[sel].mean())))
    out["calibration"] = dict(bins=cal, brier=float(np.mean((pr - ob) ** 2)),
                              base_brier=float(np.mean((ob.mean() - ob) ** 2)), n=len(pts))
    rows = ["pred obs n"] + [f"{c['pred']:.4f} {c['obs']:.4f} {c['n']}" for c in cal]
    (DAT / "r1_x8_calib.dat").write_text("\n".join(rows) + "\n")
    rows = ["pred obs plan"] + [f"{100 * res[k]['predicted']:.3f} {100 * res[k]['p_systemic']:.3f} {i}"
                                for i, k in enumerate(X8_PLANS) if k in res]
    (DAT / "r1_x8_plans.dat").write_text("\n".join(rows) + "\n")
    # error rates by role and model
    p_ = np.array(d["estimates"]["p"])
    import collections
    roles = ["plan"] + ["ret"] * 8 + ["ext"] * 8 + ["ver"] * 8 + ["syn"] * 4 + ["final"]
    pr_ = collections.defaultdict(list)
    for i, r_ in enumerate(roles):
        pr_[r_].append(p_[i])
    out["p_by_role"] = {r_: np.mean(v, axis=0).tolist() for r_, v in pr_.items()}
    out["cost_by_role"] = {r_: np.mean([d["estimates"]["c"][i] for i, rr in enumerate(roles) if rr == r_], axis=0).tolist()
                           for r_ in pr_}
    out["review_minutes_by_role"] = {r_: float(np.mean([d["estimates"]["h"][i] for i, rr in enumerate(roles) if rr == r_]))
                                     for r_ in pr_}

    if abs(tau - 0.15) < 1e-9:
        models = d["models"]
        short = {"gemma2:9b": "Gemma 2", "mistral:7b": "Mistral", "qwen2.5:7b": "Qwen2.5", "phi4-mini:latest": "Phi-4-mini"}
        lines = []
        for r_ in ("plan", "ret", "ext", "ver", "syn", "final"):
            pr_r = out["p_by_role"][r_]
            cr_r = out["cost_by_role"][r_]
            lines.append(f"{ROLE_NAME[r_]} & " + " & ".join(f"{100 * v:.1f}" for v in pr_r) + " & "
                         + " & ".join(f"{v:.1f}" for v in cr_r) + f" & {out['review_minutes_by_role'][r_]:.2f}\\\\")
        (TAB / "esm_x8_rates.tex").write_text("\n".join(lines) + "\n")
        lines = []
        for rp in ("plan>ret", "plan>ext", "plan>ver", "ret>ver", "ver>syn"):
            pair = d["estimates"]["counts"][rp]["pair"]
            a_, b_ = rp.split(">")
            for i, mi in enumerate(models):
                cells = []
                for j in range(len(models)):
                    num, den = pair[i * len(models) + j]
                    cells.append(f"{num / den:.2f} ({den})" if den else "n/a")
                lab = f"{ROLE_NAME[a_]} to {ROLE_NAME[b_].lower()}" if i == 0 else ""
                lines.append(f"{lab} & {short.get(mi, mi)} & " + " & ".join(cells) + "\\\\")
            lines.append("\\addlinespace")
        (TAB / "esm_x8_pairs.tex").write_text("\n".join(lines[:-1]) + "\n")
    OUT[f"X8_tau{tau:.2f}"] = out



def figure_series():
    """Means and 95 percent half-widths per setting for Figures 2 and 5."""
    recs = records("B")
    if recs:
        for tau in (0.05, 0.15, 0.30):
            rows = ["x rho LOCAL LOCALh TOPOEV TOPOEVh TOPORN TOPORNh TOPOIND TOPOINDh TOPOCVaR TOPOCVaRh SEQ SEQh"]
            for xi, rho in enumerate((0.0, 0.3, 0.6)):
                c = f"rho{rho:.1f}_tau{tau:.2f}"
                ps = [r["result"]["plans"] for r in recs if r["cell"] == c]
                vals = []
                for k in ("ROUTE", "EV", "RN", "IND", "RA", "SEQ-HEUR"):
                    if k not in ps[0]:
                        vals += ["nan", "nan"]
                        continue
                    x = np.array([p[k]["p_systemic"] for p in ps]) * 100
                    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
                    vals += [f"{x.mean():.4f}", f"{h:.4f}"]
                rows.append(f"{xi} {rho:g} " + " ".join(vals))
            (DAT / f"r1_sys_tau{int(round(tau * 100)):03d}.dat").write_text("\n".join(rows) + "\n")
    recs = records("B2")
    if recs:
        for cop in ("gaussian", "t"):
            rows = ["q LOCAL LOCALh TOPOEV TOPOEVh TOPOCVaR TOPOCVaRh TOPOCVaRsame TOPOPAIR TOPOPAIRh TOPOPAIRsame SEQ SEQh SEQsame"]
            for q in (0.45, 0.70, 0.95):
                ps = [r["result"]["plans"] for r in recs if r["cell"] == f"qdiff{q:.2f}_{cop}"]
                vals = []
                for k, same in (("ROUTE", False), ("EV", False), ("RA", True), ("RA-PAIR", True), ("SEQ-HEUR", True)):
                    x = np.array([p[k]["p_systemic"] for p in ps]) * 100
                    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
                    vals += [f"{x.mean():.4f}", f"{h:.4f}"]
                    if same:
                        vals.append(f"{100 * np.mean([p[k]['same_model_arc_share'] for p in ps]):.3f}")
                rows.append(f"{q:.2f} " + " ".join(vals))
            (DAT / f"r1_x2_{cop}.dat").write_text("\n".join(rows) + "\n")



def esm_x456():
    """Online Resource 2, Table S2: setting means of blocks X4 to X6 from the
    campaign's summary tables."""
    import csv
    camp = HERE.parent / "tables"
    lines = []
    label = {"loss_all": "every output", "loss_deliverables": "deliverables only", "caps": "caps 2, 1, 0.5\\%"}
    for blk in ("X4", "X5", "X6"):
        f = camp / f"{blk}_summary.csv"
        if not f.exists():
            continue
        rows = list(csv.DictReader(open(f)))
        for r in rows:
            cell = label.get(r["cell"])
            if cell is None:
                base, _, rho = r["cell"].partition("_rho")
                cell = f"{base.replace('_', ' ')}, $\\rho={rho}$" if rho else base.replace("_", " ")
            lines.append(f"{blk} & {cell} & {nm(r['plan']).replace('RA-CAP', 'TOPO-CAP ')} & {100 * float(r['p_systemic']):.2f} & "
                         f"{float(r['wrong_per_run']):.2f} & {float(r['risk_obj']):.2f} & {float(r['eff_models']):.2f} & "
                         f"{100 * float(r['same_model_arc_share']):.1f} & {float(r['n_reviews']):.1f}\\\\")
    (TAB / "esm_x456.tex").write_text("\n".join(lines) + "\n")



def x8_combined():
    """Table of the main X8 plans at review shares 0.05, 0.15 and 0.30."""
    rows, lat = [], []
    keep = [("LOCAL", "LOCAL"), ("GRAPH-IMPACT", "GRAPH-IMPACT"), ("SEQ-HEUR", "SEQUENTIAL"), ("TOPO-EV", "TOPO-EV"),
            ("TOPO-RN", "TOPO-RN"), ("TOPO-CVaR", "TOPO-CVaR"), ("TOPO-CVaR(val)", "TOPO-CVaR, tuned"),
            ("TOPO-CVaR-PAIR", "TOPO-PAIR"), ("ORACLE-CVaR", "Test-fitted")]
    for tau in (0.05, 0.15, 0.30):
        o = OUT.get(f"X8_tau{tau:.2f}")
        if not o:
            continue
        rows.append(f"$\\tau={tau:.2f}$" + " &" * 8 + "\\\\")
        for k, lab in keep:
            m = o["plans"][k]
            vl = "" if k == "LOCAL" else ci(m["wrong_vs_local"], 2, 1.0)
            rows.append(f"{lab} & {100 * m['p_systemic']:.0f} & {m['wrong_per_run']:.2f} & {vl} & "
                        f"{m['own']:.2f} & {m['inherited_same']:.2f} & {m['inherited_diff']:.2f} & "
                        f"{m['compute_s']:.0f} & {m['review_min']:.1f}\\\\")
            lat.append(m["latency_s"])
        rows.append("\\addlinespace")
    (TAB / "r1_x8_plans.tex").write_text("\n".join(rows[:-1]) + "\n")
    OUT["X8_latency_range"] = [float(min(lat)), float(max(lat))] if lat else None

    # Figure 9 data pooled over the three review shares
    pts, cal_pr, cal_ob = [], [], []
    for tau in (0.05, 0.15, 0.30):
        f = X8 / f"x8_tau{tau:.2f}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        for k, _ in keep:
            pts.append((tau, 100 * d["predicted"][k]["p_systemic"], 100 * d["test"][k]["p_systemic"]))
            for row in d["calibration"][k]:
                cal_pr.append(row[0])
                cal_ob.append(float(row[2]))
    (DAT / "r1_x8_plans.dat").write_text("tau pred obs\n" + "\n".join(f"{t:.2f} {a:.3f} {b:.3f}" for t, a, b in pts) + "\n")
    pr, ob = np.array(cal_pr), np.array(cal_ob)
    bins = [0, 0.05, 0.35, 0.65, 0.95, 1.0001]
    cal = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (pr >= lo) & (pr < hi)
        if sel.sum():
            cal.append(dict(lo=lo, hi=min(hi, 1.0), n=int(sel.sum()), pred=float(pr[sel].mean()), obs=float(ob[sel].mean())))
    OUT["X8_calibration_pooled"] = dict(bins=cal, brier=float(np.mean((pr - ob) ** 2)), base_brier=float(np.mean((ob.mean() - ob) ** 2)),
                                        n=len(pr), plans_points=pts)
    (DAT / "r1_x8_calib.dat").write_text("pred obs n\n" + "\n".join(f"{c['pred']:.4f} {c['obs']:.4f} {c['n']}" for c in cal) + "\n")



def block_h3b():
    """TOPO-CVaR with alpha chosen on validation between 0.9 and 0.975
    (lambda 0.5) in each propagation-strength cell, paired with TOPO-RN and
    SEQUENTIAL on the same workflows and samples."""
    recs = records("H3B")
    if not recs:
        return
    h3 = {(r["cell"], r["rep"]): r["result"]["plans"] for r in records("H3")}
    b = {(r["cell"], r["rep"]): r["result"]["plans"] for r in records("B")}
    la = {(r["rep"], r["lam"], r["alpha"]): r["result"]["plans"]["TOPO-CVaR"] for r in records("LA")}
    hb = {(r["cell"].rsplit("_a", 1)[0], r["rep"]): r["result"]["plans"]["TOPO-CVaR"] for r in recs}
    cells = [f"{s_}_tau{t:.2f}" for s_ in ("weak", "base", "strong") for t in (0.05, 0.15)]
    res, fam = {}, []
    for c in cells:
        rows = []
        for rep in range(1, 21):
            if c.startswith("base"):
                bc = f"rho0.3_tau{c.split('tau')[1]}"
                if (bc, rep) not in b:
                    continue
                pl = b[(bc, rep)]
                a9 = la.get((rep, 0.5, 0.9)) if c.endswith("0.15") else pl["RA"]
                a975 = la.get((rep, 0.5, 0.975)) if c.endswith("0.15") else hb.get((c, rep))
                rn, seq = pl["RN"], pl["SEQ-HEUR"]
            else:
                if (c, rep) not in h3:
                    continue
                pl = h3[(c, rep)]
                a9, a975, rn, seq = pl["RA"], hb.get((c, rep)), pl["RN"], pl["SEQ-HEUR"]
            if a9 is None or a975 is None or "val_p_systemic" not in a9 or "val_p_systemic" not in a975:
                continue
            ch = min((a9, a975), key=lambda x: (x["val_p_systemic"], x["val_wrong_per_run"]))
            rows.append(dict(tuned=ch["p_systemic"], a975=a975["p_systemic"], a9=a9["p_systemic"], rn=rn["p_systemic"],
                             seq=seq["p_systemic"], chose975=ch is a975))
        if not rows:
            continue
        arr = lambda k: np.array([r_[k] for r_ in rows])
        res[c] = dict(n=len(rows), tuned=float(arr("tuned").mean()), a975=float(arr("a975").mean()), a9=float(arr("a9").mean()),
                      rn=float(arr("rn").mean()), seq=float(arr("seq").mean()), chose975=int(sum(r_["chose975"] for r_ in rows)))
        fam.append((c, "TOPO-RN", tint(arr("tuned") - arr("rn"))))
        fam.append((c, "SEQUENTIAL", tint(arr("tuned") - arr("seq"))))
    adj = holm([t["p"] for _, _, t in fam]) if fam else []
    OUT["H3_tuned"] = res
    OUT["H3_tuned_paired"] = {f"{c}|tuned-{k}": dict(t, p_holm=float(a)) for (c, k, t), a in zip(fam, adj)}
    lines = []
    for c in cells:
        if c not in res:
            continue
        sname, tau = c.split("_tau")
        q = {"weak": "0.6, 0.3", "base": "0.9, 0.5", "strong": "0.98, 0.8"}[sname]
        m = res[c]
        t1 = OUT["H3_tuned_paired"][f"{c}|tuned-TOPO-RN"]
        t2 = OUT["H3_tuned_paired"][f"{c}|tuned-SEQUENTIAL"]
        lines.append(f"{q} & {tau} & {100 * m['rn']:.2f} & {100 * m['a9']:.2f} & {100 * m['tuned']:.2f} & {100 * m['seq']:.2f} & "
                     f"{ci(t1)} & {fp(t1['p_holm'])} & {ci(t2)} & {fp(t2['p_holm'])}\\\\")
    (TAB / "r1_h3.tex").write_text("\n".join(lines) + "\n")


def block_b2w():
    """Block B2W: the heuristics of block B2 with kappa down to -1. TOPO-PAIR
    minus SEQUENTIAL by cell, the kappa chosen, and how far the same-model
    share of SEQUENTIAL's plans still moves below kappa -0.3."""
    recs = records("B2W")
    if not recs:
        return
    by = {}
    for r in recs:
        by.setdefault(r["cell"], []).append(r)
    res, shares, same_plan = {}, [], 0
    for c, rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["rep"])
        d = [r["result"]["plans"]["RA-PAIR"]["p_systemic"] - r["result"]["plans"]["SEQ-HEUR"]["p_systemic"] for r in rs]
        res[c] = dict(n=len(rs), seq=float(np.mean([r["result"]["plans"]["SEQ-HEUR"]["p_systemic"] for r in rs])),
                      pair=float(np.mean([r["result"]["plans"]["RA-PAIR"]["p_systemic"] for r in rs])),
                      kappa_median=float(np.median([r["result"]["plans"]["SEQ-HEUR"]["kappa"] for r in rs])),
                      kappa_min=float(min(r["result"]["plans"]["SEQ-HEUR"]["kappa"] for r in rs)),
                      pair_minus_seq=tint(d))
        if not c.startswith("qdiff0.45"):
            for r in rs:
                g = {e["kappa"]: e for e in r["result"]["kappa_grid"]}
                shares.append([g[k]["seq_same_model_arc_share"] for k in (-0.3, -0.5, -1.0)])
                same_plan += abs(g[-0.5]["seq_p_systemic"] - g[-1.0]["seq_p_systemic"]) < 1e-12
    sh = np.array(shares)
    OUT["B2W"] = dict(cells=res, same_share_at=dict(zip(("-0.3", "-0.5", "-1"), map(float, sh.mean(axis=0)))),
                      same_plan_at_half_and_one=int(same_plan), jobs_checked=len(sh))


def block_totals():
    """Records, job-hours (sum of job wall times) and elapsed hours (first
    start to last finish) of every block in runs/round1 and of X1 to X6."""
    from datetime import datetime
    out = {}
    for blk in ("B", "B2", "B2W", "LA", "H3", "H3B", "LW", "LC", "LCS", "LCQ", "CS", "CL"):
        recs = records(blk)
        if not recs:
            continue
        t0 = min(datetime.fromisoformat(r["started"]) for r in recs)
        t1 = max(datetime.fromisoformat(r["finished"]) for r in recs)
        out[blk] = dict(records=len(recs), job_hours=sum(r["wall"] for r in recs) / 3600,
                        elapsed_hours=(t1 - t0).total_seconds() / 3600, first=t0.isoformat(), last=t1.isoformat(),
                        workers=len({r["worker"] for r in recs}))
    out["all"] = dict(records=sum(v["records"] for v in out.values()),
                      job_hours=sum(v["job_hours"] for v in out.values()))

    def group(keys):
        t0 = min(datetime.fromisoformat(out[k]["first"]) for k in keys if k in out)
        t1 = max(datetime.fromisoformat(out[k]["last"]) for k in keys if k in out)
        return dict(records=sum(out[k]["records"] for k in keys if k in out),
                    job_hours=sum(out[k]["job_hours"] for k in keys if k in out),
                    elapsed_hours=(t1 - t0).total_seconds() / 3600)
    out["X7"] = group(("CS", "CL"))
    out["analyses"] = group(("B", "B2", "B2W", "LA", "H3", "H3B", "LW", "LC", "LCS", "LCQ"))
    # blocks X1 to X6, from the campaign's job records
    camp = HERE.parent / "runs"
    recs = []
    for blk in ("X1", "X2", "X3", "X4", "X5", "X6"):
        for f in sorted((camp / blk).glob("rep_*/*.json")):
            r = json.loads(f.read_text())
            if isinstance(r, dict) and "wall" in r:
                recs.append(r)
    if recs:
        t0 = min(datetime.fromisoformat(r["started"]) for r in recs)
        t1 = max(datetime.fromisoformat(r["finished"]) for r in recs)
        out["X1-X6"] = dict(records=len(recs), job_hours=sum(r["wall"] for r in recs) / 3600,
                            elapsed_hours=(t1 - t0).total_seconds() / 3600,
                            mip_solves=sum(r.get("n_mip", 0) for r in recs), ev_solves=sum(r.get("n_ev", 0) for r in recs))
    OUT["totals"] = out


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    DAT.mkdir(parents=True, exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    for f in (block_b, block_b2, block_la, block_h3, block_lw, block_lc, block_comp, figure_series, esm_x456, block_h3b, block_b2w, block_totals):
        f()
    for tau in (0.05, 0.30, 0.15):
        block_x8(tau)
    x8_combined()
    (HERE / "results" / "round1.json").write_text(json.dumps(OUT, indent=1, default=float) + "\n")
    print("wrote", ", ".join(OUT))


if __name__ == "__main__":
    main()
