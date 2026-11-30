"""Build Online Resource 1 from the recorded runs, without running a solver or
a language model."""
import csv
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT
R1 = ROOT / "runs" / "round1"
X8 = ROOT / "runs" / "X8" / "results"


def number_or_text(value):
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def main():
    destination = ROOT / "Submission" / "ESM_1.xlsx"
    book = Workbook()
    cover = book.active
    cover.title = "Guide"
    for row in [
        ("Online Resource 1", "Topology-Aware Model Assignment and Human Oversight for Limiting Error Cascades in AI-Agent Workflows"),
        ("Journal", "Autonomous Agents and Multi-Agent Systems"),
        ("Authors", "Muting Ma and Jiaqi Gong"),
        ("Correspondence", "Jiaqi Gong (jiaqi.gong@ua.edu) and Muting Ma (mma10@ua.edu), The University of Alabama, Tuscaloosa, AL, USA"),
        ("X1 to X6", "Plan means by experimental setting. n is the replication count."),
        ("X7", "EF and Benders from one start, two threads, seed 0 and a fresh solver session, one row per solve."),
        ("Baselines", "Means of the graph-aware, diversity-aware, sequential and crossed plans on the X1 workflows."),
        ("Model pairs", "Means of the heuristics and stored plans on the X2 settings, kappa allowed to be negative."),
        ("Weights grid", "TOPO-CVaR means over lambda and alpha at the base setting, 20 workflows."),
        ("Propagation strength", "TOPO-RN, TOPO-CVaR and the heuristics at weak, base and strong pass-through."),
        ("Loss weights", "Plans fitted with deliverable-only or stage-rising weights, scored under each scheme."),
        ("Sample size", "TOPO-RN and TOPO-CVaR fitted on 100 to 3,200 scenarios, four independent samples each, with GRAPH-IMPACT and SEQUENTIAL refitted on the same samples (LCS) and SEQ-OPT at 1,000 (LCQ)."),
        ("Sample size pairs", "Paired differences by workflow, the mean of its four samples being the unit, at each sample size."),
        ("Tuned tail level", "TOPO-CVaR with alpha chosen on validation between 0.9 and 0.975 in the propagation-strength cells."),
        ("X8 plans", "Frozen plans executed live on the 100 X8 test instances at review shares 0.05, 0.15 and 0.30."),
        ("Test samples", "50,000 scenarios per job in X1 to X6 and in the heuristic and sensitivity analyses, 20,000 in X7, 100 instances in X8."),
        ("Units", "Probabilities and shares are fractions. Solver times are seconds."),
        ("Loss", "exp_loss is weighted loss. wrong_per_run counts all released wrong outputs."),
        ("Risk", "cvar is the worst-decile mean loss. risk_obj averages exp_loss and cvar."),
        ("Missing values", "A blank cell means the statistic is inapplicable or was not recorded."),
        ("Paired tests", "Within-workflow differences, pointwise 95% intervals, and Holm-adjusted p values."),
        ("Model sizes", "Variables and constraints of every extensive form built in X7."),
        ("Protocol checks", "Planning comparisons specified before the X1 to X6 experiments and their observed outcomes."),
    ]:
        cover.append(row)
    for name, filename in [(f"X{i}", f"X{i}_summary.csv") for i in range(1, 7)] + [
        ("Paired tests", "paired.csv"), ("Protocol checks", "expectations.csv")
    ]:
        sheet = book.create_sheet(name)
        with (RUN / "tables" / filename).open(newline="") as source:
            reader = csv.DictReader(source)
            columns = [field for field in reader.fieldnames if field not in {"solver_gap", "share_gap_le_5pct"}]
            sheet.append(columns)
            for row in reader:
                if name == "X7" and row["cell"].endswith("_PI"):
                    continue
                if name == "Protocol checks" and row["block"] == "X7":
                    continue
                sheet.append([number_or_text(row[field]) for field in columns])
    x7 = book.create_sheet("X7")
    x7.append(["Replication", "Tasks", "Training scenarios", "Method", "Status", "Seconds", "Incumbent", "Bound", "Gap",
               "Nodes", "Lazy cuts", "User cuts", "Peak memory (GB)", "Test risk_obj", "Test p_systemic"])
    sizes = book.create_sheet("Model sizes")
    sizes.append(["Replication", "Tasks", "Training scenarios", "Variables", "Constraints"])
    for block in ("CS", "CL"):
        for path in sorted((R1 / block).glob("rep_*/*.json")):
            job = json.loads(path.read_text())
            res, sv = job["result"], job["result"]["solver"]
            pl = res.get("plan") or {}
            x7.append([job["rep"], res["n"], res["S"], res["method"], sv["status"], sv["time"], sv["obj"], sv["bound"],
                       sv["gap"], sv["nodes"], sv.get("lazy_cuts"), sv.get("user_cuts"), sv.get("max_mem_gb"),
                       pl.get("risk_obj"), pl.get("p_systemic")])
            if res["method"] == "EF":
                sizes.append([job["rep"], res["n"], res["S"], sv["cols"], sv["rows"]])
    r1 = json.loads((ROOT / "Analysis" / "results" / "round1.json").read_text())
    measures = ["p_systemic", "wrong_per_run", "cvar", "p_clean", "eff_models", "same_model_arc_share", "n_reviews"]
    sheet = book.create_sheet("Baselines")
    sheet.append(["Setting", "Plan"] + measures)
    for cell, plans in r1.get("B_means", {}).items():
        for plan, m in plans.items():
            if isinstance(m, dict):
                sheet.append([cell, plan] + [m.get(k) for k in measures])
    sheet = book.create_sheet("Model pairs")
    sheet.append(["Setting", "Plan", "p_systemic"])
    for cell, plans in r1.get("B2_means", {}).items():
        for plan, v in plans.items():
            if isinstance(v, float):
                sheet.append([cell, plan, v])
    sheet = book.create_sheet("Weights grid")
    sheet.append(["lambda, alpha", "p_systemic", "wrong_per_run", "cvar", "p_clean"])
    for key, v in r1.get("LA_heat", {}).items():
        sheet.append([key, v["sys"], v["wrong"], v["cvar"], v["clean"]])
    sheet = book.create_sheet("Propagation strength")
    sheet.append(["Setting", "Plan", "p_systemic"])
    for cell, plans in r1.get("H3_means", {}).items():
        for plan, v in plans.items():
            if plan != "n":
                sheet.append([cell, plan, v])
    sheet = book.create_sheet("Loss weights")
    sheet.append(["Scheme", "Plan", "p_systemic", "wrong_per_run", "loss_all", "loss_deliverables", "loss_stage"])
    for scheme, plans in r1.get("LW", {}).items():
        for plan, m in plans.items():
            if isinstance(m, dict) and "sys" in m:
                sheet.append([scheme, plan, m["sys"], m["wrong"], m["loss_all"], m["loss_deliverables"], m["loss_stage"]])
    sheet = book.create_sheet("Sample size")
    cols = ["train", "val", "test", "sys", "gap_proved", "gap_median", "assign_diff", "review_jaccard", "sampling_share",
            "sd_within"]
    sheet.append(["Training scenarios", "Plan", "train risk_obj", "validation risk_obj", "test risk_obj", "p_systemic",
                  "share of solves proving the 5% gap", "median final gap", "assignment difference",
                  "review Jaccard distance", "sampling share of test-objective variance", "within-workflow sd of test risk_obj"])
    for S, plans in r1.get("LC", {}).items():
        for plan, m in plans.items():
            if isinstance(m, dict) and "train" in m:
                sheet.append([int(S), plan] + [m.get(k) for k in cols])
    sheet = book.create_sheet("Sample size pairs")
    sheet.append(["Training scenarios", "Comparison", "mean", "ci_low", "ci_high", "p", "workflows", "workflows lower",
                  "topology share"])
    for S, plans in r1.get("LC", {}).items():
        for key, m in plans.items():
            if isinstance(m, dict) and "mean" in m:
                sheet.append([int(S), key, m["mean"], m["lo"], m["hi"], m["p"], m["n"], m["below"],
                              plans.get("topology_share")])
    sheet = book.create_sheet("Tuned tail level")
    sheet.append(["Setting", "workflows", "TOPO-RN", "TOPO-CVaR alpha 0.9", "TOPO-CVaR alpha 0.975", "TOPO-CVaR tuned",
                  "SEQUENTIAL", "workflows choosing 0.975", "tuned - TOPO-RN", "ci_low", "ci_high", "p_holm",
                  "tuned - SEQUENTIAL", "ci_low", "ci_high", "p_holm"])
    for cell, m in r1.get("H3_tuned", {}).items():
        t1 = r1.get("H3_tuned_paired", {}).get(f"{cell}|tuned-TOPO-RN", {})
        t2 = r1.get("H3_tuned_paired", {}).get(f"{cell}|tuned-SEQUENTIAL", {})
        sheet.append([cell, m["n"], m["rn"], m["a9"], m["a975"], m["tuned"], m["seq"], m["chose975"],
                      t1.get("mean"), t1.get("lo"), t1.get("hi"), t1.get("p_holm"),
                      t2.get("mean"), t2.get("lo"), t2.get("hi"), t2.get("p_holm")])
    sheet = book.create_sheet("X8 plans")
    cols = ["p_systemic", "wrong_per_run", "p_clean", "own", "inherited_same", "inherited_diff", "compute_s", "latency_s",
            "review_min"]
    sheet.append(["Review share", "Plan"] + cols + ["predicted p_systemic"])
    for tau in ("0.05", "0.15", "0.30"):
        o = r1.get(f"X8_tau{tau}", {}).get("plans", {})
        for plan, m in o.items():
            sheet.append([float(tau), plan] + [m.get(k) for k in cols] + [m.get("predicted")])
    for sheet in book:
        sheet.freeze_panes = "A2"
        if sheet != cover:
            sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="17364C")
        for column in sheet.columns:
            width = max(len(str(cell.value or "")) for cell in column)
            sheet.column_dimensions[get_column_letter(column[0].column)].width = min(width + 3, 110)
    destination.parent.mkdir(parents=True, exist_ok=True)
    book.save(destination)


if __name__ == "__main__":
    main()
