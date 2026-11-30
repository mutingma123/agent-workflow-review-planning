# Agent workflow review planning

Research code for *Topology-Aware Model Assignment and Human Oversight for Limiting Error Cascades in AI-Agent Workflows* by Muting Ma and Jiaqi Gong. The two-stage model assigns a model and a human review decision to each active task. On each sampled workflow, the experiment follows errors across handoffs and measures how often at least a quarter of the reference workflow is released wrong.

The code runs three sets of experiments:
- The campaign of the synthetic blocks X1 to X6. It also runs an earlier version of X7, which the solver comparison replaces.
- The heuristic, sensitivity and solver comparisons, which read the campaign's records.
- Block X8, a workflow calibrated on traces from four local language models.

The scripts under `Analysis/` then compute every table, figure input and the supplementary workbook of the paper.

## Run the campaign

Run the commands from the repository root in a Python 3.10 or later environment on Linux or macOS. Full optimization requires a Gurobi license suitable for the model sizes. The campaign reported in the paper used Gurobi 13.0.3, 11 worker processes and two solver threads per worker.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s Verification -p test_code_only.py
python Implementation/kp_campaign.py plan --workers 11 --threads 2
python Implementation/kp_campaign.py preflight
python Implementation/kp_campaign.py launch --workers 11 --threads 2
python Implementation/kp_analysis.py
```

The plan command lists the jobs and computes the time allocation. Preflight solves small instances. Launch generates each workflow from its seed, estimates available worker capacity, and records jobs locally under `runs/`. Repeating the launch command resumes an interrupted campaign within its original deadline. Use `python Implementation/kp_campaign.py status` for progress. The analysis writes tables, figures and protocol checks from the local job records.

## Run the heuristic, sensitivity and solver comparisons

These blocks read the X1 and X2 job records, so run them after the campaign. Their records go to `runs/round1/`. The paper's runs used 10 workers of two threads.

```bash
python Verification/test_tr.py
python Implementation/tr_campaign.py plan
python Implementation/tr_campaign.py launch --workers 10 --threads 2
python Implementation/tr_campaign.py status
python Implementation/tr_campaign.py stop
```

The test runs five checks of the new plan rules in about a minute. Launch skips every job that already has a finished record, so it also resumes a stopped run. `stop` lets running jobs finish and starts no new one. `inline --blocks LCS` runs one block in the calling process, for light blocks that only solve heuristics.

| Block | Jobs | Purpose |
| --- | --- | --- |
| B | 41 replications × 9 X1 settings | Graph-aware, diversity-aware and sequential heuristics and the four crossed variants of local and topology-aware assignment and reviews |
| B2 | 10 replications × cross-model pass-through 0.45, 0.70 or 0.95 × Gaussian or Student t copula | The heuristics on the X2 settings, κ allowed to be negative, against the stored TOPO-CVaR and TOPO-PAIR plans |
| B2W | The 60 jobs of B2 | The same heuristics with κ down to −1 |
| LA | 20 replications × 4 values of λ × 4 values of α | Mean and tail weights at the base setting |
| H3 | 20 replications × weak or strong pass-through × review share 0.05 or 0.15 | Propagation strength and review scarcity |
| H3B | 20 replications × the 4 cells of H3 and the base setting at review share 0.05 | TOPO-CVaR at λ = 0.5 and α = 0.975, so that validation can choose α |
| LW | 20 replications × 2 weight schemes | Loss weights on the deliverables only, or rising with the stage |
| LC | 8 replications × 6 training sizes from 100 to 3,200 × 4 independent samples | Learning curve of TOPO-RN and TOPO-CVaR |
| LCS | The 192 training samples of LC | GRAPH-IMPACT and SEQUENTIAL refitted on each sample |
| LCQ | The 32 LC samples of 1,000 scenarios | SEQ-OPT on the same samples as TOPO-CVaR |
| CS | 3 workflows × 12 or 20 tasks × 50 to 200 scenarios × EF or Benders | Proven optima, on which both methods must agree |
| CL | 3 workflows × 40, 80 or 120 tasks × 200, 800 or 3,200 scenarios × EF or Benders | Incumbent, bound, gap, nodes, cuts, peak memory and held-out risk |

Mixed-integer solves in B, B2, LA, H3, H3B, LW, LC and LCQ stop at a 5 percent gap or 600 seconds, warm-started as in the campaign. In CS and CL both methods start from the same plan, use Gurobi seed 0 and run in a fresh Gurobi session, so that the peak memory belongs to one solve. CS stops at a relative gap of 1e-9 or 3,600 seconds, and CL at 1 percent or 1,800 seconds.

Validation samples have 10,000 scenarios drawn from seed 500000 plus the replication. The learning curve draws its training samples from seed 3,000,000 + 10,000 b + 100 s + r, for sample b, size index s and replication r.

In the job records, ROUTE is the paper's LOCAL, EV is TOPO-EV, RN is TOPO-RN, RA is TOPO-CVaR, IND is TOPO-IND, RA-PAIR is TOPO-PAIR and SEQ-HEUR is SEQUENTIAL.

## Run block X8

Block X8 runs an evidence-synthesis workflow on four open-weight models served by [Ollama](https://ollama.com).
- **Instances.** Each instance, generated from its seed, asks for a brief comparing four fictional organizations on two measures. The brief is built from eight annual reports and two market notes, so every output has an exact ground truth.
- **Workflow.** There are 30 tasks with 64 handoffs: plan, retrieve, extract, verify, synthesize and brief.
- **Collection.** `x8_collect.py` runs every task on every model with correct inputs. It then reruns each child of a wrong output with that output in its place, so pass-through is measured from paired reruns.
- **Planning.** `x8_run.py` estimates the parameters on instances 1 to 150 and fits every plan. It then chooses κ, λ and α by live executions on instances 151 to 200 and executes the frozen plans live on instances 201 to 300.

```bash
for m in gemma2:9b mistral:7b qwen2.5:7b phi4-mini; do ollama pull $m; done
OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=4 OLLAMA_KEEP_ALIVE=-1 ollama serve &
python Implementation/x8_collect.py --seeds 1-300 --models gemma2:9b,mistral:7b,qwen2.5:7b,phi4-mini:latest --workers 16
for tau in 0.05 0.15 0.30; do python Implementation/x8_run.py --tau $tau; done
```

The paper's traces came from Ollama 0.21.1.
- **Decoding.** Calls use greedy decoding (temperature 0, top-k 1, seed 7), a 4,096-token context and replies constrained to a JSON schema.
- **Server address.** The scripts read it from `OLLAMA_HOST`, as Ollama's own client does; the default is 127.0.0.1:11434.
- **Cache.** Every call is cached by model, role and exact prompt in `runs/X8/cache.sqlite`, so an interrupted collection resumes without repeating calls. The live executions reuse the collected answers. A rerun from a full cache reproduces every outcome; only the compute and latency seconds of calls that live execution repeated can differ, in the second decimal.
- **Outputs.** Traces go to `runs/X8/instances/` and the fitted plans, validation scores and live test executions to `runs/X8/results/`.

## Reproduce the paper's analyses

After the runs above finish, run these commands from the repository root.

```bash
python Analysis/rebuild_x1.py
python Analysis/key_numbers.py
python Analysis/figure_data.py
python Analysis/round1.py
python Analysis/supplement.py
```

- `rebuild_x1.py` rebuilds the X1 test scenarios from their seeds, checks the stored plans, and scores the crossed assignments and reviews.
- `round1.py` computes the heuristic, sensitivity, solver and X8 results into `Analysis/results/round1.json`.
- The remaining commands write the LaTeX tables, figure inputs and supplementary workbook under `Manuscript/` and `Submission/`.

Each output is generated locally.

## Source

| File | Purpose |
| --- | --- |
| `Implementation/kp_model.py` | Workflow generation, scenario sampling, error propagation and scoring |
| `Implementation/kp_cuts.py` | Closed-form scenario cuts and feasible local search |
| `Implementation/kp_solve.py` | Routing, mean-value, extensive-form and Benders solvers |
| `Implementation/kp_blocks.py` | Experiment settings, seeds, benchmarks and warm starts |
| `Implementation/kp_campaign.py` | Parallel scheduling, resource limits and restart |
| `Implementation/kp_analysis.py` | Paired comparisons, equivalence tests, solver diagnostics and plots |
| `Implementation/tr_plans.py` | Graph-aware and diversity-aware heuristics, routing's review rule for any assignment, and the extensive form with the assignment or the reviews fixed |
| `Implementation/tr_jobs.py` | Blocks, seeds and settings of the heuristic, sensitivity and solver comparisons |
| `Implementation/tr_campaign.py` | Their scheduler, with memory-aware starts, restart and an in-process mode |
| `Implementation/x8_tasks.py` | X8 instances: fictional organizations, documents, the task graph and ground truth |
| `Implementation/x8_agents.py` | Role prompts, schema-constrained calls to Ollama models and the call cache |
| `Implementation/x8_collect.py` | Runs with correct inputs and the paired counterfactual reruns |
| `Implementation/x8_plan.py` | Estimation from training traces and the X8 plans |
| `Implementation/x8_live.py` | Live execution of a frozen plan on one instance |
| `Implementation/x8_run.py` | Fitting, validation and live test of every X8 plan at one review share |
| `Analysis/round1.py` | Numbers, tables and figure inputs of the heuristic, sensitivity, solver and X8 results |
| `Notebooks/formulation_runs.ipynb` | Regenerates the campaign implementation and runs checks. Enable its solver flags to launch optimization. |
| `Verification/test_code_only.py` | Checks model logic, cuts, budgets and scheduler behavior. The optional historical pilot replay reads a user-supplied JSONL file named by the PILOT_RESULTS environment variable. |
| `Verification/test_tr.py` | Checks that the new plan rules meet the budgets and that EF and Benders prove the same optimum |

The [MIT license](LICENSE) covers this repository's source. Gurobi and the language models are distributed separately under their own licenses.
