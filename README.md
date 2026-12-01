# TPC-H: 10 paired seeds, Pure GA vs Bayesian + GA

> **Repository note:** `gadis_rewards.csv` (the screening results used to pick the top-16 index candidates), the PostgreSQL TPC-H dump (`tpch_shared.backup`, ~300 MB) and the Python virtual environment are not included in this repository. Commands below that pass `--screening-csv gadis_rewards.csv --top-k 16` need that file; without it the program uses all 33 built-in candidates instead, which is a different search space. Load your own TPC-H data into PostgreSQL before running.


This package runs **20 experiments on your existing PostgreSQL TPC-H database**:
10 Pure GA runs and 10 Gaussian-process-assisted GA runs, with seeds 1 through 10.
Both use Q01–Q22, the same candidate mapping, the same normalized objective,
the same warmup configurations for each paired seed, and equal real-oracle budgets.

It builds on the uploaded `tpch_ga_selector(1).py`. That uploaded script is a
**direct PostgreSQL-oracle GA**, not the earlier XGBoost implementation. This
package adds a GP surrogate to that current TPC-H pipeline; it does not reuse the
old 20-bit XGBoost model or its query features. The included screening CSV is the
uploaded `gadis_rewards(2).csv`, renamed for convenient commands.

## 1. Extract and install

Extract this ZIP into `E:\GA\bayesian_ga`. Keep these files together:

- `bayesian_ga_benchmark.py`: both algorithms and the paired-seed runner.
- `tpch_ga_core.py`: adapted original PostgreSQL evaluator and genetic operators.
- `gadis_rewards.csv`: your 33-candidate screening results, used to select top 16.
- `prepare_queries.py`, `query_templates/`, `queries_ready/`: supplied templates and prepared SQL.
- `requirements.txt`, `README.md`, `test_benchmark.py`, `VALIDATION.md`.

Your 22 uploaded SQL files are included under `query_templates/`. They contain
qgen placeholders and are not directly executable. The package also includes
`queries_ready/`, generated from those files with fixed, documented parameters
and Q15 converted to a CTE. Use it for a new paired experiment. Your PostgreSQL
data stay on your computer; no new dataset is required.

If you already have the executable `E:\GA\queries_exec` used in your earlier GA
run, you can use that directory instead to reproduce the old workload exactly.
The new fixed literals are not guaranteed to match your earlier screening/run.
The same fixed top-16 mapping is used for both arms; screening scores only rank
candidates and never become joint-configuration GP training labels.

`queries_ready/query_parameters.json` records every literal and template hash.
Q11 currently uses a fraction of 0.0001. If you want scale-adjusted validation
parameters, regenerate into a NEW directory with the appropriate fraction
(0.0001 divided by your actual scale factor), for example 0.001 for SF=0.1:

```bat
python prepare_queries.py --output-dir queries_sf01 --q11-fraction 0.001
```

Then pass `--queries queries_sf01` to both dry-run and benchmark. This is an
explicit parameter choice; the script does not infer your database scale factor.

In Windows CMD:

```bat
cd /d E:\GA\bayesian_ga
python -m pip install -r requirements.txt
set PGDATABASE=tpch
set PGUSER=postgres
set PGHOST=localhost
set PGPORT=5432
set PGPASSWORD=YOUR_POSTGRES_PASSWORD
```

Change `tpch` to your actual database name. Passwords are read by psycopg2 from
PGPASSWORD or PostgreSQL's password file; no passwords are saved in results.
PowerShell users should set environment variables as `$env:PGDATABASE = "tpch"`
and similarly for the other variables, and use `cd E:\GA\bayesian_ga`.

## 2. Validate your real TPC-H setup

```bat
python bayesian_ga_benchmark.py --queries queries_ready --screening-csv gadis_rewards.csv --top-k 16 --dry-run
```

This checks the candidate columns, verifies query numbers 1–22, plans all 22
queries, and prints existing indexes and database metadata. It creates no indexes.
The prepared Q15 is already a single CTE statement. The original template remains
available under query_templates for provenance.
The query loader retains the original simple SQL format restrictions (no internal
semicolons; comment removal is not a complete SQL parser).

## 3. Run the actual 10 + 10 experiment

Paste this **single line** into CMD or PowerShell:

```bat
python bayesian_ga_benchmark.py --queries queries_ready --screening-csv gadis_rewards.csv --top-k 16 --seeds 1 2 3 4 5 6 7 8 9 10 --budget 120 --initial-samples 24 --population 40 --generations 30 --output-dir results_tpch_10seeds
```

This runs both methods automatically. Do not launch a separate process for each
seed: they modify the same database's candidate indexes and must run sequentially.
Method order alternates between seeds to reduce a consistent first/second bias.

For measured SQL execution times as well, add:

```text
--analyze-final --analyze-repeats 3
```

For example:

```bat
python bayesian_ga_benchmark.py --queries queries_ready --screening-csv gadis_rewards.csv --top-k 16 --seeds 1 2 3 4 5 6 7 8 9 10 --budget 120 --initial-samples 24 --population 40 --generations 30 --analyze-final --analyze-repeats 3 --output-dir results_tpch_10seeds_runtime
```

Record the actual scale factor and database hardware with `--scale-factor VALUE`
and `--hardware-label "CPU, RAM, storage"`. Do not assume the old XGA scale factor
is the scale factor of this current database. Table row counts in metadata are
PostgreSQL statistical estimates, not exact COUNT(*) results.

Each output directory must be new or empty. Results are checkpointed after each
successful configuration. Failed runs are marked failed; the runner stops and
never treats an incomplete seed as a completed experiment. It does not resume
from old observations or reuse cross-run caches. After correcting a failure,
rerun into a fresh directory. This avoids accidentally giving either method free
historical measurements.

## 4. What each method does

| Component | Pure GA | Bayesian + GA |
|---|---|---|
| Chromosome | 16 binary index-selection genes | Same 16 genes |
| Initial measurements | Candidate-free, all-candidate, 22 random unique configurations | Identical configurations for the same seed |
| Search fitness source | Real PostgreSQL EXPLAIN cost | GP posterior mean and uncertainty |
| Search mechanism | Tournament selection, two-point crossover, mutation, elitism | Same genetic operators search a Bayesian acquisition score |
| New evidence | Measure unseen population members | Measure the GA-selected unmeasured chromosome, then refit GP |
| Final selection | Best truly measured configuration | Best truly measured configuration |
| Final check | Fresh PostgreSQL measurement | Fresh PostgreSQL measurement |

The budget includes the common initialization, not just the later search.
Pure GA can therefore be called **warm-started direct-oracle GA**: it has no
learned surrogate, and its search observations are all real optimizer estimates.
Its population can reuse its own measured configurations without another call.

Here “Bayesian” means **Gaussian process regression plus lower-confidence-bound
(LCB) acquisition**, not Naive Bayes classification. GA remains the index selector.
PostgreSQL remains the source of training labels and final verification.

The GP learns the normalized total workload cost directly:

```text
Input:  [bit_0, ..., bit_15]
Target: sum(EXPLAIN Total Cost across Q01–Q22) / candidate_free_cost
Output: posterior mean μ(x) and standard deviation σ(x)
```

The kernel is Constant × Matérn(ν=1.5), with one optimized length scale per gene,
standardized targets, and diagonal regularization. Kernel hyperparameters use
marginal-likelihood optimization; this is not a fully Bayesian integration over
hyperparameters. Posterior uncertainties are model-dependent, not guaranteed
calibrated error bars. Online premeasurement predictions and errors are saved.

The **measured fitness** is unchanged from your current TPC-H GA:

```text
F(x) = C(x)/C0 + 0.05*S(x)/Sall + 0.02*N(x)/16
```

- C(x): summed PostgreSQL planner cost over all 22 queries.
- C0: cost with no experiment-created candidate indexes.
- S(x): size in MB of candidate indexes for x.
- Sall: size of all 16 candidate indexes.
- N(x): number of selected candidates.
- Lower fitness is better; these are storage/count penalties, not hard constraints.

The Bayesian GA minimizes:

```text
LCB(x) = μ(x) - κ*σ(x) + 0.05*S(x)/Sall + 0.02*N(x)/16
κ = 2.0 by default
```

A small predicted cost rewards exploitation; uncertainty rewards exploration.
Use `--kappa 0` for a posterior-mean-only ablation. The GP models cost only.
Individual B-tree sizes are read after the all-candidate baseline build, without
extra EXPLAIN calls; their sum estimates storage during surrogate search. Actual
configuration storage is measured whenever the real oracle is called. This
additivity assumes a static database and independently built candidate B-trees.

With Bayesian GA, `--generations 30` means 30 cheap inner GA generations **per new
real measurement**. Pure GA runs until it exhausts the same real-call budget;
it may complete a different number of generations. This is an equal-oracle-budget
comparison, not an equal-generation or equal-wall-time comparison. The original
GA's mutation schedule is adapted to budget progress in the direct-oracle arm.

## 5. Optimizer-call accounting

For the default budget of 120 and 22 queries:

| Measurement | Per method/seed | Across all 20 runs |
|---|---:|---:|
| Search configurations, including two baselines + warmup | 120 | 2,400 |
| Search EXPLAIN statements | 2,640 | 52,800 |
| Fresh winner validation configurations | 1 | 20 |
| Fresh winner validation EXPLAIN statements | 22 | 440 |

Thus there are 53,240 ordinary EXPLAIN statements in a successful full benchmark,
excluding a separately requested dry run. GP predictions are counted separately;
they are not optimizer calls. Catalog/size lookups are also separate from EXPLAIN.

Optional runtime validation adds `2 × (1 + repeats) × 22` EXPLAIN ANALYZE statements
per run: one warmup per configuration plus repeats for candidate-free and winner.
With 3 repeats this is 176 per run, or 3,520 across 20 runs. These execute queries
and can be expensive. Real index builds can also make the overall run lengthy;
there is no promised wall-clock speedup for the GP method.

## 6. Results to inspect

The chosen output folder contains:

- `pure_ga_seed1.json` ... `pure_ga_seed10.json`.
- `bayesian_ga_seed1.json` ... `bayesian_ga_seed10.json`.
- `summary.csv`: per-seed final fitness, EXPLAIN cost, index size/count, search time,
  call counts, and winning chromosome; runtime columns when requested.
- `statistics.json`: mean, sample standard deviation, min/max; paired fitness and
  search-time differences, 95% t intervals, win/tie/loss counts, and two-sided
  Wilcoxon p-values when applicable.
- `comparison.png`: mean ± SD convergence versus real configurations and paired
  final fitness. Convergence uses previously measured incumbents, not GP scores.
- `manifest.json`: parameters, package versions, workload/candidate signature,
  screening-file hash, and supplied scale factor/hardware metadata.

Every run JSON contains all actual measurements, selected indexes, candidate
mapping, existing-index inventory, GP prediction counts and fit time, and final
remeasurement. The prediction-error metric is an **online adaptively sampled**
error, not held-out generalization accuracy. Training observations can reconstruct
the model; the saved kernel describes the final acquisition fit, before the last
new observation was added. No unsafe pickle-loading step is required.

Compare final *remeasured* fitness and EXPLAIN cost first. Use search time to assess
whether avoiding database evaluations offsets GP training/prediction overhead at
the chosen protocol. Since the real-call budgets are equal, this experiment tests
**solution quality at equal oracle budget**; it does not claim call savings. To
claim fewer calls for equivalent quality, compare the convergence traces at a
prespecified fitness target or run additional budget levels, e.g. 60, 120, 240.

The reported t intervals concern seed variation on this fixed workload, not
uncertainty across databases. Ten seeds on one TPC-H scale factor do not establish
cross-workload superiority. A model need not win all seeds to be useful, and no
outcome is hard-coded to favor Bayesian GA.

## 7. Database and measurement assumptions

Use your dedicated experiment database, keep its data and planner settings stable,
and update table statistics before the experiment if data were recently loaded.
Existing primary-key and other indexes remain active throughout. The correct
baseline label is **candidate-free with existing indexes preserved**, not a
physically index-free database. Redundant candidates from screening are preserved
for comparability and disclosed through the inventory; review them before a new
study rather than silently changing the mapping mid-experiment.

Each run uses a fresh `bg_<unique token>_` namespace and exact prefix matching;
cleanup only removes that run's indexes. Earlier `tpch_ga_idx_` indexes, if still
installed, count as existing indexes and affect the baseline: inspect dry-run
inventory and establish the intended starting state before benchmarking.
An advisory lock prevents overlapping instances of this new runner; unrelated
scripts do not honor that lock. Do not run another index-building script alongside it.

The runner cleans up after success or Python exceptions. A forced process kill or
machine crash may leave its named indexes; the run JSON records the exact prefix
for manual review. It never automatically deletes another run's leftover indexes.

EXPLAIN cost is an optimizer estimate, **not milliseconds**. EXPLAIN ANALYZE runtime
is optional and reported separately. Runtime validation uses a discarded warmup,
then repeated runs; candidate-free/winner order alternates with seed parity. It
is not a controlled cold-cache benchmark and residual cache/server-load effects
remain possible. Search time includes initial index building and GP overhead,
but excludes final remeasurement/runtime validation; total time before cleanup
is recorded separately.

The 300,000 ms default statement timeout covers index creation too. Adjust
`--statement-timeout-ms` for your data scale; 0 disables it. Query/index failures
abort and are not converted into invented low fitness or fabricated successful
results. The included screening work is treated as a shared prior cost outside
this paired benchmark, and its rewards are not used as GP training targets.

## 8. Software checks without PostgreSQL

```bat
python test_benchmark.py
```

This runs 10 paired seeds on a clearly labeled synthetic objective, checks budget
accounting, identical warmups, real-measured winner selection, reproducibility,
and exhaustive small-space termination. It is software validation only.

A manual demo command is:

```bat
python bayesian_ga_benchmark.py --demo --seeds 1 2 3 4 5 6 7 8 9 10 --budget 20 --initial-samples 8 --population 12 --generations 5 --output-dir demo_results
```

**Do not use `--demo` for your TPC-H experiment or report its synthetic numbers as
TPC-H results.** The actual commands are in Sections 2 and 3.

## Technical references

- scikit-learn Gaussian processes: https://scikit-learn.org/stable/modules/gaussian_process.html
- GaussianProcessRegressor API: https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html
- PostgreSQL EXPLAIN: https://www.postgresql.org/docs/current/using-explain.html
