# TPC-H: 10 Paired Seeds, Pure GA vs Bayesian + GA

This package runs **20 experiments on an existing PostgreSQL TPC-H database**: 10 Pure Genetic Algorithm (GA) runs and 10 Gaussian Process-assisted Genetic Algorithm runs, using seeds 1 through 10.

Both methods use:
- The same 33 built-in index candidates.
- Q01–Q22 (all 22 TPC-H queries).
- The same normalized objective function.
- Identical warmup configurations for each paired seed.
- Equal real PostgreSQL optimizer-evaluation budgets.

The experiment compares conventional Genetic Algorithm-based database index selection against a Bayesian-assisted Genetic Algorithm approach.

It builds on the uploaded `tpch_ga_selector(1).py`. That script is a direct PostgreSQL-oracle GA, not the earlier XGBoost implementation. This package extends the existing TPC-H pipeline by incorporating a Gaussian Process surrogate model. It does not reuse the earlier 20-bit XGBoost model or its query features.

**Important:** All 33 built-in index candidates are used directly in the experiment. No external screening dataset, `gadis_rewards.csv`, or top-k candidate-selection procedure is used.

## 1. Extract and install

Extract this ZIP into `E:\GA\bayesian_ga`. Keep these files together:

- `bayesian_ga_benchmark.py`: Both algorithms and the paired-seed runner.
- `tpch_ga_core.py`: Adapted original PostgreSQL evaluator and genetic operators.
- `prepare_queries.py`: SQL query preparation script.
- `query_templates/`: Original TPC-H SQL templates.
- `queries_ready/`: Prepared and executable SQL queries.
- `requirements.txt`: Required Python packages.
- `README.md`: Project documentation.
- `test_benchmark.py`: Software validation tests.
- `VALIDATION.md`: Validation documentation.

Your 22 uploaded SQL files are included under `query_templates/`. They contain QGEN placeholders and are not directly executable. The package also includes `queries_ready/`, generated from those templates using fixed, documented parameters, with Q15 converted to a CTE.

Use `queries_ready/` for the paired experiment. Your PostgreSQL data remain on your computer; no additional dataset is required.

If you already have the executable `E:\GA\queries_exec` directory used in an earlier GA run, you can use that directory to reproduce the earlier workload exactly. The prepared query literals are not guaranteed to match your earlier screening or experimental runs.

`queries_ready/query_parameters.json` records every literal and template hash.

Q11 currently uses a fraction of 0.0001. If you want scale-adjusted validation parameters, regenerate the queries into a NEW directory with the appropriate fraction (0.0001 divided by your actual scale factor), for example 0.001 for SF=0.1:

```bat
python prepare_queries.py --output-dir queries_sf01 --q11-fraction 0.001
```

Then pass `--queries queries_sf01` to both dry-run and benchmark commands. The script does not automatically infer your database scale factor.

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

Change `tpch` to your actual database name. Passwords are read by psycopg2 from `PGPASSWORD` or PostgreSQL's password file; no passwords are saved in results.

PowerShell users should set environment variables as `$env:PGDATABASE = "tpch"` and similarly for the other variables, and use `cd E:\GA\bayesian_ga`.

## 2. Validate your real TPC-H setup

```bat
python bayesian_ga_benchmark.py --queries queries_ready --dry-run
```

This checks the 33 built-in candidate columns, verifies query numbers 1–22, plans all 22 queries, and prints existing indexes and database metadata.

It creates no experiment indexes.

The prepared Q15 is already a single CTE statement. The original template remains available under `query_templates` for provenance.

The query loader retains the original simple SQL format restrictions (no internal semicolons; comment removal is not a complete SQL parser).

## 3. Run the actual 10 + 10 experiment

Paste this single line into CMD or PowerShell:

```bat
python bayesian_ga_benchmark.py --queries queries_ready --seeds 1 2 3 4 5 6 7 8 9 10 --budget 120 --initial-samples 24 --population 40 --generations 30 --output-dir results_tpch_10seeds
```

This runs both methods automatically.

Do not launch a separate process for each seed: they modify the same database's candidate indexes and must run sequentially.

Method order alternates between seeds to reduce a consistent first/second bias.

For measured SQL execution times as well, add:

```text
--analyze-final --analyze-repeats 3
```

For example:

```bat
python bayesian_ga_benchmark.py --queries queries_ready --seeds 1 2 3 4 5 6 7 8 9 10 --budget 120 --initial-samples 24 --population 40 --generations 30 --analyze-final --analyze-repeats 3 --output-dir results_tpch_10seeds_runtime
```

Record the actual scale factor and database hardware with `--scale-factor VALUE` and `--hardware-label "CPU, RAM, storage"`.

Do not assume the scale factor of the current database is the same as that of an earlier experiment. Table row counts in metadata are PostgreSQL statistical estimates, not exact COUNT(*) results.

Each output directory must be new or empty. Results are checkpointed after each successful configuration. Failed runs are marked failed; the runner stops and never treats an incomplete seed as a completed experiment.

It does not resume from old observations or reuse cross-run caches. After correcting a failure, rerun into a fresh directory. This avoids accidentally giving either method free historical measurements.

## 4. What each method does

| Component | Pure GA | Bayesian + GA |
|---|---|---|
| Chromosome | 33 binary index-selection genes | Same 33 genes |
| Initial measurements | Candidate-free, all-candidate, 22 random unique configurations | Identical configurations for the same seed |
| Search fitness source | Real PostgreSQL EXPLAIN cost | GP posterior mean and uncertainty |
| Search mechanism | Tournament selection, two-point crossover, mutation, elitism | Same genetic operators search a Bayesian acquisition score |
| New evidence | Measure unseen population members | Measure the GA-selected unmeasured chromosome, then refit GP |
| Final selection | Best truly measured configuration | Best truly measured configuration |
| Final check | Fresh PostgreSQL measurement | Fresh PostgreSQL measurement |

The budget includes the common initialization, not just the later search.

Pure GA can therefore be called **warm-started direct-oracle GA**: it has no learned surrogate, and its search observations are all real optimizer estimates. Its population can reuse its own measured configurations without another call.

Here, “Bayesian” means **Gaussian Process regression plus Lower Confidence Bound (LCB) acquisition**, not Naive Bayes classification. GA remains the index selector. PostgreSQL remains the source of training labels and final verification.

The GP learns the normalized total workload cost directly:

```text
Input:  [bit_0, ..., bit_32]
Target: sum(EXPLAIN Total Cost across Q01–Q22) / candidate_free_cost
Output: posterior mean μ(x) and standard deviation σ(x)
```

The kernel is Constant × Matérn (ν=1.5), with one optimized length scale per gene, standardized targets, and diagonal regularization.

Kernel hyperparameters use marginal-likelihood optimization; this is not a fully Bayesian integration over hyperparameters. Posterior uncertainties are model-dependent, not guaranteed calibrated error bars. Online premeasurement predictions and errors are saved.

The measured fitness is:

```text
F(x) = C(x)/C0 + 0.05*S(x)/Sall + 0.02*N(x)/33
```

Where:

- C(x): Summed PostgreSQL planner cost over all 22 queries.
- C0: Cost with no experiment-created candidate indexes.
- S(x): Size in MB of selected candidate indexes.
- Sall: Size of all 33 candidate indexes.
- N(x): Number of selected candidates.

Lower fitness is better. Storage and index-count penalties are not hard constraints.

The Bayesian GA minimizes:

```text
LCB(x) = μ(x) - κ*σ(x) + 0.05*S(x)/Sall + 0.02*N(x)/33

κ = 2.0 by default
```

A small predicted cost rewards exploitation; uncertainty rewards exploration.

Use `--kappa 0` for a posterior-mean-only ablation. The GP models cost only.

Individual B-tree sizes are read after the all-candidate baseline build, without extra EXPLAIN calls; their sum estimates storage during surrogate search. Actual configuration storage is measured whenever the real oracle is called.

This additivity assumes a static database and independently built candidate B-trees.

With Bayesian GA, `--generations 30` means 30 cheap inner GA generations per new real measurement. Pure GA runs until it exhausts the same real-call budget; it may complete a different number of generations.

This is an equal-oracle-budget comparison, not an equal-generation or equal-wall-time comparison. The original GA's mutation schedule is adapted to budget progress in the direct-oracle arm.

## 5. Optimizer-call accounting

For the default budget of 120 and 22 queries:

| Measurement | Per method/seed | Across all 20 runs |
|---|---:|---:|
| Search configurations, including two baselines + warmup | 120 | 2,400 |
| Search EXPLAIN statements | 2,640 | 52,800 |
| Fresh winner validation configurations | 1 | 20 |
| Fresh winner validation EXPLAIN statements | 22 | 440 |

Thus there are 53,240 ordinary EXPLAIN statements in a successful full benchmark, excluding a separately requested dry run.

GP predictions are counted separately; they are not optimizer calls. Catalog and size lookups are also separate from EXPLAIN.

Optional runtime validation adds `2 × (1 + repeats) × 22` EXPLAIN ANALYZE statements per run: one warmup per configuration plus repeats for candidate-free and winner.

With 3 repeats, this is 176 per run, or 3,520 across 20 runs. These execute queries and can be expensive.

Real index builds can also make the overall run lengthy; there is no guaranteed wall-clock speedup for the GP method.

## 6. Results to inspect

The chosen output folder contains:

- `pure_ga_seed1.json` ... `pure_ga_seed10.json`.
- `bayesian_ga_seed1.json` ... `bayesian_ga_seed10.json`.
- `summary.csv`: Per-seed final fitness, EXPLAIN cost, index size/count, search time, call counts, and winning chromosome; runtime columns when requested.
- `statistics.json`: Mean, sample standard deviation, min/max; paired fitness and search-time differences, 95% t intervals, win/tie/loss counts, and two-sided Wilcoxon p-values when applicable.
- `comparison.png`: Mean ± SD convergence versus real configurations and paired final fitness. Convergence uses previously measured incumbents, not GP scores.
- `manifest.json`: Parameters, package versions, workload/candidate signature, and supplied scale-factor/hardware metadata.

Every run JSON contains all actual measurements, selected indexes, candidate mapping, existing-index inventory, GP prediction counts and fit time, and final remeasurement.

The prediction-error metric is an online adaptively sampled error, not held-out generalization accuracy. Training observations can reconstruct the model; the saved kernel describes the final acquisition fit, before the last new observation was added. No unsafe pickle-loading step is required.

Compare final remeasured fitness and EXPLAIN cost first. Use search time to assess whether avoiding database evaluations offsets GP training/prediction overhead at the chosen protocol.

Since the real-call budgets are equal, this experiment tests **solution quality at equal oracle budget**; it does not claim call savings.

To claim fewer calls for equivalent quality, compare the convergence traces at a prespecified fitness target or run additional budget levels, e.g. 60, 120, and 240.

The reported t intervals concern seed variation on this fixed workload, not uncertainty across databases. Ten seeds on one TPC-H scale factor do not establish cross-workload superiority. A model need not win all seeds to be useful, and no outcome is hard-coded to favor Bayesian GA.

## 7. Database and measurement assumptions

Use your dedicated experiment database, keep its data and planner settings stable, and update table statistics before the experiment if data were recently loaded.

Existing primary-key and other indexes remain active throughout.

The correct baseline label is **candidate-free with existing indexes preserved**, not a physically index-free database.

All 33 built-in candidates are retained in the experimental candidate mapping. No external screening results are used to rank, filter, or select candidates.

Each run uses a fresh `bg_<unique token>_` namespace and exact prefix matching; cleanup only removes that run's indexes.

Earlier `tpch_ga_idx_` indexes, if still installed, count as existing indexes and affect the baseline. Inspect the dry-run inventory and establish the intended starting state before benchmarking.

The runner cleans up after success or Python exceptions. A forced process kill or machine crash may leave its named indexes; the run JSON records the exact prefix for manual review. It never automatically deletes another run's leftover indexes.

An advisory lock prevents overlapping instances of this new runner; unrelated scripts do not honor that lock. Do not run another index-building script alongside it.

The 300,000 ms default statement timeout covers index creation too. Adjust `--statement-timeout-ms` for your data scale; 0 disables it.

Query/index failures abort and are not converted into invented low fitness or fabricated successful results.

## 8. Software checks without PostgreSQL

```bat
python test_benchmark.py
```

This runs 10 paired seeds on a clearly labeled synthetic objective, checks budget accounting, identical warmups, real-measured winner selection, reproducibility, and exhaustive small-space termination.

It is software validation only.

A manual demo command is:

```bat
python bayesian_ga_benchmark.py --demo --seeds 1 2 3 4 5 6 7 8 9 10 --budget 20 --initial-samples 8 --population 12 --generations 5 --output-dir demo_results
```

**Do not use `--demo` for your TPC-H experiment or report its synthetic numbers as TPC-H results.** The actual commands are in Sections 2 and 3.

## Technical references

- scikit-learn Gaussian Processes: https://scikit-learn.org/stable/modules/gaussian_process.html
- GaussianProcessRegressor API: https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html
- PostgreSQL EXPLAIN: https://www.postgresql.org/docs/current/using-explain.html
