"""Paired GP-assisted GA versus direct-oracle GA for joint TPC-H indexing.

Run --help; see README.md. --demo is synthetic software validation only.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import time
import uuid
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.stats import t, wilcoxon
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import tpch_ga_core as core


def key(bits):
    return core.bits_to_key(bits)


def random_unseen(n, seen, rng):
    if len(seen) >= 2 ** n:
        raise RuntimeError('Configuration space exhausted')
    for _ in range(10000):
        x = [rng.randrange(2) for _ in range(n)]
        if key(x) not in seen:
            return x
    # Deterministic fallback prevents a stalled search near exhaustion.
    for i in range(2 ** n):
        x = [int(c) for c in format(i, f'0{n}b')]
        if key(x) not in seen:
            return x


class DemoEvaluator:
    """Fixed interacting synthetic objective; never presented as TPC-H data."""
    def __init__(self, n):
        self.n = n
        self.sizes = np.linspace(2., 10., n)
    def measure(self, bits):
        x = np.asarray(bits)
        cost = 1000 * (1 - .42*x[0] - .20*x[1] + .09*x[0]*x[1]
                       - .12*x[2]*x[3] + .03*x[4]*(1-x[0]))
        return core.Metrics(float(cost), float(x @ self.sizes), int(x.sum()), 0.)
    def index_sizes(self):
        return self.sizes.copy()
    def drop_managed_indexes(self):
        pass
    def close(self):
        pass


class DatabaseEvaluator(core.PostgresEvaluator):
    def __init__(self, args, candidates, queries):
        if core.psycopg2 is None:
            raise RuntimeError('Install requirements.txt first (psycopg2-binary missing)')
        super().__init__(dict(dbname=args.dbname, user=args.user, host=args.host,
                              port=args.port, connect_timeout=10),
                         args.schema, candidates, queries, args.statement_timeout_ms)
        try:
            with self.connection.cursor() as cursor:
                cursor.execute("SELECT set_config('search_path', %s, false)",
                               (core.sql.Identifier(args.schema).as_string(self.connection) + ', pg_catalog',))
                cursor.execute('SELECT pg_try_advisory_lock(%s)', (581203991,))
                if not cursor.fetchone()[0]:
                    raise RuntimeError('Another Bayesian/GA benchmark is using this database')
            self.connection.commit()
        except BaseException:
            self.connection.close()
            raise
    def index_sizes(self):
        # Called immediately after the all-candidate measurement. No extra EXPLAIN calls.
        sizes = []
        with self.connection.cursor() as cursor:
            for i, candidate in enumerate(self.candidates):
                name = core.sql.Identifier(self.schema, candidate.index_name(i)).as_string(self.connection)
                cursor.execute('SELECT pg_relation_size(%s::regclass)', (name,))
                sizes.append(float(cursor.fetchone()[0]) / 1024**2)
        self.connection.rollback()
        return np.asarray(sizes)
    def metadata(self):
        with self.connection.cursor() as cursor:
            cursor.execute('SELECT version()')
            version = cursor.fetchone()[0]
            cursor.execute("SELECT name, setting, unit FROM pg_settings WHERE name IN "
                           "('shared_buffers','work_mem','random_page_cost','seq_page_cost',"
                           "'effective_cache_size','max_parallel_workers_per_gather','jit')")
            settings = {r[0]: {'value': r[1], 'unit': r[2]} for r in cursor.fetchall()}
            cursor.execute('SELECT relname, n_live_tup, last_analyze, last_autoanalyze '
                           'FROM pg_stat_user_tables WHERE schemaname = %s ORDER BY relname',
                           (self.schema,))
            tables = [{'table': r[0], 'estimated_rows': r[1], 'last_analyze': str(r[2]),
                       'last_autoanalyze': str(r[3])} for r in cursor.fetchall()]
        self.connection.rollback()
        return {'postgres_version': version, 'planner_settings': settings,
                'table_statistics': tables,
                'existing_indexes_preserved': self.existing_index_inventory()}


class GPOracle:
    """Predict C(x)/C0; exact additive B-tree size and count stay outside the GP."""
    def __init__(self, n, seed, noise):
        self.model = GaussianProcessRegressor(
            kernel=ConstantKernel(1., (1e-3, 1e3)) * Matern(
                length_scale=np.ones(n), length_scale_bounds=(.05, 100.), nu=1.5),
            alpha=noise, normalize_y=True, n_restarts_optimizer=0, random_state=seed)
        self.fit_seconds = 0.
        self.predicted_configurations = 0
        self.fit_warnings = []
    def fit(self, observations, baseline):
        x = np.array([[int(c) for c in k] for k in observations])
        y = np.array([m.explain_cost / baseline for m in observations.values()])
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            self.model.fit(x, y)
        self.fit_warnings.extend(str(w.message) for w in caught)
        self.fit_seconds += time.perf_counter() - started
    def predict(self, x):
        self.predicted_configurations += len(x)
        return self.model.predict(np.asarray(x), return_std=True)


def breed(population, scores, args, rng, progress):
    ranked = np.argsort(scores)
    offspring = [population[int(i)][:] for i in ranked[:args.elite_size]]
    mutation = args.mutation_start + progress * (args.mutation_end - args.mutation_start)
    while len(offspring) < args.population:
        a = core.tournament(population, scores, args.tournament_size, rng)
        b = core.tournament(population, scores, args.tournament_size, rng)
        c, d = core.crossover(a, b, args.crossover_probability, rng)
        offspring.extend([core.mutate(c, mutation, rng), core.mutate(d, mutation, rng)])
    return core.unique_population(offspring[:args.population], args.population,
                                  len(population[0]), args.initial_density, rng)


def propose_gp(gp, observations, sizes, args, rng):
    """GA minimizes a lower confidence bound, returning an unmeasured chromosome."""
    n = len(sizes)
    best = sorted(observations, key=lambda k: observations[k].fitness)[:args.elite_size]
    population = core.unique_population(
        [[int(c) for c in k] for k in best] +
        [core.random_individual(n, args.initial_density, rng) for _ in range(args.population)],
        args.population, n, args.initial_density, rng)
    predictions = {}
    archive = {}
    for generation in range(args.generations):
        unknown = [x for x in population if key(x) not in predictions]
        if unknown:
            mu, sigma = gp.predict(unknown)
            for x, m, s in zip(unknown, mu, sigma):
                penalty = args.storage_weight * float(np.dot(x, sizes))/sum(sizes)
                penalty += args.count_weight * sum(x)/n
                predictions[key(x)] = (float(m - args.kappa*s + penalty), float(m), float(s))
        scores = []
        for x in population:
            k = key(x)
            score = predictions[k][0]
            if k in observations:
                # Exact scores for measured points; never buy them again.
                score = observations[k].fitness
            else:
                archive[k] = predictions[k]
            scores.append(score)
        population = breed(population, scores, args, rng, generation/max(1, args.generations-1))
    if not archive:
        x = random_unseen(n, observations, rng)
        mu, sd = gp.predict([x])
        return x, float(mu[0]), float(sd[0])
    chosen = min(archive, key=lambda k: (archive[k][0], k))
    return [int(c) for c in chosen], archive[chosen][1], archive[chosen][2]


def run_one(args, method, seed, candidates, queries, run_dir):
    started = time.perf_counter()
    n = len(candidates)
    # Each run owns a fresh index namespace; never drop indexes by a shared broad prefix.
    core.INDEX_PREFIX = 'bg_' + uuid.uuid4().hex[:12] + '_'
    evaluator = DemoEvaluator(n) if args.demo else DatabaseEvaluator(args, candidates, queries)
    observations, history, predictions = {}, [], []
    rng = random.Random(seed)
    gp = None
    path = run_dir / f'{method}_seed{seed}.json'
    base = {'method': method, 'seed': seed, 'synthetic': args.demo,
            'candidate_labels': [c.label for c in candidates],
            'workload_signature': core.config_signature(candidates, queries),
            'query_names': [q[0] for q in queries], 'history': history,
            'observations': {}, 'status': 'running', 'index_prefix': core.INDEX_PREFIX}
    def checkpoint():
        base['observations'] = {k: asdict(v) for k, v in observations.items()}
        core.atomic_json_write(path, base)
    try:
        if not args.demo:
            evaluator.validate_schema()
            base['database_metadata'] = evaluator.metadata()
        # These two real evaluations are INCLUDED in the per-method call budget.
        zeros, ones = [0]*n, [1]*n
        no = evaluator.measure(zeros)
        all_m = evaluator.measure(ones)
        sizes = evaluator.index_sizes()
        if no.explain_cost <= 0 or sum(sizes) <= 0:
            raise ValueError('Need positive baseline cost and all-candidate storage')
        def score(m):
            m.fitness = core.calculate_fitness(m, no.explain_cost, all_m.index_size_mb,
                                               n, args.storage_weight, args.count_weight)
            return m
        observations[key(zeros)], observations[key(ones)] = score(no), score(all_m)
        base['baselines'] = {'candidate_free': asdict(no), 'all_candidates': asdict(all_m)}
        base['candidate_sizes_mb'] = sizes.tolist()
        def record(k, phase, mean=None, sd=None):
            m = observations[k]
            if mean is not None:
                predictions.append({'bits': k, 'predicted_normalized_cost': mean,
                                    'predicted_std': sd,
                                    'actual_normalized_cost': m.explain_cost/no.explain_cost})
            history.append({'configuration_evaluations': len(observations),
                            'optimizer_calls': len(observations)*len(queries),
                            'best_measured_fitness': min(v.fitness for v in observations.values()),
                            'elapsed_seconds': time.perf_counter()-started, 'phase': phase})
            checkpoint()
        record(key(ones), 'baselines')
        # Same warmup chromosome sequence for both methods in each paired seed.
        while len(observations) < args.initial_samples:
            x = random_unseen(n, observations, rng)
            observations[key(x)] = score(evaluator.measure(x))
            record(key(x), 'warmup')
        base['warmup_bits'] = list(observations)
        if method == 'bayesian_ga':
            gp = GPOracle(n, seed, args.gp_noise)
            while len(observations) < args.budget:
                gp.fit(observations, no.explain_cost)
                x, mean, sd = propose_gp(gp, observations, sizes, args, rng)
                observations[key(x)] = score(evaluator.measure(x))
                record(key(x), 'bayesian_search', mean, sd)
                print(f'{method} seed={seed} measured={len(observations)}/{args.budget} '
                      f'best={history[-1]["best_measured_fitness"]:.6f}', flush=True)
        else:
            population = core.unique_population(
                [[int(c) for c in k] for k in observations], args.population, n,
                args.initial_density, rng)
            generation = 0
            while len(observations) < args.budget:
                previous = len(observations)
                for x in population:
                    k = key(x)
                    if k not in observations:
                        observations[k] = score(evaluator.measure(x))
                        record(k, 'pure_ga_search')
                    if len(observations) == args.budget:
                        break
                if len(observations) == args.budget:
                    break
                scores = [observations[key(x)].fitness for x in population]
                progress = (len(observations)-args.initial_samples)/max(1,args.budget-args.initial_samples)
                population = breed(population, scores, args, rng, progress)
                if len(observations) == previous:
                    population[-1] = random_unseen(n, observations, rng)
                generation += 1
            base['pure_ga_generations'] = generation
        best_key = min(observations, key=lambda k: observations[k].fitness)
        best_bits = [int(c) for c in best_key]
        base['search_seconds'] = time.perf_counter() - started
        # Identical extra remeasurement per method, explicitly OUTSIDE search budget.
        final = score(evaluator.measure(best_bits))
        base['final_best'] = {'bits': best_key,
                              'indexes': core.labels_for_bits(best_bits, candidates),
                              'search_metrics': asdict(observations[best_key]),
                              'remeasured_metrics': asdict(final),
                              'cost_reduction_percent': 100*(1-final.explain_cost/no.explain_cost)}
        base['accounting'] = {'search_configuration_evaluations': len(observations),
                              'search_optimizer_calls': len(observations)*len(queries),
                              'final_validation_configuration_evaluations': 1,
                              'final_validation_optimizer_calls': len(queries),
                              'explain_analyze_calls': 0,
                              'gp_predicted_configurations': gp.predicted_configurations if gp else 0,
                              'gp_fit_seconds': gp.fit_seconds if gp else 0.}
        base['online_predictions_before_measurement'] = predictions
        if gp:
            base['gp_kernel'] = str(gp.model.kernel_)
            base['gp_fit_warnings'] = sorted(set(gp.fit_warnings))
            errors = [p['predicted_normalized_cost']-p['actual_normalized_cost'] for p in predictions]
            base['online_surrogate_mae_normalized_cost'] = float(np.mean(np.abs(errors)))
            # Observations + settings can reconstruct a final model including every measurement.
            # The recorded kernel is from the last acquisition fit, before the final observation.
        if args.analyze_final:
            # Sequential warm-cache comparison with alternating baseline/winner order.
            # Each configuration gets one discarded warmup and R measured runs.
            validations = {}
            configs = [('candidate_free', zeros), ('winner', best_bits)]
            if seed % 2 == 0:
                configs.reverse()
            for name, bits in configs:
                evaluator.analyze_final(bits, 1)
                validations[name] = evaluator.analyze_final(bits, args.analyze_repeats)
            base['runtime_validation'] = validations
            base['accounting']['explain_analyze_calls'] = 2*(1+args.analyze_repeats)*len(queries)
        base['status'] = 'completed'
        base['total_wall_seconds_before_cleanup'] = time.perf_counter()-started
        checkpoint()
        return base
    except BaseException as exc:
        base['status'] = 'failed'
        base['error'] = f'{type(exc).__name__}: {exc}'
        checkpoint()
        raise
    finally:
        try:
            evaluator.drop_managed_indexes()
        finally:
            evaluator.close()


def summarize(results, folder):
    rows = []
    for r in results:
        m = r['final_best']['remeasured_metrics']
        row = {'seed': r['seed'], 'method': r['method'], 'synthetic': r['synthetic'],
               'fitness': m['fitness'], 'explain_cost': m['explain_cost'],
               'index_size_mb': m['index_size_mb'], 'index_count': m['index_count'],
               'search_seconds': r['search_seconds'],
               'optimizer_calls': r['accounting']['search_optimizer_calls'],
               'bits': r['final_best']['bits']}
        if 'runtime_validation' in r:
            v = r['runtime_validation']
            row['winner_execution_ms'] = v['winner']['total_execution_ms_median']
            row['candidate_free_execution_ms'] = v['candidate_free']['total_execution_ms_median']
        rows.append(row)
    with (folder/'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {'synthetic': results[0]['synthetic'], 'methods': {}, 'paired': {}}
    for method in sorted({r['method'] for r in rows}):
        subset = [r for r in rows if r['method'] == method]
        summary['methods'][method] = {}
        for metric in ['fitness','explain_cost','index_size_mb','index_count','search_seconds','optimizer_calls']:
            x = [r[metric] for r in subset]
            summary['methods'][method][metric] = {'n': len(x), 'mean': statistics.mean(x),
                'std': statistics.stdev(x) if len(x)>1 else 0., 'min': min(x), 'max': max(x)}
    by = {(r['seed'],r['method']):r for r in rows}
    seeds = sorted({r['seed'] for r in rows})
    for metric in ['fitness', 'search_seconds']:
        differences = np.array([by[s,'bayesian_ga'][metric]-by[s,'pure_ga'][metric] for s in seeds])
        mean = float(differences.mean())
        half = float(t.ppf(.975,len(seeds)-1)*differences.std(ddof=1)/math.sqrt(len(seeds))) if len(seeds)>1 else None
        # Conditional on this fixed workload/candidate set; zero differences are ties.
        summary['paired'][metric] = {'difference': 'bayesian_ga minus pure_ga; negative favors Bayesian',
            'mean_difference': mean, 't_interval_95': [mean-half,mean+half] if half is not None else None,
            'bayesian_wins': int((differences < -1e-10).sum()),
            'ties': int((np.abs(differences) <= 1e-10).sum()),
            'pure_ga_wins': int((differences > 1e-10).sum()),
            'wilcoxon_two_sided_p': float(wilcoxon(differences).pvalue) if np.any(differences) and len(seeds)>1 else None}
    core.atomic_json_write(folder/'statistics.json', summary)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1,2,figsize=(12,4.5))
        for method, color in [('pure_ga','#596579'),('bayesian_ga','#067c76')]:
            subset = [r for r in results if r['method'] == method]
            grid = sorted(set(h['configuration_evaluations'] for r in subset for h in r['history']))
            values = []
            for r in subset:
                h = r['history']; xs = [p['configuration_evaluations'] for p in h]
                ys = [p['best_measured_fitness'] for p in h]
                values.append([ys[max(0,np.searchsorted(xs,x,side='right')-1)] for x in grid])
            values = np.asarray(values)
            avg = values.mean(axis=0); sd = values.std(axis=0,ddof=1) if len(subset)>1 else np.zeros(len(grid))
            axes[0].plot(grid,avg,label=method,color=color)
            axes[0].fill_between(grid,avg-sd,avg+sd,alpha=.15,color=color)
        for s in seeds:
            axes[1].plot([0,1],[by[s,'pure_ga']['fitness'],by[s,'bayesian_ga']['fitness']],marker='o',alpha=.6)
        axes[0].set(xlabel='Measured configurations (includes warmup)',ylabel='Best measured fitness',title='Mean ± SD across seeds')
        axes[0].legend(); axes[1].set(xticks=[0,1],xticklabels=['Pure GA','Bayesian + GA'],ylabel='Remeasured final fitness',title='Paired seeds; lower is better')
        fig.suptitle('SYNTHETIC DEMO — NOT TPC-H RESULTS' if summary['synthetic'] else 'TPC-H optimizer-cost comparison')
        fig.tight_layout(); fig.savefig(folder/'comparison.png',dpi=170); plt.close(fig)
    except ImportError:
        print('matplotlib unavailable: skipped plot; CSV/JSON saved')
    return summary


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queries',type=Path)
    p.add_argument('--screening-csv',type=Path)
    p.add_argument('--top-k',type=int)
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(1,11)))
    p.add_argument('--budget',type=int,default=120,help='Real configurations per method/seed, including warmup and two baselines')
    p.add_argument('--initial-samples',type=int,default=24,help='Common measured starting set, including two baselines')
    p.add_argument('--population',type=int,default=40)
    p.add_argument('--generations',type=int,default=30,help='Inner surrogate GA generations per acquired configuration')
    p.add_argument('--elite-size',type=int,default=2)
    p.add_argument('--tournament-size',type=int,default=3)
    p.add_argument('--crossover-probability',type=float,default=.8)
    p.add_argument('--mutation-start',type=float,default=.20)
    p.add_argument('--mutation-end',type=float,default=.01)
    p.add_argument('--initial-density',type=float,default=.25)
    p.add_argument('--storage-weight',type=float,default=.05)
    p.add_argument('--count-weight',type=float,default=.02)
    p.add_argument('--kappa',type=float,default=2.,help='LCB uncertainty coefficient; 0 uses posterior mean only')
    p.add_argument('--gp-noise',type=float,default=1e-6,help='GP diagonal regularization in standardized target space')
    p.add_argument('--output-dir',type=Path,default=Path('bayesian_ga_results'))
    p.add_argument('--dbname',default=os.getenv('PGDATABASE','tpch'))
    p.add_argument('--user',default=os.getenv('PGUSER','postgres'))
    p.add_argument('--host',default=os.getenv('PGHOST','localhost'))
    p.add_argument('--port',type=int,default=int(os.getenv('PGPORT','5432')))
    p.add_argument('--schema',default='public')
    p.add_argument('--statement-timeout-ms',type=int,default=300000)
    p.add_argument('--scale-factor',type=float,help='Record the actual dbgen scale factor; never inferred from cost')
    p.add_argument('--hardware-label',default='',help='Database server CPU/RAM/storage description')
    p.add_argument('--analyze-final',action='store_true')
    p.add_argument('--analyze-repeats',type=int,default=3)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--demo',action='store_true')
    p.add_argument('--demo-bits',type=int,default=8)
    a = p.parse_args()
    if not a.demo and not a.queries: p.error('--queries is required unless --demo')
    if a.demo and a.analyze_final: p.error('--analyze-final requires PostgreSQL')
    if len(set(a.seeds)) != len(a.seeds): p.error('Seeds must be distinct')
    if any(s < 0 or s >= 2**32 for s in a.seeds): p.error('Seeds must be in [0, 2^32)')
    if not 4 <= a.initial_samples < a.budget: p.error('Require 4 <= initial-samples < budget')
    if a.population < 4 or a.generations < 1: p.error('Need population >= 4 and generations >= 1')
    if not 1 <= a.elite_size < a.population or a.tournament_size < 1: p.error('Invalid selection parameters')
    if not 0 <= a.mutation_end <= a.mutation_start <= 1: p.error('Invalid mutation range')
    if not 0 <= a.crossover_probability <= 1 or not 0 < a.initial_density < 1: p.error('Invalid probabilities')
    if min(a.storage_weight,a.count_weight,a.kappa) < 0 or a.gp_noise <= 0: p.error('Invalid weights/noise')
    if a.analyze_repeats < 1 or a.statement_timeout_ms < 0: p.error('Invalid repeats/timeout')
    if not 5 <= a.demo_bits <= 20: p.error('demo-bits must be 5..20')
    return a


def main():
    args = parse_args()
    if args.demo:
        candidates = [core.Candidate('synthetic',(f'x{i}',)) for i in range(args.demo_bits)]
        queries = [('synthetic_objective','NOT SQL; NOT TPC-H')]
    else:
        candidates = core.load_candidates(args.screening_csv,args.top_k)
        queries = core.load_queries(args.queries,False)
        numbers = sorted(int(''.join(filter(str.isdigit,name))) for name,_ in queries)
        if numbers != list(range(1,23)):
            raise ValueError('Require exactly Q1 through Q22, with no duplicate query numbers')
    n = len(candidates)
    if n < 2 or max(args.population,args.budget) > 2**n:
        raise ValueError('Population and budget must fit the unique configuration space')
    if args.dry_run:
        if args.demo:
            print('Synthetic configuration valid'); return
        core.INDEX_PREFIX = 'bg_' + uuid.uuid4().hex[:12] + '_'
        e = DatabaseEvaluator(args,candidates,queries)
        try:
            e.validate_schema(); e.total_explain_cost()
            print(json.dumps({'candidates':[c.label for c in candidates],
                              'query_count':len(queries),'metadata':e.metadata()},indent=2))
            print('Dry run passed: 22 queries planned; no indexes created')
        finally: e.close()
        return
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('Output directory must be new/empty: use a fresh --output-dir')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    manifest = {'parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                'versions':{'python':platform.python_version(),'numpy':np.__version__,
                            'scipy':scipy.__version__,'sklearn':sklearn.__version__},
                'client_platform':platform.platform(), 'synthetic':args.demo,
                'screening_sha256':hashlib.sha256(args.screening_csv.read_bytes()).hexdigest() if args.screening_csv else None,
                'workload_signature':core.config_signature(candidates,queries),
                'protocol':'Equal real configuration budgets; common warmup; no cross-run cache; alternating method order'}
    core.atomic_json_write(args.output_dir/'manifest.json',manifest)
    results = []
    with threadpool_limits(limits=1):
        for position,seed in enumerate(args.seeds):
            methods = ['pure_ga','bayesian_ga'] if position%2 == 0 else ['bayesian_ga','pure_ga']
            for method in methods:
                print(f'\nStarting {method}, seed {seed}, budget {args.budget}',flush=True)
                results.append(run_one(args,method,seed,candidates,queries,args.output_dir))
            summarize(results,args.output_dir)
    print(f'Completed {len(args.seeds)} paired seeds. Results: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
