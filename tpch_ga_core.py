"""Genetic Algorithm index selection for a PostgreSQL TPC-H database.

The program evaluates *joint index configurations*.  Each chromosome bit maps
to one single-column or composite TPC-H index candidate.  Fitness uses
normalized PostgreSQL EXPLAIN cost, index storage, and index count.  Previously
evaluated chromosomes are cached because real index builds are expensive.

Use --help and README.md for setup and examples.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

try:
    import psycopg2
    from psycopg2 import sql
except ImportError:  # pragma: no cover - checked when a database run starts
    psycopg2 = None
    sql = None


INDEX_PREFIX = "tpch_ga_idx_"


@dataclass(frozen=True)
class Candidate:
    table: str
    columns: tuple[str, ...]

    @property
    def label(self) -> str:
        return f"{self.table}({', '.join(self.columns)})"

    def index_name(self, position: int) -> str:
        digest = hashlib.sha1(self.label.encode("utf-8")).hexdigest()[:8]
        base = re.sub(r"[^a-z0-9]+", "_", self.table.lower()).strip("_")
        return f"{INDEX_PREFIX}{position:02d}_{base}_{digest}"[:63]


BUILTIN_CANDIDATES: tuple[Candidate, ...] = (
    Candidate("lineitem", ("l_shipdate",)),
    Candidate("lineitem", ("l_commitdate",)),
    Candidate("lineitem", ("l_receiptdate",)),
    Candidate("lineitem", ("l_orderkey",)),
    Candidate("lineitem", ("l_partkey",)),
    Candidate("lineitem", ("l_suppkey",)),
    Candidate("lineitem", ("l_discount",)),
    Candidate("lineitem", ("l_extendedprice",)),
    Candidate("lineitem", ("l_shipdate", "l_discount", "l_extendedprice")),
    Candidate("lineitem", ("l_orderkey", "l_extendedprice", "l_discount")),
    Candidate("lineitem", ("l_partkey", "l_suppkey")),
    Candidate("orders", ("o_orderdate",)),
    Candidate("orders", ("o_custkey",)),
    Candidate("orders", ("o_orderpriority",)),
    Candidate("orders", ("o_orderstatus",)),
    Candidate("orders", ("o_custkey", "o_orderdate")),
    Candidate("customer", ("c_custkey",)),
    Candidate("customer", ("c_mktsegment",)),
    Candidate("customer", ("c_nationkey",)),
    Candidate("customer", ("c_mktsegment", "c_custkey")),
    Candidate("part", ("p_partkey",)),
    Candidate("part", ("p_brand",)),
    Candidate("part", ("p_type",)),
    Candidate("part", ("p_size",)),
    Candidate("partsupp", ("ps_partkey",)),
    Candidate("partsupp", ("ps_suppkey",)),
    Candidate("partsupp", ("ps_supplycost",)),
    Candidate("partsupp", ("ps_partkey", "ps_suppkey")),
    Candidate("supplier", ("s_suppkey",)),
    Candidate("supplier", ("s_nationkey",)),
    Candidate("nation", ("n_nationkey",)),
    Candidate("nation", ("n_regionkey",)),
    Candidate("region", ("r_regionkey",)),
)


@dataclass
class Metrics:
    explain_cost: float
    index_size_mb: float
    index_count: int
    index_build_seconds: float
    fitness: float | None = None


def numeric_query_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    return (int(match.group(1)) if match else 10**9, path.name)


def strip_sql_comments(query: str) -> str:
    query = re.sub(r"/\*.*?\*/", " ", query, flags=re.DOTALL)
    query = re.sub(r"--[^\n]*", " ", query)
    return query.strip()


def load_queries(query_dir: Path, allow_partial: bool) -> list[tuple[str, str]]:
    files = sorted(query_dir.glob("q*.sql"), key=numeric_query_key)
    if not files:
        raise FileNotFoundError(f"No q*.sql files found in {query_dir}")
    if len(files) != 22 and not allow_partial:
        raise ValueError(
            f"Expected 22 TPC-H queries, found {len(files)}. "
            "Use --allow-partial-workload only for a test run."
        )

    loaded: list[tuple[str, str]] = []
    for path in files:
        query = strip_sql_comments(path.read_text(encoding="utf-8"))
        query = query.rstrip().rstrip(";").strip()
        if not query:
            raise ValueError(f"Empty query file: {path}")
        if ";" in query:
            raise ValueError(f"Only one SQL statement is allowed in {path}")
        first = query.split(None, 1)[0].lower()
        if first not in {"select", "with"}:
            raise ValueError(f"TPC-H query must begin with SELECT or WITH: {path}")
        loaded.append((path.stem, query))
    return loaded


def candidate_from_csv_row(row: dict[str, str]) -> Candidate:
    table = row["table"].strip().lower()
    columns = tuple(part.strip().lower() for part in row["column"].split(","))
    if not table or not columns or any(not column for column in columns):
        raise ValueError(f"Invalid candidate row: {row}")
    return Candidate(table, columns)


def load_candidates(screening_csv: Path | None, top_k: int | None) -> list[Candidate]:
    if screening_csv is None:
        candidates = list(BUILTIN_CANDIDATES)
        if top_k is not None:
            raise ValueError("--top-k requires --screening-csv")
        return candidates

    with screening_csv.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {"table", "column", "reward_percent"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Screening CSV must contain columns: {sorted(required)}")

    ranked = sorted(rows, key=lambda row: float(row["reward_percent"]), reverse=True)
    if top_k is not None:
        if top_k < 2:
            raise ValueError("--top-k must be at least 2")
        ranked = ranked[:top_k]

    candidates: list[Candidate] = []
    seen: set[Candidate] = set()
    for row in ranked:
        candidate = candidate_from_csv_row(row)
        if candidate not in seen:
            seen.add(candidate)
            candidates.append(candidate)
    return candidates


def bits_to_key(bits: Sequence[int]) -> str:
    return "".join(str(int(bit)) for bit in bits)


def config_signature(candidates: Sequence[Candidate], queries: Sequence[tuple[str, str]]) -> str:
    payload = {
        "candidates": [candidate.label for candidate in candidates],
        "queries": queries,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class EvaluationCache:
    def __init__(self, path: Path, signature: str):
        self.path = path
        self.signature = signature
        self.values: dict[str, dict] = {}
        if path.exists():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved.get("signature") == signature:
                    self.values = saved.get("metrics", {})
                else:
                    print("Ignoring cache because candidates or queries changed.")
            except (json.JSONDecodeError, OSError):
                print("Ignoring unreadable cache file.")

    def get(self, bits: Sequence[int]) -> Metrics | None:
        value = self.values.get(bits_to_key(bits))
        return Metrics(**value) if value else None

    def put(self, bits: Sequence[int], metrics: Metrics) -> None:
        self.values[bits_to_key(bits)] = asdict(metrics)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps({"signature": self.signature, "metrics": self.values}, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.path)


class PostgresEvaluator:
    def __init__(
        self,
        connection_kwargs: dict,
        schema: str,
        candidates: Sequence[Candidate],
        queries: Sequence[tuple[str, str]],
        statement_timeout_ms: int,
    ):
        self.connection_kwargs = connection_kwargs
        self.schema = schema
        self.candidates = list(candidates)
        self.queries = list(queries)
        self.statement_timeout_ms = statement_timeout_ms
        self.connection = psycopg2.connect(**connection_kwargs)
        self.connection.autocommit = False
        if statement_timeout_ms > 0:
            with self.connection.cursor() as cursor:
                cursor.execute(
                    "SELECT set_config('statement_timeout', %s, false)",
                    (str(statement_timeout_ms),),
                )
            self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def validate_schema(self) -> None:
        missing: list[str] = []
        with self.connection.cursor() as cursor:
            for candidate in self.candidates:
                for column in candidate.columns:
                    cursor.execute(
                        """
                        SELECT 1
                        FROM information_schema.columns
                        WHERE table_schema = %s AND table_name = %s AND column_name = %s
                        """,
                        (self.schema, candidate.table, column),
                    )
                    if cursor.fetchone() is None:
                        missing.append(f"{self.schema}.{candidate.table}.{column}")
        self.connection.rollback()
        if missing:
            raise ValueError("Missing TPC-H columns:\n  " + "\n  ".join(sorted(set(missing))))

    def validate_queries(self) -> None:
        """Ask PostgreSQL to plan every workload query before the long run."""
        self.drop_managed_indexes()
        self.total_explain_cost()

    def existing_index_inventory(self) -> list[dict[str, str]]:
        """List non-GA indexes that remain active throughout the experiment."""
        with self.connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT tablename, indexname, indexdef
                FROM pg_indexes
                WHERE schemaname = %s AND left(indexname, length(%s)) <> %s
                ORDER BY tablename, indexname
                """,
                (self.schema, INDEX_PREFIX, INDEX_PREFIX),
            )
            rows = cursor.fetchall()
        self.connection.rollback()
        return [
            {"table": table, "index_name": name, "definition": definition}
            for table, name, definition in rows
        ]

    def drop_managed_indexes(self) -> None:
        self.connection.rollback()
        with self.connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT schemaname, indexname
                FROM pg_indexes
                WHERE schemaname = %s AND left(indexname, length(%s)) = %s
                """,
                (self.schema, INDEX_PREFIX, INDEX_PREFIX),
            )
            indexes = cursor.fetchall()
            for index_schema, index_name in indexes:
                cursor.execute(
                    sql.SQL("DROP INDEX IF EXISTS {}.{}").format(
                        sql.Identifier(index_schema), sql.Identifier(index_name)
                    )
                )
        self.connection.commit()

    def apply_configuration(self, bits: Sequence[int]) -> list[str]:
        if len(bits) != len(self.candidates):
            raise ValueError("Chromosome length does not match candidate count")
        self.drop_managed_indexes()
        created: list[str] = []
        with self.connection.cursor() as cursor:
            for position, (bit, candidate) in enumerate(zip(bits, self.candidates)):
                if not bit:
                    continue
                index_name = candidate.index_name(position)
                column_sql = sql.SQL(", ").join(sql.Identifier(col) for col in candidate.columns)
                statement = sql.SQL("CREATE INDEX {} ON {}.{} ({})").format(
                    sql.Identifier(index_name),
                    sql.Identifier(self.schema),
                    sql.Identifier(candidate.table),
                    column_sql,
                )
                cursor.execute(statement)
                created.append(index_name)
        self.connection.commit()
        return created

    def total_explain_cost(self) -> float:
        total = 0.0
        with self.connection.cursor() as cursor:
            for query_name, query in self.queries:
                try:
                    cursor.execute("EXPLAIN (FORMAT JSON) " + query)
                    result = cursor.fetchone()[0][0]
                    total += float(result["Plan"]["Total Cost"])
                except Exception as exc:
                    self.connection.rollback()
                    raise RuntimeError(f"Failed to EXPLAIN {query_name}: {exc}") from exc
        self.connection.rollback()
        return total

    def managed_index_size_mb(self) -> float:
        with self.connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT COALESCE(SUM(pg_relation_size((quote_ident(schemaname) || '.' ||
                                      quote_ident(indexname))::regclass)), 0)
                FROM pg_indexes
                WHERE schemaname = %s AND left(indexname, length(%s)) = %s
                """,
                (self.schema, INDEX_PREFIX, INDEX_PREFIX),
            )
            size_bytes = int(cursor.fetchone()[0])
        self.connection.rollback()
        return size_bytes / (1024.0 * 1024.0)

    def measure(self, bits: Sequence[int]) -> Metrics:
        start = time.perf_counter()
        self.apply_configuration(bits)
        build_seconds = time.perf_counter() - start
        return Metrics(
            explain_cost=self.total_explain_cost(),
            index_size_mb=self.managed_index_size_mb(),
            index_count=sum(bits),
            index_build_seconds=build_seconds,
        )

    def analyze_final(self, bits: Sequence[int], repeats: int) -> dict:
        self.apply_configuration(bits)
        per_query: dict[str, list[float]] = {name: [] for name, _ in self.queries}
        planning: dict[str, list[float]] = {name: [] for name, _ in self.queries}
        for _ in range(repeats):
            with self.connection.cursor() as cursor:
                for query_name, query in self.queries:
                    cursor.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + query)
                    result = cursor.fetchone()[0][0]
                    per_query[query_name].append(float(result.get("Execution Time", 0.0)))
                    planning[query_name].append(float(result.get("Planning Time", 0.0)))
            self.connection.rollback()

        query_summary = {}
        for query_name in per_query:
            query_summary[query_name] = {
                "execution_ms_median": statistics.median(per_query[query_name]),
                "execution_ms_runs": per_query[query_name],
                "planning_ms_median": statistics.median(planning[query_name]),
            }
        totals = [sum(per_query[name][run] for name in per_query) for run in range(repeats)]
        return {
            "repeats": repeats,
            "total_execution_ms_runs": totals,
            "total_execution_ms_median": statistics.median(totals),
            "queries": query_summary,
        }


def calculate_fitness(
    metrics: Metrics,
    no_index_cost: float,
    all_index_size_mb: float,
    candidate_count: int,
    storage_weight: float,
    count_weight: float,
) -> float:
    normalized_cost = metrics.explain_cost / max(no_index_cost, 1e-12)
    normalized_storage = metrics.index_size_mb / max(all_index_size_mb, 1e-12)
    normalized_count = metrics.index_count / max(candidate_count, 1)
    return normalized_cost + storage_weight * normalized_storage + count_weight * normalized_count


def random_individual(length: int, density: float, rng: random.Random) -> list[int]:
    return [1 if rng.random() < density else 0 for _ in range(length)]


def tournament(population, fitnesses, size: int, rng: random.Random) -> list[int]:
    positions = rng.sample(range(len(population)), k=min(size, len(population)))
    winner = min(positions, key=lambda index: fitnesses[index])
    return population[winner][:]


def crossover(parent_a, parent_b, probability: float, rng: random.Random):
    if len(parent_a) < 3 or rng.random() >= probability:
        return parent_a[:], parent_b[:]
    point_a, point_b = sorted(rng.sample(range(1, len(parent_a)), 2))
    child_a = parent_a[:point_a] + parent_b[point_a:point_b] + parent_a[point_b:]
    child_b = parent_b[:point_a] + parent_a[point_a:point_b] + parent_b[point_b:]
    return child_a, child_b


def mutate(individual, probability: float, rng: random.Random) -> list[int]:
    return [1 - bit if rng.random() < probability else bit for bit in individual]


def unique_population(
    individuals: Iterable[list[int]],
    target_size: int,
    length: int,
    density: float,
    rng: random.Random,
) -> list[list[int]]:
    unique: dict[str, list[int]] = {}
    for individual in individuals:
        unique.setdefault(bits_to_key(individual), individual)
    attempts = 0
    while len(unique) < target_size:
        candidate = random_individual(length, density, rng)
        unique.setdefault(bits_to_key(candidate), candidate)
        attempts += 1
        if attempts > target_size * 100:
            break
    return list(unique.values())[:target_size]


def labels_for_bits(bits: Sequence[int], candidates: Sequence[Candidate]) -> list[str]:
    return [candidate.label for bit, candidate in zip(bits, candidates) if bit]


def atomic_json_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_ga(args: argparse.Namespace) -> dict:
    if psycopg2 is None:
        raise SystemExit("Install psycopg2-binary: pip install psycopg2-binary")
    queries = load_queries(args.queries, args.allow_partial_workload)
    candidates = load_candidates(args.screening_csv, args.top_k)
    if len(candidates) > 24:
        print(
            f"WARNING: {len(candidates)} candidates create a 2^{len(candidates)} search space. "
            "Index building can be very slow; --top-k 16 is recommended for the first run."
        )

    connection_kwargs = {
        "dbname": args.dbname,
        "user": args.user,
        "host": args.host,
        "port": args.port,
    }
    if args.password:
        connection_kwargs["password"] = args.password

    print(f"Loaded {len(queries)} queries and {len(candidates)} index candidates.")
    print(f"Search space: 2^{len(candidates)} = {2 ** len(candidates):,} configurations")
    for position, candidate in enumerate(candidates):
        print(f"  Gene {position:02d}: {candidate.label}")

    evaluator = PostgresEvaluator(
        connection_kwargs,
        args.schema,
        candidates,
        queries,
        args.statement_timeout_ms,
    )
    evaluator.validate_schema()
    evaluator.validate_queries()
    existing_indexes = evaluator.existing_index_inventory()
    print(f"Existing non-GA indexes preserved during evaluation: {len(existing_indexes)}")
    if args.dry_run:
        evaluator.drop_managed_indexes()
        evaluator.close()
        print("Dry run successful: database schema, candidates, and query files are valid.")
        return {}

    signature = config_signature(candidates, queries)
    cache = EvaluationCache(args.cache, signature)
    rng = random.Random(args.seed)
    zeros = [0] * len(candidates)
    ones = [1] * len(candidates)

    try:
        print("\nMeasuring no-index baseline...")
        no_metrics = cache.get(zeros) or evaluator.measure(zeros)
        cache.put(zeros, no_metrics)
        print(f"  EXPLAIN cost: {no_metrics.explain_cost:,.2f}")

        print("Measuring all-candidate baseline...")
        all_metrics = cache.get(ones) or evaluator.measure(ones)
        cache.put(ones, all_metrics)
        print(
            f"  EXPLAIN cost: {all_metrics.explain_cost:,.2f}; "
            f"index size: {all_metrics.index_size_mb:,.2f} MB"
        )

        for metrics in (no_metrics, all_metrics):
            metrics.fitness = calculate_fitness(
                metrics,
                no_metrics.explain_cost,
                all_metrics.index_size_mb,
                len(candidates),
                args.storage_weight,
                args.count_weight,
            )
        cache.put(zeros, no_metrics)
        cache.put(ones, all_metrics)

        seeds = [zeros, ones]
        population = unique_population(
            seeds + [random_individual(len(candidates), args.initial_density, rng)
                     for _ in range(args.population)],
            args.population,
            len(candidates),
            args.initial_density,
            rng,
        )

        best_bits: list[int] | None = None
        best_fitness = float("inf")
        history: list[dict] = []
        run_started = time.time()

        result = {
            "experiment": "TPC-H joint index selection with a genetic algorithm",
            "created_unix_time": run_started,
            "database": {"dbname": args.dbname, "schema": args.schema, "host": args.host},
            "existing_indexes_preserved": existing_indexes,
            "query_count": len(queries),
            "query_names": [name for name, _ in queries],
            "candidate_count": len(candidates),
            "search_space_size": 2 ** len(candidates),
            "candidates": [candidate.label for candidate in candidates],
            "params": {
                "population": args.population,
                "generations": args.generations,
                "crossover_probability": args.crossover_probability,
                "mutation_start": args.mutation_start,
                "mutation_end": args.mutation_end,
                "tournament_size": args.tournament_size,
                "elite_size": args.elite_size,
                "initial_density": args.initial_density,
                "storage_weight": args.storage_weight,
                "count_weight": args.count_weight,
                "seed": args.seed,
            },
            "baselines": {
                "no_index": asdict(no_metrics),
                "all_candidates": asdict(all_metrics),
            },
            "history": history,
        }

        for generation in range(1, args.generations + 1):
            generation_start = time.perf_counter()
            mutation_probability = args.mutation_start
            if args.generations > 1:
                mutation_probability -= (generation - 1) * (
                    (args.mutation_start - args.mutation_end) / (args.generations - 1)
                )

            fitnesses: list[float] = []
            metrics_list: list[Metrics] = []
            new_evaluations = 0
            cache_hits = 0
            for individual in population:
                metrics = cache.get(individual)
                if metrics is None:
                    metrics = evaluator.measure(individual)
                    new_evaluations += 1
                else:
                    cache_hits += 1
                metrics.fitness = calculate_fitness(
                    metrics,
                    no_metrics.explain_cost,
                    all_metrics.index_size_mb,
                    len(candidates),
                    args.storage_weight,
                    args.count_weight,
                )
                cache.put(individual, metrics)
                fitnesses.append(metrics.fitness)
                metrics_list.append(metrics)

            best_position = min(range(len(population)), key=lambda i: fitnesses[i])
            generation_best = population[best_position][:]
            generation_best_metrics = metrics_list[best_position]
            if fitnesses[best_position] < best_fitness:
                best_fitness = fitnesses[best_position]
                best_bits = generation_best[:]

            record = {
                "generation": generation,
                "best_fitness": min(fitnesses),
                "average_fitness": statistics.fmean(fitnesses),
                "worst_fitness": max(fitnesses),
                "best_ever_fitness": best_fitness,
                "generation_best_bits": bits_to_key(generation_best),
                "generation_best_indexes": labels_for_bits(generation_best, candidates),
                "generation_best_metrics": asdict(generation_best_metrics),
                "mutation_probability": mutation_probability,
                "new_evaluations": new_evaluations,
                "cache_hits": cache_hits,
                "elapsed_seconds": time.perf_counter() - generation_start,
            }
            history.append(record)
            result["best_so_far"] = {
                "bits": bits_to_key(best_bits),
                "fitness": best_fitness,
                "indexes": labels_for_bits(best_bits, candidates),
            }
            atomic_json_write(args.output, result)

            print(
                f"Gen {generation:03d}/{args.generations} | "
                f"best {record['best_fitness']:.6f} | avg {record['average_fitness']:.6f} | "
                f"indexes {generation_best_metrics.index_count:02d} | "
                f"new {new_evaluations:02d} cache {cache_hits:02d} | "
                f"{record['elapsed_seconds']:.1f}s"
            )

            ranked = sorted(range(len(population)), key=lambda i: fitnesses[i])
            next_population = [population[i][:] for i in ranked[: args.elite_size]]
            while len(next_population) < args.population:
                parent_a = tournament(population, fitnesses, args.tournament_size, rng)
                parent_b = tournament(population, fitnesses, args.tournament_size, rng)
                child_a, child_b = crossover(
                    parent_a, parent_b, args.crossover_probability, rng
                )
                next_population.append(mutate(child_a, mutation_probability, rng))
                if len(next_population) < args.population:
                    next_population.append(mutate(child_b, mutation_probability, rng))
            population = unique_population(
                next_population,
                args.population,
                len(candidates),
                args.initial_density,
                rng,
            )

        assert best_bits is not None
        final_metrics = evaluator.measure(best_bits)
        final_metrics.fitness = calculate_fitness(
            final_metrics,
            no_metrics.explain_cost,
            all_metrics.index_size_mb,
            len(candidates),
            args.storage_weight,
            args.count_weight,
        )
        result["final_best"] = {
            "bits": bits_to_key(best_bits),
            "indexes": labels_for_bits(best_bits, candidates),
            "metrics": asdict(final_metrics),
            "explain_cost_reduction_vs_no_index_percent": 100.0
            * (no_metrics.explain_cost - final_metrics.explain_cost)
            / no_metrics.explain_cost,
            "explain_cost_reduction_vs_all_candidates_percent": 100.0
            * (all_metrics.explain_cost - final_metrics.explain_cost)
            / all_metrics.explain_cost,
        }

        if args.analyze_final:
            print("Running final EXPLAIN ANALYZE validation...")
            result["final_runtime_validation"] = evaluator.analyze_final(
                best_bits, args.analyze_repeats
            )

        result["total_wall_seconds"] = time.time() - run_started
        atomic_json_write(args.output, result)

        print("\nBest joint TPC-H index configuration:")
        for label in result["final_best"]["indexes"]:
            print("  - " + label)
        print(f"Fitness: {final_metrics.fitness:.6f}")
        print(
            "EXPLAIN cost reduction vs no-index: "
            f"{result['final_best']['explain_cost_reduction_vs_no_index_percent']:.2f}%"
        )
        print(f"Results saved to: {args.output.resolve()}")

        if not args.keep_best:
            evaluator.drop_managed_indexes()
        else:
            evaluator.apply_configuration(best_bits)
            print("Best indexes were left installed because --keep-best was specified.")
        return result
    finally:
        if not args.keep_best:
            try:
                evaluator.drop_managed_indexes()
            except Exception:
                pass
        evaluator.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GA-based joint index selection on PostgreSQL TPC-H"
    )
    parser.add_argument("--queries", type=Path, required=True,
                        help="Directory containing q1.sql through q22.sql")
    parser.add_argument("--screening-csv", type=Path,
                        help="Optional gadis_rewards.csv used to rank candidates")
    parser.add_argument("--top-k", type=int,
                        help="Use only the top K candidates from --screening-csv")
    parser.add_argument("--allow-partial-workload", action="store_true",
                        help="Permit fewer than 22 queries for a quick test only")

    parser.add_argument("--dbname", default=os.getenv("PGDATABASE", "tpch"))
    parser.add_argument("--user", default=os.getenv("PGUSER", "postgres"))
    parser.add_argument("--password", default=os.getenv("PGPASSWORD"),
                        help="Prefer PGPASSWORD or .pgpass instead of command-line text")
    parser.add_argument("--host", default=os.getenv("PGHOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PGPORT", "5432")))
    parser.add_argument("--schema", default="public")
    parser.add_argument("--statement-timeout-ms", type=int, default=0)

    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--crossover-probability", type=float, default=0.8)
    parser.add_argument("--mutation-start", type=float, default=0.20)
    parser.add_argument("--mutation-end", type=float, default=0.01)
    parser.add_argument("--tournament-size", type=int, default=3)
    parser.add_argument("--elite-size", type=int, default=2)
    parser.add_argument("--initial-density", type=float, default=0.25)
    parser.add_argument("--storage-weight", type=float, default=0.05)
    parser.add_argument("--count-weight", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=7)

    parser.add_argument("--output", type=Path, default=Path("tpch_ga_results.json"))
    parser.add_argument("--cache", type=Path, default=Path("tpch_ga_cache.json"))
    parser.add_argument("--analyze-final", action="store_true",
                        help="Validate the winner using EXPLAIN ANALYZE")
    parser.add_argument("--analyze-repeats", type=int, default=3)
    parser.add_argument("--keep-best", action="store_true",
                        help="Leave the final selected indexes installed")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate inputs and database schema without running GA")
    args = parser.parse_args()

    if args.population < 4:
        parser.error("--population must be at least 4")
    if args.generations < 1:
        parser.error("--generations must be at least 1")
    if not 0 <= args.crossover_probability <= 1:
        parser.error("--crossover-probability must be between 0 and 1")
    if not 0 <= args.mutation_end <= args.mutation_start <= 1:
        parser.error("Require 0 <= mutation-end <= mutation-start <= 1")
    if not 1 <= args.elite_size < args.population:
        parser.error("--elite-size must be between 1 and population-1")
    if not 0 < args.initial_density < 1:
        parser.error("--initial-density must be between 0 and 1")
    if args.analyze_repeats < 1:
        parser.error("--analyze-repeats must be at least 1")
    return args


if __name__ == "__main__":
    run_ga(parse_args())
