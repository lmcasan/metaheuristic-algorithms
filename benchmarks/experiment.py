from datetime import datetime
from pathlib import Path

import numpy as np

from .functions import build_benchmarks
from utils.experiment import run_algorithm, save_csv
from utils.plot import make_qualitative_plots


ALGORITHMS = ("WO", "POS", "ACO", "HO")
TIE_RTOL = 1e-12
TIE_ATOL = 1e-15


def _unique_output_dir(base, seed):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    candidate = Path(base) / f"experiment_{stamp}_seed{seed}"
    suffix = 1
    while candidate.exists():
        candidate = Path(base) / f"experiment_{stamp}_seed{seed}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def run_experiment(
    algorithms=("WO", "POS", "ACO", "HO"),
    reference_algorithm="WO",
    qualitative_algorithms=("WO", "HO"),
    qualitative_functions=("F1", "F9", "F14"),
    runs=100,
    population=10,
    iterations=50,
    dim=30,
    seed=42,
    output_dir="results",
):
    algorithms = tuple(algorithms)
    qualitative_algorithms = tuple(qualitative_algorithms)
    qualitative_functions = tuple(qualitative_functions)
    if len(algorithms) < 2 or len(set(algorithms)) != len(algorithms):
        raise ValueError("algorithms must contain at least two unique algorithm names")
    unknown = (set(algorithms) | set(qualitative_algorithms)) - set(ALGORITHMS)
    if unknown:
        raise ValueError(f"Unknown algorithm(s): {', '.join(sorted(unknown))}")
    if reference_algorithm not in algorithms:
        raise ValueError("reference_algorithm must be included in algorithms")
    if not set(qualitative_algorithms).issubset({"WO", "HO"}):
        raise ValueError("Qualitative histories are available for WO and HO only")
    if runs < 1 or population < 3 or iterations < 1 or dim < 1:
        raise ValueError("runs, iterations, and dim must be positive; population must be at least 3")

    benchmarks = build_benchmarks(dim, seed=seed)
    functions_by_id = {item["name"].split()[0]: item for item in benchmarks}
    invalid_functions = set(qualitative_functions) - functions_by_id.keys()
    if invalid_functions:
        raise ValueError(f"Unknown benchmark function(s): {', '.join(sorted(invalid_functions))}")

    output = _unique_output_dir(output_dir, seed)
    run_results = []
    statistics = []
    mean_scores = {}

    for benchmark_index, benchmark in enumerate(benchmarks):
        benchmark_name = benchmark["name"]
        function_id = benchmark_name.split()[0]
        mean_scores[benchmark_name] = {}

        for algorithm in algorithms:
            scores, runtimes, evaluation_counts = [], [], []
            for run_index in range(runs):
                run_seed = seed + benchmark_index * runs + run_index
                result, elapsed, evaluations = run_algorithm(
                    algorithm, benchmark, population, iterations, run_seed
                )
                expected = population * (1 + (3 if algorithm == "HO" else 1) * iterations)
                if evaluations != expected:
                    raise RuntimeError(
                        f"{algorithm} used {evaluations} evaluations; expected {expected} "
                        "from this solver's implementation."
                    )
                best_value = float(result["best value"])
                scores.append(best_value)
                runtimes.append(elapsed)
                evaluation_counts.append(evaluations)
                run_results.append({
                    "benchmark": benchmark_name,
                    "group": benchmark["group"],
                    "algorithm": algorithm,
                    "run": run_index + 1,
                    "best_value": best_value,
                    "runtime_seconds": elapsed,
                    "objective_evaluations": evaluations,
                    "population": population,
                    "iterations": iterations,
                    "dimension": benchmark["dim"],
                    "seed": run_seed,
                })

            mean_scores[benchmark_name][algorithm] = float(np.mean(scores))
            statistics.append({
                "benchmark": benchmark_name,
                "group": benchmark["group"],
                "algorithm": algorithm,
                "runs": runs,
                "population": population,
                "iterations": iterations,
                "dimension": benchmark["dim"],
                "objective_evaluations_per_run": evaluation_counts[0],
                "best": float(np.min(scores)),
                "worst": float(np.max(scores)),
                "mean": float(np.mean(scores)),
                "std_sample": float(np.std(scores, ddof=1)) if runs > 1 else 0.0,
                "median_runtime_seconds": float(np.median(runtimes)),
            })

        if function_id in qualitative_functions:
            for algorithm in qualitative_algorithms:
                diagnostic_seed = seed + benchmark_index * runs
                diagnostic, _, _ = run_algorithm(
                    algorithm, benchmark, population, iterations,
                    diagnostic_seed, collect_history=True,
                )
                expected = population * (1 + (3 if algorithm == "HO" else 1) * iterations)
                if diagnostic["evaluations"] != expected:
                    raise RuntimeError(f"{algorithm} qualitative run used an unexpected evaluation count")
                make_qualitative_plots(
                    benchmark, diagnostic,
                    output / "qualitative" / algorithm / function_id,
                    algorithm=algorithm,
                )

    comparisons = []
    for algorithm in algorithms:
        if algorithm == reference_algorithm:
            continue
        wins = ties = losses = 0
        for benchmark in benchmarks:
            reference_mean = mean_scores[benchmark["name"]][reference_algorithm]
            other_mean = mean_scores[benchmark["name"]][algorithm]
            if np.isclose(reference_mean, other_mean, rtol=TIE_RTOL, atol=TIE_ATOL):
                ties += 1
            elif other_mean < reference_mean:
                wins += 1
            else:
                losses += 1
        comparisons.append({
            "reference_algorithm": reference_algorithm,
            "algorithm": algorithm,
            "benchmarks_compared": len(benchmarks),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "tie_rtol": TIE_RTOL,
            "tie_atol": TIE_ATOL,
            "interpretation": "Descriptive comparison of means; not a significance test",
        })

    save_csv(output / "run_results.csv", run_results)
    save_csv(output / "statistics.csv", statistics)
    comparison_path = output / f"comparison_with_{reference_algorithm.lower()}.csv"
    save_csv(comparison_path, comparisons)
    print(f"Results: {output}")
    return {
        "run_results": run_results,
        "statistics": statistics,
        "comparisons": comparisons,
        "output_dir": output,
    }
