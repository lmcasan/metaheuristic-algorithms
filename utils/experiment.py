import csv
import time
from pathlib import Path

import numpy as np

from algorithms.ho import HOSolver
from algorithms.pos import POSSolver
from algorithms.wo import WOSolver


def run_algorithm(algorithm, benchmark, population, iterations, seed, collect_history=False):
    
    evaluations = 0
    objective_rng = np.random.default_rng(seed)

    def objective(position):
        nonlocal evaluations
        evaluations += 1
        if benchmark.get("stochastic"):
            return float(benchmark["fn"](position, rng=objective_rng))
        return float(benchmark["fn"](position))

    parameters = dict(lb=benchmark["lb"], ub=benchmark["ub"], fn_obj=objective,
                      dim=benchmark["dim"], seed=seed)
    
    start = time.perf_counter()
    if algorithm == "WO":
        result = WOSolver(**parameters, num_walruses=population, T=iterations,
                          return_history=collect_history)
    elif algorithm == "POS":
        result = POSSolver(**parameters, num_particles=population, iterations=iterations,
                           return_history=collect_history)
    else:
        result = HOSolver(**parameters, num_hippos=population, iterations=iterations,
                          return_history=collect_history)
    
    elapsed = time.perf_counter() - start
    reported = result.get("evaluations", evaluations)
    if reported != evaluations:
        raise RuntimeError(f"{algorithm} reports {reported} calls; counted {evaluations}")
    return result, elapsed, evaluations


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"Cannot write an empty result table: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
