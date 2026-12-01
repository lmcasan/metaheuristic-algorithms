from datetime import datetime
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .functions import build_benchmarks
from utils.experiment import run_algorithm, save_csv


ALGORITHMS = ("WO", "POS", "HO")
DEFAULT_RUNS = 30
DEFAULT_POPULATION = 30
DEFAULT_ITERATIONS = 1000
DEFAULT_SEED = 42


def _unique_output_dir(base, seed):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    candidate = Path(base) / f"experiment_{stamp}_seed{seed}"
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _save_convergence(benchmark, series, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    x = np.arange(np.asarray(series[0][1]).shape[1])
    for algorithm, runs in series:
        values = np.asarray(runs)
        mean = np.mean(values, axis=0)
        sd = np.std(values, axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
        axis.plot(x, mean, label=algorithm, linewidth=1.5)
        axis.fill_between(x, mean - sd, mean + sd, alpha=0.14)
    axis.set(title=f"Mean convergence: {benchmark['name']}",
             xlabel="Iteration", ylabel="Best objective value")
    axis.grid(True, alpha=0.25)
    axis.legend(title="Algorithm", frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def _write_apa_report(path, statistics, curve_paths, runs, population, iterations):
    sections = []
    for benchmark in statistics:
        name = benchmark[0]["benchmark"]
        def apa_value(value):
            return f"{value:.3f}" if isinstance(value, (float, np.floating)) else str(value)

        table_rows = "\n".join(
            "<tr>" + "".join(f"<td>{escape(apa_value(row[key]))}</td>" for key in
                ("algorithm", "mean", "std_sample", "best", "worst")) + "</tr>"
            for row in benchmark
        )
        winner = min(benchmark, key=lambda row: row["mean"])
        sd_text = (f"The lowest mean was observed for {winner['algorithm']} "
                   f"(M = {winner['mean']:.6g}, SD = {winner['std_sample']:.6g}).")
        variability = min(benchmark, key=lambda row: row["std_sample"])
        interpretation = (sd_text + f" {variability['algorithm']} had the smallest "
                          f"run-to-run standard deviation (SD = {variability['std_sample']:.6g}).")
        sections.append(
            f'<section><h2>{escape(name)}</h2>'
            f'<p class="table-number">Table {len(sections)+1}</p>'
            f'<p class="table-title">Descriptive results for {escape(name)}</p>'
            '<table><thead><tr><th>Algorithm</th><th>M</th><th>SD</th><th>Best</th><th>Worst</th></tr></thead>'
            f'<tbody>{table_rows}</tbody></table>'
            f'<p class="note"><em>Note.</em> Values summarize {runs} independent runs '
            f'(population = {population}; maximum iterations = {iterations}). SD is the sample standard deviation.</p>'
            f'<p>{escape(interpretation)} This comparison is descriptive and is not a statistical significance test.</p>'
            f'<p class="figure-number">Figure {len(sections)+1}</p>'
            f'<p class="figure-title">Mean convergence curves for {escape(name)}</p>'
            f'<img src="{escape(curve_paths[name])}" alt="Mean convergence curves for {escape(name)}">'
            f'<p class="note"><em>Note.</em> Curves show the mean best-so-far objective value across {runs} runs; '
            'shaded bands represent ±1 sample standard deviation.</p></section>'
        )
    document = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Benchmark results</title><style>
body{font:12pt "Times New Roman",serif;line-height:1.5;max-width:900px;margin:2em auto;color:#111}
h1,h2{text-align:center;font-weight:normal} table{border-collapse:collapse;width:100%;margin:.5em 0}
th,td{text-align:left;padding:.35em .55em;border:0}
thead tr{border-top:1px solid #222;border-bottom:1px solid #222}tbody tr:last-child{border-bottom:1px solid #222}
img{display:block;width:100%;height:auto;margin:1em auto}
.table-number,.figure-number{font-weight:bold;margin-bottom:0}.table-title,.figure-title{font-style:italic;margin-top:0}
.note{font-size:10pt} section{page-break-inside:avoid;margin:2em 0 3em}
@media print{body{max-width:none;margin:2.5cm}section{page-break-before:always}}
</style></head><body><h1>Benchmark results</h1>''' + "\n".join(sections) + "</body></html>"
    path.write_text(document, encoding="utf-8")


def run_experiment(algorithms=ALGORITHMS, runs=DEFAULT_RUNS,
                   population=DEFAULT_POPULATION, iterations=DEFAULT_ITERATIONS,
                   seed=DEFAULT_SEED, output_dir="results"):
    
    algorithms = tuple(algorithms)

    benchmarks = build_benchmarks(dim=30)
    output = _unique_output_dir(output_dir, seed)
    all_runs, all_stats, curves, curves_for_report = [], [], {}, {}

    for benchmark_index, benchmark in enumerate(benchmarks):
        function_id = benchmark["name"].split()[0]
        curves[benchmark["name"]] = {algorithm: [] for algorithm in algorithms}
        stats_for_function = []
        
        for algorithm in algorithms:
            scores, runtimes, counts = [], [], []
            for run_index in range(runs):
                run_seed = seed + benchmark_index * runs + run_index

                # Run algorithm 
                result, elapsed, evaluations = run_algorithm(
                    algorithm, benchmark, population, iterations, run_seed, collect_history=True)

                # Save data of run_algorithm
                scores.append(float(result["best value"])) # Mejor valor que hubo en la corrida
                runtimes.append(elapsed) # Tiempo 
                counts.append(evaluations) 
                curves[benchmark["name"]][algorithm].append(np.asarray(result["convergence"]))
                
                
                all_runs.append({
                    "benchmark": benchmark["name"], "algorithm": algorithm,
                    "run": run_index + 1, "seed": run_seed,
                    "best_value": scores[-1], "runtime_seconds": elapsed,
                    "objective_evaluations": evaluations, "population": population,
                    "iterations": iterations, "dimension": benchmark["dim"],
                })

            row = {
                "benchmark": benchmark["name"], "algorithm": algorithm,
                "runs": runs, "population": population, "iterations": iterations,
                "dimension": benchmark["dim"], "objective_evaluations_per_run": counts[0],
                "mean": float(np.mean(scores)),
                "std_sample": float(np.std(scores, ddof=1)),
                "best": float(np.min(scores)), "worst": float(np.max(scores)),
                "median_runtime_seconds": float(np.median(runtimes)),
            }
            stats_for_function.append(row)
            all_stats.append(row)

        curve_path = Path("convergence") / f"{function_id}.png"
        _save_convergence(benchmark, list(curves[benchmark["name"]].items()), output / curve_path)
        curves_for_report[benchmark["name"]] = curve_path.as_posix()
        curves[benchmark["name"]] = {
            name: np.asarray(values) for name, values in curves[benchmark["name"]].items()
        }
        # Keep report rows grouped by benchmark, in benchmark and algorithm order.
        curves[benchmark["name"] + "_stats"] = stats_for_function

    save_csv(output / "run_results.csv", all_runs)
    save_csv(output / "statistics.csv", all_stats)
    _write_apa_report(output / "report.html",
                      [curves[b["name"] + "_stats"] for b in benchmarks],
                      curves_for_report, runs, population, iterations)
    print(f"Results and APA-style report: {output}")
    return {"run_results": all_runs, "statistics": all_stats,
            "convergence": curves, "output_dir": output,
            "report": output / "report.html"}
