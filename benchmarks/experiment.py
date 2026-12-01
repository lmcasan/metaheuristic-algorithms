from datetime import datetime
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .functions import build_benchmarks
from config import ALGORITHMS, DIMENSION, ITERATIONS, POPULATION, RUNS, SEED
from utils.experiment import run_algorithm, save_csv


def _unique_output_dir(base, seed):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    candidate = Path(base) / f"experiment_{stamp}_seed{seed}"
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _save_convergence(benchmark, series, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7.2, 4.5))
    x = np.arange(np.asarray(series[0][1]).shape[1])

    # Değerler
    for algorithm, runs in series:
        values = np.asarray(runs)
        mean = np.mean(values, axis=0)
        sd = np.std(values, axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
        axis.plot(x, mean, label=algorithm, linewidth=1.5)
        axis.fill_between(x, mean - sd, mean + sd, alpha=0.14)

    # Set grafik
    axis.set(title=f"Yakınsama çizgisi: {benchmark['name']}",
             xlabel="İterasyon", ylabel="En iyi amaç fonksiyonu değeri")
    axis.grid(True, alpha=0.25)
    axis.legend(title="Algoritma", frameon=False)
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
        sd_text = (f"En düşük ortalama {winner['algorithm']} algoritmasında gözlendi "
                   f"(Ort. = {winner['mean']:.6g}, SS = {winner['std_sample']:.6g}).")
        variability = min(benchmark, key=lambda row: row["std_sample"])
        interpretation = (sd_text + f" En düşük standart sapma {variability['algorithm']} "
                          f"algoritmasında gözlendi (SS = {variability['std_sample']:.6g}).")
        sections.append(
            f'<section><h2>{escape(name)}</h2>'
            f'<p class="table-number">Tablo {len(sections)+1}</p>'
            f'<p class="table-title">{escape(name)} için betimsel sonuçlar</p>'
            '<table><thead><tr><th>Algoritma</th><th>Ort.</th><th>SS</th><th>En iyi</th><th>En kötü</th></tr></thead>'
            f'<tbody>{table_rows}</tbody></table>'
            f'<p class="note"><em>Not.</em> Değerler {runs} bağımsız çalışmanın sonuçlarını özetlemektedir '
            f'(popülasyon = {population}; en fazla iterasyon = {iterations}). SS, örneklem standart sapmasıdır.</p>'
            f'<p>{escape(interpretation)} Bu karşılaştırma betimseldir; istatistiksel anlamlılık testi değildir.</p>'
            f'<p class="figure-number">Şekil {len(sections)+1}</p>'
            f'<p class="figure-title">{escape(name)} için yakınsama çizgisi</p>'
            f'<img src="{escape(curve_paths[name])}" alt="{escape(name)} için yakınsama çizgisi">'
            f'<p class="note"><em>Not.</em> Eğriler, {runs} çalışmanın her iterasyonundaki şimdiye kadarki en iyi '
            'amaç fonksiyonu değerinin ortalamasını gösterir; gölgeli alanlar ±1 örneklem standart sapmasını gösterir.</p></section>'
        )
    document = '''<!doctype html><html lang="tr"><head><meta charset="utf-8">
<title>Kıyaslama Sonuçları</title><style>
body{font:12pt "Times New Roman",serif;line-height:1.5;max-width:900px;margin:2em auto;color:#111}
h1,h2{text-align:center;font-weight:normal} table{border-collapse:collapse;width:100%;margin:.5em 0}
th,td{text-align:left;padding:.35em .55em;border:0}
thead tr{border-top:1px solid #222;border-bottom:1px solid #222}tbody tr:last-child{border-bottom:1px solid #222}
img{display:block;width:100%;height:auto;margin:1em auto}
.table-number,.figure-number{font-weight:bold;margin-bottom:0}.table-title,.figure-title{font-style:italic;margin-top:0}
.note{font-size:10pt} section{page-break-inside:avoid;margin:2em 0 3em}
@media print{body{max-width:none;margin:2.5cm}section{page-break-before:always}}
</style></head><body><h1>Kıyaslama Sonuçları</h1>''' + "\n".join(sections) + "</body></html>"
    path.write_text(document, encoding="utf-8")


def run_experiment(algorithms=ALGORITHMS, runs=RUNS, population=POPULATION,
                   iterations=ITERATIONS, seed=SEED, output_dir="results"):
    algorithms = tuple(algorithms)

    benchmarks = build_benchmarks(dim=DIMENSION)
    output = _unique_output_dir(output_dir, seed)
    all_runs, all_stats, stats_by_benchmark, curves_for_report = [], [], [], {}

    # Her fonksiyon F1-F10 arasında 
    for benchmark_index, benchmark in enumerate(benchmarks):
        function_id = benchmark["name"].split()[0]
        curves = {algorithm: [] for algorithm in algorithms}
        stats_for_function = []

        # WO, HO, PSO
        for algorithm in algorithms:
            scores, runtimes, counts = [], [], []
            
            # 30 kez çalıştırılıp
            for run_index in range(runs):
                run_seed = seed + benchmark_index * runs + run_index

                # Algorithmları çalıştırma 
                result, elapsed, evaluations = run_algorithm(
                    algorithm, benchmark, population, iterations, run_seed, collect_history=True)
                
                # Sonuçları değerlendirme
                if result["convergence"].shape != (iterations + 1,):
                    raise RuntimeError(f"{algorithm} returned an invalid convergence history")

                # Sonuçları kaydetme
                scores.append(float(result["best value"]))
                runtimes.append(elapsed)
                counts.append(evaluations)
                curves[algorithm].append(result["convergence"])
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
        _save_convergence(benchmark, list(curves.items()), output / curve_path)
        curves_for_report[benchmark["name"]] = curve_path.as_posix()
        stats_by_benchmark.append(stats_for_function)
        print(f"Completed {benchmark['name']}")

    save_csv(output / "run_results.csv", all_runs)
    save_csv(output / "statistics.csv", all_stats)
    _write_apa_report(output / "report.html", stats_by_benchmark,
                      curves_for_report, runs, population, iterations)
    print(f"Results and APA-style report: {output}")
    return {"run_results": all_runs, "statistics": all_stats,
            "output_dir": output, "report": output / "report.html"}
