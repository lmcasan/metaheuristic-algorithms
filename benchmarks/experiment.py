from __future__ import annotations

import math
from datetime import datetime
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .functions import build_benchmarks
from config import ALGORITHMS, DIMENSION, ITERATIONS, POPULATION, RUNS, SEED
from utils.experiment import run_algorithm, save_csv


ALGORITHM_ALIASES = {"WO": "WO", "PSO": "PSO", "POS": "PSO", "HO": "HO"}
ALGORITHM_ORDER = ("WO", "PSO", "HO")
COLORS = {"WO": "tab:blue", "PSO": "tab:orange", "HO": "tab:green"}
LINESTYLES = {"WO": "-", "PSO": "--", "HO": ":"}


def _canonical_algorithm(name):
    key = str(name).strip().upper()
    if key not in ALGORITHM_ALIASES:
        raise ValueError(f"Algoritma bilinmiyor: {name!r}. Beklenen: WO, PSO/POS veya HO.")
    return ALGORITHM_ALIASES[key]


def _unique_output_dir(base, seed):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    candidate = Path(base) / f"experiment_{stamp}_seed{seed}"
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _validate_series(series):
    """Normalize algoritma adlarını ve (runs, iterations) veri yapılarını doğrula."""
    normalized = {}
    n_iterations = None

    for algorithm, runs in series:
        name = _canonical_algorithm(algorithm)
        if name in normalized:
            raise ValueError(f"{name} algoritması birden fazla kez verilmiş.")

        values = np.asarray(runs, dtype=float)
        if values.ndim == 1:
            values = values[np.newaxis, :]
        if values.ndim != 2:
            raise ValueError(
                f"{name}: veri şekli (bağımsız tekrar, iterasyon) olmalı; "
                f"alınan şekil={values.shape}"
            )
        if values.shape[0] < 1 or values.shape[1] < 2:
            raise ValueError(f"{name}: en az bir tekrar ve iki iterasyon noktası gerekli.")
        if not np.isfinite(values).all():
            raise ValueError(f"{name}: NaN veya sonsuz değer bulundu.")

        if n_iterations is None:
            n_iterations = values.shape[1]
        elif values.shape[1] != n_iterations:
            raise ValueError("Tüm algoritmalar aynı sayıda iterasyon noktası içermelidir.")
        normalized[name] = values

    missing = [name for name in ALGORITHM_ORDER if name not in normalized]
    if missing:
        raise ValueError(f"Eksik algoritmalar: {', '.join(missing)}")
    return normalized


def _save_convergence(
    benchmark,
    series,
    path,
    band_mode="none",
    use_geometric_mean=False,
    x_scale="linear",
    markevery=100,
    y_scale="symlog",
    std_multiplier=1.0,
    show_initial_labels=True,
):
    del use_geometric_mean  # Amaç fonksiyonu değerleri için geometrik ortalama kullanılmaz.

    # Las gráficas muestran únicamente las curvas de convergencia; no se dibujan bandas.
    band_mode = "none"
    if x_scale not in {"linear", "symlog"}:
        raise ValueError("x_scale yalnızca 'linear' veya 'symlog' olabilir.")
    if y_scale not in {"linear", "symlog", "log"}:
        raise ValueError("y_scale yalnızca 'linear', 'symlog' veya 'log' olabilir.")
    if std_multiplier <= 0:
        raise ValueError("std_multiplier pozitif olmalıdır.")
    if markevery is not None and markevery < 1:
        raise ValueError("markevery pozitif bir tam sayı veya None olmalıdır.")

    function_id = str(benchmark["name"]).split()[0].upper()
    data = _validate_series(series)
    n_iterations = next(iter(data.values())).shape[1]
    x = np.arange(n_iterations)

    all_raw_values = np.concatenate([values.ravel() for values in data.values()])
    if y_scale == "log" and np.any(all_raw_values <= 0):
        raise ValueError(
            f"{function_id}: logaritmik Y ekseni sıfır/negatif amaç değerlerini gösteremez. "
            "y_scale='symlog' veya 'linear' kullanın."
        )


    statistics = {}
    has_multiple_runs = all(values.shape[0] >= 2 for values in data.values())

    for algorithm, runs in data.items():
        mean = np.mean(runs, axis=0)
        if runs.shape[0] >= 2:
            std = np.std(runs, axis=0, ddof=1)
            sem = std / np.sqrt(runs.shape[0])
        else:
            std = np.zeros_like(mean)
            sem = np.zeros_like(mean)

        if band_mode == "std":
            spread = std * std_multiplier
            lower, upper = mean - spread, mean + spread
        elif band_mode == "sem":
            spread = sem * std_multiplier
            lower, upper = mean - spread, mean + spread
        elif band_mode == "iqr":
            lower, upper = np.percentile(runs, [25, 75], axis=0)
        elif band_mode == "minmax":
            lower, upper = np.min(runs, axis=0), np.max(runs, axis=0)
        else:
            lower = upper = mean.copy()

        statistics[algorithm] = {
            "mean": mean,
            "std": std,
            "lower": lower,
            "upper": upper,
            "n_runs": runs.shape[0],
        }

    # Aynı başlangıç popülasyonunun kullanılması beklenir; fark varsa görünür kıl.
    initial_values = np.array([statistics[a]["mean"][0] for a in ALGORITHM_ORDER])
    if not np.allclose(initial_values, initial_values[0], rtol=1e-10, atol=1e-12):
        print(
            f"UYARI {function_id}: algoritmaların başlangıç ortalamaları aynı değil: "
            f"{initial_values.tolist()}"
        )

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_png = (
        output_path
        if output_path.suffix.lower() == ".png"
        else output_path.parent / f"yakinsama_{function_id}.png"
    )

    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    for algorithm in ALGORITHM_ORDER:
        item = statistics[algorithm]
        color = COLORS[algorithm]

        ax.plot(
            x,
            item["mean"],
            color=color,
            linestyle=LINESTYLES[algorithm],
            linewidth=2.0,
            label=algorithm,
            zorder=3,
            marker="o",
            markersize=3,
            markevery=markevery,
        )

        if show_initial_labels:
            ax.scatter([x[0]], [item["mean"][0]], color=color, s=24, zorder=5)
            ax.annotate(
                f"{algorithm}: {item['mean'][0]:.6g}",
                (x[0], item["mean"][0]),
                xytext=(8, {"WO": 10, "PSO": -14, "HO": 25}[algorithm]),
                textcoords="offset points",
                color=color,
                fontsize=8,
                ha="left",
            )

        ax.annotate(
            f"{item['mean'][-1]:.4g}",
            (x[-1], item["mean"][-1]),
            xytext=(-5, {"WO": 10, "PSO": -12, "HO": 23}[algorithm]),
            textcoords="offset points",
            color=color,
            fontsize=8,
            ha="right",
        )

    ax.set_xscale(x_scale)
    ax.set_xlim(0, n_iterations - 1)
    ax.set_ylabel("Amaç fonksiyonu değeri")

    # Y sınırları her benchmark için bağımsız hesaplanır.
    plotted_values = np.concatenate(
        [
            item["mean"]
            for item in statistics.values()
        ]
    )
    finite_values = plotted_values[np.isfinite(plotted_values)]
    if finite_values.size == 0:
        raise ValueError(f"{function_id}: çizilecek sonlu değer bulunamadı.")

    data_min = float(np.min(finite_values))
    data_max = float(np.max(finite_values))
    data_span = data_max - data_min
    padding = max(data_span * 0.05, abs(data_max) * 0.05, 1e-12)

    if data_min >= 0.0:
        y_lower, y_upper = 0.0, data_max + padding
    else:
        y_lower, y_upper = data_min - padding, data_max + padding

    if y_scale == "log":
        positive = finite_values[finite_values > 0]
        y_lower = max(float(np.min(positive)) * 0.8, np.finfo(float).tiny)
        y_upper = max(float(np.max(positive)) * 1.05, y_lower * 10)


    if y_scale == "symlog":
        nonzero_abs = np.abs(finite_values[finite_values != 0.0])
        linthresh = float(np.min(nonzero_abs)) if nonzero_abs.size else 1.0
        linthresh = min(max(linthresh, 1e-16), 1.0)
        ax.set_yscale("symlog", linthresh=linthresh)
    else:
        ax.set_yscale(y_scale)
    ax.set_ylim(y_lower, y_upper)
    ax.set_xlabel("İterasyon")
    ax.set_title(f"Yakınsama grafiği: {function_id}")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(title="Algoritma", loc="best", frameon=False, fontsize=8)

    fig.tight_layout()

    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # İterasyon bazındaki ortalama ve yayılım bilgilerini ayrıca kaydet.
    stats_path = output_png.with_name(output_png.stem + "_istatistik.tsv")
    with stats_path.open("w", encoding="utf-8") as handle:
        handle.write(
            "Iterasyon\tAlgoritma\tOrtalama\tStandart_sapma\tAlt_sinir\t"
            "Ust_sinir\tTekrar_sayisi\n"
        )
        for algorithm in ALGORITHM_ORDER:
            item = statistics[algorithm]
            for iteration in range(n_iterations):
                handle.write(
                    f"{iteration}\t{algorithm}\t{item['mean'][iteration]:.17g}\t"
                    f"{item['std'][iteration]:.17g}\t{item['lower'][iteration]:.17g}\t"
                    f"{item['upper'][iteration]:.17g}\t{item['n_runs']}\n"
                )

    if band_mode == "std" and not has_multiple_runs:
        print(
            f"{function_id}: standart sapma bandı çizilmedi; her algoritma için "
            "en az iki bağımsız tekrar gereklidir."
        )

    return {
        "png": output_png,
        "statistics": stats_path,
        "has_standard_deviation": False,
        "data": statistics,
    }


def _apa_value(value):
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if v != 0.0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
            return f"{v:.3e}"
        return f"{v:.3f}"
    return str(value)


def _names_text(rows):
    names = [row["algorithm"] for row in rows]
    return names[0] if len(names) == 1 else " ve ".join([", ".join(names[:-1]), names[-1]])


def _write_apa_report(path, statistics, curve_paths, runs, population, iterations):
    sections = []
    for benchmark in statistics:
        name = benchmark[0]["benchmark"]

        table_rows = "\n".join(
            "<tr>" + "".join(
                f"<td>{escape(_apa_value(row[key]))}</td>"
                for key in ("algorithm", "mean", "std_sample", "best", "worst")
            ) + "</tr>"
            for row in benchmark
        )

        # CORRECCIÓN: min() devolvía solo el primero en caso de empate
        # (p. ej. varios algoritmos con media 0), lo que sesgaba el texto.
        best_mean = min(row["mean"] for row in benchmark)
        winners = [
            row for row in benchmark
            if math.isclose(row["mean"], best_mean, rel_tol=1e-9, abs_tol=0.0)
        ]
        if len(winners) == 1:
            sd_text = (
                f"En düşük ortalama {winners[0]['algorithm']} algoritmasında gözlendi "
                f"(Ort. = {winners[0]['mean']:.6g}, SS = {winners[0]['std_sample']:.6g})."
            )
        else:
            sd_text = (
                f"En düşük ortalama {_names_text(winners)} algoritmalarında eşit "
                f"gözlendi (Ort. = {best_mean:.6g})."
            )

        best_std = min(row["std_sample"] for row in benchmark)
        stable = [
            row for row in benchmark
            if math.isclose(row["std_sample"], best_std, rel_tol=1e-9, abs_tol=0.0)
        ]
        if len(stable) == 1:
            std_text = (
                f" En düşük standart sapma {stable[0]['algorithm']} algoritmasında "
                f"gözlendi (SS = {best_std:.6g})."
            )
        else:
            std_text = (
                f" En düşük standart sapma {_names_text(stable)} algoritmalarında "
                f"eşit gözlendi (SS = {best_std:.6g})."
            )
        interpretation = sd_text + std_text

        sections.append(
            f'<section><h2>{escape(name)}</h2>'
            f'<p class="table-number">Tablo {len(sections) + 1}</p>'
            f'<p class="table-title">{escape(name)} için betimsel sonuçlar</p>'
            '<table><thead><tr><th>Algoritma</th><th>Ort.</th><th>SS</th>'
            '<th>En iyi</th><th>En kötü</th></tr></thead>'
            f'<tbody>{table_rows}</tbody></table>'
            f'<p class="note"><em>Not.</em> Değerler {runs} bağımsız çalışmanın '
            f'sonuçlarını özetlemektedir (popülasyon = {population}; en fazla '
            f'iterasyon = {iterations}). SS, örneklem standart sapmasıdır.</p>'
            f'<p>{escape(interpretation)} Bu karşılaştırma betimseldir; '
            'istatistiksel anlamlılık testi değildir.</p>'
            f'<p class="figure-number">Şekil {len(sections) + 1}</p>'
            f'<p class="figure-title">{escape(name)} için yakınsama grafiği</p>'
            f'<img src="{escape(curve_paths[name])}" alt="{escape(name)} için yakınsama grafiği">'
            f'<p class="note"><em>Not.</em> Eğriler, {runs} bağımsız çalışmanın '
            'her iterasyondaki en iyi amaç fonksiyonu değerlerinin ortalamasını '
            'göstermektedir.</p></section>'
        )

    document = (
        '<!doctype html><html lang="tr"><head><meta charset="utf-8">'
        '<title>Kıyaslama Sonuçları</title><style>'
        'body{font:12pt "Times New Roman",serif;line-height:1.5;max-width:900px;'
        'margin:2em auto;color:#111}h1,h2{text-align:center;font-weight:normal}'
        'table{border-collapse:collapse;width:100%;margin:.5em 0}th,td{text-align:left;'
        'padding:.35em .55em;border:0}thead tr{border-top:1px solid #222;'
        'border-bottom:1px solid #222}tbody tr:last-child{border-bottom:1px solid #222}'
        'img{display:block;width:100%;height:auto;margin:1em auto}'
        '.table-number,.figure-number{font-weight:bold;margin-bottom:0}'
        '.table-title,.figure-title{font-style:italic;margin-top:0}'
        '.note{font-size:10pt}section{page-break-inside:avoid;margin:2em 0 3em}'
        '@media print{body{max-width:none;margin:2.5cm}section{page-break-before:always}}'
        '</style></head><body><h1>Kıyaslama Sonuçları</h1>'
        + "\n".join(sections)
        + "</body></html>"
    )
    Path(path).write_text(document, encoding="utf-8")


def run_experiment(
    algorithms=ALGORITHMS,
    runs=RUNS,
    population=POPULATION,
    iterations=ITERATIONS,
    seed=SEED,
    output_dir="results",
):
    if int(runs) < 1:
        raise ValueError("runs debe ser >= 1.")
    if int(iterations) < 1:
        raise ValueError("iterations debe ser >= 1.")

    algorithms = tuple(algorithms)
    benchmarks = build_benchmarks(dim=DIMENSION)
    output = _unique_output_dir(output_dir, seed)
    all_runs, all_stats, stats_by_benchmark, curves_for_report = [], [], [], {}

    for benchmark_index, benchmark in enumerate(benchmarks):
        function_id = benchmark["name"].split()[0]
        curves = {algorithm: [] for algorithm in algorithms}
        stats_for_function = []

        for algorithm in algorithms:
            scores, runtimes, counts = [], [], []

            for run_index in range(runs):
                run_seed = seed + benchmark_index * runs + run_index
                result, elapsed, evaluations = run_algorithm(
                    algorithm,
                    benchmark,
                    population,
                    iterations,
                    run_seed,
                    collect_history=True,
                )

                convergence = np.asarray(result["convergence"], dtype=float)
                if convergence.shape != (iterations + 1,):
                    raise RuntimeError(
                        f"{algorithm} geçersiz yakınsama geçmişi döndürdü: "
                        f"{convergence.shape}; beklenen {(iterations + 1,)}"
                    )

                best_value = float(result["best value"])

                # CORRECCIÓN: la tabla usa "best value" y el gráfico usa la
                # curva; deben coincidir, y la curva debe ser el mejor valor
                # acumulado (no creciente), como afirma la nota del reporte.
                scale = max(1.0, float(np.max(np.abs(convergence))))
                if not np.isclose(convergence[-1], best_value, rtol=1e-9, atol=1e-12 * scale):
                    print(
                        f"UYARI {benchmark['name']} {algorithm} tekrar {run_index + 1}: "
                        f"son yakınsama değeri ({convergence[-1]:.12g}) ile en iyi değer "
                        f"({best_value:.12g}) farklı."
                    )
                if np.any(np.diff(convergence) > 1e-12 * scale):
                    print(
                        f"UYARI {benchmark['name']} {algorithm} tekrar {run_index + 1}: "
                        "yakınsama eğrisi monoton azalan değil (en iyi-şimdiye-kadar "
                        "değeri değil gibi görünüyor)."
                    )

                scores.append(best_value)
                runtimes.append(elapsed)
                counts.append(evaluations)
                curves[algorithm].append(convergence)
                all_runs.append(
                    {
                        "benchmark": benchmark["name"],
                        "algorithm": algorithm,
                        "run": run_index + 1,
                        "seed": run_seed,
                        "best_value": scores[-1],
                        "runtime_seconds": elapsed,
                        "objective_evaluations": evaluations,
                        "population": population,
                        "iterations": iterations,
                        "dimension": benchmark["dim"],
                    }
                )

            row = {
                "benchmark": benchmark["name"],
                "algorithm": algorithm,
                "runs": runs,
                "population": population,
                "iterations": iterations,
                "dimension": benchmark["dim"],
                "objective_evaluations_per_run": counts[0],
                "mean": float(np.mean(scores)),
                "std_sample": float(np.std(scores, ddof=1)) if runs >= 2 else 0.0,
                "best": float(np.min(scores)),
                "worst": float(np.max(scores)),
                "median_runtime_seconds": float(np.median(runtimes)),
            }
            stats_for_function.append(row)
            all_stats.append(row)

        curve_path = Path("convergence") / f"{function_id}.png"
        _save_convergence(
            benchmark,
            list(curves.items()),
            output / curve_path,
            band_mode="none",
            x_scale="linear",
            y_scale="symlog",
            markevery=100,
        )
        curves_for_report[benchmark["name"]] = curve_path.as_posix()
        stats_by_benchmark.append(stats_for_function)

    save_csv(output / "run_results.csv", all_runs)
    save_csv(output / "statistics.csv", all_stats)
    _write_apa_report(
        output / "report.html",
        stats_by_benchmark,
        curves_for_report,
        runs,
        population,
        iterations,
    )

    return {
        "run_results": all_runs,
        "statistics": all_stats,
        "output_dir": output,
        "report": output / "report.html",
    }