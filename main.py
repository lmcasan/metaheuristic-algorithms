from benchmarks.experiment import run_experiment
from config import ALGORITHMS, ITERATIONS, POPULATION, RUNS, SEED


def main(
    algorithms=ALGORITHMS,
    runs=RUNS,
    population=POPULATION,
    iterations=ITERATIONS,
    seed=SEED,
    output_dir="results",
):
    return run_experiment(
        algorithms=algorithms,
        runs=runs,
        population=population,
        iterations=iterations,
        seed=seed,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
