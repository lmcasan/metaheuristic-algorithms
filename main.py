from benchmarks.experiment import run_experiment


def main(
    algorithms=("WO", "POS", "HO"),
    runs=30,
    population=30,
    iterations=1000,
    seed=42,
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
