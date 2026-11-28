from benchmarks.experiment import run_experiment


def main(
    algorithms=("WO", "POS", "ACO", "HO"),
    reference_algorithm="HO",
    qualitative_algorithms=("WO", "HO"),
    qualitative_functions=("F1", "F9", "F14"),
    runs=100,
    population=10,
    iterations=50,
    dim=30,
    seed=42,
    output_dir="results",
):
    return run_experiment(
        algorithms=algorithms,
        reference_algorithm=reference_algorithm,
        qualitative_algorithms=qualitative_algorithms,
        qualitative_functions=qualitative_functions,
        runs=runs,
        population=population,
        iterations=iterations,
        dim=dim,
        seed=seed,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
