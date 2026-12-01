# Swarm algorithm benchmark study

The project evaluates the Walrus Optimizer (WO), Particle Swarm Optimization (POS), and Hippopotamus Optimization (HO) on the ten benchmark functions provided in `benchmarks/functions.py`. Every function is a minimization problem.

## Study protocol

- 30 independent runs for each algorithm and benchmark function.
- Population size: 30.
- Maximum iterations: 1,000.
- General-purpose benchmarks use 30 dimensions. F8–F10 use their required two dimensions.
- F4's additive random noise is seeded per run; algorithms receive the same run seed for each benchmark.
- Convergence figures show mean best-so-far objective value over all 30 runs; shaded regions show ±1 sample standard deviation.

The default algorithm set includes WO and HO, with POS as the particle-swarm comparison. At least two algorithms must be selected. The protocol parameters are fixed to the requested values.

## Run

```bash
python -m pip install -r requirements.txt
python main.py
```

The run writes a uniquely named directory below `results/` containing:

- `run_results.csv`: one row per run, algorithm, and benchmark.
- `statistics.csv`: mean, sample standard deviation, best, and worst results, plus execution metadata.
- `report.html`: printable report with APA-style tables, convergence figures, and concise interpretations.
- `convergence/F1.png` through `convergence/F10.png`: mean convergence curves for all selected algorithms.

To select a subset while keeping the protocol unchanged:

```python
from main import main
main(algorithms=("WO", "POS"))
```

## Algorithms

`POS` is the project's Particle Swarm Optimization implementation. WO and HO retain their own solver implementations and random seeds. Objective evaluation counts are recorded because HO evaluates a different number of candidates than WO and POS.
