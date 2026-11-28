# Metaheuristic Algorithm Comparison

This project compares WO, POS, ACO, and HO on 23 benchmark functions.

## Installation and usage

```bash
python -m pip install -r requirements.txt
python main.py
```

The experiment settings are defined in `main.py`. For example, to compare WO with POS and ACO using WO as the reference:

```python
main(algorithms=("WO", "POS", "ACO"), reference_algorithm="WO")
```

To use HO as the reference without changing other modules:

```python
main(algorithms=("HO", "POS", "ACO"), reference_algorithm="HO")
```

By default, all four algorithms run, WO is the reference, and WO/HO generate qualitative plots for F1, F9, and F14. Quantitative runs use the same population, iteration count, and seed scheme. Their objective evaluation counts can differ; the project counts actual objective function calls. Mean comparisons are descriptive, use a tie tolerance of `rtol=1e-12` and `atol=1e-15`, and are not statistical significance tests. Means from different benchmark functions are not combined into a global ranking.

Each execution creates a unique folder under `results/` to avoid overwriting earlier results. It contains `run_results.csv`, `statistics.csv`, `comparison_with_<reference>.csv`, and plots under `qualitative/<algorithm>/<function>/`.

## HO and Lévy steps

The HO implementation follows the three phases and fitness-based decisions described by Amiri et al., *Scientific Reports* (2024), DOI: [10.1038/s41598-024-54910-3](https://doi.org/10.1038/s41598-024-54910-3). Each phase candidate is evaluated and replaces its hippopotamus only if its fitness improves. Predators are evaluated as well. The current implementation makes `population * (1 + 3 * iterations)` objective calls: initial population, two proposals for the first half, a candidate and predator for the second half, and one escape proposal per individual. The paper's complexity analysis estimates the defense phase at `N/2` operations per iteration; this implementation evaluates a separate predator for each individual in the second half, raising that component to `N`. This difference is retained and reported as the actual evaluation budget of this implementation.

HO's Lévy equation uses uniform `w` and `v` samples in [0, 1], beta 1.5, and a factor of 0.05; this is implemented in `_levy_vector`. It is not replaced with normal samples. WO uses a different Mantegna variant with normal samples in `_levy_flight`; the distributions are not interchangeable. The paper links the official MATLAB source code on MATLAB Central, but that file is not included in this project and could not be compared line by line. Therefore, this project does not claim an exact reproduction of the official implementation.

The plots record the initial population and the accepted population at the end of each iteration; they do not show rejected intermediate proposals. For dimensions greater than two, position plots project onto the first two coordinates. In one dimension, they plot the single coordinate with y = 0.

F7 uses the quartic function with additive uniform noise already defined in the project. Its noise generator is now initialized with the experiment seed, so repeating the full experiment with the same seed reproduces the sequence. The benchmark functions and their fixed dimensions are unchanged.
