import numpy as np


BENCHMARK_DIMENSIONS = {
    "F1": 10, "F2": 10, "F3": 10, "F4": 10, "F5": 10,
    "F6": 10, "F7": 10, "F8": 2, "F9": 2, "F10": 2,
}


def _input(x, dim=None):
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        raise ValueError("A candidate must have at least one coordinate")
    if dim is not None and x.shape[-1] != dim:
        raise ValueError(f"This benchmark requires {dim} dimensions")
    return x


def F1(x):
    x = _input(x, BENCHMARK_DIMENSIONS["F1"])
    return np.sum(np.abs(x), axis=-1) + np.prod(np.abs(x), axis=-1)


def F2(x):
    x = _input(x, BENCHMARK_DIMENSIONS["F2"])
    return np.sum(100 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (x[..., :-1] - 1) ** 2, axis=-1)


def F3(x):
    x = _input(x, BENCHMARK_DIMENSIONS["F3"])
    return np.sum((x + 0.5) ** 2, axis=-1)


def F4(x, rng=None):
    x = _input(x, BENCHMARK_DIMENSIONS["F4"])
    rng = np.random.default_rng() if rng is None else rng
    return np.sum(x ** 4, axis=-1) + rng.random(size=x.shape[:-1])


def F5(x):
    x = _input(x, BENCHMARK_DIMENSIONS["F5"])
    return -np.sum(x * np.sin(np.sqrt(np.abs(x))), axis=-1)


def F6(x):
    x = _input(x, BENCHMARK_DIMENSIONS["F6"])
    return np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x) + 10, axis=-1)


def F7(x):
    x = _input(x, BENCHMARK_DIMENSIONS["F7"])
    return (-20 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2, axis=-1)))
            - np.exp(np.mean(np.cos(2 * np.pi * x), axis=-1)) + 20 + np.e)


def F8(x):
    x = _input(x, BENCHMARK_DIMENSIONS["F8"])
    a, b = x[..., 0], x[..., 1]
    return 4*a**2 - 2.1*a**4 + a**6/3 + a*b - 4*b**2 + 4*b**4


def F9(x):
    x = _input(x, BENCHMARK_DIMENSIONS["F9"])
    a, b = x[..., 0], x[..., 1]
    return (b - 5.1*a**2/(4*np.pi**2) + 5*a/np.pi - 6)**2 + 10*(1 - 1/(8*np.pi))*np.cos(a) + 10


def F10(x):
    x = _input(x, BENCHMARK_DIMENSIONS["F10"])
    a, b = x[..., 0], x[..., 1]
    p = 1 + (a+b+1)**2 * (19-14*a+3*a**2-14*b+6*a*b+3*b**2)
    q = 30 + (2*a-3*b)**2 * (18-32*a+12*a**2+48*b-36*a*b+27*b**2)
    return p*q


BENCHMARK_FUNCTIONS = {f"F{i}": globals()[f"F{i}"] for i in range(1, 11)}


def build_benchmarks():
    """Return the ten table benchmarks with their fixed domains and dimensions."""
    specs = [
        ("F1", F1, -10, 10, 0),
        ("F2", F2, -30, 30, 0),
        ("F3", F3, -100, 100, 0),
        ("F4", F4, -1.28, 1.28, 0),
        ("F5", F5, -500, 500, -418.9829 * BENCHMARK_DIMENSIONS["F5"]),
        ("F6", F6, -5.12, 5.12, 0),
        ("F7", F7, -32, 32, 0),
        ("F8", F8, -5, 5, -1.0316),
        ("F9", F9, -5, 5, 0.397887),
        ("F10", F10, -2, 2, 3),
    ]
    return [
        {
            "name": name,
            "fn": fn,
            "lb": lo,
            "ub": hi,
            "dim": BENCHMARK_DIMENSIONS[name],
            "minimum": minimum,
            "group": "benchmark",
            "stochastic": name == "F4",
        }
        for name, fn, lo, hi, minimum in specs
    ]
