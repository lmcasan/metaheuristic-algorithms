import numpy as np

from utils.methods import _levy_vector


def _random_scenario(rng, dim, first, second):
    scenario = rng.integers(0, 5)

    if scenario == 0:
        return second * rng.random(dim) + (1 - rng.integers(0, 2))
    if scenario == 1:
        return 2.0 * rng.random(dim) - 1.0
    if scenario == 2:
        return rng.random(dim)
    if scenario == 3:
        return first * rng.random(dim) + (1 - rng.integers(0, 2))

    return rng.random()


def _mean_group(rng, pos):
    population = len(pos)
    group_size = int(rng.integers(1, population + 1))
    selected = rng.choice(population, size=group_size, replace=False)

    return np.mean(pos[selected], axis=0)


def HOSolver(
    lb,
    ub,
    fn_obj,
    num_hippos=10,
    iterations=50,
    dim=2,
    seed=None,
    return_history=False,
):
    if dim < 1:
        raise ValueError("dim must be at least 1")
    if num_hippos < 2:
        raise ValueError("num_hippos must be at least 2")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    lb = np.broadcast_to(np.asarray(lb, dtype=float), (dim,)).copy()
    ub = np.broadcast_to(np.asarray(ub, dtype=float), (dim,)).copy()

    if not np.all(np.isfinite(lb)) or not np.all(np.isfinite(ub)):
        raise ValueError("Bounds must be finite")
    if np.any(lb >= ub):
        raise ValueError("Each lower bound must be smaller than its upper bound")

    rng = np.random.default_rng(seed)
    evaluations = 0

    def evaluate(position):
        nonlocal evaluations
        evaluations += 1
        value = float(fn_obj(position))

        if np.isnan(value):
            raise ValueError("The objective function returned NaN")

        return value

    pos = rng.uniform(lb, ub, size=(num_hippos, dim))
    values = np.array([evaluate(hippo) for hippo in pos])

    best_index = int(np.argmin(values))
    best_pos = pos[best_index].copy()
    best_value = float(values[best_index])

    def accept_candidate(index, candidate):
        nonlocal best_pos, best_value

        candidate = np.clip(candidate, lb, ub)
        candidate_value = evaluate(candidate)

        if candidate_value < values[index]:
            pos[index] = candidate
            values[index] = candidate_value

            if candidate_value < best_value:
                best_pos = candidate.copy()
                best_value = candidate_value

    if return_history:
        position_history = [pos.copy()]
        trajectory = [pos[0].copy()]
        average_fitness = [float(np.mean(values))]
        convergence = [best_value]
        evaluation_history = [evaluations]

    first_group_end = num_hippos // 2
    epsilon = np.finfo(float).eps

    for iteration in range(1, iterations + 1):
        dominant = best_pos.copy()
        decay = np.exp(-iteration / iterations)

        for i in range(first_group_end):
            current = pos[i].copy()
            mean_group = _mean_group(rng, pos)
            first = int(rng.integers(1, 3))
            second = int(rng.integers(1, 3))

            h1 = _random_scenario(rng, dim, first, second)
            h2 = _random_scenario(rng, dim, first, second)

            male_candidate = (
                current
                + rng.random() * (dominant - first * current)
            )

            if decay > 0.6:
                female_candidate = (
                    current
                    + h1 * (dominant - second * mean_group)
                )
            elif rng.random() > 0.5:
                female_candidate = (
                    current
                    + h2 * (mean_group - dominant)
                )
            else:
                female_candidate = (
                    lb + rng.random() * (ub - lb)
                )

            accept_candidate(i, male_candidate)
            accept_candidate(i, female_candidate)

        for i in range(first_group_end, num_hippos):
            predator = rng.uniform(lb, ub, size=dim)
            predator_value = evaluate(predator)

            distance = np.abs(predator - pos[i])
            levy = _levy_vector(rng, dim)

            f = rng.uniform(2.0, 4.0)
            c = rng.uniform(1.0, 1.5)
            d = rng.uniform(2.0, 3.0)
            g = rng.uniform(-1.0, 1.0)

            denominator = c - d * np.cos(2.0 * np.pi * g)
            denominator = np.copysign(
                max(abs(denominator), epsilon),
                denominator,
            )

            if predator_value < values[i]:
                separation = np.maximum(distance, epsilon)
            else:
                separation = np.maximum(
                    2.0 * distance + rng.random(dim),
                    epsilon,
                )

            candidate = (
                levy * predator
                + (f / denominator) / separation
            )

            accept_candidate(i, candidate)

        local_lb = lb / iteration
        local_ub = ub / iteration

        for i in range(num_hippos):
            scenario = rng.integers(0, 3)

            if scenario == 0:
                s = 2.0 * rng.random(dim) - 1.0
            elif scenario == 1:
                s = rng.normal()
            else:
                s = rng.random()

            candidate = pos[i] + rng.random() * (
                local_lb + s * (local_ub - local_lb)
            )

            accept_candidate(i, candidate)

        if return_history:
            position_history.append(pos.copy())
            trajectory.append(pos[0].copy())
            average_fitness.append(float(np.mean(values)))
            convergence.append(best_value)
            evaluation_history.append(evaluations)

    result = {
        "best position": best_pos,
        "best value": best_value,
        "evaluations": evaluations,
    }

    if return_history:
        result.update({
            "history": np.asarray(position_history),
            "trajectory": np.asarray(trajectory),
            "average_fitness": np.asarray(average_fitness),
            "convergence": np.asarray(convergence),
            "evaluation_history": np.asarray(evaluation_history),
        })

    return result