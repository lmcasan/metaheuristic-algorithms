from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def make_qualitative_plots(benchmark, result, output_dir, algorithm="WO"):

    required = ("history", "trajectory", "average_fitness", "convergence")
    missing = [key for key in required if key not in result]
    if missing:
        raise ValueError(
            f"{algorithm} result is missing history fields required for plotting: "
            + ", ".join(missing)
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = np.asarray(result["history"])
    trajectory = np.asarray(result["trajectory"])
    dimension = history.shape[2]

    if dimension == 1:
        points = np.column_stack((
            history[:, :, 0].reshape(-1),
            np.zeros(history.shape[0] * history.shape[1]),
        ))
        trajectory_points = np.column_stack((
            trajectory[:, 0],
            np.zeros(trajectory.shape[0]),
        ))
        y_label = "(single dimension; y = 0)"
    else:
        points = history[:, :, :2].reshape(-1, 2)
        trajectory_points = trajectory[:, :2]
        y_label = "Coordinate 2"

    x_label = "Coordinate 1"
    iterations = np.repeat(np.arange(history.shape[0]), history.shape[1])

    figure, axis = plt.subplots()
    scatter = axis.scatter(
        points[:, 0],
        points[:, 1],
        c=iterations,
        cmap="viridis",
        s=18,
    )
    figure.colorbar(scatter, ax=axis, label="Iteration")
    projection = " (projection onto the first two coordinates)" if dimension > 2 else ""
    axis.set(
        title=f"{algorithm} Search History: {benchmark['name']}{projection}",
        xlabel=x_label,
        ylabel=y_label,
    )
    figure.savefig(output_dir / "search_history.png", bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots()
    axis.plot(trajectory_points[:, 0], trajectory_points[:, 1], marker=".", markersize=3)
    axis.scatter(trajectory_points[0, 0], trajectory_points[0, 1], label="Start")
    axis.scatter(trajectory_points[-1, 0], trajectory_points[-1, 1], label="End")
    axis.set(
        title=f"{algorithm} First Agent Trajectory: {benchmark['name']}{projection}",
        xlabel=x_label,
        ylabel=y_label,
    )
    axis.legend()
    figure.savefig(output_dir / "first_agent_trajectory.png", bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots()
    axis.plot(result["average_fitness"])
    axis.set(
        title=f"{algorithm} Average Fitness: {benchmark['name']}",
        xlabel="Iteration",
        ylabel="Average Fitness",
    )
    figure.savefig(output_dir / "average_fitness.png", bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots()
    axis.plot(result["convergence"])
    axis.set(
        title=f"{algorithm} Convergence: {benchmark['name']}",
        xlabel="Iteration",
        ylabel="Best Fitness Found",
    )
    figure.savefig(output_dir / "convergence.png", bbox_inches="tight")
    plt.close(figure)

    (output_dir / "README.txt").write_text(
        "history records the initial population and the accepted population at the end of each iteration; "
        "it does not include rejected intermediate proposals.\n"
        + ("Dimension > 2: positions are projected onto the first two coordinates.\n" if dimension > 2 else "")
        + ("Dimension 1: the single coordinate is plotted with y = 0.\n" if dimension == 1 else ""),
        encoding="utf-8",
    )
