from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save_bar_plot(data: pd.Series, title: str, ylabel: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data.plot(kind="bar", ax=ax, color="#2a6f97")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("mode")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_plots(results_dir: str | Path) -> None:
    results_path = Path(results_dir)
    aggregate = pd.read_csv(results_path / "aggregate.csv")
    plots_dir = results_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    memory = aggregate.groupby("mode")["peak_gpu_memory_allocated_mb"].max().sort_values()
    _save_bar_plot(
        memory,
        title="Peak GPU Memory by Mode",
        ylabel="Peak memory allocated (MB)",
        output_path=plots_dir / "memory_comparison.png",
    )

    iteration_time = aggregate.groupby("mode")["average_iteration_time_s"].mean().sort_values()
    _save_bar_plot(
        iteration_time,
        title="Average Iteration Time by Mode",
        ylabel="Average iteration time (s)",
        output_path=plots_dir / "iteration_time_comparison.png",
    )

    successful_runs = aggregate[aggregate["oom"] == False]
    max_batch_size = successful_runs.groupby("mode")["batch_size"].max().sort_values()
    _save_bar_plot(
        max_batch_size,
        title="Max Successful Batch Size by Mode",
        ylabel="Batch size",
        output_path=plots_dir / "max_batch_size_comparison.png",
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Generate benchmark plots from aggregate CSV results.")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args(argv)
    generate_plots(args.results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
