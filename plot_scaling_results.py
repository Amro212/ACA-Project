from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save_scaling_plot(
    data: pd.DataFrame,
    y_col: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(data["parameter_count_m"], data[y_col], marker="o", linewidth=2, color="#2a6f97")

    for _, row in data.iterrows():
        ax.annotate(
            str(row["config_name"]),
            (row["parameter_count_m"], row[y_col]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )

    ax.set_title(title)
    ax.set_xlabel("Model parameters (millions)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_scaling_plots(results_dir: str | Path) -> None:
    results_path = Path(results_dir)
    aggregate = pd.read_csv(results_path / "aggregate.csv")
    plots_dir = results_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    successful_runs = aggregate[aggregate["oom"] == False].copy()
    scaling = successful_runs.sort_values("parameter_count").copy()
    scaling["parameter_count_m"] = scaling["parameter_count"] / 1_000_000

    _save_scaling_plot(
        scaling,
        y_col="peak_gpu_memory_allocated_mb",
        title="Peak GPU Memory vs Model Size",
        ylabel="Peak memory allocated (MB)",
        output_path=plots_dir / "memory_vs_model_size.png",
    )
    _save_scaling_plot(
        scaling,
        y_col="average_iteration_time_s",
        title="Average Iteration Time vs Model Size",
        ylabel="Average iteration time (s)",
        output_path=plots_dir / "iteration_time_vs_model_size.png",
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate model-scaling plots from aggregate CSV results."
    )
    parser.add_argument("--results-dir", default="test1")
    args = parser.parse_args(argv)
    generate_scaling_plots(args.results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
