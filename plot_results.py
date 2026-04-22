from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

MODE_ORDER = ["baseline", "amp", "checkpoint", "amp_checkpoint"]
MODE_LABELS = {
    "baseline": "Baseline",
    "amp": "AMP",
    "checkpoint": "Checkpointing",
    "amp_checkpoint": "AMP + Checkpointing",
}
MODE_COLORS = {
    "baseline": "#457b9d",
    "amp": "#2a6f97",
    "checkpoint": "#1d3557",
    "amp_checkpoint": "#e63946",
}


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


def _save_max_batch_plot(data: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    positions = list(range(len(data)))
    bars = ax.bar(positions, data["batch_size"], color="#2a6f97")

    for bar, (_, row) in zip(bars, data.iterrows()):
        if not row["oom_observed"]:
            bar.set_hatch("//")
            bar.set_alpha(0.85)
        ax.annotate(
            row["label"],
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            textcoords="offset points",
            xytext=(0, -8),
            ha="center",
            va="top",
            fontsize=8,
            color="white",
            fontweight="bold",
        )

    oom_points = data[data["oom_observed"] & data["first_oom_batch_size"].notna()]
    if not oom_points.empty:
        ax.scatter(
            oom_points["plot_position"],
            oom_points["first_oom_batch_size"],
            color="#c1121f",
            marker="x",
            s=64,
            label="First OOM batch",
            zorder=3,
        )
        for _, row in oom_points.iterrows():
            ax.annotate(
                f"{int(row['first_oom_batch_size'])}",
                (row["plot_position"], row["first_oom_batch_size"]),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=8,
                color="#c1121f",
                fontweight="bold",
            )
        ax.legend()

    ax.set_title("Largest Verified Successful Batch Size by Mode")
    ax.set_ylabel("Batch size")
    ax.set_xlabel("mode")
    ax.set_xticks(positions, data.index, rotation=0)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_successful_run_series(
    aggregate: pd.DataFrame,
    *,
    metric: str,
    reduction: str,
) -> pd.Series:
    successful_runs = aggregate[aggregate["oom"] == False].copy()
    if successful_runs.empty:
        return pd.Series(dtype="float64")

    grouped = successful_runs.groupby("mode")[metric]
    if reduction == "max":
        series = grouped.max()
    elif reduction == "mean":
        series = grouped.mean()
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")
    return series.sort_values()


def build_max_batch_plot_data(aggregate: pd.DataFrame) -> pd.DataFrame:
    successful_runs = aggregate[aggregate["oom"] == False].copy()
    if successful_runs.empty:
        return pd.DataFrame(
            columns=["batch_size", "first_oom_batch_size", "oom_observed", "label", "plot_position"]
        )

    rows: list[dict] = []
    for mode in sorted(aggregate["mode"].unique()):
        mode_successes = successful_runs[successful_runs["mode"] == mode]
        if mode_successes.empty:
            continue

        max_success = int(mode_successes["batch_size"].max())
        mode_ooms = aggregate[
            (aggregate["mode"] == mode)
            & (aggregate["oom"] == True)
            & (aggregate["batch_size"] > max_success)
        ]
        first_oom = mode_ooms["batch_size"].min() if not mode_ooms.empty else None
        oom_observed = first_oom is not None
        rows.append(
            {
                "mode": mode,
                "batch_size": max_success,
                "first_oom_batch_size": first_oom,
                "oom_observed": oom_observed,
                "label": str(max_success) if oom_observed else f">={max_success}",
            }
        )

    plot_data = pd.DataFrame(rows).sort_values(["batch_size", "mode"]).set_index("mode")
    plot_data["plot_position"] = list(range(len(plot_data)))
    return plot_data


def build_max_batch_summary(aggregate: pd.DataFrame) -> pd.DataFrame:
    successful_runs = aggregate[aggregate["oom"] == False].copy()
    rows: list[dict] = []

    for mode in MODE_ORDER:
        mode_runs = successful_runs[successful_runs["mode"] == mode]
        if mode_runs.empty:
            continue

        max_batch = int(mode_runs["batch_size"].max())
        row = mode_runs[mode_runs["batch_size"] == max_batch].iloc[0]
        rows.append(
            {
                "mode": mode,
                "label": MODE_LABELS[mode],
                "max_batch_size": max_batch,
                "peak_gpu_memory_allocated_mb": row["peak_gpu_memory_allocated_mb"],
                "average_iteration_time_s": row["average_iteration_time_s"],
                "throughput_tokens_per_sec": row["throughput_tokens_per_sec"],
            }
        )

    return pd.DataFrame(rows)


def _save_combined_comparison_plot(summary: pd.DataFrame, output_path: Path) -> None:
    labels = summary["label"].tolist()
    colors = [MODE_COLORS[mode] for mode in summary["mode"]]
    x_positions = list(range(len(summary)))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        "Transformer Training Optimization Benchmark (large config, max successful batch per mode)",
        fontsize=13,
        fontweight="bold",
    )

    metric_specs = [
        (axes[0, 0], "peak_gpu_memory_allocated_mb", "Peak VRAM (MB)", "{:.0f}"),
        (axes[0, 1], "average_iteration_time_s", "Iteration time (s)", "{:.2f}"),
        (axes[1, 0], "throughput_tokens_per_sec", "Throughput (tokens/s)", "{:.0f}"),
        (axes[1, 1], "max_batch_size", "Max batch size", "{:.0f}"),
    ]

    for ax, column, ylabel, value_format in metric_specs:
        values = summary[column].tolist()
        bars = ax.bar(x_positions, values, color=colors)
        ax.set_xticks(x_positions, labels, rotation=15, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        for bar, value in zip(bars, values):
            ax.annotate(
                value_format.format(value),
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_plots(results_dir: str | Path) -> None:
    results_path = Path(results_dir)
    aggregate = pd.read_csv(results_path / "aggregate.csv")
    plots_dir = results_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    memory = build_successful_run_series(
        aggregate,
        metric="peak_gpu_memory_allocated_mb",
        reduction="max",
    )
    _save_bar_plot(
        memory,
        title="Peak GPU Memory by Mode",
        ylabel="Peak memory allocated (MB)",
        output_path=plots_dir / "memory_comparison.png",
    )

    iteration_time = build_successful_run_series(
        aggregate,
        metric="average_iteration_time_s",
        reduction="mean",
    )
    _save_bar_plot(
        iteration_time,
        title="Average Iteration Time by Mode",
        ylabel="Average iteration time (s)",
        output_path=plots_dir / "iteration_time_comparison.png",
    )

    max_batch_plot_data = build_max_batch_plot_data(aggregate)
    _save_max_batch_plot(
        max_batch_plot_data,
        output_path=plots_dir / "max_batch_size_comparison.png",
    )

    summary = build_max_batch_summary(aggregate)
    _save_combined_comparison_plot(
        summary,
        output_path=plots_dir / "mode_comparison_overview.png",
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
