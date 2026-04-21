from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def persist_run_artifacts(summary: dict, step_records: list[dict], out_dir: str | Path) -> None:
    out_path = Path(out_dir)
    raw_dir = out_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    run_id = summary["run_id"]
    (raw_dir / f"{run_id}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if step_records:
        pd.DataFrame(step_records).to_csv(raw_dir / f"{run_id}_steps.csv", index=False)

    aggregate_path = out_path / "aggregate.csv"
    aggregate_row = pd.DataFrame([summary])
    if aggregate_path.exists():
        aggregate = pd.read_csv(aggregate_path)
        aggregate = pd.concat([aggregate, aggregate_row], ignore_index=True)
    else:
        aggregate = aggregate_row
    aggregate.to_csv(aggregate_path, index=False)
