from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from project.engines import amp_checkpoint_engine, amp_engine, baseline_engine, checkpoint_engine
from project.engines.common import BenchmarkSettings
from project.utils.config import load_model_config


ENGINE_BY_MODE = {
    "baseline": baseline_engine,
    "amp": amp_engine,
    "checkpoint": checkpoint_engine,
    "amp_checkpoint": amp_checkpoint_engine,
}


def run_batch_size_sweep(
    *,
    batch_sizes: list[int],
    executor,
    out_dir: str | Path,
    config_name: str,
    mode: str,
) -> dict:
    attempts: list[dict] = []
    max_successful_batch_size = 0

    for batch_size in batch_sizes:
        try:
            result = executor(batch_size)
            attempt = {"batch_size": batch_size, **result}
            attempts.append(attempt)
            if attempt.get("oom", False):
                break
            max_successful_batch_size = batch_size
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            attempts.append({"batch_size": batch_size, "oom": True, "error": str(exc)})
            break

    summary = {
        "config_name": config_name,
        "mode": mode,
        "max_successful_batch_size": max_successful_batch_size,
        "attempts": attempts,
    }

    out_path = Path(out_dir)
    raw_dir = out_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path = raw_dir / f"sweep_{config_name}_{mode}.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sweep batch sizes until OOM.")
    parser.add_argument("--config", choices=["small", "medium", "large"], required=True)
    parser.add_argument("--mode", choices=list(ENGINE_BY_MODE), required=True)
    parser.add_argument("--batch-sizes", nargs="+", type=int, required=True)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    model_config = load_model_config(args.config)
    engine = ENGINE_BY_MODE[args.mode]

    def executor(batch_size: int) -> dict:
        settings = BenchmarkSettings(
            config_name=args.config,
            batch_size=batch_size,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
            lr=args.lr,
            seed=args.seed,
            out_dir=args.out_dir,
            grad_accum_steps=args.grad_accum_steps,
            compile_model=args.compile,
            device=args.device,
        )
        return engine.run(model_config, settings)

    run_batch_size_sweep(
        batch_sizes=args.batch_sizes,
        executor=executor,
        out_dir=args.out_dir,
        config_name=args.config,
        mode=args.mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
