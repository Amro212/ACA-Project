from __future__ import annotations

import argparse

from project.engines import amp_checkpoint_engine, amp_engine, baseline_engine, checkpoint_engine
from project.engines.common import BenchmarkSettings
from project.utils.config import load_model_config


ENGINE_BY_MODE = {
    "baseline": baseline_engine,
    "amp": amp_engine,
    "checkpoint": checkpoint_engine,
    "amp_checkpoint": amp_checkpoint_engine,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run local single-GPU benchmark experiments.")
    parser.add_argument("--config", choices=["small", "medium", "large"], required=True)
    parser.add_argument("--mode", choices=list(ENGINE_BY_MODE), required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    model_config = load_model_config(args.config)
    settings = BenchmarkSettings(
        config_name=args.config,
        batch_size=args.batch_size,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        lr=args.lr,
        seed=args.seed,
        out_dir=args.out_dir,
        grad_accum_steps=args.grad_accum_steps,
        compile_model=args.compile,
        device=args.device,
    )
    ENGINE_BY_MODE[args.mode].run(model_config, settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
